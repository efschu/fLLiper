#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Let a server go on with the conversations another start command of the same model has left on the disk. Once, while no server runs that uses them.

    python3 scripts/serve/adopt_store.py OLD NEW             says whether they fit and what it would do, and changes nothing
    python3 scripts/serve/adopt_store.py --adopt OLD NEW     does it
    python3 scripts/serve/adopt_store.py --back OLD NEW      undoes it

For stores of the file backend (HiCacheFile: Qwen). Its files are called by the text they belong to, by the name the model is served under and by a digest of, among other things, the path its weights lie at. The same model started in
another way, in a container that has the weights at another place, looks for other names and finds none of them, although it would write the same bytes. This command puts them there under the names it looks for.

NEVER BY HAND: a folder that is only renamed belongs to another identity, and the server moves it aside. With the identity written over it takes the files for orphans, for nobody stores under their names any more, and an
older build deletes those at a later start. Nor does a second name for the same file do: a page carries a sum with the name it was written under, and whoever finds it under another one puts it aside as damaged.

What it does: each file of OLD gets a twin in NEW, a file of its own whose bytes lie where those of the first one lie (a clone, FICLONE: XFS with reflink=1, btrfs). Nothing is copied, so it takes seconds and no room, and OLD stays as it
is and whole, whatever happens to a twin. The twin has the time of the first one, the same sum with its own name in it, and a mark that says what it is a twin of; --back goes by that. A disk that cannot do this is named, and nothing is done.
Until OLD is taken away, by whoever is sure of NEW, the disk gets no room back for what goes from NEW. A server keeps 32 GiB of its disk free and lets files go for that: with little more than that free it would let one twin after
the other go, for nothing, so then nothing is done either.

NEW is the store of the server that is to go on with them. It has run once and has answered a question, so its store says what its files are called and how large they are. OLD does not lie beside it: the pot of all models would count
everything twice.

They fit when both stores say the same of the weights, the config, the keys and values, the states, the pages and the rope; when the files of both are of one size; and when the states of OLD have the sums that lie beside them. A page
whose own sum speaks of another file stays out, its own server would not read it either. What does not fit is named, and then nothing is done: that model reads those conversations once more."""

import argparse
import errno
import fcntl
import json
import os
import re
import stat
import struct
import sys
import time
import zlib

import join_pot as J

#: what two identities of one model may say differently: where the weights lie, what the start command calls its profile, how the encoder for pictures gets onto the card. No byte of a page depends on them
MAY_DIFFER = ("model_path", "profile", "vision")
#: a file: the text's digest, what it is, the name the model is served under, the digest of the server's identity, the rule it was written under
NAME = re.compile(r"([0-9a-f]{64})(\.mamba|\.qsa_indexer|)_(.+)_([0-9a-f]{16})(_R\d+)\.bin")
#: the rules whose files are still read (mem_cache/l3_key_rule: RULE and GOOD_RULES)
READ = ("_R6", "_R5")
KINDS = {"": "pages", ".qsa_indexer": "indexes of pages", ".mamba": "states"}
SUMS, INDEX = ".crc706", "L3_INDEX.snap"
#: the sum of a page, an attribute of its file (mem_cache/storage/file/pageio.c, PAGE-SUM): a sign, crc32c of the bytes, their number, FNV-1a of the file's own name
SUM, SUM_FORM, SUM_SIGN = "user.flliper.sum", "<IIQQ", 0x314D5553
#: what a file of NEW is a twin of
TWIN = "user.flliper.twin"
FICLONE = 0x40049409
#: bytes of the disk a server keeps free by letting files go (min_free_space in the start commands), and so much more has to be free here
KEPT_FREE, SPARE = 32 << 30, 16 << 30
#: so many states, those used last, are read and held against their sums
LOOKED_AT = 3


def said(store, name):
    """A record of the store; None = there is none, or nobody can read it"""
    try:
        with open(os.path.join(store, name), opener=J.quietly) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def called(store):
    """(name of the model, digest of the identity) in the names of the store's files, as its server has written it down. None = it has not, or for more than one"""
    out = set()
    for name, _st in J.entries(store):
        if name.startswith(J.RECORDS + ".") and name.endswith(".json"):
            for x in (said(store, name) or {}).get("suffixes", []):
                m = re.fullmatch(r"_(.+)_([0-9a-f]{16})(_R\d+)", str(x))
                if m and m[3] in READ:
                    out.add((m[1], m[2]))
    return out.pop() if len(out) == 1 else None


def files(store, whose):
    """{(digest of the text, what it is, rule): (path, stat)} of this server's files that are read, and how many others there are"""
    out, others = {}, 0
    for shard in J.folders(store):
        if not re.fullmatch("[0-9a-f]{2}", os.path.basename(shard)):
            continue
        for name, st in J.entries(shard):
            m = NAME.fullmatch(name)
            if m and stat.S_ISREG(st.st_mode) and (m[3], m[4]) == whose and m[5] in READ:
                out[m[1], m[2], m[5]] = os.path.join(shard, name), st
            elif not name.endswith(SUMS):
                others += 1
    return out, others


def fnv(name):
    h = 0xcbf29ce484222325
    for c in os.fsencode(name):
        h = (h ^ c) * 0x100000001b3 & 0xFFFFFFFFFFFFFFFF
    return h


def attribute(path, name):
    """None = the file has none"""
    try:
        return os.getxattr(path, name)
    except OSError as exc:
        if exc.errno in (errno.ENODATA, errno.EOPNOTSUPP):
            return None
        raise


def sum_of(path, size):
    """(crc32c of its bytes) as the page's own sum says it; None = it has none, as those of the first builds; False = it speaks of another file, so nobody would read this one"""
    raw = attribute(path, SUM)
    if raw is None:
        return None
    if len(raw) != struct.calcsize(SUM_FORM):
        return False
    sign, crc, total, name = struct.unpack(SUM_FORM, raw)
    return crc if sign == SUM_SIGN and total == size and name == fnv(os.path.basename(path)) else False


def clone(to, frm):
    """The bytes of the open file ``frm`` are those of ``to`` as well, without a copy."""
    fcntl.ioctl(to, FICLONE, frm)


def twin(path, name, owner):
    """``name``: a file of its own with the bytes of ``path``, and of ``owner``, whose server has to set its times. It is there whole, with its time, its sum and its mark, or not at all."""
    part = f"{name}.tmp.{os.getpid():08x}"                                   # (what the store calls a file that is being written: a start takes one away that was left behind)
    with open(path, "rb", opener=J.quietly) as frm:
        st = os.fstat(frm.fileno())
        to = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, stat.S_IMODE(st.st_mode))
        try:
            clone(to, frm.fileno())
            crc = None if path.endswith(SUMS) else sum_of(path, st.st_size)
            if crc is not None:
                os.setxattr(to, SUM, struct.pack(SUM_FORM, SUM_SIGN, crc, st.st_size, fnv(os.path.basename(name))))
            os.setxattr(to, TWIN, os.fsencode(os.path.basename(path)))
            if os.geteuid() == 0:
                os.fchown(to, *owner)
            os.utime(to, ns=(st.st_atime_ns, st.st_mtime_ns))
            os.link(part, name)                                              # (never over one that is there)
        finally:
            os.close(to)
            os.unlink(part)


def is_twin(name, path):
    """``name`` is there, and is what this command has made of ``path``"""
    try:
        return attribute(name, TWIN) == os.fsencode(os.path.basename(path)) and os.stat(name).st_size == os.stat(path).st_size
    except FileNotFoundError:
        return False


def at(store, whose, key):
    return os.path.join(store, key[0][:2], f"{key[0]}{key[1]}_{whose[0]}_{whose[1]}{key[2]}.bin")


def unlike(old, new):
    """Why the files of one are no files of the other. [] = they fit"""
    a, b = J.identity(old), J.identity(new)
    out = [f"{x}: nobody can read its identity" for x, i in ((old, a), (new, b)) if not i]
    if not out:
        out += [f"they differ in {k}: {a.get(k)!r} and {b.get(k)!r}" for k in sorted(set(a) | set(b)) if k not in MAY_DIFFER and a.get(k) != b.get(k)]
        out += [f"neither says its {k}" for k in ("weights_fp", "model_config_sha1") if not a.get(k)]
    for record in ("L3_FORMAT.json", "L3_RANK_IDENTITY.D.json"):
        a, b = said(old, record), said(new, record)
        if not isinstance(a, dict) or not isinstance(b, dict):
            out.append(f"{old if not isinstance(a, dict) else new} has no {record}")
            continue
        out += [f"they differ in {k} ({record}): {a.get(k)!r} and {b.get(k)!r}" for k in sorted(set(a) | set(b)) if k != "model_identity" and a.get(k) != b.get(k)]
    return out


def crc_of(path):
    crc = 0
    with open(path, "rb", opener=J.quietly) as f:
        while True:
            some = f.read(16 << 20)
            if not some:
                return crc & 0xFFFFFFFF
            crc = zlib.crc32(some, crc)


def wrong_sums(mine):
    """The states of OLD against the sums beside them: of all of them the size, of those used last every byte"""
    out, states = [], sorted((st.st_mtime_ns, path, st.st_size) for (_h, kind, _r), (path, st) in mine.items() if kind == ".mamba")
    for i, (_when, path, size) in enumerate(reversed(states)):
        have = said(os.path.dirname(path), os.path.basename(path) + SUMS)
        if have is None:                              # (one of the builds before had none: the server reads such a state as it is)
            continue
        if have.get("total") != size or i < LOOKED_AT and crc_of(path) != have.get("crc32"):
            out.append(path)
    return out


def index_aside(new):
    """The server's next start looks through the folder once: its index does not know what has come or gone."""
    snap = os.path.join(new, INDEX)
    if os.path.exists(snap):
        os.rename(snap, f"{snap}.{int(time.time())}.before-adopt")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    how = p.add_mutually_exclusive_group()
    how.add_argument("--adopt", action="store_true", help="do it; without it nothing is changed")
    how.add_argument("--back", action="store_true", help="undo it")
    p.add_argument("old", metavar="OLD")
    p.add_argument("new", metavar="NEW")
    a, began = p.parse_args(argv), time.time()
    old, new = os.path.realpath(a.old), os.path.realpath(a.new)
    for x in (old, new):
        if not os.path.isdir(x):
            print(f"{x} is not there")
            return 2
    whose = {x: called(x) for x in (old, new)}
    wrong = [f"{x} does not say what its files are called: its server has to have run with it, and once is enough" for x in (old, new) if whose[x] is None]
    if old == new or whose[old] == whose[new] is not None:
        wrong.append("both have the same names already")
    if wrong:
        return J.refused(wrong, a.adopt or a.back)
    mine, others = files(old, whose[old])
    theirs, _n = files(new, whose[new])
    links = {k: v for k, v in mine.items() if k in theirs and is_twin(theirs[k][0], v[0])}
    count = lambda some: ", ".join(f"{sum(k[1] == kind for k in some)} {what}" for kind, what in KINDS.items())  # noqa: E731
    print(f"{old}: {count(mine)}, {sum(st.st_size for _p, st in mine.values()) / 1e9:.1f} GB" + (f"; {others} files no server reads under this name stay out" if others else ""))
    print(f"{new}: {count(theirs)}" + (f"; of these {len(links)} are twins of files of the other one" if links else ""))
    disk = os.statvfs(new)
    free = disk.f_bavail * disk.f_frsize
    print(f"free on its disk: {free / (1 << 30):.0f} GiB")

    also = [os.path.dirname(old), os.path.dirname(new)]
    wrong = J.in_the_way([J.Folder(old), J.Folder(new)], also, began)
    if a.back:
        if wrong:
            return J.refused(wrong)
        if links:
            index_aside(new)
        for k in sorted(links, key=lambda k: k[1] != ".mamba"):            # (the states first: none is left without its pages)
            for end in ("", SUMS):
                name, first = at(new, whose[new], k) + end, mine[k][0] + end
                if is_twin(name, first):
                    os.unlink(name)
        print(f"{len(links)} twins have gone; {old} is as it was" if links else "Nothing to do.")
        return 0

    wrong += unlike(old, new)
    if os.stat(old).st_dev != os.stat(new).st_dev:
        wrong.append("they lie on two disks: a file has a twin on its own disk only")
    if os.path.dirname(old) == os.path.dirname(new):
        wrong.append("they lie side by side: the pot of all models would count everything twice")
    if free < KEPT_FREE + SPARE:
        wrong.append(f"only {free / (1 << 30):.0f} GiB of the disk are free, and a server keeps {KEPT_FREE >> 30}: it would let the twins go for that, and none of them gives room back as long as {old} is there. "
                     f"Make room first, {(KEPT_FREE + SPARE) >> 30} GiB or more")
    sizes = {x: {kind: {st.st_size for k, (_p, st) in some.items() if k[1] == kind} for kind in KINDS} for x, some in ((old, mine), (new, theirs))}
    for kind, what in KINDS.items():
        a_, b_ = sizes[old][kind], sizes[new][kind]
        if a_ and not b_:
            wrong.append(f"{new} has no {what} yet to compare with: ask its server a question that is long enough, {what} are written behind it")
        elif a_ and a_ != b_:
            wrong.append(f"their {what} are not of one size: {sorted(a_)[:3]} and {sorted(b_)[:3]} bytes")
    bad = wrong_sums(mine)
    wrong += [f"{path} has not the sums that lie beside it" for path in bad[:3]] + ([f"and {len(bad) - 3} more"] if len(bad) > 3 else [])
    if wrong:
        return J.refused(wrong, a.adopt)
    todo = [k for k in mine if k not in theirs]
    odd = {k for k in todo if sum_of(mine[k][0], mine[k][1].st_size) is False}
    if odd and len(odd) == len([k for k in todo if k[1] != ".mamba"]):
        return J.refused(["the sums of its pages are of a kind this command does not know"], a.adopt)
    todo = [k for k in todo if k not in odd]
    print(f"They fit: the same weights, format and sizes. {count(todo)} get a twin in {new}" + (f"; {len(mine) - len(todo) - len(links) - len(odd)} are there already" if len(mine) - len(todo) - len(links) - len(odd) else "")
          + (f"; {len(odd)} pages stay out, their own sums speak of other files" if odd else ""))
    if not todo:
        print("Nothing to do.")
        return 0
    if not a.adopt:
        print("Nothing has been changed: with --adopt it is done.")
        return 0
    whom = os.stat(new)
    owner = whom.st_uid, whom.st_gid                                       # (whoever's server it is has to be able to write there)
    for n, k in enumerate(sorted(todo, key=lambda k: k[1] == ".mamba")):    # (the states last: whatever ends this command, none is there without its pages)
        path, name = mine[k][0], at(new, whose[new], k)
        folder = os.path.dirname(name)
        made = not os.path.isdir(folder)
        try:
            os.makedirs(folder, exist_ok=True)
            if made and os.geteuid() == 0:
                os.chown(folder, *owner)
            if os.path.exists(path + SUMS) and not os.path.lexists(name + SUMS):
                twin(path + SUMS, name + SUMS, owner)
            twin(path, name, owner)
        except OSError as exc:
            if n or exc.errno not in (errno.EOPNOTSUPP, errno.ENOTTY, errno.EINVAL, errno.EXDEV, errno.ENOSYS):
                raise
            if made:
                os.rmdir(folder)
            return J.refused([f"this disk gives no file the bytes of another one ({exc.strerror}): XFS with reflink=1 and btrfs do"], True)
        if not n:
            index_aside(new)                                                 # (the disk can do it: from here on something changes)
    os.sync()
    print(f"{len(todo)} files have a twin. The next start looks through the folder once. {old} stays until somebody has seen that the server goes on with one of them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
