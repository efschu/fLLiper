#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Let the conversations that are already on the disk take part in the pot of all models. Once, while no server runs.

    python3 scripts/serve/join_pot.py POT_DIR [FOLDER ..]             says what is there and what it would do, and changes nothing
    python3 scripts/serve/join_pot.py --join POT_DIR [FOLDER ..]      does it
    python3 scripts/serve/join_pot.py --back POT_DIR [STORE ..] [--limit STORE=GIB ..]       undoes it, for all stores or for those named

Several models share one limit on the disk (POT_DIR, POT_GB), and what nobody has used for the longest time goes first, whichever model it is of. A server makes room in the store of another model only once that one says when it is in
use: by the file L3_HELD in it, which a server puts there when it opens its store. What builds before have left has none. It counts and stays as it is, and the first model to start would have to make all the room among its own
conversations, although older ones lie elsewhere. This command puts the file there for all of them.

FOLDER is a store that lies elsewhere, or a folder with stores in it (DATA_DIR/l3 of a build before the pot; or one in POT_DIR, for all stores have to lie side by side in there): they move into POT_DIR. Only on the same disk, so
nothing is copied. Their servers have to look for them there from then on. Where each came from stands in its L3_HELD, so --back can take it there again, for the start command of a build before.

A store may have grown in the pot, to far more than the limit such a start command has for it, and a server removes what is beyond its limit at its start, the oldest conversations first. So --back takes a store that has grown only with
--limit STORE=GIB, the limit in the start command that goes on with it, and only if the store fits: raise the limit there first (FLLIPER_FORMHP_L3D_GIB, DISK_GIB in the start scripts, max_size for a store of files), then say it here.

It is called on the host itself, as root: only so does it see who uses the folders. Where somebody does it changes nothing. No server may start by itself while it runs: between its look and what it does nothing keeps one out. Of what it
finds it never deletes and never overwrites anything, and what it does not know for a store stays as it is, with its size. (--back takes away the files L3_HELD that --join has made.)"""

import argparse
import fcntl
import json
import os
import re
import stat
import sys
import time

IDENTITY, RECORDS, HELD, ASIDE = "L3_IDENTITY.json", "L3_SUFFIXES", "L3_HELD", (".replaced-", ".revoked")
PAGE, STATE = re.compile(r"[0-9a-f]{16}\.p\d?"), re.compile(r"[0-9a-f]{64}_\d+_[0-9a-f]{16}\.s\d?")
STATES_BEGIN = (b"L3DSTAT1", b"DS41ANC1")
#: a file of a conversation, whichever kind of store it is in
CONVERSATION = re.compile(r"[0-9a-f]{16}([0-9a-f]{48}|[._])")
#: a process with one of these in its cgroup is in a container
CONTAINER = re.compile(rb"docker|libpod|containerd|crio|kubepods|lxc")
#: s: so long ago the last file has to be written, for a server that cannot be seen from here
MOMENT_S = 60
PROC = os.environ.get("HOST_ROOT", "") + "/proc"      # the tests put one of their own below a folder


def quietly(path, flags=os.O_RDONLY):
    """Open it without a trace in its times: when a file was read last is part of what the server knows of it."""
    try:
        return os.open(path, flags | os.O_NOATIME)
    except PermissionError:                           # (somebody else's; who may not leave no trace may not --join either)
        return os.open(path, flags)


def entries(folder):
    """[(name, stat)] of a folder, links as links. Nothing where it cannot be read."""
    try:
        fd = quietly(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return []
    out = []
    try:
        with os.scandir(fd) as it:
            for e in it:
                try:
                    out.append((e.name, e.stat(follow_symlinks=False)))
                except OSError:                       # (it has gone since)
                    pass
    finally:
        os.close(fd)
    return out


def folders(folder):
    return sorted(os.path.join(folder, n) for n, st in entries(folder) if stat.S_ISDIR(st.st_mode))


def weigh(folder):
    """(bytes, when a conversation in it was used last, when one of their files was last changed in any way, bytes as the disk counts them) of everything below a folder; 0 = none there"""
    nbytes = used = changed = room = 0
    todo = [folder]
    while todo:
        at = todo.pop()
        for name, st in entries(at):
            if stat.S_ISDIR(st.st_mode):
                todo.append(os.path.join(at, name))
                continue
            nbytes += st.st_size
            room += max(st.st_size, st.st_blocks * 512) if name != HELD else 0       # (that file is this command's)
            if CONVERSATION.match(name):
                used, changed = max(used, st.st_mtime), max(changed, st.st_ctime)
    return nbytes, used, changed, room


def looks_like_one(folder):
    """A store whose identity is lost: a page and a state lie where they do in one, and the state begins like one; or its server has left its records."""
    if any(n.startswith(RECORDS) and n.endswith(".json") for n, _st in entries(folder)):
        return True
    page = next((n for d in folders(os.path.join(folder, "kv")) for n, st in entries(d) if PAGE.fullmatch(n) and stat.S_ISREG(st.st_mode)), None)
    state = next((n for n, st in entries(os.path.join(folder, "st")) if STATE.fullmatch(n) and stat.S_ISREG(st.st_mode)), None)
    if page is None or state is None:
        return False
    try:
        fd = os.open(os.path.join(folder, "st", state), os.O_RDONLY | os.O_NOATIME)
        try:
            return os.pread(fd, 8, 0) in STATES_BEGIN
        finally:
            os.close(fd)
    except OSError:
        return False


def identity(folder):
    """What the store's identity says; {} = there is none, or nobody can read it"""
    try:
        with open(os.path.join(folder, IDENTITY), opener=quietly) as f:
            whose = json.load(f)
        return whose if isinstance(whose, dict) else {}
    except (OSError, ValueError):
        return {}


def _lines(path):
    """What this command has written into a file L3_HELD. (A server writes nothing there.)"""
    out = []
    try:
        with open(path, opener=quietly) as f:
            for line in f:
                try:
                    note = json.loads(line)
                    out += [note] if isinstance(note, dict) else []
                except ValueError:
                    pass
    except (OSError, UnicodeDecodeError):
        pass
    return out


def aside(folder):
    return any(x in os.path.basename(folder) for x in ASIDE)


class Folder:
    """One of the folders that lie side by side. ``joins``: it is a store, and takes part when it has the file."""

    def __init__(self, path):
        self.path, self.name = path, os.path.basename(path)
        self.bytes, self.used, self.changed, self.room = weigh(path)
        self.held = os.path.exists(os.path.join(path, HELD))
        #: what --join has written into that file: where the store came from; whether it has made the file; and how large the store was then
        self.came, self.made, self.was = None, False, None
        for line in _lines(os.path.join(path, HELD)):
            self.came, self.made, self.was = line.get("from", self.came), self.made or bool(line.get("made")), line.get("room", self.was)
        st = os.stat(path)
        self.id, self.owner = (st.st_dev, st.st_ino), (st.st_uid, st.st_gid)
        whose = identity(path)
        self.joins, self.counts = False, True
        if aside(path):
            self.what = "moved aside, stays as it is"
        elif whose or looks_like_one(path):
            self.joins, self.what = True, os.path.basename(str(whose.get("model_path") or "").rstrip("/")) or "its model is not known any more"
        elif any(n in ("kv", "st") for n, _st in entries(path)):
            self.what = "has the folders of a store, and no more can be said: stays as it is"
        else:
            n = sum(not aside(x) and bool(identity(x) or looks_like_one(x)) for x in folders(path))
            self.what, self.counts = f"no store, but {n} lie{'s'[:n == 1]} in it, and nobody counts them there: call this with {path} behind POT_DIR as well" if n else "no store of conversations: stays as it is, and does not count", False

    def runs(self):
        """Does a server say that it uses the store?"""
        try:
            with open(os.path.join(self.path, HELD), "rb") as f:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        except OSError:
            pass
        return False


def ago(when):
    s = max(0, time.time() - when)
    return next(f"{s / n:.0f} {unit} ago" for n, unit in ((86400, "days"), (3600, "h"), (60, "min"), (1, "s")) if s >= 2 * n or n == 1)


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def users(wanted, proc=None):
    """Who has to do with one of these folders ({(device, inode)}): a server is told of them in its environment or its arguments, a container has them mounted. -> ([what], how many processes did not let themselves be looked at)"""
    proc = PROC if proc is None else proc
    out, closed, mine = [], 0, {os.getpid()}
    points = lambda pid: {re.sub(rb"\\([0-7]{3})", lambda m: bytes([int(m[1], 8)]), line.split()[4]) for line in _read(f"{proc}/{pid}/mountinfo").splitlines() if line}  # noqa: E731
    try:
        seen, here = {os.readlink(f"{proc}/self/ns/mnt")}, points("self")
    except OSError:
        seen, here = set(), set()
    at = os.getpid()
    while at > 1:                                     # (the shell this was typed into names the folder as well)
        try:
            at = int(_read(f"{proc}/{at}/stat").rsplit(b")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
        mine.add(at)
    for pid in sorted(int(p) for p in os.listdir(proc) if p.isdigit()):
        if pid in mine:
            continue
        at = f"{proc}/{pid}"
        try:
            args = _read(f"{at}/cmdline").split(b"\0")
            if not any(args):                         # (the kernel's own)
                continue
            env = [x.partition(b"=") for x in _read(f"{at}/environ").split(b"\0")]
            named = {v for n, _eq, v in env if re.match(rb"(FLLIPER|SGLANG|HICACHE)", n)} | {x for a in args for x in re.split(rb"""[=:,"'\s\[\]{}]""", a)}
            space, group = os.readlink(f"{at}/ns/mnt"), _read(f"{at}/cgroup")
            if space not in seen:                     # (a service of the host's with a namespace of its own has the host's mounts, at the same places; a container has only what it was given)
                named |= points(pid) - (set() if CONTAINER.search(group) else here)
                seen.add(space)
            for path in named:
                if not path.startswith(b"/"):
                    continue
                try:
                    st = os.stat(os.fsencode(f"{at}/root") + path)
                except OSError:
                    continue
                if (st.st_dev, st.st_ino) in wanted:
                    box = re.search(rb"docker[-/]([0-9a-f]{12})", group)
                    out.append(f"process {pid} ({_read(f'{at}/comm').decode(errors='replace').strip()}{', container ' + box[1].decode() if box else ''}) has to do with {os.fsdecode(path)}")
                    break
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            closed += 1
    return out, closed


def in_the_way(stores, also, began):
    """Why nothing may be changed now: somebody uses one of these stores or of the folders ``also``, or nobody can tell. [] = nothing. ``began``: when it was begun to look through them"""
    wrong = [f"{f.path}: its server runs" for f in stores if f.runs()]
    try:
        host = _read(f"{PROC}/2/comm").strip() == b"kthreadd"
    except OSError:
        host = False
    if not host:
        wrong.append("this is not the host itself, but a container: from here nobody can see who uses the folders")
    else:
        used, closed = users({f.id for f in stores} | {(st.st_dev, st.st_ino) for f in also if os.path.isdir(f) for st in (os.stat(f),)})
        wrong += used
        if closed:
            wrong.append(f"{closed} processes do not let themselves be looked at: call it as root")
    newest = max((f.changed for f in stores), default=0)
    if began - newest < MOMENT_S:
        wrong.append(f"a conversation was written {ago(newest)}: if a server has just ended, wait for a minute")
    return wrong


def refused(wrong, asked=True):
    print("Nothing has been changed, and nothing will be:" if asked else "As long as this is so nothing will be changed:")
    for w in wrong:
        print(f"  {w}")
    return 1


def too_large(f, limits):
    """Why a server of a build before would remove conversations of this store at its start; "" = it would not. ``limits``: {name: bytes}, what its start command allows"""
    limit = limits.get(f.name)
    if limit is None and f.was is not None and f.room <= f.was or limit is not None and f.room <= limit:
        return ""
    need = -(-f.room // (1 << 30)) + 1
    why = f"--limit says {limit / (1 << 30):.4g} GiB" if limit is not None else f"it came with {f.was / (1 << 30):.1f} GiB" if f.was is not None else "nobody has noted with how much it came"
    return (f"{f.path} holds {f.room / (1 << 30):.1f} GiB, and {why}: a server of a build before removes at its start what is beyond its own limit, the oldest conversations first. "
            f"Set the limit in its start command to {need} GiB or more (FLLIPER_FORMHP_L3D_GIB, DISK_GIB in the start scripts, max_size for a store of files), then say so: --limit {f.name}={need}")


def back(pot, names, limits=None):
    """Whatever --join has done to these stores (none named: to all) is undone."""
    limits = limits or {}
    names, began = {os.path.basename(n.rstrip("/")) for n in names}, time.time()
    every = [Folder(x) for x in folders(pot)]
    some = [f for f in every if (f.name in names if names else f.came or f.made)]
    wrong = [f"{n}: no store of this name is in {pot}" for n in sorted(names - {f.name for f in some})]
    for f in some:
        if not f.came and not f.made:                 # (its server may have begun a new one since, and moved the one that came aside)
            old = [o.name for o in every if o.came and o.name.startswith(f.name + ASIDE[0])]
            wrong.append(f"{f.path}: --join has done nothing to it" + (f"; what it brought here is called {', '.join(old)} now, and goes back by that name" if old else ""))
    wrong += [f"{f.path} cannot go back: {f.came} is there" for f in some if f.came and os.path.lexists(f.came)]
    wrong += [f"{f.path} cannot go back: the folder {os.path.dirname(f.came)} is not there" for f in some if f.came and not os.path.isdir(os.path.dirname(f.came))]
    wrong += [f"--limit {n}: no store of this name goes back" for n in sorted(set(limits) - {f.name for f in some})]
    wrong += [why for f in some for why in (too_large(f, limits),) if why]
    wrong += in_the_way(some, [pot, *(os.path.dirname(f.came) for f in some if f.came)], began) if some else []
    if wrong:
        return refused(wrong)
    if not some:
        print("Nothing to do.")
    for f in some:
        if f.came:
            os.rename(f.path, f.came)
            print(f"{f.path} -> {f.came}")
        at = os.path.join(f.came or f.path, HELD)
        if f.made:
            os.unlink(at)
        else:                                         # (a server had made it: as empty as it was)
            os.truncate(at, 0)
        print(f"{f.name}: only its own server makes room in it")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    how = p.add_mutually_exclusive_group()
    how.add_argument("--join", action="store_true", help="do it; without it nothing is changed")
    how.add_argument("--back", action="store_true", help="undo it")
    p.add_argument("--limit", metavar="STORE=GIB", action="append", default=[], help="with --back: what the start command that goes on with this store allows it")
    p.add_argument("pot", metavar="POT_DIR")
    p.add_argument("more", metavar="FOLDER", nargs="*")
    a, began = p.parse_args(argv), time.time()
    pot, limit = os.path.realpath(a.pot), float(os.environ.get("POT_GB") or 280)
    if a.back:
        limits = {}
        for x in a.limit:
            name, _eq, gib = x.rpartition("=")
            try:
                limits[os.path.basename(name.rstrip("/"))] = int(float(gib) * (1 << 30))
            except ValueError:
                name = ""
            if not name:
                p.error(f"--limit {x}: it is STORE=GIB, for example --limit nc-direct=200")
        return back(pot, a.more, limits)
    if a.limit:
        p.error("--limit goes with --back")
    if not os.path.isdir(pot):
        if not a.more or not os.path.isdir(os.path.dirname(pot)):
            print(f"{pot} is not there")
            return 2
        here = []
    else:
        here = [Folder(f) for f in folders(pot)]
    there = []
    for f in a.more:
        f = os.path.realpath(f)
        one = Folder(f) if os.path.isdir(f) and f != pot else None
        if one is None or one.joins and os.path.dirname(f) == pot:
            print(f"{f} is not there, or it is part of {pot} already")
            return 2
        there += [one] if one.joins else [Folder(x) for x in folders(f)]
    moves = [f for f in there if f.joins]
    all_of_it = sum(f.bytes for f in [*here, *moves] if f.counts)

    print(f"{pot}: {len(here)} folder{'s'[:len(here) != 1]}, {sum(f.bytes for f in here if f.counts) / 1e9:.1f} GB of conversations")
    for f in here:
        print(f"  {f.name:<44} {f.bytes / 1e9:7.1f} GB  {f.what}{', last used ' + ago(f.used) if f.joins and f.used else ''}{'' if not f.joins else ': takes part already' if f.held else ': joins'}{f' (--back takes it to {f.came})' if f.came else ''}")
    for f in there:
        print(f"  {f.path:<44} {f.bytes / 1e9:7.1f} GB  {f.what}{', last used ' + ago(f.used) if f.joins and f.used else ''}{': moves to ' + pot + ', and joins' if f.joins else ''}")
    if 0 < limit * 1e9 < all_of_it:
        print(f"Together {all_of_it / 1e9:.1f} GB, and the pot is {limit:.0f} GB: the next server to start makes room, and what was not used for the longest time goes first.")

    wrong = in_the_way([f for f in [*here, *there] if f.joins], [pot, *a.more, *{os.path.dirname(f.path) for f in moves}], began)
    names = [f.name for f in moves]
    wrong += [f"{f.path} cannot move: {pot} has a folder of this name" for f in moves if f.name in {x.name for x in here} or names.count(f.name) > 1]
    wrong += [f"{f.path} cannot move: it lies on another disk" for f in moves if f.id[0] != os.stat(pot if os.path.isdir(pot) else os.path.dirname(pot)).st_dev]
    if wrong:
        return refused(wrong, a.join)
    todo = [f for f in [*here, *moves] if f.joins and not f.held]
    if not todo and not moves:
        print("Nothing to do.")
        return 0
    if not a.join:
        print("No server uses them. Nothing has been changed: with --join it is done.")
        return 0

    def note(f):
        """Into its L3_HELD: what is being done to it."""
        at, what = os.path.join(f.path, HELD), {**({} if f.held else {"made": True}), **({"from": f.came} if f.came else {}), "room": f.room}
        fd = os.open(at, os.O_WRONLY | (os.O_APPEND if f.held else os.O_CREAT | os.O_EXCL), 0o644)
        try:
            os.write(fd, (json.dumps(what) + "\n").encode())
        finally:
            os.close(fd)
        if os.geteuid() == 0 and not f.held:
            os.chown(at, *f.owner)                    # (whoever's server it is has to open it)

    stay = []
    if moves and not os.path.isdir(pot):
        os.mkdir(pot)
        if os.geteuid() == 0:                         # (whoever starts the servers has to write there: who had the folder they lay in)
            st = os.stat(os.path.dirname(moves[0].path))
            os.chown(pot, st.st_uid, st.st_gid)
    for f in moves:
        to, at, f.came = os.path.join(pot, f.name), os.path.join(f.path, HELD), f.path
        had = os.path.getsize(at) if f.held else 0
        note(f)                                       # (first: whatever ends this command, --back knows the way of all that have moved)
        try:
            os.rename(f.path, to)
        except OSError as exc:
            stay.append(f)
            os.truncate(at, had) if f.held else os.unlink(at)
            print(f"{f.path} stays where it is: {exc.strerror}")
            continue
        print(f"{f.path} -> {to}")
        print(f"{f.name} takes part")
    for f in todo:
        if f not in moves:
            note(f)
            print(f"{f.name} takes part")
    return 1 if stay else 0


if __name__ == "__main__":
    sys.exit(main())
