# SPDX-License-Identifier: Apache-2.0
"""scripts/serve/adopt_store.py: a server goes on with the conversations another start command of the same model has left.

Both servers are the real file backend (HiCacheFile, its evictor, its journal, the launcher's look at the folder), each with the name and the identity its start command gives it. The old one's pages are written by the real writer, with
their sums. Held here: the new one finds every page and state of the old one and READS them, each with the sum of its new name; whatever it does then, the old store keeps every file as it is; what does not fit is named and nothing
is done; and the way back leaves both as they were. Made-up folders, CPU only. The bytes a clone shares on XFS are copied here (``tool``): the file system of a test cannot do it."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import errno
import hashlib
import importlib.util
import json
import os
import struct
import sys
import zlib
from pathlib import Path

import pytest

from flliper.srt.mem_cache import l3_key_rule
from flliper.srt.mem_cache.storage.file import pageio
from test_hicache_by_age_1229 import HOUR, INDEX, KV, STATE, Files, chain, clock  # noqa: F401 -- (the fixture)

SERVE = Path(__file__).resolve().parents[4] / "scripts/serve"
IDENTITY = {"model_config_sha1": "c0", "weights_fp": "f0", "kv_cache_dtype": "fp8_e4m3", "kv_cell": "int8g64", "generation": "706", "form_kv": "", "rope": "yarn 4", "rope_apply": "merge-v1", "override_p": "0a", "override_d": "0a"}
LAUNCHER = {**IDENTITY, "model_path": "/mnt/models/Model-NVFP4", "profile": "nextflash", "vision": "transient"}
PACKED = {**IDENTITY, "model_path": "/m", "profile": "", "vision": ""}
FORMAT = {"generation": 1, "kv": "int8_g64", "page": 64, "state": "float32"}


def rank(digest):
    return {"l3_rank_identity": {"model_identity": digest, "override_sha": "0a", "weights_fp": "f0"}, "l3_rank_format": dict(FORMAT)}


@pytest.fixture
def tool(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SERVE))
    out = []
    for name in ("join_pot", "adopt_store"):
        sys.modules.pop(name, None)
        spec = importlib.util.spec_from_file_location(name, SERVE / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, m)
        spec.loader.exec_module(m)
        out.append(m)
    (tmp_path / "proc/2").mkdir(parents=True)                             # (a host nothing runs on)
    (tmp_path / "proc/2/comm").write_text("kthreadd\n")
    (tmp_path / "proc/2/cmdline").write_text("")
    monkeypatch.setattr(out[0], "PROC", str(tmp_path / "proc"))
    monkeypatch.setattr(out[0], "MOMENT_S", -(1 << 62))
    monkeypatch.setattr(out[1], "clone", lambda to, frm: os.write(to, os.pread(frm, 1 << 24, 0)))
    monkeypatch.setattr(out[1], "KEPT_FREE", 0)                           # (the disk of a test may be small)
    monkeypatch.setattr(out[1], "SPARE", 0)
    return out[1]


def written(p):
    """This page by the store's own writer, which leaves its sum in the file: of the bytes, and of the name the file has now."""
    import torch

    at, some = p.stat(), torch.full((p.stat().st_size,), 0x11, dtype=torch.uint8)
    p.unlink()
    n = some.numel()
    assert pageio.load().write_pages([str(p)], [n], [((0, n),)], [some.data_ptr()], True)[0] == 0 and len(os.getxattr(p, "user.flliper.sum")) == 24
    os.utime(p, ns=(at.st_atime_ns, at.st_mtime_ns))


class Two:
    """What a launcher's server has left, and the store of the packed one, which has run once."""

    def __init__(self, mp, clock, top):
        self.old = Files(mp, clock, top / "l3-qwen/nf/l3-nextflash-Model-NVFP4-7a21029da6", "Model_NVFP4-x", "00112233445566aa", **rank("aa"))
        (self.old.root / "L3_IDENTITY.json").write_text(json.dumps(LAUNCHER))
        self.old.start()
        self.talks = [self.old.say((chain(x, 6), {2, 4, 6}), after=HOUR) for x in "abc"]
        for p in [p for p in self.old.root.rglob("*.bin") if ".mamba" not in p.name]:
            written(p)
        for p in self.old.root.rglob("*.mamba*.bin"):                      # (each state of its own, with its sums)
            what = hashlib.sha256(p.name.encode()).digest() * (STATE // 32)
            at = p.stat()
            p.write_bytes(what)
            Path(f"{p}.crc706").write_text(json.dumps({"crc32": zlib.crc32(what), "total": STATE}))
            os.utime(p, ns=(at.st_atime_ns, at.st_mtime_ns))
        self.old.stop()
        self.new = Files(mp, clock, top / "l3-topf/conversations", "Model", "ffeeddccbbaa0099", **rank("bb"))
        (self.new.root / "L3_IDENTITY.json").write_text(json.dumps(PACKED))
        self.new.start()
        self.own = self.new.say((chain("own", 3), {3}))
        self.new.stop()

    def args(self, *how):
        return [*how, str(self.old.root), str(self.new.root)]


@pytest.fixture
def two(clock, monkeypatch, tmp_path):  # noqa: F811
    t = Two(monkeypatch, clock, tmp_path)
    yield t
    t.old.stop()
    t.new.stop()


def marks(p):
    return tuple((n, os.getxattr(p, n)) for n in sorted(os.listxattr(p)) if n.startswith("user."))


def everything(root, times=True):
    return {str(p.relative_to(root)): (p.stat().st_ino, hashlib.sha256(p.read_bytes()).hexdigest(), marks(p), p.stat().st_mtime_ns if times else 0) for p in sorted(root.rglob("*")) if p.is_file()}


def test_the_new_server_goes_on_with_all_of_them(tool, two, capsys):
    """MUTANTS: a hard link instead of a twin (the sum in the file then speaks of the old name, and every page is put aside as damaged) / the sum is taken over as it is (the same) / no sum is written (nobody would notice a byte that
    has changed)."""
    import torch

    was, own = everything(two.old.root), everything(two.new.root)
    assert tool.main(two.args()) == 0 and everything(two.old.root) == was and everything(two.new.root) == own
    said = capsys.readouterr().out
    assert "They fit" in said and "18 pages, 18 indexes of pages, 9 states get a twin" in said and "Nothing has been changed" in said
    assert tool.main(two.args("--adopt")) == 0 and everything(two.old.root) == was
    new = two.new.start()
    assert [new.depths(t) for t in two.talks] == [[2, 4, 6]] * 3 and new.depths(two.own) == [3]
    new.books_are_right()
    buf, read = torch.zeros(KV, dtype=torch.uint8), pageio.load().sum_counts()
    for t in two.talks:
        for h in t[0]:
            buf.zero_()
            assert new.be.get(h, buf) is not None and int(buf[0]) == 0x11 == int(buf[-1])
    now = pageio.load().sum_counts()
    assert now["right"] - read["right"] == 18 and now["wrong"] == read["wrong"] and now["bare"] == read["bare"]
    for h in two.talks[0][0]:                                             # (the index pages by their own name as well)
        q = new.root / h[:2] / f"{h}.qsa_indexer{new.sfx}.bin"
        assert struct.unpack("<IIQQ", os.getxattr(q, "user.flliper.sum"))[3] == tool.fnv(q.name) and q.stat().st_size == INDEX
    for p in two.old.root.rglob("*.mamba*.bin"):
        name = p.name.replace(two.old.sfx, new.sfx)
        q = new.root / name[:2] / name
        assert q.read_bytes() == p.read_bytes() and json.loads(Path(f"{q}.crc706").read_text())["crc32"] == zlib.crc32(q.read_bytes())
    new.stop()
    new.start()                                                           # (and the start behind it finds no orphans)
    assert [new.depths(t) for t in two.talks] == [[2, 4, 6]] * 3 and everything(two.old.root) == was


def test_whatever_the_new_server_does_the_old_store_keeps_every_file(tool, two):
    was = everything(two.old.root, times=False)
    assert tool.main(two.args("--adopt")) == 0
    new = two.new.start()
    new.say((two.talks[0][0], two.talks[0][1]), after=HOUR)                 # (it is used, and goes on)
    new.say((chain("more", 4, two.talks[0][0]), {2, 4, 6, 10}), after=HOUR)
    before = set(new.there())
    new.start(cap=int(new.bytes() * 0.7))                                  # (some of it goes)
    new.makes_room()
    assert set(new.there()) < before
    with new.ev._lock:
        stem = next(s for s in new.ev._lru if ".mamba" not in s)
    os.rename(new.be._sharded_path(stem), str(new.be._sharded_path(stem)) + ".l3-bad")      # (what it does with a page that is damaged)
    some = next(p for p in new.root.rglob("*.bin") if "user.flliper.twin" in os.listxattr(p))
    with open(some, "r+b") as f:                                            # (nothing of the kind is done; and if it were: a twin is a file of its own)
        f.write(b"another")
    new.stop()
    assert everything(two.old.root, times=False) == was
    old = two.old.start()
    assert [old.depths(t) for t in two.talks] == [[2, 4, 6]] * 3, "and its own server finds all of it"


def test_the_way_back(tool, two, capsys):
    was, own = everything(two.old.root), {k: v for k, v in everything(two.new.root).items() if ".bin" in k}
    assert tool.main(two.args("--adopt")) == 0
    new = two.new.start()
    new.stop()
    assert tool.main(two.args("--back")) == 0 and "45 twins have gone" in capsys.readouterr().out
    assert everything(two.old.root) == was and {k: v for k, v in everything(two.new.root).items() if ".bin" in k} == own
    new.start()
    new.books_are_right()
    assert new.depths(two.own) == [3] and not any(new.depths(t) for t in two.talks)
    new.stop()
    assert tool.main(two.args("--back")) == 0 and "Nothing to do" in capsys.readouterr().out
    assert tool.main(two.args("--adopt")) == 0 == tool.main(two.args("--adopt")) and "Nothing to do" in capsys.readouterr().out


def test_a_file_the_new_server_has_written_itself_stays_on_the_way_back(tool, two):
    """The same page, computed again: no twin. MUTANT: --back goes by the name alone."""
    assert tool.main(two.args("--adopt")) == 0
    h = two.talks[0][0][0]
    p = two.new.root / h[:2] / f"{h}{two.new.sfx}.bin"
    p.unlink()
    p.write_bytes(b"\x11" * KV)
    assert tool.main(two.args("--back")) == 0
    assert p.exists() and not (two.new.root / h[:2] / f"{h}.qsa_indexer{two.new.sfx}.bin").exists()


def test_a_disk_that_cannot_do_it_is_named_and_nothing_is_done(tool, two, capsys, monkeypatch):
    def no(to, frm):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(tool, "clone", no)
    was = everything(two.old.root), everything(two.new.root), sorted(p.name for p in two.new.root.iterdir())
    assert tool.main(two.args("--adopt")) == 1 and "XFS with reflink=1 and btrfs do" in capsys.readouterr().out
    assert (everything(two.old.root), everything(two.new.root), sorted(p.name for p in two.new.root.iterdir())) == was


def test_with_little_room_on_the_disk_nothing_is_done(tool, two, capsys, monkeypatch):
    """A server keeps 32 GiB free by letting files go, and a twin gives none back while the first one is there: it would let all of them go, one after the other."""
    assert (32 << 30, 48 << 30) == tuple(int(x) for x in _as_shipped())
    monkeypatch.setattr(tool, "KEPT_FREE", 1 << 60)
    was = everything(two.old.root), everything(two.new.root)
    for how in ((), ("--adopt",)):
        assert tool.main(two.args(*how)) == 1 and "none of them gives room back as long as" in capsys.readouterr().out
    assert (everything(two.old.root), everything(two.new.root)) == was
    assert tool.main(two.args("--back")) == 0                             # (that asks for no room)


def _as_shipped():
    """What a server keeps free, and what this command wants to see, as they stand in the script."""
    space = {}
    line = next(s for s in (SERVE / "adopt_store.py").read_text().splitlines() if s.startswith("KEPT_FREE, SPARE = "))
    exec(line, space)
    return space["KEPT_FREE"], space["KEPT_FREE"] + space["SPARE"]


@pytest.mark.skipif(os.geteuid() != 0, reason="only root gives files away")
def test_the_twins_belong_to_whoever_has_the_new_store(tool, two):
    os.chown(two.new.root, 12345, 12346)
    assert tool.main(two.args("--adopt")) == 0
    twins = [p for p in two.new.root.rglob("*") if p.is_file() and "user.flliper.twin" in os.listxattr(p)]
    assert len(twins) == 54 and {(p.stat().st_uid, p.stat().st_gid) for p in twins} == {(12345, 12346)}
    os.chown(two.new.root, 0, 0)


def test_it_is_broken_off_and_done_again(tool, two, monkeypatch):
    """The disk is full, or somebody ends it: no half a file, no state without its pages, and the next time does the rest."""
    real, left = tool.clone, [30]

    def some(to, frm):
        left[0] -= 1
        if left[0] < 0:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(to, frm)

    monkeypatch.setattr(tool, "clone", some)
    with pytest.raises(OSError):
        tool.main(two.args("--adopt"))
    assert not list(two.new.root.rglob("*.tmp.*")) and not [p for p in two.new.root.rglob("*.mamba*.bin") if p.name[:64] in {h for t in two.talks for h in t[0]}]
    monkeypatch.setattr(tool, "clone", real)
    assert tool.main(two.args("--adopt")) == 0
    new = two.new.start()
    assert [new.depths(t) for t in two.talks] == [[2, 4, 6]] * 3


def test_a_page_whose_sum_speaks_of_another_file_stays_out(tool, two, capsys):
    p = _one(two.old.root, "")
    os.setxattr(p, "user.flliper.sum", struct.pack("<IIQQ", 0x314D5553, 1, KV, 7))
    assert tool.main(two.args("--adopt")) == 0 and "1 pages stay out, their own sums speak of other files" in capsys.readouterr().out
    assert not (two.new.root / p.name[:2] / p.name.replace(two.old.sfx, two.new.sfx)).exists()
    for p in two.old.root.rglob("*.bin"):
        if ".mamba" not in p.name:
            os.setxattr(p, "user.flliper.sum", struct.pack("<IIQQ", 0x314D5553, 1, KV, 7))
    assert tool.main(two.args("--back")) == 0 and capsys.readouterr()
    assert tool.main(two.args("--adopt")) == 1 and "of a kind this command does not know" in capsys.readouterr().out


def test_a_page_without_a_sum_gets_none(tool, two):
    """Pages of the first builds have none; the server reads them as they are."""
    p = _one(two.old.root, "")
    os.removexattr(p, "user.flliper.sum")
    assert tool.main(two.args("--adopt")) == 0
    q = two.new.root / p.name[:2] / p.name.replace(two.old.sfx, two.new.sfx)
    assert [n for n, _v in marks(q)] == ["user.flliper.twin"] and q.stat().st_mtime_ns == p.stat().st_mtime_ns


def _identity(root, **what):
    p = root / "L3_IDENTITY.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), **what}))


def _one(root, end):
    return next(p for p in sorted(root.rglob("*.bin")) if (".mamba" in p.name) == (end == ".mamba") and (".qsa_indexer" in p.name) == (end == ".qsa_indexer"))


@pytest.mark.parametrize("what, why", [
    ("other weights", "they differ in weights_fp: 'f0' and 'f1'"), ("another cell", "they differ in kv_cell"), ("another rope", "they differ in rope"), ("something new", "they differ in moe_act: 'int8;s16' and None"),
    ("no identity", "nobody can read its identity"), ("another format", "they differ in page (L3_FORMAT.json): 64 and 32"), ("no format", "has no L3_FORMAT.json"), ("other sizes", "their pages are not of one size"),
    ("a state is damaged", "has not the sums that lie beside it"), ("a state is short", "has not the sums that lie beside it"), ("side by side", "they lie side by side"), ("nothing to compare with", "has no states yet to compare with"),
    ("never run", "does not say what its files are called"), ("its server runs", "its server runs"), ("the same names", "both have the same names already")])
def test_what_does_not_fit_is_named_and_stays(tool, two, capsys, what, why):
    old, new = two.old.root, two.new.root
    if what == "other weights":
        _identity(new, weights_fp="f1")
    elif what == "another cell":
        _identity(old, kv_cell="")
    elif what == "another rope":
        _identity(new, rope="none")
    elif what == "something new":                                         # (a field nobody has heard of yet counts)
        _identity(old, moe_act="int8;s16")
    elif what == "no identity":
        (old / "L3_IDENTITY.json").write_text("{")
    elif what == "another format":
        (new / "L3_FORMAT.json").write_text(json.dumps({**FORMAT, "page": 32}))
    elif what == "no format":
        (old / "L3_FORMAT.json").unlink()
    elif what == "other sizes":
        p = _one(old, "")
        p.write_bytes(b"x" * (KV + 4096))
    elif what in ("a state is damaged", "a state is short"):
        p = max(old.rglob("*.mamba*.bin"), key=lambda p: p.stat().st_mtime_ns)
        b, at = bytearray(p.read_bytes()), p.stat()
        b[1000] ^= 1
        p.write_bytes(bytes(b))
        os.utime(p, ns=(at.st_atime_ns, at.st_mtime_ns))
        if what == "a state is short":
            Path(f"{p}.crc706").write_text(json.dumps({"crc32": 0, "total": STATE - 1}))
    elif what == "side by side":
        os.rename(old, new.parent / old.name)
        two.old.root = old = new.parent / old.name
    elif what == "nothing to compare with":
        for p in new.rglob("*.mamba*"):
            p.unlink()
    elif what == "never run":
        for p in new.glob("L3_SUFFIXES*.json"):
            p.unlink()
    elif what == "its server runs":
        two.old.start()
    elif what == "the same names":
        for p in old.glob("L3_SUFFIXES*.json"):
            p.write_text((new / p.name).read_text())
    was = everything(old), everything(new)
    for how in ((), ("--adopt",)):
        assert tool.main(two.args(*how)) == 1 and why in capsys.readouterr().out
        assert (everything(old), everything(new)) == was


def test_files_of_the_rule_before_are_taken_and_those_of_older_ones_are_not(tool, two, capsys):
    """RED before, and not for the command's sake: the pages of the rule before were only renamed here, with the sum of their old name in them, and such a page stays out."""
    old, new = two.old, two.new
    talk = two.talks[0]
    for p in list(old.root.rglob("*.bin*")):
        if p.name[:64] in talk[0][:2]:                                    # (stored by the build before, each page with the sum of its own name)
            p = p.rename(p.with_name(p.name.replace("_R6.bin", "_R5.bin")))
            if ".mamba" not in p.name:
                written(p)
        elif p.name[:64] in two.talks[2][0]:                              # (nobody reads them any more)
            p.rename(p.with_name(p.name.replace("_R6.bin", "_R3.bin")))
    said = (tool.main(two.args("--adopt")), capsys.readouterr().out)
    assert said[0] == 0 and "15 files no server reads under this name stay out" in said[1] and "their own sums speak of other files" not in said[1]
    new.start()
    there = {p.name for p in new.root.rglob("*.bin")}
    assert {f"{h}{k}{new.sfx[:-1]}5.bin" for h in talk[0][:2] for k in ("", ".qsa_indexer")} <= there and not [n for n in there if "_R3." in n]
    assert all(new.be.exists(h) for h in talk[0]) and not any(new.be.exists(h) for h in two.talks[2][0])
    import torch

    buf, read = torch.zeros(KV, dtype=torch.uint8), pageio.load().sum_counts()
    for h in talk[0][:2]:                                                 # (and the server reads them, each against the sum of its new name)
        buf.zero_()
        assert new.be.get(h, buf) is not None and int(buf[0]) == 0x11 == int(buf[-1])
    now = pageio.load().sum_counts()
    assert now["right"] - read["right"] == 2 and now["wrong"] == read["wrong"] and now["bare"] == read["bare"]


def test_it_knows_what_the_server_knows(tool):
    assert tool.READ == (l3_key_rule.RULE, *l3_key_rule.GOOD_RULES) and INDEX and KV
