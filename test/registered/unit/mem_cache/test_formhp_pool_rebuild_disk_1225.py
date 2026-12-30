# SPDX-License-Identifier: Apache-2.0
"""qwen-1225 (FORMHP-POOL-REBUILD): a page that stands twice in a free list has had two owners, and what one of them wrote was copied under the other's name -- into host RAM and onto the disk, where it is found again
by that name whatever becomes of the tree. A finding takes those copies away, too: all of host RAM, and of the disk what this server wrote since the lists were last counted and right. Where they had not been counted
and right yet in this start, nothing is deleted: its files are locked, under a name nobody reads. No file of another start is touched.

The server is test_formhp_run_wrong_cells_1224's: the real tree, lists, release and host arena, and a small model whose every token depends on every K/V cell. Here it has a disk: real files, the real index over them
(``LRUFileEvictor``). Which files are whose is asked of the real store as a whole (``HiCacheFile``), of each of its writers and over several starts. CPU only."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_pool_rebuild as R
from flliper.srt.mem_cache import hicache_storage as HS
from flliper.srt.mem_cache import l3_key_rule as rule
from flliper.srt.mem_cache import l3_write_behind as WB
from flliper.srt.mem_cache.allocator import free_trail as FT
from flliper.srt.mem_cache.storage.file import pageio
from flliper.srt.mem_cache.storage.file.lru_file_evictor import LRUFileEvictor
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _load(name):
    spec = importlib.util.spec_from_file_location("_t_of_" + name, os.path.join(os.path.dirname(__file__), name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


WC = _load("test_formhp_run_wrong_cells_1224")
STARTS = _load("test_formhp_l3_read_both_rules_1225")
ARENAS = _load("test_l3_reuse_after_restart_0928")
world = STARTS.world                                                                     # (the fixture)
PS, IDENTITY = WC.PS, "0123456789abcdef"
SUFFIX = f"_M_{rule.named(IDENTITY)}"
BOTH = ("pages", "states")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    from flliper.srt.managers import schedule_batch as SB
    from flliper.srt.runtime_context import get_context

    monkeypatch.delenv(R.ENV, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FEW_PIECES", "0")                              # (pages off the head of the list: which one gets two owners is this file's to say)
    monkeypatch.setattr(SB, "get_parallel", lambda: types.SimpleNamespace(tp_rank=1))
    ctx = get_context()
    monkeypatch.setattr(ctx, "_server_args", ctx._server_args)
    R.reset_for_tests(), FT.reset_for_tests()
    yield
    R.reset_for_tests(), FT.reset_for_tests()


def _store(d, on_evict=None, cap=10 ** 9, **k):
    d = str(d)
    return LRUFileEvictor(d, SUFFIX, tp_rank=0, writes_shared_keys=True, scan_suffixes=(SUFFIX,), old_suffixes=tuple(f"_M_{i}" for i in rule.older(rule.named(IDENTITY))),
                          extra_config={"max_size": str(cap)} if cap else {}, on_evict=on_evict,
                          iter_existing=lambda: ((n[:-4], os.stat(os.path.join(d, n))) for n in sorted(os.listdir(d)) if n.endswith(".bin")), **k)


def _write(store, name, data=b"\7" * 512):
    assert store.reserve(name, len(data), key=name, owner_writes_whole_file=False)
    with open(os.path.join(store.file_path, name + ".bin"), "wb") as f:
        f.write(data)
    store.commit(name)


def _files(store):
    return {n[:-4] for n in os.listdir(store.file_path) if n.endswith(".bin")}


def _bodies(store):
    return {n: open(os.path.join(store.file_path, n + ".bin"), "rb").read() for n in _files(store)}


def _noted(store):
    return [n for _t, n in R._NEW.get(id(store), (store, ()))[1]]


def _counted(what=BOTH):
    for x in what:
        R.note_clean(x)


class House(WC.House):
    """... with a disk: every page that reached host RAM is written there under the same name, and read back from there when host RAM has it no more."""

    def __init__(self, tmp_path):
        super().__init__(tmp_path)
        (tmp_path / "l3").mkdir()
        self.disk = _store(tmp_path / "l3")

    def copy_to_host(self):
        way = list(self.under_way)
        super().copy_to_host()
        for stem, _slots in way:
            page = WC.House._from_host(self, stem)
            if page is not None and WB.quiet_reason() is None and stem + SUFFIX not in _files(self.disk):
                _write(self.disk, stem + SUFFIX, page.tobytes())

    def _from_host(self, stem):
        page = super()._from_host(stem)
        if page is None and stem + SUFFIX in _files(self.disk):
            self.disk_reads = getattr(self, "disk_reads", 0) + 1
            return np.fromfile(os.path.join(self.disk.file_path, stem + SUFFIX + ".bin"), np.int64)
        return page


def _two_owners(tmp_path, seen="in the list", counted=BOTH):
    """Before the accident one conversation is read and the lists are counted (``counted``: which of them, and right). Then a page stands twice in the list; two conversations run beside each other, each gets it, the second writes over the first one's cells.
    ``seen``: where the idle check finds the damage: another page still stands twice in the list, or none does and the tree has the page in both conversations. -> (house, the conversations with what comes next in each)"""
    h, talks = House(tmp_path), {}
    old, x, y = WC._text(1, 6 * PS + 20), WC._text(2, 5 * PS + 9), WC._text(3, 7 * PS + 30)
    out, _req = h.ask(old)
    talks["old"] = old + out + WC._text(9, 30)
    assert _files(h.disk) == set(_noted(h.disk)) and len(_noted(h.disk)) >= 5
    _counted(counted)
    assert bool(_noted(h.disk)) is (counted != BOTH)
    kv = h.alloc
    rx = h.begin(x)
    twice = int(h.row(rx)[2 * PS]) // PS                                                 # its third page stands on the list a second time ...
    free, need = torch.cat((kv.free_pages, kv.release_pages)), (len(y) + 64 + PS - 1) // PS
    kv.free_pages, kv.release_pages = torch.cat((free.new_tensor([twice]), free[: need - 1])), free[:0]
    ry = h.begin(y)                                                                      # ... and the second one gets it, too
    assert not kv.free_pages.numel() and twice in (h.row(rx)[: len(x)] // PS) and twice in (h.row(ry)[: len(y)] // PS)
    kv.free_pages = torch.cat((free[need - 1:], *([free[-1:]] if seen == "in the list" else [])))      # the rest, and in it one that nobody takes, twice
    h.copy_to_host()                                                                     # the first one's third page: the second one's cells under the first one's name
    for name, req, text in (("x", rx, x), ("y", ry, y)):
        h.write_on(req, 6)
        talks[name] = text + WC.python_way(text, 6) + WC._text(8, 30)
        h.finish(req)
    h.copy_to_host()
    return h, talks


def _found(h):
    """The idle check's look at the lists."""
    FT.diagnose(h.alloc, tree=h.cache)


def _ask(h, talks):
    got = {}
    for name in ("old", "x", "y"):
        h.disk_reads = 0
        out, req = h.ask(talks[name])
        got[name] = (out == WC.python_way(talks[name], 24), req.from_tree, req.from_host - PS * h.disk_reads, PS * h.disk_reads)
    return got


@pytest.mark.parametrize("seen", ["in the list", "in the tree"])
def test_behind_a_page_with_two_owners_everybody_reads_right_cells(tmp_path, caplog, seen):
    h, talks = _two_owners(tmp_path, seen)
    before = {s for s in _files(h.disk)}
    _found(h)
    assert ("sit in the free lists TWICE" if seen == "in the list" else "in TWO nodes of the tree") in caplog.text
    assert R.closed() and R.disk_waits() == "lists-lost" and WB.quiet_reason() == "lists-lost"
    with caplog.at_level("INFO"):
        assert h.tick(100.0) is True
    assert not R.closed() and WB.quiet_reason() is None and len(h.arena.complete_census()[0]) == 0
    left = _files(h.disk)
    old = {h._stem(talks["old"][: p + PS]) + SUFFIX for p in range(0, 6 * PS, PS)}
    assert left and left < before and left <= old                                        # what stood there at the clean count is there, nothing else
    st = R.status()
    assert st["files"] == len(before) - len(left) > 8 and st["host_pages"] > 0
    said = re.findall(r"; (\d+) file\(s\) this server wrote from \d\d:\d\d:\d\dZ to \d\d:\d\d:\d\dZ off the disk \(the lists were last counted and right at \d\d:\d\d:\d\dZ\)", caplog.text)
    assert said == [str(st["files"])] and said[0] in st["said_files"]
    got = _ask(h, talks)
    assert {k: v[0] for k, v in got.items()} == {"old": True, "x": True, "y": True} and got["old"][3] == PS * len(left) and got["x"][1:] == (0, 0, 0)
    assert R.lost("again") and R.status()["files"] == 0                                  # the next finding counts anew


@pytest.mark.parametrize("counted", [(), ("pages",), ("states",)], ids=["nothing", "the pages alone", "the states alone"])
def test_before_the_first_clean_count_the_files_are_locked_and_none_is_deleted(tmp_path, caplog, counted):
    """Nobody can say since when the lists are wrong. So no file goes -- and none is read again: what this start wrote gets a name no server asks for."""
    h, talks = _two_owners(tmp_path, counted=counted)
    before, total = _bodies(h.disk), h.disk._total_bytes
    _found(h)
    with caplog.at_level("INFO"):
        assert h.tick(100.0) is True and not R.closed()
    locked = {rule.locked(n): b for n, b in before.items()}
    assert _bodies(h.disk) == locked and all(n.endswith(f"_M_{IDENTITY}{rule.LOCKED}") for n in locked) and len(locked) == len(before) > 12
    assert h.disk._total_bytes == total and set(h.disk._lru) == set(h.disk._old_stems) == set(locked)      # they count, and go first when room is needed
    said = re.findall(r"; (\d+) file\(s\) this server wrote from \d\d:\d\d:\d\dZ to \d\d:\d\d:\d\dZ LOCKED on the disk: no server reads them any more, nothing was deleted \(the lists had not been counted and right once "
                      r"in this start\)", caplog.text)
    assert said == [str(len(before))] and R.status()["files"] == len(before)
    got = _ask(h, talks)
    assert {k: (v[0], v[3]) for k, v in got.items()} == {"old": (True, 0), "x": (True, 0), "y": (True, 0)}
    h.copy_to_host()
    anew = _files(h.disk) - set(locked)
    assert len(anew) > 12 and all(n.endswith(SUFFIX) for n in anew) and {n: b for n, b in _bodies(h.disk).items() if n in locked} == locked      # they are written anew, beside the locked ones
    assert R.lost("again") and R._ST["files"] == "drop"                                  # (the lists made anew have been counted: from here on it is known)


def test_the_line_says_how_many_from_when_to_when(monkeypatch):
    """Pages and states have a turn of their own: what counts is the last moment at which both had been right."""
    t = types.SimpleNamespace(now=0.0)
    monkeypatch.setattr(R, "time", types.SimpleNamespace(monotonic=lambda: t.now, time=lambda: 1_700_000_000.0 + t.now, gmtime=time.gmtime, strftime=time.strftime))
    at = lambda x: time.strftime("%H:%M:%SZ", time.gmtime(1_700_000_000.0 + x))          # noqa: E731
    asked, gone = [], {"early", "b", "d"}                                                # c is not there any more, e is still being written
    store = types.SimpleNamespace(drop_named=lambda names, lock: (asked.append((list(names), lock)), ([n for n in names if n in gone], [n for n in names if n == "e"]))[1])

    def write(x, name):
        t.now = x
        assert R.note_written(store, name) == ""

    write(70, "early")
    t.now = 80
    R.note_clean("pages")
    assert _noted(store) == ["early"]                                                    # (one of the two is not enough)
    t.now = 90
    R.note_clean("states")
    assert _noted(store) == []                                                           # right at 80 and at 90: up to 80 nothing is in question
    write(95, "b")
    t.now = 100
    R.note_clean("pages")
    assert _noted(store) == ["b"]                                                        # (the states were last right at 90)
    write(110, "c"), write(120, "d"), write(130, "e")
    t.now = 140
    R.lost("a page twice")
    R.note_clean("states"), R.note_clean("pages")                                        # nothing is right while a finding is mended
    assert R._clear_files() == (2, 1) and asked == [(["b", "c", "d", "e"], False)] and _noted(store) == ["e"]
    R._ST["off_disk"] = 2
    assert R._said_files() == f"; 2 file(s) this server wrote from {at(95)} to {at(120)} off the disk (the lists were last counted and right at {at(90)})"
    gone.add("e")
    store.drop_named = lambda names, lock: (list(names), [])
    assert R._clear_files() == (1, 0) and R._ST["span"] == (95, 130) and _noted(store) == []
    R._ST["off_disk"] = 0
    assert R._said_files() == f"; no file on the disk that this server wrote since (the lists were last counted and right at {at(90)})"


def test_where_no_store_tells_what_it_writes_nothing_is_said_of_files():
    """FORMHP-L3D keeps its own book: the line must not say that it wrote none."""
    R.lost("a page twice")
    assert R._ST["files"] == "lock" and R._clear_files() == (0, 0) and R._said_files() == ""


@pytest.mark.parametrize("kept", ["host RAM", "the disk"])
def test_mutant_a_copy_that_stays_is_read_again(tmp_path, monkeypatch, kept):
    """What the clean-up did before: the tree alone. Either kind of copy brings the wrong cells back into the first one's conversation."""
    h, talks = _two_owners(tmp_path)
    if kept == "host RAM":
        monkeypatch.setattr(R, "_empty_host", lambda sched, force: (0, 0))
    else:
        monkeypatch.setattr(R, "_clear_files", lambda force: (0, 0))
    _found(h)
    assert h.tick(100.0) is True
    got = _ask(h, talks)
    assert got["x"][0] is False and got["old"][0] is True and got["x"][2 if kept == "host RAM" else 3] >= 3 * PS


def test_wrong_cells_leaves_the_disk_as_it_is(tmp_path):
    """There the disk's writers have waited for the look at the RUN's first round: what is on it is right."""
    h, _talks = _two_owners(tmp_path)
    before = _files(h.disk)
    R.wrong_cells("a RUN went on from another request's length")
    assert R.disk_waits() == "wrong-cells" and h.tick(100.0) is True
    assert _files(h.disk) == before and len(h.arena.complete_census()[0]) == 0 and R.disk_waits() == "wrong-cells" and R.status()["files"] == 0


def test_wrong_cells_while_another_finding_is_mended_still_empties_host_ram(tmp_path):
    h, _talks = _two_owners(tmp_path)
    _found(h)
    R._ST["host"] = False
    assert R.wrong_cells("and a RUN, too") is True and R._ST["host"] is True and R.disk_closed()
    assert h.tick(100.0) is True and len(h.arena.complete_census()[0]) == 0


def test_a_file_still_being_written_keeps_the_door_closed(tmp_path):
    """... that was written before, had left the disk and is stored once more at this moment."""
    h, _talks = _two_owners(tmp_path)
    assert h.disk.reserve("late" + SUFFIX, 512, key="late" + SUFFIX, owner_writes_whole_file=False)
    R.note_written(h.disk, "late" + SUFFIX)
    _found(h)
    assert h.tick(100.0) is False and R.closed() and set(R._LATE) == {"late" + SUFFIX} == set(_noted(h.disk)) and R.status()["n"] == 0
    with open(os.path.join(h.disk.file_path, "late" + SUFFIX + ".bin"), "wb") as f:
        f.write(b"\1" * 512)
    h.disk.commit("late" + SUFFIX)
    assert "late" + SUFFIX not in _files(h.disk) and not R._LATE and h.tick(100.1) is True and not _noted(h.disk) and R.status()["n"] == 1


def test_a_disk_that_hangs_does_not_keep_the_door_closed_for_ever(tmp_path):
    h, _talks = _two_owners(tmp_path)
    name = "late" + SUFFIX
    assert h.disk.reserve(name, 512, key=name, owner_writes_whole_file=False)
    _found(h)
    assert h.tick(100.0) is False and h.tick(100.0 + R.HELD_S / 2) is False and R.closed()
    assert h.tick(100.0 + R.HELD_S) is True and not R.closed() and set(R._LATE) == {name}
    h.disk.abort(name)
    assert not R._LATE


def test_the_very_first_write_of_a_start_is_judged_too(tmp_path):
    """The store behind the tree's controller is asked, whether it has told of a file before or not."""
    h, name = House(tmp_path), "first" + SUFFIX
    assert h.disk.reserve(name, 512, key=name, owner_writes_whole_file=False) and not R._NEW
    R.lost("a page twice")
    assert h.tick(100.0) is False and R._LATE == {name: "lock"}
    with open(os.path.join(h.disk.file_path, name + ".bin"), "wb") as f:
        f.write(b"\1" * 512)
    h.disk.commit(name)
    assert _files(h.disk) == {rule.locked(name)} and h.tick(100.1) is True


def test_a_write_that_ends_between_the_two_looks_is_judged_once(tmp_path, monkeypatch):
    """The names under way are asked first, the list is cleared behind that: a file entered in between is on the list, and the next one of that name is a file like any other."""
    h, _talks = _two_owners(tmp_path)
    name = "late" + SUFFIX
    assert h.disk.reserve(name, 512, key=name, owner_writes_whole_file=False)
    _found(h)
    real, asked = h.disk.in_flight, []

    def in_flight():
        got = real()
        if not asked:
            asked.append(got)
            with open(os.path.join(h.disk.file_path, name + ".bin"), "wb") as f:
                f.write(b"\1" * 512)
            h.disk.commit(name)
        return got

    monkeypatch.setattr(h.disk, "in_flight", in_flight)
    n = len(_noted(h.disk))
    assert h.tick(100.0) is True and asked == [[name]] and name not in _files(h.disk) and not R._LATE and R.status()["files"] == n + 1
    _write(h.disk, name)
    assert name in _files(h.disk) and _noted(h.disk) == [name]


def _slow_write(h):
    """A write is under way, and its page in host RAM held, when the door opens again. -> the name, its path"""
    slot = int(h.arena.complete_census()[0][0])
    h.arena.ref_slots([slot], +1)
    name = "slow" + SUFFIX
    assert h.disk.reserve(name, 512, key=name, owner_writes_whole_file=False)
    _found(h)
    assert h.tick(100.0) is False and R.closed() and h.disk.in_flight() == [name] and not R._LATE      # his page is still held
    assert h.tick(100.0 + R.HELD_S) is True and not R.closed() and set(R._LATE) == {name}
    return name, os.path.join(h.disk.file_path, name + ".bin")


@pytest.mark.parametrize("counted", [BOTH, ()], ids=["counted", "not counted yet"])
def test_a_write_that_outlasts_the_clean_up_is_read_by_nobody(tmp_path, caplog, counted):
    """The writer holds a page of host RAM until its file is entered. Whoever holds one for too long loses it; his file goes when he is through with it, not into somebody's answer."""
    h, _talks = _two_owners(tmp_path, counted=counted)
    name, path = _slow_write(h)
    total, files = h.disk._total_bytes - 512, _files(h.disk)
    with open(path, "wb") as f:
        f.write(b"\1" * 512)
    h.disk.commit(name)
    assert not os.path.exists(path) and name not in h.disk._lru and not h.disk.in_flight() and not R._LATE and not _noted(h.disk)
    assert ("1 more file off the disk" if counted else "1 more file LOCKED") in caplog.text
    if counted:
        assert _files(h.disk) == files and h.disk._total_bytes == total
    else:
        assert _files(h.disk) == files | {rule.locked(name)} and _bodies(h.disk)[rule.locked(name)] == b"\1" * 512 and h.disk._total_bytes == total + h.disk._lru[rule.locked(name)]
    _write(h.disk, name)                                                                 # the same name again is a file like any other
    assert os.path.exists(path) and _noted(h.disk) == [name]


@pytest.mark.parametrize("end", ["it failed", "it was there already", "the sibling's was there"])
def test_a_write_that_ends_without_a_file_of_ours_is_judged_no_more(tmp_path, end):
    """The next one under that name is computed with right lists, and what was there before is not ours."""
    h, _talks = _two_owners(tmp_path)
    name, path = _slow_write(h)
    if end == "it failed":
        h.disk.abort(name)
    else:
        with open(path, "wb") as f:
            f.write(b"\5" * 512)
        h.disk.commit(name, written=False) if end == "it was there already" else h.disk.adopt_foreign(name)
        assert _bodies(h.disk)[name] == b"\5" * 512
    assert not R._LATE and not _noted(h.disk)
    if end == "it failed":
        _write(h.disk, name)
        assert os.path.exists(path) and _noted(h.disk) == [name]


def test_wrong_cells_condemns_no_write(tmp_path):
    h, _talks = _two_owners(tmp_path)
    h.arena.ref_slots([int(h.arena.complete_census()[0][0])], +1)
    assert h.disk.reserve("slow" + SUFFIX, 512, key="slow" + SUFFIX, owner_writes_whole_file=False)
    R.wrong_cells("a RUN went on from another request's length")
    assert h.tick(100.0) is False and h.tick(100.0 + R.HELD_S) is True and not R._LATE


def test_many_files_go_over_several_steps(tmp_path, monkeypatch):
    h, _talks = _two_owners(tmp_path)
    monkeypatch.setattr(R, "FILES", 4), monkeypatch.setattr(R, "FILES_S", 0.0)
    n = len(_noted(h.disk))
    _found(h)
    steps, t = 0, 100.0
    while not h.tick(t):
        steps, t = steps + 1, t + 0.01
        assert R.closed() and len(_noted(h.disk)) == n - 4 * steps and steps < 50
    assert steps == (n - 1) // 4 and R.status()["files"] == n and R.status()["n"] == 1


@pytest.mark.parametrize("lets_go_of", [0, 3])
def test_a_disk_that_does_not_let_go_keeps_the_door_closed(tmp_path, monkeypatch, lets_go_of):
    """... of any file, or of one behind some it did: no file is counted twice, and none is left out."""
    h, _talks = _two_owners(tmp_path)
    names, real, got = _noted(h.disk), os.remove, []
    _found(h)

    def refuse(path, *a, **k):
        if str(path).endswith(".bin"):
            if len(got) >= lets_go_of:
                raise PermissionError(13, "read-only", path)
            got.append(path)
        real(path, *a, **k)

    monkeypatch.setattr(os, "remove", refuse)
    if lets_go_of:
        assert h.tick(100.0) is False and R.status()["files"] == lets_go_of and _noted(h.disk) == names[lets_go_of:]
    with pytest.raises(OSError):
        h.tick(100.1)
    assert R.closed() and _noted(h.disk) == names[lets_go_of:] and R.status()["failed"] == 1 and h.tick(100.1 + R.AGAIN_S / 2) is False
    monkeypatch.setattr(os, "remove", real)
    assert h.tick(100.1 + R.AGAIN_S) is True and R.status()["files"] == len(names) and not set(names) & _files(h.disk)


# ------------------------------------------------------------------------------------------------------------------------ the store: one named file
def test_a_named_file_leaves_whatever_holds_it(tmp_path):
    gone, held = [], types.SimpleNamespace(is_pinned=lambda s: s.startswith("e"))
    st = _store(tmp_path, on_evict=gone.append, pins=held)
    page, index = "a" * 64 + SUFFIX, "a" * 64 + ".qsa_indexer" + SUFFIX
    names = [index, page, "b" * 64 + ".mamba" + SUFFIX, "e" * 64 + SUFFIX, "c" * 64 + SUFFIX]
    for x in names + ["d" * 64 + SUFFIX]:
        _write(st, x)
    st._pair_evict = True
    index_ = []
    st.l3_index = types.SimpleNamespace(remove=index_.extend, add=lambda x: None)
    book = st._anchor_book
    if book is not None:
        book.hard_protected = book.rule_held = lambda k: True                            # a running request's anchor, a rule's
    with st._lock:
        for x in names[:1] + names[3:4] + ([names[2]] if book is not None else []):
            assert st._evict_one_lru_locked(only_stem=x)[0] == "skipped", x              # an eviction leaves these where they are
    total, size = st._total_bytes, {x: st._lru[x] for x in st._lru}
    assert st.drop_named(names + ["never written" + SUFFIX]) == (names, [])
    assert _files(st) == {"d" * 64 + SUFFIX} == set(st._lru) and set(gone) == set(names) == set(index_)
    assert st._total_bytes == total - sum(size[x] for x in names) and st._evict_kind_now is None


def test_the_sibling_groups_page_stays_and_one_in_flight_comes_back(tmp_path):
    st = _store(tmp_path)
    _write(st, "own" + SUFFIX), _write(st, "theirs" + SUFFIX)
    st.adopt_foreign("theirs" + SUFFIX)
    assert st.reserve("flight" + SUFFIX, 512, key="flight" + SUFFIX, owner_writes_whole_file=False)
    assert st.drop_named(["theirs" + SUFFIX, "flight" + SUFFIX, "own" + SUFFIX]) == (["own" + SUFFIX], ["flight" + SUFFIX])
    assert _files(st) == {"theirs" + SUFFIX} and "flight" + SUFFIX in st._lru


def test_a_store_without_an_index_lets_go_of_the_file_too(tmp_path):
    """No cap: nothing is evicted there and nothing is indexed."""
    gone = []
    st = _store(tmp_path, on_evict=gone.append, cap=0)
    assert not st._eviction_enabled
    for x in ("p" + SUFFIX, "q" + SUFFIX):
        with open(os.path.join(st.file_path, x + ".bin"), "wb") as f:
            f.write(b"\1" * 64)
        st.commit(x)
    assert _noted(st) == ["p" + SUFFIX, "q" + SUFFIX]                                    # its writes are known all the same
    assert st.drop_named(["p" + SUFFIX, "not there" + SUFFIX]) == (["p" + SUFFIX], []) and _files(st) == {"q" + SUFFIX} and gone == ["p" + SUFFIX]
    assert st.drop_named(["q" + SUFFIX, "not there" + SUFFIX], lock=True) == (["q" + SUFFIX], []) and _files(st) == {rule.locked("q" + SUFFIX)} and gone[1:] == ["q" + SUFFIX]


@pytest.mark.parametrize("lock", [False, True], ids=["off the disk", "locked"])
@pytest.mark.parametrize("ours", ["the page", "its index page"])
def test_the_other_file_of_a_pair_stays(tmp_path, ours, lock):
    """A page and its index page are two files, and each is somebody's: an eviction takes both, a finding the one that is named."""
    st = _store(tmp_path)
    st._pair_evict = True
    page, index = "a" * 64 + SUFFIX, "a" * 64 + ".qsa_indexer" + SUFFIX
    _write(st, page), _write(st, index)
    mine, other = (page, index) if ours == "the page" else (index, page)
    assert st.drop_named([mine], lock=lock) == ([mine], []) and _files(st) == {other} | ({rule.locked(mine)} if lock else set()) == set(st._lru)


@pytest.mark.parametrize("lock", [False, True], ids=["off the disk", "locked"])
def test_the_checksum_file_goes_the_way_of_its_page(tmp_path, lock):
    """A state has one beside it. Left behind, it speaks against the next file of that name."""
    st = _store(tmp_path)
    name = "a" * 64 + ".mamba" + SUFFIX
    path = os.path.join(st.file_path, name + ".bin")
    _write(st, name, b"\1" * 512), HS.l3_csum_write(path, 111, 512)
    _write(st, "b" * 64 + SUFFIX)                                                        # (a page without one)
    assert st.drop_named([name, "b" * 64 + SUFFIX], lock=lock) == ([name, "b" * 64 + SUFFIX], [])
    assert HS.l3_csum_read(path) is None and not os.path.exists(path)
    to = os.path.join(st.file_path, rule.locked(name) + ".bin")
    assert HS.l3_csum_read(to) == ((111, 512) if lock else None) and os.path.exists(to) is lock
    assert len([n for n in os.listdir(st.file_path) if not n.startswith("L3_")]) == (3 if lock else 0)


def test_a_page_locked_twice_leaves_both_files(tmp_path):
    st = _store(tmp_path)
    name, index = "a" * 64 + SUFFIX, "a" * 64 + ".qsa_indexer" + SUFFIX
    for k in range(3):
        for x in (name, index):
            _write(st, x, bytes([k + 1]) * 512)
        assert st.drop_named([name, index], lock=True) == ([name, index], [])
    tail = f"_M_{IDENTITY}{rule.LOCKED}"
    assert _bodies(st) == {"a" * 64 + x + t + tail: bytes([k + 1]) * 512 for k, x in enumerate(("", ".x1", ".x2")) for t in ("", ".qsa_indexer")}
    assert all(st._is_old(n) for n in _files(st)) and set(st._old_stems) == _files(st) and st._total_bytes == sum(st._lru.values()) > 0
    with st._lock:
        while st._old_stems:
            assert st._evict_old_locked()[0] == "evicted"
    assert _files(st) == set() and st._total_bytes == 0


# ------------------------------------------------------------------------------------------------------------------------ whose file is it
WRITERS = ("the write-behind", "the write-behind, the sibling's", "a claim for room", "a parked conversation", "a batch", "one page")


@pytest.mark.parametrize("writer", WRITERS)
def test_a_file_that_was_there_already_is_not_ours(tmp_path, monkeypatch, writer):
    """Every way to the disk can meet a file it did not know of: the shared index is not filled yet, or another process was faster. It writes nothing then, and a finding does not take that file away."""
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_WRITE_BEHIND_S", "0")
    be = ARENAS._boot(tmp_path, monkeypatch, "boot1")
    if writer == "the write-behind, the sibling's":
        be._evictor = LRUFileEvictor(str(be.file_path), ARENAS.SFX, tp_rank=0, writes_shared_keys=False, path_for_stem=be._existing_path, iter_existing=be._iter_existing_files, extra_config={"max_size": "1000000"})
        be._evictor.l3_index = be._l3idx
    hashes = ARENAS._hashes("f")
    stems = [be._get_suffixed_key(h) for h in hashes]
    theirs = torch.full((ARENAS.KV_TOTAL,), 0x77, dtype=torch.uint8)
    for x in stems[:2]:                                                                  # another start's, with its checksum (one without is written again: FORMHP-L2-ROOM)
        be._ensure_shard_dir(be._new_path(x))
        assert pageio.load().write_pages([be._new_path(x)], [ARENAS.KV_TOTAL], [((0, ARENAS.KV_TOTAL),)], [theirs.data_ptr()], False) == [0]
    real, be._space_floor_bytes = be._stat_stems, 0
    monkeypatch.setattr(be, "_stat_stems", lambda asked, *a, **k: set(real(asked, *a, **k)) - set(stems[:2])), monkeypatch.setattr(be, "exists", lambda key: False)
    values = [torch.full((ARENAS.KV_TOTAL,), 0x40 + i, dtype=torch.uint8) for i in range(len(hashes))]
    if writer in WRITERS[:4]:
        ARENAS._prefill(be, hashes)
        kv = be._arenas[ARENAS.KV_TOTAL]
        if writer in WRITERS[:2]:
            be.l3_write_behind_pass()
        elif writer == "a claim for room":
            assert be.arena_secure_to_disk(kv, kv.evict_candidates(64))["written"] == len(hashes)
        else:
            assert be.arena_copy_to_disk(kv, stems)["written"] == len(hashes)
    else:
        monkeypatch.setattr(be, "_arena_dir", lambda: None)
        assert all(be._batch_set_each(hashes, values)) if writer == "a batch" else all([be.set(h, v) for h, v in zip(hashes, values)])
    of = lambda x: open(be._existing_path(x), "rb").read()                               # noqa: E731
    want = {x: bytes([0x77 if i < 2 else 0x40 + i]) * ARENAS.KV_TOTAL for i, x in enumerate(stems)}
    assert {x: of(x) for x in stems} == want
    assert {x for x in _noted(be._evictor) if ".qsa_indexer" not in x} == set(stems[2:])
    R.lost("a page twice")
    done, left = R._clear_files()
    assert done >= len(stems) - 2 and left == 0 and {x for x in stems if os.path.exists(be._existing_path(x))} == set(stems[:2]) and {x: of(x) for x in stems[:2]} == {x: want[x] for x in stems[:2]}


def _of_another_start(w):
    """What an earlier start of the same build left, and one of the build before. -> {file: (inode, bytes)}"""
    STARTS._stored_before(w, n=2)
    be = STARTS._start(w)
    for i in (2, 3):
        for k in STARTS.KINDS:
            STARTS._put(be, i, k, tag=0x10 + i)
    be._evictor._journal.sync()
    R.reset_for_tests()                                                                  # (another process)
    return {p.name: (p.stat().st_ino, p.read_bytes()) for p in w.root.rglob("*.bin")}


def _same(w, was):
    now = {p.name: p for p in w.root.rglob("*.bin")}
    return all(n in now and (now[n].stat().st_ino, now[n].read_bytes()) == x for n, x in was.items())


@pytest.mark.parametrize("counted", [BOTH, ()], ids=["counted", "not counted yet"])
def test_files_of_other_starts_stay_as_they_are(world, counted):
    """Three starts over one real store. The third reads what the first two left, writes its own and finds its lists damaged: its own files go or are locked, the others are as they were, for it and for every later start."""
    was = _of_another_start(world)
    be = STARTS._start(world)
    assert [STARTS._get(be, i) for i in range(4)] == [0x10, 0x11, 0x12, 0x13]
    _counted(counted)
    mine = [STARTS._put(be, i, k, tag=0x10 + i) for i in (4, 5) for k in STARTS.KINDS]
    assert _noted(be._evictor) == mine
    R.lost("a page twice")
    assert R._clear_files() == (len(mine), 0)
    locked = set() if counted else {rule.locked(n) for n in mine}
    files = {n[:-4] for n in was} | locked
    assert set(STARTS._files(world)) == files and _same(world, was) and be._evictor._total_bytes == STARTS._bytes(world)
    assert [STARTS._get(be, i) for i in range(6)] == [0x10, 0x11, 0x12, 0x13, None, None] and not any(be.exists(STARTS._hash(i) + k) for i in (4, 5) for k in STARTS.KINDS)
    R.reset_for_tests()                                                                  # the page is computed again and stored under its own name
    assert be.set(STARTS._hash(4), STARTS._page(0x44)) and STARTS._get(be, 4) == 0x44
    be._evictor._journal.sync()
    files |= {STARTS._name(4)}
    # the build before, started again: it reads none of it, and takes nothing away
    for _ in range(3):
        old = STARTS._start(world, before=True)
        assert set(STARTS._files(world)) == files and _same(world, was) and [STARTS._get(old, i) for i in range(6)] == [0x10, 0x11, None, None, None, None], world.said
    old._evictor._journal.sync()
    # and forward again
    be = STARTS._start(world)
    assert set(STARTS._files(world)) == files and _same(world, was) and [STARTS._get(be, i) for i in range(6)] == [0x10, 0x11, 0x12, 0x13, 0x44, None]
    assert be._evictor._total_bytes == STARTS._bytes(world) and set(be._evictor._old_stems) == locked
    with be._evictor._lock:                                                              # room is needed: these go first
        for _ in locked:
            assert be._evictor._evict_old_locked()[0] == "evicted"
        assert be._evictor._evict_old_locked()[0] is None
    assert set(STARTS._files(world)) == files - locked and _same(world, was)


def test_the_store_names_the_locked_files_in_its_record(world):
    """A start removes a file no record names. The record of the locked names is one that no earlier build writes over."""
    STARTS._start(world)
    names = json.loads((world.root / f"L3_SUFFIXES.D{rule.LOCKED}.json").read_text())["suffixes"]
    assert any(n.endswith(f"_{IDENTITY}{rule.LOCKED}") for n in names) and rule.LOCKED not in rule.GOOD_RULES and not re.fullmatch("_r[0-9]+", rule.LOCKED)


# ------------------------------------------------------------------------------------------------------------------------ the look at the tree, for pages
def test_a_page_of_the_tree_on_the_free_list_is_seen_and_taken_out(tmp_path):
    """The lists hold page ids, the tree rows: until now nobody compared them where a page is more than one row."""
    h = House(tmp_path)
    h.ask(WC._text(1, 5 * PS + 3))
    kv = h.alloc
    held = FT.tree_ids(kv, h.cache)
    assert held.numel() >= 5 and int(held.max()) <= kv.num_pages and not FT.tree_owned_free(kv, h.cache).numel()
    n = kv.available_size()
    kv.free_pages = torch.cat((kv.free_pages, held[1:3].to(kv.free_pages.dtype)))
    assert sorted(FT.tree_owned_free(kv, h.cache).tolist()) == sorted(held[1:3].tolist())
    assert "the TREE holds" in FT.diagnose(kv, tree=h.cache) and R.closed() and kv.available_size() == n and "2 of the tree's on it" in R._ST["why"]


def test_a_sound_tree_with_forks_is_no_finding(tmp_path):
    h = House(tmp_path)
    a = WC._text(1, 6 * PS + 20)
    for i, k in enumerate((1, 2, 4, 5)):                                                 # they leave the first one at different pages: its node is split
        h.ask(a[: k * PS + 1] + WC._text(20 + i, 3 * PS))
    h.ask(a), h.ask(a + WC._text(30, 2 * PS))
    assert FT.tree_ids(h.alloc, h.cache).numel() > 15 and not FT.tree_twice(h.alloc, h.cache).numel()
    assert FT.diagnose(h.alloc, tree=h.cache) is None and not R.closed() and FT.tree_ids(h.alloc, None) is None and not FT.tree_twice(h.alloc, None).numel()


# ------------------------------------------------------------------------------------------------------------------------ the clean count
def _census():
    return _load(os.path.join("..", "managers", "test_idle_census_1262"))


def _idle_check():
    """The real check of the page lists over real lists (test_idle_census_1262's)."""
    m = _census()
    alloc = m._Alloc(64)
    c = m._checker(alloc)
    return alloc, lambda: c._check_full_pool(m._stats(alloc))


def test_the_idle_check_says_when_the_lists_were_right():
    """Where they balance, what is on the disk by now counts as right. Where they do not, nothing is forgotten, and neither is it while a finding is being mended."""
    store = types.SimpleNamespace()
    alloc, check = _idle_check()
    R.note_clean("states")
    R.note_written(store, "one")
    page = alloc.free_pages[:1].clone()
    alloc.free(page)                                                                     # it is free already
    check()
    assert R.closed() and "twice on the K/V free list" in R._ST["why"] and _noted(store) == ["one"] and R._ST["files"] == "lock"
    assert check()[0] is False and _noted(store) == ["one"]                              # (the second entry is out again, the lists balance)
    R.reset_for_tests()
    R.note_written(store, "two")
    assert check()[0] is False and _noted(store) == ["two"] and not R.closed()          # (the states have not been counted yet)
    R.note_clean("states")
    assert _noted(store) == []
    R.note_written(store, "three")
    assert check()[0] is False and _noted(store) == ["three"]                            # (the states were counted before it was written)
    R.note_clean("states")
    assert _noted(store) == []


@pytest.mark.parametrize("states", ["right", "wrong", "not their turn", "there are none"])
def test_the_states_have_a_count_of_their_own(monkeypatch, states):
    """The whole idle pass: pages and states are two counts, the second one has its turn less often."""
    m = _census()
    c = m._checker(m._Alloc(64))
    monkeypatch.setattr(c, "is_hybrid_ssm", states != "there are none")
    monkeypatch.setattr(c, "tree_cache", types.SimpleNamespace(supports_mamba=lambda: True, protected_size=lambda: 0, full_protected_size=lambda: 0))
    monkeypatch.setattr(type(c), "_check_mamba_pool", lambda self, ps: (states == "wrong", "states"))
    leak, _msg = c._check_all_pools(m._stats(c.token_to_kv_pool_allocator), check_mamba=states != "not their turn")
    assert leak is (states == "wrong") and R._CLEAN["pages"] is not None and (R._CLEAN["states"] is not None) is (states in ("right", "there are none"))
    R.lost("a page twice")
    assert R._ST["files"] == ("drop" if states in ("right", "there are none") else "lock")
