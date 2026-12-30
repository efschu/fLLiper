# SPDX-License-Identifier: Apache-2.0
"""The copy of kept pages from host RAM to the disk store (``HiCacheFile._arena_copy_pages_to_disk``), done for all of them at once.

It runs on a thread of the process that launches the kernels. A call out of Python lets go of the interpreter's lock and has to get it back, so:

* 400 pages take as many calls into C and to the disk as 40, whether they are written, or lie on the disk already and only become the youngest;
* what is on the disk, in the journal, the index and the LRU behind it is what page by page gives, for any mixture of pages that are there, on the disk, being written, nowhere, or refused for want of room;
* no page keeps a reference, one that went while it was asked for none either;
* a store with too little room goes page by page and lets the oldest go, as ever.
"""
from __future__ import annotations

import collections
import os
import random
import shutil
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt.mem_cache import l3_key_rule
from flliper.srt.mem_cache.canonical_page_store import MARKER_SUFFIX, PART_SUFFIX
from flliper.srt.mem_cache.hicache_storage import HiCacheFile, page_shard
from flliper.srt.mem_cache.storage.file import lru_file_evictor as lfe
from flliper.srt.mem_cache.storage.file import pageio
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena
from flliper.srt.mem_cache.storage.file.l3_index import L3Index
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
SB, SFX = 4096, "_Qwen_898fe1bf"


def _store(tmp, name, cap=1 << 40, monkeypatch=None, again=False):
    monkeypatch.setenv("FLLIPER_HICACHE_FILE_BACKEND_MAX_SIZE", str(cap))
    monkeypatch.setenv("FLLIPER_HICACHE_FILE_BACKEND_MIN_FREE_SPACE", "4096")
    monkeypatch.setattr(lfe, "check_store_cap_fundable", lambda *a, **k: None)
    root = tmp / name
    root.mkdir(exist_ok=again)
    be = object.__new__(HiCacheFile)
    be.file_path, be._known_shards, be._legacy_flat = str(root), set(), False
    be._key_geom, be.metadata_cache, be.dcp_owner_mode = {"is_mla_model": False}, None, False
    be._canonical_kv_extents = be.canonical_qsa_page = be.canonical_mamba_blob = be.canonical_draft_page = None
    be.kv_config_suffix = be.config_suffix = SFX
    be._kv_config_suffix_is_group_wide, be._config_suffix_is_group_wide = True, False
    be._canonical_probe_mismatch = lambda: None
    be._evictor = lfe.LRUFileEvictor(str(root), SFX, tp_rank=0, writes_shared_keys=True, path_for_stem=be._existing_path, iter_existing=be._iter_existing_files)
    be._evictor.max_size_bytes = cap                       # (not clamped to what the test's disk holds)
    be._l3idx, be._l3idx_tried = L3Index(str(tmp / f"{name}{'.again' if again else ''}.idx"), cap=1 << 14), True
    be._evictor.l3_index = be._l3idx
    return be


def _names(n, tag="a"):
    return [f"{i % 256:02x}{tag}{i:05x}" + "9f" * 20 + SFX for i in range(n)]


def _put(arena, stems, done=True):
    got = arena.claim_slots(stems, [SB] * len(stems))
    assert all(g[1] == 0 for g in got)
    for s, g in zip(stems, got):
        arena.slot_view(g[0], SB)[:] = _bytes(s)
    if done:
        assert arena.complete_slots([g[0] for g in got], [g[2] for g in got], [(0, SB)] * len(got)) == [1] * len(got)
    return {s: g[0] for s, g in zip(stems, got)}


def _bytes(stem):
    return (stem.encode() * SB)[:SB]


def _refs(arena):
    out = (np.ctypeslib.ctypes.c_int64 * 6)()
    getattr(arena._lib, "lib", arena._lib).arena_layout(arena.slots, arena.slot_bytes, out)
    hb, first = int(out[0]), int(out[3])
    return np.frombuffer(arena._mm, dtype=np.uint32, count=arena.slots * hb // 4, offset=first).reshape(arena.slots, hb // 4)[:, 1].copy()


@pytest.fixture
def arena(tmp_path):
    a = ShmArena(str(tmp_path / "arena.bin"), SB, 700)
    yield a
    a.close()


class Counted:
    def __init__(self, lib, calls):
        self.__dict__.update(lib=lib, calls=calls)

    def __getattr__(self, name):
        f = getattr(self.lib, name)

        def call(*a):
            self.calls.append(name)
            return f(*a)

        return call


def _counting(monkeypatch, be, arena):
    calls: list = []
    monkeypatch.setattr(arena, "_lib", Counted(arena._lib, calls))
    monkeypatch.setattr(be._l3idx, "_lib", Counted(be._l3idx._lib, calls))
    pio = pageio.load()
    monkeypatch.setattr(pio, "_lib", Counted(pio._lib, calls))
    for name in ("stat", "write", "statvfs", "utime", "makedirs"):
        monkeypatch.setattr(os, name, lambda *a, _f=getattr(os, name), _n=name, **k: (calls.append(_n), _f(*a, **k))[1])
    return calls


def _journal(be):
    """(what, bytes, page) of its lines, in their order; the time is the file's."""
    lines = open(be._evictor._journal.path).read().split("\n")[1:-1]
    return [(op, int(size), stem) for op, _t, size, stem in (ln.split(" ") for ln in lines)]


def _look(be):
    ev = be._evictor
    files = {os.path.relpath(os.path.join(d, f), be.file_path): open(os.path.join(d, f), "rb").read() for d, _s, fs in os.walk(be.file_path) for f in fs if f.endswith((".bin", "706"))}
    return dict(files=files, lru=list(ev._lru.items()), pending=set(ev._pending_writes), total=ev._total_bytes)


def test_as_many_calls_for_400_pages_as_for_40(tmp_path, arena, monkeypatch):
    be, stems = _store(tmp_path, "first", monkeypatch=monkeypatch), _names(2, tag="e")
    _put(arena, stems)
    be._arena_copy_pages_to_disk(arena, stems)                                 # (the library is told of its switches once in a process)
    seen = []
    for k, n in enumerate((40, 400)):
        be, stems = _store(tmp_path, f"s{n}", monkeypatch=monkeypatch), _names(n, tag="ab"[k])
        _put(arena, stems)
        with monkeypatch.context() as m:
            calls = _counting(m, be, arena)
            r = be._arena_copy_pages_to_disk(arena, stems)
            writing = collections.Counter(calls)
            assert r["written"] == n and r["bytes"] == n * SB and r["on_disk"] == r["absent"] == 0
            calls.clear()
            r = be._arena_copy_pages_to_disk(arena, stems)
            assert r["on_disk"] == r["refreshed"] == n and r["written"] == 0
        seen.append((writing, collections.Counter(calls)))
    assert seen[0] == seen[1]
    assert sum(seen[0][0].values()) <= 13 and sum(seen[0][1].values()) <= 4, seen


def _page_by_page(be, arena, stems):
    """The copy as it was before, one page behind the other, with the bookkeeping's calls for one page."""
    out, on = collections.Counter(), be._stat_stems(stems)
    for s in stems:
        if s in on:
            out["on_disk"] += 1
            be._evictor.touch(s, be._sharded_path(s))
    asked = []
    for s in stems:
        if s in on:
            continue
        (slot, state), = arena.find_slots([s])
        if slot < 0 or state != 2:
            out["missing" if slot < 0 else "busy"] += 1
        elif be._evictor.reserve(s, SB, key=s):
            asked.append((s, slot))
    for s, slot in asked:
        be._ensure_shard_dir(be._sharded_path(s))
        st, = pageio.load().write_pages([be._sharded_path(s)], [SB], [((0, SB),)], [arena.slot_ptr(slot)], False)
        assert st in (0, 2)
        be._evictor.commit(s, written=st == 0)
        out["written"] += 1
    return out


@pytest.mark.parametrize("seed", range(8))
def test_what_it_leaves_behind_is_what_page_by_page_leaves(tmp_path, arena, monkeypatch, seed):
    rnd = random.Random(seed)
    stems = _names(160)
    kind = {s: rnd.choice(["here", "here", "here", "disk", "other", "file", "lost", "claimed", "nowhere"]) for s in stems}
    cap = 90 * SB if seed in (3, 4, 5) else 1 << 40                            # (a store that cannot hold them all)
    _put(arena, [s for s in stems if kind[s] in ("here", "disk", "other", "file", "lost")])
    _put(arena, [s for s in stems if kind[s] == "claimed"], done=False)
    seen = []
    for way in ("one by one", "at once"):
        be = _store(tmp_path, way.replace(" ", "_"), cap=cap, monkeypatch=monkeypatch)
        be._evictor.pause_background_eviction(reason="walk")
        old = _names(40, tag="c")
        for s in old + [s for s in stems if kind[s] in ("disk", "lost")]:
            assert be._evictor.reserve(s, SB, key=s)
            be._ensure_shard_dir(be._sharded_path(s))
            open(be._sharded_path(s), "wb").write(_bytes(s))
            be._evictor.commit(s)
        for s in (s for s in stems if kind[s] == "lost"):                     # its file went, the LRU has not heard of it
            os.remove(be._sharded_path(s))
            be._l3idx.remove([s])
        for s in (s for s in stems if kind[s] in ("file", "other")):          # there, and the LRU has not heard of it
            be._ensure_shard_dir(be._sharded_path(s))
            open(be._sharded_path(s), "wb").write(_bytes(s))
        be._l3idx.add([s for s in stems if kind[s] == "other"])               # ... the index has: the other group wrote it
        if seed > 5:                                                          # (a disk with room for less than one page more)
            be._evictor._fs_stats = lambda least=be._evictor.min_free_bytes: (1 << 50, least + SB // 2)
        r = _page_by_page(be, arena, stems) if way == "one by one" else be._arena_copy_pages_to_disk(arena, stems)
        look = _look(be)
        ops = collections.defaultdict(list)
        for op, size, stem in _journal(be):
            ops[op].append((size, stem))
        seen.append(({k: r[k] for k in ("on_disk", "written", "missing", "busy")}, look, dict(ops), [be._l3idx.has(stems + old)]))
        assert not _refs(arena).any()
        assert not look["pending"] and look["total"] == sum(b for _s, b in look["lru"]) and not any(f.endswith("706") for f in look["files"])
        for path, got in look["files"].items():
            assert got == _bytes(os.path.basename(path)[:-4])
    assert seen[0] == seen[1]
    assert seen[1][0]["missing"] == sum(k == "nowhere" for k in kind.values()) and seen[1][0]["busy"] == sum(k == "claimed" for k in kind.values())
    assert (seen[1][0]["written"] == 0) == (seed > 5)


def test_before_the_first_file_changes_every_page_is_announced(tmp_path, arena, monkeypatch):
    be, stems = _store(tmp_path, "s", monkeypatch=monkeypatch), _names(30)
    _put(arena, stems)
    seen, real = [], pageio.load().write_names

    def look(*a):
        seen.append((set(be._evictor.in_flight()), _journal(be), _look(be)["files"]))
        status, when, size = real(*a)
        os.remove(be._sharded_path(stems[7]))                                  # (taken by another start's evictor before anybody looks)
        return status, when, [-1 if i == 7 else SB + 512 * i for i in range(30)]      # (what they occupy is the disk's business)

    monkeypatch.setattr(pageio.load(), "write_names", look)
    be._arena_copy_pages_to_disk(arena, stems)
    assert seen == [(set(stems), [("R", SB, s) for s in stems], {})]
    assert [x[1:] for x in _journal(be) if x[0] == "C"] == [(SB + 512 * i, s) for i, s in enumerate(stems) if i != 7]
    assert be._evictor._lru == {s: SB + 512 * i * (i != 7) for i, s in enumerate(stems)}
    assert be._evictor._total_bytes == sum(be._evictor._lru.values()) and not be._evictor.in_flight()


def test_a_page_that_goes_while_it_is_asked_for_is_left_alone(tmp_path, arena, monkeypatch):
    """Freed and taken by another page between the look and the reference: the place is COMPLETE again and gives a reference."""
    be, stems = _store(tmp_path, "s", monkeypatch=monkeypatch), _names(8)
    at = _put(arena, stems)
    real = arena._lib

    class Late(Counted):
        def __getattr__(self, name):
            if name == "arena_ref_slots_mask" and not self.calls:
                self.calls.append(name)
                arena.free_slots([at[stems[3]]], reason="test")
                spare = _put(arena, _names(arena.slots - 7, tag="d"))
                assert at[stems[3]] in spare.values()
            return getattr(self.lib, name)

    monkeypatch.setattr(arena, "_lib", Late(real, []))
    slots, took = arena.pin_stems(stems)
    assert took.tolist() == [i != 3 for i in range(8)] and _refs(arena).sum() == 7
    arena.unpin(slots[took])
    assert not _refs(arena).any()
    monkeypatch.setattr(arena, "_lib", Late(real, ["once"]))
    r = be._arena_copy_pages_to_disk(arena, stems)
    assert (r["written"], r["missing"], r["busy"]) == (7, 1, 0) and stems[3] not in be._stat_stems(stems)


def test_the_references_are_given_back_when_the_disk_fails(tmp_path, arena, monkeypatch):
    be, stems = _store(tmp_path, "s", monkeypatch=monkeypatch), _names(20)
    _put(arena, stems)
    with monkeypatch.context() as m:
        m.setattr(pageio.load(), "write_names", lambda *a: (_ for _ in ()).throw(OSError(28, "no space")))
        with pytest.raises(OSError):
            be._arena_copy_pages_to_disk(arena, stems)
    assert not _refs(arena).any()
    with monkeypatch.context() as m:                                          # some of the files cannot be written: their pages are asked for again
        real = pageio.load().write_names

        def half(*a):
            status, when, size = real(*a)
            return [4 if i % 2 else st for i, st in enumerate(status)], when, size

        m.setattr(pageio.load(), "write_names", half)
        r = be._arena_copy_pages_to_disk(arena, stems)
    assert r["written"] == 10 and set(be._evictor._lru) == set(stems[::2]) and not be._evictor._pending_writes and not _refs(arena).any()


@pytest.mark.parametrize("dies", ["before the first file", "between two files", "behind the last file", "in the middle of the lines", "behind the lines"])
def test_a_server_that_dies_in_the_middle_leaves_nothing_to_find_that_is_not_whole(tmp_path, arena, monkeypatch, dies):
    """The next start puts its index together from the journals: every page in it has a file with all its bytes, and every such file is in it."""
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_EPOCH", "100")
    be, old, stems = _store(tmp_path, "s", monkeypatch=monkeypatch), _names(5, tag="e"), _names(256)
    _put(arena, old + stems)
    be._arena_copy_pages_to_disk(arena, old)
    child = os.fork()
    if not child:
        try:
            pio, write, wrote = pageio.load(), os.write, []

            def names(root, some, total, at, fsync):
                if dies == "before the first file":
                    os._exit(9)
                k = 100 if dies == "between two files" else len(some)
                out = type(pio).write_names(pio, root, some[:k], total, at[:k], fsync)
                if k < len(some):
                    path = be._sharded_path(some[k])
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    open(path + PART_SUFFIX, "wb").write(_bytes(some[k])[: SB // 2])
                    os._exit(9)
                return out

            def lines(fd, data):
                wrote.append(data[:1])
                if data[:1] == b"C" and dies == "in the middle of the lines":
                    write(fd, data[: len(data) // 2])                           # (somewhere in a line)
                    os._exit(9)
                return write(fd, data)

            pio.write_names = names
            os.write = lines
            if dies == "behind the last file":
                be._evictor.commit_many = lambda pages: os._exit(9)
            be._l3idx.add = lambda some: os._exit(9)
            be._arena_copy_pages_to_disk(arena, stems)
        finally:
            os._exit(3)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 9
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_EPOCH", "200")
    new = _store(tmp_path, "s", monkeypatch=monkeypatch, again=True)
    whole = {s for s in old + stems if os.path.exists(new._sharded_path(s)) and open(new._sharded_path(s), "rb").read() == _bytes(s)}
    there = {f[:-4] for _d, _s, fs in os.walk(new.file_path) for f in fs if f.endswith(".bin")}
    assert set(new._evictor._lru) == whole == there and set(old) <= whole
    assert len(whole) == 5 + {"before the first file": 0, "between two files": 100}.get(dies, 256)
    assert new._evictor._total_bytes == sum(new._evictor._lru.values()) >= len(whole) * SB
    r = new._arena_copy_pages_to_disk(arena, stems)                            # ... and the rest gets its copy now
    assert r["written"] == 256 and set(new._stat_stems(stems)) == set(stems) and all(open(new._sharded_path(s), "rb").read() == _bytes(s) for s in stems)


@pytest.mark.parametrize("way", ["drop", "lock"])
def test_a_write_that_ends_behind_a_finding_about_its_list_leaves_no_readable_file(tmp_path, arena, monkeypatch, way):
    """The state slots or page lists the page was computed with were found damaged while it was under way (formhp_pool_rebuild)."""
    from flliper.srt import formhp_pool_rebuild as PR

    be, stems = _store(tmp_path, "s", monkeypatch=monkeypatch), _names(12)
    _put(arena, stems)
    monkeypatch.setattr(PR, "_NEW", {})
    monkeypatch.setattr(PR, "_RECENT", collections.deque())
    monkeypatch.setattr(PR, "_LATE", {stems[5]: way, "another": way})
    be._arena_copy_pages_to_disk(arena, stems)
    assert PR._LATE == {"another": way}
    others = [s for s in stems if s != stems[5]]
    assert set(be._stat_stems(stems)) == set(others) and not os.path.exists(be._sharded_path(stems[5]))
    assert [x[2] for x in _journal(be) if x[0] == "C" and x[2] != l3_key_rule.locked(stems[5], 0)] == others      # (a locked file has a line of its own)
    assert stems[5] not in be._evictor._lru and not be._evictor._pending_writes and be._l3idx.has(stems) == [s != stems[5] for s in stems]
    assert [k for _t, k in PR._NEW[id(be._evictor)][1]] == others == [k for _t, _s, k in PR._RECENT]
    more = _names(6, tag="b")                                                  # ... and nothing is found: all of them are on the list of what was written
    _put(arena, more)
    PR._LATE.clear()
    (open_ := be._sharded_path(more[2])) and os.makedirs(os.path.dirname(open_), exist_ok=True)
    open(open_, "wb").write(_bytes(more[2]))                                   # (but for one that was there)
    be._arena_copy_pages_to_disk(arena, more)
    assert [k for _t, k in PR._NEW[id(be._evictor)][1]] == others + more[:2] + more[3:] == [k for _t, _s, k in PR._RECENT]


def test_a_page_counts_as_written_and_as_no_longer_under_way_in_one_step(tmp_path, arena, monkeypatch):
    """Who looks for what must go (take_back, on another thread) finds each page on one of the two lists."""
    from flliper.srt import formhp_pool_rebuild as PR

    be, stems = _store(tmp_path, "s", monkeypatch=monkeypatch), _names(40)
    _put(arena, stems)
    monkeypatch.setattr(PR, "_NEW", {})
    monkeypatch.setattr(PR, "_LATE", {})
    seen, real = [], PR.note_written_many

    def note(store, *a):
        got = threading.Thread(target=lambda: seen.append(set(store.in_flight())))
        got.start()
        got.join(0.2)                                                          # (it waits for the lock, or finds them all under way)
        seen.append("listed")
        r = real(store, *a)
        threads.append(got)
        return r

    threads: list = []
    monkeypatch.setattr(PR, "note_written_many", note)
    be._arena_copy_pages_to_disk(arena, stems)
    threads[0].join(5)
    assert seen == ["listed", set()]


def test_pages_go_to_the_disk_by_name_as_they_do_by_path(tmp_path, arena):
    pio, stems = pageio.load(), _names(30) + ["zzz" + SFX, "0G" + SFX, "x"]
    n, slots = len(stems), list(_put(arena, stems).values())
    one, many = str(tmp_path / "one"), str(tmp_path / "many")
    path = lambda root, s: os.path.join(root, page_shard(s), s + ".bin")      # noqa: E731
    for root in (one, many):
        for s in (stems if root == one else (stems[4], stems[7])):            # (by name the folder is made where it is missing)
            os.makedirs(os.path.dirname(path(root, s)), exist_ok=True)
        open(path(root, stems[4]), "wb").write(b"x" * SB)                     # there already
        open(path(root, stems[7]) + PART_SUFFIX, "wb").write(b"y" * 100)       # a writer before us died in it
        open(path(root, stems[7]) + MARKER_SUFFIX, "wb").write(b"half")
    a = pio.write_pages([path(one, s) for s in stems], [SB] * n, [((0, SB),)] * n, arena.slot_ptrs(slots), False)
    status, when, size = pio.write_names(many + "/", stems, SB, arena.slot_ptrs(slots), False)
    assert a == status == [2 if i == 4 else 0 for i in range(n)] and pio.write_names(many, [], SB, [], False) == ([], [], [])
    tree = lambda root: sorted(os.path.relpath(os.path.join(d, f), root) for d, _s, fs in os.walk(root) for f in fs)      # noqa: E731
    assert tree(one) == tree(many) == sorted(os.path.relpath(path(one, s), one) for s in stems)
    for i, s in enumerate(stems):
        assert oct(os.stat(os.path.dirname(path(many, s))).st_mode) == oct(os.stat(os.path.dirname(path(one, s))).st_mode)
        assert open(path(many, s), "rb").read() == open(path(one, s), "rb").read() == (b"x" * SB if i == 4 else _bytes(s))
        assert pio.sum_files([path(many, s)], SB) == pio.sum_files([path(one, s)], SB)
        st = os.stat(path(many, s))
        assert abs(when[i] - st.st_mtime) < 1e-5 and size[i] == lfe.LRUFileEvictor._allocated_size(st) and oct(st.st_mode) == oct(os.stat(path(one, s)).st_mode)
    assert pio.stat_names(many, stems + ["00none"]) == [SB] * n + [-1] and pio.stat_names(many, []) == []
    for s in stems:
        os.utime(path(many, s), (1000, 1000))
    pio.touch_names(many, stems[:3] + ["00none"])
    assert [os.stat(path(many, s)).st_mtime > 1000 for s in stems] == [i < 3 for i in range(n)]


def test_what_the_disk_refuses_is_said_page_by_page(tmp_path, arena):
    pio, stems = pageio.load(), _names(4)
    slots, root = list(_put(arena, stems).values()), str(tmp_path / "store")
    assert pio.write_names(root, stems, SB, arena.slot_ptrs(slots), False) == ([4] * 4, [0.0] * 4, [-1] * 4)      # no such store: it is not made
    os.makedirs(root)
    open(os.path.join(root, page_shard(stems[1])), "w").close()               # a file where the folder should be
    long = "00" + "x" * 5000
    status, _when, size = pio.write_names(root, stems[:3] + [long], SB, arena.slot_ptrs(slots), False)
    assert status == [0, 4, 0, 4] and [s >= SB for s in size] == [True, False, True, False] and pio.stat_names(root, [long]) == [-1]


def test_the_folder_of_a_page_is_its_first_two_hex_digits():
    digits = "0123456789abcdef"
    assert {page_shard(a + b + "rest") for a in digits for b in digits} == {a + b for a in digits for b in digits}
    assert {page_shard(s) for s in ("", "0", "z", "zz", "g0", "0g", "AB", "0 ", "\u06600")} == {"zz"}


def test_the_lines_of_one_write_have_each_page_s_time_and_size(tmp_path):
    from flliper.srt.mem_cache.storage.file import store_journal as sj

    rnd, t = random.Random(3), 1.7e9
    pages = []
    for i in range(900):
        t += rnd.choice([0, 0, 1e-5, 4e-4, 1e-3, 0.2])
        pages.append((t, rnd.choice([SB, SB, SB, 8192]), f"{i:04x}" + "p" * rnd.randrange(90)))
    j, k = sj.JournalWriter(str(tmp_path), "many", 1), sj.JournalWriter(str(tmp_path), "one", 1)
    j.write_each("C", pages)
    for t, size, stem in pages:
        k.write("C", t, size, stem)
    a, b = (open(x.path).read().split("\n")[1:-1] for x in (j, k))
    assert a == b and len(a) == 900
    j.write_each("C", [])
    assert open(j.path).read().count("\n") == 901


def test_no_file_is_older_than_its_announcement(tmp_path, arena, monkeypatch):
    """The next start sorts the lines by their time; the disk's clock goes in steps and is behind the other one."""
    from flliper.srt.mem_cache.storage.file import store_journal as sj

    be, stems = _store(tmp_path, "s", monkeypatch=monkeypatch), _names(300)
    _put(arena, stems)
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 0.004)                  # (as far ahead as it can be)
    be._arena_copy_pages_to_disk(arena, stems)
    at = {op: {} for op in "RC"}
    for op, t, _size, stem in (ln.split(" ") for ln in open(be._evictor._journal.path).read().split("\n")[1:-1]):
        at[op][stem] = float(t)
    assert set(at["R"]) == set(at["C"]) == set(stems) and all(at["R"][s] <= at["C"][s] for s in stems)
    recs, _boot = sj.parse_lines(open(be._evictor._journal.path, "rb").read())
    unsure: list = []
    items: dict = {}
    sj.replay(items, sorted(recs, key=lambda r: r[0]), stat_size=lambda s: None, open_intents=unsure)
    assert not unsure and set(items) == set(stems)
