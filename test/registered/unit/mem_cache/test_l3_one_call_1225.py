# SPDX-License-Identifier: Apache-2.0
"""qwen-1225 (L3-ONE-CALL): what a conversation that comes back from the disk costs AROUND its reads does not grow with its pages.

A call into C, a write and most operations of torch let go of the interpreter's lock and have to get it back; beside a busy thread of the process that takes up to the switch interval, 5 ms.

* the fill from the disk: as many calls into the arena's library for 400 pages as for 40; every page there, under one reference that was taken before the page could be evicted;
* the pages found in RAM behind the first missing one: one call for their references, and for any mixture of pages in RAM, on the disk, held, nowhere or evicted meanwhile the prefix and the references that
  page by page gives, none left behind;
* the index pages go into the shared arena in blocks, those a full arena refused get one more try behind its eviction;
* the index pages are read with as many operations of torch for 300 pages as for a handful;
* the pages a full arena could not take (read through at the load) have their files opened and closed in one call, their index files looked for and opened in one;
* the journal gets the same lines in the same order, whole lines a write; the LRU the order and the size that page by page gives.
"""
from __future__ import annotations

import collections
import importlib.util
import os
import random
import shutil
import tempfile
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.managers import cache_controller as cc
from flliper.srt.mem_cache import hicache_storage as hs
from flliper.srt.mem_cache.storage.file import store_journal as sj
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
TOTAL = 4096


def _other(name):
    spec = importlib.util.spec_from_file_location("_o_" + name, os.path.join(os.path.dirname(__file__), name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Counted:
    """The arena's C library, its calls written down by name."""

    def __init__(self, lib):
        self.__dict__.update(lib=lib, calls=[])

    def __getattr__(self, name):
        f = getattr(self.lib, name)

        def call(*a):
            self.calls.append(name)
            return f(*a)

        return call

    def count(self):
        return collections.Counter(c for c in self.calls if c != "arena_touch_progress")      # that one goes by the clock


def _refs(arena):
    """The reference count of every slot, from the arena's own headers."""
    lib = getattr(arena._lib, "lib", arena._lib)
    out = (np.ctypeslib.ctypes.c_int64 * 6)()
    lib.arena_layout(arena.slots, arena.slot_bytes, out)
    hb, first = int(out[0]), int(out[3])
    return np.frombuffer(arena._mm, dtype=np.uint32, count=arena.slots * hb // 4, offset=first).reshape(arena.slots, hb // 4)[:, 1].copy()


def _store(root, stems, missing=()):
    be = object.__new__(hs.HiCacheFile)
    os.makedirs(root)
    path = lambda st: os.path.join(root, st + ".bin")      # noqa: E731
    for i, st in enumerate(stems):
        if i not in missing:
            with open(path(st), "wb") as f:
                f.write(bytes([i % 251]) * TOTAL)
    be._existing_path = path
    be._stat_stems = lambda ss: {s: os.path.getsize(path(s)) for s in ss if os.path.exists(path(s))}
    be._arena_evict_to_disk = lambda arena, want, need=None: 0
    return be


def _right(arena, slots):
    return all(bytes(arena.slot_view(s, TOTAL)) == bytes([i % 251]) * TOTAL for i, s in enumerate(slots) if s is not None)


# ---- the fill from the disk ----------------------------------------------------------------------------------------------------------------------------------------------------------
def _fill(tmp, n):
    stems = [f"p{i:05d}" for i in range(n)]
    be = _store(os.path.join(tmp, "s"), stems)
    arena = ShmArena(os.path.join(tmp, "kv.bin"), TOTAL, n + 8)
    arena._lib = Counted(arena._lib)
    return arena, stems, lambda: hs.HiCacheFile.arena_fill_from_disk(be, arena, stems, TOTAL, prefix=True, take_ref=True)


def test_a_fill_of_ten_times_the_pages_makes_the_same_calls(tmp_path):
    seen = {}
    for n in (40, 400):
        arena, _stems, go = _fill(str(tmp_path / str(n)), n) if not os.makedirs(tmp_path / str(n)) else None
        out = go()
        seen[n], calls = arena._lib.count(), list(arena._lib.calls)
        assert None not in out and len(set(out)) == n and _right(arena, out)
        refs = _refs(arena)
        assert (refs[list(out)] == 1).all() and refs.sum() == n and int(arena._ledger.held.sum()) == n
        assert calls.index("arena_ref_slots_mask") < calls.index("arena_complete"), "referenced before another rank may take it"
        arena.ref_slots(list(out), -1)
        assert _refs(arena).sum() == 0
    assert seen[40] == seen[400] and sum(seen[400].values()) < 20, seen


def test_the_addresses_in_one_call_are_the_addresses(tmp_path):
    arena = ShmArena(str(tmp_path / "a.bin"), 12288, 37)
    some = [36, 0, 5, 5, 17]
    assert arena.slot_ptrs(range(37)) == [arena.slot_ptr(s) for s in range(37)] and arena.slot_ptrs(some) == [arena.slot_ptr(s) for s in some] and arena.slot_ptrs([]) == []


@pytest.mark.parametrize("why", ["it has none", "it raises"])
def test_an_arena_without_the_one_call_is_asked_slot_by_slot(tmp_path, monkeypatch, why):
    arena, _stems, go = _fill(str(tmp_path), 60)

    def no(*_a):
        raise RuntimeError("no")

    monkeypatch.setattr(ShmArena, "ref_slots_mask_np", None if why == "it has none" else no)
    monkeypatch.setattr(ShmArena, "slot_ptrs", None)
    out, calls = go(), arena._lib.count()
    assert None not in out and _right(arena, out) and (_refs(arena)[list(out)] == 1).all()
    assert calls["arena_ref_slots"] == 60 == calls["arena_slot_ptr"]


def test_the_one_call_answers_for_every_slot(tmp_path):
    arena = ShmArena(str(tmp_path / "a.bin"), TOTAL, 8)
    got = arena.claim_slots(["a", "b", "c"], [TOTAL] * 3)
    arena.complete_slots([got[0][0]], [got[0][2]], [(0, TOTAL)])
    free = next(s for s in range(8) if s not in [g[0] for g in got])
    asked = [got[0][0], free, got[1][0], -1, got[2][0]]
    assert hs._refs_one_call(arena, asked).tolist() == [True, False, True, False, True], "complete or claimed, no other"
    assert _refs(arena)[[got[0][0], free, got[1][0], got[2][0]]].tolist() == [1, 0, 1, 1]


# ---- the pages found in RAM ----------------------------------------------------------------------------------------------------------------------------------------------------------
def _walk(tmp, seed, one_call, monkeypatch):
    """One read of 60 pages: in RAM, on the disk, nowhere, held since the probe -- and some evicted between the look and the reference."""
    rng = random.Random(seed)
    n = 60
    stems = [f"p{i:05d}" for i in range(n)]
    kind = [rng.choices(["ram", "disk", "held", "nowhere"], [6, 2, 2, rng.choice([0, 0, 0.1])])[0] for _ in range(n)]
    be = _store(os.path.join(tmp, "s"), stems, missing={i for i in range(n) if kind[i] != "disk"})
    arena = ShmArena(os.path.join(tmp, "kv.bin"), TOTAL, n + 8)
    ram = [i for i in range(n) if kind[i] in ("ram", "held")]
    cl = arena.claim_slots([stems[i] for i in ram], [TOTAL] * len(ram))
    for i, c in zip(ram, cl):
        arena.slot_view(c[0], TOTAL)[:] = bytes([i % 251]) * TOTAL
    arena.complete_slots([c[0] for c in cl], [c[2] for c in cl], [(0, TOTAL)])
    at = {i: c[0] for i, c in zip(ram, cl)}
    pins = np.full(n, -1, dtype=np.int64)
    for i in ram:
        if kind[i] == "held":
            pins[i] = at[i]
    if (pins >= 0).any():
        arena.ref_slots_np(pins[pins >= 0], +1)
    gone = [at[i] for i in ram if kind[i] == "ram" and rng.random() < rng.choice([0, 0, 0.05])]
    real, first = arena.find_slots_np, [True]

    def find(ss):
        r = real(ss)
        if first[0] and gone:
            arena.free_slots(gone, reason="evict_to_disk")
        first[0] = False
        return r

    monkeypatch.setattr(arena, "find_slots_np", find)
    if not one_call:
        monkeypatch.setattr(hs, "_refs_one_call", lambda *_a: None)
    took = []
    pool = types.SimpleNamespace(arena_read=True, arena=arena, _page_bytes=TOTAL, ensure_bound=lambda b, role: True, resolve_rows=lambda _hi, slots: took.extend(slots))
    op = types.SimpleNamespace(probe_pins=pins if (pins >= 0).any() else None, completed_tokens=0, request_id="r", hash_value=list(stems))
    op.increment = lambda k: setattr(op, "completed_tokens", op.completed_tokens + k) or True
    monkeypatch.setattr(cc, "pdflip_suffixed_stems", lambda _b, hv: list(hv))
    arena._lib = Counted(arena._lib)
    got = cc.HiCacheController._arena_page_get(types.SimpleNamespace(mem_pool_host=pool, storage_backend=be, page_size=1), op, list(stems), None)
    calls, refs = arena._lib.count(), _refs(arena)
    held = {int(p) for p in pins if p >= 0}          # what the probe still holds behind the end of the read is the probe's
    return dict(kind=kind, got=got, pages=len(took), right=_right(arena, took), of_ours=[int(refs[s]) for s in took], left=int(sum(refs[s] for s in range(arena.slots) if s not in took and s not in held)),
                ledger=int(arena._ledger.held.sum()), refused=int(arena._ledger.refused), refs=int(refs.sum()), gone=len(gone), calls=calls)


@pytest.mark.parametrize("seed", range(24))
def test_any_mixture_of_pages_gives_the_prefix_and_the_references_of_page_by_page(tmp_path, seed):
    ways = {}
    for one_call in (False, True):
        with pytest.MonkeyPatch.context() as mp:
            os.makedirs(tmp_path / str(one_call))
            ways[one_call] = _walk(str(tmp_path / str(one_call)), seed, one_call, mp)
    old, new = ways[False], ways[True]
    assert new["right"] and new["of_ours"] == [1] * new["pages"] and new["left"] == 0 and new["ledger"] == new["refs"], new
    assert new["refused"] == 0, "a reference was given back that was not taken"
    assert {k: new[k] for k in ("kind", "got", "pages", "gone")} == {k: old[k] for k in ("kind", "got", "pages", "gone")}
    assert new["calls"]["arena_ref_slots"] <= 4, new["calls"]


def test_a_leading_run_that_lost_a_page_leaves_no_reference_behind(tmp_path):
    """The rank next door evicts one page of the run between the look and the reference: before, the undo was refused by the ledger and the others stayed pinned for the life of the process."""
    lost = 0
    for seed in range(24):
        for one_call in (False, True):
            with pytest.MonkeyPatch.context() as mp:
                os.makedirs(tmp_path / f"{seed}{one_call}")
                w = _walk(str(tmp_path / f"{seed}{one_call}"), seed, one_call, mp)
            if not one_call:
                lost += w["left"] > 0 or 2 in w["of_ours"]
            else:
                assert w["left"] == 0 and 2 not in w["of_ours"]
    assert lost >= 1, "no seed had the case"


def test_the_mixtures_hold_what_they_are_for(tmp_path):
    """The seeds above: reads that end early, pages evicted in between, more than one stretch in RAM."""
    seen = collections.Counter()
    for seed in range(24):
        with pytest.MonkeyPatch.context() as mp:
            os.makedirs(tmp_path / str(seed))
            w = _walk(str(tmp_path / str(seed)), seed, False, mp)
        seen["short"] += w["got"] < 60
        seen["whole"] += w["got"] == 60
        seen["evicted"] += w["gone"] > 0
        seen["one by one"] += w["calls"]["arena_ref_slots"] > 10
    assert min(seen[k] for k in ("short", "whole", "evicted", "one by one")) >= 4, seen


# ---- the index pages -----------------------------------------------------------------------------------------------------------------------------------------------------------------
X = _other("test_qsa_index_sidecar_bytes_x56")


class FullArena:
    """An arena that has room for so many pages; an eviction makes room for ``want``."""

    def __init__(self, room):
        self.room, self.has, self.writes, self.evicted = room, {}, [], []

    def read(self, stems, *_a):
        return [1] * len(stems)

    def write(self, stems, totals, extents, ptrs):
        self.writes.append(len(stems))
        out = []
        for st, n, p in zip(stems, totals, ptrs):
            if len(self.has) >= self.room:
                out.append(4)
                continue
            self.has[st] = bytes((np.ctypeslib.ctypes.c_uint8 * n).from_address(p))
            out.append(1)
        return out

    def evict(self, _arena, want, need=None):
        self.evicted.append(want)
        for st in list(self.has)[:want]:
            del self.has[st]
        return want


@pytest.fixture
def index(monkeypatch):
    monkeypatch.setattr(X, "N_PAGES", 300)
    monkeypatch.setattr(X, "CAP", 301 * X.GROUPS)
    keys = ["%012x" % (i * 7919 + 11) for i in range(300)]
    root = tempfile.mkdtemp()
    monkeypatch.delenv("FLLIPER_HICACHE_ARENA_DIR", raising=False)
    dev = X._device_pool(X.ATTN_IDS)
    host = X._host_pool(dev)
    be = X._backend(root, X.ATTN_IDS, dev, host)
    X._mirror_device_to_host(host)
    tokens = torch.arange(300 * X.PAGE)
    assert all(be.batch_set_v2([X.PoolTransfer(name=X.PoolName.QSA_INDEXER, keys=keys, host_indices=tokens)])[X.PoolName.QSA_INDEXER])

    def read(arena, missing=()):
        h2 = X._host_pool(dev)
        b2 = X._backend(root, X.ATTN_IDS, dev, h2)
        monkeypatch.setattr(b2, "_arena_dir", lambda: "/arena")
        monkeypatch.setattr(b2, "_arena_for", lambda _w: arena)
        monkeypatch.setattr(b2, "_arena_evict_to_disk", arena.evict if arena is not None else None)
        lines = []
        monkeypatch.setattr(b2._evictor, "touch_many", lambda pages, mtime: lines.append(([p[0] for p in pages], mtime)))
        ok = b2.batch_get_v2([X.PoolTransfer(name=X.PoolName.QSA_INDEXER, keys=keys, host_indices=tokens)])[X.PoolName.QSA_INDEXER]
        assert all(ok) and all(torch.equal(a[:300], b[:300]) for a, b in zip(host.kv_buffer, h2.kv_buffer))
        return b2, lines

    yield read, keys
    shutil.rmtree(root)


@pytest.mark.parametrize("room, writes, evicted, kept", [(1000, [256, 44], [], 300), (300, [256, 44], [], 300), (200, [256, 56, 44], [256], 100), (290, [256, 44, 10], [256], 44), (30, [256, 226, 44, 44], [256, 256], 30)],
                         ids=["room", "just enough", "too small for a block", "full in the second block", "never enough"])
def test_the_index_pages_are_promoted_in_blocks(index, room, writes, evicted, kept):
    read, keys = index
    arena = FullArena(room)
    be, lines = read(arena)
    assert arena.writes == writes and arena.evicted == evicted and len(arena.has) == kept, (arena.writes, arena.evicted, len(arena.has))
    assert len(lines) == 1 and lines[0][1] is False and [st.split("_")[0].split(".")[0] for st in lines[0][0]] == keys, lines[0][0][:2]
    for st, data in list(arena.has.items())[::37]:
        with open(be._existing_path(st), "rb") as f:
            assert f.read() == data


def test_no_arena_of_that_width_no_promotion(index):
    read, _keys = index
    read(None)


def test_the_index_pages_cost_no_operation_of_torch_each(index):
    from torch.utils._python_dispatch import TorchDispatchMode

    ops = collections.Counter()

    class Count(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            ops[str(func)] += 1
            return func(*args, **(kwargs or {}))

    read, _keys = index
    with Count():
        read(None)
    assert 12 <= sum(ops.values()) < 300, ops          # some for each of 12 layers, none for each of 300 pages


# ---- the pages a full arena could not take ------------------------------------------------------------------------------------------------------------------------------------------------
from flliper.srt.mem_cache.storage.file import pageio      # noqa: E402
from flliper.srt.pdflip import kv_passthrough as kd      # noqa: E402


@pytest.fixture(params=["one call", "page by page"])
def files(request, tmp_path, monkeypatch):
    """Forty files, a registry of its own, and the calls made; the second way is the one without the helper."""
    paths = []
    for i in range(40):
        paths.append(str(tmp_path / f"p{i}"))
        with open(paths[-1], "wb") as f:
            f.write(bytes([i]) * 4096)
    calls, real = collections.Counter(), pageio.load()
    for name in ("open_fds", "close_fds"):
        monkeypatch.setattr(real, name, lambda *a, _f=getattr(real, name), _n=name: (calls.update([_n]), _f(*a))[1])
    if request.param == "page by page":
        monkeypatch.setattr(real, "_has_open_fds", False)
    reg, before = kd.DiskPages(), kd.open_fds()
    yield types.SimpleNamespace(paths=paths, reg=reg, calls=calls, one=request.param == "one call", more=lambda: kd.open_fds() - before)
    reg.release(list(reg._e))
    assert kd.open_fds() == before


def test_the_files_of_many_pages_are_opened_and_closed_at_once(files, caplog):
    os.unlink(files.paths[3])
    names = [str(i) for i in range(40)]
    ds = files.reg.alloc(names, names, files.paths, 4096)
    assert [d is None for d in ds] == [i == 3 for i in range(40)] and files.more() == 39 == files.reg.held_fds()
    assert files.reg.stats["open_failed"] == 1 and "OPEN-FAILED n=1 stem=3 errno=2" in caplog.text
    for i, d in enumerate(ds):
        if d is not None:
            e = files.reg.entry(d)
            buf = np.zeros(8192, dtype=np.uint8)
            at = -int(buf.ctypes.data) % 4096
            assert os.preadv(e.fd, [memoryview(buf)[at:at + 4096]], 0) == 4096 and set(buf[at:at + 4096]) == {i} and (e.key, e.path) == (str(i), files.paths[i])
    assert files.reg.stats["direct_fds"] == sum(files.reg.entry(d).direct for d in ds if d is not None)
    assert files.reg.release([ds[0], ds[1], ds[1], 10 ** 6]) == 2 and files.more() == 37 and files.reg.live() == 37
    assert files.calls == ({"open_fds": 1, "close_fds": 1} if files.one else {})
    assert files.reg.alloc([], [], [], 4096) == [] and files.reg.release([]) == 0


def test_a_filesystem_without_o_direct_gives_its_files_buffered():
    import fcntl

    pio = pageio.load()
    (a, a_direct, _), (b, b_direct, _), (c, c_direct, err) = pio.open_fds(["/proc/version", __file__, "/proc/none"], True)
    assert os.pread(a, 6, 0) == b"Linux " and not a_direct and not fcntl.fcntl(a, fcntl.F_GETFL) & os.O_DIRECT
    assert bool(fcntl.fcntl(b, fcntl.F_GETFL) & os.O_DIRECT) == b_direct and (c, c_direct, err) == (-1, False, 2)
    assert all(fcntl.fcntl(f, fcntl.F_GETFD) & fcntl.FD_CLOEXEC for f in (a, b)), "a child of the server inherits none of them"
    assert pio.close_fds([a, -1, b]) == 2
    (d, d_direct, _), = pio.open_fds([__file__], False)
    assert not d_direct and not fcntl.fcntl(d, fcntl.F_GETFL) & os.O_DIRECT and pio.close_fds([d]) == 1 and pio.open_fds([], True) == [] and pio.close_fds([]) == 0
    assert pio.open_fds(["/proc/none"], False) == [(-1, False, 2)], "a file that is gone has its errno either way"


def test_the_index_files_of_many_pages(files):
    """There, in the arena only, nowhere, named twice, a page nobody holds, one that has its file already."""
    names = [str(i) for i in range(8)]
    ds = files.reg.alloc(names, names, files.paths[:8], 4096)
    files.calls.clear()
    assert files.reg.attach_qsa(ds[7], files.paths[17], False)
    had = files.reg.entry(ds[7]).qsa_fd
    os.unlink(files.paths[16])
    asked = [(0, files.paths[10], False), (1, None, True), (2, None, False), (3, files.paths[13], False), (3, files.paths[13], False), (None, files.paths[14], False), (6, files.paths[16], False),
             (5, files.paths[16], True), (7, files.paths[18], False)]
    got = files.reg.attach_qsa_many([10 ** 6 if i is None else ds[i] for i, _p, _a in asked], [p for _i, p, _a in asked], [a for _i, _p, a in asked])
    assert got == [True, True, False, True, True, False, False, True, True]
    modes = [files.reg.entry(d).qsa_mode for d in ds]
    assert modes == ["fd", "store", "miss", "fd", None, "store", "miss", "fd"] and files.reg.entry(ds[7]).qsa_fd == had
    assert os.pread(files.reg.entry(ds[0]).qsa_fd, 1, 0) == bytes([10]) and os.pread(files.reg.entry(ds[3]).qsa_fd, 1, 0) == bytes([13])
    assert files.more() == 8 + 3 == files.reg.held_fds() and (files.reg.stats["qsa_fd"], files.reg.stats["qsa_store"], files.reg.stats["qsa_miss"]) == (3, 2, 2)
    assert files.calls == ({"open_fds": 2} if files.one else {})
    assert files.reg.attach_qsa(ds[2], files.paths[12], False), "a miss is asked again"
    files.reg.release(ds)
    assert files.more() == 0 == files.reg.held_fds()


def test_the_store_looks_for_all_index_files_at_once(tmp_path, monkeypatch):
    """Through the store's own read of the index pages: on the disk, in the shared arena, nowhere; the write and another pool never ask."""
    n, page = 12, 4
    stems = [f"i{i:02d}" for i in range(n)]
    be = _store(str(tmp_path / "s"), stems, missing={2, 3, 7})
    be._get_suffixed_key = be._log_key = lambda *a: a[-1]
    be.registered_pools = {hs.PoolName.QSA_INDEXER: types.SimpleNamespace(page_size=page), "other": types.SimpleNamespace(page_size=page)}
    arena = ShmArena(str(tmp_path / "q.bin"), TOTAL, 8)
    (slot, _s, gen), (_b, _t, _g) = arena.claim_slots([stems[2], stems[7]], [TOTAL] * 2)
    arena.complete_slots([slot], [gen], [(0, TOTAL)])          # stems[7] is still being written: a miss
    be.canonical_qsa_page, be._arenas = types.SimpleNamespace(total_bytes=TOTAL), {TOTAL: arena}
    real, stats = be._stat_stems, []

    def stat(ss, use_index=True):
        stats.append((len(ss), use_index))
        hs._FILL_TL.paths.update({s: be._existing_path(s) for s in ss if os.path.exists(be._existing_path(s))})
        return real(ss)

    be._stat_stems = stat
    monkeypatch.setattr(kd, "REGISTRY", kd.DiskPages())
    monkeypatch.setattr(hs, "_kv_dl", kd)
    kv = kd.REGISTRY.alloc(stems, stems, [be._existing_path(stems[0])] * n, TOTAL)
    rows = torch.cat([kd.disk_ids(d, page) for d in kv])
    ask = lambda name, op: be._batch_io_v2([hs.PoolTransfer(name=name, keys=stems, host_indices=rows)], op)[name]      # noqa: E731
    hs._FILL_TL.paths = armed = {"x": "y"}
    try:
        assert ask(hs.PoolName.QSA_INDEXER, be._write_page) == [True] * n and ask("other", be._read_page) == [False] * n and stats == []
        assert ask(hs.PoolName.QSA_INDEXER, be._read_page) == [i not in (3, 7) for i in range(n)]
        assert stats == [(n, False)] and hs._FILL_TL.paths is armed and armed == {"x": "y"}, "one look at the disk, the fill's own notes left alone"
    finally:
        hs._FILL_TL.paths = None
    assert [kd.REGISTRY.entry(d).qsa_mode for d in kv] == ["fd", "fd", "store", "miss", "fd", "fd", "fd", "miss", "fd", "fd", "fd", "fd"]
    assert all(os.pread(kd.REGISTRY.entry(d).qsa_fd, 1, 0) == bytes([i]) for i, d in enumerate(kv) if i not in (2, 3, 7))

    def broken(*_a, **_k):
        raise OSError(5, "the disk")

    be._stat_stems = broken
    again = kd.REGISTRY.alloc(stems, stems, [be._existing_path(stems[0])] * n, TOTAL)
    rows = torch.cat([kd.disk_ids(d, page) for d in again])
    assert ask(hs.PoolName.QSA_INDEXER, be._read_page) == [i == 2 for i in range(n)], "no stat, no file; the arena still answers"
    kd.REGISTRY.release(list(kd.REGISTRY._e))


# ---- the journal and the LRU -----------------------------------------------------------------------------------------------------------------------------------------------------------
def _records(path):
    with open(path, "rb") as f:
        recs, _boot = sj.parse_lines(f.read())
    return recs


@pytest.mark.parametrize("names", [None, str.upper], ids=["as they are", "files of another name"])
def test_the_journal_gets_the_same_lines_in_whole_blocks(tmp_path, monkeypatch, names):
    rng = random.Random(5)
    stems = ["%064x_%s" % (rng.getrandbits(256), "k" * rng.randrange(0, 90)) for _ in range(700)]
    monkeypatch.setattr(sj, "BLOCK_BYTES", 4096)
    stems[300] = "l" * 6000          # longer than a block: alone in one
    one, many = sj.JournalWriter(str(tmp_path), "one", 1), sj.JournalWriter(str(tmp_path), "many", 1)
    one.name_of = many.name_of = names
    writes, real = [], os.write
    monkeypatch.setattr(os, "write", lambda fd, b: (writes.append(b), real(fd, b))[1])
    for st in stems:
        one.write("T", 12.5, 0, st)
    a = len(writes)
    many.write_many("T", 12.5, 0, stems)
    blocks = writes[a:]
    assert a == 700 and len(blocks) < 40 and all(b.endswith(b"\n") for b in blocks) and [len(b) > sj.BLOCK_BYTES for b in blocks].count(True) == 1
    assert max(len(b) for b in blocks) == 6000 + len("T 12.500 0 \n") and _records(one.path) == _records(many.path) and len(_records(many.path)) == 700
    many.write_many("T", 12.5, 0, [])
    assert len(writes) == a + len(blocks)
    monkeypatch.undo()
    monkeypatch.setattr(os, "write", lambda fd, b: (writes.append(b), real(fd, b))[1])
    writes.clear()
    many.write_many("T", 13.5, 0, ["%064x.qsa_indexer_a_model_%016x" % (i, i) for i in range(1602)])
    assert len(writes) <= 4 and len(_records(many.path)) == 700 + 1602


def test_a_journal_that_cannot_be_written_never_raises(tmp_path, monkeypatch):
    j = sj.JournalWriter(str(tmp_path), "x", 1)

    def full(*_a):
        raise OSError(28, "no space")

    monkeypatch.setattr(os, "write", full)
    j.write_many("T", 1.0, 0, ["a", "b"])
    assert j.failed
    j._fd = None
    j.failed = False
    j.write_many("T", 1.0, 0, ["a"])
    assert not j.failed


L = _other("test_pdflip_l3_read_recency_1014")
from flliper.srt.mem_cache.storage.file.lru_file_evictor import _ap_key as _ap      # noqa: E402


@pytest.mark.parametrize("seed", range(6))
def test_many_pages_touched_at_once_are_the_pages_touched_one_by_one(monkeypatch, seed):
    rng = random.Random(seed)
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_EPOCH", "100")
    monkeypatch.delenv(sj.ENV, raising=False)
    tracked = [f"a{i:03d}{L.SHARED}" for i in range(30)]
    loose = [f"u{i:03d}.mamba{L.SHARED}" for i in range(8)]
    asked = [rng.choice(tracked + loose + ["no" + L.SHARED]) for _ in range(40)]
    with tempfile.TemporaryDirectory() as d:
        ev = L._ev(d)
        L._fill(ev, d, tracked)
        for i, st in enumerate(loose):          # on the disk, unknown to the LRU
            with open(os.path.join(d, st + ".bin"), "wb") as f:
                f.write(b"x" * (5000 * (i + 1)))
        book = []
        ev._anchor_book = types.SimpleNamespace(touch=book.append)
        path = lambda st: os.path.join(d, st + ".bin")      # noqa: E731
        for st in tracked + loose:
            os.utime(path(st), (1, 1))
        # what one after the other makes of it, written down
        order = {st: ev._lru[st] for st in ev._lru}
        for st in asked:
            if st in order or st in loose:
                order[st] = order.pop(st, None) or ev._allocated_size(os.stat(path(st)))
        ev.touch_many(iter([(st, path(st)) for st in asked]))
        assert list(ev._lru.items()) == list(order.items()) and ev._total_bytes == sum(order.values())
        assert [r[3] for r in _records(ev._journal.path) if r[1] == "T"] == list(dict.fromkeys(asked)), "a page has one line within the window"
        assert book == [_ap(st) for st in asked if st in loose]
        assert {st for st in tracked + loose if os.stat(path(st)).st_mtime > 1} == set(asked) & set(tracked + loose)
        quiet = tracked[0]
        os.utime(path(quiet), (1, 1))
        ev.touch(quiet, path(quiet), mtime=False)
        assert os.stat(path(quiet)).st_mtime == 1 and list(ev._lru)[-1] == quiet


def test_the_pages_a_write_found_on_the_disk_are_touched_together(monkeypatch):
    be = object.__new__(hs.HiCacheFile)
    got = []
    be.file_path, be._legacy_flat = "/s", True                                  # (a store with files from before the folders: the paths are asked for)
    be._evictor = types.SimpleNamespace(enabled=False, touch=None, touch_many=lambda pages, mtime: got.append((pages, mtime)))
    be._known_paths = lambda stems, _pm: ["/s/" + s for s in stems]
    hs.HiCacheFile._touch_present(be, ["a", "b"])
    assert got == [([("a", "/s/a"), ("b", "/s/b")], True)]
    one = []
    be._evictor = types.SimpleNamespace(enabled=False, touch=lambda s, p, mtime: one.append((s, p, mtime)))
    hs.HiCacheFile._touch_present(be, ["a", "b"])
    assert one == [("a", "/s/a", True), ("b", "/s/b", True)]
    be._legacy_flat = False                                                     # ... every other one: by name
    be._evictor = types.SimpleNamespace(enabled=False, touch=None, touch_many=lambda pages, mtime: got.append((pages, mtime)))
    hs.HiCacheFile._touch_present(be, ["a", "b"])
    assert got[1:] == [([("a", None), ("b", None)], False)]
