# SPDX-License-Identifier: MIT AND Apache-2.0
"""formhp-seats-1109 stage 2b: the KV ring's LIVE size is a DEVICE WORD (``ctl[CTL_LIVE]``), so the seats' dynamic ring never changes the Map the captured graphs
hold. The UNMODIFIED kernel source (formhp_kvstream_kernels.cuh with ``live_slots`` / ``set_live_kernel``) is compiled with g++ and run over the host simulation,
exactly like test_formhp_kvstream_1102. CPU only."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes
import random

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_kvstream_1102 import POOL_ROWS, RB, check, make_layer, sel

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

CAP = 2048  # the Map's n_slots (what the graphs were captured with)


@pytest.fixture(scope="module")
def ks():
    from flliper.srt import formhp_kvstream as m

    return m


def _map_bytes(layer):
    return bytes(ctypes.string_at(ctypes.byref(layer._map), ctypes.sizeof(layer._map)))


def test_abi_words_match_the_sim_library(ks):
    buf = (ctypes.c_uint64 * 4)()
    ks.sim_lib().formhp_kvs_sim_abi(buf, 4)
    assert tuple(buf) == (ctypes.sizeof(ks.KvsMap), ctypes.sizeof(ks.KvsRuns), ks.RT, ks.CTL_INTS)
    with open(os.path.join(os.path.dirname(ks.__file__), "layers", "moe", "formhp_csrc", "formhp_kvstream_kernels.cuh"), encoding="utf-8") as f:
        assert f"constexpr int kCtlLive = {ks.CTL_LIVE};" in f.read()        # the word the kernels read (words were appended behind it since)
    assert ks.CTL_LIVE < ks.CTL_CALL < ks.CTL_INTS


def test_set_live_moves_a_device_word_and_never_the_map_the_graphs_hold(ks):
    layer, hk, hv = make_layer(ks, n_slots=CAP)
    before = _map_bytes(layer)
    assert layer.set_live_slots(1024) == 1024 and int(layer.ctl[ks.CTL_LIVE]) == 1024
    assert _map_bytes(layer) == before  # n_slots, every pointer: unchanged -> no graph is re-recorded
    assert layer.set_live_slots(CAP) == CAP and int(layer.ctl[ks.CTL_LIVE]) == 0  # the whole ring again: the word is cleared
    assert _map_bytes(layer) == before


def test_a_resolve_with_a_small_live_ring_never_places_above_it_and_grows_without_a_recapture(ks):
    rng = random.Random(3)
    layer, hk, hv = make_layer(ks, n_slots=CAP)
    layer.set_live_slots(1024)
    big = sel(1500, 16, 256, rng)  # more distinct blocks than 1024 live slots
    n_blocks = len({int(r) >> 2 for r in big.reshape(-1).tolist() if int(r) >= 0})
    out = layer.resolve(big)
    assert int(layer.slot_block[1024:].ne(-1).sum()) == 0 and int(layer.slot_stamp[1024:].ne(-1).sum()) == 0  # nothing above the live ring was touched
    pt = layer.page_table
    assert int(pt.max()) < 1024  # no block lives in a slot the live ring does not have
    if n_blocks > 1024:
        assert int(layer.counters()["overflow"]) == 1  # an overflow is counted, never a write past the live ring
    layer.set_live_slots(CAP)  # the seats' pair was mapped: the ring grows IN PLACE
    layer.reset(force=True)
    small = sel(300, 8, 128, rng)
    out = layer.resolve(small)
    check(layer, small, out, hk, hv)
    layer.set_live_slots(1024)
    out = layer.resolve(small)
    check(layer, small, out, hk, hv)


def test_a_shrink_evicts_exactly_the_blocks_in_the_slots_above_and_keeps_the_rest(ks):
    rng = random.Random(5)
    layer, hk, hv = make_layer(ks, n_slots=CAP)
    for _ in range(12):  # fill the ring: one call names at most n_q x cap / 4 distinct blocks
        layer.resolve(sel(4000, 24, 256, rng, hot=4000))
        if int((layer.page_table >= 0).sum()) > 1500:
            break
    assert layer.consistent()
    resident = {int(b): int(s) for b, s in enumerate(layer.page_table.tolist()) if s >= 0}
    above = {b for b, s in resident.items() if s >= 1024}
    below = {b for b, s in resident.items() if s < 1024}
    assert above and below
    layer.set_live_slots(1024)
    assert layer.consistent() and int(layer.page_table.max()) < 1024
    after = {int(b) for b, s in enumerate(layer.page_table.tolist()) if s >= 0}
    assert after == below  # the blocks above are evicted, every block below stays resident
    assert int(layer.slot_block[1024:].ne(-1).sum()) == 0
    # a block below is a HIT again (no copy), a block above is a miss
    c0 = layer.counters()
    keep_row = torch.full((1, 4), -1, dtype=torch.int32)
    keep_row[0, 0] = min(below) * 4
    layer.resolve(keep_row)
    assert layer.counters()["misses"] == c0["misses"]
    gone_row = torch.full((1, 4), -1, dtype=torch.int32)
    gone_row[0, 0] = min(above) * 4
    out = layer.resolve(gone_row)
    assert layer.counters()["misses"] == c0["misses"] + 1
    check(layer, gone_row, out, hk, hv)


def test_a_reset_keeps_the_live_ring_size(ks):
    layer, hk, hv = make_layer(ks, n_slots=CAP)
    layer.set_live_slots(1536)
    layer.reset(force=True)
    assert int(layer.ctl[ks.CTL_LIVE]) == 1536  # configuration, not a counter
    assert int(layer.ctl[0]) == 0


def test_a_live_ring_below_the_resolve_block_is_refused(ks):
    layer, hk, hv = make_layer(ks, n_slots=CAP)
    with pytest.raises(ValueError, match="resolve block"):
        layer.set_live_slots(1023)
    assert layer.set_live_slots(0) == CAP


def test_the_live_ring_keeps_the_translation_bit_identical_over_many_calls(ks):
    rng = random.Random(11)
    layer, hk, hv = make_layer(ks, n_slots=CAP)
    live = CAP
    for i in range(12):
        if i % 3 == 2:
            live = rng.choice([1024, 1536, CAP])
            layer.set_live_slots(live)
        s = sel(rng.choice([100, 300, 600]), rng.choice([4, 8, 16]), 128, rng)
        out = layer.resolve(s)
        check(layer, s, out, hk, hv)
        assert int(layer.page_table.max()) < live


# ------------------------------------------------------------------------------------------------------------------------
# the python side of stage 2b: pages per seat count, the prefix-mapped arena, the seat runtime's order of events (CPU, fake driver)
# ------------------------------------------------------------------------------------------------------------------------
def test_ring_pages_and_the_draft_pool_formula_are_the_designs_numbers():
    from flliper.srt import formhp_seats as FS

    assert FS.ring_pages_for_seats(6, 8) == 24720 and FS.ring_pages_for_seats(1, 8) == 4120  # design: 24720 pages / 4120 pages
    assert FS.ring_pages_for_seats(1, 1) == 1024  # never below the resolve block
    # design 3.2: the draft window pool's mapper capacity is the ONE formula with mrr = n (W 2048, block 8, chunk 16384, exact)
    assert FS.draft_rows_for_seats(6, 2048, 8, 2.0, 16384, True) == 28721 and FS.draft_rows_for_seats(1, 2048, 8, 2.0, 16384, True) == 18441


def _arena(rows=64, rb=1024, chunk_rows=16):
    from test_formhp_statecache_1029 import FakeDriver

    from flliper.srt import formhp_seats as FS

    drv = FakeDriver()
    a = FS.PrefixArena(rows, rb, "cuda:0", chunk_rows=chunk_rows, driver=drv, as_tensor=drv.as_tensor, granule=1 << 14)
    return drv, a


def test_a_prefix_arena_is_born_fully_mapped_and_gives_back_whole_chunks_from_the_top():
    drv, a = _arena()
    assert tuple(a.t.shape) == (64, 1024) and a.chunk_bytes == 16 * 1024 and a.n_chunks == 4 and all(a.mapped) and a.mapped_rows() == 64
    assert not bool(a.t.any())
    n0 = len(drv.calls)
    assert a.unmap_to(20) == 2 * a.chunk_bytes and a.mapped == [True, True, False, False]  # 20 rows need 2 chunks
    assert a.mapped_rows() == 32 and a.unmap_to(20) == 0  # idempotent
    assert [c[0] for c in drv.calls[n0:]] == ["unmap", "unmap"]
    zeroed = []
    assert a.map_to(64, zero=lambda p, n: zeroed.append(n)) == 2 * a.chunk_bytes and all(a.mapped) and zeroed == [a.chunk_bytes] * 2
    assert a.mapped_rows() == 64


def test_a_failed_chunk_create_unwinds_this_calls_chunks():
    drv, a = _arena()
    a.unmap_to(0)
    real = drv.create
    n = {"i": 0}

    def flaky(size, device, loc):
        n["i"] += 1
        if n["i"] == 3:
            raise RuntimeError("cuMemCreate OOM")
        return real(size, device, loc)

    drv.create = flaky
    with pytest.raises(RuntimeError, match="OOM"):
        a.map_to(64)
    assert a.mapped == [False, False, False, False]


def test_the_runtime_orders_the_ring_device_word_before_the_fence_and_after_the_map():
    from test_formhp_seats_dyn_1109 import FakeBoss, FakeOps, Fence, SyncExecutor, _alloc, _zp

    from flliper.srt import formhp_seats as FS

    zp = _zp()
    log = []

    class Ring:
        def set_live(self, seats):
            log.append(("set_live", seats))
            return seats

    class RingOps(FakeOps):
        def apply_ring(self, seats, grow):
            self.log.append(("ring_map" if grow else "ring_unmap", seats))
            return 0

    ex = SyncExecutor()
    ops = RingOps(log)
    alloc = _alloc(size=40, hot=zp.a_cap)
    ops.alloc, ops.zp = alloc, zp
    mapper = FS.SeatMapper(ops, lambda: ex, notify=lambda k: None)
    rt = FS.SeatRuntime(zp, alloc, mapper, per_pair_mib={0: 220.0}, boss=FakeBoss(), fence=lambda: (log.append(("fence_new",)) or Fence(log)))
    rt.ring = Ring()
    FS.install(rt)
    rt.engage(0)
    rt.tick(0)
    # a shrink: set_live (scheduler, enqueued) -> the fence event -> only then the map thread's fence wait, unmap and ring unmap
    order = [e[0] for e in log if e[0] in ("set_live", "fence_new", "fence", "unmap", "ring_unmap")]
    assert order.index("set_live") < order.index("fence_new") < order.index("fence") < order.index("unmap") < order.index("ring_unmap")
    log.clear()
    rt.want(3)
    rt.tick(3)
    order = [e[0] for e in log if e[0] in ("map", "ring_map", "set_live")]
    assert order == ["map", "ring_map", "set_live"] and ("set_live", 4) in log  # the arenas first, the device word after the read of the end
    FS.reset_for_tests()


def test_a_library_built_into_the_image_is_loaded_instead_of_running_nvcc(tmp_path, monkeypatch):
    """Rule JIT-BUILD=0: the kernel change (kCtlInts 35) is built by ``delta_apply.sh`` (``formhp_kvstream --prebuild``) under the source-hash name; ``_make`` finds
    it in the prebuilt dir before any ``make``/nvcc."""
    from flliper.srt.layers.moe import formhp_zc as zc

    src = tmp_path / "k.cu"
    src.write_text("// kernel")
    pre, cache = tmp_path / "prebuilt", tmp_path / "cache"
    pre.mkdir()
    cache.mkdir()
    monkeypatch.setenv("FLLIPER_FORMHP_ZC_LIB_DIR", str(cache))
    monkeypatch.setenv("FLLIPER_FORMHP_PREBUILT_DIR", str(pre))
    name = f"libformhp_probe_{zc._tag([str(src)])}.so"
    (pre / name).write_bytes(b"\x7fELF")
    monkeypatch.setattr(zc.shutil, "which", lambda n: (_ for _ in ()).throw(AssertionError("make/nvcc looked up")))
    assert zc._make("X_SO", "libformhp_probe", [str(src)], False, True) == str(pre / name)
    # a changed source has another hash: not found there (it would build)
    src.write_text("// kernel v2")
    import pytest as _pt

    with _pt.raises(AssertionError, match="make/nvcc looked up"):
        zc._make("X_SO", "libformhp_probe", [str(src)], False, True)


def test_the_prebuild_entry_builds_into_the_given_dir_and_restores_the_env(tmp_path, monkeypatch, ks):
    seen = {}

    def fake_build(force=False):
        seen["dir"] = os.environ.get("FLLIPER_FORMHP_ZC_LIB_DIR")
        seen["force"] = force
        return str(tmp_path / "libformhp_kvstream_x.so")

    monkeypatch.setattr(ks, "build_library", fake_build)
    monkeypatch.delenv("FLLIPER_FORMHP_ZC_LIB_DIR", raising=False)
    assert ks.prebuild(str(tmp_path)).endswith("libformhp_kvstream_x.so")
    assert seen == {"dir": str(tmp_path), "force": True} and "FLLIPER_FORMHP_ZC_LIB_DIR" not in os.environ


# ------------------------------------------------------------------------------------------------------------------------
# stage 4 (3): zone and ring up to 16, then 32 seats -- the ring arenas are born with the floor seats' pages only
# ------------------------------------------------------------------------------------------------------------------------
def test_zone_and_ring_geometry_for_16_and_32_seats():
    from test_formhp_seats_dyn_1109 import _zp

    from flliper.srt import formhp_seats as FS

    z16, z32 = _zp(cap=16), _zp(cap=32)
    assert (z16.pairs, z16.a_cap, z16.track_ids, z16.seats_for_pairs(z16.pairs)) == (7, 17, 56, 16)
    assert (z32.pairs, z32.a_cap, z32.track_ids, z32.seats_for_pairs(z32.pairs)) == (15, 33, 120, 32)
    assert [z32.pairs_for(n) for n in (1, 2, 3, 9, 17, 32, 99)] == [0, 0, 1, 4, 8, 15, 15]
    # the ring: 8 verify rows x 515 pages per seat, linear in the seats (24720 at 6 -> 65920 at 16 -> 131840 at 32 pages per layer)
    assert [FS.ring_pages_for_seats(n, 8) for n in (1, 6, 16, 32)] == [4120, 24720, 65920, 131840]
    # a 32-seat boot: 12 layers x (K and V arena, 528 B per cell) x pages x 4 cells = 1056 B per page-cell pair: ~6.2 GiB of address space at 32 seats, ~0.39 GiB physical for the 2 floor seats
    full = 12 * 2 * 131840 * 4 * 528
    floor = 12 * 2 * FS.ring_pages_for_seats(2, 8) * 4 * 528
    assert 5.5 < full / (1 << 30) < 7 and floor / (1 << 30) < 0.5


def test_a_prefix_arena_can_be_born_with_only_the_floor_rows_mapped():
    from test_formhp_statecache_1029 import FakeDriver

    from flliper.srt import formhp_seats as FS

    drv = FakeDriver()
    a = FS.PrefixArena(64, 1024, "cuda:0", chunk_rows=16, driver=drv, as_tensor=drv.as_tensor, granule=1 << 14, map_rows=20)
    assert a.mapped == [True, True, False, False] and a.mapped_rows() == 32
    assert len([c for c in drv.calls if c[0] == "create"]) == 2 and not bool(a.t[:32].any())
    assert a.map_to(64) == 2 * a.chunk_bytes and all(a.mapped)  # the seats' pairs map the rest later


def test_the_registered_layers_start_with_the_floor_seats_live_ring(monkeypatch):
    from flliper.srt import formhp_seats as FS

    class St:
        def __init__(self):
            self.n_slots, self.live = 131840, 131840

        def set_live_slots(self, n):
            self.live = n

    sts = [St() for _ in range(3)]
    FS._RING.update(arenas=[object()] * 6)
    monkeypatch.setattr(FS, "ring_floor_seats", lambda: 2)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    FS.register_ring_streams(sts, 8, 2051)
    assert [s.live for s in sts] == [FS.ring_pages_for_seats(2, 8)] * 3  # no resolve places a block in a page nobody mapped
    FS._RING.update(arenas=[], streams=[])


def test_a_16_seat_runtime_grows_and_shrinks_in_pairs_and_moves_the_ring_with_it():
    from test_formhp_seats_dyn_1109 import FakeBoss, FakeOps, Fence, SyncExecutor, _alloc, _zp

    from flliper.srt import formhp_seats as FS

    zp = _zp(cap=16)
    log = []

    class Ring:
        def set_live(self, seats):
            log.append(("set_live", seats))
            return seats

    class RingOps(FakeOps):
        def apply_ring(self, seats, grow):
            self.log.append(("ring_map" if grow else "ring_unmap", seats))
            return 0

    ex = SyncExecutor()
    alloc = _alloc(size=220, hot=zp.a_cap)
    ops = RingOps(log)
    ops.alloc, ops.zp = alloc, zp
    rt = FS.SeatRuntime(zp, alloc, FS.SeatMapper(ops, lambda: ex, notify=lambda k: None), per_pair_mib={0: 220.0}, boss=FakeBoss(), fence=lambda: Fence(log))
    rt.ring = Ring()
    FS.install(rt)
    rt.engage(0)
    rt.tick(0)
    assert rt.granted == 2 and rt.mapped_pairs == 0
    rt.want(12)
    rt.tick(12)
    assert rt.granted == 12 and rt.mapped_pairs == 5 and ("ring_map", 12) in log and ("set_live", 12) in log  # 12 seats = 5 pairs
    rt.want(16)
    rt.tick(16)
    assert rt.granted == 16 and rt.mapped_pairs == 7
    rt.note_request_end()
    rt.tick(3)
    rt.tick(3)
    assert rt.granted == 4 and rt.mapped_pairs == 1 and ("set_live", 4) in log
    FS.reset_for_tests()
