"""formhp-oomab-1027: boot 1faa54d51 27.10. died on rank 0 (CUDA OOM in the PFFP4 sampled A/B, then in the PLE gate).

1. FORMHP-CHUNK-FIT's floor ("a chunk that ran with this much room fits again") kept the avail of the decide BEFORE the chunk room
   lent 1187 MiB of host expert slots (2272 MiB, log line 8818) instead of the pending decide that really sized the 8129-row chunk
   (3543 MiB, line 8834). After the room went back (lines 8882/8883) the next request was lifted to 8129 rows at avail 2021 MiB
   (line 8906: need=3060 MiB) -> the card ran out.
2. The PFFP4 sampled A/B took its VRAM unbooked (a whole [T, H] reference + two [T, H] float64 temporaries + the Marlin call) and,
   on its OOM, switched itself off for the rest of the boot.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as _cs  # noqa: E402,F401 -- imported with the REAL torch (ring_bytes imports it)
from flliper.srt.layers.moe import formhp_pffp4 as P  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

MIB = 1 << 20


# ---------------------------------------------------------------------------------------------------------------------
# 1. the chunk-fit floor
# ---------------------------------------------------------------------------------------------------------------------
def plan(rows):  # the shape of the real plan (test_formhp_chunk_fit_1026): a fixed part + per row
    return int((1000 + 0.36 * rows) * MIB)


class _Torch:
    class cuda:
        reserved = alloc = peak = 0
        free = 8000 * MIB

        @staticmethod
        def mem_get_info():
            return _Torch.cuda.free, 0

        @staticmethod
        def memory_reserved():
            return _Torch.cuda.reserved

        @staticmethod
        def memory_allocated():
            return _Torch.cuda.alloc

        @staticmethod
        def max_memory_reserved():
            return max(_Torch.cuda.peak, _Torch.cuda.reserved)

        @staticmethod
        def max_memory_allocated():
            return _Torch.cuda.peak

        @staticmethod
        def reset_peak_memory_stats():
            _Torch.cuda.peak = _Torch.cuda.alloc


def _card(free_mib, cache_mib):
    _Torch.cuda.free, _Torch.cuda.reserved, _Torch.cuda.alloc = free_mib * MIB, cache_mib * MIB, 0


def test_repro_1faa54d51_the_floor_keeps_the_room_the_chunk_ran_with(monkeypatch):
    """Log lines 8818 -> 8834 -> 8898 -> 8906 of boot_..._1faa54d51e_1027_003048: decide at 2272 MiB, the room lends 1187 MiB, a
    pending decide at 3543 MiB sizes the 8129-row chunk, it runs, the room goes back and FILL refills (avail 2021 MiB), the next
    16599-row request must NOT be lifted to 8129 rows (need ~3060 MiB) on 2021 MiB."""
    monkeypatch.setitem(sys.modules, "torch", _Torch)
    monkeypatch.setattr(cf, "plan_need_bytes", plan)
    try:
        fit = cf.ChunkFit(16384, 1)
        fit.sample = (1568, 2001 * MIB)  # line 8818: "source=measured 2001 MiB at 1568 rows"
        _card(287, 1985)  # line 8818: avail 2272 (free 287 + cache 1985)
        fit.decide(forward_ct=10)
        _card(1535, 2008)  # line 8834: the room lent 1187 MiB -> avail 3543, decided while the 2496-row window is pending
        fit.decide(forward_ct=10)
        _Torch.cuda.peak = 2001 * MIB  # the 8129-row chunk ran (line 8898)
        fit.note_forward(11, 8129)
        _card(879, 1142)  # line 8906: room back, FILL refilled the slots -> avail 2021 (free 879 + cache 1142)
        rows = fit.decide(forward_ct=11)
        avail = 2021 * MIB
        need = cf.effective_need_bytes(rows, fit.sample, plan, fit.demand_mib_per_row)  # the ring decide() priced
        assert rows < 8129, rows  # before the fix: 8129 (the floor, need 3060 MiB on 2021 MiB)
        assert need <= avail - cf.NEAR_OOM_MIB * MIB or rows == 1, (rows, need // MIB)
        # the floor itself still works: with the room back (avail >= 3543 - slack) the 8129 rows are the floor again
        _card(1535, 2008)
        assert fit.decide(forward_ct=12) >= 8129
    finally:
        _Torch.cuda.free, _Torch.cuda.reserved, _Torch.cuda.alloc, _Torch.cuda.peak = 8000 * MIB, 0, 0, 0


def test_an_unpending_decide_still_sets_the_floor_avail_fresh(monkeypatch):
    """The max runs only over the PENDING decides of one window: a fresh (un-pending) decide resets it."""
    monkeypatch.setitem(sys.modules, "torch", _Torch)
    monkeypatch.setattr(cf, "plan_need_bytes", plan)
    try:
        fit = cf.ChunkFit(16384, 64)
        _card(5000, 0)
        fit.decide(forward_ct=1)
        assert fit._decided_avail == 5000 * MIB
        _card(6000, 0)
        fit.decide(forward_ct=1)  # pending: max
        assert fit._decided_avail == 6000 * MIB
        fit.note_forward(2, 4096)
        _card(3000, 0)
        fit.decide(forward_ct=2)  # collected -> un-pending: fresh
        assert fit._decided_avail == 3000 * MIB
        assert fit._good is not None and fit._good == (4096, 6000 * MIB)
    finally:
        _Torch.cuda.free, _Torch.cuda.reserved, _Torch.cuda.alloc, _Torch.cuda.peak = 8000 * MIB, 0, 0, 0


# ---------------------------------------------------------------------------------------------------------------------
# 2. the PFFP4 sampled A/B
# ---------------------------------------------------------------------------------------------------------------------
def _ab_setup(T=12, n=4, k=3):
    from test_formhp_pffp4_1026 import H, TorchEngine, _marlin_ref_pair, expert  # noqa: F401

    ex = [expert(10 * i + 1, su_scale=1.5) for i in range(n)]
    w13 = torch.stack([e.gu for e in ex])
    w2 = torch.stack([e.down for e in ex])
    g = torch.Generator().manual_seed(9)
    h = (torch.randn((T, P.HIDDEN), generator=g) * 0.6).to(torch.bfloat16)
    slots, w = P._routing(T, n, k, g)
    sg = torch.tensor([e.sg for e in ex])
    sd = torch.tensor([e.sd for e in ex])
    convert, tier_fn = _marlin_ref_pair()
    return ex, w13, w2, h, slots, w, sg, sd, convert, tier_fn, TorchEngine


def _fz(Engine, lines):
    from test_formhp_pffp4_1026 import HostEvent

    fz = P.FusedColdWave(Engine(), emit=lines.append)
    fz.event = HostEvent
    return fz


def _wave(fz, ex, w13, w2, h, slots, w, sg, sd, convert, tier_fn, sub=2048):
    out = torch.zeros((h.shape[0], P.HIDDEN))
    fz.begin_call(3, h, ex, list(range(len(ex))), sg, sd)
    assert fz.wave_from_ring(out, h, slots, w, w13, w2, 0, len(ex), convert=convert, tier_fn=tier_fn, sg=sg, sd=sd,
                             sub_chunk_rows=sub)
    fz.end_call()
    return out, fz.take_round()


def test_ab_need_prices_the_crash_allocation_and_is_bounded_in_T():
    # log line 8921: "Tried to allocate 100.00 MiB" = 2048 rows x topk 10 x 2560 x 2 B (Marlin's third intermediate cache)
    assert 2048 * 10 * P.HIDDEN * 2 == 100 * MIB
    need = P.ab_need_bytes(8129, 32, 10, 2048)
    marlin_c3 = 100 * MIB
    assert need > marlin_c3 + 8129 * P.HIDDEN * 4 + 32 * P.MARLIN_EXPERT_BYTES
    # the reference no longer scales with T: 8129 -> 16384 rows adds only the fused part's [T, H] fp32
    grow = P.ab_need_bytes(16384, 32, 10, 2048) - need
    assert grow <= int(P.AB_SLACK * (16384 - 8129) * P.HIDDEN * 4) + 8
    assert P.ab_need_bytes(0, 0, 10) == 0


def test_ab_without_room_is_skipped_named_and_stays_on():
    """No room above the near-OOM line (boot 1faa54d51: 27 MiB free at the A/B): the wave runs fused WITHOUT the A/B (true s_up,
    output complete), the round line names the skip, and the next round with room samples again."""
    ex, w13, w2, h, slots, w, sg, sd, convert, tier_fn, Engine = _ab_setup()
    lines = []
    ref_fz = _fz(Engine, lines)
    ref_fz.ab = False
    want, _ = _wave(ref_fz, ex, w13, w2, h, slots, w, sg, sd, convert, tier_fn)
    fz = _fz(Engine, lines)
    fz.room_fn = lambda: 27 * MIB
    got, line = _wave(fz, ex, w13, w2, h, slots, w, sg, sd, convert, tier_fn)
    assert torch.equal(got, want)  # the plain fused wave (true s_up), nothing of the A/B in the output
    assert "ab=skip ab_skip=room(" in line and "ab_skip_room=1" in line, line
    assert fz.ab and fz.ready and fz.stats["ab_waves"] == 0
    fz.room_fn = lambda: 64 << 30
    _got, line = _wave(fz, ex, w13, w2, h, slots, w, sg, sd, convert, tier_fn)
    assert "ab=ok" in line and fz.stats["ab_waves"] == 1, line


def test_ab_oom_costs_one_round_not_the_instrument():
    """Before formhp-oomab-1027 an OOM in the reference wave set ``ab = False`` for the boot ("sampled A/B off")."""
    ex, w13, w2, h, slots, w, sg, sd, convert, tier_fn, Engine = _ab_setup()
    lines = []
    calls = {"n": 0}

    def oom_once(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 100.00 MiB.")
        return tier_fn(*a, **kw)

    fz = _fz(Engine, lines)
    out, line = _wave(fz, ex, w13, w2, h, slots, w, sg, sd, convert, oom_once)
    assert fz.ab and fz.ready, "the instrument must stay on after an OOM of its reference wave"
    assert "ab=skip ab_skip=oom(" in line and "ab_skip_oom=1" in line, line
    assert torch.isfinite(out).all() and out.abs().sum() > 0  # the fused wave landed before the reference ran
    _out, line = _wave(fz, ex, w13, w2, h, slots, w, sg, sd, convert, oom_once)
    assert "ab=ok" in line, line
    # a NON-OOM failure of the reference path still switches the A/B off (a broken reference is not a room question)
    fz2 = _fz(Engine, lines)

    def broken(*a, **kw):
        raise ValueError("bad reference")

    _wave(fz2, ex, w13, w2, h, slots, w, sg, sd, convert, broken)
    assert not fz2.ab and fz2.ready


def test_ab_reduced_per_sub_chunk_equals_the_whole_window_reduction():
    """The bounded reference (one sub-chunk at a time) gives the same rel_rms as the old whole-[T, H] reduction."""
    ex, w13, w2, h, slots, w, sg, sd, convert, tier_fn, Engine = _ab_setup(T=12)
    lines = []
    _o, whole = _wave(_fz(Engine, lines), ex, w13, w2, h, slots, w, sg, sd, convert, tier_fn, sub=2048)
    _o, split = _wave(_fz(Engine, lines), ex, w13, w2, h, slots, w, sg, sd, convert, tier_fn, sub=5)
    a = float(whole.split("ab_rel_rms=")[1].split()[0])
    b = float(split.split("ab_rel_rms=")[1].split()[0])
    assert "ab=ok" in whole and "ab=ok" in split
    assert abs(a - b) < 1e-4, (a, b)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


# ---------------------------------------------------------------------------------------------------------------------
# 3. formhp-oomab2-1027 (formb81, boot_..._bd65fa8266_1027_071702.D.log): the sample under-measured a 16384-row chunk
# ---------------------------------------------------------------------------------------------------------------------
class _Alloc:
    """A caching allocator's counters with a peak that ANY caller can re-base (the real torch semantics)."""

    class cuda:
        alloc = reserved = 0
        peak_alloc = peak_res = 0
        free = 0

        @staticmethod
        def mem_get_info():
            return _Alloc.cuda.free, 0

        @staticmethod
        def memory_reserved():
            return _Alloc.cuda.reserved

        @staticmethod
        def memory_allocated():
            return _Alloc.cuda.alloc

        @staticmethod
        def max_memory_allocated():
            return max(_Alloc.cuda.peak_alloc, _Alloc.cuda.alloc)

        @staticmethod
        def max_memory_reserved():
            return max(_Alloc.cuda.peak_res, _Alloc.cuda.reserved)

        @staticmethod
        def reset_peak_memory_stats():
            _Alloc.cuda.peak_alloc, _Alloc.cuda.peak_res = _Alloc.cuda.alloc, _Alloc.cuda.reserved


def _set(alloc_mib, reserved_mib, free_mib):
    c = _Alloc.cuda
    c.alloc, c.reserved, c.free = alloc_mib * MIB, reserved_mib * MIB, free_mib * MIB


def _touch(alloc_mib, reserved_mib):
    c = _Alloc.cuda
    c.peak_alloc = max(c.peak_alloc, alloc_mib * MIB)
    c.peak_res = max(c.peak_res, reserved_mib * MIB)


def test_repro_formb81_a_foreign_peak_rebase_does_not_shrink_the_sample(monkeypatch):
    """Line 8209: 16384 rows decided at avail 5504 (free 4037 + cache 1467), allocated ~35874 MiB. The chunk peaked at 40490 MiB
    allocated (line 8247 peak_mib), then PDFLIP-VRAM-PEAK re-based the counter at the chunk end (line 8250 window_ms=0,
    peak_reserved 38312). Before the fix the sample read 38312 - 35874 = 2438 MiB (line 8257) and the next 16384-row chunk
    was admitted on avail 2969 (line 8335) -> OOM."""
    from flliper.srt.planner import graph_pool_ledger as gpl

    monkeypatch.setitem(sys.modules, "torch", _Alloc)
    monkeypatch.setattr(cf, "plan_need_bytes", plan)
    monkeypatch.setattr(gpl, "last_private_free_bytes", lambda: 0, raising=False)
    fit = cf.ChunkFit(16384, 64)
    fit.sample = (1608, 2102 * MIB)  # line 8209 "measured 2102 MiB at 1608 rows"
    _set(35874, 35874 + 1467, 4037)
    # formhp-hcpeak-1028: ``need_bytes`` scales the sample by the REAL plan's shape (its ``plan`` default is bound at definition, the
    # monkeypatch above does not reach it); with the PLE conv booked at 3 copies (x counted) that shape is steeper and the 2102-MiB
    # sample prices 16384 rows one page above avail - near-OOM. The boot's 16384 was decided with the 2-copy booking.
    assert fit.decide(forward_ct=1) == 16320
    _touch(40490, 40490 + 300)  # the chunk's real peak
    _set(36756, 38312, 3461)  # after the chunk (line 8250)
    _Alloc.cuda.reset_peak_memory_stats()  # PDFLIP-VRAM-PEAK closes its chunk window: re-base
    fit.note_forward(2, 16384)
    _set(36756, 36756 + 1054, 1915)  # line 8335: free 1915 + cache 1054
    rows = fit.decide(forward_ct=2)
    assert fit.sample is not None and fit.sample[1] >= (40490 - 35874) * MIB, fit.sample  # before: 2438 MiB
    need = cf.effective_need_bytes(rows, fit.sample, plan, fit.demand_mib_per_row)
    assert rows < 16384 and (need <= (1915 + 1054 - cf.NEAR_OOM_MIB) * MIB or rows == 64), (rows, need // MIB)


def test_graph_private_free_cache_is_not_avail(monkeypatch):
    """Line 8291 PDFLIP-GRAPH-POOL: allocator_cache 894 = private_free 600 + general 294 -- the 600 MiB of free graph-pool blocks
    cannot take an eager allocation; line 8335 counted the whole cache (1054) as avail."""
    from flliper.srt.planner import graph_pool_ledger as gpl

    monkeypatch.setitem(sys.modules, "torch", _Alloc)
    monkeypatch.setattr(cf, "plan_need_bytes", plan)
    monkeypatch.setattr(gpl, "last_private_free_bytes", lambda: 600 * MIB, raising=False)
    fit = cf.ChunkFit(16384, 64)
    _set(36756, 36756 + 1054, 1915)
    fit.decide(forward_ct=1)
    assert fit._avail == (1915 + 1054 - 600) * MIB, fit._avail // MIB
    # the private part is never more than the cache itself
    monkeypatch.setattr(gpl, "last_private_free_bytes", lambda: 5000 * MIB, raising=False)
    fit.decide(forward_ct=1)
    assert fit._avail == 1915 * MIB


def test_ledger_keeps_the_last_private_free_of_a_snapshot():
    from flliper.srt.planner import graph_pool_ledger as gpl

    segs = [{"segment_pool_id": (0, 1), "total_size": 1000 * MIB, "allocated_size": 400 * MIB},
            {"segment_pool_id": (0, 0), "total_size": 50 * MIB, "allocated_size": 0}]
    gpl.sample_from_stats(rank=0, phase="t", free_bytes=0, total_bytes=0, reserved_bytes=0, allocated_bytes=0, peak_bytes=0,
                          segments=segs)
    assert gpl.last_private_free_bytes() == 600 * MIB


# ---------------------------------------------------------------------------------------------------------------------
# 4. formhp-roomhold-1027 (formb82, boot_..._13a178e11a_1027_073134.D.log): the room flapped between queued long prompts
# ---------------------------------------------------------------------------------------------------------------------
def _hostslots():
    import test_formhp_hostslots_1026 as hs

    return hs


def test_repro_formb82_the_room_lingers_between_two_long_prompts(monkeypatch):
    """Lines 10309-10389: room 4114 -> 2308 MiB for the 3584-row tail (measured-surplus), "give 0 MiB (was 2308) for a 0-row
    chunk ... prefill-done" (10346), FILL refilled, the next 34248-row prompt asked 4114 MiB again (10389). With the linger the
    room stays across the gap, and goes back only once no long prefill came for FLLIPER_FORMHP_CHUNK_ROOM_LINGER_S."""
    hs = _hostslots()
    ex = hs._Ex(transient=4114 * MIB)
    f = hs._fit(monkeypatch, ex, 5224, sample=(12928, 5892 * MIB))
    t = [1000.0]
    f.clock = lambda: t[0]
    monkeypatch.setattr(cf, "room_linger_s", lambda: 5.0, raising=False)
    f.room(8768, 3638)  # the tail of the 16566-row prompt (line 10303/10309)
    assert ex.calls == [], ex.calls  # before: 2308 MiB given back (measured-surplus of a tail)
    t[0] += 0.5
    f.room(f.cap, 0)  # idle path between the prompts (scheduler: no chunked request, empty queue)
    assert ex.calls == [] and ex.transient == 4114 * MIB  # before: "give 0 MiB (was 2308) ... prefill-done"
    t[0] += 6.0  # no long prefill for longer than the linger: back to the experts
    f.room(f.cap, 0)
    assert ex.calls and ex.transient < 4114 * MIB, ex.calls


def test_a_full_cap_over_lend_is_still_trimmed_at_once(monkeypatch):
    """formb69's rule stays: a surplus over a FULL-cap chunk is an over-lend and goes back without waiting."""
    hs = _hostslots()
    ex = hs._Ex(transient=6000 * MIB)
    f = hs._fit(monkeypatch, ex, 20000, sample=(16384, 2000 * MIB))
    f.clock = lambda: 1000.0
    monkeypatch.setattr(cf, "room_linger_s", lambda: 5.0, raising=False)
    f.room(16384, 50000)
    assert ex.calls and ex.transient < 6000 * MIB, ex.calls


class _Ctl:
    def __init__(self, kind, ack_after):
        self.last_kind = kind
        self.n = 0
        self.ack_after = ack_after

    def acked(self):
        self.n += 1
        return self.n > self.ack_after


def test_repro_formb82_a_prepare_ack_is_awaited_bounded():
    """Lines 10387ff: every decision the grow dropped the cascade's job (kv_cancel=7..18) and was refused on its PREPARE's
    pending ack; the peers ack a PREPARE on their swap thread within ~35-56 ms (FORMHP-SWAP-PEER ... prepare ... ms=)."""
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt.layers.moe.formhp_control import KIND_COMMIT, KIND_PREPARE

    clock = [0.0]

    def sleep(s):
        clock[0] += s

    ctl = _Ctl(KIND_PREPARE, ack_after=40)  # acked after ~40 ms of polling
    assert KE.await_prepare_ack(ctl, 0.5, clock=lambda: clock[0], sleep=sleep)
    assert clock[0] < 0.5
    # bounded: a PREPARE never acked returns False after the bound
    clock[0] = 0.0
    assert not KE.await_prepare_ack(_Ctl(KIND_PREPARE, ack_after=10 ** 9), 0.5, clock=lambda: clock[0], sleep=sleep)
    assert 0.5 <= clock[0] < 0.6
    # a COMMIT is acked only at the peers' next round start: no wait at all
    clock[0] = 0.0
    assert not KE.await_prepare_ack(_Ctl(KIND_COMMIT, ack_after=1), 0.5, clock=lambda: clock[0], sleep=sleep)
    assert clock[0] == 0.0


# ---------------------------------------------------------------------------------------------------------------------
# 5. formhp-swapbatch-1027 (formb82 bs6): the swap cascade ran batch=1 at 0.20 GB/s
# ---------------------------------------------------------------------------------------------------------------------
def _card_mem(monkeypatch, free_mib, reserved_mib, allocated_mib, floor_mib=1104):
    import types as _t

    from flliper.srt.managers import corridor_guard as cg

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (free_mib * MIB, 32111 * MIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: reserved_mib * MIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: allocated_mib * MIB)
    monkeypatch.setattr(cg, "corridor_floor_for_current_device", lambda *a, **k: _t.SimpleNamespace(mib=floor_mib))
    from flliper.srt.layers.moe import formhp_swap_cascade as _sc

    if hasattr(_sc, "_FLOOR_CACHE"):  # formhp-bs6r3-1027: the floor is cached per process; a test's floor starts fresh
        monkeypatch.setitem(_sc._FLOOR_CACHE, "bytes", None)


def test_repro_formb82_bs6_the_swap_staging_counts_the_general_cache(monkeypatch):
    """PDFLIP-VRAM-PEAK card_free_mib=161 and PDFLIP-GRAPH-POOL allocator_cache_mib=1577 / general_cache_mib=992 (private 585)
    during bs6; FORMHP-SWAP-LINKS job=145 'free_above_floor_mib=0 ... batch=1', FORMHP-SWAP job=145 gbps=0.202."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    from flliper.srt.layers.moe import formhp_swap_tune as st
    from flliper.srt.planner import graph_pool_ledger as gpl

    _card_mem(monkeypatch, free_mib=161, reserved_mib=36000 + 1577, allocated_mib=36000)
    monkeypatch.setitem(gpl._LAST_PRIVATE_FREE, "bytes", 585 * MIB)
    # formhp-swaproom-1027 (formb92 card_free_mib=3): the general cache is handed to the driver FIRST -- the room is then
    # driver-backed (free above the hard line and the decode's reserve), never the main stream's cache the refill stream
    # cannot reuse (the allocator took new segments down to ~0 MiB driver-free)
    trims = []

    def empty_cache():
        trims.append(1)
        _card_mem(monkeypatch, free_mib=161 + 992, reserved_mib=36000 + 585, allocated_mib=36000)

    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setitem(sc._SWAPROOM, "t", 0.0)
    dev = torch.device("cuda", 0)
    room = sc.staging_room_bytes(dev)
    assert trims == [1] and room == (161 + 992 - 512 - 512) * MIB, (room or 0) // MIB  # before 7b5337f39: 0
    _card_mem(monkeypatch, free_mib=161 + 992, reserved_mib=36000 + 585, allocated_mib=36000)
    eb = 2_764_824  # FORMHP-SWAP-TUNE expert bytes (EXPERT_LAYER_BYTES)
    fake = type("T", (), {"device": dev, "expert_bytes": eb, "s": type("S", (), {"seed_convert_batch": 8})()})()
    n = int(st.SwapTuner.convert_batch(fake, 192).value)
    assert n >= 8, n  # before 7b5337f39: 1 -- one conversion launch + D2H + sync per expert
    # never below the near-OOM side: a cache smaller than the decode's reserve gives no extra room
    _card_mem(monkeypatch, free_mib=161, reserved_mib=36000 + 700, allocated_mib=36000)
    assert sc.staging_room_bytes(dev) == 0


def test_without_a_graph_pool_record_the_cache_is_not_counted(monkeypatch):
    """The peers write no PDFLIP-GRAPH-POOL record (formb82: 0 lines on TP1/TP2): their room stays the driver-free rule."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    from flliper.srt.planner import graph_pool_ledger as gpl

    _card_mem(monkeypatch, free_mib=161, reserved_mib=36000 + 1577, allocated_mib=36000)
    monkeypatch.setitem(gpl._LAST_PRIVATE_FREE, "bytes", None)
    assert sc.staging_room_bytes(torch.device("cuda", 0)) == 0
    _card_mem(monkeypatch, free_mib=2000, reserved_mib=36000, allocated_mib=36000)
    assert sc.staging_room_bytes(torch.device("cuda", 0)) == (2000 - 1104) * MIB  # the corridor rule as before


# ---------------------------------------------------------------------------------------------------------------------
# 6. formhp-swappace-1027 (formb82 bs6): pace and COMMIT parts sized for 17-ms rounds while the rounds took ~115 ms
# ---------------------------------------------------------------------------------------------------------------------
def _bs6_tuner():
    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    from flliper.srt.layers.moe import formhp_swap_tune as st

    tn = st.SwapTuner(sc.CascadeSettings(), layers=48)
    for _ in range(64):
        tn.on_clock({"span_ms": 17.06})  # FORMHP-SWAP-TUNE t_round_s=0.01706 (the window-span history)
    t = 0.0
    for _ in range(40):
        tn.on_tick(t)
        t += 0.115  # HOSTCLOCK wall_ms 113-124 at bs6
    return tn


def test_repro_formb82_the_pace_follows_the_wall_round(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_tune as st

    monkeypatch.setattr(st, "_env_frac", lambda name, d: d, raising=False)
    tn = _bs6_tuner()
    assert abs(tn.t_round().value - 0.01706) < 1e-9
    assert abs(tn.pace_s().value - 0.25 * 0.115) < 1e-6, tn.pace_s()  # before: 0.01706 (218 pace waits in job 145)
    # bs1-like rounds (17 ms wall): unchanged
    tn2 = st.SwapTuner(tn.s, layers=48)
    tn2.on_clock({"span_ms": 17.06})
    for i in range(10):
        tn2.on_tick(i * 0.017)
    assert abs(tn2.pace_s().value - 0.01706) < 1e-9


def test_repro_formb82_commit_parts_follow_the_wall_round(monkeypatch):
    """FORMHP-SWAP job=145/146 commit_parts=36/44 lane_items=8/5 at ~115-ms rounds (one part per round = ~5 s)."""
    from types import SimpleNamespace

    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    from flliper.srt.layers.moe import formhp_swap_tune as st

    monkeypatch.setattr(st, "_env_frac", lambda name, d: d, raising=False)
    drv = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    drv.settings = sc.CascadeSettings()
    drv.mailbox = SimpleNamespace(codec=SimpleNamespace(nbytes=2_770_000))
    drv._land_rate, drv._part_fixed_s = 0.0, 0.0
    drv.executor = SimpleNamespace(tuner=_bs6_tuner())
    assert abs(drv.commit_budget_s() - 0.05 * 0.115) < 1e-9
    n = drv.commit_lane_items()
    assert n >= 24, n  # before: 4 (1 ms x 12 GB/s / 2.77 MB)
    drv.executor = SimpleNamespace(tuner=None)
    assert drv.commit_lane_items() == 4  # no measured round: the 1-ms budget as before


# ---------------------------------------------------------------------------------------------------------------------
# 7. formhp-reservepin-1027: RESERVE rows were never page-locked (COLDSTREAM unmapped_experts=6194, copied pageable)
# ---------------------------------------------------------------------------------------------------------------------
def test_a_reserve_row_is_page_locked_when_a_demotion_first_fills_it():
    import mmap

    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML

    gu_shape, dn_shape = (1280, 40, 36), (2560, 10, 36)
    ng, nd = 1280 * 40 * 36, 2560 * 10 * 36
    rec = KE._row_stride(ng, nd)
    assert rec == 2764800 and rec % 4096 == 0  # each row starts on a page: one registration per row, no overlap
    mm = mmap.mmap(-1, KE.reserve_map_bytes(2, rec), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    flat = torch.frombuffer(mm, dtype=torch.uint8)
    rows = []
    for j in range(2):
        e = ExpertGGML(flat[j * rec:j * rec + ng].view(gu_shape), flat[j * rec + ng:j * rec + ng + nd].view(dn_shape),
                       0.0, 0.0, 0.0)
        e._arena, e._reserve, e._filled, e._reserve_map = None, True, False, mm
        rows.append(e)
    plain = ExpertGGML(torch.zeros(gu_shape, dtype=torch.uint8), torch.zeros(dn_shape, dtype=torch.uint8), 0.0, 0.0, 0.0)
    store = sc.HostSwapStore(None, {0: rows + [plain]})
    calls = []
    store.pin_fn = lambda a, s: calls.append((a, s)) or 0
    store.pin_async = False
    staged = ExpertGGML(torch.ones(gu_shape, dtype=torch.uint8), torch.ones(dn_shape, dtype=torch.uint8), 1.0, 1.0, 1.0)
    base = rows[0].gu.data_ptr()
    store.write(sc.TIER_CPU, 0, 1, staged)
    assert calls == [(base + rec, rec)], calls  # before: never registered (pageable H2D in the cold stream)
    store.write(sc.TIER_CPU, 0, 1, staged)  # refilled: registered once
    store.write(sc.TIER_CPU, 0, 2, staged)  # a boot CPU row (already in the pinned arena): not touched here
    assert len(calls) == 1 and store.reserve_pin["rows"] == 1 and store.reserve_pin["bytes"] == rec
    # a failed registration is counted and named, the row stays usable (pageable)
    store.pin_fn = lambda a, s: 1
    store.write(sc.TIER_CPU, 0, 0, staged)
    assert store.reserve_pin["failed"] == 1 and "error 1" in store.reserve_pin["error"]
    assert int(rows[0].gu[0, 0, 0]) == 1


# ---------------------------------------------------------------------------------------------------------------------
# 8. formhp-peercap-1027: the 3080 share of a job was fixed at 96 per peer (pairs=256 every job, deferred 2700-6400)
# ---------------------------------------------------------------------------------------------------------------------
def test_a_saturated_peer_side_takes_sat_boost_times_its_cap():
    import numpy as np
    import test_formhp_swap_lfu_1026 as lfu

    sc = lfu.sc
    L = 60
    tabs = lfu.tables(L)
    ex = lfu.lexec(tabs, lfu.lsettings(slots_per_peer=64, peer_adapt_swaps=8))
    rng = np.random.default_rng(1)
    for l in range(L):
        row = np.zeros(lfu.E)
        row[lfu.ids_of(tabs, lfu.TIER_HOST, l)] = 100.0  # the 5090 stays: only the 3080s take CPU experts
        row[lfu.ids_of(tabs, lfu.TIER_PEER1, l) + lfu.ids_of(tabs, lfu.TIER_PEER2, l)] = 1.0
        for e in lfu.ids_of(tabs, lfu.TIER_CPU, l)[:6]:
            row[e] = 20.0 + rng.random()
        ex.heat[l] = row

    def peer_in(chosen):
        return lfu._into(ex, chosen)[1]

    first = peer_in(ex.plan_programs()[0])
    assert all(v <= 8 for v in first.values()), first  # the cap (peer_adapt_swaps=8) as before
    assert ex.peer_saturated and ex.peer_ranked >= 2 * 8 * 2  # 360 ranked CPU->3080 candidates
    second = peer_in(ex.plan_programs()[0])
    assert any(v > 8 for v in second.values()) and all(v <= 8 * 4 for v in second.values()), second
    sc.check_permutation(sc.net_moves(ex.tables, ex.plan_programs()[0]))


# ---------------------------------------------------------------------------------------------------------------------
# 9. formhp-bs6r3-1027: the swap staging asked NVML for the corridor floor on every batch (py-spy formb86 TP0)
# ---------------------------------------------------------------------------------------------------------------------
def test_the_swap_staging_reads_the_corridor_floor_once_per_cache_window(monkeypatch):
    import types as _t

    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    from flliper.srt.managers import corridor_guard as cg
    from flliper.srt.planner import graph_pool_ledger as gpl

    calls = []
    _card_mem(monkeypatch, free_mib=3000, reserved_mib=36000, allocated_mib=36000)
    monkeypatch.setattr(cg, "corridor_floor_for_current_device",
                        lambda *a, **k: calls.append(1) or _t.SimpleNamespace(mib=1104))
    monkeypatch.setitem(gpl._LAST_PRIVATE_FREE, "bytes", None)
    dev = torch.device("cuda", 0)
    for _ in range(50):
        assert sc.staging_room_bytes(dev) == (3000 - 1104) * MIB
    assert len(calls) == 1, len(calls)  # before: 50 (an NVML device enumeration + store read each)
