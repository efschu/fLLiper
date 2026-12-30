"""formb29/30/32: the first 16384-row prefill chunk OOM'd on the Form B host; the chunk is now the largest that fits."""

import types

from flliper.srt import formhp_chunk_fit as cf

# 7xc harness fix (review-surplus-1109): _fresh_helpers() imported these only AFTER the Fake torch sat in sys.modules, so the first import of
# formhp_kv_elastic ran against the Fake (4 of 18 red on every line). Import them at module level, with the real torch, before any test installs the Fake.
import importlib

for _m in ("flliper.srt.formhp_pfpool", "flliper.srt.formhp_kv_elastic", "flliper.srt.formhp_kvstream", "flliper.srt.formhp_plan",
           "flliper.srt.expfmt.entry", "flliper.srt.formhp_model_geometry"):
    importlib.import_module(_m)

MIB = 1 << 20


def _fresh_helpers():  # test-leaks-1103
    """Undo the boot-wide helper state a preceding test file leaves in sys.modules: the pool learning of the pass pool, the
    tier-excess memo of the plan, the measured lines of CHUNK-FIT, the attn-stage instrument and the boot format / geometry steer
    every later price -- alone, a fresh import starts at these values; combined, the file before this one taught them its readings
    and the floor pairs (formb55/formb80) then compare against another file's line. Seed the SINGLETONS in sys.modules (importlib
    returns the live instance -- popping it would leave this header's `cf` alias bound to the dead copy), never the Fake in
    ``sys.modules["torch"]`` itself: the setters run while the header's chain still holds the real torch. Called after every
    ``setitem`` of the Fake."""
    import importlib
    import sys

    pp = importlib.import_module("flliper.srt.formhp_pfpool")
    ke = importlib.import_module("flliper.srt.formhp_kv_elastic")
    ks = importlib.import_module("flliper.srt.formhp_kvstream")
    P = importlib.import_module("flliper.srt.formhp_plan")
    ef = importlib.import_module("flliper.srt.expfmt.entry")
    fmg = importlib.import_module("flliper.srt.formhp_model_geometry")
    gpl = importlib.import_module("flliper.srt.planner.graph_pool_ledger")
    # nemochonk-1219 (t1): the graph pools' last PDFLIP-GRAPH-POOL record is process state too -- test_formhp_pfpool_fix_1030 leaves its 962 MiB
    # graph-private record behind, and every decision of this file then read "avail = free + cache - graph-private 962" (red behind that file only,
    # on the base f49db0973c as well: "[4096, 2304, 1344, 1216, ...] assert 1216 >= 2304"). Alone the record does not exist.
    gpl._LAST_PRIVATE_FREE.clear()
    gpl._LAST_PRIVATE_FREE.update(bytes=None, excluded=0)
    ke.install(None)
    ke.set_boot_tokens(None)
    ke.CONVERT_PTS.clear()
    ke.COPYDOWN_MS[:] = [0.0, 0]
    ks._STAGE.update(row_bytes=0, peak=0, rem=None, priced=0, bytes_total=0, reqs=(), topk_cells=0, priced_cpr=0, last_cap=0, last_credit=0, priced_cap=0, priced_credit=0)
    for _k, _v in list(ks._ATT.items()):  # GENERALLY: a key added on the product side must not survive from the file before
        ks._ATT[_k] = [] if isinstance(_v, list) else (0.0 if isinstance(_v, float) else 0)
    ef.set_current(None)
    fmg.set_boot_geometry(None)
    sc = sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
    if sc is not None:  # cf.cascade_installed() reads the bare attrs (formhp_chunk_fit.py:293): a cascade left installed by the
        sc._INSTALLED = None  # file before this one switches the hand-back keep of every price onto the installed-driver branch
        sc._PIN_RING = None   # -- a fresh import starts without driver and ring, so seed them back. Without a loaded module the
        if hasattr(sc, "set_pass_stage_book"):  # defaults already are these values; the getters use sys.modules.get, no import.
            sc.set_pass_stage_book(None)
    for _k in list(pp.STATS):
        pp.STATS[_k] = 0 if not isinstance(pp.STATS[_k], float) else 0.0
    pp._PASS.update(active=False, pools=[], rows=0, stream=0, thread=0)
    pp._SAID.clear(); pp._KEPT.clear(); pp._RATIO.clear(); pp._PTS.clear()
    pp._LEND.clear(); pp._LEND["rows_max"] = 0
    pp._EMPTY.clear(); pp._EMPTY["want"] = False
    pp._CREDIT_CACHE.clear(); pp._CREDIT_CACHE.update(key=None, free=0, whole=0)
    pp._OUTSIDE.clear(); pp._FRESH.clear(); pp._FRESH_ROWS.clear()
    pp._CTX.clear(); pp._CTX["prefix"] = 0
    pp._OUT_FORM.clear(); pp._OUT_FORM_CLEAN.clear()
    pp._OUT_FORM_WIN.clear(); pp._OUT_FORM_CLEAN_WIN.clear()
    pp._LASTPASS.update(id=0, res_start=0, pool_start=0, pool_after=0, rows=0, emptied=0, cache_start=0, creep=0, ctx_end=0, returned=0)
    pp._LASTPASS.update({k: (0 if not isinstance(v, float) else 0.0) for k, v in pp._LASTPASS.items()})
    pp._CREDIT_CACHE.update(key=None)
    P._TIER_EXCESS_MEMO.clear(); del P._TIER_EXCESS_SAID[:]
    pp._WIDEN.clear(); pp._WIDEN_RET.clear(); pp._POOL_STREAM["h"] = None
    pp._PASS_PEAK.update(watch=None, id=0)
    pp._QSA.update(ratio=0, budget=0, block_q=1)
    pp._WIDEN_PTS.clear(); pp._WIDEN_WIDE.clear(); pp._WIDEN_FIT_SAID.update(key=None)
    pp._WIDEN_LINE_MEMO.clear(); pp._EMPTY_COUNT_T["t"] = -1e18
    pp._PASS_MS.clear(); pp._DROP.update(want=False, assume=False)
    pp._SIDE_STREAMS.clear(); pp._STREAM_NAMES.clear()
    pp._OT.update({k: (False if isinstance(v, bool) else ([] if isinstance(v, list) else 0)) for k, v in pp._OT.items()})
    cf.CEILING_PESSIMISTIC.update(n=0, t=-1e18)
    cf.RING_DROP.update(drops=0, mib=0.0, side_skips=0)
    cf.DECODE_COLD.update(lent=[0.0, 0], free=[0.0, 0], after=[0.0, 0])
    cf._HOLD_AFTER["left"] = 0
    cf._TREE_CACHE["tc"] = None
    cf.SWALLOWED.clear()
    cf.READ_CREDIT.update(hit=0, zero=0, wait=0, wait_ms=0.0, unprobed=0, untracked=0)
    cf.PREFILL_ROUNDS.clear(); cf.PREFILL_WALL_SUM[:] = [0.0]
    cf.EMPTY_CACHE_STATS.update({k: 0 for k in cf.EMPTY_CACHE_STATS})
    cf.CACHE_TRIM.update({k: (0 if k != "t" else -1e9) for k in cf.CACHE_TRIM})
    cf.EMPTY_CACHE_STATS.update({k: (0 if isinstance(v, int) or v is None else 0.0) for k, v in cf.EMPTY_CACHE_STATS.items()})


def plan(rows):  # the shape of the real plan: a fixed part + per row (3586 MiB at 7158 rows on formb31's plan)
    return int((1000 + 0.36 * rows) * MIB)


def test_full_cap_when_it_fits():
    assert cf.fit_rows(16384, 20000 * MIB, 64, None, plan) == 16384


def test_largest_page_multiple_that_fits_when_the_cap_does_not():
    rows = cf.fit_rows(16384, 4000 * MIB, 64, None, plan)
    assert rows % 64 == 0 and rows < 16384
    assert plan(rows) <= (4000 - cf.NEAR_OOM_MIB) * MIB < plan(rows + 64)


def test_never_zero_the_prefill_always_advances():
    assert cf.fit_rows(16384, 100 * MIB, 64, None, plan) == 64


def test_a_measurement_replaces_the_plan_both_ways():
    plain = cf.fit_rows(16384, 6000 * MIB, 64, None, plan)
    assert cf.fit_rows(16384, 6000 * MIB, 64, (4096, 3000 * MIB), plan) < plain  # measured more: smaller chunk
    assert cf.fit_rows(16384, 3463 * MIB, 64, (4928, 790 * MIB), plan) == 16384  # formb33: measured less -> full cap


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


def test_no_sample_without_a_forward(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch", _Torch)
    _fresh_helpers()
    monkeypatch.setattr(cf, "plan_need_bytes", plan)
    fit = cf.ChunkFit(16384, 64)
    fit.decide(forward_ct=5)
    _Torch.cuda.peak = 790 * MIB
    fit.decide(forward_ct=5)  # same forward count: formb33's bogus window is not a sample
    assert fit.sample is None
    fit.note_forward(6, 4096)
    fit.decide(forward_ct=6)
    assert fit.sample is not None and fit.sample[0] == 4096


def test_formb42_the_sample_is_bound_to_the_rows_that_ran(monkeypatch):
    """formb42: decided 4928, a 44-row prefill ran, its 925 MiB peak was booked at 4928 rows -> 16384-row chunks."""
    import sys

    monkeypatch.setitem(sys.modules, "torch", _Torch)
    _fresh_helpers()
    monkeypatch.setattr(cf, "plan_need_bytes", plan)
    fit = cf.ChunkFit(16384, 64)
    fit.decide(forward_ct=5)
    _Torch.cuda.peak = 925 * MIB
    fit.note_forward(6, 44)  # a 44-row forward: too small to measure the chunk's per-row cost
    fit.decide(forward_ct=6)
    assert fit.sample is None
    fit.decide(forward_ct=7)
    _Torch.cuda.peak = 2000 * MIB
    fit.note_forward(8, 3000)  # decode forwards in between are not reported; a real prefill is
    fit.decide(forward_ct=8)
    assert fit.sample is not None and fit.sample[0] == 3000
    fit2 = cf.ChunkFit(16384, 64)
    fit2.decide(forward_ct=5)
    fit2.decide(forward_ct=6)  # a forward ran, but no prefill was reported: nothing to learn
    assert fit2.sample is None


def test_the_real_plan_prices_a_chunk():
    assert cf.plan_need_bytes(7158) > 3000 * MIB  # formb31 measured 3574 MiB at 7158 rows


def test_formb40_a_measured_big_chunk_does_not_shrink_small_chunks_to_one_page():
    # formb40: measured 2840 MiB at 4928 rows, 3175 MiB available -> the old rule gave 64 rows (150 tok/s prefill)
    rows = cf.fit_rows(16384, 3175 * MIB, 64, (4928, 2840 * MIB), plan)
    assert rows >= 4096


def test_repro_formb53_smaller_tail_chunks_never_shrink_the_next_chunk(monkeypatch):
    """formb53: 14848 rows measured 6669 MiB; tail chunks of 2176/1984/1472 rows each 'measured' ~6 GB (the fixed
    part) -> per-row rose -> 64-row chunks, ~100 tok/s. A smaller chunk must not set the slope."""
    import sys

    monkeypatch.setitem(sys.modules, "torch", _Torch)
    _fresh_helpers()
    monkeypatch.setattr(cf, "plan_need_bytes", plan)
    _Torch.cuda.free, _Torch.cuda.reserved, _Torch.cuda.alloc = 255 * MIB, 6000 * MIB, 0
    fit = cf.ChunkFit(16384, 64)
    ct = 1
    for rows, mib in [(14848, 6669), (2176, 5950), (1984, 5938), (1472, 6033)]:
        fit.decide(forward_ct=ct)
        _Torch.cuda.peak = mib * MIB
        fit.note_forward(ct + 1, rows)
        ct += 1
    fit.decide(forward_ct=ct)
    assert fit.sample == (14848, 6669 * MIB)
    assert cf.fit_rows(16384, 6197 * MIB, 64, fit.sample, plan) >= 8192
    _Torch.cuda.free, _Torch.cuda.reserved, _Torch.cuda.alloc, _Torch.cuda.peak = 8000 * MIB, 0, 0, 0


def test_repro_formb55_a_chunk_that_ran_is_a_floor_while_the_room_holds(monkeypatch):
    """formb55: avail stayed ~6115 MiB, the reserved peak stayed ~5915 MiB, and the chunk crept 5504 -> 3392."""
    import sys

    monkeypatch.setitem(sys.modules, "torch", _Torch)
    _fresh_helpers()
    monkeypatch.setattr(cf, "plan_need_bytes", plan)
    _Torch.cuda.free, _Torch.cuda.reserved, _Torch.cuda.alloc = 197 * MIB, 5918 * MIB, 0
    fit = cf.ChunkFit(16384, 64)
    first = fit.decide(forward_ct=1)
    sizes = [first]
    ct = 1
    for _ in range(5):
        _Torch.cuda.peak = 5915 * MIB
        fit.note_forward(ct + 1, sizes[-1])
        ct += 1
        sizes.append(fit.decide(forward_ct=ct))
    assert min(sizes[1:]) >= sizes[1], sizes  # never creeps below a size that already ran with this room
    _Torch.cuda.free = 0  # the room shrank by more than the slack: the floor no longer applies
    assert fit.decide(forward_ct=ct + 5) <= sizes[-1]
    _Torch.cuda.free, _Torch.cuda.reserved, _Torch.cuda.alloc, _Torch.cuda.peak = 8000 * MIB, 0, 0, 0


def test_repro_formb69_the_room_never_costs_a_decode_and_is_never_larger_than_measured(monkeypatch):
    # formb69: the room took 124->91 slots/layer for a prefill, the KV deadband held its give-back
    # 34 s -> the decoding requests ran with 1920+ experts fewer on the 5090 (door_wait 48 ms, cold 7248/round)
    from flliper.srt import formhp_kv_elastic as KE

    MiB = cf.MIB
    calls = []

    class Ex:
        transient = 0
        k = 124
        arena = types.SimpleNamespace(mapped=lambda k: 40000 * MiB, slots_boot=132)

        def set_transient(self, n):
            calls.append(n // MiB)
            self.transient = n

    ex = Ex()
    monkeypatch.setattr(KE, "installed", lambda: ex)
    monkeypatch.setattr(cf, "plan_need_bytes", plan)
    fit = cf.ChunkFit(16384, 64)
    fit._avail = 3000 * MiB
    fit.room(64, 90000)  # a prefill alone: the room is lent
    assert calls and calls[-1] > 0
    lent = calls[-1]
    fit.room(64, 90000, decoding=True)  # another request decodes: the room goes back at once, the chunk stays small
    assert calls[-1] == 0 and ex.transient == 0 and lent > 0
    # measured: a held room larger than the chunk's measured transient gives the surplus back -- for a 6272-row TAIL that
    # is the earlier behaviour, pinned with the linger off (formhp-roomhold-1027 holds a tail's room for the next prompt)
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    ex.transient = 3000 * MiB
    fit.sample = (6272, 3496 * MiB)
    fit._avail = 3000 * MiB + 3000 * MiB  # the room's bytes are free VRAM now
    need = cf.need_bytes(6272, fit.sample) // MiB
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 1)  # a band of one chunk: the room still pays here
    fit.room(16384, 6272)
    assert 0 < calls[-1] < 3000 and abs(calls[-1] - (3000 - (6000 - cf.NEAR_OOM_MIB - need))) <= 1
    # formhp-hostslots2-1027: with the default band (>= 2 saved chunks) a 6272-row tail does not keep the room at all
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 2)
    ex.transient = 3000 * MiB
    fit._room_said = None
    fit.room(16384, 6272)
    assert calls[-1] == 0 and ex.transient == 0
# ---------------------------------------------------------------------------------------------------------------------
# formhp-prefill-1027: SMALL-CHUNK NEED (formb66: 103 x 64-row chunks = 177.6 s of 357.9 s prefill; formb69)
# ---------------------------------------------------------------------------------------------------------------------
def flat_plan(rows):  # the real plan's shape below 4096 rows: flat (growth, allocator-cache post, ring are fixed there)
    return int((3000 + 0.1 * max(0, rows - 4096)) * MIB)


RING_675 = lambda rows: 675 * MIB  # noqa: E731 -- the 256-slot ring of a stream-all chunk (8 groups x 32 x 2.64 MiB)


def test_repro_formb69_a_2407_row_request_runs_as_one_chunk_not_64_rows():
    """formb69: 'CHUNK-FIT rows=64 cap=16384 need=2407 MiB avail=2747 MiB (free 895 + cache 1852) source=measured 3496
    MiB at 6272 rows' -- the request had 2407 uncached rows; two 64-row passes (~350 ms each) ran before the room came."""
    sample = (6272, 3496 * MIB)
    assert cf.need_bytes(64, sample, flat_plan) > (2747 - cf.NEAR_OOM_MIB) * MIB  # the old price: nothing fits -> 64 rows
    rows = cf.fit_rows(16384, 2747 * MIB, 64, sample, flat_plan, mib_per_row=0.30, ring=RING_675)
    assert 2368 <= rows <= cf.SMALL_MAX_ROWS, rows
    assert cf.effective_need_bytes(rows, sample, flat_plan, 0.30, RING_675) <= (2747 - cf.NEAR_OOM_MIB) * MIB


def test_small_price_floor_slack_ring_and_measured_demand():
    # the floor prices an unmeasured demand; a measured demand above the floor raises it
    lo = cf.small_need_bytes(2000, None, ring=lambda r: 0)
    assert lo == int((cf.SMALL_SLACK * cf.SMALL_FLOOR_MIB_PER_ROW * 2000 + cf.SMALL_FIXED_MIB) * MIB)
    assert cf.small_need_bytes(2000, 0.9, ring=lambda r: 0) > lo
    assert cf.small_need_bytes(2000, 0.1, ring=lambda r: 0) == lo  # below the floor: the floor
    assert cf.small_need_bytes(2000, None, ring=RING_675) == lo + 675 * MIB


def test_above_small_max_rows_only_the_measured_need_counts():
    sample = (6272, 3496 * MIB)
    for r in (cf.SMALL_MAX_ROWS + 64, 8192, 16384):
        assert cf.effective_need_bytes(r, sample, flat_plan, 0.3, RING_675) == cf.need_bytes(r, sample, flat_plan)
    # and the small price never RAISES a need
    for r in (64, 1024, 4096):
        assert cf.effective_need_bytes(r, sample, flat_plan, 5.0, RING_675) <= cf.need_bytes(r, sample, flat_plan)


def test_effective_need_is_monotone_in_rows():
    sample = (6272, 3496 * MIB)
    prev = -1
    for r in range(64, 16384 + 1, 64):
        n = cf.effective_need_bytes(r, sample, flat_plan, 0.3, RING_675)
        assert n >= prev, r
        prev = n


def test_tiny_room_still_advances_by_one_page():
    assert cf.fit_rows(16384, 600 * MIB, 64, (6272, 3496 * MIB), flat_plan, mib_per_row=0.3, ring=RING_675) == 64


def test_chunkfit_measures_the_per_row_allocation_growth(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch", _Torch)
    _fresh_helpers()
    monkeypatch.setattr(cf, "plan_need_bytes", flat_plan)
    _Torch.cuda.free, _Torch.cuda.reserved, _Torch.cuda.alloc = 8000 * MIB, 0, 0
    fit = cf.ChunkFit(16384, 64)
    fit.decide(forward_ct=1)
    _Torch.cuda.peak = 2237 * MIB  # formb: 2237 MiB transient for a 7424-row chunk
    fit.note_forward(2, 7424)
    fit.decide(forward_ct=2)
    assert abs(fit.demand_mib_per_row - 2237 / 7424) < 1e-6
    fit.decide(forward_ct=3)
    _Torch.cuda.peak = 100 * MIB  # a smaller per-row growth never lowers the measured demand (conservative)
    fit.note_forward(4, 2048)
    fit.decide(forward_ct=4)
    assert abs(fit.demand_mib_per_row - 2237 / 7424) < 1e-6
    _Torch.cuda.free, _Torch.cuda.reserved, _Torch.cuda.alloc, _Torch.cuda.peak = 8000 * MIB, 0, 0, 0


def test_repro_formb80_the_floor_pairs_rows_with_the_decision_that_issued_them(monkeypatch):
    """formb80: a chunk decided with the chunk room held (avail 3543 MiB) ran AFTER a later decision without
    the room (avail ~2272 MiB) had replaced the record; the floor became (8129 rows, 2272 MiB) and the next decision at
    2021 MiB re-issued 8129 rows (need 3060 MiB) -> CUDA OOM. The floor may never re-issue a chunk whose need exceeds avail
    because the rows came from a different, roomier decision."""
    import sys

    monkeypatch.setitem(sys.modules, "torch", _Torch)
    _fresh_helpers()
    monkeypatch.setattr(cf, "plan_need_bytes", plan)
    _Torch.cuda.reserved = _Torch.cuda.alloc = _Torch.cuda.peak = 0
    fit = cf.ChunkFit(16384, 64)
    # formhp-k4-overbook-1102 (review 56): the default path with a measured sample equal to the plan's price (need_bytes scales the plan by
    # sample / plan(sample rows) = 1): the decisions are priced as before, the unmeasured anchor (no sample yet) does not apply
    fit.sample = (64, int(cf._PLAN_DEFAULT(64)))
    _Torch.cuda.free = 5000 * MIB  # D1: the room is held
    big = fit.decide(forward_ct=1)
    assert big >= 8129
    _Torch.cuda.free = 2272 * MIB  # D2 after a non-extend forward: the room went back, record replaced
    small = fit.decide(forward_ct=2)
    assert small < 8129
    fit.note_forward(3, 8129)  # the chunk D1 issued runs now
    _Torch.cuda.free = 2021 * MIB  # D3: 2021 >= 2272 - GOOD_SLACK_MIB -- the old code re-issued 8129 here
    rows = fit.decide(forward_ct=3)
    assert rows == cf.fit_rows(16384, 2021 * MIB, 64, fit.sample, plan, mib_per_row=fit.demand_mib_per_row)
    assert rows < 8129
    assert cf.effective_need_bytes(rows, fit.sample, plan, fit.demand_mib_per_row) <= (2021 - cf.NEAR_OOM_MIB) * MIB
    # a chunk this decision DID issue still becomes the floor (formb55 behaviour kept)
    fit.note_forward(4, rows)
    _Torch.cuda.free = 2021 * MIB
    assert fit.decide(forward_ct=4) >= rows
    _Torch.cuda.free, _Torch.cuda.reserved, _Torch.cuda.alloc, _Torch.cuda.peak = 8000 * MIB, 0, 0, 0
