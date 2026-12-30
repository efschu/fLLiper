# SPDX-License-Identifier: Apache-2.0
"""formhp-pbmin-1104: the fastest width fixes.

Evidence:
* 230bl (``boot_weg2_dkrnfnvfp4bbar1sw311041205_e927864c93_1104_120613.D.log``), the 261k re-prefill: 97 of 109 LAYERPF decisions
  ``no_window_fits need_mib=1099511628139`` (= formhp_pfpool._UNAFFORDABLE_BYTES beyond 2 x the widest measured fresh pass); all 35 window passes
  ``measured ... peak=0 MiB ratio=0.00`` (the kept pool's credit 4367-4370 MiB taken off a 1548-MiB tensor growth); 371 of 371 decisions on
  ``basis=sequential-sample (transient x2)``.
* 230bj / 230bl / 230bm: FORMHP-ROUND of a prefill pass (round=365 cold_total=7922, door_wait "-") booked as a decode round -> "lent" 916-2474 vs
  "free" 196-487 cold per round, decode_cold_frac 1.00, "HOLD BLOCKED ... gap EMA >= break-even"; at the boot start "reason=decode cold share
  not measured".

CPU only, plain pytest, never -n. Danger directions with mutants: the learned window peak without the reserved growth (near-OOM), a price beyond the
ratchet below the boot's measured per-row evidence (near-OOM), the hold forever (package S's own mutant stays).
"""

from __future__ import annotations

import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_handback_1027 as HB  # noqa: E402
from test_formhp_k4_widenfit_1102 import BOOT_193243_WINDOW, _feed  # noqa: E402
from test_formhp_layerpf2_1031 import DEPTH, MIB, SUB, _reset, fit, need_lin  # noqa: E402,F401 -- fixtures
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_layerpf as LP  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.srt.formhp_instruments import FormhpRoundCollector  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _a_boot_whose_wavefront_has_run(monkeypatch):
    """(397) this file pins the bootstrap window's PRICE (measured tensors, range floor, measured floor) in a boot whose wavefront has run. A
    boot without one wavefront pass plans a bootstrap window only when it also fits as ONE range: test_formhp_layerpf2_1031.py::test_397_*."""
    from flliper.srt import formhp_pf_overlap as _pfo397

    monkeypatch.setattr(_pfo397, "wave_ok_count", lambda: 1)


@pytest.fixture
def widen_iso(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_WIDEN_FIT", "1")
    monkeypatch.setattr(pp, "_WIDEN", [])
    monkeypatch.setattr(pp, "_WIDEN_PTS", [])
    monkeypatch.setattr(pp, "_WIDEN_WIDE", [])
    monkeypatch.setattr(pp, "_WIDEN_FIT_SAID", {"key": None})


def _red(check, *args) -> None:
    with pytest.raises(AssertionError):
        check(*args)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# B1: the window's peak, gross on both sides
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _ran_window(f, monkeypatch, *, alloc_mib, res_mib, credit_mib=4370, rows=6144, k=2, rmax=4096, pred_mib=3242, fresh=False):
    """One window pass: decided (``_vw``), a forward ran, the peaks read from the decision's watch."""
    seen = []
    monkeypatch.setattr(LP, "learn", lambda pred, meas, avail, line, into_line=None, margin_at_plan=None: seen.append((pred, meas, into_line)) or "")
    monkeypatch.setattr(cf, "_staged_ran", lambda: 0)
    a0 = 27268 * MIB
    LP.note_pass(rows, k, rmax)  # the forward's own report of the pass that ran (review F2: the basis takes the RAN geometry)
    f._last = (rows, a0, 7)
    f._ran = (8, rows)
    f._watch_res0 = 34640 * MIB
    f._free0 = 3457 * MIB
    f._vw = {"rows": rows, "k": k, "rmax": rmax, "pred": pred_mib * MIB, "avail": 4668 * MIB, "credit": credit_mib * MIB, "margin": 0}
    if fresh:
        f._vw["fresh"] = True  # v4: the window started a fresh pool (recorded at the plan)
    monkeypatch.setattr(f, "_peaks", lambda torch, watch: (a0 + alloc_mib * MIB, f._watch_res0 + res_mib * MIB))
    assert f._collect(object(), 8) is True
    return seen


def test_repro_230bl_the_window_inside_the_kept_pool_is_measured_not_zero(fit, monkeypatch):
    seen = _ran_window(fit, monkeypatch, alloc_mib=1548, res_mib=48)
    pred, meas, into = seen[-1]
    # gross on both sides; review F1: the card side (reserved growth + credit = 48 + 4370) is learned too -- still under the 7612 MiB gross price
    assert meas == (48 + 4370) * MIB and pred == (3242 + 4370) * MIB, (meas // MIB, pred // MIB)
    assert into is False
    assert fit.wf_sample == (6144, 2, 4096, 1548 * MIB)  # the wavefront basis of the next price


def test_the_old_reading_was_zero(fit, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_GROSS_PEAK", "0")
    seen = _ran_window(fit, monkeypatch, alloc_mib=1548, res_mib=48)
    assert seen[-1][1] == 0 and fit.wf_sample is None  # 1548 - credit 4370 -> 0: the 230bl line "peak=0 MiB ratio=0.00"


def test_danger_the_reserved_growth_of_a_fresh_window_is_learned(fit, monkeypatch):
    seen = _ran_window(fit, monkeypatch, alloc_mib=1548, res_mib=3100, credit_mib=0)
    assert seen[-1][1] == 3100 * MIB and seen[-1][2] is True  # 3100 MiB of reserved growth > 3457 free - 400 line: into the line (a trip)
    assert fit.wf_sample[3] == 3100 * MIB  # the basis carries the reserved growth of a fresh window, not the tensors alone


def test_danger_mutant_allocated_only_goes_red(fit, monkeypatch):
    def alloc_only(peak_alloc, a0, peak_res, res_base, staged, free0):
        return max(0, int(peak_alloc) - int(a0) - int(staged)), False

    monkeypatch.setattr(cf, "window_peak_bytes", alloc_only)
    _red(test_danger_the_reserved_growth_of_a_fresh_window_is_learned, fit, monkeypatch)


def test_the_measured_window_is_the_next_prices_basis_without_the_doubling(fit, monkeypatch, caplog):
    import logging

    fit.sample_ref = (3264, 1)  # a sequential sample: the old bootstrap basis (transient x2)
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_GROSS_PEAK", "0")
    w_old = fit.virtual_window(3520, 140000, False)
    fit._vw = None
    LP.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_GROSS_PEAK", "1")
    fit.wf_sample = (6144, 2, 4096, 1548 * MIB)  # 230bl: 1548 MiB at the 6144-row window (K=2, largest range 4096)
    with caplog.at_level(logging.INFO):
        w_wf = fit.virtual_window(3520, 140000, False)
    assert w_wf > w_old and w_wf >= 12288, (w_old, w_wf)
    assert any("basis=wavefront-measured" in r.getMessage() for r in caplog.records)
    assert not LP.boot_pending()  # no one-window guard on a measured basis


# ---------------------------------------------------------------------------------------------------------------------------------------------
# B2: the ratchet bounds the range, not the window
# ---------------------------------------------------------------------------------------------------------------------------------------------
WIDEST = 3264  # 230bl: the widest measured fresh pass -> ratchet 6528 rows


def _fresh_world(monkeypatch):
    def at(rows):
        return pp._UNAFFORDABLE_BYTES if int(rows) > 2 * WIDEST else int(0.9 * int(rows) * MIB)

    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda rows: True)
    monkeypatch.setattr(pp, "fresh_floor_bytes_at", at)
    monkeypatch.setattr(pp, "fresh_pool_floor_bytes", at)  # the old window-wide floor: the same evidence at the window's rows


def test_repro_230bl_the_window_wide_floor_is_the_sentinel_beyond_the_ratchet(monkeypatch):
    _fresh_world(monkeypatch)
    assert pp.fresh_pool_floor_bytes(12288) == pp._UNAFFORDABLE_BYTES  # need_mib=1099511628139 in 230bl
    rmax = LP.largest_range_rows(12288, 3, SUB, DEPTH)                  # 4096 <= the ratchet's 6528
    fl = cf.window_fresh_floor_bytes(12288, 3, SUB, DEPTH)
    assert fl == int(0.9 * rmax * MIB) + int(LP.PERSIST_MIB_PER_ROW * MIB) * (12288 - rmax)
    assert cf.window_fresh_floor_bytes(16384, 2, SUB, DEPTH) >= pp._UNAFFORDABLE_BYTES >> 1  # largest range 12288: beyond the evidence, refused
    assert cf.window_fresh_floor_bytes(16384, 4, SUB, DEPTH) < pp._UNAFFORDABLE_BYTES >> 1   # ... K=4 (largest range 4096) fits


def test_the_window_widens_past_the_old_ratchet(fit, monkeypatch):
    _fresh_world(monkeypatch)
    fit.wf_sample = (6144, 2, 4096, 1548 * MIB)
    fit._avail = 9000 * MIB
    monkeypatch.setattr(cf, "_pool_credit", lambda rows: 0)
    w_new = fit.virtual_window(3520, 140000, False)
    fit._vw = None
    LP.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_RANGE_FLOOR", "0")
    w_old = fit.virtual_window(3520, 140000, False)
    assert w_old <= 2 * WIDEST < w_new, (w_old, w_new)


def test_inside_the_kept_pool_there_is_no_fresh_floor(monkeypatch):
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda rows: False)
    assert cf.window_fresh_floor_bytes(12288, 2, SUB, DEPTH) == 0




# ---------------------------------------------------------------------------------------------------------------------------------------------
# 1. the ratchet's sentinel: beyond 2 x the widest pass the measured envelope prices
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _beyond_priced_by_the_evidence():
    _feed(BOOT_193243_WINDOW)
    f, src = pp.widen_floor(20000)  # > 2 x 9728
    assert f != float("inf") and src.endswith("_beyond"), (f, src)
    assert f >= pp.widen_mib_per_row() * 20000 - 1e-6  # never below the boot's widest evidence per row
    assert pp.widen_floor_bytes(20000) < pp._UNAFFORDABLE_BYTES >> 1
    assert pp.widen_ratchet_rows() is None  # the room's target is no longer clamped


def test_repro_the_ratchet_no_longer_returns_the_sentinel(widen_iso, monkeypatch):
    _beyond_priced_by_the_evidence()


def test_the_old_ratchet_behind_the_switch(widen_iso, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_WIDEN_BEYOND", "0")
    _feed(BOOT_193243_WINDOW)
    assert pp.widen_floor(20000) == (float("inf"), "ratchet") and pp.widen_ratchet_rows() == 2 * 9728


def test_danger_mutant_beyond_priced_below_the_evidence_goes_red(widen_iso, monkeypatch):
    real = pp.widen_floor

    def cheap(rows):
        f, src = real(rows)
        return (f * 0.5, src) if src.endswith("_beyond") else (f, src)

    monkeypatch.setattr(pp, "widen_floor", cheap)
    with pytest.raises(AssertionError):
        _beyond_priced_by_the_evidence()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 2. LAYERPF before the first measured window: the measured tensor demand, not the doubled pool price
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _boot_window(fit, caplog):
    fit.sample_ref = (3264, 1)  # a sequential sample: the bootstrap basis
    fit.demand_mib_per_row = 0.48  # 230bj CHUNK-FIT "demand 0.48 MiB/row" (allocated growth per row)
    with caplog.at_level(logging.INFO):
        return fit.virtual_window(3520, 140000, False)


def test_the_bootstrap_window_is_priced_on_the_measured_tensors(fit, monkeypatch, caplog):
    w_new = _boot_window(fit, caplog)
    assert any("basis=tensors-until-measured (0.48 MiB/row" in r.getMessage() for r in caplog.records)
    assert LP.boot_pending()  # still one window in flight until it is measured
    fit._vw = None
    LP.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_GROSS_PEAK", "0")
    w_old = _boot_window(fit, caplog)
    assert w_new > w_old, (w_new, w_old)


def test_danger_mutant_doubling_back_goes_red(fit, monkeypatch, caplog):
    monkeypatch.setattr(cf, "PHYS_TRANSIENT_MIB_PER_ROW", 0.15)
    w = _boot_window(fit, caplog)
    fit._vw = None
    LP.reset_for_tests()
    real = LP.ranged_price_bytes
    monkeypatch.setattr(LP, "ranged_price_bytes", lambda *a, **k: real(*a, **{**k, "transient_mult": 2.0}))
    w2 = _boot_window(fit, caplog)
    assert w2 < w  # the doubling narrows the window again: the test above would fail on it


def test_the_geometry_floors_an_unmeasured_tensor_demand(fit, caplog):
    fit.demand_mib_per_row = None
    fit.sample_ref = (3264, 1)
    with caplog.at_level(logging.INFO):
        fit.virtual_window(3520, 140000, False)
    assert any("basis=tensors-until-measured (0.15 MiB/row" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 3. the room hold: a prefill pass is no decode round; measure instead of block; a measured 0 counts
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_repro_230bj_a_prefill_round_is_not_booked_as_a_decode_round(monkeypatch):
    seen = []
    monkeypatch.setattr(cf, "note_round_cold", lambda cold, decode: seen.append((cold, decode)))
    col = FormhpRoundCollector(layers=2)
    col.start_round(365)
    col.mark_prefill()
    col.record_layers([3961, 3961])  # 230bj round=365 cold_total=7922, door_wait "-"
    col.finish_round()
    col.start_round(29720)
    col.record_layers([235, 236])  # the decode round right after it
    col.finish_round()
    assert seen == [(7922, False), (471, True)]


def test_danger_mutant_prefill_booked_as_decode_goes_red(monkeypatch):
    monkeypatch.setattr(FormhpRoundCollector, "mark_prefill", lambda self: None)
    with pytest.raises(AssertionError):
        test_repro_230bj_a_prefill_round_is_not_booked_as_a_decode_round(monkeypatch)


def test_the_worker_marks_its_wide_windows_as_prefill():
    import inspect

    from flliper.srt import formhp_worker_forward as wf

    src = inspect.getsource(wf)
    i = src.index("self.collector.start_round(round_no)")
    assert "mark_prefill" in src[i:i + 400] and "T > self.cpu_tier.max_rows" in src[i:i + 400]


@pytest.fixture
def cold_iso(monkeypatch):
    monkeypatch.setattr(cf, "DECODE_COLD", {"lent": [0.0, 0], "free": [0.0, 0], "after": [0.0, 0]})


def test_a_measured_zero_free_cold_is_a_measurement(cold_iso):
    cf.DECODE_COLD["lent"][:] = [0.0, 40]
    cf.DECODE_COLD["free"][:] = [0.0, 40]
    assert cf.decode_cold_measured() and cf.decode_cold_frac() == 0.0
    cf.DECODE_COLD["lent"][:] = [300.0, 40]
    assert cf.decode_cold_frac() == cf.DECODE_COLD_FRAC_MAX
    cf.DECODE_COLD["free"][:] = [0.0, 31]
    assert not cf.decode_cold_measured() and cf.decode_cold_frac() == cf.ROOM_DECODE_COLD_FRAC


def test_the_hold_prices_with_the_seed_until_measured(monkeypatch, caplog):
    """230bl "HOLD BLOCKED ... reason=decode cold share not measured": the window is priced with the seed (636 ms / 0.32 = 1987 ms > the
    1200 ms gaps) and named 'seed'."""
    f, ex = HB._held(monkeypatch)
    monkeypatch.setattr(cf, "decode_cold_measured", lambda: False)
    monkeypatch.setattr(cf, "decode_cold_frac", lambda: cf.ROOM_DECODE_COLD_FRAC)
    f.room_cost_ms = 636.0
    f._s_gap_ms, f._s_gaps = 1200.0, 3
    cf.ROOM_HOLD["said_t"] = -1e9
    with caplog.at_level("INFO", logger=cf.logger.name):
        f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient == 2000 * MIB and "seed until measured" in caplog.text


def test_switches_default_on():
    assert cf._switch("FLLIPER_FORMHP_LAYERPF_GROSS_PEAK") and cf._switch("FLLIPER_FORMHP_LAYERPF_RANGE_FLOOR")
    assert pp.widen_beyond_on()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review: F2 the basis needs the RAN pass's report, F3 floor, S1 switch, S2 lane P
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_review_f2_no_basis_without_the_ran_pass_report(fit, monkeypatch):
    _ran_window(fit, monkeypatch, alloc_mib=1548, res_mib=48)
    first = fit.wf_sample
    LP.note_pass(4000, 1, 4000)  # the forward reported a sequential pass of other rows: no basis from this window
    monkeypatch.setattr(LP, "learn", lambda *a, **k: "")
    fit._last, fit._ran = (6144, 0, 9), (10, 6144)
    fit._vw = {"rows": 6144, "k": 2, "rmax": 4096, "pred": 1, "avail": 1, "credit": 0, "margin": 0}
    monkeypatch.setattr(fit, "_peaks", lambda torch, watch: (9000 * MIB, 0))
    fit._collect(object(), 10)
    assert fit.wf_sample == first


def test_review_f3_the_wavefront_basis_never_prices_a_range_row_below_the_geometry(fit, monkeypatch, caplog):
    import logging

    fit.wf_sample = (6144, 2, 4096, 1 * MIB)  # a basis far below fixed + persistent: the transient would clamp to 0
    with caplog.at_level(logging.INFO):
        w_low = fit.virtual_window(3520, 140000, False)
    fit._vw = None
    LP.reset_for_tests()
    floor_b = int(min(need_lin(64), need_lin(6144) // 2)) + int(LP.PERSIST_MIB_PER_ROW * MIB) * 6144 + int(cf.PHYS_TRANSIENT_MIB_PER_ROW * MIB) * 4096
    fit.wf_sample = (6144, 2, 4096, floor_b)
    w_floor = fit.virtual_window(3520, 140000, False)
    assert w_low == w_floor, (w_low, w_floor)


def test_review_s1_hold_seed_switch(monkeypatch, cold_iso):
    cf.DECODE_COLD["lent"][:] = [300.0, 40]
    cf.DECODE_COLD["free"][:] = [0.0, 40]
    assert cf.decode_cold_measured() and cf.decode_cold_frac() == cf.DECODE_COLD_FRAC_MAX
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_HOLD_SEED", "0")
    assert not cf.decode_cold_measured() and cf.decode_cold_frac() == cf.ROOM_DECODE_COLD_FRAC


def test_review_s1_hold_seed_off_blocks_until_measured(monkeypatch):
    f, ex = HB._held(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_HOLD_SEED", "0")
    monkeypatch.setattr(cf, "decode_cold_measured", lambda: False)
    f.room_cost_ms = 636.0
    f._s_gap_ms, f._s_gaps = 1200.0, 3
    f.room(16384, 0, decode_live=True, long_queued=False)
    assert ex.transient < 2000 * MIB  # the old rule: no hold before the measurement


def test_review_s2_a_small_prefill_on_lane_p_is_marked_too():
    import inspect

    from flliper.srt import formhp_worker_forward as wf

    src = inspect.getsource(wf)
    i = src.index("self.collector.start_round(round_no)")
    assert "self.lane_no_door and T > 1" in src[i:i + 600]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# v3: 230bn (boot_weg2_dkrnfnvfp4bbar1sw311041414_a9a62d16f9_1104_141505.D.log) -- live OOM of pb_min v2
# ---------------------------------------------------------------------------------------------------------------------------------------------
SAMPLE_230BN = (5257, 4754 * MIB)  # "source=measured 4754 MiB at 5257 rows"


def _bn_world(fit, monkeypatch):
    """The decision: chunk 4928 rows, avail 2287 MiB, the kept pool's WIDEN credit 3498 MiB, sequential sample 4754 MiB at 5257 rows,
    tensor demand 0.38 MiB/row (the plan line said basis=tensors-until-measured (0.38 MiB/row)), fresh pool floor 0.90 MiB/row."""
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda rows: True)
    monkeypatch.setattr(pp, "fresh_floor_bytes_at", lambda rows: int(0.90 * int(rows) * MIB))
    monkeypatch.setattr(cf, "_pool_credit", lambda rows: 3498 * MIB)
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 0)
    fit.sample = SAMPLE_230BN
    fit.sample_ref = (5257, 1)
    fit.demand_mib_per_row = 0.38
    fit._avail = 2287 * MIB
    LP.reset_for_tests()
    return fit


def _no_window_below_the_measured_peak(fit, monkeypatch):
    f = _bn_world(fit, monkeypatch)
    w = f.virtual_window(4928, 117922, False)
    if f._vw is None:
        assert w == 4928
        return
    rows, k = int(f._vw["rows"]), int(f._vw["k"])
    gross = int(f._vw["pred"]) + int(f._vw["credit"])
    rmax = LP.largest_range_rows(rows, k, SUB, DEPTH)
    floor = int(4754 * MIB * min(rows, 2 * rmax) / 5257)  # computed here, independent of the code under test
    assert gross >= floor, (rows, k, gross // MIB, floor // MIB)


def test_repro_230bn_no_window_is_priced_below_the_measured_chunk_peak(fit, monkeypatch):
    _no_window_below_the_measured_peak(fit, monkeypatch)


def test_repro_230bn_without_the_floor_the_12288_window_is_planned_cheap(fit, monkeypatch):
    """RED on v2 (the live OOM): the 12288-row window of 3 x 4096 is planned at a net price of ~660 MiB."""
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_MEASURED_FLOOR", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_WIDEN_CREDIT_TWO_SAMPLES", "0")  # v2 had no v4 credit rule either (the live credit 3498 MiB)
    f = _bn_world(fit, monkeypatch)
    w = f.virtual_window(4928, 117922, False)
    assert w >= 12288 and f._vw is not None and int(f._vw["pred"]) < 1263 * MIB, (w, f._vw)
    with pytest.raises(AssertionError):
        _no_window_below_the_measured_peak(fit, monkeypatch)


def test_danger_mutant_measured_floor_zero_goes_red(fit, monkeypatch):
    monkeypatch.setattr(cf, "window_measured_floor_bytes", lambda *a, **k: 0)
    with pytest.raises(AssertionError):
        _no_window_below_the_measured_peak(fit, monkeypatch)


def test_the_measured_floor_numbers(monkeypatch):
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda rows: True)
    # 2 x 4096 live = 7408 MiB + (v4 V3-2) the persistent bytes of the 4096 rows not live
    assert cf.window_measured_floor_bytes(12288, 3, SUB, DEPTH, SAMPLE_230BN) == int(4754 * MIB * 8192 / 5257) + int(0.06 * MIB) * 4096
    r2 = LP.largest_range_rows(4096, 2, SUB, DEPTH)
    live2 = min(4096, 2 * r2)
    assert cf.window_measured_floor_bytes(4096, 2, SUB, DEPTH, SAMPLE_230BN) == int(4754 * MIB * live2 / 5257) + int(0.06 * MIB) * (4096 - live2)
    assert cf.window_measured_floor_bytes(12288, 3, SUB, DEPTH, None) == 0
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda rows: False)
    assert cf.window_measured_floor_bytes(12288, 3, SUB, DEPTH, SAMPLE_230BN) == 0  # inside the kept pool: the credit pays, no such floor


# ---------------------------------------------------------------------------------------------------------------------------------------------
# v4: review of v3 ("Nachtrag v3"): V3-1 the sample-peak floor until a fresh window is measured, V3-2 the persistent
# bytes of the rows not live, SOLL depth from the geometry, SOLL the WIDEN credit on one sample
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _floor_parts(rows, k, depth=DEPTH):
    rmax = LP.largest_range_rows(rows, k, SUB, depth)
    live = min(rows, int(max(2, depth) * rmax))
    return int(4754 * MIB * live / 5257) + int(0.06 * MIB) * (rows - live)  # independent of the code under test


def test_v4_v3_2_the_rows_not_live_keep_their_persistent_bytes(monkeypatch):
    """8192 rows / K=4 (the window v3 planned at 230bn): 2 x 2048 live + 0.06 MiB x 4096 rows not live = +246 MiB (measured window: no sample peak)."""
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda rows: True)
    got = cf.window_measured_floor_bytes(8192, 4, SUB, DEPTH, SAMPLE_230BN, True)
    assert got == _floor_parts(8192, 4), (got // MIB, _floor_parts(8192, 4) // MIB)
    assert got - int(4754 * MIB * 4096 / 5257) == int(0.06 * MIB) * 4096  # the +246 MiB


def test_v4_v3_1_until_a_fresh_window_is_measured_a_wider_window_costs_the_sample_peak(monkeypatch):
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda rows: True)
    assert _floor_parts(8192, 4) < 4754 * MIB  # the v3 figure: under the narrower pass's measured peak
    assert cf.window_measured_floor_bytes(8192, 4, SUB, DEPTH, SAMPLE_230BN) == 4754 * MIB  # unmeasured: the sample's peak
    assert cf.window_measured_floor_bytes(5257, 2, SUB, DEPTH, SAMPLE_230BN) >= 4754 * MIB  # as wide as the sample pass
    # narrower than the sample pass: not a comparable width, the live-rows floor alone
    assert cf.window_measured_floor_bytes(4096, 2, SUB, DEPTH, SAMPLE_230BN) == _floor_parts(4096, 2)
    # a measured fresh window lifts it
    assert cf.window_measured_floor_bytes(8192, 4, SUB, DEPTH, SAMPLE_230BN, True) == _floor_parts(8192, 4)
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_SAMPLE_PEAK_FLOOR", "0")
    assert cf.window_measured_floor_bytes(8192, 4, SUB, DEPTH, SAMPLE_230BN) == _floor_parts(8192, 4)


def test_v4_depth_holds_as_many_ranges_live_as_the_pipeline(monkeypatch):
    """SOLL: the ranges held live = max(2, buffer_depth) -- a depth-3 pipeline holds 3 ranges (never fewer than 2 at depth 1)."""
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda rows: True)
    assert cf.window_measured_floor_bytes(12288, 4, SUB, 3, SAMPLE_230BN, True) == _floor_parts(12288, 4, 3)
    assert _floor_parts(12288, 4, 3) > _floor_parts(12288, 4, 2)
    assert cf.window_measured_floor_bytes(12288, 4, SUB, 1, SAMPLE_230BN, True) == _floor_parts(12288, 4, 1)  # 2 ranges at depth 1


def test_v4_a_measured_fresh_window_lifts_the_sample_peak_floor(fit, monkeypatch):
    assert fit._wf_fresh_measured is False
    _ran_window(fit, monkeypatch, alloc_mib=1548, res_mib=48)  # inside the kept pool: no fresh-pool evidence
    assert fit._wf_fresh_measured is False
    _ran_window(fit, monkeypatch, alloc_mib=4000, res_mib=0, fresh=True)  # no reserved-growth reading: no card-side evidence
    assert fit._wf_fresh_measured is False
    _ran_window(fit, monkeypatch, alloc_mib=4000, res_mib=3400, fresh=True)  # into the near-OOM line (free0 3457): a trip, no evidence
    assert fit._wf_fresh_measured is False
    _ran_window(fit, monkeypatch, alloc_mib=4000, res_mib=1800, fresh=True)  # a fresh window measured on the card side, no trip
    assert fit._wf_fresh_measured is True


def test_v4_a_tripped_learn_does_not_lift_it(fit, monkeypatch):
    _ran_window(fit, monkeypatch, alloc_mib=4000, res_mib=1800, fresh=True)
    assert fit._wf_fresh_measured is True
    fit2 = cf.ChunkFit(16384, 64)
    monkeypatch.setattr(LP, "learn_state", lambda: {"trip": 2, "margin_bytes": 0})
    _ran_window(fit2, monkeypatch, alloc_mib=4000, res_mib=1800, fresh=True)
    assert fit2._wf_fresh_measured is False


def test_v4_the_plan_records_whether_the_window_starts_a_fresh_pool(fit, monkeypatch):
    f = _bn_world(fit, monkeypatch)
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 399 * MIB)
    f.virtual_window(4928, 117922, False)
    if f._vw is not None:
        assert f._vw["fresh"] is True
    assert cf._vw_fresh_pool(8192) is True
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda rows: False)
    assert cf._vw_fresh_pool(8192) is False


def test_v4_danger_mutant_the_floor_lifted_without_a_measurement_goes_red(fit, monkeypatch):
    """Danger direction (window priced under the measurement): with the sample-peak floor lifted as if a fresh window had been measured, the
    reviewer's principle test on the live 230bn numbers goes red -- (8192, 4) gross under 4754 MiB."""
    import test_rv_live230bn_1104 as RV

    fit._wf_fresh_measured = True
    with pytest.raises(AssertionError):
        RV.test_rv_live_230bn_a_window_is_never_priced_under_the_measured_peak_of_a_narrower_pass(fit, monkeypatch)


def test_v4_the_live_230bn_numbers_plan_no_window_under_the_sample_peak(fit, monkeypatch):
    import test_rv_live230bn_1104 as RV

    w = RV._live(fit, monkeypatch)
    vw = fit._vw
    assert vw is None or int(vw["rows"]) < 5257 or int(vw["pred"]) + int(vw["credit"]) >= 4754 * MIB, (w, vw)


def test_v4_a_fresh_window_takes_the_widen_credit_in_full_only_from_two_drops(monkeypatch):
    saved = list(pp._WIDEN_RET)
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda rows: True)
    monkeypatch.setattr(cf, "_pool_credit", lambda rows: 3498 * MIB)
    try:
        pp._WIDEN_RET[:] = [1.0]  # 230bn: "returned share 1.000 (min of the recent 1)"
        assert cf._window_credit(12288) == int(3498 * MIB * 0.8)
        pp._WIDEN_RET[:] = [0.6]
        assert cf._window_credit(12288) == 3498 * MIB  # a measured share under 0.8 stands (already in the credit)
        pp._WIDEN_RET[:] = [1.0, 1.0]
        assert cf._window_credit(12288) == 3498 * MIB  # two drops: the measured share
        pp._WIDEN_RET[:] = []
        assert cf._window_credit(12288) == int(3498 * MIB * 0.8)  # nothing measured: 1.0 assumed, at most 0.8
        pp._WIDEN_RET[:] = [1.0]
        monkeypatch.setattr(pp, "fresh_pool_pass", lambda rows: False)
        assert cf._window_credit(4096) == 3498 * MIB  # inside the kept pool: the pool's own free bytes, no WIDEN
        monkeypatch.setattr(pp, "fresh_pool_pass", lambda rows: True)
        monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_WIDEN_CREDIT_TWO_SAMPLES", "0")
        assert cf._window_credit(12288) == 3498 * MIB
        assert pp.widen_return_frac() == pytest.approx(1.0)  # the chunk path's share is untouched
    finally:
        pp._WIDEN_RET[:] = saved


def test_v4_the_window_plan_records_the_credit_it_subtracted(fit, monkeypatch):
    saved = list(pp._WIDEN_RET)
    try:
        pp._WIDEN_RET[:] = [1.0]
        f = _bn_world(fit, monkeypatch)
        f.virtual_window(4928, 117922, False)
        if f._vw is not None:
            assert int(f._vw["credit"]) == int(3498 * MIB * 0.8)
    finally:
        pp._WIDEN_RET[:] = saved
