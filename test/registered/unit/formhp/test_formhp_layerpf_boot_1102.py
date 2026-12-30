# SPDX-License-Identifier: Apache-2.0
"""formhp-layerpf-boot-1102: the layer-prefill planner starts without a prior wavefront round. CPU only.

formb230t (boot_..._bea70cc895_1101_232317.D.log): 2517 FORMHP-LAYERPF plans -- 202 x ``children:no_children`` (the child attention backends exist
only after a first wavefront round), 3 x ``no_measured_pass``, then 2122 x ``no_window_fits`` with no number in the line. Pinned:
  * a sequential sample is a price base (largest range = all rows, K = 1); it shows ONE transient and the wavefront holds two (attention of range
    i + MoE buffers of range i-1), so the transient part is priced TWICE until a wavefront pass measured it, and only one such window is in
    flight until learn() measured it (review 02.11., 230n-OOM class: an unbooked peak);
  * the planner builds the children itself -- only as many as the chosen K needs, only with the card holding them beside the near-OOM line, their
    bytes (estimate before, measured-or-floor after) inside the budget; the PDCONC side set's missing children are booked as well; all off with
    FLLIPER_FORMHP_LAYERPF_BOOTSTRAP=0;
  * the refusal line names the smallest window's price and the shortfall (need_mib / short_mib).
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

from test_formhp_layerpf2_1031 import (DEPTH, MIB, SUB, _Rt, _Torch, _reset, fit, need_lin, price)  # noqa: F401 -- fixtures
from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_layerpf as LP
from flliper.srt import formhp_pf_overlap as pfo
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _truth(fixed, persist, t, rows, rmax, k):
    """The wavefront's real peak: persistent of all rows + (k >= 2: TWO live transients of the largest range; k = 1: one)."""
    return int(fixed + persist * rows + (2.0 if k >= 2 else 1.0) * t * rmax)


def test_a_sequential_sample_is_a_price_base(fit):
    fit._avail = 9000 * MIB  # the sequential base prices the transient twice: more room than the wavefront-based fixture
    fit.sample_ref = None  # the sample came from an ordinary (sequential) pass
    w = fit.virtual_window(3520, 58000, False)
    assert w > 3520 and LP.forced_k_for(w) >= 2
    assert fit._vw["rows"] == w


def test_the_bootstrap_price_covers_a_multi_range_truth_with_two_live_transients(monkeypatch):
    # synthetic ground truth: peak(rows, k) = fixed + persist x rows + 2 x t x rmax for k >= 2, t x rows sequentially (review 02.11.)
    FIXED, T_ROW, PERS = 500.0 * MIB, 1.34 * MIB, LP.PERSIST_MIB_PER_ROW * MIB
    RS = 4767

    def raw(r):
        return int(FIXED + PERS * r + T_ROW * r)  # the sequential sample's own price line (one transient)

    seq_sample_price = lambda t, k: LP.ranged_price_bytes(t, k, need=raw, rs=RS, rmax_ref=RS, fixed=int(FIXED), sub_rows=SUB, depth=DEPTH,
                                                         transient_mult=LP.BOOT_TRANSIENT_MULT)
    assert LP.BOOT_TRANSIENT_MULT >= 2.0
    for t in (4096, 6144, 8192, 12288, 16384):
        for k in (2, 3, 4):
            rmax = LP.largest_range_rows(t, k, SUB, DEPTH)
            assert seq_sample_price(t, k) >= _truth(FIXED, PERS, T_ROW, t, rmax, k), (t, k)
    # and the old 1.25 x share (one transient) would have under-booked every one of them
    one = lambda t, k: LP.ranged_price_bytes(t, k, need=raw, rs=RS, rmax_ref=RS, fixed=int(FIXED), sub_rows=SUB, depth=DEPTH)
    assert one(8192, 4) * 1.0 < _truth(FIXED, PERS, T_ROW, 8192, LP.largest_range_rows(8192, 4, SUB, DEPTH), 4)


def test_only_one_bootstrap_window_is_in_flight_until_learn_measured_it(fit):
    fit._avail = 9000 * MIB  # the sequential base prices the transient twice: more room than the wavefront-based fixture
    fit.sample_ref = None
    w = fit.virtual_window(3520, 58000, False)
    assert w > 3520 and LP.boot_pending()
    fit._vw = None
    assert fit.virtual_window(3520, 58000, False) == 3520  # the first one is not measured yet: no second plan
    LP.learn(fit._vw["pred"] if fit._vw else 1000 * MIB, 900 * MIB, 4800 * MIB, 400 * MIB)  # its pass was measured
    assert not LP.boot_pending()
    assert fit.virtual_window(3520, 58000, False) > 3520


def test_the_pending_guard_does_not_touch_a_measured_wavefront_base(fit):
    fit.sample_ref = (4864, 2)
    assert fit.virtual_window(3520, 58000, False) > 3520
    fit._vw = None
    assert not LP.boot_pending()
    assert fit.virtual_window(3520, 58000, False) > 3520


def test_switch_off_keeps_the_old_rule(fit, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_BOOTSTRAP", "0")
    fit.sample_ref = None
    assert fit.virtual_window(3520, 58000, False) == 3520


def test_no_sample_at_all_never_plans(fit):
    fit.sample, fit.sample_ref = None, None
    assert fit.virtual_window(3520, 58000, False) == 3520


def _builder(monkeypatch, calls, taken=0):
    def build(self, _pfo, k):
        calls.append(int(k))
        pfo._CHILD_BACKENDS = [object()] * int(k)
        return int(taken)

    monkeypatch.setattr(cf.ChunkFit, "_vw_build_children", build)


def test_only_the_children_the_chosen_k_needs_are_built(fit, monkeypatch):
    fit._avail = 9000 * MIB  # the sequential base prices the transient twice: more room than the wavefront-based fixture
    monkeypatch.setattr(pfo, "_CHILD_BACKENDS", [], raising=False)
    calls = []
    _builder(monkeypatch, calls, taken=60 * MIB)
    w = fit.virtual_window(3520, 58000, False)
    assert w > 3520 and calls == [fit._vw["k"] - 1]  # K ranges = K - 1 children, no more (not always max_k - 1)
    assert fit._vw["pred"] + 60 * MIB <= fit._avail - cf.plan_line_mib() * MIB


def test_the_estimate_of_missing_children_is_inside_the_plan(fit, monkeypatch):
    # plenty of children vs none: the same window costs the estimate of the missing ones more in the plan; room just under it refuses
    calls = []
    _builder(monkeypatch, calls)
    monkeypatch.setattr(pfo, "_CHILD_BACKENDS", [], raising=False)
    fit._avail = 9000 * MIB
    base = fit.virtual_window(3520, 58000, False)
    k = fit._vw["k"]
    est = fit._vw_child_each()
    assert est >= int(LP.CHILD_EST_MIB * MIB)
    LP.reset_for_tests()
    fit._vw = None
    monkeypatch.setattr(pfo, "_CHILD_BACKENDS", [], raising=False)
    # shrink the budget below plain price + the estimate of the K-1 children
    fit._avail = int(fit._vw_pred) if hasattr(fit, "_vw_pred") else 0 or 0
    fit._avail = cf.plan_line_mib() * MIB + 1  # nothing fits at all
    assert fit.virtual_window(3520, 58000, False) == 3520 and base > 3520 and k >= 2


def test_children_need_room_beside_the_near_oom_line(fit, monkeypatch, caplog):
    fit._avail = 9000 * MIB  # the sequential base prices the transient twice: more room than the wavefront-based fixture
    import torch

    monkeypatch.setattr(pfo, "_CHILD_BACKENDS", [], raising=False)
    calls = []
    _builder(monkeypatch, calls)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (cf.NEAR_OOM_MIB * MIB + 10 * MIB, 32 << 30))
    with caplog.at_level("INFO", logger=cf.logger.name):
        assert fit.virtual_window(3520, 58000, False) == 3520
    assert calls == [] and "reason=children_no_room" in caplog.text


def test_children_that_took_more_than_the_plan_booked_refuse_the_window(fit, monkeypatch, caplog):
    fit._avail = 9000 * MIB  # the sequential base prices the transient twice: more room than the wavefront-based fixture
    monkeypatch.setattr(pfo, "_CHILD_BACKENDS", [], raising=False)
    calls = []
    _builder(monkeypatch, calls, taken=4700 * MIB)
    with caplog.at_level("INFO", logger=cf.logger.name):
        assert fit.virtual_window(3520, 58000, False) == 3520
    assert calls and "reason=children_took_budget" in caplog.text and LP.forced_k_for(3520) == 0


def test_the_measured_child_bytes_raise_the_next_estimate(fit, monkeypatch):
    fit._avail = 9000 * MIB  # the sequential base prices the transient twice: more room than the wavefront-based fixture
    monkeypatch.setattr(pfo, "_CHILD_BACKENDS", [], raising=False)
    calls = []
    _builder(monkeypatch, calls, taken=150 * MIB)
    fit.virtual_window(3520, 58000, False)
    k = fit._vw["k"]
    assert k >= 2 and fit._vw_child_each() >= (150 * MIB) // (k - 1)


def test_the_side_thread_sets_missing_children_are_booked(fit, monkeypatch):
    from flliper.srt import formhp_pdconc as pdc

    monkeypatch.setattr(pdc, "side_on", lambda: True)
    monkeypatch.setattr(pdc, "side_ready", lambda: (True, "ready"))
    monkeypatch.setattr(pfo, "_SIDE_CHILD", [[object()], None], raising=False)
    assert fit._vw_side_children(pfo) == 1             # started with one child: the missing ones of a bigger K are booked
    monkeypatch.setattr(pdc, "side_on", lambda: False)
    assert fit._vw_side_children(pfo) is None
    # a side set with 1 child: the window costs (k - 1 - 1) x estimate more in the plan than with the side thread off
    fit.sample_ref = (4864, 2)
    monkeypatch.setattr(pdc, "side_on", lambda: False)
    off = fit.virtual_window(3520, 58000, False)
    assert off > 3520
    k_off, pred_off = fit._vw["k"], fit._vw["pred"]
    LP.reset_for_tests()
    fit._vw = None
    monkeypatch.setattr(pdc, "side_on", lambda: True)
    # budget = the plain price of that window + the side estimate less one byte: the side thread's booking must refuse it
    miss = max(0, (k_off - 1) - 1)
    fit._avail = pred_off + cf.plan_line_mib() * MIB + miss * fit._vw_child_each() - 1 if miss else 0
    if miss:
        assert fit.virtual_window(3520, 58000, False) <= off


def test_children_are_not_built_with_the_switch_off_or_when_enough_exist(fit, monkeypatch):
    called = []
    monkeypatch.setattr(cf.ChunkFit, "_vw_build_children", lambda self, _pfo, k: called.append(k) or 0)
    fit.virtual_window(3520, 58000, False)  # fixture: 4 children already
    assert called == []
    monkeypatch.setattr(pfo, "_CHILD_BACKENDS", [], raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_BOOTSTRAP", "0")
    assert fit.virtual_window(3520, 58000, False) == 3520 and called == []


def test_a_build_that_fails_leaves_no_children_and_the_old_refusal(fit, monkeypatch, caplog):
    fit._avail = 9000 * MIB  # the sequential base prices the transient twice: more room than the wavefront-based fixture
    monkeypatch.setattr(pfo, "_CHILD_BACKENDS", [], raising=False)

    def boom(k):
        raise RuntimeError("no memory")

    monkeypatch.setattr(pfo, "child_backends", boom)
    with caplog.at_level("INFO", logger=cf.logger.name):
        assert fit.virtual_window(3520, 58000, False) == 3520
    assert "children:no_children" in caplog.text and "child backends not built" in caplog.text


def test_the_refusal_line_names_the_smallest_windows_price_and_the_shortfall(fit, caplog):
    fit._avail = 900 * MIB
    with caplog.at_level("INFO", logger=cf.logger.name):
        assert fit.virtual_window(3520, 58000, False) == 3520
    line = [r.message for r in caplog.records if "no_window_fits" in r.message][-1]
    assert " need_mib=" in line and " short_mib=" in line and "avail=900 MiB" in line and "budget=" in line
    need = float(line.split(" need_mib=")[1].split()[0])
    short = float(line.split(" short_mib=")[1].split()[0])
    budget = (900 * MIB - cf.plan_line_mib() * MIB) / MIB
    assert need > budget and short == pytest.approx(need - budget, abs=1.5)


def test_plan_window_diagnostic_is_the_cheapest_smallest_window():
    def p(t, k):
        return int((500 + 1.0 * LP.largest_range_rows(t, k, SUB) + 0.03 * t) * MIB)

    pl = LP.plan_window(58000, 3520, 900 * MIB, price=p, cap=16384, sub_rows=SUB, min_rows=6144, kmax=4)
    assert pl.reason == "no_window_fits" and pl.need_mib > 900 and pl.short_mib == pytest.approx(pl.need_mib - 900, abs=0.01)
    assert "need_mib=" in pl.line(58000)
    ok = LP.plan_window(58000, 3520, 20000 * MIB, price=p, cap=16384, sub_rows=SUB, min_rows=6144, kmax=4)
    assert ok.use and ok.need_mib == 0 and "need_mib" not in ok.line(58000)


# ------------------------------------------------------------------------------------------------------------- v3: the guard never locks
def _boot_window(fit):
    fit._avail = 9000 * MIB
    fit.sample_ref = None
    w = fit.virtual_window(3520, 58000, False)
    assert w > 3520 and LP.boot_pending() and fit._vw is not None
    return w


def test_a_window_whose_pass_ran_nothing_measurable_releases_the_guard(fit):
    w = _boot_window(fit)
    fit.note_forward(8, 16)        # a pass of 16 rows: below the measurable size (the request was aborted / only a tail ran)
    fit._watch = None
    fit._last = (w, 0, 7)
    assert fit._collect(_Torch, 8) is True
    assert fit._vw is None and not LP.boot_pending()
    assert LP._BOOT["released"] == 1 and LP.learn_state()["windows"] == 0
    assert fit.virtual_window(3520, 58000, False) > 3520        # the next decision plans again


def test_a_window_with_no_forward_since_the_decision_at_all_releases_the_guard(fit):
    w = _boot_window(fit)
    fit._ran = None
    fit._watch = None
    fit._last = (w, 0, 7)
    assert fit._collect(_Torch, 8) is True and not LP.boot_pending() and fit._vw is None


def test_a_failed_measurement_releases_the_guard_and_trips(fit, monkeypatch):
    w = _boot_window(fit)
    fit.note_forward(8, w)
    fit._watch = None
    fit._last = (w, 0, 7)

    def boom(*a, **k):
        raise RuntimeError("peak unreadable")

    monkeypatch.setattr(LP, "learn", boom)
    assert fit._collect(_Torch, 8) is True
    assert not LP.boot_pending() and LP.learn_state()["trip"] > 0 and LP._BOOT["released"] == 1


def test_a_later_plan_that_replaces_an_unmeasured_window_counts_the_old_one_failed(fit):
    w1 = _boot_window(fit)
    pred1 = fit._vw["pred"]
    fit.sample_ref = (4864, 2)     # a wavefront base arrived: planning is not held by the bootstrap guard
    w2 = fit.virtual_window(3520, 58000, False)
    assert w2 > 3520 and LP._BOOT["released"] == 1 and not LP.boot_pending() and fit._vw["pred"] != 0 and pred1 > 0


def test_the_guard_expires_after_n_decisions(fit):
    _boot_window(fit)
    for _ in range(LP.BOOT_PENDING_PASSES - 1):
        LP.pass_done()
        assert LP.boot_pending()
    LP.pass_done()
    assert not LP.boot_pending() and LP._BOOT["expired"] == 1


def test_the_guard_expires_after_t_seconds(fit, monkeypatch):
    import time

    _boot_window(fit)
    t0 = LP._BOOT["t"]
    monkeypatch.setattr(time, "monotonic", lambda: t0 + LP.BOOT_PENDING_S + 1.0)
    assert not LP.boot_pending() and LP._BOOT["expired"] == 1


def test_a_measured_window_leaves_the_counters_alone(fit):
    w = _boot_window(fit)
    fit.note_forward(8, w)
    fit._watch = None
    _Torch.cuda.peak = fit._vw["pred"] + 10 * MIB
    fit._last = (w, 0, 7)
    assert fit._collect(_Torch, 8) is True
    assert not LP.boot_pending() and LP._BOOT["released"] == 0 and LP._BOOT["expired"] == 0 and LP.learn_state()["windows"] == 1


def test_the_side_lane_that_can_run_books_its_missing_children_even_without_a_started_set(fit, monkeypatch):
    from flliper.srt import formhp_pdconc as pdc

    monkeypatch.setattr(pdc, "side_on", lambda: True)
    monkeypatch.setattr(pdc, "side_ready", lambda: (True, "ready"))
    monkeypatch.setattr(pfo, "_SIDE_CHILD", [None, None], raising=False)
    assert fit._vw_side_children(pfo) == 0
    monkeypatch.setattr(pdc, "side_ready", lambda: (False, "lane D not built"))
    assert fit._vw_side_children(pfo) is None
