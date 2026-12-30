# SPDX-License-Identifier: Apache-2.0
"""formhp-tickplan-1029: a captured decode round's tick without a ready plan hands the plan to the plan thread instead of computing
it inline before the replay. CPU only.

formb178d py-spy dump (Latte, decode): MainThread in decode_cuda_graph_runner.execute -> before_replay -> _round_start ->
tick_deferred -> _advance -> _plan -> cold_share_after. formb177all Latte (natives on): FORMHP-DSTEP v_tick max 19.8-48.7 ms per 64
rounds (natives off 7.6-12.0), PREWAIT plans 35.4 ms mean / 136 ms max -- whenever the length wait had not handed a plan to the
plan thread (or it came back stale) the tick planned inline in the pre-replay stretch, where the card waits for this thread.

Pinned:
  * repro: the replay tick does not compute the plan on the calling (scheduler) thread; a later boundary takes it;
  * no standstill: past PLAN_ASYNC_MAX_LAG boundaries without a taken plan (in flight too long, or always stale) the tick
    plans inline again -- counted (lag_inline) and named once;
  * an eager round's tick / a direct call / the idle push plan inline as before; FLLIPER_FORMHP_TICK_PLAN_ASYNC=0 = inline;
  * the job line's cold_after is computed with the plan (on the plan thread when async), not in the tick;
  * FORMHP-SWAP-SUMMARY prewait= names inline_plans / tick_async / lag_inline.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time

import pytest

import test_formhp_hostrunde_1027 as H
from flliper.srt.layers.moe import formhp_swap_cascade as sc

_EMPTY = ([], {}, 0, 0, float("nan"), float("nan"))


@pytest.fixture(autouse=True)
def _async(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_ASYNC", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_TICK_PLAN_ASYNC", raising=False)
    yield


def _wait_done(d, timeout=10.0):
    t0 = time.monotonic()
    while getattr(d, "_plan_fut", None) is not None and not d._plan_fut.done() and time.monotonic() - t0 < timeout:
        time.sleep(0.002)


def _close(d):
    pool = getattr(d, "_plan_pool", None)
    if pool is not None:
        pool.shutdown(wait=True)


def _recording(d, block=None):
    seen = []

    def compute(unbounded):
        seen.append(threading.current_thread().name)
        if block is not None and threading.current_thread() is not threading.main_thread():
            block.wait(5.0)
        return _EMPTY

    d._plan_compute = compute
    return seen


def test_repro_formb178d_the_replay_tick_does_not_plan_on_the_scheduler_thread():
    """RED on the line (d62775292): _plan -> _plan_compute ran on the scheduler thread before the replay."""
    d = H._bare_driver()
    seen = _recording(d)
    d._replay_tick = True
    d._plan()
    _wait_done(d)
    assert seen and all(t != threading.current_thread().name for t in seen), seen
    assert seen[0].startswith("formhp-swap-plan")
    assert d.prewait_stats.get("tick_async") == 1 and d.prewait_stats.get("inline", 0) == 0
    d.ticks += 1  # a later boundary takes the plan
    d._plan()
    assert d.prewait_stats["used"] == 1 and len(seen) == 1 and d._plan_fut is None
    _close(d)


def test_no_standstill_a_plan_too_long_in_flight_is_skipped_never_planned_inline(caplog):
    d = H._bare_driver()
    gate = threading.Event()
    seen = _recording(d, block=gate)
    d._replay_tick = True
    d._plan()  # handed over; the plan thread now hangs
    with caplog.at_level(logging.WARNING):
        for _ in range(sc.PLAN_ASYNC_MAX_LAG):  # the hand-over was miss 1; misses 2..LAG pend, the next plans inline
            d.ticks += 1
            d._plan()
    me = threading.current_thread().name
    # formhp-noinline-1107: the boundary after the lag plans NOTHING (it used to plan inline in the scheduler thread)
    assert seen.count(me) == 0
    assert d.prewait_stats.get("lag_inline") == 1 and d.prewait_stats.get("inline", 0) == 0 and d.prewait_stats.get("noinline_plan_thread_lag") == 1
    assert d.prewait_stats.get("pending") == sc.PLAN_ASYNC_MAX_LAG - 1
    assert caplog.text.count("FORMHP-SWAP no inline plan (cause plan_thread_lag)") == 1
    gate.set()
    _wait_done(d)
    d.ticks += 1
    # formhp-noinline-1107 (review M1): the late plan is NOT cancelled any more -- it is TAKEN when it finishes (same placement fingerprint and key)
    assert d._take_pre(unbounded=False) is not None and d.prewait_stats.get("used") == 1
    _close(d)


def test_no_standstill_an_always_stale_plan_is_skipped_never_planned_inline(monkeypatch):
    d = H._bare_driver()
    seen = _recording(d)
    d._replay_tick = True
    real_take = d._take_pre

    def take(unbounded):  # every plan the thread brings back is stale (the placement keeps moving)
        real_take(unbounded)
        return None

    monkeypatch.setattr(d, "_take_pre", take)
    for _ in range(sc.PLAN_ASYNC_MAX_LAG + 1):  # LAG hand-overs whose plans come back stale, then one inline plan
        d._plan()
        _wait_done(d)
        d.ticks += 1
    me = threading.current_thread().name
    assert seen.count(me) == 0 and d.prewait_stats.get("lag_inline") == 1 and d.prewait_stats.get("noinline_plan_thread_lag") == 1
    assert d.prewait_stats.get("tick_async") == sc.PLAN_ASYNC_MAX_LAG
    _close(d)


def test_an_eager_tick_hands_its_plan_to_the_plan_thread_too(monkeypatch):
    # formhp-noinline-1107: it used to plan inline (7-63 ms between two RUNs); every non-idle tick now hands over
    d = H._bare_driver()
    d.settings = dataclasses.replace(d.settings, background=True)    # the production form (the harness's background=False keeps its eager tick in place)
    seen = _recording(d)
    d._replay_tick = False
    d._plan()                                  # the first boundary hands the commit form / ring / room (aux) to the plan thread and waits for it
    t0 = time.monotonic()
    ax = d.__dict__.get("_aux") or {}
    while ax.get("fut") is not None and not ax["fut"].done() and time.monotonic() - t0 < 10:
        time.sleep(0.002)
    d._plan()
    _wait_done(d)
    assert seen and all(t != threading.current_thread().name for t in seen) and d.prewait_stats.get("tick_async") == 1
    _close(d)


@pytest.mark.parametrize("case", ["switch_off", "idle_push"])
def test_inline_as_before(monkeypatch, case):   # the test harness only (settings.background False): production never computes where it stands
    d = H._bare_driver()
    seen = _recording(d)
    if case == "switch_off":
        monkeypatch.setenv("FLLIPER_FORMHP_TICK_PLAN_ASYNC", "0")
        d._replay_tick = True
    else:
        # formhp-idleplan-1102: the idle push goes to the plan thread by default; inline as before only with the switch off
        monkeypatch.setenv("FLLIPER_FORMHP_IDLE_PLAN_ASYNC", "0")
        d._replay_tick = True
        d._idle = True
        d.settings = dataclasses.replace(d.settings, idle_push=True)
    d._plan()
    assert seen == [threading.current_thread().name] and getattr(d, "_plan_fut", None) is None
    assert d.prewait_stats.get("tick_async", 0) == 0 and d.prewait_stats.get("inline") == 1
    _close(d)


def test_cold_after_comes_with_the_plan():
    d = H._bare_driver(H._noisy_executor(7))
    res = d._plan_compute(unbounded=False)
    chosen = res[0]
    assert chosen and chosen.cold_after == pytest.approx(d.executor.cold_share_after(chosen))


def test_summary_names_the_tick_plan_counters():
    d = H._bare_driver()
    d.prewait_stats.update(inline=3, tick_async=5, lag_inline=1)
    f = d._prewait_fmt()
    assert "inline_plans=3 tick_async=5 lag_skip=1 idle_overrun_skip=0 noinline=0[]" in f and " aux async=0 " in f and "view_ms=" in f


def test_idle_push_goes_to_the_plan_thread_and_an_idle_boundary_takes_it(monkeypatch):
    """formhp-idleplan-1102 (R1 boot 193243: inline_plans=6765 vs tick_async=121; py-spy MainThread in plan_layers_cpp
    <- idle_tick): an empty running batch's idle push no longer plans on the scheduler thread."""
    monkeypatch.delenv("FLLIPER_FORMHP_IDLE_PLAN_ASYNC", raising=False)
    d = H._bare_driver()
    seen = _recording(d)
    d._replay_tick = False
    d._idle = True
    d.settings = dataclasses.replace(d.settings, idle_push=True)
    d._plan()
    _wait_done(d)
    assert seen and seen[0].startswith("formhp-swap-plan"), seen
    assert d.prewait_stats.get("idle_async") == 1 and d.prewait_stats.get("inline", 0) == 0
    d.ticks += 1  # the next idle boundary takes the unbounded plan
    d._plan()
    assert d.prewait_stats["used"] == 1 and len(seen) == 1 and d._plan_fut is None
    _close(d)


def test_an_unbounded_plan_is_not_taken_by_a_bounded_boundary(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_IDLE_PLAN_ASYNC", raising=False)
    d = H._bare_driver()
    _recording(d)
    d._replay_tick = False
    d._idle = True
    d.settings = dataclasses.replace(d.settings, idle_push=True)
    d._plan()
    _wait_done(d)
    d._idle = False  # a decode started: the boundary is bounded now
    d.ticks += 1
    assert d._take_pre(unbounded=False) is None and d.prewait_stats["stale"] >= 1
    _close(d)


def test_an_idle_plan_in_flight_is_waited_for_not_doubled(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_IDLE_PLAN_ASYNC", raising=False)
    d = H._bare_driver()
    block = threading.Event()
    seen = _recording(d, block=block)
    d._replay_tick = False
    d._idle = True
    d.settings = dataclasses.replace(d.settings, idle_push=True)
    d._plan()
    d.ticks += 1
    d._plan()   # still in flight: pending, no second submit, nothing inline
    assert d.prewait_stats.get("idle_async") == 1 and d.prewait_stats.get("pending", 0) >= 1
    assert threading.current_thread().name not in seen
    block.set()
    _wait_done(d)
    _close(d)


def test_idle_plan_view_carries_the_unbounded_form(monkeypatch):
    """Review 71 MUST 1: the idle push's view is built UNBOUNDED -- plan_programs reads unbounded_job from the view's prologue."""
    monkeypatch.delenv("FLLIPER_FORMHP_IDLE_PLAN_ASYNC", raising=False)
    d = H._bare_driver()
    _recording(d)
    seen = []
    real = getattr(d.executor, "plan_prologue", None)

    def prologue(**kw):
        seen.append(bool(kw.get("unbounded")))
        return dict(real(**kw)) if callable(real) else {}

    monkeypatch.setattr(d.executor, "plan_prologue", prologue, raising=False)
    d._replay_tick = False
    d._idle = True
    d.settings = dataclasses.replace(d.settings, idle_push=True)
    d._plan()
    _wait_done(d)
    assert seen and seen[-1] is True, seen
    assert d._plan_view_make(False) is not None and seen[-1] is False
    _close(d)


def test_an_idle_plan_is_not_overdue_by_boundary_count_only_by_time(monkeypatch):
    """Review 71 MUST 2: with a backlog the idle poll runs at its zero rung -- many boundaries in < 1 ms must not cancel a plan
    that takes milliseconds; the bound is a time (IDLE_PLAN_LAG_FACTOR x the measured plan-thread p90)."""
    monkeypatch.delenv("FLLIPER_FORMHP_IDLE_PLAN_ASYNC", raising=False)
    d = H._bare_driver()
    block = threading.Event()
    seen = _recording(d, block=block)
    d._replay_tick = False
    d._idle = True
    d.settings = dataclasses.replace(d.settings, idle_push=True)
    d._plan()
    for _ in range(3 * sc.PLAN_ASYNC_MAX_LAG):
        d.ticks += 1
        d._plan()
    assert d.prewait_stats.get("inline", 0) == 0 and threading.current_thread().name not in seen   # unmeasured: never overdue
    d._bg_plan_ms = [1.0]
    d._plan_fut_t0 = time.monotonic() - 1.0       # 1000 ms >> 4 x 1 ms
    d.ticks += 1
    d._plan()
    assert d.prewait_stats.get("idle_lag_inline") == 1 and d.prewait_stats.get("inline", 0) == 0 and d.prewait_stats.get("noinline_idle_push_overdue") == 1
    block.set()
    _wait_done(d)
    _close(d)


def test_a_finished_idle_plan_is_taken_after_many_idle_boundaries(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_IDLE_PLAN_ASYNC", raising=False)
    d = H._bare_driver()
    seen = _recording(d)
    d._replay_tick = False
    d._idle = True
    d.settings = dataclasses.replace(d.settings, idle_push=True)
    d._plan()
    _wait_done(d)
    d.ticks += 3 * sc.PLAN_ASYNC_MAX_LAG   # beyond the boundary window: an idle plan is bounded by time, not ticks
    d._plan()
    assert d.prewait_stats["used"] == 1 and len(seen) == 1
    _close(d)


def test_a_hung_first_idle_plan_is_bounded_by_the_liveness_bound(monkeypatch):
    """Review 71b (a): no plan-thread time measured yet and the first idle plan hangs -- the liveness bound ends it."""
    monkeypatch.delenv("FLLIPER_FORMHP_IDLE_PLAN_ASYNC", raising=False)
    d = H._bare_driver()
    block = threading.Event()
    _recording(d, block=block)
    d._replay_tick = False
    d._idle = True
    d.settings = dataclasses.replace(d.settings, idle_push=True)
    d._plan()
    d._plan_fut_t0 = time.monotonic() - (sc.IDLE_PLAN_UNMEASURED_S + 0.5)
    d.ticks += 1
    d._plan()
    assert d.prewait_stats.get("idle_lag_inline") == 1 and d.prewait_stats.get("inline", 0) == 0 and d.prewait_stats.get("noinline_idle_push_overdue") == 1
    block.set()
    _wait_done(d)
    _close(d)


def test_a_decode_boundary_keeps_its_boundary_bound_with_an_idle_plan_in_flight(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_IDLE_PLAN_ASYNC", raising=False)
    d = H._bare_driver()
    block = threading.Event()
    _recording(d, block=block)
    d._replay_tick = False
    d._idle = True
    d.settings = dataclasses.replace(d.settings, idle_push=True)
    d._plan()               # idle plan in flight (hangs)
    d._idle = False         # decode boundaries from here on
    for _ in range(sc.PLAN_ASYNC_MAX_LAG + 1):
        d.ticks += 1
        d._plan()
    assert d.prewait_stats.get("lag_inline") == 1   # the decode boundary's own bound, not the idle time bound
    block.set()
    _wait_done(d)
    _close(d)


def test_an_old_idle_plan_is_not_taken(monkeypatch):
    """Review 71b (c): the fingerprint / key / flip miss partial claim changes -- an idle plan older than its bound is dropped."""
    monkeypatch.delenv("FLLIPER_FORMHP_IDLE_PLAN_ASYNC", raising=False)
    d = H._bare_driver()
    _recording(d)
    d._replay_tick = False
    d._idle = True
    d.settings = dataclasses.replace(d.settings, idle_push=True)
    d._plan()
    _wait_done(d)
    d._idle_pre_t0 = time.monotonic() - 3600.0
    d.ticks += 1
    assert d._take_pre(unbounded=True) is None and d.prewait_stats["stale"] >= 1
    _close(d)
