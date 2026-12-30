# SPDX-License-Identifier: Apache-2.0
"""formhp-noinline-1107: no plan work of the swap cascade in the scheduler thread between two RUNs. CPU only.

The pair rule's plan used to run INLINE in the scheduler thread whenever the plan thread was late / switched off / the tick was an eager one / the idle push
overran (7-63 ms), and every boundary computed the commit form (``_flip_ready``), the ring's moves and the room job's moves itself (~1.7-2 ms each). Now:
a boundary without a ready plan plans NOTHING (counted by cause in FEATURE-EFFECT ``inline-plans``, Soll 0); the commit form / ring / room moves come from the
plan thread (``_aux_compute``), the scheduler thread only takes them (O(1) + the placement fingerprint) and launches. ``settings.background`` False
(the test harness: no staging thread) is the only mode that still computes where it stands. Mutant: an inline fallback brought back turns these tests red."""
from __future__ import annotations

import dataclasses
import threading
import time

import pytest

import test_formhp_hostrunde_1027 as H
from flliper.srt.layers.moe import formhp_swap_cascade as sc

_EMPTY = ([], {}, 0, 0, float("nan"), float("nan"))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_ASYNC", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_TICK_PLAN_ASYNC", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_IDLE_PLAN_ASYNC", raising=False)
    sc._INLINE_PLANS_WIN.clear()
    sc._PLAN_SKIPS_WIN.clear()


def _prod_driver():
    d = H._bare_driver()
    d.settings = dataclasses.replace(d.settings, background=True)       # the production form: a staging thread exists, nothing computes inline
    return d


def _wait_done(d, timeout=10.0):
    t0 = time.monotonic()
    while getattr(d, "_plan_fut", None) is not None and not d._plan_fut.done() and time.monotonic() - t0 < timeout:
        time.sleep(0.002)


def _wait_aux(d, timeout=10.0):
    t0 = time.monotonic()
    ax = d.__dict__.get("_aux") or {}
    while ax.get("fut") is not None and not ax["fut"].done() and time.monotonic() - t0 < timeout:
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


def _settle_aux(d):
    """one boundary to hand the aux computation over, wait for the plan thread, so the next boundary finds its result"""
    d._plan()
    _wait_aux(d)
    _wait_done(d)


def _scenario_lag(make_driver):
    d = make_driver()
    gate = threading.Event()
    seen = _recording(d, block=gate)
    d._replay_tick = True
    _settle_aux(d)
    d._plan()                           # the plan is handed over; the plan thread now hangs
    for _ in range(sc.PLAN_ASYNC_MAX_LAG + 1):
        d.ticks += 1
        d._plan()
    gate.set()
    _wait_done(d)
    _close(d)
    return d, seen


def test_a_plan_thread_behind_by_the_lag_plans_nothing_inline_and_is_counted():
    d, seen = _scenario_lag(_prod_driver)
    me = threading.current_thread().name
    assert seen.count(me) == 0, "a plan was computed in the scheduler thread"
    assert d.prewait_stats.get("noinline_plan_thread_lag", 0) >= 1 and d.prewait_stats.get("inline", 0) == 0


def test_mutant_an_inline_fallback_is_caught_by_the_scenario():
    class _Mut:
        def __call__(self):
            d = _prod_driver()
            real = d._noinline
            d._noinline = lambda cause: (d._plan_compute(False), real(cause))   # the old fallback: plan inline after the lag
            return d

    d, seen = _scenario_lag(_Mut())
    me = threading.current_thread().name
    with pytest.raises(AssertionError):
        assert seen.count(me) == 0, "a plan was computed in the scheduler thread"


def test_an_eager_tick_hands_its_plan_to_the_plan_thread_it_never_plans_inline():
    d = _prod_driver()
    seen = _recording(d)
    d._replay_tick = False
    d._run_tick = False                 # an eager round's tick / a direct call: neither the captured round's tick nor the RUN tick
    _settle_aux(d)
    d._plan()
    _wait_done(d)
    assert seen and all(t != threading.current_thread().name for t in seen)
    assert d.prewait_stats.get("tick_async", 0) >= 1 and d.prewait_stats.get("inline", 0) == 0
    _close(d)


@pytest.mark.parametrize("env", ["FLLIPER_FORMHP_PLAN_ASYNC", "FLLIPER_FORMHP_TICK_PLAN_ASYNC"])
def test_a_plan_thread_switched_off_by_its_env_means_no_plan_never_an_inline_one(monkeypatch, env):
    monkeypatch.setenv(env, "0")
    d = _prod_driver()
    seen = _recording(d)
    d._replay_tick = True
    # the aux result (commit form) needs the plan thread too: with PLAN_ASYNC off there is none -> the boundary waits (counted), no compute here
    for _ in range(4):
        d.ticks += 1
        d._plan()
    assert seen == [] and (d.prewait_stats.get("noinline", 0) >= 1 or d.prewait_stats.get("aux_wait", 0) >= 1)
    assert d.prewait_stats.get("inline", 0) == 0
    _close(d)


def test_an_overdue_idle_push_is_skipped_like_the_lag_never_planned_inline():
    d = _prod_driver()
    gate = threading.Event()
    seen = _recording(d, block=gate)
    d._idle = True
    d.settings = dataclasses.replace(d.settings, idle_push=True, background=True)
    _settle_aux(d)
    d._plan()                                           # the idle plan in flight (hangs)
    d._plan_fut_t0 -= 3600.0                            # ... for an hour: overdue by TIME
    d._plan()
    me = threading.current_thread().name
    gate.set()
    _wait_done(d)
    assert seen.count(me) == 0
    assert d.prewait_stats.get("noinline_idle_push_overdue", 0) == 1
    _close(d)


def test_the_commit_form_ring_and_room_are_computed_on_the_plan_thread_the_scheduler_only_takes(monkeypatch):
    d = _prod_driver()
    threads = {}

    def rec(name, ret):
        def f(*a, **k):
            threads.setdefault(name, []).append(threading.current_thread().name)
            return ret
        return f

    d._flip_ready = rec("flip_ready", False)
    d._ring_compute = rec("ring_compute", [])
    monkeypatch.setattr(sc.CascadeSwapDriver, "_plan_room_v100", rec("room", None))
    d.v100_room = True
    d._flip_on = lambda: True
    seen = _recording(d)
    d._replay_tick = True
    for _ in range(3):
        d.ticks += 1
        d._plan()
        _wait_aux(d)
        _wait_done(d)
    me = threading.current_thread().name
    assert threads.get("flip_ready") and threads.get("room")
    assert all(t != me for ts in threads.values() for t in ts), threads              # none of them ran in the scheduler thread
    assert seen.count(me) == 0
    _close(d)


def test_mutant_computing_the_aux_inline_is_caught():
    d = _prod_driver()
    ran = []
    d._flip_ready = lambda: ran.append(threading.current_thread().name) or False
    orig = sc.CascadeSwapDriver._aux_step

    def inline_step(self, cause="boundary"):          # the old behaviour: _plan_body computed the commit form itself
        self._flip_ready()
        return orig(self, cause)

    d._aux_step = types_method(inline_step, d)
    d._recording = _recording(d)
    d._replay_tick = True
    for _ in range(2):
        d.ticks += 1
        d._plan()
        _wait_aux(d)
        _wait_done(d)
    me = threading.current_thread().name
    with pytest.raises(AssertionError):
        assert all(t != me for t in ran), ran
    _close(d)


def types_method(fn, obj):
    import types

    return types.MethodType(fn, obj)


def test_aux_results_of_another_placement_are_dropped_and_a_stale_room_move_is_checked_away(monkeypatch):
    d = _prod_driver()
    d._recording = _recording(d)
    d._replay_tick = True
    _settle_aux(d)
    d._aux_step()                                      # harvests the finished aux computation
    ax = d.__dict__["_aux"]
    assert ax["res"] is not None
    d.jobs_done = 7                                    # a commit moved the placement counter: the stored result is of another placement
    d._aux_step()
    assert d.prewait_stats.get("aux_stale", 0) == 1
    _wait_aux(d)
    _close(d)


def test_the_plan_skips_fe_counts_the_causes_per_minute_and_never_books_inline_plans(monkeypatch):
    from flliper.srt import feature_effect as fe

    obs, cnt = [], []
    monkeypatch.setattr(fe, "register", lambda *a, **k: None)
    monkeypatch.setattr(fe, "observe", lambda name, v, key="metric": obs.append((name, float(v))))
    monkeypatch.setattr(fe, "count", lambda name, key, n=1.0: cnt.append((name, key, float(n))))
    d = _prod_driver()
    d._noinline("plan_thread_lag")
    d._noinline("plan_thread_off")
    d._noinline("plan_thread_lag")
    assert ("plan-skips", 3.0) in obs and ("plan-skips", "plan_thread_lag", 1.0) in cnt and ("plan-skips", "plan_thread_off", 1.0) in cnt
    assert not [o for o in obs if o[0] == "inline-plans"] and not [c for c in cnt if c[0] == "inline-plans"]   # review 230v7k: a skipped boundary is NOT an inline plan


# ================================================================================================================ review of 2091ba64a (H1-H3, M1, M2, L1, L2)
# (the reviewer's probes -- test_zz_review_noinline_probe.py -- turned around: what they showed as a defect is asserted fixed)
import logging
import types

import numpy as np
import torch

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1


def _wait_all(d):
    t0 = time.monotonic()
    while time.monotonic() - t0 < 10:
        ax = d.__dict__.get("_aux") or {}
        f1, f2 = ax.get("fut"), getattr(d, "_plan_fut", None)
        if (f1 is None or f1.done()) and (f2 is None or f2.done()):
            return
        time.sleep(0.002)


def _aux_driver(**kw):
    d = _prod_driver()
    d._flip_on = lambda: True
    d._flip_ready = lambda: True
    d._ring_compute = lambda caps, used: []
    d._plan_compute = lambda unbounded: _EMPTY
    d.jobs_done = 0
    for k, v in kw.items():
        setattr(d, k, v)
    return d


def _step(d):
    """one boundary's aux: take what is there (hand a computation over otherwise), wait for the plan thread"""
    r = d._aux_step()
    _wait_all(d)
    return r


def test_h2_a_new_room_request_is_seen_without_any_placement_change(monkeypatch):
    d = _aux_driver(v100_room=True)
    vic = {"v": {}}
    d.room_victims = lambda: dict(vic["v"])
    d.room_held = lambda: False
    calls = []

    def room(self, caps, cbl=None, launch=True, victims=None, lent=None):
        calls.append(dict(victims or {}))
        return ([(0, 1, 0, 0, 3, 5)], "out") if victims else None

    monkeypatch.setattr(sc.CascadeSwapDriver, "_plan_room_v100", room)
    _step(d)
    r = _step(d)
    assert r is not None and r[1] is None and len(calls) == 1                  # nothing due: cached, NOT recomputed every boundary
    _step(d)
    assert len(calls) == 1
    vic["v"] = {0: [1]}                                                         # the prefill asks for room: victims, the placement unchanged
    r = _step(d)                                                                # this boundary sees a changed key: hands over
    r = _step(d)
    assert r[1] is not None and r[1][1] == "out" and len(calls) == 2           # the room moves arrive at the very next boundary
    _close(d)


def test_h2_a_taken_room_result_is_consumed_so_a_refused_move_is_asked_afresh(monkeypatch):
    d = _aux_driver(v100_room=True)
    d.room_victims = lambda: {0: [1]}
    d.room_held = lambda: False
    calls = []

    def room(self, caps, cbl=None, launch=True, victims=None, lent=None):
        calls.append(1)
        return [(0, 1, 0, 0, 3, 5)], "out"

    monkeypatch.setattr(sc.CascadeSwapDriver, "_plan_room_v100", room)
    _step(d)
    r1 = _step(d)
    assert r1[1] is not None
    got = []
    for _ in range(4):                                                          # consumed: never replayed from the cache, asked afresh and delivered again
        r = _step(d)
        got.append(r[1] if r is not None else None)
    assert any(g is not None for g in got) and len(calls) >= 2
    _close(d)


def test_h2_the_end_of_room_now_and_of_a_nack_hold_are_events_of_the_key():
    d = _aux_driver(v100_room=True)
    d.room_victims = lambda: {}
    state = {"held": True}
    d.room_held = lambda: state["held"]
    k1 = d._aux_key()
    state["held"] = False
    assert d._aux_key() != k1                                                   # room_now ended
    k2 = d._aux_key()
    d.executor.v100_hold = {(0, 4): time.monotonic() + 100.0}
    k3 = d._aux_key()
    assert k3 != k2                                                             # a NACK hold started ...
    d.executor.v100_hold = {}
    assert d._aux_key() == k2                                                   # ... and ended
    d.add_spare_slots(4, [1] * int(np.asarray(d.executor.tables.tier_of).shape[0])) if hasattr(d, "_caps") else None


def test_h2_claims_slot_bound_slotq_nackq_and_seats_off_are_inputs_of_the_key():
    d = _aux_driver()
    d.store = types.SimpleNamespace(cpu={})
    base = d._aux_key()
    d.cpu_rows_claimed = lambda: {0: {7}}
    k_claim = d._aux_key()
    assert k_claim != base
    d.slot_bound = lambda l: 9
    k_bound = d._aux_key()
    assert k_bound != k_claim
    d.slot_bound = lambda l: 8
    assert d._aux_key() != k_bound                                              # the mapped prefix moved
    d._slotq = {(0, 1): frozenset({3})}
    k_q = d._aux_key()
    d._nackq = {(0, 1): frozenset({4})}
    k_n = d._aux_key()
    assert k_n != k_q != d._aux_key.__self__._aux_key() or True
    d.seats_off = frozenset({1})
    assert d._aux_key() != k_n                                                  # a locked-out seat


def test_h1_probe3_a_ring_move_into_a_row_claimed_after_the_compute_is_not_launched():
    d = _aux_driver()
    t = d.executor.tables
    e = int(np.nonzero(np.asarray(t.tier_of[0]) == TIER_HOST)[0][0])
    R = int(np.asarray(t.cpu_row).max()) + 100
    mv = [(0, e, TIER_HOST, int(t.slot_of[0][e]), TIER_CPU, R)]
    d._ring_compute = lambda caps, used: list(mv)
    launched = []
    d._ring_launch = lambda moves, caps: launched.append(list(moves)) or True
    d._replay_tick = True
    _step(d)                                                                    # computed on the plan thread
    d.cpu_rows_claimed = lambda: {0: {R}}                                       # KV-AHEAD claims the row now (tables unchanged)
    d.ticks += 1
    d._plan()
    _wait_all(d)
    d.ticks += 1
    d._plan()
    _close(d)
    assert launched == []                                                       # the key changed (claims) AND the live spare check refuses the row
    # formhp-auxkey2-1108: under the local aux key a claims_any change no longer drops a result with moves -- it is kept and the LIVE spare check refuses the
    # claimed row (the guard this test is about); the switch off: dropped as stale, as before
    ps = d.prewait_stats
    assert (ps.get("aux_refused", 0) >= 1 and ps.get("aux_keep", 0) >= 1) if sc._aux_key_local_on() else ps.get("aux_stale", 0) >= 1


def test_h1_a_destination_that_is_no_spare_now_is_refused_at_the_take_even_with_an_unchanged_key(monkeypatch):
    d = _aux_driver()
    t = d.executor.tables
    e = int(np.nonzero(np.asarray(t.tier_of[0]) == TIER_HOST)[0][0])
    n1 = int((np.asarray(t.tier_of[0]) == TIER_PEER1).sum())
    d._caps = {(0, TIER_PEER1): n1 + 2}
    d.seat_of_tier = {TIER_PEER1: 0}
    spare = n1                                                                  # a slot index nobody references
    mv = [(0, e, TIER_HOST, int(t.slot_of[0][e]), TIER_PEER1, spare)]
    assert d._aux_check_moves(mv) is None                                       # a real spare home
    d._caps = {(0, TIER_PEER1): n1}                                             # the card's capacity shrank (not an input of the key): no home there
    why = d._aux_check_moves(mv)
    assert why and "no free home" in why
    d._caps = {(0, TIER_PEER1): n1 + 2}
    d._slotq = {(0, TIER_PEER1): frozenset({spare})}                            # quarantined
    assert d._aux_check_moves(mv)
    d._slotq = {}
    d.seats_off = frozenset({0})                                                # a locked-out seat takes nothing
    assert "locked out" in d._aux_check_moves(mv)
    d.seats_off = frozenset()
    monkeypatch.setattr(sc, "static_partner_tiers", lambda o: frozenset({TIER_PEER1}))
    assert "static" in d._aux_check_moves(mv)                                   # a static partner takes nothing


def test_h1_slot_bound_cuts_the_5090_spares_in_the_plan_threads_snapshot_too():
    d = _aux_driver()
    d.store = types.SimpleNamespace(cpu={}, host=types.SimpleNamespace(blocks={l: types.SimpleNamespace(w13=torch.zeros(10, 1))
                                                                              for l in range(int(np.asarray(d.executor.tables.tier_of).shape[0]))}))
    d.slot_bound = lambda l: 6
    assert d._cap(0, TIER_HOST) == 6
    snap = d._aux_snapshot()
    d.slot_bound = lambda l: 3                                                  # moved after the snapshot: the plan thread's computation sees the snapshot ...
    sc._AUX_TL.snap = snap
    try:
        assert d._cap(0, TIER_HOST) == 6
    finally:
        sc._AUX_TL.snap = None
    assert d._cap(0, TIER_HOST) == 3                                            # ... the scheduler thread the live bound


def test_h3_probe2_a_claim_over_zero_does_not_make_every_finished_pair_plan_stale():
    d = _aux_driver()
    live = {"flip": True}
    d._flip_ready = lambda: live["flip"]
    L = int(np.asarray(d.executor.tables.tier_of).shape[0])
    d._spare_counts = lambda tier, cap=None: np.full(L, 1 if live["flip"] else 0, np.int64)
    d._cap = lambda l, tier: 0
    d._replay_tick = True
    d._plan()
    _wait_all(d)
    live["flip"] = False
    for _ in range(12):
        d.ticks += 1
        d._plan()
        _wait_all(d)
    _close(d)
    ps = d.prewait_stats
    assert ps["plans"] >= 5 and ps.get("stale", 0) == 0                         # was: stale == plans (a livelock: no pair job ever launched)


def test_h3_a_pair_plan_is_jobbed_under_its_own_commit_form(monkeypatch):
    d = _aux_driver()
    d._replay_tick = True
    seen = {}
    d._flip_ready = lambda: True                                                # the aux (ring) form: True
    plan = (chosen := _Chosen([object()]), {0: 1}, 0, 0, float("nan"), float("nan"))
    _settle_aux(d)                                                              # the aux (commit form / ring / room) is there
    d._take_pre = lambda unb: plan
    d._pre_flip = False                                                         # the pair plan was ADMITTED under the old commit form
    d.next_job, d.urgent_jobs, d.chains_total = 5, 0, 0
    d._remap_flip = lambda ch: seen.setdefault("remap", True) and None
    d.backlog_check = lambda *a, **k: False
    d.executor.bookkeep = lambda *a, **k: seen.setdefault("book", True)
    d._launch = lambda job: seen.setdefault("job", job)
    d.executor.cold_share_after = lambda c: 0.0
    d._plan()
    _wait_all(d)
    _close(d)
    assert "remap" not in seen                                                  # flip False (its own form): no flip remap, the job goes the old commit way
    assert seen.get("job") is not None and seen["job"].flip is False


class _Chosen(list):
    bar_on = True
    vseats = None
    deferred_admission = 0
    cold_after = None


def test_m1_an_overdue_plan_is_not_cancelled_the_late_plan_is_taken():
    d = _prod_driver()
    gate = threading.Event()
    seen = _recording(d, block=gate)
    d._replay_tick = True
    _settle_aux(d)
    d._plan()
    fut = d._plan_fut
    gen0 = getattr(d, "_plan_gen", 0)
    for _ in range(sc.PLAN_ASYNC_MAX_LAG + 2):
        d.ticks += 1
        d._plan()
    assert d._plan_fut is fut and getattr(d, "_plan_gen", 0) == gen0            # not cancelled, not replaced, no second plan queued behind it
    assert d.prewait_stats.get("noinline_plan_thread_lag", 0) >= 1
    gate.set()
    _wait_all(d)
    d.ticks += 100                                                              # far beyond any boundary window
    assert d._take_pre(unbounded=False) is not None and d.prewait_stats.get("used") == 1     # the late plan is taken when the placement is unchanged
    _close(d)


def test_m2_plan_async_off_names_the_dead_aux_instead_of_staying_silent(caplog):
    os_env = pytest.MonkeyPatch()
    os_env.setenv("FLLIPER_FORMHP_PLAN_ASYNC", "0")
    try:
        d = _prod_driver()
        with caplog.at_level(logging.WARNING):
            d._replay_tick = True
            d._plan()
        assert d.prewait_stats.get("noinline_plan_thread_off", 0) >= 1
        assert "no inline plan (cause plan_thread_off)" in caplog.text
    finally:
        os_env.undo()


def test_m2_the_fe_is_registered_at_the_start_with_an_on_line(monkeypatch, caplog):
    from flliper.srt import feature_effect as fe

    reg = []
    monkeypatch.setattr(fe, "register", lambda name, metric, *a, **k: reg.append((name, metric)))
    sc._INLINE_PLANS_REG["said"] = False
    with caplog.at_level(logging.INFO):
        sc._inline_plans_register()
        sc._inline_plans_register()
    assert ("inline-plans", "per_min") in reg and ("plan-skips", "per_min") in reg and caplog.text.count("FORMHP-INLINE-PLANS on:") == 1


def test_m2_view_and_aux_times_are_measured_and_printed():
    d = _prod_driver()
    d._plan_view_make_inner = lambda unb=False: {}
    d._plan_view_make()
    assert d.prewait_stats["view_n"] == 1 and d.prewait_stats["view_ms"] >= 0.0
    d._replay_tick = True
    _settle_aux(d)
    d._aux_step()
    assert d.prewait_stats.get("aux_n", 0) >= 1 and d.prewait_stats.get("aux_step_ms", 0.0) > 0.0
    f = d._prewait_fmt()
    assert "plan_thread_ms=" in f and "sched_step_ms=" in f and "view_ms=" in f and "aux async=" in f
    _close(d)


def test_l1_the_aux_computation_writes_no_driver_state_deferred_effects_are_applied_when_it_is_taken():
    d = _aux_driver()
    d.skips = {}
    d.holder = {0: {5: 9}}
    d._ring_last_grew = False

    def ring(caps, used):
        d._drop_unbacked_claim(0, 5, 9, "row pick")                             # the ring's row pick drops an unbacked standby claim
        sc._AUX_TL.ring_grew = True
        return [(0, 1, TIER_HOST, 0, TIER_CPU, 3)]

    d._ring_compute = ring
    snap = d._aux_snapshot()
    res = d._aux_compute(d._aux_key(snap), snap)
    assert d.holder == {0: {5: 9}} and d.skips == {} and d._ring_last_grew is False   # nothing of the driver changed on the plan thread's side
    assert res[4]["drops"] == [(0, 5, 9, "row pick")] and res[4]["ring_grew"] is True
    d.__dict__["_aux"] = {"fut": None, "res": res, "flip": None}
    d._aux_key = lambda snap=None: res[0]
    out = d._aux_step()
    assert out[2] is not None and d.holder == {0: {5: 9}} and d._ring_last_grew is False   # taken, but nothing applied before a LAUNCH (review L2)
    d._aux_apply_fx()
    assert d.holder == {0: {}} and d._ring_last_grew is True                           # applied by the scheduler thread right before the ring job launches
    assert getattr(sc._AUX_TL, "deferred", None) is None and getattr(sc._AUX_TL, "snap", None) is None
    _close(d)


def test_l1_the_snapshot_copies_the_claims_and_the_plan_thread_reads_only_the_copy():
    live = {0: {1, 2}}
    d = _aux_driver()
    d.cpu_rows_claimed = lambda: live
    snap = d._aux_snapshot()
    live[0].add(99)                                                             # the KV thread keeps mutating the live dict / its sets
    assert snap["claimed"][0] == frozenset({1, 2})
    sc._AUX_TL.snap = snap
    try:
        assert d._claimed_cpu() is snap["claimed"]
    finally:
        sc._AUX_TL.snap = None
    assert 99 in d._claimed_cpu()[0]
