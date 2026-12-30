# SPDX-License-Identifier: Apache-2.0
"""formhp-noinline-1107 follow-ups of the re-review of 840240d3e (N1, N2, R1, R2, L1', L2, L4) and the merge with ringgpu (admit_down per lane, park notes booked
at the launch, room share / link rates in the key, NACK holds at the take, a ring build refusal named never disabling). CPU only."""
from __future__ import annotations

import logging
import threading
import time
import types

import numpy as np
import pytest

import test_formhp_noinline_1107 as N
from flliper.srt import feature_effect as fe
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.formhp_control import FormhpControlError

_EMPTY = N._EMPTY


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_ASYNC", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_TICK_PLAN_ASYNC", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_IDLE_PLAN_ASYNC", raising=False)
    sc._INLINE_PLANS_WIN.clear()
    sc._PLAN_SKIPS_WIN.clear()


# ------------------------------------------------------------------------------------------------------------------------------------- N1
def _idle_overrun(mutant=False, boundaries=50):
    d = N._prod_driver()
    if mutant:   # the count-at-every-boundary form: the once-per-plan marker is never remembered
        class M(sc.CascadeSwapDriver):
            def __setattr__(self, k, v):
                if k != "_ni_counted_fut":
                    super().__setattr__(k, v)
        d.__class__ = M
    gate = threading.Event()
    N._recording(d, block=gate)
    d._idle = True
    import dataclasses

    d.settings = dataclasses.replace(d.settings, idle_push=True, background=True)
    N._settle_aux(d)
    d._plan()                                           # the idle plan in flight (hangs)
    d._plan_fut_t0 -= 3600.0                            # ... overdue by TIME
    for _ in range(boundaries):
        d.ticks += 1
        d._plan()
    gate.set()
    N._wait_all(d)
    N._close(d)
    return d


def test_n1_an_idle_overrun_is_counted_once_per_running_plan_not_at_every_idle_boundary():
    d = _idle_overrun()
    assert d.prewait_stats.get("noinline_idle_push_overdue") == 1 and d.prewait_stats.get("idle_lag_inline") == 1
    assert len(sc._PLAN_SKIPS_WIN.get("w", ())) == 1 and not sc._INLINE_PLANS_WIN.get("w")   # the FE window holds ONE skip, and no inline plan


def test_n1_mutant_counting_at_every_boundary_is_caught():
    d = _idle_overrun(mutant=True)
    assert d.prewait_stats.get("noinline_idle_push_overdue", 0) >= 40           # the mutant floods ...
    with pytest.raises(AssertionError):                                          # ... and the real assertion of the test above is red for it
        assert d.prewait_stats.get("noinline_idle_push_overdue") == 1


def test_n1_a_decode_lag_is_counted_once_per_running_plan_too():
    d = N._prod_driver()
    gate = threading.Event()
    N._recording(d, block=gate)
    d._replay_tick = True
    N._settle_aux(d)
    d._plan()
    for _ in range(sc.PLAN_ASYNC_MAX_LAG * 4 + 5):
        d.ticks += 1
        d._plan()
    gate.set()
    N._wait_all(d)
    N._close(d)
    assert d.prewait_stats.get("noinline_plan_thread_lag") == 1


# ------------------------------------------------------------------------------------------------------------------------------------- N2
def _after_commit(mutant=False):
    d = N._prod_driver()
    N._recording(d)
    d._replay_tick = True
    N._settle_aux(d)                                   # boundary 1: the aux is handed over (the pair hand-over waits for it)
    d.ticks += 1
    d._plan()                                          # boundary 2: the aux is fresh -> the pair plan is handed over
    N._wait_all(d)
    if mutant:
        d._pair_wait_aux = lambda: False
    base = dict(d.prewait_stats)
    d._pre, d._plan_fut = None, None                    # the commit moved the placement: the stored pair plan was taken / is gone (a new one is due) ...
    d._take_pre = lambda unb: None
    d.jobs_done = int(getattr(d, "jobs_done", 0)) + 1   # ... and the aux key moves
    d.ticks += 1
    d._plan()
    ps = d.prewait_stats
    got = (ps.get("aux_async", 0) - base.get("aux_async", 0), ps.get("tick_async", 0) - base.get("tick_async", 0), ps.get("pair_wait_aux", 0))
    N._wait_all(d)
    N._close(d)
    return got


def test_n2_after_a_commit_the_aux_goes_first_and_the_pair_plan_is_not_handed_over_beside_it():
    aux_n, pair_n, waited = _after_commit()
    assert aux_n == 1 and pair_n == 0 and waited == 1


def test_n2_mutant_handing_both_over_in_the_same_boundary_is_caught():
    aux_n, pair_n, waited = _after_commit(mutant=True)
    assert aux_n == 1 and pair_n == 1 and waited == 0          # the mutant queues both behind the one worker
    with pytest.raises(AssertionError):
        assert pair_n == 0


def test_n2_the_wait_is_bounded_an_aux_whose_key_moves_every_boundary_cannot_starve_the_pair_plans():
    d = N._prod_driver()
    d._replay_tick = True
    d._aux = {"fut": object(), "res": None, "flip": True, "fresh": False}
    outs = [d._pair_wait_aux() for _ in range(12)]
    assert outs.count(True) == 10 and outs[4] is False and outs[9] is False   # 4 waits, 1 go, 4 waits, 1 go, 2 waits


# ------------------------------------------------------------------------------------------------------------------------------------- R2
def test_r2_a_hung_plan_thread_future_is_named_once_with_an_error_and_an_outside_stack_hint(caplog):
    d = N._prod_driver()
    gate = threading.Event()
    N._recording(d, block=gate)
    d._replay_tick = True
    N._settle_aux(d)
    d._plan()
    d._plan_fut_t0 -= 100.0                            # 100 s without a result (no p90 measured: the limit is 10 s)
    with caplog.at_level(logging.ERROR):
        for _ in range(5):
            d.ticks += 1
            d._plan()
    gate.set()
    N._wait_all(d)
    N._close(d)
    assert caplog.text.count("FORMHP-SWAP plan thread HANG") == 1 and "py-spy dump --pid" in caplog.text and "not an in-process" in caplog.text
    assert d.prewait_stats.get("plan_thread_hang") == 1


def test_r2_the_limit_is_ten_times_the_plan_threads_p90_with_a_floor():
    from collections import deque

    d = N._prod_driver()
    d._bg_plan_ms = deque([100.0] * 10)                # p90 = 0.1 s -> floor 2 s
    fut = object()
    d._plan_liveness(fut, time.monotonic() - 1.5, "x")
    assert d.prewait_stats.get("plan_thread_hang", 0) == 0
    d._plan_liveness(fut, time.monotonic() - 2.5, "x")
    assert d.prewait_stats.get("plan_thread_hang") == 1
    d._plan_liveness(fut, time.monotonic() - 99.0, "x")        # the same future: not again
    assert d.prewait_stats.get("plan_thread_hang") == 1


def _fake_prog(l, e_up, e_dn, tier_dst_up, tier_dst_dn):
    return types.SimpleNamespace(layer=l, swap=types.SimpleNamespace(promote=e_up, demote=e_dn), new_promote=(tier_dst_up, 0, -1), new_demote=(tier_dst_dn, 0, -1))


def test_r2_a_late_pair_plan_into_an_external_tier_re_reads_the_spare_homes_at_the_take():
    d = N._prod_driver()
    t = d.executor.tables
    row0 = np.asarray(t.tier_of[0])
    e_host = int(np.nonzero(row0 == TIER_HOST)[0][0])
    e_peer = int(np.nonzero(row0 == TIER_PEER1)[0][0])
    d.external_seats = frozenset({0})
    d.seat_of_tier = {TIER_PEER1: 0}
    L = int(np.asarray(t.tier_of).shape[0])
    prog = _fake_prog(0, e_host, e_peer, TIER_PEER1, TIER_HOST)        # the host expert enters the V100 tier, the V100's leaves
    d._spare_counts = lambda tier, cap=None: np.zeros(L, np.int64)
    why = d._pair_take_check([prog])
    assert why and "free home(s) now" in why
    d._spare_counts = lambda tier, cap=None: np.full(L, 1, np.int64)
    assert d._pair_take_check([prog]) is None
    d.external_seats = frozenset()                                       # no external seat: the 3080's swap in place, nothing to check
    d._spare_counts = lambda tier, cap=None: np.zeros(L, np.int64)
    assert d._pair_take_check([prog]) is None


def test_r2_the_plan_body_drops_a_late_plan_without_a_spare_home_and_hands_over_afresh():
    d = N._prod_driver()
    N._recording(d)
    d._replay_tick = True
    N._settle_aux(d)
    d.ticks += 1
    d._plan()
    N._wait_all(d)
    t = d.executor.tables
    row0 = np.asarray(t.tier_of[0])
    e_host = int(np.nonzero(row0 == TIER_HOST)[0][0])
    e_peer = int(np.nonzero(row0 == TIER_PEER1)[0][0])
    d.external_seats, d.seat_of_tier = frozenset({0}), {TIER_PEER1: 0}
    L = int(np.asarray(t.tier_of).shape[0])
    d._spare_counts = lambda tier, cap=None: np.zeros(L, np.int64)
    chosen = N._Chosen([_fake_prog(0, e_host, e_peer, TIER_PEER1, TIER_HOST)])
    d._take_pre = lambda unb: (chosen, {0: 1}, 0, 0, float("nan"), float("nan"))
    d._pre_flip = False
    launched = []
    d._launch = lambda job: launched.append(job)
    d.ticks += 1
    d._plan()
    N._wait_all(d)
    N._close(d)
    assert launched == [] and d.prewait_stats.get("take_refused") == 1


# ------------------------------------------------------------------------------------------------------------------------------------- L1'
def test_l1p_fill_exclusions_does_not_write_off_the_scheduler_thread_and_pops_only_an_unchanged_value():
    from flliper.srt import formhp_kv_elastic as kv

    kv._reset_fill_gate_for_tests()
    try:
        now = time.monotonic()
        kv._FILL_GATE["soft"] = {(0, 3): now - 1.0, (0, 4): now + 100.0}
        out = []
        th = threading.Thread(target=lambda: out.append(kv.fill_exclusions(0)))
        th.start()
        th.join()
        assert out[0][1] == frozenset({4}) and (0, 3) in kv._FILL_GATE["soft"]       # the plan thread ignores the expired lock, it does not delete it
        assert kv.fill_exclusions(0)[1] == frozenset({4}) and (0, 3) not in kv._FILL_GATE["soft"]   # the scheduler thread removes it
        kv._FILL_GATE["soft"] = {(0, 5): now - 1.0}

        class Racy(dict):                                # the lock is RENEWED between the read and the pop: it must stay
            def __iter__(self_):
                return iter(list(dict.keys(self_)))

            def items(self_):
                snap = list(dict.items(self_))
                dict.__setitem__(self_, (0, 5), time.monotonic() + 100.0)
                return snap

        kv._FILL_GATE["soft"] = Racy({(0, 5): now - 1.0})
        kv.fill_exclusions(0)
        assert (0, 5) in kv._FILL_GATE["soft"] and kv._FILL_GATE["soft"][(0, 5)] > time.monotonic()
    finally:
        kv._reset_fill_gate_for_tests()


# ------------------------------------------------------------------------------------------------------------------------------------- R1
def test_r1_the_key_holds_the_fill_gate_cpu_row_count_lanes_links_room_share_and_content_of_the_quarantines():
    from flliper.srt import formhp_kv_elastic as kv

    d = N._aux_driver()
    d.store = types.SimpleNamespace(cpu={0: [object()] * 3}, open_rows=lambda l: set())
    d.holder = {0: {1: 5}}
    d.mailbox = types.SimpleNamespace(slots=8, bar=None, vlanes={2: types.SimpleNamespace(disabled="", slots=4)})
    base = d._aux_key()
    kv._reset_fill_gate_for_tests()
    try:
        kv._FILL_GATE["slots"] = {0: {3}}
        k = d._aux_key()
        assert k != base                                                                    # a fill-gate lock
        d.store.cpu = {0: [object()] * 4}
        k2 = d._aux_key()
        assert k2 != k                                                                      # the CPU tier's row count
        d.mailbox.vlanes[2].disabled = "fell back"
        k5 = d._aux_key()
        assert k5 != k2                                                                     # a lane that fell back
        d.executor.peer_link_gbs = {2: 3.3}
        k6 = d._aux_key()
        assert k6 != k5                                                                     # link rates
        d._slotq = {(0, 1): frozenset({3})}
        k7 = d._aux_key()
        d._slotq = {(0, 1): frozenset({3})}                                                 # REPLACED by an equal mapping: same content, same key (no id() ABA)
        assert d._aux_key() == k7
        d._slotq = {(0, 1): frozenset({3, 4})}
        assert d._aux_key() != k7
    finally:
        kv._reset_fill_gate_for_tests()


def test_230v7k_volatile_inputs_are_out_of_the_key_each_with_its_live_check_at_the_take():
    """Review 230v7k: the key moved at ~97 % of the boundaries. The inputs that move at the cadence of a copy job's writes -- the open write windows, the standby holder
    counts, the CONTENT of the CPU-row claims -- are out of the key; the take re-verifies them live (``_aux_check_moves`` -> ``_spares``)."""
    d = N._aux_driver()
    d.store = types.SimpleNamespace(cpu={0: [object()] * 3}, open_rows=lambda l: set())
    d.holder = {0: {1: 5}}
    d.cpu_rows_claimed = lambda: {0: {7}}
    base = d._aux_key()
    d.store.open_rows = lambda l: {7, 8} if l == 0 else set()               # a staging thread has a write window open right now
    assert d._aux_key() == base
    d.holder = {0: {1: 5, 2: 6, 3: 7}}                                       # a copy was adopted
    assert d._aux_key() == base
    d.cpu_rows_claimed = lambda: {0: {7, 9, 11}}                             # the copy job claimed more rows
    assert d._aux_key() == base
    d.cpu_rows_claimed = lambda: {}                                          # ... the episode ended: the 'any claim' bit moves
    assert d._aux_key() != base


def test_230v7k_which_field_moves_without_a_placement_change_is_measured_per_event():
    """The offline proof asked for: each event of a running boot, applied to a steady placement, and WHICH key field it moves (``_AUX_KEY_NAMES``)."""
    from flliper.srt import formhp_kv_elastic as kv

    def moved(mut):
        d = N._aux_driver()
        d.store = types.SimpleNamespace(cpu={0: [object()] * 3}, open_rows=lambda l: set())
        d.holder = {0: {1: 5}}
        d.cpu_rows_claimed = lambda: {0: {7}}
        d.slot_bound = lambda l: 8
        a = d._aux_key()
        mut(d)
        b = d._aux_key()
        return [sc._AUX_KEY_NAMES[i] for i, (x, y) in enumerate(zip(a, b)) if x != y]

    kv._reset_fill_gate_for_tests()
    assert moved(lambda d: setattr(d.store, "open_rows", lambda l: {1} if l == 0 else set())) == []                   # a write window opens / closes
    assert moved(lambda d: setattr(d, "holder", {0: {1: 5, 2: 6}})) == []                                             # a standby copy is adopted
    assert moved(lambda d: setattr(d, "cpu_rows_claimed", lambda: {0: {7, 8}})) == []                                # a copy job claims one more row
    assert moved(lambda d: setattr(d, "jobs_done", 1)) == ["jobs_done"]                                                # a commit
    assert moved(lambda d: setattr(d, "_spare_gen", 3)) == ["spare_gen"]                                               # a free home appeared
    assert moved(lambda d: setattr(d, "slot_bound", lambda l: 7)) == ["bounds"]                                        # the KV arena moved its mapped prefix
    assert moved(lambda d: setattr(d, "cpu_rows_claimed", lambda: {})) == ["claims_any"]                               # the claim episode ended


def test_230v7k_the_placement_key_is_cached_by_the_tables_generation_and_a_missed_writer_is_caught_by_the_audit(monkeypatch):
    d = N._aux_driver()
    t = d.executor.tables
    if not hasattr(t, "touch"):
        pytest.skip("double without a generation")
    monkeypatch.setattr(sc, "_FP_AUDIT_EVERY", 4)
    k0 = d._tables_key()
    t.tier_of[0, 0] = (int(t.tier_of[0, 0]) + 1) % 3                                       # a writer that did NOT touch
    seen = [d._tables_key() for _ in range(4)]
    assert seen[0] == k0 and seen[-1] != k0                                                # the audit (every 4th call) found it
    assert d.prewait_stats.get("fp_gen_miss") == 1
    g = t.gen
    t.tier_of[0, 2] = (int(t.tier_of[0, 2]) + 1) % 3
    t.touch()                                                                              # a writer that touches: ... the audit period does not matter, the next call sees it
    assert d._tables_key() != seen[-1] and t.gen == g + 1


def test_230v7k_the_snapshot_is_built_only_when_a_computation_is_handed_over_and_the_microseconds_are_in_the_summary():
    d = N._prod_driver()
    built = []
    orig = d._aux_snapshot
    d._aux_snapshot = lambda: built.append(1) or orig()
    N._recording(d)
    for _ in range(30):                                                                    # 30 boundaries on a steady state
        d.ticks += 1
        d._aux_step()
        N._wait_aux(d)
    n_key = len(d._us_samples["key"])
    assert n_key == 30 and 1 <= len(built) <= 3, (n_key, len(built))                       # the key every boundary, the snapshot at the hand-over (not 30 times)
    txt = d._prewait_fmt()
    assert "sched_key_us=" in txt and "sched_snap_us=" in txt and "(n=30)" in txt
    N._close(d)


def test_230v7k_the_key_costs_little_on_the_bpfix_world_sizes():
    import test_formhp_v100_bpfix_1106 as bp

    ex = bp._world("full_v100_hot")
    d = bp._driver("full_v100_hot", ex)
    d._local_ok = lambda: True
    d.mailbox.vlanes = {}
    d.store = types.SimpleNamespace(cpu={l: list(range(120)) for l in range(48)}, open_rows=lambda l: frozenset())
    d.holder = {l: set(range(10)) for l in range(48)}
    d.cpu_rows_claimed = lambda: {l: set(range(l, l + 30)) for l in range(48)}
    d.cpu_rows_claimed_any = lambda: True
    d.slot_bound_gen = lambda: (4, 100)
    d.jobs_done = 5
    d.v100_room = True
    d.room_victims = lambda: {}
    d._aux_key()                                                                            # warm (the first crc)
    t0 = time.perf_counter()
    for _ in range(500):
        d._aux_key()
    us = (time.perf_counter() - t0) / 500 * 1e6
    assert us < 200.0, us                                                                   # CI-safe bound (build machine is not the rig); the rig's target is <= 50 us
    print(f"AUX_KEY_US {us:.1f}")


def test_r1_room_share_and_room_wanted_are_in_the_snapshot_and_the_key_when_the_room_job_is_on(monkeypatch):
    from flliper.srt import formhp_v100_room as vr

    d = N._aux_driver(v100_room=True)
    d.room_victims = lambda: {}
    d.room_held = lambda: False
    monkeypatch.setattr(sc, "_ring_room_wanted", lambda drv: False)
    old = dict(vr.RESERVE.get("room_by_tier") or {})
    try:
        vr.RESERVE["room_by_tier"] = {4: 3}
        s1 = d._aux_snapshot()
        k1 = d._aux_key()
        assert s1["room_share"] == {4: 3} and s1["room_wanted"] is False
        vr.RESERVE["room_by_tier"] = {4: 5}
        k2 = d._aux_key()
        assert k2 != k1
        monkeypatch.setattr(sc, "_ring_room_wanted", lambda drv: True)
        assert d._aux_key() != k2
    finally:
        vr.RESERVE["room_by_tier"] = old


# ------------------------------------------------------------------------------------------------------------------------------------- L2 / L4 / ringgpu merge
def _ring_world(spare_home=True):
    d = N._aux_driver()
    t = d.executor.tables
    e = int(np.nonzero(np.asarray(t.tier_of[0]) == TIER_HOST)[0][0])
    n1 = int((np.asarray(t.tier_of[0]) == TIER_PEER1).sum())
    d._caps = {(0, TIER_PEER1): n1 + (2 if spare_home else 0)}
    d.seat_of_tier = {TIER_PEER1: 0}
    d.skips = {}
    d.holder = {0: {5: 9}}
    d._ring_last_grew = False
    mv = [(0, e, TIER_HOST, int(t.slot_of[0][e]), TIER_PEER1, n1)]

    def ring(caps, used):
        d._drop_unbacked_claim(0, 5, 9, "row pick")
        sc._AUX_TL.ring_grew = True
        sc._AUX_TL.ring_notes = [("gpu", 0, TIER_HOST, TIER_PEER1, 0)]
        return list(mv)

    d._ring_compute = ring
    return d, mv


def test_l2_refused_ring_moves_apply_none_of_the_deferred_effects():
    d, mv = _ring_world(spare_home=False)               # no free home at the take
    launched = []
    d._ring_launch = lambda moves, caps: launched.append(moves) or True
    d._replay_tick = True
    d._plan()
    N._wait_all(d)
    d.ticks += 1
    d._plan()
    N._close(d)
    assert launched == [] and d.holder == {0: {5: 9}} and d._ring_last_grew is False and not getattr(d, "_ring_notes", None)
    assert getattr(d, "_aux_fx", None) is None


def test_l2_launched_ring_moves_apply_the_drops_the_grow_flag_and_carry_the_park_notes():
    d, mv = _ring_world(spare_home=True)
    seen = {}
    d._ring_launch = lambda moves, caps: seen.update(moves=moves, notes=list(d._ring_notes), holder=dict(d.holder), grew=d._ring_last_grew) or True
    d._replay_tick = True
    d._plan()
    N._wait_all(d)
    d.ticks += 1
    d._plan()
    N._close(d)
    assert seen["moves"] == mv and seen["holder"] == {0: {}} and seen["grew"] is True and seen["notes"] == [("gpu", 0, TIER_HOST, TIER_PEER1, 0)]


def test_ringgpu_notes_of_the_plan_thread_travel_in_the_aux_result_and_are_not_booked_at_the_plan():
    from test_formhp_ringgpu_1107 import _drv, T3080, T4, T5

    d = _drv({TIER_HOST: [0, 0], T3080: [2, 2], T4: [5, 5], T5: [4, 4]})
    for k in sc.RING_PARK:
        sc.RING_PARK[k] = 0
    sc._AUX_TL.snap = {"claimed": {}, "bounds": None, "victims": None, "lent": None, "room_on": False, "room_wanted": False, "room_share": {}}
    sc._AUX_TL.ring_notes = None
    sc._AUX_TL.deferred = []
    try:
        mv = sc.CascadeSwapDriver._ring_moves(d, lambda s: True, lambda s: True)
        notes = sc._AUX_TL.ring_notes
    finally:
        sc._AUX_TL.snap = sc._AUX_TL.deferred = sc._AUX_TL.ring_notes = None
    assert mv and notes and len(notes) == len(mv) and not hasattr(d, "_ring_notes")      # nothing written to the driver on the plan thread
    assert sc.RING_PARK["gpu"] == 0                                                       # nothing booked before a launch (no phantom parks)


def test_l4_skipped_ring_is_counted_once_per_boundary_not_per_aux_computation(monkeypatch):
    calls = []
    monkeypatch.setattr(sc, "_static_note", lambda obj, where, n, nacks=0: calls.append((where, n)))
    monkeypatch.setattr(sc, "static_partner_tiers", lambda obj: frozenset({5}))
    d = N._aux_driver()
    d._replay_tick = True
    d._plan()
    N._wait_all(d)
    d.ticks += 1
    d._plan()                                           # the aux is cached (same key): no computation, still one boundary count
    d.ticks += 1
    d._plan()
    N._close(d)
    assert len([c for c in calls if c[0] == "ring"]) >= 2 and all(n == 1 for _w, n in calls)
    assert d.prewait_stats.get("aux_n", 0) == 1         # ... while the aux was computed ONCE


def test_ringgpu_admit_down_counts_against_the_lane_the_build_routes_to(monkeypatch):
    d = N._aux_driver()
    d.mailbox = types.SimpleNamespace(slots=64, bar=types.SimpleNamespace(slots=4, disabled=""))
    d.seat_of_tier = {TIER_PEER1: 1}
    got = []
    d._ring_moves = lambda admit_peer, admit_down=None, admit_fill=None: got.append(admit_down) or []   # formhp-nocpu-1108: + the home fill's admission
    caps = {"down": 64, "up": 64, "bdown": 4, "bup": 4}

    def fresh():
        return {1: dict.fromkeys(caps, 0)}

    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MAIL_OVERFLOW", "0")        # no overflow: the build routes EVERY host-sourced half to the BAR1 lane
    used = fresh()
    sc.CascadeSwapDriver._ring_compute(d, caps, used)
    adm = got[-1]
    assert [adm(1) for _ in range(6)] == [True, True, True, True, False, False]       # the lane's 4 slots, not the mailbox's 64
    assert used[1]["bdown"] == 4 and used[1]["down"] == 0
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MAIL_OVERFLOW", "1")        # overflow: the lane's 4, then the mailbox
    used = fresh()
    sc.CascadeSwapDriver._ring_compute(d, caps, used)
    adm = got[-1]
    assert all(adm(1) for _ in range(10)) and used[1]["bdown"] == 4 and used[1]["down"] == 6
    d.mailbox.bar = None                                                 # no lane at all (the job's bar_on False): the mailbox
    caps0 = {"down": 3, "up": 3, "bdown": 0, "bup": 0}
    used = {1: dict.fromkeys(caps0, 0)}
    sc.CascadeSwapDriver._ring_compute(d, caps0, used)
    adm = got[-1]
    assert [adm(1) for _ in range(5)] == [True, True, True, False, False]


def test_ringgpu_a_ring_build_refusal_is_named_and_never_disables_the_cascade(caplog):
    d = N._aux_driver()
    d.next_job = 3
    d.settings = types.SimpleNamespace(background=True, idle_push=False, ring_slots=2)
    d._idle = False
    d.ticks = 1

    def boom(job):
        raise sc.BuildRefusedError("a re-worded text: the TYPE decides (review A2)")

    d._launch = boom
    d._ring_notes = [("gpu", 0, 0, 4, 0)]
    mv = [(0, 1, TIER_HOST, 0, TIER_PEER1, 3)]
    with caplog.at_level(logging.WARNING):
        assert d._ring_launch(mv, {"down": 8, "up": 8, "bdown": 0, "bup": 0}) is False
    assert d.prewait_stats.get("ring_build_refused") == 1 and "REFUSED at the build" in caplog.text and d._ring_notes == []   # no phantom parks either

    def other(job):
        raise FormhpControlError("seat 1: 5 down items exceed the lane's 4 slots (admission)")   # the old text but a plain error: NOT a refusal by name any more

    d._launch = other
    with pytest.raises(FormhpControlError, match="exceed the lane"):
        d._ring_launch(mv, {"down": 8, "up": 8, "bdown": 0, "bup": 0})


def test_a2_the_refusal_warning_is_thrown_at_the_first_and_every_64th_but_every_refusal_is_counted(caplog):
    d = N._aux_driver()
    d.next_job = 3
    d.settings = types.SimpleNamespace(background=True, idle_push=False, ring_slots=2)
    d._idle, d.ticks = False, 1
    d._launch = lambda job: (_ for _ in ()).throw(sc.BuildRefusedError("x"))
    mv = [(0, 1, TIER_HOST, 0, TIER_PEER1, 3)]
    d._ring_notes = []
    with caplog.at_level(logging.WARNING):
        for _ in range(130):
            assert d._ring_launch(mv, {"down": 8, "up": 8, "bdown": 0, "bup": 0}) is False
    assert d.prewait_stats["ring_build_refused"] == 130
    assert caplog.text.count("REFUSED at the build") == 3          # the 1st, the 64th, the 128th


def test_a1_the_summary_names_pair_wait_aux_take_refused_ring_build_refused_and_plan_thread_hang():
    d = N._aux_driver()
    d.prewait_stats.update(pair_wait_aux=4, take_refused=2, ring_build_refused=7, plan_thread_hang=1)
    txt = d._prewait_fmt()
    for k, n in (("pair_wait_aux", 4), ("take_refused", 2), ("ring_build_refused", 7), ("plan_thread_hang", 1)):
        assert f"{k}={n}" in txt, txt


def test_ringgpu_nack_held_tiers_take_no_park_at_the_take():
    d = N._aux_driver()
    t = d.executor.tables
    e = int(np.nonzero(np.asarray(t.tier_of[0]) == TIER_HOST)[0][0])
    n1 = int((np.asarray(t.tier_of[0]) == TIER_PEER1).sum())
    d._caps = {(0, TIER_PEER1): n1 + 2}
    d.seat_of_tier = {TIER_PEER1: 0}
    mv = [(0, e, TIER_HOST, int(t.slot_of[0][e]), TIER_PEER1, n1)]
    assert d._aux_check_moves(mv) is None
    d.executor.v100_hold = {(0, TIER_PEER1): time.monotonic() + 30.0}      # T2's hold: the seat refused a LAND in (layer 0, this tier)
    assert "NACK hold" in d._aux_check_moves(mv)
    d.executor.v100_hold = {(1, TIER_PEER1): time.monotonic() + 30.0}      # another layer: not this move
    assert d._aux_check_moves(mv) is None


# ------------------------------------------------------------------------------------------------------------------------------------- K1 (review 285ab7723)
def _viewed_pair_plan(drop_caps=False):
    """Form B: NO flip, external V100 seats. The plan thread plans from the hand-over's VIEW (``_plan_view_make_inner``): the pair admission into a V100 tier reads
    ``v["d_caps"][tier]``. -> (view, plan result or the exception it died with, the driver)."""
    import test_formhp_v100_bpfix_1106 as bp

    name = "full_v100_hot"
    ex = bp._world(name)
    d = bp._driver(name, ex)
    d._local_ok = lambda: True
    d._lookups = lambda: (0, 0)
    d.mailbox.vlanes = {}
    view = d._plan_view_make_inner(False)
    if drop_caps:
        view["d_caps"] = {}      # the mutant: the view of the review's finding (caps only with the flip)
    sc._PLAN_TL.view = view
    try:
        try:
            res = sc.CascadeSwapDriver._plan_compute(d, False)
        except Exception as exc:  # noqa: BLE001
            res = exc
    finally:
        sc._PLAN_TL.view = None
    return view, res, d


def test_k1_without_the_flip_the_view_carries_the_capacities_of_the_external_tiers_and_the_plan_thread_plans_pair_jobs_into_them():
    view, res, d = _viewed_pair_plan()
    assert view["d_flip"] is False and not isinstance(res, Exception), repr(res)
    assert {4, 5} <= set(view["d_caps"]), sorted(view["d_caps"])           # T4 / T5: the V100 tiers
    chosen = res[0]
    assert [p for p in chosen if {int(p.swap.promote_from), int(p.swap.demote_from)} & {4, 5}], "a pair job into a V100 tier is planned"
    # ... and such a plan meets the take check (it names a spare-less layer): the take check is reachable for it
    d.seat_of_tier = {TIER_PEER1: 0, 4: 2, 5: 3}
    d._spare_counts = lambda tier, cap=None: np.zeros(48, np.int64)
    assert d._pair_take_check(list(chosen)) is not None


def test_k1_mutant_a_view_without_the_capacities_is_caught():
    view, res, d = _viewed_pair_plan(drop_caps=True)
    assert isinstance(res, KeyError), repr(res)       # the finding: every pair plan into a V100 tier died with KeyError on the plan thread


# ------------------------------------------------------------------------------------------------------------------------------------- review 230v7k
def test_230v7k_inline_plans_counts_a_plan_really_computed_in_the_scheduler_thread_and_a_plan_thread_plan_does_not(monkeypatch):
    d = N._prod_driver()
    d.executor = types.SimpleNamespace(tables=None)            # _plan_compute only needs the wrapper's bookkeeping: the inner is replaced
    monkeypatch.setattr(sc.CascadeSwapDriver, "_plan_compute_inner", lambda self, unb: ("res",))
    assert sc.CascadeSwapDriver._plan_compute(d, False) == ("res",)                      # main thread + production driver: an inline plan
    assert len(sc._INLINE_PLANS_WIN.get("w", ())) == 1
    out = []
    t = threading.Thread(target=lambda: out.append(sc.CascadeSwapDriver._plan_compute(d, False)))   # the plan thread's form
    t.start()
    t.join()
    assert out == [("res",)] and len(sc._INLINE_PLANS_WIN["w"]) == 1                     # not counted
    d.settings = types.SimpleNamespace(background=False)                                  # the test harness: not counted either
    sc.CascadeSwapDriver._plan_compute(d, False)
    assert len(sc._INLINE_PLANS_WIN["w"]) == 1


def test_230v7k_plan_skips_is_an_instrument_not_an_impl_gap():
    from flliper.srt import feature_effect as fe

    f = types.SimpleNamespace(samples={"metric": [1.0, 2.0, 4.0]})
    v, why, _x = sc._skips_verdict(f, 60.0)
    assert v == "INFO" and "p90" in why


def test_230v7k_a_delayed_pair_plan_is_one_episode_with_its_length_and_the_cap_is_counted():
    d = N._prod_driver()
    d.__dict__["_aux"] = {"fut": None, "res": None, "flip": True, "fresh": False}
    assert [d._pair_wait_aux() for _ in range(3)] == [True, True, True]
    d.__dict__["_aux"]["fresh"] = True
    assert d._pair_wait_aux() is False                                                    # the episode ends: one plan waited 3 boundaries
    ps = d.prewait_stats
    assert (ps["pair_wait_aux"], ps["pair_wait_plans"], ps["pair_wait_max"], ps.get("pair_wait_capped", 0)) == (3, 1, 3, 0)
    d.__dict__["_aux"]["fresh"] = False
    assert [d._pair_wait_aux() for _ in range(5)] == [True, True, True, True, False]      # the cap: 4 boundaries at most, then it is handed over anyway
    assert (ps["pair_wait_plans"], ps["pair_wait_max"], ps["pair_wait_capped"]) == (2, 4, 1)
    txt = d._prewait_fmt()
    assert "pair_wait_plans=2" in txt and "pair_wait_max=4" in txt and "pair_wait_capped=1" in txt


def test_230v7k_the_key_input_that_made_an_aux_result_stale_is_counted_by_name():
    d = N._aux_driver()
    N._settle_aux(d)
    d.__dict__["_aux"]["res"] = None
    d.ticks += 1
    d._aux_step()
    N._wait_aux(d)
    d.jobs_done = int(getattr(d, "jobs_done", 0)) + 1                  # a commit between the hand-over and the take
    d._aux_step()
    by = d.prewait_stats.get("aux_stale_by") or {}
    assert by.get("jobs_done", 0) == 1, by
    assert "aux_stale_by=[jobs_done:1" in d._prewait_fmt()
    N._wait_all(d)
    N._close(d)


def test_230v7k_kv_elastic_names_whether_any_cpu_row_is_claimed_without_copying_the_claims():
    from flliper.srt import formhp_kv_elastic as kv

    cls = next(c for n, c in vars(kv).items() if isinstance(c, type) and hasattr(c, "claimed_any"))
    me = types.SimpleNamespace(_ahead_reserved={}, room_copy=None)
    assert cls.claimed_any(me) is False
    me._ahead_reserved = {0: set(), 1: set()}
    assert cls.claimed_any(me) is False                                                    # layers listed, no row claimed
    me._ahead_reserved = {0: set(), 1: {4}}
    assert cls.claimed_any(me) is True
    me._ahead_reserved = {}
    me.room_copy = types.SimpleNamespace(claimed=lambda: {2: {9}})                          # the room RAM copy's rows
    assert cls.claimed_any(me) is True
    me.room_copy = types.SimpleNamespace(claimed=lambda: {})
    assert cls.claimed_any(me) is False


def test_230v7k_the_slot_bound_generation_is_wired_next_to_the_slot_bound_and_is_two_numbers():
    src = open(sc.__file__.replace("layers/moe/formhp_swap_cascade.py", "formhp_construct.py")).read()
    assert 'drv.slot_bound_gen = lambda ex=ex: (int(ex.k), int(ex.arena.rows_on), int(getattr(ex.arena, "plan_gen", 0)))' in src   # review K2: + the floors' plan_gen


def test_k3_the_room_due_generation_key_is_o1_with_lent_and_victims_present():
    import test_formhp_v100_bpfix_1106 as bp

    ex = bp._world("full_v100_hot")
    d = bp._driver("full_v100_hot", ex)
    d._local_ok = lambda: True
    d.mailbox.vlanes = {}
    d.settings = types.SimpleNamespace(flip=True, idle_push=False, ring_slots=2)
    d.v100_room = True
    victims = {l: list(range(40)) for l in range(48)}                       # 1920 victims; the provider returns the SAME object while its inputs stand
    d.room_victims = lambda: victims
    d.room_lent = {(l, e): 4 for l in range(48) for e in range(10)}        # 480 lent
    d._room_gen_key()
    d._aux_key()
    best = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(200):
            d._room_gen_key()
        best = min(best, (time.perf_counter() - t0) / 200 * 1e6)
    assert best < 50.0, best
    bestk = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(200):
            d._aux_key()
        bestk = min(bestk, (time.perf_counter() - t0) / 200 * 1e6)
    assert bestk < 50.0, bestk                                              # the review's bound for the whole key with a room, lent and victims
    print(f"ROOM_GEN_KEY_US {best:.1f} AUX_KEY_ROOM_US {bestk:.1f}")
    victims2 = {l: list(range(41)) for l in range(48)}                      # the victims moved: another object -> another signature
    k = d._room_gen_key()
    d.room_victims = lambda: victims2
    assert d._room_gen_key() != k


def test_k5_the_placement_cache_is_bound_to_the_tables_object_not_only_to_its_generation():
    d = N._aux_driver()
    t = d.executor.tables
    if not hasattr(t, "touch"):
        pytest.skip("double without a generation")
    k0 = d._tables_key()
    t2 = t.copy()                                                          # a REPLACED mirror: its counter restarts at 0 -- the same (gen) as the old object's
    t2.tier_of[0, 0] = (int(t2.tier_of[0, 0]) + 1) % 3
    assert t2.gen == t.gen
    d.executor.tables = t2
    assert d._tables_key() != k0                                           # without the object in the cache key the old crc would be returned
