"""formhp-cascadetune-1026 -- the cascade's decision layer converges instead of thrashing (CPU only, no data plane).

Boot formb15 (26.10.) ran ``FORMHP-SWAP job=N pairs=32 host<->peer=28 peer<->cpu=4 deferred=352`` about once a second
for the whole boot: sampling noise at the 5090/3080 boundary passed ``min_gain=4``, the raw-heat-gap order put those
shuffles ahead of the CPU promotions, and experts went back and forth. These tests drive ``CascadeExecutor`` (the
production executor of ``_wire_cascade``) with Poisson lookups and an injected clock and check that

* two experts with ALTERNATING heat do not ping-pong (cool-down + move-back ban), while the old executor does;
* equal-heat experts at a tier boundary are not shuffled on noise (significance gate), while the old executor is;
* genuinely misplaced experts still move along the WHOLE cascade, in BOTH directions, and then the pair rate is zero;
* the value gate is in lookups/s (exposure seconds from the clock), CPU promotions outrank host <-> peer shuffles,
  the re-rank clocks are staggered, the staging is paced per round boundary, the vectorised observer equals the
  dict path.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import dataclasses
import threading
import time
import types

import numpy as np
import pytest
import torch

from flliper.srt.formhp_construct import ExecutorObserver
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.expert_heat_migration import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe.formhp_swaps import SwapExecutor, TierTables
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _strict_tier_order(monkeypatch):
    """formhp-coldstart-1029: host <-> 3080 exchanges are decided by the cost model by default (FLLIPER_FORMHP_PLACE_COST_ON); this file pins the strict
    5090 > 3080 > CPU order of the heat-ranked rule, i.e. the switch's OFF form (the A/B notaus)."""
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST_ON", "0")

PEERS = (TIER_PEER1, TIER_PEER2)
SEAT = {TIER_PEER1: 0, TIER_PEER2: 1}
ROUND_S = 0.18  # formb15: ~5.5 decode rounds/s
CAP = {TIER_HOST: 4, TIER_PEER1: 4, TIER_PEER2: 4, TIER_CPU: 4}
E = 16


def settings(**kw) -> sc.CascadeSettings:
    base = sc.CascadeSettings(period_rounds=16, decay=0.75, min_observations=1, max_swaps_per_layer=4,
                              slots_per_peer=8, background=False, summary_every_s=0.0, policy="gated")
    return dataclasses.replace(base, **kw)


def old_settings() -> sc.CascadeSettings:
    """The formb15 decision settings (before this change), driven through the plain ``SwapExecutor``."""
    return sc.CascadeSettings(period_rounds=16, decay=0.5, hysteresis=0.25, min_gain=4.0, max_swaps_per_layer=4,
                              min_observations=1, slots_per_peer=8, background=False, policy="gated")


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def tables(L: int, order=None) -> TierTables:
    return TierTables.initial(L, E, CAP, order=order)


def new_exec(tabs, s=None, clock=None):
    s = s or settings()
    return sc.CascadeExecutor(tabs, s.executor_config(), s, clock=clock or Clock())


def old_exec(tabs):
    return SwapExecutor(tabs, old_settings().executor_config())


def admit_factory(cap):
    used = {0: 0, 1: 0}

    def admit(prog):
        a, b = int(prog.swap.promote_from), int(prog.swap.demote_from)
        if (a in SEAT) == (b in SEAT):
            return False
        s = SEAT[a if a in SEAT else b]
        if used[s] >= cap:
            return False
        used[s] += 1
        return True

    return admit


def drive(ex, rates, rounds, *, clock=None, seed=0, latency=2, record=None):
    """``rates(r, layer) -> [E] lookups/s``. Poisson lookups per round, one cascade job at a time (plan -> apply
    ``latency`` rounds later, like the driver's STAGING_DOWN / PREPARED / STAGING_UP). -> list of applied moves
    ``(round, layer, expert, from_tier, to_tier)``."""
    rng = np.random.default_rng(seed)
    L = int(np.asarray(ex.tables.tier_of).shape[0])
    moves = []
    pending = None
    for r in range(rounds):
        if clock is not None:
            clock.t = r * ROUND_S
        for l in range(L):
            c = rng.poisson(np.asarray(rates(r, l), np.float64) * ROUND_S)
            if hasattr(ex, "observe_row"):
                ex.observe_row(l, c)
            else:
                ex.observe_counts(l, {int(e): int(c[e]) for e in np.nonzero(c)[0]})
        if pending is not None and r >= pending[0]:
            _, chosen, planned, link, deferred = pending
            for p in chosen:
                moves.append((r, p.layer, int(p.swap.promote), int(p.swap.promote_from), int(p.swap.demote_from)))
                moves.append((r, p.layer, int(p.swap.demote), int(p.swap.demote_from), int(p.swap.promote_from)))
            ex.apply_edits(chosen)
            ex.bookkeep(chosen, planned, link, deferred)
            pending = None
        if pending is None:
            chosen, planned, link, deferred = ex.plan_programs(admit_factory(8))
            if planned:
                if chosen:
                    pending = (r + latency, chosen, planned, link, deferred)
                else:
                    ex.bookkeep(chosen, planned, link, deferred)
    if record is not None:
        record.extend(moves)
    return moves


def reversals(moves, within):
    """moves that send an expert straight back to the tier it just left, within ``within`` rounds."""
    last = {}
    n = 0
    for r, l, e, f, t in moves:
        k = (l, e)
        if k in last:
            r0, f0, t0 = last[k]
            if t == f0 and f == t0 and r - r0 <= within:
                n += 1
        last[k] = (r, f, t)
    return n


def boundary_pair(tabs, layer=0):
    a = int(np.flatnonzero(np.asarray(tabs.tier_of[layer]) == TIER_HOST)[0])
    b = int(np.flatnonzero(np.asarray(tabs.tier_of[layer]) == TIER_PEER1)[0])
    return a, b


# ---------------------------------------------------------------------------------------------------------------
# Oscillation
# ---------------------------------------------------------------------------------------------------------------
def alternating_rates(a, b, period, tiers_row, hot=40.0, cold=0.5):
    """``a`` (host) and ``b`` (peer) take turns being hot, one heat period each, and compete for ONE host slot: the
    other host residents are steady at 20 lookups/s, the other peer residents at 1, the CPU residents at 0 -- nothing
    but the pair has a reason to move."""

    def rates(r, l):
        v = np.select([tiers_row == TIER_HOST, tiers_row == TIER_CPU], [20.0, 0.0], 1.0)
        phase = (r // period) % 2
        v[a] = hot if phase == 1 else cold
        v[b] = hot if phase == 0 else cold
        return v

    return rates


def test_two_experts_with_alternating_heat_do_not_ping_pong():
    s = settings()
    P = s.period_rounds
    rounds = 40 * P
    t_new = tables(1)
    a, b = boundary_pair(t_new)
    row0 = np.asarray(t_new.tier_of[0]).copy()
    rates = alternating_rates(a, b, P, row0)
    clk = Clock()
    new = new_exec(t_new, s, clk)
    mv_new = [m for m in drive(new, rates, rounds, clock=clk) if m[2] in (a, b)]

    t_old = tables(1)
    mv_old = [m for m in drive(old_exec(t_old), rates, rounds) if m[2] in (a, b)]

    # the old decision layer swaps the pair back and forth with the heat (the formb15 failure, here as a control)
    assert len(mv_old) >= 2 * 10, mv_old
    assert reversals(mv_old, within=4 * P) >= 10, mv_old
    # the new one: never back within the move-back ban, and at most one exchange per ban
    assert s.moveback_periods == 8.0  # the default ban; the bounds below are written against it
    back = 8 * P
    assert reversals(mv_new, within=back - 1) == 0, mv_new
    assert len(mv_new) // 2 <= rounds // back + 1, mv_new
    assert new.movebacks == 0
    assert new.gated["moveback"] > 0  # the ban is what held them


def test_alternating_every_round_is_equal_heat_and_moves_nothing():
    """Heat that flips every round averages out inside one window: no pair is significant."""
    s = settings()
    tabs = tables(1)
    a, b = boundary_pair(tabs)
    row0 = np.asarray(tabs.tier_of[0]).copy()
    rates = alternating_rates(a, b, 1, row0)
    clk = Clock()
    ex = new_exec(tabs, s, clk)
    mv = drive(ex, rates, 30 * s.period_rounds, clock=clk)
    assert mv == [], mv


# ---------------------------------------------------------------------------------------------------------------
# Noise at the boundary (formb15)
# ---------------------------------------------------------------------------------------------------------------
def test_equal_heat_at_the_boundary_is_not_shuffled_on_noise():
    """Host and peer residents all draw the same 3 lookups/s (the formb15 boundary: 3-5 lookups per window). The old
    gates (hysteresis + min_gain 4) shuffle them on Poisson noise every window; the new ones do not."""
    L = 4
    s = settings()

    def rates(r, l, row=np.asarray(tables(1).tier_of[0])):
        return np.where(row == TIER_CPU, 0.0, 3.0)

    clk = Clock()
    new = new_exec(tables(L), s, clk)
    mv_new = drive(new, rates, 40 * s.period_rounds, clock=clk, seed=3)
    mv_old = drive(old_exec(tables(L)), rates, 40 * s.period_rounds, seed=3)
    assert len(mv_old) >= 40, len(mv_old)
    assert len(mv_new) <= 2, mv_new
    assert new.gated["significance"] + new.gated["hysteresis"] + new.gated["min_gain"] > 0


# ---------------------------------------------------------------------------------------------------------------
# Convergence along the whole cascade, both directions
# ---------------------------------------------------------------------------------------------------------------
def test_misplaced_experts_converge_both_directions_then_the_cascade_goes_quiet():
    L = 3
    s = settings()
    tabs = tables(L)
    t0 = np.asarray(tabs.tier_of).copy()
    true = np.zeros((L, E))
    hot_cpu, cold_host = {}, {}
    for l in range(L):
        host = np.flatnonzero(t0[l] == TIER_HOST)
        peer = np.flatnonzero(np.isin(t0[l], PEERS))
        cpu = np.flatnonzero(t0[l] == TIER_CPU)
        true[l, host] = 20.0
        true[l, peer] = 6.0
        true[l, cpu] = 0.0
        true[l, cpu[0]] = 60.0  # the hottest expert of the layer sits on the CPU: must climb to the 5090 (2 hops)
        true[l, host[0]] = 0.0  # a host expert nobody uses: must go down
        hot_cpu[l], cold_host[l] = int(cpu[0]), int(host[0])

    clk = Clock()
    ex = new_exec(tabs, s, clk)
    rounds = 60 * s.period_rounds
    mv = drive(ex, lambda r, l: true[l], rounds, clock=clk, seed=5)
    tier = np.asarray(ex.tables.tier_of)
    for l in range(L):
        assert tier[l, hot_cpu[l]] == TIER_HOST, (l, tier[l])
        assert tier[l, cold_host[l]] != TIER_HOST, (l, tier[l])
        # strict order between the classes holds where the heat says so: no CPU expert hotter than a peer expert
        cls = np.array([0, 1, 1, 2])[tier[l]]
        assert true[l][cls == 2].max() <= true[l][cls == 1].min(), (l, tier[l])
    routes = {(f, t) for _r, _l, _e, f, t in mv}
    assert any(f == TIER_CPU and t in PEERS for f, t in routes)  # up the cascade
    assert any(f in PEERS and t == TIER_HOST for f, t in routes)
    assert any(f == TIER_HOST and t in PEERS for f, t in routes)  # and down
    assert any(f in PEERS and t == TIER_CPU for f, t in routes)
    assert not any({f, t} == {TIER_CPU, TIER_HOST} for f, t in routes)  # adjacent hops only
    # converged: the second half of the run moves nothing
    assert not [m for m in mv if m[0] >= rounds // 2], [m for m in mv if m[0] >= rounds // 2]
    # no ping-pong; the only reversals are the adjacent-hop chain (a 3080 expert displaced to the CPU by the climbing
    # CPU expert comes back once the 5090's cold expert has come down one hop), at most one per expert
    assert ex.movebacks == 0
    assert reversals(mv, within=rounds) <= ex.reversals_topology <= L * 2  # (the executor counts by direction)
    for t in CAP:  # pairs only
        assert int((tier == t).sum()) == L * CAP[t]


# ---------------------------------------------------------------------------------------------------------------
# The gates in isolation
# ---------------------------------------------------------------------------------------------------------------
def test_value_gate_is_in_lookups_per_second():
    """The same heat gap over a longer exposure is a lower rate: below ``min_rate`` it is gated as ``rate``."""
    s = settings(z=0.0, hysteresis=0.0, min_gain=0.0)
    row = np.array([TIER_HOST, TIER_HOST, TIER_PEER1, TIER_PEER1, TIER_CPU, TIER_CPU])
    heat = np.array([10.0, 50.0, 30.0, 0.0, 0.0, 0.0])  # peer expert 2 out-draws host expert 0 by 20 lookups
    gap_rate_fast = 20.0 / 1.0
    assert gap_rate_fast >= s.min_rate(0, 1)
    got = sc.plan_cascade_layer(heat, 1.0, row, s)
    assert [(w.promote, w.demote) for w in got] == [(2, 0)]
    slow = 20.0 / (s.min_rate(0, 1) * 0.5)  # exposure long enough that 20 lookups are half the threshold rate
    g = {k: 0 for k in sc.GATES}
    assert sc.plan_cascade_layer(heat, slow, row, s, gated=g) == []
    assert g["rate"] == 1


def test_cpu_promotion_outranks_a_host_peer_shuffle_of_equal_rate():
    s = settings(z=0.0, hysteresis=0.0, min_gain=0.0)
    row = np.array([TIER_HOST, TIER_HOST, TIER_PEER1, TIER_PEER1, TIER_CPU, TIER_CPU])
    # host<->peer gap 30 (expert 2 vs 0), peer<->cpu gap 20 (expert 4 vs 3): raw gap would pick host<->peer first
    heat = np.array([5.0, 90.0, 35.0, 1.0, 21.0, 0.0])
    got = sc.plan_cascade_layer(heat, 1.0, row, s, max_swaps=1)
    assert [(w.promote_from, w.demote_from) for w in got] == [(TIER_CPU, TIER_PEER1)]
    assert got[0].gain == pytest.approx(20.0 * s.saving_s(1, 2))


def test_significance_gate_counts_poisson_sigmas():
    s = settings(hysteresis=0.0, min_gain=0.0, z=3.0, move_cost_ms_host_peer=0.0)
    row = np.array([TIER_HOST, TIER_PEER1, TIER_CPU])
    g = {k: 0 for k in sc.GATES}
    # 14 vs 4: gap 10 < 3 * sqrt(18) = 12.7 -> not significant
    assert sc.plan_cascade_layer(np.array([4.0, 14.0, 0.0]), 1.0, row, s, gated=g) == []
    assert g["significance"] == 1
    # 30 vs 4: gap 26 >= 3 * sqrt(34) = 17.5
    got = sc.plan_cascade_layer(np.array([4.0, 30.0, 0.0]), 1.0, row, s)
    assert [(w.promote, w.demote) for w in got] == [(1, 0)]


def test_blocked_experts_are_skipped_not_the_whole_class_pair():
    s = settings(z=0.0, hysteresis=0.0, min_gain=0.0, move_cost_ms_host_peer=0.0, move_cost_ms_peer_cpu=0.0)
    row = np.array([TIER_HOST, TIER_HOST, TIER_PEER1, TIER_PEER1, TIER_CPU, TIER_CPU])
    heat = np.array([1.0, 2.0, 50.0, 40.0, 0.0, 0.0])
    up = np.zeros(6, np.int8)
    up[2] = sc.BLOCK_MOVEBACK  # the hottest peer expert was just demoted: it may not come straight back
    g = {k: 0 for k in sc.GATES}
    got = sc.plan_cascade_layer(heat, 1.0, row, s, block_up=up, gated=g, max_swaps=1)
    assert [(w.promote, w.demote) for w in got] == [(3, 0)]
    assert g["moveback"] == 1


def test_rerank_clocks_are_staggered():
    s = settings(period_rounds=8)
    L = 8
    ex = new_exec(tables(L), s)
    first_due = {}
    for r in range(3 * s.period_rounds):
        for l in range(L):
            ex.observe_row(l, np.ones(E))
            if l not in first_due and ex.due(l):
                first_due[l] = r
    assert len(set(first_due.values())) == L, first_due  # every layer falls due in its own round


def test_observer_row_path_equals_the_dict_path():
    tabs = tables(2)
    ex = new_exec(tabs)
    obs = ExecutorObserver(ex, E)
    rng = np.random.default_rng(1)
    total = np.zeros((2, E))
    for _ in range(5):
        for l in range(2):
            c = rng.integers(0, 5, E)
            total[l] += c
            obs.counts(l, torch.from_numpy(c.astype(np.int32)))
    assert np.array_equal(ex.heat, total)
    ref = new_exec(tables(2))
    for l in range(2):
        ref.observe_counts(l, {e: total[l, e] for e in range(E)})
    assert np.array_equal(ref.heat, total)
    lookups_cpu = sum(total[l][np.asarray(tabs.tier_of[l]) == TIER_CPU].sum() for l in range(2))
    assert ex.tier_lookups[TIER_CPU] == int(lookups_cpu)


def test_staging_is_paced_per_round_boundary(monkeypatch):
    """Past ``stage_budget_ms`` the worker waits for the next tick (or ``stage_idle_s``). formhp-cascadegrow-1027: with the
    wall-time duty off (FLLIPER_FORMHP_SWAP_WALL_DUTY=0) -- the 1026 behaviour; the duty's own test is in
    test_formhp_cascadegrow_1027.py."""
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_WALL_DUTY", "0")
    s = settings(background=True, stage_budget_ms=5.0, stage_idle_s=2.0)
    fake = types.SimpleNamespace(settings=s, _tick_ev=threading.Event(), pace_waits=0)
    fake._staging_urgent = lambda urgent: urgent  # formhp-decodepaced-1027: no decode round in this harness
    fake._link_free_now = lambda link: False  # formhp-p1cascade-1107 (T2 #12): the second look after the clear
    fake._link_skip = lambda link: False  # item 12: formhp-linkpace-1028 added this call to the loop -- the bare namespace raised on the 2nd item (the daemon thread died silently)
    done = []

    def work(i):
        time.sleep(0.006)  # each item exceeds the budget on its own
        done.append(i)

    th = threading.Thread(target=sc.CascadeSwapDriver._paced, args=(fake, list(range(4)), work), daemon=True)
    th.start()
    time.sleep(0.2)
    assert len(done) == 1  # the first item spent the budget; nothing more without a round boundary
    for _ in range(3):
        fake._tick_ev.set()  # one grant per tick
        time.sleep(0.1)
    th.join(5.0)
    assert done == [0, 1, 2, 3] and fake.pace_waits == 3


def test_unpaced_inline_staging_for_tests_and_budget_zero():
    s = settings(background=False, stage_budget_ms=5.0)
    fake = types.SimpleNamespace(settings=s, _tick_ev=threading.Event(), pace_waits=0)
    fake._staging_urgent = lambda urgent: urgent  # formhp-decodepaced-1027: no decode round in this harness
    out = []
    sc.CascadeSwapDriver._paced(fake, [1, 2, 3], lambda i: (time.sleep(0.006), out.append(i)))
    assert out == [1, 2, 3] and fake.pace_waits == 0


def test_settings_defaults_on_and_from_env(monkeypatch):
    s = sc.CascadeSettings.from_env()
    assert s.enabled and s.period_rounds == 64 and s.decay == 0.75 and s.z == 3.0
    # formhp-swaplfu-1026: decayed_lfu is the default; its parameters are runtime-derived (no env knobs), slots from the
    # plan ledger (0)
    assert s.policy == "decayed_lfu" and s.slots_per_peer == 0 and s.gpu_convert
    assert s.class_pairs() == sc.ALL_CLASS_PAIRS
    assert s.min_rate(0, 1) == pytest.approx(1e-3 / (10e-6 * 60.0))
    assert s.min_rate(1, 2) == pytest.approx(5e-3 / (300e-6 * 60.0))
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_Z", "2.5")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVEBACK_PERIODS", "4")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_POLICY", "gated")
    s2 = sc.CascadeSettings.from_env()
    assert s2.z == 2.5 and s2.moveback_periods == 4.0 and s2.policy == "gated"
    assert "min_rate host<->peer" in s2.describe_gates() and "policy=decayed_lfu" in s.describe_gates()
