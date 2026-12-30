"""formhp-invreduce-1111: the heat order 5090 > 3080 > v100a > v100b > CPU must HOLD.

Mandatory acceptance: a simulation with a heat distribution and a WRONG placement drives the inversion_pairs to 0 after N jobs.
The victim cascade alone (only coldest DOWN, never hot UP) cannot do this -- the mutant shows the inversions stay.
"""
from __future__ import annotations

import numpy as np

from flliper.srt import formhp_lend_cascade as lc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CHAIN = lc.Chain(t3080=(1, 2), v100=(4, 5))
HOST, CPU = lc.TIER_HOST, lc.TIER_CPU


def _world(L=3, E=12, seed=7):
    """A heat distribution (distinct per expert) and a WRONG placement: the hottest experts sit on the slowest card (v100b),
    the coldest on the faster cards -- inversions at every boundary."""
    rng = np.random.default_rng(seed)
    heat = rng.uniform(1.0, 1000.0, size=(L, E))
    tier_of = np.zeros((L, E), np.int8)
    slot_of = np.zeros((L, E), np.int32)
    # reverse-heat placement: rank experts by heat, hottest -> v100b, then v100a, then 3080, then host (the wrong order)
    order = [5, 4, 1, 2, 0]                       # slowest first gets the hottest
    per = {t: [] for t in order}
    for l in range(L):
        ranked = sorted(range(E), key=lambda e: -float(heat[l, e]))   # hottest first
        # split into 5 groups, hottest group -> tier 5, coldest -> host
        groups = [ranked[i::len(order)] for i in range(len(order))]   # interleave so each tier gets a spread
        # make it strictly wrong: hottest contiguous block to v100b
        n = E // len(order)
        blocks = [ranked[i * n:(i + 1) * n] for i in range(len(order))]
        rest = ranked[len(order) * n:]
        blocks[0] += rest
        for t, blk in zip(order, blocks):
            for s, e in enumerate(blk):
                tier_of[l, e] = t
                slot_of[l, e] = s
                per[t].append(e)
    return heat, tier_of, slot_of


def _apply(moves, tier_of, slot_of):
    for (l, e, st, ss, dt, ds) in moves:
        tier_of[l, e] = dt
        slot_of[l, e] = ds


def _caps(n=100):
    return {t: n for t in (0, 1, 2, 3, 4, 5)}


def _inv_sum(tier_of, heat):
    return sum(lc.inversions(tier_of, heat, CHAIN).values())


def test_wrong_placement_has_inversions():
    heat, tier_of, slot_of = _world()
    inv = lc.inversions(tier_of, heat, CHAIN)
    assert inv["v100a|v100b"] > 0
    assert _inv_sum(tier_of, heat) > 0


def test_inversions_go_to_zero_after_n_jobs():
    heat, tier_of, slot_of = _world()
    assert _inv_sum(tier_of, heat) > 0
    for _ in range(20):                            # N jobs, bounded caps (2 swaps per tier per job)
        moves = lc.plan_inversion_reduce(tier_of, slot_of, heat, CHAIN, _caps(2), _caps(2))
        if not moves:
            break
        _apply(moves, tier_of, slot_of)
    inv = lc.inversions(tier_of, heat, CHAIN)
    assert sum(inv.values()) == 0, inv             # the acceptance: every boundary ordered


def test_one_job_makes_progress_and_big_caps_converge():
    heat, tier_of, slot_of = _world()
    before = _inv_sum(tier_of, heat)
    moves = lc.plan_inversion_reduce(tier_of, slot_of, heat, CHAIN, _caps(100), _caps(100))
    assert moves                                   # a wrong placement yields swaps
    _apply(moves, tier_of, slot_of)
    assert _inv_sum(tier_of, heat) < before        # one job strictly reduces the inversions (a hot-up move can re-invert an
    # earlier boundary, so full ordering needs iteration -- the N-jobs acceptance above proves convergence)
    for _ in range(20):
        m = lc.plan_inversion_reduce(tier_of, slot_of, heat, CHAIN, _caps(100), _caps(100))
        if not m:
            break
        _apply(m, tier_of, slot_of)
    assert _inv_sum(tier_of, heat) == 0


def test_already_ordered_yields_no_moves():
    heat, tier_of, slot_of = _world()
    # order it first
    for _ in range(20):
        m = lc.plan_inversion_reduce(tier_of, slot_of, heat, CHAIN, _caps(100), _caps(100))
        if not m:
            break
        _apply(m, tier_of, slot_of)
    assert lc.plan_inversion_reduce(tier_of, slot_of, heat, CHAIN, _caps(100), _caps(100)) == []


def test_caps_bound_the_moves_per_job():
    heat, tier_of, slot_of = _world()
    moves = lc.plan_inversion_reduce(tier_of, slot_of, heat, CHAIN, _caps(1), _caps(1))
    # each swap consumes 1 up + 1 down on each of two tiers; cap 1 -> at most one swap per boundary chain
    assert len(moves) <= 2 * 4                     # bounded, not the whole inversion set
    assert len(moves) % 2 == 0                     # swaps come in pairs


def test_pinned_and_lent_experts_are_not_moved():
    heat, tier_of, slot_of = _world()
    pinned_expert = int(np.argmax(heat[0]))        # the hottest expert of layer 0 (on v100b)
    moves = lc.plan_inversion_reduce(tier_of, slot_of, heat, CHAIN, _caps(100), _caps(100),
                                     pinned=lambda l: (pinned_expert,) if l == 0 else ())
    assert all(not (l == 0 and e == pinned_expert) for (l, e, *_r) in moves)
    moves2 = lc.plan_inversion_reduce(tier_of, slot_of, heat, CHAIN, _caps(100), _caps(100),
                                      lent={(0, pinned_expert): 5})
    assert all(not (l == 0 and e == pinned_expert) for (l, e, *_r) in moves2)


def test_mutant_no_inversion_reduce_leaves_the_inversions():
    heat, tier_of, slot_of = _world()
    before = _inv_sum(tier_of, heat)
    assert before > 0
    for _ in range(20):
        moves = []                                 # MUTANT: the planner does nothing (the old victim-only behaviour has no victim here)
        if not moves:
            break
        _apply(moves, tier_of, slot_of)
    assert _inv_sum(tier_of, heat) == before       # the inversions stay: the order rule is violated (the defect the fix removes)
    assert _inv_sum(tier_of, heat) > 0


def test_mutant_coldest_down_only_does_not_order_the_boundary():
    """The victim cascade's move shape (only the coldest of a stage DOWN) cannot remove a hot-on-slow inversion."""
    heat, tier_of, slot_of = _world()
    # move only the coldest v100a expert down to v100b (the ladder shape), never a hot v100b expert up
    for _ in range(20):
        row = tier_of[0]
        va = [int(e) for e in np.nonzero(row == 4)[0]]
        vb = [int(e) for e in np.nonzero(row == 5)[0]]
        if not va or not vb:
            break
        cold = min(va, key=lambda e: float(heat[0, e]))
        # a free v100b home would be needed; the ladder just shifts coldest down -- it never raises a hot expert
        tier_of[0, cold] = 5
        slot_of[0, cold] = max(int(slot_of[0, e]) for e in vb) + 1
    assert lc.inversions(tier_of, heat, CHAIN)["v100a|v100b"] > 0   # still inverted: coldest-down alone never orders the boundary


def test_b4_each_expert_and_home_used_at_most_once():
    """Review B4: the earlier form planned all boundaries against the same row and gave an expert two destinations (289/400 worlds).
    A multi-boundary inversion world must yield moves where every expert and every home appears at most once."""
    L, E = 4, 20
    rng = np.random.default_rng(11)
    heat = rng.uniform(1.0, 1000.0, size=(L, E))
    tier_of = np.zeros((L, E), np.int8)
    slot_of = np.zeros((L, E), np.int32)
    # reverse-heat placement across ALL stages: hottest -> cpu(3), then v100b(5), v100a(4), 3080(1,2), host(0)
    order = [3, 5, 4, 1, 0]
    for l in range(L):
        ranked = sorted(range(E), key=lambda e: -float(heat[l, e]))
        n = E // len(order)
        for i, t in enumerate(order):
            for s, e in enumerate(ranked[i * n:(i + 1) * n]):
                tier_of[l, e] = t
                slot_of[l, e] = s
    moves = lc.plan_inversion_reduce(tier_of, slot_of, heat, CHAIN, _caps(100), _caps(100))
    experts = [(l, e) for (l, e, *_r) in moves]
    assert len(experts) == len(set(experts)), "an expert got two moves"
    homes_src = [(l, st, ss) for (l, e, st, ss, dt, ds) in moves]
    homes_dst = [(l, dt, ds) for (l, e, st, ss, dt, ds) in moves]
    assert len(homes_src) == len(set(homes_src)), "a home is two sources"
    assert len(homes_dst) == len(set(homes_dst)), "a home is two destinations"
    assert set(homes_src) == set(homes_dst), "a permutation: sources == destinations"


def test_cpu_boundary_is_counted_and_reduced():
    """Review: the v100b|CPU boundary was missing in groups."""
    L, E = 1, 8
    heat = np.zeros((L, E), np.float64)
    tier_of = np.zeros((L, E), np.int8)
    slot_of = np.zeros((L, E), np.int32)
    for e in range(4):                       # cold on v100b
        tier_of[0, e] = 5; slot_of[0, e] = e; heat[0, e] = 10.0 + e
    for e in range(4, 8):                    # hot on CPU
        tier_of[0, e] = 3; slot_of[0, e] = e - 4; heat[0, e] = 100.0 + e
    inv = lc.inversions(tier_of, heat, CHAIN)
    assert "v100b|cpu" in inv and inv["v100b|cpu"] > 0
    moves = lc.plan_inversion_reduce(tier_of, slot_of, heat, CHAIN, _caps(100), _caps(100))
    for (l, e, st, ss, dt, ds) in moves:
        tier_of[l, e] = dt; slot_of[l, e] = ds
    assert lc.inversions(tier_of, heat, CHAIN)["v100b|cpu"] == 0


def test_planner_cost_large_layer():
    """Watcher 11.11. 09:48: the plan thread already holds the GIL p90 176 ms (target 5). The inversion reducer runs on the
    plan thread and must not blow up: bound its cost at L=60, E=512 (the driver-level cost the review asked for)."""
    import time
    L, E = 60, 512
    rng = np.random.default_rng(3)
    heat = rng.uniform(1.0, 1000.0, size=(L, E))
    tier_of = np.zeros((L, E), np.int8)
    slot_of = np.zeros((L, E), np.int32)
    order = [3, 5, 4, 1, 0]
    n = E // len(order)
    for l in range(L):
        ranked = sorted(range(E), key=lambda e: -float(heat[l, e]))
        for i, t in enumerate(order):
            for s, e in enumerate(ranked[i * n:(i + 1) * n]):
                tier_of[l, e] = t; slot_of[l, e] = s
    t0 = time.perf_counter()
    moves = lc.plan_inversion_reduce(tier_of, slot_of, heat, CHAIN, _caps(8), _caps(8))
    dt = time.perf_counter() - t0
    assert dt < 0.5, f"plan_inversion_reduce L=60 E=512 took {dt*1e3:.0f} ms (plan-thread GIL budget)"
    experts = [(l, e) for (l, e, *_r) in moves]
    assert len(experts) == len(set(experts))           # B4 holds at scale too