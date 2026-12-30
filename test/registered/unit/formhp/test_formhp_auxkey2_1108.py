# SPDX-License-Identifier: Apache-2.0
"""formhp-auxkey2-1108: the aux key's surviving field SET (not "fp alone"). CPU only.

Boot 230v7m (c44d2fa27, SWAP-SUMMARY): auxkey_local=on but aux stale 923, aux_keep 0, aux_reval 0; aux_stale_by fp:532 bounds:368 room:336
jobs_done:269 claims_any:261 -- the placement never moved ALONE: a KV-elastic grow / fill moves the mapped bound with it, a commit moves jobs_done, a KV-AHEAD
episode the claims bit. Now:
  * a result WITH moves survives any change inside {fp, jobs_done, claims_any, bounds}: the take re-checks the touched layers' rows, their mapped bound
    (``_aux_bounds_changed``) and every destination / source / claim live;
  * a result WITHOUT moves survives {fp, claims_any, bounds} fresh (revalidated, the pair hand-over does not wait); a commit (jobs_done) or any other field keeps
    review N2's order (stale, the pair waits for the aux);
  * ``aux_stale_by`` names only the fields that dropped the result; ``aux_diff`` counts every combination with its outcome (s / k / r)."""
from __future__ import annotations

import numpy as np
import pytest

import test_formhp_auxkey_1108 as A
import test_formhp_noinline_1107 as N
from flliper.srt.formhp_placement import TIER_PEER1
from flliper.srt.layers.moe import formhp_swap_cascade as sc


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_ASYNC", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_TICK_PLAN_ASYNC", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_IDLE_PLAN_ASYNC", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_AUX_KEY_LOCAL", raising=False)
    sc._INLINE_PLANS_WIN.clear()
    sc._PLAN_SKIPS_WIN.clear()


def _bounded(d):
    """a KV arena: the mapped 5090 bound per layer and its O(1) generation (``slot_bound_gen``)"""
    L = int(np.asarray(d.executor.tables.tier_of).shape[0])
    st = {"b": {l: 16 for l in range(L)}, "g": 0}
    d.slot_bound = lambda l: st["b"][int(l)]
    d.slot_bound_gen = lambda: (st["g"],)

    def move(l, b):
        st["b"][int(l)] = b
        st["g"] += 1

    return move


def _diff(d):
    return {c: (v["s"], v["k"], v["r"]) for c, v in (d.prewait_stats.get("aux_diff") or {}).items()}


# ------------------------------------------------------------------------------------------------------------------------------------- with moves
def test_a_ring_plan_survives_a_commit_with_its_placement_edit_in_another_layer():
    d, mv, launched = A._ring_world(lambda t, n1: A._one_park(t, n1, 0))

    def commit(t):
        A._move_to(t, 5, A._host_e(t, 5)[0], TIER_PEER1, 16)
        d.jobs_done += 1

    A._boundary_pair(d, commit)
    ps = d.prewait_stats
    assert launched == [mv] and ps.get("aux_keep") == 1 and ps.get("aux_stale", 0) == 0
    assert _diff(d) == {"fp+jobs_done": (0, 1, 0)}


def test_mutant_switch_off_drops_it_and_names_every_field(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_AUX_KEY_LOCAL", "0")
    d, mv, launched = A._ring_world(lambda t, n1: A._one_park(t, n1, 0))

    def commit(t):
        A._move_to(t, 5, A._host_e(t, 5)[0], TIER_PEER1, 16)
        d.jobs_done += 1

    A._boundary_pair(d, commit)
    assert launched == [] and d.prewait_stats.get("aux_stale_by") == {"fp": 1, "jobs_done": 1}


def test_a_bounds_change_in_another_layer_keeps_the_plan():
    d, mv, launched = A._ring_world(lambda t, n1: A._one_park(t, n1, 0))
    move = _bounded(d)

    def grow(t):
        move(7, 12)                                                       # KV-elastic moved layer 7's mapped prefix ...
        A._move_to(t, 7, A._host_e(t, 7)[0], TIER_PEER1, 16)              # ... and the fill landed there
    A._boundary_pair(d, grow)
    assert launched == [mv] and d.prewait_stats.get("aux_keep") == 1 and not d.prewait_stats.get("recheck_bounds_reject")
    assert _diff(d) == {"fp+bounds": (0, 1, 0)}


def test_a_bounds_change_in_the_plans_layer_refuses_its_moves():
    d, mv, launched = A._ring_world(lambda t, n1: A._one_park(t, n1, 0))
    move = _bounded(d)
    A._boundary_pair(d, lambda t: move(0, 12))                            # the planned layer's 5090 spares changed: its need is not the planned one
    assert launched == [] and d.prewait_stats.get("recheck_bounds_reject") == 1


def test_mutant_without_the_bounds_check_the_plan_runs_on_the_old_bound():
    d, mv, launched = A._ring_world(lambda t, n1: A._one_park(t, n1, 0))
    move = _bounded(d)
    d._aux_bounds_changed = lambda rows: set()
    A._boundary_pair(d, lambda t: move(0, 12))
    assert launched == [mv]                                               # red without the check


def test_the_bound_generation_skips_the_per_layer_compare():
    d, mv, launched = A._ring_world(lambda t, n1: A._one_park(t, n1, 0))
    _bounded(d)
    calls = []
    real = d.slot_bound
    A._boundary_pair(d, lambda t: (setattr(d, "slot_bound", lambda l: calls.append(l) or real(l)), A._move_to(t, 5, A._host_e(t, 5)[0], TIER_PEER1, 16)))
    assert launched == [mv] and calls == []                               # generation equal: O(1), no slot_bound call at the take


def test_a_claim_episode_keeps_a_plan_whose_rows_are_not_claimed():
    def cpu_park(t, n1):
        e = A._host_e(t, 0)[0]
        return [(0, e, sc.TIER_HOST, int(t.slot_of[0][e]), sc.TIER_CPU, 16)]

    d, mv, launched = A._ring_world(cpu_park)

    def claim(t):
        d.cpu_rows_claimed = lambda: {0: {17}}                              # KV-AHEAD claims ANOTHER row of the layer
        A._move_to(t, 5, A._host_e(t, 5)[0], TIER_PEER1, 16)

    A._boundary_pair(d, claim)
    assert launched == [mv] and _diff(d) == {"fp+claims_any": (0, 1, 0)}


def test_a_claim_on_the_planned_row_is_refused_live():
    def cpu_park(t, n1):
        e = A._host_e(t, 0)[0]
        return [(0, e, sc.TIER_HOST, int(t.slot_of[0][e]), sc.TIER_CPU, 16)]

    d, mv, launched = A._ring_world(cpu_park)
    A._boundary_pair(d, lambda t: setattr(d, "cpu_rows_claimed", lambda: {0: {16}}))
    assert launched == [] and d.prewait_stats.get("aux_refused") == 1 and d.prewait_stats.get("aux_keep") == 1


def test_a_room_change_still_drops_a_plan_with_moves_and_names_only_the_room(monkeypatch):
    d, mv, launched = A._room_world(monkeypatch, 0)

    def edit(t):
        A._move_to(t, 4, A._host_e(t, 4)[0], TIER_PEER1, 16)
        d.room_victims = lambda: {0: [1, 2]}                               # the prefill asks for other victims: the room job's own input

    A._boundary_pair(d, edit)
    ps = d.prewait_stats
    assert launched == [] and ps.get("aux_stale") == 1
    assert ps.get("aux_stale_by") == {"room": 1}                           # fp moved too, but it is no stale reason (re-checked at the take)
    assert _diff(d) == {"fp+room": (1, 0, 0)}


# ------------------------------------------------------------------------------------------------------------------------------------- without moves
def test_a_result_without_moves_survives_placement_bounds_and_claims_fresh():
    d = N._aux_driver()
    move = _bounded(d)
    A._quiet(d)
    t = d.executor.tables
    A._move_to(t, 3, A._host_e(t, 3)[0], TIER_PEER1, 16)
    move(3, 20)                                                             # a bound that GREW (more 5090 spares: no ring work from it)
    d.cpu_rows_claimed = lambda: {3: {1}}
    d._aux_step()
    assert d._aux_fresh() and d.prewait_stats.get("aux_reval") == 1 and d.prewait_stats.get("aux_stale", 0) == 0
    assert _diff(d) == {"fp+claims_any+bounds": (0, 0, 1)}
    N._wait_all(d)
    N._close(d)


def test_a_commit_keeps_the_review_n2_order_for_a_result_without_moves():
    d = N._aux_driver()
    A._quiet(d)
    t = d.executor.tables
    A._move_to(t, 3, A._host_e(t, 3)[0], TIER_PEER1, 16)
    d.jobs_done += 1
    d._aux_step()
    ps = d.prewait_stats
    assert not d._aux_fresh() and ps.get("aux_stale") == 1 and ps.get("aux_stale_by") == {"jobs_done": 1}
    N._wait_all(d)
    N._close(d)


def test_mutant_fp_alone_rule_never_keeps_a_combined_change(monkeypatch):
    """the rule of 5e7f774d7 ("only fp moved") on the 230v7m event: fp + bounds -> stale, the pair waits"""
    monkeypatch.setattr(sc, "_AUX_LOCAL_NOMV", frozenset({0}))
    d = N._aux_driver()
    move = _bounded(d)
    A._quiet(d)
    t = d.executor.tables
    A._move_to(t, 3, A._host_e(t, 3)[0], TIER_PEER1, 16)
    move(3, 12)
    d._aux_step()
    assert not d._aux_fresh() and d.prewait_stats.get("aux_stale") == 1
    N._wait_all(d)
    N._close(d)


def test_the_summary_names_the_combinations_and_the_bounds_refusals():
    d = N._aux_driver()
    d.prewait_stats.update(aux_n=1, recheck_bounds_reject=3, aux_diff={"fp+bounds": {"s": 0, "k": 2, "r": 5}, "fp+room": {"s": 4, "k": 0, "r": 0}})
    txt = d._prewait_fmt()
    assert "recheck_bounds_reject=3" in txt and "aux_diff=[fp+bounds:s0/k2/r5,fp+room:s4/k0/r0]" in txt, txt



# ------------------------------------------------------------------------------------------------------------------------------------- review 1184e470b
def test_a_bound_that_moved_down_makes_a_result_without_moves_stale_and_the_pair_waits():
    """NIEDRIG: a KV grow took mapped 5090 rows -- fewer spares, likely ring work: review N2's order, as after a commit"""
    d = N._aux_driver()
    move = _bounded(d)
    A._quiet(d)
    t = d.executor.tables
    A._move_to(t, 3, A._host_e(t, 3)[0], TIER_PEER1, 16)
    move(3, 12)
    d._aux_step()
    ps = d.prewait_stats
    assert not d._aux_fresh() and ps.get("aux_stale") == 1 and ps.get("aux_stale_by") == {"bounds": 1}
    assert _diff(d) == {"fp+bounds": (1, 0, 0)}
    N._wait_all(d)
    N._close(d)


def test_mutant_ignoring_the_direction_keeps_it_fresh():
    d = N._aux_driver()
    move = _bounded(d)
    d._aux_bounds_down = lambda res: False
    A._quiet(d)
    move(3, 12)
    d._aux_step()
    assert d._aux_fresh()                                                   # red without the direction check
    N._wait_all(d)
    N._close(d)


def _rows48(d, b):
    L = int(np.asarray(d.executor.tables.tier_of).shape[0])
    return {"bounds": {l: b for l in range(L)}, "bgen": d.slot_bound_gen()}


def test_each_bound_is_read_once_per_bound_generation_not_per_take():
    d = N._aux_driver()
    move = _bounded(d)
    calls = []
    real = d.slot_bound
    d.slot_bound = lambda l: calls.append(int(l)) or real(l)
    rows = _rows48(d, 16)
    move(7, 12)                                                             # the generation moved: the take compares
    assert d._aux_bounds_changed(rows) == {7}
    n1 = len(calls)
    assert n1 == len(rows["bounds"])                                        # filled once for this generation
    assert d._aux_bounds_changed(rows) == {7} and d._aux_bounds_changed(dict(rows, bounds={0: 16, 7: 16})) == {7}
    assert len(calls) == n1                                                 # mutant "slot_bound per layer live" -> red
    d._aux_snapshot()
    assert len(calls) == n1                                                 # the hand-over's snapshot reads the same cache


def test_the_take_bound_compare_cost_over_48_layers_is_documented():
    """documented, not bounded hard (review 1184e470b: ~107 us with a slot_bound call per touched layer at 48 layers)"""
    import time

    d = N._aux_driver()
    move = _bounded(d)
    rows = _rows48(d, 16)
    move(7, 12)
    t0 = time.perf_counter()
    d._aux_bounds_changed(rows)                                             # cold: the first ask of this generation fills the array
    cold = (time.perf_counter() - t0) * 1e6
    n = 300
    t1 = time.perf_counter()
    for _ in range(n):
        d._aux_bounds_changed(rows)
    warm = (time.perf_counter() - t1) / n * 1e6
    print(f"BOUNDS_US layers=48 cold={cold:.1f} warm={warm:.1f}")
    assert warm < cold or warm < 50.0
