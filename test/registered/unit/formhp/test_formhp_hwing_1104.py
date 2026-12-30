# SPDX-License-Identifier: Apache-2.0
"""formhp-hwing-1104 v2 (plan v8 D1-d, package W H-W1; review sc-hw1-1104): the spare ring of each (layer, card) keeps what the
FLIP commits land there. Target = max(seed, ceil(EWMA)+1), ceiling RING_ADAPT_MAX (6); one EWMA per (layer, destination card),
stepped by every committed flip pair job (0 samples for the pairs it did not touch); ring jobs, non-flip commits and CPU
destinations do not count. A pair exchange keeps a card's spare count, so the ring never gets a home back -- the price is
bounded: extra spares above the seed <= RING_EXTRA_BUDGET per card (stale ones included), raises bundled into one ring job at
most every RING_GROW_EVERY counted pair commits, a seed shortfall refills at once. The w-ring verdict is HARM when the
refusals drop while the cold share rises. 230br: no_spare = 99.2 % of the mailbox refusals. CPU only."""

from __future__ import annotations

import inspect
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SWITCH = "FLLIPER_FORMHP_SWAP_RING_ADAPT"


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    return monkeypatch


# ------------------------------------------------------------------ target
def test_ring_target_adaptive_ceils_with_one_margin_and_clamps(env):
    assert sc._ring_adapt_on() is True            # default ON
    assert sc._ring_target(4.0, 2) == 5           # ceil(4)+1 -- the boundary margin
    assert sc._ring_target(3.3, 2) == 5           # ceil(3.3)=4, +1 -- floor+1 or ceil alone would say 4
    assert sc._ring_target(0.5, 2) == 2           # never below the seed
    assert sc._ring_target(20.0, 2) == sc.RING_ADAPT_MAX == 6  # ceiling holds (no hoarding of the card)
    assert sc._ring_target(None, 2) == 2
    assert sc._ring_target(float("nan"), 2) == 2
    assert sc._ring_target(9.0, 0) == 0           # ring off by settings stays off


def test_ring_target_off_switch_keeps_the_seed(env):
    env.setenv(SWITCH, "0")
    assert sc._ring_adapt_on() is False
    assert sc._ring_target(9.0, 2) == 2


# ------------------------------------------------------------------ EWMA per (layer, card)
def _mv(l, e, dt):
    return (l, e, TIER_CPU, 0, dt, 0)


def test_track_counts_each_layer_and_card_on_its_own():
    drv = types.SimpleNamespace()
    moves = [_mv(0, 3, TIER_PEER1), _mv(0, 4, TIER_PEER1), _mv(0, 5, TIER_PEER1), _mv(0, 6, TIER_PEER1),
             _mv(0, 8, TIER_HOST), _mv(0, 9, TIER_HOST), _mv(0, 10, TIER_HOST),
             (1, 2, TIER_HOST, 3, TIER_CPU, 9)]   # a vacated home (dst CPU) is no arrival
    sc._ring_track_arrivals(drv, types.SimpleNamespace(ring=False, flip=True, moves=moves))
    assert drv._ring_ewma == {(0, TIER_PEER1): 4.0, (0, TIER_HOST): 3.0}


def test_track_steps_every_known_pair_and_decays_the_untouched():
    drv = types.SimpleNamespace(_ring_ewma={(0, TIER_PEER1): 4.0, (5, TIER_HOST): 0.001})
    sc._ring_track_arrivals(drv, types.SimpleNamespace(ring=False, flip=True, moves=[_mv(1, 2, TIER_HOST), _mv(1, 3, TIER_HOST)]))
    assert drv._ring_ewma[(0, TIER_PEER1)] == 3.0      # 4 + 0.25 * (0 - 4): a commit that landed nothing there
    assert drv._ring_ewma[(1, TIER_HOST)] == 2.0       # first sample = the count
    assert (5, TIER_HOST) not in drv._ring_ewma         # below 1e-3 after the step: dropped


def test_ring_jobs_non_flip_commits_and_empty_commits_do_not_step():
    drv = types.SimpleNamespace(_ring_ewma={(0, TIER_PEER1): 4.0})
    sc._ring_track_arrivals(drv, types.SimpleNamespace(ring=True, flip=True, moves=[(0, 1, TIER_PEER1, 2, TIER_CPU, 7)]))
    assert drv._ring_ewma == {(0, TIER_PEER1): 4.0}    # a ring job only vacates homes
    # review SOLL: a non-flip commit lands by permutation, not into spares -- uncensored, it would lift a pair to the ceiling
    sc._ring_track_arrivals(drv, types.SimpleNamespace(ring=False, flip=False, moves=[_mv(0, 200 + i, TIER_HOST) for i in range(30)]))
    assert drv._ring_ewma == {(0, TIER_PEER1): 4.0}
    assert getattr(drv, "_ring_pairs_since", 0) == 0
    d2 = types.SimpleNamespace()
    sc._ring_track_arrivals(d2, types.SimpleNamespace(ring=False, flip=True, moves=[]))
    assert getattr(d2, "_ring_ewma", None) is None
    assert d2._ring_pairs_since == 1                    # a counted flip commit advances the growth throttle


def test_commit_finish_counts_in_its_own_move_loop():
    # the counts are built in _commit_finish's existing loop over the moves (review SOLL), not in a log-line builder
    src = inspect.getsource(sc.CascadeSwapDriver._commit_finish)
    assert "_ring_track_arrivals(self, job, ring_n)" in src
    assert "if int(m[4]) != TIER_CPU:" in src   # a vacated home (dst CPU) is no arrival here either
    assert "ring_n[(int(m[0]), int(m[4]))]" in src
    assert "_ring_track_arrivals" not in inspect.getsource(sc.CascadeSwapDriver._path_line)


def test_given_counts_are_used_as_they_are():
    drv = types.SimpleNamespace()
    sc._ring_track_arrivals(drv, types.SimpleNamespace(ring=False, flip=True, moves=[]), {(3, TIER_PEER2): 5})
    assert drv._ring_ewma == {(3, TIER_PEER2): 5.0}


# ------------------------------------------------------------------ the ring itself
L, E = 3, 12


def _driver(ewma, have):
    """3 layers x 12 experts; every expert has a home on host / peer1 / peer2 by e % 3; spares from ``have``."""
    tier_of = np.array([[e % 3 for e in range(E)] for _ in range(L)], np.int32)
    slot_of = np.array([[e // 3 for e in range(E)] for _ in range(L)], np.int32)
    heat = np.array([[float(e) for e in range(E)] for _ in range(L)])   # expert id = heat: coldest first
    rows = {"n": 0}

    def cpu_row_for(l, e, taken):
        rows["n"] += 1
        return 100 + rows["n"], False

    return types.SimpleNamespace(
        settings=types.SimpleNamespace(ring_slots=2),
        executor=types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tier_of, slot_of=slot_of), heat=heat,
                                       cfg=types.SimpleNamespace(pinned={})),
        seat_of_tier={TIER_PEER1: 1, TIER_PEER2: 2},
        _ring_ewma=ewma,
        _spare_counts=lambda tier: np.asarray(have[tier], np.int64),
        _cpu_row_for=cpu_row_for,
    )


def _per_pair(moves):
    out = {}
    for l, _e, st, _sa, dt, _da in moves:
        assert dt == TIER_CPU
        out[(l, st)] = out.get((l, st), 0) + 1
    return out


def test_only_the_saturated_pair_grows(env):
    have = {TIER_HOST: [2, 2, 2], TIER_PEER1: [2, 2, 2], TIER_PEER2: [2, 2, 2]}   # every ring complete at seed 2
    drv = _driver({(1, TIER_PEER1): 2.0, (0, TIER_HOST): 0.4}, have)
    moves = sc.CascadeSwapDriver._ring_moves(drv, lambda seat: True)
    # (1, peer1) filled its ring (EWMA 2 = seed): target 3 -> one more spare, its COLDEST expert; nothing else moves
    assert _per_pair(moves) == {(1, TIER_PEER1): 1}
    assert [m[1] for m in moves] == [1]           # expert 1 = coldest on peer1 (e % 3 == 1)


def test_targets_cap_at_the_ceiling_and_count_existing_spares(env):
    have = {TIER_HOST: [2, 2, 2], TIER_PEER1: [2, 2, 2], TIER_PEER2: [2, 2, 2]}
    drv = _driver({(2, TIER_HOST): 50.0}, have)   # target 6 -> 4 more
    moves = sc.CascadeSwapDriver._ring_moves(drv, lambda seat: True)
    assert _per_pair(moves) == {(2, TIER_HOST): 4}
    have[TIER_HOST][2] = 6
    assert sc.CascadeSwapDriver._ring_moves(_driver({(2, TIER_HOST): 50.0}, have), lambda seat: True) == []


def test_the_card_budget_bounds_the_homes_kept_empty(env, monkeypatch):
    # review MUSS-1: the ring never gets a home back -- the extra spares of ONE card (summed over its layers, stale ones
    # included) stay within RING_EXTRA_BUDGET; the largest targets are served first; another card has its own budget
    monkeypatch.setattr(sc, "RING_EXTRA_BUDGET", 3)
    have = {TIER_HOST: [2, 2, 2], TIER_PEER1: [2, 2, 2], TIER_PEER2: [2, 2, 2]}
    drv = _driver({(0, TIER_HOST): 2.0, (1, TIER_HOST): 50.0, (2, TIER_HOST): 50.0, (0, TIER_PEER1): 2.0}, have)
    got = _per_pair(sc.CascadeSwapDriver._ring_moves(drv, lambda seat: True))
    assert got == {(1, TIER_HOST): 3, (0, TIER_PEER1): 1}      # (1, host) target 6 first: 3 of its 4, budget gone for (2,) and (0,)
    have = {TIER_HOST: [5, 1, 2], TIER_PEER1: [2, 2, 2], TIER_PEER2: [2, 2, 2]}   # 3 stale extras on layer 0 fill the budget
    got = _per_pair(sc.CascadeSwapDriver._ring_moves(_driver({(2, TIER_HOST): 50.0}, have), lambda seat: True))
    assert got == {(1, TIER_HOST): 1}                          # only the seed shortfall of layer 1


def test_raises_wait_for_the_throttle_but_a_seed_shortfall_does_not(env):
    have = {TIER_HOST: [2, 1, 2], TIER_PEER1: [2, 2, 2], TIER_PEER2: [2, 2, 2]}
    drv = _driver({(0, TIER_HOST): 50.0}, have)
    drv._ring_pairs_since = sc.RING_GROW_EVERY - 1
    assert _per_pair(sc.CascadeSwapDriver._ring_moves(drv, lambda seat: True)) == {(1, TIER_HOST): 1}
    assert drv._ring_last_grew is False
    drv._ring_pairs_since = sc.RING_GROW_EVERY
    assert _per_pair(sc.CascadeSwapDriver._ring_moves(drv, lambda seat: True)) == {(0, TIER_HOST): 4, (1, TIER_HOST): 1}
    assert drv._ring_last_grew is True


def test_a_launched_growth_ring_restarts_the_throttle(env):
    have = {TIER_HOST: [2, 2, 2], TIER_PEER1: [2, 2, 2], TIER_PEER2: [2, 2, 2]}
    drv = _driver({(0, TIER_HOST): 50.0}, have)
    launched = []
    drv.next_job, drv.ticks, drv._idle = 7, 0, False
    drv.settings.idle_push = False
    drv._launch = launched.append
    drv._ring_moves = types.MethodType(sc.CascadeSwapDriver._ring_moves, drv)
    drv._ring_pairs_since = sc.RING_GROW_EVERY
    caps, used = {"down": 99, "up": 99, "bdown": 0, "bup": 0}, {1: dict.fromkeys(("down", "up", "bdown", "bup"), 0),
                                                                2: dict.fromkeys(("down", "up", "bdown", "bup"), 0)}
    assert sc.CascadeSwapDriver._plan_ring(drv, caps, used) is True
    assert launched and launched[0].ring and drv._ring_pairs_since == 0


def test_a_saturated_pair_stops_at_the_ceiling_and_the_budget(env):
    # the review's ratchet repro, v2: arrivals censored by the spares, ring moves vacate homes, throttle as _plan_ring runs it
    have = {TIER_HOST: [2, 2, 2], TIER_PEER1: [2, 2, 2], TIER_PEER2: [2, 2, 2]}
    drv = _driver({}, have)
    drv._ring_ewma = None
    for _ in range(300):
        for l in range(L):
            sc._ring_track_arrivals(drv, types.SimpleNamespace(ring=False, flip=True, moves=[
                _mv(l, 200 + i, TIER_HOST) for i in range(have[TIER_HOST][l])]))
        moves = sc.CascadeSwapDriver._ring_moves(drv, lambda seat: True)
        for ml, _e, st, _sa, _dt, _da in moves:
            have[st][ml] += 1
        if moves and drv._ring_last_grew:
            drv._ring_pairs_since = 0
    assert max(have[TIER_HOST]) <= sc.RING_ADAPT_MAX
    assert sum(h - 2 for h in have[TIER_HOST]) <= sc.RING_EXTRA_BUDGET
    assert have[TIER_PEER1] == [2, 2, 2]


def test_spare_counts_leave_out_the_fill_gates_locked_5090_slots(monkeypatch):
    # review 2.6: nanfix's _spares rule mirrored -- a locked fill slot is no spare for the admission or the ring either
    fake = types.SimpleNamespace(host_places_barred=lambda l: frozenset({1}) if l == 0 else frozenset())
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kv_elastic", fake)
    tier_of = np.array([[TIER_HOST, TIER_CPU, TIER_CPU], [TIER_HOST, TIER_CPU, TIER_CPU]], np.int32)
    slot_of = np.array([[0, -1, -1], [0, -1, -1]], np.int32)
    drv = types.SimpleNamespace(executor=types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tier_of, slot_of=slot_of)),
                                _slotq={}, _lent_tier_code=lambda: 9)   # (no expert of this table is lent)
    got = sc.CascadeSwapDriver._spare_counts(drv, TIER_HOST, cap=np.array([3, 3], np.int64))
    assert got.tolist() == [1, 2]                  # layer 0: slot 0 held, slot 1 locked, slot 2 spare
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_kv_elastic", types.SimpleNamespace())
    assert sc.CascadeSwapDriver._spare_counts(drv, TIER_HOST, cap=np.array([3, 3], np.int64)).tolist() == [2, 2]


def test_switch_off_is_the_flat_seed(env):
    env.setenv(SWITCH, "0")
    have = {TIER_HOST: [2, 2, 2], TIER_PEER1: [2, 1, 2], TIER_PEER2: [2, 2, 2]}
    drv = _driver({(1, TIER_PEER1): 9.0, (0, TIER_HOST): 9.0}, have)
    assert _per_pair(sc.CascadeSwapDriver._ring_moves(drv, lambda seat: True)) == {(1, TIER_PEER1): 1}


def test_the_mailbox_still_bounds_the_3080_items(env):
    have = {TIER_HOST: [2, 2, 2], TIER_PEER1: [2, 2, 2], TIER_PEER2: [2, 2, 2]}
    drv = _driver({(0, TIER_PEER1): 6.0}, have)   # target 7 -> 5 wanted
    budget = {"n": 2}

    def admit(seat):
        if budget["n"] <= 0:
            return False
        budget["n"] -= 1
        return True

    assert _per_pair(sc.CascadeSwapDriver._ring_moves(drv, admit)) == {(0, TIER_PEER1): 2}


# ------------------------------------------------------------------ FEATURE-EFFECT w-ring
def test_w_ring_window_carries_rate_price_and_verdict(env):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    have = {TIER_HOST: [4, 2, 2], TIER_PEER1: [2, 3, 2], TIER_PEER2: [2, 2, 2]}
    drv = types.SimpleNamespace(skips={"no_spare": 0}, totals={"host_peer": 0}, executor=None,
                                settings=types.SimpleNamespace(ring_slots=2), flip_totals={"ring_moves": 10, "ring_jobs": 2},
                                seat_of_tier={TIER_PEER1: 1, TIER_PEER2: 2},
                                _spare_counts=lambda tier: np.asarray(have[tier], np.int64),
                                _ring_ewma={(0, TIER_HOST): 8.0, (1, TIER_PEER1): 0.5})
    drv._cold_win = [0.5]
    sc._gap_effect_components(drv, 60.0)          # first window: baseline only
    drv.skips["no_spare"] = 120
    drv.totals["host_peer"] = 60
    drv._cold_win = [0.01, 0.012]
    sc._gap_effect_components(drv, 60.0)
    drv.flip_totals.update(ring_moves=17, ring_jobs=3)
    drv.skips["no_spare"] = 240
    drv._cold_win = [0.014]
    sc._gap_effect_components(drv, 60.0)
    f = fe.register("w-ring", "-", 0.0, None)     # idempotent register: returns the helper's record
    assert f.samples.get("metric", []) == [120.0, 120.0]
    assert f.samples.get("cold_share", []) == [0.01, 0.012, 0.014]   # the same window's cold shares (not the baseline one)
    assert f.samples.get("ring_target_max", []) == [6.0, 6.0]   # ceil(8)+1 capped at 6
    assert f.samples.get("ring_pairs_raised", []) == [1.0, 1.0]
    assert f.samples.get("homes_extra", []) == [3.0, 3.0]        # (4-2) + (3-2): homes the ring keeps empty
    assert f.samples.get("ring_moves", []) == [7.0]
    assert f.samples.get("ring_jobs", []) == [1.0]
    assert float(f.hyp.target) == sc.RING_NS_REF == 3332.0
    assert sc._ring_effect_verdict(f, 60.0)[0] == "OK"
    f.samples["cold_share"] = [0.03, 0.04]        # review MUSS-2: fewer refusals bought with cold experts
    assert sc._ring_effect_verdict(f, 60.0)[0] == "HARM"
    f.clear()
    f.samples["metric"] = [3400.0]                # above the -50 % reference of 230br's p50 6664
    assert sc._ring_effect_verdict(f, 60.0)[0] == "IMPL_GAP"
