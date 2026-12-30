# SPDX-License-Identifier: Apache-2.0
"""formhp-backheat-1110 L1a: the room's 'back' job by HEAT, not by the lend ledger.

7xc3c: the lent-first return (``return_moves``: the coldest host residents of the lend, hottest of THEM first) spent 65 % of the cascade's job time on room traffic
(66 653 back moves in 20 min, almost none a hit) and left 309 placement pairs/min against 2 176 in the warm-up. Pinned (CPU only):
  * ONE ranking: lent experts and refill candidates by heat x price, global over the layers (``back_by_heat_moves``); the hottest take the free rows;
  * a lent expert that ranks below the free rows / has no heat STAYS on its V100 and moves from ``room_lent`` to ``ring_parked`` (never on the CPU): after that the
    room is no longer 'due' (mutants: the lent-first order -> red; no hand-over lent -> parked -> ``_room_due`` stays True -> red);
  * a lent expert that only met an exhausted lane budget stays lent (no verdict on its heat);
  * the take's trim replays the rows in the order of the moves (a hot refill ahead of a lent expert keeps its row);
  * a full V100 is named: LEND-NOCPU ``reason`` -> physics, the room hold's ``AT_PHYSICS``;
  * FEATURE-EFFECT ``back-by-heat`` (lent_returned / lent_parked / refill_hot, heat sums, correction rate, cover_live of FORMHP-RESIDENCY);
  * the switch ``FLLIPER_FORMHP_BACK_BY_HEAT`` is ON by default; 0 = the old order.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import inspect
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_ringback_1108 as RB  # noqa: E402
from test_formhp_ringback_1108 import CAPS, _clean, _commit, _world  # noqa: E402,F401  (_clean: the autouse fixture of the ring-back tests)
from flliper.srt import formhp_residency as RES  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

T4 = RB.T4
EMPTY = sc._EMPTY_MAP


@pytest.fixture(autouse=True)
def _bh_clean(monkeypatch):
    monkeypatch.delenv(sc.BACK_BY_HEAT_ENV, raising=False)
    for k in list(sc.BACK_HEAT):
        sc.BACK_HEAT[k] = 0
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    RES.LAST.clear()
    yield
    sc._AUX_TL.snap = None
    sc._AUX_TL.lent_park = None


# ---------------------------------------------------------------------------------------------------------------- the pure ranking
def _tables():
    """layer 0: host slots 0-3 hold experts 0-3, T4 holds 8, 9; experts 12-15 on the CPU tier"""
    from flliper.srt.layers.moe.formhp_swaps import TierTables

    L, E = 1, 16
    tier = np.full((L, E), TIER_CPU, np.uint8)
    slot = np.full((L, E), -1, np.int16)
    row = np.full((L, E), -1, np.int32)
    for e in range(4):
        tier[0, e], slot[0, e] = TIER_HOST, e
    for e in (8, 9, 10, 11):
        tier[0, e], slot[0, e] = T4, e - 8
    for i, e in enumerate(range(12, E)):
        row[0, e] = i
    return TierTables(tier, slot, row)


def test_one_ranking_the_hottest_win_whether_lent_or_parked_and_the_cold_lent_are_parked():
    t = _tables()
    heat = np.zeros((1, 16))
    # lent (on T4 now): e10 heat 5, e11 heat 0 (cold), e8 heat 2; parked on T4: e9 heat 9; three free rows, ring keeps none
    heat[0, [10, 11, 8, 9]] = [5.0, 0.0, 2.0, 9.0]
    lent = {(0, 10): T4, (0, 11): T4, (0, 8): T4}
    parked = {(0, 9): T4}
    moves, park = sc.back_by_heat_moves(t.tier_of, t.slot_of, t.cpu_row, heat, {0: [4, 5, 6]}, [0], parked, lent, {T4: 8}, 0)
    assert [m[1] for m in moves] == [9, 10, 8], moves                  # heat 9 (a park) ahead of heat 5 and 2 (lent): ONE list, no precedence for the ledger
    assert [m[4] for m in moves] == [TIER_HOST] * 3                    # every move is a 5090 row, never the CPU
    assert park == [(0, 11)]                                           # the cold lent expert (no heat) is not returned: it stays, as a park


def test_lent_experts_below_the_free_rows_are_parked_not_moved_and_the_quota_holds_the_v100_homes():
    t = _tables()
    heat = np.zeros((1, 16))
    heat[0, [8, 10, 11, 9]] = [1.0, 2.0, 3.0, 4.0]
    lent = {(0, 8): T4, (0, 10): T4, (0, 11): T4}
    # two rows, keep 1, quota min(2, 3 lent) = 2: the hot park (e9) and the hottest lent (e11) take the two quota rows (rows[0] each); e10, e8 find no quota left
    moves, park = sc.back_by_heat_moves(t.tier_of, t.slot_of, t.cpu_row, heat, {0: [4, 5]}, [1], {(0, 9): T4}, lent, {T4: 8}, 0)
    assert [(m[1], m[5]) for m in moves] == [(9, 4), (11, 5)], moves
    assert park == [(0, 8), (0, 10)]
    # one row (<= the target): the quota is 1 -- a V100 source still takes it (the homes a return frees never fall below the old lent-first order), the hotter park wins
    moves, park = sc.back_by_heat_moves(t.tier_of, t.slot_of, t.cpu_row, heat, {0: [4]}, [1], {(0, 9): T4}, lent, {T4: 8}, 0)
    assert [(m[1], m[5]) for m in moves] == [(9, 4)] and park == [(0, 8), (0, 10), (0, 11)]


def test_v100_quota_a_hot_cpu_expert_never_takes_a_row_the_lent_experts_need():
    """review A1: rows [4, 5, 6], keep 1, two lent experts: quota 2, so a 3080 / CPU source needs len(rows) > keep + quota = 3 -> not taken; both lent return (the old
    order's two V100 homes), the ring target keeps its one row. MUTANT 'Quote weg' (the CPU condition back to len(rows) > keep) takes the CPU expert too -> red."""
    t = _tables()
    heat = np.zeros((1, 16))
    heat[0, [10, 11, 14]] = [1.0, 1.0, 20.0]
    lent = {(0, 10): T4, (0, 11): T4}

    def run(fn=sc.back_by_heat_moves):
        return fn(t.tier_of, t.slot_of, t.cpu_row, heat, {0: [4, 5, 6]}, [1], EMPTY, lent, {T4: 8}, 5)

    def check(fn=sc.back_by_heat_moves):
        moves, park = run(fn)
        assert sorted(m[1] for m in moves) == [10, 11] and park == [], moves        # the lent experts, no CPU expert
        assert 3 - len(moves) >= min(1, 3 - 2)                                       # free rows left >= min(keep, rows - lent): the ring target (A2 ii)

    check()
    # one more free row: the CPU expert takes the row above keep + quota
    moves, _ = sc.back_by_heat_moves(t.tier_of, t.slot_of, t.cpu_row, heat, {0: [4, 5, 6, 7]}, [1], EMPTY, lent, {T4: 8}, 5)
    assert sorted(m[1] for m in moves) == [10, 11, 14]
    src = inspect.getsource(sc._bbh_pass)
    needle, needle2 = "if len(r) <= kp(l) + ql:", "len(rows[l]) > kp(l) + quota.get(l, 0), room_tiers)"
    assert src.count(needle) == 1 and src.count(needle2) == 1
    ns = dict(sc.__dict__)
    exec(compile(src.replace(needle, "if len(r) <= kp(l):").replace(needle2, "len(rows[l]) > kp(l), room_tiers)"), "mutant_quota.py", "exec"), ns)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sc, "_bbh_pass", ns["_bbh_pass"])
        with pytest.raises(AssertionError):
            check()


def test_a_quota_left_over_is_filled_by_the_remaining_lent_experts_the_old_behaviour_is_the_floor():
    t = _tables()
    heat = np.zeros((1, 16))                                             # all cold: nothing ranks (neg >= 0) ...
    lent = {(0, 10): T4, (0, 11): T4}
    moves, park = sc.back_by_heat_moves(t.tier_of, t.slot_of, t.cpu_row, heat, {0: [4, 5]}, [0], EMPTY, lent, {T4: 8}, 0)
    assert sorted(m[1] for m in moves) == [10, 11] and park == []        # ... the quota brings both lent experts home: the V100 homes of the old order
    heat[0, 11] = 3.0
    moves, park = sc.back_by_heat_moves(t.tier_of, t.slot_of, t.cpu_row, heat, {0: [4]}, [0], EMPTY, lent, {T4: 8}, 0)
    assert [m[1] for m in moves] == [11] and park == [(0, 10)]           # one row: the hotter one


def test_a_hot_v100_resident_is_a_one_way_candidate_and_frees_a_v100_home():
    """review A1b: 2 cold lent experts, 2 free rows, a V100 resident with heat 9 -> the resident comes up, ONE lent expert is parked, the V100 homes freed are the
    same two as in the old order (quota)."""
    t = _tables()
    heat = np.zeros((1, 16))
    heat[0, 8] = 9.0                                                      # a plain resident of T4 (not lent, not parked)
    heat[0, [10, 11]] = [0.5, 0.2]
    lent = {(0, 10): T4, (0, 11): T4}
    moves, park = sc.back_by_heat_moves(t.tier_of, t.slot_of, t.cpu_row, heat, {0: [4, 5]}, [0], EMPTY, lent, {T4: 8}, 0, room_tiers=(T4,))
    assert [m[1] for m in moves] == [8, 10] and park == [(0, 11)], (moves, park)
    assert all(int(m[2]) == T4 for m in moves)                             # three V100 sources: two homes freed ... 
    assert len(moves) == 2                                                 # ... exactly the old order's two
    moves, _ = sc.back_by_heat_moves(t.tier_of, t.slot_of, t.cpu_row, heat, {0: [4, 5]}, [0], EMPTY, lent, {T4: 8}, 0)   # default (refill_moves unchanged): no resident candidates
    assert sorted(m[1] for m in moves) == [10, 11]


def test_park_inversions_are_zero_for_a_sound_ranking_and_reported_in_stats():
    """review A3: ``stats['park_inversions']`` = parked lent experts out-scoring the least hot NON-lent move of their layer. The ranking cannot produce one (it is the
    detector of a ranking error); here the sound cases read 0 and the key is always present (the FEATURE-EFFECT verdict tests feed the counter itself)."""
    t = _tables()
    heat = np.zeros((1, 16))
    heat[0, [10, 11, 14]] = [5.0, 0.0, 1.0]
    lent = {(0, 10): T4, (0, 11): T4}
    for rows in ([4, 5, 6], [4]):
        st = {}
        sc.back_by_heat_moves(t.tier_of, t.slot_of, t.cpu_row, heat, {0: rows}, [0], EMPTY, lent, {T4: 8}, 5, stats=st)
        assert st["park_inversions"] == 0
    st = {}
    sc.back_by_heat_moves(t.tier_of, t.slot_of, t.cpu_row, None, {0: [4]}, [0], EMPTY, lent, {T4: 8}, 5, stats=st)
    assert st == {"park_inversions": 0}


def test_lent_experts_of_a_layer_without_a_free_row_stay_lent_not_parked():
    """review H1"""
    t = _tables()
    heat = np.zeros((1, 16))
    heat[0, 10] = 3.0
    moves, park = sc.back_by_heat_moves(t.tier_of, t.slot_of, t.cpu_row, heat, {}, [0], EMPTY, {(0, 10): T4, (0, 11): T4}, {T4: 8}, 0)
    assert moves == [] and park == []


# ---------------------------------------------------------------------------------------------------------------- the driver
def _lent_world(back=None):
    """layer 0: host experts 2, 3 resident, rows 0, 1 free (the lend victims 0, 1 sit on T4 slots 2, 3: cold, heat 0); the hot parks e8, e9 on T4 (heat 8, 9)"""
    d, room, launched = _world(ring_slots=0, host_rows=4)
    tt = d.executor.tables
    for e, sl in ((0, 2), (1, 3)):
        tt.tier_of[0][e], tt.slot_of[0][e] = T4, sl
    d.executor.heat[0, 0] = d.executor.heat[0, 1] = 0.0
    d.executor.heat[0, 8:10] = [8.0, 9.0]
    d.room_lent = {(0, 0): T4, (0, 1): T4}
    d.ring_parked = types.MappingProxyType({(0, 8): T4, (0, 9): T4})
    return d, launched


def _scenario(monkeypatch=None, fn=None):
    if fn is not None:   # a mutant of the pure ranking, patched for THIS run only
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(sc, "_bbh_pass", fn)
            return _scenario()
    d, launched = _lent_world()
    assert sc.CascadeSwapDriver._room_due_compute(d) is True                  # before: a lent set that is due (the guard that the due check works in this harness)
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    back = launched[-1]
    assert back.room == "back"
    assert sorted(m[1] for m in back.moves) == [8, 9], back.moves              # the two hot parks take the two rows, not the cold lend victims
    assert all(int(m[4]) == TIER_HOST for m in back.moves)                     # nothing goes to the CPU
    assert d.room_lent == {} and set(d.ring_parked) >= {(0, 0), (0, 1)}       # the cold victims left the ledger: parks on their V100
    tt = d.executor.tables
    assert int(tt.tier_of[0][0]) == T4 and int(tt.tier_of[0][1]) == T4         # ... and are still there (no move, no CPU)
    _commit(d, back)
    assert int(tt.tier_of[0][8]) == TIER_HOST and int(tt.tier_of[0][9]) == TIER_HOST
    assert sc.CascadeSwapDriver._room_due_compute(d) is False                  # nothing lent any more: the room is no longer due (no endless back plans)
    assert set(d.ring_parked) == {(0, 0), (0, 1)}
    return d, launched


def test_cold_lent_victims_stay_on_the_v100_as_parks_and_the_hot_ones_come_up():
    d, launched = _scenario()
    assert sc.BACK_HEAT["lent_parked"] == 2 and sc.BACK_HEAT["lent_returned"] == 0 and sc.BACK_HEAT["refill_hot"] == 2
    assert sc.BACK_HEAT["heat_back"] == 17.0                                   # e8 + e9
    # the next return plans nothing: the parked victims are cold, there is nothing hot left
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is False


def test_the_old_order_with_the_switch_off_returns_the_cold_lent_first(monkeypatch):
    monkeypatch.setenv(sc.BACK_BY_HEAT_ENV, "0")
    d, launched = _lent_world()
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    assert sorted(m[1] for m in launched[-1].moves) == [0, 1]                  # lent first: the cold victims take both rows (the 7xc3c ping-pong)
    assert set(d.room_lent) == {(0, 0), (0, 1)}


def test_a_parked_victim_that_turns_hot_competes_at_the_next_return():
    d, launched = _scenario()
    tt = d.executor.tables
    tt.tier_of[0][2], tt.slot_of[0][2], tt.cpu_row[0][2] = TIER_CPU, -1, 5     # a host row frees up (expert 2 left for the CPU tier)
    d.executor.heat[0, 1] = 50.0                                               # the parked victim got hot
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is True
    mv = launched[-1].moves
    assert launched[-1].room == "back" and [m[1] for m in mv] == [1] and int(mv[0][4]) == TIER_HOST, mv    # it takes the row by its own heat


# ---------------------------------------------------------------------------------------------------------------- the plan thread's form
def test_the_plan_thread_carries_the_park_set_in_the_result_and_the_scheduler_thread_applies_it_once():
    d, launched = _lent_world()
    sc._AUX_TL.snap = {"ring_parked": d.ring_parked, "lent": dict(d.room_lent)}
    sc._AUX_TL.lent_park = None
    got = sc.CascadeSwapDriver._plan_room_v100(d, CAPS, None, False, {}, dict(d.room_lent))
    assert got is not None and got[1] == "back" and sorted(m[1] for m in got[0]) == [8, 9]
    assert d.room_lent == {(0, 0): T4, (0, 1): T4} and not launched          # the plan thread wrote no driver state ...
    assert sc._AUX_TL.lent_park == (frozenset({(0, 0), (0, 1)}), 0)           # ... the park set (+ the inversion count) travels with the result (fx['lent_park'])
    sc._AUX_TL.snap = None
    assert sc.CascadeSwapDriver._lent_park_apply(d, sc._AUX_TL.lent_park[0]) == 2
    assert d.room_lent == {} and {(0, 0), (0, 1)} <= set(d.ring_parked)
    assert sc.CascadeSwapDriver._lent_park_apply(d, [(0, 0), (0, 1)]) == 0   # idempotent: nothing lent any more


def test_aux_compute_publishes_the_park_set_in_fx_and_aux_step_applies_it_once_per_result():
    src = inspect.getsource(sc.CascadeSwapDriver._aux_compute)
    assert 'fx["lent_park"] = getattr(_AUX_TL, "lent_park", None)' in src and "_AUX_TL.lent_park = None" in src
    st = inspect.getsource(sc.CascadeSwapDriver._aux_step)
    assert '_lp_pub' in st and "_lent_park_book" in st and "_lp_pending" in st


# ---------------------------------------------------------------------------------------------------------------- the take's trim
def test_the_trim_replays_the_rows_and_the_quota_in_the_order_of_the_moves():
    """rows [3, 4, 5], keep 1, one lent expert (quota 1), a hot CPU expert and a hot V100 park: the plan is [CPU expert (above keep + quota), park (the quota row)]; the
    take replays it unchanged; a risen target cuts the CPU move and keeps the V100 one (inside the quota)."""
    d, room, launched = _world(ring_slots=1, host_rows=6)
    tt = d.executor.tables
    d.room_lent = {(0, 3): T4}                                                  # one lent expert (heat 3) on T4 slot 3 ...
    tt.tier_of[0][3], tt.slot_of[0][3] = T4, 3
    d.ring_parked = types.MappingProxyType({(0, 9): T4})                       # ... one hot park (heat 9) ...
    d.executor.heat[0, 14] = 14.0                                              # ... a hot CPU expert
    d.executor.heat[0, 9] = 9.0
    got = sc.CascadeSwapDriver._plan_room_v100(d, {"down": 8, "up": 8, "bdown": 0, "bup": 0}, None, False, {}, dict(d.room_lent))
    assert [(m[1], m[5]) for m in got[0]] == [(14, 4), (9, 3)], got            # CPU expert on rows[keep]; the park on the quota row rows[0]; the lent e3 is displaced
    assert sc.CascadeSwapDriver._ring_back_take_trim(d, got) is got            # unchanged target: nothing is cut
    d.settings.ring_slots = 3                                                   # the target rose: the CPU move needs rows - target - quota > 0 -> cut; the V100 move stays
    cut = sc.CascadeSwapDriver._ring_back_take_trim(d, got)
    assert cut is not None and [m[1] for m in cut[0]] == [9] and sc.RING_BACK["take_trim"] == 1


# ---------------------------------------------------------------------------------------------------------------- mutants
def test_mutant_lent_first_order_is_caught(monkeypatch):
    """MUTANT 'Leihbuch zuerst': the ranking sorted with the lent experts ahead of the hot ones -> the cold victims take the rows -> the scenario goes red."""
    src = inspect.getsource(sc._bbh_pass)
    needle = "    items.sort()\n"
    assert src.count(needle) == 1
    mutant = src.replace(needle, "    items.sort(key=lambda it: ((it[2], it[3]) not in lent_live, it))\n")
    ns = dict(sc.__dict__)
    exec(compile(mutant, "mutant_back_by_heat.py", "exec"), ns)
    with pytest.raises(AssertionError):
        _scenario(monkeypatch, ns["_bbh_pass"])
    _scenario()                                                                # the real function passes the same scenario


def test_mutant_no_hand_over_lent_to_parked_is_caught(monkeypatch):
    """MUTANT 'Uebergabe lent -> parked weggelassen': the park list is dropped -> the cold victims stay in room_lent -> the room stays due -> red."""
    src = inspect.getsource(sc._bbh_pass)
    needle = "    return moves, park, frozenset(rejected)\n"
    assert src.count(needle) == 1
    ns = dict(sc.__dict__)
    exec(compile(src.replace(needle, "    return moves, [], frozenset(rejected)\n"), "mutant_back_by_heat.py", "exec"), ns)
    with pytest.raises(AssertionError):
        _scenario(monkeypatch, ns["_bbh_pass"])


# ---------------------------------------------------------------------------------------------------------------- full V100 is named
def test_a_full_v100_without_any_park_is_named_physics():
    """naming test only (review A2): a V100 whose homes are all taken by lent experts / residents -- NOT by L1a parks (the quota keeps those from piling up, see the
    cycles test) -- is 'physics': LEND-NOCPU ``reason`` and the room hold's ``AT_PHYSICS``."""
    from flliper.srt import formhp_lend_victims as lv

    d, launched = _lent_world()
    tt = d.executor.tables
    for e, sl in ((12, 0), (13, 1)):                                            # the V100's two other homes of layer 0 are taken; layer 1 has none to give
        tt.tier_of[0][e], tt.slot_of[0][e] = T4, sl
    d._caps[(1, T4)] = 2
    free = sum(d.partner_free_homes_by_layer().values())
    assert free == 0, d.partner_free_homes_by_layer()
    topo = {"external": True, "lane": True, "room": True, "static": (), "off": ""}
    kind, text = lv.reason(free, topo, why="room", cpu=3)
    assert kind == "physics" and "full" in text
    vr.reset_for_tests()
    vr.STATS["hold_cpu"] = 3
    line = vr.hold_end_line(open_lent=len(d.room_lent), spares_left=free)
    assert "verdict=AT_PHYSICS" in line and "still_out=2" in line


def _cycles(monkeypatch, bh):
    """three cycles lend -> return -> lend on layer 0 (host_rows 5: three free rows after a lend of two), hot candidates ONLY on the 3080s and the CPU tier (heat 14, 15
    on CPU experts; 3080 experts hot) plus two hot V100 residents: returns the free V100 homes after every return, the CPU victims and the order of the job kinds."""
    monkeypatch.setenv(sc.BACK_BY_HEAT_ENV, "1" if bh else "0")
    d, room, launched = _world(ring_slots=0, host_rows=5)
    d.executor.heat[0, 12:] = [14.0, 15.0, 16.0, 17.0]
    d.executor.heat[0, 4:8] = [6.0, 7.0, 3.0, 2.0]
    d.executor.heat[0, 8:10] = [8.0, 9.0]
    victims = {"v": {}}
    d.room_victims = lambda: victims["v"]
    caps = {"down": 8, "up": 8, "bdown": 0, "bup": 0}
    free_after, cpu_victims, kinds = [], 0, []
    for cyc in range(3):
        victims["v"] = {0: [2, 3]} if cyc % 2 == 0 else {0: [0, 1]}
        placed = sc.CascadeSwapDriver._plan_room_v100(d, caps) is True and launched[-1].room in ("out", "ladder")   # 7xc5b: formhp-opferkette-1110 -- with the 3080s full the chain plans a "ladder" job (a displaced 3080 expert goes to the V100)
        if placed:
            cpu_victims += sum(1 for m in launched[-1].moves if int(m[4]) == TIER_CPU)
            kinds.append("out")
            _commit(d, launched[-1])
        else:
            cpu_victims += 2    # no V100 home free for the two victims: in the real system they go to the CPU tier ('physics' / a defect, named by LEND-NOCPU)
            kinds.append("cpu")
        victims["v"] = {}
        for _ in range(3):      # the return (+ the rest of a lent set the budget / the rows left over), as the room would plan it
            if sc.CascadeSwapDriver._plan_room_v100(d, caps) is not True or launched[-1].room != "back":
                break
            cpu_victims += sum(1 for m in launched[-1].moves if int(m[4]) == TIER_CPU)
            kinds.append("back")
            _commit(d, launched[-1])
        free_after.append(sum(d.partner_free_homes_by_layer().values()))
    return free_after, cpu_victims, kinds


def test_cycles_lend_return_lend_keep_the_v100_homes_of_the_old_order_and_never_send_a_victim_to_the_cpu(monkeypatch):
    """review A1 / A2 (i): hot candidates stand only on the 3080s / the CPU tier (and two V100 residents); after every return the V100 has at least as many free homes as
    with FLLIPER_FORMHP_BACK_BY_HEAT=0, no victim goes to the CPU, and the next lend finds its places (not 'physics')."""
    from flliper.srt import formhp_lend_victims as lv

    new, cpu_new, kinds = _cycles(monkeypatch, True)
    old, cpu_old, _k = _cycles(monkeypatch, False)
    print("cycles: free V100 homes after each return new=%s old=%s" % (new, old))
    assert all(a >= b for a, b in zip(new, old)), (new, old)
    assert cpu_new == 0 and cpu_old == 0 and kinds.count("out") == 3 and "cpu" not in kinds
    assert all(n > 0 for n in new)
    topo = {"external": True, "lane": True, "room": True, "static": (), "off": ""}
    assert lv.reason(min(new), topo, why="room", cpu=2)[0] != "physics"


def test_mutant_quota_removed_breaks_the_cycles(monkeypatch):
    """MUTANT 'Quote weg' (review A2 iii): a 3080 / CPU source needs only len(rows) > keep -> the hot CPU experts take the rows the lent experts need, the V100 homes after
    a return fall below the old order -> red."""
    src = inspect.getsource(sc._bbh_pass)
    needle = "if len(r) <= kp(l) + ql:"
    assert src.count(needle) == 1
    # (the CPU candidates are also only generated above keep + quota: the mutant needs that gate open too)
    needle2 = "len(rows[l]) > kp(l) + quota.get(l, 0), room_tiers)"
    assert src.count(needle2) == 1
    ns2 = dict(sc.__dict__)
    exec(compile(src.replace(needle, "if len(r) <= kp(l):").replace(needle2, "len(rows[l]) > kp(l), room_tiers)"), "mutant_quota2.py", "exec"), ns2)

    def run():
        new, _c, _k = _cycles(monkeypatch, True)
        old, _c2, _k2 = _cycles(monkeypatch, False)
        print("mutant-run: new=%s old=%s cpu_victims=%s" % (new, old, _c))
        assert all(a >= b for a, b in zip(new, old)), (new, old)
        assert _c == 0, ("victims without a V100 home", _c)

    run()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sc, "_bbh_pass", ns2["_bbh_pass"])
        with pytest.raises(AssertionError) as ei:
            run()
        print("mutant-quota red because:", str(ei.value)[:200])


# ---------------------------------------------------------------------------------------------------------------- 7xc4d ping-pong: back <-> ring-park
def _pp_world(lent_heat):
    """layer 0, ring seed 2: host experts e0..e3 (heat e0=5, e1=6), the lend victims e2, e3 on T4 (heat ``lent_heat``), the host's free rows are exactly the ring's two
    (the KV took the rest); nothing else is hot. Returns (driver, launched list, run-one-cycle function)."""
    d, room, launched = _world(ring_slots=2, host_rows=4)
    d.add_spare_slots(T4, [4, 4])                  # the V100's reserve: free homes above its own ring target (7xc4d: the parks went to v100=6 / partner=7)
    tt = d.executor.tables
    for e, sl in ((2, 2), (3, 3)):
        tt.tier_of[0][e], tt.slot_of[0][e] = T4, sl
    d.executor.heat[0, 0:4] = [5.0, 6.0, lent_heat, lent_heat]
    d.room_lent = {(0, 2): T4, (0, 3): T4}
    d.ring_parked = types.MappingProxyType({})
    d._idle = False
    caps = {"down": 8, "up": 8, "bdown": 0, "bup": 0}

    def cycle():
        """one back -> ring-park round as the cascade plans them; -> (back moves, park moves) -- each committed"""
        n_back = n_park = 0
        n0 = len(launched)
        if sc.CascadeSwapDriver._plan_room_v100(d, caps) is True and getattr(launched[-1], "room", None) == "back":
            n_back = len(launched[-1].moves)
            _commit(d, launched[-1])
        used = {s_: dict.fromkeys(caps, 0) for s_ in d.seat_of_tier.values()}
        if sc.CascadeSwapDriver._plan_ring(d, caps, used) is True and getattr(launched[-1], "room", None) is None:
            n_park = sum(1 for m in launched[-1].moves if int(m[0]) == 0 and int(m[2]) == TIER_HOST)   # (layer 1 / the 3080s have their own ring deficits in this table: not the subject)
            _commit(d, launched[-1])
        return n_back, n_park

    return d, launched, cycle


def test_pingpong_cold_victims_are_not_returned_just_to_be_parked_again(monkeypatch):
    """7xc4d: room-back 13 / ring-park 13 every second. The condition that makes both true: the back job takes host rows BELOW the ring target (the layer is then short
    of spares) and the returned expert is among the coldest host experts, which the ring parks onto the V100 homes the return has just freed. With the ring floor the
    cold victims stay parked: 0 moves in the first AND the second cycle, the placement does not change."""
    d, launched, cycle = _pp_world(0.0)
    tier0 = np.asarray(d.executor.tables.tier_of)[0][:4].copy()      # the host's experts and the victims (the 3080s have their own ring deficits in this table)
    assert cycle() == (0, 0) and cycle() == (0, 0)
    assert np.array_equal(np.asarray(d.executor.tables.tier_of)[0][:4], tier0)            # nothing moved in layer 0, in both cycles
    assert d.room_lent == {} and {(0, 2), (0, 3)} <= set(d.ring_parked)               # the cold victims are parks on their V100 now (the room is no longer due)
    assert sc.CascadeSwapDriver._room_due_compute(d) is False


def test_pingpong_the_old_order_returns_and_parks_the_same_experts(monkeypatch):
    """the cause, documented: with the switch off the cold victims come back (2 moves) and the ring parks the same two (2 moves) -- the placement is the one before."""
    monkeypatch.setenv(sc.BACK_BY_HEAT_ENV, "0")
    d, launched, cycle = _pp_world(0.0)
    tier0 = np.asarray(d.executor.tables.tier_of)[0][:4].copy()      # the host's experts and the victims (the 3080s have their own ring deficits in this table)
    assert cycle() == (2, 2)
    assert np.array_equal(np.asarray(d.executor.tables.tier_of)[0][:4], tier0)            # 4 moves, no net change in layer 0: the ping-pong


def test_pingpong_a_hot_return_is_an_exchange_and_the_second_cycle_is_quiet():
    """victims hotter than the host's coldest: they ARE returned (below the target) -- the ring then parks the colder host experts, the host holds more heat, and the
    second cycle has nothing left to do."""
    d, launched, cycle = _pp_world(9.0)
    assert cycle() == (2, 2)
    tt = d.executor.tables
    assert int(tt.tier_of[0][2]) == TIER_HOST and int(tt.tier_of[0][3]) == TIER_HOST   # the hot victims came home
    assert int(tt.tier_of[0][0]) != TIER_HOST and int(tt.tier_of[0][1]) != TIER_HOST   # the ring parked the two COLDER experts (heat 5, 6)
    assert cycle() == (0, 0)


def test_mutant_ring_floor_removed_is_caught():
    """MUTANT 'Sperre weg': the ring-floor test always true -> the cold victims are returned and the ring parks them again -> the first cycle is (2, 2) -> red."""
    src = inspect.getsource(sc._bbh_pass)
    needle = "        if r_len - 1 >= kp(l):\n            return True\n"
    assert src.count(needle) == 1
    ns = dict(sc.__dict__)
    exec(compile(src.replace(needle, "        return True\n"), "mutant_floor.py", "exec"), ns)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sc, "_bbh_pass", ns["_bbh_pass"])
        d, launched, cycle = _pp_world(0.0)
        with pytest.raises(AssertionError):
            assert cycle() == (0, 0)


# ---------------------------------------------------------------------------------------------------------------- review A4: the park set books when the job starts
def test_a_park_set_is_booked_only_after_the_job_started(monkeypatch):
    """launch path: a refused launch (BuildRefusedError -> False) books nothing; a started job books the park set."""
    d, launched = _lent_world()
    monkeypatch.setattr(sc.CascadeSwapDriver, "_launch_moves", lambda self, moves, kind, extra=None: False)
    assert sc.CascadeSwapDriver._plan_room_v100(d, CAPS) is False
    assert set(d.room_lent) == {(0, 0), (0, 1)} and set(d.ring_parked) == {(0, 8), (0, 9)}      # nothing booked
    monkeypatch.undo()
    d2, launched2 = _lent_world()
    assert sc.CascadeSwapDriver._plan_room_v100(d2, CAPS) is True
    assert d2.room_lent == {} and {(0, 0), (0, 1)} <= set(d2.ring_parked)


def _aux_driver(res_room, fx):
    d, launched = _lent_world()
    KEY = ("k",)
    d._aux_key = lambda: KEY
    d._us_note = lambda *a, **k: None
    d._aux = {"fut": None, "res": (KEY, True, res_room, None, fx), "flip": True}
    return d


def test_aux_take_of_a_result_with_moves_books_nothing_and_a_result_without_moves_books_at_once():
    lp = (frozenset({(0, 0), (0, 1)}), 0)
    d = _aux_driver(([(0, 8, T4, 0, TIER_HOST, 0)], "back"), {"lent_park": lp})
    out = d._aux_step()
    assert out is not None and out[1] is not None
    assert set(d.room_lent) == {(0, 0), (0, 1)} and d._lp_pending == lp                       # moves: pending until the job starts
    d2 = _aux_driver(None, {"lent_park": lp})
    out = d2._aux_step()
    assert out is not None and out[1] is None
    assert d2.room_lent == {} and {(0, 0), (0, 1)} <= set(d2.ring_parked)                     # no moves: nothing to wait for
    assert d2._aux_step() is not None and sc.BACK_HEAT["lent_parked"] == 2                    # ... and ONCE per result


def test_plan_body_books_the_pending_set_only_after_a_successful_launch_of_a_back_job():
    src = inspect.getsource(sc.CascadeSwapDriver._plan_body)
    i = src.index("CascadeSwapDriver._launch_moves(self, aux_room[0], aux_room[1])")
    j = src.index("_lent_park_book(_lpp)")
    k = src.index("self._lp_pending = None")
    assert i < j < k and '_lpp and aux_room[1] == "back"' in src                                # after the launch, back jobs only; dropped when no job started


# ---------------------------------------------------------------------------------------------------------------- the instrument
def test_feature_effect_back_by_heat_names_the_benefit_and_the_verdict():
    from flliper.srt import feature_effect as fe

    sc._bh_count("lent_returned", 4)
    sc._bh_count("lent_parked", 6)
    sc._bh_count("refill_hot", 20)
    sc._bh_count("heat_back", 90.0)
    sc._bh_count("heat_parked", 3.0)
    RES.LAST.update({"cover_live_p50_pct": 88.0, "rel_win": 0.9})
    f = fe._FEATURES[sc.BACK_HEAT_FE]
    line = fe.line_for(f, 60.0)
    for key in ("name=back-by-heat", "lent_returned=4", "lent_parked=6", "refill_hot=20", "corr_moves_per_min=24.0", "refill_hot_per_min=20.0",
                "heat_back=90.0", "heat_parked=3.0", "cover_live_p50_pct=88.0", "rel_win=0.90", "verdict=OK"):
        assert key in line, (key, line)
    # many cold parks against few hot returns are NO gap: the heat sums are only reported (review A3) ...
    f.counters["heat_parked"] = 500.0
    f.counters["lent_parked"] = 100.0
    line = fe.line_for(f, 60.0)
    assert "verdict=OK" in line and "park_inversions=0" in line and "heat_parked=500.0" in line
    # ... a ranking inversion is
    sc._bh_count("park_inversions", 2)
    line = fe.line_for(f, 60.0)
    assert "verdict=IMPL_GAP" in line and "park_inversions=2" in line
    # nothing parked and no hot refill: the ranking changed nothing
    f.counters.update(lent_parked=0, refill_hot=0, heat_parked=0.0, park_inversions=0)
    assert "verdict=NO_EFFECT" in fe.line_for(f, 60.0)


def test_the_commit_of_a_back_job_books_returned_and_hot_with_the_heat():
    d, launched = _scenario()
    assert sc.BACK_HEAT["jobs"] == 1 and sc.BACK_HEAT["refill_hot"] == 2
    from flliper.srt import feature_effect as fe

    assert sc.BACK_HEAT_FE in fe._FEATURES and fe._FEATURES[sc.BACK_HEAT_FE].counters["lent_parked"] == 2


def test_the_switch_is_registered_default_on_and_named_in_the_on_line(caplog):
    import logging

    from flliper.srt.environ import envs

    assert bool(envs.FLLIPER_FORMHP_BACK_BY_HEAT.get()) is True and sc._back_by_heat_on() is True
    caplog.set_level(logging.INFO)
    sc.BACK_HEAT["said"] = 0
    d, launched = _lent_world()
    sc.CascadeSwapDriver._plan_room_v100(d, CAPS)
    assert any("FORMHP-BACK-BY-HEAT ON:" in m.getMessage() and "FLLIPER_FORMHP_BACK_BY_HEAT=0" in m.getMessage() for m in caplog.records)


def test_no_new_scheduler_hook_nothing_in_the_round_path():
    """the park hand-over and the counters ride the existing plan result / commit: no new call site in the round path, no thread, no timer."""
    import ast

    src = inspect.getsource(sc)
    tree = ast.parse(src)
    users = set()
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        for n in ast.walk(fn):
            nm = n.attr if isinstance(n, ast.Attribute) else (n.id if isinstance(n, ast.Name) else "")
            if nm in ("_lent_park_apply", "_lent_park_book", "_back_by_heat_plan", "back_by_heat_moves"):
                users.add(fn.name)
    assert users <= {"_aux_step", "_plan_body", "_plan_room_v100", "_back_by_heat_plan", "back_by_heat_moves", "_lent_park_apply", "_lent_park_book"}, users
    for banned in ("counts_all", "observe_rows", "on_round", "tick_deferred", "poll"):
        assert banned not in users
    body = inspect.getsource(sc.back_by_heat_moves) + inspect.getsource(sc.CascadeSwapDriver._back_by_heat_plan) + inspect.getsource(sc.CascadeSwapDriver._lent_park_apply)
    assert "sleep(" not in body and "Timer(" not in body and "Thread(" not in body


# ------------------------------------------------------------------------------------------------------------------------------- formhp-peertier-1110 review A1
def test_a_3080_tier_in_both_room_tiers_and_peer_caps_gives_each_expert_one_row_only():
    """the review's probe: room_tiers = (3080 tier,) AND the same tier in peer_caps listed every hot 3080 resident twice (two 5090 rows for one expert, peer_caps taken twice)"""
    T1 = 1
    L, E = 1, 16
    tier = np.full((L, E), TIER_CPU, np.uint8)
    slot = np.full((L, E), -1, np.int16)
    row = np.full((L, E), -1, np.int32)
    for e in range(4):
        tier[0, e], slot[0, e] = TIER_HOST, e
    for e in (4, 5, 6):
        tier[0, e], slot[0, e] = T1, e - 4
    for i, e in enumerate(range(12, E)):
        row[0, e] = i
    heat = np.zeros((L, E))
    heat[0, [4, 5, 6]] = [100.0, 60.0, 30.0]
    for room in ((), (T1,)):
        moves, _park = sc.back_by_heat_moves(tier, slot, row, heat, {0: [4, 5, 6]}, [0], {}, {}, {T4: 8}, 0, peer_caps={T1: 8}, room_tiers=room)
        keys = [(m[0], m[1]) for m in moves]
        assert keys and len(keys) == len(set(keys)), (room, moves)                      # one (layer, expert) once
        assert len({(m[0], m[4], m[5]) for m in moves}) == len(moves)                    # and every 5090 row once
    a, _ = sc.back_by_heat_moves(tier, slot, row, heat, {0: [4, 5, 6]}, [0], {}, {}, {T4: 8}, 0, peer_caps={T1: 8}, room_tiers=())
    b, _ = sc.back_by_heat_moves(tier, slot, row, heat, {0: [4, 5, 6]}, [0], {}, {}, {T4: 8}, 0, peer_caps={T1: 8}, room_tiers=(T1,))
    assert a == b                                                                         # room_tiers cannot change what peer_caps already says


def test_the_driver_never_hands_the_3080_tiers_to_the_room_tiers_of_the_back_plan():
    src = inspect.getsource(sc.CascadeSwapDriver._back_by_heat_plan)
    assert "room_tiers_3080" not in src and "room_tiers=tuple(int(x) for x in tiers)" in src
    assert "t3080" not in inspect.getsource(sc.CascadeSwapDriver._back_by_heat_plan)
