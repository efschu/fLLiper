# SPDX-License-Identifier: Apache-2.0
"""formhp-tierinv-1110: heat inversions, refusals by reason and applied moves PER CARD
BOUNDARY (5090|3080, 3080|v100a, v100a|v100b, peer|cpu) -- ``formhp_tier_inv`` and its hooks in ``formhp_swap_cascade``. CPU only.

Pinned: the inversion counts of a synthetic layout with KNOWN inversions on every boundary (exact, and against a brute-force reference on random worlds);
the agreement with ``tier_inversions_all`` where the two measure the same pairs; the boundary a refusal / move is attributed to; the take loop's
refusal book (its sum IS ``gated["mailbox"]``, per reason, under a hand-over view merged at the take); the FEATURE-EFFECT line and ``tier_inv=`` of
FORMHP-SWAP-SUMMARY. Mutant: "boundary v100a|v100b not counted" turns the exact check red.
"""

from __future__ import annotations

import logging
import os
import time

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_tier_inv as ti
from flliper.srt.layers.moe.expert_heat_migration import tier_class_table

T4, T5 = 4, 5
B = ti.BOUNDARIES
TC4 = tier_class_table(4)  # host, 3080a, 3080b, cpu, v100a (4), v100b (5)

# -------------------------------------------------------------------------------------------------------- the synthetic layout
# 8 experts per layer: columns = tier of the expert; rows = layers. Heat chosen so every boundary has KNOWN inversions (a hot expert on the slower side
# above the coldest expert of the faster side):
#   layer 0: host (10, 8) min 8 | 3080 (9, 3): 9 > 8 = 1 | v100a (5) vs 3080 min 3: 1 | v100b (7) vs v100a 5: 1 | cpu (6, 1) vs partners' min 3: 6 = 1
#   layer 1: host (10, 10)      | 3080 (11, 12): 2         | v100a (20) vs 11: 1       | v100b (1) vs 20: 0      | cpu (30, 2) vs partners' min 1: both = 2
#   layer 2: host (9, 9)        | 3080 (5, 6): 0           | v100a (4) vs 5: 0         | v100b (4.5) vs 4: 1     | cpu (0, 0): 0
TIERS = np.array([[0, 0, 1, 2, T4, T5, 3, 3]] * 3)
HEAT = np.array([[10, 8, 9, 3, 5, 7, 6, 1],
                 [10, 10, 11, 12, 20, 1, 30, 2],
                 [9, 9, 5, 6, 4, 4.5, 0, 0]], dtype=np.float64)
EXPECT_RAW = {"5090|3080": 3, "3080|v100a": 2, "v100a|v100b": 2, "peer|cpu": 3}


def _check_hand_counts(res):
    """The exact check: every boundary's raw count is the hand-counted one (a boundary missing from ``res`` fails it)."""
    assert {b: res[b][0] for b in EXPECT_RAW} == EXPECT_RAW


def test_known_inversions_per_boundary_are_counted_exactly():
    res = ti.inversions_by_boundary(HEAT, TIERS, TC4)
    _check_hand_counts(res)
    assert all(sig == 0 for _r, sig in res.values())  # no decay -> no significance


def test_mutant_boundary_v100a_v100b_not_counted_is_red():
    mutant = ti.inversions_by_boundary(HEAT, TIERS, TC4, boundaries=(0, 1, 3))  # the mutant: the boundary index 2 (v100a|v100b) dropped
    assert "v100a|v100b" not in mutant
    with pytest.raises(KeyError):  # ... and the exact check cannot even read its figure
        _check_hand_counts(mutant)
    wrong = dict(ti.inversions_by_boundary(HEAT, TIERS, TC4))
    wrong["v100a|v100b"] = (0, 0)  # a mutant that counts it as zero is wrong by exactly the two hand-counted pairs
    with pytest.raises(AssertionError):
        _check_hand_counts(wrong)


def test_two_v100s_of_one_speed_have_no_order_between_them():
    one, two = tier_class_table(4, (), ranks=(0, 0, 1, 1)), tier_class_table(4, (), ranks=(0, 0, 1, 2))
    assert ti.one_v100(one) and not ti.one_v100(two) and not ti.one_v100(TC4)       # TC4: the table of a boot without link rates -- it says nothing about the two
    assert not ti.one_v100(tier_class_table(4, (3,), ranks=(0, 0, 1, 0)))           # one of them takes no part
    _check_hand_counts(ti.inversions_by_boundary(HEAT, TIERS, two))
    res = ti.inversions_by_boundary(HEAT, TIERS, one)
    assert res["v100a|v100b"] == (0, 0)
    assert res["3080|v100a"][0] == 3                                                # both are the slower side now: 5 and 7 over 3, 20 over 11
    assert (res["5090|3080"][0], res["peer|cpu"][0]) == (EXPECT_RAW["5090|3080"], EXPECT_RAW["peer|cpu"])


def test_moves_and_refusals_between_two_v100s_of_one_speed_cross_no_boundary():
    class Ex:
        pass

    ex = Ex()
    moves = [(0, 1, T4, 0, T5, 0), (0, 2, T4, 1, 3, 0), (0, 3, 0, 0, T5, 1)]        # V100 to V100, V100 to the CPU, 5090 to the second V100
    ti.count_plan(ex, HEAT, TIERS, tier_class_table(4, (), ranks=(0, 0, 1, 2)), 0.9)
    book = ti.book_of(ex)
    book.add_moves(moves)
    book.refused[(T4, T5, "lane")] = 4
    assert book.moved_by_boundary() == [1, 1, 3, 1] and book.refused_by_boundary()[2] == {"lane": 4}
    ti.count_plan(ex, HEAT, TIERS, tier_class_table(4, (), ranks=(0, 0, 1, 1)), 0.9)
    assert book.moved_by_boundary() == [1, 1, 0, 1] and book.refused_by_boundary() == [{}, {}, {}, {}]


def test_the_noise_gap_decides_sig():
    # layer 0: 9 vs the 5090's coldest 8 is inside one Poisson sd (sqrt(17 / 1.9) ~ 2.99); the CPU's 6 vs 3 (layer 0) and 30 vs 1 (layer 1) are beyond it, its 2 vs 1 is not
    res = ti.inversions_by_boundary(HEAT, TIERS, TC4, decay=0.9)
    assert res == _reference(HEAT, TIERS, TC4, 0.9)
    assert res["peer|cpu"] == (3, 2) and res["5090|3080"][1] < res["5090|3080"][0]


def _reference(U, T, tc, decay):
    """A brute-force reference written from the definition (loops, no numpy broadcasting)."""
    pos = {0: 0, 1: 1, 2: 1, 3: 4, 4: 2, 5: 3}
    sides = [((0,), 1), ((1,), 2), ((2,), 3), ((1, 2, 3), 4)]
    out = {}
    for name, (hi, lo) in zip(B, sides):
        raw = sig = 0
        for l in range(U.shape[0]):
            h = [U[l, e] for e in range(U.shape[1]) if int(tc[int(T[l, e])]) != 3 and pos.get(int(T[l, e]), -1) in hi]
            w = [U[l, e] for e in range(U.shape[1]) if int(tc[int(T[l, e])]) != 3 and pos.get(int(T[l, e]), -1) == lo]
            if not h or not w:
                continue
            m = min(h)
            for x in w:
                if x > m:
                    raw += 1
                    if decay is not None and (x - m) > np.sqrt(max(x + m, 0.0) / (1.0 + decay)):
                        sig += 1
        out[name] = (raw, sig)
    return out


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("decay", [None, 0.5, 0.97])
def test_equals_the_brute_force_reference_on_random_worlds(seed, decay):
    rng = np.random.default_rng(seed)
    L, E = 5, 40
    T = rng.choice([0, 1, 2, 3, T4, T5], size=(L, E))
    U = np.round(rng.gamma(0.7, 5.0, size=(L, E)), 1)
    assert ti.inversions_by_boundary(U, T, TC4, decay) == _reference(U, T, TC4, decay)


@pytest.mark.parametrize("seed", range(4))
def test_peer_cpu_and_5090_3080_are_the_two_class_pairs_of_tier_inversions_all(seed):
    """Without V100s the two measures count the same pairs: 5090|3080 + peer|cpu = the instrument's raw / sig."""
    rng = np.random.default_rng(100 + seed)
    T = rng.choice([0, 1, 2, 3], size=(6, 30))
    U = np.round(rng.gamma(0.7, 5.0, size=(6, 30)), 1)
    res = ti.inversions_by_boundary(U, T, tier_class_table(2), 0.9)
    raw, sig = sc.tier_inversions_all(U, T, tier_class_table(2), 0.9)
    assert res["5090|3080"][0] + res["peer|cpu"][0] == raw
    assert res["5090|3080"][1] + res["peer|cpu"][1] == sig
    assert res["3080|v100a"] == (0, 0) and res["v100a|v100b"] == (0, 0)


def test_a_static_partner_is_outside_every_boundary():
    tc = tier_class_table(4, static_seats=(2, 3))  # both V100s static: never a candidate, no inversion counted against them
    res = ti.inversions_by_boundary(HEAT, TIERS, tc)
    assert res["3080|v100a"] == (0, 0) and res["v100a|v100b"] == (0, 0)
    ref = ti.inversions_by_boundary(HEAT, np.where(np.isin(TIERS, (T4, T5)), 3, TIERS), tc)  # their experts count as nobody's: take them out of the layout
    assert res["5090|3080"] == ref["5090|3080"]
    raw, _sig = sc.tier_inversions_all(HEAT, TIERS, tc)
    assert res["5090|3080"][0] + res["peer|cpu"][0] == raw


# -------------------------------------------------------------------------------------------------------- attribution
@pytest.mark.parametrize("pf,df,want", [
    (0, 1, (0,)), (1, 0, (0,)), (0, 2, (0,)), (1, 2, ()),              # the 5090 <-> a 3080; two 3080s: no boundary
    (1, T4, (1,)), (2, T4, (1,)), (T4, T5, (2,)), (T5, 3, (3,)),       # adjacent positions
    (0, T4, (0, 1)), (0, T5, (0, 1, 2)), (0, 3, (0, 1, 2, 3)),         # skipped positions cross every boundary between
    (1, 3, (1, 2, 3)), (T4, 3, (2, 3)), (3, 0, (0, 1, 2, 3)),
    (6, 0, (0, 1, 2)), (255, 0, ()), (0, -1, ()),                      # a further partner seat counts as v100b; a code that is no tier at all: no boundary
])
def test_a_move_crosses_every_boundary_between_its_two_tiers(pf, df, want):
    assert ti.crossed(pf, df) == want


def test_book_counts_refusals_and_moves_per_boundary_exactly():
    bk = ti.TierInv()
    bk.merge_refused({(T4, 0, "no_spare"): 5, (T4, 0, "lane"): 2, (T5, T4, "lane"): 7, (3, 1, "route"): 1, (1, 2, "lane"): 4})
    bk.merge_refused({(T4, 0, "no_spare"): 1})
    ref = bk.refused_by_boundary()
    # 5090 <-> v100a crosses 5090|3080 and 3080|v100a; v100b <-> v100a only v100a|v100b; cpu <-> 3080a crosses 3080|v100a, v100a|v100b, peer|cpu; 3080a <-> 3080b none
    assert ref[0] == {"no_spare": 6, "lane": 2}
    assert ref[1] == {"no_spare": 6, "lane": 2, "route": 1}
    assert ref[2] == {"lane": 7, "route": 1}
    assert ref[3] == {"route": 1}
    assert bk.refused_total() == 5 + 2 + 7 + 1 + 4 + 1   # the cumulative total counts every refusal once, boundaries or not
    bk.add_moves([(0, 1, 3, 0, 0, 0), (0, 2, 0, 0, T4, 0), (1, 3, T4, 0, T5, 0), (1, 4, 1, 0, 2, 0)])   # cpu>host, host>v100a, v100a>v100b, 3080a>3080b
    assert bk.moved_by_boundary() == [2, 2, 2, 1]
    bk.now = {b: (i + 1, i) for i, b in enumerate(B)}
    assert bk.summary_text() == ("[5090|3080;inv=1/0;ref{no_spare:6,lane:2};mv=2]"
                                 "[3080|v100a;inv=2/1;ref{no_spare:6,lane:2,route:1};mv=2]"
                                 "[v100a|v100b;inv=3/2;ref{lane:7,route:1};mv=2]"
                                 "[peer|cpu;inv=4/3;ref{route:1};mv=1]")


# -------------------------------------------------------------------------------------------------------- the take loop
from test_formhp_v100_bpfix_1106 import SCENARIOS, _driver, _plan, _world  # noqa: E402


def _stub_admit(refuse_if, why):
    """An admission that refuses the exchanges ``refuse_if(pf, df)`` names, with the reason ``why(pf, df)`` -- the contract of the real one (``admit.why`` box)."""
    box = [None]

    def admit(prog):
        pf, df = int(prog.swap.promote_from), int(prog.swap.demote_from)
        if refuse_if(pf, df):
            box[0] = why(pf, df)
            return False
        return True

    admit.why = box
    return admit


def test_the_take_loop_books_every_refusal_with_its_tiers_and_reason():
    ex = _world("full_v100_hot")
    admit = _stub_admit(lambda pf, df: T4 in (pf, df), lambda pf, df: "no_spare")
    ex.plan_programs(admit)
    bk = ti.book_of(ex)
    assert bk.refused, "the V100 candidates must have been refused"
    assert ex.gated["mailbox"] == bk.refused_total()                       # every counted refusal is booked once (the invariant)
    assert all(T4 in (pf, df) and why == "no_spare" for (pf, df, why) in bk.refused)
    ref = bk.refused_by_boundary()
    assert ref[2] == {} or set(ref[2]) == {"no_spare"}                     # only no_spare appears anywhere
    n_all = bk.refused_total()
    # every refused exchange touches v100a, so it crosses 3080|v100a or v100a|v100b -- or both (the 5090 or the CPU on the far side): never neither
    assert sum(ref[1].values()) + sum(ref[2].values()) >= n_all
    assert all(v >= 0 for r in ref for v in r.values())


def test_a_refusal_with_no_reason_box_is_a_mailbox_refusal():
    ex = _world("full_v100_hot")

    def admit(prog):
        return not (int(prog.swap.demote_from) == T5 or int(prog.swap.promote_from) == T5)   # a plain callable: no ``why`` attribute

    ex.plan_programs(admit)
    bk = ti.book_of(ex)
    assert bk.refused and {w for (_a, _b, w) in bk.refused} == {"mailbox"}
    assert ex.gated["mailbox"] == bk.refused_total()


def test_the_real_admission_books_lane_refusals_and_its_sum_is_gated_mailbox():
    for name in ("small_lanes_ladder_hold", "full_v100_hot", "small_flip"):
        res, ex, d = _plan(name)
        bk = ti.book_of(ex)
        assert ex.gated.get("mailbox", 0) == bk.refused_total(), name
        assert {w for (_a, _b, w) in bk.refused} <= set(ti.WHY_ORDER), name
    res, ex, d = _plan("small_lanes_ladder_hold")
    bk = ti.book_of(ex)
    assert bk.refused_total() > 0, "the small lanes must refuse"
    assert {w for (_a, _b, w) in bk.refused} == {"lane"}   # the pair form without external caps shortage: the lanes are what is full
    # the plan also counted this plan's inversions per boundary (the plan thread's event)
    assert set(bk.now) == set(B) and all(r >= s >= 0 for r, s in bk.now.values())


def test_the_real_admission_books_no_spare_when_the_v100_layer_has_no_free_home():
    name = "full_v100_hot"
    ex = _world(name)
    d = _driver(name, ex)
    d._caps = {k: 0 for k in d._caps}   # no free local slot of a V100 tier in any layer (the physics of the V100 arena, directlane-1107)
    res = sc.CascadeSwapDriver._plan_compute(d, False)
    bk = ti.book_of(ex)
    assert bk.refused_total() > 0
    assert ex.gated["mailbox"] == bk.refused_total()
    assert d.skips.get("no_spare", 0) > 0
    assert any(why == "no_spare" for (_a, _b, why) in bk.refused)
    assert sum(n for (_a, _b, why), n in bk.refused.items() if why == "no_spare") == d.skips["no_spare"]   # the admission's own counter, attributed 1:1


def test_under_a_handover_view_the_refusals_wait_in_the_view_until_the_take_merges_them():
    ex = _world("full_v100_hot")
    admit = _stub_admit(lambda pf, df: T4 in (pf, df), lambda pf, df: "lane")
    view = ex.plan_prologue(urgent=False, peers_only=False, unbounded=False)
    sc._PLAN_TL.view = view
    try:
        ex.plan_programs(admit)
    finally:
        sc._PLAN_TL.view = None
    bk = ti.book_of(ex)
    assert view["tinv_ref"] and not bk.refused            # the plan thread booked into its private dict
    n_view = sum(view["tinv_ref"].values())
    assert n_view == view["gated"]["mailbox"]
    ex.plan_merge(view)                                    # the take (scheduler thread)
    assert sum(bk.refused.values()) == n_view
    assert bk.refused == view["tinv_ref"]


def test_the_plan_is_the_same_with_the_instrument_off(monkeypatch):
    on = _plan("full_v100_hot")
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_INV", "0")
    off = _plan("full_v100_hot")
    from test_formhp_v100_bpfix_1106 import _digest

    assert _digest(*on) == _digest(*off)
    assert not ti.book_of(off[1]).refused and not ti.book_of(off[1]).now   # nothing booked with the switch off


# -------------------------------------------------------------------------------------------------------- FEATURE-EFFECT + SUMMARY
@pytest.fixture
def _fe(monkeypatch):
    from flliper.srt import feature_effect as fe

    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    fe.tick()
    yield fe, t
    fe.reset_for_tests()


def _line(fe, t):
    t["now"] += fe.window_s() + 1.0
    lines = [ln for ln in fe.tick() if f"name={ti.FE_NAME} " in ln]
    assert len(lines) == 1, lines
    return lines[0]


def test_feature_effect_line_carries_every_boundary_exactly(_fe):
    fe, t = _fe
    ti.register_fe(fe)
    ex = type("Ex", (), {})()
    bk = ti.book_of(ex)
    bk.merge_refused({(T4, 0, "no_spare"): 5, (T4, 0, "lane"): 2, (T5, T4, "lane"): 7})
    bk.add_moves([(0, 1, 3, 0, 0, 0), (0, 2, 0, 0, T4, 0)])
    ti.count_plan(ex, HEAT, TIERS, TC4, None)       # two plans on the same snapshot
    ti.count_plan(ex, HEAT, TIERS, TC4, None)
    ti.window_effect(ex, 60.0)
    ln = _line(fe, t)
    assert "metric=inv_pairs_sum" in ln and "verdict=INFO" in ln and "plans=2" in ln, ln
    assert "inv_pairs[5090|3080]=last:3,p90:3,max:3" in ln and "inv_pairs[3080|v100a]=last:2,p90:2,max:2" in ln, ln
    assert "inv_pairs[v100a|v100b]=last:2,p90:2,max:2" in ln and "inv_pairs[peer|cpu]=last:3,p90:3,max:3" in ln, ln
    assert "refused[5090|3080]={no_spare:5,lane:2}" in ln, ln
    assert "refused[3080|v100a]={no_spare:5,lane:2}" in ln, ln
    assert "refused[v100a|v100b]={lane:7}" in ln and "refused[peer|cpu]={}" in ln, ln
    assert "moved[5090|3080]=2 " in ln and "moved[3080|v100a]=2 " in ln and "moved[v100a|v100b]=1 " in ln and "moved[peer|cpu]=1 " in ln, ln
    # the head's figures are the sum over the boundaries: 3 + 2 + 2 + 3 = 10
    assert " p50=10.0 p90=10.0 max=10.0 n=2 " in ln, ln


def test_feature_effect_counts_the_window_not_the_boot(_fe):
    fe, t = _fe
    ex = type("Ex", (), {})()
    bk = ti.book_of(ex)
    bk.merge_refused({(T4, 0, "lane"): 3})
    ti.count_plan(ex, HEAT, TIERS, TC4, None)
    ti.window_effect(ex, 60.0)
    _line(fe, t)                                          # window 1 closed
    bk.merge_refused({(T4, 0, "lane"): 4})
    ti.count_plan(ex, HEAT, TIERS, TC4, None)
    ti.window_effect(ex, 60.0)
    ln = _line(fe, t)
    assert "refused[5090|3080]={lane:4}" in ln and "refused[3080|v100a]={lane:4}" in ln, ln   # the delta, not 7


def test_switch_off_writes_no_line_and_summary_says_off(_fe, monkeypatch):
    fe, t = _fe
    monkeypatch.setenv("FLLIPER_FORMHP_TIER_INV", "0")
    ex = type("Ex", (), {})()
    ti.count_plan(ex, HEAT, TIERS, TC4, None)
    ti.window_effect(ex, 60.0)
    t["now"] += fe.window_s() + 1.0
    assert [ln for ln in fe.tick() if ti.FE_NAME in ln] == []
    d = object.__new__(sc.CascadeSwapDriver)
    d.executor = ex
    assert d._tier_inv_fmt() == "tier_inv=off"


def test_on_line_once(caplog):
    ti._SAID["on"] = False
    with caplog.at_level(logging.INFO, logger=ti.logger.name):
        ti.say_on()
        ti.say_on()
    lines = [r.getMessage() for r in caplog.records if "FORMHP-TIER-INV on" in r.getMessage()]
    assert len(lines) == 1 and "5090|3080|3080|v100a|v100a|v100b|peer|cpu" in lines[0]


def test_summary_line_ends_with_tier_inv_and_keeps_its_tail(caplog):
    from test_formhp_swaprounds_1108 import _driver as bare_driver

    caplog.set_level(logging.INFO, logger=sc.logger.name)
    d = bare_driver()
    bk = ti.book_of(d.executor)
    bk.merge_refused({(T4, 0, "no_spare"): 2})
    bk.now = {b: (1, 0) for b in B}
    d.tick()
    lines = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-SUMMARY" in r.getMessage()]
    assert lines, "the summary spoke"
    last = lines[-1]
    assert "totals jobs=0 pairs=0" in last and " safepoint=" in last
    tail = last.split(" tier_inv=")[-1]
    assert tail.startswith("[5090|3080;inv=1/0;ref{no_spare:2};mv=0][3080|v100a;inv=1/0;ref{no_spare:2};mv=0][v100a|v100b;inv=1/0;ref{};mv=0][peer|cpu;inv=1/0;ref{};mv=0]"), tail


def test_dir_line_books_the_applied_moves_per_boundary():
    from types import SimpleNamespace

    from test_formhp_swaprounds_1108 import _driver as bare_driver

    d = bare_driver()
    d.executor = SimpleNamespace(tuner=None, gated={}, heat=None, tier_lookups={})
    d._tier_lookups_at_commit = {}
    d.dir_totals = dict.fromkeys(sc.DIRECTIONS, 0)
    job = SimpleNamespace(id=1, chains=0, plan_ms=0.0, moves=[(0, 1, 3, 0, 0, 0), (0, 2, 0, 0, T4, 0), (1, 3, T4, 0, T5, 0)])
    try:
        sc.CascadeSwapDriver._dir_line(d, job)
    except Exception:  # noqa: BLE001 -- the bare driver lacks tables for the line's text; the booking happens before it
        pass
    assert ti.book_of(d.executor).moved_by_boundary() == [2, 2, 2, 1]
