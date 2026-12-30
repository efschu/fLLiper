# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-bootcut-1202 (468) / formhp-pf2b-cutgrow-1202 (469): the boot derives the layer-bound cut the start chain sets by hand, and a partner card
without a hand-set size takes what it holds while the measured hand-over clock shows the 5090 as the pace.


Device, all on Z1E91 e21b28c637, 02.12.:
* no hand-set cut (g25zr38kg, Z1E90), both V100 "BOOT-CAPTURE refused: no boot spec", three cards.
* v100b, 3080a, 3080b, v100a behind the 5090 (g25zr38kt): 111.8 / 165.2 / 82.5 / 155.0 / 116.6 s -- the operating chain 116.0 / 161.6 / 82.3 /
  155.3 / 118.3 s with the same seeds on the same image.
* both V100 at the tail (g25zr38ks): "card=v100b episode=2 ARM refused: ... KeyError: 'FORMHP-PF2B-REGIONS: rank 4 has no bound edge into rank 3
  of hand'" -- there is no hand-off V100 -> V100; 277.1 s on today's path.
* the planner's sizes without a setting (Z1E90, 784 999 tokens): "5090:[0,36),3080b:[36,43),3080a:[43,48)" 142.6 s; hand-over clock of every
  measured chain: "until the next block's put 49-117 ms (the piece's compute it waits for)" of 262-344 ms.

The rig's numbers are the fixture of test_formhp_pf2b_cutfit_1202.py (a 3080: 48 layers x 138 expert rows; 8 layers hold at 1 M tokens over five cards,
9 do not). Every danger direction has a mutant. CPU only. Fremdprojekte: none -- the planner's nominal chain, recut's rule and partner_fits are USED.
"""
from __future__ import annotations

import importlib.util
import os
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_bootspec as BS  # noqa: E402
from flliper.srt import formhp_pf2b_lbswap as LS  # noqa: E402
from flliper.srt import formhp_pf2b_program as P  # noqa: E402
from flliper.srt import formhp_pf2b_stages as ST  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_spec = importlib.util.spec_from_file_location("cutfit_1202", str(Path(__file__).with_name("test_formhp_pf2b_cutfit_1202.py")))
CF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CF)

L = 48
NAMES = {r: c for c, r in P.RANKS.items()}
HOST, A, B = NAMES[0], NAMES[1], NAMES[2]
VA, VB = "v100a", "v100b"
NOMINAL = [(VB, 0, 1), (A, 1, 9), (B, 9, 16), (VA, 16, 19), (HOST, 19, 48)]      # the planner's nominal chain at 131 072 / 524 288 (recomputed 02.12.)
ENVS = (BS.FIXED_CUT_ENV, BS.FIXED_KEEP_ENV, BS.BOOT_LB_ENV, BS.FIXED_PREFIX_ENV, BS.FIXED_REQS_ENV, LS.CUT_ENV, LS.CUT_GROW_ENV, LS.CUT_FIT_ENV,
        LS.MAX_LAYERS_ENV, LS.WORK_DEPTH_ENV, LS.WORK_MIB_ENV, LS.CHAIN_SIDE_MIB_ENV)

pytestmark = pytest.mark.skipif(VA not in P.RANKS or VB not in P.RANKS, reason="the default world names two V100")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for e in ENVS:
        monkeypatch.delenv(e, raising=False)
    BS.reset_for_tests()
    prev = dict(ST.boot_ranges())
    LS._PACE.update(share=None, period_ms=None, blocks=0, episode=None)
    yield
    ST.set_boot_ranges(prev or None)
    BS.reset_for_tests()
    LS._PACE.update(share=None, period_ms=None, blocks=0, episode=None)


def deep(end=1008556):
    return CF.shape(end, 2048, CF.rope_model())


def held(card, cut, shape, ing, extra=0):
    """Does ``card`` hold its range of ``cut`` (+ ``extra`` layers at its front) at ``shape``?"""
    lay = {c: (a, b) for c, a, b in cut.ranges}
    a, b = lay[card]
    others = [x for o in (A, B) if o != card for x in range(*lay[o])]
    return LS.partner_fits(card, range(a - extra, b), shape, len(cut.order), others, ing=ing)[0]


# ---- (468) the derivation ----------------------------------------------------------------------------------------------------------------------------
def check_the_rigs_boot_cut():
    ing = CF.ing_of()
    cut = BS.derive_lb_cut(NOMINAL, deep(), ing)
    names = [c for c, _n in cut.order]
    assert names == [A, VB, B, VA], names                                                 # between the two V100 a CUDA card; the other CUDA card in front
    sizes = dict(cut.order)
    assert sizes[VB] == 1 and sizes[VA] == 3, "a V100 at the size of the planner's nominal episode"
    assert sizes[A] == 0, "a CUDA card in front of every V100 has no boot size: the episode's"
    assert sizes[B] == 8, sizes                                                           # what the device runs at 1 008 556 tokens over five cards
    assert dict(cut.v100) == {VB: (36, 37), VA: (45, 48)}, cut.v100                       # the ranges of chain g25zr38ku, derived
    assert cut.ranges == ((HOST, 0, 28), (A, 28, 36), (VB, 36, 37), (B, 37, 45), (VA, 45, 48)), cut.ranges
    assert held(B, cut, deep(), ing) is True and held(B, cut, deep(), ing, extra=1) is False, "as many as it holds: not one more"
    assert not cut.left and "nothing of a V100's range stands for good" in cut.src


def test_468_the_rigs_cards_give_the_chain_the_device_ran():
    check_the_rigs_boot_cut()


def test_mutant_468_a_cut_blind_for_what_the_card_holds_is_red(monkeypatch):
    monkeypatch.setattr(LS, "partner_fits", lambda *a, **k: (True, "always"))
    with pytest.raises(AssertionError):
        check_the_rigs_boot_cut()


def test_mutant_468_two_v100_side_by_side_is_red(monkeypatch):
    """The chain of g25zr38ks (both V100 at the tail): the device refused it -- no hand-off V100 -> V100."""
    real = BS._lay

    def tail(host, partners, sizes, layers):
        v = [c for c in partners if P.is_external(c)]
        return real(host, [c for c in partners if c not in v] + v, sizes, layers)

    monkeypatch.setattr(BS, "_lay", tail)
    with pytest.raises(AssertionError):
        check_the_rigs_boot_cut()


def test_468_between_two_v100_always_a_cuda_card_whatever_the_planner_orders():
    for chain in ([(A, 0, 8), (B, 8, 15), (VB, 15, 16), (VA, 16, 19), (HOST, 19, 48)], [(VA, 0, 3), (VB, 3, 4), (HOST, 4, 32), (B, 32, 40), (A, 40, 48)]):
        cut = BS.derive_lb_cut(chain, deep(), CF.ing_of())
        names = [c for c, _n in cut.order]
        ext = [P.is_external(c) for c in names]
        assert not any(x and y for x, y in zip(ext, ext[1:])), names
        assert P.is_external(names[-1]), "the last V100 at the tail: its range hangs on its own size alone"
        last = names[-1]
        assert dict(cut.v100)[last] == (L - dict(cut.order)[last], L)


def test_468_a_card_with_more_rows_holds_more_a_smaller_one_less():
    big = BS.derive_lb_cut(NOMINAL, deep(), CF.ing_of(own=200, rows=200))
    small = BS.derive_lb_cut(NOMINAL, deep(), CF.ing_of(own=80, rows=80))
    assert dict(big.order)[B] > 8 > dict(small.order)[B] >= 1, (big.order, small.order)
    assert dict(big.v100)[VA] == dict(small.v100)[VA] == (45, 48)
    assert dict(big.v100)[VB][0] < 36 < dict(small.v100)[VB][0]


def test_468_a_shallower_boot_depth_holds_more():
    assert dict(BS.derive_lb_cut(NOMINAL, deep(131072), CF.ing_of()).order)[B] >= dict(BS.derive_lb_cut(NOMINAL, deep(), CF.ing_of()).order)[B]


def test_468_more_v100_than_cards_to_stand_between_them_is_named(monkeypatch):
    chain = [(VB, 0, 1), (VA, 1, 4), (HOST, 4, 48)]                                       # no CUDA partner card takes part: one V100 behind the 5090
    cut = BS.derive_lb_cut(chain, deep(), CF.ing_of())
    assert [c for c, _n in cut.order] == [VA] and dict(cut.v100) == {VA: (45, 48)}
    assert VB in cut.left and "no hand-off V100 -> V100" in cut.left[VB] and "no stage: v100b" in cut.src
    with pytest.raises(RuntimeError, match="no V100"):
        BS.derive_lb_cut([(A, 0, 8), (HOST, 8, 48)], deep(), CF.ing_of())


# ---- (470) which CUDA card stands between two V100 --------------------------------------------------------------------------------------------------------
# Z1E92 (404e78f581) 02.12., the planner's order: "3080b holds 7, not 8: ... 2440 row(s) are left for 2445 the stage needs" -- five rows; the
# series ran 173.3 / 159.1 / 123.6 s at 1 M / 1 M / 785k against 161.6 / 155.3 / 118.3 s of the hand-set 8 / 8.
def ing_two(own_a, own_b):
    """Two CUDA cards that are NOT dealt the same: ``own_a`` / ``own_b`` experts (= rows) a layer."""
    from flliper.srt import formhp_pf2b_xfer as X

    ra, rb = int(P.RANKS[A]), int(P.RANKS[B])
    tier = np.zeros((L, CF.E), np.int64)
    tier[:, :own_a] = 1
    tier[:, own_a:own_a + own_b] = 2
    own = {ra: (1, 0, own_a), rb: (2, own_a, own_b)}

    def arenas(ranks):
        out = []
        for r in ranks:
            t, e0, n = own[int(r)]
            out.append(X.CardArena(card=int(r), tier=t, fields={l: {"w": X.Field(0, CF.ROW_B, n)} for l in range(L)},
                                   slot_of={(l, e0 + i): i for l in range(L) for i in range(n)}))
        return out

    return dict(lanes=object(), live_map=types.SimpleNamespace(host_tables=lambda: (tier, tier)), tiers={ra: 1, rb: 2}, seat_of={ra: 0, rb: 1},
                arenas_fn=arenas, dense_need_fn=lambda by: ({r: [("k", CF.DENSE * len(ls))] for r, ls in by.items()}, {}))


def check_the_card_that_holds_the_most_stands_between_the_v100():
    ing = ing_two(150, 132)                                                                # the first 3080 holds more a layer than the second
    cut = BS.derive_lb_cut(NOMINAL, deep(), ing)
    names = [c for c, _n in cut.order]
    assert names == [B, VB, A, VA], names                                                   # not the planner's order: the card that holds more behind the V100
    sizes = dict(cut.order)
    planner = BS._size_chain(HOST, [A], [B], [VB, VA], [A, B], {VB: 1, VA: 3, A: 8, B: 7}, deep(), ing, L, 2)[1]
    assert sizes[A] > planner[B], (sizes, planner)
    assert dict(cut.v100)[VA] == (45, 48) and dict(cut.v100)[VB] == (45 - sizes[A] - 1, 45 - sizes[A])
    assert "of 2 assignment(s) the one with the most layers there" in cut.src
    same = BS.derive_lb_cut(NOMINAL, deep(), CF.ing_of())                                   # cards dealt alike: the planner's own order
    assert [c for c, _n in same.order] == [A, VB, B, VA]


def test_470_the_card_that_holds_the_most_stands_between_the_v100():
    check_the_card_that_holds_the_most_stands_between_the_v100()


def test_mutant_470_the_planners_order_alone_is_red(monkeypatch):
    import itertools

    monkeypatch.setattr(itertools, "permutations", lambda it, r=None: iter(()))             # only the planner's own assignment is ever laid
    with pytest.raises(AssertionError):
        check_the_card_that_holds_the_most_stands_between_the_v100()


def test_470_a_card_that_holds_no_stage_layer_in_any_assignment_is_named():
    with pytest.raises(RuntimeError, match="3080b does not hold ONE stage layer"):         # no boot cut: lb_cut says why, the way of before stands
        BS.derive_lb_cut(NOMINAL, deep(), ing_two(150, 20))


def test_468_what_a_card_holds_must_be_countable():
    with pytest.raises(RuntimeError, match="not countable"):
        BS.derive_lb_cut(NOMINAL, deep(), {})


# ---- (468) lb_cut: where it is derived, when not -------------------------------------------------------------------------------------------------------
def world(monkeypatch, ing=None, deep_fails_above=None):
    """This process has a boot plan and a runner; the planner's nominal chain is the recomputed one (optionally: no stage plan above a prefix)."""
    calls = []

    def chain(width, reqs, prefix0, live=True):
        calls.append((int(prefix0), bool(live)))
        if deep_fails_above is not None and int(prefix0) > deep_fails_above:
            raise RuntimeError("the planner's nominal episode has no stage plan (verdict pf2a: vram / rules: no cut fits)")
        return list(NOMINAL)

    monkeypatch.setattr(BS, "planned_chain", chain)
    monkeypatch.setattr(BS, "plan_ingredients", lambda: (CF.ing_of() if ing is None else ing))
    monkeypatch.setattr(LS, "episode_shape", lambda plan, mr, model=None, requests=0: deep(int(plan.prefix0)))
    monkeypatch.setenv(BS.FIXED_PREFIX_ENV, "1008556")
    monkeypatch.setenv(BS.FIXED_REQS_ENV, "1")
    BS.note_runner(types.SimpleNamespace(model=None))
    return calls


def check_lb_cut_in_a_process_with_plan_and_runner(monkeypatch):
    calls = world(monkeypatch)
    keep = types.SimpleNamespace(model=None)
    BS.note_runner(keep)
    cut, why = BS.lb_cut()
    assert cut is not None and why == "", why
    assert dict(cut.v100) == {VB: (36, 37), VA: (45, 48)}
    assert calls == [(1008556, False)], "the boot's cut never reads this boot's live rates: every process, at any time, the same answer"
    again, _ = BS.lb_cut(2048, 1, 1008556)
    assert again is cut and len(calls) == 1, "derived once a process"
    chain, src = BS.fixed_chain(2048, 1, 1008556)
    assert chain == [(HOST, 0, 36), (VB, 36, 37), (HOST, 37, 45), (VA, 45, 48)] and "formhp-pf2b-bootcut-1202" in src
    assert BS.keep_cut() == {VB: (36, 36), VA: (45, 45)}, "nothing of a V100's range stands for good"


def test_468_every_process_with_a_plan_and_a_runner_derives_it(monkeypatch):
    check_lb_cut_in_a_process_with_plan_and_runner(monkeypatch)


def test_mutant_468_the_planners_chain_as_the_boot_range_is_red(monkeypatch):
    monkeypatch.setenv(BS.BOOT_LB_ENV, "0")                                               # the way of before: v100b on [0, 1), where no cut ever puts it
    with pytest.raises(AssertionError):
        check_lb_cut_in_a_process_with_plan_and_runner(monkeypatch)


def test_468_the_token_decides_and_the_switch_is_the_way_of_before(monkeypatch):
    world(monkeypatch)
    keep = types.SimpleNamespace(model=None)
    BS.note_runner(keep)
    monkeypatch.setenv(BS.FIXED_CUT_ENV, "v100b:28-29,v100a:37-40")
    cut, why = BS.lb_cut()
    assert cut is None and BS.FIXED_CUT_ENV in why
    assert BS.fixed_chain(2048, 1, 1008556)[0] == [(HOST, 0, 28), (VB, 28, 29), (HOST, 29, 37), (VA, 37, 40), (HOST, 40, 48)]
    assert BS.keep_cut() == {VB: (28, 29), VA: (37, 40)}                                  # the token's whole cut, as before (no FIXED_KEEP)
    monkeypatch.delenv(BS.FIXED_CUT_ENV)
    monkeypatch.setenv(BS.BOOT_LB_ENV, "0")
    BS.reset_for_tests()
    BS.note_runner(keep)
    assert BS.lb_cut()[0] is None and BS.keep_cut() == {}
    assert BS.fixed_chain(2048, 1, 1008556)[0] == sorted(NOMINAL, key=lambda x: x[1])     # the planner's nominal chain, as before


def test_468_before_the_construction_there_is_none_and_nothing_is_remembered(monkeypatch):
    world(monkeypatch)
    BS.reset_for_tests()                                                                   # no runner noted: the plan phase
    cut, why = BS.lb_cut()
    assert cut is None and "runner" in why and BS.keep_cut() == {}, "formhp_plan.v100_fixed_layers books 0 fixed layers: the same statement"
    keep = types.SimpleNamespace(model=None)
    BS.note_runner(keep)
    monkeypatch.setattr(BS, "plan_ingredients", lambda: None)
    assert BS.lb_cut()[0] is None and "boot plan" in BS.lb_cut()[1]
    monkeypatch.setattr(BS, "plan_ingredients", lambda: CF.ing_of())
    assert BS.lb_cut()[0] is not None, "a later ask derives it"


def test_468_the_planner_without_a_stage_plan_at_the_boots_depth_is_asked_shallower(monkeypatch):
    calls = world(monkeypatch, deep_fails_above=524288)
    monkeypatch.setenv(BS.FIXED_PREFIX_ENV, "1048576")
    keep = types.SimpleNamespace(model=None)
    BS.note_runner(keep)
    cut, why = BS.lb_cut()
    assert cut is not None, why
    assert [p for p, _l in calls] == [1048576, 524288] and "planned at prefix 524288" in cut.src
    BS.reset_for_tests()
    BS.note_runner(keep)
    calls2 = world(monkeypatch, deep_fails_above=0)
    monkeypatch.setenv(BS.FIXED_PREFIX_ENV, "1048576")
    BS.note_runner(keep)
    cut2, why2 = BS.lb_cut()
    assert cut2 is None and f"down to prefix {BS.DEFAULT_PREFIX}" in why2 and calls2[-1][0] == BS.DEFAULT_PREFIX


def test_468_plan_ingredients_are_the_boot_plans_tables(monkeypatch):
    from flliper.srt import formhp_construct as FC

    t1, t2 = int(FC.TIER_OF_ROLE["peer1"]), int(FC.TIER_OF_ROLE["peer2"])
    T = np.zeros((L, 512), np.int64)
    T[:, :138] = t1
    T[:, 138:300] = t2
    T[5, 138:150] = t1                                                                     # layer 5: 150 experts of the first 3080
    boot = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=T), inputs=types.SimpleNamespace(
        geometry=types.SimpleNamespace(expert_layer_bytes=2764804, uniform_bytes=True)))
    monkeypatch.setattr(FC, "get_process_boot", lambda: (boot, "peer3"))
    ing = BS.plan_ingredients()
    r1 = int(P.RANKS[A])
    ar = ing["arenas_fn"]([r1])[0]
    assert ar.tier == t1 and ar.card == r1
    assert ar.fields[0]["plan"].slots == 138 and ar.fields[5]["plan"].slots == 150 and ar.fields[0]["plan"].per == 2764804
    assert sum(1 for (l, _e) in ar.slot_of if l == 5) == 150 and len(ar.slot_of) == 47 * 138 + 150
    need, _ = ing["dense_need_fn"]({r1: [3, 4]})                                           # layer 3 is QSA, layer 4 GDN
    assert need[r1][0][1] == int((ST.QSA_W_MIB + ST.GDN_W_MIB) * (1 << 20))
    assert ing["live_map"].host_tables()[0] is T and ing["tiers"][r1] == t1
    ok, why = LS.partner_fits(A, range(40, 48), deep(), 4, ing=ing)                        # the plan's arena answers the placement's question
    assert ok in (True, False) and "expert(s) to place" in why
    monkeypatch.setattr(FC, "get_process_boot", lambda: None)
    assert BS.plan_ingredients() is None


def test_468_rates_without_live_updates_are_the_seeds(monkeypatch):
    snap = {c: (8192.0, "boot-nominal", 0) for c in sorted(ST.V100_CARDS)}
    base = ST.rates(v100_free=snap, live=False)[HOST].moe_ms_per_row
    with ST._LIVE_LOCK:
        ST._LIVE[f"{HOST}.moe_ms_per_row"] = base * 7.0
    try:
        assert ST.rates(v100_free=snap, live=False)[HOST].moe_ms_per_row == base
        assert ST.rates(v100_free=snap)[HOST].moe_ms_per_row == base * 7.0                 # every other caller: as before
    finally:
        with ST._LIVE_LOCK:
            ST._LIVE.pop(f"{HOST}.moe_ms_per_row", None)


# ---- (468) the run-time cut reads the boot's cut -----------------------------------------------------------------------------------------------------------
def boot_cut(monkeypatch, own=138):
    from flliper.srt import formhp_pf2b_swapbuild as SB

    ing = CF.ing_of(own=own, rows=own)
    monkeypatch.setattr(SB, "_ING", ing)
    cut = BS.derive_lb_cut(NOMINAL, deep(), CF.ing_of())                                    # the boot's cut is the rig's (138 rows)
    monkeypatch.setattr(LS, "_boot_lb", lambda: cut)
    ST.set_boot_ranges(dict(cut.v100))
    return cut


def check_the_episodes_cut_follows_the_boots(monkeypatch):
    boot_cut(monkeypatch)
    # the planner's three-card plan of a 1 M episode (13 / 13 layers a 3080): the cut adds both V100 on their boot ranges
    q, note = LS.recut(CF.plan_of([(B, 0, 13), (HOST, 13, 35), (A, 35, 48)]), shape=deep())
    assert CF.segs(q) == [(HOST, 0, 28), (A, 28, 36), (VB, 36, 37), (B, 37, 45), (VA, 45, 48)], (CF.segs(q), note)
    assert "the boot's derived cut" in note and LS.CUT_ENV + "=unset" in note
    # the planner's sizes of the device at 1 M tokens (3 and 1 layers): the card in front of the V100 takes what it holds, the one behind it its boot size
    q2, note2 = LS.recut(CF.plan_of([(B, 0, 3), (A, 3, 4), (HOST, 4, 48)]), shape=deep())
    assert CF.segs(q2) == [(HOST, 0, 28), (A, 28, 36), (VB, 36, 37), (B, 37, 45), (VA, 45, 48)], (CF.segs(q2), note2)
    assert f"{A} +7" in note2, note2


def test_468_the_episodes_cut_lays_the_boots_chain(monkeypatch):
    check_the_episodes_cut_follows_the_boots(monkeypatch)


def test_mutant_468_a_cut_that_does_not_read_the_boots_is_red(monkeypatch):
    real = LS.recut

    def blind(plan, **k):
        keep = LS._boot_lb
        LS._boot_lb = lambda: None
        try:
            return real(plan, **k)
        finally:
            LS._boot_lb = keep

    monkeypatch.setattr(LS, "recut", blind)
    with pytest.raises(AssertionError):
        check_the_episodes_cut_follows_the_boots(monkeypatch)


def check_a_card_that_no_longer_holds_its_boot_size(monkeypatch):
    boot_cut(monkeypatch, own=120)                                                          # the live arenas hold less than the plan's (experts moved off the cards)
    q, note = LS.recut(CF.plan_of([(B, 0, 13), (HOST, 13, 35), (A, 35, 48)]), shape=deep())
    got = CF.segs(q)
    assert (VA, 45, 48) in got, "the last V100 hangs on its own size alone: it stays"
    assert all(c != VB for c, _a, _b in got) and "left out of the cut: v100b" in note and "its boot capture is for 36-36 only" in note, note
    b = next(x for x in got if x[0] == B)
    assert b[2] == 45 and b[2] - b[1] < 8, got
    from flliper.srt import formhp_pf2b_swapbuild as SB

    assert LS.partner_fits(B, range(b[1], b[2]), deep(), len(got) - 1, [x for c, a2, b2 in got if c == A for x in range(a2, b2)], ing=SB._ING)[0] is True


def test_468_a_card_that_no_longer_holds_its_boot_size_gives_layers_back_and_the_v100_is_left_out_by_name(monkeypatch):
    check_a_card_that_no_longer_holds_its_boot_size(monkeypatch)


def test_mutant_468_boot_sizes_taken_as_fixed_are_red(monkeypatch):
    real_recut, real_fits = LS.recut, LS.partner_fits

    def fixed(plan, **k):                                                                   # the episode's cut never asks the card behind the V100
        LS.partner_fits = lambda card, *a, **kw: ((True, "boot size") if card == B else real_fits(card, *a, **kw))
        try:
            return real_recut(plan, **k)
        finally:
            LS.partner_fits = real_fits

    monkeypatch.setattr(LS, "recut", fixed)
    with pytest.raises(AssertionError):
        check_a_card_that_no_longer_holds_its_boot_size(monkeypatch)


def test_468_the_setting_decides_alone(monkeypatch):
    boot_cut(monkeypatch)
    ST.set_boot_ranges({VB: (28, 29), VA: (37, 40)})                                        # the operating chain's capture
    monkeypatch.setenv(LS.CUT_ENV, f"{VB}:1,{A}:8,{VA}:3,{B}:8")
    q, note = LS.recut(CF.plan_of([(B, 0, 13), (HOST, 13, 35), (A, 35, 48)]), shape=deep())
    assert CF.segs(q) == [(HOST, 0, 28), (VB, 28, 29), (A, 29, 37), (VA, 37, 40), (B, 40, 48)], CF.segs(q)
    assert "the boot's derived cut" not in note and "+" not in note.split("the 5090 first")[0].split(LS.CUT_ENV)[1].split(",", 4)[-1]


# ---- (469) growth to what the card holds, while the 5090 is the pace -------------------------------------------------------------------------------------
def three_cards(monkeypatch, own=138):
    from flliper.srt import formhp_pf2b_swapbuild as SB

    monkeypatch.setattr(SB, "_ING", CF.ing_of(own=own, rows=own))
    monkeypatch.setattr(LS, "_boot_lb", lambda: None)


def check_growth(monkeypatch):
    three_cards(monkeypatch)
    # the device's plan at 784 999 tokens: 7 and 5 layers (Z1E90)
    q, note = LS.recut(CF.plan_of([(HOST, 0, 36), (B, 36, 43), (A, 43, 48)], tokens=784999, prefix0=0), shape=deep(784999))
    got = {c: b - a for c, a, b in CF.segs(q)}
    assert got[A] >= 8 and got[B] >= 8, (got, note)
    assert "beyond the planner's size" in note and f"{B} +" in note and f"{A} +" in note
    from flliper.srt import formhp_pf2b_swapbuild as SB

    for c, a, b in CF.segs(q):
        if c in (A, B):
            others = [x for o, a2, b2 in CF.segs(q) if o in (A, B) and o != c for x in range(a2, b2)]
            assert LS.partner_fits(c, range(a, b), deep(784999), 2, others, ing=SB._ING)[0] is True, "never more than it holds"


def test_469_a_partner_card_takes_what_it_holds_not_the_planners_size(monkeypatch):
    check_growth(monkeypatch)


def test_mutant_469_the_planners_size_as_the_bound_is_red(monkeypatch):
    monkeypatch.setenv(LS.CUT_GROW_ENV, "0")
    with pytest.raises(AssertionError):
        check_growth(monkeypatch)


def test_mutant_469_growth_blind_for_the_fit_is_red(monkeypatch):
    monkeypatch.setattr(LS, "partner_fits", lambda *a, **k: (True, "always"))
    with pytest.raises(AssertionError):
        check_growth(monkeypatch)


def check_the_pace_holds_growth(monkeypatch):
    three_cards(monkeypatch)
    plan = CF.plan_of([(HOST, 0, 36), (B, 36, 43), (A, 43, 48)], tokens=784999, prefix0=0)
    LS.note_pace(286.6, 69.9, 493, episode=4)                                               # Z1E91 kt episode 4: the stream waits 24 % for the 5090 -> grow
    assert LS.pace_lets_grow() == (True, "")
    assert CF.segs(LS.recut(plan, shape=deep(784999))[0]) != CF.segs(plan)
    LS.note_pace(300.0, 3.0, 400, episode=5)                                                # the partner cards are the pace: 1 % < 5 %
    ok, why = LS.pace_lets_grow()
    assert ok is False and "1.0 %" in why and "episode" in why
    q, note = LS.recut(plan, shape=deep(784999))
    assert CF.segs(q) == CF.segs(plan) and note == "", (CF.segs(q), note)                   # the planner's sizes fit: they stand
    n0 = LS.CUT_FIT_STATS["pace_held"]
    LS.recut(CF.plan_of([(B, 0, 13), (HOST, 13, 35), (A, 35, 48)]), shape=deep())
    assert LS.CUT_FIT_STATS["pace_held"] == n0 + 1


def test_469_the_measured_pace_decides_whether_a_card_takes_more(monkeypatch):
    check_the_pace_holds_growth(monkeypatch)


def test_mutant_469_growth_blind_for_the_pace_is_red(monkeypatch):
    monkeypatch.setattr(LS, "pace_lets_grow", lambda: (True, ""))
    with pytest.raises(AssertionError):
        check_the_pace_holds_growth(monkeypatch)


def test_469_no_shape_no_growth_and_a_cap_set_by_hand_binds(monkeypatch):
    three_cards(monkeypatch, own=200)                                                       # a card that would hold 11
    plan = CF.plan_of([(HOST, 0, 36), (B, 36, 43), (A, 43, 48)])
    assert CF.segs(LS.recut(plan)[0]) == CF.segs(plan), "without the episode's shape nothing is taken beyond the planner's size"
    monkeypatch.setenv(LS.MAX_LAYERS_ENV, "9")
    got = {c: b - a for c, a, b in CF.segs(LS.recut(plan, shape=deep())[0])}
    assert got[A] == 9 and got[B] == 9, got
    monkeypatch.delenv(LS.MAX_LAYERS_ENV)
    got = {c: b - a for c, a, b in CF.segs(LS.recut(plan, shape=deep())[0])}
    assert got[A] > 9 and got[B] > 9, got


def test_469_growth_leaves_the_5090_its_ple_layers(monkeypatch):
    three_cards(monkeypatch, own=512)                                                       # a card that owns every expert: it would hold every layer
    q, _note = LS.recut(CF.plan_of([(HOST, 0, 36), (B, 36, 43), (A, 43, 48)]), shape=deep())
    host = next(x for x in CF.segs(q) if x[0] == HOST)
    assert host[1] == 0 and host[2] > max(ST.PLE_LAYERS), CF.segs(q)


def test_469_note_pace_never_raises_and_ignores_empty_episodes():
    LS.note_pace(0.0, 5.0, 10)
    LS.note_pace(300.0, 5.0, 0)
    LS.note_pace("x", None, 3)
    assert LS._PACE["share"] is None
    LS.note_pace(300.0, 60.0, 10, episode=2)
    assert LS._PACE["share"] == pytest.approx(0.2) and LS._PACE["episode"] == 2


# ---- (471) the host derives its cut at the boot, not inside its first episode -----------------------------------------------------------------------------
# Z1E93 (7cf29133c1) 02.12.: " TP3 / TP4 ... LB-CUT derived", " TP0 ... LB-CUT derived" inside the first episode's cut -- "episode=1
# v100_qsa=None reason=mm-unknown (scheduler facts stale)", three cards (114.3 s; the next 523 695-token request over five: 81.0 s).
def test_471_the_host_derives_the_boots_cut_where_it_registers_the_swap_ingredients():
    import inspect

    from flliper.srt import formhp_pf2b_swapbuild as SB

    src = inspect.getsource(SB)
    reg = src.index("register_ingredients(lanes=lanes")
    warm = src.index("_bs471.lb_cut()")
    assert reg < warm < src.index("DF.install()"), "behind the ingredients (the model stands), before the first episode can be cut"
    assert "not derived at the boot" in src, "a failure is named and the first cut derives it, as before"


def test_471_a_second_ask_costs_nothing(monkeypatch):
    calls = world(monkeypatch)
    keep = types.SimpleNamespace(model=None)
    BS.note_runner(keep)
    first, _ = BS.lb_cut()                                                                  # the boot's ask
    n = BS.LB_STATS["fits_asked"]
    again, _ = BS.lb_cut()                                                                  # the first episode's
    assert again is first and BS.LB_STATS["fits_asked"] == n and len(calls) == 1
