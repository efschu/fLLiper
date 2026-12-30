# SPDX-License-Identifier: Apache-2.0
"""formhp-nospare-b5-1113 (NS2B5): the in-place pair form against the no_spare refusals of the flip form.

PR2B3 / BASIS-5 live (``boot_weg2_dkrnfnvfp4bbar1sw311131444_0952ba6f47_1113_144518.D.log`` FORMHP-SWAP-SUMMARY): tier_inv 5090|3080 ref{no_spare:627671} against mv=45592,
no_spare_lack={t0:597658,t1:68223,t2:59715,t4:260015,t5:12497} -- 95 % of the 5090|3080 refusals lack the ARRIVAL home on the 5090; every job commits ``flip`` (761 of 761, no
fallback), ~20-40 pairs per job against host_cap 384. A flip-form plan needs a spare home per arrival and (layer, tier); a swap of two occupied homes needs none.
The in-place form is the pair form's old commit; the starved flip plan hands the NEXT pair hand-over to it (``_pair_form_note``), the flip form returns after it.

Pinned here (CPU only): the flip form refuses for lack of homes while the in-place form admits the same world without a spare (no CPU tier, no partner<->partner pair, at most MAX
pairs, ext tiers still need their free local slot), the verdict state machine (starved -> in-place turn -> flip), the hand-over view's form, the plans of every other form unchanged
(goldens of test_formhp_v100_bpfix_1106 run beside this file), the FEATURE-EFFECT refusal quota and the spare probe.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.formhp_placement import TIER_CPU  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_tier_inv as ti  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_tier_inv_1110 import _fe, _line  # noqa: E402,F401
from test_formhp_v100_bpfix_1106 import SCENARIOS, T4, T5, _driver, _world  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FORMHP_SWAP_INPLACE", "FLLIPER_FORMHP_PAIR_INPLACE_FORM", "FLLIPER_FORMHP_PAIR_INPLACE_MAX_PAIRS",
              "FLLIPER_FORMHP_PAIR_INPLACE_STARVE_MIN", "FLLIPER_FORMHP_PAIR_INPLACE_STARVE_RATIO", "FLLIPER_FORMHP_PAIR_INPLACE_WINDOW_S",
              "FLLIPER_FORMHP_PAIR_STAGE", "FLLIPER_FORMHP_PAIR_INPLACE_STAGE_MIB", "FLLIPER_FORMHP_RING_V2V_PARK", "FLLIPER_FORMHP_V100_STAGE"):
        monkeypatch.delenv(k, raising=False)
    for k in sc.PAIR_INPLACE:
        sc.PAIR_INPLACE[k] = 0
    ti._NS_HIST.clear()


def _plan(name: str, *, flip: bool, inplace: bool = False, spares: int = 3):
    """A pair plan of scenario ``name`` in the commit form asked for: the flip form with ``spares`` homes per (layer, tier) (0 = every arrival lacks one) or the in-place form."""
    ex = _world(name)
    d = _driver(name, ex)
    L = len(ex.tables.tier_of)
    d.settings = types.SimpleNamespace(flip=flip, idle_push=False)
    d._flip_hint = bool(flip)
    d._inplace_hint = bool(inplace)
    d._spare_counts = lambda tier, cap=None: np.full(L, spares, np.int64)
    res = D._plan_compute(d, False)
    return res, ex, d


def _tiers_of(chosen):
    out = []
    for p in chosen:
        out.append((int(p.swap.promote_from), int(p.swap.demote_from)))
    return out


# ------------------------------------------------------------------------------------------------------ the admission
def test_a_flip_plan_without_arrival_homes_refuses_what_the_inplace_form_takes():
    res, ex, d = _plan("small_flip", flip=True, spares=0)
    chosen = res[0]
    assert d.skips.get("no_spare", 0) > 0 and chosen.nospare_refused == d.skips["no_spare"]   # the plan counted ITS refusals
    assert chosen.inplace_form is False
    n_flip = len(chosen)
    res2, ex2, d2 = _plan("small_flip", flip=False, inplace=True, spares=10_000)   # only the V100 tiers' free local slots are asked in this form: plenty here
    ch2 = res2[0]
    assert ch2.inplace_form is True and len(ch2) > n_flip, (len(ch2), n_flip)   # the same world: pairs the flip form could not land
    assert d2.skips.get("no_spare", 0) == 0 and ch2.nospare_refused == 0        # ... not one refusal for a home


def test_the_inplace_form_takes_no_cpu_tier_and_no_partner_to_partner_pair():
    for name in ("small_flip", "small_cpu_tier_big"):
        res, ex, d = _plan(name, flip=False, inplace=True)
        chosen = res[0]
        assert chosen.inplace_form is True and len(chosen) > 0, name
        for pf, df in _tiers_of(chosen):
            assert TIER_CPU not in (pf, df), (name, pf, df)       # the old commit writes CPU rows in parts: not in this form
            assert 0 in (pf, df), (name, pf, df)                  # a pair of the in-place form always has the 5090 on one side (partner<->partner is a flip job only)


def test_the_inplace_form_names_a_cpu_candidate_and_counts_it():
    res, ex, d = _plan("small_cpu_tier_big", flip=False, inplace=True)
    assert sc.PAIR_INPLACE["cpu"] > 0                              # this world offers CPU candidates
    assert any(w == "inplace_cpu" for (_a, _b, w) in ti.book_of(ex).refused)
    # the plain pair form of the same world (no in-place verdict) is the old plan: CPU pairs are allowed there
    res0, ex0, d0 = _plan("small_cpu_tier_big", flip=False, inplace=False)
    assert res0[0].inplace_form is False
    assert any(TIER_CPU in pair for pair in _tiers_of(res0[0]))


def test_the_pair_cap_bounds_the_inplace_plan_and_is_named(monkeypatch):
    full, _ex0, _d0 = _plan("small_flip", flip=False, inplace=True, spares=10_000)
    n_full = len(full[0])
    assert n_full > 0
    monkeypatch.setenv("FLLIPER_FORMHP_PAIR_INPLACE_MAX_PAIRS", "3")
    res, ex, d = _plan("small_flip", flip=False, inplace=True, spares=10_000)
    assert len(res[0]) == min(3, n_full)
    if n_full > 3:
        assert sc.PAIR_INPLACE["cap"] > 0
        assert any(w == "inplace_cap" for (_a, _b, w) in ti.book_of(ex).refused)


def test_an_external_tier_needs_its_free_local_slot_only_with_the_device_buffer_off(monkeypatch):
    name = "full_v100_hot"

    def plan():
        ex = _world(name)
        d = _driver(name, ex)
        d._caps = {k: 0 for k in d._caps}                                         # no free local slot of a V100 tier in any layer (the real _spare_counts reads _caps)
        d._flip_hint, d._inplace_hint = False, True
        return D._plan_compute(d, False), ex, d

    monkeypatch.setenv("FLLIPER_FORMHP_V100_STAGE", "0")                           # the contract before NS4B5 (K1, formhp-v100-directlane-1107)
    res, ex, d = plan()
    assert res[0].inplace_form is True
    for pf, df in _tiers_of(res[0]):
        assert T4 not in (pf, df) and T5 not in (pf, df), (pf, df)               # the V100's LAND converts into a FREE row: none free, no V100 pair
    assert d.skips.get("no_spare", 0) > 0 and ti.book_of(ex).lack and set(ti.book_of(ex).lack) <= {T4, T5}
    monkeypatch.delenv("FLLIPER_FORMHP_V100_STAGE")                                # production (NS4B5): the V100 converts into its device buffer, no free row asked
    res2, ex2, d2 = plan()
    v100 = [c for c in _tiers_of(res2[0]) if T4 in c or T5 in c]
    assert v100, "with the device buffer the hot V100 experts swap although no V100 layer has a free home"
    assert d2.skips.get("no_spare", 0) == 0 or not ti.book_of(ex2).lack


def test_the_other_forms_are_untouched():
    """No in-place verdict -> the plan of every older form is the same object-for-object (the a475dc5e8 goldens run in test_formhp_v100_bpfix_1106)."""
    for name in ("small_flip", "full_v100_hot", "v2_three_cards"):
        spec = SCENARIOS[name]
        flip = bool(spec[9])
        a, ex_a, d_a = _plan(name, flip=flip, inplace=False, spares=3)
        b, ex_b, d_b = _plan(name, flip=flip, inplace=False, spares=3)
        assert [(p.layer, p.swap.promote, p.swap.demote) for p in a[0]] == [(p.layer, p.swap.promote, p.swap.demote) for p in b[0]]
        assert a[0].inplace_form is False and b[0].inplace_form is False
        # an in-place hint with the flip form is no in-place plan (never together)
        c, _ex_c, _d_c = _plan(name, flip=True, inplace=True, spares=3)
        assert c[0].inplace_form is False


# ------------------------------------------------------------------------------------------------------ the verdict
def _chosen(n: int, ns: int, inplace: bool = False, cur=None):
    """A plan taken: ``n`` pairs, ``ns`` no_spare refusals, ``cur`` of them curable by the in-place form (default: all)."""
    c = sc._Chosen([object()] * n)
    c.nospare_refused = ns
    c.nospare_curable = ns if cur is None else cur
    c.inplace_form = inplace
    return c


class _Clock:
    t = 1000.0


@pytest.fixture
def clock(monkeypatch):
    _Clock.t = 1000.0
    monkeypatch.setattr(sc, "time", types.SimpleNamespace(monotonic=lambda: _Clock.t, perf_counter=lambda: _Clock.t))
    return _Clock


def _bare():
    d = D.__new__(D)
    d._inplace_next = False
    return d


def test_a_starved_flip_window_gives_the_next_handover_to_the_inplace_form_and_that_plan_ends_the_turn(clock):
    d = _bare()
    D._pair_form_note(d, _chosen(40, 100), True)         # 100 curable refusals against 40 pairs: ratio 2.5 < 4 -> not starved
    assert d._inplace_next is False
    clock.t += 10
    D._pair_form_note(d, _chosen(5, 100), True)          # the window: 200 refusals against 45 pairs = 4.4 >= 4 and >= 16
    assert d._inplace_next is True and sc.PAIR_INPLACE["starved"] == 1
    D._pair_form_note(d, _chosen(30, 0, inplace=True), False)   # the in-place plan is taken: the turn ends, whatever it carried
    assert d._inplace_next is False and sc.PAIR_INPLACE["plans"] == 1 and sc.PAIR_INPLACE["pairs"] == 30
    clock.t += 10
    D._pair_form_note(d, _chosen(0, 40), True)           # still starving in the window (240 against 45 pairs): the next turn is due again
    assert d._inplace_next is True
    D._pair_form_note(d, _chosen(0, 0, inplace=True), False)    # an empty in-place plan ends the turn too: no lock-in
    assert d._inplace_next is False


def test_the_verdict_is_a_window_not_the_boot(clock):
    d = _bare()
    D._pair_form_note(d, _chosen(1, 400), True)          # starved at once
    assert d._inplace_next is True
    clock.t += 61                                        # the window moved on: the old plan is out of it
    D._pair_form_note(d, _chosen(30, 60), True)          # 60 against 30 pairs: 2 < 4
    assert d._inplace_next is False
    assert sc.pair_inplace_window_s() == 60.0


def test_only_the_curable_refusals_starve_the_form(clock):
    """K1F after READY: the lack is 63 % V100 x16 (t4). The in-place form cannot take it (the V100 LAND needs a FREE slot) -- an in-place turn would only cost the V100 pairs a boundary."""
    d = _bare()
    for _ in range(5):
        D._pair_form_note(d, _chosen(10, 500, cur=0), True)
        clock.t += 5
    assert d._inplace_next is False
    assert sc.PAIR_INPLACE["ns_curable"] == 0 and sc.PAIR_INPLACE["ns_incurable"] == 2500
    D._pair_form_note(d, _chosen(1, 500, cur=300), True)   # curable ones appear: 300 against 51 pairs in the window (5.9 >= 4)
    assert d._inplace_next is True and sc.PAIR_INPLACE["ns_curable"] == 300


def test_a_small_refusal_count_is_no_starvation_and_a_non_flip_plan_gives_no_verdict(clock):
    d = _bare()
    D._pair_form_note(d, _chosen(0, 15), True)           # below STARVE_MIN 16
    assert d._inplace_next is False
    d._inplace_next = True
    D._pair_form_note(d, _chosen(5, 0), False)           # a non-flip plan for another reason (no CPU spare rows): the pending turn stays
    assert d._inplace_next is True


def test_the_switches_turn_the_form_off(monkeypatch, clock):
    d = _bare()
    monkeypatch.setenv("FLLIPER_FORMHP_PAIR_INPLACE_FORM", "0")
    D._pair_form_note(d, _chosen(0, 500), True)
    assert d._inplace_next is False
    monkeypatch.delenv("FLLIPER_FORMHP_PAIR_INPLACE_FORM")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_INPLACE", "0")   # the in-place gates' own switch (formhp-inplace-1111) takes this with it
    assert sc.pair_inplace_form_on() is False
    D._pair_form_note(d, _chosen(0, 500), True)
    assert d._inplace_next is False


def test_thresholds_follow_the_environment(monkeypatch, clock):
    monkeypatch.setenv("FLLIPER_FORMHP_PAIR_INPLACE_STARVE_MIN", "4")
    monkeypatch.setenv("FLLIPER_FORMHP_PAIR_INPLACE_STARVE_RATIO", "2")
    monkeypatch.setenv("FLLIPER_FORMHP_PAIR_INPLACE_WINDOW_S", "5")
    d = _bare()
    D._pair_form_note(d, _chosen(3, 6), True)
    assert d._inplace_next is True and sc.pair_inplace_params() == (64, 4, 2) and sc.pair_inplace_window_s() == 5.0
    clock.t += 6                                         # a 5 s window: the plan is gone
    D._pair_form_note(d, _chosen(3, 1), True)
    assert d._inplace_next is False


# ------------------------------------------------------------------------------------------------------ the curable count of a real admission
def _flip_plan_with(spare_by_tier):
    ex = _world("small_flip")
    d = _driver("small_flip", ex)
    L = len(ex.tables.tier_of)
    d.settings = types.SimpleNamespace(flip=True, idle_push=False)
    d._flip_hint, d._inplace_hint = True, False
    d._spare_counts = lambda tier, cap=None: np.full(L, spare_by_tier(int(tier)), np.int64)
    return D._plan_compute(d, False)[0]


def test_a_lack_on_a_v100_tier_is_not_curable_and_a_lack_on_the_cards_is(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_STAGE", "0")                         # the V100 lacks only exist while a V100 arrival needs a free row (NS4B5 removes the ask)
    none = _flip_plan_with(lambda t: 0)                                  # every arrival lacks a home: V100 arrivals incurable, 5090 / 3080 ones curable
    assert none.nospare_refused > 0 and 0 < none.nospare_curable < none.nospare_refused, (none.nospare_curable, none.nospare_refused)
    only_cards = _flip_plan_with(lambda t: 10_000 if t in (T4, T5) else 0)   # the V100 tiers have homes: what is refused lacks a card home only
    assert only_cards.nospare_refused > 0
    assert only_cards.nospare_curable <= only_cards.nospare_refused
    assert only_cards.nospare_curable > 0
    v100_only = _flip_plan_with(lambda t: 0 if t in (T4, T5) else 10_000)    # only the V100 tiers lack: nothing the in-place form could take
    assert v100_only.nospare_refused > 0 and v100_only.nospare_curable == 0


def test_the_curable_count_is_off_with_the_form_switched_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_STAGE", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PAIR_INPLACE_FORM", "0")
    none = _flip_plan_with(lambda t: 0)
    assert none.nospare_refused > 0 and none.nospare_curable == 0


def test_the_ring_budget_is_a_knob_with_the_old_default(monkeypatch):
    assert sc._ring_extra_budget() == sc.RING_EXTRA_BUDGET == 48
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_RING_EXTRA_BUDGET", "120")
    assert sc._ring_extra_budget() == 120
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_RING_EXTRA_BUDGET", "junk")
    assert sc._ring_extra_budget() == 48
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_RING_EXTRA_BUDGET")
    monkeypatch.setattr(sc, "RING_EXTRA_BUDGET", 3)                       # a module patch still counts (test_formhp_hwing_1104)
    assert sc._ring_extra_budget() == 3


# ------------------------------------------------------------------------------------------------------ the hand-over view
def _view_driver(flip_ready: bool, nxt: bool):
    d = D.__new__(D)
    L = 4
    d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=np.zeros((L, 8), np.int8)), plan_prologue=None,
                                       cold_share=lambda: 0.0, cfg=None)
    d.settings = types.SimpleNamespace(flip=True)
    d.seat_of_tier = {1: 0, 2: 1}
    d.external_seats = ()
    d._inplace_next = nxt
    d.urgent_now = lambda: False
    d.room_now = lambda: False
    d._local_ok = lambda: True
    d._spare_counts = lambda tier, cap=None: np.full(L, 1 if flip_ready else 0, np.int64)
    d._cap = lambda l, t: 10
    d._lookups = lambda: (0, 0)
    d._lookups_at_commit = (0, 0)
    return d


def test_the_handover_view_carries_the_form():
    v = D._plan_view_make_inner(_view_driver(True, False))
    assert v["d_flip"] is True and v["d_inplace"] is False
    v = D._plan_view_make_inner(_view_driver(True, True))
    assert v["d_flip"] is False and v["d_inplace"] is True                     # the turn: no flip, the in-place form
    v = D._plan_view_make_inner(_view_driver(False, True))
    assert v["d_flip"] is False and v["d_inplace"] is False                    # no CPU spare rows: the plain pair form as before, no in-place verdict applies


def test_the_view_stays_a_flip_view_with_the_form_switched_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PAIR_INPLACE_FORM", "0")
    v = D._plan_view_make_inner(_view_driver(True, True))
    assert v["d_flip"] is True and v["d_inplace"] is False


# ------------------------------------------------------------------------------------------------------ instruments
def test_the_window_line_carries_the_refusal_quota_and_the_moves_per_minute(_fe):
    fe, t = _fe
    ti.register_fe(fe)
    ex = type("Ex", (), {})()
    bk = ti.book_of(ex)
    bk.merge_refused({(0, 1, "no_spare"): 80})
    bk.merge_lack({0: 70, 1: 10})
    bk.add_moves([(0, 1, 1, 0, 0, 0)] * 20)
    ti.window_effect(ex, 60.0)
    ln = _line(fe, t)
    assert "refuse_pct[5090|3080]=80" in ln and "moved_per_min[5090|3080]=20" in ln and "no_spare_lack={t0:70,t1:10}" in ln, ln


def _nospare_line(fe, t):
    t["now"] += fe.window_s() + 1.0
    lines = [ln for ln in fe.tick() if f"name={ti.NOSPARE_NAME} " in ln]
    assert len(lines) == 1, lines
    return lines[0]


def test_the_soll_line_reads_quota_and_moves_and_the_form_counters(_fe):
    fe, t = _fe
    ex = type("Ex", (), {})()
    bk = ti.book_of(ex)
    bk.merge_refused({(0, 1, "no_spare"): 80})
    bk.add_moves([(0, 1, 1, 0, 0, 0)] * 20)
    sc.PAIR_INPLACE.update(plans=2, pairs=50, starved=3)
    ti.window_effect(ex, 60.0)
    ln = _nospare_line(fe, t)
    assert "metric=refuse_pct_5090_3080" in ln and "verdict=IMPL_GAP" in ln, ln                         # 80 % refused, 20 moves/min: the Soll is missed
    assert "in_place_plans=2 in_place_pairs=50 starved_flip_plans=3" in ln and "no_spare_5090_3080=80 moved_5090_3080=20" in ln, ln


def test_the_soll_line_is_ok_when_the_quota_falls_and_the_moves_rise(_fe):
    fe, t = _fe
    ex = type("Ex", (), {})()
    bk = ti.book_of(ex)
    bk.merge_refused({(0, 1, "no_spare"): 10})
    bk.add_moves([(0, 1, 1, 0, 0, 0)] * 3000)
    ti.window_effect(ex, 60.0)
    ln = _nospare_line(fe, t)
    assert "verdict=OK" in ln, ln                                                                         # 0.3 % refused, 3000 moves/min
    # the next window counts the window, not the boot
    bk.merge_refused({(0, 1, "no_spare"): 90})
    bk.add_moves([(0, 1, 1, 0, 0, 0)] * 10)
    ti.window_effect(ex, 60.0)
    ln2 = _nospare_line(fe, t)
    assert "no_spare_5090_3080=90 moved_5090_3080=10" in ln2 and "verdict=IMPL_GAP" in ln2, ln2


def test_the_spare_probe_names_homes_quarantine_and_fill_locks():
    ex = _world("small_flip")
    d = _driver("small_flip", ex)
    L = len(ex.tables.tier_of)
    d.settings = types.SimpleNamespace(flip=True, idle_push=False, ring_slots=2)
    d._spare_counts = lambda tier, cap=None: np.array([0, 1, 2, 3] + [2] * (L - 4), np.int64)[:L]
    d._cap = lambda l, t: 30
    d._slotq = {(0, 1): frozenset({3, 4})}
    d._nackq = {}
    d._ring_keep_host = lambda: [2] * L
    txt = D._spare_probe_fmt(d)
    assert txt.startswith("spare_probe={t0:spare=") and "/z=1/" in txt and f"cap={30 * L}" in txt, txt
    assert "t1:" in txt and "/q=2/" in txt.split("t1:")[1].split(",")[0], txt          # the quarantined homes of tier 1 are named
    assert "keep=" in txt


def test_the_summary_tail_names_the_inplace_form(caplog):
    import logging

    from test_formhp_swaprounds_1108 import _driver as bare_driver

    caplog.set_level(logging.INFO, logger=sc.logger.name)
    d = bare_driver()
    sc.PAIR_INPLACE.update(plans=3, pairs=111, starved=5, cpu=7, cap=9)
    ti.book_of(d.executor).now = {b: (1, 0) for b in ti.BOUNDARIES}
    d.tick()
    last = [r.getMessage() for r in caplog.records if "FORMHP-SWAP-SUMMARY" in r.getMessage()][-1]
    assert " inplace_form=plans:3,pairs:111,starved:5,cpu:7,cap:9" in last, last


# ------------------------------------------------------------------------------------------------------ review A3: a dropped in-place plan ends the turn
def test_the_turn_is_spent_at_the_handover_so_a_dropped_inplace_plan_never_repeats_it():
    d = _view_driver(True, True)
    v1 = D._plan_view_make_inner(d)
    assert v1["d_inplace"] is True and v1["d_flip"] is False and d._inplace_next is False and sc.PAIR_INPLACE["turns"] == 1   # the in-place hand-over ...
    # ... its plan comes back None twice (``_take_pre`` stale / ``_pair_take_check`` refused): nothing is taken, ``_pair_form_note`` never runs
    v2 = D._plan_view_make_inner(d)
    v3 = D._plan_view_make_inner(d)
    assert v2["d_flip"] is True and v2["d_inplace"] is False
    assert v3["d_flip"] is True and v3["d_inplace"] is False                 # the next hand-overs are FLIP, whatever became of the in-place plan
    assert sc.PAIR_INPLACE["turns"] == 1


def test_a_new_turn_needs_the_hunger_verdict_of_a_flip_plan_again(clock):
    d = _view_driver(True, True)
    D._plan_view_make_inner(d)                                               # turn spent
    assert d._inplace_next is False
    D._pair_form_note(d, _chosen(1, 400), True)                              # a starved FLIP plan is taken: the verdict opens the next turn
    assert d._inplace_next is True
    assert D._plan_view_make_inner(d)["d_inplace"] is True and d._inplace_next is False


# ------------------------------------------------------------------------------------------------------ review A4: the in-place gates refuse BEFORE build_pair_ops
def _spy_builds(monkeypatch):
    import flliper.srt.layers.moe.formhp_swaps as fs

    calls = []
    orig = fs.build_pair_ops

    def spy(tables, layer, swap, *a, **k):
        calls.append((int(swap.promote_from), int(swap.demote_from)))
        return orig(tables, layer, swap, *a, **k)

    monkeypatch.setattr(fs, "build_pair_ops", spy)
    return calls


def test_a_cpu_candidate_is_refused_before_build_pair_ops(monkeypatch):
    calls = _spy_builds(monkeypatch)
    res, ex, d = _plan("small_cpu_tier_big", flip=False, inplace=True)
    assert sc.PAIR_INPLACE["cpu"] > 0                                         # the world offers CPU candidates ...
    assert all(TIER_CPU not in c for c in calls), [c for c in calls if TIER_CPU in c][:3]   # ... not one of them was built: 0 build_pair_ops calls for a CPU tier
    assert sc.PAIR_INPLACE["post_build"] == 0                                 # and none reached the post-build gate of ``admit``
    assert any(w == "inplace_cpu" for (_a, _b, w) in ti.book_of(ex).refused)  # still named and booked as a refusal


def test_the_candidates_over_the_cap_are_refused_before_build_pair_ops(monkeypatch):
    full_calls = _spy_builds(monkeypatch)
    full, _ex0, _d0 = _plan("small_flip", flip=False, inplace=True, spares=10_000)
    n_full = len(full[0])
    assert n_full > 3
    full_calls.clear()
    monkeypatch.setenv("FLLIPER_FORMHP_PAIR_INPLACE_MAX_PAIRS", "3")
    sc.PAIR_INPLACE["cap"] = sc.PAIR_INPLACE["post_build"] = 0
    res, ex, d = _plan("small_flip", flip=False, inplace=True, spares=10_000)
    assert len(res[0]) == 3
    assert sc.PAIR_INPLACE["cap"] > 0 and sc.PAIR_INPLACE["post_build"] == 0   # refused on the tiers, never built
    assert len(full_calls) < 3 + sc.PAIR_INPLACE["cap"] + 40                   # (sanity: builds stop with the cap, they do not run on for every candidate)


# ------------------------------------------------------------------------------------------------------ review A5: the Soll quota leaves inplace_* out, the verdict is a median
def test_the_soll_quota_leaves_out_the_inplace_gates(_fe):
    fe, t = _fe
    ex = type("Ex", (), {})()
    bk = ti.book_of(ex)
    bk.merge_refused({(0, 1, "no_spare"): 10, (0, 3, "inplace_cpu"): 500, (0, 1, "inplace_cap"): 500})
    bk.add_moves([(0, 1, 1, 0, 0, 0)] * 90)
    ti.window_effect(ex, 60.0)
    ln = _nospare_line(fe, t)
    assert "metric=refuse_pct_5090_3080 p50=10.0" in ln, ln                      # 10 refused / (10 + 90 moved): the 1000 inplace_* refusals are no lack of a home
    assert "inplace_refused_5090_3080=1000" in ln, ln


def test_the_verdict_is_the_median_of_the_windows_not_one_window(_fe):
    fe, t = _fe
    ex = type("Ex", (), {})()
    bk = ti.book_of(ex)
    lines = []
    # five windows: good (quota 0.2 %, 3000 moves/min), good, BAD (quota 90 %, 10 moves/min), good, BAD -- a single window would say IMPL_GAP at the 3rd and 5th
    for ref, mv in [(5, 3000), (5, 3000), (90, 10), (5, 3000), (90, 10)]:
        bk.merge_refused({(0, 1, "no_spare"): ref})
        bk.add_moves([(0, 1, 1, 0, 0, 0)] * mv)
        ti.window_effect(ex, 60.0)
        lines.append(_nospare_line(fe, t))
    assert "verdict=OK" in lines[0] and "verdict=OK" in lines[2] and "verdict=OK" in lines[4], lines[2]
    assert "median_of_5_window(s)" in lines[4], lines[4]      # the FE line carries spaces as underscores
    assert ti._median([1.0, 3.0, 2.0]) == 2.0 and ti._median([1.0, 4.0]) == 2.5
    ti._NS_HIST.clear()
    for ref, mv in [(90, 10), (90, 10), (5, 3000)]:                               # two bad of three: the median is bad
        bk.merge_refused({(0, 1, "no_spare"): ref})
        bk.add_moves([(0, 1, 1, 0, 0, 0)] * mv)
        ti.window_effect(ex, 60.0)
        last = _nospare_line(fe, t)
    assert "verdict=IMPL_GAP" in last, last


# ------------------------------------------------------------------------------------------------------ DAZU: the V100 -> V100 ring park (job.v2v)
def _nocpu():
    import test_formhp_nocpu_1108 as N

    return N


def test_a_v100_short_of_spares_parks_on_a_free_home_of_the_slower_v100_not_the_cpu(monkeypatch):
    N = _nocpu()
    for k in list(sc.RING_PARK):
        sc.RING_PARK[k] = 0
    sc.RING_V2V["parks"] = 0
    monkeypatch.setattr(sc, "_ring_room_wanted", lambda drv: True)               # (no fill: only the park)
    have = {0: [2, 2], N.TH3080: [2, 2], N.T4: [0, 2], N.T5: [5, 5]}              # the x16 has NO spare in layer 0, the x4 holds 5 (3 above its seed)
    d = N._relay_world(have)
    d._cpu_row_for = lambda l, e, taken: (500 + e, False)
    mv = N._fill(d)
    v2v = [m for m in mv if m[2] == N.T4]
    assert len(v2v) == 2 and all(m[4] == N.T5 and m[0] == 0 for m in v2v)         # the x16's two coldest -> the x4's free homes, no CPU row
    assert sc.RING_V2V["parks"] == 2 and sc.RING_PARK["cpu_no_path"] == 0
    assert len({(m[0], m[4], m[5]) for m in v2v}) == 2                            # each parked expert its own home
    # mutant / bisect: the switch off -> the old CPU park
    for k in list(sc.RING_PARK):
        sc.RING_PARK[k] = 0
    sc.RING_V2V["parks"] = 0
    monkeypatch.setenv("FLLIPER_FORMHP_RING_V2V_PARK", "0")
    d = N._relay_world(have)
    d._cpu_row_for = lambda l, e, taken: (500 + e, False)
    mv = N._fill(d)
    assert all(m[4] == TIER_CPU for m in mv if m[2] == N.T4) and sc.RING_PARK["cpu_no_path"] == 2 and sc.RING_V2V["parks"] == 0


def test_the_v2v_park_goes_only_to_a_slower_v100_and_needs_the_lane_admissions(monkeypatch):
    N = _nocpu()
    monkeypatch.setattr(sc, "_ring_room_wanted", lambda drv: True)
    # the x4 (last in the order) short of spares: no slower V100 -> the CPU row as before
    have = {0: [2, 2], N.TH3080: [2, 2], N.T4: [5, 5], N.T5: [0, 2]}
    d = N._relay_world(have)
    d._cpu_row_for = lambda l, e, taken: (500 + e, False)
    mv = N._fill(d)
    assert [m for m in mv if m[2] == N.T5] and all(m[4] == TIER_CPU for m in mv if m[2] == N.T5)
    # the x16 short, the x4 free but its seat's DOWN share is used up: the CPU row (never an unbounded v2v)
    have2 = {0: [2, 2], N.TH3080: [2, 2], N.T4: [0, 2], N.T5: [5, 5]}
    d2 = N._relay_world(have2)
    d2._cpu_row_for = lambda l, e, taken: (500 + e, False)
    mv2 = sc.CascadeSwapDriver._ring_moves(d2, lambda seat: True, lambda seat: True, lambda seat: seat != 3)
    assert all(m[4] == TIER_CPU for m in mv2 if m[2] == N.T4)


# ------------------------------------------------------------------------------------------------------ review A1: the device buffer on a Marlin card
from test_formhp_cpuswap_1026 import nv  # noqa: E402,F401  (module fixture: the synthetic NVFP4 boot)


def _peer(nv):
    import torch as _t
    from flliper.srt import formhp_construct as fc
    from flliper.srt.formhp_placement import TIER_PEER1
    from test_formhp_construct_nvfp4_wp11b import _clone_marlin

    boot, _src, gpu, _cpu = nv
    arenas = fc.MarlinArenas({l: _clone_marlin(b) for l, b in gpu[TIER_PEER1].blocks.items()})
    codec = sc.MarlinPayloadCodec.from_block(arenas.blocks[0])
    mb = sc.SwapMailbox(_t.zeros(sc.SwapMailbox.bytes_needed(codec, 4), dtype=_t.uint8), codec, 4)
    tm = boot.tier_map()
    data = sc.PeerSwapData(mb, arenas, TIER_PEER1, 0, tm)
    tier_of = tm.tier_of.numpy()
    mine = [e for e in range(tier_of.shape[1]) if int(tier_of[0, e]) == TIER_PEER1]
    inc = [e for e in range(tier_of.shape[1]) if int(tier_of[0, e]) == 0][0]
    host_blk = gpu[0].blocks[0]
    mb.put_block_run(0, sc.DOWN, 0, 7, 0, [inc], host_blk, [int(tm.slot_of[0, inc])])
    home = int(tm.slot_of[0, mine[0]])                                          # OCCUPIED by mine[0], which leaves at the COMMIT of this job
    return data, arenas, mb, tm, inc, home, host_blk, boot


def _rows(arenas, host_blk, tm, inc, home):
    import torch as _t

    got = {f: sc._bytes2d(getattr(arenas.blocks[0], f))[home].clone() for f in sc.MARLIN_FIELDS}
    want = {f: sc._bytes2d(getattr(host_blk, f))[int(tm.slot_of[0, inc])].clone() for f in sc.MARLIN_FIELDS}
    return got, want, _t


def test_a_pair_land_stages_in_a_device_buffer_and_the_commit_copies_device_to_device(nv):
    from flliper.srt.formhp_placement import TIER_PEER1

    data, arenas, mb, tm, inc, home, host_blk, _boot = _peer(nv)
    got0, want, torch_ = _rows(arenas, host_blk, tm, inc, home)
    assert not all(torch_.equal(got0[f], want[f]) for f in got0)                # the home holds ANOTHER expert
    cells = np.asarray([(0, inc, TIER_PEER1, home, 0)], np.int32)
    data.land(cells, 7)                                                           # a pair cell: the named slot is the home of a leaving expert
    assert (7, 0, inc) in data._pstage and data.stats["staged_pair"] == 1 and data._pstage_bytes == mb.stride
    got1, _w, _t = _rows(arenas, host_blk, tm, inc, home)
    assert all(torch_.equal(got0[f], got1[f]) for f in got0)                      # the HOME is untouched until the COMMIT (rounds still read the leaving expert there)
    assert (7, 0, inc) not in data._landed                                        # and it is NOT 'landed in a spare': a flip-only COMMIT would skip its bytes
    mb.invalidate(0, sc.DOWN, 0, 1)                                               # the COMMIT must not read the DOWN slot again: no H2D at the round start
    data.commit(np.asarray([(0, inc, TIER_PEER1, home, -1)], np.int32), 7)
    got2, want2, _t2 = _rows(arenas, host_blk, tm, inc, home)
    assert all(torch_.equal(got2[f], want2[f]) for f in got2)                     # the incoming expert's bytes are in the home now
    assert data.stats["staged_commit"] == 1 and not data._pstage and data._pstage_bytes == 0


def test_a_staged_pair_of_a_dropped_job_is_released_at_the_next_commit(nv):
    from flliper.srt.formhp_placement import TIER_PEER1

    data, arenas, mb, tm, inc, home, host_blk, _boot = _peer(nv)
    data.land(np.asarray([(0, inc, TIER_PEER1, home, 0)], np.int32), 7)
    assert data._pstage
    data.commit(np.asarray([], np.int32).reshape(0, 5), 9)                       # a LATER job's COMMIT: job 7 never committed (dropped by the host)
    assert not data._pstage and data._pstage_bytes == 0
    got, want, torch_ = _rows(arenas, host_blk, tm, inc, home)
    assert not all(torch_.equal(got[f], want[f]) for f in got)                    # and its bytes never reached the home


def test_the_pair_stage_is_bounded_by_the_cards_staging_room_and_switchable(nv, monkeypatch):
    from flliper.srt.formhp_placement import TIER_PEER1

    data, arenas, mb, tm, inc, home, host_blk, _boot = _peer(nv)
    monkeypatch.setattr(sc, "staging_room_bytes", lambda dev: int(mb.stride) // 2)   # the card's booked staging room < one row
    with pytest.raises(sc.FormhpControlError, match="staging room"):
        data.land(np.asarray([(0, inc, TIER_PEER1, home, 0)], np.int32), 7)
    assert not data._pstage
    monkeypatch.undo()
    data2, _a2, _m2, _t2, inc2, home2, _hb2, _b2 = _peer(nv)
    monkeypatch.setenv("FLLIPER_FORMHP_PAIR_STAGE", "0")
    with pytest.raises(sc.FormhpControlError, match="pair job without a free row"):   # the old named refusal (nothing staged, the host's NACK path)
        data2.land(np.asarray([(0, inc2, TIER_PEER1, home2, 0)], np.int32), 7)


def test_the_host_lands_the_pair_cells_of_the_marlin_cards_for_every_non_flip_pair_job(monkeypatch):
    d = D.__new__(D)
    d.external_seats = ()
    job = types.SimpleNamespace(inplace_form=True, flip=False, down=[(0, 3, 5, 7, 0, 11)], bdown=[], moves=[(5, 7, 0, 11, 1, 22)])
    assert D._pair_land_cells(d, job) == [(5, 7, 1, 22, 3)]                       # (layer, expert, 3080 tier, the occupied home, mailbox slot k)
    job.inplace_form = False
    assert D._pair_land_cells(d, job) == [(5, 7, 1, 22, 3)]                       # Review A1': the plain non-flip pair job too (its 3080 half used to land at the round start, 0.24 ms per expert)
    job.flip = True
    assert D._pair_land_cells(d, job) == []                                       # a flip job lands in spares through its own LAND (``_send_land``'s flip cells)
    job.flip = False
    monkeypatch.setenv("FLLIPER_FORMHP_PAIR_STAGE", "0")
    assert D._pair_land_cells(d, job) == []
    monkeypatch.delenv("FLLIPER_FORMHP_PAIR_STAGE")
    d.external_seats = (2,)
    job.down = [(2, 4, 5, 8, 0, 12), (0, 3, 5, 7, 0, 11)]
    job.moves = [(5, 8, 0, 12, 4, 30), (5, 7, 0, 11, 1, 22)]
    assert sorted(D._pair_land_cells(d, job)) == [(5, 7, 1, 22, 3), (5, 8, 4, 30, 4)]   # an external seat's cell as always, plus the 3080's


def test_a_marlin_cards_bar1_pair_half_is_no_land_cell_but_a_v100s_is(monkeypatch):
    """Review A5: the peer's ``land_bar`` refuses a PAIR cell (a BAR1 row is the card's own VRAM and lands device to device at the COMMIT): a 3080's ``bdown`` item must not be named in the LAND,
    or the whole job is NACKed. An external seat's lane half (its hook stages) stays."""
    d = D.__new__(D)
    d.external_seats = (2,)
    job = types.SimpleNamespace(inplace_form=False, flip=False, down=[], moves=[(5, 7, 0, 11, 1, 22), (5, 8, 0, 12, 4, 30)],
                                bdown=[(0, 3, 5, 7, 0, 11), (2, 4, 5, 8, 0, 12)])
    cells = D._pair_land_cells(d, job)
    assert cells == [(5, 8, 4, 30, sc.BAR_K0 + 4)], cells                           # only the V100's lane cell


def test_the_inplace_stage_cap_is_the_buffer_one_card_may_be_asked_for(monkeypatch):
    d = types.SimpleNamespace(mailbox=types.SimpleNamespace(stride=2_764_824))     # one NVFP4 expert row (FORMHP-V100-ROOM: 2764824 B)
    assert sc.pair_inplace_stage_cap(d) == (96 << 20) // 2_764_824 == 36
    monkeypatch.setenv("FLLIPER_FORMHP_PAIR_INPLACE_STAGE_MIB", "12")
    assert sc.pair_inplace_stage_cap(d) == 4
    assert sc.pair_inplace_stage_cap(types.SimpleNamespace()) == 64               # a bare driver: MAX_PAIRS


# ------------------------------------------------------------------------------------------------------ RUNCAD / PATH by form
def test_runcad_reads_part_ms_and_card_ms_by_commit_form():
    from flliper.srt.speculative import formhp_df_run as dfr

    me = types.SimpleNamespace()
    me.__dict__["_pause_form_ms"] = [("flip", 6.0), ("flip", 8.0), ("inplace", 2.0), ("inplace", 3.0), ("plain", 40.0)]
    me.__dict__["_pause_round_form"] = {10: "flip", 20: "flip", 30: "inplace", 40: "inplace", 50: "plain"}
    drv = types.SimpleNamespace(pause_card_rounds=[10, 20, 30, 40, 50], pause_card_ms=[1.0, 3.0, 0.2, 0.4, 25.0])
    txt = dfr.DfRun._runcad_by_form(me, drv)
    assert "form_part_ms={flip:8.0/8.0(n=2),inplace:3.0/3.0(n=2),plain:40.0/40.0(n=1)}" in txt, txt
    assert "form_card_ms={flip:3.0/3.0(n=2),inplace:0.4/0.4(n=2),plain:25.0/25.0(n=1)}" in txt, txt
    assert dfr.DfRun._runcad_by_form(types.SimpleNamespace(), types.SimpleNamespace()).startswith("form_part_ms={} form_card_ms={}")


# ------------------------------------------------------------------------------------------------------ swap-cascade-p1 host_experts_med n=0
def _p1_line(fe, t):
    t["now"] += fe.window_s() + 1.0
    lines = [ln for ln in fe.tick() if f"name={sc.P1_FE} " in ln]
    assert len(lines) == 1, lines
    return lines[0]


def test_p1_a_window_without_a_sampled_decode_round_is_no_data_not_a_miss(_fe):
    """BASIS-7 0cee32686d / DL1B5 / BC1B5: ``swap-cascade-p1 ... n=0 target=25.0 verdict=IMPL_GAP`` -- no sample read as p90 0.00 < 25."""
    fe, t = _fe
    sc._p1_register(fe)
    fe.set_active(sc.P1_FE, 1)
    fe.count(sc.P1_FE, "jobs", 4.0)
    fe.count(sc.P1_FE, "window_s", 60.0)
    ln = _p1_line(fe, t)
    assert "n=0" in ln and "verdict=NO_DATA" in ln and "IMPL_GAP" not in ln, ln
    assert "jobs_per_min=3.9" in ln or "jobs_per_min=4.0" in ln, ln                                        # the cascade's life sign rides beside it


def test_p1_every_graphclock_interval_with_decode_rows_is_one_sample(_fe):
    """The recorder pushes the interval's median distinct host experts when the GRAPHCLOCK interval closes (``_on_clock_core``) -- the summary used to read only the LAST interval."""
    from flliper.srt import formhp_tier_cost as tc

    fe, t = _fe
    sc._p1_register(fe)
    fe.set_active(sc.P1_FE, 1)
    rec = tc.TierCostRecorder("k", layers=2, top_k=1, max_decode_rows=8, every=1, path="/nonexistent/x.json")
    for vals in ([30, 40, 35], [], [50, 52]):                                  # three intervals: one idle in the middle
        rec._host_l = list(vals)
        rec._on_clock_core([], [], [])
        rec._reset()
    f = fe._FEATURES[sc.P1_FE]
    assert f.samples["metric"] == [35.0, 51.0], f.samples                      # 2 samples (the idle interval gave none), not 0 or 1
    assert rec._p1_fed is True
    ln = _p1_line(fe, t)
    assert "verdict=OK" in ln and "n=2" in ln, ln
    # the summary-time read does not add the last interval a second time
    class _D:
        disabled = None
        jobs_done = 0
        skips = {}
        executor = types.SimpleNamespace()
        seats_off = ()

        def partner_free_homes(self):
            return {}

    tc.arm(rec)
    try:
        rec.last_host_stats = (99.0, 99)
        D._p1_effect(_D(), 60.0, 0)
    finally:
        tc.disarm()
    assert 99.0 not in fe._FEATURES[sc.P1_FE].samples.get("metric", [])


def test_p1_a_recorder_without_the_clock_push_still_feeds_the_summary_read(_fe):
    from flliper.srt import formhp_tier_cost as tc

    fe, t = _fe
    rec = tc.TierCostRecorder("k", layers=2, top_k=1, max_decode_rows=8, every=1, path="/nonexistent/x.json")
    rec.last_host_stats = (31.0, 40)                                           # a double / an old recorder: no ``_p1_fed``
    tc.arm(rec)
    try:
        class _D:
            disabled = None
            jobs_done = 0
            skips = {}
            executor = types.SimpleNamespace()
            seats_off = ()

            def partner_free_homes(self):
                return {}

        D._p1_effect(_D(), 60.0, 0)
    finally:
        tc.disarm()
    assert fe._FEATURES[sc.P1_FE].samples["metric"] == [31.0]


def test_source_pins():
    import inspect

    src = inspect.getsource(sc)
    assert "d_inplace=inplace_turn" in src and "self._pair_form_note(chosen, flip)" in src
    assert 'chosen.inplace_form = inplace_form' in src and "def _spare_probe_fmt" in src
    assert 'why_ = "inplace_cpu"' in src and 'why_ = "inplace_cap"' in src and "if cap_gate:" in src
    assert "form={'inplace' if getattr(job, 'inplace_form', False) else 'plain'}" in src and "job.inplace_form = bool(getattr(chosen" in src
    assert "def _nospare_curable" in src and "_pair_land_cells" in inspect.getsource(sc.CascadeSwapDriver._plan_compute_inner) and "chosen.nospare_curable = int(_ns_cur[0])" in src
    assert "_why[0] = \"inplace_cpu\"" in src and "if cap_gate:" in src and "def stage_pairs" in src and "staged_items" in src
    assert "formhp-nospare-b5-1113 (review A3)" in src and "form=flip" in src
    assert "_p1_verdict" in src and "observe(\"swap-cascade-p1\"" in inspect.getsource(__import__("flliper.srt.formhp_tier_cost", fromlist=["x"]))
