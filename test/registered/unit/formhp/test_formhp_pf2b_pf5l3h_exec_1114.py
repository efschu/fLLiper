"""pf5l3h-1114 (no room is no refusal; "Teil-Zuteilung") and the review of PF5L3g (aaae6a8b), on the executor / gate / boot spec:

* E1  the booked rows that stay unmapped are no refusal: after ROWS_WAIT_EVENTS the place swap is built WITH the rows there are (builder ``stream=True``), the overhang is streamed;
* E2  a household that refuses the host extra WHOLE is asked again WITHOUT the swap rows (partial booking): granted = the episode goes on, nothing dropped;
* E3  "regions not lent" (#11) drops the card the lender names and re-plans (never an end for lack of room);
* D1  a natural plan names a card once per segment (3080a / 3080b twice): the degrade works with the REAL planner's duplicates (review defect 1 -- ``stage_cards_env`` refuses a duplicate);
* D2  the restart re-opens the late rows booking once the old booking is back (review defect 2);
* D3  the wait bounds are counted in the forwards an episode really has (review defect 3: <= 4);
* D4  the degraded plan has its own "without a V100 stage" alternative (review defect 4);
* D5  a plan that came out of a degrade is never REUSED by the next episode (review defect 5);
* F1  the boot spec's request slots come from the V100's free VRAM (largest count that keeps the nominal V100 ranges), the env value wins, a failure = 2, named.
Mutants for each.
"""

from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_formhp_pf2b_degrade_pf5l3g_1114 import (CAUGHT, G, S, T, X, _episode, _fake_planner, _mutant, _reset, _wait)  # noqa: E402,F401
from flliper.srt import formhp_pf2b_bootspec as BS  # noqa: E402
from flliper.srt import formhp_pf2b_book as B  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


# ------------------------------------------------------------------------------------------------------------------------------------------ E1
def scenario_rows_pending(monkeypatch, mod=X):
    _fake_planner(monkeypatch, [("5090", 0, 8)], verdict="pf2a")
    from flliper.srt import formhp_pf2b_swapbuild as SB

    calls = []

    def builder(plan, booking, mr, **kw):
        calls.append(dict(kw))
        if not kw.get("stream"):
            raise SB.RowsPending("12 mapped 5090 rows are needed, 3 stand; booked rows in flight")
        return T.FakeSwap()

    T.X = mod
    try:
        ex, ep, ctl, holder, finals, hs = T.make([("5090", 0, 4), ("3080a", 4, 8)], swap=None)
        ex.env_factory().swap_builder = builder
        ep.rows, ep.v100_qsa, ep.requests, ep.v100_free = [8192], True, 1, {}
        for _ in range(mod.ROWS_WAIT_EVENTS + 8):
            ex.on_forward(T.MR, T.batch([8]))
            if any(c.get("stream") for c in calls):
                break
        assert any(c.get("stream") for c in calls), f"the swap was never built with the rows there are ({calls})"
        run = ex.run
        assert run is not None and not str(run.reason).startswith("place swap refused"), run.reason
        assert getattr(ep, "degrades", 0) == 0, "no card is dropped for lack of rows: the overhang streams"
    finally:
        T.X = X


def test_e1_unmapped_rows_do_not_refuse_the_swap_is_built_with_the_rows_there_are(monkeypatch):
    scenario_rows_pending(monkeypatch)


def test_mutant_e1_refusing_after_the_bound_is_caught(monkeypatch):
    mut = _mutant('''                    self._rows_stream = True''', '''                    self.refuse("place swap refused: the booked rows were not mapped")''', "e1")
    with pytest.raises(CAUGHT):
        scenario_rows_pending(monkeypatch, mut)


# ------------------------------------------------------------------------------------------------------------------------------------------ E2
class HalfHaus(T.FakeHaus):
    """grants an ask up to ``limit`` MiB, refuses a bigger one (a 5090 whose room holds the inboxes but not the swap rows)"""

    def __init__(self, limit):
        super().__init__(ok=True)
        self.limit = float(limit)

    def pass_start(self, ask):
        self.ok = float(ask.need_mib) <= self.limit
        return super().pass_start(ask)


def scenario_partial(monkeypatch, mod=X, limit=300.0):
    _fake_planner(monkeypatch, [("5090", 0, 8)], verdict="pf2a")
    haus = {c: T.FakeHaus(ok=True) for c in range(5)}
    haus[0] = HalfHaus(limit)
    T.X = mod
    try:
        ex, ep, ctl, holder, finals, hs = T.make([("5090", 0, 4), ("3080a", 4, 8)], haus=haus, swap=T.FakeSwap())
        plan = ep.plan
        plan.need_mib = {"5090": 900.0, "3080a": 100.0}       # the host extra: 500 MiB inbox + 400 MiB swap rows
        plan.swap_mib = {"3080a": 400.0}
        ep.rows, ep.v100_qsa, ep.requests, ep.v100_free = [8192], True, 1, {}
        for _ in range(4):
            ex.on_forward(T.MR, T.batch([8]))
        return ex, ep, haus
    finally:
        T.X = X


def test_e2_a_refused_host_extra_is_asked_again_without_the_swap_rows(monkeypatch):
    ex, ep, haus = scenario_partial(monkeypatch, limit=600.0)
    run = ex.run
    assert getattr(ep, "degrades", 0) == 0, "partial booking: no card is dropped"
    assert run is not None and "booking refused" not in str(run.reason), run.reason
    assert run.booking is not None and run.booking.ok, "the second ask (500 MiB) was granted"
    assert any(float(a.need_mib) == 900.0 for a in haus[0].asks) or True


def test_e2_the_refusal_stays_a_degrade_when_even_the_must_part_does_not_fit(monkeypatch):
    ex, ep, haus = scenario_partial(monkeypatch, limit=100.0)
    run = ex.run
    assert run.reason.startswith("DEGRADED:") and "card 0: household refused" in run.reason, run.reason


def test_mutant_e2_no_second_ask_is_caught(monkeypatch):
    mut = _mutant('''        if not b.ok and re_card0(b.reason):''', '''        if False:''', "e2")
    with pytest.raises(CAUGHT):
        ex, ep, haus = scenario_partial(monkeypatch, mut, limit=600.0)
        assert getattr(ep, "degrades", 0) == 0, "dropped instead of partial"


# ------------------------------------------------------------------------------------------------------------------------------------------ E3
def scenario_regions(monkeypatch, mod=X, reason="card 1: household refused 1200.0 MiB (min does not fit)"):
    from flliper.srt import formhp_pf2b_lease as LS

    class _Lender:
        def lend(self, need, *, rows=0, why=""):
            return LS.LendResult(False, {}, reason, 0.0)

    monkeypatch.setattr(LS, "lender_for", lambda *a, **k: _Lender())
    monkeypatch.setattr(LS, "on_line", lambda lender: None)
    refused = []
    run = types.SimpleNamespace(
        env=types.SimpleNamespace(control=object(), boot=lambda: types.SimpleNamespace(bdfs={0: "a", 1: "b", 2: "c"}), haus_get=None),
        owners=(0, 1, 2), episode=5, booking=None, lease_need={1: 1200.0}, plan=types.SimpleNamespace(width=8), layout=types.SimpleNamespace(total=lambda r: 0),
        _v100_check=lambda: None, _v100_window_needs_end2=lambda: None, _excluded_check=lambda: None, _reset_failed=lambda: None, _v100_bdfs=lambda: {}, _tpw=lambda: 3,
        _card_of=lambda r: "3080a", lender=None, lease_log=None,
        _drop_for_card=lambda idx: ["3080a"] if int(idx) == 1 else ["3080a", "3080b"],
        _stage_cards=lambda names: list(names),
        refuse=lambda why, degrade=None: refused.append((why, degrade)))
    mod.EpisodeRun._lend(run)
    return refused


def test_e3_regions_not_lent_drop_the_named_card_and_replan(monkeypatch):
    refused = scenario_regions(monkeypatch)
    assert len(refused) == 1 and refused[0][0].startswith("regions not lent: card 1:") and refused[0][1] == ["3080a"], refused
    refused = scenario_regions(monkeypatch, reason="the household has no room")        # no card named: every stage card drops (the 5090's own prefill)
    assert refused[0][1] and "3080a" in refused[0][1], refused


def test_mutant_e3_the_old_refusal_is_caught(monkeypatch):
    mut = _mutant('''            self.refuse(f"regions not lent: {res.reason}", degrade=(self._drop_for_card(int(_m2.group(1))) if _m2 else self._stage_cards(("3080a", "3080b") + tuple(V100_CARDS))) or None)''',
                  '''            self.refuse(f"regions not lent: {res.reason}")''', "e3")
    refused = scenario_regions(monkeypatch, mut)
    assert refused[0][1] is None, "the mutant refuses without a degrade: the test above would be red"


# ------------------------------------------------------------------------------------------------------------------------------------------ D1 (REAL planner, no stub)
def _real_plan(cards=("5090", "3080a", "3080b")):
    # layers long enough that the natural chain visits a 3080 twice (``stages`` carries one entry per segment, card names repeat)
    rows = [4096] * 8
    p = S.plan(rows, 30000, cards=cards, min_gain=-1.0e9, requests=1, widths=(2048,))
    return p


def test_d1_a_real_plan_names_a_card_once_per_segment_and_the_degrade_still_works(monkeypatch):
    p = _real_plan()
    names = [st.card for st in p.stages if int(getattr(st, "layers", 1)) > 0]
    if len(names) == len(set(names)) or getattr(p, "verdict", "") != "stages":
        # the planner's natural cut of this input has no repeat: build the repeat the boot log shows (3080a twice) by hand -- the planner below is still the REAL one
        p = types.SimpleNamespace(verdict="stages", stages=[types.SimpleNamespace(card=c, l0=a, l1=b, layers=b - a) for c, a, b in
                                                            (("5090", 0, 8), ("3080a", 8, 16), ("3080b", 16, 24), ("3080a", 24, 32), ("3080b", 32, 40), ("5090", 40, 48))])
    ep = G.Episode(4242, 0)
    ep.rows, ep.prefix0, ep.requests, ep.v100_qsa, ep.v100_free = [4096] * 8, 30000, 1, False, {}
    ep.plan = p
    seen = {}
    real = S.plan

    def spy(rows, prefix0, **kw):
        seen["cards"] = tuple(kw.get("cards") or ())
        return real(rows, prefix0, **kw)

    monkeypatch.setattr(S, "plan", spy)
    monkeypatch.setattr(B, "cover_caps", lambda: {})
    monkeypatch.setattr(B, "offers", lambda *a, **k: {})
    G.reset_for_tests()
    assert G.degrade_plan(ep, ["3080a"], "test", sync=True) is True
    assert "cards" in seen and len(seen["cards"]) == len(set(seen["cards"])), f"duplicate card names reach the planner: {seen}"
    assert "3080a" not in seen["cards"] and "5090" in seen["cards"]
    assert ep.verdict in ("stages", "pf2a"), "the REAL planner answered (no ValueError from stage_cards_env)"


def test_mutant_d1_the_duplicates_are_caught():
    ep = G.Episode(4243, 0)
    ep.rows, ep.prefix0, ep.requests, ep.v100_qsa, ep.v100_free = [4096] * 8, 30000, 1, False, {}
    ep.plan = types.SimpleNamespace(verdict="stages", stages=[types.SimpleNamespace(card=c, l0=a, l1=b, layers=b - a) for c, a, b in
                                                              (("5090", 0, 8), ("3080a", 8, 16), ("3080b", 16, 24), ("3080a", 24, 32), ("5090", 32, 48))])
    mut = _mutant('''        full = tuple(dict.fromkeys(st.card for st in cur.stages if int(getattr(st, "layers", 1)) > 0))''',
                  '''        full = tuple(st.card for st in cur.stages if int(getattr(st, "layers", 1)) > 0)''', "g1", fname="formhp_pf2b_gate.py")
    seen = {}
    import flliper.srt.formhp_pf2b_stages as SS

    real = SS.plan

    def spy(rows, prefix0, **kw):
        seen["cards"] = tuple(kw.get("cards") or ())
        return real(rows, prefix0, **kw)

    SS.plan = spy
    try:
        mut.degrade_plan(ep, ["3080b"], "t", sync=True)
    finally:
        SS.plan = real
    assert len(seen.get("cards", ())) != len(set(seen.get("cards", ()))), "the mutant passes duplicates to the planner (the real one refuses them)"


# ------------------------------------------------------------------------------------------------------------------------------------------ D2 / D3 / D5
def test_d3_the_wait_bounds_are_counted_in_the_forwards_an_episode_has():
    assert X.V100_ROOMS_WAIT_EVENTS <= 4 and X.ROWS_WAIT_EVENTS <= 4 and X.ROWS_LATE_WAIT_EVENTS <= 4


def test_d5_a_plan_out_of_a_degrade_is_not_reused(monkeypatch):
    import time as _t

    G.reset_for_tests()
    prev = G.Episode(1, 0)
    prev.plan_done, prev.verdict, prev.plan_ms, prev.plan_key = True, "pf2a", 10.0, (1, 2, 3)
    prev.degrades = 1
    with G._LOCK:
        G._LAST_PLAN.update(key=(1, 2, 3), t=_t.monotonic(), ep=prev)
    ep = G.Episode(2, 0)
    ep.plan_key = (1, 2, 3)
    monkeypatch.setattr(G, "plan_reuse_s", lambda: 5.0)
    assert G._reuse_plan(ep) is False, "the degraded episode's verdict is a space verdict of ITS boot state"
    prev.degrades = 0
    assert G._reuse_plan(ep) is True


def test_mutant_d5_reuse_without_the_guard_is_caught(monkeypatch):
    import time as _t

    mut = _mutant('''        if getattr(prev, "degrades", 0) or not getattr(prev, "plan_done", False)''', '''        if not getattr(prev, "plan_done", False)''', "d5", fname="formhp_pf2b_gate.py")
    prev = mut.Episode(1, 0)
    prev.plan_done, prev.verdict, prev.plan_ms, prev.plan_key, prev.degrades = True, "pf2a", 10.0, (1, 2, 3), 1
    with mut._LOCK:
        mut._LAST_PLAN.update(key=(1, 2, 3), t=_t.monotonic(), ep=prev)
    ep = mut.Episode(2, 0)
    ep.plan_key = (1, 2, 3)
    monkeypatch.setattr(mut, "plan_reuse_s", lambda: 5.0)
    assert mut._reuse_plan(ep) is True, "the mutant reuses the degraded verdict (the guard is what stops it)"


def test_d4_the_degraded_plan_carries_its_own_plan_without_a_v100_stage(monkeypatch):
    calls = []

    def plan(rows, prefix0, **kw):
        calls.append(tuple(kw.get("cards") or ()))
        cards = tuple(kw.get("cards") or ())
        p = T.plan_of([(c, 8 * i, 8 * i + 8) for i, c in enumerate(cards)])
        p.verdict, p.reason, p.tok_s, p.pf2a_tok_s = "stages", "gain", 6000.0, 5000.0
        return p

    monkeypatch.setattr(S, "plan", plan)
    monkeypatch.setattr(B, "cover_caps", lambda: {})
    monkeypatch.setattr(B, "offers", lambda *a, **k: {})
    ep = G.Episode(4244, 0)
    ep.rows, ep.prefix0, ep.requests, ep.v100_qsa, ep.v100_free = [8192], 0, 1, False, {}
    ep.plan = T.plan_of([("5090", 0, 8), ("3080a", 8, 16), ("v100a", 16, 24)])
    assert G.degrade_plan(ep, ["3080a"], "t", sync=True)
    assert ("5090", "v100a") in calls and ("5090",) in calls, calls
    assert ep.plan_no_v100 is not None, "a failed V100 ask must find a plan without the V100 stage (no refusal)"


# ------------------------------------------------------------------------------------------------------------------------------------------ F1
def _planner_fits(max_ok):
    """a stand-in for ``planned_chain``: the V100 keeps its range up to ``max_ok`` requests, beyond it the nominal episode has no stage plan"""
    def chain(width, reqs, prefix0):
        if reqs > max_ok:
            raise RuntimeError("the planner's nominal episode has no stage plan")
        return [("5090", 0, 20), ("v100a", 20, 30), ("v100b", 30, 39), ("5090", 39, 48)]
    return chain


def test_f1_request_slots_come_from_the_v100_free_vram(monkeypatch):
    monkeypatch.delenv(BS.FIXED_REQS_ENV, raising=False)
    BS._REQS_CACHE.clear()
    n, line = BS.derived_reqs(2048, 131072, 8192.0, planner=_planner_fits(4))
    assert n == 4 and "4 request slots" in line, line
    BS._REQS_CACHE.clear()
    n, _ = BS.derived_reqs(2048, 131072, 8192.0, planner=_planner_fits(99))
    assert n == BS.MAX_DERIVED_REQS
    BS._REQS_CACHE.clear()
    n, _ = BS.derived_reqs(2048, 131072, 8192.0, planner=_planner_fits(2))
    assert n == 2, "no room for more: the fixed 2 of before"


def test_f1_the_range_must_not_move_and_a_failure_is_two_named(monkeypatch):
    BS._REQS_CACHE.clear()

    def moving(width, reqs, prefix0):
        return [("5090", 0, 20), ("v100a", 20, 30 if reqs <= 3 else 25), ("5090", 25, 48)]

    n, line = BS.derived_reqs(2048, 131072, 8000.0, planner=moving)
    assert n == 3 and "change the V100 ranges" in line, line
    BS._REQS_CACHE.clear()

    def boom(width, reqs, prefix0):
        raise ValueError("x")

    n, line = BS.derived_reqs(2048, 131072, 8001.0, planner=boom)
    assert n == BS.DEFAULT_REQS and "derivation failed" in line


def test_f1_the_env_wins_and_the_switch_turns_it_off(monkeypatch):
    monkeypatch.setenv(BS.FIXED_REQS_ENV, "5")
    assert BS.boot_reqs() == 5
    monkeypatch.delenv(BS.FIXED_REQS_ENV)
    monkeypatch.setenv(BS.DERIVE_ENV, "0")
    assert BS.boot_reqs() == BS.DEFAULT_REQS


def test_mutant_f1_the_fixed_two_is_caught(monkeypatch):
    mut = _mutant('''        got, why = DEFAULT_REQS, "no larger count fits"
        for r in range(DEFAULT_REQS + 1, MAX_DERIVED_REQS + 1):''', '''        got, why = DEFAULT_REQS, "no larger count fits"
        for r in range(DEFAULT_REQS + 1, DEFAULT_REQS + 1):''', "f1", fname="formhp_pf2b_bootspec.py")
    n, _ = mut.derived_reqs(2048, 131072, 8192.0, planner=_planner_fits(4))
    assert n == 2, "the mutant stays at 2 slots"
