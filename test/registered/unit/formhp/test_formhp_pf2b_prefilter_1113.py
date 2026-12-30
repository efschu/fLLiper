# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2brun-b5-3-1113 (PH2B5): the plan memo of the gate worker (``formhp_pf2b_prefilter``).

The exact plan costs the gate worker 1.3-3.3 s of Python CPU per long-rest episode (OM1B5: 15 of 15 verdict pf2a) and holds the GIL against the prefill collect. An episode bracketed by two
plans of this boot that are both clearly pf2a (by gain, >= 5 points under the line, token ratio <= 2, prefix within 8192) is answered from the memo.

Pinned (CPU, plain pytest, never -n):
  P1  decide: no memo / one side only / a stages or rules-refusal point in the way / a gain near the line / a far prefix / a ratio above 2 / another signature / switch off -> exact plan;
      a bracket -> the interpolated figures; every 8th hit is a spot check (planned anyway)
  P2  the REAL planner objects: points booked from genuine ``StagePlan`` s, the interpolated gain lies between the two points, the stub plan is a pf2a ``StagePlan`` with tok/s figures
  P3  wiring: ``_plan_into`` calls the planner 0 times for a bracketed episode (line "NO plan made", ``prefilter=skipped`` and ``gate_cpu_ms=`` on the plan line, no recut, ep.plan None),
      1 time for an unbracketed one and books it; the forced test episodes (three-card early plan) are made regardless of the memo
  P4  the FEATURE-EFFECT ``pf2b-prefilter`` carries the window's planned / skipped / spot / saved figures
MUTANTS (source): the stages point not in the bracket's way; the margin dropped; the spot check dropped -- each turns a pin red."""

from __future__ import annotations

import importlib.util
import logging
import pathlib
import sys

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_pf2b_gate as G
from flliper.srt import formhp_pf2b_prefilter as PF
from flliper.srt import formhp_pf2b_stages as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

HERE = pathlib.Path(__file__).parent
SRT = pathlib.Path(G.__file__).parent


def _load(fname, tag):
    spec = importlib.util.spec_from_file_location(tag, str(HERE / fname))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


F = _load("test_formhp_pf2b_force_1112.py", "force_helpers_pfmemo")      # _Plan


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (PF.ENV, G.FORCE_FIRST_N_ENV, G.FORCE_CARDS_ENV, G.FORCE_MIN_TOKENS_ENV, G.FORCE_THREE_FIRST_ENV, S.STAGE_CARDS_ENV):
        monkeypatch.delenv(k, raising=False)
    for f in (PF.reset_for_tests, G.reset_for_tests, S.reset_for_tests, fe.reset_for_tests):
        f()
    yield
    for f in (PF.reset_for_tests, G.reset_for_tests, fe.reset_for_tests):
        f()


SIG = ("sig-a",)
LINE = S.MIN_GAIN


class _P:
    """A planner result as the memo reads it (verdict / reason / gain / pf2a_ms)."""

    def __init__(self, gain, verdict="pf2a", reason=None, pf2a_ms=1000.0):
        self.verdict, self.gain, self.pf2a_ms = verdict, gain, pf2a_ms
        self.reason = reason if reason is not None else f"gain {100 * gain:+.1f} % below 10 %"


def _book(tokens, gain, prefix0=0, **kw):
    PF.note_plan(SIG, tokens, prefix0, _P(gain, **kw), 1500.0)


# ------------------------------------------------------------------------------------------------------------------------------------------------ P1 decide
def scenario_bracket_and_edges():
    assert PF.decide(SIG, 12000, 0, LINE) is None                                  # empty memo: plan
    _book(10000, -0.20)
    assert PF.decide(SIG, 12000, 0, LINE) is None                                  # one side only
    _book(14000, -0.10)
    d = PF.decide(SIG, 12000, 0, LINE)
    assert d is not None and -0.20 < d["gain"] < -0.10 and d["below"][0] == 10000 and d["above"][0] == 14000 and d["saved_ms"] == 1500.0
    assert PF.decide(SIG, 9000, 0, LINE) is None and PF.decide(SIG, 15000, 0, LINE) is None   # outside the points: never extrapolated
    assert PF.decide(("other",), 12000, 0, LINE) is None                           # another signature
    return d


def test_p1_a_bracket_gives_the_interpolated_figures_and_every_edge_plans():
    scenario_bracket_and_edges()


def test_p1_a_stages_point_or_a_rules_refusal_in_the_way_breaks_the_bracket():
    _book(10000, -0.20)
    _book(14000, -0.10)
    _book(12000, 0.35, verdict="stages", reason="gain +35.0 %")                     # a point on the other side of the line stands between
    assert PF.decide(SIG, 11000, 0, LINE) is None and PF.decide(SIG, 13000, 0, LINE) is None
    PF.reset_for_tests()
    _book(10000, -0.20)
    _book(14000, 0.0, reason="vram / rules: no cut fits (swap ceiling, the 5090 room, no-QSA cards, PLE layers)")   # not pf2a BY GAIN
    assert PF.decide(SIG, 12000, 0, LINE) is None


def test_p1_gain_near_the_line_far_prefix_wide_ratio_and_the_switch_plan(monkeypatch):
    _book(10000, -0.20)
    _book(14000, LINE - PF.MARGIN + 0.01)                                           # 4 points under the line: not clear enough
    assert PF.decide(SIG, 12000, 0, LINE) is None
    PF.reset_for_tests()
    _book(10000, -0.20, prefix0=0)
    _book(14000, -0.10, prefix0=20000)                                              # the cached prefix moved far: KV_IN is another price
    assert PF.decide(SIG, 12000, 0, LINE) is None
    PF.reset_for_tests()
    _book(10000, -0.20)
    _book(21000, -0.10)                                                             # ratio 2.1
    assert PF.decide(SIG, 12000, 0, LINE) is None
    PF.reset_for_tests()
    _book(10000, -0.20)
    _book(14000, -0.10)
    assert PF.decide(SIG, 12000, 0, LINE) is not None
    monkeypatch.setenv(PF.ENV, "0")
    assert PF.decide(SIG, 12000, 0, LINE) is None                                   # switch off: every episode plans
    _book(11000, -0.15)
    assert PF.stats()["planned"] == 2, "switch off books nothing"


def scenario_spot_check():
    _book(10000, -0.20)
    _book(14000, -0.10)
    out = [PF.decide(SIG, 12000, 0, LINE) for _ in range(PF.SPOT_EVERY * 2)]
    n_plan = sum(1 for d in out if d is None)
    assert n_plan == 2 and out[PF.SPOT_EVERY - 1] is None and out[2 * PF.SPOT_EVERY - 1] is None, "every 8th bracketed episode is planned anyway"
    assert PF.stats()["spot"] == 2 and PF.stats()["skipped"] == 2 * PF.SPOT_EVERY - 2


def test_p1_every_eighth_hit_is_a_spot_check_plan():
    scenario_spot_check()


# ------------------------------------------------------------------------------------------------------------------------------------------------ P2 real objects
def test_p2_real_stage_plans_book_and_the_stub_is_a_pf2a_stageplan(monkeypatch):
    rs = S.rates(v100_free={})
    sig = PF.signature(rs, S, v100_qsa=True, requests=1)
    assert sig == PF.signature(S.rates(v100_free={}), S, v100_qsa=True, requests=1), "the signature is stable for the same inputs"
    assert sig != PF.signature(rs, S, v100_qsa=False, requests=1) and sig != PF.signature(rs, S, v100_qsa=True, requests=2)
    big = 5.0                                                                       # a line far above every real gain: the plans are pf2a BY GAIN ("gain ... below ..."), real objects
    pts = {}
    for tok in (13440 * 2, 13440 * 3):
        p = S.plan([13440] * (tok // 13440), 0, rs=rs, v100_qsa=True, requests=1, min_gain=big)
        assert p.verdict == "pf2a" and p.reason.startswith("gain "), p.reason
        pts[tok] = p
        PF.note_plan(sig, tok, 0, p, 1200.0)
    mid = 13440 * 2 + 6720
    d = PF.decide(sig, mid, 0, big)
    assert d is not None, "bracketed by two real plans"
    lo, hi = sorted((pts[13440 * 2].gain, pts[13440 * 3].gain))
    assert lo - 1e-9 <= d["gain"] <= hi + 1e-9
    stub = PF.stub_plan(S, d, mid, 0, rs)
    assert isinstance(stub, S.StagePlan) and stub.verdict == "pf2a" and stub.tokens == mid and stub.stages == [] and stub.pf2a_tok_s > 0
    assert stub.reason.startswith("prefilter: bracketed by plans of this boot") and "no plan made" in stub.reason
    assert PF.line(d, mid).startswith("FORMHP-PF2B-PREFILTER episode of ")


# ------------------------------------------------------------------------------------------------------------------------------------------------ P3 the gate
def _env(monkeypatch, seen, natural_gain=-0.15):
    from flliper.srt import formhp_pf2b_book as B
    from flliper.srt import formhp_pf2b_qsa as Q

    monkeypatch.setattr(B, "event_readings", lambda: {})
    monkeypatch.setattr(B, "cover_caps", lambda *a, **k: {})
    monkeypatch.setattr(B, "offers", lambda *a, **k: {})
    monkeypatch.setattr(Q, "ensure_configured", lambda: None)
    monkeypatch.setattr(Q, "refresh_capability", lambda: None)

    class Plan(F._Plan):
        pass

    def plan(rows, prefix0=0, **kw):
        seen.append({"cards": kw.get("cards"), "rows": list(rows)})
        if kw.get("cards"):
            return Plan("stages", tok_s=5000.0)
        pf2a = 4000.0
        pl = Plan("pf2a", tok_s=pf2a * (1.0 + natural_gain), pf2a=pf2a)
        pl.pf2a_ms = 1000.0 * sum(rows) / pf2a
        pl.wall_ms = pl.pf2a_ms / (1.0 + natural_gain)
        return pl

    monkeypatch.setattr(S, "plan", plan)
    monkeypatch.setattr(S, "rates", lambda v100_free=None: {})
    monkeypatch.setenv(G.FORCE_FIRST_N_ENV, "0")           # the memo is the subject here: no forced test episodes


def _seed(monkeypatch):
    sig = PF.signature({}, S, v100_qsa=None, requests=1)
    PF.note_plan(sig, 20000, 0, _P(-0.20, pf2a_ms=5000.0), 1500.0)
    PF.note_plan(sig, 30000, 0, _P(-0.12, pf2a_ms=7500.0), 1500.0)
    return sig


def scenario_gate_skips_a_bracketed_episode(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    seen = []
    _env(monkeypatch, seen)
    _seed(monkeypatch)
    ep = G.Episode(26880, 0)
    G._plan_into(ep, [13440, 13440])
    assert seen == [], "bracketed by 20000 and 30000: the planner was not called"
    msgs = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("FORMHP-PF2B-PREFILTER episode of 26880 tokens: NO plan made") for m in msgs), msgs
    pl = [m for m in msgs if "plan episode: verdict=" in m]
    assert pl and "verdict=pf2a" in pl[0] and "prefilter=skipped" in pl[0] and "gate_cpu_ms=" in pl[0] and "prefilter: bracketed" in pl[0], pl
    assert ep.verdict == "pf2a" and ep.plan is None and not ep.ready
    return ep


def test_p3_a_bracketed_episode_calls_no_planner_and_says_so(monkeypatch, caplog):
    scenario_gate_skips_a_bracketed_episode(monkeypatch, caplog)


def scenario_gate_plans_and_books_an_unbracketed_episode(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    seen = []
    _env(monkeypatch, seen)
    ep = G.Episode(26880, 0)
    G._plan_into(ep, [13440, 13440])
    assert len(seen) == 1 and seen[0]["cards"] is None, seen
    assert PF.stats()["planned"] == 1
    pl = [r.getMessage() for r in caplog.records if "plan episode: verdict=" in r.getMessage()]
    assert pl and "prefilter=planned" in pl[0], pl
    # the second and third episode book their points; the fourth, between them, is answered from the memo
    G._plan_into(G.Episode(40320, 0), [13440] * 3)
    G._plan_into(G.Episode(33600, 0), [13440] * 2 + [6720])
    n_before = len(seen)
    G._plan_into(G.Episode(30000, 0), [13440, 13440, 3120])
    assert len(seen) == n_before, "26880 and 40320 bracket 30000 (ratio 1.5, gain -0.15 both): no plan"


def test_p3_an_unbracketed_episode_plans_and_books_and_the_memo_then_serves_the_next(monkeypatch, caplog):
    scenario_gate_plans_and_books_an_unbracketed_episode(monkeypatch, caplog)


def test_p3_the_forced_three_card_episode_is_planned_whatever_the_memo_says(monkeypatch, caplog):
    seen = []
    _env(monkeypatch, seen)
    monkeypatch.delenv(G.FORCE_FIRST_N_ENV, raising=False)
    _seed(monkeypatch)
    G.reset_for_tests()
    ep = G.Episode(26880, 0)
    G._plan_into(ep, [13440, 13440])
    assert seen and seen[0]["cards"] == ("5090", "3080a", "3080b"), "the early forced plan is made first, memo or not"
    assert ep.ready and ep.forced is not None and ep.plan.verdict == "stages"


# ------------------------------------------------------------------------------------------------------------------------------------------------ P4 the effect line
def test_p4_the_effect_line_carries_the_windows_figures(monkeypatch):
    seen = []
    _env(monkeypatch, seen)
    _seed(monkeypatch)
    G._plan_into(G.Episode(26880, 0), [13440, 13440])
    G._plan_into(G.Episode(60000, 0), [13440] * 4 + [6240])        # outside the bracket: planned
    f = fe._FEATURES[PF.NAME]
    line = fe.line_for(f.swap_out(), 60.0)
    assert line.startswith("FEATURE-EFFECT name=pf2b-prefilter ") and "win_skipped=1" in line and "win_planned=" in line and "win_saved_ms=1500" in line and "verdict=good" in line, line
    assert fe.line_for(f.swap_out(), 60.0) is None


# ------------------------------------------------------------------------------------------------------------------------------------------------ mutants (source)
def _mutant(anchor, new, scenario, *args):
    src = (SRT / "formhp_pf2b_prefilter.py").read_text()
    assert src.count(anchor) == 1, anchor
    path = HERE / "_pfmemo_mut_tmp.py"
    tag = "flliper_pfmemo_mutant"
    spec = importlib.util.spec_from_loader(tag, loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(src.replace(anchor, new), "pfmemo_mutant", "exec"), mod.__dict__)
    import flliper.srt.formhp_pf2b_prefilter as real

    saved = {k: getattr(real, k) for k in ("decide", "note_plan", "_ST", "stats", "reset_for_tests")}
    try:
        for k in saved:
            setattr(real, k, getattr(mod, k))
        real.reset_for_tests()
        scenario(*args)
    finally:
        for k, v in saved.items():
            setattr(real, k, v)
        real.reset_for_tests()


def test_mutant_the_margin_dropped_is_caught():
    with pytest.raises(AssertionError):
        _mutant("q[2] > float(min_gain) - MARGIN", "False", lambda: (_book(10000, -0.20), _book(14000, LINE - 0.01), (_ for _ in ()).throw(AssertionError()) if PF.decide(SIG, 12000, 0, LINE) is not None else None))


def test_mutant_the_spot_check_dropped_is_caught():
    with pytest.raises(AssertionError):
        _mutant("if _ST[\"hits\"] % SPOT_EVERY == 0:", "if False:", scenario_spot_check)


def test_mutant_the_by_gain_rule_dropped_is_caught():
    def scen():
        _book(10000, -0.20)
        _book(14000, 0.0, reason="vram / rules: no cut fits")
        assert PF.decide(SIG, 12000, 0, LINE) is None

    with pytest.raises(AssertionError):
        _mutant("by_gain = verdict == \"pf2a\" and reason.startswith(\"gain \")", "by_gain = verdict == \"pf2a\"", scen)


def test_control_the_scenarios_are_green_on_an_unmutated_copy():
    _mutant("MARGIN = 0.05", "MARGIN = 0.05", scenario_spot_check)


# ------------------------------------------------------------------------------------------------------------------------------------------------ P5 the planner itself: same plans, far fewer range checks
def _plan_key(p):
    return (p.verdict, p.reason, [(st.card, st.l0, st.l1) for st in p.stages], round(p.wall_ms, 6), round(p.pf2a_ms, 6), dict(p.chains), p.chain)


@pytest.mark.parametrize("tokens,prefix0,v100", [(13440 * 2, 0, True), (13440 * 4 + 777, 20000, True), (13440 * 3, 5000, False)])
def test_p5_the_shared_range_and_row_tables_give_the_same_plan_with_far_fewer_range_checks(monkeypatch, tokens, prefix0, v100):
    import time

    rs = S.rates(v100_free={"v100a": (3000.0, "nvml", time.monotonic_ns()), "v100b": (3000.0, "nvml", time.monotonic_ns())} if v100 else {})
    rows = [13440] * (tokens // 13440) + ([tokens % 13440] if tokens % 13440 else [])
    calls = {"n": 0}
    real_ok = S._range_ok

    def counting(*a, **k):
        calls["n"] += 1
        return real_ok(*a, **k)

    monkeypatch.setattr(S, "_range_ok", counting)
    new = S.plan(rows, prefix0, rs=rs, v100_qsa=True, requests=1)
    n_new = calls["n"]
    orig = S.best_partition
    monkeypatch.setattr(S, "best_partition", lambda *a, **k: orig(*a[:8]))        # the tables of the caller dropped: the old behaviour
    calls["n"] = 0
    old = S.plan(rows, prefix0, rs=rs, v100_qsa=True, requests=1)
    n_old = calls["n"]
    assert _plan_key(new) == _plan_key(old), "the same plan, to the bit of the priced wall"
    if v100:        # the five-card ranking (120 orders): the table answers each (card, i, j) once -- the profile was 754784 calls of 3.0 s; three cards have 3 orders, little to share
        assert n_new * 4 < n_old, f"range checks {n_new} vs {n_old}"
    else:
        assert n_new <= n_old
