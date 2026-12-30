# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode FORCE (decision): the first N prefill episodes after READY that are long enough for PF2b run AS PF2b even when the planner says pf2a --
first with three cards (5090 + 3080a + 3080b), then with every card once the V100 are ready; after them the planner decides again; a refusal of a forced episode is a FINDING.

Pieces: ``formhp_pf2b_stages.plan(cards=...)`` (the card SET for one call), ``formhp_pf2b_gate._maybe_force`` (the decision, the counter, the PLANNED line), ``HostPassExecutor._forced_line``
(the outcome line of the episode). Switches: FLLIPER_FORMHP_PF2B_FORCE_FIRST_N (default 6 since formhp-pf2brun-b5-1113, was 3; 0 = off), FLLIPER_FORMHP_PF2B_FORCE_THREE_FIRST (default 3: the first three forced
episodes with 5090 + the 3080s only), FLLIPER_FORMHP_PF2B_FORCE_CARDS, FLLIPER_FORMHP_PF2B_FORCE_MIN_TOKENS (default 8192 since formhp-pf2brun-b5-1113, was 4096).

Pinned (CPU, plain pytest, never -n):
  F1  the REAL planner: ``plan(cards=...)`` builds the chain from that set only, ``min_gain`` below the planner's own choice yields stages where the default says pf2a; a set without the 5090 /
      an unknown card is refused by name; the per-call set does not leak into the next call
  F2  the decision: default 3 forced episodes, then the planner again; 0 = off; an episode the planner already gives stages does not use a slot; a short episode does not either
  F3  the card set: default = every card with a valid stage; a V100 without a current NVML figure / out of PF2b / without a stage service -> the fallback to 5090 + 3080s with the REASON named;
      FORCE_CARDS wins
  F4  a forced plan that cannot be made is a named WARNING line (a finding) and the planner's verdict stands -- never silent
  F5  the outcome line: RAN / REFUSED with stages, tokens, tok_s against the predicted pf2a rate, the error; nothing for an episode that was not forced
  F6  wiring: ``_plan_into`` takes the forced plan for the episode (``ep.plan``, ``ep.forced``)
MUTANTS (pytest.raises on the pin): a counter that never counts down (forces forever); a forced episode taken for stages episodes too; a silent failure."""

from __future__ import annotations

import logging
import os
import types

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_gate as G  # noqa: E402
from flliper.srt import formhp_pf2b_stages as S  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (G.FORCE_FIRST_N_ENV, G.FORCE_CARDS_ENV, G.FORCE_MIN_TOKENS_ENV, G.FORCE_THREE_FIRST_ENV, S.STAGE_CARDS_ENV):
        monkeypatch.delenv(k, raising=False)
    G.reset_for_tests()
    S.reset_for_tests()
    yield
    G.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------------------- F1 the real planner
def test_f1_plan_cards_builds_the_chain_from_that_set_and_min_gain_forces_stages():
    rows = [13440, 13440]
    natural = S.plan(rows, 0, requests=1, v100_qsa=True)
    three = ("5090", "3080a", "3080b")
    forced = S.plan(rows, 0, requests=1, v100_qsa=True, cards=three, min_gain=-1.0e9)
    assert forced.verdict == "stages", forced.reason
    assert {st.card for st in forced.stages if st.layers > 0} == set(three), [(st.card, st.l0, st.l1) for st in forced.stages]
    assert sum(st.layers for st in forced.stages) == S.LAYERS
    if natural.verdict == "pf2a":
        assert forced.gain < S.MIN_GAIN, "the forced plan is below the planner's own threshold -- that is the point of the test episode"


def test_f1b_a_set_without_the_5090_or_with_an_unknown_card_is_refused_by_name_and_does_not_leak():
    with pytest.raises(ValueError, match=r"plan\(cards=\.\.\.\).*include the 5090"):
        S.plan([13440], 0, cards=("3080a", "3080b"))
    with pytest.raises(ValueError, match="known"):
        S.plan([13440], 0, cards=("5090", "9999"))
    assert getattr(S._CTX, "cards", None) is None
    p = S.plan([13440, 13440], 0, requests=1, v100_qsa=True)
    assert p.dropped.get("3080a") is None and p.dropped.get("3080b") is None, "no per-call set leaked into the next call"


# ---------------------------------------------------------------------------------------------------------------------------------------------- the gate with a fake planner
class _Plan:
    def __init__(self, verdict, tok_s=5000.0, pf2a=4800.0, stages=(("5090", 0, 24), ("3080a", 24, 36), ("3080b", 36, 48)), reason="gain -11.8 % below 10 %"):
        self.verdict, self.reason = verdict, reason
        self.stages = [types.SimpleNamespace(card=c, l0=a, l1=b, layers=b - a) for c, a, b in stages]
        self.tok_s, self.pf2a_tok_s = tok_s, pf2a
        self.gain = tok_s / pf2a - 1.0


def _fake_S(calls, v100_ready=(), excluded=None, no_stage=None, forced_verdict="stages"):
    def plan(rows, prefix0, **kw):
        calls.append(kw)
        return _Plan(forced_verdict if kw.get("cards") else "pf2a")

    return types.SimpleNamespace(plan=plan, rates=lambda v100_free=None: ("rates", v100_free), CARDS5=S.CARDS5, V100_CARDS=S.V100_CARDS,
                                 pf2b_excluded=lambda: dict(excluded or {}), _NO_STAGE=dict(no_stage or {}))


def _ep(prefix0=0):
    return G.Episode(26880, prefix0)


def _decide(ep, calls, p=None, rows=(13440, 13440), v100=None, **kw):
    return G._maybe_force(ep, list(rows), p or _Plan("pf2a"), _fake_S(calls, **kw), v100=v100 or {}, caps=None, offers=None)


def test_f2_the_first_forced_episodes_are_forced_then_the_planner_decides_again(caplog):
    caplog.set_level(logging.INFO)
    calls = []
    assert G.force_left() == 6
    got = []
    for i in range(8):
        ep = _ep()
        fp = _decide(ep, calls)
        got.append((fp is not None, ep.forced["n"] if ep.forced else None))
    assert got == [(True, 1), (True, 2), (True, 3), (True, 4), (True, 5), (True, 6), (False, None), (False, None)] and G.force_left() == 0
    planned = [r.getMessage() for r in caplog.records if "PLANNED" in r.getMessage() and " forced #" in r.getMessage()]
    assert len(planned) == 6 and "forced #1 PLANNED" in planned[0] and "cards=5090+3080a+3080b" in planned[0] and "tokens=26880" in planned[0] and "pf2a_tok_s_predicted=4800" in planned[0]
    assert "natural verdict pf2a" in planned[0] and "[5 forced left]" in planned[0]


def test_f2b_zero_is_off_and_the_default_is_six(monkeypatch):
    monkeypatch.setenv(G.FORCE_FIRST_N_ENV, "0")
    G.reset_for_tests()
    ep = _ep()
    assert _decide(ep, []) is None and ep.forced is None and G.force_left() == 0
    monkeypatch.delenv(G.FORCE_FIRST_N_ENV)
    G.reset_for_tests()
    assert G.force_left() == G.FORCE_FIRST_N_DEFAULT == 6 and G.force_three_first() == G.FORCE_THREE_FIRST_DEFAULT == 3 and G.FORCE_MIN_TOKENS_DEFAULT == 8192
    monkeypatch.setenv(G.FORCE_FIRST_N_ENV, "x")
    G.reset_for_tests()
    assert G.force_left() == 6


def test_f2c_an_episode_the_planner_already_gives_stages_and_a_short_one_use_no_slot():
    calls = []
    ep = _ep()
    assert _decide(ep, calls, p=_Plan("stages", reason="gain +21.2 %")) is None and G.force_left() == 6 and calls == []
    ep = _ep()
    assert _decide(ep, calls, rows=(2048,)) is None and G.force_left() == 6 and calls == [], "below the minimum tokens"
    ep = _ep()
    assert _decide(ep, calls, rows=(4096,)) is None and G.force_left() == 6 and calls == [], "4096 rows is below the default minimum 8192 (too few passes left after the plan)"
    ep = _ep()
    assert _decide(ep, calls, rows=(8192,)) is not None and G.force_left() == 5


def test_f3_the_default_card_set_is_every_valid_card_else_the_fallback_names_the_reason(monkeypatch):
    monkeypatch.setenv(G.FORCE_THREE_FIRST_ENV, "0")      # THREE_FIRST=0: every forced episode takes the whole pool (the E4 rule); the three-card start is pinned in test_formhp_pf2brun_b5_1113
    calls = []
    ready = {"v100a": ("x",), "v100b": ("y",)}
    ep = _ep()
    _decide(ep, calls, v100=ready)
    assert ep.forced["cards"] == S.CARDS5 and ep.forced["fallback_why"] == ""
    ep = _ep()
    _decide(ep, calls, v100={"v100a": None, "v100b": ("y",)}, excluded={"v100b": "no_owner_service"})
    assert ep.forced["cards"] == ("5090", "3080a", "3080b")
    why = ep.forced["fallback_why"]
    assert "v100a not ready (no current NVML figure)" in why and "v100b out of PF2b (no_owner_service)" in why, why
    ep = _ep()
    _decide(ep, calls, v100=ready, no_stage={"v100a": "no stage service", "v100b": "no stage service"})
    assert ep.forced["cards"] == ("5090", "3080a", "3080b") and "no stage service" in ep.forced["fallback_why"]


def test_f3b_force_cards_wins(monkeypatch):
    monkeypatch.setenv(G.FORCE_CARDS_ENV, "5090, 3080a")
    calls = []
    ep = _ep()
    _decide(ep, calls, v100={"v100a": ("x",), "v100b": ("y",)})
    assert ep.forced["cards"] == ("5090", "3080a") and calls[-1]["cards"] == ("5090", "3080a") and calls[-1]["min_gain"] < -1e6


def test_f4_a_forced_plan_that_cannot_be_made_is_a_named_finding_and_the_planners_verdict_stands(caplog):
    caplog.set_level(logging.INFO)
    ep = _ep()
    assert _decide(ep, [], forced_verdict="pf2a") is None and ep.forced is None
    msgs = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("forced #1" in m and "NOT planned" in m and "natural: pf2a" in m for m in msgs), msgs
    assert G.force_left() == 5, "the attempt used its slot (a finding is counted)"

    def boom(rows, prefix0, **kw):
        if kw.get("cards"):
            raise RuntimeError("no cut fits")
        return _Plan("pf2a")

    Sx = _fake_S([])
    Sx.plan = boom
    ep2 = _ep()
    assert G._maybe_force(ep2, [13440, 13440], _Plan("pf2a"), Sx, v100={}, caps=None, offers=None) is None
    assert any("forced plan raised RuntimeError" in r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING)


# ---------------------------------------------------------------------------------------------------------------------------------------------- F5 the outcome line
def _run(went, reason="-", forced=True):
    ep = types.SimpleNamespace(forced={"n": 2, "cards": ("5090", "3080a", "3080b"), "tokens": 26880, "tok_s": 5200.0, "pf2a_tok_s": 4700.0, "natural": "pf2a: gain -11.8 % below 10 %"} if forced else None)
    order = types.SimpleNamespace(segments=[types.SimpleNamespace(card_rank=0, l0=0, l1=24), types.SimpleNamespace(card_rank=1, l0=24, l1=48)])
    return types.SimpleNamespace(ep=ep, went=went, reason=reason, episode=7, order=order)


def test_f5_the_outcome_line_says_ran_or_refused_with_the_error(caplog):
    caplog.set_level(logging.INFO)
    stub = types.SimpleNamespace()
    EX.HostPassExecutor._forced_line(stub, _run(True), 5100.0)
    EX.HostPassExecutor._forced_line(stub, _run(False, "place swap refused: XferRefused: card 1: no layer can free 671094784 contiguous bytes"), 0.0)
    EX.HostPassExecutor._forced_line(stub, _run(False, forced=False), 0.0)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-PF2B-FORCED")]
    assert len(lines) == 2, lines
    assert "episode=7 forced#2 result=RAN" in lines[0] and "tokens=26880" in lines[0] and "tok_s=5100" in lines[0] and "pf2a_tok_s_predicted=4700" in lines[0] and "error=-" in lines[0]
    assert "result=REFUSED stages=-" in lines[1] and "error=place swap refused: XferRefused" in lines[1] and "natural=pf2a: gain -11.8 %" in lines[1]


# ---------------------------------------------------------------------------------------------------------------------------------------------- F6 wiring
def test_f6_plan_into_takes_the_forced_plan(monkeypatch):
    from flliper.srt import formhp_pf2b_book as B
    from flliper.srt import formhp_pf2b_qsa as Q

    calls = []
    monkeypatch.setattr(B, "event_readings", lambda: {})
    monkeypatch.setattr(B, "cover_caps", lambda *a, **k: {})
    monkeypatch.setattr(B, "offers", lambda *a, **k: {})
    monkeypatch.setattr(Q, "ensure_configured", lambda: None)
    monkeypatch.setattr(Q, "refresh_capability", lambda: None)

    def plan(rows, prefix0=0, **kw):
        calls.append(kw)
        return _Plan("stages" if kw.get("cards") else "pf2a")

    monkeypatch.setattr(S, "plan", plan)
    monkeypatch.setattr(S, "rates", lambda v100_free=None: {})
    ep = G.Episode(26880, 0)
    G._plan_into(ep, [13440, 13440])
    assert ep.verdict == "stages" and ep.plan is not None and ep.forced is not None and ep.forced["n"] == 1
    # formhp-pf2brun-b5-2-1113: forced #1 is a three-card slot -> its plan is made FIRST (early publish), the natural plan after it, only for the line
    assert [bool(c.get("cards")) for c in calls] == [True, False] and ep.forced.get("early") is True and ep.forced["natural"].startswith("pf2a")


# ---------------------------------------------------------------------------------------------------------------------------------------------- MUTANTS
def test_mutant_a_counter_that_never_counts_down_forces_forever():
    ep = _ep()
    G._FORCE["left"] = 3
    for _ in range(5):
        G._FORCE["left"] = 3                           # the mutant: the counter is put back every time
        assert _decide(_ep(), []) is not None
    with pytest.raises(AssertionError):
        assert G.force_left() == 0, "forced for ever"


def test_mutant_stages_episodes_use_a_slot_is_red():
    calls = []
    ep = _ep()
    _decide(ep, calls, p=_Plan("stages", reason="gain +21.2 %"))
    with pytest.raises(AssertionError):
        assert G.force_left() == 5, "a stages episode used a forced slot"
    assert G.force_left() == 6


def test_mutant_a_silent_failure_is_red(caplog):
    caplog.set_level(logging.INFO)
    _decide(_ep(), [], forced_verdict="pf2a")
    warned = [r for r in caplog.records if r.levelno >= logging.WARNING and "NOT planned" in r.getMessage()]
    assert warned
    caplog.clear()
    with pytest.raises(AssertionError):
        assert [r for r in caplog.records if "NOT planned" in r.getMessage()], "no line at all"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-forcefollow-1126 (247): the forced count follows FLLIPER_FORMHP_PF2B_FORCE_FIRST_N in the running server
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_247_the_forced_count_follows_the_switch_in_the_running_server(monkeypatch, caplog):
    """Z1D47 (23560943f2): "PF2B-SWITCHES poll ... label=P72 PF2b erzwungen 5 Karten 72k: FORCE_FIRST_N=5000", then "episode=72 refused:
    planner verdict pf2a (today's path)" -- the boot's 60 were used up and the count was read once."""
    monkeypatch.setenv(G.FORCE_FIRST_N_ENV, "2")
    G._FORCE.update(left=None, n=0, seen=None)
    try:
        assert G.force_left() == 2 and G.force_left() == 2
        G._FORCE.update(left=0, n=2)                              # both ran
        assert G.force_left() == 0
        monkeypatch.setenv(G.FORCE_FIRST_N_ENV, "5")              # the switch file raised the boot's total
        with caplog.at_level("INFO", logger=G.logger.name):
            assert G.force_left() == 3
        assert any("the forced count follows" in r.getMessage() and "2 -> 5" in r.getMessage() for r in caplog.records)
        G._FORCE.update(left=2, n=3)                              # one more ran
        assert G.force_left() == 2                                # no change of the switch: the count of before (also after a refund)
        monkeypatch.setenv(G.FORCE_FIRST_N_ENV, "0")              # "today's path from here on": nothing is forced any more
        assert G.force_left() == 0
        monkeypatch.setenv(G.FORCE_FIRST_N_ENV, "4")
        assert G.force_left() == 1
    finally:
        G._FORCE.update(left=None, n=0, seen=None)


def test_271_the_exec_switch_is_read_at_every_plan(monkeypatch):
    """Z1D62 (4b1a4df8cc): the tempo table's rows "N normaler Weg (PF2B_EXEC=0)" ran as natural five-card episodes
    ("PF2B-PIPE episode=20 result=RAN ... cards=5 ... forced=-") -- the switch was read once, at the boot."""
    monkeypatch.setenv(G.FORCE_FIRST_N_ENV, "5000")
    monkeypatch.delenv(G.EXEC_ENV, raising=False)
    G._FORCE.update(left=None, n=0, seen=None)
    try:
        assert G.exec_off_now() is False and G.force_left() == 5000
        p = types.SimpleNamespace(verdict="stages", reason="gain +35.6 %")
        assert G._exec_off_verdict(p) == "stages" and p.reason == "gain +35.6 %"          # on: the planner's verdict stands
        monkeypatch.setenv(G.EXEC_ENV, "0")                                               # the switch file sets it in the running server
        assert G.exec_off_now() is True
        assert G.force_left() == 0, "no forced episode while it is off"
        assert G._FORCE["left"] == 5000, "the boot's count is not touched"
        n0 = G.EXEC_LIVE_STATS["plans_off"]
        assert G._exec_off_verdict(p) == "pf2a" and G.EXEC_ENV in p.reason and "gain +35.6 %" in p.reason
        assert G.EXEC_LIVE_STATS["plans_off"] == n0 + 1
        q = types.SimpleNamespace(verdict="pf2a", reason="no cut fits")
        assert G._exec_off_verdict(q) == "pf2a" and q.reason == "no cut fits"              # today's path already: untouched
        monkeypatch.setenv(G.EXEC_ENV, "1")                                               # ... and back, in the same boot
        assert G.force_left() == 5000
        r = types.SimpleNamespace(verdict="stages", reason="gain")
        assert G._exec_off_verdict(r) == "stages"
    finally:
        G._FORCE.update(left=None, n=0, seen=None)
    import inspect

    src = inspect.getsource(G._plan_into)
    assert src.index("_lb_measured_verdict(p, rows)") < src.index("_exec_off_verdict(p)") < src.index("ep.verdict = p.verdict")
