# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2brun-b5-1113: a PF2b episode must RUN on the device (RAN, not only PLANNED). Five boots (hf5 / B4 / Z4 / BS2 / Q1B2) ended every FORMHP-PF2B-RUN summary
``stages=- passes=0 tok_s=0``. This line (desk/formhp-pf2brun-b5-1113 on formb-BASIS-5 0952ba6f47) merges the finished pieces that lay outside BASIS-5 (formb-E4DB2 2ad9761fb5: the forced test, the executor's
refusal reasons, the boot spec writer, RUNNER_WIRED, the rope-cache skip; formb-PF1B3 84c585b1f2: the booking asks every V100 stage card fresh) and adds:

  R1  the forced test STARTS with three cards: the first FORCE_THREE_FIRST (3) forced episodes are planned with 5090 + 3080a + 3080b only, so no V100 reading / graph / TMS decides whether the test can run;
      the later ones take every valid card; THREE_FIRST=0 = the E4 rule; FORCE_CARDS wins; defaults N=6, MIN_TOKENS=8192
  R2  min_gain of a forced plan stays below every real gain (MIN_GAIN = 0.10 cannot refuse the test)
  R3  the Soll-Kennzahl: FEATURE-EFFECT ``pf2b-forced-run`` (RAN = passes>=1 and tok_s>0; Soll: >= 1 RAN, share >= 0.5), the refusal CLASS counts, ONE summary line when the last slot is resolved
  R4  PF1B3 on the pending-event form of the V100 ask (E4 decision D): the planning event never waits; the BOOKING's own ask (``AskClient.ask_now``) waits for ITS answer, 20 ms, and the answer
      stays for the next planning event (no AskPending after a booking)

MUTANTS (the scenario must fail on each): three-card start dropped, min_gain not forced, RAN counted for a pass-less episode, the executor line does not book the outcome, the gate does not book the plan,
the booking's answer is not kept for the next event."""

from __future__ import annotations

import importlib.util
import logging
import pathlib
import sys
import tempfile
import time
import types

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_peer_vramask as nv
from flliper.srt import formhp_pf2b_exec as EX
from flliper.srt import formhp_pf2b_forcefx as FX
from flliper.srt import formhp_pf2b_gate as G
from flliper.srt import formhp_pf2b_stages as S
from flliper.srt import formhp_vram_haus as vh
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

HERE = pathlib.Path(__file__).parent
SRT = pathlib.Path(G.__file__).parent
BDF = "0000:14:00.0"


def _load(fname: str, tag: str):
    spec = importlib.util.spec_from_file_location(tag, str(HERE / fname))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


F = _load("test_formhp_pf2b_force_1112.py", "force_helpers_pf2brun")      # _Plan / _fake_S / _ep / _decide / _run
V = _load("test_formhp_v100_vramask_1110.py", "vramask_helpers_pf2brun")   # Peer / _Word / _load_mutant
CAUGHT = V.CAUGHT + (AttributeError,)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (G.FORCE_FIRST_N_ENV, G.FORCE_CARDS_ENV, G.FORCE_MIN_TOKENS_ENV, G.FORCE_THREE_FIRST_ENV, FX.ENV, S.STAGE_CARDS_ENV):
        monkeypatch.delenv(k, raising=False)
    V._DIR["d"] = tempfile.mkdtemp(prefix="vk", dir="/tmp")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMHAUS_V100", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_V100_VRAMASK", raising=False)
    for f in (G.reset_for_tests, S.reset_for_tests, FX.reset_for_tests, fe.reset_for_tests, vh.reset_for_tests, nv.reset_for_tests):
        f()
    yield
    for f in (G.reset_for_tests, FX.reset_for_tests, fe.reset_for_tests, vh.reset_for_tests, nv.reset_for_tests, nv.close_client_sockets):
        f()


READY = {"v100a": ("x",), "v100b": ("y",)}
THREE = ("5090", "3080a", "3080b")


# ---------------------------------------------------------------------------------------------------------------------------------------------- R1 the three-card start
def scenario_three_card_start(gate=G):
    """Both V100 are READY (a current figure) and still the first three forced episodes use 5090 + 3080a + 3080b only; the fourth takes every card."""
    seen = []
    for i in range(5):
        calls = []
        ep = gate.Episode(26880, 0)
        fp = gate._maybe_force(ep, [13440, 13440], F._Plan("pf2a"), F._fake_S(calls, v100_ready=("v100a", "v100b")), v100=READY, caps=None, offers=None)
        assert fp is not None and ep.forced is not None
        seen.append((ep.forced["n"], tuple(ep.forced["cards"]), [tuple(c["cards"]) for c in calls if c.get("cards")]))
    for n, cards, planned in seen[:3]:
        assert cards == THREE, f"forced #{n}: the test starts with three cards, got {cards}"
        assert planned == [THREE], f"forced #{n}: the plan (and no plan without a V100 stage) is made from the three cards only: {planned}"
    assert seen[3][1] == S.CARDS5 and seen[4][1] == S.CARDS5, "from the fourth forced episode on every valid card"
    return seen


def test_r1_the_first_three_forced_episodes_run_with_three_cards_even_when_the_v100_are_ready(caplog):
    caplog.set_level(logging.INFO)
    scenario_three_card_start()
    planned = [r.getMessage() for r in caplog.records if "forced #1 PLANNED" in r.getMessage()]
    assert planned and "cards=5090+3080a+3080b (smaller than the pool: forced #1 of the first 3 runs with 5090 + the 3080s only" in planned[0], planned


def test_mutant_r1_the_three_card_start_dropped_is_caught():
    mut = V._load_mutant(SRT / "formhp_pf2b_gate.py", "    if n is not None and int(n) <= k3:", "    if False:")
    with pytest.raises(CAUGHT):
        scenario_three_card_start(mut)


def test_r1b_three_first_zero_is_the_e4_rule_force_cards_wins_a_bad_integer_is_the_default(monkeypatch):
    monkeypatch.setenv(G.FORCE_THREE_FIRST_ENV, "0")
    ep = G.Episode(26880, 0)
    G._maybe_force(ep, [13440, 13440], F._Plan("pf2a"), F._fake_S([]), v100=READY, caps=None, offers=None)
    assert ep.forced["cards"] == S.CARDS5, "THREE_FIRST=0: the whole pool from the first forced episode"
    monkeypatch.setenv(G.FORCE_THREE_FIRST_ENV, "1")
    G.reset_for_tests()
    got = []
    for _ in range(2):
        ep = G.Episode(26880, 0)
        G._maybe_force(ep, [13440, 13440], F._Plan("pf2a"), F._fake_S([]), v100=READY, caps=None, offers=None)
        got.append(tuple(ep.forced["cards"]))
    assert got == [THREE, S.CARDS5]
    monkeypatch.setenv(G.FORCE_CARDS_ENV, "5090, 3080a")
    G.reset_for_tests()
    ep = G.Episode(26880, 0)
    G._maybe_force(ep, [13440, 13440], F._Plan("pf2a"), F._fake_S([]), v100=READY, caps=None, offers=None)
    assert ep.forced["cards"] == ("5090", "3080a"), "FORCE_CARDS wins over the three-card start"
    monkeypatch.setenv(G.FORCE_THREE_FIRST_ENV, "x")
    assert G.force_three_first() == 3


# ---------------------------------------------------------------------------------------------------------------------------------------------- R2 min_gain
def scenario_min_gain_forced(gate=G):
    calls = []
    ep = gate.Episode(26880, 0)
    fp = gate._maybe_force(ep, [13440, 13440], F._Plan("pf2a"), F._fake_S(calls), v100={}, caps=None, offers=None)
    assert fp is not None
    assert calls and calls[-1]["min_gain"] < -1.0e6 < S.MIN_GAIN, "MIN_GAIN (0.10) must not be able to refuse the forced test"


def test_r2_a_forced_plan_is_made_below_every_real_gain():
    scenario_min_gain_forced()


def test_r2b_the_real_planner_gives_stages_for_the_three_cards_at_a_negative_gain():
    rows = [13440, 13440]
    forced = S.plan(rows, 0, requests=1, v100_qsa=True, cards=THREE, min_gain=-1.0e9)
    assert forced.verdict == "stages" and {st.card for st in forced.stages if st.layers > 0} == set(THREE)
    refused = S.plan(rows, 0, requests=1, v100_qsa=True, cards=THREE, min_gain=0.5)
    assert refused.verdict == "pf2a", "the same call with a real threshold is the planner's pf2a: the forced min_gain is what makes the test run"


def test_mutant_r2_min_gain_not_forced_is_caught():
    mut = V._load_mutant(SRT / "formhp_pf2b_gate.py", "cards=cards, min_gain=-1.0e9, rs=S.rates(v100_free=v100 or None)", "cards=cards, min_gain=S.MIN_GAIN, rs=S.rates(v100_free=v100 or None)")
    with pytest.raises(CAUGHT):
        scenario_min_gain_forced(mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- R3 the Soll-Kennzahl
def test_r3_reason_class_names_the_phase_and_the_known_texts():
    c = FX.reason_class
    assert c("episode ended in phase plan") == "ended_in_phase:plan" and c("episode ended in phase swap") == "ended_in_phase:swap"
    assert c("V100 reading too old (v100a,v100b) and no plan without a V100 stage") == "v100_reading"
    assert c("V100 fresh ask at the booking failed (v100a) and no plan without a V100 stage") == "v100_reading"
    assert c("graph not measured: v100a reports no graph_need_mib (pf2b_stage_info.stage_bytes)") == "graph"
    assert c("place swap refused: XferRefused: card 1: no layer can free 671094784 contiguous bytes") == "place_swap"
    assert c("V100 QSA planned for a prefix end 25425, the episode ends at 30033 (> +2048)") == "qsa_prefix"
    assert c("break: more than 8 requests in the episode") == "break" and c("abort: StageAbort: x") == "abort"
    assert c("something new") == "other" and c("-") == "other"


def _book_two(ran_first=True):
    FX.note_planned(1, THREE, 12000, 4000.0, 4200.0, left_after=5)
    FX.note_planned(2, THREE, 14000, 4100.0, 4300.0, left_after=4)
    FX.note_outcome(1, True, 4 if ran_first else 0, 5100.0 if ran_first else 0.0, 4300.0, "-" if ran_first else "episode ended in phase swap", episode=3)
    FX.note_outcome(2, False, 0, 0.0, 4300.0, "episode ended in phase plan", episode=4)


def test_r3_the_line_counts_planned_ran_refused_by_class_and_grades_against_the_soll():
    _book_two()
    s = FX.summary()
    assert (s["planned"], s["ran"], s["refused"], s["unplanned"], s["unresolved"]) == (2, 1, 1, 0, 0) and s["share"] == 0.5 and s["passes"] == 4 and s["first_ran"] == 1
    assert s["classes"] == {"ended_in_phase:plan": 1} and s["ran3"] == 1 and s["planned3"] == 2 and s["plannedA"] == 0
    line = fe.line_for(fe._FEATURES[FX.NAME], 60.0)
    assert line.startswith("FEATURE-EFFECT name=pf2b-forced-run ") and "verdict=OK" in line and "target=0.5" in line, line
    for part in ("forced_planned=2", "ran=1", "refused=1", "unresolved=0", "ran_three_card=1/2", "first_ran_forced=#1", "ran_passes=4", "ran_tok_s_p50=5100", "today_tok_s_p50=4300",
                 "refusals=ended_in_phase:plan:1"):
        assert part in line, (part, line)


def test_r3_verdicts_idle_ok_impl_gap_no_effect():
    fe.reset_for_tests()
    FX._reg()
    f = fe._FEATURES[FX.NAME]
    assert FX._verdict(f, 60.0)[0] == "idle"
    FX.note_planned(1, THREE, 12000, 4000.0, 4200.0, left_after=5)
    assert FX._verdict(f, 60.0)[0] == "idle", "planned, no outcome yet"
    FX.note_outcome(1, False, 0, 0.0, 0.0, "episode ended in phase plan")
    v = FX._verdict(f, 60.0)
    assert v[0] == "NO_EFFECT" and "ended_in_phase:plan:1" in v[1], v
    FX.note_planned(2, THREE, 12000, 4000.0, 4200.0, left_after=4)
    FX.note_planned(3, THREE, 12000, 4000.0, 4200.0, left_after=3)
    FX.note_outcome(2, True, 2, 4800.0, 4300.0, "-")
    assert FX._verdict(f, 60.0)[0] == "IMPL_GAP", "1 of 3 RAN: share 0.33 below the Soll"
    FX.note_outcome(3, True, 3, 4900.0, 4300.0, "-")
    assert FX._verdict(f, 60.0)[0] == "OK", "2 of 3"


def scenario_ran_means_a_finished_pass(fx=FX):
    fx.reset_for_tests()
    fx.note_planned(1, THREE, 12000, 4000.0, 4200.0, left_after=5)
    fx.note_outcome(1, True, 0, 0.0, 4300.0, "abort: StageAbort: x")          # GO went out, no pass finished: not RAN
    s = fx.summary()
    assert s["ran"] == 0 and s["refused"] == 1 and s["classes"] == {"abort": 1}, s
    fx.note_planned(2, THREE, 12000, 4000.0, 4200.0, left_after=4)
    fx.note_outcome(2, True, 2, 5000.0, 4300.0, "-")
    assert fx.summary()["ran"] == 1 and fx.summary()["passes"] == 2


def test_r3_ran_needs_a_finished_pass_and_a_rate_not_only_go():
    scenario_ran_means_a_finished_pass()


def test_mutant_r3_ran_counted_for_a_pass_less_episode_is_caught():
    mut = V._load_mutant(SRT / "formhp_pf2b_forcefx.py", "        ran = int(passes) >= 1 and float(tok_s) > 0.0", "        ran = bool(went)")
    with pytest.raises(CAUGHT):
        scenario_ran_means_a_finished_pass(mut)


def test_r3_the_summary_line_comes_once_when_the_last_slot_is_resolved(caplog):
    caplog.set_level(logging.INFO)
    FX.note_planned(1, THREE, 12000, 4000.0, 4200.0, left_after=1)
    FX.note_outcome(1, True, 3, 5000.0, 4300.0, "-")
    assert not [r for r in caplog.records if FX.SUMMARY_MARK in r.getMessage()], "a slot is left: no summary yet"
    FX.note_planned(2, THREE, 12000, 4000.0, 4200.0, left_after=0)
    assert not [r for r in caplog.records if FX.SUMMARY_MARK in r.getMessage()], "planned, no outcome: not resolved"
    FX.note_outcome(2, False, 0, 0.0, 4300.0, "episode ended in phase swap")
    FX.note_outcome(2, False, 0, 0.0, 4300.0, "episode ended in phase swap")
    lines = [r.getMessage() for r in caplog.records if FX.SUMMARY_MARK in r.getMessage()]
    assert len(lines) == 1 and "verdict=OK" in lines[0] and "forced_planned=2" in lines[0] and "ran=1" in lines[0] and "ended_in_phase:swap:1" in lines[0], lines


def test_r3_the_switch_off_books_nothing(monkeypatch):
    monkeypatch.setenv(FX.ENV, "0")
    FX.note_planned(1, THREE, 12000, 4000.0, 4200.0, left_after=0)
    FX.note_outcome(1, True, 3, 5000.0, 4300.0, "-")
    assert FX.summary()["planned"] == 0 and FX.summary()["ran"] == 0


def test_r3_an_unplanned_slot_is_counted_not_silent(caplog):
    caplog.set_level(logging.INFO)
    ep = G.Episode(26880, 0)
    assert G._maybe_force(ep, [13440, 13440], F._Plan("pf2a"), F._fake_S([], forced_verdict="pf2a"), v100={}, caps=None, offers=None) is None
    s = FX.summary()
    assert s["unplanned"] == 1 and s["planned"] == 0


# -- wiring: the gate books the plan, the executor books the outcome
def scenario_gate_books_the_plan(gate=G):
    ep = gate.Episode(26880, 0)
    fp = gate._maybe_force(ep, [13440, 13440], F._Plan("pf2a"), F._fake_S([]), v100={}, caps=None, offers=None)
    assert fp is not None
    s = FX.summary()
    assert s["planned"] == 1 and s["planned3"] == 1 and s["left_after"] == 5, s


def test_r3_the_gate_books_the_forced_plan_into_the_effect():
    scenario_gate_books_the_plan()


def test_mutant_r3_the_gate_does_not_book_the_plan_is_caught():
    mut = V._load_mutant(SRT / "formhp_pf2b_gate.py", "        _fx.note_planned(n, cards, tokens, float(fp.tok_s), float(fp.pf2a_tok_s), left_after=left)", "        pass")
    with pytest.raises(CAUGHT):
        scenario_gate_books_the_plan(mut)


def scenario_exec_books_the_outcome(ex=EX):
    FX.note_planned(2, THREE, 26880, 5200.0, 4700.0, left_after=4)
    run = F._run(True)
    run.clock = {"passes": 3, "tokens": 26880, "wall_ms": 5000.0, "mbs": 6}
    stub = types.SimpleNamespace(today_rate={"x": 4500.0})
    ex.HostPassExecutor._forced_line(stub, run, 5376.0)
    s = FX.summary()
    assert s["ran"] == 1 and s["passes"] == 3 and s["tok_s"] == [5376.0], s


def test_r3_the_executor_books_the_outcome_with_its_passes(caplog):
    caplog.set_level(logging.INFO)
    scenario_exec_books_the_outcome()
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-PF2B-FORCED episode=")]
    assert len(lines) == 1 and "passes=3" in lines[0] and "result=RAN" in lines[0], lines


def test_mutant_r3_the_executor_does_not_book_the_outcome_is_caught():
    mut = V._load_mutant(SRT / "formhp_pf2b_exec.py", "            _fx.note_outcome(int(fo.get(\"n\", 0)), went, passes, tok_s, today, err, episode=getattr(run, \"episode\", None))", "            pass")
    with pytest.raises(CAUGHT):
        scenario_exec_books_the_outcome(mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- R4 PF1B3 on the pending-event form
def _events(m=vh, n=2):
    for _ in range(n):
        m.v100_event_ask()
        time.sleep(0.05)


def test_r4_the_planning_event_never_waits_and_the_booking_ask_waits_for_its_own_answer():
    with V.Peer(free_mib=9000.0) as p:
        vh.register_v100(3, V._Word(free=5000), total_mib=16144.0, bdf=BDF, label="v100a")
        nv.register_ask_socks({BDF: p.path}, {BDF: "580.test"})
        assert nv.connect() is True
        assert nv._S["client"].__call__.__func__ is nv.AskClient.__call__ and not hasattr(nv, "DEADLINE_S") and not hasattr(nv, "BREAKER_S"), "the planning event keeps the pending form (no deadline)"
        assert vh.v100_event_ask()[3] is None, "event 1: ONE ask sent, no figure yet (the pending form, main decision D)"
        time.sleep(0.05)
        p.state["free"] = 3000.0
        r = vh.v100_booking_ask([3])
        assert r[3].ok and vh.v100_free_now(3) == (3000.0, "nvml"), "the booking's figure is ITS answer (3000), not the answer of the planning event's ask (9000)"


def scenario_booking_answer_stays_for_the_next_event(client=None):
    with V.Peer(free_mib=9000.0) as p:
        vh.register_v100(3, V._Word(free=5000), total_mib=16144.0, bdf=BDF, label="v100a")
        nv.register_ask_socks({BDF: p.path}, {BDF: "580.test"})
        assert nv.connect() is True
        if client is not None:
            nv.set_client(client(nv._S["socks"], pids=nv._S["pids"]))
        _events()
        r = vh.v100_booking_ask([3])
        assert r[3].ok
        ev = vh.v100_event_ask()
        assert ev[3] is not None, "the next planning event takes the booking's answer: it does not plan WITHOUT a figure for the card (AskPending) just because the booking asked"


def test_r4_the_answer_of_the_bookings_ask_is_the_next_events_figure():
    scenario_booking_answer_stays_for_the_next_event()


def test_mutant_r4_the_bookings_answer_is_not_kept_is_caught():
    mut = V._load_mutant(SRT / "formhp_peer_vramask.py", "                    self._carry[bdf] = dict(rep)\n", "                    pass\n")
    with pytest.raises(CAUGHT):
        scenario_booking_answer_stays_for_the_next_event(mut.AskClient)


def test_r4_a_booking_ask_that_misses_its_deadline_is_named_and_the_breaker_skips_the_next():
    with V.Peer(free_mib=9000.0) as p:
        vh.register_v100(3, V._Word(free=5000), total_mib=16144.0, bdf=BDF, label="v100a")
        nv.register_ask_socks({BDF: p.path}, {BDF: "580.test"})
        assert nv.connect() is True
        _events()
        p.state["delay"] = 0.3
        t0 = time.perf_counter()
        r1 = vh.v100_booking_ask([3])
        waited = time.perf_counter() - t0
        assert not r1[3].ok and "AskDeadline" in r1[3].why and "within 20 ms" in r1[3].why and waited < 0.2, (r1, waited)
        r2 = vh.v100_booking_ask([3])
        assert not r2[3].ok and "BookingSkipped" in r2[3].why and r2[3].ms < 5.0, r2


# ---------------------------------------------------------------------------------------------------------------------------------------------- the controls: every mutant anchor exists once and the scenario is GREEN on the unmutated copy
GATE = SRT / "formhp_pf2b_gate.py"
CONTROLS = [
    (GATE, "    if n is not None and int(n) <= k3:", scenario_three_card_start, lambda m: m),
    (GATE, "cards=cards, min_gain=-1.0e9, rs=S.rates(v100_free=v100 or None)", scenario_min_gain_forced, lambda m: m),
    (GATE, "        _fx.note_planned(n, cards, tokens, float(fp.tok_s), float(fp.pf2a_tok_s), left_after=left)", scenario_gate_books_the_plan, lambda m: m),
    (SRT / "formhp_pf2b_forcefx.py", "        ran = int(passes) >= 1 and float(tok_s) > 0.0", scenario_ran_means_a_finished_pass, lambda m: m),
    (SRT / "formhp_pf2b_exec.py", "            _fx.note_outcome(int(fo.get(\"n\", 0)), went, passes, tok_s, today, err, episode=getattr(run, \"episode\", None))", scenario_exec_books_the_outcome, lambda m: m),
    (SRT / "formhp_peer_vramask.py", "                    self._carry[bdf] = dict(rep)\n", scenario_booking_answer_stays_for_the_next_event, lambda m: m.AskClient),
]


@pytest.mark.parametrize("path,anchor,scenario,arg", CONTROLS, ids=["three_card", "min_gain", "gate_books", "ran_pass", "exec_books", "carry"])
def test_control_the_scenario_is_green_on_an_unmutated_copy(path, anchor, scenario, arg):
    mut = V._load_mutant(path, anchor, anchor)
    scenario(arg(mut))


# ---------------------------------------------------------------------------------------------------------------------------------------------- R5 the early plan (no blocking hold, no timer)
def _plan_env(monkeypatch, seen, forced_verdict="stages", natural_verdict="pf2a", ep_holder=None):
    from flliper.srt import formhp_pf2b_book as B
    from flliper.srt import formhp_pf2b_qsa as Q

    monkeypatch.setattr(B, "event_readings", lambda: {})
    monkeypatch.setattr(B, "cover_caps", lambda *a, **k: {})
    monkeypatch.setattr(B, "offers", lambda *a, **k: {})
    monkeypatch.setattr(Q, "ensure_configured", lambda: None)
    monkeypatch.setattr(Q, "refresh_capability", lambda: None)

    def plan(rows, prefix0=0, **kw):
        ep = ep_holder["ep"] if ep_holder else None
        seen.append({"cards": kw.get("cards"), "min_gain": kw.get("min_gain"), "ep_plan_at_call": getattr(ep, "plan", None), "ep_verdict_at_call": getattr(ep, "verdict", None)})
        if kw.get("cards"):
            return F._Plan(forced_verdict, tok_s=5000.0)
        return F._Plan(natural_verdict, tok_s=7777.0)       # distinguishable: the published plan must stay the forced one (5000)

    monkeypatch.setattr(S, "plan", plan)
    monkeypatch.setattr(S, "rates", lambda v100_free=None: {})


def scenario_early_plan_is_published_before_the_natural_plan(monkeypatch, gate=G):
    seen, holder = [], {}
    _plan_env(monkeypatch, seen, ep_holder=holder)
    ep = holder["ep"] = gate.Episode(26880, 0)
    gate._plan_into(ep, [13440, 13440])
    assert len(seen) == 2 and seen[0]["cards"] == THREE and seen[1]["cards"] is None, seen
    assert seen[0]["min_gain"] < -1.0e6 < S.MIN_GAIN
    nat = seen[1]
    assert nat["ep_plan_at_call"] is not None and nat["ep_verdict_at_call"] == "stages", "the forced plan stands (ep.plan) BEFORE the natural plan is even priced"
    assert ep.ready and ep.plan.verdict == "stages" and ep.verdict == "stages" and ep.forced["early"] is True and ep.forced["n"] == 1
    assert ep.forced["natural"].startswith("pf2a"), "the natural plan's verdict is written AFTER the early publish"
    assert ep.plan is not None and {st.card for st in ep.plan.stages} == set(THREE), "the natural pf2a plan never replaced it"
    return ep


def test_r5_the_three_card_forced_plan_is_published_before_the_natural_plan_is_priced(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    ep = scenario_early_plan_is_published_before_the_natural_plan(monkeypatch)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("forced #1 PLANNED EARLY" in m and "published=yes" in m and "before the natural plan" in m for m in msgs), msgs
    assert any("the natural plan, priced after the early publish" in m and "is pf2a" in m for m in msgs), msgs
    s = FX.summary()
    assert s["planned"] == 1 and len(s["early_ms"]) == 1 and s["late_plan"] == 0


def test_mutant_r5_no_early_publish_is_caught(monkeypatch):
    mut = V._load_mutant(SRT / "formhp_pf2b_gate.py", "    if not force_early_on() or force_left() <= 0:\n        return False", "    if True:\n        return False")
    with pytest.raises(CAUGHT):
        scenario_early_plan_is_published_before_the_natural_plan(monkeypatch, mut)


def scenario_natural_stages_never_replaces_the_early_plan(monkeypatch, gate=G):
    seen, holder = [], {}
    _plan_env(monkeypatch, seen, natural_verdict="stages", ep_holder=holder)
    ep = holder["ep"] = gate.Episode(26880, 0)
    gate._plan_into(ep, [13440, 13440])
    assert ep.plan is not None and ep.plan.tok_s == 5000.0, "the published (forced, three-card) plan stands; the natural 7777 tok/s plan is only priced for the line"
    assert ep.forced["natural"].startswith("stages")


def test_r5_a_natural_stages_plan_never_replaces_the_early_one(monkeypatch):
    scenario_natural_stages_never_replaces_the_early_plan(monkeypatch)


def test_mutant_r5_the_natural_plan_replaces_the_early_one_is_caught(monkeypatch):
    mut = V._load_mutant(SRT / "formhp_pf2b_gate.py", "    if p.verdict == \"stages\" and not ep.ended and not early:\n        ep.plan = p", "    if p.verdict == \"stages\" and not ep.ended:\n        ep.plan = p")
    with pytest.raises(CAUGHT):
        scenario_natural_stages_never_replaces_the_early_plan(monkeypatch, mut)


def test_r5_a_natural_stages_episode_in_a_three_card_slot_takes_the_slot_and_runs_the_forced_plan(monkeypatch):
    seen, holder = [], {}
    _plan_env(monkeypatch, seen, natural_verdict="stages", ep_holder=holder)
    ep = holder["ep"] = G.Episode(26880, 0)
    G._plan_into(ep, [13440, 13440])
    assert ep.forced["early"] is True and ep.forced["natural"].startswith("stages") and G.force_left() == 5
    assert [bool(c["cards"]) for c in seen] == [True, False], "the natural plan was priced after it"


def test_r5_from_the_fourth_forced_episode_the_plan_is_not_early_and_the_old_order_holds(monkeypatch):
    G._FORCE.update(left=3, n=3)             # three forced episodes are behind this boot
    seen, holder = [], {}
    _plan_env(monkeypatch, seen, ep_holder=holder)
    ep = holder["ep"] = G.Episode(26880, 0)
    G._plan_into(ep, [13440, 13440])
    assert [bool(c["cards"]) for c in seen] == [False, True] and ep.forced["n"] == 4 and ep.forced.get("early") is None


def test_r5_switch_off_short_episodes_and_a_v100_card_set_are_not_early(monkeypatch):
    seen, holder = [], {}
    monkeypatch.setenv(G.FORCE_EARLY_ENV, "0")
    _plan_env(monkeypatch, seen, ep_holder=holder)
    ep = holder["ep"] = G.Episode(26880, 0)
    G._plan_into(ep, [13440, 13440])
    assert [bool(c["cards"]) for c in seen] == [False, True] and ep.forced.get("early") is None, "FORCE_EARLY=0: the old order"
    monkeypatch.delenv(G.FORCE_EARLY_ENV)
    G.reset_for_tests()
    seen.clear()
    ep = holder["ep"] = G.Episode(4096, 0)
    G._plan_into(ep, [4096])
    assert ep.forced is None and G.force_left() == 6 and [bool(c["cards"]) for c in seen] == [False], "4096 rows: no slot, no early plan"
    monkeypatch.setenv(G.FORCE_CARDS_ENV, "5090,3080a,v100a")
    G.reset_for_tests()
    seen.clear()
    ep = holder["ep"] = G.Episode(26880, 0)
    G._plan_into(ep, [13440, 13440])
    assert [bool(c["cards"]) for c in seen] == [False, True] and ep.forced.get("early") is None, "a card set with a V100 card needs its reading: not early"


def test_r5_an_early_plan_that_cannot_be_made_uses_one_slot_is_counted_and_the_natural_flow_goes_on(monkeypatch):
    seen, holder = [], {}
    _plan_env(monkeypatch, seen, forced_verdict="pf2a", ep_holder=holder)
    ep = holder["ep"] = G.Episode(26880, 0)
    G._plan_into(ep, [13440, 13440])
    assert ep.forced is None and G.force_left() == 5, "ONE slot used, not two (the late path leaves an episode alone whose slot the early path took)"
    assert ep.force_slot_taken == 1 and FX.summary()["unplanned"] == 1
    assert [bool(c["cards"]) for c in seen] == [True, False], seen


def test_r5_an_episode_that_ended_before_the_early_plan_is_not_published(monkeypatch):
    seen, holder = [], {}
    _plan_env(monkeypatch, seen, ep_holder=holder)
    ep = holder["ep"] = G.Episode(26880, 0)
    ep.ended = True
    G._plan_into(ep, [13440, 13440])
    assert ep.plan is None and not ep.ready


def test_r5_the_line_names_the_early_publish(monkeypatch):
    seen, holder = [], {}
    _plan_env(monkeypatch, seen, ep_holder=holder)
    ep = holder["ep"] = G.Episode(26880, 0)
    G._plan_into(ep, [13440, 13440])
    FX.note_outcome(1, True, 3, 5000.0, 4300.0, "-")
    line = fe.line_for(fe._FEATURES[FX.NAME], 60.0)
    assert "early_published=1/1" in line and "verdict=OK" in line, line


EARLY_CONTROLS = [
    (GATE, "    if not force_early_on() or force_left() <= 0:\n        return False", scenario_early_plan_is_published_before_the_natural_plan),
    (GATE, "    if p.verdict == \"stages\" and not ep.ended and not early:\n        ep.plan = p", scenario_natural_stages_never_replaces_the_early_plan),
]


@pytest.mark.parametrize("path,anchor,scenario", EARLY_CONTROLS, ids=["early_publish", "no_replace"])
def test_control_the_early_scenarios_are_green_on_an_unmutated_copy(monkeypatch, path, anchor, scenario):
    mut = V._load_mutant(path, anchor, anchor)
    scenario(monkeypatch, mut)


def test_r5_an_unreadable_early_plan_is_a_finding_not_an_exception(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    seen, holder = [], {}
    _plan_env(monkeypatch, seen, ep_holder=holder)
    nat = S.plan

    def plan(rows, prefix0=0, **kw):
        if kw.get("cards"):
            return types.SimpleNamespace(verdict="stages", reason="x", stages=[])       # a plan object without tok_s / gain: the figures cannot be read
        return nat(rows, prefix0, **kw)

    monkeypatch.setattr(S, "plan", plan)
    ep = holder["ep"] = G.Episode(26880, 0)
    G._plan_into(ep, [13440, 13440])                 # must not raise
    assert ep.forced is None and ep.force_slot_taken == 1 and G.force_left() == 5 and FX.summary()["unplanned"] == 1
    assert any("the early forced plan cannot be read" in r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING)
