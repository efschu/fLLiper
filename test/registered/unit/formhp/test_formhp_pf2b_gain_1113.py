# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5a-1113 (PF5a): the MEASURED gain of a PF2b stage episode against today's path.

Read at the code (rev 478c707bec): ``HostPassExecutor.note_today_pass`` had no caller, so ``today_tok_s`` of every FORMHP-PF2B-RUN line was 0 and the FEATURE-EFFECTs ``pf2b-run`` /
``pf2b-forced-run`` could never price a stage pass against today's path; the stage pass wall was taken without the stream sync that ends PrefillClock's wall. PF5a:

  G1  today's baseline = the median tok/s of today's own PrefillClock rounds near the pass size (idle rounds preferred); none near -> no baseline, never an invented one
  G2  a round that belongs to a STAGE pass is not a today's round (closes inside the pass; or right after it with the same rows)
  G3  PrefillClock.end_window feeds the store next to chunk_fit.note_prefill_round
  G4  the stage pass wall ends after the stream sync (formhp_pdconc_tsafe.stream_sync), once per pass
  G5  an episode that ran prints ONE FORMHP-PF2B-PIPE line (stages, layers per card, passes, tokens, wall, tok/s, today, gain measured + planned, ready_ms); the RUN line carries the measured
      today_tok_s; an episode without a pass prints none; the switch FLLIPER_FORMHP_PF2B_GAIN=0 restores the old behaviour
  G6  FEATURE-EFFECT pf2b-gain and the forced-run summary carry the measured gain

MUTANTS (the scenario must fail on each): stage-pass rounds counted as today's, the stage pass without its sync, the pass rows not kept, the RUN line without the measured today, the
PrefillClock feed removed."""

from __future__ import annotations

import importlib.util
import logging
import pathlib
import sys
import time
import types

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_pf2b_boot as BT
from flliper.srt import formhp_pf2b_exec as EX
from flliper.srt import formhp_pf2b_forcefx as FX
from flliper.srt import formhp_pf2b_gain as G
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_regions as RG
from flliper.srt.layers.moe import formhp_control as FC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

HERE = pathlib.Path(__file__).parent
SRT = pathlib.Path(G.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)


def _load(fname: str, tag: str):
    spec = importlib.util.spec_from_file_location(tag, str(HERE / fname))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


E = _load("test_formhp_pf2b_exec_1109.py", "exec_helpers_pf5a")      # make / batch / MR / FakeSwap / _all_routes
_N = [0]


def _mutant(path: pathlib.Path, old: str, new: str):
    src = path.read_text()
    assert src.count(old) == 1, (path.name, old, src.count(old))
    _N[0] += 1
    name = f"_mutant_pf5a_{path.stem}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(G.ENV, raising=False)
    monkeypatch.delenv(FX.ENV, raising=False)
    EX.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=E._all_routes(segs), regions={}))
    monkeypatch.setattr(BT, "fits", lambda rp, specs: None)
    G.reset_for_tests()
    FX.reset_for_tests()
    fe.reset_for_tests()
    yield
    EX.reset_for_tests()
    G.reset_for_tests()


class _Cap(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _capture():
    h = _Cap()
    root = logging.getLogger()
    old = root.level
    root.setLevel(logging.INFO)
    root.addHandler(h)
    return h, lambda: (root.removeHandler(h), root.setLevel(old))


# ---------------------------------------------------------------------------------------------------------------------------------------------- G1 baseline
def _rounds(n, tokens, wall_ms, act="idle"):
    G.set_activity(act)
    for _ in range(n):
        G.note_round(tokens, wall_ms)
    G.set_activity("idle")


def test_g1_the_baseline_is_the_median_tok_s_of_the_rounds_near_the_pass_size():
    _rounds(5, 8000, 2000.0)                    # 4000 tok/s
    _rounds(1, 8000, 1000.0)                    # an outlier: the median holds
    ms, src = G.predict_today_ms(8000)
    assert src == "near-idle" and abs(ms - 2000.0) < 1e-6, (ms, src)
    ms2, _ = G.predict_today_ms(9000)           # inside 0.6 .. 1.7 x: the same rate on the other size
    assert abs(ms2 - 2250.0) < 1e-6
    tok_s, cover, src = G.episode_baseline([8000, 8000])
    assert abs(tok_s - 4000.0) < 1e-6 and cover == 1.0 and src == "near-idle"


def test_g1_no_near_round_is_no_baseline_never_an_invented_one():
    _rounds(5, 8000, 2000.0)
    assert G.predict_today_ms(30000) == (None, "-") and G.predict_today_ms(2000) == (None, "-")
    assert G.episode_baseline([30000, 30000]) == (0.0, 0.0, "-")
    tok_s, cover, _ = G.episode_baseline([8000, 30000])      # half covered: the baseline over the covered pass, the coverage says so
    assert abs(tok_s - 4000.0) < 1e-6 and abs(cover - 8000.0 / 38000.0) < 1e-9


def test_g1_rounds_taken_while_no_attempt_ran_are_preferred_and_setup_rounds_are_the_fallback():
    _rounds(3, 8000, 2000.0, act="idle")        # 4000 tok/s undisturbed
    _rounds(6, 8000, 4000.0, act="setup")       # 2000 tok/s while an attempt booked / swapped
    assert G.predict_today_ms(8000) == (2000.0, "near-idle")
    G.reset_for_tests()
    _rounds(1, 8000, 2000.0, act="idle")
    _rounds(3, 8000, 4000.0, act="setup")       # fewer than MIN_QUIET idle rounds: every non-stage round counts, named
    ms, src = G.predict_today_ms(8000)
    assert src == "near-all" and abs(ms - 4000.0) < 1e-6


# ---------------------------------------------------------------------------------------------------------------------------------------------- G2 stage rounds are not today's
def scenario_stage_rounds_are_dropped(g=G):
    g.reset_for_tests()
    g.stage_pass_begin()
    g.note_round(8000, 500.0)                   # the pass's own window closed inside the pass (the host holds layer L-1)
    g.stage_pass_end(8000)
    g.note_round(8000, 500.0)                   # ... or right after it, same rows
    g.note_round(8000, 2000.0)                  # the next real today's round
    g.note_round(8000, 500.0)                   # same rows again: no pass before it, it is a real round
    n = g.stats()
    assert n["taken"] == 2 and n["dropped"] == 2, n
    assert g.predict_today_ms(8000)[0] is not None


def test_g2_a_stage_pass_window_is_not_a_todays_round():
    scenario_stage_rounds_are_dropped()


def test_mutant_g2_stage_rounds_counted_as_todays_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_gain.py", '            if _ST["in_stage"]:\n                _ST["dropped"] += 1\n                return\n', "")
    with pytest.raises(CAUGHT):
        scenario_stage_rounds_are_dropped(mut)


def test_g2_a_different_row_count_after_a_pass_is_a_real_round():
    G.stage_pass_begin()
    G.stage_pass_end(8000)
    G.note_round(4096, 1000.0)
    assert G.stats()["taken"] == 1 and G.stats()["dropped"] == 0


# ---------------------------------------------------------------------------------------------------------------------------------------------- G3 the PrefillClock feeds it
def scenario_clock_feeds(mod=None):
    from flliper.srt.layers.moe.formhp_cold_stream import PrefillClock

    pc = PrefillClock(rank=0, emit=lambda line: None) if mod is None else mod.PrefillClock(rank=0, emit=lambda line: None)
    pc.emit_bw = lambda line: None
    pc.active, pc.tokens, pc.t0, pc.since_prev_ms = True, 719, time.perf_counter() - 1.0, -1.0
    G.reset_for_tests()
    pc.end_window()
    assert G.stats()["taken"] == 1 and G.predict_today_ms(719)[0] is not None


def test_g3_the_prefill_clock_feeds_the_baseline(monkeypatch):
    monkeypatch.setattr(cf, "PREFILL_ROUNDS", [])
    scenario_clock_feeds()


def test_mutant_g3_the_prefill_clock_feed_removed_is_caught(monkeypatch):
    monkeypatch.setattr(cf, "PREFILL_ROUNDS", [])
    mut = _mutant(SRT / "layers/moe/formhp_cold_stream.py", "            _pf5a.note_round(self.tokens, wall)\n", "            pass\n")
    with pytest.raises(CAUGHT):
        scenario_clock_feeds(mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- G4 / G5 the executor
STAGES = [("5090", 0, 3), ("3080a", 3, 8)]


def _drive(ex_mod=EX, *, rounds=True, plan_figs=(5200.0, 4700.0), syncs=None, stage_noise=False):
    """One episode through the real executor on the CPU harness: READY + one stage pass (18 rows), then the end. Returns (RUN line, PIPE lines, all lines)."""
    E.X = ex_mod
    h, undo = _capture()
    try:
        G.reset_for_tests()
        if rounds:
            _rounds(4, 18, 4.0)                                # 4500 tok/s on 18-row rounds
        ex, ep, ctl, holder, finals, haus = E.make(STAGES, swap=E.FakeSwap(),
                                                   stage_fn=(lambda blk, l0, l1: G.note_round(18, 1.0)) if stage_noise else None)
        ep.plan.tok_s, ep.plan.pf2a_tok_s = plan_figs
        out = ex.on_forward(E.MR, E.batch([12, 6]))
        assert out is not None and ex.run.went
        ep.ended = True
        assert ex.on_forward(E.MR, E.batch([5])) is None
    finally:
        undo()
        E.X = EX
    pipe = [l for l in h.lines if l.startswith("FORMHP-PF2B-PIPE episode=")]
    run = [l for l in ex.lines if l.startswith("FORMHP-PF2B-RUN episode=")]
    return (run[-1] if run else ""), pipe, h.lines


def test_g5_an_episode_that_ran_prints_one_pipe_line_with_the_measured_gain():
    run, pipe, _ = _drive()
    assert len(pipe) == 1, pipe
    p = pipe[0]
    assert "result=RAN" in p and "stages=5090:[0,3),3080a:[3,8)" in p and "layers_per_card=5090:3,3080a:5" in p and "cards=2" in p and "passes=1" in p and "tokens=18" in p, p
    assert "today_tok_s=4500" in p and "today_src=near-idle" in p and "today_cover=1.00" in p, p
    assert "gain_vs_today=" in p and "gain_vs_today=?" not in p and "planned_tok_s=5200" in p and "planner_pf2a_tok_s=4700" in p and "gain_planned=+10.6%" in p, p
    assert "ready_ms=" in p and "ready_ms=-" not in p and "forced=-" in p, p
    assert "today_tok_s=4500" in run, run                                  # the RUN line has the measured base now (it said 0 on every boot before)


def test_mutant_g5_the_run_line_without_the_measured_today_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_exec.py", "        if measured > 0:\n            today = measured\n", "")
    run, _pipe, _ = _drive(mut)
    with pytest.raises(CAUGHT):
        assert "today_tok_s=4500" in run, run


def test_mutant_g5_pass_rows_not_kept_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_exec.py", "            run.pass_rows.append(rows_pass)\n", "            pass\n")
    _run, pipe, _ = _drive(mut)
    with pytest.raises(CAUGHT):
        assert pipe and "today_src=near-idle" in pipe[0], pipe


def test_g5_without_a_near_round_the_planner_figure_is_said_as_the_planner_s():
    _run, pipe, _ = _drive(rounds=False)
    assert len(pipe) == 1 and "today_src=planner" in pipe[0] and "today_tok_s=4700" in pipe[0] and "today_cover=0.00" in pipe[0], pipe


def test_g5_no_planner_figure_and_no_round_is_unknown_never_zero_gain():
    _run, pipe, _ = _drive(rounds=False, plan_figs=(0.0, 0.0))
    assert len(pipe) == 1 and "today_src=-" in pipe[0] and "gain_vs_today=?" in pipe[0] and "gain_planned=?" in pipe[0], pipe


def test_g5_an_episode_without_a_pass_prints_no_pipe_line():
    E.X = EX
    h, undo = _capture()
    try:
        ex, ep, ctl, holder, finals, haus = E.make(STAGES, swap=E.FakeSwap())
        ep._ready, ep.verdict = False, "pf2a"
        assert ex.on_forward(E.MR, E.batch([8])) is None
        ep.ended = True
        ex.on_forward(E.MR, E.batch([8]))
    finally:
        undo()
    assert not [l for l in h.lines if l.startswith("FORMHP-PF2B-PIPE episode=")]


def test_g5_the_switch_off_restores_the_old_behaviour(monkeypatch):
    monkeypatch.setenv(G.ENV, "0")
    run, pipe, _ = _drive()
    assert not pipe and "today_tok_s=0" in run, (pipe, run)
    assert G.stats()["taken"] == 0


def scenario_pass_is_synced(ex_mod=EX, monkeypatch=None):
    calls = []
    from flliper.srt import formhp_pdconc_tsafe as TS

    old = TS.stream_sync
    TS.stream_sync = lambda stream=None: calls.append(1)
    try:
        _drive(ex_mod)
    finally:
        TS.stream_sync = old
    assert len(calls) == 1, calls


def test_g4_the_stage_pass_wall_ends_after_the_stream_sync_once_per_pass():
    scenario_pass_is_synced()


def test_mutant_g4_the_stage_pass_without_its_sync_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_exec.py", "            _gain_sync()          # PF5a", "            pass          # PF5a")
    with pytest.raises(CAUGHT):
        scenario_pass_is_synced(mut)


def test_g4_a_failing_sync_is_named_once_and_does_not_break_the_pass(caplog):
    from flliper.srt import formhp_pdconc_tsafe as TS

    def boom(stream=None):
        raise RuntimeError("CUDA error: an illegal memory access")

    old = TS.stream_sync
    TS.stream_sync = boom
    caplog.set_level(logging.INFO)
    try:
        _run, pipe, lines = _drive()
    finally:
        TS.stream_sync = old
    assert len(pipe) == 1
    assert len([l for l in lines if "PF5a stage-pass sync failed" in l]) == 1


def test_g2_rounds_that_close_inside_the_executor_pass_are_dropped():
    _run, pipe, _ = _drive(stage_noise=True)
    assert G.stats()["dropped"] >= 1
    assert "today_tok_s=4500" in pipe[0], pipe       # the 1 ms round noted inside the pass (18000 tok/s) did not enter the baseline


# ---------------------------------------------------------------------------------------------------------------------------------------------- G6 the effects
def test_g6_the_gain_effect_and_the_forced_summary_carry_the_measured_gain(caplog):
    caplog.set_level(logging.INFO)
    FX.note_planned(1, ("5090", "3080a", "3080b"), 26880, 5200.0, 4700.0, left_after=0)
    G.note_episode({"tok_s": 5000.0, "today": 4000.0, "gain": 0.25})
    G.note_episode({"tok_s": 3000.0, "today": 4000.0, "gain": -0.25})
    G.note_episode({"tok_s": 3000.0, "today": 0.0, "gain": float("nan")})
    f = fe.peek(G.NAME)
    assert f is not None and f.verdict_fn is not None
    v, why, extra = f.verdict_fn(f, 60.0)
    assert v == "good" or v == "harm", (v, why)
    assert "win_episodes=3" in extra and "win_measured=2" in extra and "win_unmeasured=1" in extra and "gain_p50=" in extra, extra
    FX.note_outcome(1, True, 3, 5000.0, 4000.0, "-")
    s = FX.summary()
    assert s["gain"] == [0.25] and "ran_gain_p50=+25.0%" in FX._extra(s) and "ran_gain_measured=1/1" in FX._extra(s), FX._extra(s)
    FX.note_outcome(2, True, 3, 5000.0, 0.0, "-")
    assert "ran_gain_measured=1/2" in FX._extra(FX.summary())
