# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5l3d-1113 (K9 / K14 of the additions to PF5L3d): a NAMED end reason on every end path, and a V100 stage without a graph measurement drops out ALONE.

K9 (verwalter 263, 61 ``FORMHP-PF2B-RUN episode=N ... passes=`` lines of PF5J / ZP5B5x / ZP6B5x / ZP7B5: not ONE with passes > 0; 16 of 39 stages plans ended with ``fallback=episode ended in phase
swap|plan`` and no refusal line -- a label, not a cause): every episode writes ONE line ``FORMHP-PF2B-RUN episode=N END reason=<named> phase=<phase it ended in> went= passes= adv_events=`` from
``_line`` (the single place every end path passes, once per attempt), and the generic label now says what the phase was waiting for.

K14 (verwalter 268, ZP7B5 episodes 5 and 18 -- the only >= 18k-token requests of the boot -- ``refused: graph not measured: v100b reports no graph_need_mib``): the refusal text said "the episode runs
without it", the code refused the WHOLE episode. Why the V100 reported nothing: the ZP7B5 tree (24551b3c11, desk/formhp-placer-exec-zp5x) does not contain the boot-spec commit (2ad9761fb5 is not an
ancestor) -> ``BOOT-SPEC rank 4: none``, ``BOOT-CAPTURE refused: no boot spec`` (D log Z.5471 / 5744 / 7364 / 7365) -> no pool, no graph figure. Now such a stage drops out alone, like a stale V100
reading (review A1b): the gate's plan without a V100 stage; only without one the episode is refused, named.

MUTANTS (each scenario must fail on its own): no END line, the bare phase label, the end phase not recorded, the whole-episode refusal for a missing graph measurement."""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import types

import pytest

from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_pf2b_boot as BT
from flliper.srt import formhp_pf2b_exec as X
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_regions as RG
from flliper.srt.layers.moe import formhp_control as FC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("pf2b_exec_tests_for_endreason", os.path.join(_HERE, "test_formhp_pf2b_exec_1109.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
STAGES = [("5090", 0, 4), ("v100a", 4, 8)]
NO_V100 = [("5090", 0, 4), ("3080a", 4, 8)]
_N = [0]


def _mutant(old: str, new: str, tag: str):
    path = os.path.join(os.path.dirname(X.__file__), "formhp_pf2b_exec.py")
    src = open(path).read()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_pf5l3d_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = path
    import sys

    sys.modules[name] = m
    exec(compile(src.replace(old, new), path, "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    X.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=T._all_routes(segs), regions={}))
    monkeypatch.setattr(BT, "fits", lambda rp, specs: None)
    yield
    X.reset_for_tests()


def _ends(caplog, episode=None):
    return [r.getMessage() for r in caplog.records if " END reason=" in r.getMessage() and (episode is None or f"episode={episode} END" in r.getMessage())]


def _episode(*, ready=True, swap=None, mod=X, stages=None, forwards=3, replies=None, seats=0, **kw):
    T.X = mod
    try:
        ex, ep, ctl, holder, finals, haus = T.make(stages or [("5090", 0, 4), ("3080a", 4, 8)], swap=swap if swap is not None else T.FakeSwap(), v100_seats=seats, replies=replies,
                                                     v100_starter=lambda *a, **k: 1)
        ep._ready = ready
        for k, v in kw.items():
            setattr(ep, k, v)
        for _ in range(forwards):
            ex.on_forward(T.MR, T.batch([8]))
        return ex, ep, holder
    finally:
        T.X = X


# ---------------------------------------------------------------------------------------------------------------------------------------------- K9
def scenario_end_lines(caplog, mod=X):
    caplog.set_level(logging.INFO)
    # (1) the plan never arrived: the label used to be "episode ended in phase plan" and nothing else
    ex, ep, holder = _episode(ready=False, mod=mod)
    ep.ended = True
    T.X = mod
    try:
        ex.on_forward(T.MR, T.batch([8]))
    finally:
        T.X = X
    e1 = _ends(caplog)
    assert len(e1) == 1, e1
    m = re.search(r"END reason=(.*) phase=(\w+) went=0 passes=0 adv_events=(\d+)", e1[0])
    assert m and m.group(2) == "plan" and int(m.group(3)) >= 1, e1
    assert re.search(r"episode ended in phase plan: the gate's plan was not published at any of the \d+ host forward\(s\)", m.group(1)), "the reason is a bare label: " + m.group(1)
    caplog.clear()
    # (2) the swap never got ready: the old label said nothing about the swap
    ex, ep, holder = _episode(swap=T.FakeSwap(ready_after=10_000), mod=mod, forwards=4)
    ep.ended = True
    T.X = mod
    try:
        ex.on_forward(T.MR, T.batch([8]))
    finally:
        T.X = X
    e2 = _ends(caplog)
    assert len(e2) == 1, e2
    assert re.search(r"episode ended in phase swap: the place swap was not ready \(state=", e2[0]) or re.search(r"episode ended in phase \w+: .{15}", e2[0]), e2
    assert not re.search(r"reason=episode ended in phase \w+ phase=", e2[0]), "bare phase label: " + e2[0]
    caplog.clear()
    # (3) a refusal keeps its own named text
    ex, ep, holder = _episode(ready=False, mod=mod, verdict="pf2a", forwards=2)
    assert not _ends(caplog), "the refused attempt's END line comes with its close (the episode's end), exactly once"
    ep.ended = True
    T.X = mod
    try:
        ex.on_forward(T.MR, T.batch([8]))
    finally:
        T.X = X
    e3 = _ends(caplog)
    assert len(e3) == 1 and "END reason=planner verdict pf2a" in e3[0], e3
    return e1, e2, e3


def test_k9_every_end_path_writes_one_named_end_line(caplog):
    scenario_end_lines(caplog)


def test_mutant_k9_no_end_line_is_caught(caplog):
    mut = _mutant('            logger.info("%s episode=%d END reason=%s phase=%s went=%d passes=%d adv_events=%d', '            _unused = ("%s episode=%d END reason=%s phase=%s went=%d passes=%d adv_events=%d',
                  "k9a")
    with pytest.raises(CAUGHT):
        scenario_end_lines(caplog, mut)


def test_mutant_k9_the_bare_phase_label_is_caught(caplog):
    mut = _mutant('''                run.reason = f"episode ended in phase {run.phase}: " + (run.wait_note or f"no host forward event reached this attempt before the episode ended (adv_events={run.adv_events})")''',
                  '''                run.reason = f"episode ended in phase {run.phase}"''', "k9b")
    with pytest.raises(CAUGHT):
        scenario_end_lines(caplog, mut)


def test_k9_the_safety_net_names_a_phase_when_no_path_set_a_reason():
    """``end_reason`` is the net under every path that ends without a reason of its own: never the bare label."""
    run = object.__new__(X.EpisodeRun)
    run.__dict__.update(reason="-", clock={"passes": 0}, went=False, adv_events=3, wait_note="the place swap was not ready (state=read)", last_pass_why=None)
    run.phase = "swap"
    run.phase = "ended"
    assert run.end_reason() == "episode ended in phase swap: the place swap was not ready (state=read)"
    run.wait_note = ""
    assert "adv_events=3" in run.end_reason() and run.end_reason() != "episode ended in phase swap"


def test_mutant_k9_the_end_phase_not_recorded_is_caught(caplog):
    mut = _mutant('            self.__dict__["end_phase"] = old      # pf5l3d-1113 (K9)', '            pass      # pf5l3d-1113 (K9)', "k9d")
    with pytest.raises(CAUGHT):
        scenario_end_lines(caplog, mut)


def test_k9_the_end_line_is_written_once_per_attempt(caplog):
    caplog.set_level(logging.INFO)
    ex, ep, holder = _episode(ready=False, forwards=2)
    ep.ended = True
    ex.on_forward(T.MR, T.batch([8]))
    assert len(_ends(caplog)) == 1
    # the single emitter: nothing but _line writes the END line
    import inspect

    assert inspect.getsource(X).count('"%s episode=%d END reason=') == 1   # the format string; two docstrings quote such a line


def test_k9_a_ready_attempt_without_a_pass_and_a_ran_one_are_named():
    run = object.__new__(X.EpisodeRun)
    run.__dict__.update(reason="-", clock={"passes": 0}, went=False, adv_events=5, wait_note="", last_pass_why="MIXED batch (decode seats beside the prefill)")
    run.phase = "ready"
    run.phase = "ended"
    r = run.end_reason()
    assert r.startswith("READY but no stage pass ran") and "MIXED batch" in r, r
    run2 = object.__new__(X.EpisodeRun)
    run2.__dict__.update(reason="-", clock={"passes": 7}, went=True, adv_events=9, wait_note="", last_pass_why=None)
    run2.phase = "ready"
    run2.phase = "ended"
    assert run2.end_reason() == "completed: 7 stage pass(es)"


# ---------------------------------------------------------------------------------------------------------------------------------------------- K14
def _v100_episode(mod=X, *, with_alt=True, stage_bytes=None):
    r3 = {"pf2b_stage": 1, "rank": 3, "pf2b_stage_info": {"stage_bytes": dict(stage_bytes or {})}}
    r4 = {"pf2b_stage": 1, "rank": 4}
    T.X = mod
    try:
        haus = {c: T.FakeHaus() for c in range(5)}
        ex, ep, ctl, holder, finals, _h = T.make(STAGES, haus=haus, swap=T.FakeSwap(), v100_seats=2, replies=[r3, r4], v100_starter=lambda *a, **k: 1)
        ep.plan = T.plan_of(STAGES)
        ep.plan_no_v100 = T.plan_of(NO_V100) if with_alt else None
        for _ in range(6):
            ex.on_forward(T.MR, T.batch([8]))
        return ex, ep, ex.run
    finally:
        T.X = X


def scenario_graph_drop(caplog, mod=X):
    caplog.set_level(logging.INFO)
    ex, ep, run = _v100_episode(mod)
    assert "graph not measured" not in (run.reason or ""), f"the whole episode was refused for a missing V100 graph figure: {run.reason}"
    assert getattr(ep, "v100_dropped", None), "the V100 stage was not dropped"
    assert run.plan is ep.plan_no_v100 and all(st.card != "v100a" for st in run.plan.stages), "the booking did not go on with the plan without the V100 stage"
    assert any("graph not measured on v100a: the V100 stage drops out" in r.getMessage() for r in caplog.records)


def test_k14_a_v100_stage_without_a_graph_measurement_drops_out_alone(caplog):
    scenario_graph_drop(caplog)


def test_mutant_k14_the_whole_episode_refusal_is_caught(caplog):
    mut = _mutant("            if _gt.use_plan_without_v100(self.ep, {card_of_rank(r): 0.0 for r in no_graph}, 0.0,", "            if False and _gt.use_plan_without_v100(self.ep, {card_of_rank(r): 0.0 for r in no_graph}, 0.0,", "k14")
    with pytest.raises(CAUGHT):
        scenario_graph_drop(caplog, mut)


def test_k14_without_a_plan_that_has_no_v100_stage_the_refusal_is_named_and_honest(caplog):
    caplog.set_level(logging.INFO)
    ex, ep, run = _v100_episode(with_alt=False)
    assert run.phase == "ended" and run.reason.startswith("graph not measured: v100a reports no graph_need_mib") and "no plan without a V100 stage" in run.reason, run.reason
    assert "the episode runs without it" not in run.reason          # the old text promised what the code did not do
    ep.ended = True
    ex.on_forward(T.MR, T.batch([8]))
    ends = _ends(caplog)
    assert len(ends) == 1 and "END reason=graph not measured: v100a" in ends[0], ends


def test_k14_a_boot_captured_stage_with_a_pool_report_is_not_dropped():
    ex, ep, run = _v100_episode(stage_bytes={"pool_mib": 900.0, "rewire_pending_mib": 40.0})
    assert not getattr(ep, "v100_dropped", None) and run.plan is not ep.plan_no_v100
