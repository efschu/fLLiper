# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5l3e-1113 (the bote's finding on boot 6db857a49d: prefill -17 % at chunks >= 12288 tokens, median 4496 against 4911 tok/s of PF5J, beside 22 PF2b episodes in 12 minutes).

What the D log shows (read, not guessed): the planning is NOT synchronous on the prefill path -- ``formhp_pf2b_gate.episode_begin`` queues ``_plan_into_done`` on the gate worker (``_POOL.submit``),
the scheduler thread only reads the household and the QSA facts; but the worker's exact plan is Python CPU that holds the GIL against the prefill's collect (``gate_cpu_ms=379 plan_ms=483``),
44 plan lines = 10 002 ms of gate CPU in the boot, and 14 of the 44 re-planned a request signature (tokens, prefix0, requests) that an episode 0-2 s earlier had planned with the same verdict
(tokens=89758 prefix0=0 requests=1 / :44 / :44: 965 ms CPU for ONE signature; 2395 ms of the 10 002 are plans beyond the first of their signature). Whether the GIL hold IS the 17 % is
UNBELEGT: the instruments that show it are the ``gate_cpu_ms=`` of every plan line against the ``FORMHP-PFPY ... py_ms`` / ``FORMHP-PFPOOL PASS ... rows=`` lines of the passes that overlap it.

The fix is the bound at the cause that IS measured: an episode whose decision follows within PLAN_REUSE_S (5 s) of a FINISHED, unforced plan of the SAME signature takes that plan at once -- no worker
task, no CPU, the plan is READY before the first forward. Never an episode that took a forced slot; never an unfinished plan.

  R1  the second episode of a signature is planned from the first one's result: ONE ``_plan_into`` run, the plan is ready at the begin, the verdict (stages and pf2a) is the first one's
  R2  another signature (tokens / prefix0 / requests), an expired window, a forced episode, a switch of 0 -> planned again

MUTANTS (each scenario must fail on its own): reuse across signatures, reuse without the window, reuse of a forced plan."""

from __future__ import annotations

import importlib.util
import logging
import os
import pathlib
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_gate as G  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

SRT = pathlib.Path(G.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


def _mutant(old, new, tag):
    path = SRT / "formhp_pf2b_gate.py"
    src = path.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_pf5l3e_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(G.SMOKE_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_RUNNER", raising=False)
    monkeypatch.delenv(G.PLAN_REUSE_S_ENV, raising=False)
    G.reset_for_tests()
    yield
    G.reset_for_tests()


def _activate(mod, monkeypatch, tmp_path):
    log = tmp_path / f"smoke_{id(mod)}.log"
    log.write_text("PF2B-STAGESMOKE coherence ... ok=1\nPF2B-STAGESMOKE DONE rc=0\n")
    monkeypatch.setenv(mod.SMOKE_ENV, str(log))
    monkeypatch.setattr(mod, "REAL_RUNNER", True)
    monkeypatch.setattr(mod, "build_sites", lambda srt_dir=None: {k: (2, 2) for k in mod.REQUIRED_KINDS})
    mod.ensure_selftest(sync=True)
    assert mod.state().active
    calls = []
    real = mod._plan_into

    def counted(ep, rows):
        calls.append(sum(rows))
        return real(ep, rows)

    monkeypatch.setattr(mod, "_plan_into", counted)
    monkeypatch.setattr(mod, "force_left", lambda: 0)      # no forced slot: the plain path (a forced episode is never reused)
    return calls


def scenario_reuse(monkeypatch, tmp_path, mod=G, caplog=None):
    calls = _activate(mod, monkeypatch, tmp_path)
    rest = 13440 * 5
    ep1 = mod.episode_begin(rest, 0, sync=True)
    assert ep1 is not None and ep1.ready and ep1.plan.verdict == "stages" and len(calls) == 1
    ep2 = mod.episode_begin(rest, 0, sync=True)          # the next decision of the same request, a moment later
    assert len(calls) == 1, "the same signature was planned AGAIN (gate CPU against the prefill's GIL)"
    assert ep2.ready and ep2.plan is ep1.plan and ep2.verdict == "stages" and getattr(ep2, "plan_reused", False) and ep2.plan_done
    other = mod.episode_begin(rest + 13440, 0, sync=True)  # another rest: another signature -> planned
    assert len(calls) == 2 and not getattr(other, "plan_reused", False)
    # a pf2a verdict is reused too (the cheap, the common case)
    s1 = mod.episode_begin(2048, 0, sync=True)
    n = len(calls)
    s2 = mod.episode_begin(2048, 0, sync=True)
    assert len(calls) == n and s2.verdict == s1.verdict == "pf2a" and not s2.ready


def test_r1_the_second_episode_of_a_signature_takes_the_first_ones_plan(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    scenario_reuse(monkeypatch, tmp_path)
    assert any("plan episode: REUSED the plan of the episode" in r.getMessage() for r in caplog.records)


def scenario_ended_while_planned(monkeypatch, tmp_path, mod=G):
    """formhp-pf2b-planreuse-ended-1130 (411). Z1E38 30.11.: the episode of a request's first decision ended inside the 526 ms of its
    planning; the next decision's episode 0.1 s later "REUSED the plan ... verdict=stages" -- and had no plan: "the gate's plan was not published
    at any of the 12 host forward(s) ... (verdict=stages, plan none, planning 526 ms)", 150 651 rows on today's path."""
    calls = _activate(mod, monkeypatch, tmp_path)
    counted = mod._plan_into
    state = {"first": True}

    def ended_first(ep, rows):
        if state["first"]:
            state["first"] = False
            ep.ended = True                    # the scheduler dropped this decision while the gate was planning it
        return counted(ep, rows)

    monkeypatch.setattr(mod, "_plan_into", ended_first)
    rest = 13440 * 5
    ep1 = mod.episode_begin(rest, 0, sync=True)
    assert ep1.verdict == "stages" and ep1.plan is None and not ep1.ready and ep1.plan_done, "an ended episode publishes no plan"
    assert getattr(ep1, "plan_made", None) is not None and ep1.plan_made.verdict == "stages", "what its planning made is kept for the next decision"
    ep2 = mod.episode_begin(rest, 0, sync=True)
    assert len(calls) == 1, "the signature was planned once"
    assert ep2.verdict == "stages" and ep2.ready and ep2.plan is ep1.plan_made and getattr(ep2, "plan_reused", False), \
        "the next decision's episode has the verdict stages AND the plan: it does not wait for a plan nobody makes"
    ep3 = mod.episode_begin(rest, 0, sync=True)          # and the one after it takes ep2's published plan as before
    assert len(calls) == 1 and ep3.ready and ep3.plan is ep1.plan_made


def test_411_an_episode_that_ended_while_it_was_planned_hands_its_plan_on(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    scenario_ended_while_planned(monkeypatch, tmp_path)
    assert any("that episode had ended while it was planned" in r.getMessage() for r in caplog.records)


def test_411_a_stages_verdict_without_any_plan_object_is_not_reused(monkeypatch, tmp_path, caplog):
    """Never again a verdict without a plan: such an episode plans itself."""
    import time
    import types

    calls = _activate(G, monkeypatch, tmp_path)
    rest = 13440 * 5
    probe = G.episode_begin(rest, 0, sync=True)
    key = probe.plan_key
    prev = types.SimpleNamespace(plan_key=key, plan=None, plan_done=True, verdict="stages", plan_ms=526.0, degrades=0, forced=None, force_slot_taken=None)
    with G._LOCK:
        G._LAST_PLAN.update(key=key, t=time.monotonic(), ep=prev)
    n = len(calls)
    caplog.set_level(logging.INFO)
    ep = G.episode_begin(rest, 0, sync=True)
    assert len(calls) == n + 1 and ep.ready and not getattr(ep, "plan_reused", False), "planned again, ready by its own plan"
    assert any("NOT reused" in r.getMessage() for r in caplog.records) and G.PLAN_REUSE_STATS.get("no_plan", 0) >= 1


def test_mutant_411_the_plan_of_the_ended_episode_not_kept_is_caught(monkeypatch, tmp_path):
    mut = _mutant("        ep.plan_made = p\n", "        pass\n", "411a")
    with pytest.raises(CAUGHT):
        scenario_ended_while_planned(monkeypatch, tmp_path, mut)


def test_mutant_411_the_verdict_reused_without_a_plan_is_caught(monkeypatch, tmp_path):
    """The code of before: the verdict goes on, the plan only when the previous episode had published one."""
    mut = _mutant("            src, from_ended = getattr(prev, \"plan_made\", None), True\n        if prev.verdict == \"stages\" and src is None:",
                  "            from_ended = True\n        if False:", "411b")
    with pytest.raises(CAUGHT):
        scenario_ended_while_planned(monkeypatch, tmp_path, mut)


def test_mutant_r1_reuse_across_signatures_is_caught(monkeypatch, tmp_path):
    mut = _mutant("key != getattr(ep, \"plan_key\", None) or ", "", "r1a")
    with pytest.raises(CAUGHT):
        scenario_reuse(monkeypatch, tmp_path, mut)


def test_r2_an_expired_window_a_zero_switch_and_a_forced_plan_plan_again(monkeypatch, tmp_path):
    calls = _activate(G, monkeypatch, tmp_path)
    rest = 13440 * 5
    ep1 = G.episode_begin(rest, 0, sync=True)
    assert len(calls) == 1
    monkeypatch.setenv(G.PLAN_REUSE_S_ENV, "0")
    G.episode_begin(rest, 0, sync=True)
    assert len(calls) == 2, "FLLIPER_FORMHP_PF2B_PLAN_REUSE_S=0 must plan every episode (the old behaviour)"
    monkeypatch.delenv(G.PLAN_REUSE_S_ENV)
    G._LAST_PLAN["t"] -= 60.0                            # the finished plan is a minute old: expired
    G.episode_begin(rest, 0, sync=True)
    assert len(calls) == 3
    ep1.forced = {"n": 1}                                # a forced episode's plan is its own (slot accounting): never taken
    G._LAST_PLAN.update(ep=ep1, key=ep1.plan_key, t=__import__("time").monotonic())
    G.episode_begin(rest, 0, sync=True)
    assert len(calls) == 4


def test_mutant_r2_the_window_ignored_is_caught(monkeypatch, tmp_path):
    mut = _mutant("or (_t.monotonic() - t0) > win:", ":", "r2a")
    calls = _activate(mut, monkeypatch, tmp_path)
    rest = 13440 * 5
    mut.episode_begin(rest, 0, sync=True)
    mut._LAST_PLAN["t"] -= 60.0
    mut.episode_begin(rest, 0, sync=True)
    with pytest.raises(CAUGHT):
        assert len(calls) == 2


def test_mutant_r2_reusing_a_forced_plan_is_caught(monkeypatch, tmp_path):
    mut = _mutant('or getattr(prev, "forced", None) or getattr(prev, "force_slot_taken", None) is not None', "", "r2b")
    calls = _activate(mut, monkeypatch, tmp_path)
    rest = 13440 * 5
    ep1 = mut.episode_begin(rest, 0, sync=True)
    ep1.forced = {"n": 1}
    mut._LAST_PLAN.update(ep=ep1, key=ep1.plan_key, t=__import__("time").monotonic())
    mut.episode_begin(rest, 0, sync=True)
    with pytest.raises(CAUGHT):
        assert len(calls) == 2
