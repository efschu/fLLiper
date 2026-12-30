# SPDX-License-Identifier: Apache-2.0
"""pf5l3m5-1114: no forced slot, no rows booking and no plan for a boot WARM-UP episode; a forced slot whose early plan could not be published (the episode had ended) goes back.

PF5L3m4 boot 90f15d48f2 (D log boot_weg2_dkrnfnvfp4bbar1sw311141542_90f15d48f2_1114_154254.D.log, READY): 0 PF2b passes, 4 ROWS-BOOK wants queued and dropped at the gate episode end (Z.10115/10163, 10294/10746,
19884/19902, 20055/20074). The episodes: forced #1 / #2 (Z.10168 / 10307) ran on the boot WARM-UP requests (rid ``formhp-cxxwarm-rec-*`` from Z.8992; ``WARM-UP forward ... no PF2b attempt starts`` Z.10309; the warm phases
were over, Z.19614); forced #3 (Z.19920, the first real episode, 66027 tokens, +25.5 %) ``published=no (the episode had ended)`` -- the slot was gone; #4-#6 were five-card plans (the three-card slots were used up) priced pf2a.
  F1  a pass with a warm-up request: ``episode_begin`` gives NO episode -- no forced slot is taken, ``pf2b_rows_book`` is not asked, no plan task runs; a real pass begins as before
  F2  an early forced plan that could not be published (the episode ended) is REFUNDED (left + 1, number - 1; the episode keeps ``force_slot_taken``); a published one keeps its slot
MUTANTS: the warm check removed, the refund removed."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from test_formhp_pf2b_planreuse_pf5l3e_1113 import _activate, _clean  # noqa: E402,F401

from flliper.srt import formhp_pf2b_gate as G  # noqa: E402
from flliper.srt import formhp_pf2b_qsa as Q  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SRT = pathlib.Path(G.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


def _mutant(old, new, tag):
    path = SRT / "formhp_pf2b_gate.py"
    src = path.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_pf5l3m5_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _reset_facts():
    Q.reset_for_tests()
    yield
    Q.reset_for_tests()      # a red scenario (a mutant run) must not leave warm facts for the next test file


def _facts(warm):
    Q._STATE["facts"] = Q.Facts(True, "", 0, 1, "scheduler", time.monotonic(), warm)


# ---------------------------------------------------------------------------------------------------------------------------------------------- F1
def scenario_warm(monkeypatch, tmp_path, mod=G):
    _activate(mod, monkeypatch, tmp_path)
    from flliper.srt import formhp_vram_haus as VH

    asked = []
    monkeypatch.setattr(VH.BOSS, "pf2b_rows_book", lambda *a, **k: asked.append(a) or (False, "x"), raising=False)
    monkeypatch.setattr(mod, "force_left", lambda: 3)
    monkeypatch.setattr(mod, "rows_book_mib", lambda rest: 4096.0)
    planned = []
    monkeypatch.setattr(mod, "_plan_into_done", lambda ep, rows: planned.append(sum(rows)))
    Q.reset_for_tests()
    _facts(True)
    ep = mod.episode_begin(66027, 0, sync=True)
    assert ep is None and asked == [] and planned == [], (ep, asked, planned)
    _facts(False)
    ep = mod.episode_begin(66027, 0, sync=True)
    assert ep is not None and len(asked) == 1 and planned == [66027], (ep, asked, planned)
    Q.reset_for_tests()


def test_f1_a_warm_up_pass_begins_no_pf2b_episode(monkeypatch, tmp_path):
    scenario_warm(monkeypatch, tmp_path)


def test_mutant_f1_the_warm_check_removed_is_caught(monkeypatch, tmp_path):
    mut = _mutant('    if getattr(f, "warm", False):\n', '    if False:\n', "f1")
    with pytest.raises(CAUGHT):
        scenario_warm(monkeypatch, tmp_path, mut)


def test_f1_the_scheduler_hook_marks_warm_up_requests():
    reqs = [types.SimpleNamespace(rid="a1b2", multimodal_inputs=None), types.SimpleNamespace(rid="formhp-cxxwarm-rec-grow-0-2", multimodal_inputs=None)]
    assert Q._any_warm(reqs) is True and Q._any_warm(reqs[:1]) is False and Q._any_warm([]) is False


# ---------------------------------------------------------------------------------------------------------------------------------------------- F2
def scenario_refund(monkeypatch, mod=G):
    mod.reset_for_tests()
    monkeypatch.setattr(mod, "force_early_on", lambda: True)
    monkeypatch.setattr(mod, "_force_cards", lambda S, v100, n=None: (("5090", "3080a", "3080b"), ""))
    stage = types.SimpleNamespace(card="3080a", l0=0, l1=10, layers=10)
    plan = types.SimpleNamespace(verdict="stages", tok_s=6711.0, pf2a_tok_s=5346.0, gain=0.255, stages=[stage], reason="")
    S = types.SimpleNamespace(V100_CARDS=("v100a", "v100b"), plan=lambda *a, **k: plan, rates=lambda **k: None)
    left0 = mod.force_left()
    # an episode that had ended before its plan was published: the slot goes back
    ep = types.SimpleNamespace(ended=True, plan=None, forced=None, force_slot_taken=None, plan_ms=0.0, verdict="", prefix0=0, v100_qsa=True, requests=5, plan_no_v100=None)
    assert mod._early_force(ep, [14336], S, v100={}, caps=None, offers=None, t0=time.perf_counter()) is True
    assert mod.force_left() == left0 and mod._FORCE["n"] == 0 and ep.plan is None and ep.force_slot_taken == 1, (mod.force_left(), mod._FORCE)
    # a live episode: the plan is published, the slot is taken
    ep2 = types.SimpleNamespace(ended=False, plan=None, forced=None, force_slot_taken=None, plan_ms=0.0, verdict="", prefix0=0, v100_qsa=True, requests=5, plan_no_v100=None)
    assert mod._early_force(ep2, [14336], S, v100={}, caps=None, offers=None, t0=time.perf_counter()) is True
    assert mod.force_left() == left0 - 1 and mod._FORCE["n"] == 1 and ep2.plan is plan, (mod.force_left(), mod._FORCE)
    mod.reset_for_tests()


def test_f2_a_forced_slot_whose_plan_could_not_be_published_goes_back(monkeypatch):
    scenario_refund(monkeypatch)


def test_mutant_f2_no_refund_is_caught(monkeypatch):
    mut = _mutant("            if int(_FORCE[\"n\"]) == n:\n                _FORCE[\"n\"] = n - 1\n                _FORCE[\"left\"] = int(_FORCE[\"left\"]) + 1\n",
                  "            if False:\n                _FORCE[\"n\"] = n - 1\n                _FORCE[\"left\"] = int(_FORCE[\"left\"]) + 1\n", "f2")
    with pytest.raises(CAUGHT):
        scenario_refund(monkeypatch, mut)
