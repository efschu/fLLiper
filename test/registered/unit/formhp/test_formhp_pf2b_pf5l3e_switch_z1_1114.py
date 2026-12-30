# SPDX-License-Identifier: Apache-2.0
"""z1-basis17-1114: a61b77e161 (PF5L3e: A state capacity per episode, B late rows booking, D plan reuse) is ONE step behind ``FLLIPER_FORMHP_PF2B_PF5L3E`` (default ON).

  P1  default ON, 0 = off, read once
  P2  B: ``rows_decision_open`` / ``rows_book_late`` do nothing with the switch off (an armed stages plan that needs the place swap is open with it on)
  P3  D: ``_reuse_plan`` takes no plan with the switch off (it does with it on)
  P4  A: the executor's state-capacity guard reads the switch (``_pf5l3e_on``)
MUTANTS: the default flipped, the B guard removed, the D guard removed."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_exec as X  # noqa: E402
from flliper.srt import formhp_pf2b_gate as G  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SRT = pathlib.Path(G.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


def _mutant(fname, old, new, tag):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, (fname, old)
    _N[0] += 1
    name = f"_mutant_z1p3e_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(G.PF5L3E_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_ROWS_BOOK", raising=False)
    G.reset_for_tests()
    yield
    G.reset_for_tests()


def _stages_ep():
    plan = types.SimpleNamespace(stages=[types.SimpleNamespace(card="3080a", layers=10)])
    return types.SimpleNamespace(ended=False, plan=plan, rows_late_armed=True, rows_late_tried=False, rows_episode=None, exec_decided=False, booking=None, rest_rows=100)


def test_p1_default_on_zero_off_read_once(monkeypatch):
    assert G.pf5l3e_on() is True and X._pf5l3e_on() is True
    monkeypatch.setenv(G.PF5L3E_ENV, "0")
    assert G.pf5l3e_on() is True, "read once"
    G.reset_for_tests()
    assert G.pf5l3e_on() is False and X._pf5l3e_on() is False


def scenario_b(monkeypatch, mod=G):
    mod.reset_for_tests()
    assert mod.rows_decision_open(_stages_ep()) is True, "on: an armed stages plan with a 3080 stage waits for its late booking"
    monkeypatch.setenv(mod.PF5L3E_ENV, "0")
    mod.reset_for_tests()
    ep = _stages_ep()
    assert mod.rows_decision_open(ep) is False and mod.rows_book_late(ep) is False and ep.rows_late_tried is False, "off: no late booking, nothing marked tried"


def test_p2_the_late_rows_booking_is_behind_the_switch(monkeypatch):
    scenario_b(monkeypatch)


def test_mutant_p2_the_b_guard_removed_is_caught(monkeypatch):
    mut = _mutant("formhp_pf2b_gate.py", "        if not pf5l3e_on():\n            return False\n        if ep is None or getattr(ep, \"ended\", False)", "        if False:\n            return False\n        if ep is None or getattr(ep, \"ended\", False)", "p2")
    with pytest.raises(CAUGHT):
        scenario_b(monkeypatch, mut)


def scenario_d(monkeypatch, mod=G):
    key = (1000, 0, 1, True)
    prev = types.SimpleNamespace(degrades=0, plan_done=True, forced=None, force_slot_taken=None, verdict="pf2a", plan_no_v100=None, v100_free={}, plan_ms=1.0, gate_cpu_ms=1.0)
    mod.reset_for_tests()
    mod._LAST_PLAN.update(key=key, t=time.monotonic(), ep=prev)
    ep = types.SimpleNamespace(plan_key=key)
    assert mod._reuse_plan(ep) is True, "on: the plan of the same signature is taken"
    monkeypatch.setenv(mod.PF5L3E_ENV, "0")
    mod.reset_for_tests()
    mod._LAST_PLAN.update(key=key, t=time.monotonic(), ep=prev)
    assert mod._reuse_plan(types.SimpleNamespace(plan_key=key)) is False, "off: planned again"
    mod.reset_for_tests()


def test_p3_the_plan_reuse_is_behind_the_switch(monkeypatch):
    scenario_d(monkeypatch)


def test_mutant_p3_the_d_guard_removed_is_caught(monkeypatch):
    mut = _mutant("formhp_pf2b_gate.py", "        if not pf5l3e_on():\n            return False\n        win = plan_reuse_s()", "        if False:\n            return False\n        win = plan_reuse_s()", "p3")
    with pytest.raises(CAUGHT):
        scenario_d(monkeypatch, mut)


def test_p4_the_state_capacity_guard_reads_the_switch():
    src = (SRT / "formhp_pf2b_exec.py").read_text()
    assert "n_batch > int(cap) and not (self.episodic() and _pf5l3e_on())" in src


def test_mutant_p1_the_default_flipped_is_caught():
    mut = _mutant("formhp_pf2b_gate.py", 'os.environ.get(PF5L3E_ENV, "1")', 'os.environ.get(PF5L3E_ENV, "0")', "p1")
    mut._P3E[0] = None
    with pytest.raises(CAUGHT):
        assert mut.pf5l3e_on() is True
