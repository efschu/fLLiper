# SPDX-License-Identifier: Apache-2.0
"""z1-basis17-1114: ``FLLIPER_FORMHP_PF2B_ROUNDPATH_NOOP`` (default ON) makes the PF2b calls that a61b77e161 (PF5L3e) put on the EVERY-ROUND paths plain no-ops while there is nothing for them to do.

Verwalter -357: ``round_tick -> handback_tick -> ChunkFit.room -> _pf2b_haus_episode -> rows_book_late`` (formhp_chunk_fit.py), the executor's per-forward ``rows_sweep`` (formhp_pf2b_exec.py ``_on_forward``) and the
late-booking wait check of ``advance``. 0 = exactly the a61b77e161 behaviour, so a boot can bisect that commit against the round times.
  R1  chunk_fit: an open episode without a published plan / armed late booking does not call ``rows_book_late``; an armed one does; the switch off calls it always
  R2  exec ``_on_forward``: ``rows_sweep`` only while a rows booking is live; the switch off calls it always
  R3  ``rows_late_pending`` truth table, the switch default is ON and is read once
MUTANTS: the chunk_fit guard removed, the exec guard removed, the default flipped."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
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
    name = f"_mutant_z1_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(G.ROUNDPATH_NOOP_ENV, raising=False)
    G.reset_for_tests()
    CF.PF2B_HAUS_EP["ep"] = None
    G._ROWS_LIVE.clear()
    yield
    CF.PF2B_HAUS_EP["ep"] = None
    G._ROWS_LIVE.clear()
    G.reset_for_tests()


def _ep(**kw):
    d = dict(ended=False, plan=None, rows_late_armed=False, rows_late_tried=False, rows_episode=None)
    d.update(kw)
    return types.SimpleNamespace(**d)


# ---------------------------------------------------------------------------------------------------------------------------------------------- R3
def test_r3_the_truth_table_and_the_default():
    assert G.roundpath_noop_on() is True, "default ON"
    plan = object()
    assert G.rows_late_pending(_ep(plan=plan, rows_late_armed=True)) is True
    assert G.rows_late_pending(None) is False
    assert G.rows_late_pending(_ep(plan=None, rows_late_armed=True)) is False
    assert G.rows_late_pending(_ep(plan=plan, rows_late_armed=False)) is False
    assert G.rows_late_pending(_ep(plan=plan, rows_late_armed=True, rows_late_tried=True)) is False
    assert G.rows_late_pending(_ep(plan=plan, rows_late_armed=True, rows_episode=3)) is False
    assert G.rows_late_pending(_ep(plan=plan, rows_late_armed=True, ended=True)) is False


def test_r3_the_switch_is_read_once_and_zero_turns_it_off(monkeypatch):
    monkeypatch.setenv(G.ROUNDPATH_NOOP_ENV, "0")
    G.reset_for_tests()
    assert G.roundpath_noop_on() is False
    monkeypatch.setenv(G.ROUNDPATH_NOOP_ENV, "1")
    assert G.roundpath_noop_on() is False, "read once: no env read per round"
    G.reset_for_tests()
    assert G.roundpath_noop_on() is True


def test_mutant_r3_the_default_flipped_is_caught():
    mut = _mutant("formhp_pf2b_gate.py", 'os.environ.get(ROUNDPATH_NOOP_ENV, "1")', 'os.environ.get(ROUNDPATH_NOOP_ENV, "0")', "r3")
    mut._RTP[0] = None
    with pytest.raises(CAUGHT):
        assert mut.roundpath_noop_on() is True


# ---------------------------------------------------------------------------------------------------------------------------------------------- R1
def scenario_chunk_fit(monkeypatch, mod=CF, gate=G):
    calls = []
    monkeypatch.setattr(gate, "rows_book_late", lambda ep: calls.append(ep) or False)
    idle = _ep()
    mod.PF2B_HAUS_EP["ep"] = idle
    mod._pf2b_haus_episode(100, False)
    assert calls == [], "an open episode with nothing to book: no call on the per-round path"
    armed = _ep(plan=object(), rows_late_armed=True)
    mod.PF2B_HAUS_EP["ep"] = armed
    mod._pf2b_haus_episode(100, False)
    assert calls == [armed], "an armed, untried late booking is still offered"
    mod.PF2B_HAUS_EP["ep"] = None


def test_r1_chunk_fit_calls_rows_book_late_only_when_there_is_something_to_book(monkeypatch):
    scenario_chunk_fit(monkeypatch)


def test_r1_the_switch_off_is_the_a61b77e161_behaviour(monkeypatch):
    monkeypatch.setenv(G.ROUNDPATH_NOOP_ENV, "0")
    G.reset_for_tests()
    calls = []
    monkeypatch.setattr(G, "rows_book_late", lambda ep: calls.append(ep) or False)
    CF.PF2B_HAUS_EP["ep"] = _ep()
    CF._pf2b_haus_episode(100, False)
    assert len(calls) == 1, "switch 0: every round's decision calls it, as before"


def test_mutant_r1_the_chunk_fit_guard_removed_is_caught(monkeypatch):
    mut = _mutant("formhp_chunk_fit.py", "            if (not _pf2bg.roundpath_noop_on()) or _pf2bg.rows_late_pending(PF2B_HAUS_EP[\"ep\"]):", "            if True:", "r1")
    with pytest.raises(CAUGHT):
        scenario_chunk_fit(monkeypatch, mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- R2
def _fwd(mod=X):
    me = types.SimpleNamespace(tick=lambda: None, ep_source=lambda: None, run=None, closing=[])
    return lambda: mod.HostPassExecutor._on_forward(me, None, types.SimpleNamespace(reqs=[]))


def scenario_sweep(monkeypatch, mod=X, gate=G):
    calls = []
    monkeypatch.setattr(gate, "rows_sweep", lambda ep=None: calls.append(ep) or 0)
    go = _fwd(mod)
    go()
    assert calls == [], "no live rows booking: the per-forward sweep is not called"
    gate._ROWS_LIVE[1] = object()
    go()
    assert len(calls) == 1, "a live booking is swept"
    gate._ROWS_LIVE.clear()


def test_r2_the_per_forward_sweep_only_while_a_booking_is_live(monkeypatch):
    scenario_sweep(monkeypatch)


def test_r2_the_switch_off_sweeps_every_forward(monkeypatch):
    monkeypatch.setenv(G.ROUNDPATH_NOOP_ENV, "0")
    G.reset_for_tests()
    calls = []
    monkeypatch.setattr(G, "rows_sweep", lambda ep=None: calls.append(ep) or 0)
    _fwd()()
    assert len(calls) == 1


def test_mutant_r2_the_exec_guard_removed_is_caught(monkeypatch):
    mut = _mutant("formhp_pf2b_exec.py", "            if (not _gt2.roundpath_noop_on()) or _gt2._ROWS_LIVE:", "            if True:", "r2")
    with pytest.raises(CAUGHT):
        scenario_sweep(monkeypatch, mut)
