# SPDX-License-Identifier: Apache-2.0
"""formhp-gen-removed-1107: the placement GENERATION HOLD (formhp-determ-1101, FLLIPER_FORMHP_GEN / _HOLD_S / _IDLE_S, formhp_gen.py) is gone.

A flip and a ZC owner re-plan run as soon as they are due (nothing
waits for a clock). (FLLIPER_FORMHP_DETERMINISTIC was removed in a later commit, see test_formhp_determ_removed_1107). CPU only."""

from __future__ import annotations

import importlib
import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

D = SC.CascadeSwapDriver


def test_the_module_the_env_entries_and_the_hooks_are_gone():
    with pytest.raises(ImportError):
        importlib.import_module("flliper.srt.layers.moe.formhp_gen")
    from flliper.srt.environ import envs

    for name in ("FLLIPER_FORMHP_GEN", "FLLIPER_FORMHP_GEN_HOLD_S", "FLLIPER_FORMHP_GEN_IDLE_S"):
        assert not hasattr(envs, name), name
    assert not hasattr(D, "_gen_holds")
    from flliper.srt.layers.moe import formhp_zc as Z
    from flliper.srt import formhp_scheduler_hooks as H

    for mod in (SC, Z, H):
        src = inspect.getsource(mod)
        assert "formhp_gen" not in src and "_gen_holds" not in src and "gen_hold" not in src, mod.__name__


def _driver(state, pause_s):
    """A staged job's driver shell; ``pause_s`` = how long the server was idle before this round (it used to open a 12 s hold)."""
    d = object.__new__(D)
    d.state = state
    d.job = types.SimpleNamespace(id=1)
    d.skips = {}
    d._cancel, d._flush, d.hold = False, False, None
    d._everything = lambda job=None: False
    d.ticks = 500
    d._last_record_tick = 499
    d._replay_tick = True
    d._idle_pause_s = pause_s
    return d


@pytest.mark.parametrize("pause_s", [0.0, 0.4, 3.5, 3600.0])
def test_a_staged_job_flips_at_once_after_any_idle_pause(monkeypatch, pause_s):
    """Before: the first round after an idle gap >= 3 s opened an episode and held the FIRST commit part for 12 s (staging went on, the flip
    waited; `_commit_due` returned False with `gen_hold`). Now the staged job's first part is due at this very boundary, whatever the pause."""
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_COMMIT_EVERY", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_COMMIT_FIRST_NOW", raising=False)
    d = _driver(D.STAGING_UP, pause_s)
    assert D._commit_due(d) is True
    assert "gen_hold" not in d.skips


def test_a_tick_after_an_idle_pause_commits_the_staged_job_in_the_same_boundary(monkeypatch):
    """The tick path (overlap == 'on': both halves staged) goes straight to `_commit()`: no `_gen_holds` return in between."""
    src = inspect.getsource(SC)
    i = src.index('if job.path.get("overlap") == "on":  # both halves staged')
    body = src[i:i + 400]
    assert "self.state = self.STAGING_UP" in body and "self._commit()" in body and "hold" not in body.lower()


def test_idle_tick_is_busy_while_a_job_is_staged_no_blocked_state():
    src = inspect.getsource(D.idle_tick) if hasattr(D, "idle_tick") else inspect.getsource(SC)
    assert "_gen_blocked" not in src


def test_zc_replan_runs_on_its_period_with_no_hold(monkeypatch):
    from flliper.srt.layers.moe import formhp_zc as Z

    calls = []
    zc = types.SimpleNamespace(enabled=True, rounds=0, stage=False, replan_due=lambda: True, follow_switches=lambda: False, plan=lambda *a, **k: calls.append(1))
    monkeypatch.setattr(Z, "_INSTALLED", zc)
    drv = types.SimpleNamespace(executor=None)                         # no executor: the tick returns right after the (removed) gate
    monkeypatch.setattr(SC, "_INSTALLED", drv, raising=False)
    Z.scheduler_tick()                                                 # must not raise and must not look for a hold gate
    assert zc.rounds == 1
