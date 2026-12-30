# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5l3e-1113 (A): the boot's state capacity is no limit of a PER-EPISODE stage episode.

Boot 6db857a49d (PF5L3d) episode 10: the 95k-token probe, stages plan 3080a[0,10)3080b[10,19)5090[19,48) +29.8 %, died at the booking: "refused: episode requests > state capacity (3 > 2,
FLLIPER_FORMHP_PF2B_STATE_REQS)" (D log Z.55898). ``state_reqs`` sizes the regions the BOOT opens (formhp_pf2b_boot.py:145 / 190); in the per-episode mode (default since 09.11.) the regions are laid out
per episode for ``n_req`` requests and booked in the episode's own ask (``_region_need``). The pass covers the scheduler's whole batch, so the request set cannot be cut; the refusal is kept only for the
emergency switch's boot windows (test_formhp_pf2b_exec_1109::test_requests_beyond_state_capacity_refuse_before_arm).

MUTANT: the refusal unconditional again."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_pf2b_end2_1109 as E2T  # noqa: E402
from test_formhp_pf2b_end2_1109 import _end2_reset, _ready  # noqa: E402,F401

from flliper.srt import formhp_pf2b_exec as X  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

XT = E2T.XT
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)


def scenario_episodic_three_requests(monkeypatch, mod=X):
    XT.X = mod
    try:
        ex, ep, ctl, holder, haus, pg, cfgs = _ready(monkeypatch)
        assert cfgs[0].capacity.state_reqs == 2 and getattr(cfgs[0], "per_episode", False), "the harness must be the per-episode one with the default capacity 2"
        for _ in range(3):
            ex.on_forward(XT.MR, XT.batch([8, 8, 8]))
        run = ex.run if ex.run is not None else ex.closing[0]
        assert "state capacity" not in (run.reason or ""), f"refused for the boot default: {run.reason}"
        assert getattr(run, "n_req", None) == 3, getattr(run, "n_req", None)
    finally:
        XT.X = X


def test_a_a_per_episode_stage_episode_with_three_requests_is_not_refused_for_the_boot_default(monkeypatch):
    scenario_episodic_three_requests(monkeypatch)


def test_mutant_a_the_unconditional_refusal_is_caught(monkeypatch):
    path = pathlib.Path(X.__file__)
    src = path.read_text()
    old = "        if cap is not None and n_batch > int(cap) and not (self.episodic() and _pf5l3e_on()):"   # z1-basis17-1114: the guard reads the PF5L3E switch
    assert src.count(old) == 1
    name = "_mutant_pf5l3e_a"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, "        if cap is not None and n_batch > int(cap):"), str(path), "exec"), m.__dict__)
    with pytest.raises(CAUGHT):
        scenario_episodic_three_requests(monkeypatch, m)
