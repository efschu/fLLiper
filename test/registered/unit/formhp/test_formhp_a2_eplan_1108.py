# SPDX-License-Identifier: Apache-2.0
"""formhp-a2-polls-1108 / eplan (CPU only): the eplan side job runs on EVENTS, never on a period.

Before: ``eplan`` was registered with period 0.002 s, floored by the worker to its 20 ms minimum -- ~2480 wakes/min although a new plan
arrives only when ``offer_plan`` puts a snapshot in the inbox. Pinned:
  (1) default on: the job registers event-only (no period); its tick count stays put while nothing is offered (no poll), ONE offer wakes it
      and the boundary installs the plans (mutant: kick removed in offer_plan -> the offer is never taken -> red);
  (2) switch FLLIPER_FORMHP_EPLAN_EVENTS=0 = the old period form (floored to the worker's minimum);
  (3) FEATURE-EFFECT side_elastic names eplan_wakes_per_min and the wake form.
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.srt import formhp_side_elastic as se  # noqa: E402
from flliper.srt import formhp_side_mem as sm  # noqa: E402
from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _until(cond, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.002)
    return False


class _Ex:
    """Minimal executor: snapshot on the boundary, install at the next one."""

    def __init__(self):
        self.installed = []

    def plan_snapshot(self, now=None):
        return {"snap_ms": 0.1, "k": 3}

    def plan_install(self, snap, cache, made, kept, ms):
        self.installed.append((snap, cache, made, kept, ms))


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in ("FLLIPER_FORMHP_EPLAN_EVENTS", "FLLIPER_FORMHP_SIDE_EPLAN", rs.ENV, rs.MIN_PERIOD_ENV):
        monkeypatch.delenv(e, raising=False)
    rs.reset_for_tests()
    sm._reset_for_tests()
    se._reset_for_tests()
    monkeypatch.setattr(ke, "plan_compute", lambda snap, cache: ({"layers": {}}, 1, 0, 0.2))
    yield
    sm._reset_for_tests()
    se._reset_for_tests()
    rs.reset_for_tests()


def _wire(ex):
    """Part A's real SideWorker as formhp_side_mem hands it out; install the elastic jobs on it."""
    w = rs.SideWorker("t-a2-eplan")
    sm._W.update({"w": w, "local": False})
    assert se.install(ex)
    return w


def test_a_events_default_registers_without_period():
    ex = _Ex()
    w = _wire(ex)
    try:
        assert w.jobs["eplan"].period_s is None          # event-only: no period at all
        assert _until(lambda: se.STATS["eplan_ticks"] >= 1)     # its first look runs once
        n = int(se.STATS["eplan_ticks"])
        time.sleep(0.25)                                  # >> the 20 ms floor the old form polled at
        assert int(se.STATS["eplan_ticks"]) == n          # nothing offered -> nobody wakes the job
    finally:
        w.stop()


def test_b_one_offer_wakes_the_job_and_the_boundary_installs():
    ex = _Ex()
    w = _wire(ex)
    try:
        assert _until(lambda: se.STATS["eplan_ticks"] >= 1)
        time.sleep(0.06)                                  # let the first look settle
        n = int(se.STATS["eplan_ticks"])
        said = se.offer_plan(ex)
        assert said and "offered" in said
        assert _until(lambda: len(w.jobs["eplan"].box) == 1)     # the offer's kick took it -- no period was needed
        assert int(se.STATS["eplan_ticks"]) >= n + 1
        assert w.apply_ready() >= 1
        assert len(ex.installed) == 1
        assert ex.installed[0][1] == {"layers": {}}       # the plans as the side thread computed them
    finally:
        w.stop()


def test_c_old_form_env_keeps_the_period():
    os.environ["FLLIPER_FORMHP_EPLAN_EVENTS"] = "0"
    try:
        ex = _Ex()
        w = _wire(ex)
        try:
            # the old form: asked 2 ms, floored to the worker's minimum (20 ms default)
            assert w.jobs["eplan"].period_s == pytest.approx(max(0.002, rs._min_period_s()))
        finally:
            w.stop()
    finally:
        del os.environ["FLLIPER_FORMHP_EPLAN_EVENTS"]


def test_d_effect_line_names_eplan_wakes_per_min():
    ex = _Ex()
    w = _wire(ex)
    try:
        assert _until(lambda: se.STATS["eplan_ticks"] >= 1)
        se.effect()                                        # registers FEATURE-EFFECT side_elastic, counts the window's deltas
        feat = fe._FEATURES["side_elastic"]
        assert feat.counters.get("eplan_ticks", 0) >= 1
        _verdict, _why, extra = feat.verdict_fn(feat, 60.0)
        assert "eplan_wakes_per_min=" in extra
        assert "eplan_events=on" in extra
    finally:
        w.stop()
