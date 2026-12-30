# SPDX-License-Identifier: Apache-2.0
"""formhp-a2-polls-1108 / rscan (CPU only): the room-copy band/row-plan job runs on EVENTS, never on a period.

Before: registered with period 0.02 s (~2480 wakes/min although a new scan snapshot arrives only every SCAN_MIN_S from RoomRamCopy.pump).
Pinned:
  (1) default on: event-only registration; ONE offered snapshot (offer_scan) wakes the job and the boundary applies the plan; without an
      offer nobody wakes it (mutant: kick removed in offer_scan -> the offer is never taken -> red);
  (2) switch FLLIPER_FORMHP_RSCAN_EVENTS=0 = the old period form;
  (3) FEATURE-EFFECT side_elastic names rscan_wakes_per_min and the wake form.
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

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


class _RcScan:
    """Minimal RoomRamCopy stand-in for the scan halves."""

    def __init__(self):
        self.computed = []
        self.applied = []

    def scan_compute(self, snap):
        self.computed.append(snap)
        return {"todo": [(0, 1)], "snap": snap.get("sig")}

    def scan_apply(self, out):
        self.applied.append(out)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in ("FLLIPER_FORMHP_RSCAN_EVENTS", "FLLIPER_FORMHP_SIDE_RSCAN", rs.ENV, rs.MIN_PERIOD_ENV):
        monkeypatch.delenv(e, raising=False)
    rs.reset_for_tests()
    sm._reset_for_tests()
    se._reset_for_tests()
    yield
    sm._reset_for_tests()
    se._reset_for_tests()
    rs.reset_for_tests()


def _wire():
    ex = object()
    w = rs.SideWorker("t-a2-rscan")
    sm._W.update({"w": w, "local": False})
    assert se.install(ex)
    assert se._STATE["rscan"]
    return w


def test_a_events_default_registers_without_period():
    w = _wire()
    try:
        assert w.jobs["rscan"].period_s is None
        assert _until(lambda: se.STATS["rscan_ticks"] >= 1)         # first look
        n = int(se.STATS["rscan_ticks"])
        time.sleep(0.25)                                            # >> the old 20 ms period
        assert int(se.STATS["rscan_ticks"]) == n                    # nothing offered -> nobody wakes the job
    finally:
        w.stop()


def test_b_one_offer_wakes_the_job_and_the_boundary_applies():
    w = _wire()
    rc = _RcScan()
    try:
        assert _until(lambda: se.STATS["rscan_ticks"] >= 1)
        time.sleep(0.06)
        n = int(se.STATS["rscan_ticks"])
        se.offer_scan(rc, {"snap_ms": 0.2, "sig": "s1"})
        assert _until(lambda: len(w.jobs["rscan"].box) == 1)        # the offer's kick took it -- no period was needed
        assert int(se.STATS["rscan_ticks"]) >= n + 1
        assert len(rc.computed) == 1
        assert w.apply_ready() >= 1
        assert len(rc.applied) == 1 and rc.applied[0]["snap"] == "s1"
    finally:
        w.stop()


def test_c_old_form_env_keeps_the_period():
    os.environ["FLLIPER_FORMHP_RSCAN_EVENTS"] = "0"
    try:
        w = _wire()
        try:
            assert w.jobs["rscan"].period_s == pytest.approx(max(0.02, rs._min_period_s()))
        finally:
            w.stop()
    finally:
        del os.environ["FLLIPER_FORMHP_RSCAN_EVENTS"]


def test_d_effect_line_names_rscan_wakes_per_min():
    w = _wire()
    try:
        assert _until(lambda: se.STATS["rscan_ticks"] >= 1)
        se.effect()
        feat = fe._FEATURES["side_elastic"]
        assert feat.counters.get("rscan_ticks", 0) >= 1
        _verdict, _why, extra = feat.verdict_fn(feat, 60.0)
        assert "rscan_wakes_per_min=" in extra
        assert "rscan_events=on" in extra
    finally:
        w.stop()
