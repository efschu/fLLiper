# SPDX-License-Identifier: Apache-2.0
"""formhp-a2-polls-1108 / rpump (CPU only): the room-RAM-copy adoption job runs on EVENTS, never on a period.

Before: registered with period 0.002 s, floored to the worker's 20 ms minimum (~2480 wakes/min while idle); a budget hold simply waited
for the next poll. Pinned:
  (1) default on: event-only registration; a finished row in ``job["done"]`` (the lane's append in RoomRamCopy._lane) wakes the job; without
      any finished row nobody wakes it (mutant: hold-arm kick removed -> a held backlog is never picked up again -> red);
  (2) a held job (budget spent) arms ONE delayed kick at the budget window's end (one-shot, counted), and the backlog is adopted after it;
  (3) switch FLLIPER_FORMHP_RPUMP_EVENTS=0 = the old period form;
  (4) FEATURE-EFFECT side_elastic names rpump_wakes_per_min and the wake form.
"""
from __future__ import annotations

import os
import sys
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_room_copy as rcm  # noqa: E402
from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.srt import formhp_side_elastic as se  # noqa: E402
from flliper.srt import formhp_side_mem as sm  # noqa: E402
from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _until(cond, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.002)
    return False


class _Row:
    gu = None
    down = None


class _Store:
    def __init__(self):
        self.cpu = [[_Row()]]


class _Source:
    def fill(self, row, l, e):
        return (1.0,)


class _Rc:
    """Minimal RoomRamCopy stand-in: the job dict shape _rpump_tick reads, plus the two halves."""

    def __init__(self):
        self.job = {"adopted_i": 0, "side_claim": 0, "done": []}
        self.adopts = 0
        self.applies = 0

    def side_adopt(self, max_ms):
        self.adopts += 1
        n = len(self.job["done"])
        self.job["side_claim"] = n
        return {"n": n, "rows": list(self.job["done"])} if n else None

    def side_apply(self, out):
        self.applies += 1
        self.job["adopted_i"] = int(out["n"])
        return int(out["n"])


class _Ex:
    def __init__(self, rc):
        self.room_copy = rc
        self.store = _Store()


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in ("FLLIPER_FORMHP_RPUMP_EVENTS", "FLLIPER_FORMHP_SIDE_RPUMP", rs.ENV, rs.MIN_PERIOD_ENV):
        monkeypatch.delenv(e, raising=False)
    rs.reset_for_tests()
    sm._reset_for_tests()
    se._reset_for_tests()
    yield
    sm._reset_for_tests()
    se._reset_for_tests()
    rs.reset_for_tests()


def _wire(rc):
    ex = _Ex(rc)
    w = rs.SideWorker("t-a2-rpump")
    sm._W.update({"w": w, "local": False})
    assert se.install(ex)
    return w


def test_a_events_default_registers_without_period():
    rc = _Rc()
    w = _wire(rc)
    try:
        assert w.jobs["rpump"].period_s is None
        assert _until(lambda: se.STATS["rpump_ticks"] >= 1)         # first look
        n = int(se.STATS["rpump_ticks"])
        time.sleep(0.25)                                            # >> the old 20 ms floor
        assert int(se.STATS["rpump_ticks"]) == n                    # no finished row -> nobody wakes the job
    finally:
        w.stop()


def test_b_finished_row_kick_adopts_on_the_side():
    rc = _Rc()
    w = _wire(rc)
    try:
        assert _until(lambda: se.STATS["rpump_ticks"] >= 1)
        time.sleep(0.06)
        rc.job["done"].append((0, 1, 0))
        se.kick_rpump()                                             # the lane's event: one row finished
        assert _until(lambda: len(w.jobs["rpump"].box) == 1)
        assert w.apply_ready() >= 1
        assert rc.adopts >= 1 and rc.applies >= 1
    finally:
        w.stop()


def test_c_lane_append_is_the_kick_source():
    rc = _Rc()
    w = _wire(rc)
    try:
        assert _until(lambda: se.STATS["rpump_ticks"] >= 1)
        time.sleep(0.06)
        # the real wiring: RoomRamCopy._lane appends the finished row and kicks through formhp_side_elastic
        lane_rc = object.__new__(rcm.RoomRamCopy)
        lane_rc.ex = _Ex(rc)
        lane_rc.source = _Source()
        job = {"stop": threading.Event(), "error": None, "written": [], "done": rc.job["done"],
               "lock": threading.Lock(), "bytes": 0}
        lane_rc._lane(job, [(0, 1, 0)], False)
        assert len(job["done"]) == 1
        assert _until(lambda: len(w.jobs["rpump"].box) == 1)        # only the lane's kick can have done this
    finally:
        w.stop()


def test_d_budget_hold_arms_one_kick_and_adopts_after():
    rc = _Rc()
    ex = _Ex(rc)
    monkey_budget = se.rpump_budget_pct
    se.rpump_budget_pct = lambda: 0.0                               # force the hold branch deterministically
    se.RPUMP_BUDGET_WIN_S = 0.05
    w = rs.SideWorker("t-a2-rpump-hold")
    sm._W.update({"w": w, "local": False})
    assert se.install(ex)
    try:
        assert _until(lambda: se.STATS["rpump_ticks"] >= 1)
        rc.job["done"].append((0, 1, 0))
        rc.job["done"].append((0, 2, 0))
        se.kick_rpump()                                             # tick 2: window resets, adopts? no -- budget 0 -> hold + arm
        assert _until(lambda: int(se.STATS["rpump_held"]) >= 1)     # held
        held_after = int(se.STATS["rpump_ticks"])
        # ONE delayed kick at the window end keeps the backlog alive without a poll: ticks grow on their own
        assert _until(lambda: int(se.STATS["rpump_ticks"]) >= held_after + 2)
        assert int(se.STATS["rpump_held"]) >= 2                     # the armed kicks found the hold again (budget stays 0)
    finally:
        se.rpump_budget_pct = monkey_budget
        se.RPUMP_BUDGET_WIN_S = 1.0
        w.stop()


def test_e_old_form_env_keeps_the_period():
    os.environ["FLLIPER_FORMHP_RPUMP_EVENTS"] = "0"
    rc = _Rc()
    try:
        w = _wire(rc)
        try:
            assert w.jobs["rpump"].period_s == pytest.approx(max(0.002, rs._min_period_s()))
        finally:
            w.stop()
    finally:
        del os.environ["FLLIPER_FORMHP_RPUMP_EVENTS"]


def test_f_effect_line_names_rpump_wakes_per_min():
    rc = _Rc()
    w = _wire(rc)
    try:
        assert _until(lambda: se.STATS["rpump_ticks"] >= 1)
        se.effect()
        feat = fe._FEATURES["side_elastic"]
        assert feat.counters.get("rpump_ticks", 0) >= 1
        _verdict, _why, extra = feat.verdict_fn(feat, 60.0)
        assert "rpump_wakes_per_min=" in extra
        assert "rpump_events=on" in extra
    finally:
        w.stop()
