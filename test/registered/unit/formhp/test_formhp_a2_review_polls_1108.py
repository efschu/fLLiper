# SPDX-License-Identifier: Apache-2.0
"""formhp-a2-review-1108 (CPU only): review fixes on formhp-a2-polls-1108 (eplan / rpump / rscan on events).

  (1) old form exact: with FLLIPER_FORMHP_<MOD>_EVENTS=0 no kick fires at all (before: offer_plan / offer_scan / the lane / the
      hold kicked on top of the period -- the old path plus extra wakes);
  (2) rpump continues a backlog itself: a slice that ended with finished rows left takes them without a further row;
  (3) the lock's release point kicks: ``side_apply`` leaving unclaimed rows wakes the job (a side tick that met the lock had left);
  (4) no row kick while a budget hold is armed (the hold's one-shot takes the backlog -- no empty wake per row).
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
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ENVS = ("FLLIPER_FORMHP_EPLAN_EVENTS", "FLLIPER_FORMHP_RPUMP_EVENTS", "FLLIPER_FORMHP_RSCAN_EVENTS", "FLLIPER_FORMHP_SIDE_EPLAN",
        "FLLIPER_FORMHP_SIDE_RPUMP", "FLLIPER_FORMHP_SIDE_RSCAN", rs.ENV, rs.MIN_PERIOD_ENV)


def _until(cond, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.002)
    return False


class _RcOne:
    """RoomRamCopy stand-in whose side half adopts ONE finished row per call (a slice that ends with rows left)."""

    def __init__(self):
        self.job = {"adopted_i": 0, "side_claim": 0, "done": []}

    def side_adopt(self, max_ms):
        i = max(self.job["adopted_i"], self.job["side_claim"])
        if i >= len(self.job["done"]):
            return None
        self.job["side_claim"] = i + 1
        return {"n": 1}

    def side_apply(self, out):
        self.job["adopted_i"] = self.job["side_claim"]
        return 1

    def scan_compute(self, snap):
        return {}


class _Ex:
    def __init__(self, rc):
        self.room_copy = rc

    def plan_snapshot(self, now):
        return {"k": 1, "snap_ms": 0.0}


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in ENVS:
        monkeypatch.delenv(e, raising=False)
    from flliper.srt import formhp_kv_elastic as ke

    monkeypatch.setattr(ke, "plan_compute", lambda snap, cache: ({}, 0, 0, 0.0))
    rs.reset_for_tests()
    sm._reset_for_tests()
    se._reset_for_tests()
    yield
    sm._reset_for_tests()
    se._reset_for_tests()
    rs.reset_for_tests()


def _wire(rc, kicks=None):
    w = rs.SideWorker("t-a2-review")
    if kicks is not None:
        real = w.kick

        def rec(name=None, after_s=None):
            kicks.append((name, after_s))
            real(name, after_s=after_s)
        w.kick = rec
    sm._W.update({"w": w, "local": False})
    assert se.install(_Ex(rc))
    return w


def test_1_old_form_fires_no_kick(monkeypatch):
    for m in ("EPLAN", "RPUMP", "RSCAN"):
        monkeypatch.setenv(f"FLLIPER_FORMHP_{m}_EVENTS", "0")
    kicks = []
    rc = _RcOne()
    w = _wire(rc, kicks)
    try:
        assert se._STATE["ev"] == {"eplan": False, "rpump": False, "rscan": False}
        se.offer_plan(_Ex(rc))
        se.offer_scan(rc, {"snap_ms": 0.0})
        rc.job["done"].append((0, 1, 0))
        se.kick_rpump()
        rcm._kick_rpump_if_backlog(rc.job)
        assert kicks == [], f"the old period form must not be kicked on top of its period: {kicks}"
    finally:
        w.stop()


def test_1_event_form_kicks_each_offer():
    kicks = []
    rc = _RcOne()
    w = _wire(rc, kicks)
    try:
        se.offer_plan(_Ex(rc))
        se.offer_scan(rc, {"snap_ms": 0.0})
        assert ("eplan", None) in kicks and ("rscan", None) in kicks
    finally:
        w.stop()


def test_2_rpump_continues_a_backlog_without_a_further_row():
    rc = _RcOne()
    w = _wire(rc)
    try:
        assert _until(lambda: se.STATS["rpump_ticks"] >= 1)
        rc.job["done"].extend([(0, 1, 0), (0, 2, 0), (0, 3, 0)])   # three rows finished, ONE kick (e.g. the job's last row)
        se.kick_rpump()
        assert _until(lambda: rc.job["side_claim"] == 3, timeout=2.0), \
            f"the slice's leftover rows were not taken without a further row (side_claim={rc.job['side_claim']})"
    finally:
        w.stop()


def test_3_side_apply_release_kicks_for_unclaimed_rows(monkeypatch):
    calls = []
    monkeypatch.setattr(se, "kick_rpump", lambda: calls.append(1))
    rc = object.__new__(rcm.RoomRamCopy)
    job = {"adopted_i": 0, "side_claim": 0, "done": [(0, 1, 0, (1.0,))], "side_lock": threading.Lock(), "side_res": {}}
    rc.job = job
    assert rc.side_apply({"job": job, "n": 0}) == 0          # nothing claimed yet -- the finished row is still unclaimed
    assert calls == [1], "the lock's release point must wake the side job for the unclaimed row"
    job["side_claim"] = 1
    calls.clear()
    rcm._kick_rpump_if_backlog(job)
    assert calls == []                                        # claimed by the side: no backlog, no kick


def test_4_no_row_kick_while_a_hold_is_armed():
    kicks = []
    rc = _RcOne()
    w = _wire(rc, kicks)
    try:
        se._rpump_hold(time.monotonic())                      # a hold armed: one after_s kick
        n = len(kicks)
        assert kicks[-1][0] == "rpump" and kicks[-1][1] is not None
        for _ in range(50):                                   # 50 finished rows inside the hold
            se.kick_rpump()
        assert len(kicks) == n, "row kicks inside an armed hold are empty side wakes"
        se._RPUMP_WIN["hold_until"] = 0.0                     # the hold ended
        se.kick_rpump()
        assert len(kicks) == n + 1
    finally:
        w.stop()
