# SPDX-License-Identifier: Apache-2.0
"""formhp-z4e-1114 (point 3): the barlink peer watchdog's DEVICE abort-word poll stands aside while the host loop is SETTLED idle.

METAL (Z4D boot perf, TP0, 8 s at idle, 5090 P1 ~80 W): ~94 cuMemcpyDtoHAsync / s -- this thread's 4-byte abort-word read every ~10 ms (barlink_liveness.py ``_run`` -> ``poll_abort_words`` -> barlink_bar1.py
``_abort_poll_dst.copy_(self._ctl_dev[0:1], non_blocking=True)``), the largest single source. The /proc peer probe is a HOST read and keeps its own cadence; the abort word reports a peer that decided to abort inside a
collective, and there is none while the host is idle. FAKE (CPU): the REAL ``_run`` of a real PeerWatchdog (``__new__``), its device call replaced by a counter. Each test names its MUTANT.
"""
from __future__ import annotations

import logging
import os
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.distributed.device_communicators import barlink_abort_gate  # noqa: E402
from flliper.srt.distributed.device_communicators import barlink_liveness as bl  # noqa: E402
from flliper.srt.managers.scheduler_components import idle_sleeper as isl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(bl.PeerWatchdog.ABORT_POLL_IDLE_PARK_ENV, raising=False)
    monkeypatch.setattr(barlink_abort_gate, "poll_interval_s", lambda: 0.01)
    isl._QUIET_NOW[0] = False
    yield
    isl._QUIET_NOW[0] = False


def _watchdog():
    wd = bl.PeerWatchdog.__new__(bl.PeerWatchdog)
    wd._stop = threading.Event()
    wd._interval = 0.05
    wd.polls, wd.probes = 0, 0
    wd.probe_once = lambda: setattr(wd, "probes", wd.probes + 1) or False
    wd.poll_abort_words = lambda: setattr(wd, "polls", wd.polls + 1) or 0
    wd._stop_on_poison = lambda what, exc: False
    return wd


def _until(pred, timeout=8.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return bool(pred())


def test_1_the_device_poll_stands_aside_while_settled_and_comes_back(caplog):
    """Settled idle: no device poll, the peer probe keeps running, ONE line at the first parked round and ONE at the resume; not settled: the poll runs. MUTANT: the poll ignores the settled state -> polls grow while
    parked -> red; MUTANT: the probe stops with the poll -> red; MUTANT: no resume -> the poll never returns -> red."""
    wd = _watchdog()
    with caplog.at_level(logging.INFO, logger=bl.logger.name):
        th = threading.Thread(target=wd._run, daemon=True)
        th.start()
        try:
            assert _until(lambda: wd.polls >= 5)                   # not settled: polled every ~10 ms
            isl._QUIET_NOW[0] = True
            assert _until(lambda: getattr(wd, "abort_poll_idle_skipped", 0) >= 2)
            time.sleep(0.08)
            n, pr = wd.polls, wd.probes
            time.sleep(0.4)
            assert wd.polls == n, "the device abort word was read while the host is settled idle"
            assert wd.probes > pr                                    # the /proc probe ran throughout
            isl._QUIET_NOW[0] = False
            assert _until(lambda: wd.polls >= n + 3)                 # back at the first round after work
        finally:
            wd._stop.set()
            th.join(3.0)
    msgs = [r.getMessage() for r in caplog.records if "FORMHP-Z4E abort-word poll" in r.getMessage()]
    assert len([m for m in msgs if "PARKED" in m]) == 1 and len([m for m in msgs if "RESUMED" in m]) == 1, msgs


def test_2_the_switch_zero_polls_as_before(monkeypatch):
    """FLLIPER_BARLINK_ABORT_POLL_IDLE_PARK=0: settled or not, the poll runs. MUTANT: the switch ignored -> red."""
    monkeypatch.setenv(bl.PeerWatchdog.ABORT_POLL_IDLE_PARK_ENV, "0")
    isl._QUIET_NOW[0] = True
    wd = _watchdog()
    th = threading.Thread(target=wd._run, daemon=True)
    th.start()
    try:
        assert _until(lambda: wd.polls >= 5)
    finally:
        wd._stop.set()
        th.join(3.0)
    assert getattr(wd, "abort_poll_idle_skipped", 0) == 0


def test_3_a_cold_build_window_still_suspends_as_before():
    """The #1073 suspension keeps its own counter and text; the idle park is a separate verdict. MUTANT: the idle park replaces the window logic -> the cold-build suspension no longer counts -> red."""
    from flliper.srt.utils import jit_cold_build

    wd = _watchdog()
    with jit_cold_build.cold_build_window("z4e test"):
        assert wd.abort_poll_suspended() is True


class _RecEvent:
    """a stop event that records the timeouts of ``wait`` and ends after ``rounds`` waits"""

    def __init__(self, rounds):
        self.waits, self.rounds = [], rounds

    def is_set(self):
        return len(self.waits) >= self.rounds

    def wait(self, timeout=None):
        self.waits.append(timeout)
        return self.is_set()

    def set(self):
        self.rounds = 0


def test_4_the_parked_wait_is_the_production_probe_interval_and_there_is_no_cap(monkeypatch):
    """review Z4E A3: while parked the loop waits ONE PROBE INTERVAL -- with the PRODUCTION value (``probe_interval_s()``, default 1.0 s), not the 50 ms floor and not a 60 s cap; not parked: the ~10 ms tick as before.
    MUTANT: the parked wait is the tick -> red; MUTANT: a hard-coded 50 ms -> red."""
    monkeypatch.delenv(bl.ENV_PROBE_S, raising=False)
    prod = bl.probe_interval_s()
    assert prod == 1.0
    wd = _watchdog()
    wd._interval = prod
    wd._stop = _RecEvent(3)
    isl._QUIET_NOW[0] = True
    wd._run()
    assert wd._stop.waits == [prod, prod, prod]
    wd2 = _watchdog()
    wd2._interval = prod
    wd2._stop = _RecEvent(3)
    isl._QUIET_NOW[0] = False
    wd2._run()
    assert wd2._stop.waits == [0.01, 0.01, 0.01]   # the (patched) abort-poll tick: ``poll_interval_s``


def test_5_the_suspension_verdict_is_asked_once_per_round():
    """review Z4E A6: ``abort_poll_suspended`` counts the suppressed rounds past the cap (#1159) -- asked ONCE per round (parked, polled or suspended). MUTANT: a second call in the same round -> the count is double -> red."""
    for settled in (False, True):
        isl._QUIET_NOW[0] = settled
        wd = _watchdog()
        wd._stop = _RecEvent(6)
        calls = []
        wd.abort_poll_suspended = lambda: calls.append(1) or False
        wd._run()
        assert len(calls) == 6, (settled, len(calls))
