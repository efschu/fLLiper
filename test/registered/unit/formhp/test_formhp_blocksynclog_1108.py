# SPDX-License-Identifier: Apache-2.0
"""formhp-blocksynclog-1108: the FORMHP-PEER-BLOCKSYNC arm lines survive the logger setup.

arm_peer_blocking_sync is the FIRST statement of run_scheduler_process -- before configure_logger /
configure_scheduler_process set the logger up, so its INFO/WARNING lines go nowhere there: the boot log shows only
the later "verified" line of report_peer_blocking_sync. Same loss as FORMHP-TRITON-CACHE (fixed there in
d564f1fa1): the arm keeps its lines on the module (_ARMED_LINES via _note) and report_armed_blocking_sync()
re-emits them once the logger stands -- without changing the arm itself: it stays the first statement of
run_scheduler_process and still logs immediately for every caller. Warning lines (CONTEXT-ALREADY-ACTIVE, FAILED)
count exactly like the info lines. CPU only: the driver is a fake, the logger is a collector.
"""

from __future__ import annotations

import inspect
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_blocking_sync as bs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class LogCap:
    """Minimal logger stand-in: collects (level, rendered) lines."""

    def __init__(self):
        self.lines = []

    def info(self, msg, *args):
        self.lines.append(("info", msg % args if args else msg))

    def warning(self, msg, *args):
        self.lines.append(("warning", msg % args if args else msg))


class FakeDriver:
    def __init__(self, flags=0, active=0, rc=None):
        self.flags, self.active = flags, active
        self.rc = rc or {}

    def init(self):
        return self.rc.get("init", 0)

    def device_get(self, ordinal):
        return self.rc.get("device_get", 0), 100 + int(ordinal)

    def primary_state(self, dev):
        return self.rc.get("primary_state", 0), self.flags, self.active

    def primary_set_flags(self, dev, flags):
        self.flags = flags
        return self.rc.get("set", 0)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    bs._reset_for_tests()  # clears _STATE and _ARMED_LINES
    for k in ("FLLIPER_FORMHP", "FLLIPER_FORMHP_PEER_DETACH", bs.PEER_ENV, bs.BG_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")  # the peers are Form B ranks; tp_rank != 0 makes one
    yield
    bs._reset_for_tests()


def test_set_line_is_kept_and_reemitted():
    """The early "set" line is stored by the arm and re-emitted, identical, by the late report."""
    log = LogCap()
    assert bs.arm_peer_blocking_sync(1, 2, driver=FakeDriver(), log=log) == "set"
    late = LogCap()
    assert bs.report_armed_blocking_sync(late) == 1
    assert late.lines == log.lines
    assert late.lines[0][0] == "info"
    assert late.lines[0][1].startswith("FORMHP-PEER-BLOCKSYNC set TP1 cuda:2")


def test_off_line_is_kept_and_reemitted(monkeypatch):
    monkeypatch.setenv(bs.PEER_ENV, "0")
    log = LogCap()
    assert bs.arm_peer_blocking_sync(2, 1, driver=FakeDriver(), log=log) == "off"
    late = LogCap()
    assert bs.report_armed_blocking_sync(late) == 1
    assert late.lines[0][0] == "info"
    assert late.lines[0][1].startswith("FORMHP-PEER-BLOCKSYNC off")


def test_active_context_warning_counts_the_same():
    """CONTEXT-ALREADY-ACTIVE is a WARNING and is kept/re-emitted as one, next to the verdict line."""
    log = LogCap()
    assert bs.arm_peer_blocking_sync(1, 0, driver=FakeDriver(active=1), log=log) == "set_active"
    assert [lvl for lvl, _ in log.lines] == ["warning", "info"]
    late = LogCap()
    assert bs.report_armed_blocking_sync(late) == 2
    assert late.lines == log.lines
    assert late.lines[0][1].startswith("FORMHP-PEER-BLOCKSYNC CONTEXT-ALREADY-ACTIVE")


def test_failed_warning_counts_the_same():
    """A driver failure logs its warning early and re-emits it late -- the boot sees it although the arm ran early."""
    log = LogCap()
    assert bs.arm_peer_blocking_sync(1, 1, driver=FakeDriver(rc={"init": 7}), log=log) == "failed"
    assert log.lines[0][0] == "warning"
    assert log.lines[0][1].startswith("FORMHP-PEER-BLOCKSYNC FAILED")
    late = LogCap()
    assert bs.report_armed_blocking_sync(late) == 1
    assert late.lines == log.lines


def test_not_peer_stays_silent():
    """The host's TP0 never logged at the arm and logs nothing at the report either: no invented line."""
    log = LogCap()
    assert bs.arm_peer_blocking_sync(0, 0, driver=FakeDriver(), log=log) == "not_peer"
    late = LogCap()
    assert bs.report_armed_blocking_sync(late) == 0
    assert late.lines == []


def test_report_never_raises():
    """A logger that cannot take the lines must not stop the rank either."""
    bs.arm_peer_blocking_sync(1, 1, driver=FakeDriver(), log=LogCap())
    assert bs.report_armed_blocking_sync(object()) == 0  # object() has no info/warning


# formhp-blocksynclog-1108: the arm must STAY the first thing of run_scheduler_process (the context is created later in
# the function), and the report must sit AFTER configure_scheduler_process -- that is where the logger actually writes.

def test_wired_into_run_scheduler_process_after_configure():
    from flliper.srt.managers import scheduler as sched

    src = inspect.getsource(sched.run_scheduler_process)
    i_arm = src.index("arm_peer_blocking_sync(tp_rank, gpu_id")
    i_cfg = src.index("configure_scheduler_process(")
    i_rep = src.index("report_armed_blocking_sync(logger)")
    assert i_arm < i_cfg < i_rep, "arm first, report after configure_logger/configure_scheduler_process"
