# SPDX-License-Identifier: Apache-2.0
"""(06.11.): two host ranks vanished with no log line --
230ef pid 917 (5 s after READY), 230eh pid 896 (107 s after
READY). Each left only a ``Timeout (0:00:03)!`` block; the peers reported
``FormhpPeerGone ... host pid ... is gone`` and the parent's sweep had no exit code,
because the child was still tearing down. Three log-only instruments close that gap:
EXIT-WITNESS-REAP (still reads the real exit code after the bounded sweep), the
spawning-thread witness for a PR_SET_PDEATHSIG death, and LOOP-ITER-NATIVE-DUMP (the
stack taken from outside, so it also works with the in-process faulthandler timer off --
FLLIPER_LOOP_ITER_FAULTHANDLER=0 on the shipping line).

CPU only, no GPU, no CUDA context.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import time

from flliper.srt.managers.scheduler_components import loop_iter_slow as lis
from flliper.srt.utils import cudacore_pyspy_dump_utils as cu
from flliper.srt.utils import watchdog as wd

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


class _Rec(logging.Handler):
    """Collect a module logger's rendered messages.

    Not via caplog: a module logger can inherit a WARNING threshold from the package
    logger while these instruments log at INFO, and that reads as "the feature printed
    nothing". Setting the level on this logger only, and restoring it, keeps the check
    honest and local.
    """

    def __init__(self, logger):
        super().__init__()
        self.logger = logger
        self.old_level = logger.level
        self.messages = []

    def __enter__(self):
        self.logger.setLevel(logging.DEBUG)
        self.logger.addHandler(self)
        return self

    def __exit__(self, *exc):
        self.logger.removeHandler(self)
        self.logger.setLevel(self.old_level)
        return False

    def emit(self, record):
        try:
            self.messages.append(record.getMessage())
        except Exception:  # noqa: BLE001
            pass


class _Coll:
    """A stand-in logger for the FIRED-line check: collects rendered messages."""

    def __init__(self):
        self.messages = []

    def info(self, msg, *args):
        self.messages.append(msg % args if args else msg)

    warning = info

    def error(self, msg, *args):
        self.messages.append(msg % args if args else msg)


def _child():
    """A real short-lived child, so /proc pairs it with a thread of this process."""
    ctx = mp.get_context("fork")
    p = ctx.Process(target=lambda: None)
    p.start()
    return p


def _until(cond, seconds=12.0):
    deadline = time.time() + seconds
    while time.time() < deadline and not cond():
        time.sleep(0.05)
    return bool(cond())


# ------------------------------------------------------ EXIT-WITNESS-REAP (watchdog.py)

def test_reap_wait_env_default_and_overrides():
    assert wd._reap_wait_s({}) == wd.REAP_WAIT_S
    assert wd._reap_wait_s({wd.REAP_WAIT_ENV: "30"}) == 30.0
    assert wd._reap_wait_s({wd.REAP_WAIT_ENV: "0"}) == 0.0          # 0 = reaper off
    assert wd._reap_wait_s({wd.REAP_WAIT_ENV: "nicht-zahl"}) == wd.REAP_WAIT_S
    assert wd._reap_wait_s({wd.REAP_WAIT_ENV: "-5"}) == wd.REAP_WAIT_S


def test_on_line_names_the_reaper_and_its_switch():
    p = _child()
    try:
        with _Rec(wd.logger) as h:
            wd.SubprocessWatchdog([p], ["scheduler_0"], interval=0.05)
        on = [m for m in h.messages if m.startswith(wd.REAP_MARK + " ON ")]
        assert len(on) == 1, h.messages
        assert "REAL exit code" in on[0] and wd.REAP_WAIT_ENV in on[0]
    finally:
        p.join(timeout=10)


def test_reaper_off_keeps_the_sweep_short_and_honest(monkeypatch):
    monkeypatch.setenv(wd.REAP_WAIT_ENV, "0")
    p = _child()
    try:
        with _Rec(wd.logger) as h:
            w = wd.SubprocessWatchdog([p], ["scheduler_0"], interval=0.05)
            assert w._reap_wait_s == 0.0
            assert any(m.startswith(wd.REAP_MARK + " OFF ") for m in h.messages), h.messages
            w._start_reaper(p, "scheduler_0")
        assert w._reaper_pids == set()                              # off means off
    finally:
        p.join(timeout=10)


def test_every_death_ends_with_one_line_that_carries_the_exit_code():
    """The gap this ticket was opened for: a death must not stay without a code."""
    p = _child()
    w = wd.SubprocessWatchdog([p], ["scheduler_0"], interval=0.05)
    try:
        assert _until(lambda: not p.is_alive(), 8.0)
        with _Rec(wd.logger) as h:
            assert w.report_dead_children("SIGQUIT") == 1
            assert _until(lambda: bool(_coded(h)) or bool(_gone(h)))
            text = "\n".join(h.messages)
            if "is DYING" in text:
                # honest form: pending plus a promise, not a claim about a signal
                assert "signal UNKNOWN" in text
                assert "will report it once the last thread is reaped" in text
                assert "came from outside the kernel's OOM killer" not in text
                assert _until(lambda: bool(_coded(h)), 10.0), h.messages
            assert _coded(h) or _gone(h), h.messages
            assert "PDEATHSIG" in text                              # the thread witness
    finally:
        p.join(timeout=10)


def _coded(h):
    return [m for m in h.messages if m.startswith(wd.REAP_MARK) and "exit_code=" in m]


def _gone(h):
    return [m for m in h.messages if "is gone: exit code" in m]


def test_a_live_child_is_not_reported_as_gone():
    p = _child()
    w = wd.SubprocessWatchdog([p], ["scheduler_0"], interval=0.05)
    try:
        with _Rec(wd.logger) as h:
            assert w.report_dead_children("poll") == 0
        assert not _coded(h)
        assert any("still alive" in m for m in h.messages), h.messages
    finally:
        p.join(timeout=10)


def test_spawning_tid_pairs_the_child_with_our_own_thread():
    p = _child()
    try:
        tid = wd.spawning_tid_of(p.pid)
        assert tid is not None, sorted(os.listdir("/proc/self/task"))
        assert str(tid) in os.listdir("/proc/self/task")
        assert wd.pdeathsig_note(tid).startswith("PDEATHSIG excluded")
    finally:
        p.join(timeout=10)
    assert wd.pdeathsig_note(999999901).startswith("PDEATHSIG IS THE MECHANISM")
    assert wd.pdeathsig_note(None).startswith("PDEATHSIG: spawning thread")


# ------------------------------------------- LOOP-ITER-NATIVE-DUMP (loop_iter_slow.py)

class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _fake_spy(tmp_path):
    spy = tmp_path / "py-spy"
    spy.write_text('#!/bin/sh\necho "fake native stack for $4"\n')
    spy.chmod(0o755)
    return str(spy)


def test_native_switch_off_leaves_the_faithful_fh_states_alone(monkeypatch, tmp_path):
    monkeypatch.setenv(lis.NATIVE_ENV, "0")
    monkeypatch.setattr(cu, "resolve_pyspy_binary", lambda: _fake_spy(tmp_path))
    w = lis.IterStallWatch(2.0, start_thread=False, clock=_Clock(), directory=str(tmp_path))
    w.arm()
    assert w.native_hb is None                        # no watch thread -> no child
    assert w.fh_tick(now=100.0) in ("armed", "off")   # unchanged returns either way
    w.disarm()


def test_native_dumper_writes_one_native_stack_when_the_watch_goes_quiet(tmp_path, monkeypatch):
    monkeypatch.setenv(lis.NATIVE_STALE_ENV, "0.5")
    monkeypatch.setattr(lis, "NATIVE_POLL_S", 0.05)
    monkeypatch.setattr(cu, "resolve_pyspy_binary", lambda: _fake_spy(tmp_path))
    w = lis.IterStallWatch(2.0, clock=_Clock(), directory=str(tmp_path))
    w.arm()
    hb, out, done = w.native_hb, w.native_out, w.native_done
    assert w.native_child_pid
    assert open(hb).read().startswith("open")
    # simulate the starved watch thread: from here nothing touches the heartbeat, and the
    # child has to produce the stack anyway -- that is the point of putting it outside
    w._hb_touch = lambda: None
    assert _until(lambda: os.path.exists(done)), "the external dumper never fired"
    body = open(out).read()
    assert "fake native stack" in body and "--native" in body

    rec = _Coll()
    w.logger = rec
    for _ in range(3):                                   # three later polls -> one line
        w._native_check_done()
    fired = [m for m in rec.messages if m.startswith(lis.NATIVE_MARK + " FIRED")]
    assert len(fired) == 1, rec.messages                 # once per boot, not once per poll
    assert str(w.native_child_pid) in fired[0]


def test_an_idle_loop_does_not_produce_a_dump(tmp_path, monkeypatch):
    monkeypatch.setenv(lis.NATIVE_STALE_ENV, "0.5")
    monkeypatch.setattr(lis, "NATIVE_POLL_S", 0.05)
    monkeypatch.setattr(cu, "resolve_pyspy_binary", lambda: _fake_spy(tmp_path))
    w = lis.IterStallWatch(2.0, clock=_Clock(), directory=str(tmp_path))
    w.arm()
    hb, out = w.native_hb, w.native_out
    w.disarm()
    assert w.fh_tick(now=100.0) in ("cancel(idle)", "off")
    assert open(hb).read().startswith("idle")            # disarm closes the iteration
    w._hb_touch = lambda: None
    time.sleep(1.2)
    assert not os.path.exists(out), "an idle loop must not dump"


def test_idle_then_a_stalled_iteration_still_gets_one_dump(tmp_path, monkeypatch):
    """Review B1 (07.11.): the armed loop's touch must rewrite the heartbeat's CONTENT,
    not only its mtime -- after the first idle poll a pure ``utime`` would leave the old
    ``idle`` body in the file and the child would never act again. Walk idle first, then
    a stall: the dump has to land."""
    monkeypatch.setenv(lis.NATIVE_STALE_ENV, "0.5")
    monkeypatch.setattr(lis, "NATIVE_POLL_S", 0.05)
    monkeypatch.setattr(cu, "resolve_pyspy_binary", lambda: _fake_spy(tmp_path))
    w = lis.IterStallWatch(2.0, clock=_Clock(), directory=str(tmp_path))
    w.arm()
    hb, out = w.native_hb, w.native_out
    w.disarm()
    assert w.fh_tick(now=100.0) in ("cancel(idle)", "off")
    assert open(hb).read().startswith("idle")            # the idle phase wrote its body
    w.arm()                                              # a new iteration opens
    assert w.fh_tick(now=100.0) in ("armed", "off")
    assert open(hb).read().startswith("open")            # B1: the touch carried the body again
    w._hb_touch = lambda: None                           # starve the watch from here on
    assert _until(lambda: os.path.exists(w.native_done)), "the child stayed silent after idle"
    assert "fake native stack" in open(out).read()
