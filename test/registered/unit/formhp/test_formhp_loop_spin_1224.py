# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224 (FORMHP-LOOP-SPIN): one line names every loop that turns without a batch and without anything that holds it back, and the two lines of the quiet state have a limit.

The 95B, state 39eccbfdaf, 24.12.2026: at rest the idle poll came back at once in every iteration -- about 200 full iterations a second, 240 557 lines and 148.6 MiB of log in five minutes. The buffer
swap's own timer ended the poll every 2 ms and its boundary did nothing (formhp_bufswap_exec._wake_soon, fixed). Only the quiet state's own lines showed it; a server whose loop is not in that state (the Qwen) showed nothing.

Pinned: the spin is named once a minute with what ended the poll and whose events they were; the normal rest (20 iterations a second), the ladder after work and a cascade that gets one step further in every iteration are
none, one that is woken all the time and gets nowhere is; queued work without a batch is named too; the enter / leave lines: 20 at once, then one in three seconds, and the next one says how many were left out. The clock and the poll are the test's own, the eventfd and the poller of the first test are real."""
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import zmq  # noqa: E402

from flliper.srt.layers.moe import formhp_cascade_wake as cw  # noqa: E402
from flliper.srt.managers.scheduler_components import idle_sleeper as I  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

LOG = I.__name__


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture()
def world(monkeypatch, caplog):
    """A sleeper whose poll is the test's: ``found`` = what it returns at once, else it waits its whole timeout; ``cost`` = what an iteration takes besides."""
    clock = Clock()
    monkeypatch.setattr(I, "real_time", clock)
    monkeypatch.setattr(I._peerwake, "ring_idle", lambda *a, **k: None)
    monkeypatch.setattr(I._peerwake, "ring_busy", lambda *a, **k: None)
    monkeypatch.setattr(I._peerwake, "quiet_edge", lambda *a, **k: None)
    cw.reset_for_tests()
    sl = I.IdleSleeper([])
    sl.empty_cache_interval = 0
    w = types.SimpleNamespace(sl=sl, clock=clock, found=[], cost=0.0, woken=None, further=False)

    def poll(timeout_ms):
        if not w.found:
            clock.t += timeout_ms / 1e3
        return list(w.found)

    sl.poller = types.SimpleNamespace(poll=poll)

    def idle(n):
        for _ in range(n):
            clock.t += w.cost
            if w.woken:                                         # the round tick took an event of the cascade in this iteration ...
                cw._S["wakes"] = int(cw._S["wakes"]) + 1
                cw._S["kinds"][w.woken] = cw._S["kinds"].get(w.woken, 0) + 1
                cw._S["progress"] = int(cw._S["progress"]) + int(w.further)        # ... and got one step further with it, or nowhere
            sl.maybe_sleep()

    w.idle = idle
    caplog.set_level(logging.INFO, logger=LOG)
    yield w
    cw.reset_for_tests()


def lines(caplog, mark="FORMHP-LOOP-SPIN"):
    return [r for r in caplog.records if mark in r.getMessage()]


def test_a_readable_fd_that_nobody_takes_is_named_with_a_real_poller(monkeypatch, caplog):
    """The fault of 24.12. itself: a real eventfd in the sleeper's real poller, written and never read."""
    monkeypatch.setattr(I._peerwake, "ring_idle", lambda *a, **k: None)
    caplog.set_level(logging.INFO, logger=LOG)
    cw.reset_for_tests()                                     # (another file's events must not stand in the line)
    sl = I.IdleSleeper([])
    sl.empty_cache_interval = 0
    fd = os.eventfd(0, os.EFD_NONBLOCK)
    try:
        sl.poller.register(fd, zmq.POLLIN)
        os.eventfd_write(fd, 1)
        for _ in range(I.SPIN_ITERS):
            sl.maybe_sleep()
        got = lines(caplog)
        assert len(got) == 1 and got[0].levelno == logging.WARNING
        m = got[0].getMessage()
        assert "where=idle" in m and f"poll_found=fd{fd}:" in m and "cascade_steps=0" in m and "waiting=0" in m
    finally:
        os.close(fd)


def test_it_is_said_once_a_minute_with_the_windows_since(world, caplog):
    """200 iterations a second, five minutes: at most one line a minute. MUTANT: the minute's limit taken out."""
    world.found, world.cost = [(57, zmq.POLLIN)], 0.005
    world.idle(200 * 300)
    got = [r.getMessage() for r in lines(caplog)]
    assert 4 <= len(got) <= 6
    assert "windows=1 since" in got[0] and "poll_found=fd57:" in got[0] and "since_s=" in got[0]
    assert all(int(m.split("windows=")[1].split()[0]) >= 20 for m in got[1:])


def test_the_normal_rest_and_the_ladder_after_work_are_none(world, caplog):
    """MUTANT: the ladder's own cadence counted as a spin (the limit under 20 a second)."""
    world.cost = 0.0003
    for _ in range(20):          # work, a short idle phase, work: the first rungs turn fast and are over before a window is
        world.idle(300)
        world.sl.reset()
    world.idle(5 * I.SPIN_ITERS)  # and two minutes of rest
    assert lines(caplog) == []


def test_a_cascade_that_gets_further_works_and_one_that_is_only_woken_turns_in_a_circle(world, caplog):
    """The circle of 24.12. took an event in every iteration (the buffer swap's own timer) and got nowhere: the first form of this line counted the events taken as work and would not have said a word.
    MUTANTS: the steps not subtracted; the wakes subtracted instead of them."""
    world.found, world.cost, world.woken, world.further = [(57, zmq.POLLIN)], 0.002, "ack", True
    world.idle(4 * I.SPIN_ITERS)
    assert lines(caplog) == []
    world.woken, world.further = "bufswap", False
    world.idle(2 * I.SPIN_ITERS)
    got = [r.getMessage() for r in lines(caplog)]
    assert len(got) == 1 and "events=bufswap:512" in got[0] and "cascade_steps=0 cascade_wakes=512" in got[0]


def test_queued_work_without_a_batch_is_named_too(world, caplog):
    for _ in range(I.SPIN_ITERS):
        world.clock.t += 0.001
        world.sl.reset(no_batch=True)
    got = lines(caplog)
    assert len(got) == 1 and got[0].levelno == logging.INFO and "where=queued" in got[0].getMessage()


def test_queued_work_whose_iterations_take_their_time_is_not(world, caplog):
    for _ in range(3 * I.SPIN_ITERS):
        world.clock.t += 0.043     # 21.11.: each iteration ran the whole admission
        world.sl.reset(no_batch=True)
    assert lines(caplog) == []


def _quiet_sleeper(world):
    sl = world.sl
    sl._quiet_armed, sl._settled = True, True
    return sl


def test_the_two_lines_of_the_quiet_state_have_a_limit(world, caplog):
    """MUTANT: the limit taken out (60 000 pairs of lines, as on 24.12.)."""
    sl = _quiet_sleeper(world)
    for _ in range(60000):         # five minutes, 200 a second
        world.clock.t += 0.005
        assert sl.quiet_enter()
        sl.quiet_leave("event")
    for kind in ("enter", "leave"):
        got = lines(caplog, "FORMHP-IDLE-QUIET " + kind)
        assert I.QUIET_LINES_AT_ONCE <= len(got) <= I.QUIET_LINES_AT_ONCE + 300 / I.QUIET_LINE_EVERY_S + 1
        assert "not written" not in got[0].getMessage()
        assert " (+" in got[-1].getMessage() and "not written)" in got[-1].getMessage()
    assert sl.quiet_stats["enter"] == 60000 and sl.quiet_stats["leave_event"] == 60000      # the counters miss nothing


def test_the_lines_of_a_normal_rest_are_all_there(world, caplog):
    """One enter / leave pair in five seconds (a control message, the housekeeping): every line stands, none is left out."""
    sl = _quiet_sleeper(world)
    for _ in range(200):
        world.clock.t += 5.0
        assert sl.quiet_enter()
        sl.quiet_leave("event")
    for kind in ("enter", "leave"):
        got = lines(caplog, "FORMHP-IDLE-QUIET " + kind)
        assert len(got) == 200 and not any("not written" in r.getMessage() for r in got)


def test_a_loop_kept_turning_by_a_timer_is_named_with_real_parts(monkeypatch, caplog):
    """A loop that turns by art, and the line has to come. The circle as it stood on the 95B, with the real sleeper, poller, eventfd, timer threads and the cascade's real step: every boundary arms the next one
    and changes nothing."""
    monkeypatch.setattr(I._peerwake, "ring_idle", lambda *a, **k: None)
    monkeypatch.setattr(I._peerwake, "quiet_edge", lambda *a, **k: None)
    caplog.set_level(logging.INFO, logger=LOG)
    cw.reset_for_tests()
    sl = I.IdleSleeper([])
    sl.empty_cache_interval = 0
    cw.install(sl)
    try:
        d = types.SimpleNamespace(state="idle", job=None, jobs_done=0, _last_record_tick=None, _last_round_t=0.0, host=None)

        def boundary(running=False):
            cw.arm_deadline(0.0002, "bufswap")
            return True                                      # busy, and nothing is different afterwards

        cw.notify("bufswap")
        for _ in range(3 * I.SPIN_ITERS):
            sl.maybe_sleep()
            if cw.pending():
                cw.step(None, d, False, boundary, 0.001)
            if lines(caplog):
                break
        got = [r.getMessage() for r in lines(caplog)]
        assert len(got) == 1 and "where=idle" in got[0] and "events=bufswap:" in got[0] and "cascade_steps=0" in got[0]
    finally:
        cw.reset_for_tests()
