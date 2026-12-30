# SPDX-License-Identifier: Apache-2.0
"""formhp-z4d-1114 (Z4D point 0): the idle TP0 scheduler thread makes no device access -- the quiet state of the idle loop, and the kvstream-monitor parked at the host's idle edge.

METAL (Z4C17 server, perf uprobes on libcuda in the scheduler thread, 8 s, 8 min after the last request): cuLaunchKernel 58/s, cuMemcpyDtoHAsync 96/s, cuStreamSynchronize 58/s, cuEventQuery 38/s,
kvstream-monitor 6.5 passes/s; py-spy: 33 of 37 samples in the idle poll, the others in round_tick (handback_tick / kv_elastic ahead_pump), the pool census (_check_full_pool) and
pool_stats.get_pool_stats (door_poll) -- the 50 ms poll rung (idle_sleeper.IDLE_POLL_CAP_MS) keeps ~20 full iterations a second alive, each reading the GPU; the 5090 stays P1 / ~80 W.

The real ``IdleSleeper`` (a fake poller), the real ``Scheduler._idle_quiet_skip`` / ``_idle_quiet_holds`` on a bare object, the real kvstream monitor thread. FAKE (CPU, no card).
Every docstring names the MUTANT it kills.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_peerwake as pw  # noqa: E402
from flliper.srt.managers.scheduler_components import idle_sleeper as isl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (isl.QUIET_ENV, isl.QUIET_FULL_EVERY_ENV, pw.POLLER_PARK_ENV):
        monkeypatch.delenv(k, raising=False)
    pw.reset_for_tests()
    isl._QUIET_NOW[0] = False
    yield
    pw.reset_for_tests()
    isl._QUIET_NOW[0] = False


class _FakePoller:
    def __init__(self, events=()):
        self.calls, self.events = [], list(events)

    def poll(self, t):
        self.calls.append(t)
        return self.events.pop(0) if self.events else []


def _sleeper(events=(), armed=True, ticks=None):
    sl = isl.IdleSleeper([])
    sl.poller = _FakePoller(events)
    if armed:
        sl.enable_quiet()
    sl.idle_ticks = isl.QUIET_AFTER_TICKS + 1 if ticks is None else ticks
    return sl


def _enter(sl):
    """settle (the light level) then quiet -- what the end of ``Scheduler.on_idle`` does when nothing is pending"""
    sl.settle()
    return sl.quiet_enter()


# ---------------------------------------------------------------------------------------------------------------------
# the sleeper
# ---------------------------------------------------------------------------------------------------------------------
def test_1_quiet_begins_only_past_the_ladder_and_only_when_armed(caplog):
    """The settled / quiet state needs the ladder's cap rung (the first ~1.5 s keep the legacy iterations = the last reconcile) and ``enable_quiet``; quiet needs settled. MUTANT: no tick threshold -> the early
    ``settle`` succeeds -> red; MUTANT: not armed is ignored -> red; MUTANT: quiet without settled -> red. The enter line carries the counters."""
    sl = _sleeper(ticks=10)
    assert sl.settle() is False and sl.quiet_enter() is False and not sl.quiet_active() and not sl.settled()
    sl.idle_ticks = isl.QUIET_AFTER_TICKS
    assert sl.settle() is False
    sl.idle_ticks = isl.QUIET_AFTER_TICKS + 1
    assert sl.quiet_enter() is False   # not settled yet
    with caplog.at_level(logging.INFO, logger=isl.logger.name):
        assert sl.settle() is True and sl.quiet_enter() is True
    assert sl.quiet_active() and sl.settled() and sl.quiet_stats["enter"] == 1
    assert any("FORMHP-IDLE-QUIET enter" in r.getMessage() and "'enter': 1" in r.getMessage() for r in caplog.records)
    assert _sleeper(armed=False).settle() is False


def test_2_in_quiet_the_cadence_is_unchanged():
    """Rule (Verwalter -394): the 50 ms rung and the 20 Hz CPU-only tick stay -- quiet removes the device reads, not the cadence. MUTANT: quiet changes the poll (a 1000 ms park) -> red."""
    sl = _sleeper()
    _enter(sl)
    sl.maybe_sleep()
    sl.maybe_sleep()
    assert sl.poller.calls == [isl.IDLE_POLL_CAP_MS, isl.IDLE_POLL_CAP_MS] and sl.quiet_stats["polls"] == 2
    assert isl.quiet_now() is True
    sl.quiet_leave("state")
    assert isl.quiet_now() is True   # settled stays (census / door read stay stopped) until work / a request / a socket event
    sl.unsettle("state")
    assert isl.quiet_now() is False


def test_3_a_socket_unsettles_the_cascade_event_fd_only_ends_quiet(caplog):
    """A readable SOCKET in the poll (a request / a control message) unsettles (census / door run again, quiet ends, reason event); a readable EVENT FD (an int: the cascade's wake) ends quiet only -- the
    loop stays settled (the Z4D lesson: the loop's own events must not keep the census alive). MUTANT: every event unsettles -> red; MUTANT: the poll result ignored -> red."""
    sl = _sleeper(events=[[], [(7, 1)], [("sock", 1)]])
    _enter(sl)
    sl.quiet_skipped()
    sl.maybe_sleep()
    assert sl.quiet_active()
    sl.maybe_sleep()   # the event fd
    assert not sl.quiet_active() and sl.settled() and sl.quiet_stats["leave_event"] == 1
    assert sl.quiet_enter() is True   # still settled: quiet again at once
    with caplog.at_level(logging.INFO, logger=isl.logger.name):
        sl.maybe_sleep()   # a socket
    assert not sl.quiet_active() and not sl.settled() and sl.quiet_stats["unsettle_event"] == 1
    assert any("FORMHP-IDLE-QUIET leave reason=event" in r.getMessage() and "skipped_iterations=" in r.getMessage() for r in caplog.records)
    sl.maybe_sleep()
    assert sl.poller.calls[-1] == isl.IDLE_POLL_CAP_MS   # the next idle wait is the legacy rung again


def test_4_work_ends_the_quiet_state():
    """``reset()`` (a batch, or queued work without one) ends quiet. MUTANT: reset does not leave -> red."""
    sl = _sleeper()
    _enter(sl)
    sl.reset()
    assert not sl.quiet_active() and not sl.settled() and sl.quiet_stats["leave_work"] == 1 and sl.idle_ticks == 0
    sl.idle_ticks = isl.QUIET_AFTER_TICKS + 1
    _enter(sl)
    sl.reset(no_batch=True)
    assert not sl.quiet_active() and not sl.settled() and sl.quiet_stats["leave_work"] == 2


def test_5_the_safety_net_is_counted_and_zero_means_never(monkeypatch):
    """FULL_EVERY=3: the third empty quiet poll leaves with reason heartbeat; 0: never. MUTANT: the count ignored -> red."""
    d0 = _sleeper()
    _enter(d0)
    for _ in range(40):
        d0.maybe_sleep()
    assert d0.quiet_active() and d0.quiet_stats["leave_heartbeat"] == 0   # default: no timer pass at all
    monkeypatch.setenv(isl.QUIET_FULL_EVERY_ENV, "3")
    sl = _sleeper()
    _enter(sl)
    for _ in range(2):
        sl.maybe_sleep()
    assert sl.quiet_active()
    sl.maybe_sleep()
    assert not sl.quiet_active() and sl.quiet_stats["leave_heartbeat"] == 1
    monkeypatch.setenv(isl.QUIET_FULL_EVERY_ENV, "0")
    sl2 = _sleeper()
    _enter(sl2)
    for _ in range(50):
        sl2.maybe_sleep()
    assert sl2.quiet_active() and sl2.quiet_stats["leave_heartbeat"] == 0


def test_6_the_switch_zero_is_the_ladder_of_before(monkeypatch):
    """FLLIPER_FORMHP_IDLE_QUIET=0: ``enable_quiet`` arms nothing, quiet never begins. MUTANT: the switch ignored -> red."""
    monkeypatch.setenv(isl.QUIET_ENV, "0")
    sl = _sleeper()
    assert sl.settle() is False and sl.quiet_enter() is False
    sl.maybe_sleep()
    assert sl.poller.calls == [isl.IDLE_POLL_CAP_MS]


def test_7_under_load_the_ladder_is_unchanged():
    """Z2 guard: the ladder's rungs (0 / 1 / 10 / 50 ms), the ring edges and ``reset`` are byte-for-byte the old ones for a loop that never entered quiet. MUTANT: the ladder changed -> red."""
    assert [isl.idle_poll_timeout_ms(t) for t in (1, 32, 33, 160, 161, 288, 289, 10_000)] == [0, 0, 1, 1, 10, 10, 50, 50]
    sl = _sleeper(armed=True, ticks=0)
    for _ in range(300):
        sl.maybe_sleep()
    assert sl.poller.calls[:3] == [1, 1, 1] and sl.poller.calls[-1] == 50 and not sl.quiet_active()   # (the zero rung is no poll at all)


# ---------------------------------------------------------------------------------------------------------------------
# the scheduler's gate
# ---------------------------------------------------------------------------------------------------------------------
def _sched(monkeypatch, *, quiet=True, holds=True):
    from flliper.srt.managers import scheduler as sm

    s = object.__new__(sm.Scheduler)
    s.idle_sleeper = _sleeper()
    if quiet:
        _enter(s.idle_sleeper)
    s.slept = []
    s.on_idle = lambda: s.slept.append(1)
    s._idle_quiet_holds = lambda: holds
    return s


def test_8_the_gate_skips_the_iteration_body_and_runs_on_idle_only(monkeypatch):
    """Quiet + no request + state holds: the iteration body (round tick, device polls, batch planning) is skipped (True) and ``on_idle`` -- the CPU tail with the 50 ms rung -- runs exactly once; counted.
    MUTANT: the gate does not run on_idle (no sleep: a busy spin) -> red."""
    s = _sched(monkeypatch)
    assert s._idle_quiet_skip([]) is True
    assert s.slept == [1] and s.idle_sleeper.quiet_stats["skips"] == 1


def test_9_a_request_or_a_changed_state_runs_the_full_iteration(monkeypatch):
    """A received request / a state that is not fully idle: the gate returns False and leaves quiet (reason recv / state). MUTANT: recv_reqs ignored -> red."""
    s = _sched(monkeypatch)
    assert s._idle_quiet_skip([object()]) is False and not s.idle_sleeper.quiet_active() and not s.idle_sleeper.settled() and s.idle_sleeper.quiet_stats["leave_recv"] == 1
    s2 = _sched(monkeypatch, holds=False)
    assert s2._idle_quiet_skip([]) is False and s2.idle_sleeper.quiet_stats["leave_state"] == 1 and s2.slept == []


def test_10_not_quiet_the_gate_is_a_no_op(monkeypatch):
    """Z2 guard: a loop that is not in quiet state (any decode round, the first seconds of idle): the gate touches nothing. MUTANT: the gate acts without the quiet test -> red."""
    s = _sched(monkeypatch, quiet=False)
    assert s._idle_quiet_skip([]) is False and s.slept == [] and s.idle_sleeper.quiet_stats["skips"] == 0
    s.idle_sleeper = None
    assert s._idle_quiet_skip([]) is False


def test_11_what_holds_the_quiet_state(monkeypatch):
    """``_idle_quiet_holds``: True for a fully idle world-of-one host; False for a C++ RUN, a side chunk, a second rank in the loop, not fully idle, a pending reshard / capacity change, the dual-group
    lanes, a cascade event pending or due. MUTANT: any one test removed -> its case turns True -> red."""
    from flliper.srt.layers.moe import formhp_cascade_wake as cw
    from flliper.srt.layers.moe import formhp_swap_cascade as fsc
    from flliper.srt.managers import scheduler as sm

    monkeypatch.setattr(sm, "_formhp_host_detached", lambda: True)
    monkeypatch.setattr(cw, "pending", lambda: 0)
    monkeypatch.setattr(fsc, "idle_due_without_event", lambda: False)

    def mk():
        s = object.__new__(sm.Scheduler)
        s.is_fully_idle = lambda: True
        s.dual_group_lanes = []
        s.kv_reshard_runtime = None
        s.kv_capacity_runtime = None
        s.ps = SimpleNamespace(tp_size=3)
        return s

    assert mk()._idle_quiet_holds() is True
    s = mk(); s.__dict__["_cxxrun"] = object(); assert s._idle_quiet_holds() is False
    s = mk(); s.__dict__["_formhp_pdconc_side"] = object(); assert s._idle_quiet_holds() is False
    s = mk(); s.is_fully_idle = lambda: False; assert s._idle_quiet_holds() is False
    s = mk(); s.dual_group_lanes = [object()]; assert s._idle_quiet_holds() is False
    s = mk(); s.kv_reshard_runtime = SimpleNamespace(pending=object()); assert s._idle_quiet_holds() is False
    s = mk(); s.kv_capacity_runtime = SimpleNamespace(pending_work=lambda: True); assert s._idle_quiet_holds() is False
    monkeypatch.setattr(fsc, "_INSTALLED", SimpleNamespace(executor=SimpleNamespace(_handback=object())))   # an open hand-back (the room's return) is work for the round tick
    assert mk()._idle_quiet_holds() is False
    monkeypatch.setattr(fsc, "_INSTALLED", SimpleNamespace(executor=SimpleNamespace(_handback=None)))
    assert mk()._idle_quiet_holds() is True
    monkeypatch.setattr(cw, "pending", lambda: 2)
    assert mk()._idle_quiet_holds() is False
    monkeypatch.setattr(cw, "pending", lambda: 0)
    monkeypatch.setattr(fsc, "idle_due_without_event", lambda: True)
    assert mk()._idle_quiet_holds() is False
    monkeypatch.setattr(fsc, "idle_due_without_event", lambda: False)
    monkeypatch.setattr(sm, "_formhp_host_detached", lambda: False)   # not a world of one (tp_size 3, not detached): a skipped iteration would miss its collectives
    assert mk()._idle_quiet_holds() is False
    s = mk(); s.ps = SimpleNamespace(tp_size=1); assert s._idle_quiet_holds() is True


def test_12_the_wiring_is_in_place():
    """Source pins: both plain loops call the gate after the receive step, ``on_idle`` enters quiet after its full pass, the loop entry arms it. MUTANT: any of the four lines removed -> red."""
    import inspect

    from flliper.srt.managers import scheduler as sm

    assert "_idle_quiet_skip(recv_reqs)" in inspect.getsource(inspect.unwrap(sm.Scheduler.event_loop_normal))
    assert "_idle_quiet_skip(recv_reqs)" in inspect.getsource(inspect.unwrap(sm.Scheduler.event_loop_overlap))
    assert "quiet_enter()" in inspect.getsource(sm.Scheduler.on_idle)
    assert "enable_quiet()" in inspect.getsource(sm.dispatch_event_loop)
    src = inspect.getsource(sm.Scheduler.on_idle)
    assert "not self.enable_hisparse and not _quiet_now" in src and '_quiet_note("census")' in src   # the pool census is not run while quiet


def test_12b_the_door_read_is_skipped_while_quiet(monkeypatch):
    """``get_pool_stats`` reads the allocator door (one device read every 8th call) only when the loop is NOT quiet. MUTANT: the quiet test removed -> the door is read at idle -> red."""
    from flliper.srt.managers.scheduler_components import pool_stats_observer as pso

    calls = []
    alloc = SimpleNamespace(door_poll=lambda: calls.append(1), available_size=lambda: 900)
    obs = pso.SchedulerPoolStatsObserver(
        tree_cache=SimpleNamespace(evictable_size=lambda: 50), token_to_kv_pool_allocator=alloc, req_to_token_pool=None, session_controller=None, hisparse_coordinator=None,
        is_hybrid_swa=False, is_hybrid_ssm=False, enable_hisparse=False, full_tokens_per_layer=None, swa_tokens_per_layer=None, max_total_num_tokens=1000,
        get_last_batch=lambda: None, get_running_batch=lambda: None)
    assert obs.get_pool_stats().full_available_size == 900 and calls == [1]
    sl = _sleeper()
    sl.settle()   # SETTLED is enough: the door read does not wait for the quiet state
    d0 = isl.quiet_skips()["door"]
    try:
        assert obs.get_pool_stats().full_available_size == 900 and calls == [1]
        assert isl.quiet_skips()["door"] == d0 + 1   # counted (the line's ``saved door=``)
    finally:
        sl.unsettle("state")
    obs.get_pool_stats()
    assert calls == [1, 1]


# ---------------------------------------------------------------------------------------------------------------------
# (4) the kvstream monitor
# ---------------------------------------------------------------------------------------------------------------------
def test_13_the_kvstream_monitor_parks_at_idle_and_resumes_at_busy(monkeypatch):
    """The monitor thread's device pass (``counters_read``) stops at the host's idle edge (blocked, no timer) and resumes at the busy edge; a stop wakes a parked thread.
    MUTANT: the loop ignores the park flag (reads every period at idle) -> red; MUTANT: the edge is not registered -> red; MUTANT: stop does not wake the parked thread -> join fails."""
    from flliper.srt import formhp_kvstream as kvs

    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_LOG_ROUNDS", "0")
    cls = kvs.pool_class()
    pool = object.__new__(cls)
    pool.layer_streams = []
    n = {"v": 0}

    def counters_read():
        n["v"] += 1
        return {"calls": 0}   # calls == 0: no line is built, the pass is all there is

    pool.counters_read = counters_read
    th = pool.start_monitor(period_s=0.05)   # wait = max(0.05, 0.25) = 0.25 s per pass
    assert th is not None
    try:
        t_end = time.monotonic() + 8.0
        while n["v"] < 2 and time.monotonic() < t_end:
            time.sleep(0.02)
        assert n["v"] >= 2
        pw.quiet_edge(True)
        time.sleep(0.6)           # the pass in flight / the wait in progress ends, then the thread parks
        parked_at = n["v"]
        time.sleep(1.2)           # ~5 periods: the old loop reads ~5 times
        assert n["v"] == parked_at, f"the parked monitor read {n['v'] - parked_at} times at idle"
        pw.quiet_edge(False)
        t_end = time.monotonic() + 8.0
        while n["v"] < parked_at + 2 and time.monotonic() < t_end:
            time.sleep(0.02)
        assert n["v"] >= parked_at + 2
        pw.quiet_edge(True)
        time.sleep(0.6)
    finally:
        th._stop_event.set()
        th.join(5.0)
    assert not th.is_alive()
