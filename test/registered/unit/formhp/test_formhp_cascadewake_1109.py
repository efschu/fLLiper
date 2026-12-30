# SPDX-License-Identifier: Apache-2.0
"""formhp-cascadewake-1109: the swap
cascade's idle advance on EVENTS. Real threads, a real eventfd in a real zmq poller, the real ack-bell semaphore. CPU only.

Pinned: no cascade call per iteration without an event (counter); progress by events (staging thread -> "staged" wakes a parked loop -> the
due step -> "progress" -> the next step) and no event lost under concurrent producers; the ack dispatcher delivers "ack"; a time gate arms ONE
one-shot deadline (no period); the event path never holds the idle sleep on its zero rung; mutant "poll again" (the old per-iteration tick) is
caught by the counter; structure: get_next_batch_to_run / round_tick call the cascade only behind ``_cascade_due``. One file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import zmq  # noqa: E402

from flliper.srt import formhp_detach as d  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt.layers.moe import formhp_ack_bell as ab  # noqa: E402
from flliper.srt.layers.moe import formhp_cascade_wake as cw  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as fsc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Drv:
    """A cascade with one job: STAGING (waits for its staging thread) -> COMMITTING (one record) -> IDLE. Counts every idle_tick."""

    IDLE = "idle"

    def __init__(self, t_round=0.001):
        self.state = "staging_down"
        self.job = object()
        self.jobs_done = 0
        self._last_record_tick = None
        self._last_round_t = 0.0
        self.backlog = 0
        self.calls = 0
        self.call_t = []
        self.staged = threading.Event()
        self.executor = types.SimpleNamespace(tuner=None)
        self.settings = types.SimpleNamespace(seed_round_s=t_round)

    def idle_tick(self, running=False):
        self.calls += 1
        self.call_t.append(time.monotonic())
        if self.state == "staging_down":
            if not self.staged.is_set():
                return True                       # busy, no progress: waits for the staging thread's event
            self.state, self._last_record_tick = "committing", 1
            return True
        if self.state == "committing":
            self.state, self.job, self.jobs_done = "idle", None, self.jobs_done + 1
            return False
        return False


class _Sleeper:
    def __init__(self):
        self.poller = zmq.Poller()
        self.resets = 0

    def reset(self):
        self.resets += 1


def _sched(sleeper=None):
    return types.SimpleNamespace(running_batch=None, idle_sleeper=sleeper)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(cw.ENV, raising=False)
    monkeypatch.delenv(ab.DISPATCH_ENV, raising=False)
    monkeypatch.delenv(ab.ENV, raising=False)
    monkeypatch.setattr(fsc, "_forward_in_flight", lambda s: False)
    monkeypatch.setattr(fsc, "idle_inflight_on", lambda: False)
    monkeypatch.setattr(hooks, "_side_pause", lambda *_a, **_k: False)
    fsc._EVENTS["armed"] = None
    cw.reset_for_tests()
    ab.reset_for_tests()
    yield
    fsc._EVENTS["armed"] = None
    cw.reset_for_tests()
    ab.reset_for_tests()


def _armed(monkeypatch, drv, sched):
    """The event path armed as in production, minus the ack dispatcher (its own test below)."""
    monkeypatch.setattr(fsc, "_INSTALLED", drv)
    cw.install(sched.idle_sleeper)
    cw.fallback(None)
    fsc._EVENTS["armed"] = True


def _iterate(sched, n):
    """n scheduler iterations of round_tick's cascade part."""
    for _ in range(n):
        if hooks._cascade_due(sched, fsc):
            fsc.scheduler_idle_tick(sched)


def _drain(sched, limit=1000):
    for _ in range(limit):
        if not cw.pending():
            return
        _iterate(sched, 1)


# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_no_cascade_call_per_iteration_without_an_event(monkeypatch):
    drv, sched = _Drv(), _sched(_Sleeper())
    _armed(monkeypatch, drv, sched)
    _iterate(sched, 500)
    assert drv.calls == 0 and cw.counts()["skipped"] == 500


def test_mutant_poll_again_is_caught_by_the_counter(monkeypatch):
    """The old per-iteration tick (events not armed) calls the cascade in every iteration and holds the idle sleep on its zero rung."""
    drv, sl = _Drv(), _Sleeper()
    sched = _sched(sl)
    monkeypatch.setattr(fsc, "_INSTALLED", drv)
    fsc._EVENTS["armed"] = False
    _iterate(sched, 200)
    assert drv.calls == 200 and sl.resets == 200


def test_progress_by_events_wakes_a_parked_loop(monkeypatch):
    sl = _Sleeper()
    drv, sched = _Drv(), _sched(sl)
    _armed(monkeypatch, drv, sched)
    _iterate(sched, 50)
    assert drv.calls == 0

    def staging_thread():
        time.sleep(0.05)
        drv.staged.set()
        fsc._cascade_event("staged")                 # the staging worker's completion (formhp_swap_cascade._worker)

    th = threading.Thread(target=staging_thread, daemon=True)
    t0 = time.monotonic()
    th.start()
    socks = dict(sl.poller.poll(5000))               # the scheduler parks in its idle poll: the eventfd wakes it
    assert time.monotonic() - t0 < 2.0 and socks, "woken by the event, not by the poll's timeout"
    _drain(sched)
    assert drv.state == "idle" and drv.jobs_done == 1
    assert drv.calls == 2, drv.calls                 # staged -> committing (progress -> next event) -> idle: exactly the due steps
    assert sl.resets == 0, "the event path never holds the idle sleep on its zero rung"
    assert not dict(sl.poller.poll(0)), "the eventfd is drained: the loop parks again"
    _iterate(sched, 100)
    assert drv.calls == 2


def test_busy_without_progress_waits_for_the_next_event(monkeypatch):
    drv, sched = _Drv(), _sched(_Sleeper())
    _armed(monkeypatch, drv, sched)
    cw.notify("round")
    _iterate(sched, 100)
    assert drv.calls == 1 and cw.counts()["no_progress"] == 1   # one look, then nothing until the staging thread's event


def test_no_event_is_lost_under_concurrent_producers(monkeypatch):
    drv, sched = _Drv(), _sched(_Sleeper())
    _armed(monkeypatch, drv, sched)
    drv.state = "idle"
    last = []
    lock = threading.Lock()

    def producer():
        for _ in range(250):
            with lock:
                last.append(time.monotonic())   # stamped BEFORE the event: a call after it must follow
            cw.notify("ack")

    ths = [threading.Thread(target=producer, daemon=True) for _ in range(4)]
    for t in ths:
        t.start()
    while any(t.is_alive() for t in ths):
        _iterate(sched, 1)
    for t in ths:
        t.join()
    _drain(sched)
    assert cw.pending() == 0 and cw.counts()["notifies"] == 1000
    assert drv.call_t and max(drv.call_t) >= max(last), "a call followed the last event"
    assert drv.calls <= 1000                          # coalesced, never more calls than events


def test_an_event_during_a_forward_stays_pending(monkeypatch):
    drv, sched = _Drv(), _sched(_Sleeper())
    _armed(monkeypatch, drv, sched)
    drv.staged.set()
    sched.running_batch = types.SimpleNamespace(reqs=[1])
    cw.notify("staged")
    _iterate(sched, 20)
    assert drv.calls == 0 and cw.pending() == 1
    sched.running_batch = None
    _drain(sched)
    assert drv.state == "idle"


def test_the_idle_gate_arms_one_deadline_never_a_period(monkeypatch):
    drv, sl = _Drv(t_round=0.1), _Sleeper()
    sched = _sched(sl)
    _armed(monkeypatch, drv, sched)
    drv.staged.set()
    drv._last_round_t = time.monotonic()              # a round just ran: the gate opens 2 x 100 ms later
    cw.notify("round")
    _iterate(sched, 300)
    c = cw.counts()
    assert drv.calls == 0 and c["timer_arms"] == 1 and c["deferred_gate"] == 1
    socks = dict(sl.poller.poll(5000))
    assert socks and cw.counts()["timer_fires"] == 1
    _drain(sched)
    assert drv.state == "idle" and cw.counts()["timer_arms"] == 1


def test_the_ack_dispatcher_delivers_the_ack_event(tmp_path, monkeypatch):
    b = d.DetachBoard(str(tmp_path / "cw.board"), 2, create=True)
    for r in range(2):
        b.register(r)
    bell = ab.host_bell()
    drv, sched = _Drv(), _sched(_Sleeper())
    drv.state = "idle"
    monkeypatch.setattr(fsc, "_INSTALLED", drv)
    assert fsc.idle_events_armed(sched) and ab.dispatching(bell)
    bell.post()                                        # a peer's ack landed
    t_end = time.monotonic() + 5.0
    while not cw.pending() and time.monotonic() < t_end:
        time.sleep(0.002)
    assert cw.counts()["kinds"].get("ack") == 1
    _drain(sched)
    assert drv.calls == 1


def test_without_the_dispatcher_the_old_tick_stays_named(monkeypatch):
    drv, sched = _Drv(), _sched(_Sleeper())
    monkeypatch.setattr(fsc, "_INSTALLED", drv)
    monkeypatch.setenv(ab.DISPATCH_ENV, "0")
    assert not fsc.idle_events_armed(sched)
    assert cw.counts()["fallback"]
    _iterate(sched, 10)
    assert drv.calls == 10


def test_switch_off_is_the_old_tick(monkeypatch):
    monkeypatch.setenv(cw.ENV, "0")
    drv, sched = _Drv(), _sched(_Sleeper())
    monkeypatch.setattr(fsc, "_INSTALLED", drv)
    assert not fsc.idle_events_armed(sched)


def test_structure_the_scheduler_calls_the_cascade_only_behind_cascade_due():
    src = open(hooks.__file__).read()
    calls = [i for i in range(len(src)) if src.startswith("_fsc.scheduler_idle_tick(self)", i)]
    assert len(calls) == 2
    for i in calls:
        window = src[max(0, i - 400):i]
        assert "_cascade_due(self, _fsc)" in window, src[max(0, i - 400):i + 40]
    sch = open(os.path.join(os.path.dirname(hooks.__file__), "managers", "scheduler.py")).read()
    assert "scheduler_idle_tick" not in sch, "get_next_batch_to_run reaches the cascade only through round_tick's guarded call"
    body = open(cw.__file__).read()
    j = body.index("def arm_deadline")
    k = body.index("\ndef ", j + 1)                   # the whole function (review §11 F1 made it longer)
    assert "threading.Timer(" in body[j:k] and "while" not in body[j:k]


def test_effect_line_wakes_against_skipped_iterations(monkeypatch):
    seen = []
    from flliper.srt import feature_effect_lines as fel

    monkeypatch.setattr(fel, "cascade_wake", lambda e: seen.append(e))
    drv, sched = _Drv(), _sched(_Sleeper())
    _armed(monkeypatch, drv, sched)
    drv.staged.set()
    _iterate(sched, 120)
    cw.notify("staged")
    _drain(sched)
    assert seen and seen[-1]["skipped_per_min"] > 0 and seen[-1]["wakes_per_min"] > 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review-vramhaus-s1-1108 §11
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_review_f1_the_earlier_deadline_wins():
    """F1: an armed deadline blocked every later arm -- an idle gate opening in 50 ms waited behind a lendack lapse armed for seconds."""
    assert cw.arm_deadline(5.0, "room-want-lapse")
    assert cw.arm_deadline(0.05, "idle-gate"), "the earlier deadline was refused"
    t_end = time.monotonic() + 2.0
    while not cw.pending() and time.monotonic() < t_end:
        time.sleep(0.005)
    assert cw.counts()["kinds"].get("idle-gate") == 1 and cw.counts()["timer_fires"] == 1
    assert cw.arm_deadline(10.0, "later")          # nothing armed now -> armed
    assert not cw.arm_deadline(20.0, "even-later")  # a LATER one than the armed one stays refused


def test_review_f2_a_bell_fallback_at_boot_is_re_asked(monkeypatch):
    """F2: the fallback was decided once per process at the first idle tick -- a peer that had not written its bell mark yet (boot order) kept the
    old per-iteration poll for the whole boot. Re-asked in the fallback path."""
    drv, sched = _Drv(), _sched(_Sleeper())
    monkeypatch.setattr(fsc, "_INSTALLED", drv)
    ready = {"ok": False}
    monkeypatch.setattr(ab, "ensure_dispatch", lambda: ready["ok"])
    monkeypatch.setattr(ab, "subscribe", lambda fn: None)
    fsc._EVENTS.update(armed=None, retry=False, n=0)
    assert not fsc.idle_events_armed(sched) and fsc._EVENTS.get("retry")
    ready["ok"] = True                                   # every slot carries its mark now
    for _ in range(fsc._RETRY_EVERY + 1):
        armed = fsc.idle_events_armed(sched)
    assert armed and fsc._EVENTS["armed"] is True
    fsc._EVENTS.update(retry=False, n=0)


def test_review_f3_a_lane_round_mid_layer_arms_one_deadline(monkeypatch):
    """F3: idle_tick answers busy while the side lane's round is mid-layer (host.next_layer != 0); that round's end posts no event -- one deadline."""
    drv, sched = _Drv(t_round=0.01), _sched(_Sleeper())
    _armed(monkeypatch, drv, sched)
    drv.host = types.SimpleNamespace(next_layer=7)
    cw.notify("round")
    _iterate(sched, 5)
    assert drv.calls == 1 and cw.counts().get("lane_wait") == 1 and cw.counts()["timer_arms"] == 1
    t_end = time.monotonic() + 2.0
    while not cw.pending() and time.monotonic() < t_end:
        time.sleep(0.005)
    assert cw.counts()["kinds"].get("lane-round") == 1


def test_review_q4_an_iteration_without_an_event_does_not_call_the_cascade_tick(monkeypatch):
    """(2): an iteration without an event reads one int -- scheduler_idle_tick itself is not called (the mutant '_cascade_due always True' survived the
    driver's call counter: the step then takes nothing, but the scheduler thread still enters the cascade's tick every iteration)."""
    drv, sched = _Drv(), _sched(_Sleeper())
    _armed(monkeypatch, drv, sched)
    n = {"tick": 0}
    real = fsc.scheduler_idle_tick

    def _count(s):
        n["tick"] += 1
        return real(s)

    monkeypatch.setattr(fsc, "scheduler_idle_tick", _count)
    for _ in range(500):
        if hooks._cascade_due(sched, fsc):
            fsc.scheduler_idle_tick(sched)
    assert n["tick"] == 0 and sched.idle_sleeper.resets == 0


def test_review_q5_a_perpetual_progress_chain_is_capped(monkeypatch):
    """(5): a state machine whose fingerprint changes at every step (no outside event) must not keep the loop awake -- the chain stops at the cap."""
    class _Spin(_Drv):
        def idle_tick(self, running=False):
            self.calls += 1
            self.jobs_done += 1          # "progress" every call, nothing outside happens
            return True

    drv, sched = _Spin(), _sched(_Sleeper())
    _armed(monkeypatch, drv, sched)
    cw.notify("round")
    _iterate(sched, cw.PROGRESS_CHAIN_MAX * 4)
    assert drv.calls <= cw.PROGRESS_CHAIN_MAX + 2 and cw.counts().get("chain_capped") == 1 and cw.pending() == 0


def test_review_f3_a_stuck_lane_round_is_no_period(monkeypatch):
    """F3 cap: a lane round that never leaves mid-layer re-armed a one-round deadline at every wake -- a period. Capped, then the next outside event."""
    drv, sched = _Drv(t_round=0.001), _sched(_Sleeper())
    _armed(monkeypatch, drv, sched)
    drv.host = types.SimpleNamespace(next_layer=3)
    cw.notify("round")
    t_end = time.monotonic() + 5.0
    while time.monotonic() < t_end and not cw.counts().get("lane_capped"):
        if cw.pending():
            _iterate(sched, 1)
        else:
            time.sleep(0.002)
    c = cw.counts()
    assert c.get("lane_capped") == 1 and c["timer_arms"] == cw.LANE_WAIT_MAX
    time.sleep(0.05)
    assert cw.pending() == 0 and cw.counts()["timer_arms"] == cw.LANE_WAIT_MAX   # no further deadline: the loop parks


# ---------------------------------------------------------------------------------------------------------------------------------------------
# nemochonk-1224 (FORMHP-IDLE-QUIET): the count and the eventfd move together. The 95B, state 39eccbfdaf, 24.12.2026, stood at rest in "enter / leave reason=event after 0.0 s": the eventfd was
# readable, the count was zero, nobody took it (~200 full iterations a second, 30 MB of log a minute).
def _meanwhile(fn):
    """``fn`` in a thread, now: it gets 0.3 s. With the lock around both it cannot run in between and is still waiting when they are over; without the lock it runs through here -- the order that made the fault."""
    th = threading.Thread(target=fn, daemon=True)
    th.start()
    th.join(0.3)
    return th


def test_a_take_during_a_notify_leaves_no_readable_fd_without_an_event(monkeypatch):
    """MUTANT: the eventfd write behind the lock."""
    sl = _Sleeper()
    cw.install(sl)
    write, seen = os.eventfd_write, []

    def slow_write(fd, n):
        if not seen:
            seen.append(_meanwhile(cw.take))
        return write(fd, n)

    monkeypatch.setattr(cw.os, "eventfd_write", slow_write)
    cw.notify("ack")
    seen[0].join(5)
    assert not seen[0].is_alive()
    assert cw.pending() == 0 and sl.poller.poll(0) == []       # the event was taken, and the parked loop sleeps


def test_an_event_during_a_take_still_wakes_the_parked_loop(monkeypatch):
    """MUTANT: the eventfd read behind the lock."""
    sl = _Sleeper()
    cw.install(sl)
    cw.notify("ack")
    read, seen = os.eventfd_read, []

    def slow_read(fd):
        if not seen:
            seen.append(_meanwhile(lambda: cw.notify("staged")))
        return read(fd)

    monkeypatch.setattr(cw.os, "eventfd_read", slow_read)
    assert cw.take() == 1
    seen[0].join(5)
    assert not seen[0].is_alive()
    assert cw.pending() == 1 and sl.poller.poll(0) != []       # the event that came in between is counted AND wakes
    assert cw.take() == 1 and sl.poller.poll(0) == []


def test_count_and_fd_agree_after_many_events_from_many_threads():
    sl = _Sleeper()
    cw.install(sl)
    stop, taken = threading.Event(), [0]

    def taker():
        while not stop.is_set() or cw.pending():
            if cw.pending():
                taken[0] += cw.take()

    tk = threading.Thread(target=taker, daemon=True)
    tk.start()
    ps = [threading.Thread(target=lambda: [cw.notify("ack") for _ in range(3000)], daemon=True) for _ in range(4)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(30)
    stop.set()
    tk.join(30)
    assert taken[0] == 12000 and cw.pending() == 0 and sl.poller.poll(0) == []
