# SPDX-License-Identifier: Apache-2.0
"""§77 IterStallWatch: the scheduler thread's stack when ONE loop iteration (any span) runs >= 2 s, not only the sched span (crash 230ee 15:00 had a
RUN-mode / turn-end stall nothing named). Plus the faulthandler backstop for a GIL-holding C call."""

import logging
import threading

from flliper.srt.managers.scheduler_components import loop_iter_slow as lis


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _watch(clock, **kw):
    w = lis.IterStallWatch(2.0, start_thread=False, clock=clock, directory="/tmp", **kw)
    return w


def test_an_iteration_past_the_threshold_dumps_once_with_scope_iter(caplog):
    c = _Clock()
    w = _watch(c)
    w.arm()
    c.t += 1.0
    assert w.poll_once() is None                      # below the bound
    c.t += 1.5
    with caplog.at_level(logging.WARNING):
        p = w.poll_once()
    assert p is not None and w.dumps == 1
    assert any("scope=iter" in m for m in caplog.messages)
    c.t += 20.0
    assert w.poll_once() is None and w.dumps == 1     # one stack per iteration (repeat_s = 0)
    w.disarm()
    w.arm()                                           # the next iteration: a new generation, a new chance
    c.t += 2.5
    assert w.poll_once() is not None and w.dumps == 2


def test_no_tail_tier_for_the_iteration_scope():
    c = _Clock()
    w = _watch(c)
    w.arm()
    c.t += 0.5
    assert w.poll_once() is None and w.tail_dumps == 0


def test_the_stack_names_the_scheduler_thread_not_the_watch_thread():
    c = _Clock()
    w = _watch(c)
    got = {}

    def loop():
        w.arm()
        got["ident"] = threading.get_ident()

    t = threading.Thread(target=loop)
    t.start()
    t.join()
    assert w._ident == got["ident"]


def test_faulthandler_follows_the_loop_and_holds_when_stalled(monkeypatch):
    import faulthandler

    # 07.11.: the in-process timer is off by default (its GIL-free frame walk killed the host by SIGSEGV); this test pins the switched-on path
    monkeypatch.setenv("FLLIPER_LOOP_ITER_FAULTHANDLER", "1")

    c = _Clock()
    w = _watch(c)
    assert w.fh_tick() == "cancel(idle)"
    w.arm()
    assert w.fh_tick() == "armed" and w.fh_armed == 1
    c.t += 2.5
    assert w.fh_tick() == "hold(stalled)"             # no re-arm: the interpreter's timer runs out and prints
    w.disarm()
    assert w.fh_tick() == "cancel(idle)"
    faulthandler.cancel_dump_traceback_later()


def test_loop_iter_slow_arms_at_begin_and_disarms_at_end(monkeypatch):
    monkeypatch.setenv(lis.STACK_ENV, "1")
    monkeypatch.setattr(lis.IterStallWatch, "arm", lambda self: setattr(self, "_armed_at", 1.0))
    s = lis.LoopIterSlow()
    assert s.iter_watch is not None
    s.begin()
    assert s.iter_watch._armed_at == 1.0
    s.end(logging.getLogger("x"))
    assert s.iter_watch._armed_at is None


def test_switch_off(monkeypatch):
    monkeypatch.setenv(lis.ITER_ENV, "0")
    assert lis.LoopIterSlow().iter_watch is None
