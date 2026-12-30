# SPDX-License-Identifier: Apache-2.0
"""FORMHP-HELD (flliper/srt/formhp_held): a step behind a round's launch that takes far longer than it usually does says which thread had the interpreter meanwhile."""
from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_graph_window as GW  # noqa: E402
from flliper.srt import formhp_held as HE  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class Rig:
    """The instrument with a clock of its own; ``cpu`` = what every thread has computed so far."""

    def __init__(self, **kw):
        self.t, self.cpu, self.asked, self.said = 100.0, {}, [], []
        self.h = HE.Held(say=lambda f, *a: self.said.append(f % a), computed=self._computed, now=lambda: self.t, **kw)

    def _computed(self, tid):
        self.asked.append(tid)
        s = self.cpu.get(tid, 0.0)
        if isinstance(s, Exception):
            raise s
        return s

    def usually(self, what="digest", took=0.0002, n=50):
        for _ in range(n):
            self.h.step(what, took)


@pytest.fixture
def others():
    """Two threads that wait: (name -> kernel number)."""
    over = threading.Event()
    ts = [threading.Thread(target=over.wait, name=f"beside-{i}", daemon=True) for i in range(2)]
    for t in ts:
        t.start()
    yield {t.name: t.native_id for t in ts}
    over.set()
    for t in ts:
        t.join()


def test_who_had_the_interpreter_is_named_with_the_place_he_stands_in():
    """The real thing: a thread keeps the lock through one long call while this one is at a step that needs nothing."""
    said, go, over = [], threading.Event(), threading.Event()

    def one_long_call():
        go.wait()
        sum(range(6_000_000))
        over.wait()

    t = threading.Thread(target=one_long_call, name="keeper", daemon=True)
    t.start()
    h = HE.Held(say=lambda f, *a: said.append(f % a))
    try:
        for _ in range(20):
            h.step("digest", 0.0002)
        for _ in range(20):                                 # (on a busy machine the thread may not get the lock in the first pause)
            h.launched(7)
            t0 = time.perf_counter()
            go.set()
            time.sleep(0.001)
            h.step("digest", time.perf_counter() - t0)
            if said and "keeper" in said[-1]:
                break
    finally:
        over.set()
        t.join()
    line = said[-1]
    assert line.startswith("FORMHP-HELD digest took ") and "(usually 0.2) in round 7;" in line, line
    did = float(line.split("others computed: ")[1].split("keeper ")[1].split()[0].strip(","))
    assert did >= 5.0, line
    assert "keeper@" in line and "one_long_call" in line.split("not parked now: ")[1], line


def test_a_step_is_said_when_it_takes_longer_than_it_usually_does():
    r = Rig()
    r.usually("scan", 0.007)
    r.h.step("scan", 0.0115)
    assert not r.said                                       # (longer than the limit, not by the limit)
    r.h.step("scan", 0.0125)
    assert len(r.said) == 1 and "scan took 12.5 ms (usually 7.1)" in r.said[0]
    r.usually("digest", 0.0002)
    r.h.step("digest", 3.0)
    r.t += 2.0
    r.usually("digest", 0.0002, 1)
    r.h.step("digest", 0.006)                               # (one outlier has not become the usual)
    assert "digest took 6.0 ms (usually 0.4)" in r.said[-1]


def test_a_step_that_became_longer_for_good_is_the_usual_one_after_a_while():
    r = Rig()
    r.usually("tick", 0.001)
    for _ in range(400):
        r.t += 2.0
        r.h.step("tick", 0.009)
    n = len(r.said)
    assert 0 < n < 120
    r.t += 2.0
    r.h.step("tick", 0.009)
    assert len(r.said) == n


def test_one_line_a_second_and_what_came_in_between_is_counted():
    r = Rig()
    r.usually()
    r.h.step("digest", 0.010)
    r.t += 0.4
    r.h.step("digest", 0.030), r.h.step("digest", 0.020)
    assert len(r.said) == 1 and "more since" not in r.said[0]
    r.t += 0.7
    r.h.step("digest", 0.011)
    assert len(r.said) == 2 and r.said[1].endswith("| 2 more since the last line, the longest 30.0 ms (digest)")
    r.t += 1.1
    r.h.step("digest", 0.011)
    assert "more since" not in r.said[2]


def test_what_everybody_computed_since_the_launch_the_most_first(others):
    r, me = Rig(), threading.get_native_id()
    a, b = others["beside-0"], others["beside-1"]
    r.cpu = {me: 50.0, a: 7.0, b: 3.0}
    r.h.launched(1)
    r.t += 0.02
    r.usually()
    r.h.launched(2)                                         # (the threads that computed lately are looked at again)
    r.t += 0.025
    r.cpu = {me: 50.004, a: 7.0011, b: 3.0176}
    r.h.step("digest", 0.0176)
    assert "in round 2; 25.0 ms since its launch: this thread computed 4.0, the garbage collector took 0.0, others computed: beside-1 17.6, beside-0 1.1 |" in r.said[0], r.said


def test_a_thread_that_was_not_looked_at_behind_this_launch_says_since_when(others):
    r, me = Rig(), threading.get_native_id()
    a, b = others["beside-0"], others["beside-1"]
    r.h.launched(1)
    r.h.busy = [me, a]
    r.t += 0.5
    r.h.launched(2)
    r.t += 0.02
    r.cpu = {a: 0.006, b: 0.015}
    r.usually()
    r.h.step("digest", 0.0176)
    assert "others computed: beside-1 15.0 in 520 ms, beside-0 6.0 |" in r.said[0], r.said


def test_a_launch_looks_at_the_busy_ones_and_once_a_second_at_everybody(others):
    r = Rig()
    everybody = {t.native_id for t in threading.enumerate()}
    r.h.launched(1)
    assert set(r.asked) == everybody
    r.h.busy, r.asked = [others["beside-0"]], []
    for n in range(9):
        r.t += 0.1
        r.h.launched(n)
    assert r.asked == [others["beside-0"]] * 9
    r.t += 0.11
    r.cpu, r.asked = {others["beside-1"]: 0.4}, []
    r.h.launched(10)
    assert set(r.asked) == everybody and r.h.busy[0] == others["beside-1"] and len(r.h.busy) <= HE.BUSY


def test_a_thread_that_is_gone_costs_nothing(others):
    r = Rig()
    r.h.launched(1)
    r.usually()
    r.cpu = {others["beside-0"]: OSError(22, "gone"), others["beside-1"]: 0.012}
    r.h.busy = [others["beside-0"], others["beside-1"]]
    r.h.launched(2)
    assert others["beside-0"] not in r.h.was
    r.cpu[others["beside-1"]] = 0.030
    r.h.step("digest", 0.018)
    assert "others computed: beside-1 18.0 |" in r.said[0] and r.h.on
    with pytest.raises(OSError):
        HE._computed_s(2 ** 22 + 1)                         # (the kernel says so of a number nobody has)


def test_the_garbage_collector_s_part(monkeypatch):
    r, ms = Rig(), [1000.0]
    monkeypatch.setitem(HE.sys.modules, "flliper.srt.pdflip.gc_instrument", NS(clock_now=lambda: {"ms": ms[0]}))
    r.usually()
    r.h.launched(3)
    ms[0] += 14.5
    r.h.step("tick", 0.001), r.h.step("digest", 0.016)
    assert "the garbage collector took 14.5" in r.said[0]


def test_an_instrument_that_fails_says_so_once_and_the_rounds_go_on():
    r = Rig()
    r.usually()
    r.h.computed = lambda tid: 1 / 0
    r.h.launched(1), r.h.launched(2), r.h.step("digest", 0.5)
    assert r.said == ["FORMHP-HELD off: ZeroDivisionError: division by zero"]
    r = Rig()
    r.usually()
    r.h.computed = lambda tid: 1 / 0
    r.h.step("digest", 0.5), r.h.step("digest", 0.5), r.h.launched(2)
    assert r.said == ["FORMHP-HELD off: ZeroDivisionError: division by zero"]


def test_the_steps_behind_a_launch_and_of_a_switch_are_told(monkeypatch):
    heard = []
    monkeypatch.setattr(HE, "HELD", NS(launched=lambda n: heard.append(("launched", n)), step=lambda what, took: heard.append((what, took >= 0.02))))
    monkeypatch.setattr(GW, "BEHIND_S", dict(GW.BEHIND_S))
    GW._behind("tick", time.perf_counter() - 0.02)
    me = NS(commit_ev_stats={})
    for what in ("edit", "digest", "send"):
        SC.CascadeSwapDriver._flip_time(me, what, time.perf_counter() - 0.02)
    assert heard == [("tick", True), ("edit", True), ("digest", True), ("send", True)]
    del heard[:]
    W = GW.FormhpGraphRuntime
    monkeypatch.setattr(GW, "tick_beside", lambda: False), monkeypatch.setattr(GW, "heat_ring_on", lambda: False)
    monkeypatch.setattr(W, "_after_prompt", lambda self: None), monkeypatch.setattr(W, "_seat_rows_tick", lambda self: None)
    cursor = NS(round=7, advance_round=lambda: setattr(cursor, "round", 8))
    W.after_replay(NS(clock=None, rt=NS(_cursor=cursor, lanes=None, after_layer0=None, hostclock=None), rounds_replayed=0, stats=NS(snapshot_async=lambda: None), _wl=None, _record_replay_done=lambda: None,
                      _release_grant=lambda: None, _heat_midrun=lambda: None, consume_pending=lambda: None, _after_launch_scan=lambda: None))
    assert [h[0] for h in heard] == ["launched", "copies", "heat", "scan"] and heard[0] == ("launched", 7)
