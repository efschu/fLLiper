# SPDX-License-Identifier: Apache-2.0
"""formhp-fe-side-1106: the FEATURE-EFFECT window close and the side_elastic effect leave the round path.

230dg (19e7069d0) STALLCATCH, py-spy: MainThread at ``formhp_side_elastic.effect`` (line 280) <- ``formhp_kv_elastic.scheduler_tick``
<- ``round_tick``. Line 280 itself is pure bookkeeping (``d = float(v) - float(prev.get(k, 0.0))``), but behind ``effect`` the round path
books into ``feature_effect`` under a blocking lock and, once a minute, closes the window there (every feature's evaluation, line and
gauges on the scheduler thread). The hand-over goes by mailbox, nobody waits, it is taken at the next boundary. The CPU test has
a slow side job: the round path never waits.
"""
from __future__ import annotations

import inspect
import threading
import time

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_side_elastic as se

FAST_S = 0.05     # the round path's budget per call in these tests (the slow side job takes 10x that)
SLOW_S = 0.5


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, msg, *a):
        self.lines.append(msg % a if a else msg)

    def warning(self, msg, *a):
        self.lines.append(msg % a if a else msg)

    def debug(self, *a, **k):
        pass


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    fe.reset_for_tests()
    se._reset_for_tests()
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_SIDE", "1")
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "1")
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_COLLECT_S", "0.05")
    clock = {"t": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: clock["t"])
    log = _Log()
    monkeypatch.setattr(fe, "logger", log)
    yield clock, log
    fe.reset_for_tests()
    se._reset_for_tests()


def _wait(pred, timeout=5.0):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def _slow_feature(seen):
    def verdict(f, win_s):
        seen.append(threading.current_thread().name)
        time.sleep(SLOW_S)
        return "OK", "slow", ""

    fe.register("slow", "x", 0.0, None, verdict_fn=verdict)


def test_a_due_window_with_a_slow_close_never_holds_the_round_path(_fresh):
    clock, log = _fresh
    seen = []
    _slow_feature(seen)
    assert fe.start_side()
    fe.count("slow", "k")                 # opens the window
    clock["t"] += 2.0                     # due
    t0 = time.perf_counter()
    fe.count("slow", "k")                 # the round path: books, hands the close over
    assert time.perf_counter() - t0 < FAST_S
    assert _wait(lambda: any("name=slow" in ln for ln in log.lines))
    assert seen == ["feature-effect-side"]          # evaluated on the side thread only
    assert threading.current_thread().name not in seen


def test_an_explicit_tick_from_the_round_path_hands_over_too(_fresh):
    clock, log = _fresh
    seen = []
    _slow_feature(seen)
    assert fe.start_side()
    fe.count("slow", "k")
    clock["t"] += 2.0
    t0 = time.perf_counter()
    assert fe.tick() == []                # formhp_r4_effect.maybe_line & co.: the close is handed over
    assert time.perf_counter() - t0 < FAST_S
    assert _wait(lambda: seen == ["feature-effect-side"])


def test_a_busy_lock_books_into_the_mailbox_without_waiting_and_the_value_lands(_fresh):
    clock, log = _fresh
    fe.register("cnt", "x", 0.0, None)
    fe.count("cnt", "k", 1.0)
    held, release = threading.Event(), threading.Event()

    def holder():                         # the side thread's snapshot, stretched
        with fe._LOCK:
            held.set()
            release.wait(2.0)

    th = threading.Thread(target=holder)
    th.start()
    assert held.wait(2.0)
    try:
        t0 = time.perf_counter()
        fe.count("cnt", "k", 2.0)
        fe.observe("cnt", 7.0)
        assert time.perf_counter() - t0 < FAST_S
        assert len(fe._PENDING) == 2
    finally:
        release.set()
        th.join()
    fe.count("cnt", "k", 4.0)             # the next holder merges the mailbox first
    assert not fe._PENDING
    f = fe._FEATURES["cnt"]
    assert f.counters["k"] == 7.0 and f.samples["metric"] == [7.0]


def test_the_mailbox_is_merged_into_the_closing_window(_fresh):
    clock, log = _fresh
    fe.register("cnt", "x", 0.0, None)
    fe.tick()                             # opens the window (inline: no side thread)
    fe._PENDING.append(("c", fe._FEATURES["cnt"], "k", 3.0))
    clock["t"] += 2.0
    lines = fe.tick()
    assert any("name=cnt" in ln for ln in lines)
    assert not fe._PENDING


def test_effect_is_a_side_collector_and_never_runs_on_the_round_path(_fresh, monkeypatch):
    clock, log = _fresh
    ran = []

    def slow_effect():
        ran.append(threading.current_thread().name)
        time.sleep(SLOW_S)

    monkeypatch.setattr(se, "effect", slow_effect)
    for _ in range(3):                    # three round ticks
        t0 = time.perf_counter()
        se.effect_handover()
        assert time.perf_counter() - t0 < FAST_S
    assert _wait(lambda: len(ran) >= 1)
    assert set(ran) == {"feature-effect-side"}


def test_without_the_side_thread_effect_stays_inline(_fresh, monkeypatch):
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_SIDE", "0")
    ran = []
    monkeypatch.setattr(se, "effect", lambda: ran.append(threading.current_thread().name))
    se.effect_handover()
    assert ran == [threading.current_thread().name]
    assert not fe.side_alive()


def test_the_real_effect_books_its_deltas_from_the_side_thread(_fresh):
    clock, log = _fresh
    se.STATS["plan_ms"] += 12.5
    se.effect_handover()
    assert _wait(lambda: "side_elastic" in fe._FEATURES and fe._FEATURES["side_elastic"].counters.get("plan_ms") == 12.5, timeout=60.0)


def test_the_round_tick_calls_the_handover_not_the_effect():
    from flliper.srt import formhp_kv_elastic as KE

    src = inspect.getsource(KE.scheduler_tick)
    assert "_side_el.effect_handover()" in src
    assert "_side_el.effect()" not in src


def test_the_side_names_its_own_effect(_fresh):
    clock, log = _fresh
    fe.register("cnt", "x", 0.0, None)
    assert fe.start_side()
    fe.count("cnt", "k")
    clock["t"] += 2.0
    fe.count("cnt", "k")                  # handover 1
    assert _wait(lambda: any("name=cnt" in ln for ln in log.lines))
    clock["t"] += 2.0
    fe.count("cnt", "k")                  # handover 2 closes the window that holds handover 1 and the first close's ms
    assert _wait(lambda: any("name=fe_side" in ln for ln in log.lines))
    ln = next(x for x in log.lines if "name=fe_side" in x)
    assert "verdict=OK" in ln and "handovers=1" in ln and "inline_closes=0" in ln


def test_a_dead_side_thread_closes_inline_and_says_so(_fresh):
    clock, log = _fresh
    fe.register("cnt", "x", 0.0, None)
    assert fe.start_side()
    fe.stop_side()                        # the thread is gone, the arming stays
    fe.count("cnt", "k")
    clock["t"] += 2.0
    assert any("name=cnt" in ln for ln in fe.tick())      # inline, nothing lost
    clock["t"] += 2.0
    fe.count("cnt", "k")                  # due: this count closes the window inline (no side thread)
    ln = next(x for x in log.lines if "name=fe_side" in x)
    assert "verdict=IMPL_GAP" in ln and "inline_closes=1" in ln
