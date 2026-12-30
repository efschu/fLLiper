# SPDX-License-Identifier: Apache-2.0
"""relocev delta review A1: the instrument that answers the open "scheduler thread between RUNs O(1)" question at the acceptance boot.

  * ``launch_ms_p50 / p99 / max`` (+ per mode, + ``launch_ms_p99_running`` = the decision value, rule A2: <= 0.5 ms) in the FE line ``reloc-event``: the ms the scheduler thread
    pays for the plan application ``_launch`` (O(moves)); "running" = a safe-point step with the device busy or a RUN tick;
  * ``lock_hold_ms_p99`` (all / device busy) in ``safepoint=``: how long a safe-point step HOLDS the lanes' lock (the wait for it excluded).
MUTANTS: ``_launch`` not wrapped; the hold time measured from before the acquisition. CPU only. One file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_reloc_ev as rev  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver


def _drv():
    d = object.__new__(D)
    d.skips = {}
    d._idle = False
    d._run_tick = False
    d._dev_busy = False
    d.room_now = lambda: False
    return d


def test_the_real_launch_is_wrapped_and_books_ms_by_mode_and_by_running(monkeypatch):
    assert getattr(D._launch, "__wrapped__", None) is not None, "the module bottom wraps _launch"
    rev.set_on(True)
    try:
        d = _drv()
        job = types.SimpleNamespace(room=None)

        def slow(self, job):
            time.sleep(0.004)

        launch = rev.wrap_launch(slow)
        launch(d, job)                                                  # idle mode, device not busy
        d._idle, d._dev_busy = False, True
        launch(d, job)                                                  # a safe-point step with the device busy: decode mode, running
        d._dev_busy, d._run_tick = False, True
        launch(d, job)                                                  # a RUN tick: running
        t = d.__dict__["_rev"]
        modes = [(m, r) for m, r, _ms in t.launches]
        assert modes == [("decode", False), ("decode", True), ("run", True)], modes
        assert all(ms >= 3.5 for _m, _r, ms in t.launches)
        e = rev.effect(t)
        assert e["launch_n"] == 3.0 and e["launch_ms_p50"] >= 3.5 and e["launch_ms_max"] >= e["launch_ms_p99"] >= e["launch_ms_p50"]
        assert e["launch_running_n"] == 2.0 and e["launch_ms_p99_running"] >= 3.5 and e["launch_ms_p99_run"] >= 3.5 and e["launch_ms_p99_idle"] == 0.0
    finally:
        rev.set_on(None)


def test_a_failing_launch_is_still_booked_and_the_error_passes_and_off_books_nothing():
    rev.set_on(True)
    try:
        d = _drv()

        def boom(self, job):
            raise RuntimeError("plan refused")

        with pytest.raises(RuntimeError):
            rev.wrap_launch(boom)(d, types.SimpleNamespace(room=None))
        assert len(d._rev.launches) == 1
        rev.set_on(False)
        d2 = _drv()
        rev.wrap_launch(lambda self, job: None)(d2, types.SimpleNamespace(room=None))
        assert d2.__dict__.get("_rev") is None
    finally:
        rev.set_on(None)


def test_mutant_an_unwrapped_launch_books_nothing_and_is_caught():
    d = _drv()
    rev.set_on(True)
    try:
        (lambda self, job: None)(d, types.SimpleNamespace(room=None))   # the mutant: _launch not wrapped
        with pytest.raises(AssertionError):
            assert d.__dict__.get("_rev") is not None and d._rev.launches, "the real test"
    finally:
        rev.set_on(None)


def test_the_effect_line_carries_the_launch_keys_into_the_feature_effect(monkeypatch):
    from flliper.srt import feature_effect_lines as fel

    seen = {}
    monkeypatch.setattr(fel.fe, "register", lambda *a, **k: None)
    monkeypatch.setattr(fel.fe, "observe", lambda name, v, key=None: seen.__setitem__(key or "fit_fixed_ms_idle", v))
    t = rev.Tracker()
    t.launches.extend([("decode", True, 0.2), ("decode", True, 0.9), ("idle", False, 5.0)])
    fel.reloc_event(rev.effect(t))
    assert seen["launch_ms_p99_running"] == pytest.approx(0.9) and seen["launch_ms_max"] == pytest.approx(5.0) and "launch_ms_p50" in seen and "launch_ms_p99_decode" in seen


def _lanes_driver(lock):
    d = _drv()
    d.disabled = None
    d.executor = types.SimpleNamespace(tuner=None)
    d.settings = types.SimpleNamespace(seed_round_s=0.05, lfu=False)
    d._last_round_t = time.monotonic()
    d.host = types.SimpleNamespace(next_layer=0, lanes=types.SimpleNamespace(lock=lock))
    d.backlog, d._last_took = 0, 0
    d.ticks = d.idle_ticks = 0
    d._tick_ev = threading.Event()
    d.device = None
    d.state = d.IDLE
    d.job = None
    d._cancel = False
    d.records_sent = 0
    d.jobs_done = 0
    d._advance = lambda: time.sleep(0.003)
    d.edit_ahead = lambda: False
    return d


def test_the_lock_hold_is_booked_per_safe_step_without_the_wait_for_the_lock():
    lock = threading.RLock()
    d = _lanes_driver(lock)
    held, release = threading.Event(), threading.Event()

    def other():
        with lock:
            held.set()
            release.wait(5)

    th = threading.Thread(target=other, daemon=True)
    th.start()
    assert held.wait(2)
    threading.Timer(0.08, release.set).start()                            # the lock is taken from us for ~80 ms: the WAIT must not be booked as the hold
    d.idle_tick(running=False, safe=True, device_busy=True)
    th.join(2)
    (busy, ms), = list(d._lock_hold)
    assert busy is True and 2.5 <= ms < 40.0, ms                          # ~3 ms of _advance under the lock, not ~80 ms
    d.idle_tick(running=False, safe=True, device_busy=False)
    d.idle_tick(running=False, safe=False, device_busy=False)             # the round-start / not-safe path books nothing
    assert [b for b, _ in d._lock_hold] == [True, False]


def test_mutant_the_hold_measured_from_before_the_acquisition_is_caught(monkeypatch):
    lock = threading.RLock()
    d = _lanes_driver(lock)
    held, release = threading.Event(), threading.Event()

    def other():
        with lock:
            held.set()
            release.wait(5)

    th = threading.Thread(target=other, daemon=True)
    th.start()
    assert held.wait(2)
    real_enter = sc._HeldTimer.__enter__

    def early(self):
        t0 = time.perf_counter()
        r = real_enter(self)
        self.t0 = t0                                                       # the mutant: the clock starts before the lock
        return r

    monkeypatch.setattr(sc._HeldTimer, "__enter__", early)
    threading.Timer(0.08, release.set).start()
    d.idle_tick(running=False, safe=True, device_busy=True)
    th.join(2)
    (_b, ms), = list(d._lock_hold)
    with pytest.raises(AssertionError):
        assert ms < 40.0, "the real test: the wait for the lock is not the hold"


def test_safepoint_summary_carries_the_hold_p99_and_a_null_lock_books_nothing():
    d = _lanes_driver(None)
    d.control = types.SimpleNamespace(send_ms_p99=lambda: 0.0, ack_read_ms_p99=lambda: 0.0)
    d.commit_ev_stats = {}
    d.idle_tick(running=False, safe=True, device_busy=True)
    assert "_lock_hold" not in d.__dict__, "no lanes, no lock: nothing to hold"
    d._lock_hold = __import__("collections").deque([(True, 0.2), (True, 0.4), (False, 1.5)], maxlen=512)
    txt = d._safepoint_fmt()
    assert "lock_hold_ms_p99=1.50" in txt and "lock_hold_ms_p99_busy=0.40" in txt and "lock_hold_n=3" in txt and "lock_hold_ms_max=1.50" in txt, txt
