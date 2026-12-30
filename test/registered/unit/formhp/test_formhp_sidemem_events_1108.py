# SPDX-License-Identifier: Apache-2.0
"""formhp-sidemem-events-1108 (CPU only): the side memory jobs run on EVENTS, never on a period.

Before: ``mem`` registered with MEM_PERIOD_S = 50 ms (20 side-thread wakes/s, 20 reads/s while a reader had asked within 2 s), ``trim``
with 5 ms (floored to 20 ms: 50 wakes/s). Everything on the event, never a cadence / poll. Pinned:
  (1) SideWorker ``event_only``: no period -- the job runs at its first look and on kick() only; ``kick(name, after_s)`` is ONE delayed run;
  (2) install registers mem and trim event-only (mutant: a period back = red); switch FLLIPER_FORMHP_SIDE_MEM_EVENTS=0 = the old periods;
  (3) the readers' events kick: driver_free miss -> mem (direct read + kick), a hit on a young sample -> nothing, a hit on a sample older than
      REFRESH_AHEAD_S -> ONE kick per sample, segments direct -> mem (snap); invalidate (a VMM change) kicks nothing;
  (4) a trim deferred beside a side read arms ONE delayed retry (counted), never an immediate re-kick (no spin) -- also when the worker has
      no one-shot form;
  (5) FEATURE-EFFECT side_mem names side reads / wakes per minute and the kicks per source.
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

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.srt import formhp_side_mem as sm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

MIB = 1 << 20


def _until(cond, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.002)
    return False


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in ("FLLIPER_FORMHP_SIDE_MEM_EVENTS", "FLLIPER_FORMHP_SIDE_MEM", "FLLIPER_FORMHP_SIDE_TRIM", "FLLIPER_FORMHP_SIDE_MEM_LEAN",
              rs.ENV):
        monkeypatch.delenv(e, raising=False)
    rs.reset_for_tests()
    sm._reset_for_tests()
    yield
    sm._reset_for_tests()
    rs.reset_for_tests()


# ------------------------------------------------------------------------------------------------ (1) the worker
def test_event_only_job_never_polls_and_runs_on_kick():
    w = rs.SideWorker("t-event-only")
    n = {"t": 0}
    lock = threading.Lock()

    def tick(_st):
        with lock:
            n["t"] += 1
        return None

    w.register("e", tick, lambda r: None, None, event_only=True)
    assert w.jobs["e"].period_s is None
    assert _until(lambda: n["t"] >= 1)          # its first look
    time.sleep(0.25)                             # >> the 20 ms floor an old job would poll at
    assert n["t"] == 1, n
    w.kick("e")
    assert _until(lambda: n["t"] >= 2)
    time.sleep(0.1)
    assert n["t"] == 2
    w.stop()


def test_kick_after_is_one_delayed_run_not_a_period():
    w = rs.SideWorker("t-kick-after")
    n = {"t": 0}
    w.register("e", lambda _st: n.__setitem__("t", n["t"] + 1), lambda r: None, None, event_only=True)
    assert _until(lambda: n["t"] >= 1)
    w.kick("e", after_s=0.15)
    time.sleep(0.05)
    assert n["t"] == 1                           # not before its time
    assert _until(lambda: n["t"] >= 2, timeout=3.0)
    time.sleep(0.3)
    assert n["t"] == 2                           # once, not again
    assert w.jobs["e"].retries == 1 and w.jobs["e"].retry_at is None
    w.stop()


def test_old_callers_keep_their_floor_poll():
    j = rs._Job("a", lambda s: None, lambda r: None, None)
    assert j.period_s == rs._min_period_s()      # no period, no state part, not event_only: polled at the floor as before


# ------------------------------------------------------------------------------------------------ (2) registration
class RecWorker:
    def __init__(self, one_shot=True):
        self.reg = {}
        self.kicks = []
        self.one_shot = one_shot

    def register(self, name, tick_fn, apply_fn, period_s=None, **kw):
        self.reg[name] = (period_s, kw)
        return True

    def running(self):
        return True

    def kick(self, name=None, **kw):
        if kw and not self.one_shot:
            raise TypeError("no after_s")
        self.kicks.append((name, kw.get("after_s")))


def test_install_registers_both_jobs_event_only(monkeypatch):
    w = RecWorker()
    monkeypatch.setattr(sm, "_a_worker", lambda: w)
    sm.install()
    assert w.reg["mem"] == (None, {"event_only": True}), w.reg
    assert w.reg["trim"] == (None, {"event_only": True}), w.reg


def test_switch_off_restores_the_old_periods(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SIDE_MEM_EVENTS", "0")
    w = RecWorker()
    monkeypatch.setattr(sm, "_a_worker", lambda: w)
    sm.install()
    assert w.reg["mem"][0] == sm.MEM_PERIOD_S and w.reg["trim"][0] == 0.005


# ------------------------------------------------------------------------------------------------ (3) the readers' events kick
class FakeCuda:
    def __init__(self):
        self.free, self.total = 4000 * MIB, 32000 * MIB
        self.reserved, self.allocated = 20000 * MIB, 18000 * MIB

    def mem_get_info(self):
        return self.free, self.total

    def memory_reserved(self):
        return self.reserved

    def memory_allocated(self):
        return self.allocated

    def current_device(self):
        return 0

    def memory_snapshot(self, include_traces=True):
        return []

    def empty_cache(self):
        pass


def _setup(monkeypatch, one_shot=True):
    t = types.SimpleNamespace(cuda=FakeCuda())
    monkeypatch.setattr(sm, "_torch", lambda: t)
    monkeypatch.setattr(cf, "_segments_snapshot_direct", lambda: ([], "fast"))
    w = RecWorker(one_shot=one_shot)
    sm._W.update({"w": w, "local": False})
    return t, w


def test_a_miss_reads_directly_and_kicks_mem(monkeypatch):
    t, w = _setup(monkeypatch)
    assert sm.driver_free(t) == (4000 * MIB, 32000 * MIB)
    assert w.kicks == [("mem", None)] and sm.LAST.stats["kick_miss"] == 1


def test_a_young_hit_kicks_nothing_an_aged_hit_kicks_once(monkeypatch):
    t, w = _setup(monkeypatch)
    sm.LAST.want_t = time.monotonic()
    sm._mem_apply(sm._mem_tick(None))
    w.kicks.clear()
    sm.driver_free(t)
    assert w.kicks == []                                           # young: no event to read for
    s = sm.LAST.sample
    sm.LAST.sample = (s[0] - (sm.REFRESH_AHEAD_S + 0.01),) + s[1:]  # older than refresh-ahead, still under MAX_AGE_S
    assert sm.REFRESH_AHEAD_S + 0.01 < sm.MAX_AGE_S
    sm.driver_free(t)
    sm.driver_free(t)
    sm.driver_free(t)
    assert w.kicks == [("mem", None)] and sm.LAST.stats["kick_refresh"] == 1   # once per sample
    assert sm.LAST.stats["hits"] == 4


def test_segments_direct_kicks_a_side_snapshot(monkeypatch):
    t, w = _setup(monkeypatch)
    sm.segments(t)
    assert ("mem", None) in w.kicks and sm.LAST.stats["kick_snap"] == 1 and sm.LAST.want_snap


def test_a_vmm_change_only_voids_the_sample(monkeypatch):
    t, w = _setup(monkeypatch)
    sm.LAST.want_t = time.monotonic()
    sm._mem_apply(sm._mem_tick(None))
    w.kicks.clear()
    sm.invalidate("set_spans")
    assert w.kicks == []                                           # no reader asked: a read here would be read for nobody
    sm.driver_free(t)
    assert w.kicks == [("mem", None)] and sm.LAST.stats["invalid"] == 1   # the reader's event reads


def test_the_kick_is_off_with_the_switch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SIDE_MEM_EVENTS", "0")
    t, w = _setup(monkeypatch)
    sm.driver_free(t)
    assert w.kicks == []


# ------------------------------------------------------------------------------------------------ (4) the trim's deferral
def _side_read(monkeypatch, active):
    from flliper.srt import formhp_pdconc as pdc

    monkeypatch.setattr(pdc, "side_read_active", lambda: active)


def test_a_deferred_trim_arms_one_delayed_retry(monkeypatch):
    # formhp-sidemem-events-fix-1108: no delayed retry any more -- the deferred trim waits for the side read's END (side_read_ended)
    t, w = _setup(monkeypatch)
    monkeypatch.setattr(cf, "cache_trim_line_bytes", lambda: 10 ** 15)
    _side_read(monkeypatch, True)
    sm._TRIM_ASK[0] = (time.monotonic(), False, 256 * MIB, "test")
    assert sm._trim_tick(None) is None
    assert w.kicks == [] and sm.LAST.stats["trim_retry"] == 1 and sm._TRIM_ASK[0] is not None
    _side_read(monkeypatch, False)
    sm.side_read_ended()
    assert w.kicks == [("trim", None)]
    r = sm._trim_tick(None)
    assert r is not None and "ms" in r


def test_a_worker_without_the_one_shot_never_gets_an_immediate_rekick(monkeypatch):
    t, w = _setup(monkeypatch, one_shot=False)
    monkeypatch.setattr(cf, "cache_trim_line_bytes", lambda: 10 ** 15)
    _side_read(monkeypatch, True)
    sm._TRIM_ASK[0] = (time.monotonic(), False, 256 * MIB, "test")
    sm._trim_tick(None)
    assert w.kicks == [] and sm.LAST.stats["kick_failed"] == 0   # formhp-sidemem-events-fix-1108: the deferral kicks nothing at all


# ------------------------------------------------------------------------------------------------ (5) the effect line
def test_feature_effect_names_reads_wakes_and_kicks(monkeypatch):
    from flliper.srt import feature_effect as fe

    t, w = _setup(monkeypatch)
    fe.reset_for_tests()
    clk = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: clk["now"])
    sm.boundary()
    sm.driver_free(t)                                 # miss -> kick
    sm.LAST.want_t = time.monotonic()
    sm._mem_apply(sm._mem_tick(None))                 # the side read it woke
    sm._mem_tick(None)                                # a coalesced second wake: young -> idle
    sm.boundary()
    clk["now"] = 60.0
    lines = [ln for ln in fe.tick() if "name=side_mem" in ln]
    fe.reset_for_tests()
    assert lines, lines
    ln = lines[0]
    import re

    reads = float(re.search(r"side_reads_per_min=([0-9.]+)", ln).group(1))
    wakes = float(re.search(r"side_wakes_per_min=([0-9.]+)", ln).group(1))
    assert reads > 0 and abs(wakes - 2 * reads) < 1e-6, ln          # one read, one idle wake: two wakes per read
    assert "kicks=miss:1," in ln and "events=on" in ln, ln


# ------------------------------------------------------------------------------------------------ (6) never beside a capture
def _hold_capture(hold_s, started, released):
    from flliper.srt.formhp_capture_gate import CAPTURE_GATE

    with CAPTURE_GATE.capture():
        started.set()
        time.sleep(hold_s)
        released.append(time.monotonic())


def _timed_cuda(t, calls):
    orig = t.cuda.mem_get_info

    def mgi(*a):
        calls.append(time.monotonic())
        return orig(*a)

    t.cuda.mem_get_info = mgi


def test_a_side_read_waits_for_a_running_capture_and_is_counted(monkeypatch):
    from flliper.srt import formhp_capture_gate as cg

    cg.reset_for_tests()
    t, w = _setup(monkeypatch)
    calls = []
    _timed_cuda(t, calls)
    started, released = threading.Event(), []
    th = threading.Thread(target=_hold_capture, args=(0.2, started, released))
    th.start()
    assert started.wait(5.0)
    sm.LAST.want_t = time.monotonic()
    s = sm._mem_tick(None)
    th.join()
    assert s is not None and calls and released
    assert calls[0] >= released[0]                                  # the driver read ran only after the capture ended
    st = sm.LAST.stats
    assert st["gated_reads"] == 1 and st["capture_waits"] == 1 and st["capture_wait_ms"] >= 100.0, st
    cg.reset_for_tests()


def test_no_capture_no_wait(monkeypatch):
    from flliper.srt import formhp_capture_gate as cg

    cg.reset_for_tests()
    t, w = _setup(monkeypatch)
    sm.LAST.want_t = time.monotonic()
    assert sm._mem_tick(None) is not None
    st = sm.LAST.stats
    assert st["gated_reads"] == 1 and st["capture_waits"] == 0


def test_the_trim_waits_for_a_running_capture(monkeypatch):
    from flliper.srt import formhp_capture_gate as cg

    cg.reset_for_tests()
    t, w = _setup(monkeypatch)
    monkeypatch.setattr(cf, "cache_trim_line_bytes", lambda: 10 ** 15)
    _side_read(monkeypatch, False)
    trims = []
    t.cuda.empty_cache = lambda: trims.append(time.monotonic())
    started, released = threading.Event(), []
    th = threading.Thread(target=_hold_capture, args=(0.2, started, released))
    th.start()
    assert started.wait(5.0)
    sm._TRIM_ASK[0] = (time.monotonic(), False, 256 * MIB, "test")
    r = sm._trim_tick(None)
    th.join()
    assert r is not None and "ms" in r and trims and trims[0] >= released[0]
    assert sm.LAST.stats["capture_waits"] == 1
    cg.reset_for_tests()


def test_capture_gate_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SIDE_MEM_CAPTURE_GATE", "0")
    t, w = _setup(monkeypatch)
    sm.LAST.want_t = time.monotonic()
    sm._mem_tick(None)
    assert sm.LAST.stats["gated_reads"] == 0
