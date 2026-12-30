# SPDX-License-Identifier: Apache-2.0
"""formhp-sidemem-events-fix-1108 (CPU only): review of 5068505fd (side_mem on events).

Pinned:
  (F1) OOM direction (230v7r): ``TmsSpans.set_spans`` invalidates BEFORE the mapping and the map itself runs GIL-free; a side read in that
       window carries the new epoch but the free of before the map. A second invalidate once the mapping is in voids it -- the round path
       never gets that sample (mutant: no second invalidate = red);
  (F2) lost wake: a snapshot a reader asked for but the SNAP_MIN_S throttle holds back gets ONE kick at the throttle's end, and the side
       snapshot is really taken without a further reader (mutant: no arm = red);
  (F3) the deferred trim waits for the pdconc side read's END (side_read_ended, called by SideDriver._end_read) -- no timer, no re-arm; a
       read that ends during the deferral's own look still wakes it (flag before look; mutant: flag after look = red);
  (F4) FEATURE-EFFECT side_mem names the trim job's wakes, the side worker's loops and gate overruns.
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
              "FLLIPER_FORMHP_SIDE_MEM_CAPTURE_GATE", rs.ENV):
        monkeypatch.delenv(e, raising=False)
    rs.reset_for_tests()
    sm._reset_for_tests()
    yield
    sm._reset_for_tests()
    rs.reset_for_tests()


class RecWorker:
    def __init__(self):
        self.kicks = []
        self.loops = 0

    def register(self, *a, **kw):
        return True

    def running(self):
        return True

    def kick(self, name=None, **kw):
        self.kicks.append((name, kw.get("after_s")))


class FakeCuda:
    def __init__(self):
        self.free, self.total = 4000 * MIB, 32000 * MIB
        self.reserved, self.allocated = 20000 * MIB, 18000 * MIB
        self.snaps = 0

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


def _setup(monkeypatch, worker=None):
    t = types.SimpleNamespace(cuda=FakeCuda())
    monkeypatch.setattr(sm, "_torch", lambda: t)

    def snap():
        t.cuda.snaps += 1
        return [], "fast"

    monkeypatch.setattr(cf, "_segments_snapshot_direct", snap)
    w = worker if worker is not None else RecWorker()
    sm._W.update({"w": w, "local": False})
    return t, w


# ------------------------------------------------------------------------------------------------ (F1) a read during the mapping
def test_a_side_read_during_the_mapping_is_never_handed_out(monkeypatch):
    from flliper.srt.pdflip import d_seat_vram as dsv

    t, w = _setup(monkeypatch)
    pre_map_free = 9000 * MIB

    class Sym:
        @staticmethod
        def tms_set_spans(*a):
            # the side thread, kicked by the reader event that led to this mapping, reads while the GIL-free map runs: it sees the epoch
            # the set_spans' first invalidate left, and the free of BEFORE the 2 GiB went in
            sm.LAST.sample = (time.monotonic(), pre_map_free, t.cuda.total, t.cuda.reserved, t.cuda.allocated, sm.LAST.epoch, None, -1e18)
            t.cuda.free = pre_map_free - 2048 * MIB     # the mapping took 2 GiB of the card
            return 0

        @staticmethod
        def tms_alloc_info(*a):
            return 1

    sp = dsv.TmsSpans(symbol=lambda n: getattr(Sym, n))
    assert sp.set_spans(1 << 32, [(0, 2048 * MIB)], now=True) == 0
    free, _tot = sm.driver_free(t)
    assert free == pre_map_free - 2048 * MIB, (free >> 20)          # the direct read, never the 2 GiB too much of the sample
    assert sm.LAST.stats["invalid"] == 1 and sm.LAST.stats["hits"] == 0


# ------------------------------------------------------------------------------------------------ (F2) the throttled snapshot
def test_a_throttled_snapshot_arms_one_kick_at_the_throttle_end(monkeypatch):
    t, w = _setup(monkeypatch)
    now = time.monotonic()
    sm.LAST.t_snap = now - 0.5
    sm.LAST.want_snap = True
    sm.LAST.want_t = now
    sm._mem_tick(None)
    sm._mem_tick(None)
    snapwait = [k for k in w.kicks if k[1] is not None]
    assert len(snapwait) == 1 and snapwait[0][0] == "mem", w.kicks            # once per deferral
    assert sm.SNAP_MIN_S - 0.6 < snapwait[0][1] <= sm.SNAP_MIN_S - 0.5 + 1e-3, snapwait
    assert sm.LAST.stats["kick_snapwait"] == 1


def test_the_throttled_snapshot_is_taken_on_the_side_without_a_further_reader(monkeypatch):
    monkeypatch.setattr(sm, "SNAP_MIN_S", 0.2)
    real = rs.SideWorker("t-snapwait")
    t, _w = _setup(monkeypatch, worker=real)
    now = time.monotonic()
    sm.LAST.t_snap = now                    # a side snapshot was just taken ...
    sm.LAST.want_snap = True                # ... and a reader had to read the list directly again (VMM change since)
    sm.LAST.want_t = now
    real.register("mem", sm._mem_tick, sm._mem_apply, None, event_only=True)   # its first look: throttled
    try:
        assert _until(lambda: sm.LAST.stats["snaps_side"] >= 1, timeout=3.0), sm.LAST.stats
        assert not sm.LAST.want_snap
    finally:
        real.stop()


# ------------------------------------------------------------------------------------------------ (F3) the deferred trim
def _side_read(monkeypatch, fn):
    from flliper.srt import formhp_pdconc as pdc

    monkeypatch.setattr(pdc, "side_read_active", fn)


def test_a_deferred_trim_waits_for_the_read_end_not_a_timer(monkeypatch):
    t, w = _setup(monkeypatch)
    monkeypatch.setattr(cf, "cache_trim_line_bytes", lambda: 10 ** 15)
    _side_read(monkeypatch, lambda: True)
    sm._TRIM_ASK[0] = (time.monotonic(), False, 256 * MIB, "test")
    assert sm._trim_tick(None) is None
    assert w.kicks == [] and sm._TRIM_ASK[0] is not None and sm.LAST.stats["trim_retry"] == 1   # no timer armed, the ask kept
    _side_read(monkeypatch, lambda: False)
    sm.side_read_ended()
    sm.side_read_ended()                                            # a second end without a deferral: nothing
    assert w.kicks == [("trim", None)] and sm.LAST.stats["kick_readend"] == 1
    r = sm._trim_tick(None)
    assert r is not None and "ms" in r


def test_a_read_that_ends_during_the_deferrals_own_look_still_wakes_the_trim(monkeypatch):
    t, w = _setup(monkeypatch)
    monkeypatch.setattr(cf, "cache_trim_line_bytes", lambda: 10 ** 15)

    def active_then_ends():
        sm.side_read_ended()        # the pdconc thread ends the read right after the look said "active"
        return True

    _side_read(monkeypatch, active_then_ends)
    sm._TRIM_ASK[0] = (time.monotonic(), False, 256 * MIB, "test")
    assert sm._trim_tick(None) is None
    assert ("trim", None) in w.kicks and sm._TRIM_ASK[0] is not None   # woken, and the ask is there when the kicked tick runs


def test_a_newer_ask_is_not_overwritten_by_the_deferred_one(monkeypatch):
    t, w = _setup(monkeypatch)
    monkeypatch.setattr(cf, "cache_trim_line_bytes", lambda: 10 ** 15)
    newer = (time.monotonic() + 1.0, True, 256 * MIB, "newer")

    def active_with_newer_ask():
        sm._TRIM_ASK[0] = newer     # the round path asked again meanwhile
        return True

    _side_read(monkeypatch, active_with_newer_ask)
    sm._TRIM_ASK[0] = (time.monotonic(), False, 256 * MIB, "older")
    sm._trim_tick(None)
    assert sm._TRIM_ASK[0] is newer


def test_pdconc_side_driver_end_calls_side_read_ended(monkeypatch):
    from flliper.srt import formhp_pdconc as pdc

    calls = []
    monkeypatch.setattr(sm, "side_read_ended", lambda: calls.append(1))
    r = types.SimpleNamespace(rid="r1", chunks=1, windows=1, decodes=0, jobs=0, job_ms_max=0.0, gap_max_ms=0.0, chunk_ms_max=0.0,
                              t0=0.0, yield_waits=0, yield_ms=0.0, over_deadline=0, slice_acc=None)
    drv = types.SimpleNamespace(batch=object(), read=r, clock=lambda: 1.0, yielder=types.SimpleNamespace(why=""))
    pdc.SideDriver._end_read(drv, "done")
    assert calls == [1] and drv.read is None
    drv2 = types.SimpleNamespace(batch=object(), read=None, clock=lambda: 1.0, yielder=types.SimpleNamespace(why=""))
    pdc.SideDriver._end_read(drv2, "again")                         # no read: no end event
    assert calls == [1]


def test_the_trim_switch_off_keeps_the_old_period_form(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SIDE_MEM_EVENTS", "0")
    t, w = _setup(monkeypatch)
    monkeypatch.setattr(cf, "cache_trim_line_bytes", lambda: 10 ** 15)
    _side_read(monkeypatch, lambda: True)
    sm._TRIM_ASK[0] = (time.monotonic(), False, 256 * MIB, "test")
    sm._trim_tick(None)
    assert not sm._TRIM_DEFERRED[0] and w.kicks == []


# ------------------------------------------------------------------------------------------------ (F4) the effect line
def test_feature_effect_names_trim_wakes_worker_loops_and_overruns(monkeypatch):
    from flliper.srt import feature_effect as fe

    t, w = _setup(monkeypatch)
    fe.reset_for_tests()
    clk = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: clk["now"])
    sm.boundary()
    w.loops = 100
    sm._trim_tick(None)
    sm._trim_tick(None)
    sm.LAST.stats["capture_overrun"] += 1
    sm.boundary()
    clk["now"] = 60.0
    lines = [ln for ln in fe.tick() if "name=side_mem" in ln]
    fe.reset_for_tests()
    assert lines, lines
    ln = lines[0]
    assert "trim_wakes_per_min=2.0" in ln and "worker_loops_per_min=100.0" in ln and "capture_overrun=1" in ln, ln
    assert "snapwait:0," in ln and "readend:0," in ln, ln


def test_a_side_read_that_overran_the_gate_is_counted(monkeypatch):
    from flliper.srt import formhp_capture_gate as cg

    cg.reset_for_tests()
    monkeypatch.setenv(cg.READER_ENV, "0.05")
    t, w = _setup(monkeypatch)
    started, done = threading.Event(), threading.Event()

    def hold():
        with cg.CAPTURE_GATE.capture():
            started.set()
            done.wait(5.0)

    th = threading.Thread(target=hold)
    th.start()
    try:
        assert started.wait(5.0)
        sm.LAST.want_t = time.monotonic()
        assert sm._mem_tick(None) is not None                       # liveness: the gate's bound ran out, the read ran
        assert sm.LAST.stats["capture_overrun"] == 1, sm.LAST.stats
    finally:
        done.set()
        th.join()
        cg.reset_for_tests()
