# SPDX-License-Identifier: Apache-2.0
"""formhp-roundside-B3-1105 (CPU only): the side jobs are GIL-lean and our threads carry names.

230cv (23e70c1cf, boot_..._1105_102436): the side thread at ~100 % CPU in top, FE side_mem side_job_ms 13576-19795 per 60 s (the mem job every
20 ms + memory_snapshot every 0.5 s on the side thread, Python under the GIL beside the scheduler thread), FE side_elastic adopt_side_ms 1823
in 60 s; htop showed all 124 threads as ``flliper::schedu``.

Pinned:
  (1) the mem job is idle without a reader (no device call, no snapshot), samples while readers read, takes the segment list only after a
      direct read and at most every SNAP_MIN_S;
  (2) with realistic sizes (a segment list of 2000 segments x 6 blocks as in the 230cv census, a reader every 20 ms, a segment reader every
      second) the side jobs' thread CPU stays < 2 % of the wall time -- and the old policy (sample every 20 ms, snapshot every 0.5 s) is
      measured above it (the test's own contrast);
  (3) the room pump keeps its CPU budget per window (``rpump_held`` counts the waits);
  (4) the FE lines carry side_cpu_ms / side_cpu_pct and say HARM above 2 %;
  (5) thread names: a thread started after ``install`` and one already running carry ``fh-...`` in /proc/self/task/<tid>/comm.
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

import test_formhp_roomcopy_1030 as rct  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_room_copy as rcm  # noqa: E402
from flliper.srt import formhp_side_elastic as se  # noqa: E402
from flliper.srt import formhp_side_mem as sm  # noqa: E402
from flliper.srt import formhp_thread_names as tn  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB = 1 << 20
N_SEGMENTS = 2000   # 230cv SEGCENSUS: "gone=25/1144" segments in one step, ~2k live on the host card


class Cuda:
    def __init__(self):
        self.free, self.total, self.reserved, self.allocated = 4000 * MIB, 32000 * MIB, 20000 * MIB, 18000 * MIB
        self.calls = []

    def mem_get_info(self):
        self.calls.append("mem_get_info")
        return self.free, self.total

    def memory_reserved(self):
        return self.reserved

    def memory_allocated(self):
        return self.allocated

    def empty_cache(self):
        self.calls.append("empty_cache")

    def memory_snapshot(self, include_traces=True):
        """As torch builds it: a fresh Python list of dicts per call (the C++ -> Python conversion is the cost)."""
        self.calls.append("memory_snapshot")
        return [{"device": 0, "address": i << 21, "total_size": 2 * MIB, "allocated_size": MIB, "active_size": MIB, "stream": i % 31,
                 "segment_type": "large", "segment_pool_id": (0, 0),
                 "blocks": [{"size": 256 << 10, "requested_size": 200 << 10, "state": "active_allocated" if j % 2 else "inactive"}
                            for j in range(6)]} for i in range(N_SEGMENTS)]


@pytest.fixture
def fake(monkeypatch):
    sm._reset_for_tests()
    se._reset_for_tests()
    c = Cuda()
    t = types.SimpleNamespace(cuda=c)
    monkeypatch.setattr(sm, "_torch", lambda: t)
    monkeypatch.setattr(cf, "_segments_snapshot_direct", lambda: (c.memory_snapshot(), "fast"))
    yield t
    sm._reset_for_tests()
    se._reset_for_tests()


def _worker():
    w = sm.LocalSideWorker()
    w.register("mem", sm._mem_tick, sm._mem_apply, 0.0)
    w.register("trim", sm._trim_tick, sm._trim_apply, 0.0)
    w.running = lambda: True
    sm._W.update({"w": w, "local": True})
    return w


# ---------------------------------------------------------------------------------------------------------------------------------------
# (1) on demand
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_idle_without_a_reader(fake):
    w = _worker()
    for _ in range(50):
        w.step()
    assert fake.cuda.calls == [] and sm.LAST.sample is None and sm.LAST.stats["idle_ticks"] >= 50


def test_samples_while_readers_read_and_snapshots_only_after_a_direct_read(fake):
    w = _worker()
    sm.driver_free(fake)                                             # a reader: direct (no sample yet) + demand
    fake.cuda.calls.clear()
    w.step()
    w.apply_ready()
    assert fake.cuda.calls == ["mem_get_info"]                       # sampled, no snapshot (nobody asked for segments)
    segs, how = sm.segments(fake)
    assert how == "fast"                                             # direct the first time ...
    fake.cuda.calls.clear()
    w.step()
    w.apply_ready()
    assert "memory_snapshot" in fake.cuda.calls                      # ... then the side takes the next one
    assert sm.segments(fake)[1] == "side"
    sm.invalidate("set_spans")
    assert sm.segments(fake)[1] == "fast"                            # void after a VMM change: direct, and a new request ...
    fake.cuda.calls.clear()
    w.step()
    assert "memory_snapshot" not in fake.cuda.calls                  # ... throttled: not before SNAP_MIN_S


# ---------------------------------------------------------------------------------------------------------------------------------------
# (2) the CPU share with realistic sizes
# ---------------------------------------------------------------------------------------------------------------------------------------
def _simulate(fake, seconds=2.0, step_s=0.005, read_every_s=0.02, seg_every_s=1.0, invalidate_every_s=0.5):
    w = _worker()
    t_end = time.monotonic() + seconds
    t_read = t_seg = t_inv = 0.0
    wall0 = time.monotonic()
    while time.monotonic() < t_end:
        now = time.monotonic()
        w.step()
        w.apply_ready()
        if now - t_read >= read_every_s:
            sm.driver_free(fake)
            t_read = now
        if now - t_seg >= seg_every_s:
            sm.segments(fake)
            t_seg = now
        if now - t_inv >= invalidate_every_s:
            sm.invalidate("room change")
            t_inv = now
        time.sleep(step_s)
    wall_ms = (time.monotonic() - wall0) * 1e3
    return 100.0 * float(sm.LAST.stats["side_cpu_ms"]) / wall_ms


def test_side_cpu_share_below_two_percent_with_realistic_sizes(fake, monkeypatch):
    pct = _simulate(fake)
    assert pct < sm.SIDE_CPU_PCT_MAX, pct


def test_the_old_policy_costs_more_side_cpu(fake, monkeypatch):
    """Contrast (the 230cv form): a sample every 20 ms whether read or not, the segment list every 0.5 s -- on the same reader pattern."""
    new_pct = _simulate(fake, seconds=1.5)
    new_snaps = int(sm.LAST.stats["snaps_side"])
    sm._reset_for_tests()
    monkeypatch.setattr(sm, "DEMAND_S", 1e9)
    monkeypatch.setattr(sm, "MEM_PERIOD_S", 0.02)
    monkeypatch.setattr(sm, "SNAP_MIN_S", 0.5)
    real = sm._mem_tick

    def old(state):
        sm.LAST.want_snap = True                                     # the old job took the list in its takt, asked or not
        return real(state)

    monkeypatch.setattr(sm, "_mem_tick", old)
    old_pct = _simulate(fake, seconds=1.5)
    old_snaps = int(sm.LAST.stats["snaps_side"])
    print(f"side cpu new {new_pct:.3f} % ({new_snaps} snapshots) old {old_pct:.3f} % ({old_snaps} snapshots)")
    assert old_snaps >= 2 * max(1, new_snaps) and old_pct > new_pct, (new_pct, new_snaps, old_pct, old_snaps)


# ---------------------------------------------------------------------------------------------------------------------------------------
# (3) the room pump's budget
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_room_pump_keeps_its_cpu_budget(monkeypatch):
    sm._reset_for_tests()
    se._reset_for_tests()
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    monkeypatch.setenv(rcm.LANES_ENV, "1")
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RAM_COPY", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SIDE_RPUMP_BUDGET_PCT", "1.0")
    w = rct._world()
    w.rc.background = False
    w.rc._finish_job = lambda job: job.__setitem__("ms", 1.0)
    assert w.rc.pump() == "started"
    job = w.rc.job
    done0 = list(job["done"])
    job["done"].extend(done0 * 40)                                   # a long backlog (repeats are fine: each item is a store write)

    def costly(l, e, r, sc, ref_of):                                  # 2 ms of CPU per item
        t = time.thread_time()
        while time.thread_time() - t < 0.002:
            pass
        return "ok"

    monkeypatch.setattr(w.rc, "_adopt_store", costly)
    se._STATE["ex"] = w.ex
    c0 = time.thread_time()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.0:
        se._rpump_tick(None)
        time.sleep(0.002)
    cpu_ms = float(se.STATS["adopt_cpu_ms"])                           # the job's own thread time (the test loop's sleeps not counted)
    assert cpu_ms <= 10.0 + 5.0 + 2.0, cpu_ms                        # 1 % of 1 s + one slice + one item past it
    assert se.STATS["rpump_held"] > 0


# ---------------------------------------------------------------------------------------------------------------------------------------
# (4) FE lines
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_fe_side_mem_names_cpu_and_says_harm_above_two_percent(fake, monkeypatch):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    _worker()
    sm.boundary()
    sm.LAST.stats["side_cpu_ms"] += 3000.0                           # 3 s of side CPU in a 60-s window = 5 %
    sm.LAST.stats["saved_ms"] += 1.0
    sm.boundary()
    t["now"] = 60.0
    ln = [x for x in fe.tick() if "name=side_mem" in x][0]
    assert "side_cpu_ms=3000.0" in ln and "side_cpu_pct=5.00" in ln and "verdict=HARM" in ln, ln
    fe.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------------
# (5) thread names
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_short_names():
    assert tn.short_name("formhp-room-copy-1") == b"fh-room-copy-1"
    assert tn.short_name("formhp-swap-peer2") == b"fh-swap-peer2"
    assert len(tn.short_name("x" * 40)) == 15


@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="no /proc")
def test_threads_carry_their_names_after_install():
    tn._uninstall_for_tests()
    ready, go = threading.Event(), threading.Event()
    seen = {}

    def early():
        ready.set()
        go.wait(5.0)
        seen["early"] = tn.os_name()

    t_early = threading.Thread(target=early, name="formhp-early-one", daemon=True)
    t_early.start()
    ready.wait(5.0)
    try:
        assert tn.install() >= 1
        late = threading.Thread(target=lambda: seen.__setitem__("late", tn.os_name()), name="formhp-late-one", daemon=True)
        late.start()
        late.join(5.0)
        go.set()
        t_early.join(5.0)
        assert seen["late"] == "fh-late-one" and seen["early"] == "fh-early-one", seen
    finally:
        tn._uninstall_for_tests()
