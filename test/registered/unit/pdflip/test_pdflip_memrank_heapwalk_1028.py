# SPDX-License-Identifier: Apache-2.0
"""formhp-memrank-1028: no heap walk under the GIL while the process's heap is in swap. CPU only, one file, plain pytest.

formb156 (72410cec5, ``boot_..._1028_185531``): PDFLIP-MEM-RANK cost_ms 1.1-2.8 s on all three ranks once swap_mib reached
~2 GB (peers: anon resident 28-165 MiB of 1.4 GB malloc in use); each probe sat right before a prefill collect stall --
probes 1725/1665/1869 ms -> "tokens=1536 collect_ms=2580.0"; probes 2373/2436/2650 ms ->
collect_ms=4589. FORMHP-HOSTMEM's mallinfo2 (same second as TP0's 2650 ms probe): 94 ms for the whole
line -- mallinfo2 is not the cost. The probe already runs on its own daemon thread; the thread does not help when the work
holds the GIL: ``sys.getallocatedblocks()`` (CPython 3.12) reads one header per pymalloc pool with the GIL held. Measured on
this host (cgroup MemoryMax 400M, 1 GB of small objects, 818 MB in swap): getallocatedblocks 7937 ms, 62769 major faults,
another Python thread stood still 7938 ms; mallinfo2 0.4 ms, 5 faults, the other thread ran on.
"""

from __future__ import annotations

import gc
import os
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_hostmem as hm  # noqa: E402
from flliper.srt.pdflip import mem_rank as mr  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
GIB = 1 << 30


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    mr._reset_for_tests()
    monkeypatch.setattr(mr, "HEAP_WALK_SWAP_MIB", 64.0, raising=False)
    yield
    mr._reset_for_tests()


def _status(swap_mib):
    def read(path="/proc/self/status"):
        return {"VmRSS": 2000 * 1024, "RssAnon": 30 * 1024, "RssShmem": 0, "RssFile": 0, "VmLck": 0,
                "VmSwap": int(swap_mib * 1024), "VmHWM": 2000 * 1024, "Threads": 9}
    return read


def _walks(monkeypatch, ms=0.0):
    calls = []

    def walk():
        calls.append(threading.current_thread().name)
        if ms:
            time.sleep(ms / 1000.0)
        return 12345
    monkeypatch.setattr(mr, "read_pyblocks", walk)
    return calls


def test_repro_formb156_a_swapped_heap_is_never_walked_under_the_gil(monkeypatch):
    """RED on 5c37f5a4e: the line called sys.getallocatedblocks() with 2026 MiB of the process in swap."""
    calls = _walks(monkeypatch)
    monkeypatch.setattr(mr, "read_status", _status(2026))
    line = mr.MemRankProbe("TP1", group="P", rank=1).line()
    assert calls == [], calls
    assert "pyblocks_skip=swap:2026" in line and " pyblocks=-1" in line


def test_a_resident_heap_is_walked_as_before_and_the_cost_is_named_by_part(monkeypatch):
    calls = _walks(monkeypatch)
    monkeypatch.setattr(mr, "read_status", _status(10))
    line = mr.MemRankProbe("TP1").line()
    assert len(calls) == 1 and " pyblocks=12345 " in line and "pyblocks_skip" not in line
    assert "cost_parts=proc:" in line and ",pyblocks:" in line and ",malloc:" in line and ",gauges:" in line


def test_a_slow_walk_backs_off_and_the_last_value_stays(monkeypatch):
    calls = _walks(monkeypatch, ms=mr.HEAP_WALK_SLOW_MS + 30)
    monkeypatch.setattr(mr, "read_status", _status(0))
    p = mr.MemRankProbe("TP0")
    p.line()
    line2 = p.line()
    assert len(calls) == 1 and "pyblocks_skip=slow:" in line2 and " pyblocks=12345 " in line2
    p._py_t -= mr.HEAP_WALK_BACKOFF_S + 1  # the backoff is over: one walk again
    p.line()
    assert len(calls) == 2


def test_the_gate_and_its_switch():
    assert mr.heap_walk_skip(None) is None and mr.heap_walk_skip(64 * 1024) is None
    assert mr.heap_walk_skip(65 * 1024) == "swap:65"
    mr.HEAP_WALK_SWAP_MIB = 0.0  # 0 = never skip (fixture restores it)
    assert mr.heap_walk_skip(9 << 20) is None


def test_the_probe_runs_on_its_own_thread_never_the_caller(monkeypatch):
    calls = _walks(monkeypatch)
    monkeypatch.setattr(mr, "read_status", _status(0))
    sink = []
    assert mr.start("TP2", group="P", rank=2, log=sink.append, period=0.02) is not None
    t0 = time.time()
    while not sink and time.time() - t0 < 5:
        time.sleep(0.01)
    assert sink and calls and set(calls) == {"pdflip-mem-rank"}
    assert threading.current_thread().name not in calls


# ---------------------------------------------------------------------------------------------------------------------------
# FORMHP-HOSTMEM's census (gc.get_objects over every tracked object) waits for a resident heap too
# ---------------------------------------------------------------------------------------------------------------------------
class _Host:
    def __init__(self, swap_mib):
        self.t, self.use, self.swap, self.census_calls = 0.0, 1 * GIB, swap_mib * MIB, 0

    def sampler(self):
        mi = lambda: {"heap_use": self.use, "heap_free": 0, "mmap_n": 0, "mmap_bytes": 0, "arena": self.use, "keep": 0}
        st = lambda: {"rss": self.use, "anon": self.use, "shmem": 0, "swap": self.swap, "threads": 9}
        return hm.HostMemSampler(mallinfo=mi, status=st, pinned=lambda: (-1, -1), regions=lambda: {},
                                 census=self.census, trim=lambda: False, clock=lambda: self.t,
                                 census_bytes=4 * GIB, census_every_s=60, trim_bytes=0)

    def census(self):
        self.census_calls += 1
        return {"n": 1, "bytes": GIB, "top": [], "owner": "-", "cost_ms": 1.0}


def test_repro_the_hostmem_census_waits_for_a_resident_heap():
    """RED on 5c37f5a4e: +5 GB of malloc in use with 3951 MiB in swap (formb156 TP0) ran the gc.get_objects census."""
    h = _Host(swap_mib=3951)
    s = h.sampler()
    s.sample()
    h.use += 5 * GIB
    h.t += 120
    s.sample()
    assert h.census_calls == 0
    h.swap = 0  # resident again: the growth since the last census is counted then
    h.t += 120
    s.sample()
    assert h.census_calls == 1 and "+5120 since the last census" in s.last_census_line


# ---------------------------------------------------------------------------------------------------------------------------
# the long-GC warning's object counts (utils.common.configure_gc_warning)
# ---------------------------------------------------------------------------------------------------------------------------
def test_repro_the_long_gc_warning_does_not_walk_a_swapped_heap(monkeypatch):
    """RED on 5c37f5a4e: after a long GC the callback listed every tracked object of all three generations."""
    from flliper.srt.utils import common

    calls = []
    monkeypatch.setattr(common, "gc_object_counts", lambda: calls.append(1) or (1, 2, 3))
    monkeypatch.setattr(mr, "read_status", _status(2026))
    n0 = len(gc.callbacks)
    common.configure_gc_warning(-1.0)  # every GC is "long"
    try:
        gc.collect()
    finally:
        del gc.callbacks[n0:]
    assert calls == []
