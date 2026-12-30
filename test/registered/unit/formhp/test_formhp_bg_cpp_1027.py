# SPDX-License-Identifier: Apache-2.0
"""formhp-pkgf-1027 (package F): background work of the TP0 scheduler process in C++ without the GIL.

* the corridor sampler (FLLIPER_FORMHP_BG_CPP_TRACE): NVML from C++ into a shared ring -- sample for sample the same
  readings as the Python fast path (fake NVML library built here, so no card is touched), ring wrap, switch, fallback;
* the turn-end copier's wait (FLLIPER_FORMHP_BG_CPP_COPIER): cuEventQuery poll in C++ (fake libcuda built here), the
  fallback to Event.synchronize on off / error / no raw handle;
* the native thread is placed by the FORMHP-BG-PIN rule.

CPU only, no GPU, one file, plain pytest (never -n). g++ builds the libraries.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes
import json
import shutil
import subprocess
import time
import types

import pytest

from flliper.srt import formhp_bg_cpp as bg
from flliper.srt.mem_ledger import corridor_trace as ct
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB = 1 << 20

FAKE_NVML = r"""
#include <unistd.h>
#include <cstring>
extern "C" {
struct Mem { unsigned long long total, free, used; };
struct Proc { unsigned int pid; unsigned long long used; unsigned int gi, ci; };
static long n_init = 0, n_shut = 0, n_mem = 0, n_proc = 0;
int nvmlInit_v2() { ++n_init; return 0; }
int nvmlShutdown() { ++n_shut; return 0; }
int nvmlDeviceGetHandleByUUID(const char* u, void** h) {
  if (std::strcmp(u, "GPU-test") != 0) return 13;  // NVML_ERROR_NOT_FOUND
  *h = (void*)0x1234; return 0;
}
int nvmlDeviceGetMemoryInfo(void* h, Mem* m) {
  long k = __atomic_fetch_add(&n_mem, 1, __ATOMIC_SEQ_CST);
  m->total = 6ull << 30; m->free = (5ull << 30) - (unsigned long long)k * (1ull << 20); m->used = m->total - m->free;
  return 0;
}
int nvmlDeviceGetComputeRunningProcesses_v3(void* h, unsigned* n, Proc* p) {
  long k = __atomic_fetch_add(&n_proc, 1, __ATOMIC_SEQ_CST);
  if (*n < 2) { *n = 2; return 7; }
  p[0].pid = (unsigned)getpid(); p[0].used = (100ull + (unsigned long long)k) << 20;
  p[1].pid = 1; p[1].used = 7ull << 20;
  *n = 2; return 0;
}
long fake_counts(int i) { return i == 0 ? n_init : i == 1 ? n_shut : i == 2 ? n_mem : n_proc; }
}
"""

FAKE_CUDA = r"""
#include <cstdint>
extern "C" {
static long n_q = 0;
// event value v: low 16 bits = polls answered NOT_READY before SUCCESS; v >= 0x10000 -> return (v >> 16) as an error
int cuEventQuery(void* ev) {
  uintptr_t v = (uintptr_t)ev;
  long k = __atomic_fetch_add(&n_q, 1, __ATOMIC_SEQ_CST);
  if (v >= 0x10000) return (int)(v >> 16);
  return k < (long)(v & 0xffff) ? 600 : 0;
}
void fake_reset() { n_q = 0; }
long fake_queries() { return n_q; }
}
"""


def _build(tmp_path, name, src):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not found")
    cpp = tmp_path / f"{name}.cpp"
    cpp.write_text(src)
    so = tmp_path / f"lib{name}.so"
    subprocess.run([gxx, "-O1", "-shared", "-fPIC", str(cpp), "-o", str(so)], check=True)
    return str(so)


@pytest.fixture
def fake_nvml(tmp_path, monkeypatch):
    so = _build(tmp_path, "fakenvml", FAKE_NVML)
    monkeypatch.setenv(ct.NVML_LIB_ENV, so)
    monkeypatch.delenv(bg.ENV_TRACE, raising=False)
    monkeypatch.setattr(bg, "_BROKEN", {})
    monkeypatch.setattr(ct, "_host_view", lambda: (11 * MIB, 7 * MIB, 3 * MIB))
    lib = ctypes.CDLL(so)
    lib.fake_counts.restype = ctypes.c_long
    return lib


def _wait_written(tr, n, timeout=10.0):
    deadline = time.monotonic() + timeout
    while int(tr._cpp.a["ctr"][bg.CTR_WRITTEN]) < n and time.monotonic() < deadline:
        time.sleep(0.002)
    assert int(tr._cpp.a["ctr"][bg.CTR_WRITTEN]) >= n


def _python_fast_samples(monkeypatch, n):
    """The Python fast path over a pynvml double with the SAME call-indexed answers as the fake library."""
    from flliper.srt.mem_ledger import flight_recorder as fr
    from flliper.srt.registry import nvml as registry_nvml

    k = {"mem": 0, "proc": 0}

    class Nv:
        def nvmlDeviceGetHandleByUUID(self, u):
            return "h"

        def nvmlDeviceGetMemoryInfo(self, h):
            i = k["mem"]
            k["mem"] += 1
            return types.SimpleNamespace(free=(5 << 30) - i * MIB)

        def nvmlDeviceGetComputeRunningProcesses(self, h):
            i = k["proc"]
            k["proc"] += 1
            return [types.SimpleNamespace(pid=os.getpid(), usedGpuMemory=(100 + i) * MIB),
                    types.SimpleNamespace(pid=1, usedGpuMemory=7 * MIB)]

    monkeypatch.setattr(registry_nvml, "_pynvml", lambda: Nv())
    monkeypatch.setattr(registry_nvml, "current_device_uuid", lambda: "GPU-test")
    monkeypatch.setattr(fr, "cuda_initialized", lambda: False)
    tr = ct.CorridorTrace(period_ms=100)
    return [tr._read() for _ in range(n)]


# ---------------------------------------------------------------------------------------------------------------------
# corridor sampler
# ---------------------------------------------------------------------------------------------------------------------
def test_cpp_sampler_reads_what_the_python_fast_path_reads(fake_nvml, monkeypatch):
    tr = ct.CorridorTrace(period_ms=1, card_uuid="GPU-test").start()
    try:
        assert tr.sampler == "cpp" and tr._thread is None
        _wait_written(tr, 25)
    finally:
        tr.stop()
    got = tr.all_samples()
    assert len(got) >= 25
    want = _python_fast_samples(monkeypatch, len(got))
    # the NVML readings, sample for sample: free per sample, own-process bytes refreshed every PROC_EVERY-th sample
    assert [s.nvml_free_bytes for s in got] == [s.nvml_free_bytes for s in want]
    assert [s.nvml_self_bytes for s in got] == [s.nvml_self_bytes for s in want]
    assert got[0].nvml_self_bytes == 100 * MIB and got[10].nvml_self_bytes == 101 * MIB
    # the host view (torch counters, KV arena) is the reader's last refresh
    assert {(s.torch_reserved_bytes, s.torch_allocated_bytes, s.kv_arena_backed_bytes) for s in got} == {
        (11 * MIB, 7 * MIB, 3 * MIB)}
    # monotonic clock of the same kind as time.monotonic(), increasing
    ts = [s.monotonic for s in got]
    assert ts == sorted(ts) and abs(ts[-1] - time.monotonic()) < 30.0
    # one NVML init reference for the sampler's life, released at stop
    assert fake_nvml.fake_counts(0) == 1 and fake_nvml.fake_counts(1) == 1
    n_mem, n_proc = fake_nvml.fake_counts(2), fake_nvml.fake_counts(3)
    assert n_mem == len(got) and n_proc == (n_mem + ct.CorridorTrace.PROC_EVERY - 1) // ct.CorridorTrace.PROC_EVERY


def test_cpp_summary_and_dump(fake_nvml, tmp_path):
    tr = ct.CorridorTrace(period_ms=1, card_uuid="GPU-test").start()
    try:
        _wait_written(tr, 12)
    finally:
        tr.stop()
    n = len(tr.all_samples())
    s = tr.summary(corridor_mib=1024)
    assert s["sampler"] == "cpp" and s["n"] == n and s["card_uuid"] == "GPU-test"
    assert s["free_max_mib"] == 5 * 1024 and s["free_min_mib"] == 5 * 1024 - (n - 1)
    assert s["free_last_mib"] == s["free_min_mib"] and s["breach"] is False
    assert s["arena_backed_min_mib"] == s["arena_backed_max_mib"] == 3
    assert s["sample_cost_us_max"] >= s["sample_cost_us_mean"] > 0 and s["nvml_errors"] == 0
    assert s["sampler_cpu_ms"] >= 0
    path = tr.dump(str(tmp_path / "trace.json"))
    payload = json.loads(open(path).read())
    assert len(payload["samples"]) == n and payload["summary"]["sampler"] == "cpp"


def test_cpp_ring_wraps_and_keeps_the_newest(fake_nvml):
    tr = ct.CorridorTrace(period_ms=1, capacity=8, card_uuid="GPU-test").start()
    try:
        _wait_written(tr, 30)
    finally:
        tr.stop()
    w = int(tr._cpp.a["ctr"][bg.CTR_WRITTEN])
    got = tr.all_samples()
    assert 1 <= len(got) <= 8
    free_mib = [x.nvml_free_bytes // MIB for x in got]
    # contiguous, in time order, ending at the last written sample
    assert free_mib == list(range(free_mib[0], free_mib[0] - len(free_mib), -1))
    assert free_mib[-1] == 5 * 1024 - (w - 1)


def test_switch_off_keeps_the_python_thread(fake_nvml, monkeypatch):
    monkeypatch.setenv(bg.ENV_TRACE, "0")
    tr = ct.CorridorTrace(period_ms=1, card_uuid="GPU-test")
    monkeypatch.setattr(tr, "sample_once", lambda: None)
    tr.start()
    try:
        assert tr.sampler == "python" and tr._thread is not None
    finally:
        tr.stop()
    assert fake_nvml.fake_counts(0) == 0  # the C++ sampler never opened NVML


def test_unknown_card_or_missing_library_is_named_and_falls_back(fake_nvml, monkeypatch, caplog):
    tr = ct.CorridorTrace(period_ms=1, card_uuid="GPU-other")
    monkeypatch.setattr(tr, "sample_once", lambda: None)
    with caplog.at_level("WARNING"):
        tr.start()
    tr.stop()
    assert tr.sampler == "python"
    assert any("FORMHP-BG-CPP TRACE OFF" in r.getMessage() and "-4" in r.getMessage() for r in caplog.records)
    assert fake_nvml.fake_counts(0) == 1 and fake_nvml.fake_counts(1) == 1  # opened, refused, released


def test_no_resolvable_card_uses_the_python_sampler(monkeypatch):
    from flliper.srt.registry import nvml as registry_nvml

    monkeypatch.setattr(bg, "_BROKEN", {})

    def nope():
        raise RuntimeError("no card")

    monkeypatch.setattr(registry_nvml, "current_device_uuid", nope)
    tr = ct.CorridorTrace(period_ms=1)
    monkeypatch.setattr(tr, "sample_once", lambda: None)
    tr.start()
    tr.stop()
    assert tr.sampler == "python"


def test_native_thread_is_placed_off_the_cpu_tier(fake_nvml, monkeypatch):
    from flliper.srt import formhp_bg_pin as pin

    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 2:
        pytest.skip("needs two cpus")
    monkeypatch.setattr(pin, "reserved_cpus", lambda: (allowed[0],))
    tr = ct.CorridorTrace(period_ms=5, card_uuid="GPU-test").start()
    try:
        assert tr.sampler == "cpp" and tr._cpp.tid > 0
        aff = os.sched_getaffinity(tr._cpp.tid)
        assert allowed[0] not in aff and aff == set(allowed[1:])
        assert os.getpriority(os.PRIO_PROCESS, tr._cpp.tid) >= 1
        assert open(f"/proc/self/task/{tr._cpp.tid}/comm").read().strip() == "corridor-trace"
    finally:
        tr.stop()


# ---------------------------------------------------------------------------------------------------------------------
# the copier's wait
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def fake_cuda(tmp_path, monkeypatch):
    so = _build(tmp_path, "fakecuda", FAKE_CUDA)
    monkeypatch.setenv(bg.CUDA_LIB_ENV, so)
    monkeypatch.delenv(bg.ENV_COPIER, raising=False)
    monkeypatch.setattr(bg, "_BROKEN", {})
    monkeypatch.setattr(bg, "_CUDA_BOUND", None)
    lib = ctypes.CDLL(so)
    lib.fake_queries.restype = ctypes.c_long
    lib.fake_reset()
    return lib


class _Ev:
    def __init__(self, ptr):
        self.cuda_event = ptr
        self.synced = 0

    def synchronize(self):
        self.synced += 1


def test_native_wait_polls_until_complete_without_synchronize(fake_cuda):
    from flliper.srt.pdflip import d_turn_end_l2 as te

    ev = _Ev(5)  # NOT_READY five times, then complete
    te.wait_finish(ev)
    assert ev.synced == 0 and fake_cuda.fake_queries() == 6
    assert bg.WAIT_STATS[0] >= 6 and bg.WAIT_STATS[1] > 0


def test_native_wait_error_falls_back_to_synchronize(fake_cuda):
    from flliper.srt.pdflip import d_turn_end_l2 as te

    ev = _Ev(700 << 16)  # cuEventQuery -> 700 (an illegal address): the framework's wait raises it as before
    te.wait_finish(ev)
    assert ev.synced == 1


def test_switch_off_or_no_handle_uses_synchronize(fake_cuda, monkeypatch):
    from flliper.srt.pdflip import d_turn_end_l2 as te

    ev = _Ev(0)  # never recorded / not a CUDA event
    te.wait_finish(ev)
    assert ev.synced == 1 and fake_cuda.fake_queries() == 0
    monkeypatch.setenv(bg.ENV_COPIER, "0")
    ev = _Ev(3)
    te.wait_finish(ev)
    assert ev.synced == 1 and fake_cuda.fake_queries() == 0


def test_unbindable_driver_is_named_once_and_synchronize_runs(tmp_path, monkeypatch, caplog):
    from flliper.srt.pdflip import d_turn_end_l2 as te

    monkeypatch.setenv(bg.CUDA_LIB_ENV, str(tmp_path / "missing-libcuda.so"))
    monkeypatch.setattr(bg, "_BROKEN", {})
    monkeypatch.setattr(bg, "_CUDA_BOUND", None)
    with caplog.at_level("WARNING"):
        ev = _Ev(1)
        te.wait_finish(ev)
        te.wait_finish(ev)
    assert ev.synced == 2
    assert sum("FORMHP-BG-CPP COPIER OFF" in r.getMessage() for r in caplog.records) == 1


def test_copier_controller_calls_the_native_wait():
    import inspect

    from flliper.srt.mem_cache.hybrid_cache import hybrid_cache_controller as hcc

    src = inspect.getsource(hcc.HybridCacheController._s108_issue)
    assert "_te.wait_finish(finish_event)" in src and "finish_event.synchronize()" not in src


def test_dropping_the_trace_stops_the_native_writer_first(fake_nvml, monkeypatch):
    import gc

    monkeypatch.setenv("FLLIPER_FORMHP_IDLE_POLLER_PARK", "0")      # (since 14.11. the host's idle edge holds the process's one trace for good: nobody can drop that one)
    tr = ct.CorridorTrace(period_ms=1, card_uuid="GPU-test").start()
    _wait_written(tr, 3)
    tid = tr._cpp.tid
    assert os.path.exists(f"/proc/self/task/{tid}")
    del tr
    gc.collect()
    deadline = time.monotonic() + 5.0
    while os.path.exists(f"/proc/self/task/{tid}") and time.monotonic() < deadline:
        time.sleep(0.005)
    assert not os.path.exists(f"/proc/self/task/{tid}")  # joined before its ring was freed
    assert fake_nvml.fake_counts(1) == 1
