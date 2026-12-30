# SPDX-License-Identifier: Apache-2.0
"""formhp-z4c-1114 (Z4C17): the permanent NVML pollers of the host process park at the host's idle edge and resume at its busy edge (the 5090
should also go down at idle -- by REMOVING idle load, never by touching clocks, rule 11.11.).

METAL (Z4B17 boot ..._d3c02df2ad_1114_190632.D.log + the read-only look at the 5090): with the server up and nothing computing the 5090 stays P1 (~80 W, 2407 MHz) while the
3080 returns to P8; in TP0 two permanent NVML timers keep running at idle -- the link sampler (``formhp-swap-link``, nvmlDeviceGetPcieThroughput on every card, every 50 ms) and
the C++ corridor sampler (``corridor-trace``, nvmlDeviceGetMemoryInfo + process list on the host card, every 100 ms). The host's idle sleeper already rings IDLE once (its ladder has
left the zero-poll and the 1 ms rung) and BUSY at the first work (``formhp_peerwake.ring_idle`` / ``ring_busy``): those two calls are the edge pair the pollers hang on.

(a) LinkSampler: the thread BLOCKS on an Event with no timeout while the host is idle; a parked sampler's last sample ages (``free`` = None = unmeasured = the old pace).
(b) corridor trace: the C++ thread blocks on its condition variable (CTR_STATE 3), the Python fallback thread on an Event.
(c) the door poller (FormhpPoller lambda#6) is NOT parked: CPU-only nap loop, the word it watches is written by the device graph (no host edge exists to wake it) -- no test.

FAKE (CPU, fake NVML library built by g++; no card touched). Every test names the MUTANT it kills.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402

from flliper.srt import formhp_bg_cpp as bg  # noqa: E402
from flliper.srt import formhp_peerwake as pw  # noqa: E402
from flliper.srt.layers.moe import formhp_link_pace as lp  # noqa: E402
from flliper.srt.mem_ledger import corridor_trace as ct  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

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
  if (std::strcmp(u, "GPU-test") != 0) return 13;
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


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(pw.POLLER_PARK_ENV, raising=False)
    monkeypatch.delenv(bg.ENV_TRACE, raising=False)
    pw.reset_for_tests()
    yield
    pw.reset_for_tests()


def _until(pred, timeout=10.0, step=0.005):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(step)
    return bool(pred())


class _Reads:
    """a link read double that counts its calls"""

    def __init__(self):
        self.n = 0

    def read(self, h):
        self.n += 1
        return 0.1, 0.1

    @staticmethod
    def ceiling(h, key):
        return 25.0


def _sampler(period=0.01):
    r = _Reads()
    s = lp.LinkSampler({"host": "h", "peer1": "p"}, read=r.read, ceiling=r.ceiling, period_s=0.02)
    s.period_s = period
    return s, r


# ---------------------------------------------------------------------------------------------------------------------
# the edge pair (formhp_peerwake)
# ---------------------------------------------------------------------------------------------------------------------
def test_1_the_idle_and_busy_calls_fire_the_edge_without_a_ringer():
    """MUTANT: ``ring_idle`` / ``ring_busy`` without ``_fire_edge`` (the pollers never hear the edge, a host without peers has no ringer)."""
    assert pw._RINGER is None
    seen = []
    assert pw.on_idle_edge(seen.append) is True
    assert seen == [False]                    # registered while busy: told the current state once
    pw.quiet_edge(True)
    assert seen == [False, True] and pw.host_idle() is True
    pw.quiet_edge(False)
    assert seen == [False, True, False] and pw.host_idle() is False


def test_2_a_poller_built_while_the_host_is_idle_hears_it_at_once():
    """MUTANT: no state told at registration (a sampler built at idle -- the lazily built link sampler -- would sample until the next busy edge)."""
    pw.quiet_edge(True)
    seen = []
    pw.on_idle_edge(seen.append)
    assert seen == [True]


def test_3_the_switch_off_registers_nothing_and_a_raising_callback_never_breaks_the_ring(monkeypatch):
    """MUTANT: the switch ignored; a callback's exception reaching the scheduler thread."""
    monkeypatch.setenv(pw.POLLER_PARK_ENV, "0")
    seen = []
    assert pw.on_idle_edge(seen.append) is False
    pw.quiet_edge(True)
    assert seen == []
    monkeypatch.delenv(pw.POLLER_PARK_ENV)

    def boom(idle):
        raise RuntimeError("x")

    ok = []
    pw.on_idle_edge(ok.append)
    pw.on_idle_edge(boom)
    pw.quiet_edge(True)                            # must not raise; the callback after the raising one is still told
    pw.quiet_edge(False)
    assert ok[-2:] == [True, False]


# ---------------------------------------------------------------------------------------------------------------------
# (a) the link sampler
# ---------------------------------------------------------------------------------------------------------------------
def test_4_the_link_sampler_blocks_at_idle_and_samples_again_at_busy():
    """MUTANT: the loop ignores ``_active`` (reads every period at idle); MUTANT: ``ring_busy`` does not resume it."""
    s, r = _sampler()
    s.start()
    try:
        assert _until(lambda: r.n >= 6)                       # sampling while the host is busy
        pw.quiet_edge(True)
        assert _until(lambda: s.parks >= 1 and s.parked)
        time.sleep(0.15)                                      # let the sample in flight end
        n = r.n
        time.sleep(0.4)                                       # 40 periods: a timer loop would read ~80 times
        assert r.n == n, f"the parked sampler read {r.n - n} times at idle"
        assert s.free("down", time.monotonic() + 1.0) is None   # parked = unmeasured = the old pace
        pw.quiet_edge(False)
        assert _until(lambda: r.n >= n + 6)               # sampling again
        assert not s.parked
    finally:
        s.stop()
        s._thread.join(2.0)


def test_5_the_switch_off_keeps_the_timer_loop_at_idle(monkeypatch):
    """MUTANT: the switch ignored (the sampler parks although ``FLLIPER_FORMHP_IDLE_POLLER_PARK=0``)."""
    monkeypatch.setenv(pw.POLLER_PARK_ENV, "0")
    s, r = _sampler()
    s.start()
    try:
        pw.quiet_edge(True)
        n = r.n
        assert _until(lambda: r.n >= n + 6)
        assert not s.parked and s.parks == 0
    finally:
        s.stop()
        s._thread.join(2.0)


def test_6_stop_wakes_a_parked_link_sampler_and_unregisters_it():
    """MUTANT: ``stop`` leaves the thread blocked on the park Event (a leaked thread at every shutdown); the edge callback stays registered."""
    s, r = _sampler()
    s.start()
    pw.quiet_edge(True)
    assert _until(lambda: s.parked and s.parks >= 1)
    s.stop()
    s._thread.join(2.0)
    assert not s._thread.is_alive()
    assert s.set_idle not in pw._EDGE_CBS


def test_7_a_sampler_started_while_the_host_is_idle_parks_after_at_most_one_sample():
    """MUTANT: no state told at registration for the link sampler (it would sample the whole idle phase)."""
    pw.quiet_edge(True)
    s, r = _sampler()
    s.start()
    try:
        assert _until(lambda: s.parked and s.parks >= 1)
        time.sleep(0.1)
        n = r.n
        time.sleep(0.3)
        assert r.n == n and n <= 4        # one pass over two cards at most (the thread starts before the registration)
    finally:
        s.stop()
        s._thread.join(2.0)


# ---------------------------------------------------------------------------------------------------------------------
# (b) the corridor sampler
# ---------------------------------------------------------------------------------------------------------------------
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
    monkeypatch.setattr(bg, "_BROKEN", {})
    monkeypatch.setattr(ct, "_host_view", lambda: (11 * MIB, 7 * MIB, 3 * MIB))
    lib = ctypes.CDLL(so)
    lib.fake_counts.restype = ctypes.c_long
    return lib


def test_8_the_cpp_corridor_sampler_blocks_at_idle_and_resumes_at_busy(fake_nvml):
    """MUTANT: ``formhp_bg_trace_pause`` does nothing (the C++ thread reads NVML every period at idle); MUTANT: the busy edge does not resume it; MUTANT: not registered."""
    tr = ct.CorridorTrace(period_ms=2, card_uuid="GPU-test").start()
    try:
        assert tr.sampler == "cpp" and tr._edge_cb is not None
        ctr = tr._cpp.a["ctr"]
        assert _until(lambda: int(ctr[bg.CTR_WRITTEN]) >= 10)
        pw.quiet_edge(True)
        assert _until(lambda: int(ctr[bg.CTR_STATE]) == 3)    # parked, named in the thread's own state word
        n = fake_nvml.fake_counts(2)
        written = int(ctr[bg.CTR_WRITTEN])
        time.sleep(0.4)                                       # 200 periods
        assert fake_nvml.fake_counts(2) == n and int(ctr[bg.CTR_WRITTEN]) == written, "the parked C++ sampler read NVML at idle"
        pw.quiet_edge(False)
        assert _until(lambda: int(ctr[bg.CTR_STATE]) == 1 and int(ctr[bg.CTR_WRITTEN]) >= written + 10)
    finally:
        tr.stop()
    assert int(tr._cpp.a["ctr"][bg.CTR_STATE]) == 2


def test_9_stop_ends_a_parked_cpp_sampler_and_the_nvml_reference_is_released(fake_nvml):
    """MUTANT: ``formhp_bg_trace_stop`` does not wake a parked thread (join hangs: the test times out); MUTANT: the NVML reference leaks at the parked stop."""
    tr = ct.CorridorTrace(period_ms=2, card_uuid="GPU-test").start()
    ctr = tr._cpp.a["ctr"]
    assert _until(lambda: int(ctr[bg.CTR_WRITTEN]) >= 5)
    pw.quiet_edge(True)
    assert _until(lambda: int(ctr[bg.CTR_STATE]) == 3)
    done = threading.Event()
    th = threading.Thread(target=lambda: (tr.stop(), done.set()), daemon=True)
    th.start()
    assert done.wait(5.0), "stop() hung on a parked C++ sampler"
    assert fake_nvml.fake_counts(0) == 1 and fake_nvml.fake_counts(1) == 1
    assert tr.set_idle not in pw._EDGE_CBS


def test_10_the_corridor_sampler_started_while_idle_parks(fake_nvml):
    """MUTANT: no state told at registration for the corridor sampler (armed at the first scheduler tick, which is usually already an idle moment)."""
    pw.quiet_edge(True)
    tr = ct.CorridorTrace(period_ms=2, card_uuid="GPU-test").start()
    try:
        ctr = tr._cpp.a["ctr"]
        assert _until(lambda: int(ctr[bg.CTR_STATE]) == 3)
        n = fake_nvml.fake_counts(2)
        time.sleep(0.3)
        assert fake_nvml.fake_counts(2) == n and n <= 3
    finally:
        tr.stop()


def test_11_the_python_fallback_thread_parks_too(monkeypatch):
    """MUTANT: the Python loop ignores ``_active`` (the fallback sampler -- C++ library missing -- would keep its timer at idle)."""
    monkeypatch.setenv(bg.ENV_TRACE, "0")
    monkeypatch.setattr(ct, "_hold_nvml", lambda: None)
    calls = []
    monkeypatch.setattr(ct.CorridorTrace, "sample_once", lambda self: calls.append(1))
    tr = ct.CorridorTrace(period_ms=5, card_uuid="GPU-test").start()
    try:
        assert tr.sampler == "python" and tr._thread is not None
        assert _until(lambda: len(calls) >= 6)
        pw.quiet_edge(True)
        assert _until(lambda: tr.parks >= 1 and tr.parked)
        time.sleep(0.1)
        n = len(calls)
        time.sleep(0.4)
        assert len(calls) == n
        pw.quiet_edge(False)
        assert _until(lambda: len(calls) >= n + 6)
    finally:
        th = tr._thread
        tr.stop()
        assert th is None or not th.is_alive()
