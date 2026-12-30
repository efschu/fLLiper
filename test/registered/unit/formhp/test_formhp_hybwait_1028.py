# SPDX-License-Identifier: Apache-2.0
"""formhp-hybwait-1028: the Form B host waits are spin-then-block instead of park-at-once (formhp_blocking_sync).

* the spin budget per site (EWMA of the short waits, cap, floor for mostly-long sites, CPU-pressure shrink, spinner limit);
* wait_event: a wait that completes inside the budget never parks; one that does not parks on the blocking event; no native
  spin (no raw handle / library / driver) falls back to one query and the park; the switch off parks at once;
* the minute line FORMHP-HYBWAIT names spin_hits / park_hits / mean wait per site;
* the C++ spin (csrc/formhp_bg.cpp formhp_bg_event_spin) over a fake libcuda built here;
* the swap engine's formhp_swap_wait_spin (CPU build) keeps formhp_swap_wait's contract;
* the background waits of the cascade, the PLE verify wait and the swap engine's wait go through the hybrid.

CPU only, no GPU, one file, plain pytest (never -n). g++ builds the fake driver and the libraries.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes
import inspect
import logging
import shutil
import subprocess
import threading

import pytest
import torch

from flliper.srt import formhp_bg_cpp as bg
from flliper.srt import formhp_blocking_sync as bs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-test-cpu")

US = 1000.0
CAP = 150 * US
FLOOR = 5 * US


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (bs.PEER_ENV, bs.BG_ENV, bs.HYB_ENV, bs.HYB_CAP_ENV, bs.HYB_FLOOR_ENV, bs.HYB_SPINNERS_ENV):
        monkeypatch.delenv(k, raising=False)
    bs._reset_for_tests()
    monkeypatch.setattr(bs, "_read_runnable", lambda: 0)  # no load unless a test sets one
    yield
    bs._reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------
# the budget
# ---------------------------------------------------------------------------------------------------------------------
def _budget(st, **kw):
    kw.setdefault("cap_ns", CAP)
    kw.setdefault("floor_ns", FLOOR)
    return bs.spin_budget_ns(st, **kw)


def test_new_site_spins_the_cap_then_learns_its_short_waits():
    st = bs.SiteStats(CAP)
    assert _budget(st) == int(CAP)  # optimistic start
    for _ in range(64):
        st.learn(20 * US, CAP)
    assert st.ewma_short_ns == pytest.approx(20 * US, rel=0.05)
    assert _budget(st) == pytest.approx(2 * 20 * US + FLOOR, rel=0.05)  # 2 x EWMA + floor (glibc adaptive mutex)
    for _ in range(64):
        st.learn(140 * US, CAP)
    assert _budget(st) == int(CAP)  # 2 x 140 + 5 > cap: capped


def test_mostly_long_site_spins_only_the_floor_and_recovers():
    st = bs.SiteStats(CAP)
    for _ in range(32):
        st.learn(5000 * US, CAP)  # 5 ms waits: no spin can shorten them
    assert st.short_frac < bs.SHORT_FRAC_MIN
    assert _budget(st) == int(FLOOR)
    for _ in range(32):
        st.learn(10 * US, CAP)
    assert _budget(st) > FLOOR  # the site's waits got short again: it spins again


def test_pressure_shrinks_the_budget_to_zero():
    st = bs.SiteStats(CAP)
    assert bs.pressure_factor(0.3) == 1.0 and bs.pressure_factor(1.0) == 0.0 and bs.pressure_factor(1.7) == 0.0
    assert bs.pressure_factor(0.75) == pytest.approx(0.5)
    assert _budget(st, pressure=0.75) == pytest.approx(CAP / 2, rel=0.01)
    assert _budget(st, pressure=1.2) == 0
    assert _budget(st, spinners=2, max_spinners=2) == 0  # a third concurrent spinner parks at once
    assert _budget(st, cap_ns=0) == 0


def test_cpu_pressure_reads_runnable_over_cpus_at_most_every_10ms(monkeypatch):
    calls = []

    def runnable():
        calls.append(1)
        return bs._H.ncpu  # every cpu busy
    monkeypatch.setattr(bs, "_read_runnable", runnable)
    assert bs.cpu_pressure(now=100.0) == pytest.approx(1.0)
    assert bs.cpu_pressure(now=100.005) == pytest.approx(1.0) and len(calls) == 1  # cached
    bs.cpu_pressure(now=100.02)
    assert len(calls) == 2
    assert bs._read_runnable.__name__ == "runnable"


def test_cpu_tier_cpus_are_counted_out_of_the_pressure(monkeypatch):
    n = bs._H.ncpu
    if n < 4:
        pytest.skip("needs >= 4 cpus")
    monkeypatch.setattr(bs, "_read_runnable", lambda: n // 2)
    monkeypatch.setattr(bs, "_reserved_n", lambda: n // 2)  # the CPU tier's spinning workers ARE the runnable half
    assert bs.cpu_pressure(now=200.0) == pytest.approx(0.0)
    monkeypatch.setattr(bs, "_read_runnable", lambda: n)
    assert bs.cpu_pressure(now=201.0) == pytest.approx(1.0)  # the other half is saturated too


def test_pressure_thresholds_from_env(monkeypatch):
    monkeypatch.setenv(bs.HYB_P_LO_ENV, "0.8")
    monkeypatch.setenv(bs.HYB_P_HI_ENV, "0.9")
    bs._reset_for_tests()
    monkeypatch.setattr(bs, "_read_runnable", lambda: int(bs._H.ncpu * 0.7))
    assert bs.begin_spin("p") == int(CAP)  # 0.7 < P_LO 0.8: the full budget


def test_real_loadavg_parses():
    monkeypatch_free = bs.__dict__["_read_runnable"]
    assert monkeypatch_free is not None
    with open("/proc/loadavg", "rb") as f:
        assert int(f.read().split()[3].split(b"/")[0]) >= 1


def test_begin_release_spin_hold_and_give_back_a_spinner_slot():
    b1, b2, b3 = bs.begin_spin("a"), bs.begin_spin("b"), bs.begin_spin("c")
    assert b1 > 0 and b2 > 0 and b3 == 0  # max 2 spinners
    bs.release_spin(b1)
    bs.end_spin("a", b1, 10 * US, True)  # learning only: no second release
    assert bs._H.spinners == 1
    assert bs.begin_spin("c") > 0
    assert bs._H.spinners == 2


def test_floor_only_site_holds_no_slot():
    st = bs._site("long")
    for _ in range(32):
        st.learn(5000 * US, CAP)
    b = bs.begin_spin("long")
    assert b == int(FLOOR) and bs._H.spinners == 0
    bs.release_spin(b)
    assert bs._H.spinners == 0


def test_env_knobs(monkeypatch):
    monkeypatch.setenv(bs.HYB_CAP_ENV, "40")
    monkeypatch.setenv(bs.HYB_SPINNERS_ENV, "1")
    bs._reset_for_tests()
    assert bs.begin_spin("x") == int(40 * US)
    assert bs.begin_spin("y") == 0
    monkeypatch.setenv(bs.HYB_ENV, "0")
    assert bs.begin_spin("z") == 0


# ---------------------------------------------------------------------------------------------------------------------
# wait_event / wait_stream
# ---------------------------------------------------------------------------------------------------------------------
class Ev:
    made = []

    def __init__(self, enable_timing=False, blocking=False, interprocess=False, ptr=0, done=False):
        self.blocking, self.cuda_event, self.done = blocking, ptr, done
        self.records, self.syncs, self.queries = [], 0, 0
        Ev.made.append(self)

    def record(self, stream=None):
        self.records.append(stream)
        if not self.cuda_event:
            self.cuda_event = 0xE0 + len(Ev.made)

    def query(self):
        self.queries += 1
        return self.done

    def synchronize(self):
        self.syncs += 1


class Stream:
    def __init__(self, n=1):
        self.device_index, self.cuda_stream, self.syncs = 0, n, 0

    def synchronize(self):
        self.syncs += 1


@pytest.fixture
def events(monkeypatch):
    Ev.made = []
    monkeypatch.setattr(torch.cuda, "Event", Ev)
    return Ev


def _native(monkeypatch, rc):
    seen = []

    def spin(ev, budget, out):
        seen.append((ev.cuda_event, budget))
        return rc
    monkeypatch.setattr(bs, "_native_spin", spin)
    return seen


def _bg(fn):
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("v", fn()), name="formhp-swap-stage")
    t.start()
    t.join()
    return out["v"]


def test_background_wait_done_inside_the_budget_never_parks(monkeypatch, events):
    seen = _native(monkeypatch, 0)
    s = Stream()
    assert _bg(lambda: bs.wait_stream(s, site="lane")) is True
    ev = events.made[0]
    assert ev.blocking is True and ev.records == [s]
    assert ev.syncs == 0 and s.syncs == 0  # spun to completion: no park, no stream spin
    assert seen and seen[0][1] == int(CAP)
    assert bs.STATS["spin_hits"] == 1 and bs.STATS["park_hits"] == 0
    assert bs._H.sites["lane"].spin_hits == 1


def test_wait_still_running_after_the_budget_parks_on_the_blocking_event(monkeypatch, events):
    _native(monkeypatch, 1)
    s = Stream()
    assert _bg(lambda: bs.wait_stream(s, site="lane")) is True
    assert events.made[0].syncs == 1 and s.syncs == 0
    assert bs.STATS["park_hits"] == 1 and bs.STATS["spin_hits"] == 0
    assert bs._H.spinners == 0  # the slot was given back


def test_cuda_error_in_the_spin_parks_so_synchronize_raises_it(monkeypatch, events):
    _native(monkeypatch, 700)
    ev = Ev(blocking=True, ptr=0x1)
    assert bs.wait_event(ev, "x") is False and ev.syncs == 1


def test_no_native_spin_falls_back_to_one_query_then_the_park(monkeypatch, events):
    _native(monkeypatch, -1)  # library / driver unavailable
    ev = Ev(blocking=True, ptr=0x1)
    assert bs.wait_event(ev, "x") is False
    assert ev.queries == 1 and ev.syncs == 1
    ev2 = Ev(blocking=True, ptr=0x2, done=True)
    assert bs.wait_event(ev2, "x") is True and ev2.syncs == 0  # already done: no park


def test_switch_off_parks_at_once_without_spinning(monkeypatch, events):
    seen = _native(monkeypatch, 0)
    monkeypatch.setenv(bs.HYB_ENV, "0")
    ev = Ev(blocking=True, ptr=0x1)
    bs.wait_event(ev, "x")
    assert seen == [] and ev.syncs == 1  # the 1027 behaviour: park


def test_full_pressure_parks_at_once(monkeypatch, events):
    seen = _native(monkeypatch, 0)
    monkeypatch.setattr(bs, "_read_runnable", lambda: 4 * bs._H.ncpu)
    ev = Ev(blocking=True, ptr=0x1)
    assert bs.wait_event(ev, "x") is False
    assert seen == [] and ev.syncs == 1


def test_host_main_thread_keeps_the_stream_synchronize(monkeypatch, events):
    seen = _native(monkeypatch, 0)
    s = Stream()
    assert bs.wait_stream(s) is False and s.syncs == 1 and events.made == [] and seen == []


def test_sites_default_to_the_caller_location(monkeypatch, events):
    _native(monkeypatch, 0)
    s = Stream()

    def lane_wait():
        return bs.wait_stream(s)
    _bg(lane_wait)
    assert any(k.startswith("lane_wait:") for k in bs._H.sites)


def test_minute_line_names_spin_and_park_per_site(monkeypatch, events, caplog):
    t = [1000.0]
    monkeypatch.setattr(bs, "_clock", lambda: t[0])
    bs._H.log_t = t[0]
    for rc in (0, 0, 1):
        _native(monkeypatch, rc)
        bs.wait_event(Ev(blocking=True, ptr=0x5), "stage")
    assert bs._maybe_log(now=t[0] + 30) is None
    with caplog.at_level(logging.INFO, logger=bs.logger.name):
        line = bs._maybe_log(now=t[0] + 61)
    assert line and line.startswith("FORMHP-HYBWAIT") and "mode=hybrid" in line
    assert "stage n=3 spin=2 park=1 mean_us=" in line
    assert line in caplog.text
    assert bs._maybe_log(now=t[0] + 62) is None  # once per minute
    bs.wait_event(Ev(blocking=True, ptr=0x5), "stage")
    line2 = bs._maybe_log(now=t[0] + 125)
    assert "stage n=1 " in line2  # the window was reset


# ---------------------------------------------------------------------------------------------------------------------
# the C++ spin over a fake libcuda
# ---------------------------------------------------------------------------------------------------------------------
FAKE_CUDA = r"""
#include <cstdint>
extern "C" {
static long n_q = 0;
// event value v: low 16 bits = polls answered NOT_READY before SUCCESS (0xffff = never); v >= 0x10000 -> error (v >> 16)
int cuEventQuery(void* ev) {
  uintptr_t v = (uintptr_t)ev;
  long k = __atomic_fetch_add(&n_q, 1, __ATOMIC_SEQ_CST);
  if (v >= 0x10000) return (int)(v >> 16);
  if ((v & 0xffff) == 0xffff) return 600;
  return k < (long)(v & 0xffff) ? 600 : 0;
}
void fake_reset() { n_q = 0; }
long fake_queries() { return n_q; }
}
"""


@pytest.fixture
def fake_cuda(tmp_path, monkeypatch):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not found")
    cpp = tmp_path / "fakecuda.cpp"
    cpp.write_text(FAKE_CUDA)
    so = tmp_path / "libfakecuda.so"
    subprocess.run([gxx, "-O1", "-shared", "-fPIC", str(cpp), "-o", str(so)], check=True)
    monkeypatch.setenv(bg.CUDA_LIB_ENV, str(so))
    monkeypatch.delenv(bg.ENV_HYBWAIT, raising=False)
    monkeypatch.setattr(bg, "_BROKEN", {})
    monkeypatch.setattr(bg, "_CUDA_BOUND", None)
    lib = ctypes.CDLL(str(so))
    lib.fake_queries.restype = ctypes.c_long
    lib.fake_reset()
    return lib


def test_cpp_spin_completes_inside_the_budget(fake_cuda):
    out = (ctypes.c_int64 * 2)()
    assert bg.event_spin_native(5, int(10e6), out) == 0  # NOT_READY 5x, then done
    assert fake_cuda.fake_queries() == 6 and out[0] == 6 and out[1] > 0


def test_cpp_spin_runs_out_and_says_park(fake_cuda):
    out = (ctypes.c_int64 * 2)()
    assert bg.event_spin_native(0xffff, int(50 * US), out) == 1
    assert out[1] >= 50 * US and out[1] < 50e6  # bounded: tens of us, not the event's life
    fake_cuda.fake_reset()
    assert bg.event_spin_native(0xffff, 0, out) == 1 and fake_cuda.fake_queries() == 1  # budget 0 = one query


def test_cpp_spin_error_and_unbound(fake_cuda, tmp_path, monkeypatch):
    assert bg.event_spin_native(700 << 16, int(10e6)) == bg.SPIN_ERR_BASE + 700
    # review #2: CUDA_ERROR_INVALID_VALUE (1) must not read as "budget ran out, park" (rc 1)
    assert bg.event_spin_native(1 << 16, int(10e6)) == bg.SPIN_ERR_BASE + 1
    assert bg.event_spin_native(0, int(10e6)) == -1  # no handle
    monkeypatch.setenv(bg.ENV_HYBWAIT, "0")
    assert bg.event_spin_native(5, int(10e6)) == -1  # switch off


def test_cpp_spin_unbindable_driver_is_named_once(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(bg.CUDA_LIB_ENV, str(tmp_path / "missing-libcuda.so"))
    monkeypatch.setattr(bg, "_BROKEN", {})
    monkeypatch.setattr(bg, "_CUDA_BOUND", None)
    with caplog.at_level(logging.WARNING):
        assert bg.event_spin_native(5, 1000) == -1
        assert bg.event_spin_native(5, 1000) == -1
    assert caplog.text.count("FORMHP-BG-CPP HYBWAIT OFF") == 1


def test_wait_event_end_to_end_through_the_cpp_spin(fake_cuda):
    ev = Ev(blocking=True, ptr=3)
    assert bs.wait_event(ev, "e2e") is True and ev.syncs == 0
    ev = Ev(blocking=True, ptr=0xffff)
    assert bs.wait_event(ev, "e2e") is False and ev.syncs == 1
    st = bs._H.sites["e2e"]
    assert (st.spin_hits, st.park_hits) == (1, 1)


# ---------------------------------------------------------------------------------------------------------------------
# the swap engine (CPU build) and the call sites
# ---------------------------------------------------------------------------------------------------------------------
def test_swap_engine_wait_spin_keeps_the_wait_contract():
    import numpy as np

    from flliper.srt.layers.moe import formhp_swap_engine as se

    try:
        L = se._load_lib("cpu")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"cpu engine not buildable here: {exc}")
    assert hasattr(L, "formhp_swap_wait_spin")
    err = ctypes.create_string_buffer(256)
    h = L.formhp_swap_open(-1, 1, err, 256)
    assert h, err.value
    try:
        src = np.arange(64, dtype=np.uint8)
        dst = np.zeros(64, dtype=np.uint8)
        ops = se._new_ops(1)
        ops[0] = (dst.ctypes.data, src.ctypes.data, 64, 1, 0, 0, se.COPY, 0)
        t = ctypes.c_int64(0)
        assert L.formhp_swap_submit(h, ops.ctypes.data, 1, 0, 0, ctypes.byref(t)) == 1
        out = (ctypes.c_int64 * 2)(7, 7)
        assert L.formhp_swap_wait_spin(h, t.value, 0, int(100 * US), out) == 1
        assert out[0] == 0 and out[1] >= 0  # CPU build: done when issued, nothing spun
        assert np.array_equal(dst, src)
        L.formhp_swap_release(h, t.value)
        assert L.formhp_swap_wait_spin(h, 99999, 0, 0, None) < 0  # unknown ticket: same error as formhp_swap_wait
    finally:
        L.formhp_swap_close(h)


def test_swap_engine_source_spins_before_the_blocking_synchronize():
    from flliper.srt.layers.moe import formhp_swap_engine as se

    src = open(os.path.join(se.CSRC_DIR, "formhp_swap_engine.cpp")).read()
    w0 = src.index("int formhp_swap_wait_spin(")  # the definition (formhp-engstage2-1028 forward-declares stream_after above it)
    body = src[w0:src.index("int formhp_swap_stream_after(", w0)]
    assert body.index("cudaEventQuery(j->done_ev)") < body.index("cudaEventSynchronize(j->done_ev);  // blocking-sync")
    assert "cpu_relax()" in body and "sched_yield(" not in body
    py = inspect.getsource(se)
    assert "formhp_swap_spin" in py and "begin_spin(" in py and "release_spin(" in py and "end_spin(" in py
    s0 = src.index("int formhp_swap_spin(")
    spin = src[s0:src.index("int formhp_swap_stream_after(", s0)]
    spin = spin[:spin.index("\n}\n")]
    # the pure spin never blocks: no synchronize, no condition variable
    assert "Synchronize" not in spin and "wait_issued" not in spin and "cv" not in spin


def test_ple_verify_wait_is_hybrid_where_it_was_blocking():
    from flliper.srt.models import qwen4_exp_ple_decode_pread as ple

    body = inspect.getsource(ple.finish_ple_verify_stage)
    assert "wait_event(" in body and "ple_verify" in body


def test_bg_cpp_source_spin_pauses_and_never_yields():
    src = open(bg.CSRC).read()
    body = src[src.index("int formhp_bg_event_spin("):]
    assert "__builtin_ia32_pause()" in body and "sched_yield" not in body and "nanosleep" not in body


# ---------------------------------------------------------------------------------------------------------------------
# review hybwait-1028: the spinner slot is the SPIN's, never the park's; error codes; build lock; affinity
# ---------------------------------------------------------------------------------------------------------------------
class ParkEv(Ev):
    """A blocking event whose park records how many spinner slots are held while it is parked."""

    def __init__(self, *a, raise_on_sync=None, **k):
        super().__init__(*a, **k)
        self.spinners_in_park = None
        self.raise_on_sync = raise_on_sync

    def synchronize(self):
        self.spinners_in_park = bs._H.spinners
        super().synchronize()
        if self.raise_on_sync is not None:
            raise self.raise_on_sync


def test_slot_is_free_while_parked(monkeypatch):
    _native(monkeypatch, 1)  # spin runs out -> park
    ev = ParkEv(blocking=True, ptr=0x1)
    bs.wait_event(ev, "lane")
    assert ev.syncs == 1 and ev.spinners_in_park == 0 and bs._H.spinners == 0


def test_slot_is_released_when_the_park_raises(monkeypatch):
    _native(monkeypatch, 1)
    ev = ParkEv(blocking=True, ptr=0x1, raise_on_sync=RuntimeError("illegal address"))
    with pytest.raises(RuntimeError):
        bs.wait_event(ev, "lane")
    assert bs._H.spinners == 0 and bs._H.sites["lane"].park_hits == 1


def test_slot_is_released_when_the_spin_raises(monkeypatch):
    def boom(ev, budget, out):
        raise RuntimeError("ctypes")
    monkeypatch.setattr(bs, "_native_spin", boom)
    with pytest.raises(RuntimeError):
        bs.wait_event(Ev(blocking=True, ptr=0x1), "lane")
    assert bs._H.spinners == 0


def test_two_parked_lane_waits_do_not_starve_a_short_critical_wait(monkeypatch):
    """The reviewer's probe: two lane waits parked at the same time; peer_commit still gets its full spin budget."""
    _native(monkeypatch, 1)
    parked, release = threading.Barrier(3), threading.Event()

    class Blocking(Ev):
        def synchronize(self):
            parked.wait(5)
            release.wait(5)

    ths = [threading.Thread(target=bs.wait_event, args=(Blocking(blocking=True, ptr=0x1), "lane")) for _ in range(2)]
    for t in ths:
        t.start()
    parked.wait(5)  # both lane waits are inside their park now
    try:
        assert bs._H.spinners == 0
        assert bs.begin_spin("peer_commit") == int(CAP)
    finally:
        release.set()
        for t in ths:
            t.join(5)


def test_swap_engine_wait_job_parks_without_a_slot(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_engine as se

    seen = {}

    class L:
        def formhp_swap_spin(self, h, t, budget, out):
            seen["spin_slots"] = bs._H.spinners
            seen["budget"] = budget
            return 0  # still running

        def formhp_swap_wait(self, h, t, timeout):
            seen["park_slots"] = bs._H.spinners
            return 1

    assert se._wait_job(L(), 1, 7, True) == 1
    assert seen == {"spin_slots": 1, "budget": int(CAP), "park_slots": 0}
    assert bs._H.spinners == 0 and bs._H.sites["swap_engine"].park_hits == 1

    class Hit(L):
        def formhp_swap_spin(self, h, t, budget, out):
            return 1

        def formhp_swap_wait(self, h, t, timeout):
            raise AssertionError("a spin hit must not park")

    assert se._wait_job(Hit(), 1, 8, True) == 1 and bs._H.sites["swap_engine"].spin_hits == 1

    class Old:  # a library built before the split: the plain wait
        def formhp_swap_wait(self, h, t, timeout):
            return 1

    assert se._wait_job(Old(), 1, 9, True) == 1


def test_swap_engine_cpu_spin_entry_point():
    import numpy as np

    from flliper.srt.layers.moe import formhp_swap_engine as se

    try:
        L = se._load_lib("cpu")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"cpu engine not buildable here: {exc}")
    assert hasattr(L, "formhp_swap_spin")
    err = ctypes.create_string_buffer(256)
    h = L.formhp_swap_open(-1, 1, err, 256)
    assert h, err.value
    try:
        src = np.arange(32, dtype=np.uint8)
        dst = np.zeros(32, dtype=np.uint8)
        ops = se._new_ops(1)
        ops[0] = (dst.ctypes.data, src.ctypes.data, 32, 1, 0, 0, se.COPY, 0)
        t = ctypes.c_int64(0)
        assert L.formhp_swap_submit(h, ops.ctypes.data, 1, 0, 0, ctypes.byref(t)) == 1
        out = (ctypes.c_int64 * 2)()
        assert L.formhp_swap_spin(h, t.value, int(50e6), out) == 1 and out[0] >= 1  # issued = done (CPU build)
        assert L.formhp_swap_wait(h, t.value, 0) == 1 and np.array_equal(dst, src)
        L.formhp_swap_release(h, t.value)
        assert L.formhp_swap_spin(h, 99999, 0, None) < 0  # unknown ticket
    finally:
        L.formhp_swap_close(h)


def test_bg_library_builds_once_under_concurrent_first_use(monkeypatch):
    calls = []
    gate = threading.Event()

    def slow_load():
        calls.append(1)
        gate.wait(0.2)
        return object()
    monkeypatch.setattr(bg, "_LIB", None)
    monkeypatch.setattr(bg, "_load", slow_load)
    got = []
    ths = [threading.Thread(target=lambda: got.append(bg.lib())) for _ in range(4)]
    for t in ths:
        t.start()
    gate.set()
    for t in ths:
        t.join(5)
    assert len(calls) == 1 and len(got) == 4 and len({id(x) for x in got}) == 1


def test_ncpu_is_the_process_affinity():
    assert bs._H.ncpu == len(os.sched_getaffinity(0))
