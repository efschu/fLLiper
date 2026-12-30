"""formhp-pfwarm-1030: formb211 (16e34ba40) died three times at the first multi-request prefill (seq 0 chunk 0).

Root (logs 1030_225003 / 1030_230702, native py-spy of TP1 and TP2): lane P hung in ``cuLaunchKernel`` of ``fhpf_classify_kernel`` --
the FIRST launch of that kernel in the peer process, i.e. a lazy module load (CUDA_MODULE_LOADING=AUTO on the ranks, LAZY is the
driver default) that waits on a condition for the context to drain; lane D's main thread sat in ``pthread_rwlock_rdlock`` under
``cuMemcpyDtoHAsync`` (its ack-release read in the IDLE armed round). The armed layer-0 spin is released only by that very thread's
mirror word -- nobody could ever store it: the host's FormhpPeerDeadline after 10 s. CUDA Programming Guide, Lazy Loading,
"Concurrent execution": loading a kernel may require context synchronization; preload what runs concurrently.

Fix: (1) ``formhp_pf_warm`` loads (cudaFuncGetAttributes) and launches every kernel of libformhp_pf once, synchronized, before the
library is published and before a peer's first serving round (``warm_gate`` in ``serve_forever``); FORMHP-PF-WARM line;
Notaus FLLIPER_FORMHP_PF_WARM. (2) ``IdleSpinWatchdog``: a CUDA-free second releaser of the IDLE armed spin for every other first
launch (Triton cold loads, Marlin): soft IDLE into the mirror when the poll thread has not iterated for 1 s; a started round is
never touched. Notaus FLLIPER_FORMHP_PEER_IDLE_WATCHDOG.
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_peer_graph as pg
from flliper.srt import formhp_worker_forward as fwf
from flliper.srt.layers.moe import formhp_pfcpp as PC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="stage-a-test-cpu")

CSRC = os.path.join(os.path.dirname(PC.__file__), "formhp_csrc")


def _src(name: str) -> str:
    with open(os.path.join(CSRC, name)) as f:
        return f.read()


def _body(src: str, head: str) -> str:
    i = src.index(head)
    j = src.index("\n}\n", i)
    return src[i:j]


@pytest.fixture
def pc_state(monkeypatch):
    """A clean library registry for one test (the module keeps process-global state)."""
    for name in ("_LIBS", "_FAILED", "_DEVICE", "_WARMED", "_BUILDING"):
        monkeypatch.setattr(PC, name, {})
    monkeypatch.setattr(PC, "_GATE", {"closed": False, "who": ""})
    monkeypatch.setattr(PC, "_NAMED", set())
    monkeypatch.delenv("FLLIPER_FORMHP_PF_WARM", raising=False)
    monkeypatch.setattr(PC, "enabled", lambda: True)
    yield PC


class _Fn:
    """A ctypes-function stand-in: callable, with settable argtypes / restype."""

    def __init__(self, fn):
        self.fn = fn
        self.argtypes = None
        self.restype = None

    def __call__(self, *a):
        return self.fn(*a)


class _FakeLib:
    def __init__(self, kind="cuda", warm_rc=0, kernels=1, events=None):
        self.kind, self.warm_rc, self.kernels = kind, warm_rc, kernels
        self.events = events if events is not None else []
        self.warm_devices = []
        want = (PC.ABI_VERSION, ctypes.sizeof(PC.PfClassifyC), PC.PfClassifyC.n.offset, PC.PfClassifyC.flags.offset,
                ctypes.sizeof(PC.PfWaitC), ctypes.sizeof(PC.PfWaitOutC), ctypes.sizeof(PC.PfReadC), 1 if kind == "cuda" else 0,
                ctypes.sizeof(PC.PfPutC), ctypes.sizeof(PC.PfFlagC))

        def abi(buf, n):
            for i, v in enumerate(want):
                buf[i] = v
            return 10

        def warm(dev, out, n):
            self.warm_devices.append(dev)
            self.events.append(("warm", dev, "cuda" in PC._LIBS))
            out[0] = self.kernels
            out[1] = self.kernels if self.warm_rc == 0 else 0
            out[2] = self.kernels if self.warm_rc == 0 else 0
            out[3] = 1
            out[4] = 0 if self.warm_rc == 0 else 719
            out[5] = 123456
            return self.warm_rc

        self.formhp_pf_abi = _Fn(abi)
        self.formhp_pf_warm = _Fn(warm)
        for name in ("formhp_pf_classify", "formhp_pf_wait_u32", "formhp_pf_read", "formhp_pf_read_try", "formhp_pf_put",
                     "formhp_pf_stream_flag"):
            setattr(self, name, _Fn(lambda *a: 0))


def _load_fake(monkeypatch, lib):
    monkeypatch.setattr(PC, "build_library", lambda kind, force=False: f"/nonexistent/{kind}.so")
    monkeypatch.setattr(PC.ctypes, "CDLL", lambda path: lib)


# ---------------------------------------------------------------------------------------------------------------------
# (1) the warm table covers every kernel of the library, the warm loads AND launches each, the CPU build answers too
# ---------------------------------------------------------------------------------------------------------------------
def test_warm_table_lists_every_global_kernel_of_the_cuda_source():
    src = _src("formhp_pf.cu")
    kernels = set(re.findall(r"__global__\s+void\s+(\w+)\s*\(", src))
    assert kernels, "no __global__ found -- the parser is wrong"
    table = _body(src, "const WarmKernel kWarmKernels[] = {")
    rows = re.findall(r"\{\(const void\*\)\s*(\w+),\s*\"(\w+)\"\}", table)
    assert {fn for fn, _ in rows} == kernels  # a new kernel without a row is a lazy load inside a window again
    assert all(fn == name for fn, name in rows)


def test_warm_loads_launches_and_synchronizes_every_kernel_and_builds_the_put_ring():
    body = _body(_src("formhp_pf.cu"), "int formhp_pf_warm(")
    assert "cudaFuncGetAttributes(&fa, kWarmKernels[k].fn)" in body  # NVIDIA's documented preload for the runtime API
    for name in re.findall(r"__global__\s+void\s+(\w+)\s*\(", _src("formhp_pf.cu")):
        assert f"{name}<<<" in body  # ... and one real launch of each
    assert "cudaStreamSynchronize(s)" in body and "cudaStreamNonBlocking" in body
    assert "ring_for(dev, &r)" in body
    h = _src("formhp_pf_common.h")
    assert int(re.search(r"#define FORMHP_PF_ABI_VERSION (\d+)u", h).group(1)) == PC.ABI_VERSION == 7
    assert int(re.search(r"#define FORMHP_PF_WARM_WORDS (\d+)", h).group(1)) == PC.WARM_WORDS
    assert "int formhp_pf_warm(" in _src("formhp_pf_sim.cpp")


def test_cpu_library_answers_the_warm_entry_with_no_kernels():
    import shutil

    if shutil.which("make") is None or (shutil.which("g++") is None and shutil.which("c++") is None):
        pytest.skip("no host compiler")
    path = PC.build_library("cpu")
    L = ctypes.CDLL(path)
    L.formhp_pf_warm.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.c_int]
    L.formhp_pf_warm.restype = ctypes.c_int
    out = (ctypes.c_int64 * PC.WARM_WORDS)(*([7] * PC.WARM_WORDS))
    assert L.formhp_pf_warm(-1, out, PC.WARM_WORDS) == 0 and list(out) == [0] * PC.WARM_WORDS
    assert L.formhp_pf_warm(-1, out, PC.WARM_WORDS - 1) == 1001  # FORMHP_PF_EARG


def test_cuda_library_compiles_with_the_warm_entry():
    import shutil

    if not (os.path.exists("/usr/local/cuda/bin/nvcc") or shutil.which("nvcc")):
        pytest.skip("no nvcc")
    path = PC.build_library("cuda")
    L = ctypes.CDLL(path)  # loading needs no device: the static runtime touches the driver at its first API call only
    assert hasattr(L, "formhp_pf_warm")
    buf = (ctypes.c_uint64 * 10)()
    assert L.formhp_pf_abi(buf, 10) == 10 and buf[0] == 7


# ---------------------------------------------------------------------------------------------------------------------
# (1) the library is published only warm, on the rank's device; a late load after the gate is refused
# ---------------------------------------------------------------------------------------------------------------------
def test_cuda_library_is_warmed_on_the_rank_device_before_it_is_published(pc_state, monkeypatch, caplog):
    lib = _FakeLib()
    _load_fake(monkeypatch, lib)
    PC._DEVICE["cuda"] = 1
    with caplog.at_level(logging.INFO, logger=PC.logger.name):
        PC._load_inner("cuda")
    assert lib.warm_devices == [1]
    assert lib.events == [("warm", 1, False)]  # warmed while NOT yet published: no window can use it unwarmed
    assert PC._LIBS["cuda"] is lib and PC._WARMED[1]["loaded"] == 1
    line = [r.getMessage() for r in caplog.records if PC.WARM_MARK in r.getMessage()]
    assert line and "device=cuda:1 kernels=1/1 launched=1 ring=1" in line[0] and "FLLIPER_FORMHP_PF_WARM=0" in line[0]


def test_a_failed_warm_keeps_the_library_unpublished_and_names_it(pc_state, monkeypatch):
    lib = _FakeLib(warm_rc=1003 | (719 << 16))
    _load_fake(monkeypatch, lib)
    PC._load_inner("cuda")
    assert "cuda" not in PC._LIBS
    assert "warm-up refused" in PC._FAILED["cuda"] and "cuda error 719" in PC._FAILED["cuda"]


def test_cpu_library_is_published_without_a_warm(pc_state, monkeypatch):
    lib = _FakeLib(kind="cpu")
    _load_fake(monkeypatch, lib)
    PC._load_inner("cpu")
    assert PC._LIBS["cpu"] is lib and lib.warm_devices == []


def test_notaus_publishes_without_the_warm_and_says_so(pc_state, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_WARM", "0")
    lib = _FakeLib()
    _load_fake(monkeypatch, lib)
    with caplog.at_level(logging.WARNING, logger=PC.logger.name):
        PC._load_inner("cuda")
    assert PC._LIBS["cuda"] is lib and lib.warm_devices == []
    assert any("FORMHP-PF-WARM off" in r.getMessage() for r in caplog.records)


def test_gate_refuses_a_cuda_library_that_finishes_loading_after_serving_began(pc_state, monkeypatch):
    lib = _FakeLib()
    _load_fake(monkeypatch, lib)
    st = PC.warm_gate(torch.device("cuda", 0), who="peer rank 1")
    assert st["state"] == "absent" and PC._GATE["closed"]
    PC._load_inner("cuda")  # e.g. a background build that ends now, next to an armed spin
    assert "cuda" not in PC._LIBS and lib.warm_devices == []  # neither warmed nor published beside a spin
    assert "after serving began (peer rank 1)" in PC._FAILED["cuda"]


def test_gate_waits_for_a_building_library_and_warms_it_on_the_serving_device(pc_state, monkeypatch):
    lib = _FakeLib()
    _load_fake(monkeypatch, lib)
    go = threading.Event()

    def build():
        go.wait(5.0)
        PC._load_inner("cuda")

    th = threading.Thread(target=build, daemon=True)
    PC._BUILDING["cuda"] = th
    th.start()
    threading.Timer(0.05, go.set).start()
    st = PC.warm_gate(torch.device("cuda", 2), who="peer rank 2")
    assert st["state"] == "warm" and PC._LIBS["cuda"] is lib
    assert lib.warm_devices == [2]  # the gate's device (setdefault before the load) -- warmed once, not twice
    assert PC.warm_gate(torch.device("cuda", 2))["state"] == "warm" and lib.warm_devices == [2]


def test_gate_warms_a_library_loaded_for_another_device(pc_state, monkeypatch):
    lib = _FakeLib()
    _load_fake(monkeypatch, lib)
    PC._DEVICE["cuda"] = 0
    PC._load_inner("cuda")
    st = PC.warm_gate(torch.device("cuda", 1), who="peer rank 1")
    assert st["state"] == "warm" and lib.warm_devices == [0, 1]


# ---------------------------------------------------------------------------------------------------------------------
# (1) the peer calls the gate BEFORE lane P starts and before its first serving round (the first armed spin of serving)
# ---------------------------------------------------------------------------------------------------------------------
def _peer_stub(events, *, lanes: bool):
    rt = fwf.FormhpPeerRuntime.__new__(fwf.FormhpPeerRuntime)
    rt.pf_cpp = True
    rt.device = torch.device("cuda", 0)
    rt.exchange = SimpleNamespace(rank=1)
    rt.rounds_served = 0
    n = {"rounds": 0}

    def serve_round(stop=None):
        events.append("serve_round")
        n["rounds"] += 1
        return 7 if n["rounds"] < 2 else None

    rt.serve_round = serve_round
    if lanes:
        rt.lane = "D"
        rt.lanes = SimpleNamespace(start_p=lambda stop: events.append("start_p"), stop_p=lambda: events.append("stop_p"),
                                   p_error=None)
    else:
        rt.lane, rt.lanes = None, None
    return rt


@pytest.mark.parametrize("lanes", [True, False])
def test_serve_forever_runs_the_warm_gate_before_lane_p_and_the_first_round(monkeypatch, lanes):
    events = []
    monkeypatch.setattr(PC, "warm_gate", lambda device=None, who="": events.append(("gate", str(device), who)) or {})
    rt = _peer_stub(events, lanes=lanes)
    rt.serve_forever(lambda: False)
    assert events[0] == ("gate", "cuda:0", "peer rank 1")
    want = ["start_p", "serve_round", "serve_round", "stop_p"] if lanes else ["serve_round", "serve_round"]
    assert events[1:] == want


def test_serve_forever_skips_the_gate_when_the_cpp_path_is_off(monkeypatch):
    events = []
    monkeypatch.setattr(PC, "warm_gate", lambda device=None, who="": events.append("gate") or {})
    rt = _peer_stub(events, lanes=False)
    rt.pf_cpp = False
    rt.serve_forever(lambda: False)
    assert "gate" not in events


def test_engine_lets_an_operator_module_loading_reach_the_ranks():
    import inspect

    from flliper.srt.entrypoints import engine

    src = inspect.getsource(engine._set_envs_and_config)
    assert 'os.environ.setdefault("CUDA_MODULE_LOADING", "AUTO")' in src
    assert 'os.environ["CUDA_MODULE_LOADING"] = "AUTO"' not in src


# ---------------------------------------------------------------------------------------------------------------------
# (2) the CUDA-free idle watchdog
# ---------------------------------------------------------------------------------------------------------------------
class _Words:
    def __init__(self):
        self.mirror = (ctypes.c_uint64 * 1)()
        self.started = (ctypes.c_uint64 * 1)()
        self.mirror_ptr = ctypes.addressof(self.mirror)
        self.started_ptr = ctypes.addressof(self.started)


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _wd(words, clock, stuck_s=1.0):
    return pg.IdleSpinWatchdog(words.mirror_ptr, words.started_ptr, stuck_s=stuck_s, rank=1, clock=clock, start=False)


def test_watchdog_releases_a_stuck_idle_armed_round_with_the_soft_idle_word():
    w, clk = _Words(), _Clock()
    wd = _wd(w, clk)
    seq0 = pg.seq_of(41, 0, 48)
    wd.arm(41, seq0, 42)
    clk.t += 0.5
    assert wd.check() is False and w.mirror[0] == 0  # not stuck yet
    clk.t += 0.6
    assert wd.check() is True
    assert w.mirror[0] == pg.soft_word(pg.SOFT_IDLE, seq0) and wd.released_by == "watchdog" and wd.fired == 1
    assert wd.check() is False and wd.fired == 1  # once per round


def test_watchdog_never_releases_a_running_decode_round():
    """A started round (the device's started word = round + 1: layer 0 consumed the host's request) belongs to the device: even with
    a poll thread that has not iterated for far longer than stuck_s, nothing is written into the mirror."""
    w, clk = _Words(), _Clock()
    wd = _wd(w, clk)
    wd.arm(41, pg.seq_of(41, 0, 48), 42)
    w.started[0] = 42
    clk.t += 60.0
    assert wd.check() is False and w.mirror[0] == 0 and wd.fired == 0 and wd.released_by is None


def test_watchdog_thread_leaves_a_running_round_alone_and_releases_only_the_idle_one():
    w = _Words()
    wd = pg.IdleSpinWatchdog(w.mirror_ptr, w.started_ptr, stuck_s=0.05, rank=1)
    try:
        wd.arm(7, pg.seq_of(7, 0, 48), 8)
        w.started[0] = 8  # running decode round, poll thread "stuck"
        time.sleep(0.4)
        assert w.mirror[0] == 0 and wd.fired == 0
        wd.disarm()
        w.started[0] = 0
        seq0 = pg.seq_of(8, 0, 48)
        wd.arm(8, seq0, 9)  # idle armed round, poll thread stuck
        t0 = time.monotonic()
        while w.mirror[0] == 0 and time.monotonic() - t0 < 3.0:
            time.sleep(0.01)
        assert w.mirror[0] == pg.soft_word(pg.SOFT_IDLE, seq0) and wd.fired == 1
    finally:
        wd.close()


def test_watchdog_stays_quiet_while_the_poll_thread_beats():
    w = _Words()
    wd = pg.IdleSpinWatchdog(w.mirror_ptr, w.started_ptr, stuck_s=0.1, rank=1)
    try:
        wd.arm(3, pg.seq_of(3, 0, 48), 4)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.5:
            wd.beat_now()
            time.sleep(0.005)
        assert w.mirror[0] == 0 and wd.fired == 0
    finally:
        wd.close()


def test_poll_release_and_watchdog_release_never_both_happen():
    w, clk = _Words(), _Clock()
    wd = _wd(w, clk)
    seq0 = pg.seq_of(5, 0, 48)
    wd.arm(5, seq0, 6)
    assert wd.release(pg.soft_word(pg.SOFT_CTRL, seq0)) is True
    clk.t += 5.0
    assert wd.check() is False and w.mirror[0] == pg.soft_word(pg.SOFT_CTRL, seq0)
    wd.arm(6, pg.seq_of(6, 0, 48), 7)
    clk.t += 5.0
    assert wd.check() is True
    assert wd.release(pg.soft_word(pg.SOFT_CTRL, pg.seq_of(6, 0, 48))) is False  # the poll thread's later word does not overwrite
    assert w.mirror[0] == pg.soft_word(pg.SOFT_IDLE, pg.seq_of(6, 0, 48))


def test_watchdog_breaks_the_formb211_deadlock_in_the_real_wait_loop(monkeypatch):
    """Model of the death on ``_run_cpp_wait``: the idle armed round's poll thread blocks inside its ack read (the driver lock held by
    lane P's lazy load) until the spin leaves (= the mirror carries a word); the engine answers only once the spin left. Without a
    second releaser this never ends; with the watchdog the round ends as an idle release within ~stuck_s and the ack is NOT taken."""
    w = _Words()
    monkeypatch.setattr(pg, "idle_watchdog_s", lambda: 0.1)
    gr = pg.FormhpPeerGraphRuntime.__new__(pg.FormhpPeerGraphRuntime)
    gr.mirror = SimpleNamespace(ptr=w.mirror_ptr)
    gr.started_ptr = w.started_ptr
    gr.exchange = SimpleNamespace(rank=1)
    gr.clock_fn = time.monotonic
    gr.idle_release_s = 30.0  # the poll thread's own idle release is not what ends it here
    gr.deadline_s, gr.guard_s = 10.0, 25.0
    blocked = []

    def ack_stuck():
        blocked.append(1)
        while w.mirror[0] == 0:  # "pthread_rwlock_rdlock" until the context drains, i.e. until the spin left
            time.sleep(0.002)
        return True  # a record WAS due -- the watchdog's word came first, so no SOFT_CTRL and no ack-release mark

    gr._ack_release_due = ack_stuck

    class _Lp:
        def wait(self, period):
            time.sleep(period)
            return SimpleNamespace(status=0, rows=0) if w.mirror[0] != 0 else None

        def stats(self):
            return {}

    seq0 = pg.seq_of(9, 0, 48)
    wd = gr._idle_watchdog()
    try:
        wd.arm(9, seq0, 10)
        t0 = time.monotonic()
        gone, res = gr._run_cpp_wait(_Lp(), 9, t0, lambda: False, idle=True, wd=wd, live=None, host=0, seq0=seq0, want=10,
                                     period=0.002, next_check=t0)
        took = time.monotonic() - t0
    finally:
        wd.close()
    assert blocked and gone is None and res is not None and took < 3.0
    assert w.mirror[0] == pg.soft_word(pg.SOFT_IDLE, seq0) and wd.fired == 1
    assert not getattr(gr, "_ack_released", False)


def test_watchdog_off_switch(monkeypatch):
    monkeypatch.setattr(pg, "idle_watchdog_s", lambda: 0.0)
    gr = pg.FormhpPeerGraphRuntime.__new__(pg.FormhpPeerGraphRuntime)
    assert gr._idle_watchdog() is None
    w = _Words()
    gr.mirror = SimpleNamespace(ptr=w.mirror_ptr)
    assert gr._soft_release(None, 77) is True and w.mirror[0] == 77
