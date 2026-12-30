# SPDX-License-Identifier: Apache-2.0
"""formhp-blocksync-1027: Form B waits park the thread instead of spinning a core.

Nobody set a CUDA wait mode (no cudaSetDeviceFlags in the tree: Auto = spin), proc_cpu 320-427 ms per decode round.
1. a Form B PEER sets cudaDeviceScheduleBlockingSync on its card's primary context before the context exists
   (``formhp_blocking_sync.arm_peer_blocking_sync``, driver API mocked here: no GPU), switch
   FLLIPER_FORMHP_PEER_BLOCKING_SYNC default on, an active context is named and never fatal;
2. the swap / staging threads (host and peers) and every wait of a peer park on cudaEventBlockingSync events
   (``wait_stream`` / ``predrain``, switch FLLIPER_FORMHP_BG_BLOCKING_WAIT default on);
3. the host's (TP0) main thread keeps its spinning waits.
CPU only: torch.cuda.Event / streams are fakes.
"""

from __future__ import annotations

import ctypes
import inspect
import logging
import os
import sys
import threading

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_blocking_sync as bs  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

COREDUMP_BIT = 0x10  # some non-scheduling bit a driver / witness may have set: must survive


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    bs._reset_for_tests()
    for k in ("FLLIPER_FORMHP", "FLLIPER_FORMHP_PEER_DETACH", bs.PEER_ENV, bs.BG_ENV):
        monkeypatch.delenv(k, raising=False)
    yield
    bs._reset_for_tests()


class FakeDriver:
    def __init__(self, flags=0, active=0, rc=None):
        self.flags, self.active = flags, active
        self.rc = rc or {}
        self.calls = []

    def init(self):
        self.calls.append(("init",))
        return self.rc.get("init", 0)

    def device_get(self, ordinal):
        self.calls.append(("device_get", ordinal))
        return self.rc.get("device_get", 0), 100 + int(ordinal)

    def primary_state(self, dev):
        self.calls.append(("primary_state", dev))
        return self.rc.get("primary_state", 0), self.flags, self.active

    def primary_set_flags(self, dev, flags):
        self.calls.append(("primary_set_flags", dev, flags))
        rc = self.rc.get("set", 0)
        if rc == 0:
            self.flags = flags
        return rc


def _peer_env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")


# ---------------------------------------------------------------------------------------------------------------------
# 1. the peer's primary context flags
# ---------------------------------------------------------------------------------------------------------------------
def test_peer_gets_blocking_sync_before_its_context_exists_and_other_bits_survive(monkeypatch, caplog):
    _peer_env(monkeypatch)
    drv = FakeDriver(flags=COREDUMP_BIT | bs.CU_CTX_SCHED_SPIN, active=0)
    with caplog.at_level(logging.INFO):
        v = bs.arm_peer_blocking_sync(1, 2, driver=drv)
    assert v == "set"
    assert ("device_get", 2) in drv.calls  # the rank's own ordinal (torch's set_device(gpu_id))
    assert ("primary_set_flags", 102, COREDUMP_BIT | bs.CU_CTX_SCHED_BLOCKING_SYNC) in drv.calls
    assert bs.is_peer_process()
    assert "FORMHP-PEER-BLOCKSYNC set TP1 cuda:2" in caplog.text


def test_switch_defaults_on_and_off_leaves_the_driver_alone(monkeypatch, caplog):
    _peer_env(monkeypatch)
    assert bs.peer_switch_on() and bs.bg_switch_on()  # new feature: default ON
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_PEER_BLOCKING_SYNC.get() is True
    assert envs.FLLIPER_FORMHP_BG_BLOCKING_WAIT.get() is True
    monkeypatch.setenv(bs.PEER_ENV, "0")
    drv = FakeDriver()
    with caplog.at_level(logging.INFO):
        assert bs.arm_peer_blocking_sync(2, 1, driver=drv) == "off"
    assert drv.calls == []
    assert not bs.is_peer_process()
    assert "FORMHP-PEER-BLOCKSYNC off" in caplog.text


@pytest.mark.parametrize("env,tp_rank", [({}, 1), ({"FLLIPER_FORMHP": "1"}, 0),
                                         ({"FLLIPER_FORMHP": "1", "FLLIPER_FORMHP_PEER_DETACH": "0"}, 1)])
def test_host_and_non_formb_ranks_are_untouched(monkeypatch, env, tp_rank):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    drv = FakeDriver()
    assert bs.arm_peer_blocking_sync(tp_rank, 0, driver=drv) == "not_peer"
    assert drv.calls == []
    assert not bs.is_peer_process()


def test_active_context_is_named_and_not_fatal(monkeypatch, caplog):
    _peer_env(monkeypatch)
    drv = FakeDriver(flags=0, active=1)
    with caplog.at_level(logging.INFO):
        v = bs.arm_peer_blocking_sync(1, 0, driver=drv)
    assert v == "set_active"
    assert "FORMHP-PEER-BLOCKSYNC CONTEXT-ALREADY-ACTIVE TP1 cuda:0" in caplog.text
    assert bs.is_peer_process()  # the blocking waits still apply


@pytest.mark.parametrize("which", ["init", "device_get", "primary_state", "set"])
def test_driver_errors_never_raise(monkeypatch, caplog, which):
    _peer_env(monkeypatch)
    drv = FakeDriver(rc={which: 3})
    with caplog.at_level(logging.INFO):
        assert bs.arm_peer_blocking_sync(1, 0, driver=drv) == "failed"
    assert "FORMHP-PEER-BLOCKSYNC FAILED" in caplog.text
    assert bs.is_peer_process()


def test_missing_libcuda_never_raises(monkeypatch, caplog):
    _peer_env(monkeypatch)

    def boom(*a, **k):
        raise OSError("libcuda.so.1: cannot open shared object file")

    monkeypatch.setattr(bs.ctypes, "CDLL", boom)
    with caplog.at_level(logging.INFO):
        assert bs.arm_peer_blocking_sync(1, 0) == "failed"
    assert "libcuda.so.1" in caplog.text


def test_report_reads_the_flags_back(monkeypatch, caplog):
    _peer_env(monkeypatch)
    drv = FakeDriver(flags=0, active=0)
    bs.arm_peer_blocking_sync(2, 1, driver=drv)
    drv.active = 1
    with caplog.at_level(logging.INFO):
        assert bs.report_peer_blocking_sync(driver=drv) == "verified"
    assert "FORMHP-PEER-BLOCKSYNC verified TP2 cuda:1" in caplog.text
    drv.flags = bs.CU_CTX_SCHED_SPIN
    assert bs.report_peer_blocking_sync(driver=drv) == "not_in_effect"
    bs._reset_for_tests()
    assert bs.report_peer_blocking_sync(driver=drv) is None  # not a peer: no line


class _FakeLib:
    """ctypes-level mock of libcuda.so.1 (the arguments arrive as byref() / c_* objects)."""

    def __init__(self, flags=0, active=0, v2=True):
        self.flags, self.active, self.set_calls = flags, active, []
        if v2:
            self.cuDevicePrimaryCtxSetFlags_v2 = self._set

    def cuInit(self, f):
        assert isinstance(f, ctypes.c_uint) and f.value == 0
        return 0

    def cuDeviceGet(self, ref, ordinal):
        ref._obj.value = 7 + ordinal.value
        return 0

    def cuDevicePrimaryCtxGetState(self, dev, fref, aref):
        fref._obj.value = self.flags
        aref._obj.value = self.active
        return 0

    def _set(self, dev, flags):
        self.set_calls.append((dev.value, flags.value))
        return 0

    def cuDevicePrimaryCtxSetFlags(self, dev, flags):
        self.set_calls.append(("v1", dev.value, flags.value))
        return 0


def test_libcuda_wrapper_prefers_the_v2_entry(monkeypatch):
    _peer_env(monkeypatch)
    lib = _FakeLib(flags=COREDUMP_BIT)
    assert bs.arm_peer_blocking_sync(1, 1, driver=bs.LibCuda(lib)) == "set"
    assert lib.set_calls == [(8, COREDUMP_BIT | bs.CU_CTX_SCHED_BLOCKING_SYNC)]
    lib1 = _FakeLib(v2=False)
    assert bs.LibCuda(lib1).primary_set_flags(3, 4) == 0
    assert lib1.set_calls == [("v1", 3, 4)]


def test_run_scheduler_process_arms_first_and_reports_after_the_scheduler():
    from flliper.srt.managers import scheduler as sched

    src = inspect.getsource(sched.run_scheduler_process)
    i_arm = src.index("arm_peer_blocking_sync(tp_rank, gpu_id")
    for later in ("_pdflip_arm_dc_snapshot_history()", "configure_scheduler_process(", "Scheduler(\n"):
        assert i_arm < src.index(later), later
    assert src.index("_cudacore.driver_report(") < src.index("report_peer_blocking_sync(") < src.index(
        "detach_after_scheduler_init(scheduler)")


# ---------------------------------------------------------------------------------------------------------------------
# 2./3. which thread waits how
# ---------------------------------------------------------------------------------------------------------------------
class FakeEvent:
    made = []

    def __init__(self, blocking=False, **_):
        self.blocking = blocking
        self.records, self.syncs = [], 0
        FakeEvent.made.append(self)

    def record(self, stream=None):
        self.records.append(stream)

    def synchronize(self):
        self.syncs += 1


class FakeStream:
    def __init__(self, n=1):
        self.device_index, self.cuda_stream, self.syncs = 0, n, 0

    def synchronize(self):
        self.syncs += 1


@pytest.fixture
def fake_events(monkeypatch):
    FakeEvent.made = []
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    return FakeEvent


def _in_thread(fn):
    out = {}

    def run():
        out["v"] = fn()

    t = threading.Thread(target=run, name="formhp-swap-stage")
    t.start()
    t.join()
    return out["v"]


def test_host_main_thread_keeps_the_spinning_sync(fake_events):
    s = FakeStream()
    assert not bs.blocking_wanted()
    assert bs.wait_stream(s) is False
    assert s.syncs == 1 and fake_events.made == []
    assert bs.predrain(torch.device("cuda", 0)) is False  # no-op: the implicit sync stays as it was


def test_background_thread_parks_on_a_reused_blocking_event(fake_events):
    s = FakeStream()

    def two_waits():
        return bs.wait_stream(s), bs.wait_stream(s)

    assert _in_thread(two_waits) == (True, True)
    assert s.syncs == 0
    assert len(fake_events.made) == 1 and fake_events.made[0].blocking is True  # one event per thread and stream
    assert fake_events.made[0].records == [s, s] and fake_events.made[0].syncs == 2


def test_bg_switch_off_restores_the_spin(monkeypatch, fake_events):
    monkeypatch.setenv(bs.BG_ENV, "0")
    s = FakeStream()
    assert _in_thread(lambda: bs.wait_stream(s)) is False
    assert s.syncs == 1 and fake_events.made == []


def test_peer_main_thread_parks_too(monkeypatch, fake_events):
    _peer_env(monkeypatch)
    bs.arm_peer_blocking_sync(1, 0, driver=FakeDriver())
    s = FakeStream()
    assert bs.blocking_wanted()
    assert bs.wait_stream(s) is True and s.syncs == 0


def test_event_failure_degrades_to_the_stream_sync(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no CUDA")

    monkeypatch.setattr(torch.cuda, "Event", boom)
    s = FakeStream()
    assert _in_thread(lambda: bs.wait_stream(s)) is False
    assert s.syncs == 1 and bs.STATS["event_failed"] == 1


def test_predrain_off_the_main_thread_drains_the_current_stream(monkeypatch, fake_events):
    s = FakeStream(5)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: s)
    assert _in_thread(lambda: bs.predrain(torch.device("cuda", 0))) is True
    assert fake_events.made[0].records == [s] and s.syncs == 0
    assert _in_thread(lambda: bs.predrain(torch.device("cpu"))) is False  # no CUDA device: nothing to drain
    # forced (the idle tick: main thread, no decode to protect)
    assert bs.predrain(torch.device("cuda", 0), blocking=True) is True


def test_h2d_small_cpu_is_a_plain_copy():
    t = torch.arange(4)
    out = bs.h2d_small(t, torch.device("cpu"))
    assert torch.equal(out, t)


# ---------------------------------------------------------------------------------------------------------------------
# the cascade's waits go through the helper
# ---------------------------------------------------------------------------------------------------------------------
def test_cascade_sync_goes_through_wait_stream(monkeypatch, fake_events):
    s = FakeStream(9)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: s)
    sc._sync(torch.device("cuda", 0))  # main thread: the stream synchronize, unchanged
    assert s.syncs == 1 and fake_events.made == []
    _in_thread(lambda: sc._sync(torch.device("cuda", 0)))  # the staging thread: a blocking event
    assert s.syncs == 1 and fake_events.made[0].blocking and fake_events.made[0].records == [s]
    sc._sync(torch.device("cpu"))  # a CPU device: nothing


def test_cascade_has_no_bare_stream_synchronize_left_on_the_background_paths():
    src = inspect.getsource(sc)
    for name in ("PeerSwapData._worker", "CascadeSwapDriver._worker", "CascadeSwapDriver._lane_run_inner"):  # decodelanes-1028 (b68c6fb6b) split _lane_run: the wrapper only books CPU, the body is _inner
        cls, meth = name.split(".")
        body = inspect.getsource(getattr(getattr(sc, cls), meth))
        assert ".synchronize()" not in body, name
        assert "_bs.wait_stream(" in body, name
    assert "torch.cuda.current_stream(dev).synchronize()" not in inspect.getsource(sc._sync)
    assert src.count("_bs.h2d_small(") >= 8
