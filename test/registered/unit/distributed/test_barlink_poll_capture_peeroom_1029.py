# SPDX-License-Identifier: Apache-2.0
"""formhp-peeroom-1029 (Befund 2): the barlink watchdog's status copy never lands in another thread's CUDA-graph capture. CPU only.

formb190 (4cf36229e, boot_..._1029_114223) TP2 and formb188c (902af4c93, boot_..._1029_092730) TP2:
  Bar1AbortPollDisarmed: W113 the status copy raised AcceleratorError: CUDA error: operation not permitted on an event last
  recorded in a capturing stream
  FORMHP-MOE-LEAN capture-diag 1029 form ...: DIFFERS captured (... operation failed due to a previous error during capture)
Root: ``torch.cuda.Stream()`` hands out torch's pooled streams round robin (32 per device and priority); the poll took one at
arm time, the MOE-LEAN capture harness takes one per capture and per side join -- when the counter wraps onto the poll's stream
the poll's copy + event record go into the capture, the event synchronize raises cudaErrorCapturedEvent and the capture is
invalidated. The failed capture's private pool is never released (``CUDAGraph::reset`` releases only when ``capture_ended_``):
TP2 FORMHP-PEERGRAPH trim=reserved=660->660 vs 446->446 on every clean boot -- the ~214 MiB the first long prefill then lacked.

Pinned (one file, plain pytest, never -n):
  * the poll arms on a driver-made stream of its own (cuStreamCreate NON_BLOCKING -> ExternalStream), the pooled stream only as
    the named fall-back or with FLLIPER_BARLINK_POLL_PRIVATE_STREAM=0;
  * entering the capture exclusion WAITS for a poll pass already in flight (the docstring's promise the code did not keep), bounded;
  * the MOE-LEAN capture harness captures inside the exclusion.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import threading
import time
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.distributed.device_communicators import barlink_abort_gate as gate  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_BARLINK_POLL_PRIVATE_STREAM", raising=False)
    monkeypatch.delenv(gate.ENV_ENABLE, raising=False)
    gate.reset_for_test()
    gate.rearm_gate()
    yield
    gate.reset_for_test()
    gate.rearm_gate()


# ---------------------------------------------------------------------------------------------------------------------
# the exclusion waits for a pass in flight
# ---------------------------------------------------------------------------------------------------------------------
def test_a_capture_waits_for_the_poll_pass_already_in_flight():
    inside, release = threading.Event(), threading.Event()

    def slow_poll():
        inside.set()
        release.wait(5.0)
        return False

    gate.register(types.SimpleNamespace(poll_status_word=slow_poll))
    poller = threading.Thread(target=gate.poll_status_words)
    poller.start()
    assert inside.wait(5.0)
    entered = threading.Event()

    def capture():
        with gate.pause_polling():
            entered.set()

    cap = threading.Thread(target=capture)
    cap.start()
    time.sleep(0.2)
    assert not entered.is_set(), "the capture began while the watchdog's device read was still running"
    release.set()
    assert entered.wait(5.0)
    poller.join(5.0)
    cap.join(5.0)
    assert not gate.polling_paused()


def test_red_on_the_old_exclusion_a_pass_never_registered_itself():
    """Mutant guard (danger direction: a poll overlapping a capture again): the pass is counted while it runs."""
    seen = []

    def poll():
        seen.append(gate._poll_in_flight)
        return False

    gate.register(types.SimpleNamespace(poll_status_word=poll))
    gate.poll_status_words()
    assert seen == [1] and gate._poll_in_flight == 0


def test_a_pass_that_would_start_inside_the_exclusion_reads_nothing():
    polled = []
    gate.register(types.SimpleNamespace(poll_status_word=lambda: polled.append(1)))
    with gate.pause_polling():
        assert gate.poll_status_words() == 0
    assert polled == [] and gate._poll_in_flight == 0
    gate.poll_status_words()
    assert polled == [1]


def test_the_wait_is_bounded_and_named(monkeypatch, caplog):
    monkeypatch.setattr(gate, "PAUSE_WAIT_S", 0.05)
    with gate._capture_cv:
        gate._poll_in_flight += 1  # a pass that never leaves
    try:
        t0 = time.monotonic()
        with caplog.at_level("WARNING"):
            with gate.pause_polling():
                pass
        assert time.monotonic() - t0 < 2.0
        assert any("BARLINK-POLL-PAUSE" in r.getMessage() for r in caplog.records)
    finally:
        gate._leave_poll_pass()


def test_a_raising_pass_still_leaves_the_registry():
    def boom():
        raise RuntimeError("device gone")

    gate.register(types.SimpleNamespace(poll_status_word=boom))
    assert gate.poll_status_words() == 0
    assert gate._poll_in_flight == 0


# ---------------------------------------------------------------------------------------------------------------------
# the poll's own stream
# ---------------------------------------------------------------------------------------------------------------------
class _Lib:
    def __init__(self, rc=0, handle=0x7E1E00000000):
        self.rc, self.handle, self.flags = rc, handle, []

    def cuStreamCreate(self, ref, flags):  # noqa: N802
        self.flags.append(int(flags.value))
        if self.rc == 0:
            ref._obj.value = self.handle
        return self.rc


def test_the_private_stream_comes_from_the_driver_non_blocking(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    lib, made = _Lib(), []

    def external(ptr, device=None):
        made.append((ptr, device))
        return ("ext", ptr)

    s = gate.make_private_poll_stream(None, lib=lib, external=external)
    assert s == ("ext", lib.handle) and made == [(lib.handle, None)]
    assert lib.flags == [1]  # CU_STREAM_NON_BLOCKING: like the pooled streams, no implicit sync with the legacy stream


def test_a_driver_refusal_falls_back_by_name(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    with caplog.at_level("WARNING"):
        s = gate.make_private_poll_stream(None, lib=_Lib(rc=2), external=lambda *a, **k: "never")
    assert s is None
    assert any("BARLINK-POLL-STREAM" in r.getMessage() and "CUresult 2" in r.getMessage() for r in caplog.records)


def test_env_switch_default_on(monkeypatch):
    assert gate.poll_private_stream_enabled() is True
    monkeypatch.setenv("FLLIPER_BARLINK_POLL_PRIVATE_STREAM", "0")
    assert gate.poll_private_stream_enabled() is False


def _arm(monkeypatch, private):
    from flliper.srt.distributed.device_communicators.barlink_bar1 import BarlinkBar1Transport

    ctl = types.SimpleNamespace(is_cuda=True, dtype=torch.int32)
    stub = types.SimpleNamespace(_ctl_dev=ctl, device="cuda:0", group="world:0")
    pooled = []
    monkeypatch.setattr(gate, "abort_check_enabled", lambda: True)
    monkeypatch.setattr(gate, "make_private_poll_stream", lambda device: private)
    monkeypatch.setattr(gate, "make_poll_wait_event", lambda device: "event")
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: pooled.append(device) or "pooled")
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: "pinned")
    BarlinkBar1Transport._arm_abort_poll(stub)
    return stub, pooled


def test_the_poll_arms_on_its_private_stream(monkeypatch):
    stub, pooled = _arm(monkeypatch, "private")
    assert stub._abort_poll_stream == "private" and stub._abort_poll_private_stream is True and pooled == []
    assert stub._abort_poll_active is True


def test_without_a_private_stream_the_pooled_one_stays(monkeypatch):
    stub, pooled = _arm(monkeypatch, None)
    assert stub._abort_poll_stream == "pooled" and stub._abort_poll_private_stream is False and pooled == ["cuda:0"]


def test_switch_off_is_the_pooled_stream(monkeypatch):
    monkeypatch.setenv("FLLIPER_BARLINK_POLL_PRIVATE_STREAM", "0")
    stub, pooled = _arm(monkeypatch, "private")
    assert stub._abort_poll_stream == "pooled" and pooled == ["cuda:0"]


# ---------------------------------------------------------------------------------------------------------------------
# the MOE-LEAN capture harness captures inside the exclusion
# ---------------------------------------------------------------------------------------------------------------------
def test_the_lean_capture_harness_pauses_the_poll(monkeypatch):
    from flliper.srt.layers.moe import formhp_marlin_grouped as mg

    seen = []

    class _Graph:
        def capture_begin(self, pool=None, capture_error_mode=None):
            seen.append(("begin", gate.polling_paused(), capture_error_mode))

        def capture_end(self):
            seen.append(("end", gate.polling_paused()))

        def replay(self):
            pass

    class _Stream:
        def wait_stream(self, other):
            pass

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _Graph)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    h = object.__new__(mg._CudaCapture)
    h.device, h.pool, h.stream, h.graphs = "cuda:0", None, _Stream(), []
    _replay, out = h.capture(lambda: (seen.append(("fn", gate.polling_paused())), 7)[1])
    assert out == 7
    assert seen == [("begin", True, "thread_local"), ("fn", True), ("end", True)]
    assert not gate.polling_paused()
