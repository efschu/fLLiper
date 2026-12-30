# SPDX-License-Identifier: Apache-2.0
"""Package 2 fix (boot 230ba ffc3cc0fe TP0): a decode-graph recording ended ``cudaErrorStreamCaptureInvalidated`` (FORMHP-GRAPHPOOL capture failed at
capture_end, FORMHP-CXXLOOP SELFTEST INVALID key=bs1/.../narrow: #1006 SLOT SHAPE MISMATCH 'no pairwise mismatch found', invalid after aten op #136 slice.Tensor,
48.4 ms under the capture gate) while a prefill chunk's turn ran beside decode.

Package 2's instrument (copy_ahead, formhp_copy_ahead.py) touches the card on the PREFILL thread of rank 0 (a wavefront child thread can run windows): a pooled
cudaHostAlloc, the caching allocator's cudaMalloc for its counters, event waits. All of these are capture-UNSAFE when ANOTHER thread records a graph
(formhp_capture_gate: a foreign thread's capture-unsafe call invalidates a capture in every capture mode). Package 2 added NO thread and no other CUDA call
outside the scheduler thread; the instrument now runs every CUDA-touching step under ``formhp_capture_gate.foreign_cuda_gate`` so it can never be the foreign
call: outside a capture one uncontended lock, inside one it waits (bounded, named), on the capturing thread it passes through.

CPU only; the real CaptureGate; the real CopyAheadEstimate window chain."""

from __future__ import annotations

import os
import sys
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest

from flliper.srt import formhp_capture_gate as G
from flliper.srt.layers.moe import formhp_copy_ahead as CA
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

sys.path.insert(0, os.path.dirname(__file__))

import test_formhp_copyahead_1103 as CAT  # noqa: E402


@pytest.fixture(autouse=True)
def _gate(monkeypatch):
    G.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_CAPTURE_GATE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CAPTURE_GATE_READER_S", "5")
    yield
    G.reset_for_tests()


def _ca():
    ex = CAT.PS.arena(CAT.E_ROWS)
    cs = CAT._cs({0: ex, 1: ex})
    return CAT._ca(cs, favour=[4, 8, 6])


class _Capture:
    """A capture of another thread: holds the gate's WRITER side from its own thread until released."""

    def __init__(self):
        self.up, self.release = threading.Event(), threading.Event()
        self.t = threading.Thread(target=self._run, name="decode-capture", daemon=True)

    def _run(self):
        with G.CAPTURE_GATE.capture():
            self.up.set()
            self.release.wait(10)

    def __enter__(self):
        self.t.start()
        assert self.up.wait(5)
        return self

    def __exit__(self, *a):
        self.release.set()
        self.t.join(5)


def _in_thread(fn):
    out = {}

    def run():
        out["t0"] = time.monotonic()
        out["r"] = fn()
        out["t1"] = time.monotonic()

    th = threading.Thread(target=run, name="prefill-window", daemon=True)
    th.start()
    return th, out


def test_the_window_waits_out_a_capture_of_another_thread_and_is_named():
    """The invalidation case: a graph is recorded on one thread while a prefill window of the instrument runs on another. The window must not touch the card
    until the capture ended (begin_window and the event wait of end_window), and the gate names it."""
    ca = _ca()
    T = 64
    with _Capture() as cap:
        th, out = _in_thread(lambda: ca.begin_window(0, CAT._z(T), None, T, 2, 8, round_no=1))
        th.join(0.4)
        assert th.is_alive(), "begin_window ran beside the capture (it would have invalidated it)"
        assert G.CAPTURE_GATE.counters["waited_readers"] == 1
        assert any("copy_ahead.begin_window" in w for w, _t, _c, _ms in G.CAPTURE_GATE.named())
        cap.release.set()
        th.join(5)
    assert not th.is_alive() and out["r"] is False and ca._est is not None      # it completed afterwards, result as without the gate
    real = CAT.torch.tensor([[4, 8, 1]] * T)
    ca.begin_window(1, CAT._z(T), real, T, 2, 8, round_no=1)
    G.reset_for_tests()
    with _Capture() as cap:
        th, out = _in_thread(lambda: ca.end_window(1, 25.0))
        th.join(0.4)
        assert th.is_alive(), "end_window (event waits) ran beside the capture"
        assert any("copy_ahead.event_sync" in w for w, _t, _c, _ms in G.CAPTURE_GATE.named())
        cap.release.set()
        th.join(5)
    assert not th.is_alive() and ca.stats["evals"] == 1


def test_the_capturing_thread_itself_is_never_blocked():
    """The gate is reentrant on the capturing thread: an instrument call made BY the recording thread passes through (no deadlock, no GateBusy)."""
    ca = _ca()
    T = 64
    with G.CAPTURE_GATE.capture():
        t0 = time.monotonic()
        assert ca.begin_window(0, CAT._z(T), None, T, 2, 8, round_no=1) is False
        assert time.monotonic() - t0 < 1.0
    assert G.CAPTURE_GATE.counters["waited_readers"] == 0


def test_outside_a_capture_the_gate_costs_nothing_measurable():
    ca = _ca()
    T = 64
    for rnd in range(5):
        ca.begin_window(0, CAT._z(T), None, T, 2, 8, round_no=rnd)
        ca.begin_window(1, CAT._z(T), CAT.torch.tensor([[4, 8, 1]] * T), T, 2, 8, round_no=rnd)
        ca.end_window(1, 25.0)
    assert G.CAPTURE_GATE.counters["waited_readers"] == 0 and G.CAPTURE_GATE.counters["overrun"] == 0 and ca.stats["evals"] == 5


def test_a_recording_can_still_start_while_the_instrument_runs():
    """The window holds the SHARED side only for its own microseconds: a recording that asks for the writer right after gets it (no GateBusy)."""
    ca = _ca()
    T = 64
    ca.begin_window(0, CAT._z(T), None, T, 2, 8, round_no=1)
    assert G.CAPTURE_GATE.acquire_writer(0.5) is True
    G.CAPTURE_GATE.release_writer()
