# SPDX-License-Identifier: Apache-2.0
"""formhp-capgate-cover-1103 (boot 230ba ffc3cc0fe TP0): a bs1/narrow recording ended cudaErrorStreamCaptureInvalidated -- 48.4 ms under the capture gate
(5.7 ms on the retry), the INVALID line named nothing. The 230at signature again (formhp_capture_gate docstring): a foreign thread's capture-unsafe CUDA call.

What the gate did not cover: ``cudaHostAlloc`` (a pinned allocation on a cache miss of torch's host allocator: ``.pin_memory()`` sits in the hot paths of the
L2 arena pool / cache controller / PLE state / PFHYB / KV stream threads, ``torch.empty(..., pin_memory=True)`` in five more places) and the ctypes
``formhp_kvs_host_alloc``. Now: ``torch.Tensor.pin_memory`` is wrapped by ``install_foreign_guard``, ``pinned_empty`` is the gated ``torch.empty(pin_memory=True)``,
the INVALID line carries the held-off calls, the gate's cost counters and the threads that are WORKING right now (stack heads), and the CAPTURE-GATE line the
cost the gate puts on the foreign callers (calls, wait ms total / worst, the recorder's writer wait).

CPU only; the real CaptureGate and the real CxxTail failure path."""
from __future__ import annotations

import logging
import threading
import time
import types

import pytest
import torch

from flliper.srt import formhp_capture_gate as cg
from flliper.srt.speculative import formhp_round_record as rr


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(cg.ENV, raising=False)
    monkeypatch.setenv(cg.READER_ENV, "5")
    cg.reset_for_tests()
    yield
    cg.reset_for_tests()


class _Capture:
    def __init__(self):
        self.up, self.rel = threading.Event(), threading.Event()
        self.t = threading.Thread(target=self._run, name="decode-capture", daemon=True)

    def _run(self):
        with cg.CAPTURE_GATE.capture():
            self.up.set()
            self.rel.wait(10)

    def __enter__(self):
        self.t.start()
        assert self.up.wait(5)
        return self

    def __exit__(self, *a):
        self.rel.set()
        self.t.join(5)


def test_the_guard_wraps_pin_memory_and_a_foreign_pin_waits_out_the_capture():
    wrapped = cg.install_foreign_guard()
    assert "Tensor.pin_memory" in wrapped and getattr(torch.Tensor.pin_memory, "_formhp_capgate", False)
    done = {}

    def foreign():
        done["t0"] = time.monotonic()
        try:
            torch.zeros(4).pin_memory()       # CPU rig: torch refuses without CUDA -- the gate is what is tested, not the allocation
        except Exception:  # noqa: BLE001
            pass
        done["t1"] = time.monotonic()

    with _Capture() as cap:
        th = threading.Thread(target=foreign, name="l2-arena-writer", daemon=True)
        th.start()
        th.join(0.4)
        assert th.is_alive(), "Tensor.pin_memory ran beside the capture (a cudaHostAlloc there would have invalidated it)"
        (what, thread, _caller, _ms), = cg.CAPTURE_GATE.named()
        assert what == "Tensor.pin_memory" and thread == "l2-arena-writer"
        cap.rel.set()
        th.join(5)
    assert not th.is_alive()
    cg.uninstall_foreign_guard()
    assert not getattr(torch.Tensor.pin_memory, "_formhp_capgate", False)      # put back


def test_pinned_empty_is_the_gated_pinned_allocation(monkeypatch):
    calls = []
    real_empty = torch.empty

    def fake_empty(size, dtype=None, pin_memory=False, **kw):
        calls.append((size, dtype, pin_memory))
        return real_empty(size, dtype=dtype)

    monkeypatch.setattr(torch, "empty", fake_empty)
    out = {}
    with _Capture() as cap:
        th = threading.Thread(target=lambda: out.update(r=cg.pinned_empty((3,), torch.int32, "kvstream.extend_meta")), name="room-copy", daemon=True)
        th.start()
        th.join(0.3)
        assert th.is_alive() and not calls
        assert any("kvstream.extend_meta" in w for w, _t, _c, _ms in cg.CAPTURE_GATE.named())
        cap.rel.set()
        th.join(5)
    assert calls == [((3,), torch.int32, True)] and tuple(out["r"].shape) == (3,)
    with cg.CAPTURE_GATE.capture():                                             # the capturing thread passes through
        cg.pinned_empty((2,), torch.int32, "own")
    assert calls[-1] == ((2,), torch.int32, True)


def test_the_gate_counts_its_own_cost():
    g = cg.CAPTURE_GATE
    with g.foreign("a"):
        pass
    with _Capture() as cap:
        th = threading.Thread(target=lambda: g.foreign("b").__enter__() and None, daemon=True)
        ev = threading.Event()

        def waiter():
            with g.foreign("b"):
                ev.set()

        th = threading.Thread(target=waiter, daemon=True)
        th.start()
        time.sleep(0.12)
        cap.rel.set()
        th.join(5)
    assert ev.is_set()
    c = g.counters
    assert c["calls"] == 2 and c["waited_readers"] == 1 and c["wait_ms_total"] >= 100.0 and c["wait_ms_max"] >= 100.0
    assert c["writer_wait_ms_total"] >= 0.0 and c["holds"] == 1


def test_thread_heads_name_the_working_threads_and_count_the_parked_ones():
    stop = threading.Event()
    parked = threading.Event()

    def _busy_in_pinned_alloc():
        while not stop.is_set():
            time.sleep(0.0005)
            sum(range(200))

    t1 = threading.Thread(target=_busy_in_pinned_alloc, name="formhp-swap-lane_0", daemon=True)
    t2 = threading.Thread(target=lambda: parked.wait(10), name="idle-waiter", daemon=True)
    t1.start()
    t2.start()
    try:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            txt = cg.thread_heads()
            if "formhp-swap-lane_0@" in txt:
                break
            time.sleep(0.01)
        assert "formhp-swap-lane_0@" in txt and "_busy_in_pinned_alloc" in txt, txt
        assert "idle-waiter@" not in txt and "parked" in txt, txt
    finally:
        stop.set()
        parked.set()
    assert cg.thread_heads(skip_ident=t1.ident).count("formhp-swap-lane_0@") <= 1


def test_the_invalid_line_names_the_suspects(caplog, monkeypatch):
    """The first INVALID recording (no traced retry yet) carried only the hold time. Now: the held-off calls, the gate's counters and the working threads."""
    from flliper.srt.speculative import formhp_cxx_tail as ct

    monkeypatch.delenv("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_KEY_ISOLATION", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_INVALID_TRACE", raising=False)
    t = ct.CxxTail(types.SimpleNamespace(block_size=8))
    t.engine = types.SimpleNamespace(set_program=lambda *a: None)
    e = ct.Entry(key=(1, True, 256, True, None), pid=1, rec=object(), program=object(), outs=(1,))
    t.entries = {e.key: e}
    rec = rr.Recorder.__new__(rr.Recorder)
    rec.failed, rec.capture_error = "RuntimeError: #1006 ... fill_from", "AcceleratorError: x"
    rec.gate_hold_ms, rec.gate_wait_ms = 48.4, 0.0
    stop = threading.Event()
    th = threading.Thread(target=lambda: [time.sleep(0.0005) for _ in iter(stop.is_set, True)], name="l3-write-behind", daemon=True)
    th.start()
    try:
        with cg.CAPTURE_GATE.foreign("seed-call"):
            pass
        with caplog.at_level(logging.ERROR):
            t._record_failed(e, rec, RuntimeError("x"), retired=True, shared_retired=False)
    finally:
        stop.set()
    txt = caplog.text
    assert "SELFTEST INVALID" in txt and "48.4 ms under the capture gate" in txt
    assert "[gate: held off" in txt and "calls=1" in txt and "wait_ms_total=" in txt and "[threads working now:" in txt and "l3-write-behind@" in txt, txt
    assert "parked)" in txt


def test_the_capture_gate_line_carries_the_cost_counters(caplog):
    from flliper.srt.speculative import formhp_cxx_tail as ct

    rec = types.SimpleNamespace(gate_named=[("Tensor.pin_memory", "l2-arena-writer", "arena_pool.py:2929 f", 12.5)], gate_reader_s=None,
                                gate_note=lambda: "5.7 ms under the capture gate (writer wait 0.0 ms, reader bound default)")
    e = types.SimpleNamespace(key=(1, True, 256, True, None))
    with cg.CAPTURE_GATE.foreign("x"):
        pass
    with caplog.at_level(logging.WARNING):
        ct.CxxTail._emit_gate(rec, e)
    assert "CAPTURE-GATE" in caplog.text and "calls=1" in caplog.text and "wait_ms_total=" in caplog.text and "wait_ms_max=" in caplog.text \
        and "writer_wait_ms_total=" in caplog.text and "Tensor.pin_memory@l2-arena-writer" in caplog.text
