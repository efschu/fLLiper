# SPDX-License-Identifier: Apache-2.0
"""§52 (230dy, key bs6/narrow/sampling=selacc): the recording went INVALIDATED twice at the same place (after aten op #137
slice in seg 4, previous copy_), the traced retry in between PASSED, the key went stale (REARM), its next recording went INVALIDATED and
the spent retry killed it -- ~960 bs6 rounds on the Python stretch (DEFECT python_round reason=dead 956).

Pinned: a key that PASSED earns its traced retry back (bounded per key, FLLIPER_FORMHP_CXXLOOP_INVALID_RETRIES); two INVALIDs without a pass between
still kill it; the zc rewrite batch (side thread: RoomRamCopy.side_adopt) takes the capture gate's shared side and is named when a recording waits for
it; a reader nested in its own thread's reader passes through (no wait on a writer that waits for this very thread); the probe names the threads at
the moment it first sees the capture invalidated."""
from __future__ import annotations

import threading
import time
import types

import pytest

from flliper.srt import formhp_capture_gate as cgate
from flliper.srt.layers.moe import formhp_zc as zc
from flliper.srt.speculative import formhp_record_reads as rrd


@pytest.fixture(autouse=True)
def _fresh_gate(monkeypatch):
    monkeypatch.delenv(cgate.ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_INVALID_RETRIES", raising=False)
    cgate.reset_for_tests()
    yield
    cgate.reset_for_tests()


def _iso_tail(monkeypatch):
    from flliper.srt.speculative import formhp_cxx_tail as ct

    monkeypatch.delenv("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_KEY_ISOLATION", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_INVALID_TRACE", raising=False)
    t = ct.CxxTail(types.SimpleNamespace(block_size=8))
    t.engine = types.SimpleNamespace(set_program=lambda *a: None)
    return ct, t


def _pass(t, e):
    t._passed(e, types.SimpleNamespace(describe=lambda: "-"), types.SimpleNamespace(ops=[], describe=lambda: "-"), {}, [], [])


REC = types.SimpleNamespace(failed="RuntimeError: #1006 ... fill_from", capture_error="AcceleratorError: x")


def test_a_key_that_passed_earns_its_traced_retry_back(monkeypatch):
    ct, t = _iso_tail(monkeypatch)
    e = ct.Entry(key=(6, True, 256, True, "selacc"))
    t.entries = {e.key: e}
    t._record_failed(e, REC, RuntimeError("x"), retired=True, shared_retired=False)   # INVALID
    assert e.state == "warm" and e.trace_next and e.invalid_n == 1
    _pass(t, e)                                                                         # The traced retry PASSED
    assert e.state == "armed" and not e.trace_retry_used
    t._record_failed(e, REC, RuntimeError("x"), retired=True, shared_retired=False)   # Stale -> recorded again -> INVALID
    assert e.state == "warm" and e.trace_next and e.invalid_n == 2                     # before §52: dead
    assert t.record_failures == 0 and t.disabled is None


def test_two_invalids_without_a_pass_still_kill_and_the_bound_holds(monkeypatch):
    ct, t = _iso_tail(monkeypatch)
    e = ct.Entry(key=(6, True, 256, True, "selacc"))
    t.entries = {e.key: e}
    t._record_failed(e, REC, RuntimeError("x"), retired=True, shared_retired=False)
    t._record_failed(e, REC, RuntimeError("x"), retired=True, shared_retired=False)
    assert e.state == "dead" and t.record_failures == 1
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_INVALID_RETRIES", "2")
    e2 = ct.Entry(key=(5, True, 256, True, "selacc"))
    t.entries[e2.key] = e2
    for _ in range(2):
        t._record_failed(e2, REC, RuntimeError("x"), retired=True, shared_retired=False)
        assert e2.state == "warm"
        _pass(t, e2)
    t._record_failed(e2, REC, RuntimeError("x"), retired=True, shared_retired=False)   # the third: past the bound
    assert e2.state == "dead" and e2.invalid_n == 2
    assert ct.invalid_retries() == 2


def test_the_zc_batch_waits_out_a_recording_and_is_named():
    out = []
    zc.REWRITE_STATS.update(fills=0, fences=0, batches=0)

    @zc.batched
    def side_adopt():
        out.append(time.monotonic())

    held = threading.Event()
    release = threading.Event()

    def recording():
        cgate.CAPTURE_GATE.acquire_writer(timeout_s=1.0)
        held.set()
        release.wait(2.0)
        cgate.CAPTURE_GATE.release_writer()

    w = threading.Thread(target=recording)
    w.start()
    held.wait(2.0)
    th = threading.Thread(target=side_adopt)
    th.start()
    time.sleep(0.05)
    assert out == []                                                     # the side thread's batch does not run inside the recording
    t_rel = time.monotonic()
    release.set()
    th.join(2.0)
    w.join(2.0)
    assert out and out[0] >= t_rel
    assert "zc.batched:test_the_zc_batch_waits_out_a_recording_and_is_named.<locals>.side_adopt" in cgate.CAPTURE_GATE.describe_named()


def test_the_recording_thread_passes_its_own_batch():
    ran = []

    @zc.batched
    def commit():
        ran.append(1)

    cgate.CAPTURE_GATE.acquire_writer(timeout_s=1.0)
    try:
        commit()
    finally:
        cgate.CAPTURE_GATE.release_writer()
    assert ran == [1]


def test_a_nested_reader_passes_while_a_writer_waits_for_the_outer_one():
    inner_t = []
    entered = threading.Event()
    go = threading.Event()

    def side():
        with cgate.CAPTURE_GATE.foreign("outer"):
            entered.set()
            go.wait(2.0)
            t0 = time.monotonic()
            with cgate.CAPTURE_GATE.foreign("inner", max_wait_s=1.0):   # e.g. a gated pin inside the batch
                inner_t.append(time.monotonic() - t0)

    th = threading.Thread(target=side)
    th.start()
    entered.wait(2.0)
    got = []
    w = threading.Thread(target=lambda: got.append(cgate.CAPTURE_GATE.acquire_writer(timeout_s=1.5)))
    w.start()
    time.sleep(0.05)                                                     # the writer is now waiting for the outer reader
    go.set()
    th.join(3.0)
    w.join(3.0)
    assert inner_t and inner_t[0] < 0.2 and cgate.CAPTURE_GATE.counters["overrun"] == 0
    assert got == [True]
    cgate.CAPTURE_GATE.release_writer()


def test_the_probe_names_the_threads_at_detection(monkeypatch):
    log = rrd.ReadLog.__new__(rrd.ReadLog)
    log.n_ops, log.first_invalid, log._last_op, log._last_seg = 0, None, "copy_", 4
    log.probe = lambda: rrd.CAPTURE_INVALIDATED
    log.peek = lambda: "0 no error"
    log.seg_of = lambda: 4
    log.reads, log.index_ops = {}, {}
    log.names = types.SimpleNamespace(devices=("cuda",), label=lambda t: "x")
    monkeypatch.setattr(cgate, "thread_heads", lambda *a, **k: "formhp-round-side@formhp_zc.py:2012 _fence")
    log._note(types.SimpleNamespace(__name__="slice.Tensor"), (), {})
    assert "INVALIDATED after aten op #1 slice.Tensor (seg=4)" in log.first_invalid
    assert "threads at detection: formhp-round-side@formhp_zc.py:2012 _fence" in log.first_invalid
