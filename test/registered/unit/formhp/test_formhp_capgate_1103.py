# SPDX-License-Identifier: Apache-2.0
"""formhp-capgate-1103: a CXXLOOP recording is never shared with a foreign thread's capture-unsafe CUDA call (230at / 1102_145213:
bs1/narrow ended cudaErrorStreamCaptureInvalidated between two host-only aten ops; a foreign torch.cuda.synchronize invalidates a capture in every
capture mode -- measured on the 3080, htsglang 4b81d4f148).

Pinned (CPU): the gate (foreign calls wait out a capture and are named; writer preference; bounded reader wait; GateBusy), the guard wraps the entry
points by attribute, the Recorder holds the writer side from before its first capture_begin to after its join (RED with the gate off: the hammer
thread's calls land inside the capture window), a busy gate defers the recording before any CUDA call, and the InvalidTrace names an own call, a
finalizer of a gc pass, and a foreign flip."""
from __future__ import annotations

import contextlib
import gc
import threading
import time
import types

import pytest
import torch

from flliper.srt import formhp_capture_gate as cgate
from flliper.srt.speculative import formhp_record_reads as rrd
from flliper.srt.speculative import formhp_round_record as rr


@pytest.fixture(autouse=True)
def _fresh_gate(monkeypatch):
    monkeypatch.delenv(cgate.ENV, raising=False)
    cgate.reset_for_tests()
    yield
    cgate.reset_for_tests()


# --------------------------------------------------------------------------------------------------------------------- the gate itself
def test_a_foreign_call_waits_out_the_capture_and_is_named():
    g = cgate.CAPTURE_GATE
    order = []
    g.acquire_writer()

    def foreign():
        with g.foreign("torch.cuda.synchronize"):
            order.append("foreign")

    th = threading.Thread(target=foreign, name="formhp-swap-stage")
    th.start()
    time.sleep(0.05)
    order.append("capture-end")
    g.release_writer()
    th.join(2)
    assert order == ["capture-end", "foreign"]
    (what, thread, caller, ms), = g.named()
    assert what == "torch.cuda.synchronize" and thread == "formhp-swap-stage" and caller.endswith(" foreign") and ms >= 30


def test_the_capturing_thread_passes_its_own_calls_and_the_writer_is_reentrant():
    g = cgate.CAPTURE_GATE
    with g.capture():
        with g.capture():                     # the anchor capture inside a recording
            with g.foreign("own"):            # never a deadlock on ourselves
                pass
        assert g.held_by_me()
    assert not g.held_by_me() and g.named() == []


def test_the_gate_prefers_the_capture_over_a_tight_reader_loop():
    g = cgate.CAPTURE_GATE
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            with g.foreign("r"):
                time.sleep(0.001)

    ths = [threading.Thread(target=reader, daemon=True) for _ in range(4)]
    for t in ths:
        t.start()
    time.sleep(0.02)
    t0 = time.monotonic()
    with g.capture(timeout_s=2.0):
        pass
    stop.set()
    for t in ths:
        t.join(2)
    assert time.monotonic() - t0 < 1.0


def test_a_reader_waits_bounded_and_a_writer_that_cannot_drain_is_busy(monkeypatch):
    g = cgate.CAPTURE_GATE
    g.acquire_writer()
    took = []

    def late():
        t0 = time.monotonic()
        with g.foreign("late", max_wait_s=0.05):   # liveness: the call proceeds after its bound, counted
            took.append(time.monotonic() - t0)

    th = threading.Thread(target=late)
    th.start()
    th.join(2)
    assert took and 0.04 <= took[0] < 1.0 and g.counters["overrun"] == 1
    assert "OVERRUN" in g.named()[0][0]
    g.release_writer()
    inside, leave = threading.Event(), threading.Event()

    def long_reader():
        with g.foreign("long"):
            inside.set()
            leave.wait(2)

    th = threading.Thread(target=long_reader)
    th.start()
    inside.wait(2)
    with pytest.raises(cgate.GateBusy):
        g.acquire_writer(timeout_s=0.05)
    assert not g.held_by_me()
    leave.set()
    th.join(2)


def test_the_guard_wraps_the_entry_points_by_attribute(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: calls.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a, **k: calls.append("empty"))
    rt = types.SimpleNamespace(cudaHostRegister=lambda *a: calls.append("reg") or 0, cudaHostUnregister=lambda *a: calls.append("unreg") or 0)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: rt)
    got = cgate.install_foreign_guard()
    assert set(got) == {"torch.cuda.synchronize", "torch.cuda.empty_cache", "cudaHostRegister", "cudaHostUnregister", "Tensor.pin_memory", "torch.cuda.mem_get_info"}   # formhp-capgate-cover-1103: + pin_memory; formhp-capgate-1110: + mem_get_info
    assert cgate.install_foreign_guard() == got                   # once per process
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.cudart().cudaHostRegister(0, 4096, 1)
    torch.cuda.cudart().cudaHostUnregister(0)
    assert calls == ["sync", "empty", "reg", "unreg"]           # outside a capture: the call as before


def test_what_waits_for_an_empty_card_sees_to_the_word_the_card_waits_for_first(monkeypatch):
    """A kernel on the card waits for a word of the thread that makes the call: it is there before the call. Another thread's call waits for a moment without one, no longer than its time, and is made then;
    ``synchronize`` holds nobody back, so another thread's is made at once. What does not wait for the card asks nobody."""
    from flliper.srt import formhp_blocking_sync as BS

    calls, open_ = [], [True]
    for name in ("synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, n=name, **k: calls.append((n, open_[0])))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: calls.append(("info", open_[0])))
    rt = types.SimpleNamespace(cudaHostRegister=lambda *a: calls.append(("reg", open_[0])), cudaHostUnregister=lambda *a: calls.append(("unreg", open_[0])))
    monkeypatch.setattr(torch.cuda, "cudart", lambda: rt)
    monkeypatch.setattr(BS, "OWED_WAIT_S", 0.05)
    cgate.install_foreign_guard()
    drains, others = (torch.cuda.synchronize, torch.cuda.empty_cache, lambda: rt.cudaHostUnregister(0)), (torch.cuda.mem_get_info, lambda: rt.cudaHostRegister(0, 1, 0))

    def elsewhere(fn):
        t = threading.Thread(target=fn)
        t.start(), t.join(5)

    BS.owe(lambda: (open_.__setitem__(0, False), True)[1], lambda: open_[0])
    try:
        for fn in drains:
            open_[0] = True
            fn()
        for fn in others:
            open_[0] = True
            fn()
        assert calls == [("synchronize", False), ("empty_cache", False), ("unreg", False), ("info", True), ("reg", True)]
        del calls[:]
        for fn, least in zip(drains, (0.0, 0.05, 0.05)):
            t0 = time.perf_counter()
            elsewhere(fn)
            assert time.perf_counter() - t0 >= least
        assert calls == [("synchronize", True), ("empty_cache", True), ("unreg", True)]
        monkeypatch.setattr(BS, "OWED_WAIT_S", 5.0)
        threading.Timer(0.05, lambda: open_.__setitem__(0, False)).start()
        t0 = time.perf_counter()
        elsewhere(torch.cuda.empty_cache)
        assert calls[-1] == ("empty_cache", False) and time.perf_counter() - t0 < 2.0
    finally:
        BS.owe(None)


def test_the_switch_off_wraps_nothing(monkeypatch):
    monkeypatch.setenv(cgate.ENV, "0")
    assert cgate.install_foreign_guard() == ()


# --------------------------------------------------------------------------------------------------------------------- the recorder holds it
class _Stream:
    device = torch.device("cpu")
    cuda_stream = 0

    def wait_stream(self, other):
        return None


def _recorder_world(monkeypatch, window, hold_s=0.08):
    """A Recorder whose CUDA calls are CPU fakes; ``window`` is set between a segment's capture_begin and capture_end (the driver's
    'stream capturing' window)."""
    from flliper.srt.layers.attention.formhp_commit_graph import _TorchGraph

    class G:
        def capture_begin(self, pool=None, capture_error_mode=None):
            window["owner"] = threading.get_ident()
            window["open"].set()

        def capture_end(self):
            time.sleep(hold_s)               # the recording's milliseconds of host Python, inside the capture
            window["open"].clear()
            window["captures"] += 1

        def raw_cuda_graph_exec(self):
            return 1

    side = _Stream()
    monkeypatch.setattr(_TorchGraph, "_streams", {0: side})
    monkeypatch.setattr(_TorchGraph, "_pool_for", staticmethod(lambda dev, s: (0, 1)))
    monkeypatch.setattr(rr, "own_pool_on", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _Stream())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", G)


def _hammered_recording(monkeypatch):
    window = {"open": threading.Event(), "owner": None, "captures": 0}
    _recorder_world(monkeypatch, window)
    violations, calls = [], [0]

    def unsafe(*_a, **_k):
        calls[0] += 1
        if window["open"].is_set() and threading.get_ident() != window["owner"]:
            violations.append("device_sync")   # on CUDA: the capture is invalidated, the foreign thread raises

    monkeypatch.setattr(torch.cuda, "synchronize", unsafe)
    stop = threading.Event()

    def hammer():
        while not stop.is_set():
            torch.cuda.synchronize()          # attribute lookup at call time, as the serving threads do
            time.sleep(0.0005)

    th = threading.Thread(target=hammer, name="formhp-kv-fill", daemon=True)
    th.start()
    time.sleep(0.01)
    rec = rr.Recorder("tail", round_no=0, ring=8, device=torch.device("cpu"))
    try:
        with rec:
            pass
    finally:
        stop.set()
        th.join(2)
    return rec, window, violations, calls[0]


def test_a_foreign_device_sync_never_lands_inside_a_recording(monkeypatch):
    """GREEN with the fix: the recording holds the gate's writer side, the hammer's calls wait the capture out (and are named)."""
    rec, window, violations, calls = _hammered_recording(monkeypatch)
    assert calls > 0 and window["captures"] == 1
    assert violations == [], f"{len(violations)} foreign device syncs inside the capture window"
    assert any(w == "torch.cuda.synchronize" and t == "formhp-kv-fill" for w, t, _c, _ms in rec.gate_named)
    assert not cgate.CAPTURE_GATE.held_by_me()


def test_red_without_the_gate_the_hammer_lands_inside_the_capture(monkeypatch):
    """The same world with FLLIPER_FORMHP_CAPTURE_GATE=0 is the state of 5d5ab8d59: the foreign calls run inside the capture window."""
    monkeypatch.setenv(cgate.ENV, "0")
    _rec, window, violations, calls = _hammered_recording(monkeypatch)
    assert calls > 0 and window["captures"] == 1 and violations


def test_a_busy_gate_defers_the_recording_before_any_cuda_call(monkeypatch):
    window = {"open": threading.Event(), "owner": None, "captures": 0}
    _recorder_world(monkeypatch, window)
    monkeypatch.setenv(cgate.WRITER_ENV, "0.05")
    inside, leave = threading.Event(), threading.Event()

    def long_reader():
        with cgate.foreign_cuda_gate("ctypes cuCtxSynchronize"):
            inside.set()
            leave.wait(2)

    th = threading.Thread(target=long_reader)
    th.start()
    inside.wait(2)
    rec = rr.Recorder("tail", round_no=0, ring=8, device=torch.device("cpu"))
    try:
        with pytest.raises(rr.RecordDeferred, match="capture gate busy"):
            rec.__enter__()
    finally:
        leave.set()
        th.join(2)
    assert window["captures"] == 0 and not window["open"].is_set() and rr.active() is None
    assert not cgate.CAPTURE_GATE.held_by_me()


def test_a_stretch_exception_still_releases_the_gate(monkeypatch):
    window = {"open": threading.Event(), "owner": None, "captures": 0}
    _recorder_world(monkeypatch, window, hold_s=0.0)
    rec = rr.Recorder("tail", round_no=0, ring=8, device=torch.device("cpu"))
    with pytest.raises(ValueError):
        with rec:
            raise ValueError("stretch")
    assert not cgate.CAPTURE_GATE.held_by_me() and rr.active() is None


# --------------------------------------------------------------------------------------------------------------------- the invalid trace
class _Flip:
    """A probe that reads ACTIVE until something lands in ``box`` (a C call can flip it: ``box.append``, like a ctypes driver call)."""

    def __init__(self):
        self.box = []

    def __call__(self):
        return rrd.CAPTURE_INVALIDATED if self.box else rrd.CAPTURE_ACTIVE

    def flip(self):
        self.box.append(1)


def _bad_driver_call(p):
    p.box.append(1)   # a C call (stands for a ctypes driver call whose rc the caller drops)
    return 0


def _host_python(p):
    x = [i for i in range(3)]
    _bad_driver_call(p)
    return len(x)


def test_the_trace_names_the_own_call_that_flipped_the_capture():
    p = _Flip()
    tr = rrd.InvalidTrace()
    assert tr.start(p)
    try:
        _host_python(p)
    finally:
        tr.stop()
    v = tr.verdict()
    assert v is not None and "c_return C list.append() in test_formhp_capgate_1103.py" in v and "_bad_driver_call" in v
    assert "_host_python" in v                                         # the stack
    assert "gc pass across the flip: no" in v


def test_the_trace_names_a_finalizer_inside_a_gc_pass():
    p = _Flip()

    class Cyc:
        def __init__(self):
            self.me = self

        def __del__(self):
            p.flip()      # a finalizer that frees driver memory / unregisters a host range

    tr = rrd.InvalidTrace()
    # review (capgate): the automatic collector must not take the cycle between ``Cyc()`` and the explicit ``gc.collect()`` (then ``__del__`` ran outside the
    # trace and the verdict was empty: a flaky red) -- gc is off from the creation until the explicit pass, restored to what it was
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        Cyc()
        assert tr.start(p)
        try:
            gc.collect()
        finally:
            tr.stop()
    finally:
        if was_enabled:
            gc.enable()
    v = tr.verdict()
    assert v is not None and "__del__" in v and "YES -- the capture went invalid INSIDE a gc pass" in v


def test_the_trace_snapshots_the_other_threads_at_a_foreign_flip():
    p = _Flip()
    go, done = threading.Event(), threading.Event()

    def foreign():
        go.wait(2)
        p.flip()
        done.wait(2)

    th = threading.Thread(target=foreign, name="formhp-room-copy", daemon=True)
    th.start()
    tr = rrd.InvalidTrace()
    assert tr.start(p)
    try:
        go.set()
        t0 = time.monotonic()
        while tr.site is None and time.monotonic() - t0 < 2:
            len("x")                                                      # host Python of the recording thread
    finally:
        tr.stop()
        done.set()
        th.join(2)
    v = tr.verdict()
    assert v is not None and "formhp-room-copy@" in v


def test_the_read_log_runs_the_trace_and_its_fail_site_carries_the_verdict(monkeypatch):
    p = _Flip()
    tr = rrd.InvalidTrace()
    monkeypatch.setattr(tr, "start", lambda probe=None, _s=tr.start: _s(p))
    log = rrd.ReadLog(rrd.NameMap(devices=("cpu",)), lambda: 0, probe=p, trace=tr)
    with log:
        torch.zeros(2).add_(1)
        _host_python(p)
        torch.zeros(2).add_(1)
    site = log.invalid_site()
    assert "capture first seen INVALIDATED after aten op" in site and "list.append() in test_formhp_capgate_1103.py" in site
    assert not tr._on                                                  # the profile hook is gone after the recording


def test_the_trace_is_on_by_default_and_switchable(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_INVALID_TRACE", raising=False)
    assert rrd.invalid_trace_on()
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_INVALID_TRACE", "0")
    assert not rrd.invalid_trace_on()


# --------------------------------------------------------------------------------------------------------------------- formhp-capgate-ab-1103
def _long_reader():
    inside, leave = threading.Event(), threading.Event()

    def run():
        with cgate.foreign_cuda_gate("cudaHostRegister (reserve pin, several GB)"):
            inside.set()
            leave.wait(5)

    th = threading.Thread(target=run, name="formhp-reserve-pin", daemon=True)
    th.start()
    inside.wait(2)
    return th, leave


def test_A_the_recorder_defers_after_its_own_short_writer_bound_not_the_gates_2s(monkeypatch):
    """A. RED on 75e7dde44: the recorder waited the gate's writer bound (2 s) inline on the decode thread behind a long foreign call."""
    window = {"open": threading.Event(), "owner": None, "captures": 0}
    _recorder_world(monkeypatch, window)
    monkeypatch.delenv(cgate.WRITER_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_GATE_WRITER_S", raising=False)
    th, leave = _long_reader()
    rec = rr.Recorder("tail", round_no=0, ring=8, device=torch.device("cpu"))
    t0 = time.monotonic()
    try:
        with pytest.raises(rr.RecordDeferred, match="capture gate busy"):
            rec.__enter__()
        took = time.monotonic() - t0
    finally:
        leave.set()
        th.join(2)
    assert 0.08 <= took < 0.5, took
    assert window["captures"] == 0 and not cgate.CAPTURE_GATE.held_by_me()
    assert "writer wait 100.0 ms" in rec.gate_note() and rr.recorder_writer_s() == pytest.approx(0.1)


def test_A_the_recorder_writer_bound_is_its_own_switch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_GATE_WRITER_S", "0.3")
    monkeypatch.setenv(cgate.WRITER_ENV, "9")
    assert rr.recorder_writer_s() == pytest.approx(0.3)


def test_B_a_traced_recording_raises_the_readers_bound_so_none_overruns_into_it(monkeypatch):
    """B. RED on 75e7dde44: the hold of a (slow) traced recording outlasts the readers' bound and the waiting foreign calls run INTO the capture."""
    window = {"open": threading.Event(), "owner": None, "captures": 0}
    _recorder_world(monkeypatch, window, hold_s=0.25)
    monkeypatch.setenv(cgate.READER_ENV, "0.05")
    violations = []

    def unsafe(*_a, **_k):
        if window["open"].is_set() and threading.get_ident() != window["owner"]:
            violations.append("device_sync")

    monkeypatch.setattr(torch.cuda, "synchronize", unsafe)
    stop = threading.Event()

    def hammer():
        while not stop.is_set():
            torch.cuda.synchronize()
            time.sleep(0.001)

    th = threading.Thread(target=hammer, name="formhp-swap-stage", daemon=True)
    th.start()
    time.sleep(0.01)
    rec = rr.Recorder("tail", round_no=0, ring=8, device=torch.device("cpu"))
    rec.gate_reader_s = 2.0      # what CxxTail sets for the traced retry (trace_reader_s)
    try:
        with rec:
            pass
    finally:
        stop.set()
        th.join(2)
    assert window["captures"] == 1 and violations == [] and cgate.CAPTURE_GATE.counters["overrun"] == 0
    note = rec.gate_note()
    assert "ms under the capture gate" in note and "2.0 s (traced)" in note and rec.gate_hold_ms >= 200


def test_B_the_read_log_carries_the_trace_only_on_the_traced_retry(monkeypatch):
    from flliper.srt.speculative import formhp_cxx_tail as ct

    t = ct.CxxTail(types.SimpleNamespace(block_size=8, _draft_block_tokens_buf=None))
    monkeypatch.setattr(rrd, "guard_on", lambda: True)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_INVALID_TRACE", raising=False)
    sh = {"small": [], "gin": [], "gin_names": []}
    c = types.SimpleNamespace(draft_tokens=None)
    assert t._make_readlog(types.SimpleNamespace(_seg=0), [], [], c, sh).trace is None           # an ordinary recording: no trace
    assert isinstance(t._make_readlog(types.SimpleNamespace(_seg=0), [], [], c, sh, trace=True).trace, rrd.InvalidTrace)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_INVALID_TRACE", "0")
    assert t._make_readlog(types.SimpleNamespace(_seg=0), [], [], c, sh, trace=True).trace is None
    assert ct.trace_reader_s() == pytest.approx(5.0)


def test_B_an_invalid_own_pool_capture_earns_one_traced_retry_with_its_duration_in_the_line(monkeypatch, caplog):
    import logging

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
    rec.gate_hold_ms, rec.gate_wait_ms = 41.5, 0.2
    with caplog.at_level(logging.ERROR):
        t._record_failed(e, rec, RuntimeError("x"), retired=True, shared_retired=False)
    assert e.state == "warm" and e.trace_next and e.seen >= t.warmup and t.disabled is None
    assert "SELFTEST INVALID" in caplog.text and "41.5 ms under the capture gate" in caplog.text
    t._record_failed(e, rec, RuntimeError("x"), retired=True, shared_retired=False)
    assert e.state == "dead" and "41.5 ms under the capture gate" in e.dead and t.disabled is None


# --------------------------------------------------------------------------------------------------------------------- v2 (review F-a / F-b)
def _iso_tail(monkeypatch):
    from flliper.srt.speculative import formhp_cxx_tail as ct

    monkeypatch.delenv("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_KEY_ISOLATION", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_INVALID_TRACE", raising=False)
    t = ct.CxxTail(types.SimpleNamespace(block_size=8))
    t.engine = types.SimpleNamespace(set_program=lambda *a: None)
    return ct, t


def test_Fa_the_failure_that_earns_the_traced_retry_is_not_charged(monkeypatch):
    """F-a. RED on the v1 diff: the retry-earning failure counted, a re-invalidating key cost 2 and 3 such keys turned the stage off."""
    ct, t = _iso_tail(monkeypatch)
    rec = types.SimpleNamespace(failed="RuntimeError: #1006 ... fill_from", capture_error="AcceleratorError: x")
    keys = [ct.Entry(key=(b, True, 256, True, None)) for b in range(1, 4)]
    t.entries = {e.key: e for e in keys}
    for i, e in enumerate(keys):
        t._record_failed(e, rec, RuntimeError("x"), retired=True, shared_retired=False)
        assert e.state == "warm" and e.trace_next and t.record_failures == i          # the retry branch: counter unchanged
        t._record_failed(e, rec, RuntimeError("x"), retired=True, shared_retired=False)
        assert e.state == "dead" and t.record_failures == i + 1                       # the key costs ONE failure in all
    assert t.disabled is None                                                          # 3 keys < MAX_RECORD_FAILURES = 6


def test_Fb_a_deferred_traced_retry_stays_traced(monkeypatch):
    """F-b. RED on the v1 diff: _record_and_test cleared trace_next before ``with rec``; a deferral of the traced attempt (GateBusy) left the next
    attempt UNTRACED although trace_retry_used was spent."""
    import test_formhp_cxxloop_1029 as base

    from flliper.srt.speculative import formhp_cxx_tail as ct

    monkeypatch.delenv("FLLIPER_FORMHP_CHAIN_TOKEN_GUARD", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_INVALID_TRACE", raising=False)
    t, c, _py_tail, out, _buf = base._selftest_harness(monkeypatch, overwrite_slots=False)
    seen = {"traced": [], "deferred": 0}

    class _Rec:
        plan_sigs, capture_error, failed = [], None, None

        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            if seen["deferred"] == 0:
                seen["deferred"] += 1
                raise rr.RecordDeferred("capture gate busy: 1 foreign CUDA call(s) still in flight after 0.1 s")
            return self

        def __exit__(self, et, ev, tb):
            if et is not None:
                self.failed = f"{et.__name__}: {ev}"
            return False

        def undo_host_sets(self):
            pass

    monkeypatch.setattr(ct.rr, "Recorder", _Rec)
    monkeypatch.setattr(t, "_make_readlog", lambda *a: seen["traced"].append(bool(a[5]) if len(a) > 5 else False))
    monkeypatch.setattr(t, "_emit_readlog", lambda *a: None)
    items = [(None, n, torch.zeros(2, dtype=torch.int64)) for n in ("prefix", "pre", "rpi")]
    monkeypatch.setattr(t, "_statics_for", lambda e, c_: items)
    monkeypatch.setattr(t, "_record_failed", lambda *a, **k: None)
    e = ct.Entry(key=(1, True, 256, True, None), seen=t.warmup + 1, trace_next=True, trace_retry_used=True)
    t.entries[e.key] = e
    sh = {"items_pre": [x.clone() for (_o, _a, x) in items]}
    args = (c, lambda *a: (_ for _ in ()).throw(rr.RecordDeferred("x")), out, {}, {}, 5, "hidden_states", (), "H", None, None, None, [7], [4], {}, sh)
    t._record_and_test(e, *args)                       # the traced attempt is deferred by the gate (before its read log was made)
    assert e.state == "warm" and e.trace_next, "a deferred traced retry must stay traced"
    t._record_and_test(e, *args)                       # the next attempt: traced
    assert seen["traced"] == [True, True]              # both attempts built their read log WITH the trace (the second is the real retry)
