# SPDX-License-Identifier: Apache-2.0
"""formhp-capgate-1110 (CPU only): the map-up's driver-room check never runs beside a stream capture, and a check that could not run never waves the mapping through.

7xb4 aeb82714d6 (``boot_weg2_...231305.D.log`` l.19027): ``FORMHP-DRVROOM check failed (AcceleratorError: CUDA error: operation not permitted when stream is capturing ...
cudaErrorStreamCaptureUnsupported): the mapping goes ahead unchecked``, right after ``FORMHP-SEGGRAPH name=selacc new variant ... capture`` and right before ``FORMHP-GRAPHPOOL capture failed at
capture_end dev=0 pool=(0, 14): recovered ... pool retired (1/8)``. Cause: the segment-graph capture (``_TorchGraph._capture_on``, scheduler thread) held NO CAPTURE_GATE, and the gate's foreign
guard did not cover ``torch.cuda.mem_get_info`` -- the map thread's check (``d_seat_vram._driver_free``) ran cudaMemGetInfo beside the capture: it raised there, the capture was invalidated,
the mapping went ahead unchecked (OOM risk), the pool was lost. Pinned:
  (1) ``mem_get_info`` is wrapped by the foreign guard: a call of another thread waits (by event) while a capture holds the gate; MUTANT: unwrapped -> the call runs beside the capture;
  (2) ``_TorchGraph._capture_on`` is the gate's WRITER (the body runs with the gate held, a foreign call waits for its end); MUTANT: the old ungated body;
  (3) a check that could not run REFUSES the mapping (rc -12, named, counted ``room_check_failed``) in ``_ensure_room`` / ``_room_verdict`` / ``_make_room`` / the batch -- never "unchecked".
One file, plain pytest, never -n.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_mapup_fast_1107 as mf  # noqa: E402
import test_formhp_commit_graph_1028 as tcg  # noqa: E402
import test_formhp_segment_graph_1028 as tsg  # noqa: E402
from flliper.srt import formhp_capture_gate as cg  # noqa: E402
from flliper.srt.layers.attention import formhp_commit_graph as cgr  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    cg.uninstall_foreign_guard()
    cg._GUARD["installed"] = False
    monkeypatch.setenv(cg.READER_ENV, "5")
    yield
    cg.uninstall_foreign_guard()
    cg._GUARD["installed"] = False


def _foreign_call_while_a_capture_holds_the_gate(guard_installed=True):
    """Thread A = the capture (the gate's writer); thread B = the map thread's check. -> (B finished while A still held, B's wait ms)."""
    calls = []
    real = lambda *a, **k: (calls.append(time.monotonic()), (123 * MIB, 456 * MIB))[1]   # noqa: E731
    old = torch.cuda.mem_get_info
    torch.cuda.mem_get_info = real
    try:
        if guard_installed:
            assert "torch.cuda.mem_get_info" in cg.install_foreign_guard()
        held, release, out = threading.Event(), threading.Event(), {}

        def capture():
            with cg.CAPTURE_GATE.capture():
                held.set()
                release.wait(5)

        def check():
            t0 = time.monotonic()
            out["r"] = torch.cuda.mem_get_info()
            out["done"] = time.monotonic()
            out["wait_ms"] = (out["done"] - t0) * 1e3

        ta = threading.Thread(target=capture, daemon=True)
        ta.start()
        assert held.wait(2)
        tb = threading.Thread(target=check, daemon=True)
        tb.start()
        tb.join(0.3)
        ran_beside = "r" in out
        release.set()
        ta.join(2)
        tb.join(2)
        return ran_beside, out
    finally:
        cg.uninstall_foreign_guard()
        torch.cuda.mem_get_info = old


def test_a_foreign_mem_get_info_waits_out_a_capture():
    ran_beside, out = _foreign_call_while_a_capture_holds_the_gate(True)
    assert ran_beside is False, "the map thread's cudaMemGetInfo ran beside the capture"
    assert out["r"] == (123 * MIB, 456 * MIB) and out["wait_ms"] >= 250.0
    assert cg.CAPTURE_GATE.counters["waited_readers"] >= 1


def test_mutant_an_unwrapped_mem_get_info_runs_beside_the_capture():
    ran_beside, _out = _foreign_call_while_a_capture_holds_the_gate(False)
    assert ran_beside is True, "without the wrapper the call runs beside the capture (the 7xb4 defect)"
    with pytest.raises(AssertionError):
        assert ran_beside is False, "the real rule"


class _G:
    def __init__(self, log):
        self.log = log

    def capture_begin(self, **kw):
        self.log.append(("begin", cg.CAPTURE_GATE.held_by_me()))

    def capture_end(self):
        self.log.append(("end", cg.CAPTURE_GATE.held_by_me()))


def _run_capture(monkeypatch, gated=True):
    log = []
    monkeypatch.setattr(torch.cuda, "stream", lambda s: __import__("contextlib").nullcontext())
    cgr._TorchGraph._streams[0] = object()
    fn = lambda: log.append(("body", cg.CAPTURE_GATE.held_by_me()))   # noqa: E731
    try:
        if gated:
            cgr._TorchGraph._capture_on(_G(log), 0, (0, 1), fn)
        else:
            cgr._TorchGraph._capture_on_gated(_G(log), 0, (0, 1), fn)     # the MUTANT: the old ungated body
    finally:
        cgr._TorchGraph._streams.pop(0, None)
    return log


def test_the_segment_graph_capture_is_the_gates_writer(monkeypatch):
    log = _run_capture(monkeypatch)
    assert log == [("begin", True), ("body", True), ("end", True)], log
    assert not cg.CAPTURE_GATE.capture_active(), "released after the capture"


def test_mutant_the_ungated_capture_holds_no_gate(monkeypatch):
    log = _run_capture(monkeypatch, gated=False)
    assert all(not held for _w, held in log), log
    with pytest.raises(AssertionError):
        assert log == [("begin", True), ("body", True), ("end", True)]


def test_a_failing_capture_still_releases_the_gate(monkeypatch):
    class Bad(_G):
        def capture_end(self):
            raise RuntimeError("capture failed")

    monkeypatch.setattr(torch.cuda, "stream", lambda s: __import__("contextlib").nullcontext())
    monkeypatch.setattr(cgr._TorchGraph, "_recover", staticmethod(lambda *a, **k: None))
    cgr._TorchGraph._streams[0] = object()
    try:
        with pytest.raises(RuntimeError):
            cgr._TorchGraph._capture_on(Bad([]), 0, (0, 1), lambda: None)
    finally:
        cgr._TorchGraph._streams.pop(0, None)
    assert not cg.CAPTURE_GATE.capture_active()


class _Spans(mf.CountingSpans):
    """A driver whose free-bytes read raises like cudaMemGetInfo beside a capture."""

    def __init__(self):
        super().__init__(free_mib=10_000)
        self.boom = True

    def _driver_free(self):
        if self.boom:
            raise RuntimeError("CUDA error: operation not permitted when stream is capturing\nSearch for `cudaErrorStreamCaptureUnsupported`")
        return super()._driver_free()


def test_a_check_that_could_not_run_refuses_the_mapping_never_unchecked(caplog):
    sp = _Spans()
    with caplog.at_level(logging.WARNING):
        got = sp._ensure_room(2000 * MIB)
        assert got == -1
        why = sp._room_verdict(2000 * MIB, got)
    assert why and "could not run" in why and "not permitted when stream is capturing" in why, why
    assert sp.room_check_failed == 1
    assert any("mapping is REFUSED" in r.getMessage() and "never unchecked" in r.getMessage() for r in caplog.records)
    # the per-call path of set_spans: a refusal (rc -12), the saver is not called (review-capgate-1110 A9: the former ``... is None or True`` checked nothing)
    sp.boom = True
    n_saver = len(sp.calls)
    assert sp.set_spans(7, [(0, 2000 * MIB)], now=True) == V.ROOM_REFUSED_RC and len(sp.calls) == n_saver
    sp.boom = False
    assert sp._room_verdict(2000 * MIB, sp._ensure_room(2000 * MIB)) is None, "a readable card with room: the mapping goes ahead as before"


def test_the_verdict_itself_refuses_when_the_card_cannot_be_read():
    sp = _Spans()
    why = sp._room_verdict(2000 * MIB, None)      # free=None: read here -> raises -> refused (was: None = fits)
    assert why and "could not run" in why
    assert sp._room_verdict(0, None) is None, "a mapping that grows nothing judges nothing"


def test_the_batch_refuses_when_the_card_cannot_be_read():
    sp = _Spans()
    with sp.roomcheck_batch(2000 * MIB, calls=4) as b:
        assert b.refused and "could not run" in b.refused, b.refused
    assert sp.room_check_failed >= 1


def test_mutant_the_old_swallow_waves_the_mapping_through():
    sp = _Spans()
    sp._note_check_failed = lambda exc: None                           # the mutant: the failure is only swallowed ...
    sp._check_failed_text = lambda: None                               # ... and never a refusal
    why = sp._room_verdict(2000 * MIB, sp._ensure_room(2000 * MIB))
    assert why is None, "the old behaviour: unchecked"
    with pytest.raises(AssertionError):
        assert why, "the real rule: refused"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review-capgate-1110: A1 / A2 / A3 / A5 / A6 and the NVML fallback
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _fake_capture_env(monkeypatch):
    monkeypatch.setattr(torch.cuda, "stream", lambda s: __import__("contextlib").nullcontext())
    cgr._TorchGraph._streams[0] = object()


def _hold_a_reader():
    """A foreign capture-unsafe call in flight (a reader) -- the writer cannot drain it."""
    started, release = threading.Event(), threading.Event()

    def reader():
        with cg.CAPTURE_GATE.foreign("test-reader"):
            started.set()
            release.wait(10)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    assert started.wait(2)
    return release, th


def test_a1_the_capture_waits_the_recorders_short_bound_not_two_seconds(monkeypatch):
    monkeypatch.setenv(cg.WRITER_ENV, "1.5")                       # the gate's own writer bound: what the old call waited
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_GATE_WRITER_S", raising=False)
    _fake_capture_env(monkeypatch)

    def scenario():
        release, th = _hold_a_reader()
        t0 = time.monotonic()
        try:
            with pytest.raises(cg.GateBusy):
                cgr._TorchGraph._capture_on(_G([]), 0, (0, 1), lambda: None)
            return time.monotonic() - t0
        finally:
            release.set()
            th.join(2)
            cgr._TorchGraph._streams.pop(0, None)

    dt = scenario()
    assert dt < 0.8, dt                                            # ~0.1 s (recorder_writer_s), not the 1.5 s writer bound
    # MUTANT: the old unbounded-by-recorder call (timeout None -> the gate's writer bound) is slow: the same assertion FAILS on it
    import flliper.srt.speculative.formhp_round_record as rr

    monkeypatch.setattr(rr, "recorder_writer_s", lambda: None)
    _fake_capture_env(monkeypatch)
    with pytest.raises(AssertionError):
        assert scenario() < 0.8


class _BusyOnce(tcg._FakeGraph):
    n = 0

    def capture(self, body):
        if _BusyOnce.n == 0:
            _BusyOnce.n += 1
            raise cg.GateBusy("capture gate: 1 foreign CUDA call(s) still in flight after 0.1 s")
        super().capture(body)


def test_a2_a_busy_gate_keeps_the_commit_graph_key_warm_and_the_next_round_captures(monkeypatch, caplog):
    _BusyOnce.n = 0
    monkeypatch.setenv("FLLIPER_FORMHP_COMMIT_GRAPH", "1")
    r = cgr.CommitGraph(body=tcg._Recorder(), graph_cls=_BusyOnce, require_cuda=False, selftest=lambda *a, **k: True, warmup=1)
    b = tcg._bundle()
    with caplog.at_level(logging.INFO, logger=cgr.logger.name):
        si, last = tcg._inputs([3], [1])
        r.run(b, si, None, last, None, None)                        # warm-up round
        si, last = tcg._inputs([3], [1])
        assert r.run(b, si, None, last, None, None) is False         # the capture round: the gate is busy
        assert r.counts.get("gate_busy") == 1 and r.counts["error"] == 0
        assert all(e.dead is None for e in r._ents.values()), "the key stays warm"
        si, last = tcg._inputs([3], [1])
        assert r.run(b, si, None, last, None, None) is True         # the next round captures and replays
    assert any("capture NOT GRADED" in m for m in caplog.messages)


def test_a2_mutant_a_real_capture_error_still_kills_the_key(monkeypatch):
    class Boom(tcg._FakeGraph):
        def capture(self, body):
            raise RuntimeError("not capturable")

    monkeypatch.setenv("FLLIPER_FORMHP_COMMIT_GRAPH", "1")
    r = cgr.CommitGraph(body=tcg._Recorder(), graph_cls=Boom, require_cuda=False, selftest=lambda *a, **k: True, warmup=1)
    b = tcg._bundle()
    for _ in range(2):
        si, last = tcg._inputs([3], [1])
        r.run(b, si, None, last, None, None)
    assert any(e.dead == "error" for e in r._ents.values()), "only a GateBusy is 'not graded'; a real error is dead (as before)"


def test_a2_a_busy_gate_keeps_the_segment_graph_key_warm_and_the_round_returns_the_eager_result(monkeypatch):
    class Busy(tsg._CpuGraph):
        n = 0

        def capture(self, body):
            if Busy.n == 0:
                Busy.n += 1
                raise cg.GateBusy("capture gate: 1 foreign CUDA call(s) still in flight after 0.1 s")
            super().capture(body)

    seg = tsg._mk(monkeypatch, graph_cls=Busy)
    st = tsg._State()
    for _ in range(2):
        assert tsg._run(seg, st, torch.tensor([1, 2])) is None
    st.stats[0] = 2
    out = tsg._run(seg, st, torch.tensor([3, 4]))                   # the self-test round: eager (A) is the result, the capture is "not graded"
    assert out is not None and out[0].tolist() == [8, 10] and int(st.stats[0]) == 3, "exactly one round's effect, the eager result"
    assert seg.counts.get("gate_busy") == 1 and seg.counts["error"] == 0
    assert all(e.dead is None for e in seg._ents.values()), "the key stays warm"
    out = tsg._run(seg, st, torch.tensor([5, 6]))                   # the next round: captures, self-tests, replays
    assert out is not None and seg.counts["graph"] >= 1 and all(e.dead is None for e in seg._ents.values())


def test_a2_mutant_a_real_segment_capture_error_kills_the_key(monkeypatch):
    class Boom(tsg._CpuGraph):
        def capture(self, body):
            raise RuntimeError("not capturable")

    seg = tsg._mk(monkeypatch, graph_cls=Boom)
    st = tsg._State()
    for _ in range(2):
        tsg._run(seg, st, torch.tensor([1, 2]))
    st.stats[0] = 2
    tsg._run(seg, st, torch.tensor([3, 4]))
    assert any(e.dead == "error" for e in seg._ents.values())


def test_a3_the_capture_installs_the_foreign_guard_itself(monkeypatch):
    old = torch.cuda.mem_get_info
    torch.cuda.mem_get_info = lambda *a, **k: (1, 2)
    try:
        _fake_capture_env(monkeypatch)
        assert not getattr(torch.cuda.mem_get_info, "_formhp_capgate", False)
        cgr._TorchGraph._capture_on(_G([]), 0, (0, 1), lambda: None)
        assert getattr(torch.cuda.mem_get_info, "_formhp_capgate", False), "wrapped by the capture itself, before any recorder / PDL self-test installed the guard"
    finally:
        cgr._TorchGraph._streams.pop(0, None)
        cg.uninstall_foreign_guard()
        torch.cuda.mem_get_info = old


def test_a6_the_writers_effect_line_names_wait_held_off_and_overruns(caplog):
    gate = cg.CAPTURE_GATE
    with caplog.at_level(logging.INFO, logger=cgr.logger.name):
        cgr._TorchGraph._hold_lines = 0
        cgr._TorchGraph._note_writer_hold()                         # no wait, nothing held off: silent
        assert not [m for m in caplog.messages if "CAPTURE-GATE" in m]
        gate.last_wait_ms = 42.0
        cgr._TorchGraph._note_writer_hold()
    lines = [m for m in caplog.messages if "CAPTURE-GATE" in m]
    assert len(lines) == 1 and "wait_ms=42.0" in lines[0] and "held_off=0" in lines[0] and "overrun=" in lines[0], lines


def test_nvml_fallback_serves_the_free_bytes_when_cudamemgetinfo_raises(monkeypatch, caplog):
    from flliper.srt import formhp_peer_vram as pv

    class S(V.TmsSpans):
        def __init__(self):
            pass

    def boom(*a, **k):
        raise RuntimeError("CUDA error: operation not permitted when stream is capturing")

    monkeypatch.setattr(torch.cuda, "mem_get_info", boom)
    saved = pv.NVML["reader"]
    pv.NVML["reader"] = lambda uh: 5000.0
    try:
        sp = S()
        sp._nvml_uh = 123
        with caplog.at_level(logging.INFO):
            assert sp._driver_free() == 5000 * MIB
        assert sp.room_nvml_fallback == 1 and any("come from NVML" in r.getMessage() for r in caplog.records)
        # NVML cannot answer either -> the ORIGINAL error: the check cannot run -> the mapping is refused (never unchecked)
        pv.NVML["reader"] = lambda uh: None
        sp2 = S()
        sp2._nvml_uh = 123
        with pytest.raises(RuntimeError, match="stream is capturing"):
            sp2._driver_free()
        # MUTANT: no fallback at all
        sp3 = S()
        sp3._nvml_uh = None
        sp3._resolve_nvml_card = lambda: None
        with pytest.raises(RuntimeError):
            sp3._driver_free()
    finally:
        pv.NVML["reader"] = saved


def test_nvml_fallback_end_to_end_the_check_runs_on_the_nvml_figure(monkeypatch):
    from flliper.srt import formhp_peer_vram as pv

    class S(V.TmsSpans):
        def __init__(self):
            pass

        def _trim_cache(self):
            pass

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("capturing")))
    saved = pv.NVML["reader"]
    try:
        sp = S()
        sp._nvml_uh = 1
        pv.NVML["reader"] = lambda uh: 3000.0
        assert sp._ensure_room(100 * MIB) == 3000 * MIB and sp._room_verdict(100 * MIB, 3000 * MIB) is None, "room enough on the NVML figure: the mapping goes ahead, checked"
        pv.NVML["reader"] = lambda uh: 450.0
        why = sp._room_verdict(100 * MIB, sp._ensure_room(100 * MIB))
        assert why and "under the floor" in why, "the NVML figure is judged like the CUDA one (450 - 100 < 400)"
        pv.NVML["reader"] = lambda uh: None
        assert "could not run" in sp._room_verdict(100 * MIB, sp._ensure_room(100 * MIB))
    finally:
        pv.NVML["reader"] = saved


def test_a5_a_check_failure_refusal_is_counted_apart_from_a_floor_refusal(caplog):
    import concurrent.futures

    from flliper.srt import formhp_kv_elastic as ke

    def finish(room_check_failed):
        fut = concurrent.futures.Future()
        fut.set_result((ke.ROOM_REFUSED_RC, 1.0, 1.0))
        me = types.SimpleNamespace(_mapup={"fut": fut, "ch": types.SimpleNamespace(arena_mib=1.0), "k_to": 5, "t_submit": time.perf_counter(), "pipe": None},
                                   arena=types.SimpleNamespace(spans=types.SimpleNamespace(room_check_failed=room_check_failed)), transient=0, room_owed=False)
        ke.MAPUP_STATS.pop("check_failed", None)
        ke.MAPUP_STATS.pop("floor_refused", None)
        with caplog.at_level(logging.WARNING):
            assert ke.HostKvElastic.mapup_finish(me) is None
        return me

    me = finish(0)
    assert ke.MAPUP_STATS.get("floor_refused") == 1 and not ke.MAPUP_STATS.get("check_failed")
    me = finish(1)
    assert ke.MAPUP_STATS.get("check_failed") == 1 and not ke.MAPUP_STATS.get("floor_refused")
    assert any("CHECK could not run" in r.getMessage() for r in caplog.records)
