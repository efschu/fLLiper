# SPDX-License-Identifier: Apache-2.0
"""formhp-cxxwriteguard-v2-1102 (review 75 on ab6dee853): (1) every growth of a persistent buffer reports (lint over every ``_ensure_*``
that allocates), (2) the old buffer stays referenced until the replays launched before the re-allocation have finished (events on the replay
streams), (3) a growth inside a recording is RecordDeferred (the key records again later), not the key-costing RecordUnsupported. CPU only."""

from __future__ import annotations

import ast
import ctypes
import gc
import os
import threading
import types
import weakref

import pytest
import torch

from flliper.srt.speculative import formhp_round_record as rr

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

_PKG = os.path.join(os.path.dirname(os.path.abspath(rr.__file__)), "..", "..")
_ALLOC = {"empty", "zeros", "ones", "full", "empty_like", "zeros_like", "ones_like", "full_like", "new_empty", "new_zeros", "new_ones",
          "new_full", "empty_strided",
          # formhp-capgate-pinsites-1103: the gated pinned allocation (``gated_pin(torch.empty, ...)``) IS an allocation -- converting a
          # ``torch.empty(..., pin_memory=...)`` call into it must not hide it from this lint
          "gated_pin", "gated_pin_if", "_gated_pin", "_gated_pin_if"}
_REPORT = {"retire", "regrow", "note_grow", "note_realloc", "_note_round_buffer_realloc"}
# allocating _ensure_* that never MOVE a buffer a recorded program could hold -- each with its reason; a stale entry is red too
_ALLOW = {
    "srt/managers/overlap_utils.py::_ensure_topk_bufs": "allocates once (early return while the buffer exists), never moves; side lane",
    "srt/managers/overlap_utils.py::_ensure_hidden_buf": "allocates once (early return while the buffer exists), never moves; side lane",
    "srt/speculative/dspark_components/dspark_planner.py::_ensure_carry": "allocates once (early return), host memory, never moves",
    "srt/layers/quantization/fp8.py::_ensure_cutlass_buffers_initialized": "once per layer (_cutlass_buffers_ready), never moves",
    "srt/layers/attention/dsa_backend.py::_ensure_aiter_dsa_decode_metadata_buffer": "ROCm aiter DSA path, not on the formhp decode path",
    "srt/multimodal/vit_cuda_graph_runner.py::_ensure_sin_cos_ws": "vision encoder graph runner, not on the formhp decode path",
    "srt/mem_cache/pool_host/arena_pool.py::_ensure_page_stages": "host page stages of the L2 load (cpu mode), never baked by a recording",
    "multimodal_gen/runtime/layers/parallel_conv.py::_ensure_recv_buf": "diffusion runtime, not on the formhp decode path",
}


def _scan():
    found = {}
    for dp, _, fs in os.walk(os.path.normpath(_PKG)):
        for f in fs:
            if not f.endswith(".py"):
                continue
            p = os.path.join(dp, f)
            try:
                tree = ast.parse(open(p, encoding="utf-8").read())
            except SyntaxError:
                continue
            rel = os.path.relpath(p, os.path.normpath(_PKG)).replace(os.sep, "/")
            for n in ast.walk(tree):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("_ensure_"):
                    names = set()
                    for c in ast.walk(n):
                        if isinstance(c, ast.Call):
                            fn = c.func
                            names.add(fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", ""))
                    if names & _ALLOC:
                        found[f"{rel}::{n.name}"] = (bool(names & _REPORT), n.lineno)
    return found


def test_lint_every_allocating_ensure_reports_its_growth():
    """Red before v2: dflash_info_v2._ensure_prepare_length_buffers, dflash_worker_v2._ensure_local_reduce_buffers, dspark_verify._ensure_out
    (and flashinfer's preplan host buffer, not an _ensure_*) re-allocated buffers silently."""
    found = _scan()
    silent = sorted(f"{k} (line {ln})" for k, (rep, ln) in found.items() if not rep and k not in _ALLOW)
    assert not silent, "allocating _ensure_* without retire/regrow/note_grow (formhp-cxxwriteguard-v2-1102): " + ", ".join(silent)
    stale = sorted(k for k in _ALLOW if k not in found or found[k][0])
    assert not stale, f"allow-list entries that no longer exist / allocate or now report: {stale}"


def test_lint_every_round_buffer_report_names_the_tensors_it_replaces():
    p = os.path.join(os.path.normpath(_PKG), "srt/speculative/dflash_worker_v2.py")
    tree = ast.parse(open(p, encoding="utf-8").read())
    calls = [c for c in ast.walk(tree) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
             and c.func.attr == "_note_round_buffer_realloc"]
    assert len(calls) >= 3
    bare = [c.lineno for c in calls if len(c.args) < 4]
    assert not bare, f"_note_round_buffer_realloc without the attrs it replaces (old buffers freed at once): lines {bare}"


class _Ev:
    queries = 0

    def __init__(self, log):
        self.done = False
        log.append(self)

    def query(self):
        _Ev.queries += 1
        return self.done


@pytest.fixture
def fence(monkeypatch):
    """A process with one replay stream: every retired tensor is fenced on it; the test completes the events by hand."""
    log = []
    monkeypatch.setitem(rr._REALLOC, "gen", 0)
    monkeypatch.setitem(rr._REALLOC, "named", {})
    monkeypatch.setattr(rr, "_RETIRED", [])
    monkeypatch.setattr(rr._TLS, "rec", None, raising=False)
    monkeypatch.setattr(rr, "_WINDOW", [0], raising=False)
    monkeypatch.setattr(rr, "_async_holdable", lambda ts: True, raising=False)     # stands in for device / pinned memory
    monkeypatch.setattr(rr, "_fence_streams", lambda ts: ["replay-stream"])
    monkeypatch.setattr(rr, "_record_event", lambda s: _Ev(log))
    return log


def test_the_old_buffer_lives_until_the_launched_replays_finished(fence):
    """Red before v2 (review 75 item 2): the old workspace went back to the caching allocator at once -- a replay already queued on the
    forward stream could still store into a block another stream's allocation was handed."""
    obj = types.SimpleNamespace(buf=torch.zeros(8))
    ref = weakref.ref(obj.buf)
    with rr.regrow("t.buf", lambda: obj.buf):
        obj.buf = torch.zeros(16)
    gc.collect()
    assert ref() is not None and len(rr._RETIRED) == 1 and rr.realloc_generation() == 1
    assert rr.reap_retired() == 1                                  # the replay has not finished: still parked
    fence[0].done = True
    assert rr.reap_retired() == 0
    gc.collect()
    assert ref() is None


def test_a_retire_during_a_capture_parks_unfenced_and_fences_at_the_next_reap(fence, monkeypatch):
    monkeypatch.setattr(rr, "_fence_streams", lambda ts: None)    # the current stream captures: no event now
    old = torch.zeros(4)
    rr.retire("t.cap", old, torch.zeros(8))
    assert len(rr._RETIRED) == 1 and rr._RETIRED[0][0] is None and not fence
    monkeypatch.setattr(rr, "_fence_streams", lambda ts: ["replay-stream"])
    assert rr.reap_retired() == 1 and len(fence) == 1             # fenced now, still parked until the event completes
    fence[0].done = True
    assert rr.reap_retired() == 0


def test_without_an_asynchronous_holder_nothing_is_parked(monkeypatch):
    monkeypatch.setattr(rr, "_RETIRED", [])
    monkeypatch.setattr(rr, "_WINDOW", [0], raising=False)
    monkeypatch.setitem(rr._REALLOC, "gen", 0)
    monkeypatch.setattr(rr._TLS, "rec", None, raising=False)
    rr.retire("t.host", torch.zeros(4), torch.zeros(8))           # plain host memory, no CUDA: nothing can still read it
    assert rr._RETIRED == [] and rr.realloc_generation() == 1


def test_retire_counts_only_moved_tensors(fence):
    a, b = torch.zeros(4), torch.zeros(4)
    rr.retire("t.same", (a, b), (a, b))
    assert rr.realloc_generation() == 0 and rr._RETIRED == []
    rr.retire("t.first", None, a)
    assert rr.realloc_generation() == 0
    rr.retire("t.half", (a, b), (a, torch.zeros(8)))
    assert rr.realloc_generation() == 1 and rr._RETIRED[0][1] == [b]


def test_a_growth_inside_a_recording_is_deferred_before_the_allocation(fence):
    """Red before v2 (review 75 item 3): RecordUnsupported kept the key on the Python path for good; RecordDeferred records it again."""
    from flliper.kernels.ops.speculative.fused_kv_materialize import FusedKVMaterializeHelper

    h = types.SimpleNamespace(_workspace_capacity=0, _workspace_dtype=None, _proj_workspace=None, _k_workspace=None, _v_workspace=None,
                              n_layers=5, layer_out_dim=16, num_kv_heads=8, head_dim=2, device=torch.device("cpu"))
    h.tile_rows = lambda dtype: 8192
    FusedKVMaterializeHelper._ensure_workspace(h, 24, torch.bfloat16)
    k0 = h._k_workspace
    rr._TLS.rec = object()
    try:
        with pytest.raises(rr.RecordDeferred, match="fused_kv.workspace re-allocation"):
            FusedKVMaterializeHelper._ensure_workspace(h, 4096, torch.bfloat16)
        with pytest.raises(rr.RecordDeferred):
            rr.note_grow("round.x", 4, 8, None)
    finally:
        rr._TLS.rec = None
    assert h._k_workspace is k0 and h._workspace_capacity == 24  # nothing allocated
    FusedKVMaterializeHelper._ensure_workspace(h, 4096, torch.bfloat16)
    assert len(rr._RETIRED) == 1 and len(rr._RETIRED[0][1]) == 3 and rr.realloc_generation() == 1


def test_round_buffers_report_and_park_through_note_round_buffer_realloc(fence, monkeypatch):
    from flliper.srt.speculative import dflash_worker_v2 as dw

    monkeypatch.delenv("FLLIPER_FORMHP_STABLE_ROUND_BUFFERS", raising=False)
    w = dw.DFlashWorkerV2.__new__(dw.DFlashWorkerV2)
    w.server_args = types.SimpleNamespace(max_running_requests=2)
    w.device = torch.device("cpu")
    w.block_size = 8
    w._draft_block_ids_buf = None
    w._ensure_draft_block_buffers(1)
    assert rr.realloc_generation() == 0 and rr._RETIRED == []      # born at the seat count: nothing moved
    old_ids = w._draft_block_ids_buf
    w._ensure_draft_block_buffers(5)                                # outgrew the seat count
    assert rr.realloc_generation() == 1 and len(rr._RETIRED) == 1
    assert any(t is old_ids for t in rr._RETIRED[0][1]) and len(rr._RETIRED[0][1]) == 6


def test_prepare_length_buffers_report_and_park(fence):
    from flliper.srt.speculative.dflash_info_v2 import DFlashDraftInputV2

    d = object.__new__(DFlashDraftInputV2)
    for n in ("cur_kv_lens_gpu", "nxt_kv_lens_gpu"):
        setattr(d, f"_prepare_{n}_buf", None)
    d._ensure_prepare_length_buffers(4, "cpu")
    assert rr.realloc_generation() == 0
    d._ensure_prepare_length_buffers(40, "cpu")
    assert rr.realloc_generation() == 1 and [len(e[1]) for e in rr._RETIRED] == [2]  # the device pair, one move (the host's lengths are new in every call since 24.12.)


def test_dspark_verify_out_reports_a_reallocation(fence, monkeypatch):
    from flliper.srt.speculative.dspark_components.dspark_verify import DsparkVerifyEpilogue

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)   # no device in the CPU test (its warm-up assert)

    ep = object.__new__(DsparkVerifyEpilogue)
    ep.max_bs, ep.stride = 2, 3
    a = ep._ensure_out(None, torch.zeros(1, 4))
    assert ep._ensure_out(a, torch.zeros(1, 4)) is a and rr.realloc_generation() == 0
    b = ep._ensure_out(a, torch.zeros(1, 4, dtype=torch.float64))
    assert b is not a and rr.realloc_generation() == 1 and rr._RETIRED[0][1] == [a]


def test_the_tail_holds_an_engine_window_from_the_fingerprint_gate_to_the_last_enqueue():
    """v2.1 (review 75b a): _engine_round opens the window BEFORE _gates (the fingerprint check) and closes it in a finally after
    run_command; the self-test's run_command runs inside rr.engine_window(). Red on v2 (no window: a retire on another thread fenced
    before the engine thread had enqueued the launch)."""
    import inspect
    import textwrap

    from flliper.srt.speculative import formhp_cxx_tail as ct

    src = textwrap.dedent(inspect.getsource(ct.CxxTail._engine_round))
    fn = ast.parse(src).body[0]
    calls = [(c.lineno, c.func.attr) for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)]
    line = {name: ln for ln, name in sorted(calls, reverse=True)}
    assert line["engine_window_open"] < line["_gates"] < line["run_command"]
    tries = [t for t in ast.walk(fn) if isinstance(t, ast.Try)]
    assert any(any(isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "engine_window_close" for f in t.finalbody for c in ast.walk(f))
               and any(getattr(c.func, "attr", "") == "run_command" for b in t.body for c in ast.walk(b) if isinstance(c, ast.Call))
               for t in tries)
    whole = inspect.getsource(ct.CxxTail)
    assert "with rr.engine_window():   # formhp-cxxwriteguard-v21-1102" in whole
    assert 'rr.note_replay_stream(cur, "forward")' in whole   # nemochonk-1219 d1h: the noted streams carry names


def test_a_retire_while_the_engine_has_not_enqueued_yet_is_fenced_after_the_launch(fence, monkeypatch):
    """v2.1 (review 75b a), the real engine queue: formhp_rl_submit only posts the command, the engine THREAD launches later. The command
    spins on a host word before its graph launch; a buffer retired meanwhile (another thread, the window open) must be fenced only after
    the launch was enqueued. Red on v2: the event was recorded at retire time, graphs launched = 0."""
    from flliper.srt.speculative import formhp_round_loop as rl

    drv = rl.HostSimDriver()
    eng = rl.Engine(drv, ring=4, spin_timeout_ns=int(5e9))
    try:
        word = (ctypes.c_uint64 * 1)()
        ex = drv.register(lambda: None)
        p = rl.Program(keep=[word])
        p.add(rl.Op(rl.OP_SPIN64, a=ctypes.addressof(word), b=1, name="hold"))
        p.add(rl.Op(rl.OP_GRAPH, a=ex, name="replay"))
        eng.set_program(0, p)
        at_fence = []
        monkeypatch.setattr(rr, "_record_event", lambda s: (at_fence.append(eng.stats()["graphs"]), _Ev(fence))[1])
        getattr(rr, "engine_window_open", lambda: None)()             # the tail: before its gates / submit (absent on v2: red by behaviour)
        try:
            assert eng.submit(0, 0) == 0                              # posted; the engine thread spins on the word
            t = threading.Thread(target=rr.retire, args=("t.engine", torch.zeros(4), torch.zeros(8)))   # the scheduler thread
            t.start()
            t.join(5.0)
            assert len(rr._RETIRED) == 1 and rr._RETIRED[0][0] is None and at_fence == [] and eng.stats()["graphs"] == 0
            word[0] = 1                                               # release: the engine enqueues the launch
            r = eng.wait(10.0)
            assert r is not None and r.status == rl.DONE
        finally:
            getattr(rr, "engine_window_close", lambda: 0)()           # run_command returned: fence now
        assert at_fence == [1] and rr._RETIRED[0][0] is not None      # fenced after the one launch
        fence[-1].done = True
        assert rr.reap_retired() == 0
    finally:
        eng.close()


def test_no_event_query_or_record_while_a_capture_is_open_in_any_thread(fence, monkeypatch):
    """v2.1 (review 75b b): torch captures in global mode by default -- a cudaEventQuery from another thread invalidates that capture.
    Inside barlink_abort_gate.pause_polling() (entered by parallel_state.graph_capture around every capture) the reap queries nothing and a
    retire parks unfenced; after the capture the reap fences and queries again. Red on v2: query() ran during the capture."""
    from flliper.srt.distributed.device_communicators import barlink_abort_gate as gate

    rr.retire("t.before", torch.zeros(4), torch.zeros(8))           # fenced before the capture
    assert len(fence) == 1
    _Ev.queries = 0
    with gate.pause_polling():                                        # another thread captures
        assert rr.reap_retired() == 1 and _Ev.queries == 0
        rr.retire("t.during", torch.zeros(4), torch.zeros(8))
        assert len(fence) == 1 and rr._RETIRED[-1][0] is None and _Ev.queries == 0
    fence[0].done = True
    assert rr.reap_retired() == 1 and len(fence) == 2 and _Ev.queries >= 1   # the first dropped, the second fenced now
    fence[1].done = True
    assert rr.reap_retired() == 0


def test_the_streams_that_wait_on_the_engine_are_fence_streams():
    """v2.1 (review 75b a): the scheduler's schedule_stream (WAR read-done), the FutureMap D2H stream (publish_ready) and the overlap plan
    stream register; the engine stream registers at engine up."""
    import inspect

    from flliper.srt.managers import overlap_utils
    from flliper.srt.speculative import dflash_info_v2

    assert '_rr.note_fence_stream(self.fwd_prepare_d2h_stream, "futuremap")' in inspect.getsource(overlap_utils)
    assert '_rr.note_fence_stream(stream, "plan")' in inspect.getsource(dflash_info_v2._get_overlap_plan_stream)
    sched = open(os.path.join(os.path.normpath(_PKG), "srt/managers/scheduler.py"), encoding="utf-8").read()
    assert '_rr.note_fence_stream(self.schedule_stream, "sched")' in sched


def test_the_window_close_reaps_what_finished(fence):
    rr.retire("t.close", torch.zeros(4), torch.zeros(8))
    fence[0].done = True
    rr.engine_window_open()
    assert rr.engine_window_close() == 0 and rr._RETIRED == []
