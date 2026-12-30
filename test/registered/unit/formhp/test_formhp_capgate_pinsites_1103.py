# SPDX-License-Identifier: Apache-2.0
"""formhp-capgate-pinsites-1103 (review of capgate: only 5 of ~100 ``pin_memory=True`` sites were gated, the rest could run a cudaHostAlloc on a cache miss beside
another thread's graph recording -- the 230ba invalidation class). ``gated_pin`` / ``gated_pin_if`` are the one gated form of
``ctor(..., pin_memory=...)``; every runtime site of the serving path now goes through them. This file (1) pins the helpers' behaviour with the real CaptureGate
and (2) is the COVERAGE LIST: a static scan of ``python/flliper`` -- any ``pin_memory=<not a literal False>`` keyword that is not in the named boot / other-feature
list below fails the test, so a new un-gated runtime site cannot slip in again (name it here with the reason, or use ``gated_pin``).

``Tensor.pin_memory()`` METHOD calls are covered by the ``install_foreign_guard`` wrapper (test_formhp_capgate_cover_1103).
CPU only; the real CaptureGate; the constructor is a recorder (no real pinned allocation)."""
from __future__ import annotations

import ast
import os
import threading
import time

import pytest

import flliper
from flliper.srt import formhp_capture_gate as cg
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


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


def _recorder():
    calls = []

    def ctor(*a, **kw):
        calls.append((a, kw))
        return ("tensor", a, kw)

    return ctor, calls


def _in_thread(fn):
    out = {}

    def run():
        out["r"] = fn()
        out["t"] = time.monotonic()

    th = threading.Thread(target=run, name="prefill-side", daemon=True)
    th.start()
    return th, out


def test_gated_pin_passes_the_arguments_and_forces_pin_memory():
    ctor, calls = _recorder()
    r = cg.gated_pin(ctor, (4, 8), dtype="u8", what="x.y")
    assert calls == [(((4, 8),), {"dtype": "u8", "pin_memory": True})] and r[0] == "tensor"


def test_a_foreign_pinned_alloc_waits_out_a_capture_and_is_named_the_capturing_thread_passes():
    ctor, calls = _recorder()
    with _Capture() as cap:
        th, out = _in_thread(lambda: cg.gated_pin(ctor, 8, what="arena_pool.bind"))
        th.join(0.4)
        assert th.is_alive() and not calls, "the pinned allocation ran beside the capture (it would have invalidated it)"
        assert any("arena_pool.bind" in w for w, _t, _c, _ms in cg.CAPTURE_GATE.named())
        cap.rel.set()
        th.join(5)
    assert not th.is_alive() and len(calls) == 1
    with cg.CAPTURE_GATE.capture():                                      # the recording thread itself: never held off, no deadlock
        cg.gated_pin(ctor, 8, what="own")
    assert len(calls) == 2


def test_gated_pin_if_takes_the_gate_only_for_a_true_flag():
    ctor, calls = _recorder()
    with _Capture() as cap:
        th, out = _in_thread(lambda: cg.gated_pin_if(False, ctor, 8, what="cpu_only"))
        th.join(1.0)
        assert not th.is_alive() and calls == [((8,), {"pin_memory": False})], "a plain (not pinned) allocation must never wait on a capture"
        th2, out2 = _in_thread(lambda: cg.gated_pin_if(True, ctor, 8, what="pinned"))
        th2.join(0.4)
        assert th2.is_alive(), "a pinned allocation ran beside the capture"
        cap.rel.set()
        th2.join(5)
    assert not th2.is_alive() and calls[-1] == ((8,), {"pin_memory": True})


def test_the_gate_costs_microseconds_outside_a_capture():
    ctor, _calls = _recorder()
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        cg.gated_pin_if(True, ctor, 8, what="cost")
    us = (time.perf_counter() - t0) / n * 1e6
    assert us < 200.0, us        # ~1-3 us in practice; the bound only catches a lock that waits when nothing records


#: ``path relative to python/flliper/srt`` (python/flliper for the rest) -> the functions whose ``pin_memory=`` keyword is NOT gated, with the reason:
#: BOOT / INIT ONLY (host pools, probes and buffers created once before serving: ``__init__`` / ``init_*`` / ``bind``-time), OR a feature that is not on the
#: Form B serving path (LoRA, multimodal_gen, video, DeepSeek-V4, NPU, kv_canary; the barlink transports' runtime paths are gated, see below).
_NOT_GATED = {
    # both while the experts are loaded and looked at, before the first graph is recorded
    "layers/quantization/gguf_rows.py": ["fill"],
    "layers/moe/formhp_rows_check.py": ["parts"],
    "debug_utils/index_race_guard.py": ["__init__"],
    "disaggregation/encode_server.py": ["_assemble_global_cache_cpu"],
    # barlink (review follow-up): the host-staged collective fallbacks (barlink.py _get_host_bufs / all_gather / all_to_all_single / broadcast), the UCX staging
    # slots / pool, the lazy arms of the BAR1 / device status polls and the liveness buffer are RUNTIME paths and ARE gated now (gated_pin). What stays here is
    # boot / probe only: the transfer-matrix buffers are allocated in the constructor, byte_proof_all is the boot-time byte-proof probe.
    "distributed/device_communicators/barlink_bar1.py": ["byte_proof_all"],
    "distributed/device_communicators/barlink_matrix.py": ["__init__"],
    "formhp_graph_window.py": ["__init__"],
    # called while the round engine is built, before the first graph is recorded (formhp_construct)
    "formhp_l2pf.py": ["_prepare_ahead"],
    # a partner card's process: its main thread allocates here before it records its graphs, on that same thread
    "formhp_peer_pfgraph.py": ["_prepare"],
    "formhp_peer_warm.py": ["torch_ops"],
    # the gate's own helper: gated_pin / gated_pin_if / pinned_empty call it while they hold the gate, nobody else does (the test below)
    "formhp_pin_fallback.py": ["alloc_pinned_or_pageable"],
    "formhp_mtp_cache.py": ["__init__"],          # nemochonk-422b-1225: made while the MTP head is loaded, before the first capture
    "formhp_graphclock.py": ["__init__"],
    "formhp_peer_graph.py": ["__init__"],
    "jit_kernel/dsv4/compress.py": ["generate", "generate_legacy", "generate_online"],
    "jit_kernel/dsv4/compress_old.py": ["_generate_online", "generate"],
    "kv_canary/req_to_expected_token_ids_manager.py": ["compute_req_all_ids_info", "populate_req_to_expected_token_ids"],
    "kv_canary/runner/future_tensor.py": ["device_to_host"],
    "layers/attention/deepseek_v4_backend.py": ["_move_to_device"],
    "layers/attention/deepseek_v4_backend_hip_radix.py": ["_move_to_device"],
    "layers/attention/fi_graph_split.py": ["__init__"],
    "layers/attention/qwen_sparse_attn_backend.py": ["init_cuda_graph_state"],
    # a V100's loader is made at a round boundary of that card's own process, on the thread that records its graphs: nothing is being recorded beside it
    "layers/moe/formhp_bufswap_peer.py": ["__init__"],
    # v100-1224: the boot's check of the put that asks the door early (door_early_selftest): inside CudaGraphBackend.bind_put_grid, before the first graph is recorded, and never again
    "layers/moe/formhp_graph_ops.py": ["scratch"],
    # item 12: ``read`` (slotquar_diag) allocates inside ``with CAPTURE_GATE.foreign("slotquar_diag")`` -- gated by the context manager, which this scan does not see
    "layers/moe/formhp_swap_cascade.py": ["__init__", "read"],
    "layers/moe/formhp_window_launch.py": ["__init__"],
    # own process (V100 peer under the V100 venv, `python -I`, must not import flliper); built before its first armed round, no foreign capture
    "layers/moe/formhp_v100_peer.py": ["_ack_stage"],
    "layers/moe/moe_runner/deep_gemm.py": ["pre_permute_deepep_normal_to_deep_gemm"],
    "layers/quantization/gguf_path_census.py": ["alloc"],
    "lora/backend/chunked_backend.py": ["_build_req_seg_indptr", "_get_permutation", "_get_segments_info", "prepare_lora_batch"],
    "lora/backend/torch_backend.py": ["prepare_lora_batch"],
    "lora/backend/triton_backend.py": ["prepare_lora_batch"],
    "lora/layers.py": ["__init__", "set_lora_info"],
    "managers/overlap_utils.py": ["__init__"],
    "mem_cache/memory_pool_host.py": ["__init__", "get_dummy_flat_data_page", "init_kv_buffer"],
    "mem_cache/pool_host/mha.py": ["get_dummy_flat_data_page", "init_kv_buffer"],
    "mem_cache/pool_host/mla.py": ["get_dummy_flat_data_page", "init_kv_buffer"],
    "mem_cache/qsa_pool_host.py": ["__init__"],
    "mem_cache/storage/eic/eic_storage.py": ["__init__"],
    "mem_cache/storage/mooncake_store/embedding_cache_controller.py": ["__init__", "create"],
    "model_executor/model_runner_kv_cache_mixin.py": ["_kv_sess_attach_host_pool", "_wl_attach_spill_host_pool"],
    "model_loader/loader.py": ["device_loading_context"],
    "models/deepseek_ocr.py": ["isin_list"],
    # one counter object a card, made with the model
    "models/ml5_mxfp8.py": ["__init__"],
    "models/qwen4_exp_ple_decode_pread.py": ["__init__"],
    "models/qwen4_exp_ple_table.py": ["_staging_for", "allocate_ple_host_table"],
    "multimodal_gen/runtime/cache/conditioning.py": ["snapshot_tensor"],
    "multimodal_gen/runtime/disaggregation/transport/buffer.py": ["__init__"],
    "multimodal_gen/runtime/loader/fsdp_load.py": ["shard_model"],
    "multimodal_gen/runtime/managers/memory_managers/component_resident_strategies.py": ["capture", "release_to_snapshot"],
    "multimodal_gen/runtime/managers/memory_managers/layerwise_offload.py": ["_initialize"],
    "pdflip/d_row_fence.py": ["__init__"],
    "rigmon/card_probe.py": ["_bench_h2d_d2h", "_bench_h2d_d2h_latency", "_measure_one_pair", "_staged_pipelined_gbs", "measure_pair_matrix"],
    "speculative/dflash_solo_pool.py": ["_init_sync_free_state"],
    "speculative/dspark_components/dspark_block_accept_estimator.py": ["_host_to_device_async"],
    "speculative/formhp_round_record.py": ["__init__"],
    "speculative/formhp_verify_rowmask.py": ["__init__"],
    "state_capturer/base.py": ["__init__"],
    "utils/offloader.py": ["__init__", "_create_cpu_data", "_empty_strided_like", "_move_param_to_cpu", "maybe_offload_to_cpu", "update_param"],
    "video_enhance/probes.py": ["probe_transfer"],
}


#: who takes the helper with the way out without gated_pin, because it holds the gate already (a second one would only nest): the file, and the call of the gate that is around every such allocation
_HOLD_THE_GATE = {
    "srt/layers/moe/formhp_copy_ahead.py": "_gated",                       # (``_to_host``, only ever called while ``begin_window`` holds it)
    "srt/layers/moe/formhp_v100_bytes.py": "CAPTURE_GATE.foreign",         # (``fetch``, once a shape)
}


def _always_held(tree, name, gate):
    """Whether every call of ``name`` in this file lies inside ``with <gate>(...)``, or in a function of which the same is true."""
    nodes = list(ast.walk(tree))
    calls = [n for n in nodes if isinstance(n, ast.Call) and ast.unparse(n.func).split(".")[-1] == name]
    held = [n for n in nodes if isinstance(n, ast.With) and any(isinstance(i.context_expr, ast.Call) and ast.unparse(i.context_expr.func) == gate for i in n.items)]
    funcs = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    around = lambda c, those: [n for n in those if n.lineno <= c.lineno <= n.end_lineno]
    for c in calls:
        if not around(c, held):
            inner = min(around(c, funcs), key=lambda f: f.end_lineno - f.lineno, default=None)
            if inner is None or inner.name == name or not _always_held(tree, inner.name, gate):
                return False
    return bool(calls)


def _scan():
    root = os.path.dirname(os.path.dirname(os.path.abspath(flliper.__file__)))      # .../python
    base = os.path.join(root, "flliper")
    srt = os.path.join(base, "srt")
    found = {}
    for dp, _dn, fn in os.walk(base):
        for f in fn:
            if not f.endswith(".py") or f == "formhp_capture_gate.py":
                continue
            path = os.path.join(dp, f)
            try:
                src = open(path, encoding="utf-8").read()
                if "pin_memory=" not in src:
                    continue
                tree = ast.parse(src)
            except (SyntaxError, UnicodeDecodeError, OSError):
                continue
            rel = os.path.relpath(path, srt) if path.startswith(srt + os.sep) else os.path.relpath(path, base)
            funcs = [(n.lineno, n.end_lineno, n.name) for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for n in ast.walk(tree):
                if isinstance(n, ast.Call):
                    for k in n.keywords:
                        if k.arg == "pin_memory" and not (isinstance(k.value, ast.Constant) and k.value.value is False):
                            enc = [x for x in funcs if x[0] <= n.lineno <= x[1]]
                            name = min(enc, key=lambda x: x[1] - x[0])[2] if enc else "<module>"
                            found.setdefault(rel, set()).add(name)
    return found


def test_every_pinned_allocation_of_the_serving_path_is_gated_or_named():
    found = _scan()
    new = {rel: sorted(fs - set(_NOT_GATED.get(rel, ()))) for rel, fs in found.items() if fs - set(_NOT_GATED.get(rel, ()))}
    assert not new, ("un-gated ``pin_memory=`` allocation(s): use formhp_capture_gate.gated_pin / gated_pin_if (a cudaHostAlloc beside another thread's graph "
                     "recording invalidates it), or name the site in _NOT_GATED with the reason (boot-only / not on the serving path): %r" % (new,))


def test_the_pinned_pools_helper_is_only_called_inside_the_gate():
    """``alloc_pinned_or_pageable`` is on the list above because its callers hold the gate: formhp_capture_gate, and those that hold it by themselves, every one looked at."""
    root = os.path.dirname(os.path.abspath(flliper.__file__))
    callers = set()
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            path = os.path.join(dp, f)
            if f.endswith(".py") and f not in ("formhp_capture_gate.py", "formhp_pin_fallback.py") and "alloc_pinned_or_pageable(" in open(path, encoding="utf-8", errors="replace").read():
                callers.add(os.path.relpath(path, root))
    assert callers == set(_HOLD_THE_GATE)
    for rel, gate in _HOLD_THE_GATE.items():
        src = open(os.path.join(root, rel), encoding="utf-8").read()
        assert _always_held(ast.parse(src), "alloc_pinned_or_pageable", gate), rel
        assert not _always_held(ast.parse(src.replace(f"with {gate}(", "with nothing(")), "alloc_pinned_or_pageable", gate), rel        # (the check itself: without the gate it is red)


def test_the_named_list_has_no_stale_entries():
    found = _scan()
    stale = {rel: sorted(set(fs) - found.get(rel, set())) for rel, fs in _NOT_GATED.items() if set(fs) - found.get(rel, set())}
    assert not stale, ("entries of _NOT_GATED that no longer exist (the site was gated or removed -- drop the entry): %r" % (stale,))
