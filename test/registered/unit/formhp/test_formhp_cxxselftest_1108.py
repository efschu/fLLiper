# SPDX-License-Identifier: Apache-2.0
"""formhp-cxxselftest-1108. CPU only.

NF Form B boots 1108_090627 (c44d2fa27) and 1108_104739 (2cfdde218), like 1102_145213 and 1103_041522 before: a CXXLOOP tail recording
ended ``cudaErrorStreamCaptureInvalidated`` (FORMHP-GRAPHPOOL capture failed at capture_end; SELFTEST INVALID "#1006 CUDA-GRAPH SLOT SHAPE
MISMATCH ... no pairwise mismatch found. Original: ... previous error during capture"), RECORD-READS: capture valid after aten op copy_,
INVALIDATED after the next op slice (the first view of fill_from), runtime peek 0. Cause: ``ModelRunner._ensure_rope_cache_for_batch`` read
the ropebound device flag (``take_bad_positions`` -> ``flag.item()``) on every 32nd forward with ``is_extend()`` BEFORE its own capture
guard, and ``is_extend()`` is True for TARGET_VERIFY -- the DFlash draft runner's block forward inside the recording. The raising
``_local_scalar_dense`` is never counted by the probe (it notes an op after ``func`` returned), the ``except Exception: pass`` swallowed it.
"""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch


def _runner(monkeypatch, reads, raise_exc=None):
    from flliper.srt.layers import fused_qk_rmsnorm_rope_gate as fq
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lc
    from flliper.srt.model_executor.model_runner import ModelRunner

    def take(reset=True, where=""):
        reads.append(where)
        if raise_exc is not None:
            raise raise_exc
        return 0

    monkeypatch.setattr(fq, "take_bad_positions", take)
    monkeypatch.setattr(fq, "poll_bad_positions", lambda where="": take(where=where))   # formhp-ropelazy-fix-1108: the hook reads without a sync
    monkeypatch.setattr(lc, "any_installed", lambda: False)  # only the ropebound block is under test
    r = object.__new__(ModelRunner)
    r._rope_bound_tick = 0
    return r, ModelRunner._ensure_rope_cache_for_batch


def _fb(mode):
    return types.SimpleNamespace(forward_mode=mode, seq_lens_cpu=None, seq_lens=None, spec_info=None, mrope_positions=None,
                                 multimodal_inputs=None)


def _no_capture(monkeypatch, capturing=False, recording=None):
    from flliper.srt.speculative import formhp_round_record as rr

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(rr, "active", lambda: recording)


def test_prefill_pass_excludes_target_verify():
    from flliper.srt.model_executor.forward_batch_info import ForwardMode
    from flliper.srt.model_executor.model_runner import rope_bad_pos_prefill_pass

    assert ForwardMode.TARGET_VERIFY.is_extend()  # the trap: sglang's is_extend admits the verify / draft block forward
    assert not rope_bad_pos_prefill_pass(ForwardMode.TARGET_VERIFY)
    assert not rope_bad_pos_prefill_pass(ForwardMode.DECODE)
    assert rope_bad_pos_prefill_pass(ForwardMode.EXTEND)
    assert rope_bad_pos_prefill_pass(ForwardMode.MIXED)
    # a stub without is_target_verify (older test doubles) keeps the is_extend answer
    assert rope_bad_pos_prefill_pass(types.SimpleNamespace(is_extend=lambda: True))


def test_target_verify_forwards_never_read_the_flag(monkeypatch):
    """RED on 2cfdde218: 64 TARGET_VERIFY forwards (the draft runner's decode rounds) took the device read twice."""
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    _no_capture(monkeypatch)
    reads = []
    r, ensure = _runner(monkeypatch, reads)
    for _ in range(64):
        ensure(r, _fb(ForwardMode.TARGET_VERIFY))
    assert reads == []
    assert r._rope_bound_tick == 64  # the no-mirror bound still counts every forward


def test_every_32nd_prefill_pass_reads_by_its_own_count(monkeypatch):
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    _no_capture(monkeypatch)
    reads = []
    r, ensure = _runner(monkeypatch, reads)
    for i in range(200):
        # interleaved verify forwards do not move the prefill count
        ensure(r, _fb(ForwardMode.TARGET_VERIFY if i % 3 else ForwardMode.EXTEND))
    n_prefill = len([i for i in range(200) if i % 3 == 0])
    assert len(reads) == n_prefill // 32 and reads and all(w == "the prefill passes up to here" for w in reads)


def test_no_read_under_a_stream_capture(monkeypatch):
    """RED on 2cfdde218: the read ran before the capture guard (cudaErrorStreamCaptureUnsupported -> capture invalidated)."""
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    _no_capture(monkeypatch, capturing=True)
    reads = []
    r, ensure = _runner(monkeypatch, reads)
    for _ in range(96):
        ensure(r, _fb(ForwardMode.EXTEND))
    assert reads == []


def test_no_read_inside_a_cxxloop_recording(monkeypatch):
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    _no_capture(monkeypatch, capturing=False, recording=object())
    reads = []
    r, ensure = _runner(monkeypatch, reads)
    for _ in range(96):
        ensure(r, _fb(ForwardMode.EXTEND))
    assert reads == []


def test_a_failing_read_is_named_once_never_raised(monkeypatch, caplog):
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    _no_capture(monkeypatch)
    reads = []
    r, ensure = _runner(monkeypatch, reads, raise_exc=RuntimeError("boom"))
    with caplog.at_level(logging.WARNING):
        for _ in range(96):
            ensure(r, _fb(ForwardMode.EXTEND))
    assert len(reads) == 3
    named = [rec for rec in caplog.records if "FORMHP-ROPE-BOUND read failed" in rec.getMessage()]
    assert len(named) == 1 and "boom" in named[0].getMessage()


# ---- #1006: the label names a shape defect only when a pair differs ------------------------------------------------------------------


def _registry(monkeypatch, exc):
    from flliper.srt.model_executor import cuda_graph_buffer_registry as reg

    def boom(dsts, srcs):
        raise exc

    monkeypatch.setattr(reg, "_grouped_foreach_copy_", boom)
    r = reg.CudaGraphBufferRegistry(device=torch.device("meta"), max_bs=4, max_num_tokens=32)
    r.register_slot(reg.GraphSlot(name="input_ids", shape_fn=lambda bs, nt: (nt,), dtype=torch.int64, axis="tokens"))
    return r


def test_1006_capture_error_is_not_called_a_shape_mismatch(monkeypatch):
    r = _registry(monkeypatch, RuntimeError("CUDA error: operation failed due to a previous error during capture"))
    fb = types.SimpleNamespace(input_ids=torch.empty(16, dtype=torch.int64, device="meta"))
    with pytest.raises(RuntimeError) as ei:
        r.fill_from(fb, raw_bs=2, padded_bs=2, raw_num_tokens=16, padded_num_tokens=16)
    msg = str(ei.value)
    assert msg.startswith("#1006 CUDA-GRAPH SLOT COPY FAILED") and "SHAPE MISMATCH" not in msg
    assert "no pairwise mismatch found" in msg and "previous error during capture" in msg


def test_1006_real_shape_mismatch_keeps_its_label(monkeypatch):
    r = _registry(monkeypatch, RuntimeError("output with shape [16] doesn't match the broadcast shape [15]"))
    fb = types.SimpleNamespace(input_ids=torch.empty(15, dtype=torch.int64, device="meta"))
    with pytest.raises(RuntimeError) as ei:
        r.fill_from(fb, raw_bs=2, padded_bs=2, raw_num_tokens=16, padded_num_tokens=16)
    msg = str(ei.value)
    assert msg.startswith("#1006 CUDA-GRAPH SLOT SHAPE MISMATCH") and "input_ids: dst(16,) <- src(15,)" in msg
