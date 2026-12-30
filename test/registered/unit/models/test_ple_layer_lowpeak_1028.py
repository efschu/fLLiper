# SPDX-License-Identifier: Apache-2.0
"""formhp-plepeak-1028 (FLLIPER_FORMHP_PLE_LOWPEAK): ``Qwen4ExpPLELayer.forward`` held every [rows, hc*hidden] intermediate to the
return -- key, value, key_normed, query_normed, gated_value, gated_value_normed (the caller's frame kept the short conv's input alive through
the conv), the conv output, the sum, its ``zeros_like`` and the ``where`` result, plus the embeddings: 9.5 copies of 20 KiB per row at 4 x 2560 bf16.
``_forward_lowpeak`` runs the same operations in the same order (``mul_`` / ``add_`` / ``masked_fill_`` on tensors the forward created,
the conv input handed over and released after the cat). CPU only. Pinned:
  * BIT-IDENTICAL output and conv state vs the statements of 1006b2227 (``legacy_forward`` below, verbatim) and vs the switch OFF, fp32 and
    bf16, compared as raw bits (NaN / -0.0 safe): one request, several (packed), a track snapshot, target verify with invalid rows, padded
    physical rows, the decode fast path, an invalid row on an extend;
  * the MEASURED peak of the whole layer (LivePeak: live bytes of every storage the forward creates; the caller's hidden states ignored)
    at 4096 and 16384 rows, one request and packed: legacy 9.5 U, low-peak <= the plan's booking ``ple_short_conv_transient_mib``
    (3 U + index + windows) and within 1.25 of it -- the booking is the whole layer's peak now, not only the conv's;
  * the switch is registered ON and selects the forward.
Norms in the peak test: the CUDA path is ``grouped_gemma_rmsnorm`` with ONE fresh output (out=None); the CPU fallback's fp32 temporaries do not
exist there, so the peak test runs a one-output stand-in. The projections likewise allocate their output only.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import math
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import flliper.srt.models.qwen4_exp as q
from flliper.srt.layers import hc_mix_transient as tr
from flliper.srt.models.qwen4_exp import _pad_token_rows, ple_wait_scope
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

MIB = 1 << 20
K, DIL = 4, 3
S = (K - 1) * DIL


# ---- the statements of 1006b2227 ``Qwen4ExpPLELayer.forward``, verbatim ----------------------------------------------------------
def legacy_forward(
    self,
    hidden_states: torch.Tensor,
    forward_batch,
    batch,
) -> torch.Tensor:
    hidden_states = hidden_states[: batch.processed_tokens]
    if self._prefetch_state is not None:
        embeddings = self._consume_prefetched_embeddings(forward_batch)
    else:
        with ple_wait_scope():
            embeddings = self.ple_embedding(batch, forward_batch)
    key, _ = self.key_proj(embeddings)
    value, _ = self.value_proj(embeddings)
    token_count = hidden_states.shape[0]
    hidden_size = self.hidden_size
    hc_count = self.hc_count
    if hidden_states.shape[-1] != hc_count * hidden_size:
        raise RuntimeError(
            "PLE hidden size does not match its hyper-connection layout: "
            f"expected {hc_count * hidden_size}, got {hidden_states.shape[-1]}"
        )
    key = key.reshape(token_count, hc_count, hidden_size)
    query = hidden_states.reshape(token_count, hc_count, hidden_size)
    key_normed = self._apply_ple_norm(self.norm_key, key)
    query_normed = self._apply_ple_norm(self.norm_query, query)
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True)
    gate = gate / math.sqrt(hidden_size)
    fused_gate_value = False
    if batch.use_decode_fast_path:
        from flliper.kernels.ops.qwen4_ple import (
            can_fuse_qwen4_gate_value,
            fused_qwen4_gate_value,
        )

        fused_gate_value = can_fuse_qwen4_gate_value(gate, value)
    if fused_gate_value:
        gated_value = fused_qwen4_gate_value(gate, value)
    else:
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gate = torch.sigmoid(gate)
        gated_value = gate * value.unsqueeze(-2)
    gated_value_normed = self._apply_ple_norm(self.norm_conv, gated_value)
    gated_value = gated_value.flatten(-2)
    gated_value_normed = gated_value_normed.flatten(-2)
    conv_output = self._short_conv(
        gated_value_normed,
        forward_batch,
        batch,
    )
    output = gated_value + conv_output
    if not batch.use_decode_fast_path:
        output = torch.where(
            batch.valid_tokens.unsqueeze(-1),
            output,
            torch.zeros_like(output),
        )
    return _pad_token_rows(output, batch.physical_tokens)


# ----------------------------------------------------------------------------------------------------------------------------
class LivePeak(TorchDispatchMode):
    """Peak of the live bytes of every tensor STORAGE created while active (as in test_ple_short_conv_transient_1026.py)."""

    def __init__(self):
        super().__init__()
        self.live = 0
        self.peak = 0
        self._refs = {}

    def ignore(self, t):
        self._refs[t.untyped_storage().data_ptr()] = [10**9, 0]

    def _track(self, t):
        if not isinstance(t, torch.Tensor) or t.numel() == 0:
            return
        key = t.untyped_storage().data_ptr()
        n = self._refs.get(key)
        if n is None:
            self._refs[key] = [1, t.untyped_storage().nbytes()]
            self.live += t.untyped_storage().nbytes()
            self.peak = max(self.peak, self.live)
        else:
            n[0] += 1
        weakref.finalize(t, self._drop, key)

    def _drop(self, key):
        n = self._refs.get(key)
        if n is None:
            return
        n[0] -= 1
        if n[0] <= 0:
            self.live -= n[1]
            del self._refs[key]

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in (out if isinstance(out, (tuple, list)) else (out,)):
            self._track(t)
        return out


class Pool:
    def __init__(self, slots, channels, dtype, intermediate=None):
        g = torch.Generator().manual_seed(4)
        self.cache = torch.randn(slots, channels, S, generator=g).to(dtype)
        self.inter = intermediate

    def short_conv_layer_cache(self, layer_id):
        return self.cache

    def short_conv_layer_intermediate_cache(self, layer_id):
        return self.inter


class Layer:
    """The PLE layer's forward chain on stand-in projections / embedding (the methods are the module's own)."""

    forward = q.Qwen4ExpPLELayer.forward
    _forward_lowpeak = q.Qwen4ExpPLELayer._forward_lowpeak
    _apply_ple_norm = q.Qwen4ExpPLELayer._apply_ple_norm
    _short_conv = q.Qwen4ExpPLELayer._short_conv
    _short_conv_packed = q.Qwen4ExpPLELayer._short_conv_packed
    legacy = legacy_forward

    def __init__(self, hc, hidden, embed, dtype, real_norm=True, compute=True):
        g = torch.Generator().manual_seed(9)
        c = hc * hidden
        self.layer_id, self.hc_count, self.hidden_size = 1, hc, hidden
        self.short_conv_dilation, self.short_conv_state_len, self.conv_channels = DIL, S, c
        self.conv1d = SimpleNamespace(weight=(torch.randn(c, 1, K, generator=g) * 0.3).to(dtype))
        self._prefetch_state = None
        self.ple_lowpeak = True
        if real_norm:
            norms = []
            for _ in range(3):
                n = q.Qwen4ExpPLEGroupedNorm(c, eps=1e-6, group_size=hidden)
                with torch.no_grad():
                    n.weight.copy_(torch.randn(c, generator=g) * 0.2)
                norms.append(n)
            self.norm_key, self.norm_query, self.norm_conv = norms
        else:  # the CUDA kernel's allocation: one fresh output of the input's shape and dtype
            self.norm_key = self.norm_query = self.norm_conv = lambda x: x * 0.5
        if compute:
            wk = (torch.randn(c, embed, generator=g) / math.sqrt(embed)).to(dtype)
            wv = (torch.randn(hidden, embed, generator=g) / math.sqrt(embed)).to(dtype)
            self.key_proj = lambda e: (F.linear(e, wk), None)
            self.value_proj = lambda e: (F.linear(e, wv), None)
        else:  # the projection's allocation only (a [rows, out] output), without the CPU GEMM
            self.key_proj = lambda e: (torch.full((e.shape[0], c), 0.01, dtype=e.dtype), None)
            self.value_proj = lambda e: (torch.full((e.shape[0], hidden), 0.02, dtype=e.dtype), None)
        self.emb = None
        self.ple_embedding = lambda batch, fb: self.emb.clone()


def _batch(lengths, mode=None, valid=None, physical=None, decode_fast=False):
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    lengths_t = torch.tensor(lengths)
    width = int(max(lengths))
    req = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lengths)])
    off = torch.cat([torch.arange(n) for n in lengths])
    total = int(sum(lengths))
    return q._PLEBatch(
        mode=mode or ForwardMode.EXTEND, use_decode_fast_path=decode_fast, physical_tokens=physical or total, processed_tokens=total,
        lengths=lengths_t, row_width=width, req_indices=req, token_offsets=off,
        valid_tokens=valid if valid is not None else torch.ones(total, dtype=torch.bool),
        state_indices=torch.arange(len(lengths)) + 1, ngram_context=None, ngram_eos_token_id=None)


@pytest.fixture
def harness(monkeypatch):
    state = {"pool": None, "track": None}
    monkeypatch.setattr(q, "get_req_to_token_pool", lambda: state["pool"])
    monkeypatch.setattr(q, "_ple_track_targets", lambda fb, b: state["track"])
    monkeypatch.setattr(q, "_ple_turn_rows", lambda fb, kind: None)
    return state


def _bits(t):
    return t.contiguous().view({torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}[t.dtype])


def _run3(harness, lengths, dtype, hc=4, hidden=64, embed=48, track=None, mode=None, inter=None, valid=None, physical=None,
          decode_fast=False, poison=False):
    """(output, conv state, intermediate cache) of the low-peak forward, the switch OFF and the verbatim 1006b2227 statements."""
    g = torch.Generator().manual_seed(21)
    rows = int(sum(lengths))
    phys = physical or rows
    layer = Layer(hc, hidden, embed, dtype)
    layer.emb = torch.randn(rows, embed, generator=g).to(dtype)
    hidden_states = torch.randn(phys, hc * hidden, generator=g).to(dtype)
    if poison:  # a NaN row and a -0.0 element survive bit-for-bit
        hidden_states[0, 3] = float("nan")
        layer.emb[min(1, rows - 1)] = -0.0
    fb = SimpleNamespace(extend_seq_lens_cpu=list(lengths))
    outs = []
    for which in ("low", "off", "legacy"):  # under no_grad, as the model runs (Qwen4Exp forward is no_grad / inference_mode)
        harness["pool"] = Pool(len(lengths) + 3, hc * hidden, dtype, intermediate=None if inter is None else inter.clone())
        harness["track"] = track
        batch = _batch(lengths, mode=mode, valid=valid, physical=physical, decode_fast=decode_fast)
        hs = hidden_states.clone()
        with torch.no_grad():
            if which == "legacy":
                out = layer.legacy(hs, fb, batch)
            else:
                layer.ple_lowpeak = which == "low"
                out = layer.forward(hs, fb, batch)
        assert torch.equal(_bits(hs), _bits(hidden_states)), "the forward wrote into the caller's hidden states"
        outs.append((out, harness["pool"].cache.clone(), None if inter is None else harness["pool"].inter.clone()))
    return outs


def _assert_same(outs):
    (a, sa, ia), *rest = outs
    for b, sb, ib in rest:
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.equal(_bits(a), _bits(b))
        assert torch.equal(_bits(sa), _bits(sb))
        if ia is not None:
            assert torch.equal(_bits(ia), _bits(ib))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("lengths", [[1], [9], [300], [200, 77], [5, 130, 41], [16, 16]])
def test_low_peak_forward_is_bit_identical(harness, dtype, lengths):
    _assert_same(_run3(harness, lengths, dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_padded_physical_rows_and_poisoned_values(harness, dtype):
    _assert_same(_run3(harness, [70, 33], dtype, physical=110, poison=True))
    _assert_same(_run3(harness, [70], dtype, physical=75, poison=True))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_invalid_rows_are_zeroed_exactly_like_where(harness, dtype):
    valid = torch.ones(96, dtype=torch.bool)
    valid[[0, 17, 95]] = False
    outs = _run3(harness, [96], dtype, valid=valid)
    _assert_same(outs)
    out = outs[0][0]
    assert torch.equal(_bits(out[17]), torch.zeros_like(_bits(out[17]))) and bool(out[16].abs().sum() > 0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_track_snapshot_and_target_verify(harness, dtype):
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    _assert_same(_run3(harness, [130], dtype, track=(torch.tensor([3]), torch.tensor([37]))))
    _assert_same(_run3(harness, [60, 70], dtype, track=(torch.tensor([3, 4]), torch.tensor([11, 50]))))
    inter = torch.zeros(4, 8, 256, S).to(dtype)
    valid = torch.tensor([True] * 7 + [False] + [True] * 8)
    outs = _run3(harness, [8, 8], dtype, mode=ForwardMode.TARGET_VERIFY, inter=inter, valid=valid)
    _assert_same(outs)
    assert float(outs[0][2].abs().sum()) > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decode_fast_path(harness, dtype):
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    _assert_same(_run3(harness, [1, 1, 1], dtype, mode=ForwardMode.DECODE, decode_fast=True))


def test_switch_is_registered_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_PLE_LOWPEAK.get() is True


# ----------------------------------------------------------------------------------------------------------------------------
def _layer_peak(harness, lengths, lowpeak):
    hc, hidden, embed = 4, 2560, 2560
    rows = int(sum(lengths))
    layer = Layer(hc, hidden, embed, torch.bfloat16, real_norm=False, compute=False)
    layer.ple_lowpeak = lowpeak
    layer.emb = torch.full((rows, embed), 0.1, dtype=torch.bfloat16)
    hs = torch.full((rows, hc * hidden), 0.3, dtype=torch.bfloat16)
    harness["pool"] = Pool(len(lengths) + 2, hc * hidden, torch.bfloat16)
    harness["track"] = None
    batch = _batch(lengths)
    fb = SimpleNamespace(extend_seq_lens_cpu=list(lengths))
    with LivePeak() as lp:
        lp.ignore(hs)
        lp.ignore(harness["pool"].cache)
        out = layer.forward(hs, fb, batch)
        peak = lp.peak
    assert out.shape == (rows, hc * hidden)
    return peak


PEAKS = {}


@pytest.mark.parametrize("lengths", [[4096], [3000, 1096], [16384], [8192, 4096, 4096]])
def test_measured_layer_peak_before_after_and_booking(harness, lengths):
    rows = int(sum(lengths))
    u = rows * 10240 * 2
    new = _layer_peak(harness, lengths, True)
    old = _layer_peak(harness, lengths, False)
    book = tr.ple_short_conv_transient_mib(rows, 4, 2560, requests=len(lengths)) * MIB
    PEAKS[tuple(lengths)] = (old, new, book)
    print(f"\nPLE-LAYER-PEAK rows={rows} reqs={len(lengths)} legacy={old / MIB:.1f} MiB ({old / rows / 1024:.1f} KiB/row, {old / u:.2f} U) "
          f"lowpeak={new / MIB:.1f} MiB ({new / rows / 1024:.1f} KiB/row, {new / u:.2f} U) booking={book / MIB:.1f} MiB")
    assert old >= 9.4 * u                     # the incident's count: 9.5 copies alive at the where
    assert new <= book, (rows, new / MIB, book / MIB)          # the booking is the whole layer's peak, never under it
    assert book <= 1.25 * new, (rows, new / MIB, book / MIB)   # and not slack
    assert old >= 2.9 * new
