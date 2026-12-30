# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufdec-1031: a GGUF tier call with dead lanes takes the lane-skipping IQ-MMQ for I-quant projections at decode.

formb225 bs1 (T 8 verify rows x K 10): the NF ffn_down (IQ4_NL) went to the wheel mmvq ``ggml_moe_a8_vec`` -- no lane skip,
one single-warp CTA per output row and lane: 2560 x 80 = 204 800 CTAs per layer on every tier, although a tier owns ~1/3 of
the lanes; 3080 peer ``compute_layer_us`` 443 (NVFP4 Marlin 60). Now a masked call (Form B tier) takes ``iq_mmq`` for an
I-quant at every m when the JIT is ready and K is aligned; Q8_0 / K types and unmasked calls keep their rule; the switch
``FLLIPER_FORMHP_GGUF_DECODE_MMQ=0`` restores the old one. CPU only: the kernels are recorders, the routing is real.
"""

from __future__ import annotations

import os

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.jit_kernel import gguf_iq_mmq_policy as pol  # noqa: E402
from flliper.srt.expfmt.kernel_impl import gguf_arena as GA  # noqa: E402
from flliper.srt.layers.quantization import gguf as fa  # noqa: E402

IQ3_S, IQ4_NL, IQ4_XS, Q8_0, Q4_K = 21, 20, 23, 8, 12
H, I, E, T, K = 2560, 640, 150, 8, 10


@pytest.fixture
def ready(monkeypatch):
    """Every I-quant JIT kernel built (as on the rig after prepare_types)."""
    monkeypatch.setattr(fa, "_iq_mmq_ready", lambda t: int(t) in pol.IQ_MMQ_TYPES)
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_DECODE_MMQ", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_LANE_SKIP", raising=False)


def test_masked_iquant_down_takes_iq_mmq_at_decode(ready):
    assert GA.decode_mmq_on()
    assert GA.kernel_for(IQ4_NL, T, E, K, masked=True, cols=I) == "iq_mmq"
    assert GA.kernel_for(IQ4_XS, 1, E, K, masked=True, cols=H) == "iq_mmq"
    # unmasked (every lane live, the llama.cpp case): the old speed rule
    assert GA.kernel_for(IQ4_NL, T, E, K, cols=I) == "mmvq"
    # not an I-quant: unchanged (mmvq at small m, wheel mmq above 64)
    assert GA.kernel_for(Q8_0, T, E, K, masked=True, cols=I) == "mmvq"
    assert GA.kernel_for(Q4_K, 100, E, K, masked=True, cols=H) == "mmq"
    # K not on the JIT's alignment (IQ4_NL: 128): mmvq
    assert GA.kernel_for(IQ4_NL, T, E, K, masked=True, cols=600) == "mmvq"
    # IQ3_S keeps G12's own branch (wheel grid old -> iq_mmq anyway, or mmvq with a fixed wheel when unmasked)
    assert GA.kernel_for(IQ3_S, T, E, K, masked=True, cols=H) == "iq_mmq"


def test_switch_off_and_jit_not_ready_keep_mmvq(ready, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_DECODE_MMQ", "0")
    assert not GA.decode_mmq_on()
    assert GA.kernel_for(IQ4_NL, T, E, K, masked=True, cols=I) == "mmvq"
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_DECODE_MMQ")
    monkeypatch.setattr(fa, "_iq_mmq_ready", lambda t: False)
    assert GA.kernel_for(IQ4_NL, T, E, K, masked=True, cols=I) == "mmvq"


def test_grid_limit_still_applies(ready):
    huge_e = pol.CUDA_MAX_GRID_Y * pol.IQ_MOE_MMQ_BLOCK_SIZE  # padded routing past grid.y
    assert GA.kernel_for(IQ4_NL, T, huge_e, K, masked=True, cols=I) == "mmvq"


def _block(t13=IQ3_S, t2=IQ4_NL, S=6):
    w13 = torch.zeros((S, 2 * I, GA._rb(t13, H)), dtype=torch.uint8)
    w2 = torch.zeros((S, H, GA._rb(t2, I)), dtype=torch.uint8)
    return GA.GgufArenaBlock(w2=w2, t1=t13, t3=t13, t2=t2, w13=w13)


def _recorders(monkeypatch):
    calls = []

    def vec(x, w, ids, top_k, t, rows, tokens):
        calls.append(("mmvq", int(t), int(top_k), int(tokens), ids.clone()))
        return torch.zeros((tokens * top_k, rows), dtype=torch.float32)

    class _Iq:
        @staticmethod
        def moe_a8(x, w, st, ex, n, t, rows, top_k, tokens):
            calls.append(("iq_mmq", int(t), int(top_k), int(tokens), None))
            return torch.full((tokens * top_k, rows), 1.0, dtype=torch.float32)  # unwritten skipped rows would read 1

    aligned_on = []

    def aligned(self, block):
        aligned_on.append(self.ids_live.clone())
        return (torch.zeros(4, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32))

    monkeypatch.setattr(fa, "ggml_moe_a8_vec", vec, raising=False)  # the CPU venv has no wheel binding
    monkeypatch.setattr(fa, "_iq_mmq_mod", _Iq)
    monkeypatch.setattr(GA._Routing, "aligned", aligned)
    return calls, aligned_on


def test_tier_call_routes_gate_up_and_down_through_the_lane_skipping_kernel(ready, monkeypatch):
    calls, aligned_on = _recorders(monkeypatch)
    blk = _block()
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, blk.num_experts, (T, K), generator=g)
    ids[:, ::3] = -1  # lanes owned by another tier
    w = torch.rand((T, K), generator=g)
    x = torch.randn((T, H), generator=g, dtype=torch.float32).to(torch.bfloat16)
    out = GA.masked_moe(x, blk, ids, w, out_fp32=True)
    assert out.shape == (T, H)
    assert [c[0] for c in calls] == ["iq_mmq", "iq_mmq"]  # gate+up (w13), then the down: no mmvq left
    assert calls[1][2:4] == (1, T * K)  # the down: one lane per row, T*K rows
    # the alignment ran on the live routing: dead lanes are -1 there (the kernel skips them)
    assert len(aligned_on) == 2 and torch.equal(aligned_on[0], torch.where(ids >= 0, ids, -1).to(torch.int32))
    # a dead lane contributes an exact 0 even though the recorder wrote 1 into every row: the zeroing after the kernels
    live_w = torch.where(ids >= 0, w, torch.zeros(()))
    assert torch.allclose(out, live_w.sum(1, keepdim=True).expand(T, H), rtol=0, atol=1e-6)


def test_q8_0_down_layer_keeps_mmvq_and_the_old_switch_restores_everything(ready, monkeypatch):
    calls, _ = _recorders(monkeypatch)
    blk = _block(t2=Q8_0)
    ids = torch.zeros((T, K), dtype=torch.int64)
    ids[:, 1] = -1
    x = torch.zeros((T, H), dtype=torch.bfloat16)
    GA.masked_moe(x, blk, ids, torch.ones((T, K)), out_fp32=True)
    assert [c[0] for c in calls] == ["iq_mmq", "mmvq"]  # IQ3_S gate/up skip lanes, the Q8_0 down is not an I-quant
    calls.clear()
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_DECODE_MMQ", "0")
    GA.masked_moe(x, _block(t13=IQ4_XS), ids, torch.ones((T, K)), out_fp32=True)
    assert [c[0] for c in calls] == ["mmvq", "mmvq"]  # the pre-1031 decode
    assert int(calls[0][4].min()) >= 0  # mmvq reads every lane's id: dead lanes on slot 0
