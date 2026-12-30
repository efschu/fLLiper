# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-PFEXPERTS), no kernel starts on the cards before it has run on the MODEL'S OWN weights at the model's size, judged by the function the start uses.

``PFX_REAL`` = a file with experts of three layers out of the checkpoint ({(layer, expert, projection, field): tensor}, written); without it these tests are skipped.
The tree's own conversion lays them into a Marlin arena, the kernels' own text runs on the host (test_formhp_qwen_pfexperts_1223), and
  * formhp_pfexperts.selftest -- the start's verdict -- passes;
  * value by value the result is that of the same arithmetic in torch, as far as BF16 activations and results let it: that separates a wrong kernel from a wrong rule."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.quantization import nvfp4_expert_layouts as L  # noqa: E402
from test_formhp_qwen_pfexperts_1223 import build, px  # noqa: E402,F401 -- the fixtures

FILE = os.environ.get("PFX_REAL", "")
pytestmark = pytest.mark.skipif(not os.path.isfile(FILE), reason="PFX_REAL names no file with the model's experts")


def arena_of(layer):
    d = torch.load(FILE, map_location="cpu", weights_only=True)
    es = sorted({k[1] for k in d if k[0] == layer})
    get = lambda p, f: torch.stack([d[(layer, e, p, f)] for e in es])  # noqa: E731
    both = lambda f: torch.cat((get("gate_proj", f), get("up_proj", f)), dim=1)  # noqa: E731
    assert torch.equal(get("gate_proj", "weight_scale_2"), get("up_proj", "weight_scale_2"))     # one global scale for the fused matrix, as the arena keeps it
    return L.native_to_marlin(L.native_block_from_checkpoint(both("weight"), get("down_proj", "weight"), both("weight_scale"), get("down_proj", "weight_scale"),
                                                             get("gate_proj", "weight_scale_2"), get("down_proj", "weight_scale_2"))), len(es)


def as_marlin(arena, K):
    """Marlin's rounding: BF16 behind each product and behind the activation, the sum in FP32."""
    dense = {}

    def f(x, ids, weight):
        out = torch.zeros(x.shape)
        for e in torch.unique(ids[ids >= 0]).tolist():
            if e not in dense:
                eye = [torch.eye(n, dtype=torch.float32) for n in (int(arena.w13.shape[1]) * 16, int(arena.w2.shape[1]) * 16)]
                lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
                k, i = eye[0].shape[0], eye[1].shape[0]

                def full(w, s, gs, n, kk):
                    nat = L.weight_marlin_to_native(w[None], n, kk)[0]
                    return lut[torch.stack((nat & 15, nat >> 4), -1).view(n, kk).long()] * L.scales_marlin_to_rowmajor(s[None], n, kk // 16)[0].float().repeat_interleave(16, -1) * \
                        L.global_scale_marlin_to_f32(gs)

                dense[e] = full(arena.w13[e], arena.s13[e], arena.gs13[e], 2 * i, k), full(arena.w2[e], arena.s2[e], arena.gs2[e], k, i)
            w1, w2 = dense[e]
            r, j = torch.nonzero(ids == e, as_tuple=True)
            i = w1.shape[0] // 2
            gu = (x[r].float() @ w1.t()).to(torch.bfloat16).float()
            h = (torch.nn.functional.silu(gu[:, :i]) * gu[:, i:]).to(torch.bfloat16).float()
            out.index_add_(0, r, ((h @ w2.t()) * weight[r, j].float()[:, None]).to(torch.bfloat16).float())
        return out.to(torch.bfloat16)

    return f


@pytest.mark.parametrize("layer", [0, 23, 47])
def test_the_starts_verdict_on_the_models_own_experts(px, layer):  # noqa: F811
    PX, run = px
    arena, n = arena_of(layer)
    assert PX.K.unfit_block(arena) is None and n == PX.TEST_EXPERTS
    marlin = as_marlin(arena, PX.K)
    ok, said = PX.selftest(arena, list(range(n)), 10, "cpu", marlin, 96)
    print(f"layer {layer}: {'PASSED' if ok else 'FAILED'} {said}")
    assert ok, said
    x, ids, weight = PX.rows_as_in_operation(64, list(range(n)), 10, 2560, 0.3, "cpu", 77)
    got = PX.compute(x, arena, ids, weight, torch.empty(x.shape, dtype=torch.float32))
    want, _terms = PX.K.reference(x, arena, ids, weight, dtype=torch.float64)
    far = lambda t: float((t.double() - want).norm() / want.norm())  # noqa: E731
    print(f"layer {layer}: off by {far(got):.2e} of the result, Marlin's rounding {far(marlin(x, ids, weight)):.2e}")
    assert far(got) <= 1.05 * far(marlin(x, ids, weight)) and far(got) < 2.0 ** -7
