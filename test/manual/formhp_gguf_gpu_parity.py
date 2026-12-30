# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-gguf-1030: GPU parity of the GGUF arena tier call (needs a card + the image's sgl-kernel; run per card).

  ssh -n host "docker run --rm --gpus '\\"device=0\\"' --entrypoint /opt/venv/bin/python \\
      -v /srv/rootfs/srv/flliper/wt-fl-expfmt-gguf-1030:/w \\
      -v /srv/rootfs/models:/models:ro \\
      -e PYTHONPATH=/w/python -w /w flliper:0.1.0-formb208-cu130 -m pytest test/manual/formhp_gguf_gpu_parity.py -q"

Checks on the REAL checkpoint's experts (layer types IQ3_S/IQ4_NL, IQ4_XS/..., ../Q8_0):
* llama arithmetic (default) against an fp64 reference that applies llama.cpp's q8_1 activation quantisation (per 32 values,
  d = amax / 127, q = round(x / d)) to the exact ggml weights -- the kernels' integer dot is exact, the rest is fp32 order;
* dead lanes (-1) add exactly 0 (bitwise equal to the same call with those lanes on slot 0 at weight +0.0);
* a16 (measurement switch) against the exact fp64 reference;
* the wheel's IQ3_S grid marker (G12) and which kernel path each batch size takes.
"""

from __future__ import annotations

import os

import pytest
import torch

SIBLING = "/models/Qwen3.8-Flash-Next-GGUF-unsloth-sibling"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")


def _arena(layer, experts, dev):
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga
    from flliper.srt.expfmt.loaders.gguf import open_checkpoint

    fg.set_boot_checkpoint(SIBLING)
    ck = open_checkpoint(SIBLING)
    projs = [tuple(ck.read_projection(layer, e, p) for p in ("gate_proj", "up_proj", "down_proj")) for e in experts]
    return ga.block_from_projections(projs, device=dev), projs


def _q8_1(x: torch.Tensor) -> torch.Tensor:
    """llama.cpp quantize_q8_1 (per 32 values): d = amax / 127 in fp32, q = roundf(x / d) (half away from zero), d STORED as fp16
    (block_q8_1.ds) -- the values the mmvq / mmq integer dot sees, in fp64."""
    xb = x.double().reshape(*x.shape[:-1], -1, 32)
    amax = xb.abs().amax(-1, keepdim=True).float()
    d32 = amax / 127.0
    v = xb.float() / d32
    q = torch.where(amax == 0, torch.zeros_like(v), torch.sign(v) * torch.floor(v.abs() + 0.5)).double()
    return (q * d32.half().double()).reshape(x.shape)


def _ref(x, projs, ids, w, q8: bool, inter_dtype):
    from flliper.srt.expfmt.formats.gguf import _GgufOps

    T, K = ids.shape
    H = x.shape[1]
    out = torch.zeros((T, H), dtype=torch.float64)
    deq = [tuple(_GgufOps.dequant_projection_float64(p) for p in e) for e in projs]
    for t in range(T):
        for k in range(K):
            s = int(ids[t, k])
            if s < 0:
                continue
            g, u, d = deq[s]
            xt = x[t].double().cpu()
            xq = _q8_1(xt) if q8 else xt
            a, b = xq @ g.T, xq @ u.T
            if inter_dtype is not None:
                a, b = a.to(inter_dtype).double(), b.to(inter_dtype).double()
            h = a * torch.sigmoid(a) * b
            if inter_dtype is not None:
                h = h.to(inter_dtype).double()
            hq = _q8_1(h) if q8 else h
            out[t] += float(w[t, k]) * (hq @ d.T)
    return out


def _case(layer, T, K=10, S=12, seed=0, dead=0.3):
    dev = torch.device("cuda")
    blk, projs = _arena(layer, list(range(40, 40 + S)), dev)
    g = torch.Generator().manual_seed(seed + layer * 1000 + T)
    x = (torch.randn(T, 2560, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.randint(0, S, (T, K), generator=g, dtype=torch.int32)
    ids[torch.rand(T, K, generator=g) < dead] = -1
    w = torch.rand(T, K, generator=g)
    return blk, projs, x, ids, w, dev


@pytest.mark.parametrize("layer", [0, 2, 4])
@pytest.mark.parametrize("T", [1, 2, 6, 40])
def test_llama_matches_q8_1_reference(layer, T):
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    os.environ.pop("FLLIPER_FORMHP_GGUF_ARITH", None)
    blk, projs, x, ids, w, dev = _case(layer, T)
    y = ga.masked_moe(x.to(dev), blk, ids.to(dev), w.to(dev), out_fp32=True).cpu().double()
    ref = _ref(x, projs, ids, w, q8=True, inter_dtype=None)
    exact = _ref(x, projs, ids, w, q8=False, inter_dtype=None)
    scale = exact.abs().max().item() + 1e-30
    err_q8 = (y - ref).abs().max().item() / scale
    err_ex = (y - exact).abs().max().item() / scale
    print(f"layer {layer} types {(blk.t1, blk.t2)} T={T}: rel err vs q8_1-ref {err_q8:.3e}, vs exact {err_ex:.3e}")
    # the integer dot is exact; fp32 summation order remains, and through the chain a rare q8_1 rounding flip of h
    assert err_q8 < 1e-3, err_q8
    assert err_ex < 5e-2, err_ex


@pytest.mark.parametrize("layer", [0, 2, 4])
def test_single_mul_mat_id_matches_q8_1_reference(layer):
    """One mul_mat_id (gate/up) per kernel family against the q8_1 reference: only fp32 summation order may differ."""
    from flliper.srt.expfmt.formats.gguf import _GgufOps
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    dev = torch.device("cuda")
    blk, projs = _arena(layer, list(range(40, 48)), dev)
    for T in (1, 3, 200):
        g = torch.Generator().manual_seed(T)
        x = (torch.randn(T, 2560, generator=g) * 0.5).to(torch.bfloat16).float()
        ids = torch.randint(0, 8, (T, 2), generator=g, dtype=torch.int32)
        rt = ga._Routing(ids.to(dev), blk.num_experts)
        y = ga._mul_mat_id(x.to(dev), blk.w13, blk.t1, 2 * blk.inter, 2, T, rt).cpu().double()
        W = [torch.cat([_GgufOps.dequant_projection_float64(p[0]), _GgufOps.dequant_projection_float64(p[1])]) for p in projs]
        worst = 0.0
        for i in range(min(2 * T, 24)):
            t_, k_ = i // 2, i % 2
            r = W[int(ids[t_, k_])] @ _q8_1(x[t_].double())
            worst = max(worst, ((y[i] - r).abs().max() / r.abs().max()).item())
        print(f"layer {layer} T={T} kernel {ga.kernel_for(blk.t1, T, 8, 2)}: single mul_mat_id rel err {worst:.2e}")
        assert worst < 1e-5, worst


@pytest.mark.parametrize("layer", [0, 4])
def test_dead_lanes_add_exact_zero(layer):
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    blk, _projs, x, ids, w, dev = _case(layer, 6)
    live = ids >= 0
    y1 = ga.masked_moe(x.to(dev), blk, ids.to(dev), w.to(dev), out_fp32=True)
    y2 = ga.masked_moe(x.to(dev), blk, torch.where(live, ids, 0).to(dev), torch.where(live, w, 0.0).to(dev), out_fp32=True)
    assert torch.equal(y1, y2)
    y3 = ga.masked_moe(x.to(dev), blk, ids.to(dev), w.to(dev), out_fp32=True)
    assert torch.equal(y1, y3)  # deterministic


def test_a16_switch_matches_exact():
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    blk, projs, x, ids, w, dev = _case(0, 3)
    os.environ["FLLIPER_FORMHP_GGUF_ARITH"] = "a16"
    try:
        y = ga.masked_moe(x.to(dev), blk, ids.to(dev), w.to(dev), out_fp32=True).cpu().double()
    finally:
        del os.environ["FLLIPER_FORMHP_GGUF_ARITH"]
    exact = _ref(x, projs, ids, w, q8=False, inter_dtype=None)
    err = (y - exact).abs().max().item() / (exact.abs().max().item() + 1e-30)
    print(f"a16 rel err vs exact {err:.3e}")
    assert err < 1e-4, err


def test_report_kernel_paths():
    import torch as _t

    has_grid = hasattr(_t.ops.sgl_kernel, "ggml_iq3s_grid_ggml")
    cc = _t.cuda.get_device_capability()
    from flliper.srt.layers.quantization import gguf as fa

    print(f"sm_{cc[0]}{cc[1]}: wheel IQ3_S grid marker {'present' if has_grid else 'ABSENT (G12 guard routes IQ3_S)'}; "
          f"IQ-MMQ ready: {[t for t in (20, 21, 23) if fa._iq_mmq_ready(t)]}")
