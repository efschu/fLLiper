"""GPU numerics of the per-architecture NVFP4 MoE experts (skip unless CUDA).

PREPARED FOR THE NEXT SWITCH WINDOW -- nothing here has run on a GPU yet (the
desk had no card when it was written). Run each class on the card it is meant
for, one card per process, inside a gpuq window:

    CUDA_VISIBLE_DEVICES=<3080 nvml> pytest -q <this file> -k "Sm8x or Resolution"
    CUDA_VISIBLE_DEVICES=<5090 nvml> pytest -q <this file> -k "Sm12x or Resolution"
    # cross-architecture (both cards visible, not exclusive):
    CUDA_VISIBLE_DEVICES=<5090>,<3080> pytest -q <this file> -k CrossArch

Every test prints one greppable line
``NVFP4-MOE-PER-ARCH <name> device=... cc=... cos=... rel=... PASS|FAIL``.

Geometry is the real Qwen3.8-Flash-Next expert (hidden 2560, moe intermediate
640, group 16, gated SiLU), 8 experts, top-2, 32 tokens. Reference: E2M1 x E4M3
block scale x per-expert fp32 global, fp32 math, from the SAME bf16 input.

* sm_8x  : Marlin FP4 W4A16 (``prepare_moe_nvfp4_layer_for_marlin_inplace`` +
           ``fused_marlin_moe``, the path of test_pdflip_nvfp4_marlin_moe_metal_h68b
           plus the per-arch table). Pass: cos >= 0.999, rel <= 2e-2.
* sm_12x : native W4A4 (``flashinfer cutlass_fused_moe`` with exactly the
           tensors ``ModelOptNvFp4FusedMoEMethod.process_weights_after_loading``
           builds for the flashinfer_cutlass backend: w13 as [up, gate], swizzled
           block scales, g1/g2 alphas, 1/input_scale). The activations are
           quantized to FP4 as well, so the bound is looser: cos >= 0.98,
           rel <= 0.20 (PROVISIONAL: tighten after the first window).
* CrossArch: the two outputs of one input differ only by the W4A4 activation
           quantization: cos(sm_8x, sm_12x) >= 0.98.
"""

import types
import unittest

import pytest

try:
    import torch
    from flliper.test.ci.ci_register import register_cpu_ci
except RuntimeError as _import_err:  # pragma: no cover - leak-dependent
    pytest.skip(f"import chain: {_import_err}", allow_module_level=True)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

E, H, I, TOPK, M, G = 8, 2560, 640, 2, 32, 16
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _dequant(packed_u8, block_scale_fp8, global_scale):
    lo = (packed_u8 & 0x0F).long()
    hi = (packed_u8 >> 4).long()
    codes = torch.stack((lo, hi), dim=-1).reshape(packed_u8.shape[0], -1)
    return E2M1[codes] * block_scale_fp8.float().repeat_interleave(G, dim=1) * float(global_scale)


def _problem(seed=1025):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), generator=g, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, I // 2), generator=g, dtype=torch.uint8)
    s13 = (torch.rand(E, 2 * I, H // G, generator=g) * 3 + 0.5).to(torch.float8_e4m3fn)
    s2 = (torch.rand(E, H, I // G, generator=g) * 3 + 0.5).to(torch.float8_e4m3fn)
    # checkpoint magnitude: 2.4e-5 .. 4.2e-4 (measured); gate == up per expert (measured)
    gs13 = torch.rand(E, generator=g) * 4e-4 + 2e-5
    gs2 = torch.rand(E, generator=g) * 4e-4 + 2e-5
    x = (torch.randn(M, H, generator=g) * 0.5).to(torch.bfloat16)
    logits = torch.randn(M, E, generator=g)
    topk_w, topk_ids = torch.topk(torch.softmax(logits, -1), TOPK, dim=-1)
    topk_w = topk_w / topk_w.sum(-1, keepdim=True)
    return types.SimpleNamespace(
        w13=w13, w2=w2, s13=s13, s2=s2, gs13=gs13, gs2=gs2, x=x, logits=logits,
        topk_w=topk_w, topk_ids=topk_ids,
    )


def _reference(p):
    xf = p.x.float()
    ref = torch.zeros(M, H)
    for e in range(E):
        w1 = _dequant(p.w13[e, :I], p.s13[e, :I], p.gs13[e])
        w3 = _dequant(p.w13[e, I:], p.s13[e, I:], p.gs13[e])
        w2e = _dequant(p.w2[e], p.s2[e], p.gs2[e])
        out_e = (torch.nn.functional.silu(xf @ w1.T) * (xf @ w3.T)) @ w2e.T
        for k in range(TOPK):
            sel = p.topk_ids[:, k] == e
            ref[sel] += p.topk_w[sel, k : k + 1] * out_e[sel]
    return ref


def _score(name, dev, out, ref, cos_min, rel_max):
    out = out.float().cpu()
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    rel = ((out - ref).norm() / ref.norm()).item()
    ok = cos >= cos_min and rel <= rel_max and bool(torch.isfinite(out).all())
    cc = ".".join(map(str, torch.cuda.get_device_capability(dev)))
    print(f"NVFP4-MOE-PER-ARCH {name} device={torch.cuda.get_device_name(dev)!r} cc={cc} "
          f"cos={cos:.6f} rel={rel:.4e} {'PASS' if ok else 'FAIL'}")
    return ok, cos, rel


def run_marlin_w4a16(p, dev):
    from flliper.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
    from flliper.srt.layers.quantization.marlin_utils_fp4 import (
        nvfp4_marlin_global_scale_1d,
        prepare_moe_nvfp4_layer_for_marlin_inplace,
    )

    layer = torch.nn.Module()
    layer.quant_config = types.SimpleNamespace(group_size=G)
    layer.moe_runner_config = types.SimpleNamespace(is_gated=True)
    layer.intermediate_size_per_partition = I
    layer.params_dtype = torch.bfloat16

    def P(t):
        return torch.nn.Parameter(t.to(dev), requires_grad=False)

    layer.w13_weight, layer.w2_weight = P(p.w13), P(p.w2)
    layer.w13_weight_scale, layer.w2_weight_scale = P(p.s13), P(p.s2)
    layer.w13_weight_scale_2, layer.w2_weight_scale_2 = P(p.gs13), P(p.gs2)
    prepare_moe_nvfp4_layer_for_marlin_inplace(layer)
    return fused_marlin_moe(
        p.x.to(dev), layer.w13_weight, layer.w2_weight,
        layer.w13_weight_scale, layer.w2_weight_scale,
        p.logits.to(dev), p.topk_w.to(dev), p.topk_ids.to(dev).to(torch.int32),
        w1_global_scale=nvfp4_marlin_global_scale_1d(layer.w13_weight_scale_2),
        w2_global_scale=nvfp4_marlin_global_scale_1d(layer.w2_weight_scale_2),
        workspace=layer.workspace, num_bits=4, is_k_full=True,
    )


def run_native_w4a4(p, dev):
    """flashinfer cutlass_fused_moe with the tensors process_weights_after_loading
    builds for the flashinfer_cutlass backend (modelopt_quant.py)."""
    from flashinfer.fused_moe import cutlass_fused_moe
    from flashinfer.fused_moe.core import ActivationType

    from flliper.srt.layers.quantization.modelopt_quant import _compute_gemm1_alphas
    from flliper.srt.layers.quantization.utils import swizzle_blockscale

    with torch.cuda.device(dev):
        # load_up_proj_weight_first: FlashInfer CUTLASS wants w13 as [up, gate]
        w13 = torch.cat([p.w13[:, I:], p.w13[:, :I]], dim=1).contiguous().to(dev)
        s13 = torch.cat([p.s13[:, I:], p.s13[:, :I]], dim=1).contiguous()
        in_scale13 = (p.x.float().abs().amax() / (448.0 * 6.0)).to(dev)
        # the intermediate activation's global scale is a calibration value in a
        # real checkpoint (input_scale); a fixed generous bound here
        in_scale2 = torch.tensor(8.0 / (448.0 * 6.0), device=dev)
        g1, _ = _compute_gemm1_alphas(p.gs13.to(dev), in_scale13, True)
        g2 = (in_scale2 * p.gs2.to(dev)).to(torch.float32)
        quant_scales = [
            (1.0 / in_scale13).to(torch.float32),
            swizzle_blockscale(s13).view(torch.int32),
            g1.to(torch.float32).expand(E).contiguous(),
            (1.0 / in_scale2).to(torch.float32),
            swizzle_blockscale(p.s2).view(torch.int32),
            g2,
        ]
        out = torch.empty(M, H, dtype=torch.bfloat16, device=dev)
        return cutlass_fused_moe(
            output=out,
            input=p.x.to(dev),
            token_selected_experts=p.topk_ids.to(dev).to(torch.int),
            token_final_scales=p.topk_w.to(dev),
            fc1_expert_weights=w13.view(torch.long),
            fc2_expert_weights=p.w2.to(dev).view(torch.long),
            output_dtype=torch.bfloat16,
            quant_scales=quant_scales,
            input_sf=None,
            activation_type=ActivationType.Swiglu,
        )[0]


def _caps():
    return [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]


@unittest.skipUnless(torch.cuda.is_available(), "GPU test: needs a CUDA device")
class ResolutionOnThisCard(unittest.TestCase):
    def test_resolution_matches_the_card(self):
        from flliper.srt.layers.quantization import nvfp4_moe_per_arch as pa

        dev = torch.cuda.current_device()
        cap = torch.cuda.get_device_capability(dev)
        c = pa.resolve_nvfp4_moe_backend(cap, "auto", offload_active=False)
        want = "marlin" if cap[0] in (8, 9) else "flashinfer_cutlass" if cap[0] == 12 else "auto"
        print(f"NVFP4-MOE-PER-ARCH resolution cc={cap} -> {c.backend} ({c.reason})")
        self.assertEqual(c.backend, want)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (8, 9),
    "sm_8x/sm_90 card needed",
)
class Sm8xMarlinFp4(unittest.TestCase):
    def test_marlin_w4a16_matches_the_dequant_reference(self):
        dev = torch.device("cuda", torch.cuda.current_device())
        p = _problem()
        ok, cos, rel = _score("sm8x-marlin-w4a16", dev, run_marlin_w4a16(p, dev), _reference(p), 0.999, 2e-2)
        self.assertTrue(ok, (cos, rel))


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12,
    "sm_12x card needed",
)
class Sm12xNativeW4A4(unittest.TestCase):
    def test_native_w4a4_matches_the_dequant_reference(self):
        dev = torch.device("cuda", torch.cuda.current_device())
        p = _problem()
        ok, cos, rel = _score("sm12x-native-w4a4", dev, run_native_w4a4(p, dev), _reference(p), 0.98, 0.20)
        self.assertTrue(ok, (cos, rel))


@unittest.skipUnless(
    torch.cuda.is_available()
    and any(c[0] in (8, 9) for c in _caps() or [])
    and any(c[0] == 12 for c in _caps() or []),
    "needs one sm_8x and one sm_12x card visible",
)
class CrossArch(unittest.TestCase):
    def test_marlin_on_sm8x_and_native_on_sm12x_agree(self):
        caps = _caps()
        d8 = torch.device("cuda", next(i for i, c in enumerate(caps) if c[0] in (8, 9)))
        d12 = torch.device("cuda", next(i for i, c in enumerate(caps) if c[0] == 12))
        p = _problem(seed=7)
        with torch.cuda.device(d8):
            o8 = run_marlin_w4a16(p, d8).float().cpu()
        o12 = run_native_w4a4(p, d12).float().cpu()
        cos = torch.nn.functional.cosine_similarity(o8.flatten(), o12.flatten(), dim=0).item()
        rel = ((o8 - o12).norm() / o8.norm()).item()
        print(f"NVFP4-MOE-PER-ARCH cross-arch sm8x-vs-sm12x cos={cos:.6f} rel={rel:.4e} "
              f"{'PASS' if cos >= 0.98 else 'FAIL'}")
        self.assertGreaterEqual(cos, 0.98)


if __name__ == "__main__":
    unittest.main()
