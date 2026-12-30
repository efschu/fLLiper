"""GPU parity for WP16 (skip unless CUDA). PREPARED FOR THE NEXT WINDOW, never run.

Run each class on the card it is meant for, one card per process, inside a gpuq
window (the 5090 is NOT a LLM card since 23.10.: book it through the plan):

    CUDA_VISIBLE_DEVICES=<5090 nvml> pytest -q <this file> -k "Sm12x"
    CUDA_VISIBLE_DEVICES=<any card>  pytest -q <this file> -k "GatherOnGpu"

Every test prints one greppable line ``FORMHP-WP16 <name> ... PASS|FAIL``.

* GatherOnGpu (any CUDA card): the REAL ``gptq_marlin_repack`` output
  (production ``prepare_moe_nvfp4_layer_for_marlin_inplace``) is inverted with
  the gather implementation on the card; the result must equal the checkpoint
  bytes bit for bit, and the time per layer wave is printed (the number that
  decides whether the torch gather is good enough until the fused kernel).
* Sm12xHostPrefill (5090): one MoE layer of real NF geometry (hidden 2560,
  moe intermediate 640, E experts, top-2) computed three ways from the SAME
  Marlin tensors: (a) Marlin W4A16 ``fused_marlin_moe``; (b) Marlin -> native
  scratch -> flashinfer ``cutlass_fused_moe`` W4A4 (``native_cutlass_moe``);
  (c) an fp32 dequantisation reference. Bounds: (a) cos >= 0.999, rel <= 2e-2;
  (b) cos >= 0.98, rel <= 0.20 (PROVISIONAL, as the per-arch test); and (b)
  against the same call on the native tensors built DIRECTLY from the
  checkpoint must be bit-identical (the conversion is exact). Also the wall
  time of the scratch conversion against the cutlass call, per layer.
"""

import time
import types
import unittest

import pytest

try:
    import torch

    from flliper.test.ci.ci_register import register_cpu_ci
except RuntimeError as _import_err:  # pragma: no cover - leak-dependent
    pytest.skip(f"import chain: {_import_err}", allow_module_level=True)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

H, I, G, TOPK = 2560, 640, 16, 2
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _problem(e=8, m=32, seed=1025):
    g = torch.Generator().manual_seed(seed)
    sc = lambda *s: torch.randint(0, 127, s, generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)  # noqa: E731
    p = types.SimpleNamespace(
        e=e, m=m,
        w13=torch.randint(0, 256, (e, 2 * I, H // 2), generator=g, dtype=torch.uint8),
        w2=torch.randint(0, 256, (e, H, I // 2), generator=g, dtype=torch.uint8),
        s13=(torch.rand(e, 2 * I, H // G, generator=g) * 3 + 0.5).to(torch.float8_e4m3fn),
        s2=(torch.rand(e, H, I // G, generator=g) * 3 + 0.5).to(torch.float8_e4m3fn),
        gs13=torch.rand(e, generator=g) * 4e-4 + 2e-5,
        gs2=torch.rand(e, generator=g) * 4e-4 + 2e-5,
        x=(torch.randn(m, H, generator=g) * 0.5).to(torch.bfloat16),
        logits=torch.randn(m, e, generator=g),
    )
    w, ids = torch.topk(torch.softmax(p.logits, -1), TOPK, dim=-1)
    p.topk_w, p.topk_ids = w / w.sum(-1, keepdim=True), ids
    del sc
    return p


def _marlin_layer(p, dev):
    from flliper.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin_inplace

    layer = torch.nn.Module()
    layer.quant_config = types.SimpleNamespace(group_size=G)
    layer.moe_runner_config = types.SimpleNamespace(is_gated=True)
    layer.intermediate_size_per_partition = I
    layer.params_dtype = torch.bfloat16
    P = lambda t: torch.nn.Parameter(t.to(dev).clone(), requires_grad=False)  # noqa: E731
    layer.w13_weight, layer.w2_weight = P(p.w13), P(p.w2)
    layer.w13_weight_scale, layer.w2_weight_scale = P(p.s13), P(p.s2)
    layer.w13_weight_scale_2, layer.w2_weight_scale_2 = P(p.gs13), P(p.gs2)
    prepare_moe_nvfp4_layer_for_marlin_inplace(layer)
    return layer


def _dequant(w, s, gs):
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(w.shape[0], -1).long()
    return E2M1[codes] * s.float().repeat_interleave(G, dim=1) * float(gs)


def _reference(p):
    xf = p.x.float()
    ref = torch.zeros(p.m, H)
    for e in range(p.e):
        w1 = _dequant(p.w13[e, :I], p.s13[e, :I], p.gs13[e])
        w3 = _dequant(p.w13[e, I:], p.s13[e, I:], p.gs13[e])
        w2 = _dequant(p.w2[e], p.s2[e], p.gs2[e])
        out = (torch.nn.functional.silu(xf @ w1.T) * (xf @ w3.T)) @ w2.T
        for k in range(TOPK):
            sel = p.topk_ids[:, k] == e
            ref[sel] += p.topk_w[sel, k : k + 1] * out[sel]
    return ref


def _score(name, out, ref, cos_min, rel_max):
    out = out.float().cpu()
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    rel = ((out - ref).norm() / ref.norm()).item()
    ok = cos >= cos_min and rel <= rel_max and bool(torch.isfinite(out).all())
    print(f"FORMHP-WP16 {name} cos={cos:.6f} rel={rel:.4e} {'PASS' if ok else 'FAIL'}")
    return ok, cos, rel


def _timed(fn, iters=20):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


@unittest.skipUnless(torch.cuda.is_available(), "GPU test: needs a CUDA device")
class GatherOnGpu(unittest.TestCase):
    def test_real_repack_output_inverts_bit_exactly_and_is_timed(self):
        from flliper.srt.layers.quantization import nvfp4_expert_layouts as L

        dev = torch.device("cuda", torch.cuda.current_device())
        p = _problem(e=16)
        layer = _marlin_layer(p, dev)
        mb = L.MarlinExpertBlock.from_layer(layer)
        nb = L.native_block_from_checkpoint(p.w13, p.w2, p.s13, p.s2, p.gs13, p.gs2)
        back = L.marlin_to_native(mb, impl="gather")
        for name in ("w13", "w2", "s13", "s2"):
            a, b = getattr(nb, name).view(torch.uint8), getattr(back, name).view(torch.uint8).cpu()
            self.assertTrue(torch.equal(a, b), name)
        # the reference forward equals the kernel's bytes too (pins gptq_marlin_repack on this card)
        mine = L.native_to_marlin(nb)
        self.assertTrue(torch.equal(mine.w13.view(torch.uint8), mb.w13.cpu().view(torch.uint8)))
        ms = _timed(lambda: L.marlin_to_native(mb, impl="gather"))
        per_expert_us = ms / 16 * 1e3
        wave = 134 * (ms / 16)
        print(f"FORMHP-WP16 gather-on-gpu device={torch.cuda.get_device_name(dev)!r} experts=16 ms={ms:.3f} "
              f"us/expert={per_expert_us:.1f} host-tier-layer(134)={wave:.2f}ms chunk(48 layers)={wave * 48:.0f}ms PASS")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12, "sm_12x card needed"
)
class Sm12xHostPrefill(unittest.TestCase):
    def test_marlin_scratch_native_w4a4_against_marlin_w4a16_and_the_reference(self):
        from flliper.srt.layers.moe import formhp_host_prefill_arith as A
        from flliper.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
        from flliper.srt.layers.quantization import nvfp4_expert_layouts as L
        from flliper.srt.layers.quantization.marlin_utils_fp4 import nvfp4_marlin_global_scale_1d

        dev = torch.device("cuda", torch.cuda.current_device())
        p = _problem(e=8, m=32)
        ref = _reference(p)
        layer = _marlin_layer(p, dev)
        x, ids, w = p.x.to(dev), p.topk_ids.to(dev), p.topk_w.to(dev)
        a16 = fused_marlin_moe(
            x, layer.w13_weight, layer.w2_weight, layer.w13_weight_scale, layer.w2_weight_scale,
            p.logits.to(dev), w, ids.to(torch.int32),
            w1_global_scale=nvfp4_marlin_global_scale_1d(layer.w13_weight_scale_2),
            w2_global_scale=nvfp4_marlin_global_scale_1d(layer.w2_weight_scale_2),
            workspace=layer.workspace, num_bits=4, is_k_full=True,
        )
        ok16, _, _ = _score("marlin-w4a16", a16, ref, 0.999, 2e-2)

        mb = L.MarlinExpertBlock.from_layer(layer)
        mb.gs13_f32, mb.gs2_f32 = p.gs13.to(dev), p.gs2.to(dev)  # the fp32 sidecar the store keeps
        in13 = (p.x.float().abs().amax() / (448.0 * 6.0)).to(dev)
        in2 = torch.tensor(8.0 / (448.0 * 6.0), device=dev)  # calibration stand-in, as the per-arch test
        scratch = A.convert_for_prefill(mb)
        a4_scratch = A.native_cutlass_moe(x, scratch, ids, w, in13, in2)
        ok4, _, _ = _score("marlin-scratch-native-w4a4", a4_scratch, ref, 0.98, 0.20)

        direct = L.native_block_from_checkpoint(p.w13, p.w2, p.s13, p.s2, p.gs13, p.gs2)
        direct = L.NativeExpertBlock(*(getattr(direct, f).to(dev) for f in ("w13", "w2", "s13", "s2", "gs13", "gs2")))
        a4_direct = A.native_cutlass_moe(x, direct, ids, w, in13, in2)
        same = torch.equal(a4_scratch, a4_direct)
        print(f"FORMHP-WP16 scratch-vs-direct bit-identical={same} {'PASS' if same else 'FAIL'}")

        conv_ms = _timed(lambda: A.convert_for_prefill(mb))
        call_ms = _timed(lambda: A.native_cutlass_moe(x, scratch, ids, w, in13, in2))
        print(f"FORMHP-WP16 timing experts=8 convert_ms={conv_ms:.3f} cutlass_call_ms={call_ms:.3f} (M={p.m}; the real "
              "prefill call has M=8192 and 134 experts: scale the conversion by 16.75x, not the call)")
        self.assertTrue(ok16 and ok4 and same)


if __name__ == "__main__":
    unittest.main()
