"""WP16: NVFP4 expert layouts (native / Marlin / ggml) and their exact conversions.

CPU only. The Marlin side is pinned against the PRODUCTION preparation
(``prepare_moe_nvfp4_layer_for_marlin_inplace`` with the pure-torch repack
injected), so the inverse inverts what the offload store really holds, not a
copy of it. One test reads a REAL expert (layer 3, expert 7) of the NVIDIA
NVFP4 export from safetensors (3 + 3 tensors, ~2.6 MiB) and is skipped when the
checkpoint is not mounted.
"""

import os
import types
from unittest import mock

import pytest

try:
    import torch

    from flliper.srt.layers.quantization import marlin_utils_fp4 as M
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as L
    from flliper.srt.layers.quantization import nvfp4_marlin_inplace as mi
    from flliper.srt.layers.quantization import nvfp4_native_mixed as nm
    from flliper.test.ci.ci_register import register_cpu_ci
except RuntimeError as _import_err:  # pragma: no cover - leak-dependent
    pytest.skip(f"import chain: {_import_err}", allow_module_level=True)

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

CKPT = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _scales(g, *shape):
    """Finite non-negative E4M3 codes only (0..126), the representable set."""
    return torch.randint(0, 127, shape, generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)


def _problem(e=3, h=128, i=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(
        w13=torch.randint(0, 256, (e, 2 * i, h // 2), generator=g, dtype=torch.uint8),
        w2=torch.randint(0, 256, (e, h, i // 2), generator=g, dtype=torch.uint8),
        s13=_scales(g, e, 2 * i, h // 16),
        s2=_scales(g, e, h, i // 16),
        gs13=torch.rand(e, generator=g) * 4e-4 + 2e-5,
        gs2=torch.rand(e, generator=g) * 4e-4 + 2e-5,
    )


def _native(p):
    return L.native_block_from_checkpoint(p["w13"], p["w2"], p["s13"], p["s2"], p["gs13"], p["gs2"])


def _production_marlin(p, h, i):
    """The production Marlin preparation on CPU (pure-torch repack injected)."""
    layer = torch.nn.Module()
    layer.quant_config = types.SimpleNamespace(group_size=16)
    layer.moe_runner_config = types.SimpleNamespace(is_gated=True)
    layer.intermediate_size_per_partition = i
    layer.params_dtype = torch.bfloat16
    P = lambda t: torch.nn.Parameter(t.clone(), requires_grad=False)  # noqa: E731
    layer.w13_weight, layer.w2_weight = P(p["w13"]), P(p["w2"])
    layer.w13_weight_scale, layer.w2_weight_scale = P(p["s13"]), P(p["s2"])
    layer.w13_weight_scale_2, layer.w2_weight_scale_2 = P(p["gs13"]), P(p["gs2"])
    M.prepare_moe_nvfp4_layer_for_marlin_inplace(
        layer,
        device=torch.device("cpu"),
        repack=lambda b_q_weight, perm, size_k, size_n, num_bits: mi._ref_repack(b_q_weight, size_k, size_n),
        make_workspace=lambda device, n: torch.zeros(8, dtype=torch.int),
    )
    return L.MarlinExpertBlock.from_layer(layer)


def _same(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


# ---------------------------------------------------------------------------
# Marlin <-> native
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h,i", [(128, 64), (256, 128)])
def test_forward_reference_equals_the_production_preparation(h, i):
    p = _problem(e=3, h=h, i=i)
    prod = _production_marlin(p, h, i)
    mine = L.native_to_marlin(_native(p))
    for name in ("w13", "w2", "s13", "s2"):
        assert _same(getattr(prod, name), getattr(mine, name)), name
    # production keeps the processed bf16 global scale as [E, 1]
    assert _same(prod.gs13, mine.gs13) and _same(prod.gs2, mine.gs2)


@pytest.mark.parametrize("impl", ["ref", "gather"])
@pytest.mark.parametrize("h,i", [(128, 64), (256, 128)])
def test_inverse_of_the_production_tensors_is_bit_exact(impl, h, i):
    p = _problem(e=3, h=h, i=i, seed=h)
    nb = _native(p)
    back = L.marlin_to_native(_production_marlin(p, h, i), impl=impl)
    for name in ("w13", "w2", "s13", "s2"):
        assert _same(getattr(nb, name), getattr(back, name)), name
    # without the fp32 sidecar the global scale is the bf16-rounded one (what W4A16 decode multiplies by)
    want = nb.gs13.to(torch.bfloat16).to(torch.float32)
    assert torch.equal(back.gs13, want)
    assert ((back.gs13 - nb.gs13).abs() / nb.gs13).max() <= 2**-8


def test_gather_equals_reference_and_the_sidecar_is_exact():
    p = _problem(e=4, h=256, i=128, seed=5)
    mb = L.native_to_marlin(_native(p))
    a, b = L.marlin_to_native(mb, impl="ref"), L.marlin_to_native(mb, impl="gather")
    for name in ("w13", "w2", "s13", "s2"):
        assert _same(getattr(a, name), getattr(b, name)), name
    assert torch.equal(a.gs13, p["gs13"]) and torch.equal(b.gs2, p["gs2"])  # fp32 sidecar: exact


def test_subset_conversion_matches_the_full_conversion_in_the_requested_order():
    p = _problem(e=5, h=128, i=64, seed=9)
    mb = L.native_to_marlin(_native(p))
    full = L.marlin_to_native(mb)
    ids = [4, 0, 2]
    sub = L.marlin_to_native(mb, ids=ids)
    assert sub.num_experts == 3
    for name in ("w13", "w2", "s13", "s2", "gs13", "gs2"):
        assert _same(getattr(sub, name), getattr(full, name)[ids]), name


def test_every_representable_scale_code_round_trips_in_both_directions():
    codes = torch.arange(127, dtype=torch.uint8)
    s = codes.repeat(128 * 4 // 127 + 1)[: 128 * 4].reshape(128, 4)  # [N=128, K/16=4]
    s = s.view(torch.float8_e4m3fn)
    assert L.scales_representable(s)
    m = L.scales_rowmajor_to_marlin(s.unsqueeze(0))
    for impl in ("ref", "gather"):
        assert _same(L.scales_marlin_to_rowmajor(m, 128, 4, impl).squeeze(0), s), impl
    # and the LUT pair is a bijection on the 127 codes
    fwd, inv = L._scale_luts()
    assert torch.equal(inv[fwd[:127].long()], torch.arange(127, dtype=torch.uint8))
    assert not L.scales_representable(torch.tensor([0x80], dtype=torch.uint8).view(torch.float8_e4m3fn))
    assert not L.scales_representable(torch.tensor([0x7F], dtype=torch.uint8).view(torch.float8_e4m3fn))


def test_scale_inverse_agrees_with_the_dense_flip_converter():
    g = torch.Generator().manual_seed(3)
    rows, kb = 256, 8
    s = _scales(g, 1, rows, kb)
    m = L.scales_rowmajor_to_marlin(s)
    dense = mi.scales_marlin_to_native(m[0], rows, kb)  # swizzled (dense in-place flip converter)
    assert _same(L.swizzle_blockscale_batched(s)[0], dense)


def test_swizzle_equals_production_and_inverts():
    from flliper.srt.layers.quantization.utils import swizzle_blockscale

    g = torch.Generator().manual_seed(4)
    s = _scales(g, 3, 256, 12)
    with mock.patch.object(torch.Tensor, "cuda", lambda self, *a, **k: self):
        prod = swizzle_blockscale(s)
    mine = L.swizzle_blockscale_batched(s)
    assert _same(prod, mine)
    assert _same(nm.swizzle_128x4(s[0]), mine[0])
    assert _same(L.unswizzle_blockscale_batched(mine, 256, 12), s)
    # padding (non-multiple rows/cols) matches production as well
    s2 = _scales(g, 2, 130, 6)
    with mock.patch.object(torch.Tensor, "cuda", lambda self, *a, **k: self):
        prod2 = swizzle_blockscale(s2)
    assert _same(prod2, L.swizzle_blockscale_batched(s2))
    assert _same(L.unswizzle_blockscale_batched(prod2, 130, 6), s2)


def test_global_scale_chain():
    g = torch.rand(64, generator=torch.Generator().manual_seed(1)) * 4e-4 + 2e-5
    proc = L.global_scale_f32_to_marlin(g)
    assert proc.dtype == torch.bfloat16 and tuple(proc.shape) == (64, 1)
    # equals the production processing of the bf16 checkpoint value
    assert torch.equal(proc.reshape(-1), M.nvfp4_marlin_process_global_scale(g.to(torch.bfloat16)))
    back = L.global_scale_marlin_to_f32(proc)
    assert torch.equal(back, g.to(torch.bfloat16).to(torch.float32))
    assert torch.equal(L.global_scale_marlin_to_f32(proc.reshape(-1)), back)


def test_gate_up_order_follows_the_backend():
    p = _problem(e=2)
    nb = _native(p)
    i = nb.inter
    # native (CUTLASS) holds [up, gate]; the checkpoint / Marlin hold [gate, up]
    assert torch.equal(nb.w13[:, :i], p["w13"][:, i:])
    assert torch.equal(nb.w13[:, i:], p["w13"][:, :i])
    mb = L.native_to_marlin(nb)
    gate_only = L.weight_native_to_marlin(p["w13"])
    assert _same(mb.w13, gate_only)


def test_cutlass_quant_scales_match_process_weights_after_loading_recipe():
    p = _problem(e=3)
    nb = _native(p)
    in13, in2 = torch.tensor(0.002), torch.tensor(0.004)
    qs = nb.cutlass_quant_scales(in13, in2)
    assert len(qs) == 6
    assert qs[1].dtype == torch.int32 and qs[1].numel() * 4 == nb.s13.numel()
    assert torch.allclose(qs[0], 1 / in13) and torch.allclose(qs[3], 1 / in2)
    assert torch.allclose(qs[2], in13 * p["gs13"]) and torch.allclose(qs[5], in2 * p["gs2"])
    assert tuple(qs[2].shape) == (3,) and tuple(qs[5].shape) == (3,)


def test_block_sizes_are_the_expert_bytes_the_design_uses():
    # real NF expert: 2.637 MiB per expert-layer (design 2.3), weights + scales
    e, h, i = 2, 2560, 640
    nb = L.NativeExpertBlock(
        w13=torch.zeros(e, 2 * i, h // 2, dtype=torch.uint8),
        w2=torch.zeros(e, h, i // 2, dtype=torch.uint8),
        s13=torch.zeros(e, 2 * i, h // 16, dtype=torch.uint8).view(torch.float8_e4m3fn),
        s2=torch.zeros(e, h, i // 16, dtype=torch.uint8).view(torch.float8_e4m3fn),
        gs13=torch.zeros(e),
        gs2=torch.zeros(e),
    )
    per_expert = (nb.nbytes() - 2 * e * 4) / e
    assert abs(per_expert / 2**20 - 2.637) < 0.001


# ---------------------------------------------------------------------------
# ggml / Basalt block
# ---------------------------------------------------------------------------


def _basalt_nvfp4_rows(w: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    """Transcription of Basalt tools/convert/checkpoint.py:nvfp4_rows (MIT), the independent oracle."""
    import numpy as np

    codes, scales = w.numpy(), sc.view(torch.uint8).numpy()
    rows, cols = codes.shape[0], codes.shape[1] * 2
    v = np.empty((rows, cols), np.uint8)
    v[:, 0::2] = codes & 15
    v[:, 1::2] = codes >> 4
    v = v.reshape(rows, cols // 64, 4, 16)
    out = np.empty((rows, cols // 64, 36), np.uint8)
    out[..., :4] = scales.reshape(rows, cols // 64, 4)
    out[..., 4:] = (v[..., :8] | (v[..., 8:] << 4)).reshape(rows, cols // 64, 32)
    return torch.from_numpy(out)


def _dequant_native(w, s):
    lo, hi = (w & 0xF).long(), (w >> 4).long()
    codes = torch.stack((lo, hi), dim=-1).reshape(w.shape[0], -1)
    return E2M1[codes] * s.float().repeat_interleave(16, dim=1)


def test_ggml_block_equals_basalt_converter_and_round_trips():
    g = torch.Generator().manual_seed(11)
    w = torch.randint(0, 256, (96, 320), generator=g, dtype=torch.uint8)  # 640 columns
    s = _scales(g, 96, 40)
    blk = L.native_to_ggml(w, s)
    assert tuple(blk.shape) == (96, 10, 36)
    assert torch.equal(blk, _basalt_nvfp4_rows(w, s))
    w2, s2 = L.ggml_to_native(blk)
    assert torch.equal(w2, w) and _same(s2, s)


def test_ggml_block_dequantizes_like_native():
    g = torch.Generator().manual_seed(12)
    w = torch.randint(0, 256, (8, 128), generator=g, dtype=torch.uint8)
    s = _scales(g, 8, 16)
    blk = L.native_to_ggml(w, s)
    # ggml dot semantics: sub-block t of block b: value j = low nibble of byte j, value j+8 = high nibble
    out = torch.zeros(8, 256)
    for b in range(4):
        for t in range(4):
            qs = blk[:, b, 4 + 8 * t : 4 + 8 * t + 8]
            vals = torch.cat((E2M1[(qs & 0xF).long()], E2M1[(qs >> 4).long()]), dim=1)
            out[:, 64 * b + 16 * t : 64 * b + 16 * t + 16] = vals * blk[:, b, t : t + 1].view(torch.float8_e4m3fn).float()
    assert torch.equal(out, _dequant_native(w, s))


# ---------------------------------------------------------------------------
# A real NextFlash expert
# ---------------------------------------------------------------------------


def _real_expert(layer=3, expert=7):
    import json

    from safetensors import safe_open

    if not os.path.isdir(CKPT):
        pytest.skip("NVIDIA NVFP4 export not mounted")
    idx = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]
    pre = f"model.language_model.layers.{layer}.mlp.experts.{expert}."
    t = {}
    for role in ("gate_proj", "up_proj", "down_proj"):
        for name in ("weight", "weight_scale", "weight_scale_2"):
            key = f"{pre}{role}.{name}"
            with safe_open(os.path.join(CKPT, idx[key]), "pt") as f:
                t[(role, name)] = f.get_tensor(key)
    return t


def test_real_expert_round_trip_and_both_other_layouts():
    t = _real_expert()
    gate, up, down = (t[(r, "weight")] for r in ("gate_proj", "up_proj", "down_proj"))
    sg, su, sd = (t[(r, "weight_scale")] for r in ("gate_proj", "up_proj", "down_proj"))
    gg, gu, gd = (t[(r, "weight_scale_2")] for r in ("gate_proj", "up_proj", "down_proj"))
    assert gate.shape == (640, 1280) and down.shape == (2560, 320)
    assert L.scales_representable(sg) and L.scales_representable(su) and L.scales_representable(sd)
    assert float(gg) == float(gu)  # one shared w13 global scale is lossless for this expert (measured on the full export)
    p = dict(
        w13=torch.cat((gate, up), dim=0).unsqueeze(0),
        w2=down.unsqueeze(0),
        s13=torch.cat((sg, su), dim=0).unsqueeze(0),
        s2=sd.unsqueeze(0),
        gs13=gg.reshape(1),
        gs2=gd.reshape(1),
    )
    nb = _native(p)
    prod = _production_marlin(p, 2560, 640)
    mine = L.native_to_marlin(nb)
    for name in ("w13", "w2", "s13", "s2", "gs13", "gs2"):
        assert _same(getattr(prod, name), getattr(mine, name)), name
    for impl in ("ref", "gather"):
        back = L.marlin_to_native(prod, impl=impl)
        for name in ("w13", "w2", "s13", "s2"):
            assert _same(getattr(nb, name), getattr(back, name)), (impl, name)
        assert torch.equal(back.gs13, gg.reshape(1).to(torch.bfloat16).to(torch.float32))
    exact = L.marlin_to_native(mine)  # sidecar present
    assert torch.equal(exact.gs13, gg.reshape(1)) and torch.equal(exact.gs2, gd.reshape(1))
    # ggml block of every matrix of this expert, bit-exact round trip, equal to Basalt's converter
    for w, s in ((gate, sg), (up, su), (down, sd)):
        blk = L.native_to_ggml(w, s)
        assert torch.equal(blk, _basalt_nvfp4_rows(w, s))
        w2, s2 = L.ggml_to_native(blk)
        assert torch.equal(w2, w) and _same(s2, s)
