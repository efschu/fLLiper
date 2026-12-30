# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: the GPU arena of the group formats (kernel_impl/marlin_grouped.py).

CPU part (always): record -> Marlin (numpy reference layout) -> record is exact where the arena keeps the shipped values; the
arena check / bytes; the Marlin refusals by name; Form A's compressed-tensors zero-point conversion (fixed in this branch)
equals the reference on sequentially packed zero points.
GPU part (each visible card, sm_86 + sm_120): the CUDA ``gptq_marlin_repack`` == the numpy reference; our record path == the
REFERENCE repacks of the tree (awq_marlin_repack + awq_to_marlin_zero_points on an AutoAWQ checkpoint, gptq_marlin_repack with
the act_order permutation on a GPTQ checkpoint, prepare_moe_fp8_layer_for_marlin, prepare_moe_mxfp4_layer_for_marlin); and
fused_marlin_moe on the arena against the float64 oracle.

Plain pytest, one file, never -n. GPU part: run in the card container (host docker recipe), small shapes.
"""

from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import expfmt_more_synth as S  # noqa: E402
from flliper.srt.expfmt.descriptor import FormatDescriptor, FormatStageRefused  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg  # noqa: E402
from flliper.srt.expfmt.loaders import awq as L_awq  # noqa: E402
from flliper.srt.expfmt.loaders import grouped_common as gcm  # noqa: E402
from flliper.srt.expfmt.loaders import gptq_family as L_gptq  # noqa: E402

H, I, E = 256, 128, 2
CUDA = torch.cuda.is_available()
DEVS = [torch.device("cuda", i) for i in range(torch.cuda.device_count())] if CUDA else []

D_AWQ = FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4")
D_GPTQ_ACT = FormatDescriptor("int-sym", 4, 128, "bfloat16", "gptq", act_order=True)
D_I8 = FormatDescriptor("int-sym", 8, -1, "bfloat16", "ct-pack-quantized")
D_I8G = FormatDescriptor("int-sym", 8, 64, "bfloat16", "ct-int-quantized", act_order=True)
D_FP8B = FormatDescriptor("fp8-e4m3", 8, 128, "float32", "fp8-block", block_rows=128)
D_FP8C = FormatDescriptor("fp8-e4m3", 8, -1, "bfloat16", "ct-float-quantized")
D_MX = FormatDescriptor("fp4-e2m1", 4, 32, "float8_e8m0fnu", "ct-pack-quantized")
ARENA_DESCS = [D_AWQ, D_GPTQ_ACT, D_I8, D_I8G, D_FP8B, D_FP8C, D_MX]


def record(d, rows, cols, seed, g_idx=None):
    g = S.gen(seed)
    b = int(d.bits)
    gs = cols if d.group_size < 0 else int(d.group_size)
    q = S.fp8_bytes((rows, cols), g) if d.number == "fp8-e4m3" else torch.randint(0, 1 << b, (rows, cols), generator=g).to(torch.uint8)
    sr = gcm.scale_rows(d, rows)
    if d.scale_dtype == "float8_e8m0fnu":
        s = torch.randint(115, 130, (sr, cols // gs), generator=g).to(torch.uint8).view(torch.float8_e8m0fnu)
    else:
        s = S.rand_scales((sr, cols // gs), getattr(torch, d.scale_dtype), g, -7, -4)
    z = torch.randint(0, 1 << b, (rows, cols // gs), generator=g).to(torch.uint8) if d.number == "int-zp" else None
    gi = (g_idx if g_idx is not None else S.random_g_idx(cols, gs, g)) if d.act_order else None
    return gcm.make_projection(d, gcm.pack_bitstream(q, b), s, zeros=z, g_idx=gi)


def experts(d, seed=0):
    out = []
    for e in range(E):
        gi13 = S.random_g_idx(H, d.group_size, S.gen(seed + e)) if d.act_order else None
        out.append((record(d, I, H, seed + 10 * e, gi13), record(d, I, H, seed + 10 * e + 1, gi13), record(d, H, I, seed + 10 * e + 2)))
    return out


# ---- CPU ----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("d", [D_AWQ, D_GPTQ_ACT, D_I8, D_MX, D_FP8C], ids=lambda d: d.key)
def test_cpu_reference_roundtrip_and_check(d):
    ex = experts(d, 3)
    blk = mg.native_to_marlin(d, ex, torch.bfloat16, device="cpu")
    assert mg.check_arena(d, blk, H) is None
    assert blk.nbytes() == E * mg.arena_layer_bytes(d, H, I)
    for slot in range(E):
        back = mg.marlin_to_projections(d, blk, slot)
        for a, b in zip(ex[slot], back):
            assert torch.equal(a.codes, b.codes)
            sa = a.scales.view(torch.uint8) if a.scales.element_size() == 1 else a.scales
            sb = b.scales.view(torch.uint8) if b.scales.element_size() == 1 else b.scales
            assert torch.equal(sa, sb)
            assert (a.zeros is None and b.zeros is None) or torch.equal(a.zeros, b.zeros)
            assert (a.g_idx is None and b.g_idx is None) or torch.equal(a.g_idx, b.g_idx)


def test_rounded_arena_inverse_returns_the_named_rounding():
    """formhp-conform-1031 R4: an arena that rounded the scales (fp16 -> bf16) reads back as the ROUNDED values in the descriptor's
    scale dtype (codes exact); the rounding is named, the inverse does not refuse."""
    d = FormatDescriptor("int-sym", 4, 128, "float16", "gptq")
    ex = experts(d, 1)
    blk = mg.native_to_marlin(d, ex, torch.bfloat16, device="cpu")
    assert mg.scale_rounding(d) == "float16->bfloat16"
    for slot in range(E):
        for a, b in zip(ex[slot], mg.marlin_to_projections(d, blk, slot)):
            assert torch.equal(a.codes, b.codes) and b.scales.dtype == torch.float16
            assert torch.equal(a.scales.to(torch.bfloat16).to(torch.float32), b.scales.to(torch.float32))


@pytest.mark.parametrize("d,match", [
    (FormatDescriptor("int-sym", 3, 32, "bfloat16", "ct-int-quantized"), "3 bit"),
    (FormatDescriptor("int-zp", 8, 64, "bfloat16", "ct-pack-quantized", zp_dtype="int8"), "zero points for 4 bit"),
    (FormatDescriptor("int-zp", 4, 128, "float16", "gptq", zp_dtype="int4", act_order=True), "act_order"),
    (FormatDescriptor("int-sym", 4, 16, "bfloat16", "ct-int-quantized"), "group 16"),
    (FormatDescriptor("fp8-e4m3", 8, 64, "float32", "ct-float-quantized"), "group 64"),
])
def test_marlin_refusals(d, match):
    assert match in (mg.marlin_refusal(d) or "")
    with pytest.raises(FormatStageRefused):
        mg.marlin_scalar(d)


def test_form_a_ct_zero_points_fixed():
    """compressed-tensors packs zero points sequentially; Form A's CT MoE repack must give marlin_zero_points(true zp)."""
    from flliper.srt.layers.quantization import marlin_utils as mu
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_wNa16_moe as ct

    g = S.gen(5)
    n, groups = 256, 8
    z = torch.randint(-8, 8, (E, n, groups), generator=g, dtype=torch.int8)                     # signed, as CT quantises
    packed = torch.stack([S.ct_pack_to_int32(z[e], 4, 0) for e in range(E)])                     # [E, n/8, groups] as shipped
    loaded = packed.transpose(1, 2).contiguous()                                                   # Form A loads [E, groups, n/8]
    want = torch.stack([mu.marlin_zero_points((z[e].to(torch.int32) + 8).t().contiguous(), groups, n, 4) for e in range(E)])
    got = ct.moe_packed_to_marlin_zero_points(loaded, size_k=groups, size_n=n, num_bits=4)
    assert torch.equal(got, want)
    old = mu.moe_awq_to_marlin_zero_points(loaded, size_k=groups, size_n=n, num_bits=4)
    assert not torch.equal(old, want)                                                              # the converter it used before


# ---- GPU ----------------------------------------------------------------------------------------------------------------
gpu = pytest.mark.skipif(not CUDA, reason="needs a card (host docker recipe)")


@gpu
@pytest.mark.parametrize("dev", DEVS, ids=str)
@pytest.mark.parametrize("d", ARENA_DESCS, ids=lambda d: d.key)
def test_cuda_repack_equals_reference_layout(dev, d):
    p = record(d, 256, 512, 7)
    ref = mg.repack_weight(d, p, "cpu")
    got = mg.repack_weight(d, p, dev).cpu()
    assert torch.equal(got, ref)


@gpu
@pytest.mark.parametrize("dev", DEVS, ids=str)
def test_autoawq_vs_awq_marlin_repack(dev):
    from flliper.jit_kernel.awq_marlin_repack import awq_marlin_repack
    from flliper.srt.layers.quantization.marlin_utils import awq_to_marlin_zero_points, marlin_permute_scales

    g = S.gen(9)
    n, k, grp = 256, 512, 128
    q = torch.randint(0, 16, (n, k), generator=g)
    z = torch.randint(0, 16, (n, k // grp), generator=g)
    s = S.rand_scales((n, k // grp), torch.float16, g)
    ck = {"qweight": S.awq_pack(q.t().contiguous()), "qzeros": S.awq_pack(z.t().contiguous()), "scales": s.t().contiguous()}
    d = FormatDescriptor("int-zp", 4, grp, "float16", "awq", zp_dtype="int4")
    p = L_awq.awq_from_tensors(ck, "t", d)
    with torch.cuda.device(dev):
        want = awq_marlin_repack(ck["qweight"].to(dev), k, n, 4).cpu()
    assert torch.equal(mg.repack_weight(d, p, dev).cpu(), want)
    assert torch.equal(mg.repack_zeros(d, p, "cpu"), awq_to_marlin_zero_points(ck["qzeros"], k // grp, n, 4))
    assert torch.equal(mg.repack_scales(d, p, torch.bfloat16).cpu(),
                       marlin_permute_scales(ck["scales"].to(torch.bfloat16), k, n, grp))


@gpu
@pytest.mark.parametrize("dev", DEVS, ids=str)
@pytest.mark.parametrize("bits", [4, 8])
def test_gptq_act_order_vs_gptq_marlin_repack(dev, bits):
    from flliper.jit_kernel.gptq_marlin_repack import gptq_marlin_repack

    g = S.gen(10 + bits)
    n, k, grp = 256, 512, 128
    q = torch.randint(0, 1 << bits, (n, k), generator=g)
    gi = S.random_g_idx(k, grp, g)
    ck = {"qweight": S.gptq_pack_rows(q.t().contiguous(), bits),
          "qzeros": S.gptq_pack_cols(torch.full((k // grp, n), (1 << (bits - 1)) - 1), bits),
          "scales": S.rand_scales((k // grp, n), torch.float16, g), "g_idx": gi}
    d = FormatDescriptor("int-sym", bits, grp, "float16", "gptq", act_order=True)
    p = L_gptq.gptq_from_tensors(ck, "t", d, v1=True)
    with torch.cuda.device(dev):
        want = gptq_marlin_repack(ck["qweight"].to(dev), torch.argsort(gi.to(torch.int64), stable=True).to(torch.int32).to(dev), k, n, bits)
    assert torch.equal(mg.repack_weight(d, p, dev).cpu(), want.cpu())


def _fake_moe_layer(**kw):
    return types.SimpleNamespace(**kw)


@gpu
@pytest.mark.parametrize("dev", DEVS, ids=str)
def test_fp8_block_vs_prepare_moe_fp8_layer_for_marlin(dev):
    from flliper.srt.layers.quantization.marlin_utils_fp8 import prepare_moe_fp8_layer_for_marlin

    d = D_FP8B
    ex = experts(d, 21)
    w13 = torch.stack([torch.cat([g.codes, u.codes]) for g, u, _ in ex]).view(torch.float8_e4m3fn).to(dev)
    w2 = torch.stack([dn.codes for _, _, dn in ex]).view(torch.float8_e4m3fn).to(dev)
    s13 = torch.stack([torch.cat([g.scales, u.scales]) for g, u, _ in ex]).to(dev)
    s2 = torch.stack([dn.scales for _, _, dn in ex]).to(dev)
    layer = _fake_moe_layer(w13_weight=w13, w2_weight=w2, w13_weight_scale_inv=s13, w2_weight_scale_inv=s2, hidden_size=H,
                            intermediate_size_per_partition=I, weight_block_size=[128, 128], orig_dtype=torch.bfloat16)
    with torch.cuda.device(dev):
        prepare_moe_fp8_layer_for_marlin(layer, size_k_first=False)
    blk = mg.native_to_marlin(d, ex, torch.bfloat16, device=dev)
    assert torch.equal(blk.w13.cpu(), layer.w13_weight.data.cpu()) and torch.equal(blk.w2.cpu(), layer.w2_weight.data.cpu())
    assert torch.equal(blk.s13.cpu(), layer.w13_weight_scale.data.cpu()) and torch.equal(blk.s2.cpu(), layer.w2_weight_scale.data.cpu())


@gpu
@pytest.mark.parametrize("dev", DEVS, ids=str)
def test_mxfp4_vs_prepare_moe_mxfp4_layer_for_marlin(dev):
    from flliper.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin

    d = D_MX
    ex = experts(d, 31)
    layer = _fake_moe_layer(
        w13_weight=torch.nn.Parameter(torch.stack([torch.cat([g.codes, u.codes]) for g, u, _ in ex]).to(dev), requires_grad=False),
        w2_weight=torch.nn.Parameter(torch.stack([dn.codes for _, _, dn in ex]).to(dev), requires_grad=False),
        w13_weight_scale=torch.stack([torch.cat([g.scales, u.scales]) for g, u, _ in ex]).view(torch.uint8).to(dev),
        w2_weight_scale=torch.stack([dn.scales for _, _, dn in ex]).view(torch.uint8).to(dev), orig_dtype=torch.bfloat16)
    with torch.cuda.device(dev):
        prepare_moe_mxfp4_layer_for_marlin(layer)
    blk = mg.native_to_marlin(d, ex, torch.bfloat16, device=dev)
    assert torch.equal(blk.w13.cpu(), layer.w13_weight.data.cpu()) and torch.equal(blk.w2.cpu(), layer.w2_weight.data.cpu())
    assert torch.equal(blk.s13.view(torch.uint8).cpu(), layer.w13_weight_scale.data.view(torch.uint8).cpu())
    assert torch.equal(blk.s2.view(torch.uint8).cpu(), layer.w2_weight_scale.data.view(torch.uint8).cpu())


def _oracle(d, ex, x, ids, w):
    out = torch.zeros(x.shape[0], H, dtype=torch.float64)
    for t in range(x.shape[0]):
        for j in range(ids.shape[1]):
            g, u, dn = ex[int(ids[t, j])]
            xv = x[t:t + 1].to(torch.float64)
            gv, uv = gcm.matvec_f64(d, g, xv), gcm.matvec_f64(d, u, xv)
            out[t] += float(w[t, j]) * gcm.matvec_f64(d, dn, gv / (1 + torch.exp(-gv)) * uv)[0]
    return out


@gpu
@pytest.mark.parametrize("dev", DEVS, ids=str)
@pytest.mark.parametrize("d", ARENA_DESCS, ids=lambda d: d.key)
def test_fused_marlin_moe_vs_oracle(dev, d):
    from flliper.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe

    ex = experts(d, 41)
    blk = mg.native_to_marlin(d, ex, torch.bfloat16, device=dev)
    T = 5
    x = (torch.randn(T, H, generator=S.gen(3)) * 0.5).to(torch.bfloat16)
    ids = torch.randint(0, E, (T, 2), generator=S.gen(4)).to(torch.int32)
    w = torch.rand(T, 2, generator=S.gen(5)).to(torch.float32)
    torch.cuda.set_device(dev)
    out = fused_marlin_moe(hidden_states=x.to(dev), w1=blk.w13, w2=blk.w2, w1_scale=blk.s13, w2_scale=blk.s2,
                           gating_output=w.to(dev), topk_weights=w.to(dev), topk_ids=ids.to(dev), global_num_experts=E,
                           g_idx1=blk.g13idx, g_idx2=blk.g2idx, sort_indices1=blk.sort13, sort_indices2=blk.sort2,
                           w1_zeros=blk.z13, w2_zeros=blk.z2, num_bits=int(d.bits), is_fp8=d.number == "fp8-e4m3")
    ref = _oracle(d, ex, x, ids, w)
    rel = float((out.double().cpu() - ref).norm() / ref.norm())
    assert rel < 2e-2, rel


@gpu
@pytest.mark.parametrize("dev", DEVS, ids=str)
@pytest.mark.parametrize("d", [D_AWQ, D_I8, D_FP8B, D_MX], ids=lambda d: d.key)
def test_cold_convert_on_card_equals_reference(dev, d):
    """The cold ring's converter on the card (grouped-blk rows -> records on the card -> CUDA repack) == the CPU reference arena."""
    from flliper.srt import expfmt as E
    from flliper.srt.expfmt import entry as EN
    from flliper.srt.expfmt.formats import grouped as G
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc

    old = EN._CURRENT
    try:
        E.set_current(G.GROUPED.ops.entry_for(d))
        ex = experts(d, 51)
        rows = [gc.cpu_rows(d, *e) for e in ex]
        conv = E.current().cold_convert()
        torch.cuda.set_device(dev)
        blk = conv(torch.stack([r.gu for r in rows]).to(dev), torch.stack([r.down for r in rows]).to(dev), None, None)
        want = mg.native_to_marlin(d, ex, torch.bfloat16, device="cpu")
        for f in ("w13", "w2", "s13", "s2", "z13", "z2"):
            a, b = getattr(blk, f), getattr(want, f)
            assert (a is None) == (b is None), f
            if a is not None:
                av = a.view(torch.uint8) if a.element_size() == 1 else a
                bv = b.view(torch.uint8) if b.element_size() == 1 else b
                assert torch.equal(av.cpu(), bv), f
    finally:
        E.set_current(old)
