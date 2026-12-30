# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: the group-format LOAD ADAPTERS read every convention into the canonical record WITHOUT changing a value.

Per convention: synthetic checkpoint tensors packed by independent re-statements of the exporters' pack code
(expfmt_more_synth.py) -> adapter -> record -> grouped_common.dequant_f32 must equal the fp32 weights computed straight from the
integer codes, BIT FOR BIT; plus detection from config dicts (incl. the cyankiwi AWQ config as read 30.10.) and the refusals.

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import expfmt_more_synth as S  # noqa: E402
from flliper.srt import expfmt as E  # noqa: E402
from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor  # noqa: E402
from flliper.srt.expfmt.loaders import awq, fp8, int8, mxfp4  # noqa: E402
from flliper.srt.expfmt.loaders import gptq_family as gptq  # noqa: E402
from flliper.srt.expfmt.loaders import grouped_common as gcm  # noqa: E402

N, K = 64, 256


def _eq(a, b):
    assert a.dtype == torch.float32 and b.dtype == torch.float32
    assert torch.equal(a.view(torch.int32), b.view(torch.int32)), f"max |diff| {(a - b).abs().max()}"


# ---- AWQ / int-zp -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bits,group,sdt,fmt", [(4, 32, torch.bfloat16, "pack-quantized"), (4, 128, torch.float16, "pack-quantized"),
                                                (8, 64, torch.bfloat16, "pack-quantized"), (4, 32, torch.bfloat16, "int-quantized"),
                                                (2, 32, torch.float16, "pack-quantized"), (4, -1, torch.bfloat16, "pack-quantized")])
def test_ct_int_zp(bits, group, sdt, fmt):
    g = S.gen(bits * 100 + max(group, 0))
    gs = K if group < 0 else group
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    q = torch.randint(lo, hi + 1, (N, K), generator=g, dtype=torch.int8)
    z = torch.randint(lo, hi + 1, (N, K // gs), generator=g, dtype=torch.int8)
    s = S.rand_scales((N, K // gs), sdt, g)
    if fmt == "pack-quantized":
        r = {"weight_packed": S.ct_pack_to_int32(q, bits, 1), "weight_scale": s, "weight_zero_point": S.ct_pack_to_int32(z, bits, 0)}
        packing, zpd = "ct-pack-quantized", f"int{bits}"
    else:
        r = {"weight": q, "weight_scale": s, "weight_zero_point": z}
        packing, zpd = "ct-int-quantized", "int8"
    d = FormatDescriptor("int-zp", bits, group, str(sdt).replace("torch.", ""), packing, zp_dtype=zpd)
    p = awq.ct_int_zp_from_tensors(r, "t", d)
    want = S.expect_int(q.to(torch.int32), z.to(torch.int32), s, K, gs)
    _eq(gcm.dequant_f32(d, p), want)
    assert torch.allclose(gcm.dequant_f64(d, p), want.to(torch.float64), rtol=0, atol=0)


@pytest.mark.parametrize("group", [32, 128])
def test_autoawq_gemm(group):
    g = S.gen(7 + group)
    q = torch.randint(0, 16, (N, K), generator=g)
    z = torch.randint(0, 16, (N, K // group), generator=g)
    s = S.rand_scales((N, K // group), torch.float16, g)
    r = {"qweight": S.awq_pack(q.t().contiguous()), "qzeros": S.awq_pack(z.t().contiguous()), "scales": s.t().contiguous()}
    d = FormatDescriptor("int-zp", 4, group, "float16", "awq", zp_dtype="int4")
    p = awq.awq_from_tensors(r, "t", d)
    _eq(gcm.dequant_f32(d, p), S.expect_int(q, z, s, K, group))


# ---- GPTQ -----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bits,group,sym,act,v1", [(4, 128, True, True, True), (4, 32, True, False, False), (8, 128, True, True, True),
                                                   (4, 64, False, False, False), (4, 64, False, False, True), (2, 32, True, False, True),
                                                   (8, -1, True, False, False)])
def test_gptq(bits, group, sym, act, v1):
    g = S.gen(bits * 7 + max(group, 1) + act)
    gs = K if group < 0 else group
    q = torch.randint(0, 1 << bits, (N, K), generator=g)
    if sym:
        z = torch.full((K // gs, N), 1 << (bits - 1))
    else:
        z = torch.randint(1 if v1 else 0, (1 << bits) - (1 if v1 else 0), (K // gs, N), generator=g)
    stored_z = (z - 1) & ((1 << bits) - 1) if v1 else z
    s = S.rand_scales((K // gs, N), torch.float16, g)
    gi = S.random_g_idx(K, gs, g) if act else (torch.arange(K, dtype=torch.int32) // gs)
    r = {"qweight": S.gptq_pack_rows(q.t().contiguous(), bits), "qzeros": S.gptq_pack_cols(stored_z, bits), "scales": s, "g_idx": gi}
    d = FormatDescriptor("int-sym" if sym else "int-zp", bits, group, "float16", "gptq", zp_dtype=None if sym else f"int{bits}",
                         act_order=act)
    p = gptq.gptq_from_tensors(r, "t", d, v1=v1)
    want = S.expect_int(q, z.t().contiguous() if not sym else (1 << (bits - 1)), s.t().contiguous(), K, gs, gi if act else None)
    _eq(gcm.dequant_f32(d, p), want)


def test_gptq_v1_unrepresentable_zero_refused():
    g = S.gen(3)
    q = torch.randint(0, 16, (N, K), generator=g)
    stored_z = torch.full((K // 64, N), 15)       # v1: true zero 16
    s = S.rand_scales((K // 64, N), torch.float16, g)
    r = {"qweight": S.gptq_pack_rows(q.t().contiguous(), 4), "qzeros": S.gptq_pack_cols(stored_z, 4), "scales": s}
    d = FormatDescriptor("int-zp", 4, 64, "float16", "gptq", zp_dtype="int4")
    with pytest.raises(ExpertFormatError, match="true zero 16"):
        gptq.gptq_from_tensors(r, "t", d, v1=True)


@pytest.mark.parametrize("bits,group,act", [(4, 32, False), (4, 128, True), (3, 32, False), (8, 32, False)])
def test_ct_int_sym(bits, group, act):
    g = S.gen(bits + group)
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    q = torch.randint(lo, hi + 1, (N, K), generator=g, dtype=torch.int8)
    s = S.rand_scales((N, K // group), torch.bfloat16, g)
    gi = S.random_g_idx(K, group, g) if act else None
    if bits == 3:   # 32 % 3 != 0: compressed-tensors packs 3-bit with pad per word -> ship unpacked int8 (int-quantized)
        r, packing = {"weight": q, "weight_scale": s}, "ct-int-quantized"
    else:
        r, packing = {"weight_packed": S.ct_pack_to_int32(q, bits, 1), "weight_scale": s}, "ct-pack-quantized"
    if act:
        r["weight_g_idx"] = gi
    d = FormatDescriptor("int-sym", bits, group, "bfloat16", packing, act_order=act)
    p = (int8.ct_int8_from_tensors if bits == 8 else gptq.ct_int_sym_from_tensors)(r, "t", d)
    want = S.expect_int(q.to(torch.int32) + (1 << (bits - 1)), 1 << (bits - 1), s, K, group, gi)
    _eq(gcm.dequant_f32(d, p), want)


# ---- FP8 ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["channel", "block", "tensor", "group", "native_block"])
def test_fp8(kind):
    g = S.gen(len(kind))
    n, k = 200, 256                                   # 200 rows: a partial last 128-row block
    w = S.fp8_bytes((n, k), g)
    if kind == "channel":
        s, d = S.rand_scales((n, 1), torch.float32, g), FormatDescriptor("fp8-e4m3", 8, -1, "float32", "ct-float-quantized")
        ss = s.expand(n, k)
    elif kind == "tensor":
        s = S.rand_scales((1,), torch.float32, g)
        d = FormatDescriptor("fp8-e4m3", 8, -1, "float32", "ct-float-quantized", block_rows=fp8.TENSOR_ROWS)
        ss = s.reshape(1, 1).expand(n, k)
    elif kind == "group":
        s, d = S.rand_scales((n, k // 128), torch.bfloat16, g), FormatDescriptor("fp8-e4m3", 8, 128, "bfloat16", "ct-float-quantized")
        ss = S.expand_groups(s.to(torch.float32), k, group=128)
    else:
        s = S.rand_scales((2, k // 128), torch.float32, g)
        d = FormatDescriptor("fp8-e4m3", 8, 128, "float32", "fp8-block" if kind == "native_block" else "ct-float-quantized",
                             block_rows=128)
        ss = S.expand_groups(s, k, group=128, block_rows=128, rows=n)
    r = {"weight": w.view(torch.float8_e4m3fn), ("weight_scale_inv" if kind == "native_block" else "weight_scale"): s}
    p = fp8.fp8_from_tensors(r, "t", d)
    want = w.view(torch.float8_e4m3fn).to(torch.float32) * ss.to(torch.float32)
    _eq(gcm.dequant_f32(d, p), want)


# ---- MXFP4 ----------------------------------------------------------------------------------------------------------------
def test_ct_mxfp4():
    g = S.gen(11)
    nib = torch.randint(0, 16, (N, K), generator=g)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8)
    e = torch.randint(110, 135, (N, K // 32), generator=g).to(torch.uint8)
    p = mxfp4.ct_mxfp4_from_tensors({"weight_packed": packed, "weight_scale": e}, "t")
    want = torch.tensor(S.E2M1)[nib] * S.expand_groups(S.e8m0_f32(e), K, group=32)
    _eq(gcm.dequant_f32(mxfp4.MXFP4_DESC, p), want)


def test_gpt_oss_layout_and_bias_refusal():
    g = S.gen(12)
    E_, I_, H_ = 3, 64, 128
    nib_gu = torch.randint(0, 16, (E_, 2 * I_, H_), generator=g)
    nib_d = torch.randint(0, 16, (E_, H_, I_), generator=g)
    blk = lambda nb: (nb[..., 0::2] | (nb[..., 1::2] << 4)).to(torch.uint8).reshape(*nb.shape[:-1], nb.shape[-1] // 32, 16)  # noqa
    t = {"gate_up_proj_blocks": blk(nib_gu), "gate_up_proj_scales": torch.randint(110, 135, (E_, 2 * I_, H_ // 32), generator=g).to(torch.uint8),
         "down_proj_blocks": blk(nib_d), "down_proj_scales": torch.randint(110, 135, (E_, H_, I_ // 32), generator=g).to(torch.uint8),
         "gate_up_proj_bias": torch.zeros(E_, 2 * I_, dtype=torch.bfloat16), "down_proj_bias": torch.zeros(E_, H_, dtype=torch.bfloat16)}
    gate, up, down = mxfp4.gpt_oss_expert(t, 1, "L0")
    lut = torch.tensor(S.E2M1)
    d = mxfp4.MXFP4_OCP_DESC
    _eq(gcm.dequant_f32(d, gate), lut[nib_gu[1, 0::2]] * S.expand_groups(S.e8m0_f32(t["gate_up_proj_scales"][1, 0::2]), H_, group=32))
    _eq(gcm.dequant_f32(d, up), lut[nib_gu[1, 1::2]] * S.expand_groups(S.e8m0_f32(t["gate_up_proj_scales"][1, 1::2]), H_, group=32))
    _eq(gcm.dequant_f32(d, down), lut[nib_d[1]] * S.expand_groups(S.e8m0_f32(t["down_proj_scales"][1]), I_, group=32))
    t["down_proj_bias"][1, 3] = 0.5
    with pytest.raises(ExpertFormatError, match="bias"):
        mxfp4.gpt_oss_expert(t, 1, "L0")


def test_e8m0_nan_refused_zero_computed():
    """OCP MX v1.0 (descriptor.py): code 255 = NaN refused; code 0 = 2^-127 is a valid checkpoint value, computed as shipped."""
    g = S.gen(13)
    nib = torch.randint(0, 16, (N, K), generator=g)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8)
    e = torch.full((N, K // 32), 120, dtype=torch.uint8)
    e[3, 2] = 255
    with pytest.raises(ExpertFormatError, match="E8M0"):
        mxfp4.ct_mxfp4_from_tensors({"weight_packed": packed, "weight_scale": e}, "t")
    e[3, 2] = 0
    p = mxfp4.ct_mxfp4_from_tensors({"weight_packed": packed, "weight_scale": e}, "t")
    want = torch.tensor(S.E2M1)[nib] * S.expand_groups(S.e8m0_f32(e), K, group=32)
    _eq(gcm.dequant_f32(mxfp4.MXFP4_DESC, p), want)
    assert float(gcm.dequant_f64(mxfp4.MXFP4_DESC, p)[3, 64 + int(torch.nonzero((nib[3, 64:96] & 7) != 0)[0])]) != 0.0


def test_nan_scale_refused():
    q = torch.zeros(N, K, dtype=torch.int8)
    s = torch.ones(N, K // 32, dtype=torch.bfloat16)
    s[0, 0] = float("nan")
    d = FormatDescriptor("int-sym", 4, 32, "bfloat16", "ct-pack-quantized")
    with pytest.raises(ExpertFormatError, match="NaN"):
        gptq.ct_int_sym_from_tensors({"weight_packed": S.ct_pack_to_int32(q, 4, 1), "weight_scale": s}, "t", d)


# ---- detection -----------------------------------------------------------------------------------------------------------
CYANKIWI_AWQ = {"architectures": ["Qwen4ExpForConditionalGeneration"], "quantization_config": {
    "quant_method": "compressed-tensors", "format": "pack-quantized", "ignore": ["model.visual.blocks.0.attn.qkv"],
    "config_groups": {"group_0": {"format": "pack-quantized", "input_activations": None, "output_activations": None,
                                  "targets": ["Linear"], "weights": {"actorder": None, "block_structure": None, "dynamic": False,
                                                                     "group_size": 32, "num_bits": 4, "observer": "mse",
                                                                     "scale_dtype": None, "strategy": "group", "symmetric": False,
                                                                     "type": "int", "zp_dtype": "torch.int8"}}}}}


def _ct(weights, fmt="pack-quantized", act=None):
    return {"quantization_config": {"quant_method": "compressed-tensors", "format": fmt, "config_groups": {"group_0": {
        "format": fmt, "targets": ["Linear"], "input_activations": act, "weights": weights}}}}


@pytest.mark.parametrize("cfg,adapter,key", [
    (CYANKIWI_AWQ, "ct-int-zp", "int-zp:4b/g32/bfloat16"),
    ({"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True, "version": "gemm"}}, "awq-gemm",
     "int-zp:4b/g128/float16"),
    ({"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": True, "desc_act": True}}, "gptq",
     "int-sym:4b/g128/float16"),
    ({"quantization_config": {"quant_method": "gptq", "bits": 8, "group_size": -1, "sym": True, "desc_act": False}}, "gptq",
     "int-sym:8b/gch/float16"),
    (_ct({"num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "group_size": 32}), "ct-int-sym", "int-sym:4b/g32"),
    (_ct({"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel"}, "int-quantized"), "ct-int8-sym", "int-sym:8b/gch"),
    (_ct({"num_bits": 8, "type": "float", "symmetric": True, "strategy": "block", "block_structure": [128, 128]}, "float-quantized",
         {"type": "float", "num_bits": 8, "strategy": "token", "dynamic": True}), "ct-fp8", "fp8-e4m3:8b/g128"),
    ({"quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "activation_scheme": "dynamic"}},
     "fp8-block", "fp8-e4m3:8b/g128/float32"),
    (_ct({"num_bits": 4, "type": "float", "symmetric": True, "strategy": "group", "group_size": 32}, "mxfp4-pack-quantized"), "ct-mxfp4",
     "fp4-e2m1:4b/g32/float8_e8m0fnu"),
    ({"quantization_config": {"quant_method": "mxfp4"}}, "mxfp4-ocp", "fp4-e2m1:4b/g32/float8_e8m0fnu"),
])
def test_detection(cfg, adapter, key):
    hits = [(ad.name, ad.detect(None, cfg, None)) for ad in E.adapters()]
    hits = [(n, h) for n, h in hits if h]
    assert hits and hits[0][0] == adapter, hits
    d = hits[0][1][0]
    assert d.key.startswith(key), d.key
    fmt, ev = E.detect_from_config(cfg)
    assert fmt.name == "grouped"
    ent = E.FORMATS["grouped"].ops.entry_for(d)
    assert ent.name == "grouped" and ent.descriptor == d and ent.store_layout.endswith(f"{d.key}/1")


def test_builtin_int4g128_keeps_priority():
    cfg = _ct({"num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "group_size": 128})
    cfg["quantization_config"]["config_groups"]["group_0"]["targets"] = ["re:.*mlp.experts.*"]
    fmt, _ev = E.detect_from_config(cfg)
    assert fmt.name == "int4g128"
    cfg["quantization_config"]["config_groups"]["group_0"]["targets"] = ["Linear"]   # the built-in does not read "Linear"
    fmt, _ev = E.detect_from_config(cfg)
    assert fmt.name == "grouped"


@pytest.mark.parametrize("cfg,match", [
    (_ct({"num_bits": 4, "type": "int", "symmetric": False, "strategy": "group", "group_size": 32, "actorder": "group"}), "actorder"),
    ({"quantization_config": {"quant_method": "gptq", "bits": 3, "group_size": 128, "sym": True}}, "3-bit"),
    ({"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "version": "gemv"}}, "GEMM"),
])
def test_detection_refusals(cfg, match):
    with pytest.raises(ExpertFormatError, match=match):
        E.detect_from_config(cfg)


def test_notaus_refuses_entry(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_EXPFMT_GROUPED", "0")
    d = FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4")
    assert E.FORMATS["grouped"].ops.entry_for(d) is None


def test_ue4m3_and_global_admission():
    from flliper.srt.expfmt.descriptor import FormatStageRefused

    d = FormatDescriptor("fp4-e2m1", 4, 16, "float8_e4m3fn", "ct-pack-quantized", second_scale="global", second_scale_dtype="float32")
    codes = torch.zeros(N, K // 2, dtype=torch.uint8)
    s = torch.full((N, K // 16), 0x38, dtype=torch.uint8)                 # e4m3 1.0
    gcm.make_projection(d, codes, s.view(torch.float8_e4m3fn), factor=0.5)
    for bad, match in ((0x7F, "NaN"), (0xB8, "sign bit")):
        s2 = s.clone()
        s2[1, 1] = bad
        with pytest.raises(FormatStageRefused, match=match):
            gcm.make_projection(d, codes, s2.view(torch.float8_e4m3fn), factor=0.5, name="x.weight_scale")
    for f in (0.0, -1.0, float("inf")):
        with pytest.raises(FormatStageRefused, match="global scale"):
            gcm.make_projection(d, codes, s.view(torch.float8_e4m3fn), factor=f)


def test_dynamic_weights_refused():
    cfg = _ct({"num_bits": 8, "type": "int", "symmetric": True, "strategy": "channel", "dynamic": True})
    with pytest.raises(ExpertFormatError, match="dynamic"):
        E.detect_from_config(cfg)


def test_fp8_e8m0_block_scales():
    g = S.gen(77)
    n, k = 256, 256
    w = S.fp8_bytes((n, k), g)
    e = torch.randint(110, 135, (2, 2), generator=g).to(torch.uint8)
    d = FormatDescriptor("fp8-e4m3", 8, 128, "float8_e8m0fnu", "fp8-block", block_rows=128)
    p = fp8.fp8_from_tensors({"weight": w.view(torch.float8_e4m3fn), "weight_scale_inv": e}, "t", d)
    want = w.view(torch.float8_e4m3fn).to(torch.float32) * S.expand_groups(S.e8m0_f32(e), k, group=128, block_rows=128, rows=n)
    _eq(gcm.dequant_f32(d, p), want)
    cfg = {"quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "scale_fmt": "ue8m0"}}
    fmt, ev = E.detect_from_config(cfg)
    assert "float8_e8m0fnu" in ev


def test_grouped_answers_every_stage():
    descs = {"awq": FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4"),
             "int3": FormatDescriptor("int-sym", 3, 32, "bfloat16", "ct-int-quantized"),
             "fp8": FormatDescriptor("fp8-e4m3", 8, 128, "float32", "fp8-block", block_rows=128),
             "mx": FormatDescriptor("fp4-e2m1", 4, 32, "float8_e8m0fnu", "mxfp4-ocp"),
             "g4": FormatDescriptor("int-sym", 4, 4, "bfloat16", "ct-int-quantized")}
    m = E.stage_matrix(descs)
    for name, row in m.items():
        assert "MISSING" not in row.values(), (name, row)
    # formhp-coldh2d-1031 (a stage refusing a format is a defect): the zero-copy assist reads every group format's CPU rows
    # through kernel_impl/grouped_gpu.py; the cold ring of a descriptor without a Marlin instance streams its grouped-blk rows as they are
    assert m["awq"]["gpu_arena"] == "marlin-grouped" and m["awq"]["cpu"] == "avx2-w4a16-q4w16" and m["awq"]["zc"] == "triton-grouped-q4w16-zc"
    assert m["int3"]["gpu_arena"].startswith("refused") and m["int3"]["cpu"] == "avx2-grouped"
    assert m["int3"]["cold"] == "triton-grouped-blk-rows" and m["int3"]["zc"] == "triton-grouped-blk-zc"
    assert m["g4"]["cpu"].startswith("refused") and m["g4"]["gpu_arena"].startswith("refused")
    assert m["g4"]["zc"].startswith("refused") and m["g4"]["cold"].startswith("refused")  # no grouped-blk rows (group 4): named
