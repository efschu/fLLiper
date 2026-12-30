# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030: the generic expert-format layer of Form B (formhp_expert_format) and its INT4 g128 entry.


Pinned here (CPU only):
  * detection + bytes (NVFP4 = 2 764 824 = the old literal; INT4 g128 = 2 534 400) and the plan's expert_layer_bytes;
  * NVFP4 stays bit-identical: the format-routed native block / Marlin arena / CPU rows equal the pre-1030 code path byte for byte;
  * INT4 native -> Marlin == Form A (CompressedTensorsWNA16MoEMethod: transposed scales, fp16 -> bf16 copy_, marlin_moe_permute_scales;
    weights through the shared nibble container, == gptq_marlin_repack of weight_packed.T as the NVFP4 layout tests pin);
  * the cold-ring converter ggml-i4 -> Marlin (one gather per tensor) == the reference chain, the inverse round trips;
  * the arena contract, the swap codec, the payload converters and the CPU store key follow the format;
  * the zero-copy word (mode | wfmt << 8) leaves every NVFP4 value unchanged;
  * on the real Minachist checkpoint (when present): reader, CPU rows and Marlin arena of one expert.
"""

from __future__ import annotations

import math
import os
import types

import numpy as np
import pytest
import torch

from flliper.srt import formhp_expert_format as ef
from flliper.srt.layers.quantization import int4_expert_layouts as il
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

H, I = 256, 128  # small geometry: H % 128 == I % 128 == 0, N % 64 == 0 for the scale permutation
INT4_CKPT = "/models/Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp"


@pytest.fixture(autouse=True)
def _reset_format():
    ef.set_current(None)
    yield
    ef.set_current(None)


def _i4_proj(rows: int, cols: int, g: torch.Generator):
    w = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g)
    s = ((torch.rand(rows, cols // 128, generator=g) - 0.5) * 0.02).to(torch.float16)  # signed scales, like AutoRound's
    return w, s, 1.0


def _i4_expert(seed: int):
    g = torch.Generator().manual_seed(seed)
    return _i4_proj(I, H, g), _i4_proj(I, H, g), _i4_proj(H, I, g)


def _nv_proj(rows: int, cols: int, g: torch.Generator, gs: float):
    w = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g)
    s = torch.randint(0, 0x7E, (rows, cols // 16), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
    return w, s, gs


def _nv_expert(seed: int):
    g = torch.Generator().manual_seed(seed)
    gs13, gs2 = 0.001 * (1 + seed % 7), 0.002 * (1 + seed % 5)
    return _nv_proj(I, H, g, gs13), _nv_proj(I, H, g, gs13), _nv_proj(H, I, g, gs2)


# ---------------------------------------------------------------------------------------------------------------------
# detection, bytes
# ---------------------------------------------------------------------------------------------------------------------
def test_bytes_and_the_old_literal():
    assert ef.NVFP4.ckpt_layer_bytes(2560, 640) == 2_764_824
    assert ef.INT4G128.ckpt_layer_bytes(2560, 640) == 2_534_400 == ef.INT4G128.marlin_layer_bytes(2560, 640)
    from flliper.srt import formhp_plan as P

    assert P.EXPERT_LAYER_BYTES == 2_764_824
    assert P.expert_layer_bytes() == 2_764_824          # no format set = the line's
    ef.set_current(ef.INT4G128)
    assert P.expert_layer_bytes() == 2_534_400
    geo = types.SimpleNamespace(hidden=H, moe_intermediate=I)
    assert P.expert_layer_bytes(geo=geo) == ef.INT4G128.ckpt_layer_bytes(H, I)
    from flliper.srt.layers.moe.formhp_swaps import SwapExecutorConfig

    assert SwapExecutorConfig().expert_bytes == 2_534_400


def test_detection_from_configs():
    nv = {"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}
    assert ef.detect_from_config(nv)[0] is ef.NVFP4
    ct = {"quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": {
        "group_1": {"targets": ["re:.*mlp\\.experts.*"], "input_activations": None,
                    "weights": {"num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "group_size": 128}}}}}
    assert ef.detect_from_config(ct)[0] is ef.INT4G128
    ct["quantization_config"]["config_groups"]["group_1"]["weights"]["symmetric"] = False
    # formhp-expfmt-more-1030: an asymmetric INT4 checkpoint is the parametric "grouped" entry's (int-zp), no longer refused
    assert ef.detect_from_config(ct)[0].name == "grouped"
    ct["quantization_config"]["config_groups"]["group_1"]["weights"]["type"] = "weird"
    with pytest.raises(ef.ExpertFormatError):
        ef.detect_from_config(ct)


@pytest.mark.skipif(not os.path.isdir(INT4_CKPT), reason="Minachist checkpoint not on this host")
def test_detection_real_int4_checkpoint(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_EXPERT_FORMAT", raising=False)
    assert ef.activate_from_checkpoint(INT4_CKPT) is ef.INT4G128 and ef.current() is ef.INT4G128
    monkeypatch.setenv("FLLIPER_FORMHP_EXPERT_FORMAT", "nvfp4")
    with pytest.raises(ef.ExpertFormatError, match="checkpoint is int4g128"):
        ef.from_env_or_checkpoint(INT4_CKPT)


# ---------------------------------------------------------------------------------------------------------------------
# NVFP4 bit-identical through the format layer
# ---------------------------------------------------------------------------------------------------------------------
def _old_native_block_nvfp4(experts):
    """The pre-1030 formhp_construct._native_block body, verbatim."""
    w13, s13, w2, s2, g13, g2 = [], [], [], [], [], []
    for gate, up, down in experts:
        w13.append(torch.cat([gate[0], up[0]], 0))
        s13.append(torch.cat([gate[1], up[1]], 0))
        w2.append(down[0])
        s2.append(down[1])
        g13.append(gate[2])
        g2.append(down[2])
    return nl.native_block_from_checkpoint(torch.stack(w13), torch.stack(w2), torch.stack(s13), torch.stack(s2),
                                           torch.tensor(g13, dtype=torch.float32), torch.tensor(g2, dtype=torch.float32))


def _same_block(a, b):
    assert a.fields() == b.fields()
    for f in a.fields() + ("gs13_f32", "gs2_f32"):
        x, y = getattr(a, f), getattr(b, f)
        assert (x is None) == (y is None), f
        if x is not None:
            assert x.dtype == y.dtype and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)), f


def test_nvfp4_arena_and_cpu_rows_bit_identical():
    from flliper.srt import formhp_construct as C
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    exps = [_nv_expert(s) for s in range(3)]
    nes = [C.NativeExpert(*e) for e in exps]
    old = nl.native_to_marlin(_old_native_block_nvfp4(exps), torch.bfloat16)
    new = C._expert_fmt(nes).native_to_marlin(C._native_block(nes), torch.bfloat16)
    assert C._expert_fmt(nes) is ef.NVFP4
    _same_block(old, new)
    assert new.fields() == ("w13", "w2", "s13", "s2", "gs13", "gs2")
    # CPU rows
    for e, ne in zip(exps, nes):
        a = k.expert_from_native_projections(*e)
        b = ef.NVFP4.ggml_from_native(ne.gate, ne.up, ne.down)
        assert torch.equal(a.gu, b.gu) and torch.equal(a.down, b.down) and (a.sg, a.su, a.sd) == (b.sg, b.su, b.sd)
    # the inverse through the format == the old body
    back = C._read_native_from_marlin(new, 1)
    for p_old, p_new in zip(exps[1], (back.gate, back.up, back.down)):
        assert torch.equal(p_old[0], p_new[0]) and torch.equal(p_old[1].view(torch.uint8), p_new[1].view(torch.uint8))
    # gate/up global-scale mismatch is still refused by name
    bad = C.NativeExpert(exps[0][0], (exps[0][1][0], exps[0][1][1], 9.0), exps[0][2])
    with pytest.raises(C.FormhpConstructError, match="weight_scale_2 differ"):
        C._native_block([bad])


def test_nvfp4_codec_layout_unchanged():
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    blk = nl.native_to_marlin(_old_native_block_nvfp4([_nv_expert(s) for s in range(2)]))
    codec = sc.MarlinPayloadCodec.from_block(blk)
    assert codec.fields == sc.MARLIN_FIELDS == sc.marlin_fields()
    # the pre-1030 layout: six fields, 64 B aligned, two exact floats at the end
    off, want = 0, {}
    for f in sc.MARLIN_FIELDS:
        t = getattr(blk, f)
        n = t[0].numel() * t.element_size()
        want[f] = (off, n)
        off = -(-(off + n) // 64) * 64
    assert codec.offsets == want and codec.exact_off == off and codec.nbytes == -(-(off + 8) // 64) * 64


# ---------------------------------------------------------------------------------------------------------------------
# INT4 g128 entry
# ---------------------------------------------------------------------------------------------------------------------
def _form_a_scales(s_rowmajor_stack: torch.Tensor, size_k_w13_style: int) -> torch.Tensor:
    """What CompressedTensorsWNA16MoEMethod does to the scales: the loader puts [E, K/128, N] (transposed) into a bf16
    param (copy_ = round to nearest even), then marlin_moe_permute_scales."""
    from flliper.srt.layers.quantization.marlin_utils import marlin_moe_permute_scales

    p = torch.empty(s_rowmajor_stack.shape[0], s_rowmajor_stack.shape[2], s_rowmajor_stack.shape[1], dtype=torch.bfloat16)
    p.copy_(s_rowmajor_stack.transpose(1, 2))
    return marlin_moe_permute_scales(p, size_k_w13_style, p.shape[2], 128)


def test_int4_native_to_marlin_equals_form_a():
    from flliper.srt import formhp_construct as C

    exps = [_i4_expert(s) for s in range(3)]
    nes = [C.NativeExpert(*e) for e in exps]
    assert C._expert_fmt(nes) is ef.INT4G128
    blk = ef.INT4G128.native_to_marlin(C._native_block(nes))
    assert blk.gs13 is None and blk.gs2 is None and blk.fields() == ("w13", "w2", "s13", "s2")
    assert blk.s13.dtype == torch.bfloat16 and tuple(blk.s13.shape) == (3, H // 128, 2 * I)
    s13 = torch.stack([torch.cat([e[0][1], e[1][1]], 0) for e in exps])
    s2 = torch.stack([e[2][1] for e in exps])
    # Form A passes size_k = the repacked w13's last dim for w13 (4I), = scale rows x group for w2 (I): both > 128 here
    assert torch.equal(blk.s13.view(torch.int16), _form_a_scales(s13, 4 * I).view(torch.int16))
    assert torch.equal(blk.s2.view(torch.int16), _form_a_scales(s2, I).view(torch.int16))
    # weights: the shared nibble container (== gptq_marlin_repack of weight_packed.T, pinned by the NVFP4 layout tests)
    w13 = torch.stack([torch.cat([e[0][0], e[1][0]], 0) for e in exps])
    assert torch.equal(blk.w13, nl.weight_native_to_marlin(w13))
    assert ef.INT4G128.check_marlin_block(blk, H) is None
    assert ef.NVFP4.check_marlin_block(blk, H) is not None
    assert ef.format_of_marlin_block(blk) is ef.INT4G128


def test_int4_marlin_inverse_and_cpu_rows():
    from flliper.srt import formhp_construct as C
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    ef.set_current(ef.INT4G128)
    exps = [_i4_expert(10 + s) for s in range(2)]
    nes = [C.NativeExpert(*e) for e in exps]
    blk = ef.INT4G128.native_to_marlin(C._native_block(nes))
    back = C._read_native_from_marlin(blk, 1)
    for p_ck, p_back in zip(exps[1], (back.gate, back.up, back.down)):
        assert torch.equal(p_ck[0], p_back[0])                                   # codes exact
        assert torch.equal(p_ck[1].to(torch.bfloat16), p_back[1])                # the Marlin call's bf16 scale
    # CPU rows: exact fp16 -> fp32, factors 1.0; the inverse gives the fp32 value back
    e = ef.INT4G128.ggml_from_native(nes[0].gate, nes[0].up, nes[0].down)
    assert (e.sg, e.su, e.sd) == (1.0, 1.0, 1.0)
    g2 = ef.INT4G128.native_from_ggml(e)
    for p_ck, p_back in zip(exps[0], g2):
        assert torch.equal(p_ck[0], p_back[0]) and torch.equal(p_ck[1].to(torch.float32), p_back[1])
    # dense oracle through the format == the int4 oracle
    x = torch.randn(3, H)
    want = il.dequant_native_i4_float64(exps[0][0][0], exps[0][0][1]).to(torch.float32)
    assert torch.equal(C._dequant(nes[0].gate), want)
    _ = C.dense_expert_forward(nes[0], x)
    # a card-demoted expert (bf16 scales) is a valid CPU row too
    e_dem = ef.INT4G128.ggml_from_native(back.gate, back.up, back.down)
    assert torch.equal(torch.from_numpy(k.ggml_i4_dequant_float64(e_dem.down)),
                       il.dequant_native_i4_float64(back.down[0], back.down[1].to(torch.float32)))


def test_int4_cold_converter_equals_reference(monkeypatch):
    from flliper.srt import formhp_construct as C

    # formhp-i4layout-1031: the torch-gather cold ring is the A/B path (Notaus); the default is the NVFP4 layout kernels
    # (test_formhp_i4layout_1031)
    monkeypatch.setenv("FLLIPER_FORMHP_I4_LAYOUT_KERNELS", "0")
    ef.set_current(ef.INT4G128)
    exps = [_i4_expert(20 + s) for s in range(4)]
    rows = [ef.INT4G128.ggml_from_native(*e) for e in exps]
    w13 = torch.stack([r.gu for r in rows])
    w2 = torch.stack([r.down for r in rows])
    got = ef.INT4G128.cold_convert()(w13, w2, torch.ones(4), torch.ones(4))
    ref = ef.INT4G128.native_to_marlin(C._native_block([C.NativeExpert(*e) for e in exps]))
    _same_block(ref, got)
    from flliper.srt.layers.moe import formhp_cold_stream as cs

    assert cs._default_convert().__wrapped__ is il.ggml_i4_gate_up_to_marlin and not cs._fp4_codes()
    # and back: Marlin -> ggml-i4 == the rows (scales bf16-rounded: compare against the rounded rows)
    gu, dn = il.marlin_to_ggml_i4(got)
    rounded = [ef.INT4G128.ggml_from_native(*[(p[0], p[1].to(torch.bfloat16), 1.0) for p in e]) for e in exps]
    assert torch.equal(gu, torch.stack([r.gu for r in rounded])) and torch.equal(dn, torch.stack([r.down for r in rounded]))


def test_marlin_call_contract_follows_the_arena():
    from flliper.srt.layers.moe import formhp_marlin_grouped as mg

    blk = ef.INT4G128.native_to_marlin(ef.INT4G128.native_block([_i4_expert(s) for s in range(4)]))
    x = torch.zeros(5, H, dtype=torch.bfloat16)
    ids = torch.full((5, 2), -1, dtype=torch.int32)
    plan = mg.check_marlin_call(x, blk, ids, torch.zeros(5, 2), mode="filtered")
    assert plan.slots == 4 and plan.inter == I
    bad = nl.MarlinExpertBlock(blk.w13, blk.w2, blk.s13.to(torch.float16), blk.s2.to(torch.float16))
    with pytest.raises(mg.MarlinCallError):
        mg.check_marlin_call(x, bad, ids, torch.zeros(5, 2), mode="filtered")
    nv = nl.native_to_marlin(_old_native_block_nvfp4([_nv_expert(s) for s in range(2)]))
    assert mg.check_marlin_call(x, nv, ids, torch.zeros(5, 2), mode="filtered").slots == 2
    assert not mg._exprec_reads(blk) and mg._exprec_reads(nv)


def test_int4_swap_codec_and_payload_converters(monkeypatch):
    from flliper.srt import formhp_construct as C
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    # formhp-i4layout-1031: the reference-converter mover is the A/B path (Notaus); mode gpu is test_formhp_i4layout_1031's
    monkeypatch.setenv("FLLIPER_FORMHP_I4_LAYOUT_KERNELS", "0")
    ef.set_current(ef.INT4G128)
    ne = C.NativeExpert(*_i4_expert(33))
    fields, exact = sc.native_to_payload(ne)
    assert tuple(fields) == sc.marlin_fields() == ("w13", "w2", "s13", "s2") and all(math.isnan(v) for v in exact)
    blk = ef.INT4G128.native_to_marlin(ef.INT4G128.native_block([tuple(_i4_expert(s)) for s in range(3)]))
    codec = sc.MarlinPayloadCodec.from_block(blk)
    assert codec.fields == ("w13", "w2", "s13", "s2")
    buf = torch.zeros(codec.nbytes, dtype=torch.uint8)
    codec.pack({f: v for f, v in fields.items()}, exact, buf)
    got, ex = codec.unpack(buf)
    for f in codec.fields:
        assert torch.equal(got[f].view(torch.uint8), fields[f].reshape(got[f].shape).view(torch.uint8))
    back = sc.payload_to_native(got, ex)
    assert torch.equal(back.down[0], ne.down[0]) and torch.equal(back.down[1], ne.down[1].to(torch.bfloat16))
    e = sc.native_to_ggml(back)
    assert torch.equal(sc.ggml_to_native(e).gate[0], ne.gate[0])
    # block read / write / exact without global scales
    w = sc.block_read(blk, 1)
    assert tuple(w) == ("w13", "w2", "s13", "s2") and all(math.isnan(v) for v in sc.block_exact(blk, 1))
    sc.block_write(blk, 0, w, sc.block_exact(blk, 1))
    for f in blk.fields():
        assert torch.equal(getattr(blk, f)[0], getattr(blk, f)[1])
    # the mover takes the exact reference converters for a format without GPU layout kernels
    mv = sc.ExpertLayoutMover(device="cpu", mode="gpu")
    assert mv.mode == "cpu" and "int4g128" in mv.why_cpu
    pl = mv.cpu_to_marlin([e])
    assert torch.equal(pl[0][0]["w13"], fields["w13"].reshape(pl[0][0]["w13"].shape))
    rows = mv.marlin_to_cpu(pl)
    assert torch.equal(rows[0].gu, e.gu) and torch.equal(rows[0].down, e.down)


def test_store_and_direct_and_zc_follow_the_format():
    from flliper.srt.layers.moe import formhp_cpu_store as st
    from flliper.srt.layers.moe import formhp_swap_direct as sd
    from flliper.srt.layers.moe import formhp_zc as Z

    assert st.layout() == st.LAYOUT == "formhp-cpu-ggml-nvfp4/1"
    assert sd._fields() == sd.FIELDS and Z.zc_wfmt() == Z.ZC_WFMT_NVFP4
    assert [Z.zc_word(m, Z.zc_wfmt()) for m in (0, 1, 2)] == [0, 1, 2]
    ef.set_current(ef.INT4G128)
    assert st.layout() == "formhp-cpu-ggml-i4g128/1"
    assert sd._fields() == ("w13", "w2", "s13", "s2") and sd._gs_fields() == ()
    assert dict(sd._field_params())["w13"] == "w13_weight_packed" and ef.INT4G128.born_in_place
    assert Z.zc_wfmt() == Z.ZC_WFMT_I4 and Z.zc_word(1, Z.zc_wfmt()) == 0x101


def test_marlin_block_from_layer_per_format():
    blk = ef.INT4G128.native_to_marlin(ef.INT4G128.native_block([tuple(_i4_expert(s)) for s in range(2)]))
    P = lambda t: torch.nn.Parameter(t, requires_grad=False)  # noqa: E731
    lay = types.SimpleNamespace(w13_weight_packed=P(blk.w13), w2_weight_packed=P(blk.w2), w13_weight_scale=P(blk.s13),
                                w2_weight_scale=P(blk.s2), quant_method=types.SimpleNamespace(sym=True))
    got = nl.MarlinExpertBlock.from_layer(lay)        # no boot format: read from the parameters
    _same_block(blk, got)
    nv = nl.native_to_marlin(_old_native_block_nvfp4([_nv_expert(s) for s in range(2)]))
    lay2 = types.SimpleNamespace(w13_weight=P(nv.w13), w2_weight=P(nv.w2), w13_weight_scale=P(nv.s13), w2_weight_scale=P(nv.s2),
                                 w13_weight_scale_2=P(nv.gs13.reshape(-1)), w2_weight_scale_2=P(nv.gs2.reshape(-1)))
    got2 = nl.MarlinExpertBlock.from_layer(lay2)
    for f in nv.fields():
        assert torch.equal(getattr(got2, f).view(torch.uint8), getattr(nv, f).view(torch.uint8))


# ---------------------------------------------------------------------------------------------------------------------
# the real Minachist checkpoint
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not os.path.isdir(INT4_CKPT), reason="Minachist checkpoint not on this host")
def test_real_int4_expert_reader_rows_and_arena():
    from flliper.srt import formhp_construct as C
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe import formhp_cpu_store as st

    ef.set_current(ef.INT4G128)
    src = C.CheckpointExpertSource(INT4_CKPT)
    ne = src.native_expert(3, 17)
    assert ne.gate[0].shape == (640, 1280) and ne.gate[1].dtype == torch.float16 and ne.down[1].shape == (2560, 5)
    ts = st.ThreadShardSource(INT4_CKPT)
    ne2 = ts.native_expert(3, 17)
    for a, b in zip((ne.gate, ne.up, ne.down), (ne2.gate, ne2.up, ne2.down)):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2] == 1.0
    e = ef.INT4G128.ggml_from_native(ne.gate, ne.up, ne.down)
    want = il.dequant_native_i4_float64(ne.down[0], ne.down[1])
    assert np.array_equal(k.ggml_i4_dequant_float64(e.down), want.numpy())
    blk = ef.INT4G128.native_to_marlin(C._native_block([ne]))
    assert ef.INT4G128.check_marlin_block(blk, 2560) is None
    got = il.ggml_i4_gate_up_to_marlin(e.gu.unsqueeze(0), e.down.unsqueeze(0))
    _same_block(blk, got)


# ---------------------------------------------------------------------------------------------------------------------
# the interface: axes, adapters, kernel library, parametric entries
# ---------------------------------------------------------------------------------------------------------------------
def test_gptq_adapter_gives_the_ct_record():
    from flliper.srt.expfmt.loaders import compressed_tensors as CT
    from flliper.srt.expfmt.loaders import gptq as GQ

    g = torch.Generator().manual_seed(5)
    w, s, _ = _i4_proj(I, H, g)
    ct = CT.from_tensors({"weight_packed": w.view(torch.int32).reshape(I, H // 8), "weight_scale": s})
    qweight = w.view(torch.int32).reshape(I, H // 8).t().contiguous()           # GPTQ: packed along K, [K/8, N]
    qzeros = torch.full((H // 128, I // 8), 0x77777777, dtype=torch.int32)      # v1 sym constant (zero - 1 = 7)
    gq = GQ.from_tensors({"qweight": qweight, "scales": s.t().contiguous(), "qzeros": qzeros,
                               "g_idx": torch.arange(H, dtype=torch.int32) // 128})
    assert torch.equal(gq.codes, ct.codes) and torch.equal(gq.scales, ct.scales) and gq.factor == ct.factor == 1.0
    with pytest.raises(ef.ExpertFormatError, match="act_order"):
        GQ.from_tensors({"qweight": qweight, "scales": s.t().contiguous(), "g_idx": torch.randperm(H) // 128})
    with pytest.raises(ef.ExpertFormatError, match="int-zp"):
        GQ.from_tensors({"qweight": qweight, "scales": s.t().contiguous(), "qzeros": qzeros + 1})
    cfg = {"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": True, "desc_act": False}}
    fmt, ev = ef.detect_from_config(cfg)
    assert fmt is ef.INT4G128 and "gptq-sym-int4-g128" in ev


def test_kernel_library_and_refusal():
    assert ef.select_kernel("gpu_arena", ef.INT4G128.descriptor, 120).name == "marlin-uint4b8"
    assert ef.select_kernel("cpu", ef.NVFP4.descriptor).name == "avx2-w4a16-ggml-nvfp4"
    # formhp-expfmt-more-1030: plain int-sym 3 bit is the grouped entry's now; a superblock second level is no group descriptor
    odd = ef.FormatDescriptor("int-sym", 3, 64, "float16", "gptq", second_scale="superblock")
    with pytest.raises(ef.FormatStageRefused, match="refuses the format"):
        ef.select_kernel("cpu", odd)
    assert ef.NVFP4.descriptor.ckpt_matrix_bytes(640, 2560) == 640 * 2560 // 2 + 640 * 2560 // 16 + 4
    zp = ef.FormatDescriptor("int-zp", 4, 128, "float16", "awq", zp_dtype="int4")
    assert zp.ckpt_matrix_bytes(256, 256) == 256 * 128 + 512 * 2 + 512 // 2 and "zp:int4" in zp.key
    with pytest.raises(ef.ExpertFormatError):
        ef.FormatDescriptor("int-zp", 4, 128, "float16", "awq")   # int-zp needs zp_dtype


def test_parametric_entry_hook(tmp_path, monkeypatch):
    import dataclasses
    import json

    from flliper.srt.expfmt import entry as E
    from flliper.srt.expfmt import registry as R

    class _Grouped(ef.INT4G128.ops):
        @staticmethod
        def entry_for(desc):
            return dataclasses.replace(GROUPED, descriptor=desc, group=desc.group_size)

    GROUPED = dataclasses.replace(ef.INT4G128, name="grouped-test", descriptor=None)
    desc = ef.FormatDescriptor("int-sym", 4, 64, "float16", "gptq")
    ad = R.LoadAdapter("test-grouped", "grouped-test", lambda d, c, h: (desc, "test") if c.get("grouped") else None,
                       ("qweight",), lambda r, n="": None)
    monkeypatch.setitem(E.FORMATS, "grouped-test", GROUPED)
    monkeypatch.setitem(E._OPS, "grouped-test", _Grouped)
    monkeypatch.setattr(R, "_ADAPTERS", {"test-grouped": ad, **R._ADAPTERS})
    monkeypatch.setattr(E, "_ADAPTERS", R._ADAPTERS)
    (tmp_path / "config.json").write_text(json.dumps({"grouped": True}))
    fmt, ev = ef.detect(str(tmp_path))
    assert fmt.name == "grouped-test" and fmt.descriptor == desc and fmt.group == 64 and "parametric" in ev


# ---------------------------------------------------------------------------------------------------------------------
# 3/n: the boot entry by name, bits-aware Marlin arenas, entry-owned CPU rows (int8 + fp8 descriptors)
# ---------------------------------------------------------------------------------------------------------------------
_INT8 = ef.FormatDescriptor("int-sym", 8, 128, "float16", "ct-int-quantized")
_FP8 = ef.FormatDescriptor("fp8-e4m3", 8, -1, "float32", "ct-float-quantized")


def _param_entry(monkeypatch, desc, ops_extra=None):
    """A parametric test entry 'grouped-t' (registered base without descriptor), the boot entry carrying ``desc``."""
    import dataclasses

    from flliper.srt.expfmt import entry as E

    ns = dict(ops_extra or {})
    Ops = type("_GroupedT", (ef.INT4G128.ops,), {k: staticmethod(v) for k, v in ns.items()})
    base = dataclasses.replace(ef.INT4G128, name="grouped-t", descriptor=None, group=128, marlin_scale_dtype="bfloat16")
    monkeypatch.setitem(E.FORMATS, "grouped-t", base)
    monkeypatch.setitem(E._OPS, "grouped-t", Ops)
    boot = dataclasses.replace(base, descriptor=desc, group=desc.group_size,
                               store_layout=f"formhp-cpu-grouped/{desc.key}/1")
    ef.set_current(boot)
    return base, boot


def _marlin8(E_, H_, I_, group, scale_dtype):
    """A Marlin-shaped 8-bit arena: w13 [E, H/16, 2I x 8 / 2], w2 [E, I/16, H x 8 / 2], scales per group / per channel."""
    g13 = 1 if group < 0 else H_ // group
    g2 = 1 if group < 0 else I_ // group
    return nl.MarlinExpertBlock(torch.zeros(E_, H_ // 16, 8 * I_, dtype=torch.int32),
                                torch.zeros(E_, I_ // 16, 4 * H_, dtype=torch.int32),
                                torch.zeros(E_, g13, 2 * I_, dtype=scale_dtype), torch.zeros(E_, g2, H_, dtype=scale_dtype),
                                fmt="grouped-t")


@pytest.mark.parametrize("desc", [_INT8, _FP8], ids=["int8", "fp8"])
def test_boot_entry_by_name_and_bits_aware_arena(monkeypatch, desc):
    base, boot = _param_entry(monkeypatch, desc)
    blk = _marlin8(3, H, I, desc.group_size, torch.bfloat16)
    assert ef.format_of_marlin_block(blk) is boot and ef.entry_named("grouped-t") is boot   # A: never the placeholder base
    assert blk.code_bits() == 8 and blk.inter == I and blk.hidden == H                     # B: inter = columns / bits
    assert boot.check_marlin_block(blk, H) is None
    assert boot.check_marlin_block(_marlin8(3, H, I, 64 if desc.group_size > 0 else 128, torch.bfloat16), H) is not None
    g13 = 1 if desc.group_size < 0 else H // desc.group_size
    g2 = 1 if desc.group_size < 0 else I // desc.group_size
    assert boot.marlin_layer_bytes(H, I) == 3 * I * H + (g13 * 2 * I + g2 * H) * 2
    from flliper.srt.layers.moe import formhp_marlin_grouped as mg

    common = {"num_bits": 4}
    mg._marlin_format_words(blk, common)
    assert common["num_bits"] == 8 and common["is_fp8"] == (desc.number == "fp8-e4m3")


@pytest.mark.parametrize("desc", [_INT8, _FP8], ids=["int8", "fp8"])
def test_entry_hooks_win_over_the_generic_rules(monkeypatch, desc):
    seen = {}
    _base, boot = _param_entry(monkeypatch, desc, {
        "check_marlin_arena": lambda fmt, block, hidden: seen.setdefault("check", (fmt.descriptor, hidden)) and None,
        "arena_layer_bytes": lambda fmt, h, i: 12345,
        "cpu_rows": lambda fmt, g, u, d: ("rows", fmt.descriptor.key),
        "records_from_cpu_rows": lambda fmt, rows: ("rec", rows),
    })
    blk = _marlin8(2, H, I, desc.group_size, torch.bfloat16)
    assert boot.check_marlin_block(blk, H) is None and seen["check"] == (desc, H)            # B: the entry's own check
    assert boot.marlin_layer_bytes(H, I) == 12345
    assert boot.ggml_from_native(None, None, None) == ("rows", desc.key)                      # C: entry-owned CPU rows
    assert boot.native_from_ggml("R") == ("rec", "R")
    assert boot.store_layout == f"formhp-cpu-grouped/{desc.key}/1"
    from flliper.srt.layers.moe import formhp_cpu_store as st

    assert st.layout() == boot.store_layout
    # the ggml fallback stays for entries without the hooks (NVFP4 / INT4 / GGUF)
    e = ef.INT4G128.ggml_from_native(*_i4_expert(3))
    assert e.gu.shape[-1] == 36


def test_no_subpackage_shadows_the_package_functions():
    """expfmt.adapters() / expfmt.kernels() are functions: a subpackage named adapters/ or kernels/ would shadow them (the
    agreed layout: formats/, loaders/, kernel_impl/)."""
    import flliper.srt.expfmt as pkg

    root = os.path.dirname(pkg.__file__)
    for name in ("adapters", "kernels"):
        assert not os.path.isdir(os.path.join(root, name)) and not os.path.exists(os.path.join(root, name + ".py")), name
        assert callable(getattr(pkg, name)), name


# ---------------------------------------------------------------------------------------------------------------------
# Strata take-over F1 / F2 / E8M0 (strata-uebernahme-1030.md)
# ---------------------------------------------------------------------------------------------------------------------
def test_slot_stride_is_a_multiple_of_every_block_q6k_down_iq4xs_gate_up():
    """PR #3788 (measured): a 256-byte rounding of a mixed Q6_K / IQ4_XS slot misaddressed the experts (NaN, then IMA)."""
    Hh, Ii = 2560, 768
    vq6, bq6 = ef.ggml_block("Q6_K")
    viq, biq = ef.ggml_block("IQ4_XS")
    assert (vq6, bq6, viq, biq) == (256, 210, 256, 136)
    gu = 2 * Ii * ef.ggml_row_bytes("IQ4_XS", Hh)
    dn = Hh * ef.ggml_row_bytes("Q6_K", Ii)
    offs, stride = ef.slot_layout([("gate_up", gu, biq), ("down", dn, bq6)])
    for bb in (biq, bq6):
        assert stride % bb == 0 and offs["down"] % bb == 0 and offs["gate_up"] % bb == 0
    bad = -(-(gu + dn) // 256) * 256                      # the blanket 256 rounding of the measured failure
    assert bad % bq6 != 0 or bad % biq != 0
    ef.check_slot_stride(7, "down", stride, stride)
    with pytest.raises(ef.FormatStageRefused, match=r"layer 7 role down: slot stride .* != kernel step"):
        ef.check_slot_stride(7, "down", bad, stride)


def test_every_builtin_format_answers_every_stage():
    m = ef.stage_matrix({n: f.descriptor for n, f in ef.FORMATS.items() if f.descriptor is not None and n in ("nvfp4", "int4g128")})
    for name, row in m.items():
        assert set(row) == set(ef.STAGES) and "MISSING" not in row.values(), (name, row)
    from flliper.srt.expfmt import registry as R

    odd = ef.FormatDescriptor("int-sym", 2, 64, "float16", "gptq", second_scale="superblock")   # formhp-expfmt-more-1030: no group descriptor
    try:
        ef.register_refusal("cpu", lambda d: d == odd, "no 2-bit CPU kernel", name="refuse-test-2bit")
        with pytest.raises(ef.FormatStageRefused, match="no 2-bit CPU kernel"):
            ef.select_kernel("cpu", odd)
        assert ef.stage_matrix({"odd": odd})["odd"]["cpu"].startswith("refused")
    finally:
        R._KERNELS[:] = [k for k in R._KERNELS if k.name != "refuse-test-2bit"]


def test_e8m0_one_definition():
    assert ef.e8m0_to_float(127) == 1.0 and ef.e8m0_to_float(0) == 2.0 ** -127 and ef.e8m0_to_float(254) == 2.0 ** 127
    assert math.isnan(ef.e8m0_to_float(ef.E8M0_NAN_CODE))


# ---------------------------------------------------------------------------------------------------------------------
# 4/n: the swap mover converts INT4 on the conversion device (one gather per tensor), bit-equal to the reference path
# ---------------------------------------------------------------------------------------------------------------------
def test_int4_device_mover_equals_the_reference_mover(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    monkeypatch.setenv("FLLIPER_FORMHP_I4_LAYOUT_KERNELS", "0")  # formhp-i4layout-1031: the fdev mover is the A/B path now
    ef.set_current(ef.INT4G128)
    rows = [ef.INT4G128.ggml_from_native(*_i4_expert(40 + s)) for s in range(5)]
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_FMT_DEVICE", "0")
    ref = sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=2)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_FMT_DEVICE", "1")
    dev = sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=2)
    assert ref.fdev is None and dev.fdev is not None and dev.mode == ref.mode == "cpu"
    a, b = ref.cpu_to_marlin(rows), dev.cpu_to_marlin(rows)
    for (fa, xa), (fb, xb) in zip(a, b):
        assert tuple(fa) == tuple(fb) == ("w13", "w2", "s13", "s2")
        for f in fa:
            assert torch.equal(fa[f].reshape(fb[f].shape).view(torch.uint8), fb[f].view(torch.uint8)), f
        assert all(math.isnan(v) for v in xa + xb)
    st, ex = dev.cpu_to_marlin_stacked(rows)
    for i, (fa, _x) in enumerate(a):
        for f in fa:
            assert torch.equal(st[f][i:i + 1].view(torch.uint8), fa[f].reshape(st[f][i:i + 1].shape).view(torch.uint8))
    ra, rb = ref.marlin_to_cpu(a), dev.marlin_to_cpu(b)
    for x, y in zip(ra, rb):
        assert torch.equal(x.gu, y.gu) and torch.equal(x.down, y.down) and (x.sg, x.su, x.sd) == (y.sg, y.su, y.sd)
    blk = ef.INT4G128.native_to_marlin(ef.INT4G128.native_block([tuple(_i4_expert(40 + s)) for s in range(5)]))
    sa, sb = ref.slots_to_cpu(blk, [4, 1, 3]), dev.slots_to_cpu(blk, [4, 1, 3])
    for x, y in zip(sa, sb):
        assert torch.equal(x.gu, y.gu) and torch.equal(x.down, y.down)
    codec = sc.MarlinPayloadCodec.from_block(blk)
    run = torch.zeros(3, sc._HDR_BYTES + codec.nbytes, dtype=torch.uint8)
    for j, (f_, x_) in enumerate(a[:3]):
        codec.pack(f_, x_, run[j, sc._HDR_BYTES:])
    qa, qb = ref.rows_to_cpu(codec, run), dev.rows_to_cpu(codec, run)
    for x, y in zip(qa, qb):
        assert torch.equal(x.gu, y.gu) and torch.equal(x.down, y.down)


def test_born_replace_keeps_the_gptq_arena_in_its_allocation():
    """4/n: GPTQ's Marlin repack writes into the born views (formhp_swap_direct.born_replace) -- the arena stays exportable."""
    from flliper.srt.expfmt import entry as E
    from flliper.srt.expfmt.loaders import gptq as GQ
    from flliper.srt.layers.moe import formhp_swap_direct as sd

    ef.set_current(ef.INT4G128, ef.adapters()[[a.name for a in ef.adapters()].index("gptq-sym-int4-g128")])
    assert dict(sd._field_params())["w13"] == "w13_qweight" and sd._gs_fields() == ()
    Ee, Hh, Ii = 3, 256, 128
    specs = [("w13", (Ee, Hh // 8, 2 * Ii), torch.int32), ("w2", (Ee, Ii // 8, Hh), torch.int32),
             ("s13", (Ee, Hh // 128, 2 * Ii), torch.bfloat16), ("s2", (Ee, Ii // 128, Hh), torch.bfloat16)]
    lay = types.SimpleNamespace()
    views = sd.born_tensors(lay, specs, world=3, alloc=lambda n: (("cpu", n), torch.zeros(n, dtype=torch.uint8)))
    for (f, name) in GQ.GPTQ_PARAMS:
        setattr(lay, name, torch.nn.Parameter(views[f], requires_grad=False))
    new = torch.arange(Ee * Hh // 16 * 4 * Ii, dtype=torch.int32).reshape(Ee, Hh // 16, 4 * Ii)  # the Marlin shape
    ptr = lay.w13_qweight.data_ptr()
    assert sd.born_replace(lay, "w13_qweight", new)
    assert lay.w13_qweight.data_ptr() == ptr and tuple(lay.w13_qweight.shape) == tuple(new.shape)
    assert torch.equal(lay.w13_qweight.data, new)
    assert sd._born_intact(lay, 0, lay._formhp_direct_arena) == ""
    assert not sd.born_replace(lay, "w13_qweight", new.to(torch.int64))   # other dtype: the caller replaces as before
    _ = E


def test_kernel_counters_per_stage_card_format(caplog, monkeypatch):
    import logging

    from flliper.srt.expfmt import counters as fxc
    from flliper.srt.layers.moe import formhp_cpu_tier as T

    monkeypatch.setenv("FLLIPER_FORMHP_I4_LAYOUT_KERNELS", "0")  # formhp-i4layout-1031: the torch cold entry (default: triton-ggml-i4-to-marlin)
    fxc.reset_for_tests()
    ef.set_current(ef.INT4G128)
    fxc.count("cold", torch.device("cpu"), 4)
    fxc.count("cpu", None, 2)
    fxc.count("cpu", None)
    snap = fxc.snapshot()
    assert snap == {"cold/cpu/int4g128:torch-ggml-i4-to-marlin": 4, "cpu/cpu/int4g128:avx2-w4a16-ggml-i4": 3}
    ln = fxc.line(only_if_changed=True)
    assert ln.startswith("FORMHP-EXPFMT kernels") and "cpu/cpu/int4g128:avx2-w4a16-ggml-i4=3" in ln
    assert fxc.line(only_if_changed=True) is None          # unchanged: no second line in the next period
    with caplog.at_level(logging.INFO):
        ef.activate_from_checkpoint(INT4_CKPT if os.path.isdir(INT4_CKPT) else None, log=logging.getLogger("t"))
    if os.path.isdir(INT4_CKPT):
        assert "scales fp16->bf16 (marlin act dtype, the decision 1030" in caplog.text
    fxc.reset_for_tests()
    _ = T
