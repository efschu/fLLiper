# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: the parametric entry "grouped" through the format layer's stage interface, and the AWQ check
against the real cyankiwi checkpoint (cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4, compressed-tensors int4 asym g32).

(a) synthetic: entry_for -> boot entry; entry_named / format_of_marlin_block return it; check_marlin_block / marlin_layer_bytes /
    cpu_rows / records_from_cpu_rows / native_block / native_to_marlin go through the grouped ops; a fake checkpoint dir is detected
    and read through the boot adapter (activate_from_checkpoint).
(b) real checkpoint (skipped when absent): detection, the record of layer 0 / 3 experts == compressed-tensors' OWN
    ``unpack_from_int32`` + ``dequantize`` (the exporter's library as the independent reference) bit for bit in fp32; the CPU kernel
    on a real expert vs the float64 oracle; on a card (if visible) the Marlin arena vs the oracle.

Plain pytest, one file, never -n.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import expfmt_more_synth as S  # noqa: E402
from flliper.srt import expfmt as E  # noqa: E402
from flliper.srt.expfmt import entry as EN  # noqa: E402
from flliper.srt.expfmt.descriptor import FormatDescriptor  # noqa: E402
from flliper.srt.expfmt.formats import grouped as G  # noqa: E402
from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg  # noqa: E402
from flliper.srt.expfmt.loaders import grouped_common as gcm  # noqa: E402

AWQ_DIR = os.environ.get("FORMHP_AWQ_CKPT", "/models/Qwen3.8-Flash-Next-AWQ-INT4-cyankiwi")
D = FormatDescriptor("int-zp", 4, 32, "bfloat16", "ct-pack-quantized", zp_dtype="int4")
H, I = 256, 128


@pytest.fixture(autouse=True)
def _grouped_blk_way(monkeypatch):
    """formhp-awqway-1031: this file pins the grouped-blk engine / entry (the 4-bit integer descriptors take the NVFP4 way by
    default -- test_formhp_awqway_1031 / _gpu_1031 pin that one); FLLIPER_FORMHP_GROUPED_NVFP4WAY=0 = the grouped-blk way."""
    monkeypatch.setenv("FLLIPER_FORMHP_GROUPED_NVFP4WAY", "0")


@pytest.fixture
def boot_grouped():
    old = EN._CURRENT
    ent = G.GROUPED.ops.entry_for(D)
    E.set_current(ent)
    yield ent
    E.set_current(old)


def _rec(rows, cols, seed):
    g = S.gen(seed)
    q = torch.randint(0, 16, (rows, cols), generator=g).to(torch.uint8)
    s = S.rand_scales((rows, cols // 32), torch.bfloat16, g, -7, -4)
    z = torch.randint(0, 16, (rows, cols // 32), generator=g).to(torch.uint8)
    return gcm.make_projection(D, gcm.pack_bitstream(q, 4), s, zeros=z)


def test_entry_through_stage_interface(boot_grouped):
    ent = boot_grouped
    assert E.entry_named("grouped") is ent and ent.descriptor == D
    ex = [(_rec(I, H, 1 + 3 * e), _rec(I, H, 2 + 3 * e), _rec(H, I, 3 + 3 * e)) for e in range(2)]
    nb = ent.native_block(ex)
    blk = ent.native_to_marlin(nb)                       # CPU reference layout (records on the CPU)
    assert blk.fmt == "grouped" and E.format_of_marlin_block(blk) is ent
    assert ent.check_marlin_block(blk, H) is None
    assert ent.marlin_layer_bytes(H, I) == mg.arena_layer_bytes(D, H, I) == blk.nbytes() // 2
    assert "z13" in ent.marlin_fields and "z2" in ent.marlin_fields
    rows = ent.cpu_rows_from_native(*ex[0])
    assert isinstance(rows, gc.GroupedCpuRows) and rows.fmt_word == gc.FMT_WORD
    back = ent.native_from_ggml(rows)
    assert all(torch.equal(a.codes, b.codes) and torch.equal(a.zeros, b.zeros) for a, b in zip(ex[0], back))
    assert ent.ckpt_layer_bytes(H, I) == 2 * D.ckpt_matrix_bytes(I, H) + D.ckpt_matrix_bytes(H, I)
    assert ent.stage_kernel("cpu").name == "avx2-grouped" and ent.stage_kernel("gpu_arena", 86).name == "marlin-grouped"


def test_fake_checkpoint_detect_and_read(tmp_path):
    from safetensors.torch import save_file

    cfg = {"architectures": ["Qwen4ExpForConditionalGeneration"], "quantization_config": {
        "quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": {"group_0": {
            "format": "pack-quantized", "targets": ["Linear"], "input_activations": None,
            "weights": {"num_bits": 4, "type": "int", "symmetric": False, "strategy": "group", "group_size": 32,
                        "zp_dtype": "torch.int8"}}}}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    g = S.gen(5)
    q = torch.randint(-8, 8, (I, H), generator=g, dtype=torch.int8)
    z = torch.randint(-8, 8, (I, H // 32), generator=g, dtype=torch.int8)
    s = S.rand_scales((I, H // 32), torch.bfloat16, g)
    base = "model.language_model.layers.0.mlp.experts.0.gate_proj"
    save_file({f"{base}.weight_packed": S.ct_pack_to_int32(q, 4, 1), f"{base}.weight_scale": s,
               f"{base}.weight_zero_point": S.ct_pack_to_int32(z, 4, 0),
               f"{base}.weight_shape": torch.tensor([I, H], dtype=torch.int64)}, str(tmp_path / "model.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        f"{base}.{s_}": "model.safetensors" for s_ in ("weight_packed", "weight_scale", "weight_zero_point", "weight_shape")}}))
    old = EN._CURRENT
    try:
        fmt = E.activate_from_checkpoint(str(tmp_path))
        assert fmt.name == "grouped" and fmt.descriptor.key == D.key, fmt.descriptor
        p = fmt.load_projection(str(tmp_path), 0, 0, "gate_proj")
        want = S.expect_int(q.to(torch.int32), z.to(torch.int32), s, H, 32)
        assert torch.equal(gcm.dequant_f32(fmt.descriptor, p).view(torch.int32), want.view(torch.int32))
    finally:
        E.set_current(old)


# ---- the real cyankiwi checkpoint ---------------------------------------------------------------------------------------
real = pytest.mark.skipif(not os.path.exists(os.path.join(AWQ_DIR, "model.safetensors.index.json")),
                          reason="cyankiwi AWQ checkpoint not on this host")


def _real_expert(fmt, layer, e):
    return tuple(fmt.load_projection(AWQ_DIR, layer, e, p) for p in ("gate_proj", "up_proj", "down_proj"))


def _ct_reference(layer, e, proj):
    """compressed-tensors' own unpack + dequantize (the exporter's library), fp32."""
    from safetensors import safe_open

    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
    from compressed_tensors.quantization import QuantizationArgs
    from compressed_tensors.quantization.lifecycle.forward import dequantize
    from flliper.srt.layers.moe.formhp_cpu_nvfp4 import checkpoint_weight_map

    wm = checkpoint_weight_map(AWQ_DIR)
    base = f"model.language_model.layers.{layer}.mlp.experts.{e}.{proj}"
    t = {}
    for suf in ("weight_packed", "weight_scale", "weight_zero_point", "weight_shape"):
        with safe_open(os.path.join(AWQ_DIR, wm[f"{base}.{suf}"]), framework="pt") as fh:
            t[suf] = fh.get_tensor(f"{base}.{suf}")
    shape = torch.Size([int(x) for x in t["weight_shape"]])
    xq = unpack_from_int32(t["weight_packed"], 4, shape, packed_dim=1)
    ng = t["weight_scale"].shape[1]
    zp = unpack_from_int32(t["weight_zero_point"], 4, torch.Size([shape[0], ng]), packed_dim=0)
    args = QuantizationArgs(num_bits=4, type="int", symmetric=False, strategy="group", group_size=32)
    # compressed-tensors' dequantize multiplies in the scale dtype (bf16) and casts afterwards: its value is bf16(exact product)
    return xq, zp, t["weight_scale"], dequantize(xq, t["weight_scale"], zp, args=args, dtype=torch.float32)


@real
def test_real_cyankiwi_record_equals_compressed_tensors():
    old = EN._CURRENT
    try:
        fmt = E.activate_from_checkpoint(AWQ_DIR)
        assert fmt.name == "grouped" and fmt.descriptor.key.startswith("int-zp:4b/g32/bfloat16"), fmt.descriptor.key
        for layer, e in ((0, 0), (0, 511), (17, 123)):
            for proj, rec in zip(("gate_proj", "up_proj", "down_proj"), _real_expert(fmt, layer, e)):
                xq, zp, sc, want = _ct_reference(layer, e, proj)
                # the integers and scales of the record ARE the library's (codes / zeros carry the +8 pack offset of both)
                assert torch.equal(gcm.unpack_bitstream(rec.codes, 4).to(torch.int16), xq.to(torch.int16) + 8)
                assert torch.equal(rec.zeros.to(torch.int16), zp.to(torch.int16) + 8)
                assert torch.equal(rec.scales, sc)
                got = gcm.dequant_f32(fmt.descriptor, rec)           # exact fp32 product (q - z) * s
                exact = (xq.to(torch.float64) - zp.to(torch.float64).repeat_interleave(32, 1)) * \
                    sc.to(torch.float64).repeat_interleave(32, 1)
                assert torch.equal(got.to(torch.float64), exact)
                assert torch.equal(got.to(torch.bfloat16), want.to(torch.bfloat16)), (layer, e, proj)
    finally:
        E.set_current(old)


@real
def test_real_cyankiwi_cpu_and_gpu_vs_oracle():
    old = EN._CURRENT
    try:
        fmt = E.activate_from_checkpoint(AWQ_DIR)
        d = fmt.descriptor
        ex = [_real_expert(fmt, 5, e) for e in (7, 300)]
        x = (torch.randn(3, 2560, generator=S.gen(9)) * 0.3).to(torch.bfloat16)
        from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
        from flliper.srt.layers.moe.formhp_cpu_tier import CpuTier

        k._reset_tier_kernel_for_tests()
        assert k.tier_kernel() == k.KERNEL_EXT and "PASSED" in k.tier_kernel_why(), k.tier_kernel_why()
        tier = CpuTier(threads_per_ccd=2, knobs={"kernel": k.KERNEL_EXT})   # the tier engine itself (KERNEL_EXT, grouped rows)
        try:
            for gate, up, down in ex:
                rows = tier.place([gc.cpu_rows(d, gate, up, down)])[0]
                out = tier.run([(rows, x.float())])[0]
                gv, uv = gcm.matvec_f64(d, gate, x), gcm.matvec_f64(d, up, x)
                ref = gcm.matvec_f64(d, down, gv / (1 + torch.exp(-gv)) * uv)
                assert float((out.double() - ref).norm() / ref.norm()) <= 1e-5
                assert torch.equal(out.view(torch.int32), gc.expert_forward(rows, x, d).view(torch.int32))
        finally:
            tier.close()
            k._reset_tier_kernel_for_tests()
        if torch.cuda.is_available():
            from flliper.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe

            for i in range(torch.cuda.device_count()):
                dev = torch.device("cuda", i)
                torch.cuda.set_device(dev)
                blk = mg.native_to_marlin(d, ex, torch.bfloat16, device=dev)
                assert mg.check_arena(d, blk, 2560) is None
                ids = torch.tensor([[0, 1], [1, 0], [0, 1]], dtype=torch.int32)
                w = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]], dtype=torch.float32)
                got = fused_marlin_moe(hidden_states=x.to(dev), w1=blk.w13, w2=blk.w2, w1_scale=blk.s13, w2_scale=blk.s2,
                                       gating_output=w.to(dev), topk_weights=w.to(dev), topk_ids=ids.to(dev), global_num_experts=2,
                                       w1_zeros=blk.z13, w2_zeros=blk.z2, num_bits=4)
                ref = torch.zeros(3, 2560, dtype=torch.float64)
                for t in range(3):
                    for j in range(2):
                        gate, up, down = ex[int(ids[t, j])]
                        xv = x[t:t + 1]
                        gv, uv = gcm.matvec_f64(d, gate, xv), gcm.matvec_f64(d, up, xv)
                        ref[t] += float(w[t, j]) * gcm.matvec_f64(d, down, gv / (1 + torch.exp(-gv)) * uv)[0]
                rel = float((got.double().cpu() - ref).norm() / ref.norm())
                assert rel < 2e-2, (dev, rel)
    finally:
        E.set_current(old)
