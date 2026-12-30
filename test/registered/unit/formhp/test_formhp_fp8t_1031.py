# SPDX-License-Identifier: Apache-2.0
"""formhp-fp8t-1031: FP8 experts of a Form B tier -- never requantised, compressed-tensors FP8 in the tier module.

The rule (31.10.2026): weights are computed as in the checkpoint, never
requantised or converted; a missing kernel is procured, the format is never changed; Form B is one generic path for every format.

Order 1 -- per-tensor FP8 (``quant_method fp8`` without ``weight_block_size``, compressed-tensors ``strategy tensor``):
  the stock ``Fp8MoEMethod`` / ``CompressedTensorsW8A8Fp8MoE`` ``process_weights_after_loading`` takes max(s_w1, s_w3), dequantises both
  projections and ``scaled_fp8_quant``s them back onto the max scale -- the FP8 bytes of the smaller-scale projection are REWRITTEN.
  Marlin FP8 takes per-channel scales, so gate and up keep their own tensor scales as per-channel scales and the bytes are only repacked.
  The proof below repacks on CPU with the numpy reference of the Marlin layout (the repack is a pure permutation), unpacks the Marlin
  weights again and compares them BYTE FOR BYTE with the checkpoint, and compares the dequantised value (fp8 x own scale) with the
  checkpoint reference (the one rounding Marlin has: the scale to bf16, ``scale_rounding``; the reference carries it).
  The expfmt record path (store / cold / CPU rows / arena build) had its own defect with per-tensor scales: the old TENSOR_ROWS form
  could not be joined into w13 = [gate; up] (``_cat_rows`` refused it by name); the channel form fixes it.

Order 2 -- compressed-tensors FP8 (W8A16 and W8A8, static / dynamic, tensor / channel / block) in the tier module: the MoE scheme knew
  triton / aiter / flashinfer only, so ``marlin_block_from_layer`` refused the module. Under the tier scope it is Marlin W8A16 now
  (W8A8: the activation quantisation is dropped = MORE precision; named log line FORMHP-FP8T-W8A8-AS-W8A16).

Plain pytest, one file, never -n (``PYTHONPATH=python pytest test/registered/unit/formhp/test_formhp_fp8t_1031.py -q``).
"""

from __future__ import annotations

import copy
import glob
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import expfmt_more_synth as S  # noqa: E402
import formhp_conformance_synth_1031 as Y  # noqa: E402
import test_formhp_fmtinv_modules_1031 as M  # noqa: E402

H, I, E = Y.H, Y.I, Y.EXPERTS


# ---------------------------------------------------------------------------------------------------------------------
# the checkpoints: one Case per FP8 convention (synthetic, the exporters' own tensor names)
# ---------------------------------------------------------------------------------------------------------------------
def _gen(strategy):
    def gen(seed, layer, expert, proj):
        r, c = Y.SHAPE[proj]
        g = Y._g(seed, layer, expert, proj)
        q = S.fp8_bytes((r, c), g).to(torch.int64)
        if strategy == "tensor":
            s = S.rand_scales((1,), torch.float32, g, -7, -3)     # gate and up draw their OWN tensor scale (differ by up to 2^4)
        elif strategy == "channel":
            s = S.rand_scales((r, 1), torch.float32, g, -7, -3)
        else:
            s = S.rand_scales((-(-r // 128), c // 128), torch.float32, g, -7, -3)
        return Y.Proj(q, s)

    return gen


def _tensors(native, strategy, static):
    def fn(p, r, c):
        out = {"weight": p.q.to(torch.uint8).view(torch.float8_e4m3fn),
               ("weight_scale_inv" if native and strategy == "block" else "weight_scale"): p.s}
        if static:
            out["input_scale"] = torch.tensor([0.05], dtype=torch.float32)
        return out

    return fn


def _truth(strategy):
    def fn(p, r, c):
        w = p.q.to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float64)
        s = p.s.to(torch.float64)
        if strategy == "block":
            return w * s.repeat_interleave(128, 0)[:r].repeat_interleave(128, 1)
        return w * s.reshape(-1, 1).expand(r, 1) if strategy == "channel" else w * s.reshape(1, 1)

    return fn


def _rec(strategy):
    def fn(p, r, c):
        from flliper.srt.expfmt.record import Projection

        s = p.s.reshape(1, 1).expand(r, 1) if strategy == "tensor" else p.s
        return Projection(p.q.to(torch.uint8).contiguous(), s.contiguous(), 1.0)

    return fn


def _wq(strategy):
    w = {"num_bits": 8, "type": "float", "symmetric": True, "strategy": strategy, "dynamic": False}
    if strategy == "block":
        w["block_structure"] = [128, 128]
    return w


def _aq(kind):
    if kind is None:
        return None
    base = {"num_bits": 8, "type": "float", "symmetric": True}
    return {"static": dict(base, strategy="tensor", dynamic=False), "token": dict(base, strategy="token", dynamic=True),
            "group": dict(base, strategy="group", group_size=128, dynamic=True)}[kind]


def _cfg_ct(strategy, acts):
    return lambda root: Y._write(root, Y._ct(_wq(strategy), "float-quantized", _aq(acts)))


def _cfg_native(strategy, scheme):
    def w(root):
        q = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": scheme}
        if strategy == "block":
            q["weight_block_size"] = [128, 128]
        Y._write(root, {"architectures": ["Qwen4ExpForConditionalGeneration"], "quantization_config": q})

    return w


def _case(cid, label, native, strategy, acts):
    """acts: None (weight-only) | 'static' | 'token' | 'group' (compressed-tensors); native: 'dynamic' | 'static'."""
    packing = "fp8-block" if native else "ct-float-quantized"
    block = strategy == "block"
    desc = dict(number="fp8-e4m3", bits=8, group_size=128 if block else -1, scale_dtype="float32", packing=packing,
                block_rows=128 if block else 1)
    cfg = _cfg_native(strategy, acts) if native else _cfg_ct(strategy, acts)
    static = acts == "static"
    return Y.Case(cid, label, "grouped", 1e-5, _gen(strategy), _tensors(native, strategy, static), cfg, _truth(strategy), _rec(strategy),
                  lambda d, _d=desc: all(getattr(d, k) == v for k, v in _d.items() if k != "scale_dtype"), desc=desc)


CASES = {c.id: c for c in (
    _case("fp8_tensor", "native fp8 per-tensor, dynamic activations", True, "tensor", "dynamic"),
    _case("fp8_tensor_static", "native fp8 per-tensor, static activations (input_scale)", True, "tensor", "static"),
    _case("fp8_block", "native fp8 block [128,128] (weight_scale_inv) -- the stock block path must not requantise either", True, "block", "dynamic"),
    _case("ct_tensor_w8a8_static", "ct float-quantized tensor weights + static tensor activations", False, "tensor", "static"),
    _case("ct_tensor_w8a16", "ct float-quantized tensor weights, weight-only", False, "tensor", None),
    _case("ct_channel_w8a8_dyn", "ct float-quantized channel weights + dynamic token activations", False, "channel", "token"),
    _case("ct_channel_w8a16", "ct float-quantized channel weights, weight-only", False, "channel", None),
    _case("ct_block_w8a8_dyn", "ct float-quantized block [128,128] weights + dynamic group activations", False, "block", "group"),
)}
NATIVE = ("fp8_tensor", "fp8_tensor_static", "fp8_block")
CT = [c for c in CASES if c not in NATIVE]
ALL = list(CASES)
#: the cases whose gate / up carry separate TENSOR scales (the requant defect)
PER_TENSOR = ("fp8_tensor", "fp8_tensor_static", "ct_tensor_w8a8_static", "ct_tensor_w8a16")


@pytest.fixture(scope="module")
def rig():
    with M._Rig() as r:
        yield r


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = {}
    for cid, case in CASES.items():
        d = Y.Data(case)
        d.root = d.write(str(tmp_path_factory.mktemp("fp8t_" + cid)))
        out[cid] = d
    return out


@pytest.fixture(autouse=True)
def _reset_format():
    yield
    from flliper.srt import formhp_expert_format as ef

    ef.set_current(None)


# ---------------------------------------------------------------------------------------------------------------------
# helpers: the CPU Marlin repack (pure permutation: numpy reference of the layout) and the inverse
# ---------------------------------------------------------------------------------------------------------------------
def _cpu_repack(b_q_weight, perm, size_k, size_n, num_bits):
    from flliper.jit_kernel import marlin_w4a8_utils as mu

    assert num_bits == 8
    codes = b_q_weight.t().contiguous().view(torch.uint8)            # int32 [K/4, N] -> bytes [N, K]
    q_w = codes.t().to(torch.int64)                                    # [K, N]
    return mu.marlin_weights(q_w, size_k, size_n, 8, mu.get_weight_perm(8, is_a_8bit=False), is_a_8bit=False)


@pytest.fixture
def cpu_marlin(monkeypatch):
    from flliper.srt.layers.quantization import marlin_utils_fp8 as mf

    monkeypatch.setattr(mf, "gptq_marlin_repack", _cpu_repack, raising=False)
    monkeypatch.setattr(mf, "marlin_make_workspace", lambda device, max_blocks_per_sm=1: torch.zeros(4, dtype=torch.int32))
    return mf


def _unpack_w(w, k, n):
    from flliper.jit_kernel import marlin_w4a8_utils as mu

    return mu.marlin_unpack_weights(w.cpu(), k, n, 8, mu.get_weight_perm(8, is_a_8bit=False), is_a_8bit=False)   # [K, N] bytes


def _arena_scales_f32(s_slot, rows, cols, group):
    """Marlin scales [K/g, N] of ONE expert -> float32 [N, K/g] (the exact inverse: / 2^120, un-permute) -- bf16 values."""
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg
    from flliper.srt.expfmt.descriptor import FormatDescriptor

    d = FormatDescriptor("fp8-e4m3", 8, group, "float32", "fp8-block", block_rows=1)
    return mg._inv_scales(d, s_slot, rows, cols)


def _load_layer(lay, data, layer=0):
    """Every expert tensor of layer ``layer`` through the module's weight loader (the boot's load)."""
    from safetensors import safe_open

    wm = json.load(open(os.path.join(data.root, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(data.root, "model.safetensors"), framework="pt") as fh:
        for k in sorted(wm):
            if f".layers.{layer}." not in k:
                continue
            pr = k.split(".experts.")[1]
            e, proj = int(pr.split(".")[0]), pr.split(".")[1]
            pn = ("w13_" if proj in ("gate_proj", "up_proj") else "w2_") + ".".join(pr.split(".")[2:])
            shard = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}[proj]
            lay.weight_loader(getattr(lay, pn), fh.get_tensor(k), k, shard, e)


def _ref_scale_rows(data, cid, e, pr, layer=0):
    """the checkpoint's scale of every output row of projection ``pr`` (float32 [R, K/g]) -- broadcast, no new value"""
    p = data.proj(layer, e, pr)
    r, c = Y.SHAPE[pr]
    if "block" in cid:
        return p.s.to(torch.float32).repeat_interleave(128, 0)[:r]
    return p.s.to(torch.float32).reshape(-1, 1).expand(r, 1) if p.s.numel() != 1 else p.s.to(torch.float32).reshape(1, 1).expand(r, 1)


def _check_module_equals_checkpoint(lay, data, cid, layer=0, bound_exact_bf16=True):
    """After the repack: bytes of w13 (gate rows | up rows) and w2 == the checkpoint's bytes, byte for byte; the value of every weight
    (fp8 x the scale the module carries) == the checkpoint reference (fp8 x its own scale). The module's scale is the checkpoint's scale
    in bf16 (Marlin's scale dtype -- the one rounding, named ``scale_rounding``): equal to ``scale.to(bf16)`` exactly."""
    qm = lay.quant_method
    assert getattr(qm, "use_marlin", False), cid
    n_i, k_h = I, H
    block = "block" in cid
    grp = 128 if block else -1
    for e in range(E):
        # ---- w13: [gate; up] rows ----
        w13 = _unpack_w(lay.w13_weight.data[e], k_h, 2 * n_i)               # [K, 2I] bytes
        want = torch.cat([data.proj(layer, e, "gate_proj").q, data.proj(layer, e, "up_proj").q], 0).to(torch.int64).t()
        assert torch.equal(w13.to(torch.int64), want), f"{cid} expert {e}: w13 bytes differ from the checkpoint"
        w2 = _unpack_w(lay.w2_weight.data[e], n_i, k_h)
        assert torch.equal(w2.to(torch.int64), data.proj(layer, e, "down_proj").q.to(torch.int64).t()), f"{cid} expert {e}: w2 bytes differ"
        # ---- scales ----
        s13 = _arena_scales_f32(lay.w13_weight_scale.data[e], 2 * n_i, k_h, grp)          # [2I, K/g]
        s2 = _arena_scales_f32(lay.w2_weight_scale.data[e], k_h, n_i, grp)
        ref13 = torch.cat([_ref_scale_rows(data, cid, e, "gate_proj", layer), _ref_scale_rows(data, cid, e, "up_proj", layer)], 0)
        ref2 = _ref_scale_rows(data, cid, e, "down_proj", layer)
        assert torch.equal(s13.to(torch.float32), ref13.to(torch.bfloat16).to(torch.float32)), \
            f"{cid} expert {e}: w13 scales are not the checkpoint's (gate rows | up rows) in bf16"
        assert torch.equal(s2.to(torch.float32), ref2.to(torch.bfloat16).to(torch.float32)), f"{cid} expert {e}: w2 scales differ"
        # ---- value: fp8 x scale vs the checkpoint reference (fp8 x own scale); only the bf16 scale rounding (2^-9) may differ ----
        for pr, rows in (("gate_proj", slice(0, n_i)), ("up_proj", slice(n_i, 2 * n_i))):
            ref = CASES[cid].truth(data.proj(layer, e, pr), *Y.SHAPE[pr])
            w = w13.t()[rows].to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float64)
            sc = s13[rows].to(torch.float64)
            sc = sc.repeat_interleave(128, 1) if sc.shape[1] > 1 else sc
            got = w * sc
            rel = (got - ref).abs().max() / ref.abs().max()
            assert float(rel) <= 2.0 ** -8, f"{cid} expert {e} {pr}: value differs from fp8 x own scale by {float(rel):.3e}"


# =====================================================================================================================
# order 1: per-tensor FP8 is not requantised (native Fp8MoEMethod, tier module = Marlin W8A16)
# =====================================================================================================================
@pytest.mark.parametrize("cid", NATIVE)
def test_native_per_tensor_fp8_keeps_bytes_and_own_scales(rig, data, cpu_marlin, cid):
    fmt, lay = M._build(rig, data[cid].root, patch_cuda=True)
    assert type(lay.quant_method).__name__ == "Fp8MoEMethod" and lay.quant_method.use_marlin
    _load_layer(lay, data[cid])
    lay.quant_method.process_weights_after_loading(lay)
    assert lay.w13_weight.dtype == torch.int32
    _check_module_equals_checkpoint(lay, data[cid], cid)


def test_notaus_restores_the_stock_max_requant(rig, data, cpu_marlin, monkeypatch):
    """FLLIPER_FORMHP_FP8_EXACT_SCALES=0 -> the stock pass: the bytes of the smaller-scale projection are rewritten (proves the test above
    can see a requant: it is red against exactly this)."""
    monkeypatch.setenv("FLLIPER_FORMHP_FP8_EXACT_SCALES", "0")
    from flliper.srt.layers.quantization import fp8 as _fp8

    # the stock pass quantises with the CUDA kernel (``scaled_fp8_quant``); this CPU stand-in is the same arithmetic (x / scale, clamp, e4m3)
    monkeypatch.setattr(_fp8, "scaled_fp8_quant", lambda x, scale: ((x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), scale))
    fmt, lay = M._build(rig, data["fp8_tensor"].root, patch_cuda=True)
    _load_layer(lay, data["fp8_tensor"])
    lay.quant_method.process_weights_after_loading(lay)
    with pytest.raises(AssertionError, match="bytes differ"):
        _check_module_equals_checkpoint(lay, data["fp8_tensor"], "fp8_tensor")


def test_the_exact_switch_is_a_form_b_switch(monkeypatch):
    from flliper.srt.layers.quantization.marlin_utils_fp8 import fp8_pertensor_exact_enabled

    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_FP8_EXACT_SCALES", raising=False)
    from flliper.srt.environ import envs

    with envs.FLLIPER_FORMHP.override(False):
        assert not fp8_pertensor_exact_enabled()           # no Form B: the stock pass is untouched
        assert fp8_pertensor_exact_enabled(always=True)    # a path without stock behaviour (weight-only ct FP8)
    with envs.FLLIPER_FORMHP.override(True):
        assert fp8_pertensor_exact_enabled()
    monkeypatch.setenv("FLLIPER_FORMHP_FP8_EXACT_SCALES", "0")
    with envs.FLLIPER_FORMHP.override(True):
        assert not fp8_pertensor_exact_enabled() and not fp8_pertensor_exact_enabled(always=True)


def test_marlin_scale_form_is_the_per_channel_form_of_prepare_moe_fp8_layer_for_marlin(cpu_marlin):
    """The shape contract of the exact path: (E, 2) gate / up tensor scales -> (E, 1, 2I) channel scales, the first I columns the gate
    scale, the last I the up scale (``prepare_moe_fp8_layer_for_marlin`` w13 branch), w2 (E,) -> (E, 1, H)."""
    import types

    mf = cpu_marlin
    e, k, n = 3, 128, 128
    g = S.gen(5)
    w13 = S.fp8_bytes((e, 2 * n, k), g).view(torch.float8_e4m3fn)
    w2 = S.fp8_bytes((e, k, n), g).view(torch.float8_e4m3fn)
    s13 = torch.tensor([[0.01, 0.04], [0.5, 0.03125], [0.002, 0.002]], dtype=torch.float32)
    s2 = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    lay = types.SimpleNamespace(w13_weight=w13.clone(), w2_weight=w2.clone(), w13_weight_scale=s13.clone(), w2_weight_scale=s2.clone(),
                                hidden_size=k, intermediate_size_per_partition=n, orig_dtype=torch.bfloat16, weight_block_size=None)
    mf.prepare_moe_fp8_layer_for_marlin(lay, size_k_first=False)
    for i in range(e):
        sc = _arena_scales_f32(lay.w13_weight_scale[i], 2 * n, k, -1).reshape(2 * n)
        assert torch.equal(sc[:n], torch.full((n,), float(s13[i, 0].to(torch.bfloat16)))), i
        assert torch.equal(sc[n:], torch.full((n,), float(s13[i, 1].to(torch.bfloat16)))), i
        assert torch.equal(_unpack_w(lay.w13_weight[i], k, 2 * n).t().to(torch.uint8), w13[i].view(torch.uint8))
        assert torch.equal(_arena_scales_f32(lay.w2_weight_scale[i], k, n, -1).reshape(k), torch.full((k,), float(s2[i].to(torch.bfloat16))))


# =====================================================================================================================
# order 1b: the expfmt record path (store / cold / CPU rows / arena build) with per-tensor scales
# =====================================================================================================================
@pytest.mark.parametrize("cid", ALL)
def test_record_path_builds_the_arena_with_each_projections_own_scale(rig, data, cid):
    """Records as the loader reads them -> ``native_to_marlin`` (arena build, was refused for per-tensor FP8: 'w13 cannot share blocks') ->
    ``marlin_to_projections`` back: bytes equal, scales = the checkpoint's own in bf16, gate and up never merged."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg
    from flliper.srt.expfmt.loaders import grouped_common as gcm

    fmt = ef.activate_from_checkpoint(data[cid].root)
    d = fmt.descriptor
    assert int(d.block_rows) == (128 if "block" in cid else 1), d.key
    for e in range(E):
        recs = [fmt.load_projection(data[cid].root, 0, e, pr) for pr in Y.PROJS]
        for pr, rc in zip(Y.PROJS, recs):          # the record is the checkpoint: bytes as shipped, value fp8 x own scale (float64 exact)
            p = data[cid].proj(0, e, pr)
            assert torch.equal(rc.codes, p.q.to(torch.uint8)), (cid, e, pr)
            assert torch.equal(gcm.dequant_f64(d, rc), CASES[cid].truth(p, *Y.SHAPE[pr])), (cid, e, pr)
        blk = mg.native_to_marlin(d, [tuple(recs)], torch.bfloat16, device="cpu")
        g, u, dn = mg.marlin_to_projections(d, blk, 0)
        for pr, back, rc in zip(Y.PROJS, (g, u, dn), recs):
            assert torch.equal(back.codes, rc.codes), (cid, e, pr, "arena bytes")
            want = rc.scales.to(torch.bfloat16).to(torch.float32)
            assert torch.equal(back.scales.to(torch.float32), want), (cid, e, pr, "arena scales")


@pytest.mark.parametrize("cid", ALL)
def test_cpu_rows_and_cold_ring_keep_the_scales_exact(rig, data, cid):
    """store / cold / CPU tier: record -> grouped-blk CPU rows -> record is the identity, and the cold ring's rows -> Marlin arena
    (``rows_to_marlin``) is bit-equal to the arena built from the records (the same bytes, gate and up each with their own scale)."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg
    from flliper.srt.expfmt.kernel_impl import marlin_grouped_batch as mb

    fmt = ef.activate_from_checkpoint(data[cid].root)
    d = fmt.descriptor
    for e in (0, E - 1):
        recs = [fmt.load_projection(data[cid].root, 0, e, pr) for pr in Y.PROJS]
        blks = [gc.blocks_from_projection(d, r) for r in recs]
        for r, b in zip(recs, blks):
            back = gc.projection_from_blocks(d, b)
            assert torch.equal(back.codes, r.codes) and torch.equal(back.scales, r.scales), cid
        ref = mg.native_to_marlin(d, [tuple(recs)], torch.bfloat16, device="cpu")
        got = mb.rows_to_marlin(d, torch.cat(blks[:2], 0).unsqueeze(0), blks[2].unsqueeze(0), torch.bfloat16)
        for f in ("w13", "w2", "s13", "s2"):
            assert torch.equal(getattr(got, f), getattr(ref, f)), (cid, e, f)


def test_per_tensor_gate_and_up_scales_differ_in_the_synthetic_checkpoints(data):
    """guard of the tests above: the synthetic gate / up scales differ, so a max-merge would have been seen"""
    for cid in PER_TENSOR:
        assert any(float(data[cid].proj(0, e, "gate_proj").s) != float(data[cid].proj(0, e, "up_proj").s) for e in range(E)), cid


def test_per_tensor_descriptor_is_the_channel_form(data):
    from flliper.srt import formhp_expert_format as ef

    for cid in PER_TENSOR:
        fmt = ef.activate_from_checkpoint(data[cid].root)
        assert fmt.descriptor.group_size == -1 and int(fmt.descriptor.block_rows) == 1, (cid, fmt.descriptor.key)
        ef.set_current(None)


def test_legacy_tensor_rows_form_is_still_refused_by_name_not_computed_wrong():
    """a record of the old TENSOR_ROWS descriptor cannot join [gate; up] (separate scales): refused by name, never the gate scale on up rows"""
    from flliper.srt.expfmt.descriptor import FormatDescriptor
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg
    from flliper.srt.expfmt.loaders import fp8
    from flliper.srt.expfmt.descriptor import FormatStageRefused

    g = S.gen(9)
    d = FormatDescriptor("fp8-e4m3", 8, -1, "float32", "ct-float-quantized", block_rows=fp8.TENSOR_ROWS)
    mk = lambda s: fp8.fp8_from_tensors({"weight": S.fp8_bytes((I, H), g).view(torch.float8_e4m3fn), "weight_scale": torch.tensor([s], dtype=torch.float32)}, "t", d)  # noqa: E731
    with pytest.raises(FormatStageRefused, match="share blocks"):
        mg.native_to_marlin(d, [(mk(0.01), mk(0.04), fp8.fp8_from_tensors(
            {"weight": S.fp8_bytes((H, I), g).view(torch.float8_e4m3fn), "weight_scale": torch.tensor([0.1], dtype=torch.float32)}, "t", d))], torch.bfloat16, device="cpu")


# =====================================================================================================================
# order 2: compressed-tensors FP8 in the tier module (W8A16 / W8A8, static / dynamic) = Marlin W8A16
# =====================================================================================================================
@pytest.mark.parametrize("cid", CT)
def test_ct_fp8_tier_module_builds_as_marlin(rig, data, cid):
    fmt, lay = M._build(rig, data[cid].root)
    assert lay._formhp_tier_module
    assert type(lay.quant_method).__name__ == "CompressedTensorsFusedMoEMethod"
    assert M._scheme_name(lay) == "CompressedTensorsW8A8Fp8MoE", cid
    assert lay.scheme.use_marlin
    assert lay.scheme.weight_only == cid.endswith("w8a16")


@pytest.mark.parametrize("cid", CT)
def test_ct_fp8_tier_module_equals_the_checkpoint(rig, data, cpu_marlin, cid):
    fmt, lay = M._build(rig, data[cid].root)
    _load_layer(lay, data[cid])
    lay.quant_method.process_weights_after_loading(lay)
    assert lay.w13_weight.dtype == torch.int32 and lay.w2_weight.dtype == torch.int32
    lay.quant_method.use_marlin = True   # _check_module_equals_checkpoint reads the method flag; the CT method forwards to its scheme
    _check_module_equals_checkpoint(lay, data[cid], cid)
    # the arena the tier takes from the module (marlin_block_from_layer) names no refusal
    blk = fmt.marlin_block_from_layer(lay)
    assert blk.w13 is lay.w13_weight.data or torch.equal(blk.w13, lay.w13_weight.data)


@pytest.mark.parametrize("cid", [c for c in CT if not c.endswith("w8a16")])
def test_ct_w8a8_names_the_precision_gain(rig, data, monkeypatch, cid):
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_w8a8_fp8_moe as mod

    seen = []

    class _L:
        def info_once(self, msg, *a, **k):
            seen.append(msg % a if a else msg)

        def __getattr__(self, n):
            return lambda *a, **k: None

    monkeypatch.setattr(mod, "logger", _L())
    M._build(rig, data[cid].root)
    line = [m for m in seen if m.startswith("FORMHP-FP8T-W8A8-AS-W8A16")]
    assert line and "MORE precision" in line[0] and "activations stay bf16" in line[0], seen


def test_ct_w8a16_names_its_form(rig, data, monkeypatch):
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_w8a8_fp8_moe as mod

    seen = []

    class _L:
        def info_once(self, msg, *a, **k):
            seen.append(msg % a if a else msg)

        def __getattr__(self, n):
            return lambda *a, **k: None

    monkeypatch.setattr(mod, "logger", _L())
    M._build(rig, data["ct_channel_w8a16"].root)
    assert any(m.startswith("FORMHP-FP8T-W8A16") for m in seen), seen


def test_ct_notaus_keeps_the_stock_scheme_for_w8a8_and_marlin_for_weight_only(rig, data, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_FP8_TIER_MARLIN", "0")
    _f, lay = M._build(rig, data["ct_tensor_w8a8_static"].root)
    assert not lay.scheme.use_marlin                        # the stock triton / aiter / flashinfer scheme (W8A8 kernels)
    _f, lay = M._build(rig, data["ct_tensor_w8a16"].root)
    assert lay.scheme.use_marlin                            # weight-only FP8 has no other kernel: Marlin, with or without the tier


def test_ct_w8a8_outside_a_tier_keeps_the_stock_scheme(rig, data):
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    ef.activate_from_checkpoint(data["ct_channel_w8a8_dyn"].root)
    lay = FusedMoE(num_experts=E, hidden_size=H, intermediate_size=I, layer_id=0, top_k=2,
                   quant_config=M._quant_config(data["ct_channel_w8a8_dyn"].root), prefix="model.language_model.layers.0.mlp.experts")
    assert not lay._formhp_tier_module and not lay.scheme.use_marlin


def test_ct_w8a16_routes_to_the_fp8_scheme_not_the_int_wna16_scheme(rig, data):
    """``_is_wNa16_group_channel`` takes any channel scheme without input quantisation (it never looks at the number type): a weight-only
    FP8 export used to be handed to CompressedTensorsWNA16MoE, which refuses the float-quantized format"""
    _f, lay = M._build(rig, data["ct_channel_w8a16"].root)
    assert M._scheme_name(lay) == "CompressedTensorsW8A8Fp8MoE"


def test_ct_fp8_in_the_tier_is_no_longer_an_open_format():
    """test_formhp_fmtinv_modules_1031 names the formats the line cannot build (OPEN); compressed-tensors FP8 is not one of them any more and
    its module is pinned here (EXPECTED below)"""
    assert not any("fp8" in k.lower() for k in M.OPEN)
    for cid in CT:
        assert EXPECTED[cid] == ("CompressedTensorsFusedMoEMethod", "CompressedTensorsW8A8Fp8MoE")


#: case id -> (server quant-method class name, scheme class name): the CT FP8 rows of ``test_formhp_fmtinv_modules_1031.EXPECTED``
EXPECTED = {cid: ("CompressedTensorsFusedMoEMethod", "CompressedTensorsW8A8Fp8MoE") for cid in CT}
EXPECTED.update({cid: ("Fp8MoEMethod", "") for cid in NATIVE})


@pytest.mark.parametrize("cid", ALL)
def test_every_expert_tensor_loads_into_the_fp8_module(rig, data, cid):
    from safetensors import safe_open

    fmt, lay = M._build(rig, data[cid].root, patch_cuda=cid in NATIVE)
    want_cls, want_scheme = EXPECTED[cid]
    assert type(lay.quant_method).__name__ == want_cls
    assert M._scheme_name(lay) == want_scheme
    wm = json.load(open(os.path.join(data[cid].root, "model.safetensors.index.json")))["weight_map"]
    n = 0
    with safe_open(os.path.join(data[cid].root, "model.safetensors"), framework="pt") as fh:
        for k in sorted(wm):
            if ".layers.0." not in k:
                continue
            pr = k.split(".experts.")[1]
            e, proj = int(pr.split(".")[0]), pr.split(".")[1]
            pn = ("w13_" if proj in ("gate_proj", "up_proj") else "w2_") + ".".join(pr.split(".")[2:])
            shard = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}[proj]
            assert hasattr(lay, pn), f"{cid}: checkpoint tensor {k} has no module parameter {pn}"
            lay.weight_loader(getattr(lay, pn), fh.get_tensor(k), k, shard, e)
            n += 1
    assert n


# =====================================================================================================================
# META module build with the REAL quantization_config of the HF cache (configs only, no weights)
# =====================================================================================================================
def _hf_cfg(pattern):
    fs = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{pattern}/snapshots/*/config.json"))
    if not fs:
        pytest.skip(f"HF cache has no {pattern}")
    c = json.load(open(fs[0]))
    t = c.get("text_config", c)
    return c, t


def _meta_build(rig, qc, experts, hidden, inter, patch_cuda=False, tier=True):
    import contextlib

    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    tok = fc._TIER_SCOPE.set(tier)
    try:
        with contextlib.ExitStack() as st:
            if patch_cuda:
                from flliper.srt.layers.quantization import fp8 as _fp8

                old = _fp8._is_cuda
                _fp8._is_cuda = True
                st.callback(lambda: setattr(_fp8, "_is_cuda", old))
            with torch.device("meta"):
                lay = FusedMoE(num_experts=experts, hidden_size=hidden, intermediate_size=inter, layer_id=0, top_k=8, quant_config=qc,
                               prefix="model.language_model.layers.0.mlp.experts")
    finally:
        fc._TIER_SCOPE.reset(tok)
    return lay


@pytest.mark.parametrize("pattern", ["Qwen--Qwen3.6-35B-A3B-FP8", "Qwen--Qwen3-30B-A3B-FP8"])
def test_meta_module_of_the_real_hf_fp8_configs(rig, pattern):
    """the real ``quantization_config`` (fp8 block [128, 128]) of the two cached checkpoints at their real expert geometry, built on meta"""
    from flliper.srt import formhp_expert_format as ef

    c, t = _hf_cfg(pattern)
    ef.set_current(None)
    qc = _qm(c["quantization_config"])
    lay = _meta_build(rig, qc, int(t["num_experts"]), int(t["hidden_size"]), int(t["moe_intermediate_size"]), patch_cuda=True)
    assert type(lay.quant_method).__name__ == "Fp8MoEMethod" and lay.quant_method.use_marlin
    assert lay.quant_method.block_quant and lay.w13_weight.is_meta and lay.w13_weight.dtype == torch.float8_e4m3fn


def _qm(q):
    from flliper.srt.layers.quantization import QUANTIZATION_METHODS as QM

    return QM[M._method_of(q)].from_config(q)


def _real_ct_config():
    """the real compressed-tensors FP8 config of the HF cache (RedHatAI FP8-dynamic: float-quantized, channel weights, dynamic token activations)"""
    fs = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--RedHatAI--Qwen3.5-4B-FP8-dynamic/snapshots/*/config.json"))
    if not fs:
        pytest.skip("HF cache has no RedHatAI Qwen3.5-4B-FP8-dynamic")
    q = json.load(open(fs[0]))["quantization_config"]
    q = copy.deepcopy(q)
    q.pop("ignore", None)
    return q


@pytest.mark.parametrize("variant", ["real_channel_dynamic", "tensor_static", "weight_only_channel", "weight_only_tensor"])
def test_meta_module_of_real_ct_fp8_configs_at_qwen3_6_35b_geometry(rig, variant):
    from flliper.srt import formhp_expert_format as ef

    c, t = _hf_cfg("Qwen--Qwen3.6-35B-A3B-FP8")
    q = _real_ct_config()
    grp = q["config_groups"]["group_0"]
    if variant == "tensor_static":
        grp["weights"]["strategy"] = "tensor"
        grp["input_activations"].update(strategy="tensor", dynamic=False)
    elif variant == "weight_only_channel":
        grp["input_activations"] = None
    elif variant == "weight_only_tensor":
        grp["weights"]["strategy"] = "tensor"
        grp["input_activations"] = None
    ef.set_current(None)
    lay = _meta_build(rig, _qm(q), int(t["num_experts"]), int(t["hidden_size"]), int(t["moe_intermediate_size"]))
    assert M._scheme_name(lay) == "CompressedTensorsW8A8Fp8MoE" and lay.scheme.use_marlin
    assert lay.w13_weight.is_meta and lay.w13_weight.dtype == torch.float8_e4m3fn
    assert lay.w13_weight_scale.is_meta
    if "tensor" in variant:
        assert tuple(lay.w13_weight_scale.shape) == (int(t["num_experts"]), 2)         # gate / up kept apart until the repack
    assert lay.orig_dtype == torch.bfloat16
