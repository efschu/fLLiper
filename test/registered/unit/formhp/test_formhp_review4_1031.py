# SPDX-License-Identifier: Apache-2.0
"""formhp-review4-1031: findings of the fourth review (commit 31153fb09, formhp-fp8t-1031) before formb226 (CPU only, never -n).

1. ``FLLIPER_FORMHP_FP8_EXACT_SCALES`` is registered in ``environ.Envs`` (default ON), like its sibling FLLIPER_FORMHP_FP8_TIER_MARLIN.
2. ``get_moe_scheme`` redirects ONLY 8-bit float weight-only (tensor / channel) to the FP8 scheme: int WNA16 (4 / 8 bit), NVFP4,
   W8A8-int8, FP8 W8A8 and FP8 weight-only with another strategy keep their branch.
3. A weight-only FP8 scheme with no Marlin runner (explicit triton / flashinfer backend, HIP) is refused by name: the other runners of
   the scheme quantise the activations (a silent W8A8 run of a W8A16 export).
4. ``prepare_fp8_moe_for_marlin`` pads PER-CHANNEL w13 scales with the zero-padded rows (the unaligned expert shard of an uneven split),
   and sets ``layer.weight_block_size`` at a geometry where the old (None) form is not a loud shape error but silently wrong scales.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import expfmt_more_synth as S  # noqa: E402
import test_formhp_fp8t_1031 as T  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------
# 1. registration
# ---------------------------------------------------------------------------------------------------------------------
def test_exact_scales_notaus_is_registered_and_default_on(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.delenv("FLLIPER_FORMHP_FP8_EXACT_SCALES", raising=False)
    assert envs.FLLIPER_FORMHP_FP8_EXACT_SCALES.get() is True
    monkeypatch.setenv("FLLIPER_FORMHP_FP8_EXACT_SCALES", "0")
    assert envs.FLLIPER_FORMHP_FP8_EXACT_SCALES.get() is False


# ---------------------------------------------------------------------------------------------------------------------
# 2. routing of get_moe_scheme
# ---------------------------------------------------------------------------------------------------------------------
def _qa(**kw):
    from compressed_tensors.quantization import QuantizationArgs

    base = dict(num_bits=8, type="float", symmetric=True, strategy="channel", dynamic=False)
    base.update(kw)
    return QuantizationArgs(**base)


def _route(monkeypatch, weights, inputs, quant_format="pack-quantized"):
    """the class name get_moe_scheme picks for (weights, input_activations); every scheme class is a recording stub"""
    from flliper.srt.layers.quantization.compressed_tensors import compressed_tensors as ct

    names = ("CompressedTensorsW8A8Fp8MoE", "CompressedTensorsWNA16MoE", "CompressedTensorsWNA16TritonMoE", "CompressedTensorsW4A4Nvfp4MoE",
             "CompressedTensorsMxInt4MoE", "CompressedTensorsWNA16A8MoE")
    for n in names:
        if hasattr(ct, n):
            monkeypatch.setattr(ct, n, (lambda _n: lambda *a, **k: _n)(n))
    monkeypatch.setattr(ct, "require_w4a8_moe_scheme", lambda: None, raising=False)
    # formhp-ctnv-1031: the NVFP4 W4A4 row is the stock native scheme ON BLACKWELL OUTSIDE A TIER (a card without Blackwell FP4 or a tier module takes the
    # compressed-tensors NVFP4 W4A16 scheme, test_formhp_ctnv_1031.py): pin the context, not the box this runs on
    from flliper.srt import formhp_construct as _fc
    from flliper.srt.layers.quantization import fp8_utils as _fu

    monkeypatch.setattr(_fu, "is_blackwell_supported", lambda: True)
    monkeypatch.setattr(_fc, "in_tier_module_scope", lambda: False)
    cfg = ct.CompressedTensorsConfig.__new__(ct.CompressedTensorsConfig)
    cfg.quant_format = quant_format
    monkeypatch.setattr(ct.CompressedTensorsConfig, "_add_fused_moe_to_target_scheme_map", lambda self: None)
    monkeypatch.setattr(ct.CompressedTensorsConfig, "get_scheme_dict",
                        lambda self, layer, name=None: {"weights": weights, "input_activations": inputs})
    try:
        return cfg.get_moe_scheme(types.SimpleNamespace(), "model.layers.0.mlp.experts")
    except Exception as e:  # noqa: BLE001 -- the branch's own refusal also names the branch it took
        return f"raised:{type(e).__name__}"


def test_weight_only_float8_tensor_and_channel_go_to_the_fp8_scheme(monkeypatch):
    for strategy in ("tensor", "channel"):
        assert _route(monkeypatch, _qa(strategy=strategy), None, "float-quantized") == "CompressedTensorsW8A8Fp8MoE", strategy


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("strategy,gs", [("group", 128), ("channel", None)])
def test_int_wna16_keeps_its_branch(monkeypatch, bits, strategy, gs):
    w = _qa(num_bits=bits, type="int", strategy=strategy, group_size=gs)
    got = _route(monkeypatch, w, None)
    assert got in ("CompressedTensorsWNA16MoE", "CompressedTensorsWNA16TritonMoE"), got


def test_float8_weight_only_group_strategy_is_not_redirected(monkeypatch):
    """_is_fp8_w8a16 knows tensor / channel only: a float8 GROUP export keeps the branch it always had (the WNA16 one)"""
    got = _route(monkeypatch, _qa(strategy="group", group_size=128), None, "float-quantized")
    assert got != "CompressedTensorsW8A8Fp8MoE", got


def test_float4_weight_only_is_not_redirected(monkeypatch):
    got = _route(monkeypatch, _qa(num_bits=4, strategy="group", group_size=16), None, "float-quantized")
    assert got != "CompressedTensorsW8A8Fp8MoE", got


def test_nvfp4_w4a4_keeps_its_branch(monkeypatch):
    w = _qa(num_bits=4, strategy="tensor_group", group_size=16)
    i = _qa(num_bits=4, strategy="tensor_group", group_size=16, dynamic="local")
    assert _route(monkeypatch, w, i, "nvfp4-pack-quantized") == "CompressedTensorsW4A4Nvfp4MoE"


def test_w8a8_int8_never_reaches_the_fp8_scheme(monkeypatch):
    w = _qa(type="int", strategy="channel")
    i = _qa(type="int", strategy="token", dynamic=True)
    got = _route(monkeypatch, w, i, "int-quantized")
    assert got != "CompressedTensorsW8A8Fp8MoE", got


def test_w8a8_fp8_keeps_its_branch_with_its_input_quantisation(monkeypatch):
    w = _qa(strategy="channel")
    i = _qa(strategy="token", dynamic=True)
    assert _route(monkeypatch, w, i, "float-quantized") == "CompressedTensorsW8A8Fp8MoE"


# ---------------------------------------------------------------------------------------------------------------------
# 3. weight-only FP8 without a Marlin runner is refused by name
# ---------------------------------------------------------------------------------------------------------------------
def _scheme(monkeypatch, backend, tier=False, hip=False):
    from flliper.srt.layers.moe import MoeRunnerBackend
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_w8a8_fp8_moe as mod

    monkeypatch.setattr(mod, "get_moe_runner_backend", lambda: backend)
    monkeypatch.setattr(mod, "_is_hip", hip)
    from flliper.srt import formhp_construct as fc
    from flliper.srt.environ import envs

    monkeypatch.setattr(fc, "in_tier_module_scope", lambda: tier)
    with envs.FLLIPER_FORMHP.override(tier):
        return mod.CompressedTensorsW8A8Fp8MoE(_qa(strategy="tensor"), None)


def test_weight_only_fp8_with_an_explicit_non_marlin_backend_is_refused(monkeypatch):
    from flliper.srt.layers.moe import MoeRunnerBackend

    for b in (MoeRunnerBackend.TRITON, MoeRunnerBackend.FLASHINFER_TRTLLM):
        with pytest.raises(ValueError, match="Marlin kernel only"):
            _scheme(monkeypatch, b)


def test_weight_only_fp8_on_hip_is_refused(monkeypatch):
    from flliper.srt.layers.moe import MoeRunnerBackend

    with pytest.raises(ValueError, match="Marlin kernel only"):
        _scheme(monkeypatch, MoeRunnerBackend.AUTO, hip=True)


def test_weight_only_fp8_with_auto_or_marlin_backend_is_marlin(monkeypatch):
    from flliper.srt.layers.moe import MoeRunnerBackend

    assert _scheme(monkeypatch, MoeRunnerBackend.AUTO).use_marlin
    assert _scheme(monkeypatch, MoeRunnerBackend.MARLIN).use_marlin
    assert _scheme(monkeypatch, MoeRunnerBackend.TRITON, tier=True).use_marlin     # the tier module is Marlin whatever the global backend


# ---------------------------------------------------------------------------------------------------------------------
# 4. prepare_fp8_moe_for_marlin
# ---------------------------------------------------------------------------------------------------------------------
def _layer(e, k, n, w13_scale, w2_scale):
    g = S.gen(21)
    return types.SimpleNamespace(
        w13_weight=S.fp8_bytes((e, 2 * n, k), g).view(torch.float8_e4m3fn), w2_weight=S.fp8_bytes((e, k, n), g).view(torch.float8_e4m3fn),
        w13_weight_scale=w13_scale, w2_weight_scale=w2_scale, hidden_size=k, intermediate_size_per_partition=n, orig_dtype=torch.bfloat16,
        moe_runner_config=types.SimpleNamespace(apply_router_weight_on_input=False, is_gated=True, activation="silu"))


@pytest.fixture
def cpu_marlin(monkeypatch):
    from flliper.srt.layers.quantization import marlin_utils_fp8 as mf

    monkeypatch.setattr(mf, "gptq_marlin_repack", T._cpu_repack, raising=False)
    monkeypatch.setattr(mf, "marlin_make_workspace", lambda device, max_blocks_per_sm=1: torch.zeros(4, dtype=torch.int32))
    return mf


@pytest.mark.parametrize("n", [32, 96])
def test_per_channel_w13_scales_are_padded_with_the_rows(cpu_marlin, n):
    """n = 32: n_pad = 64 is a multiple of n, the old repack broadcast every channel scale TWICE (silently wrong); n = 96 asserted"""
    mf = cpu_marlin
    e, k = 2, 128
    g = S.gen(3)
    s13 = S.rand_scales((e, 2 * n, 1), torch.float32, g, -7, -3)
    s2 = S.rand_scales((e, k, 1), torch.float32, g, -7, -3)
    lay = _layer(e, k, n, s13.clone(), s2.clone())
    w13_before, w2_before = lay.w13_weight.clone(), lay.w2_weight.clone()
    mf.prepare_fp8_moe_for_marlin(lay, block_quant=False, weight_block_size=None)
    n_pad = lay.intermediate_size_per_partition
    assert n_pad == 64 * -(-n // 64)
    for i in range(e):
        sc = T._arena_scales_f32(lay.w13_weight_scale[i], 2 * n_pad, k, -1).reshape(2 * n_pad)
        want = s13[i].reshape(2, n).to(torch.bfloat16).to(torch.float32)
        assert torch.equal(sc.reshape(2, n_pad)[:, :n], want), f"expert {i}: gate / up channel scales moved"
        w = T._unpack_w(lay.w13_weight[i], k, 2 * n_pad).t().to(torch.uint8).reshape(2, n_pad, k)
        assert torch.equal(w[:, :n], w13_before[i].view(torch.uint8).reshape(2, n, k)), f"expert {i}: bytes changed"
        assert not w[:, n:].any(), "padded rows are zero weights"
        assert torch.equal(T._arena_scales_f32(lay.w2_weight_scale[i], k, n_pad, -1).reshape(k), s2[i].reshape(k).to(torch.bfloat16).to(torch.float32))


def test_per_tensor_scales_are_untouched_by_the_padding(cpu_marlin):
    mf = cpu_marlin
    e, k, n = 2, 128, 96
    s13 = torch.tensor([[0.01, 0.04], [0.5, 0.03125]], dtype=torch.float32)
    s2 = torch.tensor([0.1, 0.2], dtype=torch.float32)
    lay = _layer(e, k, n, s13.clone(), s2.clone())
    mf.prepare_fp8_moe_for_marlin(lay, block_quant=False, weight_block_size=None)
    n_pad = lay.intermediate_size_per_partition
    for i in range(e):
        sc = T._arena_scales_f32(lay.w13_weight_scale[i], 2 * n_pad, k, -1).reshape(2, n_pad)
        assert torch.equal(sc[0], torch.full((n_pad,), float(s13[i, 0].to(torch.bfloat16))))
        assert torch.equal(sc[1], torch.full((n_pad,), float(s13[i, 1].to(torch.bfloat16))))


def test_block_scales_reach_the_marlin_group_form_at_a_geometry_where_the_none_form_is_silent(cpu_marlin):
    """k = 256, n = 128, block 128: the (E, 2, 2) block scales hold 4 values per expert and size_n = 256 is a multiple of 4 -- with
    ``layer.weight_block_size`` None the channel branch broadcast them WITHOUT a shape error (every row some other block's scale)"""
    mf = cpu_marlin
    e, k, n = 2, 256, 128
    g = S.gen(5)
    s13 = S.rand_scales((e, 2 * (n // 128), k // 128), torch.float32, g, -7, -3)
    s2 = S.rand_scales((e, k // 128, n // 128), torch.float32, g, -7, -3)
    lay = _layer(e, k, n, s13.clone(), s2.clone())
    mf.prepare_fp8_moe_for_marlin(lay, block_quant=True, weight_block_size=[128, 128])
    assert lay.weight_block_size == [128, 128]
    for i in range(e):
        got13 = T._arena_scales_f32(lay.w13_weight_scale[i], 2 * n, k, 128)             # [2n, k/128]
        want13 = s13[i].repeat_interleave(128, 0)[: 2 * n].to(torch.bfloat16).to(torch.float32)
        assert torch.equal(got13, want13), f"expert {i}: w13 block scales"
        got2 = T._arena_scales_f32(lay.w2_weight_scale[i], k, n, 128)
        assert torch.equal(got2, s2[i].repeat_interleave(128, 0)[:k].to(torch.bfloat16).to(torch.float32)), f"expert {i}: w2 block scales"
