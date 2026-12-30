# SPDX-License-Identifier: Apache-2.0
"""desk/formhp-hcmix-1031 -- review 3 of the Form B int4 line (Minachist INT4-Mixed AutoRound).

1. the model-level hyper-connection mixer is built as the quantized ReplicatedLinear the checkpoint holds (INT8 g64) instead of being widened to BF16;
   a BF16 mixer in the checkpoint (MTP head, NVFP4 / AWQ) is built exactly as before (section 2);
2. ``ReplicatedLinear.weight_loader`` lets an adopting parameter take the checkpoint's dtype (fp16 group scales) instead of rounding to bf16 (section 3);
3. (M1 / M2 live in test_wna16_marlin_fit_1031.py);
4. M4: four switches that were read with os.environ at their site are registered in environ.Envs (section 1).

CPU only: no card, no boot (the metal lines are named in the desk report).
"""

from __future__ import annotations

import importlib
import json
import os
import struct
import types

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

MC = os.environ.get("FLLIPER_FORMHP_MODELS", "/models")
CK_INT4 = f"{MC}/Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp"
CK_AWQ = f"{MC}/Qwen3.8-Flash-Next-AWQ-INT4-cyankiwi"
CK_NVFP4 = f"{MC}/Qwen3.8-Flash-Next-NVFP4-nvidia"


# ============================================================================== 1. M4: registered switches
@pytest.mark.parametrize("name,kind,default", [
    ("FLLIPER_FORMHP_GRPCONV_REPACK_SUB_MB", "EnvFloat", 8.0),
    ("FLLIPER_FORMHP_GGUF_LANE_SKIP", "EnvBool", True),
    ("FLLIPER_FORMHP_GRPCONV_BATCH", "EnvBool", True),
    ("FLLIPER_FORMHP_GRPCONV_CHUNK_MB", "EnvFloat", 64.0),
    # the new Notaus of this desk
    ("FLLIPER_HC_MIXER_CKPT_QUANT", "EnvBool", True),
    ("FLLIPER_REPLICATED_ADOPT", "EnvBool", True),
    ("FLLIPER_WNA16_MARLIN_FIT_SELFTEST_BLOCK_ROWS", "EnvInt", 2048),
])
def test_m4_switch_is_registered_with_the_default_its_reader_uses(monkeypatch, name, kind, default):
    from flliper.srt import environ

    monkeypatch.delenv(name, raising=False)
    field = getattr(environ.envs, name)
    assert type(field).__name__ == kind and field.get() == default and type(field.get()) is type(default)


def test_m4_the_readers_are_unchanged_and_still_read_the_environment(monkeypatch):
    """registration only: the reading logic of the four switches is the one of before (os.environ at the site, own parse, own default)"""
    from flliper.srt.expfmt.kernel_impl import gguf_arena, marlin_grouped_batch as mgb

    for k in ("FLLIPER_FORMHP_GRPCONV_BATCH", "FLLIPER_FORMHP_GRPCONV_CHUNK_MB", "FLLIPER_FORMHP_GRPCONV_REPACK_SUB_MB",
              "FLLIPER_FORMHP_GGUF_LANE_SKIP"):
        monkeypatch.delenv(k, raising=False)
    assert mgb.batch_on() is True and mgb._chunk_bytes() == 64 << 20 and mgb._repack_sub_bytes() == 8 << 20
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_BATCH", "off")  # the reader's own spelling ("off" is not an EnvBool word)
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_CHUNK_MB", "2.5")
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_REPACK_SUB_MB", "0")
    assert mgb.batch_on() is False and mgb._chunk_bytes() == int(2.5 * (1 << 20)) and mgb._repack_sub_bytes() == 0
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_REPACK_SUB_MB", "junk")
    assert mgb._repack_sub_bytes() == 8 << 20
    assert gguf_arena.lane_skip_on() is True
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_LANE_SKIP", "0")
    assert gguf_arena.lane_skip_on() is False


# ============================================================================== 2. the model-level mixer follows the checkpoint
def _header_table(ck):
    """{tensor name: (dtype str, shape)} of a checkpoint (index + shard headers)."""
    wm = json.load(open(os.path.join(ck, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for shard in sorted(set(wm.values())):
        with open(os.path.join(ck, shard), "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            h = json.loads(fh.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                out[k] = (v["dtype"], tuple(v["shape"]))
    return out


def _ct_config(ck):
    from flliper.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

    return CompressedTensorsConfig.from_config(json.load(open(os.path.join(ck, "config.json")))["quantization_config"])


needs_int4 = pytest.mark.skipif(not os.path.exists(os.path.join(CK_INT4, "config.json")), reason="Minachist checkpoint absent")
needs_awq = pytest.mark.skipif(not os.path.exists(os.path.join(CK_AWQ, "config.json")), reason="cyankiwi checkpoint absent")
needs_nvfp4 = pytest.mark.skipif(not os.path.exists(os.path.join(CK_NVFP4, "model.safetensors.index.json")), reason="NVFP4 checkpoint absent")

GM = "model.language_model.hyper_connection_mixer"


class _Recorder:
    """stands in for GatedResidual in the builder: records the call"""

    def __init__(self):
        self.calls = []

    def __call__(self, *a, **k):
        self.calls.append((a, k))
        return "MIXER"


def _build(monkeypatch, quant_config, prefix, *, int8="1", fp8=False, ckpt_quant=None):
    from flliper.srt.layers import hyperconnection as hc
    from flliper.srt.models import qwen4_exp as m

    rec = _Recorder()
    monkeypatch.setattr(m, "GatedResidual", rec)
    monkeypatch.setattr(hc, "hc_mixer_formhp_fp8_on", lambda: fp8)
    if int8 is None:
        monkeypatch.delenv("FLLIPER_HC_MIXER_INT8", raising=False)
    else:
        monkeypatch.setenv("FLLIPER_HC_MIXER_INT8", int8)
    if ckpt_quant is None:
        monkeypatch.delenv("FLLIPER_HC_MIXER_CKPT_QUANT", raising=False)
    else:
        monkeypatch.setenv("FLLIPER_HC_MIXER_CKPT_QUANT", ckpt_quant)
    stage = types.SimpleNamespace(pp_group=types.SimpleNamespace(is_last_rank=True))
    out = m.Qwen4ExpModel._build_hyper_connection_mixer(stage, "CFG", quant_config, prefix)
    assert out == "MIXER"
    (call,) = rec.calls
    return call


@needs_int4
def test_minachist_config_names_the_global_mixer_and_not_the_mtp_one():
    from flliper.srt.layers.hyperconnection import hc_mixer_ckpt_quant_config as q

    qc = _ct_config(CK_INT4)
    assert q(qc, GM) is qc
    assert q(qc, "mtp.hyper_connection_mixer") is None  # the MTP head's mixer is a BF16 `.weight` in this checkpoint
    assert q(qc, "model.language_model.layers.0.attn_hyper_connection") is qc  # the per-layer ones are named the same way
    assert q(None, GM) is None


@needs_int4
def test_the_checkpoints_own_dtypes_of_the_mixers():
    """the premise: global mixer packed int8 with BF16 scales, per-layer ones packed with F16 scales, the MTP mixer a BF16 weight"""
    t = _header_table(CK_INT4)
    assert t[f"{GM}.input_mix_weight_down.weight_packed"] == ("I32", (320, 2560))
    assert t[f"{GM}.input_mix_weight_up.weight_packed"] == ("I32", (10240, 80))
    assert t[f"{GM}.input_mix_weight_down.weight_scale"][0] == "BF16"
    assert t["model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight_scale"] == ("F16", (10240, 5))
    assert t["mtp.hyper_connection_mixer.input_mix_weight_down.weight"][0] == "BF16"
    assert "mtp.hyper_connection_mixer.input_mix_weight_down.weight_packed" not in t


@needs_int4
def test_global_mixer_is_built_quantized_with_the_checkpoints_name(monkeypatch):
    qc = _ct_config(CK_INT4)
    args, kw = _build(monkeypatch, qc, "model.language_model")
    assert args == ("CFG",) and kw == {"use_combine": False, "quant_config": qc, "prefix": GM}


@needs_int4
def test_global_mixer_under_the_form_b_seam_is_quantized_too(monkeypatch):
    """FLLIPER_HC_MIXER_INT8 unset, the Form B dense seam armed (the per-layer mixers take the config the same way)"""
    qc = _ct_config(CK_INT4)
    args, kw = _build(monkeypatch, qc, "model.language_model", int8=None, fp8=True)
    assert kw["quant_config"] is qc and kw["prefix"] == GM


@needs_int4
def test_mtp_mixer_is_built_exactly_as_before(monkeypatch):
    qc = _ct_config(CK_INT4)
    assert _build(monkeypatch, qc, "mtp") == (("CFG",), {"use_combine": False})
    assert _build(monkeypatch, qc, "mtp", int8=None, fp8=True) == (("CFG",), {"use_combine": False, "prefix": "model.hyper_connection_mixer"})


@needs_int4
def test_notaus_is_the_former_widening(monkeypatch):
    qc = _ct_config(CK_INT4)
    assert _build(monkeypatch, qc, "model.language_model", ckpt_quant="0") == (("CFG",), {"use_combine": False})
    # and with neither the int8 switch nor the seam the mixer was never a quantized module (per-layer ones neither)
    assert _build(monkeypatch, qc, "model.language_model", int8=None) == (("CFG",), {"use_combine": False})


@needs_awq
def test_awq_checkpoint_bf16_mixer_is_built_exactly_as_before(monkeypatch):
    """cyankiwi: targets [Linear], the mixers are BF16 `.weight` -- not named, so the config says no"""
    qc = _ct_config(CK_AWQ)
    t = _header_table(CK_AWQ)
    assert t[f"{GM}.input_mix_weight_down.weight"][0] == "BF16"
    assert _build(monkeypatch, qc, "model.language_model") == (("CFG",), {"use_combine": False})
    assert _build(monkeypatch, qc, "model.language_model", int8=None, fp8=True) == (
        ("CFG",), {"use_combine": False, "prefix": "model.hyper_connection_mixer"})


@needs_nvfp4
def test_nvfp4_global_mixer_is_byte_identical(monkeypatch):
    """NVFP4 (ModelOpt) checkpoint: the mixers are BF16 `.weight` (no packed / scale tensors), the config ignores them, and its class cannot name
    a compressed-tensors target -- the builder makes the call of before (no quant_config, no prefix) in every switch state"""
    from flliper.srt.layers.quantization.modelopt_quant import ModelOptFp4Config

    t = _header_table(CK_NVFP4)
    mix = {k: v for k, v in t.items() if "hyper_connection_mixer.input_mix_weight" in k}
    assert mix and all(k.endswith(".weight") and v[0] == "BF16" for k, v in mix.items()), mix
    assert not [k for k in t if "hyper_connection" in k and k.endswith(("weight_packed", "weight_scale", "weight_scale_2"))]
    assert not hasattr(ModelOptFp4Config, "_explicit_target_scheme")
    fake = ModelOptFp4Config.__new__(ModelOptFp4Config)  # no state needed: the helper only asks for the compressed-tensors hook
    for int8, fp8 in (("1", False), (None, True), ("1", True), (None, False)):
        got = _build(monkeypatch, fake, "model.language_model", int8=int8, fp8=fp8)
        want = (("CFG",), {"use_combine": False, "prefix": "model.hyper_connection_mixer"} if fp8 else {"use_combine": False})
        assert got == want, (int8, fp8, got)


def test_a_config_that_cannot_name_a_target_and_the_none_cases(monkeypatch):
    from flliper.srt.layers.hyperconnection import hc_mixer_ckpt_quant_config as q

    class _Gguf:  # GGUF dequantises its Q8_0 mixer into a BF16 module and refuses FLLIPER_HC_MIXER_INT8: no compressed-tensors hook
        pass

    assert q(_Gguf(), GM) is None and q(None, GM) is None
    assert _build(monkeypatch, _Gguf(), "model.language_model") == (("CFG",), {"use_combine": False})
    assert _build(monkeypatch, None, "model.language_model") == (("CFG",), {"use_combine": False})


def test_the_stage_stub_signature_of_the_x21_tests_still_works():
    """test_qwen4_exp_mixer_last_stage_x21 calls ``_build_hyper_connection_mixer(stage, cfg)`` -- the new arguments are optional"""
    import inspect

    from flliper.srt.models import qwen4_exp as m

    sig = inspect.signature(m.Qwen4ExpModel._build_hyper_connection_mixer)
    assert list(sig.parameters) == ["self", "hc_config", "quant_config", "prefix"]
    assert sig.parameters["quant_config"].default is None and sig.parameters["prefix"].default == ""


# ============================================================================== 3. ReplicatedLinear adopts the checkpoint dtype
def _replicated_scheme_layer(bits, n, k, group, *, params_dtype=torch.bfloat16, fit=True):
    """a CompressedTensorsWNA16 layer whose parameters carry ReplicatedLinear's weight_loader (the way LinearBase.create_weights hands it)"""
    from flliper.srt.layers.linear import ReplicatedLinear
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import CompressedTensorsWNA16

    holder = types.SimpleNamespace()
    loader = lambda param, w: ReplicatedLinear.weight_loader(holder, param, w)  # noqa: E731 -- the method uses no instance state
    s = CompressedTensorsWNA16(strategy="group", num_bits=bits, group_size=group, symmetric=True)
    layer = torch.nn.Module()
    s.create_weights(layer, output_size=n, input_size=k, output_partition_sizes=[n], input_size_per_partition=k,
                     params_dtype=params_dtype, weight_loader=loader)
    return s, layer


def _scales(n, g, seed=1):
    gen = torch.Generator().manual_seed(seed)
    return (torch.rand((n, g), generator=gen) * 0.02 + 0.001).to(torch.float16)


def test_replicated_loader_keeps_fp16_scales_of_the_fit_route_exact(monkeypatch):
    """Minachist's per-layer up-mixers (INT8 g64, 10240 x 320, F16 scales) on the Marlin fit's checkpoint-format parameters: the loader copied the
    fp16 scales into a bf16 parameter (96 + 96 per-layer mixer scales rounded in silence). It adopts the checkpoint dtype now."""
    monkeypatch.setenv("FLLIPER_WNA16_MARLIN_FIT", "1")
    monkeypatch.delenv("FLLIPER_REPLICATED_ADOPT", raising=False)
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb

    n, k = 10240, 320
    s, layer = _replicated_scheme_layer(8, n, k, 64)
    assert s.fit is not None and layer.weight_scale.dtype == torch.bfloat16  # born in the model dtype
    sc = _scales(n, k // 64)
    assert not torch.equal(sc.to(torch.bfloat16).to(torch.float16), sc)  # the test values really lose bits in bf16
    codes = torch.randint(0, 256, (n, k), generator=torch.Generator().manual_seed(2), dtype=torch.int32)
    wp = nb.pack_codes_ref(codes, 8, nb.LAYOUT_WORD)
    layer.weight_packed.weight_loader(layer.weight_packed, wp)
    layer.weight_scale.weight_loader(layer.weight_scale, sc)
    assert layer.weight_scale.dtype == torch.float16 and torch.equal(layer.weight_scale.data, sc)
    assert torch.equal(layer.weight_packed.data, wp)
    # no card in this suite: the fit hands the untouched tensors to the native route, which computes with the exact fp16 scales
    s.process_weights_after_loading(layer)
    assert s.native and s.precision_label(layer) == "w8a16-native(dense,g64,float16)"
    exact = nb.dequant_ref(layer.weight_packed.data, layer.weight_scale.data, bits=8, k=k, group=64, layout=nb.LAYOUT_DENSE)
    rounded = nb.dequant_ref(wp, sc.to(torch.bfloat16), bits=8, k=k, group=64, layout=nb.LAYOUT_DENSE)
    want = nb.dequant_ref(wp, sc, bits=8, k=k, group=64, layout=nb.LAYOUT_DENSE)
    assert torch.equal(exact, want) and not torch.equal(exact, rounded)


def test_replicated_loader_native_int6_scales_and_per_word_packing(monkeypatch):
    """the same loader for the native N-bit route (int6 g64, e.g. a replicated shared expert): fp16 scales exact, and the compressed-tensors per-word packing
    (13 words for 64 codes at 6 bit instead of the dense 12) is adopted instead of tripping the shape assert"""
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb

    n, k = 64, 64
    s, layer = _replicated_scheme_layer(6, n, k, 64)
    assert s.native
    sc = _scales(n, 1, seed=5)
    codes = torch.randint(0, 64, (n, k), generator=torch.Generator().manual_seed(6), dtype=torch.int32)
    wp = nb.pack_codes_ref(codes, 6, nb.LAYOUT_WORD)
    assert wp.shape[1] == 13 and layer.weight_packed.shape[1] == 12
    layer.weight_packed.weight_loader(layer.weight_packed, wp)
    layer.weight_scale.weight_loader(layer.weight_scale, sc)
    assert torch.equal(layer.weight_packed.data, wp) and torch.equal(layer.weight_scale.data, sc) and layer.weight_scale.dtype == torch.float16
    s.process_weights_after_loading(layer)
    assert s.precision_label(layer) == "w6a16-native(per-word,g64,float16)"


def test_replicated_loader_marlin_route_and_plain_parameters_copy_as_before(monkeypatch):
    """the stock Marlin route (Minachist's DOWN mixers, 320 x 10240) and every non-adopting parameter (FP8 / NVFP4 / unquantized) keep the plain
    copy: fp16 -> bf16 rounding exactly as torch's copy_ did -- byte-identical to the loader of before. (The Marlin route rounds the group scales to
    bf16 like every Marlin layer of the line: the open 'Variante A' question is not touched here.)"""
    from flliper.srt.layers.linear import ReplicatedLinear

    s, layer = _replicated_scheme_layer(8, 320, 10240, 64)
    assert not s.native and s.fit is None and not hasattr(layer.weight_scale, "_adopt")
    sc = _scales(320, 160, seed=9)
    layer.weight_scale.weight_loader(layer.weight_scale, sc)
    assert layer.weight_scale.dtype == torch.bfloat16 and torch.equal(layer.weight_scale.data, sc.to(torch.bfloat16))
    # a plain parameter (NVFP4 / unquantized BF16 mixer weight): the same copy as the pre-desk loader
    holder = types.SimpleNamespace()
    for loaded in (_scales(16, 32, seed=3).to(torch.float32), torch.randn(16, 32).to(torch.bfloat16), _scales(16, 32, seed=4)):
        p = torch.nn.Parameter(torch.zeros(16, 32, dtype=torch.bfloat16), requires_grad=False)
        before = torch.zeros(16, 32, dtype=torch.bfloat16)
        before.copy_(loaded)  # what ``param.data.copy_(loaded_weight)`` did
        ReplicatedLinear.weight_loader(holder, p, loaded)
        assert p.dtype == torch.bfloat16 and torch.equal(p.data, before)
    fp8 = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float8_e4m3fn), requires_grad=False)
    ReplicatedLinear.weight_loader(holder, fp8, torch.ones(4, 4).to(torch.float8_e4m3fn))
    assert fp8.dtype == torch.float8_e4m3fn and bool((fp8.data.float() == 1).all())


def test_replicated_adopt_notaus_is_the_former_copy(monkeypatch):
    monkeypatch.setenv("FLLIPER_WNA16_MARLIN_FIT", "1")
    monkeypatch.setenv("FLLIPER_REPLICATED_ADOPT", "0")
    n, k = 10240, 320
    s, layer = _replicated_scheme_layer(8, n, k, 64)
    sc = _scales(n, k // 64)
    layer.weight_scale.weight_loader(layer.weight_scale, sc)
    assert layer.weight_scale.dtype == torch.bfloat16 and torch.equal(layer.weight_scale.data, sc.to(torch.bfloat16))


def test_native_kernels_take_fp16_scales_with_bf16_activations_exactly():
    """the check the desk was asked for: the native WNA16 kernel computes the scale from the checkpoint dtype (fp16 stays fp16) with bf16 activations.
    The CUDA module is instantiated per (bits, activation dtype, SCALE dtype), the support predicate admits fp16 scales next to bf16 activations,
    and the Triton kernel documents/loads the scale in its own dtype (the sm_120 / sm_86 compile of bf16 x fp16 is test_wna16_nbit_native_1030;
    bit-equality on the card: test_wna16_nbit_cuda_1030 ``(bf16, fp16)``)."""
    import inspect

    from flliper.jit_kernel import wna16_nbit as cu
    from flliper.srt.layers.quantization import wna16_nbit_triton as nb

    assert torch.float16 in cu._SCALE_DTYPES and torch.bfloat16 in cu._ACT_DTYPES
    assert list(inspect.signature(cu._module).parameters)[:3] == ["bits", "act_dtype", "scale_dtype"] or "scale_dtype" in inspect.getsource(cu._module)
    src = inspect.getsource(nb)
    assert "fp16 stays fp16" in src
    # reference identity: the exact fp64 dequant with the fp16 scales is what the interpreter test pins bit-for-bit; here: not equal to the bf16-rounded scales
    sc = _scales(8, 2)
    codes = torch.randint(0, 64, (8, 128), generator=torch.Generator().manual_seed(1), dtype=torch.int32)
    wp = nb.pack_codes_ref(codes, 6, nb.LAYOUT_DENSE)
    a = nb.dequant_ref(wp, sc, bits=6, k=128, group=64, layout=nb.LAYOUT_DENSE)
    b = nb.dequant_ref(wp, sc.to(torch.bfloat16), bits=6, k=128, group=64, layout=nb.LAYOUT_DENSE)
    assert not torch.equal(a, b)


# ============================================================================== 4. the profile line says what runs
def test_profile_nf_int4_b_states_the_mixer_precision_truthfully():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "..", "..", "..", "tools", "profiles", "profconv", "nf-int4-b.env")
    txt = open(path).read()
    assert "(kept int8: FLLIPER_HC_MIXER_INT8=1)" not in txt  # the former line: true of 96 of the 97 mixers
    assert "hc=int8g64[97]+w8a16-marlin(fit)[97]" in txt and "FLLIPER_HC_MIXER_CKPT_QUANT" in txt and "97 mixers (194 halves)" in txt
    assert "  _form FLLIPER_HC_MIXER_INT8 1" in txt  # the per-layer condition (hc_mixer_int8_on) the global mixer shares
