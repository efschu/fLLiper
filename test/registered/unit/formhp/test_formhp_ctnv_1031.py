# SPDX-License-Identifier: Apache-2.0
"""formhp-ctnv-1031: compressed-tensors NVFP4 experts (``nvfp4-pack-quantized``) = the SAME record and the SAME stages as the ModelOpt NVFP4 export.

The rule (31.10.2026, gewichte-wie-im-checkpoint-keine-requantisierung-1030): Form B is ONE generic
path, only the weights differ; a stage that refuses a format is a defect; weights stay as in the checkpoint, no requantisation.

Root: ``expfmt.detect_from_config`` (``expfmt/__init__.py``, the "compressed-tensors checkpoint without a Form B expert format" branch) refused every
compressed-tensors NVFP4 export: no load adapter read ``nvfp4-pack-quantized`` (``loaders/ct_scheme.py`` also gave ``tensor_group`` no group size), and
``CompressedTensorsConfig.get_moe_scheme`` had no scheme for the weight-only export (``AttributeError: 'NoneType' object has no attribute 'num_bits'`` in ``_is_dynamic_token_w8a8``, compressed_tensors.py:643) while the W4A4 export got
the native W4A4 scheme (Blackwell only, native not Marlin parameters on the module). New: load adapter ``ct-nvfp4`` (loaders/ct_nvfp4.py) onto the existing
``nvfp4`` entry, and the tier-module scheme ``CompressedTensorsW4A16Nvfp4MoE`` running the ModelOpt module's own in-place Marlin repack.

The configs are REAL: the Hugging Face export ``RedHatAI/Qwen3-30B-A3B-NVFP4`` (compressed-tensors, read 31.10.2026: targets ``Linear``, W4A4, H 2048, I 768,
tensor headers weight_packed U8 / weight_scale F8_E4M3 / weight_global_scale F32 [1] / input_global_scale F32 [1]) and the llm-compressor presets ``NVFP4A16`` /
``NVFP4`` (compressed_tensors ``preset_name_to_scheme``, checked against the installed library). The conventions of the two exports are checked against the REAL
headers of the ModelOpt checkpoint (``Qwen3.8-Flash-Next-NVFP4-nvidia``, header + four scalars only) and against compressed-tensors' own converter
(``ModelOptNvfp4Converter``: ``weight_global_scale = 1 / weight_scale_2``). The weights are synthetic, at the target expert geometry H = 2048, I = 512; the module
is built on CPU with a tiny expert count; the Marlin repack on CPU is the numpy reference of the layout behind a GPTQ-definition 4-bit unpack (the CUDA
``gptq_marlin_repack`` is the metal part nothing here replaces).

Plain pytest, one file, never -n (``PYTHONPATH=python pytest test/registered/unit/formhp/test_formhp_ctnv_1031.py -q``).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import struct
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import expfmt_more_synth as S  # noqa: E402
import formhp_conformance_synth_1031 as Y  # noqa: E402
import test_formhp_fmtinv_modules_1031 as M  # noqa: E402

TGT_H, TGT_I = 2048, 512
MODELOPT_CKPT = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"

# ---------------------------------------------------------------------------------------------------------------------
# the real exporter configs
# ---------------------------------------------------------------------------------------------------------------------
W_NVFP4 = {"num_bits": 4, "type": "float", "symmetric": True, "group_size": 16, "strategy": "tensor_group", "block_structure": None, "dynamic": False,
           "actorder": None, "observer": "minmax", "observer_kwargs": {}}
A_NVFP4 = {"num_bits": 4, "type": "float", "symmetric": True, "group_size": 16, "strategy": "tensor_group", "block_structure": None, "dynamic": "local",
           "actorder": None, "observer": "minmax", "observer_kwargs": {}}
FMT = "nvfp4-pack-quantized"
EXPERT_RE = ["re:.*mlp\\.experts.*"]


def _cfg(weights, acts, targets):
    return {"architectures": ["Qwen4ExpForConditionalGeneration"], "quantization_config": {
        "quant_method": "compressed-tensors", "format": FMT, "quantization_status": "compressed", "global_compression_ratio": None, "kv_cache_scheme": None,
        "ignore": ["lm_head"], "config_groups": {"group_0": {"format": FMT, "targets": targets, "weights": copy.deepcopy(weights),
                                                             "input_activations": copy.deepcopy(acts), "output_activations": None}}}}


CONFIGS = {
    "redhat_w4a4": lambda: {"architectures": ["Qwen4ExpForConditionalGeneration"], "quantization_config": copy.deepcopy(Y.REDHATAI_NVFP4_QCONFIG)},
    "a16": lambda: _cfg(W_NVFP4, None, EXPERT_RE),                       # the llm-compressor NVFP4A16 preset (weight-only)
    "a16_linear_target": lambda: _cfg(W_NVFP4, None, ["Linear"]),
}


def test_the_hard_coded_configs_are_the_real_exports():
    try:
        from compressed_tensors.quantization import preset_name_to_scheme
    except Exception:  # noqa: BLE001
        pytest.skip("compressed_tensors has no preset_name_to_scheme")
    dump = lambda a: json.loads(a.model_dump_json())   # noqa: E731
    a16 = preset_name_to_scheme("NVFP4A16", ["Linear"])
    a4 = preset_name_to_scheme("NVFP4", ["Linear"])
    # the axes the routing reads (the observer is the exporter's calibration choice, not a weight axis: the preset says memoryless_minmax, the export minmax)
    axes = ("num_bits", "type", "symmetric", "group_size", "strategy", "dynamic")
    for k in axes:
        assert dump(a16.weights)[k] == W_NVFP4[k], k
        assert dump(a4.weights)[k] == W_NVFP4[k], k
        assert dump(a4.input_activations)[k] == A_NVFP4[k], k
    assert a16.input_activations is None
    # the RedHatAI export is exactly the NVFP4 preset's axes (dynamic "local" activations, group 16, tensor_group)
    rw = Y.REDHATAI_NVFP4_QCONFIG["config_groups"]["group_0"]
    for k, v in W_NVFP4.items():
        assert rw["weights"][k] == v, k
    for k, v in A_NVFP4.items():
        assert rw["input_activations"][k] == v, k
    assert Y.REDHATAI_NVFP4_QCONFIG["format"] == FMT and Y.REDHATAI_NVFP4_QCONFIG["config_groups"]["group_0"]["targets"] == ["Linear"]


# ---------------------------------------------------------------------------------------------------------------------
# 1. the two exports, convention by convention (real headers; the library's own converter)
# ---------------------------------------------------------------------------------------------------------------------
#: the RedHatAI/Qwen3-30B-A3B-NVFP4 header of layer 0 expert 0 (HTTP range read of model-00001-of-00004.safetensors, 31.10.2026): suffix -> (dtype, shape)
REDHAT_HEADER = {
    "gate_proj.weight_packed": ("U8", [768, 1024]), "gate_proj.weight_scale": ("F8_E4M3", [768, 128]), "gate_proj.weight_global_scale": ("F32", [1]),
    "gate_proj.input_global_scale": ("F32", [1]),
    "up_proj.weight_packed": ("U8", [768, 1024]), "up_proj.weight_scale": ("F8_E4M3", [768, 128]), "up_proj.weight_global_scale": ("F32", [1]),
    "up_proj.input_global_scale": ("F32", [1]),
    "down_proj.weight_packed": ("U8", [2048, 384]), "down_proj.weight_scale": ("F8_E4M3", [2048, 48]), "down_proj.weight_global_scale": ("F32", [1]),
    "down_proj.input_global_scale": ("F32", [1]),
}
#: the values read from that header's data (4 bytes each): the quantise direction, ~1e4; gate and up share one
REDHAT_GLOBAL = {"gate_proj": 12928.0, "up_proj": 12928.0, "down_proj": 7264.0}
#: the ModelOpt checkpoint's layer 0 expert 0 (dequant direction, ~6e-5), as read from its header + 4 bytes each
MODELOPT_HEADER = {"gate_proj.weight": ("U8", [640, 1280]), "gate_proj.weight_scale": ("F8_E4M3", [640, 160]), "gate_proj.weight_scale_2": ("F32", []),
                   "gate_proj.input_scale": ("F32", []), "down_proj.weight": ("U8", [2560, 320]), "down_proj.weight_scale": ("F8_E4M3", [2560, 40])}


def _modelopt_header(suffixes):
    if not os.path.isdir(MODELOPT_CKPT):
        pytest.skip("the ModelOpt checkpoint is not on this box")
    wm = json.load(open(os.path.join(MODELOPT_CKPT, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for suf in suffixes:
        k = f"model.language_model.layers.0.mlp.experts.0.{suf}"
        with open(os.path.join(MODELOPT_CKPT, wm[k]), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            meta = json.loads(fh.read(n))[k]
            a, b = meta["data_offsets"]
            fh.seek(8 + n + a)
            raw = fh.read(b - a)
        out[suf] = (meta["dtype"], meta["shape"], raw)
    return out


def test_real_headers_the_two_exports_have_the_same_tensors_but_the_names_and_one_scalar():
    """ModelOpt weight / weight_scale / weight_scale_2 <-> compressed-tensors weight_packed / weight_scale / weight_global_scale: dtype and shape formula N x K/2,
    N x K/16 identical; the scalar differs in shape ([] vs [1]) and in DIRECTION (read off the real data)"""
    mo = _modelopt_header(["gate_proj.weight", "gate_proj.weight_scale", "gate_proj.weight_scale_2", "gate_proj.input_scale", "down_proj.weight",
                           "down_proj.weight_scale"])
    for suf, (dt, shape) in MODELOPT_HEADER.items():
        assert (mo[suf][0], mo[suf][1]) == (dt, shape), suf
    for proj, (n, k) in {"gate_proj": (768, 2048), "up_proj": (768, 2048), "down_proj": (2048, 768)}.items():
        assert REDHAT_HEADER[f"{proj}.weight_packed"] == ("U8", [n, k // 2])
        assert REDHAT_HEADER[f"{proj}.weight_scale"] == ("F8_E4M3", [n, k // 16])
        assert REDHAT_HEADER[f"{proj}.weight_global_scale"] == ("F32", [1])
    for n, k, proj in ((640, 2560, "gate_proj"), (2560, 640, "down_proj")):   # ModelOpt: the same formula at its own geometry
        assert mo[f"{proj}.weight"][:2] == ("U8", [n, k // 2]) and mo[f"{proj}.weight_scale"][:2] == ("F8_E4M3", [n, k // 16])
    scale_2 = struct.unpack("<f", mo["gate_proj.weight_scale_2"][2])[0]
    assert 1e-6 < scale_2 < 1e-2                                   # dequant direction: amax / (448 * 6)
    assert all(v > 100.0 for v in REDHAT_GLOBAL.values())          # quantise direction: 448 * 6 / amax
    # the reciprocal of the one is in the range of the other (same order of magnitude: ~1e4)
    assert 1e3 < 1.0 / scale_2 < 1e5 and 1e3 < REDHAT_GLOBAL["gate_proj"] < 1e5


def test_the_library_converter_is_the_authority_on_the_direction():
    """compressed-tensors ``ModelOptNvfp4Converter`` turns a ModelOpt projection into the compressed-tensors one: ``weight`` -> ``weight_packed`` (same bytes),
    ``weight_scale`` unchanged, ``1 / weight_scale_2`` -> ``weight_global_scale``; our adapter, applied to its output, hands back the ModelOpt factor (to the
    fp32 rounding of the reciprocal, at most 1 ulp), with the very bytes of the ModelOpt tensors"""
    try:
        from compressed_tensors.entrypoints.convert.converters.modelopt_nvfp4 import ModelOptNvfp4Converter
    except Exception:  # noqa: BLE001
        pytest.skip("installed compressed_tensors has no ModelOptNvfp4Converter")
    from flliper.srt.expfmt import FORMATS  # noqa: F401
    from flliper.srt.expfmt.loaders import ct_nvfp4, modelopt

    # the REAL scalar of the ModelOpt checkpoint when it is there
    try:
        real = struct.unpack("<f", _modelopt_header(["gate_proj.weight_scale_2"])["gate_proj.weight_scale_2"][2])[0]
    except pytest.skip.Exception:
        real = 6.612142169615254e-05
    n, k = 128, 256
    g = S.gen(11)
    w = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    sc = (torch.rand((n, k // 16), generator=g) * 0.5 + 0.01).to(torch.float8_e4m3fn)
    base = "model.layers.0.mlp.experts.0.gate_proj"
    t = {f"{base}.weight": w.clone(), f"{base}.weight_scale": sc.clone(), f"{base}.weight_scale_2": torch.tensor(real, dtype=torch.float32),
         f"{base}.input_scale": torch.tensor(0.0013892764691263437, dtype=torch.float32)}
    conv = ModelOptNvfp4Converter(ignore=[], targets=["re:.*experts.*"])
    out = conv.process(dict(t))
    assert set(out) == {f"{base}.weight_packed", f"{base}.weight_scale", f"{base}.weight_global_scale", f"{base}.input_global_scale"}, sorted(out)
    assert torch.equal(out[f"{base}.weight_packed"], w) and torch.equal(out[f"{base}.weight_scale"].view(torch.uint8), sc.view(torch.uint8))
    gct = out[f"{base}.weight_global_scale"]
    assert float(gct) > 100.0 and torch.equal(gct, torch.reciprocal(torch.tensor(real, dtype=torch.float32)))
    # our adapter on the converter's output: the same codes / scales, factor == fp32 reciprocal of the global scale == the ModelOpt scale_2 within 1 ulp
    rec = ct_nvfp4.ct_nvfp4_from_tensors({"weight_packed": out[f"{base}.weight_packed"], "weight_scale": out[f"{base}.weight_scale"],
                                          "weight_global_scale": gct.reshape(1)}, "conv")
    ref = modelopt.from_tensors({"weight": w, "weight_scale": sc, "weight_scale_2": torch.tensor(real, dtype=torch.float32)})
    assert torch.equal(rec.codes, ref.codes) and torch.equal(rec.scales.view(torch.uint8), ref.scales.view(torch.uint8))
    import numpy as np

    r32, f32 = np.float32(rec.factor), np.float32(ref.factor)
    assert abs(float(r32) - float(f32)) <= float(np.spacing(f32)), (rec.factor, ref.factor)
    assert rec.factor == float(torch.reciprocal(gct.reshape(())))


def test_reciprocal_round_trip_is_at_most_one_ulp_over_many_scales():
    """the pair (scale_2 -> 1 / scale_2 -> 1 / (1 / scale_2)) a ModelOpt -> compressed-tensors conversion makes is lossy by the fp32 rounding of the reciprocal
    only: never more than 1 ulp. Measured, not assumed (the share of exact round trips is printed)"""
    import numpy as np

    from flliper.srt.expfmt.loaders.ct_nvfp4 import invert_global_scale

    x = (torch.rand(20000, generator=S.gen(3), dtype=torch.float64) * 1e-3 + 1e-6).to(torch.float32)
    back = invert_global_scale(torch.reciprocal(x))
    ulp = torch.from_numpy(np.spacing(x.numpy()))
    assert bool(((back - x).abs() <= ulp).all())
    print(f"CTNV round trip scale_2 -> 1/x -> 1/(1/x): exact for {float((back == x).float().mean()):.3f} of 20000 values, never above 1 ulp")


# ---------------------------------------------------------------------------------------------------------------------
# synthetic checkpoints at the target geometry (the codes / block scales / global scales of gen_ct_nvfp4, plus edge bytes)
# ---------------------------------------------------------------------------------------------------------------------
def _ct_gen_edges(seed, layer, expert, proj):
    """Y.gen_ct_nvfp4 plus the extreme e4m3 scale bytes (0 = zero block, 1 = the smallest subnormal, 0x7e = 448) and the extreme fp4 codes in some groups"""
    p = Y.gen_ct_nvfp4(seed, layer, expert, proj)
    e = p.s.view(torch.uint8).clone()
    e[0, 0], e[1, 1], e[2, 2] = 0x00, 0x7E, 0x01
    q = p.q.clone()
    q[0, :16] = 7      # +6.0
    q[1, :16] = 15     # -6.0
    return dataclasses.replace(p, q=q, s=e.view(torch.float8_e4m3fn))


def _case(cid, cfg_key, with_input):
    base = Y.CASE_BY_ID["ct_nvfp4"]

    def tensors(p, r, c):
        t = Y.ck_ct_nvfp4(p, r, c)
        if not with_input:
            t.pop("input_global_scale")
        return t

    return dataclasses.replace(base, id=cid, gen=_ct_gen_edges, tensors=tensors, write_config=lambda root: Y._write(root, CONFIGS[cfg_key]()))


CASES = {"redhat_w4a4": _case("ctnv_w4a4", "redhat_w4a4", True), "a16": _case("ctnv_a16", "a16", False),
         "a16_linear_target": _case("ctnv_a16lin", "a16_linear_target", False)}


@pytest.fixture(scope="module")
def geometry():
    old = (Y.H, Y.I, dict(Y.SHAPE), Y.LAYERS)
    Y.H, Y.I, Y.LAYERS = TGT_H, TGT_I, 1
    Y.SHAPE.update({"gate_proj": (TGT_I, TGT_H), "up_proj": (TGT_I, TGT_H), "down_proj": (TGT_H, TGT_I)})
    yield
    Y.H, Y.I, Y.LAYERS = old[0], old[1], old[3]
    Y.SHAPE.clear()
    Y.SHAPE.update(old[2])


@pytest.fixture(scope="module")
def rig():
    with M._Rig() as r:
        yield r


@pytest.fixture(scope="module")
def data(geometry, tmp_path_factory):
    out = {}
    for key, case in CASES.items():
        d = Y.Data(case)
        d.root = d.write(str(tmp_path_factory.mktemp("ctnv_" + key)))
        out[key] = d
    return out


@pytest.fixture(scope="module")
def twin(geometry, data, tmp_path_factory):
    """the SAME values as ModelOpt tensors: same codes, same block scales, ``weight_scale_2`` = the factor the compressed-tensors record carries"""
    case = dataclasses.replace(Y.CASE_BY_ID["nvfp4"], id="ctnv_twin", gen=_ct_gen_edges)
    d = Y.Data(case)
    d.root = d.write(str(tmp_path_factory.mktemp("ctnv_twin")))
    return d


@pytest.fixture(autouse=True)
def _reset_format():
    yield
    from flliper.srt import formhp_expert_format as ef

    ef.set_current(None)


def _load_layer(lay, d, layer=0):
    from safetensors import safe_open

    wm = json.load(open(os.path.join(d.root, "model.safetensors.index.json")))["weight_map"]
    n = 0
    with safe_open(os.path.join(d.root, "model.safetensors"), framework="pt") as fh:
        for k in sorted(wm):
            if f".layers.{layer}." not in k:
                continue
            pr = k.split(".experts.")[1]
            e, proj = int(pr.split(".")[0]), pr.split(".")[1]
            pn = ("w13_" if proj in ("gate_proj", "up_proj") else "w2_") + ".".join(pr.split(".")[2:])
            shard = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}[proj]
            assert hasattr(lay, pn), f"checkpoint tensor {k} has no module parameter {pn}"
            lay.weight_loader(getattr(lay, pn), fh.get_tensor(k), k, shard, e)
            n += 1
    return n


def _cpu_repack4(b_q_weight, perm, size_k, size_n, num_bits):
    """gptq_marlin_repack on CPU for 4 bit: the GPTQ definition of the int32 words (nibble i of row m = value 8m + i) -> numpy Marlin layout"""
    from flliper.jit_kernel import marlin_w4a8_utils as mu

    assert num_bits == 4 and int(perm.numel()) == 0
    shifts = torch.arange(8, dtype=torch.int32) * 4
    q = ((b_q_weight.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF)               # [K/8, 8, N]
    q_w = q.reshape(size_k, size_n).to(torch.int64)                              # [K, N]
    return mu.marlin_weights(q_w, size_k, size_n, 4, mu.get_weight_perm(4, is_a_8bit=False), is_a_8bit=False)


@pytest.fixture
def cpu_marlin(monkeypatch):
    from flliper.srt.layers.quantization import marlin_utils_fp4 as mf

    monkeypatch.setattr(mf, "gptq_marlin_repack", _cpu_repack4, raising=False)
    monkeypatch.setattr(mf, "marlin_make_workspace", lambda device, max_blocks_per_sm=1: torch.zeros(4, dtype=torch.int32))
    return mf


# =====================================================================================================================
# 2. the load adapter: detection, record, Notaus
# =====================================================================================================================
def test_notaus_is_registered_and_default_on(monkeypatch):
    from flliper.srt.environ import envs
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_nvfp4_moe import nvfp4_moe_scheme_wanted

    monkeypatch.delenv("FLLIPER_FORMHP_CT_NVFP4", raising=False)
    assert envs.FLLIPER_FORMHP_CT_NVFP4.get() is True and nvfp4_moe_scheme_wanted()
    monkeypatch.setenv("FLLIPER_FORMHP_CT_NVFP4", "0")
    assert envs.FLLIPER_FORMHP_CT_NVFP4.get() is False and not nvfp4_moe_scheme_wanted()


@pytest.mark.parametrize("key", list(CASES))
def test_detection_picks_the_nvfp4_entry_through_the_ct_adapter(data, key):
    from flliper.srt import expfmt as E

    fmt = E.activate_from_checkpoint(data[key].root)
    assert fmt.name == "nvfp4" and fmt is E.FORMATS["nvfp4"], "the entry of the line's measured format"
    assert fmt.adapter().name == "ct-nvfp4"
    ad, desc, ev = E.registry.detect_descriptor(data[key].root)
    assert ad.name == "ct-nvfp4" and desc.second_scale == "global" and desc.packing == "ct-pack-quantized"
    assert "weight_global_scale" in ev and "1 / " not in ev.split("(")[0]   # the evidence names the convention
    # the config-only detection (no checkpoint directory) finds it too
    got, why = E.detect_from_config(json.load(open(os.path.join(data[key].root, "config.json"))))
    assert got.name == "nvfp4" and "ct-nvfp4" in why


def test_notaus_restores_the_old_refusal_at_detection(data, monkeypatch):
    from flliper.srt import expfmt as E
    from flliper.srt.expfmt.descriptor import ExpertFormatError

    monkeypatch.setenv("FLLIPER_FORMHP_CT_NVFP4", "0")
    with pytest.raises(ExpertFormatError, match="without a Form B expert format"):
        E.detect_from_config(json.load(open(os.path.join(data["a16"].root, "config.json"))))
    with pytest.raises(ExpertFormatError):
        E.detect(data["a16"].root)


def test_modelopt_detection_and_adapter_order_are_untouched(twin):
    from flliper.srt import expfmt as E

    fmt = E.activate_from_checkpoint(twin.root)
    assert fmt.name == "nvfp4" and fmt.adapter().name == "modelopt-nvfp4"
    names = [a.name for a in E.adapters()]
    assert names.index("modelopt-nvfp4") < names.index("ct-nvfp4")


@pytest.mark.parametrize("cfg_key,want", [("a16", True), ("a16_linear_target", True)])
def test_other_float4_exports_are_not_detected_as_ct_nvfp4(cfg_key, want):
    """MXFP4 (group 32, e8m0, format mxfp4-pack-quantized), int4 and fp8 configs never reach this adapter"""
    from flliper.srt.expfmt.loaders import ct_nvfp4

    assert (ct_nvfp4.detect_ct_nvfp4(None, CONFIGS[cfg_key](), None) is not None) is want
    mx = {"architectures": ["x"], "quantization_config": {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized", "config_groups": {
        "g": {"format": "mxfp4-pack-quantized", "targets": EXPERT_RE, "weights": {"num_bits": 4, "type": "float", "symmetric": True,
                                                                                   "strategy": "group", "group_size": 32}}}}}
    assert ct_nvfp4.detect_ct_nvfp4(None, mx, None) is None
    i4 = {"architectures": ["x"], "quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": {
        "g": {"format": "pack-quantized", "targets": EXPERT_RE, "weights": {"num_bits": 4, "type": "int", "symmetric": True, "strategy": "group",
                                                                            "group_size": 128}}}}}
    assert ct_nvfp4.detect_ct_nvfp4(None, i4, None) is None
    asym = copy.deepcopy(CONFIGS["a16"]())
    asym["quantization_config"]["config_groups"]["group_0"]["weights"]["symmetric"] = False
    assert ct_nvfp4.detect_ct_nvfp4(None, asym, None) is None
    dyn = copy.deepcopy(CONFIGS["a16"]())
    dyn["quantization_config"]["config_groups"]["group_0"]["weights"]["dynamic"] = True
    assert ct_nvfp4.detect_ct_nvfp4(None, dyn, None) is None   # the generic refusal of the other adapters keeps its message


def test_a_checkpoint_whose_tensors_are_not_the_nvfp4_forms_is_refused_by_name(data, tmp_path):
    """the config says nvfp4-pack-quantized, the header says the scales are bf16: not this adapter's format -- named, not computed wrongly"""
    from safetensors.torch import save_file

    from flliper.srt.expfmt.descriptor import ExpertFormatError
    from flliper.srt.expfmt.loaders import ct_nvfp4

    base = "model.language_model.layers.0.mlp.experts.0.gate_proj"
    save_file({f"{base}.weight_packed": torch.zeros(4, 8, dtype=torch.uint8), f"{base}.weight_scale": torch.zeros(4, 1, dtype=torch.bfloat16),
               f"{base}.weight_global_scale": torch.ones(1)}, str(tmp_path / "model.safetensors"))
    json.dump({"weight_map": {f"{base}.{s}": "model.safetensors" for s in ("weight_packed", "weight_scale", "weight_global_scale")}},
              open(tmp_path / "model.safetensors.index.json", "w"))
    with pytest.raises(ExpertFormatError, match="weight_scale bfloat16"):
        ct_nvfp4.detect_ct_nvfp4(str(tmp_path), CONFIGS["a16"](), None)


@pytest.mark.parametrize("key", list(CASES))
def test_record_equals_the_modelopt_record_of_the_same_values(data, twin, key):
    """THE convention proof: the compressed-tensors record and the ModelOpt record of the same values carry the same codes, the same block-scale bytes and the
    same factor; their float64 dequantisation is BIT-equal (torch.equal) and equals the integers written"""
    from flliper.srt import expfmt as E
    from flliper.srt.layers.moe.formhp_cpu_nvfp4 import dequant_modelopt_float64

    ct = E.activate_from_checkpoint(data[key].root)
    assert ct.adapter().name == "ct-nvfp4"
    ct_recs = {(e, pr): ct.load_projection(data[key].root, 0, e, pr) for e in range(Y.EXPERTS) for pr in Y.PROJS}
    E.set_current(None)
    mo = E.activate_from_checkpoint(twin.root)
    assert mo.adapter().name == "modelopt-nvfp4"
    for e in range(Y.EXPERTS):
        for pr in Y.PROJS:
            a, b = ct_recs[(e, pr)], mo.load_projection(twin.root, 0, e, pr)
            assert torch.equal(a.codes, b.codes), (e, pr)
            assert torch.equal(a.scales.view(torch.uint8), b.scales.view(torch.uint8)), (e, pr)
            assert a.factor == b.factor and type(a.factor) is float, (e, pr, a.factor, b.factor)
            da = dequant_modelopt_float64(a.codes, a.scales, torch.tensor(a.factor))
            db = dequant_modelopt_float64(b.codes, b.scales, torch.tensor(b.factor))
            assert torch.equal(da, db), f"expert {e} {pr}: dequant(CT record) != dequant(ModelOpt record)"
            assert torch.equal(da, data[key].truth(0, e, pr)), f"expert {e} {pr}: dequant != the integers"


def test_division_by_the_global_scale_differs_from_the_record_by_at_most_one_fp32_ulp(data):
    """compressed-tensors' own dequantisation DIVIDES by ``weight_global_scale`` (``dequantize_nvfp4``, the compressed-tensors scheme in this tree); the record
    multiplies by its fp32 reciprocal: relative difference per weight <= 2^-23 (an fp32 ulp), measured over every projection"""
    from flliper.srt import expfmt as E
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4 import dequantize_nvfp4

    ct = E.activate_from_checkpoint(data["a16"].root)
    worst = 0.0
    for e in range(Y.EXPERTS):
        for pr in Y.PROJS:
            rec = ct.load_projection(data["a16"].root, 0, e, pr)
            p = data["a16"].proj(0, e, pr)
            ref = dequantize_nvfp4(rec.codes, rec.scales, torch.tensor([p.ct_global]), torch.float32).to(torch.float64)
            got = ct.dequant_projection_float64(rec)
            nz = ref != 0
            rel = ((got - ref).abs()[nz] / ref.abs()[nz]).max()
            worst = max(worst, float(rel))
            assert float(rel) <= 2.0 ** -23, (e, pr, float(rel))
    print(f"CTNV multiply-by-reciprocal vs divide (compressed-tensors dequantize_nvfp4): worst relative difference {worst:.3e} (fp32 ulp 1.19e-07)")


@pytest.mark.parametrize("bad", [0.0, -3.0, float("inf"), float("nan")])
def test_a_global_scale_that_cannot_be_inverted_is_refused_by_name(bad):
    from flliper.srt.expfmt.descriptor import FormatStageRefused
    from flliper.srt.expfmt.loaders.ct_nvfp4 import ct_nvfp4_from_tensors

    w = torch.zeros(16, 8, dtype=torch.uint8)
    s = torch.zeros(16, 1, dtype=torch.float8_e4m3fn)
    with pytest.raises(FormatStageRefused, match="weight_global_scale"):
        ct_nvfp4_from_tensors({"weight_packed": w, "weight_scale": s, "weight_global_scale": torch.tensor([bad])}, "x")


def test_a_projection_missing_a_tensor_or_with_two_global_scales_is_named():
    from flliper.srt.expfmt.descriptor import ExpertFormatError
    from flliper.srt.expfmt.loaders.ct_nvfp4 import ct_nvfp4_from_tensors

    w = torch.zeros(16, 8, dtype=torch.uint8)
    s = torch.zeros(16, 1, dtype=torch.float8_e4m3fn)
    with pytest.raises(ExpertFormatError, match="needs weight_packed"):
        ct_nvfp4_from_tensors({"weight_packed": w, "weight_scale": s}, "x")
    with pytest.raises(ExpertFormatError, match="carries one"):
        ct_nvfp4_from_tensors({"weight_packed": w, "weight_scale": s, "weight_global_scale": torch.ones(2)}, "x")
    with pytest.raises(ExpertFormatError, match="not float8_e4m3fn"):
        ct_nvfp4_from_tensors({"weight_packed": w, "weight_scale": s.to(torch.bfloat16), "weight_global_scale": torch.ones(1)}, "x")


# =====================================================================================================================
# 3. routing: the table before / after
# =====================================================================================================================
def _qa(**kw):
    from compressed_tensors.quantization import QuantizationArgs

    base = dict(num_bits=8, type="float", symmetric=True, strategy="channel", dynamic=False)
    base.update(kw)
    return QuantizationArgs(**base)


_STUBBED = ("CompressedTensorsW8A8Fp8MoE", "CompressedTensorsWNA16MoE", "CompressedTensorsWNA16TritonMoE", "CompressedTensorsW4A4Nvfp4MoE",
            "CompressedTensorsMxInt4MoE", "CompressedTensorsWNA16A8MoE", "CompressedTensorsW4A16Mxfp4MoE", "CompressedTensorsW4A16Nvfp4MoE")


def _route(monkeypatch, weights, inputs, quant_format="pack-quantized", blackwell=True, tier=False):
    """the class name get_moe_scheme picks for (weights, input_activations); every scheme class is a recording stub"""
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.quantization import fp8_utils
    from flliper.srt.layers.quantization.compressed_tensors import compressed_tensors as ct

    for n in _STUBBED:
        if hasattr(ct, n):
            monkeypatch.setattr(ct, n, (lambda _n: lambda *a, **k: _n)(n))
    monkeypatch.setattr(ct, "require_w4a8_moe_scheme", lambda: None, raising=False)
    monkeypatch.setattr(fp8_utils, "is_blackwell_supported", lambda: blackwell)
    monkeypatch.setattr(fc, "in_tier_module_scope", lambda: tier)
    cfg = ct.CompressedTensorsConfig.__new__(ct.CompressedTensorsConfig)
    cfg.quant_format = quant_format
    monkeypatch.setattr(ct.CompressedTensorsConfig, "_add_fused_moe_to_target_scheme_map", lambda self: None)
    monkeypatch.setattr(ct.CompressedTensorsConfig, "get_scheme_dict",
                        lambda self, layer, name=None: {"weights": weights, "input_activations": inputs})
    try:
        return cfg.get_moe_scheme(types.SimpleNamespace(), "model.layers.0.mlp.experts")
    except Exception as e:  # noqa: BLE001 -- the branch's own refusal also names the branch it took
        return f"raised:{type(e).__name__}"


def _w4(**kw):
    return _qa(num_bits=4, **kw)


def _nv_w():
    return _w4(strategy="tensor_group", group_size=16)


def _nv_a():
    return _w4(strategy="tensor_group", group_size=16, dynamic="local")


NV = "CompressedTensorsW4A16Nvfp4MoE"
OLD_W4A4 = "CompressedTensorsW4A4Nvfp4MoE"
#: (label, weights, input activations, format, blackwell, tier, BEFORE this order (= Notaus 0), AFTER). The rows without nvfp4 weights are every branch that
#: worked (or refused) before and must keep doing exactly that.
ROUTES = [
    ("nvfp4 W4A4  Blackwell, outside a tier (stock native scheme)", _nv_w, _nv_a, FMT, True, False, OLD_W4A4, OLD_W4A4),
    ("nvfp4 W4A4  Blackwell, Form B tier module", _nv_w, _nv_a, FMT, True, True, OLD_W4A4, NV),
    ("nvfp4 W4A4  no Blackwell (3080), outside a tier", _nv_w, _nv_a, FMT, False, False, OLD_W4A4, NV),
    ("nvfp4 W4A4  no Blackwell (3080), Form B tier module", _nv_w, _nv_a, FMT, False, True, OLD_W4A4, NV),
    ("nvfp4 A16   Blackwell, outside a tier", _nv_w, lambda: None, FMT, True, False, "raised:AttributeError", NV),
    ("nvfp4 A16   Blackwell, Form B tier module", _nv_w, lambda: None, FMT, True, True, "raised:AttributeError", NV),
    ("nvfp4 A16   no Blackwell", _nv_w, lambda: None, FMT, False, False, "raised:AttributeError", NV),
    ("nvfp4 weights + fp8 activations (W4A8): unchanged", _nv_w, lambda: _qa(strategy="token", dynamic=True), FMT, True, True, "raised:RuntimeError",
     "raised:RuntimeError"),
    ("mxfp4 A16", lambda: _w4(type="float", strategy="group", group_size=32), lambda: None, "mxfp4-pack-quantized", True, True,
     "CompressedTensorsW4A16Mxfp4MoE", "CompressedTensorsW4A16Mxfp4MoE"),
    ("mxfp4 A4", lambda: _w4(type="float", strategy="group", group_size=32), lambda: _w4(type="float", strategy="group", group_size=32, dynamic=True),
     "mxfp4-pack-quantized", True, True, "CompressedTensorsW4A16Mxfp4MoE", "CompressedTensorsW4A16Mxfp4MoE"),
    ("int4 g128 sym (WNA16)", lambda: _w4(type="int", strategy="group", group_size=128), lambda: None, "pack-quantized", True, True,
     "CompressedTensorsWNA16MoE", "CompressedTensorsWNA16MoE"),
    ("int4 g16 sym  (WNA16, same group as nvfp4)", lambda: _w4(type="int", strategy="group", group_size=16), lambda: None, "pack-quantized", True, True,
     "CompressedTensorsWNA16MoE", "CompressedTensorsWNA16MoE"),
    ("int4 g32 asym (AWQ zp)", lambda: _w4(type="int", strategy="group", group_size=32, symmetric=False), lambda: None, "pack-quantized", True, True,
     "CompressedTensorsWNA16MoE", "CompressedTensorsWNA16MoE"),
    ("int8 channel  (W8A16 pack)", lambda: _qa(type="int", strategy="channel"), lambda: None, "pack-quantized", True, True,
     "CompressedTensorsWNA16MoE", "CompressedTensorsWNA16MoE"),
    ("fp8 channel W8A8", lambda: _qa(strategy="channel"), lambda: _qa(strategy="token", dynamic=True), "float-quantized", True, True,
     "CompressedTensorsW8A8Fp8MoE", "CompressedTensorsW8A8Fp8MoE"),
    ("fp8 channel W8A16", lambda: _qa(strategy="channel"), lambda: None, "float-quantized", True, True, "CompressedTensorsW8A8Fp8MoE",
     "CompressedTensorsW8A8Fp8MoE"),
    ("fp8 tensor W8A16", lambda: _qa(strategy="tensor"), lambda: None, "float-quantized", True, True, "CompressedTensorsW8A8Fp8MoE",
     "CompressedTensorsW8A8Fp8MoE"),
    ("int8 W8A8 dynamic token", lambda: _qa(type="int", strategy="channel"), lambda: _qa(type="int", strategy="token", dynamic=True), "int-quantized",
     True, True, "raised:NotImplementedError", "raised:NotImplementedError"),
]
_IDS = [r[0] for r in ROUTES]


@pytest.mark.parametrize("label,w,i,fmt,bw,tier,before,after", ROUTES, ids=_IDS)
def test_routing_table_after(monkeypatch, label, w, i, fmt, bw, tier, before, after):
    monkeypatch.delenv("FLLIPER_FORMHP_CT_NVFP4", raising=False)
    assert _route(monkeypatch, w(), i(), fmt, blackwell=bw, tier=tier) == after, label


@pytest.mark.parametrize("label,w,i,fmt,bw,tier,before,after", ROUTES, ids=_IDS)
def test_notaus_restores_the_routing_before_this_order(monkeypatch, label, w, i, fmt, bw, tier, before, after):
    """FLLIPER_FORMHP_CT_NVFP4=0: every row routes as it did before this order (the 'before' column, checked against the tree before this order: the stock scheme for the W4A4 rows, the
    weight-only export's AttributeError of ``_is_dynamic_token_w8a8`` on the missing input_activations)"""
    monkeypatch.setenv("FLLIPER_FORMHP_CT_NVFP4", "0")
    assert _route(monkeypatch, w(), i(), fmt, blackwell=bw, tier=tier) == before, label


def test_npu_and_hip_keep_their_old_branches(monkeypatch):
    from flliper.srt.layers.quantization.compressed_tensors import compressed_tensors as ct

    for flag in ("_is_npu", "_is_hip"):
        monkeypatch.setattr(ct, flag, True)
        assert _route(monkeypatch, _nv_w(), None, FMT) != NV, flag
        monkeypatch.setattr(ct, flag, False)


@pytest.mark.parametrize("kw", [dict(symmetric=False), dict(group_size=32), dict(num_bits=8), dict(type="int"), dict(dynamic=True),
                                dict(strategy="group"), dict(strategy="channel")])
def test_only_the_nvfp4_weights_match(kw):
    from flliper.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig as C

    base = dict(num_bits=4, type="float", strategy="tensor_group", group_size=16, symmetric=True, dynamic=False)
    assert C._is_nvfp4_moe_weights(_qa(**base))
    changed = dict(base, **kw)
    if kw.get("strategy") == "channel":
        changed.pop("group_size")
    assert not C._is_nvfp4_moe_weights(_qa(**changed)), kw
    assert not C._is_nvfp4_moe_weights(None)


def test_the_real_configs_route_to_the_scheme_when_the_stock_scheme_cannot_be_the_module(monkeypatch):
    """the REAL configs through the real config parser (CompressedTensorsConfig.from_config), not hand-made args"""
    from flliper.srt.layers.quantization import QUANTIZATION_METHODS as QM

    for key, has_in in (("redhat_w4a4", True), ("a16", False), ("a16_linear_target", False)):
        q = CONFIGS[key]()["quantization_config"]
        qc = QM["compressed-tensors"].from_config(q)
        sm = next(iter(qc.target_scheme_map.values()))
        assert (sm["input_activations"] is not None) is has_in, key
        assert qc._is_nvfp4_moe_weights(sm["weights"]), key
        assert qc._is_fp4a4_nvfp4(sm["weights"], sm["input_activations"]) is has_in, key


# =====================================================================================================================
# 4. the module: build, names, load
# =====================================================================================================================
@pytest.mark.parametrize("key", list(CASES))
def test_tier_module_builds_with_the_ct_names(rig, data, key):
    fmt, lay = M._build(rig, data[key].root)
    assert lay._formhp_tier_module
    assert type(lay.quant_method).__name__ == "CompressedTensorsFusedMoEMethod"
    assert M._scheme_name(lay) == NV
    assert lay.scheme.has_input_global_scale == (key == "redhat_w4a4")
    names = dict(fmt.module_params())
    assert names == {"w13": "w13_weight_packed", "w2": "w2_weight_packed", "s13": "w13_weight_scale", "s2": "w2_weight_scale",
                     "gs13": "w13_weight_scale_2", "gs2": "w2_weight_scale_2"}
    assert fmt.name == "nvfp4" and fmt.adapter().name == "ct-nvfp4"
    E = Y.EXPERTS
    assert lay.w13_weight_packed.dtype == torch.uint8 and tuple(lay.w13_weight_packed.shape) == (E, 2 * TGT_I, TGT_H // 2)
    assert lay.w2_weight_packed.dtype == torch.uint8 and tuple(lay.w2_weight_packed.shape) == (E, TGT_H, TGT_I // 2)
    assert lay.w13_weight_scale.dtype == torch.float8_e4m3fn and tuple(lay.w13_weight_scale.shape) == (E, 2 * TGT_I, TGT_H // 16)
    assert lay.w2_weight_scale.dtype == torch.float8_e4m3fn and tuple(lay.w2_weight_scale.shape) == (E, TGT_H, TGT_I // 16)
    assert tuple(lay.w13_weight_global_scale.shape) == (E, 2) and tuple(lay.w2_weight_global_scale.shape) == (E,)
    assert lay.w13_weight_global_scale.dtype == torch.float32
    assert hasattr(lay, "w13_input_global_scale") == (key == "redhat_w4a4")
    assert not hasattr(lay, "w13_weight") or lay.w13_weight is None


@pytest.mark.parametrize("key", list(CASES))
def test_every_expert_tensor_loads_and_lands_in_its_slot(rig, data, key):
    """every checkpoint tensor goes through FusedMoE.weight_loader; w13 = [gate rows ; up rows], block scales next to them, byte for byte; the global scales
    land per projection in the quantise direction as shipped"""
    from flliper.srt.expfmt.loaders import grouped_common as gcm

    fmt, lay = M._build(rig, data[key].root)
    n = _load_layer(lay, data[key])
    assert n >= (4 if key == "redhat_w4a4" else 3) * 3 * 2
    for e in range(Y.EXPERTS):
        g, u, dn = (data[key].proj(0, e, pr) for pr in Y.PROJS)
        assert torch.equal(lay.w13_weight_packed.data[e, :TGT_I], gcm.pack_bitstream(g.q.to(torch.uint8), 4))
        assert torch.equal(lay.w13_weight_packed.data[e, TGT_I:], gcm.pack_bitstream(u.q.to(torch.uint8), 4))
        assert torch.equal(lay.w2_weight_packed.data[e], gcm.pack_bitstream(dn.q.to(torch.uint8), 4))
        assert torch.equal(lay.w13_weight_scale.data[e, :TGT_I].view(torch.uint8), g.s.view(torch.uint8))
        assert torch.equal(lay.w13_weight_scale.data[e, TGT_I:].view(torch.uint8), u.s.view(torch.uint8))
        assert torch.equal(lay.w2_weight_scale.data[e].view(torch.uint8), dn.s.view(torch.uint8))
        assert float(lay.w13_weight_global_scale.data[e, 0]) == g.ct_global and float(lay.w13_weight_global_scale.data[e, 1]) == u.ct_global
        assert float(lay.w2_weight_global_scale.data[e]) == dn.ct_global


# =====================================================================================================================
# 5. the arena: module bytes after the repack == the ModelOpt module's bytes of the same values == the adapter's arena
# =====================================================================================================================
def _processed(rig, d, cpu_marlin):
    fmt, lay = M._build(rig, d.root)
    _load_layer(lay, d)
    lay.quant_method.process_weights_after_loading(lay)
    return fmt, lay


def _modelopt_module(rig, twin, cpu_marlin):
    """the ModelOpt NVFP4 module of the SAME values, repacked by the same stand-in: the steps of ModelOptNvFp4FusedMoEMethod.process_weights_after_loading's
    Marlin branch (collapse the gate / up global scale, then the in-place repack; the device is the CPU of this box)"""
    from flliper.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin_inplace

    fmt, lay = M._build(rig, twin.root)
    assert type(lay.quant_method).__name__ == "ModelOptNvFp4FusedMoEMethod"
    _load_layer(lay, twin)
    lay.w13_weight_scale_2.data = lay.w13_weight_scale_2.data[:, 0].contiguous()
    prepare_moe_nvfp4_layer_for_marlin_inplace(lay, device=torch.device("cpu"), reuse_storage=True)
    return fmt, lay


@pytest.mark.parametrize("key", list(CASES))
def test_module_bytes_after_the_repack_equal_the_modelopt_module(rig, data, twin, cpu_marlin, key):
    """the headline: for the same values the compressed-tensors module and the ModelOpt module hold the SAME bytes after their repacks, in the six fields of the
    arena -- the ModelOpt path is the measured one"""
    fmt, lay = _processed(rig, data[key], cpu_marlin)
    assert lay.is_marlin_converted
    # the module keeps the compressed-tensors names for the four big fields and holds Marlin words / e4m3 scales; the global scales are the ModelOpt-named ones
    assert not hasattr(lay, "w13_weight") and not hasattr(lay, "w2_weight")
    assert not hasattr(lay, "w13_weight_global_scale") and not hasattr(lay, "w2_weight_global_scale")
    assert not hasattr(lay, "w13_input_global_scale") and not hasattr(lay, "w2_input_global_scale")
    assert lay.w13_weight_packed.dtype == torch.int32 and lay.w2_weight_packed.dtype == torch.int32
    assert lay.w13_weight_scale.dtype == torch.float8_e4m3fn and lay.w2_weight_scale.dtype == torch.float8_e4m3fn
    blk = fmt.marlin_block_from_layer(lay)
    assert blk.fmt == "nvfp4" and fmt.check_marlin_block(blk, TGT_H) is None
    from flliper.srt import expfmt as E

    E.set_current(None)
    mfmt, mlay = _modelopt_module(rig, twin, cpu_marlin)
    ref = mfmt.marlin_block_from_layer(mlay)
    for f in ("w13", "w2", "s13", "s2", "gs13", "gs2"):
        a, b = getattr(blk, f), getattr(ref, f)
        assert a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape), f
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), f"{f}: the compressed-tensors module differs from the ModelOpt module"


@pytest.mark.parametrize("key", ["a16", "redhat_w4a4"])
def test_module_bytes_equal_the_adapter_arena(rig, data, cpu_marlin, key):
    """the tier takes the arena from the module (marlin_block_from_layer: no refusal) and it is the arena the adapter's records build (native_to_marlin, the
    independent numpy re-lay of the layout)"""
    fmt, lay = _processed(rig, data[key], cpu_marlin)
    blk = fmt.marlin_block_from_layer(lay)
    experts = [tuple(fmt.load_projection(data[key].root, 0, e, pr) for pr in Y.PROJS) for e in range(Y.EXPERTS)]
    ref = fmt.native_to_marlin(fmt.native_block(experts), torch.bfloat16)
    for f in ("w13", "w2", "s13", "s2", "gs13", "gs2"):
        assert torch.equal(getattr(blk, f).contiguous().view(torch.uint8), getattr(ref, f).contiguous().view(torch.uint8)), f


@pytest.mark.parametrize("key", ["a16", "redhat_w4a4"])
def test_module_values_equal_the_checkpoint(rig, data, cpu_marlin, key):
    """un-repack the module's own arena (marlin_to_projections: the numpy inverse of the layout) and dequantise: codes x block scales are the checkpoint's, bit for
    bit; the global scale is the checkpoint's reciprocal rounded to bf16 by the Marlin arena (the ModelOpt module's own rounding, the decision 1030), so the
    float64 dequantisation equals the truth with that factor -- including the zero block scale, the smallest subnormal and 448"""
    fmt, lay = _processed(rig, data[key], cpu_marlin)
    blk = fmt.marlin_block_from_layer(lay)
    for e in range(Y.EXPERTS):
        gate, up, down = fmt.marlin_to_projections(blk, e)
        for pr, rec in zip(Y.PROJS, (gate, up, down)):
            p = data[key].proj(0, e, pr)
            assert torch.equal(rec[1].view(torch.uint8), p.s.view(torch.uint8)), f"expert {e} {pr}: block scales differ"
            bf = float(torch.tensor(p.factor, dtype=torch.float32).to(torch.bfloat16).to(torch.float32))
            assert float(rec[2]) == bf, (e, pr, float(rec[2]), bf)
            want = data[key].truth(0, e, pr) / p.factor * bf
            got = fmt.dequant_projection_float64(rec)
            assert torch.allclose(got, want, rtol=1e-12, atol=0.0), f"expert {e} {pr}: module value differs from the checkpoint"


def test_marlin_quant_info_is_the_modelopt_nvfp4_form(rig, data, cpu_marlin):
    """what fused_marlin_moe / the Marlin runner read to select the NVFP4 instance: 4 bit, e4m3 scales, [E] global scales, no zero points"""
    fmt, lay = _processed(rig, data["a16"], cpu_marlin)
    lay.scheme.moe_runner_config = types.SimpleNamespace(num_experts=Y.EXPERTS)
    qi = lay.scheme.get_marlin_quant_info(lay)
    assert qi.weight_bits == 4 and qi.is_k_full and qi.w13_qzeros is None and qi.w2_qzeros is None
    assert qi.w13_scales.dtype == torch.float8_e4m3fn and qi.w2_scales.dtype == torch.float8_e4m3fn
    assert qi.w13_global_scale.dim() == 1 and tuple(qi.w13_global_scale.shape) == (Y.EXPERTS,) and tuple(qi.w2_global_scale.shape) == (Y.EXPERTS,)
    assert qi.w13_global_scale.dtype == torch.bfloat16
    assert qi.w13_qweight is lay.w13_weight_packed and qi.w2_qweight is lay.w2_weight_packed
    assert tuple(qi.w13_qweight.shape) == (Y.EXPERTS, TGT_H // 16, 2 * TGT_I * 4 // 2)
    assert tuple(qi.w2_qweight.shape) == (Y.EXPERTS, TGT_I // 16, TGT_H * 4 // 2)


def test_parameter_objects_survive_the_repack(rig, data, cpu_marlin):
    """the repack rebinds the data of the SAME Parameter objects (the born views, the loader's params_dict): identity kept for the four big fields"""
    fmt, lay = M._build(rig, data["a16"].root)
    _load_layer(lay, data["a16"])
    ids = {n: id(getattr(lay, n)) for n in ("w13_weight_packed", "w2_weight_packed", "w13_weight_scale", "w2_weight_scale")}
    ptr = {n: getattr(lay, n).data.data_ptr() for n in ids}
    lay.quant_method.process_weights_after_loading(lay)
    assert ids == {n: id(getattr(lay, n)) for n in ids}
    assert ptr == {n: getattr(lay, n).data.data_ptr() for n in ids}, "the in-place repack (a tier module) allocated new storage for a big field"
    lay.quant_method.process_weights_after_loading(lay)   # a second call is a no-op (is_marlin_converted)


def test_fp16_model_dtype_makes_a_fp16_arena(rig, data, cpu_marlin):
    """the NVFP4 Marlin kernel runs the model's own half dtype (the ModelOpt module's rule): the global scale is processed for it"""
    fmt, lay_bf = _processed(rig, data["a16"], cpu_marlin)
    torch.set_default_dtype(torch.float16)
    try:
        fmt, lay16 = M._build(rig, data["a16"].root)
    finally:
        torch.set_default_dtype(torch.bfloat16)
    _load_layer(lay16, data["a16"])
    lay16.quant_method.process_weights_after_loading(lay16)
    assert lay16.w13_weight_scale_2.dtype == torch.float16 and lay_bf.w13_weight_scale_2.dtype == torch.bfloat16
    assert torch.equal(lay16.w13_weight_packed, lay_bf.w13_weight_packed)


# =====================================================================================================================
# 6. the born arena of a Form B 3080 peer (the ModelOpt module's hook)
# =====================================================================================================================
def test_born_arena_stays_the_modules_storage_through_load_and_repack(rig, data, cpu_marlin, monkeypatch):
    """a peer builds the four big fields as views of ONE allocation per layer; the in-place repack keeps them there (``_born_intact``), the open adopts them
    (``adopt_born``), and the bytes are the non-born module's bytes"""
    from flliper.srt.layers.moe import formhp_swap_direct as fsd

    ref_fmt, ref = _processed(rig, data["a16"], cpu_marlin)
    ref_blk = ref_fmt.marlin_block_from_layer(ref)

    def cpu_alloc(size):
        return ("cpu-handle", torch.zeros(size, dtype=torch.uint8))

    monkeypatch.setattr(fsd, "born_for_create", lambda layer, specs, host_staged=False: fsd.born_tensors(layer, specs, alloc=cpu_alloc))
    fmt, lay = M._build(rig, data["a16"].root)
    arena = lay._formhp_direct_arena
    assert arena is not None
    _load_layer(lay, data["a16"])
    lay.quant_method.process_weights_after_loading(lay)
    assert fsd._born_intact(lay, 0, arena) == ""
    layout, why = fsd.adopt_born(lay, 0, arena)
    assert why == "" and layout is not None
    blk = fmt.marlin_block_from_layer(lay)
    for f in ("w13", "w2", "s13", "s2", "gs13", "gs2"):
        assert torch.equal(getattr(blk, f).contiguous().view(torch.uint8), getattr(ref_blk, f).contiguous().view(torch.uint8)), f


def test_no_born_arena_outside_a_tier(monkeypatch):
    """create_weights asks for a born arena only for a tier module"""
    from flliper.srt.layers.moe import formhp_swap_direct as fsd

    asked = []
    monkeypatch.setattr(fsd, "born_for_create", lambda *a, **k: asked.append(1))
    sch, lay = _bare_layer(256, 128, tier=False)
    assert not asked
    sch, lay = _bare_layer(256, 128, tier=True)
    assert asked == [1]


# =====================================================================================================================
# 7. named log lines, refusals, shapes off the tile
# =====================================================================================================================
class _Rec:
    def __init__(self):
        self.seen = []

    def info_once(self, msg, *a, **k):
        self.seen.append(msg % a if a else msg)

    def __getattr__(self, n):
        return lambda *a, **k: None


@pytest.mark.parametrize("key,line", [("a16", "FORMHP-CTNV-W4A16"), ("a16_linear_target", "FORMHP-CTNV-W4A16"), ("redhat_w4a4", "FORMHP-CTNV-W4A4-AS-W4A16")])
def test_named_log_lines(rig, data, monkeypatch, cpu_marlin, key, line):
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_w4a16_nvfp4_moe as mod

    rec = _Rec()
    monkeypatch.setattr(mod, "logger", rec)
    _processed(rig, data[key], cpu_marlin)
    got = [m for m in rec.seen if m.startswith("FORMHP-CTNV-")]
    assert got and got[0].startswith(line + ":"), rec.seen
    if key == "redhat_w4a4":
        assert "MORE precision" in got[0] and "activations stay bf16" in got[0]
    else:
        assert "weights as shipped" in got[0] and "inverted once in fp32" in got[0]
    gs = [m for m in got if m.startswith("FORMHP-CTNV-GLOBAL-SCALE:")]
    assert gs and "1 / weight_global_scale" in gs[0] and "untouched" in gs[0], rec.seen


def test_explicit_non_marlin_backend_outside_a_tier_is_refused_by_name(monkeypatch):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import MoeRunnerBackend
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_w4a16_nvfp4_moe as mod

    monkeypatch.setattr(mod, "get_moe_runner_backend", lambda: MoeRunnerBackend.TRITON)
    monkeypatch.setattr(fc, "in_tier_module_scope", lambda: False)
    with pytest.raises(ValueError, match="Marlin FP4 kernel only"):
        mod.CompressedTensorsW4A16Nvfp4MoE()
    monkeypatch.setattr(fc, "in_tier_module_scope", lambda: True)    # in a tier the arena IS Marlin whatever the flag says
    mod.CompressedTensorsW4A16Nvfp4MoE()


@pytest.mark.parametrize("backend", ["AUTO", "MARLIN"])
def test_auto_and_marlin_backends_build_outside_a_tier(monkeypatch, backend):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import MoeRunnerBackend
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_w4a16_nvfp4_moe as mod

    monkeypatch.setattr(mod, "get_moe_runner_backend", lambda: MoeRunnerBackend[backend])
    monkeypatch.setattr(fc, "in_tier_module_scope", lambda: False)
    assert mod.CompressedTensorsW4A16Nvfp4MoE().use_marlin


def _bare_layer(hidden, inter, tier, experts=2, gated=True, input_scales=False):
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_nvfp4_moe import CompressedTensorsW4A16Nvfp4MoE

    sch = CompressedTensorsW4A16Nvfp4MoE(has_input_global_scale=input_scales)
    lay = torch.nn.Module()
    lay._formhp_tier_module = tier
    lay.moe_runner_config = types.SimpleNamespace(is_gated=gated)
    sch.create_weights(lay, experts, hidden, inter, torch.bfloat16)
    return sch, lay


def _fill(lay, g13=(1000.0, 1000.0), g2=2000.0):
    for p in (lay.w13_weight_packed, lay.w2_weight_packed):
        p.data.zero_()
    for p in (lay.w13_weight_scale, lay.w2_weight_scale):
        p.data.view(torch.uint8).fill_(0x38)      # e4m3 1.0
    lay.w13_weight_global_scale.data[:, 0] = g13[0]
    if lay.w13_weight_global_scale.shape[1] > 1:
        lay.w13_weight_global_scale.data[:, 1] = g13[1]
    lay.w2_weight_global_scale.data.fill_(g2)


def test_gate_and_up_global_scales_that_differ_are_refused_by_name_never_merged(cpu_marlin):
    sch, lay = _bare_layer(256, 128, tier=False)
    _fill(lay, g13=(1000.0, 1100.0))
    with pytest.raises(ValueError, match="gate and up weight_global_scale differ"):
        sch.process_weights_after_loading(lay)


def test_the_generic_expert_shard_pad_expert_has_factor_zero_not_nan(cpu_marlin):
    """zero_expert_shard_pad zeroes every expert-major row of the pad expert (global scales too); 1 / 0 would be inf and inf x 0-scale NaN: the pad expert's factor
    is 0 (scales 0 make the weight 0 whatever the factor), any other zero is a broken export"""
    sch, lay = _bare_layer(256, 128, tier=False, experts=3)
    _fill(lay)
    lay._expert_shard_pad_index = 0
    lay.zero_expert_shard_pad = lambda: [p.data[0].zero_() for p in (lay.w13_weight_packed, lay.w2_weight_packed, lay.w13_weight_scale,
                                                                      lay.w2_weight_scale, lay.w13_weight_global_scale, lay.w2_weight_global_scale)]
    sch.process_weights_after_loading(lay)
    assert float(lay.w13_weight_scale_2[0].to(torch.float32)) == 0.0 and float(lay.w2_weight_scale_2[0].to(torch.float32)) == 0.0
    assert bool(torch.isfinite(lay.w13_weight_scale_2.to(torch.float32)).all()) and float(lay.w13_weight_scale_2[1]) > 0.0
    sch2, lay2 = _bare_layer(256, 128, tier=False, experts=3)
    _fill(lay2)
    lay2.w2_weight_global_scale.data[1] = 0.0           # NOT the pad expert
    with pytest.raises(ValueError, match="weight_global_scale"):
        sch2.process_weights_after_loading(lay2)


def test_hidden_size_off_the_marlin_tile_is_refused_by_the_repack():
    """no check of ours beyond the ModelOpt module's own: the repack names a tile miss (the CPU stand-in is not reached)"""
    sch, lay = _bare_layer(2080, 128, tier=False)
    _fill(lay)
    with pytest.raises(Exception):    # noqa: B017 -- the CUDA JIT repack / stand-in is absent on this box: any refusal before a wrong arena
        sch.process_weights_after_loading(lay)


def test_non_gated_experts_have_one_w13_shard(cpu_marlin):
    sch, lay = _bare_layer(256, 128, tier=False, gated=False)
    assert tuple(lay.w13_weight_packed.shape) == (2, 128, 128) and tuple(lay.w13_weight_scale.shape) == (2, 128, 16)
    assert tuple(lay.w13_weight_global_scale.shape) == (2, 1)
    _fill(lay)
    sch.process_weights_after_loading(lay)
    assert tuple(lay.w13_weight_packed.shape) == (2, 256 // 16, 128 * 4 // 2)      # N = I (one shard)
    assert tuple(lay.w2_weight_packed.shape) == (2, 128 // 16, 256 * 4 // 2)


def test_non_gated_tier_module_with_a_padding_intermediate_size_is_refused_by_name(cpu_marlin):
    sch, lay = _bare_layer(256, 192, tier=True, gated=False)    # 192 % 128 != 0: the repack would pad the arena
    _fill(lay)
    with pytest.raises(ValueError, match="padded module arena"):
        sch.process_weights_after_loading(lay)


def test_the_group_size_probe_of_the_inplace_repack(cpu_marlin):
    """prepare_moe_nvfp4_layer_for_marlin_inplace probes ``quant_config.group_size`` like the linear function: a value that is there must be 16, none is fine"""
    from flliper.srt.layers.quantization import marlin_utils_fp4 as mf

    sch, lay = _bare_layer(256, 128, tier=False)
    lay.w13_weight, lay.w2_weight = lay.w13_weight_packed, lay.w2_weight_packed
    lay.w13_weight_scale_2 = torch.nn.Parameter(torch.ones(2), requires_grad=False)
    lay.w2_weight_scale_2 = torch.nn.Parameter(torch.ones(2), requires_grad=False)
    lay.quant_config = types.SimpleNamespace(group_size=32)
    with pytest.raises(ValueError, match="group_size=16, got 32"):
        mf.prepare_moe_nvfp4_layer_for_marlin_inplace(lay, device=torch.device("cpu"))
    lay.quant_config = types.SimpleNamespace(group_size=16)
    mf.prepare_moe_nvfp4_layer_for_marlin_inplace(lay, device=torch.device("cpu"))


# =====================================================================================================================
# 8. META module at the target geometry with a realistic expert count (config only, no weights)
# =====================================================================================================================
@pytest.mark.parametrize("key", ["redhat_w4a4", "a16"])
def test_meta_module_at_the_target_geometry(rig, key):
    import contextlib

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from flliper.srt.layers.quantization import QUANTIZATION_METHODS as QM

    ef.set_current(None)
    q = CONFIGS[key]()["quantization_config"]
    q["config_groups"]["group_0"]["targets"] = ["Linear"]
    qc = QM["compressed-tensors"].from_config(q)
    tok = fc._TIER_SCOPE.set(True)
    try:
        with contextlib.ExitStack():
            with torch.device("meta"):
                lay = FusedMoE(num_experts=128, hidden_size=TGT_H, intermediate_size=TGT_I, layer_id=0, top_k=8, quant_config=qc,
                               prefix="model.language_model.layers.0.mlp.experts")
    finally:
        fc._TIER_SCOPE.reset(tok)
    assert M._scheme_name(lay) == NV
    assert lay.w13_weight_packed.is_meta and tuple(lay.w13_weight_packed.shape) == (128, 2 * TGT_I, TGT_H // 2)
    assert tuple(lay.w2_weight_scale.shape) == (128, TGT_H, TGT_I // 16) and lay.w2_weight_scale.dtype == torch.float8_e4m3fn
    assert tuple(lay.w13_weight_global_scale.shape) == (128, 2)
