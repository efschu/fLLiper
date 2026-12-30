# SPDX-License-Identifier: Apache-2.0
"""formhp-ctmx-1031: compressed-tensors MXFP4 experts (``mxfp4-pack-quantized``) in the Form B tier module = Marlin W4A16, as shipped.

The rule (31.10.2026, gewichte-wie-im-checkpoint-keine-requantisierung-1030): Form B is
ONE generic path, only the weights differ; a stage that refuses a format is a defect; weights stay as in the checkpoint, no requantisation.

Root: ``CompressedTensorsConfig.get_moe_scheme`` handed every group-strategy weight-only export to ``CompressedTensorsWNA16MoE``
(``_is_wNa16_group_channel`` never looks at the number type), which refused the float format at ``compressed_tensors_wNa16_moe.py`` (only
``pack-quantized`` 4 / 8 bit); the W4A4 export ended in ``RuntimeError: Unsupported FusedMoe scheme``. The new scheme
``CompressedTensorsW4A16Mxfp4MoE`` (sglang PR 41289 / vLLM ``CompressedTensorsW4A4Mxfp4MoEMethod``, Apache-2.0) runs the shipped fp4 codes and E8M0
scales through the Marlin MXFP4 MoE kernel.

The configs are the REAL exporter configs: the llm-compressor presets ``MXFP4A16`` / ``MXFP4`` (compressed_tensors ``preset_name_to_scheme``,
checked against the installed library when it has them) and the ``quantization_config`` of the Hugging Face export
``nishamsi/Phi-4-mini-instruct-MXFP4-W4A4`` (compressed-tensors 0.14.0.1, read 31.10.2026: targets ``Linear``, ignore ``lm_head``). The weights are
synthetic, at the target expert geometry H = 2048, I = 512 (the module is built on CPU, tiny expert count). The Marlin repack on CPU is the numpy
reference of the layout (``marlin_w4a8_utils``, a pure permutation) behind a GPTQ-definition 4-bit unpack -- the CUDA ``gptq_marlin_repack`` is the
metal part nothing here replaces.

Plain pytest, one file, never -n (``PYTHONPATH=python pytest test/registered/unit/formhp/test_formhp_ctmx_1031.py -q``).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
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

# ---------------------------------------------------------------------------------------------------------------------
# the real exporter configs
# ---------------------------------------------------------------------------------------------------------------------
#: llm-compressor preset MXFP4A16 (compressed_tensors.quantization.preset_name_to_scheme("MXFP4A16", ["Linear"]).weights), as the library dumps it
W_MXFP4 = {"num_bits": 4, "type": "float", "symmetric": True, "group_size": 32, "strategy": "group", "block_structure": None,
           "dynamic": False, "actorder": None, "scale_dtype": "torch.uint8", "zp_dtype": None, "observer": "memoryless_minmax",
           "observer_kwargs": {}}
#: the input_activations of the preset MXFP4 (W4A4) == the one of the Hugging Face export nishamsi/Phi-4-mini-instruct-MXFP4-W4A4
A_MXFP4 = {"num_bits": 4, "type": "float", "symmetric": True, "group_size": 32, "strategy": "group", "block_structure": None,
           "dynamic": True, "actorder": None, "scale_dtype": "torch.uint8", "zp_dtype": None, "observer": None, "observer_kwargs": {}}


def _cfg(weights, acts, targets):
    fmt = "mxfp4-pack-quantized"
    return {"architectures": ["Qwen4ExpForConditionalGeneration"], "quantization_config": {
        "quant_method": "compressed-tensors", "format": fmt, "quantization_status": "compressed", "version": "0.14.0.1",
        "global_compression_ratio": None, "kv_cache_scheme": None, "sparsity_config": {}, "transform_config": {}, "ignore": ["lm_head"],
        "config_groups": {"group_0": {"format": fmt, "targets": targets, "weights": copy.deepcopy(weights),
                                      "input_activations": copy.deepcopy(acts), "output_activations": None}}}}


EXPERT_RE = ["re:.*mlp\\.experts.*"]
CONFIGS = {
    "a16": lambda: _cfg(W_MXFP4, None, EXPERT_RE),
    "a16_linear_target": lambda: _cfg(W_MXFP4, None, ["Linear"]),           # the export's own target: FusedMoE is reached through Linear
    "a4": lambda: _cfg(W_MXFP4, A_MXFP4, ["Linear"]),                        # the Hugging Face W4A4 export (targets Linear)
}


def test_the_hard_coded_configs_are_the_library_presets():
    try:
        from compressed_tensors.quantization import preset_name_to_scheme
    except Exception:  # noqa: BLE001
        pytest.skip("compressed_tensors has no preset_name_to_scheme")
    try:
        a16 = preset_name_to_scheme("MXFP4A16", ["Linear"])
        a4 = preset_name_to_scheme("MXFP4", ["Linear"])
    except Exception:  # noqa: BLE001
        pytest.skip("installed compressed_tensors has no MXFP4 presets")
    dump = lambda a: json.loads(a.model_dump_json())   # noqa: E731
    for k, v in W_MXFP4.items():
        assert dump(a16.weights)[k] == v, k
        assert dump(a4.weights)[k] == v, k
    for k, v in A_MXFP4.items():
        assert dump(a4.input_activations)[k] == v, k
    assert a16.input_activations is None


# ---------------------------------------------------------------------------------------------------------------------
# synthetic checkpoints at the target geometry
# ---------------------------------------------------------------------------------------------------------------------
def _mx_gen_edges(seed, layer, expert, proj):
    """Y._mx_gen plus the two extreme E8M0 bytes (0 = 2^-127, 254 = 2^127) in some groups: the repack must carry every byte"""
    p = Y._mx_gen(seed, layer, expert, proj)
    e = p.s.view(torch.uint8).clone()
    e[0, 0] = 0
    e[1, 1] = 254
    e[-1, -1] = 0
    return Y.Proj(p.q, e.view(torch.float8_e8m0fnu))


def _tensors(with_input_scale):
    def fn(p, r, c):
        out = Y.ck_mx(p, r, c)
        if with_input_scale:   # NVFP4-style input_global_scale: not shipped by dynamic MXFP4, tolerated when it is
            out["input_global_scale"] = torch.tensor(1.0, dtype=torch.float32)
        return out

    return fn


def _case(cid, cfg_key, with_input_scale=False):
    base = Y.CASE_BY_ID["mxfp4"]
    return dataclasses.replace(base, id=cid, gen=_mx_gen_edges, tensors=_tensors(with_input_scale),
                               write_config=lambda root: Y._write(root, CONFIGS[cfg_key]()))


CASES = {"a16": _case("ctmx_a16", "a16"), "a16_linear_target": _case("ctmx_a16lin", "a16_linear_target"),
         "a4": _case("ctmx_a4", "a4", with_input_scale=True)}


@pytest.fixture(scope="module")
def geometry():
    """Y's geometry constants are read at call time by Y.Data / M._build: H = 2048, I = 512, one layer"""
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
        d.root = d.write(str(tmp_path_factory.mktemp("ctmx_" + key)))
        out[key] = d
    return out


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
# 1. registration + routing
# =====================================================================================================================
def test_notaus_is_registered_and_default_on(monkeypatch):
    from flliper.srt.environ import envs
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_mxfp4_moe import mxfp4_moe_scheme_wanted

    monkeypatch.delenv("FLLIPER_FORMHP_CT_MXFP4", raising=False)
    assert envs.FLLIPER_FORMHP_CT_MXFP4.get() is True and mxfp4_moe_scheme_wanted()
    monkeypatch.setenv("FLLIPER_FORMHP_CT_MXFP4", "0")
    assert envs.FLLIPER_FORMHP_CT_MXFP4.get() is False and not mxfp4_moe_scheme_wanted()


def _qa(**kw):
    from compressed_tensors.quantization import QuantizationArgs

    base = dict(num_bits=8, type="float", symmetric=True, strategy="channel", dynamic=False)
    base.update(kw)
    return QuantizationArgs(**base)


_STUBBED = ("CompressedTensorsW8A8Fp8MoE", "CompressedTensorsWNA16MoE", "CompressedTensorsWNA16TritonMoE", "CompressedTensorsW4A4Nvfp4MoE",
            "CompressedTensorsMxInt4MoE", "CompressedTensorsWNA16A8MoE", "CompressedTensorsW4A16Mxfp4MoE")


def _route(monkeypatch, weights, inputs, quant_format="pack-quantized"):
    """the class name get_moe_scheme picks for (weights, input_activations); every scheme class is a recording stub"""
    from flliper.srt.layers.quantization.compressed_tensors import compressed_tensors as ct

    for n in _STUBBED:
        if hasattr(ct, n):
            monkeypatch.setattr(ct, n, (lambda _n: lambda *a, **k: _n)(n))
    monkeypatch.setattr(ct, "require_w4a8_moe_scheme", lambda: None, raising=False)
    # formhp-ctnv-1031: the NVFP4 W4A4 row is the stock native scheme ON BLACKWELL OUTSIDE A TIER (on a card without Blackwell FP4, or in a tier module, the
    # compressed-tensors NVFP4 W4A16 scheme takes the export -- test_formhp_ctnv_1031.py): pin the context, not the box this runs on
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


def _w4(**kw):
    return _qa(num_bits=4, **kw)


#: (label, weights, input activations, format, class the branch resolves to) -- the ROUTING TABLE after formhp-ctmx-1031. Every row but the two mxfp4
#: rows is a branch that worked (or refused) before and must keep doing exactly that.
ROUTES = [
    ("mxfp4 A16", lambda: _w4(type="float", strategy="group", group_size=32), lambda: None, "mxfp4-pack-quantized",
     "CompressedTensorsW4A16Mxfp4MoE"),
    ("mxfp4 A4 (dynamic fp4 g32)", lambda: _w4(type="float", strategy="group", group_size=32),
     lambda: _w4(type="float", strategy="group", group_size=32, dynamic=True), "mxfp4-pack-quantized", "CompressedTensorsW4A16Mxfp4MoE"),
    ("int4 g128 sym  (WNA16)", lambda: _w4(type="int", strategy="group", group_size=128), lambda: None, "pack-quantized",
     "CompressedTensorsWNA16MoE"),
    ("int4 g32 sym   (WNA16, same group as MX)", lambda: _w4(type="int", strategy="group", group_size=32), lambda: None, "pack-quantized",
     "CompressedTensorsWNA16MoE"),
    ("int4 g32 asym  (AWQ zp)", lambda: _w4(type="int", strategy="group", group_size=32, symmetric=False), lambda: None, "pack-quantized",
     "CompressedTensorsWNA16MoE"),
    ("int8 channel   (W8A16 pack)", lambda: _qa(type="int", strategy="channel"), lambda: None, "pack-quantized", "CompressedTensorsWNA16MoE"),
    ("int8 g128      (WNA16)", lambda: _qa(type="int", strategy="group", group_size=128), lambda: None, "pack-quantized",
     "CompressedTensorsWNA16MoE"),
    ("nvfp4 W4A4     (tensor_group g16)", lambda: _w4(strategy="tensor_group", group_size=16),
     lambda: _w4(strategy="tensor_group", group_size=16, dynamic="local"), "nvfp4-pack-quantized", "CompressedTensorsW4A4Nvfp4MoE"),
    ("fp8 channel W8A8", lambda: _qa(strategy="channel"), lambda: _qa(strategy="token", dynamic=True), "float-quantized",
     "CompressedTensorsW8A8Fp8MoE"),
    ("fp8 channel W8A16", lambda: _qa(strategy="channel"), lambda: None, "float-quantized", "CompressedTensorsW8A8Fp8MoE"),
    ("fp8 tensor W8A16", lambda: _qa(strategy="tensor"), lambda: None, "float-quantized", "CompressedTensorsW8A8Fp8MoE"),
    ("int8 W8A8 dynamic token", lambda: _qa(type="int", strategy="channel"), lambda: _qa(type="int", strategy="token", dynamic=True),
     "int-quantized", "raised:NotImplementedError"),
]


@pytest.mark.parametrize("label,w,i,fmt,want", ROUTES, ids=[r[0] for r in ROUTES])
def test_routing_table_after(monkeypatch, label, w, i, fmt, want):
    assert _route(monkeypatch, w(), i(), fmt) == want, label


def test_notaus_restores_the_old_routing_of_mxfp4(monkeypatch):
    """FLLIPER_FORMHP_CT_MXFP4=0: the weight-only export is handed to the WNA16 branch again (its refusal), the W4A4 export reaches the end
    of the chain (RuntimeError)"""
    monkeypatch.setenv("FLLIPER_FORMHP_CT_MXFP4", "0")
    w = _w4(type="float", strategy="group", group_size=32)
    assert _route(monkeypatch, w, None, "mxfp4-pack-quantized") == "CompressedTensorsWNA16MoE"
    assert _route(monkeypatch, w, _w4(type="float", strategy="group", group_size=32, dynamic=True),
                  "mxfp4-pack-quantized") == "raised:RuntimeError"


@pytest.mark.parametrize("kw", [dict(symmetric=False), dict(group_size=16), dict(num_bits=8), dict(type="int"), dict(dynamic=True),
                                dict(strategy="channel"), dict(strategy="tensor_group")])
def test_only_the_mx_weights_match(kw):
    from flliper.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig as C

    base = dict(num_bits=4, type="float", strategy="group", group_size=32, symmetric=True, dynamic=False)
    assert C._is_mxfp4_moe_weights(_qa(**base))
    changed = dict(base, **kw)
    if kw.get("strategy") == "channel":
        changed.pop("group_size")
    assert not C._is_mxfp4_moe_weights(_qa(**changed)), kw
    assert not C._is_mxfp4_moe_weights(None)


def test_npu_and_hip_keep_their_old_branches(monkeypatch):
    from flliper.srt.layers.quantization.compressed_tensors import compressed_tensors as ct

    w = _w4(type="float", strategy="group", group_size=32)
    for flag in ("_is_npu", "_is_hip"):
        monkeypatch.setattr(ct, flag, True)
        assert _route(monkeypatch, w, None, "mxfp4-pack-quantized") != "CompressedTensorsW4A16Mxfp4MoE", flag
        monkeypatch.setattr(ct, flag, False)


def test_w4a4_keeps_its_input_activations_in_the_config():
    """the activation-format list names mxfp4: input_activations are parsed (the scheme can name what it drops); the dense (linear) path of the same
    config is refused as before, never routed to the int4 WNA16 scheme"""
    from flliper.srt.layers.quantization.compressed_tensors.utils import is_activation_quantization_format

    assert is_activation_quantization_format("mxfp4-pack-quantized")
    from flliper.srt.layers.quantization import QUANTIZATION_METHODS as QM

    q = CONFIGS["a4"]()["quantization_config"]
    qc = QM["compressed-tensors"].from_config(q)
    sm = qc.target_scheme_map["Linear"]
    assert sm["input_activations"] is not None and sm["input_activations"].dynamic
    with pytest.raises((NotImplementedError, ImportError, ValueError, RuntimeError)):
        qc._get_scheme_from_parts(weight_quant=sm["weights"], input_quant=sm["input_activations"])
    q16 = CONFIGS["a16"]()["quantization_config"]
    qc16 = QM["compressed-tensors"].from_config(q16)
    sm16 = next(iter(qc16.target_scheme_map.values()))
    assert sm16["input_activations"] is None


# =====================================================================================================================
# 2. the module: build, names, load
# =====================================================================================================================
@pytest.mark.parametrize("key", list(CASES))
def test_tier_module_builds_with_the_ct_names(rig, data, key):
    fmt, lay = M._build(rig, data[key].root)
    assert lay._formhp_tier_module
    assert type(lay.quant_method).__name__ == "CompressedTensorsFusedMoEMethod"
    assert M._scheme_name(lay) == "CompressedTensorsW4A16Mxfp4MoE"
    assert lay.scheme.has_input_global_scale == (key == "a4")
    names = dict(fmt.module_params())
    assert names == {"w13": "w13_weight_packed", "w2": "w2_weight_packed", "s13": "w13_weight_scale", "s2": "w2_weight_scale"}
    assert fmt.adapter().name == "ct-mxfp4"
    E = Y.EXPERTS
    assert lay.w13_weight_packed.dtype == torch.uint8 and tuple(lay.w13_weight_packed.shape) == (E, 2 * TGT_I, TGT_H // 2)
    assert lay.w2_weight_packed.dtype == torch.uint8 and tuple(lay.w2_weight_packed.shape) == (E, TGT_H, TGT_I // 2)
    assert lay.w13_weight_scale.dtype == torch.uint8 and tuple(lay.w13_weight_scale.shape) == (E, 2 * TGT_I, TGT_H // 32)
    assert lay.w2_weight_scale.dtype == torch.uint8 and tuple(lay.w2_weight_scale.shape) == (E, TGT_H, TGT_I // 32)
    assert not hasattr(lay, "w13_weight") or lay.w13_weight is None


@pytest.mark.parametrize("key", list(CASES))
def test_every_expert_tensor_loads_and_lands_in_its_slot(rig, data, key):
    """every checkpoint tensor goes through FusedMoE.weight_loader; w13 = [gate rows ; up rows] (w1 first), scales next to them, byte for byte"""
    fmt, lay = M._build(rig, data[key].root)
    n = _load_layer(lay, data[key])
    assert n >= 4 * 3 * 2
    for e in range(Y.EXPERTS):
        g, u, dn = (data[key].proj(0, e, pr) for pr in Y.PROJS)
        from flliper.srt.expfmt.loaders import grouped_common as gcm

        gc = gcm.pack_bitstream(g.q.to(torch.uint8), 4)
        uc = gcm.pack_bitstream(u.q.to(torch.uint8), 4)
        assert torch.equal(lay.w13_weight_packed.data[e, :TGT_I], gc) and torch.equal(lay.w13_weight_packed.data[e, TGT_I:], uc)
        assert torch.equal(lay.w2_weight_packed.data[e], gcm.pack_bitstream(dn.q.to(torch.uint8), 4))
        assert torch.equal(lay.w13_weight_scale.data[e, :TGT_I], g.s.view(torch.uint8))
        assert torch.equal(lay.w13_weight_scale.data[e, TGT_I:], u.s.view(torch.uint8))
        assert torch.equal(lay.w2_weight_scale.data[e], dn.s.view(torch.uint8))


# =====================================================================================================================
# 3. the arena: module bytes after the repack == the bytes of the expfmt MXFP4 adapter (CPU reference of the Marlin layout)
# =====================================================================================================================
def _adapter_arena(fmt, d):
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    experts = [tuple(fmt.load_projection(d.root, 0, e, pr) for pr in Y.PROJS) for e in range(Y.EXPERTS)]
    return mg.native_to_marlin(fmt.descriptor, experts, torch.bfloat16, device="cpu")


@pytest.mark.parametrize("key", list(CASES))
def test_module_bytes_after_the_repack_equal_the_adapter_arena(rig, data, cpu_marlin, key):
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    fmt, lay = M._build(rig, data[key].root)
    _load_layer(lay, data[key])
    lay.quant_method.process_weights_after_loading(lay)
    # the module keeps the compressed-tensors names and holds Marlin words / e8m0 scales
    assert not hasattr(lay, "w13_weight") and not hasattr(lay, "w2_weight")
    assert lay.w13_weight_packed.dtype == torch.int32 and lay.w2_weight_packed.dtype == torch.int32
    assert lay.w13_weight_scale.dtype == torch.float8_e8m0fnu and lay.w2_weight_scale.dtype == torch.float8_e8m0fnu
    if key == "a4":
        assert not hasattr(lay, "w13_input_global_scale") and not hasattr(lay, "w2_input_global_scale")
    # the tier takes the arena from the module: no refusal, the shapes of the descriptor's arena
    blk = fmt.marlin_block_from_layer(lay)
    assert mg.check_arena(fmt.descriptor, blk, TGT_H) is None
    ref = _adapter_arena(fmt, data[key])
    assert torch.equal(blk.w13, ref.w13), "w13 Marlin words differ from the adapter's"
    assert torch.equal(blk.w2, ref.w2), "w2 Marlin words differ from the adapter's"
    assert torch.equal(blk.s13.view(torch.uint8), ref.s13.view(torch.uint8)), "w13 e8m0 scales differ from the adapter's"
    assert torch.equal(blk.s2.view(torch.uint8), ref.s2.view(torch.uint8)), "w2 e8m0 scales differ from the adapter's"


@pytest.mark.parametrize("key", ["a16", "a4"])
def test_module_values_equal_the_checkpoint(rig, data, cpu_marlin, key):
    """un-repack the module's own arena (marlin_to_projections: the numpy inverse of the layout) and dequantise: fp4 x 2^(e-127) == the truth of
    the integers, bit for bit (float64), for every projection of every expert -- including the extreme E8M0 bytes 0 and 254"""
    from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg

    fmt, lay = M._build(rig, data[key].root)
    _load_layer(lay, data[key])
    lay.quant_method.process_weights_after_loading(lay)
    blk = fmt.marlin_block_from_layer(lay)
    for e in range(Y.EXPERTS):
        gate, up, down = mg.marlin_to_projections(fmt.descriptor, blk, e)
        for pr, rec in zip(Y.PROJS, (gate, up, down)):
            got = fmt.dequant_projection_float64(rec)
            want = data[key].truth(0, e, pr)
            assert torch.equal(got, want), f"expert {e} {pr}: module value differs from the checkpoint"


def test_fp16_model_dtype_builds_the_same_arena(rig, data, cpu_marlin):
    """the Marlin MXFP4 kernel is bf16-only (the runner upcasts fp16 activations): the scales are made in bf16 whatever the model dtype"""
    fmt, lay_bf = M._build(rig, data["a16"].root)
    _load_layer(lay_bf, data["a16"])
    lay_bf.quant_method.process_weights_after_loading(lay_bf)
    torch.set_default_dtype(torch.float16)
    try:
        fmt, lay16 = M._build(rig, data["a16"].root)
    finally:
        torch.set_default_dtype(torch.bfloat16)
    _load_layer(lay16, data["a16"])
    lay16.quant_method.process_weights_after_loading(lay16)
    assert lay16.orig_dtype == torch.bfloat16
    assert torch.equal(lay16.w13_weight_scale.view(torch.uint8), lay_bf.w13_weight_scale.view(torch.uint8))
    assert torch.equal(lay16.w13_weight_packed, lay_bf.w13_weight_packed)


def test_marlin_quant_info_is_the_mxfp4_form(rig, data, cpu_marlin):
    """what fused_marlin_moe / the Marlin runner read to select the MXFP4 instance: 4 bit, e8m0 scales on both, no zero points, no global scales"""
    fmt, lay = M._build(rig, data["a16"].root)
    _load_layer(lay, data["a16"])
    lay.quant_method.process_weights_after_loading(lay)
    qi = lay.scheme.get_marlin_quant_info(lay)
    assert qi.weight_bits == 4 and not qi.weight_is_fp8 and qi.is_k_full
    assert qi.w13_scales.dtype == torch.float8_e8m0fnu and qi.w2_scales.dtype == torch.float8_e8m0fnu
    assert qi.w13_qzeros is None and qi.w2_qzeros is None and qi.w13_global_scale is None and qi.w2_global_scale is None
    assert qi.w13_qweight is lay.w13_weight_packed and qi.w2_qweight is lay.w2_weight_packed
    # the Marlin tile of the module: K / 16 rows, N * 4 / 2 words per row (w13: 2I outputs)
    assert tuple(qi.w13_qweight.shape) == (Y.EXPERTS, TGT_H // 16, 2 * TGT_I * 4 // 2)
    assert tuple(qi.w2_qweight.shape) == (Y.EXPERTS, TGT_I // 16, TGT_H * 4 // 2)


# =====================================================================================================================
# 4. named log lines, refusals
# =====================================================================================================================
class _Rec:
    def __init__(self):
        self.seen = []

    def info_once(self, msg, *a, **k):
        self.seen.append(msg % a if a else msg)

    def __getattr__(self, n):
        return lambda *a, **k: None


@pytest.mark.parametrize("key,line", [("a16", "FORMHP-CTMX-W4A16"), ("a16_linear_target", "FORMHP-CTMX-W4A16"), ("a4", "FORMHP-CTMX-W4A4-AS-W4A16")])
def test_named_log_lines(rig, data, monkeypatch, key, line):
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_w4a16_mxfp4_moe as mod

    rec = _Rec()
    monkeypatch.setattr(mod, "logger", rec)
    M._build(rig, data[key].root)
    got = [m for m in rec.seen if m.startswith("FORMHP-CTMX-")]
    assert got and got[0].startswith(line + ":"), rec.seen
    if key == "a4":
        assert "MORE precision" in got[0] and "activations stay bf16" in got[0]
    else:
        assert "weights as shipped" in got[0]


def test_explicit_non_marlin_backend_outside_a_tier_is_refused_by_name(rig, data, monkeypatch):
    from flliper.srt.layers.moe import MoeRunnerBackend
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_w4a16_mxfp4_moe as mod

    monkeypatch.setattr(mod, "get_moe_runner_backend", lambda: MoeRunnerBackend.TRITON)
    from flliper.srt import formhp_construct as fc

    monkeypatch.setattr(fc, "in_tier_module_scope", lambda: False)
    with pytest.raises(ValueError, match="Marlin MXFP4 kernel only"):
        mod.CompressedTensorsW4A16Mxfp4MoE()
    monkeypatch.setattr(fc, "in_tier_module_scope", lambda: True)    # in a tier the arena IS Marlin whatever the flag says
    mod.CompressedTensorsW4A16Mxfp4MoE()


@pytest.mark.parametrize("backend", ["AUTO", "MARLIN"])
def test_auto_and_marlin_backends_build_outside_a_tier(monkeypatch, backend):
    from flliper.srt.layers.moe import MoeRunnerBackend
    from flliper.srt.layers.quantization.compressed_tensors.schemes import compressed_tensors_w4a16_mxfp4_moe as mod

    monkeypatch.setattr(mod, "get_moe_runner_backend", lambda: MoeRunnerBackend[backend])
    from flliper.srt import formhp_construct as fc

    monkeypatch.setattr(fc, "in_tier_module_scope", lambda: False)
    assert mod.CompressedTensorsW4A16Mxfp4MoE().use_marlin


def _bare_layer(hidden, inter, tier, experts=2):
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_mxfp4_moe import CompressedTensorsW4A16Mxfp4MoE

    sch = CompressedTensorsW4A16Mxfp4MoE()
    lay = torch.nn.Module()
    lay._formhp_tier_module = tier
    lay.moe_runner_config = types.SimpleNamespace(is_gated=True)
    sch.create_weights(lay, experts, hidden, inter, torch.bfloat16)
    return sch, lay


def test_tier_module_refuses_an_intermediate_size_that_would_pad_its_arena():
    sch, lay = _bare_layer(2048, 96, tier=True)         # 96 % 64 != 0
    with pytest.raises(ValueError, match="padded module arena"):
        sch.process_weights_after_loading(lay)


def test_hidden_size_off_the_marlin_tile_is_refused_by_name():
    sch, lay = _bare_layer(2080, 128, tier=False)       # 2080 % 64 != 0
    with pytest.raises(ValueError, match="hidden_size % 64"):
        sch.process_weights_after_loading(lay)


def test_outside_a_tier_an_unaligned_intermediate_size_is_padded_by_the_repack(cpu_marlin):
    sch, lay = _bare_layer(256, 96, tier=False)         # I 96 -> 128 padded (hidden % 128 == 0: pad to 64 -> 128)
    for p in (lay.w13_weight_packed, lay.w2_weight_packed, lay.w13_weight_scale, lay.w2_weight_scale):
        p.data.zero_()
    sch.process_weights_after_loading(lay)
    inter_pad = 128
    assert tuple(lay.w13_weight_packed.shape) == (2, 256 // 16, 2 * inter_pad * 4 // 2)
    assert tuple(lay.w2_weight_packed.shape) == (2, inter_pad // 16, 256 * 4 // 2)


def test_non_gated_experts_have_one_w13_shard(cpu_marlin):
    from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_mxfp4_moe import CompressedTensorsW4A16Mxfp4MoE

    sch = CompressedTensorsW4A16Mxfp4MoE()
    lay = torch.nn.Module()
    lay._formhp_tier_module = False
    lay.moe_runner_config = types.SimpleNamespace(is_gated=False)
    sch.create_weights(lay, 2, 256, 128, torch.bfloat16)
    assert tuple(lay.w13_weight_packed.shape) == (2, 128, 128) and tuple(lay.w13_weight_scale.shape) == (2, 128, 8)
    for p in (lay.w13_weight_packed, lay.w2_weight_packed, lay.w13_weight_scale, lay.w2_weight_scale):
        p.data.zero_()
    sch.process_weights_after_loading(lay)
    assert tuple(lay.w13_weight_packed.shape) == (2, 256 // 16, 128 * 4 // 2)      # N = I (one shard)
    assert tuple(lay.w2_weight_packed.shape) == (2, 128 // 16, 256 * 4 // 2)


def test_gated_default_of_the_helper_is_unchanged(cpu_marlin):
    """prepare_moe_mxfp4_layer_for_marlin(layer) with no shard count is the gated form every caller before this order used (gpt-oss)"""
    import inspect

    from flliper.srt.layers.quantization import marlin_utils_fp4 as mf

    assert inspect.signature(mf.prepare_moe_mxfp4_layer_for_marlin).parameters["num_w13_shards"].default == 2


# =====================================================================================================================
# 5. META module at the target geometry with a realistic expert count (config only, no weights)
# =====================================================================================================================
@pytest.mark.parametrize("key", ["a16", "a4"])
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
    assert M._scheme_name(lay) == "CompressedTensorsW4A16Mxfp4MoE"
    assert lay.w13_weight_packed.is_meta and tuple(lay.w13_weight_packed.shape) == (128, 2 * TGT_I, TGT_H // 2)
    assert tuple(lay.w2_weight_scale.shape) == (128, TGT_H, TGT_I // 32) and lay.w2_weight_scale.dtype == torch.uint8
    assert lay.orig_dtype == torch.bfloat16
