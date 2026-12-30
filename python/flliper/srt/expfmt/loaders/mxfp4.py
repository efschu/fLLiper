# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: load adapters of MXFP4 experts (OCP Microscaling: E2M1 codes, one E8M0 scale 2^(e-127) per 32
values, no second level) -> the canonical group record (fp4-e2m1, group 32, scale float8_e8m0fnu).

* ``ct-mxfp4`` -- compressed-tensors ``mxfp4-pack-quantized`` (float 4 bit group 32): ``weight_packed`` uint8 [N, K/2] (value 2j in
  the low nibble -- the canonical order unchanged), ``weight_scale`` uint8 / float8_e8m0fnu [N, K/32].
* ``mxfp4-ocp`` -- gpt-oss (``quant_method: mxfp4``): per LAYER fused tensors ``mlp.experts.gate_up_proj_blocks`` uint8
  [E, 2I, H/32, 16] / ``..._scales`` uint8 [E, 2I, H/32] with gate and up rows INTERLEAVED (row 2i = gate i, 2i + 1 = up i),
  ``down_proj_blocks`` [E, H, I/32, 16] / ``down_proj_scales`` [E, H, I/32]; low nibble = even value (gpt-oss reference
  ``torch`` dequant). The adapter picks expert e's rows (gate = even rows, up = odd rows) -- a re-lay. gpt-oss also ships
  ``*_bias``: Form B's expert computation has no bias term, so a checkpoint with a non-zero expert bias is refused by name
  (computing it without the bias would be a different model).

Fremdprojekte: OCP Microscaling Formats v1.0 spec; openai/gpt-oss ``weights.py`` / ``torch`` reference (Apache-2.0) for the
block layout + interleave; compressed-tensors ``mxfp4-pack-quantized`` (Apache-2.0); vLLM ``mxfp4`` /
``prepare_moe_mxfp4_layer_for_marlin`` (Apache-2.0, in this tree) -- semantics only.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

from flliper.srt.expfmt.entry import _MODULE_PARAMS
from flliper.srt.expfmt.loaders.ct_scheme import ct_scheme
from flliper.srt.expfmt.loaders.grouped_common import make_projection, quant_config
from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor
from flliper.srt.expfmt.registry import LoadAdapter, register_adapter

__all__ = ["MXFP4_DESC", "MXFP4_OCP_DESC", "detect_ct_mxfp4", "detect_gpt_oss", "ct_mxfp4_from_tensors", "gpt_oss_expert",
           "GptOssAdapter", "MXFP4_ADAPTERS", "CT_MXFP4_PARAMS", "Ml5Adapter", "detect_ml5",
           "ml5_moe_sublayers", "ml5_from_tensors"]

MXFP4_DESC = FormatDescriptor("fp4-e2m1", 4, 32, "float8_e8m0fnu", "ct-pack-quantized")
MXFP4_OCP_DESC = FormatDescriptor("fp4-e2m1", 4, 32, "float8_e8m0fnu", "mxfp4-ocp")


def _e8m0(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float8_e8m0fnu:
        return t.contiguous()
    if t.dtype in (torch.uint8, torch.int8):
        return t.contiguous().view(torch.uint8).view(torch.float8_e8m0fnu)
    raise ExpertFormatError(f"E8M0 scales shipped as {t.dtype}: not raw exponent bytes")


def detect_ct_mxfp4(model_dir, cfg, hq):
    s = ct_scheme(cfg)
    if s is None or s.kind != "float" or s.bits != 4:
        return None
    if s.group_size != 32 or s.fmt != "mxfp4-pack-quantized":
        return None   # NVFP4 (group 16, e4m3 + global) is formats/nvfp4.py's; anything else is no MX format
    an = f"; shipped activations {s.activations} run in bf16 (higher)" if s.activations else ""
    return MXFP4_DESC, f"config.json compressed-tensors {s.group_name}: mxfp4-pack-quantized e2m1 g32 e8m0{an}"


def ct_mxfp4_from_tensors(r, name="", desc: Optional[FormatDescriptor] = None):
    w, s = r.get("weight_packed"), r.get("weight_scale")
    if w is None or s is None or w.dtype != torch.uint8:
        raise ExpertFormatError(f"{name}: mxfp4 needs weight_packed uint8 + weight_scale")
    return make_projection(desc or MXFP4_DESC, w, _e8m0(s), name=name)


def detect_gpt_oss(model_dir, cfg, hq):
    q = quant_config(cfg)
    if q is None or str(q.get("quant_method") or "").lower() != "mxfp4":
        return None
    return MXFP4_OCP_DESC, "config.json quant_method mxfp4 (gpt-oss *_blocks / *_scales, e2m1 g32 e8m0, gate/up interleaved)"


def gpt_oss_expert(tensors, expert: int, name: str = "", desc: Optional[FormatDescriptor] = None):
    """One expert of a gpt-oss layer -> (gate, up, down) records. ``tensors``: ``gate_up_proj_blocks`` [E, 2I, H/32, 16],
    ``gate_up_proj_scales`` [E, 2I, H/32], ``down_proj_blocks`` [E, H, I/32, 16], ``down_proj_scales`` [E, H, I/32]
    (+ optional ``*_bias``, which must be zero)."""
    d = desc or MXFP4_OCP_DESC
    for b in ("gate_up_proj_bias", "down_proj_bias"):
        t = tensors.get(b)
        if t is not None and bool((t[expert] != 0).any()):
            raise ExpertFormatError(f"{name}: {b} of expert {expert} is non-zero -- Form B's experts have no bias term, computing "
                                    "without it would be another model; refused by name")
    gu_b, gu_s = tensors["gate_up_proj_blocks"][expert], tensors["gate_up_proj_scales"][expert]
    dn_b, dn_s = tensors["down_proj_blocks"][expert], tensors["down_proj_scales"][expert]
    two_i = int(gu_b.shape[0])
    gu_codes = gu_b.reshape(two_i, -1)                       # [2I, H/2]: block b's 16 bytes = values 32b .. 32b+31
    gate = make_projection(d, gu_codes[0::2], _e8m0(gu_s[0::2]), name=f"{name}.gate")
    up = make_projection(d, gu_codes[1::2], _e8m0(gu_s[1::2]), name=f"{name}.up")
    down = make_projection(d, dn_b.reshape(int(dn_b.shape[0]), -1), _e8m0(dn_s), name=f"{name}.down")
    return gate, up, down


class GptOssAdapter(LoadAdapter):
    """gpt-oss fuses all experts of a layer into one tensor per projection pair: ``read`` slices one expert (the base class reads
    ``<expert base>.<suffix>`` names)."""

    def read(self, model_dir: str, layer: int, expert: int, proj: str):
        from safetensors import safe_open

        from flliper.srt.layers.moe.formhp_cpu_nvfp4 import checkpoint_weight_map

        if proj not in ("gate_proj", "up_proj", "down_proj"):
            raise ValueError(f"unknown expert projection {proj!r}")
        wm = checkpoint_weight_map(model_dir)
        base = None
        for cand in (f"model.layers.{layer}.mlp.experts", f"model.language_model.layers.{layer}.mlp.experts"):
            if f"{cand}.gate_up_proj_blocks" in wm:
                base = cand
                break
        if base is None:
            raise KeyError(f"no gpt-oss expert tensors for layer {layer} in {model_dir}")
        want = ("down_proj_blocks", "down_proj_scales", "down_proj_bias") if proj == "down_proj" else \
            ("gate_up_proj_blocks", "gate_up_proj_scales", "gate_up_proj_bias")
        got = {}
        for s in want:
            key = f"{base}.{s}"
            if key in wm:
                with safe_open(os.path.join(model_dir, wm[key]), framework="pt") as fh:
                    got[s] = fh.get_slice(key)[expert:expert + 1]
        if proj == "down_proj":
            got.update({"gate_up_proj_blocks": None, "gate_up_proj_scales": None})
            t = {k: v for k, v in got.items() if v is not None}
            if "down_proj_bias" in t and bool((t["down_proj_bias"] != 0).any()):
                raise ExpertFormatError(f"{base}: down_proj_bias of expert {expert} is non-zero (no bias term in Form B)")
            return make_projection(MXFP4_OCP_DESC, t["down_proj_blocks"][0].reshape(int(t["down_proj_blocks"].shape[1]), -1),
                                   _e8m0(t["down_proj_scales"][0]), name=f"{base}.{expert}.down")
        if "gate_up_proj_bias" in got and bool((got["gate_up_proj_bias"] != 0).any()):
            raise ExpertFormatError(f"{base}: gate_up_proj_bias of expert {expert} is non-zero (no bias term in Form B)")
        b, s = got["gate_up_proj_blocks"][0], got["gate_up_proj_scales"][0]
        rows = slice(0, None, 2) if proj == "gate_proj" else slice(1, None, 2)
        return make_projection(MXFP4_OCP_DESC, b.reshape(int(b.shape[0]), -1)[rows].contiguous(), _e8m0(s[rows].contiguous()),
                               name=f"{base}.{expert}.{proj}")


def _gpt_oss_from_tensors(r, name=""):
    raise ExpertFormatError(f"{name}: gpt-oss experts are fused per layer -- read them with GptOssAdapter.read / gpt_oss_expert")


# ---- nemochonk-1219: Mistral Large 5 family (params.json, megatron tensor names) ------------------------------------------------
# Two-matrix experts ``w1`` [I, H] / ``w2`` [H, I] (H = the MoE latent size), MXFP4 exactly as compressed-tensors packs it (uint8
# [N, K/2], value 2j in the low nibble; E8M0 [N, K/32]) -> the same canonical record and descriptor as ``ct-mxfp4``. ``layer`` is
# the MoE ORDINAL (Form B's layer); the checkpoint files a MoE block's tensors under its MIXER's sublayer position. There is no
# gate projection: ``read(..., "gate_proj")`` is None (a non-gated expert kind; ``up_proj`` = w1, ``down_proj`` = w2).
_ML5_SUBLAYERS: "dict[str, tuple]" = {}
_ML5_KIND: "dict[str, float]" = {}


def _ml5_params(model_dir):
    from flliper.srt.configs.mistral_large_5 import read_params

    return read_params(model_dir)


def ml5_moe_sublayers(model_dir) -> tuple:
    """Checkpoint sublayer position of every MoE block, by MoE ordinal."""
    key = os.path.realpath(str(model_dir))
    got = _ML5_SUBLAYERS.get(key)
    if got is None:
        from flliper.srt.configs.mistral_large_5 import FFN_MOE, mistral_large_5_config_dict, parse_hybrid_layer_pattern

        params = _ml5_params(model_dir)
        if params is None:
            raise ExpertFormatError(f"{model_dir}: no Mistral Large 5 params.json")
        blocks = parse_hybrid_layer_pattern(mistral_large_5_config_dict(params)["hybrid_layer_pattern"])
        got = _ML5_SUBLAYERS[key] = tuple(int(b.mixer_sublayer) for b in blocks if b.ffn == FFN_MOE)
    return got


def detect_ml5(model_dir, cfg, hq):
    params = _ml5_params(model_dir)
    if params is None:
        return None
    if cfg is not None and params.get("quantization_config"):
        return None                      # formhp-422b-1222: an EXL3 export (the entry ``exl3`` reads it; asked without a config = the kind only)
    from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_dict

    _ML5_KIND["clamp"] = float(mistral_large_5_config_dict(params)["activation_clamp"])
    wm_path = os.path.join(str(model_dir), "consolidated.safetensors.index.json")
    return MXFP4_DESC, (f"params.json Mistral Large 5 ({os.path.basename(wm_path)}): experts w1 / w2 mxfp4 e2m1 g32 e8m0, "
                        "two matrices, no gate")


class Ml5Adapter(LoadAdapter):
    """``layers.<mixer sublayer of MoE ordinal>.experts.<e>.w1|w2.weight`` (+ ``.weight_scale``)."""

    def kernel_words(self) -> dict:
        # w2(relu(clamp * tanh(w1(x) / clamp))^2): non-gated, the clamp scale from params.json (read at detection)
        if "clamp" not in _ML5_KIND:
            raise ExpertFormatError("ml5-mxfp4: the activation clamp is read at detection (detect_ml5 did not run)")
        return {"is_gated": False, "activation": "clamped_relu2", "clamp_limit": float(_ML5_KIND["clamp"])}

    def expert_keys(self, model_dir: str, layer: int, expert: int, proj: str):
        """nemochonk-1219 (e12): ``(base name, {suffix: checkpoint key})`` of ONE projection, or None = the kind has no such matrix
        (the gate). The NAMES of this layout in one place: a reader that keeps its own shard handles (``ThreadShardSource``: one
        ``safe_open`` per thread and shard) reads through them; :meth:`read` opens per call."""
        from flliper.srt.layers.moe.formhp_cpu_nvfp4 import checkpoint_weight_map

        if proj == "gate_proj":
            return None
        if proj not in ("up_proj", "down_proj"):
            raise ValueError(f"unknown expert projection {proj!r}")
        subs = ml5_moe_sublayers(model_dir)
        if not 0 <= int(layer) < len(subs):
            raise KeyError(f"MoE ordinal {layer} outside 0..{len(subs) - 1}")
        base = f"layers.{subs[int(layer)]}.experts.{int(expert)}.{'w1' if proj == 'up_proj' else 'w2'}"
        wm = checkpoint_weight_map(model_dir)
        keys = {}
        for suffix in self.suffixes:
            key = f"{base}.{suffix}"
            if key not in wm:
                raise KeyError(f"no expert tensor {key!r} in {model_dir}")
            keys[suffix] = key
        return base, keys

    def read(self, model_dir: str, layer: int, expert: int, proj: str):
        """ONE projection, the shard opened per tensor (as ``LoadAdapter.read``). Every ``safe_open`` parses the shard's whole header
        (1.9-2.5 MB of JSON on the checkpoint's expert shards) with the GIL held: a caller that reads many experts beside a running
        server goes through ``ThreadShardSource`` (:meth:`expert_keys`)."""
        from safetensors import safe_open

        from flliper.srt.layers.moe.formhp_cpu_nvfp4 import checkpoint_weight_map

        got = self.expert_keys(model_dir, layer, expert, proj)
        if got is None:
            return None
        base, keys = got
        wm = checkpoint_weight_map(model_dir)
        r = {}
        for suffix, key in keys.items():
            with safe_open(os.path.join(model_dir, wm[key]), framework="pt") as fh:
                r[suffix] = fh.get_tensor(key)
        return self.from_tensors(r, base)


def ml5_from_tensors(r, name="", desc: Optional[FormatDescriptor] = None):
    w, sc = r.get("weight"), r.get("weight_scale")
    if w is None or sc is None or w.dtype != torch.uint8:
        raise ExpertFormatError(f"{name}: Mistral mxfp4 needs weight uint8 + weight_scale")
    return make_projection(desc or MXFP4_DESC, w, _e8m0(sc), name=name)


MXFP4_ADAPTERS = (
    LoadAdapter("ct-mxfp4", "grouped", detect_ct_mxfp4, ("weight_scale", "weight_packed"), ct_mxfp4_from_tensors),
    Ml5Adapter("ml5-mxfp4", "grouped", detect_ml5, ("weight_scale", "weight"), ml5_from_tensors, w13_shards=1),
    GptOssAdapter("mxfp4-ocp", "grouped", detect_gpt_oss, ("gate_up_proj_blocks", "gate_up_proj_scales", "down_proj_blocks",
                                                           "down_proj_scales"), _gpt_oss_from_tensors),
)
for _ad in MXFP4_ADAPTERS:
    register_adapter(_ad, replace=True)

# formhp-ctmx-1031: the names of the tier module's arena of a compressed-tensors MXFP4 checkpoint (CompressedTensorsW4A16Mxfp4MoE, Marlin W4A16): the
# scheme keeps the export's names through the Marlin repack -- int32 Marlin words under ``w13_weight_packed`` / ``w2_weight_packed``, e8m0 Marlin
# scales under ``w13_weight_scale`` / ``w2_weight_scale`` (the ``ct-int-sym`` convention). Without this entry the grouped entry's default
# (``w13_weight`` ...: the FP8 / ModelOpt / gpt-oss names) applied and ``marlin_block_from_layer`` refused the module by name. The gpt-oss adapter
# (``mxfp4-ocp``, quant method ``mxfp4``) keeps the default names of its Mxfp4MarlinMoEMethod.
CT_MXFP4_PARAMS = (("w13", "w13_weight_packed"), ("w2", "w2_weight_packed"), ("s13", "w13_weight_scale"), ("s2", "w2_weight_scale"))
_MODULE_PARAMS["ct-mxfp4"] = CT_MXFP4_PARAMS
_MODULE_PARAMS["ml5-mxfp4"] = CT_MXFP4_PARAMS      # nemochonk-1219: the same tier module (CompressedTensorsW4A16Mxfp4MoE)
