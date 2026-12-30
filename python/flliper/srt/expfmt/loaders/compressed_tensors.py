# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030: load adapter of compressed-tensors ``pack-quantized`` INT4 symmetric g128 W4A16 experts (llm-compressor /
AutoRound exports): ``weight_packed`` int32 [N, K/8] (value 8m+i at bits 4i, q + 8) -> codes uint8 [N, K/2] (a view of the same
bytes), ``weight_scale`` fp16 [N, K/128] as shipped. Fremdprojekte: compressed-tensors ``pack_to_int32`` / QuantizationArgs
(neuralmagic, Apache-2.0) -- the layout, no code."""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional, Tuple

from flliper.srt.expfmt.descriptor import ExpertFormatError
from flliper.srt.expfmt.record import Projection
from flliper.srt.expfmt.registry import LoadAdapter, register_adapter


_PROBE_EXPERT = "model.language_model.layers.0.mlp.experts.0.gate_proj"


def _target_matches(target: str, name: str) -> bool:
    if target.startswith("re:"):
        return re.match(target[3:], name) is not None
    return target == name or name.endswith("." + target) or target == name.rsplit(".", 1)[0]


def _int4g128_group(q: Mapping[str, Any]) -> Tuple[Optional[Mapping[str, Any]], str]:
    groups = q.get("config_groups") or {}
    for gname, g in groups.items():
        targets = g.get("targets") or []
        if not any(_target_matches(str(t), _PROBE_EXPERT) for t in targets):
            continue
        w = g.get("weights") or {}
        why = []
        if int(w.get("num_bits") or 0) != 4:
            why.append(f"num_bits {w.get('num_bits')}")
        if str(w.get("type", "int")) != "int":
            why.append(f"type {w.get('type')}")
        if not bool(w.get("symmetric", False)):
            why.append("asymmetric")
        if str(w.get("strategy")) != "group" or int(w.get("group_size") or 0) != 128:
            why.append(f"strategy {w.get('strategy')} group {w.get('group_size')}")
        if w.get("actorder") not in (None, False, "static"):
            why.append(f"actorder {w.get('actorder')}")
        if g.get("input_activations") is not None:
            why.append("activation quantisation (input_activations set)")
        fmt = str(g.get("format") or q.get("format") or "")
        if fmt != "pack-quantized":
            why.append(f"format {fmt!r}")
        if why:
            return None, f"{gname} targets the routed experts but is not INT4 sym g128 W4A16 pack-quantized: {', '.join(why)}"
        return g, gname
    return None, "no config group targets the routed experts"


def _check_g128(w, s, name):
    from flliper.srt.layers.quantization import int4_expert_layouts as il

    if tuple(s.shape) != (int(w.shape[0]), int(w.shape[1]) * 2 // il.GROUP_I4):
        raise ExpertFormatError(f"{name}: scales {tuple(s.shape)} are not g128 for codes {tuple(w.shape)}")


def from_tensors(r, name=""):
    """compressed-tensors pack-quantized: ``weight_packed`` int32 [N, K/8] (value 8m+i at bits 4i, q + 8) -> codes uint8 [N, K/2]
    (a view of the same bytes), ``weight_scale`` fp16 [N, K/128] as shipped."""
    from flliper.srt.layers.quantization import int4_expert_layouts as il

    w = il.packed_int32_to_native(r["weight_packed"])
    s = r["weight_scale"]
    _check_g128(w, s, name)
    return Projection(w, s.contiguous(), 1.0)


def _detect_ct(model_dir, cfg, hq):
    q = cfg.get("quantization_config") if isinstance(cfg, Mapping) else None
    if not isinstance(q, Mapping) and isinstance(cfg, Mapping) and isinstance(cfg.get("text_config"), Mapping):
        q = cfg["text_config"].get("quantization_config")
    if not isinstance(q, Mapping) or str(q.get("quant_method") or "") != "compressed-tensors":
        return None
    g, why = _int4g128_group(q)
    if g is None:
        return None
    from flliper.srt.expfmt.formats.int4 import DESCRIPTOR

    return DESCRIPTOR, f"config.json compressed-tensors {why}: int4 sym g128 pack-quantized, input_activations null"


register_adapter(LoadAdapter("ct-pack-quantized-int4-g128", "int4g128", _detect_ct, ("weight_packed", "weight_scale"), from_tensors))
