# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: what the group-format adapters read off a checkpoint WITHOUT loading a tensor -- the routed experts'
compressed-tensors scheme (config.json) and one expert's tensor dtypes / shapes (the safetensors JSON header).

A compressed-tensors checkpoint is routed to exactly one adapter by its axes (never by the exporter's name):
    int, asymmetric (any bits)            -> loaders/awq.py   ("ct-int-zp")     (llm-compressor AWQ / GPTQ asym, AutoRound asym)
    int, symmetric, 8 bit                 -> loaders/int8.py  ("ct-int8-sym")
    int, symmetric, other bits            -> loaders/gptq_family.py  ("ct-int-sym")    (incl. actorder=group); the exact built-in case
                                             (4 bit g128 pack-quantized, no actorder, W4A16) stays with formats/int4.py, which
                                             the registry asks first
    float 8 bit                           -> loaders/fp8.py   ("ct-fp8")
    float 4 bit, group 32, e8m0 scales    -> loaders/mxfp4.py ("ct-mxfp4")
    float 4 bit, tensor_group 16, e4m3 + global scale (nvfp4-pack-quantized)
                                          -> loaders/ct_nvfp4.py ("ct-nvfp4", onto the ModelOpt NVFP4 entry; formhp-ctnv-1031)
Activation quantisation in the config (W8A8 / W4A8 dynamic) does not change the weights: Form B keeps activations in bf16,
which is the shipped precision or higher -- the evidence names it.

Fremdprojekte: compressed-tensors ``QuantizationArgs`` / ``CompressionFormat`` names (neuralmagic, Apache-2.0); the safetensors
header layout (8-byte little-endian length + JSON, huggingface, Apache-2.0) -- read with the stdlib, no tensor load.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

from flliper.srt.expfmt.loaders.grouped_common import expert_group, quant_config

__all__ = ["CtScheme", "ct_scheme", "peek_expert_tensors", "header_dtype_name"]


@dataclass(frozen=True)
class CtScheme:
    kind: str            # "int" | "float"
    bits: int
    symmetric: bool
    strategy: str        # group | channel | tensor | block
    group_size: int      # -1 = channel
    block: Optional[Tuple[int, int]]   # (rows, cols) for strategy block
    actorder: Optional[str]
    fmt: str             # pack-quantized | int-quantized | naive-quantized | float-quantized | mxfp4-pack-quantized | ...
    zp_dtype: Optional[str]
    scale_dtype: Optional[str]
    activations: str     # "" (W*A16) or the shipped activation scheme Form B runs in bf16 instead
    group_name: str


def ct_scheme(cfg: Optional[Mapping[str, Any]]) -> Optional[CtScheme]:
    """The routed experts' compressed-tensors weight scheme, or None (not compressed-tensors / no group covers the experts)."""
    q = quant_config(cfg)
    if q is None or str(q.get("quant_method") or "") != "compressed-tensors":
        return None
    g, gname = expert_group(q)
    if g is None:
        return None
    w = g.get("weights") or {}
    if bool(w.get("dynamic", False)):
        from flliper.srt.expfmt.descriptor import FormatStageRefused

        raise FormatStageRefused(f"compressed-tensors {gname}: dynamic WEIGHT quantisation stores no quantised weights to compute")
    strategy = str(w.get("strategy") or "tensor")
    # formhp-ctnv-1031: ``tensor_group`` (compressed-tensors NVFP4: g16 block scales + ONE global scale per tensor) has its group size like ``group``
    gs = int(w.get("group_size") or 0) if strategy in ("group", "tensor_group") else -1
    blk = w.get("block_structure")
    block = (int(blk[0]), int(blk[1])) if strategy == "block" and blk else None
    act = g.get("input_activations")
    an = ""
    if isinstance(act, Mapping):
        an = f"{act.get('type', '?')}{act.get('num_bits', '?')} {act.get('strategy', '?')}" + \
             (" dynamic" if act.get("dynamic") else "")
    zpd = w.get("zp_dtype")
    sd = w.get("scale_dtype")
    return CtScheme(kind=str(w.get("type") or "int"), bits=int(w.get("num_bits") or 0), symmetric=bool(w.get("symmetric", True)),
                    strategy=strategy, group_size=gs, block=block, actorder=(None if w.get("actorder") in (None, False)
                                                                             else str(w.get("actorder"))),
                    fmt=str(g.get("format") or q.get("format") or ""), zp_dtype=None if zpd is None else str(zpd),
                    scale_dtype=None if sd is None else str(sd).replace("torch.", ""), activations=an, group_name=gname)


_ST_DTYPES = {"F16": "float16", "BF16": "bfloat16", "F32": "float32", "F64": "float64", "I8": "int8", "U8": "uint8", "I16": "int16",
              "I32": "int32", "I64": "int64", "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2", "F8_E8M0": "float8_e8m0fnu",
              "BOOL": "bool"}


def header_dtype_name(st_dtype: str) -> str:
    return _ST_DTYPES.get(st_dtype, st_dtype.lower())


def _header(path: str) -> Dict[str, Any]:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n))


def peek_expert_tensors(model_dir: Optional[str], marker_suffixes: Tuple[str, ...], layer: int = 0,
                        expert: int = 0) -> Dict[str, Tuple[str, Tuple[int, ...]]]:
    """``{suffix: (torch dtype name, shape)}`` of the gate_proj of (layer, expert) from the safetensors headers (no tensor is
    read); {} when ``model_dir`` is None / has no index / the expert is not there."""
    if not model_dir:
        return {}
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    try:
        if os.path.exists(idx):
            with open(idx) as fh:
                wm = json.load(fh)["weight_map"]
        else:
            single = os.path.join(model_dir, "model.safetensors")
            wm = {k: "model.safetensors" for k in _header(single) if k != "__metadata__"}
    except (OSError, ValueError, KeyError):
        return {}
    out: Dict[str, Tuple[str, Tuple[int, ...]]] = {}
    for base in (f"model.language_model.layers.{layer}.mlp.experts.{expert}.gate_proj",
                 f"model.layers.{layer}.mlp.experts.{expert}.gate_proj",
                 f"language_model.model.layers.{layer}.mlp.experts.{expert}.gate_proj"):
        keys = [f"{base}.{s}" for s in marker_suffixes if f"{base}.{s}" in wm]
        if not keys:
            continue
        cache: Dict[str, Dict[str, Any]] = {}
        for k in keys:
            f = wm[k]
            if f not in cache:
                try:
                    cache[f] = _header(os.path.join(model_dir, f))
                except (OSError, ValueError):
                    return {}
            meta = cache[f].get(k)
            if meta:
                out[k[len(base) + 1:]] = (header_dtype_name(str(meta["dtype"])), tuple(int(x) for x in meta["shape"]))
        return out
    return {}
