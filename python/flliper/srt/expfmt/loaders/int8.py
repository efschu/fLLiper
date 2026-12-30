# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: load adapter of compressed-tensors SYMMETRIC int8 experts (W8A16, and W8A8 checkpoints whose
activations Form B keeps in bf16) -> the canonical group record.

``int`` 8 bit ``symmetric`` ``channel`` (scale [N, 1]) or ``group`` (scale [N, K/g]); ``pack-quantized`` ships ``weight_packed``
int32 [N, K/4] (q + 128, value i at bits [8i, ...)), ``int-quantized`` / ``naive-quantized`` ship ``weight`` int8 [N, K] signed --
both become codes q + 128 (a byte per value; the difference to the constant zero 128 is q exactly). GPTQ 8-bit checkpoints are
read by loaders/gptq_family.py, asymmetric int8 by loaders/awq.py (int-zp) -- the same record, other conventions.

Fremdprojekte: compressed-tensors ``QuantizationArgs`` / ``pack_to_int32`` (Apache-2.0), vLLM ``CompressedTensorsWNA16``
8-bit Marlin path (``uint8b128``) -- semantics only.
"""

from __future__ import annotations

from typing import Optional

from flliper.srt.expfmt.loaders.ct_scheme import ct_scheme, peek_expert_tensors
from flliper.srt.expfmt.entry import _MODULE_PARAMS
from flliper.srt.expfmt.loaders.gptq_family import CT_INT_SYM_PARAMS, ct_int_sym_from_tensors
from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor
from flliper.srt.expfmt.registry import LoadAdapter, register_adapter

__all__ = ["detect_ct_int8_sym", "ct_int8_from_tensors", "INT8_ADAPTER"]


def detect_ct_int8_sym(model_dir, cfg, hq):
    s = ct_scheme(cfg)
    if s is None or s.kind != "int" or not s.symmetric or s.bits != 8:
        return None
    if s.strategy not in ("group", "channel"):
        raise ExpertFormatError(f"compressed-tensors int8 strategy {s.strategy!r}: only channel / group are group formats")
    if s.fmt not in ("pack-quantized", "int-quantized", "naive-quantized"):
        raise ExpertFormatError(f"compressed-tensors int8 format {s.fmt!r} is not a packing this adapter reads")
    hdr = peek_expert_tensors(model_dir, ("weight_scale",))
    sd = hdr["weight_scale"][0] if "weight_scale" in hdr else (s.scale_dtype or "bfloat16")
    act = s.actorder == "group"
    d = FormatDescriptor("int-sym", 8, s.group_size, sd, "ct-pack-quantized" if s.fmt == "pack-quantized" else "ct-int-quantized",
                         act_order=act)
    an = f"; shipped activations {s.activations} run in bf16 (higher)" if s.activations else ""
    return d, (f"config.json compressed-tensors {s.group_name}: int8 symmetric {s.strategy} "
               f"{'g' + str(s.group_size) if s.group_size > 0 else 'channel'} {s.fmt}, scales {sd}{an}")


def ct_int8_from_tensors(r, name="", desc: Optional[FormatDescriptor] = None):
    return ct_int_sym_from_tensors(r, name, desc)


INT8_ADAPTER = LoadAdapter("ct-int8-sym", "grouped", detect_ct_int8_sym, ("weight_scale", "weight_packed", "weight", "weight_g_idx",
                                                                          "weight_shape"), ct_int8_from_tensors)
register_adapter(INT8_ADAPTER, replace=True)

# formhp-fmtinv-1031: the tier module of a compressed-tensors int8 checkpoint is CompressedTensorsWNA16MoEMethod's (8-bit pack-quantized): the
# arena carries its names, like the int symmetric adapter's (loaders/gptq_family.py CT_INT_SYM_PARAMS)
_MODULE_PARAMS["ct-int8-sym"] = CT_INT_SYM_PARAMS
