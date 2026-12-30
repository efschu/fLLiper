# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: load adapters of GPTQ-family int experts -- symmetric (int-sym) and with zero points (int-zp),
with or without act_order / g_idx -- and of compressed-tensors symmetric int experts other than 8 bit -> the canonical record.

* ``gptq`` -- ``quant_method: gptq`` (AutoGPTQ / GPTQModel / AutoRound auto_gptq packing): ``qweight`` int32 [K*b/32, N] packed
  along K (value i of a word at bits [i*b, ...)), ``qzeros`` int32 [K/g, N*b/32] packed along N, ``scales`` fp16 [K/g, N],
  ``g_idx`` int32 [K]. ``checkpoint_format`` ``gptq`` (v1) stores zeros MINUS ONE (the AutoGPTQ quirk), ``gptq_v2`` the zeros.
  ``sym`` -> int-sym (the zeros must be the constant 2^(b-1), checked); else int-zp. A v1 asymmetric stored zero of 2^b - 1
  means a true zero of 2^b, which no b-bit code can carry -- refused by name (AutoGPTQ itself computes those groups wrong).
  ``desc_act`` -> act_order (the record keeps ``g_idx`` as shipped; stages derive the sort permutation). bits 2 / 4 / 8 (32 is a
  multiple); 3-bit GPTQ packs across words and is refused by name.
* ``ct-int-sym`` -- compressed-tensors ``int`` symmetric (any bits but 8, which loaders/int8.py reads), group / channel, with
  ``actorder: group`` -> act_order from ``weight_g_idx``. The exact built-in case (4 bit g128, no actorder, W4A16
  pack-quantized) is formats/int4.py's and asked first by the registry. Evidence: Qwen3.8-Flash-Next-MTP-INT4-g32-albucino
  class (4 bit sym g32) is what formats/int4.py refuses and this computes.

Fremdprojekte: AutoGPTQ / GPTQModel ``QuantLinear.pack`` + v1/v2 ``zeros + 1`` convention (MIT / Apache-2.0), compressed-tensors
``pack_to_int32`` (Apache-2.0), vLLM ``gptq_marlin`` (desc_act -> ``g_idx_sort_indices``) -- semantics only.
"""

from __future__ import annotations

from typing import Optional

import torch

from flliper.srt.expfmt.loaders.ct_scheme import ct_scheme, peek_expert_tensors
from flliper.srt.expfmt.loaders.grouped_common import (make_projection, pack_bitstream, quant_config, unpack_int32_cols,
                                                        unpack_int32_rows, zp_const)
from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor
from flliper.srt.expfmt.entry import _MODULE_PARAMS
from flliper.srt.expfmt.registry import LoadAdapter, register_adapter

#: the boot's GPTQ checkpoint_format (v1 stores zeros - 1), set by detect_gptq in every process of the boot
_BOOT_V1 = {"v1": True}

__all__ = ["detect_gptq", "gptq_from_tensors", "detect_ct_int_sym", "ct_int_sym_from_tensors", "GPTQ_ADAPTERS"]


def _gptq_cfg(cfg):
    q = quant_config(cfg)
    if q is None:
        return None
    method = str(q.get("quant_method") or "").lower()
    packing = str(q.get("packing_format") or q.get("checkpoint_format") or "gptq").lower()
    if method == "gptq" or (method in ("auto-round", "intel/auto-round") and "gptq" in packing):
        return q, method, packing
    return None


def detect_gptq(model_dir, cfg, hq):
    got = _gptq_cfg(cfg)
    if got is None:
        return None
    q, method, packing = got
    bits, g = int(q.get("bits") or 0), int(q.get("group_size") or -1)
    sym, act = bool(q.get("sym", True)), bool(q.get("desc_act", False))
    if bits not in (2, 4, 8):
        raise ExpertFormatError(f"GPTQ {bits} bit: only 2 / 4 / 8 bit pack whole values into int32 words (3-bit spans words)")
    if (bits, g, sym, act) == (4, 128, True, False):
        return None   # formats/int4.py (gptq-sym-int4-g128) computes exactly this; it is asked first anyway
    hdr = peek_expert_tensors(model_dir, ("scales",))
    sd = hdr["scales"][0] if "scales" in hdr else "float16"
    d = FormatDescriptor("int-sym" if sym else "int-zp", bits, g if g > 0 else -1, sd, "gptq",
                         zp_dtype=None if sym else f"int{bits}", act_order=act)
    v = "v2" if "v2" in packing else "v1"
    _BOOT_V1["v1"] = v == "v1"
    return d, (f"config.json quant_method {method!r} packing {packing!r} ({v}): {bits} bit {'sym' if sym else 'asym'} "
               f"{'g' + str(g) if g > 0 else 'channel'}{' desc_act' if act else ''}, scales {sd}")


def gptq_from_tensors(r, name="", desc: Optional[FormatDescriptor] = None, v1: Optional[bool] = None):
    """GPTQ -> record (transposes / unpacking only). ``v1`` None = the boot's checkpoint_format (default v1)."""
    from flliper.srt.expfmt.formats.grouped import boot_descriptor

    d = desc or boot_descriptor("gptq")
    v1 = bool(_BOOT_V1.get("v1", True)) if v1 is None else bool(v1)
    b = int(d.bits)
    qw, sc = r["qweight"], r["scales"]
    if qw.dtype != torch.int32 or 32 % b:
        raise ExpertFormatError(f"{name}: qweight {qw.dtype} / {b} bit is not a whole-word GPTQ packing")
    codes = unpack_int32_rows(qw, b).t().contiguous()                     # [K, N] -> [N, K]
    n, k = int(codes.shape[0]), int(codes.shape[1])
    scales = sc.t().contiguous()                                          # [K/g, N] -> [N, K/g]
    zeros = None
    qz = r.get("qzeros")
    if qz is not None:
        z = unpack_int32_cols(qz, b)[:, :n].to(torch.int16)               # [K/g, N] stored
        if v1:
            if bool((z == (1 << b) - 1).any()) and d.number == "int-zp":
                raise ExpertFormatError(f"{name}: GPTQ v1 stored zero {2 ** b - 1} = true zero {2 ** b}: no {b}-bit code carries it")
            z = (z + 1) & ((1 << b) - 1) if d.number == "int-sym" else z + 1
        if d.number == "int-sym":
            if not bool((z == zp_const(d)).all()):
                raise ExpertFormatError(f"{name}: sym GPTQ whose zeros are not {zp_const(d)} -- the config's sym flag is wrong")
        else:
            zeros = z.to(torch.uint8).t().contiguous()                    # [N, K/g]
    elif d.number == "int-zp":
        raise ExpertFormatError(f"{name}: asymmetric GPTQ without qzeros")
    g_idx = None
    gi = r.get("g_idx")
    if d.act_order:
        if gi is None:
            raise ExpertFormatError(f"{name}: desc_act checkpoint without g_idx")
        g_idx = gi.to(torch.int32).reshape(-1)[:k]
    elif gi is not None:
        g = k if d.group_size < 0 else int(d.group_size)
        if not torch.equal(gi.to(torch.int64).reshape(-1)[:k], torch.arange(k, dtype=torch.int64) // g):
            raise ExpertFormatError(f"{name}: g_idx is not trivial but the config says desc_act false")
    return make_projection(d, pack_bitstream(codes, b), scales, zeros=zeros, g_idx=g_idx, name=name)


def detect_ct_int_sym(model_dir, cfg, hq):
    s = ct_scheme(cfg)
    if s is None or s.kind != "int" or not s.symmetric or s.bits == 8:
        return None
    if s.strategy not in ("group", "channel"):
        raise ExpertFormatError(f"compressed-tensors int sym strategy {s.strategy!r}: only group / channel are group formats")
    act = s.actorder == "group"
    if (s.bits, s.group_size, act, s.fmt, s.activations) == (4, 128, False, "pack-quantized", ""):
        from flliper.srt.expfmt.loaders.compressed_tensors import _int4g128_group

        if _int4g128_group(quant_config(cfg))[0] is not None:
            return None   # formats/int4.py claims it (asked first); a target spelling it does not match ("Linear") stays here
    if s.fmt not in ("pack-quantized", "int-quantized", "naive-quantized"):
        raise ExpertFormatError(f"compressed-tensors int sym format {s.fmt!r} is not a packing this adapter reads")
    hdr = peek_expert_tensors(model_dir, ("weight_scale",))
    sd = hdr["weight_scale"][0] if "weight_scale" in hdr else (s.scale_dtype or "bfloat16")
    d = FormatDescriptor("int-sym", s.bits, s.group_size, sd, "ct-pack-quantized" if s.fmt == "pack-quantized" else "ct-int-quantized",
                         act_order=act)
    an = f"; shipped activations {s.activations} run in bf16 (higher)" if s.activations else ""
    return d, (f"config.json compressed-tensors {s.group_name}: int {s.bits} bit symmetric {s.strategy} "
               f"{'g' + str(s.group_size) if s.group_size > 0 else 'channel'} {s.fmt}{' actorder=group' if act else ''}, "
               f"scales {sd}{an}")


def ct_int_sym_from_tensors(r, name="", desc: Optional[FormatDescriptor] = None):
    """compressed-tensors int sym -> record: ``weight_packed`` int32 [N, K*b/32] (q + 2^(b-1), sequential) or ``weight`` int8 [N, K]
    signed (+ 2^(b-1)), ``weight_scale`` [N, K/g] (channel: [N, 1]), ``weight_g_idx`` [K] under actorder=group."""
    from flliper.srt.expfmt.formats.grouped import boot_descriptor

    d = desc or boot_descriptor("int-sym")
    b = int(d.bits)
    if "weight_packed" in r:
        codes = unpack_int32_cols(r["weight_packed"], b)
    elif "weight" in r and r["weight"].dtype == torch.int8:
        codes = (r["weight"].to(torch.int16) + zp_const(d)).to(torch.uint8)
    else:
        raise ExpertFormatError(f"{name}: no weight_packed / int8 weight")
    shape = r.get("weight_shape")
    if shape is not None:
        codes = codes[:, : int(shape.reshape(-1)[1])]
    sc = r["weight_scale"]
    if sc.dim() == 1:
        sc = sc.unsqueeze(1)
    gi = r.get("weight_g_idx") if d.act_order else None
    if d.act_order and gi is None:
        raise ExpertFormatError(f"{name}: actorder=group checkpoint without weight_g_idx")
    return make_projection(d, pack_bitstream(codes.contiguous(), b), sc.contiguous(), g_idx=gi, name=name)


GPTQ_ADAPTERS = (
    LoadAdapter("gptq", "grouped", detect_gptq, ("scales", "qweight", "qzeros", "g_idx"), gptq_from_tensors),
    LoadAdapter("ct-int-sym", "grouped", detect_ct_int_sym, ("weight_scale", "weight_packed", "weight", "weight_g_idx",
                                                              "weight_shape"), ct_int_sym_from_tensors),
)
for _ad in GPTQ_ADAPTERS:
    register_adapter(_ad, replace=True)

# formhp-fmtinv-1031 (Form B is one generic path): the names of the tier module's arena AFTER its quant method's Marlin
# repack, per adapter. Without an entry the grouped entry's default (``w13_weight`` ... = the FP8 / ModelOpt convention) applied and
# ``marlin_block_from_layer`` refused the module by name ("the tier module carries no Marlin arena") at the first Form B boot of every
# GPTQ checkpoint beyond sym g128 (act_order, 8 bit, other groups) and of every compressed-tensors int symmetric checkpoint beyond int4
# g128 (int8 W8A16, g32, act_order). The act_order index tensors (``w13_weight_g_idx`` of the compressed-tensors module,
# ``w13_g_idx`` of the GPTQ one, ``w13_g_idx_sort_indices`` of both) are read by ``_GroupedOps.marlin_block_from_layer``.
#   gptq        GPTQMarlinMoEMethod                          w13_qweight / w13_scales          (sym 4 / 8 bit, any group, desc_act)
#   ct-int-sym  CompressedTensorsWNA16MoEMethod              w13_weight_packed / w13_weight_scale
GPTQ_FAMILY_PARAMS = (("w13", "w13_qweight"), ("w2", "w2_qweight"), ("s13", "w13_scales"), ("s2", "w2_scales"))
CT_INT_SYM_PARAMS = (("w13", "w13_weight_packed"), ("w2", "w2_weight_packed"), ("s13", "w13_weight_scale"),
                     ("s2", "w2_weight_scale"))
_MODULE_PARAMS["gptq"] = GPTQ_FAMILY_PARAMS
_MODULE_PARAMS["ct-int-sym"] = CT_INT_SYM_PARAMS
