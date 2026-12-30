# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030: load adapter of GPTQ (and AutoRound with auto_gptq packing) INT4 symmetric g128 experts without act_order:
``qweight`` int32 [K/8, N] packed along K -> the same canonical codes as compressed-tensors, ``scales`` fp16 [K/128, N] ->
[N, K/128]; ``qzeros`` must be the symmetric constant, ``g_idx`` trivial (else another descriptor, refused by name). The tier
module of a GPTQ checkpoint names its Marlin arena ``w13_qweight`` / ``w13_scales`` (GPTQ_PARAMS). Fremdprojekte: GPTQModel /
AutoGPTQ checkpoint layout (MIT / Apache-2.0), AutoRound ``packing_format`` -- the layout, no code."""

from __future__ import annotations

from typing import Mapping

from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor
from flliper.srt.expfmt.entry import _MODULE_PARAMS
from flliper.srt.expfmt.loaders.compressed_tensors import _check_g128
from flliper.srt.expfmt.record import Projection
from flliper.srt.expfmt.registry import LoadAdapter, register_adapter

GPTQ_PARAMS = (("w13", "w13_qweight"), ("w2", "w2_qweight"), ("s13", "w13_scales"), ("s2", "w2_scales"))


def from_tensors(r, name=""):
    """GPTQ (sym, no act_order): ``qweight`` int32 [K/8, N] packed along K (value 8m+i at bits 4i) -> the same codes as CT
    (``qweight.T`` viewed as bytes; the stored q already carries the +8 offset of a symmetric 4-bit code), ``scales`` fp16
    [K/128, N] -> [N, K/128]. ``qzeros`` must be the symmetric constant (packed 7 = v1's zero-1 quirk, or 8 = v2); ``g_idx`` must
    be the trivial i // 128 -- anything else is another descriptor (int-zp / act_order) and refused here by name."""
    import torch

    qw, sc = r["qweight"], r["scales"]
    if qw.dtype != torch.int32 or qw.dim() != 2:
        raise ExpertFormatError(f"{name}: qweight {qw.dtype} {tuple(qw.shape)} is not int32 [K/8, N]")
    w = qw.t().contiguous().view(torch.uint8).reshape(qw.shape[1], qw.shape[0] * 4)
    s = sc.t().contiguous()
    _check_g128(w, s, name)
    qz = r.get("qzeros")
    if qz is not None:
        nib = torch.stack([(qz >> (4 * i)) & 0xF for i in range(8)], -1).reshape(-1)
        if not (bool((nib == 7).all()) or bool((nib == 8).all())):
            raise ExpertFormatError(f"{name}: qzeros are not the symmetric constant -- an int-zp checkpoint (another entry)")
    gi = r.get("g_idx")
    if gi is not None:
        want = torch.arange(int(gi.numel()), dtype=torch.int64) // 128
        if not torch.equal(gi.to(torch.int64).reshape(-1), want):
            raise ExpertFormatError(f"{name}: g_idx is not trivial (act_order) -- another descriptor, refused here")
    return Projection(w, s, 1.0)


def _detect_gptq(model_dir, cfg, hq):
    """GPTQ / AutoRound(auto_gptq packing) sym 4-bit g128 without act_order."""
    q = cfg.get("quantization_config") if isinstance(cfg, Mapping) else None
    if not isinstance(q, Mapping) and isinstance(cfg, Mapping) and isinstance(cfg.get("text_config"), Mapping):
        q = cfg["text_config"].get("quantization_config")
    if not isinstance(q, Mapping):
        return None
    method = str(q.get("quant_method") or "").lower()
    packing = str(q.get("packing_format") or q.get("checkpoint_format") or "gptq").lower()
    if method not in ("gptq", "auto-round", "intel/auto-round") or ("gptq" not in packing and method != "gptq"):
        return None
    if int(q.get("bits") or 0) != 4 or int(q.get("group_size") or 0) != 128 or not bool(q.get("sym", True)):
        return None
    if bool(q.get("desc_act", False)):
        return None
    return (FormatDescriptor("int-sym", 4, 128, "float16", "gptq"),
            f"config.json quant_method {method!r} packing {packing!r}: 4 bit sym g128, desc_act false")


register_adapter(LoadAdapter("gptq-sym-int4-g128", "int4g128", _detect_gptq, ("qweight", "scales", "qzeros", "g_idx"), from_tensors))
_MODULE_PARAMS["gptq-sym-int4-g128"] = GPTQ_PARAMS
