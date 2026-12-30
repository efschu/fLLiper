# SPDX-License-Identifier: Apache-2.0
"""formhp-ctnv-1031: load adapter of compressed-tensors NVFP4 experts (``nvfp4-pack-quantized``: llm-compressor NVFP4 / NVFP4A16, RedHatAI /
unsloth exports) -> the SAME canonical record as the ModelOpt NVFP4 export (``loaders/modelopt.py``), so every stage downstream (arena, swap
codec, movers, CPU rows, cold ring, zero-copy, store, plan bytes) is the one the line's measured format already runs.

The rule (31.10.2026): Form B is ONE
generic path, only the weights differ; a stage that refuses a format is a defect; weights are computed as the checkpoint ships them, never
requantised. Until this adapter the detection refused every compressed-tensors NVFP4 export by name (``expfmt.detect_from_config``: "compressed-
tensors checkpoint without a Form B expert format").

The two exports, tensor by tensor (read off the real headers, 31.10.2026: ModelOpt ``Qwen3.8-Flash-Next-NVFP4-nvidia`` and compressed-tensors
``RedHatAI/Qwen3-30B-A3B-NVFP4``; the library's own converter ``compressed_tensors.entrypoints.convert.converters.modelopt_nvfp4`` is the
authority for the one real difference):

    ModelOpt                          compressed-tensors                      record (Projection)
    weight          U8  [N, K/2]      weight_packed       U8  [N, K/2]        codes   (the same bytes: value 2j in the low nibble)
    weight_scale    E4M3 [N, K/16]    weight_scale        E4M3 [N, K/16]      scales  (the same bytes)
    weight_scale_2  F32 []            weight_global_scale F32 [1]             factor  = weight_scale_2  |  1 / weight_global_scale
    input_scale     F32 []            input_global_scale  F32 [1] (W4A4 only) dropped (the experts run W4A16, bf16 activations)

``weight_global_scale`` is stored in the QUANTISE direction (448 * 6 / amax, ~1e4 in the real export: 12928.0 / 7264.0), ModelOpt's
``weight_scale_2`` in the DEQUANT direction (amax / (448 * 6), ~6e-5 in the real export). The converter writes
``weight_global_scale = 1 / weight_scale_2`` (an fp32 reciprocal), vLLM's ``CompressedTensorsW4A4Nvfp4MoE`` reads ``w13_weight_scale_2 = 1 /
w13_weight_global_scale``: this adapter takes the same fp32 reciprocal, ONCE, at load. That is a convention (the factor the record carries is the
number the kernel multiplies by), not a requantisation: codes and block scales are the shipped bytes, no value is re-rounded to another grid. The
reciprocal is rounded to fp32 once (as ``torch.reciprocal`` does, the same as the converter / vLLM); dividing by the global scale instead differs
from multiplying by it by at most 1 ulp of fp32 per weight (the test measures it against compressed-tensors' own ``dequantize_nvfp4``).

Notaus ``FLLIPER_FORMHP_CT_NVFP4=0`` (default ON): the adapter does not detect, the old refusal returns (``environ.py``).

Fremdprojekte: compressed-tensors ``NVFP4PackedCompressor`` / ``ModelOptNvfp4Converter`` (neuralmagic / vLLM project, Apache-2.0; installed 0.17.0) --
tensor names, nibble order and the scale direction, no code; vLLM ``CompressedTensorsW4A4Nvfp4MoE`` (Apache-2.0, in this tree) -- the inversion.
"""

from __future__ import annotations

from typing import Optional

import torch

from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor, FormatStageRefused
from flliper.srt.expfmt.entry import _MODULE_PARAMS
from flliper.srt.expfmt.loaders.ct_scheme import ct_scheme, peek_expert_tensors
from flliper.srt.expfmt.loaders.grouped_common import make_projection
from flliper.srt.expfmt.registry import LoadAdapter, register_adapter

__all__ = ["CT_NVFP4_DESC", "CT_NVFP4_PARAMS", "CT_NVFP4_ADAPTER", "ct_nvfp4_wanted", "detect_ct_nvfp4", "ct_nvfp4_from_tensors", "invert_global_scale"]

#: the ModelOpt NVFP4 axes (formats/nvfp4.py DESCRIPTOR) with the compressed-tensors packing: the NVFP4 entry computes every descriptor that differs
#: from its own only in the PACKING (entry._entry_accepts) -- the adapter has already normalised codes / scales / factor into the canonical record
CT_NVFP4_DESC = FormatDescriptor("fp4-e2m1", 4, 16, "float8_e4m3fn", "ct-pack-quantized", second_scale="global", second_scale_dtype="float32")


def ct_nvfp4_wanted() -> bool:
    """``FLLIPER_FORMHP_CT_NVFP4`` (default ON; Notaus 0)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_CT_NVFP4.get())


def invert_global_scale(g: torch.Tensor, name: str = "") -> torch.Tensor:
    """fp32 reciprocal of a compressed-tensors ``weight_global_scale`` (any shape) = the ModelOpt ``weight_scale_2`` convention. The ONE definition
    (adapter and tier-module scheme call it): ``torch.reciprocal`` in fp32, as ``ModelOptNvfp4Converter`` and vLLM do. Non-positive / non-finite
    values cannot be inverted into a factor: refused by name."""
    g32 = g.detach().to(torch.float32)
    if not bool(torch.isfinite(g32).all()) or not bool((g32 > 0).all()):
        raise FormatStageRefused(f"{name or 'nvfp4'}: weight_global_scale {g32.flatten()[:4].tolist()} is not finite and > 0 -- it cannot be inverted "
                                 "into the dequant factor (refused at load)")
    return torch.reciprocal(g32)


def detect_ct_nvfp4(model_dir, cfg, hq):
    if not ct_nvfp4_wanted():
        return None
    try:
        s = ct_scheme(cfg)
    except FormatStageRefused:
        return None   # a dynamic-weight config is the other adapters' refusal, with their message, as before
    if s is None or s.kind != "float" or s.bits != 4 or s.group_size != 16:
        return None
    if s.fmt != "nvfp4-pack-quantized" or s.strategy != "tensor_group" or not s.symmetric:
        return None   # MXFP4 (group 32, e8m0) is loaders/mxfp4.py's; asymmetric fp4 does not exist
    hdr = peek_expert_tensors(model_dir, ("weight_packed", "weight_scale", "weight_global_scale"))
    if hdr:
        want = {"weight_packed": "uint8", "weight_scale": "float8_e4m3fn", "weight_global_scale": "float32"}
        bad = [f"{k} {hdr[k][0]}" for k in want if k in hdr and hdr[k][0] != want[k]]
        if bad:
            raise ExpertFormatError(f"compressed-tensors NVFP4 {s.group_name}: the shipped tensors are not the nvfp4-pack-quantized forms "
                                    f"({', '.join(bad)}; expected {want})")
    an = f"; shipped activations {s.activations} run in bf16 (higher)" if s.activations else ""
    return CT_NVFP4_DESC, (f"config.json compressed-tensors {s.group_name}: nvfp4-pack-quantized e2m1 g16 e4m3 + weight_global_scale "
                           f"(quantise direction, inverted once in fp32 = ModelOpt weight_scale_2){an}")


def ct_nvfp4_from_tensors(r, name="", desc: Optional[FormatDescriptor] = None):
    """One projection: ``weight_packed`` / ``weight_scale`` as shipped, ``factor = 1 / weight_global_scale`` (fp32)."""
    w, s, g = r.get("weight_packed"), r.get("weight_scale"), r.get("weight_global_scale")
    if w is None or s is None or g is None:
        raise ExpertFormatError(f"{name}: nvfp4-pack-quantized needs weight_packed + weight_scale + weight_global_scale "
                                f"(got {sorted(k for k, v in r.items() if v is not None)})")
    if w.dtype != torch.uint8 or w.dim() != 2:
        raise ExpertFormatError(f"{name}: weight_packed {w.dtype} {tuple(w.shape)} is not uint8 [N, K/2]")
    if s.dtype == torch.uint8:
        s = s.view(torch.float8_e4m3fn)
    if s.dtype != torch.float8_e4m3fn:
        raise ExpertFormatError(f"{name}: weight_scale {s.dtype} is not float8_e4m3fn")
    if int(g.numel()) != 1:
        raise ExpertFormatError(f"{name}: weight_global_scale has {int(g.numel())} values, a projection carries one")
    factor = float(invert_global_scale(g.reshape(-1)[0], name))
    return make_projection(desc or CT_NVFP4_DESC, w, s, factor=factor, name=name)


CT_NVFP4_ADAPTER = LoadAdapter("ct-nvfp4", "nvfp4", detect_ct_nvfp4, ("weight_packed", "weight_scale", "weight_global_scale"), ct_nvfp4_from_tensors)
register_adapter(CT_NVFP4_ADAPTER, replace=True)

# the names of the tier module's arena after CompressedTensorsW4A16Nvfp4MoE's repack: the compressed-tensors names for the four big fields (int32 Marlin
# words under ``w13_weight_packed`` / ``w2_weight_packed``, e4m3 Marlin scales under ``w13_weight_scale`` / ``w2_weight_scale`` -- the ``ct-int-sym`` /
# ``ct-mxfp4`` convention) and the ModelOpt names for the two global scales (the repack leaves the Marlin-processed ``weight_scale_2`` = 1 /
# ``weight_global_scale`` under ``w13_weight_scale_2`` / ``w2_weight_scale_2``, ``[E, 1]``: the swap's reserved global-scale rows)
CT_NVFP4_PARAMS = (("w13", "w13_weight_packed"), ("w2", "w2_weight_packed"), ("s13", "w13_weight_scale"), ("s2", "w2_weight_scale"),
                   ("gs13", "w13_weight_scale_2"), ("gs2", "w2_weight_scale_2"))
_MODULE_PARAMS["ct-nvfp4"] = CT_NVFP4_PARAMS
