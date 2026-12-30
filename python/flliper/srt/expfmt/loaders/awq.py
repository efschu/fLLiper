# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: load adapters of ASYMMETRIC int experts (int-zp: value = (q - z) * s) -> the canonical group record.

Two checkpoint conventions, one record (loaders/grouped_common.py):

* ``ct-int-zp`` -- compressed-tensors ``pack-quantized`` / ``int-quantized`` with ``symmetric: false`` (llm-compressor AWQ / GPTQ
  asym, AutoRound asym). Evidence (cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4, config + safetensors header, read 30.10.): group_0
  ``int`` 4 bit ``group`` 32 ``symmetric false`` ``zp_dtype torch.int8``, experts ``weight_packed`` I32 [N, K/8],
  ``weight_scale`` BF16 [N, K/32], ``weight_zero_point`` I32 [N/8, K/32]. compressed-tensors quantises into the SIGNED range
  and packs ``q + 2^(b-1)`` sequentially (value i of a word at bits [i*b, ...)), the codes along K (dim 1), the zero points
  along N (dim 0) -- both get the same offset, so the unsigned codes / zeros differ exactly by q - z. ``int-quantized`` ships
  signed int8 tensors unpacked; the adapter adds the same offset (a re-lay, the difference q - z is untouched).
* ``awq`` -- AutoAWQ GEMM (``quant_method: awq``, ``zero_point: true``): ``qweight`` int32 [K, N/8] and ``qzeros`` int32
  [K/g, N/8] packed along N in the AWQ nibble order (nibble i holds column 8m + [0, 2, 4, 6, 1, 3, 5, 7][i]), ``scales`` fp16
  [K/g, N]; codes / zeros unsigned [0, 15].

NOTE (found 30.10. while building this): Form A's ``CompressedTensorsWNA16MoEMethod._repack_to_marlin`` converts compressed-
tensors zero points with ``moe_awq_to_marlin_zero_points`` -- it UNDOES the AWQ interleave on zero points that were never
interleaved (compressed-tensors packs sequentially). vLLM upstream uses ``moe_packed_to_marlin_zero_points`` for exactly this
(``fused_moe/oracle/int_wna16.py``). This adapter's record and kernel_impl/marlin_grouped.py are correct by construction; the
Form A path is fixed in the same branch (test_formhp_expfmt_more_marlin_1030.py pins both).

Fremdprojekte: compressed-tensors ``pack_to_int32`` / ``QuantizationArgs`` (Apache-2.0), AutoAWQ ``WQLinear_GEMM.from_linear``
packing + ``AWQ_ORDER`` (MIT), vLLM ``awq_marlin`` / ``moe_packed_to_marlin_zero_points`` (Apache-2.0) -- semantics only.
"""

from __future__ import annotations

from typing import Optional

import torch

from flliper.srt.expfmt.loaders.ct_scheme import ct_scheme, peek_expert_tensors
from flliper.srt.expfmt.loaders.grouped_common import (make_projection, pack_bitstream, quant_config, unpack_int32_cols,
                                                        unpack_int32_rows)
from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor
from flliper.srt.expfmt.entry import _MODULE_PARAMS
from flliper.srt.expfmt.registry import LoadAdapter, register_adapter

__all__ = ["AWQ_ORDER", "detect_ct_int_zp", "detect_awq", "ct_int_zp_from_tensors", "awq_from_tensors", "AWQ_ADAPTERS"]

#: AutoAWQ GEMM pack order: nibble i of a word holds column 8m + AWQ_ORDER[i]
AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)


def _ct_desc(model_dir, cfg) -> Optional[FormatDescriptor]:
    s = ct_scheme(cfg)
    if s is None or s.kind != "int" or s.symmetric:
        return None
    if s.strategy not in ("group", "channel"):
        raise ExpertFormatError(f"compressed-tensors int asym strategy {s.strategy!r}: only group / channel are group formats")
    if s.actorder == "group":
        raise ExpertFormatError("compressed-tensors int asym with actorder=group: no exporter ships it and no kernel computes "
                                "zero points under act_order -- refused by name")
    if s.fmt not in ("pack-quantized", "int-quantized", "naive-quantized"):
        raise ExpertFormatError(f"compressed-tensors int asym format {s.fmt!r} is not a packing this adapter reads")
    hdr = peek_expert_tensors(model_dir, ("weight_scale",))
    sd = hdr["weight_scale"][0] if "weight_scale" in hdr else (s.scale_dtype or "bfloat16")
    packing = "ct-pack-quantized" if s.fmt == "pack-quantized" else "ct-int-quantized"
    zpd = f"int{s.bits}" if s.fmt == "pack-quantized" else "int8"
    return FormatDescriptor("int-zp", s.bits, s.group_size, sd, packing, zp_dtype=zpd)


def detect_ct_int_zp(model_dir, cfg, hq):
    d = _ct_desc(model_dir, cfg)
    if d is None:
        return None
    s = ct_scheme(cfg)
    act = f"; shipped activations {s.activations} run in bf16 (higher)" if s.activations else ""
    return d, (f"config.json compressed-tensors {s.group_name}: int {s.bits} bit asymmetric {s.strategy} "
               f"{'g' + str(s.group_size) if s.group_size > 0 else 'channel'} {s.fmt}, zp {s.zp_dtype}, scales {d.scale_dtype}{act}")


def ct_int_zp_from_tensors(r, name="", desc: Optional[FormatDescriptor] = None):
    """compressed-tensors int asym -> record. ``weight_packed`` int32 [N, K*b/32] (or ``weight`` int8 [N, K] signed) + ``weight_scale``
    [N, K/g] + ``weight_zero_point`` int32 [N*b/32, K/g] packed along N (or int8 [N, K/g] signed)."""
    from flliper.srt.expfmt.formats.grouped import boot_descriptor

    d = desc or boot_descriptor("int-zp")
    b = int(d.bits)
    if "weight_packed" in r:
        codes = unpack_int32_cols(r["weight_packed"], b)                          # [N, K] unsigned (q + 2^(b-1))
    elif "weight" in r and r["weight"].dtype == torch.int8:
        codes = (r["weight"].to(torch.int16) + (1 << (b - 1))).to(torch.uint8)    # signed -> the same unsigned offset
    else:
        raise ExpertFormatError(f"{name}: no weight_packed / int8 weight")
    zp = r.get("weight_zero_point")
    if zp is None:
        raise ExpertFormatError(f"{name}: asymmetric checkpoint without weight_zero_point")
    n = int(codes.shape[0])
    if zp.dtype == torch.int32:
        zeros = unpack_int32_rows(zp, b)[:n]                                      # packed along N
    elif zp.dtype == torch.int8:
        zeros = (zp.to(torch.int16) + (1 << (b - 1))).to(torch.uint8)
    else:
        raise ExpertFormatError(f"{name}: weight_zero_point {zp.dtype} is neither packed int32 nor int8")
    sc = r["weight_scale"]
    if sc.dim() == 1:
        sc = sc.unsqueeze(1)
    return make_projection(d, pack_bitstream(codes, b), sc.contiguous(), zeros=zeros.contiguous(), name=name)


def detect_awq(model_dir, cfg, hq):
    q = quant_config(cfg)
    if q is None or str(q.get("quant_method") or "").lower() != "awq":
        return None
    bits, g = int(q.get("bits") or q.get("w_bit") or 4), int(q.get("group_size") or q.get("q_group_size") or 128)
    version = str(q.get("version") or "gemm").lower()
    if bits != 4 or version != "gemm":
        raise ExpertFormatError(f"AWQ bits {bits} version {version!r}: only the 4-bit GEMM packing (qweight [K, N/8]) is read")
    zp = bool(q.get("zero_point", True))
    if not zp:
        raise ExpertFormatError("AWQ without zero_point: no AutoAWQ GEMM export ships that")
    d = FormatDescriptor("int-zp", 4, g if g > 0 else -1, "float16", "awq", zp_dtype="int4")
    return d, f"config.json quant_method awq version gemm: int4 asymmetric g{g}, AWQ nibble order, fp16 scales"


def _awq_unpack(packed: torch.Tensor) -> torch.Tensor:
    """int32 [A, N/8] in the AWQ nibble order -> uint8 [A, N]."""
    seq = unpack_int32_cols(packed, 4)                                            # nibble i of word m at column 8m + i
    a, n = seq.shape
    inv = torch.empty(8, dtype=torch.int64)
    inv[torch.tensor(AWQ_ORDER)] = torch.arange(8)                                # column j <- nibble inv[j]
    return seq.reshape(a, n // 8, 8)[:, :, inv].reshape(a, n).contiguous()


def awq_from_tensors(r, name="", desc: Optional[FormatDescriptor] = None):
    """AutoAWQ GEMM -> record: ``qweight`` [K, N/8] -> codes [N, K]; ``qzeros`` [K/g, N/8] -> zeros [N, K/g]; ``scales`` [K/g, N]
    -> [N, K/g] (transposes only)."""
    from flliper.srt.expfmt.formats.grouped import boot_descriptor

    d = desc or boot_descriptor("int-zp")
    qw, qz, sc = r["qweight"], r["qzeros"], r["scales"]
    if qw.dtype != torch.int32 or qz.dtype != torch.int32:
        raise ExpertFormatError(f"{name}: qweight / qzeros must be int32 (AutoAWQ GEMM)")
    codes = _awq_unpack(qw).t().contiguous()                                      # [N, K]
    zeros = _awq_unpack(qz).t().contiguous()                                      # [N, K/g]
    return make_projection(d, pack_bitstream(codes, 4), sc.t().contiguous(), zeros=zeros, name=name)


AWQ_ADAPTERS = (
    LoadAdapter("ct-int-zp", "grouped", detect_ct_int_zp, ("weight_scale", "weight_packed", "weight", "weight_zero_point"),
                ct_int_zp_from_tensors),
    LoadAdapter("awq-gemm", "grouped", detect_awq, ("qweight", "qzeros", "scales"), awq_from_tensors),
)
for _ad in AWQ_ADAPTERS:
    register_adapter(_ad, replace=True)

# formhp-awqint4-boot-1031: the names of the tier module's arena AFTER its quant method's Marlin repack. The group entry's default
# (``w13_weight`` ...) is the FP8 / ModelOpt convention; both asymmetric quant methods keep their own names through the repack:
#   ct-int-zp   CompressedTensorsWNA16MoEMethod  w13_weight_packed / w13_weight_scale / w13_weight_zero_point  (cyankiwi AWQ)
#   awq-gemm    AWQMoEScheme (awq_marlin)        w13_qweight / w13_scales / w13_qzeros
# Without these the arena of layer 0 raised FormatStageRefused in construct_rank (MarlinArenas.from_model_layers) and the swap
# direct path would have moved fields that do not exist.
CT_INT_ZP_PARAMS = (("w13", "w13_weight_packed"), ("w2", "w2_weight_packed"), ("s13", "w13_weight_scale"), ("s2", "w2_weight_scale"),
                    ("z13", "w13_weight_zero_point"), ("z2", "w2_weight_zero_point"))
AWQ_GEMM_PARAMS = (("w13", "w13_qweight"), ("w2", "w2_qweight"), ("s13", "w13_scales"), ("s2", "w2_scales"),
                   ("z13", "w13_qzeros"), ("z2", "w2_qzeros"))
_MODULE_PARAMS["ct-int-zp"] = CT_INT_ZP_PARAMS
_MODULE_PARAMS["awq-gemm"] = AWQ_GEMM_PARAMS
