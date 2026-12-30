# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-more-1030: the VALUE semantics of every group-quantised expert format (int-sym / int-zp / fp4-e2m1 / fp8-e4m3,
bits 2..8, any group, block rows, zero points, act_order) on the canonical record, plus what all load adapters share.


Canonical record (flliper.srt.expfmt.record.Projection) of a group format, filled ONLY by re-laying the checkpoint's bits:

    codes   uint8 [R, C*bits/8]   per row a little-endian bit stream: value j at bits [j*bits, (j+1)*bits) (4 bit = the
                                  ModelOpt / compressed-tensors nibble order, value 2j in the low nibble; 8 bit = plain bytes)
    scales  [ceil(R/block_rows), C/g] in the descriptor's ``scale_dtype`` (a view of the shipped bytes; e8m0 / e4m3 as torch fp8)
    factor  float (second_scale == "global"; else 1.0)
    zeros   uint8 [R, C/g] (int-zp only; UNPACKED from whatever packing the checkpoint used)
    g_idx   int32 [C] (act_order only; as shipped -- the sort permutation is derived, never stored instead)

The two value definitions every stage is held to (tests compare stages against them, bit for bit in fp32):

    w32[r, c] = fp32( fp32(val(code[r, c]) - zp(r, g(c))) * fp32(scale[r // block_rows, g(c)]) )   (factor NOT applied)
    y[r]      = factor * sum_c w32[r, c] * x[c]                                                  (summation order: the stage's)

``val`` = the code itself for int kinds, the E2M1 / E4M3 float for the fp kinds; ``zp`` = the group's zero point (int-zp), the
constant 2^(bits-1) (int-sym: the offset every symmetric exporter stores), 0 for fp kinds; ``g(c)`` = ``g_idx[c]`` or
``c // group``. For int codes <= 8 bit with a 16-bit scale the product is exact in fp32 (<= 9 + 11 significant bits); an fp32
scale rounds once, identically on every stage.

Fremdprojekte (semantics re-stated, not copied): compressed-tensors ``QuantizationArgs`` / ``pack_to_int32`` (Apache-2.0),
OCP Microscaling v1.0 (E8M0 = 2^(e-127), E2M1 table), vLLM ``marlin_utils*`` value semantics (Apache-2.0, in this tree).
"""

from __future__ import annotations

import logging
import math
import os
import re
import sys
from typing import Any, Mapping, Optional, Tuple

import torch

from flliper.srt.expfmt.descriptor import ExpertFormatError, FormatDescriptor, FormatStageRefused
from flliper.srt.expfmt.record import Projection

try:   # the ONE E8M0 definition (descriptor.py, OCP MX v1.0)
    from flliper.srt.expfmt.descriptor import E8M0_NAN_CODE as _E8M0_NAN
except ImportError:   # pragma: no cover -- before the format layer's 3/n
    _E8M0_NAN = 255
_log = logging.getLogger(__name__)

__all__ = [
    "INT_KINDS", "is_grouped", "zp_const", "group_of", "proj_shape", "scale_rows", "check_projection", "make_projection",
    "pack_bitstream", "unpack_bitstream", "e2m1_table", "e4m3_to_f32", "e8m0_to_f32", "scales_to_f32", "code_values_f32",
    "group_index", "dequant_f32", "dequant_f64", "matvec_f64", "sort_perm", "unpack_int32_rows", "unpack_int32_cols",
    "quant_config", "expert_group", "PROBE_EXPERT", "torch_scale_dtype", "bf16_rne", "clamped_relu2_f32", "expert_forward_f64",
]

INT_KINDS = ("int-sym", "int-zp")
_GROUPED_KINDS = ("int-sym", "int-zp", "fp4-e2m1", "fp8-e4m3")
#: a routed-expert projection name of the qwen4_exp / qwen3-moe text models (what a config target must match)
PROBE_EXPERT = "model.language_model.layers.0.mlp.experts.0.gate_proj"


def is_grouped(d: FormatDescriptor) -> bool:
    return d.number in _GROUPED_KINDS and d.second_scale in ("none", "global") and d.gguf_type is None


def zp_const(d: FormatDescriptor) -> int:
    """The implicit zero point of a symmetric int code (the offset the exporters store: CT pack-quantized q + 2^(b-1), GPTQ
    v2 zeros = 2^(b-1))."""
    return 1 << (int(d.bits) - 1)


def group_of(d: FormatDescriptor, cols: int) -> int:
    return int(cols) if int(d.group_size) < 0 else int(d.group_size)


def scale_rows(d: FormatDescriptor, rows: int) -> int:
    return -(-int(rows) // max(1, int(d.block_rows)))


def torch_scale_dtype(d: FormatDescriptor) -> torch.dtype:
    dt = getattr(torch, d.scale_dtype, None)
    if not isinstance(dt, torch.dtype):
        raise ExpertFormatError(f"{d.key}: scale dtype {d.scale_dtype!r} is no torch dtype")
    return dt


def proj_shape(d: FormatDescriptor, p: Projection) -> Tuple[int, int]:
    rows, nbytes = int(p.codes.shape[0]), int(p.codes.shape[1])
    return rows, nbytes * 8 // int(d.bits)


def check_projection(d: FormatDescriptor, p: Projection, name: str = "") -> Tuple[int, int]:
    """(rows, cols) of a valid record; else ExpertFormatError naming what does not fit the descriptor."""
    tag = f"{name or 'projection'} ({d.key})"
    if not is_grouped(d):
        raise ExpertFormatError(f"{tag}: not a group format")
    if p.codes.dtype != torch.uint8 or p.codes.dim() != 2:
        raise ExpertFormatError(f"{tag}: codes {p.codes.dtype} {tuple(p.codes.shape)} must be uint8 [R, C*bits/8]")
    r, c = proj_shape(d, p)
    if (int(p.codes.shape[1]) * 8) % int(d.bits):
        raise ExpertFormatError(f"{tag}: {p.codes.shape[1]} bytes per row hold no whole {d.bits}-bit values")
    g = group_of(d, c)
    if c % g:
        raise ExpertFormatError(f"{tag}: cols {c} is not a multiple of the group {g}")
    want = (scale_rows(d, r), c // g)
    if p.scales.dtype != torch_scale_dtype(d) or tuple(p.scales.shape) != want:
        raise ExpertFormatError(f"{tag}: scales {p.scales.dtype} {tuple(p.scales.shape)} != {d.scale_dtype} {want}")
    if d.number == "int-zp":
        if p.zeros is None or p.zeros.dtype != torch.uint8 or tuple(p.zeros.shape) != (r, c // g):
            got = None if p.zeros is None else (p.zeros.dtype, tuple(p.zeros.shape))
            raise ExpertFormatError(f"{tag}: zeros {got} must be uint8 {(r, c // g)}")
        if int(p.zeros.max()) >= (1 << int(d.bits)):
            raise ExpertFormatError(f"{tag}: a zero point exceeds {d.bits} bits")
    elif p.zeros is not None:
        raise ExpertFormatError(f"{tag}: zeros present but the number kind is {d.number}")
    if d.act_order:
        if p.g_idx is None or tuple(p.g_idx.shape) != (c,):
            raise ExpertFormatError(f"{tag}: act_order needs g_idx [{c}]")
        gi = p.g_idx.to(torch.int64)
        if int(gi.min()) < 0 or int(gi.max()) >= c // g:
            raise ExpertFormatError(f"{tag}: g_idx outside [0, {c // g})")
        if not torch.equal(torch.bincount(gi, minlength=c // g), torch.full((c // g,), g, dtype=torch.int64)):
            raise ExpertFormatError(f"{tag}: g_idx does not give every group exactly {g} columns")
    elif p.g_idx is not None:
        raise ExpertFormatError(f"{tag}: g_idx present without act_order")
    if d.second_scale == "none" and float(p.factor) != 1.0:
        raise ExpertFormatError(f"{tag}: factor {p.factor} without a second scale level")
    check_scale_values(d, p.scales, tag, p.factor)
    return r, c


def check_scale_values(d: FormatDescriptor, scales: torch.Tensor, tag: str = "", factor: float = 1.0) -> None:
    """The load-time admission of a projection's scales (idea from strata, ro99/strata ``deepseek_admission.cpp`` /
    ``glm53_checkpoint.cpp``, Apache-2.0): E8M0 code 255 (NaN, OCP MX v1.0) is refused; code 0 is the valid value 2^-127 and
    computed as shipped (ro99's stricter refusal of 0 is deliberately NOT adopted -- weights as in the checkpoint), its count goes
    to the log as a hint; UE4M3 block scales must be non-NaN and unsigned; float scales finite; a global (second-level) scale
    finite and > 0. Failures are FormatStageRefused naming the tensor -- a broken export is never computed."""
    if d.scale_dtype == "float8_e8m0fnu":
        u = scales.contiguous().view(torch.uint8)
        if bool((u == _E8M0_NAN).any()):
            raise FormatStageRefused(f"{tag}: E8M0 scale code {_E8M0_NAN} (NaN, OCP MX v1.0) -- refused at load")
        n0 = int((u == 0).sum())
        if n0:
            _log.info("FORMHP-EXPFMT %s: %d E8M0 scale(s) with code 0 (= 2^-127, valid, computed as shipped)", tag, n0)
    elif d.scale_dtype == "float8_e4m3fn":
        u = scales.contiguous().view(torch.uint8)
        if bool(((u & 0x7F) == 0x7F).any()):
            raise FormatStageRefused(f"{tag}: UE4M3 scale NaN (0x7f / 0xff) -- refused at load")
        if bool((u & 0x80).any()):
            raise FormatStageRefused(f"{tag}: UE4M3 scale with the sign bit set -- block scales are unsigned, refused at load")
    elif not bool(torch.isfinite(scales_to_f32(d, scales)).all()):
        raise FormatStageRefused(f"{tag}: a scale is NaN / inf -- refused at load")
    if d.second_scale == "global" and not (math.isfinite(float(factor)) and float(factor) > 0.0):
        raise FormatStageRefused(f"{tag}: global scale {factor} is not finite and > 0 -- refused at load (strata's admission rule)")


def make_projection(d: FormatDescriptor, codes, scales, *, zeros=None, g_idx=None, factor: float = 1.0, name: str = "") -> Projection:
    p = Projection(codes.contiguous(), scales.contiguous(), float(factor),
                   None if zeros is None else zeros.contiguous(), None if g_idx is None else g_idx.to(torch.int32).contiguous())
    check_projection(d, p, name)
    return p


# ---- bit streams / int32 packings ---------------------------------------------------------------------------------
def fastpack_on() -> bool:
    """formhp-awqpf-1031 ``FLLIPER_FORMHP_LOADER_FASTPACK`` (default ON; Notaus 0 = the bit-plane reference below): the byte-wise
    pack / unpack of bit widths that divide 8 -- bit-identical (test_formhp_awqpf_1031), only the work per value is smaller."""
    return os.environ.get("FLLIPER_FORMHP_LOADER_FASTPACK", "1").strip().lower() not in ("0", "off", "false", "no")


def pack_bitstream(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """uint8 [R, C] codes (< 2^bits) -> uint8 [R, C*bits/8]: value j at bits [j*bits, (j+1)*bits) of the row, LSB first."""
    r, c = codes.shape
    if (c * bits) % 8:
        raise ExpertFormatError(f"{c} x {bits} bit is not whole bytes")
    if bits == 8:
        return codes.to(torch.uint8).contiguous()
    if bits in (1, 2, 4) and fastpack_on():
        # formhp-awqpf-1031: whole values per byte -- value j of byte m at bits [j*bits, ...): one masked shift-or per value slot
        # (same bytes as the bit-plane sum below; that one cost ~17 ms per 640x2560 projection, formb225 AWQ room copy 165 ms/expert)
        k = 8 // bits
        m = (1 << bits) - 1
        v = (codes.to(torch.uint8) & m).reshape(r, c // k, k)
        out = v[..., 0].clone()
        for j in range(1, k):
            out |= v[..., j] << (j * bits)
        return out.contiguous()
    sh = torch.arange(bits, dtype=torch.int32, device=codes.device)
    bitv = ((codes.to(torch.int32).unsqueeze(-1) >> sh) & 1).reshape(r, c * bits // 8, 8)
    w = 1 << torch.arange(8, dtype=torch.int32, device=codes.device)
    return (bitv * w).sum(-1).to(torch.uint8).contiguous()


def unpack_bitstream(stream: torch.Tensor, bits: int, cols: Optional[int] = None) -> torch.Tensor:
    """Inverse of :func:`pack_bitstream`: uint8 [R, C*bits/8] -> uint8 [R, C]."""
    r, nb = stream.shape
    cols = nb * 8 // bits if cols is None else int(cols)
    if bits == 8:
        return stream[:, :cols].to(torch.uint8).contiguous()
    if bits == 4:
        s = stream.to(torch.int32)
        return torch.stack([s & 0xF, s >> 4], -1).reshape(r, nb * 2)[:, :cols].to(torch.uint8).contiguous()
    sh = torch.arange(8, dtype=torch.int32, device=stream.device)
    bitv = ((stream.to(torch.int32).unsqueeze(-1) >> sh) & 1).reshape(r, -1)[:, : cols * bits].reshape(r, cols, bits)
    w = 1 << torch.arange(bits, dtype=torch.int32, device=stream.device)
    return (bitv * w).sum(-1).to(torch.uint8).contiguous()


def unpack_int32_cols(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """int32 [A, B] with 32/bits values per word along dim 1 (value i of word m at bits [i*bits, ...)) -> uint8 [A, B*32/bits]
    (the sequential pack of compressed-tensors ``pack_to_int32`` and GPTQ ``qzeros``)."""
    pf = 32 // bits
    m = (1 << bits) - 1
    if bits in (1, 2, 4, 8) and packed.dtype == torch.int32 and sys.byteorder == "little" and fastpack_on():
        # formhp-awqpf-1031: a bits-divides-8 sequential int32 pack IS a little-endian bit stream -- the word's bytes in memory
        # order hold values [4m .. 4m+3] x (8/bits); unpack them per byte (same values as the int64 shifts below)
        # formhp-review2-1031: ``reshape(-1).contiguous()`` (a 1-D stride-1 run, copied only when the strides need it) -- ``packed.contiguous()`` returns a [A, 1] transposed
        # view of a [1, A] row as it is (size-1 dims count as contiguous), and ``view(uint8)`` then dies on its stride(-1) != 1
        by = packed.reshape(-1).contiguous().view(torch.uint8).reshape(packed.shape[0], packed.shape[1] * 4)
        if bits == 8:
            return by.clone().contiguous()
        k = 8 // bits
        vals = torch.stack([(by >> (bits * j)) & m for j in range(k)], -1)
        return vals.reshape(packed.shape[0], packed.shape[1] * pf).contiguous()
    p = packed.to(torch.int64) & 0xFFFFFFFF
    vals = torch.stack([(p >> (bits * i)) & m for i in range(pf)], -1)
    return vals.reshape(packed.shape[0], packed.shape[1] * pf).to(torch.uint8).contiguous()


def unpack_int32_rows(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """int32 [A/pf, B] packed along dim 0 (GPTQ ``qweight`` along K, compressed-tensors zero points along N) -> uint8 [A, B]."""
    return unpack_int32_cols(packed.t().contiguous(), bits).t().contiguous()


# ---- value tables --------------------------------------------------------------------------------------------------
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def e2m1_table(dtype=torch.float32) -> torch.Tensor:
    return torch.tensor(_E2M1, dtype=dtype)


def e4m3_to_f32(t: torch.Tensor) -> torch.Tensor:
    """E4M3FN bytes (uint8 or float8_e4m3fn) -> float32 (exact; 0x7f / 0xff = NaN)."""
    return t.contiguous().view(torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)


def e8m0_to_f32(t: torch.Tensor) -> torch.Tensor:
    """E8M0 bytes (uint8 or float8_e8m0fnu) -> float32 2^(e-127) (exact; 2^-127 is an fp32 subnormal); 0xff = NaN."""
    u = t.contiguous().view(torch.uint8)
    out = torch.ldexp(torch.ones(u.shape, dtype=torch.float64, device=u.device), u.to(torch.int64) - 127).to(torch.float32)
    return torch.where(u == 255, torch.full_like(out, float("nan")), out)


def scales_to_f32(d: FormatDescriptor, scales: torch.Tensor) -> torch.Tensor:
    if d.scale_dtype == "float8_e8m0fnu":
        return e8m0_to_f32(scales)
    if d.scale_dtype == "float8_e4m3fn":
        return e4m3_to_f32(scales)
    return scales.to(torch.float32)


def code_values_f32(d: FormatDescriptor, codes_u8: torch.Tensor) -> torch.Tensor:
    """Unpacked codes -> their float32 value before zero point / scale."""
    if d.number in INT_KINDS:
        return codes_u8.to(torch.float32)
    if d.number == "fp4-e2m1":
        return e2m1_table(torch.float32).to(codes_u8.device)[codes_u8.to(torch.int64)]
    return e4m3_to_f32(codes_u8)


def group_index(d: FormatDescriptor, p: Projection, cols: int) -> torch.Tensor:
    if d.act_order:
        return p.g_idx.to(torch.int64)
    return torch.arange(cols, dtype=torch.int64, device=p.codes.device) // group_of(d, cols)


def _expand(d: FormatDescriptor, p: Projection, t: torch.Tensor, rows: int, cols: int, row_blocks: int) -> torch.Tensor:
    t = t.repeat_interleave(row_blocks, 0)[:rows] if row_blocks > 1 else t
    return t[:, group_index(d, p, cols).to(t.device)]


def _dequant(d: FormatDescriptor, p: Projection, dtype) -> torch.Tensor:
    r, c = check_projection(d, p)
    v = code_values_f32(d, unpack_bitstream(p.codes, int(d.bits), c)).to(dtype)
    if d.number == "int-zp":
        v = v - _expand(d, p, p.zeros.to(dtype), r, c, 1)
    elif d.number == "int-sym":
        v = v - float(zp_const(d))
    return v * _expand(d, p, scales_to_f32(d, p.scales).to(dtype), r, c, int(d.block_rows))


def dequant_f32(d: FormatDescriptor, p: Projection) -> torch.Tensor:
    """THE fp32 value of every weight (module docstring ``w32``; the factor is NOT applied)."""
    return _dequant(d, p, torch.float32)


def dequant_f64(d: FormatDescriptor, p: Projection) -> torch.Tensor:
    """The float64 oracle [R, C] (factor applied)."""
    return _dequant(d, p, torch.float64) * float(p.factor)


def matvec_f64(d: FormatDescriptor, p: Projection, x: torch.Tensor) -> torch.Tensor:
    """[T, C] activations -> [T, R] float64 (the oracle of every stage's projection)."""
    return x.to(torch.float64) @ dequant_f64(d, p).T


def bf16_rne(t: torch.Tensor) -> torch.Tensor:
    """fp32 -> bf16 -> fp32 (round to nearest even, torch's cast): the rounding the one-matrix kind applies around its square."""
    return t.to(torch.float32).to(torch.bfloat16).to(torch.float32)


def clamped_relu2_f32(y: torch.Tensor, clamp: float) -> torch.Tensor:
    """nemochonk-1219 (e1): THE value of the one-matrix kind's activation on fp32 pre-activations ``y`` -- every stage that computes
    such an expert off the Marlin arena is held to it (the CPU row kernel ``formhp_grouped_blk.h`` ``fhg::clamped_relu2`` and the
    grouped-blk GPU row kernel run the same chain op for op):

        z = fp32(y / clamp);  t = fp32(tanh(float64(z)));  c = fp32(clamp * t);  r = relu(bf16(c));  ff = bf16(r * r)

    ``relu(clamp * tanh(y / clamp))^2`` with the clamped value rounded to bf16 BEFORE the square and the square rounded again: the
    model's own definition in its bf16 dtype (``models/mistral_large_5.clamped_relu2(round_before_square=True)``), what the card's
    Marlin chain computes too (``kernels/ops/activation/clamped_relu2.py``). The tanh is taken in float64 and rounded once to fp32
    (the correctly rounded fp32 tanh in all but ~2^-29 of the inputs): one value on every libm / vector unit / card, where a 1-ulp
    fp32 tanh would differ between implementations exactly at the bf16 rounding edges. NaN stays NaN. Returns fp32."""
    y = y.to(torch.float32)
    c = torch.tanh((y / float(clamp)).to(torch.float64)).to(torch.float32) * float(clamp)
    r = torch.relu(bf16_rne(c))
    return bf16_rne(r * r)


def expert_forward_f64(d: FormatDescriptor, kind, gate, up, down, x: torch.Tensor, *, pre32: Optional[torch.Tensor] = None) -> torch.Tensor:
    """nemochonk-1219 (e1): the float64 oracle of ONE expert of ``kind`` (``registry.ExpertKind``) on fp32 activations ``x`` [T, H]
    -> float64 [T, H]. Gated SwiGLU: ``down(silu(gate x) * (up x))`` all in float64 (``gate`` / ``up`` / ``down`` records). One
    matrix: ``down(clamped_relu2_f32(fp32(up x)))`` -- both GEMMs in float64, the activation at ITS OWN precision (the rounding to
    bf16 is part of the function, not an error of the stage: an oracle that squared in float64 would be another model).
    ``pre32`` (one-matrix kind): the fp32 pre-activation [T, I] a stage computed itself -- the oracle then takes ITS rounding
    decisions from that value (a stage's first GEMM is held to float64 separately; two pre-activations 1e-7 apart may round to
    different bf16 values, which is the function's step and no error of either)."""
    if kind.gated:
        g, u = matvec_f64(d, gate, x), matvec_f64(d, up, x)
        return matvec_f64(d, down, g / (1 + torch.exp(-g)) * u)
    if gate is not None:
        raise ExpertFormatError(f"expert kind {kind.key}: a gate projection where the kind has one first matrix")
    pre = matvec_f64(d, up, x).to(torch.float32) if pre32 is None else pre32.to(torch.float32)
    return matvec_f64(d, down, clamped_relu2_f32(pre, float(kind.clamp)))


def sort_perm(g_idx: torch.Tensor) -> torch.Tensor:
    """The stable column order that makes the groups contiguous (Marlin's ``sort_indices``, the CPU rows' column order)."""
    return torch.argsort(g_idx.to(torch.int64), stable=True).to(torch.int32)


# ---- config.json -------------------------------------------------------------------------------------------------------
def quant_config(cfg: Optional[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    """``quantization_config`` of a config.json dict (top level or text_config for the VLM wrappers)."""
    if not isinstance(cfg, Mapping):
        return None
    q = cfg.get("quantization_config")
    if not isinstance(q, Mapping) and isinstance(cfg.get("text_config"), Mapping):
        q = cfg["text_config"].get("quantization_config")
    return q if isinstance(q, Mapping) else None


def _target_matches(target: str, name: str) -> bool:
    if target.startswith("re:"):
        return re.match(target[3:], name) is not None
    return target == name or name.endswith("." + target) or target == name.rsplit(".", 1)[0] or target == "Linear"


def _ignored(q: Mapping[str, Any], name: str) -> bool:
    for ig in q.get("ignore") or []:
        ig = str(ig)
        if ig.startswith("re:"):
            if re.match(ig[3:], name):
                return True
        elif ig == name or name.startswith(ig + "."):
            return True
    return False


def expert_group(q: Mapping[str, Any]) -> Tuple[Optional[Mapping[str, Any]], str]:
    """(config group, its name) of a compressed-tensors config whose targets cover the routed experts (``Linear`` covers them
    unless ignored), else (None, why)."""
    if _ignored(q, PROBE_EXPERT):
        return None, "the routed experts are in the ignore list (unquantised)"
    for gname, g in (q.get("config_groups") or {}).items():
        if any(_target_matches(str(t), PROBE_EXPERT) for t in (g.get("targets") or [])):
            return g, str(gname)
    return None, "no config group targets the routed experts"
