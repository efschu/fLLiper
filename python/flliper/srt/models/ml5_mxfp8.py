# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 (NemoChonk) MXFP8 projections: Basalt's pack rule in torch, the E4M3 activations, the scale layouts.

nemochonk-1220 (v100 line): the dense projections, the head and
the MTP's as MXFP8 the way Basalt packs Mistral 5 (Basalt docs/models/mistral5.md "Pack", MIT):
  * release scales -- the projections the release stores with a power-of-two ``qscale_weight`` per 32 values (SDSA wq / wk /
    wv / wo, the indexer's wq_b, the dense MLPs' w1 / w2, the shared experts' w1 / w2, mtp_linear, and the MTP layer's SDSA
    and shared expert): E4M3 codes under THOSE scales, one rounding from BF16;
  * own scales -- the GDP projections (wq / wk / wv / wo_gate = Basalt's gdp_in, wo = gdp_out) and the output head: the
    smallest power of two per 32 values that brings the block's largest magnitude within E4M3's 448, one rounding from BF16;
  * BF16 as stored (not here): routers, latent down / up, GDP w_decay / w_beta, the indexer's wk / weights_proj, the token
    embedding, the vision tower.
The model was trained that way: params.json "quantization" = fp8_e4m3 weights AND activations, BLOCK 1 x 32, dynamic
activations, use_ue8m0_for_qscales (quantize_attn_projections, quantize_indexer_q_projection) -- W8A8 MXFP8 on the release-scale
projections is the QAT forward, not an approximation of the BF16 one.

The pack is bit for bit Basalt's ``mxfp8_scaled`` (held against the copied reference ml5_mxfp8_basalt_ref): exponents by
bit arithmetic, the block scaled by 2^-e exactly, clipped to +-448, E4M3FN by IEEE round-to-nearest-even with Basalt's bit
trick, a zero magnitude unsigned. One deliberate difference, named: a release scale with exponent 255 (inf / NaN) is refused
(Basalt would write the E8M0 NaN byte 0xFF into the pack).

Activations (``act_quant_ref`` / ``act_quant``): Basalt's prompt path (src/prefill/moe_mxfp8.cu store_mxfp8_4): per 32 values
ratio = amax * fl(1/448), e = ceil(log2(ratio)) read from ratio's bits, codes = satfinite RNE E4M3 of x * 2^-e; an all-zero
block gets scale byte 0 and codes of x * 0.

nemochonk-1222 (v100 W8A16) -- DECIDED (21.12.;
main: no 8-bit activation in any weight GEMM, the MTP's included): the weights stay MXFP8 as packed above (the
VRAM unchanged), the activations stay BF16 -- :func:`mx_linear` computes W8A16 (the decode window's rows in one kernel,
:func:`decode_way`; the prefill's through the dequantised BF16 weight in a booked scratch + cuBLASLt, or -- :func:`prefill_kernel` -- with
FP16 partial sums folded into FP32). The E4M3 activations above (the
checkpoint's QAT forward, params.json) remain only as the NAMED switch FLLIPER_ML5_MXFP8_ACT=e4m3 (FLLIPER_ML5_MXFP8_MTP_ACT for the
MTP part alone).
"""
from __future__ import annotations

import contextlib
import fnmatch
import math
import os
import threading
from typing import Optional, Tuple

import torch

E4M3_MAX = 448.0
MX_BLOCK = 32
BASALT_BLOCK_BYTES = 132          # per 128 values: 4 UE8M0 scale bytes, then 128 E4M3 codes (Basalt type 46)
_INV448_BITS = 0x3B124925         # fl32(1 / 448): Basalt's `amax * (1.0f / 448.0f)`


def _f32_from_bits(bits: int) -> float:
    return torch.tensor([bits], dtype=torch.int32).view(torch.float32).item()


INV448_F32 = _f32_from_bits(_INV448_BITS)


def _check(w: torch.Tensor) -> Tuple[int, int]:
    if w.dim() != 2:
        raise ValueError(f"MXFP8 pack: a 2-D [rows, K] weight, not {tuple(w.shape)}")
    rows, k = (int(s) for s in w.shape)
    if k % 128:
        raise ValueError(f"MXFP8 pack: K a multiple of 128 (Basalt's 132-byte blocks), not {k}")
    return rows, k


def exponents_own(b32: torch.Tensor) -> torch.Tensor:
    """[rows, K/32, 32] float32 -> int32 [rows, K/32]: the smallest e with amax <= 448 * 2^e (Basalt: exp - 135 +
    (mant > 0x600000); -127 for a zero or subnormal amax), clipped to [-127, 127]."""
    amax = b32.abs().amax(dim=2).contiguous()
    au = amax.view(torch.int32)                 # amax >= 0 (or NaN): the bits as they are
    exp = (au >> 23) & 0xFF
    if bool((exp == 255).any()):
        raise ValueError("MXFP8 pack: non-finite weight")
    mant = au & 0x7FFFFF
    e = torch.where(exp > 0, exp - 135 + (mant > 0x600000).to(torch.int32), torch.full_like(exp, -127))
    return e.clamp_(-127, 127)


def exponents_release(scales: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """The release's ``qscale_weight`` [rows, K/32] (F32 powers of two) -> int32 exponents (Basalt: refused unless the
    sign and mantissa bits are clear; a zero scale reads as e = -127 as in Basalt; exponent 255 refused here)."""
    s = scales.to(torch.float32).reshape(rows, k // MX_BLOCK).contiguous()
    bits = s.view(torch.int32)
    if bool(((bits < 0) | ((bits & 0x7FFFFF) != 0)).any()):
        raise ValueError("MXFP8 pack: a release scale is not a positive power of two")
    e = (bits >> 23) - 127
    if bool((e > 127).any()):
        raise ValueError("MXFP8 pack: a release scale is inf or NaN (exponent 255)")
    return e


def scale_blocks(b32: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """b [rows, K/32, 32] float32 times 2^-e, as Basalt's float32 ``np.ldexp``: the product is exact in float64 and rounds
    once to float32 (only a subnormal or overflowing result rounds; overflow becomes inf and is clipped to 448 after)."""
    p = ((1023 - e).to(torch.int64) << 52).view(torch.float64)      # 2^-e exactly, e in [-127, 127]
    return (b32.to(torch.float64) * p.unsqueeze(-1)).to(torch.float32)


def e4m3_codes(work: torch.Tensor, keep_neg_zero: bool = False) -> torch.Tensor:
    """float32 -> uint8 E4M3FN codes, Basalt's ``_e4m3_f32_into`` bit for bit: magnitudes clamp to 448 (0x43E00000), the
    normal range rounds by the RNE bit trick, below 2^-6 by rint(m * 512); a zero magnitude keeps its sign only with
    ``keep_neg_zero`` (the pack: no; the hardware cvt of the activations: yes); NaN -> 0x7D as Basalt writes it."""
    u = work.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    m = u & 0x7FFFFFFF
    t = torch.clamp(m, max=0x43E00000)
    lsb = (t >> 20) & 1
    t = (t - 0x3BF80001 + lsb) >> 20
    sign = (u >> 24) & 0x80
    o = (t | sign) & 0xFF
    sub = m < 0x3C800000
    if bool(sub.any()):
        sc = torch.round(m[sub].to(torch.int32).view(torch.float32) * 512.0).to(torch.int64)   # half to even = np.rint
        sb = sign[sub]
        o[sub] = sc | sb if keep_neg_zero else sc | torch.where(sc != 0, sb, torch.zeros_like(sb))
    nan = m > 0x7F800000
    if bool(nan.any()):
        o[nan] = (0x7D | sign[nan]) if keep_neg_zero else 0x7D
    return o.to(torch.uint8)


@torch.no_grad()
def pack_mxfp8(w: torch.Tensor, release_scales: Optional[torch.Tensor] = None, chunk_rows: int = 4096,
               device: Optional[torch.device] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """BF16 (or float) [rows, K] -> (codes uint8 [rows, K], scale bytes uint8 [rows, K/32] = e + 127), Basalt's rule.

    ``release_scales`` [rows, K/32] (F32 powers of two) for the release-scale projections, None for the own rule.
    ``device``: where the arithmetic and the result live (default: the weight's); chunked by rows (the head is 262144)."""
    rows, k = _check(w)
    dev = torch.device(device) if device is not None else w.device
    codes = torch.empty((rows, k), dtype=torch.uint8, device=dev)
    sbytes = torch.empty((rows, k // MX_BLOCK), dtype=torch.uint8, device=dev)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        b = w[r0:r1].to(device=dev, dtype=torch.float32).reshape(r1 - r0, k // MX_BLOCK, MX_BLOCK)
        if release_scales is None:
            e = exponents_own(b)
        else:
            e = exponents_release(release_scales[r0:r1].to(dev), r1 - r0, k)
        work = scale_blocks(b, e).clamp_(-E4M3_MAX, E4M3_MAX)
        codes[r0:r1] = e4m3_codes(work).reshape(r1 - r0, k)
        sbytes[r0:r1] = (e + 127).to(torch.uint8)
    return codes, sbytes


def to_basalt_blocks(codes: torch.Tensor, sbytes: torch.Tensor) -> torch.Tensor:
    """(codes [rows, K], scale bytes [rows, K/32]) -> Basalt's type-46 rows [rows, K/128, 132]: 4 scales, 128 codes."""
    rows, k = (int(s) for s in codes.shape)
    out = torch.empty((rows, k // 128, BASALT_BLOCK_BYTES), dtype=torch.uint8, device=codes.device)
    out[:, :, :4] = sbytes.reshape(rows, k // 128, 4)
    out[:, :, 4:] = codes.reshape(rows, k // 128, 128)
    return out


def pow2_bytes(sbytes: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """UE8M0 bytes -> 2^(byte - 127) exactly (0xFF is NaN in E8M0 and never written by the pack)."""
    return ((sbytes.to(torch.int64) + (1023 - 127)) << 52).view(torch.float64).to(dtype)


def dequant_mxfp8(codes: torch.Tensor, sbytes: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """(codes [rows, K], scale bytes [rows, K/32]) -> the values the codes stand for (exact in float32 and float64)."""
    rows, k = (int(s) for s in codes.shape)
    v = codes.view(torch.float8_e4m3fn).to(dtype).reshape(rows, k // MX_BLOCK, MX_BLOCK)
    return (v * pow2_bytes(sbytes, dtype).unsqueeze(-1)).reshape(rows, k)


@torch.no_grad()
def act_quant_ref(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Basalt's E4M3 activations (moe_mxfp8.cu store_mxfp8_4), in torch: [M, K] -> (codes uint8 [M, K], bytes [M, K/32])."""
    m_rows, k = (int(s) for s in x.shape)
    b = x.to(torch.float32).reshape(m_rows, k // MX_BLOCK, MX_BLOCK)
    amax = b.abs().amax(dim=2)
    ratio = (amax * INV448_F32).contiguous()                    # one float32 rounding, as the kernel's multiply
    bits = ratio.view(torch.int32)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    e = e.clamp(-127, 127)
    pos = amax > 0
    sb = torch.where(pos, e + 127, torch.zeros_like(e))
    inv_bits = torch.where(sb == 0, torch.full_like(sb, 0x7F000000), (254 - sb) << 23)
    inv = torch.where(pos, inv_bits.view(torch.float32), torch.zeros_like(amax))
    v = (b * inv.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX)    # satfinite
    return e4m3_codes(v, keep_neg_zero=True).reshape(m_rows, k), sb.to(torch.uint8)


def swizzle_128x4(s: torch.Tensor) -> torch.Tensor:
    """Scale bytes [R, C] -> the 1-D blocked layout cuBLASLt (VEC32_UE8M0, torch's SWIZZLE_32_4_4) and flashinfer's
    "128x4" read: R padded to 128, C to 4, each 128 x 4 tile as [32][4][4] (torchao mx_formats.utils.to_blocked)."""
    r, c = (int(v) for v in s.shape)
    nrb, ncb = -(-r // 128), -(-c // 4)
    p = s
    if (r, c) != (nrb * 128, ncb * 4):
        p = torch.zeros((nrb * 128, ncb * 4), dtype=s.dtype, device=s.device)
        p[:r, :c] = s
    blocks = p.view(nrb, 128, ncb, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


# --------------------------------------------------------------------------------------------------------------------------
# the activation kernel (Triton, the device): Basalt's rule, codes + linear scale bytes in one pass
# --------------------------------------------------------------------------------------------------------------------------
_ACT_KERNEL = None


def _act_kernel():
    global _ACT_KERNEL
    if _ACT_KERNEL is not None:
        return _ACT_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _k(x_ptr, q_ptr, s_ptr, nblk, stride_x, stride_q, stride_s, NB: tl.constexpr):
        row = tl.program_id(0)
        blk = tl.program_id(1) * NB + tl.arange(0, NB)
        live = blk < nblk
        offs = blk[:, None] * 32 + tl.arange(0, 32)[None, :]
        x = tl.load(x_ptr + row * stride_x + offs, mask=live[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        ratio = amax * 0.0022321429569274187                    # fl32(1/448) = 0x3B124925, exact as a double
        bits = ratio.to(tl.int32, bitcast=True)
        e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        e = tl.minimum(tl.maximum(e, -127), 127)
        pos = amax > 0.0
        sb = tl.where(pos, e + 127, 0)
        inv_bits = tl.where(sb == 0, 0x7F000000, (254 - sb) << 23)
        inv = tl.where(pos, inv_bits.to(tl.float32, bitcast=True), 0.0)
        v = x * inv[:, None]
        v = tl.minimum(tl.maximum(v, -448.0), 448.0)
        tl.store(q_ptr + row * stride_q + offs, v.to(tl.float8e4nv), mask=live[:, None])
        tl.store(s_ptr + row * stride_s + blk, sb.to(tl.uint8), mask=live)

    _ACT_KERNEL = _k
    return _k


def act_quant(x: torch.Tensor, codes: Optional[torch.Tensor] = None, sbytes: Optional[torch.Tensor] = None,
              blocks_per_program: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    """[M, K] bf16/fp32 on the card -> (codes float8_e4m3fn [M, K], scale bytes uint8 [M, K/32]), Basalt's rule."""
    m_rows, k = (int(s) for s in x.shape)
    if k % MX_BLOCK:
        raise ValueError(f"MXFP8 activations: K a multiple of 32, not {k}")
    x = x.contiguous()
    if codes is None:
        codes = torch.empty((m_rows, k), dtype=torch.float8_e4m3fn, device=x.device)
    if sbytes is None:
        sbytes = torch.empty((m_rows, k // MX_BLOCK), dtype=torch.uint8, device=x.device)
    nblk = k // MX_BLOCK
    grid = (m_rows, math.ceil(nblk / blocks_per_program))
    _act_kernel()[grid](x, codes, sbytes, nblk, x.stride(0), codes.stride(0), sbytes.stride(0), NB=blocks_per_program)
    return codes, sbytes


# --------------------------------------------------------------------------------------------------------------------------
# the runtime: the activations with their scales in the GEMMs' layout, the MXFP8 weight on the card, the product
# --------------------------------------------------------------------------------------------------------------------------
def on() -> bool:
    """FLLIPER_ML5_MXFP8 (default ON, main +; 0 = the BF16 projections as shipped)."""
    import os

    return str(os.environ.get("FLLIPER_ML5_MXFP8", "1")).strip() != "0"


#: nemochonk-1221 (mx3):
#: the MXFP8 projections in four parts, each with its boot
#: switch -- default ON (today's model); "0" keeps THAT part in BF16 as shipped; FLLIPER_ML5_MXFP8=0 is all four:
#:   head  the output head, own scales                                                     FLLIPER_ML5_MXFP8_HEAD
#:   gdp   the GDP mixers' wq / wk / wv / wo_gate (one group) and wo, own scales           FLLIPER_ML5_MXFP8_GDP
#:   qat   the text model's release-scale projections (SDSA wq / wk / wv / wo, the indexer's
#:         wq_b, dense w1 / w2, shared expert w1 / w2): the QAT forward                       FLLIPER_ML5_MXFP8_QAT
#:   mtp   everything the MTP head declares (mtp_linear, its SDSA and indexer, its shared
#:         expert)                                                                         FLLIPER_ML5_MXFP8_MTP
#: The activations are DECIDED (see the module): BF16 -- every part computes W8A16 (:func:`act_mode`, default
#: "bf16"); E4M3 activations (W8A8) only by the named switch. A part's switch above decides MXFP8 weights against the BF16 weights as
#: shipped, nothing about the activations.
PARTS = ("head", "gdp", "qat", "mtp")


def part_on(part: str) -> bool:
    """Is the MXFP8 ``part`` (:data:`PARTS`) on? Read at the declaration (the model's construction): the boot environment."""
    if part not in PARTS:
        raise ValueError(f"MXFP8 part {part!r}: one of {PARTS}")
    import os

    return on() and str(os.environ.get(f"FLLIPER_ML5_MXFP8_{part.upper()}", "1")).strip() != "0"


#: nemochonk-1222 (v100 W8A16): the activations of the MXFP8 products -- "bf16" (default: W8A16) or "e4m3" (the old W8A8 path, Basalt's
#: E4M3 activations: a NAMED switch only). FLLIPER_ML5_MXFP8_ACT for every part; FLLIPER_ML5_MXFP8_MTP_ACT for the MTP part alone (unset:
#: FLLIPER_ML5_MXFP8_ACT's value). Read where a view is made (:class:`MxView`): the boot environment.
ACT_MODES = ("bf16", "e4m3")


def act_mode(part: str = "qat") -> str:
    """The activations of ``part``'s MXFP8 products: "bf16" (W8A16, default) or "e4m3" (W8A8, named switch)."""
    if part not in PARTS:
        raise ValueError(f"MXFP8 part {part!r}: one of {PARTS}")
    base = str(os.environ.get("FLLIPER_ML5_MXFP8_ACT", "bf16") or "bf16").strip().lower()
    v = str(os.environ.get("FLLIPER_ML5_MXFP8_MTP_ACT", base) or base).strip().lower() if part == "mtp" else base
    if v not in ACT_MODES:
        raise ValueError(f"FLLIPER_ML5_MXFP8_{'MTP_' if part == 'mtp' else ''}ACT={v!r}: one of {ACT_MODES}")
    return v


def any_act(mode: str) -> bool:
    """Does one part that is on compute its MXFP8 products with ``mode`` activations?"""
    return any(part_on(p) and act_mode(p) == mode for p in PARTS)


def parts_line() -> str:
    """``parts head=on gdp=on qat=on mtp=on act=bf16 mtp_act=bf16`` -- the switches as the boot read them, for the selftest / boot lines
    (and the key under which the VRAM ledger stores the selftest's workspace reading: other activations, other workspaces)."""
    return ("parts " + " ".join(f"{p}={'on' if part_on(p) else 'off'}" for p in PARTS)
            + f" act={act_mode('qat')} mtp_act={act_mode('mtp')}")


def decode_rows_max() -> int:
    """Rows up to which the product runs in ONE kernel for the decode window: W8A16 (kernels.ops.gemm.ml5_w8a16, at most its ROWS_MAX =
    64), or with E4M3 activations flashinfer's b12x (SM120 warp MMA, small-M tiles); above, the prefill's way: the dequantised BF16 weight
    + cuBLASLt (W8A16) or torch's scaled_mm (cuBLASLt MXFP8, W8A8). Bench out_1220_223710 (cold weights, a decode round of all 11
    shapes, W8A8): rows 16 b12x 3.78 ms / torch 6.50 / bf16 6.82; rows 4096 torch 84.2 ms / b12x 98.3 / bf16 179. 64 = the largest
    decode window (8 seats x 4 verify rows = 32, room above). FLLIPER_ML5_MX_DECODE_ROWS."""
    return int(os.environ.get("FLLIPER_ML5_MX_DECODE_ROWS", "64") or 64)


def swizzled_bytes(rows: int, k: int) -> int:
    """Bytes of the 128x4 blocked scale layout of [rows, K/32] (rows padded to 128, K/32 to 4)."""
    return -(-rows // 128) * 128 * (-(-(k // MX_BLOCK) // 4) * 4)


def card_bytes(rows: int, k: int) -> int:
    """What one MXFP8 [rows, K] projection holds on the card: the codes and the blocked scales."""
    return rows * k + swizzled_bytes(rows, k)


_ACT_SW_KERNEL = None


def _act_sw_kernel():
    """Basalt's E4M3 rule (as ``_act_kernel``), the scale bytes written straight into the 128x4 blocked layout the GEMMs read;
    the padding rows up to 128 get the scale byte 127 (no codes: the GEMM reads A's M rows only)."""
    global _ACT_SW_KERNEL
    if _ACT_SW_KERNEL is not None:
        return _ACT_SW_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _k(x_ptr, q_ptr, s_ptr, m_rows, nblk, stride_x, stride_q, NB: tl.constexpr):
        row = tl.program_id(0)
        blk = tl.program_id(1) * NB + tl.arange(0, NB)
        live = blk < nblk
        ncb = nblk // 4
        sidx = ((row // 128) * ncb + blk // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + (blk % 4)
        if row < m_rows:
            offs = blk[:, None] * 32 + tl.arange(0, 32)[None, :]
            x = tl.load(x_ptr + row.to(tl.int64) * stride_x + offs, mask=live[:, None], other=0.0).to(tl.float32)
            amax = tl.max(tl.abs(x), axis=1)
            ratio = amax * 0.0022321429569274187                # fl32(1/448) = 0x3B124925, exact as a double
            bits = ratio.to(tl.int32, bitcast=True)
            e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
            e = tl.minimum(tl.maximum(e, -127), 127)
            pos = amax > 0.0
            sb = tl.where(pos, e + 127, 0)
            inv_bits = tl.where(sb == 0, 0x7F000000, (254 - sb) << 23)
            inv = tl.where(pos, inv_bits.to(tl.float32, bitcast=True), 0.0)
            v = x * inv[:, None]
            v = tl.minimum(tl.maximum(v, -448.0), 448.0)
            tl.store(q_ptr + row.to(tl.int64) * stride_q + offs, v.to(tl.float8e4nv), mask=live[:, None])
            tl.store(s_ptr + sidx, sb.to(tl.uint8), mask=live)
        else:
            tl.store(s_ptr + sidx, tl.full([NB], 127, tl.uint8), mask=live)

    _ACT_SW_KERNEL = _k
    return _k


def act_quant_sw(x: torch.Tensor, blocks_per_program: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    """[M, K] on the card -> (codes float8_e4m3fn [M, K], scale bytes in the 128x4 blocked layout, 1-D): one kernel."""
    m_rows, k = (int(s) for s in x.shape)
    if k % 128:
        raise ValueError(f"MXFP8 activations: K a multiple of 128, not {k}")
    x = x.contiguous()
    codes = torch.empty((m_rows, k), dtype=torch.float8_e4m3fn, device=x.device)
    sw = torch.empty(swizzled_bytes(m_rows, k), dtype=torch.uint8, device=x.device)
    nblk = k // MX_BLOCK
    grid = (-(-m_rows // 128) * 128, math.ceil(nblk / blocks_per_program))
    _act_sw_kernel()[grid](x, codes, sw, m_rows, nblk, x.stride(0), codes.stride(0), NB=blocks_per_program)
    return codes, sw


_ACT_RELU2_SW_KERNEL = None


def _interpreting() -> bool:
    return str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")


def _act_relu2_sw_kernel():
    """v100 p3 (e) (Punkt 3): the feed-forward's activation ``relu(c * tanh(x / c))^2``
    (``kernels.ops.activation.clamped_relu2``: the same expressions, ROUND_FIRST as given, the result rounded to the input dtype as that
    kernel stores it) computed INSIDE the quantisation of the down projection's input (``_act_sw_kernel``, Basalt's E4M3 rule, the scale
    bytes in the 128x4 blocked layout): one launch for the two, the same codes and scale bytes -- held at boot (glue self-test)."""
    global _ACT_RELU2_SW_KERNEL
    if _ACT_RELU2_SW_KERNEL is not None:
        return _ACT_RELU2_SW_KERNEL
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _k(x_ptr, q_ptr, s_ptr, m_rows, nblk, stride_x, stride_q, NB: tl.constexpr, CLAMP: tl.constexpr, ROUND_FIRST: tl.constexpr,
           INTERP: tl.constexpr):
        row = tl.program_id(0)
        blk = tl.program_id(1) * NB + tl.arange(0, NB)
        live = blk < nblk
        ncb = nblk // 4
        sidx = ((row // 128) * ncb + blk // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + (blk % 4)
        if row < m_rows:
            offs = blk[:, None] * 32 + tl.arange(0, 32)[None, :]
            h = tl.load(x_ptr + row.to(tl.int64) * stride_x + offs, mask=live[:, None], other=0.0).to(tl.float32)
            u = tl.math.div_rn(h, CLAMP)                                    # the activation: clamped_relu2's expressions
            if INTERP:
                e = tl.exp(-2.0 * tl.abs(u))
                t = tl.where(u < 0.0, -1.0, 1.0) * (1.0 - e) / (1.0 + e)
            else:
                t = libdevice.tanh(u)
            c = CLAMP * t
            if ROUND_FIRST:
                r = c.to(x_ptr.dtype.element_ty).to(tl.float32)
            else:
                r = c
            r = tl.where(r < 0.0, 0.0, r)
            x = (r * r).to(x_ptr.dtype.element_ty).to(tl.float32)           # as the activation kernel stores it and the quantiser reads it
            amax = tl.max(tl.abs(x), axis=1)                                # the quantisation: _act_sw_kernel's expressions
            ratio = amax * 0.0022321429569274187
            bits = ratio.to(tl.int32, bitcast=True)
            e8 = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
            e8 = tl.minimum(tl.maximum(e8, -127), 127)
            pos = amax > 0.0
            sb = tl.where(pos, e8 + 127, 0)
            inv_bits = tl.where(sb == 0, 0x7F000000, (254 - sb) << 23)
            inv = tl.where(pos, inv_bits.to(tl.float32, bitcast=True), 0.0)
            v = x * inv[:, None]
            v = tl.minimum(tl.maximum(v, -448.0), 448.0)
            tl.store(q_ptr + row.to(tl.int64) * stride_q + offs, v.to(tl.float8e4nv), mask=live[:, None])
            tl.store(s_ptr + sidx, sb.to(tl.uint8), mask=live)
        else:
            tl.store(s_ptr + sidx, tl.full([NB], 127, tl.uint8), mask=live)

    _ACT_RELU2_SW_KERNEL = _k
    return _k


def act_relu2_quant_sw(h: torch.Tensor, clamp: float, round_first: bool, blocks_per_program: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    """``act_quant_sw(clamped_relu2(h, clamp, round_first))`` in ONE kernel: [M, K] on the card -> (codes float8_e4m3fn [M, K], scale
    bytes in the 128x4 blocked layout, 1-D)."""
    m_rows, k = (int(s) for s in h.shape)
    if k % 128:
        raise ValueError(f"MXFP8 activations: K a multiple of 128, not {k}")
    h = h.contiguous()
    codes = torch.empty((m_rows, k), dtype=torch.float8_e4m3fn, device=h.device)
    sw = torch.empty(swizzled_bytes(m_rows, k), dtype=torch.uint8, device=h.device)
    nblk = k // MX_BLOCK
    grid = (-(-m_rows // 128) * 128, math.ceil(nblk / blocks_per_program))
    _act_relu2_sw_kernel()[grid](h, codes, sw, m_rows, nblk, h.stride(0), codes.stride(0), NB=blocks_per_program, CLAMP=float(clamp),
                                 ROUND_FIRST=bool(round_first), INTERP=_interpreting())
    return codes, sw


def unswizzle_128x4(sw: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """The 1-D blocked layout back to [rows, K/32] (the inverse of :func:`swizzle_128x4`; CPU tests, the reference)."""
    c = k // MX_BLOCK
    nrb, ncb = -(-rows // 128), -(-c // 4)
    t = sw.reshape(nrb * ncb, 32, 4, 4).transpose(1, 2).reshape(nrb, ncb, 128, 4).permute(0, 2, 1, 3).reshape(nrb * 128, ncb * 4)
    return t[:rows, :c].contiguous()


#: the largest scale byte the register-streaming W8A16 kernel decodes exactly (jit_kernel.ml5_w8a16_mmv.SCALE_BYTE_MAX: magnitudes up to
#: 448 * 2^7 a block; the model's weights lie at 2^-15 .. 2^-7) -- checked where a weight is packed (:meth:`MxView.fill`)
W16_SCALE_BYTE_MAX = 134


class MxView:
    """One MXFP8 projection [N, K] on the card: ``codes`` uint8 [N, K] (E4M3) and ``sw`` uint8 [blocked bytes] (UE8M0 in the
    128x4 layout) -- two tensors the module owns (parameters, possibly views into a fused storage); ``rule`` "release" | "own";
    ``act`` the activations of its product (:data:`ACT_MODES`; None = :func:`act_mode` of the text model's parts, the boot switch)."""

    __slots__ = ("codes", "sw", "n", "k", "rule", "name", "act", "label", "_smax")

    def __init__(self, codes: torch.Tensor, sw: torch.Tensor, rule: str, name: str = "", act: Optional[str] = None):
        self.codes, self.sw, self.rule, self.name = codes, sw, rule, name
        self.label = name                                  # the projection's place in the model (models.mistral_large_5.mx_bind)
        self._smax: Optional[int] = None
        self.n, self.k = int(codes.shape[0]), int(codes.shape[1])
        self.act = act_mode("qat") if act is None else str(act)
        if self.act not in ACT_MODES:
            raise ValueError(f"MXFP8 {name}: activations {self.act!r}, one of {ACT_MODES}")
        if int(sw.numel()) != swizzled_bytes(self.n, self.k):
            raise ValueError(f"MXFP8 {name}: scale storage {int(sw.numel())} bytes, the layout needs {swizzled_bytes(self.n, self.k)}")

    def sbytes(self) -> torch.Tensor:
        return unswizzle_128x4(self.sw, self.n, self.k)

    def dequant(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequant_mxfp8(self.codes, self.sbytes(), dtype)

    def smax(self) -> int:
        """The largest scale byte of the matrix (the FP16 prefill's reference scale). Read from the card once and kept; :meth:`fill` drops it."""
        if self._smax is None:
            self._smax = int(self.sw.max())
        return self._smax

    @torch.no_grad()
    def fill(self, w: torch.Tensor, release_scales: Optional[torch.Tensor] = None) -> None:
        """Pack ``w`` [N, K] (BF16 from the checkpoint, any device) into this view on its card -- Basalt's rule. The pack's working
        set (float32 / int64 chunks of 4096 rows) lives OUTSIDE the load's tag pool (``pdflip_memory_saver.outside_tag_pool``: a
        fresh pool deleted on the way out -- a transient born in a tag pool stays there as a dead segment for the whole boot);
        only the codes and the scales are copied into the parameters, which exist already."""
        if tuple(w.shape) != (self.n, self.k):
            raise ValueError(f"MXFP8 {self.name}: weight {tuple(w.shape)} against [{self.n}, {self.k}]")
        ctx = contextlib.nullcontext()
        if self.codes.is_cuda:
            try:
                from flliper.srt.managers.pdflip_memory_saver import outside_tag_pool

                ctx = outside_tag_pool("ml5-mxfp8-pack")
            except Exception:  # noqa: BLE001 -- no pdflip memory saver in this build: the ordinary allocator
                ctx = contextlib.nullcontext()
        per = self.k // MX_BLOCK
        self._smax = None
        # chunks of whole 128-row tiles of at most ~4 M values: the blocked scales of a chunk are one contiguous run of the
        # whole layout, and the working set (float64 / int64 temporaries) stays ~0.15 GiB even for the head
        step = max(128, (4 << 20) // self.k // 128 * 128)
        with ctx:
            for r0 in range(0, self.n, step):
                r1 = min(self.n, r0 + step)
                s = None if release_scales is None else release_scales[r0:r1]
                codes, sb = pack_mxfp8(w[r0:r1], s, chunk_rows=r1 - r0, device=self.codes.device)
                if self.act != "e4m3" and int(sb.max()) > W16_SCALE_BYTE_MAX:
                    raise ValueError(f"MXFP8 {self.name}: a block scale of 2^{int(sb.max()) - 127} (rows {r0}..{r1}) -- the W8A16 decode "
                                     f"kernels hold blocks up to 2^{W16_SCALE_BYTE_MAX - 127} exactly")
                self.codes[r0:r1].copy_(codes)
                self.sw[r0 * per:r1 * per].copy_(swizzle_128x4(sb))
                del codes, sb


class MxCat:
    """The GDP mixer's fused input projection: the MXFP8 rows [q | k | v | gate] and the BF16 rows [decay | beta] that stay as
    shipped (Basalt: gdp_in MXFP8, gdp_ab BF16) -- one output [T, N_mx + N_bf16] as the BF16 ``w_in`` gave it."""

    __slots__ = ("mx", "tail")

    def __init__(self, mx: MxView, tail: torch.Tensor):
        self.mx, self.tail = mx, tail


# the activations of the last input, for the projections that read the same rows (SDSA q / k / v; the GDP torch path)
_LAST: dict = {"ref": None, "key": None, "val": None}


def _act_for(x: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The activations of ``x`` (rows ``x2``): computed once while the SAME tensor object, unchanged (its version counter), is
    asked again -- the caller's object, alive, so its storage cannot have been handed to another tensor meanwhile."""
    import weakref

    try:
        ver = x._version
    except RuntimeError:            # an inference tensor tracks no version: no reuse, the activations every time
        return act_quant_sw(x2)
    # the capture state is part of the key: activations quantised eagerly are never read by a captured GEMM (a replay would read
    # bytes no replayed kernel wrote), nor the other way round
    capturing = bool(x2.is_cuda and torch.cuda.is_current_stream_capturing())
    key = (ver, tuple(x2.shape), tuple(x2.stride()), x2.dtype, x2.data_ptr(), capturing)
    ref = _LAST["ref"]
    if ref is not None and ref() is x and _LAST["key"] == key:
        return _LAST["val"]
    val = act_quant_sw(x2)
    try:
        _LAST["ref"], _LAST["key"], _LAST["val"] = weakref.ref(x), key, val
    except TypeError:
        _LAST["ref"] = None
    return val


def reset_activation_cache() -> None:
    _LAST["ref"] = _LAST["key"] = _LAST["val"] = None


_B12X_OFF: dict = {}       # (n, k, m) -> why b12x failed (the shape runs on torch's scaled_mm from then on, named once)


def _gemm(xq: torch.Tensor, xsw: torch.Tensor, mx: MxView) -> torch.Tensor:
    m = int(xq.shape[0])
    wt = mx.codes.view(torch.float8_e4m3fn).t()
    if m <= decode_rows_max() and (mx.n, mx.k, m) not in _B12X_OFF:
        try:
            from flashinfer.gemm import mm_mxfp8

            return mm_mxfp8(xq, wt, xsw, mx.sw, out_dtype=torch.bfloat16, backend="b12x")
        except Exception as exc:  # noqa: BLE001 -- the shape falls back, named once (never inside a capture: warmup is eager)
            import logging

            _B12X_OFF[(mx.n, mx.k, m)] = f"{type(exc).__name__}: {exc}"
            logging.getLogger(__name__).warning("ML5-MXFP8 b12x refused [%d x %d] at %d rows (%s): torch scaled_mm for it",
                                                mx.n, mx.k, m, _B12X_OFF[(mx.n, mx.k, m)][:200])
    from torch.nn.functional import ScalingType, SwizzleType, scaled_mm

    e8 = torch.float8_e8m0fnu
    return scaled_mm(xq, wt, xsw.view(e8), ScalingType.BlockWise1x32, mx.sw.view(e8), ScalingType.BlockWise1x32,
                     swizzle_a=SwizzleType.SWIZZLE_32_4_4, swizzle_b=SwizzleType.SWIZZLE_32_4_4, output_dtype=torch.bfloat16)


@contextlib.contextmanager
def _ieee_fp32():
    """float32 matmuls as IEEE float32 (no TF32) for the references: a TF32 reference would carry 10-bit products."""
    m = torch.backends.cuda.matmul
    old = m.allow_tf32
    m.allow_tf32 = False
    try:
        yield
    finally:
        m.allow_tf32 = old


def linear_ref(x2: torch.Tensor, mx: MxView) -> torch.Tensor:
    """The W8A8 product (FLLIPER_ML5_MXFP8_ACT=e4m3), in float32 on any device (CPU tests): Basalt's E4M3 activations x the packed
    weight."""
    c, s = act_quant_ref(x2)
    xd = dequant_mxfp8(c, s, torch.float32)
    with _ieee_fp32():
        return (xd @ mx.dequant(torch.float32).t()).to(torch.bfloat16)


def linear_ref16(x2: torch.Tensor, mx: MxView) -> torch.Tensor:
    """The W8A16 product in float32 on any device: the BF16 rows (an activation of another dtype rounded to BF16 first, as the card
    does) x the exactly dequantised weight -- exact products, float32 sums, the BF16 output."""
    with _ieee_fp32():
        return (x2.to(torch.bfloat16).to(torch.float32) @ mx.dequant(torch.float32).t()).to(torch.bfloat16)


# --------------------------------------------------------------------------------------------------------------------------
# W8A16 (the decided activations): the decode window in one kernel, the prefill through the booked unpack scratch + cuBLASLt
# --------------------------------------------------------------------------------------------------------------------------
#: the named host item the planner books the unpack scratch as (formhp_construct._ml5_plan_profile, phase "load"; the
#: scratch). It is made in the boot's MXFP8 selftest block (:func:`w16_scratch_make`), before that
#: selftest measures what it leaves.
W16_SCRATCH_ITEM = "ML5 W8A16 unpack scratch (the prefill's BF16 weight rows, one a card)"
W16_SCRATCH_PHASE = "load"
#: the cap of the scratch (MiB): a projection larger than the scratch is unpacked and multiplied in row chunks (the head; the GDP input)
W16_SCRATCH_MIB_DEFAULT = 72
#: {device index: {"buf": flat BF16, "owner": the stream that used it last, "ev": an event behind its last use, "busy": held right now}}
_W16_BUF: dict = {}
_W16_LOCK = threading.Lock()
_W16_SAID: set = set()


def _say_once(key: str, msg: str, *args) -> None:
    if key not in _W16_SAID:
        _W16_SAID.add(key)
        import logging

        logging.getLogger(__name__).info(msg, *args)


#: the named host item the planner books the decode GEMV's split-K workspaces as (formhp_construct.ml5_w16_sk_item, phase "load"):
#: made at load (kernels.ops.gemm.ml5_w8a16.sk_make) for every W8A16 projection of the
#: host's text model (the boot's MXFP8 selftest block) and of the MTP head (its construction), ONE rule (ml5_w8a16.sk_bytes) for both sides
W16_SK_ITEM = "ML5 W8A16 decode GEMV split-K workspaces (one buffer a card)"


DECODE_KERNELS = ("mmv", "gemv", "tile")


def decode_kernel() -> str:
    """The decode window's W8A16 kernel (decode at W8A8's level), FLLIPER_ML5_W8A16_DECODE_KERNEL: "mmv" (default:
    jit_kernel.ml5_w8a16_mmv, the weights streamed into registers, adapted from Basalt's decode kernel), "gemv" (the tree's tuned FP8 GEMV
    with the MX block scales, kernels.ops.gemm.ml5_w8a16.gemv) or "tile" (ml5_w8a16.w8a16, the first W8A16 kernel)."""
    v = str(os.environ.get("FLLIPER_ML5_W8A16_DECODE_KERNEL", "mmv") or "mmv").strip().lower()
    if v not in DECODE_KERNELS:
        raise ValueError(f"FLLIPER_ML5_W8A16_DECODE_KERNEL={v!r}: one of {DECODE_KERNELS}")
    return v


def decode_way(x2: torch.Tensor, w: "MxView", kern: Optional[str] = None) -> str:
    """The decode kernel that serves ``x2`` (BF16 rows) x ``w``: ``kern`` (default :func:`decode_kernel`) where it runs, else the tile
    kernel, which takes every shape -- a card or an operand the chosen kernel cannot take is named once. ONE rule for the product, the
    selftest's line and the compile probe."""
    kern = decode_kernel() if kern is None else kern
    if kern == "mmv":
        from flliper.jit_kernel import ml5_w8a16_mmv as K

        why = K.unfit_device(w.codes.device)
        if why is None and not K.fits(x2, w.codes):
            why = f"rows {tuple(x2.shape)} (stride {tuple(x2.stride())}) x [{w.n} x {w.k}] (spans of 128 K, 32-byte rows)"
        if why is None:
            return "mmv"
        _say_once(f"mmv:{why}", "ML5-W8A16 decode kernel: the register-streaming kernel cannot take this (%s): the tile kernel serves it", why)
        return "tile"
    if kern == "gemv" and _w16_kernels().gemv_fits(x2, w.codes):
        return "gemv"
    return "tile"


def _decode_product(x2: torch.Tensor, w: "MxView", way: str) -> torch.Tensor:
    if way == "mmv":
        from flliper.jit_kernel import ml5_w8a16_mmv as K

        return K.mmv(x2, w.codes, w.sw)
    W = _w16_kernels()
    return W.gemv(x2, w.codes, w.sw) if way == "gemv" else W.w8a16(x2, w.codes, w.sw)


def w16_scratch_cap_mib() -> int:
    """FLLIPER_ML5_W8A16_SCRATCH_MIB (default :data:`W16_SCRATCH_MIB_DEFAULT`; 0 = no scratch: the prefill's rows run as the W8A16
    kernel's 64-row blocks)."""
    return max(0, int(os.environ.get("FLLIPER_ML5_W8A16_SCRATCH_MIB", str(W16_SCRATCH_MIB_DEFAULT)) or 0))


def w16_scratch_bytes(shapes) -> Tuple[int, str]:
    """(bytes, why) of the unpack scratch for the MXFP8 projections ``shapes`` ([(N, K)] -- every one except the head, which is always
    multiplied in row chunks): the largest N x K BF16 values, at most the cap, in whole MiB; 0 when no part computes W8A16, the cap is 0
    or there is no shape. ONE rule for the planner (the meta declaration's shapes) and the card (the bound views' shapes)."""
    if not any_act("bf16"):
        return 0, "no MXFP8 part with BF16 activations (FLLIPER_ML5_MXFP8_ACT / _MTP_ACT=e4m3, or the parts off)"
    cap = w16_scratch_cap_mib() << 20
    if cap <= 0:
        return 0, "FLLIPER_ML5_W8A16_SCRATCH_MIB=0 (the prefill's rows as 64-row blocks of the W8A16 kernel)"
    big = max((int(n) * int(k) * 2 for n, k in shapes), default=0)
    if big <= 0:
        return 0, "no MXFP8 projection besides the head"
    nb = min(cap, -(-big // (1 << 20)) << 20)
    return nb, (f"{nb >> 20} MiB: the largest projection's BF16 rows {big / 2**20:.1f} MiB, cap {cap >> 20} MiB "
                "(FLLIPER_ML5_W8A16_SCRATCH_MIB); larger ones in row chunks")


def w16_scratch_make(device, nbytes: int) -> Optional[torch.Tensor]:
    """The persistent unpack scratch of ``device`` (made once: ``nbytes`` of BF16; None for 0)."""
    if int(nbytes) <= 0:
        return None
    dev = torch.device(device)
    key = int(dev.index or 0) if dev.type == "cuda" else -1
    ent = _W16_BUF.get(key)
    if ent is None:
        ent = _W16_BUF[key] = {"buf": torch.empty(int(nbytes) // 2, dtype=torch.bfloat16, device=dev), "owner": None, "ev": None,
                               "busy": False, "handoffs": 0}
    return ent["buf"]


def w16_scratch_drop_for_tests() -> None:
    _W16_BUF.clear()
    _W16_SAID.clear()


def _w16_key(dev: torch.device) -> int:
    return int(dev.index or 0) if dev.type == "cuda" else -1


def w16_scratch_acquire(device) -> Tuple[Optional[torch.Tensor], str]:
    """(the scratch of ``device`` for the CURRENT stream, held until :func:`w16_scratch_release`, or None, why not). A stream other than
    the last user's first waits for that user's event (no copy, stream order). None in a capture (a graph never holds the scratch: its
    replay could meet an eager user on another stream) and while another caller holds it -- that product runs as 64-row blocks."""
    dev = torch.device(device)
    ent = _W16_BUF.get(_w16_key(dev))
    if ent is None:
        return None, "no unpack scratch on this card"
    if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None, "a capture (a graph never holds the unpack scratch)"
    with _W16_LOCK:
        if ent["busy"]:
            return None, "the unpack scratch is held by another caller"
        if dev.type != "cuda":
            ent["busy"] = True
            return ent["buf"], ""
        st = torch.cuda.current_stream(dev)
        h = int(st.cuda_stream)
        if ent["owner"] is not None and ent["owner"] != h:
            if ent["ev"] is not None:
                st.wait_event(ent["ev"])                 # behind everything the last user queued on the scratch
            ent["handoffs"] = int(ent["handoffs"]) + 1
            _say_once(f"handoff:{ent['owner']}:{h}", "ML5-W8A16 the unpack scratch passes from stream %#x to stream %#x behind the first "
                      "one's last use (an event wait, no copy)", int(ent["owner"]), h)
        ent["owner"] = h
        ent["busy"] = True
    return ent["buf"], ""


def w16_scratch_release(device) -> None:
    """Ends the hold of :func:`w16_scratch_acquire`: an event is recorded behind the products just queued, then the scratch is free."""
    dev = torch.device(device)
    ent = _W16_BUF.get(_w16_key(dev))
    if ent is None:
        return
    try:
        if dev.type == "cuda":
            if ent["ev"] is None:
                ent["ev"] = torch.cuda.Event()
            ent["ev"].record(torch.cuda.current_stream(dev))
    finally:
        with _W16_LOCK:
            ent["busy"] = False


def _w16_kernels():
    from flliper.kernels.ops.gemm import ml5_w8a16 as W

    return W


def _w16_on_card(x2: torch.Tensor, w: MxView) -> bool:
    if x2.is_cuda and w.codes.is_cuda:
        return True
    return _interpreting() and not x2.is_cuda and not w.codes.is_cuda      # the interpreter: the CPU tests of the wiring


def _w16_chunks(n: int, rows_fit: int):
    """[r0, r1) row chunks of a weight of ``n`` rows in a scratch of ``rows_fit`` rows (a multiple of 128): as few as fit, of equal size
    (128-row multiples), the last one shorter."""
    if rows_fit >= n:
        return [(0, n)]
    parts = -(-n // rows_fit)
    while True:
        step = -(-(-(-n // parts)) // 128) * 128          # ceil(n / parts), up to a multiple of 128
        if step <= rows_fit:
            break
        parts += 1
    return [(r0, min(n, r0 + step)) for r0 in range(0, n, step)]


#: the prefill's W8A16 product (more rows than a decode window): "cublas" = the weight unpacked into the booked scratch + cuBLASLt's BF16 GEMM
#: (FP32 sums); the other two read the weight as stored (jit_kernel.ml5_w8a16_f16gemm): "f16" = FP16 sums folded into FP32; "halves" = every BF16
#: activation as the EXACT sum of two E4M3 numbers, both products into the same FP32 sums (no activation rounded, W8A16 to the last bit of the sums).
#: The decision (22.12., after the bench window: "ok anschalten"): "halves" is what a server takes. The acceptance in one boot (c9, 22.12., off / on alternating):
#: cold 59k 5.107 -> 4.645 s (median of 6 an arm, 6 of 6 pairs, spans apart), 209k 19.8 -> 18.3 s; its error against the exact product is 0.85 of the BF16
#: GEMM's on the median of 175 projections and at none larger. FP16 sums gained 2 % and are not taken. The runtime switch file turns it in a running server
#: (formhp_pf2b_switches.NAMES)
PREFILL_KERNELS = ("cublas", "f16", "halves")
PREFILL_KERNEL = "halves"
#: the way of the last product the server asked for by its switch ("unpack" = cublas), None = none yet: a change is said once
_PREFILL_WAY: list = [None]


def prefill_kernel() -> str:
    """The prefill's W8A16 kernel: FLLIPER_ML5_W8A16_PREFILL_KERNEL, one of :data:`PREFILL_KERNELS`. The switch file sets it in a running server:
    another word is named once and counts as the default (:data:`PREFILL_KERNEL`), it stops no request."""
    v = str(os.environ.get("FLLIPER_ML5_W8A16_PREFILL_KERNEL", "") or PREFILL_KERNEL).strip().lower()
    if v not in PREFILL_KERNELS:
        _say_once(f"prefill_kernel:{v}", "ML5-F16 PREFILL FLLIPER_ML5_W8A16_PREFILL_KERNEL=%s is none of %s: %s", v, PREFILL_KERNELS, PREFILL_KERNEL)
        return PREFILL_KERNEL
    return v


def prefill_fold() -> int:
    """K values an FP16 partial sum of the prefill holds (FLLIPER_ML5_W8A16_PREFILL_FOLD, one of ml5_w8a16_f16gemm.FOLDS)."""
    from flliper.jit_kernel import ml5_w8a16_f16gemm as G

    v = str(os.environ.get("FLLIPER_ML5_W8A16_PREFILL_FOLD", "") or G.FOLD).strip()
    if v not in {str(f) for f in G.FOLDS}:
        _say_once(f"prefill_fold:{v}", "ML5-F16 PREFILL FLLIPER_ML5_W8A16_PREFILL_FOLD=%s is none of %s: %d", v, G.FOLDS, G.FOLD)
        return G.FOLD
    return int(v)


def prefill_keeps_bf16(label: str) -> bool:
    """Is the projection ``label`` named in FLLIPER_ML5_W8A16_PREFILL_BF16 (comma-separated patterns, fnmatch): it stays on the BF16 GEMM."""
    pats = [q.strip() for q in str(os.environ.get("FLLIPER_ML5_W8A16_PREFILL_BF16", "") or "").split(",") if q.strip()]
    return any(fnmatch.fnmatchcase(label, q) for q in pats)


class F16Counts:
    """The prefill kernels' failure counters of one card: two int32 a projection -- blocks computed AGAIN with FP32 sums because an FP16 partial sum was
    not finite; and what was not finite by its activations: such blocks ("f16"), such rows ("halves"). The kernels only write them then; :meth:`tick` copies them
    to the host every :data:`EVERY` products behind an event (no wait) and names what moved."""

    CAP, EVERY = 1024, 2048

    def __init__(self, device):
        dev = torch.device(device)
        self.card = torch.zeros(2 * self.CAP, dtype=torch.int32, device=dev)
        self.host = torch.zeros(2 * self.CAP, dtype=torch.int32, pin_memory=dev.type == "cuda")
        self.slots: dict = {}
        self.names: list = []
        self.seen = [0] * (2 * self.CAP)
        self.ev, self.products = None, 0

    def of(self, w: "MxView") -> torch.Tensor:
        got = self.slots.get(w.label)
        if got is None:
            i = min(len(self.names), self.CAP - 1)         # the last slot takes the rest
            if i == len(self.names):
                self.names.append(w.label)
            got = self.slots[w.label] = self.card[2 * i:2 * i + 2]
        return got

    def report(self) -> list:
        """[(projection, blocks again since the last report, of those with non-finite activations)] from the host copy; each named once."""
        out = []
        now = self.host.tolist()
        for i, nm in enumerate(self.names):
            a, b = now[2 * i] - self.seen[2 * i], now[2 * i + 1] - self.seen[2 * i + 1]
            if a or b:
                out.append((nm, a, b))
        self.seen = now
        if out:
            import logging

            logging.getLogger(__name__).warning(
                "ML5-F16 PREFILL %d block(s) met a non-finite FP16 partial sum and were computed again with FP32 sums; %d block(s) / row(s) hold non-finite "
                "activations: %s", sum(a for _, a, _ in out), sum(b for _, _, b in out), " ".join(f"{nm}={a}/{b}" for nm, a, b in out[:12]))
        return out

    def tick(self) -> None:
        self.products += 1
        if self.ev is not None and self.ev.query():
            self.ev = None
            self.report()
        if self.products % self.EVERY == 0 and self.ev is None and self.card.is_cuda:
            self.host.copy_(self.card, non_blocking=True)
            self.ev = torch.cuda.Event()
            self.ev.record(torch.cuda.current_stream(self.card.device))

    def read(self) -> list:
        """The counters now (waits for the card): :meth:`report`."""
        self.host.copy_(self.card)
        self.ev = None
        return self.report()


class PrefillWays:
    """Which way the prefill's products really took, one line a minute with traffic (is to be seen in the log without a measurement of its
    own): products, the widest pass and the projections a way, and the failure counters as the card has them -- copied behind an event, no wait."""

    EVERY_S = 60.0

    def __init__(self, clock=None):
        import time

        self.clock = clock or time.monotonic
        self.t0, self.ways, self.ev, self.counts = None, {}, None, None

    def note(self, way: str, label: str, rows: int, device) -> None:
        now = self.clock()
        if self.t0 is None:
            self.t0 = now
        e = self.ways.setdefault(way, [0, 0, {}])
        e[0] += 1
        e[1] = max(e[1], rows)
        e[2][label] = e[2].get(label, 0) + 1
        if self.ev is not None:
            if self.ev.query():
                self.say(now)
        elif now - self.t0 >= self.EVERY_S:
            self.counts = _F16_COUNTS.get(_w16_key(torch.device(device)))
            if self.counts is None or not self.counts.card.is_cuda:
                self.say(now)
            else:
                self.counts.host.copy_(self.counts.card, non_blocking=True)
                self.ev = torch.cuda.Event()
                self.ev.record(torch.cuda.current_stream(self.counts.card.device))

    def say(self, now: float) -> str:
        import logging

        from flliper.srt.layers.moe.ml5_experts_way import minute as experts

        c = self.counts.host.view(-1, 2).sum(0).tolist() if self.counts is not None else [0, 0]
        txt = "; ".join(f"{'cublas' if w == 'unpack' else w} {n} products of {len(ls)} projections (each up to {max(ls.values())}x, up to {r} rows)"
                        for w, (n, r, ls) in sorted(self.ways.items(), key=lambda kv: -kv[1][0]))
        line = f"ML5-W8A16 PREFILL last {now - self.t0:.0f} s: {txt} | since boot: {c[1]} non-finite activation row(s) / block(s), {c[0]} block(s) computed again{experts()}"
        logging.getLogger(__name__).info("%s", line)
        self.t0, self.ways, self.ev = now, {}, None
        return line


_PREFILL_WAYS = PrefillWays()

_F16_COUNTS: dict = {}


def f16_counts(device) -> F16Counts:
    """The counters of ``device`` (made once)."""
    dev = torch.device(device)
    key = _w16_key(dev)
    if key not in _F16_COUNTS:
        _F16_COUNTS[key] = F16Counts(dev)
    return _F16_COUNTS[key]


def f16_unfit(x2: torch.Tensor, w: MxView, scratch: torch.Tensor) -> Optional[str]:
    """Why the FP16 prefill kernel does not take this product (None = it does)."""
    from flliper.jit_kernel import ml5_w8a16_f16gemm as G

    if prefill_keeps_bf16(w.label):
        return "named in FLLIPER_ML5_W8A16_PREFILL_BF16"
    return G.unfit_device(x2.device) or G.unfit(x2, w.codes, w.sw, int(scratch.numel()) * 2)


def _f16_product(x2: torch.Tensor, w: MxView, scratch: torch.Tensor, way: str = "f16") -> torch.Tensor:
    """The product of jit_kernel.ml5_w8a16_f16gemm: ``way`` "f16" (FP16 sums, :func:`prefill_fold`) or "halves"."""
    from flliper.jit_kernel import ml5_w8a16_f16gemm as G

    c = f16_counts(x2.device)
    y = G.gemm(x2, w.codes, w.sw, w.smax(), scratch, c.of(w), G.HALVES if way == "halves" else prefill_fold())
    c.tick()
    return y


def _bf16_product(x2: torch.Tensor, w: MxView, buf: torch.Tensor) -> torch.Tensor:
    """The prefill's product with FP32 sums: the weight unpacked into the scratch ``buf`` (row chunks when it is larger), cuBLASLt's BF16 GEMM."""
    W = _w16_kernels()
    rows_fit = int(buf.numel()) // w.k // 128 * 128
    if rows_fit < 128:
        raise RuntimeError(f"ML5-W8A16 {w.name}: the unpack scratch ({int(buf.numel()) * 2} B) holds less than 128 rows of K={w.k}")
    chunks = _w16_chunks(w.n, rows_fit)
    if len(chunks) == 1:
        wb = W.unpack_bf16(w.codes, w.sw, buf, 0, w.n)
        return torch.mm(x2, wb.t())
    y = torch.empty((int(x2.shape[0]), w.n), dtype=torch.bfloat16, device=x2.device)
    for r0, r1 in chunks:
        wb = W.unpack_bf16(w.codes, w.sw, buf, r0, r1)
        torch.mm(x2, wb.t(), out=y[:, r0:r1])
    return y


def _prefill_shadow(x2: torch.Tensor, w: MxView, y: torch.Tensor, way: str, buf: torch.Tensor) -> None:
    """The measuring mode (flliper.srt.ml5_prefill_shadow; off by default): the other kernel and the exact product beside what the server used."""
    from flliper.jit_kernel import ml5_w8a16_f16gemm as G
    from flliper.srt import ml5_prefill_shadow as S

    why = G.unfit_device(x2.device) or G.unfit(x2, w.codes, w.sw, int(buf.numel()) * 2)
    if why is not None:
        _say_once(f"shadow:{w.label}:{why}", "ML5-PREFILL-SHADOW %s not looked at: %s", w.label, why)
        return
    S.look(x2, w, y, way, lambda rows, other: _bf16_product(rows, w, buf) if other == "unpack" else _f16_product(rows, w, buf, other))


def w16_product(x2: torch.Tensor, w: MxView, how: Optional[str] = None) -> torch.Tensor:
    """The W8A16 product ``x2`` [M, K] (BF16 rows; another dtype is rounded to BF16 first) x ``w`` -> [M, N] BF16 on the card:
    M <= :func:`decode_rows_max` (at most the kernel's ROWS_MAX) in the W8A16 kernel; above, the weight dequantised into the booked unpack
    scratch (row chunks when it is larger) and cuBLASLt's BF16 GEMM -- or, by :func:`prefill_kernel`, one of the two kernels that read the weight as
    stored, the same scratch for their activations; without the scratch (none made, held, ``how="blocks"``) the
    tile kernel's 64-row blocks. The decode window's kernel: :func:`decode_way`. ``how`` forces a way (the selftest, the bench): "kernel"
    (the decode kernel) | one of :data:`DECODE_KERNELS` | "unpack" | "f16" | "halves" | "blocks"."""
    W = _w16_kernels()
    if x2.dtype != torch.bfloat16:
        x2 = x2.to(torch.bfloat16)
    x2 = x2.contiguous()
    m = int(x2.shape[0])
    small = m <= min(decode_rows_max(), W.ROWS_MAX)
    if how in ("kernel",) + DECODE_KERNELS or (how is None and small):
        return _decode_product(x2, w, decode_way(x2, w, how if how in DECODE_KERNELS else None))
    buf, why = (None, "forced 64-row blocks") if how == "blocks" else w16_scratch_acquire(x2.device)
    if buf is None:
        if how in ("unpack", "f16", "halves"):
            raise RuntimeError(f"ML5-W8A16 {w.name}: the {how} way was asked for, {why}")
        _say_once(f"blocks:{why}", "ML5-W8A16 %s: products of more than %d rows run as 64-row blocks of the W8A16 kernel (the same values; "
                  "only the float32 sums' order differs)", why, min(decode_rows_max(), W.ROWS_MAX))
        return W.w8a16(x2, w.codes, w.sw)
    try:
        way = "unpack"
        want = prefill_kernel() if how is None else how
        if want in ("f16", "halves"):
            off = f16_unfit(x2, w, buf)
            if off is None:
                way = want
            elif how is not None:
                raise RuntimeError(f"ML5-W8A16 {w.label}: the {how} way was asked for: {off}")
            else:
                _say_once(f"f16:{w.label}:{off}", "ML5-F16 PREFILL %s stays on the BF16 GEMM (FP32 sums): %s", w.label, off)
        y = _bf16_product(x2, w, buf) if way == "unpack" else _f16_product(x2, w, buf, way)
        if how is None and way != _PREFILL_WAY[0] and way == ("unpack" if want == "cublas" else want):
            # the log's proof that a switch took effect: one line at the first product a way really computed (a projection kept on the BF16 GEMM is none)
            import logging

            logging.getLogger(__name__).info("ML5-W8A16 PREFILL the products are computed by %s now (%s; first: %s, %d rows)", want,
                                             "the first of this process" if _PREFILL_WAY[0] is None else f"before: {_PREFILL_WAY[0]}", w.label, m)
            _PREFILL_WAY[0] = way
        if how is None:
            _PREFILL_WAYS.note(way, w.label, m, x2.device)
        if how is None and os.environ.get("FLLIPER_ML5_PREFILL_SHADOW", "0") not in ("", "0"):
            _prefill_shadow(x2, w, y, way, buf)
        return y
    finally:
        w16_scratch_release(x2.device)


def mx_linear(x: torch.Tensor, w, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """F.linear for an MXFP8 weight (:class:`MxView`) or the fused GDP projection (:class:`MxCat`). The view's activations decide:
    "bf16" (default) = W8A16 (func:`w16_product`; elsewhere :func:`linear_ref16`); "e4m3" (named switch) = W8A8
    (b12x up to :func:`decode_rows_max` rows, torch scaled_mm above; elsewhere :func:`linear_ref`). Output BF16 (as the BF16 weights
    gave it), in the input's dtype when that is float32 / float16."""
    if isinstance(w, MxCat):
        y = torch.cat((mx_linear(x, w.mx), torch.nn.functional.linear(x.to(w.tail.dtype), w.tail)), dim=-1)
        return y if bias is None else y + bias
    k = int(x.shape[-1])
    lead = tuple(x.shape[:-1])
    x2 = x.reshape(-1, k)
    if int(x2.shape[0]) == 0:
        y = torch.empty((0, w.n), dtype=torch.bfloat16, device=x.device)
    elif w.act != "e4m3":
        y = w16_product(x2, w) if _w16_on_card(x2, w) else linear_ref16(x2, w)
    elif x2.is_cuda and w.codes.is_cuda:
        xq, xsw = _act_for(x, x2)
        y = _gemm(xq, xsw, w)
    else:
        y = linear_ref(x2, w)
    if bias is not None:
        y = y + bias
    if x.dtype in (torch.float32, torch.float16):
        y = y.to(x.dtype)
    return y.reshape(*lead, w.n)


def mx_linear_relu2(h: torch.Tensor, w: "MxView", clamp: float, round_first: bool, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """v100 p3 (e): ``mx_linear(clamped_relu2(h, clamp, round_first), w)`` with the activation computed inside the quantisation of the
    GEMM's input (:func:`act_relu2_quant_sw`) -- on the card only (the caller checks); the same codes, scales and GEMM, so the same
    output. Output as :func:`mx_linear` gives it for the activation's dtype (= ``h``'s). ONLY for E4M3 activations (the named W8A8
    switch): with BF16 activations the caller computes the activation in BF16 and calls :func:`mx_linear`
    (models.mistral_large_5._relu2_linear)."""
    if w.act != "e4m3":
        raise ValueError(f"mx_linear_relu2 {w.name}: activations {w.act!r} -- the fused E4M3 quantisation is the W8A8 path only")
    k = int(h.shape[-1])
    lead = tuple(h.shape[:-1])
    h2 = h.reshape(-1, k)
    if int(h2.shape[0]) == 0:
        y = torch.empty((0, w.n), dtype=torch.bfloat16, device=h.device)
    else:
        xq, xsw = act_relu2_quant_sw(h2, clamp, round_first)
        y = _gemm(xq, xsw, w)
    if bias is not None:
        y = y + bias
    if h.dtype in (torch.float32, torch.float16):
        y = y.to(h.dtype)
    return y.reshape(*lead, w.n)


#: the selftest's rows: W8A16 -- the decode kernel's row tiles (8 / 16 / 32 / 64) and a prefill chunk (the unpack scratch + cuBLASLt); W8A8 --
#: a decode window (b12x) and a prefill chunk (torch scaled_mm)
SELFTEST_ROWS_W16 = (4, 16, 32, 64, 256)
SELFTEST_ROWS_W8 = (4, 256)
#: the FP16 prefill kernel's rows in the selftest (three activation tiles, the last one partly filled)
SELFTEST_ROWS_F16 = 300


def _selftest_way(v: MxView, x: torch.Tensor) -> str:
    """The way :func:`mx_linear` takes for ``x`` (named in the selftest line; "ref" off the card: the float32 arithmetic)."""
    m = int(x.shape[0])
    if v.act == "e4m3":
        if not (x.is_cuda and v.codes.is_cuda):
            return "ref"
        return "b12x" if m <= decode_rows_max() else "scaled_mm"
    if not _w16_on_card(x, v):
        return "ref"
    W = _w16_kernels()
    if m <= min(decode_rows_max(), W.ROWS_MAX):
        return decode_way(x.to(torch.bfloat16).contiguous(), v)
    ent = _W16_BUF.get(_w16_key(v.codes.device))
    if ent is not None and prefill_kernel() != "cublas" and f16_unfit(x.to(torch.bfloat16).contiguous(), v, ent["buf"]) is None:
        return prefill_kernel()
    return "unpack" if ent is not None else "blocks"


@torch.no_grad()
def selftest(views, rows=None, n_rows: int = 1024, tol: float = 5e-3) -> list:
    """The card's product of the first ``n_rows`` output rows of each view (a contiguous run of codes and blocked scales) against the
    arithmetic its activations name, in float32 on the card: W8A16 (the decided "bf16") against :func:`linear_ref16` -- the BF16 rows x the
    exactly dequantised weight, NO activation rounding -- at the W8A16 kernel's row tiles and a prefill chunk (the unpack scratch +
    cuBLASLt; and once as the kernel's 64-row blocks, the way without the scratch); W8A8 ("e4m3", named switch) against
    :func:`linear_ref` (Basalt's E4M3 activations). The tolerance contract: rel_rms below ``tol`` (W8A16: the float32 sums' order and the
    BF16 output; E4M3 activations against the BF16 reference sit near 2.5e-2 -- caught), the bit-equal share of the BF16 outputs named,
    never required. -> [(name, rows, rel_rms, bit-equal share, way)]; raises above ``tol``: a wrong layout, a broken
    kernel or 8-bit activations never serve."""
    out = []
    g = torch.Generator(device="cpu").manual_seed(1220)
    blocks_done = False
    for v in views:
        n = min(v.n, n_rows)
        sub = MxView(v.codes[:n], v.sw[:n * (v.k // MX_BLOCK)], v.rule, v.name, act=v.act)
        w16 = sub.act != "e4m3"
        todo = [(m, None) for m in (rows or (SELFTEST_ROWS_W16 if w16 else SELFTEST_ROWS_W8))]
        if w16 and not blocks_done:
            todo.append((max(m for m, _ in todo), "blocks"))      # the way without the scratch (a capture, a second caller), once
            blocks_done = True
        if w16 and rows is None and _f16_here(v.codes.device):
            todo += [(SELFTEST_ROWS_F16, "f16"), (SELFTEST_ROWS_F16, "halves")]     # whichever way the switch names: it can be turned while serving
        for m, how in todo:
            # float32 BY NAME, then bf16: the loader runs this inside set_default_torch_dtype(bf16) -- a bare randn drew bf16 rows by
            # bf16 Box-Muller there (other values than in a test; g1c audit)
            x = torch.randn(m, v.k, generator=g, dtype=torch.float32).to(device=v.codes.device, dtype=torch.bfloat16)
            if how is not None and not _w16_on_card(x, sub):
                continue                                           # off the card there is no other way: the reference IS the product
            if how is not None:
                y16 = w16_product(x, sub, how=how)
                way = how
            elif w16 and m <= min(decode_rows_max(), _w16_kernels().ROWS_MAX) and _w16_on_card(x, v):
                # the FULL view: the decode kernel at its real configuration (its split-K workspace made at load), the first n columns checked
                y16 = mx_linear(x, v)[:, :n].contiguous()
                way = _selftest_way(v, x)
            else:
                y16 = mx_linear(x, sub)
                way = _selftest_way(sub, x)
            ref16 = linear_ref16(x, sub) if w16 else linear_ref(x, sub)
            y, ref = y16.float(), ref16.float()
            rel = float(((y - ref).norm() / ref.norm().clamp_min(1e-30)).item())
            same = float((y16.view(torch.int16) == ref16.view(torch.int16)).float().mean().item())
            out.append((v.name, m, rel, same, way))
            if not rel < tol:
                raise RuntimeError(f"ML5-MXFP8 SELFTEST {v.name} [{v.n} x {v.k}] at {m} rows ({way}): rel_rms {rel:.3e} against "
                                   + ("the BF16 rows x the dequantised weight (W8A16" if w16 else "Basalt's W8A8 arithmetic (")
                                   + f", limit {tol:g}) -- the card's MXFP8 product is wrong; FLLIPER_ML5_MXFP8=0 is the BF16 model as "
                                   "shipped")
    reset_activation_cache()
    if any(way in ("f16", "halves") for *_, way in out):
        again = f16_counts(views[0].codes.device).read()
        if again:
            raise RuntimeError(f"ML5-F16 PREFILL SELFTEST: non-finite FP16 partial sums on Gaussian rows: {again} (their blocks were computed again with "
                               "FP32 sums) -- the bound on a partial sum does not hold; FLLIPER_ML5_W8A16_PREFILL_KERNEL=cublas")
    return out


def _f16_here(device) -> bool:
    """Can the FP16 prefill kernel run on ``device``, its scratch made?"""
    from flliper.jit_kernel import ml5_w8a16_f16gemm as G

    dev = torch.device(device)
    return G.unfit_device(dev) is None and _W16_BUF.get(_w16_key(dev)) is not None


@torch.no_grad()
def f16_boot_text(views) -> str:
    """The boot line of the FP16 prefill: the way the prefill takes now, and for EVERY projection the largest partial sum any activations can make
    (jit_kernel.ml5_w8a16_f16gemm.bound: from the weights alone) against FP16's largest value; raises when one does not fit."""
    from flliper.jit_kernel import ml5_w8a16_f16gemm as G

    vs = [v for v in views if v.act != "e4m3"]
    if not vs:
        return "none (no projection with BF16 activations)"
    why = G.unfit_device(vs[0].codes.device)
    if why is not None:
        return f"not on this card: {why}"
    fold = prefill_fold()
    top = sorted(((G.bound(v.codes, v.sbytes(), v.smax(), fold), v.label) for v in vs), reverse=True)
    if not top[0][0] < G.F16_MAX:
        raise RuntimeError(f"ML5-F16 PREFILL {top[0][1]}: a partial sum of {fold} products can reach {top[0][0]:.0f}, FP16 ends at {G.F16_MAX:.0f}")
    kept = [v.label for v in vs if prefill_keeps_bf16(v.label)]
    return (f"way={prefill_kernel()} fold={fold}: the largest partial sum ANY activations can make is {top[0][0]:.0f} of {G.F16_MAX:.0f} ({top[0][1]}); "
            f"on the BF16 GEMM by name: {', '.join(kept) or 'none'}; per projection: " + " ".join(f"{nm}={b:.0f}" for b, nm in top))


@torch.no_grad()
def compile_probe(views) -> str:
    """nemochonk-1222 (main): every configuration of the decode kernel (:func:`decode_way`: the
    register-streaming kernel's variants by ml5_w8a16_mmv.config, the GEMV's by ml5_w8a16.gemv_config with its split, the tile kernel's by
    ml5_w8a16.config) at 8 / 16 / 32 / 64 rows that the decode window
    will launch for ``views`` (all the host's W8A16 projections) built and run once on the card at boot, with zero rows -- a configuration
    that does not build stops the boot here, not in a capture. The values are the selftest's business. -> the boot line's text."""
    import time as _time

    W = _w16_kernels()
    t0 = _time.monotonic()
    kern = decode_kernel()
    seen = {}
    for v in views:
        if v.act == "e4m3" or not v.codes.is_cuda:
            continue
        for m in (8, 16, 32, 64):
            if m > min(decode_rows_max(), W.ROWS_MAX) and m != 8:
                continue
            x = torch.empty((m, v.k), dtype=torch.bfloat16, device=v.codes.device)
            way = decode_way(x, v, kern)
            if way == "mmv":
                from flliper.jit_kernel import ml5_w8a16_mmv as K

                cfg = ("mmv",) + K.config(m, v.n, v.k)
            elif way == "gemv":
                bn, bk, sp, nw, ns = W.gemv_config(m, v.n, v.k, W._sm_count(v.codes.device))
                cfg = ("gemv", 16 if m <= 16 else 32 if m <= 32 else 64, bn, bk, W._splits(v.k, bk, sp)[1], nw, ns, v.k % 256 == 0)
            else:
                cfg = ("tile",) + W.config(v.n, v.k, m) + (W.decode_mode(),)
            if cfg not in seen:
                seen[cfg] = (v, m)
    for cfg, (v, m) in seen.items():
        _decode_product(torch.zeros((m, v.k), dtype=torch.bfloat16, device=v.codes.device), v, cfg[0])
    if seen:
        torch.cuda.synchronize(next(iter(seen.values()))[0].codes.device)
    return (f"{len(seen)} configurations of the decode kernel ({kern}) built and run in {_time.monotonic() - t0:.1f} s: "
            + " ".join("/".join(str(c) for c in cfg) for cfg in sorted(seen, key=str)))


def selftest_text(res) -> str:
    """The selftest's result as the boot line names it: ``name@rows/way=rel_rms(eq share)``."""
    return " ".join(f"{n}@{m}/{way}={r:.1e}(eq {s:.2f})" for n, m, r, s, way in res)


class MxHeadMethod:
    """The ``quant_method`` the logits processor calls for an MXFP8 head (``_compute_lm_head``): float32 logits of the head's product
    (:func:`mx_linear`: W8A16 by the decided activations, W8A8 under the named switch)."""

    def apply(self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = mx_linear(x, layer.weight.mx).float()
        return y if bias is None else y + bias
