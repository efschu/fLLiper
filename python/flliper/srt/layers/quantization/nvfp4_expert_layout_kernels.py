# SPDX-License-Identifier: Apache-2.0
"""GPU kernels for the NVFP4 expert layout conversions of ``nvfp4_expert_layouts`` (WP15 part B2).

``nvfp4_expert_layouts`` defines three byte layouts of an expert (native / Marlin / ggml block) and their
exact conversions as torch index operations (reference + ``impl="gather"``, ~8 full passes, ~237 ms per
prefill chunk for the 134-expert host tier). This module is the fused form: ONE pass per tensor, each
output byte computed from the source by closed-form index math, no intermediate tensors. It is generic
over (source layout, destination layout), so one kernel serves

    * Marlin -> native   the per-chunk W4A4 prefill scratch on the 5090 (``formhp_host_prefill_arith``),
                          and the sender side of a 3080 -> 5090 / 3080 -> CPU move,
    * native -> Marlin   the receiver side of a 5090 -> 3080 swap (replaces ``gptq_marlin_repack``
                          for the stacked/subset case, scales included),
    * native <-> ggml    moves to / from the CPU tier,
    * Marlin <-> ggml    CPU <-> 3080 moves in ONE permutation instead of two.

The index math is exactly that of ``nvfp4_marlin_inplace`` / ``nvfp4_expert_layouts`` (it is derived from
them: the 1024-entry weight permutation and the 64-entry scale permutation are taken from
``mi._weight_perm_cpu`` / ``mi._scale_perms`` and passed to the kernel as tables; the e4m3 <-> Marlin byte
trick is the same 256-entry LUT the gather path uses), and the tests pin every kernel bit-for-bit against
the torch reference.

Index math (N rows = output features, K = reduction elements, element (k, n)):

weights   native  u8 [N, K/2]; byte (n, j) = elem (n, 2j) | elem (n, 2j+1) << 4
          Marlin  nibble position of (k, n) in a [K/16, 16N]-nibble plane:
                    c = (n>>4)*256 + (k&15)*16 + (n&15);   P = (k>>4)*16N + (c>>10)*1024 + inv[c & 1023]
                  byte P>>1, low nibble if P is even (bytes of the int32 [K/16, 2N] tensor, little endian)
          ggml    block of 64 elements = 4 scale bytes + 32 code bytes, code byte g*8+j holds element
                  g*16+j (low) and g*16+j+8 (high) of the 16-element sub-block g
scales    native  e4m3 [Mp, Kp] in the 128x4 swizzle (rows m = a*128+i*32+j, cols c = cb*4+cc stored at
                  (((a*Kp/4+cb)*32+j)*4+i)*4+cc), zero padded
          Marlin  fp8 byte at q = c*rows+m: p1 = (q>>6)*64 + invS[q&63]; p2 = (p1>>2)*4 + swap12(p1&3)
          ggml    byte (m, c) at m*(kb/4*36) + (c>>2)*36 + (c&3)
w13       native/ggml hold [up, gate], Marlin [gate, up]: ``swap_halves`` exchanges the two row halves of
          the matrix on the way (an involution), set for w13 whenever exactly one side is Marlin.

Subsets: ``ids`` (source expert indices, a prefill wave) makes output expert i = source expert ids[i].
Everything is one launch per tensor with grid (blocks, n_experts); no host sync.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Dict, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from flliper.srt.layers.quantization import nvfp4_expert_layouts as L
from flliper.srt.layers.quantization import nvfp4_marlin_inplace as mi

NATIVE_C, MARLIN_C, GGML_C = 0, 1, 2
_CODE = {L.NATIVE: NATIVE_C, L.MARLIN: MARLIN_C, L.GGML: GGML_C}

#: formhp-i4layout-1031 SCALE_KIND (a constexpr of the scale passes; the code-nibble passes are the same for both): which block scales
#: the 36-byte ggml block and the Marlin scale field carry.
#:   SCALE_NVFP4 -- 4 e4m3 bytes per 64-value block (group 16), Marlin fp8 [K/16, N] (the WP15 B2 kernels, unchanged);
#:   SCALE_I4    -- INT4 g128 (``int4_expert_layouts``): bytes 0..3 of each 64-value block = the group's scale as fp32 (both blocks
#:                  of a 128-group carry it), Marlin bf16 [K/128, N] permuted by ``marlin_utils.get_scale_perms()[0]`` (the same
#:                  64-entry ``i + 8 j`` table as NVFP4's ``nvfp4_marlin_inplace._scale_perms``, without the fp8 byte swap);
#:                  ggml -> Marlin rounds fp32 -> bf16 to nearest even (``torch.Tensor.to(torch.bfloat16)``), Marlin -> ggml widens
#:                  exactly into both blocks. No global scale. Only the ggml <-> Marlin directions (the swap / cold ring).
SCALE_NVFP4, SCALE_I4 = 0, 1
I4_GROUP = 128

#: Triton program width (output bytes per program) of the conversion kernels, a power of two in 128..4096.
#: UNSET = per direction (:data:`DIRECTION_WEIGHT_BLOCK`, else :data:`DEFAULT_BLOCK`); a value forces that block for
#: every direction, weights and scales (sweeps). 25.10. GPU window (formb-gpu-window-1025.md "Nach Reboot 2",
#: wp15_tune2, 134-expert host tier): Marlin->native weights at 256 instead of 1024 cut the chunk conversion by 37 %
#: on the 5090 (75.6 -> 47.7 ms/48 layers) and 53 % on the 3080 (301 -> 140 ms); native->Marlin, native->ggml and
#: ggml->native are slightly WORSE at 256 on the 3080 (96-expert swap batches), the scale block (256 vs 1024) makes no
#: difference. So: Marlin->native weights 256, everything else 1024.
LAYOUT_BLOCK_ENV = "FLLIPER_FORMHP_LAYOUT_BLOCK"
DEFAULT_BLOCK = 1024
DIRECTION_WEIGHT_BLOCK = {(L.MARLIN, L.NATIVE): 256}
_BLOCK_MIN, _BLOCK_MAX = 128, 4096


def resolve_block(
    block: Optional[int] = None,
    layout_src: Optional[str] = None,
    layout_dst: Optional[str] = None,
    kind: str = "weights",
) -> int:
    """The program width for one conversion: ``block`` as given, else the env knob (forces every direction), else the
    per-direction default (weights only: :data:`DIRECTION_WEIGHT_BLOCK`), else :data:`DEFAULT_BLOCK`. Validated
    (Triton ``tl.arange`` needs a power of two); read at call time so a window can sweep it without re-importing."""
    import os

    if block is None:
        raw = os.environ.get(LAYOUT_BLOCK_ENV, "")
        if raw:
            try:
                block = int(raw)
            except ValueError:
                raise ValueError(f"{LAYOUT_BLOCK_ENV}={raw!r} is not an integer") from None
        elif kind == "weights":
            block = DIRECTION_WEIGHT_BLOCK.get((layout_src, layout_dst), DEFAULT_BLOCK)
        else:
            block = DEFAULT_BLOCK
    if block < _BLOCK_MIN or block > _BLOCK_MAX or block & (block - 1):
        raise ValueError(f"conversion block must be a power of two in {_BLOCK_MIN}..{_BLOCK_MAX}, got {block}")
    return block
GGML_BLOCK = 36

__all__ = [
    "GgmlExpertBlock",
    "convert_weights",
    "convert_scales",
    "convert_block",
    "resolve_block",
    "DEFAULT_BLOCK",
    "DIRECTION_WEIGHT_BLOCK",
    "LAYOUT_BLOCK_ENV",
    "marlin_to_native_gpu",
    "native_to_marlin_gpu",
    "native_to_ggml_gpu",
    "ggml_to_native_gpu",
    "marlin_to_ggml_gpu",
    "ggml_to_marlin_gpu",
    "ggml_i4_gate_up_to_marlin_gpu",
    "kernel_tables",
    "scale_kind_of",
    "scale_kind_for_format",
    "SCALE_NVFP4",
    "SCALE_I4",
]


# --------------------------------------------------------------------------------------
# tables (taken from the reference modules, so they cannot drift from them)
# --------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=16)
def kernel_tables(device_str: str) -> Tuple[torch.Tensor, ...]:
    """(inv_w[1024], perm_w[1024], inv_s[64], perm_s[64]) int32, (lut_e2m[256], lut_m2e[256]) uint8."""
    perm_w, inv_w = mi._weight_perms("cpu")
    perm_s, inv_s = mi._scale_perms("cpu")
    e2m, m2e = L._scale_luts()
    d = torch.device(device_str)
    i32 = lambda t: t.to(torch.int32).contiguous().to(d)
    return i32(inv_w), i32(perm_w), i32(inv_s), i32(perm_s), e2m.contiguous().to(d), m2e.contiguous().to(d)


# --------------------------------------------------------------------------------------
# device helpers
# --------------------------------------------------------------------------------------
@triton.jit
def _swap_rows(n, N, SWAP: tl.constexpr):
    if SWAP:
        h = N // 2
        return tl.where(n < h, n + h, n - h)
    else:
        return n


@triton.jit
def _marlin_pos(k, n, N, inv_ptr):
    """Nibble position of element (k, n) (n already in Marlin row order)."""
    c = (n >> 4) * 256 + (k & 15) * 16 + (n & 15)
    return (k >> 4) * (16 * N) + (c >> 10) * 1024 + tl.load(inv_ptr + (c & 1023))


@triton.jit
def _marlin_coords(P, N, perm_ptr):
    """(k, n) in Marlin row order of the nibble at position P."""
    rowlen = 16 * N
    r = P // rowlen
    rem = P - r * rowlen
    c = (rem >> 10) * 1024 + tl.load(perm_ptr + (rem & 1023))
    k = r * 16 + ((c >> 4) & 15)
    n = (c >> 8) * 16 + (c & 15)
    return k, n


@triton.jit
def _read_nibble(ptr, base, n, k, N, K, inv_ptr, mask, SRC: tl.constexpr, SWAP: tl.constexpr, GB: tl.constexpr, GH: tl.constexpr):
    """Nibble of canonical (native-order) element (n, k) of a source in layout SRC. formhp-awqway-1031: a ggml-shaped block is GB
    bytes with its 32 code bytes at GH (NVFP4 / ggml-i4: 36 / 4; the group formats' q4w16 rows: header + 32)."""
    if SRC == 0:  # native
        addr = n * (K // 2) + (k >> 1)
        sh = (k & 1) * 4
    elif SRC == 2:  # ggml
        v = k & 63
        g = v >> 4
        jj = v & 15
        addr = n * ((K // 64) * GB) + (k >> 6) * GB + GH + g * 8 + (jj & 7)
        sh = (jj >> 3) * 4
    else:  # marlin
        P = _marlin_pos(k, _swap_rows(n, N, SWAP), N, inv_ptr)
        addr = P >> 1
        sh = (P & 1) * 4
    b = tl.load(ptr + base + addr, mask=mask, other=0).to(tl.int32)
    return (b >> sh) & 0xF


@triton.jit
def _weight_part(src_ptr, dst_ptr, ids_ptr, inv_ptr, perm_ptr, N, K, src_stride, dst_stride, pid, ex, SRC: tl.constexpr,
                 DST: tl.constexpr, SWAP: tl.constexpr, HAS_IDS: tl.constexpr, BLOCK: tl.constexpr, GB: tl.constexpr,
                 GH: tl.constexpr):
    """The code bytes of program ``pid`` of expert ``ex`` (formhp-onelaunch-1029: the body of ``_convert_weight_kernel``,
    shared with ``_convert_codes_kernel``)."""
    if HAS_IDS:
        e_src = tl.load(ids_ptr + ex).to(tl.int64)
    else:
        e_src = ex.to(tl.int64)
    src_base = e_src * src_stride
    dst_base = ex.to(tl.int64) * dst_stride
    q = pid * BLOCK + tl.arange(0, BLOCK)  # output byte index inside the expert
    half_k = K // 2
    m = q < N * half_k
    if DST == 0:  # native: byte (n, j) -> elements 2j, 2j+1
        n_lo = q // half_k
        jc = q - n_lo * half_k
        k_lo = 2 * jc
        n_hi = n_lo
        k_hi = k_lo + 1
        addr = q
    elif DST == 2:  # ggml code bytes: block blk, byte qb -> elements g*16+j and g*16+j+8
        n_lo = q // half_k
        jc = q - n_lo * half_k
        blk = jc >> 5
        qb = jc & 31
        k_lo = blk * 64 + (qb >> 3) * 16 + (qb & 7)
        n_hi = n_lo
        k_hi = k_lo + 8
        addr = n_lo * ((K // 64) * GB) + blk * GB + GH + qb
    else:  # marlin: byte q -> nibble positions 2q, 2q+1
        k_lo, nm_lo = _marlin_coords(2 * q, N, perm_ptr)
        k_hi, nm_hi = _marlin_coords(2 * q + 1, N, perm_ptr)
        n_lo = _swap_rows(nm_lo, N, SWAP)
        n_hi = _swap_rows(nm_hi, N, SWAP)
        addr = q
    lo = _read_nibble(src_ptr, src_base, n_lo, k_lo, N, K, inv_ptr, m, SRC, SWAP, GB, GH)
    hi = _read_nibble(src_ptr, src_base, n_hi, k_hi, N, K, inv_ptr, m, SRC, SWAP, GB, GH)
    tl.store(dst_ptr + dst_base + addr, (lo | (hi << 4)).to(tl.uint8), mask=m)




@triton.jit
def _convert_weight_kernel(
    src_ptr,
    dst_ptr,
    ids_ptr,
    inv_ptr,
    perm_ptr,
    N,
    K,
    src_stride,
    dst_stride,
    SRC: tl.constexpr,
    DST: tl.constexpr,
    SWAP: tl.constexpr,
    HAS_IDS: tl.constexpr,
    BLOCK: tl.constexpr,
    GB: tl.constexpr = 36,
    GH: tl.constexpr = 4,
):
    _weight_part(src_ptr, dst_ptr, ids_ptr, inv_ptr, perm_ptr, N, K, src_stride, dst_stride, tl.program_id(0),
                 tl.program_id(1), SRC, DST, SWAP, HAS_IDS, BLOCK, GB, GH)


@triton.jit
def _swap12(x):
    return tl.where(x == 1, 2, tl.where(x == 2, 1, x))


@triton.jit
def _read_scale(
    ptr, base, m_c, c, rows, kb, kp4, invs_ptr, e2m_ptr, mask, SRC: tl.constexpr, DST: tl.constexpr, SWAP: tl.constexpr
):
    """Block scale at canonical (m_c, c) of a source in layout SRC, as a byte in the DST domain
    (e4m3 for native/ggml, Marlin byte for Marlin)."""
    if SRC == 0:  # swizzled native
        addr = (((((m_c >> 7) * kp4 + (c >> 2)) * 32 + (m_c & 31)) * 4 + ((m_c >> 5) & 3)) * 4) + (c & 3)
    elif SRC == 2:  # ggml
        addr = m_c * ((kb // 4) * 36) + (c >> 2) * 36 + (c & 3)
    else:  # marlin
        q = c * rows + _swap_rows(m_c, rows, SWAP)
        p1 = (q >> 6) * 64 + tl.load(invs_ptr + (q & 63))
        addr = (p1 >> 2) * 4 + _swap12(p1 & 3)
    b = tl.load(ptr + base + addr, mask=mask, other=0)
    if SRC != 1 and DST == 1:  # e4m3 -> Marlin byte
        b = tl.load(e2m_ptr + b.to(tl.int32), mask=mask, other=0)
    elif SRC == 1 and DST != 1:  # Marlin byte -> e4m3
        b = tl.load(e2m_ptr + 256 + b.to(tl.int32), mask=mask, other=0)
    return b


@triton.jit
def _scale_part(src_ptr, dst_ptr, ids_ptr, invs_ptr, perms_ptr, luts_ptr, rows, kb, kp4, dst_count, src_stride, dst_stride,
                pid, ex, SRC: tl.constexpr, DST: tl.constexpr, SWAP: tl.constexpr, HAS_IDS: tl.constexpr,
                BLOCK: tl.constexpr):
    """The block-scale bytes of program ``pid`` of expert ``ex`` (formhp-onelaunch-1029: the body of
    ``_convert_scale_kernel``, shared with ``_convert_codes_kernel``)."""
    if HAS_IDS:
        e_src = tl.load(ids_ptr + ex).to(tl.int64)
    else:
        e_src = ex.to(tl.int64)
    src_base = e_src * src_stride
    dst_base = ex.to(tl.int64) * dst_stride
    o = pid * BLOCK + tl.arange(0, BLOCK)  # dst position
    mo = o < dst_count
    valid = mo
    if DST == 0:  # swizzled native, padded [Mp, Kp]
        cc = o & 3
        i = (o >> 2) & 3
        j = (o >> 4) & 31
        t = o >> 9
        cb = t % kp4
        a = t // kp4
        m_c = a * 128 + i * 32 + j
        c = cb * 4 + cc
        valid = mo & (m_c < rows) & (c < kb)
        addr = o
    elif DST == 2:  # ggml scale bytes
        m_c = o // kb
        c = o - m_c * kb
        addr = m_c * ((kb // 4) * 36) + (c >> 2) * 36 + (c & 3)
    else:  # marlin
        p1 = (o >> 2) * 4 + _swap12(o & 3)
        q = (p1 >> 6) * 64 + tl.load(perms_ptr + (p1 & 63))
        c = q // rows
        m_marlin = q - c * rows
        m_c = _swap_rows(m_marlin, rows, SWAP)
        addr = o
    safe_m = tl.where(valid, m_c, 0)
    safe_c = tl.where(valid, c, 0)
    b = _read_scale(src_ptr, src_base, safe_m, safe_c, rows, kb, kp4, invs_ptr, luts_ptr, valid, SRC, DST, SWAP)
    b = tl.where(valid, b, 0)
    tl.store(dst_ptr + dst_base + addr, b, mask=mo)


@triton.jit
def _bf16_rne_bits(u):
    """fp32 bits (uint32) -> bf16 bits (uint32 in 0..0xFFFF), round to nearest even, NaN -> 0x7FC0 (c10::BFloat16's
    round_to_nearest_even, what ``Tensor.to(torch.bfloat16)`` does)."""
    nan = ((u & 0x7F800000) == 0x7F800000) & ((u & 0x007FFFFF) != 0)
    r = (u + (0x7FFF + ((u >> 16) & 1))) >> 16
    return tl.where(nan, 0x7FC0, r & 0xFFFF)


@triton.jit
def _scale_part_i4(src_ptr, dst_ptr, ids_ptr, invs_ptr, perms_ptr, rows, kb, dst_count, src_stride, dst_stride, pid, ex,
                   SRC: tl.constexpr, DST: tl.constexpr, SWAP: tl.constexpr, HAS_IDS: tl.constexpr, BLOCK: tl.constexpr):
    """formhp-i4layout-1031: the INT4 g128 block scales of program ``pid`` of expert ``ex`` (SCALE_I4). ``kb`` = K/16 as for
    NVFP4 (K/64 blocks = kb/4, K/128 groups = kb/8). DST Marlin: element o of the bf16 [K/128, N] field (2 bytes) from the fp32 of
    the group's first 64-block; DST ggml: element o = (row, 64-block) of the 4 scale bytes from the Marlin bf16, widened."""
    if HAS_IDS:
        e_src = tl.load(ids_ptr + ex).to(tl.int64)
    else:
        e_src = ex.to(tl.int64)
    src_base = e_src * src_stride
    dst_base = ex.to(tl.int64) * dst_stride
    o = pid * BLOCK + tl.arange(0, BLOCK)
    mo = o < dst_count
    nb64 = kb // 4
    row_bytes = nb64 * 36
    # marlin_permute_scales: the 64-wide ``scale_perm`` when a row has more than one group, else the 32-wide ``scale_perm_single``
    # (the tables hold both: [perm64 | perm32], ``i4_scale_tables``)
    single = ((kb // 8) == 1).to(tl.int32)
    pw = 64 - 32 * single
    toff = 64 * single
    if DST == 1:  # Marlin bf16 element o <- canonical (group g, row m) through the permutation
        q = (o // pw) * pw + tl.load(perms_ptr + toff + (o % pw), mask=mo, other=0)
        g = q // rows
        m_c = _swap_rows(q - g * rows, rows, SWAP)
        safe_m = tl.where(mo, m_c, 0)
        safe_g = tl.where(mo, g, 0)
        a = src_base + safe_m.to(tl.int64) * row_bytes + (2 * safe_g).to(tl.int64) * 36
        b0 = tl.load(src_ptr + a, mask=mo, other=0).to(tl.uint32)
        b1 = tl.load(src_ptr + a + 1, mask=mo, other=0).to(tl.uint32)
        b2 = tl.load(src_ptr + a + 2, mask=mo, other=0).to(tl.uint32)
        b3 = tl.load(src_ptr + a + 3, mask=mo, other=0).to(tl.uint32)
        bf = _bf16_rne_bits(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
        d = dst_base + 2 * o.to(tl.int64)
        tl.store(dst_ptr + d, (bf & 0xFF).to(tl.uint8), mask=mo)
        tl.store(dst_ptr + d + 1, ((bf >> 8) & 0xFF).to(tl.uint8), mask=mo)
    else:  # ggml: element o = (row m_c, 64-block blk) <- the Marlin bf16 of group blk // 2, as fp32 (bf16 bits << 16)
        m_c = o // nb64
        blk = o - m_c * nb64
        q = (blk >> 1) * rows + _swap_rows(m_c, rows, SWAP)
        safe_q = tl.where(mo, q, 0)
        p = (safe_q // pw) * pw + tl.load(invs_ptr + toff + (safe_q % pw), mask=mo, other=0)
        lo = tl.load(src_ptr + src_base + 2 * p.to(tl.int64), mask=mo, other=0)
        hi = tl.load(src_ptr + src_base + 2 * p.to(tl.int64) + 1, mask=mo, other=0)
        d = dst_base + m_c.to(tl.int64) * row_bytes + blk.to(tl.int64) * 36
        zero = tl.zeros_like(lo)
        tl.store(dst_ptr + d, zero, mask=mo)
        tl.store(dst_ptr + d + 1, zero, mask=mo)
        tl.store(dst_ptr + d + 2, lo, mask=mo)
        tl.store(dst_ptr + d + 3, hi, mask=mo)


@triton.jit
def _convert_scale_kernel(
    src_ptr,
    dst_ptr,
    ids_ptr,
    invs_ptr,
    perms_ptr,
    luts_ptr,  # uint8 [512]: e4m3->marlin then marlin->e4m3
    rows,
    kb,
    kp4,
    dst_count,
    src_stride,
    dst_stride,
    SRC: tl.constexpr,
    DST: tl.constexpr,
    SWAP: tl.constexpr,
    HAS_IDS: tl.constexpr,
    BLOCK: tl.constexpr,
    SCALE_KIND: tl.constexpr,
):
    if SCALE_KIND == 1:  # formhp-i4layout-1031: INT4 g128 (the NVFP4 instance below is unchanged)
        _scale_part_i4(src_ptr, dst_ptr, ids_ptr, invs_ptr, perms_ptr, rows, kb, dst_count, src_stride, dst_stride,
                       tl.program_id(0), tl.program_id(1), SRC, DST, SWAP, HAS_IDS, BLOCK)
    else:
        _scale_part(src_ptr, dst_ptr, ids_ptr, invs_ptr, perms_ptr, luts_ptr, rows, kb, kp4, dst_count, src_stride, dst_stride,
                    tl.program_id(0), tl.program_id(1), SRC, DST, SWAP, HAS_IDS, BLOCK)


@triton.jit
def _convert_codes_kernel(
    w13_src, w13_dst, s13_src, s13_dst, w2_src, w2_dst, s2_src, s2_dst,
    inv_w, perm_w, inv_s, perm_s, luts,
    N13, K13, N2, K2,
    w13_ss, w13_ds, s13_ss, s13_ds, w2_ss, w2_ds, s2_ss, s2_ds,
    kb13, kp4_13, dc13, kb2, kp4_2, dc2,
    SRC: tl.constexpr,
    DST: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_S: tl.constexpr,
    SCALE_KIND: tl.constexpr,
):
    """formhp-onelaunch-1029: the four passes of a whole-block conversion (w13 codes, w13 scales, w2 codes, w2 scales) in ONE
    launch -- grid (programs of the largest pass, experts, 4); ``program_id(2)`` picks the pass, a program past its pass's
    bytes is masked off. w13 swaps its halves (a Marlin end), w2 does not. Same bytes as the four launches."""
    pid = tl.program_id(0)
    ex = tl.program_id(1)
    part = tl.program_id(2)
    if part == 0:
        _weight_part(w13_src, w13_dst, w13_src, inv_w, perm_w, N13, K13, w13_ss, w13_ds, pid, ex, SRC, DST, True, False,
                     BLOCK_W, 36, 4)
    elif part == 1:
        if SCALE_KIND == 1:  # formhp-i4layout-1031: INT4 g128 scales (the NVFP4 instance is unchanged)
            _scale_part_i4(s13_src, s13_dst, s13_src, inv_s, perm_s, N13, kb13, dc13, s13_ss, s13_ds, pid, ex, SRC, DST, True,
                           False, BLOCK_S)
        else:
            _scale_part(s13_src, s13_dst, s13_src, inv_s, perm_s, luts, N13, kb13, kp4_13, dc13, s13_ss, s13_ds, pid, ex, SRC,
                        DST, True, False, BLOCK_S)
    elif part == 2:
        _weight_part(w2_src, w2_dst, w2_src, inv_w, perm_w, N2, K2, w2_ss, w2_ds, pid, ex, SRC, DST, False, False, BLOCK_W, 36,
                     4)
    else:
        if SCALE_KIND == 1:
            _scale_part_i4(s2_src, s2_dst, s2_src, inv_s, perm_s, N2, kb2, dc2, s2_ss, s2_ds, pid, ex, SRC, DST, False, False,
                           BLOCK_S)
        else:
            _scale_part(s2_src, s2_dst, s2_src, inv_s, perm_s, luts, N2, kb2, kp4_2, dc2, s2_ss, s2_ds, pid, ex, SRC, DST,
                        False, False, BLOCK_S)


# --------------------------------------------------------------------------------------
# tensor-level API
# --------------------------------------------------------------------------------------
def _as_bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def _check_geometry(layout_src: str, layout_dst: str, n: int, k: int, scale_kind: int = SCALE_NVFP4) -> None:
    for lay in (layout_src, layout_dst):
        if lay not in L.LAYOUTS:
            raise ValueError(f"unknown layout {lay!r}")
    if layout_src == layout_dst:
        raise ValueError("source and destination layout are the same")
    if n % 64 or k % 64:
        raise ValueError(f"N and K must be multiples of 64 (Marlin 1024-nibble chunks, ggml blocks), got N={n} K={k}")
    if scale_kind == SCALE_I4:
        # formhp-i4layout-1031: the INT4 g128 scale pass knows the ggml <-> Marlin directions only (the swap and the cold ring) and
        # whole permutation chunks of the [K/128, N] field (64-wide ``scale_perm``; 32-wide ``scale_perm_single`` for K = 128)
        if L.NATIVE in (layout_src, layout_dst):
            raise ValueError("INT4 g128 layout kernels convert ggml <-> Marlin only (the native INT4 form is int4_expert_layouts')")
        kg = k // I4_GROUP
        if k % I4_GROUP or kg < 1 or (kg * n) % (64 if kg > 1 else 32):
            raise ValueError(f"INT4 g128 scales need K % 128 == 0 and (K/128 x N) % 64 (one group per row: % 32) == 0, got N={n} K={k}")
    elif scale_kind != SCALE_NVFP4:
        raise ValueError(f"unknown scale kind {scale_kind!r}")


def _kp4(kb: int) -> int:
    return (kb + 3) // 4


def _mp(rows: int) -> int:
    return (rows + 127) // 128 * 128


def _weight_shape(layout: str, e: int, n: int, k: int, gb: int = 36):
    if layout == L.NATIVE:
        return (e, n, k // 2)
    if layout == L.MARLIN:
        return (e, k // 16, 2 * n)
    return (e, n, k // 64, int(gb))


def _scale_shape(layout: str, e: int, rows: int, kb: int, scale_kind: int = SCALE_NVFP4):
    if layout == L.NATIVE:
        return (e, _mp(rows), _kp4(kb) * 4)
    if layout == L.MARLIN:
        return (e, kb // 8, rows) if scale_kind == SCALE_I4 else (e, kb, rows)
    return (e, rows, kb // 4, GGML_BLOCK)


def _scale_dtype(layout: str, scale_kind: int = SCALE_NVFP4) -> torch.dtype:
    """The destination dtype of a scale field: NVFP4 e4m3 (native / Marlin), INT4 g128 Marlin bf16; ggml = the block bytes."""
    if layout == L.GGML:
        return torch.uint8
    return torch.bfloat16 if scale_kind == SCALE_I4 else torch.float8_e4m3fn


def _scale_count(layout: str, rows: int, kb: int, scale_kind: int = SCALE_NVFP4) -> int:
    """Programs' work items of a scale pass: NVFP4 one per destination byte; INT4 g128 one per Marlin bf16 element / per ggml
    (row, 64-block) scale word."""
    if scale_kind == SCALE_I4:
        return (kb // 8) * rows if layout == L.MARLIN else rows * (kb // 4)
    return _mp(rows) * _kp4(kb) * 4 if layout == L.NATIVE else rows * kb


def scale_kind_of(block) -> int:
    """formhp-i4layout-1031: the scale kind of a block -- a ``GgmlExpertBlock``'s own field, a Marlin block's by its scale field (bf16 =
    INT4 g128, e4m3 = NVFP4), a native block NVFP4."""
    k = getattr(block, "scale_kind", None)
    if k is not None:
        return int(k)
    if isinstance(block, L.MarlinExpertBlock) and str(getattr(block, "fmt", "") or "") == "grouped":
        return SCALE_Q4   # formhp-awqway-1031: the group formats' Marlin arena (bf16 scales too -- named by its format, not its dtype)
    s13 = getattr(block, "s13", None)
    if isinstance(block, L.MarlinExpertBlock) and s13 is not None and s13.dtype == torch.bfloat16:
        return SCALE_I4
    return SCALE_NVFP4


def scale_kind_for_format(name: Optional[str]) -> Optional[int]:
    """The scale kind of an expert format (formhp_expert_format entry name), None = the layout kernels do not take it."""
    if str(name or "") == "grouped":   # formhp-awqway-1031: the 4-bit integer group formats on the NVFP4 way (q4w16 rows)
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as _gcpu

        cur = _ef.current()
        return SCALE_Q4 if cur.name == "grouped" and _gcpu.q4way_active(cur.descriptor) else None
    return {"nvfp4": SCALE_NVFP4, "int4g128": SCALE_I4}.get(str(name or ""))


def _n_experts_and_src_stride(src: torch.Tensor, ids: Optional[torch.Tensor]):
    stride = src[0].numel() * src.element_size()
    return (int(ids.numel()) if ids is not None else int(src.shape[0])), stride


def convert_weights(
    src: torch.Tensor,
    layout_src: str,
    layout_dst: str,
    n: int,
    k: int,
    ids: Optional[torch.Tensor] = None,
    swap_halves: bool = False,
    out: Optional[torch.Tensor] = None,
    block: Optional[int] = None,
    gb: int = 36,
    gh: int = 4,
) -> torch.Tensor:
    """Convert the CODE nibbles of one weight matrix stack. ``src`` shape per layout:
    native uint8 [E, N, K/2]; Marlin int32 [E, K/16, 2N]; ggml uint8 [E, N, K/64, 36]. Returns the
    destination layout's tensor with E' = len(ids) (or E) experts; for ``ggml`` only the 32 code bytes of
    each block are written -- pass ``out`` (e.g. the result of :func:`convert_scales` into the same
    buffer, or a fresh buffer) to share the block tensor with the scale pass."""
    block = resolve_block(block, layout_src, layout_dst, "weights")
    _check_geometry(layout_src, layout_dst, n, k)
    if tuple(src.shape[1:]) != _weight_shape(layout_src, 1, n, k, gb)[1:]:
        raise ValueError(f"{layout_src} weight shape {tuple(src.shape)} does not match N={n} K={k}")
    dev = src.device
    sb = _as_bytes(src)
    ids_t = None if ids is None else ids.to(device=dev, dtype=torch.int32).contiguous()
    n_ex, src_stride = _n_experts_and_src_stride(src, ids_t)
    shape = _weight_shape(layout_dst, n_ex, n, k, gb)
    dst_dtype = torch.int32 if layout_dst == L.MARLIN else torch.uint8
    if out is None:
        out = torch.empty(shape, dtype=dst_dtype, device=dev)
    elif tuple(out.shape) != shape or out.dtype != dst_dtype:
        raise ValueError(f"out {tuple(out.shape)} {out.dtype} does not match {shape} {dst_dtype}")
    db = out.view(torch.uint8) if out.dtype != torch.uint8 else out
    dst_stride = out[0].numel() * out.element_size()
    inv_w, perm_w = kernel_tables(str(dev))[:2]
    grid = (triton.cdiv(n * (k // 2), block), n_ex)
    _convert_weight_kernel[grid](
        sb, db, ids_t if ids_t is not None else sb, inv_w, perm_w, n, k, src_stride, dst_stride,
        SRC=_CODE[layout_src], DST=_CODE[layout_dst], SWAP=bool(swap_halves), HAS_IDS=ids_t is not None, BLOCK=block,
        GB=int(gb), GH=int(gh),
    )
    return out


def convert_scales(
    src: torch.Tensor,
    layout_src: str,
    layout_dst: str,
    rows: int,
    kb: int,
    ids: Optional[torch.Tensor] = None,
    swap_halves: bool = False,
    out: Optional[torch.Tensor] = None,
    block: Optional[int] = None,
    scale_kind: int = SCALE_NVFP4,
) -> torch.Tensor:
    """Convert the block scales of one matrix stack. ``src``: native e4m3 [E, Mp, Kp] (128x4 swizzle, the
    form ``cutlass_fused_moe`` reads), Marlin fp8 [E, K/16, N], ggml uint8 [E, N, K/64, 36] (only the 4
    scale bytes of each block are read / written). The native destination is zero padded to (Mp, Kp).
    formhp-i4layout-1031 ``scale_kind`` SCALE_I4: Marlin bf16 [E, K/128, N] <-> ggml-i4 (``kb`` stays K/16)."""
    block = resolve_block(block, layout_src, layout_dst, "scales")
    k = kb * 16
    _check_geometry(layout_src, layout_dst, rows, k, scale_kind)
    if tuple(src.shape[1:]) != _scale_shape(layout_src, 1, rows, kb, scale_kind)[1:]:
        raise ValueError(f"{layout_src} scale shape {tuple(src.shape)} does not match rows={rows} kb={kb}")
    dev = src.device
    sb = _as_bytes(src)
    ids_t = None if ids is None else ids.to(device=dev, dtype=torch.int32).contiguous()
    n_ex, src_stride = _n_experts_and_src_stride(src, ids_t)
    shape = _scale_shape(layout_dst, n_ex, rows, kb, scale_kind)
    dst_dtype = _scale_dtype(layout_dst, scale_kind)
    if out is None:
        out = torch.empty(shape, dtype=dst_dtype, device=dev)
    elif tuple(out.shape) != shape or out.dtype != dst_dtype:
        raise ValueError(f"out {tuple(out.shape)} {out.dtype} does not match {shape} {dst_dtype}")
    db = out.view(torch.uint8)
    dst_stride = out[0].numel() * out.element_size()
    inv_s, perm_s = _scale_tables(str(dev), scale_kind)
    luts = _luts_cache(str(dev))
    dst_count = _scale_count(layout_dst, rows, kb, scale_kind)
    grid = (triton.cdiv(dst_count, block), n_ex)
    _convert_scale_kernel[grid](
        sb, db, ids_t if ids_t is not None else sb, inv_s, perm_s, luts, rows, kb, _kp4(kb), dst_count,
        src_stride, dst_stride,
        SRC=_CODE[layout_src], DST=_CODE[layout_dst], SWAP=bool(swap_halves), HAS_IDS=ids_t is not None, BLOCK=block,
        SCALE_KIND=int(scale_kind),
    )
    return out


@functools.lru_cache(maxsize=16)
def i4_scale_tables(device_str: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """formhp-i4layout-1031: (inv[96], perm[96]) int32 of the INT4 g128 Marlin scale permutation, taken from
    ``marlin_utils.get_scale_perms`` (what ``int4_expert_layouts.scales_rowmajor_to_marlin_i4`` applies): entries 0..63 the 64-wide
    ``scale_perm`` (K/128 > 1), 64..95 the 32-wide ``scale_perm_single`` (K = 128); perm maps a Marlin position to its canonical
    index within the chunk, inv the other way."""
    from flliper.srt.layers.quantization.marlin_utils import get_scale_perms

    p64, p32 = get_scale_perms()
    p64, p32 = torch.tensor(p64, dtype=torch.long), torch.tensor(p32, dtype=torch.long)
    perm = torch.cat((p64, p32)).to(torch.int32)
    inv = torch.cat((torch.argsort(p64), torch.argsort(p32))).to(torch.int32)
    d = torch.device(device_str)
    return inv.contiguous().to(d), perm.contiguous().to(d)


def _scale_tables(device_str: str, scale_kind: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """(inv_s, perm_s) of a scale pass: NVFP4's ``kernel_tables`` entries (unchanged), INT4 g128's :func:`i4_scale_tables`."""
    if scale_kind == SCALE_I4:
        return i4_scale_tables(device_str)
    t = kernel_tables(device_str)
    return t[2], t[3]


@functools.lru_cache(maxsize=16)
def _luts_cache(device_str: str) -> torch.Tensor:
    _, _, _, _, e2m, m2e = kernel_tables(device_str)
    return torch.cat((e2m, m2e)).contiguous()


# --------------------------------------------------------------------------------------
# expert blocks
# --------------------------------------------------------------------------------------
@dataclasses.dataclass
class GgmlExpertBlock:
    """E experts of one layer in the ggml / Basalt NVFP4 block layout (the CPU tier). w13 rows in
    native order [up, gate] (same convention as ``native_to_ggml`` applied to a native block)."""

    w13: torch.Tensor  # uint8 [E, 2I, H/64, 36]
    w2: torch.Tensor  # uint8 [E, H, I/64, 36]
    gs13: Optional[torch.Tensor]  # fp32 [E] (exact global scale; Marlin-sourced blocks carry the bf16-rounded value); None = INT4 g128
    gs2: Optional[torch.Tensor]  # fp32 [E]
    #: formhp-i4layout-1031: what the 4 scale bytes of each block are (SCALE_NVFP4: 4 x e4m3, SCALE_I4: the group's fp32)
    scale_kind: int = SCALE_NVFP4
    #: formhp-awqway-1031: SCALE_Q4 blocks -- the q4w16 geometry (``Q4Geom``; None = the boot descriptor's)
    q4: Optional["Q4Geom"] = None

    @property
    def num_experts(self) -> int:
        return int(self.w13.shape[0])

    @property
    def hidden(self) -> int:
        return int(self.w13.shape[2]) * 64

    @property
    def inter(self) -> int:
        return int(self.w13.shape[1]) // 2

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.w13, self.w2, self.gs13, self.gs2) if t is not None)


def _geometry(block) -> Tuple[int, int]:
    return block.hidden, block.inter


def _matrix_args(h: int, i: int, which: str) -> Tuple[int, int]:
    """(N rows, K) of w13 / w2."""
    return (2 * i, h) if which == "w13" else (h, i)


def _convert_matrix(
    w_src, s_src, layout_src: str, layout_dst: str, n: int, k: int, ids, swap: bool, block: Optional[int],
    scale_kind: int = SCALE_NVFP4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """-> (weights, scales) of the destination layout. For ggml the two live in ONE block tensor: the
    returned weights tensor IS the scales tensor (written by both passes)."""
    kb = k // 16
    _check_geometry(layout_src, layout_dst, n, k, scale_kind)
    if layout_dst == L.GGML:
        buf = convert_weights(w_src, layout_src, layout_dst, n, k, ids, swap, None, block)
        # the scale source of a ggml-source matrix is the same block tensor as its weights
        convert_scales(s_src, layout_src, layout_dst, n, kb, ids, swap, buf, block, scale_kind)
        return buf, buf
    w = convert_weights(w_src, layout_src, layout_dst, n, k, ids, swap, None, block)
    s = convert_scales(s_src, layout_src, layout_dst, n, kb, ids, swap, None, block, scale_kind)
    return w, s


def _layout_of(src_block) -> str:
    if isinstance(src_block, L.NativeExpertBlock):
        return L.NATIVE
    if isinstance(src_block, L.MarlinExpertBlock):
        return L.MARLIN
    if isinstance(src_block, GgmlExpertBlock):
        return L.GGML
    raise TypeError(f"unsupported block type {type(src_block).__name__}")


def _convert_codes(src_block, layout_src: str, layout_dst: str, ids_t: Optional[torch.Tensor], block: Optional[int],
                   scale_kind: Optional[int] = None):
    if layout_src == layout_dst:
        raise ValueError("source and destination layout are the same")
    sk = scale_kind_of(src_block) if scale_kind is None else int(scale_kind)
    h, i = _geometry(src_block)
    swap = L.MARLIN in (layout_src, layout_dst)  # w13 [up, gate] <-> [gate, up]
    n13, k13 = _matrix_args(h, i, "w13")
    n2, k2 = _matrix_args(h, i, "w2")
    w13_s, s13_s, w2_s, s2_s = _parts(src_block)
    w13, s13 = _convert_matrix(w13_s, s13_s, layout_src, layout_dst, n13, k13, ids_t, swap, block, sk)
    w2, s2 = _convert_matrix(w2_s, s2_s, layout_src, layout_dst, n2, k2, ids_t, False, block, sk)
    return w13, s13, w2, s2


def convert_codes(src_block, layout_dst: str, block: Optional[int] = None):
    """The codes and block scales of :func:`convert_block` (all experts) WITHOUT its global-scale pass -> ``(w13, s13, w2,
    s2)`` of ``layout_dst`` (for ggml ``s13 is w13`` / ``s2 is w2``: one block tensor each). formhp-convnative-1028: the
    swap's conversion units know the global scales on the host (the CPU experts' floats, the mailbox run's pinned bytes)
    and skip the ~20 small device ops of that pass; the global-scale fields of ``src_block`` are not read.
    formhp-i4layout-1031: the block's scale kind (:func:`scale_kind_of`) picks the scale pass (INT4 g128: bf16 Marlin scales)."""
    layout_src = _layout_of(src_block)
    if scale_kind_of(src_block) == SCALE_Q4:
        raise ValueError("q4w16 blocks carry zero points / their own block geometry: convert them with convert_q4")
    if (layout_src, layout_dst) in _ONE_LAUNCH_PAIRS and _one_launch_on():
        return _convert_codes_one_launch(src_block, layout_src, layout_dst, block)
    return _convert_codes(src_block, layout_src, layout_dst, None, block)


#: formhp-onelaunch-1029: the directions the swap's conversion units take (CPU tier <-> card)
_ONE_LAUNCH_PAIRS = {(L.GGML, L.MARLIN), (L.MARLIN, L.GGML)}


def _one_launch_on() -> bool:
    """formhp-onelaunch-1029: FLLIPER_FORMHP_SWAP_CONVERT_ONE_LAUNCH (default 1) -- ``convert_codes`` in one kernel launch."""
    import os

    raw = str(os.environ.get("FLLIPER_FORMHP_SWAP_CONVERT_ONE_LAUNCH", "") or "").strip().lower()
    return not raw or raw not in ("0", "false", "off", "no")


def _convert_codes_one_launch(src_block, layout_src: str, layout_dst: str, block: Optional[int]):
    """= :func:`_convert_codes` (all experts, no ids) in ONE launch of ``_convert_codes_kernel`` instead of four: one Python
    binder pass, one launch on the GIL-holding thread. formb169 bs1 py-spy (staging thread): convert_weights + convert_scales
    + jit run + driver ~1.4 ms of a 21-ms round for the four launches of each conversion unit."""
    sk = scale_kind_of(src_block)
    h, i = _geometry(src_block)
    n13, k13 = _matrix_args(h, i, "w13")
    n2, k2 = _matrix_args(h, i, "w2")
    for n, k in ((n13, k13), (n2, k2)):
        _check_geometry(layout_src, layout_dst, n, k, sk)
    bw = resolve_block(block, layout_src, layout_dst, "weights")
    bsz = resolve_block(block, layout_src, layout_dst, "scales")
    w13_s, s13_s, w2_s, s2_s = _parts(src_block)
    for t, shape in ((w13_s, _weight_shape(layout_src, 1, n13, k13)), (w2_s, _weight_shape(layout_src, 1, n2, k2)),
                     (s13_s, _scale_shape(layout_src, 1, n13, k13 // 16, sk)),
                     (s2_s, _scale_shape(layout_src, 1, n2, k2 // 16, sk))):
        if tuple(t.shape[1:]) != shape[1:]:
            raise ValueError(f"{layout_src} part shape {tuple(t.shape)} does not match {shape}")
    e = int(w13_s.shape[0])
    dev = w13_s.device
    wdt = torch.int32 if layout_dst == L.MARLIN else torch.uint8
    w13 = torch.empty(_weight_shape(layout_dst, e, n13, k13), dtype=wdt, device=dev)
    w2 = torch.empty(_weight_shape(layout_dst, e, n2, k2), dtype=wdt, device=dev)
    if layout_dst == L.GGML:  # one block tensor per matrix: the code and the scale pass write disjoint bytes of it
        s13, s2 = w13, w2
    else:
        sdt = _scale_dtype(layout_dst, sk)
        s13 = torch.empty(_scale_shape(layout_dst, e, n13, k13 // 16, sk), dtype=sdt, device=dev)
        s2 = torch.empty(_scale_shape(layout_dst, e, n2, k2 // 16, sk), dtype=sdt, device=dev)
    inv_w, perm_w = kernel_tables(str(dev))[:2]
    inv_s, perm_s = _scale_tables(str(dev), sk)
    luts = _luts_cache(str(dev))

    def stride(t):
        return (t.numel() // e) * t.element_size() if e else 0

    def dcount(rows, kb):
        return _scale_count(layout_dst, rows, kb, sk)

    kb13, kb2 = k13 // 16, k2 // 16
    dc13, dc2 = dcount(n13, kb13), dcount(n2, kb2)
    progs = max(triton.cdiv(n13 * (k13 // 2), bw), triton.cdiv(n2 * (k2 // 2), bw), triton.cdiv(dc13, bsz),
                triton.cdiv(dc2, bsz))
    if e:
        b = _as_bytes
        _convert_codes_kernel[(progs, e, 4)](
            b(w13_s), w13.view(torch.uint8), b(s13_s), s13.view(torch.uint8), b(w2_s), w2.view(torch.uint8), b(s2_s),
            s2.view(torch.uint8), inv_w, perm_w, inv_s, perm_s, luts, n13, k13, n2, k2,
            stride(w13_s), stride(w13), stride(s13_s), stride(s13), stride(w2_s), stride(w2), stride(s2_s), stride(s2),
            kb13, _kp4(kb13), dc13, kb2, _kp4(kb2), dc2,
            SRC=_CODE[layout_src], DST=_CODE[layout_dst], BLOCK_W=bw, BLOCK_S=bsz, SCALE_KIND=int(sk),
        )
    return w13, s13, w2, s2


def convert_block(src_block, layout_dst: str, ids: Optional[Sequence[int]] = None, block: Optional[int] = None):
    """Whole expert block (all experts or the subset ``ids``) to ``layout_dst`` on its device: Native /
    Marlin / Ggml blocks in, the matching block type out. Bit-exact for codes and block scales; the
    global scale follows ``nvfp4_expert_layouts`` (fp32 sidecar when present, else the bf16-rounded
    value; Marlin destinations get the processed bf16 value AND the fp32 sidecar)."""
    layout_src = _layout_of(src_block)
    if layout_src == layout_dst:
        raise ValueError("source and destination layout are the same")
    dev = _device_of(src_block)
    ids_t = None if ids is None else torch.as_tensor(list(ids), dtype=torch.int32, device=dev)
    sk = scale_kind_of(src_block)
    if sk == SCALE_Q4:   # formhp-awqway-1031: the group formats' q4w16 rows <-> their Marlin arena (zero points included)
        from flliper.srt import formhp_expert_format as _ef

        geom = getattr(src_block, "q4", None) or q4_geom_of(_ef.current().descriptor)
        got = convert_q4(src_block, layout_dst, geom, ids, True, block)
        if layout_dst == L.GGML:
            return got
        return L.MarlinExpertBlock(got["w13"], got["w2"], got["s13"], got["s2"], None, None, fmt="grouped", z13=got.get("z13"),
                                   z2=got.get("z2"))
    w13, s13, w2, s2 = _convert_codes(src_block, layout_src, layout_dst, ids_t, block, sk)
    if sk == SCALE_I4:
        # formhp-i4layout-1031: INT4 g128 has no global scale -- no gs pass, no sidecar (int4_expert_layouts' blocks). The ggml block's
        # gs13 / gs2 are the CPU rows' projection factors, 1.0 for every ggml-i4 expert (what the landings read as sg / su / sd).
        if layout_dst == L.GGML:
            one = torch.ones(int(w13.shape[0]), dtype=torch.float32, device=dev)
            return GgmlExpertBlock(w13, w2, one, one.clone(), scale_kind=SCALE_I4)
        return L.MarlinExpertBlock(w13, w2, s13, s2, None, None, fmt="int4g128")
    gs13, gs2 = _global_scales(src_block, layout_src, ids_t)
    if layout_dst == L.NATIVE:
        return L.NativeExpertBlock(w13, w2, s13, s2, gs13, gs2)
    if layout_dst == L.GGML:
        return GgmlExpertBlock(w13, w2, gs13, gs2)
    return L.MarlinExpertBlock(
        w13, w2, s13, s2, L.global_scale_f32_to_marlin(gs13), L.global_scale_f32_to_marlin(gs2),
        gs13.clone(), gs2.clone(),
    )


def _device_of(b) -> torch.device:
    return b.w13.device


def _parts(b):
    if isinstance(b, GgmlExpertBlock):
        return b.w13, b.w13, b.w2, b.w2
    return b.w13, b.s13, b.w2, b.s2


def _global_scales(b, layout_src: str, ids_t: Optional[torch.Tensor]):
    if layout_src == L.MARLIN:
        # formhp-nanscale-1029: a NaN / inf sidecar entry = no exact scale -> the processed field (was: the sidecar as is)
        g13 = L.global_scale_exact_or_marlin(b.gs13_f32, b.gs13)
        g2 = L.global_scale_exact_or_marlin(b.gs2_f32, b.gs2)
    else:
        g13, g2 = b.gs13, b.gs2
    g13 = g13.to(torch.float32).reshape(-1)
    g2 = g2.to(torch.float32).reshape(-1)
    if ids_t is not None:
        g13, g2 = g13.index_select(0, ids_t.long()), g2.index_select(0, ids_t.long())
    return g13.contiguous(), g2.contiguous()


def marlin_to_native_gpu(block: L.MarlinExpertBlock, ids: Optional[Sequence[int]] = None) -> L.NativeExpertBlock:
    """Fused replacement of ``nvfp4_expert_layouts.marlin_to_native(impl='gather')``."""
    return convert_block(block, L.NATIVE, ids)


def native_to_marlin_gpu(block: L.NativeExpertBlock, ids: Optional[Sequence[int]] = None) -> L.MarlinExpertBlock:
    return convert_block(block, L.MARLIN, ids)


def native_to_ggml_gpu(block: L.NativeExpertBlock, ids: Optional[Sequence[int]] = None) -> GgmlExpertBlock:
    return convert_block(block, L.GGML, ids)


def ggml_to_native_gpu(block: GgmlExpertBlock, ids: Optional[Sequence[int]] = None) -> L.NativeExpertBlock:
    return convert_block(block, L.NATIVE, ids)


def marlin_to_ggml_gpu(block: L.MarlinExpertBlock, ids: Optional[Sequence[int]] = None) -> GgmlExpertBlock:
    return convert_block(block, L.GGML, ids)


def ggml_to_marlin_gpu(block: GgmlExpertBlock, ids: Optional[Sequence[int]] = None) -> L.MarlinExpertBlock:
    return convert_block(block, L.MARLIN, ids)


def ggml_i4_gate_up_to_marlin_gpu(w13_gate_up: torch.Tensor, w2: torch.Tensor, gs13=None, gs2=None,
                                  param_dtype: torch.dtype = torch.bfloat16, block: Optional[int] = None) -> L.MarlinExpertBlock:
    """formhp-i4layout-1031: :func:`ggml_gate_up_to_marlin_gpu` for the INT4 g128 CPU tier (ggml-i4 rows ``[E, 2I, H/64, 36]``
    [gate, up] / ``[E, H, I/64, 36]``) -> a Marlin block ([gate, up], bf16 scales, no global scale) -- the same Triton passes with
    SCALE_I4, one launch per tensor. ``gs13`` / ``gs2`` are accepted for the converter signature and unused (sg = su = sd = 1.0 on
    every ggml-i4 expert). Equal to ``int4_expert_layouts.ggml_i4_gate_up_to_marlin`` byte for byte; another ``param_dtype`` than
    bf16 (Marlin multiplies the scale in the activation dtype) takes that reference."""
    if param_dtype != torch.bfloat16:
        from flliper.srt.layers.quantization.int4_expert_layouts import ggml_i4_gate_up_to_marlin

        return ggml_i4_gate_up_to_marlin(w13_gate_up, w2, param_dtype=param_dtype)
    h, i = int(w13_gate_up.shape[2]) * 64, int(w13_gate_up.shape[1]) // 2
    n13, k13 = _matrix_args(h, i, "w13")
    n2, k2 = _matrix_args(h, i, "w2")
    w13, s13 = _convert_matrix(w13_gate_up, w13_gate_up, L.GGML, L.MARLIN, n13, k13, None, False, block, SCALE_I4)
    w2m, s2 = _convert_matrix(w2, w2, L.GGML, L.MARLIN, n2, k2, None, False, block, SCALE_I4)
    return L.MarlinExpertBlock(w13, w2m, s13, s2, None, None, fmt="int4g128")


def ggml_gate_up_to_marlin_gpu(w13_gate_up: torch.Tensor, w2: torch.Tensor, gs13: torch.Tensor, gs2: torch.Tensor,
                               block: Optional[int] = None) -> L.MarlinExpertBlock:
    """formhp-prefill-1026: the CPU tier's OWN ggml experts (``formhp_cpu_nvfp4_avx2.ExpertGGML``: ``gu`` rows are
    [gate, up], not the [up, gate] of :class:`GgmlExpertBlock`) stacked as uint8 ``[E, 2I, H/64, 36]`` / ``[E, H, I/64, 36]``
    -> a Marlin block ([gate, up]) in ONE pass per tensor. Same kernels as :func:`ggml_to_marlin_gpu`; the w13 row halves are
    simply NOT exchanged (both sides are [gate, up]), so the cold-stream staging copies each ``gu`` as one block."""
    e = int(w13_gate_up.shape[0])
    h, i = int(w13_gate_up.shape[2]) * 64, int(w13_gate_up.shape[1]) // 2
    n13, k13 = _matrix_args(h, i, "w13")
    n2, k2 = _matrix_args(h, i, "w2")
    w13, s13 = _convert_matrix(w13_gate_up, w13_gate_up, L.GGML, L.MARLIN, n13, k13, None, False, block)
    w2m, s2 = _convert_matrix(w2, w2, L.GGML, L.MARLIN, n2, k2, None, False, block)
    g13 = gs13.to(torch.float32).reshape(e).contiguous()
    g2 = gs2.to(torch.float32).reshape(e).contiguous()
    return L.MarlinExpertBlock(w13, w2m, s13, s2, L.global_scale_f32_to_marlin(g13), L.global_scale_f32_to_marlin(g2),
                               g13.clone(), g2.clone())


# ======================================================================================================================================
# formhp-awqway-1031: SCALE_Q4 -- the 4-bit integer group formats (AWQ / GPTQ int4: int-zp / int-sym, groups channel / 32 / 64 / 128)
# through the SAME layout kernels as NVFP4. Their CPU rows are q4w16 (expfmt/kernel_impl/grouped_cpu.q4_*): the NVFP4 ggml block shape
# with the group format's header -- [scales as shipped (NS x SB) | int-zp zeros (NS uint8) | pad to GH] then the 32 code bytes in the
# ggml nibble order at GH, GB = GH + 32 bytes per 64 values. The code pass is NVFP4's (``_weight_part`` with GB / GH; the Marlin 4-bit
# tile is the same for uint4 / uint4b8 / fp4 codes); the scales go to Marlin bf16 [K/g, N] through ``marlin_permute_scales`` (the 64-wide
# ``scale_perm``, the 32-wide ``scale_perm_single`` for one group per row -- the i4 tables), the zeros to Marlin int32 [K/g, N/8]
# through ``marlin_zero_points`` (scale_perm, then the 4-bit interleave [0, 2, 4, 6, 1, 3, 5, 7], then pack_cols) -- what
# ``marlin_grouped.repack_scales`` / ``repack_zeros`` (the grouped arena) compute, bit for bit (test_formhp_awqway_1031). bf16 scales
# are exact both ways; f16 / f32 scales round ONCE to bf16 on the way to the arena (marlin_grouped.scale_rounding, the grouped
# arena's contract) and come back as that rounded value in the shipped dtype. Only ggml(q4w16) <-> Marlin (the swap, the cold ring).
# ======================================================================================================================================
SCALE_Q4 = 2
#: offsets in :func:`q4_tables` (constexpr: the jit functions read them)
_Q4_TAB_INV = tl.constexpr(96)
_Q4_TAB_INTER = tl.constexpr(192)
_Q4_TAB_INVINTER = tl.constexpr(200)


@dataclasses.dataclass(frozen=True)
class Q4Geom:
    """One q4w16 descriptor's block geometry: ``group`` values per scale (-1 = per output channel), ``n_s`` scales per block (2 for
    group 32), ``sb`` scale bytes, ``sdt`` scale dtype (0 f16, 1 bf16, 2 f32), ``zp`` int-zp, ``header`` = GH, ``block_bytes`` = GB."""

    group: int
    n_s: int
    sb: int
    sdt: int
    zp: bool
    header: int
    block_bytes: int

    def group_of(self, k: int) -> int:
        return int(k) if int(self.group) < 0 else int(self.group)


def q4_geom_of(desc) -> Q4Geom:
    """The q4w16 geometry of a FormatDescriptor (``grouped_cpu.q4_geom``)."""
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gcpu

    if not gcpu.q4_ok(desc):
        raise ValueError(f"{getattr(desc, 'key', desc)}: not a q4w16 descriptor")
    h, n_s, sb, zpb, b = gcpu.q4_geom(desc)
    return Q4Geom(int(desc.group_size), int(n_s), int(sb), {"float16": 0, "bfloat16": 1, "float32": 2}[desc.scale_dtype],
                  bool(zpb), int(h), int(b))


@functools.lru_cache(maxsize=16)
def q4_tables(device_str: str) -> torch.Tensor:
    """int32 [208]: perm[96] (scale_perm 64 | scale_perm_single 32, a Marlin position -> its canonical index in the chunk), inv[96],
    the 4-bit zero-point interleave [8] and its inverse [8] (``marlin_utils.marlin_zero_points``)."""
    from flliper.srt.layers.quantization.marlin_utils import get_scale_perms

    p64, p32 = get_scale_perms()
    p64, p32 = torch.tensor(p64, dtype=torch.long), torch.tensor(p32, dtype=torch.long)
    inter = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], dtype=torch.long)
    t = torch.cat((p64, p32, torch.argsort(p64), torch.argsort(p32), inter, torch.argsort(inter))).to(torch.int32)
    return t.contiguous().to(torch.device(device_str))


@triton.jit
def _q4_raw_to_bf16(raw, SDT: tl.constexpr):
    """A shipped scale's bits (uint32: f16 / bf16 in the low 16 bits, or f32) -> bf16 bits (round to nearest even)."""
    if SDT == 1:
        return raw & 0xFFFF
    elif SDT == 2:
        return _bf16_rne_bits(raw)
    else:
        f = (raw & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        return _bf16_rne_bits(f.to(tl.uint32, bitcast=True))


@triton.jit
def _q4_bf16_to_raw(bf, SDT: tl.constexpr):
    """bf16 bits (uint32) -> the shipped dtype's bits (exact widening; f16 rounds to nearest even -- exact in range)."""
    if SDT == 1:
        return bf
    elif SDT == 2:
        return bf << 16
    else:
        f = (bf << 16).to(tl.float32, bitcast=True)
        return f.to(tl.float16).to(tl.uint16, bitcast=True).to(tl.uint32)


@triton.jit
def _q4_src_slot(gi, m_c, K, G, GB: tl.constexpr):
    """Byte offset (within one expert's rows) of the 64-block that holds group ``gi`` of row ``m_c``, and the group's slot in it."""
    vb = gi * G
    blk = vb // 64
    slot = (vb - blk * 64) // G
    return m_c.to(tl.int64) * ((K // 64) * GB) + blk.to(tl.int64) * GB, slot


@triton.jit
def _q4_scale_part(src_ptr, dst_ptr, ids_ptr, tab_ptr, N, K, G, dst_count, src_stride, dst_stride, pid, ex,
                   SDT: tl.constexpr, SB: tl.constexpr, GB: tl.constexpr, SWAP: tl.constexpr, HAS_IDS: tl.constexpr,
                   BLOCK: tl.constexpr):
    """Marlin bf16 scale element o of [K/g, N] <- the q4w16 header scale of canonical (group, row) through ``scale_perm``."""
    if HAS_IDS:
        e_src = tl.load(ids_ptr + ex).to(tl.int64)
    else:
        e_src = ex.to(tl.int64)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    mo = o < dst_count
    single = ((K // G) == 1).to(tl.int32)
    pw = 64 - 32 * single
    toff = 64 * single
    q = (o // pw) * pw + tl.load(tab_ptr + toff + (o % pw), mask=mo, other=0)
    gi = q // N
    m_c = _swap_rows(q - gi * N, N, SWAP)
    safe_g = tl.where(mo, gi, 0)
    safe_m = tl.where(mo, m_c, 0)
    off, slot = _q4_src_slot(safe_g, safe_m, K, G, GB)
    a = e_src * src_stride + off + (slot * SB).to(tl.int64)
    raw = tl.load(src_ptr + a, mask=mo, other=0).to(tl.uint32) | (tl.load(src_ptr + a + 1, mask=mo, other=0).to(tl.uint32) << 8)
    if SB == 4:
        raw = raw | (tl.load(src_ptr + a + 2, mask=mo, other=0).to(tl.uint32) << 16)
        raw = raw | (tl.load(src_ptr + a + 3, mask=mo, other=0).to(tl.uint32) << 24)
    bf = _q4_raw_to_bf16(raw, SDT)
    d = ex.to(tl.int64) * dst_stride + 2 * o.to(tl.int64)
    tl.store(dst_ptr + d, (bf & 0xFF).to(tl.uint8), mask=mo)
    tl.store(dst_ptr + d + 1, ((bf >> 8) & 0xFF).to(tl.uint8), mask=mo)


@triton.jit
def _q4_scale_to_marlin_kernel(src_ptr, dst_ptr, ids_ptr, tab_ptr, N, K, G, dst_count, src_stride, dst_stride,
                               SDT: tl.constexpr, SB: tl.constexpr, GB: tl.constexpr, SWAP: tl.constexpr, HAS_IDS: tl.constexpr,
                               BLOCK: tl.constexpr):
    _q4_scale_part(src_ptr, dst_ptr, ids_ptr, tab_ptr, N, K, G, dst_count, src_stride, dst_stride, tl.program_id(0), tl.program_id(1),
                   SDT, SB, GB, SWAP, HAS_IDS, BLOCK)


@triton.jit
def _q4_zp_nibble(src_ptr, base, f, tab_ptr, N, K, G, mo, NS: tl.constexpr, SB: tl.constexpr, GB: tl.constexpr,
                  SWAP: tl.constexpr):
    """The zero point at flat position f of marlin_zero_points' packed stream (before pack_cols), read from the q4w16 header."""
    f1 = (f // 8) * 8 + tl.load(tab_ptr + _Q4_TAB_INTER + (f % 8), mask=mo, other=0)
    c = (f1 // 64) * 64 + tl.load(tab_ptr + (f1 % 64), mask=mo, other=0)
    gi = c // N
    m_c = _swap_rows(c - gi * N, N, SWAP)
    safe_g = tl.where(mo, gi, 0)
    safe_m = tl.where(mo, m_c, 0)
    off, slot = _q4_src_slot(safe_g, safe_m, K, G, GB)
    return tl.load(src_ptr + base + off + NS * SB + slot, mask=mo, other=0).to(tl.int32) & 0xF


@triton.jit
def _q4_zp_part(src_ptr, dst_ptr, ids_ptr, tab_ptr, N, K, G, dst_count, src_stride, dst_stride, pid, ex,
                NS: tl.constexpr, SB: tl.constexpr, GB: tl.constexpr, SWAP: tl.constexpr, HAS_IDS: tl.constexpr, BLOCK: tl.constexpr):
    """Marlin int32 zero-point word bytes of [K/g, N/8] (byte q = nibbles 2(q%4), 2(q%4)+1 of word q//4) <- the q4w16 header zeros."""
    if HAS_IDS:
        e_src = tl.load(ids_ptr + ex).to(tl.int64)
    else:
        e_src = ex.to(tl.int64)
    base = e_src * src_stride
    q = pid * BLOCK + tl.arange(0, BLOCK)
    mo = q < dst_count
    f0 = (q // 4) * 8 + 2 * (q % 4)
    lo = _q4_zp_nibble(src_ptr, base, f0, tab_ptr, N, K, G, mo, NS, SB, GB, SWAP)
    hi = _q4_zp_nibble(src_ptr, base, f0 + 1, tab_ptr, N, K, G, mo, NS, SB, GB, SWAP)
    tl.store(dst_ptr + ex.to(tl.int64) * dst_stride + q.to(tl.int64), (lo | (hi << 4)).to(tl.uint8), mask=mo)


@triton.jit
def _q4_zp_to_marlin_kernel(src_ptr, dst_ptr, ids_ptr, tab_ptr, N, K, G, dst_count, src_stride, dst_stride,
                            NS: tl.constexpr, SB: tl.constexpr, GB: tl.constexpr, SWAP: tl.constexpr, HAS_IDS: tl.constexpr,
                            BLOCK: tl.constexpr):
    _q4_zp_part(src_ptr, dst_ptr, ids_ptr, tab_ptr, N, K, G, dst_count, src_stride, dst_stride, tl.program_id(0), tl.program_id(1),
                NS, SB, GB, SWAP, HAS_IDS, BLOCK)


@triton.jit
def _q4_header_part(s_ptr, z_ptr, dst_ptr, ids_ptr, tab_ptr, N, K, G, dst_count, s_stride, z_stride, dst_stride, pid, ex,
                    SDT: tl.constexpr, NS: tl.constexpr, SB: tl.constexpr, ZP: tl.constexpr, ZPB: tl.constexpr, GH: tl.constexpr,
                    GB: tl.constexpr, SWAP: tl.constexpr, HAS_IDS: tl.constexpr, BLOCK: tl.constexpr):
    """The q4w16 header of (row, 64-block) item o <- the Marlin bf16 scales (and int32 zeros) of the block's groups: the scale bytes in
    the shipped dtype, the zeros as uint8, the pad zero (the code bytes are the weight pass's)."""
    if HAS_IDS:
        e_src = tl.load(ids_ptr + ex).to(tl.int64)
    else:
        e_src = ex.to(tl.int64)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    mo = o < dst_count
    nb = K // 64
    m_c = o // nb
    blk = o - m_c * nb
    mrow = _swap_rows(m_c, N, SWAP)
    single = ((K // G) == 1).to(tl.int32)
    pw = 64 - 32 * single
    toff = 64 * single
    d = ex.to(tl.int64) * dst_stride + m_c.to(tl.int64) * (nb * GB) + blk.to(tl.int64) * GB
    for slot in tl.static_range(NS):
        gi = (blk * 64) // G + slot
        q = gi * N + mrow
        safe_q = tl.where(mo, q, 0)
        p = (safe_q // pw) * pw + tl.load(tab_ptr + _Q4_TAB_INV + toff + (safe_q % pw), mask=mo, other=0)
        sa = e_src * s_stride + 2 * p.to(tl.int64)
        bf = tl.load(s_ptr + sa, mask=mo, other=0).to(tl.uint32) | (tl.load(s_ptr + sa + 1, mask=mo, other=0).to(tl.uint32) << 8)
        raw = _q4_bf16_to_raw(bf, SDT)
        for j in tl.static_range(SB):
            tl.store(dst_ptr + d + slot * SB + j, ((raw >> (8 * j)) & 0xFF).to(tl.uint8), mask=mo)
        if ZP:
            f1 = (safe_q // 64) * 64 + tl.load(tab_ptr + _Q4_TAB_INV + (safe_q % 64), mask=mo, other=0)
            f = (f1 // 8) * 8 + tl.load(tab_ptr + _Q4_TAB_INVINTER + (f1 % 8), mask=mo, other=0)
            zb = tl.load(z_ptr + e_src * z_stride + (f // 2).to(tl.int64), mask=mo, other=0).to(tl.int32)
            zv = (zb >> ((f % 2) * 4)) & 0xF
            tl.store(dst_ptr + d + NS * SB + slot, zv.to(tl.uint8), mask=mo)
    for j in tl.static_range(NS * SB + ZPB, GH):
        tl.store(dst_ptr + d + j, tl.zeros([BLOCK], dtype=tl.uint8), mask=mo)


@triton.jit
def _q4_header_kernel(s_ptr, z_ptr, dst_ptr, ids_ptr, tab_ptr, N, K, G, dst_count, s_stride, z_stride, dst_stride,
                      SDT: tl.constexpr, NS: tl.constexpr, SB: tl.constexpr, ZP: tl.constexpr, ZPB: tl.constexpr, GH: tl.constexpr,
                      GB: tl.constexpr, SWAP: tl.constexpr, HAS_IDS: tl.constexpr, BLOCK: tl.constexpr):
    _q4_header_part(s_ptr, z_ptr, dst_ptr, ids_ptr, tab_ptr, N, K, G, dst_count, s_stride, z_stride, dst_stride, tl.program_id(0),
                    tl.program_id(1), SDT, NS, SB, ZP, ZPB, GH, GB, SWAP, HAS_IDS, BLOCK)


@triton.jit
def _q4_block_to_marlin_kernel(
    r13, r2, w13, s13, z13, w2, s2, z2, ids_ptr, inv_w, perm_w, tab_ptr,
    N13, K13, G13, N2, K2, G2,
    r13_ss, r2_ss, w13_ds, s13_ds, z13_ds, w2_ds, s2_ds, z2_ds,
    sc13, zc13, sc2, zc2,
    SDT: tl.constexpr, NS: tl.constexpr, SB: tl.constexpr, ZP: tl.constexpr, GH: tl.constexpr, GB: tl.constexpr,
    SWAP: tl.constexpr, HAS_IDS: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_S: tl.constexpr,
):
    """formhp-awqway-1031: a whole q4w16 expert block -> the grouped arena's Marlin fields in ONE launch (the NVFP4 one-launch unit's
    form, formhp-onelaunch-1029): program_id(2) picks the pass -- w13 codes, s13, z13, w2 codes, s2, z2; a program past its pass is
    masked off. w13 swaps its halves when SWAP (the swap's [up, gate] rows), w2 never. Same bytes as the separate launches."""
    pid = tl.program_id(0)
    ex = tl.program_id(1)
    part = tl.program_id(2)
    if part == 0:
        _weight_part(r13, w13, ids_ptr, inv_w, perm_w, N13, K13, r13_ss, w13_ds, pid, ex, 2, 1, SWAP, HAS_IDS, BLOCK_W, GB, GH)
    elif part == 1:
        _q4_scale_part(r13, s13, ids_ptr, tab_ptr, N13, K13, G13, sc13, r13_ss, s13_ds, pid, ex, SDT, SB, GB, SWAP, HAS_IDS, BLOCK_S)
    elif part == 2:
        if ZP:
            _q4_zp_part(r13, z13, ids_ptr, tab_ptr, N13, K13, G13, zc13, r13_ss, z13_ds, pid, ex, NS, SB, GB, SWAP, HAS_IDS, BLOCK_S)
    elif part == 3:
        _weight_part(r2, w2, ids_ptr, inv_w, perm_w, N2, K2, r2_ss, w2_ds, pid, ex, 2, 1, False, HAS_IDS, BLOCK_W, GB, GH)
    elif part == 4:
        _q4_scale_part(r2, s2, ids_ptr, tab_ptr, N2, K2, G2, sc2, r2_ss, s2_ds, pid, ex, SDT, SB, GB, False, HAS_IDS, BLOCK_S)
    else:
        if ZP:
            _q4_zp_part(r2, z2, ids_ptr, tab_ptr, N2, K2, G2, zc2, r2_ss, z2_ds, pid, ex, NS, SB, GB, False, HAS_IDS, BLOCK_S)


@triton.jit
def _q4_block_to_rows_kernel(
    w13, s13, z13, w2, s2, z2, r13, r2, ids_ptr, inv_w, perm_w, tab_ptr,
    N13, K13, G13, N2, K2, G2,
    w13_ss, s13_ss, z13_ss, w2_ss, s2_ss, z2_ss, r13_ds, r2_ds,
    hc13, hc2,
    SDT: tl.constexpr, NS: tl.constexpr, SB: tl.constexpr, ZP: tl.constexpr, ZPB: tl.constexpr, GH: tl.constexpr, GB: tl.constexpr,
    SWAP: tl.constexpr, HAS_IDS: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_S: tl.constexpr,
):
    """formhp-awqway-1031: the grouped arena's Marlin fields -> q4w16 rows in ONE launch: w13 codes, w13 headers, w2 codes, w2 headers."""
    pid = tl.program_id(0)
    ex = tl.program_id(1)
    part = tl.program_id(2)
    if part == 0:
        _weight_part(w13, r13, ids_ptr, inv_w, perm_w, N13, K13, w13_ss, r13_ds, pid, ex, 1, 2, SWAP, HAS_IDS, BLOCK_W, GB, GH)
    elif part == 1:
        _q4_header_part(s13, z13, r13, ids_ptr, tab_ptr, N13, K13, G13, hc13, s13_ss, z13_ss, r13_ds, pid, ex, SDT, NS, SB, ZP, ZPB, GH,
                        GB, SWAP, HAS_IDS, BLOCK_S)
    elif part == 2:
        _weight_part(w2, r2, ids_ptr, inv_w, perm_w, N2, K2, w2_ss, r2_ds, pid, ex, 1, 2, False, HAS_IDS, BLOCK_W, GB, GH)
    else:
        _q4_header_part(s2, z2, r2, ids_ptr, tab_ptr, N2, K2, G2, hc2, s2_ss, z2_ss, r2_ds, pid, ex, SDT, NS, SB, ZP, ZPB, GH, GB,
                        False, HAS_IDS, BLOCK_S)


def _q4_check(n: int, k: int, geom: Q4Geom) -> int:
    """K / g of a q4w16 matrix of N rows and K values, or ValueError naming what the Marlin arena / the passes need."""
    g = geom.group_of(k)
    if n % 64 or k % 64:
        raise ValueError(f"q4w16: N and K must be multiples of 64, got N={n} K={k}")
    if g != 32 and g % 64:
        raise ValueError(f"q4w16: group {g}: the 64-value blocks need group 32 or a multiple of 64")
    if k % g:
        raise ValueError(f"q4w16: K={k} is no multiple of the group {g}")
    kg = k // g
    if (kg * n) % (64 if kg > 1 else 32) or (geom.zp and (kg * n) % 64):
        raise ValueError(f"q4w16: (K/g x N) = {kg * n} is no whole chunk of the Marlin scale / zero-point permutation")
    return kg


def q4_rows_to_marlin(rows: torch.Tensor, n: int, k: int, geom: Q4Geom, ids: Optional[torch.Tensor] = None, swap: bool = False,
                      block: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """q4w16 rows uint8 [E, N, K/64, GB] (one matrix stack; ``ids`` = the experts to take) -> Marlin (codes int32 [E', K/16, 2N],
    scales bf16 [E', K/g, N], zeros int32 [E', K/g, N/8] or None). ``swap`` = the rows are [up, gate] while Marlin is [gate, up]."""
    kg = _q4_check(n, k, geom)
    dev = rows.device
    rb = _as_bytes(rows)
    ids_t = None if ids is None else ids.to(device=dev, dtype=torch.int32).contiguous()
    w = convert_weights(rows, L.GGML, L.MARLIN, n, k, ids_t, swap, None, block, geom.block_bytes, geom.header)
    n_ex, src_stride = _n_experts_and_src_stride(rows, ids_t)
    tab = q4_tables(str(dev))
    bsz = resolve_block(block, L.GGML, L.MARLIN, "scales")
    s = torch.empty((n_ex, kg, n), dtype=torch.bfloat16, device=dev)
    cnt = kg * n
    _q4_scale_to_marlin_kernel[(triton.cdiv(cnt, bsz), n_ex)](
        rb, s.view(torch.uint8), ids_t if ids_t is not None else rb, tab, n, k, geom.group_of(k), cnt, src_stride,
        s[0].numel() * 2, SDT=geom.sdt, SB=geom.sb, GB=geom.block_bytes, SWAP=bool(swap), HAS_IDS=ids_t is not None, BLOCK=bsz)
    z = None
    if geom.zp:
        z = torch.empty((n_ex, kg, n // 8), dtype=torch.int32, device=dev)
        zc = kg * n // 2
        _q4_zp_to_marlin_kernel[(triton.cdiv(zc, bsz), n_ex)](
            rb, z.view(torch.uint8), ids_t if ids_t is not None else rb, tab, n, k, geom.group_of(k), zc, src_stride,
            z[0].numel() * 4, NS=geom.n_s, SB=geom.sb, GB=geom.block_bytes, SWAP=bool(swap), HAS_IDS=ids_t is not None, BLOCK=bsz)
    return w, s, z


def marlin_to_q4_rows(w: torch.Tensor, s: torch.Tensor, z: Optional[torch.Tensor], n: int, k: int, geom: Q4Geom,
                      ids: Optional[torch.Tensor] = None, swap: bool = False, block: Optional[int] = None) -> torch.Tensor:
    """The exact inverse of :func:`q4_rows_to_marlin` (scales: the arena's bf16 in the shipped dtype) -> uint8 [E', N, K/64, GB]."""
    kg = _q4_check(n, k, geom)
    if s.dtype != torch.bfloat16 or tuple(s.shape[1:]) != (kg, n):
        raise ValueError(f"q4w16: Marlin scales {tuple(s.shape)} {s.dtype}, expected bf16 [E, {kg}, {n}]")
    if geom.zp and (z is None or tuple(z.shape[1:]) != (kg, n // 8)):
        raise ValueError(f"q4w16: int-zp needs Marlin zeros [E, {kg}, {n // 8}], got {None if z is None else tuple(z.shape)}")
    dev = w.device
    ids_t = None if ids is None else ids.to(device=dev, dtype=torch.int32).contiguous()
    out = convert_weights(w, L.MARLIN, L.GGML, n, k, ids_t, swap, None, block, geom.block_bytes, geom.header)
    n_ex = int(out.shape[0])
    tab = q4_tables(str(dev))
    bsz = resolve_block(block, L.MARLIN, L.GGML, "scales")
    sb_ = _as_bytes(s)
    zb_ = _as_bytes(z) if z is not None else sb_
    cnt = n * (k // 64)
    _q4_header_kernel[(triton.cdiv(cnt, bsz), n_ex)](
        sb_, zb_, out, ids_t if ids_t is not None else sb_, tab, n, k, geom.group_of(k), cnt, s[0].numel() * 2,
        (z[0].numel() * 4) if z is not None else 0, out[0].numel(), SDT=geom.sdt, NS=geom.n_s, SB=geom.sb, ZP=bool(geom.zp),
        ZPB=geom.n_s if geom.zp else 0,
        GH=geom.header, GB=geom.block_bytes, SWAP=bool(swap), HAS_IDS=ids_t is not None, BLOCK=bsz)
    return out


def _q4_rows_to_marlin_one(r13: torch.Tensor, r2: torch.Tensor, h: int, i: int, geom: Q4Geom, ids_t: Optional[torch.Tensor],
                           swap13: bool, block: Optional[int]) -> Dict[str, torch.Tensor]:
    """formhp-awqway-1031: :func:`convert_q4` ggml -> Marlin of a whole block in ONE launch (``_q4_block_to_marlin_kernel``)."""
    n13, k13, n2, k2 = 2 * i, h, h, i
    kg13, kg2 = _q4_check(n13, k13, geom), _q4_check(n2, k2, geom)
    for t, n, k in ((r13, n13, k13), (r2, n2, k2)):
        if tuple(t.shape[1:]) != _weight_shape(L.GGML, 1, n, k, geom.block_bytes)[1:]:
            raise ValueError(f"q4w16 rows {tuple(t.shape)} do not match N={n} K={k} B={geom.block_bytes}")
    dev = r13.device
    b13, b2 = _as_bytes(r13), _as_bytes(r2)
    e = int(ids_t.numel()) if ids_t is not None else int(r13.shape[0])
    w13 = torch.empty(_weight_shape(L.MARLIN, e, n13, k13), dtype=torch.int32, device=dev)
    w2 = torch.empty(_weight_shape(L.MARLIN, e, n2, k2), dtype=torch.int32, device=dev)
    s13 = torch.empty((e, kg13, n13), dtype=torch.bfloat16, device=dev)
    s2 = torch.empty((e, kg2, n2), dtype=torch.bfloat16, device=dev)
    z13 = torch.empty((e, kg13, n13 // 8), dtype=torch.int32, device=dev) if geom.zp else None
    z2 = torch.empty((e, kg2, n2 // 8), dtype=torch.int32, device=dev) if geom.zp else None
    inv_w, perm_w = kernel_tables(str(dev))[:2]
    tab = q4_tables(str(dev))
    bw = resolve_block(block, L.GGML, L.MARLIN, "weights")
    bsz = resolve_block(block, L.GGML, L.MARLIN, "scales")
    sc13, sc2, zc13, zc2 = kg13 * n13, kg2 * n2, kg13 * n13 // 2, kg2 * n2 // 2
    progs = max(triton.cdiv(n13 * (k13 // 2), bw), triton.cdiv(n2 * (k2 // 2), bw), triton.cdiv(max(sc13, sc2), bsz))
    zb13 = z13.view(torch.uint8) if z13 is not None else s13.view(torch.uint8)
    zb2 = z2.view(torch.uint8) if z2 is not None else s2.view(torch.uint8)
    _q4_block_to_marlin_kernel[(progs, e, 6)](
        b13, b2, w13.view(torch.uint8), s13.view(torch.uint8), zb13, w2.view(torch.uint8), s2.view(torch.uint8), zb2,
        ids_t if ids_t is not None else b13, inv_w, perm_w, tab,
        n13, k13, geom.group_of(k13), n2, k2, geom.group_of(k2),
        r13[0].numel(), r2[0].numel(), w13[0].numel() * 4, s13[0].numel() * 2, (z13[0].numel() * 4) if z13 is not None else 0,
        w2[0].numel() * 4, s2[0].numel() * 2, (z2[0].numel() * 4) if z2 is not None else 0,
        sc13, zc13, sc2, zc2,
        SDT=geom.sdt, NS=geom.n_s, SB=geom.sb, ZP=bool(geom.zp), GH=geom.header, GB=geom.block_bytes, SWAP=bool(swap13),
        HAS_IDS=ids_t is not None, BLOCK_W=bw, BLOCK_S=bsz)
    out = {"w13": w13, "s13": s13, "w2": w2, "s2": s2}
    if geom.zp:
        out.update(z13=z13, z2=z2)
    return out


def _q4_marlin_to_rows_one(src_block, geom: Q4Geom, ids_t: Optional[torch.Tensor], swap13: bool,
                           block: Optional[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """formhp-awqway-1031: :func:`convert_q4` Marlin -> ggml of a whole block in ONE launch (``_q4_block_to_rows_kernel``)."""
    h, i = int(src_block.hidden), int(src_block.inter)
    n13, k13, n2, k2 = 2 * i, h, h, i
    kg13, kg2 = _q4_check(n13, k13, geom), _q4_check(n2, k2, geom)
    w13, w2, s13, s2 = src_block.w13, src_block.w2, src_block.s13, src_block.s2
    z13, z2 = getattr(src_block, "z13", None), getattr(src_block, "z2", None)
    for s_, kg, n in ((s13, kg13, n13), (s2, kg2, n2)):
        if s_.dtype != torch.bfloat16 or tuple(s_.shape[1:]) != (kg, n):
            raise ValueError(f"q4w16: Marlin scales {tuple(s_.shape)} {s_.dtype}, expected bf16 [E, {kg}, {n}]")
    if geom.zp and (z13 is None or z2 is None):
        raise ValueError("q4w16: int-zp needs the Marlin zero points z13 / z2")
    dev = w13.device
    e = int(ids_t.numel()) if ids_t is not None else int(w13.shape[0])
    r13 = torch.empty(_weight_shape(L.GGML, e, n13, k13, geom.block_bytes), dtype=torch.uint8, device=dev)
    r2 = torch.empty(_weight_shape(L.GGML, e, n2, k2, geom.block_bytes), dtype=torch.uint8, device=dev)
    inv_w, perm_w = kernel_tables(str(dev))[:2]
    tab = q4_tables(str(dev))
    bw = resolve_block(block, L.MARLIN, L.GGML, "weights")
    bsz = resolve_block(block, L.MARLIN, L.GGML, "scales")
    hc13, hc2 = n13 * (k13 // 64), n2 * (k2 // 64)
    progs = max(triton.cdiv(n13 * (k13 // 2), bw), triton.cdiv(n2 * (k2 // 2), bw), triton.cdiv(max(hc13, hc2), bsz))
    zb13 = _as_bytes(z13) if z13 is not None else _as_bytes(s13)
    zb2 = _as_bytes(z2) if z2 is not None else _as_bytes(s2)
    _q4_block_to_rows_kernel[(progs, e, 4)](
        _as_bytes(w13), _as_bytes(s13), zb13, _as_bytes(w2), _as_bytes(s2), zb2, r13, r2,
        ids_t if ids_t is not None else r13, inv_w, perm_w, tab,
        n13, k13, geom.group_of(k13), n2, k2, geom.group_of(k2),
        w13[0].numel() * 4, s13[0].numel() * 2, (z13[0].numel() * 4) if z13 is not None else 0,
        w2[0].numel() * 4, s2[0].numel() * 2, (z2[0].numel() * 4) if z2 is not None else 0, r13[0].numel(), r2[0].numel(),
        hc13, hc2,
        SDT=geom.sdt, NS=geom.n_s, SB=geom.sb, ZP=bool(geom.zp), ZPB=geom.n_s if geom.zp else 0, GH=geom.header,
        GB=geom.block_bytes, SWAP=bool(swap13), HAS_IDS=ids_t is not None, BLOCK_W=bw, BLOCK_S=bsz)
    return r13, r2


def convert_q4(src_block, layout_dst: str, geom: Q4Geom, ids: Optional[Sequence[int]] = None, swap13: bool = True,
               block: Optional[int] = None):
    """A whole q4w16 expert block (``GgmlExpertBlock`` with w13 [E, 2I, H/64, GB] in [up, gate] order when ``swap13`` -- the
    swap's convention, as NVFP4's -- and w2 [E, H, I/64, GB]) <-> Marlin. ggml -> Marlin: ``{"w13", "s13", "w2", "s2"[, "z13",
    "z2"]}``; Marlin -> ggml: a ``GgmlExpertBlock`` (factors 1.0, scale_kind SCALE_Q4)."""
    layout_src = _layout_of(src_block)
    dev = _device_of(src_block)
    ids_t = None if ids is None else torch.as_tensor(list(ids), dtype=torch.int32, device=dev)
    if layout_src == L.GGML and layout_dst == L.MARLIN:
        h, i = int(src_block.w13.shape[2]) * 64, int(src_block.w13.shape[1]) // 2
        if _one_launch_on():   # formhp-awqway-1031: the whole block in one launch, as NVFP4's conversion unit
            return _q4_rows_to_marlin_one(src_block.w13, src_block.w2, h, i, geom, ids_t, swap13, block)
        w13, s13, z13 = q4_rows_to_marlin(src_block.w13, 2 * i, h, geom, ids_t, swap13, block)
        w2, s2, z2 = q4_rows_to_marlin(src_block.w2, h, i, geom, ids_t, False, block)
        out = {"w13": w13, "s13": s13, "w2": w2, "s2": s2}
        if geom.zp:
            out.update(z13=z13, z2=z2)
        return out
    if layout_src == L.MARLIN and layout_dst == L.GGML:
        h, i = int(src_block.hidden), int(src_block.inter)
        if _one_launch_on():
            r13, r2 = _q4_marlin_to_rows_one(src_block, geom, ids_t, swap13, block)
            one = torch.ones(int(r13.shape[0]), dtype=torch.float32, device=dev)
            return GgmlExpertBlock(r13, r2, one, one.clone(), scale_kind=SCALE_Q4)
        r13 = marlin_to_q4_rows(src_block.w13, src_block.s13, getattr(src_block, "z13", None), 2 * i, h, geom, ids_t, swap13,
                                block)
        r2 = marlin_to_q4_rows(src_block.w2, src_block.s2, getattr(src_block, "z2", None), h, i, geom, ids_t, False, block)
        one = torch.ones(int(r13.shape[0]), dtype=torch.float32, device=dev)
        return GgmlExpertBlock(r13, r2, one, one.clone(), scale_kind=SCALE_Q4)
    raise ValueError(f"q4w16 layout kernels convert ggml <-> Marlin only, not {layout_src} -> {layout_dst}")


def q4_gate_up_to_marlin_gpu(w13_gate_up: torch.Tensor, w2: torch.Tensor, gs13=None, gs2=None,
                             param_dtype: torch.dtype = torch.bfloat16, geom: Optional[Q4Geom] = None,
                             block: Optional[int] = None) -> L.MarlinExpertBlock:
    """The cold ring's converter for q4w16 CPU rows (``[E, 2I, H/64, GB]`` [gate, up] / ``[E, H, I/64, GB]``, the ring halves) -> the
    grouped arena's Marlin block ([gate, up]; bf16 scales; zeros for int-zp) in the layout kernels (no swap: both sides [gate, up]).
    ``gs13`` / ``gs2`` are accepted for the converter signature and unused (the group formats have no per-expert factor). Another
    ``param_dtype`` than bf16 is refused (the grouped arena's scales are the activation dtype, bf16 on this line)."""
    if param_dtype != torch.bfloat16:
        raise ValueError(f"q4w16 cold converter: param dtype {param_dtype} (the layout kernels write bf16 scales)")
    if geom is None:
        from flliper.srt import formhp_expert_format as _ef

        geom = q4_geom_of(_ef.current().descriptor)
    h, i = int(w13_gate_up.shape[2]) * 64, int(w13_gate_up.shape[1]) // 2
    if _one_launch_on():   # one launch per wave (the ring's hot path)
        f = _q4_rows_to_marlin_one(w13_gate_up, w2, h, i, geom, None, False, block)
        return L.MarlinExpertBlock(f["w13"], f["w2"], f["s13"], f["s2"], None, None, fmt="grouped", z13=f.get("z13"), z2=f.get("z2"))
    w13, s13, z13 = q4_rows_to_marlin(w13_gate_up, 2 * i, h, geom, None, False, block)
    w2m, s2, z2 = q4_rows_to_marlin(w2, h, i, geom, None, False, block)
    return L.MarlinExpertBlock(w13, w2m, s13, s2, None, None, fmt="grouped", z13=z13, z2=z2)
