# SPDX-License-Identifier: Apache-2.0
"""Native N-bit weight-only GEMM (W{1..8}A16) on the compressed-tensors ``pack-quantized`` bytes AS THEY ARE IN THE CHECKPOINT.

Why:
the 6-bit dense
projections of Minachist's Qwen3.8-Flash-Next were widened to 8 bit at load and computed by the 8-bit Marlin kernel. This module
computes any bit width 1..8 (symmetric or with a zero point, group / channel / act-order scales) straight from the checkpoint
packing: the int32 words stay in VRAM exactly as loaded, the codes are extracted in the kernel, nothing is rewritten.

Prior art (searched first, see the desk report): no ready kernel covers integer 3/5/6-bit groups on sm_86 AND sm_120 -- BitBLAS
(MIT, archived 02/2026) has no INT6 and needs its own weight layout; GemLite (Apache-2.0) supports 1/2/4/8 bit only; torchao's
UIntx path is GemLite; FP6-LLM / Quant-LLM (TC-FPx) is e3m2 floating point with a bit-plane layout; Marlin/machete (vLLM) know
u4/u4b8/u8b128 (machete sm90 only); llama.cpp Q6_K and EXL2 use their own block/scale formats (scale requantisation = format
change). The kernel below follows the Triton W4A16 design of vLLM's ``triton_scaled_mm`` / compressed-tensors' MXFP6 forward
(PR #952: in-register unpack, ``tl.dot``), generalised to every bit width and both packings found in the wild.

Packings (``layout``):

* ``LAYOUT_DENSE`` (0): little-endian bitstream per row -- element e occupies bits [e*b, e*b+b) of the row, a code may straddle two
  int32 words. AutoRound's export writes this (measured on Minachist: 6-bit [10240, 480] for 2560 inputs = 2560*6/32).
* ``LAYOUT_WORD`` (1): ``compressed_tensors.pack_to_int32`` (0.17): ``pf = 32 // b`` codes per int32, element e in word e // pf at
  bit (e % pf) * b, the top 32 - pf*b bits unused.
For b in {1, 2, 4, 8} the two are the same bytes.

Values: stored codes are unsigned; symmetric ``w = (c - 2**(b-1)) * s``; with a zero point ``w = (c - z) * s`` (compressed-tensors
packs both the weight and the zero point with the same +2**(b-1) offset, which cancels).

Exactness: ``c - z`` is an integer with |c - z| <= 255, exact in bf16/fp16, so the tensor-core product ``x * (c - z)`` is exact
in fp32. The scale is applied AFTER the dot per K tile (``SCALE_TILE``: the tile lies inside one group) or once per row
(``SCALE_CHANNEL``), in fp32, from the scale tensor in its CHECKPOINT dtype (fp16 stays fp16 -- no rounding to bf16). The weight
value the kernel multiplies with is therefore exactly the checkpoint's ``(c - z) * s``; the only rounding is the fp32
accumulation and the final cast to the activation dtype. Only ``SCALE_ELEM`` (act-order ``g_idx``, or a group size the K tile
cannot divide) forms ``(c - z) * s`` per element and rounds it to the activation dtype before the dot.

CUDA graphs: no autotune, no host sync; every constexpr and the grid come from host ints (shapes + ``pick_config``). The split-K
partials go to an fp32 workspace and are summed by ``torch.sum`` (deterministic, no atomics).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # noqa: BLE001 -- CPU-only environments still get the torch reference
    _HAVE_TRITON = False

LAYOUT_DENSE = 0
LAYOUT_WORD = 1

SCALE_TILE = 0
SCALE_CHANNEL = 1
SCALE_ELEM = 2

SUPPORTED_BITS = (1, 2, 3, 4, 5, 6, 7, 8)


# --------------------------------------------------------------------------------------------------------------------------------
# geometry (host side, shared by the scheme, the tests and the kernel wrapper)
# --------------------------------------------------------------------------------------------------------------------------------


def words_per_row(n_elems: int, bits: int, layout: int) -> int:
    """int32 words one row of ``n_elems`` codes occupies in ``layout``."""
    if layout == LAYOUT_DENSE:
        return -(-n_elems * bits // 32)
    pf = 32 // bits
    return -(-n_elems // pf)


def detect_layout(words: int, n_elems: int, bits: int) -> int:
    """Which packing a row of ``n_elems`` codes stored in ``words`` int32 uses. Raises if neither fits, or if both fit with
    different bytes (only possible for tiny rows of a non-divisor width)."""
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"pack-quantized: {bits}-bit codes are not supported (1..8)")
    dense = words_per_row(n_elems, bits, LAYOUT_DENSE)
    word = words_per_row(n_elems, bits, LAYOUT_WORD)
    if 32 % bits == 0:
        if words != dense:
            raise ValueError(f"pack-quantized: {n_elems} {bits}-bit codes need {dense} int32 words per row, found {words}")
        return LAYOUT_DENSE
    if dense == word:
        if n_elems <= 32 // bits:  # one word, same bits in both packings
            return LAYOUT_DENSE
        raise ValueError(
            f"pack-quantized: {n_elems} {bits}-bit codes in {words} words is ambiguous (dense bitstream and per-word packing "
            "have the same word count but different bytes)"
        )
    if words == dense:
        return LAYOUT_DENSE
    if words == word:
        return LAYOUT_WORD
    raise ValueError(
        f"pack-quantized: {n_elems} {bits}-bit codes fit neither the dense bitstream ({dense} words) nor the per-word packing "
        f"({word} words); found {words}"
    )


def scale_mode_for(group: int, k: int, has_g_idx: bool) -> int:
    """``group`` = -1 or >= k: one scale per row. A power-of-two group >= 16 lets the K tile sit inside one group."""
    if has_g_idx:
        return SCALE_ELEM
    if group == -1 or group >= k:
        return SCALE_CHANNEL
    if group >= 16 and (group & (group - 1)) == 0:
        return SCALE_TILE
    return SCALE_ELEM


# --------------------------------------------------------------------------------------------------------------------------------
# torch reference (CPU or GPU): the checkpoint's own semantics, used by the tests and as the readable definition
# --------------------------------------------------------------------------------------------------------------------------------


def unpack_codes_ref(packed: torch.Tensor, bits: int, n_elems: int, layout: int) -> torch.Tensor:
    """[rows, words] int32 -> [rows, n_elems] int32 unsigned codes, packing ``layout`` along dim 1."""
    w = packed.to(torch.int64) & 0xFFFFFFFF
    e = torch.arange(n_elems, device=packed.device, dtype=torch.int64)
    mask = (1 << bits) - 1
    if layout == LAYOUT_WORD:
        pf = 32 // bits
        word = e // pf
        shift = (e % pf) * bits
        return ((w[:, word] >> shift) & mask).to(torch.int32)
    bit0 = e * bits
    word = bit0 // 32
    shift = bit0 % 32
    lo = w[:, word] >> shift
    nxt = torch.clamp(word + 1, max=w.shape[1] - 1)
    spill = (shift + bits) > 32
    hi = torch.where(spill.unsqueeze(0), w[:, nxt] << (32 - shift), torch.zeros_like(lo))
    return ((lo | hi) & mask).to(torch.int32)


def dequant_ref(
    packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    bits: int,
    k: int,
    group: int,
    layout: int,
    zero_point: Optional[torch.Tensor] = None,
    zp_layout: int = LAYOUT_DENSE,
    g_idx: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Exact dequantized weight [N, K] = (code - zero) * scale, computed in ``dtype`` (float64/float32 are exact for b <= 8 and
    an fp16/bf16 scale)."""
    n = packed.shape[0]
    codes = unpack_codes_ref(packed, bits, k, layout).to(torch.int64)
    if g_idx is not None:
        grp = g_idx.to(torch.int64)
    elif group == -1 or group >= k:
        grp = torch.zeros(k, dtype=torch.int64, device=packed.device)
    else:
        grp = torch.arange(k, device=packed.device, dtype=torch.int64) // group
    if zero_point is not None:
        z = unpack_codes_ref(zero_point.t().contiguous(), bits, n, zp_layout).t().to(torch.int64)  # [N, NG]
        zz = z[:, grp]
    else:
        zz = 1 << (bits - 1)
    s = scale.to(dtype)[:, grp]
    return (codes - zz).to(dtype) * s


# --------------------------------------------------------------------------------------------------------------------------------
# Triton kernels
# --------------------------------------------------------------------------------------------------------------------------------

if _HAVE_TRITON:

    @triton.jit
    def _codes(ptr, base, e, msk, wstride, BITS: tl.constexpr, LAYOUT: tl.constexpr, PF: tl.constexpr):
        """Unsigned codes of elements ``e``. ``ptr`` is the int32 packing viewed as BYTES (little endian); the int32 word w of
        the addressed row/column starts at byte ``base + w * wstride`` (weights: rows are contiguous words, wstride = 4; zero
        points: words run down the rows, wstride = the row stride in bytes).

        Bytes, not words: a code never spans more than two bytes (b <= 8), so one or two 1-byte gathers per element read
        exactly the packing -- int32 gathers were staged by the pipeliner as 8 bytes of shared memory per element (measured
        180 KB for a 128x128x64 tile at 3 stages, beyond the 99 KB of sm_86/sm_120)."""
        if LAYOUT == 0:
            pos = e * BITS
        else:
            word_i = e // PF
            pos = word_i * 32 + (e - word_i * PF) * BITS
        sh = pos & 7
        lo = tl.load(ptr + base + (pos >> 5) * wstride + ((pos >> 3) & 3), mask=msk, other=0).to(tl.int32)
        v = lo >> sh
        if (8 % BITS) != 0:
            nxt = (pos | 7) + 1
            spill = (sh + BITS) > 8
            hi = tl.load(ptr + base + (nxt >> 5) * wstride + ((nxt >> 3) & 3), mask=msk & spill, other=0).to(tl.int32)
            v = v | (hi << (8 - sh))
        return v & ((1 << BITS) - 1)

    @triton.jit
    def _wna16_nbit_gemm_kernel(
        x_ptr, w_ptr, s_ptr, z_ptr, g_ptr, bias_ptr, out_ptr,
        M, N, K, K_SPLIT,
        stride_xm, stride_wn, stride_sn, stride_zw, stride_om, stride_os,
        BITS: tl.constexpr, LAYOUT: tl.constexpr, PF: tl.constexpr,
        GROUP: tl.constexpr, SCALE_MODE: tl.constexpr,
        HAS_ZP: tl.constexpr, ZLAYOUT: tl.constexpr, ZPF: tl.constexpr,
        HAS_GIDX: tl.constexpr, HAS_BIAS: tl.constexpr, PARTIAL: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        m_ok = rm < M
        n_ok = rn < N
        rn64 = rn.to(tl.int64)
        w_row = rn64[:, None] * stride_wn
        x_row = rm.to(tl.int64)[:, None] * stride_xm
        k_lo = pid_k * K_SPLIT
        k_hi = tl.minimum(K, k_lo + K_SPLIT)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_lo, k_hi, BLOCK_K):
            kk = k0 + rk
            k_ok = kk < k_hi
            x = tl.load(x_ptr + x_row + kk[None, :], mask=m_ok[:, None] & k_ok[None, :], other=0.0)
            wmask = n_ok[:, None] & k_ok[None, :]
            q = _codes(w_ptr, w_row, kk[None, :], wmask, 4, BITS, LAYOUT, PF)
            if SCALE_MODE == 2:
                if HAS_GIDX:
                    grp = tl.load(g_ptr + kk, mask=k_ok, other=0)
                else:
                    grp = kk // GROUP
                s = tl.load(s_ptr + rn64[:, None] * stride_sn + grp[None, :], mask=wmask, other=0.0).to(tl.float32)
                if HAS_ZP:
                    z = _codes(z_ptr, grp[None, :] * 4, rn[:, None], wmask, stride_zw, BITS, ZLAYOUT, ZPF)
                    q = q - z
                else:
                    q = q - (1 << (BITS - 1))
                w = (q.to(tl.float32) * s).to(x.dtype)
                acc += tl.dot(x, tl.trans(w))
            else:
                if SCALE_MODE == 0:
                    gcol = k0 // GROUP
                else:
                    gcol = 0
                if HAS_ZP:
                    z = _codes(z_ptr, gcol * 4, rn, n_ok, stride_zw, BITS, ZLAYOUT, ZPF)
                    q = q - z[:, None]
                else:
                    q = q - (1 << (BITS - 1))
                w = q.to(tl.float32).to(x.dtype)  # |q| <= 255: exact in bf16 / fp16
                part = tl.dot(x, tl.trans(w))
                if SCALE_MODE == 0:
                    s = tl.load(s_ptr + rn64 * stride_sn + gcol, mask=n_ok, other=0.0).to(tl.float32)
                    acc += part * s[None, :]
                else:
                    acc += part
        if SCALE_MODE == 1:
            s1 = tl.load(s_ptr + rn64 * stride_sn, mask=n_ok, other=0.0).to(tl.float32)
            acc = acc * s1[None, :]
        out_offs = rm.to(tl.int64)[:, None] * stride_om + rn64[None, :]
        omask = m_ok[:, None] & n_ok[None, :]
        if PARTIAL:
            tl.store(out_ptr + pid_k * stride_os + out_offs, acc, mask=omask)
        else:
            if HAS_BIAS:
                acc += tl.load(bias_ptr + rn, mask=n_ok, other=0.0).to(tl.float32)[None, :]
            tl.store(out_ptr + out_offs, acc.to(out_ptr.dtype.element_ty), mask=omask)

    @triton.jit
    def _splitk_reduce_kernel(ws_ptr, bias_ptr, out_ptr, MN, N, SPLITS: tl.constexpr, HAS_BIAS: tl.constexpr,
                              BLOCK: tl.constexpr):
        """out = sum over the split-K partials (fixed order: deterministic) + bias, cast -- ONE launch per linear."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = offs < MN
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for i in tl.static_range(SPLITS):
            acc += tl.load(ws_ptr + i * MN + offs, mask=ok, other=0.0)
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs % N, mask=ok, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=ok)

    @triton.jit
    def _wna16_nbit_dequant_kernel(
        w_ptr, s_ptr, z_ptr, g_ptr, out_ptr,
        N, K,
        stride_wn, stride_sn, stride_zw, stride_on,
        BITS: tl.constexpr, LAYOUT: tl.constexpr, PF: tl.constexpr,
        GROUP: tl.constexpr, SCALE_MODE: tl.constexpr,
        HAS_ZP: tl.constexpr, ZLAYOUT: tl.constexpr, ZPF: tl.constexpr, HAS_GIDX: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """(code - zero) * scale in fp32 per element, with the GEMM kernel's own unpack -- exact, for the bit-equality tests."""
        rn = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        kk = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
        n_ok = rn < N
        k_ok = kk < K
        msk = n_ok[:, None] & k_ok[None, :]
        rn64 = rn.to(tl.int64)
        q = _codes(w_ptr, rn64[:, None] * stride_wn, kk[None, :], msk, 4, BITS, LAYOUT, PF)
        if HAS_GIDX:
            grp = tl.load(g_ptr + kk, mask=k_ok, other=0)
        elif SCALE_MODE == 1:
            grp = kk * 0
        else:
            grp = kk // GROUP
        if HAS_ZP:
            q = q - _codes(z_ptr, grp[None, :] * 4, rn[:, None], msk, stride_zw, BITS, ZLAYOUT, ZPF)
        else:
            q = q - (1 << (BITS - 1))
        s = tl.load(s_ptr + rn64[:, None] * stride_sn + grp[None, :], mask=msk, other=0.0).to(tl.float32)
        # (c - z) * s is exact in fp32; a bf16/fp16 output is ONE round-to-nearest-even of that exact product
        tl.store(out_ptr + rn64[:, None] * stride_on + kk[None, :], (q.to(tl.float32) * s).to(out_ptr.dtype.element_ty),
                 mask=msk)


# --------------------------------------------------------------------------------------------------------------------------------
# launch configuration (host ints only: graph-safe)
# --------------------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NbitConfig:
    block_m: int
    block_n: int
    block_k: int
    split_k: int
    num_warps: int
    num_stages: int


@functools.lru_cache(maxsize=16)
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _block_k(group: int, k: int, scale_mode: int, small_m: bool) -> int:
    cap = 128 if small_m else 64
    if scale_mode == SCALE_TILE:
        return max(16, min(group, cap))
    return cap


def pick_config(m: int, n: int, k: int, group: int, scale_mode: int, sm_count: int) -> NbitConfig:
    """Decode (m <= 16): 16-row tiles, split-K until about two waves of CTAs. Prefill: 64/128-square tiles, no split."""
    small = m <= 16
    bk = _block_k(group, k, scale_mode, small)
    if small or m <= 64:
        bm = 16 if small else (32 if m <= 32 else 64)
        tm = -(-m // bm)
        bn = 64
        if tm * -(-n // 64) < sm_count:
            bn = 32
        tiles = tm * -(-n // bn)
        split = 1
        if 2 * tiles < sm_count:
            # too few CTAs for the card: split K (partials reduced by one extra launch)
            k_steps = -(-k // bk)
            split = max(1, min(-(-sm_count // tiles), k_steps // 2 if k_steps >= 2 else 1, 16))
        return NbitConfig(bm, bn, bk, split, 4, 3)
    if m <= 256:
        bn = 128 if n >= 128 else 64
        return NbitConfig(64, bn, bk, 1, 4, 3)
    bn = 128 if n >= 128 else 64
    return NbitConfig(128, bn, bk, 1, 8 if bn == 128 else 4, 3)


# --------------------------------------------------------------------------------------------------------------------------------
# wrappers
# --------------------------------------------------------------------------------------------------------------------------------


def _bytes(packed: torch.Tensor) -> torch.Tensor:
    """The int32 packing as its little-endian bytes (a view: nothing is copied or rewritten)."""
    if packed.dtype != torch.int32 or packed.dim() != 2:
        raise ValueError(f"pack-quantized tensor must be 2-D int32, got {packed.dtype} {tuple(packed.shape)}")
    if packed.stride(1) != 1:
        # e.g. a [words, 1] zero-point column that is "contiguous" with stride (1, words)
        fresh = torch.empty(packed.shape, dtype=packed.dtype, device=packed.device)
        fresh.copy_(packed)
        packed = fresh
    return packed.view(torch.uint8)


def _pf(bits: int, layout: int) -> int:
    return 32 // bits if layout == LAYOUT_WORD else 1


def wna16_nbit_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    bits: int,
    k: int,
    group: int,
    layout: int,
    zero_point: Optional[torch.Tensor] = None,
    zp_layout: int = LAYOUT_DENSE,
    g_idx: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    config: Optional[NbitConfig] = None,
) -> torch.Tensor:
    """``x [..., K] @ W.T`` with W given by the checkpoint packing (``w_packed [N, words]`` int32, ``scale [N, groups]`` in the
    checkpoint dtype, optional ``zero_point [zp_words, groups]`` packed along N, optional act-order ``g_idx [K]``)."""
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"wna16_nbit_gemm: {bits}-bit codes are not supported")
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.shape[1] != k:
        raise ValueError(f"wna16_nbit_gemm: input has {x2.shape[1]} features, the weight {k}")
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m = x2.shape[0]
    n = w_packed.shape[0]
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    if m == 0:
        return out.reshape(*lead, n)
    mode = scale_mode_for(group, k, g_idx is not None)
    sms = _sm_count(x.device.index or 0) if x.is_cuda else 128  # CPU: the interpreter (tests)
    cfg = config or pick_config(m, n, k, group, mode, sms)
    bk = cfg.block_k
    k_split = -(-(-(-k // cfg.split_k)) // bk) * bk
    splits = -(-k // k_split)
    grid = (-(-m // cfg.block_m), -(-n // cfg.block_n), splits)
    has_zp = zero_point is not None
    wb = _bytes(w_packed)
    z = _bytes(zero_point) if has_zp else wb
    g = g_idx if g_idx is not None else w_packed
    b = bias if bias is not None else w_packed
    common = dict(
        BITS=bits, LAYOUT=layout, PF=_pf(bits, layout),
        GROUP=(group if mode == SCALE_TILE or (mode == SCALE_ELEM and g_idx is None) else 1), SCALE_MODE=mode,
        HAS_ZP=has_zp, ZLAYOUT=zp_layout, ZPF=_pf(bits, zp_layout), HAS_GIDX=g_idx is not None,
        BLOCK_M=cfg.block_m, BLOCK_N=cfg.block_n, BLOCK_K=bk, num_warps=cfg.num_warps, num_stages=cfg.num_stages,
    )
    if splits == 1:
        _wna16_nbit_gemm_kernel[grid](
            x2, wb, scale, z, g, b, out,
            m, n, k, k_split,
            x2.stride(0), wb.stride(0), scale.stride(0), z.stride(0) if has_zp else 0, out.stride(0), 0,
            HAS_BIAS=bias is not None, PARTIAL=False, **common,
        )
        return out.reshape(*lead, n)
    ws = torch.empty((splits, m, n), dtype=torch.float32, device=x.device)
    _wna16_nbit_gemm_kernel[grid](
        x2, wb, scale, z, g, b, ws,
        m, n, k, k_split,
        x2.stride(0), wb.stride(0), scale.stride(0), z.stride(0) if has_zp else 0, ws.stride(1), ws.stride(0),
        HAS_BIAS=False, PARTIAL=True, **common,
    )
    mn = m * n
    rb = 1024
    _splitk_reduce_kernel[(-(-mn // rb),)](
        ws, bias if bias is not None else ws, out, mn, n, SPLITS=splits, HAS_BIAS=bias is not None, BLOCK=rb, num_warps=4,
    )
    return out.reshape(*lead, n)


def wna16_nbit_dequant(
    w_packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    bits: int,
    k: int,
    group: int,
    layout: int,
    zero_point: Optional[torch.Tensor] = None,
    zp_layout: int = LAYOUT_DENSE,
    g_idx: Optional[torch.Tensor] = None,
    block: Tuple[int, int] = (32, 64),
    out_dtype: torch.dtype = torch.float32,
    out: Optional[torch.Tensor] = None,
    num_warps: int = 4,
) -> torch.Tensor:
    """[N, K] = (code - zero) * scale through the GEMM kernel's unpack. fp32 is exact (bit-equality tests); bf16/fp16 is one
    round-to-nearest-even of the exact product (the prefill transient)."""
    n = w_packed.shape[0]
    if out is None:
        out = torch.empty((n, k), dtype=out_dtype, device=w_packed.device)
    mode = scale_mode_for(group, k, g_idx is not None)
    has_zp = zero_point is not None
    wb = _bytes(w_packed)
    z = _bytes(zero_point) if has_zp else wb
    g = g_idx if g_idx is not None else w_packed
    bn, bk = block
    grid = (-(-n // bn), -(-k // bk))
    _wna16_nbit_dequant_kernel[grid](
        wb, scale, z, g, out,
        n, k,
        wb.stride(0), scale.stride(0), z.stride(0) if has_zp else 0, out.stride(0),
        BITS=bits, LAYOUT=layout, PF=_pf(bits, layout),
        GROUP=(group if mode != SCALE_CHANNEL and g_idx is None else 1), SCALE_MODE=mode,
        HAS_ZP=has_zp, ZLAYOUT=zp_layout, ZPF=_pf(bits, zp_layout), HAS_GIDX=g_idx is not None,
        BLOCK_N=bn, BLOCK_K=bk, num_warps=num_warps,
    )
    return out


def pack_codes_ref(codes: torch.Tensor, bits: int, layout: int) -> torch.Tensor:
    """Inverse of :func:`unpack_codes_ref` (tests only): [rows, n] unsigned codes -> [rows, words] int32."""
    rows, n = codes.shape
    words = words_per_row(n, bits, layout)
    out = torch.zeros((rows, words + 1), dtype=torch.int64)
    c = codes.to(torch.int64)
    e = torch.arange(n, dtype=torch.int64)
    if layout == LAYOUT_WORD:
        pf = 32 // bits
        word, shift = e // pf, (e % pf) * bits
        out.index_add_(1, word, c << shift)
    else:
        bit0 = e * bits
        word, shift = bit0 // 32, bit0 % 32
        out.index_add_(1, word, (c << shift) & 0xFFFFFFFF)
        spill = (shift + bits) > 32
        out.index_add_(1, word[spill] + 1, c[:, spill] >> (32 - shift[spill]))
    out = out[:, :words] & 0xFFFFFFFF
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32)


__all__ = [
    "LAYOUT_DENSE", "LAYOUT_WORD", "SCALE_TILE", "SCALE_CHANNEL", "SCALE_ELEM", "SUPPORTED_BITS", "NbitConfig",
    "words_per_row", "detect_layout", "scale_mode_for", "unpack_codes_ref", "dequant_ref", "pick_config",
    "wna16_nbit_gemm", "wna16_nbit_dequant", "pack_codes_ref",
]
