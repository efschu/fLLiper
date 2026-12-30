# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100 W8A16;
keine 8-Bit-Aktivierung in irgendeiner Gewichts-GEMM):
the target model's MXFP8 projections (ml5_mxfp8.MxView: E4M3 codes [N, K] + UE8M0 scales a 32-block in the 128x4 blocked layout) with BF16
activations -- two kernels, ONE value rule:

* :func:`w8a16` (the decode window, M <= :data:`ROWS_MAX`; also any M as 64-row blocks where the unpack scratch is not to be had): a
  program a block of BM rows x BN output columns, K in steps of BK; the weight's codes decoded to BF16 (inline PTX on the card,
  ``qsa.sparse_attn._fp8_e4m3_bytes_to_bf16_ptx``; the bit arithmetic of ``_fp8_e4m3_bytes_to_f32_bits`` in the interpreter -- the same
  values) times their 32-block's power of two, rounded to BF16, and dotted with the BF16 rows on the tensor cores (float32 accumulation).
* :func:`unpack_bf16` (the prefill): rows [r0, r1) of the weight decoded the same way into a BF16 buffer [r1 - r0, K]; cuBLASLt's BF16
  GEMM reads it (ml5_mxfp8 holds the buffer, booked).
* :func:`gemv` (the decode window since 22.12., decode at least at W8A8's level): the tree's tuned W8A16 FP8 GEMV
  (formhp_fp8_gemv._formhp_fp8_gemv_sk: split-K in ONE launch, native e4m3 decode, the 5090 heuristic) with the MX block scales in the K
  loop; its split-K workspaces are made at load (:func:`sk_make`) and booked by the planner (:func:`sk_bytes`, ml5_mxfp8.W16_SK_ITEM).

VALUES: an E4M3 code has 4 significant bits; times 2^(s - 127) it is EXACT in BF16 for every scale byte s >= 3 (the smallest code step
2^-9 x 2^(s - 127) >= BF16's smallest subnormal 2^-133) and s <= 246 (448 x 2^(s - 127) below BF16's largest) -- a real weight block is
nowhere near either end (a block of all-zero codes is 0 at any s). So the weight IS the dequantised MXFP8 weight in BF16, and both kernels
compute exact products of BF16 values with float32 sums: what an unpack to BF16 + a BF16 GEMM computes, up to the order of the float32
sums (named, judged by the boot selftest's tolerance contract). Against the W8A8 path the activations are no longer rounded to E4M3.
``FLLIPER_ML5_W8A16_CFG="bm,bn,bk,warps,stages"`` overrides the product's tile (the bench's sweep); ``FLLIPER_ML5_W8A16_DECODE=bits``
takes the bit arithmetic on the card too (the bench's comparison; ``ptx`` the default)."""
import os
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    from flliper.srt.layers.attention.qsa.sparse_attn import _fp8_e4m3_bytes_to_bf16_ptx, _fp8_e4m3_bytes_to_f32_bits

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover
    _HAVE_TRITON = False

__all__ = ["ROWS_MAX", "BLOCK_ROWS", "w8a16_fits", "w8a16", "config", "unpack_fits", "unpack_bf16", "decode_mode", "GEMV_ROWS_MAX",
           "gemv_config", "gemv_fits", "gemv", "sk_keys", "sk_bytes", "sk_make"]

#: the decode window's rows (ml5_mxfp8.decode_rows_max, 8 seats x 4 verify rows = 32, room above): BM 16 / 32 / 64 by the rows
ROWS_MAX = 64
#: the row block of a product above ROWS_MAX (the fallback where no unpack scratch is free: a capture, a second caller)
BLOCK_ROWS = 64


def _interp() -> bool:
    return str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")


def decode_mode() -> str:
    """"ptx" (default: four codes a PTX instance, 7 instructions per two) or "bits" (FLLIPER_ML5_W8A16_DECODE=bits: the float32 bit
    arithmetic); the interpreter always takes the bits (no inline PTX there). Both give the same BF16 values."""
    v = str(os.environ.get("FLLIPER_ML5_W8A16_DECODE", "ptx") or "ptx").strip().lower()
    if v not in ("ptx", "bits"):
        raise ValueError(f"FLLIPER_ML5_W8A16_DECODE={v!r}: ptx or bits")
    return "bits" if _interp() else v


def _weight_ok(codes: torch.Tensor, k: int) -> bool:
    return int(codes.shape[1]) == k and codes.dtype == torch.uint8 and codes.is_contiguous() and k % 128 == 0


def w8a16_fits(x: torch.Tensor, codes: torch.Tensor, any_rows: bool = False) -> bool:
    """Can :func:`w8a16` take ``x`` [M, K] (BF16 / FP16, rows contiguous) against ``codes`` [N, K]? M <= :data:`ROWS_MAX`, or any M with
    ``any_rows`` (the 64-row blocks)."""
    if not _HAVE_TRITON or x.dtype not in (torch.bfloat16, torch.float16) or x.dim() != 2 or x.stride(-1) != 1:
        return False
    m, k = int(x.shape[0]), int(x.shape[1])
    return ((1 <= m <= ROWS_MAX or (any_rows and m >= 1)) and _weight_ok(codes, k) and (x.is_cuda or _interp()))


def config(n: int, k: int, m: int) -> Tuple[int, int, int, int, int]:
    """(BM, BN, BK, warps, stages) of the product at ``m`` rows: BM the rows' power of two from 16 (tl.dot's minimum) to 64; BN by N (the
    output columns a program: enough programs for the 170 SMs); BK 256 at 16 rows, 128 above (the decoded tile's registers)."""
    env = str(os.environ.get("FLLIPER_ML5_W8A16_CFG", "") or "").strip()
    if env:
        bm, bn, bk, nw, ns = (int(v) for v in env.split(","))
        return bm, bn, bk, nw, ns
    bm = 16 if m <= 16 else 32 if m <= 32 else 64
    bn = 64 if n >= 64 * 340 else 32 if n >= 32 * 170 else 16
    return bm, bn, (256 if bm == 16 else 128), 4, 3


if _HAVE_TRITON:

    @triton.jit
    def _bf16_bits(v):
        u = v.to(tl.int32, bitcast=True)
        r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        return tl.where(v != v, 0x7FC0, r).to(tl.int16)

    @triton.jit
    def _mx_tile(c_ptr, s_ptr, on, nm, k0, K, stride_c, NCB, BN: tl.constexpr, BK: tl.constexpr, PTX: tl.constexpr):
        """The weight's [BN, BK] tile from column ``k0``, rows ``on``: the codes decoded, times their 32-block's power of two -- float32,
        every value exact (and exact in BF16, see the module)."""
        ko = k0 + tl.arange(0, BK).to(tl.int64)
        km = ko < K                                                                                     # a K not a BK multiple
        cb = tl.load(c_ptr + on[:, None] * stride_c + ko[None, :], mask=nm[:, None] & km[None, :], other=0)   # [BN, BK] uint8
        G: tl.constexpr = BK // 32
        blk = k0 // 32 + tl.arange(0, G)
        rb = (on // 128) * NCB
        rin = (on % 32) * 16 + ((on % 128) // 32) * 4
        sb = tl.load(s_ptr + (rb[:, None] + blk[None, :] // 4) * 512 + rin[:, None] + blk[None, :] % 4,
                     mask=nm[:, None] & (blk[None, :] < K // 32), other=127).to(tl.int32)                 # [BN, G]
        sc = tl.where(sb == 0, 5.877471754111438e-39, (sb << 23).to(tl.float32, bitcast=True))     # 2^(s - 127); s = 0: 2^-127
        if PTX:
            wv = _fp8_e4m3_bytes_to_bf16_ptx(cb).to(tl.float32)
        else:
            wv = _fp8_e4m3_bytes_to_f32_bits(cb)
        return tl.reshape(tl.reshape(wv, (BN, G, 32)) * sc[:, :, None], (BN, BK))

    @triton.jit(do_not_specialize=["M"])
    def _w8a16_kernel(x_ptr, c_ptr, s_ptr, y_ptr, M, N, K, NCB, stride_x, stride_c, stride_y,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, IS_BF16: tl.constexpr, INTERP: tl.constexpr,
                      PTX: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        pm = tl.program_id(1).to(tl.int64)
        on = pid * BN + tl.arange(0, BN).to(tl.int64)
        nm = on < N
        om = pm * BM + tl.arange(0, BM).to(tl.int64)
        mm = om < M
        acc = tl.zeros([BM, BN], tl.float32)
        for k0 in range(0, K, BK):
            ko = k0 + tl.arange(0, BK).to(tl.int64)
            km = ko < K
            w = _mx_tile(c_ptr, s_ptr, on, nm, k0, K, stride_c, NCB, BN, BK, PTX)
            if INTERP:
                # the interpreter dots BF16 on its raw bits: the rows read as their float32 values (exact), the dot in float32
                if IS_BF16:
                    xb = (tl.load(x_ptr.to(tl.pointer_type(tl.int16)) + om[:, None] * stride_x + ko[None, :],
                                  mask=mm[:, None] & km[None, :], other=0).to(tl.int32) << 16).to(tl.float32, bitcast=True)
                else:
                    xb = tl.load(x_ptr + om[:, None] * stride_x + ko[None, :], mask=mm[:, None] & km[None, :], other=0.0).to(tl.float32)
                acc += tl.dot(xb, tl.trans(w))
            else:
                xb = tl.load(x_ptr + om[:, None] * stride_x + ko[None, :], mask=mm[:, None] & km[None, :], other=0.0)
                acc += tl.dot(xb, tl.trans(w.to(xb.dtype)))
        if IS_BF16:
            tl.store(y_ptr.to(tl.pointer_type(tl.int16)) + om[:, None] * stride_y + on[None, :], _bf16_bits(acc),
                     mask=mm[:, None] & nm[None, :])
        else:
            tl.store(y_ptr + om[:, None] * stride_y + on[None, :], acc.to(y_ptr.dtype.element_ty), mask=mm[:, None] & nm[None, :])

    @triton.jit
    def _unpack_kernel(c_ptr, s_ptr, o_ptr, R0, NR, K, NCB, stride_c, BR: tl.constexpr, BK: tl.constexpr, PTX: tl.constexpr):
        pr = tl.program_id(0).to(tl.int64)
        pk = tl.program_id(1).to(tl.int64)
        lr = pr * BR + tl.arange(0, BR).to(tl.int64)                     # the buffer's rows
        rm = lr < NR
        k0 = pk * BK
        w = _mx_tile(c_ptr, s_ptr, R0 + lr, rm, k0, K, stride_c, NCB, BR, BK, PTX)
        ko = k0 + tl.arange(0, BK).to(tl.int64)
        tl.store(o_ptr.to(tl.pointer_type(tl.int16)) + lr[:, None] * K + ko[None, :], _bf16_bits(w), mask=rm[:, None] & (ko < K)[None, :])


def w8a16(x: torch.Tensor, codes: torch.Tensor, sw: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``x`` [M, K] BF16 (or FP16) rows times the MXFP8 weight (``codes`` uint8 [N, K], ``sw`` its blocked scale bytes) -> [M, N] in x's
    dtype (check :func:`w8a16_fits` with ``any_rows`` for M > ROWS_MAX: 64-row blocks, the weight read once a block)."""
    if not w8a16_fits(x, codes, any_rows=True):
        raise ValueError(f"w8a16: x {tuple(x.shape)} {x.dtype}, codes {tuple(codes.shape)} {codes.dtype}")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(codes.shape[0])
    y = out if out is not None else torch.empty((m, n), dtype=x.dtype, device=x.device)
    bm, bn, bk, nw, ns = config(n, k, min(m, BLOCK_ROWS))
    _w8a16_kernel[(triton.cdiv(n, bn), triton.cdiv(m, bm))](x, codes, sw, y, m, n, k, k // 128, x.stride(0), codes.stride(0), y.stride(0),
                                                           BM=bm, BN=bn, BK=bk, IS_BF16=x.dtype == torch.bfloat16, INTERP=_interp(),
                                                           PTX=decode_mode() == "ptx", num_warps=nw, num_stages=ns)
    return y


def unpack_fits(codes: torch.Tensor) -> bool:
    return _HAVE_TRITON and codes.dim() == 2 and _weight_ok(codes, int(codes.shape[1])) and (codes.is_cuda or _interp())


def unpack_bf16(codes: torch.Tensor, sw: torch.Tensor, out: torch.Tensor, r0: int = 0, r1: Optional[int] = None) -> torch.Tensor:
    """Rows [r0, r1) of the MXFP8 weight (``codes`` uint8 [N, K], ``sw`` its blocked scale bytes) decoded into ``out`` (BF16, at least
    (r1 - r0) x K elements, contiguous) -> the view [r1 - r0, K] of ``out``: the dequantised weight's exact BF16 values."""
    n, k = int(codes.shape[0]), int(codes.shape[1])
    r1 = n if r1 is None else int(r1)
    nr = r1 - int(r0)
    if not unpack_fits(codes) or out.dtype != torch.bfloat16 or not out.is_contiguous() or int(out.numel()) < nr * k or not 0 <= r0 < r1 <= n:
        raise ValueError(f"unpack_bf16: codes {tuple(codes.shape)} {codes.dtype}, rows [{r0}, {r1}), out {tuple(out.shape)} {out.dtype}")
    br, bk = 32, 256
    _unpack_kernel[(triton.cdiv(nr, br), triton.cdiv(k, bk))](codes, sw, out, int(r0), nr, k, k // 128, codes.stride(0), BR=br, BK=bk,
                                                             PTX=decode_mode() == "ptx", num_warps=4, num_stages=2)
    return out.reshape(-1)[:nr * k].view(nr, k)


# --------------------------------------------------------------------------------------------------------------------------
# the decode window's GEMV (nemochonk-1222):
# the tree's tuned W8A16 FP8 GEMV (srt.layers.quantization.formhp_fp8_gemv._formhp_fp8_gemv_sk, Qwen line formhp-dense-1026:
# split-K in ONE launch -- the last CTA of an N tile folds the partials in split order and resets its arrival counter, a graph replay needs no
# re-zeroing --, the native e4m3 decode, the vectorisation hints, the 5090 heuristic default_gemv_config) with the MXFP8 block scales applied
# in the K loop: a 32-block's power of two on its decoded values before the dot (exact, see the module).
# --------------------------------------------------------------------------------------------------------------------------
GEMV_ROWS_MAX = 64
#: the row buckets whose configurations differ (default_gemv_config: <= 16 rows two CTAs an SM, 17..64 one)
GEMV_BUCKETS = (16, 64)


def _sm_count(device=None) -> int:
    try:
        return int(torch.cuda.get_device_properties(device if device is not None else torch.cuda.current_device()).multi_processor_count)
    except Exception:  # noqa: BLE001 -- CPU / the build box: the 5090's count (the planner and the card must agree)
        return 170


def gemv_config(rows: int, n: int, k: int, sm_count: Optional[int] = None) -> Tuple[int, int, int, int, int]:
    """(BLOCK_N, BLOCK_K, SPLIT, warps, stages) of the decode GEMV at ``rows``: FLLIPER_ML5_W8A16_GEMV_CFG="bn,bk,split,warps,stages" (the
    bench's sweep), else the tree's 5090 heuristic (formhp_fp8_gemv.default_gemv_config) -- BLOCK_K a multiple of 128 (the scale blocks)."""
    env = str(os.environ.get("FLLIPER_ML5_W8A16_GEMV_CFG", "") or "").strip()
    if env:
        bn, bk, sp, nw, ns = (int(v) for v in env.split(","))
        return bn, bk, sp, nw, ns
    from flliper.srt.layers.quantization.formhp_fp8_gemv import default_gemv_config

    bn, bk, sp, nw, ns = default_gemv_config(int(rows), int(n), int(k), _sm_count() if sm_count is None else int(sm_count))
    return int(bn), max(128, int(bk) // 128 * 128), int(sp), int(nw), int(ns)


def _splits(k: int, bk: int, split: int) -> Tuple[int, int]:
    """(K per split in whole BLOCK_K tiles, the splits that leaves) -- as formhp_fp8_gemv computes them."""
    split = max(1, int(split))
    kps = -(-int(k) // split)
    kps = -(-kps // int(bk)) * int(bk)
    return kps, -(-int(k) // kps)


if _HAVE_TRITON:

    @triton.jit
    def _mx_gemv_kernel(X, C, S, Y, WS, CNT, M, K, N, NCB, stride_xm, stride_ym, stride_c, k_per_split,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT: tl.constexpr,
                        NATIVE: tl.constexpr, INTERP: tl.constexpr):
        """formhp_fp8_gemv._formhp_fp8_gemv_sk's tile loop over the MXFP8 storage: program (pid_n, pid_k) owns the K range
        [pid_k * k_per_split, +k_per_split) of BLOCK_N output columns; the codes decoded (hardware e4m3 on sm_89+, the bit arithmetic in the
        interpreter), times their 32-block's power of two, BF16 into the dot (exact); SPLIT 1 stores BF16 directly, else the partial goes
        to ``WS[pid_k, m, n]`` and the LAST arriving CTA of the N tile (``CNT[pid_n]``) folds the partials in split order, stores BF16 and
        resets the counter to 0 (zero at allocation and after every launch: a graph replay needs no re-zeroing)."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = tl.arange(0, BLOCK_M)
        mask_n = offs_n < N
        mask_m = offs_m < M
        on = offs_n.to(tl.int64)
        rb = (on // 128) * NCB
        rin = (on % 32) * 16 + ((on % 128) // 32) * 4
        k_lo = pid_k * k_per_split
        k_hi = tl.minimum(k_lo + k_per_split, K)
        G: tl.constexpr = BLOCK_K // 32
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_lo, k_hi, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)
            mask_k = offs_k < k_hi
            b = tl.load(C + on[:, None] * stride_c + offs_k[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0)
            blk = k0 // 32 + tl.arange(0, G)
            sb = tl.load(S + (rb[:, None] + blk[None, :] // 4) * 512 + rin[:, None] + blk[None, :] % 4,
                         mask=mask_n[:, None] & (blk[None, :] < K // 32), other=127).to(tl.int32)
            sc = tl.where(sb == 0, 5.877471754111438e-39, (sb << 23).to(tl.float32, bitcast=True))
            if NATIVE:
                wv = b.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            else:
                wv = _fp8_e4m3_bytes_to_f32_bits(b)
            w = tl.reshape(tl.reshape(wv, (BLOCK_N, G, 32)) * sc[:, :, None], (BLOCK_N, BLOCK_K))
            if INTERP:
                xb = (tl.load(X.to(tl.pointer_type(tl.int16)) + offs_m[:, None] * stride_xm + offs_k[None, :],
                              mask=mask_m[:, None] & mask_k[None, :], other=0).to(tl.int32) << 16).to(tl.float32, bitcast=True)
                acc += tl.dot(xb, tl.trans(w))
            else:
                x = tl.load(X + offs_m[:, None] * stride_xm + offs_k[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                acc += tl.dot(x, tl.trans(w.to(tl.bfloat16)))
        mask = mask_m[:, None] & mask_n[None, :]
        yp = Y.to(tl.pointer_type(tl.int16)) + offs_m[:, None] * stride_ym + offs_n[None, :]
        if SPLIT == 1:
            tl.store(yp, _bf16_bits(acc), mask=mask)
        else:
            # the partial -> the workspace; every thread's store is ordered before the arrival (barrier, then the acq_rel atomic)
            tl.store(WS + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask)
            tl.debug_barrier()
            arrived = tl.atomic_add(CNT + pid_n, 1)
            if arrived == SPLIT - 1:
                tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for j in tl.static_range(SPLIT):
                    tot += tl.load(WS + j * (M * N) + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0, cache_modifier=".cg")
                tl.store(yp, _bf16_bits(tot), mask=mask)
                tl.store(CNT + pid_n, 0)


#: the split-K workspaces of the decode GEMV, ONE flat fp32 buffer a card (booked by the planner as W16_SK_ITEM of models.ml5_mxfp8):
#: {device str: {"buf": the flat buffer, "keys": {(N, SPLIT, BLOCK_N): (workspace [SPLIT * 64 * N] fp32, counters int32 [N tiles])}}}
_SK: dict = {}
_SK_SAID: set = set()


def sk_keys(shapes, sm_count: Optional[int] = None) -> list:
    """The (N, SPLIT, BLOCK_N) keys the decode GEMV's split-K needs for the projections ``shapes`` ([(N, K)]) at the decode window's row
    buckets (16 / 64): sorted, one per key."""
    keys = set()
    for n, k in shapes:
        for rows in GEMV_BUCKETS:
            bn, bk, sp, _w, _s = gemv_config(rows, int(n), int(k), sm_count)
            _kps, sp = _splits(int(k), bk, sp)
            if sp > 1:
                keys.add((int(n), int(sp), int(bn)))
    return sorted(keys)


def _sk_words(key) -> Tuple[int, int]:
    n, sp, bn = key
    return sp * GEMV_ROWS_MAX * n, -(-n // bn)


def sk_bytes(shapes, sm_count: Optional[int] = None) -> int:
    """Bytes of the flat split-K buffer for ``shapes`` (the workspaces + the arrival counters, 4 B a word)."""
    return 4 * sum(a + b for a, b in (_sk_words(key) for key in sk_keys(shapes, sm_count)))


def sk_make(device, shapes) -> int:
    """Make the split-K buffer of ``device`` for ``shapes`` (a key already made is kept; new keys get a buffer of their own) -> bytes made."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:                 # the launch looks the buffer up by its operand's device ("cuda:0")
        dev = torch.device("cuda", torch.cuda.current_device())
    _unused(dev)                                                 # the unsplit launches' two words, made here (never in a capture)
    ent = _SK.setdefault(str(dev), {"bufs": [], "keys": {}})
    new = [key for key in sk_keys(shapes, _sm_count(dev) if dev.type == "cuda" else None) if key not in ent["keys"]]
    words = sum(a + b for a, b in (_sk_words(key) for key in new))
    if not words:
        return 0
    buf = torch.empty(words, dtype=torch.float32, device=dev)
    off = 0
    for key in new:
        a, b = _sk_words(key)
        ws = buf[off:off + a]
        cnt = buf[off + a:off + a + b].view(torch.int32)
        cnt.zero_()
        ent["keys"][key] = (ws, cnt)
        off += a + b
    ent["bufs"].append(buf)
    return words * 4


_UNUSED: dict = {}


def _unused(device) -> Tuple[torch.Tensor, torch.Tensor]:
    """One fp32 and one int32 word a card: the workspace / counter arguments of an unsplit launch (never read or written)."""
    key = str(device)
    got = _UNUSED.get(key)
    if got is None:
        got = _UNUSED[key] = (torch.zeros(1, dtype=torch.float32, device=device), torch.zeros(1, dtype=torch.int32, device=device))
    return got


def sk_drop_for_tests() -> None:
    _SK.clear()
    _SK_SAID.clear()
    _UNUSED.clear()


def _native_e4m3(x: torch.Tensor) -> bool:
    """Does the card convert E4M3 in hardware (sm_89 and later)?"""
    return bool(x.is_cuda and torch.cuda.get_device_capability(x.device) >= (8, 9))


def gemv_fits(x: torch.Tensor, codes: torch.Tensor) -> bool:
    return (_HAVE_TRITON and x.dtype == torch.bfloat16 and x.dim() == 2 and x.stride(-1) == 1 and 1 <= int(x.shape[0]) <= GEMV_ROWS_MAX
            and _weight_ok(codes, int(x.shape[1])) and (x.is_cuda or _interp()))


def gemv(x: torch.Tensor, codes: torch.Tensor, sw: torch.Tensor, cfg=None) -> torch.Tensor:
    """The decode window's W8A16 product: ``x`` [M <= 64, K] BF16 x the MXFP8 weight -> [M, N] BF16. A split-K configuration whose
    workspace was not made at load (``sk_make``) runs unsplit, named once (no allocation here: a capture may be running)."""
    if not gemv_fits(x, codes):
        raise ValueError(f"gemv: x {tuple(x.shape)} {x.dtype}, codes {tuple(codes.shape)} {codes.dtype}")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(codes.shape[0])
    bm = 16 if m <= 16 else 32 if m <= 32 else 64
    bn, bk, sp, nw, ns = tuple(cfg) if cfg is not None else gemv_config(m, n, k, _sm_count(x.device) if x.is_cuda else None)
    kps, sp = _splits(k, bk, sp)
    ws = cnt = None
    if sp > 1:
        got = _SK.get(str(x.device), {}).get("keys", {}).get((n, sp, bn))
        if got is None:
            if (n, sp, bn) not in _SK_SAID:
                _SK_SAID.add((n, sp, bn))
                import logging

                logging.getLogger(__name__).warning("ML5-W8A16 GEMV [%d x %d] split %d x %d: no workspace made at load -- unsplit", n, k, sp, bn)
            sp, kps = 1, -(-k // bk) * bk
        else:
            ws, cnt = got
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if ws is None:
        ws, cnt = _unused(x.device)                              # SPLIT 1 never touches them (the pointers' types stay the split's)
    interp = _interp()
    native = (not interp) and _native_e4m3(x)
    _mx_gemv_kernel[(triton.cdiv(n, bn), sp)](x, codes, sw, y, ws, cnt, m, k, n, k // 128, x.stride(0), y.stride(0), codes.stride(0), kps,
                                             BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT=sp, NATIVE=native, INTERP=interp,
                                             num_warps=nw, num_stages=ns)
    return y
