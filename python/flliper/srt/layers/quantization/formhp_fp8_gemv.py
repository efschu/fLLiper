# SPDX-License-Identifier: Apache-2.0
"""Form B host small-T lanes of ``FormhpDenseFp8LinearMethod`` (formhp-fp8-1026): a tunable per-channel FP8 GEMV
(W8A16) and the in-tree W8A8 GEMM backends for skinny M, with one config table the GPU smoke fills.

WHY A VARIANT OF THE IN-TREE GEMV AND NOT THE GEMV ITSELF
``fp8_dequant_gemv._fp8_channel_dequant_gemv`` is the kernel this starts from, and it stays untouched for its callers
(the sm86/sm75 dequant lane of ``Fp8LinearMethod`` and compressed-tensors W8A16). Smoke 6c9bc00d1 on the 5090
measured it at ~57 % of the HBM floor on the lm_head (T=1: 622 us vs the 354 us FP8 floor). The causes are visible
in its source, and this variant changes exactly those, nothing else:
  * e4m3 decode: arithmetic (shift, exp2, select per element; written for cards without ``fp8e4nv``). On sm_89+
    ``NATIVE_FP8`` bitcasts the bytes to ``tl.float8e4nv`` and converts in hardware.
  * occupancy: one CTA per 32 output rows, no split over K. 2560 x 6144 (attn o_proj) launches 80 CTAs on 170 SMs.
    ``SPLIT_K`` partitions K across CTAs (fp32 workspace, atomic add, one cast).
  * tiles are launch parameters (BLOCK_N, BLOCK_K, num_warps, num_stages) chosen per shape from a table the smoke
    measures (``--tune``), with a heuristic default; the dot runs in bf16 (fp32 accumulator).
  * M <= 16 only (BLOCK_M 16 = tl.dot minimum). The smoke measured the 32/64-row tile as a loss; larger T goes W8A8.

W8A8 FOR 16 < T (prefill / big verify): three in-tree backends over the same e4m3 weight (no second copy):
``cutlass`` (sgl-kernel ``fp8_scaled_mm``; its sm_120 dispatch has ONE tile config for every M -- the ~73 us floor
the smoke saw on 2560 x 6144), ``torch`` (``torch._scaled_mm`` rowwise: cuBLASLt picks the skinny-M kernel),
``triton`` (``triton_scaled_mm`` with an explicit tile), ``vllm`` (vLLM ``cutlass_scaled_mm``, M-bucketed sm_120 tiles;
only if vllm is importable). The table names one per (shape, T bucket); default cutlass.

THE TABLE (``FLLIPER_FORMHP_FP8_TUNE`` = path to the JSON the smoke writes with ``--tune --tune-out``):
    {"small_t": 16,
     "gemv": {"<N>x<K>": {"1": [BN, BK, SPLIT_K, warps, stages], "4": [...], "16": [...]}},
     "w8a8": {"<N>x<K>": {"32": "torch", "64": "triton:64,64,256", "256": "cutlass", ...}}}
GEMV keys are the row buckets 1 / 4 / 16 (rows <= key); W8A8 keys are power-of-two T buckets (rows <= key), the
largest bucket also serves every larger T. Missing entries fall back to the heuristic / cutlass.
"""

from __future__ import annotations

from flliper.srt.layers.formhp_tolerance import tol_pair  # formhp-p2b-1107: the one tolerance contract (no bit-identity criterion)

import json
import logging
import os
from functools import lru_cache
from typing import Dict, Optional, Sequence, Tuple

import torch

from flliper.srt.layers import formhp_pdl as _pdl

if _pdl._HAS_TRITON:
    _pdl_wait = _pdl.pdl_wait
    _pdl_prefetch_rows = _pdl.pdl_prefetch_rows

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    _HAS_TRITON = False

GEMV_MAX_ROWS = 16
GEMV_ROW_BUCKETS = (1, 4, 16)
#: formhp-dense-1026: the GEMV also serves 17..64 rows (BLOCK_M 32 / 64) when a caller asks (``max_rows``) -- the boot autotuner
#: (formhp_fp8_autotune.py) and the fused hyper-connection mix; the default stays 16 so every existing caller is unchanged.
GEMV_WIDE_MAX_ROWS = 64
GEMV_WIDE_BUCKETS = (32, 64)
W8A8_BACKENDS = ("cutlass", "torch", "triton", "vllm")
#: Fallback small-T default (smoke 6c9bc00d1: the 32/64-row GEMV tile lost; the table's "small_t" overrides).
DEFAULT_SMALL_T = 16

#: fp32 operands for the dot: ONLY for the CPU interpreter tests (TRITON_INTERPRET=1 mis-handles bf16 operands);
#: on the GPU the dot runs bf16 x bf16 -> fp32.
_DOT_F32 = os.environ.get("TRITON_INTERPRET", "0") == "1"

GemvConfig = Tuple[int, int, int, int, int]  # BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages


# ------------------------------------------------------------------------------------------------ the table
@lru_cache(maxsize=4)
def _load_table(path: str) -> dict:
    if not path:
        return {}
    try:
        with open(path) as f:
            t = json.load(f)
        if not isinstance(t, dict):
            raise ValueError("not a JSON object")
        logger.info("FORMHP-FP8-TUNE table %s: small_t=%s gemv shapes=%d w8a8 shapes=%d", path, t.get("small_t"),
                    len(t.get("gemv", {})), len(t.get("w8a8", {})))
        return t
    except (OSError, ValueError) as exc:
        logger.warning("FORMHP-FP8-TUNE table %s unreadable (%s): heuristic GEMV configs, cutlass W8A8", path, exc)
        return {}


def tune_table() -> dict:
    from flliper.srt.environ import envs

    return _load_table(str(envs.FLLIPER_FORMHP_FP8_TUNE.get() or ""))


def shape_key(n: int, k: int) -> str:
    return f"{int(n)}x{int(k)}"


def gemv_bucket(rows: int) -> int:
    for b in GEMV_ROW_BUCKETS:
        if rows <= b:
            return b
    for b in GEMV_WIDE_BUCKETS:  # 17..64 rows: only reachable with ``max_rows`` > 16
        if rows <= b:
            return b
    return GEMV_WIDE_BUCKETS[-1]


def block_m_for(rows: int) -> int:
    """BLOCK_M of the GEMV tile for ``rows`` (16 = ``tl.dot``'s minimum, then the next power of two up to 64)."""
    bm = 16
    while bm < rows:
        bm *= 2
    return bm


def w8a8_bucket(rows: int) -> int:
    b = 16
    while b < rows:
        b *= 2
    return b


def _sm_count(device=None) -> int:
    try:
        return int(torch.cuda.get_device_properties(device if device is not None else torch.cuda.current_device())
                   .multi_processor_count)
    except Exception:  # noqa: BLE001 -- CPU tests / no device: the 5090's count
        return 170


def default_gemv_config(rows: int, n: int, k: int, sm_count: int = 170) -> GemvConfig:
    """Heuristic: >= 2 CTAs per SM. Widest BLOCK_N that still gives that, else BLOCK_N 16 and split K (each split
    keeps >= 2 k-tiles). BLOCK_K 256 bytes of e4m3 per row = 16 B per thread at 4 warps.

    17..64 rows (the activation tile [BLOCK_M, BLOCK_K] is re-read by every N-tile CTA and now outweighs the weight tile): one CTA per SM
    is the target instead of two (wider BLOCK_N, fewer re-reads), BLOCK_K 128; only a STARTING point for the boot autotuner."""
    if rows > GEMV_MAX_ROWS:
        target = sm_count
        bk = 128
        bn = 16
        for cand in (128, 64, 32, 16):
            if -(-n // cand) >= target:
                bn = cand
                break
        split = 1
        while -(-n // bn) * split < target and k // (split * 2) >= 2 * bk and split < 16:
            split *= 2
        return (bn, bk, split, 4, 3)
    target = 2 * sm_count
    bk = 256 if k >= 512 else 128
    bn = 16
    for cand in (64, 32, 16):
        if -(-n // cand) >= target:
            bn = cand
            break
    split = 1
    while -(-n // bn) * split < target and k // (split * 2) >= 2 * bk and split < 16:
        split *= 2
    return (bn, bk, split, 4, 3)


def gemv_config(rows: int, n: int, k: int, sm_count: Optional[int] = None) -> GemvConfig:
    cfg = tune_table().get("gemv", {}).get(shape_key(n, k), {}).get(str(gemv_bucket(rows)))
    if cfg and len(cfg) == 5:
        return tuple(int(v) for v in cfg)  # type: ignore[return-value]
    return default_gemv_config(rows, n, k, _sm_count() if sm_count is None else sm_count)


def w8a8_backend(rows: int, n: int, k: int) -> str:
    """Backend spec for ``rows`` tokens: "cutlass" | "torch" | "vllm" | "triton[:BM,BN,BK]" (table, else cutlass)."""
    per = tune_table().get("w8a8", {}).get(shape_key(n, k), {})
    if not per:
        return "cutlass"
    keys = sorted(int(b) for b in per)
    want = w8a8_bucket(rows)
    for b in keys:
        if want <= b:
            return str(per[str(b)])
    return str(per[str(keys[-1])])


def small_t_from_table(default: int) -> int:
    t = tune_table().get("small_t")
    return int(t) if isinstance(t, (int, float)) else int(default)


# ------------------------------------------------------------------------------------------------ W8A16 GEMV
if _HAS_TRITON:

    @triton.jit
    def _formhp_fp8_gemv(
        X, W, S, Y,
        M, K, N,
        stride_xm, stride_ym, stride_wn,
        k_per_split,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        NATIVE_FP8: tl.constexpr,
        DOT_F32: tl.constexpr,
        USE_PDL: tl.constexpr = False,
        TRIG: tl.constexpr = 1,
        PRELOAD: tl.constexpr = True,
    ):
        """y[m, n] = s[n] * sum_k x[m, k] * w[n, k]; w = e4m3 bytes [N, K] row-major (K contiguous), s fp32 [N].
        SPLIT_K > 1: program (pid_n, pid_k) owns K range [pid_k * k_per_split, +k_per_split) and atomically adds
        its scaled partial into the fp32 workspace Y."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = tl.arange(0, BLOCK_M)
        mask_n = offs_n < N
        mask_m = offs_m < M
        k_lo = pid_k * k_per_split
        k_hi = tl.minimum(k_lo + k_per_split, K)
        if USE_PDL:
            if PRELOAD:
                _pdl_prefetch_rows(W, offs_n, N, stride_wn, k_lo, K, BLOCK_K)  # weights only, columns clamped to K - 1
            _pdl_wait()  # formhp-pdldense-1029: before the first read or write of anything a predecessor produces
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_lo, k_hi, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)
            mask_k = offs_k < k_hi
            b = tl.load(W + offs_n[:, None] * stride_wn + offs_k[None, :],
                        mask=mask_n[:, None] & mask_k[None, :], other=0)
            if NATIVE_FP8:
                w = b.to(tl.float8e4nv, bitcast=True).to(tl.float32 if DOT_F32 else tl.bfloat16)
            else:
                bi = b.to(tl.int32)
                sgn = 1.0 - 2.0 * ((bi >> 7) & 1).to(tl.float32)
                e = (bi >> 3) & 0xF
                mm = (bi & 0x7).to(tl.float32)
                w = (sgn * tl.where(e == 0, mm * (0.015625 / 8.0),
                                    (1.0 + mm / 8.0) * tl.exp2((e - 7).to(tl.float32))))
                w = w.to(tl.float32 if DOT_F32 else tl.bfloat16)
            x = tl.load(X + offs_m[:, None] * stride_xm + offs_k[None, :],
                        mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            x = x.to(tl.float32 if DOT_F32 else tl.bfloat16)
            acc += tl.dot(x, tl.trans(w))
        if USE_PDL and TRIG == 1:
            tl.extra.cuda.gdc_launch_dependents()  # launch hint only, after the main loop (FLLIPER_FORMHP_PDL_TRIGGER=early)
        s = tl.load(S + offs_n, mask=mask_n, other=0.0)
        acc = acc * s[None, :]
        ptrs = Y + offs_m[:, None] * stride_ym + offs_n[None, :]
        mask = mask_m[:, None] & mask_n[None, :]
        if SPLIT_K == 1:
            tl.store(ptrs, acc.to(Y.dtype.element_ty), mask=mask)
        else:
            tl.atomic_add(ptrs, acc, mask=mask)
        if USE_PDL and TRIG == 2:
            tl.extra.cuda.gdc_launch_dependents()  # FLLIPER_FORMHP_PDL_TRIGGER=end: after the epilogue's stores

    @triton.jit
    def _formhp_fp8_gemv_sk(
        X, W, S, Y, WS, CNT,
        M, K, N,
        stride_xm, stride_ym, stride_wn,
        k_per_split,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT: tl.constexpr,
        NATIVE_FP8: tl.constexpr,
        DOT_F32: tl.constexpr,
        USE_PDL: tl.constexpr = False,
        TRIG: tl.constexpr = 1,
        PRELOAD: tl.constexpr = True,
    ):
        """Split-K GEMV whose LAST arriving CTA of an N tile folds the partials, scales nothing (the scale is applied per partial), casts and
        stores -- ONE kernel where the atomic-workspace variant needs three launches (zeros, kernel, cast). Same tile loop as
        ``_formhp_fp8_gemv``. Program (pid_n, pid_k) stores its scaled fp32 partial to ``WS[pid_k, m, n]`` (``WS`` is
        ``[SPLIT, >= M, N]`` fp32, row stride N), then arrives on ``CNT[pid_n]``; the CTA that sees ``SPLIT - 1`` sums the partials in
        split order (deterministic), writes ``Y`` in its dtype and resets the counter to 0 for the next launch (the counters are zero
        at allocation and again after every launch, so a CUDA-graph replay needs no re-zeroing)."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = tl.arange(0, BLOCK_M)
        mask_n = offs_n < N
        mask_m = offs_m < M
        k_lo = pid_k * k_per_split
        k_hi = tl.minimum(k_lo + k_per_split, K)
        if USE_PDL:
            if PRELOAD:
                _pdl_prefetch_rows(W, offs_n, N, stride_wn, k_lo, K, BLOCK_K)  # weights only, columns clamped to K - 1
            _pdl_wait()  # formhp-pdldense-1029: before the first read or write of anything a predecessor produces
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_lo, k_hi, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)
            mask_k = offs_k < k_hi
            b = tl.load(W + offs_n[:, None] * stride_wn + offs_k[None, :],
                        mask=mask_n[:, None] & mask_k[None, :], other=0)
            if NATIVE_FP8:
                w = b.to(tl.float8e4nv, bitcast=True).to(tl.float32 if DOT_F32 else tl.bfloat16)
            else:
                bi = b.to(tl.int32)
                sgn = 1.0 - 2.0 * ((bi >> 7) & 1).to(tl.float32)
                e = (bi >> 3) & 0xF
                mm = (bi & 0x7).to(tl.float32)
                w = (sgn * tl.where(e == 0, mm * (0.015625 / 8.0),
                                    (1.0 + mm / 8.0) * tl.exp2((e - 7).to(tl.float32))))
                w = w.to(tl.float32 if DOT_F32 else tl.bfloat16)
            x = tl.load(X + offs_m[:, None] * stride_xm + offs_k[None, :],
                        mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            x = x.to(tl.float32 if DOT_F32 else tl.bfloat16)
            acc += tl.dot(x, tl.trans(w))
        if USE_PDL and TRIG == 1:
            tl.extra.cuda.gdc_launch_dependents()  # launch hint only, after the main loop (FLLIPER_FORMHP_PDL_TRIGGER=early)
        s = tl.load(S + offs_n, mask=mask_n, other=0.0)
        acc = acc * s[None, :]
        mask = mask_m[:, None] & mask_n[None, :]
        # partial -> workspace; every thread's store is ordered before the arrival (barrier, then the acq_rel atomic)
        tl.store(WS + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask)
        tl.debug_barrier()
        arrived = tl.atomic_add(CNT + pid_n, 1)
        if arrived == SPLIT - 1:
            tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for j in tl.static_range(SPLIT):
                tot += tl.load(WS + j * (M * N) + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0,
                               cache_modifier=".cg")
            tl.store(Y + offs_m[:, None] * stride_ym + offs_n[None, :], tot.to(Y.dtype.element_ty), mask=mask)
            tl.store(CNT + pid_n, 0)
        if USE_PDL and TRIG == 2:
            tl.extra.cuda.gdc_launch_dependents()  # FLLIPER_FORMHP_PDL_TRIGGER=end: after the epilogue's stores

def native_fp8_decode(device=None) -> bool:
    try:
        return torch.cuda.get_device_capability(device) >= (8, 9)
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------------------------------------ split-K, one launch
class SplitKState:
    """formhp-dense-1026 lever D: verdict of the boot self-test of the one-launch split-K kernel (None = not validated)."""

    ok: Optional[bool] = None
    buffers: Dict[tuple, tuple] = {}


def _sk_enabled() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_GEMV_SK.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        return True


def _sk_buffers(device, n: int, split: int, bn: int, *, allocate: bool = True) -> Optional[tuple]:
    """(workspace, counters) of one (N, split, BLOCK_N) split-K shape: a flat fp32 workspace for ``split x 64 x N`` partials and one int32
    arrival counter per N tile, zero at allocation (the kernel zeroes them again after every launch). One pair per shape, reused by every
    layer of that shape (they run in stream order)."""
    key = (str(device), int(n), int(split), int(bn))
    got = SplitKState.buffers.get(key)
    if got is None and allocate:
        ws = torch.empty(int(split) * GEMV_WIDE_MAX_ROWS * int(n), dtype=torch.float32, device=device)
        cnt = torch.zeros(-(-int(n) // int(bn)), dtype=torch.int32, device=device)
        got = SplitKState.buffers[key] = (ws, cnt)
    return got


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


#: E8 (formhp-densefix-1026): the accumulation term of the split-K numerical contract, in units of u32 = 2^-24 times the dot's CONDITION
#: scale ``s[n] * sum_k |x[m, k] * w[n, k]|``. Why a condition term at all: an fp32 dot of K terms has a forward error proportional to
#: sum |terms|, not to |result|; where the terms cancel (|y| << sum |terms|) a bound relative to |y| alone is violated by EVERY fp32 summation,
#: the three-launch path included. Formb29..formb40 failed exactly so at [2560x4096] rows=16 (deterministic seed): the old bound's absolute
#: floor 4 * 2^-24 is 0.003 u * sum|terms| at sum|terms| ~ 1333. Quantified (test/registered/unit/formhp/test_formhp_gemv_sk_1026.py, the self-test's own seeded data,
#: the real config 16 x 256 x split 4): the tile accumulation reaches 0.24-0.36 u * sum|terms| with round-to-nearest fp32 adds and 0.43-1.12 with
#: a truncating (round-toward-zero) MMA accumulator per k16 step, for the one-launch AND the three-launch fold alike (identical partials, only
#: the order of the SPLIT final adds differs). 4 keeps >= 3.5x margin over the truncating model and still refuses one dropped product
#: (~1/K of sum|terms| = 2^24 / (4 K) > 1000 x the term at K = 4096) and any missing / stale partial.
SK_ACC_UNITS = 4.0


def sk_contract(y: torch.Tensor, ref64: torch.Tensor, sumabs: torch.Tensor, dtype: torch.dtype, *, max_ulp: float = 4.0,
                acc_units: float = SK_ACC_UNITS, min_equal: float = 0.99) -> "tuple[bool, float, float]":
    """The split-K numerical contract against an fp64 reference: every element within ``max_ulp`` units in the last place of ``dtype``
    (output rounding) PLUS ``acc_units`` x u32 x the condition scale ``sumabs`` (fp32 accumulation, see ``SK_ACC_UNITS``), and >= ``min_equal``
    of the elements equal to the reference rounded to ``dtype``. Returns (ok, tol_use = worst |err| / tol (<= 1 passes), equal fraction)."""
    ulp = 2.0 ** (-8 if dtype == torch.bfloat16 else -11)
    floor = 2.0 ** -24  # the pre-E8 absolute floor, kept
    yd, rd = y.double(), ref64.double()
    rr = rd.float().to(dtype).double()
    tol = max_ulp * ulp * torch.maximum(yd.abs(), rr.abs()) + acc_units * 2.0 ** -24 * sumabs.double() + max_ulp * floor
    use = ((yd - rd).abs() / tol).max().item()
    eq = (yd == rr).double().mean().item()
    ok = bool(torch.isfinite(yd).all()) and use <= 1.0 and eq >= min_equal
    return ok, float(use), float(eq)


def sk_selftest(device, *, seed: int = 20261026, repeats: int = 25, dtype: torch.dtype = torch.bfloat16,
                shapes=((2560, 4096), (2560, 2048), (128, 2560), (2560, 6144)), rows=(1, 8, 16)) -> "tuple[bool, str]":
    """One-launch split-K on the live device (the real layer shapes of the dense set, rows 1 / 8 / 16):
      * vs the fp64 reference under ``sk_contract`` (4 ulp of the output + ``SK_ACC_UNITS`` u32 x sum|x w| s, >= 99 % equal);
      * "as good as the slow path": the three-launch atomic split-K (``sk=False``, the path a failed self-test falls back to) runs on the same
        input, must meet the same contract against fp64 (else the contract, not the kernel, is wrong -> reported as such), and the one-launch
        result must equal it within the same bound (they share every partial; only the order of the final SPLIT adds differs);
      * BITWISE identical across ``repeats`` back-to-back launches (the summation order is fixed: a missing release / acquire between the
        partial stores and the fold would show up as a run-to-run difference), and every arrival counter back at 0 afterwards.
    The PASS reason carries the measured worst tol_use of both paths. Synchronises (never inside a capture)."""
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    worst_sk = worst_slow = 0.0
    min_eq = 1.0
    for n, k in shapes:
        w32 = torch.randn((n, k), generator=g) * 0.5
        sc = (w32.abs().amax(1) / 448.0).float()
        w8 = (w32 / sc[:, None]).to(torch.float8_e4m3fn).to(dev)
        sc = sc.to(dev)
        for rows_ in rows:
            x = torch.randn((rows_, k), generator=g).to(dtype).to(dev)
            cfg = gemv_config(rows_, n, k)
            if int(cfg[2]) <= 1:
                continue
            first = None
            for _ in range(repeats):
                y = formhp_fp8_gemv(x, w8, sc, dtype, cfg=cfg, sk=True)
                if y is None:
                    return False, f"split-K kernel declined [{n}x{k}] rows={rows_}"
                if first is None:
                    first = y.clone()
                elif not tol_pair(first, y)[0]:   # formhp-p2b-1107: a tolerance, not bits (the fold order / atomics are free)
                    return False, f"run-to-run difference beyond the tolerance [{n}x{k}] rows={rows_} (a race between the partial stores and the fold)"
            slow = formhp_fp8_gemv(x, w8, sc, dtype, cfg=cfg, sk=False)
            wd = w8.double()
            ref64 = (x.double() @ wd.t()) * sc.reshape(1, -1).double()
            wd.abs_()
            sumabs = (x.double().abs() @ wd.t()) * sc.reshape(1, -1).double()
            del wd
            ok, use, eq = sk_contract(first, ref64, sumabs, dtype)
            ok_s, use_s, _ = sk_contract(slow, ref64, sumabs, dtype) if slow is not None else (True, 0.0, 1.0)
            worst_sk, worst_slow, min_eq = max(worst_sk, use), max(worst_slow, use_s), min(min_eq, eq)
            if not ok_s:
                return False, (f"the three-launch path itself misses the fp64 contract [{n}x{k}] rows={rows_} tol_use={use_s:.3f} "
                               f"(contract or reference wrong, not a verdict on the one-launch kernel)")
            if not ok:
                return False, f"differs from the fp64 reference [{n}x{k}] rows={rows_} tol_use={use:.3f} equal={eq:.5f} (three-launch tol_use={use_s:.3f})"
            if slow is not None:
                ok_v, use_v, _ = sk_contract(first, slow.double(), sumabs, dtype, min_equal=0.0)
                if not ok_v:
                    return False, f"differs from the three-launch split-K [{n}x{k}] rows={rows_} tol_use={use_v:.3f}"
    for key, (ws, cnt) in SplitKState.buffers.items():
        if str(dev) == key[0] and bool((cnt != 0).any()):
            return False, f"arrival counters not reset {key}"
    return True, f"ok: vs fp64 worst tol_use one-launch={worst_sk:.3f} three-launch={worst_slow:.3f}, equal>={min_eq:.5f}"


def _sk_ready(device) -> bool:
    """May the one-launch split-K kernel serve on ``device`` now: switch on, validated (the first eager call validates; a capture cannot
    synchronise, so an unvalidated one stays on the three-launch path)."""
    if SplitKState.ok is False or not _sk_enabled():
        return False
    if SplitKState.ok is None:
        if _capturing():
            return False
        ok, why = sk_selftest(device)
        SplitKState.ok = bool(ok)
        (logger.info if ok else logger.error)("FORMHP-GEMV-SK self-test %s (%s)", "PASSED" if ok else "FAILED -> three-launch split-K", why)
    return bool(SplitKState.ok)


def formhp_fp8_gemv(
    x: torch.Tensor,
    w_nk: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype,
    cfg: Optional[Sequence[int]] = None,
    native: Optional[bool] = None,
    sk: Optional[bool] = None,
    max_rows: int = GEMV_MAX_ROWS,
) -> Optional[torch.Tensor]:
    """W8A16 per-channel GEMV for <= 16 rows (``max_rows`` up to 64: BLOCK_M 32 / 64, formhp-dense-1026). ``w_nk`` e4m3 [N, K] with K contiguous (the method's weight storage),
    ``scale`` fp32 [N] or [N, 1]. None when it does not apply (no triton, > 16 rows, layout). ``sk``: split-K in ONE launch (arrival
    counter, see ``_formhp_fp8_gemv_sk``): None = automatic (CUDA tensors, switch on, boot-validated), True = force, False = the
    atomic-workspace variant (zeros + kernel + cast)."""
    if not _HAS_TRITON:
        return None
    if w_nk.dtype != torch.float8_e4m3fn or w_nk.dim() != 2 or w_nk.stride(1) != 1:
        return None
    N, K = w_nk.shape
    s = scale.reshape(-1)
    if s.shape[0] != N or s.dtype != torch.float32 or not s.is_contiguous():
        return None
    squeeze = x.dim() == 1
    x2 = x.reshape(1, -1) if squeeze else x.reshape(-1, x.shape[-1])
    M = x2.shape[0]
    if x2.shape[-1] != K or M > min(int(max_rows), GEMV_WIDE_MAX_ROWS) or M == 0:
        return None
    bm = block_m_for(M)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    bn, bk, split, warps, stages = (tuple(cfg) if cfg is not None else gemv_config(M, N, K))
    split = max(1, int(split))
    k_per_split = -(-K // split)
    k_per_split = -(-k_per_split // bk) * bk  # whole k-tiles per split
    split = -(-K // k_per_split)
    grid = (triton.cdiv(N, bn), split)
    if split > 1 and (sk is True or (sk is None and x.is_cuda and _sk_ready(x.device))):
        bufs = _sk_buffers(x.device, N, split, bn, allocate=not _capturing())
        if bufs is not None:
            y = torch.empty((M, N), device=x.device, dtype=out_dtype)
            _formhp_fp8_gemv_sk[grid](
                x2, w_nk.view(torch.uint8), s, y, bufs[0], bufs[1], M, K, N, x2.stride(0), y.stride(0), w_nk.stride(0), k_per_split,
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT=split,
                NATIVE_FP8=bool(native_fp8_decode(x.device) if native is None else native),
                DOT_F32=_DOT_F32, num_warps=warps, num_stages=stages,
                USE_PDL=_pdl.compiled_in(), PRELOAD=_pdl.preload_on(), TRIG=_pdl.trigger_code(), **_pdl.launch_kwargs("gemv", (bn, bk, split, warps, stages), (M, N, K)),
            )
            return y.reshape(N) if squeeze else y.reshape(*x.shape[:-1], N)
    if split == 1:
        y = torch.empty((M, N), device=x.device, dtype=out_dtype)
    else:
        y = torch.zeros((M, N), device=x.device, dtype=torch.float32)
    _formhp_fp8_gemv[grid](
        x2, w_nk.view(torch.uint8), s, y, M, K, N, x2.stride(0), y.stride(0), w_nk.stride(0), k_per_split,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=1 if split == 1 else 2,
        NATIVE_FP8=bool(native_fp8_decode(x.device) if native is None else native),
        DOT_F32=_DOT_F32, num_warps=warps, num_stages=stages,
        USE_PDL=bool(split == 1 and _pdl.compiled_in()), PRELOAD=_pdl.preload_on(), TRIG=_pdl.trigger_code(), **(_pdl.launch_kwargs("gemv", (bn, bk, split, warps, stages), (M, N, K)) if split == 1 else {}),
    )
    if split > 1:
        y = y.to(out_dtype)
    return y.reshape(N) if squeeze else y.reshape(*x.shape[:-1], N)


# ------------------------------------------------------------------------------------------------ W8A8 backends
def w8a8_gemm(x: torch.Tensor, weight_kn: torch.Tensor, weight_scale: torch.Tensor, backend: str,
              bias: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """W8A8 over the method's weight (``weight_kn`` = the [K, N] view of the e4m3 [N, K] storage, column-major as
    every backend wants it) with dynamic per-token activation scales. ``cutlass`` is answered by the caller (the
    parent ``apply``); this serves "torch", "vllm" and "triton[:BM,BN,BK]". None when the backend refuses."""
    from flliper.srt.layers.quantization.fp8_kernel import flliper_per_token_quant_fp8

    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    q, xs = flliper_per_token_quant_fp8(x2)
    n = weight_kn.shape[1]
    ws = weight_scale.reshape(-1, 1)
    try:
        if backend == "torch":
            y = torch._scaled_mm(q, weight_kn, out_dtype=x.dtype, scale_a=xs, scale_b=ws.reshape(1, -1), bias=bias)
        elif backend == "vllm":
            # vLLM's cutlass_scaled_mm: its sm_120 dispatch picks the tile by M (scaled_mm_sm120_fp8_dispatch.cuh),
            # unlike sgl-kernel's single sm_120 config. Only when vllm's ops are importable in the image.
            try:
                from vllm import _custom_ops as vllm_ops
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"vllm ops not importable: {type(exc).__name__}") from None
            y = vllm_ops.cutlass_scaled_mm(q, weight_kn, xs, ws, x.dtype, bias)
        elif backend.startswith("triton"):
            from flliper.srt.layers.quantization.fp8_kernel import triton_scaled_mm

            tile = backend.split(":", 1)[1] if ":" in backend else ""
            if tile:
                bm, bn_, bk = (int(v) for v in tile.split(","))
                y = triton_scaled_mm(q, weight_kn, xs, ws, x.dtype, bias, block_size_m=bm, block_size_n=bn_,
                                     block_size_k=bk, use_heuristic=False)
            else:
                y = triton_scaled_mm(q, weight_kn, xs, ws, x.dtype, bias)
        else:
            return None
    except (RuntimeError, AssertionError, ValueError, TypeError) as exc:
        logger.warning("FORMHP-FP8 W8A8 backend %s refused [%d x %d]: %s", backend, x2.shape[0], n, exc)
        return None
    return y.reshape(*x.shape[:-1], n)
