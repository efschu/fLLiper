# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (q8): the accept of a sampled verify round whose draft came from a selector with its own probabilities (DFlash2), computed on the few tokens that can come out.

WHAT IT REPLACES. The verify round of a request with a temperature and a top-k built the target's distribution as a [rows, vocabulary] float32 matrix (scale, top-k, logsumexp, zeros, scatter),
kept the draft's distribution as a second one, and the accept kernel read both of one row twice from end to end in ONE thread block a request -- 4 MB for 248 320 tokens -- to draw one token.
With a top-k of 20 at most 20 tokens of a row have a probability at all.

Here a row is its k largest logits (sorted) and, where the nucleus is cut on the whole vocabulary's mass, that mass:

  1  the caller's top-k (flashinfer's radix top-k, the drafter's own)      [rows, K] values and ids
  2  _row_mass_kernel        [chunks x rows]   the mass of every chunk of a row, relative to its largest logit; only when a top-p cuts in the joint order
  3  _accept_kernel          [requests]        the filters on the K kept tokens, the accept of the chain (coin * q < p), the draw from what is left of p after q, everything in registers

THE RULE is the kernels' before (reject_sampling.speculative_sampling_classic_kernel behind dflash_utils.selector_q_guard_scatter and formhp_sampler_parity): accept the drafted token x while
u * q(x) < p(x); at the first refusal draw from max(p - q, 0), after a whole chain from p. A slot whose q row is no valid proposal for x (non-finite, negative, a sum off 1, x not exactly once
among the candidates, q(x) <= 0, a duplicate) verifies target-only: q is the point mass at x. The last draw walks the kept tokens from the likeliest down (before: in the order of their ids): the
same distribution, other tokens for the same random numbers.

Every parameter is data on the card, a recorded round replays it for any mix of requests with a top-k of at most :data:`TOP_MAX`."""
from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover -- CPU images without triton
    _HAVE_TRITON = False

__all__ = ["TOP_MAX", "CHUNK", "accept", "fits"]

#: logits a thread block of the mass kernel reads
CHUNK = 4096
#: the most tokens a row may keep: the accept holds them in one thread block's registers
TOP_MAX = 64
#: a q row whose sum is further from 1 is no proposal (dflash_utils._SELECTOR_Q_SUM_TOL)
SUM_TOL = 1e-3


def _interp() -> bool:
    return str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")


def fits(logits: torch.Tensor, candidate_ids: torch.Tensor, q_rows: torch.Tensor, top: Optional[int]) -> Optional[str]:
    """Why :func:`accept` cannot take this round, or None."""
    if not _HAVE_TRITON:
        return "no triton"
    if not (logits.is_cuda or _interp()):
        return "not on the card"
    if logits.dim() != 2 or logits.stride(-1) != 1 or logits.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return f"logits {tuple(logits.shape)} {logits.dtype} stride {tuple(logits.stride())}"
    if top is None or not 1 <= int(top) <= min(TOP_MAX, int(logits.shape[-1]) - 1):
        return f"a top-k of {top} (this path: 1 to {min(TOP_MAX, int(logits.shape[-1]) - 1)})"
    if candidate_ids.dim() != 3 or candidate_ids.shape != q_rows.shape or not 1 <= int(candidate_ids.shape[-1]) <= TOP_MAX:
        return f"candidates {tuple(candidate_ids.shape)}, q {tuple(q_rows.shape)}"
    if candidate_ids.dtype != torch.int64:
        return f"candidate ids {candidate_ids.dtype}"
    return None


if _HAVE_TRITON:

    @triton.jit
    def _row_mass_kernel(L, VALS, TEMP, OUT, V, ld, K, NC, W, CHUNK: tl.constexpr):
        c = tl.program_id(0)
        r = tl.program_id(1)
        off = c * CHUNK + tl.arange(0, CHUNK)
        l = tl.load(L + r.to(tl.int64) * ld + off, mask=off < V, other=-float("inf")).to(tl.float32)
        tl.store(OUT + r * NC + c, tl.sum(tl.exp((l - tl.load(VALS + r * K)) / tl.load(TEMP + r // W)), axis=0))

    @triton.jit
    def _kept(VALS, IDS, MASS, row, K, NC, temp, top_k, top_p, min_p, BK: tl.constexpr, NCB: tl.constexpr, JOINT: tl.constexpr, NEED_P: tl.constexpr, NEED_M: tl.constexpr):
        """(ids, p) of one target row: its kept tokens from the likeliest down, their probabilities; 0 for a token the filters cut."""
        j = tl.arange(0, BK)
        v = tl.load(VALS + row * K + j, mask=j < K, other=-float("inf"))
        ids = tl.load(IDS + row * K + j, mask=j < K, other=-1)
        w = tl.exp((v - tl.load(VALS + row * K)) / temp)
        w = tl.where((j < K) & (j < top_k), w, 0.0)
        if NEED_P:
            if JOINT:
                co = tl.arange(0, NCB)
                whole = tl.sum(tl.load(MASS + row * NC + co, mask=co < NC, other=0.0), axis=0)
            else:
                whole = tl.sum(w, axis=0)
            w = tl.where(tl.cumsum(w, axis=0) - w < top_p * whole, w, 0.0)
        if NEED_M:
            w = tl.where(w >= min_p, w, 0.0)          # the likeliest token weighs 1
        return ids, w / tl.sum(w, axis=0)

    @triton.jit
    def _proposal(CID, Q, b, g, x, KQ, c_b, c_g, c_k, q_b, q_g, q_k, TOL: tl.constexpr, BQ: tl.constexpr):
        """(ids, q, no proposal, and why: non-finite, sum or sign, x not there, a duplicate) of slot ``g``'s draft."""
        k = tl.arange(0, BQ)
        km = k < KQ
        ids = tl.load(CID + b * c_b + g * c_g + k * c_k, mask=km, other=-2)
        q = tl.load(Q + b * q_b + g * q_g + k * q_k, mask=km, other=0.0).to(tl.float32)
        fin = (q == q) & (tl.abs(q) != float("inf"))
        nonfinite = tl.sum((km & (fin == 0)).to(tl.int32), axis=0) > 0
        finite = nonfinite == 0
        q = tl.where(fin & km, q, 0.0)
        badsum = finite & ((tl.sum((q < 0.0).to(tl.int32), axis=0) > 0) | (tl.abs(tl.sum(q, axis=0) - 1.0) > TOL))
        there = km & (ids == x)
        notin = finite & ((tl.sum(there.to(tl.int32), axis=0) != 1) | (tl.sum(tl.where(there, q, 0.0), axis=0) <= 0.0))
        kj = tl.arange(0, BQ)
        pair = (ids[:, None] == ids[None, :]) & (k[:, None] < kj[None, :]) & km[:, None] & (kj < KQ)[None, :]
        dup = tl.sum(tl.sum(pair.to(tl.int32), axis=1), axis=0) > 0
        return ids, q, nonfinite | badsum | notin | dup, nonfinite, badsum, notin, dup

    @triton.jit
    def _accept_kernel(VALS, IDS, MASS, CAND, CID, Q, LENS, COIN, LAST, TEMP, TOPK, TOPP, MINP, ACC, BONUS, STATS, K, KQ, NC, W, d_b, d_s, c_b, c_g, c_k, q_b, q_g, q_k, u_b, u_g,
                       BK: tl.constexpr, BQ: tl.constexpr, NCB: tl.constexpr, TOL: tl.constexpr, JOINT: tl.constexpr, NEED_P: tl.constexpr, NEED_M: tl.constexpr, HAS_LENS: tl.constexpr,
                       HAS_STATS: tl.constexpr):
        b = tl.program_id(0)
        n = W
        if HAS_LENS:
            n = tl.minimum(tl.maximum(tl.load(LENS + b).to(tl.int32), 1), W)
        temp = tl.load(TEMP + b)
        top_k = tl.load(TOPK + b)
        top_p = tl.load(TOPP + b)
        min_p = tl.load(MINP + b)
        # the chain: slot s holds the draft that target row s - 1 decides
        s = 1
        go = 1
        while (s < n) & (go == 1):
            x = tl.load(CAND + b * d_b + s * d_s).to(tl.int64)
            ids, p = _kept(VALS, IDS, MASS, b * W + s - 1, K, NC, temp, top_k, top_p, min_p, BK, NCB, JOINT, NEED_P, NEED_M)
            cid, q, no, _a, _b, _c, _d = _proposal(CID, Q, b, s - 1, x, KQ, c_b, c_g, c_k, q_b, q_g, q_k, TOL, BQ)
            px = tl.sum(tl.where(ids == x, p, 0.0), axis=0)
            qx = tl.where(no, 1.0, tl.sum(tl.where(cid == x, q, 0.0), axis=0))
            if tl.load(COIN + b * u_b + (s - 1) * u_g) * qx < px:
                s += 1
            else:
                go = 0
        tl.store(ACC + b, s - 1)
        # the last token: from row s - 1, after a refusal from what is left of p
        row = b * W + s - 1
        ids, p = _kept(VALS, IDS, MASS, row, K, NC, temp, top_k, top_p, min_p, BK, NCB, JOINT, NEED_P, NEED_M)
        if go == 0:
            x = tl.load(CAND + b * d_b + s * d_s).to(tl.int64)
            cid, q, no, _a, _b, _c, _d = _proposal(CID, Q, b, s - 1, x, KQ, c_b, c_g, c_k, q_b, q_g, q_k, TOL, BQ)
            at = tl.sum(tl.where(ids[:, None] == cid[None, :], q[None, :], 0.0), axis=1)
            at = tl.where(no, (ids == x).to(tl.float32), at)
            left = tl.maximum(p - at, 0.0)
            p = tl.where(tl.sum(left, axis=0) > 0.0, left, p)          # p == q everywhere and refused: rounding; p itself is as good
        j = tl.arange(0, BK)
        goal = tl.load(LAST + b) * tl.sum(p, axis=0)
        first = tl.min(tl.where((tl.cumsum(p, axis=0) > goal) & (p > 0.0), j, BK), axis=0)
        last = tl.max(tl.where(p > 0.0, j, 0), axis=0)
        tl.store(BONUS + b, tl.load(IDS + row * K + tl.where(first < BK, first, last)).to(tl.int64))
        if HAS_STATS:
            f0 = 0
            f1 = 0
            f2 = 0
            f3 = 0
            f4 = 0
            for g in range(0, W - 1):
                x = tl.load(CAND + b * d_b + (g + 1) * d_s).to(tl.int64)
                cid, q, no, a0, a1, a2, a3 = _proposal(CID, Q, b, g, x, KQ, c_b, c_g, c_k, q_b, q_g, q_k, TOL, BQ)
                f0 += no.to(tl.int32)
                f1 += a0.to(tl.int32)
                f2 += a1.to(tl.int32)
                f3 += a2.to(tl.int32)
                f4 += a3.to(tl.int32)
            tl.atomic_add(STATS + 0, (tl.zeros((), tl.int32) + W - 1).to(tl.int64))
            tl.atomic_add(STATS + 1, f0.to(tl.int64))
            tl.atomic_add(STATS + 2, f1.to(tl.int64))
            tl.atomic_add(STATS + 3, f2.to(tl.int64))
            tl.atomic_add(STATS + 4, f3.to(tl.int64))
            tl.atomic_add(STATS + 5, f4.to(tl.int64))


def _one(t: Optional[torch.Tensor], n: int, dtype: torch.dtype, like: torch.Tensor, default: float) -> torch.Tensor:
    if t is None:
        return torch.full((n,), default, dtype=dtype, device=like.device)
    t = t.reshape(-1)
    if int(t.numel()) != n:
        raise ValueError(f"selector_accept: {int(t.numel())} values for {n} requests")
    return (t if t.dtype == dtype else t.to(dtype)).contiguous()


@torch.no_grad()
def accept(*, logits: torch.Tensor, vals: torch.Tensor, ids: torch.Tensor, candidates: torch.Tensor, candidate_ids: torch.Tensor, q_rows: torch.Tensor, temperatures: torch.Tensor,
           top_ks: torch.Tensor, top_ps: Optional[torch.Tensor], min_ps: Optional[torch.Tensor], need_p: bool, need_m: bool, joint: bool, coins: torch.Tensor, coins_last: torch.Tensor,
           verify_lens: Optional[torch.Tensor] = None, stats: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """(accepted drafts int32 [bs], the token behind them int64 [bs]).

    ``logits`` [bs * block, V] the verify's rows, ``vals`` / ``ids`` [bs * block, K] their K largest, sorted down (K >= every request's top-k), ``candidates`` [bs, block] the anchor and the
    drafts, ``candidate_ids`` / ``q_rows`` [bs, block - 1, KQ] the draft's proposals, one value a request in the four parameters, ``coins`` [bs, block - 1], ``coins_last`` [bs]; ``stats``
    int64 [6] counts as dflash_utils.SELECTOR_Q_GUARD_STATS does. Launches only, no host decision: legal in a recording."""
    bs, w = int(candidates.shape[0]), int(candidates.shape[1])
    rows, v, k, kq, dev = bs * w, int(logits.shape[-1]), int(vals.shape[-1]), int(candidate_ids.shape[-1]), logits.device
    if int(logits.shape[0]) != rows or tuple(ids.shape) != (rows, k) or tuple(vals.shape) != (rows, k) or tuple(candidate_ids.shape[:2]) != (bs, w - 1):
        raise ValueError(f"selector_accept: logits {tuple(logits.shape)}, top {tuple(vals.shape)}, candidates {tuple(candidates.shape)}, proposals {tuple(candidate_ids.shape)}")
    temp = _one(temperatures, bs, torch.float32, logits, 1.0)
    topk = top_ks.reshape(-1).clamp(1, k).to(torch.int32).contiguous()
    topp, minp = _one(top_ps, bs, torch.float32, logits, 1.0), _one(min_ps, bs, torch.float32, logits, 0.0)
    vals, ids = vals.to(torch.float32).contiguous(), ids.to(torch.int64).contiguous()
    nc, ld = -(-v // CHUNK), int(logits.stride(0)) if rows > 1 else v
    mass = vals
    if need_p and joint:
        mass = torch.empty((rows, nc), dtype=torch.float32, device=dev)
        _row_mass_kernel[(nc, rows)](logits, vals, temp, mass, v, ld, k, nc, w, CHUNK=CHUNK, num_warps=4)
    acc, bonus = torch.empty(bs, dtype=torch.int32, device=dev), torch.empty(bs, dtype=torch.int64, device=dev)
    p2 = triton.next_power_of_2
    _accept_kernel[(bs,)](vals, ids, mass, candidates, candidate_ids, q_rows, acc if verify_lens is None else verify_lens, coins, coins_last, temp, topk, topp, minp, acc, bonus,
                          bonus if stats is None else stats, k, kq, nc, w, candidates.stride(0), candidates.stride(1), candidate_ids.stride(0), candidate_ids.stride(1), candidate_ids.stride(2),
                          q_rows.stride(0), q_rows.stride(1), q_rows.stride(2), coins.stride(0), coins.stride(1), BK=max(2, p2(k)), BQ=max(2, p2(kq)), NCB=max(2, p2(nc)), TOL=SUM_TOL,
                          JOINT=bool(joint), NEED_P=bool(need_p), NEED_M=bool(need_m), HAS_LENS=verify_lens is not None, HAS_STATS=stats is not None, num_warps=1)
    return acc, bonus
