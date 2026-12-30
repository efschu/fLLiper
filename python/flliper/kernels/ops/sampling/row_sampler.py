# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (v100): one token a row of logits, drawn with that
row's temperature, top-k, top-p and min-p, without ever writing a [rows, vocabulary] buffer.

WHAT IT REPLACES. The verify round of a request with a temperature ran softmax, ``top_k_renorm_prob``, ``top_p_renorm_prob``, min_p and the accept kernel over [rows, 131072] float32, one
after the other, each writing the whole row set again; flashinfer 0.7.0's top-p runs its three radix passes for top_p = 1.0 as well. Measured by pd-v100 (23.12., one session):
the round's end 1.10 ms with a temperature, 0.60 ms without.

THE READING OF THE FILTERS is NVIDIA TensorRT-LLM's (Apache-2.0, cpp/tensorrt_llm/kernels/fusedSampling/fusedSamplingKernels.h): with w = exp((l - l_max) / T) = p / p_max all three
are ONE comparison w >= t -- min-p a constant, top-k a threshold found by rank, top-p one found by mass, in that order top-k, top-p (of the mass top-k leaves), min-p. Its kernels
are not taken: for a row with min-p they run one thread block over the whole row, their distributed form leaves such rows out and needs the full [rows, vocabulary] output as scratch.
Here the row is cut into chunks of :data:`CHUNK` logits, one thread block each. In this file ``x = (l_max - l) / T`` stands for w (kept: x <= cut).

  1  _chunk_max_kernel    [chunks x rows]  the largest logit of every chunk
  2  _row_cut_kernel      [rows]           the row's largest logit and its cut: min-p from its value; a search only in a row that has a top-k or a top-p in force (the others
                                           return at once)
  3  _chunk_mass_kernel   [chunks x rows]  the kept mass of every chunk
  4  _row_draw_kernel     [rows]           the chunk, then the token where the running mass passes u * total (token order, as the kernels before)

Every parameter is data on the card: a recorded round replays it for any mix of requests. Ties at a cut are all kept, as before. A row with top-k 1 (how a temperature-0 request travels
in a mixed batch) gives the first of the largest logits, torch.argmax's token."""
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

__all__ = ["CHUNK", "chunks", "draw", "facts", "fits"]

#: logits a thread block reads: 16 KiB, 32 chunks a row of 131072
CHUNK = 4096
#: the search of a row's cut: logits a step, cuts tried a pass (each pass leaves a ninth of the interval)
STEP = 1024
CUTS = 8
#: more rows than this keep the caller's old way (one launch has a dimension of rows)
ROWS_MAX = 4096


def chunks(vocab: int) -> int:
    return -(-int(vocab) // CHUNK)


def _interp() -> bool:
    return str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")


def fits(logits: torch.Tensor) -> Optional[str]:
    """Why :func:`draw` cannot take these rows, or None."""
    if not _HAVE_TRITON:
        return "no triton"
    if not (logits.is_cuda or _interp()):
        return "not on the card"
    if logits.dim() != 2 or logits.stride(-1) != 1 or not 1 <= int(logits.shape[0]) <= ROWS_MAX or int(logits.shape[1]) < 2:
        return f"rows {tuple(logits.shape)} stride {tuple(logits.stride())}"
    if logits.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return f"dtype {logits.dtype}"
    return None


if _HAVE_TRITON:

    @triton.jit
    def _gaps(L, off, V, top, inv_t):
        """(the row's largest logit - these) / temperature: 0 for the largest, inf for a masked token and past the row's end."""
        l = tl.load(L + off, mask=off < V, other=-float("inf")).to(tl.float32)
        return (top - l) * inv_t

    @triton.jit
    def _chunk_max_kernel(L, CM, V, ld, NC, CHUNK: tl.constexpr):
        c = tl.program_id(0)
        r = tl.program_id(1)
        off = c * CHUNK + tl.arange(0, CHUNK)
        l = tl.load(L + r.to(tl.int64) * ld + off, mask=off < V, other=-float("inf")).to(tl.float32)
        tl.store(CM + r * NC + c, tl.max(l, axis=0))

    @triton.jit
    def _mass_within(L, V, top, inv_t, cut, STEP: tl.constexpr):
        acc = tl.zeros((STEP,), tl.float32)
        for o in range(0, V, STEP):
            x = _gaps(L, o + tl.arange(0, STEP), V, top, inv_t)
            acc += tl.where(x <= cut, tl.exp(-x), 0.0)
        return tl.sum(acc, axis=0)

    @triton.jit
    def _smallest_cut(L, V, top, inv_t, limit, need, MASS: tl.constexpr, STEP: tl.constexpr, CUTS: tl.constexpr):
        """The smallest x of the row (<= ``limit``) whose tokens x' <= x are ``need`` many (MASS: weigh ``need``). x >= 0, so the bits of a float32 x order as x does: the search runs
        on them and ends at a value that stands in the row."""
        hi = limit.to(tl.int32, bitcast=True)
        lo = tl.zeros((), tl.int32) + 0
        while lo < hi:
            q = lo + ((hi - lo).to(tl.int64) * (tl.arange(0, CUTS) + 1) // (CUTS + 1)).to(tl.int32)
            acc = tl.zeros((CUTS, STEP), tl.float32)
            least = tl.full((STEP,), 0x7FFFFFFF, tl.int32)
            most = tl.full((STEP,), -1, tl.int32)
            for o in range(0, V, STEP):
                x = _gaps(L, o + tl.arange(0, STEP), V, top, inv_t)
                key = x.to(tl.int32, bitcast=True)
                if MASS:
                    w = tl.exp(-x)
                else:
                    w = tl.full((STEP,), 1.0, tl.float32)
                acc += tl.where(key[None, :] <= q[:, None], w[None, :], 0.0)
                inside = (key >= lo) & (key <= hi)
                least = tl.where(inside & (key < least), key, least)
                most = tl.where(inside & (key > most), key, most)
            reached = tl.sum(acc, axis=1) >= need
            next_hi = tl.min(tl.where(reached, q, hi), axis=0)
            next_lo = tl.max(tl.where(reached, lo, q + 1), axis=0)
            hi = tl.minimum(next_hi, tl.max(most, axis=0))
            lo = tl.maximum(next_lo, tl.min(least, axis=0))
        return hi.to(tl.float32, bitcast=True)

    @triton.jit
    def _row_cut_kernel(L, CM, TOP, CUT, TEMP, TOPK, TOPP, MINP, V, ld, NC, W, NCB: tl.constexpr, STEP: tl.constexpr, CUTS: tl.constexpr):
        r = tl.program_id(0)
        b = r // W
        co = tl.arange(0, NCB)
        top = tl.max(tl.load(CM + r * NC + co, mask=co < NC, other=-float("inf")), axis=0)
        inv_t = 1.0 / tl.load(TEMP + b)
        k = tl.load(TOPK + b)
        p = tl.load(TOPP + b)
        m = tl.load(MINP + b)
        limit = tl.full((), float("inf"), tl.float32)
        if k == 1:
            limit = tl.full((), 0.0, tl.float32)
        else:
            row = L + r.to(tl.int64) * ld
            if (k > 1) & (k < V):
                limit = _smallest_cut(row, V, top, inv_t, limit, k.to(tl.float32), False, STEP, CUTS)
            if p < 1.0:
                mass = _mass_within(row, V, top, inv_t, limit, STEP)
                limit = _smallest_cut(row, V, top, inv_t, limit, p * mass, True, STEP, CUTS)
            if m > 0.0:
                limit = tl.minimum(limit, tl.maximum(-tl.log(m), 0.0))
        tl.store(TOP + r, top)
        tl.store(CUT + r, limit)

    @triton.jit
    def _chunk_mass_kernel(L, TOP, CUT, TEMP, CS, V, ld, NC, W, CHUNK: tl.constexpr):
        c = tl.program_id(0)
        r = tl.program_id(1)
        x = _gaps(L + r.to(tl.int64) * ld, c * CHUNK + tl.arange(0, CHUNK), V, tl.load(TOP + r), 1.0 / tl.load(TEMP + r // W))
        tl.store(CS + r * NC + c, tl.sum(tl.where(x <= tl.load(CUT + r), tl.exp(-x), 0.0), axis=0))

    @triton.jit
    def _row_draw_kernel(L, TOP, CUT, TEMP, TOPK, CS, U, OUT, V, ld, NC, W, NCB: tl.constexpr, CHUNK: tl.constexpr):
        r = tl.program_id(0)
        b = r // W
        co = tl.arange(0, NCB)
        mass = tl.load(CS + r * NC + co, mask=co < NC, other=0.0)
        u = tl.where(tl.load(TOPK + b) == 1, 0.0, tl.load(U + r))
        goal = u * tl.sum(mass, axis=0)
        # the first chunk whose running mass passes the goal; rounding can leave the goal at the end: then the last chunk that has any
        first = tl.min(tl.where((tl.cumsum(mass, axis=0) > goal) & (mass > 0.0), co, NCB), axis=0)
        last = tl.max(tl.where(mass > 0.0, co, 0), axis=0)
        c = tl.where(first < NCB, first, last)
        goal = goal - tl.sum(tl.where(co < c, mass, 0.0), axis=0)
        vo = tl.arange(0, CHUNK)
        x = _gaps(L + r.to(tl.int64) * ld, c * CHUNK + vo, V, tl.load(TOP + r), 1.0 / tl.load(TEMP + b))
        w = tl.where(x <= tl.load(CUT + r), tl.exp(-x), 0.0)
        first = tl.min(tl.where((tl.cumsum(w, axis=0) > goal) & (w > 0.0), vo, CHUNK), axis=0)
        last = tl.max(tl.where(w > 0.0, vo, 0), axis=0)
        tl.store(OUT + r, (c * CHUNK + tl.where(first < CHUNK, first, last)).to(tl.int64))


def _f32(t: torch.Tensor, n: int) -> torch.Tensor:
    t = t.reshape(-1)
    if int(t.numel()) != n:
        raise ValueError(f"row_sampler: {int(t.numel())} values for {n} requests")
    return (t if t.dtype == torch.float32 else t.float()).contiguous()


@torch.no_grad()
def facts(logits: torch.Tensor, temperatures: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor, min_ps: torch.Tensor, rows_a_request: int = 1) -> Tuple[torch.Tensor, ...]:
    """(top [rows], cut [rows], mass [rows, chunks], temperatures [requests] float32, top_ks [requests] int32) of rows of logits under their requests' parameters: token t of row r has the
    probability exp(-x) / mass[r].sum(), x = (top[r] - logits[r, t]) / temperature, where x <= cut[r], else 0. Steps 1 to 3 of :func:`draw`; ``logits`` may be a strided view of rows."""
    why = fits(logits)
    if why is not None:
        raise ValueError(f"row_sampler: {why}")
    rows, v = int(logits.shape[0]), int(logits.shape[1])
    w = int(rows_a_request)
    if w < 1 or rows % w:
        raise ValueError(f"row_sampler: {rows} rows, {w} a request")
    n, nc, ld, dev = rows // w, chunks(v), int(logits.stride(0)) if rows > 1 else v, logits.device
    temp, topp, minp = _f32(temperatures, n), _f32(top_ps, n), _f32(min_ps, n)
    topk = top_ks.reshape(-1).to(torch.int32).contiguous()
    if int(topk.numel()) != n:
        raise ValueError(f"row_sampler: {int(topk.numel())} top_k for {n} requests")
    part = torch.empty((2, rows, nc), dtype=torch.float32, device=dev)
    top, cut = torch.empty(rows, dtype=torch.float32, device=dev), torch.empty(rows, dtype=torch.float32, device=dev)
    ncb = triton.next_power_of_2(nc)
    _chunk_max_kernel[(nc, rows)](logits, part[0], v, ld, nc, CHUNK=CHUNK, num_warps=4)
    _row_cut_kernel[(rows,)](logits, part[0], top, cut, temp, topk, topp, minp, v, ld, nc, w, NCB=ncb, STEP=STEP, CUTS=CUTS, num_warps=8)
    _chunk_mass_kernel[(nc, rows)](logits, top, cut, temp, part[1], v, ld, nc, w, CHUNK=CHUNK, num_warps=4)
    return top, cut, part[1], temp, topk


@torch.no_grad()
def draw(logits: torch.Tensor, temperatures: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor, min_ps: torch.Tensor, uniforms: torch.Tensor, rows_a_request: int = 1) -> torch.Tensor:
    """int64 [rows]: one token of every row of ``logits`` [requests * rows_a_request, V], drawn with its request's parameters (one value a request: temperature > 0; top_k <= 0 or >= V,
    top_p >= 1, min_p <= 0 = off) at ``uniforms`` [rows] in [0, 1). Launches only, no host decision: legal in a recording."""
    top, cut, mass, temp, topk = facts(logits, temperatures, top_ks, top_ps, min_ps, rows_a_request)
    rows, v, w = int(logits.shape[0]), int(logits.shape[1]), int(rows_a_request)
    nc, ld = chunks(v), int(logits.stride(0)) if rows > 1 else v
    u, out = _f32(uniforms, rows), torch.empty(rows, dtype=torch.int64, device=logits.device)
    _row_draw_kernel[(rows,)](logits, top, cut, temp, topk, mass, u, out, v, ld, nc, w, NCB=triton.next_power_of_2(nc), CHUNK=CHUNK, num_warps=4)
    return out
