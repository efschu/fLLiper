# SPDX-License-Identifier: Apache-2.0
"""One token a row of logits, where a draft may stand behind the row that was DRAWN from a distribution of its own.

THE RULE (Leviathan et al. 2023, Chen et al. 2023). A row's request asks for the distribution p (its logits, temperature, top-k, top-p, min-p). The draft x behind it was drawn from q. It is taken with the probability min(1, p(x) / q(x)),
and where it is not the row names a token out of max(p - q, 0), brought back to 1: every token t comes out with exactly p(t), and the draft stands with the probability sum(min(p, q)), which is the most any rule can give. A row
without such a draft names a token out of p, as :func:`row_sampler.draw` does.

p is read off :func:`row_sampler.facts` (the row's largest logit, its cut, the mass of every chunk), so there is one reading of the filters. q = softmax(sums / heat) without filters: whoever drew the draft had none. No
[rows, vocabulary] buffer is written; the row is cut into the same chunks, one thread block each:

  1-3  row_sampler.facts                    p
  4    _sums_max_kernel    [chunks x rows]  the largest sum of every chunk, -inf where no drawn draft stands behind the row
  5    _sums_mass_kernel   [chunks x rows]  the mass of every chunk of q
  6    _left_kernel        [chunks x rows]  what is left of p in every chunk: max(p - q, 0), or p
  7    _take_kernel        [rows]           the draft, or the chunk and then the token where the running mass passes u * total

Where next to nothing is left (p and q the same but for rounding) the draft stands: it would have been turned down by rounding alone."""
from __future__ import annotations

import torch

from flliper.kernels.ops.sampling import row_sampler as K

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover -- CPU images without triton
    _HAVE_TRITON = False

__all__ = ["LITTLE", "take"]

#: what is left of p, of 1, below which a draft is not turned down
LITTLE = 1e-6

if _HAVE_TRITON:
    from flliper.kernels.ops.sampling.row_sampler import _gaps

    @triton.jit
    def _sums_max_kernel(S, HEAT, AT, SM, V, NC, CHUNK: tl.constexpr):
        c = tl.program_id(0)
        r = tl.program_id(1)
        d = tl.load(AT + r)
        best = tl.full((), -float("inf"), tl.float32)
        if d >= 0:
            if tl.load(HEAT + d) > 0.0:
                off = c * CHUNK + tl.arange(0, CHUNK)
                best = tl.max(tl.load(S + d * V + off, mask=off < V, other=-float("inf")), axis=0)
        tl.store(SM + r * NC + c, best)

    @triton.jit
    def _sums_mass_kernel(S, HEAT, AT, SM, ST, SQ, V, NC, NCB: tl.constexpr, CHUNK: tl.constexpr):
        c = tl.program_id(0)
        r = tl.program_id(1)
        co = tl.arange(0, NCB)
        top = tl.max(tl.load(SM + r * NC + co, mask=co < NC, other=-float("inf")), axis=0)
        mass = tl.full((), 0.0, tl.float32)
        if top > -float("inf"):
            d = tl.load(AT + r)
            x = _gaps(S + d * V, c * CHUNK + tl.arange(0, CHUNK), V, top, 1.0 / tl.load(HEAT + d))
            mass = tl.sum(tl.exp(-x), axis=0)
        tl.store(SQ + r * NC + c, mass)
        if c == 0:
            tl.store(ST + r, top)

    @triton.jit
    def _left_kernel(L, TOP, CUT, TEMP, CS, S, HEAT, AT, ST, SQ, LEFT, V, ld, NC, NCB: tl.constexpr, CHUNK: tl.constexpr):
        c = tl.program_id(0)
        r = tl.program_id(1)
        co = tl.arange(0, NCB)
        off = c * CHUNK + tl.arange(0, CHUNK)
        x = _gaps(L + r.to(tl.int64) * ld, off, V, tl.load(TOP + r), 1.0 / tl.load(TEMP + r))
        p = tl.where(x <= tl.load(CUT + r), tl.exp(-x), 0.0) / tl.sum(tl.load(CS + r * NC + co, mask=co < NC, other=0.0), axis=0)
        st = tl.load(ST + r)
        if st > -float("inf"):
            d = tl.load(AT + r)
            y = _gaps(S + d * V, off, V, st, 1.0 / tl.load(HEAT + d))
            p = tl.maximum(p - tl.exp(-y) / tl.sum(tl.load(SQ + r * NC + co, mask=co < NC, other=0.0), axis=0), 0.0)
        tl.store(LEFT + r * NC + c, tl.sum(p, axis=0))

    @triton.jit
    def _take_kernel(L, TOP, CUT, TEMP, TOPK, CS, S, HEAT, AT, TOKEN, ST, SQ, LEFT, U, OUT, V, ld, NC, N, little, NCB: tl.constexpr, CHUNK: tl.constexpr):
        r = tl.program_id(0)
        co = tl.arange(0, NCB)
        row = L + r.to(tl.int64) * ld
        top = tl.load(TOP + r)
        cut = tl.load(CUT + r)
        inv_t = 1.0 / tl.load(TEMP + r)
        P = tl.sum(tl.load(CS + r * NC + co, mask=co < NC, other=0.0), axis=0)
        left = tl.load(LEFT + r * NC + co, mask=co < NC, other=0.0)
        total = tl.sum(left, axis=0)
        st = tl.load(ST + r)
        d = tl.load(AT + r)
        inv_q = tl.full((), 1.0, tl.float32)
        Q = tl.full((), 1.0, tl.float32)
        said = tl.full((), -1, tl.int64)
        if st > -float("inf"):
            inv_q = 1.0 / tl.load(HEAT + d)
            Q = tl.sum(tl.load(SQ + r * NC + co, mask=co < NC, other=0.0), axis=0)
            t = tl.load(TOKEN + r)
            x = (top - tl.load(row + t).to(tl.float32)) * inv_t
            p = tl.where(x <= cut, tl.exp(-x), 0.0) / P
            q = tl.exp((tl.load(S + d * V + t) - st) * inv_q) / Q
            if (tl.load(U + r) * q < p) | (total <= little):
                said = t
        if said < 0:
            goal = tl.where(tl.load(TOPK + r) == 1, 0.0, tl.load(U + N + r)) * total
            # the first chunk whose running mass passes the goal; rounding can leave the goal at the end: then the last chunk that has any
            first = tl.min(tl.where((tl.cumsum(left, axis=0) > goal) & (left > 0.0), co, NCB), axis=0)
            last = tl.max(tl.where(left > 0.0, co, 0), axis=0)
            c = tl.where(first < NCB, first, last)
            goal = goal - tl.sum(tl.where(co < c, left, 0.0), axis=0)
            vo = tl.arange(0, CHUNK)
            x = _gaps(row, c * CHUNK + vo, V, top, inv_t)
            w = tl.where(x <= cut, tl.exp(-x), 0.0) / P
            if st > -float("inf"):
                w = tl.maximum(w - tl.exp(-_gaps(S + d * V, c * CHUNK + vo, V, st, inv_q)) / Q, 0.0)
            first = tl.min(tl.where((tl.cumsum(w, axis=0) > goal) & (w > 0.0), vo, CHUNK), axis=0)
            last = tl.max(tl.where(w > 0.0, vo, 0), axis=0)
            said = (c * CHUNK + tl.where(first < CHUNK, first, last)).to(tl.int64)
        tl.store(OUT + r, said)


@torch.no_grad()
def take(logits: torch.Tensor, temperatures: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor, min_ps: torch.Tensor, uniforms: torch.Tensor, at: torch.Tensor, token: torch.Tensor, sums: torch.Tensor,
         heats: torch.Tensor) -> torch.Tensor:
    """int64 [rows]: one token of every row of ``logits`` [rows, V], whose request's parameters stand in a value a row (as in :func:`row_sampler.draw`). ``at`` int64 [rows]: the draft behind the row, by its number, -1 = none;
    ``token`` int64 [rows]: that draft; ``sums`` fp32 [drafts, V] and ``heats`` fp32 [drafts]: it was drawn from softmax(sums / heat), or with 0 it was not drawn (and the row takes no notice of it). ``uniforms`` fp32
    [2 rows] in [0, 1): one to take the draft, one to draw another token. Launches only, no host decision: legal in a recording."""
    top, cut, mass, temp, topk = K.facts(logits, temperatures, top_ks, top_ps, min_ps)
    rows, v = int(logits.shape[0]), int(logits.shape[1])
    if (at.dtype, token.dtype, sums.dtype, heats.dtype) != (torch.int64, torch.int64, torch.float32, torch.float32) or tuple(at.shape) != (rows,) or tuple(token.shape) != (rows,) or sums.dim() != 2 or int(sums.shape[1]) != v or not (
            sums.is_contiguous() and at.is_contiguous() and token.is_contiguous() and heats.is_contiguous()):
        raise ValueError(f"row_taker: {rows} rows of {v}, drafts {tuple(at.shape)} {at.dtype} / {tuple(token.shape)} {token.dtype} of sums {tuple(sums.shape)} {sums.dtype} with {tuple(heats.shape)} {heats.dtype}")
    nc, ld, ncb = K.chunks(v), int(logits.stride(0)) if rows > 1 else v, triton.next_power_of_2(K.chunks(v))
    u = K._f32(uniforms, 2 * rows)
    part, st, out = torch.empty((3, rows, nc), dtype=torch.float32, device=logits.device), torch.empty(rows, dtype=torch.float32, device=logits.device), torch.empty(rows, dtype=torch.int64, device=logits.device)
    _sums_max_kernel[(nc, rows)](sums, heats, at, part[0], v, nc, CHUNK=K.CHUNK, num_warps=4)
    _sums_mass_kernel[(nc, rows)](sums, heats, at, part[0], st, part[1], v, nc, NCB=ncb, CHUNK=K.CHUNK, num_warps=4)
    _left_kernel[(nc, rows)](logits, top, cut, temp, mass, sums, heats, at, st, part[1], part[2], v, ld, nc, NCB=ncb, CHUNK=K.CHUNK, num_warps=4)
    _take_kernel[(rows,)](logits, top, cut, temp, topk, mass, sums, heats, at, token, st, part[1], part[2], u, out, v, ld, nc, rows, LITTLE, NCB=ncb, CHUNK=K.CHUNK, num_warps=4)
    return out
