# SPDX-License-Identifier: Apache-2.0
"""formhp_v100_route -- the routing / activation / combine steps of the SORT-BASED V100 expert forms in a FIXED, SMALL number of kernel starts
(formhp-v100-launches-1107).

Why. A start in the captured decode graph costs ~7.4 us on the V100 (another seat's measurement), whatever it computes. The forms that sort the
(token, expert) lanes by expert and hand them to a grouped GEMM (NVFP4 grouped, FP8 / MXFP4 over the 1Cat TurboMind dense stage, int4 over vLLM's
moe_wna16, GGUF lanes) spent most of their layer in torch glue: ``index_select / where / sort / searchsorted / to / index_select / scatter / float /
mul / sum / copy_`` and a 6-op SwiGLU chain -- 20..45 starts per layer around the 2 kernels that do the arithmetic. This module is that glue as 1..2 Triton
starts per step with the same semantics (static shapes, no host sync, capturable; built for decode: R = T * top_k <= ``ROUTE_MAX_LANES`` lanes):

  route_sort    ids[R] (global expert ids) + g2l[n_experts] -> sidx (lane at sorted position), inv (sorted position of each lane), offs[cap + 1]
                (first sorted position of each local expert; offs[cap] = number of lanes on THIS card). Stable (lane order kept inside an expert).
                ONE program: a bitonic sort of ``key * RP + lane`` plus a binary search for the offsets (the barrier orders the scratch).
  route_blocks  the same plus vLLM's moe_wna16 block layout (every expert's lanes padded to ``bm``) and the lane weights with foreign lanes at 0.
  gather_rows   xs[i] = fp16(h[sidx[i] // top_k]) for the lanes on this card (zeros beyond): the activation cast and the sorted gather in one start.
  swiglu        inter[r] = fp16(silu(fp32 gate) * fp32 up) for r < nvalid; zeros beyond (fused [R, 2I] or two separate inputs).
  combine_*     out[t] = sum_j w[t, j] * y[row of lane (t, j)] in fp32, fixed order, foreign lanes add exactly 0 (sorted rows or lane rows).
  lanes         GGUF decode: local expert id (clamped to slot 0) and the lane weight (0 for a foreign lane) per (token, j).

Not adopted, with reason: vLLM ``moe_align_block_size`` (a CUDA op of the 1Cat build: its expert_map flags do not carry the dead-lane semantics --
id -1 = expert not on this card -- and it leaves the sort + gather + combine as separate torch ops; it stays the reference of the int4 route test);
``tl.histogram`` (power-of-two bin count and no stable order: the sort carries the lane index in the key instead).

STANDALONE: torch + triton only (loaded by file path from the V100 expert modules, which run without flliper).
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

MARK = "FORMHP-V100-ROUTE"
#: MEASURED us per layer of the expert pass on a V100 (07.11. 14:52, v100_formats_gpu_test --stages launches), route kernels vs the torch chain, per bucket.
#: Only int4 was measured; the other forms print "-" until their own window.
MEASURED_US = {"int4-wna16": {"route": {1: 116.0, 6: 339.0, 48: 1323.0}, "chain": {1: 294.0, 6: 520.0, 48: 1580.0}}}
MEASURED_SRC = "V100 07.11. 14:52 v100_formats_gpu_test --stages launches"
#: top-k the lane cap is sized for: the widest router we carry (Qwen3.8-Flash-Next 10, DeepSeek-style 8); the cap below holds a FULL decode bucket of that
ROUTE_TOPK_MAX = 16


def _decode_rows_cap() -> int:
    """formhp_rows.DOOR_ADAPTER_MAX_ROWS -- the ONE row cap (formhp-v100bs32-1109), the tree's one ``formhp_rows`` (the normal import; einecode S2)."""
    from flliper.srt import formhp_rows

    return int(formhp_rows.DOOR_ADAPTER_MAX_ROWS)


#: longest lane list one routing program sorts: a FULL decode bucket, rows cap x top-k max = 256 x 16 = 4096 lanes (T = 64 rows x top-10 = 640 -> RP 1024 was the
#: cap before formhp-v100bs32-1109; a 256-row bucket of top-10 = 2560 lanes -> RP 4096 now stays in the route kernels, not in the torch chain). Longer lists
#: (prefill slabs) keep the torch chain, named once (``say_chain``).
ROUTE_MAX_LANES = 1 << (_decode_rows_cap() * ROUTE_TOPK_MAX - 1).bit_length()
#: most local expert slots the offsets vector covers (+ the dead bucket)
ROUTE_MAX_CAP = 1023


def usable(dev) -> bool:
    """Runnable: a CUDA device, or the Triton interpreter (the CPU tests); a plain CPU tensor cannot be handed to a compiled kernel. There is no off
    switch: the torch chain is only the AUTOMATIC fallback (more than ROUTE_MAX_LANES lanes, a failed ``verify``), always named."""
    return getattr(dev, "type", "cuda") == "cuda" or os.environ.get("TRITON_INTERPRET") == "1"


def say_chain(owner, lanes: int, cap: int) -> None:
    """Name ONCE per form that this call takes the previous torch chain (more lanes than one routing program sorts: a prefill slab)."""
    if getattr(owner, "_route_chain_said", False):
        return
    owner._route_chain_said = True
    lg = getattr(owner, "log", None)
    if lg is not None:
        lg(f"{MARK} torch chain for a call of {lanes} lanes / {cap} slots (more than {ROUTE_MAX_LANES} lanes or {ROUTE_MAX_CAP} slots: a prefill slab; "
           f"the decode buckets take the route kernels)")


def measured_us(form: str, variant: str, rows: int) -> Optional[float]:
    return MEASURED_US.get(form, {}).get(variant, {}).get(int(rows))


def pow2(n: int, lo: int = 16) -> int:
    return max(lo, 1 << max(0, int(n) - 1).bit_length())


def fits(lanes: int, cap: int) -> bool:
    return 1 <= int(lanes) <= ROUTE_MAX_LANES and 1 <= int(cap) <= ROUTE_MAX_CAP


# ------------------------------------------------------------------------------------------------------------------------------------
# routing
# ------------------------------------------------------------------------------------------------------------------------------------
@triton.jit
def _sorted_lanes(ids_ptr, g2l_ptr, w_ptr, weff_ptr, skey_ptr, sidx_ptr, inv_ptr, R, CAP, NE, RP: tl.constexpr, HAS_W: tl.constexpr):
    """One program. Writes sidx[p] (lane at sorted position p, p < R), inv[lane] (its position), skey[p] (sorted key: local expert, CAP = foreign lane,
    CAP + 1 = padding); with HAS_W also weff[lane] = w[lane] (0 for a foreign lane). Stable: the lane index is part of the sorted word."""
    lane = tl.arange(0, RP)
    inb = lane < R
    gid = tl.load(ids_ptr + lane, mask=inb, other=0).to(tl.int32)
    okid = inb & (gid >= 0) & (gid < NE)  # an id outside the expert table is a foreign lane, never an out-of-range read of g2l
    loc = tl.load(g2l_ptr + gid, mask=okid, other=-1).to(tl.int32)
    valid = okid & (loc >= 0) & (loc < CAP)
    key = tl.where(valid, loc, tl.where(inb, CAP, CAP + 1))
    srt = tl.sort(key * RP + lane)
    sk = srt // RP
    sl = srt - sk * RP
    pos = tl.arange(0, RP)
    tl.store(skey_ptr + pos, sk)
    tl.store(sidx_ptr + pos, sl, mask=pos < R)
    tl.store(inv_ptr + sl, pos, mask=pos < R)  # every lane < R sorts into the first R positions (padding keys are the largest)
    if HAS_W:
        wv = tl.load(w_ptr + lane, mask=valid, other=0.0).to(tl.float32)
        tl.store(weff_ptr + lane, wv, mask=inb)
    tl.debug_barrier()


@triton.jit
def _lower_bound(skey_ptr, e, RP: tl.constexpr, STEPS: tl.constexpr):
    """First sorted position whose key is >= e, for a vector of e (binary search over the RP stored keys)."""
    lo = tl.zeros_like(e)
    hi = tl.full(e.shape, RP, tl.int32)
    for _ in tl.static_range(STEPS):
        act = lo < hi
        mid = (lo + hi) // 2
        v = tl.load(skey_ptr + mid, mask=act, other=0)
        lt = v < e
        lo = tl.where(act & lt, mid + 1, lo)
        hi = tl.where(act & (v >= e), mid, hi)
    return lo


@triton.jit
def _route_sort_kernel(ids_ptr, g2l_ptr, skey_ptr, sidx_ptr, inv_ptr, offs_ptr, R, CAP, NE, RP: tl.constexpr, CP: tl.constexpr, STEPS: tl.constexpr):
    _sorted_lanes(ids_ptr, g2l_ptr, ids_ptr, ids_ptr, skey_ptr, sidx_ptr, inv_ptr, R, CAP, NE, RP, False)
    e = tl.arange(0, CP)
    tl.store(offs_ptr + e, _lower_bound(skey_ptr, e, RP, STEPS), mask=e <= CAP)


@triton.jit
def _route_blocks_kernel(ids_ptr, g2l_ptr, w_ptr, weff_ptr, skey_ptr, sidx_ptr, inv_ptr, offs_ptr, pend_ptr, sorted_ids_ptr, eid_ptr, ntpp_ptr,
                         R, CAP, NE, MAXPAD, NBLK, BM: tl.constexpr, RP: tl.constexpr, CP: tl.constexpr, STEPS: tl.constexpr,
                         ESTEPS: tl.constexpr, FB: tl.constexpr, BB: tl.constexpr):
    """route_sort + the lane weights + vLLM's moe_wna16 block layout: ``sorted_ids[MAXPAD]`` (the lanes of every expert, each expert padded to a
    multiple of BM with the sentinel R), ``eid[NBLK]`` (expert of each BM-block, -1 = unused), ``ntpp[1]`` (padded lanes in use)."""
    _sorted_lanes(ids_ptr, g2l_ptr, w_ptr, weff_ptr, skey_ptr, sidx_ptr, inv_ptr, R, CAP, NE, RP, True)
    e = tl.arange(0, CP)
    off = _lower_bound(skey_ptr, e, RP, STEPS)
    tl.store(offs_ptr + e, off, mask=e <= CAP)
    cnt = tl.where(e < CAP, _lower_bound(skey_ptr, e + 1, RP, STEPS) - off, 0)
    pc = ((cnt + BM - 1) // BM) * BM
    pend = tl.cumsum(pc, axis=0)
    tl.store(pend_ptr + e, pend, mask=e < CAP)
    total = tl.sum(pc, axis=0)
    tl.store(ntpp_ptr, total)
    for f0 in range(0, MAXPAD, FB):  # sentinel fill of the whole padded list
        f = f0 + tl.arange(0, FB)
        tl.store(sorted_ids_ptr + f, tl.full((FB,), R, tl.int32), mask=f < MAXPAD)
    tl.debug_barrier()
    # the live lanes: position = padded start of the expert + rank inside it
    pos = tl.arange(0, RP)
    sk = tl.load(skey_ptr + pos, mask=pos < R, other=CAP)
    sl = tl.load(sidx_ptr + pos, mask=pos < R, other=0)
    live = (pos < R) & (sk < CAP)
    ks = tl.where(live, sk, 0)
    first = tl.load(offs_ptr + ks, mask=live, other=0)
    padded_end = tl.load(pend_ptr + ks, mask=live, other=0)
    padded_cnt = ((tl.load(offs_ptr + ks + 1, mask=live, other=0) - first + BM - 1) // BM) * BM
    tl.store(sorted_ids_ptr + (padded_end - padded_cnt) + (pos - first), sl, mask=live)
    # expert of each block = the first expert whose padded end is beyond the block start; -1 past the last padded lane
    for b0 in range(0, NBLK, BB):
        b = b0 + tl.arange(0, BB)
        bs = b * BM
        lo = tl.zeros_like(b)
        hi = tl.full(b.shape, CAP, tl.int32)
        for _ in tl.static_range(ESTEPS):
            act = lo < hi
            mid = (lo + hi) // 2
            pe = tl.load(pend_ptr + mid, mask=act, other=0)
            gt = pe > bs
            hi = tl.where(act & gt, mid, hi)
            lo = tl.where(act & (pe <= bs), mid + 1, lo)
        tl.store(eid_ptr + b, tl.where(bs < total, lo, -1), mask=b < NBLK)


class RouteWork:
    """Scratch of the routing kernels for lists of up to ``lanes`` lanes and ``cap`` local slots (one per form; layers run one after the other)."""

    def __init__(self, lanes: int, cap: int, dev):
        self.lanes, self.cap = int(lanes), int(cap)
        rp, cp = pow2(lanes), pow2(cap + 1)
        self.skey = torch.zeros(rp, dtype=torch.int32, device=dev)
        self.sidx = torch.zeros(rp, dtype=torch.int32, device=dev)
        self.inv = torch.zeros(rp, dtype=torch.int32, device=dev)
        self.offs = torch.zeros(cp, dtype=torch.int32, device=dev)
        self.pend = torch.zeros(cp, dtype=torch.int32, device=dev)
        self.weff = torch.zeros(rp, dtype=torch.float32, device=dev)


def _check(R: int, cap: int, wk: RouteWork) -> Tuple[int, int]:
    rp, cp = pow2(R), pow2(cap + 1)
    if not fits(R, cap) or rp > wk.skey.numel() or cp > wk.offs.numel():
        raise ValueError(f"route: {R} lanes / {cap} slots outside the work object ({wk.skey.numel()} / {wk.offs.numel() - 1})")
    return rp, cp


def route_sort(ids: torch.Tensor, g2l_row: torch.Tensor, cap: int, wk: RouteWork) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> (sidx[R], inv[R], offs[cap + 1]) int32 views of ``wk``; ONE start. ``ids`` = the flat global expert ids of the R lanes (contiguous)."""
    R = int(ids.numel())
    rp, cp = _check(R, cap, wk)
    _route_sort_kernel[(1,)](ids, g2l_row, wk.skey, wk.sidx, wk.inv, wk.offs, R, int(cap), int(g2l_row.numel()), RP=rp, CP=cp, STEPS=rp.bit_length())
    return wk.sidx[:R], wk.inv[:R], wk.offs[:cap + 1]


def block_dims(R: int, cap: int, bm: int) -> Tuple[int, int]:
    """(MAXPAD, NBLK) of vLLM's padded layout: every expert's lanes padded to ``bm``, at most R + cap * (bm - 1) lanes in all."""
    maxpad = ((R + cap * (bm - 1) + bm - 1) // bm) * bm
    return maxpad, maxpad // bm


def route_blocks(ids: torch.Tensor, w: torch.Tensor, g2l_row: torch.Tensor, cap: int, bm: int, wk: RouteWork, dev=None):
    """-> (sorted_ids[MAXPAD] int32, expert id per block[NBLK] int32, num_tokens_post_pad[1] int32, weff[R] fp32). ``w`` = the flat lane weights.
    The three arrays are fresh (their shape depends on R / cap / bm); the scratch is ``wk``'s. ONE start (+ the allocations)."""
    R = int(ids.numel())
    rp, cp = _check(R, cap, wk)
    dev = dev or ids.device
    maxpad, nblk = block_dims(R, cap, bm)
    sorted_ids = torch.empty(maxpad, dtype=torch.int32, device=dev)
    eid = torch.empty(nblk, dtype=torch.int32, device=dev)
    ntpp = torch.empty(1, dtype=torch.int32, device=dev)
    _route_blocks_kernel[(1,)](ids, g2l_row, w, wk.weff, wk.skey, wk.sidx, wk.inv, wk.offs, wk.pend, sorted_ids, eid, ntpp, R, int(cap), int(g2l_row.numel()), maxpad, nblk,
                               BM=int(bm), RP=rp, CP=cp, STEPS=rp.bit_length(), ESTEPS=pow2(cap + 1).bit_length(), FB=1024, BB=128)
    return sorted_ids, eid, ntpp, wk.weff[:R]


# ------------------------------------------------------------------------------------------------------------------------------------
# gather / activation / combine
# ------------------------------------------------------------------------------------------------------------------------------------
@triton.jit
def _gather_rows_kernel(h_ptr, sidx_ptr, nv_ptr, xs_ptr, K: tl.constexpr, HH, HB: tl.constexpr, LIVE_ONLY: tl.constexpr):
    i = tl.program_id(0)
    col = tl.program_id(1) * HB + tl.arange(0, HB)
    live = i < tl.load(nv_ptr)
    if LIVE_ONLY:
        if not live:   # nemochonk-1220 (v10): a lane beyond this card's lanes reads and writes nothing (its row is never read)
            return
    src = tl.load(sidx_ptr + i, mask=live, other=0) // K
    row = tl.load(h_ptr + src.to(tl.int64) * HH + col, mask=(col < HH) & live, other=0.0)
    tl.store(xs_ptr + i.to(tl.int64) * HH + col, row.to(tl.float16), mask=col < HH)


def gather_rows(h: torch.Tensor, sidx: torch.Tensor, nvalid: torch.Tensor, top_k: int, out: Optional[torch.Tensor] = None,
                live_only: bool = False) -> torch.Tensor:
    """xs[i] = fp16(h[sidx[i] // top_k]) for i < nvalid (the lanes on this card), 0 beyond. ``nvalid`` = a device scalar (offs[cap:]).
    ``live_only`` (nemochonk-1220 v10, the prefill capture of a slab wider than one routing program): rows >= nvalid are NOT written -- whoever reads
    ``xs`` reads the card's lanes only (the stages: the groups' rows; nothing else)."""
    h = h if h.is_contiguous() else h.contiguous()   # the kernel indexes rows by HH
    R, HH = int(sidx.numel()), int(h.shape[1])
    xs = out if out is not None else torch.empty(R, HH, dtype=torch.float16, device=h.device)
    HB = min(4096, pow2(HH))
    _gather_rows_kernel[(R, triton.cdiv(HH, HB))](h, sidx, nvalid, xs, K=int(top_k), HH=HH, HB=HB, LIVE_ONLY=bool(live_only))
    return xs


@triton.jit
def _swiglu_kernel(gate_ptr, up_ptr, inter_ptr, nv_ptr, R, NV_FIXED, STRIDE: tl.constexpr, UPOFF: tl.constexpr, NI: tl.constexpr,
                   USE_NV: tl.constexpr, RB: tl.constexpr, CB: tl.constexpr, LIVE_ONLY: tl.constexpr, lim=0.0, LIMITED: tl.constexpr = False):
    r = tl.program_id(0) * RB + tl.arange(0, RB)[:, None]
    col = tl.program_id(1) * CB + tl.arange(0, CB)[None, :]
    if USE_NV:
        nvalid = tl.load(nv_ptr)
    else:
        nvalid = NV_FIXED
    if LIVE_ONLY:
        if tl.program_id(0) * RB >= nvalid:   # nemochonk-1220 (v10): a block of dead rows computes and writes nothing
            return
    mk = (r < nvalid) & (col < NI)
    gt = tl.load(gate_ptr + r.to(tl.int64) * STRIDE + col, mask=mk, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + r.to(tl.int64) * STRIDE + UPOFF + col, mask=mk, other=0.0).to(tl.float32)
    if LIMITED:   # (a NaN is beyond nothing: it stays one)
        gt = tl.where(gt > lim, lim, gt)
        up = tl.where(up > lim, lim, tl.where(up < -lim, -lim, up))
    a = gt / (1.0 + tl.exp(-gt)) * up
    if LIVE_ONLY:
        tl.store(inter_ptr + r.to(tl.int64) * NI + col, a.to(tl.float16), mask=mk)
    else:
        tl.store(inter_ptr + r.to(tl.int64) * NI + col, a.to(tl.float16), mask=(r < R) & (col < NI))


def swiglu(gu: torch.Tensor, nvalid: Optional[torch.Tensor], I: int, up: Optional[torch.Tensor] = None, out: Optional[torch.Tensor] = None,
           n_fixed: Optional[int] = None, live_only: bool = False, limit: float = 0.0) -> torch.Tensor:
    """inter[r] = fp16(silu(fp32 gate[r]) * fp32 up[r]) for r < nvalid, zeros beyond. ``gu`` = [R, 2I] gate | up (``up`` None), or the gate [R, I] with
    ``up`` [R, I]. ``nvalid`` = a device scalar, or None with ``n_fixed`` (every row live). ``live_only`` (nemochonk-1220 v10): rows >= nvalid are
    neither computed nor written (the second stage reads the groups' rows only). ``limit`` > 0 = the model's activation limit: silu(min(gate, limit)) * clip(up, -limit, limit)."""
    R = int(gu.shape[0])
    inter = out if out is not None else torch.empty(R, I, dtype=torch.float16, device=gu.device)
    fused = up is None
    RB, CB = 16, min(128, pow2(I))
    _swiglu_kernel[(triton.cdiv(R, RB), triton.cdiv(I, CB))](gu, gu if fused else up, inter, nvalid if nvalid is not None else gu, R,
                                                           R if n_fixed is None else int(n_fixed), STRIDE=2 * I if fused else I,
                                                           UPOFF=I if fused else 0, NI=I, USE_NV=nvalid is not None, RB=RB, CB=CB,
                                                           LIVE_ONLY=bool(live_only), lim=float(limit), LIMITED=float(limit) > 0.0)
    return inter


@triton.jit
def _combine_sorted_kernel(y_ptr, inv_ptr, ws_ptr, nv_ptr, out_ptr, KK: tl.constexpr, HH, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mk = col < HH
    nvalid = tl.load(nv_ptr)
    acc = tl.zeros((BLOCK,), tl.float32)
    for j in tl.static_range(KK):
        r = tl.load(inv_ptr + t * KK + j)
        wv = tl.load(ws_ptr + t * KK + j).to(tl.float32)
        ok = r < nvalid
        v = tl.load(y_ptr + r.to(tl.int64) * HH + col, mask=mk & ok, other=0.0).to(tl.float32)
        acc += tl.where(ok, wv, 0.0) * v
    tl.store(out_ptr + t * HH + col, acc, mask=mk)


def combine_sorted(y: torch.Tensor, inv: torch.Tensor, ws: torch.Tensor, nvalid: torch.Tensor, out: torch.Tensor, top_k: int) -> torch.Tensor:
    """out[t] = sum_j ws[t, j] * y[inv[t * K + j]] (fp32, j in order) over the lanes on this card (inv < nvalid); a foreign lane adds exactly 0."""
    S, HH = int(out.shape[0]), int(out.shape[1])
    _combine_sorted_kernel[(S, triton.cdiv(HH, 512))](y, inv, ws, nvalid, out, KK=int(top_k), HH=HH, BLOCK=512)
    return out


@triton.jit
def _combine_lanes_kernel(y_ptr, weff_ptr, out_ptr, KK: tl.constexpr, HH, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mk = col < HH
    acc = tl.zeros((BLOCK,), tl.float32)
    for j in tl.static_range(KK):
        wv = tl.load(weff_ptr + t * KK + j + col * 0, mask=mk, other=0.0).to(tl.float32)  # the lane weight, broadcast over the columns
        v = tl.load(y_ptr + (t * KK + j).to(tl.int64) * HH + col, mask=mk & (wv != 0.0), other=0.0).to(tl.float32)  # a dead lane's row is never read
        acc += wv * v
    tl.store(out_ptr + t * HH + col, acc, mask=mk)


def combine_lanes(y: torch.Tensor, weff: torch.Tensor, out: torch.Tensor, top_k: int) -> torch.Tensor:
    """out[t] = sum_j weff[t * K + j] * y[t * K + j] (fp32, j in order); weff 0 = a foreign lane (its row is not read)."""
    S, HH = int(out.shape[0]), int(out.shape[1])
    _combine_lanes_kernel[(S, triton.cdiv(HH, 512))](y, weff, out, KK=int(top_k), HH=HH, BLOCK=512)
    return out


@triton.jit
def _lanes_kernel(ids_ptr, w_ptr, g2l_ptr, lid_ptr, weff_ptr, R, NE, RB: tl.constexpr):
    i = tl.program_id(0) * RB + tl.arange(0, RB)
    m = i < R
    gid = tl.load(ids_ptr + i, mask=m, other=0).to(tl.int32)
    okid = m & (gid >= 0) & (gid < NE)  # an id outside the expert table is a foreign lane
    loc = tl.load(g2l_ptr + gid, mask=okid, other=-1).to(tl.int32)
    ok = loc >= 0
    wv = tl.load(w_ptr + i, mask=m, other=0.0).to(tl.float32)
    tl.store(lid_ptr + i, tl.where(ok, loc, 0), mask=m)
    tl.store(weff_ptr + i, tl.where(ok, wv, 0.0), mask=m)


def lanes(ids: torch.Tensor, w: torch.Tensor, g2l_row: torch.Tensor, lid: Optional[torch.Tensor] = None,
          weff: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """-> (lid int32 [T, K] local slot, 0 for a foreign lane; weff fp32 [T, K], 0 for a foreign lane); ONE start. ``ids`` / ``w`` contiguous [T, K]."""
    R = int(ids.numel())
    lid = lid if lid is not None else torch.empty(ids.shape, dtype=torch.int32, device=ids.device)
    weff = weff if weff is not None else torch.empty(ids.shape, dtype=torch.float32, device=ids.device)
    _lanes_kernel[(triton.cdiv(R, 256),)](ids, w, g2l_row, lid, weff, R, int(g2l_row.numel()), RB=256)
    return lid, weff


# ------------------------------------------------------------------------------------------------------------------------------------
# load-time check on the device (the kernels above are compared with the torch chains they replace, ONCE per device and process)
# ------------------------------------------------------------------------------------------------------------------------------------
_VERIFIED: dict = {}


def _ref_route(ids, g2l, cap):
    il = ids.long()
    local = torch.where(il >= 0, g2l.index_select(0, il.clamp(min=0)), -1)  # v100-g2l-neg-1109: id < 0 = foreign (as the kernels), never g2l[-1]
    key = torch.where(local >= 0, local.long(), torch.full_like(local.long(), cap))
    skey, sidx = torch.sort(key, stable=True)
    offs = torch.searchsorted(skey, torch.arange(cap + 1, device=ids.device)).to(torch.int32)
    return sidx.to(torch.int32), skey, offs


def _ref_blocks(ids, g2l, cap, bm):
    R = int(ids.numel())
    dev = ids.device
    sidx, skey, offs = _ref_route(ids, g2l, cap)
    counts = offs[1:cap + 1] - offs[:cap]
    pc = ((counts + bm - 1) // bm) * bm
    pend = torch.cumsum(pc, 0)
    maxpad, nblk = block_dims(R, cap, bm)
    rank = torch.arange(R, device=dev) - offs.long()[skey.clamp(max=cap)]
    live = skey < cap
    pos = torch.where(live, (pend - pc)[skey.clamp(max=cap - 1)] + rank, torch.full_like(rank, maxpad))
    sorted_ids = torch.full((maxpad + 1,), R, dtype=torch.int32, device=dev)
    sorted_ids[pos] = sidx
    bstart = torch.arange(nblk, device=dev) * bm
    eid = torch.searchsorted(pend, bstart, right=True)
    eid = torch.where(bstart < pend[-1], eid.to(torch.int32), torch.full_like(eid, -1, dtype=torch.int32))
    return sorted_ids[:maxpad], eid, pend[-1:].to(torch.int32)


def _sync(dev) -> None:
    if getattr(dev, "type", "cpu") == "cuda":
        torch.cuda.synchronize(dev)


def _swiglu_bounds(gate: torch.Tensor, up: torch.Tensor, limit: float) -> bool:
    """The SwiGLU with the limit against silu(min(gate, limit)) * clip(up, -limit, limit) in fp32, ``gate`` and ``up`` (randn) stretched to some four times the limit: with the two as inputs of their own and as one (two kernels), and
    True only if values beyond it were among them."""
    R, I = int(gate.shape[0]), int(gate.shape[1])
    a, b = (gate.float() * limit).half().contiguous(), (up.float() * limit).half().contiguous()
    want = torch.nn.functional.silu(a.float().clamp(max=limit)) * b.float().clamp(-limit, limit)
    beyond = bool((a > 2 * limit).any()) and bool((b > 2 * limit).any()) and bool((b < -2 * limit).any())
    same = lambda got: float((got.float() - want).abs().max()) <= 2e-3 * float(want.abs().max())  # noqa: E731
    return beyond and same(swiglu(a, None, I, up=b, n_fixed=R, limit=limit)) and same(swiglu(torch.cat([a, b], 1), None, I, n_fixed=R, limit=limit))


def verify(dev, log=None, limit: float = 0.0) -> Optional[str]:
    """None when the kernels equal the INDEPENDENT torch references on this device (torch sort / searchsorted / index_select / explicit weighted sums and
    the fp32 SwiGLU: a different implementation, not a second run of the same code; the stage GEMMs and the form-level fp32 reference-from-checkpoint
    run in v100_formats_gpu_test.py --stages ref, the per-form load-time reference needs the dequantised experts of three formats and is NOT built here)
    on this device (a 640-lane / 300-slot list: sort + offsets + inverse, both block layouts, gather,
    SwiGLU, both combines), else the reason. Cached per device; an exception (a Triton lowering this card does not support) is a reason too.
    ``limit`` > 0 = the model bounds gate and up before the SwiGLU: that is a kernel of its own, checked as the recorded round calls it (two inputs, every row) with values far beyond the limit."""
    key = str(dev) if not float(limit) > 0.0 else f"{dev} limit={float(limit):g}"
    if key in _VERIFIED:
        return _VERIFIED[key]
    why: Optional[str] = None
    try:
        g = torch.Generator().manual_seed(1234)
        n_exp, cap, S, K, HH, I = 512, 300, 64, 10, 96, 40
        R = S * K
        ids = torch.randint(0, n_exp, (R,), generator=g, dtype=torch.int32).to(dev)
        g2l = torch.full((n_exp,), -1, dtype=torch.int32)
        g2l[torch.randperm(n_exp, generator=g)[:cap]] = torch.arange(cap, dtype=torch.int32)
        g2l = g2l.to(dev)
        w = (torch.rand(R, generator=g) + 0.1).to(dev)
        wk = RouteWork(ROUTE_MAX_LANES, 512, dev)
        sidx, inv, offs = route_sort(ids, g2l, cap, wk)
        rs, rkey, ro = _ref_route(ids, g2l, cap)
        nv = int(ro[cap])
        if not torch.equal(offs, ro):
            why = "route_sort offsets differ from sort + searchsorted"
        elif not torch.equal(sidx[:nv], rs[:nv]):
            why = "route_sort order differs from the stable torch sort"
        elif not torch.equal(inv[sidx.long()], torch.arange(R, dtype=torch.int32, device=dev)):
            why = "route_sort inverse is not the inverse"
        if why is None:
            # formhp-v100bs32-1109: a FULL 256-row decode bucket (2560 lanes -> RP 4096) whose last 24 rows are PADDING (ids -1: the host's mask of a bs that replays a
            # larger bucket) -- a padded lane is foreign (key CAP), never a read of g2l[-1]; same order / offsets as the stable torch sort
            ids2 = torch.randint(0, n_exp, (256 * K,), generator=g, dtype=torch.int32)
            ids2[-24 * K:] = -1
            ids2 = ids2.to(dev)
            sidx2, _inv2, offs2 = route_sort(ids2, g2l, cap, RouteWork(ROUTE_MAX_LANES, 512, dev))   # its own scratch: ``wk`` still holds the lists the checks below read
            loc2 = torch.where(ids2 >= 0, g2l.index_select(0, ids2.clamp(min=0).long()), torch.full_like(ids2, -1))
            skey2, rs2 = torch.sort(torch.where(loc2 >= 0, loc2.long(), torch.full_like(loc2.long(), cap)), stable=True)
            ro2 = torch.searchsorted(skey2, torch.arange(cap + 1, device=dev)).to(torch.int32)
            if not (torch.equal(offs2, ro2) and torch.equal(sidx2, rs2.to(torch.int32))):
                why = "route_sort of a 2560-lane bucket with padded rows (ids -1) differs from the stable torch sort"
        if why is None:
            for bm, lanes_, cap_ in ((8, 60, 24), (16, 160, 40)):
                sub = ids[:lanes_].contiguous()
                g2 = g2l.clone()
                g2[g2 >= cap_] = -1
                got = route_blocks(sub, w[:lanes_].contiguous(), g2, cap_, bm, wk, dev)
                ref = _ref_blocks(sub, g2, cap_, bm)
                if not (torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1]) and torch.equal(got[2], ref[2])):
                    why = f"route_blocks (bm={bm}) differs from vLLM's padded layout"
                    break
        if why is None:
            h = torch.randn(S, HH, generator=g).bfloat16().to(dev)
            xs = gather_rows(h, sidx, offs[cap:], K)
            ref = h.to(torch.float16).index_select(0, (sidx.long() // K))
            if not (torch.equal(xs[:nv], ref[:nv]) and bool((xs[nv:] == 0).all())):
                why = "gather_rows differs from index_select"
        if why is None:
            gu = torch.randn(R, 2 * I, generator=g).half().to(dev)
            inter = swiglu(gu, offs[cap:], I)
            chain = (torch.nn.functional.silu(gu[:, :I].float()) * gu[:, I:].float()).to(torch.float16)
            if float((inter[:nv].float() - chain[:nv].float()).abs().max()) > 2e-3 * float(chain[:nv].float().abs().max()) + 1e-6 or not bool((inter[nv:] == 0).all()):
                why = "swiglu differs from the fp32 chain"
            elif float(limit) > 0.0 and not _swiglu_bounds(gu[:, :I], gu[:, I:], float(limit)):
                why = f"swiglu with the activation limit {float(limit):g} differs from the fp32 chain"
            else:
                y = torch.randn(R, HH, generator=g).half().to(dev)
                ws = (torch.rand(S, K, generator=g) + 0.1).to(dev)
                out = torch.empty(S, HH, device=dev)
                combine_sorted(y, inv, ws, offs[cap:], out, K)
                local = g2l.index_select(0, ids.long()).view(S, K)
                yl = y.float().index_select(0, inv.long()).view(S, K, HH)
                ref = (torch.where((inv.view(S, K) < nv)[..., None], yl, torch.zeros((), device=dev)) * ws[..., None]).sum(1)
                weff = torch.where(local >= 0, ws, torch.zeros((), device=dev))
                out2 = torch.empty(S, HH, device=dev)
                combine_lanes(y, weff.reshape(-1).contiguous(), out2, K)
                ref2 = (y.float().view(S, K, HH) * weff[..., None]).sum(1)
                lid, we = lanes(ids.view(S, K).contiguous(), ws, g2l)
                if not torch.allclose(out, ref, rtol=1e-4, atol=1e-4):
                    why = "combine_sorted differs from the gather + weighted sum"
                elif not torch.allclose(out2, ref2, rtol=1e-4, atol=1e-4):
                    why = "combine_lanes differs from the weighted lane sum"
                elif not (torch.equal(lid, local.clamp(min=0).to(torch.int32)) and torch.equal(we, weff)):
                    why = "lanes differs from the clamp + where chain"
    except Exception as exc:  # noqa: BLE001 -- a kernel this card/Triton cannot lower is a named fallback, not a dead peer
        why = f"{type(exc).__name__}: {str(exc)[:300]}"
        try:  # ... but a kernel that CRASHED leaves the CUDA context dead: then a "fallback" only moves the crash to the first round
            _sync(dev)
        except Exception as exc2:  # noqa: BLE001
            raise RuntimeError(f"the launch check / verify left the CUDA context dead: {type(exc2).__name__}: {exc2} (first error: {why})") from exc
    _VERIFIED[key] = why
    if log is not None:
        log(f"{MARK} " + (f"check on {key}: ok (sort / blocks / gather / swiglu{' with and without the limit' if float(limit) > 0.0 else ''} / combine vs the torch chains)" if why is None
                          else f"FALLBACK to the torch chain: {why}"))
    return why


def on_line(form: str, starts_now: int, starts_was: int) -> str:
    ref = MEASURED_US.get(form)
    meas = (f"measured us per layer ({MEASURED_SRC}): " + "; ".join(f"{v}: " + " ".join(f"T={t} {u:g}" for t, u in d.items()) for v, d in ref.items())) \
        if ref else f"measured us per layer: none yet for {form}"
    return (f"{MARK} ON form={form}: routing, SwiGLU and combine in Triton starts of formhp_v100_route (starts per layer, the sm_70 stage ops counted as 1 each: "
            f"{starts_now}, was {starts_was} torch/Triton kernels); {meas}; the torch chain is the automatic named fallback (> {ROUTE_MAX_LANES} lanes, "
            f"failed check)")
