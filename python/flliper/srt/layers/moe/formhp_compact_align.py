# SPDX-License-Identifier: Apache-2.0
"""Compact ``moe_align_block_size`` for the Form-B tier calls (nf-formb-design-1025.md section 3.1, WP17 / formhp-n).

``fused_marlin_moe`` groups the T x k lanes by expert into blocks of ``block_size_m`` rows (``sorted_token_ids``
= lane index ``token * k + j`` in expert order, padded per expert to a block multiple with the sentinel
``T * k``; ``expert_ids`` = the expert of every block; ``num_tokens_post_padded`` = padded total, device scalar).
The Marlin GEMMs only walk the first ``num_tokens_post_padded / block_size_m`` blocks and read the weights of
``expert_ids[block]`` straight out of the stacked arena -- there is no weight gather.

Tier calls hand in LOCAL ids with ``-1`` on every lane that belongs to another tier. The upstream EP form of
``moe_align_block_size`` (``num_experts + 1`` buckets, ids shifted by one) keeps those lanes: they form blocks with
expert id -1 that the GEMMs have to step over, and the pipeline still allocates / zeroes for them. The compact
form drops them: experts without a live lane get no block (as in upstream), and lanes with id < 0 get no block
either, so the aligned structure contains exactly the present experts (vLLM's ``moe_align_block_size`` with
``ignore_invalid_experts``-style semantics, the form its fused Marlin MoE uses with an expert map).

Semantics (pinned bit-for-bit against a python-loop reference in test_formhp_marlin_compact_n.py):

    for e in 0..S-1 ascending with c_e = #lanes of expert e > 0:
        sorted_token_ids += [lanes of e in ascending lane order] + [T*k] * pad(c_e),   pad -> multiple of block_size
        expert_ids       += [e] * ceil(c_e / block_size)
    num_tokens_post_padded = len(sorted_token_ids) so far
    both arrays then padded to their static length (sorted: T*k, expert_ids: 0; never read)

Static shapes, no host sync, no data-dependent control flow: CUDA-graph safe. Ids >= ``num_slots`` cannot raise
on a device and are dropped like ids < 0 (the classify kernel flags them in its own ``err`` word).

Two implementations of the same arithmetic, bit-identical (test_formhp_compact_align_s1025.py):

* ``compact_align_reference`` -- plain torch (stable sort + scatter_add + cumsum + searchsorted, ~15 tiny kernels):
  the reference form, correct on every device and on the CPU. GPU window 25.10. (formhp-n): 43 us (T=4) / 61.5 us
  (T=32) on the 5090, 57 / 80 us on the 3080 -- the whole reason compact lost 2-3.7x at decode inside a CUDA graph
  (the sgl align op it replaces costs 5 us).
* ``compact_align_triton`` (formhp-s; rank pass reworked formhp-detalign-1031; multi-CTA counting sort above ``multi_min_lanes()`` lanes,
  formhp-detalign-1031 2/2: K1 per-chunk histogram + sentinel fill, K2 exclusive scan over the chunks per bucket, K3 per-chunk stable scatter +
  expert_ids + total -- the same destinations, bit-identical, 3 launches with one CTA per lane chunk instead of one CTA walking every chunk) -- ONE Triton program (grid (1,)), no scratch, no sort, no
  atomics: per-bucket counts by a lane-chunked compare against the slot axis, ``tl.cumsum`` for the block starts, the destination of a
  lane = ``pstart[bucket]`` + the number of EARLIER lanes of the same bucket, taken as a running per-bucket cursor over the chunks (an
  integer add per chunk) plus a [BL, BL] compare inside the chunk, a CTA barrier between the sentinel fill and the scatter. Work is
  O(n * S / BL) vector steps for n = T*k lanes (the first form compared every lane with every earlier lane, O(n^2 / 2) -- 465 chunk
  steps at T=48, k=10 against 30 now); needs next_pow2(S) <= ``MAX_TRITON_SLOTS``. Integer arithmetic only: the outputs are the same bits.

``compact_align`` picks: triton on a CUDA tensor (or under ``TRITON_INTERPRET=1``) within the slot AND lane limit, else the
reference; ``FLLIPER_FORMHP_COMPACT_ALIGN=torch|triton|auto`` forces one (default auto).

formhp-p3-1107: the deterministic drop-in of the sgl align (``moe_align_block_size_det``, formhp-detalign-1031: an expert's lanes in ascending order, one
Triton program or the multi-CTA sort below as ``compact_align``'s arithmetic with ``keep_dead=True``) is REMOVED, with its switch
``FLLIPER_FORMHP_MOE_ALIGN_DETERMINISTIC``: it cost 15 us a layer at bs1 and +70 us at bs6 on a 3080 against the sgl align's ~5 us, for a
reproducibility the does not want (07.11.: determinism of the inference is not a goal). The Marlin MoE chains call the in-tree
``moe_align_block_size`` again. ``compact_align`` (the live-lane form of the ``compact`` mode) stays.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

__all__ = ["compact_align", "compact_align_reference", "compact_align_triton", "compact_sorted_len", "MAX_TRITON_SLOTS", "MAX_TRITON_LANES",
           "MULTI_MIN_LANES", "MULTI_MIN_LANES_ENV", "multi_min_lanes",
           "COMPACT_ALIGN_ENV"]

#: ``auto`` (default) | ``triton`` | ``torch``: which implementation ``compact_align`` runs (raw os.environ, like the other FORMHP_MARLIN knobs)
COMPACT_ALIGN_ENV = "FLLIPER_FORMHP_COMPACT_ALIGN"
#: next_pow2(num_slots) above this uses the torch reference (the Triton program keeps a [BL, next_pow2(S)] compare tile in registers)
MAX_TRITON_SLOTS = 512
#: more lanes (T * k) than this take the torch reference in ``auto``: the one-program Triton align is one CTA, O(lanes x buckets) -- a
#: prefill chunk (T = 8192, k = 10) would serialise in a single CTA; the reference is a stable sort (a few hundred us at prefill sizes
#: against ms of Marlin). Decode / verify windows (T <= 48, k = 10 -> 480 lanes) are far below.
MAX_TRITON_LANES = 1 << 18
#: formhp-detalign-1031 (2/2): lanes above this take the MULTI-CTA counting sort (3 launches, one CTA per lane chunk) instead of the one-program
#: form (one CTA walks every lane chunk twice; a prefill chunk's 20 k lanes would serialise in one SM). (was 2048 until formhp-alignband-1101: formb228's A/B was a bs1 A/B and saw no price at 80 lanes). Same destinations, bit-identical outputs. ``FLLIPER_FORMHP_ALIGN_MULTI_MIN_LANES`` overrides (0 = always multi).
#: formhp-alignband-1101: 192, not 2048. The one-program form walks the lanes in [BL, SP] tiles serially in ONE CTA: at the decode window of bs6 (T=48, k=10 =
#: 480 lanes, SP=256 -> BL=16 -> 30 chunk passes, three loops) it costs ~66 us per layer on a 3080 -- measured as the 3080 seat time (FORMHP-GRAPHCLOCK seat0_us, bs6,
#: same format, same code except the align): 226-236 us with the atomics align or before detalign (formb227 / formb228 align off), 298-304 us with the one-program align
#: (formb228 23:26, 229c, 229d, 230a) -- and flat 94 us at bs1 (80 lanes). The multi-CTA form splits 480 lanes over 8 CTAs of 64 (3 launches, ~15 us). 192 keeps
#: bs1 / bs2 (80 / 160 lanes) on the one program. Same destinations, bit-identical outputs (test_formhp_detalign_1031 / _alignband_1101).
MULTI_MIN_LANES = 192
MULTI_MIN_LANES_ENV = "FLLIPER_FORMHP_ALIGN_MULTI_MIN_LANES"
#: lanes per CTA of the multi form are chosen from n (pow2(n / 32) clamped to [MULTI_CH_MIN, MULTI_CH_MAX]); at most MULTI_MAX_CHUNKS chunks
#: (the scan kernel keeps a [chunks, buckets-tile] tile in registers), more lanes than CH_MAX * MAX_CHUNKS take the torch reference
MULTI_CH_MIN = 64
MULTI_CH_MAX = 512
MULTI_MAX_CHUNKS = 512


def compact_sorted_len(num_lanes: int, num_slots: int, block_size: int) -> int:
    """Static length of ``sorted_token_ids`` (a block multiple): the worst case ``min(S, lanes)`` experts, each
    padded by up to ``block_size - 1``. Never larger than the upstream bound ``lanes + (S + 1) * (block_size - 1)``."""
    bound = num_lanes + min(num_slots, num_lanes) * (block_size - 1)
    return -(-bound // block_size) * block_size


def _check(block_size: int, num_slots: int) -> None:
    if block_size < 1 or num_slots < 1:
        raise ValueError(f"block_size and num_slots must be >= 1, got {block_size}, {num_slots}")


def compact_align_reference(
    topk_ids: torch.Tensor, block_size: int, num_slots: int, *, keep_dead: bool = False
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> ``(sorted_token_ids int32 [L], expert_ids int32 [L / block_size], num_tokens_post_padded int32 [1])``
    over the lanes of ``topk_ids`` ([T, k], int) with ``0 <= id < num_slots`` (see the module docstring). Plain torch.

    ``keep_dead`` (formhp-detalign-1031): the structure of the in-tree ``moe_align_block_size`` -- id -1 is bucket 0 and its lanes are laid
    out FIRST, in blocks with expert id -1 (the GEMMs skip them); ids < -1 and >= ``num_slots`` stay dropped (the sgl op would write out of
    bounds there). Everything else as without it (expert blocks in ascending expert order, lanes ascending, sentinel ``T * k``)."""
    _check(block_size, num_slots)
    if keep_dead:
        flat = topk_ids.reshape(-1).to(torch.int64)
        shifted = torch.where((flat >= -1) & (flat < num_slots), flat + 1, torch.full_like(flat, -1))
        srt, eid, total = compact_align_reference(shifted, block_size, num_slots + 1)
        used = torch.arange(eid.numel(), device=eid.device, dtype=torch.int64) * block_size < total.to(torch.int64)
        return srt, torch.where(used, eid - 1, torch.zeros_like(eid)), total
    dev = topk_ids.device
    flat = topk_ids.reshape(-1).to(torch.int64)
    n = flat.numel()
    max_len = compact_sorted_len(n, num_slots, block_size)
    live = (flat >= 0) & (flat < num_slots)
    key = torch.where(live, flat, torch.full_like(flat, num_slots))  # dropped lanes sort behind every expert
    order = torch.sort(key, stable=True).indices  # lane ids: expert ascending, lane ascending inside an expert
    skey = key[order]
    counts = torch.zeros(num_slots + 1, dtype=torch.int64, device=dev).scatter_add_(0, key, torch.ones_like(key))[:num_slots]
    padded = ((counts + (block_size - 1)) // block_size) * block_size  # 0 for an absent expert: no block
    pend = torch.cumsum(padded, 0)
    pstart = pend - padded
    ustart = torch.cumsum(counts, 0) - counts
    is_live = skey < num_slots
    e = skey.clamp(max=num_slots - 1)
    dest = pstart[e] + (torch.arange(n, device=dev, dtype=torch.int64) - ustart[e])
    dest = torch.where(is_live, dest, torch.full_like(dest, max_len))  # dropped lanes -> a scratch slot
    sorted_ids = torch.full((max_len + 1,), n, dtype=torch.int32, device=dev)
    sorted_ids[dest] = order.to(torch.int32)
    sorted_ids = sorted_ids[:max_len].contiguous()
    total = pend[-1:]
    bstart = torch.arange(max_len // block_size, device=dev, dtype=torch.int64) * block_size
    eid = torch.searchsorted(pend, bstart, right=True).clamp(max=num_slots - 1)  # first expert whose padded end > block start
    expert_ids = torch.where(bstart < total, eid, torch.zeros_like(eid)).to(torch.int32)
    return sorted_ids, expert_ids, total.to(torch.int32)


# do_not_specialize: one compiled variant per (block_size, next_pow2(buckets), OFF) instead of per divisible-by-16 / ==1 shape of n (a first compile inside a CUDA-graph capture fails)
@triton.jit(do_not_specialize=["n", "NB", "max_len", "max_blocks"])
def _compact_align_kernel(
    ids_ptr, sorted_ptr, eid_ptr, total_ptr, n, NB, max_len, max_blocks,
    BS: tl.constexpr, SP: tl.constexpr, BL: tl.constexpr, BO: tl.constexpr, OFF: tl.constexpr,
):
    # bucket of a lane = id + OFF; live = 0 <= bucket < NB (OFF = 1: id -1 is bucket 0, the keep_dead / sgl form)
    e = tl.arange(0, SP)
    lane = tl.arange(0, BL)
    # 1. live lanes per bucket (the masked tail and ids outside the bucket range count nowhere)
    counts = tl.zeros([SP], dtype=tl.int32)
    for j0 in range(0, n, BL):
        j = j0 + lane
        bj = tl.load(ids_ptr + j, mask=j < n, other=-1).to(tl.int32) + OFF
        live_j = (bj >= 0) & (bj < NB) & (j < n)
        hit = (bj[None, :] == e[:, None]) & live_j[None, :]
        counts += tl.sum(hit.to(tl.int32), axis=1)
    padded = (counts + (BS - 1)) // BS * BS  # 0 for an absent bucket: no block
    pend = tl.cumsum(padded, axis=0)
    pstart = pend - padded
    total = tl.sum(padded, axis=0)
    tl.store(total_ptr, total)
    # 2. sentinel fill of the whole static length, then (CTA barrier) the lane scatter
    ofs = tl.arange(0, BO)
    sent = tl.full([BO], 0, dtype=tl.int32) + n
    for o0 in range(0, max_len, BO):
        tl.store(sorted_ptr + o0 + ofs, sent, mask=o0 + ofs < max_len)
    tl.debug_barrier()
    # formhp-detalign-1031: the destination of lane i = start of its bucket + the number of EARLIER lanes of the same bucket
    # = (running per-bucket cursor over the chunks before this one) + (earlier lanes of the same chunk). One pass over the chunks with a
    # [BL, BL] compare for the in-chunk part: O(n * buckets / BL) work instead of the lane x lane lower triangle O(n^2 / 2).
    cur = pstart
    for i0 in range(0, n, BL):
        i = i0 + lane
        bi = tl.load(ids_ptr + i, mask=i < n, other=-1).to(tl.int32) + OFF
        live_i = (bi >= 0) & (bi < NB) & (i < n)
        oh = (bi[:, None] == e[None, :]) & live_i[:, None]
        dest = tl.sum(tl.where(oh, cur[None, :], 0), axis=1)
        same = (bi[:, None] == bi[None, :]) & live_i[None, :] & (lane[None, :] < lane[:, None])
        dest += tl.sum(same.to(tl.int32), axis=1)
        tl.store(sorted_ptr + dest, i, mask=live_i)
        cur += tl.sum(oh.to(tl.int32), axis=0)
    # 3. expert_ids: first bucket whose padded end > block start (searchsorted right), 0 behind the used blocks; OFF shifts back to expert ids
    for b0 in range(0, max_blocks, BL):  # [BL, SP] compare tile, like the counts
        b = b0 + lane
        bstart = b * BS
        ge = (pend[None, :] <= bstart[:, None]) & (e[None, :] < NB)
        eid = tl.minimum(tl.sum(ge.to(tl.int32), axis=1), NB - 1)
        eid = tl.where(bstart < total, eid - OFF, 0)
        tl.store(eid_ptr + b, eid, mask=b < max_blocks)


# ------------------------------------------------------------------------------------------------------------------------------------
# multi-CTA counting sort (formhp-detalign-1031 2/2): K1 per-chunk histogram + sentinel fill, K2 exclusive scan over the chunks per bucket,
# K3 per-chunk stable scatter + expert_ids + total. The destination of a lane is the same as in the one-program kernel: the bucket's padded
# start + (lanes of the bucket in EARLIER chunks) + (earlier lanes of the bucket in the same chunk). Integer arithmetic only.
# ------------------------------------------------------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["n", "NB", "max_len"])
def _align_hist_kernel(
    ids_ptr, cnt_ptr, sorted_ptr, n, NB, max_len,
    SP: tl.constexpr, CH: tl.constexpr, BL: tl.constexpr, BO: tl.constexpr, OFF: tl.constexpr, NCH: tl.constexpr,
):
    pid = tl.program_id(0)
    e = tl.arange(0, SP)
    lane = tl.arange(0, BL)
    counts = tl.zeros([SP], dtype=tl.int32)
    lo = pid * CH
    for j0 in range(lo, lo + CH, BL):
        j = j0 + lane
        bj = tl.load(ids_ptr + j, mask=j < n, other=-1).to(tl.int32) + OFF
        live_j = (bj >= 0) & (bj < NB) & (j < n)
        hit = (bj[None, :] == e[:, None]) & live_j[None, :]
        counts += tl.sum(hit.to(tl.int32), axis=1)
    tl.store(cnt_ptr + pid * SP + e, counts)
    # this CTA's slice of the sentinel fill (the scatter kernel runs after this launch)
    per = (max_len + NCH - 1) // NCH
    ofs = tl.arange(0, BO)
    sent = tl.full([BO], 0, dtype=tl.int32) + n
    for o0 in range(pid * per, pid * per + per, BO):
        o = o0 + ofs
        tl.store(sorted_ptr + o, sent, mask=(o < max_len) & (o < pid * per + per))


@triton.jit
def _align_scan_kernel(cnt_ptr, tot_ptr, SP: tl.constexpr, NCH: tl.constexpr, NCHP: tl.constexpr, BT: tl.constexpr):
    pt = tl.program_id(0)
    c = tl.arange(0, NCHP)
    b = pt * BT + tl.arange(0, BT)
    m = (c[:, None] < NCH) & (b[None, :] < SP)
    x = tl.load(cnt_ptr + c[:, None] * SP + b[None, :], mask=m, other=0)
    incl = tl.cumsum(x, axis=0)
    tl.store(cnt_ptr + c[:, None] * SP + b[None, :], incl - x, mask=m)   # exclusive: lanes of the bucket in the chunks before this one
    tl.store(tot_ptr + b, tl.sum(x, axis=0), mask=b < SP)


@triton.jit(do_not_specialize=["n", "NB", "max_len", "max_blocks"])
def _align_scatter_kernel(
    ids_ptr, cnt_ptr, tot_ptr, sorted_ptr, eid_ptr, total_ptr, n, NB, max_len, max_blocks,
    BS: tl.constexpr, SP: tl.constexpr, CH: tl.constexpr, BL: tl.constexpr, OFF: tl.constexpr, NCH: tl.constexpr,
):
    pid = tl.program_id(0)
    e = tl.arange(0, SP)
    lane = tl.arange(0, BL)
    tot = tl.load(tot_ptr + e)
    padded = (tot + (BS - 1)) // BS * BS
    pend = tl.cumsum(padded, axis=0)
    pstart = pend - padded
    total = tl.sum(padded, axis=0)
    cur = pstart + tl.load(cnt_ptr + pid * SP + e)
    lo = pid * CH
    for i0 in range(lo, lo + CH, BL):
        i = i0 + lane
        bi = tl.load(ids_ptr + i, mask=i < n, other=-1).to(tl.int32) + OFF
        live_i = (bi >= 0) & (bi < NB) & (i < n)
        oh = (bi[:, None] == e[None, :]) & live_i[:, None]
        dest = tl.sum(tl.where(oh, cur[None, :], 0), axis=1)
        same = (bi[:, None] == bi[None, :]) & live_i[None, :] & (lane[None, :] < lane[:, None])
        dest += tl.sum(same.to(tl.int32), axis=1)
        tl.store(sorted_ptr + dest, i, mask=live_i)
        cur += tl.sum(oh.to(tl.int32), axis=0)
    # expert_ids of this CTA's slice of the blocks; CTA 0 also stores the total
    epp = (max_blocks + NCH - 1) // NCH
    for b0 in range(pid * epp, pid * epp + epp, BL):
        b = b0 + lane
        bstart = b * BS
        ge = (pend[None, :] <= bstart[:, None]) & (e[None, :] < NB)
        eid = tl.minimum(tl.sum(ge.to(tl.int32), axis=1), NB - 1)
        eid = tl.where(bstart < total, eid - OFF, 0)
        tl.store(eid_ptr + b, eid, mask=(b < max_blocks) & (b < pid * epp + epp))
    if pid == 0:
        tl.store(total_ptr, total)


def _pow2(x: int) -> int:
    return 1 << max(0, (x - 1).bit_length())


def triton_supported(num_slots: int, keep_dead: bool = False) -> bool:
    return _pow2(max(num_slots + (1 if keep_dead else 0), 2)) <= MAX_TRITON_SLOTS


def compact_align_triton(
    topk_ids: torch.Tensor, block_size: int, num_slots: int, *, keep_dead: bool = False, multi: Optional[int] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Same contract and bit-identical outputs as :func:`compact_align_reference`: one Triton program up to ``multi_min_lanes()`` lanes, above
    it the multi-CTA counting sort (3 launches). ``multi``: None = by lanes, 0 = force the one-program form, N > 0 = force the multi form with N
    lanes per CTA (tests)."""
    _check(block_size, num_slots)
    if not triton_supported(num_slots, keep_dead):
        raise ValueError(f"num_slots {num_slots} > {MAX_TRITON_SLOTS} (use compact_align_reference)")
    ids = topk_ids.reshape(-1)
    if not ids.is_contiguous():
        ids = ids.contiguous()
    n = ids.numel()
    off = 1 if keep_dead else 0
    nb = num_slots + off
    max_len = compact_sorted_len(n, nb, block_size)
    max_blocks = max_len // block_size
    dev = ids.device
    sorted_ids = torch.empty(max_len, dtype=torch.int32, device=dev)
    expert_ids = torch.empty(max_blocks, dtype=torch.int32, device=dev)
    total = torch.empty(1, dtype=torch.int32, device=dev)
    sp = _pow2(max(nb, 2))
    bl = max(8, min(32, 4096 // sp))  # [BL, SP] compare tile <= 4 k elements (128 threads: no register spill, checked with cuobjdump sm120), [BL, BL] rank tile <= 1 k
    bo = 1024
    plan = multi_plan(n, sp, bl) if multi is None else (multi_plan(n, sp, bl, ch=multi) if multi else None)
    if plan is not None:
        ch, nch = plan
        _launch_multi(ids, sorted_ids, expert_ids, total, n, nb, max_len, max_blocks, block_size, sp, bl, bo, off, ch, nch)
        _WARM.add(_variant(ids, block_size, sp, bl, off, ch))
        return sorted_ids, expert_ids, total
    _compact_align_kernel[(1,)](
        ids, sorted_ids, expert_ids, total, n, nb, max_len, max_blocks,
        BS=block_size, SP=sp, BL=bl, BO=bo, OFF=off, num_warps=4,
    )
    _WARM.add(_variant(ids, block_size, sp, bl, off))
    return sorted_ids, expert_ids, total


def multi_min_lanes() -> int:
    """Lanes above which the multi-CTA form runs (``FLLIPER_FORMHP_ALIGN_MULTI_MIN_LANES``, default :data:`MULTI_MIN_LANES`; 0 = always)."""
    raw = os.environ.get(MULTI_MIN_LANES_ENV, "")
    try:
        return int(raw) if raw.strip() else MULTI_MIN_LANES
    except ValueError:
        return MULTI_MIN_LANES


def multi_plan(n: int, sp: int, bl: int, ch: Optional[int] = None) -> Optional[Tuple[int, int]]:
    """``(lanes per CTA, CTAs)`` of the multi-CTA form for ``n`` lanes, or None = the one-program form (n at or below the threshold) --
    ``ch`` forces a chunk size (tests: many small chunks)."""
    if ch is None:
        if n <= multi_min_lanes():
            return None
        ch = min(MULTI_CH_MAX, max(MULTI_CH_MIN, _pow2(max(1, n // 32))))
    ch = max(bl, -(-int(ch) // bl) * bl)
    return ch, max(1, -(-n // ch))


def _launch_multi(ids, sorted_ids, expert_ids, total, n, nb, max_len, max_blocks, block_size, sp, bl, bo, off, ch, nch) -> None:
    dev = ids.device
    cnt = torch.empty((nch, sp), dtype=torch.int32, device=dev)
    tot = torch.empty(sp, dtype=torch.int32, device=dev)
    nchp = _pow2(max(nch, 2))
    bt = max(1, min(32, _pow2(max(1, 4096 // nchp))))
    _align_hist_kernel[(nch,)](ids, cnt, sorted_ids, n, nb, max_len, SP=sp, CH=ch, BL=bl, BO=bo, OFF=off, NCH=nch, num_warps=4)
    _align_scan_kernel[(max(1, -(-sp // bt)),)](cnt, tot, SP=sp, NCH=nch, NCHP=nchp, BT=bt, num_warps=4)
    _align_scatter_kernel[(nch,)](ids, cnt, tot, sorted_ids, expert_ids, total, n, nb, max_len, max_blocks,
                                  BS=block_size, SP=sp, CH=ch, BL=bl, OFF=off, NCH=nch, num_warps=4)


#: compiled Triton variants of this process (a launch of the variant completed): a CUDA-graph CAPTURE of a variant not in here would compile
#: inside the capture, which fails (see the kernel's do_not_specialize note) -- ``auto`` then takes the torch reference for that capture
#: (bit-identical, graph safe), every later eager call warms the variant and the next capture takes the Triton program
_WARM: set = set()


def _variant(ids: torch.Tensor, block_size: int, sp: int, bl: int, off: int, ch: int = 0) -> tuple:
    return (ids.device, ids.dtype, int(block_size), int(sp), int(bl), int(off), int(ch), (ids.data_ptr() % 16) == 0)


def _capturing(topk_ids: torch.Tensor) -> bool:
    try:
        return bool(topk_ids.is_cuda and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 -- no CUDA runtime: nothing is being captured
        return False


def _use_triton(topk_ids: torch.Tensor, num_slots: int, impl: Optional[str], keep_dead: bool, block_size: int = 0) -> bool:
    impl = impl or os.environ.get(COMPACT_ALIGN_ENV, "") or "auto"
    if impl not in ("auto", "triton", "torch"):
        raise ValueError(f"{COMPACT_ALIGN_ENV} must be auto|triton|torch, got {impl!r}")
    if impl == "auto":
        if not ((topk_ids.is_cuda or os.environ.get("TRITON_INTERPRET") == "1") and triton_supported(num_slots, keep_dead)
                and topk_ids.numel() <= MAX_TRITON_LANES):
            return False
        if block_size and _capturing(topk_ids):
            sp = _pow2(max(num_slots + (1 if keep_dead else 0), 2))
            bl = max(8, min(32, 4096 // sp))
            ids = topk_ids.reshape(-1)
            if not ids.is_contiguous():
                return False  # the launch would copy it: a first-time allocation inside the capture, keep the plain torch form
            plan = multi_plan(int(ids.numel()), sp, bl)
            return _variant(ids, block_size, sp, bl, 1 if keep_dead else 0, plan[0] if plan else 0) in _WARM
        return True
    return impl == "triton"


def compact_align(
    topk_ids: torch.Tensor, block_size: int, num_slots: int, impl: str = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(sorted_token_ids, expert_ids, num_tokens_post_padded)`` of the live lanes (module docstring). ``impl``
    None = ``FLLIPER_FORMHP_COMPACT_ALIGN`` else ``auto``: the Triton program on a CUDA tensor (or under
    ``TRITON_INTERPRET=1``) within :data:`MAX_TRITON_SLOTS` / :data:`MAX_TRITON_LANES`, else the torch reference."""
    if _use_triton(topk_ids, num_slots, impl, False, block_size):
        return compact_align_triton(topk_ids, block_size, num_slots)
    return compact_align_reference(topk_ids, block_size, num_slots)
