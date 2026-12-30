# SPDX-License-Identifier: Apache-2.0
"""FORMHP-WINDOW-PREP (formhp-dense-1026, lever A): the preamble of one captured Form B window as ONE kernel.

Why. ``FormhpGraphWindow.run`` (formhp_graph_window.py) stamps the put kernel's ``STORE_ENTER`` only after a chain of ~33 tiny torch ops
(the casts, ``_classify`` with its range check / clamp / three ``index_select`` / four ``==`` / the cold-expert unique count / the heat
``index_add_``, and two ``tier_inputs``). In a CUDA graph every node costs ~1.3 us of launch + tail whatever it computes, so on the 5090 the
chain is ~40 us of the ~122 us per layer that FORMHP-GRAPHCLOCK reads as ``dense`` (formb21: 9.6 ms at 8 rows, 47 gaps). The ops are pure
integer / cast logic over at most ``rows * top_k`` (<= 64 * 10) lookups: one CTA does all of them.

What it computes (exactly the torch chain it replaces, bit for bit -- integer and copy arithmetic, no float rounding anywhere):
  ids32     = ids.to(int32)                      w32 = weights.to(float32)
  bad       = #(ids32 < 0 or ids32 >= E)         -> err[0] += bad            (int64 atomic)
  safe      = clamp(ids32, 0, E - 1)
  tier/slot/row = tier_of[safe] / slot_of[safe] / cpu_row[safe]   (this layer's rows of the placement tables)
  host_slots = where(tier == HOST, slot.int32, -1)    host_w = where(tier == HOST, w32, 0)
  cpu_slots  = where(tier == CPU,  row,        -1)    cpu_w  = where(tier == CPU,  w32, 0)
  cold[0]   = #distinct experts among the CPU-tier lookups                    (int64, overwrite)
  heat[safe] += 1                                                             (int32 atomic, when the heat window is on)

ROW MASK (formhp-adaptk-1028, FORMHP-ADAPTIVE-K): with ``rmask`` (int8 [>= rows], one byte per window ROW, lane l is row l // top_k) a
lane of a row whose byte is 0 is MASKED: ids32 = -1, w32 = 0, no tier (host / cpu slots -1, weights 0), not counted bad, no heat, no cold
bit -- the row touches no expert anywhere (the peers read ids32 = -1 as no tier, the door / zc / Marlin skip -1). An all-ones mask is
bitwise the unmasked kernel. ``reference_prep(..., rmask=)`` is the torch twin; the self-test grades both with and without a mask.

The distinct count uses a per-window scratch bitmap of E int32 (zeroed, scattered, summed by the one CTA between ``debug_barrier``s).
Outside the kernel's contract (non-CUDA tensors, no triton, more than ``prep.max_lookups`` lookups) :func:`window_prep` returns ``None`` and the
caller keeps the torch chain. ``selftest`` runs the kernel against that chain on the live device with duplicate / out-of-range ids BEFORE
the first capture (a capture cannot synchronise) and the caller drops to the torch chain on any mismatch -- the one thing a CPU desk
cannot prove is the CTA-barrier ordering of the bitmap, and the self-test is what stands in for it at boot.

Fremdprojekte: none adopted -- there is no library kernel for this placement-table classification; the nearest, ``torch.bincount`` /
``torch.unique``, synchronise or allocate dynamically and cannot be captured.
"""

from __future__ import annotations

import logging
from typing import NamedTuple, Optional, Tuple

import torch

from flliper.srt.formhp_rows import DOOR_ADAPTER_MAX_ROWS

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    _HAS_TRITON = False

__all__ = ["MAX_LOOKUPS", "PROVEN_LOOKUPS", "wide_selftest", "WindowPrep", "window_prep", "reference_prep", "readguard_mask", "row_live", "no_expert_lanes", "selftest"]

#: formhp-sitze16-1110 (review A3): the kernel is one CTA over every lookup of the window. Its bound is DERIVED from the one row cap (``formhp_rows.DOOR_ADAPTER_MAX_ROWS`` = 256) x the widest
#: top-k we carry (16, the V100 route's ``ROUTE_TOPK_MAX``), rounded up to a power of two = 4096 (it was a literal 1024 = 64 rows x top-10: at 16 seats the buckets 104..128 rows, bs13..16,
#: fell silently onto the ~33-node torch chain). A bigger window than this is named once per size (:func:`_say_chain`).
LOOKUP_TOPK_MAX = 16
MAX_LOOKUPS = 1 << (DOOR_ADAPTER_MAX_ROWS * LOOKUP_TOPK_MAX - 1).bit_length()
#: the lookups the kernel ran on the card before the wide buckets existed (64 rows x top-10 -> 1024): if the boot self-test of the WIDE rows fails, the prep falls back to exactly this bound
#: (``WindowPrep.max_lookups``) -- the narrow buckets keep the kernel, the wide ones the torch chain, named.
PROVEN_LOOKUPS = 1024

PrepOut = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


if _HAS_TRITON:

    @triton.jit
    def _window_prep_kernel(
        ids_ptr, w_ptr, tier_ptr, slot_ptr, row_ptr,
        ids32_ptr, w32_ptr, hslot_ptr, hw_ptr, cslot_ptr, cw_ptr,
        err_ptr, cold_ptr, heat_ptr, hits_ptr, rmask_ptr, bound_ptr, rguard_ptr,
        N, E, K,
        BLOCK: tl.constexpr, EB: tl.constexpr, HAS_HEAT: tl.constexpr, T_HOST: tl.constexpr, T_CPU: tl.constexpr,
        HAS_RMASK: tl.constexpr, HAS_BOUND: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK)
        m = offs < N
        raw = tl.load(ids_ptr + offs, mask=m, other=0).to(tl.int32)
        w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
        if HAS_RMASK:
            # formhp-adaptk-1028: a masked row (FORMHP-ADAPTIVE-K) touches no expert: id -1, weight 0, no tier / heat / cold / err
            live = tl.load(rmask_ptr + offs // K, mask=m, other=1) != 0
            raw = tl.where(live, raw, -1)
            w = tl.where(live, w, 0.0)
            m_live = m & live
        else:
            m_live = m
        # formhp-padmask-1109: a lane whose id is -1 is "no expert" -- the router's PADDED rows (topk_ids = -1 above num_token_non_padded). It is no error (a full-width
        # window, rmask all 1, used to count it), touches no tier / heat / cold bit, and carries weight 0 (the same treatment a masked row gets)
        neg = raw == -1
        w = tl.where(neg, 0.0, w)
        m_live = m_live & (raw != -1)
        tl.store(ids32_ptr + offs, raw, mask=m)
        tl.store(w32_ptr + offs, w, mask=m)

        bad = ((raw < 0) | (raw >= E)) & m_live
        nbad = tl.sum(bad.to(tl.int32), axis=0)
        safe = tl.minimum(tl.maximum(raw, 0), E - 1)
        tier = tl.load(tier_ptr + safe, mask=m_live, other=255).to(tl.int32)
        slot = tl.load(slot_ptr + safe, mask=m, other=0).to(tl.int32)
        row = tl.load(row_ptr + safe, mask=m, other=0).to(tl.int32)
        is_host = tier == T_HOST
        is_cpu = tier == T_CPU
        if HAS_BOUND:
            # formhp-unmapfix-1030 FORMHP-MAP-READGUARD: a host cell at a slot the arena has no pages for (>= this layer's
            # mapped rows) is routed as a MISS -- slot -1, weight 0 (Marlin / the door skip -1) -- and counted, never read
            bound = tl.load(bound_ptr)
            over = is_host & (slot >= bound) & m_live
            tl.atomic_add(rguard_ptr, tl.sum(over.to(tl.int32), axis=0).to(tl.int64))
            is_host = is_host & (slot < bound)
        tl.store(hslot_ptr + offs, tl.where(is_host, slot, -1), mask=m)
        tl.store(hw_ptr + offs, tl.where(is_host, w, 0.0), mask=m)
        tl.store(cslot_ptr + offs, tl.where(is_cpu, row, -1), mask=m)
        tl.store(cw_ptr + offs, tl.where(is_cpu, w, 0.0), mask=m)

        tl.atomic_add(err_ptr, nbad.to(tl.int64))
        if HAS_HEAT:
            tl.atomic_add(heat_ptr + safe, tl.full([BLOCK], 1, tl.int32), mask=m_live)

        # distinct cold experts: clear the bitmap, scatter the cold lookups, count -- one CTA, ordered by the barriers
        eo = tl.arange(0, EB)
        for e0 in range(0, E, EB):
            tl.store(hits_ptr + e0 + eo, tl.zeros([EB], tl.int32), mask=(e0 + eo) < E)
        tl.debug_barrier()
        tl.store(hits_ptr + safe, tl.full([BLOCK], 1, tl.int32), mask=is_cpu & m_live)
        tl.debug_barrier()
        acc = tl.zeros([EB], tl.int32)
        for e0 in range(0, E, EB):
            acc += tl.load(hits_ptr + e0 + eo, mask=(e0 + eo) < E, other=0)
        tl.store(cold_ptr, tl.sum(acc, axis=0).to(tl.int64))


class Tables(NamedTuple):
    """One layer's places and counters as :func:`window_prep` is given them, for a kernel that makes its answer together with the router's (models/deepseek_v41_choice.py)."""
    tier: torch.Tensor                    # uint8 [E]
    slot: torch.Tensor                    # int16 [E]
    row: torch.Tensor                     # int32 [E]
    cold: torch.Tensor                    # int64 [1]
    heat: Optional[torch.Tensor]          # int32 [E]
    counts: Optional[torch.Tensor]        # int8 [>= rows]: the row mask
    bound: Optional[torch.Tensor]         # int32 [1]
    beyond: Optional[torch.Tensor]        # int64 [1]: rguard
    on_host: int
    on_cpu: int


class WindowPrep:
    """Per-window state: the bitmap scratch (one per window object, allocated before the first capture)."""

    def __init__(self, experts: int, device) -> None:
        self.experts = int(experts)
        self.device = torch.device(device)
        self.hits = torch.zeros(self.experts, dtype=torch.int32, device=self.device)
        #: None = not validated yet (a capture then runs the torch chain), True / False = the boot self-test verdict
        self.ok: Optional[bool] = None
        #: the largest window (lookups = rows x top-k) the kernel takes for this prep; the wide-rows self-test may lower it to :data:`PROVEN_LOOKUPS`
        self.max_lookups: int = MAX_LOOKUPS


_SAID_CHAIN: set = set()


def _say_chain(n: int, limit: int) -> None:
    """formhp-sitze16-1110 (review A3): the torch-chain fall-back of an oversize window is NAMED (once per size; the callers run it at capture / eager build time, never per replay)."""
    if (n, limit) not in _SAID_CHAIN:
        _SAID_CHAIN.add((n, limit))
        logger.warning("FORMHP-WINDOW-PREP: a window of %d lookups is above the kernel's bound of %d -- the torch chain preps it (~33 graph nodes a layer instead of one kernel)", n, limit)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def window_prep(
    prep: WindowPrep, ids: torch.Tensor, weights: torch.Tensor, tier_row: torch.Tensor, slot_row: torch.Tensor,
    cpu_row_row: torch.Tensor, err: torch.Tensor, cold1: torch.Tensor, heat_row: Optional[torch.Tensor],
    *, tier_host: int, tier_cpu: int, rmask: Optional[torch.Tensor] = None, bound: Optional[torch.Tensor] = None,
    rguard: Optional[torch.Tensor] = None,
) -> Optional[PrepOut]:
    """``(ids32, w32, cpu_slots, cpu_w, host_slots, host_w)`` and the stats side effects, or ``None`` when the kernel does not apply.
    ``tier_row`` / ``slot_row`` / ``cpu_row_row`` are this layer's rows (uint8 / int16 / int32 [E]), ``err`` int64 [1], ``cold1`` int64 [1]
    (this layer's ``cold`` slot), ``heat_row`` int32 [E] or None. ``rmask`` (formhp-adaptk-1028): int8 [>= rows] row mask, None = no
    mask (the old kernel)."""
    if not _HAS_TRITON or not ids.is_cuda and not _interpreting():
        return None
    n = int(ids.numel())
    if n == 0:
        return None
    if n > prep.max_lookups:
        _say_chain(n, prep.max_lookups)
        return None
    if not (tier_row.is_contiguous() and slot_row.is_contiguous() and cpu_row_row.is_contiguous()):
        return None
    ids = ids.contiguous()
    weights = weights.contiguous()
    dev = ids.device
    ids32 = torch.empty(ids.shape, dtype=torch.int32, device=dev)
    w32 = torch.empty(ids.shape, dtype=torch.float32, device=dev)
    hslot = torch.empty(ids.shape, dtype=torch.int32, device=dev)
    hw = torch.empty(ids.shape, dtype=torch.float32, device=dev)
    cslot = torch.empty(ids.shape, dtype=torch.int32, device=dev)
    cw = torch.empty(ids.shape, dtype=torch.float32, device=dev)
    E = int(tier_row.shape[0])
    k = int(ids.shape[-1]) if ids.dim() > 1 else 1
    if rmask is not None and (rmask.dtype != torch.int8 or rmask.device != dev or int(rmask.numel()) * k < n):
        return None  # a mask the kernel cannot read: the caller's torch chain applies it
    # formhp-unmapfix-1030 READGUARD: ``bound`` int32 [1] (this layer's ``ExpertTierMap.host_slot_rows`` element), ``rguard`` int64
    # [1] (this layer's counter); either missing = the kernel without the guard, bit for bit the old one
    has_bound = bound is not None and rguard is not None
    if has_bound and (bound.dtype != torch.int32 or rguard.dtype != torch.int64 or bound.device != dev or rguard.device != dev):
        return None  # the caller's torch chain applies the guard
    _window_prep_kernel[(1,)](
        ids, weights, tier_row, slot_row, cpu_row_row,
        ids32, w32, hslot, hw, cslot, cw,
        err, cold1, heat_row if heat_row is not None else err, prep.hits, rmask if rmask is not None else err,
        bound if has_bound else err, rguard if has_bound else err,
        n, E, k,
        BLOCK=max(_next_pow2(n), 16), EB=min(_next_pow2(E), 1024), HAS_HEAT=heat_row is not None,
        T_HOST=int(tier_host), T_CPU=int(tier_cpu), HAS_RMASK=rmask is not None, HAS_BOUND=has_bound, num_warps=4 if n <= PROVEN_LOOKUPS else 8,
    )
    return ids32, w32, cslot, cw, hslot, hw


def _interpreting() -> bool:
    import os

    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def wide_stages(*, top_k: int, max_rows: int, max_lookups: int) -> Tuple[Tuple[int, int], ...]:
    """bs32-1110 A2: ``((block, rows), ...)`` ascending -- one self-test row count for EVERY kernel BLOCK above the first self-test's 48 rows. The kernel's BLOCK is
    ``next_pow2(rows * top_k)``; for each power-of-two BLOCK from :data:`PROVEN_LOOKUPS` up to ``max_lookups`` the test takes the LARGEST row count that still
    lands in that BLOCK (``BLOCK / 2 < rows * top_k <= BLOCK``, ``48 < rows <= max_rows``). With 256 rows and top-10 that is 102 (BLOCK 1024), 204 (2048) and 256
    (4096); with 128 rows and top-10 it is 102 and 128. (sitze16 tested ``(96, max_rows)`` only: BLOCK 2048, rows 103..204 = buckets 13..25, stayed unproven.)"""
    out = []
    k = max(1, int(top_k))
    block = PROVEN_LOOKUPS
    while block <= int(max_lookups):
        r = min(block // k, int(max_rows))
        if r > 48 and r * k > block // 2:
            out.append((block, r))
        block *= 2
    return tuple(out)


def wide_selftest(prep: WindowPrep, *, experts: int, top_k: int, max_rows: int, device=None, tier_host: int = 0, tier_cpu: int = 3) -> Tuple[Optional[bool], str]:
    """formhp-sitze16-1110 (review A3 / B2) + bs32-1110 A2: the boot self-test of the WIDE windows, one per kernel BLOCK (:func:`wide_stages`: rows 102 / 204 / 256 at
    ``max_rows`` 256 and top-10), ascending. ``(True, why)`` all passed, ``(False, why)`` one failed -- a verdict OR an exception of the kernel (Triton OutOfResources / a
    compiler error at BLOCK 2048 / 4096): ``prep.max_lookups`` falls to the LARGEST BLOCK that passed (at least :data:`PROVEN_LOOKUPS`; the buckets above it run the torch chain,
    named), never a crash and never the kernel off for every bucket. ``(None, why)`` = no wide rows to test. Never inside a capture."""
    stages = wide_stages(top_k=top_k, max_rows=max_rows, max_lookups=prep.max_lookups)
    if not stages:
        return None, "no wide rows"
    passed = PROVEN_LOOKUPS
    notes = []
    for block, rows in stages:
        try:
            ok, why = selftest(prep, experts=experts, top_k=top_k, rows=(rows,), device=device, tier_host=tier_host, tier_cpu=tier_cpu)
        except Exception as exc:  # noqa: BLE001 -- the kernel's compile / resource failure is a self-test failure
            ok, why = False, f"{type(exc).__name__}: {exc}"
        if not ok:
            prep.max_lookups = passed
            return False, f"BLOCK {block} rows={rows}: {why}"
        passed = block
        notes.append(f"{block}:{rows}")
    return True, "BLOCK:rows " + " ".join(notes)


def reference_prep(
    ids: torch.Tensor, weights: torch.Tensor, tier_row: torch.Tensor, slot_row: torch.Tensor, cpu_row_row: torch.Tensor,
    err: torch.Tensor, cold1: torch.Tensor, heat_row: Optional[torch.Tensor], *, tier_host: int, tier_cpu: int,
    rmask: Optional[torch.Tensor] = None, bound: Optional[torch.Tensor] = None, rguard: Optional[torch.Tensor] = None,
) -> PrepOut:
    """The torch chain of ``FormhpGraphWindow.run`` / ``_classify`` / ``tier_inputs`` that the kernel replaces (same statements, one
    layer's rows passed in) -- the test and the self-test grade the kernel against this. ``rmask``: see ROW MASK in the module doc."""
    E = int(tier_row.shape[0])
    ids32 = ids.to(torch.int32).contiguous()
    w32 = weights.to(torch.float32).contiguous()
    live = None
    if rmask is not None:
        live = row_live(rmask, ids32)
        ids32 = torch.where(live, ids32, torch.full_like(ids32, -1))
        w32 = torch.where(live, w32, torch.zeros_like(w32))
    w32, live = no_expert_lanes(ids32, w32, live)  # formhp-padmask-1109
    flat = ids32.reshape(-1).long()
    flat_live = live.reshape(-1)
    bad_m = (flat < 0) | (flat >= E)
    bad = (bad_m if flat_live is None else bad_m & flat_live).sum()
    safe = flat.clamp(0, E - 1)
    tier = tier_row.index_select(0, safe)
    slot = slot_row.index_select(0, safe)
    row = cpu_row_row.index_select(0, safe)
    shape = ids32.shape
    m_host = (tier == tier_host).reshape(shape)
    m_cpu = (tier == tier_cpu).reshape(shape)
    if live is not None:
        m_host = m_host & live
        m_cpu = m_cpu & live
    local_slot = slot.reshape(shape).to(torch.int16)
    cpu_row = row.reshape(shape).to(torch.int32)
    if bound is not None and rguard is not None:
        m_host = readguard_mask(m_host, local_slot, bound, rguard)
    err.add_(bad)
    cold = m_cpu.reshape(-1)
    hits = torch.zeros(E + 1, dtype=torch.int64, device=flat.device)
    hits.index_fill_(0, torch.where(cold, safe, torch.full_like(safe, E)), 1)
    cold1.copy_(hits[:E].sum().view(1))
    if heat_row is not None:
        ones = torch.ones_like(safe, dtype=torch.int32) if flat_live is None else flat_live.to(torch.int32)
        heat_row.index_add_(0, safe, ones)

    def tier_inputs(mask, src):
        slots = torch.where(mask, src.to(torch.int32), torch.full_like(src, -1, dtype=torch.int32))
        w = torch.where(mask, w32, torch.zeros_like(w32, dtype=torch.float32))
        return slots, w

    cslots, cw = tier_inputs(m_cpu, cpu_row)
    hslots, hw = tier_inputs(m_host, local_slot)
    return ids32, w32, cslots, cw, hslots, hw


def no_expert_lanes(ids32: torch.Tensor, w32: torch.Tensor, live: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """formhp-padmask-1109: a lane whose id is -1 is "NO EXPERT" -- the router's padded rows (``topk_ids = -1`` at and above ``num_token_non_padded``), the same meaning a masked
    row has. It gets weight 0 and leaves the live mask: in no tier, no heat, no cold bit and -- the point -- NOT in the range-error count (a full-width window, row mask all 1,
    counted it and the drain raised TierMapError). Any other out-of-range id (``< -1`` or ``>= E``) stays an error. The torch twin of the prep kernel's ``neg`` lanes;
    -> ``(w32, live)`` (``live`` bool like ``ids32``)."""
    nz = ids32 != -1
    live = nz if live is None else (live & nz)
    return torch.where(nz, w32, torch.zeros_like(w32)), live


def readguard_on() -> bool:
    """FLLIPER_FORMHP_MAP_READGUARD (formhp-unmapfix-1030, default on; 0 = Notaus: no bound passed, the old kernel / chain)."""
    import os

    return os.environ.get("FLLIPER_FORMHP_MAP_READGUARD", "1").strip().lower() not in ("0", "false", "off", "no")


def readguard_tables(tmap):
    """``(bounds int32 [layers], hits int64 [layers])`` of ``tmap``, or ``None`` (switch off / a map without them)."""
    b, c = getattr(tmap, "host_slot_rows", None), getattr(tmap, "readguard_hits", None)
    return None if b is None or c is None or not readguard_on() else (b, c)


def readguard_tensors(tmap, layer: int):
    """``(bound int32 [1], hits int64 [1])`` views of ``tmap`` for ``layer``, or ``None`` (switch off / a map without them)."""
    t = readguard_tables(tmap)
    return None if t is None else (t[0][int(layer):int(layer) + 1], t[1][int(layer):int(layer) + 1])


def readguard_slots(tmap, layer: int, host_slots: torch.Tensor, host_w: torch.Tensor):
    """FORMHP-MAP-READGUARD on finished host inputs (the torch chains: graph window fallback, eager / prefill host tier): a host
    slot >= the layer's mapped rows becomes -1 / weight 0 and is counted. Capturable (no host read)."""
    t = readguard_tensors(tmap, layer)
    if t is None:
        return host_slots, host_w
    bound, hits = t
    over = host_slots >= bound.to(host_slots.dtype)  # -1 (no host cell) is never >= a bound >= 0
    hits.add_(over.sum().view(1).to(hits.dtype))
    return (torch.where(over, torch.full_like(host_slots, -1), host_slots),
            torch.where(over, torch.zeros_like(host_w), host_w))


def readguard_mask(m_host: torch.Tensor, local_slot: torch.Tensor, bound: torch.Tensor, rguard: torch.Tensor) -> torch.Tensor:
    """formhp-unmapfix-1030 FORMHP-MAP-READGUARD, the torch twin of the kernel's ``HAS_BOUND`` block (the window's torch chain uses
    it too): host lanes at a slot >= ``bound`` (int32 [1]) leave the host mask and are counted into ``rguard`` (int64 [1])."""
    over = m_host & (local_slot.to(torch.int32) >= bound.to(torch.int32))
    rguard.add_(over.sum().view(1).to(rguard.dtype))
    return m_host & ~over


def row_live(rmask: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """bool [T, k] (or [T*k] for flat ids): lane is live when its row's mask byte is not 0 (formhp-adaptk-1028)."""
    k = int(ids.shape[-1]) if ids.dim() > 1 else 1
    t = int(ids.numel()) // max(k, 1)
    live = (rmask.reshape(-1)[:t] != 0).to(ids.device)
    return live.view(t, 1).expand(t, k).reshape(ids.shape)


def selftest(prep: WindowPrep, *, experts: int, top_k: int, rows: Tuple[int, ...] = (1, 5, 16, 48), device=None,
             tier_host: int = 0, tier_cpu: int = 3, seed: int = 20261026, with_rmask: bool = True,
             with_bound: bool = True) -> Tuple[bool, str]:
    """Kernel vs the torch chain on the live device: random tier map, router ids WITH duplicates and out-of-range ids, int64 and int32
    ids, bf16 and fp32 weights, at several row counts. ``(ok, why)``. Never inside a capture (it synchronises)."""
    dev = torch.device(device if device is not None else prep.device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    E = int(experts)
    tier = torch.randint(0, 4, (E,), generator=g, dtype=torch.int64).to(torch.uint8).to(dev)
    slot = torch.randint(0, 200, (E,), generator=g, dtype=torch.int64).to(torch.int16).to(dev)
    row = torch.randint(0, 5000, (E,), generator=g, dtype=torch.int64).to(torch.int32).to(dev)
    slot = torch.where(tier == tier_cpu, torch.full_like(slot, -1), slot)
    row = torch.where(tier == tier_cpu, row, torch.full_like(row, -1))
    for T in rows:
        for ids_dtype, w_dtype in ((torch.int64, torch.bfloat16), (torch.int32, torch.float32)):
            ids = torch.randint(-3, E + 3, (T, top_k), generator=g, dtype=torch.int64)
            ids[:, 1] = ids[:, 0]  # a duplicate in every row
            ids = ids.to(ids_dtype).to(dev)
            w = torch.rand((T, top_k), generator=g).to(w_dtype).to(dev)
            # formhp-adaptk-1028: no mask, an all-ones mask (must equal no mask bit for bit) and a random row mask
            ones = torch.ones(T + 3, dtype=torch.int8, device=dev)
            rnd = (torch.rand(T + 3, generator=g) < 0.5).to(torch.int8).to(dev)
            # formhp-unmapfix-1030 READGUARD: a bound above every slot (must equal no bound bit for bit) and one at 100 of 0..199
            b_hi = torch.full((1,), 1 << 30, dtype=torch.int32, device=dev)
            b_mid = torch.full((1,), 100, dtype=torch.int32, device=dev)
            cases = [("none", None, None)] + ([("ones", ones, None), ("rand", rnd, None)] if with_rmask else [])
            if with_bound:
                cases += [("bound_hi", None, b_hi), ("bound_mid", rnd if with_rmask else None, b_mid)]
            base = None
            for label, rm, bd in cases:
                outs = []
                for fn in ("kernel", "ref"):
                    err = torch.zeros(1, dtype=torch.int64, device=dev)
                    cold = torch.full((1,), -7, dtype=torch.int64, device=dev)
                    heat = torch.zeros(E, dtype=torch.int32, device=dev)
                    rg = torch.zeros(1, dtype=torch.int64, device=dev) if bd is not None else None
                    if fn == "kernel":
                        got = window_prep(prep, ids, w, tier, slot, row, err, cold, heat, tier_host=tier_host, tier_cpu=tier_cpu,
                                          rmask=rm, bound=bd, rguard=rg)
                        if got is None:
                            return False, f"window_prep declined rows={T} mask={label}"
                    else:
                        got = reference_prep(ids, w, tier, slot, row, err, cold, heat, tier_host=tier_host, tier_cpu=tier_cpu,
                                             rmask=rm, bound=bd, rguard=rg)
                    outs.append((got, err.clone(), cold.clone(), heat.clone(), None if rg is None else rg.clone()))
                (ga, ea, ca, ha, ra), (gb, eb, cb, hb, rb) = outs
                outs = [o[:4] for o in outs]
                if (ra is None) != (rb is None) or (ra is not None and not torch.equal(ra, rb)):
                    return False, f"readguard count {ra} != {rb} at rows={T} case={label}"
                if label == "bound_hi":
                    (g0, e0, c0, h0) = base
                    if not (all(torch.equal(a, b) for a, b in zip(g0, ga)) and torch.equal(e0, ea) and torch.equal(c0, ca)
                            and torch.equal(h0, ha) and int(ra.item()) == 0):
                        return False, f"a bound above every slot differs from no bound at rows={T}"
                if label == "bound_mid" and bool((ga[4] >= 100).any()):
                    return False, f"a host slot >= the bound reached the host list at rows={T}"
                names = ("ids32", "w32", "cpu_slots", "cpu_w", "host_slots", "host_w")
                for name, a, b in zip(names, ga, gb):
                    if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
                        return False, f"{name} differs at rows={T} ids={ids_dtype} w={w_dtype} mask={label}"
                if not torch.equal(ea, eb):
                    return False, f"err {ea.tolist()} != {eb.tolist()} at rows={T} mask={label}"
                if not torch.equal(ca, cb):
                    return False, f"cold {ca.tolist()} != {cb.tolist()} at rows={T} mask={label}"
                if not torch.equal(ha, hb):
                    return False, f"heat differs at rows={T} mask={label}"
                if label == "none":
                    base = outs[0]
                elif label in ("bound_hi", "bound_mid"):
                    pass
                elif label == "ones":
                    (g0, e0, c0, h0), (g1, e1, c1, h1) = base, outs[0]
                    if not (all(torch.equal(a, b) for a, b in zip(g0, g1)) and torch.equal(e0, e1) and torch.equal(c0, c1)
                            and torch.equal(h0, h1)):
                        return False, f"all-ones mask differs from no mask at rows={T}"
                else:
                    live = row_live(rm, ids)
                    if bool((ga[0][~live] != -1).any()) or bool((ga[2][~live] != -1).any()) or bool((ga[4][~live] != -1).any()):
                        return False, f"a masked lane kept an expert at rows={T}"
    return True, "ok"
