# SPDX-License-Identifier: Apache-2.0
"""Form B tier classify as Triton kernels (design nf-formb-design-1025.md section 3.1 s2, WP15).

``formhp_tier_map.ExpertTierMap.classify`` is the torch reference: ``ids[T, k]`` of one layer ->
tier code / arena slot / CPU row per lookup. This module is the device form the decode graph and the
prefill chunk call instead, plus the two things the reference does not give a consumer directly:

* ``ids_by_tier[4, T, k]`` int32 -- the MASKED id lists: lane value is the tier-local id (arena slot
  for the GPU tiers, CPU row for the CPU tier) where the lookup belongs to the tier, ``-1`` elsewhere.
  ``ids_by_tier[TIER_HOST]`` is exactly what ``fused_marlin_moe`` wants as ``topk_ids`` in the
  filtered-lane (EP) form: -1 lanes are skipped by the GEMMs (``filtered_lanes.py``).
* the per-window UNIQUE set per tier -- ``uniq_*[4, E]`` (ascending expert id, ``-1`` padded) with
  ``uniq_count[4]``, the per-expert routed ``counts[E]`` (= the LFU-decay heat input for this window,
  exact ``bincount``) and ``compact_by_tier[4, T, k]`` (lane value = rank of the expert inside its
  tier's unique list, i.e. the row in a wave scratch, ``-1`` outside the tier). The CPU tier's unique
  list is the cold set a window must fetch / compute; the host tier's is the wave a prefill chunk
  converts into the native scratch.

Fixed shapes, no host synchronisation, no data-dependent launch: CUDA-graph safe (workspace tensors
are allocated by the wrapper from the caller's pool; pass a :class:`ClassifyWorkspace` to reuse them).

Out-of-range ids cannot raise on a device: such a lookup gets tier code ``INVALID_TIER`` (255), in no
mask and no unique list, slot/row sentinels, and ``err[0]`` is set to 1 (the reference raises
``TierMapError``). The caller reads ``err`` after the window, never inside the graph. Exception (formhp-adaptk-1028): id ``-1`` is a
masked verify row (FORMHP-ADAPTIVE-K) -- tier ``INVALID_TIER``, in no mask / list / count, and NOT an error.

Encoding is formhp_placement's: TIER_HOST=0, TIER_PEER1=1, TIER_PEER2=2, TIER_CPU=3, NO_SLOT=-1 (CPU
experts), NO_ROW=-1 (GPU experts). formhp-v100-1106: N partners -- seat s >= 2 has code peer_tier(s) = s + 2 (4, 5, ...); the
per-tier arrays have ``n_tiers_of(tier_map)`` rows (two partners: 4, as before; four: 6), the kernels take it as a constexpr. Parity oracle: :func:`classify_reference` (torch) which is built on
``ExpertTierMap.classify`` itself.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Optional

import torch
import triton
import triton.language as tl

from flliper.srt.formhp_placement import (
    TIER_CPU,
    TIER_HOST,
    TIER_PEER1,
    TIER_PEER2,
)
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap, TierMapError

N_TIERS = 4  # the two-partner world (host, peer1, peer2, cpu); N partners: n_tiers_of(tier_map)
INVALID_TIER = 255
TIER_ORDER = (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU)


def n_tiers_of(tier_map: ExpertTierMap) -> int:
    """formhp-v100-1106: the rows of the per-tier arrays for ``tier_map`` -- every code up to its highest (host, partners, cpu): 4 for
    two partners (exactly N_TIERS), 6 for four (codes 0..5)."""
    tiers = getattr(tier_map, "tiers", None) or TIER_ORDER
    n = max(N_TIERS, max(int(t) for t in tiers) + 1)
    if getattr(tier_map, "lent_enabled", False):
        # formhp-pincopy-1107 (S-E3 LENT): one more tier row -- the LENT code is the first code after the last partner, so the rows are 0..lent_code;
        # ``ids_by_tier[lent_code]`` / ``compact_by_tier`` / the unique list of that row are the window's lent lookups (slot = the band slot), the cold ring's input
        n = max(n, int(tier_map.lent_code) + 1)
    return n

__all__ = [
    "N_TIERS",
    "n_tiers_of",
    "INVALID_TIER",
    "ClassifyWorkspace",
    "TierWindow",
    "classify_triton",
    "classify_lookups",
    "reset_lookup_stats",
    "classify_reference",
]


# --------------------------------------------------------------------------------------
# kernels
# --------------------------------------------------------------------------------------
@triton.jit(do_not_specialize=["n", "layer"])
def _classify_lookups_kernel(
    ids_ptr,  # [n] any int
    tier_ptr,  # u8  [L, E]
    slot_ptr,  # i16 [L, E]
    row_ptr,  # i32 [L, E]
    out_tier_ptr,  # u8  [n]
    out_slot_ptr,  # i16 [n]
    out_row_ptr,  # i32 [n]
    out_by_tier_ptr,  # i32 [NT, n]
    counts_ptr,  # i32 [E]  (zeroed by the wrapper)
    err_ptr,  # i32 [1]  (zeroed by the wrapper)
    n,
    E,
    layer,
    BLOCK: tl.constexpr,
    NT: tl.constexpr,  # formhp-v100-1106: tier rows (n_tiers_of: 4 for two partners)
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    idv = tl.load(ids_ptr + offs, mask=m, other=0).to(tl.int32)
    valid = m & (idv >= 0) & (idv < E)
    safe = tl.where(valid, idv, 0)
    base = layer * E
    tier = tl.load(tier_ptr + base + safe, mask=valid, other=255)
    slot = tl.load(slot_ptr + base + safe, mask=valid, other=-1)
    row = tl.load(row_ptr + base + safe, mask=valid, other=-1)
    tl.store(out_tier_ptr + offs, tier, mask=m)
    tl.store(out_slot_ptr + offs, slot, mask=m)
    tl.store(out_row_ptr + offs, row, mask=m)
    for t in tl.static_range(NT):
        is_t = valid & (tier == t)
        if t == 3:  # TIER_CPU: its lane holds the CPU row
            local = row
        else:
            local = slot.to(tl.int32)
        tl.store(out_by_tier_ptr + t * n + offs, tl.where(is_t, local, -1), mask=m)
    tl.atomic_add(counts_ptr + safe, 1, mask=valid)
    # formhp-adaptk-1028: -1 is a MASKED verify row's lane (FORMHP-ADAPTIVE-K, the host's window prep writes it): no tier, not an error
    bad = m & (~valid) & (idv != -1)
    tl.atomic_max(err_ptr + tl.zeros_like(offs), bad.to(tl.int32), mask=bad)


@triton.jit(do_not_specialize=["layer"])
def _unique_per_tier_kernel(
    counts_ptr,  # i32 [E]
    tier_ptr,
    slot_ptr,
    row_ptr,
    uniq_expert_ptr,  # i32 [4, E]  (prefilled -1)
    uniq_slot_ptr,  # i32 [4, E]  (prefilled -1)
    uniq_row_ptr,  # i32 [4, E]  (prefilled -1)
    uniq_count_ptr,  # i32 [4]
    rank_of_ptr,  # i32 [E]     (prefilled -1)
    E,
    layer,
    BLOCK_E: tl.constexpr,
):
    t = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    me = e < E
    base = layer * E
    cnt = tl.load(counts_ptr + e, mask=me, other=0)
    tr = tl.load(tier_ptr + base + e, mask=me, other=255)
    pres = me & (cnt > 0) & (tr == t)
    pos = tl.cumsum(pres.to(tl.int32), axis=0) - 1
    slot = tl.load(slot_ptr + base + e, mask=me, other=-1).to(tl.int32)
    row = tl.load(row_ptr + base + e, mask=me, other=-1)
    tl.store(uniq_expert_ptr + t * E + pos, e, mask=pres)
    tl.store(uniq_slot_ptr + t * E + pos, slot, mask=pres)
    tl.store(uniq_row_ptr + t * E + pos, row, mask=pres)
    tl.store(rank_of_ptr + e, pos, mask=pres)
    tl.store(uniq_count_ptr + t, tl.sum(pres.to(tl.int32), axis=0))


@triton.jit(do_not_specialize=["n", "layer"])
def _compact_ids_kernel(
    ids_ptr,
    tier_ptr,  # u8 [L, E]
    rank_of_ptr,  # i32 [E]
    out_compact_ptr,  # i32 [NT, n]
    n,
    E,
    layer,
    BLOCK: tl.constexpr,
    NT: tl.constexpr,  # formhp-v100-1106: tier rows (n_tiers_of: 4 for two partners)
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    idv = tl.load(ids_ptr + offs, mask=m, other=0).to(tl.int32)
    valid = m & (idv >= 0) & (idv < E)
    safe = tl.where(valid, idv, 0)
    tier = tl.load(tier_ptr + layer * E + safe, mask=valid, other=255)
    rank = tl.load(rank_of_ptr + safe, mask=valid, other=-1)
    for t in tl.static_range(NT):
        tl.store(out_compact_ptr + t * n + offs, tl.where(valid & (tier == t), rank, -1), mask=m)


# --------------------------------------------------------------------------------------
# wrapper
# --------------------------------------------------------------------------------------
@dataclasses.dataclass
class ClassifyWorkspace:
    """Preallocated outputs for one (max lookups, E, device): reuse across layers/windows, e.g. allocate
    before CUDA-graph capture. ``classify_triton`` re-initialises what it needs (zero counts/err,
    -1 fill of the unique lists), all with device ops."""

    max_lookups: int
    num_experts: int
    device: torch.device
    n_tiers: int = N_TIERS  # formhp-v100-1106: rows of the per-tier arrays (n_tiers_of(tier_map); two partners: 4)

    def __post_init__(self):
        n, e, d = self.max_lookups, self.num_experts, self.device
        N_TIERS = int(self.n_tiers)  # noqa: N806 -- the allocation below reads the workspace's tier count
        self.tier = torch.empty(n, dtype=torch.uint8, device=d)
        self.slot = torch.empty(n, dtype=torch.int16, device=d)
        self.row = torch.empty(n, dtype=torch.int32, device=d)
        self.by_tier = torch.empty(N_TIERS * n, dtype=torch.int32, device=d)
        self.compact = torch.empty(N_TIERS * n, dtype=torch.int32, device=d)
        self.counts = torch.empty(e, dtype=torch.int32, device=d)
        self.err = torch.empty(1, dtype=torch.int32, device=d)
        self.uniq_expert = torch.empty((N_TIERS, e), dtype=torch.int32, device=d)
        self.uniq_slot = torch.empty((N_TIERS, e), dtype=torch.int32, device=d)
        self.uniq_row = torch.empty((N_TIERS, e), dtype=torch.int32, device=d)
        self.uniq_count = torch.empty(N_TIERS, dtype=torch.int32, device=d)
        self.rank_of = torch.empty(e, dtype=torch.int32, device=d)


@dataclasses.dataclass
class TierWindow:
    """Result of one window (one layer, T rows). Per-lookup tensors are [T, k] (``by_tier`` and
    ``compact_by_tier`` [4, T, k]); per-expert / per-tier tensors are [E] / [4, E] / [4]."""

    tier_of_ids: torch.Tensor  # uint8, INVALID_TIER for an out-of-range id
    local_slot: torch.Tensor  # int16, NO_SLOT on the cpu tier
    cpu_row: torch.Tensor  # int32, NO_ROW on GPU tiers
    ids_by_tier: torch.Tensor  # int32 [4, T, k], tier-local id or -1
    compact_by_tier: torch.Tensor  # int32 [4, T, k], rank in the tier's unique list or -1
    counts: torch.Tensor  # int32 [E], routed lookups per expert this window
    uniq_expert: torch.Tensor  # int32 [4, E], ascending expert ids, -1 padded
    uniq_slot: torch.Tensor  # int32 [4, E], arena slot per unique expert (-1 for cpu / padding)
    uniq_row: torch.Tensor  # int32 [4, E], cpu row per unique expert (-1 for GPU tiers / padding)
    uniq_count: torch.Tensor  # int32 [4]
    rank_of: torch.Tensor  # int32 [E], rank of an expert in its tier's unique list, -1 if not routed
    err: torch.Tensor  # int32 [1], 1 if any id was out of range

    def mask(self, tier: int) -> torch.Tensor:
        return self.tier_of_ids == tier

    def masks(self) -> Dict[int, torch.Tensor]:
        return {t: self.mask(t) for t in range(int(self.uniq_count.numel()))}  # every tier row (two partners: TIER_ORDER)

    def unique_experts(self, tier: int) -> torch.Tensor:
        """Host-side convenience (syncs): the tier's unique expert ids as a compact tensor."""
        return self.uniq_expert[tier, : int(self.uniq_count[tier])]


def _pow2_at_least(x: int) -> int:
    return 1 << max(0, (x - 1).bit_length())


def classify_triton(
    tier_map: ExpertTierMap,
    layer: int,
    ids: torch.Tensor,
    workspace: Optional[ClassifyWorkspace] = None,
    block: int = 256,
) -> TierWindow:
    """Triton classify of ``ids`` ([T, k] or flat) on ``layer``. ``tier_map`` tensors must live on the
    device of ``ids``. No sync, no host read of ``ids``."""
    if not (0 <= layer < tier_map.num_layers):
        raise TierMapError(f"layer {layer} outside 0..{tier_map.num_layers - 1}")
    if ids.device != tier_map.tier_of.device:
        raise TierMapError(f"ids on {ids.device}, tier map on {tier_map.tier_of.device}")
    if ids.dtype not in (torch.int32, torch.int64, torch.int16, torch.uint8, torch.int8):
        raise TierMapError(f"ids must be an integer tensor, got {ids.dtype}")
    shape = tuple(ids.shape) if ids.dim() > 1 else (ids.numel(),)
    flat = ids.reshape(-1).contiguous()
    n = flat.numel()
    e = tier_map.num_experts
    dev = flat.device
    ws = workspace
    nt = n_tiers_of(tier_map)
    if ws is None:
        ws = ClassifyWorkspace(max(n, 1), e, dev, n_tiers=nt)
    elif ws.max_lookups < n or ws.num_experts != e or ws.device != dev:
        raise TierMapError(
            f"workspace (max_lookups={ws.max_lookups}, E={ws.num_experts}, {ws.device}) does not fit "
            f"n={n} E={e} on {dev}"
        )
    elif ws.n_tiers < nt:
        raise TierMapError(f"workspace has {ws.n_tiers} tier rows, the tier map has codes up to {nt - 1} (n_tiers_of = {nt})")
    N_TIERS = int(ws.n_tiers)  # noqa: N806
    tier_t, slot_t, row_t = (x.contiguous() for x in (tier_map.tier_of, tier_map.slot_of, tier_map.cpu_row))
    ws.counts.zero_()
    ws.err.zero_()
    ws.uniq_expert.fill_(-1)
    ws.uniq_slot.fill_(-1)
    ws.uniq_row.fill_(-1)
    ws.uniq_count.zero_()
    ws.rank_of.fill_(-1)
    if n:
        grid = (triton.cdiv(n, block),)
        _classify_lookups_kernel[grid](
            flat, tier_t, slot_t, row_t, ws.tier, ws.slot, ws.row, ws.by_tier, ws.counts, ws.err,
            n, e, layer, BLOCK=block, NT=N_TIERS,
        )
    _unique_per_tier_kernel[(N_TIERS,)](
        ws.counts, tier_t, slot_t, row_t, ws.uniq_expert, ws.uniq_slot, ws.uniq_row, ws.uniq_count,
        ws.rank_of, e, layer, BLOCK_E=_pow2_at_least(e),
    )
    if n:
        _compact_ids_kernel[grid](flat, tier_t, ws.rank_of, ws.compact, n, e, layer, BLOCK=block, NT=N_TIERS)
    # the workspace may be larger than n: expose [..:n] views. by_tier / compact were written with row
    # stride n (the kernel argument), so the [4, n] view is contiguous over the first 4*n elements.
    return TierWindow(
        tier_of_ids=ws.tier[:n].reshape(shape),
        local_slot=ws.slot[:n].reshape(shape),
        cpu_row=ws.row[:n].reshape(shape),
        ids_by_tier=ws.by_tier[: N_TIERS * n].reshape(N_TIERS, *shape),
        compact_by_tier=ws.compact[: N_TIERS * n].reshape(N_TIERS, *shape),
        counts=ws.counts,
        uniq_expert=ws.uniq_expert,
        uniq_slot=ws.uniq_slot,
        uniq_row=ws.uniq_row,
        uniq_count=ws.uniq_count,
        rank_of=ws.rank_of,
        err=ws.err,
    )


def reset_lookup_stats(workspace: ClassifyWorkspace) -> None:
    """Zero the two accumulators :func:`classify_lookups` leaves to its caller (``counts`` and the sticky ``err``): two device fills.
    formhp-peerdev-1026: the peer's captured round calls this ONCE per round (48 windows of <= 80 lookups never overflow the int32
    counts within a round), not once per window like :func:`classify_triton`."""
    workspace.counts.zero_()
    workspace.err.zero_()


def classify_lookups(tier_map: ExpertTierMap, layer: int, ids: torch.Tensor, workspace: ClassifyWorkspace,
                     block: int = 256) -> torch.Tensor:
    """Only the per-lookup kernel of :func:`classify_triton` (formhp-peerdev-1026, the peer's device window): returns ``ids_by_tier``
    int32 ``[4, *ids.shape]`` (tier-local id or -1, out-of-range ids in no tier) written into ``workspace``; ``workspace.err`` is
    set (sticky, never cleared here) for an out-of-range id and ``counts`` accumulates -- reset both with :func:`reset_lookup_stats`.
    One launch, no fill, no sync, no host read of ``ids``: CUDA-graph safe. Same kernel, same lane values as ``classify_triton``.
    formhp-v100-1106: the workspace's ``n_tiers`` lanes are written (a partner's own lane is all it reads; a code at or above them is in
    no lane, as an out-of-range code always was)."""
    if not (0 <= layer < tier_map.num_layers):
        raise TierMapError(f"layer {layer} outside 0..{tier_map.num_layers - 1}")
    if ids.device != tier_map.tier_of.device:
        raise TierMapError(f"ids on {ids.device}, tier map on {tier_map.tier_of.device}")
    shape = tuple(ids.shape) if ids.dim() > 1 else (ids.numel(),)
    flat = ids.reshape(-1)
    if not flat.is_contiguous():
        raise TierMapError("classify_lookups needs contiguous ids (a copy would allocate per window)")
    n = flat.numel()
    ws = workspace
    if ws.max_lookups < n or ws.num_experts != tier_map.num_experts or ws.device != flat.device:
        raise TierMapError(
            f"workspace (max_lookups={ws.max_lookups}, E={ws.num_experts}, {ws.device}) does not fit "
            f"n={n} E={tier_map.num_experts} on {flat.device}"
        )
    if n:
        _classify_lookups_kernel[(triton.cdiv(n, block),)](
            flat, tier_map.tier_of, tier_map.slot_of, tier_map.cpu_row, ws.tier, ws.slot, ws.row, ws.by_tier, ws.counts, ws.err,
            n, tier_map.num_experts, layer, BLOCK=block, NT=int(ws.n_tiers),
        )
    return ws.by_tier[: ws.n_tiers * n].view(ws.n_tiers, *shape)


# --------------------------------------------------------------------------------------
# torch reference (built on ExpertTierMap.classify)
# --------------------------------------------------------------------------------------
def classify_reference(tier_map: ExpertTierMap, layer: int, ids: torch.Tensor) -> TierWindow:
    """Pure torch oracle for :func:`classify_triton` on VALID ids (the reference ``classify`` raises on
    others). Derived from ``ExpertTierMap.classify`` plus ``bincount`` / ``unique``; no kernel code."""
    cls = tier_map.classify(layer, ids)
    shape = tuple(cls.tier_of_ids.shape)
    flat_ids = ids.reshape(-1).long()
    n = flat_ids.numel()
    e = tier_map.num_experts
    dev = flat_ids.device
    tier = cls.tier_of_ids.reshape(-1)
    N_TIERS = n_tiers_of(tier_map)  # noqa: N806 -- formhp-v100-1106: the map's tier rows
    order = tuple(range(N_TIERS))  # every code in ascending order (two partners: TIER_ORDER)
    counts = torch.bincount(flat_ids, minlength=e).to(torch.int32)
    by_tier = torch.full((N_TIERS, n), -1, dtype=torch.int32, device=dev)
    compact = torch.full((N_TIERS, n), -1, dtype=torch.int32, device=dev)
    uniq_expert = torch.full((N_TIERS, e), -1, dtype=torch.int32, device=dev)
    uniq_slot = torch.full((N_TIERS, e), -1, dtype=torch.int32, device=dev)
    uniq_row = torch.full((N_TIERS, e), -1, dtype=torch.int32, device=dev)
    uniq_count = torch.zeros(N_TIERS, dtype=torch.int32, device=dev)
    rank_of = torch.full((e,), -1, dtype=torch.int32, device=dev)
    slot_of_l = tier_map.slot_of[layer].to(torch.int32)
    row_of_l = tier_map.cpu_row[layer].to(torch.int32)
    tier_of_l = tier_map.tier_of[layer]
    for t in order:
        m = tier == t
        local = cls.cpu_row.reshape(-1) if t == TIER_CPU else cls.local_slot.reshape(-1).to(torch.int32)
        by_tier[t] = torch.where(m, local, torch.full_like(local, -1))
        present = (counts > 0) & (tier_of_l == t)
        ue = torch.nonzero(present).reshape(-1).to(torch.int32)
        k = ue.numel()
        uniq_expert[t, :k] = ue
        uniq_slot[t, :k] = slot_of_l[ue.long()]
        uniq_row[t, :k] = row_of_l[ue.long()]
        uniq_count[t] = k
        rank_of[ue.long()] = torch.arange(k, dtype=torch.int32, device=dev)
    rk = rank_of[flat_ids]
    for t in order:
        compact[t] = torch.where(tier == t, rk, torch.full_like(rk, -1))
    return TierWindow(
        tier_of_ids=cls.tier_of_ids,
        local_slot=cls.local_slot,
        cpu_row=cls.cpu_row,
        ids_by_tier=by_tier.reshape(N_TIERS, *shape),
        compact_by_tier=compact.reshape(N_TIERS, *shape),
        counts=counts,
        uniq_expert=uniq_expert,
        uniq_slot=uniq_slot,
        uniq_row=uniq_row,
        uniq_count=uniq_count,
        rank_of=rank_of,
        err=torch.zeros(1, dtype=torch.int32, device=dev),
    )
