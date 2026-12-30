# SPDX-License-Identifier: Apache-2.0
"""Form B expert-tier map (design nf-formb-design-1025.md section 6 WP3).

The placement table says where an expert's BYTES live. This module answers the
per-token question the MoE forward actually asks: ``ids[T, k]`` arrived from
the router -- WHICH lookup goes to which tier, to which arena row there, and
which CPU row. It is the device-side mirror of the placement, as tensors, and
this file is the torch reference the Triton classify kernel (WP15) must be
parity-tested against.

Encoding is section 4.1's, identical to layers/moe/formhp_placement.py and to
the swap executor (layers/moe/formhp_swaps.py on branch wip/formhp-e-1025,
class TierTables): codes TIER_HOST=0, TIER_PEER1=1, TIER_PEER2=2, TIER_CPU=3;
``slot_of`` int16 with NO_SLOT=-1 for CPU-resident experts; ``cpu_row`` int32
with NO_ROW=-1 for GPU-resident experts. One encoding, three modules, no
translation layer.

Also here: the LFU-decay heat counter reference the adaptive tier (WP12) is
scored against -- ``h = h * decay + counts`` per round, the exact sequence a
boot's real counters must reproduce. The Triton kernel and the CUDA-graph-safe
classify come later (WP15); this module must not need them to be testable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

from flliper.srt.formhp_placement import (
    GPU_TIERS,
    NO_ROW,
    NO_SLOT,
    TIER_CPU,
    TIER_HOST,
    TIER_NAME,
    TIER_PEER1,
    TIER_PEER2,
    PlacementTables,
    gpu_tiers,
    is_peer_tier,
    lent_tier,
)

# Re-export the section 4.1 encoding so consumers import it from one place;
# these are the same objects formhp_placement.py (and the merged
# formhp_swaps.py) defines.
__all_encoding__ = (
    "GPU_TIERS", "NO_ROW", "NO_SLOT", "TIER_CPU", "TIER_HOST", "TIER_NAME",
    "TIER_PEER1", "TIER_PEER2",
)

__all__ = [
    "TierMapError",
    "ExpertTierMap",
    "TierClassification",
    "lfu_decay_update",
    "HeatCounterReference",
]


class TierMapError(ValueError):
    """The tier map or a classify() input violates section 4.1."""


@dataclass(frozen=True)
class TierClassification:
    """Result of one classify() call. All tensors are [T, k], same device as
    ``ids``. The masks are a strict partition of the lookups: stacked, they
    sum to exactly 1 in every position -- that property IS the correctness of
    this call, and WP15's kernel is parity-tested on it."""

    tier_of_ids: torch.Tensor              # uint8 code per lookup
    masks: Dict[int, torch.Tensor]         # tier -> bool [T, k]
    local_slot: torch.Tensor               # int16, NO_SLOT on the cpu tier
    cpu_row: torch.Tensor                  # int32, NO_ROW on GPU tiers

    def lent_ids(self, ids: torch.Tensor, lent_code: int) -> torch.Tensor:
        """The expert ids of the LENT lookups (``ids`` where the lookup's tier is ``lent_code``), -1 elsewhere: the cold ring's ``lent_ids``."""
        m = self.masks.get(int(lent_code))
        if m is None:
            return torch.full_like(ids, -1)
        return torch.where(m.reshape(ids.shape), ids, torch.full_like(ids, -1))

    def positions(self, tier: int) -> torch.Tensor:
        """Flat indices of the lookups belonging to ``tier``."""
        return torch.nonzero(self.masks[tier].reshape(-1)).squeeze(1)


def _check_capacity_consistent(tier_of: torch.Tensor, slot_of: torch.Tensor,
                               cpu_row: torch.Tensor) -> None:
    if tier_of.dtype != torch.uint8 or slot_of.dtype != torch.int16 or cpu_row.dtype != torch.int32:
        raise TierMapError(
            f"dtypes must be uint8/int16/int32, got {tier_of.dtype}/"
            f"{slot_of.dtype}/{cpu_row.dtype}"
        )
    if not (tier_of.shape == slot_of.shape == cpu_row.shape) or tier_of.ndim != 2:
        raise TierMapError(f"shape mismatch: {tuple(tier_of.shape)} vs "
                           f"{tuple(slot_of.shape)} vs {tuple(cpu_row.shape)}")


#: formhp-unmapfix-1030: ``ExpertTierMap.host_slot_rows`` value of a layer with no bound (above every int16 slot)
HOST_ROWS_NO_BOUND = 1 << 30


class ExpertTierMap:
    """Device tensors of the placement plus the classify reference.

    Built from :class:`flliper.srt.formhp_placement.PlacementTables` (the WP2
    builder) or from raw arrays; moved to the running device once at init.
    ``classify`` is pure gather + compare -- no host sync inside beyond the
    one indexing tensor op chain, which is what lets the Triton kernel replace
    it 1:1 later.
    """

    def __init__(self, tier_of: torch.Tensor, slot_of: torch.Tensor,
                 cpu_row: torch.Tensor, device: Optional[str] = None, *, n_peers: int = 2):
        _check_capacity_consistent(tier_of, slot_of, cpu_row)
        # formhp-v100-1106: the partner cards this map partitions over (seat order, ``formhp_placement.peer_tier``). The v2
        # pair is the floor: its four masks (host, peer1, peer2, cpu) are always there, exactly as before.
        if int(n_peers) < 1:
            raise TierMapError(f"n_peers must be >= 1, got {n_peers}")
        self.n_peers = max(2, int(n_peers))
        self.tiers: Tuple[int, ...] = (*gpu_tiers(self.n_peers), TIER_CPU)
        #: formhp-pincopy-1107 (S-E3 LENT): the code a lent expert carries (the first code after the last partner), whether the classify kernels carry its tier row
        #: (``lent_enabled``: set once at the boot when the lend feature is built -- the kernels' row count is a constexpr), and whether any cell is LENT right now
        #: (``lent_active``: written by the commit that applies a lend / return; while False ``classify`` is exactly what it was)
        self.lent_code: int = lent_tier(self.n_peers)
        self.lent_enabled: bool = False
        self.lent_active: bool = False
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # formhp-prefill3-1026: the HOST-side mirror of "which CPU row is live" (tier == CPU), built from the host
        # tensors before the move (no device read) and kept current by ``formhp_control.apply_cells`` -- the one
        # writer of a live map. The prefill cold stream streams only these rows (a standby row of a host-resident
        # expert carries no lookup; formb31 streamed 4197 such rows = 37 % of its H2D bytes).
        self._host_rows: Optional[np.ndarray] = None
        if tier_of.device.type == "cpu" and cpu_row.device.type == "cpu":
            self._host_rows = np.where(tier_of.numpy() == TIER_CPU, cpu_row.numpy(), NO_ROW).astype(np.int32)
        self.version = 0
        self._live_cache: Dict[int, Tuple[int, List[int]]] = {}
        # formhp-hostrunde2-1027: a HOST copy of the three tables (same dtypes and shapes), kept current by note_cells --
        # apply_cells is the one writer of a live map -- so the control digest of a COMMIT needs no device read (a .cpu()
        # of the device tables waits for everything queued on the stream: the draft in flight and the landing copies).
        self._host_tabs: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        if tier_of.device.type == "cpu" and slot_of.device.type == "cpu" and cpu_row.device.type == "cpu":
            self._host_tabs = (tier_of.clone(), slot_of.clone(), cpu_row.clone())
        self.tier_of = tier_of.to(dev)
        self.slot_of = slot_of.to(dev)
        self.cpu_row = cpu_row.to(dev)
        self.device = dev
        # formhp-unmapfix-1030 FORMHP-MAP-READGUARD: int32 [L] rows of the 5090 arena that HAVE pages per layer (the decode
        # window routes a host cell at a slot >= it as a miss instead of reading an unmapped row). Allocated here, before any
        # graph capture takes its address; NO_BOUND until the host's KV-elastic arena writes it (only ever in place, after the
        # fence of ``ArenaRows.set_rows``). Peers and boots without an elastic arena keep NO_BOUND: nothing is routed away.
        self.host_slot_rows = torch.full((int(tier_of.shape[0]),), HOST_ROWS_NO_BOUND, dtype=torch.int32, device=dev)
        #: int64 [L]: host lookups the READGUARD routed away per layer (cumulative; read one round late with the window stats)
        self.readguard_hits = torch.zeros((int(tier_of.shape[0]),), dtype=torch.int64, device=dev)

    # -- host mirror of the live CPU rows (formhp-prefill3-1026) ---------------------------------------------------
    def host_cpu_rows(self) -> np.ndarray:
        """int32 [L, E]: the CPU row of every expert whose tier is CPU, NO_ROW elsewhere (host numpy, no device read
        after the first call)."""
        if self._host_rows is None:
            tier = self.tier_of.detach().cpu().numpy()
            row = self.cpu_row.detach().cpu().numpy()
            self._host_rows = np.where(tier == TIER_CPU, row, NO_ROW).astype(np.int32)
        return self._host_rows

    def note_cells(self, cells: np.ndarray) -> None:
        """Mirror an applied cell list ``(layer, expert, tier, slot, cpu_row)`` (``apply_cells`` calls this)."""
        hr = self.host_cpu_rows()
        arr = np.asarray(cells, np.int64).reshape(-1, 5)
        for l, e, t, _s, r in arr.tolist():
            hr[l, e] = r if t == TIER_CPU else NO_ROW
        ht = getattr(self, "_host_tabs", None)
        if ht is not None and arr.size:
            li = torch.from_numpy(arr[:, 0].copy())
            ei = torch.from_numpy(arr[:, 1].copy())
            ht[0][li, ei] = torch.from_numpy(arr[:, 2].astype(np.uint8)).to(ht[0].dtype)
            ht[1][li, ei] = torch.from_numpy(arr[:, 3].astype(np.int16)).to(ht[1].dtype)
            ht[2][li, ei] = torch.from_numpy(arr[:, 4].astype(np.int32)).to(ht[2].dtype)
        posted = getattr(self, "_posted", None)
        if posted is not None and posted.confirmed and arr.size:
            posted.prune(arr)   # formhp-tiermap-1109: a later edit of a cell of the (event-pending) posted record stands over the posted value
        self.version += 1

    # -- host copy of the three tables (formhp-hostrunde2-1027) -------------------------------------------------------
    def host_tables(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """CPU copies of (tier_of, slot_of, cpu_row): no device read after the first call (which reads the device once,
        stream-ordered behind every queued edit)."""
        if self._host_tabs is None:
            self._host_tabs = tuple(t.detach().cpu().clone() for t in (self.tier_of, self.slot_of, self.cpu_row))
        return self._host_tabs

    def verify_host_tables(self, read: Optional[Tuple[torch.Tensor, ...]] = None) -> int:
        """Cells where the host copy disagrees with the device tables (ONE device read; called with verify_host_rows). A
        disagreement re-reads the copy from the device; 0 = in step -- also while a switch is on its way that the device
        has and the copy gets once every card has answered (``formhp_control.post_open``: its confirm writes the cells). ``read`` = the three tables, read already."""
        if self._host_tabs is None:
            return 0
        fresh = tuple(d.detach().cpu().clone() for d in (read if read is not None else (self.tier_of, self.slot_of, self.cpu_row)))

        def off(tabs) -> int:
            return sum(int((d != h).sum()) for h, d in zip(tabs, fresh))

        bad = off(self._host_tabs)
        if bad and getattr(self, "_posted", None) is not None:
            from flliper.srt.layers.moe.formhp_control import overlay_tables, posted_cells_for

            cells = posted_cells_for(self, True)
            if cells is not None and not off(overlay_tables(self._host_tabs, cells)):
                return 0
        if bad:
            self._host_tabs = fresh
        return bad

    def verify_host_rows(self, read: Optional[Tuple[torch.Tensor, ...]] = None) -> int:
        """Cells where the host mirror disagrees with the device map (ONE device->host read; boot self-test and the prefill round
        end). A disagreement re-reads the mirror from the device (named by the caller); 0 = in step. qwen-1226: ``read`` = (tier_of, slot_of, cpu_row) as the card had them behind the pass's last
        classification, on the host already (formhp_pass_end): nothing is read off the card."""
        tier, _slot, row = read if read is not None else (self.tier_of, self.slot_of, self.cpu_row)
        dev = torch.where(tier == TIER_CPU, row, torch.full_like(row, NO_ROW)).cpu().numpy()
        hr = self.host_cpu_rows()
        bad = int((dev.astype(np.int32) != hr).sum())
        if bad:
            self._host_rows = dev.astype(np.int32)
            self.version += 1
        tb = self.verify_host_tables(read)  # formhp-hostrunde2-1027: the digest's host copy, same guard, same moment
        if tb:
            logger.error("FORMHP-TIERMAP HOST-TABLES RESYNC cells=%d: the host copy the control digest reads was out of step "
                         "with the device tables; re-read (apply_cells is the one writer -- this is the guard)", tb)
        return bad

    def live_cpu_rows(self, layer: int) -> List[int]:
        """Sorted CPU rows of ``layer`` that hold a CPU-tier expert (the rows a prefill cold stream must stream)."""
        got = self._live_cache.get(int(layer))
        if got is not None and got[0] == self.version:
            return got[1]
        r = self.host_cpu_rows()[int(layer)]
        rows = sorted(int(v) for v in r[r >= 0].tolist())
        self._live_cache[int(layer)] = (self.version, rows)
        return rows

    @property
    def num_layers(self) -> int:
        return int(self.tier_of.shape[0])

    @property
    def num_experts(self) -> int:
        return int(self.tier_of.shape[1])

    @classmethod
    def from_placement(cls, tables: PlacementTables, device: Optional[str] = None) -> "ExpertTierMap":
        tables.validate()
        return cls(
            torch.from_numpy(tables.tier_of.copy()),
            torch.from_numpy(tables.slot_of.copy()),
            torch.from_numpy(tables.cpu_row.copy()),
            device=device,
            n_peers=max(2, sum(1 for t in tables.capacity if is_peer_tier(t))),
        )

    def classify(self, layer: int, ids: torch.Tensor, *, check: bool = True, noread: bool = False) -> TierClassification:
        """Partition the router's top-k ids of one layer by tier.

        ``ids`` is int (any int dtype), [T, k] or flat [T*k]. Returns the
        per-lookup tier code, the four masks (strict partition), the arena
        row on the tier's GPU arena (NO_SLOT if cpu-resident) and the CPU row
        (NO_ROW if GPU-resident).
        """
        if not (0 <= layer < self.num_layers):
            raise TierMapError(f"layer {layer} outside 0..{self.num_layers - 1}")
        if ids.dim() == 1:
            shape = (-1,)
        else:
            shape = tuple(ids.shape)
        flat = ids.reshape(-1).long()
        masked = None
        if noread:
            # formhp-pf2b-nosync-1124 (101): no read to the host -- the masked lanes (-1) are handled on the card for every call (three cheap device
            # ops), the range check is left out (the ids are the router's top-k of this model: 0..num_experts-1 or -1). For a caller whose thread
            # must not wait for the card at every layer (a PF2b stage pass: the ids are this call's own router output, so the read waited for
            # the whole layer queued before it).
            masked = flat < 0
            flat = flat.clamp(min=0)
        elif check and flat.numel():
            # formhp-q: ONE device->host read for the range check (was min and max read separately: two
            # syncs per window on host and peers). ``check=False`` is for a caller that already checked the
            # range in its own fused read (FormhpHostRuntime._window).
            lo, hi = (int(v) for v in torch.stack(torch.aminmax(flat)).tolist())
            if lo < -1 or hi >= self.num_experts:
                raise TierMapError(
                    f"id outside 0..{self.num_experts - 1}: min {lo}, max {hi} (layer {layer})"
                )
            if lo == -1:
                # formhp-adaptk-1028: -1 = a MASKED verify row's lane (FORMHP-ADAPTIVE-K): no tier, no slot, no row
                masked = flat < 0
                flat = flat.clamp(min=0)
        tier = self.tier_of[layer].index_select(0, flat)
        slot = self.slot_of[layer].index_select(0, flat)
        row = self.cpu_row[layer].index_select(0, flat)
        if masked is not None:
            tier = torch.where(masked, torch.full_like(tier, 255), tier)
            slot = torch.where(masked, torch.full_like(slot, -1), slot)
            row = torch.where(masked, torch.full_like(row, -1), row)
        masks = {
            tier_id: (tier == tier_id).reshape(shape) for tier_id in getattr(self, "tiers", (*GPU_TIERS, TIER_CPU))
        }
        if self.lent_active:        # formhp-pincopy-1107: a LENT lookup is a cold lookup with a GPU source (its own mask; no CPU row, never the door)
            masks[self.lent_code] = (tier == self.lent_code).reshape(shape)
        return TierClassification(
            tier_of_ids=tier.reshape(shape).to(torch.uint8),
            masks=masks,
            local_slot=slot.reshape(shape).to(torch.int16),
            cpu_row=row.reshape(shape).to(torch.int32),
        )

    def lent_lookups(self, layer: int, ids: torch.Tensor) -> torch.Tensor:
        """formhp-pincopy-1107: the LENT lookups of one window straight from the map -- ``ids`` where ``tier_of[layer][id] == lent_code``, -1 elsewhere (and for ids < 0).
        Two device ops (an index_select and a compare), no read to the host; the fused C++ prefill classify partitions only HOST / CPU, so the LENT share is taken here."""
        flat = ids.reshape(-1).long()
        tier = self.tier_of[int(layer)].index_select(0, flat.clamp(min=0))
        keep = (tier == self.lent_code) & (flat >= 0)
        return torch.where(keep, flat, torch.full_like(flat, -1)).reshape(ids.shape).to(torch.int32)

    # -- formhp-v100-1106 S5e: the HOST's prefill view (the x4 V100's unmirrored experts on the CPU path) ------------------------
    def set_prefill_copies(self, copies: Dict[int, Dict[int, int]]) -> "ExpertTierMap":
        """``copies[layer][expert] = CPU row`` of a PREFILL COPY (formhp_construct.append_prefill_copies): the prefill view maps
        those experts to the CPU tier at their copy row; decode (this map) keeps them on their partner tier. Returns the view."""
        tabs = [t.detach().cpu().clone() for t in self.host_tables()]
        tier_of, slot_of, cpu_row = tabs
        self._pf_copies = {int(l): {int(e): int(r) for e, r in d.items()} for l, d in copies.items()}
        for l, d in self._pf_copies.items():
            for e, r in d.items():
                tier_of[l, e], slot_of[l, e], cpu_row[l, e] = TIER_CPU, NO_SLOT, r
        v = ExpertTierMap(tier_of, slot_of, cpu_row, device=str(self.tier_of.device), n_peers=self.n_peers)
        v.host_slot_rows = self.host_slot_rows      # one READGUARD bound, one counter
        v.readguard_hits = self.readguard_hits
        v._is_prefill_view = True
        self._pf_view = v
        return v

    def has_prefill_copies(self) -> bool:
        return getattr(self, "_pf_view", None) is not None

    def prefill_view(self) -> "ExpertTierMap":
        """The map a PREFILL window classifies with: this map when there are no prefill copies (the v2 host: the very same object)."""
        return getattr(self, "_pf_view", None) or self

    def tier_capacities(self) -> Dict[int, int]:
        row = self.tier_of[0]
        return {t: int((row == t).sum()) for t in getattr(self, "tiers", (*GPU_TIERS, TIER_CPU))}


# --------------------------------------------------------------------------
# LFU-decay heat counters (reference implementation for the adaptive tier)
# --------------------------------------------------------------------------
def lfu_decay_update(heat: torch.Tensor, counts: torch.Tensor, decay: float) -> torch.Tensor:
    """ONE round of section 4.1's heat: ``h = h * decay + counts``. Decay
    first, then add -- a counter is aged to the round its new counts belong
    to, never to the next one. Reference for the boot's in-forward counters
    and for WP12's swap triggers."""
    if not (0.0 < decay <= 1.0):
        raise TierMapError(f"decay must be in (0, 1], got {decay}")
    if heat.shape != counts.shape:
        raise TierMapError(f"heat {tuple(heat.shape)} vs counts {tuple(counts.shape)}")
    return heat * decay + counts.to(heat.dtype)


class HeatCounterReference:
    """Stateful [layers][experts] LFU-decay counters. update() ages every
    layer by ``decay`` and adds the round's routed ids to ``layer``. This is
    the sequence the adaptive tier reads; a boot whose counters differ from
    this on the same id stream is a defect, and the WP13 instruments print
    the comparison."""

    def __init__(self, num_layers: int, num_experts: int, decay: float,
                 device: Optional[str] = None):
        self.decay = float(decay)
        dev = device or "cpu"
        self.heat = torch.zeros((num_layers, num_experts), dtype=torch.float64, device=dev)

    def update(self, layer: int, ids: torch.Tensor) -> torch.Tensor:
        """One MoE forward on ``layer`` with router ids [T, k] (any int).
        All layers age by ``decay`` (the round count is global); the new
        counts land on ``layer`` after the ageing."""
        if not (0 <= layer < self.heat.shape[0]):
            raise TierMapError(f"layer {layer} outside 0..{self.heat.shape[0] - 1}")
        flat = ids.reshape(-1).long()
        if flat.numel() and (int(flat.min()) < 0 or int(flat.max()) >= self.heat.shape[1]):
            raise TierMapError(f"id outside 0..{self.heat.shape[1] - 1} (layer {layer})")
        counts = torch.bincount(flat, minlength=int(self.heat.shape[1])).to(self.heat.dtype)
        aged = self.heat * self.decay
        aged[layer] = aged[layer] + counts
        self.heat = aged
        return self.heat

    def counts_round(self, layer: int, ids: torch.Tensor) -> torch.Tensor:
        """Decay-then-add for ONE layer without ageing the rest (used by
        tests and by any caller that scores a single layer's stream)."""
        flat = ids.reshape(-1).long()
        counts = torch.bincount(flat, minlength=int(self.heat.shape[1])).to(self.heat.dtype)
        out = self.heat * self.decay
        out[layer] = out[layer] + counts
        return out
