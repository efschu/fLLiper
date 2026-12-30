# SPDX-License-Identifier: Apache-2.0
"""Form B (formhp) WP12 -- the adaptive swap executor.

Design: ``nf-formb-design-1025.md`` §4.3 / §6 row WP12, with the change of 25.10.2026:
at runtime the heat order is STRICT

    5090 (host)  >  3080 peers  >  CPU

and that includes PROMOTIONS from a peer to the host. A hot expert on a 3080
that becomes hotter than the coldest host-resident expert exchanges places with
it as a PAIR over a DIRECT P2P copy across the PCIe switch (ACS redirect is off;
barlink / cudaMemcpyPeer) -- not over the RAM bounce of design §4.3. CPU <->
peer and CPU <-> host pairs are one H2D plus one D2H with a CPU re-layout.

WHAT THIS MODULE IS
-------------------
* :class:`TierTables` -- the §4.1 structure ``tier_of[L][E] uint8``,
  ``slot_of[L][E] int16``, ``cpu_row[L][E] int32`` (numpy, host mirror). Logical
  ids never change; only these tables are edited.
* :func:`build_pair_ops` -- turns one :class:`TieredSwap` into an ordered
  two-phase copy program (read-before-write hazards resolved with staging, see
  below) plus the table edit. Pure; no copies happen here.
* :class:`SwapExecutor` -- per-layer :class:`HeatWindow` bookkeeping, planning
  with the shared three-tier planner (``plan_tiered_swaps``; there is no second
  planner), a per-step byte cap, a graph-capture guard, and the issue / fence /
  commit sequence that runs BETWEEN graph replays on a side stream.
* :class:`RecordingBackend` (tests) and :class:`TorchCopyBackend` (real
  ``Tensor.copy_`` on a side stream) implementing the :class:`CopyBackend`
  protocol.

INVARIANTS (each has a test)
----------------------------
* Pairs only: every tier's resident count is invariant; the VRAM ledger is
  never re-priced.
* Every expert is in exactly one tier; slots of a GPU tier are a permutation of
  ``range(capacity)`` per layer, CPU rows a permutation of ``range(cpu_cap)``.
* Strict order after convergence (planner fixed point, see
  :func:`plan_tiered_swaps`).
* Bytes moved over a link per step <= ``max_bytes_per_step``.
* host <-> peer pairs take the P2P path when the card pair has peer access;
  without it the pair degrades, by name, to a RAM bounce (``RAM_BOUNCE``).
* No planning at all while a graph capture is flagged.

COPY PROGRAM (why two phases and staging)
-----------------------------------------
A pair exchanges two slots, so a naive "copy A over B, copy B over A" destroys
one side. Each pair is therefore executed as

    phase 0  (concurrent, both link directions): read both experts out into
             staging -- device scratch slot on the receiving card for a P2P pair,
             pinned host staging for H2D/D2H pairs;
    phase 1  (concurrent): staging -> final slot / CPU row.

Phase 0 only reads the two source locations and phase 1 only writes them, so no
copy ever overwrites bytes another copy of the same pair still needs. Link bytes
are the bytes that cross a link: P2P pair 2 x B; H2D+D2H pair 2 x B; RAM bounce
4 x B (the local D2D / CPU relayout steps are not link bytes). B = bytes of one
expert-layer (NVFP4: 2.637 MiB).

WHEN THE TABLES CHANGE
----------------------
The destination slot of a pair is the victim's slot, which the captured classify
kernel still routes the victim to until the tables flip. Copies therefore must
not run concurrently with a graph replay that reads those slots. The executor
runs between replays: issue copies on the side stream, record a fence, flip the
tables on that same side stream (``publish_tables``), and the main stream waits
on the fence event before the next replay (:meth:`CopyBackend.fence` returns the
handle). The per-step byte cap is what bounds that wait. A spare-slot scheme
(copy into a spare slot while replays run, flip, recycle the old slot) would hide
the copy time too but costs one expert slot per tier and layer; it is left as a
named later lever, not done here.

TIER MAP ALIGNMENT
------------------
Branch ``wip/formhp-a-1025`` (WP1/2/3, ``formhp_tier_map.py``) had no commits
when this was written, so this module implements the design's §4.1 structure
directly (:class:`TierTables`). :class:`SwapExecutor` only needs an object with
``tier_of`` / ``slot_of`` / ``cpu_row`` array attributes (numpy or CPU torch
tensors indexed ``[layer, expert]``); the tier CODES are the ones defined in
``expert_heat_migration`` (host 0, peer1 1, peer2 2, cpu 3).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import (
    Callable,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

import numpy as np

from flliper.srt.formhp_plan import EXPERT_LAYER_BYTES
from flliper.srt.layers.moe.expert_heat_migration import (
    DEFAULT_TIER_CLASS,
    TIER_CPU,
    TIER_HOST,
    TIER_PEER1,
    TIER_PEER2,
    HeatMigrationConfig,
    HeatWindow,
    TieredSwap,
)

__all__ = [
    "EXPERT_LAYER_BYTES_NVFP4",
    "GPU_TIERS",
    "STAGE_A",
    "STAGE_B",
    "CopyKind",
    "CopyOp",
    "PairProgram",
    "TierTables",
    "CopyBackend",
    "RecordingBackend",
    "TorchCopyBackend",
    "SwapExecutorConfig",
    "SwapStats",
    "StepReport",
    "SwapExecutor",
    "build_pair_ops",
    "apply_pair_edit",
    "check_tier_invariants",
    "torch_p2p_ok",
]

# One authority for the expert-layer size: formhp_plan.EXPERT_LAYER_BYTES (2_764_824,
# WP7 measured byte-exact from the checkpoint; replaces the earlier 2.637 MiB estimate
# = 2_765_095). The NVFP4 name stays as an alias for existing importers.
EXPERT_LAYER_BYTES_NVFP4 = EXPERT_LAYER_BYTES

GPU_TIERS: Tuple[int, ...] = (TIER_HOST, TIER_PEER1, TIER_PEER2)
# formhp-v100-1106: the placement's names (peer3, peer4, ... for further partner codes on lookup; the v2 four unchanged)
from flliper.srt.formhp_placement import TIER_NAME as _TIER_NAME, gpu_tiers_of as _gpu_tiers_of  # noqa: E402


def _tiers_of(capacity_or_codes) -> Tuple[int, ...]:
    """formhp-v100-1106: GPU_TIERS + any further partner tier among the keys / codes (seat order), then TIER_CPU -- for the v2
    pair exactly ``(*GPU_TIERS, TIER_CPU)``."""
    extra = tuple(t for t in _gpu_tiers_of(capacity_or_codes) if t not in GPU_TIERS)
    return (*GPU_TIERS, *extra, TIER_CPU)

NO_SLOT = -1  # slot_of value of a CPU-resident expert
NO_ROW = -1  # cpu_row value of a GPU-resident expert
# Staging "slots" (negative, so they can never collide with a real slot / row).
# For a GPU tier STAGE_A is that card's one scratch expert-slot; for the CPU tier
# STAGE_A / STAGE_B are the two pinned staging rows.
STAGE_A = -2
STAGE_B = -3


class CopyKind(enum.Enum):
    P2P = "p2p"  # GPU -> GPU over the switch (cudaMemcpyPeer)
    H2D = "h2d"  # pinned host staging -> GPU slot
    D2H = "d2h"  # GPU slot -> pinned host staging
    D2D = "d2d"  # local copy inside one card (scratch -> slot)
    RELAYOUT_C2G = "relayout_c2g"  # CPU row (CPU layout) -> pinned staging (GPU layout)
    RELAYOUT_G2C = "relayout_g2c"  # pinned staging (GPU layout) -> CPU row

    @property
    def crosses_link(self) -> bool:
        return self in (CopyKind.P2P, CopyKind.H2D, CopyKind.D2H)


@dataclass(frozen=True)
class CopyOp:
    kind: CopyKind
    layer: int
    expert: int
    src_tier: int
    src_slot: int
    dst_tier: int
    dst_slot: int
    nbytes: int
    phase: int


@dataclass(frozen=True)
class PairProgram:
    """Copy program + table edit of one pair on one layer."""

    layer: int
    swap: TieredSwap
    path: str  # "p2p" | "h2d_d2h" | "ram_bounce"
    ops: Tuple[CopyOp, ...]
    link_bytes: int
    # Final placement: expert -> (tier, slot, cpu_row)
    new_promote: Tuple[int, int, int]
    new_demote: Tuple[int, int, int]


# --------------------------------------------------------------------------- tables


class TierTables:
    """The §4.1 tables, host mirror. Index ``[layer, expert]``.

    ``slot_of`` is the row inside the tier's arena for GPU tiers (``NO_SLOT`` for
    CPU), ``cpu_row`` the row in the CPU arena (``NO_ROW`` for GPU tiers).
    """

    __slots__ = ("tier_of", "slot_of", "cpu_row", "gen", "_occ")

    def __init__(self, tier_of: np.ndarray, slot_of: np.ndarray, cpu_row: np.ndarray):
        #: formhp-noinline-1107 (review 230v7k): a generation counter every WRITER of the mirror bumps (``touch``) -- the cascade's placement fingerprint is recomputed
        #: (crc32 over the three arrays) only when it moved, not at every plan boundary; a missed writer is caught by the cascade's periodic audit and counted
        self.gen = 0
        self._occ: Any = None
        if not (tier_of.shape == slot_of.shape == cpu_row.shape and tier_of.ndim == 2):
            raise ValueError("tier_of / slot_of / cpu_row must share one [L, E] shape")
        self.tier_of = tier_of
        self.slot_of = slot_of
        self.cpu_row = cpu_row

    def touch(self) -> None:
        """a writer of ``tier_of`` / ``slot_of`` / ``cpu_row`` calls this after its edit (the placement generation)"""
        self.gen += 1

    def occupied(self) -> np.ndarray:
        """nemochonk-1223: ``[tier, layer, slot] -> expert`` (-1 = nobody), from ``tier_of`` / ``slot_of``; experts without a slot (the CPU tier) are not in it. Built once a
        placement generation (:meth:`touch`), read only. What a switch's checks ask of every destination they looked for in the layer's 512 experts before."""
        t, s = self.tier_of, self.slot_of
        kept = self._occ
        if kept is not None and kept[0] == self.gen and kept[1] is t and kept[2] is s:
            return kept[3]
        l, e = np.nonzero(s >= 0)
        tt, ss = t[l, e].astype(np.intp), s[l, e].astype(np.intp)
        occ = np.full((int(tt.max()) + 1 if tt.size else 1, t.shape[0], int(ss.max()) + 1 if ss.size else 1), -1, np.int32)
        occ[tt, l, ss] = e
        self._occ = (self.gen, t, s, occ)
        return occ

    @property
    def n_layers(self) -> int:
        return int(self.tier_of.shape[0])

    @property
    def n_experts(self) -> int:
        return int(self.tier_of.shape[1])

    @classmethod
    def initial(
        cls,
        n_layers: int,
        n_experts: int,
        capacity: Mapping[int, int],
        order: Optional[np.ndarray] = None,
    ) -> "TierTables":
        """Deal experts to tiers by ``order[layer]`` (best first): host card
        first, then peer1, peer2, remainder to the CPU tier (design §4.1).
        ``order`` defaults to ascending id."""
        total = sum(int(capacity[t]) for t in _tiers_of(capacity))
        if total != n_experts:
            raise ValueError(f"capacities sum to {total}, need {n_experts}")
        tier_of = np.zeros((n_layers, n_experts), np.uint8)
        slot_of = np.full((n_layers, n_experts), NO_SLOT, np.int16)
        cpu_row = np.full((n_layers, n_experts), NO_ROW, np.int32)
        for l in range(n_layers):
            ids = np.arange(n_experts) if order is None else np.asarray(order[l])
            pos = 0
            for t in _tiers_of(capacity):
                chunk = ids[pos : pos + int(capacity[t])]
                pos += int(capacity[t])
                tier_of[l, chunk] = t
                if t == TIER_CPU:
                    cpu_row[l, chunk] = np.arange(len(chunk), dtype=np.int32)
                else:
                    slot_of[l, chunk] = np.arange(len(chunk), dtype=np.int16)
        return cls(tier_of, slot_of, cpu_row)

    def tier_counts(self, layer: int) -> Dict[int, int]:
        row = self.tier_of[layer]
        return {t: int((row == t).sum()) for t in _tiers_of(np.unique(np.asarray(row)).tolist())}

    def copy(self) -> "TierTables":
        return TierTables(self.tier_of.copy(), self.slot_of.copy(), self.cpu_row.copy())


def check_tier_invariants(
    tables, capacity: Mapping[int, int]
) -> None:
    """Raise ``AssertionError`` unless the tables satisfy §4.1.

    Every expert in exactly one tier with a consistent address: counts per tier
    equal the capacity, GPU slots a permutation of ``range(cap)``, CPU rows a
    permutation of ``range(cpu_cap)``, sentinels in the unused field.
    """
    tier_of = np.asarray(tables.tier_of)
    slot_of = np.asarray(tables.slot_of)
    cpu_row = np.asarray(tables.cpu_row)
    n_layers, n_experts = tier_of.shape
    gpu = tuple(t for t in _tiers_of(capacity) if t != TIER_CPU)  # formhp-v100-1106: every partner of the capacity
    valid = set(gpu) | {TIER_CPU}
    assert set(np.unique(tier_of).tolist()) <= valid, "unknown tier code"
    for l in range(n_layers):
        for t in gpu:
            m = tier_of[l] == t
            assert int(m.sum()) == int(capacity[t]), f"layer {l} tier {t} count"
            assert sorted(slot_of[l][m].tolist()) == list(range(int(capacity[t]))), (
                f"layer {l} tier {t} slots not a permutation"
            )
            assert (cpu_row[l][m] == NO_ROW).all(), f"layer {l} tier {t} cpu_row set"
        m = tier_of[l] == TIER_CPU
        assert int(m.sum()) == int(capacity[TIER_CPU]), f"layer {l} cpu count"
        assert sorted(cpu_row[l][m].tolist()) == list(range(int(capacity[TIER_CPU])))
        assert (slot_of[l][m] == NO_SLOT).all(), f"layer {l} cpu slot_of set"


# ----------------------------------------------------------------- pair programs


def _loc(tables, layer: int, expert: int) -> Tuple[int, int]:
    """(tier, address) of an expert: slot for GPU tiers, cpu row for CPU."""
    t = int(tables.tier_of[layer][expert])
    if t == TIER_CPU:
        return t, int(tables.cpu_row[layer][expert])
    return t, int(tables.slot_of[layer][expert])


def build_pair_ops(
    tables,
    layer: int,
    swap: TieredSwap,
    nbytes: int,
    p2p_ok: Callable[[int, int], bool] = lambda a, b: True,
) -> PairProgram:
    """Copy program + final addresses for one pair. Pure.

    ``swap.promote`` (now in the worse class) ends up where ``swap.demote`` is
    and vice versa.
    """
    up, down = swap.promote, swap.demote
    t_up, a_up = _loc(tables, layer, up)  # promote's current home
    t_dn, a_dn = _loc(tables, layer, down)  # demote's current home
    if t_up != swap.promote_from or t_dn != swap.demote_from:
        raise ValueError("swap does not match the tables (stale plan)")

    def op(kind, expert, st, ss, dt, ds, phase):
        return CopyOp(kind, layer, expert, st, ss, dt, ds, nbytes, phase)

    def final(tier: int, addr: int) -> Tuple[int, int, int]:
        if tier == TIER_CPU:
            return (tier, NO_SLOT, addr)
        return (tier, addr, NO_ROW)

    # `promote` arrives where `demote` was, `demote` where `promote` was.
    new_up = final(t_dn, a_dn)
    new_dn = final(t_up, a_up)

    t_gpu_up, t_gpu_dn = t_up != TIER_CPU, t_dn != TIER_CPU
    if t_gpu_up and t_gpu_dn:
        if p2p_ok(t_up, t_dn):
            # P2P pair: phase 0 reads cross the switch both ways at once into the
            # scratch slot of the RECEIVING card, phase 1 lands them locally.
            path = "p2p"
            ops = (
                op(CopyKind.P2P, up, t_up, a_up, t_dn, STAGE_A, 0),
                op(CopyKind.P2P, down, t_dn, a_dn, t_up, STAGE_A, 0),
                op(CopyKind.D2D, up, t_dn, STAGE_A, t_dn, a_dn, 1),
                op(CopyKind.D2D, down, t_up, STAGE_A, t_up, a_up, 1),
            )
        else:
            # Degradation, by name: no peer access for this card pair -> RAM bounce.
            path = "ram_bounce"
            ops = (
                op(CopyKind.D2H, up, t_up, a_up, TIER_CPU, STAGE_A, 0),
                op(CopyKind.D2H, down, t_dn, a_dn, TIER_CPU, STAGE_B, 0),
                op(CopyKind.H2D, up, TIER_CPU, STAGE_A, t_dn, a_dn, 1),
                op(CopyKind.H2D, down, TIER_CPU, STAGE_B, t_up, a_up, 1),
            )
    elif (not t_gpu_up) and t_gpu_dn:
        # promote lives on the CPU, demote on a card: H2D + D2H with re-layout.
        path = "h2d_d2h"
        ops = (
            op(CopyKind.RELAYOUT_C2G, up, TIER_CPU, a_up, TIER_CPU, STAGE_A, 0),
            op(CopyKind.D2H, down, t_dn, a_dn, TIER_CPU, STAGE_B, 0),
            op(CopyKind.H2D, up, TIER_CPU, STAGE_A, t_dn, a_dn, 1),
            op(CopyKind.RELAYOUT_G2C, down, TIER_CPU, STAGE_B, TIER_CPU, a_up, 1),
        )
    elif t_gpu_up and not t_gpu_dn:
        # demote lives on the CPU (a swap where the better class is the CPU would
        # contradict the order, but the program is symmetric, so build it anyway).
        path = "h2d_d2h"
        ops = (
            op(CopyKind.D2H, up, t_up, a_up, TIER_CPU, STAGE_B, 0),
            op(CopyKind.RELAYOUT_C2G, down, TIER_CPU, a_dn, TIER_CPU, STAGE_A, 0),
            op(CopyKind.H2D, down, TIER_CPU, STAGE_A, t_up, a_up, 1),
            op(CopyKind.RELAYOUT_G2C, up, TIER_CPU, STAGE_B, TIER_CPU, a_dn, 1),
        )
    else:
        raise ValueError("a pair needs at least one GPU-resident side")
    link = sum(o.nbytes for o in ops if o.kind.crosses_link)
    return PairProgram(layer, swap, path, ops, link, new_up, new_dn)


def apply_pair_edit(tables, prog: PairProgram) -> None:
    """Edit ``tier_of`` / ``slot_of`` / ``cpu_row`` for one pair (host mirror)."""
    l = prog.layer
    for e, (t, s, r) in (
        (prog.swap.promote, prog.new_promote),
        (prog.swap.demote, prog.new_demote),
    ):
        tables.tier_of[l][e] = t
        tables.slot_of[l][e] = s
        tables.cpu_row[l][e] = r
    _t = getattr(tables, "touch", None)
    if _t is not None:
        _t()


# ---------------------------------------------------------------------- backends


class CopyBackend(Protocol):
    """What the executor needs from the copy engine.

    All methods are issued on the side stream. ``fence`` returns a handle the
    MAIN stream waits on before the next graph replay.
    """

    def run_pair(self, prog: PairProgram) -> None: ...

    def publish_tables(self, programs: Sequence[PairProgram]) -> None: ...

    def fence(self) -> object: ...


class RecordingBackend:
    """Records what would be issued; used by the CPU simulation."""

    def __init__(self) -> None:
        self.events: List[Tuple[str, object]] = []
        self.pairs: List[PairProgram] = []
        self.fences = 0

    def run_pair(self, prog: PairProgram) -> None:
        self.pairs.append(prog)
        self.events.append(("pair", prog))

    def publish_tables(self, programs: Sequence[PairProgram]) -> None:
        self.events.append(("publish", len(programs)))

    def fence(self) -> object:
        self.fences += 1
        self.events.append(("fence", self.fences))
        return self.fences


def torch_p2p_ok(dev_a: Optional[int], dev_b: Optional[int]) -> bool:
    """True if CUDA peer access between the two devices is available."""
    try:
        import torch

        if not torch.cuda.is_available() or dev_a is None or dev_b is None:
            return False
        return bool(torch.cuda.can_device_access_peer(dev_a, dev_b))
    except Exception:
        return False


class TorchCopyBackend:
    """Executes pair programs with ``Tensor.copy_`` on a side stream.

    The caller supplies byte-view accessors so the backend does not need to know
    the arena layout (that is WP11/15's business):

    * ``view(tier, layer, addr)`` -> 1-D uint8 tensor for one expert-layer in a
      tier arena (``addr`` = slot for GPU tiers, row for the CPU tier);
    * ``stage(tier, which)`` -> 1-D uint8 tensor of the scratch slot of a GPU tier
      (``which`` = ``STAGE_A``) or a pinned CPU staging row (``STAGE_A`` /
      ``STAGE_B``);
    * ``relayout_c2g(src_cpu_row_view, dst_stage_view)`` / ``relayout_g2c(...)``
      the CPU re-layout (defaults: plain copy);
    * ``publish(programs)`` -- uploads the edited table cells to the device
      tables (stream-ordered after the copies on the side stream).

    ``copy_`` between devices is a direct peer copy only when CUDA peer access
    is enabled; the executor's ``p2p_ok`` must be wired to :func:`torch_p2p_ok`
    for the same device pair, otherwise the pair is planned as ``ram_bounce``.
    """

    def __init__(
        self,
        view: Callable[[int, int, int], "object"],
        stage: Callable[[int, int], "object"],
        publish: Optional[Callable[[Sequence[PairProgram]], None]] = None,
        relayout_c2g: Optional[Callable[["object", "object"], None]] = None,
        relayout_g2c: Optional[Callable[["object", "object"], None]] = None,
        side_stream: Optional["object"] = None,
    ) -> None:
        self._view = view
        self._stage = stage
        self._publish = publish
        self._c2g = relayout_c2g or (lambda src, dst: dst.copy_(src))
        self._g2c = relayout_g2c or (lambda src, dst: dst.copy_(src))
        self.side_stream = side_stream

    def _loc_view(self, layer: int, tier: int, addr: int):
        if addr in (STAGE_A, STAGE_B):
            return self._stage(tier, addr)
        return self._view(tier, layer, addr)

    def _run_phase(self, ops: Sequence[CopyOp]) -> None:
        for o in ops:
            src = self._loc_view(o.layer, o.src_tier, o.src_slot)
            dst = self._loc_view(o.layer, o.dst_tier, o.dst_slot)
            if o.kind is CopyKind.RELAYOUT_C2G:
                self._c2g(src, dst)
            elif o.kind is CopyKind.RELAYOUT_G2C:
                self._g2c(src, dst)
            else:
                dst.copy_(src, non_blocking=True)

    def run_pair(self, prog: PairProgram) -> None:
        import contextlib

        ctx = contextlib.nullcontext()
        if self.side_stream is not None:
            import torch

            ctx = torch.cuda.stream(self.side_stream)
        with ctx:
            # One stream, in-order: phase 1 (which overwrites what phase 0 read)
            # cannot start before phase 0 has finished.
            for phase in (0, 1):
                self._run_phase([o for o in prog.ops if o.phase == phase])

    def publish_tables(self, programs: Sequence[PairProgram]) -> None:
        if self._publish is not None:
            self._publish(programs)

    def fence(self) -> object:
        if self.side_stream is None:
            return None
        import torch

        ev = torch.cuda.Event()
        ev.record(self.side_stream)
        return ev


# ---------------------------------------------------------------------- executor


def _boot_expert_bytes() -> int:
    from flliper.srt.formhp_plan import expert_layer_bytes

    return int(expert_layer_bytes())


@dataclass
class SwapExecutorConfig:
    heat: HeatMigrationConfig = field(
        default_factory=lambda: HeatMigrationConfig(enabled=True)
    )
    # formhp-expfmt-1030: the boot's expert format (formhp_plan.expert_layer_bytes), read when the config is built
    expert_bytes: int = field(default_factory=lambda: _boot_expert_bytes())
    # Link bytes (P2P / H2D / D2H) allowed per step. Default ~ design's 96 swaps x 2 x B.
    max_bytes_per_step: int = field(default_factory=lambda: 96 * 2 * _boot_expert_bytes())
    tier_class: Tuple[int, ...] = DEFAULT_TIER_CLASS
    # Per-layer pinned experts (never leave their tier).
    pinned: Optional[Mapping[int, FrozenSet[int]]] = None
    # (better, worse) order-class pairs that may exchange (``plan_tiered_swaps``); None = every pair. Form B
    # production passes the adjacent pairs ((host, peer), (peer, cpu)) -- the cascade, formhp-swaps-1026.
    class_pairs: Optional[Tuple[Tuple[int, int], ...]] = None


@dataclass
class SwapStats:
    steps: int = 0
    steps_refused_capture: int = 0
    steps_idle: int = 0
    plan_calls: int = 0
    swaps: int = 0
    swaps_p2p: int = 0
    swaps_h2d_d2h: int = 0
    swaps_ram_bounce: int = 0
    deferred_by_cap: int = 0
    link_bytes: int = 0
    # swaps by (promote_from tier, demote_from tier)
    by_route: Dict[Tuple[int, int], int] = field(default_factory=dict)


@dataclass
class StepReport:
    refused: Optional[str] = None  # "graph_capture" | None
    programs: List[PairProgram] = field(default_factory=list)
    link_bytes: int = 0
    deferred: int = 0
    fence: object = None


class SwapExecutor:
    """Plans and executes strict-order pair swaps between graph replays.

    Usage per forward: ``observe(layer, rows)`` (or ``observe_counts``); between
    two replays: ``step()`` -- the main stream must wait on the returned fence
    before the next replay.
    """

    def __init__(
        self,
        tables,
        cfg: Optional[SwapExecutorConfig] = None,
        backend: Optional[CopyBackend] = None,
        *,
        graph_capture_active: Optional[Callable[[], bool]] = None,
        p2p_ok: Callable[[int, int], bool] = lambda a, b: True,
    ) -> None:
        self.tables = tables
        self.cfg = cfg or SwapExecutorConfig()
        if self.cfg.max_bytes_per_step < 2 * self.cfg.expert_bytes:
            raise ValueError(
                "max_bytes_per_step is smaller than one pair (2 x expert_bytes): "
                "no swap could ever run"
            )
        self.backend = backend or RecordingBackend()
        self._capture_active = graph_capture_active or (lambda: False)
        self._p2p_ok = p2p_ok
        n_layers = int(np.asarray(tables.tier_of).shape[0])
        self.windows = [HeatWindow(self.cfg.heat) for _ in range(n_layers)]
        self.stats = SwapStats()
        # Per-tier lookup counters (for hit-rate reporting), since last reset.
        self.tier_lookups: Dict[int, int] = {
            t: 0 for t in _tiers_of(np.unique(np.asarray(tables.tier_of)).tolist())
        }

    # -- observation ---------------------------------------------------------
    def _gpu_resident(self, layer: int) -> FrozenSet[int]:
        row = np.asarray(self.tables.tier_of[layer])
        return frozenset(np.nonzero(row != TIER_CPU)[0].tolist())

    def observe(self, layer: int, rows: Sequence[Sequence[int]]) -> None:
        counts: Dict[int, int] = {}
        for r in rows:
            for e in r:
                if e >= 0:
                    counts[int(e)] = counts.get(int(e), 0) + 1
        self.observe_counts(layer, counts)

    def observe_counts(self, layer: int, counts: Mapping[int, float]) -> None:
        tier_row = self.tables.tier_of[layer]
        for e, n in counts.items():
            if e >= 0 and n > 0:
                self.tier_lookups[int(tier_row[e])] += int(n)
        self.windows[layer].observe_counts(counts, resident_ids=self._gpu_resident(layer))

    # -- planning + execution --------------------------------------------------
    def _pinned(self, layer: int) -> Optional[FrozenSet[int]]:
        return self.cfg.pinned.get(layer) if self.cfg.pinned else None

    def plan_programs(
        self, admit: Optional[Callable[[PairProgram], bool]] = None
    ) -> Tuple[List[PairProgram], Dict[int, int], int, int]:
        """Plan every due layer and choose pair programs, best gain first, under the per-step link-byte cap and the
        optional ``admit(program)`` capacity test (formhp-swaps-1026: the cascade's mailbox slots per peer).
        Nothing is copied and no table changes. -> ``(chosen, planned_layers, link_bytes, deferred)``;
        ``planned_layers`` empty = no layer was due."""
        st = self.stats
        cand: List[Tuple[float, int, int, TieredSwap]] = []
        planned_layers: Dict[int, int] = {}
        for l, w in enumerate(self.windows):
            if not w.due():
                continue
            st.plan_calls += 1
            swaps = w.plan_tiered(
                self.tables.tier_of[l],
                tier_class=self.cfg.tier_class,
                pinned=self._pinned(l),
                class_pairs=self.cfg.class_pairs,
            )
            planned_layers[l] = len(swaps)
            for s in swaps:
                cand.append((s.gain, l, s.promote, s))
        if not planned_layers:
            return [], planned_layers, 0, 0
        # Global best-gain-first under the per-step link-byte cap. The swaps of one layer touch disjoint
        # experts/slots, so any subset is valid.
        cand.sort(key=lambda c: (-c[0], c[1], c[2]))
        chosen: List[PairProgram] = []
        link = 0
        deferred = 0
        for gain, l, _e, s in cand:
            prog = build_pair_ops(
                self.tables, l, s, self.cfg.expert_bytes, self._p2p_ok
            )
            if link + prog.link_bytes > self.cfg.max_bytes_per_step:
                deferred += 1
                continue
            if admit is not None and not admit(prog):
                deferred += 1
                continue
            link += prog.link_bytes
            chosen.append(prog)
        return chosen, planned_layers, link, deferred

    def apply_edits(self, chosen: Sequence[PairProgram]) -> None:
        """Flip the executor's tables (the host mirror) for ``chosen``."""
        for prog in chosen:
            apply_pair_edit(self.tables, prog)

    def bookkeep(
        self, chosen: Sequence[PairProgram], planned_layers: Mapping[int, int], link: int, deferred: int
    ) -> None:
        """A layer's window closes only when ALL its planned swaps ran; otherwise it stays due (heat not decayed)
        and is re-planned."""
        st = self.stats
        taken_per_layer: Dict[int, int] = {l: 0 for l in planned_layers}
        for prog in chosen:
            taken_per_layer[prog.layer] = taken_per_layer.get(prog.layer, 0) + 1
        for l, n_planned in planned_layers.items():
            if taken_per_layer.get(l, 0) == n_planned:
                self.windows[l].close_round()
        for prog in chosen:
            st.swaps += 1
            key = (prog.swap.promote_from, prog.swap.demote_from)
            st.by_route[key] = st.by_route.get(key, 0) + 1
            if prog.path == "p2p":
                st.swaps_p2p += 1
            elif prog.path == "ram_bounce":
                st.swaps_ram_bounce += 1
            else:
                st.swaps_h2d_d2h += 1
        st.link_bytes += link
        st.deferred_by_cap += deferred

    def step(self) -> StepReport:
        """One between-replays pass. Never plans while a capture is flagged."""
        st = self.stats
        st.steps += 1
        if self._capture_active():
            st.steps_refused_capture += 1
            return StepReport(refused="graph_capture")

        # 1.+2. Plan every due layer, choose under the per-step link-byte cap.
        chosen, planned_layers, link, deferred = self.plan_programs()
        if not planned_layers:
            st.steps_idle += 1
            return StepReport()

        # 3. Issue (side stream), fence, flip the tables after the copies.
        for prog in chosen:
            self.backend.run_pair(prog)
        fence = self.backend.fence()
        self.apply_edits(chosen)
        if chosen:
            self.backend.publish_tables(chosen)

        # 4. Bookkeeping.
        self.bookkeep(chosen, planned_layers, link, deferred)
        return StepReport(programs=chosen, link_bytes=link, deferred=deferred, fence=fence)
