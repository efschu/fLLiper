"""formhp-pf2b-runner-1108 S1h: the place swap's TRANSFER -- over the region that already exists for it: the 5090 maps every 3080's expert
arena through BAR1 (layers/moe/formhp_swap_direct.open_swap_direct; DirectLanes.read_runs = 3080 slot -> 5090 row, write_runs = back) and the
owner flip is a cell commit (layers/moe/formhp_control.apply_cells on every rank via HostControl.send(KIND_COMMIT) + ack). No new region, no
host bounce, no torch allocation on the 3080.

WHY COMPACTION. A 3080's experts live field-major in ONE exported allocation per layer (formhp_swap_direct.born_layout: fields w13 / w2 / s13 /
s2 / gs13 / gs2, ``offset + slot x bytes-per-expert``); freed slots return nothing to the torch allocator and are scattered. A dense weight needs
CONTIGUOUS bytes, so the swap frees the TAIL rows ``[S - k, S)`` of a layer: the k coldest experts of that layer (as many as no longer fit
below ``S - k``) go to free rows of the 5090 (granted by the card's VRAM household -- this module books nothing itself), the experts still
in the tail move down into the vacated / free slots (an intra-card copy), and every field array of the layer then has a contiguous free tail of
``k x bytes-per-expert`` -- the dense weights of the stage are placed there (bump-allocated from the end, aligned) and become VIEWS on the 3080
(formhp_pf2b_shells.bind_swapped).

WHICH LAYERS. Greedy by heat: each dense tensor (largest first) goes into an existing free tail that fits, else into the (layer, field) whose
growth costs the fewest moved selections (heat of the extra coldest experts), within the 5090's free rows PER LAYER (the 5090 counts its rows
per layer: ArenaRows.rows_of -- a global MiB total is not enough).

ORDER (every cell commit waits for its ack -- an event, nobody spins):
  begin: READ moved experts 3080 -> 5090 rows | COMMIT moved -> host rows | INTRA copy tail experts down | COMMIT intra -> new slots
         | WRITE dense into the free tails (5090 -> 3080 BAR1)
  end:   (the stage has left: nothing reads the dense views) INTRA back copy to the original tail slots | COMMIT intra -> original slots
         | WRITE moved experts 5090 rows -> original slots | COMMIT moved -> original slots | release the 5090 rows to the household
No write ever lands on a slot a live cell points at (the test's fake control checks this on every write).
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch

NO_ROW = -1


class XferRefused(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class Field:
    off: int        # byte offset of the field array in the layer allocation
    per: int        # bytes per expert (slot)
    slots: int


@dataclasses.dataclass
class CardArena:
    card: int                                   # rank of the 3080
    tier: int                                   # its tier id in the tier map (TIER_PEERn)
    fields: Dict[int, Dict[str, Field]]         # layer -> field -> geometry (LayerLayout.fields)
    slot_of: Dict[Tuple[int, int], int]         # (layer, expert) -> slot, the experts this card owns


@dataclasses.dataclass(frozen=True)
class DensePut:
    card: int
    key: str                                    # "<module path>/<tensor name>"
    layer: int                                  # arena layer that carries it
    field: str
    byte_off: int                               # in the layer allocation
    nbytes: int
    field_off: int = 0                          # the field array's offset in the layer allocation (byte_off - field_off = into the field)


@dataclasses.dataclass
class XferPlan:
    to_host: List[Tuple[int, int, int, int, int]]          # (card, layer, expert, src slot, host row)
    intra: List[Tuple[int, int, int, int, int]]            # (card, layer, expert, from slot, to slot)
    dense: List[DensePut]
    freed: Dict[Tuple[int, int], int]                      # (card, layer) -> tail rows k
    host_rows: Dict[int, List[int]]                        # layer -> 5090 rows taken (moved experts + scratch)
    scratch_rows: Dict[int, List[int]]                     # layer -> 5090 SCRATCH rows of the two-hop intra moves (part of host_rows)
    moved_heat: float                                      # selections that move to the 5090 (its extra owner work)
    tiers: Dict[int, int]                                  # card -> tier
    host_tier: int
    #: pf5l3h-1114 (no room -> the rest is STREAMED, never a refusal): the moved experts the 5090 has NO row for. They leave the card to a CPU-tier row
    #: (the cold stream computes them in the foreign windows, TIER_CPU in the episode map, exactly like the cold rest of a 5090-only prefill): (card, layer, expert, src slot, cpu row)
    to_cpu: List[Tuple[int, int, int, int, int]] = dataclasses.field(default_factory=list)
    cpu_rows: Dict[int, List[int]] = dataclasses.field(default_factory=dict)       # layer -> the CPU rows the episode uses (to_cpu's), appended behind the layer's rows

    def dense_rows(self, arenas: Sequence["CardArena"]) -> Dict[Tuple[int, int], int]:
        """(card, layer) -> rows at the TOP end of the freed tail that carry the dense views (max over the fields) -- excluded from the
        household's stage pool (S5b-P), which takes [rows_kept, S - dense_rows)."""
        per = {(a.card, l, f): g.per for a in arenas for l, fs in a.fields.items() for f, g in fs.items()}
        used: Dict[Tuple[int, int, str], int] = {}
        for d in self.dense:
            used[(d.card, d.layer, d.field)] = used.get((d.card, d.layer, d.field), 0) + d.nbytes
        out: Dict[Tuple[int, int], int] = {}
        for (c, l, f), b in used.items():
            out[(c, l)] = max(out.get((c, l), 0), -(-b // max(1, per[(c, l, f)])))
        return out

    def cells_moved(self, back: bool) -> List[Tuple[int, int, int, int, int]]:
        out = [(l, e, self.tiers[c], s, NO_ROW) if back else (l, e, self.host_tier, r, NO_ROW) for c, l, e, s, r in self.to_host]
        if self.to_cpu:
            from flliper.srt.formhp_placement import TIER_CPU

            # (layer, expert, tier, slot, cpu_row): the CPU cell carries NO slot and the row (the tier map's cpu_row column)
            out += [(l, e, self.tiers[c], s, NO_ROW) if back else (l, e, TIER_CPU, NO_ROW, r) for c, l, e, s, r in self.to_cpu]
        return out

    def cells_intra(self, back: bool) -> List[Tuple[int, int, int, int, int]]:
        return [(l, e, self.tiers[c], a if back else b, NO_ROW) for c, l, e, a, b in self.intra]

    @property
    def dense_bytes(self) -> int:
        return sum(d.nbytes for d in self.dense)


def _al(n: int, a: int) -> int:
    return -(-int(n) // a) * a


def plan_xfer(arenas: Sequence[CardArena], heat: np.ndarray, dense_need: Mapping[int, Sequence[Tuple[str, int]]],
              host_free_rows: Mapping[int, Sequence[int]], *, host_tier: int = 0, align: int = 256, scratch_max: int = 8,
              cpu_rows_base: Optional[Mapping[int, int]] = None, cpu_rows_free: Optional[Mapping[int, Sequence[int]]] = None) -> XferPlan:
    """``dense_need[card]`` = [(key, nbytes)] the card's stage needs; ``host_free_rows[layer]`` = free 5090 rows granted for the episode.

    ``cpu_rows_base`` (pf5l3h-1114, a layer split never refuses for lack of room, the rest is STREAMED): None = today's plan (a layer whose moved experts
    exceed the 5090's free rows is not chosen; no layer left = :class:`XferRefused`). A mapping (layer -> the index the layer's next CPU-tier row will have, ``len(cpu_arenas[layer])``)
    lets the moved experts beyond the 5090's rows go to NEW CPU rows ``base, base+1, ...`` of their layer (``plan.to_cpu`` / ``plan.cpu_rows``): the host rows are used first, the
    streamed part is only the overflow, and a layer is chosen by (overflow it adds, heat it moves). One 5090 row per such layer stays out of the moved ones as the SCRATCH of the
    two-hop copy (a 3080 slot is read into it, then converted down to the CPU row) -- a layer with no 5090 row at all cannot stream (named)."""
    heat = np.asarray(heat, dtype=np.float64)
    rows_left = {int(l): list(r) for l, r in host_free_rows.items()}
    stream_ok = cpu_rows_base is not None
    cpu_next = {int(l): int(b) for l, b in (cpu_rows_base or {}).items()}
    # pf5l3i (review PF5L3h B2): rows an earlier episode released (its own reserve rows, unfilled, pages given back) are used FIRST -- a new episode appends no new mmap rows while old ones lie free
    cpu_free = {int(l): [int(r) for r in rs] for l, rs in (cpu_rows_free or {}).items()}
    to_cpu: List[Tuple[int, int, int, int, int]] = []
    cpu_taken: Dict[int, List[int]] = {}
    to_host, intra, dense = [], [], []
    freed: Dict[Tuple[int, int], int] = {}
    taken: Dict[int, List[int]] = {}
    scratch: Dict[int, List[int]] = {}
    moved_heat = 0.0
    for ar in sorted(arenas, key=lambda a: a.card):
        need = sorted(((str(k), int(n)) for k, n in dense_need.get(ar.card, ())), key=lambda kn: (-kn[1], kn[0]))
        if not need:
            continue
        by_layer: Dict[int, List[Tuple[float, int, int]]] = {}
        for (l, e), s in ar.slot_of.items():
            by_layer.setdefault(l, []).append((float(heat[l, e]), e, s))
        for v in by_layer.values():
            v.sort()
        S = {l: next(iter(f.values())).slots for l, f in ar.fields.items()}
        k = {l: 0 for l in ar.fields}
        used: Dict[Tuple[int, str], int] = {}

        def moved_n(l: int, kk: int) -> int:
            return max(0, len(by_layer.get(l, ())) - (S[l] - kk))

        def cost(l: int, kk: int) -> float:
            return sum(h for h, _e, _s in by_layer.get(l, ())[: moved_n(l, kk)])

        def overflow(l: int, kk: int) -> int:
            """moved experts of layer l (tail k = kk) the 5090 has no row for: with ``have`` rows one always stays the SCRATCH (of the streamed part / the intra moves), ``have - 1`` take moved experts"""
            if not stream_ok:
                return 0
            m, have = moved_n(l, kk), len(rows_left.get(l, ()))
            keep = 0 if l in scratch else min(1, have)         # the layer's scratch row is taken once (the second card of a layer shares it)
            return max(0, m - (have - keep))

        def needs_scratch(l: int, kk: int) -> bool:
            """pf5l3j (PF5L3i boot episode 2, "XferRefused: card 1 layer 1: no 5090 row left for the scratch of 4 intra moves" -> passes=0): a layer needs ONE 5090 scratch row when experts of the
            tail stay on the card (the two-hop intra moves) or when part of the moved experts streams -- whether or not any expert moves to the 5090 itself (m == 0 with a tail occupied)"""
            if overflow(l, kk) > 0:
                return True
            stay = by_layer.get(l, [])[moved_n(l, kk):]
            return any(sl >= S[l] - kk for _h, _e, sl in stay)

        def free(l: int, f: str) -> int:
            return k[l] * ar.fields[l][f].per - used.get((l, f), 0)

        for key, nb in need:
            nb_al = _al(nb, align)
            fit = [(l, f) for l in sorted(ar.fields) for f in sorted(ar.fields[l]) if free(l, f) >= nb_al]
            if not fit:
                best = None
                for l in sorted(ar.fields):
                    for f, g in sorted(ar.fields[l].items()):
                        if g.per <= 0:
                            continue
                        dk = -(-(nb_al - free(l, f)) // g.per)
                        if k[l] + dk > S[l]:
                            continue
                        if stream_ok:
                            if l not in scratch and len(rows_left.get(l, ())) < 1 and needs_scratch(l, k[l] + dk):
                                continue                       # no 5090 row for the scratch (of the streamed part / of the intra moves): another layer
                        elif moved_n(l, k[l] + dk) > len(rows_left.get(l, ())):
                            continue
                        c = cost(l, k[l] + dk) - cost(l, k[l])
                        ov = overflow(l, k[l] + dk) - overflow(l, k[l])
                        if best is None or (ov, c, dk, l, f) < best[0]:
                            best = ((ov, c, dk, l, f), l, f, dk)
                if best is None:
                    raise XferRefused(f"card {ar.card}: no layer can free {nb_al} contiguous bytes for {key!r} within the 5090's free rows "
                                      f"(rows per layer: { {l: len(r) for l, r in sorted(rows_left.items()) if r} })")
                _c, l, f, dk = best
                k[l] += dk
                fit = [(l, f)]
            l, f = fit[0]
            g = ar.fields[l][f]
            u = used.get((l, f), 0) + nb_al
            used[(l, f)] = u
            dense.append(DensePut(ar.card, key, l, f, g.off + S[l] * g.per - u, nb, g.off))
        for l in sorted(ar.fields):
            if k[l] <= 0:
                continue
            m = moved_n(l, k[l])
            exp = by_layer.get(l, [])
            go, stay = exp[:m], exp[m:]
            ov = overflow(l, k[l])
            if ov > 0:
                # pf5l3h: the 5090 has fewer rows than moved experts: ONE row is the scratch of the streamed part (a 3080 slot is read into it, then converted to the CPU row), the
                # others take the first moved experts, the rest streams
                if l not in scratch and len(rows_left[l]) < 1:     # pf5l3i (review (b)): the second card of a layer shares the layer's scratch row -- nothing more is needed from the 5090 for it
                    raise XferRefused(f"card {ar.card} layer {l}: no 5090 row left for the scratch of {ov} streamed experts")
                if l not in scratch:
                    scratch[l] = rows_left[l][:1]
                    rows_left[l] = rows_left[l][1:]
                    taken.setdefault(l, []).extend(scratch[l])
                n_host = min(len(rows_left[l]), m)
                rows = rows_left[l][:n_host]
                rows_left[l] = rows_left[l][n_host:]
                taken.setdefault(l, []).extend(rows)
                for (h, e, s), r in zip(go[:n_host], rows):
                    to_host.append((ar.card, l, e, s, r))
                    moved_heat += h
                for (h, e, s) in go[n_host:]:
                    if cpu_free.get(l):
                        r = cpu_free[l].pop(0)
                    else:
                        r = cpu_next.get(l, 0)
                        cpu_next[l] = r + 1
                    to_cpu.append((ar.card, l, e, s, r))
                    cpu_taken.setdefault(l, []).append(r)
                    moved_heat += h
            else:
                if len(rows_left[l]) < m:     # pf5l3h: never truncate silently -- a moved expert without a row would be overwritten by the dense put
                    raise XferRefused(f"card {ar.card} layer {l}: {m} experts must leave the card, the 5090 granted {len(rows_left[l])} row(s)")
                rows = rows_left[l][:m]
                rows_left[l] = rows_left[l][m:]
                taken.setdefault(l, []).extend(rows)
                for (h, e, s), r in zip(go, rows):
                    to_host.append((ar.card, l, e, s, r))
                    moved_heat += h
            tail_lo = S[l] - k[l]
            occupied = {s for _h, _e, s in stay}
            below = [s for s in range(tail_lo) if s not in occupied]
            movers = sorted((s, e) for _h, e, s in stay if s >= tail_lo)
            if len(movers) > len(below):
                raise XferRefused(f"card {ar.card} layer {l}: {len(movers)} tail experts, {len(below)} free slots below the tail")
            for (s, e), t in zip(movers, below):
                intra.append((ar.card, l, e, s, t))
            if movers:   # the intra moves go in two hops through 5090 scratch rows (batches of up to scratch_max), taken once per layer
                if l not in scratch:
                    n_sc = min(int(scratch_max), len(movers))
                    if len(rows_left.get(l, ())) < 1:
                        raise XferRefused(f"card {ar.card} layer {l}: no 5090 row left for the scratch of {len(movers)} intra moves")
                    n_sc = min(n_sc, len(rows_left[l]))
                    scratch[l] = rows_left[l][:n_sc]
                    rows_left[l] = rows_left[l][n_sc:]
                    taken.setdefault(l, []).extend(scratch[l])
            freed[(ar.card, l)] = k[l]
    tiers = {a.card: a.tier for a in arenas}
    return XferPlan(to_host, intra, dense, freed, taken, scratch, moved_heat, tiers, host_tier, to_cpu, cpu_taken)


def host_rows_mib(plan: XferPlan, expert_mib: float) -> float:
    """The 5090 rows the swap occupies (moved experts + scratch), MiB -- part of the episode's host extra (formhp_pf2b_book.begin)."""
    return float(sum(len(r) for r in plan.host_rows.values())) * float(expert_mib)


def price_host_rows(arenas: Sequence[CardArena], heat: np.ndarray, dense_need: Mapping[int, Sequence[Tuple[str, int]]], *,
                    layers: int, rows_per_layer: int = 4096, expert_mib: float = 2.6367, scratch_max: int = 8,
                    align: int = 256) -> Tuple[float, Dict[int, int]]:
    """BEFORE the grant: the rows per layer and the MiB the swap will take on the 5090 (a dry plan with every row free) -- what the episode
    asks the household for; the real plan then runs on the rows it granted."""
    dry = plan_xfer(arenas, heat, dense_need, {l: range(rows_per_layer) for l in range(int(layers))}, scratch_max=scratch_max, align=align)
    per = {l: len(r) for l, r in dry.host_rows.items()}
    return host_rows_mib(dry, expert_mib), per


def peer_view(lanes: Any, seat: int, layer: int, field: str, slots: int, per: int, like: Any) -> Any:
    """The 5090's BAR1 view (uint8 tensor) of one field array of a 3080 arena layer -- ``lanes.ptr`` (open_swap_direct: the raw BAR1 address
    of (seat, layer, field, slot)) wrapped by the existing raw-pointer helper (formhp_kv_elastic._alias_bytes)."""
    from flliper.srt.formhp_kv_elastic import _alias_bytes

    return _alias_bytes(int(lanes.ptr(int(seat), int(layer), str(field), 0)), int(slots) * int(per), like)


def dense_addr(lanes: Any, seat: int, put: DensePut) -> int:
    """The raw BAR1 address a dense put lands at on the 5090's map of the 3080 arena (field base + the offset into the field)."""
    return int(lanes.ptr(int(seat), int(put.layer), str(put.field), 0)) + int(put.byte_off) - int(put.field_off)


class XferOps(Protocol):
    """The device side. ``start_*`` QUEUE work and return a ticket at once (on the cards: a background copy thread over DirectLanes -- the
    scheduler thread never waits on a copy); ``done(ticket)`` is a non-blocking event query; ``commit_ready()`` = None when a cell record
    may go out NOW (at a boundary, the cascade idle, the previous record acked -- ``acked_nowait``, preflight ok), else why not; ``commit``
    applies the cells to the host's live map and sends them (one record, KIND_COMMIT)."""

    def start_read(self, items: Sequence[Tuple[int, int, int, int, int]]) -> Any: ...
    def start_intra(self, items: Sequence[Tuple[int, int, int, int, int]]) -> Any: ...
    def start_dense(self, puts: Sequence[DensePut], srcs: Mapping[str, Any]) -> Any: ...
    def start_restore(self, items: Sequence[Tuple[int, int, int, int, int]]) -> Any: ...
    def done(self, ticket: Any) -> bool: ...
    def commit_ready(self) -> Optional[str]: ...
    def commit(self, cells: Sequence[Tuple[int, int, int, int, int]]) -> None: ...
    def release_host_rows(self, rows: Mapping[int, Sequence[int]]) -> None: ...
    # pf5l3h-1114 (optional, only for a plan with ``to_cpu``): the streamed part. ``start_read_cpu`` copies each item's expert off its 3080 slot into a CPU-tier row (+ keeps the exact bytes
    # for the way back), ``adopt_cpu`` (scheduler thread, right before the moved cells go out) makes the filled rows real CPU-tier rows, ``start_restore_cpu`` writes the exact bytes back onto
    # the original slots, ``release_cpu_rows`` gives the rows back (unfilled, unpinned).


#: the step machine: (state, what it waits for) -- begin: read -> commit moved -> intra (after that record's ack) -> commit intra -> dense
#: -> active; end: intra back -> commit intra back -> restore -> commit moved back -> (ack) -> idle
_BEGIN = ("read", "read_cpu", "commit_moved", "intra", "commit_intra", "dense", "lend")
_END = ("unlend", "intra_back", "commit_intra_back", "restore", "restore_cpu", "commit_moved_back", "release", "abort")


#: pf5l3i (review (c)): the swaps whose TIER_CPU cells are live in the map (committed, not yet moved back) -- a decode round counted while one stands is a
#: violation of that rule and is NAMED (formhp_pf2b_exec counts it, the END line carries it)
_STREAMED_LIVE: Dict[int, "PlaceSwap"] = {}


def streamed_cells_live() -> int:
    """the number of streamed (TIER_CPU) cells the live swaps hold in the map right now"""
    return sum(len(getattr(sw.plan, "to_cpu", ()) or ()) for sw in list(_STREAMED_LIVE.values()))


class PlaceSwap:
    """One episode's swap as an EVENT-DRIVEN step machine: ``request_begin(srcs)`` / ``request_end()`` arm it, ``step()`` -- called at the
    boundary event (the held cascade's advance slot, formhp_swap_cascade._advance) -- moves it as far as the device events allow and never
    waits. ``step()`` -> True while the swap owns the channel (in flight or active). ``ready`` = the dense views are in place: the NEXT pass
    runs as stages; until then passes run today's path (the prefill never waits on the swap)."""

    def __init__(self, plan: XferPlan, ops: XferOps):
        self.plan, self.ops = plan, ops
        self.state = "idle"
        self.committed = {"moved": False, "intra": False, "lent": False}
        self.ticket: Any = None
        self.srcs: Mapping[str, Any] = {}
        self.clock: Dict[str, Any] = {"expert_moves": len(plan.to_host), "streamed": len(getattr(plan, "to_cpu", ()) or ()), "intra_moves": len(plan.intra), "dense_puts": len(plan.dense),
                                      "dense_bytes": plan.dense_bytes, "steps": 0, "commit_waits": 0}

    @property
    def ready(self) -> bool:
        return self.state == "active"

    def dense_peer_src(self) -> Dict[str, Any]:
        """formhp-pfgap-1110 (the dense weights go VRAM -> VRAM once per episode and back the same way): while the swap is ACTIVE the
        stage cards hold the dense bytes the 5090 wrote at ``begin`` (a 3080's arena tail); ``{key: fn(tensor)}`` where ``fn`` copies those bytes back into the
        5090's own tensor over the BAR1 map (the way they went). Empty when the swap is not active (idle / ending / ended: the copies are gone or going), when
        the ops cannot read a peer, or for a V100 stage (its weights are fp16 in the seat's table layout, not the 5090's bytes: the host mirror is its source)."""
        if self.state != "active":
            return {}
        reader = getattr(self.ops, "dense_peer_read", None)
        if reader is None:
            return {}
        return {d.key: reader(d) for d in self.plan.dense}

    def _hold(self, on: bool) -> None:
        """pf5l3i (review (a)): while the swap holds experts on 5090 rows no rows booking covers (the partial path), the household keeps its hands off them: no ceiling give-back, no surplus fill (the
        booked path has both from ``_pf2b_rows``). ``hold_cb(on)`` is set by the builder; never raises."""
        cb = getattr(self, "hold_cb", None)
        if cb is None or bool(getattr(self, "_held", False)) == bool(on):
            return
        self._held = bool(on)
        floors = None
        if on:
            try:   # z1b30-1115: the rows the plan took (moved experts + scratch) per layer -> the arena's hold floor = highest taken row + 1
                floors = {int(l): max(int(r) for r in rs) + 1 for l, rs in (getattr(self.plan, "host_rows", None) or {}).items() if rs}
            except Exception:  # noqa: BLE001
                floors = None
        try:
            try:
                cb(bool(on), floors)
            except TypeError:       # a callback of the old shape (tests): the hold only
                cb(bool(on))
        except Exception:  # noqa: BLE001 -- an instrument-grade callback never breaks the swap
            pass

    def request_begin(self, dense_src: Mapping[str, Any]) -> None:
        if self.state != "idle":
            raise RuntimeError(f"PF2B-XFER: begin in state {self.state}")
        self._hold(True)
        missing = [d.key for d in self.plan.dense if d.key not in dense_src]
        if missing:
            raise XferRefused(f"PF2B-XFER: no source tensor for {missing[:4]}")
        self.srcs = dense_src
        self.state = "read"

    def request_end(self) -> None:
        """The stage has left (nothing reads the dense views any more): restore at the next boundaries. An end before ``active`` (an abort
        mid-begin) waits for the running copy, then undoes exactly what was committed."""
        self._t_end = time.perf_counter()      # pf5l3m A2: the restore's delay after the episode's end is measured from here to idle (clock["end_to_idle_ms"])
        if self.state == "active":
            self.state = "unlend" if self.committed.get("lent") else "intra_back"
        elif self.state not in ("idle",) and self.state not in _END:
            self.state = "abort"

    def _returned(self) -> None:
        """pf5l3b-1113: the swap is idle again -- every moved expert is back on its original slot (the moved-back record acked) and the host rows went back to their household: the one moment the rows an
        episode BOOKED above the plan (formhp_pf2b_gate.rows_release) may be unmapped. The callback ``on_returned`` (set by the executor) fires once; it never raises into the step."""
        if getattr(self.plan, "to_cpu", None):
            try:   # pf5l3m A2 (review a9311b73): what the streaming cost, once per episode, at the swap's return (the END line of the run comes earlier)
                import logging

                port = getattr(self.ops, "cpu_port", None)
                mib = float((getattr(port, "stats", {}) or {}).get("captured_bytes", 0)) / (1 << 20)
                logging.getLogger(__name__).info("PF2B-XFER STREAM-COST streamed_to_cpu=%d streamed_mib=%.0f read_cpu_ms=%s restore_cpu_ms=%s end_to_idle_ms=%s (the planner prices none of it)", len(self.plan.to_cpu), mib,
                                                 self.clock.get("read_cpu_ms", "-"), self.clock.get("restore_cpu_ms", "-"), self.clock.get("end_to_idle_ms", "-"))
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        cb, self.on_returned = getattr(self, "on_returned", None), None
        if cb is None:
            return
        try:
            cb()
        except Exception:  # noqa: BLE001 -- a callback never breaks the swap's end
            import logging

            logging.getLogger(__name__).warning("PF2B-XFER on_returned callback raised", exc_info=True)

    def _issue(self, start, *a) -> None:
        self.ticket = start(*a)

    def _copy_done(self) -> bool:
        if self.ticket is None:
            return True
        try:
            if not self.ops.done(self.ticket):
                return False
        except BaseException:
            # z1b23-1115 (boot Z1B22 ef5cc24672, D log ..._1116_010904.D.log Z.41605-52733: a dense copy raised ``DirectAddressRefused ... length 0``; ``ops.done`` re-raised that same exception at EVERY later
            # step -- the episode's refusal asked for the abort, the abort's own ``_copy_done`` raised again, 487+ steps without a change of state, the swap held its 5090 rows for 3 minutes and the room stayed
            # at 1518 MiB): a copy that raised is OVER -- its ticket is consumed here, the error goes up ONCE, the next step finds no copy running and the abort / end goes on.
            self.ticket = None
            raise
        self.ticket = None
        return True

    def _commit(self, cells, nxt: str) -> bool:
        why = self.ops.commit_ready()
        if why:
            self.clock["commit_waits"] += 1
            return False
        if nxt == "intra" and getattr(self.plan, "to_cpu", None):
            self.ops.adopt_cpu(self.plan.to_cpu)       # pf5l3h: the filled CPU rows become CPU-tier rows BEFORE a cell points at them
        self.ops.commit(cells)
        if nxt == "intra":
            self.committed["moved"] = True
            if getattr(self.plan, "to_cpu", None):
                _STREAMED_LIVE[id(self)] = self
        elif nxt == "dense":
            self.committed["intra"] = True
        elif nxt == "restore":
            self.committed["intra"] = False
        elif nxt == "release":
            self.committed["moved"] = False
            _STREAMED_LIVE.pop(id(self), None)
        self.state = nxt
        return True

    def step(self) -> bool:
        p, o = self.plan, self.ops
        self.clock["steps"] += 1
        for _ in range(12):                               # as far as the events allow, never waiting
            st = self.state
            if st in ("idle", "active"):
                break
            if st == "read":
                merged = bool(getattr(p, "to_cpu", None)) and hasattr(o, "start_read_all")
                if self.ticket is None and "read_issued" not in self.clock:
                    if merged:   # pf5l3m3: the host-row read and the streamed read are ONE task / ONE ticket (the swap steps once per forward: one stage less)
                        self._issue(o.start_read_all, p.to_host, p.to_cpu)
                    else:
                        self._issue(o.start_read, p.to_host)
                    self.clock["read_issued"] = 1
                if not self._copy_done():
                    break
                self.clock.pop("read_issued", None)
                if merged:
                    self.clock["read_cpu_ms"] = getattr(o, "cpu_ms", "-")
                    self.state = "commit_moved"
                else:
                    self.state = "read_cpu" if getattr(p, "to_cpu", None) else "commit_moved"
            elif st == "read_cpu":
                # pf5l3h: the experts the 5090 has no row for leave the card for CPU-tier rows (streamed in the foreign windows like the cold rest of a 5090-only prefill)
                if self.ticket is None and "read_cpu_issued" not in self.clock:
                    if not hasattr(o, "start_read_cpu"):
                        raise XferRefused("PF2B-XFER: the plan streams experts to CPU rows but the ops have no CPU path (start_read_cpu)")
                    self._issue(o.start_read_cpu, p.to_cpu)
                    self.clock["read_cpu_issued"] = 1
                    self._t_read_cpu = time.perf_counter()
                if not self._copy_done():
                    break
                self.clock.pop("read_cpu_issued", None)
                self.clock["read_cpu_ms"] = round((time.perf_counter() - getattr(self, "_t_read_cpu", time.perf_counter())) * 1e3, 1)   # pf5l3m A2 (review a9311b73): what the streaming costs, in ms
                self.state = "commit_moved"
            elif st == "commit_moved":
                if not self._commit(p.cells_moved(back=False), "intra"):
                    break
            elif st == "intra":
                if o.commit_ready():                       # the moved cells' record must be acked before any slot is reused
                    self.clock["commit_waits"] += 1
                    break
                if self.ticket is None and "intra_issued" not in self.clock:
                    self._issue(o.start_intra, p.intra)
                    self.clock["intra_issued"] = 1
                if not self._copy_done():
                    break
                self.clock.pop("intra_issued", None)
                self.state = "commit_intra"
            elif st == "commit_intra":
                if not self._commit(p.cells_intra(back=False), "dense"):
                    break
            elif st == "dense":
                if o.commit_ready():
                    self.clock["commit_waits"] += 1
                    break
                if self.ticket is None and "dense_issued" not in self.clock:
                    self._issue(o.start_dense, p.dense, self.srcs)
                    self.clock["dense_issued"] = 1
                if not self._copy_done():
                    break
                self.clock.pop("dense_issued", None)
                self.state = "lend" if hasattr(o, "lend") else "active"
            elif st == "lend":
                # S5b-P: the freed tails (below the dense views) go to the peer's stage pool -- a record + its ack, polled at the events
                if "lend_job" not in self.clock:
                    why = o.lend()
                    if why:
                        self.clock["commit_waits"] += 1
                        break
                    self.clock["lend_job"] = 1
                r = o.lend_result()
                if r is None:
                    break
                self.clock.pop("lend_job", None)
                if r is False:                             # NACK: the episode does not run; undo what was committed
                    self.clock["lend_nack"] = 1
                    self.state = "abort"
                    continue
                self.committed["lent"] = True
                self.state = "active"
            elif st == "intra_back":
                if self.ticket is None and "back_issued" not in self.clock:
                    self._issue(o.start_intra, [(c, l, e, b, a) for c, l, e, a, b in p.intra])
                    self.clock["back_issued"] = 1
                if not self._copy_done():
                    break
                self.clock.pop("back_issued", None)
                self.state = "commit_intra_back"
            elif st == "commit_intra_back":
                if not self._commit(p.cells_intra(back=True), "restore"):
                    break
            elif st == "unlend":
                # the stage freed its tensors; the rows come back (a NACK "still holds N MiB" is asked again at a later event)
                if "unlend_job" not in self.clock:
                    why = o.unlend()
                    if why:
                        self.clock["commit_waits"] += 1
                        break
                    self.clock["unlend_job"] = 1
                r = o.unlend_result()
                if r is None:
                    break
                self.clock.pop("unlend_job", None)
                if r is False:
                    self.clock["unlend_nacks"] = self.clock.get("unlend_nacks", 0) + 1
                    break
                self.committed["lent"] = False
                self.state = "intra_back"
            elif st == "abort":
                if not self._copy_done():
                    break                                  # the copy of the aborted begin still runs
                if "lend_job" in self.clock:               # a LEND record is out: its answer first (lent -> it must come back)
                    r = o.lend_result()
                    if r is None:
                        break
                    self.clock.pop("lend_job", None)
                    if r:
                        self.committed["lent"] = True
                if self.committed.get("lent"):
                    self.state = "unlend"
                    continue
                for k in [k for k in self.clock if k.endswith("_issued")]:
                    self.clock.pop(k)
                self.state = "intra_back" if self.committed["intra"] else ("restore" if self.committed["moved"] else "release")
            elif st == "restore":
                if o.commit_ready():                       # the intra-back record acked before a moved expert lands on its old slot
                    self.clock["commit_waits"] += 1
                    break
                if self.ticket is None and "restore_issued" not in self.clock:
                    self._issue(o.start_restore, p.to_host)
                    self.clock["restore_issued"] = 1
                if not self._copy_done():
                    break
                self.clock.pop("restore_issued", None)
                self.state = "restore_cpu" if getattr(p, "to_cpu", None) else "commit_moved_back"
            elif st == "restore_cpu":
                if self.ticket is None and "restore_cpu_issued" not in self.clock:
                    self._issue(o.start_restore_cpu, p.to_cpu)
                    self.clock["restore_cpu_issued"] = 1
                    self._t_restore_cpu = time.perf_counter()
                if not self._copy_done():
                    break
                self.clock.pop("restore_cpu_issued", None)
                self.clock["restore_cpu_ms"] = round((time.perf_counter() - getattr(self, "_t_restore_cpu", time.perf_counter())) * 1e3, 1)
                self.state = "commit_moved_back"
            elif st == "commit_moved_back":
                if not self._commit(p.cells_moved(back=True), "release"):
                    break
            elif st == "release":
                if (p.to_host or getattr(p, "to_cpu", None)) and o.commit_ready():         # the moved-back record acked: the 5090 rows are no longer read
                    self.clock["commit_waits"] += 1
                    break
                o.release_host_rows(p.host_rows)
                if getattr(p, "to_cpu", None) and hasattr(o, "release_cpu_rows"):
                    o.release_cpu_rows(p.cpu_rows)
                _STREAMED_LIVE.pop(id(self), None)
                self.state = "idle"
                if getattr(self, "_t_end", None) is not None:
                    self.clock["end_to_idle_ms"] = round((time.perf_counter() - self._t_end) * 1e3, 1)
                self._hold(False)
                self._returned()
        return self.state != "idle"

    # -- the whole begin / end driven to completion (tests, a CPU fake whose events are immediate) ----------------------------------------
    def begin(self, dense_src: Mapping[str, Any], max_steps: int = 64) -> List[DensePut]:
        self.request_begin(dense_src)
        for _ in range(max_steps):
            self.step()
            if self.ready:
                return list(self.plan.dense)
        raise RuntimeError(f"PF2B-XFER: begin stuck in state {self.state}")

    def end(self, max_steps: int = 64) -> None:
        self.request_end()
        for _ in range(max_steps):
            if not self.step():
                return
        raise RuntimeError(f"PF2B-XFER: end stuck in state {self.state}")


class DeviceXferOps:
    """The cards' side of :class:`XferOps` (host = the 5090 process), on what exists:
    * up / down copies: ``DirectLanes.read_runs`` (3080 slot -> 5090 row) / ``write_runs`` (5090 row -> 3080 slot), the 5090's BAR1 map of
      every 3080 arena (formhp_swap_direct.open_swap_direct);
    * an intra move on a 3080 (tail slot -> lower slot): two hops through 5090 SCRATCH rows (``plan.scratch_rows``, part of the episode's
      rows and of its host extra), in batches of the scratch size -- the 3080 process is not asked for anything;
    * dense: the 5090 writes the stage's tensors straight into the 3080 arena bytes over its BAR1 map (``dense_addr`` from ``lanes.ptr``,
      ``lanes.raw_write``; ``peer_view`` gives the same bytes as a tensor);
    * cells: the host's ``apply_cells`` + ``HostControl.send`` (KIND_COMMIT) exactly as HostTablePublisher -- only when ``at_boundary()``,
      the cascade idle, the preflight clear and the previous record acked (``acked_nowait``: the bounded read, never the blocking one).
    Copies run on ONE background thread (the lanes sync there, never on the scheduler thread)."""

    def __init__(self, *, lanes: Any, control: Any, live_map: Any, seat_of: Mapping[int, int], host_blocks: Mapping[int, Any],
                 scratch_rows: Mapping[int, Sequence[int]], at_boundary: Any, cascade_idle: Any, job: int = 0,
                 release: Any = None, plan: Optional[XferPlan] = None, arenas: Sequence[CardArena] = (), driver: Any = None,
                 rows_api: Any = None, cpu_port: Any = None, host_tier: Optional[int] = None):
        import concurrent.futures as _cf

        self.lanes, self.control, self.live_map = lanes, control, live_map
        self.seat_of, self.blocks, self.scratch = dict(seat_of), host_blocks, {int(l): list(r) for l, r in scratch_rows.items()}
        self.at_boundary, self.cascade_idle, self.job = at_boundary, cascade_idle, int(job)
        self._release = release
        self.host_tier = int(host_tier if host_tier is not None else (getattr(plan, "host_tier", 0) if plan is not None else 0))   # pf5l3j2: the tier the moved experts sit on during the episode
        self.cpu_port = cpu_port        # pf5l3h: the CPU-tier rows of the streamed part (swapbuild.KvCpuPort); None = no streamed part possible
        self.pool = _cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pf2b-xfer")
        # S5b-P (REAL_RUNNER step 4): the ROWS LEND / RETURN of the freed tails -- one record per lent card (tier), sent at the events
        self.lender = RowsLender(control=control, live_map=live_map, plan=plan, arenas=arenas, driver=driver, ready=self.commit_ready,
                                 rows_api=rows_api) if plan is not None else None

    # -- S5b-P: the PlaceSwap's "lend" / "unlend" steps (formhp_peer_rows over the control channel) ------------------------------------------
    def lend(self) -> Optional[str]:
        return self.lender.lend() if self.lender is not None else None

    def lend_result(self) -> Optional[bool]:
        return self.lender.lend_result() if self.lender is not None else True

    def unlend(self) -> Optional[str]:
        return self.lender.unlend() if self.lender is not None else None

    def unlend_result(self) -> Optional[bool]:
        return self.lender.unlend_result() if self.lender is not None else True

    def _submit(self, fn, *a):
        return self.pool.submit(self._on_side, fn, *a)

    def _on_side(self, fn, *a):
        """pf5l3m3-1114: the swap's copies run on a stream of their own. In PyTorch stream 0 (the default) is ONE stream for every thread of the process: the copies of this pool thread queued behind the running prefill pass's
        kernels (and the prefill's next kernels behind the copies) -- PF5L3m2 boot D log Z.18108: ``read_cpu_ms=3627.7`` for 215 streamed experts (17 ms each, one scratch row per layer = one round trip each). A side stream
        decouples both; ``_sync`` (``current_stream(dev).synchronize()``) then waits for THIS stream only."""
        try:
            if torch.cuda.is_available():
                st = getattr(self, "_side_stream", None)
                if st is None:
                    st = self._side_stream = torch.cuda.Stream()
                with torch.cuda.stream(st):
                    return fn(*a)
        except Exception:  # noqa: BLE001
            raise
        return fn(*a)

    def _by_seat(self, items, card_pos=0):
        out: Dict[int, list] = {}
        for it in items:
            out.setdefault(self.seat_of[int(it[card_pos])], []).append(it)
        return out

    def _read_fn(self, items):
        def run():
            for seat, its in self._by_seat(items).items():
                self.lanes.read_runs(seat, self.job, [(l, e, s, self.blocks[l], r) for _c, l, e, s, r in its])
        return run

    def start_read(self, items):
        return self._submit(self._read_fn(items))

    def start_read_all(self, items, cpu_items):
        """pf5l3m3: the host-row read AND the streamed read in ONE task (one ticket, one forward): they have no commit between them. ``self.cpu_ms`` = the streamed part's own time."""
        a, b = self._read_fn(items), self._read_cpu_fn(cpu_items)

        def run():
            a()
            t0 = time.perf_counter()
            b()
            self.cpu_ms = round((time.perf_counter() - t0) * 1e3, 1)
        return self._submit(run)

    def stale_restore_items(self, items) -> List[Tuple[int, int, int, str]]:
        """pf5l3j2 (review a2e1b4ab A2): the moved experts' host rows that are NOT what the restore expects any more -- the live map must still point (l, e) at (host tier, row r) and r must lie below the map's own
        row bound (``formhp_control._row_bound_of``). A row that fails either test no longer holds THIS expert's bytes (another writer took it: a fill, a lend, an alias grow); writing it back would put a FOREIGN
        expert's bytes on the 3080 slot -- a silent mis-assignment the P2P checksum does not see. -> [(layer, expert, row, why)], [] = every row is as expected (or the map cannot be read: then nothing is claimed)."""
        try:
            tier_of, slot_of = (np.asarray(t.cpu() if hasattr(t, "cpu") else t) for t in self.live_map.host_tables()[:2])
        except Exception:  # noqa: BLE001 -- no readable map (a stand-in): the restore goes as before
            return []
        try:
            from flliper.srt.layers.moe.formhp_control import _row_bound_of

            fn = _row_bound_of(self.live_map)
        except Exception:  # noqa: BLE001
            fn = None
        bad: List[Tuple[int, int, int, str]] = []
        for _c, l, e, _s, r in items:
            if int(tier_of[int(l), int(e)]) != int(self.host_tier) or int(slot_of[int(l), int(e)]) != int(r):
                bad.append((int(l), int(e), int(r), f"the map points the expert at tier {int(tier_of[int(l), int(e)])} slot {int(slot_of[int(l), int(e)])}"))
            elif fn is not None and int(r) >= int(fn(int(l))):
                bad.append((int(l), int(e), int(r), f"row {int(r)} is at or above the map's row bound {int(fn(int(l)))}"))
        return bad

    def start_restore(self, items):
        def run():
            bad = self.stale_restore_items(items)
            if bad:
                import logging

                logging.getLogger(__name__).error("PF2B-RESTORE-STALE %d of %d moved expert(s) no longer sit on the host row the swap put them on (%s%s): NOT written back -- a foreign expert's bytes would land on the 3080 slot",
                                                  len(bad), len(items), "; ".join(f"L{l}/e{e}->row{r}: {w}" for l, e, r, w in bad[:4]), " ..." if len(bad) > 4 else "")
                raise XferRefused(f"PF2B-RESTORE-STALE: {len(bad)} moved expert(s) lost their host row (first: L{bad[0][0]}/e{bad[0][1]} row {bad[0][2]}: {bad[0][3]})")
            for seat, its in self._by_seat(items).items():
                self.lanes.write_runs(seat, self.job, [(l, e, r, s) for _c, l, e, s, r in its], self.blocks)
        return self._submit(run)

    def _cpu_batches(self, items):
        """(seat, layer, [(card item...)]) in scratch-sized batches: the streamed experts go through the layer's 5090 scratch row(s)"""
        for seat, its in self._by_seat(items).items():
            by_layer: Dict[int, list] = {}
            for it in its:
                by_layer.setdefault(int(it[1]), []).append(it)
            for l, lst in by_layer.items():
                rows = self.scratch.get(l) or []
                if not rows:
                    raise XferRefused(f"PF2B-XFER: no 5090 scratch row in layer {l} for {len(lst)} streamed experts")
                for i in range(0, len(lst), len(rows)):
                    yield seat, l, lst[i:i + len(rows)], rows

    def _read_cpu_fn(self, items):
        """3080 slot -> 5090 scratch row (BAR1 read) -> the port keeps the exact bytes and converts the row down to its CPU-tier row"""
        if self.cpu_port is None:
            raise XferRefused("PF2B-XFER: no CPU-row port: the streamed part cannot be built")

        def run():
            for seat, l, part, rows in self._cpu_batches(items):
                self.lanes.read_runs(seat, self.job, [(l, e, s, self.blocks[l], r) for (_c, _l, e, s, _cr), r in zip(part, rows)])
                self.cpu_port.capture(l, self.blocks[l], [(e, s, r, cr) for (_c, _l, e, s, cr), r in zip(part, rows)])
        return run

    def start_read_cpu(self, items):
        return self._submit(self._read_cpu_fn(items))

    def start_restore_cpu(self, items):
        """the exact bytes back: port -> 5090 scratch row -> BAR1 write onto the ORIGINAL slot"""
        def run():
            self._refuse_stale_scratch({int(it[1]) for it in items}, "streamed restore")
            try:   # the streamed cells must still be what the swap committed: (l, e) at (TIER_CPU, its cpu row)
                from flliper.srt.formhp_placement import TIER_CPU as _T3

                tier_of, slot_of = (np.asarray(t.cpu() if hasattr(t, "cpu") else t) for t in self.live_map.host_tables()[:2])
                cpu_row = np.asarray(self.live_map.host_tables()[2].cpu() if hasattr(self.live_map.host_tables()[2], "cpu") else self.live_map.host_tables()[2])
                lost = [(int(l), int(e), int(cr)) for _c, l, e, _s, cr in items if int(tier_of[int(l), int(e)]) != int(_T3) or int(cpu_row[int(l), int(e)]) != int(cr)]
            except Exception:  # noqa: BLE001 -- no readable map (a stand-in): nothing claimed
                lost = []
            if lost:
                import logging

                logging.getLogger(__name__).error("PF2B-RESTORE-STALE streamed restore: %d of %d streamed expert(s) no longer sit on their CPU row (first L%d/e%d row %d): NOT written back", len(lost), len(items), *lost[0])
                raise XferRefused(f"PF2B-RESTORE-STALE: streamed restore: {len(lost)} expert(s) lost their CPU row (first L{lost[0][0]}/e{lost[0][1]} row {lost[0][2]})")
            for seat, l, part, rows in self._cpu_batches(items):
                self.cpu_port.reload(l, self.blocks[l], [(e, s, r) for (_c, _l, e, s, _cr), r in zip(part, rows)])
                self.lanes.write_runs(seat, self.job, [(l, e, r, s) for (_c, _l, e, s, _cr), r in zip(part, rows)], self.blocks)
        return self._submit(run)

    def adopt_cpu(self, items) -> None:
        if self.cpu_port is not None:
            self.cpu_port.adopt([(int(l), int(cr)) for _c, l, _e, _s, cr in items])

    def release_cpu_rows(self, rows) -> None:
        if self.cpu_port is not None:
            self.cpu_port.release({int(l): list(r) for l, r in rows.items()})

    def _scratch_beyond_bound(self, layers) -> List[Tuple[int, int, int]]:
        """pf5l3m A3 (review a9311b73): the scratch rows (5090 rows the swap reads / writes through) that lie at or above the map's own row bound -> [(layer, row, bound)]; they would be the room alias's
        rows (the PF5L3i boot's D3). No registered bound = nothing claimed. Only the bound is re-checked here (the driver probe of filter_mapped_rows ran at the build: UNBELEGT that it is still true)."""
        try:
            from flliper.srt.layers.moe.formhp_control import _row_bound_of

            fn = _row_bound_of(self.live_map)
        except Exception:  # noqa: BLE001
            fn = None
        if fn is None:
            return []
        out = []
        for l in layers:
            b = int(fn(int(l)))
            out.extend((int(l), int(r), b) for r in (self.scratch.get(int(l)) or []) if int(r) >= b)
        return out

    def _refuse_stale_scratch(self, layers, what: str) -> None:
        bad = self._scratch_beyond_bound(layers)
        if bad:
            import logging

            logging.getLogger(__name__).error("PF2B-RESTORE-STALE %s: %d scratch row(s) at or above the map's row bound (first L%d row %d >= %d): NOT used", what, len(bad), bad[0][0], bad[0][1], bad[0][2])
            raise XferRefused(f"PF2B-RESTORE-STALE: {what}: scratch row {bad[0][1]} of layer {bad[0][0]} is at or above the map's row bound {bad[0][2]}")

    def start_intra(self, items):
        def run():
            self._refuse_stale_scratch({int(it[1]) for it in items}, "intra move")
            for seat, its in self._by_seat(items).items():
                by_layer: Dict[int, list] = {}
                for c, l, e, a, b in its:
                    by_layer.setdefault(int(l), []).append((e, a, b))
                for l, moves in by_layer.items():
                    rows = self.scratch.get(l) or []
                    if not rows:
                        raise XferRefused(f"PF2B-XFER: no 5090 scratch row in layer {l} for {len(moves)} intra moves")
                    for i in range(0, len(moves), len(rows)):
                        part = moves[i:i + len(rows)]
                        self.lanes.read_runs(seat, self.job, [(l, e, a, self.blocks[l], r) for (e, a, _b), r in zip(part, rows)])
                        self.lanes.write_runs(seat, self.job, [(l, e, r, b) for (e, _a, b), r in zip(part, rows)], self.blocks)
        return self._submit(run)

    def start_dense(self, puts, srcs):
        def run():
            import torch

            for d in puts:
                if int(d.nbytes) <= 0:
                    # z1b23-1115 (boot Z1B22 Z.41605: ``raw_write: BAR1 destination: address 0x77ee0a0dd0fe length 0 is no range``): a tensor of ZERO bytes in the dense manifest has nothing to write (its manifest
                    # entry stays, the stage reads 0 bytes); the put is skipped, not refused -- the empty copy is no range and ``check_range_known`` rightly names it
                    continue
                b = srcs[d.key].contiguous().view(torch.uint8).reshape(-1)
                # the established path of a host -> 3080 BAR1 write (open_swap_direct lanes.raw_write = cuMemcpyAsync to the raw address)
                self.lanes.raw_write(dense_addr(self.lanes, self.seat_of[int(d.card)], d), b[: d.nbytes])
            torch.cuda.synchronize()
        return self._submit(run)

    def dense_peer_read(self, put: DensePut):
        """formhp-pfgap-1110: ``fn(tensor)`` copies the dense bytes of ``put`` from the stage card's arena (the raw BAR1 address ``dense_addr`` the begin wrote to) into
        the 5090 tensor -- a card-to-card copy, no host bounce. Runs on the calling thread (the reload at C3) and queues on the current stream; the reload syncs once."""
        lanes, seat = self.lanes, self.seat_of[int(put.card)]

        def read(t) -> None:
            import torch

            from flliper.srt.formhp_kv_elastic import _alias_bytes

            dst = t.detach().view(-1).view(torch.uint8)
            if int(put.nbytes) <= 0 and int(dst.numel()) == 0:
                return                      # z1b23-1115: a zero-byte tensor has nothing to read back (and no range to alias)
            if int(dst.numel()) != int(put.nbytes):
                raise XferRefused(f"PF2B-XFER: peer read of {put.key}: tensor {int(dst.numel())} B, stage copy {int(put.nbytes)} B")
            dst.copy_(_alias_bytes(dense_addr(lanes, seat, put), int(put.nbytes), dst), non_blocking=True)

        return read

    def done(self, ticket) -> bool:
        if not ticket.done():
            return False
        ticket.result()          # a copy that raised raises here, named
        return True

    def commit_ready(self) -> Optional[str]:
        if not self.at_boundary():
            return "not at a boundary"
        if not self.cascade_idle():
            return "the cascade has a job in flight"
        poll = getattr(self.control, "acked_nowait", None) or self.control.acked
        if not poll():
            return "the previous record is not acked yet"
        pre = getattr(self.control, "preflight", None)
        return pre(1) if callable(pre) else None

    def commit(self, cells) -> None:
        from flliper.srt.layers.moe.formhp_control import apply_cells, tier_map_digest

        arr = np.asarray(list(cells), dtype=np.int32).reshape(-1, 5)
        if arr.shape[0] == 0:
            return
        from flliper.srt.layers.moe.formhp_control import PF2B_COMMIT_JOB

        pre = getattr(self.control, "preflight", None)
        why = pre(int(arr.shape[0])) if callable(pre) else None          # (:meth:`commit_ready` asked for one cell: these are as many as there are, and nothing is changed yet)
        if why:
            raise RuntimeError(f"FORMHP-PF2B: the record of {arr.shape[0]} cells would be refused ({why}): the host's table stays as it is")
        apply_cells(self.live_map, arr)
        self.control.send(arr, tier_map_digest(self.live_map), job=PF2B_COMMIT_JOB)   # pf5l3m3: the peers flip their map only (the bytes were written into their slots by this swap)

    def release_host_rows(self, rows) -> None:
        if self._release is not None:
            self._release(rows)


def lend_rows(plan: XferPlan, arenas: Sequence[CardArena]) -> Dict[int, Tuple[int, Dict[int, int], Dict[int, int]]]:
    """S5b-P: card -> (tier, rows KEPT for experts per layer = slots - freed tail k, DENSE rows at the top of the tail per layer) of every
    (card, layer) the plan freed a tail in. The peer's pool takes [kept, slots - dense) of every field (formhp_peer_rows.tail_ranges)."""
    slots = {(a.card, l): max(g.slots for g in fs.values()) for a in arenas for l, fs in a.fields.items() if fs}
    dense = plan.dense_rows(arenas) if arenas else {}
    out: Dict[int, Tuple[int, Dict[int, int], Dict[int, int]]] = {}
    for (c, l), k in sorted(plan.freed.items()):
        if int(k) <= 0 or (c, l) not in slots:
            continue
        tier = int(plan.tiers[c])
        _t, kept, dn = out.setdefault(int(c), (tier, {}, {}))
        kept[int(l)] = int(slots[(c, l)]) - int(k)
        dn[int(l)] = int(dense.get((c, l), 0))
    return out


class RowsLender:
    """S5b-P on the host: the place swap's freed tails go to each 3080's stage pool as a ROWS LEND record (formhp_peer_rows.host_send, one record
    per card = per tier, the control channel's one-record rule), and come back as a ROWS RETURN. Event-driven like PlaceSwap: ``lend()`` sends the
    next record when the channel is ready (else names why: the machine asks again at the next event), ``lend_result()`` -> None (not yet) /
    True (every card lent) / False (a NACK -- the cards lent before it are RETURNED first, then False: the episode never leaves a lent row
    behind). ``unlend()`` / ``unlend_result()`` the same for RETURN; a RETURN NACK ("the pool still holds N MiB") is asked again (None).
    A card the household marked not lendable (formhp_peer_rows.HOST_NOT_LENDABLE) or the switch off refuses at once (False, named)."""

    def __init__(self, *, control: Any, live_map: Any, plan: XferPlan, arenas: Sequence[CardArena], driver: Any = None,
                 ready: Any = None, rows_api: Any = None):
        if rows_api is None:
            from flliper.srt import formhp_peer_rows as rows_api
        self.api, self.control, self.live_map, self.driver = rows_api, control, live_map, driver
        self.ready = ready or (lambda: None)
        self.rows = lend_rows(plan, arenas)
        self.todo: List[int] = []
        self.lent: List[int] = []
        self.out: Optional[Tuple[int, int, int]] = None      # (card, job, op) of the record in flight
        self.mode = "idle"                                    # idle | lend | rollback | unlend
        self.failed = False
        self.why = ""

    @classmethod
    def for_rows(cls, *, control: Any, live_map: Any, rows: Mapping[int, Tuple[int, Mapping[int, int], Mapping[int, int]]], driver: Any = None,
                 ready: Any = None, rows_api: Any = None) -> "RowsLender":
        """formhp-vramboss-s4-1109 S4d: the same lender for rows the Hauptverteiler's peer room names directly (``rows[card] = (tier, kept per layer, dense per layer)``),
        not derived from a PF2b place swap. One mechanism for the ROWS record, never a second."""
        self = cls.__new__(cls)
        if rows_api is None:
            from flliper.srt import formhp_peer_rows as rows_api
        self.api, self.control, self.live_map, self.driver = rows_api, control, live_map, driver
        self.ready = ready or (lambda: None)
        self.rows = {int(c): (int(t), dict(k), dict(d)) for c, (t, k, d) in rows.items()}
        self.todo, self.lent, self.out = [], [], None
        self.mode, self.failed, self.why = "idle", False, ""
        self.lend_op = getattr(rows_api, "OP_LEND_ROOM", None) or rows_api.OP_LEND
        return self

    def _send(self, card: int, op: int) -> Optional[str]:
        why = self.ready()
        if why:
            return why
        tier, kept, dense = self.rows[card]
        kw = {"layerbound": True} if getattr(self, "layerbound", False) else {}   # formhp-pf2b-layerbound-1121: the lent rows carry live experts on purpose
        refused, job = self.api.host_send(self.control, self.live_map, tier, kept, op, driver=self.driver, dense_rows_by_layer=dense, **kw)
        if refused:
            return refused
        self.out = (card, job, op)
        return None

    def _poll(self) -> Optional[bool]:
        card, job, op = self.out
        tier = self.rows[card][0]
        r = self.api.host_result(self.control, job, tier, op, driver=self.driver, card=card)
        if r is None:
            return None
        self.out = None
        return bool(r)

    def lend(self) -> Optional[str]:
        if self.mode == "idle":
            if not getattr(self.api, "enabled", lambda: True)():
                self.failed, self.why = True, "FLLIPER_FORMHP_PEER_ROWS=0: no stage pool on the peers"
                self.mode = "lend"
                return None
            bad = [c for c in self.rows if c in getattr(self.api, "HOST_NOT_LENDABLE", {})]
            if bad:
                self.failed, self.why = True, f"card {bad[0]} not lendable: {self.api.HOST_NOT_LENDABLE[bad[0]]}"
                self.mode = "lend"
                return None
            self.todo = sorted(self.rows)
            self.mode = "lend"
        if self.failed or self.out is not None or not self.todo:
            return None
        return self._send(self.todo[0], getattr(self, "lend_op", None) or self.api.OP_LEND)   # S4d: the Hauptverteiler's peer room sends OP_LEND_ROOM

    def lend_result(self) -> Optional[bool]:
        if self.failed and self.mode == "lend" and self.out is None and not self.lent:
            return False
        if self.mode == "rollback":
            return self._rollback()
        if self.out is not None:
            r = self._poll()
            if r is None:
                return None
            card = self.todo.pop(0)
            if r:
                self.lent.append(card)
            else:
                self.failed, self.why = True, f"card {card}: ROWS LEND refused (NACK)"
                if self.lent:
                    self.mode = "rollback"
                    return self._rollback()
                return False
        if self.todo:
            self.lend()                          # the next card's record when the channel allows (None meanwhile)
            return None
        return True

    def _rollback(self) -> Optional[bool]:
        if self.out is not None:
            r = self._poll()
            if r is None:
                return None
            if r:
                self.lent.pop(0)
        if not self.lent:
            self.mode = "lend"
            return False
        self._send(self.lent[0], self.api.OP_RETURN)
        return None

    def unlend(self) -> Optional[str]:
        if self.mode != "unlend":
            self.mode = "unlend"
            self.todo = list(self.lent)
        if self.out is not None or not self.todo:
            return None
        return self._send(self.todo[0], self.api.OP_RETURN)

    def unlend_result(self) -> Optional[bool]:
        if self.out is not None:
            r = self._poll()
            if r is None:
                return None
            if not r:                            # the pool still holds tensors: asked again at a later event, the bound stays
                return False
            card = self.todo.pop(0)
            if card in self.lent:
                self.lent.remove(card)
        if self.todo:
            self.unlend()
            return None
        self.mode = "idle"
        return True


def xfer_line(plan: XferPlan, *, episode: int = 0) -> str:
    return (f"PF2B-XFER episode={episode} expert_moves={len(plan.to_host)} intra={len(plan.intra)} dense_puts={len(plan.dense)} "
            f"streamed_to_cpu={len(getattr(plan, 'to_cpu', ()) or ())} dense_mib={plan.dense_bytes / 2 ** 20:.1f} host_rows={sum(len(r) for r in plan.host_rows.values())} "
            f"moved_heat={plan.moved_heat:.0f} freed={ {f'{c}:{l}': k for (c, l), k in sorted(plan.freed.items())} }")
