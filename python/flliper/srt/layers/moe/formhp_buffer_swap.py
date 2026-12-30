# SPDX-License-Identifier: Apache-2.0
"""formhp-buffer-swap-1119 S1 -- the PURE core of the buffer-swap executor (numpy + python; no torch / CUDA, no side effects, wired to nothing).

(binding): every card keeps ONE reserved buffer row per layer (booked with the main
distributor, never counted as a place); a new expert loads in the background DIRECTLY from its FORM COPY into the target card's buffer row (each card over its own
link, no mailbox, no staging over the 5090); at a round boundary there is ONLY a switch; the old row then is the card's new buffer.

The consequence this module is built on: since every byte comes from a form copy, NO move needs the bytes of another move. A chain "hot V100 expert A -> 5090, the
5090's coldest B -> 3080, the 3080's coldest C -> V100" therefore loads all three AT ONCE (each into its card's buffer) and switches together; the rows A, B, C leave
become the three cards' new buffers. The old executor's step dependencies (a row freed only by an earlier flip, 69 % of the planned steps in P2B61) do not exist.

Model, per layer ``l``:
  * every card ``c`` has ``K[c][l] + 1`` physical rows (``BUFFER_ROWS`` = 1, the plan's one buffer row); at every moment it holds at most ``K`` experts, so at least
    one row is unoccupied -- that row is "the buffer"; any further unoccupied rows are free places (the card is below K).
  * a GROUP is a set of moves of ONE layer that switches atomically. Each move ``(e, src_card, src_row, dst_card, dst_row)`` lands in an UNOCCUPIED row of its
    destination (never routed to: no reader), and after the switch every card holds at most K experts again (it gave at least as many as it took beyond its free
    places). Groups are built as CHAINS (:func:`build_groups`): start at the hottest pending move, land it; a card that thereby goes over K must give one of its
    leaving experts (the coldest), which continues the chain; the chain closes at a card with a free place, at a card that already gave, or at the CPU (Soll CPU:
    prefill only). A chain that would need a row it cannot get is not formed (the layer's remaining moves wait for the next batch; a layer that cannot make any
    progress is reported BLOCKED BY NAME).
  * a BATCH = the groups formed at one time; all its loads run in parallel (each card's link carries its own loads, hottest group first), each group switches at the
    first round boundary after ALL its loads finished (:func:`simulate`). The next batch of a layer is formed after the switch (the buffers have rotated).
  * the CPU (card -1) is never a load target (an expert whose Soll is the CPU just stops being served from its card: its row frees at the switch) and is a SOURCE
    only through the form copy (row -1).

:func:`simulate` replays loads and switches event by event and checks after every event: every expert has exactly one serving home, no row holds two experts, a load
only writes an unoccupied row that nobody routes to, no card is over K after a switch, the CPU serves nothing when the Soll has no CPU expert, and at the end
Ist == Soll. It returns the time until Ist == Soll and the per-batch numbers.

Fremdprojekte: the Soll is :func:`formhp_place_exec.soll` (``formhp_placer.solve``); EPLB / DeepSpeed-MoE / vLLM / SGLang expert rebalancers move experts between
equal ranks with a global all-to-all and no per-card buffer row; none plans a multi-stage cascade with atomic switches. The chain closure is the classic cycle
decomposition of a permutation with free slots (as in :func:`formhp_place_exec.plan_moves`), here without the sequencing: a chain is ONE switch.
"""

from __future__ import annotations

import heapq
import os
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

CPU = -1
NO_ROW = -1
#: reserved buffer rows per (card, layer), never counted in K
def _rows_from_env() -> int:
    try:
        return min(4, max(1, int(os.environ.get(BUFFER_ROWS_ENV, "") or 1)))
    except ValueError:
        return 1


#: nemochonk-1223 ``FLLIPER_FORMHP_BUFFER_ROWS`` (1 .. 4, default 1; read once): as many exchanges as a layer may have on their way at a time. One exchange is a cycle of rounds -- its
#: copies, the switch record before it, its own -- and with one row a layer goes round it once: 7.8 rounds in the C++ RUN of the Qwen (bench_fuenf.py), i.e. 6 exchanges a round over 48 layers
BUFFER_ROWS_ENV = "FLLIPER_FORMHP_BUFFER_ROWS"
BUFFER_ROWS = _rows_from_env()
#: bytes of one expert record (Marlin; the 1Cat record is 2764880 B -- same order)
REC_BYTES = 2764992
#: a decode round at bs8 (P2B64 LINKS round_ms ~31.8)
ROUND_S = 0.032


class Move(NamedTuple):
    layer: int
    expert: int
    src_card: int     # -1 = CPU (the bytes come from the form copy anyway)
    src_row: int      # -1 for CPU
    dst_card: int     # -1 = CPU (no load: the expert is no longer served from a card)
    dst_row: int      # -1 for CPU


@dataclass
class Group:
    layer: int
    moves: List[Move] = field(default_factory=list)
    heat: float = 0.0   # the hottest moving expert's heat (the batch order)
    fallback: bool = False   # a CPU expert placed on a card with a free place because its Soll card had no row (cpu_fallback)

    def loads(self) -> List[Move]:
        return [m for m in self.moves if m.dst_card >= 0]


@dataclass
class Batch:
    groups: List[Group] = field(default_factory=list)
    blocked: Dict[int, str] = field(default_factory=dict)   # layer -> why no group could be formed although moves are pending


class SwapInvariantError(AssertionError):
    """A broken invariant, by name (the simulator and the live checks raise it)."""


def booked(bx) -> list:
    """Every group of the exchange that is spoken for: on its way (``flights``), its switch open (``switched``), or its record out in front of the executor's turn at this very boundary (``leaving``). Its experts do not
    move again before the next boundary, its layers begin no other exchange with a buffer row, and the RAM rows it has left are written by nobody (``held`` in ``BufSwapHost._ram_exchange`` and
    ``formhp_heat_order.step``): the round under way may have been launched with the table before, and the processor reads them. A CARD's row it has left may be had at once: what goes into a row of the 5090 or comes from it
    waits for the rounds launched so far, and a partner card's own load for its word that it has the record (``vacated_unsettled``)."""
    return [*bx.flights, *bx.switched, *getattr(bx, "leaving", ())]


def _cap(cap, C: int, L: int) -> np.ndarray:
    a = np.asarray(cap, dtype=np.int64)
    if a.shape != (C, L):
        raise ValueError(f"cap must be [cards={C}, layers={L}], got {a.shape}")
    return a


def layer_rows(ic_l: np.ndarray, ir_l: np.ndarray, C: int, cap_l: Sequence[int], reserved: Optional[Mapping[int, Set[int]]] = None) -> Dict[int, List[int]]:
    """The UNOCCUPIED rows of every card in one layer (rows 0 .. K + BUFFER_ROWS - 1), minus rows reserved by a load in flight."""
    out: Dict[int, List[int]] = {}
    for c in range(C):
        phys = int(cap_l[c]) + BUFFER_ROWS
        used = set(int(r) for r in ir_l[ic_l == c].tolist())
        res = set(reserved.get(c, ())) if reserved else set()
        out[c] = [r for r in range(phys) if r not in used and r not in res]
    return out


def _within(occ: np.ndarray, net: Mapping[int, int], cap_l: Sequence[int], C: int) -> bool:
    """After the batch's switches no card is over K -- or, for a card that is over K ALREADY (its K shrank: a KV stage ahead, a lent row), no card grows:
    such a card may only give (P2B67: one card over K blocked every chain of all 48 layers)."""
    return all(int(occ[c]) + int(net[c]) <= max(int(cap_l[c]), int(occ[c])) for c in range(C))


def build_groups(l: int, ic_l: np.ndarray, ir_l: np.ndarray, sc_l: np.ndarray, cap_l: Sequence[int], heat_l: Optional[np.ndarray] = None,
                 busy: Optional[Set[int]] = None, reserved: Optional[Mapping[int, Set[int]]] = None, max_groups: int = 0,
                 cpu_fallback: bool = True, no_free_cards: Sequence[int] = ()) -> Tuple[List[Group], Optional[str]]:
    """The groups of ONE layer that can load NOW (one batch). ``ic_l`` / ``ir_l`` the Ist card / row of every expert, ``sc_l`` the Soll card, ``cap_l[c]`` = K,
    ``busy`` experts already in a group in flight (not moved again), ``reserved`` rows already targeted by a load in flight. -> (groups, why_blocked or None).

    ``cpu_fallback`` (formhp-buffer-swap-1119 7.2): an expert on the CPU whose Soll chain cannot be formed (its Soll card has no unoccupied
    row -- P2B79: ``card 0 has no unoccupied row (all rows reserved by loads in flight)`` on up to all 48 layers, 363 experts stayed on the CPU beside free partner places -- or the
    chain finds no giver) goes NOW, as a one-move group, to the fastest OTHER card that has a free place and an unoccupied row (a free place needs no giver, the card stays within K);
    the next batch's Soll brings it up when its rows are there. Only the CPU's experts: any other expert is already served from a card.

    CPU FIRST, whatever the Soll says (P2B80: in 94 % of the PLATZ samples experts sat on the CPU while the
    cards together had at least as many free rows; ``cpu_dst_skipped`` +11822 in 14 min = the executor's OWN Soll left experts on the CPU): after the chains, every expert still on the CPU
    (a Soll-CPU expert is not 'pending', no chain is ever formed for it) takes an unoccupied row of ITS layer on the fastest card with a free place -- never on ``no_free_cards`` (the 5090:
    its rows are the KV's). A Soll that leaves it on the CPU does not move it back (a CPU destination is never launched), so this does not ping-pong."""
    E = int(ic_l.shape[0])
    C = len(cap_l)
    h = np.zeros(E) if heat_l is None else np.asarray(heat_l, dtype=np.float64)
    busy = set(busy or ())
    occ = np.array([int(np.count_nonzero(ic_l == c)) for c in range(C)], dtype=np.int64)
    rows = layer_rows(ic_l, ir_l, C, cap_l, reserved)
    pending = [int(e) for e in np.nonzero(ic_l != sc_l)[0].tolist() if int(e) not in busy]
    if not pending and not (cpu_fallback and bool(np.any(ic_l < 0))):
        return [], None
    # the experts that LEAVE each card (candidates to give), coldest first; the movers in heat order, hottest first
    leaving: Dict[int, List[int]] = {c: sorted([e for e in pending if int(ic_l[e]) == c], key=lambda e: (h[e], e)) for c in range(C)}
    order = sorted(pending, key=lambda e: (-h[e], e))
    taken: Set[int] = set()
    groups: List[Group] = []
    # per card in THIS batch: rows still available, net change of occupancy so far
    avail = {c: list(rows[c]) for c in range(C)}
    net = {c: 0 for c in range(C)}
    for start in order:
        if start in taken:
            continue
        if max_groups and len(groups) >= max_groups:
            break
        chain: List[Tuple[int, int, int]] = []   # (expert, dst_card, dst_row)
        t_avail = {c: list(v) for c, v in avail.items()}
        t_net = dict(net)
        t_taken: Set[int] = set()
        cur = start
        ok = False
        for _hop in range(2 * C + 2):
            src = int(ic_l[cur])
            dst = int(sc_l[cur])
            t_taken.add(cur)
            if src >= 0:
                t_net[src] -= 1
            if dst < 0:   # to the CPU: no load, its row frees at the switch -- the chain ends here
                chain.append((cur, CPU, NO_ROW))
                ok = _within(occ, t_net, cap_l, C)
                break
            if not t_avail[dst]:
                break   # no unoccupied row on the destination in this batch
            row = t_avail[dst].pop(0)
            chain.append((cur, dst, row))
            t_net[dst] += 1
            if occ[dst] + t_net[dst] <= int(cap_l[dst]):
                ok = _within(occ, t_net, cap_l, C)
                break   # the destination had a free place (or gave already): closed
            # the destination is over K: it must give one of its leaving experts (the coldest not yet moving)
            nxt = next((x for x in leaving[dst] if x not in taken and x not in t_taken), None)
            if nxt is None:
                break
            cur = nxt
        if not ok:
            if cpu_fallback and int(ic_l[start]) < 0 and int(sc_l[start]) >= 0:
                alt = next((c for c in range(C) if c != int(sc_l[start]) and c not in no_free_cards and avail[c] and int(occ[c]) + int(net[c]) < int(cap_l[c])), None)
                if alt is not None:
                    row = avail[alt].pop(0)
                    net[alt] += 1
                    g = Group(layer=int(l), moves=[Move(int(l), int(start), CPU, NO_ROW, int(alt), int(row))], heat=float(h[start]), fallback=True)
                    groups.append(g)
                    taken.add(start)
            continue
        g = Group(layer=int(l))
        for e, dc, dr in chain:
            g.moves.append(Move(int(l), int(e), int(ic_l[e]), int(ir_l[e]) if int(ic_l[e]) >= 0 else NO_ROW, int(dc), int(dr)))
        g.heat = float(max(h[e] for e, _dc, _dr in chain))
        groups.append(g)
        taken |= t_taken
        avail, net = t_avail, t_net
    if cpu_fallback:
        cpu_res = sorted((int(e) for e in np.nonzero(ic_l < 0)[0].tolist() if int(e) not in taken and int(e) not in busy), key=lambda e: (-h[e], e))
        for e in cpu_res:
            alt = next((c for c in range(C) if c not in no_free_cards and avail[c] and int(occ[c]) + int(net[c]) < int(cap_l[c])), None)
            if alt is None:
                break
            row = avail[alt].pop(0)
            net[alt] += 1
            taken.add(e)
            groups.append(Group(layer=int(l), moves=[Move(int(l), int(e), CPU, NO_ROW, int(alt), int(row))], heat=float(h[e]), fallback=True))
    if groups:
        return groups, None
    if not order:
        return [], None
    # nothing could be formed: name why (the hottest pending move's obstacle)
    e0 = order[0]
    dst = int(sc_l[e0])
    if dst >= 0 and not rows[dst]:
        return [], f"layer {l}: card {dst} has no unoccupied row (all rows reserved by loads in flight)"
    return [], f"layer {l}: no closed chain from expert {e0} ({int(ic_l[e0])} -> {dst}): every card on the way is full and has no leaving expert to give"


def plan_batch(ist_card, ist_row, soll_card, cap, heat=None, busy: Optional[Mapping[int, Set[int]]] = None,
               reserved: Optional[Mapping[Tuple[int, int], Set[int]]] = None, layers: Optional[Sequence[int]] = None, cpu_fallback: bool = True,
               no_free_cards: Sequence[int] = ()) -> Batch:
    """One batch over all (or the given) layers: the groups that can load now, hottest first across layers."""
    ic = np.asarray(ist_card, dtype=np.int64)
    ir = np.asarray(ist_row, dtype=np.int64)
    sc = np.asarray(soll_card, dtype=np.int64)
    L, _E = ic.shape
    capa = np.asarray(cap, dtype=np.int64)
    C = int(capa.shape[0])
    capa = _cap(capa, C, L)
    H = None if heat is None else np.asarray(heat, dtype=np.float64)
    out = Batch()
    for l in (range(L) if layers is None else layers):
        res_l = {c: set(reserved.get((c, l), ())) for c in range(C)} if reserved else None
        gs, why = build_groups(l, ic[l], ir[l], sc[l], [int(capa[c, l]) for c in range(C)], None if H is None else H[l],
                               busy=(busy or {}).get(l), reserved=res_l, cpu_fallback=cpu_fallback, no_free_cards=no_free_cards)
        out.groups.extend(gs)
        if why is not None:
            out.blocked[int(l)] = why
    out.groups.sort(key=lambda g: (-g.heat, g.layer))
    return out


def apply_switch(ic: np.ndarray, ir: np.ndarray, g: Group) -> None:
    """The switch of one group on the Ist tables (in place): every moving expert's home becomes its destination row."""
    for m in g.moves:
        ic[m.layer, m.expert] = m.dst_card
        ir[m.layer, m.expert] = m.dst_row


@dataclass
class SimResult:
    t_done: float                     # seconds until Ist == Soll
    batches: int
    groups: int
    loads: int
    loads_per_card: Dict[int, int]
    max_group_len: int
    rounds: int


def _check(ic: np.ndarray, ir: np.ndarray, capa: np.ndarray, reserved: Mapping[Tuple[int, int], Set[int]], cpu_allowed: bool, where: str) -> None:
    L, E = ic.shape
    C = int(capa.shape[0])
    for l in range(L):
        for c in range(C):
            on = ic[l] == c
            n = int(np.count_nonzero(on))
            if n > int(capa[c, l]):
                raise SwapInvariantError(f"{where}: layer {l} card {c} holds {n} experts > K {int(capa[c, l])}")
            rws = ir[l][on]
            if len(set(rws.tolist())) != n:
                raise SwapInvariantError(f"{where}: layer {l} card {c}: a row holds two experts")
            if n and (rws.min() < 0 or rws.max() >= int(capa[c, l]) + BUFFER_ROWS):
                raise SwapInvariantError(f"{where}: layer {l} card {c}: a home row outside 0..K")
            clash = set(rws.tolist()) & set(reserved.get((c, l), ()))
            if clash:
                raise SwapInvariantError(f"{where}: layer {l} card {c}: rows {sorted(clash)} are a home AND a load target")
        if not cpu_allowed and np.count_nonzero(ic[l] == CPU):
            raise SwapInvariantError(f"{where}: layer {l}: {int(np.count_nonzero(ic[l] == CPU))} expert(s) on the CPU although the Soll has none")


def simulate(ist_card, ist_row, soll_card, cap, link_gbps: Mapping[int, float], heat=None, rec_bytes: int = REC_BYTES, round_s: float = ROUND_S,
             max_batches: int = 10000) -> SimResult:
    """Replays the executor: each card's link loads its moves one after another (hottest group first); a group switches at the first round boundary after all
    its loads finished; a layer's next groups are formed as soon as rows free up (every switch re-plans the layers it touched). Checks the invariants after
    every switch; raises :class:`SwapInvariantError` by name."""
    ic = np.array(ist_card, dtype=np.int64, copy=True)
    ir = np.array(ist_row, dtype=np.int64, copy=True)
    sc = np.asarray(soll_card, dtype=np.int64)
    capa = np.asarray(cap, dtype=np.int64)
    L, E = ic.shape
    C = int(capa.shape[0])
    cpu_allowed = bool(np.count_nonzero(sc == CPU)) or bool(np.count_nonzero(ic == CPU))
    cpu_end_allowed = bool(np.count_nonzero(sc == CPU))
    reserved: Dict[Tuple[int, int], Set[int]] = {}
    busy: Dict[int, Set[int]] = {}
    link_free = {c: 0.0 for c in range(C)}
    events: List[Tuple[float, int, Group]] = []   # (switch time, seq, group)
    seq = 0
    now = 0.0
    n_batches = n_groups = n_loads = 0
    per_card = {c: 0 for c in range(C)}
    max_len = 0
    H = None if heat is None else np.asarray(heat, dtype=np.float64)
    dirty: Set[int] = set(range(L))
    while True:
        if dirty:
            b = plan_batch(ic, ir, sc, capa, heat=H, busy=busy, reserved=reserved, layers=sorted(dirty))
            dirty = set()
            if b.groups:
                n_batches += 1
            for g in b.groups:
                n_groups += 1
                max_len = max(max_len, len(g.moves))
                done = now
                for m in g.loads():
                    rate = float(link_gbps[m.dst_card]) * 1e9
                    start = max(now, link_free[m.dst_card])
                    end = start + rec_bytes / rate
                    link_free[m.dst_card] = end
                    done = max(done, end)
                    reserved.setdefault((m.dst_card, m.layer), set()).add(m.dst_row)
                    n_loads += 1
                    per_card[m.dst_card] += 1
                busy.setdefault(g.layer, set()).update(m.expert for m in g.moves)
                t_sw = (int(done / round_s) + 1) * round_s   # the first round boundary after the last load
                heapq.heappush(events, (t_sw, seq, g))
                seq += 1
            _check(ic, ir, capa, reserved, cpu_allowed, f"after batch {n_batches} at t={now:.3f}")
        if not events:
            break
        if n_batches > max_batches:
            raise SwapInvariantError(f"no convergence after {max_batches} batches")
        t_sw, _s, g = heapq.heappop(events)
        now = t_sw
        # every group switching at this boundary
        batch_now = [g]
        while events and events[0][0] <= now:
            batch_now.append(heapq.heappop(events)[2])
        for gg in batch_now:
            apply_switch(ic, ir, gg)
            for m in gg.loads():
                reserved[(m.dst_card, m.layer)].discard(m.dst_row)
            busy[gg.layer].difference_update(m.expert for m in gg.moves)
            dirty.add(gg.layer)
        _check(ic, ir, capa, reserved, cpu_allowed, f"after the switch at t={now:.3f}")
    if not np.array_equal(ic, sc):
        stuck = [int(l) for l in range(L) if not np.array_equal(ic[l], sc[l])]
        raise SwapInvariantError(f"Ist != Soll at the end: layers {stuck[:8]} (blocked: {plan_batch(ic, ir, sc, capa, heat=H).blocked})")
    if not cpu_end_allowed and np.count_nonzero(ic == CPU):
        raise SwapInvariantError("experts on the CPU at the end although the Soll has none")
    return SimResult(t_done=now, batches=n_batches, groups=n_groups, loads=n_loads, loads_per_card=per_card, max_group_len=max_len,
                     rounds=int(round(now / round_s)))
