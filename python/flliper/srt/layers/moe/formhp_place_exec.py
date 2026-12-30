# SPDX-License-Identifier: Apache-2.0
"""formhp-place-exec-1118 (STEP 1 of the central-placer redesign; PURE: numpy + python, no torch / CUDA, no side effects, wired to nothing).

ONE placer decides where every expert of every layer lives; everything else only EXECUTES the placer's diff. This module is the pure core of that:

  * :func:`soll`            heat + Ist + the TARGET capacity per card and layer -> the Soll card of every expert. It is :func:`formhp_placer.solve` (the shadow placer's
                            per-layer fill by heat with the cascade's hysteresis bonus) driven with a plain stage list and ``buffer_rows=0`` -- the fixed arrival-buffer row of the
                            old design is GONE here (an exchange goes through ANY free row of the layer, see :func:`plan_moves`). The capacity is an INPUT: the caller passes the
                            capacity AFTER the next known change (post-prefill KV, predicted KV growth); this module does not compute KV.
  * :func:`plan_moves`      Ist (card, row) + Soll card -> ordered steps ``(layer, expert, from_card, from_row, to_card, to_row)`` per layer. A step may only target a row that is
                            FREE at that point of the sequence (an unoccupied slot first, else the card's one buffer row); a row is never written while its occupant has not been
                            re-homed; an exchange with a full card lands in that card's buffer and the vacated row becomes the new buffer (the cold one out / the hot one in, in
                            either order, whichever row is free); when every target is full the coldest blocker steps into a free row of ANY card (a cycle break, ``Plan.transit``);
                            CPU only for experts whose Soll is CPU; a layer that has no free row anywhere and cannot proceed is reported BLOCKED BY NAME (``Plan.blocked``).
  * :func:`per_card_loads` / :func:`step_deps` / :func:`schedule` / :func:`flip_batches`
                            what each card must LOAD (from the host form copy, each over its own link, all cards in parallel), which step depends on which (a row freed by an
                            earlier step is written only after that step's FLIP; an expert moved twice only after its first flip), and the timing of loads and flips: a flip
                            happens at the first round boundary after its load finished.
  * :func:`simulate`        the invariant checker: replays a schedule event by event (loads, flips) and checks after EVERY event that each expert has exactly one serving home,
                            no row holds two experts, nothing is written to a row that is occupied / reserved / beyond the target capacity, the CPU is never used when the Soll
                            has no CPU, and at the end Ist == Soll. Returns the time until Ist == Soll.

Conventions: cards are indexed 0..C-1 (any numbering; ``card_order`` lists them fastest first, default 0..C-1); card ``-1`` = CPU, row ``-1`` = no row (the form copy in host RAM, the
home of a CPU expert). ``cap[c][l]`` = K, the expert capacity of card ``c`` in layer ``l`` in the TARGET state. EVERY card (5090, 3080, V100: all of them use their whole VRAM, none has
free VRAM for a temporary row) keeps exactly ONE reserved buffer row per layer that is NEVER counted in K: the card has K + ``buffer_rows`` physical rows per layer. The buffer is not a
fixed row: a swap onto a card that is full (occupancy K) lands in its buffer row; after the flip the row the swap vacated is the card's new buffer row. Unoccupied slots (occupancy < K)
are used first when they exist (the step order and the transit choice prefer them). At most one landing in the buffer of a (card, layer) at a time (it is the one extra physical row: a
second one waits for the first flip, named in :class:`Schedule`); the CPU is never a swap path. Free VRAM that appears later only RAISES K -- an input change, not a transit. A row
index >= K + buffer_rows is CONDEMNED (it exists now, it must be vacated, it is never a target). Serving rule: the old row stays an expert's home until its flip, and the target row is
reserved from the load start.

Fremdprojekte: see the report of the commit (formhp_placer.solve reused for the Soll; EPLB / DeepSpeed / vLLM / SGLang rebalancers solve equal-rank placement and have no
multi-stage, free-row-sequenced move plan; the move ordering is the classic "sort a permutation with free slots" cycle break).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

#: bytes of one expert record on the card (the form copy that is loaded)
REC_BYTES = 2764992
#: the decode round the flips are aligned to (seconds)
ROUND_S = 0.080
#: reserved buffer rows per (card, layer), never counted in K (architect, 18.11.: every card keeps exactly one; no growable transit)
BUFFER_ROWS = 1

CPU = -1


class Step(NamedTuple):
    layer: int
    expert: int
    from_card: int      # -1 = the host form copy (CPU home): an ascent loads from there
    from_row: int       # -1 for CPU
    to_card: int        # -1 = CPU: no load, the expert just keeps being served from the host copy (Soll CPU only)
    to_row: int


# ---------------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------------
def _cap_array(cap, L: Optional[int] = None) -> np.ndarray:
    a = np.asarray(cap, dtype=np.int64)
    if a.ndim != 2:
        raise ValueError(f"cap must be [cards][layers], got shape {a.shape}")
    if L is not None and a.shape[1] != L:
        raise ValueError(f"cap has {a.shape[1]} layers, heat/ist has {L}")
    if (a < 0).any():
        raise ValueError("cap must be >= 0")
    return a


def _order(card_order: Optional[Sequence[int]], C: int) -> List[int]:
    o = list(range(C)) if card_order is None else [int(c) for c in card_order]
    if sorted(o) != list(range(C)):
        raise ValueError(f"card_order {o} must be a permutation of 0..{C - 1}")
    return o


# ---------------------------------------------------------------------------------------------------------------------------
# 1. soll
# ---------------------------------------------------------------------------------------------------------------------------
def soll(heat, ist_card, cap, card_order: Optional[Sequence[int]] = None, hyst: float = 0.25, min_gain: float = 4.0, z: float = 3.0) -> np.ndarray:
    """Soll card of every expert: ``[L, E]`` int, card index, ``-1`` = CPU only when the layer's capacity over all cards is exceeded.

    Per layer the cards, fastest first, each take the hottest still unplaced experts up to ``cap[card][layer]``; an expert that SITS on the card gets the cascade's hysteresis
    bonus ``max(hyst*h, min_gain, z*sqrt(2h))`` (ties go to the sitter, then to the lower id) -- :func:`formhp_placer.solve`, reused unchanged with ``buffer_rows=0``.
    ``cap`` is the TARGET capacity ([cards][layers]) after the next known change.
    """
    from flliper.srt.layers.moe import formhp_placer as PL      # the placer's pure fill; no torch use here (the package import is the repo's)

    H = np.asarray(heat, dtype=np.float64)
    if H.ndim != 2:
        raise ValueError("heat must be [L, E]")
    L, E = H.shape
    ist = np.asarray(ist_card, dtype=np.int64)
    if ist.shape != (L, E):
        raise ValueError(f"ist_card shape {ist.shape} != heat shape {(L, E)}")
    capa = _cap_array(cap, L)
    C = capa.shape[0]
    order = _order(card_order, C)
    if ist.size and (ist.min() < -1 or ist.max() >= C):
        raise ValueError("ist_card holds a card outside -1..C-1")
    pos = np.full(C + 1, C, np.int64)               # card -> stage index; index C (= card -1 via ist % ...) handled below
    for i, c in enumerate(order):
        pos[c] = i
    tier_of = np.where(ist < 0, C, pos[np.maximum(ist, 0)])
    stages = tuple(PL.Stage(f"card{c}", i, c) for i, c in enumerate(order)) + (PL.Stage("cpu", C, None),)
    rows = {i: capa[c] for i, c in enumerate(order)}
    snap = PL.Snapshot(epoch=0, mode="decode", heat=H, tier_of=tier_of, stages=stages, rows=rows, lent=np.zeros(L, np.int64), inflight={}, static_tiers=frozenset(),
                       hyst=float(hyst), min_gain=float(min_gain), z=float(z), buffer_rows=0)
    res = PL.solve(snap)
    to_card = np.array(order + [CPU], dtype=np.int64)
    return to_card[res.soll]


# ---------------------------------------------------------------------------------------------------------------------------
# 2. plan_moves
# ---------------------------------------------------------------------------------------------------------------------------
@dataclass
class Plan:
    steps: List[Step] = field(default_factory=list)          # layer-major, in execution order inside a layer
    transit: List[bool] = field(default_factory=list)        # aligned with steps: True = a cycle-breaking move to a spare row (the expert is NOT home yet)
    buf: List[bool] = field(default_factory=list)            # aligned: True = the step lands in the target card's BUFFER row (the card is full, occupancy K)
    blocked: Dict[int, str] = field(default_factory=dict)    # layer -> reason, named
    buffer_rows: int = BUFFER_ROWS

    def by_layer(self) -> Dict[int, List[Step]]:
        out: Dict[int, List[Step]] = {}
        for s in self.steps:
            out.setdefault(s.layer, []).append(s)
        return out

    @property
    def n_transit(self) -> int:
        return int(sum(self.transit))

    @property
    def n_buffer(self) -> int:
        return int(sum(self.buf))


def _plan_layer(l: int, ic: np.ndarray, ir: np.ndarray, sc: np.ndarray, cap_l: List[int], rank: List[int], heat_l: Optional[np.ndarray], bufrows: int,
                unusable: Optional[Dict[int, Set[int]]] = None) -> Tuple[List[Step], List[bool], List[bool], Optional[str]]:
    C = len(cap_l)
    E = len(ic)
    phys = [c + bufrows for c in cap_l]                     # physical rows per card in this layer: K + the reserved buffer
    cur_c = [int(x) for x in ic]
    cur_r = [int(x) for x in ir]
    tgt = [int(x) for x in sc]
    occ: List[Set[int]] = [set() for _ in range(C)]
    for e in range(E):
        c, r = cur_c[e], cur_r[e]
        if c >= C or c < -1:
            raise ValueError(f"layer {l} expert {e}: ist card {c} out of range")
        if c >= 0:
            if r < 0:
                raise ValueError(f"layer {l} expert {e}: on card {c} without a row")
            if r in occ[c]:
                raise ValueError(f"layer {l} card {c} row {r}: two experts")
            occ[c].add(r)
        elif r != -1:
            raise ValueError(f"layer {l} expert {e}: CPU expert with row {r}")
    want = [0] * C
    for e in range(E):
        if tgt[e] >= C or tgt[e] < -1:
            raise ValueError(f"layer {l} expert {e}: soll card {tgt[e]} out of range")
        if tgt[e] >= 0:
            want[tgt[e]] += 1
    for c in range(C):
        if want[c] > cap_l[c]:
            raise ValueError(f"layer {l} card {c}: soll {want[c]} experts > capacity K={cap_l[c]}")
    # free rows per card as a heap of (freed_in_this_plan, row): a row that is free NOW is taken before one an earlier step of this plan frees (no wait for that
    # step's flip -- formhp-central-1118: the hot CPU expert took the row the cold one was just vacating and waited a whole wave for it)
    free: List[List[Tuple[int, int]]] = []
    for c in range(C):
        bad = (unusable or {}).get(c, ())   # rows the card does not give (quarantine, lent / bound to a stage pool): never a target
        f = [(0, r) for r in range(phys[c]) if r not in occ[c] and r not in bad]
        heapq.heapify(f)
        free.append(f)
    heat = np.zeros(E) if heat_l is None else np.asarray(heat_l, dtype=np.float64)
    pending = {e for e in range(E) if tgt[e] != cur_c[e] or (cur_c[e] >= 0 and cur_r[e] >= phys[cur_c[e]])}
    steps: List[Step] = []
    transit: List[bool] = []
    bufuse: List[bool] = []
    guard = 3 * len(pending) + 8
    cpu_rank = C

    def rk(c: int) -> int:
        return cpu_rank if c < 0 else rank[c]

    cnt = [sum(1 for r in occ[c] if r < phys[c]) for c in range(C)]

    def n_in(c: int) -> int:
        """occupied rows of the card's physical range (condemned residents do not count: they are on rows that vanish)"""
        return cnt[c]

    def needs_buffer(c: int) -> bool:
        """a landing on card c is a BUFFER landing when all K slots are taken (occupancy K); an unoccupied slot (occupancy < K) is used first"""
        return c >= 0 and n_in(c) >= cap_l[c]

    def move(e: int, tc: int, is_transit: bool) -> None:
        fc, fr = cur_c[e], cur_r[e]
        ub = needs_buffer(tc)
        tr = heapq.heappop(free[tc])[1] if tc >= 0 else -1
        steps.append(Step(l, e, fc, fr, tc, tr))
        transit.append(is_transit)
        bufuse.append(ub)
        if fc >= 0:
            occ[fc].discard(fr)
            if fr < phys[fc]:
                cnt[fc] -= 1
                heapq.heappush(free[fc], (1, fr))           # the vacated row is the card's new buffer / free slot; a condemned row (>= K + buffer) vanishes instead
        if tc >= 0:
            occ[tc].add(tr)
            cnt[tc] += 1
        cur_c[e], cur_r[e] = tc, tr
        if tc == tgt[e]:
            pending.discard(e)

    def prio(e: int):
        d = rk(tgt[e]) - rk(cur_c[e])
        ub = needs_buffer(tgt[e])                           # unoccupied slots first, a buffer landing after them within the same class
        if d > 0:
            return (0, ub, heat[e], e)                      # downward first, the coldest first: these free rows
        if d < 0:
            return (1, ub, -heat[e], e)                     # then upward into the freed rows, the hottest first
        return (2, ub, 0.0, e)                              # same-card relocation off a condemned row last

    while pending:
        if len(steps) > guard:
            return steps, transit, bufuse, f"layer {l}: no convergence after {len(steps)} steps, {len(pending)} experts pending"
        ready = [e for e in pending if tgt[e] == -1 or free[tgt[e]]]
        if ready:
            e = min(ready, key=prio)
            move(e, tgt[e], False)
            continue
        # deadlock: every target card has no free row left (buffer busy). Break it through a free row of ANY card: the coldest expert that blocks the hottest waiting one goes out first.
        waiting = []
        for x in pending:
            t = tgt[x]
            ys = [y for y in pending if y != x and cur_c[y] == t]
            if ys:
                waiting.append((x, ys))
        spare = [f for f in range(C) if free[f]]
        if not spare:
            return steps, transit, bufuse, (f"layer {l}: BLOCKED, no free row (slot or buffer) on any card, {len(pending)} experts pending, "
                                            f"full cards {','.join(f'c{c}={n_in(c)}/{phys[c]}' for c in range(C))}; the CPU is no Soll for them")
        if not waiting:
            return steps, transit, bufuse, f"layer {l}: BLOCKED, {len(pending)} experts pending and no blocker found"
        x, ys = max(waiting, key=lambda p: (heat[p[0]], -p[0]))
        y = min(ys, key=lambda e: (heat[e], e))
        cands = [f for f in spare if f != cur_c[y]]
        if not cands:
            return steps, transit, bufuse, f"layer {l}: BLOCKED, the only free rows are on card {cur_c[y]} of the blocker itself"
        f = min(cands, key=lambda c: (needs_buffer(c), abs(rank[c] - rk(tgt[y])), rank[c]))
        move(y, f, True)
    return steps, transit, bufuse, None


def plan_moves(ist_card, ist_row, soll_card, cap, card_order: Optional[Sequence[int]] = None, heat=None, layers: Optional[Sequence[int]] = None,
               buffer_rows: int = BUFFER_ROWS, unusable: Optional[Dict[Tuple[int, int], Set[int]]] = None) -> Plan:
    """Ordered move steps from the Ist to the Soll. ``ist_card`` / ``ist_row`` / ``soll_card`` are ``[L, E]`` (CPU = card -1, row -1), ``cap`` is ``[cards][layers]`` = K of the
    TARGET state (the card has K + ``buffer_rows`` physical rows per layer). ``heat`` (optional, ``[L, E]``) only orders the steps: downward moves coldest first, upward moves
    hottest first. Layers are independent."""
    ic = np.asarray(ist_card, dtype=np.int64)
    ir = np.asarray(ist_row, dtype=np.int64)
    sc = np.asarray(soll_card, dtype=np.int64)
    if not (ic.shape == ir.shape == sc.shape and ic.ndim == 2):
        raise ValueError("ist_card / ist_row / soll_card must share the shape [L, E]")
    L, E = ic.shape
    capa = _cap_array(cap, L)
    C = capa.shape[0]
    order = _order(card_order, C)
    rank = [0] * C
    for i, c in enumerate(order):
        rank[c] = i
    H = None if heat is None else np.asarray(heat, dtype=np.float64)
    plan = Plan(buffer_rows=int(buffer_rows))
    for l in (range(L) if layers is None else layers):
        un = {c: set(v) for (ll, c), v in (unusable or {}).items() if int(ll) == int(l)} if unusable else None
        st, tr, bu, why = _plan_layer(int(l), ic[l], ir[l], sc[l], [int(capa[c, l]) for c in range(C)], rank, None if H is None else H[l], int(buffer_rows), un)
        plan.steps.extend(st)
        plan.transit.extend(tr)
        plan.buf.extend(bu)
        if why is not None:
            plan.blocked[int(l)] = why
    return plan


# ---------------------------------------------------------------------------------------------------------------------------
# 3. loads, dependencies, schedule
# ---------------------------------------------------------------------------------------------------------------------------
def per_card_loads(steps: Sequence[Step]) -> Dict[int, List[Tuple[int, int, int]]]:
    """card -> [(layer, expert, row)] it must LOAD (source = the host form copy; each card loads over its own link, all cards in parallel). A step to the CPU loads nothing."""
    out: Dict[int, List[Tuple[int, int, int]]] = {}
    for s in steps:
        if s.to_card >= 0:
            out.setdefault(s.to_card, []).append((s.layer, s.expert, s.to_row))
    return out


def step_deps(steps: Sequence[Step]) -> List[Set[int]]:
    """For every step the earlier steps whose FLIP it must wait for: the step that vacated the row it writes, and the step that placed the expert it moves (an expert moved twice)."""
    freed_by: Dict[Tuple[int, int, int], int] = {}
    placed_by: Dict[Tuple[int, int], int] = {}
    deps: List[Set[int]] = []
    for i, s in enumerate(steps):
        d: Set[int] = set()
        if s.to_card >= 0:
            j = freed_by.get((s.layer, s.to_card, s.to_row))
            if j is not None:
                d.add(j)
        j = placed_by.get((s.layer, s.expert))
        if j is not None:
            d.add(j)
        deps.append(d)
        if s.from_card >= 0:
            freed_by[(s.layer, s.from_card, s.from_row)] = i
        placed_by[(s.layer, s.expert)] = i
    return deps


@dataclass
class Schedule:
    load_start: List[float]
    load_end: List[float]
    flip_t: List[float]
    flip_round: List[int]           # boundary index (flip_t / round_s)
    round_s: float
    deps: List[Set[int]]
    wait: List[str]                 # "" = the step started as soon as its card's link was free; else WHY it waited (named: buffer busy / row freed by step#i)


def _rate(link_gbps, c: int) -> float:
    if isinstance(link_gbps, dict):
        return float(link_gbps[c])
    if np.isscalar(link_gbps):
        return float(link_gbps)
    return float(link_gbps[c])


def schedule(steps: Sequence[Step], link_gbps, rec_bytes: int = REC_BYTES, round_s: float = ROUND_S, buf: Optional[Sequence[bool]] = None) -> Schedule:
    """Timing of the plan: each card's loads run sequentially over its own link (``link_gbps`` per card: scalar, list or dict), all cards in parallel; a load starts when the steps it
    depends on have FLIPPED; a flip happens at the first round boundary (multiples of ``round_s``) at or after its load's end (a step without a load flips at the first boundary at
    or after its dependencies')."""
    n = len(steps)
    deps = step_deps(steps)
    ls = [math.nan] * n
    le = [math.nan] * n
    ft = [math.nan] * n
    fr = [-1] * n
    wait = [""] * n
    link_free: Dict[int, float] = {}
    todo = list(range(n))
    k = 0
    stall = 0
    while todo:
        t = k * round_s
        progress = True
        while progress:
            progress = False
            rest = []
            for j in todo:
                d = deps[j]
                if any(math.isnan(ft[i]) or ft[i] > t + 1e-12 for i in d):
                    rest.append(j)
                    continue
                s = steps[j]
                if d:
                    dd = max(d, key=lambda i: (ft[i], i))
                    if ft[dd] > 0.0:
                        row_dep = s.to_card >= 0 and (steps[dd].layer, steps[dd].from_card, steps[dd].from_row) == (s.layer, s.to_card, s.to_row)
                        if row_dep and buf is not None and buf[j]:
                            wait[j] = f"L{s.layer} card {s.to_card} buffer busy until step#{dd} flipped (t={ft[dd]:.3f})"
                        elif row_dep:
                            wait[j] = f"L{s.layer} card {s.to_card} row {s.to_row} occupied until step#{dd} flipped (t={ft[dd]:.3f})"
                        else:
                            wait[j] = f"L{s.layer} expert {s.expert} not home until step#{dd} flipped (t={ft[dd]:.3f})"
                if s.to_card >= 0:
                    start = max(t, link_free.get(s.to_card, 0.0))
                    end = start + rec_bytes / (_rate(link_gbps, s.to_card) * 1e9)
                    link_free[s.to_card] = end
                else:
                    start = end = t
                b = max(k, int(math.ceil(end / round_s - 1e-9)))
                ls[j], le[j], ft[j], fr[j] = start, end, b * round_s, b
                progress = True
            todo = rest
        k += 1
        stall = stall + 1 if todo else 0
        if stall > 100000:
            raise RuntimeError("schedule does not progress (cyclic dependencies)")
    return Schedule(ls, le, ft, fr, round_s, deps, wait)


def flip_batches(sch: Schedule) -> List[List[int]]:
    """Step indices that flip together, per round boundary, in boundary order (empty boundaries left out)."""
    by: Dict[int, List[int]] = {}
    for i, b in enumerate(sch.flip_round):
        by.setdefault(b, []).append(i)
    return [by[b] for b in sorted(by)]


# ---------------------------------------------------------------------------------------------------------------------------
# 4. simulator
# ---------------------------------------------------------------------------------------------------------------------------
class InvariantError(AssertionError):
    pass


@dataclass
class SimResult:
    t_converged: float                  # seconds until Ist == Soll (the last flip)
    rounds: int                         # round boundaries until then
    n_steps: int
    n_transit: int
    loads_per_card: Dict[int, int]
    bytes_per_card: Dict[int, int]
    batch_sizes: List[int]              # flips per boundary
    n_events: int
    blocked: Dict[int, str]


def _fail(msg: str):
    raise InvariantError(msg)


def _full_check(hc: np.ndarray, hr: np.ndarray, occ: np.ndarray, phys: np.ndarray, ic0: np.ndarray, ir0: np.ndarray, sc: np.ndarray, where: str) -> None:
    L, E = hc.shape
    C, R = occ.shape[1], occ.shape[2]
    on = hc >= 0
    if (hc < -1).any() or (hc >= C).any():
        _fail(f"{where}: an expert has a home on a non-existent card")
    if (hr[on] < 0).any() or (hr[on] >= R).any():
        _fail(f"{where}: a card expert without a valid row")
    if (hr[~on] != -1).any():
        _fail(f"{where}: a CPU expert holds a row")
    li, ei = np.nonzero(on)
    c, r = hc[li, ei], hr[li, ei]
    if (occ[li, c, r] != ei).any():
        _fail(f"{where}: a row's occupant is not the expert that is homed there (two experts / lost expert)")
    if int((occ >= 0).sum()) != int(on.sum()):
        _fail(f"{where}: {(occ >= 0).sum()} occupied rows for {on.sum()} card experts (a row holds an expert that has no home there)")
    over = r >= phys[c, li]
    if over.any() and ((hc[li, ei][over] != ic0[li, ei][over]) | (hr[li, ei][over] != ir0[li, ei][over])).any():
        _fail(f"{where}: an expert sits on a row beyond the target rows (K + buffer) that is not its original (condemned) row")
    if ((hc == -1) & (ic0 != -1) & (sc != -1)).any():
        _fail(f"{where}: an expert is on the CPU although its Soll is a card (CPU used where the Soll has no CPU)")


def simulate(ist_card, ist_row, soll_card, cap, steps: Sequence[Step], link_gbps, rec_bytes: int = REC_BYTES, round_s: float = ROUND_S, full_every: int = 1,
             blocked: Optional[Dict[int, str]] = None, require_converged: bool = True, buffer_rows: int = BUFFER_ROWS, buf: Optional[Sequence[bool]] = None) -> SimResult:
    """Replay the plan with simulated load times and round boundaries; check the invariants after EVERY event (``full_every`` = how often the whole-state check runs, the per-event
    row / home / CPU checks always run). Raises :class:`InvariantError` on a violation, and (``require_converged``) when the end state is not the Soll."""
    ic0 = np.asarray(ist_card, dtype=np.int64)
    ir0 = np.asarray(ist_row, dtype=np.int64)
    sc = np.asarray(soll_card, dtype=np.int64)
    L, E = ic0.shape
    capa = _cap_array(cap, L)
    C = capa.shape[0]
    phys = capa + int(buffer_rows)                  # physical rows per (card, layer): K + the reserved buffer
    R = int(max(int(ir0.max()) + 1 if ir0.size else 1, int(phys.max()) if phys.size else 1, 1))
    hc, hr = ic0.copy(), ir0.copy()
    occ = np.full((L, C, R), -1, np.int64)
    li, ei = np.nonzero(hc >= 0)
    occ[li, hc[li, ei], hr[li, ei]] = ei
    reserved: Set[Tuple[int, int, int]] = set()
    sch = schedule(steps, link_gbps, rec_bytes, round_s, buf)
    n_res = np.zeros((L, C), np.int64)               # loads in flight per (layer, card): they hold a row each
    ev = []
    for j, s in enumerate(steps):
        if s.to_card >= 0:
            ev.append((sch.load_start[j], 1, j))
        ev.append((sch.flip_t[j], 0, j))
    ev.sort()
    flipped: Set[int] = set()
    started: Set[int] = set()
    _full_check(hc, hr, occ, phys, ic0, ir0, sc, "initial state")
    n_ev = 0
    for t, kind, j in ev:
        s = steps[j]
        where = f"t={t:.4f} step#{j} {tuple(s)} {'flip' if kind == 0 else 'load'}"
        for d in sch.deps[j]:
            if d not in flipped:
                _fail(f"{where}: its dependency step#{d} has not flipped yet")
        if kind == 1:                       # load start: the target row must be free and is reserved from here on
            if (int(hc[s.layer, s.expert]), int(hr[s.layer, s.expert])) != (s.from_card, s.from_row):
                _fail(f"{where}: the expert is not at the step's from-home (it is at {hc[s.layer, s.expert]}/{hr[s.layer, s.expert]})")
            if not 0 <= s.to_row < phys[s.to_card, s.layer]:
                _fail(f"{where}: target row {s.to_row} is beyond the card's rows K+buffer = {phys[s.to_card, s.layer]} (card {s.to_card})")
            key = (s.layer, s.to_card, s.to_row)
            if occ[s.layer, s.to_card, s.to_row] != -1:
                _fail(f"{where}: the target row is still occupied by expert {occ[s.layer, s.to_card, s.to_row]} (a row written before its occupant was re-homed)")
            if key in reserved:
                _fail(f"{where}: the target row is already reserved by another load")
            n_occ = int((occ[s.layer, s.to_card, : phys[s.to_card, s.layer]] >= 0).sum())
            if n_occ + n_res[s.layer, s.to_card] + 1 > phys[s.to_card, s.layer]:
                _fail(f"{where}: the buffer of card {s.to_card} layer {s.layer} is busy (occupied {n_occ} + in flight {n_res[s.layer, s.to_card]} + this load > K+buffer {phys[s.to_card, s.layer]})")
            n_res[s.layer, s.to_card] += 1
            reserved.add(key)
            started.add(j)
        else:                               # flip: the expert's home changes atomically, the old row is free
            if s.to_card >= 0 and j not in started:
                _fail(f"{where}: flip before the load started")
            if (int(hc[s.layer, s.expert]), int(hr[s.layer, s.expert])) != (s.from_card, s.from_row):
                _fail(f"{where}: the expert is not at the step's from-home at the flip")
            if s.to_card < 0 and sc[s.layer, s.expert] != -1:
                _fail(f"{where}: the CPU is used for an expert whose Soll is card {sc[s.layer, s.expert]}")
            if s.from_card >= 0:
                occ[s.layer, s.from_card, s.from_row] = -1
            if s.to_card >= 0:
                reserved.discard((s.layer, s.to_card, s.to_row))
                n_res[s.layer, s.to_card] -= 1
                occ[s.layer, s.to_card, s.to_row] = s.expert
            hc[s.layer, s.expert], hr[s.layer, s.expert] = s.to_card, s.to_row
            flipped.add(j)
        n_ev += 1
        if full_every and n_ev % full_every == 0:
            _full_check(hc, hr, occ, phys, ic0, ir0, sc, where)
    _full_check(hc, hr, occ, phys, ic0, ir0, sc, "end state")
    if reserved:
        _fail(f"end: {len(reserved)} rows still reserved")
    blk = dict(blocked or {})
    if require_converged and not blk:
        on = hc >= 0
        if (hc != sc).any():
            _fail(f"end: Ist != Soll for {int((hc != sc).sum())} experts")
        if on.any() and (hr[on] >= phys[hc[on], np.nonzero(on)[0]]).any():
            _fail("end: a row beyond the target rows is still occupied")
        if ((occ >= 0).sum(axis=2) > capa.T).any():
            _fail("end: a card holds more than K experts in a layer at rest (the buffer is not free again)")
    t_end = max(sch.flip_t) if steps else 0.0
    lc: Dict[int, int] = {}
    for s in steps:
        if s.to_card >= 0:
            lc[s.to_card] = lc.get(s.to_card, 0) + 1
    return SimResult(t_converged=float(t_end), rounds=int(max(sch.flip_round)) if steps else 0, n_steps=len(steps), n_transit=0, loads_per_card=lc,
                     bytes_per_card={c: n * rec_bytes for c, n in lc.items()}, batch_sizes=[len(b) for b in flip_batches(sch)], n_events=n_ev, blocked=blk)


def simulate_plan(ist_card, ist_row, soll_card, cap, plan: Plan, link_gbps, **kw) -> SimResult:
    """:func:`simulate` for a :class:`Plan` (carries the blocked layers and the transit count; a plan with blocked layers is checked for safety, not for convergence)."""
    kw.setdefault("buffer_rows", plan.buffer_rows)
    r = simulate(ist_card, ist_row, soll_card, cap, plan.steps, link_gbps, blocked=plan.blocked, buf=plan.buf, **kw)
    r.n_transit = plan.n_transit
    return r
