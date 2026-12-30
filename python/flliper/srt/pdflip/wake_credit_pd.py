# SPDX-License-Identifier: Apache-2.0
"""The credit of the P->D wake, computed with time (fnFL2 H34).

H14 (``wake_credit.py``) computes the first wake D->P as a fixed point: does the
order run through or does it end in the credit cycle (W109)? Nobody computed the
P->D wake -- and exactly there nvml2 is tight: in the P->D wake of fnFL2x141
D TP2 (3080, nvml2) waits 73/83/94 ms at ``weights_4`` and 472/427/455 ms at
``weights_6`` for VRAM credit (the three short P->D flips), in the 97k flip 125 ms
at ``weights_6``.

THE MECHANICS (from the code, ``weight_updater.py``, both legs at the same time, C9):

* Sleeper P, stage ``s`` on card ``p_card[s]``, runs the order SERIALLY:
  per own tag ``deposit(t) -> pause(t) -> credit.publish(t)``. ``deposit``
  pushes the bytes per D rank over a lane: to the OTHER card a BAR1 ring
  (4 x 3 MiB), which only drains when the collector (D rank) has granted ``t``
  and mapped it; to the co-located D rank a D2D staging (``PDFLIP-SEQ
  lane=cN``), which ends without a collector, but whose two largest buffers hold
  VRAM until the leg end. ``pause(t)`` frees the bytes during ``pause_ms``
  (driver-free rises meanwhile, the counter jumps at the end).
* Waker D, rank ``r`` on card ``d_card[r]``, runs THE SAME order (C9:
  the order applies to the collected leg pair). Before the credit for position
  ``k`` it waits for the collects up to ``k-3`` (``_wake_futs[-(n+1)]``, n=2),
  then ``VramCredit.wait_for``: since H11 the path (b) grants as soon as the
  card holds ``free - floor >= need``, i.e. ``free0 + freed(t) -
  consumed - staging(t) - floor >= need``. Then ``resume(t)``, then the
  collect in the background.
* A collector that comes late holds the sleeper's lane: the sleeper's pause
  for ``t`` -- and with it its whole chain -- waits for it.
  This is how credit waiting on nvml2 becomes flip time: x141 D TP2 ``weights_6`` got
  credit at +1221 ms, PP0 had begun ``weights_6`` at +1086 ms; its
  lane p1 (PP0->TP2) waited 161 ms and the chain of PP0, the critical
  path, arrived 88 ms later (deposit 203 instead of ~115 ms).

``simulate_pd`` plays this through in milliseconds (one tick per ms, no
parallelism except the measured one) and returns per D rank start, credit,
waiting, slack per tag and the leg end; ``plan_wake_credit_pd`` computes the
PLANNED form as a delta of the buffer rule onto a measured reference (x141 with
draft on P, x144 in the H25 form) and prints the dry-run lines
``WAKE-CREDIT (#H14) P->D card<N> ...``; ``best_order_pd`` searches among the
rearrangements of the bands of ONE source for the order with the shortest leg and
takes it only on a measurable gain (otherwise the given one stays byte for byte).

Pure (no torch, no NVML): launcher, front and tests compute it without CUDA.
"""

from __future__ import annotations

import ast
import datetime
import itertools
import math
import re
import statistics
from dataclasses import dataclass, field, replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from flliper.srt.name_compat import tolerant_compile
from flliper.srt.pdflip.wake_credit import MARKER, REFUSAL_CODE, tag_layers_by_stage

#: direction in each row, so that ``grep 'P->D'`` separates the new computation.
DIRECTION = "P->D"

#: ``FLLIPER_PDFLIP_WAKE_COLLECT_WORKERS`` (Default 2): credit for position k only,
#: once the collects up to k-1-n are done (weg2xsn110).
COLLECT_RUNAHEAD = 2
#: The on-card lane holds its two largest staging buffers until the leg ends
#: (``PDFLIP-SEQ persist ... reuse``; x141 TP2: 314 + 472 -> 472 + 472 MiB).
STAGING_DEPTH = 2
#: Collect threads per D rank: ``FLLIPER_PDFLIP_WAKE_COLLECT_WORKERS`` (2) plus
#: ``FLLIPER_PDFLIP_WAKE_COLLECT_SPARE`` (1). A collect occupies its thread until
#: all lanes of its tag are empty; a BAR1 lane only runs empty once its
#: Collect runs (x141 seq 3: PP0 weights_3 lane p0 waited 108 ms on TP1,
#: whose threads PP2s slow lane p5 and PP1s tags held).
COLLECT_WORKERS = 3
#: A LATER picker-up: its lane only runs empty from its collect onward, and
#: albeit within this fraction of their undisturbed duration -- ALONE (the other
#: Lanes of the same deposit are through: the copies do not share the source
#: more) half as long, SHARED (another lane runs at the same time) whole.
#: Measured: x141 seq 3 PP0 weights_6 Lane p1 alone 197-161 = 36 ms at
#: undisturbed 103; x145 seq 3 PP0 weights_2 p1 alone 144-84 = 60 at ~110,
#: weights_3 p1 shared (p0 waited itself 77 ms) 187-94 = 93 at ~105.
LATE_ALONE_FRACTION = 0.5
LATE_SHARED_FRACTION = 1.0
#: A lane is considered undisturbed if its own ``wait_ms`` is at most the
#: is (the ring credits of a timely collector cost 0-23 ms and
#: belong to the duration); otherwise its duration is derived from the rate of the SAME lane in the
#: estimated in the same flip (``total_ms`` per MiB, median of the undisturbed tags).
LANE_UNBLOCKED_WAIT_MS = 30
#: A reordered order is only taken if it lengthens the leg by at least
#: shortened by that much (model accuracy, see test against x141: +-10 ms).
MIN_GAIN_MS = 20.0
#: Hard upper limit of the clock (ms); after that the run counts as stalled.
HORIZON_MS = 30000


@dataclass(frozen=True)
class PDLane:
    """One lane of a tag: stage ``stage`` pushes ``mib`` to rank ``rank``.

    ``ms``: the undisturbed duration (collector in time). ``oncard``: D2D on
    the same card (ends without collector, holds staging); then
    ``collect_ms`` is the copy of the collector from staging."""

    stage: int
    rank: int
    tag: str
    mib: float
    ms: float
    oncard: bool = False
    collect_ms: float = 0.0


@dataclass(frozen=True)
class PDMetal:
    """What the reference boot measured on a D day (ms from the order row)."""

    begin_ms: float
    grant_ms: float
    waited_ms: float
    free_mib: Optional[float]


@dataclass(frozen=True)
class PDReference:
    """A measured wake P->D (P sleeps, D wakes), all from the boot's own
    rows (``pd_reference_from_logs``)."""

    source: str
    order: Tuple[str, ...]
    free: Mapping[int, float]
    p_card: Tuple[int, ...]
    d_floor: Tuple[float, ...]
    p_release: Tuple[Mapping[str, float], ...]
    p_pause_ms: Tuple[Mapping[str, float], ...]
    d_demand: Tuple[Mapping[str, float], ...]
    d_resume_ms: Tuple[Mapping[str, float], ...]
    lanes: Tuple[PDLane, ...]
    p_rows: Tuple[int, ...]
    d_rows: Tuple[int, ...]
    #: resident rows (buffer without scratch) per stage/rank, from the same
    #: ``MoE expert-offload active`` row; they determine what the exchange
    #: carries (``shared_rows``)
    p_resident: Tuple[int, ...] = ()
    d_resident: Tuple[int, ...] = ()
    #: undisturbed deposit duration per (stage, day): the measured ``deposit_ms``,
    #: if no lane waited for its picker, otherwise the longest
    #: undisturbed lane plus the stage's median surcharge
    p_deposit_ms: Tuple[Mapping[str, float], ...] = ()
    #: when the legs start (ms since order row): first tag row per stage/rank
    p_start_ms: Tuple[float, ...] = ()
    d_start_ms: Tuple[float, ...] = ()
    #: measured per (rank, tag); empty for a planned shape
    metal: Mapping[Tuple[int, str], PDMetal] = field(default_factory=dict)
    #: measured publication per (stage, tag), ms from order line
    metal_publish: Mapping[Tuple[int, str], float] = field(default_factory=dict)

    @property
    def d_card(self) -> Tuple[int, ...]:
        # Form A: D-rank r shares the card with P-stage r
        return tuple(self.p_card)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PDTag:
    """A D tag in the run: start (collect bound and predecessor fulfilled),
    credit, headroom at credit (``free - floor - need``)."""

    rank: int
    tag: str
    need_mib: float
    begin_ms: float
    grant_ms: Optional[float]
    headroom_mib: Optional[float]
    free_mib: Optional[float]

    @property
    def waited_ms(self) -> Optional[float]:
        return None if self.grant_ms is None else self.grant_ms - self.begin_ms


@dataclass(frozen=True)
class PDRun:
    complete: bool
    order: Tuple[str, ...]
    tags: Tuple[PDTag, ...]
    #: (stage, day) -> ms, to which the counter jumps (pause done)
    publish_ms: Mapping[Tuple[int, str], float]
    #: (stage, tag) -> ms, at which the pause begins (deposit done)
    pause_start_ms: Mapping[Tuple[int, str], float]
    #: Leg-End: last collect of a D-rank / last pause of a P-stage
    leg_ms: Optional[float]
    #: standing: per rank the day on which it stands, and what is missing
    stuck: Tuple[Tuple[int, str, float], ...] = ()

    def tag(self, rank: int, tag: str) -> PDTag:
        for t in self.tags:
            if t.rank == int(rank) and t.tag == tag:
                return t
        raise KeyError((rank, tag))

    def rank_tags(self, rank: int) -> List[PDTag]:
        return [t for t in self.tags if t.rank == int(rank)]

    def wait_sum(self, rank: int) -> float:
        return sum(float(t.waited_ms or 0.0) for t in self.rank_tags(rank) if t.need_mib > 0)

    def worst(self, rank: int) -> Optional[PDTag]:
        ts = [t for t in self.rank_tags(rank) if t.need_mib > 0 and t.grant_ms is not None]
        return max(ts, key=lambda t: (t.waited_ms or 0.0), default=None)

    def tightest(self, rank: int) -> Optional[PDTag]:
        ts = [t for t in self.rank_tags(rank) if t.need_mib > 0 and t.headroom_mib is not None]
        return min(ts, key=lambda t: t.headroom_mib, default=None)


def simulate_pd(ref: PDReference, order: Optional[Sequence[str]] = None, *,
                runahead: int = COLLECT_RUNAHEAD, depth: int = STAGING_DEPTH,
                workers: int = COLLECT_WORKERS,
                alone_fraction: float = LATE_ALONE_FRACTION,
                shared_fraction: float = LATE_SHARED_FRACTION,
                unbounded_cards: Sequence[int] = ()) -> PDRun:
    """The wake P->D on the millisecond clock.

    ``unbounded_cards``: cards whose credit is NEVER tight (``floor = -inf``)
    -- the comparison run that shows what the credit wait on this card
    costs the leg."""
    order = list(ref.order if order is None else order)
    n = len(order)
    n_st = len(ref.p_card)
    n_rk = len(ref.d_floor)
    d_card = ref.d_card
    free0 = {int(c): float(v) for c, v in ref.free.items()}
    unb = {int(c) for c in unbounded_cards}
    lanes_of: Dict[Tuple[int, str], List[PDLane]] = {}
    into: Dict[Tuple[int, str], List[PDLane]] = {}
    for ln in ref.lanes:
        lanes_of.setdefault((ln.stage, ln.tag), []).append(ln)
        into.setdefault((ln.rank, ln.tag), []).append(ln)

    # --- P state
    p_k = [0] * n_st
    p_phase: List[Optional[str]] = [None] * n_st
    p_dep0 = [0.0] * n_st
    p_pause0 = [0.0] * n_st
    released_done: Dict[int, float] = {c: 0.0 for c in free0}
    lane_done: Dict[Tuple[int, int, str], float] = {}
    dep_start: Dict[Tuple[int, str], float] = {}
    publish: Dict[Tuple[int, str], float] = {}
    pause_start: Dict[Tuple[int, str], float] = {}
    ring: Dict[int, List[float]] = {c: [] for c in free0}
    # --- D state
    d_k = [0] * n_rk
    d_phase = ["gate"] * n_rk
    # previous resume end; the D leg starts when its first tag line says so
    d_ready = [float(ref.d_start_ms[r]) if ref.d_start_ms else 0.0 for r in range(n_rk)]
    d_begin: Dict[Tuple[int, str], float] = {}
    d_grant: Dict[Tuple[int, str], float] = {}
    d_resume_end: Dict[Tuple[int, str], float] = {}
    d_head: Dict[Tuple[int, str], float] = {}
    d_free: Dict[Tuple[int, str], float] = {}
    collect_end: Dict[Tuple[int, str], float] = {}
    job_start: Dict[Tuple[int, str], float] = {}
    d_queue: List[List[str]] = [[] for _ in range(n_rk)]
    d_running: List[List[str]] = [[] for _ in range(n_rk)]
    consumed: Dict[int, float] = {c: 0.0 for c in free0}

    def rel(s: int, t: str) -> float:
        return float(ref.p_release[s].get(t, 0.0) or 0.0)

    def released(c: int, now: float) -> float:
        v = released_done.get(c, 0.0)
        for s in range(n_st):
            if ref.p_card[s] == c and p_phase[s] == "pause":
                t = order[p_k[s]]
                pz = float(ref.p_pause_ms[s].get(t, 0.0) or 0.0)
                frac = 1.0 if pz <= 0 else min(1.0, max(0.0, (now - p_pause0[s]) / pz))
                v += rel(s, t) * frac
        return v

    def staged(c: int) -> float:
        return sum(sorted(ring.get(c, []), reverse=True)[:depth])

    def phys(c: int, now: float) -> float:
        return free0[c] + released(c, now) - consumed[c] - staged(c)

    def try_collect(r: int, t: str) -> None:
        if (r, t) in collect_end or (r, t) not in job_start:
            return
        js = job_start[(r, t)]
        ends = [js]
        for ln in into.get((r, t), []):
            key = (ln.stage, r, t)
            if ln.oncard:
                if (ln.stage, t) not in dep_start:
                    return
                ends.append(max(dep_start[(ln.stage, t)] + ln.ms, js) + ln.collect_ms)
            else:
                if key not in lane_done:
                    return
                ends.append(lane_done[key])
        collect_end[(r, t)] = max(ends)

    now = 0.0
    last_change = 0.0
    while True:
        changed = True
        while changed:
            changed = False
            # ---------------- P stages
            for s in range(n_st):
                while p_k[s] < n:
                    t = order[p_k[s]]
                    lanes = lanes_of.get((s, t), [])
                    if p_phase[s] is None:
                        if not lanes and rel(s, t) <= 0.0:
                            p_k[s] += 1
                            changed = True
                            continue
                        if ref.p_start_ms and now + 1e-9 < float(ref.p_start_ms[s]):
                            break
                        p_phase[s] = "dep"
                        p_dep0[s] = now
                        dep_start[(s, t)] = now
                        c = ref.p_card[s]
                        for ln in lanes:
                            if ln.oncard and ln.mib > 0:
                                ring.setdefault(c, []).append(float(ln.mib))
                        changed = True
                    if p_phase[s] == "dep":
                        done = True
                        for ln in lanes:
                            key = (s, ln.rank, t)
                            if key in lane_done:
                                continue
                            if ln.oncard:
                                end = p_dep0[s] + ln.ms
                            else:
                                if (ln.rank, t) not in job_start:
                                    done = False
                                    continue
                                j = job_start[(ln.rank, t)]
                                f = alone_fraction
                                for o in lanes:
                                    if o is ln or o.oncard or (o.rank, t) not in job_start:
                                        continue
                                    jo = job_start[(o.rank, t)]
                                    eo = lane_done.get((s, o.rank, t),
                                                       max(p_dep0[s] + o.ms, jo + o.ms))
                                    if jo <= j < eo:
                                        f = shared_fraction
                                        break
                                end = max(p_dep0[s] + ln.ms, j + f * ln.ms)
                            if now + 1e-9 >= end:
                                lane_done[key] = end
                                changed = True
                            else:
                                done = False
                        dep = (float(ref.p_deposit_ms[s].get(t, 0.0) or 0.0)
                               if ref.p_deposit_ms else 0.0)
                        if not done or now + 1e-9 < p_dep0[s] + dep:
                            break
                        p_phase[s] = "pause"
                        p_pause0[s] = now
                        pause_start[(s, t)] = now
                        changed = True
                    if p_phase[s] == "pause":
                        pz = float(ref.p_pause_ms[s].get(t, 0.0) or 0.0)
                        if now + 1e-9 < p_pause0[s] + pz:
                            break
                        released_done[ref.p_card[s]] = released_done.get(ref.p_card[s], 0.0) + rel(s, t)
                        publish[(s, t)] = p_pause0[s] + pz
                        p_phase[s] = None
                        p_k[s] += 1
                        changed = True
                if p_k[s] >= n and ring.get(ref.p_card[s]):
                    # H92d: the sleeper's leg is complete -> its leg-end drain
                    # (_pdflip_xchg_drain_outstanding -> release_stage_buffers)
                    # hands the on-card stagings back (fnFL2h91bb1: 2 x 617 MiB
                    # c2, 3 ms after leg_complete), and since H111d the waker's
                    # credit wait polls through exactly that transient instead
                    # of refusing. Held to the end of the simulation, the ring
                    # made the planner see a stall the metal never had once free
                    # was measured honestly (bb2/bb3 flip weights_8 on nvml2
                    # after 187-280 ms of wait, credit at PP2's leg end).
                    ring[ref.p_card[s]] = []
                    changed = True
            # ---------------- D ranks
            for r in range(n_rk):
                c = d_card[r]
                while d_k[r] < n:
                    t = order[d_k[r]]
                    if d_phase[r] == "gate":
                        if now + 1e-9 < d_ready[r]:
                            break
                        k = d_k[r]
                        if k - 1 - runahead >= 0:
                            gate_tag = order[k - 1 - runahead]
                            try_collect(r, gate_tag)
                            ce = collect_end.get((r, gate_tag))
                            if ce is None or now + 1e-9 < ce:
                                break
                        d_begin[(r, t)] = now
                        d_phase[r] = "credit"
                        changed = True
                    if d_phase[r] == "credit":
                        need = float(ref.d_demand[r].get(t, 0.0) or 0.0)
                        if need > 0.0:
                            floor = -math.inf if c in unb else float(ref.d_floor[r])
                            avail = phys(c, now) - floor
                            if avail + 1e-9 < need:
                                break
                            d_head[(r, t)] = avail - need
                            d_free[(r, t)] = phys(c, now)
                            consumed[c] += need
                        d_grant[(r, t)] = now
                        rs = float(ref.d_resume_ms[r].get(t, 1.0) or 1.0) if need > 0 else 1.0
                        d_resume_end[(r, t)] = now + rs
                        d_ready[r] = now + rs
                        d_queue[r].append(t)
                        d_phase[r] = "gate"
                        d_k[r] += 1
                        changed = True
                        continue
            for r in range(n_rk):
                for t in order:
                    try_collect(r, t)
                # collect threads: FIFO in submission order, a thread is free
                # once its tag's collect has ended
                d_running[r] = [t for t in d_running[r]
                                if (r, t) not in collect_end or collect_end[(r, t)] > now + 1e-9]
                while (d_queue[r] and len(d_running[r]) < max(1, int(workers))
                       and d_resume_end[(r, d_queue[r][0])] <= now + 1e-9):
                    t = d_queue[r].pop(0)
                    job_start[(r, t)] = now
                    d_running[r].append(t)
                    try_collect(r, t)
                    changed = True
            if changed:
                last_change = now
        p_done = all(p_k[s] >= n for s in range(n_st))
        d_done = all(d_k[r] >= n for r in range(n_rk)) and all(
            (r, t) in collect_end for r in range(n_rk) for t in order)
        if p_done and d_done:
            break
        if now - last_change > 5000 or now > HORIZON_MS:
            break
        now += 1.0
    complete = all(p_k[s] >= n for s in range(n_st)) and all(d_k[r] >= n for r in range(n_rk))
    tags: List[PDTag] = []
    for r in range(n_rk):
        for t in order:
            if (r, t) not in d_begin:
                continue
            tags.append(PDTag(rank=r, tag=t, need_mib=float(ref.d_demand[r].get(t, 0.0) or 0.0),
                              begin_ms=d_begin[(r, t)], grant_ms=d_grant.get((r, t)),
                              headroom_mib=d_head.get((r, t)), free_mib=d_free.get((r, t))))
    stuck = []
    if not complete:
        for r in range(n_rk):
            # only a rank standing at its credit gate is SHORT; the others
            # wait on a collect of a rank that is
            if d_k[r] < n and d_phase[r] == "credit":
                t = order[d_k[r]]
                need = float(ref.d_demand[r].get(t, 0.0) or 0.0)
                c = d_card[r]
                short = need - (phys(c, now) - float(ref.d_floor[r]))
                if short > 0:
                    stuck.append((r, t, short))
    leg = None
    if complete:
        leg = max([collect_end.get((r, t), 0.0) for r in range(n_rk) for t in order]
                  + list(publish.values()) + [0.0])
    return PDRun(complete=complete, order=tuple(order), tags=tuple(tags), publish_ms=dict(publish),
                 pause_start_ms=dict(pause_start), leg_ms=leg, stuck=tuple(stuck))


def credit_cost_ms(ref: PDReference, card: int, order: Optional[Sequence[str]] = None) -> Optional[float]:
    """What waiting for credit on ``card`` costs the leg: leg with credit minus
    leg with unlimited credit on this card (same order)."""
    a = simulate_pd(ref, order)
    b = simulate_pd(ref, order, unbounded_cards=(card,))
    if a.leg_ms is None or b.leg_ms is None:
        return None
    return a.leg_ms - b.leg_ms


# ---------------------------------------------------------------------------
# Ordnung
# ---------------------------------------------------------------------------


def _stage_bands(ref: PDReference, order: Sequence[str], stage: int) -> List[int]:
    """Positions of the order at which ONLY stage ``stage`` releases bytes (a
    band shared by two stages -- x141 ``weights_13`` on PP1 and PP2 --,
    stays in place: shifting it would shift the chain of the other stage too)."""
    out = []
    for i, t in enumerate(order):
        if t == "weights" or float(ref.p_release[stage].get(t, 0.0) or 0.0) <= 0.0:
            continue
        if any(float(ref.p_release[s].get(t, 0.0) or 0.0) > 0.0
               for s in range(len(ref.p_card)) if s != stage):
            continue
        out.append(i)
    return out


def candidate_orders_pd(ref: PDReference, order: Sequence[str], stage: int) -> List[List[str]]:
    """The rearrangements of ONE source: its own bands swap the slots
    they occupy in the given order (all permutations), and one
    band moves to each other position; all other tags keep their
    order, ``weights`` closes the sleep and stays at the back."""
    order = list(order)
    pos = _stage_bands(ref, order, stage)
    out: List[List[str]] = []
    seen = {tuple(order)}
    bands = [order[i] for i in pos]
    if len(bands) <= 6:
        for perm in itertools.permutations(bands):
            cand = list(order)
            for i, t in zip(pos, perm):
                cand[i] = t
            if tuple(cand) not in seen:
                seen.add(tuple(cand))
                out.append(cand)
    tail = [t for t in order if t == "weights"]
    body = [t for t in order if t != "weights"]
    for b in bands:
        rest = [t for t in body if t != b]
        for j in range(len(rest) + 1):
            cand = rest[:j] + [b] + rest[j:] + tail
            if tuple(cand) not in seen:
                seen.add(tuple(cand))
                out.append(cand)
    return out


def _moved(a: Sequence[str], b: Sequence[str]) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def best_order_pd(ref: PDReference, order: Optional[Sequence[str]] = None, *,
                  card: Optional[int] = None, min_gain_ms: float = MIN_GAIN_MS,
                  also: Sequence[PDReference] = ()) -> Tuple[List[str], PDRun, PDRun, str]:
    """An order whose leg costs less credit on the tightest card.

    Returns ``(ordnung, lauf_neu, lauf_gegeben, warum)`` (runs on ``ref``).
    This is searched ONLY if the credit wait on ``card`` (default: the card
    with the largest wait) extends the leg of the given order by at least
    ``min_gain_ms`` -- the switch is meant to take away credit wait,
    not reinvent the model pipeline. Among the switches of the source on
    this card (``candidate_orders_pd``) the shortest leg wins; a
    gain counts at most as much as the credit costs the given order
    (the rest would be model pipeline, not credit), and among candidates
    within ``min_gain_ms / 2`` of the best it takes the one that changes the fewest
    slots.

    ``also``: further references of the SAME form (e.g. the 97k flip next to the
    short one): a candidate that extends the leg there by more than ``min_gain_ms / 4``
    or does not run through falls -- an order applies to every
    flip, the front does not know the flip type.

    The given order stays if it does not run through (lack of credit
    does not change any order), if the credit costs nothing, or if the
    counted gain is below ``min_gain_ms``."""
    order = list(ref.order if order is None else order)
    base = simulate_pd(ref, order)
    if not base.complete or base.leg_ms is None:
        return order, base, base, "timed order: the given order does not complete (credit shortage) -- kept"
    if card is None:
        waits = {ref.d_card[r]: base.wait_sum(r) for r in range(len(ref.d_floor))}
        card = max(waits, key=lambda c: waits[c])
    free_run = simulate_pd(ref, order, unbounded_cards=(card,))
    cost = base.leg_ms - (free_run.leg_ms if free_run.leg_ms is not None else base.leg_ms)
    stage = list(ref.p_card).index(int(card))
    if cost < float(min_gain_ms):
        return order, base, base, (
            "timed order: credit on card %d costs the given order's leg %.0f ms (< %.0f) -- "
            "given order kept" % (card, cost, min_gain_ms))
    others = []
    for o in also:
        ob = simulate_pd(o, order)
        others.append((o, ob.leg_ms if ob.complete else None))
    runs: List[Tuple[float, int, List[str], PDRun]] = []
    vetoed = 0
    for cand in candidate_orders_pd(ref, order, stage):
        run = simulate_pd(ref, cand)
        if not run.complete or run.leg_ms is None:
            continue
        bad = False
        for o, leg0 in others:
            if leg0 is None:
                continue
            orun = simulate_pd(o, cand)
            if not orun.complete or orun.leg_ms is None or orun.leg_ms > leg0 + float(min_gain_ms) / 4.0:
                bad = True
                break
        if bad:
            vetoed += 1
            continue
        runs.append((run.leg_ms, _moved(order, cand), cand, run))
    veto_txt = (", %d candidate(s) vetoed by %d other reference(s)" % (vetoed, len(others))
                if others else "")
    if not runs:
        return order, base, base, (
            "timed order: no rearrangement of stage %d completes%s -- given order kept" % (stage, veto_txt))
    best_leg = min(x[0] for x in runs)
    near = [x for x in runs if x[0] <= best_leg + float(min_gain_ms) / 2.0]
    leg, _mv, best, best_run = min(near, key=lambda x: (x[1], x[0]))
    gain = min(base.leg_ms - leg, cost)
    if gain < float(min_gain_ms):
        return order, base, base, (
            "timed order: no rearrangement of stage %d's own bands (card %d) takes >= %.0f ms of "
            "the %.0f ms credit cost off the leg (best %.0f ms%s) -- given order kept"
            % (stage, card, min_gain_ms, cost, base.leg_ms - best_leg, veto_txt))
    return best, best_run, base, (
        "timed order: stage %d's own bands (card %d) rearranged, credit cost %.0f ms, leg %.0f -> "
        "%.0f ms (-%.0f ms, counted -%.0f%s)" % (stage, card, cost, base.leg_ms, leg,
                                                 base.leg_ms - leg, gain, veto_txt))


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def card_lines_pd(ref: PDReference, run: PDRun, *, label: str) -> List[str]:
    """Per card: free/floor, when P releases, which D tag claims when, tightest
    headroom, waiting (sum, largest) and what it costs the leg."""
    out: List[str] = []
    for r, c in enumerate(ref.d_card):
        s = list(ref.p_card).index(c)
        rel_total = sum(float(v) for v in ref.p_release[s].values())
        need_total = sum(float(v) for v in ref.d_demand[r].values())
        pubs = sorted((ms, t) for (st, t), ms in run.publish_ms.items() if st == s)
        pub_txt = ", ".join("%s %.0f@%.0f" % (t, float(ref.p_release[s].get(t, 0.0)), ms)
                            for ms, t in pubs)
        head = "%s %s %s card%d D TP%d/P PP%d: free %.0f - floor %.0f + freigegeben %.0f - verbraucht %.0f" % (
            MARKER, DIRECTION, label, c, r, s, float(ref.free[c]), float(ref.d_floor[r]),
            rel_total, need_total)
        tight = run.tightest(r)
        worst = run.worst(r)
        if run.complete:
            txt = head + " -> FERTIG"
            if tight is not None:
                txt += ", tightest headroom %.0f MiB at %s (@%.0f ms)" % (
                    tight.headroom_mib, tight.tag, tight.grant_ms)
            txt += ", Kreditwarten %.0f ms" % run.wait_sum(r)
            if worst is not None and (worst.waited_ms or 0) > 0:
                txt += " (groesstes %.0f ms bei %s: Beginn %.0f, Kredit %.0f)" % (
                    worst.waited_ms, worst.tag, worst.begin_ms, worst.grant_ms)
            cost = credit_cost_ms(ref, c, run.order)
            if cost is not None:
                txt += ", costs the leg %.0f ms" % cost
        else:
            st = [x for x in run.stuck if x[0] == r]
            if st:
                txt = head + " -> STEHT at %s: FEHLT %.0f MiB (Kredit kommt nicht mehr)" % (
                    st[0][1], st[0][2])
            else:
                txt = head + " -> done, but waiting for a standing card"
        txt += "; P-Freigaben (MiB@ms) " + (pub_txt or "-")
        out.append(txt)
    return out


def verdict_lines_pd(ref: PDReference, *, label: str, apply: bool,
                     also: Sequence[PDReference] = ()) -> Tuple[List[str], Optional[str], List[str]]:
    """``(zeilen, verweigerung_oder_None, empfohlene_ordnung)`` for the guard P->D.

    The recommendation (``best_order_pd``) is ALWAYS computed and printed;
    ``apply`` only says whether the front drives it
    (``FLLIPER_PDFLIP_ENABLE_PD_TIMED_ORDER``). The card rows apply to the
    order that the front actually drives."""
    chosen, run_new, base, why = best_order_pd(ref, also=also)
    run = run_new if apply else base
    lines = ["%s %s %s: given order %s -- Leg %s; %s; %s" % (
        MARKER, DIRECTION, label, list(ref.order),
        "%.0f ms" % base.leg_ms if base.leg_ms is not None else "STEHT", why,
        ("Front drives the recommendation (FLLIPER_PDFLIP_ENABLE_PD_TIMED_ORDER=1)" if apply
         else "Front drives the given one (FLLIPER_PDFLIP_ENABLE_PD_TIMED_ORDER=0)"))]
    if list(chosen) != list(ref.order):
        lines.append("%s %s %s: recommended order %s -- leg %.0f ms" % (
            MARKER, DIRECTION, label, list(chosen), run_new.leg_ms))
    lines += card_lines_pd(ref, run, label=label)
    for o in also:
        for tag, order in (("gegeben", list(ref.order)), ("empfohlen", list(chosen))):
            if tag == "empfohlen" and list(chosen) == list(ref.order):
                continue
            r2 = simulate_pd(o, order)
            costs = []
            for r, c in enumerate(o.d_card):
                cc = credit_cost_ms(o, c, order) if r2.wait_sum(r) > 0 else 0.0
                # H92d: the first P->D wake is the tighter one on the 3080s
                # (P's allocator rest is larger there) -- its free and its
                # tightest air are printed, not only its wait.
                t2 = r2.tightest(r)
                costs.append("card%d %.0f ms (Leg +%s; free %.0f, tightest headroom %s)" % (
                    c, r2.wait_sum(r), "?" if cc is None else "%.0f" % cc, float(o.free[c]),
                    "-" if t2 is None else "%.0f MiB bei %s" % (t2.headroom_mib, t2.tag)))
            leg_txt = ("%.0f ms" % r2.leg_ms if r2.leg_ms is not None else "STEHT (%s)" % (
                "; ".join("D TP%d bei %s FEHLT %.0f MiB" % x for x in r2.stuck) or "Zyklus"))
            lines.append("%s %s %s: Vergleichsflip %s, Ordnung %s -- Leg %s, Kreditwarten je Karte %s" % (
                MARKER, DIRECTION, label, o.source, tag, leg_txt, ", ".join(costs)))
    if run.complete:
        return lines, None, list(chosen)
    detail = (" | ".join("D TP%d steht bei %s, FEHLT %.0f MiB" % x for x in run.stuck)
              or "no rank tight -- the legs wait on each other in a circle")
    refusal = (
        "%s: %s %s -- the wake P->D ends deterministically in credit shortage: %s. The "
        "Card holds after all pauses of its P stage (minus staging ring and "
        "corridor floor) the D tags not; no order changes a sum. "
        "Lower D-residency on this card or lower P-residency there."
        % (REFUSAL_CODE, DIRECTION, label, detail))
    return lines, refusal, list(chosen)


@dataclass(frozen=True)
class WakeCreditPlanPD:
    """What the launcher prints, whether it refuses, and what the front gets:
    ``front_plan`` ``{"P->D": <fixed-point table>, "P->D-order": {"given",
    "timed"}}`` (``None``, if the guard did not apply)."""

    lines: Tuple[str, ...]
    refusal: Optional[str]
    front_plan: Optional[Dict[str, object]] = None


def plan_wake_credit_pd(*, model: str, p_split: Sequence[int], chunk_layers: int,
                        n_layers: int, p_card: Sequence[int], d_ratio: str, draft_on_p: bool,
                        p_rows: Sequence[int], d_rows: Sequence[int], slot_mib: float,
                        label: str, apply: bool,
                        p_resident: Optional[Sequence[int]] = None,
                        d_resident: Optional[Sequence[int]] = None,
                        references: Optional[Mapping[str, Mapping[str, object]]] = None,
                        form_keys: Optional[Mapping[str, Mapping[str, object]]] = None,
                        dense_repack: Optional[bool] = None,
                        d_seats: Optional[int] = None,
                        free0_records: Optional[Sequence[Mapping[str, object]]] = None,
                        free0_builtin: Optional[Sequence[Mapping[str, object]]] = None,
                        recut_geometry: Optional[Mapping[str, object]] = None,
                        kv_first_mib: Optional[Sequence[float]] = None,
                        kv_cut_shares: Optional[Sequence[float]] = None,
                        ) -> WakeCreditPlanPD:
    """The planner guard P->D: the wake of the PLANNED form against the measured
    reference of the same form (draft on P: fnFL2x141, H25: fnFL2x144), delta =
    buffer rule. ``p_rows``/``d_rows``: buffer rows per stage/rank (H8);
    ``p_resident``/``d_resident``: their resident rows (without scratch), from
    which the lane bytes follow (``shared_rows``); ``slot_mib``: MiB per row
    and layer. ``dense_repack`` (H50): the tree state H39 of the groups
    (FLLIPER_PDFLIP_DENSE_REPACK_OUTSIDE_POOL); it also selects the reference, because
    D demand and P release of the same form differ by the dead tag pool
    blocks (x144 vs x158: D TP0 20720 vs 16366 MiB). ``None`` =
    the state before H39 (the references that existed before H50).

    H92d: ``free`` at flip start comes from the most recent MEASUREMENT of the
    same form and the same D seat count ``d_seats`` (:func:`resolve_free0`: sidecar
    ``free0_records`` before built-in ``free0_builtin`` =
    ``wake_credit_pd_refs.FREE0_RECORDS`` at the same point in time), per
    flip position -- ``/1`` for the main computation, ``/0`` for the
    comparison flip. The header line names origin, boot and point in time; without
    a measurement (or without ``d_seats``), free stays the time reference and the line
    says UNMEASURED."""
    import os

    from flliper.srt.pdflip import wake_credit_pd_refs as _refs

    refs = dict(references if references is not None else _refs.REFERENCES)
    keys = dict(form_keys if form_keys is not None else _refs.FORM_KEYS)
    want_repack = bool(dense_repack) if dense_repack is not None else False
    boot = "fnFL2x141" if draft_on_p else "fnFL2x144"
    for name in sorted(keys):
        k = keys[name]
        if (bool(k.get("draft_on_p")) == bool(draft_on_p)
                and bool(k.get("dense_repack", False)) == want_repack):
            boot = name
            break
    have = {
        "model": os.path.basename(os.path.normpath(str(model))),
        "p_split": tuple(int(x) for x in p_split),
        "chunk_layers": int(chunk_layers),
        "p_card": tuple(int(x) for x in p_card),
        "d_ratio": ",".join("%g" % float(x) for x in str(d_ratio).split(",") if x.strip()),
        "draft_on_p": bool(draft_on_p),
        "dense_repack": want_repack,
    }
    key = dict(keys.get(boot) or {})
    # H87: the reference's model by memory footprint, not by name.
    from flliper.srt.pdflip.wake_credit import _model_same_footprint
    _model_note = _model_same_footprint(model, key, have)
    diff = [k for k in key if key[k] != have.get(k)]
    main, first = refs.get(boot + "/1"), refs.get(boot + "/0")
    recut_from = None
    if key and main is not None and diff == ["p_split"]:
        # ONLY the cut deviates -> convert reference; without geometry
        # (layer types, Dense, Mamba, KV per layer) VERWEIGERT the guard with names.
        from flliper.srt.planner import p_card_chunk as _pc

        try:
            geo = dict(recut_geometry or {})
            miss = [k for k in ("layer_kinds", "dense_mib_per_layer", "mamba_mib_per_linear_layer",
                                "kv_mib_per_attn_layer") if geo.get(k) is None]
            if miss:
                raise ValueError(
                    "%s: %s %s %s -- Cut %s: the geometry for the recut is missing (%s)"
                    % (_pc.RECUT_REFUSAL_CODE, MARKER, DIRECTION, label, _pc.split_text(p_split),
                       ", ".join(miss)))
            _pc.recut_check(key["p_split"], p_split, geo["layer_kinds"],  # type: ignore[arg-type]
                            "%s %s" % (MARKER, DIRECTION))
        except ValueError as exc:
            return WakeCreditPlanPD(lines=("%s %s %s %s" % (MARKER, DIRECTION, label, exc),),
                                    refusal=str(exc))
        recut_from = tuple(int(x) for x in key["p_split"])  # type: ignore[union-attr]
        diff = []
    if not key or diff or main is None:
        return WakeCreditPlanPD(lines=(
            "%s %s %s ENTFAELLT: die Referenz %s gilt fuer %s, diese Form hat %s -- eine "
            "foreign geometry is no delta of the buffer rule"
            % (MARKER, DIRECTION, label, boot, {k: key.get(k) for k in diff} or "-",
               {k: have.get(k) for k in diff} or "-"),), refusal=None)
    kw = dict(p_rows=p_rows, d_rows=d_rows, slot_mib=slot_mib, p_split=p_split,
              chunk_layers=chunk_layers, n_layers=n_layers, p_resident=p_resident,
              d_resident=d_resident)
    builtin = list(free0_builtin if free0_builtin is not None else _refs.FREE0_RECORDS)
    fz = {f: resolve_free0(boot, d_seats, f, builtin=builtin, records=list(free0_records or ()),
                           model=str(model), form_model=key.get("model"))
          for f in (1, 0)}
    if recut_from is None:
        ref = planned_reference_pd(reference_from_dict(main), free0=fz[1][0], **kw)
        also = ([planned_reference_pd(reference_from_dict(first), free0=fz[0][0], **kw)]
                if first is not None else [])
    else:
        def _recut(d, f0):
            r0 = reference_from_dict(d)
            base_free = dict((f0 or {}).get("free") or r0.free)
            base_rows = [int(x) for x in ((f0 or {}).get("p_rows") or r0.p_rows)]
            shift = recut_free_shift_mib(recut_from, p_split, base_rows, slot_mib=slot_mib,
                                         geometry=recut_geometry or {})
            free = {int(k): float(v) for k, v in base_free.items()}
            for s, c in enumerate(r0.p_card):
                free[int(c)] -= shift[s]
            rc = recut_reference_pd(r0, p_split, ref_split=recut_from,
                                    chunk_layers=chunk_layers, n_layers=n_layers)
            return planned_reference_pd(rc, free0={"free": free, "p_rows": base_rows}, **kw)

        ref = _recut(main, fz[1][0])
        also = [_recut(first, fz[0][0])] if first is not None else []
    head = (
        "%s %s %s: Wake P->D (P sleeps, D wakes, both legs at once) against the reference %s "
        "(measured: free %s, P-rows %s, D-rows %s), delta = buffer rule (rows x layer x "
        "%.3f MiB): P-rows %s, D-rows %s; clock 1 ms, credit like VramCredit.wait_for way (b) "
        "(free - floor >= need, Staging-Ring %d), Collect-Vorlauf %d, %d Collect-Threads je Rang"
        % (MARKER, DIRECTION, label, boot + "/1", dict(reference_from_dict(main).free),
           list(main["p_rows"]), list(main["d_rows"]), float(slot_mib),  # type: ignore[index]
           list(p_rows), list(d_rows), STAGING_DEPTH, COLLECT_RUNAHEAD, COLLECT_WORKERS))
    if _model_note:
        head += "; " + _model_note
    if d_seats is not None:
        head += "; H92d " + fz[1][2] + (("; Vergleichsflip " + fz[0][2]) if also else "")
    lines, refusal, chosen = verdict_lines_pd(ref, label=label, apply=apply, also=also)
    if recut_from is not None:
        head += "; #242r reference converted %s -> %s" % (
            ",".join(str(x) for x in recut_from), ",".join(str(int(x)) for x in p_split))
        lines = list(lines) + [recut_credit_line_pd(recut_from, p_split, ref, simulate_pd(ref),
                                                    refusal, label)]
    front: Dict[str, object] = {DIRECTION: untimed_table_pd(ref)}
    if d_seats is not None:
        # H92d: the front measures free0 of this form at its first two wakes
        # P->D and writes it into the sidecar -- the next boot computes with it.
        front[DIRECTION + "-free0"] = {
            "form_key": boot, "d_seats": int(d_seats), "p_rows": [int(x) for x in p_rows],
            "model": os.path.basename(os.path.normpath(str(model)))}
    if list(chosen) != list(ref.order):
        front[DIRECTION + "-order"] = {"given": list(ref.order), "timed": list(chosen)}
    if kv_first_mib is not None:
        # S3h2: under the KV token cut the KV bytes sit on other cards
        # than in the Form A reference -- the KV-first verdict per rank, and
        # the legs of every later wake with the EARLY pools already mapped.
        fc = kv_first_forecast(ref, kv_first_mib, cut_shares=kv_cut_shares)
        lines = list(lines) + kv_first_lines(fc, label=label)
        adj = kv_first_adjusted_reference(ref, fc)
        if adj is not ref:
            lines.append(kv_first_legs_line(ref, adj, label=label))
        front[DIRECTION + "-kv-first"] = [dict(x) for x in fc]
    return WakeCreditPlanPD(lines=(head,) + tuple(lines), refusal=refusal, front_plan=front)


# ---------------------------------------------------------------------------
# S3h2: KV-first under the token cut
# ---------------------------------------------------------------------------

#: The line the forecast prints, one per D rank, and its record (JSON after
#: the marker) that :func:`kv_first_check` reads back.
KV_FIRST_MARKER = "KV-FIRST (#239 S3h2)"
#: ``_pdflip_wake_kv_first_ok`` (weight_updater): the resume margin and the legs'
#: reserve (FLLIPER_PDFLIP_WAKE_KV_LEG_RESERVE_MIB, default 4352).
KV_FIRST_MARGIN_MIB = 256.0
KV_FIRST_LEG_RESERVE_MIB = 4352.0
#: The runtime's line, one per D rank and wake.
KV_FIRST_RUNTIME_RE = re.compile(
    r"\bTP(\d+)\].*?PDFLIP-WAKE-KV-FIRST (EARLY|LATE) free=(\d+) MiB floor=(\d+) MiB "
    r"need=(\d+) MiB")


def kv_first_forecast(ref: PDReference, kv_mib: Sequence[float], *,
                      cut_shares: Optional[Sequence[float]] = None,
                      margin_mib: float = KV_FIRST_MARGIN_MIB,
                      reserve_mib: Optional[float] = None) -> List[Dict[str, object]]:
    """The runtime rule (``weight_updater._pdflip_wake_kv_first_ok``) per D rank:

    * the first wake of a rank has no leg record -> LATE (the old order);
    * a later wake: EARLY iff ``free - floor - 256 >= kv`` AND ``legs' tightest
      free last wake - kv >= floor + 256 + reserve``.

    ``free`` = the planned flip-start free of the rank's card, ``floor`` =
    ``ref.d_floor[r]``, ``kv`` = the rank's kv_cache tag as the plan books it
    (KV pool from the SOLVED cut + mamba state pool), the legs' tightest free =
    the least free the simulated legs leave that rank at a grant."""
    if reserve_mib is None:
        import os

        try:
            reserve_mib = float(os.environ.get("FLLIPER_PDFLIP_WAKE_KV_LEG_RESERVE_MIB", "4352"))
        except ValueError:
            reserve_mib = KV_FIRST_LEG_RESERVE_MIB
    run = simulate_pd(ref)
    out: List[Dict[str, object]] = []
    for r, kv in enumerate(kv_mib):
        card = int(ref.d_card[r])
        free = float(ref.free[card])
        floor = float(ref.d_floor[r])
        frees = [float(t.free_mib) for t in run.rank_tags(r)
                 if t.need_mib > 0 and t.free_mib is not None]
        legmin = min(frees) if frees else None
        now_ok = free - floor - margin_mib >= float(kv)
        legs_ok = legmin is not None and legmin - float(kv) >= floor + margin_mib + reserve_mib
        out.append({
            "rank": r, "card": card, "kv_mib": round(float(kv), 1),
            "share": None if cut_shares is None else float(cut_shares[r]),
            "free_mib": round(free, 1), "floor_mib": round(floor, 1),
            "leg_min_free_mib": None if legmin is None else round(legmin, 1),
            "first": "LATE",
            "later": "EARLY" if (now_ok and legs_ok) else "LATE",
            "why": ("free-floor-256 %.0f %s kv %.0f; legs %s"
                    % (free - floor - margin_mib, ">=" if now_ok else "<", float(kv),
                       "ohne Messpunkt" if legmin is None else
                       "%.0f - kv %s floor+256+%.0f" % (legmin, ">=" if legs_ok else "<",
                                                          reserve_mib))),
        })
    return out


def kv_first_lines(forecast: Sequence[Mapping[str, object]], *, label: str) -> List[str]:
    """One line per D rank: the verdict of the first wake and of every later
    one, the numbers it stands on, and the record :func:`kv_first_check` reads
    (``| {json}`` at the end)."""
    import json

    lines = []
    for f in forecast:
        share = "" if f.get("share") is None else " (Schnitt-Anteil %s/64)" % (
            ("%g" % (float(f["share"]) * 64)))  # type: ignore[arg-type]
        lines.append(
            "%s %s %s %s TP%d card%d: kv_cache %.0f MiB%s -> Wake 1 %s (kein Leg-Record), "
            "ab Wake 2 %s (%s); Metall: 'PDFLIP-WAKE-KV-FIRST EARLY|LATE ... need=' je Rang | %s"
            % (MARKER, DIRECTION, label, KV_FIRST_MARKER, int(f["rank"]), int(f["card"]),  # type: ignore[arg-type]
               float(f["kv_mib"]), share, f["first"], f["later"], f["why"],  # type: ignore[arg-type]
               json.dumps(dict(f), sort_keys=True)))
    return lines


def kv_first_adjusted_reference(ref: PDReference,
                                forecast: Sequence[Mapping[str, object]]) -> PDReference:
    """The planned reference of a LATER wake: every rank whose KV resumes
    EARLY has its kv bytes off the card's free before the legs. Unchanged
    (the same object) when no rank resumes early."""
    free = {int(c): float(v) for c, v in ref.free.items()}
    moved = False
    for f in forecast:
        if f["later"] == "EARLY":
            free[int(f["card"])] -= float(f["kv_mib"])  # type: ignore[arg-type]
            moved = True
    return replace(ref, free=free) if moved else ref


def kv_first_legs_line(ref: PDReference, adj: PDReference, *, label: str) -> str:
    """The legs of a later wake with the EARLY pools mapped against the
    first wake's (the same order)."""
    a, b = simulate_pd(ref), simulate_pd(adj)

    def _leg(run: PDRun) -> str:
        return "steht" if run.leg_ms is None or not run.complete else "%.0f ms" % run.leg_ms

    return ("%s %s %s %s ab Wake 2 (EARLY-KV gemappt): free %s -> Leg %s (Wake 1: %s)"
            % (MARKER, DIRECTION, label, KV_FIRST_MARKER,
               {k: round(v) for k, v in adj.free.items()}, _leg(b), _leg(a)))


def kv_first_check(forecast_text: str, d_log_text: str) -> List[str]:
    """Forecast (the launcher's ``KV-FIRST (#239 S3h2)`` records) against the
    metal (``PDFLIP-WAKE-KV-FIRST`` of the D log, per rank in log order): one
    line per rank and wake -- verdict MATCH/MISS and need forecast vs metal."""
    import json

    fc: Dict[int, Mapping[str, object]] = {}
    for line in forecast_text.splitlines():
        if KV_FIRST_MARKER in line and "| {" in line:
            rec = json.loads(line.rsplit("| ", 1)[1])
            fc[int(rec["rank"])] = rec
    seen: Dict[int, int] = {}
    out = []
    for m in KV_FIRST_RUNTIME_RE.finditer(d_log_text):
        r = int(m.group(1))
        k = seen.get(r, 0) + 1
        seen[r] = k
        f = fc.get(r)
        if f is None:
            out.append("TP%d Wake %d: Metal %s need=%s MiB -- no prediction for this rank"
                       % (r, k, m.group(2), m.group(5)))
            continue
        want = f["first"] if k == 1 else f["later"]
        need = float(m.group(5))
        out.append("TP%d Wake %d: Vorhersage %s kv %.0f MiB, Metall %s need %.0f MiB free %s floor %s "
                   "-> %s, need %+.0f MiB"
                   % (r, k, want, float(f["kv_mib"]), m.group(2), need, m.group(3),  # type: ignore[arg-type]
                      m.group(4), "MATCH" if want == m.group(2) else "MISS",
                      need - float(f["kv_mib"])))  # type: ignore[arg-type]
    return out


if __name__ == "__main__":  # pragma: no cover - the operator's check
    import sys

    if len(sys.argv) != 3:
        sys.exit("usage: python -m flliper.srt.pdflip.wake_credit_pd LAUNCH.log D.log")
    with open(sys.argv[1], errors="replace") as _a, open(sys.argv[2], errors="replace") as _b:
        print("\n".join(kv_first_check(_a.read(), _b.read())) or "no rows")


def front_timed_order(pause_order: Sequence[str], plan: Optional[Mapping[str, object]]
                      ) -> Tuple[List[str], str]:
    """The front: the planner's recommendation for THIS wake P->D, only if the
    live-built order is exactly the one the planner computed (otherwise its
    computation does not apply) and the recommendation is a permutation of
    it that leaves the base tag at the back."""
    rec = (plan or {}).get(DIRECTION + "-order") if plan else None
    if not rec:
        return list(pause_order), "timed order: no planner recommendation for this form"
    given = list(rec.get("given") or [])  # type: ignore[union-attr]
    timed = list(rec.get("timed") or [])  # type: ignore[union-attr]
    if list(pause_order) != given:
        return list(pause_order), (
            "timed order SKIPPED: the live order %s is not the one the planner timed %s"
            % (list(pause_order), given))
    if sorted(timed) != sorted(given) or (given and given[-1] == "weights" and timed[-1] != "weights"):
        return list(pause_order), "timed order SKIPPED: the recommendation is not a permutation"
    return timed, "timed order: planner recommendation applied (fnFL2 H34)"


# ---------------------------------------------------------------------------
# Measurement: a reference from the logs of ONE boot (one wake P->D)
# ---------------------------------------------------------------------------

_TS = r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:,\d+)?)"
_RX_ORDER = tolerant_compile(
    _TS + r"\] INFO pdflip\.front: PDFLIP-FLIP-ORDER epoch=(\d+) src=P driver_free=(\{[^}]*\}) "
    r"pause_order=(\[[^\]]*\])")
_RX_P_RES = tolerant_compile(
    r"PP(\d+)\] PDFLIP-DC-BREAKDOWN stage=release tags=\['kv_cache', 'cuda_graph'\].*? "
    r"tms_resident \d+ (\{[^}]*\})")
_RX_ROWS = re.compile(r"(PP|TP)(\d+)\] MoE expert-offload active on layer \d+: (\d+)/\d+ experts "
                      r"resident \+ \d+ scratch \(buffer=(\d+),")
_RX_STT = tolerant_compile(
    r"PP(\d+)\] PDFLIP-SLEEP-TAG-TIME tag=(\w+) deposit_ms=(\d+) sync_ms=\d+ pause_ms=(\d+) "
    r".*?t0=([\d.]+) t=([\d.]+)")
_RX_BAR1 = tolerant_compile(
    r"(PP|TP)(\d+)\] PDFLIP-BAR1 lane-time lane=p(\d+) phase=(deposit|collect) seq=(\d+)-(\w+) "
    r".*?bytes=(\d+) total_ms=(\d+) wait_ms=(\d+)")
_RX_SEQ = tolerant_compile(
    r"(PP|TP)(\d+)\] PDFLIP-SEQ lane-time lane=c(\d+) phase=(deposit|collect) units=\d+ "
    r"bytes=(\d+) total_ms=(\d+) wait_ms=(\d+) .*?t=([\d.]+) t0=([\d.]+)")
_RX_BEGIN = tolerant_compile(r"TP(\d+)\] PDFLIP-RESUME begin tag=(\w+) need_mib=(\d+) ")
_RX_CREDIT = tolerant_compile(
    r"TP(\d+)\] PDFLIP-VRAM-CREDIT card=\S+ tag=(\w+) waited=(\d+) ms .*?free_mib=(\d+) "
    r".*?corridor_floor_mib=(\d+)")
_RX_WTT = tolerant_compile(r"TP(\d+)\] PDFLIP-WAKE-TAG-TIME tag=(\w+) resume_ms=(\d+) t0=([\d.]+) t=([\d.]+)")

_MIB = float(1 << 20)


def _epoch_s(ts: str) -> float:
    fmt = "%Y-%m-%d %H:%M:%S,%f" if "," in ts else "%Y-%m-%d %H:%M:%S"
    return datetime.datetime.strptime(ts, fmt).replace(tzinfo=datetime.timezone.utc).timestamp()


def pd_reference_from_logs(p_text: str, d_text: str, front_text: str, *, source: str,
                           p_card: Sequence[int], flip: int = 1,
                           window_s: float = 8.0) -> PDReference:
    """The ``flip``-th wake P->D (0 = the first) of a boot, from three logs.

    If a row is missing, ``ValueError`` -- never a half reference."""
    orders = list(_RX_ORDER.finditer(front_text))
    if len(orders) <= flip:
        raise ValueError("%s: only %d PDFLIP-FLIP-ORDER src=P rows, Flip %d missing"
                         % (source, len(orders), flip))
    m = orders[flip]
    t_order = _epoch_s(m.group(1))
    free = {int(k): float(v) for k, v in ast.literal_eval(m.group(3)).items()}
    order = tuple(ast.literal_eval(m.group(4)))
    seq = 2 * flip + 1
    n = len(p_card)
    p_rel: Dict[int, Dict[str, float]] = {}
    for mm in _RX_P_RES.finditer(p_text):
        p_rel.setdefault(int(mm.group(1)), {
            str(k): float(v) for k, v in ast.literal_eval(mm.group(2)).items()
            if str(k).startswith("weights")})
    rows: Dict[Tuple[str, int], int] = {}
    resid: Dict[Tuple[str, int], int] = {}
    for text in (p_text, d_text):
        for mm in _RX_ROWS.finditer(text):
            rows.setdefault((mm.group(1), int(mm.group(2))), int(mm.group(4)))
            resid.setdefault((mm.group(1), int(mm.group(2))), int(mm.group(3)))
    lo, hi = t_order - 0.5, t_order + window_s
    # P per tag: start, deposit, pause, publish
    stt: Dict[Tuple[int, str], Tuple[float, float, float, float]] = {}
    for mm in _RX_STT.finditer(p_text):
        t0 = float(mm.group(5))
        if lo <= t0 <= hi:
            stt[(int(mm.group(1)), mm.group(2))] = (
                t0, float(mm.group(3)), float(mm.group(4)), float(mm.group(6)))
    # BAR1 lanes of THIS flip: lane id -> (stage, rank)
    lane_src: Dict[int, int] = {}
    lane_dst: Dict[int, int] = {}
    bar1: Dict[Tuple[int, str], Tuple[float, float, float]] = {}
    for mm in _RX_BAR1.finditer(p_text + "\n" + d_text):
        if int(mm.group(5)) != seq:
            continue
        grp, rk, lane, phase = mm.group(1), int(mm.group(2)), int(mm.group(3)), mm.group(4)
        if grp == "PP" and phase == "deposit":
            lane_src[lane] = rk
            bar1[(lane, mm.group(6))] = (int(mm.group(7)) / _MIB, float(mm.group(8)), float(mm.group(9)))
        elif grp == "TP" and phase == "collect":
            lane_dst[lane] = rk
    # on-card lanes: deposit (P) and collect (D) by time window of the P tag
    seq_dep: Dict[Tuple[int, str], Tuple[float, float]] = {}
    seq_col: Dict[int, List[Tuple[float, float, float]]] = {}
    cl_rank: Dict[int, int] = {}
    for mm in _RX_SEQ.finditer(p_text + "\n" + d_text):
        grp, rk, lane, phase = mm.group(1), int(mm.group(2)), int(mm.group(3)), mm.group(4)
        t0 = float(mm.group(9))
        if not (lo <= t0 <= hi):
            continue
        if grp == "PP" and phase == "deposit":
            for (s, tag), (st0, _dep, _pz, st1) in stt.items():
                if s == rk and st0 - 0.002 <= t0 <= st1:
                    seq_dep[(s, tag)] = (int(mm.group(5)) / _MIB, float(mm.group(6)))
                    break
        elif grp == "TP" and phase == "collect":
            cl_rank[lane] = rk
            seq_col.setdefault(rk, []).append((int(mm.group(5)) / _MIB,
                                               float(mm.group(6)) - float(mm.group(7)), t0))
    # D per tag: demand, waited, free, floor, resume, grant
    demand: Dict[int, Dict[str, float]] = {}
    resume: Dict[int, Dict[str, float]] = {}
    metal: Dict[Tuple[int, str], PDMetal] = {}
    floors: Dict[int, float] = {}
    for mm in _RX_CREDIT.finditer(d_text):
        floors.setdefault(int(mm.group(1)), float(mm.group(5)))
    pend_need: Dict[int, Tuple[str, float]] = {}
    pend_cred: Dict[int, Tuple[str, float, float]] = {}
    for line in d_text.splitlines():
        mb = _RX_BEGIN.search(line)
        if mb:
            pend_need[int(mb.group(1))] = (mb.group(2), float(mb.group(3)))
            pend_cred.pop(int(mb.group(1)), None)
            continue
        mc = _RX_CREDIT.search(line)
        if mc:
            pend_cred[int(mc.group(1))] = (mc.group(2), float(mc.group(3)), float(mc.group(4)))
            continue
        mw = _RX_WTT.search(line)
        if mw:
            r, tag, t0 = int(mw.group(1)), mw.group(2), float(mw.group(4))
            if not (lo <= t0 <= hi):
                continue
            pn = pend_need.get(r)
            if pn is None or pn[0] != tag:
                continue
            demand.setdefault(r, {})[tag] = pn[1]
            resume.setdefault(r, {})[tag] = float(mw.group(3))
            pc = pend_cred.get(r)
            waited, fr = (pc[1], pc[2]) if pc and pc[0] == tag else (0.0, None)
            g = (t0 - t_order) * 1000.0
            metal[(r, tag)] = PDMetal(begin_ms=g - waited, grant_ms=g, waited_ms=waited, free_mib=fr)
    missing = ([("P-tms", s) for s in range(n) if s not in p_rel]
               + [("D-demand", r) for r in range(n) if r not in demand]
               + [("floor", r) for r in range(n) if r not in floors]
               + [(g, i) for g in ("PP", "TP") for i in range(n) if (g, i) not in rows])
    if missing:
        raise ValueError("%s: Referenzzeilen fehlen: %s" % (source, missing))
    # lanes with unblocked duration (rate of the same lane when it had to wait)
    lanes: List[PDLane] = []
    by_lane: Dict[int, List[Tuple[str, float, float, float]]] = {}
    for (lane, tag), (mib, tot, wt) in bar1.items():
        by_lane.setdefault(lane, []).append((tag, mib, tot, wt))
    for lane, items in sorted(by_lane.items()):
        if lane not in lane_src or lane not in lane_dst:
            raise ValueError("%s: Lane p%d without source/target in Flip seq %d" % (source, lane, seq))
        rates = [tot / mib for _t, mib, tot, wt in items
                 if wt <= LANE_UNBLOCKED_WAIT_MS and mib > 0]
        rate = statistics.median(rates) if rates else None
        for tag, mib, tot, wt in items:
            if wt <= LANE_UNBLOCKED_WAIT_MS or rate is None:
                ms = tot
            else:
                ms = rate * mib
            lanes.append(PDLane(stage=lane_src[lane], rank=lane_dst[lane], tag=tag,
                                mib=round(mib, 3), ms=round(ms, 3)))
    for (s, tag), (mib, ms) in sorted(seq_dep.items()):
        r = s  # Form A: the on-card collector is the D rank sharing stage s's card
        cols = [x for x in seq_col.get(r, []) if abs(x[0] - mib) < 0.5]
        cms = statistics.median([x[1] for x in cols]) if cols else 0.0
        lanes.append(PDLane(stage=s, rank=r, tag=tag, mib=round(mib, 3), ms=ms, oncard=True,
                            collect_ms=float(cms)))
    # deposit durations: measured where no lane waited on its collector,
    # else the longest unblocked lane plus the stage's median overhead
    blocked = {(lane_src[lane], tag) for (lane, tag), (_m, _tot, wt) in bar1.items()
               if wt > LANE_UNBLOCKED_WAIT_MS and lane in lane_src}
    lane_max: Dict[Tuple[int, str], float] = {}
    for ln in lanes:
        k = (ln.stage, ln.tag)
        lane_max[k] = max(lane_max.get(k, 0.0), ln.ms)
    over: Dict[int, List[float]] = {}
    for (s, tag), (_t0, dep, _pz, _t1) in stt.items():
        if (s, tag) in lane_max and (s, tag) not in blocked:
            over.setdefault(s, []).append(dep - lane_max[(s, tag)])
    p_dep: Dict[int, Dict[str, float]] = {s: {} for s in range(n)}
    for (s, tag), (_t0, dep, _pz, _t1) in stt.items():
        if p_rel.get(s, {}).get(tag, 0.0) <= 0 and (s, tag) not in lane_max:
            continue
        if (s, tag) in blocked:
            dep = lane_max.get((s, tag), 0.0) + max(0.0, statistics.median(over.get(s, [0.0])))
        p_dep[s][tag] = round(float(dep), 3)
    p_start = []
    for s in range(n):
        t0s = [v[0] for (st, _t), v in stt.items() if st == s]
        if not t0s:
            raise ValueError("%s: stage %d without PDFLIP-SLEEP-TAG-TIME in the Flip" % (source, s))
        p_start.append(round((min(t0s) - t_order) * 1000.0, 3))
    d_start = []
    for r in range(n):
        b = [v.begin_ms for (rk, _t), v in metal.items() if rk == r]
        d_start.append(round(min(b), 3) if b else 0.0)
    pause = {s: {} for s in range(n)}
    publish: Dict[Tuple[int, str], float] = {}
    for (s, tag), (t0, dep, pz, t1) in stt.items():
        if p_rel.get(s, {}).get(tag, 0.0) > 0:
            pause[s][tag] = pz
            publish[(s, tag)] = (t1 - t_order) * 1000.0
    return PDReference(
        source=source, order=order, free=free, p_card=tuple(int(c) for c in p_card),
        d_floor=tuple(floors[r] for r in range(n)),
        p_release=tuple(p_rel[s] for s in range(n)),
        p_pause_ms=tuple(pause[s] for s in range(n)),
        d_demand=tuple(demand[r] for r in range(n)),
        d_resume_ms=tuple(resume[r] for r in range(n)),
        lanes=tuple(sorted(lanes, key=lambda x: (x.stage, x.rank, order.index(x.tag)
                                                  if x.tag in order else 99))),
        p_rows=tuple(rows[("PP", s)] for s in range(n)),
        d_rows=tuple(rows[("TP", r)] for r in range(n)),
        p_resident=tuple(resid[("PP", s)] for s in range(n)),
        d_resident=tuple(resid[("TP", r)] for r in range(n)),
        p_deposit_ms=tuple(p_dep[s] for s in range(n)),
        p_start_ms=tuple(p_start), d_start_ms=tuple(d_start),
        metal=metal, metal_publish=publish,
    )


# ---------------------------------------------------------------------------
# H92d: free0 -- the flip start from the MOST RECENT measurement of the same shape
# ---------------------------------------------------------------------------
#
# WHAT WAS MISSING. ``planned_reference_pd`` took ``free`` at flip start from the
# time reference (fnFL2x158/1, 24.09.) and only shifted the P rows. At start
# of a wake P->D lies on every card but more than P's buffer: the
# SLEEPING D roommates (context, graph execs, Barlink-/BAR1 windows, all
# outside the paused days), P's allocator remainder and foreign contexts. The
# Roommate has grown, without the reference noticing it:
#
#   D sleep residue (PDFLIP-SLEEP-RESIDUE sleep=1 nvml_proc_used, TP0/TP1/TP2)
#     x158 c01951e3e1 1696/768/766   x178 b89592806a 1698/768/766  (D 1 seat)
#     h91v1 39fd662d9e 1944/872/874  bb1/bb2 e17bd548b5 1944/872/874
#     bb3 50cd2884ac 1944/872/874                                  (D 6 seats)
#   = +246/+104/+108 MiB, exactly the jump of "other processes" in P's
#     DC-BREAKDOWN at flip start x178 -> bb2 (2416/1322/1314 -> 2662/1424/1422
#     on nvml1/0/2); the rest (foreign contexts) is 718/554/548 in both.
#
# The item is H91b: D runs 6 seats instead of 1, the verify graph becomes for
# bs 1..6 instead of bs 1 captured (``Capture target verify CUDA graph begin
# ... bs=[1, 2, 3, 4, 5, 6]``), and the graph execs lie outside the
# ``cuda_graph`` tags (nvml_proc outside_torch of the 3080s 768 -> 872). Also
# P's allocator remainder on the first flip (PP2 torch_untagged 288 in x158/1, 628-630
# in x178/h91v1/bb2), which the time reference knows just as little about. Plan against
# metal at the first P->D flip of bb2: nvml2 9013 against 8629, nvml0 7599 against
# 7343 (too optimistic), nvml1 9777 against 10862 (too pessimistic).
#
# THE RULE (like H94 RECORD > BUILTIN > UNMEASURED, key like H87): free0
# is a MEASUREMENT and only speaks for the form on which it was taken --
# the shape of the time reference (FORM_KEYS, model based on memory footprint) AND
# the D seat count, because the roommate grows with it. Per flip position
# (``/0`` first wake P->D, ``/1`` second) the NEWEST measurement of this
# shape applies: a sidecar entry (``RECORD``, written by
# ``pdflip.tools.pd_free0_record`` from the logs of a boot) or a
# built-in (``BUILTIN``, ``wake_credit_pd_refs.FREE0_RECORDS``); in
# same timestamp of the sidecar. No measurement -> the time reference, NAMED
# as unmeasured for this seat number. No reserve, no switch: a
# new measurement of the same shape replaces the old one, and a commit that
# roommate moved, is measured with the next boot.

#: entry type in the sidecar ``weg2_measured_record.json``. The other readers
#: of the sidecars filter by ``rss_shmem_gib``/``flip_ratchet_gib`` or
#: ``group == "FLIP"`` and do not see these entries.
FREE0_KIND = "pd_free0"
FREE0_GROUP = "PD_FREE0"
FREE0_RECORD = "RECORD"
FREE0_BUILTIN = "BUILTIN"
FREE0_UNMEASURED = "UNGEMESSEN"

_RX_VERIFY_BS = re.compile(
    r"TP0\] Capture target verify CUDA graph begin\..*? bs=\[([\d, ]+)\]")


def pd_free0_from_logs(p_text: str, d_text: str, front_text: str, *, source: str,
                       flip: int) -> Dict[str, object]:
    """The flip start of the ``flip``-th wake P->D (0 = the first) of a boot:
    ``driver_free`` of the front line ``PDFLIP-FLIP-ORDER ... src=P`` per NVML card,
    P's buffer lines (``MoE expert-offload active ... buffer=``) and the
    D seats (highest bs of the verify graph that H91b places on 1..seats).
    If a line is missing: ``ValueError`` -- never a half entry."""
    orders = list(_RX_ORDER.finditer(front_text))
    if len(orders) <= int(flip):
        raise ValueError("%s: only %d PDFLIP-FLIP-ORDER src=P rows, Flip %d missing"
                         % (source, len(orders), flip))
    m = orders[int(flip)]
    rows: Dict[int, int] = {}
    for mm in _RX_ROWS.finditer(p_text):
        if mm.group(1) == "PP":
            rows.setdefault(int(mm.group(2)), int(mm.group(4)))
    mv = _RX_VERIFY_BS.search(d_text)
    if not rows or sorted(rows) != list(range(len(rows))) or mv is None:
        raise ValueError("%s: P rows %s or D-Verify-Graph %s missing"
                         % (source, sorted(rows), "da" if mv else "fehlt"))
    return {
        "kind": FREE0_KIND, "group": FREE0_GROUP, "source": source, "flip": int(flip),
        "at": m.group(1),
        "free": {int(k): float(v) for k, v in ast.literal_eval(m.group(3)).items()},
        "p_rows": [rows[s] for s in range(len(rows))],
        "d_seats": max(int(x) for x in mv.group(1).split(",")),
    }


#: The first two wakes P->D of a boot are the positions that the planner
#: computes (``/0`` comparison flip, ``/1`` main computation); later ones write
#: no record.
FREE0_FLIPS = 2


def free0_record_from_flip(meta: Mapping[str, object], free_mib: Mapping[int, float], *,
                           flip: int, tag: str, commit: Optional[str],
                           at: str) -> Dict[str, object]:
    """The record that the front writes at flip start of the ``flip``-th wake P->D:
    ``driver_free`` of the SAME probe as ``PDFLIP-FLIP-ORDER`` and the
    form that this boot's planner computed (``meta`` =
    ``front_plan["P->D-free0"]``: FORM_KEYS name, D seats, P rows, model).
    The same shape as :func:`pd_free0_from_logs` plus form -- one reader."""
    return {
        "kind": FREE0_KIND, "group": FREE0_GROUP,
        "source": "%s/%d" % (tag, int(flip)), "flip": int(flip), "at": str(at),
        "free": {int(k): float(v) for k, v in dict(free_mib).items()},
        "p_rows": [int(x) for x in meta["p_rows"]],  # type: ignore[union-attr]
        "d_seats": int(meta["d_seats"]),  # type: ignore[call-overload]
        "form_key": str(meta["form_key"]), "model": meta.get("model"),
        "commit": commit, "boot_tag": tag,
    }


def read_free0_records(path: Optional[str]) -> List[Dict[str, object]]:
    """The ``pd_free0`` entries of the sidecar; a missing or broken
    sidecar is an ABSENCE (``[]``), never a null."""
    if not path:
        return []
    import json

    try:
        with open(path) as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    entries = data.get("samples") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return []
    return [e for e in entries if isinstance(e, dict) and e.get("kind") == FREE0_KIND]


def _free0_model_ok(model: Optional[str], entry_model: object, form_model: object) -> bool:
    """H87: an entry holds for the model of the shape if it was measured on it or on
    a checkpoint with the same memory footprint."""
    if entry_model is None or str(entry_model) == str(form_model):
        return True
    if not model:
        return False
    import os

    from flliper.srt.pdflip import form as _form

    sibling = os.path.join(os.path.dirname(str(model).rstrip("/")), str(entry_model))
    return bool(_form.reference_model_verdict(sibling, str(form_model))[0])


def resolve_free0(form_key: str, d_seats: Optional[int], flip: int, *,
                  builtin: Sequence[Mapping[str, object]],
                  records: Sequence[Mapping[str, object]] = (),
                  model: Optional[str] = None,
                  form_model: object = None) -> Tuple[Optional[Mapping[str, object]], str, str]:
    """``(eintrag, source, zeile)``: the most recent measurement of free0 for the
    form ``form_key`` (FORM_KEYS name of the time reference), the D seats ``d_seats``
    and the flip position ``flip``. ``eintrag`` None = no measurement for this
    form, the row says so. ``d_seats`` None: the caller names no seats
    (hand-built form) -- then the guard computes as before H92d."""
    if d_seats is None:
        return None, FREE0_UNMEASURED, "D seats not named, free0 of the time reference"
    cands: List[Tuple[str, int, Mapping[str, object], str]] = []
    for tier, rank, pool in ((FREE0_RECORD, 1, records), (FREE0_BUILTIN, 0, builtin)):
        for e in pool:
            if (e.get("kind", FREE0_KIND) != FREE0_KIND
                    or str(e.get("form_key")) != str(form_key)
                    or int(e.get("d_seats", -1)) != int(d_seats)  # type: ignore[call-overload]
                    or int(e.get("flip", -1)) != int(flip)):  # type: ignore[call-overload]
                continue
            if tier == FREE0_RECORD and not _free0_model_ok(model, e.get("model"), form_model):
                continue
            cands.append((str(e.get("at", "")), rank, e, tier))
    if not cands:
        return None, FREE0_UNMEASURED, (
            "free0 /%d UNMEASURED for shape %s with %d D-seat(s): no measurement of this shape -- "
            "free of the time reference (its sleeping D co-resident is the one of ITS seat number); "
            "schliessen: python -m flliper.srt.pdflip.tools.pd_free0_record <front.log> --append"
            % (flip, form_key, int(d_seats)))
    at, _rank, e, tier = max(cands, key=lambda x: (x[0], x[1]))
    return e, tier, (
        "free0 /%d %s %s (%s%s, D-seats %d): free %s at P-rows %s"
        % (flip, tier, e.get("source"), at,
           (", " + str(e.get("commit"))) if e.get("commit") else "", int(d_seats),
           {int(k): float(v) for k, v in dict(e["free"]).items()},  # type: ignore[call-overload]
           list(e["p_rows"])))  # type: ignore[call-overload]


# ---------------------------------------------------------------------------
# planner: the planned residency as a delta on the measured reference
# ---------------------------------------------------------------------------


def shared_rows(p_resident: Sequence[int], d_resident: Sequence[int]) -> List[List[float]]:
    """Per (stage s, rank r): how many resident rows of rank r the
    exchange from stage s carries. If the stage holds at least as many rows
    as ALL D-ranks combined, all of them; otherwise its own, distributed proportionally
    (``expert_map._proportional_subset``) -- the rest comes in the rearm from the
    Store (H30). Measured x144 -> x145 (D 64/65 -> 74/85 rows): stage 0
    (134 < 141/171) lane bytes x0.952 / x1.079 as computed 0.953 / 1.078;
    stages 1/2 (231/376 >= 171) x1.156 / x1.308 = 74/64, 85/65."""
    tot = float(sum(int(x) for x in d_resident))
    out: List[List[float]] = []
    for ps in p_resident:
        if tot <= 0:
            out.append([0.0 for _ in d_resident])
        elif float(ps) >= tot:
            out.append([float(x) for x in d_resident])
        else:
            out.append([float(ps) * float(x) / tot for x in d_resident])
    return out


def planned_reference_pd(ref: PDReference, *, p_rows: Sequence[int], d_rows: Sequence[int],
                         slot_mib: float, p_split: Sequence[int], chunk_layers: int,
                         n_layers: int, p_resident: Optional[Sequence[int]] = None,
                         d_resident: Optional[Sequence[int]] = None,
                         free0: Optional[Mapping[str, object]] = None) -> PDReference:
    """The reference of the PLANNED shape, delta = buffer rule (H8), as with H14:

    * P-tag (stage s, tag t) += (Zeilen_plan - Zeilen_ref) x layer from t to s x slot;
      the pause scales with the bytes
    * free at flip start (card of stage s) -= (Zeilen_plan - Zeilen_ref) x
      layer of the stage x slot (P holds its whole buffer at flip start; D
      sleeps, its weights are unmapped). H92d: with ``free0`` (a
      measured flip start of the same shape, :func:`resolve_free0`) the basis
      of this delta is THIS measurement -- its ``free`` and its ``p_rows`` -- instead
      of the time reference: the sleeping D roommate, P's allocator remainder and
      the context of foreign processes are in it as the most recent measurement
      saw them; lanes, releases and demand stay those of the time reference.
    * D-tag (rank r, chunk tag t) += (Zeilen_plan - Zeilen_ref) x chunk_layers x slot
    * Lane (s -> r, t): the expert share follows ``shared_rows`` (rows x
      layer from t to s x slot), the rest (non-experts) stays; duration,
      on-card staging and deposit scale with the bytes. Without resident
      rows (``p_resident``/``d_resident`` None) the lanes stay.
    """
    n_tags = int(math.ceil(int(n_layers) / int(chunk_layers))) if chunk_layers else 0
    layers = tag_layers_by_stage(p_split, chunk_layers, n_tags)
    if free0 is not None:
        free = {int(k): float(v) for k, v in dict(free0["free"]).items()}  # type: ignore[call-overload]
        free_rows = tuple(int(x) for x in free0["p_rows"])  # type: ignore[union-attr]
    else:
        free = dict(ref.free)
        free_rows = tuple(int(x) for x in ref.p_rows)
    rel_out, pz_out, dem_out = [], [], []
    for s, card in enumerate(ref.p_card):
        dp = int(p_rows[s]) - int(ref.p_rows[s])
        rel = {}
        pz = {}
        for t, v in ref.p_release[s].items():
            nv = float(v) + dp * layers[s].get(t, 0) * float(slot_mib)
            rel[t] = nv
            if t in ref.p_pause_ms[s]:
                pz[t] = float(ref.p_pause_ms[s][t]) * (nv / float(v) if v else 1.0)
        rel_out.append(rel)
        pz_out.append(pz)
        dfree = int(p_rows[s]) - free_rows[s]
        free[card] = float(free[card]) - dfree * int(p_split[s]) * float(slot_mib)
    for r in range(len(ref.d_floor)):
        dd = int(d_rows[r]) - int(ref.d_rows[r])
        dem = {}
        for t, v in ref.d_demand[r].items():
            k = t.split("_", 1)[1] if "_" in t else ""
            grow = k.isdigit() and float(v) > 0.0
            dem[t] = float(v) + (dd * int(chunk_layers) * float(slot_mib) if grow else 0.0)
        dem_out.append(dem)
    lanes = list(ref.lanes)
    dep = [dict(x) for x in ref.p_deposit_ms]
    if p_resident is not None and d_resident is not None and ref.p_resident and ref.d_resident:
        sh_ref = shared_rows(ref.p_resident, ref.d_resident)
        sh_new = shared_rows(p_resident, d_resident)
        lanes = []
        old_max: Dict[Tuple[int, str], float] = {}
        new_max: Dict[Tuple[int, str], float] = {}
        for ln in ref.lanes:
            nl = layers[ln.stage].get(ln.tag, 0)
            exp_ref = sh_ref[ln.stage][ln.rank] * nl * float(slot_mib)
            exp_new = sh_new[ln.stage][ln.rank] * nl * float(slot_mib)
            mib = max(0.0, float(ln.mib) - exp_ref) + exp_new
            k = mib / float(ln.mib) if ln.mib else 1.0
            nln = replace(ln, mib=round(mib, 3), ms=round(float(ln.ms) * k, 3),
                          collect_ms=round(float(ln.collect_ms) * k, 3))
            lanes.append(nln)
            key = (ln.stage, ln.tag)
            old_max[key] = max(old_max.get(key, 0.0), float(ln.ms))
            new_max[key] = max(new_max.get(key, 0.0), float(nln.ms))
        # the deposit keeps its own overhead; only its longest lane changes
        for (s, t), om in old_max.items():
            if s < len(dep) and t in dep[s]:
                dep[s][t] = round(float(dep[s][t]) + new_max[(s, t)] - om, 3)
    return replace(ref, source="%s+plan" % ref.source, free=free, p_release=tuple(rel_out),
                   p_pause_ms=tuple(pz_out), d_demand=tuple(dem_out), lanes=tuple(lanes),
                   p_deposit_ms=tuple(dep),
                   p_rows=tuple(int(x) for x in p_rows), d_rows=tuple(int(x) for x in d_rows),
                   p_resident=tuple(int(x) for x in (p_resident or ref.p_resident)),
                   d_resident=tuple(int(x) for x in (d_resident or ref.d_resident)),
                   metal={}, metal_publish={})


def recut_reference_pd(ref: PDReference, p_split: Sequence[int], *, ref_split: Sequence[int],
                       chunk_layers: int, n_layers: int) -> PDReference:
    """the measured reference of the wake P->D converted to a different
    P cut (in the reference rows; the buffer rule follows in
    :func:`planned_reference_pd`). Measured per stage from the full bands:
    P release and pause per layer, per lane (stage -> rank) MiB per layer, ms and
    collect per MiB, the deposit surcharge over the longest lane; from this the
    bands of the new stages. The non-layer tag ``weights`` stays at its
    stage, the D side (demand, resume, floors, starts) does not depend on the
    P cut. ``free`` shifts :func:`plan_wake_credit_pd` by the P holding
    of the stages (P holds its entire buffer at flip start)."""
    from flliper.srt.pdflip.wake_credit import per_layer_mib

    n_tags = int(math.ceil(int(n_layers) / int(chunk_layers)))
    old = tag_layers_by_stage([int(x) for x in ref_split], chunk_layers, n_tags)
    new = tag_layers_by_stage([int(x) for x in p_split], chunk_layers, n_tags)
    rel_out, pz_out, dep_out, lanes = [], [], [], []
    for s in range(len(ref.p_card)):
        per = per_layer_mib(ref.p_release[s], old[s])
        pms = [float(ref.p_pause_ms[s][t]) / float(ref.p_release[s][t]) for t in ref.p_pause_ms[s]
               if t in old[s] and ref.p_release[s].get(t)]
        pmib = statistics.median(pms) if pms else 0.0
        rel, pz = {}, {}
        for t, nl in new[s].items():
            rel[t] = round(nl * per, 3)
            pz[t] = round(rel[t] * pmib, 3)
        if "weights" in ref.p_release[s]:
            rel["weights"] = ref.p_release[s]["weights"]
            if "weights" in ref.p_pause_ms[s]:
                pz["weights"] = ref.p_pause_ms[s]["weights"]
        rel_out.append(rel)
        pz_out.append(pz)
    per_lane: Dict[Tuple[int, int], List[Tuple[float, float, float, bool]]] = {}
    for ln in ref.lanes:
        nl = old[ln.stage].get(ln.tag, 0)
        if nl <= 0 or not ln.mib:
            continue
        per_lane.setdefault((ln.stage, ln.rank), []).append(
            (float(ln.mib) / nl, float(ln.ms) / float(ln.mib), float(ln.collect_ms) / float(ln.mib),
             bool(ln.oncard)))
    for s in range(len(ref.p_card)):
        over = [float(d) - max((float(ln.ms) for ln in ref.lanes if ln.stage == s and ln.tag == t),
                               default=0.0)
                for t, d in ref.p_deposit_ms[s].items() if t in old[s]]
        o = statistics.median(over) if over else 0.0
        dep = {}
        for t, nl in new[s].items():
            mx = 0.0
            for r in range(len(ref.d_floor)):
                v = per_lane.get((s, r))
                if not v:
                    continue
                mib = statistics.median(x[0] for x in v) * nl
                ms = statistics.median(x[1] for x in v) * mib
                cm = statistics.median(x[2] for x in v) * mib
                lanes.append(PDLane(stage=s, rank=r, tag=t, mib=round(mib, 3), ms=round(ms, 3),
                                    oncard=v[0][3], collect_ms=round(cm, 3)))
                mx = max(mx, ms)
            dep[t] = round(o + mx, 3)
        if "weights" in ref.p_deposit_ms[s]:
            dep["weights"] = ref.p_deposit_ms[s]["weights"]
        lanes.extend(ln for ln in ref.lanes if ln.stage == s and ln.tag == "weights")
        dep_out.append(dep)
    return replace(ref, source="%s RECUT %s->%s" % (
        ref.source, ",".join(str(int(x)) for x in ref_split), ",".join(str(int(x)) for x in p_split)),
        p_release=tuple(rel_out), p_pause_ms=tuple(pz_out), lanes=tuple(lanes),
        p_deposit_ms=tuple(dep_out), metal={}, metal_publish={})


def recut_free_shift_mib(ref_split: Sequence[int], p_split: Sequence[int], rows: Sequence[int], *,
                         slot_mib: float, geometry: Mapping[str, object]) -> List[float]:
    """by how many MiB the P holding per stage grows at flip start, when
    layers change stage (at the rows ``rows`` of the free measurement): per layer
    dense + rows x slot, per linear layer the mamba state, per
    attention layer the KV item."""
    from flliper.srt.planner import p_card_chunk as _pc

    kinds = geometry["layer_kinds"]
    a0, l0 = _pc.stage_kind_counts(kinds, ref_split)  # type: ignore[arg-type]
    a1, l1 = _pc.stage_kind_counts(kinds, p_split)  # type: ignore[arg-type]
    dense = float(geometry["dense_mib_per_layer"])  # type: ignore[arg-type]
    mamba = float(geometry["mamba_mib_per_linear_layer"])  # type: ignore[arg-type]
    kv = float(geometry["kv_mib_per_attn_layer"])  # type: ignore[arg-type]
    return [(int(p_split[s]) - int(ref_split[s])) * (dense + int(rows[s]) * float(slot_mib))
            + (l1[s] - l0[s]) * mamba + (a1[s] - a0[s]) * kv for s in range(len(p_split))]


def recut_credit_line_pd(ref_split: Sequence[int], p_split: Sequence[int], ref: PDReference,
                         run: "PDRun", refusal: Optional[str], label: str) -> str:
    """``PP-CUT RECUT ref=<Schnitt> -> <Schnitt> WAKE-CREDIT P->D``: Leg and
    credit per card."""
    from flliper.srt.planner import p_card_chunk as _pc

    per = []
    for r, c in enumerate(ref.d_card):
        t = run.tightest(r)
        per.append("card%d D TP%d free %.0f Kreditwarten %.0f ms%s" % (
            int(c), r, float(ref.free[int(c)]), run.wait_sum(r),
            "" if t is None else ", tightest headroom %.0f MiB at %s" % (t.headroom_mib, t.tag)))
    return "%s ref=%s -> %s WAKE-CREDIT P->D %s: Leg %s ms (%s) | %s -> %s" % (
        _pc.RECUT_MARKER, _pc.split_text(ref_split), _pc.split_text(p_split), label,
        "-" if run.leg_ms is None else "%.0f" % run.leg_ms,
        "vollstaendig" if run.complete else "STEHT", " | ".join(per),
        "VERWEIGERT" if refusal else "PASST")


def untimed_table_pd(ref: PDReference) -> List[Dict[str, object]]:
    """The tag table for ``wake_credit.front_order`` (fixpoint, W109 check
    in the front) in the direction P->D: card c, sleeper = P-stage on c,
    waker = D-rank on c."""
    out = []
    for r, c in enumerate(ref.d_card):
        s = list(ref.p_card).index(c)
        onc = {ln.tag: ln.mib for ln in ref.lanes if ln.oncard and ln.stage == s}
        out.append({"card": int(c), "release": dict(ref.p_release[s]),
                    "demand": dict(ref.d_demand[r]), "oncard": onc,
                    "sleeper": "P PP%d" % s, "waker": "D TP%d" % r})
    return out


# ---------------------------------------------------------------------------
# Built-in references (measured, bound to the log rows by test)
# ---------------------------------------------------------------------------


def reference_to_dict(ref: PDReference) -> Dict[str, object]:
    """The reference without metal measurements as pure literals (for
    ``wake_credit_pd_refs.py`` and the test that binds them to the logs)."""
    return {
        "source": ref.source, "order": list(ref.order),
        "free": {int(k): float(v) for k, v in ref.free.items()},
        "p_card": list(ref.p_card), "d_floor": [float(x) for x in ref.d_floor],
        "p_release": [dict(x) for x in ref.p_release],
        "p_pause_ms": [dict(x) for x in ref.p_pause_ms],
        "d_demand": [dict(x) for x in ref.d_demand],
        "d_resume_ms": [dict(x) for x in ref.d_resume_ms],
        "lanes": [[ln.stage, ln.rank, ln.tag, ln.mib, ln.ms, int(ln.oncard), ln.collect_ms]
                  for ln in ref.lanes],
        "p_rows": list(ref.p_rows), "d_rows": list(ref.d_rows),
        "p_resident": list(ref.p_resident), "d_resident": list(ref.d_resident),
        "p_deposit_ms": [dict(x) for x in ref.p_deposit_ms],
        "p_start_ms": list(ref.p_start_ms), "d_start_ms": list(ref.d_start_ms),
    }


def reference_from_dict(d: Mapping[str, object]) -> PDReference:
    lanes = tuple(PDLane(stage=int(x[0]), rank=int(x[1]), tag=str(x[2]), mib=float(x[3]),
                         ms=float(x[4]), oncard=bool(x[5]), collect_ms=float(x[6]))
                  for x in d["lanes"])  # type: ignore[union-attr]
    return PDReference(
        source=str(d["source"]), order=tuple(d["order"]),  # type: ignore[arg-type]
        free={int(k): float(v) for k, v in dict(d["free"]).items()},  # type: ignore[arg-type]
        p_card=tuple(int(x) for x in d["p_card"]),  # type: ignore[union-attr]
        d_floor=tuple(float(x) for x in d["d_floor"]),  # type: ignore[union-attr]
        p_release=tuple(dict(x) for x in d["p_release"]),  # type: ignore[union-attr]
        p_pause_ms=tuple(dict(x) for x in d["p_pause_ms"]),  # type: ignore[union-attr]
        d_demand=tuple(dict(x) for x in d["d_demand"]),  # type: ignore[union-attr]
        d_resume_ms=tuple(dict(x) for x in d["d_resume_ms"]),  # type: ignore[union-attr]
        lanes=lanes,
        p_rows=tuple(int(x) for x in d["p_rows"]),  # type: ignore[union-attr]
        d_rows=tuple(int(x) for x in d["d_rows"]),  # type: ignore[union-attr]
        p_resident=tuple(int(x) for x in d["p_resident"]),  # type: ignore[union-attr]
        d_resident=tuple(int(x) for x in d["d_resident"]),  # type: ignore[union-attr]
        p_deposit_ms=tuple(dict(x) for x in d["p_deposit_ms"]),  # type: ignore[union-attr]
        p_start_ms=tuple(float(x) for x in d["p_start_ms"]),  # type: ignore[union-attr]
        d_start_ms=tuple(float(x) for x in d["d_start_ms"]),  # type: ignore[union-attr]
    )
