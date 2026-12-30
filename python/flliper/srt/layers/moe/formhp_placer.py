# SPDX-License-Identifier: Apache-2.0
"""formhp-placer-1113 (Stufe 1 des zentralen Platzierers, SCHATTEN; Fassung 2, Teil B/C Image A):
ONE place that says for every expert (layer, expert) which STAGE it belongs on -- from the decode heat and from the REAL room of every card -- and the difference to where it is.

Shadow = it computes and PRINTS, it executes nothing: no move, no booking, no table write, no decision of any other site reads it (Stufe 2+4 are the executors). The line
``FORMHP-PLATZ`` is the whole output: per card P (MiB the card has above its hard floor, measured at the event), G (levels granted / mapped), K (rows an expert may take), the Soll
count per stage against the Ist count, ``|D|`` (the moves the executors would have to make) and the reasons.

Input (taken ONCE per hand-over BY THE PLACER'S OWN WORKER THREAD -- the scheduler thread only counts events and hands the driver reference over, O(1); :func:`solve` is pure numpy):
  * H[L,E]   the decode heat (``executor.heat``, decayed LFU; prefill does not count -- as today; L = the tier table's first axis),
  * I[L,E]   ``tier_of`` (Ist); the experts of a job in flight count at their DESTINATION (``job.moves``), their old row is the Ist until the COMMIT,
  * R[c][l]  the rows of card c in layer l that are MAPPED (``driver._cap``; Auflage 2.2: a granted-but-not-mapped row is no capacity -- named ``zeile_fehlt``),
  * V[l]     the rows the prefill's lent room holds on the 5090 (lent cells; only while a prefill chain is open),
  * B        the arrival buffer: ONE row per (layer, GPU card), fixed (Auflage E1) -- it only serves a SWAP onto a full card, an ascent into a really free row does not use it
             (Auflage 2.1): ``K = R - B - V``; a card that is full in a layer loses one expert there so the buffer exists (named ``puffer_zwang``),
  * P[c]     MiB at the event = NVML/driver free - the card's hard floor (user reserve + 400 near-OOM + OOM step, ``Haushalt.snapshot.hard_floor_mib``) - the books of the
             card (CHUNK-FIT's avail takes fill / kv-ahead / staging; KV-top not yet used) - the price of a DECIDED pass (Auflage 2.5: it stays and falls only when the decision
             falls at its source). NO 1-GB line (a planning target, never a runtime gate). A card whose NVML cannot be read has P unknown (``?``), never a mirror.

Soll per layer: the stages in speed order (5090, the two 3080 by link rate, the V100s, CPU); each stage takes the hottest of the experts still unplaced up to K; an expert that SITS on
the stage gets the cascade's own hysteresis as a bonus (``plan_lfu`` gates: relative ``hysteresis`` 0.25, absolute ``min_gain`` 4, significance ``z`` 3 sigma -- taken from the
settings, not invented: bonus = max(hyst*h, min_gain, z*sqrt(2h))); ties go to the sitting expert, then to the lower id. CPU only gets what no card row takes. Prefill mode (Auflage 2.6):
D keeps only the demotions OFF the 5090 (the room victims); there are no ascents in a prefill.

HARD events (no clock): pass_start / pass_end / room_landed / seat / request_end (the Hauptverteiler), grow / shrink / mapup_commit (KV elastic), commit / refused / static (the cascade).
The heat's inversion edge at a plan (Auflage 2.4: the drain-side check in C++ is NOT built in Stufe 1) is only COLLECTED and printed (``heat=n``): it never triggers (at adapt_every 1 it
changes at almost every plan). ``note_event`` is O(1) (a counter + the epoch); at a plan boundary -- after the real plans were submitted (``_plan``'s finally) -- ONE job is handed to the
placer's own worker; a result whose epoch moved is discarded (Auflage 2.3: nothing is held under the Hauptverteiler's lock) -- after two discards in a row the next one is printed marked
``veraltet=1`` so a busy event stream cannot starve the line. The shadow never runs in the cascade's plan worker (max_workers 1: it carries the aux / pair plans of the heat exchange).

Switch ``FLLIPER_FORMHP_PLACER`` (default ON; 0 = off, bisect only: the A/B of the round wall and ``stale_answer`` the design asks for).
Named reads (review 2): the snapshot reads ``driver._cap`` (the mapped-row bound, ``slot_bound`` / ``_peer_bound``) and ``driver._lent_tier_code`` LIVE on the placer worker, not from a
plan-thread snapshot: the values may move between two reads inside one snapshot; the epoch check and the discard rule cover a moved epoch, a torn read inside ONE snapshot is accepted
(a shadow figure, nothing executes from it). ``G`` in the line = the levels P PAYS (mapped + floor(P / level)), derived, never a grant.

Stufe 2+4, FIRST SLICE (``FLLIPER_FORMHP_PLACER_EXEC``, default ON): the ring's CPU park (``_ring_moves``) asks :func:`cpu_park_allowed` before it takes a CPU row -- 18:43.
The answer is the placer's P of the 5090 (NVML at the event): when P pays one more row than is mapped (G derived > mapped) the
expert stays -- 5090 experts only, bounded by the ring's own host-defer window. NOT in this slice: the Soll-driven ascents into free rows, the replacement of the pair planner / ring target / EWMA by the arrival buffer (design Stufe 2+4 proper).

Fremdprojekte: nothing to take -- see the design's table F (Basalt rank_swaps/adapt: the gates are taken from the repo's own port; EPLB / vLLM / SGLang / DeepSpeed / MoE-Infinity /
HybriMoE / ktransformers / Tutel / FlexMoE: equal ranks or no multi-stage capacity per card; the core is a sort and a cut per layer).
"""

from __future__ import annotations

import logging
import math
import os
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-PLATZ"
FE_NAME = "placer-shadow"

#: after this many discarded results in a row the next one is printed marked ``veraltet=1``
MAX_DISCARDS = 2
#: the D entries tracked for the ascent-time instrument (entry into the faster Soll stage -> arrival there)
SINCE_CAP = 4096
#: the reasons, in output order
REASONS = ("aufstieg-frei", "tausch-voll", "abstieg", "abstieg-cpu", "puffer-zwang", "leihe-zwang", "zeile-fehlt")


def enabled() -> bool:
    """``FLLIPER_FORMHP_PLACER`` (default ON): a Form B EnvBool (environ.py), the variable itself when the env layer is not up."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PLACER.get())
    except Exception:  # noqa: BLE001
        raw = str(os.environ.get("FLLIPER_FORMHP_PLACER", "") or "").strip().lower()
        return True if not raw else raw not in ("0", "false", "off", "no")


def same_input_s() -> float:
    """``FLLIPER_FORMHP_PLACER_SAME_INPUT_S`` (default 1.0): a job with the same input as the last computed one does not compute again within this
    many seconds (nemochonk-1222, the idle brake); <= 0 = off."""
    try:
        from flliper.srt.environ import envs

        return max(0.0, float(envs.FLLIPER_FORMHP_PLACER_SAME_INPUT_S.get()))
    except Exception:  # noqa: BLE001
        try:
            return max(0.0, float(str(os.environ.get("FLLIPER_FORMHP_PLACER_SAME_INPUT_S", "1.0") or "1.0")))
        except ValueError:
            return 0.0


def line_only_s(driver: Any) -> float:
    """nemochonk-1222: the seconds between two computations while nothing but the FORMHP-PLATZ line reads the result, 0 = every hard event may compute.
    The readers are the old pair planner (:func:`decide_source`) and the ring's CPU park (:func:`cpu_park_allowed`); neither runs beside the buffer-swap
    executor (``CascadeSwapDriver._advance`` returns behind its tick), which decides from its own live inputs. ``FLLIPER_FORMHP_PLACER_LINE_S`` (60)."""
    if getattr(driver, "_bufswap", None) is None:
        return 0.0
    try:
        from flliper.srt.environ import envs

        return max(0.0, float(envs.FLLIPER_FORMHP_PLACER_LINE_S.get()))
    except Exception:  # noqa: BLE001
        try:
            return max(0.0, float(str(os.environ.get("FLLIPER_FORMHP_PLACER_LINE_S", "60") or "60")))
        except ValueError:
            return 60.0


def input_signature(snap: "Snapshot") -> Optional[Tuple[Any, ...]]:
    """What decides the Soll beside the heat: the mode, the tier table, the mapped rows, the lent and standby rows, the job in flight, the static
    tiers, the buffer rows, G per card and the waiting seat. Equal signatures = the same placement question (the heat alone drifts slowly: the brake
    refreshes after ``same_input_s``). None = not comparable (the brake stays out)."""
    try:
        return (snap.mode, hash(np.ascontiguousarray(snap.tier_of).tobytes()),
                tuple(sorted((int(t), hash(np.ascontiguousarray(r).tobytes())) for t, r in snap.rows.items())),
                hash(np.ascontiguousarray(snap.lent).tobytes()) if snap.lent is not None else 0,
                tuple(sorted((int(t), hash(np.ascontiguousarray(r).tobytes())) for t, r in (snap.standby or {}).items())),
                tuple(sorted((int(k[0]), int(k[1]), int(v)) for k, v in snap.inflight.items())),
                tuple(sorted(int(t) for t in snap.static_tiers)), int(snap.buffer_rows),
                tuple(sorted((int(c), int(gb), int(gm)) for c, (gb, gm) in snap.g.items())), bool(snap.seat_waiting))
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Stage:
    """One stage of the speed order: a GPU card (``tier`` its tier code, ``card`` its Hauptverteiler card number) or the CPU (``card`` None, last)."""

    name: str
    tier: int
    card: Optional[int]
    #: nemochonk-1222: stages with the same pool number form ONE pool -- the Soll
    #: reads no order between them (two 3080s of one link rate); None = a pool of its own (every stage before)
    pool: Optional[int] = None

    @property
    def gpu(self) -> bool:
        return self.card is not None


def _pools(stages: Sequence[Stage]) -> List[List[int]]:
    """The GPU stages grouped into pools: consecutive stages (speed order) of one non-None ``pool`` number are one pool."""
    out: List[List[int]] = []
    for i, st in enumerate(stages):
        if out and st.pool is not None and stages[out[-1][-1]].pool == st.pool:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def _rank_in_layer(key: np.ndarray, first: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Per layer: the rank of every expert by ``key`` (hottest 0), ``first`` before the others on an exact tie, then the lower id."""
    L, E = key.shape
    order = np.lexsort((ids, ~first, -key), axis=-1)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(E, dtype=order.dtype), (L, E)), axis=1)
    return rank


@dataclass
class Snapshot:
    """What one computation reads -- copies, nothing shared with the scheduler thread."""

    epoch: int
    mode: str                                   # "decode" | "prefill"
    heat: np.ndarray                            # [L, E] float64
    tier_of: np.ndarray                         # [L, E] int
    stages: Tuple[Stage, ...]                   # speed order, CPU last
    rows: Dict[int, np.ndarray]                 # tier code -> [L] mapped rows (GPU stages)
    lent: np.ndarray                            # [L] rows the lent room holds on the first stage (0 in decode)
    inflight: Dict[Tuple[int, int], int]        # (l, e) -> destination tier code
    static_tiers: frozenset = frozenset()
    hyst: float = 0.25
    min_gain: float = 4.0
    z: float = 3.0
    buffer_rows: int = 1
    p_mib: Dict[int, Optional[float]] = field(default_factory=dict)       # card -> P (None = unreadable)
    p_parts: Dict[int, str] = field(default_factory=dict)                 # card -> how P came about (for the line's ``terms``)
    g: Dict[int, Tuple[int, int]] = field(default_factory=dict)           # card -> (levels granted, levels mapped)
    events: Tuple[Tuple[str, int], ...] = ()
    t_snap: float = 0.0
    snap_ms: float = 0.0
    missing: Tuple[str, ...] = ()
    seat_waiting: bool = False
    #: nemochonk-1222: tier code -> [L] rows of that card held as the STANDBY of a lent expert (formhp_lend_rows: the 3080 row that keeps the bytes of
    #: an expert lent to the 5090; the give-back lands on it, the exchange places nothing there) -- no free row, no capacity
    standby: Dict[int, np.ndarray] = field(default_factory=dict)


@dataclass
class Result:
    snap_epoch: int
    mode: str
    stages: Tuple[Stage, ...]
    soll: np.ndarray                            # [L, E] stage index (len(stages)-1 = CPU); fixed / static experts keep their Ist
    ist: np.ndarray                             # [L, E] stage index, -1 = outside every stage (a static tier)
    d_layer: np.ndarray                         # D: layer, expert, from stage, to stage, value (value-ordered)
    d_expert: np.ndarray
    d_from: np.ndarray
    d_to: np.ndarray
    d_value: np.ndarray
    reasons: Dict[str, int]
    soll_count: List[int]
    ist_count: List[int]
    k_sum: List[int]
    r_sum: List[int]
    out_share: float                            # share of the lookups on experts OUTSIDE their Soll stage
    heat_total: float
    compute_ms: float = 0.0
    wait_ms: float = 0.0
    events: Tuple[Tuple[str, int], ...] = ()
    p_mib: Dict[int, Optional[float]] = field(default_factory=dict)
    p_parts: Dict[int, str] = field(default_factory=dict)
    g: Dict[int, Tuple[int, int]] = field(default_factory=dict)
    t_snap: float = 0.0
    snap_ms: float = 0.0
    missing: Tuple[str, ...] = ()
    seat_waiting: bool = False
    veraltet: bool = False


# ---------------------------------------------------------------------------------------------------------------------------
# the pure Soll computation
# ---------------------------------------------------------------------------------------------------------------------------
def bonus(h: np.ndarray, hyst: float, min_gain: float, z: float) -> np.ndarray:
    """The cascade's gates as the bonus a SITTING expert gets against a challenger for its stage: the challenger must be hotter by the relative hysteresis AND the absolute
    ``min_gain`` AND z Poisson sigmas (``h_c - h_v >= z*sqrt(h_c+h_v)``, h_c ~ h_v): the largest of the three is added to the sitting expert's heat."""
    h = np.maximum(np.asarray(h, dtype=np.float64), 0.0)
    return np.maximum(np.maximum(float(hyst) * h, float(min_gain)), float(z) * np.sqrt(2.0 * h))


def _lut(stages: Sequence[Stage], size: int) -> np.ndarray:
    """tier code -> stage index; every code that is no stage (a LENT tier, an unknown code) reads as the CPU stage."""
    lut = np.full(max(size, 1), len(stages) - 1, np.int64)
    for i, st in enumerate(stages):
        if 0 <= st.tier < lut.size:
            lut[st.tier] = i
    return lut


def solve(snap: Snapshot) -> Result:
    """Soll and D from one snapshot. Pure; O(L * stages) numpy sorts of E experts."""
    t0 = time.perf_counter()
    H = np.asarray(snap.heat, dtype=np.float64)
    T = np.asarray(snap.tier_of).astype(np.int64)
    L, E = H.shape
    stages = snap.stages
    ns = len(stages)
    ncpu = ns - 1
    ngpu = ns - 1
    size = int(max(int(T.max()) if T.size else 0, max((s.tier for s in stages), default=0), max(snap.static_tiers, default=0))) + 2
    lut = _lut(stages, size)
    ist = lut[np.minimum(T, size - 1)]
    fixed = np.zeros((L, E), bool)
    for t in snap.static_tiers:
        fixed |= T == int(t)
    ist = np.where(fixed, -1, ist)
    # the experts in flight sit at their destination: not placed again, they take one row of the destination stage
    inflight = np.zeros((L, E), bool)
    dest = np.full((L, E), -1, np.int64)
    for (l, e), dt in snap.inflight.items():
        if 0 <= l < L and 0 <= e < E:
            inflight[l, e] = True
            dest[l, e] = int(lut[min(int(dt), size - 1)])
    # capacities
    R = np.zeros((ngpu, L), np.int64)
    for s, st in enumerate(stages[:ngpu]):
        r = snap.rows.get(st.tier)
        if r is not None:
            R[s, : len(r)] = np.asarray(r, np.int64)[:L]
    V = np.zeros((ngpu, L), np.int64)
    if ngpu and snap.lent is not None and len(snap.lent):
        V[0, : len(snap.lent)] = np.asarray(snap.lent, np.int64)[:L]
    B = int(snap.buffer_rows)
    # nemochonk-1222 (d980a03d27: "aufstieg-frei:488" on p0 = the standby rows of the experts lent to the 5090, ascents p1 -> p0 the exchange never
    # makes, the same D recomputed 58 times a second): a lent expert's standby row is taken -- it holds the expert's bytes for the give-back
    S = np.zeros((ngpu, L), np.int64)
    for s, st in enumerate(stages[:ngpu]):
        sb = (snap.standby or {}).get(st.tier)
        if sb is not None:
            S[s, : len(sb)] = np.asarray(sb, np.int64)[:L]
    occ = np.zeros((ngpu, L), np.int64)
    for s in range(ngpu):
        occ[s] = np.count_nonzero(ist == s, axis=1)
    K = np.maximum(R - B - V - S, 0)
    for s in range(ngpu):
        occ_fl = np.count_nonzero(inflight & (dest == s), axis=1)
        K[s] = np.maximum(K[s] - occ_fl, 0)
    # --- fill: per STAGE over all layers at once (BLOCKER B of the review: no python loop over L x stages) ---------------------------------------------
    soll = ist.copy()
    free_cand = ~fixed & ~inflight
    soll = np.where(free_cand, ncpu, np.where(inflight, dest, soll))
    remaining = free_cand.copy()
    ids = np.broadcast_to(np.arange(E, dtype=np.int64), (L, E))
    bon = bonus(H, snap.hyst, snap.min_gain, snap.z)
    for grp in _pools(stages[:ngpu]):
        if len(grp) == 1:
            s = grp[0]
            k = K[s]                                                        # [L] rows the stage takes in each layer
            if not k.any():
                continue
            sit = ist == s
            key = np.where(remaining, H + np.where(sit, bon, 0.0), -np.inf)
            # order per layer: hottest first (key), a sitting expert before a challenger on an exact tie, then the lower id
            sel = remaining & (_rank_in_layer(key, sit, ids) < k[:, None])
            soll[sel] = s
            remaining &= ~sel
            continue
        # nemochonk-1222 (3966f2b9c4: D=6033 per snapshot, largely the two 3080s ORDERED by tier id -- moves partner <-> partner the exchange has no path
        # for and that buy nothing between equal cards): a POOL of equal stages takes its rows' worth of the hottest (a sitter anywhere in the pool with
        # the hysteresis bonus); a selected sitter stays on its own stage (up to that stage's rows), a newcomer fills the pool's free rows in pool order
        kP = np.sum(np.stack([K[s] for s in grp]), axis=0)
        if not kP.any():
            continue
        sitP = np.isin(ist, np.asarray(grp, np.int64))
        key = np.where(remaining, H + np.where(sitP, bon, 0.0), -np.inf)
        selP = remaining & (_rank_in_layer(key, sitP, ids) < kP[:, None])
        taken = np.zeros_like(selP)
        free = []
        for s in grp:
            sit_s = selP & (ist == s)
            keep = sit_s & (_rank_in_layer(np.where(sit_s, key, -np.inf), sit_s, ids) < K[s][:, None])
            soll[keep] = s
            taken |= keep
            free.append(np.maximum(K[s] - np.count_nonzero(keep, axis=1), 0))
        new = selP & ~sitP
        r_new = _rank_in_layer(np.where(new, key, -np.inf), np.zeros_like(new), ids)
        lo = np.zeros(L, np.int64)
        for s, f in zip(grp, free):
            hi = lo + f
            put = new & (r_new >= lo[:, None]) & (r_new < hi[:, None])
            soll[put] = s
            taken |= put
            lo = hi
        remaining &= ~taken
    # --- D --------------------------------------------------------------------------------------------------------------------
    moved = ~fixed & ~inflight & (soll != ist)
    if snap.mode == "prefill":
        moved &= (ist == 0) & (soll > 0)            # Auflage 2.6: in a prefill only the room victims (off the 5090), never an ascent
    dl, de = np.nonzero(moved)
    df, dt_ = ist[dl, de], soll[dl, de]
    dv = H[dl, de] * (df - dt_).astype(np.float64)    # value = heat x (price(from) - price(to)); the price is the stage ORDINAL (the Soll hangs on the rank, not on amounts)
    o = np.argsort(-dv, kind="stable")
    dl, de, df, dt_, dv = dl[o], de[o], df[o], dt_[o], dv[o]
    reasons: Dict[str, int] = {k: 0 for k in REASONS}
    up = dt_ < df
    if up.any():
        key = dt_[up] * L + dl[up]
        cnt = np.bincount(key, minlength=ngpu * L).reshape(ngpu, L)
        free_nb = np.maximum(R - occ - B - S, 0)
        frei = np.minimum(cnt, free_nb)
        reasons["aufstieg-frei"] = int(frei.sum())
        reasons["tausch-voll"] = int((cnt - frei).sum())
    dn = ~up
    reasons["abstieg-cpu"] = int(np.count_nonzero(dn & (dt_ == ncpu)))
    reasons["abstieg"] = int(np.count_nonzero(dn & (dt_ != ncpu)))
    lend_over = np.maximum(occ - (R - V), 0)
    buf_forced = np.maximum(occ - (R - V - B), 0) - lend_over
    reasons["puffer-zwang"] = int(np.maximum(buf_forced, 0).sum())
    reasons["leihe-zwang"] = int(lend_over.sum())
    g_gap = 0
    for c, (gb, gm) in snap.g.items():
        g_gap += max(0, int(gb) - int(gm))
    reasons["zeile-fehlt"] = int(g_gap)
    base = ~fixed
    tot = float(H[base].sum())
    out_share = (float(H[moved].sum()) / tot) if tot > 0.0 else 0.0
    soll_count = [int(np.count_nonzero((soll == s) & base)) for s in range(ns)]
    ist_count = [int(np.count_nonzero((ist == s) & base)) for s in range(ns)]
    k_sum = [int(K[s].sum()) for s in range(ngpu)]
    r_sum = [int(R[s].sum()) for s in range(ngpu)]
    return Result(snap_epoch=snap.epoch, mode=snap.mode, stages=stages, soll=soll, ist=ist, d_layer=dl, d_expert=de, d_from=df, d_to=dt_, d_value=dv, reasons=reasons,
                  soll_count=soll_count, ist_count=ist_count, k_sum=k_sum, r_sum=r_sum, out_share=out_share, heat_total=tot,
                  compute_ms=(time.perf_counter() - t0) * 1e3, events=snap.events, p_mib=dict(snap.p_mib), p_parts=dict(snap.p_parts), g=dict(snap.g),
                  t_snap=snap.t_snap, snap_ms=snap.snap_ms, missing=snap.missing, seat_waiting=snap.seat_waiting)


# ---------------------------------------------------------------------------------------------------------------------------
# the line
# ---------------------------------------------------------------------------------------------------------------------------
def _f(v: Optional[float]) -> str:
    return "?" if v is None else f"{float(v):.0f}"


def routes_of(r: Result) -> List[Tuple[str, int]]:
    """nemochonk-1222: the moves of D per route ``from>to`` (stage names), most first -- 3966f2b9c4's D=6033 printed
    only auf / ab, so which part the exchange can carry (5090 <-> a partner) and which it cannot (partner <-> partner: no path) was an estimate."""
    n = int(len(r.d_layer))
    if not n:
        return []
    pairs = np.stack([np.asarray(r.d_from, np.int64), np.asarray(r.d_to, np.int64)])
    uniq, cnt = np.unique(pairs, axis=1, return_counts=True)
    out = [(f"{r.stages[int(a)].name}>{r.stages[int(b)].name}", int(c)) for (a, b), c in zip(uniq.T, cnt)]
    out.sort(key=lambda x: (-x[1], x[0]))
    return out


def format_line(r: Result, epoch: int) -> str:
    """One FORMHP-PLATZ line: event(s), mode, epoch, cost, per card P / G / K / Soll vs Ist, per stage counts, |D|, D per route and the reasons."""
    ev = "+".join(f"{n}x{c}" if c > 1 else n for n, c in r.events) or "-"
    cards = []
    for s, st in enumerate(r.stages):
        if st.gpu:
            P = r.p_mib.get(int(st.card))
            g = r.g.get(int(st.card))
            gs = f"{g[0]}/{g[1]}" if g is not None else "-"
            cards.append(f"{st.card}:{st.name}[P={_f(P)} G={gs} R={r.r_sum[s]} K={r.k_sum[s]} ist={r.ist_count[s]} soll={r.soll_count[s]} d={r.soll_count[s] - r.ist_count[s]:+d}]")
        else:
            cards.append(f"cpu[ist={r.ist_count[s]} soll={r.soll_count[s]} d={r.soll_count[s] - r.ist_count[s]:+d}]")
    ups = int(np.count_nonzero(r.d_to < r.d_from))
    n = int(len(r.d_layer))
    why = ",".join(f"{k}:{r.reasons.get(k, 0)}" for k in REASONS)
    parts = sorted({v for v in r.p_parts.values() if v})
    top = ""
    if n:
        top = " top=" + ";".join(f"L{int(r.d_layer[i])}/e{int(r.d_expert[i])}:{r.stages[int(r.d_from[i])].name}>{r.stages[int(r.d_to[i])].name}" for i in range(min(3, n)))
    return (f"{MARK} ereignis={ev} modus={r.mode} epoche={epoch} rechen_ms={r.compute_ms:.2f} snap_ms={r.snap_ms:.2f} wait_ms={r.wait_ms:.1f} veraltet={int(r.veraltet)} "
            f"karten={' '.join(cards)} D={n} (auf={ups} ab={n - ups}) wege={{{','.join(f'{k}:{v}' for k, v in routes_of(r)) or '-'}}} gruende={{{why}}} "
            f"ausser_soll_lookups={r.out_share:.3f} hitze_summe={r.heat_total:.0f}"
            f"{' sitz_warter=1' if r.seat_waiting else ''} terms=[{';'.join(parts) or '-'}]{top}"
            f"{(' fehlt=' + ','.join(r.missing)) if r.missing else ''}{decide_text()}")


# ---------------------------------------------------------------------------------------------------------------------------
# the live Placer: events -> one computation at a plan boundary -> the line
# ---------------------------------------------------------------------------------------------------------------------------
def _pct(v: Sequence[float], q: float) -> float:
    if not v:
        return 0.0
    s = sorted(v)
    return float(s[min(len(s) - 1, int(round(q * (len(s) - 1))))])


class Placer:
    """Events -> ONE job on the placer's OWN worker thread -> the line. The scheduler thread only counts events and, at a plan boundary, hands the DRIVER REFERENCE over (O(1)) and looks at
    ``fut.done()``; the copies, NVML / cudaMemGetInfo, :func:`solve`, the epoch check, the line, the ascent tracking and the FEATURE-EFFECT all run in the job (review of fd639e9981,
    BLOCKERs A + B: before, the snapshot and the NVML reads ran on the scheduler thread in the round path and the job took the cascade's ONE plan worker before the real plans)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pool: Any = None
        self.reset()

    def reset(self) -> None:
        self.epoch = 0
        self.pending: Counter = Counter()          # HARD events since the last hand-over
        self.soft: Counter = Counter()             # SOFT events since the last hand-over (heat edges, refused): collected, printed with the next hard event, they NEVER trigger
        self.fut: Any = None
        self.discards = 0
        self.counters: Counter = Counter()
        self.compute_ms: deque = deque(maxlen=512)
        self.snap_ms: deque = deque(maxlen=512)
        self.wait_ms: deque = deque(maxlen=512)
        self.sched_ms: deque = deque(maxlen=2048)  # the scheduler thread's own cost of ``step`` (hand-over / done check) -- must stay ~0
        self.since: Dict[Tuple[int, int], Tuple[int, float]] = {}
        self.arrive_ms: deque = deque(maxlen=512)
        self.last: Optional[Result] = None
        self.said_on = False
        self.lines: List[str] = []                 # tests read the lines here when ``keep_lines``
        self.keep_lines = 0
        self.last_inv_sig: Optional[int] = None
        self.sync = False                          # tests: run the job inline on the caller (production never)
        self._sig: Optional[Tuple[Any, ...]] = None   # nemochonk-1222: the input of the last computed result and when (the idle brake)
        self._sig_t = 0.0
        self._line_t: Optional[float] = None       # nemochonk-1222: when the last line was written (or stood unchanged) -- the cadence while nothing else reads

    # -- events (any thread, O(1)) -------------------------------------------------------------------------------------------
    def note_event(self, name: str) -> None:
        """A HARD event (commit, pass_end, grow, shrink, seat, mapup_commit, refused, static, request_end ...) wakes the placer at the next plan boundary."""
        if not enabled():
            return
        with self._lock:
            self.counters["events"] += 1
            self.pending[str(name)] += 1
            self.epoch += 1

    def note_soft(self, name: str) -> None:
        """A SOFT event (a refused job: ``_ring_launch`` / ``_nack_drop`` can repeat at every boundary; review 2, C rest) is only COLLECTED -- printed as ``name=n`` with the next hard
        event, never a trigger."""
        if not enabled():
            return
        with self._lock:
            self.soft[str(name)] += 1
            self.counters[f"soft_{name}"] += 1

    def note_heat(self, inv_sig_total: int) -> None:
        """The plan thread: a CHANGE of the significant inversions is only COLLECTED (``heat`` in the soft book, printed as information) -- it never triggers a computation: at
        ``adapt_every`` 1 it changes at almost every plan, which made the shadow run at the plan's cadence (review BLOCKER C)."""
        v = int(inv_sig_total)
        if self.last_inv_sig is None or v != self.last_inv_sig:
            self.last_inv_sig = v
            self.note_soft("heat")
            self.counters["heat_edges"] += 1

    # -- the plan boundary (scheduler thread): O(1) --------------------------------------------------------------------------------
    def step(self, driver: Any, snapshot_fn: Optional[Callable[[Any, int, Tuple[Tuple[str, int], ...]], Optional[Snapshot]]] = None) -> bool:
        """Never raises into the round. A finished job is dropped (its exception counted); with HARD events pending and no job running ONE job is handed over. The cascade calls it at
        ``grant()`` (right AFTER the verify replay launch: the card works, the woken thread's GIL burst overlaps the GPU window), at the end of ``tick(grant=True)`` and on the idle advance --
        never at the head of the pre-replay stretch (formhp_swap_cascade.py ``tick``: a thread woken there took the GIL, ``v_tick`` 2.0-2.4 ms per round). -> True when handed over."""
        t0 = time.perf_counter()
        try:
            if not enabled():
                return False
            if not self.said_on:
                self._say_on()
            f = self.fut
            if f is not None:
                if not f.done():
                    return False
                self.fut = None
                exc = f.exception() if hasattr(f, "exception") else None
                if exc is not None:
                    self._failed(exc)
            if not self.pending:
                return False
            if _prefill_open():
                # formhp-placer-1113 (ZP5B5x, decision 14.11., boot bc02f4fa33_1113_213437: "ereignis=commit+refused modus=prefill ... 0:5090[P=-656 ...]" lines): the heat exchange / the placer plans in the DECODE only
                # (no exchange outside the decode; the prefill's lent room is not its topic) -- no job, no line, no snapshot while a prefill chain is open; the pending events stay and the
                # first decode boundary hands them over. Counted (``skipped_prefill``), never a decision.
                self.counters["skipped_prefill"] += 1
                return False
            line_s = line_only_s(driver)
            if line_s > 0.0 and self._line_t is not None and time.monotonic() - self._line_t < line_s:
                # nemochonk-1222: the buffer-swap executor makes the exchange -- nothing reads this result but the line. No snapshot, no solve, no interpreter
                # time on the worker; the events stay pending and are counted in the next line
                self.counters["skipped_line_only"] += 1
                return False
            with self._lock:
                events = tuple(sorted(self.pending.items()))
                self.pending.clear()
                ep = self.epoch
                soft = tuple(sorted(self.soft.items()))
                self.soft.clear()
            events = events + soft
            self.counters["computed"] += 1
            t_hand = time.perf_counter()
            if self.sync:
                self._job(driver, ep, events, t_hand, snapshot_fn)
                return True
            self.fut = self._worker(getattr(driver, "device", None)).submit(self._job, driver, ep, events, t_hand, snapshot_fn)
            return True
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self._failed(exc)
            self.fut = None
            return False
        finally:
            self.sched_ms.append((time.perf_counter() - t0) * 1e3)

    def _worker(self, device: Any = None) -> Any:
        """The placer's OWN single worker (never the cascade's plan worker: that one carries the aux / pair plans of the heat exchange). Its initializer sets the HOST CARD
        (``driver.device``, as the staging worker does, formhp_swap_cascade.py ``_worker``): ``mem_get_info()`` without a device reads the thread's current device, and a new thread
        starts on device 0 -- which would open a primary context there behind the Hauptverteiler's back (review 2)."""
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor

            def _pin() -> None:
                try:
                    import torch

                    if device is not None and torch.cuda.is_available() and getattr(device, "type", "") == "cuda":
                        torch.cuda.set_device(device)
                except Exception:  # noqa: BLE001 -- the first read then names the card it read
                    pass
                try:
                    from flliper.srt.layers.moe.formhp_cpu_tier import pin_background_thread

                    pin_background_thread("formhp-placer")
                except Exception:  # noqa: BLE001 -- placement is an optimisation
                    pass

            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="formhp-placer", initializer=_pin)
        return self._pool

    def _failed(self, exc: BaseException) -> None:
        self.counters["failed"] += 1
        if not self.counters["failed_said"]:
            self.counters["failed_said"] = 1
            logger.warning("%s job failed (%s: %s): the shadow stays silent for this event, the plan is unaffected (named once)", MARK, type(exc).__name__, exc)

    # -- the job (placer worker thread) --------------------------------------------------------------------------------------------
    def _job(self, driver: Any, ep: int, events: Tuple[Tuple[str, int], ...], t_hand: float,
             snapshot_fn: Optional[Callable[..., Optional[Snapshot]]]) -> None:
        try:
            fn = snapshot_fn if snapshot_fn is not None else snapshot_from_driver
            snap = fn(driver, ep, events)
            if snap is None:
                self.counters["no_snapshot"] += 1
                return
            self.snap_ms.append(snap.snap_ms)
            # nemochonk-1222 (the idle brake): the same input as the last computed result within same_input_s -> no computation, no line;
            # the last result stands for this epoch too (the decide path's age rule reads its epoch)
            sig = input_signature(snap)
            brake = same_input_s()
            now = time.monotonic()
            last = self.last
            if (brake > 0.0 and sig is not None and last is not None and sig == self._sig and now - self._sig_t < brake
                    and last.mode == snap.mode):
                self.counters["skipped_same_input"] += 1
                last.snap_epoch = max(int(last.snap_epoch), int(ep))
                self._line_t = now
                return
            res = solve(snap)
            res.wait_ms = max(0.0, (time.perf_counter() - t_hand) * 1e3 - res.compute_ms - snap.snap_ms)
            stale = res.snap_epoch != self.epoch
            if stale and self.discards < MAX_DISCARDS:
                self.discards += 1
                self.counters["stale"] += 1
                # the events that moved the epoch are pending: the next plan boundary hands a fresh job over (``pending`` is never empty then)
                return
            res.veraltet = bool(stale)
            if stale:
                self.counters["stale_published"] += 1
            self.discards = 0
            self._publish(res)
            self._sig, self._sig_t = sig, now
            self._line_t = now       # at the line, not at the hand-over: a discarded (stale) result does not cost a whole cadence
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self._failed(exc)

    def _publish(self, r: Result) -> None:
        self.last = r
        self.counters["lines"] += 1
        self.compute_ms.append(r.compute_ms)
        self.wait_ms.append(r.wait_ms)
        line = format_line(r, r.snap_epoch)
        logger.info(line)
        if self.keep_lines:
            self.lines.append(line)
            del self.lines[: max(0, len(self.lines) - self.keep_lines)]
        if r.mode == "decode":                    # only a decode line counts for the effect: the prefill lend is never the heat exchange's topic
            self._track_ascents(r)
            self._observe(r)
        else:
            self.counters["lines_prefill"] += 1

    def _track_ascents(self, r: Result) -> None:
        """Ascent time per expert (a measurement, no decision): from the first result that wants it on a FASTER stage to the first result in which it sits there."""
        now = time.perf_counter()
        n_up = int(np.count_nonzero(r.d_to < r.d_from))
        cur = set()
        if n_up:
            idx = np.flatnonzero(r.d_to < r.d_from)[:SINCE_CAP]
            for i in idx:
                k = (int(r.d_layer[i]), int(r.d_expert[i]))
                cur.add(k)
                if k not in self.since and len(self.since) < SINCE_CAP:
                    self.since[k] = (int(r.d_to[i]), now)
        for k in [k for k in self.since if k not in cur]:
            to, t0 = self.since.pop(k)
            l, e = k
            if 0 <= l < r.ist.shape[0] and 0 <= e < r.ist.shape[1] and int(r.ist[l, e]) == to:
                self.arrive_ms.append((now - t0) * 1e3)
                self.counters["arrived"] += 1
            else:
                self.counters["dropped_want"] += 1

    def _observe(self, r: Result) -> None:
        try:
            from flliper.srt import feature_effect as fe

            register_fe(fe)
            fe.set_active(FE_NAME, 1)
            fe.observe(FE_NAME, float(r.out_share), "out_share")
            fe.observe(FE_NAME, float(len(r.d_layer)), "d_total")
            fe.observe(FE_NAME, float(r.compute_ms), "compute_ms")
            fe.observe(FE_NAME, float(r.snap_ms), "snap_ms")
            fe.observe(FE_NAME, float(r.wait_ms), "wait_ms")
            if self.sched_ms:
                fe.observe(FE_NAME, float(self.sched_ms[-1]), "sched_ms")
            fe.count(FE_NAME, "lines", 1.0)
            fe.observe(FE_NAME, float(r.out_share), "metric")
        except Exception:  # noqa: BLE001 -- an instrument
            pass

    def _say_on(self) -> None:
        self.said_on = True
        logger.info("%s on (Stufe 1 + 2/4 of the central placer; ZP6B5x: the decode's pair plan takes its candidates from this Soll, FLLIPER_FORMHP_PLACER_DECIDES=0 = the old LFU source; exec= / moves_done= / moves_refused= on every line): the Soll stage of every expert from the decode heat and the card rooms "
                    "(P per card from NVML at the event), the difference D to the Ist, per card P / G / K / Soll vs Ist; the executor reads D at every plan boundary (DecideSource), nothing is executed here. HARD events (no clock): "
                    "pass_start pass_end room_landed seat request_end grow shrink mapup_commit commit static -- the heat's inversion edges and refused jobs are only collected (heat=n refused=n); one job at a plan "
                    "boundary on the placer's OWN worker thread (snapshot, NVML, solve, line: nothing but the O(1) hand-over on the scheduler thread, sched_ms), submitted AFTER the verify replay "
                    "launched (grant) -- never at the head of the pre-replay stretch; a result whose epoch moved is "
                    "discarded (max %d in a row). FEATURE-EFFECT %s counts decode lines only; FORMHP-SWAP-SUMMARY ends with platz=. FLLIPER_FORMHP_PLACER=0 switches it off (bisect / A-B of "
                    "the round wall and stale_answer)", MARK, MAX_DISCARDS, FE_NAME)

    # -- the summary tail --------------------------------------------------------------------------------------------------------
    def summary_text(self) -> str:
        c = self.counters
        r = self.last
        d = len(r.d_layer) if r is not None else 0
        return (f" platz=events:{int(c['events'])},heat_edges:{int(c['heat_edges'])},computed:{int(c['computed'])},lines:{int(c['lines'])},prefill_lines:{int(c['lines_prefill'])},"
                f"stale:{int(c['stale'])},stale_published:{int(c['stale_published'])},no_snapshot:{int(c['no_snapshot'])},failed:{int(c['failed'])},"
                f"sched_ms_p50/p99:{_pct(self.sched_ms, 0.5):.3f}/{_pct(self.sched_ms, 0.99):.3f},"
                f"rechen_ms_p50/p99:{_pct(self.compute_ms, 0.5):.2f}/{_pct(self.compute_ms, 0.99):.2f},snap_ms_p50/p99:{_pct(self.snap_ms, 0.5):.2f}/{_pct(self.snap_ms, 0.99):.2f},"
                f"wait_ms_p50:{_pct(self.wait_ms, 0.5):.1f},D:{d},aufstieg_ms_p50/p90:{_pct(self.arrive_ms, 0.5):.0f}/{_pct(self.arrive_ms, 0.9):.0f}(n={int(c['arrived'])},verworfen={int(c['dropped_want'])}) prefill_skipped={int(c['skipped_prefill'])} same_input={int(c['skipped_same_input'])} "
                f"line_only={int(c['skipped_line_only'])}")


PLACER = Placer()


def note_event(name: str) -> None:
    """The one entry the other modules call. Never raises."""
    try:
        PLACER.note_event(name)
    except Exception:  # noqa: BLE001
        pass


def note_soft(name: str) -> None:
    """A SOFT event (collected, never a trigger). Never raises."""
    try:
        PLACER.note_soft(name)
    except Exception:  # noqa: BLE001
        pass


def note_heat(inv_sig_total: int) -> None:
    """The plan thread's heat edge (collected only). Never raises."""
    try:
        PLACER.note_heat(inv_sig_total)
    except Exception:  # noqa: BLE001
        pass


def step(driver: Any) -> bool:
    """The scheduler thread, once per plan: O(1). Never raises."""
    try:
        return PLACER.step(driver)
    except Exception:  # noqa: BLE001
        return False


def summary_text() -> str:
    try:
        return (PLACER.summary_text() + park_text()) if enabled() else " platz=off"
    except Exception:  # noqa: BLE001
        return ""


def reset_for_tests() -> None:
    PLACER.reset()
    PARK.clear()
    DECIDE.clear()
    _HOST_WAIT["since"] = None


# ---------------------------------------------------------------------------------------------------------------------------
# Stufe 2+4, first slice: the NVML check BEFORE a CPU park (18:43)
# ---------------------------------------------------------------------------------------------------------------------------
def exec_on() -> bool:
    """``FLLIPER_FORMHP_PLACER_EXEC`` (default ON; needs ``FLLIPER_FORMHP_PLACER``): the first executing slice of the placer -- the ring's CPU park asks the placer first."""
    if not enabled():
        return False
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PLACER_EXEC.get())
    except Exception:  # noqa: BLE001
        raw = str(os.environ.get("FLLIPER_FORMHP_PLACER_EXEC", "") or "").strip().lower()
        return True if not raw else raw not in ("0", "false", "off", "no")


#: the park gate's book: asked / refused because a card has room (``refused_p``) / allowed with no figure (``unknown``) / allowed (``allowed``) / partner card with P but no growth path (``partner_p_no_row``)
PARK: Counter = Counter()


def _park_room(r: "Result") -> Tuple[Optional[str], str]:
    """(why a CPU park must wait or None, a text for the line): the 5090 has room for another row when its P pays at least one more level than is mapped (``G`` granted > mapped,
    P measured at the event: driver free - books - floor - KV top - the decided pass's price)."""
    g = r.g.get(0)
    p0 = r.p_mib.get(0)
    if p0 is None or g is None:
        return None, "p=?"
    if int(g[0]) > int(g[1]):
        return "5090", f"P0={p0:.0f} G={g[0]}/{g[1]}"
    return None, f"P0={p0:.0f} G={g[0]}/{g[1]}"


#: the bound of a refusal (seconds from the first refusal; the SAME brake the ring's own host defer uses, ``formhp_swap_cascade.RING_HOST_DEFER_S``, passed in by the call site)
_HOST_WAIT: Dict[str, Any] = {"since": None}

#: counting threshold ONLY (no decision hangs on it): a partner card whose P is at least this many MiB is counted ``partner_p_no_row`` -- about ONE 5090 level (126.6 MiB, the grain a card's rows
#: grow by); partners cannot grow rows yet (Stufe 7), the count says how much room sits where no row can be made
PARTNER_ROOM_NOTE_MIB = 128.0


def _request_surplus() -> None:
    """Ask for the surplus event at the next KV tick (the executor's ``_surplus_due``, the mechanism ``host_home_possible(request=True)`` uses): where the grow is MEASURED and done. Never raises."""
    try:
        from flliper.srt import formhp_kv_elastic as KE

        ex = KE.installed()
        if ex is not None:
            ex._surplus_due = "ring-park"
    except Exception:  # noqa: BLE001
        pass


def cpu_park_allowed(driver: Any, tier: int, layer: int, bound_s: float = 3.0, now: Optional[float] = None) -> bool:
    """The ring's CPU park of a 5090 expert (``_ring_moves``, plan thread) asks here BEFORE it takes a CPU row (18:43).
    ONLY for ``tier == TIER_HOST``: a partner card's park (3080 / V100) is NOT this question -- the 5090's room says nothing about a partner's free homes, and refusing it made ``no_spare`` and a
    stalled heat exchange (review 2, BLOCKER F). False = the 5090 has room for another row right now (the placer's P from NVML at the last event, G > mapped): the expert stays and the
    surplus event is requested (it measures and grows). BOUNDED like the ring's own host defer (``bound_s`` from the FIRST refusal, the window resets once the room is gone): G is DERIVED (what P
    pays), not a grant, so a refusal must not stand for ever -- after the bound the park is allowed as before (counted ``expired``). Without a Result or with an unreadable P the park is allowed
    (counted ``unknown``: no figure is ever invented). Never raises."""
    try:
        if not exec_on():
            return True
        PARK["asked"] += 1
        if int(tier) != 0:
            PARK["not_host"] += 1
            return True
        r = PLACER.last
        if r is None:
            PARK["unknown"] += 1
            return True
        why, txt = _park_room(r)
        _partner_room_note(r)
        if why is None:
            _HOST_WAIT["since"] = None
            PARK["allowed"] += 1
            return True
        t = time.monotonic() if now is None else float(now)
        if _HOST_WAIT["since"] is None:
            _HOST_WAIT["since"] = t
        if t - float(_HOST_WAIT["since"]) > float(bound_s):
            PARK["expired"] += 1
            return True
        _request_surplus()
        PARK["refused_p"] += 1
        n = PARK["refused_p"]
        if n <= 3 or (n & (n - 1)) == 0:
            logger.info("FORMHP-PLATZ-PARK CPU park of the 5090 expert (layer %d) REFUSED: the %s has room for another row (%s, Result %d events old, refused %d, at most %.1f s from the first): the "
                        "expert stays, the surplus event is requested (it measures and grows), the Soll puts it on a card (18:43; logged at the 1st-3rd and every power of two)",
                        int(layer), why, txt, max(0, PLACER.epoch - r.snap_epoch), n, float(bound_s))
        return False
    except Exception:  # noqa: BLE001 -- the gate never breaks the ring: allowed
        PARK["failed"] += 1
        return True


def _partner_room_note(r: "Result") -> None:
    """A partner card with P of at least ``PARTNER_ROOM_NOTE_MIB`` but no way to grow rows (Stufe 7): counted, so the boot says how much room sits where no row can be made. No refusal."""
    for st in r.stages:
        if st.gpu and int(st.card) != 0:
            p = r.p_mib.get(int(st.card))
            if p is not None and p >= PARTNER_ROOM_NOTE_MIB:
                PARK["partner_p_no_row"] += 1
                return


def park_text() -> str:
    c = PARK
    return (f" platz_park=asked:{int(c['asked'])},refused_p:{int(c['refused_p'])},allowed:{int(c['allowed'])},unknown:{int(c['unknown'])},"
            f"partner_p_no_row:{int(c['partner_p_no_row'])},expired:{int(c['expired'])},not_host:{int(c['not_host'])},failed:{int(c['failed'])}")


# ---------------------------------------------------------------------------------------------------------------------------
# FEATURE-EFFECT
# ---------------------------------------------------------------------------------------------------------------------------
def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    """An INSTRUMENT (no target yet -- the shadow executes nothing): the share of the decode lookups on experts that are NOT on their Soll stage, |D|, and the cost of the
    computation (plan-thread ms, scheduler-thread snapshot ms)."""
    smp, c = f.samples, f.counters

    def tail(k: str) -> str:
        v = smp.get(k, [])
        return f"last:{(v[-1] if v else 0.0):.3f},p50:{_pct(v, 0.5):.3f},p90:{_pct(v, 0.9):.3f},max:{(max(v) if v else 0.0):.3f}"

    ex = [f"out_share={tail('out_share')}", f"D={tail('d_total')}", f"compute_ms={tail('compute_ms')}", f"snap_ms={tail('snap_ms')}", f"wait_ms={tail('wait_ms')}",
          f"lines={int(c.get('lines', 0))}"]
    return "INFO", "instrument: Soll vs Ist of the central placer in the SHADOW (nothing is executed): share of the lookups outside the Soll stage, |D|, computation cost", " ".join(ex)


def register_fe(fe: Any) -> None:
    fe.register(FE_NAME, "out_share", 0.0, None, cost="one_numpy_sort_per_layer_and_stage_on_the_plan_thread;_one_snapshot_per_event_on_the_scheduler_thread",
                lower_is_better=True, verdict_fn=_verdict, main_key="metric",
                physics_src="instrument: no target; Soll = heat order 5090>3080>v100a>v100b>CPU within the mapped rows of each card")


# ---------------------------------------------------------------------------------------------------------------------------
# the driver adapter: the snapshot, taken on the scheduler thread
# ---------------------------------------------------------------------------------------------------------------------------
def _stages_of(driver: Any) -> Tuple[Stage, ...]:
    """5090, then the live partner tiers in link-rate order (the one rank source ``tier_rank_keys``), then the CPU. A STATIC tier is no stage."""
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, peer_seat
    from flliper.srt.formhp_topology import SAME_LINK, tier_rank_keys

    ex = getattr(driver, "executor", None)
    link = dict(getattr(ex, "peer_link_gbs", None) or {})
    try:
        from flliper.srt.layers.moe.formhp_swap_cascade import _peer_tiers_obj, static_partner_tiers

        peers = [int(t) for t in _peer_tiers_obj(driver)]
        static = {int(t) for t in static_partner_tiers(driver)}
    except Exception:  # noqa: BLE001
        peers, static = [], set()
    keys = tier_rank_keys(link)
    live = [t for t in peers if t not in static]
    live.sort(key=lambda t: (keys.get(t, float("inf")), t))
    names = {}
    for t in live:
        names[t] = f"p{peer_seat(t)}"
    # nemochonk-1222: the speed classes of the partners (expert_heat_migration.dense_ranks: link rates within SAME_LINK one class -- 3080a = 3080b; a seat
    # without a measured rate makes every seat one class, as partner_speed_ranks reads it) -- one class = one pool of the Soll
    try:
        from flliper.srt.layers.moe.expert_heat_migration import dense_ranks

        ranks = dense_ranks([float(keys.get(t, 0.0)) for t in live], SAME_LINK)
    except Exception:  # noqa: BLE001 -- no class read: every partner a pool of its own (the order of before)
        ranks = tuple(range(len(live)))
    stages = [Stage("5090", TIER_HOST, 0, pool=0)]
    for t, rk in zip(live, ranks):
        stages.append(Stage(names[t], t, int(peer_seat(t)) + 1, pool=1 + int(rk)))
    stages.append(Stage("cpu", TIER_CPU, None))
    return tuple(stages)


def snapshot_from_driver(driver: Any, epoch: int, events: Tuple[Tuple[str, int], ...]) -> Optional[Snapshot]:
    """The PLACER WORKER's first step (never the scheduler thread; review BLOCKER A): copies of the heat and the tier table, the mapped rows per card, the lent rows, the job in flight and
    P per card. ``heat`` and ``tier_of`` live on the EXECUTOR (``CascadeExecutor.heat``, ``executor.tables``) and ``L`` is the table's first axis -- the driver has neither (BLOCKER D: reading
    ``driver.L`` / ``driver.heat`` gave L = 0, never a line, and the events were lost silently). A structure the scheduler thread mutates may raise once while it is read ("changed size"): asked
    again, as the aux plan does. A field that cannot be read is NAMED in ``missing`` (never a silent default for P)."""
    t0 = time.perf_counter()
    for attempt in range(3):
        try:
            return _snapshot_once(driver, epoch, events, t0)
        except RuntimeError as exc:
            if "changed size" not in str(exc) and "changed during iteration" not in str(exc):
                raise
            if attempt == 2:
                raise
    return None


def _snapshot_once(driver: Any, epoch: int, events: Tuple[Tuple[str, int], ...], t0: float) -> Optional[Snapshot]:
    missing: List[str] = []
    ex = getattr(driver, "executor", None)
    tables = getattr(ex, "tables", None)
    heat_src = getattr(ex, "heat", None)
    if tables is None or heat_src is None:
        return None
    tier_of = np.array(np.asarray(tables.tier_of), copy=True)
    L = int(tier_of.shape[0]) if tier_of.ndim == 2 else 0
    if not L:
        return None
    heat = np.array(np.asarray(heat_src)[:L], dtype=np.float64, copy=True)
    stages = _stages_of(driver)
    rows: Dict[int, np.ndarray] = {}
    for st in stages:
        if st.gpu:
            try:
                rows[st.tier] = np.asarray([int(driver._cap(l, st.tier)) for l in range(L)], np.int64)
            except RuntimeError:
                raise
            except Exception:  # noqa: BLE001
                missing.append(f"rows:{st.name}")
    lent = np.zeros(L, np.int64)
    mode = "decode"
    try:
        from flliper.srt.layers.moe.formhp_swap_cascade import _prefill_chain_open

        mode = "prefill" if _prefill_chain_open() else "decode"
        if mode == "prefill":
            lent = np.count_nonzero(tier_of == int(driver._lent_tier_code()), axis=1).astype(np.int64)
    except Exception:  # noqa: BLE001
        missing.append("modus/leihe")
    standby: Dict[int, np.ndarray] = {}
    lr = sys.modules.get("flliper.srt.formhp_lend_rows")     # nemochonk-1222: the lend's standby rows (read only; absent module / no lend: none)
    if lr is not None:
        try:
            for (tr, l), rws in lr.standby_rows().items():
                if 0 <= int(l) < L:
                    standby.setdefault(int(tr), np.zeros(L, np.int64))[int(l)] += len(rws)
        except Exception:  # noqa: BLE001
            missing.append("leihe/bereit")
    pl = sys.modules.get("flliper.srt.formhp_partner_lend")  # nemochonk-422b-1225: a partner card's lent rows nobody lives in are no place of a plan
    if pl is not None:
        for (tr, l), rws in pl.reserved().items():
            standby.setdefault(int(tr), np.zeros(L, np.int64))[int(l)] += len(rws)
    inflight: Dict[Tuple[int, int], int] = {}
    try:
        job = getattr(driver, "job", None)
        for m in list(getattr(job, "moves", None) or ()):
            inflight[(int(m[0]), int(m[1]))] = int(m[4])
    except Exception:  # noqa: BLE001
        missing.append("unterwegs")
    try:
        from flliper.srt.layers.moe.formhp_swap_cascade import static_partner_tiers

        static = frozenset(int(t) for t in static_partner_tiers(driver))
    except Exception:  # noqa: BLE001
        static = frozenset()
    s = getattr(driver, "settings", None)
    p_mib, p_parts, g = probe_cards(stages, missing)
    seat_w = False
    try:
        from flliper.srt import formhp_vram_haus as VH

        seat_w = bool(VH.BOSS.seat_waiting())
    except Exception:  # noqa: BLE001
        pass
    return Snapshot(epoch=epoch, mode=mode, heat=heat, tier_of=tier_of, stages=stages, rows=rows, lent=lent, inflight=inflight, static_tiers=static,
                    hyst=float(getattr(s, "hysteresis", 0.25)), min_gain=float(getattr(s, "min_gain", 4.0)), z=float(getattr(s, "z", 3.0)), buffer_rows=1,
                    p_mib=p_mib, p_parts=p_parts, g=g, events=events, t_snap=time.perf_counter(), snap_ms=(time.perf_counter() - t0) * 1e3, missing=tuple(missing), seat_waiting=seat_w,
                    standby=standby)


# ---------------------------------------------------------------------------------------------------------------------------
# ZP6B5x (decision 14.11.): the placer DECIDES the pair candidates of the decode's heat exchange
# ---------------------------------------------------------------------------------------------------------------------------
#: the decide book: plans that took their candidates from the placer's Soll (``plans``), pairs it offered / the executor took / refused (``offered`` / ``taken`` / ``refused``), pairs
#: of the Soll that no 2-cycle carries and are left for the next Result (``unpaired``), plans that fell back to the old LFU candidate source and why (``fb_*``)
DECIDE: Counter = Counter()
#: a Result older than this many placer events (hard events since its snapshot) no longer decides: the old planner stays the source (counted ``fb_stale``)
DECIDE_MAX_AGE = 4


def decide_on() -> bool:
    """``FLLIPER_FORMHP_PLACER_DECIDES`` (default ON; needs the executing placer, ``exec_on``): the decode's pair plan takes its CANDIDATES from the placer's Soll (the D list) instead of its
    own LFU ranking (``plan_lfu_layer`` with hysteresis / noise / EWMA gap). 0 = the old candidate source (bisect only)."""
    if not exec_on():
        return False
    raw = str(os.environ.get("FLLIPER_FORMHP_PLACER_DECIDES", "") or "").strip().lower()
    return True if not raw else raw not in ("0", "false", "off", "no")


class DecideSource:
    """The pair candidates of ONE plan, from one Result (the plan thread reads ``PLACER.last`` once, O(1), and slices its numpy arrays per layer -- no device read, no lock).

    A Soll move is a pair when it has a partner: an ascent (an expert goes from a worse stage ``f`` to a better one ``t``) and a descent in the same layer from ``t`` to ``f`` exchange their
    places (the executor's TieredSwap: both stages keep their count, nothing grows). Matched in value order (heat x stage distance). What no 2-cycle carries (an ascent into a free row, a
    3-cycle over three stages) stays in the Soll for the next Result -- counted ``unpaired``, never forced. The step names the boundary like the old planner's: ``host`` = a pair with the 5090,
    ``peers`` = a pair between a partner card and the CPU, ``pp`` = a pair between two partner cards."""

    def __init__(self, res: "Result") -> None:
        self.res = res
        self.stage_tier = [int(st.tier) for st in res.stages]
        self.n = len(res.stages)
        self.cpu = self.n - 1
        self.by_layer: Dict[int, List[int]] = {}
        for i, l in enumerate(res.d_layer.tolist()):
            self.by_layer.setdefault(int(l), []).append(i)
        self.cache: Dict[int, Dict[str, List[Any]]] = {}
        self.offered_keys: set = set()   # (layer, promote, demote) of every pair offered to the executor in this plan
        #: ZP7B5 (boot 1e39130652: 5090|3080 refused ``lane`` 2820 of 3797): ``lane(promote_from_tier, demote_from_tier) -> int`` = how many more pairs of that route the plan's swap lanes can still
        #: admit (``admit.lane_pairs``, the executor's own lane arithmetic); None = no bound (a double)
        self.lane: Optional[Callable[[int, int], int]] = None
        self.scratch: Optional[Callable[[], Callable[[int, int], bool]]] = None
        self._sel: Optional[set] = None

    def set_lane(self, fn: Optional[Callable[[int, int], int]], scratch: Optional[Callable[[], Callable[[int, int], bool]]] = None) -> None:
        """``fn`` = the per-route figure of ZP7B5 (kept); ``scratch`` (ZP9B5) = a factory of ONE scratch lane book whose ``try(pf, df)`` charges a pair -- it wins when given."""
        self.lane = fn
        self.scratch = scratch

    def _select(self) -> set:
        """ZP7B5/ZP9B5: the pairs the plan's lanes can carry. The Soll holds more exchanges than one job's lane slots admit; offering them all let the admission refuse the excess as ``lane`` at every plan.
        With a scratch book (ZP9B5) the offer is charged pair by pair against ONE book in the order the plan takes it -- host step, then peers, then pp, by value inside a step -- so routes that share
        a seat's mailbox share its budget; a pair the book refuses is cut (``lane_cut``). Without a scratch book the ZP7B5 per-route figure bounds each route alone; without either nothing is cut."""
        if self._sel is not None:
            return self._sel
        by_step: Dict[str, List[Tuple[float, int, Any]]] = {"host": [], "peers": [], "pp": []}
        for l in sorted(self.by_layer):
            for st, its in self._pairs(l, None).items():
                for it in its:
                    by_step[st].append((float(it.gain), int(l), it))
        book = None
        if self.scratch is not None:
            try:
                book = self.scratch()
            except Exception:  # noqa: BLE001 -- no book: the per-route figure / no bound
                book = None
        left: Dict[Tuple[int, int], int] = {}
        sel: set = set()
        for st in ("host", "peers", "pp"):
            for _g, l, it in sorted(by_step[st], key=lambda x: (-x[0], x[1])):
                k = (int(it.promote_from), int(it.demote_from))
                if book is not None:
                    try:
                        ok = bool(book(*k))
                    except Exception:  # noqa: BLE001
                        ok = True
                    if not ok:
                        DECIDE["lane_cut"] += 1
                        continue
                elif self.lane is not None:
                    if k not in left:
                        try:
                            left[k] = max(0, int(self.lane(*k)))
                        except Exception:  # noqa: BLE001
                            left[k] = 1 << 30
                    if left[k] <= 0:
                        DECIDE["lane_cut"] += 1
                        continue
                    left[k] -= 1
                sel.add((l, int(it.promote), int(it.demote)))
        self._sel = sel
        return sel

    def layers(self, step: str, row_of: Optional[Callable[[int], Any]] = None) -> List[int]:
        sel = self._select()
        return [l for l in sorted(self.by_layer) if any((l, int(it.promote), int(it.demote)) in sel for it in self._pairs(l, row_of).get(step, ()))]

    def _step_of(self, best: int, worst: int) -> str:
        if best == 0:
            return "host"
        return "peers" if worst == self.cpu else "pp"

    def _pairs(self, l: int, row_of: Optional[Callable[[int], Any]]) -> Dict[str, List[Any]]:
        got = self.cache.get(l)
        if got is not None:
            return got
        from flliper.srt.layers.moe.expert_heat_migration import TieredSwap

        r = self.res
        out: Dict[str, List[Any]] = {"host": [], "peers": [], "pp": []}
        ups: Dict[Tuple[int, int], List[Tuple[float, int]]] = {}
        dns: Dict[Tuple[int, int], List[Tuple[float, int]]] = {}
        for i in self.by_layer.get(l, ()):
            e, f, t, v = int(r.d_expert[i]), int(r.d_from[i]), int(r.d_to[i]), float(r.d_value[i])
            key = (min(f, t), max(f, t))
            (ups if t < f else dns).setdefault(key, []).append((v, e))
        paired = 0
        for key, u in ups.items():
            dn = dns.get(key, [])
            for (vu, eu), (_vd, ed) in zip(sorted(u, key=lambda x: -x[0]), sorted(dn, key=lambda x: -x[0])):
                best, worst = key
                out[self._step_of(best, worst)].append(TieredSwap(promote=eu, demote=ed, promote_from=self.stage_tier[worst], demote_from=self.stage_tier[best], gain=vu))
                paired += 2
        total = len(self.by_layer.get(l, ()))
        DECIDE["unpaired"] += max(0, total - paired)
        self.cache[l] = out
        return out

    def items(self, l: int, step: str, pinned: Optional[Any], row: Any) -> List[Any]:
        """The layer's pairs of this step whose experts still sit where the Result saw them (a stale cell is dropped) and are not pinned."""
        out = []
        pin = pinned or ()
        sel = self._select()
        for it in self._pairs(int(l), None).get(step, ()):
            if (int(l), int(it.promote), int(it.demote)) not in sel:
                continue
            if int(row[it.promote]) != int(it.promote_from) or int(row[it.demote]) != int(it.demote_from):
                DECIDE["stale_cell"] += 1
                continue
            if it.promote in pin or it.demote in pin:
                DECIDE["pinned"] += 1
                continue
            out.append(it)
        DECIDE["offered"] += len(out)
        for it in out:
            self.offered_keys.add((int(l), int(it.promote), int(it.demote)))
        return out


def decide_source(driver: Any, L: int, E: int, peers_only: bool = False) -> Optional[DecideSource]:
    """The placer's Soll as the pair candidate source of THIS plan, or None (the old LFU source stays, the reason counted ``fb_*``): the switch is off, a prefill chain is open / the plan only
    moves below the 5090 (``peers_only``), no Result yet, a Result of another mode, shape or age. Never raises."""
    try:
        if not decide_on():
            return None
        if peers_only or _prefill_open():
            DECIDE["fb_prefill"] += 1
            return None
        r = PLACER.last
        if r is None:
            DECIDE["fb_noresult"] += 1
            return None
        if r.mode != "decode" or r.soll.shape != (int(L), int(E)):
            DECIDE["fb_shape"] += 1
            return None
        if r.veraltet or PLACER.epoch - int(r.snap_epoch) > DECIDE_MAX_AGE:
            DECIDE["fb_stale"] += 1
            return None
        DECIDE["plans"] += 1
        return DecideSource(r)
    except Exception:  # noqa: BLE001 -- a source that cannot be built leaves the old planner in charge
        DECIDE["fb_error"] += 1
        return None


def decide_note(offered: int, taken: int) -> None:
    """The executor's answer for one plan that took its candidates from the placer: ``taken`` pairs became programs, the rest were refused by the admission / caps."""
    DECIDE["taken"] += int(taken)
    DECIDE["refused"] += max(0, int(offered) - int(taken))


def decide_text() -> str:
    """`` exec=on moves_done=N moves_refused=N`` of the FORMHP-PLATZ line (cumulative since boot): pairs the executor took / refused of what the placer offered (``decide_note``)."""
    if not decide_on():
        return " exec=off"
    return (f" exec=on moves_done={int(DECIDE['taken'])} moves_refused={int(DECIDE['refused'])} decide=plans:{int(DECIDE['plans'])},offered:{int(DECIDE['offered'])},unpaired:{int(DECIDE['unpaired'])},"
            f"stale_cell:{int(DECIDE['stale_cell'])},lane_cut:{int(DECIDE['lane_cut'])},fb:{int(DECIDE['fb_noresult'] + DECIDE['fb_stale'] + DECIDE['fb_prefill'] + DECIDE['fb_shape'] + DECIDE['fb_error'])}"
            f"[noresult:{int(DECIDE['fb_noresult'])},stale:{int(DECIDE['fb_stale'])},prefill:{int(DECIDE['fb_prefill'])},shape:{int(DECIDE['fb_shape'])},error:{int(DECIDE['fb_error'])}]")   # ZP10B5: WHICH reason sent a plan back to the old LFU source (boot 0052a52269: 145 placer plans, fb 493 -- the split was not in the line)


def _prefill_open() -> bool:
    """A prefill chain runs (the cascade's own predicate: ``formhp_swap_cascade._prefill_chain_open``). Never raises; unknown = not open."""
    try:
        from flliper.srt.layers.moe.formhp_swap_cascade import _prefill_chain_open

        return bool(_prefill_chain_open())
    except Exception:  # noqa: BLE001
        return False


def probe_cards(stages: Sequence[Stage], missing: Optional[List[str]] = None) -> Tuple[Dict[int, Optional[float]], Dict[int, str], Dict[int, Tuple[int, int]]]:
    """P per GPU card at the event (scheduler thread) and G (levels granted / mapped) of the 5090. Card 0: CHUNK-FIT's event measurement (driver free less its books, the
    hard floor line, the KV top not yet used, the price of a decided pass); partners: NVML free of the physical card less the Haushalt's hard floor of that card."""
    miss = missing if missing is not None else []
    p: Dict[int, Optional[float]] = {}
    parts: Dict[int, str] = {}
    g: Dict[int, Tuple[int, int]] = {}
    for st in stages:
        if not st.gpu:
            continue
        c = int(st.card)
        try:
            if c == 0:
                p[c], parts[c], gg = _p_host()
                if gg is not None:
                    g[c] = gg
            else:
                p[c], parts[c] = _p_peer(c)
        except Exception as exc:  # noqa: BLE001
            p[c], parts[c] = None, f"c{c}:{type(exc).__name__}"
            miss.append(f"P:{st.name}")
    return p, parts, g


def _p_host() -> Tuple[Optional[float], str, Optional[Tuple[int, int]]]:
    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt import formhp_vram_haus as VH

    m = CF.measure_event_avail(with_startable=False)   # (the foreign thread must not consume the boot line FORMHP-SURPLUS startable_known=0)
    if not m:
        return None, "c0:keine-messung", None
    arm_floor = VH.line_arms_mib(m, 0.0)[1]          # driver free - books (without the user reserve) - (reserve + near-OOM + OOM step + the open need)
    ex = KE.installed()
    held = 0.0
    g = None
    try:
        held = float(ex.kv_top_unmapped_bytes()) / float(1 << 20)
        lvl = float(ex.level_mib())
        room = float(ex.ceiling_room_mib())
        arena = ex.arena
        mapped = int(getattr(arena, "k_cap", 0)) - int(getattr(arena, "slots_boot", 0))
        pp = max(0.0, arm_floor - held)
        gb = int(min(pp // lvl, room // lvl + 0.0)) if lvl > 0 else 0
        g = (max(0, gb) + max(0, mapped), max(0, mapped))
    except Exception:  # noqa: BLE001
        pass
    pend = float(CF.pend_price_floor_mib())
    return arm_floor - held - pend, f"c0:nvml_frei-buecher-boden-kvtop({held:.0f})-pend({pend:.0f})", g


def _p_peer(card: int) -> Tuple[Optional[float], str]:
    from flliper.srt import formhp_peer_vram as PV
    from flliper.srt import formhp_vram_haus as VH

    free = PV.nvml_free_mib(card)
    a = VH._CARDS.get(int(card))
    floor = float(a.snapshot.hard_floor_mib) if a is not None else float(VH.NEAR_OOM_MIB)
    if free is None and int(card) in getattr(VH, "_V100", {}):
        # formhp-placer-1113 (ZP5B5x, boot bc02f4fa33_1113_213437: ``3:p2[P=? ...]`` on every FORMHP-PLATZ line -- the Soll of the V100 places was blind): the host's NVML does not see a V100 -- its free is the
        # Hauptverteiler's own reading of that card (``BOSS.live_cap_mib``: the planning event's vramask ask, else the peer's board word 7, already less the account's hard floor); unreadable stays ``?`` and is NAMED
        cap = VH.BOSS.live_cap_mib(int(card))
        if cap is None:
            return None, f"c{card}:v100-nicht-lesbar(kein NVML des Hosts, kein Board-Wort)"
        return float(cap), f"c{card}:v100-frei-boden({floor:.0f})(Hauptverteiler)"
    if free is None:
        return None, f"c{card}:nvml-nicht-lesbar"
    return float(free) - floor, f"c{card}:nvml_frei-boden({floor:.0f})"
