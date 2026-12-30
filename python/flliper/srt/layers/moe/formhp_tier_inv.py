# SPDX-License-Identifier: Apache-2.0
"""formhp-tierinv-1110 (analysis V181): expert-heat inversions and refusals PER CARD
BOUNDARY of the cascade.

Before: ``inversions`` / ``inversions_sig`` / ``inversions_rule`` were ONE number over all layers and all card pairs, ``gated mailbox`` one global
counter, ``dir_totals`` the applied moves only. Nobody could say whether hot experts sit on a slow card because a move over THAT boundary is refused.

The card order (victim chain): 5090 > 3080 > v100a (x16) > v100b (x4) > CPU. Five POSITIONS, four BOUNDARIES (``BOUNDARIES``):

    5090|3080   host tier 0               | the two 3080s (tiers 1, 2, partner seats 0, 1)
    3080|v100a  the 3080s                 | the first V100 (tier 4, seat 2)
    v100a|v100b the first V100            | the second V100 (tier 5, seat 3; further seats count as v100b)
    peer|cpu    every partner card above  | the CPU tier (tier 3)

Two V100s on equally fast links (one class of their own in the planner's table, ``formhp_topology.partner_speed_ranks``) are ONE position: no order holds between them, v100a|v100b counts
nothing, and both are the slower side of 3080|v100a (:func:`one_v100`).

* ``inv_pairs`` / ``inv_sig`` (:func:`inversions_by_boundary`): the same instrument as ``tier_inversions`` -- the experts of the SLOWER side hotter than
  the coldest expert of the faster side, summed over the layers; ``inv_sig`` = beyond the Poisson noise hysteresis. The faster side of a boundary is the
  ADJACENT group (``peer|cpu`` = every partner position against the CPU: the very second class pair of ``tier_inversions_all``, so the two agree). The
  V100s share class 1 with the 3080s in the planner (no swap is planned between them and ``tier_inversions_all`` never compares them) -- here the boundaries
  3080|v100a and v100a|v100b ARE compared, as a reading of the heat order, not as a planner rule. A STATIC partner (``STATIC_CLASS``) is outside every
  boundary. A hot expert of a V100 above the coldest 5090 expert (a position skipped) is not a pair of any boundary.
* ``refused{why:n}`` (:class:`TierInv`): the admission's refusals of the plan's take loop, by reason -- ``no_spare`` (the target layer has no free home
  on the receiving card), ``lane`` (the mailbox / BAR1 lane halves of the seat are full), ``route`` (the two tiers have no exchange route), ``local``
  (host <-> CPU while this process cannot do it), ``mailbox`` (a refusal whose reason the admission did not name). Booked per exact (promote tier,
  demote tier, why) -- the sum of those IS ``gated["mailbox"]`` of the counted plans (the test pins it) -- and attributed here to EVERY boundary the
  exchange crosses (a 5090 <-> v100a exchange crosses 5090|3080 and 3080|v100a). Not in it: ``cap`` (the adaptive destination limit) and the planner's
  own gates (gap / chain / hysteresis ...), which the C++ planner decides without a tier pair -- they stay global in ``gated``.
* ``moved``: the APPLIED moves of every committed job (``job.moves`` = (layer, expert, from tier, slot, to tier, slot)), on every boundary they cross.

Where it runs: the inversion count on the PLAN THREAD at every plan (an event, from the heat snapshot the plan already holds -- never in the round path,
no timer); the refusals at the take loop's existing refusal sites, into the plan's private dict that the take merges (as ``gated``); the moves in the
commit's ``_dir_line``. Output: FEATURE-EFFECT ``tier-inversions`` and ``tier_inv=`` at the end of FORMHP-SWAP-SUMMARY. Default ON
(``FLLIPER_FORMHP_TIER_INV=0`` = off, bisect only).

Fremdprojekte: nothing to take -- the counters ride on the repo's own planner and FEATURE-EFFECT machinery (EPLB / vLLM / SGLang have no per-card-class
refusal book; they plan homogeneous ranks).
"""

from __future__ import annotations

import collections
import functools
import logging
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from flliper.srt.layers.moe.expert_heat_migration import STATIC_CLASS, TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2

logger = logging.getLogger(__name__)

FE_NAME = "tier-inversions"
#: the card order's positions and the four boundaries between them (boundary ``i`` lies between position ``i`` and ``i + 1``)
GROUPS = ("5090", "3080", "v100a", "v100b", "cpu")
BOUNDARIES = ("5090|3080", "3080|v100a", "v100a|v100b", "peer|cpu")
#: per boundary: (first, last) position of its FASTER side and the position of its SLOWER side
_HI = ((0, 0), (1, 1), (2, 2), (1, 3))
_LO = (1, 2, 3, 4)
#: the reasons, in output order
WHY_ORDER = ("no_spare", "lane", "route", "local", "mailbox")
SEAT_V100A, SEAT_V100B = 2, 3


def enabled() -> bool:
    """``FLLIPER_FORMHP_TIER_INV`` (default ON): a Form B EnvBool (environ.py), the variable itself when the env layer is not up."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_TIER_INV.get())
    except Exception:  # noqa: BLE001
        raw = str(os.environ.get("FLLIPER_FORMHP_TIER_INV", "") or "").strip().lower()
        return True if not raw else raw not in ("0", "false", "off", "no")


def pos_of_tier(tier: int) -> int:
    """The position (0 5090, 1 3080s, 2 v100a, 3 v100b, 4 CPU) of a tier code; -1 for a code that is none of them (a lent tier ...)."""
    t = int(tier)
    if t == TIER_HOST:
        return 0
    if t in (TIER_PEER1, TIER_PEER2):
        return 1
    if t == TIER_CPU:
        return 4
    from flliper.srt.formhp_placement import peer_seat

    s = peer_seat(t)
    if s is None:
        return -1
    return 2 if s <= SEAT_V100A else 3


#: the position of the V100s behind the first, and the boundary in front of it
_V100B, _V100A_V100B = 3, 2


@functools.lru_cache(maxsize=64)
def one_v100(tier_class: Tuple[int, ...]) -> bool:
    """Do the V100s share one class of their own? Then their links are equally fast and the boundary between them is none. False where they share the 3080s' class: that is the table of a boot
    whose link rates nobody knows, it says nothing about them."""
    of = {p: {int(c) for t, c in enumerate(tier_class) if int(c) != STATIC_CLASS and pos_of_tier(t) == p} for p in (1, _V100A_V100B, _V100B)}
    return len(of[_V100B]) == 1 and of[_V100B] == of[_V100A_V100B] and not of[_V100B] & of[1]


@functools.lru_cache(maxsize=4096)
def crossed(promote_from: int, demote_from: int, one: bool = False) -> Tuple[int, ...]:
    """The boundary indices an exchange between the two tiers crosses (promote's home <-> demote's home); () for two tiers of one position. ``one``: the V100s are one position (:func:`one_v100`)."""
    a, b = pos_of_tier(promote_from), pos_of_tier(demote_from)
    if a < 0 or b < 0 or a == b:
        return ()
    return tuple(i for i in range(min(a, b), max(a, b)) if not (one and i == _V100A_V100B))


@functools.lru_cache(maxsize=64)
def _pos_lut(tier_class: Tuple[int, ...]) -> np.ndarray:
    """tier code -> position, -1 for a STATIC tier / an unknown code."""
    lut = np.full(max(1, len(tier_class)), -1, np.int64)
    one = one_v100(tier_class)
    for t, c in enumerate(tier_class):
        if int(c) != STATIC_CLASS:
            p = pos_of_tier(t)
            lut[t] = _V100A_V100B if one and p == _V100B else p
    return lut


def inversions_by_boundary(usage: np.ndarray, tier_of: np.ndarray, tier_class: Sequence[int], decay: Optional[float] = None,
                           boundaries: Sequence[int] = (0, 1, 2, 3)) -> Dict[str, Tuple[int, int]]:
    """``{boundary: (raw, beyond the noise hysteresis)}`` summed over ALL layers in one numpy pass (``usage`` / ``tier_of`` are ``[L, E]``). The comparison
    is that of :func:`formhp_swap_cascade.tier_inversions_all` (same float64 values, same noise gap, per layer: the slower side's experts above the
    faster side's coldest) -- see the module doc for the sides. ``sig`` needs ``decay``. A boundary without an expert on one side in a layer counts
    nothing for that layer. ``boundaries``: the indices to count (the mutant test drops one)."""
    u = np.asarray(usage, dtype=np.float64)
    if u.ndim != 2:
        raise ValueError(f"usage must be [L, E], got shape {u.shape}")
    t = np.asarray(tier_of).astype(np.int64).reshape(u.shape)
    lut = _pos_lut(tuple(int(c) for c in tier_class))
    pos = np.where(t < lut.size, lut[np.minimum(t, lut.size - 1)], -1)
    dd = None if decay is None else min(max(float(decay), 0.0), 1.0)
    out: Dict[str, Tuple[int, int]] = {}
    for i in boundaries:
        lo_p, hi_p = _HI[i]
        is_hi = (pos >= lo_p) & (pos <= hi_p)
        is_lo = pos == _LO[i]
        valid = is_hi.any(axis=1) & is_lo.any(axis=1)
        raw = sig = 0
        if valid.any():
            m = np.where(is_hi, u, np.inf).min(axis=1, keepdims=True)
            hot = is_lo & valid[:, None] & (u > m)
            raw = int(np.count_nonzero(hot))
            if dd is not None and raw:
                with np.errstate(invalid="ignore"):
                    beyond = (u - m) > np.sqrt(np.maximum(u + m, 0.0) / (1.0 + dd))
                sig = int(np.count_nonzero(hot & beyond))
        out[BOUNDARIES[i]] = (raw, sig)
    return out


class TierInv:
    """The book of one executor: the last plan's inversions, the refusals per (promote tier, demote tier, why) and the applied moves per (from tier, to
    tier), cumulative since boot. Plain dicts and ints (plan thread, scheduler thread and commit thread write distinct dicts; a reader copies with
    ``list(d.items())``)."""

    __slots__ = ("now", "refused", "moved", "fe_prev", "lack", "ip_prev", "one")

    def __init__(self) -> None:
        self.one = False                    # the V100s are one position (the last plan's table, :func:`one_v100`)
        self.now: Dict[str, Tuple[int, int]] = {}
        self.refused: Dict[Tuple[int, int, str], int] = {}
        self.moved: Dict[Tuple[int, int], int] = {}
        self.fe_prev: Dict[str, int] = {}
        self.ip_prev: Dict[str, int] = {}   # formhp-nospare-b5-1113: the in-place form's counters at the last window (FEATURE-EFFECT nospare-inplace deltas)
        # formhp-nospare-1113 (INSTRUMENT): the no_spare refusals by the tier whose layer had NO spare home for the incoming expert (the first lacking side of the pair); NOT part of ``refused``
        self.lack: Dict[int, int] = {}

    # -- booking ---------------------------------------------------------------------------------------------------
    def merge_refused(self, d: Mapping[Tuple[int, int, str], int]) -> None:
        for k, n in list(d.items()):
            self.refused[k] = self.refused.get(k, 0) + int(n)

    def merge_lack(self, d: Mapping[int, int]) -> None:
        for t, n in list(d.items()):
            self.lack[int(t)] = self.lack.get(int(t), 0) + int(n)

    def lack_text(self) -> str:
        """``{t<k>:<n>,..}`` -- the no_spare refusals since boot by the tier that lacked the spare (tier codes as in the tables: 0 = 5090, 1 / 2 = 3080s, 4 / 5 = V100s); ``{}`` = none."""
        return "{" + ",".join(f"t{int(t)}:{int(n)}" for t, n in sorted(list(self.lack.items())) if n) + "}"

    def add_moves(self, moves: Iterable[Sequence[int]]) -> None:
        """``job.moves``: (layer, expert, from tier, from slot, to tier, to slot) per applied move."""
        mv = self.moved
        for m in moves:
            k = (int(m[2]), int(m[4]))
            mv[k] = mv.get(k, 0) + 1

    # -- reading ---------------------------------------------------------------------------------------------------
    def refused_total(self) -> int:
        return sum(int(n) for n in list(self.refused.values()))

    def refused_by_boundary(self) -> List[Dict[str, int]]:
        out: List[Dict[str, int]] = [dict() for _ in BOUNDARIES]
        for (pf, df, why), n in list(self.refused.items()):
            for i in crossed(int(pf), int(df), self.one):
                out[i][why] = out[i].get(why, 0) + int(n)
        return out

    def moved_by_boundary(self) -> List[int]:
        out = [0] * len(BOUNDARIES)
        for (st, dt), n in list(self.moved.items()):
            for i in crossed(int(st), int(dt), self.one):
                out[i] += int(n)
        return out

    @staticmethod
    def why_text(d: Mapping[str, int], sep: str = ",") -> str:
        keys = [w for w in WHY_ORDER if d.get(w)] + sorted(w for w in d if w not in WHY_ORDER and d.get(w))
        return "{" + sep.join(f"{w}:{int(d[w])}" for w in keys) + "}"

    def summary_text(self) -> str:
        """``tier_inv=`` of FORMHP-SWAP-SUMMARY: per boundary ``[<name>;inv=<raw>/<sig>;ref{why:n,..};mv=<n>]`` -- the last plan's inversions, the refusals and the
        applied moves since boot (no spaces: one token)."""
        ref, mv = self.refused_by_boundary(), self.moved_by_boundary()
        now = dict(self.now)
        parts = []
        for i, b in enumerate(BOUNDARIES):
            r, s = now.get(b, (0, 0))
            parts.append(f"[{b};inv={r}/{s};ref{self.why_text(ref[i])};mv={mv[i]}]")
        return "".join(parts)


def book_of(ex: Any) -> TierInv:
    """The executor's book (created on first use)."""
    d = getattr(ex, "__dict__", None)
    b = d.get("_tier_inv") if d is not None else None
    if b is None:
        b = TierInv()
        if d is not None:
            d["_tier_inv"] = b
    return b


def refused_sink(ex: Any, view: Optional[Dict[str, Any]]) -> Dict[Tuple[int, int, str], int]:
    """Where the plan's take loop books refusals: on the plan thread (under a hand-over ``view``) the view's private dict that :meth:`plan_merge` adds into the
    book at the take; otherwise (inline / a test) the book's own dict."""
    if view is not None:
        return view.setdefault("tinv_ref", {})
    return book_of(ex).refused


def lack_sink(ex: Any, view: Optional[Dict[str, Any]]) -> Dict[int, int]:
    """formhp-nospare-1113: like :func:`refused_sink` for the lacking-tier counts (the view's private dict ``tinv_lack`` merged at the take, else the book's own)."""
    if view is not None:
        return view.setdefault("tinv_lack", {})
    return book_of(ex).lack


def book_lack(sink: Dict[int, int], tier: int) -> None:
    sink[int(tier)] = sink.get(int(tier), 0) + 1


def book_refusal(sink: Dict[Tuple[int, int, str], int], promote_from: int, demote_from: int, why: Optional[str]) -> None:
    k = (int(promote_from), int(demote_from), why or "mailbox")
    sink[k] = sink.get(k, 0) + 1


# -- FEATURE-EFFECT tier-inversions -----------------------------------------------------------------------------------

def _tail(vals: Sequence[float]) -> Tuple[int, int, int]:
    """(last, p90, max) of a window's samples."""
    if not vals:
        return 0, 0, 0
    s = sorted(vals)
    p90 = s[min(len(s) - 1, int(round(0.9 * (len(s) - 1))))]
    return int(vals[-1]), int(p90), int(s[-1])


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    """An INSTRUMENT: no target, a reading only (verdict INFO, like ``plan-skips``). The extra fields per boundary: ``inv_pairs[b]=last:..,p90:..,
    max:..`` and ``inv_sig[b]`` over the window's plans, ``refused[b]={why:n}`` and ``moved[b]=n`` over the window."""
    c, smp = f.counters, f.samples
    ex: List[str] = []
    worst = ("-", 0)
    for b in BOUNDARIES:
        raw = smp.get(f"inv_pairs:{b}", [])
        sig = smp.get(f"inv_sig:{b}", [])
        la, p9, mx = _tail(raw)
        sl, s9, sm = _tail(sig)
        if p9 > worst[1]:
            worst = (b, p9)
        ex.append(f"inv_pairs[{b}]=last:{la},p90:{p9},max:{mx}")
        ex.append(f"inv_sig[{b}]=last:{sl},p90:{s9},max:{sm}")
        why = {w: int(c.get(f"refused:{b}:{w}", 0)) for w in WHY_ORDER}
        for k, v in c.items():
            if k.startswith(f"refused:{b}:") and k.split(":", 2)[2] not in why:
                why[k.split(":", 2)[2]] = int(v)
        ex.append(f"refused[{b}]={TierInv.why_text(why)}")
        mv = int(c.get(f"moved:{b}", 0))
        ex.append(f"moved[{b}]={mv}")
        # formhp-nospare-b5-1113 (FEATURE-EFFECT Soll of NS2B5): the refusal QUOTA of the boundary (refused / (refused + moved), the window) and the moves per minute -- the two figures
        # a fix of the no_spare refusals has to move (PR2B3: 5090|3080 79 %, 3080|v100a 89 %). A candidate is refused again at every plan, so the quota counts candidates, not lost jobs.
        rf = sum(why.values())
        ex.append(f"refuse_pct[{b}]={(100.0 * rf / (rf + mv)) if (rf + mv) else 0.0:.0f}")
        ex.append(f"moved_per_min[{b}]={(60.0 * mv / win_s) if win_s > 0 else 0.0:.0f}")
    lack = sorted((k.split(":", 1)[1], int(v)) for k, v in c.items() if k.startswith("lack:") and int(v))
    ex.append("no_spare_lack={" + ",".join(f"{t}:{n}" for t, n in lack) + "}")   # formhp-nospare-1113: which tier's layer had no spare home (the window)
    ex.append(f"plans={int(c.get('plans', 0))}")
    why_s = ("instrument: heat inversions per card boundary at each plan, refusals by reason and applied moves over the window; "
             + (f"most inverted boundary by p90: {worst[0]} ({worst[1]})" if worst[1] else "no inversion at any boundary in the window"))
    return "INFO", why_s, " ".join(ex)


def register_fe(fe: Any) -> None:
    fe.register(FE_NAME, "inv_pairs_sum", 0.0, None, cost="four_numpy_passes_per_plan_on_the_plan_thread", lower_is_better=True,
                verdict_fn=_verdict, main_key="inv_pairs_sum",
                physics_src="instrument: no target; heat order 5090>3080>v100a>v100b>CPU, inversions over the plan's own snapshot")


_SAID = {"on": False}


def say_on() -> None:
    """The ON line, once per process."""
    if _SAID["on"]:
        return
    _SAID["on"] = True
    logger.info("FORMHP-TIER-INV on: heat inversions per card boundary %s (5090 > 3080 > v100a > v100b > CPU) counted on the PLAN THREAD at every plan from its own heat "
                "snapshot, the admission's refusals by reason (no_spare / lane / route / local / mailbox) at the take loop's refusal sites and the applied moves "
                "per boundary they cross; FEATURE-EFFECT %s (inv_pairs[b] inv_sig[b] refused[b]={why:n} moved[b]) every window and tier_inv= at the end of "
                "FORMHP-SWAP-SUMMARY (FLLIPER_FORMHP_TIER_INV=0 switches it off, bisect only)", "|".join(BOUNDARIES), FE_NAME)


def observe_plan(fe: Any, snap: Mapping[str, Tuple[int, int]]) -> None:
    """The plan thread, once per plan: the boundary snapshot into the FEATURE-EFFECT window's samples."""
    tot_r = tot_s = 0
    for b, (r, s) in snap.items():
        fe.observe(FE_NAME, float(r), f"inv_pairs:{b}")
        fe.observe(FE_NAME, float(s), f"inv_sig:{b}")
        tot_r += r
        tot_s += s
    fe.observe(FE_NAME, float(tot_r), "inv_pairs_sum")
    fe.observe(FE_NAME, float(tot_s), "inv_sig_sum")
    fe.count(FE_NAME, "plans", 1.0)


def count_plan(ex: Any, usage: np.ndarray, tier_of: np.ndarray, tier_class: Sequence[int], decay: Optional[float]) -> None:
    """The plan's hook (plan thread): the boundary inversions of this plan's heat snapshot into the book and the FEATURE-EFFECT. An instrument: never raises
    into the plan."""
    if not enabled():
        return
    try:
        snap = inversions_by_boundary(usage, tier_of, tier_class, decay)
        bk = book_of(ex)
        bk.now, bk.one = snap, one_v100(tuple(int(c) for c in tier_class))
        from flliper.srt import feature_effect as fe

        observe_plan(fe, snap)
        try:
            from flliper.srt.layers.moe import formhp_cold_ts  # local import: the cold-set minute line rides on this hook (formhp-cold-ts-1110)

            if formhp_cold_ts.enabled():
                formhp_cold_ts.observe_plan(ex, usage, tier_of, tier_class)
        except Exception as exc2:  # noqa: BLE001 -- an instrument beside the instrument: its error must not lose the inversion counts
            logger.debug("FORMHP-COLD-TS plan count failed: %s", exc2)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("FORMHP-TIER-INV plan count failed: %s", exc)


def window_effect(ex: Any, dt: float) -> None:
    """The summary window's event (the existing FORMHP-SWAP-SUMMARY tick, no timer of its own): the refusals and the applied moves of the window as counters of
    the FEATURE-EFFECT (deltas of the book's cumulative values)."""
    if not enabled():
        return
    from flliper.srt import feature_effect as fe

    register_fe(fe)
    fe.set_active(FE_NAME, 1)
    bk = book_of(ex)
    cur: Dict[str, int] = {}
    ref = bk.refused_by_boundary()
    for i, b in enumerate(BOUNDARIES):
        for w, n in ref[i].items():
            cur[f"refused:{b}:{w}"] = int(n)
    for i, n in enumerate(bk.moved_by_boundary()):
        cur[f"moved:{BOUNDARIES[i]}"] = int(n)
    for t, n in list(bk.lack.items()):   # formhp-nospare-1113: the window's lacking-tier counts
        cur[f"lack:t{int(t)}"] = int(n)
    prev, bk.fe_prev = bk.fe_prev, cur
    for k, v in cur.items():
        d = v - int(prev.get(k, 0))
        if d:
            fe.count(FE_NAME, k, float(d))
    fe.count(FE_NAME, "window_s", float(dt))
    _nospare_effect(fe, bk, cur, prev, dt)


#: formhp-nospare-b5-1113 (NS2B5): the Soll of the in-place pair form -- the 5090|3080 refusal QUOTA of the window (refused / (refused + moved); PR2B3 live 79 %, BASIS-5 live 93 %) at most 60 %,
#: and the moves per minute across that boundary above the BASIS-5 live rate (45592 moves in ~34 min = 1340 / min) x 1.5. A HYPOTHESIS of the work (not a user target): the verdict is its reading.
NOSPARE_NAME = "nospare-inplace"
NOSPARE_QUOTA_REF = 60.0
NOSPARE_MOVES_REF = 2000.0


#: formhp-nospare-b5-1113 (review A5): the verdict reads the MEDIAN of the last ``NOSPARE_VERDICT_WINDOWS`` windows' (quota, moves/min), not one window: an in-place turn or a quiet minute moves a
#: single window by itself. Module level (one executor per process); filled by :func:`_nospare_effect` once per summary window.
NOSPARE_VERDICT_WINDOWS = 5
_NS_HIST: "collections.deque" = collections.deque(maxlen=NOSPARE_VERDICT_WINDOWS)


def _median(vals: Sequence[float]) -> float:
    v = sorted(float(x) for x in vals)
    if not v:
        return float("nan")
    m = len(v) // 2
    return v[m] if len(v) % 2 else 0.5 * (v[m - 1] + v[m])


def _nospare_verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    hist = list(_NS_HIST)
    q_med = _median([h[0] for h in hist])
    m_med = _median([h[1] for h in hist])
    ok = bool(hist) and q_med <= NOSPARE_QUOTA_REF and m_med >= NOSPARE_MOVES_REF
    why = (f"median of {len(hist)} window(s): 5090|3080 refusal quota {q_med:.0f} % (no inplace_* refusals counted; Soll <= {NOSPARE_QUOTA_REF:.0f}; PR2B3 79, BASIS-5 93) and "
           f"{m_med:.0f} moves/min (Soll >= {NOSPARE_MOVES_REF:.0f}; BASIS-5 ~1340)")
    extra = (f"in_place_plans={int(c.get('inplace_plans', 0))} in_place_pairs={int(c.get('inplace_pairs', 0))} starved_flip_plans={int(c.get('starved', 0))} "
             f"no_spare_5090_3080={int(c.get('ns_5090_3080', 0))} moved_5090_3080={int(c.get('mv_5090_3080', 0))} "
             f"flip_ns_curable={int(c.get('ns_curable', 0))} flip_ns_incurable={int(c.get('ns_incurable', 0))} inplace_refused_5090_3080={int(c.get('ip_ref_5090_3080', 0))}")
    return ("OK" if ok else "IMPL_GAP"), why, extra


def _nospare_effect(fe: Any, bk: Any, cur: Mapping[str, int], prev: Mapping[str, int], dt: float) -> None:
    """The window's reading of the in-place pair form (the summary tick, plan-thread free): the quota and the moves/min of 5090|3080 and the form's own counters. An instrument."""
    try:
        fe.register(NOSPARE_NAME, "refuse_pct_5090_3080", NOSPARE_QUOTA_REF, None, cost="one dict read per summary window", lower_is_better=True,
                    verdict_fn=_nospare_verdict, physics_src="hypothesis of NS2B5: in-place pairs need no arrival home; PR2B3 79 %, BASIS-5 93 % refused at 5090|3080")
        fe.set_active(NOSPARE_NAME, 1)
        b0 = BOUNDARIES[0]
        pre = f"refused:{b0}:"
        # the quota counts REFUSALS OF A HOME and the lanes / routes, not the in-place form's own gates (inplace_cpu / inplace_cap: a CPU candidate or one above the cap is no lack)
        rf = sum(int(v) - int(prev.get(k, 0)) for k, v in cur.items() if k.startswith(pre) and not k[len(pre):].startswith("inplace_"))
        ip_ref = sum(int(v) - int(prev.get(k, 0)) for k, v in cur.items() if k.startswith(pre) and k[len(pre):].startswith("inplace_"))
        mv = int(cur.get(f"moved:{b0}", 0)) - int(prev.get(f"moved:{b0}", 0))
        ns = int(cur.get(f"refused:{b0}:no_spare", 0)) - int(prev.get(f"refused:{b0}:no_spare", 0))
        if rf + mv > 0 and dt > 0:
            fe.observe(NOSPARE_NAME, 100.0 * rf / (rf + mv))
            fe.observe(NOSPARE_NAME, 60.0 * mv / dt, "moved_per_min")
            _NS_HIST.append((100.0 * rf / (rf + mv), 60.0 * mv / dt))
        fe.count(NOSPARE_NAME, "ip_ref_5090_3080", float(ip_ref))
        fe.count(NOSPARE_NAME, "ns_5090_3080", float(ns))
        fe.count(NOSPARE_NAME, "mv_5090_3080", float(mv))
        from flliper.srt.layers.moe import formhp_swap_cascade as _sc   # lazy: the cascade imports this module

        last = bk.ip_prev or {}
        now = dict(_sc.PAIR_INPLACE)
        for src, key in (("plans", "inplace_plans"), ("pairs", "inplace_pairs"), ("starved", "starved"), ("ns_curable", "ns_curable"), ("ns_incurable", "ns_incurable")):
            d = int(now.get(src, 0)) - int(last.get(src, 0))
            if d:
                fe.count(NOSPARE_NAME, key, float(d))
        bk.ip_prev = now
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("FEATURE-EFFECT %s failed: %s", NOSPARE_NAME, exc)
