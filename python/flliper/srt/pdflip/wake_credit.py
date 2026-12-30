# SPDX-License-Identifier: Apache-2.0
"""The credit requirement of the wake, as ONE computation: planner guards and order.

fnFL2 H14, 24.09. The proven flip shape (FR_P 0.26/0.45/0.39, FR_D
0.06/0.44/0.365) has been flipping stably since x104. As soon as the residency rises,
the FIRST wake dies (D sleeps, P wakes) after 4 s at W109 (x114c, x114d). The
planner priced the residency (H8, W122) and P's buffer (H5), but not the
credit requirement of the wake -- the dry run let shapes through that at the first wake
end deterministically in the cycle.

THE MECHANICS (from the code, not guessed from the log):

* Sleeper ``s`` (card ``c``) runs the shared order for each tag ``t``
  ``deposit(t) -> pause(t) -> credit.publish(t)``
  (``weight_updater.py``, loop in ``release_memory_occupation``).
  ``deposit(t)`` to a waker on ANOTHER CARD goes over a
  BAR1 ring (4 x 11/32 MiB) and only ends when the waker picks it up
  (``bar1_lanes``: "no 'free' for batch 0" = the collector has not
  started). To the waker on the SAME CARD it is a D2D staging
  (``PDFLIP-SEQ ... on-card D2D staging``), which ends WITHOUT a collector, but holds
  card VRAM until the collect.
* Waker ``w`` (card ``c``) runs the same order (``resume_order`` =
  ``pause_order``, weg2xsn84): for its own tag ``VramCredit.wait_for`` --
  credit comes ONLY from the pauses of the co-located sleeper -- then
  ``resume(t)``, then ``collect(t)``. Foreign tags are no-ops.
* So: the sleeper on card A can only pause its tag ``u`` (target card B)
  once waker B has the credit for ``u``; waker B only gets it
  from the pauses of sleeper B; that one is stuck on a tag whose target is waker A,
  and waker A waits on sleeper A. This is W109, and it is a
  property of ORDER x TAG-GROESSEN x FREE VRAM per card -- so it is computable
  before loading.

``simulate`` plays through exactly this order as a fixpoint (sleeper and
waker compute per card against the same gates as ``VramCredit.wait_for``);
``credit_order`` searches for an order in which a waker always has credit, and
leaves a cycle-free order UNCHANGED; ``verdict_lines`` is the
guard set (W126) with the arithmetic per card.

Pure (no torch, no NVML), so launcher and front can compute it without CUDA.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from flliper.srt.name_compat import tolerant_compile

#: The refusal (dry-run and front). W122 = residency over budget (H8),
#: W123..W125 occupied on the layout switch branch (4e11cd11ad).
REFUSAL_CODE = "W126 PdFlipWakeCreditCycle"

#: Prefix of the planner/front rows, ONE marker for ``grep -c``.
MARKER = "WAKE-CREDIT (#H14)"


@dataclass(frozen=True)
class WakeCard:
    """A card in the flip: the co-located sleeper and waker.

    ``free_mib``: driver-free at flip start (after the sleeper's KV
    pause) -- the ``driver_free`` of the front line ``PDFLIP-FLIP-ORDER``.
    ``floor_mib``: the corridor floor of the WAKER on this card
    (``PDFLIP-CREDIT-FLOOR group=<Waker>``), against which ``wait_for`` grades.
    ``release_mib``: per tag, what the sleeper's pause releases
    (``tms_tag_bytes``, the same number that ``credit.publish`` publishes).
    ``demand_mib``: per tag, what the waker's ``resume`` requires (0/missing =
    no-op for this waker). ``oncard_mib``: per tag, what the sleeper stages for
    the co-located waker on THIS card (``PDFLIP-SEQ lane=cN
    phase=deposit ... slot_bytes``; the ring stays allocated in the leg).
    """

    card: int
    free_mib: float
    floor_mib: float
    release_mib: Mapping[str, float]
    demand_mib: Mapping[str, float]
    oncard_mib: Mapping[str, float] = field(default_factory=dict)
    sleeper: str = ""
    waker: str = ""


@dataclass(frozen=True)
class CardState:
    """The arithmetic of a card at the end (or at standstill) of the run."""

    card: int
    freed_mib: float
    consumed_mib: float
    staged_mib: float
    #: the tag on which the waker stands (None = done), its need and what
    #: what the gate offers (``max`` of the two paths from ``wait_for``)
    waker_tag: Optional[str]
    need_mib: float
    offer_mib: float
    #: the day the sleeper stands on, and the target cards whose waker
    #: does not yet have the credit for it
    sleeper_tag: Optional[str]
    sleeper_waits_on: Tuple[int, ...]
    #: smallest headroom over all grants of this card (offer - need)
    min_headroom_mib: Optional[float]
    min_headroom_tag: Optional[str]

    @property
    def deficit_mib(self) -> float:
        return max(0.0, self.need_mib - self.offer_mib) if self.waker_tag else 0.0


@dataclass(frozen=True)
class WakeRun:
    complete: bool
    order: Tuple[str, ...]
    cards: Tuple[CardState, ...]
    #: the closed cycle (waker card -> sleeper tag -> target card ...)
    #: as ``(schlaefer_karte, ziel_karte, tag)``; empty when done or when
    #: the standstill is not a cycle (then it is pure credit shortage)
    chain: Tuple[Tuple[int, int, str], ...]

    def card(self, c: int) -> CardState:
        for cs in self.cards:
            if cs.card == int(c):
                return cs
        raise KeyError(c)


def _owners(cards: Sequence[WakeCard], tag: str) -> List[int]:
    return [wc.card for wc in cards if float(wc.demand_mib.get(tag, 0.0) or 0.0) > 0.0]


#: The on-card lane holds this many staging buffers allocated (``PDFLIP-SEQ
#: prime lane=cN drained=1 depth=2``; persist/reuse, never free in the leg).
STAGING_DEPTH = 2
#: ``FLLIPER_PDFLIP_WAKE_COLLECT_WORKERS`` (Default 2): the waker may give the credit
#: for position k only fetch when the collects up to k-1-n are done
#: (weg2xsn110 bound, ``_wake_futs[-(n+1)].result()``).
COLLECT_RUNAHEAD = 2


def simulate(order: Sequence[str], cards: Sequence[WakeCard], *,
             depth: int = STAGING_DEPTH,
             collect_runahead: Optional[int] = COLLECT_RUNAHEAD,
             double_staging: bool = False,
             one_staging: bool = False,
             unstaged: Sequence[str] = (),
             behind_these: Sequence[str] = ()) -> WakeRun:
    """The order as a fixed point: how far do sleeper and waker get?

    Waker per card, in turn: no-op tags run through; an own tag
    is granted if ONE of the two paths of ``VramCredit.wait_for``
    holds -- (a) counter ``freed - consumed - staged >= need`` (the staging
    is booked on the counter, xsn269) AND allocatable ``phys - floor >=
    need``, or (b) the card itself ``phys - floor >= need`` (xsn290/x37;
    H11: the live staging is already missing in the free reading) -- with
    ``phys = free + freed - consumed - staged``.

    Sleeper per card, in turn: stages the on-card share for the
    co-located owner (immediately, without a collector), then waits until EVERY
    owner on ANOTHER card has been granted the tag (BAR1:
    the deposit only ends with the collect), pauses (``freed += release``).
    The on-card staging is a ring of ``depth`` buffers that REMAIN
    allocated in the leg (``PDFLIP-SEQ persist ... reuse``): live are the
    ``depth`` largest tags of this card staged so far.

    ``collect_runahead`` (n): the waker fetches the credit for position k only
    when the collects of its tags up to position k-1-n are done; a collect
    is done when every sleeper with bytes of this tag has reached it.
    ``None`` = unbounded.

    ``double_staging``: path (b) deducts the staging a SECOND time from the
    free reading -- this is how ``wait_for`` computed BEFORE H11 (2f4dcf6893,
    FLLIPER_PDFLIP_CREDIT_LIVE_STAGING); the boots x100..x114d run this way.

    ``one_staging``: the sleeper has ONE staging a leg, as large as its largest
    on-card share (FLLIPER_PDFLIP_ONCARD_STAGE_KEPT; ``depth`` says nothing
    then). Its room is left alone from the beginning until the waker on this
    card has taken the last share (wake_room.Look), and the sleeper puts the
    next share into it only when the waker has taken the one before.
    ``unstaged``: tags for which the waker does not leave that room alone (it
    takes them before the first of the weights). ``behind_these``: tags the
    sleeper gives up only when the waker on this very card has taken all of the
    ``unstaged`` ones; of the weights it waits for the other cards alone.

    Held against the metal (first wake D->P, each boot under ITS own
    credit rule): x101..x113 and x115/x116 run through, x100/x114c/x114d
    end in the cycle -- 17 of 17 as measured (H14 batch over the logs; in the
    test the six fixture boots x104/x113/x114c/x114d/x115/x116), x114c with
    exactly the W109 chain of its log (``test_pdflip_wake_credit_h14``).
    """
    order = list(order)
    n = len(order)
    by = {wc.card: wc for wc in cards}
    owners = {t: _owners(cards, t) for t in order}
    s_idx = {c: 0 for c in by}
    w_idx = {c: 0 for c in by}
    freed = {c: 0.0 for c in by}
    consumed = {c: 0.0 for c in by}
    staged: Dict[int, float] = {c: 0.0 for c in by}
    ring: Dict[int, List[float]] = {c: [] for c in by}
    staged_done: Dict[int, set] = {c: set() for c in by}
    granted: Dict[int, set] = {c: set() for c in by}
    headroom: Dict[int, Tuple[Optional[float], Optional[str]]] = {c: (None, None) for c in by}

    shares = {c: [j for j, t in enumerate(order) if float(wc.oncard_mib.get(t, 0.0) or 0.0) > 0.0] for c, wc in by.items()}
    largest = {c: max([0.0, *(float(wc.oncard_mib[order[j]]) for j in shares[c])]) for c, wc in by.items()}

    def stands(c: int) -> bool:
        """``one_staging``: the staging of this card has been taken."""
        return any(order[j] in staged_done[c] for j in shares[c])

    def offer(c: int) -> float:
        wc = by[c]
        if not one_staging:
            st = staged[c]
        elif all(collected(c, j) for j in shares[c]):
            st = 0.0
        else:
            st = largest[c] if stands(c) or w_idx[c] >= n or order[w_idx[c]] not in unstaged else 0.0
        phys = wc.free_mib + freed[c] - consumed[c] - st
        counter = freed[c] - consumed[c] - st
        alloc = phys - wc.floor_mib
        path_a = min(counter, alloc)
        path_b = alloc - (st if double_staging else 0.0)
        return max(path_a, path_b)

    holders = {t: [wc.card for wc in cards if float(wc.release_mib.get(t, 0.0) or 0.0) > 0.0]
               for t in order}

    def collected(c: int, j: int) -> bool:
        t = order[j]
        if float(by[c].demand_mib.get(t, 0.0) or 0.0) <= 0.0:
            return True
        return t in granted[c] and all(s_idx[h] >= j for h in holders[t])

    progress = True
    while progress:
        progress = False
        for c, wc in by.items():
            while w_idx[c] < n:
                t = order[w_idx[c]]
                need = float(wc.demand_mib.get(t, 0.0) or 0.0)
                if need <= 0.0:
                    w_idx[c] += 1
                    progress = True
                    continue
                if collect_runahead is not None and not all(
                        collected(c, j) for j in range(0, w_idx[c] - int(collect_runahead))):
                    break
                o = offer(c)
                if o + 1e-9 < need and need > 1e-9:      # (a demand of nothing: it only has to arrive)
                    break
                h, _ = headroom[c]
                if h is None or o - need < h:
                    headroom[c] = (o - need, t)
                consumed[c] += need
                granted[c].add(t)
                w_idx[c] += 1
                progress = True
        for c, wc in by.items():
            while s_idx[c] < n:
                t = order[s_idx[c]]
                rel = float(wc.release_mib.get(t, 0.0) or 0.0)
                own = owners[t]
                if rel <= 0.0 and not own:
                    s_idx[c] += 1
                    progress = True
                    continue
                if one_staging and s_idx[c] in shares[c] and (
                        any(order[j] not in granted[c] for j in shares[c] if j < s_idx[c])
                        or (not stands(c) and wc.free_mib + freed[c] - consumed[c] - wc.floor_mib < largest[c])):
                    break
                if c in own and t not in staged_done[c]:
                    staged_done[c].add(t)
                    b = float(wc.oncard_mib.get(t, 0.0) or 0.0)
                    if b > 0.0:
                        ring[c].append(b)
                        # the on-card lane keeps its last ``depth`` staging
                        # buffers ALLOCATED (persist/reuse, never freed inside
                        # the leg): its live bytes are the largest ``depth``
                        # tags it has staged so far
                        staged[c] = sum(sorted(ring[c], reverse=True)[:depth])
                        progress = True
                if t in behind_these and any(u not in granted[c] for u in unstaged if float(wc.demand_mib.get(u, 0.0) or 0.0) > 0.0):
                    break
                cross = [o for o in own if o != c]
                if rel > 0.0 and any(t not in granted[o] for o in cross):
                    break
                freed[c] += rel
                s_idx[c] += 1
                progress = True
    complete = all(s_idx[c] >= n and w_idx[c] >= n for c in by)
    states = []
    for c, wc in by.items():
        wt = order[w_idx[c]] if w_idx[c] < n else None
        st_tag = order[s_idx[c]] if s_idx[c] < n else None
        waits = tuple(o for o in owners.get(st_tag, []) if o != c and st_tag not in granted[o]) if st_tag else ()
        h, ht = headroom[c]
        states.append(CardState(
            card=c,
            freed_mib=freed[c],
            consumed_mib=consumed[c],
            staged_mib=staged[c],
            waker_tag=wt,
            need_mib=float(wc.demand_mib.get(wt, 0.0) or 0.0) if wt else 0.0,
            offer_mib=offer(c) if wt else 0.0,
            sleeper_tag=st_tag,
            sleeper_waits_on=waits,
            min_headroom_mib=h,
            min_headroom_tag=ht,
        ))
    chain: Tuple[Tuple[int, int, str], ...] = ()
    if not complete:
        chain = _cycle(states)
    return WakeRun(complete=complete, order=tuple(order), cards=tuple(states), chain=chain)


def _cycle(states: Sequence[CardState]) -> Tuple[Tuple[int, int, str], ...]:
    """Waker card c waits for sleeper c; sleeper c waits for the grant
    of the waker on card d for its tag -- the first closed path."""
    st = {s.card: s for s in states}
    for start in st:
        if not st[start].waker_tag:
            continue
        path: List[Tuple[int, int, str]] = []
        seen: List[int] = []
        cur = start
        while cur not in seen:
            seen.append(cur)
            s = st[cur]
            if not s.waker_tag or not s.sleeper_waits_on:
                break
            nxt = s.sleeper_waits_on[0]
            path.append((cur, nxt, str(s.sleeper_tag)))
            cur = nxt
        else:
            i = seen.index(cur)
            return tuple(path[i:])
    return ()


#: Tags that keep their slot at the END: the base tag ends the sleep
#: (``weights_family_tags``), the front appends ``rest`` at the end.
PINNED_TAIL = ("weights",)


def _progress(run: WakeRun) -> Tuple[int, float]:
    """How far a run got: ``(fertig, MiB bewegt minus Fehlbetrag)``.

    The measure of the order search (H54): granted plus freed MiB of all
    cards, the shortfall of the standing wakers deducted threefold -- a move
    that brings a waker closer to its need counts, even if no
    further step falls yet."""
    if run.complete:
        return 1, 0.0
    return 0, sum(c.consumed_mib + c.freed_mib - 3.0 * c.deficit_mib for c in run.cards)


#: H54: the key of the front table, with which the front's guard says,
#: that its passage stands on the search over full simulations.
SEARCH_KEY = "D->P-search"

#: H54: at most this many improvement rounds (per round all individual moves,
#: (n-1)^2 simulations); the search ends earlier as soon as an order carries
#: or no move improves anymore.
SEARCH_ROUNDS = 48


def search_order(order: Sequence[str], cards: Sequence[WakeCard], *,
                 pinned_tail: Sequence[str] = PINNED_TAIL,
                 rounds: int = SEARCH_ROUNDS, **sim) -> Tuple[List[str], WakeRun, int]:
    """H54: an order whose FULL simulation runs through -- from the given one.

    ``credit_order`` builds greedily over PREFIXES, and a prefix simulation
    knows no warmup of the sleepers beyond the prefix: fnFL2x162
    (FR_P 0.410/0.712) states there "NO order funds the wake (stuck after 3 of
    18 tags)", because even ``[weights_0]`` alone does not carry card 1 (D TP0
    frees 1426 MiB and stages 715 for a 2246-MiB tag) -- in the real
    leg, however, D TP0 keeps running and frees ``weights_1``. Here the
    whole order is simulated, exactly as ``simulate`` computes the wake (warmup,
    staging ring, collect warmup), and steepest ascent via single moves
    (one tag to another slot; the base tag stays at the back) per
    :func:`_progress`. Deterministic, from the given order, so as
    close to it as the ascent allows; the first order that carries is
    taken. Return ``(ordnung, run, zuege)`` (``zuege`` = applied
    single moves); if the best run does not go through, ``run.complete``
    is False."""
    tail = [t for t in order if t in set(pinned_tail)]
    cur = [t for t in order if t not in set(pinned_tail)]
    run = simulate(cur + tail, cards, **sim)
    score = _progress(run)
    moves = 0
    for _ in range(max(0, int(rounds))):
        if run.complete:
            break
        best = None
        for i in range(len(cur)):
            for j in range(len(cur)):
                if i == j:
                    continue
                cand = list(cur)
                cand.insert(j, cand.pop(i))
                r = simulate(cand + tail, cards, **sim)
                s = _progress(r)
                if s > score and (best is None or s > best[0]):
                    best = (s, cand, r)
                    if r.complete:
                        break
            if best is not None and best[2].complete:
                break
        if best is None:
            break
        score, cur, run = best
        moves += 1
    return cur + tail, run, moves


def _greedy_order(order: Sequence[str], cards: Sequence[WakeCard], *,
                  pinned_tail: Sequence[str] = PINNED_TAIL,
                  **sim) -> Tuple[Optional[List[str]], Optional[WakeRun], str]:
    """The greedy prefix construction of :func:`credit_order`: ``(ordnung, run, "")``
    if the done order runs FULLY through, otherwise ``(None, None, warum)``."""
    order = list(order)
    tail = [t for t in order if t in set(pinned_tail)]
    prefix: List[str] = []
    rest = [t for t in order if t not in set(pinned_tail)]
    while rest:
        pick = None
        for cand in rest:
            if simulate(prefix + [cand], cards, **sim).complete:
                pick = cand
                break
        if pick is None:
            return None, None, ("credit order: NO order funds the wake (stuck after %s of %d "
                                "tags) -- given order kept" % (len(prefix), len(order)))
        prefix.append(pick)
        rest.remove(pick)
    prefix += tail
    full = simulate(prefix, cards, **sim)
    if full.complete:
        return prefix, full, ""
    return None, None, ("credit order: the greedy order %s still ends in a cycle under "
                        "run-ahead staging -- given order kept" % prefix)


#: LEAST-DEFICIT (02.10., NF y6u D->P 2->3 / 4->5): the uniform free uplift
#: per card, in MiB, at which :func:`least_deficit_order` asks again whether
#: SOME order is funded. A question to the model, never a reservation: the
#: uplift is not booked anywhere and the order is all that leaves.
LEAST_DEFICIT_UPLIFT_MIB = (256, 512, 1024, 1536, 2048, 3072, 4096)


def least_deficit_order(order: Sequence[str], cards: Sequence[WakeCard], *,
                        pinned_tail: Sequence[str] = PINNED_TAIL,
                        uplifts: Sequence[float] = LEAST_DEFICIT_UPLIFT_MIB,
                        **sim) -> Optional[Tuple[List[str], float]]:
    """When NO order carries at the measured ``free``: the order that carries with
    the smallest uniform surcharge per card -- or None.

    y6u (01.10., driver_free {0: 1281, 1: 2212, 2: 1269}): the
    greedy build found nothing at the measured free, the given order stayed
    standing -- and ran on the metal exactly into its cycle (sleeper1
    weights_15 -> waker2, sleeper2 weights_11 -> waker1; W109b spill after
    1,5-1,9 s deposit stall). The model is pessimistic there (the
    planner's tag table knows the size of the D tags from boot start,
    not the grown one, see ``front_order``), so "none carries" is
    no statement about the metal -- but it is about WHICH order comes
    closest to carrying: the given one only from +2048..3072 MiB, the rearranged one from
    +512. This function returns the order that carries at the earlier surcharge;
    if the GIVEN one carries at the same stage, it stays (the proven
    form keeps its path), likewise if none carries up to the last stage.
    Return ``(ordnung, aufschlag_mib)``."""
    order = list(order)
    for up in uplifts:
        lifted = [replace(wc, free_mib=float(wc.free_mib) + float(up)) for wc in cards]
        if simulate(order, lifted, **sim).complete:
            return None
        found, _run, _why = _greedy_order(order, lifted, pinned_tail=pinned_tail, **sim)
        if found is not None:
            return (found, float(up)) if found != order else None
    return None


#: Marker of the lockstep order (NF y7o, 02.10.), ONE token for ``grep -c``.
LEG_ORDER_MARKER = "PDFLIP-LEG-ORDER"


def first_claim(order: Sequence[str], wc: WakeCard) -> Optional[int]:
    """Position of the first tag that this card's waker requires (None = none)."""
    for k, t in enumerate(order):
        if float(wc.demand_mib.get(t, 0.0) or 0.0) > 0.0:
            return k
    return None


def lockstep_offer(order: Sequence[str], cards: Sequence[WakeCard], card: int, k: int, *,
                   depth: int = STAGING_DEPTH, double_staging: bool = False,
                   **_sim) -> Tuple[float, float, List[str]]:
    """What the gate of the card ``card`` offers at position ``k``, if ONLY the
    pauses count that cannot wait on this claim.

    NF y7o (02.10., D->P ep3/9/11/13): PP2's first tag
    ``weights_14`` (4014 MiB) stood at position 3; D TP2 had paused
    ``weights_0/9/1/14`` up to that point (4292 MiB published, 406 MiB staging
    booked -> balance 3885, 128 short), the card path needed free >= 4014
    + 858. The NEXT pause of TP2 (``weights_10``, deposit to PP1 on
    card 0) depended on PP1's grant, PP1 on TP1, TP1 on the deposit of
    ``weights_14`` to PP2 -- a convoy over three ranks, 0,9-1,3 s per
    first claim. ``simulate`` does not see this as an error (the fixed point
    runs through), only as wait time.

    Counted are the pauses of the co-located sleeper at positions
    ``< k`` and the one at ``k`` itself, if the tag has ONLY owners on this
    card (on-card staging ends without collector). Staging and gate as in
    :func:`simulate`. Return ``(angebot, bedarf, pausiert_davor)``."""
    by = {wc.card: wc for wc in cards}
    wc = by[int(card)]
    # Tags of the release table that are NOT in the order (NF: D TP0's
    # ``weights_draft``, 1556 MiB), the sleeper gives before the family loop
    # free (DRAFT-PARK) -- y7o PP0 ``weights_0``: ``published=1556`` before the
    # first family pause. So they cover every claim.
    in_order = set(order)
    pre = [t for t, v in wc.release_mib.items()
           if t not in in_order and float(v or 0.0) > 0.0]
    freed = sum(float(wc.release_mib[t]) for t in pre)
    consumed = 0.0
    ring: List[float] = []
    paused: List[str] = list(pre)
    for j in range(int(k) + 1):
        t = order[j]
        own = _owners(cards, t)
        if wc.card in own:
            b = float(wc.oncard_mib.get(t, 0.0) or 0.0)
            if b > 0.0:
                ring.append(b)
        rel = float(wc.release_mib.get(t, 0.0) or 0.0)
        if j < int(k):
            consumed += float(wc.demand_mib.get(t, 0.0) or 0.0)
            if rel > 0.0:
                freed += rel
                paused.append(t)
        elif rel > 0.0 and all(o == wc.card for o in own):
            freed += rel
            paused.append(t)
    st = sum(sorted(ring, reverse=True)[:depth])
    counter = freed - consumed - st
    alloc = wc.free_mib + counter - wc.floor_mib
    offer = max(min(counter, alloc), alloc - (st if double_staging else 0.0))
    return offer, float(wc.demand_mib.get(order[int(k)], 0.0) or 0.0), paused


def short_claims(order: Sequence[str], cards: Sequence[WakeCard],
                 **sim) -> List[Tuple[int, int, str, float, float]]:
    """All claims that :func:`lockstep_offer` does NOT cover:
    ``(position, karte, tag, angebot, bedarf)``, by position."""
    out = []
    for wc in cards:
        for k, t in enumerate(order):
            if float(wc.demand_mib.get(t, 0.0) or 0.0) <= 0.0:
                continue
            offer, need, _p = lockstep_offer(order, cards, wc.card, k, **sim)
            if offer + 1e-9 < need:
                out.append((k, wc.card, t, offer, need))
    return sorted(out)


def _deficits(order: Sequence[str], cards: Sequence[WakeCard], **sim) -> Dict[Tuple[int, str], float]:
    """``(karte, tag) -> Fehlbetrag`` of each Claim (0 = covered)."""
    out: Dict[Tuple[int, str], float] = {}
    for wc in cards:
        for k, t in enumerate(order):
            if float(wc.demand_mib.get(t, 0.0) or 0.0) <= 0.0:
                continue
            offer, need, _p = lockstep_offer(order, cards, wc.card, k, **sim)
            out[(wc.card, t)] = max(0.0, need - offer)
    return out


#: At most that many individual moves per flip (at most one per card is enough
#: for the first claim; the bound holds the front computation short).
LOCKSTEP_ROUNDS = 6


def lockstep_claims(order: Sequence[str], cards: Sequence[WakeCard], *,
                    pinned_tail: Sequence[str] = PINNED_TAIL,
                    rounds: int = LOCKSTEP_ROUNDS,
                    **sim) -> Tuple[List[str], List[str]]:
    """The FIRST claim of each waker stands behind the pauses that cover it
    (NF y7o, convoy -- see :func:`lockstep_offer`).

    For each card whose first claim after :func:`lockstep_offer` is not
    covered, the smallest single move (a tag to another position, the
    base tag stays at the back), after which it is covered -- taken only if
    NO claim of any card thereby gets a greater shortfall
    and :func:`simulate` does not get worse (a passing order
    stays passing). The move can push the claim back or
    pull a tag whose pause covers it in front of it; which one, the
    smallest shift alone decides. No byte of reserve, no cap, no
    floor deduction: only the order. Return value ``(ordnung, notizen)``; an
    order with covered first claims comes back UNCHANGED."""
    pinned = set(pinned_tail)
    tail = [t for t in order if t in pinned]
    cur = [t for t in order if t not in pinned]
    base = simulate(cur + tail, cards, **sim)
    notes: List[str] = []
    for _ in range(max(0, int(rounds))):
        defs = _deficits(cur + tail, cards, **sim)
        target = None
        for wc in sorted(cards, key=lambda w: (first_claim(cur, w) or 0, w.card)):
            k = first_claim(cur, wc)
            if k is not None and defs.get((wc.card, cur[k]), 0.0) > 1e-9:
                target = (wc, cur[k])
                break
        if target is None:
            break
        wc, t = target
        cands = []
        for i in range(len(cur)):
            for j in range(len(cur)):
                if i != j:
                    cands.append((abs(i - j), i, j))
        taken = None
        for _d, i, j in sorted(cands):
            cand = list(cur)
            cand.insert(j, cand.pop(i))
            k2 = first_claim(cand, wc)
            if k2 is None or cand[k2] != t:
                continue
            offer, need, paused = lockstep_offer(cand + tail, cards, wc.card, k2, **sim)
            if offer + 1e-9 < need:
                continue
            d2 = _deficits(cand + tail, cards, **sim)
            if any(v > defs.get(key, 0.0) + 1e-6 for key, v in d2.items()):
                continue
            run = simulate(cand + tail, cards, **sim)
            if base.complete and not run.complete:
                continue
            taken = (i, j, cand, run, offer, need, paused)
            break
        if taken is None:
            notes.append("card%d first_claim=%s SHORT %.0f MiB: no single move funds it without "
                         "a larger deficit elsewhere -- kept" % (wc.card, t, defs[(wc.card, t)]))
            break
        i, j, cand, run, offer, need, paused = taken
        notes.append("card%d first_claim=%s: %s %d->%d (offer %.0f >= need %.0f after %s)"
                     % (wc.card, t, cur[i], i, j, offer, need, ",".join(paused)))
        cur, base = cand, run
    return cur + tail, notes


def leg_order_lines(order: Sequence[str], cards: Sequence[WakeCard], **sim) -> List[str]:
    """One row per card: the first claim of the waker and the tags that the
    co-located sleeper paused before it -- the proof of order at the metal."""
    lines = []
    for wc in sorted(cards, key=lambda w: w.card):
        k = first_claim(order, wc)
        if k is None:
            continue
        offer, need, paused = lockstep_offer(order, cards, wc.card, k, **sim)
        short = [t for _k, c, t, _o, _n in short_claims(order, cards, **sim) if c == wc.card]
        lines.append("%s card=%d first_claim=%s pos=%d paused_first=%s offer_mib=%.0f need_mib=%.0f "
                     "lockstep=%s short_claims=%s"
                     % (LEG_ORDER_MARKER, wc.card, order[k], k, ",".join(paused), offer, need,
                        "funded" if offer + 1e-9 >= need else "SHORT", ",".join(short) or "-"))
    return lines


def credit_order(order: Sequence[str], cards: Sequence[WakeCard], *,
                 pinned_tail: Sequence[str] = PINNED_TAIL, search: bool = False,
                 least_deficit: bool = False,
                 **sim) -> Tuple[List[str], WakeRun, str]:
    """An order where a waker always has credit -- or the given one.

    FIRST simulate the given order: if it runs through, it comes back
    UNVERAENDERT (the proven form keeps its path byte for
    byte). Only when it ends in a cycle, greedily anew: per step the first day
    in the given priority, whose prefix simulation runs through (no
    warmup of the sleepers beyond the prefix -- that is the conservative
    side: warmup only adds pauses). The finished order is simulated once
    more FULLY (with warmup and staging); only when THAT runs through,
    it is taken, otherwise the given one stays standing and the verdict names
    the cycle. Return ``(ordnung, run, warum)``.

    ``search`` (H54, FLLIPER_PDFLIP_ENABLE_FLIP_ORDER_CREDIT_SEARCH): if
    the greedy build finds no order, :func:`search_order` keeps searching over FULL
    simulations; only when that too carries none, does the given one stay
    standing. Planner guard (``verdict_lines``) and front (``front_order``)
    both call this function -- the same question on both sides of the seam.

    ``least_deficit`` (02.10., FLLIPER_PDFLIP_FLIP_ORDER_LEAST_DEFICIT, only the
    front): if even then no order carries, do not leave the given one
    standing if :func:`least_deficit_order` finds one that is closer
    to carrying. The run stays the one at the MEASURED free (incomplete, the
    W126 text of the front stays); the planner's guard asks without.
    """
    order = list(order)
    base = simulate(order, cards, **sim)
    if base.complete:
        return order, base, "credit order: the given order funds every wake step (unchanged)"
    found, full, greedy_why = _greedy_order(order, cards, pinned_tail=pinned_tail, **sim)
    if found is not None and full is not None:
        return found, full, (
            "credit order: the given order ends in a credit cycle %s; reordered so every "
            "wake step is funded" % _chain_text(base.chain))
    if search:
        found, run, moved = search_order(order, cards, pinned_tail=pinned_tail, **sim)
        if run.complete:
            return found, run, (
                "credit order: the given order ends in a credit cycle %s; the greedy prefix build "
                "found none (prefixes know no sleeper run-ahead), the full-simulation search (H54) "
                "funds every wake step after %d single-tag move(s)"
                % (_chain_text(base.chain), moved))
        greedy_why = greedy_why.replace(
            " -- given order kept",
            "; the full-simulation search (H54) found none either -- given order kept")
    if least_deficit:
        ld = least_deficit_order(order, cards, pinned_tail=pinned_tail, **sim)
        if ld is not None:
            new, up = ld
            return new, simulate(new, cards, **sim), greedy_why.replace(
                " -- given order kept",
                "; LEAST-DEFICIT: this order is funded from +%d MiB free per card on, the given "
                "order (%s at the measured free) not at that uplift -- reordered instead of "
                "keeping the given order (y6u: kept, it cycled and W109b spilled after 1.5-1.9 s)"
                % (int(up), _chain_text(base.chain)))
    return order, base, greedy_why


def _chain_text(chain: Sequence[Tuple[int, int, str]]) -> str:
    if not chain:
        return "(no cycle: plain credit shortage)"
    return " -> ".join(
        "sleeper@card%d blocked depositing %s to waker@card%d" % (s, t, d) for s, d, t in chain)


def card_line(wc: WakeCard, cs: CardState) -> str:
    """The arithmetic of ONE card, literally."""
    head = "card%d %s/%s: free %.0f - floor %.0f" % (
        cs.card, wc.sleeper or "sleeper", wc.waker or "waker", wc.free_mib, wc.floor_mib)
    if cs.waker_tag is None:
        h = ("" if cs.min_headroom_mib is None else
             ", tightest headroom %.0f MiB at %s" % (cs.min_headroom_mib, cs.min_headroom_tag))
        return head + (" + freigegeben %.0f - verbraucht %.0f -> FERTIG%s"
                       % (cs.freed_mib, cs.consumed_mib, h))
    txt = head + (" + freigegeben %.0f - verbraucht %.0f - staged %.0f -> Angebot %.0f "
                  "fuer %s (Bedarf %.0f) = FEHLT %.0f MiB"
                  % (cs.freed_mib, cs.consumed_mib, cs.staged_mib, cs.offer_mib,
                     cs.waker_tag, cs.need_mib, cs.deficit_mib))
    if cs.sleeper_tag and cs.sleeper_waits_on:
        txt += "; sleeper stands before the pause of %s (deposit to card%s without collector)" % (
            cs.sleeper_tag, ",".join(str(x) for x in cs.sleeper_waits_on))
    return txt


def verdict_lines(order: Sequence[str], cards: Sequence[WakeCard], *, label: str,
                  reorder: bool, search: bool = False,
                  **sim) -> Tuple[List[str], Optional[str], List[str]]:
    """``(zeilen, verweigerung_oder_None, gewaehlte_ordnung)`` for the guard.

    ``reorder``: whether the runtime drives the credit order
    (``FLLIPER_PDFLIP_FLIP_ORDER_CREDIT``). Then the guard only refuses if
    the credit order also finds no path; otherwise already if the given
    order ends in the cycle. ``search``: the credit order keeps searching after the
    greedy build over full simulations (H54) -- only with ``reorder``.
    """
    by = {wc.card: wc for wc in cards}
    base = simulate(order, cards, **sim)
    chosen, run, why = (credit_order(order, cards, search=search, **sim) if reorder
                        else (list(order), base, "credit order OFF (FLLIPER_PDFLIP_FLIP_ORDER_CREDIT=0)"))
    lines = ["%s %s: order %s -- %s" % (MARKER, label, list(chosen), why)]
    for cs in run.cards:
        lines.append("%s %s %s" % (MARKER, label, card_line(by[cs.card], cs)))
    if run.complete:
        return lines, None, chosen
    stuck = [cs for cs in run.cards if cs.waker_tag is not None and cs.deficit_mib > 0]
    refusal = (
        "%s: %s -- the first wake ends deterministically %s: %s. Per card: %s. This "
        "form cannot flip (no order found in which a sleeper gives back the tag of "
        "the waker beside it before the first deposit that nobody collects); lower "
        "the residency or cut the tags smaller."
        % (REFUSAL_CODE, label,
           "im Kreditzyklus" if run.chain else "im Kreditmangel",
           _chain_text(run.chain),
           " | ".join(card_line(by[cs.card], cs) for cs in stuck) or "-")
    )
    return lines, refusal, chosen


# ---------------------------------------------------------------------------
# Measurement: one reference from the logs of ONE boot (the first Wake, D -> P)
# ---------------------------------------------------------------------------

_RX_ORDER = tolerant_compile(
    r"PDFLIP-FLIP-ORDER epoch=0 src=D driver_free=(\{[^}]*\}) pause_order=(\[[^\]]*\])")
_RANK = r"\[(?:[0-9-]+ [0-9:]+ )?"
_RX_P_RELEASE = tolerant_compile(
    _RANK + r"PP(\d+)\] PDFLIP-DC-BREAKDOWN stage=release tags=\['kv_cache', 'weights_0'"
    r".*? tms_paused \d+ (\{[^}]*\})")
_RX_D_RELEASE = tolerant_compile(
    _RANK + r"TP(\d+)\] PDFLIP-DC-BREAKDOWN stage=release tags=\['kv_cache', 'cuda_graph'\]"
    r".*? tms_resident \d+ (\{[^}]*\})")
_RX_FLOOR = tolerant_compile(_RANK + r"PP(\d+)\] PDFLIP-CREDIT-FLOOR card=\S+ group=P floor_mib=(\d+)")
_RX_ROWS = re.compile(
    _RANK + r"(PP|TP)(\d+)\] MoE expert-offload active on layer \d+: .*?\(buffer=(\d+),")
#: H59: the same row type, the layer per PP rank (for the intersection of the reference)
_RX_P_LAYER = re.compile(_RANK + r"PP(\d+)\] MoE expert-offload active on layer (\d+):")
_RX_ONCARD = tolerant_compile(
    _RANK + r"TP(\d+)\] PDFLIP-SEQ lane=c\d+ phase=deposit handshake=\S+ descs=\d+ slot=\d+ "
    r"slot_bytes=(\d+)")
_RX_TAGTIME = tolerant_compile(_RANK + r"TP(\d+)\] PDFLIP-SLEEP-TAG-TIME tag=(\w+)")


def _family(d: Mapping[str, float]) -> Dict[str, float]:
    return {str(k): float(v) for k, v in d.items() if str(k).startswith("weights")}


@dataclass(frozen=True)
class WakeReference:
    """The first wake (D sleeps, P wakes) of ONE measured boot.

    Everything measured from the boot's own rows: ``free`` and ``order``
    (front ``PDFLIP-FLIP-ORDER epoch=0``), P tags (``tms_paused`` of the first
    P sleep), D tags (``tms_resident`` at flip start), P floors
    (``PDFLIP-CREDIT-FLOOR group=P``), buffer rows per rank (``MoE
    expert-offload active ... buffer=``), on-card staging per D rank and tag
    (``PDFLIP-SEQ lane=cN phase=deposit ... slot_bytes``). Cards: PP stage s
    and D rank s share one card (form A: ``p_card[s]``).
    """

    source: str
    free: Mapping[int, float]
    order: Tuple[str, ...]
    p_card: Tuple[int, ...]
    p_tags: Tuple[Mapping[str, float], ...]
    p_rows: Tuple[int, ...]
    p_floor: Tuple[float, ...]
    d_tags: Tuple[Mapping[str, float], ...]
    d_rows: Tuple[int, ...]
    d_oncard: Tuple[Mapping[str, float], ...]
    #: H59: the first layer of each P stage of THIS boot (smallest ``MoE
    #: expert-offload active on layer N`` per PP rank) -- from that the P-cut
    #: of the reference. Empty = not measured (the built-in reference carries
    #: its cut in the REFERENCE_KEY).
    p_first_layers: Tuple[int, ...] = ()


def reference_p_split(ref: "WakeReference", n_layers: int) -> Optional[Tuple[int, ...]]:
    """H59: the P cut at which the reference is MEASURED (from the first
    layers per stage and ``n_layers``), or ``None``, if the reference does
    not know it. The P tags of the reference lie on the cards of THIS
    cut; a different cut shifts whole tags between the cards,
    and that is no delta of the buffer rule."""
    firsts = tuple(int(x) for x in ref.p_first_layers)
    if not firsts or len(firsts) != len(ref.p_card) or list(firsts) != sorted(firsts):
        return None
    bounds = list(firsts) + [int(n_layers)]
    split = tuple(bounds[i + 1] - bounds[i] for i in range(len(firsts)))
    if firsts[0] != 0 or any(n <= 0 for n in split):
        return None
    return split


def reference_from_logs(p_text: str, d_text: str, front_text: str, *, source: str,
                        p_card: Sequence[int]) -> WakeReference:
    """The reference from the three logs; if a line is missing, ``ValueError``."""
    import ast

    m = _RX_ORDER.search(front_text)
    if m is None:
        raise ValueError("%s: no PDFLIP-FLIP-ORDER epoch=0 src=D row" % source)
    free = {int(k): float(v) for k, v in ast.literal_eval(m.group(1)).items()}
    order = tuple(ast.literal_eval(m.group(2)))
    n = len(p_card)
    p_tags: Dict[int, Dict[str, float]] = {}
    for mm in _RX_P_RELEASE.finditer(p_text):
        p_tags.setdefault(int(mm.group(1)), _family(ast.literal_eval(mm.group(2))))
    d_tags: Dict[int, Dict[str, float]] = {}
    for mm in _RX_D_RELEASE.finditer(d_text):
        d_tags.setdefault(int(mm.group(1)), _family(ast.literal_eval(mm.group(2))))
    floors: Dict[int, float] = {}
    for mm in _RX_FLOOR.finditer(p_text):
        floors.setdefault(int(mm.group(1)), float(mm.group(2)))
    rows: Dict[Tuple[str, int], int] = {}
    for text in (p_text, d_text):
        for mm in _RX_ROWS.finditer(text):
            rows.setdefault((mm.group(1), int(mm.group(2))), int(mm.group(3)))
    first_layer: Dict[int, int] = {}
    for mm in _RX_P_LAYER.finditer(p_text):
        s, layer = int(mm.group(1)), int(mm.group(2))
        first_layer[s] = min(first_layer.get(s, layer), layer)
    # the first flip's on-card staging per D rank and tag: the slot_bytes of
    # the c-lane handshakes since that rank's previous SLEEP-TAG-TIME line
    oncard: Dict[int, Dict[str, float]] = {}
    pending: Dict[int, float] = {}
    for line in d_text.splitlines():
        mm = _RX_ONCARD.search(line)
        if mm:
            r = int(mm.group(1))
            pending[r] = pending.get(r, 0.0) + int(mm.group(2)) / float(1 << 20)
            continue
        mm = _RX_TAGTIME.search(line)
        if mm:
            r = int(mm.group(1))
            if pending.get(r):
                oncard.setdefault(r, {}).setdefault(mm.group(2), pending[r])
            pending[r] = 0.0
    missing = [("P", s) for s in range(n) if s not in p_tags] + [
        ("D", r) for r in range(n) if r not in d_tags] + [
        ("floor", s) for s in range(n) if s not in floors] + [
        (g, i) for g in ("PP", "TP") for i in range(n) if (g, i) not in rows]
    if missing:
        raise ValueError("%s: Referenzzeilen fehlen: %s" % (source, missing))
    return WakeReference(
        source=source, free=free, order=order, p_card=tuple(int(c) for c in p_card),
        p_tags=tuple(p_tags[s] for s in range(n)),
        p_rows=tuple(rows[("PP", s)] for s in range(n)),
        p_floor=tuple(floors[s] for s in range(n)),
        d_tags=tuple(d_tags[r] for r in range(n)),
        d_rows=tuple(rows[("TP", r)] for r in range(n)),
        d_oncard=tuple(dict(oncard.get(r, {})) for r in range(n)),
        p_first_layers=(tuple(first_layer[s] for s in range(n))
                        if all(s in first_layer for s in range(n)) else ()),
    )


def wake_cards(ref: WakeReference) -> List[WakeCard]:
    """The cards of the reference wake (D sleeps, P wakes), as measured.

    Tags whose on-card staging the reference boot no longer reached (it
    died before), get the median share ``staged/tag`` of THIS rank from
    its measured individual owner tags, proportional to the need of the
    co-located stage (shared tags like ``weights_9`` go to two stages)."""
    out: List[WakeCard] = []
    for s, card in enumerate(ref.p_card):
        dem = dict(ref.p_tags[s])
        rel = dict(ref.d_tags[s])
        meas = dict(ref.d_oncard[s])
        ratios = sorted(
            meas[t] / rel[t] for t in meas
            if rel.get(t, 0) > 0 and sum(1 for q in ref.p_tags if q.get(t, 0) > 0) == 1)
        r = ratios[len(ratios) // 2] if ratios else 0.0
        onc: Dict[str, float] = {}
        for t, need in dem.items():
            if t in meas:
                onc[t] = meas[t]
            else:
                tot = sum(q.get(t, 0.0) for q in ref.p_tags) or need
                onc[t] = rel.get(t, 0.0) * r * need / tot
        out.append(WakeCard(card=int(card), free_mib=float(ref.free[int(card)]),
                            floor_mib=float(ref.p_floor[s]), release_mib=rel, demand_mib=dem,
                            oncard_mib=onc, sleeper="D TP%d" % s, waker="P PP%d" % s))
    return out


# ---------------------------------------------------------------------------
# planner: the planned residency as a delta on the measured reference
# ---------------------------------------------------------------------------


def tag_layers_by_stage(p_split: Sequence[int], chunk_layers: int, n_tags: int
                        ) -> List[Dict[str, int]]:
    """Per PP stage: how many layers of each ``weights_<k>`` lie on it."""
    out: List[Dict[str, int]] = [{} for _ in p_split]
    bounds = []
    start = 0
    for L in p_split:
        bounds.append((start, start + int(L)))
        start += int(L)
    for k in range(int(n_tags)):
        lo, hi = k * int(chunk_layers), (k + 1) * int(chunk_layers)
        for s, (a, b) in enumerate(bounds):
            nl = max(0, min(hi, b) - max(lo, a))
            if nl:
                out[s]["weights_%d" % k] = nl
    return out


def per_layer_mib(tags: Mapping[str, float], layers: Mapping[str, int]) -> float:
    """MiB per layer of a stage from its layer tags (full bands,
    otherwise all), ``layers`` = layer per tag on this stage."""
    full = [t for t in tags if t in layers and layers[t] == max(layers.values())]
    ks = full or [t for t in tags if t in layers]
    n = sum(int(layers[t]) for t in ks)
    return sum(float(tags[t]) for t in ks) / float(n) if n else 0.0


def recut_reference(ref: WakeReference, p_split: Sequence[int], *, chunk_layers: int,
                    n_layers: int) -> WakeReference:
    """the measured reference of the first wake D->P converted onto another
    P-cut. The D side (tags per chunk, staging, free at the
    flip start, P-floors) does not depend on the P-cut -- P sleeps at the flip start
    and has freed its kv_cache. Redistributed are the P-tags: tag t
    on stage s = layer of t on s x P-demand per layer of THIS stage (for the
    reference rows; the buffer rule shifts afterwards as always); the
    non-layer tag ``weights`` stays on its stage. The on-card staging per
    D-rank follows its measured ratio staging/D-tag at the new
    ownership. Not convertible -> ``ValueError`` with W167."""
    from flliper.srt.planner import p_card_chunk as _pc

    new_split = tuple(int(x) for x in p_split)
    ref_split = reference_p_split(ref, int(n_layers))
    if ref_split is None:
        raise ValueError(
            "%s: %s -- the reference %s does not name its cut (no 'MoE expert-offload "
            "active on layer'-rows); cut %s not convertible"
            % (_pc.RECUT_REFUSAL_CODE, MARKER, ref.source, _pc.split_text(new_split)))
    _pc.recut_check(ref_split, new_split, ["x"] * int(n_layers), MARKER)
    n_tags = int(math.ceil(int(n_layers) / int(chunk_layers)))
    old = tag_layers_by_stage(ref_split, chunk_layers, n_tags)
    new = tag_layers_by_stage(new_split, chunk_layers, n_tags)
    p_tags = []
    for s in range(len(new_split)):
        d = per_layer_mib(ref.p_tags[s], old[s])
        tags = {t: round(nl * d, 3) for t, nl in new[s].items()}
        if "weights" in ref.p_tags[s]:
            tags["weights"] = ref.p_tags[s]["weights"]
        p_tags.append(tags)
    onc = []
    for s in range(len(new_split)):
        rel, meas = ref.d_tags[s], ref.d_oncard[s]
        ratios = sorted(meas[t] / rel[t] for t in meas
                        if rel.get(t, 0) > 0 and sum(1 for q in ref.p_tags if q.get(t, 0) > 0) == 1)
        r = ratios[len(ratios) // 2] if ratios else 0.0
        o = {}
        for t, need in p_tags[s].items():
            tot = sum(q.get(t, 0.0) for q in p_tags) or need
            o[t] = round(rel.get(t, 0.0) * r * need / tot, 3)
        onc.append(o)
    firsts, b = [], 0
    for n in new_split:
        firsts.append(b)
        b += n
    return replace(ref, source="%s RECUT %s->%s" % (ref.source, _pc.split_text(ref_split),
                                                    _pc.split_text(new_split)),
                   p_tags=tuple(p_tags), d_oncard=tuple(onc), p_first_layers=tuple(firsts))


_RX_CARD_VERDICT = re.compile(r"(card\d+) .*?-> (\w+)(?:, tightest headroom (-?\d+) MiB)?")


def recut_credit_line(ref_split: Sequence[int], p_split: Sequence[int], lines: Sequence[str],
                      refusal: Optional[str], label: str) -> str:
    """``PP-CUT RECUT ref=<Schnitt> -> <Schnitt> WAKE-CREDIT D->P``: Credit per card."""
    from flliper.srt.planner import p_card_chunk as _pc

    per = []
    for ln in lines:
        m = _RX_CARD_VERDICT.search(ln)
        if m and ln.startswith("%s %s card" % (MARKER, label)):
            per.append("%s %s%s" % (m.group(1), m.group(2),
                                    "" if m.group(3) is None else " tightest headroom %s MiB" % m.group(3)))
    return "%s ref=%s -> %s WAKE-CREDIT D->P %s: %s -> %s" % (
        _pc.RECUT_MARKER, _pc.split_text(ref_split), _pc.split_text(p_split), label,
        " | ".join(per) or "-", "VERWEIGERT" if refusal else "PASST")


def planned_cards(ref: WakeReference, *, p_rows: Sequence[int], d_rows: Sequence[int],
                  slot_mib: float, p_split: Sequence[int], chunk_layers: int,
                  n_layers: int) -> List[WakeCard]:
    """The cards of the first wake of the PLANNED form.

    No second model: the reference is measured, the change is exactly
    the buffer rule (H8), rows x layers x ``slot_mib``:

    * P tag (stage s, tag t) += (Zeilen_plan - Zeilen_ref) x layers of t on s x slot
    * D tag (rank r, chunk tag t) += (Zeilen_plan - Zeilen_ref) x chunk_layers x slot
    * free at flip start (card of rank r) -= (Zeilen_plan - Zeilen_ref) x
      n_layers x slot (D holds its whole buffer at flip start; P
      sleeps, its remainder is that of the reference)
    * On-card staging scales with the D tag.
    """
    base = wake_cards(ref)
    n_tags = int(math.ceil(int(n_layers) / int(chunk_layers))) if chunk_layers else 0
    layers = tag_layers_by_stage(p_split, chunk_layers, n_tags)
    out: List[WakeCard] = []
    for s, wc in enumerate(base):
        dp = int(p_rows[s]) - int(ref.p_rows[s])
        dd = int(d_rows[s]) - int(ref.d_rows[s])
        dem = {t: v + dp * layers[s].get(t, 0) * float(slot_mib)
               for t, v in wc.demand_mib.items()}
        rel = {}
        for t, v in wc.release_mib.items():
            k = t.split("_", 1)[1] if "_" in t else ""
            rel[t] = v + dd * (int(chunk_layers) if k.isdigit() else 0) * float(slot_mib)
        onc = {t: v * (rel[t] / wc.release_mib[t] if wc.release_mib.get(t) else 1.0)
               for t, v in wc.oncard_mib.items()}
        out.append(WakeCard(card=wc.card,
                            free_mib=wc.free_mib - dd * int(n_layers) * float(slot_mib),
                            floor_mib=wc.floor_mib, release_mib=rel, demand_mib=dem,
                            oncard_mib=onc, sleeper=wc.sleeper, waker=wc.waker))
    return out


#: The built-in reference: fnFL2x114d (d7e3ece8bb, 24.09.), the first
#: Wake D->P up to its cycle -- measured is everything that the planner
#: needs (free/order/tags/floors/rows/on-card), and the D-residency
#: 0.207/0.55/0.45 is exactly that of the target shapes, so the D side carries no
#: delta. Per test at ``fixtures/wake_credit_h14/fnFL2x114d.*.lines``
#: bound (``reference_from_logs`` == this constant), refreshable with
#: ``--wake-credit-reference-logs P.log,D.log,front.log``.
REFERENCE_FNFL2X114D = WakeReference(
    source='fnFL2x114d',
    free={0: 2745, 1: 7308, 2: 2747},
    order=(
        'weights_0', 'weights_9', 'weights_14', 'weights_1', 'weights_10', 'weights_15',
        'weights_2', 'weights_11', 'weights_3', 'weights_12', 'weights_4', 'weights_13',
        'weights_5', 'weights_6', 'weights_7', 'weights_8', 'weights_draft', 'weights',
    ),
    p_card=(1, 0, 2),
    p_tags=(
        {'weights': 630, 'weights_0': 2398, 'weights_1': 2484, 'weights_2': 2354,
         'weights_3': 2354, 'weights_4': 2364, 'weights_5': 2422, 'weights_6': 2354,
         'weights_7': 2354, 'weights_8': 2364, 'weights_9': 1664},
        {'weights_9': 1152, 'weights_10': 3338, 'weights_11': 3274, 'weights_12': 3284,
         'weights_13': 1142},
        {'weights': 1866, 'weights_13': 2222, 'weights_14': 3338, 'weights_15': 3274,
         'weights_draft': 2770},
    ),
    p_rows=(263, 391, 391),
    p_floor=(1055, 1095, 858),
    d_tags=(
        {'weights': 2494, 'weights_0': 1092, 'weights_1': 1146, 'weights_2': 1088,
         'weights_3': 1026, 'weights_4': 1038, 'weights_5': 1082, 'weights_6': 1088,
         'weights_7': 1026, 'weights_8': 1038, 'weights_9': 1082, 'weights_10': 1088,
         'weights_11': 1026, 'weights_12': 1038, 'weights_13': 1082, 'weights_14': 1088,
         'weights_15': 1026, 'weights_draft': 1556},
        {'weights': 2, 'weights_0': 964, 'weights_1': 1064, 'weights_2': 964,
         'weights_3': 964, 'weights_4': 964, 'weights_5': 964, 'weights_6': 964,
         'weights_7': 964, 'weights_8': 964, 'weights_9': 964, 'weights_10': 964,
         'weights_11': 964, 'weights_12': 964, 'weights_13': 964, 'weights_14': 964,
         'weights_15': 964},
        {'weights': 2, 'weights_0': 964, 'weights_1': 1064, 'weights_2': 964,
         'weights_3': 964, 'weights_4': 964, 'weights_5': 964, 'weights_6': 964,
         'weights_7': 964, 'weights_8': 964, 'weights_9': 964, 'weights_10': 964,
         'weights_11': 964, 'weights_12': 964, 'weights_13': 964, 'weights_14': 964,
         'weights_15': 964},
    ),
    d_rows=(84, 128, 128),
    d_oncard=(
        {'weights_0': 547.736, 'weights_1': 509.168, 'weights_2': 509.168,
         'weights_3': 509.168, 'weights_4': 515.861, 'weights_9': 337.214},
        {'weights_9': 193.442, 'weights_10': 580.327, 'weights_11': 580.327,
         'weights_12': 580.327, 'weights_13': 193.442},
        {'weights_14': 580.327, 'weights_15': 580.327},
    ),
    p_first_layers=(0, 29, 40),
)

#: For which form the reference applies: model, P-cut, chunk length, cards
#: in step sequence, D-experts ratio. If one of these deviates, the
#: guard with name (a foreign geometry is no delta of the buffer rule).
REFERENCE_KEY_FNFL2X114D = {
    "model": "Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist",
    "p_split": (29, 11, 8),
    "chunk_layers": 3,
    "p_card": (1, 0, 2),
    "d_ratio": "183,137,168",
}


def _model_same_footprint(model: str, key: Mapping[str, object],
                          have: Dict[str, object]) -> str:
    """H87: the model key of a reference is the SPEICHER-FUSSABDRUCK (memory footprint),
    not the directory name. A derivative with identical shapes and formats
    (abliterated) carries the reference of its base: ``have["model"]`` is then
    set to the reference name and the line says so. A different
    footprint under the same name is DROPPED (``have["model"]`` gets the
    reason). Without ``model`` in the key: nothing, as before."""
    if "model" not in key:
        return ""
    from flliper.srt.pdflip import form as _form

    ref = str(key["model"])
    ok, why = _form.reference_model_verdict(str(model), ref)
    if ok:
        have["model"] = ref
        return "" if _form.model_key(str(model)) == ref and "DERIVATIVE" not in why else (
            "H87 model = reference by memory footprint: " + why)
    have["model"] = "%s (H87: %s)" % (have.get("model"), why)
    return ""


@dataclass(frozen=True)
class WakeCreditPlan:
    """What the launcher prints, whether it refuses, and what the front gets."""

    lines: Tuple[str, ...]
    refusal: Optional[str]
    #: ``{"D->P": [{"card", "release", "demand", "oncard"}, ...]}`` for
    #: ``front --wake-credit-plan`` (free/floor reads the front live), or
    #: ``None``, if the guard was absent; with the H54 search for it
    #: ``{SEARCH_KEY: True}``.
    front_plan: Optional[Dict[str, object]] = None


def plan_wake_credit(*, model: str, p_split: Sequence[int], chunk_layers: int,
                     n_layers: int, p_card: Sequence[int], d_ratio: str,
                     p_rows: Sequence[int], d_rows: Sequence[int], slot_mib: float,
                     label: str, reorder: bool, double_staging: bool,
                     reference: Optional[WakeReference] = None,
                     reference_key: Optional[Mapping[str, object]] = None,
                     search: bool = False) -> WakeCreditPlan:
    """The planner guard: the first wake of the planned form, computed per card.

    ``p_rows``/``d_rows``: the buffer rows per stage/rank from the buffer rule
    (H8, ``expert_residency.buffer_rows``); ``slot_mib``: MiB per row and layer
    (``FRACTION-SOLVE``). ``reorder``: the front drives the credit order
    (FLLIPER_PDFLIP_FLIP_ORDER_CREDIT); ``double_staging``: the wakers subtract the
    staging twice (FLLIPER_PDFLIP_CREDIT_LIVE_STAGING=0). ``search``: the
    credit order keeps searching for the greedy build over full simulations
    (H54, FLLIPER_PDFLIP_ENABLE_FLIP_ORDER_CREDIT_SEARCH); the front table
    then carries ``"D->P-search": True``, so that the front drives the same search
    on which the guard bases its passage.
    """
    import os

    ref = reference if reference is not None else REFERENCE_FNFL2X114D
    key = dict(reference_key if reference_key is not None else REFERENCE_KEY_FNFL2X114D)
    have = {
        "model": os.path.basename(os.path.normpath(str(model))),
        "p_split": tuple(int(x) for x in p_split),
        "chunk_layers": int(chunk_layers),
        "p_card": tuple(int(x) for x in p_card),
        "d_ratio": ",".join("%g" % float(x) for x in str(d_ratio).split(",") if x.strip()),
    }
    _model_note = _model_same_footprint(model, key, have)
    diff = [k for k in key if key[k] != have.get(k)]
    recut_from = None
    if diff == ["p_split"]:
        # ONLY the cut deviates -> the reference is recalculated
        # (P-tags per band onto the new stages); if that does not work, REFUSED
        # the guard by name instead of silently dropping out.
        try:
            if not isinstance(key["p_split"], tuple):
                raise ValueError(
                    "W167 PdFlipPCutRecutRefused: %s %s -- the cut of reference %s is %s"
                    % (MARKER, label, ref.source, key["p_split"]))
            ref = recut_reference(ref, have["p_split"], chunk_layers=int(chunk_layers),
                                  n_layers=int(n_layers))
        except ValueError as exc:
            return WakeCreditPlan(lines=("%s %s %s" % (MARKER, label, exc),), refusal=str(exc))
        recut_from = key["p_split"]
        diff = []
    if diff:
        return WakeCreditPlan(lines=(
            "%s %s ENTFAELLT: die Referenz %s gilt fuer %s, diese Form hat %s -- eine "
            "foreign geometry is no delta of the buffer rule; reference of THIS shape per "
            "--wake-credit-reference-logs P.log,D.log,front.log messen"
            % (MARKER, label, ref.source, {k: key[k] for k in diff},
               {k: have.get(k) for k in diff}),), refusal=None)
    cards = planned_cards(ref, p_rows=p_rows, d_rows=d_rows, slot_mib=slot_mib,
                          p_split=p_split, chunk_layers=chunk_layers, n_layers=n_layers)
    head = (
        "%s %s: first wake D->P against the reference %s (measured: free %s, P rows %s, "
        "D-rows %s), delta = buffer guard (rows x layer x %.3f MiB): P-rows %s, "
        "D rows %s; waker gates like VramCredit.wait_for (%s), staging ring %d, "
        "Collect-Vorlauf %d"
        % (MARKER, label, ref.source, dict(ref.free), list(ref.p_rows), list(ref.d_rows),
           float(slot_mib), list(p_rows), list(d_rows),
           "Staging doppelt abgezogen" if double_staging else "H11: Staging only booked-not-live",
           STAGING_DEPTH, COLLECT_RUNAHEAD))
    if search and reorder:
        head += "; Ordnungssuche ueber volle Simulationen AN (H54)"
    if _model_note:
        head += "; " + _model_note
    lines, refusal, _chosen = verdict_lines(ref.order, cards, label=label, reorder=reorder,
                                            search=search, double_staging=double_staging)
    if recut_from is not None:
        head += "; #242r reference converted %s -> %s" % (
            ",".join(str(x) for x in recut_from), ",".join(str(x) for x in p_split))
        lines = list(lines) + [recut_credit_line(recut_from, p_split, lines, refusal, label)]
    front_plan: Dict[str, object] = {"D->P": [
        {"card": wc.card, "release": dict(wc.release_mib), "demand": dict(wc.demand_mib),
         "oncard": dict(wc.oncard_mib), "sleeper": wc.sleeper, "waker": wc.waker}
        for wc in cards]}
    if search and reorder:
        front_plan[SEARCH_KEY] = True
    return WakeCreditPlan(lines=(head,) + tuple(lines), refusal=refusal,
                          front_plan=front_plan)


def front_cards(pause_order: Sequence[str], plan_cards: Sequence[Mapping[str, object]], *,
                free_mib: Mapping[int, float], floor_mib: Mapping[int, float]
                ) -> Tuple[Optional[List[WakeCard]], str]:
    """The cards of the front computation, or ``(None, warum)`` for an
    incomplete table."""
    cards: List[WakeCard] = []
    for pc in plan_cards:
        c = int(pc["card"])  # type: ignore[arg-type]
        if c not in free_mib or c not in floor_mib:
            return None, "credit order SKIPPED: card %d has no free/floor reading" % c
        cards.append(WakeCard(card=c, free_mib=float(free_mib[c]), floor_mib=float(floor_mib[c]),
                              release_mib=dict(pc.get("release") or {}),  # type: ignore[arg-type]
                              demand_mib=dict(pc.get("demand") or {}),  # type: ignore[arg-type]
                              oncard_mib=dict(pc.get("oncard") or {}),  # type: ignore[arg-type]
                              sleeper=str(pc.get("sleeper", "")), waker=str(pc.get("waker", ""))))
    known = set()
    for wc in cards:
        known |= set(wc.release_mib) | set(wc.demand_mib)
    unknown = [t for t in pause_order if t not in known]
    if unknown:
        return None, "credit order SKIPPED: tags %s not in the plan table" % unknown
    return cards, ""


def front_leg_order_lines(order: Sequence[str], plan_cards: Sequence[Mapping[str, object]], *,
                          free_mib: Mapping[int, float], floor_mib: Mapping[int, float],
                          double_staging: bool) -> List[str]:
    """:func:`leg_order_lines` for the chosen front order (empty for an
    incomplete table)."""
    cards, _why = front_cards(order, plan_cards, free_mib=free_mib, floor_mib=floor_mib)
    if cards is None:
        return []
    return leg_order_lines(order, cards, double_staging=double_staging)


def front_order(pause_order: Sequence[str], plan_cards: Sequence[Mapping[str, object]], *,
                free_mib: Mapping[int, float], floor_mib: Mapping[int, float],
                double_staging: bool, search: bool = False,
                least_deficit: bool = False,
                lockstep_first: bool = False) -> Tuple[List[str], str]:
    """The front: the credit order for THIS flip, against the live
    measured ``free``/floors and the planner's day table. ``search``:
    as in the guard (H54), the search over full simulations after the greedy
    build. ``lockstep_first`` (NF y7o, FLLIPER_PDFLIP_FLIP_ORDER_LOCKSTEP_FIRST):
    afterwards :func:`lockstep_first_claims` -- the first claim of each waker
    stands behind the pauses that cover it.

    Return ``(ordnung, warum)``; an incomplete table (card without
    free reading, day of the order without entry) leaves the order standing and
    says why -- never a half computation."""
    cards, skipped = front_cards(pause_order, plan_cards, free_mib=free_mib, floor_mib=floor_mib)
    if cards is None:
        return list(pause_order), skipped
    order, run, why = credit_order(pause_order, cards, double_staging=double_staging,
                                   search=search, least_deficit=least_deficit)
    if lockstep_first:
        moved, notes = lockstep_claims(order, cards, double_staging=double_staging)
        if notes:
            order = moved
            run = simulate(order, cards, double_staging=double_staging)
            why += "; LOCKSTEP (y7o): " + "; ".join(notes)
    by = {wc.card: wc for wc in cards}
    detail = " | ".join(card_line(by[cs.card], cs) for cs in run.cards)
    if not run.complete:
        why = "%s (model: %s) -- %s" % (REFUSAL_CODE, why, detail)
    else:
        why = "%s -- %s" % (why, detail)
    return order, why
