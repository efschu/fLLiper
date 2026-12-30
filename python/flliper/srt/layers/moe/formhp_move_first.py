# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 FORMHP-MOVE-FIRST: before the 5090 gives rows away beside a running decode, the experts that would lose theirs move to partner cards.

WHY. A decode seat that finds no free bytes takes them from the 5090's expert rows. The row went at
once, its expert stood on the CPU tier, and ``BufSwapHost.cpu_first_now`` fetched it onto a partner card behind it: 5-10 s with 1.5-3 % of the lookups on the CPU (4ced88539f, 2639e5248a).

WHAT. The seat's asker names the bytes (``HostKvElastic.clear_rows_for``). Per layer the coldest experts of the 5090 above the rows it will keep are loaded into free rows of the SAME layer on a partner
card, the fastest with a place first -- by the exchange's own loads, not by a job of the old room planner (that one was tried on 29.11. and taken back: a grow for room waits for no job). Until its
switch an expert answers from the 5090. When nobody stands above the kept rows any more the asker is called and takes the rows; nobody is demoted then.
An order is the wish of somebody who asks again and again; EXPIRE_S after the last time it is gone and the 5090 uses its rows as before. While it stands the 5090 exchanges one for one and fills no free
row (``BufSwapHost._xchg_inputs``: ``host_full``). Every card keeps its buffer row a layer. ``FLLIPER_FORMHP_MOVE_FIRST=0`` = the rows go at once, as before.

Only while something decodes: with nobody's round to wait for them, and in a prompt's chain, the rows go at once ("ready") and their experts are fetched beside the prompt (cpu_first_now). A boundary
of the exchange comes with the decode's rounds only -- an idle server would never have moved one, and the seat would have waited for good.

Where to: 23.12. every card is full but the x2 V100 (~2 900 free rows, 60 a layer), 1.5 ms an expert over its link: a seat pair (six rows a layer, 288 experts) takes ~0.45 s at best.

qwen-1224 WHO IS ASKED FOR. That V100 loads from a ring of 387 records, filled from the disk in the background (0.86 GB/s, 325 a second). An expert whose record was not there lost his turn to the next one,
for every free row of the card: up to 60 a layer, 2 900 a boundary. Nobody's record was still there when he was asked again (16f, 24.12.2026: 45 617 records read, 697 used; eleven
orders of 238 experts, none moved, the third session waited 52.7 s for its seat). Now an expert whose record is being read keeps his turn: as many are asked for as have to go, and never more at once
than a quarter of the ring.

Fremdprojekte: Basalt evicts into the staging slot of the tier below and flips behind the copy (src/moe/expert_tier.cpp, MIT) -- the same order, one expert at a time; nothing ported."""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST
from flliper.srt.layers.moe import formhp_ahead_copies as AC
from flliper.srt.layers.moe import formhp_buffer_swap as BS

logger = logging.getLogger(__name__)

MARK = "FORMHP-MOVE-FIRST"
ENV = "FLLIPER_FORMHP_MOVE_FIRST"
EXPIRE_S = 2.5
LIFE_S = 10.0
#: of a round boundary's time for launches (ms): the copies are the partner cards' own, a launch is a record in the lane board (~0.09 ms, run 8). In a C++ RUN the engine is a round ahead and
#: this thread has most of the round to itself
STEP_MS, STEP_RUN_MS = 3.0, 10.0
#: no round for this long = nothing decodes (from the end of a RUN to the next one's start it is 15-35 ms)
QUIET_S = 0.25
#: qwen-1224: the records that may be on their way into a card's ring for an order at once: this part of the ring, READS_MIN at least (the exchange reads through the same ring)
READS_PART, READS_MIN = 4, 8


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


class Order:
    """One asker's wish: at most ``keep[l]`` experts on the 5090 in layer ``l``."""

    def __init__(self, keep: np.ndarray, key: Any):
        self.keep, self.key = keep, key
        self.t0 = self.t_ask = self.t_go = time.monotonic()
        self.moved = self.first = self.reads = 0
        self.told = False

    def alive(self) -> bool:
        """Asked for, or still going on (qwen-1224: beside a RUN the seat asked again after 3 s, the order was gone after 2.5 and began anew) -- at most LIFE_S behind the last question."""
        now = time.monotonic()
        return now - self.t_ask <= EXPIRE_S or (now - self.t_go <= EXPIRE_S and now - self.t_ask <= LIFE_S)


def decodes(bx: Any) -> bool:
    """A decode round ended just now, and no prompt's chain is open."""
    t = getattr(bx.drv, "_last_round_t", None)
    return t is not None and time.monotonic() - float(t) < QUIET_S and not bx._in_prefill()


def standing(bx: Any) -> Optional[Order]:
    """The order in force, None = none (an expired one is dropped here, said once)."""
    o = bx.__dict__.get("_move_first")
    if o is not None and not o.alive():
        bx._move_first = None
        if not o.told:
            logger.info("%s dropped: nobody asked for %.1f s (%d experts had moved, they stay where they are)", MARK, EXPIRE_S, o.moved)
        return None
    return o


def _count(bx: Any, keep: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(experts of the 5090 above ``keep`` a layer, of them on their way down, partner places a layer that are free for good, CPU experts a layer)"""
    drv = bx.drv
    T, SL = np.asarray(drv.executor.tables.tier_of), np.asarray(drv.executor.tables.slot_of)
    L = int(T.shape[0])
    over = np.maximum((T == TIER_HOST).sum(1) - keep, 0)
    going = np.zeros(L, np.int64)
    for f in bx.flights + bx.switched:
        for m in f.moves:
            going[int(m[0])] += int(int(m[2]) == TIER_HOST) - int(int(m[4]) == TIER_HOST)
    res = bx.reserved()
    places = np.zeros(L, np.int64)
    for t in bx._partner_tiers():
        for l in range(L):
            places[l] += max(0, len(bx._spare_rows(l, t, T, SL, res, keep_buffer=False)) - BS.BUFFER_ROWS)
    return over, np.maximum(going, 0), places, (T == TIER_CPU).sum(1)


def _reads_most(bx: Any, tier: int) -> int:
    """How many records an order may have on their way into the ring ``tier`` loads from."""
    ring = (getattr(bx, "rings", None) or {}).get(bx.ring_for(tier)) if hasattr(bx, "ring_for") else None
    return max(READS_MIN, int(getattr(ring, "n_slots", 0) or 0) // READS_PART) if int(getattr(ring, "n_slots", 0) or 0) > 0 else 10 ** 9


def ask(bx: Any, rows: np.ndarray, key: Any) -> Tuple[str, str]:
    """The 5090 is to keep ``rows[l]`` rows in layer ``l``. -> ("ready", ..) nobody stands above them | ("moving", ..) under way, ask again | ("no_place", ..) somebody would find no place on a partner
    card in his layer: nothing is moved. The same wish asked again is the same order."""
    if not decodes(bx):
        bx._move_first = None
        return "ready", "nothing decodes: the rows go now, their experts are fetched beside it"
    keep = np.maximum(np.asarray(rows, np.int64) - BS.BUFFER_ROWS, 0)                     # the 5090 keeps its buffer row for the exchange
    o = standing(bx)
    same = o is not None and o.key == key and np.array_equal(o.keep, keep)
    over, going, places, cpu = _count(bx, keep)
    left = np.maximum(over - going, 0)
    short = left + cpu - places
    if short.max(initial=0) > 0 and left.any():
        l = int(short.argmax())
        n = int(np.maximum(short, 0)[left > 0].sum())
        if n > 0:
            l = int(np.where(left > 0, short, -1).argmax())
            bx._move_first = None
            return "no_place", f"{n} expert(s) would find no place on a partner card in their layer, most in layer {l}: {int(left[l])} from the 5090 and {int(cpu[l])} from the CPU for {int(places[l])} free"
    if not same:
        o = bx._move_first = Order(keep, key)
        o.first = int(over.sum())
    o.t_ask = time.monotonic()
    if not over.any():
        o.told = True                                                                      # he hears it now
        return "ready", f"{o.moved} expert(s) moved in {(time.monotonic() - o.t0) * 1e3:.0f} ms" if o.first else "nobody stands in these rows"
    return "moving", f"{int(over.sum())} of {o.first} expert(s) still on the 5090, {int(going.sum())} on their way" + (f", {o.reads} record(s) being read" if o.reads else "")


def step(bx: Any) -> int:
    """At a boundary of the decode, behind ``cpu_first_now``: the next experts of the standing rule go out, as many as the lanes take in STEP_MS (STEP_RUN_MS in a RUN). -> launched"""
    o = standing(bx)
    if o is None:
        return 0
    drv = bx.drv
    tb = drv.executor.tables
    T, SL = np.asarray(tb.tier_of), np.asarray(tb.slot_of)
    over = (T == TIER_HOST).sum(1) - o.keep
    if not (over > 0).any():
        _tell(bx, o)
        return 0
    partners = bx._partner_tiers()
    tiers, seat_of, cr = [TIER_HOST] + partners, getattr(drv, "seat_of_tier", {}) or {}, np.asarray(tb.cpu_row)
    look, busy = _heat(bx, T.shape), bx.busy()
    res = {k: set(v) for k, v in bx.reserved().items()}
    for f in bx.flights + bx.switched:
        for m in f.moves:
            over[int(m[0])] -= int(int(m[2]) == TIER_HOST) - int(int(m[4]) == TIER_HOST)
    t_end, n, full = time.perf_counter() + (STEP_RUN_MS if getattr(drv, "_run_tick", False) else STEP_MS) / 1e3, 0, set()
    reads: Dict[int, int] = {}                                                               # qwen-1224: a card -> the records of this order that are on their way into its ring
    bx._res_memo = res
    try:
        L = int(T.shape[0])
        first = int(bx.__dict__.get("_move_first_l", 0)) % L
        for l in ((first + i) % L for i in range(L)):                                       # every layer has its turn
            if over[l] <= 0:
                continue
            if (n or reads) and time.perf_counter() > t_end:
                break
            bx._move_first_l = l + 1
            gone = busy.get(l, ())
            es = [int(e) for e in np.flatnonzero(T[l] == TIER_HOST).tolist() if int(e) not in gone]
            es.sort(key=lambda e: (float(look[l, e]), e))
            left = int(over[l])                                                             # .. of this layer who have no turn yet in this step
            for ci, tier in enumerate(partners, start=1):
                seat = seat_of.get(tier)
                if left <= 0 or seat is None or int(seat) in full:
                    continue
                stuck = 0
                for row in bx._spare_rows(l, tier, T, SL, res):                             # (less the card's buffer row)
                    if left <= 0 or not es:
                        break
                    if int(row) in res.get((int(tier), l), ()):                              # qwen-1223: a copy that was used in this very scan stood there
                        continue
                    e = es[0]
                    f = AC.take(bx, l, e, int(SL[l, e]), T, SL, res)                        # qwen-1223: a copy that is there already
                    to = (int(f.moves[0][4]), int(f.moves[0][5])) if f is not None else (int(tier), int(row))
                    if f is None and bx._pending([(l, e)]):                                 # his record is being read: he keeps his turn, nobody is read in his place
                        es.pop(0)
                        left -= 1
                        reads[int(seat)] = reads.get(int(seat), 0) + 1
                        continue
                    if f is None:
                        if reads.get(int(seat), 0) >= _reads_most(bx, tier) and not _is_there(bx, l, e, tier):
                            es.pop(0)
                            left -= 1
                            continue
                        f = bx._launch(BS.Group(layer=l, moves=[BS.Move(l, e, 0, int(SL[l, e]), ci, int(row))], heat=float(look[l, e])), tiers, cr)
                    if f is None:
                        if bx._launch_miss == "ring":                                       # its read has begun: this expert comes again
                            es.pop(0)
                            left -= 1
                            reads[int(seat)] = reads.get(int(seat), 0) + 1
                            continue
                        if bx._launch_miss == "vacated":                                    # this row is not free yet, the next one may be; twice: it is the expert (the card has not heard of his last move)
                            stuck += 1
                            if stuck > 1:
                                es.pop(0)
                                left -= 1
                                stuck = 0
                            continue
                        full.add(int(seat))
                        break
                    bx.flights.append(f)
                    res.setdefault((to[0], l), set()).add(to[1])
                    es.pop(0)
                    over[l] -= 1
                    left -= 1
                    n += 1
                    stuck = 0
    finally:
        bx._res_memo = None
    o.reads = sum(reads.values())
    if n or o.reads:
        o.t_go = time.monotonic()                                                            # it goes on: the order stands though nobody asks beside a RUN
    o.moved += n
    return n


def _is_there(bx: Any, l: int, e: int, tier: int) -> bool:
    """The record of expert ``e`` lies in the ring ``tier`` loads from (a look, nothing is read for it)."""
    look = getattr((getattr(bx, "rings", None) or {}).get(bx.ring_for(tier)), "in_ring", None)
    return bool(look([(int(l), int(e))])) if callable(look) else True


def _heat(bx: Any, shape: Tuple[int, int]) -> np.ndarray:
    """What the coldest is, as the exchange sees it: the learned estimate of the lookups, else the usage heat."""
    ex = bx.drv.executor
    try:
        from flliper.srt.layers.moe import formhp_promo as PM

        c = PM.counters_of(ex)
        if c is not None:
            c = PM.rule_of(ex, c)
            if c is not None and tuple(np.shape(c.looks)) == tuple(shape):
                return np.asarray(c.looks, np.float64)
    except Exception:  # noqa: BLE001 -- no counters: the heat
        pass
    h = getattr(ex, "heat", None)
    return np.asarray(h, np.float64) if h is not None and tuple(np.shape(h)) == tuple(shape) else np.zeros(shape)


def _tell(bx: Any, o: Order) -> None:
    """Nobody stands above the kept rows: the asker is woken, once. He asks again and hears "ready"."""
    if o.told:
        return
    o.told = True
    ms = (time.monotonic() - o.t0) * 1e3
    logger.info("%s done: %d expert(s) moved from the 5090 to partner cards in %.0f ms, no lookup of theirs went to the CPU -- the rows can go", MARK, o.moved, ms)
    try:
        from flliper.srt import formhp_seats as seats

        fn = getattr(seats, "note_rows_cleared", None)
        if callable(fn):
            fn()
    except Exception as exc:  # noqa: BLE001 -- he asks again within a second by himself
        from flliper.srt import formhp_swallowed as sw

        sw.note("move_first_tell", exc, "the waiting seat hears it at its next question")
