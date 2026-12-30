# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CARD-EMPTY: all experts of one partner card go into host RAM while the server answers, and come back later.

WHY. A card can only leave the running server once nobody lives on it. The exchange of experts between the cards and the RAM (``formhp_bufswap_exec._ram_exchange``) can already take a full card's coldest expert into RAM,
beside the rounds, switch over at a round's end, and fill free places with the hottest experts out of RAM. So nothing new moves an expert here: the card is told to have no rows any more, and it is full as long as somebody
lives there.

HOW. Out: the RAM's new rows are there (``formhp_later_rows``), then the card's bound goes to 0 in every layer. The exchange sees a card that is full and brings its coldest expert down, layer by layer, again and again;
nobody comes in, for there is no free row. While the card is out everybody may live in the new rows, the exchange goes on over them as over the others (``formhp_later_rows.Passing``). :meth:`CardEmpty.names` says what still names the card: experts, copies under way, orders on ANY card's lane that are not answered -- those of groups that were given up, too:
they begin when a card comes to them, and may do so late. Then :meth:`CardEmpty.forget_copies`. Back: the bound goes, nobody new comes into the new rows, and the free places are filled as after every loan, first with those who
live there; where they are more than the card has places, one after the other takes its buffer row, and its coldest goes into a row that stays. Then with the hottest of the RAM, until every layer has its buffer row free and no
other (:meth:`CardEmpty.holes`): the exchange goes on from there, it knows no card with more. The ordinary exchange puts everybody where he belongs.

Turned back at any time: the bound goes, whoever had left comes back like any other expert.

Every call here is the scheduler thread's, between two rounds. Third-party: nothing taken over; the exchange itself follows Basalt (MIT), see there."""
from __future__ import annotations

import logging
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Set, Tuple

import numpy as np

from flliper.srt.formhp_placement import TIER_CPU
from flliper.srt.layers.moe import formhp_ahead_copies as AC
from flliper.srt.layers.moe import formhp_buffer_swap as BS
from flliper.srt.layers.moe import formhp_shadow as SH
from flliper.srt.layers.moe.formhp_ram_refill import UP

logger = logging.getLogger(__name__)

MARK = "FORMHP-CARD-EMPTY"
#: nobody has moved for so long: copies made ahead for other cards give their rows up (:meth:`CardEmpty._make_room`); said once, with who is left and why
ROOM_S, STILL_S = 0.25, 10.0


def _standbys() -> Dict[Tuple[int, int], Set[int]]:
    """{(tier, layer): the rows experts in lent rows of the first card go back to} (formhp_lend_rows)."""
    lr = sys.modules.get("flliper.srt.formhp_lend_rows")
    return lr.standby_rows() if lr is not None else {}


def experts_on(drv: Any, tier: int, but: Mapping[int, Iterable[int]] = {}) -> Dict[int, int]:
    """{layer: experts} of the card, by the tables; without those who live in the rows ``but`` = {layer: rows}."""
    tb = drv.executor.tables
    here = np.asarray(tb.tier_of) == int(tier)
    for l, rows in but.items():
        here[int(l)] &= ~np.isin(np.asarray(tb.slot_of)[int(l)], list(rows))
    return {int(l): int(k) for l, k in enumerate(here.sum(axis=1)) if k}


class CardEmpty:
    """``later`` = the host's ``formhp_later_rows.LaterRows``, whose rows for this card have their memory."""

    def __init__(self, drv: Any, tier: int, later: Any, clock: Callable[[], float] = time.monotonic):
        self.drv, self.tier, self.later, self.clock = drv, int(tier), later, clock
        self.seat = int(drv.seat_of_tier[self.tier])
        self.n0 = self.last = sum(experts_on(drv, tier).values())
        self.t0 = self.moved = clock()
        self.said = False
        self.last_ram = 1 << 30
        #: {seat: the number its lane was at when nothing named this card any more}, and the same for the RAM's borrowed rows on the way back
        self.upto: Optional[Dict[int, int]] = None
        self.upto_ram: Optional[Dict[int, int]] = None

    # -- out
    def recall(self) -> bool:
        """In front of :meth:`out`: an expert in a lent row of the first card whose way back is a row of this one goes back there now, by one switch and without a copy, and leaves from there like the others. A prompt that
        needs the lent rows would send him, and nobody can wait for that. Asked at every boundary. -> is there none (any more)?"""
        lr = sys.modules.get("flliper.srt.formhp_lend_rows")
        if lr is None:
            return True
        gone = not self._their_way_back()
        lr.line_up(self.drv, self._send_back, not gone)      # (in front of the exchange's next switch: it has one at nearly every boundary)
        return gone

    def recall_over(self) -> None:
        """Whoever asked does so no more."""
        lr = sys.modules.get("flliper.srt.formhp_lend_rows")
        if lr is not None:
            lr.line_up(self.drv, self._send_back, False)

    def _their_way_back(self) -> List[Tuple[int, int, int, int, int, int]]:
        lend = sys.modules["flliper.srt.formhp_lend_rows"].installed()
        return [m for m in lend.back_moves(self.drv) if m[4] == self.tier] if lend is not None else []

    def _send_back(self) -> bool:
        """At a free boundary of the driver. -> the switch went out."""
        from flliper.srt import formhp_lend_rows as LR

        lend, busy = LR.installed(), self.drv._bufswap.busy()
        if lend is None or lend.back_job is not None:        # (a prompt takes them back itself)
            return False
        mv = [m for m in self._their_way_back() if m[1] not in busy.get(m[0], ())]
        return bool(mv) and bool(self.drv.bufswap_flip(mv[: LR.switch_cap(self.drv)]))

    def out(self) -> None:
        L = int(np.asarray(self.drv.executor.tables.tier_of).shape[0])
        self.drv.set_peer_row_bound(self.tier, {l: 0 for l in range(L)})
        logger.info("%s card tier %d: %d experts go into host RAM", MARK, self.tier, self.n0)

    def names(self) -> List[str]:
        """What names the card still. [] = nobody lives there, nothing is on its way there or from there, and every order that may name it is answered, on every card's lane. (The 5090's own copies that wait in the swap engine
        are asked for beside this: whoever takes the mappings off knows them by their addresses.)"""
        drv, bx, t, out = self.drv, self.drv._bufswap, self.tier, []
        n = sum(experts_on(drv, t).values())
        if n:
            out.append(f"{n} experts live there")
        k = sum(1 for f in [*BS.booked(bx), *AC.under_way(bx)] for m in f.moves if t in (int(m[2]), int(m[4])))
        if k:
            out.append(f"{k} experts are on their way there or from there")
        rf = bx.__dict__.get("_ram_rf")
        k = 0 if rf is None else sum(1 for _l, u in rf.run if int(u) % UP == t)
        if k:
            out.append(f"{k} copies into RAM are under way")
        k = sum(len(rows) for (tier, _l), rows in _standbys().items() if int(tier) == t)
        if k:
            out.append(f"{k} experts in lent rows of the first card go back there")
        out += self._open_step(lambda m: t in (int(m[2]), int(m[4])))
        if out:
            self.upto = None
            return out
        self.upto = self.upto or self._lanes()
        k = self._unanswered(self.upto)
        return [f"{k} orders to the cards that were given before that are not answered"] if k else []

    def _open_step(self, names: Callable[[Any], bool]) -> List[str]:
        """The driver's own step, beside the exchange's groups."""
        job, out = getattr(self.drv, "job", None), []
        if job is not None and (not getattr(job, "moves", None) or any(names(m) for m in job.moves)):
            out.append("a switch is open that may name it")
        if getattr(self.drv, "_audit_busy", False):
            out.append("the live audit looks at rows of the cards")
        return out

    def _lanes(self) -> Dict[int, int]:
        b = self.drv._bufswap.board
        return {s: b.next_seq(s) for s in range(b.n_seats)}

    def _unanswered(self, upto: Dict[int, int]) -> int:
        """From the moment on when nobody lives there and nobody is on his way, no new order names the card. Those before may, and on ANY card's lane: who writes into another card's row has the order on his own lane, who reads
        out of one as well. And the lanes hold the orders of groups that were thrown away, too: nobody waits for those, and the cards carry them out all the same. So every lane is waited for, up to the number it had then."""
        b = self.drv._bufswap.board
        return sum(1 for s, n in upto.items() for q in range(max(1, n - b.cap), n) if not b.answered(s, q))

    def forget_copies(self) -> int:
        """Behind an empty :meth:`names`: what the host has noted of bytes in the card's free rows (copies made ahead, shadows of experts that had been there) is void, its memory comes back empty. -> how many."""
        bx, t, n = self.drv._bufswap, self.tier, 0
        b = bx.__dict__.get("_ahead")
        for tier, l, r in [k for k in (b.at if b is not None else ()) if int(k[0]) == t]:
            n += int(b.forget(tier, l, r))
        book = SH.book_of(self.drv.executor).shadow
        for (l, tier), homes in list(book.tiers.items()):
            for r in list(homes) if int(tier) == t else ():
                n += book.drop(l, tier, r) is not None
        return n

    def left(self) -> int:
        """Experts that live there now; and says so where nobody has moved for :data:`STILL_S`."""
        n = sum(experts_on(self.drv, self.tier).values())
        now = self.clock()
        if n < self.last:
            self.last, self.moved, self.said = n, now, False
        elif n and now - self.moved > ROOM_S:
            self._make_room(experts_on(self.drv, self.tier))
            if now - self.moved > STILL_S and not self.said:
                self.said = True
                logger.warning("%s card tier %d: nobody has left for %.0f s, %d of %d experts are still there (layers %s); %s", MARK, self.tier, now - self.moved, n, self.n0,
                               " ".join(f"{l}:{k}" for l, k in list(experts_on(self.drv, self.tier).items())[:12]), self._why_still())
        return n

    def _rows_in_ram(self, l: int, kept: Set[Tuple[int, int]]) -> Tuple[List[int], Dict[int, List[Tuple[int, int]]]]:
        """(the layer's rows in RAM anybody may have, {row: whose copies made ahead lie there}). A card that has to give up an expert next has his bytes in RAM already, and that row is asked of nobody else
        (``RamRefill.request``). ``kept`` = :meth:`_kept`: the rows somebody counts on in another way are neither."""
        rf, hold = self.drv._bufswap.__dict__.get("_ram_rf"), (getattr(self.drv, "holder", None) or {}).get(int(l), {})
        of: Dict[int, List[Tuple[int, int]]] = {}
        for k, e in (rf.done.items() if rf is not None else ()):
            if int(k[0]) == int(l) and int(k[1]) != self.tier:
                of.setdefault(int(e), []).append(k)
        writes = {int(r) for (at, _t), (_e, r, *_more) in (rf.run.items() if rf is not None else ()) if int(at) == int(l)}
        free = [int(r) for r in self.drv._spares(int(l), TIER_CPU, set()) if (int(l), int(r)) not in kept and int(r) not in writes]
        ahead = {r: of[int(hold[r])] for r in free if r in hold and int(hold[r]) in of}
        return [r for r in free if r not in ahead], ahead

    def _make_room(self, layers: Iterable[int]) -> int:
        """Nobody has left for a moment, and somebody of ``layers`` is to: a row in RAM is what he waits for, or this card's coldest who makes place for him. Two things hold one back for as long as nobody asks for it, in an
        idle server for good: a copy made ahead for another card (its row is nobody else's until that card gives somebody up), where every free row has one; and a copy of this card's own whose row is not to be had any more, for
        which the next one waits. Both are worth less than the way: they are forgotten, and made again when they are wanted. -> how many."""
        bx, n = self.drv._bufswap, 0
        rf = bx.__dict__.get("_ram_rf")
        if rf is None:
            return 0
        kept, T = self._kept(), np.asarray(self.drv.executor.tables.tier_of)
        for l in layers:
            k = (int(l), self.tier)
            if k in rf.run:
                continue
            e = rf.done.get(k)
            if e is not None:
                if int(T[k[0], int(e)]) != self.tier or not bx._pending([(k[0], int(e))]) and bx._demote_target(k[0], int(e), self.tier) is None:
                    rf.used(*k)
                    n += 1
                continue
            free, ahead = self._rows_in_ram(k[0], kept)
            if not free and ahead:
                for x in next(iter(ahead.values())):
                    rf.used(*x)
                n += 1
        if n:
            logger.info("%s card tier %d: %d copies made ahead give way to those who are to go, nobody has gone for %.1f s", MARK, self.tier, n, self.clock() - self.moved)
        return n

    def _why_still(self) -> str:
        """What stands in the way of the first ones who are still there, for the log. Never raises."""
        try:
            rf, mv, kept, out = self.drv._bufswap.__dict__.get("_ram_rf"), self.drv._bufswap.__dict__.get("_ram_movable"), self._kept(), []
            T = np.asarray(self.drv.executor.tables.tier_of)
            if mv is not None and not np.any(mv & (T == self.tier)):
                mv = None                                    # (the scan's word is about the cards of its chain, and this one is not among them)
            for l in list(experts_on(self.drv, self.tier))[:4]:
                e, (free, ahead) = int(np.flatnonzero(T[l] == self.tier)[0]), self._rows_in_ram(l, kept)
                k = (l, self.tier)
                out.append(f"layer {l} expert {e}: {len(free)} free rows in RAM, {len(ahead)} with a copy for another card, {sum(1 for x, _r in kept if x == l)} somebody counts on; "
                           + ("his copy is on its way" if rf is not None and k in rf.run else f"the copy of {rf.done[k]} is there" if rf is not None and k in rf.done else "no copy of him")
                           + ("" if mv is None or bool(mv[l, e]) else ", the exchange may not move him"))
            return "; ".join(out)
        except Exception as exc:  # noqa: BLE001 -- a line of the log
            return f"why is not known: {type(exc).__name__}: {exc}"

    # -- back
    def back(self) -> None:
        """The card has its rows again. Nobody new comes into the RAM's new rows, and those who live there go first."""
        self.later.close(self.tier)
        self.drv.cpu_first_from = (self.tier, {int(l): frozenset(rows) for l, rows in self.later.index.get(self.tier, {}).items()})
        self.drv.set_peer_row_bound(self.tier, None)
        self._void()
        self.t0 = self.moved = self.clock()
        self.last_ram = 1 << 30

    def _void(self) -> None:
        """Copies of experts that live on a card, in rows nobody comes into any more: whoever waits to switch onto one would wait for good, and nobody asks for another copy as long as there is this one."""
        bx, holder, T, R = self.drv._bufswap, getattr(self.drv, "holder", None) or {}, np.asarray(self.drv.executor.tables.tier_of), np.asarray(self.drv.executor.tables.cpu_row)
        rf, kept = bx.__dict__.get("_ram_rf"), self._kept()
        for l, rows in self.later.index.get(self.tier, {}).items():
            hold, its = holder.get(int(l)) or {}, frozenset(rows)
            for r in [r for r, e in hold.items() if int(r) in its and (int(T[l, int(e)]) != TIER_CPU or int(R[l, int(e)]) != int(r)) and (int(l), int(r)) not in kept]:
                e = int(hold.pop(r))
                for k in [k for k, x in (rf.done.items() if rf is not None else ()) if int(k[0]) == int(l) and int(x) == e]:
                    rf.done.pop(k)

    def _kept(self) -> Set[Tuple[int, int]]:
        """(layer, row) of the RAM somebody counts on who does not live there: a switch under way, an expert in a lent row of a card, whose way back it is, a copy of the K/V's."""
        bx, out = self.drv._bufswap, set()
        for f in [*BS.booked(bx), *AC.under_way(bx)]:
            out |= {(int(m[0]), int(m[t + 1])) for m in f.moves for t in (2, 4) if int(m[t]) == TIER_CPU}
        pl, claimed = sys.modules.get("flliper.srt.formhp_partner_lend"), getattr(self.drv, "cpu_rows_claimed", None)
        for book in (_standbys(), pl.reserved() if pl is not None else {}):
            out |= {(int(l), int(r)) for (tier, l), rows in book.items() if int(tier) == TIER_CPU for r in rows}
        return out | {(int(l), int(r)) for l, rows in ((claimed() if callable(claimed) else None) or {}).items() for r in rows}

    def rest(self) -> int:
        """The RAM's new rows somebody lives in still, or is on his way out of or into, or counts on."""
        rf = self.drv._bufswap.__dict__.get("_ram_rf")
        at = {(l, r) for l, _e, r in self.later.left(self.tier, self.drv.executor.tables, TIER_CPU)} | self._kept()
        at |= {(int(l), int(r)) for (l, _t), (_e, r, *_more) in (rf.run if rf is not None else {}).items()}        # (its end would write down that the row holds him)
        its = {int(l): frozenset(rows) for l, rows in self.later.index.get(self.tier, {}).items()}
        return sum(1 for l, r in at if r in its.get(l, ()))

    def _borrowed(self, m: Any) -> bool:
        """Does a move read out of one of those rows, or write into one?"""
        rows = self.later.index.get(self.tier, {}).get(int(m[0]), ())
        return any(int(m[t]) == TIER_CPU and int(m[t + 1]) in rows for t in (2, 4))

    def ram_named(self) -> List[str]:
        """What names the RAM's borrowed rows still. [] = nobody lives there or is on his way, and every order that was given before that is answered, on every card's lane, those of groups that were thrown away as well: one
        may still read out of such a row, or write into it. (A round that was launched before may still read there: the caller waits for those.)"""
        self._void()
        n, now = self.rest(), self.clock()
        if n < self.last_ram or not n:
            self.last_ram, self.moved = n, now
        elif now - self.moved > ROOM_S:
            self._make_room(sorted({l for l, _e, _r in self.later.left(self.tier, self.drv.executor.tables, TIER_CPU)}))
        out = ([f"{n} experts live in the RAM they borrowed"] if n else []) + self._open_step(self._borrowed)
        if out:
            self.upto_ram = None
            return out
        self.upto_ram = self.upto_ram or self._lanes()
        k = self._unanswered(self.upto_ram)
        return [f"{k} orders to the cards that were given before that are not answered"] if k else []

    def holes(self) -> int:
        """Layers in which the card has a free row besides its buffer row, and nobody is on his way into it."""
        bx, tb = self.drv._bufswap, self.drv.executor.tables
        T, SL, res = np.asarray(tb.tier_of), np.asarray(tb.slot_of), bx.reserved()
        return sum(1 for l in range(T.shape[0]) if bx._spare_rows(l, self.tier, T, SL, res))

    def through(self) -> None:
        """Everybody may come from anywhere again."""
        self.drv.cpu_first_from = None
        logger.info("%s card tier %d: %d experts live there again, %.1f s", MARK, self.tier, sum(experts_on(self.drv, self.tier).values()), self.clock() - self.t0)
