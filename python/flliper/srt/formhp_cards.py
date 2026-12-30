# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CARDS: partner cards leave the running server, for whatever else is to run on them, and come back. Answers go on meanwhile, slower.

WHO ASKS. ``GET /cards`` and ``POST /cards {"in": [0, 1, 2, 4]}`` (``formhp_cards_front``): the cards that are to be in, by their ranks. This module decides, does it, and says at any time where it stands. Nothing here
happens by itself: a card that is out stays out until somebody asks for it, however long.

OUT, one card after the other (two at once would be registered twice with the 5090's driver, in RAM and on the card):

    1. is there RAM for its experts, with what this server gives back itself? If not: refused, with numbers, and nothing has been touched
    2. RAM: the pages come, every process tells its driver (``formhp_later_rows``)
    3. its experts go there, beside the rounds (``formhp_card_empty``)
    4. it leaves the group: the first round without it follows the last with it on the 5090's own stream (``formhp_card_out``, ``formhp_seats_gone``), then it parks
    5. every other process lets go of its memory, and only when ALL have said so the card gives it back to its driver (``formhp_card_leave``)

BESIDE ANOTHER PROGRAM. From then on the card is somebody else's, and our process there may not live through what is done to it. So it lets go of the other cards' memory before it gives its own back, and nobody needs it for what they
do: they go and come without a word to it, and it sees them when it comes back itself (:meth:`Cards._sees_the_others`). What it did not let go of then is asked for when one of those cards is to go, before anything else is touched:
no work on the card, a call into its driver. If it does not do it the other card stays, with the reason.

IN, the other way round: is its memory free again? If not: refused, with numbers, and nothing has been touched. Then memory, mappings with a pattern read and written over each, the whole table, the first round, its experts,
and last the RAM, once every process has let go of that. A card whose way back was refused though nobody else has it is tried again without being asked, and RAM that stayed in use is asked for again (:meth:`Cards.see_to_it`);
what comes to nothing then comes back with the next start, and the outside reads so (``needs_restart``). What the first card's driver registers has an end: that memory, and the RAM experts have borrowed. So a card
goes only if every one that is out can come back beside it (:meth:`Cards._would_not_return`), and comes only when there is room (:meth:`Cards._finds_room`).

WHERE IT GOES WRONG. Up to the end of 3 the card is simply told to stay, and is what it was. From 4 on a card that does not say what is asked of it stays out of the rounds and keeps its memory: :data:`FAILED`, with the
reason; it can be asked for again in both directions. There is no time after which something is taken for said, and "no answer" is not "no": whether a card has its memory is what the card itself says (:func:`has_memory`), not
what it was told. The RAM its experts borrowed goes only when nobody lives there and nothing names it, whenever that is (:meth:`Cards._fill`), and the card does not leave again before.

TWO THREADS. The change runs on one of its own (RAM, drivers, waiting). What touches the tables, the exchange or the rounds is done by the scheduler's thread between two rounds: :meth:`Cards.at_round` hands it over,
:meth:`Cards.tick` does it.

Third-party projects: looked for (the plan names them): none takes one card out of a server that answers."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from flliper.srt.formhp_placement import TIER_CPU

logger = logging.getLogger(__name__)

MARK = "FORMHP-CARDS"
IN, LEAVING, OUT, JOINING, FAILED = "in", "leaving", "out", "joining", "failed"
#: s until a step that is refused is said to be stuck, and turned back where that is possible; s a card's process has for an order
STUCK_S, ORDER_S = 60.0, 120.0
#: s of the scheduler's time a card that is back waits for the last ones who live in the RAM it had borrowed while nobody leaves: they live well there, and whoever comes next, or the next try, has them asked again
HOME_S = 15.0
#: a card that was asked for and did not come back though nobody else is on it: s until the server tries again by itself, and how often; behind that it comes back with the next start
AGAIN_S, TRIES = (5.0, 20.0), 2
#: RAM that stayed in use: s until it is asked for again, longer from time to time: nobody can change anything meanwhile, and in front of the next card that comes it is asked for anyway
RAM_AGAIN_S = (5.0, 20.0, 60.0, 300.0)
#: s between two boundaries that count as time the scheduler came by, at the most
BETWEEN_S = 0.25
#: s a card is asked again and again to let go of the memory of another one; one that is out has no longer than this for its answer either: whoever asks for the change waits for it
LET_GO_S = 8.0
#: s between two words to the outside while nothing changes
SAY_S = 5.0
#: looks at the tables before a card is said to hold more than its area in RAM takes, and s between two of them: the scheduler's thread may be in the middle of a switch
LOOKS, LOOK_S = 3, 0.01
#: s a card has at the start to say what it is, and s until those that have not are asked again
ASK_S, ASK_AGAIN_S = 10.0, 5.0
#: MiB another program may leave behind on a card without keeping it out (the driver's own books)
SLACK_MIB = 64
MIB = 1 << 20


class Refused(RuntimeError):
    """It cannot be done; what has been done is undone."""


class NotNow(Refused):
    """.. but it may be possible in a moment, and nobody has to ask again (:meth:`Cards.see_to_it`)."""


class Broken(RuntimeError):
    """It could be neither done nor undone: the card stays where it is."""


class Card:
    """One card as the outside sees it."""

    def __init__(self, rank: int, name: str, model: str = "", uuid: str = "", tier: int = 0):
        self.rank, self.seat, self.name, self.model, self.uuid, self.tier = int(rank), int(rank) - 1, name, model, uuid, int(tier)
        self.state, self.since, self.progress, self.why = IN, time.time(), 0.0, ""
        #: it did not come back, and the server's own tries came to nothing either: it does with the next start
        self.needs_restart = False
        #: bytes: on the card now (used, total), in use when it was last out, free then
        self.used = self.total = self.left = 0
        self.free_then: Optional[int] = None

    def turn(self, state: str, why: str = "") -> None:
        self.state, self.since, self.progress, self.why = state, time.time(), 0.0, why


class _Ask:
    def __init__(self, fn: Callable[[], Any]):
        self.fn, self.done, self.got, self.exc = fn, threading.Event(), None, None  # type: Callable[[], Any], threading.Event, Any, Optional[BaseException]
        self.begun = False                                   # (the scheduler's thread is in the middle of it)


class Work(NamedTuple):
    """What the server lends: everything here is made elsewhere, and a test brings its own."""
    drv: Any                                                 # the exchange's driver
    seats: Any                                               # formhp_card_out.HostSeats
    later: Any                                               # formhp_later_rows.LaterRows
    orders: Any                                              # formhp_card_orders.Orders
    paths: Any                                               # the cards' ways to each other
    leave: Any                                               # formhp_card_leave
    rows: Any                                                # formhp_later_rows
    empty: Callable[[Any, int, Any], Any]                    # formhp_card_empty.CardEmpty
    lend: Callable[[], Any] = lambda: None                   # formhp_partner_lend.installed
    cold: Callable[[], Any] = lambda: None                   # the split of a prompt's experts in RAM over the cards (formhp_peer_cold.HostPeerCold)
    wake: Callable[[], None] = lambda: None                  # the scheduler's loop looks up, if it sleeps
    enter: Callable[[], None] = lambda: None                 # a thread of this module begins: it is to speak to the first card's driver
    known: Callable[[], Tuple[int, int]] = lambda: (1 << 62, 1 << 62)                      # bytes the first card's driver registers beside what it has: planned with, and at the most
    owed: Callable[[Sequence[int]], int] = lambda _seats: 0  # .. and how much more it has to when these seats are out, too, and all come back one behind the other (formhp_card_leave.owed)
    registers: Callable[[int], int] = lambda _seat: 0        # .. for this seat's memory


class Cards:
    def __init__(self, work: Work, cards: Sequence[Card], path: str = "", clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], Any] = time.sleep):
        self.w, self.cards, self.path, self.clock, self.sleep = work, {c.rank: c for c in cards}, path, clock, sleep
        self.partners = [r for r in sorted(self.cards) if r > 0]
        self.lock, self.thread = threading.Lock(), None  # type: threading.Lock, Optional[threading.Thread]
        self.changing, self.waits, self.error = False, "", ""
        #: {rank: what it was in front of the change that is under way}
        self.before: Dict[int, str] = {}
        self._ask: Optional[_Ask] = None
        self.stock_out = False
        #: {who: what was logged of him last}, without its numbers (:meth:`_new`)
        self.told: Dict[str, str] = {}
        self.empties: Dict[int, Any] = {}
        #: {rank: {the seats whose memory that process has open: does it see it?}}. Noted before it is told where that memory is, and until it has said that it has let go: whatever it answers in between, it may have it open. False
        #: from the moment on in which it is asked to let go: it may have done so, or half of it, and answer late or never
        self.sees: Dict[int, Dict[int, bool]] = {r: {self.cards[z].seat: True for z in self.partners if z != r} for r in self.partners}
        #: the ranks whose drivers may know of the RAM of cards that are out
        self.ram: Set[int] = set(self.partners)
        #: {rank: why it could not come back} of the cards that are out, as it was at the last look: another program is on it
        self.taken: Dict[int, str] = {}
        #: {rank: [how often it was tried, when it is again]} of the cards that were asked for and are not back, and the same of those that are back and whose RAM stayed in use
        self.again: Dict[int, List[float]] = {}
        self.owes: Dict[int, List[float]] = {}
        #: what the first card's driver took beside what it had, when it was asked last (it is asked of every mapping: not every few seconds)
        self.room: Optional[int] = None
        self.asking = threading.Lock()
        #: s in which the scheduler came by, while somebody waited for it: what is stuck is told by this time. The clock goes on during a pass over a long prompt, in which nothing can move
        self.lived, self._came = 0.0, 0.0
        self.say()

    # -- said to the outside
    def state(self) -> Dict[str, Any]:
        from flliper.srt.layers.moe.formhp_later_rows import kept_free

        out = []
        for c in self.cards.values():
            why, nb = self._why_not(c), 0
            if c.state == IN and not why:
                try:
                    need = self._need(c)
                    why = self.w.later.fits(c.tier, need)
                    nb = 0 if why else self.w.rows.nbytes(self.w.later.share.layout, c.tier, need)
                    why = why or self._would_not_return([c])
                except Exception as exc:  # noqa: BLE001 -- this card's word; the others have theirs
                    why = f"what it takes to empty it is not known: {type(exc).__name__}: {exc}"
                if why and self._new(c.name, why):
                    logger.warning("%s %s cannot leave now: %s", MARK, c.name, why)
            out.append({"seat": c.rank, "name": c.name, "model": c.model, "uuid": c.uuid, "role": "partner" if c.rank else "host", "state": c.state, "since": round(c.since, 1), "progress": round(c.progress, 3),
                        "experts": sum(self._experts(c).values()), "vram_used_mib": c.used // MIB, "vram_total_mib": c.total // MIB, "vram_left_when_out_mib": c.left // MIB, "ram_needed_mib": nb // MIB,
                        "can_leave": c.state in (IN, FAILED) and not why, "why_not": why or c.why or self.taken.get(c.rank, ""), "waiting_for": self.waits if c.state in (LEAVING, JOINING) else "",
                        "needs_restart": c.needs_restart})
        return {"cards": out, "host_ram": {"available_mib": int(self.w.later.free()) // MIB, "keep_free_mib": kept_free() // MIB}, "changing": self.changing, "last_error": self.error}

    def say(self) -> None:
        if self.path:
            try:
                from flliper.srt.formhp_card_orders import _write

                _write(self.path, {**self.state(), "t": time.time()})
            except Exception as exc:  # noqa: BLE001 -- the outside sees an older word; the change goes on
                if self._new("", f"{type(exc).__name__}: {exc}"):
                    logger.warning("%s its state is not written: %s: %s", MARK, type(exc).__name__, exc)

    def _new(self, who: str, why: str) -> bool:
        """Is that something else than what was logged of him last? Other numbers in the same words are not."""
        why = re.sub(r"\d+", "#", why)
        new, self.told[who] = self.told.get(who) != why, why
        return new

    def keep_saying(self, every_s: float = SAY_S) -> threading.Thread:
        """The outside reads how much RAM is free, too: that changes by itself."""
        def run() -> None:
            while True:
                time.sleep(every_s)
                if not self.changing:
                    self.look_at_those_out()
                    self.see_to_it()
                    self.say()

        t = threading.Thread(target=run, name="formhp-cards-say", daemon=True)
        t.start()
        return t

    def look_at_those_out(self) -> None:
        """Is somebody else's program on a card that is out? For the outside; whoever asks for a change has it looked at once more. Never beside a change, whose orders go the same way."""
        with self.lock:
            if not self.changing:
                self.taken = {c.rank: w for c in self.cards.values() if c.state == OUT for w in [self._not_free(c, 2.0)] if w}

    def see_to_it(self) -> bool:
        """What was asked for and is not so yet, once its time has come: a card that did not come back is tried again, RAM that stayed in use is asked for again. Whoever asks for something else ends that. -> has something begun?"""
        now = self.clock()
        with self.lock:
            if self.changing:
                return False
            come = [self.cards[r] for r, (_n, at) in self.again.items() if at <= now and self.cards[r].state in (OUT, FAILED)]
            owes = [self.cards[r] for r, (_n, at) in self.owes.items() if at <= now and self.cards[r].state == IN]
            if not come and not owes:
                return False
            for c in list(come):
                why = f"{c.name}: its process says nothing" if c.state == FAILED and not self._speaks(c.rank) else self._not_free(c)
                if why:                                      # (somebody else has the card now: it was given away, and whoever wants it back says so)
                    come.remove(c)
                    self._not_back(c, why, tries=c.state == FAILED)
            if not come and not owes:
                return False
            self._begins([], come)
        logger.info("%s once more, by itself: %s", MARK, "; ".join([f"{c.name} is to come back" for c in come] + [f"the RAM of {c.name}'s experts is to go back" for c in owes]))
        self._runs([], come, owes)
        return True

    def _not_back(self, c: Card, why: str, tries: bool = True) -> None:
        """A card that was asked for is not back: when it is tried again, or that it is not any more."""
        n = int(self.again.pop(c.rank, [0, 0.0])[0]) + 1
        if not tries:
            return
        if n <= TRIES:
            self.again[c.rank] = [n, self.clock() + AGAIN_S[min(n, len(AGAIN_S)) - 1]]
            return
        c.needs_restart, c.why = True, f"it comes back with the next start of the server, {n} tries came to nothing: {why}"
        logger.error("%s %s: %s", MARK, c.name, c.why)

    def _still_owed(self, c: Card) -> None:
        n = int(self.owes.get(c.rank, [0, 0.0])[0]) + 1
        self.owes[c.rank] = [n, self.clock() + RAM_AGAIN_S[min(n, len(RAM_AGAIN_S)) - 1]]

    def _measure(self) -> None:
        try:
            self.room = int(self.w.known()[0])
        except Exception as exc:  # noqa: BLE001 -- then nobody knows, and what the driver refuses is said
            self.room = None
            logger.warning("%s what the first card's driver has registered is not known: %s: %s", MARK, type(exc).__name__, exc)

    def _would_not_return(self, go: Sequence[Card]) -> str:
        """Why the first card's driver would not take the memory of one of the cards that are out then when it comes back: it registers so much and no more, the RAM their experts borrow with it. "" = it would."""
        left = None if self.room is None or not go else self.room - self.w.owed([c.seat for c in go])
        if left is None or left >= 0:
            return ""
        stays = [self.cards[r].name for r in sorted(self.owes)]
        return (f"it could not come back: the first card's driver would have to register {-left / 2**30:.1f} GiB more than it takes" +
                (f"; the RAM the experts of {' and '.join(stays)} had borrowed is still in use" if stays else ""))

    def _there(self) -> List[int]:
        """The partner cards that have their memory, without those that have failed and say nothing."""
        return [r for r in self.partners if self.cards[r].state != OUT and self.cards[r].free_then is None and (self.cards[r].state != FAILED or self._speaks(r))]

    def _speaks(self, rank: int) -> bool:
        """Does the loop of a card that has failed still do what it is asked? One that stands in the middle of a round does not."""
        return bool(self._order(rank, "there", 2.0)["ok"])

    def _wait_for(self, what: str) -> None:
        if what != self.waits:
            self.waits = what
            self.say()

    def _experts(self, c: Card, but: Mapping[int, Any] = {}) -> Dict[int, int]:
        from flliper.srt.layers.moe.formhp_card_empty import experts_on

        return experts_on(self.w.drv, c.tier, but)

    def _need(self, c: Card) -> Dict[int, int]:
        """{layer: rows in RAM it takes to empty the card}, and :data:`formhp_later_rows.SPARE` more. Whoever lives in a row it lends has his own there already (``PartnerLend.ways_home``)."""
        from flliper.srt.layers.moe.formhp_later_rows import rows_for

        lend, need = self.w.lend(), {}  # type: Any, Dict[int, int]
        for n in range(LOOKS):
            if n:
                self.sleep(LOOK_S)
            need = self._experts(c, lend.ways_home(c.tier) if lend is not None else {})
            if not self.w.later.fits(c.tier, need):
                return rows_for(self.w.later.share.layout, c.tier, need)
        return need

    def _why_not(self, c: Card) -> str:
        """Why this card cannot leave, whoever asks; "" = it can."""
        if c.rank == 0:
            return "the first card computes everything but the partners' experts: it cannot leave yet"
        if c.tier not in self.w.later.cards:
            return "this server was started without room in RAM for its experts (FORMHP-LATER-ROWS)"
        if self.w.seats.gone is None:
            return "this server's rounds have every card in them (FORMHP-SEATS-GONE)"
        return self.w.leave.why_not(self.w.paths, c.seat)

    # -- asked by the outside (any thread)
    def want(self, seats: Any) -> Dict[str, Any]:
        """``seats`` = the ranks that are to be in. -> {"code": 200 it is so already | 202 begun | 400 | 409 not possible, "why", ..}. Refused before anything is touched, or begun."""
        if not isinstance(seats, (list, tuple)) or any(isinstance(s, bool) or not isinstance(s, int) for s in seats):
            return {"code": 400, "why": 'the cards that are to be in, as numbers: {"in": [0, 1, 2]}'}
        wanted, strange = set(seats), sorted(set(seats) - set(self.cards))
        if strange:
            return {"code": 400, "why": f"there is no card {', '.join(map(str, strange))}, there are {', '.join(map(str, sorted(self.cards)))}"}
        with self.lock:
            if self.changing:
                return {"code": 409, "why": "another change is under way: " + (", ".join(f"{c.name} {c.state}" for c in self.cards.values() if c.state in (LEAVING, JOINING)) or
                                                                               "RAM that experts had borrowed goes back")}
            go = [c for c in self.cards.values() if c.state in (IN, FAILED) and c.rank not in wanted]
            come = [c for c in self.cards.values() if c.state != IN and c.rank in wanted]
            for r in [r for r in self.again if r not in wanted]:
                del self.again[r]                            # (it is to stay out)
            if not go and not come:
                return {"code": 200, "why": ""}
            some = [c for c in come if c.state != FAILED or self._speaks(c.rank)]
            come = some if some or go else come              # (one that has failed and says nothing stays as it is, and the others need not wait for that)
            no = self._refusal(go, come)
            if no:
                return {"code": 409, **no}
            for c in come:
                self.again.pop(c.rank, None)                 # (counted anew)
            self._begins(go, come)
        self._runs(go, come)
        return {"code": 202, "why": ""}

    def _begins(self, go: Sequence[Card], come: Sequence[Card]) -> None:
        self.changing, self.error, self.before = True, "", {c.rank: c.state for c in self.cards.values()}
        for c in go:
            c.turn(LEAVING)
        for c in come:
            c.turn(JOINING)

    def _runs(self, go: Sequence[Card], come: Sequence[Card], *owes: Sequence[Card]) -> None:
        self.say()
        self.thread = threading.Thread(target=self._run, args=(go, come, *owes), name="formhp-cards", daemon=True)
        self.thread.start()

    def _refusal(self, go: Sequence[Card], come: Sequence[Card]) -> Dict[str, Any]:
        """{} = it can begin."""
        idle, go = [c for c in go if c.state != IN], [c for c in go if c.state == IN]             # (the first have no part in the rounds and no expert: all they do is give their memory back)
        for c in idle:
            if self._why_not(c):
                return {"why": f"{c.name}: {self._why_not(c)}"}
        needs = {}  # type: Dict[int, Dict[int, int]]
        for c in go:
            why = self._why_not(c)
            if not why:
                needs[c.tier] = self._need(c)
                why = self.w.later.fits(c.tier, needs[c.tier])
            if why:
                return {"why": f"{c.name}: {why}"}
        if go and len([c for c in self.cards.values() if c.rank and c.state == IN and c not in go]) + len(come) < 1:
            return {"why": "one partner card at the least stays: the rounds are recorded with partners"}
        for c in come:
            why = self._not_free(c)
            if why:
                return {"why": why}
        if go:
            # (whoever comes back gives his RAM back first)
            back = sum(n for c in come for _at, n in self.w.later.there.get(c.tier, ())) + self._stock_bytes()
            need = sum(self.w.rows.nbytes(self.w.later.share.layout, t, n) for t, n in needs.items())
            got = self.w.rows.too_little(need, back, self.w.later.free)
            if got["why"]:
                names = " and ".join(c.name for c in go)
                return {**got, "why": f"{names}: {got['why']}"}
            self._measure()
            why = self._would_not_return(go)
            if why:
                return {"why": f"{' and '.join(c.name for c in go)}: {why}"}
        why = self._not_open([*idle, *go], come)
        return {"why": why} if why else {}

    def _not_open(self, go: Sequence[Card], come: Sequence[Card]) -> str:
        """The cards that have no part in the rounds let go of the memory of those that are to go. Nobody uses what they see, so the change has not begun with it, and where one does not do it, nothing is touched. (One of
        ``come`` is asked when it is back, like everybody.) -> "" or who, and why."""
        for c in go:
            for x in [self.cards[r] for r in self.partners if r != c.rank and self.cards[r].state in (OUT, FAILED) and self.cards[r] not in come and c.seat in self.sees[r]]:
                kept = self._closes(x, c, LET_GO_S)
                if kept:
                    return f"{x.name} {'is out' if x.state == OUT else 'has failed'} and still has the memory of {c.name} open: {kept}"
        return ""

    def _closes(self, x: Card, c: Card, wait_s: float) -> str:
        """``x``, which nobody computes with, lets go of the memory of ``c``. ``wait_s``: for its answer; without one it takes no other order. -> "" or what it still has of it, and the book says so."""
        end = self.clock() + LET_GO_S
        self.sees[x.rank][c.seat] = False
        while True:
            a = self._order(x.rank, "unbind", wait_s, seat=c.seat)
            if a["ok"] and not a["got"]:
                self.sees[x.rank].pop(c.seat)
                return ""
            if not a["ok"] or self.clock() > end:
                return ", ".join(a["got"]) if a["ok"] else a["why"]
            self.sleep(0.05)

    def _not_free(self, c: Card, wait_s: float = 10.0) -> str:
        """Another program still has memory on a card that is to come back."""
        a = self._order(c.rank, "card_memory", wait_s)
        if not a["ok"]:
            return f"{c.name}: its process does not say what is free there: {a['why']}"
        free = int(a["got"]["free"])
        c.used, c.total = int(a["got"]["total"]) - free, int(a["got"]["total"])
        if a["got"].get("has", True):                        # (it never gave it back, or took it again and nobody heard of it)
            c.free_then = None
            return ""
        if c.free_then is None or free >= c.free_then - SLACK_MIB * MIB:                          # (None: it gave it back and nobody heard of it. Its driver will say)
            return ""
        return f"{c.name} is in use: {(c.free_then - free) / 2**30:.1f} GiB of its memory are somebody else's, {free / 2**30:.1f} of the {c.free_then / 2**30:.1f} GiB it needs are free"

    # -- the scheduler's thread
    def due(self) -> bool:
        return self._ask is not None

    def tick(self) -> None:
        """Between two rounds, on the thread that launches them. One question at a time; None = it is asked again at the next boundary."""
        with self.asking:
            a = self._ask
            if a is None:
                return
            a.begun = True
        now = self.clock()
        self.lived, self._came = self.lived + min(BETWEEN_S, max(0.0, now - self._came)), now
        try:
            a.got = a.fn()
        except BaseException as exc:  # noqa: BLE001 -- it is the change's to answer for, not the round's
            a.exc = exc
        with self.asking:
            a.begun = False
            if a.got is not None or a.exc is not None:
                self._ask = None
                a.done.set()

    def at_round(self, fn: Callable[[], Any], what: str, limit: Optional[float] = None) -> Any:
        """``fn()`` between two rounds, again and again until it says something other than None. ``limit`` s of the scheduler's time (:attr:`lived`): then :class:`Refused`, and ``fn`` is not called again; whatever it is in the
        middle of then counts, however long that takes."""
        a, t0, lived = _Ask(fn), self.clock(), self.lived
        with self.asking:
            self._ask = a
        while not a.done.wait(0.02):
            self.w.wake()
            if self.clock() - t0 > 1.0:
                self._wait_for(what)
            if limit is not None and self.lived - lived > limit:
                with self.asking:
                    if a.begun or a.done.is_set():
                        continue
                    self._ask = None
                raise Refused(f"{what}: not in {limit:.0f} s")
        self._wait_for("")
        if a.exc is not None:
            raise a.exc
        return a.got

    # -- the other processes
    def _order(self, rank: int, what: str, wait_s: float = ORDER_S, **more: Any) -> Dict[str, Any]:
        return self.w.orders.all((rank,), what, wait_s, **more)[rank]

    def _must(self, rank: int, what: str, **more: Any) -> Any:
        """The card's answer. :class:`Refused` = it has said no; :class:`Broken` = it has said nothing: it may do it yet."""
        a = self._order(rank, what, **more)
        if not a["ok"]:
            raise (Refused if a.get("answered", True) else Broken)(f"{self.cards[rank].name}, {what}: {a['why']}")
        return a["got"]

    def _has(self, c: Card) -> Optional[bool]:
        """Has it the memory of its experts? None = it does not say."""
        a = self._order(c.rank, "card_memory", 10.0)
        return a["got"].get("has") if a["ok"] else None

    def _stock_bytes(self) -> int:
        """RAM the partner cards keep for a long prompt (``formhp_pd_room.Stock``): it goes back before a card leaves."""
        if self.stock_out:
            return 0
        said = self.w.orders.all(self._there(), "stock_bytes", 5.0)
        return sum(int(a["got"] or 0) for a in said.values() if a["ok"])

    def _stock(self, on: bool) -> None:
        said = self.w.orders.all(self._there(), "stock", ORDER_S, on=on)
        self.stock_out = not on
        for r, a in said.items():
            if not a["ok"]:
                logger.warning("%s %s: the RAM it keeps for a long prompt: %s", MARK, self.cards[r].name, a["why"])

    # -- a change
    def _run(self, go: Sequence[Card], come: Sequence[Card], owes: Sequence[Card] = ()) -> None:
        try:
            self.w.enter()
            self._tidy(owes)
            for c, step in [(c, self._join) for c in come] + [(c, self._leave if self.before[c.rank] == IN else self._give) for c in go]:
                t0 = self.clock()
                try:
                    step(c)
                    logger.info("%s %s is %s, %.1f s", MARK, c.name, c.state, self.clock() - t0)
                    if c.state == IN:
                        self.again.pop(c.rank, None)
                        c.needs_restart = False
                except Exception as exc:  # noqa: BLE001 -- told; the others still have their turn
                    self.error = f"{c.name}: {exc}"
                    if c.state in (LEAVING, JOINING):
                        c.turn(self.before[c.rank] if isinstance(exc, Refused) else FAILED, str(exc))
                    if c in come:
                        self._not_back(c, str(exc), tries=isinstance(exc, NotNow) or c.state == FAILED)
                    (logger.error if c.state == FAILED else logger.warning)("%s %s is %s: %s", MARK, c.name, c.state, exc, exc_info=not isinstance(exc, (Refused, Broken)))
                self.say()
            if self.stock_out and all(c.state == IN for c in self.cards.values()):
                self._stock(True)
        finally:
            self._measure()
            self.changing, self.waits, self.taken = False, "", {}                                                          # (the next look says what is so now)
            self.say()

    def _tidy(self, cards: Sequence[Card]) -> None:
        """The RAM the experts of cards that are back had borrowed, where it stayed in use: asked for once more. Whatever goes wrong, whoever is to come has his turn."""
        for c in cards:
            if not self.w.later.there.get(c.tier) or c.state != IN:
                self.owes.pop(c.rank, None)
                continue
            try:
                self._wait_for(f"the RAM the experts of {c.name} had borrowed")
                self._home(c, self.w.empty(self.w.drv, c.tier, self.w.later))
            except Exception as exc:  # noqa: BLE001 -- the pages stay, with their bytes
                self._still_owed(c)
                self.error = f"{c.name}: the RAM its experts had borrowed stays in use: {type(exc).__name__}: {exc}"
                logger.warning("%s %s", MARK, self.error, exc_info=True)

    def _finds_room(self, c: Card) -> None:
        """Does the first card's driver take that card's memory beside what it has registered? What cards that are back still hold of the RAM goes first. Otherwise it is not tried: it would be refused halfway."""
        for again in (True, False):
            try:
                left = int(self.w.known()[1]) - int(self.w.registers(c.seat))
            except Exception as exc:  # noqa: BLE001 -- then nobody knows, and what the driver refuses is said
                logger.warning("%s %s: whether the first card's driver takes its memory is not known: %s: %s", MARK, c.name, type(exc).__name__, exc)
                return
            if left >= 0:
                return
            owes = [z for z in self.cards.values() if z.state == IN and self.w.later.there.get(z.tier)]
            if not again or not owes:
                break
            self._tidy(owes)
        stays = " and ".join(z.name for z in self.cards.values() if z.state == IN and self.w.later.there.get(z.tier))
        raise NotNow(f"the first card's driver would have to register {-left / 2**30:.1f} GiB more than it takes" + (f": the RAM the experts of {stays} had borrowed is still in use" if stays else ""))

    def pipeline_rests(self) -> bool:
        """No prompt goes through all cards while one is out, or on its way."""
        return self.changing or any(c.state != IN for c in self.cards.values())

    # -- out
    def _leave(self, c: Card) -> None:
        w, need, lend = self.w, {}, None  # type: Work, Dict[int, int], Any
        try:
            if not self.stock_out:
                self._stock(False)
            if w.later.there.get(c.tier):                    # (from the last time: somebody did not leave it, or did not let go of it)
                if not self._home(c, w.empty(w.drv, c.tier, w.later)):
                    raise Refused(f"the RAM it borrowed the last time is still in use: {self.error}")
            lend = w.lend()
            if lend is not None:
                self.at_round(lambda: lend.leaves(c.tier) or None, "the rows it lends", STUCK_S)
            self._recalled(w.empty(w.drv, c.tier, w.later), lambda: True)                         # (in front of the count: they leave from there)
            need = self._need(c)
            if w.later.fits(c.tier, need):
                raise Refused(w.later.fits(c.tier, need))
            no = w.rows.too_little(w.rows.nbytes(w.later.share.layout, c.tier, need), 0, w.later.free)
            if no["why"]:
                raise Refused(no["why"])
            self._wait_for("RAM")
            w.rows.take(w.later, c.tier, need, w.orders, self._there(), told=lambda p: self._progress(c, 0.4 * p))                    # (it raises, and nothing of it is left, or it says so)
            e = self.empties[c.seat] = w.empty(w.drv, c.tier, w.later)
            try:
                self._recalled(e, lambda: (w.later.rows(c.tier, need), e.out(), True)[-1])         # (the RAM took seconds: whoever has gone out there meanwhile comes back first, in the same breath)
                self._emptied(c, e)
                self._out_of_the_rounds(c)
            except Exception:
                self._home(c, e)
                raise
        except Exception as exc:  # noqa: BLE001 -- up to here the rounds count on it: whatever it was, it computes on as before, and its experts come home
            why = str(exc) if isinstance(exc, Refused) else f"{type(exc).__name__}: {exc}"
            self._lends(c, lend)
            raise Refused(why) from exc
        try:
            self._give(c)
        except Broken as exc:
            self._taken_back(c, exc)

    def _taken_back(self, c: Card, exc: Broken) -> None:
        """It has no part in the rounds any more, and its memory did not become free. Nobody has anything of a card like that: it computes again, with its experts, as if nobody had asked. That raises :class:`Refused`. Where it
        cannot, because it is still in the middle of its last round, or does not come back, the rounds go on without it, and ``exc`` says so."""
        if not self.at_round(lambda: (self.w.seats.stands(c.seat), True), "a pause between two rounds")[0]:
            raise exc
        c.turn(JOINING)
        try:
            if self.at_round(lambda: (self.w.seats.parked(c.seat)[0], True), "a pause between two rounds")[0]:
                self._join(c)
            else:                                            # (nobody has let go of anything yet)
                self._into_the_rounds(c)
        except Exception as more:  # noqa: BLE001
            raise Broken(f"{exc}; and it does not compute again: {more}") from exc
        c.why = f"it stays: {exc}"
        raise Refused(c.why) from exc

    def _recalled(self, e: Any, then: Callable[[], bool]) -> None:
        """``then()`` at a boundary at which no expert in a lent row of the first card has his way back on this one. Until then they are sent."""
        try:
            self.at_round(lambda: then() if e.recall() else None, "the experts whose way back it is", STUCK_S)
        finally:
            self.at_round(lambda: (e.recall_over(), True)[1], "a pause between two rounds")

    def _lends(self, c: Card, lend: Any) -> None:
        """Its lent rows are filled again. What goes wrong is said: the card computes all the same."""
        try:
            if lend is not None:
                self.at_round(lambda: lend.returns(c.tier) or True, "a pause between two rounds")
        except Exception as exc:  # noqa: BLE001
            self.error = f"{c.name} computes, but the rows it lends are not: {type(exc).__name__}: {exc}"
            logger.warning("%s %s", MARK, self.error, exc_info=True)

    def _give(self, c: Card) -> None:
        """It has no part in the rounds: once it rests, and everybody has let go of its memory, that is its driver's."""
        w, word = self.w, [""]

        def parked() -> Any:
            ok, word[0] = w.seats.parked(c.seat)
            return True if ok else None

        try:
            self.at_round(parked, "the card to come to rest", STUCK_S)
        except Exception as exc:  # noqa: BLE001 -- it has no part in the rounds any more, whatever it was
            raise Broken(f"it computes no round any more, but has not said that it rests, so it keeps its memory: {word[0]}") from exc
        self._wait_for("every card to let go of its memory")
        said = self._let_go_of(c)
        why = self._forgets_the_ram(c)
        if why:
            raise Broken(f"it is out of the rounds and keeps its memory: {why}")
        self._lets_go_of_the_others(c)
        got = self._order(c.rank, "give_back", said={str(s): v for s, v in said.items()})
        if not got["ok"]:
            raise Broken(f"it is out of the rounds and keeps its memory: {got['why']}")
        c.free_then, c.total = int(got["got"]["free"]), int(got["got"]["total"])
        c.left = c.used = c.total - c.free_then
        c.turn(OUT)

    def _progress(self, c: Card, part: float) -> None:
        if part - c.progress >= 0.02 or part >= 1.0:
            c.progress = min(1.0, part)
            self.say()

    def _emptied(self, c: Card, e: Any) -> None:
        moved, n, t = self.lived, e.n0, self.clock()
        while True:
            left, names = self.at_round(lambda: (e.left(), e.names()), "a pause between two rounds")
            if not names:
                self.at_round(lambda: (e.forget_copies(), True)[1], "a pause between two rounds")
                return
            if left < n:
                moved, n, t = self.lived, left, self.clock()
            self._progress(c, 0.4 + 0.5 * (1.0 - left / max(1, e.n0)))
            if self.lived - moved > STUCK_S:
                raise Refused(f"it does not get empty: {'; '.join(names)}")
            self._wait_for("" if self.clock() - t < 2.0 else "; ".join(names))
            self.sleep(0.02)

    def busy(self, seat: int) -> str:
        """For whoever tells the rounds that the card is missing: what of the exchange still names it."""
        e = self.empties.get(int(seat))
        return "it was never emptied" if e is None else "; ".join(e.names())

    def _out_of_the_rounds(self, c: Card) -> None:
        w, said = self.w, [""]

        def ready() -> Any:
            what, why = w.seats.ask_to_leave(c.seat)
            said[0] = why
            return None if what == "open" else (what, why)

        def leave() -> Any:
            ok, why = w.seats.leave_now(c.seat)
            said[0] = why
            return True if ok else None

        cold = w.cold()
        if cold is not None:
            self.at_round(lambda: (setattr(cold, "gone", cold.gone | {c.rank}), True)[1], "a pause between two rounds")
        try:
            what, why = self.at_round(ready, "the card's word that it is ready", STUCK_S)
            if what != "ready":
                raise Refused(why)
            self.at_round(leave, "the first round without it", STUCK_S)
        except Exception as exc:  # noqa: BLE001 -- nothing has changed: it is told to stay
            self.at_round(lambda: True if w.seats.stay(c.seat) else None, "the card's word that it stays")
            if cold is not None:
                self.at_round(lambda: (setattr(cold, "gone", cold.gone - {c.rank}), True)[1], "a pause between two rounds")
            raise Refused(f"{exc}" + (f" ({said[0]})" if said[0] and said[0] not in str(exc) else "")) from exc
        self._progress(c, 0.92)

    def _let_go_of(self, c: Card, stays: bool = False) -> Dict[int, List[str]]:
        """Every process that may have the card's memory open lets go of it, however long that takes: asked again until all have. -> the last word of each that has something to say, by seats (-1 = the first card). Raises
        :class:`Broken` where one without a part in the rounds does not do it: that may be for good. ``stays``: the card has its memory and keeps it, so what one has open of it who is out, or
        has failed and says nothing, is right as it is."""
        w, said, t0 = self.w, {}, self.clock()  # type: Work, Dict[int, List[str]], float
        ranks = [r for r in self.partners if r != c.rank and c.seat in self.sees[r] and not (stays and r not in self._there())]
        for r in ranks:
            self.sees[r][c.seat] = False
        while True:
            for r in [0, *ranks]:
                if said.get(r - 1) != []:
                    a = {"ok": True, "got": w.leave.unbind(w.paths, c.seat)} if r == 0 else self._order(r, "unbind", seat=c.seat)
                    said[r - 1] = list(a["got"]) if a["ok"] else [a["why"]]
                    if said[r - 1] and r and self.cards[r].state in (OUT, FAILED) and (not a["ok"] or self.clock() - t0 > STUCK_S):
                        raise Broken(f"{self.cards[r].name} may have its memory open: {', '.join(said[r - 1])}")
                    if r and not said[r - 1]:
                        self.sees[r].pop(c.seat, None)
            left = {s: v for s, v in said.items() if v}
            if not left:
                return {s: said.get(s, []) for s in w.leave.readers(w.paths, c.seat)}                 # (who is not among them has nothing of it)
            self._wait_for("; ".join(f"{self.cards[s + 1].name}: {', '.join(v)}" for s, v in sorted(left.items())))
            if self.clock() - t0 > STUCK_S and not self.error:
                self.error = f"{c.name} is out of the rounds, and keeps its memory until everybody has let go of it: {self.waits}"
                logger.warning("%s %s", MARK, self.error)
            self.sleep(0.05)

    def _lets_go_of_the_others(self, c: Card) -> None:
        """While the card is still ours: later there may be nobody left to do it. It does not keep the card in: what it still has stays in the book."""
        for z in [self.cards[r] for r in self.partners if self.cards[r].seat in self.sees[c.rank]]:
            kept = self._closes(c, z, ORDER_S)               # (it cannot give its memory back before it has answered)
            if kept:
                logger.warning("%s %s goes with the memory of %s open, and is asked for it when that one is to go: %s", MARK, c.name, z.name, kept)

    def _forgets_the_ram(self, c: Card) -> str:
        """Its driver is not to know of the RAM of cards that are out any more, while the card is still ours: that RAM goes when they come back, and nobody can wait for this one then. -> "" or why it does."""
        from flliper.srt.layers.moe.formhp_later_rows import LET_GO

        for t in list(self.w.later.there):
            a = self._order(c.rank, LET_GO, card=int(t))
            if not a["ok"]:
                return f"its driver has the RAM of card tier {t}: {a['why']}"
        self.ram.discard(c.rank)
        return ""

    def _sees_the_others(self, c: Card) -> str:
        """It has its memory again: the other cards it has let go of meanwhile, or has never seen, each proven like a way of its own, and the RAM of those that are out. -> "" or whom it does not see, and why. (One that is out
        itself is seen when it comes back, like by everybody.)"""
        from flliper.srt.layers.moe.formhp_later_rows import HOLD

        for z in [self.cards[r] for r in self._there() if r != c.rank and not self.sees[c.rank].get(self.cards[r].seat)]:
            self._wait_for(f"its way to {z.name}")
            try:
                offer = self._must(z.rank, "take_again")     # (it has its memory: it says where that is, and lays the pattern there)
                self.sees[c.rank][z.seat] = False
                got = self._must(c.rank, "rebind", seat=z.seat, offer=dict(offer))
                self._must(z.rank, "settled")
                if got:
                    return f"{c.name} does not see {z.name}: {got}"
                self._must(c.rank, "joined", seat=z.seat)
                self.sees[c.rank][z.seat] = True
            except (Refused, Broken) as exc:
                return f"{c.name} does not see {z.name}: {exc}"
        self.ram.add(c.rank)
        for t, need in list(self.w.later.open.items()):
            a = self._order(c.rank, HOLD, card=int(t), need={str(l): int(n) for l, n in need.items()})
            if not a["ok"]:                                  # (then its copies go through the driver's own buffer)
                logger.warning("%s %s: its driver is not told of the RAM of card tier %s: %s", MARK, c.name, t, a["why"])
        return ""

    # -- in
    def _join(self, c: Card) -> None:
        w, why = self.w, self._not_free(c)
        if why:
            raise Refused(why)
        if c.free_then is None:                              # (it may have its memory: what stands of the ways to it is taken off, then all of it is made anew)
            ok, why = self.at_round(lambda: w.seats.parked(c.seat), "a pause between two rounds")
            if not ok:
                raise Broken(why)
            self._let_go_of(c, stays=True)
        self._finds_room(c)
        self._wait_for("its memory")
        try:
            offer = self._must(c.rank, "take_again")
        except Exception as exc:
            if isinstance(exc, Refused) and self._has(c) is False:
                c.turn(OUT, str(exc))
                raise
            raise Broken(f"nobody knows whether it has its memory: {exc}" if isinstance(exc, Broken) else str(exc)) from exc
        then, c.free_then = c.free_then, None                # (it has it from here on: what is missing on the card is its own)
        bad = self._bind(c, offer) or self._sees_the_others(c)
        if bad:
            why = f"its memory is back, but a way to it is not: {bad}"
            try:
                said = self._let_go_of(c)                    # (all of it again: whoever may have mapped it lets go, and it is another program's as before)
            except Broken as exc:
                raise Broken(f"{why}; and it keeps it: {exc}") from exc
            kept = self._forgets_the_ram(c)
            if not kept:
                self._lets_go_of_the_others(c)
            got = {"ok": False, "why": kept} if kept else self._order(c.rank, "give_back", said={str(s): v for s, v in said.items()})
            if not got["ok"]:
                raise Broken(f"{why}; and it keeps it: {got['why']}")
            c.free_then = int(got["got"]["free"]) if then is None else then
            c.turn(OUT, why)
            raise NotNow(why)
        try:
            self._must(c.rank, "settled")
            w.leave.joined(w.paths, c.seat)
            for r in self._there():
                self._must(r, "joined", seat=c.seat)
        except Refused as exc:
            raise Broken(f"its memory is back, the rounds go on without it: {exc}") from exc
        self._into_the_rounds(c)

    def _into_the_rounds(self, c: Card) -> None:
        """It has its memory, and everybody sees it: the table, the first round with it, its experts."""
        w = self.w
        self._progress(c, 0.3)

        def table() -> Any:
            got, why = w.seats.ask_to_join(c.seat)
            if got == "ready":
                ok, why = w.seats.join_now(c.seat)           # (owed at once: no record goes out meanwhile)
                return ("ready", "") if ok else ("refused", why)
            return None if got == "open" else (got, why)

        try:
            for _ in range(5):                               # (a record had to go out in between: once more)
                got, why = self.at_round(table, "the first round with it", STUCK_S)
                if got == "ready":
                    break
            else:
                raise Refused(why)
        except Exception as exc:  # noqa: BLE001 -- whatever it was: the card has its memory, and no part in the rounds
            self.at_round(lambda: (w.seats.leave_it(c.seat), True)[1], "a pause between two rounds")
            raise Broken(f"its memory is back, the rounds go on without it: {exc}") from exc
        # from here on it computes, whatever goes wrong: that is said, and it is in
        e = self.empties[c.seat] = w.empty(w.drv, c.tier, w.later)
        cold = w.cold()
        if cold is not None:
            self.at_round(lambda: (setattr(cold, "gone", cold.gone - {c.rank}), True)[1], "a pause between two rounds")
        self._lends(c, w.lend())
        self._home(c, e)
        a = self._order(c.rank, "card_memory", 10.0)
        if a["ok"]:
            c.total, c.used = int(a["got"]["total"]), int(a["got"]["total"]) - int(a["got"]["free"])
        c.turn(IN)

    def _bind(self, c: Card, offer: Mapping[str, Any]) -> str:
        """Every process maps the card's memory where it was, and proves it. -> "" or who could not, and why."""
        why = self.w.leave.rebind(self.w.paths, c.seat, offer)
        if why:
            return f"{self.cards[0].name}: {why}"
        for r in [r for r in self._there() if r != c.rank]:
            self.sees[r][c.seat] = False
            a = self._order(r, "rebind", seat=c.seat, offer=dict(offer))
            if not a["ok"] or a["got"]:
                return f"{self.cards[r].name}: {a['got'] if a['ok'] else a['why']}"
            self.sees[r][c.seat] = True
        return ""

    def _home(self, c: Card, e: Any) -> bool:
        """:meth:`_fill`, and whatever it raises is said: the card computes, and its rows and the RAM's are what the tables say."""
        try:
            return self._fill(c, e)
        except Exception as exc:  # noqa: BLE001
            self.error = f"{c.name}: its experts are not all home: {type(exc).__name__}: {exc}"
            logger.warning("%s %s", MARK, self.error, exc_info=True)
            self.at_round(lambda: (e.through(), self.w.later.reopen(c.tier), True)[-1], "a pause between two rounds")
            return False

    def _fill(self, c: Card, e: Any) -> bool:
        """The card's places are filled again, first with those who live in the RAM it borrowed, and that goes: nobody lives there or is on his way, no order and no round that was launched names it, every process has let go.
        False = some of that is not so, and the RAM stays, with all its bytes; the card is what it is all the same. At the end it is full: the exchange knows no card with more than one free row."""
        w = self.w
        self.at_round(lambda: (e.back(), True)[1], "a pause between two rounds")
        n0 = max(1, self.at_round(lambda: (e.rest(), True), "a pause between two rounds")[0])
        moved, n, behind = self.lived, n0, [None]  # type: float, int, List[Any]

        def empty() -> Tuple[int, List[str]]:
            """One look and, where nothing is left, the end of it, in the same breath: between two looks somebody might move in."""
            names = e.ram_named()
            if names:
                behind[0] = None
                return e.rest(), names
            if behind[0] is None:                            # (nobody names them from here on; the rounds that were launched before this may)
                behind[0] = _last_event(w.drv)
                return 0, ["the rounds that were launched before"]
            if not w.drv._bufswap._old_rounds_over() or not (behind[0] is True or behind[0].query()):
                return 0, ["the rounds that were launched before"]
            w.later.forget(c.tier, w.drv.executor.tables, TIER_CPU, getattr(w.drv, "holder", None))
            return 0, []

        while True:
            k, names = self.at_round(empty, "a pause between two rounds")
            if not names:
                break
            if k < n:
                moved, n = self.lived, k
            self._progress(c, 0.4 + 0.5 * (1.0 - k / n0))
            if self.lived - moved > min(HOME_S, STUCK_S):    # (they live well where they are: the card is back all the same, and this is gone through again: :attr:`owes`, and before it leaves the next time)
                self.at_round(lambda: (e.through(), w.later.reopen(c.tier), True)[-1], "a pause between two rounds")
                self._still_owed(c)
                self.error = f"{c.name}: the RAM its experts had borrowed stays in use: {'; '.join(names)}"
                logger.warning("%s %s", MARK, self.error)
                return False
            self.sleep(0.02)
        gone = True
        try:
            w.rows.give(w.later, c.tier, w.orders, sorted(self.ram))
            self.owes.pop(c.rank, None)
        except Exception as exc:  # noqa: BLE001 -- the pages stay, with their bytes: asked for again before it leaves the next time
            self._still_owed(c)
            self.error, gone = f"{c.name} is back, and {exc}: that RAM is not free yet", False
            logger.warning("%s %s", MARK, self.error)
        moved, n = self.lived, None                          # type: float, Optional[int]
        while True:
            k = self.at_round(lambda: (e.holes(), True), "a pause between two rounds")[0]
            if k and (n is None or k < n):
                moved, n = self.lived, k
            if not k or self.lived - moved > STUCK_S:
                break
            self._wait_for(f"{k} layers have places left")
            self.sleep(0.02)
        self.at_round(lambda: (e.through(), True)[1], "a pause between two rounds")
        if k:
            logger.warning("%s %s: %d layers of it have more than one free row, and nobody comes", MARK, c.name, k)
        return gone


@contextlib.contextmanager
def behind_the_rounds(drv: Any) -> Iterator[None]:
    """What is written onto the cards in it comes behind every round that is launched, and in front of the next one. The scheduler's thread works on a stream of its own beside the rounds'; a round is launched behind that one
    (``forward_stream.wait_stream``). This thread waits for nothing: a round that is out may stand there for a word of its. Raises where nobody has said yet which stream that is: on this thread's own it would be the fault again."""
    import torch

    rounds = getattr(drv, "forward_stream", None)
    if rounds is None:
        if torch.cuda.is_available():
            raise RuntimeError("nobody has said yet on which stream the rounds run")
        yield
        return
    mine = torch.cuda.current_stream()
    over = rounds.query()
    rounds.wait_stream(mine)                                 # (a server that computes one round after the other has them on this thread's stream)
    with torch.cuda.stream(rounds):
        yield
    if over:                                                 # (.. and launches the next one there. Not beside a round that is out: this stream would wait for it)
        mine.wait_stream(rounds)


def _last_event(drv: Any) -> Any:
    """Behind everything the rounds' stream has been given so far; True = there is no card."""
    import torch

    if not torch.cuda.is_available():
        return True
    ev, st = torch.cuda.Event(), getattr(drv, "forward_stream", None)
    ev.record(st) if st is not None else ev.record()
    return ev


# ---- the server's ends -----------------------------------------------------------------------------------------------------------------------------------
_HERE: Dict[str, Any] = {"cards": None, "off": "", "asks": None}


def due() -> bool:
    """One look at a field, at every boundary; True once at the first, and once when every card has said what it is."""
    c, asks = _HERE["cards"], _HERE.get("asks")
    return c.due() if c is not None else not _HERE["off"] and (asks is None or asks.over)


def tick() -> None:
    c = _HERE["cards"] or attach()
    if c is not None:
        c.tick()


def pipeline_rests() -> bool:
    c = _HERE["cards"]
    return c is not None and c.pipeline_rests()


def state_path(directory: str) -> str:
    return os.path.join(directory, "formhp-cards.state")


def asks_path(directory: str) -> str:
    return os.path.join(directory, "formhp-cards")


#: a card's name on the outside: what every model of its kind bears in front and behind is left out
_PLAIN = ("NVIDIA ", "GeForce ", "Tesla ")


def names_of(models: Mapping[int, str]) -> Dict[int, str]:
    """{rank: "RTX 3080 a"}: cards of one model by letters, in the order of their ranks."""
    short = {}
    for r, m in models.items():
        for p in _PLAIN:
            m = m.replace(p, "")
        short[r] = m.split("-")[0].strip() or f"card {r}"
    same = {n: [r for r in sorted(short) if short[r] == n] for n in short.values()}
    return {r: n if len(same[n]) == 1 else f"{n} {chr(ord('a') + same[n].index(r))}" for r, n in short.items()}


def memory_of(device: Any) -> Dict[str, Any]:
    """A card about itself; no kernel, nothing waits."""
    import torch

    free, total = torch.cuda.mem_get_info(device)
    p = torch.cuda.get_device_properties(device)
    return {"free": int(free), "total": int(total), "model": str(p.name), "uuid": "GPU-" + str(getattr(p, "uuid", "")) if getattr(p, "uuid", "") else ""}


def has_memory(paths: Any) -> bool:
    """A partner card about itself: does it hold the memory of its experts, or any of it?"""
    from flliper.srt.layers.moe.formhp_card_leave import _own

    own = _own(paths)
    return not own or any(not b.out or bool(getattr(b, "have", ()) or getattr(b, "handles", ())) for _what, b, _parts in own)


def card_orders(paths: Callable[[], Any], stock_of: Callable[[], Any], memory: Callable[[], Dict[str, Any]]) -> Tuple[Dict[str, Callable[..., Any]], Dict[str, Callable[..., Any]]]:
    """What a partner card's process does of a change: beside its rounds, and between them (what waits for an empty card)."""
    from flliper.srt.layers.moe import formhp_card_leave as CL

    def about() -> Dict[str, Any]:
        try:
            has = has_memory(paths())
        except RuntimeError:                                 # (no ways to the others: this one never gives anything back)
            has = True
        return dict(memory(), has=has)

    def stock_bytes() -> int:
        s = stock_of()
        return 0 if s is None else int(s.nbytes)

    def stock(on: bool) -> Any:
        s = stock_of()
        return 0 if s is None else s.stands(bool(on))

    return ({"card_memory": about, "stock_bytes": stock_bytes},
            {"there": lambda: True, "stock": stock, "unbind": lambda seat: CL.unbinding(paths(), int(seat)), "rebind": lambda seat, offer: CL.rebinding(paths(), int(seat), offer), "give_back": lambda said: CL.give_back(paths(), said),
             "take_again": lambda: CL.take_again(paths()), "settled": lambda: CL.settled(paths()), "joined": lambda seat: CL.joined(paths(), int(seat))})


def at_card(device: Any) -> None:
    """A partner card's process, once it stands by for orders (``formhp_card_orders.serve``)."""
    from flliper.srt import formhp_card_orders as CO
    from flliper.srt.layers.moe import formhp_card_out as OUT_

    if CO.HERE.get("hands") is None:
        return
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP
    from flliper.srt.layers.moe import formhp_card_leave as CL
    from flliper.srt.layers.moe import formhp_lent_stage as LS

    def paths() -> Any:
        p = BP.card_paths(LS.HERE.get("data"))
        if p is None:
            raise RuntimeError("this card has no ways to the others")
        return p

    def stock_of() -> Any:
        from flliper.srt import formhp_pd_room as R

        return getattr(R._HERE["card"], "stock", None)

    CL.HERE["paths"] = lambda: BP.card_paths(LS.HERE.get("data"))                           # (how much its driver has to keep room for: formhp_later_rows.hold)
    CO.add(*card_orders(paths, stock_of, lambda: memory_of(device)))
    if (CO.due, CO.turn) not in OUT_.ERRANDS:
        OUT_.ERRANDS.append((CO.due, CO.turn))


class Asks:
    """Every partner card is asked what it is, on a thread of its own, until each has answered: at the start one may still have something to do, and the rounds do not wait for that. ``told(why)`` = somebody has not answered yet;
    ``then()`` = all have (:attr:`about`)."""

    def __init__(self, orders: Any, ranks: Sequence[int], told: Callable[[str], None], then: Callable[[], None]):
        self.orders, self.ranks, self.told, self.then = orders, list(ranks), told, then
        self.about: Dict[int, Any] = {}
        self.over = self.stop = False

    def run(self) -> None:
        said = ""
        while not self.stop:
            got = self.orders.all([r for r in self.ranks if r not in self.about], "card_memory", ASK_S)
            self.about.update({r: a["got"] for r, a in got.items() if a["ok"]})
            why = "; ".join(f"card {r}: {a['why']}" for r, a in sorted(got.items()) if not a["ok"])
            if not why:
                self.over = True
                self.then()
                return
            if why != said:
                logger.warning("%s no card can leave this server yet, asked again every %.0f s: %s", MARK, ASK_AGAIN_S, why)
            said = why
            self.told(f"not yet, a card has not said what it is: {why}")
            time.sleep(ASK_AGAIN_S)


def _say_none(why: str) -> None:
    """To the outside, in the place of the cards' state."""
    from flliper.srt import formhp_card_orders as CO

    try:
        CO._write(state_path(CO.directory()), {"why": why, "t": time.time()})
    except OSError as exc:
        logger.warning("%s its state is not written: %s: %s", MARK, type(exc).__name__, exc)


def attach() -> Optional[Cards]:
    """The host, on the scheduler's thread, once its loop runs: everything is there by then. None = no card of this server can leave, or not yet; why is said, in the log and to the outside."""
    if _HERE["cards"] is not None or _HERE["off"]:
        return _HERE["cards"]
    try:
        asks = _HERE.get("asks")
        if asks is None:
            asks = _HERE["asks"] = _asked()
            threading.Thread(target=asks.run, name="formhp-cards-ask", daemon=True).start()
        elif asks.over:
            _HERE["cards"] = _made(asks)
    except Exception as exc:  # noqa: BLE001 -- the server is what it is without this
        _HERE["off"] = f"{type(exc).__name__}: {exc}"
        logger.warning("%s no card can leave this server: %s", MARK, _HERE["off"])
        _say_none(f"no card can leave this server: {_HERE['off']}")
    return _HERE["cards"]


def who_can(cards: Cards) -> str:
    """For the log at the start. The last words are what is looked for before a card is asked for."""
    return "; ".join(f"{c.name} cannot leave: {why}" for c in cards.cards.values() if c.rank for why in [cards._why_not(c)] if why) or "each partner can leave"


def _asked() -> Asks:
    """What has to be there for a card to leave; raises where it is not, and will not be."""
    from flliper.srt import formhp_card_orders as CO
    from flliper.srt import formhp_peerwake as PW
    from flliper.srt.layers.moe import formhp_cascade_wake as CW
    from flliper.srt.layers.moe import formhp_peer_cold as PC
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    here, share, drv = CO.directory(), PC.SHARE["share"], SC._INSTALLED
    CO.Orders({0: asks_path(here)}).close()                  # (what an earlier server was asked is nobody's, and what it said; in front of this one's first word, behind which somebody may ask it)
    if share is None or not share.layout.get("later"):
        raise RuntimeError("its experts' file in RAM has no room for a card's experts (FORMHP-LATER-ROWS)")
    if drv is None or getattr(drv, "_bufswap", None) is None:
        raise RuntimeError("no exchange of experts between its cards and the RAM")
    if getattr(getattr(drv.mailbox, "bar", None), "paths", None) is None:
        raise RuntimeError("its cards have no ways to each other")
    partners = sorted(int(p) for p in drv.control.ex.geometry.peers)
    CO.move_in(here, CO.server_of(share.layout))
    orders = CO.Orders({r: CO.path_of(here, CO.server_of(share.layout), r) for r in partners}, wake=PW.ring_ctrl)
    return Asks(orders, partners, _say_none, lambda: CW.notify("cards"))


def _driver_takes() -> Tuple[int, int]:
    """Bytes the first card's driver registers beside what it has: that are planned with, and at the most, as far as it has shown (``formhp_registered``)."""
    from flliper.srt import formhp_registered as reg
    from flliper.srt.formhp_pd_room import _driver_free

    return _driver_free(), int(reg.limit()) - sum(reg.look().values())


def _made(asks: Asks) -> Cards:
    import torch

    from flliper.srt import formhp_card_orders as CO
    from flliper.srt import formhp_partner_lend as PL
    from flliper.srt.formhp_placement import peer_tier
    from flliper.srt.layers.moe import formhp_card_empty as CE
    from flliper.srt.layers.moe import formhp_card_leave as CL
    from flliper.srt.layers.moe import formhp_card_out as OUT_
    from flliper.srt.layers.moe import formhp_cascade_wake as CW
    from flliper.srt.layers.moe import formhp_later_rows as LR
    from flliper.srt.layers.moe import formhp_peer_cold as PC
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    share, drv, orders = PC.SHARE["share"], SC._INSTALLED, asks.orders
    rt, paths, here = drv.host, drv.mailbox.bar.paths, CO.directory()
    gone = getattr(getattr(getattr(rt, "graph", None), "backend", None), "gone", None)
    mine = torch.cuda.current_device()
    about = {0: memory_of(torch.device("cuda", mine)), **asks.about}
    names, cards = names_of({r: a["model"] for r, a in about.items()}), []
    for r in sorted(about):
        cards.append(Card(r, names[r], about[r]["model"], about[r]["uuid"], tier=peer_tier(r - 1) if r else 0))
        cards[-1].total, cards[-1].used = about[r]["total"], about[r]["total"] - about[r]["free"]
    if drv.pinned_cpu_rows is None:
        drv.pinned_cpu_rows = {}
    box: Dict[str, Any] = {}
    exchanges = list({id(x): x for x in (drv.control.ex, rt.exchange)}.values())
    seats = OUT_.HostSeats(drv.control, drv.live_map, gone.set if gone is not None else None, tier_of_seat=peer_tier, exchanges=exchanges, busy=lambda seat: box["cards"].busy(seat),
                           behind=lambda: behind_the_rounds(drv))
    later = LR.LaterRows(share, drv.store.cpu, drv.pinned_cpu_rows)
    drv.cpu_rows_passing = later.passing
    work = Work(drv=drv, seats=seats, later=later, orders=orders, paths=paths, leave=CL, rows=LR, empty=CE.CardEmpty, lend=PL.installed,
                cold=lambda: getattr(rt, "peer_cold", None), wake=lambda: CW.notify("cards"), enter=lambda: torch.cuda.set_device(mine),
                known=_driver_takes, owed=lambda seats: CL.owed(paths, seats, LR.held()), registers=lambda seat: CL.registers(paths, seat))
    CL.HERE["paths"] = paths
    got = box["cards"] = Cards(work, cards, state_path(here))
    _HERE["asked"] = CO.Hands(asks_path(here), {"want": lambda seats: got.want(seats)}).start()
    got.keep_saying()
    logger.info("%s %s; %s", MARK, ", ".join(c.name for c in cards), who_can(got))
    return got
