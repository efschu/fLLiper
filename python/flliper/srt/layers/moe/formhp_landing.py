# SPDX-License-Identifier: Apache-2.0
"""FORMHP-LANDING: page-locked memory all processes map, 32 experts long. An expert that a card cannot copy out of the host's RAM by itself (no process registered his row) or that nobody can read where he is (on a V100)
comes through it: a thread, or the card that has him, writes him there, and the card that wants him copies him from there like any registered row.

One block a process, made by whoever needs it first (:data:`HERE`), and one way's at a time (:meth:`Landing.begin`)."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import resource
import threading
import time
from typing import Any, Callable, Dict, List, Sequence

logger = logging.getLogger(__name__)
MARK = "FORMHP-LANDING"
#: experts it holds; seconds whoever has it next waits for those who still write for the one before (they take some ms)
SLOTS, QUIET_S = 32, 2.0
#: this process's block, once somebody has made it, and the lock it is made under
HERE: Dict[str, Any] = {"landing": None}
LOCK = threading.Lock()


def landing_path(lanes_path: str) -> str:
    return str(lanes_path) + "-pd"


def moved(to: int, at: int, n: int) -> int:
    """Copied by this thread -> pages it had to read back from the swap device for it."""
    was = resource.getrusage(resource.RUSAGE_THREAD).ru_majflt
    ctypes.memmove(to, at, n)
    return resource.getrusage(resource.RUSAGE_THREAD).ru_majflt - was


class Sent:
    """An expert on its way into a landing place. Called, it waits until he is there (-> pages that came back from the swap device), or raises. ``writes()`` = may somebody still write into the place;
    ``drop()`` = nobody wants him any more."""

    def __init__(self, there: Callable[[], Any], writes: Callable[[], bool], drop: Callable[[], None] = lambda: None):
        self.there, self.writes, self.drop = there, writes, drop

    def __call__(self) -> Any:
        return self.there()


class Landing:
    """Page-locked memory all processes map, a few experts long. Every expert that needs it gets the next place in turn; a place is free again when its copy to the card is through.

    WHOSE A PLACE IS. A piece that is given up in the middle leaves threads and cards behind that still write into places for it, and a new piece may begin the next moment (one a partner card has failed begins again at
    once). Bytes that come late would stand for another expert there, and nothing would say so. So whoever has the block next, a piece or another way of a prompt, begins with :meth:`begin`: it waits until nobody writes into
    a place or copies out of one. Somebody who does not come back within :data:`QUIET_S` keeps his place, for as long as he may still write into it: the others do with the rest (:attr:`places`)."""

    def __init__(self, path: str, per: int, slots: int = SLOTS, block: Any = None):
        if block is None:
            from flliper.srt.layers.moe.formhp_formstore import PinnedBlock

            try:
                block = PinnedBlock(slots * per, shm_path=path or None)
            except FileExistsError as exc:                   # (nobody deletes it, nobody makes a second one under the name: a card that has the first writes there, and this one would read the second)
                raise RuntimeError(f"{MARK} ERROR: a landing memory stands under {path} already, and it is not this one's") from exc
        self.block, self.path, self.per = block, path, int(per)
        self.ptr = int(block.t.data_ptr())
        self._books(int(slots), range(int(slots)))

    def _books(self, slots: int, mine: Sequence[int]) -> None:
        """``mine`` = those of the places that are this one's to give."""
        self.slots, self.mine = slots, list(mine)
        self.coming: List[Any] = []
        self.asked = self.taken = self.swapped = 0
        #: of every expert sent for: how to wait for him
        self.filled: List[Callable[[], Any]] = []
        #: the event behind the last copy out of a place; whom a place was last asked for (he may stand there still)
        self.busy: List[Any] = [None] * self.slots
        self.stood: List[Any] = [None] * self.slots
        #: the places in use, and the others: place -> who may still write there
        self.places, self.kept = list(self.mine), {}
        self.begin(())

    def begin(self, coming: Sequence[Any]) -> None:
        self._quiet()
        self.coming, self.asked, self.taken, self.swapped = list(coming), 0, 0, 0
        self.filled, self.busy = [], [None] * self.slots
        if self.coming and not self.places:
            raise RuntimeError(f"{MARK}: somebody still writes into every one of the {self.slots} landing places")

    def _quiet(self) -> None:
        """Behind this nobody copies out of a place, and nobody writes into one but those of :attr:`kept`."""
        touch: Dict[int, List[Callable[[], bool]]] = {}
        for i in range(self.taken, self.asked):              # (sent for and never taken)
            one = self.filled[i]
            if isinstance(one, Sent):
                one.drop()
                touch.setdefault(self.places[i % len(self.places)], []).append(one.writes)
            else:                                            # (nobody can ask whether he still writes: he is waited for as ever)
                with contextlib.suppress(Exception):
                    one()
        for ev in self.busy:                                 # (the card comes to their end by itself)
            if ev is not None:
                ev.synchronize()
        t0 = time.monotonic()
        while True:
            touch = {p: left for p, some in touch.items() if (left := [f for f in some if f()])}
            if not touch or time.monotonic() - t0 > QUIET_S:
                break
            time.sleep(5e-5)
        if touch:
            logger.warning("%s landing places %s of %d are left out: somebody still writes there for a piece that was given up, after %.1f s", MARK, sorted(touch), self.slots, QUIET_S)
        kept = {p: left for p, some in self.kept.items() if (left := [f for f in some if f()])}                   # (waited for once; from then on only asked)
        for p, some in touch.items():
            kept.setdefault(p, []).extend(some)
        self.kept, self.places = kept, [p for p in self.mine if p not in kept]

    def ask(self, send: Callable[[Any, int], Callable[[], Any]], now: int = 0) -> None:
        """Have as many sent as there are free places: ``send(coming, place)`` -> :class:`Sent`. A place whose copy is still under way is waited for only if one of the next ``now`` needs it (else the copies of one
        wave would stand between the next wave's and the card's queue)."""
        while self.asked < len(self.coming) and self.asked < self.taken + len(self.places):
            place = self.places[self.asked % len(self.places)]
            if self.busy[place] is not None:
                if self.asked >= self.taken + now and not self.busy[place].query():
                    return
                self.busy[place].synchronize()
                self.busy[place] = None
            self.filled.append(send(self.coming[self.asked], place))
            self.stood[place] = self.coming[self.asked]
            self.asked += 1

    def take(self, one: Any) -> int:
        """The place ``one`` stands in, once it does. In the order of ``coming``."""
        i = self.taken
        if i >= self.asked or self.coming[i] is not one:
            raise RuntimeError(f"{MARK}: experts are taken in another order than they were sent for")
        self.swapped += int(self.filled[i]() or 0)
        self.taken = i + 1
        return self.places[i % len(self.places)]
