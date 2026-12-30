# SPDX-License-Identifier: Apache-2.0
"""What came to a rank of group D out of the host's RAM although it lay on a card when the change began, told to the guard of the ways between the cards
(:func:`flliper.srt.formhp_way_guard.change`) at every change, with 0 too. The guard's own line comes when its verdict changes, the one here every time.

The weights are through when the leg is. The K/V rows and states of the conversations that went on come when each is asked for, so theirs is said when the last
one was, or when the phase is over. What lay on no card any more comes from the arena by right and is not counted; the front leaves it out."""
from __future__ import annotations

import logging
import threading
from typing import Callable, Dict, Optional, Sequence

import torch

logger = logging.getLogger(__name__)


class Tally:
    """The bytes of one kind: those the card had room for, and those it had not."""

    def __init__(self):
        self.had_room = self.was_full = 0

    def add(self, nbytes: int, room: int) -> None:
        if int(room) >= int(nbytes):
            self.had_room += int(nbytes)
        else:
            self.was_full += int(nbytes)

    def say(self, what: str, rank: int) -> None:
        from flliper.srt import formhp_way_guard

        logger.info("PDFLIP-DIRECT rank %d: %s over the host's RAM in this change: %d bytes, %d of them on a full card", rank, what, self.had_room + self.was_full, self.was_full)
        try:
            n = self.had_room or self.was_full
            formhp_way_guard.change(what, n, n if self.had_room else 0, rank)
        except Exception:  # noqa: BLE001 -- a count never ends a change
            logger.exception("PDFLIP-DIRECT rank %d: what came over RAM (%s) could not be told", rank, what)


class Count:
    """One change on one rank of D. ``went_on``: the conversations that lay on group P's cards; ``no_room``: those of them that did not fit on a card."""

    def __init__(self, rank: int, went_on: Sequence[str], no_room: Sequence[str], row_bytes: int, state_bytes: int,
                 owned_rows: Callable[[torch.Tensor], tuple]):
        self.rank, self.open, self.no_room = int(rank), set(went_on), set(no_room)
        self.row_bytes, self.state_bytes, self.owned_rows = int(row_bytes), int(state_bytes), owned_rows
        self.of: Dict[str, Optional[Tally]] = {k: Tally() for k in ("weights", "kv", "states")}
        self.lock = threading.Lock()
        if not self.open:
            self.over()

    def by(self, req, node) -> str:
        """What the conversation that request ``req`` goes on with is called here; its prefix ends on ``node``."""
        return str(req.rid)

    def add(self, what: str, nbytes: int, room: int) -> None:
        with self.lock:
            if self.of[what] is not None:
                self.of[what].add(nbytes, room)

    def _say(self, *kinds: str) -> None:
        for what in kinds:
            with self.lock:
                tally, self.of[what] = self.of[what], None
            if tally is not None:
                tally.say(what, self.rank)

    def weights_over(self) -> None:
        self._say("weights")

    def asked(self, rid: str, from_arena: Optional[torch.Tensor], states: int) -> None:
        """Conversation ``rid`` has its rows: ``from_arena`` = those that were read from there with ``states`` states, None where they lay on the card."""
        if str(rid) not in self.open:
            return
        self.open.discard(str(rid))
        if from_arena is not None:
            for what, n in (("kv", int(self.owned_rows(from_arena)[1].numel()) * self.row_bytes), ("states", int(states) * self.state_bytes)):
                self.add(what, n, 0 if str(rid) in self.no_room else n)
        if not self.open:
            self.over()

    def over(self) -> None:
        """Nobody asks any more."""
        self.open.clear()
        self._say("kv", "states")
