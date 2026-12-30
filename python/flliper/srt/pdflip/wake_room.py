# SPDX-License-Identifier: Apache-2.0
"""How much of a card a waking group may take at the beginning of its leg beside the pieces of the weights: the stack reservation, taken here, and the whole of the states' tables, whose last slots
group D maps there in any case (:meth:`flliper.srt.pdflip.direct_handover.Pages.plan`).

At the end of a change both processes of a card want the driver for themselves: the one that falls asleep unmaps its last pieces and gives its stack reservation back, the one that wakes maps its pool
and takes its own, and the driver does one after the other. The reservation (:mod:`flliper.srt.pdflip.sleep_lmem`) took 18-40 ms there on one of the 3080s and 2-7 ms where nobody was in the way, and
the whole group waits for the slowest rank. At the beginning nobody is in the way.

Two bounds, and neither has a number of its own. SAFE: the pieces of the weights can go on in whatever order they come and go (:func:`flliper.srt.pdflip.direct_handover.walk`). AT PACE: no piece of the
last change in this direction would have had to wait for room if these bytes had been gone already. Before the first change there is nothing to go by, and the first bound decides alone.

What is taken so stands in the card's book from before it is taken until the leg is over (:func:`hold`, :func:`over`).

The pieces themselves: each is mapped as soon as the card has room for it above what is kept free there (:func:`line`), and waits for the other group's next release where it has not (:class:`Look`).
Before, it waited for 1 GB more than that, a planning figure nobody had measured: 44 to 209 ms of a change on the 5090, where 2 158 MiB were left behind the piece that waited longest."""
from __future__ import annotations

import contextlib
import dataclasses
import logging
import time
from typing import Any, Iterator, Optional

from flliper.srt.environ import envs
from flliper.srt.pdflip import change_switches

logger = logging.getLogger(__name__)

MARK = "PDFLIP-WAKE-ROOM"
#: asked at every change, the switch file first; each rank for itself: nobody else has to do the same
STACK_FIRST = "FLLIPER_PDFLIP_WAKE_STACK_FIRST"
STATES_WHOLE = "FLLIPER_PDFLIP_WAKE_STATES_WHOLE"
RESERVE_LINE = "FLLIPER_PDFLIP_WAKE_RESERVE_LINE"
#: so long a piece leaves the room for a staging that the other group has not taken yet; one that is late is no reason to wait longer than ever
_STAGING_S = 1.0


#: below this a card is about to run out (the near-OOM line)
_NEAR_OOM = 400 << 20


def keep(wu) -> int:
    """What stays free on this card while something is packed or mapped here: the reserve that is set for it (``--user-reserve-mib``), never less than the
    near-OOM line."""
    from flliper.srt.managers.corridor_guard import user_reserve_left_by_card

    card = wu._pdflip_card_uuid()
    return max(_NEAR_OOM, int(user_reserve_left_by_card().get(card) or 0) << 20 if card else 0)


def on(name: str) -> bool:
    return change_switches.on(name, bool(getattr(envs, name).get()))


def on_card(uuid: Optional[str]) -> str:
    """Who holds this card's memory, as far as the driver says it, for a line in the log."""
    from flliper.srt.registry import nvml

    try:
        free, total, who = nvml.processes_on_uuid(str(uuid))
    except Exception as exc:  # noqa: BLE001 -- the line it is for comes all the same
        return f"the driver does not say who ({type(exc).__name__}: {exc})"
    return f"{free >> 20} of {total >> 20} MiB are free; " + (", ".join(f"{'?' if n is None else n >> 20} MiB {name} (pid {pid})" for pid, n, name in who) or "the driver names nobody")


@dataclasses.dataclass
class Tight:
    """The tightest moment of the legs in which this group wakes: ``least`` = the bytes that would have been left over the card's floor when a piece of the weights came and asked for its own,
    negative where it had to wait for them; ``taken`` = what was gone early in the same leg; ``last`` = both together, of the leg before."""

    epoch: Optional[str] = None
    least: Optional[int] = None
    taken: int = 0
    last: Optional[int] = None

    def begin(self, epoch: Any) -> "Tight":
        epoch = str(epoch)
        if epoch != self.epoch:
            if self.least is not None:
                self.last = self.least + self.taken
            self.epoch, self.least, self.taken = epoch, None, 0
        return self

    def saw(self, left: int) -> None:
        self.least = int(left) if self.least is None else min(self.least, int(left))


def _tight(wu, epoch: Any) -> Tight:
    return vars(wu.scheduler).setdefault("_wake_tight", Tight()).begin(epoch)


def spare(wu, epoch: Any, walk: int, first: int = 0, back: int = 0) -> int:
    """The bytes this leg may take now beside the weights and ``first``, which goes in any case. ``walk``: what the weights need at most; ``back``: what somebody else on this card gives back whatever
    happens."""
    free, floor = wu._pdflip_free_bytes(), max(keep(wu), int(wu._pdflip_corridor_floor_bytes() or 0))       # whoever takes it asks for both: the weights the one, the places the other
    if free is None:
        return 0
    t = _tight(wu, epoch)
    bounds = [int(free) - floor, int(free) + int(back) - floor - int(walk)] + ([] if t.last is None else [t.last - t.taken])
    return max(0, min(bounds) - int(first))


def took(wu, epoch: Any, nbytes: int) -> None:
    _tight(wu, epoch).taken += int(nbytes)


def hold(wu, epoch: Any, name: str, nbytes: int):
    """These bytes in the book of this card, for this change (:meth:`VramCredit.hold`), before they are taken; None where nobody keeps one."""
    credit, epoch = wu._pdflip_credit_reader(epoch)
    if credit is None:
        return None
    try:
        return credit.hold(f"{name}:{wu._pdflip_group_name()}", nbytes, epoch=epoch)
    except OSError as exc:                       # as the weights' own legs without it: they go by the card's free bytes
        logger.warning("%s %d MiB for %s are not in the card's book: %s", MARK, int(nbytes) >> 20, name, exc)
        return None


def until_over(wu, booked) -> None:
    """The bytes are taken: the post stands until the leg is over."""
    if booked is not None:
        booked.live()
        vars(wu.scheduler).setdefault("_wake_posts", []).append(booked)


@contextlib.contextmanager
def lent(wu, epoch: Any, name: str, nbytes: int, device: Any) -> Iterator[Any]:
    """So many bytes of this card for a moment, as a tensor of bytes: in the card's book before they are taken, and with the driver again as soon as this is over."""
    from flliper.srt.pdflip.direct_handover import tensor_at

    ops, booked, at = wu._pdflip_xchg_device_ops(), hold(wu, epoch, name, nbytes), None
    try:
        at = int(ops.raw_malloc(int(device.index or 0), int(nbytes)))
        if booked is not None:
            booked.live()
        yield tensor_at(at, nbytes, device)
    finally:
        try:
            if at is not None:
                ops.raw_free(at)
        finally:
            if booked is not None:
                booked()


def over(wu) -> None:
    """The waking leg is over: what it had taken early is the group's own like all the rest."""
    for booked in vars(wu.scheduler).pop("_wake_posts", ()) if wu.scheduler is not None else ():
        booked()


def line(wu) -> Optional[int]:
    """The bytes a piece of the weights, or a staging of one, leaves free on this card: the reserve that is set for it, never less than the near-OOM line. None: switched off, the corridor's floor."""
    return keep(wu) if on(RESERVE_LINE) else None


class Look:
    """The waking group's question for one piece: is there room for it now? (:meth:`flliper.srt.managers.pdflip_memory_saver.VramCredit.take`, asked by ``VramCredit.wait_for`` at the door and on
    every pass.) ``staging``: what the other group may still take on this card for the pieces that stay on it."""

    def __init__(self, wu, credit, tag: str, need: int, epoch: Any, keep_bytes: int, staging: int):
        self.wu, self.credit, self.tag, self.need, self.epoch, self.keep, self.staging = wu, credit, str(tag), int(need), epoch, int(keep_bytes), int(staging)
        self.t0, self.booked, self.looks = time.perf_counter(), None, 0

    def __call__(self):
        waited = time.perf_counter() - self.t0
        self.looks += 1
        self.booked, seen = self.credit.take(self.tag, self.need, epoch=self.epoch, keep=self.keep, staging=self.staging if waited < _STAGING_S else 0, free_reader=self.wu._pdflip_free_bytes)
        if self.booked is None:
            return None
        return {**seen, "waited_s": waited if self.looks > 1 else 0.0, "allocatable_est_bytes": seen["free_bytes"] - self.keep, "corridor_floor_bytes": self.keep,
                "reason": f"the card has room for it above the {self.keep >> 20} MiB that stay free, {seen['hidden_bytes'] >> 20} MiB booked and not taken yet left alone"}


def mapped(wu, credit, epoch: Any, where: str, booked) -> None:
    """A piece is mapped: from here on the card's own reading lacks it, and its post goes. The card is read behind it (:func:`least`)."""
    if booked is not None:
        booked()
    saw(wu, credit, epoch, where)


def saw(wu, credit, epoch: Any, where: str) -> None:
    if credit is not None and hasattr(credit, "saw") and epoch is not None:
        try:
            credit.saw(wu._pdflip_free_bytes(), where, epoch=epoch)
        except OSError as exc:                   # a figure for the log, never a gate
            logger.info("%s not noted behind %s: %s", MARK, where, exc)


def least(wu, credit, epoch: Any) -> None:
    """The fewest free bytes of this card in the change, read behind every piece: what the line above has to be measured by."""
    if credit is None or not hasattr(credit, "saw"):
        return
    try:
        state = credit.read()
    except OSError as exc:
        logger.info("%s the fewest free bytes cannot be read: %s", MARK, exc)
        return
    got = state.get("least") if str(state.get("epoch")) == str(epoch) else None
    if got:
        logger.info("%s LEAST card=%s group=%s epoch=%s: %d MiB free behind %s, %d MiB booked and not taken then; %d MiB are to stay free%s", MARK, wu._pdflip_card_uuid(), wu._pdflip_group_name(),
                    epoch, int(got[0]) >> 20, got[2], int(got[1]) >> 20, keep(wu) >> 20, "" if on(RESERVE_LINE) else " (switched off: a piece waits for the corridor's floor)")


def asked(wu, epoch: Any, free: Optional[int], need: int, floor: Optional[int]) -> None:
    """A piece of the weights comes for its ``need`` bytes, and the card has ``free``."""
    if wu.scheduler is not None and free is not None:
        _tight(wu, epoch).saw(int(free) - int(need) - int(floor or 0))


def stack(wu, epoch: Any, room: int) -> int:
    """The stack reservation that was given back when the group fell asleep, now, if it fits into ``room``; -> its bytes. Before anything is under way on this card: the driver waits for that first."""
    from flliper.srt.pdflip.sleep_lmem import lmem_mib, wake_target
    from flliper.srt.utils.lmem_census import census_max

    park = getattr(wu, "_pdflip_lmem_park", None)
    if park is None or park.refused or not on(STACK_FIRST):
        return 0
    target = wake_target(park, booked_stack_bytes=census_max()[0] or None)[0]                    # what it is raised to, which may be more than what was given back
    need = int(lmem_mib(stack_bytes=int(target) - int(park.parked_stack_bytes), threads=int(park.threads)) * 2 ** 20)
    if need > int(room):
        logger.info("%s the stack reservation comes at the end of the leg: %d MiB, and %d MiB are to spare now", MARK, need >> 20, int(room) >> 20)
        return 0
    booked = hold(wu, epoch, "stack", need)
    wu._pdflip_restore_lmem_at_wake()
    until_over(wu, booked)
    took(wu, epoch, need)
    return need
