# SPDX-License-Identifier: Apache-2.0
"""Whether group D still has all its room on the cards when it wakes (the front asks before a change, and has no torch).

While group P is awake gigabytes are free on two cards of the 27B. A program that takes some of them is in nobody's way until the change. Then D's pool has no room any more, both groups are asleep, and
the server ends. What is missing on the way a change can make up for: a piece waits for the other group's next release, or goes over the host's RAM. What is missing at its end nothing can.

So the front asks the driver before anything of a change to D begins: what is free on each card, and what the server's own programs hold there. Both together are what the server has, and they stay the
same whatever its groups take and give back. What it needs with D awake it knows from the changes before, from what its own programs held then. Nobody else's memory is in that figure: a program that took
some of it in the middle of a change, or gave some back, is there once, in what is free now.

Only a card that has less than that lets the change wait. A card that will have little left is said, and is no reason to wait."""
from __future__ import annotations

import dataclasses
from typing import Dict, Iterable, List, Optional, Tuple

#: a card with less than this is about to run out: said, no more
NEAR_OOM = 400 << 20
#: of so many changes the front keeps what its own programs held with group D awake, and it takes so many of them before anything waits: one alone may have been read while D held a cache
KEPT, ENOUGH = 4, 2
#: so often the front looks at the cards while a change waits for room, and so often it says that it still does. A driver that says nothing for so long is waited for no longer
LOOK_S, SAY_S = 2.0, 30.0


def left(free: Dict[int, int], own: Dict[int, int], needs: Iterable[Dict[int, int]]) -> Dict[int, int]:
    """{card: bytes} that will be free there with group D awake, negative where it has no room for everything. ``free``: what the driver would still give; ``own``: what the server's own programs hold;
    ``needs``: what they held with D awake, a reading for each of the last changes. The least of them counts: one that was taken while somebody still emptied a cache says more than is needed."""
    needs = list(needs)
    out: Dict[int, int] = {}
    for card, n in free.items():
        seen = [x[card] for x in needs if card in x]
        if len(seen) >= ENOUGH and card in own:
            out[card] = n + own[card] - min(seen)
    return out


@dataclasses.dataclass
class Waits:
    """A change to group D that has not begun because of :func:`left`: what is missing, in MiB, since when, and when the front looks and says something again. ``mute``: since when the driver says nothing
    of a card that lacked something."""

    lacks: Dict[int, int]
    since: float
    look: float
    say: float
    looks: int = 1
    mute: Optional[float] = None


def on_the_card(who: Iterable[Tuple[int, Optional[int], str]], most: int = 6) -> str:
    """The programs of a card for one line in the log, the largest first."""
    who = list(who)
    said: List[str] = [f"{'?' if n is None else n >> 20} MiB {name} (pid {pid})" for pid, n, name in who[:most]]
    return ", ".join(said) + (f" and {len(who) - most} more" if len(who) > most else "") if said else "the driver names nobody else"
