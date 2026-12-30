# SPDX-License-Identifier: Apache-2.0
"""ds41-1228 FORMHP-HEAT-AHEAD: between two windows of a short prompt pass the 5090 brings the experts of host RAM the next layer will most likely ask for.

WHY. What such a window takes is what the CPU and the cards read out of host RAM together: about a hundred experts of 11.1 MB in 43 ms (DeepSeek-V4.1, 1 082 rows), whoever brings how many. Behind it come attention and
the next layer's routing, and until the next split is known nobody knows what to read: 7 ms of 50 in which the RAM stands idle.

WHAT. When the last part of a window is in, the 5090 sends for the experts of the next layer that are asked for most, one group of its ring (FORMHP-ROUTED-RING, which has one more for it: that is all the memory this
takes, and the price of the pass has it), in a pass of many rows two (:func:`groups`). The next window's split leaves the ones that are asked for to this card, at no price for the link
(``GpuStreamColdWave.ca_rows_here``), and its first waves are there already.

WHICH. By the heat, the exchange's own count of what every layer asks for, with what this prompt has shown in the layer before (``HybridColdSet.likely``). None that a card holds, none that no process registered (such a
copy holds the thread), none expected less than once.

HOW MANY (:class:`Ahead`). An expert nobody asks for costs nothing as long as its bytes are through before the next split: nothing waits for the RAM or for the link then, and it lies in a group no other needs. So

  * as many go as are through by then: one more after every window in which they were, a quarter less after one in which they were not. At most the last of them holds up the window's own first wave;
  * and fewer, the fewer of the last ones were asked for: half of them or more, all of that; one in ten or less, one alone, which goes on asking. On a subject the heat knows nothing of the number falls by itself within a
    few layers.

One line a pass (FORMHP-ROUTED-RING): ``ahead=sent:..,used:..,late:..`` = how many went, how many of them the next window computed, in how many windows they were not through in time.

``FLLIPER_FORMHP_HEAT_AHEAD=0`` (also in the switch file, read at a pass's first window) = nothing goes ahead, as before. With ``FLLIPER_FORMHP_PF_LEVEL=0`` nothing does either, and the ring has no group for it.

Third-party projects: the idea is Basalt's ``copy_ahead`` (``src/prefill/prefill.cpp``, MIT), in this repo FORMHP-COPYAHEAD, which asks the next layer's router with this layer's rows, copies at the START of a window, in front of
its own experts, and is off in a pass whose sides end together for that reason (:func:`formhp_pflevel.ahead_on`). ProMoE and HybriMoE (papers) order such copies by an expert's expected use, too; no code taken over."""

from __future__ import annotations

import os
from typing import Dict

ENV = "FLLIPER_FORMHP_HEAT_AHEAD"
#: ds41-1229: rows of a window from which on two groups are there for it, and the switch (default ON, also in the switch file, read at a pass's first window; 0 = one). Three starts of DeepSeek-V4.1: of 100 experts that went,
#: 62 were asked for in passes of 1 000 to 2 000 rows, 70 up to 4 000, 36 below; and in 1 896 windows of those passes one group, 14 of them, was late once. The memory is a pass's own, out of the rows that go back in front
#: of it; a decode has them all again. (1 025: where a class of widths begins, by which passes are priced: formhp_chunk_fit.TOOK_EDGES)
TWICE_ENV, TWICE_FROM = "FLLIPER_FORMHP_HEAT_AHEAD_TWICE", 1025
#: how many go in the first window, and the share of them the windows are taken to ask for until one has said so
FIRST, START = 6, 0.6
#: from this share on all of them go, down to that one alone
ALL_AT, ONE_AT = 0.5, 0.1
#: how much of the share the last window says
LAST = 0.4


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def groups(T: int) -> int:
    """The groups of the ring for what goes ahead of a window of ``T`` rows."""
    if not on():
        return 0
    return 2 if int(T) >= TWICE_FROM and str(os.environ.get(TWICE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off") else 1


class Ahead:
    """How many experts go ahead of the next window (module doc, HOW MANY). It outlives the pass: the next one begins with what the last one has learned."""

    def __init__(self) -> None:
        self.fit, self.used = float(FIRST), START
        self.count: Dict[str, int] = dict.fromkeys(("sent", "used", "late", "windows"), 0)

    def many(self, most: int) -> int:
        """At most ``most``, at least one."""
        share = min(1.0, max(0.0, (self.used - ONE_AT) / (ALL_AT - ONE_AT)))
        return max(1, min(int(most), int(round(share * min(self.fit, float(most)))))) if most > 0 else 0

    def note(self, sent: int, used: int, through: bool, most: int) -> None:
        """The next window's split is known: ``used`` of the ``sent`` experts are computed by it, ``through`` = their bytes were all there."""
        if sent <= 0:
            return
        self.used += LAST * (float(used) / float(sent) - self.used)
        if not through:
            self.fit = max(1.0, 0.75 * min(self.fit, float(sent)))
        elif sent >= int(self.fit):                             # (fewer than would fit say nothing about one more)
            self.fit = min(float(most), self.fit + 1.0)
        for k, v in (("sent", sent), ("used", used), ("late", int(not through)), ("windows", 1)):
            self.count[k] += int(v)

    def take(self) -> str:
        """The pass's figures as one word of its line ("" = nothing went ahead); counts from zero again."""
        c, self.count = self.count, dict.fromkeys(self.count, 0)
        return f"ahead=sent:{c['sent']},used:{c['used']},late:{c['late']}/{c['windows']},fit:{self.fit:.0f},share:{self.used:.2f}" if c["windows"] else ""
