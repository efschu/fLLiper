# SPDX-License-Identifier: Apache-2.0
"""FORMHP-POOL-TIME: what a prompt's pass pays for memory the driver hands out anew.

WHY. While an answer is written the pass pool goes back to the driver and lent experts live in its room (``formhp_lend_rows._drop_kept_pool``). The first wide pass behind that takes 2 to 3.5 GiB again, and is 0.2 to 0.6 s
longer than the next one; the scheduler's thread sleeps for up to half a second of it, and in the passes behind it not at all. That says when the time goes, not for what: a prompt's first pass differs from the next in more
than its memory.

WHAT. At every window of a pass in the pass pool, where FORMHP-PF-LAYERMEM reads torch's counters anyway: the clock, the processor time of this thread, and what torch holds of the driver. A step is what lies between two
looks, the first one from the pass's beginning, the last one to its end. A pass that took :data:`GREW_MIB` or more waits for the next one; took that one next to nothing, over as many steps and about as many rows, it is the
measure, step by step. One line then:

  ``took`` the steps in which torch took memory, their time in this pass and in the next one; ``others`` the same for all the other steps.

READING IT. The difference in the first pair and next to none in the second: the memory is what costs. A difference in both does not clear it: a card that was held up by the fetching may be waited for a step or two later. And
the steps are held against each other by their number: the ranges of a wide pass may open their windows in another order the next time, so the sum of both pairs is right and the parting of it is nearly so. A pass nobody can be
held against gets its own figures alone.

COST. Two clocks a window, no read of its own, a line for a pass that took memory. Nothing is decided by it and nothing booked. ``FLLIPER_FORMHP_PF_LAYERMEM=0`` stops the looks, and with them this.

Fremdprojekte: PyTorch's ``memory._record_memory_history`` (BSD-3) names every segment, with a time stamp but not how long the driver took, and walks a stack for each."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-POOL-TIME"
MIB = float(1 << 20)
#: a pass that took less than this of the driver is not worth a line
GREW_MIB = 512.0
#: a pass is like another one if its rows are within this part of the other's (a tenth more of them is as long as what is looked for)
SAME_ROWS = 0.02
#: .. and is its measure if it took no more than this part of the memory (the second pass of a prompt fetches some 100 MiB more now and then)
LITTLE = 0.1

#: the clocks (a hook for the tests)
_wall_ns, _cpu_ns = time.perf_counter_ns, time.thread_time_ns


class Pass(NamedTuple):
    """One pass, step by step: ns on the clock, ns of it this thread was not on a processor, bytes torch took of the driver."""

    rows: int
    wall: Tuple[int, ...]
    asleep: Tuple[int, ...]
    took: Tuple[int, ...]


#: the pass under way: its rows, its thread and the looks so far (clock, processor time, bytes held)
_NOW: Dict[str, Any] = {"rows": 0, "thread": 0, "looks": None}
#: the last pass that took memory and has not been held against another one
_WAITS: List[Pass] = []


def begin(rows: int, held: int) -> None:
    """A pass of ``rows`` rows begins in the pass pool; torch holds ``held`` bytes of the driver (0 = not known: nothing is measured)."""
    _NOW.update(rows=int(rows), thread=threading.get_ident(), looks=[(_wall_ns(), _cpu_ns(), int(held))] if int(held) > 0 else None)


def look(held: int) -> None:
    """A window of the pass opens. (Passes outside the pool, and other threads', are nobody's here.)"""
    looks = _NOW["looks"]
    if looks is not None and _NOW["thread"] == threading.get_ident():
        looks.append((_wall_ns(), _cpu_ns(), int(held)))


def end(held: int) -> Optional[str]:
    """The pass is over -> the line, if there is one."""
    looks, _NOW["looks"] = _NOW["looks"], None
    if looks is None or _NOW["thread"] != threading.get_ident() or len(looks) < 2 or int(held) <= 0:
        return None
    looks.append((_wall_ns(), _cpu_ns(), int(held)))
    steps = list(zip(looks, looks[1:]))
    p = Pass(int(_NOW["rows"]), tuple(b[0] - a[0] for a, b in steps), tuple(max(0, (b[0] - a[0]) - (b[1] - a[1])) for a, b in steps), tuple(max(0, b[2] - a[2]) for a, b in steps))
    was = _WAITS.pop() if _WAITS else None
    if sum(p.took) >= GREW_MIB * MIB:
        _WAITS.append(p)
        text = None if was is None else line(was, None)
    else:
        text = None if was is None else line(was, p if like(was, p) else None)
    if text is not None:
        logger.info(text)
    return text


def like(a: Pass, b: Pass) -> bool:
    return len(a.wall) == len(b.wall) and abs(a.rows - b.rows) <= SAME_ROWS * a.rows and sum(b.took) <= LITTLE * sum(a.took)


def _ms(ns: List[int]) -> float:
    return sum(ns) / 1e6


def line(p: Pass, by: Optional[Pass]) -> str:
    """``p`` took memory; ``by`` = the next pass like it, which took next to none (None: there was none)."""
    grew = [t > 0 for t in p.took]
    part = lambda values, which: _ms([v for v, g in zip(values, grew) if g is which])   # noqa: E731
    gib, n = sum(p.took) / 2**30, sum(grew)
    head = f"{MARK} a pass of {p.rows} rows took {1024 * gib:.0f} MiB of the driver in {n} of its {len(grew)} steps"
    if by is None:
        return (f"{head}: these steps {part(p.wall, True):.0f} ms, {part(p.asleep, True):.0f} of it asleep; the others {part(p.wall, False):.0f}, asleep {part(p.asleep, False):.0f} (no pass like it came next: "
                f"nothing to hold it against)")
    d = {g: part(p.wall, g) - part(by.wall, g) for g in (True, False)}
    return (f"{head}; against the next pass, {by.rows} rows, step by step: took={part(p.wall, True):.0f}/{part(by.wall, True):.0f} ms (asleep {part(p.asleep, True):.0f}/{part(by.asleep, True):.0f}) "
            f"others={part(p.wall, False):.0f}/{part(by.wall, False):.0f} ms (asleep {part(p.asleep, False):.0f}/{part(by.asleep, False):.0f}) -> {d[True]:+.0f} ms where it took memory, {d[False]:+.0f} elsewhere, "
            f"{d[True] / gib:.0f} ms a GiB")


def reset_for_tests() -> None:
    _NOW.update(rows=0, thread=0, looks=None)
    _WAITS.clear()
