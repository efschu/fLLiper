# SPDX-License-Identifier: Apache-2.0
"""A call into the driver that takes much longer than it ought to, and what went on beside it.

In a change between the phases two processes work on every card at once: one maps and opens, the other unmaps and frees, and the driver does one after the other. A call that is
1 ms as a rule then takes 130, and the log of the change shows only that nothing happened in between. Such a call says so here: how long, how much of it the thread was
computing (next to nothing: it waited, for the driver or for the interpreter), from when to when on the clock both processes share, and which other calls this process had under
way in that time. The process on the other side writes the same line for its own, so the two side by side name what stood in the way.

Nothing is printed for a call that is not slow, and nothing here touches a device."""
from __future__ import annotations

import contextlib
import itertools
import logging
import threading
import time
from typing import Dict, Iterator, List, Tuple

logger = logging.getLogger(__name__)

MARK = "PDFLIP-DRIVER-SLOW"
#: ms from which on a call is one to look at: mapping the largest piece of the weights takes 18, unmapping one 50 at most
SLOW_MS = 60.0
_LOCK = threading.Lock()
_NEXT = itertools.count()
_OPEN: Dict[int, Tuple[str, float]] = {}
#: (what, from, to) of the calls that ended last, for one that began before them and is still under way
_OVER: List[Tuple[str, float, float]] = []


@contextlib.contextmanager
def call(what: str) -> Iterator[None]:
    me, t0, cpu = next(_NEXT), time.perf_counter(), time.thread_time()
    with _LOCK:
        _OPEN[me] = (what, t0)
    try:
        yield
    finally:
        now = time.perf_counter()
        with _LOCK:
            _OPEN.pop(me, None)
            beside = [f"{w} {(min(b, now) - max(a, t0)) * 1e3:.0f} ms" for w, a, b in (*_OVER, *((w, a, now) for w, a in _OPEN.values())) if min(b, now) - max(a, t0) > 1e-3]
            _OVER.append((what, t0, now))
            del _OVER[:-32]
        ms = (now - t0) * 1e3
        if ms >= SLOW_MS:
            end = time.time()
            logger.warning("%s %s: %.0f ms, %.0f of them computing, t0=%.3f t=%.3f; beside it in this process: %s", MARK, what, ms, (time.thread_time() - cpu) * 1e3, end - ms / 1e3, end,
                           ", ".join(beside) or "nothing")
