# SPDX-License-Identifier: Apache-2.0
"""Time limits for tests that hold a cost, on a machine that does other things as well.

A limit in milliseconds was measured on one machine with nothing beside it. On a slower one, or with every core taken, the same code is over it and nothing is wrong. ``pace()`` runs a loop of plain Python and says how many times
longer it takes here and now; the limit is multiplied by it. Something that became three times dearer is still seen."""
from __future__ import annotations

import statistics
import time

#: the loop on the machine the limits were measured on (a desktop processor of 2025, idle)
REFERENCE_S = 6.3e-3


def _loop() -> float:
    t, x = time.perf_counter(), 0
    for i in range(200_000):
        x += i & 7
    return time.perf_counter() - t


def pace(runs: int = 7) -> float:
    """How many times slower this machine runs plain Python at the moment; never below 1. The middle of ``runs``: one that was interrupted does not decide."""
    return max(1.0, statistics.median(_loop() for _ in range(runs)) / REFERENCE_S)
