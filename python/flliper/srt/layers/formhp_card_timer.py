# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (q11): how long ONE launch takes on the CARD, for whoever picks a kernel's shape by its time.

A Triton launch costs the host 80 - 150 us, the kernels this server picks shapes for run 20 - 50 us. Timed launch by launch, the stream stands idle until the host has got there: the figure is
the host's launch plus the kernel, and it moves by +-10 us from launch to launch and by 30 us from boot to boot. A choice between shapes that differ by 3 - 26 us was a draw.
Device, 23.12.2026 (FORMHP-GDN-CORE-TUNE over 41 boots against ``gdn_block.core_us`` of FORMHP-DENSECLOCK-FINE, the time inside the captured graph): the folded GDN core of one session takes
20.0 us in the shape (32, 4, 2), 24.1 in (64, 2, 2) and 46.0 in the reference (64, 1, 2) -- the tuner had timed them at 168, 177 and 163 us and kept the reference: 26 us a layer, 0.94 ms of
an 18.4 ms round, in 2 of 41 boots.

Here every launch is queued BEHIND a kernel that holds the stream (:func:`_hold_kernel`: a chain of dependent float steps on one program, no memory), so the card finds them all waiting, and an
event between two launches tells the time of one. The hold ended before the last launch was queued = the figures have the host in them again: once more behind a longer one, at last None.

Fremdprojekte: torch's own benchmark guide and Triton's ``autotune`` (MIT) time launch by launch (events around one call); NVIDIA's CUPTI gives kernel times, but cannot run in a serving
process beside its graphs (it slows every prefill pass until the restart, measured on the 95B). Nothing to take over for "queue first, then let go".
"""

from __future__ import annotations

import statistics
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch

try:
    import triton

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    _HAS_TRITON = False

__all__ = ["launch_us", "sustained_us", "TorchCard", "HOLD_STEPS"]

REPS = 15
WARMUP = 3
#: dependent float steps of the first hold: ~2 ns each on the 5090 = ~4 ms, the host queues 15 launches in 1.5 - 2.5
HOLD_STEPS = 2_000_000
TRIES = 4

if _HAS_TRITON:
    import triton.language as tl

    @triton.jit
    def _hold_kernel(p, steps, a, b):
        x = tl.load(p)
        for _ in range(steps):
            x = x * a + b
        tl.store(p, x)


class TorchCard:
    """The current stream of one card: events, and the kernel that holds it."""

    def __init__(self, device: Any):
        self.word = torch.zeros(1, dtype=torch.float32, device=device)

    def hold(self, steps: int) -> None:
        _hold_kernel[(1,)](self.word, int(steps), 0.999999, 1e-6)

    def mark(self) -> Any:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def passed(self, mark: Any) -> bool:
        return bool(mark.query())

    def us(self, a: Any, b: Any) -> float:
        b.synchronize()
        return float(a.elapsed_time(b)) * 1e3


def launch_us(fn: Callable[[], None], card: Any, *, reps: int = REPS, warmup: int = WARMUP, steps: int = HOLD_STEPS, tries: int = TRIES) -> Optional[float]:
    """The median microseconds ONE ``fn()`` occupies the card's stream, the host's launch cost in none of them. None = no hold was long enough."""
    for _ in range(int(warmup)):
        fn()
    n = int(steps)
    for _ in range(int(tries)):
        card.hold(n)
        marks: List[Any] = [card.mark()]
        for _ in range(int(reps)):
            fn()
            marks.append(card.mark())
        hidden = not card.passed(marks[0])        # the hold still ran when the last launch was queued
        got = [card.us(a, b) for a, b in zip(marks[:-1], marks[1:])]
        if hidden:
            return float(statistics.median(got))
        n *= 4
    return None


#: a burst of one way in :func:`sustained_us`, how much of its beginning is not counted (the card's clock follows its power within some tens of milliseconds), launches between two marks, marks under way
BURST_S, SETTLE_S, BATCH, AHEAD = 0.25, 0.10, 4, 3


def sustained_us(ways: Sequence[Callable[[], None]], card: Any, *, rounds: int = 2, burst_s: float = BURST_S, settle_s: float = SETTLE_S, clock: Callable[[], float] = time.perf_counter) -> List[Optional[float]]:
    """qwen-uebertrag-1223: microseconds one launch of each of ``ways`` takes while the card works WITHOUT A PAUSE, the ways in turn, ``rounds`` times. At its power limit a card lowers its clock, and then
    a kernel that needs fewer cycles and more power loses what it wins alone (5090 at 400 W, 23.12.2026: FP16 sums 0.755 against 0.882 ms alone at 2 048 rows, 10 % slower at 8 192 in a row).
    :func:`launch_us` = one launch behind a pause: right for a kernel whose card waits between two of them. None = no burst long enough."""
    got: List[List[float]] = [[] for _ in ways]
    for _ in range(int(rounds)):
        for i, fn in enumerate(ways):
            marks: List[Tuple[Any, float]] = []
            t0 = clock()
            while clock() - t0 < burst_s:
                for _ in range(BATCH):
                    fn()
                marks.append((card.mark(), clock() - t0))
                if len(marks) > AHEAD:
                    card.us(marks[-AHEAD - 1][0], marks[-AHEAD][0])        # waits for it: the thread stays a few batches ahead, no more
            late = [k for k, (_m, t) in enumerate(marks) if t >= settle_s]
            if len(late) >= 2:
                a, b = late[0], late[-1]
                got[i].append(card.us(marks[a][0], marks[b][0]) / ((b - a) * BATCH))
    return [float(statistics.median(v)) if v else None for v in got]
