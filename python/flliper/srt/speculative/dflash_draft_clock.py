# SPDX-License-Identifier: Apache-2.0
"""formhp-draftclock-1029 (FORMHP-DSTEP ``draft_gpu_ms``): the draft forward's own card time, by a CUDA event pair.

formb178d (77a94990f): the decode round is card-bound -- the verify graph (GRAPHCLOCK span) takes 91 % (bs6, 32.3 of 35.5 ms) /
88 % (bs1, 14.3 of 16.3 ms) of the round, the host waits for it (DSTEP ``d_wait``). What the draft costs on the card was only
bounded from above (round - span: <= 3.25 / 1.98 ms, gaps included). This clock records one event before the draft forward and
one after the draft selection on the forward's stream and reads the pair WITHOUT a sync once the card has passed it (``query``,
at a later round), into FORMHP-DSTEP ``draft_gpu_ms=med/max``. Events only: no tensor op, no sync, the draft's numbers are
untouched. ``FLLIPER_DFLASH_DRAFT_GPU_CLOCK`` (default 1) / 0 = off; off as well while a stream captures and on a CPU device.
"""

from __future__ import annotations

import os
from collections import deque
from typing import Any, Deque, List, Optional, Tuple

import torch

#: event pairs in flight at most (a pair is read a round or two after it was recorded)
_RING = 8


def clock_on() -> bool:
    raw = str(os.environ.get("FLLIPER_DFLASH_DRAFT_GPU_CLOCK", "") or "").strip().lower()
    return not raw or raw not in ("0", "false", "off", "no")


class DraftGpuClock:
    """``start()`` before the draft forward, ``stop()`` after its selection; finished pairs go to ``sink(ms)``."""

    def __init__(self, sink, event_factory=None) -> None:
        self._sink = sink
        self._new = event_factory if event_factory is not None else (lambda: torch.cuda.Event(enable_timing=True))
        self._free: List[Tuple[Any, Any]] = []
        self._flight: Deque[Tuple[Any, Any]] = deque()
        self._open: Optional[Tuple[Any, Any]] = None
        self.dropped = 0  # pairs given up because the ring was full (the card far behind)

    def _active(self) -> bool:
        if not clock_on() or not torch.cuda.is_available():
            return False
        try:
            return not torch.cuda.is_current_stream_capturing()
        except Exception:  # noqa: BLE001
            return False

    def poll(self) -> None:
        """Read every pair the card has passed (oldest first), no sync."""
        while self._flight:
            s, e = self._flight[0]
            try:
                if not e.query():
                    return
                ms = float(s.elapsed_time(e))
            except Exception:  # noqa: BLE001 -- an instrument never breaks the round
                ms = None
            self._flight.popleft()
            self._free.append((s, e))
            if ms is not None:
                try:
                    self._sink(ms)
                except Exception:  # noqa: BLE001
                    pass

    def start(self) -> None:
        self._open = None
        if not self._active():
            return
        self.poll()
        if len(self._flight) >= _RING:
            self.dropped += 1
            return
        pair = self._free.pop() if self._free else (self._new(), self._new())
        try:
            pair[0].record()
        except Exception:  # noqa: BLE001
            self._free.append(pair)
            return
        self._open = pair

    def stop(self) -> None:
        pair, self._open = self._open, None
        if pair is None:
            return
        try:
            pair[1].record()
        except Exception:  # noqa: BLE001
            self._free.append(pair)
            return
        self._flight.append(pair)
