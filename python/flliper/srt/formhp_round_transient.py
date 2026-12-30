# SPDX-License-Identifier: Apache-2.0
"""formhp-sideread-1102: the decode round's own transient, MEASURED, for the chunk width of a read that runs beside the seats.

Stage 1b-S (formhp_pdconc side thread) runs a chunk's target forward on thread B WHILE the seats decode on the main thread: the
chunk's transient and the decode round's transient are live at once. CHUNK-FIT priced only the chunk (``books = fill + ahead + stage
+ reserve``). 230t (host card, 655 ``PDFLIP-VRAM-PEAK phase=round`` windows): round transient p50 122, p90 423, max 1272 MiB; chunk
transient 440 (640 rows) .. 1171 MiB (3392 rows) -- the sum was unbooked.

The meter folds the ``transient_mib`` (peak allocated - allocated at the window's start) of every closed ``phase=round`` window
(model_executor/vram_peak_window._close: one window = N decode/verify forwards or 5 s, so a window's transient is the peak over its
rounds) into a rolling window of the last ``WINDOW`` (256) values. No seed: unmeasured it answers None, and the side read does not
start (stage 1, the serial decode turns, runs instead). With fewer than ``MIN_FOR_P90`` values the booking is the MAX seen so far
(the strict side), then the rolling p90. Danger direction named: an unbooked peak (OOM, near-OOM) against a chunk that is a few
hundred rows narrower while a read runs beside the seats -- the narrow chunk is the cheap side."""

from __future__ import annotations

import threading
from collections import deque
from typing import Deque, List, Optional, Tuple

MIB = 1 << 20
#: rolling window of closed round windows
WINDOW = 256
#: below this many values the booking is the max seen (no percentile of two samples)
MIN_FOR_P90 = 8

_LOCK = threading.Lock()
#: (transient bytes, the most decoding seats the window saw)
_RING: Deque[Tuple[int, int]] = deque(maxlen=WINDOW)
_STATS = {"noted": 0, "max": 0}


def switch_on() -> bool:
    """FLLIPER_FORMHP_SIDE_ROUND_BOOK (default on): 0 = the chunk fit books no decode round beside a side read (A/B)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_SIDE_ROUND_BOOK.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        import os

        raw = str(os.environ.get("FLLIPER_FORMHP_SIDE_ROUND_BOOK", "") or "").strip().lower()
        return True if not raw else raw not in ("0", "false", "off", "no")


def note(transient_bytes: Optional[int], seats: int = 0) -> None:
    """One closed ``phase=round`` window's transient (bytes) and the most decoding seats it saw (``seats``: the round's size drives
    its transient -- sampling verify, draft, logits grow with the batch). Never raises; a missing / negative reading is not a
    measurement."""
    try:
        if transient_bytes is None or int(transient_bytes) < 0:
            return
        v = int(transient_bytes)
        with _LOCK:
            _RING.append((v, max(0, int(seats or 0))))
            _STATS["noted"] += 1
            if v > _STATS["max"]:
                _STATS["max"] = v
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def count() -> int:
    with _LOCK:
        return len(_RING)


def measured() -> bool:
    return count() > 0


def _pick(seats: Optional[int]) -> List[int]:
    """The values a booking for ``seats`` decoding seats reads: the windows that saw at least that many seats; none of them (no
    window as large as today's round yet) -> the MAX of all, as one value (a bigger batch than ever measured is booked at the worst
    measured round, never at a smaller one's percentile)."""
    vals = list(_RING)
    if seats is None or int(seats) <= 0:
        return [v for v, _s in vals]
    big = [v for v, s in vals if s >= int(seats)]
    return big if big else [max(v for v, _s in vals)]


def p90_bytes(seats: Optional[int] = None) -> Optional[int]:
    """The bytes a decode round beside a chunk is booked at: None unmeasured; the max of the values read under ``MIN_FOR_P90``; else
    their rolling p90 (nearest rank, ceil). ``seats``: only windows with at least that many decoding seats count (:func:`_pick`)."""
    with _LOCK:
        if not _RING:
            return None
        vals = _pick(seats)
    n = len(vals)
    if n < MIN_FOR_P90:
        return max(vals)
    s = sorted(vals)
    return s[min(n - 1, -(-9 * n // 10) - 1)]


def max_bytes() -> int:
    with _LOCK:
        return max((v for v, _s in _RING), default=0)


def book_bytes(overlap: bool, seats: Optional[int] = None) -> int:
    """What CHUNK-FIT adds to ``books``: the measured round transient (for ``seats`` decoding seats) while a chunk runs (or is about to
    run) beside the seats on the side thread, else 0. Unmeasured -> 0 (the side read itself is then not started:
    ``formhp_pdconc.SideDriver.eligible``)."""
    if not overlap or not switch_on():
        return 0
    p = p90_bytes(seats)
    return 0 if p is None else int(p)


def reset_for_tests() -> None:
    with _LOCK:
        _RING.clear()
        _STATS.update(noted=0, max=0)
