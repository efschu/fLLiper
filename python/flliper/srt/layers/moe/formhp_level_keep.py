# SPDX-License-Identifier: Apache-2.0
"""ds41-1228 FORMHP-LEVEL-KEEP: the first short prompt behind a start is shared out by what every card took in the starts before it.

WHY. FORMHP-PFLEVEL learns from every pass when a card begins and what an expert of host RAM costs it, and forgot it with the process. A start began with what a copy takes a card that has the link and the RAM to
itself. DeepSeek-V4.1: each V100 got 15 experts a window at 2.9 ms; beside all the others one takes it 10. The first prompt, 921 rows, took 4.5 s, the second, as long, 3.2, from the fourth on it was 2.

WHAT IS KEPT are figures, no split: after a pass, for every card that loaded experts in :data:`LEAST` of its windows or more, when it begins, what an expert costs it, how large the windows were that say so, and how many
it had in one. A start leaves the middle one of its last :data:`PASSES` passes in the file, the file has the last :data:`STARTS` starts, and a new one begins with the middle one of those, card by card. "Middle" is by the
time the card takes for as many experts as it had: the beginning and the price are one line, and a middle of each by itself would be no pass's. So a disturbed pass does not say what its start leaves behind, nor a disturbed
start where the next one begins (of two the cheaper: what disturbs a pass makes it slower). A card that would need more than :data:`MOST_MS` for a single expert is not kept at all: at such a price it gets none in a window of some
hundred rows, and nobody would find out that it was wrong. What a start begins with weighs as much as any price of the pass before; its first prompt moves it (:func:`formhp_pflevel.refit`).

THE FILE ``formhp-level-price.json`` lies beside the one of FORMHP-STREAM-LEARN and is kept by the same rules (``formhp_stream_learn.Shelf``): under the model, its expert format, the cards and the CPU; for one build, that is
the links as measured and the partner cards' share. Another build learns anew. ``FLLIPER_FORMHP_LEVEL_KEEP=0`` (at the start) = nothing is read or kept,
and neither is it for a model that starts with ``FLLIPER_FORMHP_PF_LEVEL=0``.

Third-party projects: none keeps such a price (Basalt, MIT, begins every process with a built-in rate)."""

from __future__ import annotations

import collections
import logging
import math
import os
import statistics
from typing import Any, Deque, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK, ENV = "FORMHP-LEVEL-KEEP", "FLLIPER_FORMHP_LEVEL_KEEP"
PASSES, STARTS, LEAST, MOST_MS = 8, 5, 3, 35.0

#: (ms until the card begins, ms an expert, the mean square of the windows it is from, experts it had in one)
Line = Tuple[float, float, float, float]


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def middle(lines: Sequence[Line]) -> Line:
    """The one in the middle by the time for as many experts as they had in the middle; the lower of two."""
    at = statistics.median(v[3] for v in lines)
    return sorted(lines, key=lambda v: v[0] + v[1] * at)[(len(lines) - 1) // 2]


def _line(v: Any) -> Optional[Line]:
    """A line of the file, None = it is none."""
    from flliper.srt.layers.moe.formhp_pflevel import LEAD_MAX_MS, PER_MAX_MS, SIZE_MOST

    try:
        lead, per, size2, n = (float(x) for x in v)
    except (TypeError, ValueError):
        return None
    ok = all(math.isfinite(x) for x in (lead, per, size2, n)) and 0.0 <= lead <= LEAD_MAX_MS and 0.0 < per <= PER_MAX_MS and 1.0 <= size2 <= SIZE_MOST ** 2 and n > 0.0
    return (lead, per, size2, n) if ok else None


class Keep:
    """The prices of one ``formhp_pflevel.Level`` over a restart. ``shelf`` = this build's place in the file (``formhp_stream_learn.Shelf``)."""

    def __init__(self, shelf: Any, cards: int):
        self.shelf, self.cards = shelf, int(cards)
        got = (shelf.read() or {}).get("starts")
        self.before = [[_line(v) for v in s] for s in got if isinstance(s, list) and len(s) == self.cards][-(STARTS - 1):] if isinstance(got, list) else []
        self.mine: List[Deque[Line]] = [collections.deque(maxlen=PASSES) for _ in range(self.cards)]

    def begin(self, level: Any) -> int:
        """``level`` begins with the middle of the starts before. -> how many cards have such a price"""
        n = 0
        for c in range(self.cards):
            lines = [s[c] for s in self.before if s[c] is not None]
            if lines:
                level.lead[c], level.per[c], level.size2[c], _had = middle(lines)
                n += 1
        return n

    def note(self, level: Any, windows: Sequence[Sequence[Tuple[int, float]]]) -> None:
        """A pass is over and ``level`` has its prices anew; ``windows[c]`` = (experts, ms) of every window that says something about card ``c``."""
        new = False
        for c, pts in enumerate(windows):
            line = _line((level.lead[c], level.price(c), level.size2[c], sum(p[0] for p in pts) / len(pts))) if len(pts) >= LEAST and level.lead[c] + level.price(c) <= MOST_MS else None
            if line is not None:
                self.mine[c].append(line)
                new = True
        if new:
            self.shelf.put({"starts": self.before + [[[round(x, 4) for x in middle(v)] if v else None for v in self.mine]]})


def attach(level: Any, boot: Any, shelf: Any = None) -> str:
    """At the start, behind the making of ``level``: it begins with what the last starts of this build took, and keeps what this one takes. Never raises; -> the line it said."""
    try:
        from flliper.srt.layers.moe import formhp_pflevel as _pfl

        if level is None or not on() or not _pfl.on():      # (FORMHP-PFLEVEL off: nobody asks for the prices, and nobody would learn any)
            return ""
        from flliper.srt.formhp_tier_cost import store_path_info
        from flliper.srt.layers.moe import formhp_stream_learn as _sl

        if shelf is None:
            shelf = _sl.shelf_of(boot)
            if shelf is None:
                return ""
            shelf.path = store_path_info(name="formhp-level-price.json", file_env="")[0]
        level.keep = Keep(shelf, level.nc)
        n = level.keep.begin(level)
        line = (f"{MARK} on: a short prompt is shared out by "
                + (f"what the cards took in the last {len(level.keep.before)} start(s): " + ", ".join(f"card {c} {level.lead[c]:.1f}+{level.per[c]:.2f} ms an expert" for c in range(level.nc) if level.per[c] is not None)
                   if n else "their published copy times, no start of this build has left any others")
                + f"; {shelf.path}, key {shelf.key} ({ENV}=0 = nothing is read or kept)")
        logger.info(line)
        return line
    except Exception as exc:  # noqa: BLE001 -- the prices begin as before
        logger.warning("%s off: %s: %s (a short prompt is shared out by the cards' published copy times until one has passed)", MARK, type(exc).__name__, exc)
        return ""
