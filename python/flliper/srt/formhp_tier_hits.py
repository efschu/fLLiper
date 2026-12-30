# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TIER-HITS (tuisignal-1109): the decode lookups each tier served in a window of rounds -- ONE line per window.

Why. The server TUI shows, per card, how many of the routed expert lookups it served (5090 / 3080 a, b / V100 a, b / the CPU's cold tier). The
numbers existed but not as a live line: the cascade executor counts them per tier in ``tier_lookups`` (cumulative, DECODE rows only -- prompt rows
stay out, formhp-tunefix-1028), and FORMHP-SWAP-DIR prints their SHARE per swap job (not per window, and not at all once the cascade has converged and
no job runs). FORMHP-SEAT-HITS counts per seat and layer, every 1024 rounds, without the host's CPU tier.

What it does. ``tick(rnd)`` is called by the heat observer's drain (``ExecutorObserver.counts_all``, right after ``observe_rows`` updated
``tier_lookups`` -- the drain's host copy of the stats matrix is the one that already exists; NO new device read, NO sync). It compares the
round number with the last line's; every ``every`` (default 64) rounds it diffs ``tier_lookups`` against the previous snapshot and writes::

    FORMHP-TIER-HITS rank=0 rounds=<real rounds since the last line> lookups=<total> host=<n> peer1=<n> peer2=<n> cpu=<n> peer3=<n> peer4=<n> (legend)

Cost, honestly: ``tick`` runs on the SCHEDULER thread in the existing lagged consumer (RunDriver.poll -> on_round -> run_lagged -> drain ->
``counts_all``), once per consumed round, never on the engine thread; the round does not wait for it. The common call is a method call, an int
and one comparison (~0.2-0.3 us); the window close is a dict diff and one log call (~20 us per 64 rounds). Only the swap cascade's executor
(``observe_rows``) feeds it: on a boot with another executor the recorder is not built and ``FORMHP-TIER-HITS OFF by=no_observe_rows`` is logged.

Tier names are ``formhp_placement.tier_name`` (host = the 5090, peer1 / peer2 = the 3080s = tiers 1 / 2, cpu = tier 3, peer3 / peer4 = the V100s =
tiers 4 / 5 = partner seats 2 / 3 = ranks 3 / 4). A window without decode lookups (prefill, idle) writes nothing. Per drained round the cost is one
comparison on the scheduler thread (see "Cost, honestly"); per window one dict diff and one log call (~20 us).

Switch: ``FLLIPER_FORMHP_TIER_HITS`` (rounds per line, default 64, 0 = off). Fremdprojekte: none (a counter diff over the executor's own counters).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-TIER-HITS"
ENV = "FLLIPER_FORMHP_TIER_HITS"
DEFAULT_EVERY = 64

LEGEND = ("(decode routed lookups served per tier over the window; host = 5090, peer1 / peer2 = 3080 a / b = tiers 1 / 2, cpu = tier 3, "
          "peer3 / peer4 = V100 a / b = tiers 4 / 5 = ranks 3 / 4; counted by the cascade executor's drain, prompt rows excluded)")


def every_from_env(default: int = DEFAULT_EVERY) -> int:
    try:
        from flliper.srt.environ import envs

        reg = getattr(envs, ENV, None)
        if reg is not None:
            return max(0, int(reg.get()))
    except Exception:  # noqa: BLE001 -- bare unit test without the env registry
        pass
    try:
        raw = os.environ.get(ENV, "")
        return max(0, int(float(raw))) if raw.strip() else int(default)
    except ValueError:
        return int(default)


def _tname(t: int) -> str:
    from flliper.srt.formhp_placement import tier_name

    try:
        return str(tier_name(int(t)))
    except Exception:  # noqa: BLE001
        return f"tier{int(t)}"


class TierHits:
    """Per-window diff of the executor's cumulative per-tier decode lookups. Never raises (an instrument)."""

    def __init__(self, executor: Any, *, every: int = DEFAULT_EVERY, rank: int = 0, emit: Optional[Callable[[str], None]] = None) -> None:
        self.executor = executor
        self.every = max(1, int(every))
        self.rank = int(rank)
        self.emit = emit if emit is not None else logger.info
        self._calls = 0
        self._last: Optional[int] = None
        self._prev: Dict[int, int] = {}
        self.lines = 0
        self.skipped = 0
        self.said_on = False

    def on_line(self) -> str:
        return (f"{MARK} ON: one line every {self.every} drained decode rounds (real round numbers) with the lookups each tier served "
                f"({ENV}=0 = off); the heat observer's existing drain feeds it, no device read, no sync")

    def _snapshot(self) -> Optional[Dict[int, int]]:
        tl = getattr(self.executor, "tier_lookups", None)
        if not tl:
            return None
        return {int(t): int(n) for t, n in tl.items()}

    def tick(self, rnd: Optional[int] = None) -> Optional[str]:
        """The drain's per-round call. ``rnd`` = the real round number of the drained window (None: every call is one round, as in the tests)."""
        last = self._last
        if rnd is not None and last is not None and 0 <= rnd - last < self.every:
            return None     # the common call: before the try, no counting (review tuisignal-1109 A3)
        try:
            self._calls += 1
            cur = self._calls if rnd is None else int(rnd)
            if self._last is None:
                snap = self._snapshot()
                if snap is None:
                    return None
                self._last, self._prev = cur, snap
                if not self.said_on:
                    self.said_on = True
                    self.emit(self.on_line())
                return None
            if cur < self._last:           # the round numbers restarted (a new boot of the counters): start the window again
                self._last, self._prev = cur, (self._snapshot() or {})
                return None
            if cur - self._last < self.every:
                return None
            snap = self._snapshot()
            if snap is None:
                return None
            rounds, self._last = cur - self._last, cur
            delta = {t: snap[t] - self._prev.get(t, 0) for t in snap}
            self._prev = snap
            tot = sum(v for v in delta.values() if v > 0)
            if tot <= 0:
                return None     # no decode lookups in the window (prefill / idle): quiet
            line = (f"{MARK} rank={self.rank} rounds={rounds} lookups={tot} "
                    + " ".join(f"{_tname(t)}={max(0, delta[t])}" for t in sorted(delta)) + " " + LEGEND)
            self.lines += 1
            self.emit(line)
            return line
        except Exception as exc:  # noqa: BLE001 -- an instrument never breaks the drain
            self.skipped += 1
            logger.debug("%s tick failed: %s", MARK, exc)
            return None


def make(executor: Any, *, rank: int = 0) -> Optional[TierHits]:
    """The recorder for a heat observer's executor, or None (switched off). Never raises."""
    try:
        every = every_from_env()
        if every <= 0:
            logger.info("%s OFF (%s=0)", MARK, ENV)
            return None
        return TierHits(executor, every=every, rank=rank)
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s not armed: %s: %s", MARK, type(exc).__name__, exc)
        return None
