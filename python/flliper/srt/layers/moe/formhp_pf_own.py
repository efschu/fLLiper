# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PF-OWN: in a wide prompt pass the partner cards compute some of the HOST card's own experts as well.

MEASURED, 30 passes of about 14 000 rows with the slower V100 sitting out: the 5090 has work without a pause, 28.8 ms a layer, 4.5 of them its own experts (1.84 million lookups a pass,
27 %); a 3080 computes 18 ms a layer and waits 12 for the next request. The 5090 is the card the pass waits for, the time of the 3080s lies idle.

A LOAN FOR THE WINDOW, no move: the tier map stays as it is. The prefill relief (formhp_pf_relief) hands the partner cards the experts of the seat that sits out and those of the CPU stage; here the
host's own come behind them in the same plan -- same table row, same block, same acknowledgement --, and the host takes their lookups out of its own inputs (``ReliefWindow.host_own_inputs``). A window
that is not relieved is computed by the host as ever.

WHICH: the ones the prompts of the last passes asked most (the executor's prefill heat), records in the shared ring only: few records, many rows.
HOW MANY: what the passes themselves say. Every wide pass runs with one number of experts a layer (:data:`LEVELS`) and tells its time, its width and its depth; :class:`Share` holds the times against the
work of such a pass (formhp_relief_price.work: a time by the row alone says 8 % more for 10 000 rows than for 16 000, where 5 % are looked for) and takes a number only when it is clearly quicker than the one in use, beginning with none, apart for every set of seats that sit out (the partners have more or less to do then). Nothing here knows a card or a model.

``FLLIPER_FORMHP_PF_OWN``: auto (default) | 0 = the host computes its own experts, as before | <n> = that many a layer. Read at every pass (also in the switch file).

Fremdprojekte: Basalt (v0.10.0) reads a prompt as a pipeline over its cards, nothing is lent; vLLM / DeepSeek EPLB copy hot experts for good and need the places. The choice among a few measured
settings is the one of RangePolicy (formhp_pf_overlap)."""
from __future__ import annotations

import logging
import os
from collections import deque
from typing import Any, Deque, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from flliper.srt.layers.moe.formhp_relief_price import work

logger = logging.getLogger(__name__)

TAG = "FORMHP-PF-OWN"
ENV = "FLLIPER_FORMHP_PF_OWN"
#: experts a layer handed to all partner cards together, the numbers a pass is tried with
LEVELS = (0, 6, 12, 18, 24)
#: sub-chunks a pass has at least (below, a window is over before a partner has loaded anything)
MIN_CHUNKS = 4
#: passes either number of a question is judged by, and how many of the latest are kept
SAMPLES, WINDOW = 4, 8
#: a number takes over when its middle time is less by this and so many of all pairs of times say the same (passes scatter by a few per cent)
MARGIN, PAIRS = 0.01, 0.8
#: once settled, one pass in so many looks at a number beside the one in use
PROBE_EVERY = 24
#: a set chosen for a layer stays while it holds this share of what the best set of the moment would
KEEP = 0.9


def setting(env: Optional[Mapping[str, str]] = None) -> Optional[int]:
    """None = auto, else the number of experts a layer."""
    if env is None:
        try:
            from flliper.srt.environ import envs

            v = str(envs.FLLIPER_FORMHP_PF_OWN.get())
        except Exception:  # noqa: BLE001 -- a bare unit context
            v = os.environ.get(ENV, "auto")
    else:
        v = str(env.get(ENV, "auto"))
    v = v.strip().lower()
    if v in ("", "auto", "on", "true", "yes"):
        return None
    try:
        return max(0, int(v))
    except ValueError:
        return 0


def pick(heat: Any, mine: Sequence[int], n: int, before: Sequence[int] = ()) -> Tuple[int, ...]:
    """The ``n`` experts of ``mine`` a prompt asks most, the most wanted first; none that nobody asked for. ``before``: the set of the pass before, kept while it is nearly as good."""
    if n <= 0 or not len(mine):
        return ()
    ids = np.asarray(list(mine), dtype=np.int64)
    h = np.asarray(heat, dtype=np.float64)[ids]
    ok = np.isfinite(h) & (h > 0)
    ids, h = ids[ok], h[ok]
    order = np.argsort(-h, kind="stable")[: int(n)]
    best = tuple(int(e) for e in ids[order])
    if len(before) == len(best) and set(before) <= set(ids.tolist()):
        at = {int(e): float(x) for e, x in zip(ids, h)}
        if sum(at[int(e)] for e in before) >= KEEP * float(h[order].sum()):
            return tuple(int(e) for e in before)
    return best


def deal(experts: Sequence[int], heat: Any, load: Dict[int, int], cards: Sequence[int], slots: int) -> Tuple[Tuple[int, int], ...]:
    """((expert, card), ..) for ``experts`` (the most wanted first): each to the card with the fewest lookups of them so far that has a slot left. ``load``: slots a card has given already."""
    asked = {int(c): 0.0 for c in cards}
    given = {int(c): int(load.get(int(c), 0)) for c in cards}
    out: List[Tuple[int, int]] = []
    for e in experts:
        free = [c for c in asked if given[c] < int(slots)]
        if not free:
            break
        c = min(free, key=lambda x: (asked[x], given[x], x))
        out.append((int(e), c))
        asked[c] += float(heat[int(e)])
        given[c] += 1
    return tuple(out)


class Share:
    """How many of its own experts a layer the host hands over, from the times of its passes.

    ONE QUESTION AT A TIME, and none is the answer in doubt. A kind of pass begins with 0. Its passes then run with the number in use and with one candidate by turns, until both have
    :data:`SAMPLES` times; the candidate takes over only when it is CLEARLY the quicker one (:func:`clearly`). First the middle number, then from there upwards as long as it pays, else the one below.
    After that one pass in :data:`PROBE_EVERY` looks at a number beside the one in use, by the same rule.

    What the looking costs (a mean of 1 % at most is asked for): a pass with the number in use costs nothing, it is the pass there would have been. A candidate that loses costs its SAMPLES
    passes the difference: at 5 % a pass 0.2 passes, at most three such candidates a kind of pass, once a boot. Afterwards 5 % of one pass in 24 are 0.2 %."""

    def __init__(self, levels: Sequence[int] = LEVELS, probe_every: int = PROBE_EVERY, samples: int = SAMPLES):
        self.levels = tuple(sorted(set(int(x) for x in levels) | {0}))
        self.probe_every, self.samples = int(probe_every), int(samples)
        self.kinds: Dict[Hashable, "_Kind"] = {}

    def _kind(self, key: Hashable) -> "_Kind":
        k = self.kinds.get(key)
        if k is None:
            k = self.kinds[key] = _Kind(self.levels[len(self.levels) // 2])
        return k

    def in_use(self, key: Hashable) -> int:
        return self._kind(key).use

    def choose(self, key: Hashable, room: int) -> int:
        """For the pass that begins; ``room``: slots the partner cards have left in a layer."""
        k = self._kind(key)
        fits = [x for x in self.levels if x <= int(room)]
        use = max(x for x in fits or [0] if x <= k.use)
        if len(fits) < 2 or use != k.use:             # less room than the number in use needs: what fits, and no question now
            return use
        if k.ask is None and k.settled and self.probe_every > 0 and k.passes % self.probe_every == self.probe_every - 1:
            i = self.levels.index(k.use)
            k.side = -k.side
            j = i + k.side if 0 <= i + k.side < len(self.levels) else i - k.side
            if self.levels[j] in fits:
                return self.levels[j]                 # (its times gather over the probes)
        if k.ask is None or k.ask not in fits:
            return use
        return k.ask if len(k.times.get(k.ask, ())) < len(k.times.get(k.use, ())) else use

    def observe(self, key: Hashable, level: int, rows: int, ms: float, depth: int = 0) -> None:
        level = int(level)
        if level not in self.levels or int(rows) <= 0 or not ms > 0.0:
            return
        k, w = self._kind(key), work(rows, depth)
        k.passes += 1
        k.ms += float(ms)
        if level != k.use and k.times.get(k.use):
            k.looks += 1
            k.look_ms += float(ms) - 1e-3 * w * _mid(k.times[k.use])                  # what this pass took beyond one with the number in use
        k.times.setdefault(level, deque(maxlen=WINDOW)).append(1000.0 * float(ms) / w)
        other = level if level != k.use else k.ask
        if other is None or other == k.use:
            return
        a, b = k.times.get(k.use, ()), k.times.get(other, ())
        if len(a) < self.samples or len(b) < self.samples:
            return
        won = clearly(b, a)
        logger.info("%s %s: %d of the host's own experts a layer %s %d (us a row of work, %d and %d passes: %.1f against %.1f; %s=0 = none, <n> = that many)", TAG,
                    f"pass kind {key}", other, "from now on instead of" if won else "are not clearly quicker than", k.use, len(b), len(a), _mid(b), _mid(a), ENV)
        was, k.use = k.use, other if won else k.use
        i, j = self.levels.index(was), self.levels.index(other)
        if k.settled:
            k.times[other if not won else was].clear()                      # the next look at it is a new one
            return
        k.tried.add(other)
        nxt = None
        if won and j + 1 < len(self.levels) and j > i:
            nxt = self.levels[j + 1]                                        # it paid: does more pay more
        elif self.levels.index(k.use) + 1 < len(self.levels) and j - 1 > i:
            nxt = self.levels[j - 1]                                        # it did not: is there something between
        if nxt is None or nxt in k.tried or nxt == k.use:
            nxt = next((x for x in (self.levels[max(0, self.levels.index(k.use) - 1)],) if x != k.use and x not in k.tried and x != 0), None)
        k.ask, k.settled = nxt, nxt is None
        for x in list(k.times):
            if x != k.use:
                k.times[x].clear()
        if nxt is not None:
            k.times[k.use].clear()                                          # both sides of the next question from the same stretch of time

    def words(self, key: Hashable) -> str:
        k = self._kind(key)
        return f"use={k.use},{'settled' if k.settled else f'asking={k.ask}'},passes={k.passes},looks={k.looks},looks_cost_ms={k.look_ms:+.0f}({100.0 * k.look_ms / max(k.ms, 1e-9):+.2f}%)," + ",".join(f"{x}:{_mid(v):.1f}({len(v)})" for x, v in sorted(k.times.items()) if v)


class _Kind:
    """One kind of pass: the number in use, the one it is held against (None = settled), the us a row of work of either, how many passes and their time, and what the passes with another number than the one
    in use took beyond it (what the looking really costs is counted; below 0 = it brought time)."""

    __slots__ = ("use", "ask", "settled", "tried", "times", "passes", "side", "ms", "looks", "look_ms")

    def __init__(self, first: int):
        self.use, self.ask, self.settled = 0, (int(first) or None), not first
        self.tried: set = set()
        self.times: Dict[int, Deque[float]] = {}
        self.passes, self.side = 0, 1
        self.ms, self.looks, self.look_ms = 0.0, 0, 0.0


def _mid(v: Sequence[float]) -> float:
    s = sorted(v)
    return s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s) // 2 - 1] + s[len(s) // 2])


def clearly(new: Sequence[float], old: Sequence[float]) -> bool:
    """Is ``new`` the quicker one beyond the passes' scatter (a few per cent): its middle by :data:`MARGIN` at least, and :data:`PAIRS` of all pairs of a new and an old time say so."""
    if not new or not old or _mid(new) > (1.0 - MARGIN) * _mid(old):
        return False
    return sum(a < b for a in new for b in old) >= PAIRS * len(new) * len(old)
