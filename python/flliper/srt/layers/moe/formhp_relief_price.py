# SPDX-License-Identifier: Apache-2.0
"""FORMHP-RELIEF-PRICE: who sits a prompt's pass out follows from its width: nobody, the relieved card behind the slowest link alone, all relieved cards.

WHY. A relieved card that sits out spares the pass its rows, and the partner cards load its experts instead. Loading takes its time whatever the pass's width, computing grows with the rows: a narrow pass is
over sooner when the card with the fast link computes what it holds, a wide one when it sits out as well. The rule was "all, wherever their experts find a slot", which depends on where the experts lie and turns
with every exchange. The Qwen, thirteen starts of 24 and 25 December 2026, overlapped passes, both ways within one start, the middle one in ms:

    rows              the slowest alone        all
     5 700 -  5 920    781 (6 passes)           918 (35)
     8 193 - 10 240   1 091 (24)              1 238 (8)
    14 337 - 16 384   1 815 / 1 746 / 1 792   1 612 / 1 671 / 1 622   (three starts, 20 to 233 passes each)

The same holds one step further down. In passes of 2 701 to 3 400 rows that nobody sat out, the card behind the slowest link was the last one in every second piece: 239 ms of work, 135 of them on its link, the
slower 3080 128 ms. Where the limit between nobody and the slowest lies is not known; it stood at 4 097 rows, the first width above two pieces, after passes with all of them sitting out had lost there.

WHAT. Two limits, each between two ways. Each starts where it was measured for this machine, or stood, and follows the passes of the run: each pass of the way that ran less often is compared with the few of the
other way that ran right before and after it and were about as wide. A comparison says how much longer one of them took; as the two ways drift apart evenly with every doubling of the width, it also says where they
would have taken the same time. The middle one of these places, together with the start value, is the new limit.

IT DOES NOT JUMP. Single passes of one width differ by a fifth (the depth of the prompt, what else the machine does): the start value counts as several comparisons, less than three say nothing, and the limit moves
only when it is off by a quarter. With the passes of those thirteen starts the upper one moves once or twice a start or not at all, to 9 600 at the least and 15 900 at the most.

THE LOWER LIMIT GOES BY WHAT THE SLOW CARD GETS, NOT BY THE WIDTH ALONE. It computes the lookups its own experts are routed to, and which experts lie on it changes: behind a long context they come back out of host
RAM, most of them onto the card with free places. The Qwen, 39cf3cfaa7 and e1d660cac9, passes of 2 600 to 3 500 rows without an expert in host RAM, brought to 3 000 rows:

    its part of the lookups      3 %      7 %    21.5 %
    every card computes          482      570    829 ms    18 ms a per cent (94 passes); 11 ms a per cent at 1 700 rows (665 passes): it goes with rows times part
    it alone sits out              -      517    505 ms

So a pass counts there as so many rows as would load that card as much at :data:`AT_SHARE` of the lookups. Which part it will be is reckoned in front of the pass (:class:`SlowShare`), what it was is what the comparison
is made with.

IT DOES NOT GO STALE. A way nobody runs leaves no times. So a pass about as wide as the limit runs the other way now and then, for as long as fewer than three such passes are remembered: there the two ways cost
nearly the same, and a comparison is worth most. Reckoned on drawn passes with the noise of these logs, not measured: 0.15 % of the passes' time where the start value is right; on a machine where the ways meet at
24 000 rows, 10 of the 13 % that a limit standing still at 12 000 would cost come back within 400 passes."""
from __future__ import annotations

import collections
import math
import statistics
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: who computes, or who sits a pass out: every card computes what it holds; the relieved cards but for the one with the fastest link sit out; all of them do
EVERYONE, SLOWEST, ALL = "everyone", "slowest", "all"
#: the passes remembered, both ways together; comparisons that must be there before the limit moves
RING, SURE = 64, 3
#: what a pass is compared with: at most so many passes before or after it, at most so many times as wide, the middle one of the so many nearest
BESIDE, ALIKE, NEAREST = 16, 1.35, 4
#: a pass at most so many times as wide or as narrow as the limit runs the other way for once, every so many passes at the most
REACH, EVERY = 1.4, 8
#: the start value counts as so many comparisons; the limit moves when it is off by this part of a doubling, and never beyond so many times the widest pass remembered (more than a step, less than the reach)
WEIGHT, STEP, ABOVE = 4.0, 0.3, 1.3
#: with every doubling of the width the two ways drift apart by this part of a pass's time (18 % at 5 900 rows, -7 % at 15 700)
APART = 0.17
#: the slowest card's part of a prompt's lookups at which the lower limit's start value stands: 4 097 rows of which it computes 2.64 % are 108 rows' worth, and there a pass takes as long with it as without it.
#: And what one row more at that part adds to a pass in which it computes, ms (0.0159 at 3 000 rows, 0.0168 at 1 700)
AT_SHARE, ROW_MS = 0.0264, 0.016
#: how many passes the part is reckoned from, and the lookups a layer from which on a pass says something about a text (256 rows of ten experts)
LAST, LEAST = 2, 2560
#: what carries a time to another width and depth: a pass costs as if it had so many rows more, and so much more with every token in front of it (3 to 12 % for 100 000)
FLOOR, DEEPER = 5000, 8e-7


def work(rows: int, depth: int = 0) -> float:
    """What passes of different width and depth are measured against: the rows a pass costs as much as."""
    return (int(rows) + FLOOR) * (1.0 + DEEPER * max(0, int(depth)))


def _unit(rows: int, depth: int) -> float:
    return math.log(work(rows, depth))


def loaded(rows: int, share: Optional[float], start: int) -> int:
    """The rows a pass of ``rows`` rows counts as against the lower limit, whose start value is ``start``: those that would load the slowest card as much at :data:`AT_SHARE` as ``share`` of the lookups does. From the
    start value on the width alone is enough. ``share`` None = not known: the width."""
    if share is None:
        return int(rows)
    at = max(1, int(int(rows) * float(share) / AT_SHARE + 1e-6))
    return at if int(rows) < int(start) else max(int(rows), at)


def rows_at(limit: int, share: Optional[float], start: int) -> int:
    """The other way round, for the log: the rows from which on a pass with this ``share`` reaches ``limit``."""
    if not share:
        return int(limit)
    return min(int(math.ceil(int(limit) * AT_SHARE / float(share) - 1e-6)), max(int(limit), int(start)))


class SlowShare:
    """Which part of a prompt's lookups will some cards compute? What the last passes routed, expert by expert, held against where the experts lie NOW: an exchange, or what came back out of host RAM since, counts at once.

    The mean of the last two passes: what the slow card adds to a pass grows in proportion to its part, so the mean says which way is over sooner on the average -- one pass with 21 % weighs as much as it costs. Held against
    3 100 passes of two runs, as if each were 3 000 rows wide: 1 to 2 ms a pass above the least there could be, the greatest of the last four 2 to 3. What a text of its own routes is not known before it has run."""

    def __init__(self, last: int = LAST) -> None:
        #: (round, lookups [layers, experts], their sum)
        self.passes: Deque[Tuple[int, np.ndarray, float]] = collections.deque(maxlen=int(last))

    def note(self, round_no: int, counts: Any) -> bool:
        """The routed lookups of the pass that just ended, ``[layers, experts]``. A short pass is left out. -> kept."""
        c = np.asarray(counts)
        n = float(c.sum())
        if c.ndim != 2 or not n >= LEAST * max(1, c.shape[0]):
            return False
        self.passes.append((int(round_no), c, n))
        return True

    def of(self, tiers: np.ndarray, cards: Sequence[int], round_no: Optional[int] = None) -> Optional[float]:
        """The part of the experts that lie on ``cards`` by ``tiers`` ``[layers, experts]``; ``round_no``: of that pass alone. None = nothing to say it from."""
        on = np.isin(tiers, np.asarray(list(cards)))
        got = [float(c[on].sum()) / n for r, c, n in self.passes if c.shape == on.shape and (round_no is None or r == int(round_no))]
        return sum(got) / len(got) if got else None


def _alike(a: int, b: int) -> bool:
    return max(a, b) <= ALIKE * min(a, b)


def _same_store(a: int, b: int) -> bool:
    """About as many experts in host RAM: some hundred of them are loaded by the host card itself, a pass with them says little about one without."""
    return abs(a - b) <= 48 + min(a, b) // 2


class SitLimit:
    """The limit between two ways, for one kind of pass (overlapped, or in one part): below it the pass runs the one, from it on the other."""

    def __init__(self, start: int, below: str = SLOWEST, above: str = ALL) -> None:
        self.start = self.rows = int(start)
        self.below, self.above = below, above
        #: (number, way, rows, log of its time a unit, experts in host RAM, the rows it counts as against this limit, log of its units)
        self.seen: Deque[Tuple[int, str, int, float, int, int, float]] = collections.deque(maxlen=RING)
        #: the passes count by what they load the slowest card with (:func:`loaded`), not by their rows
        self.by_load = False
        self.n = self.tried = self.moves = 0

    def way(self, rows: int) -> Tuple[str, bool]:
        """-> (the way a pass runs that counts as ``rows`` rows, True = the other one, for the comparison)."""
        own, other = (self.above, self.below) if int(rows) >= self.rows else (self.below, self.above)
        lo, hi = self.rows / REACH, self.rows * REACH
        if lo <= int(rows) <= hi and self.n - self.tried >= EVERY and sum(1 for p in self.seen if p[1] == other and lo <= p[5] <= hi) < SURE:
            self.tried = self.n
            return other, True
        return own, False

    def note(self, way: str, rows: int, depth: int, ms: float, cold: int, at: Optional[int] = None) -> Optional[int]:
        """A pass of ``rows`` rows behind ``depth`` tokens took ``ms``, ``cold`` experts lay in host RAM; ``at`` = the rows it counts as where that is not its rows. -> the limit as it was, if this pass moved it."""
        if way not in (self.below, self.above) or int(rows) <= 0 or not float(ms) > 0.0:
            return None
        self.n += 1
        self.by_load = self.by_load or at is not None
        self.seen.append((self.n, way, int(rows), math.log(float(ms)) - _unit(rows, depth), int(cold), int(rows) if at is None else max(1, int(at)), _unit(rows, depth)))
        at = self.places()
        if len(at) < SURE:
            return None
        new = 2.0 ** ((WEIGHT * math.log2(self.start) + len(at) * statistics.median(at)) / (WEIGHT + len(at)))
        if new > self.rows:                 # never out of the reach of the widest passes: nothing would be compared any more
            new = max(float(self.rows), min(new, ABOVE * max(p[5] for p in self.seen)))
        if abs(math.log2(new / self.rows)) <= STEP:
            return None
        old, self.rows, self.moves = self.rows, max(1, int(round(new))), self.moves + 1
        return old

    def places(self) -> List[float]:
        """Every comparison there is, as the width (log2 rows) at which both ways would have taken the same time."""
        ways: Dict[str, List[Tuple[int, str, int, float, int, int, float]]] = {w: [p for p in self.seen if p[1] == w] for w in (self.below, self.above)}
        few, many = sorted(ways, key=lambda w: len(ways[w]))
        out = []
        for one in ways[few]:
            n, _w, rows, t, cold, _at, _u = one
            near = sorted((abs(n - p[0]), p[3], p) for p in ways[many] if abs(n - p[0]) <= BESIDE and _alike(rows, p[2]) and _same_store(cold, p[4]))[:NEAREST]
            if len(near) > 1 and self.by_load:
                out.append(statistics.median(self._same_at(*((one, p) if few == self.below else (p, one))) for _d, _t, p in near))
            elif len(near) > 1:
                longer = t - statistics.median(x for _d, x, _p in near)             # by how much the few took longer, as a part
                out.append(math.log2(rows) + (longer if few == self.above else -longer) / APART)
        return out

    @staticmethod
    def _same_at(with_it: Tuple[Any, ...], without: Tuple[Any, ...]) -> float:
        """Two passes about as wide, the slowest card in the one, out of the other: at which load (log2 of the rows a pass counts as) would they have taken the same time? What it computes adds its time in proportion, what the
        other one loads instead costs the same whatever the load."""
        late = (math.exp(with_it[3]) - math.exp(without[3])) * math.exp(with_it[6])       # ms, both at the width and the depth of the one it computed in
        return math.log2(max(with_it[5] - late / ROW_MS, with_it[5] / 8.0, 1.0))

    def times(self, rows: int, depth: int) -> Dict[str, Tuple[Optional[float], int]]:
        """What a pass of this width and depth takes either way by the passes remembered: ``{way: (ms or None, by so many)}``."""
        out: Dict[str, Tuple[Optional[float], int]] = {}
        for w in (self.below, self.above):
            t = [p[3] for p in self.seen if p[1] == w and _alike(int(rows), p[2])]
            out[w] = (math.exp(statistics.median(t) + _unit(rows, depth)) if t else None, len(t))
        return out
