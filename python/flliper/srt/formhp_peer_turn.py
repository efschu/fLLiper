# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (v100): a 3080's own time a window, handed to the 5090's clock.

The 5090 used to price a 3080 by the round trip it saw: request stored -> answer seen. With the experts beside the mixer (formhp_window_fork) it looks for the answer only
once the mixer is done, so that number says when it looked, not when the answer came. The 3080 stamps its own part anyway, in every sampled round and window: request seen ->
answer sent, on its own card's timer (``formhp_peer_graph.peer_segments``, ``turn``; a difference, so the two cards' timers need not agree). Both sides sample by the
protocol's round number, so the same rounds are at hand on both; all that was missing is the way over.

That way is the shared file FORMHP-RTSPLIT uses for the prefill's stamps (``formhp_rtsplit.Board``: tagged records, the tag written last), a second one of them. The host
makes it, a 3080 attaches when it first has something to say. 28 numbers every sampled round, after the round is answered; nothing on the way of a round.

What is left between the two clocks is the line's share (the request's way over, the spin that notices it, the answer's way back): :meth:`Reader.note_line` gathers it where the
5090 did wait, its median is :meth:`Reader.line_ns`."""
from __future__ import annotations

import collections
import logging
import time
from typing import Any, Deque, Dict, List, Optional, Sequence

import numpy as np

from flliper.srt import formhp_rtsplit as _rt

logger = logging.getLogger(__name__)

MARK = "FORMHP-PEER-TURN"
#: words of a board record: the tag (written last), the 3080's own time ns, the protocol round
W_TURN, W_ROUND = 1, 2
RETRY_S = 2.0
#: windows the line's share is the median of, and how many it takes before there is one
LINE_KEEP, LINE_MIN = 512, 16


def path(directory: Optional[str] = None) -> str:
    """The TP ranks are siblings: the parent's pid is the key both sides derive alone."""
    return _rt.path_for(_rt.key_for("") + "-turn", directory)


def _slot(round_no: int, every: int) -> int:
    return int(round_no) // max(1, int(every))


class Writer:
    """A 3080's side."""

    def __init__(self, seat: int, every: int, directory: Optional[str] = None):
        self.seat, self.every, self._path = int(seat), int(every), path(directory)
        self.board: Optional[_rt.Board] = None
        self._next_try = 0.0
        self.written = 0

    def put(self, round_no: Optional[int], turn_us: Sequence[float]) -> bool:
        if round_no is None or not 0 <= self.seat < _rt.SEATS or not 0 < len(turn_us) <= _rt.LAYERS:
            return False
        if self.board is None:
            now = time.monotonic()
            if now < self._next_try:
                return False
            self._next_try = now + RETRY_S
            self.board = _rt.Board.attach(self._path)
            if self.board is None:
                return False
        n = _slot(round_no, self.every)
        o = self.board.base(n, self.seat, 0)
        rec = self.board.a[o: o + len(turn_us) * _rt.REC].reshape(len(turn_us), _rt.REC)
        rec[:, _rt.W_TAG] = 0
        rec[:, W_TURN] = (np.asarray(turn_us, dtype=np.float64) * 1e3).astype(np.int64)
        rec[:, W_ROUND] = int(round_no)
        rec[:, _rt.W_TAG] = [_rt.tag_of(n, l) for l in range(len(turn_us))]
        self.written += 1
        return True


class Reader:
    """The 5090's side: makes the file, answers :meth:`get` for one sampled round."""

    def __init__(self, layers: int, seats: int, every: int, directory: Optional[str] = None):
        self.layers, self.seats, self.every = int(layers), int(seats), int(every)
        self.board = _rt.Board.create(path(directory))
        self._line: Deque[float] = collections.deque(maxlen=LINE_KEEP)
        self.missing = 0

    def get(self, round_no: int) -> Optional[Dict[int, List[int]]]:
        """{seat: its own time of every window, ns} of the sampled round, None unless every seat has handed over the whole round."""
        n = _slot(round_no, self.every)
        snap = self.board.snap(n)
        want = np.asarray([_rt.tag_of(n, l) for l in range(self.layers)])
        out = {}
        for s in range(self.seats):
            r = snap[s, : self.layers]
            if (r[:, _rt.W_TAG] != want).any() or (r[:, W_ROUND] != int(round_no)).any() or (r[:, W_TURN] <= 0).any():
                self.missing += 1
                return None
            out[s] = r[:, W_TURN].tolist()
        return out

    def note_line(self, ns: Sequence[float]) -> None:
        self._line.extend(float(v) for v in ns if v > 0)

    def line_ns(self) -> Optional[float]:
        if len(self._line) < LINE_MIN:
            return None
        v = sorted(self._line)
        return v[len(v) // 2]


def reader(layers: int, seats: int, every: int) -> Optional[Any]:
    """The clock's reader, or None (named): prices then come from the old order's samples alone."""
    try:
        r = Reader(layers, seats, every)
        logger.info("%s ON: the tier prices take the 3080s' own time a window (%d seats, every %d rounds) plus the line's share, over %s", MARK, seats, every, r.board.path)
        return r
    except Exception as exc:  # noqa: BLE001 -- an instrument never stops a boot
        logger.warning("%s OFF: %s: %s -- a forked round adds nothing to the 3080s' price", MARK, type(exc).__name__, exc)
        return None
