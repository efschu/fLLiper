# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PASS-END (qwen-1226): what the host does behind the last expert window of a prompt pass, while no card has anything to do.

WHY. Behind the last answer of a wide pass the 5090 stood 28 ms before the window closed (5ef74690f2, FORMHP-PFLINE, the middle of 63 passes of 14 000 to 16 384 rows), a pass of 700 to 3 000 rows 7 to 12: the host
gave some 6 500 leased records back one by one, looked at the headers of 768 answers one by one, sorted their arrivals, counted the routed rows layer by layer. All of it is bookkeeping; none of it needs the
card to wait.

WHAT.
* The records' slots go back window by window, while the thread is ahead of the cards anyway (formhp_pf_relief.settle_some, FormStore.release_many).
* The counts of the pass are on the card once its last window is classified. They come over beside the compute stream (:class:`Counts`), and the host works through them while the last answers are still
  on their way.
* The headers and the arrivals are looked at in one piece (:func:`heads_right`, :func:`arrivals`, :func:`pass_rows`). A header that is not what it should be sends the exchange through its old loop: the
  loop says by name what is wrong.
* The rows a tier computed (FORMHP-PFTIER) are summed over the layers at once (:func:`by_tier`).

What is checked, counted and said is the same. ``FLLIPER_FORMHP_PASS_END=0`` (also in the switch file) = one after the other behind the last answer, as before. The line FORMHP-PREFILLCLOCK says what the end took on
the host: ``pass_end=counts:<ms>,heads:<ms>`` and how much of it lay behind the card's last work (``dry:<ms>``).

Fremdprojekte: none has these windows; numpy does the work."""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-PASS-END"
ENV = "FLLIPER_FORMHP_PASS_END"


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


# ---- the answers ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Answers(NamedTuple):
    """The columns of a round's links (formhp_exchange: one tuple an answer, in the order they were queued)."""

    layer: np.ndarray
    chunk: np.ndarray
    seat: np.ndarray
    peer: Tuple[Any, ...]
    link: Tuple[Any, ...]
    seq: np.ndarray
    count: np.ndarray
    compact: np.ndarray
    hrow: np.ndarray


def answers(links: Sequence[Tuple[Any, ...]]) -> Answers:
    layer, chunk, seat, peer, link, _base, seq, count, compact, hrow, _nd, _isz = zip(*links)
    i = lambda v: np.array(v, dtype=np.int64)  # noqa: E731
    return Answers(i(layer), i(chunk), i(seat), peer, link, i(seq), i(count), np.array(compact, dtype=bool), i(hrow))


def heads_right(a: Answers, heads: np.ndarray, stride: int) -> bool:
    """Does every whole answer carry its window, its piece and a length it may have? (``heads`` = the header rows, int32.) A compact answer says more: it goes through the exchange's loop."""
    use = (a.hrow >= 0) & ~a.compact
    if not use.any():
        return True
    w = heads[a.hrow[use]].astype(np.int64) & 0xFFFFFFFF
    return bool((w[:, 0] == a.seq[use]).all() and (w[:, 1] == a.chunk[use]).all() and (w[:, 3] >= 1).all() and (w[:, 3] <= int(stride)).all())


def _seats_a_piece(a: Answers) -> int:
    """How many seats answered every piece, where every piece has the same ones in the same order, one behind the other; 0 = the pass is not that even."""
    key = a.layer * (1 << 20) + a.chunk
    n = int((key == key[0]).sum())
    if len(key) % n:
        return 0
    k, s = key.reshape(-1, n), a.seat.reshape(-1, n)
    return n if (k == k[:, :1]).all() and (s == s[0]).all() and len(np.unique(k[:, 0])) == len(k) else 0


class Landed(NamedTuple):
    pieces: int
    spread_ms: float
    seats: Tuple[int, ...]
    last: Dict[int, int]
    first_not_seat0: int


def arrivals(a: Answers, ms: Sequence[float]) -> Optional[Landed]:
    """``ms`` = when each answer was there on the card. Per piece: how long the last seat came behind the first, whose was the last. None = the pass is not even (:func:`_seats_a_piece`)."""
    n = _seats_a_piece(a)
    if not n:
        return None
    t = np.asarray(ms, dtype=np.float64).reshape(-1, n)
    seats = tuple(int(s) for s in a.seat[:n])
    at, first = t.argmax(1), t.argmin(1)
    return Landed(len(t), float((t.max(1) - t.min(1)).sum()), seats, {seats[i]: int(c) for i, c in enumerate(np.bincount(at, minlength=n)) if c}, int((first != 0).sum()))


def pass_rows(a: Answers) -> Optional[Tuple[int, int]]:
    """(rows of the longest layer, pieces) of the pass; None = not even."""
    n = _seats_a_piece(a)
    if not n:
        return None
    layer, count = a.layer[::n], a.count[::n]
    return int(np.bincount(layer, weights=count).max()), len(layer)


# ---- the counts ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def by_tier(counts: np.ndarray, tiers: np.ndarray, host: int, cold: int) -> Tuple[Dict[int, int], np.ndarray, np.ndarray]:
    """``counts`` / ``tiers`` ``[layers, experts]``. -> (tier -> routed rows, every tier an expert of these layers lies on), the rows of each expert of the host card that had one, of each in host RAM."""
    t, c = tiers.astype(np.int64).ravel(), counts.ravel()
    there, sums = np.bincount(t), np.bincount(t, weights=c)
    return {int(k): int(sums[k]) for k in np.flatnonzero(there)}, c[(t == host) & (c > 0)], c[(t == cold) & (c > 0)]


class Counts:
    """The stats block of a pass (one row a window, formhp_pfcpp) and the card's tier tables on their way to the host beside the compute stream: into pinned memory of their own, no memory of the card."""

    def __init__(self) -> None:
        self._pins: Tuple[Any, ...] = ()
        self._round, self._event, self._said = -1, None, False

    def send(self, round_no: int, tensors: Sequence[Any], stream: Any) -> bool:
        """Behind the classification of the last window, on the compute stream: ``stream`` (one the window has at hand: its requests' own) takes ``tensors`` over. Nothing is waited for."""
        import torch

        self._round, self._event = -1, None
        if stream is None or any(t is None or not getattr(t, "is_cuda", False) for t in tensors) or torch.cuda.is_current_stream_capturing():
            return False
        try:
            if [(p.shape, p.dtype) for p in self._pins] != [(t.shape, t.dtype) for t in tensors]:
                from flliper.srt.formhp_capture_gate import gated_pin

                self._pins = tuple(gated_pin(torch.empty, tuple(t.shape), dtype=t.dtype, what="formhp_pass_end.counts") for t in tensors)
            behind = torch.cuda.Event()
            behind.record()
            with torch.cuda.stream(stream):
                stream.wait_event(behind)
                for pin, t in zip(self._pins, tensors):
                    pin.copy_(t, non_blocking=True)
                    t.record_stream(stream)             # (the block is dropped at the next pass's first window)
                here = torch.cuda.Event()
                here.record()
            self._round, self._event = int(round_no), here
            return True
        except Exception as exc:  # noqa: BLE001 -- the counts come over the compute stream, behind the last answer, as before
            if not self._said:
                self._said = True
                logger.warning("%s the counts could not be sent beside the compute stream (%s: %s): they are read behind the last answer", MARK, type(exc).__name__, exc)
            return False

    def take(self, round_no: int) -> Optional[Tuple[Any, ...]]:
        """What was sent in round ``round_no``, on the host (copies of its own), or None = nothing was. Waits for the copies alone, not for what the compute stream still has to do; a partner that is gone is
        the round's watchdog's: it lets the card go on and the round's end raises."""
        if self._event is None or self._round != int(round_no):
            return None
        ev, self._event = self._event, None
        ev.synchronize()
        return tuple(p.clone() for p in self._pins)
