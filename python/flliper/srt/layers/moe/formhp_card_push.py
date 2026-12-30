# SPDX-License-Identifier: Apache-2.0
"""An expert straight out of a card nobody can read into another partner card's arena row.

WHY. The 3080s are read over BAR1 by every card (``formhp_card_paths``), a V100 by none: its arena cannot be exported. What left a V100 for a faster card therefore went over the host's RAM: the V100 wrote it
into a free CPU row, the 3080 read it there. Two crossings of the memory the processor computes its experts from, a free CPU row, and two experts a scan at the most so that it stayed bearable: the hot experts of
a topic stayed on the V100s. But a V100 can WRITE a 3080's row, as the 5090 does.

HOW. Only the card that gets the expert knows when its rounds are through with the row, only the one that has it can copy. So the host posts two commands at once and the two cards settle the rest over the lane
board (``LN.LaneBoard.note`` / ``noted`` / ``said``), without a round of the host in between:

    TAKE to the 3080    the row is claimed; when the event of its last switch has passed (a round launched before that may still read the row), it says CLEAR
    OUT to the V100     waits for CLEAR, writes the fields, reads a word back over the same way, answers DONE
    TAKE                sees that DONE, asks its own scale gate, books the row as a ready copy, answers DONE

The source row stays routed until the switch, as with every load. If the one with the bytes fails, the other fails; if the row does not get clear in time, nothing is written. Once CLEAR is said, the row is the
writer's until he has answered: TAKE does not give up behind it, so nobody else can get the row while bytes may still arrive.

Third-party projects: none moves experts between GPUs of which one cannot be read (Basalt: one card and RAM; UCX / NCCL: both ends in one job, no arenas with a book). The regions, the lanes and the book are this
tree's own."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Tuple

from flliper.srt.layers.moe import formhp_bufswap_lanes as LN

#: the word lies where a FAIL's reason will (``LN.D_AUX``), and an answer is written field by field: with the number of a reason a command that has just failed would for a moment say "clear"
CLEAR = 0x434C4541
#: s until a command gives the other one up: the card that has the bytes while the row is not clear, the card that gets them while it has not said so. As long as over a landing area (``formhp_card_station.WAIT_S``, which
#: says why)
WAIT_S = 600.0


def pack(seat: int, row: int, seq: int) -> int:
    """The other command, in one word: its seat, the row it is about, its number."""
    if not (0 <= int(seat) < 1 << 6 and 0 <= int(row) < 1 << 24 and 0 < int(seq) < 1 << 32):
        raise LN.LaneError(f"seat {seat}, row {row}, command {seq} do not fit one word")
    return (int(seat) << 56) | (int(row) << 32) | int(seq)


class Others:
    """The loader's "ring" of the two commands: no bytes, the offset IS the other command."""

    def __len__(self) -> int:
        return 1 << 62

    def __getitem__(self, s: Any) -> Tuple[int, int, int]:
        v = int(s.start)
        return v >> 56, (v >> 32) & 0xFFFFFF, v & 0xFFFFFFFF


class Out:
    """The writer's side, asked by the lane's poll. ``copy(seat, row)`` issues the writes -> an event (None = they are through)."""

    def __init__(self, board: LN.LaneBoard, other: Tuple[int, int, int], copy: Callable[[int, int], Any]):
        self.board, self.other, self.copy, self.ev, self.gone, self.why = board, other, copy, None, False, ""
        self.t0 = time.monotonic()

    def query(self) -> bool:
        if self.why:
            return True
        if self.gone:
            return self.ev is None or bool(self.ev.query())
        seat, row, seq = self.other
        if self.board.noted(seat, seq) == CLEAR:
            try:
                self.ev = self.copy(seat, row)
            except LN.NotThrough as exc:                      # (the other card's row stays its command's: neither of the two is answered)
                self.ev = LN.Never(exc)
            except Exception as exc:  # noqa: BLE001 -- answered FAIL, and so is the other command
                self.why = f"{type(exc).__name__}: {exc}"
                return True
            self.gone = True
            return self.ev is None
        if self.board.said(seat, seq) != LN.PENDING:
            self.why = f"seat {seat} has given up command {seq}"
        elif time.monotonic() - self.t0 > WAIT_S:
            self.why = f"row {row} of seat {seat} is not clear after {WAIT_S:.0f} s"
        return bool(self.why)


class Take:
    """The side that gets the row: command ``seq`` of ``seat``. ``clear()`` = no round of this card reads the row any more."""

    def __init__(self, board: LN.LaneBoard, seat: int, seq: int, other: Tuple[int, int, int], clear: Callable[[], bool]):
        self.board, self.seat, self.seq, self.other, self.clear, self.open, self.why = board, int(seat), int(seq), other, clear, False, ""
        self.t0 = time.monotonic()

    def query(self) -> bool:
        if self.why:
            return True
        seat, _row, seq = self.other
        st = self.board.said(seat, seq)
        if st == LN.FAIL:
            self.why = f"seat {seat} did not write it"
        elif st == LN.DONE:
            return True
        elif not self.open:
            if self.clear():
                self.open = True
                self.board.note(self.seat, self.seq, CLEAR)
            elif time.monotonic() - self.t0 > WAIT_S:
                self.why = f"a round still reads the row after {WAIT_S:.0f} s"
        return bool(self.why)


class Kept:
    """The commands under way of one loader, by their numbers: what became of one is asked when it is booked."""

    def __init__(self) -> None:
        self.by: Dict[int, Any] = {}
        self.done = 0

    def add(self, seq: int, x: Any) -> Any:
        self.by[int(seq)] = x
        return x

    def settle(self, seq: int) -> None:
        """Raises where the command came to nothing (the lane answers FAIL)."""
        x = self.by.pop(int(seq), None)
        if x is None or x.why:
            raise LN.LaneError(x.why if x is not None else f"command {seq} is not under way", aux=getattr(x, "aux", 0))
        self.done += 1
