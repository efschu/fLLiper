"""FORMHP-ROUNDTRAIN (v100-1224): how long EACH decode round took on the card, and the experts that were sent on their way beside it. One line every 64 rounds, nothing else.

WHY. DECODE-HOST-SPLIT gives the middle and the longest of 64 rounds. At the Qwen the log had every round of the C++ run by itself, and only that showed it (24.12.2026, three starts, 82 exchanges): the round behind
an exchange of experts takes 0.17 to 0.20 ms longer for every expert that moves -- 29 ms instead of 14 with 94 of them, every eleventh round, 8 to 14 % of the decode time of one session. The Nano exchanges experts,
too, and its rounds are half as long: whether it pays the same price stood in no line.

THE LINE. ``rounds=a..b``, ``ms=`` one number a round in order (the card's clock: from the end of the round before it, or from its own draft, to its end; ``-`` = not read), ``sent=`` the copies between the 5090 and a
partner by the round the host was launching when they were handed to the copy engine: ``7190:0v23`` = 23 experts down to seat 0, ``^`` = up. The host is a round or two ahead of the card, so the copies of round r lie
beside r-1 or r-2. ``mid`` = the middle, ``over`` = the share of the time that lies above 1.25 x the middle.

It costs the host a dictionary entry a round and one line of text every 64."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-ROUNDTRAIN"
ROUNDS = 64
SLOW = 1.25


class RoundTrain:
    def __init__(self) -> None:
        self.at = -1                                              # the decode round the host is launching
        self.ms: Dict[int, Optional[float]] = {}
        self.sent: List[Tuple[int, int, bool, int]] = []

    def opened(self, round_id: int) -> None:
        self.at = int(round_id)

    def copies(self, seat: int, down: bool, n: int) -> None:
        """``n`` experts were handed to the copy engine, from the 5090 to partner ``seat`` (``down``) or back."""
        if n > 0:
            self.sent.append((self.at, int(seat), bool(down), int(n)))
            if len(self.sent) > 4096:                             # nobody counts rounds here (no decode for a long time): never a growing list
                del self.sent[:2048]

    def round(self, round_id: int, ms: Optional[float], rank: int = 0) -> None:
        """The card's time for one round, in the order the rounds are read."""
        self.ms[int(round_id)] = None if ms is None or not ms > 0.0 else float(ms)
        if len(self.ms) >= ROUNDS:
            logger.info(self.line(rank))
            last = max(self.ms)
            self.ms = {}
            self.sent = [s for s in self.sent if s[0] > last]

    def line(self, rank: int = 0) -> str:
        rs = sorted(self.ms)
        known = sorted(v for v in self.ms.values() if v is not None)
        mid = known[len(known) // 2] if known else 0.0
        over = sum(v - mid for v in known if v > SLOW * mid) / sum(known) if known else 0.0
        sent = ",".join(f"{r}:{seat}{'v' if down else '^'}{n}" for r, seat, down, n in self.sent if r <= rs[-1]) or "-"
        return (f"{MARK} rank={rank} rounds={rs[0]}..{rs[-1]} mid={mid:.2f} over={100.0 * over:.0f}% ms=" + ",".join("-" if self.ms[r] is None else f"{self.ms[r]:.1f}" for r in rs)
                + f" sent={sent} (each round's time on the card in order; sent = experts handed to the copy engine while the host launched that round, seat, v = from the 5090, ^ = to it)")


#: the scheduler thread's (rounds and exchanges are both its work)
TRAIN = RoundTrain()
