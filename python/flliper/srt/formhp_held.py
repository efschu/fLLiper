# SPDX-License-Identifier: Apache-2.0
"""FORMHP-HELD: who had the interpreter while the scheduler thread wanted it.

WHY. The steps behind a round's launch are counted with their longest one, and once in a while a step takes a hundred times what it needs: a checksum of 0.15 ms took 17.6, a tick of 1.6 took 27, beside rounds of 21.
Nothing computes that long in there. At its first call that lets go of the interpreter's lock another thread takes it and keeps it through one long call of its own. A recording from outside (py-spy --gil) has every
thread's share of its seconds, not who it was in that one moment, and few recordings of 20 s have such a moment in them.

WHAT. :func:`step` hears how long a step took. One that took LIMIT_S longer than it usually does is said in one line, at most one in EVERY_S (what came in between is counted there): the step, the round, how much of the time
since the round's launch this thread computed and how much the garbage collector took, the threads that computed most meanwhile, and where every thread stands that is not parked. Whoever had the lock was made to give
it up right behind his long call and wants it back: he stands in that call's line, and what he computed comes near to what is missing here. Where nobody computed that long it was a call into the driver, or one that
sleeps with the lock.

WHAT IT COSTS. A step is one comparison. Behind a launch the processor clocks of the BUSY threads that computed most lately are read (about 1 us each), once in EVERY_S those of all threads.

Third-party projects: py-spy (MIT) looks at the lock's owner from outside, stopping the process for it or reading its memory; the per-thread processor clocks (Linux) and ``sys._current_frames`` say it from inside and only when
there is something to say."""
from __future__ import annotations

import logging
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-HELD"
LIMIT_S, EVERY_S = 0.005, 1.0
BUSY, MOST = 8, 4


def _computed_s(tid: int) -> float:
    """The processor time of the thread with the kernel number ``tid``. By that number, not by ``time.pthread_getcpuclockid``: a thread that is gone is an error here, and a crash there."""
    return time.clock_gettime((~int(tid) << 3) | 6)


def _collected_s() -> float:
    gi = sys.modules.get("flliper.srt.pdflip.gc_instrument")
    return float(gi.clock_now().get("ms", 0.0)) / 1e3 if gi is not None else 0.0


def _places() -> str:
    from flliper.srt.formhp_capture_gate import thread_heads

    return thread_heads(limit=6, frames=3)


class Held:
    def __init__(self, say: Callable[..., None] = logger.warning, computed: Callable[[int], float] = _computed_s, now: Callable[[], float] = time.perf_counter):
        self.say, self.computed, self.now, self.on = say, computed, now, True
        self.usual: Dict[str, float] = {}                       # a step -> how long it takes, the outliers cut off
        self.was: Dict[int, Tuple[float, float]] = {}           # a thread's kernel number -> (when it was looked at, what it had computed by then)
        self.busy: List[int] = []
        self.round_no, self.t_round, self.gc_s = -1, now(), 0.0
        self.t_all = self.t_said = float("-inf")
        self.more, self.longest = 0, (0.0, "")

    def launched(self, round_no: int) -> None:
        """A round is on its way: from here on the steps behind it."""
        if not self.on:
            return
        try:
            now = self.now()
            self.round_no, self.t_round, self.gc_s = int(round_no), now, _collected_s()
            if now - self.t_all < EVERY_S:
                for tid in self.busy:
                    self._look(tid, now)
                return
            self.t_all, had = now, self.was
            self.was = {}
            did = {tid: self._look(tid, now) - had.get(tid, (0.0, 0.0))[1] for tid in self._threads()}
            self.busy = sorted(did, key=lambda tid: -did[tid])[:BUSY]
        except Exception as exc:  # noqa: BLE001 -- an instrument: off for good, said once, and the round goes on
            self._off(exc)

    def _threads(self) -> Dict[int, str]:
        return {int(t.native_id): t.name for t in threading.enumerate() if t.native_id}

    def _look(self, tid: int, now: float) -> float:
        try:
            s = self.computed(tid)
        except OSError:                                         # (it is gone)
            self.was.pop(tid, None)
            return 0.0
        self.was[tid] = (now, s)
        return s

    def step(self, what: str, took: float) -> None:
        """``what`` is over, behind ``took`` seconds."""
        usual = self.usual.setdefault(what, took)
        self.usual[what] = usual + (min(took, usual + LIMIT_S) - usual) / 32
        if took - usual < LIMIT_S or not self.on:
            return
        try:
            now = self.now()
            if now - self.t_said < EVERY_S:
                self.more, self.longest = self.more + 1, max(self.longest, (took, what))
                return
            self.t_said = now
            self._say(what, took, usual, now)
            self.more, self.longest = 0, (0.0, "")
        except Exception as exc:  # noqa: BLE001 -- as above
            self._off(exc)

    def _say(self, what: str, took: float, usual: float, now: float) -> None:
        me, did = threading.get_native_id(), []
        for tid, name in self._threads().items():
            try:
                at, s = self.was.get(tid, (self.t_round, 0.0))
                did.append((self.computed(tid) - s, now - at, tid, name))
            except OSError:
                pass
        did.sort(reverse=True)
        mine = next((d for d, _s, tid, _n in did if tid == me), 0.0)
        rest = [f"{name} {1e3 * d:.1f}" + (f" in {1e3 * since:.0f} ms" if since > now - self.t_round + 1e-3 else "") for d, since, tid, name in did if tid != me and d >= 5e-4][:MOST]
        self.say("%s %s took %.1f ms (usually %.1f) in round %d; %.1f ms since its launch: this thread computed %.1f, the garbage collector took %.1f, others computed: %s | not parked now: %s%s", MARK, what, 1e3 * took, 1e3 * usual,
                 self.round_no, 1e3 * (now - self.t_round), 1e3 * mine, 1e3 * (_collected_s() - self.gc_s), ", ".join(rest) or "nobody", _places(),
                 f" | {self.more} more since the last line, the longest {1e3 * self.longest[0]:.1f} ms ({self.longest[1]})" if self.more else "")

    def _off(self, exc: Exception) -> None:
        self.on = False
        self.say("%s off: %s: %s", MARK, type(exc).__name__, exc)


HELD = Held()


def launched(round_no: Any) -> None:
    HELD.launched(int(round_no or 0))


def step(what: str, took: float) -> None:
    HELD.step(what, took)
