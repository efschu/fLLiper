# SPDX-License-Identifier: Apache-2.0
"""formhp_pdv100_load -- when the two V100s of the prefill group compute: both at once, stage 2 softer beside stage 1, or one after the other.

What happened on 22.12.: both V100s fell off the bus (Xid 79, their links x0, no presence) within 0.4 s of the first moment both computed at once in that
run (stage 1's second pass, stage 2's first), with pieces of 29 434 rows; 07.11. a parallel bench did the same. 188 such overlaps with pieces of 8 192
rows had gone well since 21.12. (up to 615 W together, 300 W set a card). The RTX 5090 on the same switch as one of them stayed. The supply, the
one thing both V100s share, was suspected and never proven.
The rule made of it, never both, holds no more: both at once is the default, the two other modes are switches.

THE MARK. ``<group>/load.mark``: 64 bytes a stage, each stage writes only its own -- its pid, whether its card computes, whether it is throttled, how
many passes (stage 1's manifests) it is through with. A mark of a process that is gone counts as "does not compute". Every wait on the peer is bounded and named.

THE MODES (``FLLIPER_PDV100_LOAD`` at the process's start; one word in ``<group>/load.mode`` goes over it at the next pass, no restart). A word that is
none of the three is the default.
* ``free``, the default: both at once, neither card waits for the other.
* ``soft``: stage 2 beside a computing stage 1 starts with pieces an eighth as long and grows to whole pieces over ``RAMP_S``, and after
  every piece it rests as long as the piece ran (``DUTY`` = one half). Alone it runs as before. Stage 2 has ~1.3 s of work a pass of stage 1's ~5.3 s
  (59k, k = 32), so its half speed costs the job nothing -- and nothing at the end: stage 1 is through by then. A stage 1 that starts while stage 2 is at
  full speed (a new job behind an old one's last chunk) says so first and waits until stage 2 is throttled (one or two pieces, <= ``ANNOUNCE_S``).
* ``alone``: never both: stage 1 starts a pass only when stage 2 is through with every chunk it was given; there is no "after a while beside it": a stage 2
  that does not get through fails the pass's jobs (rank 0 computes them) and the group sets its own hold (:class:`LoadTimeout`).
In the last two stage 2 checks its kernels and warms up behind stage 1, too.

The card's queue is the host's to pace: stage 2 may be at most ``BACKLOG`` pieces ahead of its card (else seconds of work are queued before it could see
stage 1 start); that costs no idle time, the next piece is always waiting. The arithmetic is the same: a piece is a piece at any length (the GDP state and
the rows carry over, the experts are row by row), the planner prices the mode (:func:`pipeline_ms`)."""
from __future__ import annotations

import mmap
import os
import struct
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

MARK = "PDV100-LOAD"
MODES = ("soft", "alone", "free")
DEFAULT = "free"
ENV = "FLLIPER_PDV100_LOAD"
DUTY = 0.5                 # the share of the time stage 2's card computes beside a computing stage 1
RAMP_S = 0.4               # stage 2's way from an eighth of a piece to whole ones
SMALL = 8
ROW_STEP = 256             # a shortened piece is a multiple of it
ANNOUNCE_S = 0.5           # the longest stage 1 waits for a computing stage 2 to be throttled
ALONE_S = 120.0            # the longest stage 1 waits for stage 2's end in mode alone (then LoadTimeout)
BACKLOG = 2
REST_MAX_S = 0.5           # the longest single rest
_REC = struct.Struct("<qqqq")            # pid, computing, throttled, passes finished
_STAGES = {"s1": 0, "s2": 1}


class LoadTimeout(RuntimeError):
    """Mode alone: stage 2 did not get through with its chunks -- stage 1 does not start beside it."""


def mode_of(root: str, env=None) -> str:
    """The mode now: ``<group>/load.mode`` over the environment over :data:`DEFAULT`; an unknown word is the default."""
    w = ""
    try:
        with open(os.path.join(root, "load.mode")) as f:
            w = f.read(32).strip().lower()
    except OSError:
        pass
    w = w or str((os.environ if env is None else env).get(ENV, "") or "").strip().lower()
    return w if w in MODES else DEFAULT


def slow_factor(mode: str) -> float:
    """What stage 2's pass beside stage 1 takes, in multiples of its own time."""
    return 1.0 / DUTY if mode == "soft" else 1.0


def pipeline_ms(a: Sequence[float], b: Sequence[float], mode: str = "free") -> float:
    """A job's time from stage 1's first pass to stage 2's last: ``a`` / ``b`` = the stages' passes in ms, each at full speed. free: every pass of stage 1
    but the first runs beside stage 2's pass before it; soft: the same with stage 2 at its share; alone: one after the other."""
    n = len(a)
    if mode == "alone":
        return float(sum(a) + sum(b))
    f = slow_factor(mode)
    return float(a[0] + sum(max(a[j + 1], f * b[j]) for j in range(n - 1)) + b[-1])


class LoadMark:
    """One stage's side of the mark."""

    def __init__(self, path: str, role: str, now: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.me = _STAGES[role]
        self.role, self.now, self.sleep = role, now, sleep
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if os.fstat(fd).st_size < 128:
                os.ftruncate(fd, 128)
            self.m = mmap.mmap(fd, 128)
        finally:
            os.close(fd)
        self._alive: Dict[int, Any] = {}
        self._put(0, 0, 0)

    def _put(self, computing: int, throttled: int, done: int) -> None:
        self.computing, self.throttled, self.finished = int(computing), int(throttled), int(done)
        _REC.pack_into(self.m, 64 * self.me, os.getpid(), self.computing, self.throttled, self.finished)

    def _peer(self):
        pid, comp, thr, done = _REC.unpack_from(self.m, 64 * (1 - self.me))
        return int(pid), int(comp), int(thr), int(done)

    def _runs(self, pid: int) -> bool:
        """Is the peer's process there (asked at most once a second)?"""
        if pid <= 0:
            return False
        t = self.now()
        got = self._alive.get(pid)
        if got is None or t - got[0] > 1.0:
            try:
                os.kill(pid, 0)
                ok = True
            except ProcessLookupError:
                ok = False
            except PermissionError:
                ok = True
            got = self._alive[pid] = (t, ok)
        return got[1]

    # -- my side --------------------------------------------------------------------------------------------------------------------------
    def compute(self, on: bool) -> None:
        if int(on) != self.computing or not on:
            self._put(int(on), self.throttled if on else 0, self.finished)

    def throttle(self, on: bool) -> None:
        if int(on) != self.throttled:
            self._put(self.computing, int(on), self.finished)

    def done(self, passes: int) -> None:
        """Every pass below ``passes`` is computed (or dropped). Passes, not link slots: a slot nobody's manifest names (what a failed job left) is taken
        only with the next chunk -- stage 1 would wait for it for ever."""
        self._put(self.computing, self.throttled, int(passes))

    # -- the peer -------------------------------------------------------------------------------------------------------------------------
    def peer_computes(self) -> bool:
        pid, comp, _t, _d = self._peer()
        return bool(comp) and self._runs(pid)

    def wait(self, until: Callable[[], bool], limit_s: float, step_s: float = 0.002, stop: Optional[Callable[[], bool]] = None) -> Optional[float]:
        """-> the seconds waited, None = ``limit_s`` passed without it."""
        t0 = self.now()
        while not until():
            if self.now() - t0 >= limit_s:
                return None
            if stop is not None and stop():
                break
            self.sleep(step_s)
        return self.now() - t0

    def announce(self, mode: str, seq: int, log: Callable[[str], None], stop: Optional[Callable[[], bool]] = None) -> float:
        """Stage 1 before its pass ``seq`` (all before it are handed over) -> the ms it waited. Its own mark says "computes" when this returns."""
        if mode == "alone":
            def through() -> bool:
                pid, comp, _t, d = self._peer()
                return not self._runs(pid) or (d >= int(seq) and not comp)
            w = self.wait(through, ALONE_S, stop=stop)
            if w is None:
                raise LoadTimeout(f"{MARK} s1: stage 2 is not through with pass {int(seq) - 1} after {ALONE_S:.0f} s (finished {self._peer()[3]}): no pass beside it")
            self.compute(True)
            return 1000.0 * w
        self.compute(True)                                      # said first: a computing stage 2 sees it at its next piece
        if mode != "soft":
            return 0.0

        def calm() -> bool:
            pid, comp, thr, _d = self._peer()
            return not comp or bool(thr) or not self._runs(pid)
        w = self.wait(calm, ANNOUNCE_S, step_s=0.0005, stop=stop)
        if w is None:
            log(f"{MARK} s1: stage 2 computes on at full speed {ANNOUNCE_S:.1f} s after stage 1 announced its pass -- the pass starts")
            w = ANNOUNCE_S
        return 1000.0 * w

    def close(self) -> None:
        try:
            self._put(0, 0, self.finished)
            self.m.close()
        except (ValueError, BufferError):
            pass


class Pacer:
    """Stage 2's pieces beside a computing stage 1 (``V100Kernels.pace``: :func:`formhp_pdv100_block.block_forward` asks :meth:`rows` for the next
    piece's length and calls :meth:`after` when the piece is queued). ``record`` -> a mark in the card's queue, ``reached(mark)`` -> has the card passed it."""

    def __init__(self, mark: LoadMark, record: Callable[[], Any], reached: Callable[[Any], bool], duty: float = DUTY, ramp_s: float = RAMP_S):
        self.mark, self.record, self.reached = mark, record, reached
        self.duty, self.ramp_s = float(duty), float(ramp_s)
        self.mode = "free"
        self.whole = False                                      # this pass's pieces may not be cut (a routed-only pass: the routing is the chunk's)
        self.queue: List[Any] = []
        self.begin("free")

    def begin(self, mode: str) -> None:
        """A pass begins."""
        self.mode, self.whole = mode, False
        self.since: Optional[float] = None                      # stage 2 is throttled since then (None: it runs alone)
        self.last = self.mark.now()                             # the card had nothing of ours to do from here on
        self.rest_ms, self.pieces = 0.0, 0
        self.queue.clear()

    def _drain(self, keep: int) -> None:
        while len(self.queue) > keep:
            ev = self.queue.pop(0)
            while not self.reached(ev):
                self.mark.sleep(0.0003)

    def _beside(self) -> bool:
        """Does stage 1 compute now? The change is taken here: throttled -> the card's queue runs empty first, the mark says so."""
        if self.mode != "soft":
            return False
        on = self.mark.peer_computes()
        if on and self.since is None:
            self.mark.throttle(True)
            self._drain(0)
            self.since = self.last = self.mark.now()
        elif not on and self.since is not None:
            self.since = None
            self.mark.throttle(False)
        return on

    def _way(self) -> float:
        """0 .. 1 along the ramp."""
        return 1.0 if self.since is None or self.ramp_s <= 0 else min(1.0, (self.mark.now() - self.since) / self.ramp_s)

    def rows(self, full: int) -> int:
        """The next piece's rows (``full`` = the whole piece)."""
        full = int(full)
        if not self._beside() or self.whole:
            return full
        f = self._way()
        if f >= 1.0:
            return full
        return max(1, min(full, max(full // SMALL, int(full * f)) // ROW_STEP * ROW_STEP or min(full, ROW_STEP)))

    def after(self) -> None:
        """A piece is in the card's queue."""
        if self.mode != "soft":
            return
        self.pieces += 1
        self.queue.append(self.record())
        if not self._beside():
            self._drain(BACKLOG)
            self.last = self.mark.now()
            return
        self._drain(0)
        ran = max(0.0, self.mark.now() - self.last)
        share = self.duty * max(0.3, self._way())               # the first pieces rest longer
        rest = min(REST_MAX_S, ran * (1.0 / share - 1.0))
        t0 = self.mark.now()
        while self.mark.now() - t0 < rest and self.mark.peer_computes():       # stage 1 through: no reason to rest on
            self.mark.sleep(min(0.002, rest))
        self.last = self.mark.now()
        self.rest_ms += 1000.0 * (self.last - t0)
