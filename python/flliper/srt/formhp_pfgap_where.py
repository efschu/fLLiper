# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 FORMHP-PFGAP-WHERE: what the scheduler thread does between two pieces of a prompt.

WHY. The Qwen's cards stand 220 ms (median of 45, 9a82c284cd) between two 14k-row pieces, the 95B's 86. FORMHP-PFGAP names spans -- tick, fit, prep --, and the span that costs most and
varies most (prepare_for_extend's allocation: 1 ms, 30 ms, 535 ms) says nothing about itself; a third of the gap lies in the pass, in front of its first expert layer, in no span at all.

WHAT. From the end of a wide piece to the first expert layer of the next one a second thread looks every few ms where the scheduler thread stands (``sys._current_frames``, the way of py-spy from
inside: py-spy itself hung on this process). The looks are added up over the gaps and said in two lines after GAPS of them or a minute, by a thread of their own beside the next
piece: the share of each step of the loop with the chains of functions the time was spent in, and the same looks as a tree (95B, 24.12.: the fourteen longest chains named 28 of 63 ms, the rest lay
in chains below 1 ms each -- the tree says which function above them they have in common). A look needs the interpreter's lock for ~20 us, two hundred a second while a gap is open, none at any other time. ``FLLIPER_FORMHP_PFGAP_WHERE=0`` = off.

qwen-1224: the sums do not say what came before what, nor what stands behind a wait for the card. The gap behind a pass that is written down (``FLLIPER_FORMHP_PFLINE_DUMP``, formhp_pf_line) is written down as
well: a look every ms, each with the whole chain from the loop down and the thread's own processor time, in the order they were taken (``pf-gap-<time>-<round>-r0.json`` beside the pass's files; its clock is the
marks' own). Time that passes without processor time is a wait: for the card where the chain ends in a call to it, for the interpreter's lock anywhere else.

v100-1226: the same looks in front of a NEW prompt's first piece, in lines of their own (``FORMHP-PFGAP-WHERE front gaps=``): from the beginning of the scheduler's pass that takes the prompt in to its first
expert layer. In 1 671 of them on 39cf3cfaa7 the scheduler alone took 309 ms (median), more than between two pieces, and the spans name half of it.

Fremdprojekte: py-spy (MIT) hangs on this process; viztracer / yappi trace every call (a gap has 10^5); the standard library's faulthandler prints one stack, it does not add up."""
from __future__ import annotations

import collections
import logging
import os
import sys
import threading
import time
from typing import Any, Counter, Deque, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFGAP-WHERE"
ENV = "FLLIPER_FORMHP_PFGAP_WHERE"
PERIOD_S = 0.004
FINE_S = 0.001          # ... in a gap that is written down
WIDE = 4096             # rows: a piece of a long prompt, not a small prompt of its own
FRONT_ROWS = 1024       # rows: a new prompt whose first piece is shorter is a question's (FORMHP-SHORT-REST)
GAPS, EVERY_S = 12, 60.0
LONGEST_S = 3.0         # a longer pause is no gap between two pieces of one prompt
CHAINS, DEPTH = 14, 5
TREE_MS, TREE_SAME = 0.6, 0.9        # ms a gap: what the tree names; a function that spent this share of its time in one other stands in front of it (a>b)


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


class Where:
    def __init__(self, what: str = "", between: str = "between two wide pieces of a prompt") -> None:
        self.what, self.between = what, between
        self._go, self._thread, self._ident = threading.Event(), None, 0
        self._t0 = 0.0
        self._now: List[Tuple[float, str, str, Tuple[str, ...], Any]] = []
        self._round = -1                                                     # the pass in front of this gap, where it is written down
        self._out: Deque[Tuple[int, float, float, List[Tuple[float, str, str, Tuple[str, ...], Any]]]] = collections.deque(maxlen=8)
        self.steps: Counter[str] = collections.Counter()
        self.chains: Counter[str] = collections.Counter()
        self.paths: Counter[Tuple[str, ...]] = collections.Counter()
        self.gaps: List[float] = []
        self._said = time.monotonic()

    def open(self) -> None:
        """The scheduler thread, behind a wide piece."""
        self._ident, self._now, self._t0, self._round = threading.get_ident(), [], time.perf_counter(), _written_down()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._look, name="formhp-pfgap-where", daemon=True)
            self._thread.start()
        self._go.set()

    def close(self, wide: bool) -> None:
        """The scheduler thread, in front of the next piece's first expert layer."""
        if not self._go.is_set():
            return
        t, looks, written = time.perf_counter() - self._t0, self._now, self._round
        self._now, self._round = [], -1
        if written >= 0 and t <= LONGEST_S:
            self._out.append((written, self._t0, t, looks))                  # the looking thread writes it
        self._go.clear()
        if not wide or t > LONGEST_S:
            return
        last = self._t0
        for at, step, chain, path, _all in looks:                            # a look stands for the time since the one before it
            self.steps[step] += (at - last) * 1e3
            self.chains[chain] += (at - last) * 1e3
            self.paths[path] += (at - last) * 1e3
            last = at
        self.steps["-"] += max(0.0, (self._t0 + t - last) * 1e3)
        self.gaps.append(t * 1e3)
        if len(self.gaps) >= GAPS or time.monotonic() - self._said > EVERY_S:
            threading.Thread(target=say, args=(self.gaps, self.steps, self.chains, self.paths, self.what, self.between), name="formhp-pfgap-say", daemon=True).start()
            self.gaps, self.steps, self.chains, self.paths, self._said = [], collections.Counter(), collections.Counter(), collections.Counter(), time.monotonic()

    def _look(self) -> None:
        while True:
            self._write_down()
            self._go.wait()
            time.sleep(PERIOD_S if self._round < 0 else FINE_S)
            if not self._go.is_set():
                continue
            self._one(self._now, self._round >= 0)

    def _one(self, now: List[Any], fine: bool) -> None:
        """One look. In a function of its own (ds41-1227): a name that holds the frame beyond the look holds, once the looked-at functions have returned, every local of the whole stack above it. The last look in
        front of a prompt lies in its first piece, and the loop kept it until the next prompt: 683 MiB of a first piece of 7 767 rows (its four streams and its embedding rows, DeepSeek-V4.1), through all the
        other pieces and the answer -- the pass pool grew by them, and start 44 died of it (27.12.)."""
        f = sys._current_frames().get(self._ident)
        if f is not None:
            now.append((time.perf_counter(), *place(f), (whole(f), _cpu_s(self._ident)) if fine else None))

    def _write_down(self) -> None:
        while self._out:
            n, t0, t, looks = self._out.popleft()
            from flliper.srt import formhp_pf_line as pl

            first = next((a[1] for _t, _s, _c, _p, a in looks if a), 0.0)
            pl.write(0, n, {"behind": n, "t0": t0, "ms": round(t * 1e3, 3), "looks": [[round((at - t0) * 1e3, 3), a[0], round((a[1] - first) * 1e3, 3)] for at, _s, _c, _p, a in looks if a]}, what="gap")


def _written_down() -> int:
    """The round of the wide pass that just ended, where the switch file asked for its marks; -1 = an ordinary one."""
    pl = sys.modules.get("flliper.srt.formhp_pf_line")
    ln = pl._LINE["obj"] if pl is not None else None
    return int(ln.round_no) if ln is not None and ln.dump else -1


def _cpu_s(ident: int) -> float:
    """The processor time that thread has used, seconds; -1 = the system does not say."""
    try:
        return time.clock_gettime(time.pthread_getcpuclockid(ident))
    except (OSError, AttributeError, ValueError):
        return -1.0


def whole(f: Any) -> str:
    """Every function of this package from the scheduler's loop down to where the thread stands, and the innermost one whoever it belongs to, with its line."""
    names, line = [], ""
    while f is not None and len(names) < 60:
        c = f.f_code
        if not names:
            line = f"{os.path.basename(c.co_filename)}:{f.f_lineno}"
        if "flliper" in c.co_filename or not names:
            names.append(c.co_name)
        if c.co_name.startswith("event_loop"):
            break
        f = f.f_back
    return ">".join(reversed(names)) + "@" + line


def place(f: Any) -> Tuple[str, str, Tuple[str, ...]]:
    """(the function the scheduler's loop had called, the innermost functions of this package outermost first with the line the innermost stands at, all of them from the loop inwards and that line)"""
    names: List[str] = []
    step, line = "", ""
    while f is not None:
        c = f.f_code
        if "flliper" in c.co_filename or not names:
            if not names:
                line = f"{os.path.basename(c.co_filename)}:{f.f_lineno}"
            names.append(c.co_name)
        if c.co_name.startswith("event_loop"):
            step = names[-2] if len(names) > 1 else c.co_name
            break
        f = f.f_back
    way = names[:-1] if step and len(names) > 1 else names
    return step or (names[-1] if names else "?"), ">".join(reversed(names[:DEPTH])) + "@" + line, (*reversed(way), "@" + line)


def tree(paths: Counter[Tuple[str, ...]], n: int) -> str:
    """``function ms(what it called, the longest first)``, ms a gap; what stays below TREE_MS is not named: a function's own time and such small ones are what its brackets leave of it."""
    ms: Counter[Tuple[str, ...]] = collections.Counter()
    below: Dict[Tuple[str, ...], Set[Tuple[str, ...]]] = collections.defaultdict(set)
    for path, v in paths.items():
        for i in range(len(path)):
            ms[path[:i + 1]] += v / n
            below[path[:i]].add(path[:i + 1])

    def named(at: Tuple[str, ...]) -> List[Tuple[str, ...]]:
        return sorted((k for k in below.get(at, ()) if ms[k] >= TREE_MS), key=lambda k: -ms[k])

    def text(at: Tuple[str, ...]) -> str:
        name, v, kids = at[-1], ms[at], named(at)
        while len(kids) == 1 and ms[kids[0]] >= TREE_SAME * ms[at]:
            at = kids[0]
            name, kids = f"{name}>{at[-1]}", named(at)
        return f"{name} {v:.1f}" + (f"({' '.join(map(text, kids))})" if kids else "")

    return " ".join(map(text, named(())))


def say(gaps: List[float], steps_: Counter[str], chains_: Counter[str], paths: Counter[Tuple[str, ...]], what: str = "", between: str = "between two wide pieces of a prompt") -> None:
    try:
        g, n = sorted(gaps), max(1, len(gaps))
        steps = ",".join(f"{k}:{v / n:.0f}" for k, v in steps_.most_common(6))
        chains = " | ".join(f"{v / n:.1f} {k}" for k, v in chains_.most_common(CHAINS))
        head = f"{MARK} {what}gaps={len(g)} gap_ms_med={g[len(g) // 2] if g else 0:.0f}"
        logger.info("%s max=%.0f steps_ms=%s chains_ms= %s (scheduler thread %s, looked at every %.0f ms; ms a gap; steps = the function the loop had called, - = behind the "
                    "last look; a chain = the innermost %d functions)", head, g[-1] if g else 0, steps or "-", chains or "-", between, PERIOD_S * 1e3, DEPTH)
        logger.info("%s tree_ms= %s (the same looks: function ms(what it called); from %.1f ms a gap)", head, tree(paths, n) or "-", TREE_MS)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        _note(exc)


_W: Optional[Where] = None
_F: Optional[Where] = None


def front(sched: Any) -> None:
    """The scheduler's pass begins (formhp_pfgap.begin): does it take a new prompt in? Asked again at the next pass, the gap begins there. Never raises."""
    global _F
    try:
        if not getattr(sched, "waiting_queue", None) or getattr(sched, "chunked_req", None) is not None or not on():
            return
        if _F is None:
            _F = Where("front ", "in front of a new prompt's first piece")
        _F.open()
    except Exception as exc:  # noqa: BLE001
        _note(exc)


def piece_done(rows: int) -> None:
    """PrefillClock.end_window. Never raises: an instrument."""
    global _W
    try:
        if int(rows) < WIDE or not on():
            return
        if _W is None:
            _W = Where()
        _W.open()
    except Exception as exc:  # noqa: BLE001
        _note(exc)


def piece_begins(rows: int) -> None:
    """PrefillClock.begin_window: this round's first expert layer. Never raises."""
    if _W is None and _F is None:
        return
    try:
        if _F is not None:
            _F.close(int(rows) >= FRONT_ROWS)
        if _W is not None:
            _W.close(int(rows) >= WIDE)
    except Exception as exc:  # noqa: BLE001
        _note(exc)


def _note(exc: BaseException) -> None:
    from flliper.srt import formhp_swallowed as sw

    sw.note("pfgap_where", exc, "this gap is not in the FORMHP-PFGAP-WHERE line")
