# SPDX-License-Identifier: Apache-2.0
"""A round of DeepSeek-V4.1 is launched as soon as the card has named the tokens of the round before it. The scheduler takes those over one by one while it runs.

WHY. The scheduler asks for a token at a time and a round makes two. Until now everything it does for a token stood between two rounds, the card had nothing to do meanwhile: 10 to 12 ms of the
37 to 39 ms a round took once an answer had settled (FORMHP-CARDLOAD card=host outside_ms). Where the 11.2 ms went, 145 rounds of 2.26 tokens:

    ms   what                                                                                     read from
    2.5  the steps answered from the round that was over: 1.26 a round, some 2.0 ms each          DECODE-HOST-SPLIT wall_ms where such steps are the most
    1.7  the scheduler in front of the launch: the last result 0.2, intake and plan 1.4           FORMHP-ROUNDGAP gap_ms, r_total
    1.9  waiting for the drafter and for the Engram rows of its tokens (1.4 to 2.5)               DS41 rounds draft_go
    0.4  those rows and the round's words onto the card                                           DS41 rounds engram, hand_over
    4.7  the forward batch, one read of the card, the recorded graph's inputs, the window's       what is left; not measured one by one
         work in front of a launch (some 2), the sampler and the read of its token behind

HOW. All of a round's tokens are known when it ends: the token of every row is drawn by the request's own sampler, right behind the round (``behind_round``), and the row after the last draft
that stands begins the next round. The host is told twice: first these tokens, then, some 2 ms later, the drafter's proposals behind them. In between it does what a launch needs and no proposal
changes. The next round goes out; the Engram rows of its drafts are read from the file behind that, the round itself waits for them in front of the first block that needs them
(``deepseek_v41_step.Gate``). Then the scheduler gets the first token of the last round, and the others when it asks. It is one round behind the card, as it is with every other model of this
tree whose next round needs nothing from the host (the NemoChonk 422B's overlapped rounds; Qwen's and the Nano's run in the round engine, speculative/formhp_df_run). This model's rounds cannot
be chained on the card alone: how many proposals a round computes is chosen by how sure the drafter is, which picks the recording, and the Engram rows come from a file.

WHO WAITS FOR A PROMPT LOSES NO ROUND. When the scheduler turns to a prompt, a round of the answers is on its way as a rule. It used to be thrown away: with a short question every 0.3 s beside it, an answer lost as many rounds as it
kept. It is heard to its end now, and its tokens are held back (:attr:`Talker.held`) until the scheduler asks for the next one. They stand as every other: the proposals behind them are the next round's.

AND ITS ANSWERS GO ON WHILE A SHORT ONE IS READ. The recorded rounds that read a prompt (deepseek_v41_read) have room for the answers' next tokens in their first rows (:meth:`Ahead.ride`): a row more in such a round takes 1 ms, a round
of their own 20. What those rounds name is held back as well.

WHAT HOLDS THE NUMBERS RIGHT. A round is launched from the tokens the card itself named, never from a guess: what the scheduler hears is what the next round was given. There is one round ahead,
not more. What a launch writes over (the round's words, the Engram rows, the logits) belongs to a round that is over: the host has waited for it. A round that did not get its rows says so, and
no token of it is given to anybody; a drafter that did not get its own proposes nothing. If the scheduler goes on from another token than the one named, or from an earlier place, the round ahead
is dropped whole and the next one starts there; the rings hold two rounds more than the window for that (``deepseek_v41_step``).

THE EMBEDDING IN A FILE (``deepseek_v41_embed``). The drafter behind a round starts from the token that round has named: its row is the first thing the host lays when it hears of it, while the
drafter reads the round. A round's rows are laid in front of its launch if they are at hand; else a thread reads and lays them while the launch is made ready and goes out."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from flliper.srt.formhp_blocking_sync import owe
from flliper.srt.formhp_capture_gate import gated_pin_if, install_foreign_guard
from flliper.srt.formhp_dstep import _read_schedstat
from flliper.srt.models import deepseek_v41_widths as widths
from flliper.srt.models import deepseek_v41_words as words
from flliper.srt.models.deepseek_v41_step import abreast
from flliper.srt.pdflip import gc_instrument as _gci

logger = logging.getLogger(__name__)

#: 1 (default) = a round that is over when the host is through with its own work is followed by the next one at once (:meth:`Ahead.round`); 0 = behind the look at the exchange and the scheduler's work, as before. (Read every round, also in the
#: switch file.)
ENV_FIRST = "FLLIPER_FORMHP_LAUNCH_FIRST"
#: the steps between the drafter's word and a launch are gone through once while it runs (:meth:`Ahead._once_more`)
ENV_AGAIN = "FLLIPER_DS41_ONCE_MORE"


def again_on() -> bool:
    return os.environ.get(ENV_AGAIN, "1").strip() not in ("0", "false", "off", "no")


def first_on() -> bool:
    return os.environ.get(ENV_FIRST, "1").strip().lower() not in ("0", "false", "off", "no")


#: 1 (default) = the round that is on its way when a prompt comes is heard, its tokens are handed over behind the prompt; 0 = it is thrown away, as before. (Read at every prompt, also in the switch file.)
ENV_HOLD = "FLLIPER_DS41_HOLD"


#: 1 (default) = the answers have rows in the rounds that read a short prompt; 0 = they wait for its end. (Read at every prompt, also in the switch file.)
ENV_RIDE = "FLLIPER_DS41_RIDE"


def hold_on() -> bool:
    return os.environ.get(ENV_HOLD, "1").strip().lower() not in ("0", "false", "off", "no")


def ride_on() -> bool:
    return os.environ.get(ENV_RIDE, "1").strip().lower() not in ("0", "false", "off", "no")


#: rounds a line of :class:`Clock` covers; every so many of them it looks who else runs behind a launch (some 60 small files of /proc, twice)
EVERY, LOOK = 256, 16


def _ran() -> Dict[Tuple[str, int], Tuple[float, float]]:
    """(name, id) of every thread of Python -> (ms on a processor, ms in the queue for one) since it began, as the kernel counts them."""
    out = {}
    for t in threading.enumerate():
        got = _read_schedstat(f"/proc/self/task/{t.native_id}/schedstat")
        if got is not None:
            out[t.name, t.native_id] = got[0] / 1e6, got[1] / 1e6
    return out


#: whoever counts the time of a part's parts, by the module he is in: part -> (module, what to read of it, {name in the line: his name}, his unit in ms)
WITHIN: Tuple[Tuple[str, str, str, Dict[str, str], float], ...] = (
    ("behind", "flliper.srt.formhp_graph_window", "BEHIND_S", {k: k for k in ("copies", "drafter", "heat", "tick", "scan")}, 1e3),
    ("scan", "flliper.srt.layers.moe.formhp_bufswap_exec", "STATS", {"decides": "xchg_decide_ms_sum", "orders": "xchg_launch_ms_sum", "flushes": "xchg_p2p_flush_ms_sum"}, 1.0),
    ("scheduler", "flliper.srt.managers.scheduler_components.decode_host_split", "SPLIT", {"receives": "recv_ms", "plans": "sched_ms", "takes over": "result_ms"}, 1.0))


def _within() -> Dict[Tuple[str, str], float]:
    """(part, part of it) -> ms since the start. Nobody is imported for it: who has not run has taken no time."""
    out = {}
    for part, module, name, keys, ms in WITHIN:
        of = getattr(sys.modules.get(module), name, None)
        if of is not None:
            read = of.get if isinstance(of, dict) else lambda k, d, of=of: getattr(of, k, d)
            out.update({(part, k): ms * float(read(v, 0.0) or 0.0) for k, v in keys.items()})
    return out


class Clock:
    """Where a round's time goes on the host: means over :data:`EVERY` rounds, all parts of a round add up to its period. From the moment the card has named a round's tokens to the launch of the next
    one it has only the drafter to do: those parts are the gap. The others lie beside a round.

    A round is over before the host asks for it when what lies beside it takes longer: the line has the parts of those rounds alone as well.

    What a part takes beyond this thread's own time on a processor (``cpu``) it waits: for the card, the driver, or the interpreter's lock, which another thread of Python has. For the longest part, what lies
    behind a launch, the line says who ran meanwhile (``ran``, in every :data:`LOOK`-th round) and how long the garbage collector had the interpreter (``swept``, ms since the start).

    What "behind" and "scheduler" consist of (``within``, by the clocks of those who do it), a round, the most in one, and in the rounds behind which the host came late: which part has to be shorter, or be cut."""

    GAP = ("window", "known", "drafter", "rows", "words", "launch")
    BESIDE = ("behind", "scheduler", "look", "round")

    def __init__(self, clock: Any = time.perf_counter, rows_beside: bool = False, cpu: Any = time.thread_time, ran: Any = _ran, swept: Any = lambda: float(_gci._CLOCK["ms"]), within: Any = _within):
        self.clock, self.t = clock, None
        self.within, self.w0 = within, {}
        self.parts: Dict[Tuple[str, str], List[float]] = {}        # a part's part -> ms in all rounds, the most in one, ms in the rounds the host came late behind
        self.these: Dict[Tuple[str, str], float] = {}              # .. ms in the round that is on its way
        self.cpu, self.c, self.ran, self.swept = cpu, 0.0, ran, swept
        self.front = "rows" if rows_beside else "launch"           # the part in front of "behind"
        if rows_beside:                                            # (the round is out before the rows of its drafts are read)
            self.GAP, self.BESIDE = tuple(k for k in self.GAP if k != "rows"), ("rows",) + self.BESIDE
        self.sums: Dict[str, float] = {}
        self.this: Dict[str, float] = {}                           # .. of the round that is on its way
        self.lates: Dict[str, float] = {}                          # .. of the rounds the host came late to
        self.own: Dict[str, float] = {}                            # .. of it on a processor
        self.others: Dict[str, float] = {}                         # name -> ms behind the launches looked at
        self.looks, self.queue, self.gc, self.seen, self.gc0 = 0, 0.0, 0.0, None, None
        self.card: List[Tuple[float, bool]] = []
        #: s from a launch's call until the words of its round were laid (:meth:`Ahead._launch_first`)
        self.laid: List[float] = []
        self.rounds = self.late = 0

    def mark(self, name: str) -> None:
        """What lies between the last mark and now was ``name``."""
        now, cpu = self.clock(), self.cpu()
        whole = self.t is not None and now - self.t < 1.0          # (more is a pause between two answers)
        if whole:
            self.sums[name] = self.sums.get(name, 0.0) + now - self.t
            self.this[name] = self.this.get(name, 0.0) + now - self.t
            self.own[name] = self.own.get(name, 0.0) + cpu - self.c
        if name in (self.front, "behind", "scheduler"):
            self._within(name, whole)
        if name == "behind" and self._behind(whole):
            now, cpu = self.clock(), self.cpu()                    # (a look is nobody's time)
        elif name == self.front:
            self.gc0 = self.swept()
            if self.rounds % LOOK == 0:
                self.seen = self.ran()
                now, cpu = self.clock(), self.cpu()
        self.t, self.c = now, cpu

    def _within(self, name: str, whole: bool) -> None:
        """The part ``name`` is over: what its parts have taken since the mark in front of it."""
        now = self.within()
        if whole and name != self.front:
            for k, v in now.items():
                if (k[0] == "scheduler") == (name == "scheduler"):
                    self.these[k] = self.these.get(k, 0.0) + v - self.w0.get(k, v)
        self.w0 = now

    def _said_within(self) -> str:
        def part(of: str, n: int, i: int) -> str:
            return ", ".join(f"{k} {v[i] / n:.2f}" + (f" (most {v[1]:.1f})" if i == 0 else "") for (p, k), v in self.parts.items() if p == of)

        def all_of(n: int, i: int) -> str:
            scan = part("scan", n, i)
            return f"behind = {part('behind', n, i) or '?'}" + (f" [of the scan: {scan}]" if scan else "") + f"; scheduler = {part('scheduler', n, i) or '?'}"

        return "" if not self.parts else f" | within: {all_of(EVERY, 0)}" + (f" || in front of the {self.late} it came late to: {all_of(self.late, 2)}" if self.late else "")

    def _behind(self, whole: bool) -> bool:
        """What lay behind a launch is over. -> it was looked at."""
        looked = whole and self.seen is not None
        if whole and self.gc0 is not None:
            self.gc += self.swept() - self.gc0
        if looked:
            me = threading.get_native_id()
            for (name, tid), (ran, queued) in self.ran().items():
                was = self.seen.get((name, tid))
                if was is not None and tid == me:
                    self.queue += queued - was[1]
                elif was is not None:
                    self.others[name] = self.others.get(name, 0.0) + ran - was[0]
            self.looks += 1
        self.seen = self.gc0 = None
        return looked

    def _waits(self) -> str:
        """Which of it this thread computed, and who else ran."""
        own, n = {k: 1e3 * v / EVERY for k, v in self.own.items()}, max(1, self.looks)
        most = sorted(((ms / n, k) for k, ms in self.others.items() if ms / n >= 0.05), reverse=True)[:6]
        return (f" | of that this thread computed {sum(own.get(k, 0.0) for k in self.GAP):.2f} in the gap, " + ", ".join(f"{k} {own.get(k, 0.0):.2f}" for k in self.BESIDE)
                + f"; the rest it waited: behind a launch {self.gc / EVERY:.2f} for the garbage collector or in it, {self.queue / n:.2f} in the queue for a processor, and beside it ran "
                + (", ".join(f"{k} {ms:.2f}" for ms, k in most) or "nobody") + f" ({self.looks} rounds looked at)")

    def stood(self, ms: float, late: bool) -> None:
        """By the card's own clock: from a round's tokens to the start of the next one. ``late`` = the host was not there when the round ended."""
        self.card.append((float(ms), bool(late)))

    def round(self, late: bool) -> Optional[str]:
        """One more; ``late`` = the round was over before the host asked for it, the card stood still without a part here saying so (:meth:`stood` has it)."""
        self.rounds, self.late = self.rounds + 1, self.late + bool(late)
        if late:
            for k, v in self.this.items():
                self.lates[k] = self.lates.get(k, 0.0) + v
        for k, v in self.these.items():
            p = self.parts.setdefault(k, [0.0, 0.0, 0.0])
            p[0], p[1], p[2] = p[0] + v, max(p[1], v), p[2] + (v if late else 0.0)
        self.this, self.these = {}, {}
        if self.rounds % EVERY:
            return None
        ms = {k: 1e3 * v / EVERY for k, v in self.sums.items()}
        gaps, held = sorted(g for g, _ in self.card), [g for g, was in self.card if was]
        laid = sorted(self.laid)
        first = "" if not laid else (f" | {len(laid)} rounds went out in front of their words: those were laid {1e3 * laid[len(laid) // 2]:.2f} ms behind the launch's call (90 %: {1e3 * laid[len(laid) * 9 // 10]:.2f}, most "
                                     f"{1e3 * laid[-1]:.1f})")
        card = "" if not gaps else (f" | on the card's own clock {sum(gaps) / len(gaps):.2f} ms between two rounds (median {gaps[len(gaps) // 2]:.2f}, most {gaps[-1]:.1f}"
                                    + (f"; {sum(held) / len(held):.2f} behind the {len(held)} the host came late to)" if held else ")"))
        text = (f"DS41 ahead: {EVERY} rounds of {sum(ms.values()):.1f} ms on the host | from a round's tokens to the next launch {sum(ms.get(k, 0.0) for k in self.GAP):.2f} ms: "
                + " + ".join(f"{k} {ms.get(k, 0.0):.2f}" for k in self.GAP) + " | beside a round: " + ", ".join(f"{k} {ms.get(k, 0.0):.2f}" for k in self.BESIDE)
                + f" | the host came late to {self.late}"
                + ("" if not self.late else f": beside those {', '.join(f'{k} {1e3 * self.lates.get(k, 0.0) / self.late:.2f}' for k in self.BESIDE[:-1])}")
                + " (window = its work for a launch, known = Engram rows of the known token, rows = of the drafts, behind = copies, swap tick and scan, look = what of it has arrived and its switch, round = waiting for the card)" + card + first
                + self._waits() + self._said_within())
        self.sums, self.card, self.late, self.lates, self.parts, self.laid = {}, [], 0, {}, {}, []
        self.own, self.others, self.looks, self.queue, self.gc = {}, {}, 0, 0.0, 0.0
        return text


class First:
    """Where the time goes between a prompt and the first round of the answers behind it, and what that round takes against the next two: means over :data:`PROMPTS` prompts, a line each. (At one start: 42 ms more for the first one than
    for each of the others, by the scheduler's clock, and nothing said of what.) It only looks: two events on the card's clock a prompt, read when the round behind them is over."""

    PROMPTS, ROUNDS = 64, 3
    #: ``scheduler``: from the prompt's forward to :meth:`Ahead.begin`; ``begin``: to the first round's making; ``card``: the card is still at the prompt; ``drafter``: it reads the prompt's end and proposes, the host waits; ``launch``:
    #: from there until the round is out
    PARTS = ("scheduler", "begin", "card", "drafter", "launch")

    def __init__(self, cuda: bool, clock: Any = time.perf_counter):
        self.clock, self.cuda = clock, cuda
        self.how: Optional[str] = None                             # how the last prompt was read, until its answer's first round is made; None = there is none
        self.t, self.left, self.now, self.marks, self.waited = 0.0, 0, {}, None, 0.0
        self._zero()

    def _zero(self) -> None:
        self.n, self.sums, self.ways, self.rounds = 0, dict.fromkeys(self.PARTS, 0.0), {}, [[0, 0.0, 0] for _ in range(self.ROUNDS)]

    def _part(self, name: str) -> None:
        now = self.clock()
        self.now[name], self.t = 1e3 * (now - self.t), now

    def _mark(self) -> Any:
        if not self.cuda:
            return None
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def read(self, how: str) -> None:
        """A prompt's last forward has come back; ``how`` = "rounds" | "a pass"."""
        self.how, self.t, self.now, self.left, self.marks = how, self.clock(), {}, 0, None

    def begins(self) -> None:
        if self.how is not None and not self.now:
            self._part("scheduler")

    def starts(self) -> None:
        if self.how is not None and "scheduler" in self.now:
            self._part("begin")
            self.marks = [self._mark()]

    def drafted(self) -> None:
        """The host has waited for a proposal."""
        if self.marks is not None:
            self.waited = 1e3 * (self.clock() - self.t)
            self.marks = [self.marks[0], self._mark()]

    def launched(self) -> None:
        """The first round is out."""
        if self.marks is None:
            return
        self._part("launch")
        self.now["launch"] -= self.waited if len(self.marks) > 1 else 0.0
        self.left = self.ROUNDS

    def round(self, begun: Any, named: Any, rows: int) -> Optional[str]:
        """One of the first rounds is over; -> the line, when it is due."""
        if not self.left:
            return None
        k, self.left = self.ROUNDS - self.left, self.left - 1
        if self.marks is not None:
            own = 0.0 if len(self.marks) < 2 else self.waited if self.marks[0] is None else min(self.waited, self.marks[0].elapsed_time(self.marks[1]))
            self.now["drafter"], self.now["card"] = own, (self.waited if len(self.marks) > 1 else 0.0) - own
            for name in self.PARTS:
                self.sums[name] += self.now.get(name, 0.0)
            self.ways[self.how], self.n = self.ways.get(self.how, 0) + 1, self.n + 1
            self.how = self.marks = None
        if begun is not None:
            r = self.rounds[k]
            r[0], r[1], r[2] = r[0] + 1, r[1] + begun.elapsed_time(named), r[2] + rows
        if self.n < self.PROMPTS or self.left:
            return None
        n, line = self.n, ""
        line = (f"DS41 behind a prompt: the last {n} ({', '.join(f'{v} read by {k}' for k, v in sorted(self.ways.items()))}): {sum(self.sums.values()) / n:.1f} ms from its forward to the first round's launch: "
                + " + ".join(f"{k} {v / n:.1f}" for k, v in self.sums.items()) + " (card = it is still at the prompt, drafter = it reads the prompt's end and proposes while the host waits)"
                + " | on the card the first three rounds took " + ", ".join(f"{ms / max(1, c):.1f} ms ({rows / max(1, c):.1f} rows)" for c, ms, rows in self.rounds))
        self._zero()
        return line


#: whoever waits for the card in its own name, by the file it is in, and what the line calls him; the files of the waiting itself are passed over
WAITS = {"formhp_row_guard": "lending", **dict.fromkeys(("formhp_lend_rows", "formhp_chunk_fit", "formhp_side_mem", "formhp_swap_cascade"), "empty_cache")}
PASSED = ("deepseek_v41_ahead", "formhp_blocking_sync")


def _who_waits() -> str:
    """Which call made the scheduler's thread wait for the card while the drafter's row was due. Read from the stack, and only when a row was laid in such a wait: a few a minute at the most."""
    f = sys._getframe(1)
    while f is not None:
        name = os.path.splitext(os.path.basename(f.f_code.co_filename))[0]
        if name == "formhp_capture_gate":                             # (it stands in front of such a call, whoever makes it: the call's own name)
            return str(f.f_locals.get("label", name)).rsplit(".", 1)[-1]
        if name not in PASSED:
            return WAITS.get(name, name)
        f = f.f_back
    return "?"


class Word:
    """What a round names: the event behind it (``named``), and the words once the host has read them -- the drafter behind the round has the row it waits for from then on."""

    __slots__ = ("named", "got")

    def __init__(self, named: Any):
        self.named, self.got = named, None


class Part:
    """The tokens of one conversation in a round: ``tokens`` at ``at``, ``at`` + 1, ..., the first of them in the round's row ``row``. ``gram``: the mapped tokens from n - 1 in front of ``at`` on. ``said``: the
    tokens the round names behind each of its own that stand, once it is over; the last one begins the conversation's next round."""

    __slots__ = ("who", "at", "tokens", "gram", "row", "said", "own", "match")

    def __init__(self, who: "Talker", at: int, tokens: List[int], gram: Optional[torch.Tensor], row: int = 0):
        self.who, self.at, self.tokens, self.gram, self.row = who, int(at), tokens, gram, row
        self.said: Optional[List[int]] = None
        self.own, self.match = who.own, who.match        # (Talker's)


class Cargo:
    """What a round has behind the rows of the answers: ``tokens`` of the conversation ``talk`` from place ``at`` on, the first ``real`` of them a prompt's, the others nobody's. ``rows``: the Engram rows of those (numpy, as a gate
    holds them; None = there are none). ``ms``: how long such a round is on the card. ``row``, ``tapped``: what the round has computed for the prompt, the logits of its last token here and what the drafter reads of each
    (:meth:`Ahead._unload`)."""

    __slots__ = ("talk", "at", "tokens", "real", "rows", "ms", "row", "tapped")

    def __init__(self, talk: int, at: int, tokens: List[int], real: int, rows: Any = None, ms: float = 0.0):
        self.talk, self.at, self.tokens, self.real, self.rows, self.ms = talk, at, tokens, real, rows, ms
        self.row = self.tapped = None


class Round:
    """``parts``: whose tokens it computes. ``end``: the runtime's count of rounds behind this one. ``begun``, ``named``, ``told``: events on the card. ``last``: the ``named`` of the round this one was launched
    behind, and whether the host came late to it. ``over_at``: when it is expected to end (``time.perf_counter``). (:attr:`at`, :attr:`tokens`, :attr:`gram`, :attr:`said`: of the only part, where there is one.)"""

    __slots__ = ("parts", "end", "begun", "named", "told", "late", "last", "over_at", "word")

    def __init__(self, parts: List[Part], end: Any, over_at: float, begun: Any, named: Any, told: Any, word: Any = None):
        self.word = word
        self.over_at = over_at
        self.parts, self.end, self.begun, self.named, self.told = parts, end, begun, named, told
        self.late, self.last = False, None

    at, tokens, gram, said = (property(lambda self, n=n: getattr(self.parts[0], n)) for n in ("at", "tokens", "gram", "said"))

    def of(self, who: "Talker") -> Optional[Part]:
        return next((p for p in self.parts if p.who is who), None)


class Talker:
    """One conversation among those that decode: its state ``st``; ``i`` = which of the hooks' requests; ``at`` and ``token``: where its next round begins; ``before``: the mapped tokens in front of that; ``ids``,
    ``sure``: the drafter's proposals behind it, None = nobody has asked. ``alone``: tokens a ms it makes in rounds of its own (deepseek_v41_server.share_of). ``turn``: the round it was in last.
    ``held``: tokens in front of ``at`` that the scheduler has not been told of yet, ``since``: the place and the token it goes on from as far as it knows."""

    __slots__ = ("st", "i", "at", "token", "before", "ids", "sure", "alone", "turn", "own", "match", "heat", "drawn", "usual", "guess", "held", "since")

    def __init__(self, st: Any, i: int = 0):
        self.held: List[int] = []
        self.since: Optional[Tuple[int, int]] = None
        self.st, self.i, self.at, self.token, self.before, self.ids, self.sure, self.alone, self.turn = st, i, None, None, None, None, None, 0.0, 0
        self.own, self.match = 0, 0                      # how many of ``ids`` are the drafter's (they come first); the others are the conversation's own text, as a repeat this long says (deepseek_v41_repeat), 0 = there are none
        # its drafts are drawn with this temperature (0 = the likeliest tokens); how many of ``ids``, the first ones, were; what the drafter usually says of each, and what may be looked at of these before they ride
        # (deepseek_v41_widths): made once, with the drafts. Whoever sits a round out has the same ones for the next, and by then what is usual has heard of them
        self.heat, self.drawn, self.usual, self.guess = 0.0, 0, None, []


class Ahead:
    """The rounds of the conversations that decode, one of them or several in each round. ``m``: the model (deepseek_v41_server). What the runtime does comes from the requests' ``hooks`` (formhp_rounds_ahead.Decode): ``prepare()`` =
    the window's work for a launch that asks for no token, ``launch(recording, launched, posted, begun)`` -> the count of rounds behind it (``launched()`` is called when it is out, ``posted()`` when
    the window's copies are; the swap's work follows; ``begun`` is recorded in front of it), ``draw(logits)`` = the request's own sampler, ``ends(tokens, at)`` = the answer ends with these tokens, ``late(left)`` = the swap's look while a round runs,
    ``left`` seconds more by what rounds of its length have taken lately."""

    #: s: a launch that takes longer is waiting for the card, and the card for the rows that are read behind it (a launch comes back after 1 to 2 ms; the card gives up after 4 s)
    STUCK = 0.5
    #: ms from a round's end to the next launch: the model's pace counts them to the round (2.4 to 3.2 at six starts)
    BETWEEN_MS = 3.0

    def __init__(self, m: Any):
        self.m, self.who, self.hooks = m, [], None        # (``who``: the conversations, in the order of the hooks' requests)
        self.turn = 0                                    # rounds launched
        self.now: Optional[Round] = None                 # whose tokens are being handed over
        self.out: Optional[Round] = None                 # behind it, on the card
        self.dropped = self.firsts = self.unseen = self.blind = self.blindest = 0     # (``firsts``: steps that brought a second round; ``unseen``: rounds that were over before the exchange was looked at; one after the other, the most)
        self.word: Optional[Word] = None                 # of the round launched last
        self.kept: List[Round] = []                      # rounds whose tokens are held back; how many there have been
        self.keeps = self.rides = 0                      # ... and how many of these have read a prompt
        self._hooks: Any = None                          # what the runtime does for the conversations of :attr:`_had`, while they may ride
        self._aside: Optional[Clock] = None              # (such a round is no answer's: its times are not theirs)
        self.handed: Dict[str, int] = {}                 # who waited for the card while the drafter's row was due -> how often it was laid in that wait (:meth:`feed_early`)
        install_foreign_guard()                          # (every call that waits for an empty card asks first whether the drafter has its row: feed_early)
        # what a launch copies onto the card. One of each is enough: the round before has read its own, or it would not be over
        cuda = m.home.type == "cuda"
        self.gate = m.fixed.gate                         # None: the Engram rows go with the words, in front of the launch
        self.table = None if m.embeds is None else m.trunk.embed               # the embedding is a file: a round's rows of it come from the host as well
        self.reads = None if self.table is None else ThreadPoolExecutor(1, thread_name_prefix="ds41-embed")       # (reads them while the launch is made ready)
        self.late_rows = self.gate is not None or self.table is not None       # the rows of a round's drafts are read behind its launch ...
        self.proved: Set[int] = set()                    # ... seen to work with these recordings: their launch does not wait for the card to pass the gate
        self.texts = getattr(m, "texts", None)           # proposals out of the conversations' own texts (deepseek_v41_repeat); None = the drafter's alone
        self.usual: Optional[widths.Usual] = None        # (of all conversations with a temperature: what a new one begins with)
        self.clock = Clock(rows_beside=self.gate is not None)
        self.first = First(cuda)
        self.words, self.rows = (None if t is None else gated_pin_if(cuda, torch.zeros, tuple(t.shape), dtype=t.dtype, what="deepseek_v41_ahead")
                                 for t in (m.round_words, None if self.gate is not None else m.fixed.engram))
        #: when a round began on the card, and the last one
        self.starts = [torch.cuda.Event(enable_timing=True) for _ in range(2)] if cuda else [None, None]
        self._words = self.words.numpy()                 # (written by numpy: an op of torch may wake its threads for a few KiB)
        self._spare, self.again = None, True             # (:meth:`_once_more`: words nobody reads; False = it has failed)
        #: lays a round's words and rows behind its launch; None = they stand on the card in front of it
        self.hand = words.hand_for(getattr(m, "late_words", None), self.gate, None if m.text.engram is None else getattr(m.text.engram, "rounds", None))
        self._rows = self.gate.rows if self.gate is not None else None if self.rows is None else self.rows.numpy()
        #: the Engram rows of the tokens the conversations go on from, one each, until their places in the round are known
        self._first = None if self._rows is None else np.zeros((m.fixed.talks, *self._rows.shape[1:]), self._rows.dtype)

    # -- asked by the scheduler
    @property
    def st(self) -> Any:
        """The state of the only conversation."""
        return self.who[0].st if self.who else None

    def begin(self, st: Any, hooks: Any) -> None:
        """The decode of ``st`` begins (its prompt has just run); ``st`` = a list of states: of all of them, those among them that decoded before go on where they were."""
        self.first.begins()
        self.land()
        had = {id(w.st): w for w in self._had}
        self._had, self.who, self.hooks = [], [had.get(id(x)) or Talker(x) for x in (st if isinstance(st, (list, tuple)) else (st,))], hooks
        self._hooks = None
        self._forget(w for w in had.values() if w not in self.who)
        for i, w in enumerate(self.who):
            w.i = i
            w.heat = self.m.draw_heat(w.st.talk, hooks.heat(i) if hasattr(hooks, "heat") else 0.0)
            if w.heat and w.usual is None:
                self.usual = self.usual or widths.Usual(self.m.drafter.block)
                w.usual = widths.Usual(self.m.drafter.block, self.usual)
            if self.texts is not None:
                self.texts.begin(w.st.talk, *hooks.conversation(i))
        if self.table is not None:
            owe(self.feed_early, self.feed_open)

    def only(self, states: List[Any], hooks: Any) -> None:
        """Some of the conversations are over; the others go on, a round of all of them may be on its way."""
        left, was = {id(w.st): w for w in self.who}, self.who
        self.who, self.hooks = [left[id(x)] for x in states], hooks
        self._text_over([w for w in was if w not in self.who])
        for i, w in enumerate(self.who):
            w.i = i

    #: who waits for the rows other threads lay for the round launched last
    _laying: List[Callable[[], Any]] = []
    #: the conversations of the time before :meth:`land`: a prompt was read meanwhile, and what their drafter said still holds
    _had: List[Talker] = []

    def token(self, at: int, token: int) -> int:
        """The token behind ``token``, which stands at ``at``. (One conversation, asked token by token.)"""
        r = self.now
        k = -1 if r is None else at - r.at
        if r is None or not (0 <= k < len(r.said) and token == r.tokens[k] or k == len(r.said) and token == r.said[-1]):
            r = self._start([(at, token)])
        elif k == len(r.said):                           # its last token has been handed over: the first of the next one
            if self.out is None:                         # (the answer seemed to end with it)
                self._go(r)
            r = self._take()
        self.clock.mark("scheduler")
        if r.said is None:
            self._over(r)
        return r.said[at - r.at]

    #: tokens that are heard and not handed over yet
    owed = 0
    #: the rounds whose tokens the last step brought; how often the scheduler went on from inside the first of two
    brought: List[Round] = []
    back = 0
    #: rounds a step hands over at the most where the host came late to the first of them; and that are held back at the most while prompts are read
    IN_A_ROW, KEEP = 2, 3

    def round(self, asked: List[Tuple[int, int]]) -> List[List[int]]:
        """For every conversation the tokens behind the one ``asked`` names (its place, the token): all that the next rounds bring until each has some -- mostly one round, for all of them.

        FIRST THE LAUNCH. What the host does behind a launch (the exchange's tick and search) may take longer than the round. Then the card stands already, and the scheduler's work and the look at the exchange came on top of it:
        with four conversations 1 306 of 2 304 rounds were over by then, 23.4 ms behind their launch and 4.6 and 2.8 for those two, and the card stood 12.7 ms behind each. So the round that is over is heard and followed at once, and
        the scheduler gets the tokens of both, as those of one round. No more than :data:`IN_A_ROW`: a request that waits, or is given up, is seen by the scheduler alone. Whose answer ends with a token of the first round
        (``ends``: a stop token, its length, given up) is in no second one."""
        held = [self._handed(w, a) for w, a in zip(self.who, asked)]
        got: List[List[int]] = [g for g, _a in held]
        over = [w for w in self.who if got[w.i] and self.hooks.ends(got[w.i], w.at, w.i)]     # (whose answer has ended in one of these rounds: he is in no further one)
        kept, self.kept = self.kept, []
        self.owed = sum(len(g) for g in got)
        if len(over) == len(self.who):
            self.brought = kept
            return got
        r, rounds = self._next([a for _g, a in held], [w for w in self.who if w not in over]), 1
        while True:
            self.clock.mark("scheduler")
            self._look(r)
            self.clock.mark("look")
            self._hear(r)
            self.brought = [*kept, r] if rounds == 1 else [*self.brought, r]
            for p in r.parts:
                if p.who in self.who:                    # (or its request ended while the round was on its way)
                    got[p.who.i] += p.said
                    if self.hooks.ends(got[p.who.i], p.at + len(p.said), p.who.i):
                        over.append(p.who)
            self.owed = sum(len(g) for g in got)
            self._go(r, [w for w in self.who if w not in over])
            self.owed = 0
            if all(got):
                if rounds >= self.IN_A_ROW or not self._missed():
                    return got
                self.firsts += 1
            r, rounds = self._take(), rounds + 1

    def _missed(self) -> bool:
        """The round that is out is over already, and the scheduler can take its tokens in the same step (``another``: a hook a scheduler need not have)."""
        return self.out is not None and first_on() and self._there(self.out.named) and getattr(self.hooks, "another", lambda: True)()

    def _look(self, r: Round) -> None:
        """What this round's search has loaded is looked at while the round runs, its switch goes out for the next one. Not if the round is over: the record would be too late for the next launch, and the card stands. The tick behind
        that launch switches then (formhp_graph_window.after_replay)."""
        if first_on() and self._there(r.named):
            self.unseen, self.blind = self.unseen + 1, self.blind + 1
            self.blindest = max(self.blindest, self.blind)
        else:
            self.blind = 0
            self.hooks.late(r.over_at - time.perf_counter())

    def _next(self, asked: List[Tuple[int, int]], on: Optional[List[Talker]] = None) -> Round:
        """The round that begins with what is ``asked``: the one on its way, or a new one, for the conversations ``on`` (None = all)."""
        if self.now is not None and all((w.at, w.token) == a for w, a in zip(self.who, asked)):
            if self.out is None:
                self._go(self.now)
            return self._take()
        return self._start(asked, on)

    def _over(self, r: Round) -> None:
        """Waits for the round ``r`` of the only conversation and launches the next one, if it goes on."""
        self._look(r)
        self.clock.mark("look")
        self._hear(r)
        self._go(r, [w for w in self.who if not self.hooks.ends(r.said, r.at + len(r.said))])

    def land(self, hold: bool = False) -> None:
        """Nobody asks for more: waits until nothing of these conversations runs on the card (a round launched ahead, whose tokens nobody wants; the drafts behind the last one). ``hold``: they are asked for again behind a prompt, so
        the tokens of that round are kept for then (:meth:`_hold`)."""
        owe(None)
        last = self.out or self.now
        if last is None:
            return
        if self.out is not None and hold and hold_on() and len(self.kept) < self.may_keep():
            self._look(self.out)
            self._hold(self._take())
        elif self.out is not None:
            self.dropped += 1
            self.hooks.late(last.over_at - time.perf_counter())
        self._settle()
        self._text_over(self.who)
        self._had, self.who, self._hooks = self.who, [], self.hooks if hold else None
        self.clock.t = self.hooks = None

    def may_keep(self) -> int:
        """Rounds that may be held back. A decode can go on from the first token of them, if there are no slots for the others: three more have been launched by then, and the rings have to hold what it sees of the time in front."""
        f = self.m.fixed
        return max(0, min(self.KEEP, *(rows // n - 3 for rows, n in ((f.slack, f.wide), *((int(t.shape[0]), f.wide + 1) for held in f.open.values() for t in held)))))

    def _hold(self, r: Round) -> None:
        """The round ``r`` is on its way, and no step will ask for it: its tokens wait for the next one that does, the proposals behind them stand ready."""
        self._hear(r)
        for p in r.parts:
            w = p.who
            if w in self.who:                                # (or its request is over)
                w.since = w.since if w.held else (p.at, p.tokens[0])
                w.held = w.held + p.said
                w.st.pos = w.at                              # (before the drafter is waited for: if that fails, the conversation goes on from here)
                if self.m.text.engram is not None:
                    w.st.ngram = w.before
        self.kept.append(r)
        self.keeps += 1
        for w, sure in self._proposed(r, self.who):
            w.usual.heard(sure), self.usual.heard(sure)

    # -- beside a prompt that is read by rounds (deepseek_v41_read.Reader)
    def aboard(self, scale: Optional[float] = None) -> List[Talker]:
        """Whose next tokens may ride in the rounds that read a prompt: the answers that stood still for it and go on behind it. ``scale``: the strength all rows of such a round are computed with, None = there is none."""
        hooks, m = self._hooks, self.m
        if hooks is None or self.who or m.fixed.talks < 2 or not ride_on() or len(self.kept) >= self.may_keep():
            return []
        alive = {id(st) for st in m._states.values()}
        return [w for w in self._had if w.ids is not None and id(w.st) in alive and not w.st.gone and m.fixed.windows_of(w.st) and hooks.goes_on(w.i, scale) and not hooks.ends(w.held, w.at, w.i)]

    def share(self, on: List[Talker], most: int) -> List[int]:
        """How many rows each of ``on`` has in such a round, ``most`` together: a row takes what it takes more, for the round goes out anyway. (deepseek_v41_widths: of drafts that were drawn nothing is looked at too early. So whoever
        asks here lets them ride: that they do must not hang on what is looked at.)"""
        m = self.m
        first = m.pace.ms(min(m.pace.sizes))
        most = min(most, m.fixed.most)
        cost = {n: first + self.ROW_MS * (n - 1) for n in range(len(on), most + 1)}
        return widths.grow([self._says(w, m.fixed.wide) for w in on], cost, [self.EXTRA / (w.alone or 1.0) for w in on])

    #: ms a row more takes in a round that goes out anyway (deepseek_v41_read.ROUND_ROW); tokens beside a prompt's are worth so many times theirs: none of them is taken from anybody, so nobody's fair part is asked about
    ROW_MS, EXTRA = 1.0, 1e3

    def ride(self, on: List[Talker], counts: List[int], cargo: Cargo) -> None:
        """A round with the next tokens of ``on`` and a piece of a prompt: launched, heard, its tokens held back. When it raises, the answers stand as they stood in front of it."""
        from flliper.srt import formhp_graph_window as window

        self._aside = self._aside or Clock(rows_beside=self.gate is not None, ran=dict, within=dict)
        clock, self.clock, self.who, self.hooks = self.clock, self._aside, on, self._hooks
        if self.table is not None:
            owe(self.feed_early, self.feed_open)
        try:
            self.hooks.prepare()
            with window.takes(1e-3 * cargo.ms):              # (as long as it takes, so much its scan orders: for the exchange it is a round that reads a prompt)
                self.now = r = self._launch(on, counts, None, cargo)
            window.look_reading() if window.prompts_beside_on() else self._look(r)      # (one of the two: they ask about the same launch. What is waited for here ends in front of the round, and the drafter's row is due behind it)
            self._hold(r)
            self.rides += 1
        except BaseException:
            for w in on:                                     # (the drafter may have run behind it: where the rows of these drafts were stand the next ones', as in :meth:`_settle`)
                w.drawn = 0
            with contextlib.suppress(Exception):         # (what broke it off is said, not this)
                self._still()
            raise
        finally:
            owe(None)
            self.clock, self.who, self.hooks, self.now = clock, [], None, None

    def _still(self) -> None:
        """Waits until nothing that was launched here runs."""
        if self.m.home.type == "cuda":
            torch.cuda.current_stream(self.m.home).synchronize()
        if self.m._beside is not None:
            self.m._beside.synchronize()

    def _handed(self, w: Talker, asked: Tuple[int, int]) -> Tuple[List[int], Tuple[int, int]]:
        """The scheduler goes on from ``asked``: (the tokens that were held back behind that, where the next round begins)."""
        held, since, w.held, w.since = w.held, w.since, [], None
        if not held:
            return [], asked
        if asked == since:
            return held, (w.at, w.token)
        self._back_to(w, asked[0], self.kept)                # (another token stands there: nothing behind it counts)
        return [], asked

    def take_back(self) -> None:
        """Somebody else computes these conversations' next tokens, from where the scheduler knows them to be: what was held back is nobody's."""
        self._forget(self._had)
        self.kept = []

    def _forget(self, who: Any) -> None:
        """What was held back for these is computed again, if anybody goes on with them. (Most of them are over. One that cannot be taken back is refused when somebody asks for its next token, and nobody else is held up by it.)"""
        for w in who:
            if w.held and not w.st.gone and self.m.fixed.windows_of(w.st):
                with contextlib.suppress(RuntimeError):
                    self._handed(w, (w.since[0], -1))

    def _back_to(self, w: Talker, at: int, rounds: List[Round]) -> None:
        """``w`` stands at ``at`` again, a place inside one of ``rounds``; what has been computed behind it is computed anew."""
        p = next((q for q in (o.of(w) for o in reversed(rounds)) if q is not None and 0 <= at - q.at <= len(q.tokens)), None)
        if p is None:
            raise RuntimeError(f"DeepSeek-V4.1: a decode at position {at}, its next round was to begin at {w.at}")
        if self.m.fixed.low(w.st.talk) > max(0, at - (self.m.cfg.window - 1)):
            raise RuntimeError(f"DeepSeek-V4.1: a decode at position {at}, the rings begin at {self.m.fixed.low(w.st.talk)} by now")
        if self.m.text.engram is not None:
            w.before = p.gram[at - p.at: at - p.at + self.m.text.engram.n - 1].clone()
            w.st.ngram = w.before
        w.st.pos, w.ids, w.sure = at, None, None

    def _text_over(self, who: List[Talker]) -> None:
        for w in who if self.texts is not None else ():
            self.texts.over(w.st.talk)

    def fence(self, talk: int) -> List[Any]:
        """What the card has to have passed before the buffers of conversation ``talk`` are nobody's: the events behind the rounds it is in, and behind their drafts. The drafter reads a round, and writes its rows into the
        windows of the round's conversations, on a stream of its own: nothing on the rounds' stream stands behind that. So it is with a round the scheduler launched, as long as nobody has asked for what the drafter
        said of it (whoever it was of: a wait of 2 ms at the most)."""
        mine = [e for r in (self.now, self.out) if r is not None and any(p.who.st.talk == talk for p in r.parts) for e in (r.named, r.told)]
        return mine if self.m._ahead_job is None else mine + list(self.m._heard[0])

    @property
    def end(self) -> Any:
        """The runtime's count of rounds behind the one whose tokens are being handed over."""
        return None if self.now is None else self.now.end

    # -- the rounds
    def _settle(self, asked: Optional[List[Tuple[int, int]]] = None) -> None:
        """Nothing runs, and every conversation stands where its next round was to begin; ``asked``: at the places it names, inside the last round. Or inside the first of a step's two, where the scheduler had no slots for what
        both brought (formhp_rounds_ahead.Decode._short): what is behind that place is computed again."""
        r, last, brought, self.brought = self.now, self.out or self.now, self.brought, []
        # The round that was out is given up, and its proposals ride once more. But the drafter ran behind it: where these drafts' rows were (deepseek_v41_markov.Draws) stand the next ones'. So nobody takes them for drawn ones any more:
        # their rows say a token of their own, and a draft stands if it is the same, which is right for every proposal there is. (Who was not in that round has his rows still.)
        for p in self.out.parts if self.out is not None else ():
            p.who.drawn = 0
        self.now = self.out = None
        if last is None:
            return
        self._wait(last.named), self._word(last), self._wait(last.told)
        self._join()
        g = 0 if self.m.text.engram is None else self.m.text.engram.n - 1
        for i, w in enumerate(self.who):
            p = r.of(w)
            at = asked[i][0] if asked is not None else w.at
            if at != w.at and (p is None or at < p.at):
                p = next((q for q in (o.of(w) for o in reversed(brought)) if q is not None and 0 <= at - q.at <= len(q.tokens)), p)
                if p is not None and at >= p.at:
                    self.back += 1
                    logger.warning("DS41 ahead: the scheduler has taken over %d tokens fewer than the rounds of its last step brought: a decode goes on at %d, inside the first of them, and computes the rest again (%d times so far)", w.at - at, at, self.back)
            if p is None:                                # (it was in another round, and stands behind that)
                if at != w.at:
                    raise RuntimeError(f"DeepSeek-V4.1: a decode at position {at}, its next round was to begin at {w.at}")
            else:
                if not 0 <= at - p.at <= len(p.tokens):
                    raise RuntimeError(f"DeepSeek-V4.1: a decode at position {at}, the round under way began at {p.at} with {len(p.tokens)} tokens")
                if g:
                    w.before = p.gram[at - p.at: at - p.at + g].clone()
            w.st.pos = at
            if g:
                w.st.ngram = w.before

    def _start(self, asked: List[Tuple[int, int]], on: Optional[List[Talker]] = None) -> Round:
        """A round that follows none: behind the prompt, or from a token other than the one named here. Drafted and launched while the card waits. ``on``: whose, None = everybody's."""
        m = self.m
        self.first.starts()
        if self.now is not None:
            self.dropped += self.out is not None
            self._settle(asked)
        e, prepared = m.text.engram, False
        for w, (at, token) in zip(self.who, asked):
            st = w.st
            if on is not None and w not in on:
                continue
            if st.pos != at and self.now is None and w.at == st.pos and any(r.of(w) for r in self.brought):
                self._back_to(w, at, self.brought)           # (of the last step's tokens, all of them held back until then, there were slots for some)
            if st.pos != at:
                raise RuntimeError(f"DeepSeek-V4.1: a decode at position {at}, the state kept here is at {st.pos}")
            m.turn_to(st.talk)
            m.fixed.enter(st)
            read = m.read_prompt(st, at)
            if m.fixed.talks > 1:
                m.round_talk.fill_(st.talk)
            if (w.at, w.token) != (at, token) or w.ids is None or read:
                if not read:
                    m.round_pos.copy_(m._along + at)     # (the recorded read writes the last round's rows again: behind this place nobody sees them)
                if not prepared:
                    self.hooks.prepare()
                    prepared = True
                w.ids, w.sure = m.propose(token, at)
                self.first.drafted()
                w.own, w.match, w.drawn = len(w.ids), 0, len(w.ids) if w.heat else 0
                w.guess = w.usual.behind(w.sure) if w.drawn else []
            w.at, w.token = at, token
            if self.texts is not None:
                self.texts.goes_on(st.talk, at)
            w.before = st.ngram if e is None or st.ngram is not None else torch.full((e.n - 1,), e.pad, dtype=torch.int64)
        if not prepared:
            self.hooks.prepare()
        self.now = self._launch(*self._chosen(self.who if on is None else on))
        self.first.launched()
        return self.now

    def _take(self) -> Round:
        m, r, self.now, self.out = self.m, self.now, self.out, None
        m._count(sum(len(p.said) for p in r.parts), sum(len(p.tokens) for p in r.parts), *(() if len(r.parts) == 1 else (len(r.parts),)))
        return self.now

    def _laid(self) -> None:
        """The rows of the round launched last, which is over: it had passed its gates behind the last of them, so nobody waits here. Or one could not be had: then the card has given the round up, and the reason is said. (It was asked
        for right behind the launch: 0.3 to 0.7 ms a round for the drive, in front of the exchange's work.)"""
        while self._laying:
            self._laying.pop(0)()

    def _hear(self, r: Round) -> None:
        """Waits for the round's end: the tokens it names."""
        r.late = self._there(r.named)
        self._wait(r.named)
        self._laid()
        self.clock.mark("round")
        if r.begun is not None and r.last is not None:
            self.clock.stood(r.last[0].elapsed_time(r.begun), r.last[1])
        m, got, P = self.m, self._word(r), self.m.fixed.talks
        if got[-1]:
            raise RuntimeError(m.lost_rows(r.at))
        for i, p in enumerate(r.parts):
            token, at, names, n, k = got[i - 2 * P - 1], got[i - P - 1], got[p.row:], len(p.tokens), 0
            while k + 1 < n and names[k] == p.tokens[k + 1]:
                k += 1
            if token != names[k] or at != p.at + k + 1:
                raise RuntimeError(f"DeepSeek-V4.1: the card goes on from token {token} at {at}, by the round at {p.at} it is {names[k]} at {p.at + k + 1}")
            p.said, w = names[: k + 1], p.who
            w.at, w.token, w.ids, w.sure = at, token, None, None
            if self.texts is not None and w in self.who:
                self.texts.stood(w.st.talk, p.at, p.tokens[: k + 1])
                if p.match and n - 1 > p.own and k >= p.own:
                    self.texts.heard(w.st.talk, p.match, n - 1 - p.own, k - p.own)
                elif p.match and n - 1 <= p.own:         # (its tokens stood ready, the round had no room for them)
                    self.texts.passed(w.st.talk, p.match)
            if p.gram is not None:
                w.before = p.gram[k + 1: k + m.text.engram.n]
            if w in self.who:                            # (or its request is over: its place is kept as its answer left it, or somebody else's by now)
                m.heard(w.st, p.at, p.tokens[: k + 1])
        line = None if self.clock is self._aside else self.first.round(r.begun, r.named, sum(len(p.tokens) for p in r.parts))
        if line:
            logger.info(line)
        line = self.clock.round(r.late)
        if line and self.clock is not self._aside:
            read = m.fixed.reader()
            logger.info("%s; %d rounds dropped so far, %d kept until a prompt was read (%d of them read it), %d steps brought a second round because the host came late, %d rounds were over before the exchange was looked at (%d in a row at the most)%s%s", line, self.dropped, self.keeps, self.rides, self.firsts, self.unseen, self.blindest, "" if read is None else "; " + read.said(), "" if self.table is None else "; " + self.table.said() + "; " + self.said())
            if self.table is not None:
                self.reads.submit(self.table.remember)

    def _feed(self) -> List[int]:
        """What the card has named; the drafter behind the round gets the embedding row of the token it goes on from: it stands there and waits, also if nobody wants its proposals."""
        got, P = self.m._named_host.tolist(), self.m.fixed.talks
        self.m.feed_drafter(*got[-2 * P - 1: -P - 1])
        return got

    def _word(self, r: Round) -> List[int]:
        """What the round ``r``, which is over, has named; the drafter behind it has its row by then."""
        w = r.word
        if w is None:
            return self._feed()
        if w.got is None:
            w.got = self._feed()
        return w.got

    def feed_early(self) -> bool:
        """The scheduler's thread waits for the card, for something else than a round (formhp_blocking_sync.owe): if the round launched last has named its tokens, the drafter behind it stands on the card and
        waits for this thread. It gets its row now. -> it has it."""
        w = self.word
        if w is not None and w.got is None and w.named is not None and self._there(w.named):
            w.got = self._feed()
            who = _who_waits()
            self.handed[who] = self.handed.get(who, 0) + 1
        return not self.feed_open()

    def feed_open(self) -> bool:
        """A drafter is on the card, or about to go there, and does not have its row yet. (Any thread may ask.)"""
        w = self.word
        return w is not None and w.got is None

    def said(self) -> str:
        """Two that wait for each other stand until the drafter gives up. (A wait that would have been over by itself is counted as well: nobody can tell by then.)"""
        return ("the drafter's row laid while the scheduler's thread waited for it: "
                + (f"{sum(self.handed.values())} ({', '.join(f'{k} {n}' for k, n in sorted(self.handed.items()))})" if self.handed else "0"))

    def _go(self, r: Round, on: Optional[List[Talker]] = None) -> None:
        """The round behind ``r``, whose tokens are known, for the conversations ``on`` (None = all): what its launch needs is done while the drafter runs."""
        m, on = self.m, self.who if on is None else on
        if not on:
            return
        e, read = m.text.engram, m.fixed.reader()
        if read is not None:                             # (beside all of this)
            asked = read.start([(read.text(w.before, [w.token]), i) for i, w in enumerate(on)], self._first)
        self.hooks.prepare()
        self.clock.mark("window")
        known: Dict[Talker, Any] = {} if e is None or read is not None else {w: m.fixed.look_up(w.before, torch.tensor([w.token])) for w in on}
        copies = [(w, self.texts.look(w.st.talk, w.token, m.fixed.wide - 1)) for w in on] if self.texts is not None else []
        if read is not None and any(c for _w, c in copies):              # (they may be the next round's: their rows are in RAM then)
            read.start([(read.text(w.before, [w.token, *c])[1:], 0) for w, c in copies if c], None)
        self.clock.mark("known")
        self._once_more(on)
        said = self._proposed(r, on)
        self.clock.mark("drafter")
        if read is not None:
            asked.end()
            known = {w: self._first[i: i + 1] for i, w in enumerate(on)}
            self.clock.mark("known")
        self.out = self._launch(*self._chosen(on), known)
        self.out.last = r.named, r.late
        for w, sure in said:                             # (what the drafter has said of these drafts may be used from the next ones on)
            w.usual.heard(sure), self.usual.heard(sure)

    def _proposed(self, r: Round, on: List[Talker]) -> List[Tuple[Talker, List[float]]]:
        """Waits for the proposals behind the round ``r``, whose tokens are known: they are its conversations' next ones, ``on`` = those that go on. -> what was said of drafts that were drawn"""
        m, said = self.m, []
        self._wait(r.told)
        self._join()
        for p, (ids, sure) in zip(r.parts, m.proposals_for(m._told_host, len(r.parts))):
            w = p.who
            w.ids, w.sure, w.own, w.match, w.drawn = ids, sure, len(ids), 0, len(ids) if w.heat else 0
            worth = lambda how: m.worth(how, len(on))  # noqa: E731
            if w.drawn:
                said.append((w, sure))
                w.guess = w.usual.behind(sure)
                text = None if self.texts is None or w not in on else self.texts.in_place_of(w.st.talk, w.token, w.guess, worth)
                if text is not None:
                    (w.ids, w.sure, w.match), w.own, w.drawn = text, 0, 0
            elif self.texts is not None and w in on:
                w.ids, w.sure, w.own, w.match = self.texts.choose(w.st.talk, w.token, ids, sure, m.fixed.wide - 1, worth)
        return said

    def _once_more(self, on: List[Talker]) -> None:
        """The card is at the drafter, and the host has nothing to do until it hears of the proposals. Then the card waits for every step of this thread up to the next launch, and each of them has to come from RAM first: beside a round the
        swap looks through its tables and the processor computes experts, so nothing of the last time is left near this core. So the steps are gone through once now, with the numbers of the round before, and what they bring is
        thrown away: a second time they take a third of it. Nothing here writes what a round reads. ``FLLIPER_DS41_ONCE_MORE`` = 1 (default) | 0, asked in front of every round."""
        if not self.again or not again_on():
            return
        try:
            m, P = self.m, len(on)
            m._told_host.tolist()
            sures = [list(w.sure or ())[: m.fixed.wide - 1] or [0.5] for w in on]
            counts = m.widths_for(sures, [w.guess[: len(s)] if w.drawn and len(w.guess) >= len(s) else None for w, s in zip(on, sures)])
            told, before = [(w.st.talk, w.at, [w.token] * n) for w, n in zip(on, counts)], [w.before for w in on]
            drawn = [len(s) if w.heat else 0 for w, s in zip(on, sures)]
            if self._spare is None:
                self._spare = np.empty_like(self._words)

            def lay() -> None:
                try:
                    for b, (_talk, _at, tokens) in zip(before, told):
                        m.fixed.gram(b, tokens)
                    if self.table is not None:
                        self.table.has(told[0][2])
                    m.words_of(told, 0, self._spare, drawn)
                except Exception as exc:  # noqa: BLE001 -- (nobody asks :attr:`hand` for the result)
                    self._not_again(exc)

            if self.hand is not None and words.on():
                self.hand.give(lay)                          # (it lays them behind the launch as well, and is awake then)
            else:
                lay()
            rung = m.rung_of(max(w.at for w in on), sum(counts), m.apart([w.st.talk for w in on]))
            m.paces[P - 1].lately(sum(counts))
            again = getattr(self.hooks, "once_more", None)       # (what the scheduler's side does in front of a launch)
            if again is not None:
                again(rung, [w.i for w, n in zip(on, counts) for _ in range(n)])
        except Exception as exc:  # noqa: BLE001 -- it is for nothing, so nothing may hang on it
            self._not_again(exc)

    def _not_again(self, exc: BaseException) -> None:
        self.again = False
        logger.warning("DS41 ahead: the steps in front of a launch are not gone through beforehand any more (%s: %s)", type(exc).__name__, str(exc)[:200])

    def _chosen(self, on: List[Talker]) -> Tuple[List[Talker], List[int]]:
        """Who is in the next round, and with how many tokens: all of them, or where that is slower the one who has waited longest. No more than the scheduler has slots for (``most``: a hook a scheduler need not have)."""
        m, most, sures = self.m, getattr(self.hooks, "most", lambda owed: None)(self.owed), [w.sure for w in on]
        if any(w.drawn for w in on):
            return self._grown(on, m.fixed.wide if most is None else min(most, m.fixed.wide))
        if most is not None:
            sures = [s[: most - 1] for s in sures]
        if len(on) > 1:
            alone = [w.alone for w in on]
            counts = m.rows_of(sures, alone)
            for w, a in zip(on, alone):
                w.alone = a
            if counts:
                return on, counts
            on = [min(on, key=lambda w: w.turn)]
            sures = [on[0].sure if most is None else on[0].sure[: most - 1]]
        return on, [m._tokens_of(sures[0])]

    def _grown(self, on: List[Talker], most: int) -> Tuple[List[Talker], List[int]]:
        """:meth:`_chosen` where drafts were drawn: a round grows by what may be looked at (deepseek_v41_widths). ``most`` tokens a conversation."""
        m = self.m

        if len(on) > 1:
            alone = [w.alone for w in on]
            counts = m.rows_drawn([self._says(w, most) for w in on], alone)
            for w, a in zip(on, alone):
                w.alone = a
            if counts:
                return on, counts
            on = [min(on, key=lambda w: w.turn)]
        return on, m.rows_drawn([self._says(on[0], most)], [0.0])

    def _says(self, w: Talker, most: int) -> widths.Said:
        sure = w.sure[: most - 1]
        if not w.drawn:
            return widths.Said(sure)
        return widths.Said(sure, min(w.drawn, len(sure)), w.guess, (lambda: self._behind(w, most)) if len(sure) == len(w.sure) and self.texts is not None else None)

    def _behind(self, w: Talker, most: int) -> List[float]:
        """All drafts of ``w`` ride: what follows from them may be looked at now, and the text goes on behind them."""
        w.ids, w.sure, w.match = self.texts.behind(w.st.talk, w.token, w.ids, w.sure, most - 1)
        return w.sure

    def _launch(self, who: List[Talker], counts: List[int], known: Optional[Dict[Talker, Any]] = None, cargo: Optional[Cargo] = None) -> Round:
        """``cargo``: the round reads a piece of a prompt behind the rows of these conversations."""
        m, self.turn = self.m, self.turn + 1
        more = [] if cargo is None else [(cargo.talk, cargo.at, cargo.tokens)]
        number, parts, row = m.fixed.come([(w.st.talk, w.at, n) for w, n in zip(who, counts)] + [(talk, at, len(t)) for talk, at, t in more]), [], 0
        reader = m.fixed.reader() if self.hand is not None and known is not None and cargo is None and words.on() else None
        behind = reader is not None                              # (asked once: a switch may turn while the words are laid)
        for w, n in zip(who, counts):
            tokens, w.turn = [w.token] + w.ids[: n - 1], self.turn
            parts.append(Part(w, w.at, tokens, None if behind else m.fixed.gram(w.before, tokens), row))
            row += n
        if behind:
            return self._launch_first(number, parts, row, known, reader)
        tokens, n, gate, table = [t for p in parts for t in p.tokens] + [t for _talk, _at, some in more for t in some], row, self.gate, self.table
        apart = cargo is not None or m.apart([p.who.st.talk for p in parts])          # (which recordings: those of a conversation alone in the first place, or those that look up whose every token is. Both are there from the start on)
        wide = len(tokens) > m.fixed.most                        # (a recording for prompts: words of its own beside those of the answers)
        rung, heard = m.read_rung(len(tokens)) if wide else m.rung_of(max(p.at + len(p.tokens) for p in parts) - n, len(tokens), apart), []
        gram, drafts = parts[0].gram, [p for p in parts if len(p.tokens) > 1]
        read = m.fixed.reader() if gram is not None and drafts else None               # (then a thread of its own fetches the rows of the drafts, beside the launch)
        asked = None

        for w in self._laying:                               # (a launch that failed has waited for nobody: what was on its way for it is not laid over this round's)
            with contextlib.suppress(Exception):
                w()
        self._laying = []
        for g in (gate, None if table is None else m.embeds):
            if g is not None:
                g.begin(number)                              # (in front of the first of them, wherever it is laid from)
        if cargo is not None and cargo.rows is not None:
            self._lay(n, cargo.rows)
            self._rows[n + cargo.real: len(tokens)] = 0      # (nobody reads what comes of the rows behind the prompt's end)

        def embedding() -> None:
            m.embeds.lay(0, table.take(tokens)), m.embeds.open(number)

        # Rows that have to be read: a thread reads them, lays them and opens their gate. A launch takes 2.6 ms to come back, and the card is at this gate, the round's first one, 0.3 ms after it began
        job = None if table is None or table.has(tokens) else self.reads.submit(embedding)
        if job is not None:
            self._laying.append(job.result)

        def engram() -> None:
            """The rows of the drafts."""
            nonlocal asked
            if read is not None:                             # (it opens the gate itself)
                word = 0 if gate is None else gate.opens(number)
                asked = read.start([(p.gram[1:].numpy(), p.row + 1) for p in drafts], self._rows, word, number)
                self._laying.append(asked.end)
                return
            for p in drafts if gram is not None else ():
                self._lay(p.row + 1, m.fixed.look_up(p.gram[1: m.text.engram.n], torch.tensor(p.tokens[1:])))
            if gate is not None:
                gate.open(number)

        # row by row (nobody reads them in one call): behind the launch, if the round waits for them itself
        late, first = self.late_rows and gate is not None and bool(drafts) and read is None, threading.Lock()

        def rows() -> bool:
            """The late ones. False = another thread has seen to it."""
            if not first.acquire(blocking=False):
                return False
            engram()
            return True

        watch = threading.Timer(self.STUCK, rows) if late and rung not in self.proved else None

        def launched() -> None:
            self.clock.mark("launch")
            if watch is not None:
                watch.cancel()
            if late and rows():
                self.proved.add(rung)
            elif late:
                self.late_rows, self.clock = False, Clock()
                logger.warning("DS41 ahead: the launch of recording %d came back only when the card had passed its gate: from now on a round's rows are read in front of its launch", rung)
            if job is not None:
                job.result()                                 # (a thread of Python: it has the interpreter to itself while this one waits, and the card stands at this gate, the round's first one, already)
            self.clock.mark("rows")                          # (the Engram rows come by a thread of the library's, which needs none: asked for when the round is over, :meth:`_laid`)

        for p in parts if gram is not None else ():
            self._lay(p.row, m.fixed.look_up(p.who.before, torch.tensor(p.tokens[:1])) if known is None else known[p.who])
        if not late:
            engram()
        if table is not None and job is None:
            embedding()
        elif job is not None and not self.late_rows:
            job.result()
        if asked is not None and gate is None:
            asked.end()                                      # (they go with the words)
        if "rows" in self.clock.GAP:
            self.clock.mark("rows")
        mine = [(p.who.st.talk, p.at, p.tokens) for p in parts]
        m.words_of(mine if wide else mine + more, number, self._words, [p.who.drawn for p in parts])
        self._send(len(tokens))
        if wide:
            m.read_round(mine + more, n + cargo.real - 1)
        self.clock.mark("words")
        if watch is not None:
            self._laying.append(watch.cancel)
            watch.start()
        self.starts.reverse()
        begun = self.starts[0]
        over_at = time.perf_counter() + (m.paces[len(parts) - 1].lately(n) - self.BETWEEN_MS if cargo is None else cargo.ms) / 1e3

        def posted() -> None:
            if cargo is not None:
                self._unload(cargo, n)
            self.word = word = Word(None)                    # (in front of the drafter's launch: feed_open)
            heard.extend(m.behind_round(n, self.hooks.draw, *((len(parts),) if apart else ()), **self._looked(parts, n)))
            word.named = heard[0]

        if m.fixed.talks > 1:
            whose = [w.i for w, k in zip(who, counts) for _ in range(k)]                  # (whose every row is: its sampler, its strength)
            self.hooks.rows(whose) if cargo is None or wide else self.hooks.rows(whose, len(tokens) - n)      # (a recording for prompts reads one strength for all of its rows, any other one a row)
        end = self.hooks.launch(rung, launched, posted, begun)
        self.clock.mark("behind")
        m.stats["rows"] += n if cargo is None else 0
        return Round(parts, end, over_at, begun, *heard, word=self.word)

    def _unload(self, cargo: Cargo, first: int) -> None:
        """What the round launched last computes for the prompt, whose rows begin at ``first``: copied behind it, in front of the sampler and the drafter."""
        m, last = self.m, first + cargo.real
        wide = first + len(cargo.tokens) > m.fixed.most
        if wide:
            m.read_answers()
        cargo.row = (m.read_logits if wide else m.round_logits[last - 1: last]).clone()
        if m.drafter is not None:
            cargo.tapped = (m.read_tapped if wide else m.round_tapped)[first: last].clone()

    def _launch_first(self, number: int, parts: List[Part], n: int, known: Dict[Talker, Any], reader: Any) -> Round:
        """:meth:`_launch` of a round that follows another: it goes out with its number alone, and its words and rows are laid by :attr:`hand` while the launch is on its way (deepseek_v41_words). What they say is decided by then, all of
        it: :attr:`hand` has it in lists of its own (``laid``, ``mine``, ``drawn``), and nothing that happens to a conversation afterwards reaches the round. ``reader``: who fetches the Engram rows.

        The card waits at the round's first gate until the thread is through, in every such round. It calls nothing that waits for the card, and the launch does not keep the interpreter, so it always gets there; how long it took says the
        clock's line."""
        m, heard = self.m, []
        apart, drawn = m.apart([p.who.st.talk for p in parts]), [p.who.drawn for p in parts]
        laid, mine = [(p, p.who.before, known[p.who]) for p in parts], [(p.who.st.talk, p.at, p.tokens) for p in parts]
        rung = m.rung_of(max(p.at + len(p.tokens) for p in parts) - n, n, apart)
        for w in self._laying:                               # (as in :meth:`_launch`)
            with contextlib.suppress(Exception):
                w()
        self._laying = []

        def lay() -> None:
            for g in (self.gate, m.embeds):
                if g is not None:
                    g.begin(number)                          # (in front of the first of them)
            m.words_of(mine, number, m.late_words.rows, drawn)
            m.late_words.open(number)                        # (the round's first gate; those of the rows come behind it)
            times.append(time.perf_counter())
            for p, before, row in laid:
                p.gram = m.fixed.gram(before, p.tokens)
                self._lay(p.row, row)
            drafts = [(p.gram[1:].numpy(), p.row + 1) for p in parts if len(p.tokens) > 1]
            if drafts:                                       # (the library's threads fetch them and open the gate themselves)
                asked.append(reader.start(drafts, self._rows, self.gate.opens(number), number))
            else:
                self.gate.open(number)
            if self.table is not None:                       # (else the card reads its rows where they lie)
                m.embeds.lay(0, self.table.take([t for p in parts for t in p.tokens]))
                m.embeds.open(number)

        given, asked, times = [], [], []

        def out() -> None:
            times.append(time.perf_counter())
            given.append(self.hand.give(lay))
            self._laying += [given[0].result, lambda: [a.end() for a in asked]]

        def launched() -> None:
            self.clock.mark("launch")
            given[0].result()                                # (over long since, or the card stands at its first gate; what broke it off is raised here)
            self.clock.laid.append(times[1] - times[0])
            self.clock.mark("rows")

        m.late_words.of(number)
        self.clock.mark("words")
        self.starts.reverse()
        begun = self.starts[0]
        over_at = time.perf_counter() + (m.paces[len(parts) - 1].lately(n) - self.BETWEEN_MS) / 1e3

        def posted() -> None:
            self.word = word = Word(None)                    # (in front of the drafter's launch: feed_open)
            heard.extend(m.behind_round(n, self.hooks.draw, *((len(parts),) if apart else ()), **self._looked(parts, n)))
            word.named = heard[0]

        if m.fixed.talks > 1:
            self.hooks.rows([p.who.i for p in parts for _ in p.tokens])
        end = self.hooks.launch(rung, launched, posted, begun, out=out)
        self.clock.mark("behind")
        m.stats["rows"] += n
        return Round(parts, end, over_at, begun, *heard, word=self.word)

    def _looked(self, parts: List[Part], n: int) -> Dict[str, Any]:
        """The draft meter's look at this round (deepseek_v41_meter), if there is one and a request has a temperature."""
        meter = getattr(self.m, "draft_meter", None)
        filters = None if meter is None or not meter.looks() else self.hooks.filters(n)
        if filters is None:
            return {}
        for t in filters[:4] if self.m._beside is not None else ():
            t.record_stream(self.m._beside)              # (looked at there, let go of here)
        mine = [(p.who.st.talk, p.row, p.tokens[: p.own + 1], list(p.who.sure or ())) for p in parts]          # (what comes out of the text is no proposal of the drafter's)
        return {"look": lambda: meter.look(meter.seen, self.m.round_best, mine, filters)}

    def _lay(self, first: int, rows: Any) -> None:
        """``rows``: a tensor a block, or as they lie in a round."""
        got = rows if isinstance(rows, np.ndarray) else abreast(rows)
        self._rows[first: first + len(got)] = got

    # -- the card
    def _send(self, n: int) -> None:
        """The words of a round of ``n`` tokens and their Engram rows onto the card, in front of its launch."""
        self.m.round_words.copy_(self.words, non_blocking=True)
        if self.rows is not None:
            self.m.fixed.engram[:n].copy_(self.rows[:n], non_blocking=True)

    @staticmethod
    def _there(event: Any) -> bool:
        return bool(event.query())

    @staticmethod
    def _wait(event: Any) -> None:
        event.synchronize()

    def _join(self) -> None:
        """What is launched from here on comes behind the drafter (the host has waited for it: nothing waits here)."""
        m = self.m
        if m._beside is not None:
            torch.cuda.current_stream(m.home).wait_stream(m._beside)
