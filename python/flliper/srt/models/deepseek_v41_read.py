# SPDX-License-Identifier: Apache-2.0
"""The new tokens of a short prompt go through recorded rounds, up to 128 at a time, instead of through a prompt pass.

WHY. A pass has a high price on the host's thread however few rows it has: it launches every block's kernels one by one and settles with every other card who computes which expert. Two new tokens behind a kept
conversation took 190 ms, 57 took 390 -- a recorded round of sixteen rows takes 28 to 32. All other answers stand meanwhile: 173 short questions beside one long answer held it up for 33 of 87 s.

ROWS. Beside the answers' widths there are recordings of 32, 64 and 128 rows for prompts alone (deepseek_v41_server.READ_TOKENS): the same blocks, the head for one row, one conversation in all of them. They share the one pool of the
recordings, and the search goes through them sixteen tokens at a time, so that its scores need no more room than an answer's round has. Which rounds a prompt is cut into is what takes least by their times (:func:`windows`).

HOW. For the scheduler it stays a prompt's pass: its admission, its result and its place in the tree are its own. Only what computes it is another. The conversation's windows go into its rings, as in front of every
answer. Then round by round: the "drafts" behind a round's first token are the prompt's next tokens. Nobody asks whether they stand, for a token that is given cannot be refused. The last round may have more rows
than there are tokens left; the rows behind the prompt's end are what a refused draft leaves, and the answer's first round writes over them. Its logits are the prompt's last token's. The windows stay in the
rings, where the answer goes on from them; the prompt's end is kept out of the rings, as an answer's is, and the drafter reads the rows as behind a pass.

THE ANSWERS GO ON MEANWHILE. Beside a long answer, three others who ask 50 to 300 tokens at a time held it up for 62.6 of 72 s: it made two tokens between two questions. The first rows of a round for prompts alone may be the
answers' next tokens (deepseek_v41_ahead.Ahead.ride): the round's head computes them as well, and the drafter behind it reads them. The scheduler hears of these tokens when it asks for the next ones, behind the prompt. No more than
two or three rounds of them are held back, for it may go on from the first one; what is left of the prompt is read by itself then.

WHERE IT PAYS is measured, not set: the card's clock times every such round and every pass by its rows, and a prompt goes the way that takes least by what the last ones took (:class:`Price`). Now and then one goes the other way,
and what has not been measured for a while goes back to what it took at first, for what is not taken is not measured.

WHAT TAKES THE PASS is named (:meth:`Reader.why_not`): a piece of a longer prompt, several prompts at once, an image, log probabilities of the prompt, somebody who listens to the blocks.

``FLLIPER_DS41_READ_ROWS`` = rows of the widest round for prompts alone, of those the start has recorded (0 = the answers' widths read), read at every prompt, also from the switch file.
``FLLIPER_DS41_READ_ROUNDS`` = 1 (default) | 0 (every prompt by a pass) | n > 1 (at the most so many tokens), read at every prompt, also from the switch file (formhp_pf2b_switches).

Third-party projects: Basalt (MIT; src/program/serve/session_request_read.cpp ``read_windows``, slot_window.cpp): prompts of up to 128 tokens as forced rows of its decode windows. The rule is its, no code; the limit
there is a constant, here it is what the two ways take."""

from __future__ import annotations

import collections
import contextlib
import logging
import math
import os
import statistics
import types
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt import projection as _projection
from flliper.srt.models import deepseek_v41_keep, deepseek_v41_trace
from flliper.srt.models.deepseek_v41_ahead import Cargo
from flliper.srt.models.deepseek_v41_step import abreast
from flliper.srt.speculative import formhp_short_read as short

logger = logging.getLogger(__name__)
MARK, ENV, ROWS_ENV = "DS41 short prompts", "FLLIPER_DS41_READ_ROUNDS", "FLLIPER_DS41_READ_ROWS"
#: prompts a line covers
EVERY = 64
#: the last so many times of a kind say what it takes now; every so many prompts of one length the way goes that is held to be the slower one, if it is not held to be twice as slow
KEEP, RETRY = 9, 32
#: (:class:`Price`) so many of the tables' times stand beside them; what is left of a factor with every prompt that does not measure its kind; old ones that stay when a new one says they still hold; how much one time moves what a width has of its own; times far off that are said one by one
FAITH, FADE, STAY, OWN, JUMPS = 2, 0.8, 3, 0.03, 16
#: (:meth:`Price._here`) so many times of a kind say how fast this machine is, and from how many on
LONG, SOME = 64, 4
#: rounds of a width that are said one by one
FIRST = 5
#: ms as one start had them, one long answer beside three who ask: of a round, and more a row (16 rows 35 to 49, 64 rows 93 to 113; 128 rows 220 to 290 with texts that were all new, which 64 rows took 139 to 199 with); of what stands
#: in front of the rounds and behind them; of a pass by its rows (from 512 on by those of a server with users, 434 to 15 879 rows)
ROUND, ROUND_ROW, AROUND, PASS = 14.0, 1.35, {"begin": 8.0, "end": 4.0}, ((16, 175.0), (64, 285.0), (128, 310.0), (256, 370.0), (512, 470.0), (1024, 590.0), (2048, 800.0), (4096, 1130.0), (8192, 1800.0), (16384, 2800.0))
#: a pass of more rows than that is of a kind of its own: no prompt that may go by rounds has so many, and what it takes says little about one of 200
NARROW = 1024
#: ... and what a round takes more in which answers ride: the host hears its tokens and the drafter's next proposals; what a prompt may wait longer for it so that their drafts have rows, too; and rows for each answer beside a prompt
#: that is longer than the round. LATE: ms a prompt may be read later for all of it
HEARD, EASE, EACH, LATE = 5.0, 10.0, 3, 25.0


def most() -> Optional[int]:
    """Tokens that may go through rounds, by :data:`ENV`; None = as many as pay, 0 = none."""
    raw = os.environ.get(ENV, "").strip().lower()
    if raw in ("", "1", "on", "true", "yes"):
        return None
    try:
        return 0 if raw in ("off", "false", "no") else max(0, int(raw))
    except ValueError:
        return None


def on() -> bool:
    return most() != 0


def _window() -> Any:
    from flliper.srt import formhp_graph_window

    return formhp_graph_window


def read_tokens() -> Tuple[int, ...]:
    from flliper.srt.models.deepseek_v41_server import READ_TOKENS

    return READ_TOKENS


def widest() -> int:
    """Rows of the widest round for prompts alone that may be taken now. (What is recorded was said at the start by the same name: deepseek_v41_server.read_widths.)"""
    raw = os.environ.get(ROWS_ENV, "").strip()
    return int(raw) if raw.isdigit() else max(read_tokens())


def wide_on() -> bool:
    return widest() > 0


def windows(n: int, widths: Sequence[int], ms: Optional[Callable[[int], float]] = None) -> List[Tuple[int, int]]:
    """(tokens, recorded width) of the rounds that read ``n`` tokens, widest first: the ones that take least by ``ms(width)``. All but the last are full. None = every round takes the same: as few as can be, the last as narrow as
    it may be."""
    top = max(widths)
    full = max(0, n // top - 1)                                  # (of a long prompt nobody asks about more than its last two)
    rest, took = n - full * top, {w: (1.0 + w * 1e-6 if ms is None else ms(w)) for w in widths}
    best: List[Tuple[float, int]] = [(0.0, 0)]                   # how long so many tokens take, and the round that ends them
    for k in range(1, rest + 1):
        best.append(min((best[max(0, k - w)][0] + took[w], w) for w in widths))
    out: List[int] = []
    while rest > 0:
        out.append(best[rest][1])
        rest -= out[-1]
    out = [top] * full + sorted(out, reverse=True)
    return [(w, w) for w in out[:-1]] + [(n - sum(out[:-1]), out[-1])] if out else []


def _step(n: int) -> int:
    """Passes are timed by their rows in steps: up to 16, 32, 64, 128 .."""
    return max(16, 1 << (max(1, int(n)) - 1).bit_length())


def _pass(n: int) -> str:
    return "pass" if n <= NARROW else "wide pass"


class Price:
    """What a round of so many rows, what stands in front of and behind the rounds, and a pass of so many rows take now: what each took at one start (:data:`ROUND` .. :data:`PASS`), times by how much all of its kind lie off that lately.

    WHY ONE FACTOR FOR ALL WIDTHS. A new text's experts lie in host RAM, and then every round is dearer, whatever its width. Each width used to have the middle one of its own last nine: rounds of 32 rows stood at the 189 ms of the first
    one ever, and when rounds of 64 had taken 315 ms for a while, prompts went by passes from then on, though such a round took 100 before and after. A way that is not taken is not measured. So nobody asked it any more, and all four
    who talked got 60 tokens a second instead of 73.

    WHAT HOLDS NOW. The factor is the middle one of the kind's last :data:`KEEP` and of :data:`FAITH` that say "as in the tables": one that took long for a reason of its own moves nothing. It goes back to one by a fifth with every prompt
    that does not measure it (:data:`FADE`): the rule of the long prompts' two ways (deepseek_v41_pd.Paces), so that a way nobody takes is asked again. What that one time says decides then: the old ones still hold, and it is left alone twice as long, or they are gone. What a width usually takes more or less than the others is learnt by itself, slowly (:data:`OWN`)."""

    def __init__(self, hear: Optional[Callable[[Tuple[str, int], float], None]] = None) -> None:
        """``hear(key, ms)`` is told every time as it is read."""
        self.hear = hear
        self.ms: Dict[Tuple[str, int], Any] = collections.defaultdict(lambda: collections.deque(maxlen=KEEP))         # (for the line)
        self.open: Any = collections.deque(maxlen=256)
        self.asked: Any = collections.Counter()
        self.last: Dict[str, Any] = collections.defaultdict(lambda: collections.deque(maxlen=KEEP))                     # a kind -> (its size, by how much it was off)
        self.long: Dict[str, Any] = collections.defaultdict(lambda: collections.deque(maxlen=LONG))                     # a kind -> by how much its times were off, for :meth:`_here`
        self.own: Dict[Tuple[str, int], float] = {}
        self.at: Dict[str, int] = {}                             # when a kind was measured last, in prompts
        self.held: Dict[str, int] = {}                           # how often in a row its times still held when it was asked again
        self.said: Dict[str, float] = {}                         # a kind -> the factor the log has of it
        self.prompts = self.jumps = 0

    @staticmethod
    def start(kind: str, n: int) -> float:
        """ms it takes by the tables."""
        if kind in ("pass", "wide pass"):                    # (between the times of its two neighbours; what is wider than all of them goes on as the last two do)
            (a, x), (b, y) = next(((p, q) for p, q in zip(PASS, PASS[1:]) if n <= q[0]), PASS[-2:])
            return x + (y - x) * (max(n, a) - a) / (b - a)
        return AROUND[kind] if kind in AROUND else ROUND + ROUND_ROW * n + (HEARD if kind == "ride" else 0.0)

    def note(self, key: Tuple[str, int], begin: Any, end: Any, n: Optional[int] = None, whose: str = "?") -> None:
        """``n`` = the rows, where ``key`` has a step of them; ``whose`` = the prompt it was, for the line about a jump."""
        self.open.append((key, key[1] if n is None else n, begin, end, whose, self.prompts))

    def _read(self) -> None:
        while self.open and self.open[0][3].passed():
            k, n, a, b, whose, asked = self.open.popleft()
            ms, first, was = max(1e-3, a.until(b)), self.start(k[0], n), self.own.get(k, 1.0)
            held, off = first * self._usual(k[0]) * was, ms / first
            self._again(k[0], off / was, asked)
            usual = self._usual(k[0])
            self.ms[k].append(ms)
            self.last[k[0]].append((k, off))
            self.long["round" if k[0] == "ride" else k[0]].append(off)                          # (where several talk most prompts are read with answers on board)
            self.own[k] = was + OWN * (min(1.7, max(0.6, off / usual)) - was)
            self._jumped(k[0], n, ms, held, whose)
            if self.hear is not None:
                self.hear(k, ms)

    def _jumped(self, kind: str, n: int, ms: float, held: float, whose: str) -> None:
        """Said: a time that is more than twice, or less than half, of what it was held to be (the first :data:`JUMPS`, then every so many), and always when by it all of its kind are."""
        if kind in AROUND:
            return
        now, was = self._usual(kind), self.said.get(kind, 1.0)
        far = lambda a, b: a > 2.0 * b or 2.0 * a < b  # noqa: E731
        turned = far(now, was)
        self.jumps += far(ms, held)
        if turned or far(ms, held) and (self.jumps <= JUMPS or self.jumps % JUMPS == 0):
            name = {"pass": "a pass", "wide pass": "a wide pass", "ride": "a round with answers on board"}.get(kind, "a round")
            logger.log(logging.WARNING if turned else logging.INFO, "%s: %s of %d rows took %.0f ms, held to take %.0f (no. %d of those more than twice off): prompt %s | %s of any width is held to take x%.2f of what it took at first%s",
                       MARK, name, n, ms, held, self.jumps, whose, name, now, f" now, x{was:.2f} when that was last said" if turned else "")
        if turned:
            self.said[kind] = now

    def _again(self, kind: str, off: float, asked: int) -> None:
        """A time of this kind, ``off`` from what it took at first. Behind prompts that went the other way it is the one that says whether the old ones still hold: they do, and it is asked half as often from now on, but no more than :data:`STAY` of them stay, for it may
        lie between them and the first ones; or they are gone. ``asked`` = the number of its prompt. (It may be read only when the one behind that has gone: the card was not through with it.)"""
        last = self.at.get(kind)
        self.at[kind] = max(asked, last or 0)
        if last == asked:                                        # (another round of the prompt whose first one has said it)
            return
        if last is None or asked - last <= 1:                    # (the last prompt has measured it as well)
            self.held[kind] = 0
        elif abs(math.log(off / self._lately(kind))) < abs(math.log(off / self._back(kind))):
            self.held[kind] = min(3, self.held.get(kind, 0) + 1)
            self.last[kind] = collections.deque(list(self.last[kind])[-STAY:], maxlen=KEEP)
        else:
            self.held[kind] = 0
            self.last[kind].clear()

    def _back(self, kind: str) -> float:
        """Where a factor goes back to: to this machine's. Of rounds with answers on board to that of all others: the text is as new for either."""
        return self._usual("round") if kind == "ride" else self._here()

    def _here(self) -> float:
        """By how much this machine is slower (or faster) than the one of the tables: what the quickest quarter of the last :data:`LONG` rounds, or passes, are off by, whichever are off by less. Not the middle, for texts that are new take
        longer anywhere; and not one kind alone: rounds may be dear for an hour while passes are not. A kind that has shown fewer than :data:`SOME` counts as one: it looks cheap on a slow machine then, and is asked."""
        return min(sorted(v)[len(v) // 4] if len(v) >= SOME else 1.0 for v in (self.long["round"], self.long["pass"]))

    def _lately(self, kind: str) -> float:
        return statistics.median([off / self.own.get(k, 1.0) for k, off in self.last[kind]] + [self._back(kind)] * FAITH)

    def _usual(self, kind: str) -> float:
        """By how much all of this kind lie off now."""
        back = self._back(kind)
        return back + (self._lately(kind) - back) * FADE ** (max(0, self.prompts - self.at.get(kind, 0) - 1) / 2 ** self.held.get(kind, 0))

    def of(self, key: Tuple[str, int]) -> Optional[float]:
        """The middle one of the last of just these, None = there was none (for the line)."""
        self._read()
        v = self.ms.get(key)
        return sorted(v)[len(v) // 2] if v else None

    def _takes(self, kind: str, size: int, n: Optional[int] = None) -> float:
        self._read()
        return self.start(kind, size if n is None else n) * self._usual(kind) * self.own.get((kind, size), 1.0)

    def round(self, w: int) -> float:
        """ms of a round of ``w`` rows."""
        return self._takes("round", w)

    def ride(self, w: int) -> float:
        """... in which answers ride along."""
        return self._takes("ride", w)

    def rounds(self, widths: Sequence[int]) -> float:
        """ms of a reading by rounds of these widths, and of what stands around them."""
        return sum(self.round(w) for w in widths) + sum(self._takes(kind, 0) for kind in AROUND)

    def a_pass(self, n: int) -> float:
        """... of a pass of ``n`` rows."""
        return self._takes(_pass(n), _step(n), n)

    def by_rounds(self, n: int, widths: Sequence[int], gain: float = 0.0) -> bool:
        """``gain``: ms that others get out of it if it goes that way."""
        self.prompts += 1
        mine, whole = self.rounds(widths) - gain, self.a_pass(n)
        self.asked[_step(n)] += 1
        other = self.asked[_step(n)] % RETRY == 0 and max(mine, whole) < 2.0 * min(mine, whole)
        return (mine < whole) != other


class Reader:
    """``m``: the model (deepseek_v41_server). ``launch(recording)`` = a recorded round goes out, with what the runtime does in front of one and behind it."""

    def __init__(self, m: Any, launch: Callable[[int], Any]):
        self.m, self.launch, self.price = m, launch, Price(self._timed)
        self.first: Any = collections.Counter()                  # (times of the rounds for prompts alone that have been said one by one)
        self.answers = tuple(m.pace.sizes)                       # the recordings of an answer's rounds; behind them those for prompts alone
        reads = m.fixed.reads if m.fixed is not None else 0
        self.widths = self.answers + tuple(w for w in read_tokens() if w <= reads)
        self.said: Dict[str, int] = {}
        self.whose = "?"                                         # the prompt in hand, for a line about its times
        self.asks: Any = None                                    # ... its request, until its way is chosen
        self.took: Dict[str, List[int]] = {"rounds": [], "a pass": []}

    # -- which way
    def why_not(self, first: int, slots: Sequence[int], lens: Sequence[int], whole: Optional[Sequence[int]], reqs: Sequence[Any]) -> Optional[str]:
        """Why this prompt is no question for the rounds; None = it is one."""
        m = self.m
        if len(slots) != 1 or len(reqs) != 1:
            return "several at once"
        if whole is None:
            return "somebody reads more than its last row"
        if first + lens[0] != whole[0]:
            return "not its end"
        keeper = self._keeper()
        middle = getattr(m, "middle", None)                      # (the card may be further than the runtime's pass: the state stands behind ``first`` then, and nobody would take it for the same prompt's)
        if first and (keeper is None or keeper.continues(reqs[0], m._states.get(slots[0]), first)) or middle is not None and middle.req is reqs[0]:
            return "a piece of a longer one"
        if m._bench is not None or m.text.tap is not None or deepseek_v41_trace.folder():
            return "somebody listens to the blocks"
        if getattr(reqs[0], "multimodal_inputs", None) is not None:
            return "an image"
        self.whose, self.asks = f"{str(getattr(reqs[0], 'rid', '?'))[-60:]}, {lens[0]} tokens behind {first}", reqs[0]
        return None

    def by_rounds(self, n: int) -> bool:
        up_to = most()
        if up_to is not None and n > up_to:
            return False
        widths = [w for _k, w in self.windows(n)]
        return self.price.by_rounds(n, widths, self._gain(len(widths)))

    def _gain(self, rounds: int) -> float:
        """What the answers that stand still for this prompt get out of it if it is read by so many rounds, ms: they ride in some of these, and need as many fewer of their own; beside a pass they have nothing. The prompt waits for
        that no longer than it does for a ride (:data:`LATE`)."""
        req, self.asks = self.asks, None
        on = [] if req is None else self._aboard(None, req)
        if not on:
            return 0.0
        a = self.m.rounds_ahead
        return min(LATE, min(rounds, a.may_keep() - len(a.kept)) * self.m.paces[len(on) - 1].lately(len(on)))

    def windows(self, n: int, first: int = 0) -> List[Tuple[int, int]]:
        """The rounds of a prompt's last ``n`` tokens, from place ``first`` on. (Rows behind the prompt's end have places, too, and behind the context there are no more than an answer's round needs.)"""
        f, most = self.m.fixed, widest()
        widths = self.answers + tuple(w for w in self.widths[len(self.answers):] if w <= most)
        while True:
            got = windows(n, widths, self.price.round)
            if first + n + got[-1][1] - got[-1][0] <= f.ctx + f.wide or len(widths) == len(self.answers):
                return got
            widths = widths[:-1]

    def begins(self) -> Any:
        """Where the card's clock stands."""
        return short._Mark(self.m.home)

    def _timed(self, key: Tuple[str, int], ms: float) -> None:
        """What the first :data:`FIRST` rounds of every width for prompts alone took is said at once: nobody has timed them on this card."""
        kind, rows = key
        if kind == "round" and rows not in self.answers and self.first[rows] < FIRST:
            self.first[rows] += 1
            logger.info("%s: round %d of %d rows for a prompt alone took %.1f ms", MARK, self.first[rows], rows, ms)

    def _took(self, key: Tuple[str, int], begin: Any, n: Optional[int] = None) -> Any:
        """From ``begin`` to here was that; -> where the clock stands now. ``n`` = its rows, where ``key`` has a step of them."""
        end = self.begins()
        self.price.note(key, begin, end, n, self.whose)
        return end

    def passed(self, n: int, begin: Any) -> None:
        """A prompt's ``n`` last tokens went through a pass that began at ``begin``, and all of it is launched."""
        self._took((_pass(n), _step(n)), begin, n)
        self._count("a pass", n)

    # -- by rounds
    def _keeper(self) -> Any:
        k = self.m.keeper
        return k if k is not None and k.tree is not None else None

    def read(self, own: torch.Tensor, first: int, slot: int, req: Any, begin: Any) -> torch.Tensor:
        """The tokens ``own`` (on the host) from ``first`` on; -> fp32 [1, vocabulary], the last one's logits. ``begin`` = where the card's clock stood in front of it.

        One that breaks off leaves the conversation as it stood in front of it: its windows lie where a prompt's do (``between``), untouched, and the rings, whose oldest rows may be written over by then, are nobody's. Whoever
        reads the prompt again begins there."""
        m, f, keeper, n = self.m, self.m.fixed, self._keeper(), int(own.shape[0])
        parts = self.windows(n, first)
        st = m._state_for(slot, first, req, keeper, first + n)
        f.reach(min(first + n + (max(self.widths) if self._aboard(st, req) else parts[-1][1] - parts[-1][0]), f.ctx + f.wide))            # (the rows behind the prompt's end may be the first ones of a new piece of memory: now, not between two rounds)
        if keeper is not None:
            keeper.before(st, own.numpy())
        req.__dict__.pop("ds41_ahead", None)                      # (rows asked for in one piece, for a pass)
        stood = st.pos, st.ngram
        f.enter(st)
        try:
            return self._all(st, own, first, parts, req, keeper, begin)
        except BaseException:
            (st.pos, st.ngram), f.owner = stood, None
            with contextlib.suppress(Exception):                 # (what broke it off is said, not this)
                self._behind().synchronize()                     # a round that is out reads its rows still: under the next one's number it would count them as lost, and every round behind it with them
            raise

    # -- .. with the answers
    def _aboard(self, st: Any, req: Any) -> List[Any]:
        """Whose next tokens may ride along (deepseek_v41_ahead.Talker)."""
        a = getattr(self.m, "rounds_ahead", None)
        if a is None:
            return []
        return [w for w in a.aboard(None if _projection.runtime() is None else _projection.scale_of(req)) if w.st is not st]

    def _ride_sizes(self, answers: int) -> List[int]:
        """Rows of the recordings that may carry them: rounds of several conversations, and those for prompts."""
        most = widest()
        return [w for w in self.m.paces[min(answers + 1, len(self.m.paces)) - 1].sizes if w > answers] + [w for w in self.widths[len(self.answers):] if w <= most]

    def _ride_room(self, n: int, at: int, answers: int, late: float = LATE) -> Optional[Tuple[int, int, float]]:
        """Beside ``n`` tokens of a prompt from ``at`` on, by what the rounds take: (how many of these the next round reads, rows ``answers`` answers may have in it together, one each at the least; ms the prompt is read later than by itself).
        It is to be read as soon as it can be with them on board, and :data:`EASE` ms later if that gives their drafts room, but no more than ``late`` ms later in all. None = there is no such round, or the prompt by itself and a round of
        the answers' own behind it take less. (Asked before anybody looks at the drafts.)"""
        f, alone = self.m.fixed, lambda n: sum(self.price.round(w) for _k, w in self.windows(n, at)) if n > 0 else 0.0  # noqa: E731
        ways = []
        for w in self._ride_sizes(answers):
            most = f.wide if w <= f.most else w                     # (tokens of one conversation)
            rows = min(f.most, w - n) if n <= min(w - answers, most) else max(answers, min(answers * EACH, w - 1))
            mine = min(n, w - rows, most)
            if mine > 0 and at + w - answers <= f.ctx + f.wide:     # (the rows behind the prompt's end have places, too)
                ways.append((self.price.ride(w) + alone(n - mine), w, mine, rows))
        ms, _w, mine, _rows = min(ways, default=(float("inf"), 0, 0, 0))
        itself = alone(n)
        if ms - itself > min(late, self.m.paces[answers - 1].lately(answers)):
            return None
        _w, t, mine, rows = max((w, t, k, rows) for t, w, k, rows in ways if t <= min(ms + EASE, itself + late) and k >= mine)
        return mine, rows, max(0.0, t - itself)

    def _all(self, st: Any, own: torch.Tensor, first: int, parts: List[Tuple[int, int]], req: Any, keeper: Any, begin: Any) -> torch.Tensor:
        """The rounds ``parts`` and what stands behind them; the windows of ``st`` are in the rings. Where answers ride along, the first rounds are others, and the last ones read what these leave."""
        m, f, e = self.m, self.m.fixed, self.m.text.engram
        g, gram, tokens = 0 if e is None else e.n - 1, f.gram(st.ngram, own), own.tolist()
        tapped, i = [], 0
        rows = lambda i, k: None if e is None else f.look_up(gram[i: i + g], own[i: i + k])  # noqa: E731 -- (the Engram rows of a round's tokens, read from the file)
        last, n, row, late = ("begin", 0), len(tokens), None, LATE                       # (``last``: what the card's clock times until the next round goes out)
        while i < n:
            on = self._aboard(st, req)
            room = self._ride_room(n - i, first + i, len(on), late) if on else None
            if room is None:
                break
            late -= room[2]
            counts = m.rounds_ahead.share(on, room[1])
            k, sizes = sum(counts), self._ride_sizes(len(on))
            width = min((w for w in sizes if w >= k + room[0]), default=max(sizes))
            real = min(n - i, width - k, m.fixed.wide if width <= m.fixed.most else width)
            got = rows(i, real)
            if i == 0:
                _window().reading_begins()                       # (the experts that have come meanwhile are there for the prompt's first round, whoever rides in it. No answer's round is out: it has been heard. Its time is no round's)
            begin, last = self._took(last, begin), ("ride", width)
            cargo = Cargo(st.talk, first + i, tokens[i: i + real] + [tokens[-1]] * (width - k - real), real, None if got is None else abreast(got), max(0.0, self.price.ride(width) - HEARD))
            m.rounds_ahead.ride(on, counts, cargo)
            if m.drafter is not None:
                tapped.append(cargo.tapped)
            row = cargo.row
            st.pos, i = st.pos + real, i + real
            if e is not None:
                st.ngram = gram[i: i + g].clone()
        if i:
            parts = self.windows(n - i, first + i) if i < n else []
        got, over = rows(i, parts[0][0]) if parts else None, None
        for at, (real, width) in enumerate(parts):
            if over is not None:
                over.synchronize()                               # (a round reads its rows where the next one's are laid)
            if i == 0:
                _window().reading_begins()                       # (.. nobody rides)
            begin, last = self._took(last, begin), ("round", width)
            self._round(st, first + i, tokens[i: i + real] + [tokens[-1]] * (width - real), real, got, req)
            wide = width not in self.answers
            if m.drafter is not None:
                tapped.append((m.read_tapped if wide else m.round_tapped)[:real].clone())
            over = self._behind()
            st.pos, i = st.pos + real, i + real
            if e is not None:
                st.ngram = gram[i: i + g].clone()
            got = None if at + 1 == len(parts) else rows(i, parts[at + 1][0])            # (beside the round)
            if at + 1 < len(parts):
                _window().look_reading()                         # the experts its scan has loaded switch while it runs, for the next one (behind the last one: where the scheduler waits for the token)
        if parts:
            row = (m.read_logits if wide else m.round_logits[real - 1: real]).clone()
        begin = self._took(last, begin)
        if tapped:
            last, hidden = torch.cat(tapped)[-(m.cfg.window + m.text.back):], m.cfg.hidden
            st.tapped = {l: last[:, k * hidden: (k + 1) * hidden] for k, l in enumerate(m.drafter.targets)}
            m.read_prompt(st, st.pos)
        if keeper is not None:
            keeper.rounds_read(st)
        self._took(("end", 0), begin)
        self._count("rounds", len(tokens))
        return row

    def _round(self, st: Any, at: int, tokens: List[int], real: int, rows: Any, req: Any) -> None:
        """One round of ``tokens`` at ``at``, of which the first ``real`` are the prompt's; ``rows`` = their Engram rows, a tensor a block."""
        m, f, width = self.m, self.m.fixed, len(tokens)
        number = f.come([(st.talk, at, width)])
        if rows is not None:
            here = abreast(rows)
            if f.gate is not None:
                f.gate.begin(number), f.gate.lay(0, here)
                f.gate.rows[real: width] = 0                     # (nobody reads what comes of the rows behind the end)
                f.gate.open(number)
            else:
                f.engram[real: width].zero_()
                f.engram[:real].copy_(torch.from_numpy(here))
        if m.embeds is not None:
            m.embeds.begin(number), m.embeds.lay(0, m.trunk.embed.take(tokens)), m.embeds.open(number)
        wide = width not in self.answers
        if wide:
            m.read_round([(st.talk, at, tokens)], real - 1)
            m.round_words[-1:].fill_(number)
        else:
            m.round_words.copy_(torch.from_numpy(m.words_of([(st.talk, at, tokens)], number)))
        if _projection.runtime() is not None:                    # (a round's strengths are read a row, or a request where there is one place or one conversation in all of it)
            _projection.before_run(types.SimpleNamespace(reqs=[req] * (width if f.talks > 1 and not wide else 1)))
        with _window().takes(1e-3 * self.price.round(width)):
            self.launch(m.read_rung(width) if wide else m.rung_of(at, width, m.apart([st.talk])))

    def _behind(self) -> Any:
        """An event behind the round launched last."""
        if self.m.home.type != "cuda":
            return types.SimpleNamespace(synchronize=lambda: None)
        e = torch.cuda.Event(blocking=True)
        e.record()
        return e

    # -- said
    def _count(self, way: str, n: int) -> None:
        self.took[way].append(n)
        r, p = self.took["rounds"], self.took["a pass"]
        if len(r) + len(p) < EVERY:
            return
        ms = {k: round(v, 1) for k in sorted(set(self.price.ms) | {("begin", 0), ("end", 0)}) for v in (self.price.of(k),) if v is not None}
        logger.info("%s: the last %d: %d by rounds (%s tokens), %d by a pass (%s tokens) | ms a round by its rows %s, with answers on board %s, in front of them %s, behind them %s | ms a pass of up to so many rows %s | reckoned with now: a round %s, a pass %s; this machine x%.2f of the times it began with | %s (%s=0: every one by a pass)", MARK,
                    len(r) + len(p), len(r), self._range(r), len(p), self._range(p), {w: v for (k, w), v in ms.items() if k == "round"}, {w: v for (k, w), v in ms.items() if k == "ride"}, ms.get(("begin", 0)), ms.get(("end", 0)),
                    {n: v for (k, n), v in ms.items() if k in ("pass", "wide pass")}, {w: round(self.price.round(w)) for w in self.widths}, {n: round(self.price.a_pass(n)) for n in (32, 64, 128, 256, 512)}, self.price._here(), "; ".join(f"{k}: {v}" for k, v in sorted(self.said.items())) or "all were asked about", ENV)
        self.took, self.said = {"rounds": [], "a pass": []}, {}

    @staticmethod
    def _range(n: List[int]) -> str:
        return f"{min(n)} to {max(n)}" if n else "no"

    def not_asked(self, why: str) -> None:
        self.said[why] = self.said.get(why, 0) + 1
