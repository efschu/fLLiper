# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash, FORMHP-PD: a long prompt in wide pieces on the host's card alone (``formhp_pd_supply``: every expert once a piece, unpacked, those of other places come in ahead).

Up to the last source of compressed rows (block 20) every block computes every token, behind it the prompt's last ones only (:meth:`V41Text.spared`). So the pieces run through the 20 lower blocks. What the
last one leaves of the prompt's last :meth:`V41Text.owed` tokens goes on through the upper 20 at once, in the form with the partner cards (:meth:`V41Text.rest`): with few rows an expert every card computes
the ones it holds. (``FLLIPER_FORMHP_PD_END`` = 0: the pieces end in front of those tokens, which go through all 40 blocks as ever -- and bring every expert of the lower 20 in once more.)

A piece is as wide as the card's free memory allows, not as the runtime's pass: it may be ahead of the runtime. The passes that follow find their tokens computed until the runtime has caught up; the state's
position says how far it is, and the keeper of the prompt's beginning (``deepseek_v41_keep``) goes by the runtime's tokens anyway.

Inside a block the attention and the shared expert run over ranges of a piece (:data:`RANGE`), one behind the other, and the experts over all of it (:class:`Piece`): what stands beside the piece's streams is
one range's, not the piece's.

Which way a prompt's middle goes is decided by what both have taken here (:class:`Paces`). A piece that fails for want of memory leaves the state as it was, and the prompt goes on as ever.

Switches: ``FLLIPER_FORMHP_PD`` (1 = by the measured times, the default: 100 962 tokens in 20.5 s against 27.3, and shorter prompts the way that is faster for them; 0 = off; 2 = whenever
a middle is long enough for a piece), ``FLLIPER_FORMHP_PD_ROWS`` (tokens of a piece
at the most), ``FLLIPER_FORMHP_PD_RING`` (experts on their way at once; unset = by the room a piece leaves), ``FLLIPER_FORMHP_PD_RANGE`` (rows the dense part of a block computes at once)."""

from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import gc
import logging
import math
import os
import re
import sys
import threading
import time
import types
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from flliper.srt import formhp_pd_form as form
from flliper.srt.formhp_pd_plan import piece_seconds
from flliper.srt.formhp_pd_help import HelpFailed
from flliper.srt.formhp_pd_supply import CARD, OWN, PUSH, RAM, THERE, Supply
from flliper.srt.models import deepseek_v41 as D

logger = logging.getLogger(__name__)
MARK = "FORMHP-PD"
#: its name in the card's books
BOOKED = "a prompt's middle (FORMHP-PD)"
ENV, ENV_ROWS, ENV_RING, ENV_RANGE, ENV_END, ENV_HELP = "FLLIPER_FORMHP_PD", "FLLIPER_FORMHP_PD_ROWS", "FLLIPER_FORMHP_PD_RING", "FLLIPER_FORMHP_PD_RANGE", "FLLIPER_FORMHP_PD_END", "FLLIPER_FORMHP_PD_HELP"
#: tokens of a piece: at the least (an expert has too few rows below), at the most, and what a width is a multiple of. How wide one is says the card's room (7.3 GiB, some 38 000 tokens beside a ring
#: of 192); unpacking the experts and what they wait for is paid once a piece, so three of 33 654 tokens are 7 % faster than four of 25 241, by the timeline
LEAST, MOST, STEP = 4096, 49152, 512
#: ... as they are for prompts of 30 000 to 230 000 tokens (29 927 to 45 862 of them, 32 761 where all cards compute)
WIDE = 32768
#: experts of the ring at the least and at the most, and of one wave (the kernel sorts a block's lanes once a wave). While a block's dense part is computed no expert leaves the ring. Pieces of 25 240
#: tokens: 114 ms a block, in which 190 experts come (0.6 ms each, with what the loader stands between them); 192 places were full for 0.8 to 0.95 s a piece, and the card waited 0.3 to 0.39 s for the rest of a
#: block's 365. By the timeline 224 places end that wait
RING, RING_MOST, WAVE = 64, 256, 32
#: rows of a piece the dense part of a block computes at once (4 096 are 2 % faster than 8 192, and leave half a GiB for wider pieces and a longer ring)
RANGE = 4096
#: bytes a token of a piece takes (streams 80 KiB, the experts' rows 10 and their sums 20, picks 4, what they are mixed with), until a piece here has said it; and of one range, by a probe
#: (8 192 rows of a block with its search: 1 036 MiB)
TOKEN_BYTES, RANGE_BYTES = 118 << 10, 138 << 10
#: ... of a token whose streams stand in fp16 (40 KiB less) and whose picks in 32 bits (2 KiB less)
HALF_TOKEN_BYTES = 76 << 10
#: 1 = the streams of a piece on this card alone stand in fp16 and go through the pipeline's launches (``deepseek_v41_stage.Fed``), where the card has them; 0 = in fp32, as before. Read at every piece, also from the switch file
ENV_HALVES = "FLLIPER_FORMHP_PD_HALVES"
#: of the card's free memory that stays free beside the near-OOM line and the user's reserve: what other threads allocate meanwhile
SLACK = 256 << 20


#: what holds where nobody has said otherwise: the pieces by the measured times; the partner cards' part in them not, until it saves time (experts 2.55 -> 1.74 s a piece of 33 654 tokens, 1.64 s of waiting
#: for the cards' sums and adding them)
LEVEL, HELPED = 1, False


def level() -> int:
    return _int(ENV, 0, LEVEL)


def helped() -> bool:
    return (os.environ.get(ENV_HELP, "").strip() or str(int(HELPED))) != "0"


def _a_card_is_out() -> bool:
    """A partner card is out of the running server, or on its way (FORMHP-CARDS): the pipeline needs all of them, a prompt goes the ordinary way."""
    m = sys.modules.get("flliper.srt.formhp_cards")
    return m is not None and m.pipeline_rests()


def _int(name: str, least: int, default: int) -> int:
    try:
        return max(least, int((os.environ.get(name) or "").strip() or default))
    except ValueError:
        return default


class Experts(NamedTuple):
    """What an expert of a format takes: ms the 5090 needs to unpack one and for a row of his, us of one with so many rows on the others, ms one is on his way out of the RAM, his bytes. And what prompts take with such ones, until
    those here say otherwise: a pass with the partner cards (:data:`Paces.EVER`), how much longer one through all cards takes than the plan's walk, by whether it has few pieces (:data:`LONGER`), and s of its last tokens
    through the upper blocks (``end``)."""
    unpack: float
    product: float
    of_3080: Sequence[Tuple[int, float]]
    of_v100: Sequence[Tuple[int, float]]
    load: float
    bytes: int
    ever: Tuple[float, float, float] = (0.7, 2.1, 1.1)
    longer: Mapping[bool, float] = {True: 1.0, False: 1.0}
    end: float = 1.5
    first: float = 0.0                                           # s more of a prompt's first pass with the partner cards: its topic's experts come in then
    stays: float = 1.0                                           # as ``longer``, where the experts of a card's blocks stay with it for the prompt
    comes: float = 0.0                                           # GB/s at which experts came to this card in the pipeline, from everywhere at once (0 = nobody has looked)
    opens: Tuple[float, float] = (0.0, 0.0)                      # s more of a wide piece that begins a prompt, and of one behind a pass: the card is emptied for it, and what it held comes back


#: EXL3: twenty starts. GGUF (IQ1_S, blocks 0 to 19): one block with all of its 384 experts on a 5090, a 3080 and a V100, each alone, the RTX cards by GGUF-TILES in calls of 32 (16 or 64 are as fast), a V100 by GGUF-FUSED in calls of 16; the 5090 a fifth
#: more, as EXL3 takes a fifth more in a prompt. (Every prompt corrects them.)
EXPERTS = {"exl3": Experts(0.176, 0.344e-3, ((32, 282), (128, 404), (256, 554), (384, 705)), ((32, 411), (128, 527), (256, 652), (384, 788)), 0.58, 11_100_000),
           "gguf": Experts(0.0094, 0.49e-3, ((32, 55), (64, 96), (256, 339), (384, 498), (512, 656)), ((8, 63), (32, 78), (128, 193), (256, 352), (512, 670)), 0.36, 6_912_000,
                           # (102 499 tokens in 13 passes 15.9 s with the pauses between them, 102 472 in seven 14.1, 226 227 in 28 35.0; and through all cards, two pieces on a partner card, 14.4 s for 13.4 and 28.3 for 25.7)
                           (0.35, 0.95, 1.1), {True: 1.07, False: 1.1}, 0.6,
                           # (seven starts, 34 pieces and 60 passes: 14 930 tokens 2.68 s, the 14 296 behind them 1.76 to 1.88; 33 700 tokens 5.5 to 6.6 s as a prompt's first piece and 4.7 to 5.0 behind another, 26 270 4.0 and 3.7)
                           # (experts that stay: 226 227 tokens in seven pieces 24.1 s for 23.1 reckoned, 155.2 GB in the 9.4 s in which any came)
                           0.9, 1.04, 16.5, (1.2, 0.5))}


def experts() -> Experts:
    return EXPERTS["gguf" if form.gguf() else "exl3"]


class Paces:
    """What a prompt takes from here to its end, either way, in s.

    With the partner cards (:meth:`ever`) it goes in passes as wide as the runtime's. A pass takes a time of its own, however few tokens it has (the experts that come in for it), one for its tokens, and the one
    that ends the prompt takes the upper blocks' on top: three numbers, :data:`EVER`, as measured until passes here say otherwise. A fourth is what a prompt's first pass takes more (its topic's experts come in).
    They are fitted to the passes, the old ones fading, and held to where they began as loosely as :data:`LOOSE` says: passes that are all alike say what such a pass takes, not how it splits.

    WHY THE FIRST ONE BY ITSELF. Without it, it stood for all of a prompt's passes; and a prompt that went over to wide pieces behind its first pass showed nothing but first ones. So the partner cards' way looked dearer with every
    prompt (10.4, 11.7, 11.5, 12.0 s for 67 000 tokens that take 9.6), and nobody went it to the end any more, which would have said otherwise.

    A wide piece (:meth:`piece`) by the timeline of its experts (``formhp_pd_plan.piece_seconds``) out of a probe on a 5090, ms: a row of a block's dense part, an expert unpacked and a row of it
    multiplied. ``load`` = an expert on its way, and ``scale`` = a piece against that timeline, are what the pieces here have taken. However few tokens it has, a piece lasts as long as its experts come: that is
    what keeps a short prompt with the partner cards, and what makes the wide pieces of a long one worth more than a long ring. Behind the last piece the upper blocks run once with all cards: ``end``. The first piece takes more than those behind it (``opens``)."""

    #: s a pass, s of 10 000 tokens of it, s more of a prompt's last one (two starts: passes of 11 720 tokens in 3.1 s and of 14 832 in 3.8, last ones of 7 170 in 3.9 and of 11 398 in 4.3; 100 962 tokens in
    #: 27.3 s): with EXL3 experts, others say their own (:class:`Experts`); how far off each may be (s), and how far apart passes that are alike lie
    EVER, LOOSE, APART = Experts._field_defaults["ever"], (0.7, 0.6, 0.5, 0.5), 0.3
    #: a prompt that has begun goes over to the other way only if that takes so much less of what is left of it: the times are not known better than that, and each change has its price
    CHANGE = 0.1
    #: what is left of a way's own times with every prompt that goes another one (half of it after three); and with every such prompt a way may be reckoned so much dearer than the others and is asked all the same, up to that much:
    #: the times it began with may be too dear as well. (What it costs is no more than :data:`MORE` of every prompt: one of twenty takes a tenth longer.)
    FADE, MORE, AT_MOST = 0.8, 0.005, 0.25
    #: (:meth:`_machine`) so many passes, or pieces, say how fast this machine is, and from how many on
    LONG, SOME = 32, 3
    END, SCALE = Experts._field_defaults["end"], 1.05
    WINDOW, READS, SOURCE, DEEPER = 3.2e-3, 4.3e-3, 4.6e-3, 3.5e-5                       # (DEEPER: a source's row and a thousand tokens)

    def __init__(self, cfg: Any = None) -> None:
        self.experts = experts()
        self.EVER, self.END = (*self.experts.ever, self.experts.first), self.experts.end
        self.opens = list(self.experts.opens)
        self.cfg, self.scale, self.load, self.end, self.split = cfg, self.SCALE, self.experts.load, self.END, None
        self.held = np.diag([(self.APART / s) ** 2 for s in self.LOOSE])
        self.seen, self.said = np.zeros((4, 4)), np.zeros(4)
        #: of either way: its times as they stood when the last prompt went it, how many went another since (``spent``: when it was last tried for being nearly as fast), and how often the old ones were found to hold
        self.left = {way: types.SimpleNamespace(was=None, gap=0, spent=0, held=0) for way in ("cards", "pieces")}
        self.here, self.offs = 1.0, {way: collections.deque(maxlen=self.LONG) for way in self.left}
        self.between = collections.deque(maxlen=self.LONG)   # .. of the passes that neither begin nor end a prompt: what this machine is known by
        self.new: set = set()                                # what of a piece's times the next one says alone: the old ones are gone, and the first ones are another prompt's, or another machine's
        self.whose, self.jumps = "?", 0                      # the prompt in hand, for a line about its times; times more than twice off

    # -- with the partner cards
    def took(self, tokens: int, before: int, seconds: float, ends: bool = False, begins: bool = False) -> Optional[bool]:
        """A pass over ``tokens`` with ``before`` in front of them; ``ends`` = the prompt's last one, ``begins`` = its first one here. -> True = this way was asked again, by a prompt behind others that went another; None = so few
        tokens say nothing about that: what a pass takes for itself is most of their time, and the old times and the first ones lie closer together than two such passes. (One with another behind it is as wide as they are in this prompt, and it is for those that the question is asked: half as many do.)"""
        if tokens < LEAST // 2 or seconds <= 0.0:
            return None
        if tokens < (2 * LEAST if ends else LEAST):
            with self._beside("cards"):
                self._learnt(tokens, before, seconds, ends, begins)
            return None
        reckons = lambda: self._pass(tokens, ends, begins) + self._deeper(tokens, before)  # noqa: E731
        self._jumped(f"a pass of {tokens} tokens behind {before} with the partner cards", seconds, reckons())
        asked = self._again("cards", seconds, begins, reckons, between=not ends and not begins)
        self._learnt(tokens, before, seconds, ends, begins)
        return asked

    def _learnt(self, tokens: int, before: int, seconds: float, ends: bool, begins: bool) -> None:
        """A prompt's first pass and its last one say what they take MORE than one between them, and nothing else. What makes them shorter than they were held to be went into the time of every pass before: four short prompts and one of
        two passes, and the 27 between the ends of the next long one, none of which had been seen yet, were reckoned at 0.8 s, not at the 1.13 they had begun with and took. 234 456 tokens beside seven answers went that way for 23 s
        and took 36; through all cards 26. (As few short prompts behind a long one said the same: what it had shown fades with every pass.)"""
        x, y = np.array([1.0, tokens / 1e4, float(ends), float(begins)]), min(seconds - self._deeper(tokens, before), 2.0 * self._pass(tokens, ends, begins))
        if ends or begins:
            x[:2], y = 0.0, y - self._pass(tokens, False)
        self.seen, self.said = 0.85 * self.seen + np.outer(x, x), 0.85 * self.said + x * y

    def _pass(self, tokens: int, ends: bool, begins: bool = False) -> float:
        a = np.linalg.solve(self.held + self.seen, self.held @ self._ever() + self.said)
        return max(0.01 * tokens / 1e4, float(a @ np.array([1.0, tokens / 1e4, float(ends), float(begins)])))

    def _deeper(self, tokens: int, before: int) -> float:
        """What the search of the compressed rows takes the longer the more of them there are, either way."""
        reads = sum(1 for l in self.cfg.kv_sources[:-1]) if self.cfg is not None else 0
        return 1e-3 * reads * self.DEEPER * tokens * (before + tokens / 2) / 1e3

    def ever(self, tokens: int, before: int, width: int, ends: bool = True, begins: bool = False) -> float:
        """The next ``tokens`` of a prompt in passes of ``width``; ``begins``: its first ones."""
        if tokens <= 0:
            return 0.0
        k = -(-tokens // max(1, width))
        more = self._pass(width, False, True) - self._pass(width, False) if begins else 0.0
        return more + (k - 1) * self._pass(width, False) + self._pass(tokens - (k - 1) * width, ends) + self._deeper(tokens, before)

    # -- in wide pieces
    def _timeline(self, n: int, ring: int, before: int, load: Optional[float] = None) -> float:
        c, last = self.cfg, max(self.cfg.kv_sources)
        own, come = zip(*(self.split or [(0, c.experts)] * last))
        dense = [n * (self.WINDOW if not c.ratios[l] else self.SOURCE + self.DEEPER * before / 1e3 if l in c.kv_sources else self.READS) for l in range(last)]
        return piece_seconds(dense, own, come, self.experts.unpack + self.experts.product * n * c.top_k / c.experts, self.load if load is None else load, WAVE, ring)

    def piece(self, n: int, ring: int, before: int) -> float:
        """A piece behind another; the first one takes ``opens`` more."""
        return self.scale * self._timeline(n, ring, before)

    def took_piece(self, n: int, ring: int, before: int, seconds: float, came: int, coming_ms: float, opened: Optional[int] = None) -> bool:
        """``opened``: 0 = the piece began its prompt, 1 = it came behind a pass, None = behind another piece. What such a first one took more is said by itself: by it, all pieces would look slower than they are. -> as :meth:`took`."""
        seconds = max(1e-6, seconds)
        reckons = lambda: self.piece(n, ring, before) + (0.0 if opened is None else self.opens[opened])  # noqa: E731
        self._jumped(f"a wide piece of {n} tokens behind {before}", seconds, reckons())
        asked = self._again("pieces", seconds, opened is not None, reckons)
        if came and coming_ms:
            self.load += self._share("load") * (coming_ms / came - self.load)
        takes = seconds / max(1e-6, self._timeline(n, ring, before))
        if opened is None or takes < self.scale:             # (a prompt's first piece that takes less than one behind another: it is those that are held to take too long)
            self.scale += self._share("scale") * (max(0.2, min(2.0 * self.scale, takes)) - self.scale)
        if opened is not None:
            self.opens[opened] += self._share(opened) * (max(0.0, min(3.0 * max(1.0, self.here), seconds - self.piece(n, ring, before))) - self.opens[opened])
        return asked

    def _share(self, what: Any) -> float:
        """How much of what a piece has shown goes into the time of ``what``."""
        if what not in self.new:
            return 0.4
        self.new.discard(what)
        return 1.0

    def took_end(self, seconds: float) -> None:
        with self._beside("pieces"):                         # (a prompt that went through all cards has such an end, too)
            self.end = 0.6 * self.end + 0.4 * min(seconds, 2.0 * self.end)

    # -- a way nobody takes
    def passed_over(self, *ways: str) -> None:
        """A long prompt went another way than these from its first token to its last, so nothing was measured of them. Where the times here have made one dearer than it began, that goes back by a fifth with each such prompt, until one is
        asked to show it anew (:meth:`_again`): one time that took long for a reason of its own, or a bad morning, would keep it away for good. The rule short prompts have (``deepseek_v41_read.Price``). (Of a pass by the times, not by
        their weight: twelve that say the same would have the last word for forty prompts.)"""
        for way in ways:
            left = self.left[way]
            left.was = left.was or self._stand(way)
            left.gap += 1
            self._put(way, left.was, self.FADE ** (left.gap / 2 ** left.held))

    @contextlib.contextmanager
    def _beside(self, way: str):
        """What is learnt in here goes in with the times as they stood, and says nothing about whether they hold."""
        left = self.left[way]
        if left.was is None:
            yield
            return
        self._put(way, left.was)
        yield
        left.was = self._stand(way)
        self._put(way, left.was, self.FADE ** (left.gap / 2 ** left.held))

    def lets(self, way: str) -> float:
        """What a way is weighed by where a prompt begins: less than its time, the more prompts went past it (:data:`MORE`)."""
        left = self.left[way]
        more = self.MORE if self.offs[way] or left.spent else 4 * self.MORE                          # (one that nobody has gone here yet is tried soon: what it began with is all that anybody knows)
        return 1.0 - min(self.AT_MOST, more * (left.gap - left.spent) / 2 ** left.held)

    def _again(self, way: str, seconds: float, begins: bool, reckons: Callable[[], float], between: bool = False) -> bool:
        """``seconds`` were taken this way; ``reckons`` = what the times here have for it. The first ones behind prompts that went another way say whether the old times still hold: they lie nearer to them than to the first ones, or within a tenth, and
        the way is left alone twice as long; or they are gone, and the first ones stand."""
        left, now, here = self.left[way], self._stand(way), self.here
        self.here = 1.0                                      # (by the times the server began with, as they are)
        self._put(way, None)
        self.offs[way].append(seconds / reckons())
        if between:
            self.between.append(self.offs[way][-1])
        self.here = here
        self._put(way, now)
        self._machine()
        if left.was is None:
            left.held = 0 if begins else left.held           # (the last prompt went it as well)
            return False
        was, gap, left.was, left.gap, left.spent = left.was, left.gap, None, 0, 0
        self._put(way, None)
        first = reckons()
        self._put(way, was)
        old = reckons()
        hold = abs(math.log(seconds / old)) < max(0.1, abs(math.log(seconds / first)))
        left.held = min(2, left.held + 1) if hold else 0
        if not hold:
            self._put(way, None)
            self.new = {"load", "scale", 0, 1} if way == "pieces" else self.new
        logger.info("%s way: %s asked again behind %d prompts that went another: %.2f s, %.2f by the old times and %.2f by the first ones, so the %s (%s)", MARK, {"cards": "the partner cards were", "pieces": "wide pieces were"}[way], gap,
                    seconds, old, first, "old ones hold" if hold else "old ones are gone", self.whose)
        return True

    def _machine(self) -> None:
        """By how much this machine is slower (or faster) than the one the first times are from: what the quickest quarter of the last passes, or pieces, are off by, whichever are off by less (``deepseek_v41_read.Price._here``). A way
        that has shown fewer than :data:`SOME` counts as one: on a slow machine it looks cheap then, and is taken. Of the passes, those between a prompt's first and its last: what those two take more is a number of its own, and where it
        is less than it was held to be, ten prompts of two passes made this a machine that is a third faster."""
        self.here = min(sorted(v)[len(v) // 4] if len(v) >= self.SOME else 1.0 for v in (self.between, self.offs["pieces"]))

    def _ever(self) -> Any:
        """The first times of a pass, on this machine."""
        return self.here * np.array(self.EVER)

    def _began(self) -> Tuple[Any, float, float, float]:
        """The first times of a piece, on this machine: one of 26 000 tokens takes :attr:`here` times as long as it did, whatever of that is its experts' way."""
        h, load, scale = self.here, self.experts.load, self.SCALE
        if h != 1.0:
            parts = lambda ms: 1.0 if self.cfg is None else self._timeline(26000, RING_MOST, 0, ms)  # noqa: E731
            scale *= h * parts(load) / parts(h * load)
        return tuple(h * s for s in self.experts.opens), scale, h * self.END, h * load

    def _stand(self, way: str) -> Any:
        return (self.seen, self.said) if way == "cards" else (tuple(self.opens), self.scale, self.end, self.load)

    def _put(self, way: str, was: Any, share: float = 1.0) -> None:
        """The times of a way as they ``was``, or that ``share`` of what makes them dearer than the first ones; None = the first ones."""
        if way == "cards":
            self.seen, self.said = was or (np.zeros((4, 4)), np.zeros(4))
            x, off = np.array([2.0, 3.0, 0.0, 1.0]), self.said - self.seen @ self._ever()                         # (a first pass and one behind it)
            if x @ np.linalg.solve(self.held + self.seen, off) > 0.0:
                self.said = self.said - (1.0 - share) * off
            return
        began = self._began()
        opens, scale, end, load = was or began
        back = lambda now, first: now - (1.0 - share) * max(0.0, now - first)  # noqa: E731
        self.opens, self.scale, self.end, self.load = [back(*x) for x in zip(opens, began[0])], back(scale, began[1]), back(end, began[2]), back(load, began[3])

    def _jumped(self, what: str, seconds: float, reckoned: float) -> None:
        """A time more than twice off what it was held to be is said, with the prompt it came from: the first sixteen, and every sixteenth."""
        if 0.5 < seconds / reckoned < 2.0:
            return
        self.jumps += 1
        if self.jumps <= 16 or self.jumps % 16 == 0:
            logger.info("%s way: %s took %.2f s, held to take %.2f (no. %d of those more than twice off; %s)", MARK, what, seconds, reckoned, self.jumps, self.whose)


def halves_on() -> bool:
    return os.environ.get(ENV_HALVES, "1").strip().lower() not in ("0", "false", "off", "no")


def rows_a_range() -> int:
    return _int(ENV_RANGE, 1, RANGE) // 8 * 8 or RANGE


def edges(n: int, group: int, most: int, tail: int = 0) -> List[int]:
    """Where the ranges of a piece of ``n`` rows begin, and its end: none wider than ``most``, each at the edge of a group, all about as wide (no last one of a handful of rows). The last ``tail`` rows lie in
    one range: where two would share them they are one (a piece of little more than ``most`` rows, then, with little memory beside it)."""
    k = -(-n // most)
    wide = -(-n // k)
    at = [*range(0, n, min(most, wide + -wide % group)), n]
    while len(at) > 2 and n - at[-2] < tail:
        del at[-2]
    return at


def ranges_of(cfg: Any, n: int, tail: int) -> List[int]:
    """:func:`edges` of a piece of ``n`` tokens, the last ``tail`` of which go on through the upper blocks."""
    return edges(n, max(cfg.ratios), rows_a_range(), min(int(tail), n))


#: how often a pass of the runtime was one of a prompt whose blocks this file computes: counted when a wide piece begins, when a prompt goes through all cards, and at the end of every pass over such a prompt, those that find their
#: tokens computed too. What such a pass takes of the card -- the memory of 40 000 tokens, or none at all -- is no price of a pass of its rows (``formhp_chunk_fit``, which asks for this by the module's name)
OTHER_PASSES = {"n": 0}
#: calls of the text whose launches have a name of their own in a piece's times: :data:`DENSE` of the dense part, the search beside it
TIMED = (("_select", "search"), ("_attended", "attention"), ("_store", "tables"), ("gated", "shared expert"), ("projected", "projection"))
DENSE = ("beginning", "Engram's rows", "Engram", "streams", "attention", "tables", "shared expert", "projection")


def timed(clock: Any, text: Any) -> List[Callable[[], None]]:
    """Every part of ``text`` that has a name of its own on the ``clock``, until what comes back is called: :data:`TIMED`, and what the Engram rows take until they are on the card."""
    return [clock.over(text, call, name) for call, name in TIMED] + [clock.over(t, "load", "Engram's rows") for t in (getattr(getattr(text, "engram", None), "table", None) or {}).values()]


def told(went: Dict[str, float], dry: Dict[str, float]) -> str:
    """The card's ms of a piece: the dense part whole, as ever, and of what it is made ("rest" = queries, K/V rows, norms, copies); then where the card had run dry (``CardClock.read``)."""
    mine = {k: went[k] for k in DENSE if k in went}
    whole = {"dense": went.get("dense", 0.0) + sum(mine.values())}
    whole.update((k, v) for k, v in went.items() if k not in mine and k != "dense")
    of = "".join(f"{k} {v:.0f}, " for k, v in mine.items())
    said = [f"{k} {v:.0f}" + (f" ({of}rest {went.get('dense', 0.0):.0f})" if k == "dense" and mine else "") for k, v in whole.items()]
    return ", ".join(said) + ("; with nothing left to do at their end: " + ", ".join(f"{k} {v:.0f}" for k, v in dry.items() if v >= 1.0) if any(v >= 1.0 for v in dry.values()) else "")


def engram_asked(text: D.V41Text, ids: torch.Tensor, st: D.V41State, coming: Optional[torch.Tensor]) -> Tuple[Any, Optional[torch.Tensor]]:
    """What is asked for before anything of a piece is computed: (its Engram rows, a block each, on their way, None = the model has none; which of its tokens are an image's, None = none). The rows of ``coming``, the tokens behind
    it, are read meanwhile."""
    n = int(ids.shape[0])
    if st.pos + n > text.cfg.max_positions:
        raise ValueError(f"{st.pos} + {n} tokens exceed the model's {text.cfg.max_positions} positions")
    ids, asked = ids.cpu(), None
    image = text.pictured(ids)
    if text.engram is not None:
        hashes, ahead, st.ahead = text.engram.hashes(ids, st), st.ahead, None
        asked = text.engram.ask_all([hashes], ahead)[0]
        text._ahead(coming, st)
    return asked, image


class Piece:
    """The streams of a piece on their way through blocks whose experts a supply brings. ``st`` moves on when the last one is through (:meth:`end`). ``tail`` = the piece ends the prompt, and so many of its last
    rows go on behind these blocks."""

    def __init__(self, text: D.V41Text, supply: Supply, ids: torch.Tensor, st: D.V41State, embeds: Callable[[], torch.Tensor], coming: Optional[torch.Tensor] = None, tail: int = 0):
        c, n = text.cfg, int(ids.shape[0])
        self.text, self.supply, self.st, self.n, self.tail = text, supply, st, n, min(int(tail), n)
        self.asked, self.image = engram_asked(text, ids, st, coming)
        self.h = embeds().float()[:, None].repeat(1, c.hc, 1)
        self.pre = torch.zeros((n, c.hc), device=self.h.device)
        self.pre[:, 0] = 1.0
        self.at = ranges_of(c, n, self.tail)
        #: a range's own place in the conversation's tables and windows, and what its blocks share (picks, a row a token)
        self.views = [dataclasses.replace(st, pos=st.pos + a) for a in self.at[:-1]]
        self.shared: List[Dict[str, Any]] = [{} if self.image is None else {D.IMAGE: self.image[a:e]} for a, e in zip(self.at, self.at[1:])]

    def _ranges(self):
        return enumerate(zip(self.at, self.at[1:]))

    def _read(self, l: int, site: str, a: int, e: int):
        """What the sublayer ``site`` reads of the rows a..e, and how its update goes back into their streams; the weights the next one reads with take the place of its own."""
        t, c, p, part = self.text, self.text.cfg, f"layers.{l}.", self.supply.clock.part
        h, pre, hyper = self.h[a:e], self.pre[a:e], t.hyper(self.h[a:e])
        with part("streams"):
            if hyper is not None:
                x, own, post, comb = hyper.mix(h, pre, *(t.get(f"{p}hc_{site}_{n}") for n in ("fn", "scale", "base")), c)
            else:
                own, post, comb = t.mixes(h, f"{p}hc_{site}")
                x = t.collapse(h, pre)
            x = D.rms(x, t.get(f"{p}{site}_norm.weight"), c.eps)
            self.pre[a:e] = own
        D.dense_mark(f"hc_{site}")

        def write(y: torch.Tensor) -> None:
            with part("streams"):
                if hyper is not None:
                    hyper.write(h, y, post, comb)
                    return
                new = t.spread(y, h, post, comb)
                if new is not h:
                    h.copy_(new)

        return x, write

    def block(self, l: int) -> None:
        t, c = self.text, self.text.cfg
        if self.asked is not None and l in c.engram_layers:
            with self.supply.clock.part("Engram"):
                new = t.engram.add(t, l, self.h, self.asked[c.engram_layers.index(l)], self.image)
                if new is not self.h:
                    self.h.copy_(new)
        if self.tail and l in t.taps:                        # (what a drafter reads of the prompt's last rows, as :meth:`V41Text.rows` keeps it)
            self.st.tapped[l] = self.h[-(c.window + t.back):].float().mean(1)
        out = x16 = ids = weights = None
        writes, mark = [], self.supply.clock.mark
        for k, (a, e) in self._ranges():
            x, write = self._read(l, "attn", a, e)
            write(t.projected(l, t.attention(l, x, self.views[k], self.shared[k])))
            x, write = self._read(l, "ffn", a, e)
            mark("dense")
            i, w = t.route(l, x, self.shared[k].get(D.IMAGE))
            mark("router")
            if out is None:
                out = torch.empty((self.n, c.hidden), dtype=torch.float32, device=x.device)
                x16 = torch.empty((self.n, c.hidden), dtype=torch.float16 if x.is_cuda else x.dtype, device=x.device)
                ids, weights = torch.empty((self.n, i.shape[1]), dtype=i.dtype, device=x.device), torch.empty((self.n, i.shape[1]), dtype=w.dtype, device=x.device)
            x16[a:e], ids[a:e], weights[a:e] = x, i, w
            out[a:e] = t.gated(f"layers.{l}.ffn.shared_experts.", x)
            self.supply.lay(l, a, e, out, x16, ids, weights)
            writes.append(write)
            x = write = None
        mark("dense")
        self.supply.add(l, out, x16, ids, weights)
        x16 = None
        for write, (_k, (a, e)) in zip(writes, self._ranges()):
            write(t.projected(l, out[a:e], "ffn"))

    def sources(self, l: int) -> None:
        """The compressed rows block ``l`` writes of tokens nothing else is computed for (the tail's it writes itself when it computes them)."""
        for k, (a, e) in self._ranges():
            e = min(e, self.n - self.tail)
            if e > a:
                self.text._sources_only(l, self.h[a:e], self.pre[a:e], self.views[k])

    def end(self) -> Any:
        """-> ([h, pre], what the blocks share) of the tail, in the piece's memory; None = there is none."""
        self.st.pos += self.n
        n, h, pre = self.tail, self.h, self.pre
        self.h = self.pre = None
        return ([h[-n:], pre[-n:]], {k: v[-n:] for k, v in self.shared[-1].items()}) if n else None


#: the pipeline's first cut (``formhp_pd_tools.cut_of``: rank:blocks): every source of compressed rows with its search, the Engram rows and the prompt's end stay on the host's card, the partner cards compute blocks that read; the
#: V100s one each and in front, so that theirs are the first experts to come home. And tokens of a piece at the most, and how many pieces a prompt has to have
CUT, LINE_ROWS, LINE_PIECES = "0:3 3:1 1:4 0:1 4:1 2:4 0:6", 33024, 3
#: ... those the plan may take instead where a partner card has two places and both V100s compute at once: 12 blocks of 20 on the partner cards for a long prompt, 10 in shorter runs for one of some 100 000 tokens;
#: and with 8 to 10 on them, where the experts come once a piece and the V100s take longer or less for one than the 3080s. The one is taken whose rooms hold it and that the plan has through first
CUTS = ("0:3 3:2 4:3 0:1 2:4 0:2 1:3 0:2", "0:3 3:2 4:2 0:2 2:3 0:3 1:3 0:2", "0:3 3:3 0:3 4:3 1:2 0:1 2:2 0:3", "0:3 1:2 0:4 3:2 4:2 0:2 2:2 0:3", "0:3 1:2 0:4 3:2 4:3 0:1 2:2 0:3",
        "0:3 1:2 2:2 0:2 3:2 4:3 0:6")
#: ... and the widths that are tried. (A prompt goes the way that is reckoned the faster one, by however little: either way is corrected by the prompts that take it, and what is reckoned too dear is asked again, :data:`AGAIN`.)
WIDTHS = (12288, 16384, 20480, 25088)
#: ... and how much longer a prompt takes than its cards' turns say, by how many pieces it has (up to FEW, more): what prompts take here corrects it (:meth:`Lead.learn`). With the times the cards really took the plan's walk
#: meets a prompt to 2 % (99 634 tokens in 5 pieces 20.0 s for 19.7, 357 503 in 11 48.8 for 48.2). And us a token of the first piece this card stands in front of block 1 until its Engram rows have come: nothing is computed then
FEW, LONGER, ROWS_US = 6, Experts._field_defaults["longer"], 30.0
#: ... of late, a row in one call
ROWS_US_GGUF = 10.0
#: s of a pass of the runtime's over tokens that are through already: behind the pipeline it still goes over the whole prompt (measured: twelve of 8 032 tokens in 0.7 s)
PASSED = 0.055
#: ... and of the lent rows' way back in front of it (14 levels less some in 0.19 and 0.25 s)
BACK_S = 0.25
#: so many prompts that went another way for what others had taught, and the pipeline is asked again by the times the server began with
AGAIN = 8
#: experts of this card's ring in the pipeline at the most: by the timeline of its ten blocks a longer one saves nothing once an expert takes 0.7 ms (2 % of a piece at 0.6). What is left takes experts in that make room on
#: the partner card that is through last (``formhp_pd_room.guests_open``), but for so many places
LINE_RING, GUESTS_LEAVE = 192, 8
#: so many prompts given up one behind the other, none of them for a defect, and the pipeline rests: s the first time, twice as long whenever the prompt behind a rest is given up as well, and at the most
SLOW, REST_S, REST_MOST_S = 5, 60.0, 600.0
#: bytes torch gives cuBLAS for a thread and a stream, unless CUBLAS_WORKSPACE_CONFIG says otherwise (2.11, CublasHandlePool.cpp: two times 4 MiB and eight times 16 KiB; it does not say so itself)
BLAS_BYTES = 8519680


#: the pipeline's cards {rank: the name its rates have}, GB/s of each one's link and of all of them together out of the RAM, and the bytes a partner card's room takes (measured on the cards; the rates are
#: corrected by what every prompt takes, :meth:`Lead.learn`)
LABELS = {0: "5090", 1: "3080", 2: "3080", 3: "v100", 4: "v100"}
LINKS, UPLINK, ROOM_BYTES = {"5090": 26.0, "3080": 16.0, "v100": 13.0}, 28.0, 400 * 11_100_000
#: bytes a ms of the checkpoint's disk for one card while others read, too (measured: 2.2 to 2.3 GiB/s each of two)
DISK_MS = 2.3e6


#: what the cards take in the pipeline against that, all five at work: they share the way out of the RAM, and a card under load for a minute has less clock than one that computes a single block. Without experts that move in for
#: the prompt (measured, a prompt of 100 962 tokens in pieces of 20 194), and with them (357 503 tokens in pieces of 32 503 and 99 634 in pieces of 19 928). ``COMING`` = how many times as long as their link needs the experts
#: take to come: a piece of 20 000 tokens takes the 5090 3.0 s, one of 32 500 3.6, for as many experts come
TOGETHER = {False: {"5090": 0.90, "3080": 1.39, "v100": 1.23}, True: {"5090": 0.925, "3080": 1.13, "v100": 0.99}}
COMING = {"5090": 1.36, "3080": 1.7, "v100": 1.36}
#: ... GGUF experts to the 5090: 20.0 GB/s while it copied (17.7 to 20.1 in the 13 passes over 102 472 tokens)
COMING_GGUF = {**COMING, "5090": 1.44}
#: ... and where the experts of a card's blocks stay with it for the prompt (``formhp_pd_supply``, WHO STAYS), the third book of times. With GGUF experts it has its own, as the five cards took them side by side in prompts of 102 000 and
#: 226 000 tokens in pieces of 10 250 to 32 300, without what they stood for experts: (ms a piece, us a row) of a block's dense part by its kind, and of its experts. Every partner card takes the same for a row, whatever the piece's
#: width; the host's card has a part that does not go by the rows, most of it where a block has Engram rows. ``DEEP`` = us a row of a source and a thousand tokens in front of it
STAYING, DEEP = "staying", 0.0108
STAYED = {"5090": {"first": (56, 2.6), "window": (6, 2.6), "window, Engram": (106, 3.9), "reads": (10, 2.84), "source": (10, 3.31), "source, Engram": (70, 4.5), "experts": (6.3, 2.41)},
          "3080": {"window": (0, 9.7), "reads": (0, 9.7), "experts": (0, 8.4)}, "v100": {"window": (0, 9.4), "reads": (0, 9.4), "experts": (0, 8.1)}}
#: ... the widths that are tried then: a short piece costs no copies. Slots of this card's ring that go on turning, for whoever does not stay on it; and the part of its link a partner card gets when its experts come home out of the RAM
STAY_WIDTHS, STAY_RING, HOMEWARDS = (8192, 10240, 12288, 14336, 16384, 20480, 25088), 128, 0.75


def _stayed(experts_: int = 384, asked: int = 6) -> Any:
    """:data:`STAYED` as the plan's rates, us a row and expert. ``experts_`` = of a block, of which a token asks ``asked``."""
    from flliper.srt.formhp_pd_plan import Rates

    line = lambda ms, us: [(n, ms + n * us / 1e3) for n in (4096, 32768)]                      # noqa: E731
    dense = {(card, kind): line(*v) for card, some in STAYED.items() for kind, v in some.items() if kind != "experts"}
    per = lambda ms, us: [(r, (1e3 * ms / r + us * experts_ / asked) / experts_) for r in (32, 64, 128, 256, 512)]             # noqa: E731
    out = Rates(dense, {card: per(*some["experts"]) for card, some in STAYED.items()}, {("5090", kind): DEEP for kind in ("source", "source, Engram")}, COMING_GGUF)
    out.scale.update(dict.fromkeys(STAYED, 1.0))             # (what a prompt teaches is held against these: :meth:`Lead._walked`)
    return out


def first_rates(moved: Any = False) -> Any:
    """ms of a block's dense part for so many rows, us of an expert for so many rows of his: every card alone, real weights, everything at hand; the host's card as it goes in its own wide pieces. And :data:`TOGETHER`."""
    from flliper.srt.formhp_pd_plan import Rates

    if moved == STAYING and form.gguf():
        return _stayed()
    P, E = Paces, experts()
    own = {("5090", kind): [(n, n * ms) for n in (4096, 32768)] for kind, ms in (("window", P.WINDOW), ("reads", P.READS), ("source", P.SOURCE))}
    per = lambda some: [(r, us / r) for r, us in some]                                        # noqa: E731
    out = Rates({**own, ("3080", "reads"): [(2048, 22), (8192, 81), (16384, 169), (24576, 257)], ("v100", "reads"): [(2048, 22), (8192, 83), (16384, 170), (24576, 256)],
                 ("3080", "window"): [(8192, 65), (24576, 201)], ("v100", "window"): [(8192, 65), (24576, 201)]},
                {"5090": per([(r, 1e3 * (E.unpack + r * E.product)) for r in (32, 128, 256, 512)]), "3080": per(E.of_3080), "v100": per(E.of_v100)}, {("5090", "source"): 1e3 * P.DEEPER}, COMING_GGUF if form.gguf() else COMING)
    out.scale.update(TOGETHER[bool(moved)])
    return out


def longer_of(stay: bool, pieces: Sequence[Any]) -> Any:
    """Which of the factors a prompt takes longer by than the plan's walk is this one's (:data:`LONGER`): that of prompts whose experts stay on the cards, else by how many pieces it has."""
    return STAYING if stay else len(pieces) <= FEW


def first_longer() -> Dict[Any, float]:
    return {**experts().longer, STAYING: experts().stays}


class Lead:
    """A prompt's lower blocks through all cards (``formhp_pd_line``). ``make()`` -> ``formhp_pd_tools.HostLine``."""

    def __init__(self, middle: "Middle", make: Callable[[], Any]):
        self.m, self.make, self.host = middle, make, None
        self.off, self.limit, self.most, self.prompts = "", LINE_ROWS, LINE_ROWS, 0            # (``most`` = tokens of a piece at the most, now)
        #: s of the clock: no prompt is asked about before that, how long the last such rest was; how long :attr:`most` holds where a card had no room for more
        self.clock, self.until, self.rest, self.narrow = time.monotonic, 0.0, 0.0, 0.0
        #: whose prompt an order was made for last, and the prompt that was given up: (its tokens, whose, those in front of it then). It is not tried a second time
        self.whose: Any = None
        self.quit: Optional[Tuple[int, Any, int]] = None
        self.plain: Tuple[float, str] = (0.0, "cards")       # (:meth:`_other`)
        self.refused: Optional[Tuple[int, int]] = None       # (the prompt whose reckoning said another way: its tokens, those in front of it then)
        #: what :meth:`comes` has found for the pass that launches now, (first, whole, order); does the exchange between the cards stand still for this lead; how often it was waited for in front of the prompt of so many
        #: tokens without coming to rest
        self.next: Optional[Tuple[int, int, Any]] = None
        self.holds, self.tried, self.runs = False, (0, 0), False                              # (``runs`` = a prompt goes through the cards at this moment)
        self.count = {"prompts": 0, "tokens": 0, "given up": 0}
        self.in_a_row = 0                                    # (prompts given up since the last one that was through: SLOW of them, and the pipeline rests)
        self.seen = 0                                        # (the prompt :meth:`pictures` has named last: its tokens)
        self.rates, self.expert_bytes, self.told = {moved: first_rates(moved) for moved in (False, True, STAYING)}, experts().bytes, False
        #: :data:`LONGER` as prompts here have corrected it, and what each of the last ones said (``formhp_pd_plan.middle``); prompts that went another way for what others had taught, and how many of them are enough
        self.longer, self.said = first_longer(), {}
        self.past, self.again = 0, AGAIN
        self.read = 0                                        # (the tokens of the prompt that went through all cards last: :meth:`has_read`)
        #: this card's own part, for its sizes alone, and what it takes for so many blocks: bytes for no tokens, more a token of a piece (:meth:`_keeps`)
        self.home: Any = None
        self.takes: Dict[Tuple[int, ...], Tuple[float, float]] = {}

    # -- in front of a pass
    def comes(self, first: int, whole: int, tokens: Any = None, width: int = 0, req: Any = None) -> None:
        """A pass over a prompt of which ``first`` tokens are through launches next, no round is in flight (``DeepseekV41ForCausalLM.pass_ready``). If the rest goes through all cards the exchange of experts comes to rest
        now: the prompt begins right behind the last round of another answer, with moves under way and others published, and the pipeline needs the tables to stand still. In the pass itself it would be too late, the
        exchange's switches end between two passes only. Once a prompt has asked, nothing new is begun until it is through (:meth:`let_go`). ``tokens`` = the prompt's, if it has an image (:meth:`pictures`). ``width`` = the
        pass's tokens: so wide are those the prompt goes in if it does not go through all cards (the last prompt's may have been a few hundred). ``req`` = whose prompt: :attr:`Middle.req` is still the last one's."""
        from flliper.srt import formhp_pd_room as R
        from flliper.srt import formhp_pf2b_boot as boot

        self.next, self.m.width = None, int(width) or self.m.width
        order = self.order(first, whole, req=req) if level() and not self.m.off and not self.pictures(first, tokens) else None
        if order is None:
            return self.let_go()
        self.next, drv = (first, whole, order), boot.host_cascade()
        if drv is None:
            return
        self._rows_back()
        tried = self.tried[1] if self.tried[0] == whole else 0
        most, self.holds = R.REST_S if tried < 2 else 0.0, True
        why, ms = R.host_rest(drv, most)
        self.tried = (whole, tried + 1 if why else 0)
        logger.log(logging.WARNING if why else logging.INFO, "%s LINE in front of %d tokens behind %d the exchange between the cards %s (%.0f ms, at the most %.0f)", MARK, whole - first, first,
                   f"did not come to rest: {why}" if why else "is at rest", ms, 1e3 * most)

    def awaits(self, first: int, whole: int) -> bool:
        """Has :meth:`comes` found that this pass's prompt goes through all cards?"""
        return self.next is not None and self.next[:2] == (first, whole)

    def has_read(self, whole: int) -> bool:
        """Has the prompt of ``whole`` tokens that has just ended gone through all cards? (Asked once a prompt.)"""
        was, self.read = self.read, 0
        return was == whole

    def let_go(self) -> None:
        """The exchange between the cards goes on: the prompt is through, or something else is computed next."""
        self.tried = (0, 0)
        if not self.holds:
            return
        from flliper.srt import formhp_pf2b_boot as boot

        self.holds, bx = False, getattr(boot.host_cascade(), "_bufswap", None)
        if bx is not None:
            bx.hold_for_pf2b(False)

    # -- which way
    def order(self, first: int, whole: int, say: bool = False, req: Any = None) -> Any:
        """What the pipeline does with the tokens ``first`` .. ``whole`` - 1 of a prompt (``formhp_pd_stage.StageOrder``); None = they go another way."""
        from flliper.srt import formhp_pd_tools as T

        found, self.next = self.next if self.awaits(first, whole) else None, None
        if found is not None:
            return found[2]

        m, group = self.m, max(self.m.cfg.ratios)
        if self.off or not T.level() or first % group or whole - first < 2 * LEAST or _a_card_is_out() or self.clock() < self.until:
            return None
        whose = getattr(m.req if req is None else req, "rid", None)
        if self.quit is not None and self.quit[:2] == (whole, whose) and first >= self.quit[2] + (whose is None):
            return None                                      # (a card without room for it has none a pass later: every try cost a second and more, and counted as a prompt)
        if self.most < self.limit and self.clock() >= self.narrow:
            self.most = self.limit                           # (so narrow a line is the slower way for every prompt: none would go through and show that there is room again)
        from flliper.srt import formhp_pd_place
        from flliper.srt.formhp_pd_line import split
        from flliper.srt.formhp_pd_plan import Plan
        from flliper.srt.formhp_pd_stage import StageOrder

        most = min(self.most, _int(T.ENV_ROWS, LEAST, self.most)) // STEP * STEP
        cut_into = lambda asked: split(first, whole, int(asked) // 2, group, m.text.owed(m.last), bool(int(asked) & 1))        # noqa: E731 -- (twice the width, and 1 for narrower ones at both ends)
        if len(cut_into(2 * most)) < (LINE_PIECES if T.level() == 1 else 2):
            return None
        if T.level() == 1 and self.refused is not None and self.refused[0] == whole and self.refused[1] < first:
            return None                                      # (less of the same prompt is left than when the other way was the faster one: asked at every pass)
        place, places, asked = formhp_pd_place.from_pieces(), max(1, _int(T.ENV_PLACES, 1, T.PLACES)), (os.environ.get(T.ENV_CUT) or "").strip()
        cuts = [T.cut_of(c) for c in ([asked] if asked else [CUT, *(CUTS if places > 1 else ())])]
        for c in cuts:
            if c[-1].end != m.last:
                raise ValueError(f"{MARK}: {T.cut_text(c)} are {c[-1].end} blocks, a prompt's pieces run through {m.last}")
        t0 = time.perf_counter()
        stay = self._staying(cuts[0] if asked else None, most, cut_into, first, whole, places) if T.stays() else None
        place = 0 if stay is not None else place             # (nobody moves in where everybody stays)
        plans = [stay] if stay is not None else [p for p in (self._plan(c, most, cut_into, first, whole, place, places) for c in cuts) if p is not None]
        plan = min(plans, key=lambda p: p.seconds) if plans else Plan(cuts[0], max(n for _a, n, _t in cut_into(2 * most)))
        cut = plan.cut
        other = self._other(first, whole, req)
        pieces = cut_into(int(plan.parts.get("asked", 2 * most)))                                 # (the very pieces that were reckoned)
        after = self._passed(whole - first) + (BACK_S if self._lent() else 0.0)
        seconds = plan.seconds * self.longer[longer_of(stay is not None, pieces)] + after
        takes = T.level() == 2 or not seconds or seconds < other
        book = STAYING if stay is not None else place > 0
        fresh = self._again(plan, other, (most, cut_into, first, whole, place, places), book) if not takes and seconds >= self.plain[0] else None
        if fresh is not None:
            plan, seconds, takes = fresh, fresh.seconds * self.longer[longer_of(stay is not None, pieces)] + after, True
        if takes or say or first == 0:
            logger.info("%s LINE %d tokens behind %d: %.1f s through all cards, %.1f another way -> %s them (%s=%d); reckoned in %.0f ms: %s, pieces of %d%s", MARK, whole - first, first, seconds, other, "through" if takes else "not through",
                        T.ENV, T.level(), 1e3 * (time.perf_counter() - t0), T.cut_text(plan.cut), plan.width,
                        ", " + " + ".join(f"{int(plan.parts.get(f'kept{r}', 0))}" for r in sorted(LABELS)) + " experts stay on cards 0 to 4, which compute for " + " / ".join(f"{100 * plan.parts.get(f'busy{r}', 0):.0f}" for r in sorted(LABELS)) + " % of the time" if plan.parts.get("stay") else "")
        self.refused = None if takes else (whole, first)
        if not takes and seconds < self.plain[0]:            # (the faster way as far as anybody knows: the other one is tried)
            m.tried = (m.req if req is None else req, self.plain[1])
        if not takes:
            return None
        if fresh is None and len(self.rates[book].seen.get(LABELS[0], ())) > 4:                 # (by what it has been taught it is the faster way)
            self.past, self.again = 0, AGAIN
        self.prompts, self.whose = self.prompts + 1, whose
        plan = Plan(cut, plan.width, plan.seconds, {**plan.parts, "place": float(0 < place <= len(pieces)), "places": float(places), "other_s": other})
        return StageOrder(plan, plan.width, _int(T.ENV_RING, 2 * T.WAVE, T.RING), self.prompts, pieces)

    def _again(self, plan: Any, other: float, asks: Tuple[Any, ...], book: Any) -> Any:
        """The pipeline is the slower way by what prompts have taught. Only those that go through it teach, so a bad hour would keep all others away for good. Was it the faster one by the times the server began with? Then what was
        taught is forgotten once so many such prompts have gone another way (:data:`AGAIN`, twice as many every time it turns out to be true): -> the plan by the first times, None = another way."""
        from flliper.srt import formhp_pd_tools as T

        if T.level() != 1 or not plan.parts.get("asked") or not (self.said or self.rates[book].seen):                           # (nobody has taught anything yet)
            return None
        only, rates = [int(plan.parts["asked"])], first_rates(book)
        most, cut_into, first, whole, _place, places = asks
        fresh = self._staying(plan.cut, most, cut_into, first, whole, places, only, rates) if book == STAYING else self._plan(plan.cut, *asks, only, rates)
        if fresh is None or fresh.seconds * first_longer()[longer_of(book == STAYING, cut_into(only[0]))] >= other:
            return None
        self.past += self.refused != (asks[3], asks[2])      # (a prompt is asked about more than once)
        if self.past < self.again:
            return None
        logger.info("%s LINE %d prompts have gone another way for what others took, it is asked again by the first times", MARK, self.past)
        self.rates[book], self.longer, self.said = rates, first_longer(), {}
        self.past, self.again = 0, min(16 * AGAIN, 2 * self.again)
        return fresh

    def pictures(self, first: int, tokens: Any) -> bool:
        """Is one of the prompt's ``tokens`` from ``first`` on, those that are still to be read, an image's? Such a prompt goes another way, the partner cards read text. (Behind its last image, or where the prefix holds them
        all, it goes through all cards as any other.)"""
        if tokens is None or not bool((tokens[first:] >= self.m.cfg.vocab).any()):
            return False
        if self.seen != len(tokens):                         # (once a prompt)
            self.seen = len(tokens)
            logger.info("%s LINE not for this prompt of %d tokens: an image lies among those from %d on, the other cards read text", MARK, len(tokens), first)
        return True

    def _plan(self, cut: Any, most: int, cut_into: Callable[[int], Any], first: int, whole: int, place: int, places: int = 1, only: Sequence[int] = (), rates: Any = None) -> Any:
        """The width that is fastest for this cut (or one of ``only``), and how long the prompt takes then to the end of its lower blocks, by the cards' ``rates`` (None = as prompts have corrected them) and by where the experts stand;
        None = that cannot be said."""
        from flliper.srt import formhp_pd_plan as P

        try:
            machine = self._machine(cut, store_tables(), place > 0)
            widths = list(only) or [2 * w + ramp for w in sorted({most, *(w for w in WIDTHS if w < most)}) for ramp in (0, 1)]
            return P.best_line(self._model(), machine, rates or self.rates[place > 0], first, cut_into, widths, alone=self._alone(), only=cut, places=places, start=lambda n: ROWS_US * n / 1e3)
        except Exception as exc:  # noqa: BLE001 -- then the prompt goes as wide as it may
            if not self.told:
                self.told = True
                logger.warning("%s LINE cannot be reckoned: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
            return None

    # -- where experts stay
    def _staying(self, cut: Any, most: int, cut_into: Callable[[int], Any], first: int, whole: int, places: int, only: Sequence[int] = (), rates: Any = None) -> Any:
        """The plan of a prompt whose experts stay on the cards that compute them (``formhp_pd_plan.staying``): the fastest of all cuts, or of ``cut``; by the times prompts have taught, or ``rates``. None = no such plan: a card has not said
        what it can keep, or the reckoning failed; the prompt is planned as before then."""
        from flliper.srt import formhp_pd_plan as P

        try:
            widths = list(only) or [2 * w + ramp for w in sorted({most, *(w for w in STAY_WIDTHS if w < most)}) for ramp in (0, 1)]
            room = self._room_here()                         # (asked once: the books and the driver, not for every cut)
            plan = P.staying(self._model(stay=True), self._machine((), store_tables(), False, self._lent()), rates or self.rates[STAYING], first, cut_into, widths, lambda r, segs, n: self._holds(r, segs, n, first, whole, room), alone=self._alone(), only=cut,
                             places=places, start=lambda n: (ROWS_US_GGUF if form.gguf() else ROWS_US) * n / 1e3)
            return plan if plan is not None and any(plan.parts.get(f"kept{r}") for r in LABELS) else None
        except Exception as exc:  # noqa: BLE001 -- then experts come with every piece
            if not self.told:
                self.told = True
                logger.warning("%s LINE cannot be reckoned with experts that stay: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
            return None

    def _holds(self, rank: int, segs: Any, width: int, first: int, whole: int, room: int) -> Any:
        """What a card has beside its stage for experts that stay (``formhp_pd_plan.Hold``)."""
        from flliper.srt import formhp_pd_tools as T
        from flliper.srt.formhp_pd_plan import Hold

        if not rank:
            return Hold(self._keeps(tuple(b for s in segs for b in range(s.first, s.end)), width, room))
        gives = T.gives(rank) if self.m.card is not None else None
        if gives is None:                                    # (without a card there is no room to be short of)
            return Hold(0 if self.m.card is not None else 1 << 30)
        needs = gives.needs(segs, width, whole, first)
        if needs is None:
            return Hold(-1)
        gbps = HOMEWARDS * LINKS[LABELS[rank]] * 1e6         # (bytes a ms)

        def behind(n: int) -> float:
            goes = gives.leaves(needs + n * int(self.expert_bytes))
            return min(goes, gives.stock) / gbps + max(0, goes - gives.stock) / DISK_MS

        return Hold(gives.places(needs, int(self.expert_bytes)), gives.leaves(needs) / gbps, behind)

    def _room_here(self) -> int:
        """Bytes this card has for its part of the pipeline, by its books, once the rows it has lent to experts are back (:meth:`_rows_back`); 0 = there is no card, and no room to be short of.

        (Once 14 levels of them, 4 006 MiB, stood in the books when 102 499 tokens were asked about -- a pass of the runtime takes a third of what the pipeline does and fits beside them. So the pipeline was reckoned in seven
        pieces of 14 645 tokens, 15.2 s; with them it goes in four of 25 600, 11.6 s.)"""
        m = self.m
        if m.card is None:
            return 0
        m._open()
        return m._room(self._lent() > 0)

    @staticmethod
    def _lent() -> int:
        """Levels of this card's rows that are lent to experts and come back when a prompt asks for them (``formhp_lend_rows``); 0 = none, or nobody answers for them."""
        lr = sys.modules.get("flliper.srt.formhp_lend_rows")
        lend = lr.installed() if lr is not None else None
        return int(lend.lent_levels()) if lend is not None and lend.lent_levels() > 0 and lr.returnable_bytes() >= lend.lent_levels() * lend.level_bytes else 0

    def _rows_back(self) -> None:
        """In front of a prompt that goes through all cards ALL lent rows go back: the runtime has had back what a pass of its own needs, no more, and the plan counts on every one (:meth:`_room_here`). Nobody computes meanwhile,
        and the exchange has not been told to rest yet: it is the exchange that moves whoever stands in them. Waited for as in front of a pass, 2 s at the most. If they do not come, the ring is as long as the room there is
        (:meth:`_run`)."""
        n = self._lent() if self.m.card is not None else 0
        if not n:
            return
        from flliper.srt import formhp_lend_rows as lr
        from flliper.srt import formhp_scheduler_hooks as hooks

        t0, drv = time.perf_counter(), hooks._armed_exchange_driver()
        lr.before_prefill(drv, poll=None if drv is None else lambda: hooks._advance(drv), most=0)
        logger.info("%s LINE the rows this card has lent go back in front of the prompt: %d -> %d levels in %.0f ms", MARK, n, self._lent(), 1e3 * (time.perf_counter() - t0))

    def _share(self, order: Any, places: int, wave: int) -> Tuple[int, int]:
        """This card's ``places``: how many of them turn, and how many hold experts that stay, by the timeline of its pieces (``formhp_pd_plan.share``). The narrower a piece, the more is saved by those that stay.

        (Pieces of 32 319 tokens: 128 turned and 147 did not. The loader stood 16.2 s for free places, and the card 1.4 s for experts.)"""
        from flliper.srt import formhp_pd_plan as P

        blocks = [b for s in order.plan.cut if s.rank == 0 for b in range(s.first, s.end)]
        most, gbps = self.m.cfg.experts * len(blocks), experts().comes
        if not gbps or places < 4 * wave:
            ring = min(places, STAY_RING) // wave * wave
            return ring, min(places - ring, most)
        model, machine, rates = self._model(stay=True), self._machine((), store_tables(), False), self.rates[STAYING]
        at, n, _tail = order.pieces[len(order.pieces) // 2]
        dense, own, far, each = [], [], [], 0.0
        for b in blocks:
            x, come = model.blocks[b], sum(P.comes(model, machine, 0, b)[:2])
            whole, bare = rates.ms(LABELS[0], x, n, at), rates.ms(LABELS[0], dataclasses.replace(x, experts=0), n, at)
            dense.append(bare), own.append(x.experts - come), far.append(come)
            each += (whole - bare) / x.experts / len(blocks)
        ring, stay = P.share(places, dense, own, far, each, self.expert_bytes / gbps / 1e6, wave, len(order.pieces))
        return ring, min(stay, most)

    def _keeps(self, blocks: Tuple[int, ...], width: int, room: int) -> int:
        """Experts this card has places for beside a piece of ``width`` tokens and :data:`STAY_RING` of the ring in ``room`` bytes; negative = the piece does not fit."""
        from flliper.srt.models import deepseek_v41_stage as M

        m = self.m
        if m.card is None:
            return 1 << 30
        if blocks not in self.takes:                         # (as large as the piece is long, but for the ranges')
            self.home = self.home or M.Home(m.text)
            few, many = (self._takes(self.home, m.kernel, blocks, n, n) for n in (8192, 32768))
            self.takes[blocks] = few - (many - few) / 3, (many - few) / 24576
        at, more = self.takes[blocks]
        left = int(room - at - more * width) // sum(m.store.bytes)
        return -1 if left < STAY_RING // 2 else max(0, left - STAY_RING)

    @staticmethod
    def _alone() -> List[int]:
        """The cards of which one computes at a time: the V100s, where somebody has asked for it."""
        import os.path

        from flliper.srt import formhp_pdv100_load as LO
        from flliper.srt import formhp_pd_stage as S

        try:
            root = os.path.dirname(str(S.board_path()))
        except Exception:  # noqa: BLE001 -- there is no board without the server: its switch alone then
            root = ""
        return [] if LO.mode_of(root) == "free" else [r for r, label in LABELS.items() if label == "v100"]

    def _model(self, stay: bool = False) -> Any:
        """``stay``: with the kinds of blocks :data:`STAYED` tells apart (the first one, and those with Engram rows; all of these are this card's)."""
        import dataclasses

        from flliper.srt import formhp_pd_plan as P
        from flliper.srt.models import deepseek_v41_stage as M

        c = self.m.cfg
        blocks = M.blocks_of(c)
        if stay and form.gguf():
            named = {b: f"{blocks[b].kind}, Engram" for b in c.engram_layers if b < len(blocks)}
            blocks = tuple(dataclasses.replace(x, kind=named.get(b, "first" if not b else x.kind), only=(0,) if not b else x.only) for b, x in enumerate(blocks))
        return P.Model(blocks, int(self.expert_bytes), M.token_bytes(c), 0, tail=self.m.text.owed(self.m.last), unit=max(c.ratios))

    def _machine(self, cut: Any, tables: Any, moved: bool, lent: int = 0) -> Any:
        """The cards with their links, and who holds how many experts of a block. ``lent`` = levels of this card's rows that go back in front of the prompt, with an expert of every block in each. ``moved``: a partner card has the experts of its own blocks that lie in RAM move in, as many as the upper blocks' rows its room leaves hold."""
        from flliper.srt import formhp_pd_plan as P
        from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, peer_seat

        tier = torch.as_tensor(tables[0]).cpu()
        held: Dict[Tuple[int, int], int] = {}
        for t in torch.unique(tier).tolist():
            if t != TIER_CPU:
                rank = 0 if t == TIER_HOST else int(peer_seat(int(t))) + 1
                held.update(((rank, b), max(0, int(n) - (0 if rank else lent))) for b, n in enumerate((tier == t).sum(1).tolist()))
        last = self.m.last
        for seg in cut if moved else ():
            if seg.rank:
                room = max(0, sum(held.get((seg.rank, b), 0) for b in range(last, int(tier.shape[0]))) - ROOM_BYTES // int(self.expert_bytes))
                for b in range(seg.first, seg.end):
                    more = min(room // (seg.end - b), int((tier[b] == TIER_CPU).sum()))
                    held[seg.rank, b], room = held.get((seg.rank, b), 0) + more, room - more
        ranks = sorted(LABELS)
        return P.Machine(tuple(P.Card(r, LABELS[r], 0, LINKS[LABELS[r]]) for r in ranks), UPLINK, held, {(a, b): LINKS["v100"] for a in ranks for b in ranks if a != b})

    def _other(self, first: int, whole: int, req: Any = None) -> float:
        """s of the same tokens in this card's own wide pieces, or with the partner cards in the runtime's passes, whichever is faster: to where the upper blocks begin. Where the prompt begins, less than that for one nobody has
        taken for long (:meth:`Paces.lets`); ``plain`` = the time itself, and which way that is about."""
        m, n = self.m, whole - first
        k, went = -(-n // MOST), m._way(m.req if req is None else req)
        opens = {None: m.paces.opens[0], "cards": m.paces.opens[1], "pieces": 0.0}[went]
        ways = {"pieces": opens + k * m.paces.piece(-(-n // k), RING_MOST, first + n // 2) + self._passed(n), "cards": m.paces.ever(n, first, m.width, begins=went is None) - m.paces.end}
        lets = {way: m.paces.lets(way) if went is None else 1.0 for way in ways}
        way = min(ways, key=lambda w: ways[w] * lets[w])
        self.plain = min(ways.values()), way
        return ways[way] * lets[way]

    def _passed(self, n: int) -> float:
        """s the runtime's passes over ``n`` tokens take whose blocks have been computed another way: all but the last one."""
        return PASSED * (-(-n // max(1, self.m.width)) - 1)

    def learn(self, order: Any, report: Any, turns: Sequence[Any], seconds: float = 0.0) -> None:
        """What every kind of card took for its turns against what it was reckoned at, with what it stood for experts: the next prompt is reckoned by that. (Two books: where experts move in for the prompt the cards stand less.)
        ``seconds`` = the whole prompt's, against what the plan's walk says with the times the cards took: the rest is what :data:`LONGER` is for. Of either the middle one of the last prompts counts, no single one."""
        from flliper.srt.formhp_pd_plan import middle

        took, reckoned, moved, k = {}, {}, self._book_of(order), len(order.pieces)
        for rank, ms in getattr(report, "ms", {}).items():
            took[rank] = [float(x[1] + x[2] + x[3]) for x in ms]
        # (the first piece's wait for its Engram rows is a number of the plan's own; with every other one the card stands for them as it stands for experts)
        took[0] = [sum(v for k, v in t.card.items() if k not in ("received", "") and (i or k != "Engram's rows")) for i, t in enumerate(turns)]
        busy = {rank: sum(float(x[1] + x[2]) for x in ms) for rank, ms in getattr(report, "ms", {}).items()}                    # (what a card computed, and what it stood for experts)
        stood = {rank: sum(float(x[3]) for x in ms) for rank, ms in getattr(report, "ms", {}).items()}
        busy[0], stood[0] = (sum(v for t in turns for k, v in t.card.items() if (k in ("waiting", "Engram's rows")) == waits and k not in ("received", "")) for waits in (False, True))
        if seconds > 0.0:
            logger.info("%s LINE the cards computed for %s %% of the prompt's %.1f s, and stood for experts and rows for %s %%", MARK, " / ".join(f"card {r} {ms / 10 / seconds:.0f}" for r, ms in sorted(busy.items())), seconds,
                        " / ".join(f"{ms / 10 / seconds:.0f}" for _r, ms in sorted(stood.items())))
        if moved == STAYING:                                 # (the first piece waits for the experts that stay: the others say what a card takes)
            from flliper.srt.formhp_pd_stage import turns as in_order

            for rank, some in took.items():
                mine = list(in_order(order.plan.cut, k, rank, lag=int(order.plan.parts.get("lag", 0)) if not rank else 0))
                took[rank] = [ms for ms, (piece, _s) in zip(some, mine) if piece] if len(some) == len(mine) else []
            k -= 1
        kinds: Dict[str, List[float]] = {}                   # (two cards of a kind are one word about it)
        for rank, some in took.items():
            reckoned[rank] = 1e3 * k * float(order.plan.parts.get(f"card{rank}_s", 0.0))                                      # (what the plan had it compute and wait for its experts)
            if len(some) == k * sum(seg.rank == rank for seg in order.plan.cut) and reckoned[rank]:
                all_ = kinds.setdefault(LABELS[rank], [0.0, 0.0])
                all_[0], all_[1] = all_[0] + reckoned[rank], all_[1] + sum(some)
        if seconds > 0.0 and order.plan.seconds:
            which = longer_of(moved == STAYING, order.pieces)
            self.said.setdefault(which, [self.longer[which]] * 2).append(min(1.5, max(0.7, seconds / self._walked(order, {kind: b / a for kind, (a, b) in kinds.items()}))))
            self.longer[which] = middle(self.said[which])
        for kind, (a, b) in kinds.items():
            self.rates[moved].note(kind, a, b)
        logger.info("%s LINE reckoned %.1f s; ms a piece reckoned/took: %s", MARK, order.plan.seconds, ", ".join(f"card {r} {reckoned[r] / k:.0f}/{sum(took[r]) / k:.0f}" for r in sorted(took)))

    @staticmethod
    def _book_of(order: Any) -> Any:
        """Which of :attr:`rates` a prompt was planned by."""
        return STAYING if order.plan.parts.get("stay") else bool(order.plan.parts.get("place"))

    def _walked(self, order: Any, off: Dict[str, float]) -> float:
        """s the plan's walk says for the prompt if every kind of card takes ``off`` times as long as it was reckoned at."""
        place = self._book_of(order)
        rates = copy.copy(self.rates[place])
        rates.scale = {kind: v * off.get(kind, 1.0) for kind, v in rates.scale.items()}
        cut, pieces, first, whole, places = order.plan.cut, lambda _asked: order.pieces, order.pieces[0][0], sum(order.pieces[-1][:2]), int(order.plan.parts.get("places", 1))
        plan = off and (self._staying(cut, order.width, pieces, first, whole, places, [2 * order.width], rates) if place == STAYING else self._plan(cut, order.width, pieces, first, whole, int(place), places, [2 * order.width], rates))
        return plan.seconds if plan else order.plan.seconds

    def _bytes(self, order: Any, home: Any, kernel: Any) -> int:
        """What this card takes beside its ring: the piece in hand and one on its way out, the experts' rows and sums, one range's dense part, the kernel's buffers."""
        return self._takes(home, kernel, [l for s in order.plan.cut if s.rank == 0 for l in range(s.first, s.end)], order.width, order.pieces[-1][0] + order.pieces[-1][1])

    @staticmethod
    def _takes(home: Any, kernel: Any, blocks: Sequence[int], width: int, whole: int) -> int:
        b = home.bytes(blocks, width, whole)
        return 2 * b["link"] + b["work"] + int(getattr(kernel, "bytes", 0)) + SLACK

    def run(self, order: Any, st: D.V41State, feed: Callable[[Any], Any], before: Callable[[Any], None], behind: Callable[[Any], None], gone: Callable[[], bool] = lambda: False) -> bool:
        """The prompt ``order`` behind ``st``: True = it is through, and what its end goes on with stands in :attr:`Middle.tail`. False = ``st`` stands behind the last piece that was through, and the prompt goes on as ever.
        ``gone()`` = nobody waits for the answer any more."""
        waits, self.runs = [False], True
        OTHER_PASSES["n"] += 1
        try:
            return self._all_of_it(order, st, feed, before, behind, gone, waits)
        finally:                                             # (the one place every way out comes through: by here no exception holds a frame of the prompt any more)
            self.runs = False
            if not waits[0]:                                 # (else nothing new is begun until the next pass asks again)
                self.let_go()
            self.m.nothing_left()

    def _all_of_it(self, order: Any, st: D.V41State, feed: Any, before: Any, behind: Any, gone: Any, waits: List[bool]) -> bool:
        from flliper.srt.formhp_pd_line import AskerGone, CardLost, LineFailed, NotNow

        m, failed, left, t0 = self.m, None, None, time.perf_counter()
        self.count["prompts"] += 1
        try:
            if self.host is None:
                self.host, t0 = self.make(), time.perf_counter()
            m.give_back()                                    # (this card's own pieces and the pipeline never stand beside each other)
            m._pass = None                                   # (what the runtime's pass in hand takes from here on is no time of a pass)
            left = self._run(self.host, order, st, feed, before, behind, gone)
        except CardLost:                                     # (no round may follow on that card)
            raise
        except (AskerGone, NotNow) as exc:
            waits[0] = isinstance(exc, NotNow)
            logger.log(logging.WARNING if waits[0] else logging.INFO, "%s LINE not now, at %d: %s%s", MARK, st.pos, exc, "; this pass goes on in wide pieces of this card, the next one asks again" if waits[0] else "")
            failed = (False, True, "")
        except LineFailed as exc:
            failed = (exc.oom, exc.again, str(exc))
        except Exception as exc:  # noqa: BLE001 -- the prompt goes on as ever, and says why
            from flliper.srt.formhp_vram_ledger import is_oom

            logger.exception("%s LINE", MARK)
            oom = is_oom(exc)                                # (this card's ring, its tables: no memory now is no defect)
            failed = (oom, oom, f"{type(exc).__name__}: {str(exc)[:300]}")
        if failed is not None:                               # (out here: the exception held the pieces' tensors)
            oom, again, why = failed
            if not why:                                      # (no defect)
                return False
            self.count["given up"] += 1
            self.in_a_row += 1
            self.quit = (sum(order.pieces[-1][:2]), self.whose, st.pos)
            fits = [int(w) for w in re.findall(r"(\d+) tokens would fit", why)]
            if fits or oom:                                  # (a card without the room for pieces so wide: the next prompt's are narrower)
                self.most = max(LEAST, min([*fits, order.width - STEP if fits else order.width * 3 // 4]) // STEP * STEP)
                self.narrow = self.clock() + REST_S
            if not again:
                self.off = why
            elif self.in_a_row >= SLOW:
                self.rest = min(REST_MOST_S, 2 * self.rest or REST_S)
                self.until = self.clock() + self.rest
            logger.log(logging.ERROR if self.off else logging.WARNING, "%s LINE given up at %d, the prompt goes on as before%s: %s; %d in a row, %d of %d since the start", MARK, st.pos,
                       " (from now on all of them)" if self.off else f" (no prompt is tried for {self.rest:.0f} s)" if self.in_a_row >= SLOW else f" (pieces of up to {self.most} next time)", why, self.in_a_row,
                       self.count["given up"], self.count["prompts"])
            return False
        m.tail, self.in_a_row, self.rest, self.read = left, 0, 0.0, sum(order.pieces[-1][:2])
        self.most = min(self.limit, self.most + self.limit // 8 // STEP * STEP)                  # (where a card had no room for pieces so wide, it is asked for a little more again)
        n = sum(p[1] for p in order.pieces)
        self.count["tokens"] += n
        try:
            self.learn(order, self.host.line.report, self.host.line.turns, time.perf_counter() - t0)
        except Exception as exc:  # noqa: BLE001 -- the prompt is through
            logger.warning("%s LINE its times cannot be read: %s: %s", MARK, type(exc).__name__, str(exc)[:200])
        logger.info("%s LINE %d + %d tokens in %.2f s: %.0f a second%s", MARK, order.pieces[0][0], n, time.perf_counter() - t0, n / max(1e-9, time.perf_counter() - t0), homes(getattr(getattr(self.host, "line", None), "report", None)))
        return True

    def _run(self, host: Any, order: Any, st: D.V41State, feed: Any, before: Any, behind: Any, gone: Any) -> Any:
        from flliper.srt import formhp_pd_room as R
        from flliper.srt import formhp_pf2b_boot as boot
        from flliper.srt.formhp_pd_line import LineFailed
        from flliper.srt.formhp_vram_ledger import is_oom

        m, line, store, kernel, drv = self.m, host.line, host.here.store, host.kernel, boot.host_cascade()
        m.pool_ready()
        per, beside, room = sum(store.bytes), self._bytes(order, line.home, kernel), m._room() if m.card is not None else 1 << 62
        wave = line.supply.wave
        ring = min(LINE_RING, (room - beside) // per) // wave * wave
        if ring < 2 * wave:
            narrower = [w for w in range(order.width - STEP, LEAST, -STEP) if (room - self._bytes(order._replace(width=w), line.home, kernel)) // per >= RING]
            raise LineFailed(f"this card has {room / 2**20:.0f} MiB, a piece of {order.width} tokens takes {beside / 2**20:.0f} beside its ring" + (f"; {narrower[0]} tokens would fit" if narrower else ""), oom=True)
        on = spare = None
        stay = 0
        if order.plan.parts.get("stay"):                     # (what is left holds experts of this card's own blocks, each of them saves a copy with every piece)
            ring, stay = self._share(order, (room - beside) // per, wave)
            logger.info("%s LINE this card has %d places for experts beside a piece: %d turn, %d hold experts that stay (the plan had room for %d of these)", MARK, (room - beside) // per, ring, stay, int(order.plan.parts.get("kept0", 0)))
        guests = max(0, min(R.guests_most(), (room - beside) // per - ring - GUESTS_LEAVE)) if m.card is not None and not stay else 0
        try:
            self._still(drv)
            m._book(beside + (ring + stay + guests) * per if m.card is not None else 0)
            host.depot.open(order.prompt, store_tables())
            with m.own_memory():
                store.open_ring(ring + stay)
                kernel.open()
                if guests:                                   # (experts of a partner card wait here while it computes in their rows; without it they are read back)
                    with contextlib.suppress(torch.OutOfMemoryError):
                        spare = torch.empty(guests * per, dtype=torch.uint8, device=m.card)
            if m.card is not None:
                R.guests_open(order.plan, spare, drv, m.card)
            kernel.know(store.ring)                          # (its tables are kept: outside the pool)
            line.supply.turns = ring // wave
            line.supply.keep(ring, stay)
            if order.plan.parts.get("place"):                # (experts of this card's blocks move in beside the pieces, out of RAM)
                host.here.stay(line.supply, store_tables(), len(order.pieces), host.checkpoint)
            line.inside = m.own_memory
            on = line.prompt(order, st, feed, before, behind, gone)
            if on is None:
                return None
            try:                                             # (out of the pool: the blocks above read it in this very pass)
                return line.home.tail(on)
            except Exception as exc:  # noqa: BLE001 -- the state stands behind these rows by now, nobody can compute them again: they wait in RAM until the pool has gone
                if not is_oom(exc):
                    raise
                aside = {k: t.cpu() for k, t in on.items()}
                logger.warning("%s LINE the prompt's end waits in RAM for this card's memory: %s", MARK, str(exc)[:200])
        finally:
            on, ring = None, store.ring
            line.supply.keep(0, 0)
            R.guests_shut()                                  # (every card has its experts back by now, or this server ends)
            spare = None
            try:
                self._home(host.here)
            finally:
                host.depot.shut()
                if ring is not None:
                    kernel.forget(ring)
                ring = None                                  # (it stands in the memory that goes back below)
                store.close_ring()
                kernel.close()
                if sys.exc_info()[0] is not None:            # (frames in a circle with their exception hold tensors until somebody looks for circles)
                    gc.collect()
                m.give_back()
                R.host_close()
        return line.home.tail({k: t if m.card is None else t.to(m.card) for k, t in aside.items()})

    @staticmethod
    def _home(here: Any) -> None:
        """Whoever lived on this card for the prompt goes home. If somebody does not, neither this card nor the RAM holds what the tables say: nobody may compute with them."""
        from flliper.srt.formhp_pd_line import CardLost
        from flliper.srt.formhp_pd_place import NotBack

        try:
            here.done()
        except NotBack as exc:
            raise CardLost(f"{MARK}: the host's card: {exc}") from exc

    def _still(self, drv: Any) -> None:
        """The exchange between the cards rests until the prompt is through: the tables every card goes by stand still, and the room a partner card gives is nobody's destination. It has come to rest in front of the pass
        (:meth:`comes`); if it has not, or nobody asked it to, copies that are under way are waited for here, and a switch that is published is not: the prompt is asked again in front of the next pass."""
        from flliper.srt import formhp_pd_room as R
        from flliper.srt import formhp_pf2b_swapbuild as SB
        from flliper.srt.formhp_pd_line import NotNow

        self.holds = self.holds or getattr(drv, "_bufswap", None) is not None
        why = SB.bufswap_hold(drv) or R.host_open(drv)
        if why:
            raise NotNow(why)


def homes(report: Any) -> str:
    """When every expert stood where he had stood before the prompt, for the round behind it (``formhp_pd_stage.Report``)."""
    back, home = getattr(report, "back", None) or {}, [h for h in (getattr(report, "home", None) or {}).values() if h]
    if not back:
        return ""
    return (f"; every expert was home {max(0.0, max(back.values())):.2f} s behind the last piece (" + ", ".join(f"card {r} {v:+.2f}" for r, v in sorted(back.items()))
            + f"): {sum(h.get('kept', 0.0) for h in home):.0f} had waited in memory, {sum(h.get('gib', 0.0) for h in home):.2f} GiB came from the disk")


def store_tables() -> Any:
    """Where every expert stands, by the host's own word."""
    from flliper.srt.formhp_worker_forward import get_formhp_host_runtime

    return get_formhp_host_runtime().tier_map.host_tables()


class Middle:
    """``store()`` -> the supply's store, ``kernel()`` -> its kernel (both made when the first piece comes)."""

    def __init__(self, text: D.V41Text, store: Any, kernel: Any, card: Any = None, helpers: Optional[Callable[[], Any]] = None, line: Optional[Callable[[], Any]] = None):
        self.text, self.cfg, self._make, self.card, self.helpers = text, text.cfg, (store, kernel), card, helpers          # (``helpers()`` -> formhp_pd_help.Help, or None)
        self.last = max(self.cfg.kv_sources)                 # (the block behind the ones a middle runs through; it writes its compressed rows)
        self.paces, self.supply, self.pool = Paces(self.cfg), None, None
        self._left: List[Any] = []                           # (pools that went back with a tensor in them)
        self._blas: Set[Tuple[int, int]] = set()             # (threads and streams cuBLAS has its memory for: :meth:`_blas_ready`)
        self._token_bytes, self._halves, self.off = {False: TOKEN_BYTES, True: HALF_TOKEN_BYTES}, None, ""
        self.count, self.slots = {"prompts": 0, "pieces": 0, "tokens": 0, "given up": 0}, 0
        #: tokens of the last prompt's wide pieces, a guess at the next one's (:meth:`reach`)
        self.wide = WIDE
        #: whose middle is under way or done, the state that is at its place, the prompt's tokens (int64)
        self.req: Any = None
        self.st: Optional[D.V41State] = None
        self.tokens: Any = None
        #: which way the prompt in hand has come so far, (it, "cards" | "pieces"); None, or another one's = this one begins. And what the piece decided on comes behind (:meth:`Paces.took_piece`: ``opened``)
        self._went: Optional[Tuple[Any, str]] = None
        self._came: Optional[Tuple[Any, int, set]] = None    # the prompt in hand: it, the tokens in front of its first pass, the ways it has shown the time of
        self.tried: Optional[Tuple[Any, str]] = None         # a prompt that does not go through all cards, and the way it is to try instead, only because nobody has taken that one for long
        self._opened: Optional[int] = None
        self.why, self._pass, self.width = "", None, 16384                                   # (``width``: of the runtime's passes, until one is seen)
        #: what the last piece of a prompt left for the blocks above (:meth:`Piece.end`), and those blocks' answer, [1, hidden], until the runtime's last pass over the prompt asks for it
        self.tail: Any = None
        self.row: Optional[torch.Tensor] = None
        #: all cards as a pipeline (:class:`Lead`), made when the first prompt asks for it; None = this server has none
        self.lead: Optional[Lead] = Lead(self, line) if line is not None else None

    def halves(self) -> bool:
        """The streams of the piece in hand stand in fp16: settled when its width is looked for (:meth:`next_piece`), so that it is booked, computed and measured as one thing."""
        return self._halves_now() if self._halves is None else self._halves

    def _halves_now(self) -> bool:
        from flliper.srt.models import deepseek_v41_stage as stage

        if not halves_on():
            return False
        kernels = stage.streams(self.card if self.card is not None and torch.cuda.is_available() else torch.device("cpu"))
        return kernels is not None and kernels.fits(self.cfg.hc, self.cfg.hidden)

    @property
    def token_bytes(self) -> int:
        """Bytes a token of a piece takes, as the pieces so far have shown: a number for each kind of streams."""
        return self._token_bytes[self.halves()]

    @token_bytes.setter
    def token_bytes(self, n: int) -> None:
        self._token_bytes[self.halves()] = int(n)

    def over(self) -> None:
        """The prompt is another one, or gone."""
        self.req = None                                      # (in front: this ends no pass of that prompt)
        self.give_back()
        self.st = self.tokens = self.tail = self.row = None

    # -- which way
    def pass_begins(self, req: Any, first: int, n: int) -> None:
        """A pass that goes the way with the partner cards, unless wide pieces take it over: how long the one before took, if it was one of the same prompt."""
        self.passed(req, first)
        if self._came is None or self._came[0] is not req or not first:
            self._came = (req, first, set())
        if not first:                                        # (the same one from its first token again)
            self._went = None
        self._pass = (req, first, n, time.perf_counter(), self._way(req) is None)

    def passed(self, req: Any, upto: int, ends: bool = False) -> None:
        """The pass in front of what comes next of ``req``, behind ``upto`` tokens, is through. (Said in front of :meth:`Lead.comes`, too: what it took may open that question again.)"""
        was = self._pass
        if was is not None and was[0] is req and was[1] + was[2] == upto:
            self._pass = None
            self._says(req)
            asked = self.paces.took(was[2], was[1], time.perf_counter() - was[3], ends=ends, begins=was[4])
            self._heard("cards", asked, not ends or asked is not None)

    def _heard(self, way: str, asked: Optional[bool], went: bool = True) -> None:
        """The prompt in hand has come some of its way by ``way``; ``went`` = so much of it that it has not gone past that one, however narrow its passes are. The way was asked again: what this prompt was refused by the old times is
        asked again, too."""
        if went and self._came is not None:
            self._came[2].add(way)
        if asked and self.lead is not None:
            self.lead.refused = None

    def prompt_ends(self, req: Any, whole: int) -> None:
        """The last of its passes is through (none comes behind it to say so): a long one counts for every way it has shown nothing of."""
        self.passed(req, whole, ends=True)
        came, tried, self._pass, self._went, self._came, self.tried = self._came, self.tried, None, None, None, None
        if came is None or came[0] is not req or whole - came[1] < 2 * LEAST:
            return
        self.paces.passed_over(*(way for way in self.paces.left if way not in came[2]))
        if tried is not None and tried[0] is req and tried[1] not in came[2]:                    # (it was to be tried and could not: not with every prompt from now on)
            self.paces.left[tried[1]].spent = self.paces.left[tried[1]].gap

    def _says(self, req: Any) -> None:
        self.paces.whose = str(getattr(req, "rid", "?"))[-60:]

    def goes(self, req: Any, way: str) -> None:
        """What comes next of ``req`` stands behind tokens that went this ``way``: "cards" = a pass with the partner cards, "pieces" = wide pieces, of this card or through all of them."""
        self._went = (req, way)

    def _way(self, req: Any) -> Optional[str]:
        """Which way ``req`` has come so far; None = this is where it begins."""
        return self._went[1] if self._went is not None and self._went[0] is req else None

    def _learns(self, n: int, first: int, seconds: float, came: int, coming_ms: float) -> None:
        """A wide piece of ``n`` tokens behind ``first`` is through: ``came`` experts came for it, on their way for ``coming_ms``."""
        self._says(self.req)
        self._heard("pieces", self.paces.took_piece(n, self.slots, first, seconds, came, coming_ms, self._opened))
        self._opened = None
        self.goes(self.req, "pieces")

    def _todo(self, first: int, whole: int, most: int) -> int:
        """Tokens from ``first`` on that wide pieces of up to ``most`` compute of a prompt: all of them, if the last piece can hold every row the upper blocks read (they get them from one piece), or those in
        front of these rows, up to the edge of a group."""
        owed, group = self.text.owed(self.last), max(self.cfg.ratios)
        if os.environ.get(ENV_END, "1").strip() != "0" and most >= owed and (first == 0 or whole - first >= owed):
            return whole - first
        end = whole - owed
        return max(0, end - end % group - first)

    def next_piece(self, first: int, whole: int, say: bool = False, width: int = 0, anyway: bool = False) -> int:
        """Tokens of the wide piece that begins at ``first`` in a prompt of ``whole``; 0 = this goes the way with the partner cards. A piece that ends the prompt hands its last rows on to the upper blocks.
        ``width`` = the runtime's pass in hand (as wide as its others, unless it ends the prompt). ``say``: a line of both ways' times to the prompt's end and what became of it. ``anyway``: the prompt was to go through all
        cards and could not (:class:`Lead`), so the choice is this card's piece or a pass, and it is not made by these times: they lie close together, and the rest goes through all cards the sooner the wider this is.

        A prompt that has begun stays on its way unless the other one takes :data:`Paces.CHANGE` less of what is left of it."""
        self._halves = self._halves_now()
        todo, how, group = self._todo(first, whole, MOST), level(), max(self.cfg.ratios)
        self.width = int(width) or self.width
        if not how or self.off or todo < LEAST or first % group or self._owed():
            return 0
        req = self.req if self.req is not None else None if self._pass is None else self._pass[0]
        went = self._way(req)
        other, k = self.paces.ever(whole - first, first, self.width, begins=went is None), -(-todo // MOST)
        ever = other if how == 1 and not anyway else float("inf")
        ever *= {None: self.paces.lets("cards") / self.paces.lets("pieces"), "cards": 1.0 - self.paces.CHANGE, "pieces": 1.0 / (1.0 - self.paces.CHANGE)}[went]
        self._opened = {None: 0, "cards": 1, "pieces": None}[went]
        opens = 0.0 if self._opened is None else self.paces.opens[self._opened]

        def behind(todo: int) -> float:                      # (what follows the pieces: the upper blocks, or a pass over what they leave)
            left = whole - first - todo
            return self.paces.end if not left else self.paces.ever(left, first + todo, self.width)

        def told(what: str, takes: float, n: int, ring: int) -> int:
            self.why = what
            if say:
                logger.info("%s way: %d tokens behind %d: %.1f s in %d wide pieces of %d (%d places) and what follows them (%.1f), %.1f of it for the first one; %.1f s with the partner cards in passes of %d -> %s (%s=%d)", MARK,
                            whole - first, first, takes, -(-todo // max(1, n)), n, ring, behind(todo), opens, other, self.width, what or "wide pieces", ENV, how)
            return 0 if what else n

        best = opens + k * self.paces.piece(-(-todo // k), RING_MOST, first + todo // 2) + behind(todo)
        if best >= ever:                                     # (asked before the card is emptied for a piece: with all the room there may be)
            return told("the partner cards are as fast", best, -(-todo // k), RING_MOST)
        try:
            most = self.widest()
        except Exception as exc:  # noqa: BLE001 -- no store, no kernel: every prompt goes as ever
            self.off = f"{type(exc).__name__}: {str(exc)[:300]}"
            logger.warning("%s OFF: %s -- every prompt goes the way with the partner cards", MARK, self.off)
            return 0
        todo = self._todo(first, whole, most)
        if most < LEAST or todo < LEAST:
            return told(f"the card has room for {most} tokens", best, most, 0)
        n, ring, takes = self._cut(todo, first, most)
        takes += opens + behind(todo)
        if takes >= ever:
            return told("the partner cards are as fast", takes, n, ring)
        n = min(todo, n + -n % group)
        if n < todo and first + todo == whole:               # (what is left behind this piece has to hold every row the upper blocks read)
            left = todo - self.text.owed(self.last)
            n = min(n, left - left % group)
        self.wide = n if n < todo else max(self.wide, n)
        return told("", takes, n, ring)

    def reach(self, first: int, whole: int) -> int:
        """Up to where the first wide piece of a prompt, on this card or through all of them, will read its Engram rows: a guess in front of the pass, when nobody has looked at the card's memory yet. 0 = no wide piece comes."""
        todo = self._todo(first, whole, MOST)
        return first + min(todo, self.wide) if level() and not self.off and todo >= LEAST and first % max(self.cfg.ratios) == 0 else 0

    def _cut(self, todo: int, first: int, most: int) -> Tuple[int, int, float]:
        """(tokens a piece, experts of the ring, s for all) of ``todo`` tokens in pieces of up to ``most``, all alike: the number of pieces that takes least. Few wide ones bring the experts in less often, more
        narrow ones leave room for a longer ring."""
        best, k = (0, 0, float("inf")), -(-todo // most)
        while True:
            n = -(-todo // k)
            ring = self._ring_beside(n)
            took = k * self.paces.piece(n, ring, first + todo // 2)
            if took < best[2]:
                best, since = (n, ring, took), k
            k += 1
            if k > since + 3 or todo // k < LEAST:
                return best

    def widest(self) -> int:
        """By the card's free memory at this moment, what this middle's own pool holds already counted as free, and by its books: a piece never books the card over its total."""
        self._open()
        most = _int(ENV_ROWS, LEAST, MOST) // STEP * STEP
        if self.card is None:
            return most
        from flliper.srt.layers.moe.formhp_landing import SLOTS

        assert WAVE <= SLOTS
        self.pool_ready()
        return min(most, max(0, self._room() - self._whatever_it_is(self.slots if self.store.ring is not None else self._ring_asked() or RING)) // self.token_bytes // STEP * STEP)

    def pool_ready(self) -> None:
        """What other pools and the general cache hold free is of no use to a pool of its own: it goes back in front of it."""
        if self.pool is None and self.card is not None:
            from flliper.srt import formhp_pfpool

            self.nothing_left()
            formhp_pfpool.release(MARK)
            torch.cuda.empty_cache()

    def nothing_left(self) -> int:
        """Pools that went back with a tensor in them (whoever broke off still held it, a circle Python has not looked for) go now, if it has gone. -> how many still stand (the next prompt takes that memory: :meth:`own_memory`)."""
        if self._left:
            from flliper.srt import formhp_pfpool

            gc.collect()
            stand = [p for p in self._left if formhp_pfpool._pool_has_live_blocks(p)]
            gone, self._left = len(self._left) - len(stand), stand
            if gone:
                torch.cuda.empty_cache()
                logger.info("%s the memory of %d prompt(s) that had something in it is free again%s", MARK, gone, f", {len(stand)} still stand" if stand else "")
        return len(self._left)

    def _room(self, back: bool = False) -> int:
        """Bytes a middle may take of the card now: what is free, its own pool's among it, and no more than the books allow. ``back``: once the rows that are lent to experts have gone back."""
        from flliper.srt import formhp_kv_index_vmm, formhp_vram_ledger

        room, books = int(torch.cuda.mem_get_info(self.card)[0]) - formhp_kv_index_vmm.owed_bytes() + self._pool_bytes() - self._stays_free(), formhp_vram_ledger.current()
        if back:
            from flliper.srt import formhp_lend_rows

            lend = formhp_lend_rows.installed()
            room += int(lend.lent_levels() * lend.level_bytes)
            if books is not None:                            # (asked of a copy without them. Added to what is left beside them it would be too much: beyond the plan's post of a pass other room pays for them)
                without, name = copy.copy(books), formhp_vram_ledger.LEND_ROWS_SCOPE
                with books._lock:
                    without.scopes, without.lent = {k: v for k, v in books.scopes.items() if k != name}, set(books.lent) - {name}
                without._lock = threading.Lock()
                books = without
        return room if books is None else min(room, int(books.room_for_lent(BOOKED)) << 20)

    @staticmethod
    def _ring_asked() -> int:
        asked = _int(ENV_RING, 0, 0)
        return max(2 * WAVE, asked // WAVE * WAVE) if asked else 0

    def _ring_beside(self, n: int) -> int:
        """Experts of the ring beside a piece of ``n`` tokens: as many as the room it leaves holds (the one that stands, while one does)."""
        if self.supply is not None and self.store.ring is not None:
            return self.slots
        if self._ring_asked() or self.card is None:
            return self._ring_asked() or RING
        return max(RING, min(RING_MOST, (self._room() - self._whatever_it_is(0) - n * self.token_bytes) // sum(self.store.bytes) // WAVE * WAVE))

    def _whatever_it_is(self, ring: int) -> int:
        """Bytes a piece of any width takes: one range's dense part, a ring of so many experts, the kernel's buffers, the rooms for the sums of the cards that help, and what it leaves for the blocks above."""
        return rows_a_range() * RANGE_BYTES + ring * sum(getattr(self.store, "bytes", ())) + int(getattr(self.kernel, "bytes", 0)) + self._rooms() + self._left_bytes()

    def _left_bytes(self) -> int:
        """What a prompt's last piece leaves for the blocks above (:meth:`Piece.end`): its last rows' streams and what each is mixed with, and their picks. It is copied while all of the piece still stands. Any piece may
        be the last one: which it is, is known when its width is."""
        c = self.cfg
        return self.text.owed(self.last) * (c.hc * (c.hidden + 1) * 4 + c.index_topk * 8)

    def _rooms(self) -> int:
        help = self._help()
        return 0 if help is None else help.room_bytes

    @staticmethod
    def _stays_free() -> int:
        from flliper.srt import formhp_chunk_fit as cf

        return (int(cf.NEAR_OOM_MIB) + int(cf.lend_keep_oom_step_mib()) << 20) + int(cf.user_reserve_bytes()) + SLACK

    def _book(self, nbytes: int) -> None:
        """In the card's books, as long as it stands: a lent use, which the plan's post of a prompt pass pays, and the pass the runtime has decided on is counted once with it (the two never stand together). The
        card is not asked: :meth:`widest` has done that, and from its second piece on a middle stands in memory it has taken already."""
        if self.card is not None:
            from flliper.srt import formhp_vram_ledger as ledger

            ledger.pass_net(nbytes / 2**20, BOOKED)
            ledger.hold(BOOKED, nbytes / 2**20, lent=True, reserved=True)

    # -- a piece
    def _open(self) -> None:
        if self.supply is None:
            store, kernel = self._make
            self.store, self.kernel = store(), kernel()
            self.slots = self._ring_asked() or RING
            if self.card is not None:
                D._lut(self.card)                            # (it stays for good: never in a piece's own memory)
            self.supply = Supply(self.store, self.kernel, lambda _l: self.cfg.experts, self.slots, WAVE, self.card)
            logger.info("%s ready: a prompt's middle runs through blocks 0..%d on this card alone, a ring of %d experts or more in waves of %d (%s=%d)", MARK, self.last - 1, self.slots, WAVE, ENV, level())

    def _pool_bytes(self) -> int:
        """Bytes of the memory the pieces have, or will be given again because something still stands in it."""
        from flliper.srt import formhp_pfpool

        pool = self.pool if self.pool is not None or not self._left else self._left[-1]
        return 0 if pool is None else int(formhp_pfpool._pool_bytes(pool))

    @contextlib.contextmanager
    def own_memory(self):
        """A piece's tensors in a pool of their own, that is given back whole behind the pieces of a pass: what is left in the general cache keeps experts from the card for the whole answer."""
        if self.card is None:
            yield
            return
        if self.pool is None:
            self._blas_ready()
            self.pool = self._left.pop() if self._left else torch.cuda.MemPool()               # (what could not go back is used again, there is no second one beside it)
        with torch.cuda.use_mem_pool(self.pool, self.card):
            yield

    def _blas_ready(self) -> None:
        """torch gives cuBLAS 8 MiB for every thread and stream that multiplies, at the first product, and never takes them back. Behind the first long prompt of a server 5.2 GiB of the card stayed with a block of that size in
        them. So this thread has them for the stream it is about to compute on before there is such memory. (Nobody else multiplies on this card for a piece.)"""
        from flliper.srt import formhp_pf_overlap

        stream = torch.cuda.current_stream(self.card)
        who = (threading.get_ident(), int(stream.cuda_stream))
        if who not in self._blas:
            took = formhp_pf_overlap._prewarm_thread(torch.device(self.card).index or 0, stream)
            self._blas.add(who)
            logger.info("%s cuBLAS has its memory for this thread and stream: %.1f MiB of torch's, %.1f of the driver's, in %.1f ms", MARK, took["ws_mib"], took["drv_mib"], took["ms"])

    @staticmethod
    def _stands(pool: Any) -> str:
        """For the log: what still stands in a pool, the largest first, and who asked for it, where torch keeps count."""
        from flliper.srt import formhp_pfpool

        some: List[Tuple[int, str]] = []
        try:
            for b in (b for seg in formhp_pfpool._pool_snapshot(pool) for b in seg.get("blocks", ()) if str(b.get("state", "")).startswith("active")):
                n, by = int(b.get("requested_size") or b.get("size", 0)), [f"{os.path.basename(str(f.get('filename', '?')))}:{f.get('line')} {f.get('name')}" for f in b.get("frames") or ()]
                some.append((n, f"{n} B" + (" (as much as cuBLAS gets)" if n == BLAS_BYTES else "") + (" by " + " < ".join(by[:4]) if by else "")))
        except Exception as exc:  # noqa: BLE001 -- a line of the log
            return f"what it is cannot be read ({type(exc).__name__}: {str(exc)[:80]})"
        some.sort(reverse=True)
        return f"{len(some)} block(s): " + ", ".join(t for _n, t in some[:4])

    def give_back(self) -> None:
        """Nothing of a middle stays on the card (what its state is made of lies elsewhere). Also the end of every pass over a prompt that is computed here (:data:`OTHER_PASSES`)."""
        OTHER_PASSES["n"] += self.req is not None
        if self.supply is not None:
            self.supply.end()
            if self.store.ring is not None and callable(getattr(self.kernel, "forget", None)):
                self.kernel.forget(self.store.ring)
            self.store.close_ring()
            if callable(getattr(self.kernel, "close", None)):
                self.kernel.close()
        if self.pool is not None:
            from flliper.srt import formhp_pfpool

            torch.cuda.current_stream(self.card).synchronize()
            if formhp_pfpool._pool_has_live_blocks(self.pool):                       # (a pool that dies with a tensor in it ends the process)
                logger.warning("%s something of a prompt's middle still stands in its memory, which stays, for the next one: %.0f MiB, %s", MARK, self._pool_bytes() / 2**20, self._stands(self.pool))
                self.count["kept pools"] = self.count.get("kept pools", 0) + 1
                self._left = [*self._left, self.pool]
            self.pool = None
        self._book(0)

    def _help(self) -> Any:
        """The cards that compute what they hold in this piece's blocks; None = none, or nobody asked for it (``FLLIPER_FORMHP_PD_HELP``)."""
        if self.helpers is None or not helped() or _a_card_is_out():         # (one that is out answers nobody)
            return None
        help = self.helpers()
        return None if help is None or help.off else help

    def _owed(self) -> bool:
        """Is a round of the partner cards due, whatever is faster (``formhp_pd_help``)? Asked by who sends one then."""
        help = self.supply.help if self.supply is not None else None
        if help is None or not help.owed:
            return False
        help.owed = False
        return True

    def _kind(self) -> Any:
        from flliper.srt.models.deepseek_v41_stage import Fed

        return Fed if self.halves() else Piece

    def _through(self, ids: torch.Tensor, st: D.V41State, embeds: Callable[[], torch.Tensor], coming: Optional[torch.Tensor], tail: int) -> Any:
        clock = self.supply.clock
        self.supply.help = self._help()
        self.supply.begin(range(self.last), ranges_of(self.cfg, int(ids.shape[0]), tail))
        clock.marks, clock.inside = [], ["dense"]
        clock.mark("")
        backs = timed(clock, self.text)
        try:
            with clock.part("beginning"):
                p = self._kind()(self.text, self.supply, ids, st, embeds, coming, tail)
            for l in range(self.last):
                p.block(l)
            p.sources(self.last)
            left = p.end()
            clock.mark("dense")
        finally:
            for back in backs:
                back()
            self.supply.end()
        for l in range(self.last, self.cfg.layers):          # (no row of theirs is read again: the prompt's end holds every one that counts)
            st.window[l] = None
        return left

    def run(self, ids: torch.Tensor, st: D.V41State, embeds: Callable[[], torch.Tensor], coming: Optional[torch.Tensor] = None, last: bool = False) -> bool:
        """The piece ``ids`` behind ``st``; ``last`` = the prompt ends with it (:attr:`tail` is set then). False = it could not be computed (no room, a defect): ``st`` is what it was."""
        n, first, t0, left = int(ids.shape[0]), st.pos, time.perf_counter(), None
        OTHER_PASSES["n"] += 1
        was = dict(vars(st), window=list(st.window), open=dict(st.open), tapped=dict(st.tapped))
        self._open()
        before, clock, went, self._pass, failed, help = dict(self.supply.total), dict(getattr(self.store, "clock", {})), {}, None, None, self._help()
        helped = dict(help.total) if help is not None else {}
        own, shared, kept = (), {}, []
        try:
            if self.store.ring is None:
                self.slots = self._ring_beside(n)
                self.supply.turns = self.slots // WAVE
            self._book(self._whatever_it_is(self.slots) + n * self.token_bytes if self.card is not None else 0)
            if self.store.ring is None:
                with self.own_memory():
                    self.store.open_ring(self.slots)
                    if callable(getattr(self.kernel, "open", None)):
                        self.kernel.open()
                if callable(getattr(self.kernel, "know", None)):
                    self.kernel.know(self.store.ring)
            with self.own_memory():
                had = self._mark_peak()
                left = self._through(ids, st, embeds, coming, self.text.owed(self.last) if last else 0)
                if self.card is not None:
                    torch.cuda.current_stream(self.card).synchronize()               # (its time is a piece's, not a launch's)
                self._learn_peak(had, n)
                went = self.supply.clock.read()
            # What outlives the piece goes out of its memory: 200 MiB for the blocks above, until they have read them, in this very pass; and the state, whose standing windows are written over when all else is done
            own, shared = left or (own, shared)
            kept = st.keep([*own, *shared.values()])
            left = None if left is None else (kept[: len(own)], dict(zip(shared, kept[len(own):])))
        except HelpFailed as exc:
            failed, left = (None, str(exc)), None
        except Exception as exc:  # noqa: BLE001 -- the way with the partner cards computes the same tokens
            from flliper.srt.formhp_vram_ledger import is_oom

            failed, left = (is_oom(exc), f"{type(exc).__name__}: {str(exc)[:300]}"), None
        if failed is not None:                               # (out here: the exception held the piece's tensors, and with them its memory; what was to outlive it is let go as well, the other way needs the room)
            own, shared, kept = (), {}, []
            st.__dict__.clear()
            st.__dict__.update(was)
            self.supply.failed = None
            if failed[0] is None:                            # (a partner card did not do its part: the same piece once more, with its experts brought over -- or, for one that says nothing, its next round at once)
                help.gone(failed[1])
                self.give_back()
                return not self._owed() and self.run(ids, st, embeds, coming, last)
            self.count["given up"] += 1
            if failed[0] and self.count["given up"] < 3:     # (an allocation nobody has booked: named, and the next piece is narrower)
                self.token_bytes += self.token_bytes // 4
            else:                                            # (experts that did not come, a sum that lacks one: a defect. What it computed is thrown away, and it is not asked again)
                self.off = failed[1]
            logger.log(logging.ERROR if self.off else logging.WARNING, "%s GIVEN UP at %d + %d tokens, the prompt goes on with the partner cards%s: %s", MARK, first, n,
                       " (from now on all of them)" if self.off else "", failed[1])
            self.give_back()
            return False
        self.tail = left
        took, late = time.perf_counter() - t0, {k: v - clock.get(k, 0) for k, v in getattr(self.store, "clock", {}).items()}
        self.paces.split, takes = self.supply.split, self.paces.piece(n, self.slots, first)
        self._learns(n, first, took, sum(c for _o, c in self.supply.split), late.get("copies ms", 0.0))
        self.count["pieces"] += 1
        self.count["tokens"] += n
        now = self.supply.total
        logger.info("%s piece %d + %d tokens in %.2f s (%.0f a second; %.1f us a token, by the partner cards' way %.1f): experts %s, waited %.0f ms for them (loader: %d places full %.0f ms%s), %.0f KiB of the card a token and %.0f MiB; the card's ms: %s; %.2f s by the timeline", MARK, first, n, took,
                    n / max(took, 1e-9), 1e6 * took / n, 1e6 * self.paces.ever(n, first, min(n, self.width), False) / n, ", ".join(f"{k} {now[k] - before[k]}" for k in (OWN, RAM, CARD, PUSH, THERE)) + (
                        "" if help is None else f" (waited {help.total['wait_ms'] - helped['wait_ms']:.0f} ms for the cards that compute them; {help.goes_ms()}; " + ", ".join(
                            f"{k} {v - helped[k]:.0f}" for k, v in help.total.items() if k.startswith("card ")) + ")"),
                    now["wait_ms"] - before["wait_ms"], self.slots, now["ring_ms"] - before["ring_ms"], "".join(f", {k} {v:.0f}" for k, v in late.items()), self.token_bytes / 1024,
                    self._whatever_it_is(self.slots) / 2**20, told(went, self.supply.clock.dry), takes)
        return True

    def _mark_peak(self) -> int:
        if self.card is None:
            return 0
        torch.cuda.reset_peak_memory_stats(self.card)
        return int(torch.cuda.memory_allocated(self.card))

    def _learn_peak(self, had: int, n: int) -> None:
        if self.card is None:
            return
        took = int(torch.cuda.max_memory_allocated(self.card)) - had
        sure = self.cfg.hidden * (self.cfg.hc * (2 if self.halves() else 4) + 6)                 # (streams, the experts' rows and their sums: a narrow piece, most of whose memory is its range's, does not say less)
        self.token_bytes = max(self.token_bytes // 2, sure, (took * 21 // 20 - rows_a_range() * RANGE_BYTES - self._rooms()) // n + 1)
