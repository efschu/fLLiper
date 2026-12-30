# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the partner cards' part in a wide piece: a card computes the experts it holds, for all rows of the piece. What travels are the rows and the sums, not the experts.

WHY. A piece of 25 000 tokens gives an expert of DeepSeek 390 rows. Eighty-five of a block's 384 experts stand on the two 3080s: 950 MB if the host's card copies them, over the one link it has, and a quarter
of its compute. Their sums are 360 MB, the rows go out on the other half of the link, and the 3080s have nothing else to do meanwhile.

WHERE. In the partner card's lent rows (``formhp_partner_lend``: places of its arena no expert lives in while a prompt is read; ``layers/moe/formhp_lent_stage`` says whose they are, here as in a prompt's
window). The arena is mapped by the host's card, so the rows are written into them and the sums are read out of them straight over the switch. The RAM's link sees neither. Nothing is allocated on that card but
some MiB.

HOW. One request at a time and card, by words in a small page-locked memory every process maps (:class:`Shared`): the host's card writes the rows of a range as soon as it has them, the routing behind them, both straight
into the card's places, and the request; the card adds its experts' sums, for the rows that ask one of them, in the order of these rows, and answers. A card that does not answer, or says that it cannot, is not asked again (:class:`HelpFailed`): its
experts come over as before.

IN SEVERAL GOES, WHILE THE BLOCK'S DENSE PART IS STILL BEING COMPUTED. A block of 33 654 tokens keeps a 5090 for 240 ms, 130 of them for the dense part, range by range; a 3080 has some 80 ms to do. A go is some ranges: as
soon as the last of them is computed its routing goes out and the cards are asked (:meth:`Help.lay`), a card's places are cut in two halves, one for the rows that come while it computes those in the other. Its sums come
over the moment it answers, on a stream of their own, into a room that stands for this card and this half; when they are there they are added, behind whatever the compute has been given by then: nothing waits for a copy
that is under way while there is other work. The host is far ahead of its card in the dense part, so it is the one that looks after the goes: between launches, and while it waits for the routing (:meth:`Help.until`). In
one start two goes went one behind the other when the dense part was over, and shared one room behind the block's own experts: 82 ms a block in which the host's card waited for them.

NOBODY WAITS ON THE CARD MEANWHILE. Between two rounds a partner card has its next one on it already, launched and waiting for its first request, and whatever waits for the card to be idle waits for that round: a free
of device memory, perhaps more. A piece's next round begins when the piece is over, so both 3080s stood in their first block until the host gave them up (seen at two starts); and a call that holds Python's
lock takes the rank's heartbeat with it, which counts as dead after 5 s. So for a piece the cards are told that there is no work (:attr:`Help.rest`: the word they get when the server is idle; their round leaves the
card, their loops sleep), and behind it that there is. Two more things keep a card that stands all the same from holding a prompt up: its part has run once for nobody at the boot (``formhp_pd_here.rehearse``), and one
that says nothing is owed its next round, at once (:attr:`Help.owed`).

Nothing here knows a model: rows of ``hidden`` numbers in fp16, the experts and the weights of every row, a kernel that adds weighted experts (``formhp_pd_supply``)."""

from __future__ import annotations

import contextlib
import functools
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)
MARK = "FORMHP-PD"
#: words a card (and the host) has, and the bytes of a card's last message
WORDS, TEXT = 64, 512
#: the host's words: how many requests there have been, the last one's kind, block, rows and routes a row, the first block of the piece, the first of its places (the beginning of a half); the dimensions of the memory
#: and the width of a row; from ``NEED`` on: rows of this request that ask card s; from ``SEATS`` on: the lane's seat of card s
SEQ, KIND, BLOCK, ROWS, ROUTES, FIRST, AT, DIMS, HIDDEN, NEED, SEATS = 0, 1, 2, 3, 4, 5, 6, 8, 16, 32, 48
#: a card's words: the last request it has answered, whether it takes part (1), not now (0) or never again (-1), us it computed for the request, is somebody there
DONE, STATE, US, THERE = 0, 1, 2, 3
BEGIN, COMPUTE, END = 1, 2, 3
#: s a card has for an answer (a block of 25 000 rows takes it 0.05), s all of them have to leave behind one that failed; both together well below the 5 s of ``formhp_detach``'s heartbeat
ANSWER_S, LEAVE_S = 2.0, 0.5
#: rows of one step of the sums into the host's, and of what a partner card does with rows beside the kernel (it has little free memory)
STEP, SMALL = 4096, 512


class HelpFailed(RuntimeError):
    """A partner card did not do its part: nothing of the piece counts, and it is not asked again."""


class Shared:
    """The memory between the processes: ``t`` uint8. ``dims`` = (cards, blocks, experts, rows, routes a row); None = as its creator wrote them."""

    def __init__(self, t: torch.Tensor, dims: Optional[Tuple[int, int, int, int, int]] = None):
        a = t.numpy()
        self.head = a[: 8 * WORDS].view(np.int64)
        if dims is not None:
            self.head[:] = 0
            self.head[DIMS: DIMS + 5] = dims
        self.cards, self.blocks, self.experts, self.rows, self.routes = (int(v) for v in self.head[DIMS: DIMS + 5])
        at = 8 * WORDS
        self.words = a[at: at + 8 * WORDS * self.cards].view(np.int64).reshape(self.cards, WORDS)
        at += self.words.nbytes
        self.text = a[at: at + TEXT * self.cards].reshape(self.cards, TEXT)
        at += self.text.nbytes
        #: the slot of every expert in the card's own block, -1 = it does not stand there
        self.slots = a[at: at + 4 * self.cards * self.blocks * self.experts].view(np.int32).reshape(self.cards, self.blocks, self.experts)
        at += self.slots.nbytes
        #: of the go in each half, written by the host's card: lanes an expert, rows that ask a card
        n = 8 * self.experts
        self.count, self.counts = a[at: at + n].view(np.int32).reshape(2, self.experts), t[at: at + n].view(torch.int32).view(2, self.experts)
        at += n
        n = 8 * self.cards
        self.need, self.needs = a[at: at + n].view(np.int32).reshape(2, self.cards), t[at: at + n].view(torch.int32).view(2, self.cards)

    @staticmethod
    def nbytes(cards: int, blocks: int, experts: int, _rows: int, _routes: int) -> int:
        return 8 * WORDS * (1 + cards) + TEXT * cards + 4 * cards * blocks * experts + 8 * (experts + cards)

    def routed(self, at: int, n: int, k: int) -> Tuple[slice, slice]:
        """In a card's place for the routing (:func:`routing_bytes`, behind its rows): the bytes of the experts of ``n`` rows from row ``at`` on, ``k`` each, int16, and those of their weights, fp16."""
        ids = 2 * at * self.routes
        return slice(ids, ids + 2 * n * k), slice(ids + 2 * self.rows * self.routes, ids + 2 * self.rows * self.routes + 2 * n * k)

    @property
    def half(self) -> int:
        """Rows a go has at the most, and where the second half of a card's places begins."""
        return self.rows // 16 * 8

    def say(self, card: int, what: str) -> None:
        raw = what.encode()[: TEXT - 1]
        self.text[card, : len(raw)], self.text[card, len(raw)] = np.frombuffer(raw, np.uint8), 0

    def said(self, card: int) -> str:
        return bytes(self.text[card]).split(b"\0")[0].decode(errors="replace")


def routing_bytes(rows: int, routes: int) -> int:
    return 4 * int(rows) * int(routes)


# ---- the partner card ----------------------------------------------------------------------------------------------------------------------------------
class Sums:
    """What a kernel adds into: the sums of the rows that ask one of this card's experts, one behind the other. ``place`` int64 [rows]: a row's place among them."""

    def __init__(self, to: torch.Tensor, place: torch.Tensor):
        self.to, self.place, self.dtype, self.device = to, place, to.dtype, to.device

    def index_add_(self, _dim: int, rows: torch.Tensor, add: torch.Tensor) -> None:
        at = self.place.index_select(0, rows)
        for a in range(0, int(at.shape[0]), SMALL):
            self.to.index_add_(0, at[a: a + SMALL], add[a: a + SMALL].to(self.to.dtype))


class Part:
    """A partner card's side, on a thread of its own. ``x`` / ``sums`` fp16 [rows, hidden] = where the rows come and the sums go, ``routing`` = the bytes where the rows' routing comes; ``block(b)`` = the card's own experts as ``kernel(sums, x, block, where, lanes)``
    reads them; ``enter()`` -> why these places are not the card's now ("" = they are) and ``leave()``."""

    def __init__(self, shared: Shared, card: int, x: torch.Tensor, routing: torch.Tensor, sums: torch.Tensor, block: Callable[[int], Any], kernel: Callable[..., None], enter: Callable[[], str], leave: Callable[[], None],
                 stream: Any = None):
        self.shared, self.card, self.x, self.routing, self.sums, self.block, self.kernel, self.enter, self.leave = shared, int(card), x, routing, sums, block, kernel, enter, leave
        if int(routing.numel()) < routing_bytes(shared.rows, shared.routes):
            raise RuntimeError(f"{int(routing.numel())} bytes for the routing of {shared.rows} rows of {shared.routes}")
        self.mine, self.inside, self.stop = shared.words[int(card)], False, False
        self.device = x.device
        self.stream = torch.cuda.Stream(self.device) if stream is None and x.is_cuda else stream

    def compute(self, b: int, at: int, n: int, routes: int) -> None:
        s = self.shared
        slots = s.slots[self.card, b]
        have = [(int(e), int(slots[e])) for e in np.flatnonzero(slots >= 0)]
        if not have:
            return
        ids, w = (self.routing[part].view(t).view(n, routes) for part, t in zip(s.routed(at, n, routes), (torch.int16, torch.float16)))
        ids = ids.to(torch.int64)
        asked = (torch.from_numpy(slots.astype(np.int64)).to(self.device, non_blocking=True)[ids] >= 0) & (w != 0)
        need = asked.any(1).to(torch.int64)
        m = int(s.head[NEED + self.card])
        out = self.sums[at: at + m].zero_()
        self.kernel(Sums(out, (need.cumsum(0) - 1).clamp_min_(0)), self.x[at: at + n], self.block(int(s.head[FIRST]) + b), have, _Lanes(ids, w, s.count[int(at > 0)].tolist()))
        if self.stream is not None:
            self.stream.synchronize()
        sound = torch.ones((), dtype=torch.bool, device=self.device)
        for a in range(0, m, SMALL):
            sound &= out[a: a + SMALL].isfinite().all()
        rows, sound = int(need.sum()), bool(sound)
        if rows != m:
            raise RuntimeError(f"block {b}: {rows} rows ask this card's experts here, {m} on the host's card")
        if not sound:                                        # (fp16 ends at 65504; the host's card adds in fp32)
            raise RuntimeError(f"block {b}: a sum is no number in fp16")
        settle = getattr(self.kernel, "settle", None)
        if callable(settle):
            settle()

    def answer(self, seq: int) -> None:
        """The request ``seq``, whatever it is."""
        kind, b, at, n, routes = (int(self.shared.head[i]) for i in (KIND, BLOCK, AT, ROWS, ROUTES))
        t0 = time.perf_counter()
        try:
            if kind == BEGIN:
                why = self.enter() if self.mine[STATE] >= 0 else self.shared.said(self.card)
                self.inside = not why
                self.shared.say(self.card, why)
                self.mine[STATE] = 1 if self.inside else min(0, int(self.mine[STATE]))
            elif kind == COMPUTE and self.inside and self.mine[STATE] >= 0:
                self.compute(b, at, n, routes)
            elif kind == END and self.inside:
                self.inside = False
                self.leave()
        except BaseException as exc:  # noqa: BLE001 -- the host's card hears of it and brings these experts over itself
            logger.exception("%s part of card %d failed in block %d", MARK, self.card, b)
            self.shared.say(self.card, f"{type(exc).__name__}: {exc}")
            self.mine[STATE] = -1                            # (it does not compute any more, but stays: the next go's rows may be on their way into its places. The host says when nobody writes there)
        self.mine[US] = int(1e6 * (time.perf_counter() - t0))
        self.mine[DONE] = seq                                # (the last word: what stands before it is seen before it)

    def serve(self) -> None:
        if self.stream is not None:
            torch.cuda.set_device(self.device)
            torch.cuda.set_stream(self.stream)               # (this thread's: whatever it launches goes there)
        self.mine[THERE] = 1
        with torch.inference_mode():
            while not self.stop:
                seq = int(self.shared.head[SEQ])
                if seq == int(self.mine[DONE]):
                    time.sleep(5e-5 if self.inside else 2e-3)
                else:
                    self.answer(seq)


class _Lanes(NamedTuple):
    ids: torch.Tensor
    weights: torch.Tensor
    count: List[int]


# ---- the host's card -----------------------------------------------------------------------------------------------------------------------------------
class Wire:
    """How the host's card reaches a partner card's places: ``x[c]`` / ``routing[c]`` / ``sums[c]`` = their addresses as this card sees them, ``copy(to, from, bytes)`` on the current stream, ``fence(c)`` behind the
    writes (they are at the far end once a read of that card has come back)."""

    def __init__(self, x: Mapping[int, int], routing: Mapping[int, int], sums: Mapping[int, int], copy: Callable[[int, int, int], None], fence: Callable[[int], None] = lambda _c: None):
        self.x, self.routing, self.sums, self.copy, self.fence = dict(x), dict(routing), dict(sums), copy, fence


def cuts(edges: Sequence[int], most: int) -> List[int]:
    """Where the goes of a block whose ranges end at ``edges`` begin, and its end: each at the last end of a range that ``most`` rows reach, so the last one, which nobody computes beside for long, is the smallest. A
    range wider than a go is cut."""
    out = [0]
    while out[-1] < edges[-1]:
        fit = [e for e in edges if out[-1] < e <= out[-1] + most]
        out.append(fit[-1] if fit else out[-1] + most)
    return out


#: the streams of the host's card: the one its compute runs on, one for what goes out to the cards, one for what comes back
MAIN, OUT, BACK = "compute", "out", "back"


class Streams:
    """The host's card, as the goes use it. ``card`` None: there is none, everything is done when a call comes back and every event is None."""

    def __init__(self, card: Any = None):
        self.card, self.own = card, {k: torch.cuda.Stream(card) for k in (OUT, BACK)} if card is not None else {}

    def _of(self, which: str) -> Any:
        return self.own.get(which) or torch.cuda.current_stream(self.card)

    def do(self, which: str, launch: Callable[[], None]) -> None:
        if self.card is None or which == MAIN:
            launch()
            return
        with torch.cuda.stream(self._of(which)):
            launch()

    def event(self, which: str) -> Any:
        """Behind what the stream has been given."""
        return None if self.card is None else self._of(which).record_event()

    def wait(self, which: str, ev: Any) -> None:
        """What the stream is given from now on stands behind ``ev``."""
        if ev is not None:
            self._of(which).wait_event(ev)

    def synchronize(self) -> None:
        for s in self.own.values():
            s.synchronize()


class _Go:
    """The rows ``a`` .. ``e`` of a block, in the places from ``at`` on. ``upto`` = sent as far as here; ``sent`` = behind their way to the cards (True: they are there); ``asked`` = when the cards were, s; ``left`` = those
    who have not answered; ``need`` = card -> rows that ask him."""

    def __init__(self, k: int, a: int, e: int, at: int):
        self.k, self.a, self.e, self.at, self.upto = k, a, e, at, a
        self.sent: Any = None
        self.asked: Optional[float] = None
        self.left: List[int] = []
        self.need: Dict[int, int] = {}


class Help:
    """The host's side. ``cards`` = the seats behind the shared memory's cards 0, 1, ...

    A block: :meth:`lay` behind every range of its dense part, :meth:`until` while the host waits for the last one's routing; then :meth:`take` the cards' sums as long as something is :attr:`left`, or whenever some are
    :meth:`ready`. ``part()`` = around what is launched to add them, for a clock."""

    def __init__(self, shared: Shared, wire: Wire, cards: Sequence[int], hidden: int, card: Any = None, rest: Callable[[bool], None] = lambda _on: None, streams: Any = None):
        self.shared, self.wire, self.cards, self.hidden, self.card = shared, wire, list(cards), int(hidden), card
        self.on = streams or Streams(card)
        #: ``rest(True)`` = no round comes now, the partner cards need not wait for one; ``rest(False)`` = one may
        self.rest, self.resting = rest, False
        self.off = ""
        self.here: List[int] = []                            # the cards that take part in this piece, as numbers of the shared memory
        #: ... that have let the time for an answer pass; and is the next thing due a round of the partner cards, because one of them may stand until it comes (whoever sends one takes this back)
        self.silent: set = set()
        self.owed = False
        self.part: Callable[[], Any] = contextlib.nullcontext
        #: (half, card) -> where his sums stand on this one until they are added, and the event behind the last time they were read there
        self.room: Dict[Tuple[int, int], torch.Tensor] = {}
        self.read: Dict[Tuple[int, int], Any] = {}
        #: where the goes of this piece's blocks begin, and their end
        self.cut: List[int] = [0, 0]
        #: the block under way: its number in the piece, the cards that have experts of it, (sums, rows, experts, weights) of all its rows; its goes the cards have not computed, the first may have been asked for; sums that
        #: come or have come and are not added (go, card, the event behind their copy); the ranges that are computed (first row, end, the event behind it); is its dense part over
        self.block, self.those, self.work = 0, [], None
        self.goes: List[_Go] = []
        self.come: List[Tuple[_Go, int, Any]] = []
        self.ranges: List[Tuple[int, int, Any]] = []
        self.over = False
        #: a half -> the events behind the copies out of the cards' sums there: they are through before the next go's are made
        self.gone_out: Dict[int, List[Any]] = {}
        self.there: Optional[torch.Tensor] = None
        self.of: List[List[int]] = []
        self.first = 0
        #: over the piece, of every go of a block: [blocks, ms between the end of the dense part and its request (less than 0: before), ms a card computed, ms the host waited for its sums]; the block's
        #: requests, s
        self.clock: List[List[float]] = []
        self._asked: Dict[int, float] = {}
        self._end = 0.0
        #: over all pieces: ms the host waited for the cards' answers, ms every card computed; blocks with experts computed there
        self.total: Dict[str, float] = {"wait_ms": 0.0, "blocks": 0.0, **{f"card {s} ms": 0.0 for s in self.cards}}

    def seats(self) -> List[int]:
        return [self.cards[c] for c in self.here]

    @property
    def room_bytes(self) -> int:
        """What the rooms for the cards' sums take of this one while a piece is computed, at the most."""
        return len(self.cards) * 2 * self.shared.half * 2 * self.hidden

    # -- requests
    def _ask(self, kind: int, b: int = 0, at: int = 0, n: int = 0, routes: int = 0) -> None:
        h = self.shared.head
        h[KIND], h[BLOCK], h[AT], h[ROWS], h[ROUTES] = kind, b, at, n, routes
        h[SEQ] += 1

    def _has(self, c: int) -> bool:
        """Has the card answered the last request?"""
        return int(self.shared.words[c][DONE]) == int(self.shared.head[SEQ])

    def _wrong(self, c: int, waited: float, most: float) -> str:
        """What is wrong with the card's answer to the last request, for which ``waited`` s have passed; "" = nothing so far."""
        if not self._has(c):
            if waited <= most:
                return ""
            self.silent.add(c)
            self.owed = True
            return f"card {self.cards[c]} has not answered for {most:.1f} s"
        return f"card {self.cards[c]}: {self.shared.said(c)}" if int(self.shared.words[c][STATE]) < 0 else ""

    def _answered(self, cards: Sequence[int], seconds: float) -> str:
        """Wait for the answers of ``cards``, ``seconds`` for all of them together -> "", or what is wrong."""
        t0, wrong = time.perf_counter(), ""
        for c in cards:
            while not self._has(c) and time.perf_counter() - t0 <= seconds:
                time.sleep(5e-5)
            his = self._wrong(c, seconds + 1.0, seconds)     # (of every card: who is silent is not asked for his leave either)
            wrong = wrong or his
        self.total["wait_ms"] += 1e3 * (time.perf_counter() - t0)
        return wrong

    def begin(self, edges: Sequence[int]) -> List[int]:
        """A piece begins whose blocks are computed in ranges that end at ``edges`` (the first begins at 0) -> the seats that take part. One whose places are not its own just now is left out."""
        self.here = []
        self._forget()
        if self.off or edges[-1] <= 0:
            return []
        self._rest(True)
        self._ask(BEGIN)
        wrong = self._answered(range(len(self.cards)), ANSWER_S)
        if wrong:
            self._ask(END)                                   # (one that is in, or comes late, leaves again)
            self._rest(False)
            self.gone(wrong)
            if self.owed:
                raise HelpFailed(wrong)
            return []
        self.here = [c for c in range(len(self.cards)) if int(self.shared.words[c][STATE]) == 1]
        if self.here:
            self.cut = cuts(edges, self.shared.half)
            wide = max(e - a for a, e in zip(self.cut, self.cut[1:]))
            self.room = {(h, c): torch.empty((wide, self.hidden), dtype=torch.float16, device=self.card or "cpu") for c in self.here for h in range(min(2, len(self.cut) - 1))}
            self.read, self.gone_out = {}, {}
            self.clock = [[0.0] * 4 for _ in self.cut[1:]]
        else:
            self._rest(False)
        return self.seats()

    def _rest(self, on: bool) -> None:
        if on != self.resting:
            self.resting = on
            self.rest(on)

    def holds(self, first: int, blocks: Sequence[Sequence[Sequence[Tuple[int, int]]]]) -> None:
        """``blocks[b][k]`` = [(expert, its slot there)] of the piece's block ``first`` + b on the k-th of the seats that take part."""
        self.first = self.shared.head[FIRST] = int(first)
        self.shared.slots[:] = -1
        for b, cards in enumerate(blocks):
            for c, some in zip(self.here, cards):
                for e, slot in some:
                    self.shared.slots[c, b, e] = slot
        #: [cards, blocks, experts]: does it stand there; and which cards have any of a block
        self.there = torch.from_numpy(self.shared.slots >= 0)
        self.of = [[c for c in self.here if bool(self.there[c, b].any())] for b in range(self.shared.blocks)]
        if self.card is not None:
            self.there = self.there.to(self.card, non_blocking=True)

    # -- a block
    @property
    def left(self) -> bool:
        """Are there sums of this block that have not been added?"""
        return bool(self.goes or self.come)

    def _forget(self) -> None:
        self.goes, self.come, self.ranges, self.work, self.over, self._asked = [], [], [], None, False, {}

    def lay(self, block: int, first: int, end: int, out: torch.Tensor, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> None:
        """The rows ``first`` .. ``end`` of the block's dense part are launched: what its experts add to (``out``, fp32), what they read (``x``), and the routing. All four hold every row of the block and stay until the last
        go is taken."""
        if first == 0:
            self._forget()
            self.block = block - self.first
            self.those = self.of[self.block] if self.here else []
            if self.those:
                self.work = out, x, ids, weights
                self.goes = [_Go(k, a, e, k % 2 * self.shared.half) for k, (a, e) in enumerate(zip(self.cut, self.cut[1:]))]
                self.total["blocks"] += 1
        if not self.goes:
            return
        self.ranges.append((first, end, self.on.event(MAIN)))
        while self.ready():
            self._add()

    def pump(self) -> None:
        """What can be done for the goes now, without waiting: rows on their way into places that are free, the next request, sums on their way back. Called between launches and while the host waits for its card."""
        while self.goes:
            self._rows()
            go = self.goes[0]
            if go.asked is None:
                if go.sent is None or go.sent is not True and not go.sent.query() or not all(self._has(c) for c in self.here):
                    return
                for c in self.those:
                    go.need[c] = self.shared.head[NEED + c] = int(self.shared.need[int(go.at > 0), c])
                go.left, go.asked = list(self.those), time.perf_counter()
                self._asked[go.k] = go.asked
                self._ask(COMPUTE, self.block, go.at, go.e - go.a, int(self.work[2].shape[1]))
            waited = time.perf_counter() - go.asked
            for c in self.here:
                wrong = self._wrong(c, waited, ANSWER_S)
                if wrong:
                    raise HelpFailed(wrong)
            come = [c for c in go.left if self._has(c)]
            for c in come:
                self._fetch(go, c)
            if go.left:
                return
            self.goes.pop(0)

    def _rows(self) -> None:
        """Rows that are computed and whose places are free go out, and behind a go's last ones its routing."""
        for go in self.goes[:2]:                             # (the third one's places are the first one's)
            for first, end, ev in self.ranges:
                a, e = max(first, go.upto), min(end, go.e)
                if a < e:
                    self.on.wait(OUT, ev)
                    for done in self.gone_out.pop(go.at, ()):                    # (the cards write their sums over those of the go before)
                        self.on.wait(OUT, done)
                    self.on.do(OUT, functools.partial(self._send, self.work, self.those, a, e, go.at + a - go.a))
                    go.upto = e
            if go.upto == go.e and go.sent is None:
                self.on.do(OUT, functools.partial(self._route, self.work, self.those, self.block, go))
                go.sent = self.on.event(OUT) or True

    def _send(self, work: Any, those: List[int], a: int, e: int, at: int) -> None:
        x, size = work[1][a:e], 2 * self.hidden
        x = x if x.dtype == torch.float16 else x.to(torch.float16)
        for c in those:
            self.wire.copy(self.wire.x[c] + at * size, int(x.data_ptr()), (e - a) * size)

    def _route(self, work: Any, those: List[int], b: int, go: _Go) -> None:
        """The go's routing, behind its rows, into every card's own place for it; and for the processors its lanes an expert and the rows that ask each card."""
        s, half, n = self.shared, int(go.at > 0), go.e - go.a
        ids, w = work[2][go.a: go.e].to(torch.int64), work[3][go.a: go.e].to(torch.float16)
        k = int(ids.shape[1])
        s.counts[half].copy_(torch.zeros(s.experts, dtype=torch.int64, device=ids.device).scatter_add_(0, ids.reshape(-1), (w.reshape(-1) != 0).to(torch.int64)).to(torch.int32), non_blocking=True)
        s.needs[half].copy_(torch.stack([(self.there[c, b][ids] & (w != 0)).any(1).sum() for c in range(s.cards)]).to(torch.int32), non_blocking=True)
        parts = [(at.start, t.contiguous()) for at, t in zip(s.routed(go.at, n, k), (ids.to(torch.int16), w))]
        for c in those:
            for at, t in parts:
                self.wire.copy(self.wire.routing[c] + at, int(t.data_ptr()), 2 * n * k)
            self.wire.fence(c)

    def _fetch(self, go: _Go, c: int) -> None:
        """The card has answered: its sums of the go come over, into the room of its half."""
        half, size, us = int(go.at > 0), 2 * self.hidden, int(self.shared.words[c][US]) / 1e3
        self.total[f"card {self.cards[c]} ms"] += us
        self.clock[go.k][2] += us / len(self.those)
        go.left.remove(c)
        if not go.need[c]:
            return
        while any((int(g.at > 0), k) == (half, c) for g, k, _ev in self.come):                  # (his room is still full: its sums are added now, whatever is in front of them)
            self._add()
        self.on.wait(BACK, self.read.pop((half, c), None))   # (... and are out of it)
        self.on.do(BACK, functools.partial(self.wire.copy, int(self.room[half, c].data_ptr()), self.wire.sums[c] + go.at * size, go.need[c] * size))
        ev = self.on.event(BACK)
        self.gone_out.setdefault(go.at, []).append(ev)
        self.come.append((go, c, ev))

    def _add(self) -> None:
        """The sums that have waited longest are added to their rows, behind what the compute has been given."""
        go, c, ev = self.come.pop(0)
        half = int(go.at > 0)
        with self.part():
            self.on.wait(MAIN, ev)
            self.on.do(MAIN, functools.partial(self._sum, self.work, self.block, go, c, self.room[half, c]))
        self.read[half, c] = self.on.event(MAIN)
        self._told()

    def _sum(self, work: Any, b: int, go: _Go, c: int, room: torch.Tensor) -> None:
        """Every row of the go gets what stands in the room for it, one that asks nobody there nothing. (Without a word from the card: which rows these are nobody on the host needs to know.)"""
        out, ids, w = work[0], work[2][go.a: go.e].to(torch.int64), work[3][go.a: go.e].to(torch.float16)
        asks = (self.there[c, b][ids] & (w != 0)).any(1)
        place, on = (asks.cumsum(0) - 1).clamp_min_(0), asks[:, None].to(torch.float16)
        for a in range(0, go.e - go.a, STEP):
            out[go.a + a: min(go.e, go.a + a + STEP)].add_(room.index_select(0, place[a: a + STEP]).mul_(on[a: a + STEP]))

    def until(self, ev: Any) -> None:
        """The host waits until its card has come to ``ev``, the end of the block's dense part (None: it has), and looks after the goes meanwhile."""
        while ev is not None and not ev.query():
            while self.ready():
                self._add()
            time.sleep(5e-5)
        while self.ready():
            self._add()
        self._end, self.over = time.perf_counter(), True
        if self.goes and max((e for _a, e, _ev in self.ranges), default=0) < self.cut[-1]:
            raise RuntimeError(f"{MARK}: block {self.block + self.first} was not laid down to its row {self.cut[-1]}")
        self._told()

    def ready(self) -> bool:
        """Are there sums that have arrived and are not added? (A go that has arrived at the cards meanwhile is asked for.)"""
        self.pump()
        return bool(self.come) and (self.come[0][2] is None or self.come[0][2].query())

    def take(self) -> None:
        """The next sums, whether they have arrived or are still on their way: then the card waits for them, behind all it has been given."""
        t0, k = time.perf_counter(), self.come[0][0].k if self.come else self.goes[0].k
        self.pump()
        while self.goes and not self.come:
            time.sleep(5e-5)
            self.pump()
        ms = 1e3 * (time.perf_counter() - t0)
        self.total["wait_ms"] += ms
        self.clock[k][3] += ms
        if self.come:
            self._add()
        else:                                                # (no row of the last go asked anybody there)
            self._told()

    def _told(self) -> None:
        """Is the block through, its dense part and all of its goes?"""
        if self.over and not self.left:
            for k, t in self._asked.items():
                self.clock[k][0] += 1
                self.clock[k][1] += 1e3 * (t - self._end)
            self._asked, self.work = {}, None                # (the block's rows are nobody's memory any more)

    def goes_ms(self) -> str:
        """The piece's goes, each on average over its blocks."""
        return "asked behind the dense part/computed/waited for, ms a block: " + ", ".join(f"go {k + 1} {t / n:+.0f}/{us / n:.0f}/{wait / n:.0f}" for k, (n, t, us, wait) in enumerate(self.clock) if n)

    def end(self) -> None:
        """The piece is over, or given up: the cards leave the places. Never raises."""
        inside, self.here = self.here, []
        if inside:
            self.on.synchronize()
        self._forget()
        self.room, self.read, self.gone_out, self.there = {}, {}, {}, None               # (nothing of the piece's own memory stays with it)
        if not inside:
            self._rest(False)
            return
        # What was asked last is through before the cards are told, and every one of them is told, whatever the others say: nobody writes into a place somebody else gets. One that has said nothing is not waited for:
        # its places are its own until it has left them (``LentStage.taken``), and it may have to be given its next round first.
        def heard() -> str:
            return self._answered([c for c in range(len(self.cards)) if c not in self.silent], LEAVE_S if self.silent else ANSWER_S)

        wrong = heard()
        self._ask(END)
        wrong = "; ".join(w for w in (wrong, heard()) if w)
        self._rest(False)
        if wrong:
            self.gone(wrong)

    def gone(self, why: str) -> None:
        """It is not asked again."""
        if not self.off:
            self.off = why
            logger.error("%s HELP OFF: %s -- the partner cards' experts come over to the host's card again", MARK, why)


def start(part: Part) -> threading.Thread:
    t = threading.Thread(target=part.serve, name="formhp-pd-help", daemon=True)
    t.start()
    return t
