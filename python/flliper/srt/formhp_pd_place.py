# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, who lives on a card while a long prompt runs through all of them: the experts of the card's own blocks, as many as it has rows for.

WHAT FOR. A piece brings every expert of a block to the card that computes it, once. Who lies on some card comes straight from there. Who lies in RAM comes over the one link all cards share: in the blocks of
DeepSeek-V4.1 a prompt's pieces run through that is every second one, 46 GB a piece, about as long as the cards compute. Meanwhile every card is full of experts of the upper blocks, whom nobody asks for until the
prompt's end. :func:`place` has them change places: an expert of the card's own blocks comes out of his row in RAM onto the card, whoever lives there goes into that row.

WHO MOVES. Only experts that lie on no card. One on another card comes from there every piece, card to card, and the RAM's link does not see him: a row of this card would be spent on him and the link would not have a
byte less. The rows are those of the upper layers the stage's room has left (``formhp_pd_room``), the lowest layer first (the room takes the last ones), and before these the lent rows it has not used: they are
empty, who comes there drives nobody out.

NO TABLE CHANGES. The rows in RAM of a block are read by the card that computes it and by nobody else while a line is open, and nobody reads the upper layers' rows on a card: so the exchange is this card's own
affair. Its store knows where its experts are meanwhile (:meth:`Placed.at`), the tables go on naming the places everybody has again behind :func:`put_back`: the same exchange once more. As with the room no round
may run on the card in between and nobody may move or audit these experts (``formhp_pd_room.host_open``).

HOW. On a partner card (:class:`Placed`) in front of its first piece, on the card that leads the line beside its pieces (:class:`Beside`). Through the stage's ring, a third of it at a time: a third comes in from RAM while those who leave for the third before it go out, link and card do both at once. A thread does it (:meth:`Placed.start`) while the
stage opens; the first piece's experts are asked for behind it. The cards take turns on the RAM's link here too (``formhp_pd_store.Link``), those the first piece reaches late behind everybody who loads for a piece: the
host's card computes its first blocks meanwhile, and the whole prompt waits for these.

NOBODY IS LOST. Three of those who came are looked at in their rows on the card before a piece is computed with them. In front of the exchange every row of these layers is summed on the card, and some bytes of every row in RAM are kept; behind the way home they are compared. Whoever is not where he was, for whatever
reason, is read from the checkpoint, on the card and in RAM (:func:`_mend`). Raises :class:`NotBack` if that fails too: then neither this card nor the experts in RAM may be used any more.

``FLLIPER_FORMHP_PD_PLACE``: pieces of a prompt from which on it is done (:data:`FROM`), 0 = never.

Third-party projects: none swaps experts between RAM and a card for a prompt (ktransformers, Fiddler, llama.cpp place them once; Basalt has them come and go in a cache). The idea and the no-table-changes rule are PF2b's
(``formhp_pf2b_lbswap``), which wrote over rows it could read again from a second copy in RAM; here there is none."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)
MARK = "FORMHP-PD PLACE"
ENV, FROM = "FLLIPER_FORMHP_PD_PLACE", 3
#: parts of the ring that are under way at a time; how a row in RAM is looked at: so many bytes at the beginning, in the middle and at the end of each field
PARTS, LOOK = 3, 32


class NotBack(RuntimeError):
    """Somebody does not live where the tables say, on this card or in RAM."""


class Pair(NamedTuple):
    """An expert out of RAM and the row he has on the card meanwhile."""
    block: int
    expert: int
    row: int                                                 # his row of the block in the cold file
    layer: int                                               # the arena he goes to, and the row there
    slot: int
    lives: int                                               # the expert of ``layer`` who lives there and goes into the row in RAM; -1 = nobody


def from_pieces() -> int:
    from flliper.srt.formhp_pd_form import may_move

    if not may_move():
        return 0
    try:
        return max(0, int((os.environ.get(ENV) or "").strip() or FROM))
    except ValueError:
        return FROM


def choose(want: Mapping[int, Sequence[Tuple[int, int]]], places: Mapping[int, Sequence[Tuple[int, int]]]) -> List[Pair]:
    """``want[block]`` = [(expert, his row in RAM)], ``places[layer]`` = [(row, who lives there | -1)]. The empty rows first, then the lowest layers. A layer's rows go to one block as far as they reach, the one that has
    most left to bring: what a kernel is given at a time lies in one layer."""
    left, out = {b: list(some) for b, some in want.items()}, []
    for empty in (True, False):
        for l in sorted(places):
            rows = sorted((s, e) for s, e in places[l] if (e < 0) == empty)
            while rows and any(left.values()):
                b = max(left, key=lambda b: (len(left[b]), -b))
                n = min(len(rows), len(left[b]))
                out += [Pair(b, e, r, l, s, lives) for (e, r), (s, lives) in zip(left[b][:n], rows[:n])]
                left[b], rows = left[b][n:], rows[n:]
    return out


def places_of(room: Any, end: int) -> Dict[int, List[Tuple[int, int]]]:
    """{layer: [(row, the expert who lives there | -1)]} of the card's rows that are nobody's while the prompt runs: ``end`` = the first block no piece runs through. Not the room's own, and no layer somebody is on his
    way into."""
    card, laid, out = room.card, room.laid, {}
    with card.lock:
        for l in sorted(card.layers):
            if l >= end and l not in laid.layers and not card.busy(l):
                out[l] = [(int(r), int(e)) for r, e in card.live(l)]
        if room.stage:                                       # (the card's lent rows are the room's until it goes: those no region lies in are empty)
            for a in card.stage.areas:
                l = int(a.layer)
                if l not in laid.layers and l not in laid.lent and not card.busy(l):
                    there = {int(r) for r, _e in card.live(l)}
                    out[l] = out.get(l, []) + [(r, -1) for r in range(int(a.first), int(a.first) + int(a.rows)) if r not in there]
    return {l: some for l, some in out.items() if some}


class _Swap:
    """Pairs of experts change places on one card. ``store`` = the stage's (``formhp_pd_store.StageStore``, its ring open), ``card`` = ``formhp_pd_room.Card`` or what has its ``layers`` = {layer: ``Layer``}, ``device``,
    ``home`` and ``alone``; ``fields(block)`` = {field: ("gu" | "down", offset, bytes)} of a row in RAM."""

    def __init__(self, store: Any, card: Any, fields: Callable[[int], Mapping[str, Tuple[str, int, int]]], soon: bool):
        self.store, self.card, self.fields, self.soon = store, card, fields, bool(soon)
        self.pairs: List[Pair] = []
        self.swapped: List[Pair] = []
        self.thread: Optional[threading.Thread] = None
        self.failed: Optional[BaseException] = None
        self.took = 0.0
        self.sums: Optional[Dict[int, List[int]]] = None     # (None = nobody has moved yet)
        if getattr(store, "both_ways", None) is None:        # (kept: torch hands out the same few dozen streams again and again)
            store.both_ways = tuple(torch.cuda.Stream(store.device) if store.device.type == "cuda" else None for _ in range(2))
        self.into, self.out = store.both_ways

    def _who(self, pairs: Sequence[Pair]) -> None:
        self.pairs, self.swapped = list(pairs), [p for p in pairs if p.lives >= 0]
        self._at: Dict[int, Dict[int, Tuple[int, int]]] = {}
        for p in self.pairs:
            self._at.setdefault(p.block, {})[p.expert] = (p.layer, p.slot)

    def _remember(self) -> None:
        """Before anybody moves: the sums of the rows on the card, some bytes of those in RAM."""
        with self.card.alone():                              # (some ms of the card's: two V100s never start from idle at once)
            self.sums = self._sums()
        self.seen = [self._look(p) for p in self.swapped]
        some = sorted({0, len(self.pairs) // 2, len(self.pairs) - 1})
        self.those = {self.pairs[i]: self._look(self.pairs[i]) for i in some}

    def _sums(self) -> Dict[int, List[int]]:
        from flliper.srt.formhp_pd_room import sums

        return {l: sums(self.card.layers[l], self.card.device) for l in sorted({p.layer for p in self.swapped})}

    def _are_they(self, pairs: Sequence[Pair]) -> None:
        """Three of all who move in are looked at before anybody computes with them. Raises."""
        wrong = [p for p in pairs if p in self.those and self._look(p, card=True) != self.those[p]]
        if wrong:
            raise RuntimeError(f"expert {wrong[0].expert} of block {wrong[0].block} has other bytes in row {wrong[0].slot} of layer {wrong[0].layer} than he had in RAM")

    # -- where
    def _ram(self, p: Pair) -> Dict[str, Tuple[int, int]]:
        """{field: (address, bytes)} of the pair's row in RAM."""
        share = self.store.share
        base, runs = int(share.base_ptr()), dict(zip(("gu", "down"), (int(v) for v in share.offs[p.block, p.row])))
        return {f: (base + runs[part] + at, nb) for f, (part, at, nb) in self.fields(p.block).items()}

    def _here(self, p: Pair) -> Dict[str, int]:
        a = self.card.layers[p.layer]
        return {f: a.ptr + off + p.slot * per for f, (off, per, _n) in a.fields.items()}

    def _look(self, p: Pair, card: bool = False) -> bytes:
        """Some bytes of the pair's row in RAM, or of the one on the card."""
        from flliper.srt.formhp_pd_room import view

        here, out = self._here(p) if card else {}, []
        for f, (at, nb) in self._ram(p).items():
            for k in (0, max(0, nb // 2 - LOOK // 2), max(0, nb - LOOK)):
                out.append(view(here[f] + k, min(LOOK, nb), self.store.device).cpu().numpy().tobytes() if card else ctypes.string_at(at + k, min(LOOK, nb)))
        return b"".join(out)

    # -- the copies
    def _slots(self) -> Tuple[int, int]:
        """(first, how many) slots of the ring they pass through."""
        return 0, int(self.store.gu.shape[0])

    def _go(self, stream: Any, behind: Any, runs: Sequence[Tuple[int, int, int]]) -> Any:
        with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
            if behind is not None:
                stream.wait_event(behind)
            self.store._hand_over(runs)
            return self.store._mark(stream)

    def _in(self, runs: Sequence[Tuple[int, int, int]], behind: Any = None) -> Any:
        """Out of RAM, in this card's turn on the link: asked for when the copies can go."""
        link = self.store.side_link
        while behind is not None and not behind.query():
            time.sleep(5e-5)
        if link is not None:
            link.take(later=not self.soon)
        ev = self._go(self.into, None, runs)
        if link is not None:
            link.give(ev.query if ev is not None else None)
        return ev

    def swap(self, pairs: Sequence[Pair]) -> None:
        """The two experts of every pair change places. Twice is as before."""
        store, (ng, nd), (first, slots) = self.store, self.store.bytes, self._slots()
        part = max(1, slots // PARTS)
        gu, down, base, offs = int(store.gu.data_ptr()), int(store.down.data_ptr()), int(store.share.base_ptr()), store.share.offs
        free: List[Any] = [None] * PARTS
        for i, a in enumerate(range(0, len(pairs), part)):
            k = i % PARTS if (i % PARTS + 1) * part <= slots else 0                              # (fewer than three slots: one part)
            some = list(enumerate(pairs[a: a + part], first + k * part))
            came = self._in([r for s, p in some for og, od in (tuple(int(v) for v in offs[p.block, p.row]),) for r in ((gu + s * ng, base + og, ng), (down + s * nd, base + od, nd))], free[k])
            leave, take = [], []
            for s, p in some:
                here, ring, ram = self._here(p), store.places(s), self._ram(p)
                leave += [(ram[f][0], here[f], ram[f][1]) for f in ram]
                take += [(here[f], ring[f][0], ram[f][1]) for f in ram]
            free[k] = self._go(self.out, self._go(self.out, came, leave), take)
        self.settle()

    def settle(self) -> None:
        for s in (self.into, self.out):
            if s is not None:
                s.synchronize()

    # -- behind the prompt
    def _alike(self, p: Pair) -> bool:
        """Behind a repair: every byte of the row in RAM is the checkpoint's (it is read once more, over the card's row and back out of it)."""
        a, ram = self.card.layers[p.layer], self._ram(p)
        if self.card.home.bring([(a._replace(layer=p.block), p.slot, p.expert)])[1]:
            return False
        from flliper.srt.formhp_pd_room import view

        here = self._here(p)
        same = all(torch.equal(view(here[f], nb, self.store.device).cpu(), view(at, nb, "cpu")) for f, (at, nb) in ram.items())
        return same and not self.card.home.bring([(a, p.slot, p.lives)])[1]

    def _wrong(self) -> List[Pair]:
        with self.card.alone():
            now = self._sums()
        return [p for p, was in zip(self.swapped, self.seen) if now[p.layer][p.slot] != self.sums[p.layer][p.slot] or self._look(p) != was]

    def _put_right(self, why: str, wrong: Sequence[Pair]) -> str:
        """``wrong`` = who is not where he was. -> what was mended ("" = nothing had to be). Raises :class:`NotBack`."""
        if wrong:
            why = why or f"{len(wrong)} of {len(self.swapped)} pairs came home with other bytes"
            _mend(self, wrong)
            left = self._wrong() or [p for p in wrong if not self._alike(p)]
            if left:
                raise NotBack(f"{MARK}: {why}; the checkpoint has not put these right (block, expert, row in RAM; layer, row, expert): {[tuple(p) for p in left[:4]]}")
        return why


class Placed(_Swap):
    """The exchange of one prompt on a partner card, in front of its first piece."""

    def __init__(self, store: Any, card: Any, fields: Callable[[int], Mapping[str, Tuple[str, int, int]]], pairs: Sequence[Pair], soon: bool = True):
        super().__init__(store, card, fields, soon)
        self._who(pairs)
        self._remember()

    def stays(self, order: Sequence[int]) -> List[bool]:
        """Of every block of the supply's order: do those who move in live here by then?"""
        return [int(b) in self._at for b in order]

    def at(self, block: int) -> Dict[int, Tuple[int, int]]:
        """{expert: (layer, row)} of those of the block who are on this card meanwhile. Comes back when everybody is."""
        self.wait()
        return self._at.get(int(block), {})

    def fill(self) -> None:
        """Those who drive nobody out."""
        some = [p for p in self.pairs if p.lives < 0]
        for a in range(0, len(some), 16):
            self._in([(here[f], at, nb) for p in some[a: a + 16] for here in (self._here(p),) for f, (at, nb) in self._ram(p).items()])

    def start(self) -> None:
        def run() -> None:
            t0 = time.perf_counter()
            try:
                if self.into is not None:
                    torch.cuda.set_device(self.store.device)
                self.fill()
                self.swap(self.swapped)
                self._are_they(self.pairs)
            except BaseException as exc:  # noqa: BLE001 -- raised where the experts are asked for
                self.failed = exc
            self.took = time.perf_counter() - t0

        self.thread = threading.Thread(target=run, name="formhp-pd-place", daemon=True)
        self.thread.start()

    def wait(self) -> None:
        if self.thread is not None:
            self.thread.join()
        if self.failed is not None:
            raise RuntimeError(f"{MARK}: the exchange failed: {type(self.failed).__name__}: {self.failed}") from self.failed

    def back(self) -> str:
        """Everybody lives where he did."""
        try:
            self.wait()
            self.swap(self.swapped)
        except Exception as exc:  # noqa: BLE001 -- who stands where is not known then: everybody is read again
            with contextlib.suppress(Exception):
                self.settle()
            return self._put_right(f"{type(exc).__name__}: {str(exc)[:200]}", self.swapped)
        return self._put_right("", self._wrong())


class Beside(_Swap):
    """The same on the card that leads the line. It computes from the first moment on, several runs of blocks in turn, so the exchange goes on beside them, on a thread: the experts of a block move in behind the second
    time it is computed and go home behind the last time; from the third time on it finds them here. Between its first turns that card waits for the others, and behind the last piece's first run there are still its last
    ones to come: so nobody waits for the exchange at either end. That is why the blocks of the order's last run stay as they are, they would go home in front of the prompt's end.

    ``want(block)`` = [(expert, his row in RAM)], ``places`` as for :func:`choose`, ``slots`` = (first, how many) of the ring that the supply leaves alone, ``know`` as for :func:`place`. The supply says the order
    (:meth:`stays`), and behind every block an event (:meth:`through`)."""

    #: so often a block has to be computed: it is brought in once more and taken home once more, for all times but the first two
    LEAST = 4

    def __init__(self, store: Any, card: Any, fields: Callable[[int], Mapping[str, Tuple[str, int, int]]], want: Callable[[int], Sequence[Tuple[int, int]]], places: Mapping[int, Sequence[Tuple[int, int]]],
                 slots: Tuple[int, int], know: Callable[[Any], None] = lambda _rows: None):
        super().__init__(store, card, fields, False)
        self.want, self.places, self.room, self.know = want, {l: list(v) for l, v in places.items()}, slots, know
        self.cv = threading.Condition()
        self.passed: Dict[Any, Any] = {}
        self.stop = False
        self.come: Dict[int, int] = {}                       # block -> the entry of the order behind which its experts move in
        self.go: Dict[int, int] = {}                         # ... and home
        self.there: Dict[int, threading.Event] = {}
        self.living: set = set()                             # (the blocks whose experts live here now)
        self.wrong: Optional[List[Pair]] = None
        self._who(())

    def _slots(self) -> Tuple[int, int]:
        return self.room

    # -- said by the supply
    def stays(self, order: Sequence[int]) -> List[bool]:
        if self.thread is not None:                          # (a second order would find rows in RAM in which others live now)
            raise RuntimeError(f"{MARK}: one order a prompt")
        when: Dict[int, List[int]] = {}
        for i, b in enumerate(order):
            when.setdefault(int(b), []).append(i)
        end = max([i for i in range(1, len(order)) if order[i] <= order[i - 1]], default=0)                            # (the last run begins here)
        want, left = {}, sum(len(v) for v in self.places.values())
        for b in sorted((b for b, w in when.items() if len(w) >= self.LEAST and w[-1] < end), key=lambda b: when[b][-1]):
            some = list(self.want(b))[:left]
            if some:
                want[b], left = some, left - len(some)
        self._who(choose(want, self.places))
        for b in self._at:
            self.come[b], self.go[b], self.there[b] = when[b][1], when[b][-1], threading.Event()
        if not self.pairs:
            return [False] * len(order)
        for l in sorted({p.layer for p in self.pairs}):
            self.know(self.store.own(l))
        self.thread = threading.Thread(target=self._run, name="formhp-pd-place", daemon=True)
        self.thread.start()
        gb = sum(self.store.bytes) / 1e9
        logger.info("%s card %d: %d experts of blocks %s that lie in RAM live here from their third piece on, in the rows of experts of layers %s: %.1f GB each way, beside the pieces", MARK, self.store.me, len(self.pairs),
                    sorted(self._at), sorted({p.layer for p in self.pairs}), len(self.pairs) * gb)
        return [int(b) in self._at and i >= when[int(b)][2] for i, b in enumerate(order)]

    def at(self, block: int) -> Dict[int, Tuple[int, int]]:
        return self._at.get(int(block), {})

    def ready(self, block: int) -> None:
        """In front of a compute that finds them here."""
        there = self.there.get(int(block))
        if there is not None:
            there.wait()
            if self.failed is not None:
                raise RuntimeError(f"{MARK}: the exchange failed: {type(self.failed).__name__}: {self.failed}") from self.failed

    def through(self, entry: Optional[int], ev: Any) -> None:
        """What has been launched for the order's ``entry`` is through behind ``ev``; None = the prompt is over or off, and nothing more is launched."""
        with self.cv:
            self.passed[entry] = ev
            self.stop = self.stop or entry is None
            self.cv.notify_all()

    # -- the thread
    def _behind(self, entry: int) -> bool:
        """-> has the card computed the entry? False = it never will."""
        with self.cv:
            while entry not in self.passed and not self.stop:
                self.cv.wait(0.5)
            known, ev = entry in self.passed, self.passed.get(entry, self.passed.get(None))
        while ev is not None and not ev.query():
            time.sleep(2e-4)
        return known

    def _run(self) -> None:
        try:
            if self.into is not None:
                torch.cuda.set_device(self.store.device)
            with torch.cuda.stream(self.out) if self.out is not None else contextlib.nullcontext():
                self._remember()
            t0, of = time.perf_counter(), {b: [p for p in self.pairs if p.block == b] for b in self._at}
            for b in sorted(of, key=self.come.__getitem__):
                if not self._behind(self.come[b]):
                    break
                self.living.add(b)
                self.swap(of[b])
                self._are_they(of[b])
                self.there[b].set()
            self.took = time.perf_counter() - t0
            for b in sorted(self.living, key=self.go.__getitem__):
                self._behind(self.go[b])
                self.swap(of[b])
                self.living.discard(b)
            with torch.cuda.stream(self.out) if self.out is not None else contextlib.nullcontext():
                self.wrong = self._wrong()
        except BaseException as exc:  # noqa: BLE001 -- raised where the experts are asked for
            self.failed = exc
        finally:
            for ev in self.there.values():
                ev.set()

    def back(self) -> str:
        if self.thread is None:
            return ""
        with self.cv:
            self.stop = True
            self.cv.notify_all()
        self.thread.join()
        if self.sums is None:
            return ""
        if self.failed is not None or self.living or self.wrong is None:
            why = f"{type(self.failed).__name__}: {str(self.failed)[:200]}" if self.failed is not None else "the exchange broke off"
            with contextlib.suppress(Exception):
                self.settle()
            return self._put_right(why, self.swapped)
        return self._put_right("", self.wrong)


class Leader(NamedTuple):
    """What the exchange has to know of the card that leads the line (:class:`_Swap`: ``card``)."""
    layers: Mapping[int, Any]
    device: Any
    checkpoint: str
    alone: Callable[[], Any] = contextlib.nullcontext

    @property
    def home(self) -> Any:
        """Reads experts from the checkpoint: made when somebody has to be put right."""
        from flliper.srt import formhp_pd_room as R

        got = _HOMES.get(self.checkpoint)
        if got is None:
            got = _HOMES[self.checkpoint] = R.Home(R.Checkpoint(self.checkpoint), self.device)
        return got


_HOMES: Dict[str, Any] = {}


def layer_of(l: int, rows: Any, n: int) -> Any:
    """``formhp_pd_room.Layer`` of an arena given as tensors (``formhp_pd_form.arena``), its first ``n`` rows: a card whose fields lie apart, each in memory of its own."""
    from flliper.srt.formhp_pd_form import row
    from flliper.srt.formhp_pd_room import Layer

    out = {}
    for f in row():
        t = getattr(rows, f)
        per = int(t[0].numel()) * int(t.element_size())
        if int(t.stride(0)) * int(t.element_size()) != per or not t[0].is_contiguous():
            raise RuntimeError(f"{MARK}: layer {l} field {f}: its rows are no runs of bytes")
        out[f] = int(t.data_ptr()), per, int(n)
    return Layer(int(l), 0, 0, out)


def _mend(placed: _Swap, pairs: Sequence[Pair]) -> None:
    """Both experts of these pairs out of the checkpoint: the one of RAM over his partner's row on the card (it is read again behind him)."""
    card = placed.card
    card.home.source.want(sorted({p.block for p in pairs} | {p.layer for p in pairs}))
    for a in range(0, len(pairs), 64):
        some, failed = pairs[a: a + 64], []
        failed += card.home.bring([(card.layers[p.layer]._replace(layer=p.block), p.slot, p.expert) for p in some])[1]
        placed._go(placed.out, None, [(at, here[f], nb) for p in some for here in (placed._here(p),) for f, (at, nb) in placed._ram(p).items()])
        placed.settle()
        failed += card.home.bring([(card.layers[p.layer], p.slot, p.lives) for p in some])[1]
        if failed:
            raise NotBack(f"{MARK}: {len(failed)} experts cannot be read from the checkpoint: {failed[0][1]}")


def in_ram(store: Any, block: int) -> List[Tuple[int, int]]:
    """[(expert, his row)] of the experts of the block that lie in RAM, in rows this card copies by itself."""
    from flliper.srt.formhp_placement import TIER_CPU

    (tier, _slot, row), here = store.depot.tables, store.here()[int(block)]
    return [(e, int(row[block, e])) for e in range(tier.shape[1]) if int(tier[block, e]) == TIER_CPU and here[row[block, e]]]


def place(store: Any, room: Any, blocks: Sequence[int], pieces: int, fields: Callable[[int], Mapping[str, Tuple[str, int, int]]], know: Callable[[Any], None] = lambda _block: None,
          soon: bool = True) -> Optional[Placed]:
    """In front of a prompt of ``pieces`` pieces, once the room and the ring in it stand: the exchange begins. ``know(rows)`` is told every arena the kernel will be given beside the card's own blocks'. None = nobody
    moves."""
    least = from_pieces()
    if not least or pieces < least:
        return None
    t0, layers = time.perf_counter(), room.card.layers
    want, like = {int(b): in_ram(store, b) for b in blocks}, {f: per for f, (_o, per, _n) in layers[int(blocks[0])].fields.items()}
    pairs = choose(want, {l: some for l, some in places_of(room, int(store.depot.blocks)).items() if {f: per for f, (_o, per, _n) in layers[l].fields.items()} == like})
    if not pairs:
        logger.info("%s card %d: nobody moves (%d experts of blocks %s in RAM, no row for them)", MARK, store.me, sum(map(len, want.values())), list(blocks))
        return None
    placed = Placed(store, room.card, fields, pairs, soon)
    for l in sorted({p.layer for p in pairs}):
        know(store.own(l))
    placed.start()
    n, gb = len(placed.swapped), sum(store.bytes) / 1e9
    logger.info("%s card %d: %d of the %d experts of blocks %s that lie in RAM live here for this prompt, %d of them in the rows of experts of layers %s, %d in empty ones: %.1f GB come, %.1f GB go; made out in %.0f ms",
                MARK, store.me, len(pairs), sum(map(len, want.values())), list(blocks), n, sorted({p.layer for p in placed.swapped}), len(pairs) - n, len(pairs) * gb, n * gb, 1e3 * (time.perf_counter() - t0))
    return placed


def beside(store: Any, supply: Any, tables: Sequence[Any], pieces: int, checkpoint: str, know: Callable[[Any], None], fixed: Callable[[int], int]) -> Optional[Beside]:
    """HOST, in front of ``supply.begin`` for a prompt of ``pieces`` pieces, with the ring open and ``supply.turns`` set: one turn of the ring is taken for the exchange. ``tables`` = the host's own, of all layers;
    ``fixed(layer)`` = the rows of an arena that are its own for good (a prompt may take the others back). None = nobody moves."""
    from flliper.srt.formhp_placement import TIER_HOST

    least = from_pieces()
    if not least or pieces < max(least, Beside.LEAST) or supply.turns < 4:
        return None
    tier, slot = (np.asarray(t.cpu() if isinstance(t, torch.Tensor) else t) for t in tables[:2])
    layers, places, of = {}, {}, lambda a: {f: per for f, (_o, per, _n) in a.fields.items()}
    for l in range(int(store.depot.blocks), len(tier)):
        a = layer_of(l, store.own(l), fixed(l))
        if of(a) == of(layer_of(0, store.own(0), 1)):
            layers[l], places[l] = a, [(int(slot[l, e]), int(e)) for e in np.flatnonzero(tier[l] == TIER_HOST) if 0 <= slot[l, e] < a.rows]
    if not any(places.values()):
        return None
    supply.turns -= 1
    return Beside(store, Leader(layers, store.device, checkpoint), store.fields, lambda b: in_ram(store, b), places, (supply.turns * supply.wave, supply.wave), know)


def put_back(placed: Optional[_Swap]) -> None:
    """Behind the card's last piece, or whatever has become of the prompt: nobody writes into the ring any more, and the ring still stands. Raises :class:`NotBack`."""
    if placed is None:
        return
    t0 = time.perf_counter()
    why = placed.back()
    if placed.pairs:
        logger.log(logging.WARNING if why else logging.INFO, "%s card %d: %d experts live where they did again, in %.0f ms%s (the way out had taken %.0f ms)", MARK, placed.store.me, 2 * len(placed.swapped),
                   1e3 * (time.perf_counter() - t0), f", read from the checkpoint: {why}" if why else ", all sums as before", 1e3 * placed.took)
