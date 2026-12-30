# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the experts of a stage on ANY card (``formhp_pd_supply.Store``): every card of the pipeline computes whole blocks, and has all of a block's experts come once a piece.

What the host's card has had since it reads long prompts in wide pieces (``formhp_pd_home``) every card has here: its own experts where they stand, the others in a ring, in the order the blocks will ask for them.
Where a card gets an expert from, best way first:

  its own arena     read in place; also whoever has come out of RAM for the length of the prompt (``formhp_pd_place``)
  RAM               the shared cold file, one copy a run of bytes. A card's process has to have the rows page-locked for that: a V100's has not (``FLLIPER_FORMHP_COLD_PIN_V100=0``: 86 GiB of them cost each process a
                    good GiB of the driver's page lists), its copies went through a 16-MiB buffer at 1.4 GB/s. A stage needs the rows of ITS blocks only: :func:`pin_blocks` has those registered, 2.3 GiB and
                    27 MiB of page lists a block of DeepSeek-V4.1, once, 0.4 s; the card reads them at its link's rate from then on
  another card      that this one can read (``formhp_card_paths``): over the switch, the RAM's link does not see it
  a card that       (the 5090, whose arena is not mapped anywhere; a V100 the boot found no way into) SENDS: whoever wants an expert of it writes the question into :class:`Depot` (block, row, and the place he wants it
  nobody reads      in), a thread of the card that has it (:class:`Giver`) copies the row there and answers. The place is
                      RINGED   the expert's slot in the asker's ring: a partner card's ring is a region of its room (``formhp_pd_room``), so a part of its arena, and the sender has a way into that
                      PLACED   between the host's card and a V100, neither of which has the other's arena mapped: a place in the V100's landing area (``layers/moe/formhp_card_station``), which both reach, whoever asks.
                               The one that has the expert writes him there, the asker's own engine copies him into its ring
                      LANDED   where there is none of these, a place in the asker's own page-locked memory, over the host's RAM. FORMHP-WAY says that as an error

What comes from card to card comes first (``formhp_pd_supply.FIRST``).

ONE BOOK FOR ALL. The tables of a partner's process are changed by the host's records at the partner's own time. For a prompt all cards go by one copy: the host writes its tables into the depot when the line is opened
(:meth:`Depot.open`), the stores read them there, and nobody moves an expert until the line is closed (:meth:`Depot.shut`).

WHO LOADS WHEN (:class:`Link`). Five cards stand behind one uplink. Alone a fast card has 22 to 27 GB/s of it, all at once share 14 to 19 (measured on prompt passes, FORMHP-LINK-TURN and FORMHP-PFLINE). So the
fast ones take turns with what comes out of RAM, a wave each: first the card whose compute stands still for want of experts, then who has asked longest, last what is not needed yet (the experts that move in for a prompt,
``formhp_pd_place``, on the cards its first piece reaches late). What comes from card to card needs no turn, and a turn is asked for when the slots are free and the wave can go. A V100 takes none for what it needs now:
its link is half as fast, it wants a tenth of the bytes, and beside a fast card it uses what that one leaves. Being wrong costs a wave's time, no answer: a card that says nothing for some ms counts as not there, nobody
waits longer than :data:`MOST_S`.

An expert that came is a copy in a ring: a prompt may end anywhere."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import mmap
import os
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt import formhp_pd_form as form
from flliper.srt.formhp_pd_home import Area, Held, HomeStore, Landing, Sent
from flliper.srt.formhp_pd_supply import CARD, KEPT, OWN, PUSH, RAM, Coming, Source

logger = logging.getLogger(__name__)
MARK = "FORMHP-PD"
#: the kinds of copies (``formhp_pd_home.KINDS``) in the words of the log
WAYS = {"card": "read from other cards", "area": "through a V100's landing area", "RAM": "out of RAM", "landed": "through the landing memory"}
#: questions of one card to another that may be open at a time (a wave has no more experts), s a card has to answer one, s a giver sleeps when nobody asks: while a line is open, and else
ASKS, ANSWER_S, NAP_S, IDLE_S = 64, 5.0, 5e-5, 0.02
#: how a question names its place (SUMMED: it asks for the row's :func:`digest`); the pieces a ring may lie in (it runs over the borders of the arena's layers)
LANDED, RINGED, SUMMED, PLACED = 0, 1, 2, 3
#: .. in the words of the log
WHERE = {LANDED: "page-locked memory", RINGED: "another card's ring", PLACED: "a V100's landing area"}
PIECES = 64
_RING = 2 + 3 * PIECES
#: a card that said nothing for so long has no word on the link, neither who waits for it nor who has it; the longest anybody waits; how often it is looked at
ALIVE_S, HELD_S, MOST_S, LOOK_S = 0.008, 0.1, 0.25, 5e-5
PENDING, DONE, FAIL = 0, 1, 2
#: how much a card wants the link: its compute stands still, as ever, it is not needed yet
DRY, NOW, LATER = 0, 1, 2
#: the depot's head: how large it is, how often the tables were written, the prompt whose line is open (0 = none)
MAGIC, CARDS, BLOCKS, EXPERTS, GENERATION, OPEN, HEAD = 0, 1, 2, 3, 4, 5, 16
_MAGIC = 0x5044_4445_504F_54


class OtherBytes(RuntimeError):
    """An expert's bytes are not those of his row. ``again`` = the next prompt may be tried (``formhp_pd_stage.passes``): they were right at a second look."""

    def __init__(self, why: str, again: bool = False):
        super().__init__(why)
        self.again = again


def depot_path(lanes_path: str) -> str:
    return str(lanes_path) + "-pd-depot"


def landing_of(lanes_path: str, card: int) -> str:
    """The file of card ``card``'s landing memory (the host's: the one ``formhp_pd_home`` has)."""
    from flliper.srt.layers.moe.formhp_landing import landing_path

    return landing_path(lanes_path) + (f"-{int(card)}" if int(card) else "")


class Depot:
    """The words all cards' stores share: the tables of the prompt, the questions of every card to every other one, who has the link. ``a`` = its memory (int64), mapped by every process.

    A question has one writer, its asker, and an answer one, the card asked; the lane's bell is rung behind the question and an answer names its number, so nobody reads half of one."""

    def __init__(self, a: np.ndarray, dims: Optional[Tuple[int, int, int]] = None, keep: Any = None):
        self.a, self.keep, self.head = a, keep, a[:HEAD]
        if dims is not None:
            a[:] = 0
            self.head[CARDS: CARDS + 3] = dims
            self.head[MAGIC] = _MAGIC
        if int(self.head[MAGIC]) != _MAGIC:
            raise RuntimeError(f"{MARK}: this is no depot of the cards' stores")
        self.cards, self.blocks, self.experts = (int(v) for v in self.head[CARDS: CARDS + 3])
        c, at = self.cards, HEAD
        n = -(-3 * self.blocks * self.experts // 2)
        self.tables = a[at: at + n].view(np.int32)[: 3 * self.blocks * self.experts].reshape(3, self.blocks, self.experts)      # tier, slot, row
        at += n
        #: [owner, asker, place in the lane] -> (number, block, row there, expert, place, how that is meant, the sum that was asked for or, for an expert,
        #: when he was asked for, when it was answered (``time.monotonic_ns``: one clock for all processes))
        self.asks = a[at: at + 8 * c * c * ASKS].reshape(c, c, ASKS, 8)
        at += self.asks.size
        self.answers = a[at: at + c * c * ASKS].reshape(c, c, ASKS)                                                             # number * 4 + state
        at += self.answers.size
        #: since when somebody wants the link (ns, 0 = he does not), whether he has it, when he last said so, how much he wants it: every card's supply, and behind them every card's exchange (``formhp_pd_place``)
        self.link = a[at: at + 8 * c].reshape(4, 2 * c)
        at += 8 * c
        #: of every card's ring: its slots, the pieces it lies in, and (layer, offset in its arena, bytes) of each: where others write into it (0 slots = they cannot)
        self.rings = a[at: at + c * _RING].reshape(c, _RING)
        at += self.rings.size
        #: may the first card write into the second one's arena; [owner, asker] -> the number of the lane's last question
        self.writes = a[at: at + c * c].reshape(c, c)
        self.bell = a[at + c * c: at + 2 * c * c].reshape(c, c)
        #: the process that answers for a card, and when it began
        self.who = a[at + 2 * c * c: at + 2 * c * c + 2 * c].reshape(2, c)

    @staticmethod
    def words(cards: int, blocks: int, experts: int) -> int:
        return HEAD + -(-3 * blocks * experts // 2) + 9 * cards * cards * ASKS + 8 * cards + cards * _RING + 2 * cards * cards + 2 * cards

    @classmethod
    def create(cls, path: Optional[str], cards: int, blocks: int, experts: int) -> "Depot":
        """By the host. ``path`` None = in this process alone (tests)."""
        n = cls.words(cards, blocks, experts)
        if not path:
            return cls(np.zeros(n, np.int64), (cards, blocks, experts))
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        mm = _map(path, 8 * n, True)
        return cls(np.frombuffer(mm, np.int64), (cards, blocks, experts), mm)

    @classmethod
    def attach(cls, path: str) -> "Depot":
        mm = _map(path, os.path.getsize(path), False)
        return cls(np.frombuffer(mm, np.int64), None, mm)

    # -- the tables
    def publish(self, tables: Sequence[Any]) -> int:
        """HOST, with nobody computing: (tier, slot, row) [blocks, experts] as they stand now. -> the generation the stages are told."""
        for to, t in zip(self.tables, tables):
            to[:] = np.asarray(t.cpu() if isinstance(t, torch.Tensor) else t)[: self.blocks]
        self.head[GENERATION] += 1
        return int(self.head[GENERATION])

    def open(self, prompt: int, tables: Sequence[Any]) -> int:
        """HOST, before any card opens its stage: the line of prompt number ``prompt`` (from 1 on). -> the generation of the tables."""
        n = self.publish(tables)
        self.head[OPEN] = int(prompt)
        return n

    def shut(self) -> None:
        """HOST, when every card is through or has given up: nobody asks any more, the givers sleep."""
        self.head[OPEN] = 0

    # -- the rings
    def lies(self, card: int, slots: int, pieces: Sequence[Tuple[int, int, int]]) -> None:
        r = self.rings[card]
        r[2: 2 + 3 * len(pieces)] = np.asarray(pieces, np.int64).reshape(-1)
        r[1] = len(pieces)
        r[0] = slots if pieces else 0

    def ring(self, card: int) -> Tuple[int, List[Tuple[int, int, int]]]:
        n, k, *rest = self.rings[card].tolist()
        return n, [tuple(rest[3 * i: 3 * i + 3]) for i in range(k)]

    def there(self, card: int) -> bool:
        """Does the process that answers for the card live? (One that is gone takes its copies with it.)"""
        from flliper.srt.formhp_pd_stage import born

        pid, since = self.who[:, card].tolist()
        return not pid or born(pid) == since

    # -- questions
    def ask(self, owner: int, asker: int, number: int, block: int, row: int, expert: int, place: int, way: int = LANDED) -> None:
        self.asks[owner, asker, number % ASKS, :7] = number, block, row, expert, place, way, 0 if way == SUMMED else time.monotonic_ns()
        self.bell[owner, asker] = number

    def said(self, owner: int, asker: int, number: int) -> int:
        a = int(self.answers[owner, asker, number % ASKS])
        return a & 3 if a >> 2 == number else PENDING

    def last(self, owner: int, asker: int) -> int:
        """The number of the last question of this lane (a store that is opened anew goes on behind it)."""
        return int(self.bell[owner, asker])


def _map(path: str, nbytes: int, create: bool) -> mmap.mmap:
    fd = os.open(path, os.O_RDWR | (os.O_CREAT | os.O_EXCL if create else 0), 0o600)
    try:
        if create:
            os.ftruncate(fd, nbytes)
        return mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    finally:
        os.close(fd)


def digest(runs: Sequence[torch.Tensor]) -> int:
    """One number over all bytes of these runs (uint8). No copy of them is made."""
    total = 0
    for t in runs:
        n = int(t.numel()) // 8
        w = t[: 8 * n].view(torch.int64) if int(t.storage_offset()) % 8 == 0 else t[: 8 * n].clone().view(torch.int64)
        whole = n // 1024 * 1024
        parts = torch.cat([w[:whole].view(-1, 1024).sum(1), w[whole:].sum().view(1), t[8 * n:].sum(dtype=torch.int64).view(1)])
        total = (31 * total + int((parts * (2 * torch.arange(int(parts.numel()), dtype=torch.int64, device=t.device) + 1)).sum())) % (1 << 62)
    return total


def lies_in(arenas: Mapping[int, Tuple[int, int]], ptr: int, nbytes: int) -> List[Tuple[int, int, int]]:
    """[(layer, offset in its arena, bytes)] of a stretch of this card's memory. ``arenas`` = {layer: (address, bytes)}; [] = not all of it lies in them, no other card has a way there."""
    end = ptr + nbytes
    out = [(l, max(ptr, a) - a, min(end, a + n) - max(ptr, a)) for l, (a, n) in sorted(arenas.items(), key=lambda kv: kv[1][0]) if a < end and ptr < a + n]
    return out if sum(n for _l, _o, n in out) == nbytes and len(out) <= PIECES else []


def stretch(pieces: Sequence[Tuple[int, int]], at: int, n: int) -> List[Tuple[int, int]]:
    """[(address, bytes)] of the bytes ``at`` .. ``at + n`` of a ring that lies in ``pieces`` = [(address, bytes)]."""
    out = []
    for p, size in pieces:
        if n and at < size:
            k = min(size - at, n)
            out.append((p + at, k))
            at, n = at + k, n - k
        at = max(0, at - size)
    if n:
        raise RuntimeError(f"{MARK}: a slot outside its ring of {sum(b for _p, b in pieces)} bytes")
    return out


def shares(places: int) -> Tuple[range, range]:
    """Of a V100's landing area while a line runs: the places through which the host's card gets what the V100 has, and those through which the V100 gets what the host's card has. The host's card asks for twenty times as
    many (DeepSeek-V4.1, a piece of 33 654 tokens: 640 of both V100s, each of them 27 of the 5090)."""
    v100 = places // 4 or int(places > 1)
    return range(places - v100), range(places - v100, places)


def written(depot: Depot, card: int, place: int) -> bool:
    """May somebody still write into this place of the landing area of ``card``, a V100? The host's card and that one use it for a line, and a question stands until it is answered."""
    for owner, asker in ((0, card), (card, 0)):
        q = depot.asks[owner, asker]
        if ((q[:, 0] > 0) & (q[:, 5] == PLACED) & (q[:, 4] == place) & (depot.answers[owner, asker] >> 2 != q[:, 0])).any() and depot.there(owner):
            return True
    return False


class Post:
    """This card's way into other cards' rings: a row of its own goes there as a row of the cold file is made. ``base(card, layer)`` = where this card has the beginning of that card's arena of the layer,
    ``fields(block)`` = {field: ("gu" | "down", offset, bytes)}, ``behind`` = the address of a word of this card."""

    def __init__(self, depot: Depot, base: Callable[[int, int], int], blocks_of: Callable[[int], Any], fields: Callable[[int], Mapping[str, Tuple[str, int, int]]], bytes: Tuple[int, int],
                 copy: Callable[[int, int, int], None], behind: int):
        self.depot, self.base, self.blocks_of, self.fields, self.bytes, self.copy, self.behind = depot, base, blocks_of, fields, bytes, copy, int(behind)

    def write(self, block: int, row: int, asker: int, slot: int) -> None:
        """On the current stream. A ring has all gate / up parts in front of the down parts. Behind the last byte one word is read back over the same way: a read passes no write, so the expert is there when the stream
        is through."""
        slots, pieces = self.depot.ring(asker)
        if not 0 <= slot < slots:
            raise RuntimeError(f"{MARK}: slot {slot} of card {asker}'s ring, which has {slots}")
        there, own, last, (ng, nd) = [(self.base(asker, l) + at, n) for l, at, n in pieces], self.blocks_of(block), 0, self.bytes
        begin = {"gu": slot * ng, "down": slots * ng + slot * nd}
        for f, (part, at, nb) in self.fields(block).items():
            t = getattr(own, f)[row]
            if int(t.numel()) * int(t.element_size()) != nb or not t.is_contiguous():
                raise RuntimeError(f"{MARK}: block {block} row {row} field {f}: {int(t.numel()) * int(t.element_size())} bytes here, {nb} in a row")
            frm = int(t.data_ptr())
            for to, n in stretch(there, begin[part] + at, nb):
                self.copy(to, frm, n)
                frm, last = frm + n, to
        self.copy(self.behind, last, 4)


class Giver:
    """A card's answers. ``send(block, row, asker, place, way)`` begins to copy its row ``row`` of ``block`` into the asker's place -> an event (None = it is there). On a thread of its own from the first line of the
    process on (:meth:`start`); while no line is open it looks fifty times a second. No card's stage waits for its own compute to answer another one. ``sum(block, row)`` = the row's :func:`digest`; ``settle()`` comes back
    when every copy ``send`` has begun is through."""

    def __init__(self, depot: Depot, me: int, send: Callable[[int, int, int, int, int], Any], enter: Callable[[], None] = lambda: None, sum: Optional[Callable[[int, int], int]] = None,
                 settle: Callable[[], None] = lambda: None):
        self.depot, self.me, self.send, self.enter, self.sum, self.settle = depot, int(me), send, enter, sum, settle
        self.next = np.ones(depot.cards, np.int64)
        self.under_way: List[Tuple[Any, int, int, int, int]] = []
        #: {way: [experts, ns until their questions were seen, until the copies were with the card, until those were through]} since :meth:`told`
        self.took: Dict[int, List[int]] = {}
        self.gave = self.failed = 0
        self.thread: Optional[threading.Thread] = None
        self.over = False

    def look(self) -> bool:
        """One look at every lane. -> is something under way."""
        d, me = self.depot, self.me
        for asker in np.flatnonzero(d.bell[me] >= self.next).tolist():
            for n in range(int(self.next[asker]), int(d.bell[me, asker]) + 1):
                seen, (number, block, row, expert, place, way) = time.monotonic_ns(), d.asks[me, asker, n % ASKS, :6].tolist()
                self.next[asker] = n + 1
                try:
                    if number != n:
                        raise RuntimeError(f"question {number} stands where question {n} should")
                    if way == SUMMED:
                        d.asks[me, asker, n % ASKS, 6] = self.sum(block, row)
                    self.under_way.append((self.send(block, row, asker, place, way) if way != SUMMED else None, asker, n, seen, time.monotonic_ns()))
                except Exception as exc:  # noqa: BLE001 -- the asker is told, and says it in its piece
                    self.failed += 1
                    if self.failed <= 3:
                        logger.warning("%s card %d cannot send block %d expert %d (row %d) to card %d: %s: %s", MARK, me, block, expert, row, asker, type(exc).__name__, str(exc)[:200])
                    try:                                     # (behind the answer the place is somebody else's: what had begun before it failed is through by then)
                        self.settle()
                    except Exception as lost:  # noqa: BLE001 -- the question stays open: the asker gives the piece up, and keeps the place from everybody
                        logger.error("%s card %d cannot tell whether bytes are still on their way to card %d: %s: %s -- that place is nobody's from here on", MARK, me, asker, type(lost).__name__, str(lost)[:200])
                        continue
                    d.answers[me, asker, n % ASKS] = 4 * n + FAIL
        left = []
        for one in self.under_way:
            ev, asker, n, seen, with_card = one
            if ev is None or ev.query():
                now, (way, asked) = time.monotonic_ns(), d.asks[me, asker, n % ASKS, 5: 7].tolist()
                if way != SUMMED:
                    self.gave += 1
                    self.took[way] = [a + b for a, b in zip(self.took.get(way, (0, 0, 0, 0)), (1, seen - asked, with_card - seen, now - with_card))]
                d.asks[me, asker, n % ASKS, 7] = now
                d.answers[me, asker, n % ASKS] = 4 * n + DONE
            else:
                left.append(one)
        self.under_way = left
        return bool(left)

    def told(self) -> str:
        """What an expert somebody asked for took since this was asked last, on average, by where he was laid: for the STORE line. ("" = nobody asked.) Long until a question is seen: this thread does not get to run. Long
        until the copy is through: the card has other work in front of it."""
        took, self.took = self.took, {}
        return "".join(f"; {n} of them into {WHERE.get(way, way)}, each {seen / n / 1e6:.2f} ms until the question was seen, {begun / n / 1e6:.2f} until the copy was with the card, {through / n / 1e6:.2f} until it was through"
                       for way, (n, seen, begun, through) in sorted(took.items()))

    def _run(self) -> None:
        self.enter()
        while not self.over:
            busy = self.look()
            time.sleep(NAP_S if busy or self.depot.head[OPEN] else IDLE_S)
        for ev, asker, n, *_when in self.under_way:          # (what has begun ends: the place is the asker's)
            if ev is not None:
                ev.synchronize()
            self.depot.answers[self.me, asker, n % ASKS] = 4 * n + DONE
        self.under_way = []

    def start(self) -> None:
        if self.thread is None:
            self.next = (self.depot.answers[self.me].max(axis=1) >> 2) + 1                    # (what was asked meanwhile is answered: a place is kept from its owner until then)
            from flliper.srt.formhp_pd_stage import born

            self.depot.who[:, self.me] = os.getpid(), born(os.getpid())
            self.over = False
            self.thread = threading.Thread(target=self._run, name="formhp-pd-giver", daemon=True)
            self.thread.start()

    def stop(self) -> None:
        t, self.thread, self.over = self.thread, None, True
        if t is not None:
            t.join()


class Link:
    """Whose turn it is on the RAM's uplink. :meth:`take` in front of a wave (the loader's thread waits here), :meth:`give` behind its launch: the turn ends when ``over()`` says so, asked by a small thread."""

    def __init__(self, depot: Depot, me: int, fast: bool, urgent: Callable[[], bool] = lambda: False, clock: Callable[[], int] = time.monotonic_ns):
        self.want, self.has, self.word, self.how = depot.link
        self.me, self.fast, self.urgent, self.clock = int(me), bool(fast), urgent, clock
        self.cv = threading.Condition()
        self.held: Optional[Callable[[], bool]] = None
        self.thread: Optional[threading.Thread] = None
        self.took = False
        self.waves, self.wait_ms = 0, 0.0

    def _first(self, now: int) -> bool:
        mine = (int(self.how[self.me]), int(self.want[self.me]), self.me)
        for j in range(len(self.want)):
            if j == self.me or now - int(self.word[j]) > (HELD_S if self.has[j] else ALIVE_S) * 1e9:
                continue
            w = int(self.want[j])
            if self.has[j] or w and (int(self.how[j]), w, j) < mine:
                return False
        return True

    def take(self, later: bool = False) -> None:
        """``later`` = what is not needed yet: behind everybody else, and for that a V100 takes turns too."""
        self.took = self.fast or later
        if not self.took:
            return
        i, how = self.me, lambda: DRY if self.urgent() and not later else LATER if later else NOW
        self.word[i], self.how[i] = self.clock(), how()
        self.want[i] = self.clock()                          # (said while this card's wave before is still on the link: who waits behind it sees that it goes on)
        with self.cv:
            while self.held is not None:
                self.cv.wait(0.05)
        t0 = self.clock()
        while True:
            now = self.clock()
            self.word[i], self.how[i] = now, how()
            if now - t0 > MOST_S * 1e9 or self._first(now):
                break
            time.sleep(LOOK_S)
        self.has[i], self.want[i] = 1, 0
        self.waves += 1
        self.wait_ms += (self.clock() - t0) / 1e6

    def give(self, over: Optional[Callable[[], bool]] = None) -> None:
        if not self.took:
            return
        if over is None or over():
            self.has[self.me] = 0
            return
        with self.cv:
            self.held = over
            if self.thread is None:
                self.thread = threading.Thread(target=self._watch, name="formhp-pd-link", daemon=True)
                self.thread.start()
            self.cv.notify_all()

    def _watch(self) -> None:
        while True:
            with self.cv:
                while self.held is None:
                    self.cv.wait()
                over, t0 = self.held, self.clock()
            while not over() and self.clock() - t0 < 2e9:
                self.word[self.me] = self.clock()
                time.sleep(LOOK_S)
            with self.cv:
                self.has[self.me], self.held = 0, None
                self.cv.notify_all()


class StageStore(HomeStore):
    """:class:`HomeStore` for card ``me`` of the depot (0 = the host's, 1 + s = the partner card of seat s): by the depot's tables, what it cannot read is asked for. ``here()`` -> bool [blocks, rows], the rows of the
    cold file this process has page-locked; ``arenas`` = {layer: (address, bytes)} of this card's own arenas, as far as others have them mapped."""

    def __init__(self, me: int, depot: Depot, *, here: Callable[[], Any], link: Optional[Link] = None, arenas: Optional[Mapping[int, Tuple[int, int]]] = None, **how: Any):
        super().__init__(tier_map=None, board=None, **how)
        self.me, self.depot, self.here, self.link, self.arenas = int(me), depot, here, link, dict(arenas or {})
        self.side_link = None if link is None else Link(depot, depot.cards + self.me, link.fast)              # (an exchange runs beside the loader)
        self.asked = [depot.last(o, self.me) for o in range(depot.cards)]
        #: of every card the last question whose place in the lane has been given to a later one, who of those was refused, and the sums that were answered there: whoever stays for a prompt is asked for long before
        #: somebody computes with him, and more of them are than a lane has places
        self.past, self.refused, self.answered = list(self.asked), set(), {}
        self.asking = threading.RLock()                      # (the loader asks for experts, and the thread that computes for a sum once more)
        #: ``clear(end, over)``: comes back once nobody else's bytes stand in the ring's slots below ``end`` any more, or ``over()`` says that nobody asks; None = nobody's do (:meth:`open_ring`)
        self.clear: Optional[Callable[[int, Callable[[], bool]], None]] = None
        #: the cards that write into this one's ring; behind what the slots of the wave in hand are free
        self.into: frozenset = frozenset()
        self._after: Any = None
        self._told: set = set()
        #: HOST: the places of the V100s' landing areas, the line's from the opening of the ring to its closing
        self.held: List[Held] = []
        #: whoever lives here for this prompt (``formhp_pd_place.Placed``)
        self.moved: Any = None
        #: {field: ("gu" | "down", offset, bytes)} of a block's rows in RAM and in the ring; the cards whose way into the ring has been looked at, for the tables of which generation
        self.fields: Optional[Callable[[int], Mapping[str, Tuple[str, int, int]]]] = None
        self._proved: Tuple[int, Dict[int, bool]] = (-1, {})
        #: what others may still write into the ring, and who; of the wave that is brought now
        self._writing: List[Tuple[Sent, int]] = []
        self._now: List[Sent] = []
        self._prove: List[Tuple[Coming, int]] = []
        #: the cards whose first expert has been compared since the ring was opened, and was right
        self.compared: set = set()
        self._asked_ns: Dict[int, Tuple[int, List[int]]] = {}
        #: of the piece's experts those (``id``: the same one may come several times) who were sent into a place on their way that had been asked for somebody else before
        self._new: set = set()
        self.clock.update({"written by others": 0, "slots ms": 0.0})
        #: {card: [experts it has written into the ring, ms from the question for a wave's first one to the answer for its last]}; what the supply counts (``Supply.total``); all figures when the ring was opened
        self.by: Dict[int, List[float]] = {}
        self.total: Dict[str, float] = {}
        self._since: Tuple[Dict[str, float], Tuple[Any, Dict[str, float]], float] = ({}, (None, {}), 0.0)
        self.came_before: Tuple[Mapping[int, Sequence[float]], Sequence[float]] = ({}, (0.0, 0.0))                   # (:meth:`HomeStore.rates`)
        self.stood: Callable[[], Tuple[float, Dict[str, float]]] = lambda: (0.0, {})                 # (the supply's ``formhp_pd_supply.held_up``)

    # -- where
    def _in_place(self) -> Any:
        if self._here is None:
            self._here = self.here()
        return self._here

    def card_of(self, tier: int) -> int:
        """The depot's number of the card whose tier this is."""
        if tier == self.HOST:
            return 0
        seat = self.seat(tier)
        if seat is None or seat + 1 >= self.depot.cards:
            raise RuntimeError(f"{MARK}: tier {tier} is no card of this line and not the RAM")
        return seat + 1

    def _reads(self, card: int) -> bool:
        return bool(card) and self.paths is not None and self.paths.ok(self.me - 1, card - 1)

    def stays(self, order: Sequence[int]) -> List[bool]:
        """Of every block of the order: does it find those who move in for this prompt (``formhp_pd_place``)?"""
        return self.moved.stays(order) if self.moved is not None else [False] * len(order)

    def ready(self, block: int) -> None:
        """In front of the compute of a block that does."""
        if isinstance(self.moved, _beside()):
            self.moved.ready(block)

    def through(self, entry: Optional[int], ev: Any) -> None:
        """What was launched for the order's entry is through behind the event (None = nothing more is launched)."""
        if isinstance(self.moved, _beside()):
            self.moved.through(entry, ev)

    def sources(self, block: int, moved: bool = False) -> List[Source]:
        b = int(block)
        tier, slot, row = (t[b].tolist() for t in self.depot.tables)
        moved = self.moved.at(b) if moved else {}
        here, out = self._in_place()[b], []
        for e, t in enumerate(tier):
            if t == self.CPU:
                at = moved.get(e)
                out.append(Source(RAM, (b, row[e], int(bool(here[row[e]])))) if at is None else Source(OWN, (at[1], at[0])))
                continue
            card = self.card_of(t)
            if card == self.me:
                out.append(Source(OWN, (slot[e],)))
            elif self._reads(card):
                out.append(Source(CARD, (b, card - 1, slot[e])))
            else:
                out.append(Source(PUSH, (b, card, slot[e])))
        return out

    # -- how
    def _from(self, c: Coming) -> Optional[int]:
        return c.source.at[1] + int(c.source.way == CARD)

    def _area(self, card: int) -> Optional[Area]:
        """What the host's card and a V100 send each other goes through that V100's landing area, each way through places of its own (:func:`shares`). Whoever has the expert is asked in the depot, not on his card's lane."""
        st, me, other = getattr(self.paths, "station", None), self.me - 1, card - 1
        if st is None or min(me, other) != -1 or not st.ok(me, other):
            return None
        if card not in self.areas:
            mine = shares(int(st.geo.n))[bool(self.me)]
            if not mine:
                return None
            self.areas[card] = Area(st, max(me, other), mine)
        return self.areas[card]

    def _line_has_the_places(self, on: bool) -> None:
        """HOST: the exchange between the cards has the same places. It rests while a line is open, so all of them are the line's for its length, those the V100s ask through too; it gets each back when nobody writes there any more."""
        for h in self.held:
            h.over = True
        self.held, st = [], getattr(self.paths, "station", None)
        if not on or self.me or st is None:
            return
        for seat in sorted({max(pair) for pair in st.gbps if min(pair) == -1}):
            t0 = time.monotonic()
            while st.pool.free(seat) < st.geo.n:
                if time.monotonic() - t0 > ANSWER_S:
                    raise RuntimeError(f"{MARK}: only {st.pool.free(seat)} of the {st.geo.n} places of seat {seat}'s landing area came free within {ANSWER_S:.0f} s")
                time.sleep(1e-4)
            for _ in range(st.geo.n):
                self.held.append(st.pool.hold(seat, lambda k, card=seat + 1: self._place(card, k)))

    def _place(self, card: int, k: int) -> Held:
        h = Held()
        h.writes = [lambda: written(self.depot, card, k)]
        return h

    def ahead(self, coming: Sequence[Coming]) -> None:
        for o in sorted({c.source.at[1] for c in coming if c.source.way == PUSH and not self._ringed(c)} - self._told):
            if self._area(o) is not None:
                continue
            self._told.add(o)
            why = (getattr(self.paths, "why", None) or {}).get((self.me - 1, o - 1)) or ("it cannot be read, and it has no way into this card's ring" if self.me else "it cannot be read, and this card's ring is not mapped")
            logger.warning("%s what card %d has comes to card %d over the host's RAM: %s", MARK, o, self.me, why)
        self._new = set()
        super().ahead(coming)

    def _ringed(self, c: Coming) -> bool:
        """The card that has the expert writes him into his slot by itself."""
        return c.source.way == PUSH and c.source.at[1] in self.into

    def _through_landing(self, c: Coming) -> bool:
        return super()._through_landing(c) and not self._ringed(c)

    def _send(self, c: Coming, slot: int) -> Callable[[], None]:
        if c.source.way == RAM:
            return super()._send(c, slot)
        land = self.lands[c]
        if land.stood[slot] is None or land.stood[slot][:2] != c[:2]:
            self._new.add(id(c))
        return self._ask(c, slot, PLACED if isinstance(land, Area) else LANDED)

    def _ask(self, c: Coming, place: int, way: int) -> Sent:
        with self.asking:
            return self._asks(c, place, way)

    def _ask_sum(self, c: Coming) -> Tuple[Sent, int]:
        """(.. once it is there, the question's number)"""
        with self.asking:
            sent = self._asks(c, c.slot, SUMMED)
            n = self.asked[self._from(c)]
            self.answered[self._from(c), n] = None           # (by the time it is looked at, a later question may stand there)
        return sent, n

    def _sum(self, owner: int, n: int) -> int:
        there = int(self.depot.asks[owner, self.me, n % ASKS, 6])
        if n <= self.past[owner]:                            # (in this order: the loader asks on meanwhile, and keeps a sum before it says that its place is another question's)
            there = self.answered[owner, n]
        self.answered.pop((owner, n), None)
        return there

    def _asks(self, c: Coming, place: int, way: int) -> Sent:
        d, me, (block, _card, there), owner = self.depot, self.me, c.source.at, self._from(c)
        n = self.asked[owner] = self.asked[owner] + 1
        t0 = time.monotonic()
        while (old := n - ASKS) > self.past[owner]:          # (the lane's oldest question stands where this one goes)
            s = d.said(owner, me, old)
            if s != PENDING:
                if s == FAIL:
                    self.refused.add((owner, old))
                if (owner, old) in self.answered:
                    self.answered[owner, old] = int(d.asks[owner, me, old % ASKS, 6])
                self.past[owner] = old
                break
            if time.monotonic() - t0 > ANSWER_S:
                raise RuntimeError(f"{MARK}: card {owner} answers nothing")
            time.sleep(1e-4)
        d.ask(owner, me, n, block, there, c.expert, place, way)

        def there_now() -> None:
            t0 = time.monotonic()
            while True:
                s = d.said(owner, me, n)
                if s == PENDING and n <= self.past[owner]:   # (a later question stands in its place)
                    s = FAIL if (owner, n) in self.refused else DONE
                if s == DONE:
                    return
                if s == FAIL or time.monotonic() - t0 > ANSWER_S:
                    raise RuntimeError(f"{MARK}: card {owner} did not send block {block} expert {c.expert}" + (" (refused)" if s == FAIL else f" within {ANSWER_S:.0f} s"))
                time.sleep(LOOK_S)

        return Sent(there_now, lambda: n > self.past[owner] and d.said(owner, me, n) == PENDING)

    # -- the ring
    def open_ring(self, slots: int, memory: Optional[torch.Tensor] = None, clear: Optional[Callable[[int, Callable[[], bool]], None]] = None) -> None:
        """``memory`` = uint8, page-aligned room for the ring (``formhp_pd_room``: a part of this card's arena, so other cards can write into it); None = out of whatever pool is current. ``clear``: :attr:`clear`."""
        self.clear = clear
        self.by, self._since, self.compared = {}, (dict(self.clock), (self.total, dict(self.total)), 0.0 if self.link is None else self.link.wait_ms), set()
        self.came_before = {c: list(v) for c, v in self.came.items()}, list(self.all_came)
        self.into = frozenset()
        self._line_has_the_places(True)
        if memory is None:
            super().open_ring(slots)
            return
        ng, nd = self.bytes
        n = int(slots) * (ng + nd)
        if int(memory.numel()) < n:
            raise RuntimeError(f"{MARK}: a ring of {slots} experts takes {n} bytes, its room has {int(memory.numel())}")
        self.gu, self.down = memory[: slots * ng].view(slots, ng), memory[slots * ng: n].view(slots, nd)
        self.ring = self.as_block(self.gu, self.down)
        from flliper.srt.formhp_pd_home import lanes

        while self.streams and len(self.streams) < lanes():
            self.streams.append(torch.cuda.Stream(self.device))
        self._places = {}
        pieces = lies_in(self.arenas, int(memory.data_ptr()), n)
        self.depot.lies(self.me, int(slots), pieces)
        if pieces:
            self.into = frozenset(o for o in range(self.depot.cards) if self.depot.writes[o, self.me] and o != self.me)

    def told(self) -> str:
        """A prompt's experts by the way they came, and what the loader stood for: a line of the log ("" = nothing was brought)."""
        (clock, (whose, total), waited), n, per = self._since, {}, sum(self.bytes) / 1e6
        total = total if whose is self.total else {}         # (a stage has a supply of its own for every prompt: it counts from nothing)
        c = {k: v - clock.get(k, 0) for k, v in self.clock.items()}
        n = {k: v - total.get(k, 0) for k, v in self.total.items()}
        if not sum(n.get(k, 0) for k in (OWN, KEPT, RAM, CARD, PUSH)):
            return ""
        rate = lambda mb, ms: f"{mb / 1e3:.1f} GB at {mb / 1e3 / max(ms / 1e3, 1e-9):.1f} GB/s"  # noqa: E731
        ways = [f"{n.get(OWN, 0):.0f} stood here", *([f"{n[KEPT]:.0f} had stayed since an earlier piece"] if n.get(KEPT) else [])]
        ways += [f"{what} {rate(c[f'{k} MB'], c[f'{k} ms'])}" for k, what in WAYS.items() if c.get(f"{k} MB")]
        ways += [f"written by card {o} {rate(some * per, ms)}" for o, (some, ms) in sorted(self.by.items())]
        link = 0.0 if self.link is None else self.link.wait_ms - waited
        stood, alone = self.stood()
        right = f"the first expert of cards {', '.join(map(str, sorted(self.compared)))} compared" if self.compared else "no other card's expert compared"
        return (f"{MARK} STORE card {self.me}: {n.get(RAM, 0) + n.get(CARD, 0) + n.get(PUSH, 0):.0f} experts came, {n.get('left out', 0):.0f} were left out, {', '.join(ways)}; the loader stood {n.get('ring_ms', 0):.0f} + "
                f"{c['slots ms']:.0f} ms for free slots, {link:.0f} for its turn on the link, {c['V100 ms'] + c['paged rows ms'] + c['landing busy ms']:.0f} for the landing memory, "
                f"{c['area busy ms']:.0f} for a place in a landing area, {c['area sent ms']:.0f} until the V100 had laid its row there; the compute's host waited "
                f"{n.get('wait_ms', 0):.0f} ms, its card stood {stood:.0f}" + "".join(f", {ms:.0f} of them for nothing but what came {WAYS[k]}" for k, ms in sorted(alone.items())) + f"; {right}")

    def close_ring(self) -> None:
        super().close_ring()
        self.clear = None
        self._line_has_the_places(False)
        self.into = frozenset()
        self.depot.lies(self.me, 0, ())

    def _free(self) -> None:
        """The card is through with what stood in the wave's slots."""
        t0 = time.perf_counter()
        while self._after is not None and not self._after.query():
            time.sleep(LOOK_S)
        self.clock["slots ms"] += 1e3 * (time.perf_counter() - t0)

    def bring(self, wave: Sequence[Coming], after: Any) -> Any:
        """(What others write into the slots by themselves has no event on this card: then a function comes back that waits for their word, and gives the event of the rest.)"""
        self._after, self._now, self._prove, self._asked_ns = after, [], [], {}
        ev, now, prove, asked = super().bring(wave, after), self._now, self._prove, self._asked_ns

        def come() -> Any:
            for s in now:
                s()
            for o, (t0, numbers) in asked.items():
                by = self.by.setdefault(o, [0, 0.0])
                by[0] += len(numbers)
                by[1] += max(0, max(int(self.depot.asks[o, self.me, n % ASKS, 7]) for n in numbers) - t0) / 1e6
            for c, n in prove:
                self._is_he(c, n, ev)
            return ev

        return come if now else ev

    def _look_at(self, c: Coming, new: bool = True) -> None:
        """The first expert each card sends in a prompt is checked before anybody computes with him: his card is asked for the sum of its row (:meth:`_is_he`). ``new`` False = he may stand in his place on the way since an
        earlier prompt; then he is right wherever his card writes now, and the first one who is new in his place is checked as well."""
        owner, seen = self._from(c), self._proved[1]
        if self.fields is None or owner in seen and (seen[owner] or not new):
            return
        seen[owner] = new
        sent, n = self._ask_sum(c)
        self._now.append(sent)
        self._prove.append((c, n))

    def _is_he(self, c: Coming, n: int, behind: Any) -> None:
        """Do the bytes in the slot make the sum that question ``n`` has got from the card that has the expert? Raises. ``behind`` = the event behind what this card has copied there itself. (Once a prompt and card: the
        addresses are this line's, and the memory another card writes into has to be the one this card reads.)"""
        owner = self._from(c)
        here, there = self._digest(c, behind), self._sum(owner, n)
        if here != there:                                    # (looked at once more, with a question of its own: the pipeline rests until the next start for a wrong byte, not for a look that went wrong)
            sent, m = self._ask_sum(c)
            sent()
            now, again = self._digest(c, behind), self._sum(owner, m)
            if now == again and now == here:
                logger.error("%s ERROR card %d: the sum card %d sent of its row %d of block %d was not that row's (expert %d); a second look finds the same bytes on both sides, the prompt goes on", MARK, self.me, owner,
                             c.source.at[2], c.block, c.expert)
            else:
                land = self.lands.get(c)
                how = f"card {owner} has written other bytes into" if c.source.way != CARD else f"this card has read other bytes out of card {owner}'s arena into"
                why = (f"{MARK}: {how} slot {c.slot} of this card's ring than its row {c.source.at[2]} of block {c.block} has (expert {c.expert}"
                       + ("" if land is None else ", through a landing area" if isinstance(land, Area) else ", through page-locked memory")
                       + (")" if now != again else "), and they came behind the word that they were there"))
                logger.error("%s -- no block is computed with it, the prompt goes on without the other cards", why)
                raise OtherBytes(why, again=now == again)
        self.compared.add(owner)

    def _digest(self, c: Coming, behind: Any) -> int:
        with torch.cuda.stream(self.streams[0]) if self.streams else contextlib.nullcontext():
            if behind is not None:
                self.streams[0].wait_event(behind)
            return digest([(self.gu if part == "gu" else self.down)[c.slot, at: at + nb] for part, at, nb in self.fields(c.block).values()])

    def _bring(self, wave: Sequence[Coming], stream: Any) -> Tuple[List[int], Any]:
        by_others = [c for c in wave if self._ringed(c)]
        if self._proved[0] != int(self.depot.head[GENERATION]):
            self._proved = int(self.depot.head[GENERATION]), {}
        if by_others:
            self._free()
            self.untouched()
            for c in by_others:
                o = c.source.at[1]
                self._asked_ns.setdefault(o, (time.monotonic_ns(), []))
                with self.asking:                            # (the number is this question's)
                    self._now.append(self._ask(c, c.slot, RINGED))
                    self._asked_ns[o][1].append(self.asked[o])
                self._writing.append((self._now[-1], o))
            for c in by_others:
                self._look_at(c)
            self.clock["written by others"] += len(by_others)
            wave = [c for c in wave if c not in by_others]
        got = super()._bring(wave, stream)
        for c in wave:                                       # (.. and of what came through a place on its way)
            if c.source.way == PUSH:
                self._look_at(c, id(c) in self._new)
            elif c.source.way == CARD and c.source.at[1] in self.v100:         # (.. and of what was read out of a V100's arena, whose place in BAR1 only its own driver knows)
                self._look_at(c)
        return got

    def over(self) -> None:
        """.. and nobody else writes into the ring any more. Raises where somebody might: that memory must not be given to anybody then. (Asked again later it may be: :meth:`untouched` says so without waiting.)"""
        super().over()
        t0 = time.monotonic()
        while not self.untouched():
            if time.monotonic() - t0 > ANSWER_S:
                raise RuntimeError(f"{MARK}: {len(self._writing)} experts are still being written into this card's ring after {ANSWER_S:.0f} s: its memory can be nobody else's")
            time.sleep(1e-4)

    def untouched(self) -> bool:
        """Does nobody write into the ring any more?"""
        self._writing = [(s, owner) for s, owner in self._writing if s.writes() and self.depot.there(owner)]
        return not self._writing

    def _turn_for(self, kind: str) -> Callable[[Any], None]:
        """What comes out of RAM waits for its turn on the link: once the slots are free (whoever has the turn loads), and not in front of what comes from card to card."""
        link = self.link
        if kind == "card" or link is None or not link.fast:
            return super()._turn_for(kind)
        self._free()
        link.take()
        return lambda ev: link.give(ev.query if ev is not None else None)


def _beside() -> type:
    from flliper.srt.formhp_pd_place import Beside

    return Beside


# ---- the rows of a stage's blocks, page-locked in this process ------------------------------------------------------------------------------------------
class Pinned(NamedTuple):
    blocks: Tuple[int, ...]
    gib: float
    seconds: float
    refused: Tuple[int, ...]


#: driver's page lists for registered memory (measured on this host: 48 bytes a page of 4 KiB and process)
LIST_BYTES = 48.0 / 4096
_PINNED: Dict[int, bool] = {}


def pin_blocks(share: Any, blocks: Iterable[int], register: Optional[Callable[[int, int], bool]] = None) -> Pinned:
    """This process's card may read the rows of these blocks out of the shared cold file by itself from now on. Once a block; a process that has registered the whole file has nothing to do (:func:`_whole`). Rows that may be
    paged out stay out (they come through the landing memory)."""
    from flliper.srt.layers.moe import formhp_peer_cold as pc
    from flliper.srt.layers.moe import formhp_transport as tr

    register, t0, n, refused = register or tr.register_host_range, time.perf_counter(), 0, []
    if _whole(share):
        return Pinned(tuple(blocks), 0.0, 0.0, ())
    regions, first, page = share.layout.get("regions") or {}, pc.paged_from(share.layout.get("regions") or {}), mmap.PAGESIZE
    for b in (int(b) for b in blocks):
        if b in _PINNED:
            continue
        g = regions.get(b)
        if g is None:
            refused.append(b)
            continue
        start, rows, pitch = int(g[0]), int(first.get(b, g[1])), int(share.geometry_of(b)[2])
        size = -(-rows * pitch // page) * page
        ok = _PINNED[b] = bool(size and register(share.base_ptr() + start, min(size, share.size - start)))
        n += size if ok else 0
        if not ok:
            refused.append(b)
            del _PINNED[b]
    got = Pinned(tuple(int(b) for b in blocks), n / 2**30, time.perf_counter() - t0, tuple(refused))
    if n or refused:
        logger.log(logging.WARNING if refused else logging.INFO, "%s the experts of blocks %s in host RAM are page-locked for this card: %.2f GiB in %.2f s, %.0f MiB of the driver's page lists%s", MARK, list(got.blocks),
                   got.gib, got.seconds, n * LIST_BYTES / 2**20, f"; NOT blocks {refused}: those come through the landing memory" if refused else "")
    return got


def _whole(share: Any) -> bool:
    """Has this process registered the file for its card, all but the rows that may be paged out? ``spans`` = by ``register_share``, ``pinned`` = already when it was opened (``open_cold_share``), on a card that has asked for no more
    since: one of GGUF experts, which takes no share of a decode's experts in RAM. A block of what is registered cannot be registered again (CUDA error 712), and counted as refused all of the rows went through the landing memory
    (the card of a prompt's stage stood still for a third of it, for experts that were not on their way yet)."""
    return share.spans is not None or bool(getattr(share, "pinned", False))


def rows_here(share: Any) -> np.ndarray:
    """bool [blocks, rows]: what this process's card copies straight out of the cold file."""
    ok = share.rows_here()
    if not _whole(share):                                    # (nobody has registered the file here: only what :func:`pin_blocks` did)
        ok = ok.copy()
        ok[[b for b in range(len(ok)) if b not in _PINNED]] = False
    return ok


# ---- of a card's process -------------------------------------------------------------------------------------------------------------------------------------
class Here:
    """What a card's process has for its stage: its store, and its answers to the others' questions. Made at its first line and kept: from then on a prompt only opens and closes the ring."""

    def __init__(self, store: StageStore, giver: Optional[Giver]):
        self.store, self.giver, self.given = store, giver, 0
        self.lost: Optional[Exception] = None                # (somebody did not come home: said again whenever the memory is to be given back, in whichever step that is)

    def place(self, room: Any, blocks: Sequence[int], pieces: int, know: Callable[[Any], None] = lambda _rows: None, soon: bool = True) -> None:
        """Once the ring is open, in front of a prompt's first piece: the experts of ``blocks`` that lie in RAM come to live here (``formhp_pd_place.place``). :meth:`done` has everybody back. ``soon`` = the first piece
        comes here next, or second; else the exchange gives way to who loads for a piece."""
        from flliper.srt import formhp_pd_place as PL

        if self.giver is not None:                           # (not in a rehearsal)
            self.store.moved = PL.place(self.store, room, blocks, pieces, self.store.fields, know, soon)

    def stay(self, supply: Any, tables: Sequence[Any], pieces: int, checkpoint: str, know: Callable[[Any], None] = lambda _rows: None) -> None:
        """The same on the host's card, in front of ``supply.begin`` with the ring open and ``supply.turns`` set (one of them goes to the exchange): experts of its blocks move in beside the pieces
        (``formhp_pd_place.beside``). ``tables`` = the host's own, of all layers; ``checkpoint`` = the model's folder. :attr:`StageStore.own` has to know every layer. :meth:`done` has everybody back."""
        from flliper.srt import formhp_lend_rows as lend
        from flliper.srt import formhp_pd_place as PL

        rows = lend.installed()
        self.store.moved = PL.beside(self.store, supply, tables, pieces, checkpoint, know, (lambda l: int(self.store.own(l).w13.shape[0])) if rows is None else rows.boot_rows)

    def done(self) -> None:
        """This card has computed its last piece, or the prompt is off; nobody writes into the ring any more (:meth:`StageStore.untouched`). Whoever lived here for the prompt goes home, through the ring; then its memory is
        somebody else's. The others may still ask for this card's experts. Twice is once. Raises ``formhp_pd_place.NotBack``: neither this card nor the experts in RAM may be used any more then, and every further call says
        so, too."""
        from flliper.srt import formhp_pd_place as PL

        moved, self.store.moved = self.store.moved, None
        try:
            if moved is not None:
                PL.put_back(moved)
        except Exception as exc:  # noqa: BLE001 -- whatever it was: nobody knows who stands where
            self.lost = exc if isinstance(exc, PL.NotBack) else PL.NotBack(f"{PL.MARK}: {type(exc).__name__}: {str(exc)[:300]}")
            logger.exception("%s card %d: somebody has not come home", MARK, self.store.me)
        if self.lost is not None:
            raise self.lost
        said, gave = self.store.told() if self.store.ring is not None else "", getattr(self.giver, "gave", 0)
        if said:
            logger.info("%s; it has given the others %d experts%s", said, gave - self.given, "" if self.giver is None else self.giver.told())
            logger.info("%s", self.store.rates(self.store.came_before))
        self.given = gave
        self.store.close_ring()

    def close(self) -> None:
        """For good."""
        self.done()
        if self.giver is not None:
            self.giver.stop()


def _landing(lanes_path: Optional[str], card: int, per: int, slots: int) -> Landing:
    """This card's own landing memory, made once and kept for the process's life. The host's is the one its wide pieces have used all along: the V100s have it mapped. ``lanes_path`` None = for this process alone."""
    from flliper.srt.layers.moe.formhp_landing import HERE, LOCK

    if lanes_path is None:
        return Landing("", per, slots)
    path = landing_of(lanes_path, card)
    with LOCK:                                               # (the host's stands where everybody in his process looks for it: two memories under one name, and the cards would write where nobody reads)
        got = _MADE.get(path) if card else HERE["landing"]
        if got is None or got.per != per:
            got = Landing(path, per, slots)                  # (raises where one stands under the name: it is somebody else's, and somebody may write there)
            import atexit

            atexit.register(lambda: os.path.exists(path) and os.unlink(path))
            if not card:
                HERE["landing"] = got
        _MADE[path] = got
    return got


class Landings:
    """The other cards' landing memories as this process sees them, attached when somebody first asks for a row."""

    def __init__(self, lanes_path: str, per: int):
        from flliper.srt.layers.moe.formhp_formstore import PinnedBlock      # (here, not while the first asker waits)

        self.lanes, self.per, self.blocks, self.block = lanes_path, int(per), {}, PinnedBlock

    def place(self, card: int, slot: int) -> torch.Tensor:
        b = self.blocks.get(card)
        if b is None:
            path = landing_of(self.lanes, card)
            b = self.blocks[card] = _MADE[path].block if path in _MADE else self.block.attach(path, os.path.getsize(path))
        return b.t[slot * self.per: (slot + 1) * self.per]


_MADE: Dict[str, Landing] = {}
#: places of a partner card's landing memory: only rows it may not read by itself come through it, and what a card without a way into its ring sends
FEW = 8


def partner_store(card: int, *, device: Any, lanes_path: Optional[str], share: Any, blocks_of: Callable[[int], Any], blocks: Sequence[int], paths: Any = None, depot: Optional[Depot] = None,
                  arenas: Optional[Mapping[int, Tuple[int, int]]] = None, slots: int = FEW, alone: bool = False) -> Here:
    """The store of card ``card`` (0 = the host's) for a line that gives it ``blocks``, and its giver, started. ``blocks_of(b)`` = the card's own arena of block b as kernels read it (slot = row), ``arenas`` as in
    :class:`StageStore`, ``slots`` = places of its landing memory. ``alone``: nobody answers and nobody is answered (:func:`lonely`)."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.moe.formhp_bufswap_peer import row_to_landing

    device, depot = torch.device(device), depot or Depot.attach(depot_path(lanes_path))
    bytes = _row_bytes(share, blocks)
    pin_blocks(share, blocks)
    cuda = device.type == "cuda"
    fast = not cuda or torch.cuda.get_device_capability(device)[0] >= 8
    store = StageStore(card, depot, here=lambda: rows_here(share), link=None if alone else Link(depot, card, fast), arenas=arenas, device=device, share=share, own=blocks_of, bytes=bytes,
                       as_block=form.as_block(blocks), paths=paths, landing=_landing(lanes_path, card, sum(bytes), slots),
                       copy=None if cuda else lambda to, at, n: ctypes.memmove(to, at, n))
    #: {field: ("gu" | "down", offset, bytes)} of a row in RAM
    store.fields = lambda b: ef.current().ops.cpu_row_fields(int(b))
    if alone:
        return Here(store, None)
    mail, stream, word = Landings(lanes_path, sum(bytes)), torch.cuda.Stream(device) if cuda else None, torch.zeros(1, dtype=torch.int32, device=device)
    #: (a layer's arena begins with its first field)
    post = Post(depot, lambda c, layer: int(paths._far(c - 1, layer, "w13", 0)), blocks_of, store.fields, bytes, store._copy, int(word.data_ptr()))
    post.word = word                                         # (its address is in use)

    # (it reads the arena's rows on a stream of its own, and no release of a row waits for that. A card whose rows have memory only while somebody lives in them gives a line no room, and then nobody asks here:
    # formhp_pd_room._made)
    def send(b: int, row: int, asker: int, place: int, way: int) -> Any:
        if way == LANDED:
            return row_to_landing(share, blocks_of(b), row, b, mail.place(asker, place), stream)

        def write() -> None:
            if way != PLACED:
                return post.write(b, row, asker, place)
            own = blocks_of(b)                               # (the landing area is the V100's of the two)
            paths.station.put(max(card, asker) - 1, b, place, {f: getattr(own, f)[row] for f in paths.station.geo.off[b][0]})

        if stream is None:
            return write()
        with torch.cuda.stream(stream):
            write()
            ev = torch.cuda.Event()
            ev.record(stream)
        return ev

    def sum_of(b: int, row: int) -> int:
        own = blocks_of(b)
        with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
            return digest([getattr(own, f)[row].reshape(-1).view(torch.uint8) for f in store.fields(b)])

    giver = Giver(depot, card, send, (lambda: torch.cuda.set_device(device)) if cuda else (lambda: None), sum_of, stream.synchronize if stream is not None else (lambda: None))
    giver.start()
    return Here(store, giver)


def _row_bytes(share: Any, blocks: Sequence[int]) -> Tuple[int, int]:
    """Bytes of an expert's two runs, the same in all ``blocks``."""
    shapes = {tuple(int(torch.Size(s).numel()) for s in share.geometry_of(b)[:2]) for b in blocks}
    if len(shapes) != 1:
        raise RuntimeError(f"{MARK}: the experts of blocks {list(blocks)} have {len(shapes)} different sizes")
    return shapes.pop()


def lonely(tables: Sequence[Any], tier: int, blocks: Sequence[int]) -> Depot:
    """A depot of this process alone, for a stage that is rehearsed at the boot, when no other card is there: the experts of ``blocks`` that stand on this card (``tier``) and in RAM are where they are, for every other
    one some row of the same kind stands in. Nobody reads what it computes; every way and every kernel has run once."""
    from flliper.srt.formhp_placement import TIER_CPU

    t, slot, row = (np.asarray(v.cpu() if isinstance(v, torch.Tensor) else v).copy() for v in tables)
    for b in blocks:
        mine, ram = np.flatnonzero(t[b] == tier), np.flatnonzero(t[b] == TIER_CPU)
        known = np.concatenate([mine, ram])
        if not len(known):
            raise RuntimeError(f"{MARK}: block {b} has no expert on this card and none in RAM")
        for i, e in enumerate(np.setdiff1d(np.arange(t.shape[1]), known)):
            o = known[i % len(known)]
            t[b, e], slot[b, e], row[b, e] = t[b, o], slot[b, o], row[b, o]
    d = Depot.create(None, 32, *t.shape)
    d.publish((t, slot, row))
    return d


_KEPT: Dict[str, Here] = {}


def _kept(name: str, blocks: Sequence[int]) -> Optional[Here]:
    """The one made for the line before; other blocks have their rows page-locked too."""
    here = _KEPT.get(name)
    if here is not None:
        if _row_bytes(here.store.share, blocks) != tuple(here.store.bytes):
            raise RuntimeError(f"{MARK}: blocks {list(blocks)} have experts of another size than those of the line before")
        pin_blocks(here.store.share, blocks)
    return here


def stage_here(blocks: Sequence[int], alone: bool = False) -> Here:
    """In a partner card's process, a 3080's or a V100's: its store for a line that gives it ``blocks``, and its giver. The same one for every line. ``alone`` = for a rehearsal at the boot, when neither the host's depot
    nor the lanes between the cards need stand (:func:`lonely`): made anew, and nobody keeps it."""
    from flliper.srt.formhp_placement import peer_seat
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP
    from flliper.srt.layers.moe import formhp_lent_stage as LS
    from flliper.srt.layers.moe import formhp_swap_direct as sd
    from flliper.srt.layers.moe.formhp_peer_cold import SHARE

    got = None if alone else _kept("stage", blocks)
    if got is not None:
        return got
    mods, data, tier, share = LS.HERE.get("mods"), LS.HERE.get("data"), LS.HERE.get("tier"), SHARE["share"]
    if not mods or tier is None or share is None:
        raise RuntimeError(f"{MARK}: this process has no partner card's arena, or no shared file of the experts in RAM")
    names, known = dict(sd._field_params()), {}

    def of(b: int) -> Any:
        if b not in known:
            known[b] = form.arena(b, lambda f: getattr(mods[b], names[f]).data)
        return known[b]

    born = {int(l): getattr(m, "_formhp_direct_arena", None) for l, m in mods.items()}
    how = dict(device=of(int(blocks[0])).w13.device, share=share, blocks_of=of, blocks=blocks, paths=BP.card_paths(data), alone=alone)
    if alone:
        return partner_store(peer_seat(tier) + 1, lanes_path=None, depot=lonely(LS.HERE["map"].host_tables(), int(tier), blocks), **how)
    here = _KEPT["stage"] = partner_store(peer_seat(tier) + 1, lanes_path=BP.paths_for(str(data.mailbox.path))["lanes"], arenas={l: (int(a.handle[0]), int(a.handle[2])) for l, a in born.items() if a is not None}, **how)
    return here


def host_store(device: Any, own: Callable[[int], Any], blocks: Sequence[int]) -> Here:
    """In the host's process: card 0's store for the blocks it computes itself, and its answers to the others. ``own(b)`` = its arena of ANY block of the line, not only of its own. The same one for every line."""
    from flliper.srt import formhp_pf2b_boot as boot
    from flliper.srt.layers.moe.formhp_landing import SLOTS
    from flliper.srt.layers.moe import formhp_bufswap_peer as bp
    from flliper.srt.layers.moe.formhp_peer_cold import SHARE

    here = _kept("host", blocks)
    if here is None:
        mailbox = getattr(boot.host_cascade(), "mailbox", None)
        here = _KEPT["host"] = partner_store(0, device=device, lanes_path=bp.paths_for(str(mailbox.path))["lanes"], share=SHARE["share"], blocks_of=own, blocks=blocks,
                                             paths=getattr(getattr(mailbox, "bar", None), "paths", None), depot=_DEPOT["depot"], slots=SLOTS)
    return here


_DEPOT: Dict[str, Any] = {"depot": None}


def host_depot(cards: int, blocks: int, experts: int) -> Depot:
    """HOST, once a boot, before any card opens a store: the depot all of them attach. ``blocks`` = those a line may run through, counted from 0."""
    if _DEPOT["depot"] is None:
        from flliper.srt import formhp_pf2b_boot as boot
        from flliper.srt.layers.moe import formhp_bufswap_peer as bp

        mailbox = boot.host_cascade().mailbox
        path = depot_path(bp.paths_for(str(mailbox.path))["lanes"])
        d = _DEPOT["depot"] = Depot.create(path, cards, blocks, experts)
        who_writes(d, getattr(mailbox.bar, "paths", None), getattr(mailbox.bar, "layouts", {}))
        import atexit

        atexit.register(lambda: os.path.exists(path) and os.unlink(path))
    return _DEPOT["depot"]


def who_writes(depot: Depot, paths: Any, straight: Iterable[int]) -> None:
    """HOST: which cards may write into which partner card's arena: the host's into those of the seats ``straight`` (its own lanes, tried at the boot), and every pair (writer, target) of seats whose check passed at the
    boot (``CardPaths.takes``; the host's seat is -1). A sender names the place by ``CardPaths._far``."""
    depot.writes[:] = 0
    if paths is None:
        return
    pairs = {(-1, int(s)) for s in straight} | {(int(w), int(t)) for w, t in paths.writes if paths.takes(w, t)}
    for w, t in pairs:
        if max(w, t) + 1 < depot.cards:
            depot.writes[w + 1, t + 1] = 1
    logger.info("%s experts go straight into the rings of cards %s", MARK, {t: np.flatnonzero(depot.writes[:, t]).tolist() for t in range(1, depot.cards)})


def balance(tables: Sequence[Any], cut: Mapping[int, Sequence[int]], reads: Callable[[int, int], bool], expert_bytes: int) -> Dict[int, Dict[str, float]]:
    """GB a piece brings to every card of ``cut`` = {card: its blocks}, by way: what the plan's times and the link's are made of. ``reads(reader, source)`` = may card ``reader`` copy out of card ``source``."""
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, peer_seat

    tier = np.asarray(tables[0])
    out = {}
    for card, blocks in cut.items():
        got = {OWN: 0, RAM: 0, CARD: 0, PUSH: 0}
        for t, n in zip(*np.unique(tier[list(blocks)], return_counts=True)):
            if t == TIER_CPU:
                got[RAM] += int(n)
            else:
                at = 0 if t == TIER_HOST else int(peer_seat(int(t))) + 1
                got[OWN if at == card else CARD if at and reads(card, at) else PUSH] += int(n)
        out[card] = {k: v * expert_bytes / 1e9 for k, v in got.items()}
    return out
