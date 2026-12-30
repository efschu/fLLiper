# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the links: what a stage of a prompt's pipeline hands to the next one goes from card to card, beside what both compute. A gigabyte for a piece of 25 000 tokens.

THE WAYS. Every card belongs to a process of its own, and not every card sees every other one's memory. From card to card, over the switch, wherever that works (:class:`Ways`, the same in every process):

  pull    the receiver copies out of the sender's memory, where the piece was computed (``layers/moe/formhp_card_paths``: the partner cards' arenas, in which their rooms lie, are mapped by the others). Nobody writes into
          somebody else's memory, so nothing can come late into it
  push    the sender copies into the receiver's place: the way out of the 5090, whose pieces lie in memory nobody else sees
  via     through a window, a small ring in memory both cards see, one writes there while the other reads, :data:`CUT` by :data:`CUT`. It lies in the room of a card that both see, for as long as a prompt runs: the way
          between two cards that do not see each other
  ram     the same through page-locked memory, where no card is seen by both. The piece itself never stands in the RAM

A part of a packet that does not lie in memory others can read (a few rows a model has just made) goes through the sender's window beside a pull, or the RAM's ring.

ONE PACKET AT A TIME on a link, from :meth:`Link.put` until the receiver has all of it (:class:`Sent`); whatever the sender puts next waits for that. The receiver takes it into one of its places as soon as one is free,
whether anybody asks for it or not (a card that computes finds the next piece there), or, if it has none, into the memory :meth:`Link.get` is given (``into``). All copies of a process are launched by one thread
(:class:`Station`), on streams of their own; the threads that compute only leave word and look.

WHAT SAYS THAT IT IS THERE. Words in a page-locked memory all processes map (:class:`Board`), each written by one side only and behind the event of the copies it speaks of; a word carries the number of the prompt's run
and of the packet, so one that is left over from another run says nothing. And the bytes themselves: the first and the last 64 of every copy are read on both cards and compared before the receiver says that it has them (a copy goes over
the border of two ranges of a card's memory at the most, so there is one of these in each). What was
handed out before that (the compute may be launched behind the copies) does not leave the card until it is: a card offers nothing while an arrival is unsure, and :meth:`Link.close` comes back behind the last one.

WHEN A PROMPT IS GIVEN UP, by anybody and at any moment (:meth:`Link.drop`), it is given up on every card. From then on no card launches a copy for it, and each says when its last one is through (``BUSY``). A new run
begins on a card at once, but it touches no memory between the cards before every card has said so: neither the ring, whose parts another pair of cards may use now, nor a place. A card that never says it stops the
links, not the server: :class:`LinkBroken`, and prompts go the way they went. Late copies into a place that is something else by then have happened in this house once (``formhp_pd_home.Landing.begin``).

Nothing here waits without a limit, frees device memory, unregisters memory, synchronizes a card or launches a kernel.

Third-party projects: the words, the ring and the hand-over in both directions are those of this tree's earlier pipelines (``formhp_pdv100_link``, ``formhp_pf2b_link`` / ``formhp_pf2b_relay``); mooncake's and NIXL's transfer
engines (Apache-2.0) want memory every card can register with the other's driver, which two of these cards cannot."""

from __future__ import annotations

import functools
import json
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt import formhp_pd_help as PH

logger = logging.getLogger(__name__)
MARK = "FORMHP-PD-LINK"
PULL, PUSH, VIA, RAM = "pull", "push", "via", "ram"
#: bytes of one copy and of a place of the ring (a loader's expert does not stand behind a gigabyte), and what a part's beginning is a multiple of in a receiver's place
CUT, ALIGN = 8 << 20, 256
#: places of a ring: for a link through a window, for the odd parts beside a pull, for a link through the RAM at the most, and of the page-locked memory for all of them together
VIA_RING, ODD, RAM_RING, RAM_PLACES = 8, 2, 16, 32
#: ranges of a card's memory others see, at the most; copies of a packet's largest part for one word about its rows (:meth:`Link.rows`)
RANGES, ROWS_EVERY = 64, 4
#: bytes of the beginning and of the end of every copy that are compared; parts a packet has at the most, copies, bytes of its description
SEAM, PARTS, CUTS, NOTE = 64, 128, 512, 32 << 10
#: s: for a free place at the other end, for a run to end, for the other processes at the boot
PUT_S, CLOSE_S, BOOT_S = 30.0, 10.0, 60.0


class LinkDropped(RuntimeError):
    """The prompt was given up, here or on another card. What was handed out for it counts no more."""


class LinkBroken(RuntimeError):
    """A card does not come to the end of its copies: no run can begin."""


class Packet(NamedTuple):
    piece: int                                               # of the prompt
    segment: int                                             # that gets it
    first: int                                               # tokens in front of it
    n: int                                                   # tokens in it
    tail: int                                                # of these, the prompt's end
    parts: Tuple[Tuple[str, Tuple[int, ...], str], ...] = ()                                     # name, shape, dtype


def spec(parts: Mapping[str, torch.Tensor]) -> Tuple[Tuple[str, Tuple[int, ...], str], ...]:
    return tuple((k, tuple(int(s) for s in t.shape), str(t.dtype).rpartition(".")[2]) for k, t in parts.items())


def _bytes_of(part: Tuple[str, Tuple[int, ...], str]) -> int:
    n = torch.empty(0, dtype=getattr(torch, part[2])).element_size()
    for s in part[1]:
        n *= int(s)
    return n


def place_bytes(parts: Iterable[Tuple[str, Tuple[int, ...], str]]) -> int:
    """What a packet takes of a place."""
    return sum(-(-_bytes_of(p) // ALIGN) * ALIGN for p in parts)


class Cut(NamedTuple):
    part: int
    at: int
    n: int

    def seams(self) -> Tuple[Tuple[int, int, int], ...]:
        """What of it is compared: (where on the board, where in the part, bytes) of its beginning and its end."""
        n = min(SEAM, self.n)
        return (0, self.at, n), (SEAM, self.at + self.n - n, n)


def cuts(parts: Sequence[Tuple[str, Tuple[int, ...], str]]) -> List[Cut]:
    """The copies of a packet, the small parts' first: what the compute needs beside the first rows of the largest one is there before them."""
    sizes = [_bytes_of(p) for p in parts]
    out = [Cut(i, a, min(CUT, sizes[i] - a)) for i in sorted(range(len(sizes)), key=lambda i: (sizes[i], i)) for a in range(0, sizes[i], CUT)]
    if len(parts) > PARTS or len(out) > CUTS:
        raise ValueError(f"{MARK}: a packet of {len(parts)} parts and {len(out)} copies; {PARTS} and {CUTS} at the most")
    return out


def pack(some: Sequence[int], cut: Sequence[Cut]) -> List[List[Tuple[int, int]]]:
    """The copies ``some`` of a packet in places of the ring: [[(copy, where in the place)]]."""
    out: List[List[Tuple[int, int]]] = []
    at = CUT
    for i in some:
        if at + cut[i].n > CUT:
            out.append([])
            at = 0
        out[-1].append((i, at))
        at += -(-cut[i].n // SEAM) * SEAM
    return out


# ---- the words ------------------------------------------------------------------------------------------------------------------------------------------
#: a card's words: the run it has begun and has copies for (0: none), the last one it has given up, the last one it has begun, ranges of its memory others see,
#: the run its window is open for and the window's address in its process
BUSY, OVER, LAST, SEEN, OPEN, WINDOW = 0, 1, 2, 3, 4, 5
#: a link's: the sender's (the packet that is described, whose bytes are in the receiver's place, places of the ring filled in this run, the run he is through with) and the
#: receiver's (whose place is named, that is there, places emptied)
OFFERED, LANDED, MADE, ENDED, GRANTED, TAKEN, USED = 0, 1, 2, 3, 8, 9, 10
HEAD, CARD, TEXT, LINK = 16, 8, 512, 16
MAGIC = 0x464C4C50444C4E4B


class Board:
    """The memory between the processes. ``t`` uint8, zeroed by its creator (``dims`` = cards, links, places of the ring; None = as he wrote them)."""

    def __init__(self, t: torch.Tensor, dims: Optional[Tuple[int, int, int]] = None):
        a = t.numpy()
        self.t, self.head = t, a[: 8 * HEAD].view(np.int64)
        if dims is not None:
            self.head[1:4] = dims
        elif int(self.head[0]) != MAGIC:
            raise RuntimeError(f"{MARK}: nobody has made this memory")
        self.cards, self.links, self.places = (int(v) for v in self.head[1:4])
        at = 8 * HEAD

        def take(dtype: Any, *shape: int) -> np.ndarray:
            nonlocal at
            n = int(np.prod(shape)) * np.dtype(dtype).itemsize
            at += n
            return a[at - n: at].view(dtype).reshape(shape)

        self.card, self.text = take(np.int64, self.cards, CARD), take(np.uint8, self.cards, TEXT)
        self.link = take(np.int64, self.links, LINK)
        #: [card, range]: (its address in that card's process, bytes)
        self.seen = take(np.int64, self.cards, RANGES, 2)
        #: [link, sender 0 / receiver 1, part]: its address in that card's process; 0 = nobody else sees it
        self.where = take(np.int64, self.links, 2, PARTS)
        self.note = take(np.uint8, self.links, NOTE)
        #: [link, sender 0 / receiver 1, copy]: its first bytes there and its last ones
        self.seam = take(np.uint8, self.links, 2, CUTS, 2 * SEAM)
        self.ring = int(t.data_ptr()) + -(-at // 4096) * 4096
        if dims is not None:
            self.head[0] = MAGIC                             # (the last word)

    @staticmethod
    def nbytes(cards: int, links: int, places: int) -> int:
        at = 8 * HEAD + cards * (8 * CARD + TEXT + 16 * RANGES) + links * (8 * LINK + 16 * PARTS + NOTE + 4 * CUTS * SEAM)
        return -(-at // 4096) * 4096 + places * CUT

    def over(self, run: int) -> str:
        """Who has given the run up and why; "" = nobody."""
        if not (self.card[:, OVER] >= run).any() and not (self.card[:, LAST] > run).any():
            return ""
        for c in range(self.cards):
            if int(self.card[c, OVER]) >= run:
                return f"card {c}: " + bytes(self.text[c]).split(b"\0")[0].decode(errors="replace")
            if int(self.card[c, LAST]) > run:
                return f"card {c} is at run {int(self.card[c, LAST])}, this one is {run}"
        return ""

    def drop(self, card: int, run: int, why: str) -> None:
        if int(self.card[card, OVER]) < run:
            raw = why.encode()[: TEXT - 1]
            self.text[card, : len(raw)], self.text[card, len(raw)] = np.frombuffer(raw, np.uint8), 0
            self.card[card, OVER] = run

    def others(self, run: int) -> List[int]:
        """The cards that still have copies of another run under way."""
        return [c for c in range(self.cards) if int(self.card[c, BUSY]) not in (0, run)]


def _tag(run: int, k: int) -> int:
    return run << 32 | k


# ---- the cards' memory ------------------------------------------------------------------------------------------------------------------------------------
class Reach:
    """``own`` = [(address, bytes)] of this card that others see; ``far[card]`` = where this process has the same ranges of another card, in that card's order."""

    def __init__(self, own: Sequence[Tuple[int, int]] = (), far: Optional[Mapping[int, Sequence[int]]] = None):
        if len(own) > RANGES:
            raise ValueError(f"{MARK}: {len(own)} ranges of a card, {RANGES} at the most")
        self.own, self.far = [(int(a), int(n)) for a, n in own], {int(c): [int(a) for a in some] for c, some in (far or {}).items()}
        self.board: Any = None
        #: another card -> [(address there, bytes, address here)], once it has said what it shows
        self._of: Dict[int, List[Tuple[int, int, int]]] = {}

    @staticmethod
    def _walk(ranges: Sequence[Tuple[int, int, int]], at: int, n: int) -> List[Tuple[int, int]]:
        """``n`` bytes from ``at`` on, in the ranges (address there, bytes, address here): [(address here, bytes)]; [] = not all of them are in one."""
        out, end = [], at + n
        for there, size, here in ranges:
            if there <= at < there + size and at < end:
                k = min(end, there + size) - at
                out.append((here + at - there, k))
                at += k
        return out if at == end else []

    def shows(self, at: int, n: int) -> bool:
        """Do others see these bytes of this card?"""
        return n == 0 or bool(self._walk([(a, size, a) for a, size in sorted(self.own)], at, n))

    def runs(self, card: int, at: int, n: int) -> List[Tuple[int, int]]:
        """``n`` bytes another card has at ``at``, as this one sees them: [(address, bytes)], more than one where its ranges meet."""
        if card not in self._of and int(self.board.card[card, SEEN]):
            seen, here = self.board.seen[card, : int(self.board.card[card, SEEN])], self.far.get(card, [])
            if len(seen) != len(here):                       # (they are matched by their order: with one missing every later one would be another layer's)
                raise RuntimeError(f"{MARK}: card {card} shows {len(seen)} ranges, this card has mapped {len(here)} of it")
            self._of[card] = sorted((int(a), int(size), h) for (a, size), h in zip(seen, here))
        out = self._walk(self._of.get(card, []), at, n)
        if n and not out:
            raise RuntimeError(f"{MARK}: {n} B at {at:#x} of card {card} are not in this card's reach")
        return out


def card_reach(paths: Any, own: Mapping[int, Tuple[int, int]], ranks: Sequence[int]) -> Reach:
    """The experts' arenas of the cards as ``formhp_card_paths`` has mapped them, a range a layer. ``own`` = {layer: (address, bytes)} of this card's ({} on one nobody sees), ``ranks`` = the rank behind every seat."""
    far: Dict[int, List[int]] = {}
    for seat, layers in paths.layouts.items():
        if seat != paths.seat:
            try:                                             # (an arena begins with this field. Below zero the home card counts the places of a V100's landing area: they are no ranges of its arena)
                far[ranks[seat]] = [int(paths._far(seat, l, "w13", 0)) for l in sorted(layers) if int(l) >= 0]
            except Exception:  # noqa: BLE001 -- this card does not see that one
                continue
    return Reach([own[l] for l in sorted(own)], far)


class Ways(NamedTuple):
    """Who copies between two cards, the same in every process. ``direct`` = {(sender, receiver): pull or push}; ``writes`` = the pairs (card, other one) of whom the first writes into memory of the second, ``reads`` = ...
    copies out of it; ``windows`` = the cards that can open a window in a run they take part in; ``apart`` = those that reach each other by the NVIDIA driver itself (the V100s)."""
    direct: Mapping[Tuple[int, int], str] = {}
    writes: frozenset = frozenset()
    reads: frozenset = frozenset()
    windows: Tuple[int, ...] = ()
    apart: frozenset = frozenset()

    def name(self, link: "Link") -> str:
        """Over what its bytes go: ``ram``, the NVIDIA driver's own peer to peer (two V100s, whether the home card sees them or not), or barlink."""
        far = {link.src, link.dst} & ({c for pair in self.direct for c in pair} - {0, *self.windows})
        return RAM if link.way == RAM else "nvidia" if link.way == PULL and (far == {link.src, link.dst} or {link.src, link.dst} <= self.apart) else "barlink"

    def of(self, cross: Sequence[Tuple[int, int]], there: Iterable[int]) -> List[Tuple[str, int]]:
        """[(way, the card whose window it is or -1)] of a plan's hand-overs ``cross``; ``there`` = the cards that take part. The links that need a window are spread over those that serve them."""
        load, out = {c: 0 for c in self.windows if c in set(there)}, []
        for a, b in cross:
            way = self.direct.get((a, b))
            may = [c for c in load if (c == a or (a, c) in self.writes) and (c == b or (b, c) in self.reads)]
            if way is None and may:
                c = min(may, key=lambda c: (load[c], c not in (a, b), c))
                load[c] += 1
                out.append((VIA, c))
            elif way == PULL and may:                        # (its odd parts: out of the sender's own window if he has one)
                out.append((PULL, min(may, key=lambda c: (c != a, c))))
            else:
                out.append((way or RAM, -1))
        return out


def ways(paths: Any, ranks: Sequence[int], home: int = 0, least: float = 1.0) -> Ways:
    """What the cards measured of each other at the boot (``formhp_card_paths.CardPaths``). ``ranks`` = the rank behind every seat. A card that writes into another one's memory with less than ``least`` GB/s does not (0.3
    were measured of a V100 once). Where both ways stand the receiver copies, unless the sender is faster by a quarter: what a card copies into its own memory cannot come late into somebody else's."""
    if paths is None:
        return Ways()
    of = {-1: home, **dict(enumerate(ranks))}
    reads = {(of[r], of[s]): float(rate) for (r, s), rate in paths.gbps.items() if paths.ok(r, s)}
    seen = {c for r, c in reads if r == home}
    asked = {(of[w], of[t]): float(rate) for (w, t), rate in paths.writes.items()}
    # (whom a card reads it also writes, through the one mapping it has of him: where nobody has measured how fast, 0)
    writes = {**{pair: 0.0 for pair in reads if pair not in asked}, **{pair: rate for pair, rate in asked.items() if rate >= least}}
    direct = {pair: PUSH for pair in writes}
    direct.update({(s, r): PULL for (r, s), rate in reads.items() if writes.get((s, r), 0.0) <= 1.25 * rate})
    return Ways(direct, frozenset(writes), frozenset(reads), tuple(sorted(seen)), frozenset(of[int(s)] for s in getattr(paths, "v100", None) or ()))


class Streams(PH.Streams):
    """Two for each direction: a link whose copies wait for its card's compute does not hold the other one up."""

    def __init__(self, card: Any = None):
        super().__init__(None)
        self.card, self.own = card, {(w, i): torch.cuda.Stream(card) for w in (PH.OUT, PH.BACK) for i in (0, 1)} if card is not None else {}


def _through(events: Iterable[Any]) -> bool:
    return all(ev is None or ev.query() for ev in events)


class Place:
    """Memory of this card a packet comes into: ``runs`` uint8, each contiguous. ``left`` = what has to be through before the next one may come, None = somebody has it."""

    def __init__(self, runs: Any):
        self.runs = [runs] if isinstance(runs, torch.Tensor) else list(runs)
        self.left: Optional[List[Any]] = []

    @property
    def nbytes(self) -> int:
        return sum(int(r.numel()) for r in self.runs)

    def lay(self, parts: Sequence[Tuple[str, Tuple[int, ...], str]]) -> Dict[str, torch.Tensor]:
        """The packet's parts in it, the largest first."""
        used, out = [-int(r.data_ptr()) % ALIGN for r in self.runs], {}
        for p in sorted(parts, key=_bytes_of, reverse=True):
            n = _bytes_of(p)
            i = next((i for i, r in enumerate(self.runs) if used[i] + n <= int(r.numel())), None)
            if i is None:
                raise RuntimeError(f"{MARK}: a packet of {place_bytes(parts) >> 20} MiB does not fit a place of {[int(r.numel()) >> 20 for r in self.runs]} MiB (part {p[0]}, {n} B)")
            out[p[0]] = self.runs[i][used[i]: used[i] + n].view(getattr(torch, p[2])).view(p[1])
            used[i] += -(-n // ALIGN) * ALIGN
        return {p[0]: out[p[0]] for p in parts}


# ---- a packet's two ends ----------------------------------------------------------------------------------------------------------------------------------
class Sent:
    """What a sender holds of a packet. :meth:`query`: is it over there, and nobody reads the memory it came from any more? (After the prompt was given up: when this card's own copies are through.)"""

    def __init__(self, link: "Link", packet: Packet):
        self._link, self.packet, self.over = link, packet, False

    def query(self) -> bool:
        return self.over

    def wait(self, seconds: float = PUT_S) -> None:
        self._link._until(lambda: self.over, seconds, lambda: f"piece {self.packet.piece} has not got to card {self._link.dst}")


class _Ring:
    """One side's way through the ring for one packet: ``some`` = [[(copy, where in the place)]], ``launch(places' address, them)``."""

    def __init__(self, link: "Link", some: List[List[Tuple[int, int]]], out: bool):
        self.link, self.some, self.out, self.sent, self.done, self.under = link, some, out, 0, 0, []

    def turn(self, launch: Callable[[int, List[Tuple[int, int]]], Any]) -> None:
        l, b = self.link, self.link.board
        words, run = b.link[l.number], l.links.run
        if len(self.some) and not l.places:
            raise RuntimeError(f"{MARK}: link {l.src} -> {l.dst} ({l.way}) has no ring")
        if self.launched and not self.under or l.host >= 0 and int(b.card[l.host, OPEN]) != run:           # (its card has not opened the window yet)
            return
        while self.under and _through(self.under[:1]):
            self.under.pop(0)
            self.done += 1
            words[MADE if self.out else USED] = _tag(run, l.turned + self.done)
        there = int(words[USED if self.out else MADE])
        there = there & 0xFFFFFFFF if there >> 32 == run else 0
        while self.sent < len(self.some) and (l.turned + self.sent < there + l.places if self.out else l.turned + self.sent < there):
            self.under.append(launch((l.first + (l.turned + self.sent) % l.places) * CUT, self.some[self.sent]))
            self.sent += 1

    @property
    def launched(self) -> bool:
        return self.sent == len(self.some)

    @property
    def over(self) -> bool:
        return self.launched and not self.under


class _Out:
    def __init__(self, link: "Link", sent: Sent, parts: Mapping[str, torch.Tensor], after: List[Any], seq: int):
        self.link, self.sent, self.after, self.seq = link, sent, after, seq
        self.keep = parts                                    # (nobody else gets the memory meanwhile)
        self.at = [int(parts[name].data_ptr()) for name, _s, _d in sent.packet.parts]
        self.cuts = cuts(sent.packet.parts)
        self.shown = [a if link.way == PULL and link.reach.shows(a, _bytes_of(p)) else 0 for a, p in zip(self.at, sent.packet.parts)]
        odd = [i for i, c in enumerate(self.cuts) if link.way != PUSH and not self.shown[c.part]]
        self.ring = _Ring(link, pack(odd, self.cuts), True)
        self.seam: Any = False
        self.offered = self.pushed = False
        self.push: Any = None
        self.t0 = time.perf_counter()

    def _copy(self, place: int, some: List[Tuple[int, int]]) -> Any:
        l = self.link

        def go() -> None:
            last = 0
            for i, off in some:
                at = self.at[self.cuts[i].part] + self.cuts[i].at
                for last, n in l.ring(place + off, self.cuts[i].n):
                    l.copy(last, at, n)
                    at += n
            if last and l.host not in (-1, l.src):           # a read passes no write: when it has come back they are there
                l.copy(l.links.station.word, last, 4)

        l.do(go)
        return l.event()

    def _far(self) -> Any:
        l = self.link
        to = [int(v) for v in l.board.where[l.number, 1, : len(self.at)]]
        runs = [(self.at[c.part] + c.at, l.reach.runs(l.dst, to[c.part] + c.at, c.n)) for c in self.cuts]

        def go() -> None:
            last = 0
            for at, some in runs:
                for here, n in some:
                    l.copy(here, at, n)
                    at, last = at + n, here
            if last:
                l.copy(l.links.station.word, last, 4)

        l.do(go)
        return l.event()

    def turn(self) -> bool:
        """-> is the packet with the receiver?"""
        l = self.link
        b, words, tag = l.board, l.board.link[l.number], _tag(l.links.run, self.seq)
        if self.seam is False:
            if not _through(self.after) or l.links.unsure:
                return False
            self.t0, own = time.perf_counter(), int(b.seam[l.number, 0].ctypes.data)
            l.do(lambda: [l.copy(own + 2 * i * SEAM + to, self.at[c.part] + at, n) for i, c in enumerate(self.cuts) for to, at, n in c.seams()] and None)
            self.seam = l.event()
        self.ring.turn(self._copy)
        if not self.offered:
            if not _through([self.seam]):
                return False
            b.where[l.number, 0, : len(self.shown)] = self.shown
            raw = json.dumps(self.sent.packet).encode()
            if len(raw) >= NOTE:
                raise RuntimeError(f"{MARK}: a packet's description of {len(raw)} B")
            b.note[l.number, : len(raw)], b.note[l.number, len(raw)] = np.frombuffer(raw, np.uint8), 0
            words[OFFERED], self.offered = tag, True
        if l.way == PUSH and not self.pushed:
            if self.push is None and int(words[GRANTED]) == tag:
                self.push = [self._far()]
            if self.push is None or not _through(self.push):
                return False
            words[LANDED], self.pushed = tag, True
        if int(words[TAKEN]) != tag:
            return False
        l.turned += len(self.ring.some)
        l.took.append((self.sent.packet.piece, sum(c.n for c in self.cuts), 1e3 * (time.perf_counter() - self.t0)))
        return True


class _In:
    """A packet that has been offered. ``to`` = where its parts come, once that is known; ``there`` = the event behind its last copy, once it has been launched (``ready``)."""

    def __init__(self, link: "Link", packet: Packet, seq: int):
        self.link, self.packet, self.seq = link, packet, seq
        self.cuts = cuts(packet.parts)
        self.place: Optional[Place] = None
        self.to: Optional[Dict[str, torch.Tensor]] = None
        self.before: Any = None
        self.ring: Any = None
        self.ready = self.sure = self.told = self.given_back = False
        self.there: Any = None
        self.where: List[int] = []
        self.rows: List[Tuple[int, Any]] = []
        self.seam: Any = False

    def query(self) -> bool:
        """Are its own copies through (for whoever gets its place next)?"""
        return self.sure

    def lands(self, to: Mapping[str, torch.Tensor], before: Any = None) -> None:
        for name, shape, dtype in self.packet.parts:
            t = to[name]
            if tuple(t.shape) != tuple(shape) or str(t.dtype) != f"torch.{dtype}" or not t.is_contiguous():
                raise ValueError(f"{MARK}: part {name} is {dtype} {tuple(shape)}, its place {t.dtype} {tuple(t.shape)}" + ("" if t.is_contiguous() else ", not contiguous"))
        self.before, self.at = before, [int(to[name].data_ptr()) for name, _s, _d in self.packet.parts]
        self.to = dict(to)

    def _start(self) -> None:
        l, b = self.link, self.link.board
        if self.before is not None:
            l.streams.wait(l.stream, self.before)
        if l.way == PUSH:
            for at, p in zip(self.at, self.packet.parts):
                if not l.reach.shows(at, _bytes_of(p)):
                    raise RuntimeError(f"{MARK}: this card's place for part {p[0]} is not in memory card {l.src} sees")
            b.where[l.number, 1, : len(self.at)] = self.at
            b.link[l.number, GRANTED] = _tag(l.links.run, self.seq)
            self.ring = _Ring(l, [], False)
            return
        self.where = [int(v) for v in b.where[l.number, 0, : len(self.packet.parts)]]
        self.ring = _Ring(l, pack([i for i, c in enumerate(self.cuts) if not self.where[c.part]], self.cuts), False)

    def _look(self, some: Iterable[int]) -> None:
        """The first and the last bytes of these copies as they are here, right behind them: in front of any event the compute may begin at, for it computes in place."""
        l = self.link
        own = int(l.board.seam[l.number, 1].ctypes.data)
        for i in some:
            c = self.cuts[i]
            for to, at, n in c.seams():
                l.copy(own + 2 * i * SEAM + to, self.at[c.part] + at, n)

    def _straight(self) -> None:
        """Out of the sender's memory, behind the odd parts."""
        l, largest = self.link, self.cuts[-1].part if self.cuts else -1
        shape = self.packet.parts[largest][1] if self.cuts else ()
        row = _bytes_of(self.packet.parts[largest]) // max(1, shape[0]) if shape else 0
        for i, c in enumerate(self.cuts):
            if not self.where[c.part]:
                continue
            to = self.at[c.part] + c.at
            for here, n in l.reach.runs(l.src, self.where[c.part] + c.at, c.n):
                l.do(functools.partial(l.copy, to, here, n))
                to += n
            l.do(functools.partial(self._look, (i,)))
            if c.part == largest and row and (c.at // CUT % ROWS_EVERY == ROWS_EVERY - 1 or i == len(self.cuts) - 1):
                self.rows.append(((c.at + c.n) // row, l.event()))

    def _copy(self, place: int, some: List[Tuple[int, int]]) -> Any:
        l = self.link

        def go() -> None:
            for i, off in some:
                to = self.at[self.cuts[i].part] + self.cuts[i].at
                for here, n in l.ring(place + off, self.cuts[i].n):
                    l.copy(to, here, n)
                    to += n
            self._look(i for i, _off in some)

        l.do(go)
        return l.event()

    def turn(self) -> bool:
        """-> is it here and right?"""
        l = self.link
        b, words, tag = l.board, l.board.link[l.number], _tag(l.links.run, self.seq)
        if self.ring is None:
            self._start()
        self.ring.turn(self._copy)
        if self.seam is False:
            if l.way == PUSH and int(words[LANDED]) != tag or not self.ring.launched:
                return False
            if l.way == PULL:
                self._straight()
            else:
                l.do(functools.partial(self._look, range(len(self.cuts) if l.way == PUSH else 0)))
            self.seam = l.event()
            self.there = None if l.way == PUSH else self.seam
            if l.way != PUSH:                                # (the compute may be launched behind it)
                l.links.unsure += 1                          # (first: whoever sees the packet sees that it is unsure)
                self.ready = True
        if not _through([self.seam]) or not self.ring.over:
            return False
        for i, c in enumerate(self.cuts):
            for to, at, n in c.seams():
                if bytes(b.seam[l.number, 0, i, to: to + n]) != bytes(b.seam[l.number, 1, i, to: to + n]):
                    raise RuntimeError(f"{MARK}: piece {self.packet.piece} into segment {self.packet.segment}: part {self.packet.parts[c.part][0]} has other bytes at {at} here than on card {l.src}")
        l.alike += len(self.cuts)
        if self.ready:
            l.links.unsure -= 1
        self.ready = self.sure = True
        l.turned += len(self.ring.some)
        words[TAKEN] = tag
        return True


class Link:
    """One direction between two cards; this process has one end of it."""

    def __init__(self, links: "Links", number: int, src: int, dst: int, way: str, host: int, first: int, places: int):
        st = links.station
        self.links, self.number, self.src, self.dst, self.way = links, number, src, dst, way
        #: its ring: the card whose window it stands in (-1: the RAM), its first place there, how many
        self.host, self.first, self.places = host, first, places
        self.board, self.reach, self.streams, self.copy = st.board, st.reach, st.streams, st.copy
        self.sends = src == st.card
        self.stream = (PH.OUT if self.sends else PH.BACK, sum(l.sends == self.sends for l in links.values()) % 2)
        #: packets so far, places of the ring they took, copies that came with the sender's bytes
        self.seq = self.turned = self.alike = 0
        self.out: Optional[_Out] = None
        self.given: Dict[Tuple[int, int], Sent] = {}
        self.come: Optional[_In] = None
        self.here: Dict[Tuple[int, int], _In] = {}
        #: the least piece that has not been offered here
        self.next = 0
        self.closed = False
        #: (piece, bytes, ms from its first copy until the other card had it) of every packet that left
        self.took: List[Tuple[int, int, float]] = []

    def ring(self, at: int, n: int) -> List[Tuple[int, int]]:
        """``n`` bytes at ``at`` of the memory its ring stands in, as this card sees them: [(address, bytes)]."""
        if self.host < 0:
            return [(self.board.ring + at, n)]
        at += int(self.board.card[self.host, WINDOW])
        return [(at, n)] if self.host == self.links.station.card else self.reach.runs(self.host, at, n)

    def do(self, launch: Callable[[], None]) -> None:
        self.streams.do(self.stream, launch)

    def event(self) -> Any:
        return self.streams.event(self.stream)

    def _until(self, ready: Callable[[], Any], seconds: float, what: Callable[[], str]) -> Any:
        """Wait under the links' lock until ``ready()``; raises when the prompt is given up, or after ``seconds``."""
        s, end = self.links, time.monotonic() + float(seconds)
        with s.news:
            while True:
                if s.off:
                    s.told = True
                    raise LinkDropped(s.off)
                got = ready()
                if got:
                    return got
                left = end - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"{MARK}: {what()} after {float(seconds):.1f} s" + s.waits_for())
                s.news.wait(min(left, 0.5))

    # -- the sender
    def put(self, p: Packet, parts: Mapping[str, torch.Tensor], after: Any = None, seconds: float = PUT_S) -> Sent:
        """The packet goes over as soon as ``after`` is through (None: what the caller's stream has been given; a list: all of them) and the other card has a place. Comes back at once, or when the one before is over there.
        Nobody writes into ``parts`` before the answer's :meth:`Sent.query`."""
        if not self.sends:
            raise RuntimeError(f"{MARK}: card {self.dst} receives on this link")
        said = spec(parts)
        if p.parts and tuple((k, tuple(s), d) for k, s, d in p.parts) != said:
            raise ValueError(f"{MARK}: the packet names {p.parts}, it is given {said}")
        p = p._replace(piece=int(p.piece), segment=int(p.segment), first=int(p.first), n=int(p.n), tail=int(p.tail), parts=said)
        bad = [k for k, t in parts.items() if not t.is_contiguous()]
        if bad:
            raise ValueError(f"{MARK}: parts {bad} are not contiguous")
        if after is None:
            after = self.streams.event(PH.MAIN)
        self._until(lambda: self.out is None, seconds, lambda: f"card {self.dst} has not taken piece {self.out.sent.packet.piece if self.out else '?'}")
        sent = Sent(self, p)
        with self.links.news:
            if self.links.off:
                raise LinkDropped(self.links.off)
            self.seq += 1
            self.given[p.piece, p.segment] = sent
            self.out = _Out(self, sent, dict(parts), list(after) if isinstance(after, (list, tuple)) else [after], self.seq)
        return sent

    def sent(self, piece: int, segment: int) -> bool:
        """Is it over there? (Then the memory it came from is the caller's again.)"""
        return self.given[piece, segment].query()

    # -- the receiver
    def get(self, piece: int, segment: int, seconds: float, into: Optional[Callable[[Packet], Mapping[str, torch.Tensor]]] = None) -> Tuple[Packet, Dict[str, torch.Tensor], Any]:
        """-> (packet, its parts on this card, the event behind the last of them, None: they are there). Without ``into`` they stand in one of the card's places until :meth:`done`; ``into(packet)``, called on this thread, says
        where they are to come. (After :class:`LinkDropped` copies may still come into that memory until :meth:`close` is back.)"""
        if self.sends:
            raise RuntimeError(f"{MARK}: card {self.src} sends on this link")
        key, end = (int(piece), int(segment)), time.monotonic() + float(seconds)
        what = lambda: f"piece {piece} has not come from card {self.src} into segment {segment}"                    # noqa: E731
        if into is not None:
            one = self._until(lambda: self.come if self.come is not None and (self.come.packet.piece, self.come.packet.segment) == key and self.come.to is None else self.here.get(key), seconds, what)
            if one.to is None:
                to = into(one.packet)
                one.lands(to, self.streams.event(PH.MAIN))   # (behind what the memory was used for until now)
        one = self._until(lambda: (lambda x: x if x is not None and x.ready else None)(self.here.get(key)), end - time.monotonic(), what)
        one.told, to = True, one.to
        if to is None:                                       # (given up since)
            raise LinkDropped(self.links.off)
        return one.packet, to, one.there

    def sure(self, seconds: float = CLOSE_S) -> None:
        """:meth:`Links.sure`, of every link of this card."""
        self.links.sure(seconds)

    def rows(self, piece: int, segment: int) -> List[Tuple[int, Any]]:
        """Of a packet :meth:`get` has given: [(rows of its largest part that are there, behind which event)]. A single one where the link does not go straight."""
        one = self.here.get((int(piece), int(segment)))
        if one is None and self.links.off:
            raise LinkDropped(self.links.off)
        n = int(one.packet.parts[one.cuts[-1].part][1][0]) if one.cuts and one.packet.parts[one.cuts[-1].part][1] else one.packet.n
        return [r for r in one.rows if r[0]] if one.rows and one.rows[-1][0] == n else [(n, one.there)]

    def done(self, piece: int, segment: int, after: Any = None) -> None:
        """The packet's place is free for the next one once ``after`` is through (events or :class:`Sent`; None: what the caller's stream has been given)."""
        if after is None:
            after = self.streams.event(PH.MAIN)
        with self.links.news:
            one = self.here.pop((int(piece), int(segment)), None)
            if one is None and not self.links.off:
                raise KeyError((int(piece), int(segment)))
            if one is not None:
                place, one.place, one.given_back = one.place, None, True
                if place is not None:
                    place.left = [*(after if isinstance(after, (list, tuple)) else [after]), one]
                if one.sure:                                 # (else its copies may still be under way)
                    one.to = None

    # -- both
    def drop(self, why: str) -> None:
        """The prompt is given up, on every card. Whoever waits here hears of it at once."""
        self.links.drop(why)

    def close(self, seconds: float = CLOSE_S) -> None:
        """Behind the last piece: everything sent is over there, everything that came is right. After a drop: no copy of this card is under way any more, neither into its own memory nor into another card's. Raises
        :class:`LinkDropped` if the prompt was given up elsewhere and nobody here has heard of it yet."""
        s = self.links
        with s.news:
            self.closed = True
            s.station.awake.set()
            end = time.monotonic() + float(seconds)
            while not (s.quiet if s.off or all(l.closed for l in s.values()) else self._idle()):
                left = end - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"{MARK}: link {self.src} -> {self.dst} is not through after {float(seconds):.1f} s" + s.waits_for())
                s.news.wait(min(left, 0.5))
            if s.off and not s.told:
                s.told = True
                raise LinkDropped(s.off)

    def _idle(self) -> bool:
        return self.out is None and self.come is None and all(x.sure for x in self.here.values())

    def _turn(self) -> bool:
        """On the station's thread -> has it anything to do?"""
        if self.sends:
            if self.out is None:
                if self.closed:
                    self.board.link[self.number, ENDED] = self.links.run
                return False
            if self.out.turn():
                with self.links.news:
                    self.out.sent.over, self.out = True, None
                    self.links.news.notify_all()
            return True
        if self.come is None:
            seq = self.seq + 1
            if int(self.board.link[self.number, OFFERED]) != _tag(self.links.run, seq):
                return False
            raw = json.loads(bytes(self.board.note[self.number]).split(b"\0")[0])
            p = Packet(*raw[:5], parts=tuple((k, tuple(s), d) for k, s, d in raw[5]))
            with self.links.news:
                self.seq, self.next, self.come = seq, p.piece + 1, _In(self, p, seq)
                self.links.news.notify_all()
        one = self.come
        if one.to is None:
            one.place = self.links._place(one.packet.piece, self)
            if one.place is None:
                return False
            one.lands(one.place.lay(one.packet.parts))
        was, sure = one.ready, one.turn()
        if one.ready and not was or sure:
            with self.links.news:
                if one.ready and not was:
                    self.here[one.packet.piece, one.packet.segment] = one
                if sure:
                    self.come = None
                    if one.given_back:
                        one.to = None
                self.links.news.notify_all()
        return True


class Links(Dict[int, Link]):
    """A card's ends of the links of one run, by the segment they lead to."""

    def __init__(self, station: "Station", run: int, places: Sequence[Any] = ()):
        super().__init__()
        self.station, self.run, self.places = station, int(run), [p if isinstance(p, Place) else Place(p) for p in places]
        self.news = threading.Condition()
        self.off, self.told, self.quiet, self.clear = "", False, False, False
        #: (number, sender) of the links whose packets others write into this card's memory
        self.guests: List[Tuple[int, int]] = []
        #: packets a link carries in this run, 0 = not known
        self.pieces = 0
        #: the memory others use on their way (:func:`window_bytes`), as long as they may
        self.window: Optional[torch.Tensor] = None
        #: packets whose parts were handed out before their bytes were compared
        self.unsure = 0
        self._last: Optional[List[Any]] = None

    def _place(self, piece: int, link: Link) -> Optional[Place]:
        """A free place for the piece that is offered on ``link``. The last free one is kept for the oldest piece that has yet to come to this card: it is the one everything else waits for."""
        with self.news:
            free = [p for p in self.places if p.left is not None and _through(p.left)]
            if not free or len(free) == 1 and any(l.next < piece for l in self.values() if not l.sends and l is not link):
                return None
            free[0].left = None
            return free[0]

    def sure(self, seconds: float = CLOSE_S) -> None:
        """Comes back when the bytes of everything that was handed out here have been compared with the sender's: what was computed of it may be kept for good then. Raises :class:`LinkDropped` if they are not the same,
        or the prompt was given up."""
        end = time.monotonic() + float(seconds)
        with self.news:
            while True:
                if self.off:
                    self.told = True
                    raise LinkDropped(self.off)
                if not self.unsure:
                    return
                left = end - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"{MARK}: {self.unsure} packet(s) are not compared after {float(seconds):.1f} s")
                self.news.wait(min(left, 0.05))

    def drop(self, why: str) -> None:
        self.told = True
        self.station.board.drop(self.station.card, self.run, str(why))
        self._given_up()
        self.station.awake.set()

    def _given_up(self) -> None:
        with self.news:
            self.off = self.off or self.station.board.over(self.run)
            self.news.notify_all()

    def waits_for(self) -> str:
        late = self.station.board.others(self.run) if not self.clear else []
        return f" (card(s) {late} still copy for a prompt before this one)" if late else ""

    def untouched(self) -> bool:
        """Does no other card write into this one's memory any more? (Its room can go back then: after a drop this may be later than :meth:`Link.close`, which speaks of this card's own copies.) A sender whose packets come
        into this card's places writes only where it is told to; one that uses its window for another card's is through when that one has the last piece, or he has closed his end."""
        b = self.station.board
        if self.off:
            over = self._alone()
            if over and self.quiet:
                self._leave()
            return over
        mine = {l.number: l for l in self.values()}
        return all(mine[i].closed and mine[i]._idle() if i in mine else int(b.link[i, ENDED]) == self.run or bool(self.pieces) and int(b.link[i, TAKEN]) == _tag(self.run, self.pieces) for i, _c in self.guests)

    def _turn(self) -> bool:
        st = self.station
        if not self.off and all(l.closed and l._idle() for l in self.values()):
            for l in self.values():
                if l.sends:
                    st.board.link[l.number, ENDED] = self.run
            if self.untouched():                             # (else a window of this card's is still in use)
                self._end()                                  # (before anybody is asked whether he is at the next run)
                return False
        if not self.off and st.board.over(self.run):
            self._given_up()
        if self.off:
            if self._last is None:                           # (no copy is launched from here on: this thread is the only one that does)
                self._last = [st.streams.event(k) for k in st.streams.own]
            if not _through(self._last):
                return True
            self._end()
            return False
        if not self.clear:
            if st.board.others(self.run):
                return True
            self.clear = True
        return any([l._turn() for l in self.values()])

    def tell(self, way_of: Callable[["Link"], str], why: str = "") -> None:
        """Of every link this card sends on: which way it goes, and what it has carried, for the one place that knows every way between the cards (``formhp_way_guard``), where the tree has it."""
        try:
            from flliper.srt import formhp_way_guard as guard
        except ImportError:
            return
        for l in self.values():
            if l.sends:
                try:
                    n, ms = sum(t[1] for t in l.took), sum(t[2] for t in l.took)
                    way = way_of(l)
                    guard.note("handoff", l.src, l.dst, way, n / ms / 1e6 if n and ms else None, why if way == "ram" else "")
                except Exception as exc:  # noqa: BLE001 -- an instrument
                    logger.warning("%s: the guard did not take %d -> %d: %s: %s", MARK, l.src, l.dst, type(exc).__name__, exc)

    def _end(self) -> None:
        self.tell(self.station.table.name)
        if not self.off and (said := self.text()):
            logger.info("%s run %d, card %d: %s", MARK, self.run, self.station.card, said)
        with self.news:
            for l in self.values():
                if l.out is not None:
                    l.out.keep, l.out.sent.over, l.out = {}, True, None
            if not self.off or self._alone():                # (given up, and another card may still write into this one's memory: whoever asks :meth:`untouched` until he does not gets it free then)
                self._leave()
            self.quiet = True                                # (last: who sees it finds nothing held)
            self.station.now = None
            self.station.board.card[self.station.card, BUSY] = 0
            self.news.notify_all()

    def _alone(self) -> bool:
        """Given up: has every card that writes into this one's memory stopped?"""
        return all(int(self.station.board.card[c, BUSY]) != self.run for _i, c in self.guests)

    def _leave(self) -> None:
        """The prompt is over and no copy into this card's memory is under way any more, its own or another card's: nothing here holds on to that memory, it can go back to the pool it is from. (What was handed out and is
        not done with stays until it is, unless the prompt was given up.)"""
        with self.news:
            for l in self.values() if self.off else ():
                for one in (*l.here.values(), *([l.come] if l.come is not None else [])):
                    one.to = one.place = None
                l.here.clear()
                l.come = None
            self.places, self.window = [], None

    def text(self) -> str:
        """What went out of this card, a link: MB a packet, GB/s, and through whose window; and what came with the sender's bytes."""
        said = []
        for l in self.values():
            if l.sends and l.took:
                n, ms = sum(t[1] for t in l.took), sum(t[2] for t in l.took)
                window = f", {l.turned} places of the window in card {l.host}'s room" if l.host >= 0 and l.turned else f", {l.turned} places of page-locked memory" if l.turned else ""
                said.append(f"{l.src} -> {l.dst} ({l.way}{window}) {len(l.took)} packets of {n / len(l.took) / 1e6:.0f} MB, {ms / len(l.took):.0f} ms each with the wait for a place, {n / max(1e-6, ms) / 1e6:.1f} GB/s")
            elif l.alike:
                said.append(f"from card {l.src} {l.seq} packets, both ends of all {l.alike} copies as on that card")
        return "; ".join(said)


class Station:
    """This process's part, made once at the boot: the board, the streams, the thread that launches every copy. ``copy(to, from, bytes)`` on the current stream; ``word`` = address of four bytes of this card."""

    def __init__(self, board: Board, card: int, reach: Optional[Reach] = None, table: Ways = Ways(), streams: Any = None, copy: Optional[Callable[[int, int, int], None]] = None,
                 word: int = 0, device: Any = None):
        self.board, self.card, self.reach, self.table, self.device = board, int(card), reach or Reach(), table, device
        self.streams, self.copy, self.word = streams or Streams(None), copy, word
        self.now: Optional[Links] = None
        self.awake, self.stop = threading.Event(), False
        self.reach.board = board
        thin = [n for _a, n in self.reach.own[1:-1] if n < CUT]
        if thin:                                             # (then a copy may lie over three of them)
            logger.warning("%s card %d: %d of its %d ranges are smaller than a copy of %d MiB, the least has %d B: what of a copy lies in the middle one is not compared", MARK, self.card, len(thin), len(self.reach.own),
                           CUT >> 20, min(thin))
        board.seen[self.card, : len(self.reach.own)] = np.array(self.reach.own, np.int64).reshape(-1, 2)
        board.card[self.card, SEEN] = len(self.reach.own)
        board.card[self.card, BUSY] = 0                      # (a process that starts has nothing under way)
        self.thread = threading.Thread(target=self._serve, name="formhp-pd-link", daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        if self.device is not None:
            torch.cuda.set_device(self.device)
        while not self.stop:                                 # (not in inference mode: whoever computes in a place gets its tensors from here)
            links = self.now
            if links is None:
                self.awake.wait()
                self.awake.clear()
                continue
            try:
                busy = links._turn()
            except Exception as exc:  # noqa: BLE001 -- the prompt goes another way; every card hears why
                if not links.off:
                    logger.exception("%s run %d is given up on card %d", MARK, links.run, self.card)
                self.board.drop(self.card, links.run, f"{type(exc).__name__}: {exc}")
                links._given_up()
                busy = True
            time.sleep(3e-5 if busy else 2e-4)

    def begin(self, run: int, places: Sequence[Any] = (), seconds: float = CLOSE_S) -> Links:
        """A run begins on this card: ``run`` is larger than any before."""
        end = time.monotonic() + float(seconds)
        while (was := self.now) is not None:                 # (whoever begins the next one without having closed this one has given it up)
            if not was.off and not all(l.closed for l in was.values()):
                was.drop("the next run begins")
            if time.monotonic() > end:
                raise LinkBroken(f"{MARK}: card {self.card} still copies for run {was.run} after {float(seconds):.1f} s")
            time.sleep(1e-4)
        words = self.board.card[self.card]
        if not 0 < run < 1 << 31 or int(words[LAST]) >= run:
            raise ValueError(f"{MARK}: run {run} behind run {int(words[LAST])}")
        words[LAST] = run
        words[BUSY] = run
        links = Links(self, run, places)
        why = self.board.over(run)
        if why:
            words[BUSY] = 0
            raise LinkDropped(why)
        return links

    def close(self) -> None:
        """The process ends."""
        self.stop = True
        self.awake.set()
        self.thread.join(1.0)


# ---- a plan's links ---------------------------------------------------------------------------------------------------------------------------------------
def crossings(cut: Sequence[Any], home: int = 0) -> Dict[int, Tuple[int, int]]:
    """segment -> (sender, receiver) for every hand-over between two cards; ``len(cut)`` = what the last segment gives home."""
    ranks = [home] + [int(s.rank) for s in cut] + [home]
    return {i: (a, b) for i, (a, b) in enumerate(zip(ranks, ranks[1:])) if a != b}


def _places(each: Sequence[Tuple[str, int]], card: int) -> int:
    """Of a card's window for the links with the ways ``each``."""
    return sum({VIA: VIA_RING, PULL: ODD}.get(w, 0) for w, h in each if h == card)


def window_bytes(plan: Any, card: int, table: Ways, home: int = 0) -> int:
    """Of the region ``window`` in the card's room, for the length of a prompt; 0 = it needs none."""
    return CUT * _places(table.of(list(crossings(plan.cut, home).values()), {home, *(int(s.rank) for s in plan.cut)}), card)


def rings(each: Sequence[Tuple[str, int]], ram: int) -> List[Tuple[int, int, int]]:
    """[(the card whose window it is or -1 for the RAM, first place, places)] of the links with the ways ``each`` (:meth:`Ways.of`): a pull has :data:`ODD` places for its odd parts, a link through a window
    :data:`VIA_RING`, those through the RAM share its ``ram`` places."""
    whole, odd = sum(w == RAM for w, _h in each), sum(w == PULL and h < 0 for w, h in each)
    share = min(RAM_RING, (ram - ODD * odd) // whole) if whole else 0
    if ram < ODD * odd or whole and share < 2:
        raise RuntimeError(f"{MARK}: {ram} places in the RAM for {whole} link(s) through it and {odd} beside it")
    at, out = {}, []
    for w, c in each:
        n = {PUSH: 0, PULL: ODD, VIA: VIA_RING, RAM: share}[w]
        out.append((c, at.get(c, 0), n))
        at[c] = at.get(c, 0) + n
    return out


def links(plan: Any, rank: int, rooms: Any, shared: Station, *, run: int, pieces: int = 0, home: int = 0) -> Links:
    """This card's ends of the plan's links for the prompt number ``run`` (``StageOrder.prompt``), by the segment they lead to. ``rooms`` = this card's room: its region ``streams`` is the place a piece comes to, or several (none:
    every :meth:`Link.get` says where to), its region ``window`` (:func:`window_bytes`) others
    hand theirs over in; or a list of places, each a tensor of bytes or several. ``shared`` = this process's :class:`Station`; ``pieces`` = how many the
    prompt has (a card that lends a window is through with it after the last one, not only when the sender closes his end)."""
    cross, b = crossings(plan.cut, home), shared.board
    if len(cross) > b.links:
        raise RuntimeError(f"{MARK}: {len(cross)} hand-overs, the board has room for {b.links}")
    each = shared.table.of(list(cross.values()), {home, *(int(s.rank) for s in plan.cut)})
    ring, need = rings(each, b.places), CUT * _places(each, rank)
    named = rooms is not None and not isinstance(rooms, (list, tuple))
    places = rooms["streams"] if named and "streams" in rooms else () if named else rooms or ()
    places = list(places) if isinstance(places, (list, tuple)) else [places]
    window = rooms["window"] if named and "window" in rooms else None
    if need and (window is None or int(window.numel()) < need or not shared.reach.shows(int(window.data_ptr()), need)):
        raise RuntimeError(f"{MARK}: card {rank} is to open a window of {need >> 20} MiB, its room has " + ("none" if window is None else f"one of {int(window.numel()) >> 20} MiB, or the others do not see it"))
    out = shared.begin(run, places)
    out.pieces = int(pieces)
    for number, ((s, (a, c)), (way, _host), at) in enumerate(zip(cross.items(), each, ring)):
        if rank in (a, c):
            out[s] = Link(out, number, a, c, way, *at)
        if rank != a and (rank == c and way == PUSH or at[0] == rank and at[2]):               # (also beside a pull: its odd parts may go through a third card's window)
            out.guests.append((number, a))
    if need:
        out.window = window
        b.card[rank, WINDOW] = int(window.data_ptr())
        b.card[rank, OPEN] = run
    out.tell(shared.table.name, "no card is seen by both, and no window either of them reaches")
    if out:
        shared.now = out
        shared.awake.set()
    else:
        out.quiet, out.places = True, []
        b.card[rank, BUSY] = 0
    return out


# ---- bytes ------------------------------------------------------------------------------------------------------------------------------------------------
def unseen(table: Ways, cards: int, home: int = 0) -> str:
    """For the log, "" = nothing to say: the partner cards the main card does not see. The pipeline goes on without: what they hand on goes through the window of one it sees."""
    some = [c for c in range(cards) if c != home and c not in table.windows]
    return f"the main card does not see card(s) {some}: nobody opens a window in their rooms, what cannot go straight goes through " + (f"those of cards {list(table.windows)}" if table.windows else "page-locked memory") + ", which is slower" if some else ""


def host_bytes(cards: int = 5, hand_overs: int = 8) -> int:
    """Page-locked memory of all links together, once for the server."""
    return Board.nbytes(cards, hand_overs, RAM_PLACES)


def card_bytes(plan: Any, packet: Callable[[int], int], places: int = 1, home: int = 0) -> Dict[int, int]:
    """rank -> bytes its places take, without the window. ``packet(segment)`` = :func:`place_bytes` of the largest packet into it. The home card has none, it says itself where a piece comes; the four bytes of the read
    behind a push stand in a block of the allocator's that is there anyway."""
    cross, out = crossings(plan.cut, home), {int(s.rank): 0 for s in plan.cut}
    for s, (_a, b) in cross.items():
        if b != home:
            out[b] = max(out[b], places * int(packet(s)))
    return out


# ---- the boot ---------------------------------------------------------------------------------------------------------------------------------------------
def open_station(path: str, card: int, device: Any, reach: Reach, table: Ways, *, cards: int = 5, hand_overs: int = 8, home: int = 0,
                 made: Callable[[], None] = lambda: None) -> Station:
    """At the boot, in every process, before the card's first round: page-locking memory and making streams wait for an idle card. The home card's process makes the memory, the others look for it once ``made()`` (a
    barrier of all processes) has come back."""
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
    from flliper.srt.layers.moe.formhp_formstore import PinnedBlock

    dims = (int(cards), int(hand_overs), RAM_PLACES)
    n, block, board, end = Board.nbytes(*dims), None, None, time.monotonic() + BOOT_S
    if card == home:
        if os.path.exists(path):
            os.unlink(path)
        block = PinnedBlock(n, shm_path=path)                # (a new file: zeros)
        board = Board(block.t, dims)
    made()
    while board is None:
        try:
            block = block or PinnedBlock.attach(path, os.path.getsize(path) or 1 << 62)
            board = Board(block.t)
        except Exception as exc:  # noqa: BLE001 -- not there yet, or not finished
            if time.monotonic() > end:
                raise RuntimeError(f"{MARK}: card {card} finds no board at {path}: {type(exc).__name__}: {exc}") from exc
            time.sleep(0.05)
    if not block.pinned:
        raise RuntimeError(f"{MARK}: {n >> 20} MiB are not page-locked in the process of card {card} (code {block.pin_rc})")
    device, cuda = torch.device(device), bb._Cuda()
    word = torch.zeros(1, dtype=torch.int32, device=device)
    copy = lambda to, at, k: cuda.memcpy_async(int(to), int(at), int(k), int(torch.cuda.current_stream(device).cuda_stream))                               # noqa: E731
    st = Station(board, card, reach, table, Streams(device), copy, int(word.data_ptr()), device)
    st.keep = (block, word)
    for k in st.streams.own:                                 # one small copy each way on every stream, while nobody computes
        st.streams.do(k, lambda: (copy(int(board.text[card].ctypes.data), int(word.data_ptr()), 4), copy(int(word.data_ptr()), int(board.text[card].ctypes.data), 4)) and None)
    st.streams.synchronize()
    logger.info("%s card %d: ready, %d MiB page-locked for all cards together, %s, windows in the rooms of %s", MARK, card, n >> 20,
                {f"{a}->{b}": w for (a, b), w in sorted(table.direct.items()) if card in (a, b)}, list(table.windows))
    if card == home and (why := unseen(table, int(cards), home)):
        logger.warning("%s %s", MARK, why)
    return st


def board_path(lanes_path: str) -> str:
    return str(lanes_path) + "-pd-link"


def here(cpu_group: Any, lanes_path: str, rank: int, device: Any, paths: Any, mods: Mapping[int, Any], ranks: Sequence[int], *, home: int = 0) -> Station:
    """This process's station, out of what stands since the boot: ``paths`` = ``lanes.paths`` (None: nobody sees anybody, everything goes through the RAM), ``mods`` = {layer: the module or stand-in whose arena was born in
    one allocation} of a partner card, ``ranks`` = the rank behind every seat. COLLECTIVE over ``cpu_group``, in front of the first round."""
    import torch.distributed as dist

    own = {int(l): (int(m._formhp_direct_arena.handle[0]), int(m._formhp_direct_arena.handle[2])) for l, m in mods.items()} if rank != home and paths is not None else {}
    reach = card_reach(paths, own, ranks) if paths is not None else Reach()
    return open_station(board_path(lanes_path), rank, device, reach, ways(paths, ranks, home), cards=1 + max([home, *ranks]), home=home,
                        made=lambda: dist.barrier(group=cpu_group))
