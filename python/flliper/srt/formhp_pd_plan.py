# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the plan: which card computes which blocks of a long prompt, in pieces of how many tokens, and whether that beats today's way.

Today every block's experts are spread over all cards and each waits for the slowest. As a pipeline a card computes whole blocks alone, the prompt's pieces run through the cards one behind the other, and nothing
is waited for inside a block. What decides is arithmetic over three kinds of numbers, none of them a constant of this file: bytes (the model's adapter, the cards' tables), measured rates (:class:`Rates`), and the
prompt's length.

Three things a plan has to respect, each paid for once with days on the predecessor (formhp_pf2b, the Qwen's):

* every expert exists ONCE, on a card or in RAM. The pipeline moves none of them: a stage computes with those that stand on its card where they stand, and has every other one come into its ring once a piece, out of
  the RAM or straight from the card it stands on. So nothing has to be put back, whenever a prompt ends; and what a stage works in is the room beside the card's experts.
* what comes in a piece is the same for short and long pieces: the RAM's one link (:attr:`Machine.uplink`) and the card's own bound the pace of short ones.
* the first piece passes every card before the last one works, and the last one works after the first is done: pieces that are long for the prompt cost more there than they save.

The blocks go through the cards in their order, a card may have several runs of them: what only one card can compute (a source of compressed rows with its search through the whole prompt) stays there, the
blocks between go where they are cheapest. :func:`best` climbs from "home computes all" by giving a run of blocks to another card as long as the prompt's time (:func:`seconds`) falls."""

from __future__ import annotations

import bisect
import itertools
import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

GIB = 1 << 30


@dataclass(frozen=True)
class Block:
    """One block of the model as a middle piece of a prompt meets it."""
    experts: int                                             # 0 = a block without routed experts
    per_token: int                                           # experts a token asks
    kind: str = "block"                                      # the rates' name of its dense part
    dense_bytes: int = 0                                     # of its other weights on a stage card
    only: Tuple[int, ...] = ()                               # the ranks that can compute it; () = all


@dataclass(frozen=True)
class Model:
    blocks: Tuple[Block, ...]                                # those a middle piece runs through, in order
    expert_bytes: int
    token_bytes: int                                         # what goes from card to card, a token
    work_bytes: int                                          # what a stage has to have room for, a token of the piece
    work_fixed: int = 0                                      # ... and whatever the piece is
    tail: int = 1                                            # tokens at a prompt's end that are computed today's way
    unit: int = 1                                            # a piece is a multiple of it
    carry: Callable[[int, int], int] = lambda block, at: 0   # bytes beside the streams a card hands on in front of ``block`` once ``at`` tokens are through

    @property
    def experts(self) -> int:
        return sum(b.experts for b in self.blocks)


@dataclass(frozen=True)
class Card:
    rank: int
    label: str                                               # the rates' name of its kind
    room: int                                                # bytes beside its experts for a stage
    link: float                                              # GB/s of its own link
    stage: bool = True                                       # False: it computes no block, the others read its experts


@dataclass(frozen=True)
class Machine:
    cards: Tuple[Card, ...]                                  # the first one is home: it feeds the pieces, the state ends on it
    uplink: float                                            # GB/s of all cards together out of the RAM
    held: Mapping[Tuple[int, int], int] = field(default_factory=dict)       # (rank, block) -> experts of the block that stand on the card
    straight: Mapping[Tuple[int, int], float] = field(default_factory=dict)  # (reader, source) -> GB/s of the cards that read each other's experts; every other pair goes through the RAM


#: prompts that say how long the cards take; what was held for right before the first of them stands among them twice
SEEN = 5


def middle(seen: List[float]) -> float:
    """The middle one of the last :data:`SEEN` values, all others go."""
    del seen[:-SEEN]
    return float(statistics.median(seen))


class Rates:
    """Measured times. ``dense[(card label, block kind)]`` = [(rows, ms)], ``experts[label]`` = [(rows an expert, µs a row and expert)]; between two points a straight line, beyond them the nearest one's rate.
    A stage's own clock corrects them while the server runs (:meth:`note`)."""

    def __init__(self, dense: Mapping[Tuple[str, str], Sequence[Tuple[float, float]]], experts: Mapping[str, Sequence[Tuple[float, float]]], depth: Optional[Mapping[Tuple[str, str], float]] = None,
                 slow: Optional[Mapping[str, float]] = None):
        self.dense = {k: sorted((float(a), float(b)) for a, b in v) for k, v in dense.items()}
        self.experts = {k: sorted((float(a), float(b)) for a, b in v) for k, v in experts.items()}
        self.depth = dict(depth or {})                       # ms a million (row x token before it): what looks through the whole prompt
        self.scale: Dict[str, float] = {}
        #: what the scale would have had to be for each of the last prompts, by the kind of card (:meth:`note`)
        self.seen: Dict[str, List[float]] = {}
        #: how many times as long as its link needs a card's experts take to come (of the kinds of cards where that has been measured)
        self.slow: Dict[str, float] = dict(slow or {})

    @staticmethod
    def _at(points: Sequence[Tuple[float, float]], x: float, through_zero: bool) -> float:
        xs = [p[0] for p in points]
        i = bisect.bisect_left(xs, x)
        if i == 0:
            return points[0][1] * (x / xs[0] if through_zero else 1.0)
        if i == len(xs):
            return points[-1][1] * (x / xs[-1] if through_zero else 1.0)
        (a, u), (b, v) = points[i - 1], points[i]
        return u + (v - u) * (x - a) / (b - a)

    def knows(self, label: str, blocks: Iterable[Block]) -> bool:
        return label in self.experts and all((label, b.kind) in self.dense for b in blocks)

    def ms(self, label: str, b: Block, rows: int, at: int = 0) -> float:
        """One card's time for one block and ``rows`` tokens of a prompt of which ``at`` are through, every expert at hand."""
        t = self._at(self.dense[(label, b.kind)], rows, True) + self.depth.get((label, b.kind), 0.0) * rows * at / 1e6
        if b.experts:
            asked = rows * b.per_token
            t += asked * self._at(self.experts[label], asked / b.experts, False) / 1e3
        return t * self.scale.get(label, 1.0)

    def turn(self, label: str, compute: float, come: float) -> float:
        """ms of a card's turn that computes for ``compute`` (:meth:`ms` of its blocks) and whose experts need its links for ``come``. It goes on with those that are there while others are on their way: the longer of the two
        counts, and where one is about as long as the other some of that on top. A piece of fewer tokens has as many experts to wait for: 3.0 s on a 5090 for 20 000, 3.6 for 32 500."""
        if label not in self.slow:
            return max(compute, come)
        return (compute ** 4 + (come * self.slow[label] * self.scale.get(label, 1.0)) ** 4) ** 0.25

    def note(self, label: str, planned_ms: float, took_ms: float) -> None:
        """What a stage took against what it was priced at. The middle one of the last prompts counts (:func:`middle`): one that was held up by whatever it was moves nothing by itself."""
        if planned_ms > 0 and took_ms > 0:
            now = self.scale.get(label, 1.0)
            seen = self.seen.setdefault(label, [now, now])
            seen.append(min(4.0, max(0.25, now * took_ms / planned_ms)))
            self.scale[label] = middle(seen)


@dataclass(frozen=True)
class Segment:
    rank: int
    first: int
    end: int


@dataclass(frozen=True)
class Plan:
    cut: Tuple[Segment, ...]                                 # in the order of the blocks
    width: int                                               # tokens of a piece at the most
    seconds: float = 0.0
    parts: Mapping[str, float] = field(default_factory=dict)

    def mine(self, rank: int) -> List[int]:
        return [b for s in self.cut if s.rank == rank for b in range(s.first, s.end)]

    def card_of(self, block: int) -> int:
        return next(s.rank for s in self.cut if s.first <= block < s.end)

    def text(self) -> str:
        return " | ".join(f"card {s.rank} [{s.first}, {s.end})" for s in self.cut)


def piece_seconds(dense: Sequence[float], own: Sequence[int], come: Sequence[int], expert: float, load: float, wave: int, ring: int) -> float:
    """One card alone and one piece, wave by wave (all times in ms, the answer in s): a loader fills a ring of ``ring`` places, ``load`` an expert, as soon as the compute has emptied them; the compute takes a
    block's ``dense`` part, during which nothing leaves the ring, the block's ``own`` experts and then those that ``come``, ``expert`` each. (19 684 tokens: 4.88 and 4.53 s for a ring of 128
    and 160; measured 5.03 and 4.88.)"""
    t = loaded = 0.0
    done: List[float] = []
    turns = max(1, ring // wave)
    for d, o, c in zip(dense, own, come):
        t += d + o * expert
        while c > 0:
            w, i = min(wave, c), len(done)
            loaded = max(loaded, done[i - turns] if i >= turns else 0.0) + w * load
            t = max(t, loaded) + w * expert
            done.append(t)
            c -= w
    return t / 1e3


def line_ms(dense: Sequence[float], own: Sequence[float], come: Sequence[float], expert: float, load: float, wave: int, ring: int, stay: int, pieces: int) -> Tuple[float, float]:
    """One card and ``pieces`` pieces over its blocks, as :func:`piece_seconds` has one, with ``stay`` places that do not turn (``formhp_pd_supply``, WHO STAYS): the blocks share them alike, whoever comes into one comes with the first
    piece, waits for no place, and is there for all later ones. ``come`` = experts of a block that are not on the card. -> (ms of all pieces, ms of them the card stood for experts). (Seven pieces of 32 319 tokens, 128 places
    that turned and 147 that did not: stood 1 554 ms, measured 1 378.)"""
    n, turns = len(dense), max(1, ring // wave)
    keep = [min(float(c), stay / n) for c in come]
    t = loaded = stood = 0.0
    done: List[float] = []
    for p in range(pieces):
        for d, o, c, k in zip(dense, own, come, keep):
            t += d + o * expert
            if p:
                t += k * expert
            elif k:                                          # (sent for in front of the block's others)
                loaded += k * load
                stood += max(0.0, loaded - t)
                t = max(t, loaded) + k * expert
            rest = c - k
            while rest > 1e-9:
                w, i = min(float(wave), rest), len(done)
                loaded = max(loaded, done[i - turns] if i >= turns else 0.0) + w * load
                stood += max(0.0, loaded - t)
                t = max(t, loaded) + w * expert
                done.append(t)
                rest -= w
    return t, stood


def share(places: int, dense: Sequence[float], own: Sequence[float], come: Sequence[float], expert: float, load: float, wave: int, pieces: int, near: float = 0.005, slower: float = 1.25) -> Tuple[int, int]:
    """(places that turn, places that stay) of a card's ``places``, by the least time (:func:`line_ms`). Those that turn have the next experts come while a block's dense part is computed; those that stay save copies.

    The time with the link as it was measured and with one a quarter slower, both together: by the first alone the shortest ring that is enough is taken, and with a link 15 % slower the card stands again (four pieces of 25 600 tokens,
    392 places: 192 + 200, 0.33 s; 256 + 136, none). Of two that take the same (``near``) the one with more that stay: a copy less for the other cards' links, too."""
    most = max(2, min(places, int(sum(come)) + wave - 1) // wave)
    took = {r * wave: sum(line_ms(dense, own, come, expert, load * q, wave, r * wave, places - r * wave, pieces)[0] for q in (1.0, slower)) for r in range(2, most + 1)}
    best = min(took.values())
    ring = min(r for r, ms in took.items() if ms <= best * (1.0 + near))
    return ring, max(0, places - ring)


def runs(owner: Sequence[int]) -> Tuple[Segment, ...]:
    out: List[Segment] = []
    for b, r in enumerate(owner):
        if out and out[-1].rank == r:
            out[-1] = Segment(r, out[-1].first, b + 1)
        else:
            out.append(Segment(r, b, b + 1))
    return tuple(out)


def comes(model: Model, machine: Machine, rank: int, block: int) -> Tuple[int, int, float]:
    """(experts out of the RAM, experts straight from another card, ms the card's own link needs for all of them) of a piece for this block on this card."""
    size, link = model.expert_bytes / 1e6, next(c.link for c in machine.cards if c.rank == rank)            # MB / (GB/s) = ms
    at = {c.rank: machine.held.get((c.rank, block), 0) for c in machine.cards}
    far = {r: n for r, n in at.items() if r != rank and (rank, r) in machine.straight}
    ram = model.blocks[block].experts - at.get(rank, 0) - sum(far.values())
    return ram, sum(far.values()), ram * size / link + sum(n * size / min(link, machine.straight[(rank, r)]) for r, n in far.items())


def pieces(tokens: int, width: int, unit: int = 1) -> List[int]:
    """The pieces of a prompt: as few as ``width`` allows, one as long as the other but for a unit."""
    units = int(tokens) // unit
    k = -(-units * unit // int(width))
    return [(units * (i + 1) // k - units * i // k) * unit for i in range(k)] if k else []


class _Costs:
    """Of every card and block, for pieces of one width: ms at a prompt's beginning, ms more a token in front of the piece, ms of the card's link, ms of the RAM's."""

    def __init__(self, model: Model, machine: Machine, rates: Rates, width: int):
        n, size = len(model.blocks), model.expert_bytes / 1e6
        self.model, self.cards, self.width = model, {c.rank: c for c in machine.cards}, width
        self.at, self.more, self.link, self.ram = ({} for _ in range(4))
        for c in machine.cards:
            if not c.stage or not rates.knows(c.label, model.blocks):
                continue
            here = [comes(model, machine, c.rank, b) for b in range(n)]
            self.at[c.rank] = np.array([rates.ms(c.label, b, width) for b in model.blocks])
            self.more[c.rank] = np.array([(rates.ms(c.label, b, width, 100000) - rates.ms(c.label, b, width)) / 1e5 for b in model.blocks])
            self.link[c.rank] = np.array([h[2] for h in here])
            self.ram[c.rank] = np.array([h[0] * size / machine.uplink for h in here])

    def hand_over(self, a: int, b: int, block: int, at: int) -> float:
        return (self.width * self.model.token_bytes + self.model.carry(block, at)) / 1e6 / min(self.cards[a].link, self.cards[b].link)


def seconds(costs: _Costs, owner: Sequence[int], tokens: int, first: int = 0, unit: int = 1) -> Tuple[float, Dict[str, float]]:
    """(seconds, their parts) of ``tokens`` tokens behind the ``first``: one piece through all cards, then a piece whenever the busiest card, or the RAM's link, is through with one."""
    todo, own = pieces(tokens, costs.width, unit), np.asarray(owner)
    at = first + np.cumsum([0] + todo[:-1])
    ram = sum(float(costs.ram[r][own == r].sum()) for r in costs.ram)
    pace, share = np.full(len(todo), ram), {}
    cut = runs(owner)
    over = [costs.hand_over(x.rank, y.rank, y.first, first) for x, y in zip(cut, cut[1:])]
    for r in costs.at:
        mine = own == r
        if not mine.any():
            continue
        busy = costs.at[r][mine].sum() + costs.more[r][mine].sum() * at + sum(o for o, y in zip(over, cut[1:]) if y.rank == r)
        busy = np.maximum(busy, float(costs.link[r][mine].sum()))
        share[f"card{r}_s"] = float(busy.mean()) / 1e3
        pace = np.maximum(pace, busy)
    through = sum(max(float((costs.at[s.rank] + costs.more[s.rank] * at[0])[s.first: s.end].sum()), float(costs.link[s.rank][s.first: s.end].sum())) for s in cut) + sum(over)
    return (max(through, float(pace[0])) + float(pace[1:].sum())) / 1e3, {"pieces": float(len(todo)), "pace_s": float(pace.mean()) / 1e3, "through_s": through / 1e3, "ram_link_s": ram / 1e3, **share}


# ---- a line of cards with one place each ------------------------------------------------------------------------------------------------------------------------
def beats(cut: Sequence[Segment], home: int = 0, lag: int = 0) -> List[int]:
    """Of every segment how many beats behind the piece's first it is computed: as many as other cards than home have had the piece by then. ``lag`` = a bit for each of home's segments behind its first one: a beat more
    from there on (home does something else while a partner card is still at the piece; it needs a second place there, or the next piece waits)."""
    out, n, bit = [], 0, 0
    for i, seg in enumerate(cut):
        if seg.rank == home and i and cut[i - 1].rank != home:
            n += lag >> bit & 1
            bit += 1
        out.append(n)
        n += seg.rank != home
    return out


def flow(cut: Sequence[Segment], busy: Sequence[Sequence[float]], over: Sequence[float], home: int = 0, hold: int = 1, alone: Sequence[int] = (), places: int = 1, lag: int = 0,
         ready: Sequence[float] = ()) -> Tuple[float, Dict[int, float]]:
    """Walks a prompt through the line as the cards do it (``formhp_pd_stage.turns``): (ms until the last piece is through, ms every card computed). ``busy[k][s]`` = ms of piece k in segment s, ``over[s]`` = of its way
    into segment s from another card. A partner card has ``places`` places: a piece is computed in one and leaves it when the next card has it; home fetches a piece when it is its turn, and holds ``hold`` that wait for a
    place; of the cards ``alone`` one computes at a time. ``ready[s]`` = when the first piece may be through segment s at the soonest: its experts come meanwhile. Raises RuntimeError where the line stands still: whether it does
    goes by the order and the places alone, whatever the times are."""
    n, at, own = len(busy), beats(cut, home, lag), {seg.rank: 0.0 for seg in cut}
    turns = {r: sorted(((k, s) for k in range(n) for s, seg in enumerate(cut) if seg.rank == r), key=lambda t: (t[0] + at[t[1]], -t[1])) for r in own}
    nxt, free, work = dict.fromkeys(own, 0), dict.fromkeys(own, 0.0), dict.fromkeys(own, 0.0)
    done: Dict[Tuple[int, int], float] = {}                  # computed
    here: Dict[Tuple[int, int], float] = {}                  # arrived in front of a segment
    place = {s: [0.0] * int(places) for s, seg in enumerate(cut) if seg.rank != home}          # the free ones: since when
    leaves: List[Tuple[int, int]] = []                       # computed, waits for the next card's place
    out: List[float] = []                                    # when home's pieces had arrived at the next cards
    aside = 0.0
    while True:
        moved = False
        for k, s in sorted(leaves):
            if place[s] and (not k or (k - 1, s) in here):   # (pieces come in their order: there is one way in)
                since = min(place[s])
                place[s].remove(since)
                begins = max(done[k, s - 1], since)
                here[k, s] = begins + over[s]
                leaves.remove((k, s))
                if cut[s - 1].rank == home:
                    out.append(here[k, s])
                else:
                    place[s - 1].append(here[k, s])
                moved = True
        for r, todo in turns.items():
            if nxt[r] >= len(todo):
                continue
            k, s = todo[nxt[r]]
            if r == home:
                if s and cut[s - 1].rank != home and (k, s - 1) not in done:
                    continue
                waits = sum(1 for _k, q in leaves if cut[q - 1].rank == home)
                if waits > hold:
                    continue
                gone = sorted(out)
                begins = max(free[r], done.get((k, s - 1), 0.0), gone[-(hold - waits) - 1] if len(gone) > hold - waits else 0.0)
                if s and cut[s - 1].rank != home:            # (it fetches the piece first, and computes when it is here)
                    begins += over[s]
                    place[s - 1].append(begins)
            else:
                if (k, s) not in here:
                    continue
                begins = max(free[r], here[k, s], aside if r in alone else 0.0)
            done[k, s] = free[r] = begins + busy[k][s] if k or not ready else max(begins + busy[k][s], ready[s])
            work[r] += busy[k][s]
            aside = done[k, s] if r in alone else aside
            nxt[r] += 1
            if s + 1 < len(cut) and cut[s + 1].rank != home:
                leaves.append((k, s + 1))
            moved = True
        if not moved:
            break
    if len(done) < n * len(cut):
        raise RuntimeError(f"a line that stands still: {[tuple(x) if isinstance(x, tuple) else (x.rank, x.first, x.end) for x in cut]}, {n} pieces")
    return done[n - 1, len(cut) - 1], work


def with_lag(cut: Sequence[Segment], busy: Sequence[Sequence[float]], over: Sequence[float], home: int = 0, hold: int = 1, alone: Sequence[int] = (), places: int = 1,
             lags: Optional[Sequence[int]] = None, ready: Sequence[float] = ()) -> Tuple[float, Dict[int, float], int]:
    """:func:`flow` with the lag that is fastest (of ``lags``, None = of all): (ms, ms a card, the lag). With one place a card there is none that helps."""
    chains, found = sum(x.rank != home and y.rank == home for x, y in zip(cut, cut[1:])), None
    for lag in (range(1 << chains) if lags is None else lags) if places > 1 else (0,):
        try:
            took, work = flow(cut, busy, over, home, hold, alone, places, lag, ready)
        except RuntimeError:                                 # (it would stand still)
            continue
        if found is None or took < found[0]:
            found = took, work, lag
    if found is None:
        raise RuntimeError(f"a line that stands still whatever its order: {[(x.rank, x.first, x.end) for x in cut]}, {len(busy)} pieces, {places} place(s) a card")
    return found


def lines(model: Model, machine: Machine, load: Callable[[int, int], float]) -> List[Tuple[Segment, ...]]:
    """The cuts worth a walk: every partner card that computes has one run of blocks, in the stretches between blocks that only home computes; there the partner cards' runs come first and home's rest behind them (its next
    own block follows), and the last block is home's. ``load(rank, block)`` = ms of a piece. A line goes at the pace of its busiest card, so the runs are as long as one pace allows each card, for every pace that makes a
    difference; where a stretch is too short, whoever has most gives a block back. Of two cards alike only one order."""
    home, n = machine.cards[0].rank, len(model.blocks)
    may = [not b.only or any(r != home for r in b.only) for b in model.blocks]
    may[-1] = False                                          # (the prompt's state ends on home)
    gaps, b = [], 0
    while b < n:
        e = b
        while e < n and may[e]:
            e += 1
        if e > b:
            gaps.append((b, e))
        b = e + 1
    cards = [c for c in machine.cards[1:] if c.stage]
    most = max((e - b for b, e in gaps), default=0)
    if len(cards) > sum(e - b for b, e in gaps):
        return []
    a_block = {c.rank: max(load(c.rank, b) for g in gaps for b in range(*g)) for c in cards}
    like = {c.rank: (c.label, round(c.link, 1)) for c in cards}
    orders, seen, out = [], set(), {}
    for some in itertools.permutations([c.rank for c in cards]):
        if tuple(like[r] for r in some) not in seen:
            seen.add(tuple(like[r] for r in some))
            orders.append(some)
    paces = sorted({k * ms for ms in a_block.values() for k in range(1, most + 1)})
    for counts in itertools.product(range(len(cards) + 1), repeat=len(gaps)):
        if sum(counts) != len(cards) or any(c > e - b for c, (b, e) in zip(counts, gaps)):
            continue
        for order in orders:
            for pace in paces:
                owner, who = [home] * n, iter(order)
                for (b, e), c in zip(gaps, counts):
                    mine = [next(who) for _ in range(c)]
                    long = {r: max(1, int(pace / a_block[r] + 1e-6)) for r in mine}
                    while sum(long.values()) > e - b:
                        r = max((r for r in mine if long[r] > 1), key=lambda r: long[r] * a_block[r])
                        long[r] -= 1
                    for r in mine:
                        owner[b: b + long[r]] = [r] * long[r]
                        b += long[r]
                out[tuple(owner)] = runs(owner)
    return list(out.values())


def best_line(model: Model, machine: Machine, rates: Rates, first: int, cut_into: Callable[[int], Sequence[Tuple[int, int, int]]], widths: Sequence[int], alone: Sequence[int] = (), hold: int = 1,
              refill: Callable[[int, int], float] = lambda _rank, _width: 0.0, only: Optional[Sequence[Segment]] = None, places: int = 1,
              start: Callable[[int], float] = lambda _tokens: 0.0) -> Optional[Plan]:
    """The fastest line for a prompt: every cut of :func:`lines` (or ``only``) and every width, walked by :func:`flow`; those whose busiest card alone takes longer than the best found are not walked. ``cut_into(width)`` = the
    prompt's pieces, () = not that wide; the plan's ``width`` is that of its longest piece, ``parts["asked"]`` the one that cuts the prompt like this. ``refill(rank, width)`` = s a card needs behind its last piece until its experts are home: what of it lies behind the prompt's last piece counts. None = no card's rates are known. ``start(tokens)`` = ms home stands in its first turn before it can compute a first piece of so many tokens."""
    home, size, uplink = machine.cards[0].rank, model.expert_bytes / 1e6, machine.uplink
    label = {c.rank: c.label for c in machine.cards}
    if any(not rates.knows(c.label, [b for b in model.blocks if not b.only or c.rank in b.only]) for c in machine.cards if c.stage):
        return None
    found: Optional[Plan] = None
    best: Dict[int, Tuple[int, ...]] = {}
    for width in widths:
        pieces = cut_into(width)
        if not pieces:
            continue
        n, ranks = max(p[1] for p in pieces), [c.rank for c in machine.cards if c.stage]
        ms = {(r, b): [rates.ms(label[r], model.blocks[b], p[1], p[0]) for p in pieces] for r in ranks for b in range(len(model.blocks)) if not model.blocks[b].only or r in model.blocks[b].only}
        come = {(r, b): comes(model, machine, r, b) for r, b in ms}
        whole = {q: sum(v) for q, v in ms.items()}
        links = {c.rank: c.link for c in machine.cards}
        all_ = [tuple(only)] if only is not None else lines(model, machine, lambda r, b: whole[r, b] / len(pieces))
        best = best if only is not None else {}

        def least(cut: Sequence[Segment]) -> float:
            load: Dict[int, float] = {}
            for seg in cut:
                load[seg.rank] = load.get(seg.rank, 0.0) + sum(max(whole[seg.rank, b], 0.0) for b in range(seg.first, seg.end))
            pair = sum(load.get(r, 0.0) for r in alone)
            return max(max(load.values()), pair)

        for bound, i in sorted((least(cut), i) for i, cut in enumerate(all_)):
            if found is not None and bound / 1e3 >= found.seconds:
                break
            cut = all_[i]
            busy = [[rates.turn(label[seg.rank], sum(ms[seg.rank, b][k] for b in range(seg.first, seg.end)), sum(come[seg.rank, b][2] for b in range(seg.first, seg.end))) for seg in cut] for k in range(len(pieces))]
            late = start(pieces[0][1]) if cut[0].rank == home else 0.0
            busy[0][0] += late
            over = [0.0] + [(n * model.token_bytes + model.carry(y.first, 0)) / 1e6 / min(links[x.rank], links[y.rank]) for x, y in zip(cut, cut[1:])]
            took, work, lag = with_lag(cut, busy, over, home, hold, alone, places, best.get(i))
            best.setdefault(i, (lag, 0))                     # (the lag that serves one width serves the others)
            ram = sum(come[seg.rank, b][0] for seg in cut for b in range(seg.first, seg.end)) * size / uplink                                # (ms a piece the one link out of the RAM is busy)
            through = sum(busy[0]) + sum(over)
            s = max(took, max(through, ram) + (len(pieces) - 1) * ram) / 1e3
            tail = 0.0
            for r in ranks:
                if r != home and any(seg.rank == r for seg in cut):
                    behind = sum(busy[-1][j] + over[j] for j in range(max(j for j, seg in enumerate(cut) if seg.rank == r) + 1, len(cut))) / 1e3
                    tail = max(tail, refill(r, n) - behind)
            s += tail
            if found is None or s < found.seconds:
                found = Plan(cut, n, s, {"asked": float(width), "lag": float(lag), "pieces": float(len(pieces)), "ram_link_s": ram / 1e3, "refill_s": tail, **{f"card{r}_s": (w - late * (r == home)) / 1e3 / len(pieces) for r, w in sorted(work.items())}})
    return found


# ---- a line whose experts stay ----------------------------------------------------------------------------------------------------------------------------------
class Hold(NamedTuple):
    """What a card has beside a stage's own room for experts that stay for the length of a prompt: so many ``places`` (negative = the stage itself does not fit), ms until the first of them may come (``before``: whoever
    lives where the stage begins has to leave), and ms ``behind`` its last piece until everybody who made room for ``n`` of them is home."""
    places: int
    before: float = 0.0
    behind: Callable[[int], float] = lambda _n: 0.0


#: cuts that are walked with every width; pieces of the short walk that finds these cuts; lines are made out, and those cuts found, once for loads that are alike to the part ALIKE and prompts to the part LONG
WALKS, SHORT, ALIKE, LONG = 16, 6, 0.05, 0.35
#: a width whose busiest card's time and the first piece's way through all cards are more than so much of the best walk's is not walked (the cards compute later pieces while the first one is on its way)
HOPE = 1.15
_LINES: Dict[Any, List[Tuple[Segment, ...]]] = {}
_FIRST: Dict[Any, List[Tuple[Segment, ...]]] = {}


def _lines(model: Model, machine: Machine, load: Callable[[int, int], float]) -> Tuple[Any, List[Tuple[Segment, ...]]]:
    """:func:`lines` that begin at home, remembered (what by, and the lines): they go by how long the cards take beside each other, and that changes little from prompt to prompt."""
    home, n = machine.cards[0].rank, len(model.blocks)
    some = {c.rank: max(load(c.rank, b) for b in range(n) if not model.blocks[b].only or c.rank in model.blocks[b].only) for c in machine.cards[1:] if c.stage}
    least = min(some.values(), default=1.0) or 1.0
    key = (tuple(b.only for b in model.blocks), tuple((c.rank, c.label, c.link) for c in machine.cards), tuple(sorted((r, round(math.log(v / least) / ALIKE)) for r, v in some.items())))
    if key not in _LINES:
        if len(_LINES) > 16:
            _LINES.clear()
        _LINES[key] = [c for c in lines(model, machine, load) if c[0].rank == home]
    return key, _LINES[key]


class _Stage(NamedTuple):
    """One card's part in a cut, for pieces of one width."""
    kept: int                                                # experts that stay
    hold: Hold
    come: Tuple[float, ...]                                  # of each of its segments: ms its link needs for all of its experts, the first time
    again: Tuple[float, ...]                                 # ... for those that come with every piece
    ram: float                                               # ms the one link out of the RAM needs for them, the first time
    ram_again: float                                         # ... with every piece


def _stage(model: Model, machine: Machine, rank: int, segs: Sequence[Segment], hold: Hold, came: Dict[Tuple[int, int], Tuple[int, int, float]]) -> _Stage:
    """Who stays goes by ``formhp_pd_supply.STAYS``: those out of the RAM first."""
    size, link = model.expert_bytes / 1e6, next(c.link for c in machine.cards if c.rank == rank)
    here = {}
    for g in segs:
        for b in range(g.first, g.end):
            if (rank, b) not in came:
                came[rank, b] = comes(model, machine, rank, b)
            here[b] = came[rank, b]
    ram, far = sum(h[0] for h in here.values()), sum(h[1] for h in here.values())
    kept = max(0, min(ram + far, hold.places))
    a, b_ = 1.0 - min(1.0, kept / ram) if ram else 0.0, 1.0 - max(0, kept - ram) / far if far else 0.0
    of_ram = {b: h[0] * size / link for b, h in here.items()}
    return _Stage(kept, hold, tuple(sum(here[b][2] for b in range(g.first, g.end)) for g in segs), tuple(sum(a * of_ram[b] + b_ * (here[b][2] - of_ram[b]) for b in range(g.first, g.end)) for g in segs),
                  ram * size / machine.uplink, a * ram * size / machine.uplink)


def staying(model: Model, machine: Machine, rates: Rates, first: int, cut_into: Callable[[int], Sequence[Tuple[int, int, int]]], widths: Sequence[int], hold: Callable[[int, Tuple[Segment, ...], int], Hold], alone: Sequence[int] = (),
            keeps: int = 1, only: Optional[Sequence[Segment]] = None, places: int = 1, start: Callable[[int], float] = lambda _tokens: 0.0) -> Optional[Plan]:
    """The fastest line for a prompt where the experts of a card's blocks stay with it, as many as ``hold(rank, its segments, tokens of a piece)`` has room for; the others come with every piece (:func:`best_line`, whose words these
    are: ``cut_into``, ``widths``, ``alone``, ``only``, ``places``, ``start``; ``keeps`` = its ``hold``).

    A piece costs no copies then, or few, so pieces may be short, and the line goes at the pace of the card that computes the longest at one. What counts besides: until the first piece is through, all experts have to come once, over all
    links at the same time; a narrow piece leaves more room for those that stay; behind the last piece whoever made room comes home, and a card that is through early has the time the others still take.

    That says about what a cut takes with a width; the rest is who waits for whom, and only a walk says that. So every cut of :func:`lines` is walked for :data:`SHORT` pieces of its best width, the
    :data:`WALKS` fastest with every width that may still win, all of the prompt's pieces. The short walks take a tenth of a second, once for prompts of about a length."""
    home = machine.cards[0].rank
    label, links = {c.rank: c.label for c in machine.cards}, {c.rank: c.link for c in machine.cards}
    ranks, blocks = [c.rank for c in machine.cards if c.stage], range(len(model.blocks))
    if any(not rates.knows(c.label, [b for b in model.blocks if not b.only or c.rank in b.only]) for c in machine.cards if c.stage):
        return None
    slow = {r: rates.slow.get(label[r], 1.0) * (rates.scale.get(label[r], 1.0) if label[r] in rates.slow else 1.0) for r in ranks}
    some: Dict[Tuple[Segment, ...], List[Tuple[float, int, float, Dict[int, _Stage]]]] = {}
    cuts: Any = None if only is None else [tuple(only)]
    key: Any = None
    came: Dict[Tuple[int, int], Tuple[int, int, float]] = {}
    took: Dict[Any, float] = {}                              # (a card's time for a block and a piece is asked for by every cut)

    def ms_of(r: int, b: int, rows: int, at: int) -> float:
        which = label[r], b, rows, at
        if which not in took:
            took[which] = rates.ms(label[r], model.blocks[b], rows, at)
        return took[which]

    for width in sorted({int(w) // 2 for w in widths}):
        pieces = next((p for w in widths if int(w) // 2 == width and len(p := cut_into(w)) > 1), None)
        if pieces is None:
            continue
        n, k = max(p[1] for p in pieces), len(pieces)
        mid = pieces[k // 2]
        ms = {(r, b): rates.ms(label[r], model.blocks[b], mid[1], mid[0]) for r in ranks for b in blocks if not model.blocks[b].only or r in model.blocks[b].only}
        known: Dict[Any, Tuple[_Stage, float]] = {}
        if cuts is None:                                     # (what has been found for a prompt like this one is all that is looked at)
            like, cuts = _lines(model, machine, lambda r, b: ms[r, b])
            one = {r: tuple(g for g in cuts[0] if g.rank == r) for r in ranks} if cuts else {}
            key = (like, round(math.log(sum(p[1] for p in pieces)) / LONG), tuple(alone), places, tuple((r, hold(r, segs, n).places // 100) for r, segs in sorted(one.items()) if segs))
            cuts = _FIRST.get(key, cuts)
        for cut in cuts:
            mine: Dict[int, List[Segment]] = {}
            for g in cut:
                mine.setdefault(g.rank, []).append(g)
            stages, pace, first_ms, whole = {}, 0.0, 0.0, 0.0
            for r, segs in mine.items():
                which = (r, tuple(segs))
                if which not in known:
                    known[which] = _stage(model, machine, r, segs, hold(r, tuple(segs), n), came), sum(ms[r, b] for g in segs for b in range(g.first, g.end))
                stages[r], work = known[which]
                pace = max(pace, rates.turn(label[r], work, sum(stages[r].again)))
                first_ms, whole = max(first_ms, stages[r].hold.before + sum(stages[r].come) * slow[r]), whole + work
            if any(x.hold.places < 0 for x in stages.values()):
                continue
            both = sum(sum(ms[r, b] for g in mine[r] for b in range(g.first, g.end)) for r in alone if r in mine)
            pace = max(pace, both, sum(x.ram_again for x in stages.values()))
            some.setdefault(cut, []).append((max(whole, first_ms, sum(x.ram for x in stages.values())) + (k - 1) * pace, width, pace, stages))
    lags: Dict[Tuple[Segment, ...], Tuple[int, ...]] = {}
    walk = lambda cut, stages, asked, pieces, lags=lags: _walk(model, rates, cut, stages, asked, pieces, home, label, links, slow, alone, keeps, places, start, lags, ms_of)    # noqa: E731
    for tries in some.values():
        tries.sort(key=lambda x: x[0])
    first_ones = list(some)
    if len(some) > WALKS:
        if len(_FIRST) > 64:
            _FIRST.clear()
        said = []
        for cut, tries in some.items():
            _ms, width, pace, stages = tries[0]
            pieces = cut_into(2 * width)
            plan = walk(cut, stages, 2 * width, pieces[: SHORT], {cut: (0, (1 << sum(x.rank != home and y.rank == home for x, y in zip(cut, cut[1:]))) - 1)}) if len(pieces) > 1 else None
            if plan is not None:
                said.append((1e3 * plan.seconds + max(0, len(pieces) - SHORT) * pace, len(said), cut))
        first_ones = _FIRST[key] = [cut for _s, _i, cut in sorted(said)[: WALKS]]
    found: Optional[Plan] = None
    for ramp in (0, 1):                                      # (narrower pieces at both ends: for the best alone)
        for cut in first_ones if not ramp else [found.cut] if found is not None else []:
            for least, width, _pace, stages in some[cut]:
                asked = 2 * width + ramp
                if asked not in widths or len(cut_into(asked)) < 2 or found is not None and least / 1e3 >= HOPE * found.seconds:
                    continue
                plan = walk(cut, stages, asked, cut_into(asked))
                if plan is not None and (found is None or plan.seconds < found.seconds):
                    found = plan
    if found is None:                                        # (none of them fits a card's room any more: the next prompt looks at all of them again)
        _FIRST.pop(key, None)
    return found


def _walk(model: Model, rates: Rates, cut: Tuple[Segment, ...], stages: Mapping[int, _Stage], asked: int, pieces: Sequence[Tuple[int, int, int]], home: int, label: Mapping[int, str], links: Mapping[int, float],
          slow: Mapping[int, float], alone: Sequence[int], keeps: int, places: int, start: Callable[[int], float], lags: Dict[Tuple[Segment, ...], Tuple[int, ...]],
          ms_of: Callable[[int, int, int, int], float]) -> Optional[Plan]:
    n, nth, seen = max(p[1] for p in pieces), [], {}
    for g in cut:
        nth.append(seen.get(g.rank, 0))
        seen[g.rank] = nth[-1] + 1
    work = [[sum(ms_of(g.rank, b, p[1], p[0]) for b in range(g.first, g.end)) for g in cut] for p in pieces]
    busy = [list(work[0]), *([rates.turn(label[g.rank], t, stages[g.rank].again[i]) if stages[g.rank].again[i] else t for t, g, i in zip(row, cut, nth)] for row in work[1:])]
    late = start(pieces[0][1])
    busy[0][0] += late
    ram = sum(x.ram for x in stages.values())
    crowd = max(1.0, ram / max(1e-9, max(sum(x.come) * slow[r] for r, x in stages.items())))                                      # (all cards load at once, over the one link out of the RAM)
    at, ready = {r: x.hold.before for r, x in stages.items()}, []
    for g, i, t in zip(cut, nth, work[0]):
        at[g.rank] += stages[g.rank].come[i] * slow[g.rank] * crowd
        ready.append(at[g.rank] + t / (g.end - g.first))     # (the last block's experts are there: it is computed behind them)
    over = [0.0] + [(n * model.token_bytes + model.carry(y.first, 0)) / 1e6 / min(links[x.rank], links[y.rank]) for x, y in zip(cut, cut[1:])]
    chains = sum(x.rank != home and y.rank == home for x, y in zip(cut, cut[1:]))
    try:
        took, did, lag = with_lag(cut, busy, over, home, keeps, alone, places, lags.get(cut) or sorted({0, (1 << chains) - 1, *(1 << i for i in range(chains))}), ready)
    except RuntimeError:                                     # (it would stand still)
        return None
    lags.setdefault(cut, (lag, 0))
    s, tail = max(took, max(sum(busy[0]) + sum(over), ram) + (len(pieces) - 1) * sum(x.ram_again for x in stages.values())), 0.0
    for r, x in stages.items():
        behind = sum(busy[-1][j] + over[j] for j in range(max(j for j, g in enumerate(cut) if g.rank == r) + 1, len(cut)))
        tail = max(tail, x.hold.behind(x.kept) - behind)
    return Plan(cut, n, (s + tail) / 1e3, {"asked": float(asked), "lag": float(lag), "pieces": float(len(pieces)), "stay": 1.0, "ram_link_s": ram / 1e3, "refill_s": tail / 1e3,
                                           **{f"card{r}_s": (w - sum(busy[0][j] for j, g in enumerate(cut) if g.rank == r)) / 1e3 / (len(pieces) - 1) for r, w in sorted(did.items())},
                                           **{f"kept{r}": float(x.kept) for r, x in sorted(stages.items())},
                                           **{f"busy{r}": sum(row[j] for row in work for j, g in enumerate(cut) if g.rank == r) / max(1e-9, s + tail) for r in sorted(stages)}})


def room_left(model: Model, machine: Machine, card: Card, mine: Sequence[int], width: int, ring: int) -> int:
    """Bytes of the card's room beside a piece of ``width`` tokens; negative = it does not fit. A card with several runs of blocks has at most two pieces at once: one it computes, one that waits."""
    several = any(b != a + 1 for a, b in zip(mine, mine[1:]))
    need = model.work_fixed + (width * model.token_bytes if several else 0) + width * model.work_bytes + sum(model.blocks[b].dense_bytes for b in mine if card.rank != machine.cards[0].rank)
    return card.room - need - (ring * model.expert_bytes if any(sum(comes(model, machine, card.rank, b)[:2]) for b in mine) else 0)


def best(model: Model, machine: Machine, rates: Rates, tokens: int, first: int = 0, widths: Sequence[int] = (8192, 12288, 16384, 20480, 24576), ring: int = 48,
         today: Optional[Callable[[int], float]] = None, why: Optional[Dict[str, int]] = None) -> Optional[Plan]:
    """The fastest plan for ``tokens`` tokens of a prompt (its tail not among them); None = there is none, or today's way (``today(tokens)`` seconds) is as fast. ``why`` counts what was turned down."""
    why = {} if why is None else why
    home, n = machine.cards[0].rank, len(model.blocks)
    found: Optional[Plan] = None
    for most in sorted(set(widths)):
        todo = pieces(tokens, most, model.unit)
        if not todo or most > min(widths) and most >= 2 * tokens:
            continue
        width = max(todo)
        costs = _Costs(model, machine, rates, width)
        if home not in costs.at:
            why["home has no rates"] = 1
            return None
        may = [[r for r in costs.at if not b.only or r in b.only] for b in model.blocks]
        cards = [c for c in machine.cards if c.rank in costs.at]
        fits = lambda o: all(room_left(model, machine, c, [b for b in range(n) if o[b] == c.rank], width, ring) >= 0 for c in cards if c.rank in o)   # noqa: E731
        owner = [home if home in m else m[0] for m in may]
        if not fits(owner):
            why["no room for home alone"] = why.get("no room for home alone", 0) + 1
            continue
        now = seconds(costs, owner, tokens, first, model.unit)
        while True:
            step = None
            for i in range(n):
                for j in range(i + 1, min(n, i + 12) + 1):
                    for r in costs.at:
                        if r not in may[j - 1]:
                            continue
                        o = owner[:i] + [r] * (j - i) + owner[j:]
                        if o == owner or any(r not in may[b] for b in range(i, j)):
                            continue
                        t = seconds(costs, o, tokens, first, model.unit)
                        if t[0] < (now if step is None else step[1])[0] - 1e-6 and fits(o):
                            step = o, t
            if step is None:
                break
            owner, now = step
        if found is None or now[0] < found.seconds:
            found = Plan(runs(owner), width, *now)
    if found is not None and today is not None and today(tokens) <= found.seconds:
        why["today's way is as fast"] = 1
        return None
    return found
