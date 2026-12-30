# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, the supply: a card computes a block's experts over a WHOLE piece of the prompt, every expert once, and has those that do not stand on it come in ahead of the compute.

Why whole pieces: an expert that is unpacked for the moment and multiplied in one go costs half of the packed kernel's time, if it has a few hundred rows (a 5090, 384 rows: 308 against 655 us); a piece
of 16 000 tokens gives DeepSeek's experts 256 each. Why once a piece: an expert that comes over the bus for a piece is gone afterwards.

Nothing is moved: an expert stays where it stands, on this card, in RAM or on another card, and what comes in is a copy in a ring that the next one overwrites. So a prompt may end anywhere, and there is nothing
to put back.

WHO STAYS (:meth:`Supply.keep`). A block that is computed for ten pieces wants the same experts ten times. Where the ring has slots that do not turn, whoever comes into one of them comes once and is read there by every
later piece. All of that is laid out when the order begins, so the loader has the whole list of a card in front of it: a wave into such slots waits for nobody, and a card whose experts all have one is
loaded at its links' rate from the prompt's first moment on. Its pieces may be as short as the cards' work allows then, they cost no copies any more.

* :class:`Lanes`: which rows ask which expert, and how many ask it, known on the host. All a kernel needs besides the experts themselves.
* a *store* (:class:`Store`): where every expert stands now, and how it comes into a slot of the ring.
* a *kernel*: ``kernel(out, x, block, where, lanes)`` adds the weighted rows of the experts ``where`` = [(expert, its slot in ``block``)] into ``out``. Any will do that takes these.
* :class:`Supply`: a thread brings the experts wave by wave in the order of the blocks, as far ahead as the ring is long; the compute waits for a wave on the card, not on the host."""

from __future__ import annotations

import contextlib
import itertools
import logging
import threading
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Protocol, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)
MARK = "FORMHP-PD"
#: where an expert stands: on this card, in RAM, on a card this one reads, on a card that has to send it; and one that is computed where it stands (``formhp_pd_help``)
OWN, RAM, CARD, PUSH, THERE = "own", "ram", "card", "push", "there"
#: ... and one that has come for an earlier piece of the order and stayed
KEPT = "kept"
#: in this order a block's experts come: from card to card first. The RAM's one link for all cards does not see those, and a card that waits for its turn on it has them under way meanwhile
FIRST = (CARD, PUSH, RAM)
#: if not all of them can stay, who came this way does first: what is brought again and again comes from card to card, and the RAM's one link is left to whoever else wants it
STAYS = (PUSH, RAM, CARD)
#: experts of a wave into slots that do not turn: some 10 ms of a fast card's link. (Of the others a wave is a turn of the ring.)
MANY = 32


class Source(NamedTuple):
    way: str
    at: Tuple[int, ...]                                      # what its store knows it by


class Coming(NamedTuple):
    """An expert on its way into the ring."""
    block: int
    expert: int
    source: Source
    slot: int


class Store(Protocol):
    def sources(self, block: int) -> List[Source]:
        """Of every expert of the block, as the tables say now."""

    def own(self, block: int) -> Any:
        """The card's own rows of the block's arena, as the kernel reads them (slot = ``Source.at[0]``). An expert may stand in the arena of another block (``Source.at[1]``, where there is one)."""

    ring: Any                                                # the ring's slots, as the kernel reads them

    def ahead(self, coming: Sequence[Coming]) -> None:
        """All that will come, in this order (what goes through a place of its own on the host is sent for early)."""

    def bring(self, wave: Sequence[Coming], after: Any) -> Any:
        """Have the wave copied into its slots behind the event ``after`` (None = at once) -> an event behind the copies, None = they are there, or a function that waits for what others bring and then gives one of the
        two."""


def _not_come(exc: BaseException) -> RuntimeError:
    """What the compute raises for its loader. ``again``: as the loader's own error says (``formhp_pd_stage.passes``)."""
    out = RuntimeError(f"{MARK}: experts did not come: {type(exc).__name__}: {exc}")
    out.again = bool(getattr(exc, "again", False))                                            # type: ignore[attr-defined]
    return out


class Lanes:
    """A block's routing: ``ids`` int64 / ``weights`` fp16 [T, K], and of every expert the lanes that count (a weight that is 0 in fp16 does not), known on the host."""

    def __init__(self, ids: torch.Tensor, weights: torch.Tensor, experts: int):
        self.ids, self.weights, self.given = ids.to(torch.int64), weights.to(torch.float16), weights           # (``given``: as the router wrote them, for a kernel that sums in fp32)
        flat = self.ids.reshape(-1)
        self.count: List[int] = torch.zeros(experts, dtype=torch.int64, device=flat.device).scatter_add_(0, flat, (self.weights.reshape(-1) != 0).to(torch.int64)).tolist()
        #: (the host has waited for the routing here, once a block)
        self.n = sum(self.count)
        self._sorted: Any = None

    def by_expert(self) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        """The lanes that count, those of an expert behind those of the one before: the row and the weight of each, and where every expert's begin. Sorted once a block."""
        if self._sorted is None:
            flat, w, none = self.ids.reshape(-1), self.weights.reshape(-1), len(self.count)
            order = torch.where(w != 0, flat, torch.full_like(flat, none)).to(torch.int16).argsort(stable=True)[: self.n]
            self._sorted = order // int(self.ids.shape[1]), w[order], [0, *itertools.accumulate(self.count)][:-1]
        return self._sorted


class CardClock:
    """Where a card's own time goes. :meth:`mark` behind some launches: the time since the mark before belongs to ``name``. Events on the stream that computes; they are read when the piece is over (nobody waits
    for one). :meth:`part`: what is launched inside belongs to its name, what is launched around it goes on under the old one."""

    #: ms a mark may stand on the card behind the moment the host set it, and the card still had nothing left to do then
    DRY = 0.15

    def __init__(self, card: Any = None):
        self.card, self.marks, self.inside, self.dry = card, [], ["dense"], {}

    def mark(self, name: str) -> None:
        if self.card is not None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(torch.cuda.current_stream(self.card))
            self.marks.append((name, ev, 1e3 * time.perf_counter()))

    @contextlib.contextmanager
    def part(self, name: str) -> Any:
        self.mark(self.inside[-1])
        self.inside.append(name)
        try:
            yield
        finally:
            self.inside.pop()
            self.mark(name)

    def over(self, thing: Any, call: str, name: str) -> Callable[[], None]:
        """Every ``thing.call(...)`` is a :meth:`part` ``name`` until the function that comes back is called."""
        plain, own = getattr(thing, call), thing.__dict__.get(call)

        def timed(*a: Any, **k: Any) -> Any:
            with self.part(name):
                return plain(*a, **k)

        def back() -> None:
            thing.__dict__.pop(call, None)
            if own is not None:
                thing.__dict__[call] = own

        thing.__dict__[call] = timed
        return back

    def read(self) -> Dict[str, float]:
        """{name: ms}; the first mark only begins. The marks are through. :attr:`dry` = of these the stretches at whose end the card had nothing left to do: it waited for its host there, for how much of the
        stretch the marks do not say (all of it where the host reads or counts)."""
        out, self.dry = {}, {}
        if self.marks:
            _n, first, t0 = self.marks[0]
            at = [first.elapsed_time(ev) for _n, ev, _t in self.marks]
            late = [g - (t - t0) for g, (_n, _ev, t) in zip(at, self.marks)]              # (a mark stands on the card no sooner than it was set: the least of these is the clocks' difference)
            least = min(late)
            for i in range(1, len(at)):
                name, ms = self.marks[i][0], at[i] - at[i - 1]
                out[name] = out.get(name, 0.0) + ms
                if late[i] - least < self.DRY:
                    self.dry[name] = self.dry.get(name, 0.0) + ms
        self.marks, self.inside = [], ["dense"]
        return out


def held_up(waves: Sequence[Tuple[Any, Any, Sequence[Tuple[Any, str, Any]]]]) -> Tuple[float, Dict[str, float]]:
    """How long a card stood for its waves, ms, and for how much of that nothing but the copies of ONE way were missing, {way: ms}: so much sooner it would have gone on had those been there. ``waves`` = (the mark behind which it
    had nothing left to do, the mark at which it went on, the wave's copies: (the mark in front of them, their way, the mark behind them) each) each. One the card has not come to is left out."""
    total, alone = 0.0, {}
    base = next((copies[0][0] for _since, _to, copies in waves if copies), waves[0][0] if waves else None)                 # (the first copy of all: the clock of all that follows)
    for since, to, copies in waves:
        if not to.query():
            continue
        a, there = max(0.0, base.elapsed_time(since)), {}
        total += max(0.0, base.elapsed_time(to) - a)
        for _was, way, ev in copies:
            there[way] = max(there.get(way, a), base.elapsed_time(ev))
        for way, at in there.items():
            less = at - max([a] + [t for w, t in there.items() if w != way])
            if less > 0:
                alone[way] = alone.get(way, 0.0) + less
    return total, alone


class Supply:
    """``slots`` of the store's ring in waves of ``wave``. One piece: :meth:`begin` with its blocks in their order, :meth:`add` for each of them, :meth:`end`. The order may name a block more than once: a card that
    computes several runs of blocks for several pieces in turn begins once for all of them, and what the next run asks for comes while this one is computed."""

    def __init__(self, store: Store, kernel: Callable[..., None], experts: Callable[[int], int], slots: int, wave: int, card: Any = None, help: Any = None):
        self.store, self.kernel, self.experts, self.help = store, kernel, experts, help          # (``help``: formhp_pd_help.Help, the cards that compute what they hold)
        self.wave, self.turns = int(wave), int(slots) // int(wave)
        if self.turns < 2:
            raise ValueError(f"{MARK}: a ring of {slots} experts holds no two waves of {wave}")
        self.card = card                                     # the card whose streams wait for each other; None = everything is done when a call comes back
        #: slots of the store's ring that do not turn, (the first, how many): :meth:`keep`
        self.places = (0, 0)
        self.clock = CardClock(card)
        self.cv = threading.Condition()
        self.thread: Optional[threading.Thread] = None
        #: how the last piece left the ring: of every turn it had the event behind the last compute that read its slots, and the newest of them; the stream that computes; does the compute's host wait for a wave now
        self.read: List[Any] = []
        self.newest: Any = None
        self.on: Any = None
        self.dry = False
        #: an expert none of the block's rows goes to is not brought, once the block's routing is known: the loader is ahead by the ring's length, the rest of the block's experts come after that moment.
        #: So those that had the most rows the last time come first, of every way: ``rows`` = of every block how many each of its experts had
        self.skip, self.rows = True, {}
        if getattr(store, "link", None) is not None:
            store.link.urgent = lambda: self.dry             # (a card whose compute stands still loads before the others)
        #: over all pieces: experts that were there, came out of RAM, from another card, were sent; ms the compute's host waited for a wave to be on its way, ms the loader waited for a free place in the ring
        self.total = {OWN: 0, KEPT: 0, RAM: 0, CARD: 0, PUSH: 0, THERE: 0, "pieces": 0, "wait_ms": 0.0, "ring_ms": 0.0, "left out": 0}              # (``left out``: nobody asked for them, they have not come)
        #: of every wave the card has waited for, what :func:`held_up` goes by; begun anew with every order
        self.held: List[Tuple[Any, Any, List[Tuple[Any, str, Any]]]] = []
        if hasattr(store, "told"):                           # (it says them with its own figures when a prompt is over)
            store.total, store.stood = self.total, lambda: held_up(self.held)

    def keep(self, first: int, places: int) -> None:
        """The ring has ``places`` slots from ``first`` on that do not turn: of the experts an order asks for more than once so many stay in them until :meth:`end`. Until it is said otherwise."""
        self.places = (int(first), max(0, int(places)))

    def _who_stays(self, known: Dict[Any, Any], often: Dict[Any, int]) -> Dict[Any, set]:
        """{a block of the order: its experts that stay}. Where there is no slot for all of them, those of the ways of :data:`STAYS`, and of every block alike: each is computed for every piece."""
        some = [(key, j, e, s.way) for key, (_own, far, _there) in known.items() if often[key] > 1 for j, (e, s) in enumerate(far)]
        if len(some) > self.places[1]:
            some.sort(key=lambda x: (STAYS.index(x[3]), x[1]))
        out: Dict[Any, set] = {}
        for key, _j, e, _way in some[: self.places[1]]:
            out.setdefault(key, set()).add(e)
        return out

    # -- a piece
    def begin(self, blocks: Sequence[int], edges: Sequence[int] = ()) -> None:
        """``edges`` = where the ranges end in which the piece's dense parts are computed, for the cards that help. :attr:`turns` may have been changed since the last piece.

        The host may be ahead of its card: the first waves are copied behind whatever of the piece before still reads their slots. In a ring of another length a wave has other slots: there all of them go behind the
        newest compute (one stream computes: what it was given before is through by then)."""
        if self.thread is not None:
            raise RuntimeError(f"{MARK}: the piece before is not over")
        seats = self.help.begin(edges) if self.help is not None and edges else []
        if seats:
            self.help.part = lambda: self.clock.part("the others")
        self.order, self.at = [int(b) for b in blocks], 0
        if seats and len(set(self.order)) < len(self.order):
            raise RuntimeError(f"{MARK}: the cards that help go through a piece's blocks once")
        #: one after the other, as the order names them. Of a block: of every card that helps the experts it computes, with their slots there; the card's own experts, (arena, [(expert, slot)]) each, and the numbers of
        #: the waves that bring the others
        self.there: List[List[List[Tuple[int, int]]]] = []
        self.todo: List[Tuple[List[Tuple[int, List[Tuple[int, int]]]], List[int]]] = []
        self.waves: List[List[Coming]] = []
        #: ... of every entry who has stayed since an earlier one, (expert, slot); of wave k which turn of the ring it is (None = it comes to stay), and which wave a turn is
        self.kept: List[List[Tuple[int, int]]] = []
        self.nth: List[Optional[int]] = []
        self.turned: List[int] = []
        #: ... of wave k: the order's entry it belongs to; of every entry the rows of each expert, once they are known
        self.entry: List[int] = []
        self.counts: List[Optional[List[int]]] = [None] * len(self.order)
        self.came: List[Any] = []                            # (of wave k: the event behind its copies)
        self.held, self.copies = [], []                      # (``copies``: of wave k every way's own marks)
        self.done: List[Any] = []                            # (... behind its compute: its slots are free)
        self.first = list(self.read) if len(self.read) == self.turns else [self.newest] * self.turns
        self.over, self.failed = False, None
        self.split: List[Tuple[int, int]] = []               # (a block: experts that are there, that come)
        known: Dict[Tuple[int, bool], Tuple[Any, Any, Any]] = {}
        #: of every entry: does it find experts that have moved onto this card for the prompt (``formhp_pd_place``)
        self.moved: List[bool] = list(self.store.stays(self.order)) if callable(getattr(self.store, "stays", None)) else [False] * len(self.order)
        often: Dict[Tuple[int, bool], int] = {}
        for b, moved in zip(self.order, self.moved):
            often[b, moved] = often.get((b, moved), 0) + 1
            if (b, moved) not in known:                      # (the tables stand still until the end)
                own, far, there = known[b, moved] = [], [], [[] for _ in seats]
                for e, s in enumerate(self.store.sources(b, True) if moved else self.store.sources(b)):
                    if seats and s.way == CARD and s.at[1] in seats:
                        there[seats.index(s.at[1])].append((e, s.at[2]))
                    else:
                        (own if s.way == OWN else far).append((e, s))
                had = self.rows.get(b) or [0] * (1 + max([e for e, _s in far], default=0))
                far.sort(key=lambda es: (FIRST.index(es[1].way), -had[es[0]]))
        stay, slots = self._who_stays(known, often), {}
        for i, (b, moved) in enumerate(zip(self.order, self.moved)):
            own, far, there = known[b, moved]
            self.there.append(there)
            self.split.append((len(own), len(far)))
            mine, here = [], stay.get((b, moved), ())
            self.kept.append(slots.get((b, moved), []))
            if here and (b, moved) not in slots:             # (their slots one behind the other in the order they come in: whoever clears them for this prompt goes the same way)
                some, first = [es for es in far if es[0] in here], self.places[0] + sum(map(len, slots.values()))
                slots[b, moved] = [(e, first + j) for j, (e, _s) in enumerate(some)]
                for a in range(0, len(some), MANY):
                    mine.append(self._wave([Coming(b, e, s, first + a + j) for j, (e, s) in enumerate(some[a: a + MANY])], i, None))
            some = [es for es in far if es[0] not in here]
            for a in range(0, len(some), self.wave):
                turn = len(self.turned)
                mine.append(self._wave([Coming(b, e, s, turn % self.turns * self.wave + j) for j, (e, s) in enumerate(some[a: a + self.wave])], i, turn))
            rows: Dict[int, List[Tuple[int, int]]] = {}
            for e, s in own:
                rows.setdefault(s.at[1] if len(s.at) > 1 else b, []).append((e, s.at[0]))
            self.todo.append((list(rows.items()), mine))
        if seats:
            self.help.holds(self.order[0], self.there)
        self.store.ahead([c for w in self.waves for c in w])
        self.thread = threading.Thread(target=self._bring, name="formhp-pd-supply", daemon=True)
        self.thread.start()

    def _wave(self, coming: List[Coming], entry: int, turn: Optional[int]) -> int:
        k = len(self.waves)
        self.waves.append(coming)
        self.entry.append(entry)
        self.nth.append(turn)
        if turn is not None:
            self.turned.append(k)
        return k

    def _bring(self) -> None:
        try:
            clear = getattr(self.store, "clear", None)       # (somebody may still be on his way out of the slots that do not turn)
            for k, wave in enumerate(self.waves):
                t0, turn = time.perf_counter(), self.nth[k]
                if turn is None and callable(clear):
                    clear(1 + max(c.slot for c in wave), lambda: self.over)
                with self.cv:
                    before = None if turn is None or turn < self.turns else self.turned[turn - self.turns]
                    while before is not None and len(self.done) <= before and not self.over:
                        self.cv.wait()
                    if self.over:
                        return
                    after = self.newest if turn is None else self.first[turn] if before is None else self.done[before]
                    count = self.counts[self.entry[k]] if self.skip and turn is not None else None               # (whoever stays comes: a later piece will ask for him)
                self.total["ring_ms"] += 1e3 * (time.perf_counter() - t0)
                if count is not None:
                    may = getattr(self.store, "may_skip", None)
                    self.waves[k] = [c for c in wave if count[c.expert] or may is not None and not may(c)]
                    self.total["left out"] += len(wave) - len(self.waves[k])
                    wave = self.waves[k]
                ev = self.store.bring(wave, after) if wave else None
                copies = self.store.copied() if wave and callable(getattr(self.store, "copied", None)) else []
                with self.cv:
                    self.copies.append(copies)
                    self.came.append(ev)
                    self.cv.notify_all()
        except BaseException as exc:  # noqa: BLE001 -- the compute raises it
            with self.cv:
                self.failed = exc
                self.cv.notify_all()

    def _wait(self, k: int) -> Any:
        t0 = time.perf_counter()
        with self.cv:
            self.dry = len(self.came) <= k
            while len(self.came) <= k and self.failed is None:
                self.cv.wait()
            self.dry = False
            if self.failed is not None:
                raise _not_come(self.failed) from self.failed
            ev = self.came[k]
        if callable(ev):
            self.dry = True
            try:
                ev = ev()
            except Exception as exc:  # noqa: BLE001
                raise _not_come(exc) from exc
            finally:
                self.dry = False
        self.total["wait_ms"] += 1e3 * (time.perf_counter() - t0)
        return ev

    def _event(self) -> Any:
        if self.card is None:
            return None
        self.on = self.on or torch.cuda.current_stream(self.card)
        ev = torch.cuda.Event()
        ev.record(self.on)
        return ev

    def lay(self, block: int, first: int, end: int, out: torch.Tensor, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> None:
        """The rows ``first`` .. ``end`` of what :meth:`add` will be given for the block are launched: they may go where they will be asked for, and what comes back for them is added to ``out`` already."""
        if self.help is not None:
            self.help.lay(block, first, end, out, x, ids, weights)

    def add(self, block: int, out: torch.Tensor, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> None:
        """The weighted sum of the block's experts, for every row of ``x``, into ``out``."""
        i = self.at
        if i >= len(self.order) or self.order[i] != int(block):          # (a block that is computed twice, was not begun, or is not its turn yet: its experts are not in the ring)
            raise KeyError(f"{MARK}: block {block} is not the next one: {self.order[i: i + 4]}")
        there, (own, waves) = self.there[i], self.todo[i]
        help, seen = self.help if any(there) else None, 0
        if help is not None:
            help.until(self._event())                        # (the host waits for the routing here; meanwhile the other cards get their goes)
        lanes, mark = Lanes(ids, weights, self.experts(block)), self.clock.mark
        if self.moved[i]:
            self.dry = True
            self.store.ready(int(block))
            self.dry = False
        mark("host")                                         # (the card stood still from the routing's last launch until here: the host counts it, and launches)
        self.at = i + 1
        with self.cv:
            self.counts[i] = self.rows[int(block)] = lanes.count
        self.on = None if self.card is None else torch.cuda.current_stream(self.card)
        for arena, some in own:
            self.kernel(out, x, self.store.own(arena), some, lanes)
            seen += sum(lanes.count[e] for e, _s in some)
            self.total[OWN] += len(some)
        most = int(getattr(self.kernel, "most", 0)) or self.wave
        for a in range(0, len(self.kept[i]), most):          # (they came for an entry whose compute has waited for them, on this very stream)
            some = self.kept[i][a: a + most]
            self.kernel(out, x, self.store.ring, some, lanes)
            seen += sum(lanes.count[e] for e, _s in some)
            self.total[KEPT] += len(some)
        if help is not None:
            for some in there:
                seen += sum(lanes.count[e] for e, _s in some)
                self.total[THERE] += len(some)
        mark("experts")
        for k in waves:
            while help is not None and help.ready():
                help.take()
            ev = self._wait(k)
            if ev is not None:
                torch.cuda.current_stream(self.card).wait_event(ev)
            mark("waiting")
            if len(self.clock.marks) > 1:
                self.held.append((self.clock.marks[-2][1], self.clock.marks[-1][1], self.copies[k]))
            if self.waves[k]:
                self.kernel(out, x, self.store.ring, [(c.expert, c.slot) for c in self.waves[k]], lanes)
            for c in self.waves[k]:
                seen += lanes.count[c.expert]
                self.total[c.source.way] += 1
            free = self._event()
            mark("experts")
            with self.cv:
                self.done.append(free)
                self.cv.notify_all()
        while help is not None and help.left:
            help.take()
        if callable(getattr(self.store, "through", None)):
            self.store.through(i, self._event())
        if seen != lanes.n:                                  # (every expert once, none left out: as many lanes summed as the router made)
            raise RuntimeError(f"{MARK} WRONG SUM: block {block}, {seen} of {lanes.n} lanes were summed")

    def end(self) -> None:
        """The piece is over, or given up: nobody writes into the ring any more."""
        if self.help is not None:
            self.help.end()
        t, self.thread = self.thread, None
        if t is None:
            return
        with self.cv:
            left, self.over = self.order[self.at:], True
            self.cv.notify_all()
        t.join()
        if callable(getattr(self.store, "through", None)):
            self.store.through(None, self._event())
        whole = not left and self.failed is None
        self.read = self.first
        for k, ev in enumerate(self.done):
            if self.nth[k] is not None:
                self.read[self.nth[k] % self.turns] = ev
        self.newest = self._event() if any(self.kept) else self.done[-1] if self.done else self.newest         # (pieces that read only who had stayed have no wave of their own)
        if not whole:                                        # (a wave that broke off in the middle has no event of its own)
            self.newest = self._event()
            self.read = [self.newest] * self.turns
        for ev in self.came:                                 # (their copies are through before the ring is anybody else's)
            if ev is not None and not callable(ev):
                ev.synchronize()
        if callable(getattr(self.store, "over", None)):
            self.store.over()
        self.total["pieces"] += whole
        self.waves, self.entry, self.counts, self.came, self.done, self.todo, self.there, self.order, self.at = [], [], [], [], [], [], [], [], 0
        self.kept, self.nth, self.turned = [], [], []
        if whole and callable(getattr(self.kernel, "settle", None)):
            self.kernel.settle()
