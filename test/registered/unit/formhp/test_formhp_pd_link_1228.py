# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD: a piece on its way from card to card (formhp_pd_link). A card is a process of its own or a station of this one; its memory is a file the others map somewhere else, its streams are threads that take their time."""
import collections
import contextlib
import ctypes
import gc
import mmap
import multiprocessing as mp
import os
import queue
import random
import threading
import time
import traceback
import types
import weakref

import pytest
import torch

from flliper.srt import formhp_pd_help as H
from flliper.srt import formhp_pd_link as L

S = collections.namedtuple("S", "rank first end")
CUTS = {  # the plan's order, and one of five stages in a row
    "plan": (S(0, 0, 3), S(3, 3, 4), S(1, 4, 8), S(0, 8, 9), S(4, 9, 10), S(2, 10, 14), S(0, 14, 20)),
    "row": (S(0, 0, 9), S(1, 9, 13), S(2, 13, 17), S(3, 17, 18), S(4, 18, 20)),
}
PAIRS = [(a, b) for a in range(5) for b in range(5) if a != b]
READS = frozenset((b, a) for a, b in PAIRS if a in (1, 2))                                   # (reader, whose memory): a 3080 (1, 2) is seen by all
WRITES = frozenset((a, b) for a, b in PAIRS if b in (1, 2))
DIRECT = {**{p: L.PUSH for p in WRITES}, **{(a, b): L.PULL for b, a in READS}}
#: ... ; only the 3080s are seen; nobody sees anybody
#: every partner card is seen by all: two V100s (3, 4) by each other over their driver, the 5090's memory by nobody
SEEN = L.Ways({**{(a, b): L.PULL for a, b in PAIRS if a}, **{(0, b): L.PUSH for b in range(1, 5)}}, frozenset((a, b) for a, b in PAIRS if b), frozenset((b, a) for a, b in PAIRS if a), (1, 2, 3, 4))
TABLES = {"seen": SEEN, "rig": L.Ways(DIRECT, WRITES, READS, (1, 2)), "blind": L.Ways()}


@pytest.fixture(autouse=True)
def small(monkeypatch):
    smaller(monkeypatch.setattr)


def smaller(setattr_):
    setattr_(L, "CUT", 4096)


class Event:
    def __init__(self):
        self.e = threading.Event()

    def query(self):
        return self.e.is_set()

    def synchronize(self):
        assert self.e.wait(20)


class Slow:
    """Streams as threads. What is copied stands in line and comes in bits; ``held[stream]`` cleared = this one stands still."""

    def __init__(self, seed=0, delay=2e-4):
        self.own = {(w, i): None for w in (H.OUT, H.BACK) for i in (0, 1)}
        self.rng, self.delay, self.here = random.Random(seed), delay, threading.local()
        self.lines = {k: queue.Queue() for k in (*self.own, H.MAIN)}
        self.held = {k: threading.Event() for k in self.lines}
        self.copied = []
        for k in self.lines:
            self.held[k].set()
            threading.Thread(target=self._go, args=(k,), daemon=True).start()

    def _go(self, k):
        while True:
            job = self.lines[k].get()
            self.held[k].wait()
            job()

    def _nap(self):
        if self.delay and self.rng.random() < 0.3:
            time.sleep(self.rng.random() * self.delay)

    def copy(self, to, at, n):
        def job():
            self._nap()
            half = n // 2
            ctypes.memmove(to + half, at + half, n - half)
            self._nap()
            ctypes.memmove(to, at, half)
            self.copied.append((to, n))

        assert to and at
        self.lines[self.here.k].put(job)

    def do(self, k, launch):
        self.here.k = k
        launch()

    def event(self, k):
        ev = Event()
        self.lines[k].put(ev.e.set)
        return ev

    def wait(self, k, ev):
        if ev is not None:
            self.lines[k].put(ev.synchronize)

    def compute(self, f):
        self.lines[H.MAIN].put(f)
        return self.event(H.MAIN)


# ---- a card's memory: two ranges of a file, which the others see in the other order --------------------------------------------------------------------------
HALF = 1 << 20


def make_files(tmp, cards=5):
    names = [str(tmp / f"card{c}") for c in range(cards)]
    for n in names:
        with open(n, "wb") as f:
            f.truncate(2 * HALF)
    board = str(tmp / "board")
    with open(board, "wb") as f:
        f.truncate(L.Board.nbytes(cards, 8, L.RAM_PLACES))
    return names, board


def mapped(path, at=0, n=None):
    with open(path, "r+b") as f:
        return mmap.mmap(f.fileno(), n or os.path.getsize(path), offset=at)


def address(m):
    return ctypes.addressof(ctypes.c_char.from_buffer(m))


class Card:
    """One card: its memory, its reach, its station."""

    def __init__(self, c, names, board, table, make=False, seed=0, delay=2e-4):
        self.c, self.mem = c, mapped(names[c])
        self.t = torch.frombuffer(self.mem, dtype=torch.uint8)
        self.keep, far = [], {}
        for o in range(len(names)):
            if o != c and (c, o) in table.reads | table.writes:
                ms = [mapped(names[o], HALF, HALF), mapped(names[o], 0, HALF)]
                self.keep += ms
                far[o] = [address(ms[1]), address(ms[0])]
        at = address(self.mem)
        reach = L.Reach([(at, HALF), (at + HALF, HALF)] if any(o == c for _r, o in table.reads | table.writes) else [], far)
        self.b = mapped(board)
        self.streams = Slow(seed, delay)
        self.word = (ctypes.c_int * 1)()
        self.board = L.Board(torch.frombuffer(self.b, dtype=torch.uint8), (len(names), 8, L.RAM_PLACES) if make else None)
        self.station = L.Station(self.board, c, reach, table, self.streams, self.streams.copy, ctypes.addressof(self.word))

    def room(self, cut, k=1):
        """The home card has none. The window lies over the end of a range, and so does a single place."""
        if self.c == 0:
            return None
        win = L.window_bytes(types.SimpleNamespace(cut=cut), self.c, self.station.table)
        out = {"window": self.t[:win]} if win else {}
        if k == 1:
            return {**out, "streams": self.t[win + 128:]}
        if win:
            out["window"] = self.t[HALF - win // 2: HALF + win // 2]
        return {**out, "streams": [self.t[128: HALF - win], self.t[HALF + win:]]}


def turns(cut, pieces, rank):
    before = [sum(s.rank != 0 for s in cut[:i]) for i in range(len(cut))]
    return sorted(((k, s) for k in range(pieces) for s in range(len(cut)) if cut[s].rank == rank), key=lambda ks: (ks[0] + before[ks[1]], -ks[1]))


def first_parts(run, k, n):
    g = torch.Generator().manual_seed(1000 * run + k)
    return {"h": torch.randn(n, 4, 40, generator=g).half(), "pre": torch.randn(n, 4, generator=g), "pick": torch.randint(0, 1 << 30, (n, 3), generator=g, dtype=torch.int32),
            "rows.2": torch.randint(0, 255, (7 + 50 * k, 288), generator=g, dtype=torch.uint8), "window.3": torch.zeros(0, 512)}


def computed(parts, s):
    """What segment ``s`` makes of a piece, in place."""
    parts["h"].mul_(-1).add_(s + 1)
    parts["pick"].add_(s)


def drive(card, cut, run, pieces, rows=700, places=1, chance=None, rng=None, seconds=20.0):
    """A card's part in a run -> {piece: what is left at the end} (the first one's). ``chance`` = how often a step is where the prompt is given up."""
    st, c, out = card.streams, card.c, {}
    ls = L.links(types.SimpleNamespace(cut=cut), c, card.room(cut, places), card.station, run=run, pieces=pieces)
    try:
        for k, s in turns(cut, pieces, c):
            if chance and rng.random() < chance:
                ls[next(iter(ls))].drop(f"card {c} has had enough")
            there = None
            if s and cut[s - 1].rank != c or s == 0 and c:
                into = (lambda p: {name: torch.empty(shape, dtype=getattr(torch, d)) for name, shape, d in p.parts}) if not c else None
                p, parts, there = ls[s].get(k, s, seconds, into=into)
                assert (p.piece, p.segment, p.n) == (k, s, rows)
            else:
                p, parts = L.Packet(k, s, k * rows, rows, 0), first_parts(run, k, rows)
            if there is not None:
                st.wait(H.MAIN, there)
            ev = st.compute(lambda parts=parts, s=s: computed(parts, s))
            if s + 1 < len(cut) or c:
                if getattr(card, "odd", c == 1):             # (a few rows of its own making, in memory nobody else sees)
                    parts = {**parts, f"home.window.{s}": torch.full((3, 512), float(k))}
                sent = ls[s + 1].put(p._replace(segment=s + 1, parts=L.spec(parts)), parts, ev, seconds=seconds)
                if s in ls:
                    ls[s].done(k, s, after=[ev, sent])
            else:
                ev.synchronize()
                if s in ls:
                    ls[s].done(k, s, after=[])
                out[k] = {n: t.clone() for n, t in parts.items()}
        if c == 0 and cut[-1].rank:
            for k in range(pieces):
                p, parts, there = ls[len(cut)].get(k, len(cut), seconds, into=lambda p: {name: torch.empty(shape, dtype=getattr(torch, d)) for name, shape, d in p.parts})
                if there is not None:
                    there.synchronize()
                out[k] = {n: t.clone() for n, t in parts.items()}
                ls[len(cut)].done(k, len(cut), after=[])
        for l in ls.values():
            l.close(seconds)
        assert ls.untouched() and ls.quiet
        return out
    except BaseException as exc:
        if not isinstance(exc, L.LinkDropped):
            ls[next(iter(ls))].drop(f"{type(exc).__name__}: {exc}")
        for l in ls.values():
            l.close(seconds)
        st.event(H.MAIN).synchronize()                       # (what this card still computes in its place is its own affair)
        while not ls.untouched():                            # (then the room goes back)
            time.sleep(1e-4)
        card.t[: 2 * HALF] = 99
        raise


def right(got, cut, run, pieces, rows=700):
    assert sorted(got) == list(range(pieces))
    for k in range(pieces):
        want = first_parts(run, k, rows)
        for s in range(len(cut)):
            computed(want, s)
        for name, t in want.items():
            assert got[k][name].dtype == t.dtype and torch.equal(got[k][name], t), (k, name)


# ---- five processes ------------------------------------------------------------------------------------------------------------------------------------------
def _process(c, names, board, cut, table, runs, chance, places, q):
    try:
        smaller(setattr)
        card, rng = Card(c, names, board, table, seed=c), random.Random(c + 17)
        for run in range(1, runs + 1):
            q["in"][c].get(timeout=30)
            why, out = "", {}
            try:
                out = drive(card, cut, run, 4, places=places, chance=chance if run % 2 else 0, rng=rng)
            except L.LinkDropped as exc:
                why = str(exc)
            card.t[: 2 * HALF] = 99                          # (the experts are back: nobody writes here any more)
            q["out"].put((c, run, why, {k: {n: t.numpy() for n, t in p.items()} for k, p in out.items()}))
            q["in"][c].get(timeout=30)
            assert bool((card.t[: 2 * HALF] == 99).all()), f"somebody wrote into card {c} behind run {run}"
        q["out"].put((c, 0, "", {}))
    except BaseException:  # noqa: BLE001
        q["out"].put((c, -1, traceback.format_exc(), {}))


def five(tmp_path, cut, table, runs, chance=None, places=1):
    names, board = make_files(tmp_path)
    L.Board(torch.frombuffer(mapped(board), dtype=torch.uint8), (5, 8, L.RAM_PLACES))
    ctx = mp.get_context("spawn")
    q = {"in": [ctx.Queue() for _ in range(5)], "out": ctx.Queue()}
    ps = [ctx.Process(target=_process, args=(c, names, board, tuple(cut), table, runs, chance, places, q), daemon=True) for c in range(5)]
    for p in ps:
        p.start()
    told = []
    try:
        for run in range(1, runs + 1):
            for c in range(5):
                q["in"][c].put(run)
            got = {}
            for _ in range(5):
                c, r, why, out = q["out"].get(timeout=300)
                assert r == run, why
                got[c] = (why, out)
            told.append({c: why for c, (why, _o) in got.items()})
            if not any(told[-1].values()):
                right({k: {n: torch.from_numpy(t) for n, t in p.items()} for k, p in got[0][1].items()}, cut, run, 4)
            for c in range(5):
                q["in"][c].put(0)
        for _ in range(5):
            c, r, why, _o = q["out"].get(timeout=300)
            assert r == 0, why
    finally:
        for p in ps:
            p.terminate()
    return told


@pytest.mark.parametrize("table", sorted(TABLES))
@pytest.mark.parametrize("cut", sorted(CUTS))
def test_the_pieces_come_through_five_processes(tmp_path, cut, table):
    told = five(tmp_path, CUTS[cut], TABLES[table], 2, places=2 if cut == "row" else 1)
    assert not any(why for one in told for why in one.values()), told


@pytest.mark.parametrize("table", [t for t in sorted(TABLES) for _ in range(int(os.environ.get("AGAIN", "1")))])
def test_given_up_anywhere_and_right_again_at_once(tmp_path, table):
    """Every other prompt is given up at a random step of a random card. All cards hear of it, nothing comes late into anybody's memory, and the prompt behind it is right."""
    told = five(tmp_path, CUTS["plan"], TABLES[table], 14, chance=0.08)
    odd, even = told[0::2], told[1::2]
    assert not any(why for one in even for why in one.values()), even
    assert sum(any(one.values()) for one in odd) >= 3, odd


# ---- one process, stream by stream ------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def cards(tmp_path):
    made = []

    def make(table, delay=0.0, some=range(5)):
        names, board = make_files(tmp_path)
        made.extend(Card(c, names, board, table, make=i == 0, seed=c, delay=delay) for i, c in enumerate(some))
        return {x.c: x for x in made}

    yield make
    for x in made:
        for h in x.streams.held.values():
            h.set()
        x.station.close()
    for x in made:                                           # (no copy of a prompt given up runs on when the memory is gone)
        for k in x.streams.lines:
            x.streams.event(k).synchronize()


def pair(cards, a, b, run=1, rooms=None):
    """The two ends of the link a -> b of a plan that has every card there is, and what else hangs on it is nobody's business."""
    others = [S(c, 0, 0) for c in sorted(cards) if c not in (0, a, b)]
    cut = (S(0, 0, 1), S(b, 1, 2), *others) if a == 0 else (S(0, 0, 1), *others, S(a, 1, 2), *([S(b, 2, 3)] if b else []))
    s = next(s for s, x in L.crossings(cut).items() if x == (a, b))
    plan, ends = types.SimpleNamespace(cut=cut), {}
    for c in sorted(cards):
        ends[c] = L.links(plan, c, rooms if c == b and rooms is not None else cards[c].room(cut), cards[c].station, run=run)
    pair.ends = ends
    return ends[a][s], ends[b][s], s


def come(link, k, s, seconds=5, into=None):
    """The packet's parts, once they are there."""
    _p, parts, there = link.get(k, s, seconds, into=into)
    if there is not None:
        there.synchronize()
    return parts


def until(f, seconds=5.0):
    end = time.monotonic() + seconds
    while not f():
        assert time.monotonic() < end
        time.sleep(1e-3)


def only(a, b, way):
    """Every other pair of cards does not see each other. ``via`` = through the window of card 2; ``own`` = of the sender's, ``his`` = of the receiver's."""
    if way in (L.PULL, L.PUSH):
        return L.Ways({(a, b): way}, frozenset({(a, b)}), frozenset({(b, a)}))
    host = {"via": 2, "own": a, "his": b}.get(way)
    return L.Ways() if host is None else L.Ways({}, frozenset({(a, host)}), frozenset({(b, host)}), (host,))


ALL = [(0, 1, L.PUSH), (1, 2, L.PULL), (0, 3, L.VIA), (3, 4, L.VIA), (3, 0, "own"), (0, 3, "his"), (0, 3, L.RAM), (3, 1, L.PUSH)]


def some(a, b, way):
    return sorted({0, a, b, *([2] if way == L.VIA else [])})


@pytest.mark.parametrize("a,b,way", ALL)
def test_a_late_copy_of_a_prompt_given_up_never_meets_the_next_one(cards, a, b, way):
    """The copies of a prompt stand on their stream when it is given up. The next prompt begins on both cards at once and gives the same places out only when they are through."""
    c = cards(only(a, b, way), some=some(a, b, way))
    x, y, s = pair(c, a, b)
    n = 5000
    old, new = {"h": torch.full((n,), 1.0)}, {"h": torch.full((n,), 2.0)}
    if way == L.PULL:                                        # (where others see it)
        for t, at in ((old, HALF + 512), (new, HALF + 512 + 8 * n)):
            c[a].t[at: at + 4 * n] = t["h"].view(torch.uint8)
            t["h"] = c[a].t[at: at + 4 * n].view(torch.float32)
    into = (lambda p: {"h": torch.empty(n)}) if b == 0 else None
    k, busy, free = ((H.BACK, y.stream[1]), c[b].streams, y) if way == L.PULL else ((H.OUT, x.stream[1]), c[a].streams, x)                             # whose copies are under way
    if way in (L.PUSH, L.PULL):
        y.links.places[0].left = [ev := Event()]             # (the place is not free yet: the copies are launched when we say)
        x.put(L.Packet(0, s, 0, n, 0), old, [])
        until(lambda: y.come is not None)
        busy.held[k].clear()
        ev.e.set()
    else:
        busy.held[k].clear()
        x.put(L.Packet(0, s, 0, n, 0), old, [])
    until(lambda: busy.lines[k].qsize() > 2)
    y.drop("enough")
    with pytest.raises(L.LinkDropped, match="enough"):
        x.put(L.Packet(1, s, 0, n, 0), old, [], seconds=5)
    with pytest.raises(TimeoutError):
        free.close(0.1)
    host = {L.PUSH: b, L.VIA: 2, "his": b}.get(way)
    if host is not None:                                     # (the card whose memory they go into keeps its room)
        assert not pair.ends[host].untouched()
    done = []
    begins = threading.Thread(target=lambda: done.append(pair(c, a, b, run=2)))
    begins.start()                                           # (the card whose copies are out waits for its own)
    time.sleep(0.05)
    assert not done
    busy.held[k].set()
    begins.join(10)
    x, y, s = done[0]
    x.put(L.Packet(0, s, 0, n, 0), new, [])
    p, parts, there = y.get(0, s, 5, into=into)
    if there is not None:
        there.synchronize()
    time.sleep(0.02)
    assert parts["h"].eq(2.0).all()
    y.done(0, s, after=[])


def test_a_room_with_a_window_goes_back_when_the_last_one_is_through_with_it(cards):
    """Card 1 is through with its own part of the prompt long before the V100s hand their last piece over in its window."""
    c = cards(L.Ways({}, frozenset({(3, 1)}), frozenset({(4, 1)}), (1,)))
    plan = types.SimpleNamespace(cut=(S(0, 0, 1), S(1, 1, 2), S(3, 2, 3), S(4, 3, 4)))
    ends = {r: L.links(plan, r, c[r].room(plan.cut), c[r].station, run=1) for r in (0, 1, 3, 4)}
    assert [(l.way, l.host) for l in ends[3].values()] == [(L.RAM, -1), (L.VIA, 1)]
    for l in ends[1].values():                               # (nobody has said how many pieces there are)
        with pytest.raises(TimeoutError) if l is list(ends[1].values())[-1] else contextlib.nullcontext():
            l.close(0.1)
    assert not ends[1].untouched() and int(c[1].board.card[1, L.BUSY]) == 1
    ends[3][3].put(L.Packet(0, 3, 0, 5000, 0), {"h": torch.arange(5000.0)}, [])
    assert ends[4][3].get(0, 3, 5)[1]["h"].shape == (5000,)
    ends[3][3].close()
    ends[1][1].close()
    assert ends[1].untouched() and int(c[1].board.card[1, L.BUSY]) == 0


@pytest.mark.parametrize("a,b,way", [(0, 1, L.PUSH), (0, 3, L.VIA)])
def test_a_card_is_through_while_the_sender_still_has_other_things_to_do(cards, a, b, way):
    """The 5090 closes its ends behind the prompt. The cards that have had their last piece give their rooms back long before."""
    c = cards(only(a, b, way), some=some(a, b, way))
    cut = (S(0, 0, 1), S(b, 1, 2), *([S(2, 2, 3)] if way == L.VIA else []), S(0, 3, 4))
    plan = types.SimpleNamespace(cut=cut)
    ends = {r: L.links(plan, r, c[r].room(cut), c[r].station, run=1, pieces=1) for r in c}
    ends[0][1].put(L.Packet(0, 1, 0, 5000, 0), {"h": torch.ones(5000)}, [])
    for s in range(1, len(cut) - 1):
        h = come(ends[cut[s].rank][s], 0, s)
        ends[cut[s].rank][s + 1].put(L.Packet(0, s + 1, 0, 5000, 0), h, [])
        ends[cut[s].rank][s].done(0, s, after=[])
    last = len(cut) - 1
    assert come(ends[0][last], 0, last, into=lambda p: {"h": torch.empty(5000)})["h"].eq(1).all()
    for r in sorted(c)[1:]:
        assert not ends[r].quiet
        for l in ends[r].values():
            l.close(2)
        assert ends[r].untouched() and ends[r].quiet and int(c[0].board.card[r, L.BUSY]) == 0
    assert int(c[0].board.card[0, L.BUSY]) == 1


@pytest.mark.parametrize("way", ["own", L.RAM])
def test_a_card_that_never_ends_stops_the_links_and_nobody_waits_for_ever(cards, way):
    c = cards(only(3, 0, way), some=(0, 3))
    c[0].board.card[1, L.BUSY] = 7                           # (a card that has nothing to do with this prompt and does not come back from another)
    x, y, s = pair(c, 3, 0, run=8)
    sent = x.put(L.Packet(0, s, 0, 10, 0), {"h": torch.ones(10)}, [])
    t0, into = time.monotonic(), lambda p: {"h": torch.empty(10)}
    with pytest.raises(TimeoutError, match=r"card\(s\) \[1\] still copy"):
        y.get(0, s, 0.2, into=into)
    with pytest.raises(TimeoutError):
        sent.wait(0.1)
    assert time.monotonic() - t0 < 2 and not c[0].streams.copied and not c[3].streams.copied
    c[0].board.card[1, L.BUSY] = 0
    assert y.get(0, s, 5, into=into)[1]["h"].shape == (10,)


def test_a_third_card_whose_window_a_pull_uses_knows_who_writes_there(cards):
    """Where the main card does not see the sender, the rows he has made in memory nobody else sees go through the window of another card, beside the pull. That card's room does not go back while such a copy is under way.
    MUTANT (a pull has no guests): its experts are home, and then somebody writes over them."""
    c = cards(L.Ways({(3, 4): L.PULL}, frozenset({(3, 2)}), frozenset({(4, 3), (4, 2)}), (2,)), some=(0, 2, 3, 4))
    x, y, s = pair(c, 3, 4)
    lends, held = pair.ends[2], c[3].streams.held[x.stream]
    assert x.way == L.PULL and x.host == 2 and (x.number, 3) in lends.guests
    held.clear()
    x.put(L.Packet(0, s, 0, 3, 0), {"home.window.3": torch.ones(3, 512)}, [])
    t0 = time.monotonic()
    while c[3].streams.lines[x.stream].empty() and time.monotonic() - t0 < 5:
        time.sleep(1e-3)
    for end in (x, y):
        end.drop("enough")
    lends.drop("enough") if hasattr(lends, "drop") else None
    time.sleep(0.1)
    assert not lends.untouched()
    held.set()
    t0 = time.monotonic()
    while not lends.untouched():
        assert time.monotonic() - t0 < 10
        time.sleep(1e-3)


@pytest.mark.parametrize("a,b,way", ALL)
def test_other_bytes_are_seen_before_anything_leaves_the_card(cards, a, b, way):
    """A copy lands somewhere else. The card that has the packet does not hand it on, and every card hears of it."""
    c = cards(only(a, b, way), some=some(a, b, way))
    x, y, s = pair(c, a, b)
    parts = {"h": torch.arange(9000.0)}
    if way == L.PULL:
        c[a].t[HALF: HALF + 36000] = parts["h"].view(torch.uint8)
        parts["h"] = c[a].t[HALF: HALF + 36000].view(torch.float32)
    one = x if way == L.PUSH else y
    copy, hit = one.copy, []

    def wrong(to, at, n):
        if L.SEAM < n < 4096 and not hit:
            hit.append(n)
        else:
            copy(to, at, n)

    one.copy = wrong
    x.put(L.Packet(0, s, 0, 9000, 0), parts, [])
    with pytest.raises(L.LinkDropped, match="other bytes"):
        y.get(0, s, 5, into=(lambda p: {"h": torch.zeros(9000)}) if b == 0 else None)            # (handed out, perhaps: the compute may be launched behind it)
        y.close()
    assert hit
    with pytest.raises(L.LinkDropped, match="other bytes"):
        x.put(L.Packet(1, s, 0, 9000, 0), parts, [], seconds=5)


@pytest.mark.parametrize("handed", [True, False], ids=["handed out", "not yet"])
def test_a_prompt_given_up_holds_nothing_that_is_to_go_back_to_its_pool(cards, handed):
    """What ``into`` has made for a packet, and what the sender has given, are nobody's any more once the copies are through, though both ends are still at hand."""
    c = cards(only(3, 0, "own"), some=some(3, 0, "own"))
    x, y, s = pair(c, 3, 0)
    alive = []

    def fresh(p=None):
        t = torch.zeros(9000)
        alive.append(weakref.ref(t))
        return {"h": t}

    copy, hit = y.copy, []

    def wrong(to, at, n):
        if L.SEAM < n < 4096 and not hit:
            hit.append(n)
        else:
            copy(to, at, n)

    y.copy = wrong if not handed else copy
    given = fresh()
    given["h"].fill_(3.0)
    x.put(L.Packet(0, s, 0, 9000, 0), given, [])
    del given
    if handed:
        got = come(y, 0, s, into=fresh)
        assert got["h"].eq(3.0).all() and y.rows(0, s)
        del got
        y.links.sure(5)
        assert alive[1]() is not None                        # (until it is done with)
        y.drop("enough")
    else:
        try:
            y.get(0, s, 5, into=fresh)
            until(lambda: y.links.off)
        except L.LinkDropped as exc:
            assert "other bytes" in str(exc)
    until(lambda: x.links.quiet and y.links.quiet)
    until(lambda: [r() for r in alive] == [None, None])
    assert len(alive) == 2 and y.links.untouched()
    y.done(0, s, after=[])                                   # (whoever has not heard of it yet trips over nothing)
    with pytest.raises(L.LinkDropped):
        y.rows(0, s)


@pytest.fixture
def no_gc():
    """What goes back has to go by itself: a ring of objects would keep it until some later clean-up."""
    gc.collect()
    gc.disable()
    yield
    gc.enable()


@pytest.mark.parametrize("a,b,way", ALL)
@pytest.mark.parametrize("ends", ["closed", "given up"])
def test_nothing_of_a_prompt_is_held_when_it_is_over(cards, no_gc, a, b, way, ends):
    c = cards(only(a, b, way), some=some(a, b, way))
    x, y, s = pair(c, a, b)
    alive = []

    def fresh(p=None):
        t = torch.ones(5000)
        alive.append(weakref.ref(t))
        return {"h": t}

    for k in range(3):
        given = fresh()
        if way == L.PULL:                                    # (where the other one sees it)
            at = HALF + k * 20480
            given = {"h": c[a].t[at: at + 20000].view(torch.float32).fill_(1.0)}
            alive[-1] = weakref.ref(given["h"])
        x.put(L.Packet(k, s, k, 5000, 0), given, [])
        del given
        parts = come(y, k, s, into=fresh if b == 0 else None)
        alive.append(weakref.ref(parts["h"]))
        assert parts["h"].eq(1.0).all()
        del parts
        if ends == "closed" or k < 2:
            y.done(k, s, after=[])
    if ends == "closed":
        x.close()
        y.close()
        for l in [l for r in pair.ends.values() for l in r.values()]:
            l.closed = True
    else:
        x.drop("enough")
    for r in pair.ends.values():
        until(lambda: r.untouched() and r.quiet)
        assert not r.places and r.window is None
    until(lambda: not any(w() is not None for w in alive))


def test_what_another_card_still_writes_into_is_held_until_he_is_through(cards):
    c = cards(only(3, 1, L.PUSH), some=some(3, 1, L.PUSH))
    x, y, s = pair(c, 3, 1)
    y.links.places[0].left = [ev := Event()]
    x.put(L.Packet(0, s, 0, 5000, 0), {"h": torch.ones(5000)}, [])
    until(lambda: y.come is not None)
    k = (H.OUT, x.stream[1])
    c[3].streams.held[k].clear()
    ev.e.set()
    until(lambda: c[3].streams.lines[k].qsize() > 2)
    y.drop("enough")
    until(lambda: y.links.quiet)
    assert not y.links.untouched() and y.come.to is not None and y.links.places
    c[3].streams.held[k].set()
    until(y.links.untouched)
    assert y.come is None and not y.links.places


@pytest.mark.parametrize("a,b,way", ALL)
def test_nothing_leaves_before_it_is_computed_and_nothing_is_read_before_it_is_there(cards, a, b, way):
    c = cards(only(a, b, way), some=some(a, b, way))
    x, y, s = pair(c, a, b)
    n = 9000
    h = c[a].t[HALF: HALF + 4 * n].view(torch.float32)
    h.fill_(1.0)
    into = (lambda p: {"h": torch.zeros(n)}) if b == 0 else None
    computed_ = Event()
    x.put(L.Packet(0, s, 0, n, 0), {"h": h}, computed_)
    time.sleep(0.03)
    assert not c[a].streams.copied and y.come is None
    held = c[a].streams.held[x.stream]
    held.clear()                                             # (its copies are launched, and stand)
    h.fill_(2.0)
    computed_.e.set()
    until(lambda: c[a].streams.lines[x.stream].qsize() > 0)
    time.sleep(0.03)
    assert not c[b].streams.copied and int(x.board.link[x.number, L.MADE]) >> 32 != 1 and int(x.board.link[x.number, L.LANDED]) >> 32 != 1
    held.set()
    assert come(y, 0, s, into=into)["h"].eq(2).all()


def test_nothing_is_offered_while_an_arrival_is_unsure(cards):
    c = cards(L.Ways(), some=(0, 1, 2))
    plan = types.SimpleNamespace(cut=(S(0, 0, 1), S(1, 1, 2), S(2, 2, 3)))
    x, y, z = (L.links(plan, r, c[r].room(plan.cut), c[r].station, run=1) for r in (0, 1, 2))
    x[1].put(L.Packet(0, 1, 0, 9000, 0), {"h": torch.arange(9000.0)}, [])
    until(lambda: y[1].come is not None or y[1].here)
    until(lambda: 0 in {k for k, _s in y[1].here} and y[1].here[0, 1].sure)
    y.unsure = 1
    y[2].put(L.Packet(0, 2, 0, 10, 0), {"h": torch.ones(10)}, [])
    with pytest.raises(TimeoutError):
        z[2].get(0, 2, 0.1)
    y.unsure = 0
    assert come(z[2], 0, 2)["h"].eq(1).all()


def test_what_is_kept_for_good_waits_until_the_bytes_are_compared(cards):
    c = cards(L.Ways(), some=(0, 3))
    x, y, s = pair(c, 3, 0)
    x.put(L.Packet(0, s, 0, 9000, 0), {"h": torch.ones(9000)}, [])
    into, copy = (lambda p: {"h": torch.zeros(9000)}), y.copy
    slow = Event()

    def held(to, at, n):
        copy(to, at, n)
        if n == L.SEAM and not slow.query():
            c[0].streams.lines[y.stream].put(slow.synchronize)                               # (the last bytes are not read yet)

    y.copy = held
    y.get(0, s, 5, into=into)
    with pytest.raises(TimeoutError, match="not compared"):
        y.sure(0.1)
    slow.e.set()
    y.sure(5)
    y.links.drop("enough")
    with pytest.raises(L.LinkDropped):
        y.sure(1)


def test_ranges_that_do_not_match_one_to_one_are_refused(cards):
    c = cards(only(1, 0, L.PULL), some=(0, 1))
    y, x, s = pair(c, 1, 0)
    c[0].station.reach.far[1].pop()
    y.put(L.Packet(0, s, 0, 100, 0), {"h": c[1].t[HALF: HALF + 400].view(torch.float32)}, [])
    with pytest.raises(L.LinkDropped, match="shows 2 ranges, this card has mapped 1"):
        x.get(0, s, 5, into=lambda p: {"h": torch.zeros(100)})


def test_who_waits_hears_of_the_end_at_once_and_every_wait_has_one(cards):
    c = cards(L.Ways(), some=(0, 1))
    x, y, s = pair(c, 0, 1)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="piece 0 has not come from card 0"):
        y.get(0, s, 0.1)
    heard = []

    def waits():
        try:
            y.get(0, s, 20)
        except L.LinkDropped as exc:
            heard.append((str(exc), time.monotonic()))

    w = threading.Thread(target=waits)
    w.start()
    time.sleep(0.05)
    t1 = time.monotonic()
    x.drop("the client is gone")
    w.join(15)
    assert "the client is gone" in heard[0][0] and heard[0][1] - t1 < 10                         # (of the 20 s it would have waited)
    x.close(), y.close()
    with pytest.raises(ValueError, match="behind run"):
        L.links(types.SimpleNamespace(cut=(S(0, 0, 1), S(1, 1, 2))), 0, [], c[0].station, run=1)


def test_a_card_that_comes_late_to_a_prompt_that_is_over_is_told(cards):
    c = cards(L.Ways(), some=(0, 1))
    plan = types.SimpleNamespace(cut=(S(0, 0, 1), S(1, 1, 2)))
    x = L.links(plan, 0, [], c[0].station, run=1)
    x.drop("too slow")
    for l in x.values():
        l.close()
    with pytest.raises(L.LinkDropped, match="too slow"):
        L.links(plan, 1, c[1].room(plan.cut), c[1].station, run=1)
    assert int(c[1].board.card[1, L.BUSY]) == 0
    a, b, s = pair(c, 0, 1, run=2)
    a.put(L.Packet(0, s, 0, 4, 0), {"h": torch.ones(4)}, [])
    assert come(b, 0, s)["h"].eq(1).all()


def test_one_packet_at_a_time_and_a_place_is_free_only_behind_what_reads_it(cards):
    c = cards(only(0, 1, L.PUSH), some=(0, 1))
    x, y, s = pair(c, 0, 1)
    one, two, three = ({"h": torch.full((3000,), float(i))} for i in (1, 2, 3))
    first = x.put(L.Packet(0, s, 0, 3000, 0), one, [])
    first.wait(5)
    assert x.sent(0, s)
    second = x.put(L.Packet(1, s, 3000, 3000, 0), two, [], seconds=1)
    with pytest.raises(TimeoutError, match="card 1 has not taken piece 1"):
        x.put(L.Packet(2, s, 6000, 3000, 0), three, [], seconds=0.1)
    _p, parts, _t = y.get(0, s, 5)
    reads = Event()
    y.done(0, s, after=[reads])
    time.sleep(0.05)
    assert parts["h"].eq(1).all() and not second.query()
    reads.e.set()
    second.wait(5)
    assert come(y, 1, s)["h"].eq(2).all()
    x.put(L.Packet(2, s, 6000, 3000, 0), three, [], seconds=1)


def test_the_last_place_waits_for_the_oldest_piece(cards):
    """A card with two segments and two places: the younger pieces of one link do not take the place the older piece needs that comes over the other one."""
    c = cards(L.Ways(), some=(0, 1, 2))
    plan = types.SimpleNamespace(cut=(S(0, 0, 1), S(1, 1, 2), S(2, 2, 3), S(1, 3, 4)))
    x, y, z = (L.links(plan, r, c[r].room(plan.cut, 2), c[r].station, run=1) for r in (0, 1, 2))
    h = lambda i: {"h": torch.full((100,), float(i))}                                      # noqa: E731
    x[1].put(L.Packet(0, 1, 0, 100, 0), h(0), []).wait(5)
    young = x[1].put(L.Packet(1, 1, 0, 100, 0), h(1), [])
    time.sleep(0.05)
    assert not young.query()                                 # (one place is free, piece 0 has yet to come back to it)
    z[3].put(L.Packet(0, 3, 0, 100, 0), h(7), []).wait(5)
    y[1].get(0, 1, 5)
    y[1].done(0, 1, after=[])
    young.wait(5)
    assert come(y[3], 0, 3)["h"].eq(7).all() and come(y[1], 1, 1)["h"].eq(1).all()


def test_the_rows_that_are_there_already(cards):
    c = cards(only(1, 0, L.PULL), some=(0, 1))
    y, x, s = pair(c, 1, 0)
    h = c[1].t[HALF - 20000 * 4: HALF + 20000 * 4].view(torch.float32).view(1000, 40)       # (over the end of a range: the others see its halves apart)
    h.copy_(torch.randn(1000, 40))
    y.put(L.Packet(0, s, 0, 1000, 0), {"h": h, "pre": torch.arange(12.0)}, [])
    _p, parts, there = x.get(0, s, 5, into=lambda p: {"h": torch.zeros(1000, 40), "pre": torch.zeros(12)})
    rows = [r for r, _e in x.rows(0, s)]
    assert rows[-1] == 1000 and len(rows) == 10 and rows == sorted(rows)
    n, ev = x.rows(0, s)[len(rows) // 2]
    ev.synchronize()
    assert torch.equal(parts["h"][:n], h[:n]) and parts["pre"].eq(torch.arange(12.0)).all()
    there.synchronize()
    assert torch.equal(parts["h"], h)


# ---- arithmetic ------------------------------------------------------------------------------------------------------------------------------------------------
class Paths:
    """Seats 0 and 1 the 3080s, 2 and 3 the V100s. ``seen`` = the seats whose arenas the others have mapped, ``writes`` = what the V100s have measured into the 3080s."""

    def __init__(self, seen=(0, 1), writes=11.0, reads=12.0):
        self.gbps = {(r, s): reads if s > 1 else 24.0 for r in (-1, 0, 1, 2, 3) for s in seen if r != s}
        self.writes = {(w, t): writes for w in (2, 3) for t in (0, 1)}

    def ok(self, reader, source):
        return (reader, source) in self.gbps


def test_who_copies():
    plan, row = (list(L.crossings(CUTS[k]).values()) for k in ("plan", "row"))
    assert plan == [(0, 3), (3, 1), (1, 0), (0, 4), (4, 2), (2, 0)]
    every = L.ways(Paths(seen=(0, 1, 2, 3)), [1, 2, 3, 4])
    assert every == SEEN and every.of(plan, range(5)) == [(L.PUSH, -1), (L.PULL, 3), (L.PULL, 1), (L.PUSH, -1), (L.PULL, 4), (L.PULL, 2)]
    assert every.of(row, range(5)) == [(L.PUSH, -1), (L.PULL, 1), (L.PULL, 2), (L.PULL, 3), (L.PULL, 4)]
    quick = L.ways(Paths(seen=(0, 1, 2, 3), writes=12.0, reads=3.0), [1, 2, 3, 4])           # (a V100's memory reads slowly: it writes itself where it can)
    assert quick.of(plan, range(5))[1] == (L.PUSH, -1) and quick.of(row, range(5))[3:] == [(L.PULL, 3), (L.PULL, 4)]
    some = L.ways(Paths(), [1, 2, 3, 4])                     # (nobody sees a V100: windows in the 3080s' rooms)
    assert some == TABLES["rig"] and some.of(plan, range(5)) == [(L.VIA, 1), (L.PUSH, -1), (L.PULL, 1), (L.VIA, 2), (L.PUSH, -1), (L.PULL, 2)]
    assert some.of(row, range(5)) == [(L.PUSH, -1), (L.PULL, 1), (L.PULL, 2), (L.VIA, 1), (L.VIA, 2)]
    assert some.of([(0, 3), (3, 0)], (0, 3)) == [(L.RAM, -1)] * 2                            # (no 3080 takes part: nobody has a room for a window)
    slow = L.ways(Paths(writes=0.3), [1, 2, 3, 4])
    assert slow.of(plan, range(5)) == [(L.VIA, 1), (L.RAM, -1), (L.PULL, 1), (L.VIA, 2), (L.RAM, -1), (L.PULL, 2)]
    assert set(L.ways(None, [1, 2, 3, 4]).of(plan, range(5))) == {(L.RAM, -1)}


def test_a_v100_that_only_the_other_one_sees_needs_no_ram(cards, monkeypatch):
    """The 5090 and the 3080s do not map a V100's memory (there is an end to what a card can map); a V100 writes a 3080, reads it, and reads the other V100 through their driver."""
    paths = Paths(writes=12.3)
    paths.gbps.update({(2, 3): 12.0, (3, 2): 12.0})
    w = L.ways(paths, [1, 2, 3, 4])
    plan, row = (list(L.crossings(CUTS[k]).values()) for k in ("plan", "row"))
    assert w.of(plan, range(5)) == [(L.VIA, 1), (L.PUSH, -1), (L.PULL, 1), (L.VIA, 2), (L.PUSH, -1), (L.PULL, 2)]
    assert w.of(row, range(5)) == [(L.PUSH, -1), (L.PULL, 1), (L.PULL, 2), (L.PULL, 1), (L.VIA, 1)]
    link = lambda a, b, way: types.SimpleNamespace(src=a, dst=b, way=way)                   # noqa: E731
    assert [w.name(link(*x)) for x in ((0, 3, L.VIA), (3, 1, L.PUSH), (1, 0, L.PULL), (3, 4, L.PULL), (4, 0, L.VIA), (4, 0, L.RAM))] == ["barlink", "barlink", "barlink", "nvidia", "barlink", "ram"]
    said, guard = [], types.ModuleType("flliper.srt.formhp_way_guard")
    guard.note = lambda *a: said.append(a)
    import flliper.srt as srt

    monkeypatch.setitem(__import__("sys").modules, "flliper.srt.formhp_way_guard", guard)
    monkeypatch.setattr(srt, "formhp_way_guard", guard, raising=False)
    c = cards(only(0, 1, L.PUSH), some=(0, 1))
    x, y, s = pair(c, 0, 1)
    assert ("handoff", 0, 1, "barlink", None, "") in said
    x.put(L.Packet(0, s, 0, 3000, 0), {"h": torch.ones(3000)}, []).wait(5)
    y.get(0, s, 5)
    for l in pair.ends[0].values():
        l.close()
    until(lambda: any(a[:4] == ("handoff", 0, 1, "barlink") and a[4] for a in said))


def test_the_rings_do_not_overlap():
    each = [(L.VIA, 1), (L.PUSH, -1), (L.PULL, 1), (L.VIA, 2), (L.RAM, -1), (L.PULL, 2), (L.VIA, 1), (L.PULL, -1), (L.RAM, -1)]
    assert L.rings(each, 16) == [(1, 0, 8), (-1, 0, 0), (1, 8, 2), (2, 0, 8), (-1, 0, 7), (2, 8, 2), (1, 10, 8), (-1, 7, 2), (-1, 9, 7)]
    with pytest.raises(RuntimeError, match="in the RAM"):
        L.rings([(L.RAM, -1)] * 2, 3)
    plan = types.SimpleNamespace(cut=CUTS["plan"])
    assert [L.window_bytes(plan, c, SEEN) // L.CUT for c in range(5)] == [0, 2, 2, 2, 2] and [L.window_bytes(plan, c, TABLES["rig"]) // L.CUT for c in range(5)] == [0, 10, 10, 0, 0]


def test_bytes():
    parts = (("h", (25000, 4, 5120), "float16"), ("pre", (25000, 4), "float32"), ("w", (0, 512), "float32"))
    assert L.place_bytes(parts) == 25000 * 40960 + -(-400000 // 256) * 256
    small = (("h", (1000, 4, 4), "float16"), ("pre", (100, 4), "float32"), ("w", (0, 512), "float32"))
    assert L.cuts(small) == [L.Cut(1, 0, 1600), *[L.Cut(0, a, min(4096, 32000 - a)) for a in range(0, 32000, 4096)]]
    assert [sorted(i for i, _at in some) for some in L.pack(range(9), L.cuts(small))] == [[0], [1], [2], [3], [4], [5], [6], [7], [8]]
    assert L.pack([0, 8], L.cuts(small)) == [[(0, 0)], [(8, 0)]] and L.pack([0, 1], [L.Cut(0, 0, 100), L.Cut(1, 0, 100)]) == [[(0, 0), (1, 128)]]
    plan = types.SimpleNamespace(cut=CUTS["plan"])
    assert L.card_bytes(plan, lambda s: 100 * s, places=2) == {0: 0, 3: 200, 1: 400, 4: 800, 2: 1000}
    assert L.host_bytes() > 16 * 4096


def test_a_packet_that_does_not_fit_says_so(cards):
    c = cards(L.Ways(), some=(0, 1))
    x, y, s = pair(c, 0, 1, rooms={"streams": c[1].t[:1000]})
    x.put(L.Packet(0, s, 0, 3000, 0), {"h": torch.ones(3000)}, [])
    with pytest.raises(L.LinkDropped, match="does not fit a place"):
        y.get(0, s, 5)
    with pytest.raises(ValueError, match="not contiguous"):
        x.put(L.Packet(1, s, 0, 10, 0), {"h": torch.ones(10, 10).t()}, [])
