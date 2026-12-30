# SPDX-License-Identifier: Apache-2.0
"""p2p-rest-1228, FORMHP-PD: what a V100 holds comes into the home card's ring by way of the V100's landing area, card to card; page-locked memory is for the rows of the RAM alone. The store, the supply and the lane
board are the real ones, the cards are threads."""
import contextlib
import ctypes
import logging
import random
import threading
import time
import types

import numpy as np
import pytest
import torch

from flliper.srt import formhp_pd_home as H
from flliper.srt.formhp_pd_supply import CARD, OWN, PUSH, RAM, Supply, held_up
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, peer_tier
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_landing as LD
from test_formhp_pd_supply_1228 import Share, routing

try:
    from flliper.srt.layers.moe import formhp_card_station as ST
except ImportError:                                           # (a tree without the landing areas: stand-ins with their names)
    ST = None
try:
    from flliper.srt import formhp_way_guard as G
except ImportError:                                           # (.. without the report of all ways)
    G = None
told = pytest.mark.skipif(G is None, reason="no FORMHP-WAY in this tree")
NG, ND, LAYERS, EXPERTS = 24, 8, 3, 40
GIVE = getattr(LN, "RING_STATION_GIVE", 12)
FIELDS = {"w13": NG, "w2": ND, "su13": NG, "sv13": NG, "su2": ND, "sv2": ND}


def pack(owner, k, by=0, seq=0, raw=False):
    return (int(owner) << 46) | (int(k) << 32)


class Words:
    def __len__(self):
        return 1 << 62

    def __getitem__(self, s):
        return (int(s.start) >> 46) & 63, (int(s.start) >> 32) & 255


class Pool:
    """formhp_card_station.Pool's two questions."""

    def __init__(self, n):
        self.n, self.held = n, {}

    def _of(self, seat):
        h = self.held.setdefault(seat, [None] * self.n)
        h[:] = [None if x is not None and x.ended() else x for x in h]
        return h

    def free(self, seat):
        return self._of(seat).count(None)

    def urge(self, seat):
        pass

    def hold(self, seat, make):
        h = self._of(seat)
        k = h.index(None)
        h[k] = make(k)
        return h[k]


class Station:
    """The landing areas of ``seats`` (names as in formhp_card_station)."""

    def __init__(self, n, seats, layers, fields):
        at, off = 0, {}
        for f, b in fields.items():
            off[f] = (at, b)
            at += -(-b // 64) * 64
        self.geo = types.SimpleNamespace(n=n, off={l: (off, at) for l in range(layers)}, at=lambda l, k: -(1 + l * n + k), stride=at)
        self.mem = {s: np.zeros(n * at, np.uint8) for s in seats}
        self.gbps, self.pool = {}, Pool(n)

    def ok(self, to, source):
        return (to, source) in self.gbps

    def _find(self, at, f):
        l, k = divmod(-1 - at, self.geo.n)
        return k * self.geo.stride + self.geo.off[l][0][f][0]

    def address(self, seat, at, f):
        return self.mem[seat].ctypes.data + self._find(at, f)

    def put(self, seat, layer, k, rows):
        for f, t in rows.items():
            ctypes.memmove(self.address(seat, self.geo.at(layer, k), f), t.data_ptr(), t.numel() * t.element_size())


def station(n, seats=(2, 3), layers=LAYERS, fields=FIELDS):
    """The real one over this process's memory where the tree has it."""
    if ST is None:
        st = Station(n, seats, layers, fields)
    else:
        geo = ST.Places({l: fields for l in range(layers)}, n, 5)
        mem = {s: np.zeros(geo.size, np.uint8) for s in seats}
        st = ST.Station(geo, True, lambda d, s, b: ctypes.memmove(d, s, b), {s: m.ctypes.data for s, m in mem.items()})
        st.mem, st._behind = mem, torch.zeros(1, dtype=torch.int32)              # (both V100s share this object here; every card's process has its own, and the start's check makes the word)
    st.gbps.update({(-1, s): 13.9 for s in seats})
    st.laid = []
    return st


def fields_of(row):
    """An expert as his card holds him."""
    return {f: torch.from_numpy((row[:NG] if b == NG else row[NG:]).copy()) for f, b in FIELDS.items()}


class Card:
    """A card's streams: what is queued on one runs in its order, the streams among each other in any (dice). Nothing runs before somebody asks or waits."""

    def __init__(self, seed):
        self.dice, self.lock, self.all, self.here, self.clock = random.Random(seed), threading.RLock(), [], threading.local(), 0
        self.main = self.Stream()

    def Stream(self, _device=None):
        self.all.append(Stream(self))
        return self.all[-1]

    def Event(self, enable_timing=False):
        return Event(self)

    def current_stream(self, _device=None):
        return getattr(self.here, "stream", self.main)

    @contextlib.contextmanager
    def stream(self, one):
        was, self.here.stream = self.current_stream(), one
        try:
            yield
        finally:
            self.here.stream = was

    def go(self):
        """One thing of one stream that can go on. -> was there one?"""
        with self.lock:
            some = [s for s in self.all if s.queue and s.queue[0][0]()]
            if some:
                self.dice.choice(some).queue.pop(0)[1]()
            return bool(some)


class Stream:
    def __init__(self, card):
        self.card, self.queue = card, []

    def put(self, do, when=lambda: True):
        with self.card.lock:
            self.queue.append((when, do))

    def wait_event(self, ev):
        self.put(lambda: None, lambda: ev.done)

    def synchronize(self):
        while self.queue:
            assert self.card.go(), "it waits for something that is not queued"


class Event:
    def __init__(self, card):
        self.card, self.done = card, False

    def record(self, stream):
        def through():
            self.card.clock += 1
            self.done, self.at = True, self.card.clock

        stream.put(through)

    def query(self):
        for _ in range(self.card.dice.randrange(4)):
            self.card.go()
        return self.done

    def synchronize(self):
        t0 = time.monotonic()
        while not self.done:
            if not self.card.go():
                assert time.monotonic() - t0 < 5, "it waits for something that is not queued"
                time.sleep(1e-4)

    def elapsed_time(self, other):
        return float(other.at - self.at)


class World:
    def __init__(self, monkeypatch, seed=0, places=2, seats=(2, 3), slow=0.0, card=None, arenas=False):
        """``arenas``: the V100s' arenas are mapped like the 3080s' (``formhp_card_direct``)."""
        import flliper.srt.layers.moe as moe

        if ST is None:
            mod = types.ModuleType("flliper.srt.layers.moe.formhp_card_station")
            mod.pack = pack
            monkeypatch.setitem(__import__("sys").modules, mod.__name__, mod)
            monkeypatch.setattr(moe, "formhp_card_station", mod, raising=False)
        monkeypatch.setattr(LN, "RING_STATION_GIVE", GIVE, raising=False)
        rng = random.Random(seed)
        self.share, self.bytes_of, self.pulled, self.landed = Share(LAYERS, EXPERTS, NG, ND, seed), {}, [], []
        self.tier, self.slot, self.row = (torch.full((LAYERS, EXPERTS), -1, dtype=torch.int64) for _ in range(3))
        self.cards = {s: np.random.default_rng(100 + s).integers(0, 255, (LAYERS, EXPERTS, NG + ND), np.uint8) for s in range(4)}
        for l in range(LAYERS):
            for e in range(EXPERTS):
                way = rng.choice(["host", "ram", "ram", 0, 1, 2, 2, 3, 3])
                if way == "host":
                    self.tier[l, e], self.slot[l, e] = TIER_HOST, e
                elif way == "ram":
                    self.tier[l, e], self.row[l, e] = TIER_CPU, (e + 7) % EXPERTS
                    o = int(self.share.offs[l, int(self.row[l, e]), 0])
                    self.bytes_of[l, e] = self.share.flat[o: o + NG + ND].numpy()
                else:
                    self.tier[l, e], self.slot[l, e] = peer_tier(way), EXPERTS - 1 - e
                    self.bytes_of[l, e] = self.cards[way][l, EXPERTS - 1 - e]
        self.words = np.zeros(LN.bytes_needed(4, 8) // 8, np.int64)
        board = LN.LaneBoard(self.words, 4, 8, True)
        self.over, self.silent, self.slow = threading.Event(), set(), slow
        self.land = H.Landing("", NG + ND, 8, types.SimpleNamespace(t=torch.zeros(8 * (NG + ND), dtype=torch.uint8)))
        self.station = station(places, seats)
        self.threads = [threading.Thread(target=self._lane, args=(s,), daemon=True) for s in (2, 3)]
        [t.start() for t in self.threads]
        view = lambda gu, down: types.SimpleNamespace(w13=gu, w2=down, su13=gu, sv13=gu, su2=down, sv2=down)   # noqa: E731
        paths = types.SimpleNamespace(ok=lambda a, b: a == -1 and (b < 2 or arenas), v100={2, 3}, runs=self._runs, station=self.station, reason=lambda to, source: "BAR1 refused it", way=lambda to, source: ("barlink", 26.4) if source < 2 else None)
        self.store = H.HomeStore(device="cpu", tier_map=types.SimpleNamespace(host_tables=lambda: (self.tier, self.slot, self.row)), share=self.share, own=lambda _l: "own", bytes=(NG, ND), as_block=view,
                                 paths=paths, board=board, landing=self.land, copy=lambda d, s, n: ctypes.memmove(d, s, n))
        self.card = card
        if card is not None:
            for name in ("Stream", "Event", "current_stream", "stream"):
                monkeypatch.setattr(torch.cuda, name, getattr(card, name))
            monkeypatch.setattr(torch.cuda, "set_device", lambda *_a: None)
            self.store.streams = [card.Stream()]
            self.store._copy = lambda d, s, n: card.current_stream().put(lambda: ctypes.memmove(d, s, n))
        self.store.open_ring(12)
        self.now, self.met = 0, []
        self.sup = Supply(self.store, self._kernel, lambda _b: EXPERTS, 12, 4, None if card is None else "cpu")

    def _runs(self, seat, l, there, places):
        self.pulled.append(there)
        at = self.cards[seat].ctypes.data + (l * EXPERTS + there) * (NG + ND)
        return [(*places["w13"][:1], at, NG), (*places["w2"][:1], at + NG, ND)]

    def _lane(self, seat):
        def copy(layer, _expert, at, to, ring_id):
            while seat in self.silent and not self.over.is_set():
                time.sleep(1e-3)
            if self.slow:
                time.sleep(random.random() * self.slow)
            have = self.cards[seat][layer, at]
            if ring_id == GIVE:
                assert to[0] == seat
                self.station.laid.append((seat, to[1]))
                self.station.put(seat, layer, to[1], fields_of(have))
            else:
                assert ring_id == LN.RING_LANDING
                self.landed.append(seat)
                to[:] = torch.from_numpy(have.copy())

        lo = LN.SeatLoader(LN.LaneBoard(self.words, 4, 8, False), seat, {GIVE: Words() if ST is None else ST.Words()}, copy)
        lo.open_ring = lambda ring_id: self.land.block.t if ring_id == LN.RING_LANDING else None
        while not self.over.is_set():
            lo.poll()
            time.sleep(1e-4)

    def _kernel(self, _out, _x, block, where, _lanes):
        def look(now=self.now):
            for e, s in where:
                if block == "own":
                    assert int(self.slot[now, e]) == s
                elif not (torch.cat([block.w13[s], block.w2[s]]).numpy() == self.bytes_of[now, e]).all():
                    self.wrong.append((now, e))
                else:
                    block.w13[s] = 0

        self.met += [e for e, _s in where]
        look() if self.card is None else self.card.main.put(look)

    def piece(self):
        self.wrong = []
        try:
            self.sup.begin(range(LAYERS))
            for self.now in range(LAYERS):
                self.met.clear()
                self.sup.add(self.now, None, None, *routing(50, EXPERTS, 4, 1))
                assert sorted(self.met) == list(range(EXPERTS))
        finally:
            self.sup.end()                                    # (its loader copies into this world's memory)
        if self.card is not None:
            self.card.main.synchronize()
        assert not self.wrong

    def count(self, *tiers):
        away = [int(t) for t in self.tier.flatten()]
        return sum(away.count(t) for t in tiers)

    def close(self):
        self.over.set()
        self.sup.end()
        [t.join() for t in self.threads]


@pytest.fixture
def world(monkeypatch):
    made = []
    G and G.forget()

    def make(**kw):
        made.append(World(monkeypatch, **kw))
        return made[-1]

    yield make
    [w.close() for w in made]
    G and G.forget()


@pytest.mark.parametrize("seed, places, slow", [(0, 2, 0.0), (1, 2, 0.002), (2, 1, 0.001), (3, 4, 0.0)])
def test_what_a_v100_holds_comes_through_its_landing_area_and_never_through_page_locked_memory(world, seed, places, slow):
    w = world(seed=seed, places=places, slow=slow)
    for _piece in range(2):
        w.piece()
    sent = 2 * w.count(peer_tier(2), peer_tier(3))
    assert sent and len(w.station.laid) == sent and not w.landed, "every one of them, and none through the host's RAM"
    assert w.sup.total[PUSH] == sent and w.sup.total[RAM] == 2 * w.count(TIER_CPU) and w.sup.total[OWN] == 2 * w.count(TIER_HOST) and w.sup.total[CARD] == len(w.pulled)
    assert {k for _s, k in w.station.laid} == set(range(places)), "all places are used in turn"
    assert int(w.store.clock["paged rows"]) == 2 * sum(int(w.row[l, e]) == EXPERTS - 1 for l in range(LAYERS) for e in range(EXPERTS)), "the rows of the RAM no card may read still go through the other landing place"
    assert G is None or {(n.src, n.dst, n.way, n.gbps) for n in G.noted()} == {(1, 0, G.BARLINK, 26.4), (2, 0, G.BARLINK, 26.4), (3, 0, G.BARLINK, 13.9), (4, 0, G.BARLINK, 13.9)}, "every card's way is said"


@pytest.mark.parametrize("seed, places", [(s, p) for s in range(6) for p in (1, 2, 4)])
def test_on_streams_that_run_as_they_like_every_expert_is_whole_where_the_compute_reads_him(world, seed, places):
    """The copies out of an area have a stream of their own: into no slot before its last reader is through, out of no place behind the next expert, and the compute waits for them as for the others."""
    w = world(seed=seed, places=places, slow=0.0005, card=Card(seed))
    for _piece in range(2):
        w.piece()
    sent = 2 * w.count(peer_tier(2), peer_tier(3))
    assert len({id(a.stream) for a in w.store.areas.values()} | {id(s) for s in w.store.streams}) == 2 + len(w.store.streams) and len(w.station.laid) == sent and not w.landed and round(w.store.clock["area MB"] * 1e6) == sent * sum(FIELDS.values())


@pytest.mark.parametrize("seed", range(4))
def test_a_wave_is_waited_for_until_the_last_of_its_own_copies_is_through(world, seed):
    """What the log says a card stood for goes by the marks of every wave: they are its own, all of them, and the compute has gone on behind the last one."""
    w = world(seed=seed, places=2, card=Card(seed))
    w.piece()
    kinds, waves = {CARD: "card", PUSH: "area", RAM: "RAM"}, []
    begin = w.sup.begin
    w.sup.begin = lambda blocks: (begin(blocks), waves.extend([{kinds[c.source.way] if not (c.source.way == RAM and not c.source.at[2]) else "landed" for c in wave} for wave in w.sup.waves]))[0]
    w.piece()
    assert len(w.sup.held) == len(waves) > 4 and [{way for _was, way, _ev in copies} for _since, _to, copies in w.sup.held] == waves
    for since, to, copies in w.sup.held:
        assert since.at < to.at and all(was.at < ev.at < to.at for was, _way, ev in copies)
    stood, alone = held_up(w.sup.held)
    assert stood == sum(to.at - max(since.at, w.sup.held[0][2][0][0].at) for since, to, _c in w.sup.held) and sum(alone.values()) <= stood and set(alone) <= {"card", "area", "RAM", "landed"}


@pytest.mark.parametrize("without", ["the slot's last reader", "the wave's event", "the place's event"])
def test_each_of_the_three_waits_is_needed(world, without):
    """MUTANTS: the same with one of them left out has wrong bytes somewhere."""
    bad = 0
    for seed in range(8):
        w = world(seed=seed, places=1, card=Card(seed))
        if without == "the wave's event":
            first = w.store._out_of_areas
            w.store._out_of_areas = lambda some, _last, wait, first=first: first(some, {}, wait)
        elif without == "the place's event":
            w.store._mark = lambda stream, first=w.store._mark, st=w.store: None if any(stream is a.stream for a in st.areas.values()) else first(stream)
        else:
            w.store.ahead = lambda coming, first=w.store.ahead, st=w.store: (first(coming), [setattr(a.stream, "wait_event", lambda _ev: None) for a in st.areas.values()])
        try:
            w.piece()
        except (AssertionError, RuntimeError):
            bad += 1
    assert bad


@pytest.mark.parametrize("seed", range(10))
def test_a_v100s_arena_that_is_mapped_is_read_on_a_stream_of_its_own_and_every_expert_is_whole(world, seed):
    """Nobody is asked, no place is used, and what a slower link brings holds nothing up. The log says of every card how fast it came."""
    w = world(seed=seed, card=Card(seed), arenas=True)
    for _piece in range(2):
        w.piece()
    n = [2 * w.count(peer_tier(s)) for s in range(4)]
    assert not w.station.laid and not w.landed and not w.store.areas and w.sup.total[PUSH] == 0 and w.sup.total[CARD] == len(w.pulled) == sum(n)
    assert set(w.store.beside) == {2, 3} and len({id(s) for s in [*w.store.beside.values(), *w.store.streams]}) == 2 + len(w.store.streams)
    assert {c: round(mb * 1e6) for c, (mb, _ms) in w.store.came.items() if c} == {s + 1: k * (NG + ND) for s, k in enumerate(n)} and w.store.all_came[1] == w.store.clock["copies ms"]
    assert all(0 < ms <= w.store.all_came[1] for _mb, ms in w.store.came.values()) and sum(ms for _mb, ms in w.store.came.values()) > w.store.all_came[1], "they came beside each other"
    line = w.store.rates()
    assert line.startswith("FORMHP-PD LINK card 0: ") and [f"from card {c} " in line for c in (1, 2, 3, 4)] == [True] * 4 and "out of RAM " in line
    assert w.store.rates(({c: list(v) for c, v in w.store.came.items()}, list(w.store.all_came))) == "", "nothing came since then"


@pytest.mark.parametrize("without", ["the slot's last reader", "the wave's event"])
def test_both_waits_of_an_arenas_stream_are_needed(world, without):
    """MUTANTS, as above."""
    bad = 0
    for seed in range(8):
        w = world(seed=seed, card=Card(seed), arenas=True)
        st, mine = w.store, []
        if without == "the wave's event":
            mark = st._mark
            st._mark = lambda stream, mark=mark, st=st, mine=mine: (mine.append(mark(stream)) or mine[-1]) if any(stream is s for s in st.beside.values()) else mark(stream)
            for s in st.streams:
                s.wait_event = lambda ev, was=s.wait_event, mine=mine: None if any(ev is m for m in mine) else was(ev)
        else:
            st.ahead = lambda coming, first=st.ahead, st=st: (first(coming), [setattr(s, "wait_event", lambda _ev: None) for s in st.beside.values()])
        try:
            w.piece()
        except (AssertionError, RuntimeError):
            bad += 1
    assert bad


def test_nobody_waits_for_a_place_while_there_is_something_else_to_launch(world):
    """One place a V100, and the ring's slots are not free yet: the first expert of each area and all that comes from elsewhere are launched before the loader stands still for the second."""
    w = world(seed=3, places=1, card=Card(3))
    order, hand, ask = [], w.store._hand_over, H.Area.ask
    w.store._hand_over = lambda runs: (order.append("area" if any(w.card.current_stream() is a.stream for a in w.store.areas.values()) else "rest"), hand(runs))[1]
    H.Area.ask = lambda self, send, now=0: (order.append("waits") if now and self.busy[self.places[self.asked % len(self.places)]] is not None else None, ask(self, send, now))[1]
    try:
        w.piece()
    finally:
        H.Area.ask = ask
    bring = " ".join(order)
    assert "waits" in order and "rest" in order and "area" in order
    assert "waits" not in order[: order.index("rest")], bring[:200]


def test_the_places_are_the_exchanges_again_when_the_piece_is_over(world):
    w = world(places=3)
    seen = []
    first = w.store._send
    w.store._send = lambda c, k: (seen.append([w.station.pool.free(s) for s in (2, 3)]), first(c, k))[1]
    trip = types.SimpleNamespace(done=False, ended=lambda: trip.done)          # an expert of the exchange is still under way when the piece begins
    w.station.pool.hold(2, lambda k: trip)
    w.piece()
    assert all(f == [0, 0] for f in seen), "nobody else gets a place while the piece runs"
    assert w.station.pool.free(3) == 3 and w.station.pool.free(2) == 2 and not trip.done
    assert {k for s, k in w.station.laid if s == 2} == {1, 2}, "the place of the exchange's expert was left alone"


def test_a_piece_that_does_not_begin_keeps_no_place(world, monkeypatch):
    monkeypatch.setattr(H, "SEND_S", 0.1)
    w = world(places=2)
    trip = types.SimpleNamespace(ended=lambda: False)
    [w.station.pool.hold(3, lambda k: trip) for _ in range(2)]                 # (the exchange does not come to an end on seat 3)
    with pytest.raises(RuntimeError, match="no place of seat 3's landing area"):
        w.sup.begin(range(LAYERS))
    w.sup.end()
    assert w.station.pool.free(2) == 2


def test_a_place_somebody_still_writes_into_is_not_handed_on(world, monkeypatch):
    """A piece is given up while the V100 has not answered: the exchange must not get the place before it has."""
    monkeypatch.setattr(LD, "QUIET_S", 0.01)
    monkeypatch.setattr(H, "SEND_S", 0.3)
    w = world(places=2)
    w.silent.add(2)
    w.sup.begin(range(LAYERS))
    t0 = time.monotonic()
    while not w.store.areas[2].filled and time.monotonic() - t0 < 5:
        time.sleep(1e-3)
    w.sup.end()                                               # given up in the middle
    area = w.store.areas[2]
    assert w.station.pool.free(2) < 2 and w.station.pool.free(3) == 2 and not area.places, "seat 2 has been asked and has not answered"
    w.silent.clear()
    t0 = time.monotonic()
    while w.station.pool.free(2) < 2 and time.monotonic() - t0 < 5:
        time.sleep(1e-3)
    assert w.station.pool.free(2) == 2
    w.piece()                                                 # and the next piece is whole


@told
def test_a_v100_without_an_area_still_sends_and_the_report_calls_it_an_error(world, caplog):
    w = world(places=2, seats=(2,))
    G.report(lambda x: [x], 0, name="RTX 5090", ways=[])
    with caplog.at_level(logging.INFO, logger=G.logger.name):
        w.piece()
        w.piece()
    assert set(w.landed) == {3} and {s for s, _k in w.station.laid} == {2}
    said = {n.src: n.way for n in G.noted()}
    assert said == {1: G.BARLINK, 2: G.BARLINK, 3: G.BARLINK, 4: G.RAM}
    bad = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(bad) == 1 and "supply card (rank 4) -> RTX 5090 (rank 0)" in bad[0] and bad[0].endswith("goes over the host's RAM: BAR1 refused it"), "once, not at every piece"


@told
def test_an_area_that_is_switched_off_later_is_an_error_from_then_on(world):
    w = world(places=2)
    w.piece()
    assert not G.over_ram(G.noted()) and not w.landed
    del w.station.gbps[-1, 2]                                 # (the exchange gave the pair up after some failures)
    w.piece()
    assert [(n.src, n.dst) for n in G.over_ram(G.noted())] == [(3, 0)] and set(w.landed) == {2}
