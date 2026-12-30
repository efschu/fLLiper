# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SEAT-PAGES: the K/V ring of Mistral Large 5 follows the requests, as its states do. CPU only: the ring's own kernels on the host simulation, the arenas on a driver that knows which bytes have pages.

(1) the sizes: what one conversation takes, 95B and 422B, and that the plan books what the pool takes;
(2) the ring's size goes onto the rounds' stream behind the pages when it grows, in front of the fence when it shrinks, and never while the C++ engine sends the rounds;
(3) no resolve puts a block where no page is, whatever comes and goes, and every translated row holds the host copy's bytes."""
from __future__ import annotations

import contextlib
import os
import random
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

from flliper.srt import formhp_kvstream as KS
from flliper.srt import formhp_one_piece as O
from flliper.srt import formhp_seat_pages as P
from flliper.srt import formhp_seats as FS
from flliper.srt.mem_cache import sparse_mqa_kv_pool as SP
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_kvstream_1102 import POOL_ROWS, RB, _fill
from test_formhp_statecache_1029 import FakeDriver
from test_ml5_pool_in_one_piece_1228 import CAP, G, SPARE, Seats, _clean  # noqa: F401

register_cpu_ci(est_time=210, suite="base-a-test-cpu")
PAGES = {1: 1024, 2: 1024, 3: 1536, 4: 2048}                      # (as ring_slots: nothing more up to the second seat)
CHUNK = 1 << 14


class Pages(FakeDriver):
    """Its own arena: which bytes have pages (``on``), ``left`` more pieces may get some."""

    def __init__(self):
        super().__init__(gran=CHUNK)
        self.on, self.left = set(), 1 << 30

    def create(self, size, device, loc):
        if self.left <= 0:
            raise RuntimeError("out of memory")
        self.left -= 1
        return super().create(size, device, loc)

    def map(self, ptr, size, handle):
        super().map(ptr, size, handle)
        self.on.add(ptr)

    def unmap(self, ptr, size):
        super().unmap(ptr, size)
        self.on.discard(ptr)


@pytest.fixture
def ring(monkeypatch):
    """Two layers whose arenas are the real PrefixArenas; ``layers`` = (LayerStream, host K, host V), ``drivers`` theirs."""
    monkeypatch.setitem(FS._RING, "arenas", [])
    monkeypatch.setitem(FS._RING, "streams", [])
    layers, drivers, arenas = [], [], []
    for k in range(2):
        pair = []
        for _ in range(2):
            drv = Pages()
            drivers.append(drv)
            pair.append(FS.PrefixArena(PAGES[CAP] * 4, RB, "cuda:0", chunk_rows=1, driver=drv, as_tensor=drv.as_tensor, granule=CHUNK))
        hk, hv = _fill(POOL_ROWS, RB, k), _fill(POOL_ROWS, RB, k + 7)
        layers.append((KS.LayerStream(hk, hv, pair[0].t, pair[1].t, PAGES[CAP]), hk, hv))
        arenas += pair
    r = FS.SeatRing([s for s, *_ in layers], arenas, 1, 8, pages_of=PAGES.__getitem__)
    return types.SimpleNamespace(r=r, layers=layers, drivers=drivers, arenas=arenas)


def seats(monkeypatch, ring, log=None, run=None):
    """The seats of the pool's test, with this ring at their mapping thread."""
    s = Seats(monkeypatch)
    s.mapper.ops.ring = ring.r
    s.rt = P.SeatPages(CAP, s.a, s.mapper, slot_bytes=s.e.bytes, row_bytes=s.rows.row_bytes, spare=SPARE, free_mib=lambda: s.free, lent=lambda: s.lent, clock=lambda: s.t, ring=ring.r,
                       rounds=lambda: contextlib.nullcontext(None if log is None else log.append("on the rounds' stream")), in_run=lambda: bool(run))
    return s


def whole(ring):
    """Every place a layer's table names has pages, and none does that nobody counts."""
    for k, (layer, _hk, _hv) in enumerate(ring.layers):
        top = int(layer.page_table.max())
        for a in ring.arenas[2 * k: 2 * k + 2]:
            assert (top + 1) * 4 <= a.mapped_rows() and all(a.mapped[: a.mapped_rows() * RB // a.chunk_bytes])


# ---- (1) ------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,layers,cap,today,one,two,all_", [("95B", 32, 8, 545, 136, 136, 545), ("422B", 12, 4, 204, 204, 204, 408)])
def test_what_the_ring_takes(name, layers, cap, today, one, two, all_, monkeypatch):
    """Four rows of a request, two a seat, 2 050 pages a row. In whole granules it is a little more, and the ring is as large as they are."""
    assert SP.ring_grows(cap, 4, 2048, {}) and not SP.ring_grows(2, 4, 2048, {}), "two seats need no more than one: nothing to follow"
    assert not SP.ring_grows(cap, 4, 2048, {"FLLIPER_FORMHP_KV_STREAM_SLOTS": "9000"}) and not SP.ring_grows(cap, 4, 2048, {O.ENV: "0"}) and not SP.ring_grows(cap, 4, 2048, {P.ENV: "0"})
    n_layers = layers if name == "422B" else 8
    mib = lambda seats, grows: n_layers * 2 * SP.ring_arena_bytes(SP.ring_slots(seats, 4, 2048), 272, grows) / 2**20   # noqa: E731
    assert mib(1, False) == pytest.approx(one, abs=1) and mib(2, False) == pytest.approx(two, abs=1) and mib(cap, False) == pytest.approx(all_, abs=1)
    for n in (1, 2, cap):
        assert 0 <= mib(n, True) - mib(n, False) < n_layers * 2 * 2, "less than a granule an arena"

    class Arena:
        rb, chunk_bytes = 272, 2 << 20
        chunks_for = lambda self, rows: -(-rows * 272 // (2 << 20))   # noqa: E731

    r = FS.SeatRing([types.SimpleNamespace(n_slots=SP.ring_slots(cap, 4, 2048))], [Arena(), Arena()], 1, 8, pages_of=lambda n: SP.ring_slots(n, 4, 2048))
    assert r.pages_for(1) == r.pages_for(2) == 9637 >= 8200 and r.pages_for(cap) == SP.ring_slots(cap, 4, 2048)
    assert r.bytes_for(cap) == 2 * SP.ring_arena_bytes(SP.ring_slots(cap, 4, 2048), 272, True), "the plan books what the pool takes"


def test_the_qwens_ring_is_as_it_was():
    r = FS.SeatRing([types.SimpleNamespace(n_slots=24720)], [], 8, 2051)
    assert r.pages_for(1) == 4120 and r.pages_for(6) == 24720 and FS.ring_of() is None and FS.ring_device_bytes() == 0


# ---- (2) ------------------------------------------------------------------------------------------------------------------------------
def test_one_conversation_and_its_second(monkeypatch, ring):
    log = []
    s = seats(monkeypatch, ring, log)
    all_, one = ring.r.bytes_for(CAP), ring.r.bytes_for(1)
    assert s.rt.booked_bytes == 5 * G + 4 * 2 * G + all_ and s.rt.idle_bytes() == 0 and one < all_
    s.look(0)
    assert ring.r.mapped_bytes() == one and ring.r.live_pages == ring.r.pages_for(1) == PAGES[1] and s.rt.idle_bytes() == 4 * G + 3 * 2 * G + all_ - one
    calls = [len(d.calls) for d in ring.drivers]
    s.start("a"), s.look(), s.rt.want(2), s.rt.want(2), s.start("b"), s.look()
    assert s.rt.open == 2 and [len(d.calls) for d in ring.drivers] == calls and log == ["on the rounds' stream"], "the second one needs no more of the ring"
    s.now.later = True
    assert s.rt.want(3) == 2 and s.rt.pending_bytes() == G + 2 * G + ring.r.bytes_for(3) - one
    assert ring.r.live_pages == PAGES[1], "not before its pages stand"
    s.now.run()
    assert s.rt.want(3) == 3 and ring.r.live_pages == PAGES[3] and ring.r.mapped_bytes() == ring.r.bytes_for(3) and log == ["on the rounds' stream"] * 2
    s.now.later = False
    s.start("c"), s.end("a"), s.look(), s.check()
    assert s.rt.ids == {2, 3} and ring.r.live_pages == PAGES[2] and ring.r.mapped_bytes() == one


def test_the_word_goes_in_front_of_the_fence(monkeypatch, ring):
    """MUTANT (behind it, or never): a round behind the fence puts a block where the pages are being taken away."""
    log = []
    s = seats(monkeypatch, ring, log)
    s.rt.fence = lambda: log.append(("fence", ring.r.live_pages)) or types.SimpleNamespace(synchronize=lambda: log.append(("waited", ring.r.mapped_bytes())))
    s.look(0, times=1)
    assert log == ["on the rounds' stream", ("fence", PAGES[1]), ("waited", ring.r.bytes_for(CAP))]


def test_nothing_is_written_while_the_engine_sends_the_rounds(monkeypatch, ring):
    log, run = [], [1]
    s = seats(monkeypatch, ring, log, run)
    s.look(0)
    assert log == [] and len(s.rt.ids) == 5 and ring.r.mapped_bytes() == ring.r.bytes_for(CAP), "nothing goes: its size could not be said in the order of the rounds"
    run.clear()
    s.look(0)
    assert len(s.rt.ids) == 1 and ring.r.mapped_bytes() == ring.r.bytes_for(1)
    s.start("a"), run.append(1)
    s.rt.want(3), s.rt.want(3)
    assert s.rt.open == 3 and ring.r.live_pages == PAGES[1], "the pages stand and the others may sit; the ring is told behind the RUN"
    run.clear()
    s.rt.ensure(1)
    assert ring.r.live_pages == PAGES[3]


def test_a_block_above_the_smaller_ring_strands_the_job(monkeypatch, ring):
    s = seats(monkeypatch, ring)
    layer, hk, hv = ring.layers[1]
    monkeypatch.setattr(ring.r, "set_live", lambda _seats: 0)                    # (the word never reaches the kernel)
    layer.resolve(torch.arange(4 * (PAGES[1] + 64), dtype=torch.int32).view(4, -1))
    assert int(layer.page_table.max()) >= PAGES[1]
    s.look(0)
    assert s.rt.count["stranded"] >= 1 and ring.r.mapped_bytes() == ring.r.bytes_for(CAP), "its page stays"


def test_no_memory_half_way(monkeypatch, ring):
    """Of a ring that got pages for one layer only nobody sits on the seat, the pages count, and they go again."""
    s = seats(monkeypatch, ring)
    s.look(0), s.start("a"), s.look()
    ring.drivers[3].left = 0
    assert s.rt.want(3) == 1 and s.rt.want(3) == 2 and s.rt.count["failed"] == 1 and ring.r.live_pages == PAGES[2]
    got = ring.r.mapped_bytes()
    assert ring.r.bytes_for(2) < got < ring.r.bytes_for(3) and s.rt.ring_on == got
    s.look()
    assert ring.r.mapped_bytes() == ring.r.bytes_for(1) and s.rt.open == 1
    ring.drivers[3].left = 1 << 30
    s.rt.want(3)
    assert s.rt.want(3) == 3 and ring.r.live_pages == PAGES[3]


# ---- (3) ------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(4))
def test_requests_come_and_go_while_rounds_read(monkeypatch, ring, seed):
    run = []
    s, rnd, name = seats(monkeypatch, ring, run=run), random.Random(seed), 0
    waiting = 0
    for layer, *_ in ring.layers:                                # (the ring is full, above the smaller one's size too)
        layer.resolve(torch.arange(4 * PAGES[CAP], dtype=torch.int32).view(4, -1))
    assert all(int(layer.page_table.max()) == PAGES[CAP] - 1 for layer, *_ in ring.layers)
    for i in range(36):
        what = rnd.random()
        if what < 0.4:
            waiting += 1
        elif what < 0.7 and s.reqs:
            s.end(rnd.choice(sorted(s.reqs)))
        run[:] = [1] if rnd.random() < 0.2 else []
        s.now.later = rnd.random() < 0.4
        for d in ring.drivers:
            d.left = 0 if rnd.random() < 0.05 else 1 << 30
        if rnd.random() < 0.5:
            s.now.run()
        s.rt.tick(len(s.reqs) + waiting)
        s.t += rnd.random() * 0.06
        may = s.rt.want(len(s.reqs) + waiting)
        while waiting and len(s.reqs) < may:
            waiting, name = waiting - 1, name + 1
            s.start(name)
        s.rt.ensure(len(s.reqs))
        for layer, hk, hv in ring.layers[i % 2:][:1]:           # (a call takes the simulation half a second)
            rows = torch.tensor([b * 4 + c for b in rnd.sample(range(3000), 128) for c in range(4)], dtype=torch.int32).view(1, 512)
            out = layer.resolve(rows)
            assert layer.consistent() and bool((out >= 0).all()) and torch.equal(layer.arena_k[out.reshape(-1).long()], hk[rows.reshape(-1).long()]) and torch.equal(layer.arena_v[out.reshape(-1).long()], hv[rows.reshape(-1).long()])
        whole(ring)
    s.now.later, run[:] = False, []
    for d in ring.drivers:
        d.left = 1 << 30
    s.now.run()
    for k in list(s.reqs):
        s.end(k)
    s.look(0, times=6), s.check(), whole(ring)
    assert ring.r.mapped_bytes() == ring.r.bytes_for(1) == s.rt.ring_on and ring.r.live_pages == PAGES[1]


# ---- the places in the server ---------------------------------------------------------------------------------------------------------
def test_the_pool_is_born_with_such_a_ring_where_the_runner_says_so(monkeypatch):
    born = []
    monkeypatch.setattr(FS, "PrefixArena", lambda rows, rb, device, **kw: born.append((rows, rb, kw)) or types.SimpleNamespace(t=torch.zeros(1), rb=rb, chunk_bytes=CHUNK, mapped=[True], chunks_for=lambda _r: 1))
    monkeypatch.setitem(FS._RING, "arenas", [])
    monkeypatch.setitem(FS._RING, "streams", [])
    FS.make_arenas(64, 8, "cpu", 0, 1)
    assert not born
    FS.ring_by(PAGES.__getitem__)
    try:
        FS.make_arenas(64, 8, "cuda:0", 0, 1)
        assert [b[2] for b in born] == [{"chunk_rows": 1}] * 2 and FS.ring_of() is None
        live = []
        monkeypatch.setattr(FS, "ring_floor_seats", lambda: 2)
        FS.register_ring_streams([types.SimpleNamespace(n_slots=4, set_live_slots=live.append)], 1, 8)
        assert live == [] and FS.ring_of() is not None and FS.ring_device_bytes() == 2 * CHUNK, "it is born whole: the captures use all of it"
    finally:
        FS.ring_by(None)
