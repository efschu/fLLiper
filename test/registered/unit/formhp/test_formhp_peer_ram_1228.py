# SPDX-License-Identifier: Apache-2.0
"""formhp_peer_ram: a partner card's copies out of and into RAM its process did not register do not hold the lock its rounds need.

The lane, the loaders of a 3080 and of a V100 (one form) and the swap engine are the real ones, the engine in its CPU build with its lane thread and its ring; the bytes are real. The card's stream and events are
stand-ins that come to an end when the test says so: nothing here waits for a time to pass."""

from __future__ import annotations

import contextlib
import os
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_expert_format as EF
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_bufswap_peer as BP
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_peer_ram as RAM
from flliper.srt.layers.moe import formhp_ram_refill as RF
from flliper.srt.layers.moe import formhp_swap_engine as se
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def test_it_is_off_unless_somebody_asks_for_it(monkeypatch):
    monkeypatch.delenv(RAM.ENV, raising=False)
    assert RAM.on() is False
    monkeypatch.setenv(RAM.ENV, "1")
    assert RAM.on() is True


@pytest.fixture(autouse=True)
def _asked_for(monkeypatch):
    monkeypatch.setenv(RAM.ENV, "1")


LAYERS, RAM_ROWS, ROWS, GU, DN = 2, 24, 16, 72, 56
FIELDS = {"w13": ("gu", 0, 48), "su13": ("gu", 48, 16), "sv13": ("gu", 64, 8), "w2": ("down", 0, 32), "su2": ("down", 32, 8), "sv2": ("down", 40, 16)}
P, V = 1, 4                                                # a 3080, a V100


class Event:
    """What the card's stream has come to: over when ``Event.run`` says that the card runs."""

    run = True

    def record(self, stream):
        self.stream = stream

    def query(self):
        return Event.run

    def synchronize(self):
        assert Event.run


@pytest.fixture
def world(monkeypatch):
    """The host's RAM with every expert's bytes, two partner cards that registered none of it, one lane each."""
    rng = torch.Generator().manual_seed(9)
    monkeypatch.setattr(EF, "current", lambda: NS(ops=NS(cpu_row_fields=lambda layer: FIELDS)))
    flat = torch.randint(0, 256, (LAYERS * RAM_ROWS * (GU + DN),), dtype=torch.uint8, generator=rng)
    at = np.arange(LAYERS * RAM_ROWS).reshape(LAYERS, RAM_ROWS) * (GU + DN)
    share = NS(flat=flat, offs=np.stack([at, at + GU], 2), base_ptr=lambda: int(flat.data_ptr()), pinned=False)
    monkeypatch.setitem(PC.SHARE, "share", share)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(Event, "run", True)
    from flliper.srt import formhp_capture_gate as CG

    monkeypatch.setattr(CG, "pinned_empty", lambda size, dtype, what="": torch.zeros(size, dtype=dtype))
    se.prepare(["cpu"], wait=True)
    assert se.staged_ring(torch.device("cpu"), PC.lane_ring_mib() << 20)
    stream = NS(device=torch.device("cpu"), cuda_stream=0, wait_event=lambda ev: None, synchronize=lambda: None)
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 64) // 8, np.int64), 2, 64, create=True)

    def arena():
        return {l: NS(**{f: torch.randint(0, 256, (ROWS, nb), dtype=torch.uint8, generator=rng) for f, (_p, _a, nb) in FIELDS.items()}) for l in range(LAYERS)}

    a3080, av100, who = arena(), arena(), {}
    ing = NS(dev=None, local_of=lambda l, e: who.get((l, e)), x=NS(read_slot=lambda l, r: {f: getattr(av100[l], f)[r] for f in FIELDS}))

    def land_from(l, e, put, *, slot, stream):
        put(ing.x.read_slot(l, slot))
        who[(l, e)] = slot

    def _land(l, e, rec, *, slot, stream):
        for f, t in ing.x.read_slot(l, slot).items():
            t.copy_(rec[f])
        who[(l, e)] = slot

    ing.land_from, ing._land = land_from, _land
    data = {t: NS(arenas=NS(blocks=a3080), mailbox=NS(codec=None), _shadow={}, _shadow_at={}) for t in (P, V)}
    ld = {P: BP.PeerBufferLoader(data[P], board, 0, torch.zeros(8, dtype=torch.uint8), stream=stream), V: BP.V100PayloadLoader(ing, board, 1, torch.zeros(8, dtype=torch.uint8), stream=stream, data=data[V])}
    drv = NS(seat_of_tier={P: 0, V: 1}, _bufswap=NS(board=board), _row_backed=lambda l, r: True,
             store=NS(cpu={l: [NS(gu=flat[at[l, r]: at[l, r] + GU], down=flat[at[l, r] + GU: at[l, r] + GU + DN]) for r in range(RAM_ROWS)] for l in range(LAYERS)}))
    return NS(share=share, board=board, ld=ld, drv=drv, cards={P: a3080, V: av100}, who=who, stream=stream, monkeypatch=monkeypatch)


def _card_row(w, t, l, r):
    return torch.cat([getattr(w.cards[t][l], f)[r] for f in FIELDS])


def _ram_row(w, l, r):
    row = w.drv.store.cpu[l][r]
    return torch.cat([row.gu, row.down])


def _until(ld, done, looks=20000):
    for _ in range(looks):
        ld.at_round()
        if done():
            return
        time.sleep(0.0002)
    raise AssertionError("it does not come to an end")


@pytest.mark.parametrize("card", [P, V])
def test_out_of_the_ram_by_the_engines_lane(world, card):
    """Eight experts, eight commands: ordered in one look, there with the right bytes, booked, answered."""
    w, ld = world, world.ld[card]
    n, want = int(se.stats.get("peer_ram_in", 0)), {}
    for i in range(8):
        l, r, row = i % LAYERS, 3 + i, 15 - i
        want[(l, row)] = _ram_row(w, l, r).clone()
        w.last = RF.CardIn(w.drv).land(l, 100 + i, card, r, row)
    seat, seq = w.last[1], w.last[2]
    ld.at_round()
    assert ld.ram.stats["in"] == 8 and int(se.stats.get("peer_ram_in", 0)) == n + 8
    _until(ld, lambda: w.board.status(seat, seq)[0] != LN.PENDING)
    assert w.board.status(seat, seq)[0] == LN.DONE and not ld.ram.kept.by
    assert all(torch.equal(_card_row(w, card, l, row), b) for (l, row), b in want.items())
    assert ld.data._shadow[(1, 107)] == 8


@pytest.mark.parametrize("card", [P, V])
def test_into_the_ram_through_the_page_locked_rows(world, card):
    """More experts than there are such rows: they go one behind the other, each with his own bytes, and the RAM round them stays as it was."""
    w, ld, before = world, world.ld[card], world.share.flat.clone()
    out, jobs = RF.CardOut(w.drv), []
    for i in range(3 * RAM.OUT_ROWS):
        l, row, r = i % LAYERS, i, 5 + i
        w.who[(l, 200 + i)] = row
        jobs.append((out(l, 200 + i, card, row, r, w.drv.store.cpu[l][r]), l, row, r))
    _until(ld, lambda: all(j.done() for j, *_ in jobs))
    touched = torch.zeros_like(before, dtype=torch.bool)
    for j, l, row, r in jobs:
        assert j.exception() is None and torch.equal(_ram_row(w, l, r), _card_row(w, card, l, row))
        a = int(w.share.offs[l, r, 0])
        touched[a:a + GU + DN] = True
    assert torch.equal(w.share.flat[~touched], before[~touched]) and ld.ram_out == len(jobs) == ld.ram.stats["out"]
    assert sorted(ld.ram._free) == list(range(RAM.OUT_ROWS)) and not ld.ram._line


@pytest.mark.parametrize("card", [P, V])
@pytest.mark.parametrize("way", ["in", "out"])
def test_the_thread_of_the_rounds_does_not_stand_behind_a_copy(world, card, way, monkeypatch):
    """A copy that cannot go on: the card has not come to it. The look at the lane comes back, and the lock is free for the round's boundary. With the switch off the same copy stands inside the lock."""
    w, ld, go = world, world.ld[card], threading.Event()

    def stands(*_a, **_k):                                 # the driver takes unregistered memory when the card has come to it, not before
        assert go.wait(60)

    real = se.async_done
    monkeypatch.setattr(se, "async_done", lambda hd: real(hd) if go.is_set() else None)
    monkeypatch.setattr(Event, "query", lambda self: go.is_set())
    monkeypatch.setattr(RF, "ram_to_row", stands), monkeypatch.setattr(RF, "row_to_ram", stands)
    monkeypatch.setattr(RF, "fields_of_ram", stands)

    def order():
        if way == "in":
            return RF.CardIn(w.drv).land(0, 7, card, 2, 3)[2]
        w.who[(0, 8)] = 4
        return RF.CardOut(w.drv)(0, 8, card, 4, 9, w.drv.store.cpu[0][9]).seq

    def look():
        with BP._PEER_LOCK:
            looked.set()
            try:
                ld.at_round()
            finally:
                back.set()

    seq, looked, back = order(), threading.Event(), threading.Event()
    t = threading.Thread(target=look)
    t.start()
    assert back.wait(60) and BP._PEER_LOCK.acquire(timeout=60)
    BP._PEER_LOCK.release()
    t.join(60)
    assert w.board.status(ld.loader.seat, seq)[0] == LN.PENDING and not go.is_set()              # it is under way, and nobody stands for it
    go.set()
    _until(ld, lambda: w.board.status(ld.loader.seat, seq)[0] != LN.PENDING)
    go.clear()
    monkeypatch.setenv(RAM.ENV, "0")
    looked, back = threading.Event(), threading.Event()
    w.who.clear()
    order()
    t = threading.Thread(target=look)
    t.start()
    assert looked.wait(60) and not BP._PEER_LOCK.acquire(timeout=0.3) and not back.is_set()      # as before: the round's boundary waits until the card has come to the copy
    go.set()
    t.join(60)
    assert back.is_set()


@pytest.mark.parametrize("card", [P, V])
def test_a_copy_that_comes_to_nothing_is_answered_fail_and_the_others_are_not(world, card, monkeypatch):
    w, ld = world, world.ld[card]
    real, bad = se.async_done, []
    waited = []
    monkeypatch.setattr(se, "async_wait", lambda hd: waited.append(hd) or True)
    monkeypatch.setattr(se, "async_done", lambda hd: False if hd in bad else real(hd))
    seqs = [RF.CardIn(w.drv).land(0, 20 + i, card, i, i)[2] for i in range(3)]
    ld.at_round()
    bad.append(ld.ram.kept.by[seqs[1]].handle)
    _until(ld, lambda: all(w.board.status(ld.loader.seat, s)[0] != LN.PENDING for s in seqs))
    assert [w.board.status(ld.loader.seat, s)[0] for s in seqs] == [LN.DONE, LN.FAIL, LN.DONE] and waited == bad
    assert (0, 21) not in ld.data._shadow and (0, 22) in ld.data._shadow and not ld.ram.coming


def test_a_row_whose_copy_came_to_nothing_takes_the_next_expert(world, monkeypatch):
    """A V100's arena has the expert in the row from the moment his load begins. Where the engine's lane does not bring him, he must not stay there: the row would refuse everybody from then on, and he every other
    row."""
    from flliper.srt.layers.moe import formhp_v100_copies as VC

    w, ld, real, bad = world, world.ld[V], se.async_done, []
    monkeypatch.setattr(se, "async_done", lambda hd: False if hd in bad else real(hd))
    ld.data.discard = lambda l, e: w.who.pop((l, e), None) is not None
    ld.ing.land_from = lambda l, e, put, *, slot, stream: (_free(w, l, slot), put(ld.ing.x.read_slot(l, slot)), w.who.__setitem__((l, e), slot))
    seq = RF.CardIn(w.drv).land(0, 21, V, 1, 6)[2]
    ld.at_round()
    bad.append(ld.ram.kept.by[seq].handle)
    _until(ld, lambda: w.board.status(ld.loader.seat, seq)[0] != LN.PENDING)
    assert w.board.status(ld.loader.seat, seq)[0] == LN.FAIL and not w.who and not VC.coming(ld.data)
    both = [RF.CardIn(w.drv).land(0, 22, V, 2, 6)[2], RF.CardIn(w.drv).land(0, 21, V, 1, 7)[2]]
    _until(ld, lambda: all(w.board.status(ld.loader.seat, s)[0] != LN.PENDING for s in both))
    assert [w.board.status(ld.loader.seat, s)[0] for s in both] == [LN.DONE] * 2 and torch.equal(_card_row(w, V, 0, 6), _ram_row(w, 0, 2)) and torch.equal(_card_row(w, V, 0, 7), _ram_row(w, 0, 1))


def _free(w, l, slot):
    assert (l, slot) not in {(l_, r) for (l_, _e), r in w.who.items()}, f"local slot {slot} is not free"


@pytest.mark.parametrize("card", [P, V])
def test_the_lanes_job_stands_behind_the_last_switch(world, card, monkeypatch):
    """The row a switch has left may still be read by a round that was launched before: the loader's stream waits for the switch, and the job is ordered behind that stream."""
    w, ld, said, real = world, world.ld[card], [], se.submit_async
    monkeypatch.setattr(ld.stream, "wait_event", lambda ev: said.append(("wait", ev)))
    ld.stream.cuda_stream = 77
    monkeypatch.setattr(se, "submit_async", lambda *a, **k: (said.append(("job", k["stream"], k["staged"])), real(*a, **{**k, "stream": 0}))[1])
    ld.data._flip_ev = "the last switch"
    seat, seq = RF.CardIn(w.drv).land(0, 9, card, 1, 2)[1:]
    ld.at_round()
    assert said[-1] == ("job", 77, True) and (card == V or said[0] == ("wait", "the last switch"))      # (a V100's arena keeps the event of the release with the slot: its own fence)
    _until(ld, lambda: w.board.status(seat, seq)[0] == LN.DONE)


@pytest.mark.parametrize("lost", [False, True])
def test_the_card_that_fails_on_the_way_out(world, lost, monkeypatch):
    """The page-locked row is given to the next one only when it is known that the card has done with it."""
    w, ld = world, world.ld[P]
    bad = NS(**{f: getattr(w.cards[P][0], f) for f in FIELDS})
    out, row = RF.CardOut(w.drv), w.drv.store.cpu[0][11]
    before = _ram_row(w, 0, 11).clone()

    class Broken(Event):
        def record(self, stream):
            raise RuntimeError("the card does not take the event")

    if lost:
        def gone():
            raise RuntimeError("nor does it answer")

        w.stream.synchronize = gone
    monkeypatch.setattr(torch.cuda, "Event", Broken)
    job = out(0, 30, P, 2, 11, row)
    for _ in range(4):
        ld.at_round()
    monkeypatch.setattr(torch.cuda, "Event", Event)
    assert torch.equal(_ram_row(w, 0, 11), before) and bad is not None
    if lost:
        assert not job.done() and len(ld.ram._free) == RAM.OUT_ROWS - 1
    else:
        assert job.done() and job.exception() is not None and len(ld.ram._free) == RAM.OUT_ROWS


def test_registered_rows_go_as_before(world):
    """A 3080 with the last rows of every layer unregistered: those by the lane, the others at once."""
    w = world
    pitch = GU + DN
    ram = RAM.Ram(NS(pinned=True, base_ptr=w.share.base_ptr, layout=None))
    assert not any(ram.far(w.drv.store.cpu[l][r].gu) for l in range(LAYERS) for r in range(RAM_ROWS))
    ram._far = None
    ram.share.layout = {"any": 1}
    w.monkeypatch.setattr(PC, "pin_ranges", lambda lay: ([], [(l * RAM_ROWS * pitch + 20 * pitch, 4 * pitch) for l in range(LAYERS)]))
    assert [[r for r in range(RAM_ROWS) if ram.far(w.drv.store.cpu[l][r].gu)] for l in range(LAYERS)] == [[20, 21, 22, 23]] * LAYERS
    assert ram.into(1, None, 0, 5, w.drv.store.cpu[0][3].gu, None, w.stream) is None and ram.out_of(1, None, 0, w.drv.store.cpu[1][19].gu, None, w.stream) is None


@pytest.mark.parametrize("card", [P, V])
def test_an_engine_that_refuses_leaves_the_way_of_before(world, card, monkeypatch):
    w, ld = world, world.ld[card]
    monkeypatch.setattr(se, "submit_async", lambda *a, **k: None)
    seat, seq = RF.CardIn(w.drv).land(1, 60, card, 6, 7)[1:]
    _until(ld, lambda: w.board.status(seat, seq)[0] != LN.PENDING)
    assert w.board.status(seat, seq)[0] == LN.DONE and torch.equal(_card_row(w, card, 1, 7), _ram_row(w, 1, 6)) and ld.ram.stats["refused"] == 1


def test_who_does_not_go_by_the_lanes_answers_waits_for_the_engines_lane(world, monkeypatch):
    """A record that makes a home of an expert whose bytes are on their way, a LAND into the row he comes into, a copy that is given back or sent home: they went by the loader's stream, and the engine's copies are
    not on it."""
    from flliper.srt.layers.moe import formhp_v100_copies as VC

    w, ld, waited = world, world.ld[V], []
    for i, (l, e) in enumerate([(0, 31), (1, 32), (0, 33), (1, 34)]):
        RF.CardIn(w.drv).land(l, e, V, 1, 2 + i)
    ld.at_round()
    hd = {k: x.handle for k, x in ld.ram.coming.items()}
    assert set(hd) == {(0, 31), (1, 32), (0, 33), (1, 34)} == set(VC.coming(ld.data))
    monkeypatch.setattr(se, "async_wait", lambda h: waited.append(h) or True)
    monkeypatch.setattr(VC, "_stream", lambda ing: None)
    gone = []
    ld.ing.owner, ld.ing.state = {1: np.full(ROWS, -1)}, {1: np.zeros(ROWS, np.int64)}
    ld.ing.owner[1][3], ld.ing.state[1][3] = 32, 1
    ld.ing.release = lambda l, e, stream=None: gone.append((l, e, len(waited)))
    ld.data.discard = lambda l, e: gone.append((l, e, len(waited))) or True
    assert not VC.came_to_nothing(NS(ing=ld.ing, data=ld.data), 0, 31) and not VC.came_to_nothing(NS(ing=ld.ing, data=ld.data), 0, 99)
    VC.make_way(ld.data, ld.ing, 1, 40, 3)
    VC._give_back(ld, 0, 33)
    VC._out(NS(ing=ld.ing, data=ld.data), 1, 34, None)
    assert waited == [hd[(0, 31)], hd[(1, 32)], hd[(0, 33)], hd[(1, 34)]] and gone == [(1, 32, 2), (0, 33, 3), (1, 34, 4)]        # each behind his own last byte


def test_who_left_his_row_while_he_stood_in_the_line_is_not_read_any_more(world, monkeypatch):
    """More experts leave a V100 than there are page-locked rows, and one of those in the line goes from his row before it is his turn: his row's memory may be gone."""
    w, ld = world, world.ld[V]
    monkeypatch.setattr(Event, "run", False)
    out, jobs = RF.CardOut(w.drv), []
    for i in range(RAM.OUT_ROWS + 2):
        w.who[(0, 50 + i)] = i
        jobs.append(out(0, 50 + i, V, i, 10 + i, w.drv.store.cpu[0][10 + i]))
    ld.at_round()
    assert len(ld.ram._line) == 2 and not ld.ram._free
    was = _ram_row(w, 0, 10 + RAM.OUT_ROWS).clone()
    del w.who[(0, 50 + RAM.OUT_ROWS)]
    monkeypatch.setattr(Event, "run", True)
    _until(ld, lambda: all(j.done() for j in jobs))
    assert [j.exception() is not None for j in jobs] == [i == RAM.OUT_ROWS for i in range(len(jobs))]
    assert torch.equal(_ram_row(w, 0, 10 + RAM.OUT_ROWS), was) and torch.equal(_ram_row(w, 0, 11 + RAM.OUT_ROWS), _card_row(w, V, 0, RAM.OUT_ROWS + 1)) and len(ld.ram._free) == RAM.OUT_ROWS


@pytest.mark.parametrize("card", [P, V])
def test_no_page_locked_memory_leaves_the_way_of_before(world, card, monkeypatch):
    from flliper.srt import formhp_capture_gate as CG

    w, ld, asked = world, world.ld[card], []

    def none_left(*_a):
        asked.append(1)
        raise RuntimeError("no page-locked memory left")

    monkeypatch.setattr(CG, "pinned_empty", none_left)
    out, jobs = RF.CardOut(w.drv), []
    for i in range(3):
        w.who[(1, 70 + i)] = i
        jobs.append(out(1, 70 + i, card, i, 12 + i, w.drv.store.cpu[1][12 + i]))
    _until(ld, lambda: all(j.done() for j in jobs))
    assert all(j.exception() is None and torch.equal(_ram_row(w, 1, 12 + i), _card_row(w, card, 1, i)) for i, j in enumerate(jobs)) and len(asked) == 1 and ld.ram.stats["refused"] == 3


def test_the_rows_an_expert_leaves_through_take_one_of_any_layer(world):
    """GGUF: the layers' experts differ in size, and the first one out decided. RED before: the larger ones went through the driver's own buffer from then on, the card's rounds behind them."""
    world.share.expert_bytes_max = 9000
    ram = RAM.Ram(world.share)
    assert ram.ready(GU + DN) and ram.ready(9000) and int(ram.rows[0].numel()) == 12288 and not ram.ready(12289)
