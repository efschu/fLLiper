# SPDX-License-Identifier: Apache-2.0
"""FORMHP-RAM-FAR (flliper/srt/layers/moe/formhp_ram_far): RAM rows no process registered, on their way to the 5090 and back.

The bytes are real, the card is a stand-in whose copies happen when the test says so: ``Card`` keeps every copy of a stream in its order and carries it out at ``run()``. What reads a place too late reads somebody else's expert."""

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
from flliper.srt.layers.moe import formhp_buffer_swap as BS
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_ram_far as FAR
from flliper.srt.layers.moe import formhp_ram_refill as RF
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

GU, DN, L_, RAM, ROWS = 72, 56, 2, 14, 16
FIELDS = {"w13": ("gu", 0, 48), "su13": ("gu", 48, 24), "w2": ("down", 0, 32), "su2": ("down", 32, 24)}


class Card:
    """The copies of the card, in their order; ``run(n)`` carries out the next ``n`` (all)."""

    def __init__(self):
        self.todo, self.lock, self.waits = [], threading.Lock(), []

    def run(self, n=None):
        with self.lock:
            go, self.todo = self.todo[:n], self.todo[len(self.todo[:n]):]
        for f in go:
            f()


class Ev:
    def __init__(self, card, blocking=False):
        self.card, self.there = card, None

    def record(self, stream=None):
        self.there = there = [False]
        with self.card.lock:
            self.card.todo.append(lambda: there.__setitem__(0, True))

    def query(self):
        return self.there is None or self.there[0]

    def synchronize(self):
        t = time.monotonic()
        while not self.query():
            assert time.monotonic() - t < 20, "nobody runs the card"
            time.sleep(0.0005)


class Stream:
    device = "cuda:0"

    def __init__(self, card, name):
        self.card, self.name = card, name

    def wait_event(self, ev):
        self.card.waits.append((self.name, ev))

    def wait_stream(self, other):
        self.card.waits.append((self.name, other.name))

    def synchronize(self):
        self.card.run()


class OnCard(torch.Tensor):
    is_cuda = True


@pytest.fixture
def world(monkeypatch):
    card, rng = Card(), torch.Generator().manual_seed(7)
    monkeypatch.setattr(EF, "current", lambda: NS(ops=NS(cpu_row_fields=lambda layer: FIELDS)))
    monkeypatch.setitem(FAR._MINE, "far", None)
    monkeypatch.setitem(RF._COPIER, "pool", None)
    monkeypatch.setenv(FAR.ENV, "1"), monkeypatch.setenv(RF.ONE_JOB_ENV, "0")      # (the rows a driver knows go by the copy thread here: test_formhp_ram_one_job_1229 has the other way)
    cpu = {l: [NS(gu=torch.randint(0, 256, (GU,), dtype=torch.uint8, generator=rng), down=torch.randint(0, 256, (DN,), dtype=torch.uint8, generator=rng)) for _ in range(RAM)] for l in range(L_)}
    blocks = {l: NS(**{f: torch.zeros(ROWS, nb, dtype=torch.uint8) for f, (_p, _a, nb) in FIELDS.items()}) for l in range(L_)}
    real = {l: NS(**vars(b)) for l, b in blocks.items()}
    for b in blocks.values():
        b.w13 = b.w13.as_subclass(OnCard)
    bare = {int(cpu[l][r].gu.data_ptr()) for l in range(L_) for r in range(RAM - 6, RAM)}          # (the last six rows of every layer)
    asked = []

    def up(block, row, layer, gu, down):
        at = {id(blocks[l]): l for l in blocks}[id(block)]
        assert int(gu.data_ptr()) not in bare, "the driver has been given a row nobody registered"
        with card.lock:
            for f, (part, a, nb) in FIELDS.items():
                card.todo.append(lambda f=f, s=(gu if part == "gu" else down)[a:a + nb]: getattr(real[at], f)[row].copy_(s))

    def out(block, row, layer, gu, down, stream):
        at = {id(blocks[l]): l for l in blocks}[id(block)]
        assert int(gu.data_ptr()) not in bare, "the driver has been given a row nobody registered"
        with card.lock:
            for f, (part, a, nb) in FIELDS.items():
                card.todo.append(lambda f=f, d=(gu if part == "gu" else down)[a:a + nb]: d.copy_(getattr(real[at], f)[row]))
        ev = Ev(card)
        ev.record()
        return ev

    monkeypatch.setattr(RF, "ram_to_row", up)
    monkeypatch.setattr(RF, "row_to_ram", out)
    streams = iter(range(99))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: Stream(card, f"s{next(streams)}"))
    monkeypatch.setattr(torch.cuda, "Event", lambda blocking=False, enable_timing=False: Ev(card, blocking))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: Stream(card, "rounds"))
    far = FAR.Far(lambda at: asked.append(at) or at not in bare, make=lambda n: NS(t=torch.zeros(n, dtype=torch.uint8), pinned=True))
    monkeypatch.setitem(FAR._MINE, "far", far)
    drv = NS(store=NS(cpu=cpu, host=NS(blocks=blocks)), seat_of_tier={})
    return NS(card=card, cpu=cpu, real=real, far=far, drv=drv, bare=bare, asked=asked)


def _wait(what, s=10.0):
    t = time.monotonic()
    while not what():
        assert time.monotonic() - t < s
        time.sleep(0.0005)


def _same(w, l, ram, row):
    r = w.cpu[l][ram]
    return all(bool((getattr(w.real[l], f)[row] == (r.gu if p == "gu" else r.down)[a:a + nb]).all()) for f, (p, a, nb) in FIELDS.items())


def test_a_row_nobody_registered_comes_over_a_place_and_behind_the_rounds(world):
    """RED without the way (the driver is given the row itself), and when the copy does not wait for what the caller's stream has been given."""
    ci = RF.CardIn(world.drv)
    kind, ev = ci.land(0, 5, 0, RAM - 1, 3)
    assert kind == "host" and not ev.query()
    _wait(lambda: ev.fut.done())
    (name, behind), = world.card.waits
    assert name == ci.far_stream.name and isinstance(behind, Ev) and not behind.query()       # the round's own mark, not over yet
    assert not ev.query() and not _same(world, 0, RAM - 1, 3)
    world.card.run()
    assert behind.query() and ev.query() and not ev.failed and _same(world, 0, RAM - 1, 3)
    kind, ev = ci.land(1, 6, 0, 2, 4)                                                         # a registered one goes the straight way
    _wait(lambda: ev.fut.done())
    world.card.run()
    assert ev.query() and _same(world, 1, 2, 4) and BX.STATS["ram_far_in"] >= 1


def test_a_place_is_nobody_elses_before_its_copy_is_through(world):
    """Twelve such rows, eight places, a card that takes its time: the thread waits for a place, the caller for nothing. RED when a place is handed on with its copy: the card reads the next expert out of it."""
    ci = RF.CardIn(world.drv)
    jobs = [(l, RAM - 1 - i, 2 * i + 1) for l in range(L_) for i in range(6)]
    t0 = time.monotonic()
    evs = [ci.land(l, 20 + ram, 0, ram, row)[1] for l, ram, row in jobs]
    assert time.monotonic() - t0 < 5.0 and world.far.room() == 0
    _wait(lambda: sum(e.fut.done() for e in evs) == FAR.PLACES)
    time.sleep(0.05)
    assert sum(e.fut.done() for e in evs) == FAR.PLACES                                       # (the ninth has no place)
    for _ in range(400):
        world.card.run(1)
        time.sleep(0.0005)
        if all(e.query() for e in evs):
            break
    assert all(e.query() for e in evs) and all(_same(world, l, ram, row) for l, ram, row in jobs) and world.far.room() == FAR.PLACES


def test_a_launch_of_the_exchange_waits_where_no_place_is_free(world):
    """Through the exchange's own launch with the CardIn it really has: a group with such a row asks for a place first, and one that finds none comes with the next scan. RED when one of the two lacks what the other asks for."""
    drv = world.drv
    drv._row_backed = lambda l, r: True
    ci = RF.CardIn(drv)
    evs = [ci.land(0, 20, 0, RAM - 1, 0)[1]]                                                    # (the first one makes the copies' stream: who comes behind it is asked whether his row is registered)
    bx = object.__new__(BX.BufSwapHost)
    bx.__dict__.update(drv=drv, v100=set(), next_gid=7, board=NS(free_slots=lambda s: 64), rings={}, ring_wait=False, flights=[], _p2p_off=True, _ram_rf=NS(on=True), _ram_in_way=ci)
    group = lambda layer, expert, dst: BS.Group(layer=layer, moves=[BS.Move(layer, expert, -1, -1, 0, dst)])  # noqa: E731
    home = np.zeros((L_, 30), np.int64)
    home[1, 5], home[1, 6] = RAM - 2, 2
    f = bx._launch(group(1, 5, 9), [0], home)
    assert f is not None and ci.far_room() == FAR.PLACES - 2
    evs += [f.loads[0].event] + [ci.land(0, 21 + i, 0, RAM - 1 - i % 6, 1 + i)[1] for i in range(FAR.PLACES - 2)]
    was = BX.STATS.get("ram_far_waits", 0)
    assert ci.far_room() == 0 and bx._launch(group(1, 5, 11), [0], home) is None and bx._launch_miss == "ring" and BX.STATS["ram_far_waits"] == was + 1
    f = bx._launch(group(1, 6, 10), [0], home)                                                  # (a registered row needs none)
    assert f is not None
    evs.append(f.loads[0].event)
    _wait(lambda: all(e.fut.done() for e in evs))
    world.card.run()
    assert all(e.query() for e in evs) and ci.far_room() == FAR.PLACES and _same(world, 1, RAM - 2, 9) and _same(world, 1, 2, 10)


def test_the_way_back_takes_a_registered_row_first_and_a_place_else(world):
    """RED when the card writes into a row nobody registered."""
    out = RF.CardOut(world.drv)
    for f in FIELDS:
        getattr(world.real[0], f)[5] = torch.randint(0, 256, getattr(world.real[0], f)[5].shape, dtype=torch.uint8)
    ev = out(0, 9, 0, 5, RAM - 1, world.cpu[0][RAM - 1])
    _wait(lambda: len(world.card.todo) >= len(FIELDS) + 1)
    assert not ev.done()
    world.card.run()
    _wait(ev.done)
    assert ev.exception() is None and _same(world, 0, RAM - 1, 5) and BX.STATS["ram_far_out"] >= 1
    rf = NS(out=NS(stream=object()), drv=world.drv)
    pick = lambda free: RF.RamRefill._row_for(rf, (0, 0), free)  # noqa: E731
    assert pick([RAM - 1, RAM - 2, 4, 7]) == 4 and pick([RAM - 1]) == RAM - 1 and pick([]) is None
    for i in range(FAR.PLACES):                                                              # every place on its way: the expert comes a round later
        world.far.order(lambda _f, go: go.wait(20) and None, world.__dict__.setdefault("go", threading.Event()))
    was = BX.STATS.get("ram_far_waits", 0)
    assert pick([RAM - 1]) is None and pick([RAM - 1, 3]) == 3 and BX.STATS["ram_far_waits"] == was + 1
    world.go.set()


def test_a_copy_that_fails_is_told_and_its_place_goes_on(world, monkeypatch):
    """The card breaks off half way: failed, once what had begun is through, and the place is anybody's again. Nobody can say whether it is through: never done, never failed, and that place is nobody's any more."""
    ci, up = RF.CardIn(world.drv), RF.ram_to_row

    def breaks(block, row, layer, gu, down):
        up(block, row, layer, gu, down)
        raise RuntimeError("half way")

    monkeypatch.setattr(RF, "ram_to_row", breaks)
    ev = ci.land(0, 5, 0, RAM - 1, 3)[1]
    _wait(lambda: ev.fut.done())
    assert ev.failed and not ev.query() and not world.card.todo and not world.far._lost       # (the stream was waited for)
    monkeypatch.setattr(Stream, "synchronize", lambda self: (_ for _ in ()).throw(RuntimeError("lost")))
    ev = ci.land(0, 5, 0, RAM - 1, 3)[1]
    _wait(lambda: ev.fut.done())
    assert not ev.failed and not ev.query() and len(world.far._lost) == 1
    with pytest.raises(LN.NotThrough):
        ev.synchronize()
    monkeypatch.setattr(RF, "ram_to_row", up)
    ev = ci.land(1, 5, 0, RAM - 1, 3)[1]
    _wait(lambda: ev.fut.done())
    world.card.run()
    assert ev.query() and _same(world, 1, RAM - 1, 3)


def test_who_takes_a_row_back_hears_of_the_copies_in_line(world):
    """``copies_out``: what this thread has not issued yet a fence on the card knows nothing of. RED when only the other thread's line is asked."""
    ci, go = RF.CardIn(world.drv), threading.Event()
    world.far.order(lambda _f: go.wait(20) and None)
    ev = ci.land(0, 5, 0, RAM - 1, 3)[1]
    assert RF.copies_out(0.1) is False
    go.set()
    assert RF.copies_out(5.0) is True and ev.fut.done()


def test_switched_off_or_without_a_block_the_driver_stages_as_before(world, monkeypatch):
    monkeypatch.setenv(FAR.ENV, "0")
    assert not world.far.far(world.cpu[0][RAM - 1])
    monkeypatch.delenv(FAR.ENV)
    assert FAR.on() and world.far.far(world.cpu[0][RAM - 1])                                 # (it is on unless somebody says otherwise)
    monkeypatch.setenv(FAR.ENV, "1")
    assert world.far.far(world.cpu[0][RAM - 1]) and not world.far.far(world.cpu[0][0])
    n = len(world.asked)
    assert not world.far.far(world.cpu[0][0]) and len(world.asked) == n                      # (the driver is asked once for a row it knows)
    world.far._make = lambda n: (_ for _ in ()).throw(RuntimeError("no memory"))
    assert not world.far.open_block(world.cpu[0][RAM - 1]) and "no memory" in world.far.off and not world.far.far(world.cpu[0][RAM - 1])


@pytest.mark.parametrize("way", ["in", "out"])
def test_the_places_hold_the_largest_expert_whoever_comes_first(world, way):
    """GGUF experts have as many sizes as their layers have mixtures of types. RED before: the first one that came set the size of the places, and every larger one was refused for good."""
    large = NS(gu=torch.arange(9000).to(torch.uint8), down=torch.arange(100).to(torch.uint8))
    world.drv.store.cpu[1] = [large]
    if way == "in":
        ev = RF.CardIn(world.drv).land(0, 5, 0, RAM - 1, 3)[1]
        _wait(lambda: ev.fut.done())
        world.card.run()
    else:
        ev = RF.CardOut(world.drv)(0, 5, 0, 3, RAM - 1, world.cpu[0][RAM - 1])
        _wait(lambda: len(world.card.todo) >= len(FIELDS) + 1)
        world.card.run()
        _wait(ev.done)
    gu, down = world.far.views(FAR.PLACES - 1, large)
    world.far.carry((gu, down), (large.gu, large.down))
    assert world.far.per == 12288 and torch.equal(gu, large.gu) and torch.equal(down, large.down)


@pytest.mark.parametrize("moved", ["to another row", "to another card", "nowhere"])
def test_a_card_that_does_not_find_him_any_more_keeps_its_way(monkeypatch, moved):
    """His copy waited for a place, he moved on, the card answers FAIL. RED before: the card had no way into the RAM until the next start, its coldest experts came from the drive. One that fails with him in his row
    still says so."""
    T, SL = [[0, 4, 1]], [[2, 1, 0]]                                     # expert 1 lies on a V100 (tier 4), row 1
    job = NS(done=lambda: True, exception=lambda: RuntimeError("seat 2 refused the copy into RAM (aux 3)"))
    out = NS(bad=RF.Rests("copy into RAM"))
    drv = NS(holder={}, executor=NS(tables=NS(slot_of=SL)), store=NS(write_cpu_finish=lambda *a: pytest.fail("taken")))
    rf = RF.RamRefill(drv, read=lambda l, e, row: None, out=out)
    rf.run[(0, 4)], rf.src[(0, 4)] = (1, 7, job, 0.0), 1
    if moved == "to another row":
        SL[0][1] = 3
    elif moved == "to another card":
        T[0][1] = 0
    assert rf.adopt(T) == 0 and not rf.run and not rf.done
    assert sorted(out.bad.until) == ([4] if moved == "nowhere" else [])


def test_an_answer_nobody_has_kept_costs_one_expert_and_not_the_way():
    """The board keeps the last answers only. RED before: such a one counted as a refusal, and the card had no way into the RAM until the next start."""
    said = {}
    board = NS(status=lambda seat, seq: said.get(seq, (LN.UNKNOWN, 0)))
    gone, no = RF._PeerOut(board, 2, 5), RF._PeerOut(board, 2, 6)
    said[6] = (LN.FAIL, 3)
    assert gone.done() and isinstance(gone.exception(), LN.NotKept) and not isinstance(no.exception(), LN.NotKept)
    for job, bad in ((gone, []), (no, [4])):
        out = NS(bad=RF.Rests("copy into RAM"))
        rf = RF.RamRefill(NS(holder={}, executor=NS(tables=NS(slot_of=[[2, 1, 0]])), store=NS(write_cpu_finish=lambda *a: pytest.fail("taken"))), read=lambda l, e, row: None, out=out)
        rf.run[(0, 4)], rf.src[(0, 4)] = (1, 7, job, 0.0), 1
        assert rf.adopt([[0, 4, 1]]) == 0 and not rf.run and not rf.done and sorted(out.bad.until) == bad


def test_a_way_that_failed_rests_and_is_tried_again(caplog):
    """RED before: one failure took a card's way into the RAM, and out of it, until the next start."""
    now = [100.0]
    r = RF.Rests("copy into RAM", clock=lambda: now[0])
    assert 4 not in r and r.add(4, "seat 2 refused") == 60.0 and 4 in r and 5 not in r
    assert r.add(4) == 0.0                                                                     # (one that was on its way already when it failed)
    r.good(4)                                                                                  # (.. and one that came through: RED before, it ended the rest at once, and the next one was no longer)
    assert 4 in r and 4 in r.s
    now[0] += 59.9
    assert 4 in r
    now[0] += 0.2
    assert 4 not in r
    for s in (120.0, 240.0, 480.0, 960.0, 1920.0, 3600.0, 3600.0):                             # it fails again and again: longer each time
        assert r.add(4) == s
        now[0] += s
    assert 4 not in r
    r.good(4)
    assert r.add(4) == 60.0                                                                    # one came through: from the beginning
    r.update([4, 5])
    assert 5 in r


def test_the_exchange_goes_back_to_the_straight_way_after_the_rest(monkeypatch):
    """A partner card refuses a RAM row: its next loads go over the record ring; after the rest the straight way is there again, and an expert who comes by it ends the matter."""
    from flliper.srt.layers.moe.formhp_bufswap_exec import BufSwapHost, _Flight, _Load

    now, way = [0.0], RF.CardIn(NS(store=None))
    way.bad = RF.Rests("copy straight out of a RAM row", clock=lambda: now[0])
    bx = BufSwapHost.__new__(BufSwapHost)
    bx.__dict__["_ram_in_way"] = way
    f = _Flight(gid=1, moves=[(0, 7, 3, 2, 4, 1)], loads=[_Load("peer", seat=2, seq=9, ring_id=LN.RING_RAM_IN, key=(0, 7))])
    bx._learn_failed(f, [(f.loads[0], 3)])
    assert 4 in way.bad and way.way(0, 4, 2) is False
    now[0] = 61.0
    assert 4 not in way.bad
    bx._way_good(f)
    assert not way.bad.s
