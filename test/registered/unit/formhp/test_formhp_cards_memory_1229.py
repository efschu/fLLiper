# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CARDS over the cards' real ways to each other (test_formhp_card_leave_1229: five ranks after their start, two 3080s and two V100s, over drivers that keep a book of whose memory is whose): the whole change with formhp_card_leave itself, every
word through the files the processes really use. What a card gives back is somebody else's at once, and whoever writes there is found out."""
from __future__ import annotations

import os
import resource
import sys
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import test_formhp_card_leave_1229 as LV
import test_formhp_cards_1229 as CT
import torch
from test_formhp_card_leave_1229 import _any_rate, _cards, _engine, real  # noqa: F401

from flliper.srt import formhp_card_orders as CO
from flliper.srt import formhp_cards as FC
from flliper.srt import formhp_pd_link as PL
from flliper.srt.layers.moe import formhp_card_leave as CL
from flliper.srt.layers.moe import formhp_later_rows as LR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

_most = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
resource.setrlimit(resource.RLIMIT_NOFILE, (_most if _most != resource.RLIM_INFINITY else 1 << 16, _most))       # (five processes' files and four cards' memory are open in this one: more than the usual thousand)

G = 2**30


def card(r):
    """A partner card as its driver has it."""
    return LV.CARDS[LV.BDF[r]] if r in LV.BDF else LV.Geforce.all[LV.GEFORCE[r]]


class Has:
    """rank -> has it its memory? (its driver's book)"""

    def __getitem__(self, r):
        return bool(card(r).live)


class Sees:
    """rank -> who has a way to it (the ranks' own words)"""

    def __init__(self, out):
        self.out = out

    def __getitem__(self, r):
        return {x for x in range(5) if x != r and r - 1 not in self.out[x].away}


class Quiet(tuple):
    """pytest prints a test's arguments and what is in an assert that fails, and tensors in a rank's ways lie in memory that may be gone by then: that would end the process."""

    def __repr__(self):
        return "(the cards' world)"


@pytest.fixture(autouse=True)
def files_go():
    """The stand-in drivers' memory is files nobody closes: a few hundred a world."""
    def memory():
        got = set()
        for f in os.listdir("/proc/self/fd"):
            try:
                if "/memfd:" in os.readlink(f"/proc/self/fd/{f}"):
                    got.add(int(f))
            except OSError:
                pass
        return got

    was = memory()
    yield
    for f in memory() - was:
        os.close(f)


@pytest.fixture
def whole(files_go, real, tmp_path, monkeypatch):
    out, _libs, w = real
    x = CT.World(tmp_path, monkeypatch)
    x.memory, x.mapped, hands, paths, stop = Has(), Sees(out), [], {r: CO.path_of(str(tmp_path), os.getpid(), r) for r in (1, 2, 3, 4)}, threading.Event()

    def memory(r):
        free = (G if x.memory[r] else 15 * G) - x.foreign[r]
        return {"free": free, "total": 16 * G}

    monkeypatch.setattr(CL, "_driver", lambda p: (memory(p.seat + 1)["free"], 16 * G))

    def loop(r):
        """A partner card's round loop: a step of what waits for it, a round, a step .."""
        w.tls.r = r
        h = CO.Hands(paths[r], do=orders[r][0], enter=lambda: setattr(w.tls, "r", r), between=orders[r][1]).start()
        hands.append(h)
        while not stop.is_set():
            if r not in x.asleep:
                h.turn()
            time.sleep(0.001)

    orders = {r: FC.card_orders(lambda r=r: out[r], lambda: None, lambda r=r: memory(r)) for r in paths}
    x.asleep = set()                                         # (the cards whose loops do nothing: somebody else's program has broken them)
    for r, (do, between) in orders.items():
        do[LR.HOLD] = lambda card, need, r=r: x.known.add((r, card))
        between[LR.LET_GO] = lambda card, r=r: x.known.discard((r, card))
    loops = [threading.Thread(target=loop, args=(r,), daemon=True) for r in paths]
    for t in loops:
        t.start()
    for name, value in (("leave", CL), ("paths", out[0]), ("orders", CO.Orders(paths))):
        x.cards.w = x.cards.w._replace(**{name: value})
    was, x.cards._run = x.cards._run, lambda *what: (setattr(w.tls, "r", 0), was(*what))
    yield Quiet((x, Quiet(real)))
    x.stop = True
    x.rounds.join(5)
    stop.set()
    for t in loops:
        t.join(5)
    for h in hands:
        h.stop = True


def _says(x, r, out):
    """(the card's state, the last error, has it its memory by its driver's book, and by its own word)"""
    return x.cards.cards[r].state, x.cards.error, x.memory[r], bool(FC.has_memory(out[r]))


def _away(out):
    return [set(p.away) for p in out]


def _carries(real, seat, layer=1, seed=7):
    """An expert goes to the card over the 5090's way and comes back over it."""
    out, libs, _w = real
    him = LV._expert(seed)
    out[0].push(seat, layer, 4, him)
    back = {f: torch.zeros_like(t) for f, t in him.items()}
    out[0].pull(seat, layer, 4, back)
    assert all(torch.equal(back[f], him[f]) and torch.equal(libs[seat + 1][layer].views[f][4], him[f]) for f in LV.FIELDS)


@pytest.mark.parametrize("go", ([3], [4], [3, 4], [1], [2, 3], [1, 3, 4]))
def test_out_and_in_over_the_real_ways(whole, go):
    x, real = whole
    out = real[0]
    ways = LV._ways(out[0])
    reach = lambda: {r: PL.card_reach(p, {}, (1, 2, 3, 4)).far for r, p in enumerate(out)}                      # noqa: E731 -- where a prompt's pipeline finds the others' memory: asked for once, at the start
    seen = reach()
    assert set(seen[0]) == {1, 2, 3, 4} and seen[4][3]
    for turn in range(2):
        CT._change(x, [r for r in range(5) if r not in go])
        for r in go:
            state, why, *has = _says(x, r, out)
            assert state == FC.OUT and has == [False, False] and [r - 1 in a for a in _away(out)] == [True] * 5, (state, why)
        CT._change(x, [0, 1, 2, 3, 4])
        assert all(c.state == FC.IN for c in x.cards.cards.values()) and x.cards.error == "" and LV._ways(out[0]) == ways and _away(out) == [set()] * 5, x.cards.error
        assert reach() == seen, "every process finds every card where it was"
        for r in go:
            _carries(real, r - 1, seed=turn)
            assert card(r).untouched() and _says(x, r, out)[3], "somebody wrote into what was another program's"


def _files():
    """Of this process: {what: how many files are open}."""
    out = {}
    for f in os.listdir("/proc/self/fd"):
        try:
            name = os.readlink(f"/proc/self/fd/{f}").split(":")[0].rstrip("0123456789- ()deleted")
        except OSError:
            continue
        out[name] = out.get(name, 0) + 1
    return out


@pytest.mark.parametrize("out,other", ((4, 3), (4, 1), (1, 2), (1, 4)))
def test_the_others_go_and_come_without_a_card_that_is_out(whole, out, other):
    """Their memory becomes free though its process does nothing any more: it has let go of it before. When it is back every way carries the right bytes again."""
    x, real = whole
    every, ways = [0, 1, 2, 3, 4], LV._ways(real[0][0])
    CT._change(x, [r for r in every if r != out])
    x.asleep.add(out)
    for _ in range(2):
        CT._change(x, [r for r in every if r not in (out, other)])
        assert x.cards.cards[other].state == FC.OUT and not x.memory[other] and x.cards.error == "", x.cards.error
        CT._change(x, [r for r in every if r != out])
        assert x.cards.cards[other].state == FC.IN and x.memory[other] and x.cards.error == "", x.cards.error
        _carries(real, other - 1)
    x.asleep.clear()
    CT._change(x, every)
    assert all(c.state == FC.IN for c in x.cards.cards.values()) and x.cards.error == "" and _away(real[0]) == [set()] * 5 and LV._ways(real[0][0]) == ways
    for r in (1, 2, 3, 4):
        _carries(real, r - 1)
    him, back = LV._expert(9), {f: torch.zeros_like(t) for f, t in LV._expert(9).items()}
    real[0][0].push(other - 1, 1, 4, him)
    w = real[2]
    if real[0][out].ok(out - 1, other - 1):                  # (and it reads the other one itself)
        w.tls.r = out
        try:
            real[0][out].pull(other - 1, 1, 4, back)
        finally:
            w.tls.r = 0
        assert all(torch.equal(back[f], him[f]) for f in LV.FIELDS)


def test_a_card_that_goes_and_comes_leaves_no_file_open(whole):
    """A server whose cards are changed every day runs for months."""
    x, _real = whole
    out, every = [0, 2, 4], [0, 1, 2, 3, 4]
    CT._change(x, out), CT._change(x, every)
    was = _files()
    for _ in range(3):
        CT._change(x, out), CT._change(x, every)
    now = _files()
    assert {k: n for k, n in now.items() if n > was.get(k, 0) + 1} == {}, (was, now)


def test_a_registration_the_driver_keeps_holds_the_memory_until_it_is_gone(whole):
    x, real = whole
    area = int(real[0][0].station.base[3])
    LV.Drv.regs.keeps.add(area)
    assert x.cards.want([0, 1, 2, 3])["code"] == 202
    time.sleep(1.5)
    c = next(c for c in x.cards.state()["cards"] if c["seat"] == 4)
    assert c["state"] == FC.LEAVING and "RTX 5090: its landing area" in c["waiting_for"] and x.memory[4]
    LV.Drv.regs.keeps.clear()
    x.cards.thread.join(30)
    assert x.cards.cards[4].state == FC.OUT and not x.memory[4]


@pytest.mark.parametrize("r", (4, 1))
def test_a_card_that_finds_no_room_stays_out_and_comes_later(whole, r):
    x, real = whole
    CT._change(x, [i for i in range(5) if i != r])
    c = card(r)
    room, c.room = c.room, LV.M2                             # (somebody took the rest of it behind the look at what is free)
    CT._change(x, [0, 1, 2, 3, 4])
    state, why, *has = _says(x, r, real[0])
    assert state == FC.OUT and "out of memory" in why and has == [False, False]
    c.room = room
    CT._change(x, [0, 1, 2, 3, 4])
    assert x.cards.cards[r].state == FC.IN
    _carries(real, r - 1)


class _SleepsOverIt:
    """The orders to the cards: card ``r`` does nothing from the moment on in which it is asked to give its memory back, and nobody waits long for its word."""

    def __init__(self, x, orders, r):
        self.x, self.orders, self.r = x, orders, r

    def all(self, ranks, what, wait_s, **more):
        if what == "give_back" and self.r in ranks:
            self.x.asleep.add(self.r)
            wait_s = 0.3
        return self.orders.all(ranks, what, wait_s, **more)

    def __getattr__(self, name):
        return getattr(self.orders, name)


@pytest.mark.parametrize("r", (4, 1))
def test_a_card_that_gives_its_memory_back_when_nobody_waits_for_it_any_more(whole, r):
    """The change has ended without its word, and the order is done later all the same. Until then the card takes no other one, so nothing it is asked for afterwards can come in front of it: nobody has a way into that memory
    when it goes, no round counts on the card, and it comes back like any other. MUTANT (another order is written over the open one): it would have its memory again, and give it away behind that."""
    x, real = whole
    orders, every = x.cards.w.orders, [0, 1, 2, 3, 4]
    x.cards.w = x.cards.w._replace(orders=_SleepsOverIt(x, orders, r))
    CT._change(x, [i for i in every if i != r])
    c = x.cards.cards[r]
    assert c.state == FC.FAILED and "no answer to 'give_back'" in x.cards.error and x.memory[r] and r not in x.group and x.mapped[r] == set(), (c.state, x.cards.error)
    got = x.cards.want(every)
    assert got["code"] == 409 and "has not answered order" in got["why"] and x.memory[r] and x.mapped[r] == set(), got
    x.cards.w = x.cards.w._replace(orders=orders)
    x.asleep.clear()
    end = time.monotonic() + 20
    while x.memory[r] or orders.answer(r, orders.last[r]) is None:         # (its word comes a moment behind that)
        assert time.monotonic() < end, "it was asked for it"
        time.sleep(0.001)
    assert x.mapped[r] == set() and r not in x.group
    CT._change(x, every)
    assert _says(x, r, real[0]) == (FC.IN, "", True, True) and _away(real[0]) == [set()] * 5
    _carries(real, r - 1)
    assert card(r).untouched()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
