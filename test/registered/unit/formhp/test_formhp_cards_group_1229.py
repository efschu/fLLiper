# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CARDS over the real group (test_formhp_card_out_1229: the round loops of the host and of three partner cards over the real exchange, every sum compared with the dense reference's): the whole change, with the real
steps out of the rounds and into them, the real orders, and the errands done by the cards' own round loops. The memory and the mappings are a book that finds out who acts too soon, and at the end the cards' own
(test_formhp_card_leave_1229). The RAM and the exchange of experts are stand-ins here (test_formhp_later_rows_1229, test_formhp_card_empty_1229 have the real ones)."""
from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import test_formhp_card_out_1229 as CG
from test_formhp_card_leave_1229 import _any_rate, _cards, _engine, real  # noqa: F401
from test_formhp_cards_memory_1229 import files_go  # noqa: F401
from test_formhp_card_out_1229 import CARDS, TIER, _nobody_is_parked, group  # noqa: F401

from flliper.srt import formhp_card_orders as CO
from flliper.srt import formhp_cards as FC
from flliper.srt.formhp_placement import peer_tier
from flliper.srt.layers.moe import formhp_card_out as O
from flliper.srt.layers.moe import formhp_later_rows as LR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

L, CPU, G = CG.L, CG.fw.TIER_CPU, 2**30
ALL = [0, *CARDS]


class Book:
    """Who has whose memory mapped, and who has any. Every step looks whether it may be."""

    def __init__(self, g):
        self.g, self.mapped, self.there, self.steps, self.no = g, {r: set(ALL) - {r} for r in CARDS}, dict.fromkeys(CARDS, True), [], {}

    def on(self, rank):
        """The thread of that card's round loop, and no other (the host's own: any)."""
        assert rank == 0 or threading.current_thread() is self.g.threads[rank - 1], f"an errand of card {rank} on {threading.current_thread().name}"

    def unbinding(self, rank, seat):
        self.on(rank)
        assert (seat + 1) not in self.group() or rank and rank not in self.group(), "a mapping goes while the rounds count on the card"
        for i in range(3):                                   # (a few pieces, with rounds between)
            self.steps.append((rank, "unbind", i))
            yield
        self.mapped[seat + 1].discard(rank)
        return []

    def rebinding(self, rank, seat, offer):
        self.on(rank)
        assert self.there[seat + 1] and offer == {"at": seat + 1}
        yield
        if rank != seat + 1:
            self.mapped[seat + 1].add(rank)
        return ""

    def group(self):
        return {r for r in CARDS if r - 1 not in self.g.ctl.away}

    def give_back(self, rank, said):
        self.on(rank)
        assert O.parked() and not self.mapped[rank] and all(said[str(s)] == [] for s in range(-1, 3) if s != rank - 1), (self.mapped, said)
        self.there[rank] = False
        return {"bytes": G, "free": 15 * G, "total": 16 * G}

    def take_again(self, rank):
        self.on(rank)
        self.there[rank] = True
        return {"at": rank}


class Empty:
    """The exchange, an expert a boundary."""

    def __init__(self, x, tier):
        self.x, self.t, self.r = x, tier, next(r for r in CARDS if TIER[r] == tier)
        self.n0 = self.left()

    def left(self):
        return int((self.x.T() == self.t).sum())

    def out(self):
        self.x.bound.add(self.t)

    def back(self):
        self.x.bound.discard(self.t)
        self.want = L

    def names(self):
        return [f"{self.left()} experts live there"] if self.left() else []

    def recall(self):
        return True

    def recall_over(self):
        pass

    def forget_copies(self):
        pass

    def rest(self):
        return max(0, self.want - self.left())

    def holes(self):
        return 0

    def ram_named(self):
        return [f"{self.rest()} experts live in the RAM they borrowed"] if self.rest() else []

    def through(self):
        pass


class Drivers:
    """In the place of :class:`Book`: the cards' real mappings and memory (test_formhp_card_leave_1229), whose drivers' books find out who acts too soon."""

    def __init__(self, g, real):
        import test_formhp_cards_memory_1229 as CM

        self.g, self.card, self.there, self.steps = g, CM.card, CM.Has(), []
        self.out, _libs, self.w = real

    group = Book.group


class Whole:
    def __init__(self, g, tmp_path, real=None):
        self.g, self.book, self.bound = g, Book(g) if real is None else Drivers(g, real), set()
        x = self

        class Tables:
            tier_of = property(lambda _s: x.T())
            cpu_row = property(lambda _s: x.T())

        b, later = self.book, NS(share=NS(layout={"later": {}}), there={}, open={}, cards=tuple(TIER.values()), free=lambda: 60 * G, fits=lambda t, n: "", rows=lambda t, n: 1, forget=lambda t, tables, cpu, h: None, reopen=lambda t: None)
        some = CARDS if real is None else (*CARDS, 4)        # (the real ways are those of four partner cards: the fourth has no part in the rounds here, and a loop that does its orders)
        paths = {r: CO.path_of(str(tmp_path), os.getpid(), r) for r in some}
        self.hands, self.stop, tls = {}, threading.Event(), None if real is None else b.w.tls

        def between(r):
            return {"there": lambda: True, LR.LET_GO: lambda card: None, "stock": lambda on: 0, "unbind": lambda seat: b.unbinding(r, seat), "rebind": lambda seat, offer: b.rebinding(r, seat, offer), "give_back": lambda said: b.give_back(r, said), "take_again": lambda: b.take_again(r),
                    "settled": lambda: b.on(r), "joined": lambda seat: b.on(r)}

        def loop(h):
            while not self.stop.is_set():
                h.turn()
                time.sleep(0.001)

        for r in some:
            memory = lambda r=r: {"free": 15 * G if real is None or not b.there[r] else G, "total": 16 * G, "has": b.there[r]}          # noqa: E731
            do, then = ({"card_memory": memory, "stock_bytes": lambda: 0}, between(r)) if real is None else FC.card_orders(lambda r=r: b.out[r], lambda: None, memory)
            if real is not None:                             # (the RAM's own part is formhp_later_rows', and there is none here)
                do[LR.HOLD], then[LR.LET_GO] = lambda card, need: None, lambda card: None
            as_card = (lambda: None) if real is None else (lambda r=r: setattr(tls, "r", r))
            h = self.hands[r] = CO.Hands(paths[r], do, as_card, then).start()
            turn = lambda h=h, a=as_card: (a(), h.turn())[1]                                                        # noqa: E731
            if r in CARDS:                                   # (three cards in one process: each loop does its own)
                O.ERRANDS.append((lambda h=h, r=r: threading.current_thread() is g.threads[r - 1] and h.open is not None, turn))
            else:
                threading.Thread(target=lambda h=h, a=as_card: (a(), loop(h)), daemon=True).start()

        def host(steps):
            while True:
                try:
                    next(steps)
                except StopIteration as end:
                    return end.value

        leave = NS(why_not=lambda p, s: "", readers=lambda p, s: {r - 1 for r in ALL if r != s + 1}, unbind=lambda p, s: host(b.unbinding(0, s)), rebind=lambda p, s, o: host(b.rebinding(0, s, o)), joined=lambda p, s: None)
        if real is not None:
            from flliper.srt.layers.moe import formhp_card_leave as leave
        rows = NS(nbytes=lambda lay, t, n: G, too_little=lambda n, back=0, free=None: {"why": ""}, take=lambda la, t, *a, **k: la.there.update({t: [(0, G)]}), give=lambda la, t, *a, **k: la.there.pop(t))
        box = {}
        self.seats = g.seats
        g.seats.gone, g.seats.busy = g._gone, lambda s: box["c"].busy(s)
        work = FC.Work(drv=NS(executor=NS(tables=Tables()), holder={}, _bufswap=NS(_old_rounds_over=lambda: True)), seats=g.seats, later=later, orders=CO.Orders(paths, wake=lambda: None), paths=None if real is None else b.out[0], leave=leave,
                       rows=rows, empty=lambda d, t, la: Empty(self, t), enter=(lambda: None) if real is None else (lambda: setattr(tls, "r", 0)))
        self.cards = box["c"] = FC.Cards(work, [FC.Card(0, "5090")] + [FC.Card(r, f"card {r}", tier=peer_tier(r - 1)) for r in some], str(tmp_path / "state"))

    def T(self):
        return self.g.maps[0].host_tables()[0].numpy()

    def boundary(self):
        """What the scheduler's thread does between two rounds."""
        self.cards.tick()
        g = self.g
        if g.ctl.preflight(1) or not g.ctl.acked_nowait():
            return
        for t in TIER.values():
            r = next(r for r in CARDS if TIER[r] == t)
            here = np.argwhere(self.T() == t)
            if t in self.bound and len(here):
                g.move(CG.cells_to(g.maps[0], int(here[0][0]), int(here[0][1]), CPU))
                return
            if t not in self.bound and r in self.book.group() and self.book.there[r]:
                for l in range(L):
                    if not (self.T()[l] == t).any():
                        g.move(CG.cells_to(g.maps[0], l, int(np.flatnonzero(self.T()[l] == CPU)[0]), t))
                        return

    def go(self, seats, widths=(2, 1, 3)):
        """Asked for, and rounds until it is done; every sum is checked."""
        got = self.cards.want(seats)
        assert got["code"] == 202, got
        n, end = 0, time.monotonic() + 60
        while self.cards.changing:
            assert time.monotonic() < end, (self.cards.waits, self.cards.error)
            self.boundary()
            self.g.rounds(widths[n % len(widths)])
            n += 1
        self.cards.thread.join(5)
        self.g.rounds(2, 3)
        return n

    def close(self):
        self.stop.set()
        for h in self.hands.values():
            h.stop = True


@pytest.fixture
def whole(group, tmp_path):
    x = Whole(group, tmp_path)
    yield x
    x.close()


@pytest.mark.parametrize("r", CARDS)
def test_a_card_goes_and_comes_back_while_rounds_run(whole, r):
    x = whole
    x.g.rounds(2, 3)
    for _ in range(2):                                       # (and a second time)
        n = x.go([c for c in ALL if c != r])
        c = x.cards.cards[r]
        assert c.state == FC.OUT and not x.book.there[r] and x.book.group() == set(CARDS) - {r} and not (x.T() == TIER[r]).any() and n > 3, (c.state, c.why)
        asked = x.g.asked[r]
        for _i in range(6):
            x.boundary()
            x.g.rounds(2)
        assert x.g.asked[r] == asked and not (x.T() == TIER[r]).any(), "it computes nothing, and nobody moves in"
        x.go(ALL)
        assert c.state == FC.IN and x.book.there[r] and x.book.group() == set(CARDS) and (x.T() == TIER[r]).any() and x.cards.error == "", (c.state, c.why, x.cards.error)
    assert sum(1 for s in x.book.steps if s[0] in CARDS) == 2 * 3 * (len(CARDS) - 1 + len(CARDS) - 1), "every loop does its part, and the card that goes lets go of all the others"


def test_two_cards_go_and_neither_is_asked_for_the_other(whole):
    """A card that is out has nothing of the next one that leaves."""
    x = whole
    x.go([0, 1, 2])
    n = len(x.book.steps)
    x.go([0, 1])
    assert not [s for s in x.book.steps[n:] if s[0] == 3], "its parked loop has nothing to do"
    assert [x.cards.cards[r].state for r in CARDS] == [FC.IN, FC.OUT, FC.OUT] and not x.book.mapped[2] and not x.book.mapped[3]
    assert x.cards.want([0])["code"] == 409, "one partner stays"
    x.go([0, 1, 3])
    assert x.book.mapped[3] == {0, 1} and 3 in x.book.mapped[1] and not x.book.mapped[2] and [x.cards.cards[r].state for r in CARDS] == [FC.IN, FC.OUT, FC.IN]
    x.go(ALL)
    assert x.book.mapped == {r: set(ALL) - {r} for r in CARDS}
    assert all(c.state == FC.IN for c in x.cards.cards.values()) and x.cards.error == ""


def test_a_card_on_which_something_runs_on_keeps_its_memory_and_computes_again(whole, monkeypatch):
    x = whole
    x.g.rounds(2, 3)
    monkeypatch.setattr(FC, "STUCK_S", 1.0)

    def busy():
        raise RuntimeError("a loader still copies there")

    O.ON_PARK.append(busy)
    x.go([0, 1, 2])
    c = x.cards.cards[3]
    assert c.state == FC.IN and "a loader still copies there" in c.why and x.book.there[3] and x.book.mapped[3] == {0, 1, 2} and x.book.group() == set(CARDS) and (x.T() == TIER[3]).any(), (c.state, c.why)
    asked = x.g.asked[3]
    for _ in range(4):
        x.boundary()
        x.g.rounds(2, 2)
    assert x.g.asked[3] > asked and not O.parked()
    O.ON_PARK.remove(busy)
    x.go([0, 1, 2])
    assert c.state == FC.OUT and not x.book.there[3]
    x.go(ALL)
    assert c.state == FC.IN and x.cards.error == ""


@pytest.mark.parametrize("go", ([1], [3], [1, 3]))
def test_with_the_cards_real_memory_and_ways(files_go, real, group, tmp_path, go):                                          # noqa: F811
    """Rounds, orders, errands, mappings and memory, all of them the server's own: a 3080, a V100, and both, twice; every sum is right and nobody writes into what is somebody else's."""
    x = Whole(group, tmp_path, real)
    every = [0, 1, 2, 3, 4]
    try:
        for _ in range(2):
            x.go([r for r in every if r not in go])
            assert all(x.cards.cards[r].state == FC.OUT and not x.book.card(r).live for r in go) and x.book.group() == set(CARDS) - set(go), {r: (c.state, c.why) for r, c in x.cards.cards.items()}
            for _i in range(5):
                x.boundary()
                x.g.rounds(2, 1)
            x.go(every)
            assert all(c.state == FC.IN for c in x.cards.cards.values()) and x.cards.error == "" and x.book.group() == set(CARDS) and all(p.away == set() for p in x.book.out), x.cards.error
            assert all(x.book.card(r).live and x.book.card(r).untouched() and (x.T() == TIER[r]).any() for r in go)
    finally:
        x.close()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
