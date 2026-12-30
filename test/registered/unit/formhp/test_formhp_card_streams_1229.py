# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CARD-OUT with two streams, as in a server that answers: the rounds run on one, the scheduler's thread works on another beside them. A card goes, or comes, while a round is in the middle of its layers and others
stand behind it.

What the scheduler's thread writes on its own stream is there at once. The word "this seat is out" stopped a round halfway: the 5090 did the rest of it alone, and the card waited for its next layer until it gave up and took
the server with it. Here the 5090 is a line of rounds that go layer by layer and read the word in each, as its kernels do, and the change is made between two layers of one."""
from __future__ import annotations

import contextlib
import os
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import test_formhp_card_out_1229 as W
import torch
from test_formhp_card_out_1229 import _nobody_is_parked  # noqa: F401

from flliper.srt import formhp_cards as CARDS_
from flliper.srt.layers.moe import formhp_card_out as O
from flliper.srt.layers.moe import formhp_control as FC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

L, CARDS, TIER = W.L, W.CARDS, W.TIER
GO = 2                                                       # the card that goes


class Stream:
    """``todo`` = what stands on it and has not begun. The scheduler's own has none: it is through with everything at once."""

    def __init__(self, name, todo=None):
        self.name, self.todo, self.waited = name, todo, []

    def query(self):
        return not self.todo

    def wait_stream(self, other):
        self.waited.append(other.name)


class Line:
    """The 5090's rounds, a layer at a time; the partner cards are threads with the real control and the real seat. A layer's request is the word in the card's real window by which it knows that there is one, and what the host
    writes into a window stands on the stream that is current: on the rounds' it has its turn, on the scheduler's it is there."""

    def __init__(self, tmp_path, monkeypatch, behind=CARDS_.behind_the_rounds):
        self.geo, tabs = W.geometry(), W.tables()
        self.fabric, self.ex = W.exchanges(self.geo)
        self.maps = {r: W.a_map(tabs) for r in (0, *CARDS)}
        self.q, self.next, self.mask, self.bad, self.stop, self.now = [], 0, 0, [], False, None
        self.rounds, self.sched = Stream("rounds", self.q), Stream("scheduler")
        self.on, self.hold, wire = [self.sched], False, self.ex[0].transport
        for name in ("put", "set_flag"):
            setattr(wire, name, lambda *a, _real=getattr(wire, name), **k: self._writes(wire, _real, a, k))

        @contextlib.contextmanager
        def stream(s):
            self.on.append(s if s is not None else self.on[-1])
            try:
                yield
            finally:
                self.on.pop()

        monkeypatch.setattr(torch.cuda, "stream", stream)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: self.on[-1])
        self.ctl = FC.HostControl(self.ex[0], 64)
        self.ctl.attach_map(self.maps[0])
        self.ctl.round_fn = lambda: self.next
        self.pulses, pulse = [], self.ctl._wake_idle_peers
        self.ctl._wake_idle_peers = lambda *a, **k: (self.pulses.append(self.on[-1].name), pulse(*a, **k))
        path = str(tmp_path / "board")
        drv = NS(forward_stream=self.rounds)
        self.seats = O.HostSeats(self.ctl, self.maps[0], self._gone, tier_of_seat=W.peer_tier, path=path, **({"behind": lambda: behind(drv)} if behind is not None else {}))
        self.lock, self.said = threading.Condition(), set()
        self.rt = {}
        for r in CARDS:
            rt = self.rt[r] = NS(control=FC.PeerControl(self.ex[r], self.maps[r], 64), tier_map=self.maps[r], exchange=self.ex[r], _cursor=NS(round=0), lanes=None, device=torch.device("cpu"))
            rt.control.round_fn = lambda rt=rt: rt._cursor.round
            rt.card_out = O.PeerSeat(rt, path=path)
        self.threads = [threading.Thread(target=self._partner, args=(r,), daemon=True) for r in CARDS]
        for t in self.threads:
            t.start()

    def _gone(self, mask):
        if self.on[-1] is self.rounds:
            self.q.append(("word", mask))
        else:
            self.mask = mask

    def _writes(self, wire, real, a, k):
        if self.on[-1] is not self.rounds or not self.q:
            return real(*a, **k)
        payload = wire._pending
        self.q.append(("write", lambda: (setattr(wire, "_pending", payload), real(*a, **k))))

    def _asked(self, r, n, l):
        """Does the card see the request of this layer? (Under the lock.)"""
        ex = self.ex[r]
        return not self.hold and FC.seq_not_older(ex._read_u32(ex.geometry.peer_req_arrive_flag(0)), ex._use(n, l, 0))

    def _partner(self, r):
        """A round of a card: its layers in their order, each when it is asked for. Between two rounds it looks for records, and whether it is to go."""
        rt = self.rt[r]
        while not self.stop:
            rt.control.serving_round = rt._cursor.round
            rt.control.apply_pending()
            if rt.card_out.due():
                if not rt.card_out.park(lambda: self.stop):
                    return
                continue
            n = rt._cursor.round
            with self.lock:
                come = self._asked(r, n, 0)
            if not come:
                time.sleep(0.0002)
                continue
            rt.control.apply_pending()                       # (the record that was there before the request)
            for l in range(L):
                with self.lock:
                    while not self._asked(r, n, l):
                        if self.stop:
                            return
                        self.lock.wait(0.01)
                    self.said.add((r, n, l))
                    self.lock.notify_all()
            rt._cursor.round = n + 1

    # -- the 5090
    def launch(self, n=1):
        for _ in range(n):
            self.q.append(("round", self.next))
            self.next += 1

    def step(self, between=lambda l, moment: None):
        """What stands first on the rounds' stream. ``between(l, moment)``: the scheduler's thread, while the round is in front of its layer ``l`` ("before"), and when the cards are asked for it and have not looked yet ("asked")."""
        what, n = self.q[0]
        if what != "round":
            self.mask = n if what == "word" else self.mask
            self.q.pop(0)
            if what == "write":
                n()
            return
        for l in range(L):
            between(l, "before")
            there = [r for r in CARDS if not self.mask >> (r - 1) & 1]
            with self.lock:
                self.hold = True
                for r in there:
                    self.fabric.windows[r][: 4].view(torch.uint32).fill_(self.ex[0]._use(n, l, 0))
            between(l, "asked")
            with self.lock:
                self.hold = False
                self.lock.notify_all()
                if not self.lock.wait_for(lambda: all((r, n, l) in self.said for r in there), 2.0):
                    self.bad.append(f"round {n} waits in layer {l} for {[r for r in there if (r, n, l) not in self.said]}")
                    break
        self.q.pop(0)

    def drain(self):
        while self.q:
            self.step()

    def until(self, call, what=""):
        """Rounds go on, two ahead of the one that runs."""
        end = time.monotonic() + 20
        while not (got := call()):
            assert time.monotonic() < end and not self.bad, (what, self.bad)
            self.launch(), self.step(), time.sleep(0.0003)
        return got

    def beside(self, call, ahead, at, when="before"):
        """``call`` by the scheduler's thread while a round is at layer ``at`` and ``ahead`` more stand behind it. It is repeated in the rounds after that for as long as it says that it is not the time yet."""
        got, end = [], time.monotonic() + 20

        def between(l, moment):
            if (l, moment) == (at, when) and not got:
                x = call()
                if x[0] != "open":
                    got.append(x)

        behind = lambda: sum(1 for w, _n in self.q if w == "round") - 1                                          # noqa: E731
        while not got:
            assert time.monotonic() < end and not self.bad, self.bad
            while behind() > ahead:
                self.step()
            self.launch(ahead - behind())
            self.step(between)
            time.sleep(0.0003)
        self.launch(2)
        return got[0]

    def answered(self):
        self.until(self.ctl.acked_nowait)
        self.ctl.verify(block=False)

    def empty(self, r):
        t = self.maps[0].host_tables()[0].numpy()
        for l, e in zip(*np.nonzero(t == TIER[r])):
            self.answered()
            some = np.array([W.cells_to(self.maps[0], int(l), int(e), W.fw.TIER_CPU)], np.int32)
            FC.apply_cells(self.maps[0], some)
            self.ctl.send(some, FC.tier_map_digest(self.maps[0]))

    def goes(self, ahead, at, when="before"):
        self.empty(GO)
        self.answered()
        self.pulses.clear()                                  # (a table change of the exchange is sent where nothing is out)
        assert self.beside(lambda: self.seats.ask_to_leave(GO - 1), ahead, at, when) == ("ready", "")
        self.answered()
        assert self.beside(lambda: self.seats.leave_now(GO - 1), ahead, at, when) == (True, "")
        self.drain()
        end = time.monotonic() + 2.0
        while not self.seats.parked(GO - 1)[0] and time.monotonic() < end:
            time.sleep(0.001)
        return self.seats.parked(GO - 1)[0]

    def comes(self, ahead, at, when="before"):
        self.answered()
        assert self.beside(lambda: self.seats.ask_to_join(GO - 1), ahead, at, when) == ("ready", "")
        assert self.beside(lambda: self.seats.join_now(GO - 1), ahead, at, when) == (True, "")
        self.drain()

    def close(self):
        self.stop = True
        for t in self.threads:
            t.join(10.0)


@pytest.fixture
def line(tmp_path, monkeypatch):
    made = []

    def make(**k):
        made.append(Line(tmp_path, monkeypatch, **k))
        return made[-1]

    yield make
    for x in made:
        x.close()


def _rounds_of(x, r):
    return {n for q, n, _l in x.said if q == r}


@pytest.mark.parametrize("ahead", (0, 1, 3))
@pytest.mark.parametrize("at", range(L))
@pytest.mark.parametrize("when", ("before", "asked"))
def test_a_card_goes_and_comes_in_the_middle_of_a_round(line, ahead, at, when):
    x = line()
    x.until(lambda: x.next > 4)
    assert x.goes(ahead, at, when), (x.bad, x.rt[GO]._cursor.round, x.seats.of)
    first = x.seats.of[GO - 1]["round"]
    x.launch(3), x.drain()
    x.comes(ahead, at, when)
    x.launch(3), x.drain()
    x.until(lambda: x.rt[GO]._cursor.round == x.next)
    assert not x.bad and x.mask == 0
    every, its = set(range(x.next)), _rounds_of(x, GO)
    gap = every - its
    assert gap == set(range(first, max(gap) + 1)) and len(gap) >= 3, "every round in front of the change with it, and every one behind it without"
    assert all((GO, n, l) in x.said for n in its for l in range(L)), "and each from its first layer to its last"
    assert x.pulses and set(x.pulses) == {"rounds"}, "a pulse is written onto the word a request comes by: behind the rounds that are out"
    assert x.sched.waited == [], "the scheduler's stream does not wait for a round"


@pytest.mark.parametrize("at", range(1, L))
def test_a_word_on_the_schedulers_own_stream_ends_a_round_halfway(line, at):
    """The server as it was, and what this world is for."""
    x = line(behind=None)
    x.until(lambda: x.next > 4)
    assert not x.goes(1, at)
    n = x.rt[GO]._cursor.round
    assert n == x.seats.of[GO - 1]["round"] - 2 and {l for r, m, l in x.said if (r, m) == (GO, n)} == set(range(at)) and not x.bad, "it stands in the round that ran then, and waits for the layer behind the word"


@pytest.mark.parametrize("at", range(L))
def test_a_record_on_the_schedulers_own_stream_takes_a_request_away(line, at):
    """The word alone on the rounds' stream is not enough: the pulse of the record is written over the request that has just come, in front of every card's eyes, and the 5090 waits for all of them."""
    x = line()
    x.until(lambda: x.next > 4)
    x.empty(GO)
    x.answered()
    x.drain()
    real = x.ctl.send

    def send(*a, **k):
        x.on.append(x.sched)
        try:
            return real(*a, **k)
        finally:
            x.on.pop()

    x.ctl.send = send
    asked = []
    x.launch(2)
    x.step(lambda l, moment: asked.append(x.seats.ask_to_leave(GO - 1)) if (l, moment) == (at, "asked") else None)
    assert asked == [("open", "asked")] and x.pulses[-1] == "scheduler"
    assert x.bad and f"waits in layer {at} for {list(CARDS)}" in x.bad[0]


def test_on_the_way_back_it_is_the_5090_that_waits(line):
    x = line()
    x.until(lambda: x.next > 4)
    assert x.goes(1, 1)
    x.seats.behind = contextlib.nullcontext
    x.comes(1, 1)
    assert x.bad and f"waits in layer 1 for [{GO}]" in x.bad[0]


def test_where_no_round_is_out_the_next_one_comes_behind_the_word_on_any_stream(line):
    """A server that computes one round after the other launches it on the scheduler's own stream."""
    x = line()
    with CARDS_.behind_the_rounds(NS(forward_stream=x.rounds)):
        assert x.on[-1] is x.rounds and x.rounds.waited == ["scheduler"] and x.sched.waited == []
    assert x.on == [x.sched] and x.sched.waited == ["rounds"]
    x.launch()
    with CARDS_.behind_the_rounds(NS(forward_stream=x.rounds)):
        pass
    assert x.sched.waited == ["rounds"], "a round that is out may wait for a word of this thread"
    x.drain()
    with CARDS_.behind_the_rounds(NS()):
        assert x.on[-1] is x.sched, "without a card there are no streams"


def test_before_the_rounds_stream_is_known_no_card_goes(line, monkeypatch):
    """The word would be there at once, and nothing would say so."""
    x = line()
    x.until(lambda: x.next > 4)
    x.empty(GO)
    x.answered()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    x.seats.behind, n = lambda: CARDS_.behind_the_rounds(NS(forward_stream=None)), x.ctl.n_sent
    assert x.seats.ask_to_leave(GO - 1) == ("open", "RuntimeError: nobody has said yet on which stream the rounds run") and x.ctl.n_sent == n and not x.seats.state
    assert "nobody has said yet" in x.seats._tell({GO - 1}) and x.mask == 0
