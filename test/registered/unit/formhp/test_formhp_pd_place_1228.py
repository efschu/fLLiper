# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD, who lives on a partner card while a long prompt runs (formhp_pd_place): the experts of its own blocks come out of RAM, whoever lived there waits in their rows, and behind the prompt every byte on the card
and in RAM is where it was -- whatever has happened in between. CPU: the arenas and the checkpoint of the room's tests, a cold file beside them."""
from __future__ import annotations

import ctypes
import logging
import os
import random
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from test_formhp_pd_room_1228 import E, H, I, K, KIB, L, MINE, PLAN, Rig, ckpt  # noqa: E402, F401
from test_formhp_pd_supply_1228 import Share, routing  # noqa: E402

from flliper.srt import formhp_pd_place as PL  # noqa: E402
from flliper.srt import formhp_pd_room as R  # noqa: E402
from flliper.srt import formhp_pd_store as S  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_rows as XR  # noqa: E402
from flliper.srt.formhp_pd_supply import OWN, RAM, Supply  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

BLOCKS, END, SLOTS = [2, 3], max(s.end for s in PLAN.cut), 6
LAYOUT = XR.row_layout(H, I, K, K, 2)
NG, ND = XR.row_bytes(H, I, K, K, 2)


class Stage:
    """A partner card with its room, the cold file, the store of its blocks."""

    def __init__(self, ckpt, monkeypatch, *, slots=SLOTS, held=(), **how):
        self.w = w = Rig(ckpt, monkeypatch=monkeypatch, **how)
        self.share, self.row = Share(L, E, NG, ND, 5), torch.full((L, E), -1)
        rng = random.Random(1)
        for l in range(L):
            rows = rng.sample(range(E), E)
            for e in range(E):
                if int(w.T[l, e]) == 3:
                    self.row[l, e] = rows[e]
                    for f, (at, nb) in self.ram(l, e).items():
                        self.share.flat[at: at + nb] = w.bytes[(l, e)][f]
        self.share.held_back = set(held)
        self.before = self.share.flat.clone()
        self.depot = S.Depot.create(None, 5, END, E)
        self.depot.open(1, (w.T, w.S, self.row))
        self.slots, self.known, self.fails = slots, [], None
        names = {l: XA.Exl3ArenaBlock(codebook="mul1", **{f: getattr(w.mods[l], f) for f in XA.FIELDS}) for l in range(L)}
        self.store = S.StageStore(1, self.depot, here=self.share.rows_here, link=S.Link(self.depot, 1, True), device="cpu", share=self.share, own=names.__getitem__, bytes=(NG, ND),
                                  as_block=lambda gu, down: XR.block_from_rows(gu, down, H, I, K, K, "mul1", views=True), copy=self.copy)
        self.store.fields = lambda _b: LAYOUT
        self.here = S.Here(self.store, types.SimpleNamespace(stop=lambda: None, told=str))

    def ram(self, l, e):
        og, od = (int(v) for v in self.share.offs[l, int(self.row[l, e])])
        return {f: ((og if part == "gu" else od) + at, nb) for f, (part, at, nb) in LAYOUT.items()}

    def copy(self, to, at, n):
        if self.fails is not None:
            self.fails()
        ctypes.memmove(to, at, n)

    def open(self, pieces=5):
        self.room = R.rooms(PLAN, {"streams": 160 * KIB, "work": 60 * KIB, "ring": self.slots * (NG + ND)}, 1, here=self.w.card)
        self.store.open_ring(self.slots, memory=self.room["ring"])
        self.here.place(self.room, BLOCKS, pieces, self.known.append, soon=False)
        return self.store.moved

    def compute(self, pieces=2):
        """Every expert's bytes are looked at where the kernel would read them."""
        met, now = [], [0]

        def kernel(_out, _x, block, where, _lanes):
            for e, s in where:
                met.append(e)
                for f in XA.FIELDS:
                    assert torch.equal(getattr(block, f)[s].view(torch.uint8).flatten(), self.w.bytes[(now[0], e)][f]), (now[0], e, f)

        sup = Supply(self.store, kernel, lambda _b: E, self.slots, max(1, self.slots // 2)) if self.slots > 1 else None
        for piece in range(pieces if sup is not None else 0):
            sup.begin(BLOCKS)
            for now[0] in BLOCKS:
                met.clear()
                sup.add(now[0], None, None, *routing(30, E, 3, piece))
                assert sorted(met) == list(range(E))
            sup.end()
        return sup

    def close(self):
        self.here.done()
        R.give_back(self.room)

    def as_ever(self):
        """Nobody is missing, on the card or in RAM."""
        assert self.w.as_ever() and self.store.moved is None and self.store.ring is None
        for l in range(L):
            for e in range(E):
                if int(self.row[l, e]) >= 0:
                    assert all(torch.equal(self.share.flat[at: at + nb], self.w.bytes[(l, e)][f]) for f, (at, nb) in self.ram(l, e).items()), (l, e)
        return True


@pytest.fixture()
def stage(ckpt, monkeypatch):  # noqa: F811
    monkeypatch.delenv(PL.ENV, raising=False)
    return lambda **k: Stage(ckpt, monkeypatch, **k)


@pytest.mark.parametrize("slots", [6, 9, 2])
@pytest.mark.parametrize("how", [{}, {"v100": True}, {"lent": {0: 2, 1: 2}}, {"lent": {}}], ids=["a 3080", "a V100", "with empty rows", "without lent rows"])
def test_the_experts_of_the_cards_blocks_live_there_for_the_prompt(stage, how, slots):
    s = stage(slots=slots, **how)
    in_ram, on_card = (sum(int(t) == tier for t in s.w.T[BLOCKS].flatten()) for tier in (3, MINE))
    for prompt in range(2):                                  # (the second prompt finds what the first one found)
        s.known.clear()
        moved = s.open()
        assert moved is not None and len({(p.block, p.expert) for p in moved.pairs}) == len({(p.layer, p.slot) for p in moved.pairs}) == len(moved.pairs) > 4
        assert all(p.layer >= END and p.layer not in s.room.laid.layers and int(s.w.S[p.layer, p.lives]) == p.slot for p in moved.swapped) and moved.swapped
        empty, left = [p for p in moved.pairs if p.lives < 0], {a.layer: a.rows for a in getattr(s.w.stage, "areas", ()) if a.layer not in (*s.room.laid.lent, *s.room.laid.layers)}
        assert len(empty) == sum(left.values()) and {p.layer for p in empty} == set(left) and (len(empty) == 4 or how.get("lent") != {0: 2, 1: 2})
        assert {id(b) for b in s.known} == {id(s.store.own(p.layer)) for p in moved.pairs}, "the kernel knows every arena it is given"
        sup = s.compute()
        assert sup.total[RAM] == 2 * (in_ram - len(moved.pairs)) and sup.total[OWN] == 2 * (on_card + len(moved.pairs))
        assert not torch.equal(s.share.flat, s.before) and not s.w.all_home()
        s.close()
        assert s.as_ever() and torch.equal(s.share.flat, s.before)
        s.here.done()
        assert s.as_ever()


def test_a_layers_rows_go_to_one_block_and_nobody_is_driven_out_while_a_row_is_empty():
    want = {4: [(e, 100 + e) for e in range(30)], 5: [(e, 200 + e) for e in range(24)], 6: []}
    places = {9: [(r, 50 + r) for r in range(12)], 8: [(r, 70 + r) for r in range(12)], 1: [(3, -1), (4, -1)], 7: [(r, 90 + r) for r in range(12)] + [(12, -1)]}
    got = PL.choose(want, places)
    assert [p.lives for p in got[:3]] == [-1] * 3 and {(p.layer, p.slot) for p in got[:3]} == {(1, 3), (1, 4), (7, 12)} and all(p.lives >= 0 for p in got[3:])
    assert [p.layer for p in got[3:]] == [7] * 12 + [8] * 12 + [9] * 12, "the lowest layers first"
    assert all(len({p.block for p in got if p.layer == l}) == 1 for l in (1, 8, 9)) and len({(p.block, p.expert) for p in got}) == len(got) == 39
    assert all(p.row == {4: 100, 5: 200}[p.block] + p.expert and p.lives in (-1, {7: 90, 8: 70, 9: 50, 1: 0}[p.layer] + p.slot) for p in got)
    few = PL.choose({4: want[4][:5]}, places)
    assert len(few) == 5 and PL.choose({}, places) == [] == PL.choose(want, {})


@pytest.mark.parametrize("word, pieces, moves", [(None, 2, False), (None, 3, True), ("0", 50, False), ("1", 1, True), ("nonsense", 3, True)])
def test_from_how_many_pieces_on(stage, monkeypatch, word, pieces, moves):
    s = stage()
    if word is not None:
        monkeypatch.setenv(PL.ENV, word)
    assert (s.open(pieces) is not None) == moves
    s.compute(1), s.close()
    assert s.as_ever()


def test_rows_no_card_may_read_by_itself_stay_where_they_are(stage):
    """They come through the landing memory; the exchange copies straight out of a row and into it."""
    s = stage()
    away = {(2, int(s.row[2, e])) for e in range(E) if int(s.row[2, e]) >= 0}
    s.share.held_back = away
    moved = s.open()
    assert moved is not None and {p.block for p in moved.pairs} == {3}
    s.close()
    assert s.as_ever()


def test_a_prompt_that_ends_at_once(stage):
    s = stage()
    for _ in range(5):
        s.open()
        s.close()                                            # (the exchange may still be under way)
        assert s.as_ever()


# ---- what goes wrong
@pytest.mark.parametrize("at", [0, 7, 40, 41, 90])
def test_an_exchange_that_breaks_off(stage, caplog, at):
    """Nobody knows who stands where then: the prompt goes on another way, everybody is read from the checkpoint, and nothing says that anything had been."""
    s, n = stage(), [0]

    def fails():
        n[0] += 1
        if n[0] > at and threading.current_thread().name == "formhp-pd-place":
            raise OSError("the card says no")

    s.fails = fails
    moved = s.open()
    with pytest.raises(RuntimeError, match="the exchange failed: OSError: the card says no"):
        s.compute(1)
    s.fails = None
    with caplog.at_level(logging.WARNING):
        s.close()
    assert s.as_ever() and f"{2 * len(moved.swapped)} experts live where they did again" in caplog.text and "read from the checkpoint" in caplog.text
    s.open(), s.compute(1), s.close()
    assert s.as_ever()


@pytest.mark.parametrize("what", ["in RAM", "on the card"])
def test_whoever_comes_home_with_other_bytes_is_read_again(stage, caplog, what):
    """MUTANT (nobody looks): an expert is another one from then on, and nothing says so."""
    s = stage()
    moved = s.open()
    s.compute(1)
    p = moved.swapped[3]
    at = moved._ram(p)["su13"][0] if what == "in RAM" else moved._here(p)["w2"]
    ctypes.memset(at, 0x5A, 16)
    with caplog.at_level(logging.WARNING):
        s.close()
    assert s.as_ever() and "1 of" in caplog.text and "read from the checkpoint" in caplog.text


def test_an_exchange_that_puts_them_into_other_rows_is_found_out(stage, monkeypatch):
    """Before a piece is computed with them."""
    s, here = stage(), PL.Placed._here
    monkeypatch.setattr(PL.Placed, "_here", lambda self, p: here(self, p._replace(slot=p.slot ^ 1) if threading.current_thread().name == "formhp-pd-place" and self._bad else p))
    monkeypatch.setattr(PL.Placed, "_bad", True, raising=False)
    look = PL.Placed._look

    def looked(self, p, card=False):
        self._bad = not card
        try:
            return look(self, p, card)
        finally:
            self._bad = True

    monkeypatch.setattr(PL.Placed, "_look", looked)
    s.open()
    with pytest.raises(RuntimeError, match="has other bytes in row .* than he had in RAM"):
        s.compute(1)


def test_a_repaired_row_in_ram_is_looked_at_whole(stage, monkeypatch):
    """The bytes that are compared behind the way home are some of them; behind a repair it is all of them. MUTANT (the same few again): a card that writes rubbish between them has repaired nothing, and nobody knows."""
    s = stage()
    moved = s.open()
    s.compute(1)
    p = moved.swapped[2]
    ctypes.memset(moved._ram(p)["w13"][0], 0x5A, 16)
    go = PL.Placed._go

    def rubbish(self, stream, behind, runs):
        got = go(self, stream, behind, runs)
        if threading.current_thread() is threading.main_thread() and len(runs) == 6:                               # (the one row that is written back to RAM by the repair)
            ctypes.memset(self._ram(p)["w13"][0] + 5000, 0x77, 8)
        return got

    monkeypatch.setattr(PL.Placed, "_go", rubbish)
    with pytest.raises(PL.NotBack, match="has not put these right"):
        s.here.done()


def test_somebody_who_cannot_be_put_back_is_said(stage, monkeypatch):
    s = stage()
    moved = s.open()
    s.compute(1)
    ctypes.memset(moved._ram(moved.swapped[0])["w13"][0], 0x5A, 16)
    monkeypatch.setattr(s.w.card.home, "bring", lambda jobs: (0, [(jobs[0], "OSError: no such file")]))
    for _ in range(3):                                       # (in the step that closes the ring, in the one that gives the room back, ..: whoever asks hears it)
        with pytest.raises(PL.NotBack, match="cannot be read from the checkpoint: OSError: no such file"):
            s.here.done()


def test_whatever_breaks_on_the_way_home_says_that_the_card_is_lost(stage, monkeypatch):
    s = stage()
    s.open().wait()
    monkeypatch.setattr(PL._Swap, "_wrong", lambda _self: 1 / 0)
    for _ in range(2):
        with pytest.raises(PL.NotBack, match="ZeroDivisionError"):
            s.here.done()


# ---- on a card, where a call comes back before its copies are made
class Ev:
    def __init__(self, card):
        self.card, self.done = card, False

    def query(self):
        self.card.step()
        return self.done


class Card:
    """Two streams: each of them does its work in its order, the two of them in any order the events allow. ``hasty`` = the one that goes whenever it may."""

    def __init__(self, seed, copy, hasty=""):
        self.rng, self.copy, self.todo, self.at_once, self.hasty = random.Random(seed), copy, {"in": [], "out": []}, 0, hasty

    def go(self, placed, stream, behind, runs):
        ev = Ev(self)
        self.todo[stream].append((behind, list(runs), ev))
        self.at_once += bool(self.todo["in"]) and bool(self.todo["out"])
        return ev

    def step(self):
        ready = {k: q for k, q in self.todo.items() if q and (q[0][0] is None or q[0][0].done)}
        assert ready or not any(self.todo.values()), "the streams wait for each other"
        if ready:
            q = ready.get(self.hasty) or self.rng.choice(list(ready.values()))
            _behind, runs, ev = q[0]
            if runs:
                self.copy(*runs.pop(0))
            else:
                ev.done = True
                q.pop(0)

    def settle(self, _placed):
        while any(self.todo.values()):
            self.step()


def on_a_card(s, monkeypatch, seed, without="", hasty=""):
    card = Card(seed, lambda to, at, n: ctypes.memmove(to, at, n), hasty)
    made, into = PL.Placed.__init__, PL.Placed._in

    def init(self, *a):
        made(self, *a)
        self.into, self.out = "in", "out"

    def go(placed, stream, behind, runs):
        return card.go(placed, stream, None if without == "who comes is out of his row" and stream == "out" else behind, runs)

    monkeypatch.setattr(PL.Placed, "__init__", init), monkeypatch.setattr(PL.Placed, "_go", go), monkeypatch.setattr(PL.Placed, "settle", lambda p: card.settle(p))
    monkeypatch.setattr(PL.Placed, "_in", lambda self, runs, behind=None: into(self, runs, None if without == "the ring's part is empty" else behind))
    monkeypatch.setattr(PL.torch.cuda, "set_device", lambda _d: None)
    return card


@pytest.mark.parametrize("seed, hasty", [(0, "in"), (0, "out"), *((seed, "") for seed in range(4))])
def test_no_copy_runs_ahead_of_what_it_needs(stage, monkeypatch, seed, hasty):
    """Who leaves goes into a row in RAM only when the expert in it has come out, and a part of the ring is filled again only when it is empty."""
    s = stage(slots=6)
    card = on_a_card(s, monkeypatch, seed, hasty=hasty)
    moved = s.open()
    s.compute(1)
    assert card.at_once > 2 and len(moved.swapped) > 6, "the link carries both ways at once"
    s.close()
    assert s.as_ever()


@pytest.mark.parametrize("without, hasty", [("who comes is out of his row", "out"), ("the ring's part is empty", "in")])
def test_what_the_events_are_for(stage, monkeypatch, without, hasty):
    """The two mutants, the stream that has lost its event as early as it can be: some expert is another one (found where he is computed, or by the look at three of them before)."""
    s = stage(slots=6)
    on_a_card(s, monkeypatch, 0, without, hasty)
    with pytest.raises((AssertionError, RuntimeError)) as wrong:
        s.open().wait()
        s.compute(1)
    assert "wait for each other" not in str(wrong.value)


# ---- on the card that leads the line: beside its pieces
class Reading:
    """What was launched is through a while later; until then the card reads the rows it was given, and at the end they are what they were. One stream computes: nothing is through before what was launched in front of it.
    Several threads ask: whoever is told that it is through may give the rows away, so nobody is told before the look at them is over."""

    def __init__(self, used, wrong, lag, before=None):
        self.used, self.wrong, self.at, self.before, self.lock = used, wrong, time.monotonic() + lag, before, threading.Lock()

    def query(self):
        with self.lock:
            if self.before is not None and not self.before.query():
                return False
            self.before = None
            if self.used is not None and time.monotonic() >= self.at:
                self.wrong += [who for rows, s, who, want in self.used for f in XA.FIELDS if not torch.equal(getattr(rows, f)[s].view(torch.uint8).flatten(), want[f])]
                self.used = None
            return self.used is None

    def synchronize(self):
        while not self.query():
            time.sleep(1e-4)


class Lead(Stage):
    """The host's card: its blocks are 0, 1 and 3, computed in turn for several pieces, and its card is behind its host."""

    def __init__(self, *a, lag=0.002, **k):
        super().__init__(*a, **k)
        T = self.w.T.clone()
        T[T == MINE] = 0
        self.tables, self.lag, self.wrong = (T, self.w.S, self.row), lag, []
        self.depot.open(1, self.tables)
        partner = self.store
        self.store = S.StageStore(0, self.depot, here=partner.here, link=S.Link(self.depot, 0, True), device="cpu", share=self.share, own=partner.own, bytes=(NG, ND), as_block=partner.as_block, copy=self.copy)
        self.store.fields, bring = partner.fields, self.store.bring

        def behind(wave, after):                             # (without a card a wave is copied at once: here its slots are read for a while yet)
            if after is not None:
                after.synchronize()
            return bring(wave, after)

        self.store.bring, self.here = behind, S.Here(self.store, types.SimpleNamespace(stop=lambda: None, told=str))

    def lead(self, folder, slots=12, wave=3):
        self.memory = torch.zeros(slots * (NG + ND), dtype=torch.uint8)
        self.store.open_ring(slots, memory=self.memory)
        launched, self.met, self.now, last = [], [], [0], [None]

        def kernel(_out, _x, rows, where, _lanes):
            for e, s in where:
                self.met.append(e)
                want = self.w.bytes[(self.now[0], e)]
                self.wrong += [(self.now[0], e, f) for f in XA.FIELDS if not torch.equal(getattr(rows, f)[s].view(torch.uint8).flatten(), want[f])]
                launched.append((rows, s, (self.now[0], e, "later"), want))

        def event():
            used = list(launched)
            launched.clear()
            last[0] = Reading(used, self.wrong, self.lag, last[0])
            return last[0]

        sup = self.sup = Supply(self.store, kernel, lambda _b: E, slots, wave)
        sup._event = event
        self.here.stay(sup, self.tables, 6, folder, self.known.append)
        return sup

    def run(self, sup, order, upto=None):
        sup.begin(order)
        try:
            for i, self.now[0] in enumerate(order[:upto]):
                self.met.clear()
                sup.add(self.now[0], None, None, *routing(30, E, 3, i))
                assert sorted(self.met) == list(range(E))
        finally:
            sup.end()

    def home(self):
        self.here.done()
        assert self.store.moved is None and self.w.all_home() and torch.equal(self.share.flat, self.before)
        return True


ORDER = [0, 1, 0, 1, 3, 0, 1, 3, 0, 1, 3, 0, 1, 3, 3]          # five pieces: blocks 0 and 1 of each, then block 3 of each, which comes back to this card later


@pytest.fixture()
def lead(ckpt, monkeypatch):  # noqa: F811
    monkeypatch.delenv(PL.ENV, raising=False)
    return lambda **k: Lead(ckpt, monkeypatch, **k)


@pytest.mark.parametrize("lag", [0.0, 0.003])
def test_the_leading_card_goes_on_while_they_move(lead, ckpt, lag):  # noqa: F811
    s = lead(lag=lag)
    in_ram = {b: int((s.tables[0][b] == 3).sum()) for b in (0, 1, 3)}
    for prompt in range(2):
        s.known.clear()
        sup = s.lead(ckpt[0])
        s.run(sup, ORDER)
        moved = s.store.moved
        n = {b: sum(p.block == b for p in moved.pairs) for b in (0, 1, 3)}
        assert not s.wrong and n[0] and n[1] and not n[3], "block 3 is what the prompt ends with: its experts would go home when everybody waits for that"
        assert all(p.layer >= END and int(s.w.S[p.layer, p.lives]) == p.slot for p in moved.pairs) and {id(b) for b in s.known} == {id(s.store.own(p.layer)) for p in moved.pairs}
        assert sup.total[RAM] == 5 * sum(in_ram.values()) - 3 * (n[0] + n[1]), "from the third piece on they are there"
        assert s.home() and not s.wrong and sup.turns == 3, "one of the ring's four turns is the exchange's"
        s.here.done()
        assert s.home()


@pytest.mark.parametrize("upto", range(0, 15, 2))
def test_a_prompt_that_is_given_up_anywhere_sends_them_home(lead, ckpt, upto):  # noqa: F811
    s = lead()
    s.run(s.lead(ckpt[0]), ORDER, upto)
    assert s.home() and not s.wrong
    s.run(s.lead(ckpt[0]), ORDER)
    assert s.home() and not s.wrong


@pytest.mark.parametrize("order", [[0, 1, 3], [0, 1, 0, 1, 3, 0, 1, 3, 3], [3] * 6])
def test_a_short_order_moves_nobody(lead, ckpt, order):  # noqa: F811
    s = lead()
    s.run(s.lead(ckpt[0]), order)
    assert s.store.moved.pairs == [] and s.home() and not s.wrong


def test_the_exchange_of_the_leading_card_breaks_off(lead, ckpt, caplog):  # noqa: F811
    s, n = lead(), [0]

    def fails():
        n[0] += threading.current_thread().name == "formhp-pd-place"
        if n[0] > 30 and threading.current_thread().name == "formhp-pd-place":
            raise OSError("the card says no")

    sup = s.lead(ckpt[0])
    s.fails = fails
    with pytest.raises(RuntimeError, match="the exchange failed: OSError: the card says no"):
        s.run(sup, ORDER)
    s.fails = None
    with caplog.at_level(logging.WARNING):
        assert s.home()
    assert "read from the checkpoint" in caplog.text


def test_what_the_leading_card_waits_for(lead, ckpt, monkeypatch):  # noqa: F811
    """MUTANT (the exchange does not wait until the card has computed the block): rows are read that are somebody else's by then."""
    s = lead(lag=0.02)
    behind = PL.Beside._behind
    monkeypatch.setattr(PL.Beside, "_behind", lambda self, entry: behind(self, entry - 2))
    s.run(s.lead(ckpt[0]), ORDER)
    s.here.done()
    [ev.synchronize() for ev in s.sup.read if ev is not None]
    assert s.wrong


@pytest.mark.parametrize("said", [True, False], ids=["as it is", "MUTANT"])
@pytest.mark.parametrize("entry", [5, 9, 12])
def test_a_block_that_breaks_off_in_the_middle(lead, ckpt, monkeypatch, entry, said):  # noqa: F811
    """What it had launched is read for a while yet, and no event of its own will say when that is through: the exchange waits for the supply's last one, which is behind everything. MUTANT (without that one): the experts go home
    at once, and rows are read that are somebody else's by then."""
    s, calls, through = lead(lag=0.02), [], PL.Beside.through
    if not said:
        monkeypatch.setattr(PL.Beside, "through", lambda self, i, ev: through(self, i, None if i is None else ev))
    sup = s.lead(ckpt[0])
    kernel = sup.kernel

    def breaks(*a):
        kernel(*a)
        calls.extend([1] * (sup.at == entry + 1))
        if len(calls) == len(sup.todo[entry][0]):            # (all of this card's rows are launched, the moved ones too)
            raise RuntimeError("the card has had enough")

    sup.kernel = breaks
    with pytest.raises(RuntimeError, match="the card has had enough"):
        s.run(sup, ORDER)
    assert s.store.moved.at(ORDER[entry]) and s.home()
    [ev.synchronize() for ev in sup.read]
    assert bool(s.wrong) != said


def test_one_order_a_prompt(lead, ckpt):  # noqa: F811
    s = lead()
    sup = s.lead(ckpt[0])
    s.run(sup, ORDER)
    with pytest.raises(RuntimeError, match="one order a prompt"):
        sup.begin(ORDER)
    assert s.home()
