# SPDX-License-Identifier: Apache-2.0
"""A card with one expert too many in a layer gets its free row back, also while nobody asks the server anything.

RAM has a row for every expert who lives in it and none besides: while a card is full in a layer there is ONE free row in RAM, for that card's coldest. A copy that was kept there for another card, for the case that this one has
to make room, kept it from him: that card had its free row back and needed the copy no more, and in an idle server nobody changed places any more who would have used it up. On the cards: a 3080 that had come back had two experts
too many for over a minute, and the V100 that was to leave behind it kept its last two, in two layers, for the 3080 had taken two of the rows that were there for them."""

from __future__ import annotations

import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import test_formhp_card_push as TP
import test_formhp_xchg_one_call_start_1229 as TS
from test_formhp_xchg_plan_1229 import C, H, P1, P2, V1, V2, _clean, _library  # noqa: F401

from flliper.srt import formhp_graph_window as GW
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_card_empty as CE
from flliper.srt.layers.moe import formhp_heat_order as HO
from flliper.srt.layers.moe import formhp_later_rows as LA
from flliper.srt.layers.moe import formhp_promo as PM
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

TR, TX = TS.TR, TS.TX
CARDS, MORE = (P1, P2, V1, V2), 6


class Tight(TS._Crossing):
    """The five cards of a server and a RAM without a free row; ``MORE`` rows a layer nobody may come into before a card leaves."""

    def __init__(self, mp):
        mp.setattr(TP.Straight.__init__, "__defaults__", (MORE, ()))
        super().__init__(mp)
        d, self.clock = self.d, TX._Clock()
        own = lambda l, t, caps=self.caps: int(caps[(int(l), int(t))])     # noqa: E731
        d._cap = lambda l, t: min(own(l, t), int((d.__dict__.get("_peer_bound") or {}).get((int(l), int(t)), 1 << 20)))
        d.pinned_cpu_rows = {l: set(range(len(d.store.cpu[l]) - MORE, len(d.store.cpu[l]))) for l in range(self.L)}
        self.beside, self.rng = True, None
        mp.setenv("FLLIPER_FORMHP_RAM_COPY_THREAD", "0")
        mp.setenv(PM.RULE_ENV, "share")
        mp.setattr(GW, "tick_beside", lambda: self.beside)
        mp.setattr(time, "monotonic", self.clock)
        self.bx.cpu_first_budget_s = self.bx.take_budget_s = 0.0
        self.bx._promo_budget.per_scan = lambda n: 64
        self.bx._ram_rf.pool = TX._AtOnce()

    def asked(self, rounds, topic):
        """Answers are computed: every round looks up some experts of a topic and some others."""
        self.beside = True
        for _ in range(rounds):
            self.clock.next()
            R = np.zeros((self.L, self.E))
            for l in range(self.L):
                R[l, self.rng.choice(topic, 8, replace=False)] = 1.0
                R[l, self.rng.integers(0, self.E, 2)] += 1.0
            self.round(R)

    def idle(self, boundaries=1):
        """Nobody asks anything: the driver's steps and the cards' lanes, no round."""
        self.beside = False
        for _ in range(boundaries):
            self.clock.next()
            if self.d.job is not None:
                SC.CascadeSwapDriver._bufswap_inflight_tick(self.d)
                self.commit()
            else:
                SC.CascadeSwapDriver._advance(self.d)
            for p in self.peers:
                p.poll()
            self.check()

    def free(self, l, t):
        """The free rows of a card, or of the RAM."""
        return [int(r) for r in self.d._spares(l, t, set())]


class _Later:
    """The host's rows for a card that leaves (formhp_later_rows.LaterRows): as many as experts live there, out of the ones nobody may come into."""

    def __init__(self, w, t):
        self.w, self.index, d = w, {t: {}}, w.d
        d.cpu_rows_passing = LA.Passing()
        for l, n in CE.experts_on(d, t).items():
            rows = self.index[t][l] = sorted(d.pinned_cpu_rows[l])[:n]
            d.pinned_cpu_rows[l] = d.pinned_cpu_rows[l] - set(rows)
            d.cpu_rows_passing.note(l, rows, True)


def _life(mp, seed):
    w = Tight(mp)
    w.rng = np.random.default_rng(seed)
    for a, b in ((24, 44), (4, 24), (14, 40)):
        w.asked(24, np.arange(a, b))
    w.idle(60)
    return w


def _leaves(w, t, step, most=300):
    """-> after how many boundaries the card was empty, without a word about anybody who is still there."""
    c = CE.CardEmpty(w.d, t, _Later(w, t), clock=w.clock)
    c.out()
    for i in range(most):
        if not c.left() and not c.names():
            return i
        step()
    raise AssertionError(f"card {t}: {c.names()} after {most} boundaries: " + " || ".join(f"layer {l}: {w.bx.layer_says(l)}" for l in CE.experts_on(w.d, t)))


@pytest.mark.parametrize("load", [False, True], ids=["nobody asks anything", "beside answers"])
@pytest.mark.parametrize("t", CARDS)
def test_every_card_gets_empty_after_any_life(monkeypatch, t, load):
    for seed in range(5):
        with monkeypatch.context() as mp:
            w = _life(mp, seed)
            assert _leaves(w, t, (lambda: w.asked(1, np.arange(24, 44))) if load else w.idle) > 0


def _too_many(w, l, x, y, kind):
    """As the 3080 stood that had come back: card ``x`` has one expert too many in layer ``l``, and the row he left in RAM is the only free one there. A copy of an expert of card ``y`` lies in it, who stays where he is."""
    T, S, R = (np.asarray(v) for v in (w.tables.tier_of, w.tables.slot_of, w.tables.cpu_row))
    rf, hold = w.bx._ram_refill(), w.d.holder.setdefault(l, {})
    for k in [k for k in rf.done if k[0] == l]:
        del rf.done[k]
    e, (row_x,) = int(np.flatnonzero(T[l] == C)[-1]), w.free(l, x)
    row = int(R[l, e])
    w.cards[(l, x)][row_x], T[l][e], S[l][e], R[l][e] = TR.name_of(l, e), x, row_x, -1
    assert w.free(l, C) == [row] and w.free(l, x) == [] and len(w.free(l, y)) == 1
    if kind == "its own copy is gone":
        rf.done[(l, x)] = e
        hold.pop(row, None)
    else:
        c = int(np.flatnonzero(T[l] == y)[0])
        w._put(w.d.store.cpu[l][row].gu, l, c)
        hold[row], rf.done[(l, y + (HO.UP if kind == "a copy for a pair" else 0))] = c, c
    rf._keys.update((x, y, y + HO.UP))
    w.tables.gen += 1
    w.check()


KINDS = ("a copy for a card that has its free row", "a copy for a pair", "its own copy is gone")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("x, y", [(P1, V2), (P2, V1), (V1, P1), (V2, P2)])
def test_a_card_with_one_expert_too_many_gets_its_free_row_back(monkeypatch, x, y, kind):
    """RED before: it stood full for as long as nobody asked anything."""
    w = _life(monkeypatch, 3)
    given_up, lost = BX.STATS.get("ram_copies_given_up", 0), BX.STATS.get("ram_copies_lost", 0)
    for l in range(w.L):
        _too_many(w, l, x, y, kind)
    w.idle(60)
    assert [len(w.free(l, t)) for l in range(w.L) for t in CARDS] == [1] * (4 * w.L), [w.bx.layer_says(l) for l in range(w.L)]
    n = (BX.STATS.get("ram_copies_given_up", 0) - given_up, BX.STATS.get("ram_copies_lost", 0) - lost)
    assert n == ((0, w.L) if kind == KINDS[2] else (w.L, 0)), n


@pytest.mark.parametrize("kind", KINDS[:2])
@pytest.mark.parametrize("t, x, y", [(V1, P1, V2), (V2, P1, P2), (P1, P2, V2), (P2, V1, P1)])
def test_a_card_leaves_behind_another_one_that_has_come_back_with_too_many(monkeypatch, t, x, y, kind):
    """What happened on the cards: ``x`` takes one of the rows that are there for the leaving card's experts, for its own is not to be had, and the leaving card's last one finds none. RED before."""
    w = _life(monkeypatch, 4)
    for l in range(w.L):
        _too_many(w, l, x, y, kind)
    assert _leaves(w, t, w.idle) > 0
    w.idle(200)                                                              # (the others have taken some of its experts into their buffer rows, and make room again)
    assert [len(w.free(l, q)) for l in range(w.L) for q in CARDS if q != t] == [1] * (3 * w.L), [w.bx.layer_says(l) for l in range(w.L)]


def test_a_copy_that_is_waited_for_is_not_given_up(monkeypatch):
    """The other card is full as well, or somebody is on his way to it: its coldest needs the copy. And a pair does not take another one's."""
    w = _life(monkeypatch, 3)
    rf, l = w.bx._ram_refill(), 0
    _too_many(w, l, V1, V2, KINDS[0])
    (row,), (copy,) = w.free(l, C), [e for k, e in rf.done.items() if k == (l, V2)]
    ask = lambda k=V1: rf._given_up((l, k), [row])      # noqa: E731
    with monkeypatch.context() as mp:
        mp.setattr(type(w.bx), "reserved", lambda self: {(V2, l): set(range(w.caps[(l, V2)]))})
        assert ask() == [] and rf.done[(l, V2)] == copy
    del rf.done[(l, V2)]
    rf.done[(l, V2 + HO.UP)] = copy
    assert ask(V1 + HO.UP) == [] and rf.done[(l, V2 + HO.UP)] == copy
    assert ask() == [row] and (l, V2 + HO.UP) not in rf.done


def test_a_card_that_stands_full_says_why_and_one_that_is_out_does_not(monkeypatch, caplog):
    monkeypatch.setattr(BX.BufSwapHost, "BUFROW_EVERY_S", 0.0)
    monkeypatch.setattr(BX.BufSwapHost, "BUFROW_STANDS", 150)
    w = _life(monkeypatch, 3)
    with caplog.at_level("WARNING"):
        _leaves(w, V2, w.idle)
        w.idle(200)
        assert "BUFFER-ROW STANDS" not in caplog.text
        with monkeypatch.context() as mp:
            mp.setattr(type(w.bx._ram_refill()), "_given_up", lambda self, k, free: [])
            _too_many(w, 0, V1, P2, KINDS[0])
            w.idle(200)
    said = [r.getMessage() for r in caplog.records if "BUFFER-ROW STANDS" in r.getMessage()]
    assert len(said) == 1 and f"layer=0 tier={V1}" in said[0] and f"{V1}:0(0)" in said[0] and f"copies in RAM {{{P2}: " in said[0], said
