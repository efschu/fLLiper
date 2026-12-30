# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CARDS beside FORMHP-PARTNER-LEND: a card leaves and comes back while the partner cards' lent rows are full, as they are in every decode. The lend, the exchange, the driver's tables, the change of cards and the RAM it
borrows (its file, its pages) are the server's own, in one world; the cards, the rounds and the processes' answers are stand-ins. Each of them had its test beside a stand-in for the others, and none saw that an expert in a lent
row has his row in RAM already: the card held more than its area takes, and no word of any card got out."""
from __future__ import annotations

import functools
import json
import os
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import test_formhp_later_rows_1229 as LA
import test_formhp_partner_lend_1225 as LW
from test_formhp_ram_rule_1225 import _clean  # noqa: F401

from flliper.srt import formhp_cards as FC
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_card_empty as CE
from flliper.srt.layers.moe import formhp_later_rows as LR
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

PL, C, P1, P2, V1, V2 = LW.PL, LW.C, LW.P1, LW.P2, LW.V1, LW.V2
TIER = {1: P1, 2: P2, 3: V1, 4: V2}                          # rank -> tier; V1 lends nothing
NAMES = {0: "RTX 5090", 1: "RTX 3080 a", 2: "RTX 3080 b", 3: "V100 a", 4: "V100 b"}
#: places a layer; what the first card holds is the room behind the areas (``rows_more``: two rows more than experts), as in a server
KS = [[8, 5, 5, 4, 4]] * LW.L_
OWN = dict(zip((P1, P2, V1, V2), KS[0][1:]))
G = 2**30


class Seats:
    """The rounds' side of a change: every card says yes at once."""

    gone = True

    def __init__(self, w):
        self.w, self.out = w, set()
        self.stay = self.leave_it = lambda s: True
        self.parked, self.stands = lambda s: (True, ""), lambda s: True
        self.ask_to_leave = self.ask_to_join = lambda s: ("ready", "")

    def leave_now(self, s):
        t = TIER[s + 1]
        assert not (np.asarray(self.w.tables.tier_of) == t).any() and not self.w.change.busy(s), "a card leaves the rounds with experts on it"
        self.out.add(t)
        return True, ""

    def join_now(self, s):
        self.out.discard(TIER[s + 1])
        return True, ""


class World(LW.Lent):
    def __init__(self, mp, tmp):
        mp.setattr(LW, "KS", KS)
        super().__init__(mp)
        self.clock = LW.Clock(mp)
        d, cpu = self.d, self.d.store.cpu
        del d._cap                                           # (the driver's own knows a card that nobody comes onto any more)
        d.store.write_cpu_finish = lambda l, r, st: setattr(cpu[l][r], "_filled", True)
        for l, rows in cpu.items():
            cpu[l] = [ExpertGGML(r.gu, r.down, 1.0, 1.0, 1.0) for r in rows]
        more = LR.rows_more({l: len(v) for l, v in cpu.items()}, LR.experts_of(self.tables, sorted(OWN)), self.E)
        assert more == {t: {l: n + LR.SPARE for l in range(self.L)} for t, n in OWN.items()}
        share, why = PC.open_cold_share(LA.Alone(), cpu, pin=False, later=lambda: more)
        assert share is not None, why
        PC.relocate_into_share(share, cpu, threads=2)
        share.publish(cpu)
        self.flat = share.flat
        for p in self.peers:
            p.rings[LN.RING_RAM_IN] = p.rings[LN.RING_RAM_OUT] = share.flat
        self.rng, self.hot, self.n, self.moved, self.places = np.random.default_rng(1), np.arange(24, 44), 0, 0, np.asarray(self.tables.tier_of).copy()
        d.pinned_cpu_rows = {}
        self.later = LR.LaterRows(share, cpu, d.pinned_cpu_rows, free=lambda: 64 * G, note=lambda n: None)
        d.cpu_rows_passing = self.later.passing
        drv, self.seats, self.gave = LA.Driver().hooks(), Seats(self), []
        rows = NS(nbytes=LR.nbytes, too_little=LR.too_little, take=functools.partial(LR.take, driver=drv), give=functools.partial(LR.give, driver=drv))
        leave = NS(why_not=lambda p, s: "", readers=lambda p, s: set(), unbind=lambda p, s: [], rebind=lambda p, s, o: "", joined=lambda p, s: None)
        work = FC.Work(drv=d, seats=self.seats, later=self.later, orders=NS(all=self.answers), paths=None, leave=leave, rows=rows, empty=CE.CardEmpty, lend=PL.installed)
        self.path = str(tmp / "state")
        self.change = FC.Cards(work, [FC.Card(r, n, tier=TIER.get(r, 0)) for r, n in NAMES.items()], self.path)

    def answers(self, ranks, what, wait_s, **more):
        """The partner cards' processes. A card that gives its memory back finds something else in it when it has it again."""
        got = {"stock_bytes": 0, "card_memory": {"free": 15 * G, "total": 16 * G, "has": True}, "unbind": [], "rebind": "", "give_back": {"free": 15 * G, "total": 16 * G}, "take_again": {}}.get(what)
        if what == "give_back":
            for r in ranks:
                self.gave.append(TIER[r])
                for l in range(self.L):
                    self.cards[(l, TIER[r])][:] = LW.GARBAGE
        if what == "card_memory":
            return {r: {"ok": True, "why": "", "got": dict(got, has=TIER[r] not in self.seats.out)} for r in ranks}
        return {r: {"ok": True, "why": "", "got": got} for r in ranks}

    def own(self, t):
        """{layer: experts of that card in rows it does not lend}"""
        T, S = np.asarray(self.tables.tier_of), np.asarray(self.tables.slot_of)
        return {l: int(((T[l] == t) & (S[l] < OWN[t] + 1)).sum()) for l in range(self.L)}

    def turn(self, change=True):
        """A boundary with the scheduler's ticks, and a decode round behind it; another topic every few rounds. No card ever has more experts in a layer than places, and its buffer row."""
        if change:
            self.change.tick()
        self.n += 1
        if self.n % 12 == 0:
            self.hot = self.rng.choice(self.E, 20, replace=False)
        self.round(LW._lookups(self.rng, self.hot))
        T = np.asarray(self.tables.tier_of)
        self.moved, self.places = self.moved + int((T != self.places).sum()), T.copy()
        for t, n in OWN.items():
            assert max(self.own(t).values()) <= n + 1, f"round {self.n}, card tier {t}: {self.own(t)}"

    def turns(self, n):
        for _ in range(n):
            self.turn()

    def lives(self):
        return {t: sum(len(b) for (x, _l), b in self.lend.book.items() if x == t) for t in self.lend.tiers}

    def said(self):
        """The state as the outside reads it."""
        self.change.say()
        with open(self.path) as f:
            return {c["name"]: c for c in json.load(f)["cards"]}

    def until(self, seats, error=""):
        """The change, with the rounds going on. -> the states the outside has read meanwhile."""
        assert self.change.want(seats) == {"code": 202, "why": ""}
        seen, end, on = [], time.monotonic() + 90, True
        while on:
            assert time.monotonic() < end, (self.change.waits, self.change.state())
            on = self.change.changing
            self.turn()
            with open(self.path) as f:
                seen.append(tuple(c["state"] for c in json.load(f)["cards"]))
        assert (error in self.change.error) if error else self.change.error == "", self.change.error
        return seen


@pytest.fixture
def world(monkeypatch, tmp_path):
    for k in (PL.ENV_FILL, PL.ENV_ROWS, PL.ENV_RING, PL.ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(PL, "WAIT_S", 60.0)
    yield World(monkeypatch, tmp_path)
    LR._HELD.clear()


FULL = {P1: 2 * LW.N, P2: 2 * LW.N, V2: 2 * LW.N}


def _all_can_leave(w):
    s = w.said()
    assert all(s[NAMES[r]]["can_leave"] and s[NAMES[r]]["why_not"] == "" for r in TIER), s
    T = np.asarray(w.tables.tier_of)
    assert all(s[NAMES[r]]["experts"] == (T == t).sum() for r, t in TIER.items()), "whoever lives in a lent row computes there: he is counted for the outside"
    for r, t in TIER.items():
        assert w.change._need(w.change.cards[r]) == LR.rows_for(w.later.share.layout, t, w.own(t)) and w.later.fits(t, w.own(t)) == ""


def _all_can_leave_but_say(w, r):
    s = w.said()
    assert all(s[NAMES[x]]["can_leave"] for x in TIER) and "a kernel still runs there" in s[NAMES[r]]["why_not"]


def test_every_partner_goes_and_comes_back_after_hundreds_of_rounds(world, caplog):
    w = world
    w.turns(300)
    assert w.moved > 300 and w.lives() == FULL
    _all_can_leave(w)
    for r, t in TIER.items():
        seen = w.until([x for x in NAMES if x != r])
        assert {s[r] for s in seen} >= {FC.LEAVING, FC.OUT} and all(s[x] == FC.IN for s in seen for x in NAMES if x != r)
        assert w.gave[-1] == t and not CE.experts_on(w.d, t) and sorted(w.later.there) == [t]
        w.turns(60)                                          # (out: the others' rows are filled again, and each of them could go as well)
        s = w.said()
        assert w.lives() == {x: 0 if x == t else n for x, n in FULL.items()} and s[NAMES[r]]["state"] == FC.OUT and s[NAMES[r]]["experts"] == 0
        assert all(s[NAMES[x]]["can_leave"] for x in TIER if x != r), s
        w.until(list(NAMES))
        assert not w.later.there and not w.later.passing and not w.later.open and w.later.left(t, w.tables, C) == []
        w.turns(60)
        assert w.lives() == FULL and all(OWN[x] - 1 <= n <= OWN[x] + 1 for x in OWN for n in w.own(x).values()), {x: w.own(x) for x in OWN}
        _all_can_leave(w)
    assert w.gave == list(TIER.values()) and not [k for k in ("strays", "overwritten", "unasked", "raised") if w.lend.n[k]]
    assert "its state is not written" not in caplog.text and "cannot leave now" not in caplog.text


def test_rows_that_are_filled_between_the_question_and_the_way_out(world):
    """Asked behind a long prompt, with the rows empty; the scheduler has other things to do before it comes to the change, and the decode fills them."""
    w = world
    w.turns(40)
    w.prompt(4096)
    assert w.lend.experts() == 0
    _all_can_leave(w)
    assert w.change.want([0, 2, 3, 4])["code"] == 202
    for _ in range(40):
        w.turn(change=False)
    assert w.lives() == FULL
    end = time.monotonic() + 90
    while w.change.changing:
        assert time.monotonic() < end, w.change.waits
        w.turn()
    assert w.change.error == "" and w.change.cards[1].state == FC.OUT and not CE.experts_on(w.d, P1)
    w.until(list(NAMES))


def test_a_card_that_does_not_come_to_rest_has_its_experts_again(world, monkeypatch):
    w = world
    w.turns(40)
    monkeypatch.setattr(FC, "STUCK_S", 1.0)
    was, w.seats.parked = w.seats.parked, lambda s: (False, "a kernel still runs there")
    seen = w.until([0, 2, 3, 4], error="a kernel still runs there")
    c = w.change.cards[1]
    assert c.state == FC.IN and c.why.startswith("it stays") and FC.JOINING in {s[1] for s in seen} and not w.gave and not w.later.there and not w.seats.out
    w.turns(60)
    assert w.lives() == FULL and min(w.own(P1).values()) >= OWN[P1] - 1
    _all_can_leave_but_say(w, 1)
    w.seats.parked = was
    monkeypatch.setattr(FC, "STUCK_S", 60.0)
    w.until([0, 2, 3, 4])
    w.until(list(NAMES))


def test_with_the_fill_switched_off(world, monkeypatch):
    """The switch file, while the server runs: they go home at the next round, and no card is in anybody's way."""
    w = world
    w.turns(40)
    monkeypatch.setenv(PL.ENV_FILL, "0")
    w.turns(5)
    assert w.lend.experts() == 0
    _all_can_leave(w)
    w.until([0, 1, 2, 3])
    w.until(list(NAMES))
    w.turns(20)
    assert w.lend.experts() == 0
    monkeypatch.setenv(PL.ENV_FILL, "1")
    w.turns(40)
    assert w.lives() == FULL


def test_who_has_no_row_in_ram_needs_one(world, monkeypatch):
    """A stray (he came into the lent row from another card, or somebody else has his row in RAM) goes nowhere without one."""
    w = world
    w.turns(40)
    monkeypatch.setattr(LR, "SPARE", 0)                      # (as many as there are, and not what the area has at the most)
    need = w.change._need(w.change.cards[1])
    assert need == w.own(P1)
    (t, l), b = next((k, b) for k, b in w.lend.book.items() if k[0] == P1)
    e = next(iter(b))
    w.lend.stray.setdefault((t, l), {})[e] = b.pop(e)[0]
    assert w.change._need(w.change.cards[1]) == {**need, l: need[l] + 1}


def test_a_card_that_holds_too_many_is_named_and_the_others_have_their_word(world, monkeypatch, caplog):
    """What the server said before, every five seconds and of no card anything."""
    w = world
    w.turns(40)
    monkeypatch.setattr(PL.PartnerLend, "ways_home", lambda self, t: {})
    s = w.said()
    assert {n for n, c in s.items() if c["can_leave"]} == {"V100 a"}
    assert s["RTX 3080 a"]["why_not"].startswith("layer 0 has ") and f"an area of {OWN[P1] + LR.SPARE} rows" in s["RTX 3080 a"]["why_not"]
    assert w.change.want([0, 2, 3, 4]) == {"code": 409, "why": f"RTX 3080 a: {s['RTX 3080 a']['why_not']}"} and not w.change.changing
    for _ in range(12):                                      # (59 experts or 60: the same thing)
        w.turn()
        w.change.say()
    assert caplog.text.count("RTX 3080 a cannot leave now") == 1 and caplog.text.count("cannot leave now") == 3 and "its state is not written" not in caplog.text
