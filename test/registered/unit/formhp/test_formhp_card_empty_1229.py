# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CARD-EMPTY in the buffer swap's simulated world (test_formhp_bufswap_integration_1120): a partner card's experts go into host RAM and come back while the other cards go on exchanging. Every byte, every home and
every row is checked after every boundary."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest

import test_formhp_bufswap_integration_1120 as BI
import test_formhp_ram_exchange_1222 as RX
from no_threads_1229 import no_threads
from flliper.srt.layers.moe import formhp_card_empty as CE
from flliper.srt.layers.moe import formhp_later_rows as LR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

BX, H, P1, P2, C = BI.BX, BI.H, BI.P1, BI.P2, BI.C


class Later:
    """The host's rows for the card (``formhp_later_rows.LaterRows``), in this world's store."""

    def __init__(self, rig, tier, spare=0):
        self.rig, self.index, self.passing = rig, {}, LR.Passing()
        rig.d.pinned_cpu_rows, rig.d.cpu_rows_passing = {}, self.passing
        self.claims = rig.d.pinned_cpu_rows
        self.add(tier, spare)

    def add(self, tier, spare=0):
        for l, k in CE.experts_on(self.rig.d, tier).items():
            rows = self.rig.w.store.cpu[l]
            its = self.index.setdefault(tier, {})[l] = list(range(len(rows), len(rows) + k + spare))
            self.passing.note(l, its, True)
            for r in its:
                row = NS(**vars(rows[0]))
                row.v, row._reserve, row._filled = -7.0, True, False
                rows.append(row)

    def close(self, tier):
        for l, rows in self.index[tier].items():
            self.claims[l] = self.claims.get(l, set()) | set(rows)

    def forget(self, tier):
        """What is noted of their bytes is void, and there are none."""
        assert self.left(tier, self.rig.w.mirror, C) == []
        for l, rows in self.index[tier].items():
            self.passing.note(l, rows, False)
            for r in rows:
                self.rig.w.store.cpu[l][r].v, self.rig.w.store.cpu[l][r]._filled = -9.0, False
                self.rig.d.holder.get(l, {}).pop(r, None)

    def left(self, tier, tables, cpu):
        T, R = np.asarray(tables.tier_of), np.asarray(tables.cpu_row)
        return [(l, int(e), int(R[l, e])) for l, rows in self.index[tier].items() for e in np.flatnonzero(T[l] == cpu) if int(R[l, e]) in rows]


@pytest.fixture
def world(monkeypatch):
    def make(tier=P1, chain=False, **k):
        rig, _reads = RX._rig(monkeypatch, **k)
        rig.bx.v100_ring = BX.LN.RING_MARLIN                 # (the V100 of this world exchanges with the RAM as those of a one-form format do)
        rig.d.v100_buffer_rows = {P2: 1}
        if not chain:                                        # (.. and with it alone: the chain names the 3080s only, as in a server whose V100s lend no room)
            monkeypatch.setattr(BI.SC.CascadeSwapDriver, "lend_chain", lambda self, drv_order=True: NS(t3080=(P1,), v100=()))
            rig.bx.v100 = None
        RX._forget_copies(rig)
        fin = rig.w.store.write_cpu_finish

        def finish(l, r, staged):
            fin(l, r, staged)
            rig.w.store.cpu[l][r]._filled = True

        rig.w.store.write_cpu_finish = finish
        return rig, Later(rig, tier)

    RX.DM._reset()
    yield make
    RX.DM._reset()


def _homes(rig):
    """Every expert has one home, and its bytes lie there."""
    T, S, R = (np.asarray(getattr(rig.w.mirror, k)) for k in ("tier_of", "slot_of", "cpu_row"))
    seen = set()
    for l in range(rig.L):
        for e in range(rig.E):
            t = int(T[l, e])
            at = (l, t, int(R[l, e]) if t == C else int(S[l, e]))
            assert at not in seen, f"two experts in {at}"
            seen.add(at)
            if t == C:
                assert rig.w.store.cpu[l][at[2]].v == float(e), f"expert {e} of layer {l} lives in RAM row {at[2]} without its bytes"
            elif t in (P1, P2):
                assert rig.peer_rows[(t, l, at[2])] == e


def _until(rig, done, limit=600, **k):
    for i in range(limit):
        rig.heat += 1e-6
        rig.boundary()
        _homes(rig)
        if done():
            return i
    raise AssertionError(f"not after {limit} boundaries; {rig.bx.line()}")


def _full(rig, tier):
    """Every layer has the card's buffer row free, and no other: with two the exchange leaves the card out."""
    return all(len(rig.d._spares(l, tier, set())) == BX.BS.BUFFER_ROWS for l in range(rig.L))


def _home(rig, c, later, tier):
    c.back()
    _until(rig, lambda: not c.ram_named())
    later.forget(tier)
    _until(rig, lambda: not c.holes())
    c.through()
    _until(rig, iter([False] * 40 + [True]).__next__)
    _until(rig, lambda: _full(rig, tier), 300)


def _stir(rig, rng, n, hot=(), every=4):
    """``n`` boundaries, a new topic every few; ``hot()`` = [(layer, expert)] it is about. -> experts that changed places in each quarter."""
    out, at = [], np.asarray(rig.w.mirror.tier_of).copy()
    for q in range(4):
        moved = 0
        for i in range(n // 4):
            if i % every == 0:
                rig.heat[:] = rng.gamma(0.5, 60.0, size=rig.heat.shape)
                for l, e in hot() if hot else ():
                    rig.heat[l, e] = 5000.0 + rng.random()
            rig.heat += 1e-6
            rig.boundary()
            _homes(rig)
            now = np.asarray(rig.w.mirror.tier_of)
            moved, at = moved + int((now != at).sum()), now.copy()
        out.append(moved)
    return out


@pytest.mark.parametrize("tier,chain", ((P1, False), (P2, True), (P2, False)))
def test_the_exchange_goes_on_for_as_long_as_the_card_is_out(world, monkeypatch, tier, chain):
    """One free row a layer in the RAM of the start, and the topics are about those in the borrowed rows: each of them that comes onto a card sends somebody down, and he must find a row, however often that was.
    (Counted without threads: with them it was how many reads a busy machine got through, 30 and 81 in the last quarter of two runs that were otherwise the same.)"""
    no_threads(monkeypatch)
    rig, later = world(tier, chain)
    for l in range(rig.L):
        mine = set(later.index[tier].get(l, ()))
        later.claims[l] = set([r for r in rig.d._spares(l, C, set()) if r not in mine][1:])
    kept = {l: set(r) for l, r in later.claims.items()}
    c = CE.CardEmpty(rig.d, tier, later)
    c.out()
    _until(rig, lambda: not c.names())
    moved = _stir(rig, np.random.default_rng(11), 320, lambda: [(l, e) for l, e, _r in later.left(tier, rig.w.mirror, C)])
    assert min(moved) > 0 and moved[3] >= moved[0] // 3, f"it came to a stop: {moved}"
    other = P2 if tier == P1 else P1
    _until(rig, lambda: _full(rig, H) and _full(rig, other), 300)       # (every card has its buffer row again; where none had one, only every XCHG_EXACT_EVERY-th scan looks)
    assert c.names() == []
    for l, r in kept.items():
        later.claims[l] -= r
    _home(rig, c, later, tier)


def test_two_cards_go_and_come_back_one_after_the_other(world):
    """Whoever lives in the borrowed rows of the one when it comes back, and is not one of its own: the other's rows stay open meanwhile, and in the end nobody lives in either's."""
    rig, later = world(P1)
    later.add(P2)
    rng, cards = np.random.default_rng(12), {}
    for t in (P2, P1):
        c = cards[t] = CE.CardEmpty(rig.d, t, later)
        c.out()
        _until(rig, lambda: not c.names())
    _stir(rig, rng, 80)
    for t in (P1, P2):
        _home(rig, cards[t], later, t)
        _stir(rig, rng, 40)
    _until(rig, lambda: _full(rig, P1) and _full(rig, P2), 300)
    assert not later.passing and later.left(P1, rig.w.mirror, C) == later.left(P2, rig.w.mirror, C) == []


def _lie_in(rig, l, where):
    """Experts of the RAM change their row there, with their bytes. ``where`` = {expert: row}."""
    for e, r in where.items():
        rig.w.store.cpu[l][r].v, rig.w.store.cpu[l][r]._filled = float(e), True
        for x in [x for x, y in rig.d.holder.setdefault(l, {}).items() if y == e]:
            rig.d.holder[l].pop(x)
        rig.d.holder[l][r] = e
        np.asarray(rig.w.mirror.cpu_row)[l, e] = r


@pytest.mark.parametrize("tier", (P1, P2))
def test_nobody_lives_in_the_borrowed_rows_any_more_and_the_card_is_filled_all_the_same(world, tier):
    """They came onto other cards, or into other rows, while it was out: its places are for the hottest of the RAM. A V100 the chain does not name is filled by nobody else, and with two free rows in a layer it changes
    nobody there."""
    rig, later = world(tier)
    c = CE.CardEmpty(rig.d, tier, later)
    c.out()
    _until(rig, lambda: not c.names())
    rig.settle()
    rf = rig.bx.__dict__["_ram_rf"]
    _until(rig, lambda: not rf.run and not rig.bx.flights and not rig.bx.switched)
    rf.done.clear()
    for l, its in later.index[tier].items():
        free = [r for r in rig.d._spares(l, C, set()) if r not in its]
        inside = [e for x, e, _r in later.left(tier, rig.w.mirror, C) if x == l]
        _lie_in(rig, l, dict(zip(inside, free)))
    c.back()
    left = c.rest()
    assert left < c.n0 and c.holes() == rig.L
    _home(rig, c, later, tier)


@pytest.mark.parametrize("tier,chain", ((P1, False), (P2, False)))
def test_more_in_the_borrowed_rows_than_the_card_has_places(world, tier, chain):
    """Told to stay while it was being emptied, with everybody else's experts in its rows by then: they take its buffer row one after the other, its coldest goes into a row that stays."""
    rig, later = world(tier, chain)
    n0 = CE.experts_on(rig.d, tier)
    for l, its in later.index[tier].items():
        es = [int(e) for e in np.flatnonzero(np.asarray(rig.w.mirror.tier_of)[l] == C)][: len(its)]
        _lie_in(rig, l, dict(zip(es, its)))
        rig.heat[l, es] = 1e-6 * np.arange(1, len(es) + 1)     # (the coldest there are: nobody fetches them for their heat)
    c = CE.CardEmpty(rig.d, tier, later)
    n = len(later.left(tier, rig.w.mirror, C))
    assert n and _full(rig, tier)
    _home(rig, c, later, tier)
    assert CE.experts_on(rig.d, tier) == n0


@pytest.mark.parametrize("tier,chain", ((P1, False), (P2, True), (P2, False)))
def test_a_card_empties_and_fills_while_the_others_go_on(world, tier, chain):
    rig, later = world(tier, chain)
    assert (P2 in rig.bx._partner_tiers()) == chain
    was = CE.experts_on(rig.d, tier)
    other = P2 if tier == P1 else P1
    c = CE.CardEmpty(rig.d, tier, later)
    assert c.names() == [f"{sum(was.values())} experts live there"] and c.left() == sum(was.values())
    caps = lambda: rig.bx._caps_now(rig.d, rig.L, [H, tier])[:, 1].tolist()                                   # noqa: E731 -- (kept for a quarter of a second, by everybody who looks for a row)
    had = caps()
    assert min(had) > 0
    c.out()
    assert caps() == [0] * rig.L, "from this moment on nobody is offered a row there, whoever looks"
    _until(rig, lambda: not c.names())
    assert c.left() == 0 and all(rig.d._spares(l, tier, set()) == [] for l in range(rig.L)), "nobody may come in"
    n = BX.STATS["loads_peer"]
    rng = np.random.default_rng(5)
    for _ in range(4):                                       # out: the others change places, the card is neither asked nor given anything
        rig.heat[:] = rng.gamma(0.5, 60.0, size=rig.heat.shape)
        q = rig.board.next_seq(c.seat)
        _until(rig, iter([False] * 30 + [True]).__next__)
        assert c.names() == [] and rig.board.next_seq(c.seat) == q, "an order for a card that is out"
    assert BX.STATS["loads_peer"] >= n
    _home(rig, c, later, tier)
    now = CE.experts_on(rig.d, tier)
    assert all(abs(now.get(l, 0) - k) <= 1 for l, k in was.items()), (was, now)
    assert later.left(tier, rig.w.mirror, C) == [], "nobody comes into the borrowed rows again"
    assert CE.experts_on(rig.d, other)


def test_those_in_the_borrowed_rows_go_first(world):
    """Else the hottest of the whole RAM took the places, and the borrowed rows, and their RAM, stayed in use for as long as nobody else came by."""
    rig, later = world()
    for l, mine in later.index[P1].items():                  # (this world's RAM has free rows of its own: nobody comes into them here)
        later.claims[l] = set(rig.d._spares(l, C, set())) - set(mine)
    c = CE.CardEmpty(rig.d, P1, later)
    c.out()
    _until(rig, lambda: not c.names())
    T = np.asarray(rig.w.mirror.tier_of)
    inside = {(l, e) for l, e, _r in later.left(P1, rig.w.mirror, C)}
    assert inside
    for l in range(rig.L):
        for e in np.flatnonzero(T[l] == C):
            rig.heat[l, e] = 1.0 if (l, int(e)) in inside else 50.0
    rig.bx.xchg = False                                      # (who fills the free places, not who changes places with whom)
    c.back()
    _until(rig, lambda: c.rest() == 0)
    now = {(l, int(e)) for l in range(rig.L) for e in np.flatnonzero(np.asarray(rig.w.mirror.tier_of)[l] == P1)}
    assert inside <= now, "colder than all the others, and in all the same"


@pytest.fixture
def lent(monkeypatch):
    """The world of the rows a partner card lends (test_formhp_partner_lend_1225): five cards, three of them with lent rows."""
    import test_formhp_partner_lend_1225 as LW

    monkeypatch.setattr(LW.PL, "WAIT_S", 60.0)
    w = LW.Lent(monkeypatch)
    w.clock = LW.Clock(monkeypatch)
    return LW, w


def test_a_card_that_lends_rows_gets_them_back_first(lent):
    """Nobody may move an expert out of a lent row but the lend's own flip, and nobody else would stop it from filling them again."""
    LW, w = lent
    rng, hot, t = np.random.default_rng(1), np.arange(24, 44), LW.P1
    LW._decode(w, rng, hot, 60)
    rows = [c for c in w.lend.cells if c[0] == t]
    assert all(w.lend.book[c] for c in rows)
    others = {c for c in w.lend.cells if c[0] != t}
    n = 0
    while not w.lend.leaves(t):
        LW._decode(w, rng, hot, 1)
        n += 1
        assert n < 60
    LW._decode(w, rng, hot, 60)
    assert not any(w.lend.book[c] for c in rows) and all(w.lend.book[c] for c in others), "its rows stay empty, the others' are filled again"
    w.lend.returns(t)
    LW._decode(w, rng, hot, 60)
    assert all(w.lend.book[c] for c in rows)


@pytest.mark.parametrize("tier,chain", ((P1, False), (P2, False)))
def test_turned_back_halfway_everybody_is_home_again(world, tier, chain):
    rig, later = world(tier, chain)
    was = CE.experts_on(rig.d, tier)
    c = CE.CardEmpty(rig.d, tier, later)
    c.out()
    _until(rig, lambda: c.left() < c.n0)                     # (this V100 has one expert a layer: they go together)
    _home(rig, c, later, tier)
    now = CE.experts_on(rig.d, tier)
    assert all(abs(now.get(l, 0) - k) <= 1 for l, k in was.items()), (was, now)


def _emptied(rig, later):
    """Out and home again: nobody lives in the borrowed rows."""
    c = CE.CardEmpty(rig.d, P1, later)
    c.out()
    _until(rig, lambda: not c.names())
    c.back()
    _until(rig, lambda: not c.ram_named())
    return c


def test_a_copy_nobody_can_switch_onto_any_more_is_void(world):
    """The card is told to stay while the copy of one of its experts stands ready in a row that nobody comes into from now on. As long as it is noted nobody asks for another, and the layer changes nobody any more."""
    rig, later = world()
    c = CE.CardEmpty(rig.d, P1, later)
    c.out()
    rf, T, hold = rig.bx.__dict__["_ram_rf"], np.asarray(rig.w.mirror.tier_of), rig.d.holder
    on = [int(e) for e in np.flatnonzero(T[0] == P1)]
    mine = later.index[P1][0]
    rf.run.clear(), rf.done.clear()
    hold.setdefault(0, {}).update({mine[0]: on[0], mine[1]: on[1]})
    rf.done.update({(0, P1): on[0], (0, P1 + CE.UP): on[1], (1, P1): 3})
    flight = NS(moves=[(0, on[1], P1, 0, C, mine[1], 0.0)], rows=[(C, 0, mine[1])], loads=[])
    rig.bx.switched.append(flight)
    c.back()
    assert rf.done == {(0, P1 + CE.UP): on[1], (1, P1): 3} and mine[0] not in hold[0] and hold[0][mine[1]] == on[1], "(whose switch is under way needs his)"
    rig.bx.switched.remove(flight)
    c.ram_named()
    assert rf.done == {(1, P1): 3} and mine[1] not in hold[0], ".. and what a copy notes when it ends is looked at again"
    rf.done.clear()


def test_who_can_be_moved_takes_the_rows_that_go(world):
    """The others are for those who need one that stays: an expert that comes into a lent row of the 5090 keeps his."""
    rig, later = world()
    rf, T = rig.bx.__dict__["_ram_rf"], np.asarray(rig.w.mirror.tier_of)
    rig.d.holder.clear()
    l = 0
    rf.run.clear(), rf.done.clear()
    e = int(np.flatnonzero(T[l] == P2)[0])
    assert min(rig.d._spares(l, C, set())) not in later.index[P1][l]
    assert rf.request(l, e, P2, T) and rf.run[(l, P2)][1] in later.index[P1][l]
    rf.run.clear(), rf.done.clear()
    assert rf.request(l, e, P2, T, taken=later.index[P1][l]) and rf.run[(l, P2)][1] not in later.index[P1][l], "where those are full, any"
    rf.run.clear()


def test_whoever_counts_on_a_row_without_living_there_is_waited_for(world, monkeypatch):
    """An expert in a lent row of the 5090 goes back onto his row without a copy, when a prompt comes, however long that takes: with its memory gone he would compute with zeros."""
    from flliper.srt import formhp_lend_rows, formhp_partner_lend

    rig, later = world()
    c = _emptied(rig, later)
    l, mine = next((l, rows) for l, rows in later.index[P1].items())
    for book, name in ((formhp_lend_rows, "standby_rows"), (formhp_partner_lend, "reserved")):
        with monkeypatch.context() as mp:
            mp.setattr(book, name, lambda: {(C, l): {mine[0]}, (P2, l): {0}})
            assert c.rest() == 1 and c.ram_named() == ["1 experts live in the RAM they borrowed"], name
    with monkeypatch.context() as mp:
        mp.setattr(rig.d, "cpu_rows_claimed", lambda: {l: {mine[1]}}, raising=False)
        assert c.rest() == 1
    assert c.ram_named() == []
    with monkeypatch.context() as mp:                        # (.. and a row of the card itself)
        mp.setattr(CE, "experts_on", lambda d, t: {})
        mp.setattr(formhp_lend_rows, "standby_rows", lambda: {(P1, l): {2}})
        assert "1 experts in lent rows of the first card go back there" in c.names()


def test_a_copy_on_its_way_into_the_borrowed_rows_is_waited_for(world):
    """Its end writes down that the row holds him: with the pages gone the next one to move in "without a copy" would compute with zeros."""
    rig, later = world()
    c = _emptied(rig, later)
    l, mine = next((l, rows) for l, rows in later.index[P1].items())
    rf = rig.bx.__dict__.get("_ram_rf")
    if rf is None:
        rf = rig.bx.__dict__["_ram_rf"] = NS(run={})
    was, rf.run = rf.run, {(l, P1): (7, mine[0], None)}
    assert c.rest() == 1 and c.ram_named() == ["1 experts live in the RAM they borrowed"]
    rf.run = {(l, P1): (7, 0, None)}
    assert c.rest() == 0 and c.ram_named() == [], "one into a row of the start"
    rf.run = was


@pytest.mark.parametrize("seat", (0, 1))
def test_an_order_that_may_name_a_borrowed_row_is_waited_for(world, seat):
    """Of a group that was thrown away: no flight names it, and a card carries it out all the same, out of such a row or into it."""
    rig, later = world()
    c = _emptied(rig, later)
    rig.peers_on, c.upto_ram = False, None
    q = rig.board.post(seat, [(0, 1, 0, BX.LN.RING_MARLIN, 0, 8, 0)])[0]
    assert c.ram_named() == ["1 orders to the cards that were given before that are not answered"]
    later_one = rig.board.post(1, [(0, 2, 1, BX.LN.RING_MARLIN, 0, 8, 0)])[0]
    rig.board.answer(seat, q, BX.LN.FAIL, 0)
    assert c.ram_named() == [] and not rig.board.answered(1, later_one), "what comes behind that moment names other rows"


def test_a_step_of_the_drivers_own_that_names_a_borrowed_row_is_waited_for(world):
    rig, later = world()
    c = _emptied(rig, later)
    l, mine = next((l, rows) for l, rows in later.index[P1].items())
    rig.d.job = NS(moves=[(l, 7, P2, 1, C, mine[0])])
    assert c.ram_named() == ["a switch is open that may name it"]
    rig.d.job = NS(moves=[(l, 7, C, mine[0], P2, 1)])
    assert c.ram_named() == ["a switch is open that may name it"]
    rig.d.job = NS(moves=[(l, 7, P2, mine[0], C, 0)])
    assert c.ram_named() == []
    rig.d.job = None


def test_one_expert_more_than_there_are_borrowed_rows_leaves_all_the_same(world):
    """Counted while somebody was on his way there: he takes one of the RAM's other rows."""
    rig, _later = world()
    later = Later(rig, P1, spare=-1)
    c = CE.CardEmpty(rig.d, P1, later)
    c.out()
    _until(rig, lambda: not c.names())
    assert c.left() == 0 and all(len(later.index[P1][l]) < n for l, n in {l: c.n0 // rig.L for l in range(rig.L)}.items())


def _quiet(rig, tier):
    """Nobody asks anything: whoever is on the first card or on the other partner is worth his place, the leaving card's own and the RAM's are not. So nobody but this card gives anybody up."""
    T = np.asarray(rig.w.mirror.tier_of)
    rig.heat[:] = np.where(T == H, 1000.0, np.where((T == P1) | (T == P2), 400.0, 0.0)) + 0.001 * np.arange(rig.E)
    rig.heat[T == tier] = 1.0 + 0.001 * np.arange(int((T == tier).sum()))


def _no_other_row(rig, later, tier):
    """The RAM has the borrowed rows free, and none of its own."""
    for l in range(rig.L):
        later.claims[l] = set(rig.d._spares(l, C, set())) - set(later.index[tier][l])


def _takes_its_buffer_row(rig, tier):
    """In every layer an expert of the RAM lives in that card's buffer row, as after a change of topic: it gives its coldest up as soon as the RAM has a row."""
    T = np.asarray(rig.w.mirror.tier_of)
    for l in range(rig.L):
        e, row = int(np.flatnonzero(T[l] == C)[0]), rig.d._spares(l, tier, set())[0]
        rig.d.holder.get(l, {}).pop(int(np.asarray(rig.w.mirror.cpu_row)[l, e]), None)
        for tab in (rig.w.live, rig.w.mirror):
            np.asarray(tab.tier_of)[l, e], np.asarray(tab.slot_of)[l, e], np.asarray(tab.cpu_row)[l, e] = tier, row, -1
        rig.peer_rows[(tier, l, row)] = e


def _copies_ahead(rig, later, tier):
    """In every layer the last of the borrowed rows holds the bytes of somebody on the first card, made ahead: he is to go when that card takes the next one, and in a server nobody asks anything it does not."""
    rf, T = rig.bx._ram_refill(), np.asarray(rig.w.mirror.tier_of)
    rf._keys.add(H)
    for l in range(rig.L):
        its = later.index[tier][l]
        e, row = int(np.flatnonzero(T[l] == H)[0]), rig.w.store.cpu[l][its[-1]]
        row.v, row._filled = float(e), True
        rig.d.holder.setdefault(l, {})[its[-1]] = e
        rf.done[(l, H)] = e


def _looks(c, now, step=0.1):
    """As the change of the cards looks, some ms after each other; here it is a boundary."""
    def gone():
        now[0] += step
        return c.left() == 0 and not c.names()

    return gone


@pytest.mark.parametrize("tier,other,chain", ((P1, P2, False), (P2, P1, True), (P2, P1, False)))
@pytest.mark.parametrize("more", (0, LR.SPARE))
def test_another_card_gives_somebody_up_while_this_one_goes(world, tier, other, chain, more):
    """RED before (``more`` 0, as many rows as experts): he takes a borrowed row, and one expert a layer stays for good. Two of 1 966 did on a V100 of an idle server, where the 3080 that had come back had two too many."""
    rig, _later = world(tier, chain)
    later, now = Later(rig, tier, spare=more), [0.0]
    _takes_its_buffer_row(rig, other)
    _no_other_row(rig, later, tier)
    _quiet(rig, tier)
    c = CE.CardEmpty(rig.d, tier, later, clock=lambda: now[0])
    c.out()
    look = _looks(c, now)
    if more:
        _until(rig, look, 300)
        assert c.left() == 0
        return
    _until(rig, lambda: look() or now[0] > 12.0)
    assert c.left() == rig.L, "one a layer"


@pytest.mark.parametrize("tier,chain", ((P1, False), (P2, True), (P2, False)))
@pytest.mark.parametrize("gives", (True, False))
def test_a_row_with_a_copy_made_ahead_for_another_card_goes_to_who_has_to_leave(world, monkeypatch, caplog, tier, chain, gives):
    """``gives`` False = MUTANT (it is kept for as long as that card does not ask for it): one expert a layer stays, and what stands in his way is said."""
    rig, later = world(tier, chain)
    now = [0.0]
    _no_other_row(rig, later, tier)
    _quiet(rig, tier)
    _copies_ahead(rig, later, tier)
    c = CE.CardEmpty(rig.d, tier, later, clock=lambda: now[0])
    if not gives:
        monkeypatch.setattr(CE.CardEmpty, "_make_room", lambda self, layers: 0)
        monkeypatch.setattr(type(rig.bx._ram_refill()), "_given_up", lambda self, k, free: [])      # (.. and the exchange does not give the copy up by itself)
    c.out()
    look = _looks(c, now)
    _until(rig, lambda: look() or now[0] > 12.0, 300)
    assert c.left() == (0 if gives else rig.L)
    if not gives:
        assert "0 free rows in RAM, 1 with a copy for another card" in caplog.text and "no copy of him" in caplog.text and "may not move" not in caplog.text


@pytest.mark.parametrize("tier,chain", ((P1, False), (P2, True), (P2, False)))
@pytest.mark.parametrize("busy", (False, True))
def test_the_borrowed_rows_are_empty_soon_beside_answers_too(world, tier, chain, busy):
    """More live in them than the card has places, as when others' experts came there while it was out; the RAM has one row that stays, and a copy made ahead for another card lies in it. ``busy`` = a new topic every few rounds.
    RED without both ways a copy like that is given up, this one's (:meth:`CardEmpty._make_room`) and the exchange's own (``RamRefill._given_up``): they stayed, on the cards for 98 s, and the RAM with them."""
    rig, later = world(tier, chain)
    now, rng = [0.0], np.random.default_rng(3)
    for l, its in later.index[tier].items():
        es = [int(e) for e in np.flatnonzero(np.asarray(rig.w.mirror.tier_of)[l] == C)][: len(its)]
        _lie_in(rig, l, dict(zip(es, its)))
    _quiet(rig, tier)
    rf, T = rig.bx._ram_refill(), np.asarray(rig.w.mirror.tier_of)
    rf._keys.add(H)
    for l in range(rig.L):
        free = [r for r in rig.d._spares(l, C, set()) if r not in later.index[tier][l]]
        later.claims[l] = set(free[1:])
        e = int(np.flatnonzero(T[l] == H)[0])
        rig.w.store.cpu[l][free[0]].v, rig.w.store.cpu[l][free[0]]._filled = float(e), True
        rig.d.holder.setdefault(l, {})[free[0]] = e
        rf.done[(l, H)] = e
    n0 = CE.experts_on(rig.d, tier)
    c = CE.CardEmpty(rig.d, tier, later, clock=lambda: now[0])
    n = len(later.left(tier, rig.w.mirror, C))
    assert n
    real = later.close
    later.close = lambda t: (real(t), [later.claims.__setitem__(l, set(later.claims[l]) | set(its)) for l, its in later.index[t].items()])
    c.back()
    looks = [0]

    def gone():
        now[0], looks[0] = now[0] + 0.1, looks[0] + 1
        if busy and looks[0] % 4 == 0:
            rig.heat[:] = rng.gamma(0.5, 60.0, size=rig.heat.shape)
        return not c.ram_named()

    _until(rig, gone, 60 * n)
    assert c.rest() == 0 and sum(CE.experts_on(rig.d, tier).values()) >= sum(n0.values())


def test_a_card_nobody_finds_a_row_for_says_that_it_is_not_empty(world, caplog):
    """No free row in RAM at all, for as long as it lasts: it is named, by how many live there, at every look, and whoever waits gives up by his own limit (test_formhp_cards_1229, "stays")."""
    rig, _later = world()
    later = Later(rig, P1, spare=-2)
    now = [0.0]
    c = CE.CardEmpty(rig.d, P1, later, clock=lambda: now[0])
    for l in range(rig.L):                                   # (this world's RAM has free rows of its own: nobody comes into them)
        later.claims[l] = set(rig.d._spares(l, C, set())) - set(later.index[P1].get(l, ()))
    c.out()
    _until(rig, iter([False] * 80 + [True]).__next__)
    n = c.left()
    assert 0 < n < c.n0 and c.names()[0] == f"{n} experts live there"
    _until(rig, iter([False] * 40 + [True]).__next__)
    now[0] = 11.0
    assert c.left() == n and c.names()[0] == f"{n} experts live there" and f"{n} of {c.n0} experts are still there" in caplog.text
    c.back()                                                 # (told to stay it is what it was)
    _until(rig, lambda: c.rest() == 0)


def test_the_exchanges_one_call_leaves_it_to_the_steps_while_a_card_is_out(world):
    """It has one mask for all of its steps, and into a lent row nobody may come out of a RAM row that goes again (formhp_lent_heat asks): so it says None before it looks at anything."""
    from flliper.srt.layers.moe import formhp_xchg_plan as XP

    asked = []

    class Drv:
        executor = property(lambda self: asked.append("executor"))
        cpu_rows_passing = {0: {9}}

    assert XP.scan(NS(drv=Drv()), {}, None, None, T=np.zeros((2, 4), np.uint8), SL=None, cr=None, movable=None, tiers=[H, P1], order=[0, 1], rank=[0, 1], res={}, xl=set(), gated=False, launch=None) is None
    assert asked == ["executor"]
    Drv.cpu_rows_passing = {}
    with pytest.raises(AttributeError):                      # (every card is in: it goes on, and this world has nothing for it)
        XP.scan(NS(drv=Drv(), __dict__={}), {}, None, None, T=np.zeros((2, 4), np.uint8), SL=None, cr=None, movable=None, tiers=[H, P1], order=[0, 1], rank=[0, 1], res={}, xl=set(), gated=False, launch=None)


def test_an_empty_card_stays_unnamed(world):
    rig, later = world()
    c = CE.CardEmpty(rig.d, P1, later)
    c.out()
    _until(rig, lambda: not c.names())
    assert c.names() == []


@pytest.mark.parametrize("seat", (0, 1))
def test_a_card_that_owes_an_answer_holds_everybody_up_whoever_it_is(world, seat):
    """Who writes into another card's row has the order on his OWN lane: the lane of the card that leaves is empty then, and somebody would still write into it."""
    rig, later = world()
    c = CE.CardEmpty(rig.d, P1, later)
    assert c.seat == 0
    c.out()
    rig.peers_on = False
    q = rig.board.post(seat, [(0, 1, 0, BX.LN.RING_MARLIN, 0, 8, 0)])[0]       # (of a group that was given up: no flight names it)
    for l in range(rig.L):                                   # (whoever lived there is gone, by the tables)
        T = np.asarray(rig.w.mirror.tier_of)
        T[l][T[l] == P1] = C
    rig.bx.flights, rig.bx.switched, rig.bx.__dict__["_ram_rf"] = [], [], None
    assert c.names() == ["1 orders to the cards that were given before that are not answered"]
    later_one = rig.board.post(1, [(0, 2, 1, BX.LN.RING_MARLIN, 0, 8, 0)])[0]  # (what comes behind that moment names other cards)
    rig.board.answer(seat, q, BX.LN.FAIL, 0)
    assert c.names() == [] and not rig.board.answered(1, later_one)


def test_what_is_noted_of_the_cards_free_rows_is_void(world):
    """Its memory comes back empty: a switch onto a copy the host still believes in would compute with zeros."""
    rig, later = world()
    c = CE.CardEmpty(rig.d, P1, later)
    ahead = rig.bx._ahead = CE.AC.Book()
    ahead.put(0, 3, P1, 4)
    ahead.put(1, 5, P2, 4)
    book = CE.SH.book_of(rig.d.executor).shadow
    book.add(0, P1, 4, 7)
    book.mark_ready(0, P1, 4)
    book.add(0, P2, 4, 8)
    assert c.forget_copies() == 2
    assert list(ahead.held) == [(1, 5)] and book.homes_of(0, P1) == {} and book.homes_of(0, P2) == {4: 8} and book.lookup(0, P1, 7) is None
    rig.d._audit_busy = True
    assert "the live audit looks at rows of the cards" in c.names()


def test_a_card_nobody_leaves_is_said_once(world, caplog):
    rig, later = world()
    now = [0.0]
    c = CE.CardEmpty(rig.d, P1, later, clock=lambda: now[0])
    c.left()
    assert "nobody has left" not in caplog.text
    now[0] = 11.0
    c.left()
    c.left()
    assert caplog.text.count("nobody has left") == 1 and f"{c.n0} of {c.n0} experts" in caplog.text


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
