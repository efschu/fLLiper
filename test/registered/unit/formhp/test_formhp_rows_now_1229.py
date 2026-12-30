# SPDX-License-Identifier: Apache-2.0
"""The free rows of every layer and card in one look (BufSwapHost._rows_now, formhp_promo.RowsNow): the driver's spare rule, asked once for all instead of cell by cell and in four ways of counting.

The worlds are those of test_formhp_ram_rule_1225 and test_formhp_lent_heat: the real exchange, refill, lane board and switch over five stand-in cards, every row's bytes looked at after every round."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import test_formhp_lent_heat as TL
from test_formhp_card_push import Straight
from test_formhp_ram_rule_1225 import C, E_, H, L_, P1, P2, V1, V2, _clean, _lookups, _world  # noqa: F401
from test_formhp_xchg_cheaper_1229 import _life, _reset

from flliper.srt import formhp_kv_elastic as KE
from flliper.srt import formhp_lend_rows as LR
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_lent_heat as LH
from flliper.srt.layers.moe import formhp_promo as PM
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

R = PM.RowsNow
CODES = [H, P1, P2, V1, V2]


@pytest.fixture(autouse=True)
def _nobody_lends(monkeypatch):
    assert PM._native_lib(wait=True) is not None
    monkeypatch.setitem(LR._INSTALLED, "lend", None)


def _own_way(mp):
    """Every question goes the way it went before there was one look."""
    asked = [0]
    mp.setattr(BX.BufSwapHost, "_rows_now", lambda self, *a: asked.__setitem__(0, asked[0] + 1))
    return asked


def _anything(rng, w):
    """Tables nobody would write, for the rule alone: anybody anywhere, on rows that are taken twice or do not exist, and one in ten in a lent cell."""
    d, tb = w.d, w.tables
    lent = int(d._lent_tier_code())
    T, S = np.asarray(tb.tier_of), np.asarray(tb.slot_of)
    T[...] = rng.choice(np.array([H, P1, P2, C, V1, V2, lent], T.dtype), T.shape)
    S[...] = rng.integers(-1, 9, S.shape)
    for k in w.caps:
        w.caps[k] = int(rng.integers(0, 9))
    book = {(int(t), int(l)): set(rng.integers(0, 9, 2).tolist()) for t in (*CODES, C) for l in range(L_) if rng.random() < 0.4}
    w.bx._res_memo = BX.OwnRows(book)
    d._nackq = {(l, t): {int(rng.integers(0, 9))} for l in range(L_) for t in CODES if rng.random() < 0.15}
    d._slotq = {(l, t): {int(rng.integers(0, 9))} for l in range(L_) for t in CODES if rng.random() < 0.15}
    tb.gen = int(getattr(tb, "gen", 0) or 0) + 1
    return T, S, {l: {int(rng.integers(0, 9))} for l in range(L_) if rng.random() < 0.3}


@pytest.mark.parametrize("quarantine", [True, False])
def test_the_one_look_is_the_driver_s_rule_cell_by_cell(monkeypatch, quarantine):
    w, rng, some = _world(monkeypatch), np.random.default_rng(7), 0
    monkeypatch.setattr(SC, "slot_quarantine_on", lambda: quarantine)
    for _ in range(30):
        T, S, barred = _anything(rng, w)
        monkeypatch.setattr(KE, "host_places_barred", lambda l: barred.get(int(l), set()))
        w.bx._forget_rows()
        look, at = w.bx._rows_now(T, S, CODES)
        for l in range(L_):
            for t, u in zip(CODES, at):
                free = w.bx._spare_rows(l, t, T, S, w.bx._res_memo, keep_buffer=False)
                assert (look[R.FIRST][l, u], look[R.FREE][l, u], look[R.OWN][l, u], look[R.LENT][l, u]) == (min(free, default=-1), len(free), len(free), -1), (l, t, free)
                assert look[R.HERE][l, u] == np.count_nonzero(T[l] == t)
                some += bool(free)
        few = [V2, H]                                                   # (some of the cards, in any order)
        look2, at2 = w.bx._rows_now(T, S, few)
        assert look2 is look and at2 == [at[4], at[0]]
        free = {(l, t): w.bx._spare_rows(l, t, T, S, w.bx._res_memo, keep_buffer=False) for l in range(L_) for t in few}
        assert w.bx._spare_first_map(list(free), T, S) == {k: (min(v, default=-1), len(v)) for k, v in free.items()}
        assert np.array_equal(w.bx._ram_free(T, S, w.bx._res_memo, CODES), look[R.FREE][:, at])
    assert some > 200


def test_the_rows_that_are_lent_are_told_from_the_5090_s_own(monkeypatch):
    w, rng = TL.Lent(monkeypatch), np.random.default_rng(5)
    T, S = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of)
    cut = LH.rows_of(w.lend, L_)[0]
    assert set(cut.tolist()) == {TL.BOOT}
    for _ in range(40):
        for l in range(L_):                                             # (somebody leaves his row, or nobody does)
            here = np.flatnonzero(T[l] == H)
            if here.size and rng.random() < 0.5:
                e = int(rng.choice(here))
                T[l][e], S[l][e] = C, -1
        w.tables.gen += 1
        look, (u, *_rest) = w.bx._rows_now(T, S, CODES)
        for l in range(L_):
            free = w.bx._spare_rows(l, H, T, S, w.bx.reserved(), keep_buffer=False)
            low, high = [r for r in free if r < TL.BOOT], [r for r in free if r >= TL.BOOT]
            assert [int(look[k][l, u]) for k in range(5)] == [min(free, default=-1), len(free), len(low), np.count_nonzero(T[l] == H), min(high, default=-1)]
        first, own, lent = LH.free_rows(T, S, w.bx.reserved(), w.bx)
        assert all(np.array_equal(a, b) for a, b in zip((first, own, lent), LH.free_rows(T, S, w.bx.reserved())))
    assert high or low


def test_a_table_the_look_does_not_know_is_asked_cell_by_cell(monkeypatch):
    w = _world(monkeypatch)
    T, S = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of)
    pairs = [(l, t) for l in range(L_) for t in CODES]
    want = w.bx._spare_first_map(pairs, T, S)
    assert w.bx._rows_now(T, S, [H, C]) is None                         # (the RAM's rows are another book)
    assert w.bx._rows_now(T.astype(np.int64), S, CODES) is None and w.bx._rows_now(T[:, ::2], S[:, ::2], CODES) is None
    ours = type(w.d)
    w.d.__class__ = type("Another", (ours,), {"_spares": lambda self, l, t, taken: []})      # (another driver's rule)
    w.bx._forget_rows()
    assert w.bx._rows_now(T, S, CODES) is None
    w.d.__class__ = ours
    with monkeypatch.context() as mp:
        mp.setattr(PM, "native_on", lambda: False)
        w.bx._forget_rows()
        assert w.bx._rows_now(T, S, CODES) is None and all(len(w.bx._spare_rows(l, t, T, S, {}, keep_buffer=False)) == want[(l, t)][1] for l, t in pairs)
    lib, x = PM._native_lib(), R([H, P1], 9)
    cap = np.full((2, 2), 3, np.int32)
    a, b = np.zeros((2, 4), np.uint8), np.zeros((2, 4), np.int16)
    assert x.look(a, b, cap, None, [], []) is not None and x.look(a, b, cap, None, [4], [0]) is None and x.look(a, b, cap, None, [-1], [0]) is None      # (a cell there is not)
    assert R([H, 9], 9).look(a, b, cap, None, [], []) is None and lib is not None                                                                        # (one code, two cards)


def test_a_look_is_kept_until_somebody_sets_out_or_the_tables_or_the_boundary_change(monkeypatch):
    w, n = _world(monkeypatch), [0]
    monkeypatch.setattr(R, "look", lambda self, *a, _f=R.look: (n.__setitem__(0, n[0] + 1), _f(self, *a))[1])
    T, S, bx = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of), w.bx
    l, t = next((l, t) for l in range(L_) for t in CODES if w.caps[(l, t)] > 1 and w.bx._spare_rows(l, t, T, S, {}, keep_buffer=False))
    bx._forget_rows()
    look, at = bx._rows_now(T, S, [t])
    r = int(look[R.FIRST][l, at[0]])
    assert bx._rows_now(T, S, CODES)[0] is look and n == [1]
    res = bx._res_memo = BX.OwnRows(bx.reserved())
    assert bx._rows_now(T, S, CODES)[0] is look and n == [1]            # (a scan's own book, nobody has set out yet)
    res.setdefault((t, l), set()).add(r)
    again = bx._rows_now(T, S, [t])[0]
    assert n == [2] and again[R.FREE][l, at[0]] == look[R.FREE][l, at[0]] - 1 and (t, l) not in bx.__dict__.get("_res_kept", ((), {}))[1]
    bx._res_memo = None
    assert np.array_equal(bx._rows_now(T, S, CODES)[0], look) and n == [3]      # (the scan is over, its book is gone: another book of the same length would be another one)
    w.d._nackq = {(l, t): {r}}                                          # (a row is locked: seen at the next boundary)
    assert bx._rows_now(T, S, CODES)[0][R.FREE][l, at[0]] == look[R.FREE][l, at[0]]
    fly = BX._Flight(gid=0, moves=[(0, 0, H, 0, P1, 0)], t0=0.0)
    for begins in (lambda: bx._tick(), lambda: (setattr(bx, "_scan_due", True), bx.after_launch()), lambda: bx.late_switch(0.0, 0.0)):
        bx._rows_kept, bx.flights = ("a boundary ago",) * 4, [fly]
        with monkeypatch.context() as mp:
            for name in ("exchange_now", "cpu_first_now", "collect"):
                mp.setattr(BX.BufSwapHost, name, lambda self: [])
            mp.setattr(BX.BufSwapHost, "_state", lambda self, f: "wait")
            begins()
        assert bx.__dict__.get("_rows_kept") is None or bx._rows_kept[0] != "a boundary ago"
    bx.flights = []
    e = int(np.flatnonzero(T[l] == t)[0])
    k = bx._rows_now(T, S, CODES)[0]
    w.tables.gen += 1
    T[l][e], S[l][e] = C, -1
    assert bx._rows_now(T, S, [t])[0][R.HERE][l, at[0]] == k[R.HERE][l, at[0]] - 1


def test_a_row_the_kv_took_since_the_rows_were_counted_is_given_to_nobody(monkeypatch):
    """How many rows a card has is counted now and then; the row an expert is sent into is asked for now."""
    w = _world(monkeypatch)
    T, S, bx = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of), w.bx
    bx.CAP_MEMO_S = 1e9
    l = 1
    for t in CODES:
        sp = bx._spare_first_map([(l, t)], T, S)[(l, t)]
        assert sp[1] == 1 and sp[0] == w.caps[(l, t)] - 1               # (the last row of the card is the free one)
        w.caps[(l, t)] -= 1
        assert bx._rows_now(T, S, [t])[0][R.FREE][l, bx._rows_kept[2][t]] == 1 and bx._spare_first_map([(l, t)], T, S)[(l, t)] == (-1, 0)
        w.caps[(l, t)] += 1
        assert bx._spare_first_map([(l, t)], T, S)[(l, t)] == sp
    w = TL.Lent(monkeypatch)
    T, S, cr, bx = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of), np.asarray(w.tables.cpu_row), w.bx
    bx.CAP_MEMO_S, sent, bound = 1e9, [], [TL.BOOT + TL.LENT]
    w.d._cap = lambda l_, t, _f=w.d._cap: min(bound[0], _f(l_, t)) if int(t) == H else _f(l_, t)
    e = int(np.flatnonzero((T[0] == H) & (S[0] == bound[0] - 1))[0])
    T[0][e], S[0][e] = C, -1                                            # the last lent row of layer 0 is free
    w.tables.gen += 1
    ask = dict(host=0, tiers=[H], res={}, launch=lambda g, *a: sent.append((g.moves[0].layer, g.moves[0].dst_row)), most=9, STATS={})
    assert bx._rows_now(T, S, [H])[0][R.LENT][0, bx._rows_kept[2][H]] == bound[0] - 1
    LH.step(bx, np.ones(T.shape), 0.034, T, S, cr, np.ones(T.shape, bool), None, **ask)
    assert sent == [(0, bound[0] - 1)] and bx._spare_first_map([(0, H)], T, S)[(0, H)][1] == 2
    bound[0] -= 1
    LH.step(bx, np.ones(T.shape), 0.034, T, S, cr, np.ones(T.shape, bool), None, **ask)
    assert len(sent) == 1 and bx._spare_first_map([(0, H)], T, S)[(0, H)][1] == 1       # (its buffer row alone: nothing in the memory's key says that this layer has lost one)


@pytest.mark.parametrize("make", [_world, Straight], ids=["over RAM", "card to card"])
@pytest.mark.parametrize("seed", [3, 4])
def test_the_same_experts_move_as_when_every_question_is_asked_by_itself(monkeypatch, make, seed):
    before = dict(BX.STATS)
    with monkeypatch.context() as mp:
        new = _life(mp, make, seed=seed)
    _reset(before)
    with monkeypatch.context() as mp:
        asked = _own_way(mp)
        old = _life(mp, make, seed=seed)
    _reset(before)
    assert asked[0] > 300 and len(new[0]) == len(old[0]) > 100
    for a, b in zip(new[0], old[0]):
        assert a == b
    assert np.array_equal(new[1], old[1]) and all(np.array_equal(a, b) for a, b in zip(new[2], old[2]))


@pytest.mark.parametrize("seed", [1, 2])
def test_and_with_rows_of_the_5090_lent(monkeypatch, seed):
    got = []
    for own_way in (False, True):
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(LH.ENV, "1"), mp.setattr(TL.GW, "tick_beside", lambda: True), mp.setattr(LR.LendRows, "_book", lambda self: None)
            mp.setenv("FLLIPER_FORMHP_RAM_COPY_THREAD", "0")
            asked = _own_way(mp) if own_way else [1000]
            w, rng = TL.Lent(mp), np.random.default_rng(seed)
            w.bx.cpu_first_budget_s = w.bx.take_budget_s = 0.0
            moves, seen = [], set()
            for topic in (range(30, 48), range(4, 20), range(24, 44)):
                for _ in range(30):
                    w.round(TL._asked(rng, list(topic)))
                    for f in w.bx.flights + w.bx.switched:
                        if id(f) not in seen:
                            seen.add(id(f)), moves.append((f, [tuple(map(int, m)) for m in f.moves]))
            got.append(([m for _f, m in moves], [np.asarray(x).copy() for x in (w.tables.tier_of, w.tables.slot_of, w.tables.cpu_row)]))
            assert asked[0] > 300
    (a, ta), (b, tb) = got
    assert len(a) > 100 and a == b and all(np.array_equal(x, y) for x, y in zip(ta, tb))


def test_the_book_of_reserved_rows_is_put_together_once_and_nobody_writes_into_it(monkeypatch):
    """The groups' rows and the standbys of the lent ones: at every question the union of both, one object as long as neither changed; what a scan adds stays the scan's."""
    monkeypatch.setattr(TL.GW, "tick_beside", lambda: True), monkeypatch.setattr(LR.LendRows, "_book", lambda self: None)
    w, rng, n, same = TL.Lent(monkeypatch), np.random.default_rng(1), [0, 0], [None, None]
    real = BX.BufSwapHost.reserved

    def asked(self):
        got = real(self)
        if self.__dict__.get("_res_memo") is not None:
            return got
        want = {}
        for f in BX.BS.booked(self) + list(BX.AC.under_way(self)):
            for t, l, r in f.rows:
                want.setdefault((int(t), int(l)), set()).add(int(r))
        assert self._res_kept[1] == want, "somebody wrote into the groups' own book"
        for l, d in w.lend.standby.items():
            for t, r in d.values():
                want.setdefault((int(t), int(l)), set()).add(int(r))
        assert {k: v for k, v in got.items() if v} == want, "somebody wrote into the book"
        n[0] += 1
        n[1] += got is same[0]
        same[0] = got
        return got

    monkeypatch.setattr(BX.BufSwapHost, "reserved", asked)
    for topic in (range(30, 48), range(4, 20)):
        for _ in range(25):
            w.round(TL._asked(rng, list(topic)))
    assert n[0] > 100 and n[1] > n[0] // 4, n
    fly = BX._Flight(gid=0, moves=[(0, 0, P1, 0, C, 99)], t0=0.0)            # (both have rows in the same cell)
    fly.rows, back = [(C, 0, 99)], {r for t, r in w.lend.standby[0].values() if t == C}
    w.bx.flights = [fly]
    assert back and real(w.bx)[(C, 0)] == back | {99} and w.bx._res_kept[1][(C, 0)] == {99} and w.bx._lent_kept[1][(C, 0)] == back
    book = {(H, 1): {3}, (C, 2): {7}}
    own = BX.OwnRows(book)
    own.setdefault((H, 1), set()).add(4), own.setdefault((P1, 0), set()).add(5), own.setdefault((H, 1), set()).add(6)
    assert book == {(H, 1): {3}, (C, 2): {7}} and own == {(H, 1): {3, 4, 6}, (C, 2): {7}, (P1, 0): {5}} and own[(C, 2)] is book[(C, 2)] and own.book is book


def test_a_row_a_load_is_on_its_way_to_is_no_room(monkeypatch):
    """BufSwapHost._layers_with_room: a card whose free rows are its buffer row and one that somebody is already on his way to takes nobody."""
    w = _world(monkeypatch)
    T, S, bx = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of), w.bx
    ps = bx._partner_tiers()
    assert not bx._layers_with_room(ps, L_).any()
    e = int(np.flatnonzero(T[2] == P1)[0])
    row = int(S[2][e])
    T[2][e], S[2][e] = C, -1
    w.tables.gen += 1
    assert bx._layers_with_room(ps, L_).tolist() == [l == 2 for l in range(L_)]
    bx._res_memo = BX.OwnRows({(P1, 2): {row}})
    assert not bx._layers_with_room(ps, L_).any()


def test_cards_that_all_have_the_rule_need_no_heat(monkeypatch):
    rng, f = np.random.default_rng(0), BX.BufSwapHost._heat_needed_by_cards
    for _ in range(50):
        er, est, used = rng.integers(0, 5, (L_, E_)), rng.integers(-1, 3, (L_, 3)), rng.integers(0, 3, (L_, 3))
        assert f(est, used, er, [0, 1, 1], 3, (0, 1, 2), L_, set()) is False
        assert f(np.full((L_, 3), 5), used, er, [0, 1, 1], 3, (0, 2), L_, set()) == bool((er >= 2).any())
    monkeypatch.setattr(np, "bincount", lambda *a, **k: pytest.fail("counted for nobody"))
    assert f(est, used, er, [0, 1, 1], 3, (0, 1, 2), L_, set()) is False


def test_where_nothing_changed_nothing_is_looked_for(monkeypatch):
    """The signature of the last scan is asked where nothing is under way, and only there."""
    w = _world(monkeypatch)
    n, bx = [0], w.bx
    monkeypatch.setattr(BX.time, "monotonic", lambda: 1000.0)
    monkeypatch.setattr(BX.BufSwapHost, "_xchg_inputs", lambda self, *a, _f=BX.BufSwapHost._xchg_inputs: (n.__setitem__(0, n[0] + 1), _f(self, *a))[1])
    monkeypatch.setattr(BX, "XCHG_EXACT_EVERY", 1)
    bx.exchange_now()
    bx.flights, bx._xchg_more = [], False
    bx._ram_rf.run.clear(), bx._ram_rf.done.clear(), bx.__dict__.get("_order_plans", {}).clear()
    bx.exchange_now()
    bx.flights, bx._xchg_more = [], False
    bx._ram_rf.run.clear(), bx._ram_rf.done.clear(), bx.__dict__.get("_order_plans", {}).clear()
    had = n[0]
    assert had and bx._xchg_sig is not None and bx.exchange_now() == 0 and n[0] == had      # (the same heat, tables and flights: no scan)
    bx._ram_rf.done[(0, P1)] = int(np.flatnonzero(np.asarray(w.tables.tier_of)[0] == P1)[0])
    bx.exchange_now()
    assert n[0] == had + 1                                              # (a copy that has arrived is an event)
