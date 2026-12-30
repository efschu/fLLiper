# SPDX-License-Identifier: Apache-2.0
"""What an expert who changes places costs the scheduler's thread, made less without a change in who moves where. Every short way here has the long one it stands for beside it: the same experts, the same rows, the same
orders on the boards, the same words, one by one."""

from __future__ import annotations

import os
import time
from concurrent.futures import Future

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace as NS

import numpy as np
import pytest
from test_formhp_card_push import Late, Straight
from test_formhp_ram_rule_1225 import (C, CARDS, E_, H, L_, P1, P2, SEAT, V1, V2, _clean, _lookups, _world)  # noqa: F401

from flliper.srt.layers.moe import formhp_ahead_copies as AC
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_heat_order as HO
from flliper.srt.layers.moe import formhp_ram_refill as RF
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.srt.layers.moe import formhp_swap_engine as SE
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

COUNTS = ("ram_in", "loads_host", "loads_peer", "board_full", "launch_vacated_waits", "launch_late_card_waits", "ram_far_waits", "ram_promotes", "ram_demotes", "switched_moves", "order_pairs", "order_straight")


def _words(board):
    """All it holds but the times of the answers."""
    w = board.w.copy()
    w[w > 10 ** 14] = 0
    return w


class _Clock:
    """Goes on by itself just enough for whoever waits in a loop."""

    def __init__(self):
        self.n, self.t = 0, 1000.0

    def next(self):
        self.n, self.t = self.n + 1, 1000.02 + 0.05 * (self.n + 1)

    def __call__(self):
        self.t += 1e-7
        return self.t


class _AtOnce:
    """The threads that read an expert from the checkpoint where a card's lane has no line for his copy: he is there when he is asked for, not when a thread got a processor (``busy`` was another life one time in ten)."""

    @staticmethod
    def submit(f, *a):
        done = Future()
        done.set_result(f(*a))
        return done


def _life(mp, make, rounds=150, seed=3, busy=False):
    """Three topics through the exchange. ``busy``: now and then a card's lane is full, a row not clear yet, the card behind with an expert. -> (every group that set out, in order, with its rows; the boards' words; the tables; the counts)."""
    mp.setenv("FLLIPER_FORMHP_RAM_COPY_THREAD", "0")                    # (a copy is there when it returns, not when its thread got a processor)
    w, rng, seen, out = make(mp), np.random.default_rng(seed), set(), []
    clock = _Clock()
    mp.setattr(time, "monotonic", clock)                                  # (a round lasts 50 ms here, however long the machine takes for it)
    w.bx.cpu_first_budget_s = w.bx.take_budget_s = 0.0                   # (nothing by the clock on the wall)
    w.bx._promo_budget.per_scan = lambda n: 16
    w.bx._ram_rf.pool = _AtOnce()
    if busy:                                                              # (by the round, not by the call: the short way asks less often)
        mp.setattr(LN.LaneBoard, "can_post", lambda self, seat, n=1, _f=LN.LaneBoard.can_post: (clock.n + seat) % 5 != 0 and _f(self, seat, n))
        mp.setattr(SC.CascadeSwapDriver, "vacated_unsettled", lambda self, tier, l, r: (clock.n + l) % 4 == 0)
        w.d.control.late_expert_open = lambda seat, l, e: (clock.n + e) % 6 == 0
    keep = []
    for topic in (np.arange(24, 44), np.arange(4, 24), np.arange(14, 40)):
        for _ in range(rounds // 3):
            clock.next()
            w.round(_lookups(rng, topic))                                 # (looks up every row of every card behind every round)
            for f in w.bx.flights + w.bx.switched:
                if id(f) not in seen:
                    seen.add(id(f)), keep.append(f)
                    out.append(([tuple(map(int, m)) for m in f.moves], [tuple(map(int, r)) for r in f.rows], [(ld.kind, ld.seat, ld.seq, ld.ring_id, ld.key, ld.src) for ld in f.loads]))
    tb = w.tables
    return out, _words(w.board), [np.asarray(x).copy() for x in (tb.tier_of, tb.slot_of, tb.cpu_row)], {k: BX.STATS.get(k, 0) for k in COUNTS}


def _same(a, b):
    assert len(a[0]) == len(b[0]) > 100
    for x, y in zip(a[0], b[0]):
        assert x == y
    assert np.array_equal(a[1], b[1]) and all(np.array_equal(x, y) for x, y in zip(a[2], b[2])) and a[3] == b[3], (a[3], b[3])


def _reset(before):
    BX.STATS.clear()
    BX.STATS.update(before)


@pytest.mark.parametrize("make", [_world, Straight], ids=["over RAM", "card to card"])
@pytest.mark.parametrize("long_way", ["orders", "orders, refused now and then", "free rows", "standby", "room", "pairs"])
def test_the_same_experts_move_the_same_way(monkeypatch, make, long_way):
    before, busy = dict(BX.STATS), "refused" in long_way
    with monkeypatch.context() as mp:
        new = _life(mp, make, busy=busy)
    _reset(before)
    used = [0]

    def counted(value):
        def f(*_a, **_k):
            used[0] += 1
            return value
        return f

    with monkeypatch.context() as mp:
        if long_way.startswith("orders"):                                          # every order goes through all of ``_launch``
            mp.setattr(BX.BufSwapHost, "_launch_up", counted(NotImplemented))
        elif long_way == "free rows":                                     # the driver is asked for a layer's free RAM rows, twice an expert
            mp.setattr(RF.FreeRows, "__getitem__", lambda self, l: counted([int(r) for r in self.drv._spares(l, C, set())])())
        elif long_way == "standby":                                       # the driver is asked which RAM row is his
            mp.setattr(BX.BufSwapHost, "_demote_target", lambda self, l, e, t, rows=None, _f=BX.BufSwapHost._demote_target: (used.__setitem__(0, used[0] + 1), _f(self, l, e, t))[1])
        elif long_way == "room":                                          # every card's unoccupied rows are counted out
            mp.setattr(BX.BufSwapHost, "_rows_now", lambda self, T, S, codes, _f=BX.BufSwapHost._rows_now: None if list(codes) == self._partner_tiers() else _f(self, T, S, codes))
            mp.setattr(BX.BufSwapHost, "_caps_now", lambda self, drv, L, tiers, _f=BX.BufSwapHost._caps_now: (used.__setitem__(0, used[0] + 1), None)[1] if list(tiers) == self._partner_tiers() else _f(self, drv, L, tiers))
        else:
            mp.setattr(HO, "best", lambda *a, _f=best_reference, **k: (used.__setitem__(0, used[0] + 1), _f(*a, **k))[1])
        old = _life(mp, make, busy=busy)
    assert used[0] > 20
    _same(new, old)
    if busy:
        assert min(new[3][k] for k in ("board_full", "launch_vacated_waits", "launch_late_card_waits")) > 0, new[3]


@pytest.mark.parametrize("backed", [True, False])
def test_a_standby_nobody_has_written_is_none(monkeypatch, backed):
    w = _world(monkeypatch)
    e = int(np.flatnonzero(np.asarray(w.tables.tier_of)[0] == P1)[0])
    r = len(w.d.store.cpu[0])
    w.d.store.cpu[0].append(w.d.store.cpu[0][0])                          # (a RAM row nobody lives in)
    w.d.holder[0] = {r: e}
    monkeypatch.setattr(SC.CascadeSwapDriver, "_row_backed", lambda self, l, q: backed or q != r)
    rows = RF.FreeRows(w.d)
    assert rows[0] == [r] and w.bx._demote_target(0, e, P1, rows) == w.bx._demote_target(0, e, P1) == (r if backed else None)
    assert w.bx._demote_target(0, e + 1, P1, rows) is None                # (somebody else's)


def best_reference(score, T, movable, codes, rank, v100, need, past=None, but=()):
    """:func:`formhp_heat_order.best` with both ends of every card looked for, whether a way asks or not."""
    L = int(T.shape[0])
    ar, hi, lo = np.arange(L), {}, {}
    for t in codes:
        here = movable & (T == int(t))
        a = np.where(here, score, -np.inf)
        hi[int(t)] = (a.argmax(axis=1), a.max(axis=1))
        a = np.where(here, score, np.inf)
        lo[int(t)] = (a.argmin(axis=1), a.min(axis=1))
    out, left = [], np.ones(L, bool)
    for r in sorted(set(rank)):
        ways = [(int(v), int(u)) for u, ru in zip(codes, rank) if ru == r for v, rv in zip(codes, rank) if rv > r and int(v) in v100 and (int(v), int(u)) not in but]
        if not ways:
            continue
        g = np.stack([hi[v][1] - lo[u][1] for v, u in ways])
        if r == 0 and past is not None:
            g = np.where(past, -np.inf, g)
        k = g.argmax(axis=0)
        for l in np.flatnonzero(left & (g[k, ar] >= np.array([need(v, u) for v, u in ways])[k])).tolist():
            v, u = ways[int(k[l])]
            out.append(HO.Pair(l, int(hi[v][0][l]), v, int(lo[u][0][l]), u, float(g[k[l], l])))
            left[l] = False
    out.sort(key=lambda p: -p.gain)
    return out


def test_the_best_pairs_are_the_same_whoever_may_move():
    rng = np.random.default_rng(1)
    for i in range(60):
        T = rng.choice([H, P1, P2, V1, V2, C], (6, 40)).astype(np.uint8)
        score, movable, past = rng.random((6, 40)).round(2), rng.random((6, 40)) < 0.8, rng.random(6) < 0.3
        but = set() if i % 3 == 0 else {(V1, P1), (V2, P2)} if i % 3 == 1 else {(v, p) for v in (V1, V2) for p in (P1, P2)}
        a = (score, T, movable, [H, P1, P2, V1, V2], [0, 1, 1, 2, 3], {V1, V2}, lambda v, u: 0.2 + 0.1 * (u == H), past, but)
        assert HO.best(*a) == best_reference(*a)


def _post_reference(self, seat, cmds):
    """:meth:`LaneBoard.post` with a view a field."""
    seqs = []
    for c in cmds:
        seq = self._next_seq[int(seat)]
        k = seq % self.cap
        row, old = self._cmd(seat, k), int(self._cmd(seat, k)[LN.C_SEQ])
        if old:
            d = self._done(seat, k)
            self._archive[(int(seat), old)] = (int(d[LN.D_STATUS]), int(d[LN.D_AUX]))
        row[1:] = [int(x) for x in c]
        self._done(seat, k)[:] = 0
        row[LN.C_SEQ] = seq
        seqs.append(seq)
        self._next_seq[int(seat)] = seq + 1
    if seqs:
        self._head(seat)[0] = seqs[-1]
    return seqs


def test_the_board_holds_the_same_words():
    rng = np.random.default_rng(2)
    a, b = (LN.LaneBoard(np.zeros(LN.bytes_needed(4, 8) // 8, np.int64), 4, 8, create=True) for _ in range(2))
    for _ in range(400):
        s, n = int(rng.integers(0, 4)), int(rng.integers(0, 4))
        if a.can_post(s, n):
            cmds = [tuple(int(x) for x in rng.integers(0, 1 << 40, 7)) for _ in range(n)]
            assert a.post(s, cmds) == _post_reference(b, s, cmds)
        s = int(rng.integers(0, 4))
        for q in range(max(1, a.head(s) - 7), a.head(s) + 1):
            if rng.random() < 0.5 and a.status(s, q)[0] == LN.PENDING:
                st, aux = int(rng.choice([LN.DONE, LN.FAIL])), int(rng.integers(0, 9))
                a.answer(s, q, st, aux), b.answer(s, q, st, aux)
        assert np.array_equal(_words(a), _words(b)) and a._archive == b._archive and a._next_seq == b._next_seq
    with pytest.raises(LN.LaneError):
        a.post(0, [(0,) * 7] * 9)


def test_a_layer_is_asked_for_once_a_scan():
    asked = []
    rows = RF.FreeRows(NS(_spares=lambda l, t, taken: asked.append((l, t)) or [np.int64(3), np.int64(l)]))
    assert rows[7] == [3, 7] and rows[7] == [3, 7] and rows[1] == [3, 1] and asked == [(7, C), (1, C)]


def test_where_a_ram_row_lies_is_asked_again_when_it_is_another_one(monkeypatch):
    w = _world(monkeypatch)
    way = RF.CardIn(w.d)
    row, r = w.d.store.cpu[0], 0
    assert way.way(0, P1, r) and way.way(0, P1, r)
    row[r].gu = row[r].gu.clone()                                         # (moved out of the shared file)
    assert not way.way(0, P1, r) and way.way(0, H, r)


def test_nobody_has_a_copy_and_nobody_is_asked(monkeypatch):
    """Ahead copies are the 5090's victims on their way to a partner card. Where they go to the RAM there are none, and the boundary asked the exchange's books for everybody new there."""
    T = np.array([[C, C, H, P1]], np.uint8)
    asked = []
    bx = NS(drv=NS(executor=NS(tables=NS(tier_of=T, slot_of=T, cpu_row=T))), flights=[], _in_prefill=lambda: False, busy=lambda: asked.append("busy") or {}, reserved=lambda: asked.append("reserved") or {})
    monkeypatch.setattr(AC, "book", lambda b, _b=AC.Book(): _b)
    b = AC.book(bx)
    assert AC.use(bx) == 0 and b.n["missed"] == 2 and not asked
    T[0, 2] = C
    assert AC.use(bx) == 0 and b.n["missed"] == 3 and not asked           # one more who is new there
    T[0, 0] = H
    assert AC.use(bx) == 0
    T[0, 0] = C
    assert AC.use(bx) == 0 and b.n["missed"] == 4                         # .. and one who has come again


# ---------------------------------------------------------------------------------------------------------------------------------------- the pairs of cards
class Crossing(Straight):
    """The 5090 copies between its own rows and every other card's, one job a scan, seat and direction, and the V100s are read by the others, as in the server; the 3080s are not written by them (:class:`Straight` has that)."""

    def __init__(self, mp):
        super().__init__(mp)
        self.jobs, tier = [], {s: t for t, s in SEAT.items()}
        self.paths = NS(ok=lambda reader, source: True, takes=lambda w, t: w == BX.ON_5090, gbps={}, layouts={SEAT[V1]: 1, SEAT[V2]: 1}, off=set(), writes_off=set())

        def cross(seat, items, blocks, down):
            self.jobs.append((seat, down, [tuple(int(x) for x in i) for i in items]))
            for l, _e, a, _l, b in self.jobs[-1][2]:
                mine, theirs = self.host[l].w13, self.cards[(l, tier[seat])]
                if down:
                    theirs[b] = mine[a].numpy()[:4].view(np.int32)[0]
                else:
                    mine[b].numpy()[:4].view(np.int32)[0] = theirs[a]
            return len(self.jobs)

        lanes = NS(paths=self.paths, has_seat=lambda s: True, cross_async=cross, cross_note=lambda *a: 0)
        mp.setattr(self.bx, "_p2p_ctx", lambda: (lanes, self.host))
        for name, says in (("async_done", True), ("async_wait", True), ("async_release", None), ("async_info", {})):
            mp.setattr(SE, name, lambda _h, says=says: says)
        for p in self.peers[0].poll.__closure__:                              # (a row the 5090 has written is booked by a command without bytes)
            for ld in p.cell_contents if isinstance(p.cell_contents, list) else ():
                ld.rings[LN.RING_P2P_BOOK] = self.flat[:0]

    def _card(self, tier, l, r, b, rid):
        if int(rid) == LN.RING_P2P_BOOK:
            return None
        if int(rid) == LN.RING_P2P_IN:
            self.cards[(int(l), tier)][int(r)] = self.cards[(int(l), next(t for t, s in SEAT.items() if s == int(b[0])))][int(b[1])]
            return None
        return super()._card(tier, l, r, b, rid)


def _late(mp):
    w = Late(mp, 5)
    w.check = lambda: None                                                # (its groups fail now and then, by intent)
    return w


@pytest.mark.parametrize("busy", [False, True], ids=["", "refused now and then"])
@pytest.mark.parametrize("make, ways", [(_world, ""), (Straight, "pull push"), (Crossing, "p2p pull"), (_late, "pull push")], ids=["over RAM", "written by the V100s", "in one job with the 5090", "late, and broken now and then"])
def test_a_pair_of_cards_is_ordered_the_same_way(monkeypatch, make, ways, busy):
    """MUTANTS (a card asked for one line where a group takes two of it; the ways kept over the scan's end; a seat of a V100's push not counted; the row nobody has given up yet not asked for): another order, or one that breaks."""
    before, lives, worlds = dict(BX.STATS), [], []
    kinds = {"xchg_p2p_moves", "xchg_pull_moves", "xchg_push_moves"}
    for short in (True, False):
        _reset(before)
        with monkeypatch.context() as mp:
            taken, real = [0], BX.BufSwapHost._launch_cards
            mp.setattr(BX.BufSwapHost, "_launch_cards", lambda self, *a: (f := real(self, *a) if short else NotImplemented, taken.__setitem__(0, taken[0] + (f is not NotImplemented)))[0])
            lives.append((*_life(mp, lambda mp: worlds.append(make(mp)) or worlds[-1], busy=busy), {k: BX.STATS.get(k, 0) for k in kinds}, taken[0]))
    _reset(before)
    _same(lives[0], lives[1])
    assert getattr(worlds[0], "jobs", None) == getattr(worlds[1], "jobs", None) and lives[0][4] == lives[1][4]
    assert (lives[0][5] > 15) is bool(ways) and not lives[1][5] and {k for k, n in lives[0][4].items() if n} == {f"xchg_{w}_moves" for w in ways.split()}


def test_the_ways_are_looked_for_once_a_scan_and_again_when_one_is_shut(monkeypatch):
    w, asked = Straight(monkeypatch), []
    monkeypatch.setattr(BX.BufSwapHost, "_pull_route", lambda self, st, dt, *a, _f=BX.BufSwapHost._pull_route: (asked.append((st, dt)), _f(self, st, dt, *a))[1])
    bx, v, p = w.bx, SEAT[V1], SEAT[P1]
    bx.v100 = set()
    push, pull = (bx.PUSH, p, v, False), (bx.PULL, v, p, False)
    assert [bx._way_of(V1, P1), bx._way_of(P1, V1), bx._way_of(V1, P1), bx._way_of(H, C), bx._way_of(H, P1)] == [push, pull, push, None, None] and asked == [(V1, P1), (P1, V1), (H, P1)]
    for _ in range(bx.PUSH_FAIL_MAX):
        bx._way_bad(BX.WRITES, (v, p))
    assert bx._way_of(V1, P1) is None and bx._way_of(P1, V1) == pull, "shut from the next expert on"
    monkeypatch.setattr(bx, "_ways_off", {k: (0.0, off) for k, (_at, off) in bx._ways_off.items()})
    bx._ways_again()
    assert bx._way_of(V1, P1) == push
    monkeypatch.setenv("FLLIPER_FORMHP_HEAT_DIRECT", "0")
    assert bx._way_of(V1, P1) == push
    bx._p2p_flush()
    assert bx._way_of(V1, P1) is None, "the brake: from the next scan on"


def test_an_order_that_breaks_keeps_the_rows_of_those_that_went_out(monkeypatch):
    """The second of a group's orders fails: the first is out, and nobody may land in its row before the card has answered."""
    from flliper.srt.layers.moe import formhp_buffer_swap as BS

    w = Straight(monkeypatch)
    bx, T, S = w.bx, np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of)
    a, b = (int(np.flatnonzero(T[0] == t)[0]) for t in (P1, P2))
    bx.v100, n, real = set(), len(bx.flights), w.board.post
    g = BS.Group(layer=0, moves=[BS.Move(0, a, 1, int(S[0, a]), 2, w.caps[(0, P2)] - 1), BS.Move(0, b, 2, int(S[0, b]), 1, w.caps[(0, P1)] - 1)])
    monkeypatch.setattr(w.board, "post", lambda seat, cmds: real(seat, cmds) if seat == SEAT[P2] else (_ for _ in ()).throw(LN.LaneError("full")))
    with pytest.raises(LN.LaneError):
        bx._launch(g, [H, P1, P2], np.asarray(w.tables.cpu_row))
    f = bx.flights[-1]
    assert len(bx.flights) == n + 1 and f.moves == [] and f.rows == [(P1, 0, w.caps[(0, P1)] - 1), (P2, 0, w.caps[(0, P2)] - 1)] and [ld.seat for ld in f.loads] == [SEAT[P2]]
