# SPDX-License-Identifier: Apache-2.0
"""deepseek-v41-1227: the hotter expert lies on the faster card, also across a V100 no chain names (formhp_heat_order) -- in the world of test_formhp_ram_rule_1225: five cards, every row's
bytes looked at after every round."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

import test_formhp_ram_rule_1225 as TR
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_card_paths as CP
from flliper.srt.layers.moe import formhp_heat_order as HO
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_ram_rule as RR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

H, P1, P2, C, V1, V2 = TR.H, TR.P1, TR.P2, TR.C, TR.V1, TR.V2
SEAT, GU, DN, L_, E_ = TR.SEAT, TR.GU, TR.DN, TR.L_, TR.E_
_clean = TR._clean                                          # (the fixture)
ON_CARDS = 20                                               # experts 0 .. 19 of a layer lie on the cards at the start, by their number: 2, 5, 5, 4, 4


class Spare(TR.World):
    """The same with ``spare`` free CPU rows a layer, and ``lanes``: the 3080s are read straight, the V100s by nobody."""

    def __init__(self, mp, spare=4, lanes=False):
        super().__init__(mp, TR.KS, E_, np.tile(np.arange(E_, 0, -1, dtype=np.float64), (L_, 1)))
        had = len(self.d.store.cpu[0])
        rows = had + spare
        flat, offs, cpu = torch.zeros(L_ * rows * (GU + DN), dtype=torch.uint8), np.zeros((L_, rows, 2), np.int64), {}
        for l in range(L_):
            cpu[l] = []
            for r in range(rows):
                a = (l * rows + r) * (GU + DN)
                offs[l, r] = (a, a + GU)
                cpu[l].append(NS(gu=flat[a:a + GU], down=flat[a + GU:a + GU + DN], sg=1.0, su=1.0, sd=1.0))
                if r < had:
                    cpu[l][r].gu.copy_(self.d.store.cpu[l][r].gu)
        base = int(flat.data_ptr())
        self.flat, self.d.store.cpu = flat, cpu
        mp.setitem(PC.SHARE, "share", NS(flat=flat, offs=offs, base_ptr=lambda: base, pinned=True))
        src = {LN.RING_RAM_IN: flat, LN.RING_RAM_OUT: flat, LN.RING_MARLIN: self.ring, LN.RING_P2P_IN: CP.Sources()}
        self.straight = 0
        self.peers = [LN.SeatLoader(self.board, s, src, lambda l, e, r, b, rid, _t=t: self._card(_t, l, r, b, rid)) for t, s in SEAT.items()]
        if lanes:
            paths = NS(ok=lambda reader, source: source in (SEAT[P1], SEAT[P2]) and reader >= 0, gbps={}, layouts={}, off=set())
            mp.setattr(self.bx, "_p2p_ctx", lambda: (NS(paths=paths, has_seat=lambda s: False), None))

    def _card(self, tier, l, r, b, rid):
        if int(rid) != LN.RING_P2P_IN:
            return super()._card(tier, l, r, b, rid)
        t = next(t_ for t_, s in SEAT.items() if s == int(b[0]))
        assert t in (P1, P2), "nobody reads out of a V100"
        self.straight += 1
        self.taken.append((tier, int(l), int(r)))
        self.cards[(int(l), tier)][int(r)] = self.cards[(int(l), t)][int(b[1])]


def _rounds(w, rng, often, rounds, seldom=()):
    """Every round routes most of ``often`` and now and then one of ``seldom``. -> the tiers after it; the count of experts on the CPU, round by round, is what it was."""
    n0, on_cpu = (np.asarray(w.tables.tier_of) == C).sum(), set()
    for _ in range(rounds):
        R = np.zeros((L_, E_))
        for l in range(L_):
            R[l, rng.choice(often, max(1, len(often) - 1), replace=False)] = 1.0
            if len(seldom) and rng.random() < 0.15:
                R[l, rng.choice(seldom)] = 1.0
        w.round(R)
        T = np.asarray(w.tables.tier_of)
        assert (T == C).sum() == n0
        on_cpu |= {(int(l), int(e)) for l, e in zip(*np.nonzero(T == C))}
    return np.asarray(w.tables.tier_of), on_cpu


HOT = [12, 13, 14, 15, 16, 17, 18]                         # a V100 a's four and three of b's
REST = [e for e in range(ON_CARDS) if e not in HOT]


@pytest.mark.parametrize("lanes", [False, True])
def test_what_grows_hot_on_a_v100_comes_onto_the_faster_cards(monkeypatch, lanes):
    w, rng = Spare(monkeypatch, lanes=lanes), np.random.default_rng(5)
    T0 = np.asarray(w.tables.tier_of).copy()
    assert np.isin(T0[:, HOT], (V1, V2)).all()
    T, on_cpu = _rounds(w, rng, HOT, 160, REST)
    assert np.isin(T[:, HOT], (H, P1, P2)).all(), w.bx.line()
    assert not {(l, e) for l, e in on_cpu if e < ON_CARDS}, "somebody went to the CPU for it"
    for u, t in enumerate(TR.CARDS):
        assert ((T == t).sum(axis=1) == w.K[:, u]).all()
    assert BX.STATS["order_pairs"] >= 2 * L_ and not BX.STATS.get("order_copy_lost") and (w.straight > 0) == lanes
    n = BX.STATS["order_pairs"]                             # and then there is rest: nobody goes to and fro
    _rounds(w, rng, HOT, 80, REST)
    assert BX.STATS["order_pairs"] <= n + L_, w.bx.line()


def test_without_the_switch_they_stay_where_they_are(monkeypatch):
    """The defect: hot on a V100, for good."""
    monkeypatch.setenv(HO.ENV, "0")
    w, rng = Spare(monkeypatch), np.random.default_rng(5)
    T, _ = _rounds(w, rng, HOT, 160, REST)
    assert np.isin(T[:, HOT], (V1, V2)).all() and not BX.STATS.get("order_pairs")


def test_no_free_cpu_row_and_the_records_come_through_the_ring(monkeypatch):
    """MUTANT (a pair that waits is no event): rounds faster than the scan's 50 ms clock leave the last pairs where they are."""
    w, rng = Spare(monkeypatch, spare=0), np.random.default_rng(5)
    monkeypatch.setattr(BX.time, "monotonic", lambda: 1000.0)
    T, _ = _rounds(w, rng, HOT, 160, REST)
    assert np.isin(T[:, HOT], (H, P1, P2)).all() and BX.STATS["order_no_ram_row"] > 0, str((T[:, HOT].tolist(), w.bx.__dict__.get("_order_plans"), w.bx.line()))


def test_a_new_topic_out_of_ram_ends_in_the_order_of_the_cards(monkeypatch):
    """Both steps at once: a topic from RAM, some of it asked for more often than the rest. The bytes are looked at every round (World.check)."""
    w, rng = Spare(monkeypatch), np.random.default_rng(9)
    much, some = np.arange(24, 34), np.arange(34, 44)
    for _ in range(400):
        R = np.zeros((L_, E_))
        for l in range(L_):
            R[l, rng.choice(much, 9, replace=False)] = 1.0
            R[l, rng.choice(some, 3, replace=False)] = 1.0
        w.round(R)
    T = np.asarray(w.tables.tier_of)
    assert (T[:, much] != C).all() and (T[:, some] != C).mean() > 0.8, w.bx.line()
    assert np.isin(T[:, much], (H, P1, P2)).mean() >= 0.9, w.bx.line()
    assert BX.STATS["ram_promotes"] > 0


def test_nobody_from_a_v100_comes_into_a_lent_row_of_the_5090(monkeypatch):
    """Start 30. The 5090's third row is lent: who comes in goes home onto the row he left, and a V100 keeps no copy. MUTANT (no look at the row): a V100's expert is switched into it."""
    from flliper.srt import formhp_lend_rows as LR

    w, rng = Spare(monkeypatch), np.random.default_rng(5)
    lend = NS(lent_levels=lambda: 1, standby={}, is_lent_row=lambda l, r: int(r) >= 2, no_standby_tiers=())
    monkeypatch.setattr(LR, "installed", lambda: lend)
    monkeypatch.setattr(LR, "standby_rows", lambda: {})
    monkeypatch.setattr(LR, "lost_since", lambda *a: False)
    moves, launch = [], w.d._launch
    w.d._launch = lambda job: (moves.extend(job.moves), launch(job))[1]
    T, _ = _rounds(w, rng, HOT, 200, REST)
    into = [m for m in moves if m[4] == H and m[5] >= 2]
    assert into and not [m for m in into if m[2] in (V1, V2)] and [m for m in moves if m[2] in (V1, V2)]
    assert np.isin(T[:, HOT], (H, P1, P2)).all() and BX.STATS["order_lent_row"] > 0 and lend.no_standby_tiers == {V1, V2}, w.bx.line()


def test_the_lend_promises_nobody_from_a_v100_a_way_home():
    from flliper.srt import formhp_lend_rows as LR

    x = LR.LendRows.__new__(LR.LendRows)
    x.standby, x.unbacked, x.lent_row, x.no_standby_tiers = {}, {}, {}, frozenset({V1, V2})
    x.stats = {"fills": 0, "no_standby": 0, "standby_overwritten": 0}
    x.arena, x.is_lent_row = NS(mapped_rows=lambda l: 9), lambda l, r: r >= 5
    x.note_moves([(1, 345, V1, 16, H, 6), (1, 7, P1, 3, H, 7)])
    assert x.standby == {1: {7: (P1, 3)}} and x.unbacked[1] == {345: 6} and x.stats["no_standby"] == 1


def test_a_pair_has_to_lead_by_what_it_saves(monkeypatch):
    """Start 31: experts used nearly alike went to and fro without an end. MUTANT (the RAM's margin for the pairs)."""
    from flliper.srt import formhp_tier_cost as tc
    from flliper.srt.layers.moe import formhp_ram_share as RS

    slope = {H: 14.5, P1: None, V1: 69.8, V2: 67.1}
    monkeypatch.setattr(tc, "active", lambda: NS(measured_slope=lambda t: (slope[t], None, None, "")))
    monkeypatch.setitem(RS._HOST, "share", NS(costs=NS(cpu=NS(line=lambda: (111.0, 395.0)))))
    need = HO.leads(NS(_cost_key=lambda rec, t: t), 0.034)
    assert need(V1, H) == pytest.approx(0.034 * 395 / 55.3, rel=1e-3) and need(V1, P1) == pytest.approx(0.034 * 395 / 69.8, rel=1e-3) and need(V2, V1) == pytest.approx(0.34)
    monkeypatch.undo()
    w, rng = Spare(monkeypatch), np.random.default_rng(11)
    for _ in range(400):                                    # every expert of the cards is used in a third of the rounds, none more than another: nothing to order
        R = np.zeros((L_, E_))
        for l in range(L_):
            R[l, rng.choice(ON_CARDS, 7, replace=False)] = 1.0
        w.round(R)
    assert BX.STATS.get("order_pairs", 0) <= 6 * L_, w.bx.line()


def test_who_waits_in_ram_goes_first():
    """The pair stands back while an expert in RAM wants one of its two places."""
    T = np.array([[H, P1, V1, C]], np.uint8)
    p = HO.Pair(0, 2, V1, 1, P1, 0.5)
    sent = []
    bx = NS(drv=NS(seat_of_tier=SEAT), _p2p_ctx=lambda: None, _order_plans={0: p}, _demote_target=lambda l, e, t: {2: 7, 1: 8}[e], _pending=lambda k: False, flights=[],
            _spare_rows=lambda l, t, *a, **k: [3])
    rf = NS(run={}, ready=lambda l, t: {V1 + HO.UP: 2, P1 + HO.UP: 1}.get(t), used=lambda l, t: None, request=lambda *a, **k: False)
    launch = lambda g, tiers, cr: (sent.append((g.moves, dict(bx._copy_rows))), NS(rows=[(C, 0, 7), (C, 0, 8)], xchg=False))[1]   # noqa: E731
    kw = dict(codes=[H, P1, V1], us=[0, 1, 2], n_own=2, tiers=[H, P1, V1], held={}, launch=launch, cr=None, quiet=False)
    score = np.array([[0.9, 0.1, 0.6, 0.3]])
    run = lambda wanted, stats: HO.step(bx, rf, score, 0.034, T, np.zeros((1, 4), int), np.ones((1, 4), bool), open_=np.ones((1, 3), bool), wanted=np.array([wanted]), res={}, xl=set(),   # noqa: E731
                                        STATS=stats, **kw)
    st = {}
    assert run([False, True, False], st) == 0 and st == {"order_waits_for_ram": 1} and not sent
    assert run([False, False, False], st) == 1 and st["order_pairs"] == 1 and not bx._order_plans
    (moves, rows), = sent
    assert [tuple(m) for m in moves] == [(0, 2, 2, 0, 1, 3), (0, 1, 1, 0, 2, 3)] and rows == {(0, 2): 7, (0, 1): 8} and bx._copy_rows == {}


def test_the_pairs_go_down_the_cards():
    """5090 > 3080 > V100 x16 > V100 x4: the fastest place first, at twice the margin there; between the V100s too; an expert that may not move is nobody's partner."""
    T = np.array([[H, H, P1, P2, V1, V1, V2, V2, C]] * 5, np.uint8)
    codes, rank, v = [H, P1, P2, V1, V2], [0, 1, 1, 2, 3], {V1, V2}
    s = np.array([[.90, .50, .40, .30, .10, .60, .20, .05, .99],
                  [.90, .58, .40, .30, .10, .60, .20, .05, .99],
                  [.90, .80, .70, .75, .10, .60, .65, .05, .99],
                  [.90, .80, .70, .60, .50, .40, .30, .20, .99],
                  [.90, .50, .40, .30, .10, .60, .20, .05, .99]])
    mv = np.ones(T.shape, bool)
    mv[4, [0, 1, 5]] = False
    got = {p.layer: p[1:5] for p in HO.best(s, T, mv, codes, rank, v, lambda slow, fast: 0.068 if fast == H else 0.034)}
    assert got == {0: (5, V1, 1, H), 1: (5, V1, 3, P2), 2: (6, V2, 4, V1), 4: (6, V2, 4, V1)}


def test_two_v100s_on_equal_links_are_one_rank():
    """27.12.2026 14:12: both V100s of the rig on sixteen lanes, 13.3 and 13.1 GB/s. Neither is the faster one: no pair between them, and an expert of either goes up as before. A slower one stays the
    last (3.3 GB/s until then); without rates the order they are named in."""
    ex = lambda **k: NS(peer_link_gbs=k["link"])                                                # noqa: E731
    assert HO.v100_ranks(ex(link={P1: 20.4, V1: 13.31, V2: 13.05}), [V1, V2]) == {V1: 0, V2: 0}
    assert HO.v100_ranks(ex(link={V1: 13.31, V2: 3.29}), [V1, V2]) == {V1: 0, V2: 1}
    assert HO.v100_ranks(ex(link={V1: 3.29, V2: 13.31}), [V1, V2]) == {V1: 1, V2: 0}
    assert HO.v100_ranks(ex(link={V1: 13.31}), [V1, V2]) == HO.v100_ranks(None, [V1, V2]) == {V1: 0, V2: 1}
    T = np.array([[H, P1, P2, V1, V1, V2, V2]] * 2, np.uint8)
    s = np.array([[.90, .80, .70, .10, .20, .60, .50], [.90, .30, .70, .10, .20, .60, .50]])
    need = lambda slow, fast: 0.034                                                             # noqa: E731
    pairs = lambda rank: {p.layer: p[1:5] for p in HO.best(s, T, np.ones(T.shape, bool), [H, P1, P2, V1, V2], rank, {V1, V2}, need)}    # noqa: E731
    assert pairs([0, 1, 1, 2, 2]) == {1: (5, V2, 1, P1)}                                        # layer 0: only V1 and V2 differ
    assert pairs([0, 1, 1, 2, 3]) == {0: (5, V2, 3, V1), 1: (5, V2, 1, P1)}
