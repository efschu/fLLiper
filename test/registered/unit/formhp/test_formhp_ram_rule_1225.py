# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225: who changes places between the host's RAM and the cards (formhp_ram_rule, formhp_bufswap_exec._ram_exchange), the V100s among them.

The world below is the real executor (BufSwapHost), the real refill, lane board, counters and the cascade's own spare / flip rules over five stand-in cards; every row of every card and of the RAM
carries the name of the expert whose bytes lie in it, and :meth:`World.check` reads all of them."""

from __future__ import annotations

import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_construct as FC
from flliper.srt import formhp_expert_format as EF
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_promo as PM
from flliper.srt.layers.moe import formhp_ram_refill as RF
from flliper.srt.layers.moe import formhp_ram_rule as RR
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.srt.layers.moe.formhp_swaps import TierTables
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

H, P1, P2, C, V1, V2 = 0, 1, 2, 3, 4, 5
CARDS = (H, P1, P2, V1, V2)
SEAT = {P1: 0, P2: 1, V1: 2, V2: 3}
GU, DN = 32, 32
NAMES = (RR.RULE_ENV, RR.MARGIN_ENV, RR.XCHG_V100_ENV, RF.COPY_THREAD_ENV, "FLLIPER_FORMHP_RAM_LOOKS", "FLLIPER_FORMHP_PROMO_NATIVE")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for n in NAMES:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv(PM.TRACE_ENV, "0")
    monkeypatch.setattr(CF, "saturating_model", lambda: True)              # (this model's rule: its plan profile says so)
    monkeypatch.setenv(PM.RULE_ENV, "looks")                               # (and its row in formhp_model_switches)
    before = dict(BX.STATS)
    for k, v in before.items():
        BX.STATS[k] = 0.0 if isinstance(v, float) else (0 if isinstance(v, int) else v)
    BX.STATS.pop("ram_promotes_v100", None)
    yield
    BX.STATS.clear()
    BX.STATS.update(before)


def name_of(l, e):
    return np.int32(l * 1000 + e + 1)


class World:
    """``K[l][card]`` places a layer and card, one buffer row behind them (the V100s: ``v100_rows``), the other experts in RAM, one row each and none free."""

    def __init__(self, mp, K, E, heat, *, v100_rows=True, top_k=4):
        self.K = K = np.asarray(K, np.int64)
        L, self.L, self.E = K.shape[0], K.shape[0], int(E)
        T, S, R = np.full((L, E), C, np.uint8), np.full((L, E), -1, np.int16), np.full((L, E), -1, np.int32)
        for l in range(L):
            o, p = np.argsort(-heat[l], kind="stable"), 0
            for u, t in enumerate(CARDS):
                ids = o[p:p + K[l, u]]
                p += K[l, u]
                T[l, ids], S[l, ids] = t, np.arange(ids.size)
            ram = np.flatnonzero(T[l] == C)
            R[l, ram] = np.arange(ram.size)
        self.tables = TierTables(T, S, R)
        rows = int((T == C).sum(axis=1).max())
        self.flat = torch.zeros(L * rows * (GU + DN), dtype=torch.uint8)
        offs, cpu = np.full((L, rows, 2), -1, np.int64), {}
        for l in range(L):
            cpu[l] = []
            for r in range(int((T[l] == C).sum())):
                a = (l * rows + r) * (GU + DN)
                offs[l, r] = (a, a + GU)
                cpu[l].append(NS(gu=self.flat[a:a + GU], down=self.flat[a + GU:a + GU + DN], sg=1.0, su=1.0, sd=1.0))
            for e in np.flatnonzero(T[l] == C):
                self._put(cpu[l][R[l, e]].gu, l, e)
        base = int(self.flat.data_ptr())
        mp.setitem(PC.SHARE, "share", NS(flat=self.flat, offs=offs, base_ptr=lambda: base, pinned=True))
        mp.setattr(EF, "current", lambda: NS(ops=NS(cpu_row_fields=lambda layer: {"w13": ("gu", 0, GU), "w2": ("down", 0, DN)})))
        self.caps = {(l, t): int(K[l, u]) + int(K[l, u] > 0 and (t not in (V1, V2) or v100_rows)) for l in range(L) for u, t in enumerate(CARDS)}
        self.host = {l: NS(w13=torch.zeros(self.caps[(l, H)], GU, dtype=torch.uint8), w2=torch.zeros(self.caps[(l, H)], DN, dtype=torch.uint8)) for l in range(L)}
        self.cards = {(l, t): np.zeros(self.caps[(l, t)], np.int32) for l in range(L) for t in CARDS if t != H}
        for l in range(L):
            for e in range(E):
                if T[l, e] == H:
                    self._put(self.host[l].w13[int(S[l, e])], l, e)
                elif T[l, e] != C:
                    self.cards[(l, int(T[l, e]))][S[l, e]] = name_of(l, e)
        self.taken = []                                    # (card, layer, row) of every load a partner took
        d = self.d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
        ex = self.ex = NS(tables=self.tables, heat=heat.copy(), L=L, E=int(E), tuner=NS(top_k=top_k), peer_link_gbs={P1: 20.0, P2: 20.0, V1: 11.0, V2: 3.2})
        d.executor, d.settings, d.mailbox = ex, NS(hysteresis=0.25, min_gain=4.0, z=3.0, ring_slots=0), NS(slots=64)
        d.store = NS(cpu=cpu, host=NS(blocks=self.host), _row_seq_open=lambda keys: None, write_cpu_finish=lambda l, r, st: None)
        d.holder, d._caps, d.slot_bound = {}, self.caps, lambda l: int(self.caps[(int(l), H)])
        d.seat_of_tier, d.skips, d.hold, d.hold_why, d.job, d.state, d.disabled, d.next_job, d.ticks = dict(SEAT), {}, False, "", None, d.IDLE, None, 1, 0
        d.control = NS(late_expert_open=lambda s, l, e: False)
        d._events_ok, d._note_record, d._commit_fence = (lambda: False), (lambda: None), (lambda: None)
        d._launch = lambda job: (setattr(d, "job", job), setattr(d, "state", d.COMMITTING))
        d._cap = lambda l, t: int(self.caps[(int(l), int(t))])
        d.external_seats = frozenset((2, 3))
        d.v100_buffer_rows = (V1, V2) if v100_rows else ()
        chain = NS(t3080=(P1, P2), v100=())                # the 422B's: no wired room, the V100s in no chain
        mp.setattr(SC.CascadeSwapDriver, "lend_chain", lambda self, drv_order=True: chain)
        mp.setattr(SC.CascadeSwapDriver, "central_chain", lambda self: chain)
        self.board = LN.LaneBoard(np.zeros(LN.bytes_needed(4, 32) // 8, np.int64), 4, 32, create=True)
        ring = self.ring = torch.zeros(L * E * 16, dtype=torch.uint8)
        for l in range(L):
            for e in range(E):
                self._put(ring[(l * E + e) * 16:], l, e)
        store = NS(lease=lambda ks: [((int(l) * E + int(e)) * 16, 16) for l, e in ks], hold=lambda *a: None)
        self.bx = d._bufswap = BX.BufSwapHost(d, self.board, {LN.RING_MARLIN: store, LN.RING_ONECAT: None}, v100_tiers=None,
                                              host_land=lambda l, e, r: self._put(self.host[int(l)].w13[int(r)], l, e), v100_ring=LN.RING_MARLIN)
        self.bx.probe_rows = 0
        self.bx.__dict__["_ram_rf"] = RF.RamRefill(d, read=lambda l, e, row: self._put(row.gu, l, e), out=RF.CardOut(d))
        src = {LN.RING_RAM_IN: self.flat, LN.RING_RAM_OUT: self.flat, LN.RING_MARLIN: ring}
        self.peers = [LN.SeatLoader(self.board, s, src, lambda l, e, r, b, rid, _t=t: self._card(_t, l, r, b, rid)) for t, s in SEAT.items()]

    @staticmethod
    def _put(t, l, e):
        t.numpy()[:4].view(np.int32)[0] = name_of(int(l), int(e))

    def _card(self, tier, l, r, b, rid):
        a = self.cards[(int(l), tier)]
        if int(rid) == LN.RING_RAM_OUT:
            b.numpy()[:4].view(np.int32)[0] = a[int(r)]
        else:
            self.taken.append((tier, int(l), int(r)))
            a[int(r)] = b.numpy()[:4].view(np.int32)[0]       # (a row beyond the arena raises, as the card's library does)

    def round(self, R):
        """One decode round: the boundary (a switch goes out or is taken over), the cards' lanes, the round's lookups, the scan behind the launch."""
        d = self.d
        d._replay_tick = True
        if d.job is not None:
            SC.CascadeSwapDriver._bufswap_inflight_tick(d)
            job, T, S, C_ = d.job, self.tables.tier_of, self.tables.slot_of, self.tables.cpu_row
            for l, e, t, s, r in np.asarray(job.ring_cells, np.int64).tolist():
                T[l][e], S[l][e], C_[l][e] = t, s, r
            for own in (False, True):                      # _commit_flip_after's claims: who left a RAM row, then who came
                for l, e, st, sa, dt, da in job.moves:
                    row = int(da) if own and int(dt) == C else int(sa) if not own and int(st) == C else -1
                    if row >= 0:
                        d.holder.setdefault(int(l), {})[row] = int(e)
            d.job, d.state = None, d.IDLE
        else:
            SC.CascadeSwapDriver._advance(d)
        d._replay_tick = False
        PM.feed(self.ex, np.asarray(R, np.float64), self.L, self.E, None)
        self.bx.after_launch()
        for p in self.peers:
            p.poll()
        self.check()

    def check(self):
        T, S, R = (np.asarray(x) for x in (self.tables.tier_of, self.tables.slot_of, self.tables.cpu_row))
        for l in range(self.L):
            for e in range(self.E):
                t = int(T[l, e])
                got = self.d.store.cpu[l][R[l, e]].gu if t == C else self.host[l].w13[int(S[l, e])] if t == H else None
                got = self.cards[(l, t)][S[l, e]] if got is None else got.numpy()[:4].view(np.int32)[0]
                assert got == name_of(l, e), f"layer {l} expert {e} on tier {t}: the row holds {got}"
        assert not BX.STATS.get("failed_groups"), self.bx.line()


L_, E_ = 3, 48
KS = [[2, 5, 5, 4, 4]] * L_


def _world(mp, **kw):
    return World(mp, KS, E_, np.tile(np.arange(E_, 0, -1, dtype=np.float64), (L_, 1)), **kw)


def _lookups(rng, hot):
    R = np.zeros((L_, E_))
    for l in range(L_):
        R[l, rng.choice(hot, 8, replace=False)] = 1.0
        R[l, rng.integers(0, E_, 2)] += 1.0
    return R


def _topic(w, rng, hot, rounds):
    for _ in range(rounds):
        w.round(_lookups(rng, hot))
    return np.asarray(w.tables.tier_of)


# ------------------------------------------------------------------------------------------------------------------------------------- the V100s
@pytest.mark.parametrize("rule", ["mix", "looks"])
def test_the_v100s_take_the_experts_of_a_new_topic_and_give_their_cold_ones_to_the_ram(monkeypatch, rule):
    monkeypatch.setenv(RR.RULE_ENV, rule)
    w, rng = _world(monkeypatch), np.random.default_rng(1)
    T0 = np.asarray(w.tables.tier_of).copy()
    hot = np.arange(24, 44)                                  # at the boot every one of them lies in RAM
    assert (T0[:, hot] == C).all() and set(np.unique(T0[:, 12:20])) == {V1, V2}
    T = _topic(w, rng, hot, 160)
    on_v = np.isin(T, (V1, V2))
    assert on_v[:, hot].sum() >= 0.8 * on_v.sum(), (rule, w.bx.line())
    assert (T[:, hot] == C).mean() < 0.15 and BX.STATS["ram_promotes_v100"] >= 6 * L_
    for u, t in enumerate(CARDS):                            # a card has its experts, or one more while the next one is on its way
        n = (T == t).sum(axis=1)
        assert ((n >= w.K[:, u]) & (n <= w.K[:, u] + 1)).all()
    assert {t for t, _l, _r in w.taken} == {P1, P2, V1, V2} and BX.STATS["ram_rule"] == rule
    r = w.ex._ram_recent                                     # the exchange asked for the ranks: every 16th round says how many places a layer needs (test_formhp_slot_use_1225)
    assert r.asked and r.looked.tolist() == [159 // RR.USE_EVERY] * L_ and (r.use.sum(axis=1) >= 6 * r.looked).all()


def test_the_v100s_of_the_ram_exchange_are_named_and_nobody_else_moves_their_experts(monkeypatch, caplog):
    """They stand in no chain: the exchange between the cards ranks what is on none of its cards with the experts in RAM. MUTANTS (one of the two lines that take them out of its sight gone; the
    boundary asks the scan's array alone): it would take one for an expert in RAM; a finished copy of theirs waits for the next scan."""
    w, rng = _world(monkeypatch), np.random.default_rng(2)
    line = BX.cards_line(w.d)
    assert line.startswith("FORMHP-XCHG-CARDS OK 3 cards exchange: tier0[") and "left out" not in line
    assert f" | place against place with the cards before them, and with the host's RAM: tier{V1}[seat2 experts=12 free=3 fewest=1] > tier{V2}[seat3 experts=12 free=3 fewest=1]" in line
    monkeypatch.setenv("FLLIPER_FORMHP_HEAT_ORDER", "0")      # with the RAM alone: what grows hot there stays there -- said as loud as a card nobody names
    line = BX.cards_line(w.d)
    assert line.startswith(f"FORMHP-XCHG-CARDS MISSING tier{V1}[seat2 experts=12] tier{V2}[seat3 experts=12]") and "RAM ALONE: tier" in line
    monkeypatch.delenv("FLLIPER_FORMHP_HEAT_ORDER")
    seen, at_once, pick, ready = [], set(), PM.pick, BX.BufSwapHost._ram_demote_ready

    def boundary(self):
        had = {id(f) for f in self.flights}
        n = ready(self)
        at_once.update(int(f.moves[0][2]) for f in self.flights if id(f) not in had)
        return n

    monkeypatch.setattr(PM, "pick", lambda c, T, movable, *a, **k: (seen.append(int((np.asarray(movable) & np.isin(T, (V1, V2))).sum())), pick(c, T, movable, *a, **k))[1])
    monkeypatch.setattr(BX.BufSwapHost, "_ram_demote_ready", boundary)
    with caplog.at_level("INFO"):
        for i in range(120):
            w.round(_lookups(rng, np.arange(24, 44)))
            assert w.bx._ram_own is None or not (w.bx._ram_own & w.bx._ram_movable).any()
    assert seen and not any(seen) and {V1, V2} <= at_once and BX.STATS["ram_promotes_v100"] >= 3 * L_
    assert "MISSING" not in caplog.text and not BX.STATS.get("xchg_left_out")
    monkeypatch.setenv(RR.XCHG_V100_ENV, "0")                 # turned in the running server: a rule keeps them out, by name
    line = BX.cards_line(w.d)
    assert " OK 3 cards exchange" in line and f"left out: tier{V1}[seat2 {RR.XCHG_V100_ENV}=0] tier{V2}[seat3 {RR.XCHG_V100_ENV}=0]" in line and "alone" not in line
    T0 = _topic(w, rng, np.arange(24, 44), 10).copy()         # (what was on its way lands)
    v = np.isin(T0, (V1, V2))
    with caplog.at_level("INFO"):
        T = _topic(w, rng, np.arange(0, 20), 40)
    assert np.array_equal(np.isin(T, (V1, V2)), v) and np.array_equal(T[v], T0[v])
    assert "MISSING" not in caplog.text and not BX.STATS.get("xchg_left_out")


def test_a_v100_whose_arena_has_no_buffer_row_is_never_asked(monkeypatch):
    """The host counted a row the arena did not have. Without the row of the plan the card keeps its experts and nothing is posted to it."""
    w, rng = _world(monkeypatch, v100_rows=False), np.random.default_rng(1)
    T0 = np.asarray(w.tables.tier_of).copy()
    T = _topic(w, rng, np.arange(24, 44), 80)
    v = np.isin(T0, (V1, V2))
    assert np.array_equal(np.isin(T, (V1, V2)), v) and np.array_equal(T[v], T0[v]) and {t for t, _l, _r in w.taken} == {P1, P2}
    assert BX.STATS["ram_promotes"] > 0 and w.d.xchg_v100_tiers() == ()


def test_the_v100s_are_switched_at_run_time(monkeypatch):
    w, rng = _world(monkeypatch), np.random.default_rng(2)
    monkeypatch.setenv(RR.XCHG_V100_ENV, "0")
    T1 = _topic(w, rng, np.arange(24, 44), 60).copy()
    v = np.isin(T1, (V1, V2))
    assert BX.STATS.get("ram_promotes_v100", 0) == 0 and v[:, 12:20].all()
    monkeypatch.setenv(RR.XCHG_V100_ENV, "1")
    _topic(w, rng, np.arange(24, 44), 60)
    n = BX.STATS["ram_promotes_v100"]
    assert n > 0
    monkeypatch.setenv(RR.XCHG_V100_ENV, "0")
    _topic(w, rng, np.arange(24, 44), 6)                    # what was under way arrives
    before = np.isin(np.asarray(w.tables.tier_of), (V1, V2)).copy()
    _topic(w, rng, np.arange(4, 24), 40)
    assert BX.STATS["ram_promotes_v100"] <= n + 2 * L_ and (np.isin(np.asarray(w.tables.tier_of), (V1, V2)) & ~before).sum() == 0


def test_the_faster_v100_is_served_first_and_a_static_one_not_at_all(monkeypatch):
    w = _world(monkeypatch)
    assert w.d.xchg_v100_tiers() == (V1, V2)
    w.ex.peer_link_gbs = {V1: 1.0, V2: 9.0}
    assert w.d.xchg_v100_tiers() == (V2, V1)
    monkeypatch.setattr(SC, "static_partner_tiers", lambda obj: frozenset({V2}))
    assert w.d.xchg_v100_tiers() == (V1,)
    tiers, us = w.bx._ram_cards([0, 1, 2], [H, P1, P2])
    assert tiers == [H, P1, P2, V1] and us == [0, 1, 2, 3]
    assert w.bx._ram_cards([1, 0], [P1, P2, V1]) == ([P1, P2, V1], [1, 0])      # a wired room has it already: once, in the scan's own order
    w.bx.v100_ring = LN.RING_ONECAT
    assert w.bx._ram_cards([0, 1, 2], [H, P1, P2]) == ([H, P1, P2], [0, 1, 2])  # a V100 that cannot load the host's records


def test_a_v100s_exchange_does_not_hold_the_layer_against_the_other_cards(monkeypatch):
    w = _world(monkeypatch)
    f = w.bx._launch_demote(0, 1, V1, 2, 3)
    g = w.bx._launch_demote(0, 1, P1, 2, 3)
    assert f.own and not g.own and f.xchg and g.xchg
    w.bx.flights = [f]
    seen = []
    monkeypatch.setattr(BX.BufSwapHost, "_ram_exchange", lambda self, *a, **k: (seen.append(set(a[9])), 0)[1])
    w.ex.heat += 1.0
    w.bx.exchange_now()
    w.bx.flights = [g]
    w.ex.heat += 1.0
    w.bx.exchange_now()
    assert seen == [set(), {0}]


def test_a_row_the_late_v100_has_not_given_up_yet_is_not_loaded():
    """The x4 V100 is a LATE seat: the next switch goes out before it has taken over the last one. It refuses a load into a row it still routes to, and one refusal would send all its loads over the
    record ring until the end of the boot. MUTANT (one set of rows, as for the cards whose ack every switch waits for): the second switch makes the host forget the first one's row."""
    from flliper.srt.layers.moe import formhp_control as CT

    c, acks = CT.HostControl.__new__(CT.HostControl), {s: 0 for s in range(4)}
    c.ex, c.layout = NS(_try_read_u32=lambda off, budget: acks[off]), NS(ack_flag=lambda s: s, n_peers=4)
    c.lazy_seats, c.counter_base, c.n_sent = frozenset({SEAT[V2]}), 0, 0
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d.seat_of_tier, d.control = dict(SEAT), c

    def switch(*moves):
        c.n_sent += 1
        c._note_late_cells(np.asarray([(l, e, dt, -1, da) for l, e, _st, _sa, dt, da in moves], np.int32))
        d._note_vacated(NS(moves=list(moves)))

    switch((0, 5, V2, 3, C, 9), (0, 6, V1, 2, C, 8), (0, 11, C, 4, V2, 6))
    assert d.vacated_unsettled(V2, 0, 3) and d.vacated_unsettled(V1, 0, 2) and not d.vacated_unsettled(V2, 0, 6)
    acks.update({0: 1, 1: 1, 2: 1})                          # what a switch waits for
    switch((1, 7, V2, 4, C, 2))
    assert d.vacated_unsettled(V2, 0, 3) and d.vacated_unsettled(V2, 1, 4) and not d.vacated_unsettled(V1, 0, 2)
    acks.update({0: 2, 1: 2, 2: 2, 3: 1})
    assert not d.vacated_unsettled(V2, 0, 3) and d.vacated_unsettled(V2, 1, 4)
    acks[3] = None                                           # a word that could not be read in time is no ack
    assert d.vacated_unsettled(V2, 1, 4)
    acks[3] = 2
    assert not d.vacated_unsettled(V2, 1, 4) and not d._vacated_late and not d.vacated_unsettled(V2, 1, 4)


# ------------------------------------------------------------------------------------------------------------------------------------- the plan's rows, on both sides
def _plan(rows, cap=4, head=0, mp=None, swaps=True):
    from flliper.srt.layers.moe import formhp_onecat_tier as OT

    mp.setattr(OT, "member_swaps_for", lambda d, env=None: swaps)
    mp.setattr(FC, "peer_headroom_for", lambda boot, cards, seats=None: ({2: head}, {V1: [head] * 3}, ""))
    mp.setattr(FC, "_peer_cards", lambda n: [None] * n)
    return NS(arena_rows={V1: rows} if rows else {}, inputs=NS(model_dir="/m", budgets_mib=(1, 2, 3, 4)), tables=NS(cap=lambda t, l: cap))


def test_host_and_card_read_the_same_rows_out_of_the_plan(monkeypatch):
    assert FC.v100_buffer_rows(_plan([5, 5, 4], mp=monkeypatch), V1) == [1, 1, 0]
    assert FC.v100_buffer_rows(_plan([4, 4, 4], mp=monkeypatch), V1) is None      # none bought
    assert FC.v100_buffer_rows(_plan(None, mp=monkeypatch), V1) is None           # a plan without buffer rows (Qwen's cards with free homes)
    assert FC.v100_buffer_rows(_plan([5, 5, 5], head=1, mp=monkeypatch), V1) is None   # born with free homes: the room books them
    assert FC.v100_buffer_rows(_plan([5, 5, 5], swaps=False, mp=monkeypatch), V1) is None
    monkeypatch.setenv(RR.XCHG_V100_ENV, "0")
    assert FC.v100_buffer_rows(_plan([5, 5, 5], mp=monkeypatch), V1) is None


def test_the_host_books_a_v100s_row_only_where_the_card_builds_it(monkeypatch):
    boot = _plan([5, 5, 4], mp=monkeypatch)
    boot.arena_rows = {H: [9, 9, 9], P1: [5, 5, 5], V1: [5, 5, 4], V2: [4, 4, 4]}
    monkeypatch.setattr(FC, "sm70_tiers", lambda cards: frozenset({V1, V2}))

    def driver():
        d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
        d.seat_of_tier, d._caps, d.executor = dict(SEAT), {(l, t): 4 for l in range(3) for t in SEAT}, NS(peer_link_gbs={})
        monkeypatch.setattr(SC, "static_partner_tiers", lambda obj: frozenset())
        FC._book_buffer_rows(d, boot, ())
        return d

    d = driver()
    assert [d._caps[(l, P1)] for l in range(3)] == [5, 5, 5] and [d._caps[(l, P2)] for l in range(3)] == [4, 4, 4]
    assert [d._caps[(l, V1)] for l in range(3)] == [5, 5, 4] and [d._caps[(l, V2)] for l in range(3)] == [4, 4, 4]      # (V2: the plan bought it none)
    assert d.v100_buffer_rows == (V1,) == d.xchg_v100_tiers()
    monkeypatch.setenv(RR.XCHG_V100_ENV, "0")               # at the boot: neither side
    d = driver()
    assert [d._caps[(l, V1)] for l in range(3)] == [4, 4, 4] and [d._caps[(l, P1)] for l in range(3)] == [5, 5, 5] and d.xchg_v100_tiers() == ()


def test_the_card_builds_the_rows_the_plan_bought(monkeypatch, caplog):
    import test_formhp_z2b_member_room_1116 as Z

    monkeypatch.setenv("FLLIPER_FORMHP_V100_SPARE_SLOTS", "0")                    # the 422B's start command
    boot = Z._boot()
    n = [int(boot.tables.cap(Z.T_V100B, l)) for l in range(len(Z.C_V100B))]
    boot.arena_rows = {Z.T_V100B: [x + 1 for x in n]}
    monkeypatch.setattr(Z, "_boot", lambda *a, **k: boot)
    kw, msgs = Z._finish(monkeypatch, caplog, rank=4, role="peer4")
    assert kw["spare"] == {l: 1 for l in range(len(n))} and any("FORMHP-V100-BUFFER-ROWS rank=4" in m for m in msgs)
    caplog.clear()
    monkeypatch.setenv(RR.XCHG_V100_ENV, "0")
    kw, msgs = Z._finish(monkeypatch, caplog, rank=4, role="peer4")
    assert kw["spare"] == 0 and not any("BUFFER-ROWS" in m for m in msgs)


def test_an_expert_goes_from_the_ram_into_the_real_librarys_free_row_and_back(monkeypatch, tmp_path):
    """The V100's own EXL3 library (on its kernels' host simulation) with the one row more: RAM -> the free row -> published and computed; then the row's bytes back into the RAM, byte for byte."""
    import test_formhp_v100_experts_exl3_1121 as X3
    from flliper.srt.expfmt.kernel_impl import exl3_arena as XA
    from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW
    from flliper.srt.layers.moe import formhp_bufswap_peer as BP
    from flliper.srt.layers.moe import formhp_v100_experts as X

    raw = X3._ckpt(str(tmp_path))
    lib = X.make_experts(str(tmp_path), {0: [4, 1, 3], 1: [0, 5]}, X3.CPU, spare={0: 1, 1: 1}, decode_ladder=[1, 2], log=X3.QUIET)
    assert lib.cap == {0: 4, 1: 3}
    ing = RAW.V100RawIngest(lib, log=None)
    like = lib.read_slot(0, 0)
    lay, at = {}, {"gu": 0, "down": 0}
    for f in XA.FIELDS:
        part, nb = ("down" if f in ("w2", "su2", "sv2") else "gu"), int(like[f].numel() * like[f].element_size())
        lay[f] = (part, at[part], nb)
        at[part] += nb
    monkeypatch.setattr(EF, "current", lambda: NS(ops=NS(cpu_row_fields=lambda layer: lay)))
    size = at["gu"] + at["down"]
    flat = torch.zeros(2 * size, dtype=torch.uint8)
    offs = np.array([[[0, at["gu"]], [size, size + at["gu"]]]], np.int64)
    share = NS(flat=flat, offs=offs, base_ptr=lambda: int(flat.data_ptr()), pinned=True)
    monkeypatch.setitem(PC.SHARE, "share", share)
    rows = [NS(gu=flat[r * size: r * size + at["gu"]], down=flat[r * size + at["gu"]: (r + 1) * size]) for r in range(2)]
    want = RAW.checkpoint_payload(lib.selection, str(tmp_path), 0, 2, codec=ing.codec)
    rec = ing.codec.record_from_payload(0, want)
    for f, (part, a, nb) in lay.items():
        getattr(rows[0], part)[a:a + nb].copy_(rec[f].contiguous().reshape(-1).view(torch.uint8))
    board = LN.LaneBoard(np.zeros(LN.bytes_needed(1, 8) // 8, np.int64), 1, 8, create=True)
    ld = BP.V100PayloadLoader(ing, board, 0, torch.zeros(8, dtype=torch.uint8), data=None)
    drv = NS(seat_of_tier={V1: 0}, _bufswap=NS(board=board), _row_backed=lambda l, r: True, store=NS(cpu={0: rows}))
    _k, seat, seq = RF.CardIn(drv).land(0, 2, V1, 0, 3)
    ld.at_round(), ld.at_round()
    assert board.status(seat, seq)[0] == LN.DONE and ing.local_of(0, 2) == 3
    ing.publish(0, 2)
    h, ids, w_ = X3._inputs(2, 5)
    got = lib.decode_into(lib.work_for(2), 0, h, ids, w_).clone()
    ref = X3._ref(lib, raw, 0, h, ids, w_)
    assert float((got.double() - ref).norm() / ref.norm()) < 3e-3 and 2 in lib.experts[0]
    out = RF.CardOut(drv)(0, 2, V1, 3, 1, rows[1])
    ld.at_round(), ld.at_round()
    assert out.done() and out.exception() is None and torch.equal(rows[1].gu, rows[0].gu) and torch.equal(rows[1].down, rows[0].down)


# ------------------------------------------------------------------------------------------------------------------------------------- the verdict
def _case(rng, L=7, E=40):
    T = rng.choice([H, P1, P2, C, C, C, V1, V2], size=(L, E)).astype(np.uint8)
    T[0][T[0] == V1] = C                                      # a card without an expert there
    T[1][T[1] == C] = P1                                      # nobody in RAM
    looks = rng.integers(0, 6, size=(L, E)).astype(np.float64)  # many ties
    return T, looks, looks + 0.4 * rng.integers(0, 3, size=(L, E)) / 3.0, rng.random((L, E)) < 0.8, rng.random((L, 5)) < 0.7


def _before(looks, heat, T, movable, open_, codes, m):
    """The loop of before (formhp_bufswap_exec 5aa887e758, _ram_exchange): the cards of a layer one after the other, each its hottest RAM expert against its coldest."""
    out, movable = {}, movable.copy()
    for l in range(T.shape[0]):
        for i, tr in enumerate(codes):
            on_u, on_c = movable[l] & (T[l] == tr), movable[l] & (T[l] == C)
            if not on_u.any() or not open_[l, i] or not on_c.any():
                continue
            hot, cold = int(np.where(on_c, heat[l], -np.inf).argmax()), int(np.where(on_u, heat[l], np.inf).argmin())
            if float(looks[l, hot]) < float(looks[l, cold]) + m:
                continue
            out[(l, i)] = (hot, cold)
            movable[l, hot] = False
    return out


def test_the_verdict_is_the_old_loops_in_one_call(monkeypatch):
    lib = PM._native_lib(wait=True)
    rng, codes, n = np.random.default_rng(5), (H, P1, P2, V1, V2), 0
    for k in range(60):
        T, looks, rank, movable, open_ = _case(rng)
        want = _before(looks, rank, T, movable, open_, codes, 2.0)
        a = RR.verdict_numpy(rank, looks, T, movable, codes, open_, 2.0)
        b = RR.verdict(rank, looks, T, movable, codes, open_, 2.0)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
        got = {(l, i): (int(a[0][l, i]), int(a[1][l, i])) for l, i in zip(*np.nonzero(a[0] >= 0))}
        assert got == want
        n += len(got)
        for i, t in enumerate(codes):                         # the coldest is named for closed cards, too: whoever is full makes room with him
            on = movable & (T == t)
            assert np.array_equal(a[1][:, i] >= 0, on.any(axis=1))
    assert n > 200
    if lib is None:
        pytest.skip("no compiler here: the numpy form alone was asked")
    seen = []
    monkeypatch.setattr(RR, "verdict_numpy", lambda *a: seen.append(1))
    RR.verdict(rank, looks, T, movable, codes, open_, 2.0)
    assert not seen, "the native form did not answer"


def test_the_long_heats_own_threshold_still_decides_where_nothing_is_counted(monkeypatch):
    w = _world(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_RAM_LOOKS", "0")
    w.ex.heat[0, 40] = 900.0
    for _ in range(12):
        w.ex.heat += 1e-6
        w.round(np.zeros((L_, E_)))
    assert int(w.tables.tier_of[0][40]) != C and BX.STATS["ram_rule"] == "heat"
    w.ex.heat[0, 41] = w.ex.heat[0][np.asarray(w.tables.tier_of)[0] != C].min() + 3.0      # above the coldest, below the threshold (min_gain 4)
    for _ in range(12):
        w.ex.heat += 1e-6
        w.round(np.zeros((L_, E_)))
    assert int(w.tables.tier_of[0][41]) == C


# ------------------------------------------------------------------------------------------------------------------------------------- the rank
def test_the_two_averages_are_the_share_of_the_rounds():
    r = RR.Recent(1, 4)
    for i in range(400):
        r.observe(np.array([[3.0, float(i % 2), 0.0, float(i >= 390)]]), 4.0)
    s = r.score()[0]
    assert s[0] == pytest.approx(1.0) and s[1] == pytest.approx(0.5, abs=0.02) and s[2] == 0.0
    assert 0.1 < s[3] < 0.25                                  # ten rounds of a new topic: far above the margin, far below a resident of every round
    one = RR.Recent(1, 4)
    one.observe(np.array([[1.0, 0.0, 0.0, 0.0]]), 4.0)
    assert one.score()[0, 0] == pytest.approx(1.0)            # the first round behind a boot counts as what it is, not as 1 of 256
    a, b = RR.Recent(1, 2), RR.Recent(1, 2)
    a.observe(np.array([[2.0, 9.0]]), 16.0, windows=4)        # a take of four rounds: used in two of them, in all of them
    b._mix(np.array([[0.5, 1.0]]), 16.0)
    assert np.array_equal(a.score(), b.score())


def test_the_rule_and_its_margin_are_read_at_every_scan(monkeypatch):
    w, rng = _world(monkeypatch), np.random.default_rng(3)
    _topic(w, rng, np.arange(24, 44), 3)
    looks = w.bx._ram_looks((L_, E_))
    get = lambda: RR.rank(w.ex, looks, w.ex.heat, BX.RAM_MARGIN_LOOKS)
    assert get().name == "mix" and get().margin == RR.MARGIN and get().score is get().test or get().name == "mix"
    monkeypatch.setenv(RR.MARGIN_ENV, "0.2")
    assert get().margin == 0.2
    monkeypatch.setenv(RR.MARGIN_ENV, "quatsch")
    assert get().margin == RR.MARGIN
    monkeypatch.setenv(RR.RULE_ENV, "looks")
    r = get()
    assert (r.name, r.margin) == ("looks", BX.RAM_MARGIN_LOOKS) and np.array_equal(r.test, looks) and (r.score >= looks).all() and (r.score < looks + 0.5).all()
    assert RR.rank(NS(), None, w.ex.heat, 2.0) is None        # nothing counted yet: the caller's long heat


def test_a_prompt_ranks_its_experts_before_the_answer(monkeypatch):
    w, rng = _world(monkeypatch), np.random.default_rng(4)
    _topic(w, rng, np.arange(0, 20), 40)
    row = np.zeros(E_)
    row[30:34] = 1000.0                                       # 1 000 tokens, top 4: always the same four
    for l in range(L_):
        PM.note_prompt(w.ex, l, row)
    before = w.ex._ram_recent.score().copy()
    w.bx._ram_looks((L_, E_))                                 # what a scan between two chunks does first
    s = w.ex._ram_recent.score()
    assert (s[:, 30:34] > before[:, 30:34] + 0.2).all() and (s[:, :20] <= before[:, :20]).all() and "_prompt_hist" not in w.ex.__dict__


def test_a_model_without_experts_in_ram_keeps_no_averages(monkeypatch):
    ex = NS(L=1, E=8, tuner=NS(top_k=2), tables=NS(tier_of=np.zeros((1, 8), np.uint8)))
    PM.feed(ex, np.ones((1, 8)), 1, 8)
    assert "_ram_recent" not in ex.__dict__
    ex.tables.tier_of[0, 3] = C
    monkeypatch.setattr(CF, "saturating_model", lambda: False)             # an expert that is in RAM only while a prompt has its row: a model that lives on its cards
    PM.feed(ex, np.ones((1, 8)), 1, 8)
    assert "_ram_recent" not in ex.__dict__
    monkeypatch.setattr(CF, "saturating_model", lambda: True)
    PM.feed(ex, np.ones((1, 8)), 1, 8)
    assert ex._ram_recent.rows == 4.0


def test_the_trace_carries_the_prompts_for_the_replay(tmp_path, monkeypatch):
    monkeypatch.setenv(PM.TRACE_ENV, "1")
    monkeypatch.setenv(PM.TRACE_DIR_ENV, str(tmp_path))
    ex = NS(L=2, E=8, tuner=NS(top_k=2), tables=NS(tier_of=np.full((2, 8), C, np.uint8)))
    PM.feed(ex, np.ones((2, 8)), 2, 8)
    rec = PM._RECORDERS[id(ex)]
    try:
        for l in range(2):
            PM.note_prompt(ex, l, np.array([100.0, 50.0, 50.0, 0, 0, 0, 0, 0]))
        PM.feed(ex, np.ones((2, 8)), 2, 8)
        rec._flush()
        plain, all_ = list(PM.read_trace(rec.paths[0])), list(PM.read_trace(rec.paths[0], prompts=True))
        assert len(plain) == 2 and [r[2] for r in all_] == [4.0, -100.0, 4.0]
        assert all_[1][5][0].tolist() == [255.0, 128.0, 128.0, 0, 0, 0, 0, 0]
    finally:
        rec.close()
        PM._RECORDERS.pop(id(ex), None)


# ------------------------------------------------------------------------------------------------------------------------------------- the same answers, cheaper
@pytest.mark.parametrize("native", [True, False])
def test_the_free_ram_rows_are_the_same_list(monkeypatch, native):
    """The native look and the numpy mask give the list of before (a set and a list over every row): lent cells hold their row, a claimed or taken row is not free, a row number beyond the store's
    rows is nobody's."""
    if native and PM._native_lib(wait=True) is None:
        pytest.skip("no compiler here")
    calls, real = [], PM.cpu_spares_native
    monkeypatch.setattr(PM, "cpu_spares_native", lambda *a: calls.append(1) or (real(*a) if native else None))
    rng = np.random.default_rng(9)
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d.seat_of_tier, d.lent_code_override = dict(SEAT), 6
    for k in range(60):
        n, T = 30, rng.choice([C, C, H, P1, 6], size=(3, 40)).astype(np.uint8)
        R = np.where(np.isin(T, (C, 6)), rng.integers(-1, 34, size=T.shape), -1).astype(np.int32)
        claimed = {1: {int(x) for x in rng.integers(0, 34, 3)}} if k % 2 else {}
        taken = {(1, C, int(x)) for x in rng.integers(0, 30, 2)} if k % 3 else set()
        d.executor, d.store = NS(tables=NS(tier_of=T, cpu_row=R, slot_of=R)), NS(cpu={1: [None] * n})
        monkeypatch.setattr(SC.CascadeSwapDriver, "_claimed_cpu", lambda self: claimed)
        ref = {int(x) for x in R[1][np.isin(T[1], (C, 6))]} | claimed.get(1, set())
        assert d._spares(1, C, taken) == [r for r in range(n) if r not in ref and (1, C, r) not in taken]
        assert d._spares(0, C) == []                          # a layer the store has no rows of
    assert len(calls) == 120
    if native:
        assert real(T, R, 1, 30, C, 6) is not None and real(T, R, 1, 5000, C, 6) is None and real(T.astype(np.int64), R, 1, 30, C, 6) is None and real(T, R, 3, 30, C, 6) is None
        assert real(T[:, ::2], R[:, ::2], 1, 30, C, 6) is None and real(T, R, 1, 0, C, 6) == []
        T[1], R[1] = C, np.arange(40)                         # the tables are edited in place, by every switch: the next answer knows it
        assert real(T, R, 1, 30, C, 6) == [] and real(T, R, 1, 42, C, 6) == [40, 41]


def test_the_lane_says_whether_one_more_fits_without_reading_it_all():
    rng = np.random.default_rng(2)
    b = LN.LaneBoard(np.zeros(LN.bytes_needed(2, 6) // 8, np.int64), 2, 6, create=True)
    out = []
    for _ in range(400):
        for n in range(1, 9):
            assert b.can_post(1, n) == (b.free_slots(1) >= n)
        if b.can_post(1) and rng.random() < 0.6:
            out += b.post(1, [(0, 0, 0, 0, 0, 0, 0)])
        elif out:
            s = out.pop(int(rng.integers(0, len(out))))
            b._done(1, s % b.cap)[:2] = (s, LN.DONE)
    while b.can_post(1):
        b.post(1, [(0, 0, 0, 0, 0, 0, 0)])
    with pytest.raises(LN.LaneError, match="1 commands but only 0"):
        b.post(1, [(0, 0, 0, 0, 0, 0, 0)])


def test_one_look_at_a_whole_switch_says_yes_only_where_every_group_is_valid(monkeypatch):
    w = _world(monkeypatch)
    T, S, R = w.tables.tier_of, w.tables.slot_of, w.tables.cpu_row
    e, v, x = int(np.flatnonzero(T[0] == C)[0]), int(np.flatnonzero(T[0] == V1)[0]), int(np.flatnonzero(T[1] == C)[0])
    up = (0, e, C, int(R[0, e]), V1, int(w.K[0, 3]))
    ok = [up, (1, x, C, int(R[1, x]), P1, int(w.K[1, 1]))]
    yes = lambda m: w.bx._all_free(m) and w.bx._still_valid(BX._Flight(gid=1, moves=list(m)))
    assert yes(ok) and not w.bx._all_free([])
    for bad in ([up, up], [up[:5] + (0,)], [up[:5] + (int(w.K[0, 3]) + 1,)], [(0, e, C, int(R[0, e]) + 1) + up[4:]], [(0, v, C, 0) + up[4:]],
                [(0, v, V1, int(S[0, v]), C, int(R[0, e]))]):
        assert not w.bx._all_free(bad), bad
        with pytest.raises(Exception):
            w.d._check_flip(bad)
            assert int(bad[0][5]) < w.caps[(0, int(bad[0][4]))], "the capacity is the executor's own question"
    # a row its occupant leaves in the same switch: the driver's in-place rule lets it pass, the one look does not -- the groups are then asked one by one (a load never goes into a row that is lived in)
    perm = [(0, v, V1, int(S[0, v]), V1, int(w.K[0, 3])), (0, e, C, int(R[0, e]), V1, int(S[0, v]))]
    w.d._check_flip(perm)
    assert not w.bx._all_free(perm)
    asked = []
    monkeypatch.setattr(SC.CascadeSwapDriver, "_check_flip", lambda self, m: asked.append(len(m)))
    f = [BX._Flight(gid=i, moves=[m]) for i, m in enumerate(ok)]
    w.bx.flights = list(f)
    assert w.bx.switch(list(f)) == 2 and not asked and w.d.job is not None and not w.bx.flights


def test_the_5090s_copies_come_from_their_own_thread_and_a_failed_one_drops_its_group():
    gate = []

    class Ev:
        def query(self):
            return bool(gate)

        def synchronize(self):
            gate.append(1)

    with ThreadPoolExecutor(1) as pool:
        ok, none, bad = RF._Threaded(pool.submit(Ev)), RF._Threaded(pool.submit(lambda: None)), RF._Threaded(pool.submit(lambda: 1 / 0))
        slow = RF._Threaded(pool.submit(lambda: time.sleep(0.05)))
        for x in (ok, none, bad):
            x.fut.exception()
        assert not ok.query() and not ok.done() and not ok.failed and none.query() and none.done()
        ok.synchronize()
        assert ok.query() and ok.exception() is None
        assert bad.failed and not bad.query() and bad.done() and isinstance(bad.exception(), ZeroDivisionError)
        bad.synchronize()                                     # (a copy that never went out has nothing to wait for)
        slow.synchronize()
        assert slow.done()
    f = BX._Flight(gid=1, moves=[(0, 0, C, 0, H, 0)], loads=[BX._Load("host", event=bad)])
    bx = BX.BufSwapHost.__new__(BX.BufSwapHost)
    assert bx._state(f) == "fail" and bx._state(BX._Flight(gid=2, moves=[], loads=[BX._Load("host", event=ok)])) == "ready"


def test_the_copy_thread_is_a_switch(monkeypatch):
    assert RF._copier() is RF._copier() is not None
    monkeypatch.setenv(RF.COPY_THREAD_ENV, "0")
    assert RF._copier() is None


def test_the_new_switches_ride_the_switch_file():
    from flliper.srt import formhp_pf2b_switches as SW

    assert {RR.RULE_ENV, RR.MARGIN_ENV, RR.XCHG_V100_ENV, RF.COPY_THREAD_ENV} <= set(SW.NAMES)


def test_a_v100s_moves_have_names_in_the_exchanges_lines():
    d = SC.move_directions([(0, 1, C, 0, V1, 2), (0, 2, V2, 1, C, 3), (0, 3, C, 1, P1, 0)])
    assert d["cpu>peer3"] == 1 and d["peer4>cpu"] == 1 and d["cpu>peer1"] == 1 and d["host>cpu"] == 0
