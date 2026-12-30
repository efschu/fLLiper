# SPDX-License-Identifier: Apache-2.0
"""Who lives in the 5090's lent rows goes by heat as well (flliper/srt/layers/moe/formhp_lent_heat).

The world is that of test_formhp_ram_rule_1225: the real exchange, refill, lane board and switch over five stand-in cards, every row's bytes looked at after every round. Beside it here the real book of the lent rows
(``LendRows``) with its real give-back; a row that is unmapped loses its bytes."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from types import SimpleNamespace as NS

import numpy as np
import pytest
import test_formhp_heat_order_1227 as TO

from flliper.srt import formhp_graph_window as GW
from flliper.srt import formhp_lend_rows as LR
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_lent_heat as LH
from flliper.srt.layers.moe import formhp_ram_refill as RF
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

TR = TO.TR
H, P1, P2, C, V1, V2, L_, E_ = TR.H, TR.P1, TR.P2, TR.C, TR.V1, TR.V2, TR.L_, TR.E_
_clean = TR._clean                                                      # (the fixture)
BOOT, LENT = 4, 3                                                       # the 5090's rows: three places and the buffer row, and three levels lent
KS = [[BOOT - 1 + LENT, 5, 5, 4, 4]] * L_
ON_CARDS = sum(KS[0])


@pytest.fixture(autouse=True)
def _lend(monkeypatch):
    monkeypatch.setitem(LR._INSTALLED, "lend", None)
    monkeypatch.setattr(GW, "tick_beside", lambda: True)                # (the model waits for every round: a second copy beside the load)
    monkeypatch.setattr(LR.LendRows, "_book", lambda self: None)        # (the card's ledger)
    monkeypatch.delenv(LH.ENV, raising=False)


class Arena:
    """The 5090's rows: ``rows_on`` of them have memory. What is unmapped is gone."""

    def __init__(self, world):
        self.w, self.rows_on, self.slots_boot, self.k_max, self.tensors = world, BOOT + LENT, BOOT, BOOT + LENT, []

    def rows_of(self, _l, k):
        return int(k)

    def mapped_rows(self, _l):
        return self.rows_on

    def set_k_cap(self, _k):
        pass

    def set_rows(self, k):
        T, SL = np.asarray(self.w.tables.tier_of), np.asarray(self.w.tables.slot_of)
        assert not ((T == H) & (SL >= k)).any(), "a row goes away under its expert"
        for l in range(L_):
            self.w.host[l].w13[min(k, self.rows_on):] = 0xEE
        self.rows_on = int(k)
        return 0


class Lent(TO.TR.World):
    """Experts 0, 1, 2 of a layer in the 5090's own places, ``LENT`` of the coldest on any card in its lent rows, their bytes in RAM as well; a free RAM row or two a layer."""

    def __init__(self, mp, late=True):
        order = np.concatenate([np.arange(BOOT - 1), np.arange(ON_CARDS - LENT, ON_CARDS), np.arange(BOOT - 1, ON_CARDS - LENT), np.arange(ON_CARDS, E_)])
        placed, heat = np.empty((L_, E_)), np.tile(np.arange(E_, 0, -1, dtype=np.float64), (L_, 1))
        placed[:, order] = np.arange(E_, 0, -1, dtype=np.float64)
        super().__init__(mp, KS, E_, placed)
        self.ex.heat[:], self.late, self.landed = heat, late, []
        self._more_ram(mp, LENT + 2)
        a = Arena(self)
        x = self.lend = LR.LendRows(a)
        x.k_boot, x._boot_rows = BOOT, {}
        mp.setitem(LR._INSTALLED, "lend", x)
        self.d.slot_bound = lambda l: x.bound(l)
        self.d._cap = lambda l, t: x.bound(l) if int(t) == H else int(self.caps[(int(l), int(t))])
        for l in range(L_):
            for i, e in enumerate(range(ON_CARDS - LENT, ON_CARDS)):    # (rows BOOT-1 .. become BOOT ..: the buffer row is one of the 5090's own)
                row, ram = BOOT + LENT - 1 - i, E_ - ON_CARDS + i
                self.tables.slot_of[l][e] = row
                self._put(self.host[l].w13[row], l, e), self._put(self.d.store.cpu[l][ram].gu, l, e)
                self.d.holder.setdefault(l, {})[ram] = e
                x.standby.setdefault(l, {})[e], x.lent_row.setdefault(l, {})[e] = (C, ram), row
        land = RF.CardIn.land

        def watched(card, l, e, tier, r, slot, gid=0):
            if tier == H:
                T, SL = np.asarray(self.tables.tier_of), np.asarray(self.tables.slot_of)
                assert not ((T[l] == H) & (SL[l] == slot)).any() and slot < a.rows_on
                self.landed.append((l, e, slot))
            return land(card, l, e, tier, r, slot, gid)

        mp.setattr(RF.CardIn, "land", watched)
        mp.setattr(RF.CardIn, "way", lambda card, l, tier, r: r >= 0 and tier == H)
        self.check()

    def _more_ram(self, mp, spare):
        import torch

        from flliper.srt.layers.moe import formhp_peer_cold as PC

        GU, DN, had = TR.GU, TR.DN, len(self.d.store.cpu[0])
        rows, base_of = had + spare, self.d.store.cpu
        flat, offs = torch.zeros(L_ * rows * (GU + DN), dtype=torch.uint8), np.zeros((L_, rows, 2), np.int64)
        for l in range(L_):
            new = []
            for r in range(rows):
                p = (l * rows + r) * (GU + DN)
                offs[l, r] = (p, p + GU)
                new.append(NS(gu=flat[p:p + GU], down=flat[p + GU:p + GU + DN], sg=1.0, su=1.0, sd=1.0))
                if r < had:
                    new[r].gu.copy_(base_of[l][r].gu)
            base_of[l] = new
        base = int(flat.data_ptr())
        self.flat = flat
        mp.setitem(PC.SHARE, "share", NS(flat=flat, offs=offs, base_ptr=lambda: base, pinned=True))
        for p in self.peers:
            p.rings[TR.LN.RING_RAM_IN] = p.rings[TR.LN.RING_RAM_OUT] = flat

    def round(self, R):
        """As the server does it: the switch of the last round's late look is the table this round reads; the scan behind the launch; what it loaded switches at the round's end."""
        d = self.d
        d._replay_tick = True
        if d.job is not None:
            TR.SC.CascadeSwapDriver._bufswap_inflight_tick(d)
            self.commit()
        TR.SC.CascadeSwapDriver._advance(d)
        d._replay_tick = False
        TR.PM.feed(self.ex, np.asarray(R, np.float64), self.L, self.E, None)
        self.n_round = self.__dict__.get("n_round", 0) + 1
        self.ex.heat += 1e-6 * self.n_round                             # (the server's long heat is another one after every round: a scan looks for nothing new where it is not)
        self.bx.after_launch()
        for p in self.peers * 4:
            p.poll()
        if self.late:
            self.bx.late_switch(0.0, 0.0)
        self.check()

    def commit(self):
        d, job = self.d, self.d.job
        T, S, R = self.tables.tier_of, self.tables.slot_of, self.tables.cpu_row
        for l, e, t, s, r in np.asarray(job.ring_cells, np.int64).tolist():
            T[l][e], S[l][e], R[l][e] = t, s, r
        for own in (False, True):
            for l, e, st, sa, dt, da in job.moves:
                row = int(da) if own and int(dt) == C else int(sa) if not own and int(st) == C else -1
                if row >= 0:
                    d.holder.setdefault(int(l), {})[row] = int(e)
        self.tables.gen += 1                                            # (as every edit of the table does)
        LR.note_moves(job.moves)
        d.job, d.state = None, d.IDLE

    def check(self):
        super().check()
        x = getattr(self, "lend", None)
        if x is None:
            return
        T, SL = np.asarray(self.tables.tier_of), np.asarray(self.tables.slot_of)
        for l in range(L_):
            here = {int(e) for e in np.flatnonzero((T[l] == H) & (SL[l] >= BOOT))}
            assert here == set(x.standby.get(l, {})) and not x.unbacked.get(l), f"layer {l}: {here} in lent rows, standbys {x.standby.get(l)}, without {x.unbacked.get(l)}"
            for e in here:
                t, r = x.standby[l][e]
                got = self.d.store.cpu[l][r].gu.numpy()[:4].view(np.int32)[0] if t == C else self.cards[(l, t)][r]
                assert got == TR.name_of(l, e), f"layer {l} expert {e}: his standby on tier {t} row {r} holds {got}"

    def back(self, keep=0, rounds=12):
        """A prompt takes the lent rows back, as formhp_lend_rows.before_prefill does it: step by step until the levels are gone."""
        for _ in range(rounds):
            if LR._back_step(self.lend, self.d, keep, "a prompt") == "done":
                self.check()
                return
            if self.d.job is not None:
                self.commit()
                self.bx.switched = []
            for p in self.peers * 4:
                p.poll()
            self.bx.collect()
        raise AssertionError(f"the levels do not come back: {self.lend.standby}, job {self.d.job}, flights {[f.moves for f in self.bx.flights]}")


def _asked(rng, often, seldom=()):
    R = np.zeros((L_, E_))
    for l in range(L_):
        R[l, rng.choice(often, max(1, len(often) - 1), replace=False)] = 1.0
        if len(seldom) and rng.random() < 0.15:
            R[l, rng.choice(seldom)] = 1.0
    return R


OLD = list(range(ON_CARDS - LENT, ON_CARDS))                             # who lives in the lent rows at the start
NEW = [40, 41, 42]                                                       # and who waits in RAM
CARDS = [e for e in range(ON_CARDS) if e not in OLD]


def _tier(w, es):
    return np.asarray(w.tables.tier_of)[:, es]


def test_nobody_stays_in_a_lent_row_only_because_he_came_first(monkeypatch):
    """A new topic waits in RAM, more of it than the cards take at once. RED before (the switch off): the lent rows' experts stay for good, whoever is asked for."""
    topic = list(range(30, 48))
    for how, stays in (("1", False), ("0", True)):
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(LH.ENV, how)
            w, rng = Lent(mp), np.random.default_rng(3)
            first = BX.STATS.get("lent_outs", 0)
            for _ in range(40):
                w.round(_asked(rng, topic, CARDS))
            assert (_tier(w, OLD) == H).all() if stays else (_tier(w, OLD) != H).all(), (_tier(w, OLD).tolist(), w.bx.line())
            T, SL = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of)
            assert ((T == H).sum(axis=1) == KS[0][0]).all() and (BX.STATS.get("lent_outs", 0) > first) != stays
            if not stays:
                assert set(np.nonzero((T == H) & (SL >= BOOT))[1].tolist()) <= set(topic), "who is asked for lives in the lent rows"


@pytest.mark.parametrize("rule", ["looks", "share"])
def test_who_comes_from_a_3080_gets_an_own_row(monkeypatch, rule):
    """The hot ones lie on the 3080s, some in RAM are asked for as well, so that lent rows are empty now and then. RED when such a one may land in a lent row (MUTANT: ``own_rows_only`` does nothing): his standby is the
    row he left, the 3080 has no buffer row for as long as he stays."""
    monkeypatch.setenv(TR.PM.RULE_ENV, rule)
    w, rng, came = Lent(monkeypatch), np.random.default_rng(8), set()
    T0 = np.asarray(w.tables.tier_of).copy()
    topic = [e for e in CARDS if T0[0, e] in (P1, P2)][:6]
    for i in range(120):
        w.round(_asked(rng, topic[i // 40 * 2:][:4] + [40 + i // 20], CARDS))
        came |= {(int(m[0]), int(m[1]), int(m[5])) for f in list(w.bx.flights) + list(w.bx.switched) for m in f.moves if m[2] in (P1, P2) and m[4] == H}
        assert all(t == C for d in w.lend.standby.values() for t, _r in d.values()), w.lend.standby
    assert len(came) >= L_ and all(r < BOOT for _l, _e, r in came) and BX.STATS["lent_fills"] >= L_, (came, w.bx.line())


def test_where_only_a_lent_row_is_free_the_exchange_with_a_3080_waits(monkeypatch):
    """Layer 0: the own rows are full, a lent one is free. Layer 1: an own one is free. Layer 2: as layer 0, but nobody lives in RAM, so nobody else fills it."""
    w = Lent(monkeypatch)
    T, SL = np.asarray(w.tables.tier_of).copy(), np.asarray(w.tables.slot_of).copy()
    for l in (0, 2):
        e = OLD[0]                                                       # (from his lent row into the free own one)
        SL[l, e] = next(r for r in range(BOOT) if r not in SL[l][T[l] == H])
    T[2][T[2] == C] = V2
    pk = NS(ok=np.ones(L_, np.uint8))
    LH.own_rows_only(pk, T, SL, {})
    assert pk.ok.tolist() == [0, 1, 1]
    monkeypatch.setenv(LH.ENV, "0")
    pk.ok[:] = 1
    LH.own_rows_only(pk, T, SL, {})
    assert pk.ok.tolist() == [1, 1, 1]


def test_who_lives_in_a_ram_row_that_goes_again_comes_into_an_own_row_only(monkeypatch):
    """A card is out of the running server (formhp_later_rows): its rows in RAM go when it comes back. In a lent row he would have his standby there, and a prompt sends him back onto it without a copy."""
    from flliper.srt.layers.moe import formhp_later_rows as LA

    w, rng = Lent(monkeypatch), np.random.default_rng(8)
    T, R = np.asarray(w.tables.tier_of), np.asarray(w.tables.cpu_row)
    p = w.d.cpu_rows_passing = LA.Passing()
    new = [e for e in range(E_) if int(T[0, e]) == C][:4]
    for l in range(L_):
        p.note(l, [int(R[l, e]) for e in range(E_) if int(T[l, e]) == C and e in new], True)
    assert all(len(r) >= 3 for r in p.values())
    outs = BX.STATS.get("lent_outs", 0)
    for _ in range(80):
        w.round(_asked(rng, new, range(3)))
        w.check()
        used = {(l, r) for (t, l), rows in w.lend.standby_rows().items() if t == C for r in rows}
        assert not {(l, r) for l, rows in p.items() for r in rows} & used, "somebody's way back is a row that goes"
    T = np.asarray(w.tables.tier_of)
    assert (T[:, new] != C).mean() > 0.6, "they do come onto the cards"
    assert BX.STATS.get("lent_outs", 0) - outs <= 6 * L_, "nobody makes room for one who may not come"


def _way_back_on(w, t):
    """The expert in each layer's lowest lent row has his standby in the buffer row of card ``t``, with his bytes, as one who came from there has."""
    T, SL, who = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of), {}
    for l in range(L_):
        e = int(next(x for x in np.flatnonzero(T[l] == H) if SL[l, x] == BOOT))
        row = next(r for r in range(w.caps[(l, t)]) if r not in set(SL[l][T[l] == t].tolist()))
        w.cards[(l, t)][row] = TR.name_of(l, e)
        w.lend.standby[l][e], who[l] = (t, row), (e, row)
    w.check()
    return who


@pytest.mark.parametrize("busy", (False, True))
def test_who_goes_back_onto_a_card_that_leaves_goes_now(monkeypatch, busy):
    """Somebody wants the card for something else: no prompt comes to send them. One switch, no byte, in front of the exchange's next one; whoever has no way back there stays where he is."""
    from flliper.srt.layers.moe import formhp_card_empty as CE

    w, rng = Lent(monkeypatch), np.random.default_rng(9)
    topic = list(range(30, 48)) if busy else range(3)
    who, taken = _way_back_on(w, P1), len(w.taken)
    c = CE.CardEmpty(w.d, P1, NS(index={}))
    assert f"{L_} experts in lent rows of the first card go back there" in c.names()
    n, others = 0, {(l, e) for l, d in w.lend.standby.items() for e, (t, _r) in d.items() if t == C}
    while not c.recall():
        w.round(_asked(rng, topic, CARDS if busy else ()))
        n += 1
        assert n < 8, (w.lend.standby, w.d.skips)
    T, SL = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of)
    assert all((int(T[l, e]), int(SL[l, e])) == (P1, row) for l, (e, row) in who.items()) and not w.d.in_line
    assert not [x for x in w.taken[taken:] if x[0] == P1 and x[2] in {r for _e, r in who.values()}], "no byte is copied"
    assert busy or others == {(l, e) for l, d in w.lend.standby.items() for e in d if (l, e) in others}
    assert not any("go back there" in x for x in c.names())
    for _ in range(20):
        w.round(_asked(rng, topic, CARDS if busy else ()))


def test_nobody_asks_for_them_any_more_when_the_card_stays(monkeypatch):
    from flliper.srt.layers.moe import formhp_card_empty as CE

    w = Lent(monkeypatch)
    _way_back_on(w, P1)
    c = CE.CardEmpty(w.d, P1, NS(index={}))
    w.lend.back_job = 7                                      # (a prompt is at it: it sends them itself)
    assert not c.recall() and w.d.in_line == [c._send_back] and not c._send_back()
    c.recall_over()
    assert not w.d.in_line


def test_the_own_rows_take_the_hottest(monkeypatch):
    """Behind a prompt every lent row is empty: the hottest in RAM gets the own buffer row, which a prompt leaves alone, the next ones the lent rows, before a slower card gets one. RED when the lent rows are filled
    without a look at the own one, or behind the other cards."""
    w = Lent(monkeypatch)
    w.back(0)
    assert w.lend.grow(LENT) == 0
    hot = [40, 41, 42, 43]
    sent, launch = [], w.bx._launch
    monkeypatch.setattr(w.bx, "_launch", lambda g, tiers, cr: sent.extend((m.layer, m.expert, m.dst_row) for m in g.moves if tiers[m.dst_card] == H) or launch(g, tiers, cr))
    R = np.zeros((L_, E_))
    R[:, hot] = 1.0
    w.round(R)
    w.round(R)
    for l in range(L_):
        rows = {e: r for l_, e, r in sent if l_ == l}
        assert set(rows) == set(hot) and rows[40] < BOOT and all(rows[e] >= BOOT for e in hot[1:]), (l, rows)


@pytest.mark.parametrize("seed", range(6))
def test_a_prompt_takes_all_levels_and_they_come_back_one_by_one(monkeypatch, seed):
    """Who lives in an own row stays on the 5090, and from a 3080 one comes into an own row alone, also while the levels come back, one a round and in any moment of an exchange: no standby is ever left on a 3080, which
    has all its places. RED when he may land in a lent row: the hottest go to the processor with the levels, and a level that came while he was on his way cost him the RAM row that was kept for him."""
    w, rng = Lent(monkeypatch, late=bool(seed % 2)), np.random.default_rng(50 + seed)
    came = 0
    for turn in range(5):
        T0 = np.asarray(w.tables.tier_of).copy()
        topic = rng.permutation(np.flatnonzero((T0[0] == P1) | (T0[0] == P2)))[:5].tolist() + rng.permutation(np.flatnonzero(T0[0] == C))[:5].tolist()
        for i in range(25):
            if turn and i < 2 * LENT and i % 2:
                assert w.lend.grow(1 + i // 2) == 0
            w.round(_asked(rng, topic))
            rows = [int(m[5]) for f in list(w.bx.flights) + list(w.bx.switched) for m in f.moves if m[2] in (P1, P2) and m[4] == H]
            came += len(rows)
            assert all(r < BOOT for r in rows), rows
            assert all(t == C for d in w.lend.standby.values() for t, _r in d.values()), w.lend.standby
        T, SL, busy = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of), w.bx.busy()
        own = [(l, e) for l, e in np.argwhere((T == H) & (SL < BOOT)).tolist() if e not in busy.get(l, ())]
        w.back(0)
        T = np.asarray(w.tables.tier_of)
        assert len(own) >= L_ and all(T[l, e] == H for l, e in own), [(l, e, int(T[l, e])) for l, e in own]
    assert came and all(((T == t).sum(axis=1) >= w.K[:, u] - 1).all() for u, t in enumerate(TR.CARDS) if t in (P1, P2))


def test_while_the_ram_goes_by_the_long_heat_they_stay(monkeypatch):
    """(``FLLIPER_FORMHP_RAM_LOOKS=0``, or nothing is counted yet: the margin is a function and the lent rows have no turn.) The own rows change hands as before."""
    monkeypatch.setenv("FLLIPER_FORMHP_RAM_LOOKS", "0")
    w, rng = Lent(monkeypatch), np.random.default_rng(8)
    T0 = np.asarray(w.tables.tier_of).copy()
    topic = [e for e in CARDS if T0[0, e] in (P1, P2)][:6]
    for _ in range(70):
        w.round(_asked(rng, topic, CARDS))
    assert (_tier(w, OLD) == H).all() and (_tier(w, topic) == H).sum() >= 2 * L_ and {t for d in w.lend.standby.values() for t, _r in d.values()} == {C}, w.bx.line()


def test_without_the_exchange_with_the_ram_they_stay(monkeypatch):
    w, rng = Lent(monkeypatch), np.random.default_rng(8)
    w.bx._ram_refill().on = False
    T0 = np.asarray(w.tables.tier_of).copy()
    topic = [e for e in CARDS if T0[0, e] in (P1, P2)][:6]
    for _ in range(120):
        w.round(_asked(rng, topic, CARDS))
    assert (_tier(w, OLD) == H).all() and (_tier(w, topic) == H).sum() >= 2 * L_, "the 5090's own three places change hands all the same"


def test_and_then_there_is_rest(monkeypatch):
    w, rng = Lent(monkeypatch), np.random.default_rng(4)
    for _ in range(40):
        w.round(_asked(rng, NEW + CARDS[:3], CARDS))
    n = BX.STATS["lent_outs"]
    for _ in range(80):
        w.round(_asked(rng, NEW + CARDS[:3], CARDS))
    assert BX.STATS["lent_outs"] - n <= 3 * L_, "nobody goes to and fro"


@pytest.mark.parametrize("seed", range(6))
def test_topics_come_and_go_and_nobody_is_lost(monkeypatch, seed):
    """Every row's bytes and every standby's are looked at in every round (``check``), every load into the 5090 when it is ordered: the table names nobody there any more (``watched``)."""
    w, rng = Lent(monkeypatch, late=bool(seed % 2)), np.random.default_rng(seed)
    for _ in range(8):
        topic = rng.choice(E_, 8, replace=False)
        for _ in range(12):
            w.round(_asked(rng, topic, np.arange(E_)))
    assert BX.STATS["lent_outs"] > 0 and w.landed and (_tier(w, OLD) != H).any()


@pytest.mark.parametrize("seed", range(10))
def test_a_prompt_takes_the_rows_back_in_the_middle_of_it(monkeypatch, seed):
    """Whoever lives there at that moment has a standby with his bytes, also the one who has just come; a load on its way is not switched into a row that went away; the rows come again and are filled again."""
    w, rng = Lent(monkeypatch, late=bool(seed % 2)), np.random.default_rng(100 + seed)
    for turn in range(10):
        topic = rng.choice(E_, 8, replace=False)
        for _ in range(int(rng.integers(1, 7))):
            w.round(_asked(rng, topic, np.arange(E_)))
        keep = int(rng.integers(0, LENT))
        w.back(keep)
        assert w.lend.lent_levels() == keep and not w.lend.standby_above(keep)
        T, SL = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of)
        assert not ((T == H) & (SL >= BOOT + keep)).any()
        if turn % 3:                                                     # (now and then the decode goes on without them for a while)
            assert w.lend.grow(LENT) == 0
        else:
            for _ in range(3):
                w.round(_asked(rng, topic))
            assert w.lend.grow(LENT) == 0
    for _ in range(12):
        w.round(_asked(rng, topic, np.arange(E_)))
    assert (w.lend.occupied_above(0) if hasattr(w.lend, "occupied_above") else 1), "the rows are filled again"


def test_nobody_leaves_for_a_row_that_does_not_hold_his_bytes(monkeypatch):
    """The coldest one's standby holds another's bytes by now. MUTANT (the book of the lent rows is believed): he is switched onto them. He goes once a new copy of him is there, the others at once."""
    w, rng = Lent(monkeypatch), np.random.default_rng(3)
    l, e = 1, OLD[0]
    row = w.lend.standby[l][e][1]
    w._put(w.d.store.cpu[l][row].gu, l, 47)
    w.d.holder[l][row] = 47
    w.ex.heat[l, e] = 0.0
    monkeypatch.setattr(w, "check", lambda: TR.World.check(w))           # (every expert's bytes where he lives)
    for _ in range(40):
        w.round(_asked(rng, NEW + CARDS[:3], [x for x in CARDS if x != e]))
    assert not BX.STATS.get("switch_refused") and not LH.backed(w.bx, l, e, row)
    assert (np.asarray(w.tables.tier_of)[[0, 2]][:, e] != H).all()


def test_a_load_into_the_5090_stands_behind_the_round_that_may_still_read_the_row(monkeypatch):
    """The table is changed while the last round before the switch still runs: the copy waits for the stream of the rounds first, on the card, nobody on the host waits for it. (One copy by itself; a scan's as one job:
    ``test_formhp_ram_one_job_1229``.)"""
    import torch

    monkeypatch.setenv(RF.ONE_JOB_ENV, "0")
    said, name = [], lambda x: getattr(x, "name", x)

    class Stream:
        name, device = "copies", "cuda:0"

        def __init__(self, device=None):
            pass

        def wait_stream(self, other):
            said.append(("behind", name(other)))

    rounds = NS(name="rounds")
    monkeypatch.setattr(torch.cuda, "Stream", Stream), monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: rounds)
    monkeypatch.setattr(torch.cuda, "Event", lambda: NS(record=lambda st: said.append(("event", name(st))), query=lambda: True))

    class On:
        def __init__(self, st):
            self.st = st

        def __enter__(self):
            said.append(("on", name(self.st)))

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(torch.cuda, "stream", On), monkeypatch.setattr(RF, "_copier", lambda: None)
    monkeypatch.setattr(RF, "ram_to_row", lambda blk, slot, l, gu, down: said.append(("copy", slot)))
    row, w13 = NS(gu=torch.zeros(4), down=torch.zeros(4)), NS(is_cuda=True, device="cuda:0")
    card = RF.CardIn(NS(store=NS(cpu={0: [row]}, host=NS(blocks={0: NS(w13=w13)}))))
    assert card.land(0, 7, H, 0, BOOT + 1)[0] == "host"
    assert said == [("behind", "rounds"), ("on", "copies"), ("copy", BOOT + 1), ("event", "copies")]


def test_nothing_begins_while_the_rows_go_back():
    here = NS(lent_levels=lambda: 3, draining=False, back_job=None, disabled=None, bound_gen=lambda: (0, 0, 0))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(LR, "installed", lambda: here)
        assert LH.lend_now() is here
        for k, v in (("draining", True), ("back_job", 7), ("disabled", "off"), ("lent_levels", lambda: 0)):
            with pytest.MonkeyPatch.context() as m2:
                m2.setattr(here, k, v)
                assert LH.lend_now() is None, k


def _new_ones(w, rounds, rng):
    """The loads that begin in the next ``rounds`` rounds of a topic nobody has place for yet (one who goes back onto a row that holds his bytes by now ends what was under way)."""
    was, asked = [f.gid for f in list(w.bx.flights) + list(w.bx.switched)], BX.STATS.get("prompt_first", 0)
    loads = lambda: BX.STATS["loads_host"] + BX.STATS["loads_peer"]  # noqa: E731
    n = loads()
    for _ in range(rounds):
        w.round(_asked(rng, NEW + CARDS[-3:]))
    return loads() - n, was, BX.STATS.get("prompt_first", 0) - asked


@pytest.mark.parametrize("how", ["in line", "its switch is out"])
def test_nobody_looks_for_the_next_moves_while_a_prompt_takes_rows_back(monkeypatch, how):
    """RED before: the thread the prompt waits on went on looking, and what it launched was in the way of the switch the prompt waited for."""
    monkeypatch.delenv("FLLIPER_FORMHP_PROMPT_FIRST", raising=False)
    w, rng = Lent(monkeypatch), np.random.default_rng(2)
    for _ in range(3):
        w.round(_asked(rng, NEW + CARDS[-3:]))
    assert w.bx.flights or w.bx.switched, "something is under way"

    def waits(on):
        w.d.__dict__["in_line"] = [lambda: False] if on and how == "in line" else []
        w.lend.back_job = -1 if on and how != "in line" else None

    waits(True)
    n, was, aside = _new_ones(w, 6, rng)
    assert n == 0 and aside >= 6 and not w.bx.flights and not w.bx.switched and w.d.job is None, f"what was under way ({was}) is through, nothing began: {n}, {w.bx.line()}"
    monkeypatch.setenv("FLLIPER_FORMHP_PROMPT_FIRST", "0")
    assert _new_ones(w, 2, rng)[0] > 0
    monkeypatch.delenv("FLLIPER_FORMHP_PROMPT_FIRST")
    assert _new_ones(w, 4, rng)[0] == 0
    w.bx._aside_t -= 3.0                                                 # (a give-back that never ends does not hold the exchange for ever)
    assert _new_ones(w, 3, rng)[0] > 0
    waits(False)
    for _ in range(12):
        w.round(_asked(rng, NEW + CARDS[-3:]))
    assert w.bx._aside_t is None and (_tier(w, NEW) != C).all()


def test_a_scan_with_nothing_to_do_asks_for_no_list(monkeypatch):
    """What it costs the scheduler's thread then: two looks over the table. A layer's list of rows, the book of a standby and a launch are asked for only where somebody moves."""
    w, rng = Lent(monkeypatch), np.random.default_rng(4)
    for _ in range(60):
        w.round(_asked(rng, NEW + CARDS[:3], CARDS))
    T, SL, cr = (np.asarray(x) for x in (w.tables.tier_of, w.tables.slot_of, w.tables.cpu_row))
    score = np.where(T == H, 1.0, np.where(T == C, 0.1, 0.5))
    bx = NS(_rows_now=lambda *a: None)                                   # (whatever else it asks of the exchange raises)
    lent = (T == H) & (SL >= BOOT)
    res = {(H, l): set() for l in range(L_)}
    assert LH.step(bx, score, 0.034, T, SL, cr, np.ones(T.shape, bool), lent, host=0, tiers=[H], res=res, launch=None, most=9, STATS={}) == 0


def test_the_loads_of_a_scan_have_an_end(monkeypatch):
    """Behind a long prompt every lent row is empty: ``most`` loads a scan, the hottest first, the rest with the next one."""
    w = Lent(monkeypatch)
    w.back(0)
    assert w.lend.grow(LENT) == 0
    T, SL, cr = (np.asarray(x) for x in (w.tables.tier_of, w.tables.slot_of, w.tables.cpu_row))
    score, sent = np.tile(np.arange(E_, dtype=np.float64), (L_, 1)) / E_, []
    score[1] += 1.0
    launch = lambda g, tiers, _cr: sent.append((g.moves[0].layer, g.moves[0].expert, g.moves[0].dst_row)) or NS(rows=[(H, g.moves[0].layer, g.moves[0].dst_row)], moves=[], xchg=False, own=False)  # noqa: E731
    st = {}
    n = LH.step(w.bx, score, 0.034, T, SL, cr, np.ones(T.shape, bool), None, host=0, tiers=[H], res={}, launch=launch, most=4, STATS=st)
    assert n == st["lent_fills"] == 4 and [s[0] for s in sent[:3]] == [1, 1, 1] and {s[1] for s in sent[:3]} == {47, 46, 45} and all(s[2] >= BOOT for s in sent)
    w.bx.flights.clear()
