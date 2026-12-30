# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (q4): with V100s among the cards the expert exchange decides EVERY card pair by the one estimate (formhp_promo), not only 5090 <- 3080 -- the order is
5090 > 3080 > V100a > V100b -- and the pair 5090 <-> 3080 goes card to card or not at all there too.

Before, 3080 <-> V100, 5090 <-> V100 and V100a <-> V100b hung at the gain gate of 47293078f9: a move had to repay a measured price. The Qwen's December boots had no gate and
no price either: a round with a move in flight took 0.02 ms longer in the median of 1962 windows, and 626 000 moves led upward from a V100 (arbeit/tausch_preis.py).

  * in the integration rig (the real driver; a 5090, a 3080, a V100) with the gate as in a boot an expert the decode uses leaves the V100 -- MUTANT FLLIPER_FORMHP_PROMO=0: it stays;
  * on the Qwen's five cards (48 x 512) the scan sorts every layer by the estimate, a topic change is followed up from the V100s, and a scan with nothing to do lists no rows;
  * a free row the scan's estimate does not know costs neither the scan nor the exchange (device 23.12.: a TypeError);
  * the direct-only rule asks the group's own ends: 5090 <-> 3080 beside V100s holds, an end on a V100 does not;
  * the 95B's world (5090 + two 3080s) launches exactly what it launched before."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_buffer_swap as BS  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_promo as PM  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

H, P1, P2, CPU, VA, VB = BX.TIER_HOST, 1, 2, BX.TIER_CPU, 4, 5


# -- the real driver: a 5090, a 3080, a V100 ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("promo", ["1", "0"])
def test_an_expert_the_decode_uses_leaves_the_v100_although_no_slope_opens_the_gate(monkeypatch, promo):
    import test_formhp_k46_promo_1221 as K46

    monkeypatch.setenv(PM.ENV_ON, promo)
    monkeypatch.setenv("FLLIPER_FORMHP_PROMO_TRACE", "0")
    BI, rig = K46._rig(monkeypatch)
    rig.bx.gain_gate = True                                                    # the gate as in a boot; no cost recorder here = no slope = closed
    try:
        rig.bx.promo = PM.on()
        rig.settle()
        T = np.asarray(rig.w.mirror.tier_of)
        first, second = np.empty(rig.L, int), np.empty(rig.L, int)
        ex, R = rig.d.executor, np.zeros((rig.L, rig.E))
        for l in range(rig.L):
            on_h, on_v = np.flatnonzero(T[l] == BI.H), np.flatnonzero(T[l] == BI.P2)
            first[l], second[l] = on_v[:2]
            R[l, on_h] = 30.0
            R[l, first[l]], R[l, second[l]] = 60.0, 10.0                      # one V100 expert the hottest of its layer, one between the 5090's and the 3080's
        ex._promo = PM.Counters(rig.L, rig.E, top_k=1)
        PM.estimate_of(ex, ex._promo).observe(R, 64.0)
        rig.heat[:] = 0.0                                                      # the heat says nothing: only the rule can move them
        for _ in range(120):
            rig.heat += 1e-6
            rig.boundary()
        T = np.asarray(rig.w.mirror.tier_of)
        up = [int(T[l, first[l]]) for l in range(rig.L)], [int(T[l, second[l]]) for l in range(rig.L)]
        if promo == "1":
            assert up == ([BI.H] * rig.L, [BI.P1] * rig.L), (up, {k: v for k, v in BX.STATS.items() if k.startswith(("promo", "xchg_gate"))})
        else:
            assert up == ([BI.P2] * rig.L, [BI.P2] * rig.L)                     # MUTANT = the damage: the gate is closed without slopes, nothing leaves the V100
        assert not rig.violations, rig.violations
        rig.finish()
    finally:
        BI.ke.install(None)


# -- the scan on the Qwen's cards ----------------------------------------------------------------------------------------------------------------------------------
class _Cards:
    """``exchange_now`` over plain tables: every launched group lands and flips before the next scan."""

    def __init__(self, monkeypatch, L, E, rows, v100=(), seed=0, gate="1", promo="1"):
        monkeypatch.setenv(PM.ENV_ON, promo)
        monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_GAIN_GATE", gate)
        monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_TAKE_MS", "0")
        self.L, self.E, self.rows, self.v100 = L, E, dict(rows), tuple(v100)
        rng = np.random.default_rng(seed)
        self.T, self.SL = np.empty((L, E), np.int8), np.empty((L, E), np.int64)
        for l in range(L):
            order, at = rng.permutation(E), 0
            for t, n in self.rows.items():
                es = order[at:at + n - 1]                                       # one unoccupied row a layer and card: the buffer row
                self.T[l, es], self.SL[l, es] = t, np.arange(len(es))
                at += n - 1
            assert at == E, (at, E)
        tb = NS(tier_of=self.T, slot_of=self.SL, cpu_row=np.full((L, E), -1))
        self.ex = NS(tables=tb, heat=np.zeros((L, E)), L=L, E=E, tuner=None)
        t3 = tuple(t for t in rows if t not in (H,) + self.v100)

        class Drv:
            def lend_chain(self):
                return NS(t3080=t3, v100=tuple(v100))

        d = Drv()
        d.executor, d.seat_of_tier, d.settings, d.hold, d.room_now = self.ex, {t: i for i, t in enumerate(x for x in rows if x != H)}, NS(hysteresis=0.25, min_gain=4.0, z=3.0), None, None
        d._cap = lambda l, t: self.rows.get(int(t), 0)
        self.bx = BX.BufSwapHost(d, None, {}, v100_tiers=self.v100, host_land=None)
        self.tiers = [H] + list(t3) + list(self.v100)
        self.bx._xchg_inputs = lambda heat=None: {"T": self.T, "SL": self.SL, "heat": None, "usage": None, "tiers": list(self.tiers), "c3": [i for i, t in enumerate(self.tiers) if t in t3],
                                                  "fixed": np.zeros((L, E), bool), "hyst": 0.25, "min_gain": 4.0, "z": 3.0}
        self.groups = []
        self.bx._launch = self._launch
        self.top_k = 10
        self.ex._promo = PM.Counters(L, E, self.top_k)

    def _launch(self, g, tiers, cr):
        f = BX._Flight(gid=len(self.groups), moves=[(m.layer, m.expert, tiers[m.src_card], m.src_row, tiers[m.dst_card], m.dst_row) for m in g.moves])
        f.rows = [(m[4], m[0], m[5]) for m in f.moves]
        self.groups.append(f)
        return f

    def observe(self, R, rows):
        PM.estimate_of(self.ex, self.ex._promo).observe(R, rows)

    @property
    def est(self):
        return PM.estimate_of(self.ex, self.ex._promo).looks

    def scan(self):
        self.ex.heat += 1e-9
        self.bx._xchg_sig = None
        n = self.bx.exchange_now()
        for f in self.bx.flights:
            for l, e, st, sa, dt, da in f.moves:
                assert self.T[l, e] == st and self.SL[l, e] == sa
                assert not ((self.T[l] == dt) & (self.SL[l] == da)).any(), "a load onto a live home"
                assert 0 <= da < self.rows[dt]
            for l, e, st, sa, dt, da in f.moves:
                self.T[l, e], self.SL[l, e] = dt, da
        self.bx.flights = []
        return n

    def share(self, R):
        return {t: float(R[self.T == t].sum() / R.sum()) for t in self.tiers}


#: the Qwen's five cards: 113 / 160 / 155 / 60 / 29 rows a layer with their buffer rows, 512 experts (FORMHP-RESIDENCY k_mean 112.4; the split of the others is this test's own)
QWEN = {H: 113, P1: 160, P2: 155, VA: 60, VB: 29}


def _run(c, R_of, rounds, rows=8):
    hits = {t: 0.0 for t in c.tiers}
    n = 0
    for _ in range(rounds):
        R = R_of(rows)
        for t, v in c.share(R).items():
            hits[t] += v / rounds
        c.observe(R, float(rows))
        n += c.scan()
    return hits, n


def _topics(L, E, seed):
    """Two topics: ``of(k)(rows)`` = the lookups [L, E] of ``rows`` decode rows, every layer by its own Zipf order of the experts."""
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, E + 1) ** 1.1
    p /= p.sum()
    orders = [np.argsort(rng.random((L, E)), axis=1) for _ in range(2)]

    def of(k):
        def rows_of(rows):
            R = np.zeros((L, E))
            for l in range(L):
                R[l, orders[k][l]] = rng.multinomial(rows * 10, p)
            return R
        return rows_of
    return of


def test_the_qwens_five_cards_are_sorted_by_the_estimate_and_a_new_topic_is_fetched_from_the_v100s(monkeypatch):
    L, E = 48, 512
    c = _Cards(monkeypatch, L, E, QWEN, v100=(VA, VB))
    of = _topics(L, E, 1)
    want = of(0)(4000)
    before = c.share(want)
    hits, n = _run(c, of(0), 400)
    after = c.share(want)
    print("\nEXCHANGE-CARDS topic 1: share before", {k: round(v, 3) for k, v in before.items()}, "after 400 rounds", {k: round(v, 3) for k, v in after.items()}, "exchanges", n)
    assert after[H] > 0.75 and after[VA] + after[VB] < 0.06 < before[VA] + before[VB]
    quiet = 0
    while c.scan():                                                             # no new knowledge: the scan ends sorted
        quiet += 1
        assert quiet < 2000
    est = c.est
    for l in range(L):
        for up, lows in ((H, (P1, P2, VA, VB)), (P1, (VA, VB)), (P2, (VA, VB)), (VA, (VB,))):
            on_up, below = est[l][c.T[l] == up], est[l][np.isin(c.T[l], lows)]
            assert below.max() < on_up.min() + (PM.Estimate.MARGIN if up == H else PM.Estimate.LOW_MARGIN), (l, up)
    lists = BX.STATS.get("xchg_row_lists", 0)
    for _ in range(BX.XCHG_EXACT_EVERY - 1):
        assert c.scan() == 0
    assert BX.STATS.get("xchg_row_lists", 0) - lists <= 4 * L                   # one exact scan at most; the others list no rows
    want = of(1)(4000)
    before = c.share(want)
    _run(c, of(1), 400)
    after = c.share(want)
    print("EXCHANGE-CARDS topic 2: share before", {k: round(v, 3) for k, v in before.items()}, "after 400 rounds", {k: round(v, 3) for k, v in after.items()})
    assert after[VA] + after[VB] < 0.5 * (before[VA] + before[VB]) and after[H] > before[H] + 0.2


def test_with_a_closed_gate_the_v100s_keep_what_a_new_topic_needs(monkeypatch):
    """The damage at its worst, on the same routing: the 5090 under the rule, every other pair at a CLOSED gate (a boot without slopes). With the Qwen's slopes and a pair cost of
    0.024 ms (the 95B's, 23.12.) the gate is open and costs one point of the lookups (arbeit/tor_sim.py)."""
    L, E = 24, 512
    got = {}
    for how in ("rule", "gate"):
        c = _Cards(monkeypatch, L, E, QWEN, v100=(VA, VB), seed=3)
        if how == "gate":
            real = PM.pick
            monkeypatch.setattr(PM, "pick", lambda cc, T, mv, up, low, margin=None, _r=real: _r(cc, T, mv, up, tuple(t for t in low if t in (P1, P2))) if up == H
                                else PM.Pick(*[np.zeros(L, x) for x in (int, int, bool, bool, bool)], np.zeros((L, E), bool)))
        of = _topics(L, E, 5)
        got[how] = _run(c, of(0), 400)[0]
        monkeypatch.undo()
    print("\nEXCHANGE-CARDS share of the lookups over 400 rounds of one topic:", {h: {k: round(v, 3) for k, v in g.items()} for h, g in got.items()})
    assert got["rule"][VA] + got["rule"][VB] < 0.6 * (got["gate"][VA] + got["gate"][VB])


def test_a_free_row_the_estimate_does_not_know_neither_loses_the_scan_nor_the_exchange(monkeypatch):
    """Device 23.12.2026: "FORMHP-BUFSWAP after_launch raised (TypeError: 'NoneType' object is not subscriptable)". A card without a free row by the scan's estimate, with one in
    the tables: the body behind the rule ranked by the heat, which a scan under the rule does not read -- the whole scan was lost, for every layer behind that one too."""
    L, E = 6, 512
    c = _Cards(monkeypatch, L, E, QWEN, v100=(VA, VB), seed=11)
    real = c.bx._caps_now
    monkeypatch.setattr(c.bx, "_caps_now", lambda *a, **k: real(*a, **k) - 1)       # the estimate counts one row less than there is, on every card and layer
    before = BX.STATS.get("promo_est_low", 0)
    of = _topics(L, E, 13)
    want = of(0)(4000)
    v0 = c.share(want)
    _hits, n = _run(c, of(0), 300)
    v1 = c.share(want)
    assert BX.STATS.get("promo_est_low", 0) > before and n > 0
    assert v1[H] > 0.7 > v0[H] and v1[VA] + v1[VB] < 0.08, (v0, v1)


# -- the direct way, asked of the group -----------------------------------------------------------------------------------------------------------------------------
def _swap(src, dst):
    return BS.Group(layer=0, moves=[BS.Move(0, 5, src, 0, dst, 1), BS.Move(0, 6, dst, 1, src, 0)], heat=1.0)


@pytest.mark.parametrize("g,T,want", [
    (_swap(1, 0), [[H, P1, P2, VA]], True),                                     # 5090 <-> 3080 beside V100s: card to card or not at all
    (_swap(3, 0), [[H, P1, P2, VA]], False),                                    # 5090 <-> V100a: from the rings (another form)
    (_swap(3, 1), [[H, P1, P2, VA]], False),                                    # 3080 <-> V100a
    (_swap(1, 0), [[H, P1, CPU, VA]], False),                                   # experts in host RAM: as before
])
def test_direct_only_holds_for_the_5090_and_the_3080s_beside_v100s(monkeypatch, g, T, want):
    monkeypatch.delenv("FLLIPER_FORMHP_BUFSWAP_DIRECT_ONLY", raising=False)
    b = BX.BufSwapHost.__new__(BX.BufSwapHost)
    b.v100, b.drv = {VA, VB}, NS(executor=NS(tables=NS(tier_of=np.asarray(T, np.int8))), commit_ev_stats={})
    assert b._direct_only(g, [H, P1, P2, VA, VB]) is want


# -- the 95B's world -------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_95bs_cards_launch_what_they_launched(monkeypatch):
    """Two 3080s below the 5090: the only card that has a slower one is the 5090, its candidates are the 3080s' -- the picks of before, one a scan."""
    L, E, rows = 28, 512, {H: 132, P1: 192, P2: 191}
    asked = []
    real = PM.pick
    monkeypatch.setattr(PM, "pick", lambda c, T, mv, up, low, margin=None: asked.append((int(up), tuple(low), margin)) or real(c, T, mv, up, low, margin))
    c = _Cards(monkeypatch, L, E, rows)
    of = _topics(L, E, 7)
    _run(c, of(0), 60)
    assert set(asked) == {(H, (P1, P2), None)} and len(asked) == 60 and c.groups
    for f in c.groups:
        assert {m[2] for m in f.moves} | {m[4] for m in f.moves} <= {H, P1, P2} and any(m[4] == H for m in f.moves)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
