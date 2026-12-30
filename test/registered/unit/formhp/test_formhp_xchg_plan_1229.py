# SPDX-License-Identifier: Apache-2.0
"""One scan of the exchange of experts, decided in one call (formhp_xchg_plan): the orders are those of the steps it stands for, and they are given out as the steps give them.

The steps are asked themselves: their verdicts are functions of their own (formhp_ram_rule.verdict_numpy, formhp_heat_order.straight_pairs / best, formhp_promo.pick_numpy), put together here in the order the scan
takes them (:func:`_steps`); and whole lives of the played cards go both ways, every row's bytes looked at behind every round."""

from __future__ import annotations

import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace as NS

import numpy as np
import pytest
import test_formhp_lent_heat as TL
import test_formhp_ram_rule_1225 as TR
from test_formhp_ram_rule_1225 import C, H, P1, P2, V1, V2, _clean  # noqa: F401
from test_formhp_xchg_cheaper_1229 import Crossing, _AtOnce, _Clock, _reset

from flliper.srt import formhp_graph_window as GW
from flliper.srt import formhp_lend_rows as LR
from flliper.srt.layers.moe import formhp_buffer_swap as BS
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_heat_order as HO
from flliper.srt.layers.moe import formhp_promo as PM
from flliper.srt.layers.moe import formhp_ram_rule as RR
from flliper.srt.layers.moe import formhp_xchg_batch as XB
from flliper.srt.layers.moe import formhp_xchg_plan as XP
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

CODES, CHAIN, LENT_CODE, OF_LENT = [H, P1, P2, V1, V2], 3, 9, 100


@pytest.fixture(autouse=True)
def _library(monkeypatch):
    assert PM._native_lib(wait=True) is not None, PM._NATIVE["why"]
    monkeypatch.setitem(LR._INSTALLED, "lend", None)
    monkeypatch.delenv(XP.ENV, raising=False)


# ------------------------------------------------------------------------------------------------------------------------------------------ the orders
def _any_state(rng, L, E, wide, lends):
    """Some layers of a server, everything that can be in the way of an exchange here and there; the ranks in sixteenths, so that many are equal."""
    U, caps = len(CODES), np.array([8 if E < 100 else 20, 7, 6, 5, 5])       # (with 15 lent rows a layer takes more experts out of RAM than one look at them has kept)
    T, SL, cr = np.full((L, E), C, np.uint8), np.full((L, E), -1, np.int32 if wide else np.int16), np.full((L, E), -1, np.int32)
    first_lent = np.full(L, 5, np.int32)
    for l in range(L):
        who, back = rng.permutation(E).tolist(), lends and rng.random() < 0.2      # (``back``: a prompt has just had the lent rows)
        for u, t in enumerate(CODES):
            for r in range(caps[u]):
                if rng.random() < (0.1 if back and u == 0 and r >= first_lent[l] else 0.93 if r < caps[u] - 1 else 0.35):
                    e = who.pop()
                    T[l, e], SL[l, e] = t, r
        for r, e in enumerate(who):
            cr[l, e] = r
        if rng.random() < 0.1:
            e = int(np.flatnonzero(T[l] == H)[0]) if (T[l] == H).any() else 0
            T[l, e] = LENT_CODE if T[l, e] == H else T[l, e]
    movable, lent = rng.random((L, E)) < 0.9, None
    if lends:
        there = (T == H) & (SL >= first_lent[:, None])
        lent = there & (rng.random((L, E)) < 0.8)
        movable &= ~there
    movable &= T != LENT_CODE
    n = int(rng.integers(0, 6))
    ready = np.full((L, U), -1, np.int32)
    for l in range(L):
        for u, t in enumerate(CODES):
            here = np.flatnonzero(T[l] == t)
            if here.size and rng.random() < 0.3:
                ready[l, u] = rng.choice(here) if rng.random() < 0.8 else rng.integers(0, E)
    straight, need = np.zeros((U, U), bool), np.zeros((U, U))
    straight[CHAIN:, 1:CHAIN] = rng.random((U - CHAIN, CHAIN - 1)) < 0.85
    need[:] = rng.choice([0.06, 0.13, 0.25, 0.5], (U, U))
    return dict(T=T, SL=SL, cr=cr, score=rng.integers(0, 17, (L, E)) / 16.0 * np.where(T == C, rng.choice([0.0, 0.3, 0.6]), 1.0), movable=movable, lent=lent, codes=CODES, lent_code=LENT_CODE, rank=[0, 1, 1, 2, 3 if rng.random() < 0.7 else 2],
                cap=np.tile(caps, (L, 1)), first_lent=first_lent if lends else None, cell=rng.integers(0, L * U, n).tolist(), row=rng.integers(-1, 9, n).tolist(), busy=rng.random((L, U)) < 0.1, ready=ready,
                over=rng.random(L) < 0.15, past=rng.random(L) < 0.2, straight=straight, need=need, margin=0.034, pick_margin=0.034, lead=0.07, chain=CHAIN, begin=int(rng.integers(0, L)), most=int(rng.choice([2, 5, 72])),
                late=bool(rng.random() < 0.7), parity=int(rng.integers(0, 2)), halves=bool(straight.any()), straight_most=int(rng.choice([1, 16])), best_most=8)


def _steps(*, T, SL, cr, score, movable, lent, codes, lent_code, rank, cap, first_lent, cell, row, busy, ready, over, past, straight, need, margin, pick_margin, lead, chain, begin, most, late, parity, halves,
           straight_most, best_most):
    """What the steps would order, one behind the other: (orders, layers for the steps, open, wanted, info)."""
    S, M, (L, E), U = score, movable.copy(), T.shape, len(codes)
    rows = {(l, u): set(range(cap[l, u])) - set(SL[l][(T[l] == t) | ((T[l] == lent_code) if u == 0 else False)].tolist()) for l in range(L) for u, t in enumerate(codes)}
    for i, r in zip(cell, row):
        rows[(i // U, i % U)].discard(r)
    cut = np.full(L, 10 ** 6) if first_lent is None else first_lent
    own = lambda l: sorted(r for r in rows[(l, 0)] if r < cut[l])
    lents = lambda l: sorted(r for r in rows[(l, 0)] if r >= cut[l])
    free = lambda l, u: len(own(l)) if u == 0 else len(rows[(l, u)])
    out, info, over, left = [], [-1, 0, 0, 0, 0, 0], over.copy(), np.zeros(L, bool)
    roomy = [any(free(l, u) > 1 for u in range(1, chain)) for l in range(L)]
    info[5] = sum(roomy)
    rule = PM.ByShare(L, E).now(S, pick_margin)
    pk = PM.pick_numpy(rule, T, M, codes[0], codes[1:chain])
    est0 = [len(rows[(l, 0)]) for l in range(L)]
    wants = np.where(pk.ok, T[np.arange(L), pk.hot].astype(np.int64), -1)

    def go(l, e):
        M[l, e] = False

    if lent is not None:
        one = np.array([len(own(l)) == 1 for l in range(L)]) & ~busy[:, 0]
        first = RR.verdict_numpy(S, S, T, M, [H], one[:, None], margin, C)[0][:, 0]
        for l in np.flatnonzero(first >= 0):
            M[l, first[l]] = False
        fill, n = [min(len(lents(l)), len(rows[(l, 0)]) - 1) for l in range(L)], 0
        ram = {l: np.flatnonzero(M[l] & (T[l] == C) & (cr[l] >= 0)) for l in range(L) if fill[l] > 0}
        for l in sorted((l for l in ram if ram[l].size), key=lambda l: -float(S[l][ram[l]].max())):
            for r, e in zip(lents(l)[: fill[l]], ram[l][np.argsort(-S[l][ram[l]], kind="stable")].tolist()):
                if n < most:
                    out.append((XP.FILL, l, e, -1, cr[l, e], 0, r, -1, -1, -1, -1, -1)), go(l, e), rows[(l, 0)].remove(r)
                    n += 1
        them = T.copy()
        them[lent] = OF_LENT
        hot, cold = RR.verdict_numpy(S, S, them, M | lent, [OF_LENT], np.array([f <= 0 for f in fill])[:, None], margin, C)
        for l in np.flatnonzero(hot[:, 0] >= 0):
            out.append((XP.OUT, l, -1, -1, -1, -1, -1, cold[l, 0], 0, SL[l, cold[l, 0]], -1, -1))
        for l in np.flatnonzero(first >= 0):
            M[l, first[l]] = True
    n_free = np.array([[free(l, u) for u in range(U)] for l in range(L)])
    open_ = (n_free == 1) & ~busy
    hot, cold = RR.verdict_numpy(S, S, T, M, codes, open_, margin, C)
    for l, u in zip(*np.nonzero((n_free > 1) & ~busy)):                      # (a V100 with a free place besides its own row takes the hottest in RAM, whoever lives there)
        there = [e for e in np.flatnonzero(M[l] & (T[l] == C)).tolist() if e not in hot[l]]
        if u >= chain and there:
            hot[l, u] = max(there, key=lambda e: (S[l, e], -e))
    full, wanted, ups, ended = (n_free <= 0) & ~busy & (cold >= 0), hot >= 0, 0, False
    for l in ((begin + i) % L for i in range(L)):
        if not (full[l] | wanted[l]).any():
            continue
        if late and ups >= most:
            info[0], ended = l, True
            break
        for u, t in enumerate(codes):
            h, c = int(hot[l, u]), int(cold[l, u])
            if h >= 0:
                r = (own(l) if u == 0 else sorted(rows[(l, u)]))[0]
                beside = late and c >= 0 and M[l, c] and n_free[l, u] == 1
                out.append((XP.LOAD, l, h, -1, cr[l, h], u, r, c if beside else -1, u if beside else -1, SL[l, c] if beside else -1, -1, -1))
                go(l, h), rows[(l, u)].remove(r)
                ups += 1
                over[l] |= u < chain
            elif full[l, u]:
                e = int(ready[l, u])
                if e >= 0 and M[l, e] and T[l, e] == t:
                    out.append((XP.DEMOTE, l, -1, -1, -1, -1, -1, e, u, SL[l, e], -1, -1)), go(l, e)
                    over[l] |= u < chain
                else:
                    out.append((XP.AWAY, l, -1, -1, -1, -1, -1, c, u, SL[l, c], -1, -1))
    at = {t: u for u, t in enumerate(codes)}
    if not ended:
        ts, ss, ok = codes[1:chain], codes[chain:], open_ & ~wanted
        look = np.array([l for l in range(L) if l % 2 != parity])
        pairs = HO.straight_pairs(S[look], T[look], M[look], ts, ss, np.stack([ok[look, at[t]] & (wants[look] != t) for t in ts], 1), np.stack([ok[look, at[t]] for t in ss], 1), straight[chain:, 1:chain], lead)
        info[3] = len(pairs)
        for p in pairs[:straight_most]:
            l, s, f = int(look[p.layer]), at[p.slow], at[p.fast]
            assert len(rows[(l, s)]) == len(rows[(l, f)]) == 1
            a, b = rows[(l, f)].pop(), rows[(l, s)].pop()
            out.append((XP.STRAIGHT, l, p.hot, s, SL[l, p.hot], f, a, p.cold, f, SL[l, p.cold], s, b)), go(l, p.hot), go(l, p.cold)
        if 2 * ups < most:
            look, n = np.arange(parity if halves else 0, L, 2 if halves else 1), 0
            ways = {(codes[i], codes[j]) for i in range(U) for j in range(U) if straight[i, j]}
            for p in HO.best(S[look], T[look], M[look], codes, rank, set(codes[chain:]), lambda s, f: need[at[s], at[f]], past[look], ways):
                l, s, f = int(look[p.layer]), at[p.slow], at[p.fast]
                if not over[l] and n < best_most:
                    out.append((XP.BEST, l, p.hot, s, SL[l, p.hot], f, -1, p.cold, f, SL[l, p.cold], s, -1))
                    n += 1
    for l in range(L):
        if over[l]:
            continue
        if roomy[l]:                                                         # (a 3080 with a free place besides its own row)
            left[l] = True
            continue
        a, b, ok = own(l), lents(l), bool(pk.ok[l])
        if ok and not a and b and (T[l] == C).any():
            ok = False                                                       # (formhp_lent_heat.own_rows_only)
        if est0[l] <= 0:
            left[l] = True
        elif est0[l] == 1 and not ok:
            info[1 if pk.has_c[l] else 2] += 1
        else:
            info[4] += 1
            if len(a) + len(b) != 1 or (est0[l] > 1 and b):
                left[l] = True
            elif not ok:
                info[1 if pk.has_c[l] else 2] += 1
            else:
                assert M[l, pk.hot[l]] and M[l, pk.cold[l]]                  # (nobody has taken either)
                h, c = int(pk.hot[l]), int(pk.cold[l])
                u = at[int(T[l, h])]
                r = sorted(rows[(l, u)])
                out.append((XP.PAIR, l, h, u, SL[l, h], 0, (a + b)[0], c, 0, SL[l, c], u, r[0]) if r else (XP.NO_ROW, l, h, u, SL[l, h], 0, -1, c, 0, SL[l, c], u, -1))
    return [tuple(int(v) for v in o) for o in out], left, open_, wanted, info


@pytest.mark.parametrize("lends", [False, True], ids=["", "rows lent"])
@pytest.mark.parametrize("E, wide", [(40, False), (64, True), (130, False)])
def test_the_orders_of_one_call_are_those_of_the_steps(lends, E, wide):
    rng, seen, ended = np.random.default_rng(E + lends), {k: 0 for k in range(9)}, 0
    for i in range(120):
        x = _any_state(rng, 11, E, wide, lends)
        keep = {k: v.copy() for k, v in x.items() if isinstance(v, np.ndarray)}
        orders, left, open_, wanted, info = XP.decide(**x)
        want = _steps(**x)
        assert [tuple(o) for o in orders.tolist()] == want[0], i
        assert np.array_equal(left, want[1]) and np.array_equal(open_, want[2]) and np.array_equal(wanted, want[3]) and info == want[4], (i, info, want[4])
        assert all(np.array_equal(x[k], v) for k, v in keep.items())         # (nothing the caller has is written into)
        for o in want[0]:
            seen[o[0]] += 1
        ended += want[4][0] >= 0
    assert all(seen[k] > 5 for k in range(9) if lends or k not in (XP.FILL, XP.OUT)) and ended > 5, (seen, ended)


def test_what_the_call_does_not_take_is_refused(monkeypatch):
    x = _any_state(np.random.default_rng(1), 4, 40, False, True)
    assert XP.decide(**x) is not None
    for k, v in (("T", x["T"].astype(np.int64)), ("SL", x["SL"].astype(np.int64)), ("movable", x["movable"][:, ::-1]), ("codes", [H, P1, P2, V1, C]), ("codes", [H, P1, P1, V1, V2]), ("lent_code", P1), ("cell", [4 * 5]), ("chain", 6),
                 ("first_lent", None)):
        assert XP.decide(**{**x, k: v, **({"row": [0]} if k == "cell" else {})}) is None, k
    with monkeypatch.context() as mp:
        mp.setattr(PM, "native_on", lambda: False)
        assert XP.decide(**x) is None
    with monkeypatch.context() as mp:                                        # (a library whose table of arguments is another one)
        lib = PM._native_lib()
        mp.setitem(PM._NATIVE, "lib", NS(formhp_xchg_plan_size=lambda: lib.formhp_xchg_plan_size() + 8, formhp_xchg_plan=lib.formhp_xchg_plan))
        assert XP.decide(**x) is None


# ------------------------------------------------------------------------------------------------------------------------------------------ whole lives
class Lending(TL.Lent):
    """Rows of the 5090 lent, and the 5090 copies between its rows and the 3080s' itself."""

    def __init__(self, mp):
        super().__init__(mp)
        tier = {s: t for t, s in TR.SEAT.items()}

        def cross(seat, items, blocks, down):
            for l, _e, a, _l, b in items:
                l, a, b = int(l), int(a), int(b)
                mine, theirs = self.host[l].w13, self.cards[(l, tier[int(seat)])]
                if down:
                    theirs[b] = mine[a].numpy()[:4].view(np.int32)[0]
                else:
                    mine[b].numpy()[:4].view(np.int32)[0] = theirs[a]
            return 1

        three = (TR.SEAT[P1], TR.SEAT[P2])
        paths = NS(ok=lambda reader, source: False, takes=lambda a, b: False, gbps={}, layouts={}, off=set(), writes_off=set())
        mp.setattr(self.bx, "_p2p_ctx", lambda: (NS(paths=paths, has_seat=lambda s: s in three, cross_async=cross, cross_note=lambda *a: 0), self.host))
        from flliper.srt.layers.moe import formhp_swap_engine as SE

        for name, says in (("async_done", True), ("async_wait", True), ("async_release", None), ("async_info", {})):
            mp.setattr(SE, name, lambda _h, says=says: says)
        for p in self.peers:
            p.rings[LN.RING_P2P_BOOK] = self.flat[:0]

    def _card(self, tier, l, r, b, rid):
        return None if int(rid) == LN.RING_P2P_BOOK else super()._card(tier, l, r, b, rid)      # (a row the 5090 has written is booked by a command without bytes)


def _life(mp, make, rounds, seed, beside, kv=None, topics=((24, 44), (4, 24), (14, 40)), each=None):
    """Three topics through the exchange. -> ([round] who set out: every move, in no order; the tables at the end; how many scans one call decided; the world)."""
    mp.setenv("FLLIPER_FORMHP_RAM_COPY_THREAD", "0")
    mp.setenv(PM.RULE_ENV, "share")
    mp.setattr(GW, "tick_beside", lambda: beside)
    w, rng, clock, seen, out = make(mp), np.random.default_rng(seed), _Clock(), set(), []
    mp.setattr(time, "monotonic", clock)
    w.bx.cpu_first_budget_s = w.bx.take_budget_s = 0.0
    w.bx._promo_budget.per_scan = lambda n: 64
    w.bx._ram_rf.pool = _AtOnce()
    L, E = np.asarray(w.tables.tier_of).shape
    keep = []
    for a, b in topics:
        for i in range(rounds):
            clock.next()
            R = np.zeros((L, E))
            for l in range(L):
                R[l, rng.choice(np.arange(a, b), 8, replace=False)] = 1.0
                R[l, rng.integers(0, E, 2)] += 1.0
            if kv is not None:
                kv(w, i)
            w.ex.heat += 1e-6
            w.round(R)
            new = [f for f in w.bx.flights + w.bx.switched if id(f) not in seen]
            for f in new:
                seen.add(id(f)), keep.append(f)
            out.append(sorted(tuple(map(int, m)) for f in new for m in f.moves))
            if each is not None:
                each(w)
    return out, [np.asarray(x).copy() for x in (w.tables.tier_of, w.tables.slot_of, w.tables.cpu_row)], BX.STATS.get("xchg_one_call", 0), w


def _both(monkeypatch, make, **k):
    before, got = dict(BX.STATS), []
    for how in ("1", "0"):
        _reset(before)
        BX.STATS["xchg_one_call"] = 0
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(LR._INSTALLED, "lend", None)
            mp.setattr(LR.LendRows, "_book", lambda self: None)
            mp.setenv(XP.ENV, how)
            got.append((*_life(mp, make, **k), dict(BX.STATS)))
    _reset(before)
    return got


def _long(make):
    """What runs beside every scan takes three usual rounds (a wide round that reads a prompt): more orders, and the pairs of every layer."""
    def made(mp):
        from flliper.srt import formhp_graph_window as GW

        mp.setitem(GW.BESIDE, "s", 3.01 * GW.USUAL_ROUND_S)
        return make(mp)

    return made


@pytest.mark.parametrize("make", [Crossing, Lending, _long(Crossing), _long(Lending)], ids=["card to card", "rows lent", "card to card, long rounds", "rows lent, long rounds"])
@pytest.mark.parametrize("beside", [True, False], ids=["the tick beside the round", ""])
@pytest.mark.parametrize("seed", [3, 4])
def test_the_same_experts_change_places_in_every_round(monkeypatch, make, beside, seed):
    """GREEN with the switch off as well: that is the way of before."""
    a, b = _both(monkeypatch, make, rounds=40, seed=seed, beside=beside)
    assert a[2] > 40 and b[2] == 0, (a[2], b[2])
    assert sum(map(len, a[0])) == sum(map(len, b[0])) > 150
    for i, (x, y) in enumerate(zip(a[0], b[0])):
        assert x == y, i
    assert all(np.array_equal(x, y) for x, y in zip(a[1], b[1]))
    for k in ("ram_promotes", "ram_promotes_v100", "ram_demotes", "ram_outs_beside", "lent_fills", "lent_outs", "order_pairs", "order_straight", "order_due", "order_copies", "promo_launched", "xchg_launched", "xchg_no_buffer",
              "switched_moves"):
        assert a[4].get(k, 0) == b[4].get(k, 0), k


@pytest.mark.parametrize("seed", [3, 4])
def test_while_a_card_is_out_the_steps_decide_and_nobody_s_way_back_is_a_row_that_goes(monkeypatch, seed):
    """A card leaves the running server and comes back (formhp_later_rows): meanwhile every other RAM row of a layer is one that will be gone. Nobody comes into a lent row out of one of those, whichever way is switched
    on, and the same experts change places in every round. Without a word to the one call it would decide by its one ``movable``, and take the hottest from wherever he lies."""
    from flliper.srt.layers.moe import formhp_later_rows as LA

    calls = []

    def kv(w, _i):
        n = w.__dict__["n_kv"] = w.__dict__.get("n_kv", -1) + 1
        if n == 0:
            w.d.cpu_rows_passing = LA.Passing()
            calls.append([])
        used = {(l, r) for (t, l), rows in w.lend.standby_rows().items() if t == C for r in rows}
        rows = {l: [r for r in range(1, len(w.d.store.cpu[l]), 2) if (l, r) not in used] for l in w.d.store.cpu}
        if n in (30, 90):
            for l in rows:
                w.d.cpu_rows_passing.note(l, rows[l], True)
            assert min(len(r) for r in w.d.cpu_rows_passing.values()) > 4
        if n in (60, 110):
            for l in list(w.d.cpu_rows_passing):
                w.d.cpu_rows_passing.note(l, list(w.d.cpu_rows_passing[l]), False)
            assert not w.d.cpu_rows_passing
        calls[-1].append(BX.STATS.get("xchg_one_call", 0))

    def each(w):
        used = {(l, r) for (t, l), rows in w.lend.standby_rows().items() if t == C for r in rows}
        assert not used & {(l, r) for l, rows in w.d.cpu_rows_passing.items() for r in rows}, "a prompt would send him back onto a row without memory"

    a, b = _both(monkeypatch, Lending, rounds=40, seed=seed, beside=True, kv=kv, each=each)
    one, steps = calls
    assert one[30] > 20 and one[60] == one[31] and one[89] > one[61] + 20 and one[110] == one[91] and one[-1] > one[111] and steps[-1] == 0, one
    for i, (x, y) in enumerate(zip(a[0], b[0])):
        assert x == y, i
    assert all(np.array_equal(x, y) for x, y in zip(a[1], b[1])) and sum(map(len, a[0][30:60])) > 20


def test_a_layer_whose_5090_has_another_number_of_rows_is_the_steps(monkeypatch):
    """The K/V takes the last row of a layer's 5090, and gives one more to another: the steps look at these layers, one call decides the others."""
    def kv(w, i):
        T, S = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of)
        for l in range(T.shape[0]):
            k = w.caps[(l, H)]
            taken = {int(r) for f in w.bx.flights + w.bx.switched for t, q, r in f.rows if (int(t), int(q)) == (H, l)}
            if i % 7 == 3 and not ((T[l] == H) & (S[l] == k - 1)).any() and k - 1 not in taken and k > 2:
                w.caps[(l, H)] = k - 1
            elif i % 7 == 5 and k < int(w.host[l].w13.shape[0]):
                w.caps[(l, H)] = k + 1

    def make(mp):
        mp.setattr(BX.BufSwapHost, "cpu_first_now", lambda self: 0)          # (who comes into a place that a restore has left free: behind one call a round later, test_who_looks_for_a_free_home_on_a_3080)
        return Crossing(mp)

    a, b = _both(monkeypatch, make, rounds=40, seed=5, beside=True, kv=kv)
    assert a[2] > 60 and a[4].get("xchg_buffer_restores", 0) == b[4].get("xchg_buffer_restores", 0) > 0
    for i, (x, y) in enumerate(zip(a[0], b[0])):
        assert x == y, i


def test_a_layer_whose_3080_has_a_free_place_is_the_steps_and_no_other(monkeypatch):
    """Now and then a 3080 has a place more in some layer: the steps bring somebody there, one call decides the rest of the scan. RED before: every such scan was the steps', on the cards up to every second one with many
    questions."""
    def kv(w, i):
        n = w.__dict__["n_kv"] = w.__dict__.get("n_kv", -1) + 1
        if n % 6 == 3:
            cell = (n // 6 % 3, (P1, P2)[n // 18 % 2])
            w.caps[cell] += 1
            w.cards[cell] = np.concatenate([w.cards[cell], np.zeros(1, np.int32)])

    def make(mp):
        mp.setattr(BX.BufSwapHost, "cpu_first_now", lambda self: 0)          # (as above)
        return Crossing(mp)

    a, b = _both(monkeypatch, make, rounds=40, seed=6, beside=True, kv=kv)
    assert a[2] > 110 and a[4].get("xchg_up_free", 0) == b[4].get("xchg_up_free", 0) > 10, (a[2], a[4].get("xchg_up_free"), b[4].get("xchg_up_free"))
    for i, (x, y) in enumerate(zip(a[0], b[0])):
        assert x == y, i
    assert all(np.array_equal(x, y) for x, y in zip(a[1], b[1]))


# ------------------------------------------------------------------------------------------------------------------------------------------ where it does not decide
def _one_scan(mp, make=Crossing, rounds=12, **k):
    """(a world in the middle of a topic, a function that runs one scan and says whether one call decided it)."""
    *_x, w = _life(mp, make, rounds=rounds, seed=3, beside=True, topics=((24, 44),), **k)

    def scan(turns=1):
        n, k = BX.STATS.get("xchg_one_call", 0), w.bx.__dict__.get("_order_n", 0)
        w.bx._xchg_sig, w.bx._xchg_more = None, True
        w.bx.exchange_now()
        w.check()
        assert w.bx.__dict__.get("_order_n", 0) - k == turns                  # (the pairs with a V100 look at every other layer in turn, whoever decides)
        return BX.STATS.get("xchg_one_call", 0) - n == 1
    return w, scan


def test_where_the_steps_decide(monkeypatch):
    w, scan = _one_scan(monkeypatch)
    assert scan()
    bx = w.bx
    for what, how in (("the switch", lambda mp: mp.setenv(XP.ENV, "0")), ("two buffer rows", lambda mp: mp.setattr(BS, "BUFFER_ROWS", 2)), ("the looks rank", lambda mp: mp.setenv(RR.RULE_ENV, "looks")),
                      ("Basalt's counters for the 5090", lambda mp: mp.setenv(PM.RULE_ENV, "looks")), ("no straight way to a 3080", lambda mp: mp.setattr(bx, "_p2p_ctx", lambda: None)),
                      ("no exchange with the RAM", lambda mp: mp.setattr(bx._ram_rf, "on", False)), ("one group a layer", lambda mp: mp.setenv(XB.ENV_ON, "0")),
                      ("a share of the round for the 5090's launches", lambda mp: mp.setattr(bx._promo_budget, "per_scan", lambda n: 1)),
                      ("the V100s in the chain", lambda mp: mp.setattr(BX, "_chain_of", lambda d: NS(t3080=(P1, P2), v100=(V1, V2)))),
                      ("a card is out, its experts live in rows that go again", lambda mp: mp.setattr(w.d, "cpu_rows_passing", {0: {7}}, raising=False)),
                      ("no library", lambda mp: mp.setattr(PM, "native_on", lambda: False))):
        with monkeypatch.context() as mp:
            how(mp)
            assert not scan(turns=0 if what in ("no exchange with the RAM", "the V100s in the chain") else 1), what
        assert scan(), what
    monkeypatch.setattr(w.d, "cpu_rows_passing", {}, raising=False)           # (a server whose cards can go, and all of them are there)
    assert scan()
    T, S = np.asarray(w.tables.tier_of), np.asarray(w.tables.slot_of)
    here = np.flatnonzero(T[1] == P1)
    was = T[1][here].copy(), S[1][here].copy()

    def left():
        got = XP.scan(bx, BX.STATS, BX._Flight, BX._Load, T=T, SL=S, cr=np.asarray(w.tables.cpu_row), movable=np.zeros(T.shape, bool), tiers=[H, P1, P2], order=[0, 1, 2], rank=[0, 1, 1], res=BX.OwnRows({}), xl=set(), gated=False,
                      launch=None)
        assert got[:2] == (0, 0)
        return [False] * TR.L_ if got[3] is None else got[3].tolist()
    one = left()
    assert not one[1]
    T[1][here], S[1][here] = LENT_CODE + 1, -1                                # a 3080 with free places besides its buffer row
    w.tables.gen += 1
    assert left() == [one[0], True, one[2]] and not bx._no_room, "(that layer alone is looked at one by one)"
    T[1][here], S[1][here] = was


@pytest.mark.parametrize("card", [P1, P2, V1, V2])
def test_a_card_without_a_row_is_offered_to_nobody(monkeypatch, card):
    """A card that leaves (CascadeSwapDriver.set_peer_row_bound: no row in any layer) while its experts are still there, in the middle of the second topic: from that scan on nobody sets out for it, the others go on."""
    n = [0, 0]

    def bound(w, _i):
        n[0] += 1
        if n[0] == 45:
            w.caps.update({(l, card): 0 for l in range(w.L)})
            w.d._spare_gen, n[1] = int(getattr(w.d, "_spare_gen", 0)) + 1, BX.STATS.get("xchg_one_call", 0)

    before = dict(BX.STATS)
    out, _tables, calls, _w = _life(monkeypatch, Crossing, rounds=40, seed=3, beside=True, kv=bound)
    _reset(before)
    to = lambda rounds: [m[4] for r in rounds for m in r]                     # noqa: E731
    assert calls - n[1] > 60 and to(out[:44]).count(card) > 5 and to(out[44:]).count(card) == 0
    assert all(to(out[44:]).count(t) > 5 for t in (H, P1, P2, V1, V2) if t != card)


def test_a_scan_the_steps_decide_says_nothing_of_free_homes_on_a_3080(monkeypatch):
    """A scan of a tick asks nobody first (:meth:`BufSwapHost.after_launch` does, and forgets the answer): what one call has seen a scan ago is not true any more when the steps have been at the rows."""
    w, scan = _one_scan(monkeypatch)
    assert scan() and w.bx._no_room is True
    monkeypatch.setenv(XP.ENV, "0")
    assert not scan() and w.bx._no_room is False


def test_what_the_call_is_told_of_what_is_under_way_and_where_the_next_scan_begins(monkeypatch):
    w, scan = _one_scan(monkeypatch)
    bx, told, turns = w.bx, {}, []
    rf, real = bx._ram_rf, XP.decide
    bx.flights, bx.switched = [f for f in (BX._Flight(gid=1, moves=[(0, 1, C, 7, P1, 2), (1, 2, V1, 1, C, 9)], t0=0.0, xchg=True),)], []
    never = NS(done=lambda: False)
    rf.run.clear(), rf.done.clear()
    rf.run[(2, P2)], rf.run[(1, P1 + HO.UP)], rf.done[(0, V2)] = (5, 3, never, 0.0), (6, 4, never, 0.0), 11
    monkeypatch.setattr(HO, "due", lambda *a, **k: turns.append(1) or 0)
    bx._order_plans = {2: HO.Pair(2, 1, V1, 2, H, 0.5)}

    def decide(**k):
        told.update(k)
        got = real(**k)
        return None if got is None else (got[0][:0], *got[1:4], [end[0], *got[4][1:]])
    monkeypatch.setattr(XP, "decide", decide)
    for end in ([-1], [2]):                                                   # (the RAM's step went through; it was cut short at layer 2)
        bx._ram_l0 = 0
        assert scan() and told["begin"] == 0 and bx._ram_l0 == max(end[0], 0)
        busy = np.zeros((TR.L_, 5), bool)
        busy[0, CODES.index(P1)] = busy[1, CODES.index(V1)] = busy[2, CODES.index(P2)] = True
        assert np.array_equal(told["busy"], busy) and told["ready"][0, CODES.index(V2)] == 11 and np.count_nonzero(told["ready"] >= 0) == 1
        assert told["over"].tolist() == [True, True, False] and told["codes"] == CODES and told["chain"] == 3
    assert turns == [1]                                                       # (.. then nothing is done for the pairs that wait, as in the steps)
    bx.flights, bx._order_plans = [], {}
    rf.run.clear(), rf.done.clear()


def test_who_looks_for_a_free_home_on_a_3080(monkeypatch):
    """The step in front of the exchange that brings experts out of RAM into free places looks at the rows of all cards; where one call has just seen that there are none, the next boundary goes without it, once."""
    w, _scan = _one_scan(monkeypatch)
    bx, asked = w.bx, []
    monkeypatch.setattr(BX.BufSwapHost, "cpu_first_now", lambda self: asked.append(1) or 0)
    monkeypatch.setattr(BX.BufSwapHost, "collect", lambda self: [])

    def boundary():
        n = len(asked)
        bx._scan_due, bx._switch_due, bx._xchg_sig, bx._xchg_more = True, False, None, True
        bx.after_launch()
        return len(asked) - n
    bx._no_room = False
    assert [boundary() for _ in range(4)] == [1, 0, 0, 0]
    w.d.cpu_first_from = {V1}                                                 # (a V100 that was away has come back empty: its places are found by that look alone)
    assert [boundary() for _ in range(3)] == [0, 1, 1]
    w.d.cpu_first_from = {}
    assert [boundary() for _ in range(3)] == [1, 0, 0]
    monkeypatch.setenv(XP.ENV, "0")
    assert [boundary() for _ in range(3)] == [0, 1, 1]
    monkeypatch.delenv(XP.ENV)
    real = XP.decide
    monkeypatch.setattr(XP, "decide", lambda **k: (*(got := real(**k))[:4], [*got[4][:5], 1]))      # (a 3080 with a free place)
    assert [boundary() for _ in range(3)] == [1, 1, 1]


def test_a_call_that_fails_ends_its_scan_and_the_next_one_goes_on(monkeypatch, caplog):
    """In the middle of its orders: who has set out stays in the books, the next scan goes on with the others, and every row is right (the world looks at all of them behind every round)."""
    w, scan = _one_scan(monkeypatch)
    bx, real = w.bx, BX.BufSwapHost._launch
    n = [0]

    def launch(self, g, tiers, cr):
        n[0] += 1
        if n[0] == 3:
            raise RuntimeError("the third one breaks")
        return real(self, g, tiers, cr)
    monkeypatch.setattr(BX.BufSwapHost, "_launch", launch)
    rng = np.random.default_rng(1)
    for i in range(30):
        R = np.zeros((TR.L_, TR.E_))
        for l in range(TR.L_):
            R[l, rng.choice(np.arange(0, 20), 8, replace=False)] = 1.0
        w.ex.heat += 1e-6
        w.round(R)
    assert n[0] > 10 and BX.STATS["xchg_one_call_errors"] == 1 and scan()
    said = [r.getMessage() for r in caplog.records if "FORMHP-XCHG-ONE-CALL broke off" in r.getMessage()]
    assert len(said) == 1 and "RuntimeError: the third one breaks" in said[0] and "the next scan tries it again" in said[0]
    T = np.asarray(w.tables.tier_of)
    assert np.count_nonzero(T[:, :20] != C) > 0.8 * 20 * TR.L_                # (the new topic lies on the cards)


def test_while_a_prompt_takes_the_lent_rows_back_the_steps_decide(monkeypatch):
    monkeypatch.setattr(LR.LendRows, "_book", lambda self: None)
    w, scan = _one_scan(monkeypatch, make=Lending)
    assert scan()
    w.lend.draining = True
    assert not scan()
    w.lend.draining = False
    with monkeypatch.context() as mp:
        mp.setenv("FLLIPER_FORMHP_LENT_HEAT", "0")
        assert not scan()


# ------------------------------------------------------------------------------------------------------------------------------------------ giving the orders out
def _give(monkeypatch, orders, *, launch=None, lend=None, over=lambda n, least=2: False, pending=lambda ks: False, cap=9, need=None, rings=64):
    """Gives ``orders`` out over stand-ins. -> (what set out: (layer, moves), the executor, what the RAM was asked for, the counts, the result)."""
    T, SL, cr = np.full((6, 20), C, np.uint8), np.zeros((6, 20), np.int32), np.tile(np.arange(20, dtype=np.int32), (6, 1))
    sent, asked, STATS = [], [], {}

    def go(g, tiers, _cr):
        if launch is not None and not launch(g, bx):
            return None
        moves = [(m.layer, m.expert, m.src_card, m.src_row, m.dst_card, m.dst_row) for m in g.moves]
        sent.append((g.layer, moves))
        return NS(moves=moves, rows=[(tiers[m.dst_card], m.layer, m.dst_row) for m in g.moves], xchg=False, own=False, straight=False)

    bx = NS(_ring_pending={(0, 0): 1}, drv=NS(_cap=lambda l, t: cap, holder={}, _row_backed=lambda l, r: True, seat_of_tier={P1: 0, P2: 1, V1: 2, V2: 3}), flights=[], _cap_memo={"was": 1}, _round_over=over, LEAST_RAM=8, CUT_TURN=4, _pending=pending,
            _launch_miss="", rings={LN.RING_MARLIN: NS(n_slots=rings)}, _leave=lambda m: NS(moves=list(m), rows=[], out=True), _demote_target=lambda l, e, t, rows: 77 if e < 10 else None,
            _launch_demote=lambda l, e, t, s, r: NS(moves=[(l, e, t, s, C, r)], rows=[]), _no_buffer_at=lambda l, t: asked.append(("no row", l, t)))
    rf = NS(request=lambda l, e, t, _T, taken=(), rows=None: asked.append((l, e, t, set(taken))) or True, used=lambda l, t: asked.append(("used", l, t)), run={}, ready=lambda l, t: None)
    monkeypatch.setattr(XP.RF, "send_all", lambda: sent.append("the copies go"))
    monkeypatch.setattr(XP.XB, "pairs", lambda bx_, S, f, ld, d, ctx, seat, res: sent.append(("batch", [tuple(r) for r in d.tolist()])))
    movable, res, xl = np.ones((6, 20), bool), {(C, 1): {50}}, set()
    got = XP._carry_out(bx, STATS, None, None, np.array([list(o) + [-1] * (12 - len(o)) for o in orders], np.int32).reshape(-1, 12), T=T, SL=SL, cr=cr, score=np.zeros((6, 20)), movable=movable, codes=CODES, us=[0, 1, 2, 3, 4],
                        tiers=CODES, chain=CHAIN, res=res, xl=xl, launch=go, lend=lend, straight=lambda a, b: False, ctx=None, in_ram={}, rf=rf, open_=np.ones((6, 5), bool), wanted=np.zeros((6, 5), bool), need=need)
    return NS(sent=sent, bx=bx, asked=asked, n=STATS, got=got, movable=movable, res=res, xl=xl)


def _load(l, e, u, r, c=-1):
    return (XP.LOAD, l, e, -1, 30 + e, u, r, c, u, 5)


def test_a_full_lane_ends_the_rams_step_and_the_next_scan_begins_there(monkeypatch):
    straight, pair = (XP.STRAIGHT, 4, 1, 3, 0, 1, 2, 2, 1, 0, 3, 4), (XP.PAIR, 5, 3, 1, 0, 0, 1, 4, 0, 0, 1, 2)
    orders = [_load(0, 1, 1, 2), _load(1, 1, 1, 2), _load(2, 1, 2, 2), straight, pair]

    def full(g, bx):
        bx._launch_miss = "board"
        return g.layer != 1
    x = _give(monkeypatch, orders, launch=full)
    assert [s[0] if isinstance(s, tuple) else s for s in x.sent] == [0, "the copies go", "batch"] and x.bx._ram_l0 == 1, x.sent      # (no pair with a V100 either, as in the steps)
    assert x.xl == {0} and not x.movable[0, 1] and x.movable[1, 1] and (P1, 0) in x.res and x.got[:2] == (1, 1)

    def not_here(g, bx):
        bx._launch_miss = "vacated"
        return g.layer != 1
    x = _give(monkeypatch, orders, launch=not_here)                           # his record or his row is not there yet: his order alone
    assert [s[0] if isinstance(s, tuple) else s for s in x.sent] == [0, 2, "the copies go", 4, "batch"] and "_ram_l0" not in x.bx.__dict__
    x = _give(monkeypatch, [_load(l, 1, 1, 2) for l in range(6)] + [straight], launch=lambda g, bx: setattr(bx, "_launch_miss", "ring"), rings=12)
    assert x.sent == ["the copies go"] and x.bx._ram_l0 == 3                  # (more reads than the ring holds would push each other out: four, and that is it)


def test_the_round_s_end_ends_the_scan_between_two_layers(monkeypatch):
    orders = [_load(0, 1, 1, 2), _load(0, 2, 2, 2), _load(1, 1, 1, 2), (XP.STRAIGHT, 4, 1, 3, 0, 1, 2, 2, 1, 0, 3, 4), (XP.PAIR, 5, 3, 1, 0, 0, 1, 4, 0, 0, 1, 2)]
    for cuts, pairs in ((0, False), (3, True)):                               # (every fourth time the pairs with a V100 have their turn)
        with monkeypatch.context() as mp:
            real = XP._carry_out
            mp.setattr(XP, "_carry_out", lambda bx, *a, **k: (setattr(bx, "_ram_cuts", cuts), real(bx, *a, **k))[1])
            x = _give(mp, orders, over=lambda n, least=2: least == 8 and n >= 1)
        assert [s[0] for s in x.sent if isinstance(s, tuple)] == [0, 0] + ([4] if pairs else []) + ["batch"] and x.bx._ram_l0 == 1 and x.got[2] and x.n["ram_round_stops"] == 1 and x.bx._ram_cuts == cuts + 1
    x = _give(monkeypatch, [orders[3], (XP.STRAIGHT, 2, 1, 3, 0, 1, 2, 2, 1, 0, 3, 4)], over=lambda n, least=2: n >= 1)
    assert [s[0] for s in x.sent if isinstance(s, tuple)] == [4] and x.got[2]


def test_who_waits_for_his_record_or_has_no_row_any_more_stays(monkeypatch):
    fill, straight, pair = (XP.FILL, 1, 6, -1, 36, 0, 8), (XP.STRAIGHT, 4, 1, 3, 0, 1, 2, 2, 1, 0, 3, 4), (XP.PAIR, 5, 3, 1, 0, 0, 1, 4, 0, 0, 1, 2)
    orders = [fill, _load(0, 1, 1, 2), straight, pair]
    x = _give(monkeypatch, orders, pending=lambda ks: any(e in (1, 3, 6) for _l, e in ks))
    assert x.sent == ["the copies go"] and x.n["order_no_row"] == 1 and x.movable.all()
    x = _give(monkeypatch, orders, cap=2)                                     # (row 2 and row 8 are no memory now)
    assert x.sent == ["the copies go"] and not x.bx._cap_memo                 # .. and how many there are is counted anew
    x = _give(monkeypatch, orders)
    assert len(x.sent) == 5 and x.bx._cap_memo
    marks = [(f.xchg, f.own, f.straight) for f in x.bx.flights]               # (own: the 5090's exchange in the layer goes on beside it; straight: both cards' buffer rows are spoken for)
    assert marks == [(True, True, False), (True, False, False), (True, True, True)]
    assert _give(monkeypatch, [_load(0, 1, 3, 2)]).bx.flights[0].own          # (a V100 has its own exchange with the RAM)


def test_the_lent_rows_orders(monkeypatch):
    lend = NS(standby={0: {7: (C, 40)}, 1: {8: (C, 41)}, 2: {9: (P1, 3)}})
    outs = [(XP.OUT, l, -1, -1, -1, -1, -1, e, 0, 6) for l, e in ((0, 7), (1, 8), (2, 9), (3, 5))]
    monkeypatch.setattr(XP.LH, "backed", lambda bx, l, e, r: l != 1)
    x = _give(monkeypatch, [(XP.FILL, 1, 6, -1, 36, 0, 8), (XP.FILL, 1, 7, -1, 37, 0, 7), (XP.FILL, 2, 6, -1, 36, 0, 8), *outs, _load(4, 1, 1, 2)], lend=lend, launch=lambda g, bx: g.layer != 1)
    assert [s[0] for s in x.sent if isinstance(s, tuple)] == [2, 4] and x.n["lent_fills"] == 1 and x.n["lent_launch_waits"] == 1      # (a layer whose launch failed is not asked twice)
    assert x.bx.flights[1].moves == [(0, 7, H, 6, C, 40)] and x.n["lent_outs"] == 1 and x.n["lent_no_standby"] == 3 and x.got[0] == 3
    x = _give(monkeypatch, [(XP.FILL, 1, 6, -1, -1, 0, 8)], lend=lend)          # (an expert without a row in RAM has no standby to go back onto)
    assert x.sent == ["the copies go"] and x.movable.all()
    x = _give(monkeypatch, outs[:1], lend=lend)
    assert x.bx.flights[0].moves == [(0, 7, H, 6, C, 40)] and x.sent == ["the copies go"]


def test_who_goes_to_the_ram_and_what_is_told_with_it(monkeypatch):
    away, demote = (XP.AWAY, 1, -1, -1, -1, -1, -1, 4, 2, 5), lambda e, u: (XP.DEMOTE, 2, -1, -1, -1, -1, -1, e, u, 5)
    x = _give(monkeypatch, [_load(1, 6, 1, 2, c=3), away, demote(5, 3), demote(6, 0), demote(15, 1)])
    assert x.asked[0] == (1, 3, P1, {50, 36}) and x.asked[1] == (1, 4, P2, {50, 36})      # (the rows of the lent ones' standbys, and the one who has just set out from there)
    assert x.n["ram_demotes"] == 2 and [f.moves for f in x.bx.flights[1:]] == [[(2, 5, V1, 5, C, 77)], [(2, 6, H, 5, C, 77)]] and ("used", 2, V1) in x.asked and ("used", 2, P1) not in x.asked
    assert x.xl == {1, 2} and not x.movable[2, 5] and x.movable[2, 15] and x.n["ram_outs_beside"] == 1


def test_a_pair_is_no_pair_where_the_layer_has_had_its_exchange(monkeypatch):
    pair = lambda l: (XP.PAIR, l, 3, 1, 0, 0, 1, 4, 0, 0, 1, 2)
    x = _give(monkeypatch, [_load(1, 6, 0, 2), pair(1), pair(2), (XP.NO_ROW, 3, 3, 2, 0, 0, -1, 4, 0, 0, 2, -1)])
    assert x.sent[-1] == ("batch", [(2, 3, P1, 0, H, 1, 4, 0, 2)]) and ("no row", 3, P2) in x.asked and x.n["xchg_no_buffer"] == 1 and x.got == (1, 1, False)


def test_the_pairs_that_wait_for_their_copies_have_their_turn_behind_the_straight_ones(monkeypatch):
    turns = []
    monkeypatch.setattr(HO, "due", lambda bx, *a, **k: turns.append(len(bx.flights)) or 1)
    monkeypatch.setattr(HO, "begin", lambda rf, plans, p, *a: turns.append(p[:5]) or plans.__setitem__(p.layer, p) or 1)
    real = XP._carry_out
    monkeypatch.setattr(XP, "_carry_out", lambda bx, *a, **k: (setattr(bx, "_order_plans", {5: "waits"}), real(bx, *a, **k))[1])
    best = lambda l: (XP.BEST, l, 1, 4, 0, 0, -1, 2, 0, 0, 4, -1)
    orders = [(XP.STRAIGHT, 4, 1, 3, 0, 1, 2, 2, 1, 0, 3, 4), best(5), best(1), best(2), best(3)]
    x = _give(monkeypatch, orders, need=lambda s, f: 0.1)
    assert turns == [1, (1, 1, V2, 2, H), (2, 1, V2, 2, H)] and x.got[0] == 2      # (layer 5 has one, COPIES new ones a scan)
    del turns[:]
    _give(monkeypatch, orders[:1], need=lambda s, f: 0.1)
    assert turns == [1]
    del turns[:]
    _give(monkeypatch, orders, need=None)                                     # (the RAM's step was cut short: nothing for them)
    assert not [t for t in turns if isinstance(t, int)]


def test_a_pair_over_the_ram_is_not_begun_while_a_dropped_one_s_copy_is_on_its_way():
    asked, counts, plans, p = [], {}, {}, HO.Pair(1, 4, V1, 7, P1, 0.3)
    rf = NS(run={(1, P1 + HO.UP): "another one's"}, request=lambda l, e, t, _T, taken=(): asked.append((l, e, t)) or True)
    over_ram, straight = lambda a, b: False, lambda a, b: True
    assert HO.begin(rf, plans, p, over_ram, None, (), counts) == 0 and not plans and not asked and not counts
    rf.run.clear()
    assert HO.begin(rf, plans, p, over_ram, None, (), counts) == 1 and plans == {1: p} and asked == [(1, 4, V1 + HO.UP), (1, 7, P1 + HO.UP)] and counts == {"order_copies": 2, "order_no_ram_row": 0}
    assert HO.begin(rf, plans, p, straight, None, (), counts) == 1 and len(asked) == 2      # (who has a straight way needs no copy)
