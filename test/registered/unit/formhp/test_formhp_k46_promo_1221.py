# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k46): Basalt's tier rule for the exchange's 3080 -> 5090 direction, the per-round
counters, the measured budget, the round recorder, and the scan's vectorized lazy test (formhp_promo, formhp_bufswap_exec).

Pinned:
  * the counters halve every 256 (looks) / 128 (uses) decode rows, cap the looks at 15, count uses only off the 5090, stamp the round;
  * the rule admits after 2 uses, promotes 2 looks above the victim, the victim = fewest looks, the oldest among equals;
  * on a synthetic trace with conversation phases the rule serves more lookups from the 5090 than the old gain gate (the production gap 241.7 over a
    usage of 0.9991 a round) and than the static placement -- MUTANT (never admitted) does not;
  * the budget = share x the measured round / the measured launch, >= 1, one a scan until measured;
  * the recorder's records read back exactly, the files alternate at the cap;
  * ``CascadeExecutor.observe_rows`` feeds the counters and the recorder (decode drains only);
  * the vectorized lazy test gives the categories of the per-(layer, card) test it replaces, on random states;
  * in the integration rig an admitted 3080 expert the HEAT would not move comes up to the 5090 -- MUTANT FLLIPER_FORMHP_PROMO=0: it stays;
  * the scan's decision part at the production geometry (28 x 512, five cards) is timed and printed.
"""

from __future__ import annotations

import dataclasses
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_buffer_swap as BS  # noqa: E402
from flliper.srt.layers.moe import formhp_promo as PM  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


def test_counters_halve_cap_and_count_uses_off_the_5090_only():
    """The k46 port's counting (every lookup of every row; FLLIPER_FORMHP_PROMO_FAITHFUL=0) -- kept for the replay comparison; Basalt's own
    count is test_formhp_k46i_basalt_count_1221."""
    c = PM.Counters(2, 4, top_k=2, settings=PM.Settings(faithful=False))
    R = np.zeros((2, 4), np.float32)
    R[:, 0] = 20.0                       # 20 lookups: 10 rows at top_k 2
    R[:, 1] = 20.0
    off = np.array([[False, True, True, True]] * 2)   # expert 0 on the 5090
    rows = c.observe(R, off)
    assert rows == pytest.approx(20.0)
    assert c.looks[0, 0] == 15.0 and c.looks[0, 1] == 15.0          # capped at 15
    assert c.uses[0, 0] == 0.0 and c.uses[0, 1] == 20.0             # uses only off the 5090
    assert c.stamp[0, 0] == 1 and c.stamp[0, 2] == 0
    R2 = np.zeros((2, 4), np.float32)
    R2[:, 3] = 2.0 * 2 * 110             # 220 rows: rows 20 -> 240, crosses 128 (uses halve) but not 256
    c.observe(R2, off)
    assert c.uses[0, 1] == pytest.approx(10.0) and c.looks[0, 1] == 15.0
    R3 = np.zeros((2, 4), np.float32)
    R3[:, 2] = 2.0 * 20                  # rows 240 -> 260: crosses 256 -> the looks halve
    c.observe(R3, off)
    assert c.looks[0, 1] == pytest.approx(7.5) and c.halvings == 1
    dm = np.array([True, False])
    c2 = PM.Counters(2, 4, top_k=1)
    c2.observe(np.ones((2, 4), np.float32), off, decode=dm)        # a prompt layer is not counted
    assert c2.looks[1].sum() == 0.0 and c2.looks[0].sum() == 4.0


def test_pick_admits_after_two_uses_and_promotes_two_looks_above_the_oldest_least_looked_victim():
    c = PM.Counters(1, 6, top_k=1, settings=PM.Settings(faithful=False))   # the pick's margin / victim on the k46 admission (uses >= 2)
    T = np.array([[0, 0, 0, 1, 1, 1]])                              # 3 on the 5090, 3 on a 3080
    mov = np.ones_like(T, bool)
    c.looks[0] = [3, 1, 1, 4, 9, 2]
    c.uses[0] = [0, 0, 0, 2, 1, 5]
    c.stamp[0] = [5, 7, 3, 1, 1, 1]
    pk = PM.pick(c, T, mov, 0, (1,))
    assert int(pk.hot[0]) == 3                                      # expert 4 has more looks but only 1 use: not admitted
    assert int(pk.cold[0]) == 2                                     # 1 and 2 have the fewest looks; 2 was looked up longest ago
    assert bool(pk.ok[0])                                           # 4 >= 1 + 2
    c.looks[0, 3] = 2.0
    assert not bool(PM.pick(c, T, mov, 0, (1,)).ok[0])              # 2 < 1 + 2: held
    c.uses[0, 3] = 1.0
    c.looks[0, 3] = 9.0
    pk = PM.pick(c, T, mov, 0, (1,))
    assert int(pk.hot[0]) == 5 and not bool(pk.ok[0])               # 5 is admitted (uses 5) but its 2 looks are not 2 above 1


def _phase_trace(L=4, E=64, rounds=2400, phase=300, ws=10, rows=4, k=4, seed=3):
    rng = np.random.default_rng(seed)
    out = []
    sets = None
    for r in range(rounds):
        if r % phase == 0:
            sets = [rng.choice(E, ws, replace=False) for _ in range(L)]
        R = np.zeros((L, E), np.float32)
        for l in range(L):
            for _ in range(rows):
                pick = rng.choice(sets[l], k - 1, replace=False).tolist() + [int(rng.integers(E))]   # the conversation's set + one stray
                for e in pick:
                    R[l, e] += 1.0
        out.append(R)
    return out


def test_the_rule_raises_the_hit_rate_on_a_synthetic_trace_over_the_old_gate():
    L, E = 4, 64
    tr = _phase_trace(L=L, E=E)
    rng = np.random.default_rng(1)
    host0 = np.zeros((L, E), bool)
    for l in range(L):
        host0[l, rng.choice(E, 16, replace=False)] = True
    st = PM.simulate(tr, host0, rule="static", top_k=4)
    old = PM.simulate(tr, host0, rule="old", top_k=4)
    new = PM.simulate(tr, host0, rule="basalt", top_k=4)
    print(f"\nK46-SIM static={st['hit']:.3f} old={old['hit']:.3f} ({old['moves']:.0f} moves) basalt={new['hit']:.3f} ({new['moves']:.0f} moves)")
    assert new["hit"] > old["hit"] + 0.15 and new["hit"] > st["hit"] + 0.2
    # MUTANT (never admitted): the rule moves nothing, the hit stays the static one
    mut = PM.simulate(tr, host0, rule="basalt", top_k=4, settings=dataclasses.replace(PM.Settings(), admit_uses=1e9))
    assert not (mut["hit"] > old["hit"] + 0.15) and mut["moves"] == 0


def test_budget_comes_from_the_measured_round_and_launch():
    b = PM.Budget(0.25)
    assert b.launches(0.0107, "measured") == 1 and "no launch measured" in b.why
    b.note(0.8, 2)                                                   # 0.4 ms a launch
    assert b.launches(0.0107, "seed") == 1                           # a seeded round is no measurement
    assert b.launches(0.0107, "measured") == int(0.25 * 10.7 / 0.4)  # 6
    b.note(4.0, 1)                                                   # a slow launch moves the EWMA up
    assert b.launches(0.0107, "measured") == max(1, int(0.25 * 10.7 / (0.8 * 0.4 + 0.2 * 4.0)))
    b.note(1000.0, 1)
    assert b.launches(0.0107, "measured") == 1                       # never 0
    b2 = PM.Budget(0.25)
    b2.note(0.4, 1)
    assert b2.launches(0.0107, "measured", 0.00098, "measured") == int(0.25 * 10.7 / 0.98)   # the measured pair cost prices it (2)
    assert b2.launches(0.0107, "measured", 0.00098, "seed") == int(0.25 * 10.7 / 0.4)       # a seeded pair cost does not
    assert "pair cost" in b2.why or "launch" in b2.why


def test_recorder_round_trip_and_rotation(tmp_path):
    L, E = 3, 40
    rec = PM.Recorder(str(tmp_path), L, E, top_k=2, cap_bytes=1 << 20, flush_bytes=1)
    rng = np.random.default_rng(0)
    Rs = []
    for i in range(5):
        R = rng.integers(0, 3, size=(L, E)).astype(np.float32)
        R[0, 0] = 300.0                                              # capped at 255 in the record
        Rs.append(R)
        rec.add(i + 1, 7.5, R, host_lookups=11, all_lookups=int(R.sum()))
    rec.close()
    got = list(PM.read_trace(rec.paths[0]))
    assert [g[0] for g in got] == [1, 2, 3, 4, 5] and all(g[2] == 7.5 and g[3] == 11 for g in got)
    for g, R in zip(got, Rs):
        want = np.minimum(R, 255.0)
        np.testing.assert_array_equal(g[5], want)
    assert PM.trace_header(rec.paths[0]) == (L, E, 2)
    big = PM.Recorder(str(tmp_path / "rot"), L, E, top_k=1, cap_bytes=1 << 20, flush_bytes=1)
    R = np.ones((L, E), np.float32)
    for i in range(12000):                                           # ~ (32 + 120 x 3) B a record: > 1 MiB -> the second file
        big.add(i, 1.0, R, 0, 0)
    big.close()
    assert big.rotations >= 1 and os.path.getsize(big.paths[0]) > 0 and os.path.getsize(big.paths[1]) > 0
    assert max(os.path.getsize(p_) for p_ in big.paths) <= (1 << 20) + 4096   # each file at most the cap (plus one flush)


def test_observe_rows_feeds_the_counters_and_the_recorder(tmp_path, monkeypatch):
    import test_formhp_rundenaufwand_1027 as RA

    monkeypatch.setenv(PM.TRACE_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(PM.RULE_ENV, "looks")                          # nemochonk-1223: only the rule in force counts
    ex = RA._executor(RA._settings(), RA._ConstClock())
    for i, m in enumerate(RA._drains(n=4)):
        ex.observe_rows(m)
    c = PM.counters_of(ex)
    assert c is not None and c.round == 4 and c.looks.sum() > 0
    rec = PM._RECORDERS.get(id(ex))
    assert rec is not None and rec.records == 4
    rec.close()
    got = list(PM.read_trace(rec.paths[0]))
    assert len(got) == 4
    np.testing.assert_array_equal(got[0][5], RA._drains(n=4)[0].astype(np.float32))


def _old_cell(l, u, est, T, H, U, movable, er, rank, tiers, card_of, hyst, mg, z, gate_on, gate):
    """The per-(layer, card) lazy test of exchange_now before k46, verbatim in its order."""
    if not (0 < int(est[l, u]) <= BS.BUFFER_ROWS):
        return 0
    low_ = movable[l] & (er[l] > rank[u])
    on_ = movable[l] & (T[l] == tiers[u])
    if not low_.any() or not on_.any():
        return 1
    h_h_ = float(H[l][low_].max())
    h_c_ = float(H[l][on_].min())
    if not h_h_ > h_c_ + max(hyst * h_c_, mg, z * (2.0 * max(h_c_, 0.0)) ** 0.5):
        return 1
    hot_ = int(np.where(low_, H[l], -np.inf).argmax())
    s_ = card_of.get(int(T[l, hot_]), -1)
    if s_ < 0:
        return 2
    if gate_on:
        g_ = gate(tiers[u], tiers[s_])
        cold_ = int(np.where(on_, H[l], np.inf).argmin())
        if g_ is None:
            return 3
        if float(U[l, hot_]) - float(U[l, cold_]) < g_:
            return 4
    return 0


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_the_vectorized_lazy_test_gives_the_categories_of_the_per_cell_test(seed):
    rng = np.random.default_rng(seed)
    L, E = 7, 40
    tiers = [0, 1, 2, 4]
    card_of = {t: i for i, t in enumerate(tiers)}
    rank = [0, 1, 1, 2]
    T = rng.choice([0, 1, 2, 4, 3], size=(L, E), p=[0.3, 0.25, 0.25, 0.15, 0.05])
    er = np.full((L, E), 3, np.int64)
    for i, t in enumerate(tiers):
        er[T == t] = rank[i]
    H = rng.exponential(5.0, size=(L, E))
    U = H * rng.uniform(0.5, 1.5, size=(L, E))
    movable = rng.random((L, E)) > 0.1
    est = rng.integers(-1, 4, size=(L, len(tiers)))
    gaps = {(0, 1): 2.0, (0, 2): None, (0, 4): 1.0, (1, 4): 0.5, (2, 4): 3.0}

    def gate(f, s):
        return gaps.get((int(f), int(s)), 1.5)

    fake = SimpleNamespace(_heat_gate=lambda ex_, f, s: (gate(f, s), ""))
    hyst, mg, z = 0.25, 1.0, 0.5
    for gate_on in (False, True):
        got = BX.BufSwapHost._lazy_prefilter(fake, est, T, H, U, movable, er, rank, tiers, card_of, hyst, mg, z, gate_on, None)
        for l in range(L):
            for u in range(len(tiers)):
                want = _old_cell(l, u, est, T, H, U, movable, er, rank, tiers, card_of, hyst, mg, z, gate_on, gate)
                assert int(got[l, u]) == want, (gate_on, l, u, int(got[l, u]), want)


def _rig(monkeypatch):
    import test_formhp_bufswap_integration_1120 as BI

    BI.ke.set_boot_tokens(None)
    BI.ke.install(None)
    for key in list(BI.BX.STATS):
        BI.BX.STATS[key] = 0.0 if isinstance(BI.BX.STATS[key], float) else (0 if isinstance(BI.BX.STATS[key], int) else BI.BX.STATS[key])
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_AFTER_LAUNCH", "0")
    rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    return BI, rig


@pytest.mark.parametrize("promo", ["1", "0"])
def test_in_the_rig_an_admitted_3080_expert_the_heat_would_not_move_comes_up(monkeypatch, promo):
    monkeypatch.setenv(PM.ENV_ON, promo)
    monkeypatch.setenv(PM.RULE_ENV, "looks")                           # nemochonk-1223: Basalt's counters, set by hand here; the default ranks by the estimate
    BI, rig = _rig(monkeypatch)
    try:
        rig.bx.promo = PM.on()
        T = np.asarray(rig.w.mirror.tier_of)
        l = 0
        cand = [int(e) for e in np.flatnonzero(T[l] == BI.P1)]
        assert cand, "the rig has no 3080 expert in layer 0"
        e = cand[0]
        c = PM.Counters(rig.L, rig.E, top_k=1, settings=PM.Settings(faithful=False))   # the k46 admission: uses set by hand
        c.uses[:, e] = 5.0
        c.looks[:, e] = 12.0
        rig.d.executor._promo = c
        rig.heat[:, e] = 0.0                                           # the heat says: stay
        for _ in range(60):
            rig.heat += 1e-6
            rig.boundary()
        up = int(np.asarray(rig.w.mirror.tier_of)[l, e]) == BI.H
        if promo == "1":
            assert up, f"the rule did not bring expert {e} up: {BX.STATS.get('promo_launched')} launched, held {BX.STATS.get('promo_held')}"
            assert BX.STATS["promo_launched"] >= 1
        else:
            assert not up                                              # MUTANT: without the rule the heat decides -- the expert stays
        assert not rig.violations, rig.violations
        rig.finish()
    finally:
        BI.ke.install(None)


def test_the_decision_part_of_a_scan_at_the_production_geometry():
    """28 layers x 512 experts, the 5090 172 a layer, two 3080s 170 each, two V100s empty: the estimate's vectorized pass, the rule's pick and the
    lazy prefilter -- timed (printed); the bound is loose (a CI box), the device line FORMHP-BUFSWAP xchg_decide_ms_* is the measurement."""
    rng = np.random.default_rng(5)
    L, E = 28, 512
    tiers = [0, 1, 2, 4, 5]
    rank = [0, 1, 1, 2, 3]
    card_of = {t: i for i, t in enumerate(tiers)}
    T = np.zeros((L, E), np.int64)
    for l in range(L):
        perm = rng.permutation(E)
        T[l, perm[:172]] = 0
        T[l, perm[172:342]] = 1
        T[l, perm[342:]] = 2
    er = np.zeros((L, E), np.int64)
    for i, t in enumerate(tiers):
        er[T == t] = rank[i]
    H = rng.exponential(5.0, size=(L, E))
    movable = np.ones((L, E), bool)
    caps = np.array([[173, 171, 171, 0, 0]] * L, np.int64)
    c = PM.Counters(L, E, top_k=10)
    for _ in range(50):
        R = np.zeros((L, E), np.float32)
        R[:, rng.integers(0, E, 40)] += 1.0
        c.observe(R, T != 0)
    fake = SimpleNamespace(_heat_gate=lambda ex_, f, s: (241.7, ""))
    lut_r = np.array([0, 1, 1, 4, 2, 3], np.int64)
    lut_i = np.array([0, 1, 2, 5, 3, 4], np.int64)
    K = len(tiers)
    n = 200
    t0 = time.perf_counter()
    for _ in range(n):                                   # the scan without the heat: ranks + card index by gathers, the estimate, the rule's pick
        er_ = lut_r[T]
        ci = lut_i[T]
        used = np.bincount((np.arange(L, dtype=np.int64)[:, None] * (K + 1) + ci).reshape(-1), minlength=L * (K + 1)).reshape(L, K + 1)[:, :K]
        est = caps - used
        pk = PM.pick(c, T, movable, 0, (1, 2))
        nr = int(er_.max()) + 2
        rc = np.bincount((np.arange(L, dtype=np.int64)[:, None] * nr + er_).reshape(-1), minlength=L * nr).reshape(L, nr)
        np.cumsum(rc[:, ::-1], axis=1)
    ms = (time.perf_counter() - t0) * 1e3 / n
    t0 = time.perf_counter()
    for _ in range(n):                                   # ... and with the heat: the lazy prefilter of the other cards
        BX.BufSwapHost._lazy_prefilter(fake, est, T, H, H, movable, er, rank, tiers, card_of, 0.25, 4.0, 3.0, True, None, skip_u=0)
    pf_ms = (time.perf_counter() - t0) * 1e3 / n
    R = np.zeros((L, E), np.float64)
    R[:, :40] = 1.0
    off = T != 0
    t1 = time.perf_counter()
    for _ in range(n):
        c.observe(R, off)
    obs_ms = (time.perf_counter() - t1) * 1e3 / n
    print(f"\nK46-SCAN decision part {ms:.3f} ms a scan without the heat (gathers + estimate + pick, 28 x 512, 5 cards); prefilter with the "
          f"heat +{pf_ms:.3f} ms; counters {obs_ms:.3f} ms a drain")
    assert pk.ok.shape == (L,)
    assert ms < 5.0 and obs_ms < 2.0 and pf_ms < 5.0


def test_k46d_a_spent_budget_and_a_rowless_estimate_make_no_row_list(monkeypatch):
    """Device 21.12. (ace55ab8ff): promo_budget_stops=13 949 after 2 416 scans, each after its row list (xchg_decide 3.79 ms a scan). The budget
    and the estimate's "no unoccupied row" decide BEFORE any row list; MUTANT (the order of k46): the spent budget still lists the rows."""
    asked = []
    fake = SimpleNamespace(_spare_rows=lambda *a, **k: asked.append(a) or [0])
    L, E = 2, 6
    T = np.array([[0, 0, 0, 1, 1, 1]] * L)
    c = PM.Counters(L, E, top_k=1, settings=PM.Settings(faithful=False))      # the k46 admission: uses set by hand
    c.uses[:, 3] = 5.0
    c.looks[:, 3] = 9.0
    pk = PM.pick(c, T, np.ones((L, E), bool), 0, (1,))
    assert bool(pk.ok[0])
    est = np.array([[1, 1], [0, 1]])                                            # layer 0: full with its buffer row; layer 1: no unoccupied row
    args = dict(u=0, up_t=0, pk=pk, c=c, T=T, SL=np.zeros((L, E), int), res={}, movable=np.ones((L, E), bool), er=np.where(T == 0, 0, 1),
                rank=[0, 1], tiers=[0, 1], card_of={0: 0, 1: 1}, cr=np.zeros((L, E), int), est=est, H=None, launch=lambda *a: None, ex_=None)
    BX.STATS["promo_budget_stops"] = 0
    got = BX.BufSwapHost._promo_card(fake, l=0, budget_left=False, **args)
    assert got == (0, True, True) and asked == [] and BX.STATS["promo_budget_stops"] == 1
    assert BX.BufSwapHost._promo_card(fake, l=1, budget_left=True, **args) is None and asked == []   # the restore path, no row list here
