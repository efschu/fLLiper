"""nemochonk-1221 (k46i) -- the promotion rule's counting faithful to Basalt v0.10.0.

Basalt (Basalt, a4cfc94):
  * src/models/mistral5/experts.cpp:290-303 -- the window's ids deduplicated (``uniq``) before ``tier->lookup``: ONE count per expert and window;
  * include/basalt/core/tier_policy.hpp:20-24 -- ``count_use``: ``if (++uses < threshold) return false; uses = 0; return true;``;
  * src/core/expert_tier_lookup.cpp:165 / :836 -- ``lk.again`` (the admission of THIS window) gates ``promote``;
  * src/core/expert_tier_lookup.cpp:115-119 -- ``begin_token``: uint16 ``>>= 1`` when the window crosses a period.
The k46 port counted every lookup of every row and admitted while ``uses >= admit_uses`` (a level): device 639a635316 (21.12.)
44 -> 95 promotions/s over 30 min at a flat ~80 % hit rate, 27 % ping-pong; the replay of its trace with 15 scans a take reproduces it (101/s,
28 % back within 5 s) and the faithful count gives 16/s at a hit rate of 0.803 against 0.798."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

from flliper.srt.layers.moe import formhp_promo as PM  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _c(L=1, E=4, faithful=True):
    return PM.Counters(L, E, top_k=4, settings=PM.Settings(faithful=faithful))


def test_an_expert_counts_once_per_window_however_many_rows_route_to_it():
    """Four rows of one window route to expert 1: looks + 1 (Basalt's uniq). MUTANT (the k46 row count): + 4."""
    R = np.zeros((1, 4))
    R[0, 1] = 4.0
    off = np.ones((1, 4), bool)
    c = _c()
    c.observe(R, off)
    assert c.looks[0, 1] == 1.0 and c.uses[0, 1] == 1.0
    m = _c(faithful=False)
    m.observe(R, off)
    assert m.looks[0, 1] == 4.0 and m.uses[0, 1] == 4.0                       # the mutant counts every row


def test_the_admission_is_an_event_that_resets_the_uses_and_a_scan_spends_it():
    """Two windows with expert 2 off the 5090: admitted at the second, its uses start over (count_use); the scan's pick reads it and spends it;
    a third window brings uses to 1 -- not admitted. MUTANT (the k46 level ``uses >= 2``): the expert stays admitted scan after scan."""
    R = np.zeros((1, 4))
    R[0, 2] = 1.0
    off = np.array([[False, True, True, True]])
    T = np.array([[0, 1, 1, 1]])
    c = _c()
    c.looks[0, 2] = 9.0                                                          # far above the victim: the margin is not the question
    c.observe(R, off)
    assert c.admitted_now[0, 2] == 0.0 and c.uses[0, 2] == 1.0
    c.observe(R, off)
    assert c.admitted_now[0, 2] == 1.0 and c.uses[0, 2] == 0.0 and c.admissions == 1
    pk = PM.pick(c, T, np.ones((1, 4), bool), 0, (1,))
    assert int(pk.hot[0]) == 2 and bool(pk.ok[0])
    assert c.consume_admitted() == 1
    assert not bool(PM.pick(c, T, np.ones((1, 4), bool), 0, (1,)).ok[0])     # spent: the next scan has no candidate
    c.observe(R, off)
    assert c.uses[0, 2] == 1.0 and c.admitted_now[0, 2] == 0.0
    m = _c(faithful=False)
    m.looks[0, 2] = 9.0
    for _ in range(3):
        m.observe(R, off)
    assert all(bool(PM.pick(m, T, np.ones((1, 4), bool), 0, (1,)).ok[0]) for _ in range(5))   # the level: admitted at every scan


def test_a_take_of_several_windows_counts_the_windows_and_admits_with_the_remainder():
    """A cumulative take (formhp-heatcum-1120) of 10 windows: an expert with 7 lookups is taken as 7 windows (looks + 7), one with 30 as at
    most 10; count_use over the windows: uses 1 + 7 = 8 -> four admissions, the rest 0; 0 + 10 -> five, rest 0; 0 + 3 -> one, rest 1. Basalt
    tries each admission in its own window: the scans after the take spend ONE of each expert's admissions a scan. MUTANT (all spent at the
    first scan): the second scan has no candidate."""
    c = PM.Counters(1, 4, top_k=1, settings=PM.Settings(faithful=True))
    c.uses[0, 0] = 1.0
    R = np.array([[7.0, 30.0, 3.0, 0.0]])
    off = np.ones((1, 4), bool)
    c.observe(R, off, windows=10)
    assert list(c.looks[0]) == [7.0, 10.0, 3.0, 0.0]
    assert list(c.uses[0]) == [0.0, 0.0, 1.0, 0.0]
    assert list(c.admitted_now[0]) == [4.0, 5.0, 1.0, 0.0] and c.admissions == 10
    assert c.consume_admitted() == 3 and list(c.admitted_now[0]) == [3.0, 4.0, 0.0, 0.0]
    assert c.consume_admitted() == 2 and list(c.admitted_now[0]) == [2.0, 3.0, 0.0, 0.0]


def test_a_crossing_halves_like_basalt_integer_shifts():
    """looks 15 and uses 3, a take crossing two periods of 256 rows (and four of 128): floor(15 / 4) = 3, floor(3 / 16) = 0 -- Basalt halves in
    every window that crosses, a uint16 shift. MUTANT (the k46 fractional halving): 3.75."""
    c = PM.Counters(1, 2, top_k=1, settings=PM.Settings(faithful=True))
    c.looks[0, 0], c.uses[0, 0] = 15.0, 3.0
    c.rows = 250.0
    R = np.array([[0.0, 510.0]])                                                 # 510 rows: 250 -> 760 crosses 256 and 512 (and 128 x4)
    c.observe(R, np.zeros((1, 2), bool), windows=128)
    assert c.looks[0, 0] == 3.0 and c.uses[0, 0] == 0.0
    m = PM.Counters(1, 2, top_k=1, settings=PM.Settings(faithful=False))
    m.looks[0, 0] = 15.0
    m.rows = 250.0
    m.observe(R, np.zeros((1, 2), bool))
    assert m.looks[0, 0] == 3.75


def _take_replay(faithful, ws=10, take=20, scans=15, rounds=2400):
    """The device's shape: cumulative takes of ``take`` rounds (formhp-heatcum-1120), ``scans`` scans after each (one promotion a layer and
    scan). -> (promotions, hit rate, admissions)."""
    import test_formhp_k46_promo_1221 as K46

    rr = K46._phase_trace(rounds=rounds, ws=ws)
    L, E = rr[0].shape
    host = np.zeros((L, E), bool)
    host[:, : E // 4] = True
    c = PM.Counters(L, E, top_k=4, settings=PM.Settings(faithful=faithful))
    hit = tot = 0.0
    moves = 0
    for i in range(0, len(rr), take):
        R = np.sum(rr[i:i + take], axis=0).astype(np.float64)
        hit += float(R[host].sum())
        tot += float(R.sum())
        c.observe(R, ~host, windows=take)
        for _ in range(scans):
            pk = PM.pick(c, np.where(host, 0, 1), np.ones((L, E), bool), 0, (1,))
            if faithful:
                c.consume_admitted()
            ls = np.flatnonzero(pk.ok)
            if not ls.size:
                break
            host[ls, pk.hot[ls]] = True
            host[ls, pk.cold[ls]] = False
            moves += int(ls.size)
    return moves, hit / tot, c.admissions


def test_with_cumulative_takes_every_promotion_spends_an_admission_and_the_hit_rate_holds():
    """Takes of 20 rounds, 15 scans after each (the device: ~0.8 takes and ~15 scans a second): a promotion only with an admission of its own
    (promotions <= admissions), the hit rate not below the k46 port's. Device trace 639a635316 (1997 takes) replayed the same
    way: k46 port 101.3 promotions/s, 28.2 % back within 5 s, hit 0.798 (the device: 66-95/s, 27 % ping-pong, 0.793); faithful 61.5/s, 24.5 %,
    0.817."""
    f_moves, f_hit, f_adm = _take_replay(True)
    o_moves, o_hit, _ = _take_replay(False)
    assert f_moves <= f_adm
    assert f_hit >= o_hit - 0.01, (f_hit, o_hit)


def test_the_scan_spends_the_admissions(monkeypatch):
    """exchange_now spends the admitted set right after the rule's pick (promo_admissions counted)."""
    import test_formhp_k46_promo_1221 as K46
    from flliper.srt.layers.moe import formhp_bufswap_exec as BX

    monkeypatch.setenv(PM.ENV_ON, "1")
    monkeypatch.setenv(PM.RULE_ENV, "looks")                           # nemochonk-1223: this is about Basalt's counters; the default ranks by the estimate
    BI, rig = K46._rig(monkeypatch)
    try:
        rig.bx.promo = PM.on()
        c = PM.Counters(rig.L, rig.E, top_k=1, settings=PM.Settings(faithful=True))
        T = np.asarray(rig.w.mirror.tier_of)
        e = int(np.flatnonzero(T[0] == BI.P1)[0])
        c.admitted_now[:, e] = 1.0
        c.looks[:, e] = 12.0
        rig.d.executor._promo = c
        BX.STATS["promo_admissions"] = 0
        for _ in range(6):
            rig.heat += 1e-6
            rig.boundary()
        assert not c.admitted_now.any()
        assert BX.STATS["promo_admissions"] >= rig.L
        assert not rig.violations, rig.violations
        rig.finish()
    finally:
        BI.ke.install(None)
