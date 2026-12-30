# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (CPU only): the placer's idle brake, the lend's standby rows in the placer, the lend's regrow hysteresis.

d980a03d27 (the lend on 3966f2b9c4), DEC gate 1, bs1 pass 2: 184 -> 126 tok/s. 326 FORMHP-PLATZ lines in 6.5 s (55-62 a second), every
one "ereignis=commit+refused ... p0 d=+488 / p1 d=-488 ... gruende={aufstieg-frei:488,...}", 7.9 ms of computation each -- the rounds turned into host
work (sync 0.0, host_work ~15 ms instead of 3). The 488 "free" rows of p0 were the standby rows of the experts lent to the 5090; the base 9daa13d28b
recomputed its own unchanged results ~11 times a second. And every extend batch gave 4-5 lent levels back (GIVE-BACK of 108-131 experts) which the
decode grew again ~1 s later.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import logging
import time
import types

import numpy as np
import pytest

from flliper.srt import formhp_lend_rows as LR
from flliper.srt.layers.moe import formhp_placer as PL

HOST, P1, P2, CPU = 0, 1, 2, 3
ST4 = (PL.Stage("5090", HOST, 0), PL.Stage("p0", P1, 1), PL.Stage("p1", P2, 2), PL.Stage("cpu", CPU, None))
BRAKE = "FLLIPER_FORMHP_PLACER_SAME_INPUT_S"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PLACER", raising=False)
    monkeypatch.delenv(BRAKE, raising=False)
    monkeypatch.delenv(LR.REGROW_DECODE_ENV, raising=False)
    PL.reset_for_tests()
    LR.reset_for_tests()
    yield
    PL.reset_for_tests()
    LR.reset_for_tests()


def _snap(heat, tier, rows, standby=None, ep=1, events=(("commit", 1),)):
    heat = np.atleast_2d(np.asarray(heat, np.float64))
    tier = np.asarray(tier).reshape(heat.shape)
    L = heat.shape[0]
    return PL.Snapshot(epoch=ep, mode="decode", heat=heat, tier_of=tier, stages=ST4, rows={t: np.full(L, v, np.int64) for t, v in rows.items()},
                       lent=np.zeros(L, np.int64), inflight={}, events=events,
                       standby={t: np.full(L, v, np.int64) for t, v in (standby or {}).items()})


# --- the d980a03d27 shape: 4 experts on the 5090 (two of them lent), p0 holds 2 and the 2 STANDBY rows of the lent ones, p1 holds 2 hotter ones ---
HEAT = [100, 90, 80, 70, 30, 20, 50, 40]
TIER = [HOST, HOST, HOST, HOST, P1, P1, P2, P2]
ROWS = {HOST: 5, P1: 5, P2: 5}


# ------------------------------------------------------------------------------------------------------------- (2) standby rows are taken
def test_a_lent_experts_standby_rows_are_no_free_rows_for_an_ascent():
    r = PL.solve(_snap(HEAT, TIER, ROWS, standby={P1: 2}))
    assert r.reasons["aufstieg-frei"] == 0, r.reasons                 # p0 is full: its free-looking rows hold the lent experts' bytes
    assert r.k_sum[1] == 5 - 1 - 2                                    # K = R - B - V - standby
    assert list(r.soll[0][4:]) == [1, 2, 1, 2]                        # p0 keeps its sitting 4 and takes the hotter 6 by a swap (tausch-voll)


def test_mutant_without_the_standby_rows_the_placer_sees_free_rows_on_p0():
    """MUTANT (the placer before nemochonk-1222): p0's standby rows look free -- two ascents p1 -> p0 into rows the exchange never fills (the
    operation's aufstieg-frei:488, the same D at every job)."""
    r = PL.solve(_snap(HEAT, TIER, ROWS))
    assert r.reasons["aufstieg-frei"] == 2 and r.k_sum[1] == 5 - 1


def test_the_snapshot_counts_the_lend_books_standby_rows_per_card_and_layer(monkeypatch):
    L, E = 2, 8
    drv = types.SimpleNamespace(executor=types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=np.array([TIER, TIER])),
                                                               heat=np.array([HEAT, HEAT], np.float64)),
                                _cap=lambda l, t: 5, job=None, settings=None)
    monkeypatch.setattr(PL, "_stages_of", lambda d: ST4)
    monkeypatch.setattr(PL, "probe_cards", lambda stages, missing: ({}, {}, {}))
    LR._INSTALLED["lend"] = types.SimpleNamespace(standby_rows=lambda: {(P1, 0): {3, 4}, (P1, 1): {7}, (P2, 1): {9}})
    snap = PL._snapshot_once(drv, 1, (), time.perf_counter())
    assert list(snap.standby[P1]) == [2, 1] and list(snap.standby[P2]) == [0, 1] and snap.tier_of.shape == (L, E)


# ------------------------------------------------------------------------------------------------------------- (1) the idle brake
def _placer():
    pl = PL.Placer()
    pl.sync = True
    pl.keep_lines = 64
    return pl


def _counting_solve(monkeypatch):
    calls = []
    orig = PL.solve

    def solve(s):
        calls.append(s.epoch)
        return orig(s)

    monkeypatch.setattr(PL, "solve", solve)
    return calls


def _run(pl, n, tier=TIER, heat_drift=True):
    mk = lambda d, ep, ev: _snap([h * (1.0 + (0.001 * ep if heat_drift else 0.0)) for h in HEAT], tier, ROWS, ep=ep, events=ev)  # noqa: E731
    for _ in range(n):
        pl.note_event("commit")
        pl.step(None, mk)


def test_the_same_input_is_computed_once_and_the_last_result_stands_for_the_newer_epochs(monkeypatch):
    monkeypatch.setenv(BRAKE, "60")
    calls = _counting_solve(monkeypatch)
    pl = _placer()
    _run(pl, 20)                                                      # the heat drifts, the placement question stays the same
    assert len(calls) == 1 and pl.counters["skipped_same_input"] == 19 and len(pl.lines) == 1
    assert pl.last.snap_epoch == pl.epoch                             # the decide path's age rule sees a fresh result
    moved = list(TIER)
    moved[6] = P1                                                     # an expert moved: a new question
    _run(pl, 3, tier=moved)
    assert len(calls) == 2 and len(pl.lines) == 2
    assert "same_input=21" in pl.summary_text()


def test_the_brake_refreshes_after_its_window(monkeypatch):
    monkeypatch.setenv(BRAKE, "0.05")
    calls = _counting_solve(monkeypatch)
    pl = _placer()
    _run(pl, 2)
    assert len(calls) == 1
    time.sleep(0.06)
    _run(pl, 1)
    assert len(calls) == 2


def test_mutant_without_the_brake_every_job_computes_the_same_result_again(monkeypatch):
    """MUTANT (the placer before nemochonk-1222, FLLIPER_FORMHP_PLACER_SAME_INPUT_S=0): 20 commits, 20 identical computations -- d980a03d27's 326 in
    6.5 s at 7.9 ms each."""
    monkeypatch.setenv(BRAKE, "0")
    calls = _counting_solve(monkeypatch)
    pl = _placer()
    _run(pl, 20)
    assert len(calls) == 20 and pl.counters["skipped_same_input"] == 0
