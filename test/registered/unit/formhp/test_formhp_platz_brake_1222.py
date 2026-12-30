# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (CPU only): the placer's idle brake -- the same placement question is computed once.

3966f2b9c4 (the operation's arena base), DEC gate bs1 pass 2: 109 FORMHP-PLATZ lines in 4.5 s (24 a second), every one plans:0 / moves_done 0;
d980a03d27 (the lend on it): 326 in 6.5 s (55-62 a second), the same "p0 d=+488 / p1 d=-488" every time, rechen_ms 7.9 mean -- the rounds turned
into host work (sync 0.0, host_work ~15 ms instead of 3), bs1 184 -> 126 tok/s. A job is handed over at every hard event (the exchange commits
once a round), and the placer computed the unchanged question again each time.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import time

import numpy as np
import pytest

from flliper.srt.layers.moe import formhp_placer as PL

HOST, P1, P2, CPU = 0, 1, 2, 3
ST4 = (PL.Stage("5090", HOST, 0), PL.Stage("p0", P1, 1), PL.Stage("p1", P2, 2), PL.Stage("cpu", CPU, None))
BRAKE = "FLLIPER_FORMHP_PLACER_SAME_INPUT_S"
HEAT = [100, 90, 80, 70, 30, 20, 50, 40]
TIER = [HOST, HOST, HOST, HOST, P1, P1, P2, P2]
ROWS = {HOST: 5, P1: 5, P2: 5}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PLACER", raising=False)
    monkeypatch.delenv(BRAKE, raising=False)
    PL.reset_for_tests()
    yield
    PL.reset_for_tests()


def _snap(heat, tier, ep, events):
    heat = np.atleast_2d(np.asarray(heat, np.float64))
    tier = np.asarray(tier).reshape(heat.shape)
    L = heat.shape[0]
    return PL.Snapshot(epoch=ep, mode="decode", heat=heat, tier_of=tier, stages=ST4, rows={t: np.full(L, v, np.int64) for t, v in ROWS.items()},
                       lent=np.zeros(L, np.int64), inflight={}, events=events)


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


def _run(pl, n, tier=TIER):
    mk = lambda d, ep, ev: _snap([h * (1.0 + 0.001 * ep) for h in HEAT], tier, ep, ev)  # noqa: E731 -- the heat drifts every job
    for _ in range(n):
        pl.note_event("commit")
        pl.step(None, mk)


def test_the_same_input_is_computed_once_and_the_last_result_stands_for_the_newer_epochs(monkeypatch):
    monkeypatch.setenv(BRAKE, "60")
    calls = _counting_solve(monkeypatch)
    pl = _placer()
    _run(pl, 20)                                                      # 20 commits, the placement question unchanged
    assert len(calls) == 1 and pl.counters["skipped_same_input"] == 19 and len(pl.lines) == 1
    assert pl.last.snap_epoch == pl.epoch                             # the decide path's age rule (DECIDE_MAX_AGE) sees a fresh result
    moved = list(TIER)
    moved[6] = P1                                                     # an expert moved: a new question
    _run(pl, 3, tier=moved)
    assert len(calls) == 2 and len(pl.lines) == 2
    assert "same_input=21" in pl.summary_text()


def test_the_default_brake_is_one_second(monkeypatch):
    calls = _counting_solve(monkeypatch)
    pl = _placer()
    _run(pl, 5)
    assert PL.same_input_s() == 1.0 and len(calls) == 1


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
    """MUTANT (the placer before nemochonk-1222, FLLIPER_FORMHP_PLACER_SAME_INPUT_S=0): 20 commits, 20 identical computations."""
    monkeypatch.setenv(BRAKE, "0")
    calls = _counting_solve(monkeypatch)
    pl = _placer()
    _run(pl, 20)
    assert len(calls) == 20 and pl.counters["skipped_same_input"] == 0
