# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: one take of the decode's counters can cover many rounds.

The host launches a round ahead, so the counters are taken when the decode pauses: a take covers 2, 20, 3000 rounds. With the overlap for constrained batches that is the
rule, not the exception. Two kinds of readers:
* what adds up -- the heat, the lookups per tier, the exchange rule's looks, the decay clock -- takes the whole, with the number of rounds;
* what describes ONE round -- the distinct experts a card touched, set against that round's time (FORMHP-TIER-COST, stored for the next boot; COLD-SOURCE; SEAT-HITS) --
  must not see a sum: 20 rounds touch far more experts than one. It pauses; its figures in force stand. The seat instrument's decode clock goes on.
"""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_class_cost as cc  # noqa: E402
from flliper.srt import formhp_construct as fcn  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

L, E, K, ROWS = 4, 64, 5, 4


class Exec:
    """The cascade executor's part: the live table, the lookups per tier."""

    def __init__(self):
        tier = np.tile(np.array([0] * 40 + [1] * 12 + [2] * 12), (L, 1))
        self.tables = types.SimpleNamespace(tier_of=tier, cpu_row=np.full((L, E), -1))
        self.tier_lookups = {0: 0, 1: 0, 2: 0}
        self.windows, self.adv, self._take_windows = [], 0, 1

    def observe_rows(self, m):
        self.windows.append(self._take_windows)
        for t in self.tier_lookups:
            self.tier_lookups[t] += int(np.asarray(m)[self.tables.tier_of == t].sum())

    def advance_rounds(self, n):
        self.adv += int(n)


class Rec:
    def __init__(self):
        self.total = np.zeros((L, E), np.int64)

    def add_all(self, m):
        self.total += np.asarray(m, np.int64)


def _round(rng):
    m = np.zeros((L, E), np.int32)
    for l in range(L):
        for _ in range(ROWS):
            m[l, rng.choice(E, K, replace=False)] += 1
    return m


def _cost():
    return tc.TierCostRecorder("k", layers=L, top_k=K, max_decode_rows=128, every=1, path="/nonexistent/x.json", emit=lambda *a: None)


def _obs(cost=None):
    ex = Exec()
    o = fcn.ExecutorObserver(ex, E, recorder=Rec(), tier_cost=cost)
    o.cold_source = types.SimpleNamespace(calls=[], on_rows=lambda m, t, c: o.cold_source.calls.append(int(np.asarray(m).sum())))
    o.seat_hits = types.SimpleNamespace(calls=[], on_rows=lambda m, t, r: o.seat_hits.calls.append((None if m is None else int(np.asarray(m).sum()), r)))
    return o, ex


def test_what_adds_up_takes_the_whole_what_describes_one_round_pauses():
    o, ex = _obs(_cost())
    rng = np.random.default_rng(0)
    one = [_round(rng) for _ in range(3)]
    many = sum(_round(rng) for _ in range(20))
    for r, m in enumerate(one):
        o.counts_all(torch.from_numpy(m), r)
    before = (o.tier_cost._round, o.tier_cost._n.copy(), dict(o.tier_cost.rows_hist))
    o.counts_all(torch.from_numpy(many), 22, rounds=20)
    assert np.array_equal(o.recorder.total, sum(one) + many)                     # the heat (the next boot's prior too)
    assert sum(ex.tier_lookups.values()) == int((sum(one) + many).sum())         # the hit share
    assert ex.windows == [1, 1, 1, 20] and ex.adv == 19                          # the exchange rule's windows, the decay clock
    assert o.cold_source.calls == [int(m.sum()) for m in one]
    assert o.seat_hits.calls == [(int(m.sum()), r) for r, m in enumerate(one)] + [(None, 22)]
    assert o.tier_cost._round == before[0] and np.array_equal(o.tier_cost._n, before[1]) and o.tier_cost.rows_hist == before[2] == {ROWS: 3}
    o.counts_all(torch.from_numpy(one[0]), 23)                                    # a take of one round again: it goes on
    assert o.tier_cost._round == before[0] + 1 and o.tier_cost.rows_hist == {ROWS: 4} and o.cold_source.calls[-1] == int(one[0].sum())


@pytest.mark.parametrize("n", [2, 5, 20])
def test_mutant_a_sum_of_rounds_is_taken_for_one_wide_round(n):
    """What the stored cost fit saw until now (a take of up to max_decode_rows / rows = 32 rounds passed its cap): more experts for the time of one round."""
    rng = np.random.default_rng(n)
    rounds = [_round(rng) for _ in range(40)]
    tier = Exec().tables.tier_of
    right, wrong = _cost(), _cost()
    for m in rounds:
        right.on_rows(m, tier)
    for i in range(0, 40, n):
        wrong.on_rows(sum(rounds[i:i + n]), tier)
    per_round = lambda c: float(c._dp.sum() / c._n.sum())  # noqa: E731 -- distinct experts of the busier 3080 a layer
    assert right.rows_hist == {ROWS: 40} and wrong.rows_hist == {ROWS * n: 40 // n}
    assert per_round(wrong) > 1.25 * per_round(right)


def test_the_seat_instruments_clock_goes_on_without_a_sample(monkeypatch):
    ticks = iter([10.0, 10.2, 10.6])
    monkeypatch.setattr(cc.time, "perf_counter", lambda: next(ticks))
    s = cc.SeatHits((1, 2), layers=L, top_k=K, every=16, per_line=2, emit=lambda *a: None)
    s.side = False
    seen = []
    s.decode_cbs.append(lambda busy, rounds: seen.append((round(busy, 3), rounds)))
    tier = Exec().tables.tier_of
    m = _round(np.random.default_rng(1))
    s.on_rows(m, tier, 0)
    s.on_rows(None, tier, 20)                                                     # a take over 20 rounds: its time counts, its counts are no sample
    assert len(s._rows) == 1 and seen == [(0.2, 20)]
    s.on_rows(m, tier, 40)
    assert len(s._rows) in (0, 2) and s.lines == 1 and seen == [(0.2, 20), (0.4, 20)]
