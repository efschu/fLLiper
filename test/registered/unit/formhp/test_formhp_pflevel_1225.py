# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 FORMHP-PFLEVEL: a routed prompt window's experts in host RAM over the CPU and all cards in one split, every side done at one time.

Device (422B): 220 new rows took 1 409 ms, 222 took 2 162 -- the x4 card had 36 experts in the one and 565 in the other. CPU only, one file, plain pytest.
"""

from __future__ import annotations

import itertools
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.formhp_placement import TIER_CPU
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pfbal as PB
from flliper.srt.layers.moe import formhp_pflevel as LV
from flliper.srt.layers.moe.formhp_prefill_cpu_split import PrefillCpuSplit
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

CAPS = [1 << 30, 51, 51, 15, 15]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (LV.ENV, LV.ENV_ASIDE, LV.ENV_WAVE, LV.ENV_AHEAD):
        monkeypatch.delenv(k, raising=False)


# ---------------------------------------------------------------------------------------------------------------------
# the split
# ---------------------------------------------------------------------------------------------------------------------
def _end(k, n, cum, cpu_lead, lead, per):
    return max(([cpu_lead + cum[k - 1]] if k else []) + [lead[c] + per[c] * n[c] for c in range(len(n)) if n[c]], default=0.0)


@pytest.mark.parametrize("seed", range(12))
def test_no_other_split_ends_earlier(seed):
    rng = np.random.default_rng(seed)
    N, nc = int(rng.integers(1, 9)), 3
    lead, per = rng.uniform(0, 3, nc).tolist(), rng.uniform(0.2, 3, nc).tolist()
    caps = [1 << 30, int(rng.integers(0, 5)), int(rng.integers(0, 5))]
    cum, cpu_lead = np.cumsum(np.sort(rng.uniform(0.2, 2, N))), float(rng.uniform(0, 1))
    took, end = LV.first_done(cum, cpu_lead, lead, per, caps, N)
    assert took.sum() == N and all(took[1 + c] <= caps[c] for c in range(nc))
    assert end == pytest.approx(_end(int(took[0]), took[1:].tolist(), cum, cpu_lead, lead, per))
    best = min(_end(k, n, cum, cpu_lead, lead, per) for k in range(N + 1) for n in itertools.product(range(N + 1), repeat=nc)
               if k + sum(n) == N and all(n[c] <= caps[c] for c in range(nc)))
    assert end == pytest.approx(best)


def _level(per, lead=None, cpu_lead=0.4):
    lv = LV.Level(len(per), emit=lambda line: None)
    assert lv.begin_round(1, per, 0.1)
    lv.per, lv.cpu_lead = [float(v) for v in per], cpu_lead
    if lead is not None:
        lv.lead = list(lead)
    return lv


def test_the_cpu_gets_the_fewest_rows_this_card_the_most_and_nobody_gets_one_twice():
    rng = np.random.default_rng(3)
    rows, cnt = np.sort(rng.choice(300, 101, replace=False)), np.maximum(1, np.round(np.exp(rng.normal(0.5, 1.2, 101)))).astype(int)
    lv = _level([0.85, 1.6, 1.6, 3.4, 4.1])
    p = lv.plan(rows, cnt, 0.4 * np.maximum(1.0, 0.45 * cnt), CAPS)
    every = p.cpu_rows + [r for v in p.split.values() for r in v]
    assert sorted(every) == rows.tolist() and len(set(every)) == 101
    c = dict(zip(rows.tolist(), cnt.tolist()))
    loaded = [r for v in p.split.values() for r in v]
    assert max(c[r] for r in p.cpu_rows) <= min(c[r] for r in loaded)
    assert min(c[r] for r in p.split[0]) >= max(c[r] for r in p.split[4])
    assert len(p.split[0]) > len(p.split[1]) >= len(p.split[3]) >= len(p.split[4])
    # every side ends within one expert of the others
    ends = [lv.cpu_lead + p.cpu_ms] + [lv.lead[k] + lv.price(k) * len(p.split[k]) for k in range(3)]
    ends[1] += lv.beside * sum(len(p.split[k]) for k in lv.near)
    assert lv.near == [1, 2] and lv.beside > 0.0
    assert max(ends) - min(ends) <= 1.7 and p.end_ms == pytest.approx(max(ends), abs=1.7)


def test_the_slow_card_gets_what_it_can_finish_with_the_others_and_never_its_whole_ring():
    """222 rows: the 3080s' copies had slowed to 2.0 ms an expert, the x4 card's were 2.9 -- no 2.5 x any more, so its copies cost nothing in the old price."""
    tab = np.zeros((5, PC.N_ST))
    tab[:, PC.ST_N], tab[:, PC.ST_CONV], tab[:, PC.ST_CET], tab[:, PC.ST_COMP], tab[:, PC.ST_RES] = 5, 0.01, 1e-5, 2e-4, 1e-4
    tab[:, PC.ST_H2D], tab[:, PC.ST_STALL] = [0.8, 2.0, 2.0, 4.0, 2.9], [0.75, 1.75, 1.8, 1.9, 0.12]     # (stalls of wide rounds, where the x4 card's copies hide)
    counts = {r: 6.0 for r in range(53)}
    old = PB.PfBal(cuda=False).terms(tab, 222, counts, rt_T=7.0)
    got, _ = PB.waterfill(list(counts), old.fixed, old.cost, CAPS, probe=1)
    assert len(got[4]) == 15                                                    # its whole ring: 43 ms of copies in a window that is done in 20
    lv = _level((tab[:, PC.ST_H2D] + tab[:, PC.ST_CONV]).tolist())
    p = lv.plan(np.arange(97), np.where(np.arange(97) < 44, 1, 6), np.where(np.arange(97) < 44, 0.4, 0.9), CAPS)
    assert len(p.split[4]) <= 6 and lv.lead[4] + lv.price(4) * len(p.split[4]) <= p.end_ms


def test_rows_only_this_card_can_load_stay_here_and_rows_already_here_cost_no_link():
    lv = _level([1.0, 1.0, 1.0])
    rows, cnt = np.arange(40), np.full(40, 3)
    ok = rows < 10                                                              # 30 of 40 only this card can load, more than its share
    p = lv.plan(rows, cnt, np.full(40, 1e6), [1 << 30, 99, 99], readable=ok)
    assert not p.cpu_rows and all(r < 10 for c in (1, 2) for r in p.split[c]) and set(range(10, 40)) <= set(p.split[0])
    assert sorted(r for v in p.split.values() for r in v) == rows.tolist()
    q = lv.plan(rows, cnt, np.full(40, 1e6), [1 << 30, 99, 99], here=[2, 3, 5, 77])
    assert {2, 3, 5} <= set(q.split[0]) and 77 not in q.split[0] and q.end_ms < lv.plan(rows, cnt, np.full(40, 1e6), [1 << 30, 99, 99]).end_ms
    assert sorted(r for v in q.split.values() for r in v) == rows.tolist()


def test_nothing_routed_one_expert_no_partner_and_an_unpriced_cpu():
    lv = _level([1.0, 1.0, 1.0])
    p = lv.plan(np.zeros(0, int), np.zeros(0, int), np.zeros(0), [1 << 30, 9, 9])
    assert p.cpu_rows == [] and all(v == [] for v in p.split.values()) and p.end_ms == 0.0
    p = lv.plan(np.array([7]), np.array([1]), np.array([0.3]), [1 << 30, 9, 9])
    assert p.cpu_rows == [7]
    p = lv.plan(np.arange(5), np.ones(5, int), np.full(5, 1e6), [1 << 30, 0, 0])   # partners without a ring, a CPU tier nobody priced: this card takes all
    assert p.split[0] == [0, 1, 2, 3, 4] and not p.cpu_rows


# ---------------------------------------------------------------------------------------------------------------------
# the prices
# ---------------------------------------------------------------------------------------------------------------------
def test_refit_finds_the_line_and_a_round_of_one_size_moves_neither_part_alone():
    pts = [(n, 4.0 + 1.5 * n) for n in range(3, 22)] * 2
    lead, per = 3.0, 0.4
    for _ in range(6):
        lead, per = LV.refit(lead, per, pts)
    assert lead == pytest.approx(4.0, abs=0.35) and per == pytest.approx(1.5, abs=0.03)
    l2, p2 = LV.refit(3.0, 1.0, [(10, 19.0)] * 36)                              # every window 10 experts, 19 ms: 6 ms more than priced
    assert l2 + 10 * p2 == pytest.approx(19.0, abs=1.0) and 3.5 < l2 < 7.0 and 1.1 < p2 < 1.7
    assert LV.refit(3.0, 1.0, []) == (3.0, 1.0)
    l3, p3 = LV.refit(3.0, 1.0, [(10, 4000.0)] * 2 + [(10, 13.0)] * 34)         # two windows behind a page fault
    assert l3 + 10 * p3 < 16.0
    l4, p4 = LV.refit(3.0, 1.0, [(10, 0.0)] * 200, floor=0.2)
    assert p4 >= 0.2 and l4 >= 0.0


class _World:
    """One link and one RAM for all: a card's copies run at its own rate, all of them together at most at the link's; the CPU slows them and they slow the CPU."""

    ALONE, BESIDE, LINK = np.array([24.0, 10.5, 10.5, 6.0, 3.2]), np.array([15.5, 6.7, 6.7, 3.3, 2.9]), 24.5
    START, TAIL, MB = np.array([2.6, 2.0, 2.1, 2.6, 3.6]), np.array([2.5, 1.5, 1.5, 3.0, 4.0]), 8.29

    def window(self, n, k):
        left, t, ends, cpu, cpu_end = np.array(n, float) * self.MB, 0.0, np.zeros(5), 0.27 * k, 0.4 if k == 0 else None
        while (left > 1e-9).any() or cpu_end is None:
            run, busy = (left > 1e-9) & (self.START <= t + 1e-9), cpu_end is None and t >= 0.4
            r = np.where(run, self.BESIDE if busy else self.ALONE, 0.0)
            r *= min(1.0, self.LINK / r.sum()) if r.sum() else 1.0
            slow = 1 + 0.45 * min(1.0, r.sum() / 22.0)
            steps = [left[i] / r[i] for i in range(5) if run[i]] + [self.START[i] - t for i in range(5) if left[i] > 1e-9 and not run[i]]
            steps += [cpu * slow] if busy else ([0.4 - t] if cpu_end is None else [])
            d = max(1e-9, min(steps))
            left = np.where(run, left - r * d, left)
            cpu -= d / slow if busy else 0.0
            t += d
            ends = np.where(run & (left <= 1e-9), t, ends)
            cpu_end = t if busy and cpu <= 1e-9 else cpu_end
        return np.maximum(ends, self.START) + self.TAIL, cpu_end


@pytest.mark.parametrize("published", [[0.8, 1.3, 1.3, 2.7, 3.3], [5.0] * 5, [0.8, 2.0, 2.0, 4.0, 0.2]])
def test_from_any_start_the_sides_end_together_after_a_few_passes(published):
    rng, world = np.random.default_rng(5), _World()
    lv, scale, spread, took = LV.Level(5, emit=lambda line: None), 1.0, [], []
    for rnd in range(12):
        T = int(rng.choice([98, 156, 220, 319, 428, 926]))
        lv.begin_round(rnd, published, 0.32)
        ends = []
        for _layer in range(36):
            N = int(np.clip(rng.normal(3.0 * T ** 0.62, 12), 8, 230))
            cnt = np.maximum(1, np.round(np.exp(rng.normal(0.5, 1.0, N)))).astype(int)
            p = lv.plan(np.arange(N), cnt, scale * np.maximum(0.24, 0.1 * cnt), CAPS)
            n, k = [len(p.split[c]) for c in range(5)], len(p.cpu_rows)
            e, ce = world.window(n, k)
            if k:
                scale = 0.7 * scale + 0.3 * scale * min(2.0, max(0.5, (ce - 0.4) / max(1e-9, p.cpu_ms)))
            busy = [e[c] for c in range(5) if n[c]] + ([ce] if k else [])
            ends.append((max(busy), np.mean([max(busy) - v for v in (e[0], e[1], e[2], ce)])))       # how long the four that carry the window wait for the last one
            lv.note(n=n, cpu_n=k, end_ms=p.end_ms, arrivals={c: (e[c], True) for c in range(1, 5)}, host=(0.0, 0.0, e[0]), cpu=(0.4, ce) if k else None)
        lv.end_round(T, ms=lambda a, b: b - a)
        spread.append(np.mean([s / m for m, s in ends]))
        took.append(np.mean([m for m, _s in ends]))
    assert np.mean(spread[4:]) < 0.15, spread                                    # (the split of before: the 5090 waits 0.7 of the window, the CPU 0.3)
    assert all(LV.LEAD_MAX_MS > v >= 0 for v in lv.lead) and lv.price(4) > 1.5 * lv.price(1) > 1.5 * lv.price(0) * 0.9


class _Server:
    """A level, and the passes that come in the world of one link."""

    def __init__(self, seed=5, published=(0.8, 1.3, 1.3, 2.7, 3.3)):
        self.rng, self.world, self.lv, self.scale, self.published, self.rnd = np.random.default_rng(seed), _World(), LV.Level(5, emit=lambda line: None), 1.0, published, 0

    def pass_(self, T, caps=CAPS):
        """-> (ms its windows took, ms by which this card's end was off in the mean)."""
        lv, rng, took, off = self.lv, self.rng, 0.0, []
        lv.begin_round(self.rnd, self.published, 0.32)
        self.rnd += 1
        for _layer in range(36):
            N = int(np.clip(rng.normal(3.0 * T ** 0.62, 12), 8, 230))
            cnt = np.maximum(1, np.round(np.exp(rng.normal(0.5, 1.0, N)))).astype(int)
            p = lv.plan(np.arange(N), cnt, self.scale * np.maximum(0.24, 0.1 * cnt), caps)
            n, k = [len(p.split[c]) for c in range(5)], len(p.cpu_rows)
            e, ce = self.world.window(n, k)
            if k:
                self.scale *= 0.7 + 0.3 * min(2.0, max(0.5, (ce - 0.4) / max(1e-9, p.cpu_ms)))
            took += max([e[c] for c in range(5) if n[c]] + ([ce] if k else []))
            off += [abs(p.end_ms - e[0])] if n[0] else []
            lv.note(n=n, cpu_n=k, end_ms=p.end_ms, arrivals={c: (e[c], True) for c in range(1, 5)}, host=(0.0, 0.0, e[0]), cpu=(0.4, ce) if k else None)
        lv.end_round(T, ms=lambda a, b: b - a)
        return took, float(np.mean(off))


@pytest.mark.parametrize("seed", range(3))
def test_the_3080s_load_many_in_one_prompt_and_few_in_the_next(monkeypatch, seed):
    """Their large ring is back in time or it is not. This card's copies go over the same link."""
    def play(beside):
        monkeypatch.setenv(LV.ENV_BESIDE, beside)
        s = _Server(seed)
        got = [s.pass_(700, CAPS if i % 2 else [CAPS[0], 3, 3, *CAPS[3:]]) for i in range(20)][6:]
        return np.mean([t for t, _ in got]), np.mean([o for _, o in got])

    (was, off), (now, off_now) = play("0"), play("1")
    assert now < 0.9 * was and off_now < 0.6 * off, (was, now, off, off_now)


def test_a_prompt_of_a_few_rows_does_not_say_what_the_thirtieth_expert_costs(monkeypatch):
    """Start 55 of the DeepSeek-V4.1: prompts of 20, 21 and 36 rows set this card's price from 1.12 ms an expert to the least there is, 0.43, and the next one, 493 rows, took 2.1 s instead of 1.6."""
    N, got = 110, {}

    def pass_(lv, rows, window):
        lv.begin_round(lv.round_no + 1, [1.0, 1.0, 1.0, 9.0, 9.0], 0.43)
        for i in range(40):
            lv.note(cpu=(0.4, 40.0), end_ms=40.0, **window(i))
        lv.end_round(rows, ms=lambda a, b: b - a)

    long = lambda start, per: lambda i: dict(n=[20 + i % 17, 14, 14, 0, 0], cpu_n=50, arrivals={c: (8.0 + 1.6 * 14, True) for c in (1, 2)}, host=(0.0, 0.0, start + per * (20 + i % 17) + 0.43 * 28))  # noqa: E731
    few = lambda i: dict(n=[1 + i % 2, i % 5 == 0, 0, 0, 0], cpu_n=14, arrivals={1: (6.0, True)}, host=(0.0, 0.0, 5.0 + 0.1 * (i % 3)))  # noqa: E731
    share = lambda lv: len(lv.plan(np.arange(N), np.ones(N, int), np.full(N, 0.6), CAPS).split[0])  # noqa: E731
    for beside in ("0", "1"):
        monkeypatch.setenv(LV.ENV_BESIDE, beside)
        lv = LV.Level(5, emit=lambda line: None)
        for _ in range(3):
            pass_(lv, 700, long(6.0, 0.8))
        before, price = share(lv), lv.price(0)
        for _ in range(3):
            pass_(lv, 20, few)
        got[beside] = before, share(lv), price, lv.price(0)
    before, after, price, left = got["0"]
    assert left < 0.5 and after > 1.4 * before, got
    before, after, price, left = got["1"]
    assert price == pytest.approx(0.85, abs=0.1) and left == pytest.approx(price, abs=0.15) and 0 < before and abs(after - before) <= 6, got
    pass_(lv, 700, long(4.0, 1.6))                                  # .. and one long prompt is enough to say something else
    assert lv.lead[0] + 28 * lv.price(0) == pytest.approx(4.0 + 28 * 1.6, abs=4.0)


def test_a_card_that_has_one_or_two_in_every_window_goes_on_learning_from_them():
    lv = LV.Level(2, emit=lambda line: None)
    for rnd in range(9):
        lv.begin_round(rnd, [1.0, 3.0], 0.43)
        for i in range(40):                                         # (many at first, at its published price; then few, and each of them dearer)
            n = 15 if rnd == 0 else 1 + i % 2
            lv.note(n=[20, n], cpu_n=9, end_ms=40.0, arrivals={1: (5.0 + 3.0 * n if rnd == 0 else 4.0 + 9.0 * n, True)}, host=(0.0, 0.0, 30.0), cpu=(0.4, 30.0))
        lv.end_round(500, ms=lambda a, b: b - a)
        if rnd == 0:
            assert lv.price(1) < 4.0
    assert lv.price(1) == pytest.approx(9.0, abs=1.5) and lv.size2[1] < 4.0, (lv.price(1), lv.size2)


def test_switched_off_the_prices_are_those_of_the_pass_before(monkeypatch):
    monkeypatch.setenv(LV.ENV_BESIDE, "0")
    lv = LV.Level(3, emit=lambda line: None)
    lv.begin_round(1, [1.0, 1.0, 1.0], 0.4)
    pts = [(n, 5.0 + 0.9 * n) for n in range(4, 24)]
    want = LV.refit(lv.lead[0], 1.0, pts, floor=0.4)
    for n, ms in pts:
        lv.note(n=[n, 9, 9], cpu_n=0, end_ms=20.0, arrivals={}, host=(0.0, 0.0, ms))
    line = lv.end_round(500, ms=lambda a, b: b - a)
    assert (lv.lead[0], lv.per[0]) == want and lv.beside == 0.0 and " beside=" not in line
    monkeypatch.setenv(LV.ENV_BESIDE, "1")
    lv.begin_round(9, [1.0, 1.0, 1.0], 0.4)
    assert lv.beside == 0.4                                                     # (asked at every pass's first window)


def test_a_card_without_an_expert_for_a_round_goes_back_towards_its_published_price():
    lv = _level([1.0, 1.0, 9.0])
    lv.seed = [1.0, 1.0, 3.0]
    for _ in range(8):
        lv.note(n=[4, 4, 0], cpu_n=2, end_ms=7.0, arrivals={1: (7.0, True), 2: (3.0, True)}, cpu=(0.4, 6.0))
        lv.end_round(100)
        lv._win = []
    assert 3.0 < lv.per[2] < 3.7 and lv.price(1) == pytest.approx(1.0, abs=0.1)


def test_a_card_priced_out_comes_back():
    """A lead of 30 ms (measured while another card's copies held the link) kept both 3080s out of every short pass for good: nothing taken, nothing measured."""
    assert LV.refit(3.0, 1.0, [(30, 45.0), (31, 45.5)] * 18)[0] <= LV.LEAD_MAX_MS
    lv = _level([1.0, 1.0, 1.0], lead=[3.0, 12.0, 3.0])
    n = [len(lv.plan(np.arange(20), np.ones(20, int), np.full(20, 1.0), [1 << 30, 99, 99]).split[1])]
    for _ in range(4):
        lv.note(n=[4, 0, 4], cpu_n=4, end_ms=7.0, arrivals={1: (3.0, True), 2: (7.0, True)}, cpu=(0.4, 6.0))
        lv.end_round(100)
        n.append(len(lv.plan(np.arange(20), np.ones(20, int), np.full(20, 1.0), [1 << 30, 99, 99]).split[1]))
    assert n[0] == 0 and n[-1] >= 2


def test_a_partial_that_was_in_before_the_host_looked_only_lowers_a_price():
    lv = _level([1.0, 1.0, 1.0])
    for _ in range(36):
        lv.note(n=[4, 4, 4], cpu_n=0, end_ms=7.0, arrivals={1: (30.0, False), 2: (4.0, False)})
    lv.end_round(100)
    assert (lv.lead[1], lv.per[1]) == (3.0, 1.0) and lv.lead[2] + 4 * lv.per[2] < 5.5


def test_the_line_names_who_was_last(monkeypatch):
    lines = []
    lv = LV.Level(3, emit=lines.append)
    lv.begin_round(8, [1.0, 1.0, 1.0])
    lv.note(n=[5, 4, 3], cpu_n=6, here=2, end_ms=8.0, arrivals={1: (8.0, True), 2: (11.0, True)}, host=(1.0, 2.0, 9.0), cpu=(0.6, 7.0))
    lv.end_round(220, ms=lambda a, b: b - a, extra="cpu_ms=6.4")
    assert len(lines) == 1 and "round=8 tokens=220 windows=1 experts=cpu:6,host:5,peer1:4,peer2:3,here:2 " in lines[0]
    assert "last=peer2:1" in lines[0] and "end_ms=11.0" in lines[0] and "cpu_ms=6.4" in lines[0]
    assert lv.end_round(220) == ""                                              # a round without a routed window says nothing
    monkeypatch.setenv(LV.ENV, "0")
    assert not lv.begin_round(9, [1.0, 1.0, 1.0]) and not lv.aside


# ---------------------------------------------------------------------------------------------------------------------
# the window: every lookup computed once, whatever side takes it
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def rig_factory():
    import test_formhp_worker_forward_wp11 as wp11

    rigs = []

    def make(**kw):
        r = wp11.Rig(**kw)
        rigs.append(r)
        return r

    yield make
    for r in rigs:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


def _wire(rig, *, cpu_us=100.0, engine_fails=False):
    import test_formhp_peercold_1026 as pct
    from flliper.srt import formhp_worker_forward as fw

    stream, sh, _lines = pct._wire(rig)
    cpu_apply, calls = rig.arenas[TIER_CPU].apply, []

    def engine(layer, h, slots, w):
        import threading

        calls.append((threading.current_thread().name, layer, int(h.shape[0]), int((slots >= 0).sum())))
        if calls[-1][0].startswith("formhp-pfhyb-cpu"):
            assert bool((slots >= 0).any(dim=1).all())                          # beside the window: only token rows with a lookup of the CPU's
        if engine_fails:
            raise RuntimeError("no row kernel (test)")
        return fw.reference_masked_partial(cpu_apply, layer, h.to(torch.float32), slots, w)

    rig.host.cpu_split = PrefillCpuSplit(engine, cpu_per_expert_us=cpu_us, cpu_per_row_us=cpu_us / 2, rates=lambda: (0.1, 0.01, 0.0))
    rig.host.peer_cold.bal = PB.PfBal(cuda=False, emit=lambda line: None)
    level_lines = []
    rig.host.peer_cold.level = LV.Level(rig.host.peer_cold.n_cards, emit=level_lines.append)
    return stream, calls, level_lines


@pytest.mark.parametrize("aside", ["1", "0"])
@pytest.mark.parametrize("rows", [5, 8, 12, 21])
def test_a_routed_window_is_exact_with_one_split(rig_factory, monkeypatch, aside, rows):
    monkeypatch.setenv(LV.ENV_ASIDE, aside)
    rig = rig_factory()
    _stream, calls, lines = _wire(rig, cpu_us=2000.0)                           # an expert: 2 ms on the CPU against 3 until a card starts -- in the first round, before the box is measured
    for _ in range(3):
        rig.forward(rows)                                                       # held against the dense reference, exactly
    rig.close()
    pc = rig.host.peer_cold
    assert calls and lines and (rows < 12 or pc.stats["peer1"] + pc.stats["peer2"] > 0)
    assert all((name.startswith("formhp-pfhyb-cpu")) == (aside == "1") for name, *_r in calls)
    assert not pc.level_split and f"aside={aside}" in lines[-1]
    taken = sum(int(v) for v in __import__("re").findall(r"experts=cpu:(\d+),host:(\d+),peer1:(\d+),peer2:(\d+)", lines[-1])[0])
    assert taken > 0


def test_off_is_the_two_rules_of_before(rig_factory, monkeypatch):
    monkeypatch.setenv(LV.ENV, "0")
    rig = rig_factory()
    _stream, calls, lines = _wire(rig)
    seen = []
    old = rig.host.cpu_split.decide_arrays
    rig.host.cpu_split.decide_arrays = lambda r, c: seen.append(1) or old(r, c)
    rig.forward(12)
    rig.close()
    assert seen and not lines and all(not n.startswith("formhp-pfhyb-cpu") for n, *_r in calls)


def test_a_cpu_part_that_fails_beside_the_window_is_loaded_here_by_name(rig_factory, caplog):
    rig = rig_factory()
    stream, calls, lines = _wire(rig, cpu_us=0.01, engine_fails=True)
    with caplog.at_level("WARNING"):
        rig.forward(12)                                                         # exact although the CPU computed nothing
    rig.close()
    assert calls and "FORMHP-PFLEVEL CPU-PART FALLBACK" in caplog.text and "no row kernel (test)" in caplog.text


@pytest.mark.parametrize("fails", [False, True])
def test_a_pass_that_counts_who_computed_what_sees_the_cpu_part(rig_factory, monkeypatch, fails):
    """98e0d0b7ff (FORMHP-PASS-TALLY): a lookup nobody counted is an ERROR there. This state of the code has no such module; the part is handed to it where it is."""
    import contextlib

    seen, inside = [], []

    @contextlib.contextmanager
    def named(who):
        inside.append(who)
        yield

    me = types.SimpleNamespace(rows_of=lambda who, tok, slots, w, y, layer: seen.append((who, layer, int(tok.numel()), int((slots >= 0).sum()), tuple(y.shape)[0], float(w[slots < 0].abs().sum()))))
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_pass_tally", types.SimpleNamespace(now=lambda: me, named=named))
    rig = rig_factory()
    _stream, calls, _lines = _wire(rig, cpu_us=0.01, engine_fails=fails)
    rig.forward(12)
    rig.close()
    aside = [c for c in calls if c[0].startswith("formhp-pfhyb-cpu")]
    assert aside
    if fails:
        assert not seen and inside == ["rescued"] * len(aside)
    else:
        assert [(w, l, n, k) for w, l, n, k, _r, _z in seen] == [("cpu", l, n, k) for _t, l, n, k in aside] and all(r == n and z == 0.0 for _w, _l, n, _k, r, z in seen) and not inside


def test_a_split_that_fails_leaves_the_window_to_the_rules_of_before(rig_factory, caplog):
    rig = rig_factory()
    _stream, _calls, lines = _wire(rig)
    rig.host.peer_cold.level.plan = lambda *a, **k: 1 / 0
    with caplog.at_level("ERROR"):
        rig.forward(12)
    rig.close()
    assert "FORMHP-PFLEVEL: the split failed" in caplog.text and not lines


def test_the_split_the_window_made_is_the_one_the_board_carries(rig_factory):
    rig = rig_factory()
    _stream, _calls, _lines = _wire(rig)
    pc, plans = rig.host.peer_cold, {}
    old = pc.level.plan

    def plan(*a, **k):
        p = old(*a, **k)
        plans[len(plans)] = p
        return p

    pc.level.plan = plan
    rig.forward(12)
    rig.close()
    want = plans[max(plans)]
    last = max(pc.last)
    assert pc.last[last] == want.split


def test_a_stale_split_is_never_used():
    sh = PC.create_local({"layers": 2, "rows": 8, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 128})
    sh.offs[:] = 0
    pc = PC.HostPeerCold(sh, layers=2, stream_all_min=1 << 30)
    pc.level = LV.Level(pc.n_cards, emit=lambda line: None)
    assert pc.level_on(4)
    pc.level_split[0] = {0: [1], 1: [2], 2: [3]}                                # of another window
    import test_formhp_peercold_1026 as pct

    got = pc.assign(0, 0, torch.full((4, 2), -1, dtype=torch.int32), [pct._E() for _ in range(8)], 4, stream=True, n_cold=-1, counts_host={1: 2.0, 2: 1.0, 5: 1.0})
    rows = sorted(r for v in pc.last[0].values() for r in v)
    assert rows == [1, 2, 5] and got == pc.last[0][0] and not pc.level_split


def test_both_ways_of_collecting_say_when_each_partial_came(rig_factory):
    rig = rig_factory()
    _wire(rig)
    seen = []
    ex = rig.host.exchange
    old = rig.host.peer_cold.level.note
    rig.host.peer_cold.level.note = lambda **k: seen.append(k["arrivals"]) or old(**k)
    rig.forward(6)                                                              # one chunk a window
    rig.close()
    if ex.collect_ready or (ex.pull and ex.arrival_order):
        assert seen and all(set(a) == {1, 2} and all(v[0] >= 0 for v in a.values()) for a in seen), seen


# ---------------------------------------------------------------------------------------------------------------------
# this card's own share
# ---------------------------------------------------------------------------------------------------------------------
def test_this_card_loads_a_routed_share_in_small_waves_and_stays_exact(monkeypatch):
    import test_formhp_prefill_stream_1026 as ps
    from flliper.srt.layers.moe.formhp_cold_stream import GpuStreamColdWave

    arena = ps.arena(40)
    monkeypatch.setattr(LV, "_expert_bytes", lambda: 8_292_352)                 # the 422B's
    assert LV.wave_slots(32) == 16
    for env in (None, "8", "1", "64", "x"):                                     # 40 rows: 16 at a time; 8; 1; never above the wide windows' wave (32), which it is when nothing can be read
        monkeypatch.delenv(LV.ENV_WAVE, raising=False)
        if env is not None:
            monkeypatch.setenv(LV.ENV_WAVE, env)
        cs = GpuStreamColdWave({0: arena}, device="cpu", wave=32, tier_fn=ps.marlin_dense_tier_fn, pin=False, stream_all_min=1 << 30)
        h, slots, w = ps.window(3, T=60, cold=40, n_rows=40)
        rows = sorted(int(r) for r in torch.unique(slots[slots >= 0]).tolist())
        got = cs(0, h, slots, w, rows=rows)
        ps.assert_near(got, ps.dense_reference(arena, h, slots, w))
        assert cs.stats["waves"] == -(-len(rows) // {None: 16, "8": 8, "1": 1, "64": 32, "x": 32}[env])
    monkeypatch.delenv(LV.ENV_WAVE)
    monkeypatch.setattr(LV, "_expert_bytes", lambda: 2_764_824)
    assert LV.wave_slots(32) == 32                                              # a third of the size: the wave of before
    monkeypatch.setattr(LV, "_expert_bytes", lambda: 1 << 30)
    assert LV.wave_slots(32) == 1
    monkeypatch.setenv(LV.ENV, "0")
    assert LV.wave_slots(32) == 32


def test_rows_copied_ahead_are_named_while_they_are_good():
    import test_formhp_prefill_stream_1026 as ps
    from flliper.srt.layers.moe.formhp_cold_stream import GpuStreamColdWave

    cs = GpuStreamColdWave({0: ps.arena(8), 1: ps.arena(8)}, device="cpu", wave=8, tier_fn=ps.marlin_dense_tier_fn, pin=False, stream_all_min=1 << 30)
    ver = [3]
    cs.ca_tier_version = lambda: ver[0]
    assert cs.ca_rows_here(1) == []
    assert cs.copy_ahead_fill(1, [2, 5, 6]) == 3
    assert cs.ca_rows_here(1) == [2, 5, 6] and cs.ca_rows_here(1) == [2, 5, 6] and cs.ca_rows_here(0) == []      # looked at, not taken
    ver[0] = 4                                                                  # a swap: the bytes may belong to another expert
    assert cs.ca_rows_here(1) == []
    ver[0] = 3
    cs.ca_release_slots("test")
    assert cs.ca_rows_here(1) == []


@pytest.mark.parametrize("env,copies", [({}, False), ({LV.ENV_AHEAD: "1"}, True), ({LV.ENV: "0"}, True)])
def test_a_leveled_pass_makes_no_copies_ahead(rig_factory, monkeypatch, env, copies):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    rig = rig_factory()
    _wire(rig)
    asked, ended = [], []
    rig.host.copy_ahead = types.SimpleNamespace(begin_window=lambda layer, *a, **k: bool(asked.append(layer)), end_window=lambda *a: None, release=lambda: None, last_py_us=0.0,
                                                take_round=lambda *a, **k: ended.append(1) or "")
    rig.forward(12)
    short = len(asked)
    rig.host.cold_stream.stream_all_min = 4                                     # a wide pass is asked as before (its own gate says no)
    rig.forward(12)
    rig.close()
    assert (short > 0) == copies and len(asked) > short


def test_the_price_of_a_pass_books_the_wave_that_is_allocated(monkeypatch):
    from flliper.srt import formhp_chunk_fit as CF

    monkeypatch.setattr(LV, "_expert_bytes", lambda: 8_292_352)
    assert CF._routed_wave(32) == 16 and CF._routed_wave(8) == 8
    sig = CF._routed_wave(0)
    monkeypatch.setenv(LV.ENV, "0")
    assert CF._routed_wave(32) == 32 and CF._routed_wave(0) != sig              # .. and the price memo sees the switch


def test_the_switches_are_in_the_switch_file():
    from flliper.srt import formhp_pf2b_switches as SW

    assert {LV.ENV, LV.ENV_ASIDE, LV.ENV_WAVE, LV.ENV_AHEAD, LV.ENV_BESIDE} <= set(SW.NAMES)
