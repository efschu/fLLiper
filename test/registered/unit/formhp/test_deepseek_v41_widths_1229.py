# SPDX-License-Identifier: Apache-2.0
"""How a round of DeepSeek-V4.1 grows where drafts were drawn (models/deepseek_v41_widths). What it must never do: let a draft ride, or not, because of which token it is."""
import math
import random

import pytest

from flliper.srt.models import deepseek_v41_server as S
from flliper.srt.models import deepseek_v41_widths as W
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
ONE = {1: 12.0, 2: 12.9, 3: 14.0, 4: 15.6, 6: 18.2, 8: 20.5, 12: 26.0, 16: 30.0}
MANY = {4: 18.5, 6: 21.0, 8: 23.0, 12: 28.0, 16: 33.0, 20: 37.0, 24: 41.0}


def costs(P):
    return dict(ONE) if P == 1 else {**{p: 14.0 + 1.1 * p for p in range(P, 4)}, **MANY}


def made(g, P):
    """``P`` conversations: how sure of each of five drafts, and what is usual for them."""
    return [[min(0.999, g.random() ** g.choice((0.2, 1.0, 3.0))) for _ in range(5)] for _ in range(P)], [[g.random() for _ in range(5)] for _ in range(P)]


@pytest.mark.parametrize("P", range(1, 9))
def test_whether_a_draft_rides_never_hangs_on_what_follows_from_it(P):
    """THE condition. ``sure[i + 1 ..]`` is reckoned from the token of draft i: whatever stands there, and in the text behind all of them, draft i rides or stays all the same."""
    g, rode = random.Random(P), 0
    for _ in range(1500):
        sure, usual = made(g, P)
        inv, text = [1.0 / g.uniform(0.06, 0.4) for _ in range(P)], [[g.random() ** 0.3 for _ in range(10)] for _ in range(P)]
        go = lambda s, t: W.grow([W.Said(x, 5, [x[0], *u[1:]], lambda x=x, y=y: x + y) for x, u, y in zip(s, usual, t)], costs(P), inv if P > 1 else [1.0])  # noqa: E731
        was = go(sure, text)
        for w in range(P):
            for i in range(5):                                   # another token at draft i of conversation w: all that follows from it is another one
                other = [list(x) for x in sure]
                other[w][i + 1:] = [g.random() for _ in other[w][i + 1:]]
                now = go(other, [[g.random() for _ in t] if k == w else t for k, t in enumerate(text)])
                assert (not was) == (not now)
                if was:
                    rides = [c[w] - 1 > i for c in (was, now)]
                    assert rides[0] == rides[1], (w, i, was, now)
                    rode += rides[0]
    assert rode > 1000


def test_the_look_sees_a_choice_out_of_the_whole_list():
    """MUTANT: how a round is chosen where nothing was drawn. There drafts ride because of what follows from them."""
    g, bad, pace = random.Random(3), 0, S.Pace([1, 2, 3, 4, 6], start=S.Pace.GGUF)
    for _ in range(400):
        (sure,), _usual = made(g, 1)
        n = pace.best(sure)[1]
        for i in range(4):
            other = sure[: i + 1] + [g.random() for _ in sure[i + 1:]]
            bad += (n - 1 > i) != (pace.best(other)[1] - 1 > i)
    assert bad > 10


@pytest.mark.parametrize("P", range(2, 9))
def test_what_may_be_looked_at_is_looked_at(P):
    """Nothing was drawn: the round is the one the whole lists give, as before. (Where somebody has to get a row for fairness' sake the order in which the rows are given is another one, and the round may be a little worse.)"""
    g, cost, none, same = random.Random(10 + P), costs(P), 0, 0
    for _ in range(800):
        lists = [[g.random() ** g.choice((0.1, 0.5, 2.0)) for _ in range(g.choice((0, 2, 5, 9, 15)))] for _ in range(P)]
        inv = [1.0 / g.uniform(0.08, g.choice((0.2, 0.5))) for _ in range(P)]
        got = W.grow([W.Said(x) for x in lists], cost, inv)
        gains = [[(1.0 + sum(math.prod(x[: i + 1]) for i in range(n))) * v for n in range(len(x) + 1)] for x, v in zip(lists, inv)]
        best, want = 0.0, []
        for N, ms in sorted(cost.items()):
            c = S.shared(N, gains, [0.5 * ms / P] * P)
            made_ = 0.0 if c is None else sum(x[n - 1] for x, n in zip(gains, c)) / ms
            if made_ > best:
                best, want = made_, c
        if best < 1.0:
            want = []
            none += 1
        value = lambda c: sum(x[n - 1] for x, n in zip(gains, c)) / cost[sum(c)] if c else 0.0  # noqa: E731
        assert bool(got) == bool(want) and value(got) >= 0.93 * value(want), (got, want, value(got) / max(1e-9, value(want)))
        same += value(got) == pytest.approx(value(want))
    assert none < 790 and (none > 10 or P > 5) and same > 760


def test_one_alone_and_what_it_loses_by_not_looking():
    """The same tokens a ms, within a hundredth, as the choice out of the whole list, over drafts as the drafter's in prose."""
    g, usual, made_ = random.Random(5), W.Usual(5), [0.0, 0.0]
    value = lambda s, n: (1.0 + sum(math.prod(s[: i + 1]) for i in range(n - 1))) / ONE[n]  # noqa: E731
    for k in range(6000):
        sure = [min(0.995, g.betavariate(m * 1.6, (1 - m) * 1.6)) for m in (0.60, 0.50, 0.52, 0.55, 0.55)]
        n, = W.grow([W.Said(sure, 5, usual.behind(sure))], ONE, [1.0])
        usual.heard(sure)
        if k > 200:
            made_[0] += value(sure, n)
            made_[1] += max(value(sure, m) for m in ONE if m <= 6)
    assert 0.93 < made_[0] / made_[1] <= 1.0 and all(abs(a - b) < 0.12 for a, b in zip(usual.mean, (0.60, 0.50, 0.52, 0.55, 0.55)))


def test_the_text_goes_on_behind_all_of_them_and_is_asked_once():
    asked = []

    def more(sure=(0.99,) * 5):
        asked.append(1)
        return [*sure, *[0.99] * 10]

    assert W.grow([W.Said([0.99] * 5, 5, [0.99] * 5, more)], ONE, [1.0]) == [16] and asked == [1]
    assert W.grow([W.Said([0.99] * 5, 5, [0.99] * 5)], ONE, [1.0]) == [6]
    assert W.grow([W.Said([0.99, 0.99, 0.01, 0.99, 0.99], 5, [0.99] * 5, more)], ONE, [1.0]) == [3] and asked == [1]       # (draft 2 will not stand, and that is known in front of it)
    assert W.grow([W.Said([0.99, 0.99, 0.99, 0.99, 0.01], 5, [0.99] * 5, more)], ONE, [1.0]) == [6] and asked == [1, 1]     # (4 to 6 brings two at once: the second one's word comes too late)


def test_beside_somebody_whose_proposals_may_be_looked_at():
    """A copy out of the text beside drawn drafts: the rows go where they are worth most."""
    counts = W.grow([W.Said([0.99] * 15), W.Said([0.3, 0.3, 0.3, 0.3, 0.3], 5, [0.3] * 5)], costs(2), [1 / 0.4, 1 / 0.12])
    assert counts[0] == 16 and sum(counts) in costs(2)
    assert W.grow([W.Said([0.9] * 7), W.Said([0.1] * 5, 5, [0.1] * 5)], costs(2), [1 / 0.12, 1 / 0.12]) == [7, 1]


def test_nobody_has_less_than_half_of_his_fair_part():
    """One that makes much alone, whose drafts are poor now, is not left behind for the others' sake: a size where it could not have its part is not taken."""
    says = lambda: [W.Said([0.05] * 5, 5, [0.05] * 5), W.Said([0.99] * 15)]  # noqa: E731
    inv = [1 / 0.12, 1 / 0.12]
    assert sum(W.grow(says(), costs(2), inv)) == 16
    counts = W.grow(says(), costs(2), [1 / 0.12, 1 / 0.12][:1] + [1 / 0.12])
    assert counts[1] > counts[0]
    cost, much = costs(2), 1 / 0.16
    n = sum(W.grow([W.Said([0.05] * 5, 5, [0.05] * 5), W.Said([0.99] * 15)], cost, [much, 1 / 0.12]))
    assert n < 16 and all((1.0 + 0.05 / 0.95) * much >= 0.5 * cost[k] / 2 for k in cost if k <= n)


def test_what_it_refuses():
    for a in (([0.5], 2, [0.5, 0.5]), ([0.5, 0.5], 2, [0.5])):
        with pytest.raises(ValueError):
            W.Said(*a)
    with pytest.raises(ValueError, match="no round of 1 tokens"):
        W.grow([W.Said([])], {4: 1.0}, [1.0])
    assert W.grow([W.Said([]), W.Said([])], {4: 1.0}, [1.0, 1.0]) == [], "too few drafts for the narrowest round there is: one after the other"
