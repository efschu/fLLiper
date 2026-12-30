# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1224: the prefill split learns from the partners' own clocks (device nacht35: the V100a priced at 47 ms a window, 62 by its stamps; the 5090 waited 1.3 s of 3.9)."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_rtsplit as RT  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.layers.moe import formhp_pfbal as BAL  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

T, COLD, CAPS = 4080, 189, [1 << 30, 51, 51, 16, 16]
FIX = [3.7, 12.6, 13.4, 25.1, 23.3]                        # ms a window (the line's fixed_ms / 36, the partners' less rt 8.05)
PER = [0.613, 0.3447, 0.3492, 1.1322, 5.4592]
REAL_PER = [0.613, 0.3447, 0.3492, 3.1, 7.5]               # the V100s' copies by their own clock: 25 + 12 x 3.1 = 62


@pytest.fixture(autouse=True)
def _clean():
    RT.LARGE_WORK.clear()
    yield
    RT.LARGE_WORK.clear()


def _tab():
    t = np.zeros((5, max(int(getattr(PC, n)) for n in dir(PC) if n.startswith("ST_")) + 1))
    for c in range(5):
        t[c, PC.ST_N] = 9
        t[c, PC.ST_RES], t[c, PC.ST_CET], t[c, PC.ST_STALL] = FIX[c] / T, 1e-9, PER[c]
    return t


def _bal():
    b = BAL.PfBal(cuda=False, hostside=False, peer_wall=False, emit=lambda s: None)
    return b


def _split(b):
    tm = b.terms(_tab(), T, None, rt_T=8.05)
    return tm, BAL.waterfill(list(range(COLD)), tm.fixed, tm.cost, CAPS, probe=1)


def _pass(b, rnd):
    """One pass: what the split hands out, what the cards really take, the stamps, the round's end. -> (window's end by the real clocks, experts a card)."""
    tm, (out, fin) = _split(b)
    n = [len(out[c]) for c in range(5)]
    b._work_pred[rnd] = [(fin[c] - (8.05 if c else 0.0) - b.work_extra[c] * n[c], n[c]) for c in range(5)]
    real = [FIX[c] + REAL_PER[c] * n[c] for c in range(5)]
    RT.LARGE_WORK.append((rnd, {c - 1: real[c] for c in range(1, 5)}))
    b._learn_work()
    return max(real[0], max(real[c] + 8.05 for c in range(1, 5))), n


def test_the_slow_partner_is_handed_less_until_its_clock_and_its_price_agree():
    b = _bal()
    if b.n_cards < 5:
        b._cards(5)
    first, n0 = _pass(b, 1)
    ends = [_pass(b, r) for r in range(2, 60)]
    last, n1 = ends[-1]
    assert n0[3] >= 6 and n1[3] < n0[3] and n1[0] > n0[0] and sum(n1) == sum(n0) == COLD
    assert last < first - 8.0, (first, last, n0, n1)
    assert max(e for e, _n in ends[-12:]) - min(e for e, _n in ends[-12:]) < 6.0, "the split swings"
    assert n1[1] == n1[2] == 51                                              # the 3080s keep their rings full
    assert "V100" in b._work_field() or "peer3" in b._work_field()


def test_a_partner_faster_than_its_price_keeps_it_and_small_passes_know_nothing():
    b = _bal()
    b._cards(5)
    b._work_pred[1] = [(0.0, 71.0), (30.0, 51.0), (30.0, 51.0), (30.0, 12.0), (30.0, 3.0)]
    RT.LARGE_WORK.append((1, {0: 8.6, 1: 8.6, 2: 60.0, 3: 29.0}))
    b._learn_work()
    assert b.work_extra[1] == b.work_extra[2] == b.work_extra[4] == 0.0 and b.work_extra[3] == pytest.approx(0.3 * 30.0 / 12)
    b._learn_work()
    assert b.work_extra[3] == pytest.approx(0.75), "a pass is learnt from once"
    big, small = b.terms(_tab(), T, None, rt_T=8.05).per_expert, b.terms(_tab(), 512, None, rt_T=8.05).per_expert
    plain = BAL.PfBal(cuda=False, hostside=False, peer_wall=False, emit=lambda s: None)
    assert big[3] == pytest.approx(plain.terms(_tab(), T, None, rt_T=8.05).per_expert[3] + 0.75)
    assert small[3] == pytest.approx(plain.terms(_tab(), 512, None, rt_T=8.05).per_expert[3])


def test_the_switch_and_a_pass_nobody_priced(monkeypatch):
    b = _bal()
    b._cards(5)
    RT.LARGE_WORK.append((7, {2: 99.0}))
    b._learn_work()
    assert b.work_extra[3] == 0.0
    monkeypatch.setenv("FLLIPER_FORMHP_PFBAL_PEER_WORK", "0")
    off = _bal()
    off._cards(5)
    off._work_pred[7] = [(0.0, 9.0)] * 5
    off._learn_work()
    assert off.work_extra[3] == 0.0 and off._work_field() == "peer_work=off"


def test_a_partner_left_with_one_expert_a_window_comes_back():
    """nemochonk-422b-1225: 15 ms a window beyond the price, at ONE expert a window, are the window's, not the expert's. MUTANT WORK_SHARED_BY = 1: "+15 ms/e", and the card keeps its one."""
    b = _bal()
    if b.n_cards < 5:
        b._cards(5)
    for r in range(1, 80):
        b._work_pred[r] = [(30.0, 40.0)] * 4 + [(23.3 + 5.5, 1.0)]
        RT.LARGE_WORK.append((r, {3: 23.3 + 5.5 + 15.0}))
        b._learn_work()
    assert 0.0 < b.work_extra[4] <= 15.0 / BAL.WORK_SHARED_BY + 1e-6
    assert _split(b)[1][0][4].__len__() >= 2
