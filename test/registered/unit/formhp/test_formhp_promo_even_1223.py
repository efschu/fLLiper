# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (v100 and the first 3080 answers 15.5 % of the Qwen's lookups, the second 12.4 %): what comes up from the V100s goes, layer by layer, to the 3080 with less to do.

  * in the rig of five cards (the real driver and exchange) the two 3080s take about as many experts from the V100s, and a layer's load is shared -- MUTANT FLLIPER_FORMHP_PROMO_EVEN=0: the first one
    takes nearly all of them, as measured (2 517 against 278);
  * it adds no exchange, none between the two, and no expert goes to and fro more often than without it: only WHICH of the two takes an expert that comes up anyway is decided;
  * of two verdicts in a layer the emptier card's stays, a verdict without a rival is not touched, and no other card's is;
  * two 3080s without a slower card below them (Mistral Large 5) have no verdicts of their own: nothing changes."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_xchg_batch_five_1223 as F5  # noqa: E402
from flliper.srt import formhp_pf2b_switches as SW  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_promo as PM  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")
_world = pytest.fixture(autouse=True)(F5._world.__wrapped__ if hasattr(F5._world, "__wrapped__") else F5._world)
H, P1, P2, VA, VB = F5.H, F5.P1, F5.P2, F5.VA, F5.VB


def _go(monkeypatch, even, batch, seed):
    w = F5.Five(monkeypatch, seed=seed, batch=batch, even=even)
    gap, back, left = [], 0, {}
    for i in range(420):
        for l, e, a, _ar, b, _br in w.round(w.counts(i // 60)):
            back += int(left.get((l, e), (None, -99))[0] == b and i - left[(l, e)][1] < 30)      # home again to the card it left within thirty rounds
            left[(l, e)] = (a, i)
        w.check()
        if i % 60 > 40:                                                        # a topic the exchange had forty rounds for
            T, lk = np.asarray(w.tabs.tier_of), PM.estimate_of(w.ex, w.ex._promo).looks
            gap.append(np.abs(lk[:, :][T == P1].sum() - lk[T == P2].sum()) / lk.sum())
    into = lambda p: sum(n for (a, b), n in w.launched.items() if b == p and a in (VA, VB))  # noqa: E731
    assert not w.launched[(P1, P2)] and not w.launched[(P2, P1)]
    return into(P1), into(P2), float(np.mean(gap)), sum(w.launched.values()) // 2, back


@pytest.mark.parametrize("batch", ["1", "0"])
def test_both_3080s_take_what_the_v100s_give_up(monkeypatch, batch):
    X, Y = np.array([_go(monkeypatch, "1", batch, seed) for seed in range(4)]).sum(0), np.array([_go(monkeypatch, "0", batch, seed) for seed in range(4)]).sum(0)
    a, b, a0, b0 = X[0], X[1], Y[0], Y[1]
    assert X[3] <= 1.03 * Y[3] and X[4] <= 1.05 * Y[4], (X.tolist(), Y.tolist())             # not one exchange more for it, and nobody to and fro
    assert a + b > 500 and abs(a - b) <= 0.12 * (a + b), (a, b, a0, b0)
    assert a0 > 1.4 * b0, (a, b, a0, b0)                                       # MUTANT = the damage: the card that is asked first takes them (the rig is small: 8 layers of 48 experts)
    assert BX.STATS.get("promo_even", 0) > 0


def _pick(ok):
    n = len(ok)
    return PM.Pick(hot=np.arange(n), cold=np.arange(n), ok=np.array(ok, bool), has_c=np.ones(n, bool), has_h=np.ones(n, bool), admitted=np.ones((n, 4), bool))


def test_the_emptier_card_keeps_its_verdict_and_nobody_elses_is_touched(monkeypatch):
    monkeypatch.setenv(PM.EVEN_ENV, "1")
    T = np.array([[0, 1, 2, 4]] * 4)
    c = NS(looks=np.array([[9.0, 5.0, 3.0, 8.0], [9.0, 3.0, 5.0, 8.0], [9.0, 5.0, 3.0, 8.0], [9.0, 5.0, 3.0, 8.0]]))
    pks = {0: _pick([1, 1, 0, 1]), 1: _pick([1, 1, 1, 0]), 2: _pick([1, 1, 0, 1]), 3: _pick([1, 0, 1, 1])}
    assert PM.evenly(c, pks, T, [0, 1, 2, 4, 5], [0, 1, 1, 2, 3]) == 2
    assert pks[1].ok.tolist() == [False, True, True, False] and pks[2].ok.tolist() == [True, False, False, True]
    assert pks[0].ok.tolist() == [True, True, False, True] and pks[3].ok.tolist() == [True, False, True, True]
    monkeypatch.setenv(PM.EVEN_ENV, "0")
    pks = {1: _pick([1]), 2: _pick([1])}
    assert PM.evenly(NS(looks=c.looks[:1]), pks, T[:1], [0, 1, 2, 4, 5], [0, 1, 1, 2, 3]) == 0 and pks[1].ok[0] and pks[2].ok[0]


def test_the_95bs_cards_have_nothing_to_share(monkeypatch):
    monkeypatch.setenv(PM.EVEN_ENV, "1")
    pks = {0: _pick([1, 1])}                                                   # 5090 against both 3080s; no card is slower than a 3080, so a 3080 has no verdict
    assert PM.evenly(NS(looks=np.ones((2, 4))), pks, np.array([[0, 1, 2, 2]] * 2), [0, 1, 2], [0, 1, 1]) == 0 and pks[0].ok.all()


def test_it_can_be_switched_while_the_server_runs():
    assert PM.EVEN_ENV in SW.NAMES
