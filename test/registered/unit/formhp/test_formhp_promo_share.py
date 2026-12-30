# SPDX-License-Identifier: Apache-2.0
"""``FLLIPER_FORMHP_PROMO_RULE=share`` (formhp_promo.ByShare): the 5090 and the 3080s change places by the rank every other card's exchange goes by. In the world of test_formhp_ram_rule_1225."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from types import SimpleNamespace as NS

import numpy as np
import pytest
import test_formhp_ram_rule_1225 as TR

from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_heat_order as HO
from flliper.srt.layers.moe import formhp_promo as PM
from flliper.srt.layers.moe import formhp_ram_rule as RR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

H, P1, P2, C, L_, E_ = TR.H, TR.P1, TR.P2, TR.C, TR.L_, TR.E_
_clean = TR._clean                                                      # (the fixture)


def _seen(L=2, E=8, rounds=40, often=None):
    ex = NS(L=L, E=E, tuner=NS(top_k=2), tables=NS(tier_of=np.zeros((L, E), np.uint8)))
    c, r = PM.Counters(L, E, 2), RR.of(ex, make=True)
    for i in range(rounds):
        R = np.zeros((L, E))
        for e, every in (often or {}).items():
            R[:, e] = float(i % every == 0)
        r.observe(R, 1.0)
    return ex, c, r


def test_one_rank_and_one_margin_for_every_card(monkeypatch):
    ex, c, r = _seen(often={0: 1, 1: 2, 2: 4})
    monkeypatch.setenv(PM.RULE_ENV, "share")
    x = PM.rule_of(ex, c)
    rk = RR.rank(ex, None, np.zeros((2, 8)), 1.0)
    assert np.array_equal(x.looks, rk.score) and x.s.margin == rk.margin == RR.MARGIN and x.LOW_MARGIN is None
    assert x.looks[0, 0] > x.looks[0, 1] > x.looks[0, 2] > x.looks[0, 3] == 0.0
    monkeypatch.setenv(RR.MARGIN_ENV, "0.2")                             # (read at every scan)
    assert PM.rule_of(ex, c).s.margin == 0.2


def test_nobody_has_to_be_let_in_first(monkeypatch):
    """Whoever leads goes up. RED by the counters: an expert who was used off the 5090 long ago has no admission now, whatever he leads by."""
    ex, c, _r = _seen(often={5: 1, 0: 8, 1: 2})
    T = np.array([[H, H, P1, P1, P2, P2, C, C]] * 2, np.uint8)
    c.looks[:, [0, 1, 5]] = 1.0, 9.0, 15.0
    mv = np.ones(T.shape, bool)
    for how, ok in (("looks", False), ("share", True)):
        monkeypatch.setenv(PM.RULE_ENV, how)
        got = PM.pick(PM.rule_of(ex, c), T, mv, H, [P1, P2])
        assert got.ok.tolist() == [ok, ok]
    assert got.hot.tolist() == [5, 5] and got.cold.tolist() == [0, 0]


def test_before_anybody_has_decoded_the_counters_decide(monkeypatch):
    monkeypatch.setenv(PM.RULE_ENV, "share")
    ex, c, _r = _seen(rounds=0)
    assert PM.rule_of(ex, c) is c
    ex, c, r = _seen(often={0: 1})
    r.short = np.zeros((1, 8))                                            # (another model's)
    assert PM.rule_of(ex, c) is c


@pytest.mark.parametrize("ram,saturates,why", [(False, True, "no expert of it lies in the host's RAM"), (True, False, "pass_saturates"), (False, False, "pass_saturates")])
def test_a_model_without_that_rank_says_so_once(monkeypatch, caplog, ram, saturates, why):
    """``share`` asked for where nobody keeps the rank: the counters decide, and the log says that and why, once."""
    from flliper.srt import formhp_chunk_fit as CF

    monkeypatch.setenv(PM.RULE_ENV, "share")
    monkeypatch.setattr(CF, "saturating_model", lambda: saturates)
    T = np.full((2, 8), C if ram else H, np.uint8)
    T[:, 0] = H
    ex = NS(L=2, E=8, tuner=NS(top_k=2), tables=NS(tier_of=T))
    with caplog.at_level("INFO"):
        for _ in range(3):
            PM.feed(ex, np.ones((2, 8)), 2, 8)
    said = [r for r in caplog.records if "NOT IN FORCE" in r.getMessage()]
    assert len(said) == 1 and said[0].levelname == "WARNING" and why in said[0].getMessage()
    assert PM.rule_of(ex, PM.counters_of(ex)) is PM.counters_of(ex)


@pytest.mark.parametrize("how", ["share", "looks", "estimate"])
def test_nothing_is_said_where_the_rule_asked_for_runs(monkeypatch, caplog, how):
    from flliper.srt import formhp_chunk_fit as CF

    monkeypatch.setenv(PM.RULE_ENV, how)
    monkeypatch.setattr(CF, "saturating_model", lambda: True)
    ex = NS(L=2, E=8, tuner=NS(top_k=2), tables=NS(tier_of=np.array([[H] * 4 + [C] * 4] * 2, np.uint8)))
    with caplog.at_level("INFO"):
        PM.feed(ex, np.ones((2, 8)), 2, 8)
    assert "NOT IN FORCE" not in caplog.text
    assert isinstance(PM.rule_of(ex, PM.counters_of(ex)), {"share": PM.ByShare, "looks": PM.Counters, "estimate": PM.Estimate}[how])


def test_the_counters_go_on_beside_it(monkeypatch):
    """The switch is turned while the server runs, both ways: neither rank begins from nothing."""
    monkeypatch.setenv(PM.RULE_ENV, "share")
    w = TR._world(monkeypatch)
    rng = np.random.default_rng(1)
    TR._topic(w, rng, np.arange(10, 22), 20)
    c, r = PM.counters_of(w.ex), RR.of(w.ex)
    assert c.looks.max() > 5 and r.rows >= 20
    assert "_promo_est" not in w.ex.__dict__ or w.ex.__dict__["_promo_est"].rows == 0.0


def test_a_score_is_worked_out_once_a_round():
    _ex, _c, r = _seen(often={0: 1})
    a = r.score()
    assert r.score() is a
    r.observe(np.ones((2, 8)), 1.0)
    assert r.score() is not a and r.score().max() > a.max() * 0.9


def test_the_5090_has_the_hottest_and_then_there_is_rest(monkeypatch):
    """An answer's experts, two of them asked for in every round: no pair between the 5090 and the 3080s lies the wrong way round by more than the margin, and nobody goes to and fro."""
    monkeypatch.setenv(PM.RULE_ENV, "share")
    w, rng = TR._world(monkeypatch), np.random.default_rng(6)

    def rounds(n):
        for _ in range(n):
            R = np.zeros((L_, E_))
            for l in range(L_):
                R[l, [30, 31]] = 1.0
                R[l, rng.choice(np.arange(2, 12), 4, replace=False)] = 1.0
            w.round(R)

    rounds(120)
    T, s = np.asarray(w.tables.tier_of), RR.of(w.ex).score()[:L_, :E_]
    assert (T[:, [30, 31]] == H).all(), w.bx.line()
    assert HO.wrong_way(s, T, [[H], [P1, P2]], RR.MARGIN)[0][1] == 0
    n = BX.STATS["promo_launched"]
    rounds(120)
    assert BX.STATS["promo_launched"] - n <= 2 * L_, w.bx.line()


@pytest.mark.parametrize("how", ["share", "looks"])
def test_the_long_heat_breaks_a_tie_and_no_more(how, monkeypatch):
    monkeypatch.setenv(PM.RULE_ENV, how)
    ex, c, _r = _seen(often={0: 1})
    x = PM.rule_of(ex, c)
    assert getattr(x, "TIE", 0.5) < (RR.MARGIN if how == "share" else x.s.margin)
