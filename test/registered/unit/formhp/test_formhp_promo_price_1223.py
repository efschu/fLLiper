# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: an exchange has a price (formhp_promo.margin_of) -- the estimate moves an expert only when its lead earns the two copies back.

Device 23.12. (b5e6766289, one session): any lead of one lookup sent an exchange off, 99 behind a follow-up instead of 23, and the first 50 rounds were 0.19 ms slower in 9 of 9 pairs."""
from __future__ import annotations

import logging
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest

from flliper.srt import formhp_pf2b_switches as SW
from flliper.srt import formhp_swallowed as SWA
from flliper.srt import formhp_tier_cost as TC
from flliper.srt.layers.moe import formhp_promo as PM
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

L, E, K = 3, 24, 4


@pytest.fixture(autouse=True)
def _clean(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.delenv(PM.PRICE_ENV, raising=False)
    monkeypatch.delenv(PM.RULE_ENV, raising=False)
    monkeypatch.setattr(TC, "active", lambda: None)
    monkeypatch.setattr(SWA, "COUNTS", {})


def _rec(fast, slow):
    return NS(measured_slope=lambda k: ({"host": fast, "peer": slow}[k], 0.01, 100.0, ""))


def _ex(v100=False):
    T = np.where(np.arange(E) < 8, 0, 1)[None].repeat(L, 0).astype(np.uint8)
    T[:, 20:] = 2
    if v100:
        T[:, 22:] = 4
    ex = NS(L=L, E=E, tuner=NS(top_k=K), tables=NS(tier_of=T))
    ex._promo = PM.Counters(L, E, K)
    return ex


def _lead(ex, looks):
    """The 5090's lowest expert at 2 lookups in 64 rows, expert 15 of a 3080 ``looks`` above it."""
    e = PM.estimate_of(ex, ex._promo)
    e._looks = np.full((L, E), 0.5)
    e._looks[:, :8] = 2.0
    e._looks[:, 15] = 2.0 + looks
    r = PM.rule_of(ex, ex._promo)
    return PM.pick_numpy(r, ex.tables.tier_of, np.ones((L, E), bool), 0, (1, 2)).ok


def test_the_margin_is_the_price_over_what_a_lookup_saves(monkeypatch):
    assert PM.margin_of(0.65) == pytest.approx(4.81, abs=0.01) == PM.margin_of(None)
    assert PM.margin_of(1.3) == pytest.approx(PM.margin_of(0.65) / 2) and PM.margin_of(10.0) == PM.Estimate.MARGIN      # what saves a lot goes at any lead
    assert PM.margin_of(0.1) == PM.PRICE_MARGIN_MAX == PM.margin_of(0.35)                                               # ... and nothing is priced out for good
    assert PM.margin_of(-1.0) == PM.margin_of(None) == PM.margin_of(0.0)
    monkeypatch.setenv(PM.PRICE_ENV, "0.05")
    assert PM.margin_of(0.65) == pytest.approx(2.40, abs=0.01)
    monkeypatch.setenv(PM.PRICE_ENV, "0")
    assert PM.margin_of(0.65) == PM.Estimate.MARGIN == 1.0
    monkeypatch.setenv(PM.PRICE_ENV, "x")
    assert PM.margin_of(0.65) == pytest.approx(4.81, abs=0.01)
    assert PM.PRICE_ENV in SW.NAMES


def test_a_small_lead_stays_and_a_large_one_goes(monkeypatch, caplog):
    ex = _ex()
    assert not _lead(ex, 4.0).any() and _lead(ex, 5.0).all()
    assert "PRICE margin=4.8 (was 1.0)" in caplog.text and "0.65 (not measured here)" in caplog.text
    monkeypatch.setenv(PM.PRICE_ENV, "0")                                  # an arm of a measurement: at once, not after the memo
    assert _lead(ex, 1.5).all() and not _lead(ex, 0.9).any()


def test_the_cards_own_costs_make_the_price(monkeypatch, caplog):
    monkeypatch.setattr(TC, "active", lambda: _rec(1.0, 2.3))
    ex = _ex()
    assert _lead(ex, 2.5).all() and not _lead(ex, 2.3).any() and "earns 1.30 us a lookup" in caplog.text
    for rec in (_rec(None, 2.0), _rec(1.0, None), _rec(2.0, 1.0)):          # not measured, or a 3080 that is no slower: the saving of 23.12.
        monkeypatch.setattr(TC, "active", lambda rec=rec: rec)
        assert not _lead(_ex(), 4.7).any() and _lead(_ex(), 4.9).all()
    monkeypatch.setattr(TC, "active", lambda: (_ for _ in ()).throw(RuntimeError("no store")))
    assert _lead(_ex(), 4.9).all() and SWA.COUNTS == {"promo_price": 1}


def test_with_a_v100_in_the_chain_the_margin_stays():
    assert _lead(_ex(v100=True), 1.1).all()


def test_an_estimate_that_begins_anew_is_priced_at_once(monkeypatch):
    ex = _ex()
    _lead(ex, 1.0)
    old = ex._promo_est
    ex.__dict__.pop("_promo_est")                                          # what _take_prompt does behind RULE=start
    assert not _lead(ex, 4.0).any() and ex._promo_est is not old and ex._promo_est.s.margin > 4.0


def test_the_other_rules_keep_their_own_margins(monkeypatch):
    ex = _ex()
    monkeypatch.setenv(PM.RULE_ENV, "looks")
    assert PM.rule_of(ex, ex._promo) is ex._promo and ex._promo.s.margin == PM.Settings.from_env().margin
    monkeypatch.setenv(PM.RULE_ENV, "start")
    ex._heat_prior = np.ones((L, E))
    assert PM.rule_of(ex, ex._promo).s.margin == PM.StartHeat.s.margin


@pytest.mark.parametrize("batch", ["1", "0"])
def test_in_the_rig_the_price_leaves_the_exchanges_that_matter(monkeypatch, batch):
    """The same traffic, five topics: a fraction of the exchanges, most of what they bring."""
    from flliper.srt.layers.moe import formhp_bufswap_exec as BX
    from test_formhp_xchg_batch_1223 import TG, World

    def run(price):
        w = World(monkeypatch, seed=3, batch=batch)
        monkeypatch.setenv(PM.PRICE_ENV, price)
        p = np.random.default_rng(7).random(w.p.shape) ** 3 + 0.02         # (an even traffic: most experts lie close together, as on the device)
        w.p = p / p.sum(2, keepdims=True)
        hit = tot = 0.0
        for i in range(250):
            c = w.traffic((i // 50) % len(w.p))
            w.round(c)
            hit += float(c[np.asarray(w.tabs.tier_of) == 0].sum())
            tot += float(c.sum())
        n = BX.STATS["groups"]
        TG.reset_for_tests()
        return n, hit / tot

    free, hit0 = run("0")
    priced, hit1 = run("0.1")
    assert 0 < priced < free and hit1 > 0.9 * hit0, (free, priced, hit0, hit1)      # (24 experts: large leads; how much it leaves on real answers: arbeit/preis_replay.py)
