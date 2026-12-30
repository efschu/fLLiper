# SPDX-License-Identifier: Apache-2.0
"""§76 AheadLearner (plan-1106 P1, prefill-fixkosten-230eb Hebel 1): the copy-ahead's breadth -- experts per window, the covered layers -- is learned from the
boot's own rounds (exposed copy ms, the hit rate of the next / last expert slab against the round's break-even, the pair's value against its dispatch cost,
the free room), not one fixed number."""

import logging

import pytest

from flliper.srt.layers.moe import formhp_copy_ahead as CA


def _L(seed=32.0, stride=7, layers=48):
    return CA.AheadLearner(seed, stride, layers)


def _round(l, **kw):
    base = dict(exposed_ms=161.0, thr_hit=0.4, next_hit=10, next_tot=12, tail_hit=9, tail_tot=10, evals=6, pairs=6, saved_ms=6.0, py_us=4800.0, wasted_ms=0.5,
                room_n=None, n_now=6, wave=32)
    base.update(kw)
    return l.end_round(**base)


def test_the_seed_selects_what_the_fixed_rule_did():
    l = _L()
    assert l.n_for(212, 32) == CA.ahead_n(212, 32) == 6
    assert l.n_for(100000, 32) == CA.ahead_n(100000, 32) == 16           # half a wave until a measurement asks for more
    assert l.sampled(7, 5) is True and l.sampled(8, 5) is False         # round 0: the seed layers, no rotation yet


def test_the_next_slab_pays_and_there_is_something_to_win_widens():
    l = _L()
    txt = _round(l)
    assert l.rps == pytest.approx(25.6) and "widen" in txt and l.n_for(212, 32) == 8


def test_a_tail_slab_that_does_not_pay_shrinks():
    l = _L(seed=16.0)
    txt = _round(l, tail_hit=1, tail_tot=10, next_hit=0, next_tot=12, n_now=13)
    assert l.rps == pytest.approx(20.0) and "shrink" in txt


def test_nothing_exposed_nothing_to_win_holds():
    l = _L()
    txt = _round(l, exposed_ms=0.0)
    assert l.rps == 32.0 and "hold_n" in txt


def test_the_next_slab_below_break_even_does_not_widen():
    l = _L()
    _round(l, next_hit=2, next_tot=12)
    assert l.rps == 32.0


def test_the_room_cuts_the_selection_and_shrinks_when_over():
    l = _L(seed=8.0)
    assert l.n_for(212, 32, room_n=3) == 3
    _round(l, room_n=2, n_now=6, tail_hit=0, tail_tot=0, next_hit=0, next_tot=0)
    assert l.rps > 8.0                                                  # n 6 > room 2 -> fewer experts next round


def test_widening_past_half_a_wave_lifts_the_cap_once():
    l = _L(seed=4.0)
    assert l.n_for(100000, 32) == 16
    _round(l, n_now=16, wave=32)
    assert l.widened and l.n_for(100000, 32) == 32


def test_coverage_narrows_when_a_pair_is_worth_its_dispatch_and_the_sweep_is_affordable():
    l = _L(stride=7)
    _round(l, saved_ms=12.0, py_us=1200.0, exposed_ms=161.0, evals=6, pairs=6)     # v = 2 ms/pair >= c = 0.2 ms/pair; sweep 16 pairs * 0.2 ms << 0.5 * 161
    assert l.stride == 5 and l.offset(3) == 3 % 5


def test_coverage_widens_when_a_pair_costs_more_than_it_wins():
    l = _L(stride=7)
    _round(l, saved_ms=0.3, py_us=4800.0)                                   # v = 0.05 ms/pair < half of c = 0.8 ms/pair
    assert l.stride == 11


def test_coverage_stays_inside_what_half_the_exposed_ms_pays_for():
    l = _L(stride=7)
    _round(l, saved_ms=12.0, py_us=6000.0, exposed_ms=4.0)                   # worth it per pair, but a full sweep (1 ms/pair) cannot beat half of 4 ms
    assert l.stride == 7
    assert l.budget_us() == pytest.approx(2000.0)


def test_the_estimator_logs_the_decision_and_carries_it_in_the_round_text(caplog):
    ca = CA.CopyAheadEstimate.__new__(CA.CopyAheadEstimate)
    ca.learner = _L()
    ca.stride, ca.budget_us = 7, 6000.0
    ca.room_n = ca.room_mib = None
    ca.learn_lines, ca.round_no_seen = 0, 12
    ca.cs = type("CS", (), {"wave": 32, "device": None})()
    ca._per_bytes = 2764800
    ca._measure_room = lambda: None
    r = CA._new_round()
    r.update(windows=6, evals=6, next_hit=10, next_tot=12, tail_hit=9, tail_tot=10, saved_ms=6.0, py_us=4800.0, n_sum=36, wasted_bytes=0)
    with caplog.at_level(logging.INFO):
        txt = ca._learn_round(r, 0.4, 161.0, 662.0, 212)
    assert "learn:ahead_n=6,exposed_ms=161.0,wasted_mib=0,rps=25.6" in txt
    assert any("FORMHP-COPYAHEAD LEARN" in m and "widen" in m for m in caplog.messages)
    assert ca.budget_us == pytest.approx(0.5 * 161.0 * 1000.0)


def test_the_switch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_LEARN", "0")
    assert CA.learn_enabled() is False


def test_e26_a_narrow_selection_gathers_its_slab_samples_over_rounds_and_widens():
    """nemochonk-1219 (e26). Ladder boot ncl11 (20.12.): a decode window of T 90-151 rows selected 2-4 experts (``T/32``), the next
    slab was 2 experts and a round sampled ONE window (stride up to 13): every round said 'next=2/2' or '0/0' and the widening, which asked for
    4 samples in one round, never came -- while the shrink acted on a single sample. Both slabs are now judged on SLAB_EVIDENCE samples
    GATHERED over rounds. MUTANT (by hand): the per-round test of before -> no widening after any number of 2/2 rounds."""
    l = _L(seed=32.0)
    txt = _round(l, next_hit=2, next_tot=2, tail_hit=2, tail_tot=2, n_now=2)
    assert l.rps == 32.0 and "gathering to 4" in txt                     # 2 of 4 samples: no judgement yet
    txt = _round(l, next_hit=2, next_tot=2, tail_hit=2, tail_tot=2, n_now=2)
    assert l.rps == pytest.approx(25.6) and "widen" in txt                # 4 of 4 that pay: wider
    assert l._next == [0, 0] and l._tail == [0, 0]                        # judged: gathered anew
    # a single bad tail sample no longer shrinks; four do
    l = _L(seed=16.0)
    _round(l, tail_hit=0, tail_tot=1, next_hit=0, next_tot=0, n_now=13)
    assert l.rps == 16.0
    for _ in range(3):
        txt = _round(l, tail_hit=0, tail_tot=1, next_hit=0, next_tot=0, n_now=13)
    assert l.rps == pytest.approx(20.0) and "shrink" in txt
