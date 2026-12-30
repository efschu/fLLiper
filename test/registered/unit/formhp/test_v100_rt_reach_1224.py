# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-PFBAL): a line through the last small passes does not price the next long one. The rounds are the 422B's, of two runs."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

import test_formhp_pfbal_peer_work_1224 as W
from flliper.srt.layers.moe import formhp_pfbal as BAL
from flliper.srt.layers.moe.formhp_pfbal import RoundTripEstimator
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_pfbal_peer_work_1224 import _clean  # noqa: F401

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _measured(e, T, rt):
    """A round of ``T`` rows whose partials came ``rt`` ms behind the partners' predicted end, all windows late."""
    e.update([dict(own_ms=10.0, late_ms=5.0, pred_peer_ms=15.0 - rt)] * 36, T)


def _line(e, T):
    return e.a + e.b * T


def test_three_short_questions_say_nothing_about_a_long_prompt():
    """One run: 24, 30 and 41 rows, then 4 458."""
    e = RoundTripEstimator()
    for T, rt in ((24, 0.90), (30, 3.0), (41, 3.3)):
        _measured(e, T, rt)
    assert _line(e, 4458) > 200.0 and e.rt(4458) < 6.0 and e.rt(41) == pytest.approx(_line(e, 41)) and e.rt(60) == pytest.approx(_line(e, 60))


def test_the_warm_up_does_not_price_the_first_prompt():
    """The other: the start's cold passes, the warm-up's rounds, then the first prompt's 3 669 rows at 68 ms."""
    e = RoundTripEstimator()
    for T, rt in ((1024, 87.74), (4096, 72.2)):
        _measured(e, T, rt)
    for T, rt in ((64, 1.14), (64, 1.38), (64, 1.34), (64, 1.32), (128, 2.46), (128, 2.26), (32, 0.6)):
        _measured(e, T, rt)
    assert _line(e, 3669) > 40.0 and e.rt(3669) < 8.0


@pytest.mark.parametrize("rows, rounds", [(24, (0.9, 2.2, 3.1)), (4081, (2.7, 2.4, 2.9, 2.6, 2.7)), (3000, (12.0,))])
def test_rounds_of_one_width_have_no_slope(rows, rounds):
    """Where all measured widths are the same the line's slope is not determined. Then there is none: the rounds' own figure holds at every width, below and far beyond."""
    e = RoundTripEstimator()
    for rt in rounds:
        _measured(e, rows, rt)
    assert e.b == 0.0 and min(rounds) <= e.rt(rows) <= max(rounds)
    assert e.rt(8) == e.rt(rows) == e.rt(1.4 * rows) == e.rt(20 * rows)
    b = W._bal()                                                                      # the dense layers: their fixed part from the rounds, the slope from the seed -- never from the noise
    for n, rt in enumerate(rounds * 3):
        b.note_dense(36 * (3.0 + 0.01 * n), rows, 36)
    seed = BAL.SEED_DENSE_MS_PER_TOKEN_LAYER
    assert b.dense_b == seed and b.dense_layer_ms(20 * rows) == pytest.approx(b.dense_layer_ms(rows) + seed * 19 * rows)


def test_widths_that_hardly_differ_have_none_either():
    """The fit asks for a factor of 1.5 between the widest and the narrowest round before it believes a slope."""
    e = RoundTripEstimator()
    for rows, rt in ((4458, 2.0), (4448, 9.0), (4541, 3.0), (4515, 2.7)):
        _measured(e, rows, rt)
    assert e.b == 0.0 and 2.0 <= e.rt(30000) <= 9.0


def test_where_it_was_measured_the_line_stands():
    e = RoundTripEstimator()
    for _ in range(3):
        _measured(e, 2000, 8.0)
        _measured(e, 4000, 14.0)
    assert e.rt(4000) == pytest.approx(14.0, abs=0.5) and e.rt(3000) == pytest.approx(11.0, abs=0.5) and e.rt(6000) == pytest.approx(20.0, abs=1.0) and e.rt(20000) == e.rt(6000)
    e.lat_ms = 25.0                                                                   # an operator's figure holds at every width
    assert e.rt(10) == e.rt(9000) == 25.0
    assert RoundTripEstimator(start_ms=3.0).rt(5000) == 3.0


def _on_the_5090(b):
    tm = b.terms(W._tab(), W.T, None)
    out, _fin = BAL.waterfill(list(range(W.COLD)), tm.fixed, tm.cost, W.CAPS, probe=1)
    return len(out[0]) / W.COLD


def test_the_split_of_the_long_prompt_is_the_one_of_the_passes_before(monkeypatch):
    b = W._bal()
    if b.n_cards < 5:
        b._cards(5)
    for _ in range(4):
        _measured(b.est, W.T, 2.7)
    usual = _on_the_5090(b)
    for T, rt in ((24, 0.90), (30, 3.0), (41, 3.3)) * 6:                               # eighteen short questions: no long pass is left among the points
        _measured(b.est, T, rt)
    assert abs(_on_the_5090(b) - usual) < 0.05 and usual < 0.6
    monkeypatch.setattr(BAL, "REACH", 1e9)                                            # as it was
    assert _on_the_5090(b) > 0.9


def test_the_dense_layers_line_too():
    """Questions of 20 to 45 rows took 2.65 to 3.68 ms a layer; the noise between them is 60 ms a thousand rows."""
    b = W._bal()
    for n in range(16):
        b.note_dense(36 * (2.7 if n % 2 else 3.6), 28 if n % 2 else 43, 36)
    assert b.dense_a + b.dense_b * 4458 > 100.0 and 5.0 < b.dense_layer_ms(4458) < 20.0      # (measured: 7.1 to 15.4)
    for _ in range(3):
        b.note_dense(36 * 15.0, 4458, 36)
    assert b.dense_layer_ms(4458) == pytest.approx(15.0, abs=0.5) and b.dense_layer_ms(30) < 5.0
