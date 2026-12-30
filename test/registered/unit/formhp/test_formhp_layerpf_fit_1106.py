# SPDX-License-Identifier: Apache-2.0
"""formhp-layerpf-fit-1106 (item 13b): ``threshold_rows=6140`` stood in every FORMHP-LAYERPF line of the 06.11. boots because the knee
T* = cold_ms / per_row came from the formb227 constants (plan_window ran with model=None). It is now fitted from this boot's own prefill rounds:
wall = fixed + per_row x max(T, T*), least squares over every candidate knee."""

import logging
import os
import random

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_layerpf as LP  # noqa: E402

KNEE, PER_ROW, FIXED = 3700, 0.20, 500.0   # the measured knee that was named (~3700)


def _rounds(seed=1, noise=0.02):
    rng = random.Random(seed)
    sizes = [100, 150, 211, 300, 400, 600, 900, 1500, 2200, 3000, 4500, 6000, 8000, 11000, 14000, 16000]
    return [(t, (FIXED + PER_ROW * max(t, KNEE)) * (1.0 + rng.uniform(-noise, noise))) for t in sizes for _ in range(2)]


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_LAYERPF_FIT", raising=False)
    LP._ROUNDS.clear()
    LP._FIT.update({"model": None, "n": 0, "said": -1})


def test_the_knee_is_fitted_from_the_rounds_not_taken_from_the_constants():
    m = LP.CostModel.fit_knee(_rounds())
    assert m is not None and m.threshold_rows() != CostModelDefault()
    assert abs(m.threshold_rows() - KNEE) <= 0.15 * KNEE, m.threshold_rows()
    assert m.per_row_ms == pytest.approx(PER_ROW, rel=0.15) and m.fixed_ms == pytest.approx(FIXED, rel=0.15)


def CostModelDefault() -> int:
    return LP.CostModel().threshold_rows()      # 6140: the formb227 constants


def test_no_fit_without_enough_rounds_or_a_knee_inside_the_range():
    assert LP.CostModel.fit_knee(_rounds()[:8]) is None                                   # too few rounds
    small = [(t, 500.0 + 0.2 * 3700) for t in (100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650)]
    assert LP.CostModel.fit_knee(small) is None                                           # flat only: no slope, no knee
    big = [(t, 500.0 + 0.2 * t) for t in (5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000, 16000)]
    assert LP.CostModel.fit_knee(big) is None                                             # all compute-bound: the knee is not inside the range


def test_the_plan_uses_the_fitted_knee_and_names_it(caplog):
    first_rem, rows_now = 5000, 2000
    price = lambda t, k: 1  # noqa: E731
    old = LP.plan_window(first_rem, rows_now, 1 << 40, price=price, cap=16384, sub_rows=64, min_rows=1728)
    assert old.reason == "prompt_below_threshold" and old.threshold_rows == CostModelDefault() and old.model_src == "constants"
    with caplog.at_level(logging.INFO, logger=LP.logger.name):
        for t, w in _rounds():
            LP.note_round(t, w)
    assert LP.learned_model() is not None
    assert any("FORMHP-LAYERPF FIT knee T*=" in r.getMessage() for r in caplog.records)
    new = LP.plan_window(first_rem, rows_now, 1 << 40, price=price, cap=16384, sub_rows=64, min_rows=1728)
    assert new.model_src == "fit" and new.threshold_rows < CostModelDefault() and new.reason != "prompt_below_threshold"
    assert "threshold_rows=%d(fit)" % new.threshold_rows in new.line(first_rem)


def test_small_agent_passes_do_not_push_the_wide_rounds_out_of_the_store():
    for t, w in _rounds()[-6:]:
        LP.note_round(t, w)
    for _ in range(500):
        LP.note_round(211, 603.0)           # hundreds of small passes
    assert any(t >= 11000 for v in LP._ROUNDS.values() for t, _ in v)
    assert len(LP._ROUNDS[(211).bit_length()]) == LP.ROUNDS_PER_BUCKET


def test_switch_off_keeps_the_constants(monkeypatch):
    for t, w in _rounds():
        LP.note_round(t, w)
    monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_FIT", "0")
    assert LP.learned_model() is None
    pl = LP.plan_window(5000, 2000, 1 << 40, price=lambda t, k: 1, cap=16384, sub_rows=64, min_rows=1728)
    assert pl.threshold_rows == CostModelDefault() and pl.model_src == "constants"


def test_danger_a_fit_that_ignores_the_data_goes_red(monkeypatch):
    monkeypatch.setattr(LP.CostModel, "fit_knee", classmethod(lambda cls, rounds, **kw: cls(knee_rows=float(CostModelDefault()))))
    m = LP.CostModel.fit_knee(_rounds())
    with pytest.raises(AssertionError):
        assert abs(m.threshold_rows() - KNEE) <= 0.15 * KNEE
