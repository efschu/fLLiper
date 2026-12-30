# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1223 (CPU only): the split's round trip has two stable states on one prompt; the fastest round's holds. Numbers: device nacht25 / nacht29."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import pytest

from flliper.srt.layers.moe.formhp_pfbal import RoundTripEstimator

L, T = 36, 3549


def _card(rt):
    """What a round split with ``rt`` shows: (own ms a window, late ms, the peers' predicted SM ms, tok/s) -- below ~40 ms the host keeps up, above it drags the arrival."""
    if rt < 40.0:
        return 1450.0 / L, 1900.0 / L, 1450.0 / L + 1900.0 / L - 27.0, 900.0
    return 2050.0 / L, 1900.0 / L, 2050.0 / L + 1900.0 / L - 57.0, 715.0


def _round(e, T=T):
    own, late, pred, v = _card(e.rt(T))
    e.update([dict(own_ms=own, late_ms=late, pred_peer_ms=pred)] * L, T)
    return v, e.back_to_best(T, v)


def test_the_high_state_feeds_itself_without_the_rule(monkeypatch):
    """The defect itself: 70 of 83 chunks."""
    monkeypatch.setenv("FLLIPER_FORMHP_PFBAL_BEST_RT", "0")
    e = RoundTripEstimator()
    [_round(e) for _ in range(4)]
    assert e.rt(T) == pytest.approx(27.0)
    e.lat_ms = 60.0                                      # small prompts in between left a large rt (b = 4.57 / 1k rows)
    assert [_round(e)[0] for _ in range(30)] == [715.0] * 30 and e.rt(T) > 55.0


def test_the_fastest_rounds_rt_comes_back():
    e = RoundTripEstimator()
    [_round(e) for _ in range(4)]
    e.lat_ms = 60.0
    v, took = _round(e)
    assert v == 715.0 and took is not None and took[1] == pytest.approx(27.0, abs=1.0) and took[2] == 900.0 and e.how == "best"
    assert [_round(e)[0] for _ in range(10)] == [900.0] * 10


def test_a_higher_rt_that_is_as_fast_stands_and_so_does_a_first_boot():
    e = RoundTripEstimator(start_ms=60.0)
    assert _round(e) == (715.0, None) and _round(e) == (715.0, None)                 # nothing better is known
    e = RoundTripEstimator()
    [_round(e) for _ in range(3)]
    e.lat_ms = 60.0
    e._rt_used = 60.0
    assert e.back_to_best(T, 880.0) is None and e.rt(T) == 60.0                      # 2 % slower (a deeper prompt), not the split's doing


def test_another_chunk_size_and_an_old_best_say_nothing():
    e = RoundTripEstimator()
    [_round(e) for _ in range(3)]
    e.lat_ms = 60.0
    e._rt_used = 60.0
    assert e.back_to_best(600, 200.0) is None
    e.rounds += e.BEST_AGE + 1
    assert e.back_to_best(T, 500.0) is None and e.rt(T) == 60.0
