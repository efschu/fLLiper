# SPDX-License-Identifier: Apache-2.0
"""§94 copy-ahead USE GATE (230ej: ca_pool_hit_rate 0.01, pool_rows 7349 / used 105 a minute; 200055 0.00-0.02 at ahead_n 2-11): the copy is judged by what the cold
stream really TOOK from the pool (rows used / rows copied) against the round's break-even, not by the estimate's precision.

Pinned here (CPU only, plain pytest, never -n):
  * UseGate arithmetic: no decision below USE_GATE_MIN_ROWS copied rows; use < 0.5 x break-even closes for a doubling number of rounds (4, 8, ... 64), the round after
    the last closed one is a probe, a probe that pays opens (and resets the length), one that does not closes longer;
  * CopyAheadEstimate: the gate answers ``learned_off`` (silent), take_round feeds the gate with pool rows / used rows, ticks closed rounds, the PREFILLCLOCK text and the
    FEATURE-EFFECT pf-copyahead carry the gate state; FLLIPER_FORMHP_COPY_AHEAD_USE_GATE=0 = no gate at all;
  * experts per window never exceed STREAMED_CAP_MARGIN x the heavy experts the host streams per window (EWMA), a probe takes at most USE_PROBE_N;
  * the cold stream counts the fate of the entries (filled / taken / expired).
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest

from flliper.srt.layers.moe import formhp_copy_ahead as CA
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

sys.path.insert(0, os.path.dirname(__file__))

import test_formhp_copyahead_1103 as T3  # noqa: E402
import test_formhp_prefill_stream_1026 as PS  # noqa: E402

THR = 0.40


# ---------------------------------------------------------------- the pure gate
def test_no_decision_below_the_row_floor():
    g = CA.UseGate()
    assert g.note(CA.USE_GATE_MIN_ROWS - 1, 0, THR) is None and not g.is_closed()


def test_a_realized_use_below_half_the_break_even_closes_and_doubles():
    g = CA.UseGate()
    d = g.note(32, 1, THR)                                   # 1/32 = 0.03 < 0.5 x 0.40
    assert d.startswith("close(") and g.is_closed() and g.closed_left == CA.USE_CLOSE_START and g.close_len == 2 * CA.USE_CLOSE_START
    for _ in range(CA.USE_CLOSE_START):
        assert g.is_closed()
        g.tick()
    assert not g.is_closed() and g.probing()
    d2 = g.note(32, 0, THR)                                  # the probe did not pay
    assert d2.startswith("close(") and g.closed_left == 2 * CA.USE_CLOSE_START
    for _ in range(200):                                     # the length is capped
        g.closed_left = 0
        g.note(32, 0, THR)
    assert g.close_len == CA.USE_CLOSE_MAX


def test_a_probe_that_pays_opens_and_resets():
    g = CA.UseGate()
    g.note(32, 0, THR)
    for _ in range(CA.USE_CLOSE_START):
        g.tick()
    assert g.probing()
    d = g.note(30, 20, THR)                                  # 0.67 >= 0.20
    assert d.startswith("open(") and g.state == "open" and not g.is_closed() and g.close_len == CA.USE_CLOSE_START and g.opens == 1
    assert g.note(40, 40, THR).startswith("hold(")


def test_use_just_above_the_line_holds():
    g = CA.UseGate()
    assert g.note(100, 21, THR).startswith("hold(")          # 0.21 >= 0.5 x 0.40
    assert g.note(100, 19, THR).startswith("close(")


# ---------------------------------------------------------------- inside the estimate
def _est(monkeypatch=None):
    ex = PS.arena(T3.E_ROWS)
    cs = T3._cs({0: ex, 1: ex})
    ca = T3._ca(cs, favour=[4, 8, 6])
    return cs, ca


def _round(ca, cs, rows, used, windows=1):
    ca.round["windows"] = windows
    ca.pool_win, ca.pool_rows = windows, rows
    cs.stats["ca_pool_used"] = int(cs.stats.get("ca_pool_used", 0)) + used
    return ca.take_round(0.5, wall_ms=500.0, tokens=400, h2d_ms=150.0, cold_mib=2100.0)


def test_take_round_closes_on_low_use_and_the_gate_answers_learned_off():
    cs, ca = _est()
    txt = _round(ca, cs, rows=64, used=1)
    assert "use_gate:closed" in txt and ca.use_gate.is_closed()
    ok, why, _inp = ca.gate(0, 400, 2, 8)
    assert (ok, why) == (False, "learned_off") and "learned_off" in CA.SILENT
    # closed rounds count down: the next rounds see the candidates go by
    for _ in range(CA.USE_CLOSE_START):
        assert not ca.begin_window(0, T3._z(400), None, 400, 2, 8, round_no=7)   # the real window entry counts the closed answer in the round
        assert ca.round["closed"].get("learned_off") == 1
        ca.take_round(0.5)
    assert ca.use_gate.probing()
    assert ca.gate(0, 400, 2, 8)[1] != "learned_off"


def test_the_probe_is_narrow_and_a_paying_probe_reopens():
    cs, ca = _est()
    ca.use_gate.state = "probe"
    assert ca.n_for(5000, 32) <= CA.USE_PROBE_N
    _round(ca, cs, rows=30, used=25)
    assert ca.use_gate.state == "open" and ca.n_for(5000, 32) > CA.USE_PROBE_N


def test_n_never_exceeds_the_streamed_heavy_experts_per_window():
    cs, ca = _est()
    big = ca.n_for(5000, 32)
    assert big > 8
    ca.round["evals"], ca.round["heavy_real"] = 4, 20        # 5 streamed a window
    ca.take_round(0.5)
    assert ca.streamed_pw == pytest.approx(5.0)
    assert ca.n_for(5000, 32) == int(-(-CA.STREAMED_CAP_MARGIN * 5.0 // 1))   # ceil(1.25 x 5) = 7
    assert ca.n_for(5000, 32) < big


def test_the_switch_removes_the_gate_and_the_cap(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COPY_AHEAD_USE_GATE", "0")
    cs, ca = _est()
    assert ca.use_gate is None
    txt = _round(ca, cs, rows=64, used=0)
    assert "use_gate" not in txt and ca.gate(0, 400, 2, 8)[1] != "learned_off"


def test_the_effect_counts_the_closed_rounds_and_the_realized_use():
    from flliper.srt import feature_effect as fe

    cs, ca = _est()
    _round(ca, cs, rows=64, used=2)
    ca.begin_window(0, T3._z(400), None, 400, 2, 8, round_no=7)
    ca.take_round(0.5, wall_ms=500.0, tokens=400)
    rec = fe._FEATURES.get(CA.FIXED_EFFECT)
    assert rec is not None and rec.counters.get("gate_closed_rounds", 0) >= 1.0 and rec.samples.get("use_ewma")


def test_the_cold_stream_counts_the_fate_of_the_entries():
    ex = PS.arena(T3.E_ROWS)
    cs = T3._cs({0: ex, 1: ex})
    ca = T3._ca(cs, favour=[4, 8, 6])
    ca.hit_ewma = 1.0
    assert T3._fill(cs, ca)
    assert cs.stats.get("ca_filled", 0) >= 1
    cs.ca_release_slots("test")
    assert cs.stats.get("ca_expired", 0) >= 1 and cs.stats.get("ca_taken", 0) == 0
