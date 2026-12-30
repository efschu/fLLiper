# SPDX-License-Identifier: Apache-2.0
"""p2wide-1103 (Plan v4, 24k new tokens):
the decode deadline does NOT cap the prefill chunk beside decode. The width is the memory fit in equal parts (CHUNK-EVEN, Basalt prompt_one_card_chunks);
the decode turn after the pass is decode_share (0.5) x its MEASURED time; the measured pass curve PRICES the pass (prediction check), it is no ceiling.

230ba (boot_..._ffc3cc0fe5_1103_185432.D.log): ``1 seat(s) decode ... chunk <= 2624 rows (deadline 1000 ms ... argmin (w_d+w_p) ln W - w_p ln r -> W=1708 ms)``,
CHUNK-EVEN width=1792, chunks of 1344 rows in ~1600 ms (a = 786 ms fixed per pass): 105 passes with > 20k pending ran at a median of 1473 rows, 1367 tok/s against
4578 tok/s in 230az. CPU only; the real pdconc functions and the real scheduler hook ``chunk_fit_width``."""
from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import feature_effect_lines as fel
from flliper.srt import formhp_pdconc as P
from flliper.srt import formhp_scheduler_hooks as H
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

sys.path.insert(0, os.path.dirname(__file__))

import test_formhp_k4_deadline_1102 as K4  # noqa: E402  (the scheduler stand-ins and the 11:03Z serial line)

ENV = "FLLIPER_FORMHP_DEADLINE_CAPS_WIDTH"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in list(os.environ):
        if k.startswith("FLLIPER_FORMHP_PDCONC") or k.startswith("FLLIPER_FORMHP_ROUND"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE", "0")
    P.reset_for_tests()
    P.reset_serial_rounds_for_tests()
    fe.reset_for_tests()
    yield
    P.reset_for_tests()
    P.reset_serial_rounds_for_tests()
    fe.reset_for_tests()


def _curve_230ba():
    """The 230ba 19:06 curve: 340 rows 859 ms, 673 905, 1550 1320, 3158 1691 (a ~ 786 ms fixed per pass)."""
    for t, w in ((340, 859.0), (673, 905.0), (1550, 1320.0), (3158, 1691.0)):
        for _ in range(3):
            P.note_curve_round(t, w, 0, 0.0, None)


def test_the_default_is_no_cap_the_old_capping_is_the_ab_reference(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert P.deadline_caps_width() is False                   # the module default (the formhp conftest pins the legacy scenarios to 1)
    monkeypatch.setenv(ENV, "1")
    assert P.deadline_caps_width() is True
    for off in ("0", "false", "no", "off", ""):
        monkeypatch.setenv(ENV, off)
        assert P.deadline_caps_width() is False


def test_beside_a_decoding_seat_the_chunk_is_the_memory_fit_not_the_deadline(monkeypatch):
    """The line caps a seat-decoding pass at ~2816 rows (1.06 s) -- the memory alone gives the full 16384. No cap: the memory width."""
    K4._feed_serial_line()
    monkeypatch.setenv(ENV, "1")
    capped = H.chunk_fit_width(K4._sched(K4._Fit(avail_mib=40000), seats=1, chunked=K4.Req("r", 202503)), 16384)
    assert 2700 <= capped <= 2900                             # the A/B reference: the deadline caps
    monkeypatch.setenv(ENV, "0")
    wide = H.chunk_fit_width(K4._sched(K4._Fit(avail_mib=40000), seats=1, chunked=K4.Req("r", 202503)), 16384)
    assert wide == 16384, wide                                # Basalt 1:1: the memory width


def test_memory_still_decides_when_it_is_narrower_without_the_cap(monkeypatch):
    K4._feed_serial_line()
    monkeypatch.setenv(ENV, "0")
    rows = H.chunk_fit_width(K4._sched(K4._Fit(avail_mib=600), seats=2, chunked=K4.Req("r", 50000)), 16384)
    assert rows == 1152                                       # 1216 rows of memory: the fit, as before


def test_230ba_a_priced_curve_no_longer_caps_at_2624_and_the_decision_says_so(monkeypatch, caplog):
    """230ba: rule=tail a=786 b=0.3449 src=curve: 'chunk <= 2624 rows ... W=1708 ms' with a long read waiting. With a priced curve and one seat
    decoding the decision is None (no cap), names why, and keeps the curve as the pass price."""
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(P, "deadline_on", lambda: True)
    monkeypatch.setattr(P, "decode_seats", lambda rb: 1)
    monkeypatch.setattr(P, "side_takes_chunk", lambda sched, rest: False)
    monkeypatch.setattr(P, "serial_line", lambda: (786.0, 0.3449, "measured n=64 robust"))
    _curve_230ba()
    monkeypatch.setenv(ENV, "0")
    rows = P.pass_deadline_rows(types.SimpleNamespace(), 24000, 16384, 64)
    assert rows is None
    assert P._PROMISE["rule"] == "nocap" and P._PROMISE["pts"] and P._PROMISE["rows"] == 16384
    msg = [r.getMessage() for r in caplog.records if "-DEADLINE" in r.getMessage()]
    assert msg and "NO width cap" in msg[0] and "decode_share 0.50" in msg[0] and "curve rows:ms 340:859" in msg[0], msg
    monkeypatch.setenv(ENV, "1")
    P._deadline_said[0] = None
    capped = P.pass_deadline_rows(types.SimpleNamespace(), 24000, 16384, 64)
    assert capped is not None and capped < 16384             # the A/B reference still caps (the 230ba behaviour)


def test_the_pass_that_ran_is_priced_on_the_curve_at_its_rows_and_bounds_its_turn(monkeypatch):
    """No cap, so any width can run: the check prices the pass that RAN (a 16k pass is beyond the widest curve point 3158 rows -- the curve's last piece
    prices it), and the turn report's bound is that prediction (+ the model's 25 %), never the seed line's max(deadline, 2a)."""
    monkeypatch.setattr(P, "deadline_on", lambda: True)
    monkeypatch.setattr(P, "decode_seats", lambda rb: 1)
    monkeypatch.setattr(P, "side_takes_chunk", lambda sched, rest: False)
    monkeypatch.setattr(P, "serial_line", lambda: (786.0, 0.3449, "measured n=64 robust"))
    _curve_230ba()
    monkeypatch.setenv(ENV, "0")
    P.pass_deadline_rows(types.SimpleNamespace(), 24000, 16384, 64)
    seen = {}
    monkeypatch.setattr(fel, "pdconc_curve_pass", lambda wall, pred: seen.update(wall=wall, pred=pred))
    cv = P.pass_curve(0)
    P._pass_vs_promise(11000, 3000.0, "")
    w11k = P.curve_cost(cv["points"], 11000.0, 16384.0)
    assert seen["pred"] == pytest.approx(w11k, rel=1e-6) and seen["wall"] == 3000.0
    tokens, bound = P._LAST_BOUND[0]
    assert tokens == 11000 and bound == pytest.approx(w11k, rel=1e-6)


def test_a_pass_that_fills_the_whole_cap_is_priced_too(monkeypatch):
    """The widest pass the fit can give is exactly the cap (16384 rows of a 24k read): its prediction is the curve at 16384, not the decision's empty 0."""
    monkeypatch.setattr(P, "deadline_on", lambda: True)
    monkeypatch.setattr(P, "decode_seats", lambda rb: 1)
    monkeypatch.setattr(P, "side_takes_chunk", lambda sched, rest: False)
    monkeypatch.setattr(P, "serial_line", lambda: (786.0, 0.3449, "measured n=64 robust"))
    _curve_230ba()
    monkeypatch.setenv(ENV, "0")
    P.pass_deadline_rows(types.SimpleNamespace(), 24000, 16384, 64)
    seen = {}
    monkeypatch.setattr(fel, "pdconc_curve_pass", lambda wall, pred: seen.update(wall=wall, pred=pred))
    P._pass_vs_promise(16384, 6000.0, "")
    assert seen["pred"] > 1000.0 and P._LAST_BOUND[0][1] == pytest.approx(seen["pred"])


def test_the_decode_turn_after_a_wide_pass_is_half_its_measured_time(monkeypatch):
    """Basalt generate.cpp:9018: a 16k-row pass of 786 + 5500 ms is followed by a 3.1 s decode turn -- one longer pause, not 12 short ones."""
    st = P.state()
    P._open_turn(st, 100.0, 6286.0, 1, "beside")
    assert st.turn_budget_s == pytest.approx(0.5 * 6286.0 / 1e3)


def test_the_old_deadline_line_judges_a_no_cap_pass_by_its_prediction_band(monkeypatch):
    fe.reset_for_tests()
    clock = [1000.0]
    monkeypatch.setattr(fe, "_clock", lambda: clock[0])
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "60")
    for _ in range(12):
        promise = dict(rule="nocap", bound=3000.0, pred=3000.0, deadline=1000.0, a=786.0, b=0.3449, src="curve", n=64, curve=1)
        fel.pdconc_pass(11000, 3300.0, promise, 2300.0)       # 10 % over its prediction, 2.3 s over the 1 s deadline (by design)
    clock[0] += 61.0
    (ln,) = [x for x in fe.tick() if "name=pdconc-deadline" in x]
    assert "verdict=OK" in ln or "verdict=AT_PHYSICS" in ln, ln
    assert "by_bound=12" in ln and "over_deadline_p90=2300" in ln, ln


def test_the_on_line_names_the_switch(monkeypatch):
    monkeypatch.setenv(ENV, "0")
    assert "width_cap=off (Basalt 1:1: memory fit + equal parts, decode 0.5 x chunk time)" in P.curve_on_line()
    monkeypatch.setenv(ENV, "1")
    assert "width_cap=ON (A/B)" in P.curve_on_line()


def test_the_k2_line_reports_the_pause_tail_and_the_k3_queue_span_without_judging_them(monkeypatch):
    """p2wide-1103 review (a): with no cap on the width the pause behind a wide pass has no upper bound by construction (16k rows ~ 6.3 s pass, then a 3.1 s
    turn). The live check points are the pause p90/p99 and the K3 queue span (pass + turn = the longest a short request that arrived at the pass start
    waits; target <= 3700 ms) and the count of spans above the target. They are REPORTED, no verdict input (an upper bound is added only for a measured
    reason, never as a cap on the width)."""
    clock = [1000.0]
    monkeypatch.setattr(fe, "_clock", lambda: clock[0])
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_WINDOW_S", "60")
    even = [30.0] * 50
    turns = [(2300, 1200.0, 600.0, even, 50.0, "budget")] * 97 + [(16384, 6300.0, 3150.0, even, 50.0, "budget")] * 3
    for rows, chunk_ms, turn_ms, rounds, tok, reason in turns:
        fel.pdconc_curve_decision("nocap", True, 0.0)
        fel.pdconc_curve_turn(rows, chunk_ms, turn_ms, len(rounds), 2500.0, reason=reason, rounds_ms=rounds, tokens_per_seat=tok, ref_tok_s=0.0)
    clock[0] += 61.0
    (ln,) = [x for x in fe.tick() if "name=pdconc-curve" in x]
    assert "pause_ms_p99=" in ln and "pause_ms_p90=" in ln and "k3_queue_span_ms_p99=" in ln and "k3_queue_span_ms_p90=" in ln, ln
    assert "k3_span_over_target=3/100" in ln, ln                      # 3 x (6300 + 3150) > 3700; 97 x 1800 <= 3700
    import re

    p99 = float(re.search(r"k3_queue_span_ms_p99=([\d.]+)", ln).group(1))
    assert p99 > 3700.0, ln                                            # the tail is visible ...
    assert "verdict=HARM" not in ln, ln                                # ... and is no verdict input
