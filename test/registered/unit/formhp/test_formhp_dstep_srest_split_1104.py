# SPDX-License-Identifier: Apache-2.0
"""formhp-a0-srest-1104 (+ review fix, srest-review-1104 MUSS): FORMHP-DSTEP splits its s_rest window by batch kind
with PFPAUSE's lifetime counters. CPU only.

Acceptance (forward-paketplan-v7 §A0-b): the line names s_rest in >= 2 sub-parts (per-kind iterations and ms, result parts
separate) and carries the K2a window flag ``sr_prefill`` (extend passes between the rounds; 0 = decode-only window).

Review fix (srest-review-1104): the delta base is the WINDOW start, not the line. ``_sr_snapshot`` runs in ``_reset()``
(after every line, and on every pause restart) and seeds at the FIRST ``begin()``; boot/warmup iterations and the pause's
own passes stay out of the next window instead of being charged to it. The former "whole first snapshot counts" fixed the
boot phase into line 1 -- adapted here: line 1 counts iterations from the first begin on, pause-only extend leaves a
pure-decode window at ``sr_prefill=0``.
"""

from __future__ import annotations

from flliper.srt import formhp_dstep as ds
from flliper.srt import formhp_pfpause as pf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-test-cpu")


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def step(self, ms):
        self.t += ms / 1000.0


def _round(d, clk, rest_ms):
    d.begin(rows=8)
    clk.step(4.0)
    d.mark("d_wait")
    clk.step(6.0)
    d.mark("v_replay")
    out = d.end()
    clk.step(rest_ms)
    return out


def _fresh():
    return {"extend": 0, "extend_ms": 0.0, "decode": 0, "decode_ms": 0.0, "idle": 0, "idle_ms": 0.0,
            "other": 0, "other_ms": 0.0, "res_extend_ms": 0.0, "res_decode_ms": 0.0, "res_other_ms": 0.0}


def test_first_window_counts_only_iterations_after_the_first_begin():
    L = _fresh()
    orig = pf.lifetime
    try:
        pf.lifetime = lambda: dict(L)
        # boot/warmup history BEFORE the first round: it must not land in the first window
        L["extend"] += 5
        L["extend_ms"] += 500.0
        clk = _Clock()
        lines = []
        d = ds.FormhpDStep(2, rank=0, clock=clk, emit=lines.append, cpu_clock=None)
        # every=2: the first line lands at the end of round 3 (each consecutive begin adds one wall). Its gaps hold
        # one decode iteration (+10 ms, +2 ms result).
        _round(d, clk, 3.0)
        L["decode"] += 1
        L["decode_ms"] += 10.0
        L["res_decode_ms"] += 2.0
        _round(d, clk, 3.0)
        _round(d, clk, 3.0)
        assert len(lines) == 1
        first = ds.parse_dstep_line(lines[0])
        assert first["sr_prefill"] == "0"                      # the boot extend history is NOT this window's
        assert first["sr_iters"] == "extend:0,decode:1,idle:0,other:0"
        assert first["sr_ms"] == "extend:0.0,decode:5.0,idle:0.0,other:0.0"          # /n rounds (2)
        assert first["sr_res_ms"] == "extend:0.0,decode:1.0,other:0.0"
        # window 2 = rounds 4+5 only (the reset after line 1 restarted the delta): two extend passes + one decode
        L["extend"] += 2
        L["extend_ms"] += 40.0
        L["res_extend_ms"] += 9.0
        _round(d, clk, 3.0)
        L["decode"] += 1
        L["decode_ms"] += 6.0
        L["res_decode_ms"] += 1.0
        _round(d, clk, 3.0)
        assert len(lines) == 2
        second = ds.parse_dstep_line(lines[1])
        assert second["sr_prefill"] == "2"
        assert second["sr_iters"] == "extend:2,decode:1,idle:0,other:0"
        assert second["sr_ms"] == "extend:20.0,decode:3.0,idle:0.0,other:0.0"
        assert second["sr_res_ms"] == "extend:4.5,decode:0.5,other:0.0"
    finally:
        pf.lifetime = orig


def test_pause_passes_stay_out_of_the_next_decode_only_window():
    """Review repro (srest-review-1104): one round, a pause with 40 extend passes, then a pure-decode window -- the
    line must report sr_prefill=0; without the window-start snapshot it reported 40."""
    L = _fresh()
    orig = pf.lifetime
    try:
        pf.lifetime = lambda: dict(L)
        clk = _Clock()
        lines = []
        d = ds.FormhpDStep(2, rank=0, clock=clk, emit=lines.append, cpu_clock=None)
        while len(lines) < 1:
            _round(d, clk, 3.0)
        # one more round with a long trailing gap (> IDLE_RESTART_S), the pause holds only extend passes
        _round(d, clk, 5000.0)
        L["extend"] += 40
        L["extend_ms"] += 4000.0
        while len(lines) < 2:
            _round(d, clk, 3.0)                                # a decode-only window: no extend between its rounds
        second = ds.parse_dstep_line(lines[1])
        assert second["sr_prefill"] == "0"
        assert second["sr_ms"].startswith("extend:0.0")
    finally:
        pf.lifetime = orig


def test_sr_fields_stay_away_without_pfpauses_counters():
    orig = pf.lifetime
    try:
        def boom():
            raise RuntimeError("no counters")

        pf.lifetime = boom
        clk = _Clock()
        lines = []
        d = ds.FormhpDStep(2, rank=0, clock=clk, emit=lines.append, cpu_clock=None)
        rounds = 0
        while not lines and rounds < 20:
            _round(d, clk, rest_ms=3.0)
            rounds += 1
        assert len(lines) == 1
        fields = ds.parse_dstep_line(lines[0])
        assert "sr_iters" not in fields and "sr_prefill" not in fields
        assert fields["s_rest_ms"] != "-"
    finally:
        pf.lifetime = orig
