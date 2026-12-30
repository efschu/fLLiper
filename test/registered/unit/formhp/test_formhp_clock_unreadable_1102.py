# SPDX-License-Identifier: Apache-2.0
"""formhp-clock-unreadable-1102: 230z7 died in CollectiveClock.harvest_round ("CUDA error: invalid resource handle"
from Event.elapsed_time). An unreadable event pair drops the round from the measurement and never reaches the scheduler."""

from __future__ import annotations

import math
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.utils import collective_clock as C
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _Ev:
    def __init__(self, bad=False):
        self.bad = bad

    def query(self):
        return True

    def elapsed_time(self, other):
        if self.bad:
            raise RuntimeError("CUDA error: invalid resource handle")
        return 4.5


class _Span:
    def __init__(self, bad):
        self.start, self.end = _Ev(bad), _Ev()
        self.contended = True
        self.graph_replayed = False
        self.captured = False
        self.slot = None


class _Backend:
    def __init__(self):
        self.capturing = False

    def is_capturing(self):
        return self.capturing


class _RecEv(_Ev):
    recorded = 0

    def record(self):
        _RecEv.recorded += 1


def _clock():
    clk = C.CollectiveClock.__new__(C.CollectiveClock)
    clk._pool = []
    clk._backend = _Backend()
    clk._slot = None
    clk._open_span = None
    clk._round_contentions = 0
    clk._acquire = lambda: _RecEv()
    return clk


def test_repro_230z7_an_unreadable_pair_is_a_dropped_round_not_an_exception():
    clk = _clock()
    r = clk.harvest_round(_Span(bad=True))
    assert r is not None and math.isnan(r.round_ms) and r.split_refused == "events-unreadable"
    assert clk._pool == []  # the refused pair is not reused


def test_a_readable_pair_is_unchanged():
    clk = _clock()
    r = clk.harvest_round(_Span(bad=False))
    assert r.round_ms == 4.5 and len(clk._pool) == 2


def test_the_round_log_drops_the_round_and_keeps_the_sums_clean():
    from flliper.srt.managers.scheduler_components import decode_round_log as D

    log = D.DecodeRoundLog.__new__(D.DecodeRoundLog)
    log.clock = _clock()

    class _Acc:
        spans = [(_Span(bad=True), "decode", False)]

    log._pending = {1: _Acc()}
    emitted = []
    log._emit = lambda acc, results: emitted.append(results)
    log._snapshot_pending = lambda: None
    log.flush()
    assert emitted == [] and log._pending == {} and log.dropped_unreadable == 1


def test_a_round_opened_while_a_graph_is_capturing_records_no_event_and_is_dropped_by_name():
    clk = _clock()
    clk._backend.capturing = True
    _RecEv.recorded = 0
    span = clk.open_round()
    clk.close_round(span)
    assert _RecEv.recorded == 0 and clk._slot is None
    r = clk.harvest_round(span)
    assert math.isnan(r.round_ms) and r.split_refused == "recorded-in-capture" and clk._pool == []


def test_a_capture_starting_inside_an_open_round_drops_the_round_at_close():
    clk = _clock()
    _RecEv.recorded = 0
    span = clk.open_round()
    clk._backend.capturing = True
    clk.close_round(span)
    assert _RecEv.recorded == 1 and span.captured and clk._slot is None
    assert clk.harvest_round(span).split_refused == "recorded-in-capture"


def test_an_ordinary_round_is_unchanged():
    clk = _clock()
    span = clk.open_round()
    clk.close_round(span)
    r = clk.harvest_round(span)
    assert r.round_ms == 4.5 and not span.captured
