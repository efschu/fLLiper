# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PFGAP-WHERE front: where the scheduler's thread stands in front of a NEW prompt's first piece, from the beginning of the pass that takes it in to its first expert layer.

Real are the clock of the scheduler's pass (``formhp_pfgap.begin``), the clock of the prefill rounds and the looking thread."""
from __future__ import annotations

import logging
import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_pf2b_switches as switches
from flliper.srt import formhp_pfgap as PG
from flliper.srt import formhp_pfgap_where as WH
from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(WH, "_W", None)
    monkeypatch.setattr(WH, "_F", None)
    monkeypatch.delenv(WH.ENV, raising=False)
    monkeypatch.setattr(WH, "PERIOD_S", 0.001)
    yield
    for w in (WH._W, WH._F):
        if w is not None:
            w._go.clear()


def _sched(waiting=1, half_read=False):
    return types.SimpleNamespace(waiting_queue=[object()] * waiting, chunked_req=object() if half_read else None)


def plans_the_new_prompt(s=0.02):
    end = time.perf_counter() + s
    while time.perf_counter() < end:
        time.sleep(0.0002)


@pytest.fixture
def clock():
    c = CS.PrefillClock(rank=1)
    c.emit = lambda s: None
    return c


def _said(caplog, what, wait=5.0):
    end = time.monotonic() + wait
    while True:
        got = [r.getMessage() for r in caplog.records if r.getMessage().startswith(WH.MARK) and what in r.getMessage()]
        if got or time.monotonic() > end:
            return got
        time.sleep(0.005)


def test_from_the_pass_that_takes_it_in_to_its_first_expert_layer(clock, caplog):
    with caplog.at_level(logging.INFO):
        for i in range(WH.GAPS):
            PG.begin(_sched())
            plans_the_new_prompt()
            clock.begin_window(i, 2048)
        line, = _said(caplog, " max=")
        tree, = _said(caplog, " tree_ms= ")
    assert line.startswith("FORMHP-PFGAP-WHERE front gaps=12 gap_ms_med=2") and "in front of a new prompt's first piece" in line and "plans_the_new_prompt" in tree
    assert WH._W is None and WH._F.gaps == []


@pytest.mark.parametrize("why,sched,rows,counted", [("a new prompt", _sched(), WH.FRONT_ROWS, 1), ("a question", _sched(), WH.FRONT_ROWS - 1, 0), ("nobody waits", _sched(0), 2048, None),
                                                    ("a half-read prompt goes on", _sched(1, True), 2048, None)])
def test_whose_pause_counts(clock, why, sched, rows, counted):
    PG.begin(sched)
    clock.begin_window(0, rows)
    assert (None if WH._F is None else len(WH._F.gaps)) == counted


def test_a_pass_that_took_nobody_in_begins_again(clock):
    PG.begin(_sched())
    plans_the_new_prompt(0.05)
    PG.begin(_sched())
    clock.begin_window(0, 2048)
    assert WH._F.gaps[0] < 40.0


def test_the_pauses_between_two_pieces_are_counted_by_themselves(clock):
    clock.begin_window(0, 8192)
    clock.end_window()
    PG.begin(_sched(1, True))
    clock.begin_window(1, 8192)
    assert WH._F is None and len(WH._W.gaps) == 1
    clock.end_window()
    PG.begin(_sched())
    clock.begin_window(2, 8192)
    assert len(WH._F.gaps) == 1 and len(WH._W.gaps) == 2


def test_the_switch_and_a_broken_instrument(clock, monkeypatch):
    assert WH.ENV in switches.NAMES
    monkeypatch.setenv(WH.ENV, "0")
    PG.begin(_sched())
    clock.begin_window(0, 2048)
    assert WH._F is None
    monkeypatch.delenv(WH.ENV)
    monkeypatch.setattr(WH.Where, "open", lambda self: 1 // 0)
    monkeypatch.setattr(WH.Where, "close", lambda self, wide: 1 // 0)
    PG.begin(_sched())
    clock.begin_window(1, 2048)
    assert PG._P["t0"] is not None and clock.active
