# SPDX-License-Identifier: Apache-2.0
"""§41 FORMHP-HOSTIDLE: the card's idle time per round caused by the host (in-RUN: issue period - card period of the rounds the host waited for
the card, split into back-pressure / pause / rest; plus the RUN switches' idle per round) -- the acceptance number, target <= 0.5 ms."""

import inspect
import logging

import pytest

from flliper.srt.speculative import formhp_round_run as rr
from flliper.srt.speculative import formhp_round_run_sched as rs


def test_the_line_splits_in_run_idle_and_adds_the_switches(caplog):
    h = rr.HostIdle()
    h.gap(6, 64.0)                                           # one RUN switch of 64 ms idle
    out = None
    with caplog.at_level(logging.INFO):
        for i in range(rr.HostIdle.EVERY):
            out = h.round(6, 52.0 if i else None, (48.0, 50.0, 52.0)[i % 3] if i % 2 == 0 else None, 0.5, 0.2)  # card p50 = 50
    assert out is not None and out in caplog.messages
    assert "bs=6 n=64 idle_ms=3.00 target_ms=0.5 card_ms=50.00 card_src=waited issue_ms=52.00 rungap_ms=1.00 bp_ms=0.50 pause_ms=0.20" in out
    assert "rest_ms=1.30 switches=1" in out
    assert 6 not in h.w                                       # the window restarts


def test_without_a_card_bound_round_the_best_known_round_is_the_card(monkeypatch):
    monkeypatch.setattr(rr, "best_round_ms", lambda rows: 40.0)
    h = rr.HostIdle()
    out = None
    for _ in range(rr.HostIdle.EVERY):
        out = h.round(4, 45.0, None, 0.0, 0.0)
    assert "card_ms=40.00 card_src=best issue_ms=45.00" in out and "idle_ms=5.00" in out


def test_bs_windows_are_separate_and_never_raise():
    h = rr.HostIdle()
    h.round(1, 20.0, 19.0, 0.0, 0.0)
    h.round(6, 50.0, 49.0, 0.0, 0.0)
    assert set(h.w) == {1, 6} and h.w[1]["n"] == 1
    assert h.round(2, "x", None, 0.0, 0.0) is None and h.emit(99) is None


def test_the_wiring_rounds_from_the_driver_switches_from_rungap():
    src = inspect.getsource(rr.RunDriver._instrument)
    assert "HOSTIDLE.round(self.rows, _iss, period, _bp_ms, 0.0)" in src  # §43: the pause term is the card loss (pause_loss)
    assert "rr.HOSTIDLE.gap(int(g.get(\"bs\", 0) or 0), ms(g[\"t1\"], t_started))" in inspect.getsource(rs.RunGap.close)
    assert '"bs": int(getattr(drv, "rows", 0) or 0)' in inspect.getsource(rs._gap_open)
