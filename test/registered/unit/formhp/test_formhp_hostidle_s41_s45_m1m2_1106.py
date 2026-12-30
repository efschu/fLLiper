# SPDX-License-Identifier: Apache-2.0
"""§67 (item 8, review s41-s45 M1 / M2): the HOSTIDLE number divides by ALL rounds but a RUN switch with a forward in between has no idle sample -- the number read low exactly
under RUN churn; now idle_probed / windows_lost say how much of it is covered, and the pause class says it includes the boundary commit's card time."""

import logging
import types

from flliper.srt.speculative import formhp_round_run as rr
from flliper.srt.speculative import formhp_round_run_sched as rs


def _fresh():
    h = rr.HostIdle()
    h.EVERY = 100
    return h


def test_m1_the_exact_line_names_the_coverage_and_the_lost_windows(caplog):
    h = _fresh()
    h.note_lost()
    h.note_lost()
    with caplog.at_level(logging.INFO, logger=rr.logger.name):
        for i in range(4):
            h.round(6, 40.0, 38.0, 0.0, 0.0)
            h.exact(6, 40.0, 0.5 if i < 3 else None, "rest")       # 3 of 4 rounds carry an idle sample
        line = h.emit(6)
    assert "idle_probed=3/4" in line and "windows_lost=2" in line and "boundary commit's card time" in line
    assert h.lost == 0                                              # the counter is per line


def test_m1_a_not_clean_start_and_a_forward_between_are_counted():
    rr.HOSTIDLE.lost = 0
    g = rs.RunGap()
    g.close({"fct": 3, "why": "x", "t0": 0, "t1": 1, "t2": 2, "t3": 3, "bs": 6}, 4, 5, fct=9)       # a forward ran between the end and this start
    assert rr.HOSTIDLE.lost == 1 and g.with_forward == 1
    rr.HOSTIDLE.lost = 0


def test_m1_the_estimating_line_carries_the_counter_too(caplog):
    h = _fresh()
    h.note_lost()
    h.round(6, 40.0, 38.0, 0.0, 0.0)
    for _ in range(3):
        h.round(6, 40.0, 38.0, 0.0, 0.0)
    h.lines = 0
    h.w[6] = h.w.get(6) or h._b(6)
    h.w[6]["n"] = 1
    h.w[6]["xn"] = 0
    line = h.emit(6)
    assert line is not None and "windows_lost=" in line
