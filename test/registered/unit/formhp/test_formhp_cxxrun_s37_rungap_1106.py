# SPDX-License-Identifier: Apache-2.0
"""§37 FORMHP-CXXRUN RUNGAP: a RUN end -> the next RUN start, split into drain (the card still works) and the idle parts (end, processing, pass,
start) per end reason (230do py-spy: 18 % of the MainThread samples in ``RunDriver._end``'s wait; the card idles only after it)."""

import inspect
import types

import pytest

from flliper.srt.speculative import formhp_round_run as rr
from flliper.srt.speculative import formhp_round_run_sched as rs

MS = 1_000_000


def _gap(why="length", t0=0, drained=40, done=41, proc=42, fct=7):
    return {"why": why, "t0": t0 * MS, "t1": drained * MS, "t2": done * MS, "t3": proc * MS, "fct": fct}


def test_close_splits_the_gap_and_a_forward_between_is_counted_apart(caplog):
    g = rs.RunGap()
    g.close(_gap(), 45 * MS, 47 * MS, 7)
    assert g.rows == [("length", 40.0, 1.0, 1.0, 3.0, 2.0)]
    g.close(_gap(), 45 * MS, 47 * MS, 8)                  # forward_ct moved: a prefill / fallback round ran between end and start
    assert len(g.rows) == 1 and g.with_forward == 1
    g.close(_gap(why="finish", drained=10, done=10, proc=11), 12 * MS, 20 * MS, 7)
    with caplog.at_level("INFO"):
        line = g.emit()
    assert line.startswith(f"{rs.MARK} RUNGAP n=2 with_forward=1 idle_ms=")
    assert "by_why=" in line and "length:1/7.00" in line and "finish:1/10.00" in line
    assert g.rows == [] and g.with_forward == 0 and any("RUNGAP" in m for m in caplog.messages)


def test_a_line_every_EVERY_samples(monkeypatch):
    g = rs.RunGap()
    monkeypatch.setattr(rs.RunGap, "EVERY", 3)
    for _ in range(3):
        g.close(_gap(), 45 * MS, 47 * MS, 7)
    assert g.lines == 1 and g.rows == []


def test_gap_open_reads_the_drivers_end_stamps_and_names_boundary_events():
    end = types.SimpleNamespace(why="boundary", events=["new_request"])
    drv = types.SimpleNamespace(end_t=(5 * MS, 9 * MS))
    g = rs._gap_open(types.SimpleNamespace(forward_ct=3), drv, end, 10 * MS)
    assert g["why"] == "new_request" and g["t0"] == 5 * MS and g["t1"] == 9 * MS and g["t2"] == 10 * MS and g["fct"] == 3
    assert rs._gap_open(types.SimpleNamespace(), types.SimpleNamespace(), end, 1) is None
    g2 = rs._gap_open(types.SimpleNamespace(), drv, types.SimpleNamespace(why="stop_id", events=[]), 10 * MS)
    assert g2["why"] == "stop_id" and g2["fct"] is None


def test_the_wiring_end_stamps_the_end_opens_the_gap_and_the_start_closes_it():
    assert "self.end_t = (t_end0, time.monotonic_ns())" in inspect.getsource(rr.RunDriver._end)
    ls = inspect.getsource(rs.loop_step)
    assert "st.gap = _gap_open(sched, drv, end, t_end_done, batch)" in ls   # §74: + the ended batch (its rids)
    ts = inspect.getsource(rs.try_start)
    assert "st.gaps.close(st.gap, t_offer, time.monotonic_ns(), getattr(sched, \"forward_ct\", None))" in ts
    assert ts.index("t_offer = time.monotonic_ns()") < ts.index("if batch is None")
