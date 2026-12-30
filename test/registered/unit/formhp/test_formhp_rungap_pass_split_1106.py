# SPDX-License-Identifier: Apache-2.0
"""§75 FORMHP-CXXRUN RUNGAP pass_split / offer_ms / pass_by_why (run-laenge-roundgap-1106: pass_ms 18.2 ms per RUN switch was ONE number, 58 % of the rest idle): the
scheduler pass between a RUN's end and the next offer is split by the scheduler's own ROUNDGAP marks (lane / ext / war / side / sched with s_pre s_tick s_merge
s_ticks s_admit s_decode / post / other), the start_ms by the worker's offer."""

import inspect
import time
import types

from flliper.srt import formhp_roundgap as rg
from flliper.srt.speculative import formhp_round_run_sched as rs

MS = 1_000_000


def _g(why="finish", spans=None, t_off=None):
    d = {"why": why, "t0": 0, "t1": 40 * MS, "t2": 41 * MS, "t3": 42 * MS, "fct": 7}
    if spans is not None:
        d["spans"] = spans
    if t_off is not None:
        d["t_off"] = t_off
    return d


def test_pass_open_collects_the_marks_and_pass_take_hands_them_over():
    rg.reset_for_tests()
    rg.pass_open()
    t0 = time.perf_counter()
    rg.span("war", t0 - 0.002)
    t1 = rg.span_next("s_pre", t0 - 0.004)
    rg.span("sched", t0 - 0.006)
    out = rg.pass_take()
    assert abs(out["war"] - 2.0) < 1.0 and abs(out["sched"] - 6.0) < 1.0 and "s_pre" in out and t1 > 0
    assert rg.pass_take() == {}                                   # closed: nothing open any more
    rg.span("war", t0)                                            # a mark with no open gap books nothing
    assert rg.pass_take() == {}


def test_the_pass_gap_is_no_decode_gap_for_the_python_rounds_line():
    rg.reset_for_tests()
    rg.pass_open()
    assert rg.launch(types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_decode=lambda: True))) is None   # not counted
    assert rg._S["gaps"] == []


def test_a_python_round_gap_is_not_taken_over_by_pass_take():
    rg.reset_for_tests()
    rg.result_done(types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_decode=lambda: True)))
    assert rg.pass_take() == {}
    assert rg._S["t_res"] is not None                             # the decode gap stays open for launch()


def test_the_line_names_the_pass_parts_and_the_offer(caplog):
    g = rs.RunGap()
    sp = {"war": 0.5, "side": 0.2, "sched": 12.0, "s_admit": 7.0, "s_tick": 3.0, "post": 1.0}
    g.close(_g(spans=sp, t_off=int(44.5 * MS)), 44 * MS, 47 * MS, 7)      # offer entered at 44 ms, done at 44.5 ms
    g.close(_g(why="stop_id", spans=sp, t_off=46 * MS), 44 * MS, 47 * MS, 7)
    with caplog.at_level("INFO"):
        line = g.emit()
    assert "offer_ms=" in line and "pass_by_why=" in line and "pass_split[n=2]=" in line
    split = line.split("pass_split[n=2]=")[1].split(" ")[0]
    parts = dict(p.split(":") for p in split.split(","))
    assert set(parts) >= {"sched", "s_admit", "s_tick", "war", "side", "post", "other"}
    assert parts["sched"].startswith("12.00/")
    assert g.ex == []                                              # emitted and cleared with the rows


def test_other_is_the_pass_minus_its_top_level_marks():
    g = rs.RunGap()
    g.close(_g(spans={"sched": 2.0, "s_admit": 1.5}), 45 * MS, 47 * MS, 7)      # pass = t3 (42) -> offer (45) = 3 ms; named top-level 2 ms
    line = g.emit()
    assert "other:1.00/1.00" in line


def test_rows_without_spans_do_not_break_the_line():
    g = rs.RunGap()
    g.close(_g(), 45 * MS, 47 * MS, 7)
    line = g.emit()
    assert "pass_split[n=0]=-" in line and "offer_ms=0.00/0.00" in line


def test_the_wiring():
    ls = inspect.getsource(rs.loop_step)
    assert ls.index("st.gap = _gap_open(") < ls.index("_pass_open()")
    ts = inspect.getsource(rs.try_start)
    assert ts.index("t_offer = time.monotonic_ns()") < ts.index("_pass_take()") < ts.index("if batch is None")
    assert 'st.gap["spans"], st.gap["t_off"] = pass_spans, t_off_done' in ts
    from flliper.srt.managers import scheduler as sch
    src = inspect.getsource(sch.Scheduler.event_loop_overlap)
    for mark in ('_roundgap.span("lane"', '_roundgap.span("ext"', '_roundgap.span("war"', '_roundgap.span("side"', '_roundgap.span("sched"', '_roundgap.span("post"'):
        assert mark in src
