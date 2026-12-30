# SPDX-License-Identifier: Apache-2.0
"""§79 s_admit_* (230ef RUNGAP: s_admit 11-22 ms p50, p90 to 125 ms of a 19-31 ms pass at every RUN switch; the pass admitted nobody in 62 of 64
switches): the admission is split by its own marks -- prio (calc_priority = the radix match), l2lost, order, bundle, fit_fc / fit_decide / fit
(chunk_fit_width: forecasts / ChunkFit.decide / room), adder, loop, accept, batch -- and ``s_admit_rest`` = s_admit less the marks. Log only: the marks are
booked into the open RUN-switch pass collection (``formhp_roundgap.pass_open`` / ``pass_take``) and printed by FORMHP-CXXRUN RUNGAP ``pass_split``."""

import inspect
import re
import time

from flliper.srt import formhp_roundgap as rg
from flliper.srt import formhp_scheduler_hooks as hooks
from flliper.srt.managers import scheduler as sch
from flliper.srt.speculative import formhp_round_run_sched as rs

MS = 1_000_000


def test_marks_book_the_segments_between_them_into_the_open_pass():
    rg.reset_for_tests()
    rg.pass_open()
    rg.admit_begin()
    time.sleep(0.004)
    rg.admit_mark("pre")
    time.sleep(0.006)
    rg.admit_mark("prio")
    rg.admit_mark("prio")                              # a second mark of the same name adds up
    out = rg.pass_take()
    assert 3.0 < out["s_admit_pre"] < 40.0 and 5.0 < out["s_admit_prio"] < 60.0


def test_no_open_pass_no_booking_and_no_clock_state():
    rg.reset_for_tests()
    rg.admit_begin()                                   # gap closed
    rg.admit_mark("pre")
    assert rg.pass_take() == {} and rg._S["adm_t"] is None


def test_the_switch_off_books_nothing(monkeypatch):
    rg.reset_for_tests()
    rg.pass_open()
    monkeypatch.setattr(rg, "_on", False)
    rg.admit_begin()
    rg.admit_mark("pre")
    assert rg._S["adm_t"] is None and rg.pass_take() == {}


def test_the_line_prints_the_marks_and_the_rest():
    g = rs.RunGap()
    sp = {"sched": 14.0, "s_admit": 12.0, "s_admit_prio": 3.0, "s_admit_fit_decide": 5.0, "s_admit_loop": 1.0, "s_tick": 1.0}
    d = {"why": "new_request", "t0": 0, "t1": 40 * MS, "t2": 41 * MS, "t3": 42 * MS, "fct": 7, "spans": sp}
    g.close(d, 56 * MS, 60 * MS, 7)
    line = g.emit()
    split = line.split("pass_split[n=1]=")[1].split(" ")[0]
    parts = dict(p.split(":") for p in split.split(","))
    assert parts["s_admit_prio"].startswith("3.00/") and parts["s_admit_fit_decide"].startswith("5.00/")
    assert parts["s_admit_rest"].startswith("3.00/")        # 12 - (3 + 5 + 1)
    assert "s_admit_*" in line                                # the legend names them


def test_no_marks_no_rest_entry():
    g = rs.RunGap()
    d = {"why": "new_request", "t0": 0, "t1": 40 * MS, "t2": 41 * MS, "t3": 42 * MS, "fct": 7, "spans": {"sched": 2.0, "s_admit": 1.5}}
    g.close(d, 45 * MS, 47 * MS, 7)
    assert "s_admit_rest" not in g.emit().split("pass_split[n=1]=")[1].split(" ")[0]


def test_the_scheduler_places_every_mark_in_order():
    src = inspect.getsource(sch.Scheduler._get_new_batch_prefill_raw)
    names = re.findall(r'_formhp_rgm\.admit_(?:begin|mark)\((?:"(\w+)")?\)', src)
    assert names == ["", "pre", "prio", "l2lost", "order", "bundle", "fit", "adder", "loop", "accept", "batch"], names
    assert src.index("admit_begin()") < src.index('admit_mark("pre")')


def test_the_fit_hook_marks_its_forecasts_and_the_decision():
    src = inspect.getsource(hooks.chunk_fit_width)
    assert src.index('admit_mark("fit_fc")') < src.index("fit.decide(") < src.index('admit_mark("fit_decide")')
    assert "fit.decide(" in src[src.index('admit_mark("fit_decide")'):]   # the refit after the room is the caller's "fit" tail
