# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 FORMHP-PFGAP-WHERE: where the scheduler thread stands between two pieces of a prompt (formhp_pfgap_where), hung on the real clock of the prefill rounds.

  * after twelve gaps (or a minute) one line: the median gap, the time of each step of the loop and of each chain of functions -- and they add up to the gap;
  * and the same looks as a tree (24.12.): under each function what it called, so that sixty chains below a millisecond each still name what they have in common;
  * only between two wide pieces: a small prompt opens nothing, a long pause and a gap in front of a small pass count for nothing;
  * nobody looks while no gap is open; switched off there is no thread; a broken instrument costs its line, never a piece;
  * qwen-1224: the gap behind a pass that is written down is written down, too -- look by look, in order, on the marks' clock; the summing line stays as it is.
  * ds41-1227: a look lets go of what it looked at: the last one of a gap lies in the next piece, and that piece's tensors are not kept behind it."""
from __future__ import annotations

import logging
import os
import re
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_pfgap_where as WH  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

LOOP = '''
import time
def busy(s):
    end = time.perf_counter() + s
    while time.perf_counter() < end:
        time.sleep(0.0005)
def evict(s): busy(s)
def alloc(s): evict(s)
def get_next_batch_to_run(s): alloc(s)
def attention(s): busy(s)
def run_batch(s): attention(s)
def event_loop_overlap(end, begin, a, b, n):
    for i in range(n):
        end(i)
        get_next_batch_to_run(a)
        run_batch(b)
        begin(i + 1)
'''


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(WH, "_W", None)
    monkeypatch.delenv(WH.ENV, raising=False)
    yield
    if WH._W is not None:
        WH._W._go.clear()


def _loop():
    ns = {}
    exec(compile(LOOP, "/opt/src/python/flliper/srt/managers/scheduler.py", "exec"), ns)
    return ns["event_loop_overlap"]


def _clock():
    c = CS.PrefillClock(rank=1)
    c.emit = lambda s: None
    return c


def _said(caplog, what=" max=", n=1, wait=5.0):
    """The lines a thread of the instrument says beside the next piece."""
    end = time.monotonic() + wait
    while True:
        got = [r.getMessage() for r in caplog.records if r.getMessage().startswith(WH.MARK) and what in r.getMessage()]
        if len(got) >= n or time.monotonic() > end:
            return got
        time.sleep(0.005)


def _go(n, rows=8192, a=0.03, b=0.015, rows_next=None):
    c = _clock()
    c.begin_window(0, rows)

    def begin(i):
        c.begin_window(i, rows if rows_next is None else rows_next)
        if rows_next is not None:
            c.end_window()
            c.begin_window(i, rows)

    _loop()(lambda i: c.end_window(), begin, a, b, n)
    return c


def test_twelve_gaps_are_one_line_that_adds_up(caplog):
    with caplog.at_level(logging.INFO):
        _go(WH.GAPS + 3)
        said = _said(caplog)
    assert len(said) == 1, said
    x = said[0]
    gap = float(re.search(r"gap_ms_med=(\d+)", x)[1])
    steps = {k: float(v) for k, v in re.findall(r"([\w-]+):(\d+)", re.search(r"steps_ms=(\S+)", x)[1])}
    chains = [(float(v), k) for v, k in re.findall(r"([\d.]+) ([\w<>]+)@", x.split("chains_ms= ")[1])]
    assert "gaps=12" in x and gap >= 45 and steps["get_next_batch_to_run"] > 1.4 * steps["run_batch"] > 10
    assert abs(sum(steps.values()) - gap) < 0.25 * gap, (steps, gap)
    top = max(chains)[1]
    assert top.endswith("get_next_batch_to_run>alloc>evict>busy") and any("run_batch>attention>busy" in k for _v, k in chains)
    assert re.search(r"@scheduler\.py:\d+", x)


def test_the_tree_puts_every_look_under_the_functions_that_led_to_it(caplog):
    with caplog.at_level(logging.INFO):
        _go(WH.GAPS)
        x = _said(caplog, " tree_ms= ")[0].split("tree_ms= ")[1]
    m = re.match(r"get_next_batch_to_run>alloc>evict>busy(?:>@scheduler\.py:\d+)? ([\d.]+)(?:\(.*?\))? run_batch>attention>busy(?:>@scheduler\.py:\d+)? ([\d.]+)", x)
    assert m, x                                                                # one function only called the next: they stand in one name, the longer step first
    assert float(m[1]) > 1.4 * float(m[2]) > 14


def test_small_chains_are_added_up_where_they_meet():
    import collections

    paths = collections.Counter({("run", "fit", f"small{i}", f"@a.py:{i}"): 6.0 for i in range(20)})       # twelve gaps: 0.5 ms a gap each, ten together
    paths[("run", "launch", "@b.py:7")] = 36.0
    paths[("tick", "@c.py:1")] = 2.4
    assert WH.tree(paths, 12) == "run 13.0(fit 10.0 launch>@b.py:7 3.0)"
    assert WH.tree(collections.Counter(), 1) == ""


def test_only_the_gaps_between_two_wide_pieces(caplog, monkeypatch):
    with caplog.at_level(logging.INFO):
        _go(3, rows=512, a=0.01, b=0.0)
        assert WH._W is None                                                   # small prompts: not even a thread
        _go(3, rows=8192, rows_next=64, a=0.01, b=0.0)                         # a wide piece, then a small pass
        assert WH._W is not None and WH._W.gaps == [] and not WH._W.steps
        monkeypatch.setattr(WH, "LONGEST_S", 0.005)
        _go(2, a=0.01, b=0.0)
        assert WH._W.gaps == []
        time.sleep(0.1)
    assert not [r for r in caplog.records if WH.MARK in r.getMessage()]


def test_a_minute_is_enough_for_a_line(caplog, monkeypatch):
    with caplog.at_level(logging.INFO):
        _go(1, a=0.01, b=0.0)
        assert len(WH._W.gaps) == 1
        WH._W._said -= WH.EVERY_S + 1
        _go(1, a=0.01, b=0.0)
        assert _said(caplog, " gaps=2 ") and WH._W.gaps == [] and not WH._W.paths


def test_nobody_looks_while_no_gap_is_open(monkeypatch):
    seen, real = [], sys._current_frames
    monkeypatch.setattr(WH.sys, "_current_frames", lambda: seen.append(1) or real())
    _go(1, a=0.03, b=0.0)
    n = len(seen)
    assert n >= 3
    time.sleep(0.05)
    assert len(seen) <= n + 1


def test_off_and_broken(monkeypatch):
    monkeypatch.setenv(WH.ENV, "0")
    _go(2, a=0.002, b=0.0)
    assert WH._W is None
    monkeypatch.delenv(WH.ENV)
    monkeypatch.setattr(WH.Where, "open", lambda self: 1 // 0)
    monkeypatch.setattr(WH.Where, "close", lambda self, wide: 1 // 0)
    c = _go(2, a=0.002, b=0.0)
    assert c.active and c.tokens == 8192                                        # the pieces went on


class _Marked:
    """The pass formhp_pf_line has just marked."""

    def __init__(self, round_no: int, dump: bool):
        self.round_no, self.dump = round_no, dump


def test_the_gap_behind_a_pass_that_is_written_down_is_written_down(monkeypatch, tmp_path, caplog):
    import json

    from flliper.srt import formhp_pass_profile as pp
    from flliper.srt import formhp_pf_line as pl

    monkeypatch.setattr(pp, "folder", lambda: str(tmp_path))
    monkeypatch.setattr(pl, "_LINE", {"obj": _Marked(41, True), "tried": True})
    before = time.perf_counter()
    with caplog.at_level(logging.INFO):
        _go(1)
        end = time.monotonic() + 5.0
        while not list(tmp_path.glob("pf-gap-*.json")) and time.monotonic() < end:
            time.sleep(0.01)
        monkeypatch.setattr(pl, "_LINE", {"obj": _Marked(42, False), "tried": True})                 # the next pass is only marked, its gap is only added up
        _go(1)
        time.sleep(0.05)
    files = list(tmp_path.glob("pf-gap-*.json"))
    assert len(files) == 1 and files[0].name.endswith("-41-r0.json"), files
    d = json.loads(files[0].read_text())
    looks = d["looks"]
    assert d["behind"] == 41 and before < d["t0"] < time.perf_counter() and 44 <= d["ms"] < 500
    assert [t for t, _c, _p in looks] == sorted(t for t, _c, _p in looks) and len(looks) >= d["ms"] / 6 and looks[-1][0] <= d["ms"] + 5
    cpu = [p for _t, _c, p in looks]                                                                  # the loop sleeps nearly all the time: its own processor time says so
    assert cpu == sorted(cpu) and cpu[0] == 0 and cpu[-1] < 0.5 * d["ms"]
    whole = [c.split("@")[0] for _t, c, _p in looks]
    plan = [i for i, c in enumerate(whole) if c.startswith("event_loop_overlap>get_next_batch_to_run>alloc>evict")]
    run = [i for i, c in enumerate(whole) if c.startswith("event_loop_overlap>run_batch>attention")]
    assert plan and run and max(plan) < min(run), whole                                               # what came first stands first
    lasts = [looks[max(i)][0] - looks[min(i)][0] for i in (plan, run)]                                # as long as they were at least asked to sleep, 30 and 15 ms, less a look at either end: on a
    assert lasts[0] > 18 and lasts[1] > 6, (lasts, d["ms"])                                           # machine with much to do either may last longer, and which of them is chance
    assert len(WH._W.gaps) == 2 and sum(WH._W.steps.values()) == pytest.approx(sum(WH._W.gaps), rel=0.05)      # both gaps are in the line's sums
    assert all(k.count(">") < WH.DEPTH for k in WH._W.chains)


def test_a_folder_that_takes_nothing_costs_the_file_only(monkeypatch, caplog):
    from flliper.srt import formhp_pass_profile as pp
    from flliper.srt import formhp_pf_line as pl

    monkeypatch.setattr(pp, "folder", lambda: "/nowhere/at/all")
    monkeypatch.setattr(pl, "_LINE", {"obj": _Marked(7, True), "tried": True})
    with caplog.at_level(logging.WARNING):
        _go(2)
        time.sleep(0.05)
    assert len(WH._W.gaps) == 2 and WH._W._thread.is_alive()
    assert [r for r in caplog.records if "could not be written" in r.getMessage()]


@pytest.mark.parametrize("what", ["", "front "])
def test_a_look_lets_go_of_the_piece_it_saw(what):
    """Start 44 of the DeepSeek-V4.1: the last look in front of a prompt lay in its first piece, and the looking thread kept that frame -- 683 MiB of streams and embedding rows of the 5090 through the whole prompt."""
    import gc
    import weakref

    class Streams:
        pass

    where, seen = WH.Where(what), []

    def dense(h):                                                              # the innermost function: what a look finds
        end = time.monotonic() + 10
        while len(where._now) < 3 and time.monotonic() < end:
            time.sleep(0.001)
        assert len(where._now) >= 3
        where.close(True)                                                      # the piece's first expert layer

    def piece():
        h = Streams()
        seen.append(weakref.ref(h))
        dense(h)

    gc.collect()
    gc.disable()                                                               # (it has to go by itself, not when somebody sweeps up)
    try:
        where.open()
        piece()
        end = time.monotonic() + 2                                             # (a look that was under way when the gap closed takes some 20 us)
        while seen[0]() is not None and time.monotonic() < end:
            time.sleep(0.005)
        assert seen[0]() is None, "somebody still holds the piece's frame"
    finally:
        gc.enable()
