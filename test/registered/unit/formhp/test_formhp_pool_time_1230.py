# SPDX-License-Identifier: Apache-2.0
"""FORMHP-POOL-TIME (formhp_pool_time): where the time of a pass goes that takes its memory anew. CPU only, the clocks and torch's counter are played.

(1) the question it is there for: the same pass is told apart whether the memory costs or the pass is slower as such;
(2) who is held against whom, and that nobody waits for ever;
(3) other threads', other passes' and unknown figures change nothing;
(4) it hangs where it says: the pass pool begins and ends it, the look is the one FORMHP-PF-LAYERMEM takes anyway, and nothing in it can stop a pass."""
from __future__ import annotations

import os
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_pf_layermem as LM
from flliper.srt import formhp_pfpool as PO
from flliper.srt import formhp_pool_time as PT
from flliper.srt import formhp_side_mem as SM
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
MIB, MS = 1 << 20, 1_000_000


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    now = {"wall": 0, "cpu": 0}
    monkeypatch.setattr(PT, "_wall_ns", lambda: now["wall"])
    monkeypatch.setattr(PT, "_cpu_ns", lambda: now["cpu"])
    PT.reset_for_tests()
    yield now
    PT.reset_for_tests()


def a_pass(now, rows, steps, held=9000):
    """``steps`` = (ms on the clock, ms of it asleep, MiB taken) of each; -> the line at its end."""
    PT.begin(rows, held * MIB)
    for i, (wall, asleep, took) in enumerate(steps):
        now["wall"] += wall * MS
        now["cpu"] += (wall - asleep) * MS
        held += took
        if i < len(steps) - 1:
            PT.look(held * MIB)
    return PT.end(held * MIB)


PLAIN = [(10, 0, 0)] * 40


def test_the_memory_is_what_costs(clock):
    assert a_pass(clock, 16266, [(30, 15, 200)] * 16 + [(10, 0, 0)] * 24) is None, "it waits for the next one"
    said = a_pass(clock, 16202, PLAIN, held=12200)
    assert "a pass of 16266 rows took 3200 MiB of the driver in 16 of its 40 steps" in said and "against the next pass, 16202 rows" in said
    assert "took=480/160 ms (asleep 240/0)" in said and "others=240/240 ms (asleep 0/0)" in said
    assert "-> +320 ms where it took memory, +0 elsewhere, 102 ms a GiB" in said


def test_the_pass_is_slower_as_such(clock):
    """The same 320 ms more, but as long in the steps that took nothing: the memory is not it."""
    a_pass(clock, 16266, [(18, 3, 200)] * 16 + [(18, 3, 0)] * 24)
    said = a_pass(clock, 16202, PLAIN)
    assert "-> +128 ms where it took memory, +192 elsewhere" in said


@pytest.mark.parametrize("rows,steps,why", [(9000, PLAIN, "another width"), (15800, PLAIN, "three in a hundred fewer rows are 50 ms of such a pass"), (16202, PLAIN[:30], "fewer windows"), (16202, [(10, 0, 0)] * 39 + [(10, 0, 400)], "it took a good part anew itself")])
def test_only_a_pass_like_it_is_its_measure(clock, rows, steps, why):
    a_pass(clock, 16266, [(30, 15, 200)] * 16 + [(10, 0, 0)] * 24)
    said = a_pass(clock, rows, steps)
    assert "no pass like it came next" in said and "these steps 480 ms, 240 of it asleep; the others 240, asleep 0" in said, why
    assert a_pass(clock, 16202, PLAIN) is None, "said once: nobody waits any more"


def test_a_little_more_in_the_next_pass_is_no_other_pass(clock):
    a_pass(clock, 16266, [(30, 15, 200)] * 16 + [(10, 0, 0)] * 24)
    assert "against the next pass" in a_pass(clock, 16202, [(10, 0, 100)] + PLAIN[1:])


def test_two_in_a_row_that_take_memory_each_get_a_line(clock):
    """Short prompts between answers: the pool is gone in front of each. What was never held against another pass is said all the same."""
    new = [(30, 15, 200)] * 16 + [(10, 0, 0)] * 24
    assert a_pass(clock, 13436, new) is None
    assert "a pass of 13436 rows took 3200 MiB" in a_pass(clock, 13602, new)
    assert "a pass of 13602 rows" in a_pass(clock, 13602, PLAIN)


def test_nobody_elses_figures(clock):
    assert a_pass(clock, 4000, [(30, 15, 20)] * 20) is None and not PT._WAITS, "400 MiB: not worth a line"
    PT.look(5 * MIB)                                                     # a pass outside the pool
    assert PT.end(5 * MIB) is None
    PT.begin(4000, 0)                                                    # torch's counter could not be read
    PT.look(5 * MIB)
    assert PT.end(5 * MIB) is None
    PT.begin(4000, 1000 * MIB)
    t = threading.Thread(target=lambda: (PT.look(9000 * MIB), PT.look(1 * MIB)))
    t.start(), t.join()
    assert len(PT._NOW["looks"]) == 1, "another thread reads a prompt of its own"
    PT.look(1000 * MIB)
    assert PT.end(1000 * MIB) is None and PT._NOW["looks"] is None
    PT.begin(4000, 1000 * MIB)                                           # nobody looked (FLLIPER_FORMHP_PF_LAYERMEM=0)
    assert PT.end(9000 * MIB) is None and not PT._WAITS


def test_it_looks_where_the_counters_are_read_anyway(clock, monkeypatch):
    import torch

    held, reads = {"b": 9000 * MIB}, []

    def raw(t=None):
        reads.append(1)
        return {"allocated_bytes": {"all": {"current": 5, "peak": 7}}, "reserved_bytes": {"all": {"current": held["b"]}}}

    monkeypatch.setattr(SM, "raw_counters", raw)
    PT.begin(16266, held["b"])
    held["b"] += 700 * MIB
    assert LM._two(torch.cuda) == (5, 7) and len(reads) == 1, "one read for all of them"
    assert [x[2] // MIB for x in PT._NOW["looks"]] == [9000, 9700]
    monkeypatch.setattr(PT, "look", lambda held: 1 / 0)
    assert LM._two(torch.cuda) == (5, 7), "a fault in it costs the other figures nothing"


def test_the_pass_pool_begins_and_ends_it(clock, monkeypatch):
    import torch

    said = []
    monkeypatch.setattr(PT, "begin", lambda rows, held: said.append(("begin", rows, held)))
    monkeypatch.setattr(PT, "end", lambda held: said.append(("end", held)))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 77)
    PO._pool_time(16266, 5)
    PO._pool_time()
    assert said == [("begin", 16266, 5), ("end", 77)]
    for name in ("begin", "end"):
        monkeypatch.setattr(PT, name, lambda *a: 1 / 0)
    PO._pool_time(16266, 5), PO._pool_time()                              # (and never stops a pass)
