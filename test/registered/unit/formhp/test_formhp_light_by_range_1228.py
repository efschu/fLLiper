"""ds41-1228 FORMHP-PFHYB-RANGES: the CPU's part of a prompt window is a job a range, and a range gets its rows as soon as ITS job is in.

One job over all rows could only begin when the last range was through its router, and the first range waited for it: 14 to 24 ms on the 422B (nacht74) where the 5090 had its own work done after 15.

  * an early range's job begins before the window opens, over its rows alone; the hand-off waits for no other one;
  * the answer is the one of a pass in which nothing is left out, bit for bit, every lookup computed once -- in two and three ranges, with experts that have to be fetched after all, with a worker that fails;
  * FORMHP-PASS-TALLY hears of a job's rows when they are added to the rows that go on: a range that goes on without them, or with only some of them, is a wrong sum;
  * one note a window of what the CPU computed, the same as with one job.
"""

from __future__ import annotations

import os
import sys
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_pfpipe_1027 as pipe
from test_formhp_ranges_keep_their_way_1227 import once, server  # noqa: F401 -- a host with two partners whose passes run in ranges, every one counted
from test_v100_pass_tally_1225 import counted, lib  # noqa: F401

from flliper.srt import formhp_pfpool as PP
from flliper.srt.layers.moe import formhp_pfhyb as HY
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

ROWS, DEEP = 40, 200_000          # (a prompt's first piece leaves nothing to the CPU, FORMHP-PFHYB-FIRST: these passes lie behind so many tokens)


def hybrid(s, costs=(1.0, 0.1, 1.0)):
    """The coldest rows of host RAM are left to the CPU."""
    tm = s.host.tier_map
    heat = np.where(tm.host_cpu_rows() >= 0, 0.01, 100.0)
    hyb = s.pc.hyb = HY.HybridColdSet(heat_fn=lambda: heat, rows_fn=tm.host_cpu_rows, cpu_costs_fn=lambda: costs, expert_bytes=2_764_824, emit=lambda line: None)
    hyb.min_stream_ms, hyb.card_cap_on = 0.0, False       # (toy layers; and a hybrid that has measured no pass yet leaves nothing out)
    s.jobs, engine, submit = [], s.host.cpu_split.engine, HY.submit_cpu
    s.host.cpu_split.engine = lambda layer, h, slots, w: s.jobs.append((int(layer), int(h.shape[0]))) or engine(layer, h, slots, w)
    s.begun = []
    s.mp.setattr(HY, "submit_cpu", lambda fn: s.begun.append(s.host._cursor.next_layer) or submit(fn))
    return hyb


@pytest.fixture
def pair(server, counted):  # noqa: F811
    """(the host with its hybrid, the answer of a pass that leaves nothing out)"""
    s = server(rows=ROWS)
    want = s.truth(counted)
    s.hyb = hybrid(s)
    return s, want


@pytest.mark.parametrize("by_range", ["1", "0"])
def test_a_job_a_range(pair, counted, monkeypatch, by_range):  # noqa: F811
    s, want = pair
    monkeypatch.setenv(HY.RANGES_ENV, by_range)
    notes, note = [], s.hyb.note_residual
    s.hyb.note_residual = lambda n_e, n_r, ms, pred, counts, dropped, tokens, layer=None: notes.append((layer, n_e, n_r, dict(counts), dropped, tokens)) or note(n_e, n_r, ms, pred, counts, dropped, tokens, layer=layer)
    got = s.run(DEEP)
    judged = counted()
    assert once(judged) and torch.equal(got, want) and s.hyb.fallbacks == 0
    dropped = [layer for layer in range(kit.L) if s.pc.dropped_of(layer, ROWS)]
    assert dropped and len(s.begun) == len(dropped) * (2 if by_range == "1" else 1)
    assert [n[0] for n in notes] == dropped, "one note a window"
    s.notes = [(layer, n_e, n_r, counts, d, tok) for layer, n_e, n_r, counts, d, tok in notes]
    assert all(n_e == len(counts) and n_r == sum(counts.values()) and tok <= ROWS for _l, n_e, n_r, counts, _d, tok in s.notes)
    names = [name for name, *_x in judged[0].index]
    assert names.count("cpu.rows") == names.count("cpu.some") == len(s.jobs)


def test_both_ways_note_the_same(server, counted, monkeypatch):  # noqa: F811
    seen = []
    for by_range in ("1", "0"):
        s = server(rows=ROWS)
        s.truth(counted)
        hyb, notes = hybrid(s), []
        note = hyb.note_residual
        hyb.note_residual = lambda n_e, n_r, ms, pred, counts, dropped, tokens, layer=None: notes.append((layer, n_e, n_r, sorted(counts.items()), dropped, tokens)) or note(n_e, n_r, ms, pred, counts, dropped, tokens, layer=layer)
        monkeypatch.setenv(HY.RANGES_ENV, by_range)
        s.run(DEEP)
        assert once(counted())
        seen.append(notes)
    assert seen[0] == seen[1] and seen[0]


def test_the_hand_off_waits_for_its_own_job_alone(pair, counted, monkeypatch):  # noqa: F811
    """The last range's job does not end before the first range has its rows: with one job a window this pass would never end."""
    s, want = pair
    handed, slow = threading.Event(), []
    submit, hand = HY.submit_cpu, HY.LightByRange.of

    def later(fn):
        n = len(slow)
        slow.append(n)

        def run():
            if n % 2:                                                  # the second job of every window is the last range's
                assert handed.wait(30.0), "the first range was not handed its rows"
                handed.clear()
            return fn()

        return submit(run)

    monkeypatch.setattr(HY, "submit_cpu", later)
    added = HY.PendingCpuPart.added
    first = []
    monkeypatch.setattr(HY.LightByRange, "of", lambda self, part: first.append(hand(self, part)) or first[-1])
    monkeypatch.setattr(HY.PendingCpuPart, "added", lambda self: added(self) or (handed.set() if first and self is first[-1] and self._resolved else None))
    got = s.run(DEEP)
    assert once(counted()) and torch.equal(got, want) and len(first) == len(slow) // 2 > 0


@pytest.mark.parametrize("fault", ["without", "some"])
def test_a_range_that_goes_on_before_its_rows_are_whole_is_a_wrong_sum(pair, counted, monkeypatch, fault):  # noqa: F811
    s, _want = pair

    class Nothing:                                                     # a hand-off that forgets the CPU's part
        early, wait_ms, _resolved = None, 0.0, True

        def resolve(self):
            return None

        def added(self):
            return None

    if fault == "without":
        monkeypatch.setattr(HY.LightByRange, "of", lambda self, part: Nothing())
    else:                                                              # .. or whose job left out one of the experts the window left out
        begin = s.host._hyb_residual

        def job(layer, round_no, T, H, h, slots, w, io, dropped, *a, **k):
            at = k.get("at")
            return begin(layer, round_no, T, H, h, slots, w, io, dropped[:-1] if at is not None and not at["last"] and len(dropped) > 1 else dropped, *a, **k)

        monkeypatch.setattr(s.host, "_hyb_residual", job)
    s.run(DEEP)
    p, wrong, _n = counted()
    assert not p.failed and wrong, "nobody noticed"
    m = s.host.a_rows(ROWS)
    assert all(x["row"] < m and x["total"] < x["need"] for x in wrong)     # rows of the first range, a lookup missing


def test_experts_that_have_to_be_fetched_after_all(server, counted):  # noqa: F811
    """What the heat called cold and the router asks for often is streamed on this card, once a range, behind the layer's own stream."""
    s = server(rows=ROWS)
    want = s.truth(counted)
    hyb = hybrid(s, costs=(1.0, 400.0, 1.0))
    calls, cold = [], s.host.cold_stream
    real = type(cold).__call__
    s.mp.setattr(type(cold), "__call__", lambda self, layer, h, slots, w, rows=None: calls.append((int(layer), int(h.shape[0]), len(rows) if rows is not None else None)) or real(self, layer, h, slots, w, rows=rows))
    got = s.run(DEEP)
    assert once(counted()) and torch.equal(got, want) and hyb.total["rescued"] > 0
    m = s.host.a_rows(ROWS)
    by = {layer: [n for lay, n, _r in calls if lay == layer] for layer in range(kit.L)}
    assert all(rows[0] == ROWS for rows in by.values()) and any(m in rows[1:] for rows in by.values()) and all(set(rows[1:]) <= {m, ROWS - m} for rows in by.values()), by


@pytest.mark.parametrize("dead", ["first", "last", "all"])
def test_a_worker_that_fails(pair, counted, monkeypatch, dead):  # noqa: F811
    s, want = pair
    n = []

    def submit(fn, submit=HY.submit_cpu):
        n.append(0)
        if dead == "all" or (len(n) % 2 == 1) == (dead == "first"):
            raise RuntimeError("no thread (test)")
        return submit(fn)

    monkeypatch.setattr(HY, "submit_cpu", submit)
    got = s.run(DEEP)
    assert once(counted()) and torch.equal(got, want) and s.hyb.fallbacks > 0


def test_three_ranges(pair, counted, monkeypatch):  # noqa: F811
    s, want = pair
    monkeypatch.setattr(PP, "pass_prefix", lambda: DEEP)
    y, _st, _wf = pipe.wavefront_k(s.rig, s.toy, s.x, [8, 24])
    assert once(counted()) and torch.equal(y, want)
    assert len(s.begun) == 3 * sum(1 for layer in range(kit.L) if s.pc.dropped_of(layer, ROWS))


def test_the_switch_is_on_and_in_the_switch_file():
    from flliper.srt import formhp_pf2b_switches as sw
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_PFHYB_RANGES.get() is True and HY.RANGES_ENV in sw.NAMES
