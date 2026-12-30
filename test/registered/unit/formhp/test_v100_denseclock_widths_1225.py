# SPDX-License-Identifier: Apache-2.0
"""FORMHP-DENSECLOCK with several recordings: a round of 8 rows and the wide round of 64 rows pass different marks, and a sample is read with those of the round that ran.

The recordings run on a stand-in card: under a recording a stamp kernel and a piece of work become nodes, a replay runs them again, each stamp with the time it runs at (that is what the card does with
the stamp kernel of layers/moe/formhp_hostsplit). The clock, its slots, the RUN ring and the line are the server's."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_denseclock as dc
from flliper.srt import formhp_graphclock as gc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

KINDS = ["gdn", "gdn", "gdn", "attn", "gdn", "gdn", "gdn", "attn"]        # layers 2, 4 (gdn) and 3, 7 (attn) are sampled
#: us a mark ends behind the one before it. The round of 8 rows norms the recurrent layer's output inside its core kernel ...
EIGHT = {"gdn": (("~down", 4), ("hc_attn", 6), ("~in_proj", 20), ("~core", 11), ("block", 9), ("hc_mlp", 12), ("route", 6), ("prep", 5), ("shared", 9), ("moe", 30), ("hc_comb", 3)),
         "attn": (("~down", 4), ("hc_attn", 6), ("~qkv", 33), ("~attn", 21), ("block", 6), ("hc_mlp", 12), ("route", 6), ("prep", 5), ("shared", 9), ("moe", 30), ("hc_comb", 3))}
#: ... the round of 64 rows of one request in one of its own, and everything takes longer
WIDE = {"gdn": (("~down", 9), ("hc_attn", 11), ("~in_proj", 50), ("~core", 41), ("~gnorm", 7), ("block", 22), ("hc_mlp", 22), ("route", 16), ("prep", 9), ("shared", 19), ("moe", 90), ("hc_comb", 8)),
        "attn": (("~down", 9), ("hc_attn", 11), ("~qkv", 73), ("~attn", 61), ("block", 16), ("hc_mlp", 22), ("route", 16), ("prep", 9), ("shared", 19), ("moe", 90), ("hc_comb", 8))}


class Card:
    def __init__(self) -> None:
        self.ns, self.nodes, self.table = 1_000_000_000, None, None

    def stamp(self, slot: int) -> None:
        if self.nodes is None:
            self.table[slot] = self.ns
        else:
            self.nodes.append(("stamp", int(slot)))

    def work(self, us: float) -> None:
        if self.nodes is None:
            self.ns += int(us * 1000)
        else:
            self.nodes.append(("work", us))

    def replay(self, nodes) -> None:
        self.ns += 50_000
        for what, x in nodes:
            getattr(self, what)(x)


def clock(card: Card, lines: list, **kw) -> dc.DenseClock:
    d = dc.DenseClock(cuda=False, stamp_fn=card.stamp, emit=lines.append, **kw)
    d.host = torch.zeros_like(d.table)                                    # the pinned copy: the replay's own, or the slot of the RUN ring
    card.table = d.table
    return d


def record(card: Card, d: dc.DenseClock, spans: dict) -> list:
    card.nodes = nodes = []
    d.arm()
    for i, kind in enumerate(KINDS):
        dc.dense_mark("in", i, kind)
        for name, us in spans[kind]:
            card.work(us)
            dc.dense_mark(name)
        card.work(3)
    d.disarm()
    card.nodes = None
    return nodes


def sample(card: Card, d: dc.DenseClock, nodes: list) -> bool:
    card.replay(nodes)
    d.host.copy_(d.table)
    return d.read_sample(True)


@pytest.fixture(autouse=True)
def nobody_armed():
    yield
    dc._ARMED = None


def said(line: str) -> dict:
    return gc.parse_clock_line(line, line.split(" ", 1)[0])


def test_a_round_of_eight_rows_is_read_as_before_when_the_wide_round_was_recorded_behind_it():
    alone, both = [], []
    card = Card()
    d = clock(card, alone)
    eight = record(card, d, EIGHT)
    assert sample(card, d, eight) and d.flush()
    card = Card()
    d = clock(card, both)
    eight = record(card, d, EIGHT)
    record(card, d, WIDE)                                                 # ... and is never run: its own mark has no stamp at all
    assert sample(card, d, eight), "the sample of the round that ran is thrown away"
    assert d.flush()
    assert both == alone and len(both) == 2
    kv = said(both[0])
    assert kv["samples"] == "1" and kv["invalid"] == "0" and kv["other"] == "0" and kv["gdn_block_us"] == "40.0/40.0" and kv["attn_block_us"] == "60.0/60.0"
    assert "gdn_block.core_us=11.0/11.0" in both[1] and "gdn_block.end_us=9.0/9.0" in both[1] and "gnorm" not in both[1]


@pytest.mark.parametrize("order", ["eight first", "wide first"])
def test_each_round_is_read_with_its_own_marks_whichever_was_recorded_last(order):
    lines: list = []
    card = Card()
    d = clock(card, lines)
    made = {}
    for name in (("eight", "wide") if order == "eight first" else ("wide", "eight")):
        made[name] = record(card, d, EIGHT if name == "eight" else WIDE)
    for name, block, core, own in (("wide", "120.0/120.0", "41.0/41.0", True), ("eight", "40.0/40.0", "11.0/11.0", False), ("wide", "120.0/120.0", "41.0/41.0", True)):
        assert sample(card, d, made[name]), name                          # (behind a wide round its extra stamps stand in the table, older than all of the narrow round's)
        del lines[:]
        assert d.flush()
        kv = said(lines[0])
        assert (kv["samples"], kv["invalid"], kv["gdn_block_us"]) == ("1", "0", block), name
        assert f"gdn_block.core_us={core}" in lines[1] and ("gdn_block.gnorm_us=7.0/7.0" in lines[1]) is own, name


def test_the_line_is_about_one_recording_and_counts_the_others_samples():
    lines: list = []
    card = Card()
    d = clock(card, lines)
    eight, wide = record(card, d, EIGHT), record(card, d, WIDE)
    for nodes in (wide, eight, eight, wide, eight):
        assert sample(card, d, nodes)
    d.flush()
    kv = said(lines[0])
    assert (kv["samples"], kv["other"], kv["invalid"]) == ("3", "2", "0")
    assert kv["gdn_block_us"] == "40.0/40.0" and kv["attn_block_us"] == "60.0/60.0" and kv["gdn_moe_us"] == "30.0/30.0"        # (no longest value of a wide round among them)
    assert "FORMHP-DENSECLOCK-FINE rank=0 samples=3 " in lines[1] and "gnorm" not in lines[1]
    assert sample(card, d, eight)                                         # the next line begins anew
    del lines[:]
    d.flush()
    assert said(lines[0])["samples"] == "1" and said(lines[0])["other"] == "0"


def test_a_mark_has_one_place_in_every_recording():
    card = Card()
    d = clock(card, [])
    eight, wide = record(card, d, EIGHT), record(card, d, WIDE)
    again = record(card, d, EIGHT)                                        # (the same width once more, as behind a change of the seats)
    places = lambda nodes: [x for what, x in nodes if what == "stamp"]  # noqa: E731
    assert places(eight) == places(again) == list(range(2 * 12 + 2 * 12)), "the first recording takes the places in its order"
    assert set(places(eight)) < set(places(wide)) and len(places(wide)) == len(set(places(wide))) == 2 * 13 + 2 * 12
    assert max(places(wide)) == 2 * 13 + 2 * 12 - 1                       # two marks more, two places more
    assert sample(card, d, again) and sample(card, d, wide)


def test_the_run_of_the_engine_reads_its_ring_the_same_way():
    """The path of the decode in operation: the engine replays the narrow graph, the table rides the RUN ring, run_sample reads it."""
    import test_formhp_graphclock_1026 as base

    lines, dense = [], []
    clk = gc.FormhpGraphClock(3, "cpu", every=1, per_line=2, rank=0, emit=lines.append)
    card = Card()
    clk.dense = clock(card, dense)
    n = clk.RUN_RING
    X, D = base._table(3)
    clk._run_ring = {"x": torch.zeros((n,) + tuple(clk.xchg_trace.shape), dtype=torch.int64), "d": torch.zeros((n,) + tuple(clk.door_trace.shape), dtype=torch.int64), "h": None,
                     "m": None, "t": torch.zeros((n,) + tuple(clk.dense.table.shape), dtype=torch.int64), "st": torch.full((n,), -1, dtype=torch.int64)}
    eight, _wide = record(card, clk.dense, EIGHT), record(card, clk.dense, WIDE)
    for er in range(2):
        card.replay(eight)
        slot = er % n
        clk._run_ring["x"][slot].copy_(X)
        clk._run_ring["d"][slot].copy_(D)
        clk._run_ring["t"][slot].copy_(clk.dense.table)
        clk._run_ring["st"][slot] = er
        clk.run_sample(er)
    clk.dense.flush()
    assert dense and said(dense[0])["samples"] == "2" and said(dense[0])["invalid"] == "0" and said(dense[0])["gdn_block_us"] == "40.0/40.0", dense
