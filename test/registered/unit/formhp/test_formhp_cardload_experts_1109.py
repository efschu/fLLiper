# SPDX-License-Identifier: Apache-2.0
"""v100cardload-1109 (F3): FORMHP-CARDLOAD carries the distinct experts per decode round of every card. CPU only.

Pinned:
  * ``experts_stats``: median = ``sorted[n // 2]``, p90 = nearest rank, empty = None;
  * the line format: the old fields are byte for byte what they were (a load without experts prints the old line), the new fields are the LAST
    ones (before the legend), the host's pair first, then peer1, peer2, peer3, peer4 in card order; the old parsers' regexes still match;
  * the recorder counts per partner tier (the V100 seats' codes 4 / 5 included) per sampled round, each card keeps ITS OWN tier's count (a
    swapped rank is red), a round is the mean over the layers, the interval is closed by the clock event;
  * the live host clock writes the experts of every card on its CARDLOAD host line, from the recorder's counts, and nothing without a recorder.
"""

from __future__ import annotations

import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_cardload as cl
from flliper.srt import formhp_graphclock as gc
from flliper.srt import formhp_tier_cost as tc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# the regex a terminal display reads the line with, and the generic key=value reader of the offline joiner
_RX_TUI = re.compile(r"FORMHP-CARDLOAD card=(\w+) .*? busy_pct=(\d+) spin_pct=(\d+)")


def _kv(line):
    return dict(re.findall(r"(\w+)=(\S+)", line.split(" (", 1)[0]))


_GC = {"span_ms": 24.0, "dense_ms": 9.6, "host_tier_ms": 2.7, "add_ms": 2.0, "peer_wait_ms": 4.0, "door_wait_ms": 5.0}
_V100_CLASSES = {1: "3080", 2: "3080", 4: "v100_x16", 5: "v100_x4"}


# ------------------------------------------------------------------------------------------------------------------------ stats
def test_experts_stats_median_and_p90():
    assert cl.experts_stats([]) is None
    assert cl.experts_stats([float("nan")]) is None
    assert cl.experts_stats([7.0]) == (7.0, 7.0)
    assert cl.experts_stats([4.0, 2.0]) == (4.0, 4.0)                       # median = upper middle, p90 = nearest rank
    assert cl.experts_stats(list(range(1, 11))) == (6.0, 9.0)               # 10 values: sorted[5], ceil(9) -> 9th
    assert cl.experts_stats([1, 2, 3, 4, 5, 6, 7, 8, 9, 100]) == (6.0, 9.0)  # the tail does not drag the p90 of 10 values


# ------------------------------------------------------------------------------------------------------------------------ format
def test_host_load_without_experts_is_the_old_line():
    old = cl.format_line("host", 0, cl.host_load(_GC, 37.0), legend=False)
    assert "experts_per_round" not in old and "experts_p90" not in old
    assert cl.format_line("host", 0, cl.host_load(_GC, 37.0, None, None), legend=False) == old
    assert cl.format_line("host", 0, cl.host_load(_GC, 37.0, None, {}), legend=False) == old


def test_new_fields_are_last_and_old_fields_unchanged():
    old = cl.format_line("host", 0, cl.host_load(_GC, 37.0, {"draft": 6.2}))
    ex = {"peer4": (3.5, 6.0), "host": (12.0, 15.0), "peer1": (20.5, 24.0), "peer3": (9.0, 11.0), "peer2": (21.0, 25.0)}
    new = cl.format_line("host", 0, cl.host_load(_GC, 37.0, {"draft": 6.2}, ex))
    old_body, old_legend = old.split(" (", 1)
    new_body, new_legend = new.split(" (", 1)
    assert old_legend == new_legend
    assert new_body.startswith(old_body + " "), (old_body, new_body)         # every old field, same order, same number format, same place
    tail = new_body[len(old_body):].split()
    assert tail == ["experts_per_round=12.0", "experts_p90=15.0",
                    "peer1_experts_per_round=20.5", "peer1_experts_p90=24.0", "peer2_experts_per_round=21.0", "peer2_experts_p90=25.0",
                    "peer3_experts_per_round=9.0", "peer3_experts_p90=11.0", "peer4_experts_per_round=3.5", "peer4_experts_p90=6.0"], tail
    m = _RX_TUI.search(new)
    assert m and m.group(1) == "host" and m.group(2) == _kv(old)["busy_pct"] and m.group(3) == _kv(old)["spin_pct"]


def test_a_card_without_a_count_prints_no_field():
    out = cl.host_load(_GC, 37.0, None, {"peer3": (9.0, 11.0)})
    line = cl.format_line("host", 0, out, legend=False)
    kv = _kv(line)
    assert "experts_per_round" not in kv and kv["peer3_experts_per_round"] == "9.0"
    assert list(kv)[-2:] == ["peer3_experts_per_round", "peer3_experts_p90"]


def test_peer_load_takes_its_own_pair():
    pg = {"wall_ms": 20.0, "compute_layer_us": 70.0, "copy_us": 4.0, "put_us": 9.0, "wait_layer_us": 270.0, "rows": 8}
    old = cl.format_line("peer1", 1, cl.peer_load(pg, 37.0, 48), legend=False)
    new = cl.format_line("peer1", 1, cl.peer_load(pg, 37.0, 48, (21.0, 25.0)), legend=False)
    assert new == old + " experts_per_round=21.0 experts_p90=25.0"
    assert _kv(new)["rows"] == "8"


# ------------------------------------------------------------------------------------------------------------------------ recorder
def _recorder(layers=3, classes=None, every=1):
    return tc.TierCostRecorder("f3", layers=layers, top_k=2, max_decode_rows=8, every=every, path=None, boot="t", model="m",
                               peer_classes=classes, emit=lambda s: None)


def _round(rec, per_layer):
    """One decode round: ``per_layer[l]`` = {tier: distinct experts} -> a row / tier_row pair per layer (one slot per expert, count 1)."""
    rows, tiers = [], []
    for want in per_layer:
        t_row, r_row = [], []
        for tier, n in want.items():
            t_row += [tier] * n
            r_row += [1] * n
        t_row.append(3)    # one idle cpu slot so every row has the same width
        r_row.append(0)
        tiers.append(t_row)
        rows.append(r_row)
    w = max(len(r) for r in rows)
    pad = lambda x, v: x + [v] * (w - len(x))  # noqa: E731
    rec.on_rows(np.array([pad(r, 0) for r in rows], dtype=np.float64), np.array([pad(t, 3) for t in tiers]))


def test_recorder_counts_every_cards_experts_per_round_with_the_v100_seats():
    rec = _recorder(classes=_V100_CLASSES)
    assert rec.card_experts_rounds() == {}
    _round(rec, [{0: 1, 1: 2, 2: 1, 4: 3, 5: 0}, {0: 2, 1: 2, 2: 2, 4: 3, 5: 1}, {0: 3, 1: 2, 2: 3, 4: 3, 5: 2}])   # host 6/3 = 2, peer1 6/3 = 2 ...
    _round(rec, [{0: 0, 1: 1, 2: 0, 4: 0, 5: 3}] * 3)
    got = rec.card_experts_rounds()
    assert got["host"] == [2.0, 0.0]
    assert got["peer1"] == [2.0, 1.0]
    assert got["peer2"] == [2.0, 0.0]
    assert got["peer3"] == [3.0, 0.0], "peer3 = tier 4: its own count, not tier 5's"
    assert got["peer4"] == [1.0, 3.0], "peer4 = tier 5"
    assert set(got) == {"host", "peer1", "peer2", "peer3", "peer4"}


def test_recorder_without_classes_keeps_the_two_partners_only():
    rec = _recorder(classes=None)
    _round(rec, [{0: 1, 1: 2, 2: 1}] * 3)
    assert set(rec.card_experts_rounds()) == {"host", "peer1", "peer2"}


def test_recorder_round_is_the_layer_mean_and_unsampled_rounds_are_skipped():
    rec = _recorder(classes=_V100_CLASSES, every=2)             # sampled rounds 0, 2, ...
    _round(rec, [{0: 1, 1: 4, 2: 0, 4: 2, 5: 0}, {0: 1, 1: 0, 2: 0, 4: 2, 5: 0}, {0: 1, 1: 0, 2: 0, 4: 5, 5: 0}])   # sampled
    _round(rec, [{0: 9, 1: 9, 2: 9, 4: 9, 5: 9}] * 3)                                                              # not sampled
    _round(rec, [{0: 1, 1: 1, 2: 0, 4: 0, 5: 0}] * 3)                                                              # sampled
    got = rec.card_experts_rounds()
    assert got["peer1"] == [pytest.approx(4 / 3), 1.0]
    assert got["peer3"] == [3.0, 0.0]
    assert len(got["host"]) == 2


def test_recorder_interval_is_closed_by_the_clock_event(tmp_path):
    rec = tc.TierCostRecorder("f3b", layers=3, top_k=2, max_decode_rows=8, every=1, path=str(tmp_path / "tc.json"), boot="t", model="m",
                              peer_classes=_V100_CLASSES, emit=lambda s: None)
    _round(rec, [{0: 1, 1: 1, 2: 1, 4: 1, 5: 1}] * 3)
    assert rec.card_experts_rounds()["peer4"] == [1.0]
    rec.on_clock([], [], [])
    assert rec.card_experts_rounds() == {}, "the closed interval's counts ran over into the next line"
    _round(rec, [{0: 1, 1: 1, 2: 1, 4: 2, 5: 2}] * 3)
    assert rec.card_experts_rounds()["peer4"] == [2.0]


def test_aborted_round_does_not_leak_into_the_next():
    rec = _recorder(classes=_V100_CLASSES)
    rec.on_row(0, [1, 1, 1, 0], [4, 4, 5, 3])     # layer 0 of a round that never reaches its last layer (e.g. a prefill window followed)
    _round(rec, [{0: 0, 1: 0, 2: 0, 4: 1, 5: 0}] * 3)
    assert rec.card_experts_rounds()["peer3"] == [1.0]


# ------------------------------------------------------------------------------------------------------------------------ live line
class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _gc_table(layers):
    X = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    D = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    t = 10_000_000
    for l in range(layers):
        if l:
            t += 200_000
        x0, x1 = t, t + 4_000
        d0, d1 = x1 + 1_000, x1 + 4_000
        x2 = d1 + 58_000
        x3 = max(x2, x1 + 120_000)
        x4 = x3 + 40_000
        d2 = x4 + 1_000
        d3 = max(d2, d1 + 170_000)
        d4 = d3 + 5_000
        X[l, :5] = torch.tensor([x0, x1, x2, x3, x4])
        D[l, :5] = torch.tensor([d0, d1, d2, d3, d4])
        t = d4
    return X, D


def _run_clock(monkeypatch, rec):
    monkeypatch.setattr(gc, "_cardload_on", lambda: True)
    tc.disarm()
    if rec is not None:
        tc.arm(rec)
    lines = []
    clk = gc.FormhpGraphClock(4, "cpu", every=1, per_line=2, rank=0, emit=lines.append)
    clk.cardload_emit = lines.append
    t = _Clock()
    clk._period = cl.PeriodMeter(clock=t)
    X, D = _gc_table(4)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    return clk, t, lines


def _replays(clk, t, n=2):
    for _ in range(n):
        t.t += 0.037
        clk.before_replay()
        clk.after_replay()


def test_live_host_line_carries_every_cards_experts(monkeypatch, tmp_path):
    rec = tc.TierCostRecorder("f3c", layers=4, top_k=2, max_decode_rows=8, every=1, path=str(tmp_path / "tc.json"), boot="t", model="m",
                              peer_classes=_V100_CLASSES, emit=lambda s: None)
    try:
        clk, t, lines = _run_clock(monkeypatch, rec)
        # four sampled rounds of 4 layers: host 1 / 2 / 3 / 4 per layer, peer3 (tier 4) 5 per layer, peer4 (tier 5) 1 per layer
        for h in (1, 2, 3, 4):
            _round(rec, [{0: h, 1: 2, 2: 2, 4: 5, 5: 1}] * 4)
        _replays(clk, t)
        cards = [l for l in lines if l.startswith("FORMHP-CARDLOAD")]
        assert len(cards) == 1, lines
        kv = _kv(cards[0])
        assert kv["card"] == "host"
        assert (kv["experts_per_round"], kv["experts_p90"]) == ("3.0", "4.0")        # median sorted[2] of 1..4, p90 nearest rank
        assert (kv["peer1_experts_per_round"], kv["peer1_experts_p90"]) == ("2.0", "2.0")
        assert (kv["peer3_experts_per_round"], kv["peer3_experts_p90"]) == ("5.0", "5.0")
        assert (kv["peer4_experts_per_round"], kv["peer4_experts_p90"]) == ("1.0", "1.0")
        keys = list(kv)
        assert keys.index("period_ms") < keys.index("busy_pct") < keys.index("experts_per_round")
        assert keys[-10:] == ["experts_per_round", "experts_p90", "peer1_experts_per_round", "peer1_experts_p90",
                              "peer2_experts_per_round", "peer2_experts_p90", "peer3_experts_per_round", "peer3_experts_p90",
                              "peer4_experts_per_round", "peer4_experts_p90"], keys
        assert _RX_TUI.search(cards[0]).group(1) == "host"
        # the next line is a fresh interval
        for h in (6, 6):
            _round(rec, [{0: h, 1: 1, 2: 1, 4: 1, 5: 1}] * 4)
        _replays(clk, t)
        kv2 = _kv([l for l in lines if l.startswith("FORMHP-CARDLOAD")][1])
        assert kv2["experts_per_round"] == "6.0" and kv2["peer3_experts_per_round"] == "1.0"
    finally:
        tc.disarm()


def test_live_host_line_has_no_experts_without_a_recorder(monkeypatch):
    try:
        clk, t, lines = _run_clock(monkeypatch, None)
        _replays(clk, t)
        cards = [l for l in lines if l.startswith("FORMHP-CARDLOAD")]
        assert len(cards) == 1 and "experts_per_round" not in cards[0] and "experts_p90" not in cards[0], cards
    finally:
        tc.disarm()
