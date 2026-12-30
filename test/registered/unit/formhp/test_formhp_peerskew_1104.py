# SPDX-License-Identifier: Apache-2.0
"""formhp-peerskew-1104: FORMHP-PEERSKEW (the two 3080 partners per layer against each other). CPU only.

Pinned:
  * ``legs_from_trace`` keeps the LAYER of every seat leg (``seat_layers``) and drops a layer whose seat was skipped -- both skip
    shapes: the unstamped word AND the real tier-skip (f1 = 0 with the word stamped, review M5);
  * the host accumulator: per layer the two partners' arrivals (med/p90), |seat1-seat0|, gapdyn_mean_ms = 1/2 SUM mean|a-b| (the
    upper bound of a per-round balancing) and gapsum_med_ms (the STATIC redistribution gain, alternating partners cancel here --
    separate pinned test), a layer with no stamp renders ``n``, and ``line`` empties the window;
  * the peer accumulator: its OWN per-layer compute med/p90, the line cadence, and the per-round sum of the medians;
  * the TierCostRecorder keeps the per-peer expert SPLIT (peer1 / peer2) the planner's peer fit collapses into max(), and the
    split is FRESH after on_clock closed the interval (review M6);
  * the wiring: the host FormhpGraphClock emits a FORMHP-PEERSKEW rank=0 line next to its GRAPHCLOCK line (default ON) and none with
    the switch off; a PeerGraphClock carries a LayerVec (and none with the switch off) whose line the after() path would feed.
"""

from __future__ import annotations

import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

from flliper.srt import formhp_graphclock as gc
from flliper.srt import formhp_peer_graph as pg
from flliper.srt import formhp_peerskew as ps
from flliper.srt import formhp_tier_cost as tc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _kv(line: str) -> dict:
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


# --------------------------------------------------------------------------------------------------------------- legs alignment
def test_legs_from_trace_keeps_the_layer_and_drops_a_skipped_seat():
    L = 3
    X = torch.zeros((L, gc.TRACE_STRIDE), dtype=torch.int64)
    for l in range(L):
        base = 1_000 + l * 10_000
        X[l, gc.STORE_ENTER] = base
        X[l, gc.REQ_STORED] = base + 1_000
        X[l, gc.WAIT_ENTER] = base + 2_000
        X[l, gc.WAIT_OK] = base + 8_000
        X[l, gc.COPY_END] = base + 9_000
        X[l, gc.SEAT_SEEN[0]] = base + 5_000
        X[l, gc.SEAT_SEEN[1]] = base + 7_000
        X[l, gc.SEATS_STAMPED] = 1
    X[1, gc.SEATS_STAMPED] = 0  # a skipped seat: the wait kernel did not stamp layer 1
    X[2, gc.SEAT_SEEN[1]] = 0    # review M5 killer: the word STAYS stamped (1) but seat 1 never answered (a tier-skip layer
    # with no entries on that partner -- the real shape of formhp_peerrtt_1026); seat_layers must drop the layer too, or every
    # following layer shifts by one and the two partners' vectors misalign
    legs = gc.legs_from_trace(X, L)
    assert legs["seat_layers"] == [0], legs["seat_layers"]      # layers 1 (unstamped word) and 2 (f1 = 0) both excluded
    assert legs["seat0"] == [4.0] and legs["seat1"] == [6.0], (legs["seat0"], legs["seat1"])


# ---------------------------------------------------------------------------------------------------------------- LayerSkew
def test_layer_skew_gapsum_and_missing_layer_and_window_reset():
    sk = ps.LayerSkew(2, rank=0, every_lines=1)
    sk.feed([{"legs": {"seat_layers": [0, 1], "seat0": [50.0, 60.0], "seat1": [150.0, 260.0]}}], ([3.0, 4.0], [6.0, 8.0]))
    kv = _kv(sk.line())
    assert kv["seat0_med_us"] == "50.0,60.0" and kv["seat1_med_us"] == "150.0,260.0"
    assert kv["absgap_med_us"] == "100.0,200.0", kv["absgap_med_us"]
    # gapsum = (150-100) + (260-160) = 150 us = 0.150 ms  (max - mittel per layer, summed)
    assert kv["gapsum_med_ms"] == "0.150", kv["gapsum_med_ms"]
    assert kv["count1_med"] == "3.00,4.00" and kv["count2_med"] == "6.00,8.00"
    # line() emptied the window: only layer 1 stamped now -> layer 0 renders n, gapsum drops to layer 1 alone
    sk.feed([{"legs": {"seat_layers": [1], "seat0": [10.0], "seat1": [30.0]}}], ([float("nan"), 0.5], [float("nan"), 2.0]))
    kv2 = _kv(sk.line())
    assert kv2["seat0_med_us"] == "n,10.0", kv2["seat0_med_us"]
    assert kv2["gapsum_med_ms"] == "0.010", kv2["gapsum_med_ms"]  # max(10,30)-20 = 10 us on layer 1 only
    assert kv2["count2_med"] == "n,2.00", kv2["count2_med"]


def test_layer_skew_empty_window_returns_none():
    sk = ps.LayerSkew(2, rank=0, every_lines=1)
    assert sk.line() is None  # nothing stamped -> no line, but no crash


def test_alternating_partners_cancel_in_gapsum_never_in_gapdyn():
    # review 1105 FIX 1: one layer, the partners swap who is later every round -> the per-layer MEDIANS are equal (a static
    # redistribution wins nothing: gapsum_med = 0) although every round the host waits 50 us -- gapdyn_mean = 1/2 x mean|a-b|
    # x 1 layer = 50 us = 0.050 ms sees it. gapsum may never be read as the upper bound; gapdyn is the bound.
    sk = ps.LayerSkew(1, rank=0, every_lines=1)
    sk.feed([{"legs": {"seat_layers": [0], "seat0": [100.0], "seat1": [200.0]}}], None)
    sk.feed([{"legs": {"seat_layers": [0], "seat0": [200.0], "seat1": [100.0]}}], None)
    kv = _kv(sk.line())
    assert kv["gapsum_med_ms"] == "0.000", kv["gapsum_med_ms"]
    assert kv["gapdyn_mean_ms"] == "0.050", kv["gapdyn_mean_ms"]
    assert kv["gapdyn_p90_ms"] == "0.050", kv["gapdyn_p90_ms"]  # 2 samples, p90 nearest-rank = the larger |a-b| = 100 -> 0.050


# ----------------------------------------------------------------------------------------------------------------- LayerVec
def test_layer_vec_cadence_and_sum():
    lv = ps.LayerVec(2, rank=1, seat=0, every_lines=2)
    lv.feed([{"compute": [40.0, 90.0]}, {"compute": [42.0, 88.0]}], "compute")
    assert lv.note_line() is None  # every_lines=2, only one line fed -> keep collecting
    lv.feed([{"compute": [41.0, 89.0]}], "compute")
    kv = _kv(lv.note_line())
    assert kv["compute_med_us"] == "41.0,89.0", kv["compute_med_us"]  # sorted len//2 median: [40,41,42]->41, [88,89,90]->89
    assert kv["compute_sum_med_ms"] == "0.130", kv["compute_sum_med_ms"]  # (41+89) us = 130 us


# --------------------------------------------------------------------------------------------- recorder per-peer expert split
def test_recorder_splits_peer1_peer2_experts_per_layer():
    rec = tc.TierCostRecorder("skew-test", layers=2, top_k=1, max_decode_rows=4, every=1, path=None, boot="t", model="m")
    # TIER_HOST=0, TIER_PEER1=1, TIER_PEER2=2, TIER_CPU=3. row = per-slot count (nonzero = touched), tier_row = tier per slot.
    rec.on_row(0, [1, 1, 0, 0], [0, 1, 2, 3])  # touched: host 1, peer1 1, peer2 0 (2 rows at top_k 1)
    rec.on_row(1, [1, 1, 1, 0], [1, 1, 2, 3])  # touched: peer1 2, peer2 1
    p1, p2 = rec.peer_experts_per_layer()
    assert p1 == [1.0, 2.0], p1
    assert p2 == [0.0, 1.0], p2
    rec._reset()
    assert rec.peer_experts_per_layer() is None  # reset -> no sampled round yet


def test_recorder_split_is_fresh_after_the_clock_interval(tmp_path):
    # review M6 killer: on_clock closes the interval with _reset -- if _dp1/_dp2 were NOT zeroed there, the next interval's
    # counts would silently accumulate the old ones (a stale, too-high peer split published as count<i>_med)
    rec = tc.TierCostRecorder("skew-m6", layers=1, top_k=1, max_decode_rows=4, every=1,
                              path=str(tmp_path / "tiercost.json"), boot="t", model="m")
    rec.on_row(0, [1, 1, 1, 0], [1, 1, 2, 3])              # interval 1: peer1 2, peer2 1
    assert rec.peer_experts_per_layer() == ([2.0], [1.0])
    rec.on_clock([[1_000_000.0]], [[1_000_000.0]], [1_000_000.0])   # folds + _reset()
    rec.on_row(0, [1, 0, 0, 0], [1, 1, 2, 3])              # interval 2: slot0 only, tier peer1 -> peer1 1, peer2 0
    assert rec.peer_experts_per_layer() == ([1.0], [0.0]), "the split ran over from the closed interval (M6)"


# ----------------------------------------------------------------------------------------------------------- host wiring
def _seat_table(layers):
    """A stamp table where every layer waited on BOTH seats, seat1 later than seat0 by 100/200/300 us (layers 0/1/2)."""
    X = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    D = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    gaps = [100_000, 200_000, 300_000]
    for l in range(layers):
        x0 = 10_000 + l * 1_000_000
        x1 = x0 + 4_000
        d0 = x1 + 1_000
        d1 = d0 + 3_000
        x2 = d1 + 50_000
        x3 = x2 + 500_000          # WAIT_OK (peer bound): 500 us after the host tier
        x4 = x3 + 6_000
        d2 = x4 + 2_000
        d3 = d2 + 100_000
        d4 = d3 + 5_000
        f0 = x1 + 40_000           # seat0 partial seen 40 us after the request store
        f1 = f0 + gaps[l % 3]      # seat1 later -> absgap = 100/200/300 us (max - mittel = half)
        X[l, :5] = torch.tensor([x0, x1, x2, x3, x4])
        X[l, gc.SEAT_SEEN[0]] = f0
        X[l, gc.SEAT_SEEN[1]] = f1
        X[l, gc.SEATS_STAMPED] = 1
        D[l, :5] = torch.tensor([d0, d1, d2, d3, d4])
    return X, D


def test_host_clock_writes_a_peerskew_line_default_on():
    lines, skew_lines = [], []
    clk = gc.FormhpGraphClock(3, "cpu", every=1, per_line=1, rank=0, emit=lines.append)
    assert clk._skew is not None  # default ON
    clk._skew.every_lines = 1
    clk.skew_emit = skew_lines.append
    X, D = _seat_table(3)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    clk.before_replay()
    clk.after_replay()
    assert len(lines) == 1, lines                      # the GRAPHCLOCK line still writes unchanged
    assert len(skew_lines) == 1, skew_lines
    kv = _kv(skew_lines[0])
    assert kv["rank"] == "0" and kv["layers"] == "3"
    assert kv["seat0_med_us"] == "40.0,40.0,40.0", kv["seat0_med_us"]
    assert kv["absgap_med_us"] == "100.0,200.0,300.0", kv["absgap_med_us"]
    # gapsum = (50 + 100 + 150) us = 300 us = 0.300 ms
    assert kv["gapsum_med_ms"] == "0.300", kv["gapsum_med_ms"]


def test_host_clock_no_peerskew_line_when_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEERSKEW", "0")
    skew_lines = []
    clk = gc.FormhpGraphClock(3, "cpu", every=1, per_line=1, rank=0, emit=lambda _s: None)
    assert clk._skew is None
    clk.skew_emit = skew_lines.append
    X, D = _seat_table(3)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    clk.before_replay()
    clk.after_replay()
    assert skew_lines == []  # switch off -> no accumulator, no line


def test_host_clock_counts_follow_the_active_recorder():
    lines, skew_lines = [], []
    rec = tc.TierCostRecorder("skew-wire", layers=3, top_k=1, max_decode_rows=4, every=1, path=None, boot="t", model="m")
    rec.on_row(0, [1, 1, 0, 0], [0, 1, 2, 3])  # layer0: peer1 1, peer2 0
    rec.on_row(1, [1, 1, 1, 0], [1, 1, 2, 3])  # layer1: peer1 2, peer2 1
    rec.on_row(2, [1, 1, 1, 0], [1, 2, 2, 3])  # layer2: peer1 1, peer2 2
    tc.arm(rec)
    try:
        clk = gc.FormhpGraphClock(3, "cpu", every=1, per_line=1, rank=0, emit=lines.append)
        clk._skew.every_lines = 1
        clk.skew_emit = skew_lines.append
        X, D = _seat_table(3)
        clk.xchg_trace.copy_(X)
        clk.door_trace.copy_(D)
        clk.before_replay()
        clk.after_replay()
        kv = _kv(skew_lines[0])
        assert kv["count1_med"] == "1.00,2.00,1.00", kv["count1_med"]
        assert kv["count2_med"] == "0.00,1.00,2.00", kv["count2_med"]
    finally:
        tc.disarm()


# ----------------------------------------------------------------------------------------------------------- peer wiring
def test_peer_clock_carries_a_layer_vec_and_its_line():
    skew_lines = []
    clk = pg.PeerGraphClock(3, "cpu", rank=1, seat=0, every=1, per_line=1)
    assert clk._skewvec is not None and clk._skewvec.rank == 1 and clk._skewvec.seat == 0
    clk._skewvec.every_lines = 1
    clk.skew_emit = skew_lines.append
    # exactly what after() does once a PEERGRAPH line's samples are read (recs with layer-aligned compute):
    clk._skewvec.feed([{"compute": [30.0, 40.0, 50.0]}], "compute")
    clk._skewvec.note_line()
    assert len(skew_lines) == 1, skew_lines
    kv = _kv(skew_lines[0])
    assert kv["rank"] == "1" and kv["seat"] == "0"
    assert kv["compute_med_us"] == "30.0,40.0,50.0", kv["compute_med_us"]
    assert kv["compute_sum_med_ms"] == "0.120", kv["compute_sum_med_ms"]  # (30+40+50) us


def test_peer_clock_no_layer_vec_when_switch_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEERSKEW", "0")
    clk = pg.PeerGraphClock(3, "cpu", rank=2, seat=1, every=1, per_line=1)
    assert clk._skewvec is None
