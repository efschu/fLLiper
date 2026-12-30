# SPDX-License-Identifier: Apache-2.0
"""formhp-decodeutil-1026: FORMHP-CARDLOAD (load of every card per decode-window phase) and the DECODE-HOST-SPLIT feed of the DFLASH
decode round. CPU only.

Pinned:
  * the window period: median of consecutive launch intervals, a pause (> PAUSE_FACTOR x running median) is dropped, never priced;
  * host / peer load: busy + spin + outside = 100 % of the period, the unnamed rest of the host span is ``edge`` (busy), the unnamed rest
    of the peer replay is spin; no period = no line;
  * the offline join of a real formb21 log excerpt (GRAPHCLOCK + PEERGRAPH + DECODE-HOST-PERIOD): host, both peers and the BAR1 flight per
    layer (host-seen round trip - the slower peer's turn), an all-zero DECODE-HOST-SPLIT is "not instrumented", not a measurement;
  * the live clocks write a CARDLOAD line next to their GRAPHCLOCK / PEERGRAPH line (default ON) and none with the switch off;
  * ``DflashRoundSplit`` adds draft / vprep / launch / accept / dext / verify into the H58 counters with verify = vprep..accept and the
    PLE stage (fed by its own site) not counted twice; the DFLASH decode round calls every feed once, in round order.
"""

from __future__ import annotations

import inspect
import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_cardload as cl
from flliper.srt import formhp_graphclock as gc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_period_meter_median_and_pause_drop():
    clk = _Clock()
    pm = cl.PeriodMeter(clock=clk)
    for dt in (0.035, 0.037, 0.036, 0.040, 0.034):
        clk.t += dt
        pm.note()
    pm.note(clk.t + 2.0)  # a 2 s gap: the decode stream paused (> PAUSE_FACTOR x median)
    assert pm.pauses == 1
    clk.t += 2.0 + 0.038
    pm.note()
    # the first note opens the stream, the pause is dropped, the interval after it counts
    assert pm.take() == pytest.approx(37.0, abs=0.6)
    assert pm.take() is None  # a new window starts empty


def test_period_meter_first_interval_limit_without_history():
    clk = _Clock()
    pm = cl.PeriodMeter(clock=clk, first_pause_s=1.0)
    pm.note()
    clk.t += 5.0
    pm.note()
    assert pm.pauses == 1 and pm.take() is None


def test_host_load_partitions_the_period():
    g = {"span_ms": 22.0, "dense_ms": 9.6, "host_tier_ms": 2.8, "add_ms": 1.9, "peer_wait_ms": 4.3, "door_wait_ms": 3.0,
         "peer_rtt_layer_us": 120.0, "cpu_rtt_layer_us": 170.0}
    ld = cl.host_load(g, 37.0, {"draft": 6.0, "vprep": 1.0, "launch": 0.5, "accept": 3.0, "dext": 0.8, "other": 2.0})
    assert ld["edge_ms"] == pytest.approx(0.4)
    assert ld["outside_ms"] == pytest.approx(15.0)
    assert ld["busy_pct"] + ld["spin_pct"] + ld["outside_pct"] == pytest.approx(100.0)
    assert ld["busy_pct"] == pytest.approx(100.0 * (9.6 + 2.8 + 1.9 + 0.4) / 37.0)
    assert ld["draft_ms"] == 6.0 and ld["launch_host_ms"] == 0.5 and ld["other_ms"] == 2.0
    assert cl.host_load(g, None) is None and cl.host_load(g, 0.0) is None
    # a period shorter than the span (sampling skew) never yields a negative outside
    assert cl.host_load(g, 10.0)["outside_ms"] == 0.0


def test_peer_load_partitions_the_period_and_unnamed_resident_time_is_spin():
    p = {"wall_ms": 20.5, "compute_layer_us": 85.0, "copy_us": 4.0, "put_us": 11.0, "wait_layer_us": 270.0, "rows": 8}
    ld = cl.peer_load(p, 37.0, 48)
    assert ld["compute_ms"] == pytest.approx(85.0 * 48 / 1e3)
    assert ld["xfer_ms"] == pytest.approx(15.0 * 48 / 1e3)
    assert ld["spin_ms"] == pytest.approx(20.5 - ld["compute_ms"] - ld["xfer_ms"])
    assert ld["outside_ms"] == pytest.approx(16.5)
    assert ld["busy_pct"] + ld["spin_pct"] + ld["outside_pct"] == pytest.approx(100.0)
    assert cl.peer_load(p, None, 48) is None and cl.peer_load(p, 37.0, 0) is None


def test_format_line_names_card_rank_and_terms():
    line = cl.format_line("peer1", 1, {"period_ms": 37.04, "busy_pct": 11.4, "compute_ms": 4.0, "compute_layer_us": 85.25})
    assert line.startswith("FORMHP-CARDLOAD card=peer1 rank=1 period_ms=37.04 busy_pct=11 compute_ms=4.00 compute_layer_us=85.2")
    assert "(per decode window" in line
    assert "(per decode" not in cl.format_line("host", 0, {"period_ms": 1.0}, legend=False)


# a real formb21 excerpt (boot ..._1026_120605), legends cut
_LOG = """\
[2026-10-26 12:12:22 TP0] DECODE-HOST-PERIOD rank=0 n=64 last_round=1 wall_ms=39.3/79.6 host_ms=39.3/79.6 result_wait_ms=0.0/0.1
[2026-10-26 12:12:22 TP0] DECODE-HOST-SPLIT rank=0 n=64 last_round=1 wall_ms=39.3/79.6 sync_ms=0.1/0.1 recv_ms=0.1/0.1 sched_ms=0.7/1.8 draft_ms=0.0/0.0 verify_ms=0.0/0.0 vprep_ms=0.0/0.0 launch_ms=0.0/0.0 accept_ms=0.0/0.0 dext_ms=0.0/0.0 result_ms=0.3/3.6 other_ms=38.0/80.0 (med/max)
[2026-10-26 12:12:24 TP1] FORMHP-PEERGRAPH rank=1 seat=0 rounds=896 replays=896 eager_rounds=16 samples=8 invalid=0 rows=8 wall_ms=20.52/27.01 span_ms=20.44/26.96 turn_layer_us=90.1/166.9 compute_layer_us=73.7/149.5 put_us=9.2/34.8 copy_us=4.1/8.2 host_turn_us=275.5/1380.4 wait_layer_us=275.5/1380.4 arm_us=369.5/796.4
[2026-10-26 12:12:24 TP2] FORMHP-PEERGRAPH rank=2 seat=1 rounds=896 replays=896 eager_rounds=16 samples=8 invalid=0 rows=8 wall_ms=20.52/27.01 span_ms=20.44/26.96 turn_layer_us=86.0/166.9 compute_layer_us=73.7/149.5 put_us=9.2/34.8 copy_us=4.1/8.2 host_turn_us=275.5/1380.4 wait_layer_us=275.5/1380.4 arm_us=369.5/796.4
[2026-10-26 12:12:24 TP0] FORMHP-GRAPHCLOCK rank=0 samples=8 every=16 invalid=0 span_ms=23.99/26.69 moe_span_ms=23.2/25.9 outside_ms=0.78/0.81 dense_ms=9.57/9.60 put_ms=0.20/0.38 door_store_ms=0.13/0.28 host_tier_ms=2.73/3.05 peer_wait_ms=4.06/5.32 door_wait_ms=5.05/5.83 add_ms=2.01/2.06 peer_rtt_ms=5.8/7.0 cpu_rtt_ms=12.91/15.0 peer_rtt_layer_us=120.2/3462.5 cpu_rtt_layer_us=179.0/3323.7 door_binds=48.0/48 (med/max ...)
"""


def test_offline_join_of_a_real_log_excerpt():
    out = cl.analyze_lines(_LOG.splitlines(True), layers=48)
    assert len(out) == 4, out
    host, p1, p2, flight = out
    kv = dict(re.findall(r"(\w+)=(\S+)", host))
    assert kv["card"] == "host" and kv["period_ms"] == "39.30" and kv["dense_ms"] == "9.57" and kv["outside_ms"] == "15.31"
    assert "draft_ms" not in kv  # the all-zero split of the uninstrumented DFLASH path is no measurement
    assert int(kv["busy_pct"]) + int(kv["spin_pct"]) + int(kv["outside_pct"]) in (99, 100, 101)
    assert "card=peer1 rank=1" in p1 and "card=peer2 rank=2" in p2
    kv1 = dict(re.findall(r"(\w+)=(\S+)", p1))
    assert kv1["compute_ms"] == "3.54" and kv1["xfer_layer_us"] == "13.3"
    # flight per layer = the host-seen round trip - the SLOWER peer's turn
    assert "peer_rtt_layer_us=120.2 peer_turn_layer_us=90.1 flight_layer_us=30.1" in flight


def test_offline_join_takes_a_fed_split():
    fed = _LOG.replace("draft_ms=0.0/0.0", "draft_ms=6.2/9.0").replace("accept_ms=0.0/0.0", "accept_ms=3.1/4.0")
    host = cl.analyze_lines(fed.splitlines(True))[0]
    assert "draft_ms=6.20" in host and "accept_ms=3.10" in host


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


def test_live_host_clock_writes_a_cardload_line(monkeypatch):
    monkeypatch.setattr(gc, "_cardload_on", lambda: True)
    lines = []
    clk = gc.FormhpGraphClock(4, "cpu", every=1, per_line=2, rank=0, emit=lines.append)
    clk.cardload_emit = lines.append
    t = _Clock()
    clk._period = cl.PeriodMeter(clock=t)
    X, D = _gc_table(4)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    for _ in range(2):
        t.t += 0.037
        clk.before_replay()
        clk.after_replay()
    assert len(lines) == 2, lines
    assert lines[0].startswith("FORMHP-GRAPHCLOCK") and lines[1].startswith("FORMHP-CARDLOAD card=host rank=0 period_ms=37.00")


def test_live_host_clock_writes_no_cardload_when_switched_off(monkeypatch):
    monkeypatch.setattr(gc, "_cardload_on", lambda: False)
    lines = []
    clk = gc.FormhpGraphClock(4, "cpu", every=1, per_line=2, rank=0, emit=lines.append)
    clk.cardload_emit = lines.append
    X, D = _gc_table(4)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    for _ in range(2):
        clk.before_replay()
        clk.after_replay()
    assert [l.split()[0] for l in lines] == ["FORMHP-GRAPHCLOCK"]


def test_cardload_switch_defaults_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_CARDLOAD.get() is True
    assert gc._cardload_on() is True


def test_live_peer_clock_writes_a_cardload_line(monkeypatch):
    from flliper.srt import formhp_peer_graph as pg

    monkeypatch.setattr(gc, "_cardload_on", lambda: True)
    lines = []
    clk = pg.PeerGraphClock(3, "cpu", rank=1, seat=0, every=1, per_line=2, emit=lines.append)
    clk.cardload_emit = lines.append
    t = _Clock()
    clk._period = cl.PeriodMeter(clock=t)

    def stamp():
        tt = 1_000_000
        for l in range(3):
            row = clk.trace[l]
            row[pg.T_WAIT_ENTER] = tt
            row[pg.T_WAIT_OK] = tt + 270_000
            row[pg.T_COPY_END] = tt + 274_000
            row[pg.T_STORE_ENTER] = tt + 359_000
            row[pg.T_REQ_STORED] = tt + 370_000
            tt += 400_000

    for i in range(2):
        t.t += 0.037
        clk.before()
        stamp()
        clk.after(rows=8, wall_s=0.0012, arm_s=0.0003, replays=i + 1, eager_rounds=0)
    assert [l.split()[0] for l in lines] == ["FORMHP-PEERGRAPH", "FORMHP-CARDLOAD"], lines
    kv = dict(re.findall(r"(\w+)=(\S+)", lines[1].split(" (", 1)[0]))
    assert kv["card"] == "peer1" and kv["rank"] == "1" and kv["period_ms"] == "37.00"
    assert kv["compute_layer_us"] == "85.0" and kv["xfer_layer_us"] == "15.0"


# ---------------------------------------------------------------------------------------------------------------------------
# DECODE-HOST-SPLIT feed of the DFLASH decode round
# ---------------------------------------------------------------------------------------------------------------------------


def test_dflash_round_split_feeds_the_h58_partition(monkeypatch):
    from flliper.srt.managers.scheduler_components import decode_host_split as h58
    from flliper.srt.speculative import dflash_host_split as dhs

    marks = []
    monkeypatch.setattr(h58, "mark", marks.append)
    before = h58.SPLIT.snapshot()
    t = _Clock()
    r = dhs.DflashRoundSplit(clock=t)
    r.begin()
    t.t += 0.006
    r.draft_end()
    t.t += 0.001
    r.vprep_end()
    t.t += 0.002  # the PLE stage: noted by its own site, not by the launch
    r.launch_begin()
    t.t += 0.0005
    r.launch_end()
    t.t += 0.003
    r.accept_end()
    t.t += 0.0008
    r.dext_end()
    after = h58.SPLIT.snapshot()
    d = {k: after[i] - before[i] for i, k in enumerate(h58.SplitCounters.__slots__)}
    assert d["draft_ms"] == pytest.approx(6.0)
    assert d["vprep_ms"] == pytest.approx(1.0)
    assert d["launch_ms"] == pytest.approx(0.5)
    assert d["accept_ms"] == pytest.approx(3.0)
    assert d["dext_ms"] == pytest.approx(0.8)
    assert d["verify_ms"] == pytest.approx(1.0 + 2.0 + 0.5 + 3.0)  # vprep + ple + launch + accept
    assert marks == [h58.MARK_DRAFT_BEGIN, h58.MARK_DRAFT_END, h58.MARK_VERIFY_LAUNCH, h58.MARK_VERIFY_END, h58.MARK_DEXT_BEGIN,
                     h58.MARK_DEXT_END]
    # a feed without begin() (an early-returning round) adds nothing
    before = h58.SPLIT.snapshot()
    r.draft_end()
    r.accept_end()
    assert h58.SPLIT.snapshot()[:len(before)] == before


def test_dflash_decode_round_calls_every_feed_once_in_order():
    from flliper.srt.speculative import dflash_worker_v2 as dw

    src = inspect.getsource(dw.DFlashWorkerV2.forward_batch_generation)
    order = ["_h58r.begin()", "_h58r.draft_end()", "_h58r.vprep_end()", "_h58r.launch_begin()", "_h58r.launch_end()",
             "_h58r.accept_end()", "_h58r.dext_end()"]
    pos = [src.find(s) for s in order]
    assert all(p >= 0 for p in pos), dict(zip(order, pos))
    assert pos == sorted(pos)
    assert all(src.count(s) == 1 for s in order)
    # the launch span starts after the PLE stage begin and wraps the verify forward
    assert src.find("_ple_verify_stage_begin(") < src.find("_h58r.launch_begin()") < src.find(
        "target_out = self.target_worker.forward_batch_generation(")


def test_dflash_worker_h58_round_is_lazy_per_instance():
    from flliper.srt.speculative import dflash_worker_v2 as dw

    a = object.__new__(dw.DFlashWorkerV2)
    b = object.__new__(dw.DFlashWorkerV2)
    assert a._h58_round is a._h58_round and a._h58_round is not b._h58_round
