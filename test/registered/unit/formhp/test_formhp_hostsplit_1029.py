# SPDX-License-Identifier: Apache-2.0
"""formhp-moewin-1029 (commit 1): FORMHP-GRAPHCLOCK host_tier split (host_marlin / host_zc / host_shared / host_add) + host_experts_med/max.
CPU only.

Pinned:
  * the arithmetic: per stamped layer shared = h0 - S, marlin = h1 - h0, add = h2 - h1, zc = W - h2 (serial; side order: marlin = h1 - S),
    scaled to the replay's exact host_tier; a torn / out-of-order stamped layer is refused (None), never priced;
  * the GRAPHCLOCK line carries the four fields + host_split counters when the switch is on (default), none of it when off (no table);
  * host_experts_med/max come from the TierCostRecorder's per-layer distinct host experts (read before the clock feed resets it);
  * the window stamps only while a capture runs (warm-up / eager windows launch nothing) and only in the stamped layers, in order,
    and the window's outputs are bit-identical with and without the stamps (torch.equal);
  * the stamp kernel under TRITON_INTERPRET=1 writes exactly its slot (a sequence number there), and compiles for sm_120 and sm_86
    (triton.compile in a subprocess without the interpreter).
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_construct_wp11b as cw
import test_formhp_graphclock_1026 as tg
from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_graphclock as gc
from flliper.srt import formhp_tier_cost as tc
from flliper.srt.formhp_graph_guard import as_device_kernel
from flliper.srt.layers.moe import formhp_hostsplit as hs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))


def _host_table(X, D, layers, parts=(7_000, 30_000, 5_000)):
    """Host stamps inside each layer's host tier of tg._table (S = D.REQ_STORED, W = X.WAIT_ENTER = S + 50 us): shared 7 us, marlin
    30 us, add 5 us, zc = the rest (8 us)."""
    Hh = torch.zeros((layers, hs.SLOTS), dtype=torch.int64)
    for l in range(layers):
        s = int(D[l, gc.REQ_STORED])
        Hh[l, 0] = s + parts[0]
        Hh[l, 1] = s + parts[0] + parts[1]
        Hh[l, 2] = s + parts[0] + parts[1] + parts[2]
    return Hh


def test_split_serial_adds_up_to_host_tier_and_scales():
    X, D = tg._table(4)
    Hh = _host_table(X, D, 4)
    seg = gc.segments_from_trace(X, D, 4)
    out = hs.hostsplit_from_trace(X, D, Hh, 4, [1, 3], seg["host_tier"])
    # host_tier = 4 x 50 us; two stamped layers of 50 us each -> scale 2
    assert out["shared"] == 4 * 7_000 and out["marlin"] == 4 * 30_000 and out["add"] == 4 * 5_000 and out["zc"] == 4 * 8_000
    assert sum(out[k] for k in hs.HOST_TERMS) == seg["host_tier"] and out["layers"] == 2.0
    # the scale follows the exact host_tier (a replay whose other layers were slower)
    out2 = hs.hostsplit_from_trace(X, D, Hh, 4, [1, 3], 2 * seg["host_tier"])
    assert out2["marlin"] == 2 * out["marlin"]


def test_split_refuses_torn_or_unordered_layers_and_reads_the_side_order():
    X, D = tg._table(4)
    Hh = _host_table(X, D, 4)
    seg = gc.segments_from_trace(X, D, 4)
    bad = Hh.clone()
    bad[1, 1] = 0  # a stamp of no replay
    assert hs.hostsplit_from_trace(X, D, bad, 4, [1], seg["host_tier"]) is None
    bad = Hh.clone()
    bad[1, 2] = bad[1, 0] - 1  # add ends before the shared expert: another replay's stamp
    assert hs.hostsplit_from_trace(X, D, bad, 4, [1], seg["host_tier"]) is None
    assert hs.hostsplit_from_trace(X, D, Hh, 4, [], seg["host_tier"]) is None
    # side order: the shared expert (side stream) ends AFTER the Marlin call; marlin counts from S, shared overlaps it
    side = Hh.clone()
    for l in range(4):
        s = int(D[l, gc.REQ_STORED])
        side[l, 0], side[l, 1], side[l, 2] = s + 35_000, s + 30_000, s + 42_000
    assert hs.hostsplit_from_trace(X, D, side, 4, [0], seg["host_tier"]) is None  # not a serial order
    o = hs.hostsplit_from_trace(X, D, side, 4, [0, 1, 2, 3], seg["host_tier"], side=True)
    assert o["marlin"] == 4 * 30_000 and o["shared"] == 4 * 35_000 and o["add"] == 4 * 12_000 and o["zc"] == 4 * 8_000
    assert o["marlin"] + o["add"] + o["zc"] == seg["host_tier"]


def test_stamped_layers_offset_and_stride():
    assert hs.stamped_layers(48, 8) == (4, 12, 20, 28, 36, 44)
    assert hs.stamped_layers(4, 1) == (0, 1, 2, 3)
    assert hs.stamped_layers(4, 2) == (1, 3)


def _clock(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    lines = []
    c = gc.FormhpGraphClock(4, "cpu", every=1, per_line=1, emit=lines.append)
    return c, lines


def test_graphclock_line_carries_the_split_fields(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HOSTSPLIT_STRIDE", "2")
    c, lines = _clock(monkeypatch)
    assert c.hostsplit is not None and sorted(c.hostsplit.layer_set) == [1, 3]
    X, D = tg._table(4)
    c.xchg_trace.copy_(X)
    c.door_trace.copy_(D)
    c.hostsplit.trace.copy_(_host_table(X, D, 4))
    c.before_replay()
    c.after_replay()
    assert len(lines) == 1, lines
    f = gc.parse_clock_line(lines[0])
    assert f["host_tier_ms"] == "0.20/0.20"
    assert (f["host_marlin_ms"], f["host_zc_ms"], f["host_shared_ms"], f["host_add_ms"]) == (
        "0.12/0.12", "0.03/0.03", "0.03/0.03", "0.02/0.02")
    assert f["host_split"] == "1/1" and f["host_split_invalid"] == "0" and f["host_split_layers"] == "2/4"
    assert f["host_split_order"] == "serial"
    # a torn host table: the replay is still priced (GRAPHCLOCK), only its split is not
    c.hostsplit.trace.zero_()
    c.before_replay()
    c.after_replay()
    f = gc.parse_clock_line(lines[-1])
    assert f["host_split"] == "0/1" and f["host_split_invalid"] == "1" and f["host_marlin_ms"] == "-"


def test_switch_off_means_no_table_and_no_fields(monkeypatch):
    c, lines = _clock(monkeypatch, FLLIPER_FORMHP_HOSTSPLIT_CLOCK="0")
    assert c.hostsplit is None
    X, D = tg._table(4)
    c.xchg_trace.copy_(X)
    c.door_trace.copy_(D)
    c.before_replay()
    c.after_replay()
    f = gc.parse_clock_line(lines[0])
    assert not any(k.startswith("host_") and k != "host_tier_ms" for k in f), f
    # the rest of the line is unchanged (the instrument adds fields, never alters the old ones)
    assert f["host_tier_ms"] == "0.20/0.20" and f["put_ms"] == "0.02/0.02"


def _recorder(tmp_path, layers=4):
    return tc.TierCostRecorder("k", layers=layers, top_k=2, max_decode_rows=4, every=1, path=str(tmp_path / "tc.json"),
                               emit=lambda s: None)


def test_recorder_counts_distinct_host_experts_per_layer(tmp_path):
    rec = _recorder(tmp_path)
    assert rec.host_experts_stats() is None
    E = 6
    tier = np.array([0, 0, 0, 1, 2, 3])
    rows = np.zeros((4, E))
    rows[0, [0, 3]] = 1     # 1 host expert
    rows[1, [0, 1, 2]] = 1  # 3
    rows[2, [1, 4]] = 1     # 1
    rows[3, [0, 1, 5]] = 1  # 2
    rec.on_rows(rows, np.tile(tier, (4, 1)))
    assert rec.host_experts_stats() == (1.5, 3)
    rec.on_clock([], [], [])  # a GRAPHCLOCK feed resets the interval
    assert rec.host_experts_stats() is None


def test_graphclock_line_carries_host_experts(monkeypatch, tmp_path):
    rec = _recorder(tmp_path)
    E = 6
    tier = np.array([0, 0, 0, 1, 2, 3])
    rows = np.zeros((4, E))
    rows[:, [0, 1]] = 1
    rows[2, 2] = 1
    rec.on_rows(rows, np.tile(tier, (4, 1)))
    tc.arm(rec)
    try:
        c, lines = _clock(monkeypatch)
        X, D = tg._table(4)
        c.xchg_trace.copy_(X)
        c.door_trace.copy_(D)
        c.before_replay()
        c.after_replay()
        f = gc.parse_clock_line(lines[0])
        assert f["host_experts_med"] == "2" and f["host_experts_max"] == "3"
    finally:
        tc.disarm()
    c2, lines2 = _clock(monkeypatch)  # no recorder (a peer, or the recorder switched off): no field
    c2.xchg_trace.copy_(X)
    c2.door_trace.copy_(D)
    c2.before_replay()
    c2.after_replay()
    assert "host_experts_med" not in gc.parse_clock_line(lines2[0])


# --------------------------------------------------------------------------------------------------------------------------
# the window: stamps only under capture, only in stamped layers, outputs bit-identical
# --------------------------------------------------------------------------------------------------------------------------
world = tg.world


def _round(w, graph, T, rnd):
    outs = []
    for layer in range(kit.L):
        h = kit.make_h(rnd, layer, T)
        ids, wt = kit.make_route(rnd, layer, T)
        outs.append(graph.moe_forward(layer, h, ids, wt, shared_fn=lambda h=h: kit.shared_out(w.W, h)))
    return outs


@pytest.mark.parametrize("T", [1, 4])
def test_window_stamps_only_under_capture_and_outputs_are_bit_identical(world, monkeypatch, T):
    monkeypatch.setenv("FLLIPER_FORMHP_HOSTSPLIT_STRIDE", "2")
    w = world()
    rt = w.host
    state = gw.GraphState("cpu")
    be = gw.ReferenceGraphBackend(rt.exchange, rt.cpu_tier, state, deadline_s=5.0)
    rt.host_experts = as_device_kernel(rt.host_experts)
    graph = gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False)
    ref = _round(w, graph, T, 0)  # no clock at all: today's window
    graph.clock = gc.FormhpGraphClock(kit.L, "cpu", every=1, per_line=1, emit=lambda s: None)
    split = graph.clock.hostsplit
    assert split is not None and sorted(split.layer_set) == [1, 3]
    # not capturing (warm-up / eager windows): no stamp is launched
    same = _round(w, graph, T, 0)
    assert split.stamps_launched == 0 and int(split.trace.count_nonzero()) == 0
    # a capture: the window's predicate says so -> 3 stamps in each stamped layer, in program order, nothing elsewhere
    monkeypatch.setattr(gw.FormhpGraphWindow, "_hostsplit",
                        lambda self: split)  # the eager round runs the same window program a capture records
    stamped = _round(w, graph, T, 0)
    assert split.stamps_launched == 3 * 2
    tr = split.trace
    for l in range(kit.L):
        if l in (1, 3):
            assert 0 < tr[l, 0] <= tr[l, 1] <= tr[l, 2], tr
        else:
            assert int(tr[l].count_nonzero()) == 0
    for a, b, c in zip(ref, same, stamped):
        assert torch.equal(a, b) and torch.equal(a, c)


def test_window_predicate_follows_the_runtime_capture_flag(world):
    w = world()
    rt = w.host
    state = gw.GraphState("cpu")
    be = gw.ReferenceGraphBackend(rt.exchange, rt.cpu_tier, state, deadline_s=5.0)
    graph = gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False)
    assert graph.window._hostsplit() is None  # no clock
    graph.clock = gc.FormhpGraphClock(kit.L, "cpu", every=1, per_line=1, emit=lambda s: None)
    assert graph.window._hostsplit() is None  # a clock, but no capture
    graph._capturing = lambda: True
    assert graph.window._hostsplit() is graph.clock.hostsplit


# --------------------------------------------------------------------------------------------------------------------------
# the kernel: interpreter (slot + order) and sm_120 / sm_86 compile
# --------------------------------------------------------------------------------------------------------------------------
_INTERP = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers.moe import formhp_hostsplit as hs
    t = torch.zeros((4, hs.SLOTS), dtype=torch.int64)
    for off in (1 * hs.SLOTS + 0, 1 * hs.SLOTS + 1, 1 * hs.SLOTS + 2, 3 * hs.SLOTS + 0):
        hs.launch_stamp(t, off)
    v = t.tolist()
    print("RES", [v[1][:3], v[3][0], v[0][hs.SEQ], sum(1 for r in v for x in r if x != 0)])
    """
)


def test_stamp_kernel_writes_its_slot_under_the_interpreter():
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _INTERP], env=env, capture_output=True, text=True, timeout=600)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    row1, l3, seq, nonzero = ast.literal_eval(out[0][4:])
    assert row1 == [1, 2, 3] and l3 == 4 and seq == 4 and nonzero == 5  # 4 stamps + the sequence counter


_COMPILE = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers.moe import formhp_hostsplit as hs
    from flliper.test import triton_compile_check as tcc
    with tcc.capture(hs, "_stamp_kernel") as rec:
        hs.launch_stamp(torch.zeros((48, hs.SLOTS), dtype=torch.int64), 5, gt=True)
    res = []
    for cc in (120, 86):
        res += [(cc, k, e) for k, e in tcc.compile_all(rec, cc=cc)]
    print("RES", [len(rec), len(res), [f"{cc}:{k} -> {e}" for cc, k, e in res if e is not None][:4]])
    """
)


def test_stamp_kernel_compiles_for_sm120_and_sm86():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _COMPILE], env=env, capture_output=True, text=True, timeout=1200)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    n, nres, bad = ast.literal_eval(out[0][4:])
    assert n == 1 and nres == 2 and bad == [], (n, nres, bad)
