# SPDX-License-Identifier: Apache-2.0
"""formhp-window-1026: FORMHP-GRAPHCLOCK (the captured window's kernel stamps, read late) and FORMHP-PEERCLOCK. CPU only.

Pinned:
  * the trace slot numbers are the header's (``FORMHP_TRACE_*`` of formhp_door_protocol.h);
  * the per-layer arithmetic: dense / put / door store / host tier / peer wait / door wait / add / peer + CPU round trips / door binds
    on a hand-built stamp table, and a torn or out-of-order sample is REFUSED (counted ``invalid``), never priced;
  * the sampling interval (only every ``every``-th replay copies), one line per ``per_line`` samples, the door poller deltas;
  * the wiring: ``attach_graph_runtime`` hands the trace tables' addresses to the backend (which bakes them into both endpoints), and
    ``FormhpGraphRuntime.before_replay`` / ``after_replay`` drive the clock; an injected backend factory gets no tables;
  * the peers' flag loop writes FORMHP-PEERCLOCK lines in a threaded world, with exact outputs unchanged.
"""

from __future__ import annotations

import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_construct_wp11b as cw
from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_graph_wiring as wiring
from flliper.srt import formhp_graphclock as gc
from flliper.srt.layers.moe import formhp_door as door
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

L = kit.L


def _table(layers, *, rtt_peer=500_000, rtt_cpu=300_000, dense=1_000_000, start=10_000_000):
    """Hand-built stamps (ns) of one replay: per layer dense gap, put 4 us, door store 3 us, host tier 50 us, then the peers / the CPU."""
    X = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    D = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    t = start
    for l in range(layers):
        if l:
            t += dense
        x0 = t
        x1 = x0 + 4_000
        d0 = x1 + 1_000
        d1 = d0 + 3_000
        x2 = d1 + 50_000
        x3 = max(x2, x1 + rtt_peer)
        x4 = x3 + 6_000
        d2 = x4 + 2_000
        d3 = max(d2, d1 + rtt_cpu)
        d4 = d3 + 5_000
        X[l, :5] = torch.tensor([x0, x1, x2, x3, x4])
        D[l, :5] = torch.tensor([d0, d1, d2, d3, d4])
        t = d4
    return X, D


def test_trace_slots_are_the_header_constants():
    text = open(door.header_path()).read()
    want = {k: int(v) for k, v in re.findall(r"#define FORMHP_TRACE_(\w+) (\d+)", text)}
    assert want["STRIDE"] == gc.TRACE_STRIDE
    assert (want["STORE_ENTER"], want["REQ_STORED"], want["WAIT_ENTER"], want["WAIT_OK"], want["COPY_END"]) == (
        gc.STORE_ENTER, gc.REQ_STORED, gc.WAIT_ENTER, gc.WAIT_OK, gc.COPY_END)


def test_segments_peer_bound_layers():
    X, D = _table(4, rtt_peer=500_000, rtt_cpu=300_000)
    s = gc.segments_from_trace(X, D, 4)
    assert s["dense"] == 3 * 1_000_000
    assert s["put"] == 4 * 4_000 and s["door_store"] == 4 * 3_000 and s["host_tier"] == 4 * 50_000
    # peer turn: request stored -> both partials in = 500 us; the GPU waited 500 - (1 + 3 + 50) us after its own experts
    assert s["peer_rtt"] == 4 * 500_000 and s["peer_wait"] == 4 * (500_000 - 54_000)
    # the CPU answered before the GPU got to it: no door wait, no bind
    assert s["door_wait"] == 0 and s["door_binds"] == 0
    assert s["add"] == 4 * (6_000 + 5_000)
    assert s["moe_span"] == int(D[3, gc.COPY_END] - X[0, gc.STORE_ENTER])
    assert s["peer_rtt_l"] == [500_000] * 4 and len(s["cpu_rtt_l"]) == 4


def test_segments_door_bound_layers_count_binds():
    X, D = _table(3, rtt_peer=100_000, rtt_cpu=2_000_000)
    s = gc.segments_from_trace(X, D, 3)
    assert s["door_binds"] == 3
    assert s["cpu_rtt"] == 3 * 2_000_000
    assert s["door_wait"] > 3 * 1_800_000


@pytest.mark.parametrize("tear", ["zero", "backwards", "across"])
def test_torn_samples_are_refused_not_priced(tear):
    X, D = _table(3)
    if tear == "zero":
        D[1, gc.WAIT_OK] = 0
    elif tear == "backwards":
        X[2, gc.WAIT_OK] = X[2, gc.WAIT_ENTER] - 1
    else:  # layer 1 starts before layer 0 ended (a half-overwritten table)
        X[1, gc.STORE_ENTER] = D[0, gc.COPY_END] - 10
        X[1, gc.REQ_STORED] = X[1, gc.STORE_ENTER] + 1
    assert gc.segments_from_trace(X, D, 3) is None


def test_clock_samples_every_nth_replay_and_writes_one_line_per_batch():
    lines = []
    door_state = [(100, 1_000_000, 50_000, 1)]
    clk = gc.FormhpGraphClock(3, "cpu", every=2, per_line=2, rank=0, door_stats=lambda: door_state[0], emit=lines.append)
    X, D = _table(3)
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    copies = []
    for i in range(4):  # replays 0..3: samples at 0 and 2
        clk.before_replay()
        copies.append(clk._ev0 is not None)
        if i == 2:  # the line is written when the second sample is read (cpu: inside after_replay of replay 2)
            door_state[0] = (196, 1_000_000 + 96 * 20_000, 60_000, 3)
        clk.after_replay()
    assert copies == [True, False, True, False]
    assert len(lines) == 1, lines
    kv = gc.parse_clock_line(lines[0])
    assert kv["samples"] == "2" and kv["invalid"] == "0" and kv["every"] == "2"
    assert kv["dense_ms"] == "2.00/2.00"
    assert kv["peer_rtt_layer_us"] == "500.0/500.0"
    assert kv["door_binds"] == "0.0/3"
    assert kv["door_served"] == "96" and kv["door_tier_us"] == "20.0/60.0" and kv["door_gaps_gt_1ms"] == "2"


def test_clock_counts_invalid_samples():
    lines = []
    clk = gc.FormhpGraphClock(2, "cpu", every=1, per_line=2, emit=lines.append)  # tables stay zero: never stamped
    for _ in range(2):
        clk.before_replay()
        clk.after_replay()
    kv = gc.parse_clock_line(lines[0])
    assert kv["invalid"] == "2" and kv["samples"] == "0" and kv["span_ms"] == "-"


def test_env_off_means_no_clock(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPHCLOCK_EVERY", "0")
    assert gc.graphclock_from_env(4, "cpu") is None
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPHCLOCK_EVERY", "5")
    c = gc.graphclock_from_env(4, "cpu")
    assert c is not None and c.every == 5 and tuple(c.xchg_trace.shape) == (4, gc.TRACE_STRIDE)


def test_endpoints_carry_the_trace_pointers():
    spec = {"door": 0x1000, "mirrors": [0x2000], "geom": {"max_rows": 4, "hidden": 8, "topk": 2, "nslot": 2}, "deadline_ns": 1,
            "layers_per_round": 2, "self": 0, "n_mirrors": 1, "probe_mask": 0, "load_mode": 0, "claim_mode": 0}
    assert ops.door_endpoint(spec, 0x10, trace=0xABC0).trace == 0xABC0
    assert ops.door_endpoint(spec, 0x10).trace is None


# --------------------------------------------------------------------------------------------------------------------------
# wiring + runtime hooks (threaded in-process world)
# --------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def world(tmp_path):
    made = []

    def make(**kw):
        w = cw.World(tmp_path, **kw)
        made.append(w)
        return w

    yield make
    for w in made:
        w.world.stop.set()
        for t in w.world.threads:
            t.join(10.0)
        w.world.host.close()


class _Svc:
    class runtime:  # noqa: N801 -- the DoorRuntime surface attach_graph_runtime reads
        class _Door:
            @staticmethod
            def layer(i):
                class _L:
                    @staticmethod
                    def endpoint_spec(deadline_ns):
                        return {"deadline_ns": deadline_ns}

                return _L

        doors = [_Door]

        @staticmethod
        def status(i):
            raise RuntimeError("no poller in this test")


def test_attach_wires_trace_tables_into_the_default_backend(world, monkeypatch):
    w = world()
    got = {}

    class Rec:
        max_rows = 4

        def __init__(self, exchange, spec, state_ptr, **kw):
            got.update(kw)

    monkeypatch.setattr(ops, "CudaGraphBackend", Rec)
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPHCLOCK_EVERY", "4")
    g = wiring.attach_graph_runtime(w.host, _Svc, device="cpu", deadline_ns=7)
    assert g.clock is not None and g.clock.every == 4
    assert got["xchg_trace"] == g.clock.xchg_ptr and got["door_trace"] == g.clock.door_ptr
    assert got["deadline_ns"] == 7


def test_attach_with_an_injected_factory_wires_no_tables(world):
    w = world()
    seen = {}

    def factory(exchange, spec, state_ptr, **kw):
        seen.update(kw)
        return gw.ReferenceGraphBackend(w.host.exchange, w.host.cpu_tier, gw.GraphState("cpu"))

    g = wiring.attach_graph_runtime(w.host, _Svc, device="cpu", backend_factory=factory)
    assert g.clock is None and "xchg_trace" not in seen


def test_replay_hooks_drive_the_clock(world):
    w = world()
    rt = w.host
    state = gw.GraphState("cpu")
    be = gw.ReferenceGraphBackend(rt.exchange, rt.cpu_tier, state)
    graph = gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False)
    calls = []

    class Spy:
        def before_replay(self, round_no=None):  # formhp-peerrtt-1027: the clock is told the protocol round (it samples by it)
            calls.append("before")
            assert round_no == rt.round_no

        def after_replay(self):
            calls.append(("after", rt.round_no))

    graph.clock = Spy()
    graph.before_replay()
    graph.after_replay()
    # the end event / trace copy is enqueued BEFORE the cursor moves (right behind the launch)
    assert calls == ["before", ("after", 0)] and rt.round_no == 1


def test_peer_flag_loop_writes_peerclock_lines(world, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEERCLOCK_EVERY", "2")
    w = world()
    lines = []
    for peer in w.world.peers.values():
        assert peer.clock is not None and peer.clock.every == 2
        peer.clock.emit = lines.append
    for _ in range(4):
        w.forward(3)  # exact outputs are checked inside
    deadline = 50
    while len(lines) < 4 and deadline:
        import time

        time.sleep(0.05)
        deadline -= 1
    assert len(lines) >= 4, lines  # 2 peers x (4 rounds / every 2)
    kv = gc.parse_clock_line(lines[0], "FORMHP-PEERCLOCK")
    assert kv["rounds"] == "2"
    busy = float(kv["busy_ms"].split("/")[0])
    parts = sum(float(kv[k + "_ms"].split("/")[0]) for k in ("deliver", "classify", "experts", "send"))
    assert busy > 0 and kv["gpu_experts_ms"] == "-"
    assert abs(busy - parts) <= 0.5 * max(busy, parts) + 0.05  # medians of a sum vs sum of medians: same order
