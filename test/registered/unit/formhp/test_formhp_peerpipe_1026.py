# SPDX-License-Identifier: Apache-2.0
"""formhp-peerpipe-1026 (D2, Basalt multi-GPU decode pattern): the 5090 does its own work while the tiers run, the instrument names the
last tier per layer. CPU only.

Pinned here:
  * the shared expert of a device window runs AFTER the put / door requests (op order), exactly once, bit-identical to the old order;
    a window the graph runtime does not take (eager runtime) evaluates the thunk first;
  * FORMHP-GRAPHCLOCK: per layer dense and max(tiers) and the tier the 5090 waited for last (host / peer1 / peer2 / peer / cpu), skipped
    tiers from the kernels' extra trace slots.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
# formhp-idleloop-1112: these tests exercise the Python driver's OLD pre-arm (the full round graph launched before the request); the default of the fallback is now
# "classic" (graph only over a visible request), so the old path is requested explicitly. The C++ branch is not affected by the switch.
os.environ.setdefault("FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH", "1")

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_construct_wp11b as cw
from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_graphclock as gc
from flliper.srt.formhp_graph_guard import HostSyncGuard, as_device_kernel
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

L = kit.L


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


def attach(w):
    rt = w.host
    state = gw.GraphState("cpu")
    be = gw.ReferenceGraphBackend(rt.exchange, rt.cpu_tier, state, deadline_s=5.0)
    rt.host_experts = as_device_kernel(rt.host_experts)
    return gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False), be


# ----------------------------------------------------------------------------------------------------------------------------------
# shared expert late
# ----------------------------------------------------------------------------------------------------------------------------------
def test_shared_expert_runs_after_the_requests_and_is_bit_identical(world):
    T = 3
    res = {}
    for mode in ("early", "late"):
        w = world(kind="swiglu")
        graph, be = attach(w)
        calls = []
        outs, traces = [], []
        for rnd in range(2):
            for layer in range(L):
                h = kit.make_h(rnd, layer, T)
                ids, wt = kit.make_route(rnd, layer, T)
                if mode == "early":
                    out = graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
                else:
                    def thunk(h=h):
                        calls.append(1)
                        return kit.shared_out(w.W, h)

                    out = graph.moe_forward(layer, h, ids, wt, shared_fn=thunk)
                outs.append(out)
                traces.append([op for op, _ in graph.window.trace])
        res[mode] = (outs, traces, len(calls))
        assert not w.world.errors
    (eo, et, _), (lo, lt, n) = res["early"], res["late"]
    assert all(torch.equal(a, b) for a, b in zip(eo, lo)), "the late shared expert changed the numbers"
    assert n == 2 * L, "the thunk must run exactly once per window"
    late = lt[0]
    assert late.index("shared") > late.index("put_request") and late.index("shared") > late.index("door_submit")
    assert late.index("shared") < late.index("host_tier")
    assert "shared" not in et[0]


def test_shared_thunk_inside_the_guard_is_device_work_only(world):
    w = world()
    graph, _be = attach(w)
    T = 2
    ins = [(kit.make_h(0, l, T),) + kit.make_route(0, l, T) for l in range(L)]
    shared = [kit.shared_out(w.W, h) for (h, _i, _w) in ins]
    with HostSyncGuard() as g:
        for l, (h, ids, wt) in enumerate(ins):
            graph.moe_forward(l, h, ids, wt, shared_fn=lambda l=l: shared[l])
    assert g.violations == [], g.summary()


def test_ineligible_window_evaluates_the_thunk_first(world):
    w = world()
    graph, _be = attach(w)
    graph.max_rows = 1  # every window is "prefill-size" for the graph runtime: the eager runtime takes it
    T = 3
    calls = []
    for layer in range(L):
        h = kit.make_h(0, layer, T)
        ids, wt = kit.make_route(0, layer, T)

        def thunk(h=h):
            calls.append(1)
            return kit.shared_out(w.W, h)

        out = graph.moe_forward(layer, h, ids, wt, shared_fn=thunk)
        ref = kit.dense_reference(w.W, layer, h, ids, wt)
        assert torch.equal(out.float(), ref.to(kit.DT).float()) or torch.equal(out.float(), ref), layer
    assert len(calls) == L


# ----------------------------------------------------------------------------------------------------------------------------------
# instrument: last tier per layer
# ----------------------------------------------------------------------------------------------------------------------------------
def _layer(t, *, peer=(50_000, 60_000), cpu=30_000, dense=100_000, seats=True, skip_cpu=False):
    """One layer's stamps from t: put 4 us, door store 3 us, host tier 50 us, peers at request + peer[s], CPU at door + cpu."""
    x0 = t + dense
    x1 = x0 + 4_000
    d0, d1 = x1 + 1_000, x1 + 4_000
    x2 = d1 + 50_000
    a0, a1 = x1 + peer[0], x1 + peer[1]
    x3 = max(x2, a0, a1)
    x4 = x3 + 5_000
    d2 = x4 + 1_000
    d3 = d2 if skip_cpu else max(d2, d1 + cpu)
    d4 = d3 + 3_000
    xr = [x0, x1, x2, x3, x4, (max(x2, a0) if seats else 0), (max(x2, a1) if seats else 0), 1 if seats else 0]
    dr = [d0, d1, d2, d3, d4, 1 if skip_cpu else 0, 0, 0]
    return xr, dr, d4


def _tables(specs):
    X, D, t = [], [], 1_000_000
    for kw in specs:
        x, d, t = _layer(t, **kw)
        X.append(x)
        D.append(d)
    return torch.tensor(X, dtype=torch.int64), torch.tensor(D, dtype=torch.int64)


def test_last_tier_per_layer():
    specs = [
        dict(peer=(10_000, 20_000), cpu=10_000),            # host's own 50 us tier is last
        dict(peer=(200_000, 100_000), cpu=10_000),          # peer1 last
        dict(peer=(100_000, 300_000), cpu=10_000),          # peer2 last
        dict(peer=(100_000, 100_000), cpu=900_000),         # CPU last
        dict(peer=(200_000, 100_000), cpu=10_000, seats=False),  # a peer, no seat stamps
        dict(peer=(10_000, 20_000), skip_cpu=True),         # CPU skipped
    ]
    X, D = _tables(specs)
    s = gc.segments_from_trace(X, D, len(specs))
    assert s is not None
    assert s["last"] == {"host": 2, "peer1": 1, "peer2": 1, "peer": 1, "cpu": 1}
    assert s["skips"]["cpu"] == 1
    assert len(s["dense_l"]) == len(specs) - 1 and all(v == 100_000 for v in s["dense_l"])
    # max(tiers) of the CPU-bound layer: window start (put) -> CPU result seen
    assert s["tiermax_l"][3] == int(D[3, gc.WAIT_OK] - X[3, gc.STORE_ENTER])
    # host-bound: window start -> the host tier's end (the wait entry)
    assert s["tiermax_l"][0] == int(X[0, gc.WAIT_ENTER] - X[0, gc.STORE_ENTER])


def test_skipped_peer_seat_is_counted_from_the_stamp():
    X, D = _tables([dict(peer=(10_000, 20_000)), dict(peer=(10_000, 20_000))])
    X[1, gc.SEAT_SEEN[1]] = 0  # seat 1 had no entries in layer 1
    s = gc.segments_from_trace(X, D, 2)
    assert s["skips"] == {"peer1": 0, "peer2": 1, "cpu": 0}
    X[0, gc.SEAT_SEEN[0]] = X[0, gc.SEAT_SEEN[1]] = 0  # neither peer in layer 0: both skipped (the stamped flag tells it from "no stamps")
    s = gc.segments_from_trace(X, D, 2)
    assert s["skips"] == {"peer1": 1, "peer2": 2, "cpu": 0}
    X[:, gc.SEATS_STAMPED] = 0  # the always-wait kernel: no stamps, nothing counted as skipped
    assert gc.segments_from_trace(X, D, 2)["skips"] == {"peer1": 0, "peer2": 0, "cpu": 0}


def test_graphclock_line_carries_the_new_fields():
    lines = []
    clk = gc.FormhpGraphClock(3, "cpu", every=1, per_line=1, emit=lines.append)
    X, D = _tables([dict(peer=(10_000, 20_000)), dict(cpu=900_000), dict(peer=(300_000, 10_000))])
    clk.xchg_trace.copy_(X)
    clk.door_trace.copy_(D)
    clk.before_replay()
    clk.after_replay()
    assert lines, "one sample per line"
    kv = gc.parse_clock_line(lines[-1])
    for k in ("dense_layer_us", "tiermax_layer_us", "last_host", "last_peer1", "last_peer2", "last_peer", "last_cpu", "skip_peer1",
              "skip_peer2", "skip_cpu"):
        assert k in kv, k
    assert float(kv["last_cpu"]) == 1.0 and float(kv["last_peer1"]) == 1.0 and float(kv["last_host"]) == 1.0


# ----------------------------------------------------------------------------------------------------------------------------------
# D2a: tier skip -- the REAL kernel bodies (host simulation, formhp_host_sim.h) against the real Python peers / a scripted door
# ----------------------------------------------------------------------------------------------------------------------------------
import ctypes  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_door as D  # noqa: E402
from flliper.srt.layers.moe import formhp_door_runtime as R  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402
from flliper.srt.layers.moe.formhp_transport import FabricTransport  # noqa: E402

vp, i32, u32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32


@pytest.fixture(scope="module")
def xsim(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("xsim") / "libformhp_xchg_sim.so")
    r = subprocess.run(["make", "-C", ops.CSRC_DIR, f"SIM_SO={out}", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    lib.formhp_sim_put_skip.argtypes = [ops.XchgEndpointC, vp, vp, vp, i32, i32, vp, u32, vp, i32]
    lib.formhp_sim_wait_add_skip.argtypes = [ops.XchgEndpointC, vp, i32, i32, i32, vp, i32]
    lib.formhp_sim_count_selftest.argtypes = [vp, u32, vp, u32, vp, i32]
    return lib


@pytest.fixture(scope="module")
def dsim(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("dsim") / "libformhp_door_sim.so")
    r = subprocess.run(["make", "-C", ops.CSRC_DIR, f"DOOR_SIM_SO={out}", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    assert lib.formhp_door_sim_abi() == ctypes.sizeof(ops.DoorEndpointC)
    lib.formhp_sim_door_store_credit.argtypes = [ops.DoorEndpointC, vp, vp, vp, i32, i32, vp, i32]
    lib.formhp_sim_door_wait_copy_skip.argtypes = [ops.DoorEndpointC, i32, i32, vp, i32, i32, vp, vp, i32]
    return lib


@pytest.fixture
def fabric_window_pointers(monkeypatch):
    monkeypatch.setattr(FabricTransport, "graph_window_ptr", lambda self, dst: int(self.fabric.windows[dst].data_ptr()), raising=False)


class _SimLib:
    """The count self-test entry of the CUDA library, served by the host simulation (bind_window's self-test on the CPU)."""

    def __init__(self, xsim):
        self.x = xsim

    def formhp_xchg_launch_count_selftest(self, ids, n, tier, e, out, threads, _stream):
        self.x.formhp_sim_count_selftest(ids, n, tier, e, out, threads)
        return 0


def test_seat_count_selftest_passes_on_the_simulated_kernel(xsim):
    ok, why = ops.count_selftest(_SimLib(xsim), "cpu", experts=37, stream_fn=lambda: 0)
    assert ok, why


class SkipSimBackend(gw.ReferenceGraphBackend):
    """Exchange through the REAL skip kernels (host-simulated), door + round through the reference."""

    def __init__(self, lib, exchange, cpu_tier, state, tier_of, *, threads=(64, 64), unroll=2):
        super().__init__(exchange, cpu_tier, state, deadline_s=10.0)
        self.lib, self.threads, self.unroll = lib, threads, unroll
        self.trace = torch.zeros((kit.L, gc.TRACE_STRIDE), dtype=torch.int64)
        self.ep = ops.xchg_endpoint(exchange, state.ptr, deadline_ns=2_000_000_000, readback=True, trace=int(self.trace.data_ptr()))
        self.tier_of = tier_of
        self.seat_ctl = torch.zeros(ops.SEAT_CTL_WORDS, dtype=torch.int64)
        self.calls = []

    def put_request(self, layer, h, ids32, w32):
        E = int(self.tier_of.shape[1])
        self.calls.append(("put", layer))
        self.lib.formhp_sim_put_skip(self.ep, h.data_ptr(), ids32.data_ptr(), w32.data_ptr(), int(h.shape[0]), layer,
                                     self.tier_of.data_ptr() + layer * E, E, self.seat_ctl.data_ptr(), self.threads[0])

    def collect_peers(self, layer, total):
        self.calls.append(("wait", layer))
        self.lib.formhp_sim_wait_add_skip(self.ep, total.data_ptr(), int(total.shape[0]), layer, self.unroll, self.seat_ctl.data_ptr(),
                                          self.threads[1])


def _ids_avoiding(tier_row, avoid, T, rnd, layer):
    """T rows of K distinct experts, none of them in a tier of ``avoid``; dyadic weights."""
    allowed = [e for e in range(kit.E) if int(tier_row[e]) not in avoid]
    g = torch.Generator().manual_seed(77 + 13 * rnd + layer)
    ids = torch.stack([torch.tensor(allowed)[torch.randperm(len(allowed), generator=g)[: kit.K]] for _ in range(T)])
    w = torch.randint(1, 9, (T, kit.K), generator=g).float() / 8.0
    return ids.long(), w


@pytest.mark.parametrize("threads", [(64, 64), (7, 3), (1, 1)])
def test_peer_seats_without_entries_are_not_waited_on_and_the_numbers_stay_exact(xsim, world, fabric_window_pointers, threads):
    w = world(kind="swiglu")
    rt = w.host
    state = gw.GraphState("cpu")
    tier_of = rt.tier_map.tier_of.contiguous()
    be = SkipSimBackend(xsim, rt.exchange, rt.cpu_tier, state, tier_of, threads=threads)
    rt.host_experts = as_device_kernel(rt.host_experts)
    graph = gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False)
    # layer 0: no seat-0 lookups, layer 1: no seat-1 lookups, layer 2: neither peer, layer 3 (LAST): neither peer -- still waited on
    avoid = [{TIER_PEER1}, {TIER_PEER2}, {TIER_PEER1, TIER_PEER2}, {TIER_PEER1, TIER_PEER2}]
    T = 3
    for rnd in range(3):
        for layer in range(kit.L):
            h = kit.make_h(rnd, layer, T)
            ids, wt = _ids_avoiding(tier_of[layer], avoid[layer], T, rnd, layer)
            out = graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
            ref = kit.dense_reference(w.W, layer, h, ids, wt)
            assert torch.equal(out.float(), ref.to(kit.DT).float()) or torch.equal(out.float(), ref), (rnd, layer)
        X = be.trace
        seen = [[int(X[l, gc.SEAT_SEEN[s]]) > 0 for s in range(2)] for l in range(kit.L)]
        assert seen == [[False, True], [True, False], [False, False], [True, True]], seen
        assert all(int(X[l, gc.SEATS_STAMPED]) == 1 for l in range(kit.L))
        assert be.seat_ctl.tolist()[2:] == [0, 0], "a round ends settled: no deferred partial crosses the round boundary"
    assert state.abort_word() == 0 and not w.world.errors
    assert w.host.round_no == 3


@pytest.mark.parametrize("threads", [(64, 64), (5, 7)])
def test_skip_kernels_equal_the_always_wait_kernels_on_ordinary_routing(xsim, world, fabric_window_pointers, threads):
    w = world()
    rt = w.host
    state = gw.GraphState("cpu")
    be = SkipSimBackend(xsim, rt.exchange, rt.cpu_tier, state, rt.tier_map.tier_of.contiguous(), threads=threads)
    rt.host_experts = as_device_kernel(rt.host_experts)
    graph = gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False)
    T = 4
    for rnd in range(2):
        for layer in range(kit.L):
            h = kit.make_h(rnd, layer, T)
            ids, wt = kit.make_route(rnd, layer, T)
            out = graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
            ref = kit.dense_reference(w.W, layer, h, ids, wt)
            assert torch.equal(out.float(), ref.to(kit.DT).float()) or torch.equal(out.float(), ref), (rnd, layer)
    assert [k for k, _ in be.calls] == ["put", "wait"] * (2 * kit.L)
    assert state.abort_word() == 0 and not w.world.errors


# -- the door -------------------------------------------------------------------------------------------------------------------------
def _door_rig(deadline_ns=200_000_000, layers=4):
    blk = R.DoorBlock(D.MailboxLayout(max_rows=8, hidden=64, topk=4), 1, layers, backend="mmap")
    door = blk.doors[0]
    st = torch.zeros(8, dtype=torch.int64)
    trace = torch.zeros((layers, gc.TRACE_STRIDE), dtype=torch.int64)
    ep = ops.door_endpoint(door.layer(0).endpoint_spec(deadline_ns=deadline_ns), st.data_ptr(), trace=int(trace.data_ptr()))
    return blk, door, st, trace, ep


def _respond(door, seq, rows, fill=0.0):
    base = door.base + door.layout.resp_slot_off(seq)
    if fill:
        n = rows * door.layout.hidden
        src = torch.full((n,), fill, dtype=torch.float32)  # kept alive across the memmove
        ctypes.memmove(base, src.data_ptr(), n * 4)
    R.store_u64(base + door.layout.resp_trailer_off, rows)
    R.store_u64(base + door.layout.resp_trailer_off + 8, seq)
    R.store_u64(door.base + D.OFF_DONE, seq)


def _req(rows=4, hidden=64, topk=4):
    x = torch.zeros((rows, hidden), dtype=torch.bfloat16)
    ids = torch.full((rows, topk), -1, dtype=torch.int32)
    wt = torch.zeros((rows, topk), dtype=torch.float32)
    return x, ids, wt


def test_door_wait_of_an_empty_layer_is_deferred_and_settled_by_the_next_store(dsim):
    blk, door, st, trace, ep = _door_rig()
    ctl = torch.zeros(ops.DOOR_CTL_WORDS, dtype=torch.int64)
    rows = 4
    x, ids, wt = _req(rows)
    dst = torch.full((rows, 64), 7.0, dtype=torch.float32)
    # layer 0: store (credit: nothing pending), then the wait with zero cold lookups -> deferred, zeros, no DONE needed
    dsim.formhp_sim_door_store_credit(ep, x.data_ptr(), ids.data_ptr(), wt.data_ptr(), rows, 0, ctl.data_ptr(), 32)
    assert R.load_u64(door.base + D.OFF_REQ) == 1
    cold = torch.zeros(1, dtype=torch.int64)
    t0 = time.monotonic()
    dsim.formhp_sim_door_wait_copy_skip(ep, 0, rows, dst.data_ptr(), rows, 2, cold.data_ptr(), ctl.data_ptr(), 32)
    assert time.monotonic() - t0 < 0.1, "an empty layer must not spin on DONE"
    assert ctl.tolist() == [1, rows] and torch.count_nonzero(dst) == 0 and int(trace[0, gc.DOOR_SKIPPED]) == 1
    # layer 1: the poller answers seq 1 after 50 ms; the store must wait for it BEFORE it overwrites the slot / raises REQ = 2
    th = threading.Thread(target=lambda: (time.sleep(0.05), _respond(door, 1, rows)))
    th.start()
    t0 = time.monotonic()
    dsim.formhp_sim_door_store_credit(ep, x.data_ptr(), ids.data_ptr(), wt.data_ptr(), rows, 1, ctl.data_ptr(), 32)
    dt = time.monotonic() - t0
    th.join()
    assert dt >= 0.04, f"the store did not wait for the deferred DONE ({dt * 1e3:.1f} ms)"
    assert R.load_u64(door.base + D.OFF_REQ) == 2 and ctl.tolist()[0] == 0
    assert st.tolist()[D.C["FORMHP_DSTATE_ABORT"]] == 0
    # layer 1 has cold lookups: a real wait (and the response is copied)
    cold.fill_(2)
    th = threading.Thread(target=lambda: (time.sleep(0.02), _respond(door, 2, rows, fill=1.5)))
    th.start()
    dsim.formhp_sim_door_wait_copy_skip(ep, 1, rows, dst.data_ptr(), rows, 2, cold.data_ptr(), ctl.data_ptr(), 32)
    th.join()
    assert ctl.tolist()[0] == 0 and bool((dst == 1.5).all()) and int(trace[1, gc.DOOR_SKIPPED]) == 0
    assert st.tolist()[D.C["FORMHP_DSTATE_ABORT"]] == 0
    blk.close()


def test_the_last_layer_of_a_round_always_waits_on_the_door(dsim):
    blk, door, st, trace, ep = _door_rig(layers=4)
    ctl = torch.zeros(ops.DOOR_CTL_WORDS, dtype=torch.int64)
    rows = 4
    x, ids, wt = _req(rows)
    dst = torch.zeros((rows, 64), dtype=torch.float32)
    cold = torch.zeros(1, dtype=torch.int64)
    st[D.C["FORMHP_DSTATE_ROUND"]] = 0
    seq = 4  # layer 3 of round 0
    R.store_u64(door.base + D.OFF_DONE, seq - 1)
    dsim.formhp_sim_door_store_credit(ep, x.data_ptr(), ids.data_ptr(), wt.data_ptr(), rows, 3, ctl.data_ptr(), 32)
    th = threading.Thread(target=lambda: (time.sleep(0.03), _respond(door, seq, rows)))
    th.start()
    t0 = time.monotonic()
    dsim.formhp_sim_door_wait_copy_skip(ep, 3, rows, dst.data_ptr(), rows, 2, cold.data_ptr(), ctl.data_ptr(), 32)
    dt = time.monotonic() - t0
    th.join()
    assert dt >= 0.02 and ctl.tolist()[0] == 0 and int(trace[3, gc.DOOR_SKIPPED]) == 0
    assert st.tolist()[D.C["FORMHP_DSTATE_ABORT"]] == 0
    blk.close()


def test_a_deferred_door_wait_that_never_completes_aborts_by_name_and_stores_nothing(dsim):
    blk, door, st, trace, ep = _door_rig(deadline_ns=30_000_000)
    ctl = torch.tensor([1, 4], dtype=torch.int64)  # layer 0's DONE wait deferred, the poller never answers (heartbeat stands)
    x, ids, wt = _req(4)
    R.store_u64(door.base + D.OFF_REQ, 1)
    dsim.formhp_sim_door_store_credit(ep, x.data_ptr(), ids.data_ptr(), wt.data_ptr(), 4, 1, ctl.data_ptr(), 32)
    reason, _who, seq = D.decode_abort_word(st.tolist()[D.C["FORMHP_DSTATE_ABORT"]])
    assert reason == D.C["FORMHP_ABORT_DEADLINE_DONE"] and seq == 1
    assert R.load_u64(door.base + D.OFF_REQ) != 2, "an aborted settle must not publish the next request"
    blk.close()


def test_bind_window_off_on_a_cpu_tier_map_and_failed_selftest_keeps_always_wait(caplog):
    class Lib:
        def formhp_xchg_seat_ctl_words(self):
            return ops.SEAT_CTL_WORDS

        def formhp_door_ctl_words(self):
            return ops.DOOR_CTL_WORDS

    be = ops.CudaGraphBackend.__new__(ops.CudaGraphBackend)
    be.lib, be.stream_fn = Lib(), (lambda: 0)
    be.tier_skip, be.tier_skip_why = False, "not bound"
    assert be.bind_window(tier_of=torch.zeros((4, 12), dtype=torch.uint8), cold=torch.zeros(4, dtype=torch.int64)) is False
    assert not be.tier_skip and "cpu" in be.tier_skip_why


# ----------------------------------------------------------------------------------------------------------------------------------
# D2b: the pre-armed peer round (Basalt: the peer kernel runs before the host's graph) -- real kernel bodies (host sim), real peers
# ----------------------------------------------------------------------------------------------------------------------------------
os.environ.setdefault("TRITON_INTERPRET", "1")
import test_formhp_peergraph_1026 as tpg  # noqa: E402
from flliper.srt import formhp_peer_graph as pg  # noqa: E402


@pytest.fixture(scope="module")
def psim(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("psim") / "libformhp_xchg_sim.so")
    r = subprocess.run(["make", "-C", ops.CSRC_DIR, f"SIM_SO={out}", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    pg.check_abi(lib)
    lib.formhp_sim_peer_wait.argtypes = [pg.PeerEndpointC, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_peer_put.argtypes = [pg.PeerEndpointC, vp, i32, i32, i32]
    lib.formhp_sim_peer_arm_wait.argtypes = [pg.PeerEndpointC, vp, vp, vp, i32, i32, vp, vp, i32]
    lib._sim_path = out  # formhp-swapfix-1027: attach_prearmed loads a private copy per peer (tpg._private_lib)
    return lib


def test_soft_decline_table_matches_the_kernels(psim):
    psim.formhp_peer_soft_codes.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    buf = (ctypes.c_uint64 * 6)()
    assert psim.formhp_peer_soft_codes(buf, 6) == 6
    assert tuple(buf) == (pg.SOFT_REASON, pg.SOFT_ROWS, pg.SOFT_CHUNKS, pg.SOFT_CTRL, pg.SOFT_STOP, pg.ARM_WORDS)
    assert pg.soft_code(pg.soft_word(pg.SOFT_CTRL, 123)) == pg.SOFT_CTRL and pg.soft_code(gw.DRY_WORD) is None


class PrearmSimKernels(tpg.SimPeerKernels):
    """formhp-swapfix-1027: the pre-arm kernel's lock per INSTANCE, like tpg.SimPeerKernels' wait / put locks since 99539e23a --
    each peer runs on its own private copy of the sim library (``_peer_lib``), whose function statics are its own. 99539e23a made
    the wait / put locks per instance for exactly that, but this file still handed BOTH peers the one shared ``psim`` library: two
    peers then ran the same kernel function on one set of statics at once (FormhpPeerDeadline 'arrival wait ... expected seq N
    chunk 0 from peer seat 0' after 5 s, 5 of 7 runs on 2a4fa57d3 vs 0 of 7 on 2ea94822e, interleaved)."""

    def __init__(self, lib, ep, threads=(8, 16)):
        super().__init__(lib, ep, threads)
        self.ARM_LOCK = threading.Lock()

    def arm_wait(self, layer, h, ids, w, arm, started_dev):
        self.calls.append(("arm_wait", layer))
        with kernel_scope(), self.ARM_LOCK:
            self.lib.formhp_sim_peer_arm_wait(self.ep, h.data_ptr(), ids.data_ptr(), w.data_ptr(), int(h.shape[0]), layer, arm.data_ptr(),
                                              int(started_dev), self.threads[0])


from flliper.srt.formhp_graph_guard import kernel_scope  # noqa: E402


def _peer_lib(lib, tag):
    """One peer's private copy of the sim library (``tpg._private_lib``) with the pre-arm entry point typed as well."""
    plib = tpg._private_lib(lib, tag)
    plib.formhp_sim_peer_arm_wait.argtypes = [pg.PeerEndpointC, vp, vp, vp, i32, i32, vp, vp, i32]
    return plib


def attach_prearmed(lib, w, *, rows=None):
    out = {}
    for r, peer in w.world.peers.items():
        plib = _peer_lib(lib, r)  # formhp-swapfix-1027: one private library per peer, like its own card
        gr = pg.FormhpPeerGraphRuntime(peer, kernels_factory=lambda ep, _l=plib: PrearmSimKernels(_l, ep, (8, 16)), rows=rows,
                                       prearm=True)
        gr.classify = (lambda layer, ids, _g=gr: tpg.ref_classify(_g, layer, ids))
        gr.peer.experts = as_device_kernel(gr.peer.experts)
        assert gr.prearm_capable
        ok, why = gr.prearm_selftest()
        assert ok, why
        gr.prearm_ok = True
        peer.graph = gr
        out[r] = gr
    return out


def test_selftest_releases_the_idle_spin_and_consumes_nothing(psim, world, fabric_window_pointers):
    w = world()
    peer = w.world.peers[min(w.world.peers)]
    gr = pg.FormhpPeerGraphRuntime(peer, kernels_factory=lambda ep: PrearmSimKernels(psim, ep, (8, 16)), prearm=True)
    gr.classify = (lambda layer, ids, _g=gr: tpg.ref_classify(_g, layer, ids))
    ok, why = gr.prearm_selftest()
    assert ok, why
    assert pg._mirror_load(gr.started_ptr) == 0 and gr.state.abort_word() == 0 and peer._cursor.round == 0


def test_prearmed_rounds_serve_decode_and_decline_other_programs_unconsumed(psim, world, fabric_window_pointers):
    w = world(kind="swiglu")
    grs = attach_prearmed(psim, w)
    for T in (3, 3, 3, 3):  # the first round arms classically (no prediction yet), the rest are pre-armed
        w.forward(T)
    for T in (2, 2, 6, 3, 3):  # a new row count, a prefill-size window (no graph), back to 3
        w.forward(T)
    assert not w.world.errors
    for gr in grs.values():
        assert gr.prearmed >= 4, (gr.prearmed, gr.soft_declines)
        assert gr.soft_declines["rows"] >= 2, gr.soft_declines  # 3 -> 2, 2 -> 6 (and 6 -> 3 arms with 2: rows again)
        assert not gr.errors and gr.peer._cursor.broken is None
    t0 = time.monotonic()
    w.world.stop.set()
    for t in w.world.threads:
        t.join(5.0)
    assert time.monotonic() - t0 < 4.0 and not any(t.is_alive() for t in w.world.threads), "an idle pre-armed spin must leave on stop"
    for gr in grs.values():
        assert gr.soft_declines["stop"] >= 1


def test_a_control_record_published_while_armed_is_applied_before_layer_0(psim, world, fabric_window_pointers):
    w = world(swap_cfg=cw.hot_cfg())
    grs = attach_prearmed(psim, w)
    driver, parts = w.world.host.driver, w.world.host
    w.forward(3)
    w.forward(3)  # now every peer is armed for the next round
    rep = None
    for _ in range(4):
        cw._skewed_round(w)
        rep = driver.step()  # published while the peers' next round is already armed
        if rep is not None and rep.programs:
            break
    assert rep is not None and rep.programs
    w.forward(3)  # the armed graphs see the request AND the pending record: decline, apply, classic replay -- exact numbers
    w.forward(3)
    assert parts.control.acked() and cw._maps_equal(w)
    assert all(gr.soft_declines["ctrl"] >= 1 for gr in grs.values()), {r: g.soft_declines for r, g in grs.items()}
    assert not w.world.errors
    w.close()


def test_an_idle_armed_spin_is_released_and_the_next_round_arms_classically(psim, world, fabric_window_pointers):
    w = world()
    grs = attach_prearmed(psim, w)
    for gr in grs.values():
        gr.idle_release_s = 0.05
    w.forward(3)
    w.forward(3)
    time.sleep(0.4)  # no request: every armed spin is released as idle
    for gr in grs.values():
        assert gr.soft_declines["idle"] >= 1, gr.soft_declines
    w.forward(3)  # the classic arm serves it, exact
    w.forward(3)
    assert not w.world.errors and all(g.peer._cursor.broken is None for g in grs.values())


def test_a_soft_mirror_word_never_cuts_a_started_round(psim, world, fabric_window_pointers):
    """The in-round waits ignore a soft word (stop / idle): written while a round runs, it leaves that round intact."""
    w = world()
    grs = attach_prearmed(psim, w)
    w.forward(3)
    for gr in grs.values():
        gr.idle_release_s = 0.0
    h_rounds = []
    for layer in range(kit.L):
        if layer == 1:  # layer 0 consumed on both peers: now the soft STOP lands in their mirrors
            for gr in grs.values():
                pg._mirror_store(gr.mirror.ptr, pg.soft_word(pg.SOFT_STOP, 0))
        h = kit.make_h(w.host.round_no, layer, 3)
        ids, wt = kit.make_route(w.host.round_no, layer, 3)
        out = w.host.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
        ref = kit.dense_reference(w.W, layer, h, ids, wt)
        assert torch.equal(out.float(), ref.to(kit.DT).float()) or torch.equal(out.float(), ref), layer
    assert not w.world.errors


class _DonePrepare:
    """A peer swap data plane whose PREPARE copy-out is finished at once (the record kind is what this test is about)."""

    def __init__(self):
        self.jobs = []

    def prepare_async(self, cells, job):
        import types as _t

        self.jobs.append(int(job))
        h = _t.SimpleNamespace(job=int(job), error=None, done=threading.Event())
        h.done.set()
        return h


def test_a_prepare_published_while_armed_does_not_decline_the_round(psim, world, fabric_window_pointers):
    """formhp-bs6r3-1027 (formb84 FORMHP-PEERGRAPH ctrl_rate=0.39-0.46, arm_skipped=4713/4744, host pw_l0 4.2-4.6 ms): a cascade
    PREPARE changes no map -- the armed round serves the request, the record is applied at the next round start and acked."""
    import numpy as np

    from flliper.srt.layers.moe import formhp_control as fc

    w = world(swap_cfg=cw.hot_cfg())
    grs = attach_prearmed(psim, w)
    parts = w.world.host
    planes = {}
    for r, peer in w.world.peers.items():
        planes[r] = peer.control.data = _DonePrepare()
    w.forward(3)
    w.forward(3)  # every peer is armed for the next round
    base_armed = {r: g.prearmed for r, g in grs.items()}
    fp = fc.tier_map_digest(w.world.tier_maps["host"])
    parts.control.send(np.zeros((1, fc.CELL_WORDS), dtype=np.int32), fp, kind=fc.KIND_PREPARE, job=7)
    w.forward(3)  # the armed graphs see the request AND the pending PREPARE: no decline (before: soft_declines ctrl >= 1)
    w.forward(3)
    assert not w.world.errors
    for r, gr in grs.items():
        assert gr.soft_declines.get("ctrl", 0) == 0, gr.soft_declines
        assert gr.prearmed > base_armed[r], (gr.prearmed, base_armed[r])
        assert planes[r].jobs == [7] and w.world.peers[r].control.n_commits == 0
    assert parts.control.acked() and cw._maps_equal(w)
    w.close()
