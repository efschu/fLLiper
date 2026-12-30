# SPDX-License-Identifier: Apache-2.0
"""formhp-v-1025: the REAL exchange kernel bodies (formhp_xchg_kernels.cu, unmodified) run on the CPU through the host simulation of the CUDA
primitives (formhp_host_sim.h: one block of N std::threads, std::atomic flags), against the REAL Python peers (``FormhpPeerRuntime`` threads over
the in-process fabric windows) and the Python door. No GPU. This pins the PROTOCOL logic of the new kernels that nothing else could pin:

  * wire format: the request the put kernel writes is unpacked correctly by the eager peers (header words, h / ids / w offsets, flags), the
    partials the peers send are read, summed in seat order and acknowledged by the wait+add kernel (consumed flags): the captured program equals
    the dense reference bit for bit over rounds, for block sizes / unroll factors that exercise every loop stride (1 thread ... 64 threads);
  * device-side seq / use arithmetic against the protocol (the kernel reads the round from d_state, not from Python);
  * abort paths: a silent peer = DEADLINE_DONE naming the seat; a header that contradicts the request = PROTOCOL naming the seat; neither adds
    rows; DRY (sentinel) = nothing written to any window, the wait returns at once.

What it does NOT pin: PTX memory ordering, PCIe / BAR1 behaviour, ld.cv / st.wt semantics, launch bounds -- the GPU smoke is for those.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_construct_wp11b as cw
from flliper.srt import formhp_graph_window as gw
from flliper.srt.formhp_graph_guard import HostSyncGuard, as_device_kernel
from flliper.srt.layers.moe import formhp_door as door
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.srt.layers.moe.formhp_transport import FabricTransport
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

L, E, K, H = kit.L, kit.E, kit.K, kit.H
vp, i32 = ctypes.c_void_p, ctypes.c_int32


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("sim") / "libformhp_xchg_sim.so")
    r = subprocess.run(["make", "-C", ops.CSRC_DIR, f"SIM_SO={out}", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    lib.formhp_sim_abi.argtypes = [ctypes.POINTER(ctypes.c_uint64), i32]
    buf = (ctypes.c_uint64 * 4)()
    assert lib.formhp_sim_abi(buf, 4) == 4
    assert tuple(buf) == (ctypes.sizeof(ops.XchgEndpointC), ops.XchgEndpointC.deadline_ns.offset, ops.XchgEndpointC.counter_base.offset,
                          ops.XCHG_UNROLL_MAX)
    lib.formhp_sim_put.argtypes = [ops.XchgEndpointC, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_wait_add.argtypes = [ops.XchgEndpointC, vp, i32, i32, i32, i32]
    return lib


@pytest.fixture(autouse=True)
def fabric_window_pointers(monkeypatch):
    monkeypatch.setattr(FabricTransport, "graph_window_ptr", lambda self, dst: int(self.fabric.windows[dst].data_ptr()), raising=False)


class SimGraphBackend(gw.ReferenceGraphBackend):
    """Exchange through the REAL kernel bodies (host-simulated), door + round through the reference."""

    def __init__(self, lib, exchange, cpu_tier, state, *, threads=(64, 64), unroll=2, deadline_ns=2_000_000_000):
        super().__init__(exchange, cpu_tier, state, deadline_s=10.0)
        self.lib, self.threads, self.unroll = lib, threads, unroll
        self.ep = ops.xchg_endpoint(exchange, state.ptr, deadline_ns=deadline_ns, readback=True)
        self.kernel_calls = []

    def put_request(self, layer, h, ids32, w32):
        self.kernel_calls.append(("put", layer))
        self.lib.formhp_sim_put(self.ep, h.data_ptr(), ids32.data_ptr(), w32.data_ptr(), int(h.shape[0]), layer, self.threads[0])

    def collect_peers(self, layer, total):
        self.kernel_calls.append(("wait_add", layer))
        assert total.dtype == torch.float32 and total.is_contiguous()
        self.lib.formhp_sim_wait_add(self.ep, total.data_ptr(), int(total.shape[0]), layer, self.unroll, self.threads[1])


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


def attach(sim, w, **kw):
    rt = w.host
    state = gw.GraphState("cpu")
    be = SimGraphBackend(sim, rt.exchange, rt.cpu_tier, state, **kw)
    rt.host_experts = as_device_kernel(rt.host_experts)
    graph = gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False)
    return graph, be, state


def check(w, out, layer, h, ids, wt):
    ref = kit.dense_reference(w.W, layer, h, ids, wt)
    assert torch.equal(out.float(), ref.to(kit.DT).float()) or torch.equal(out.float(), ref), layer


@pytest.mark.parametrize("threads,unroll", [((1, 1), 1), ((7, 5), 3), ((64, 64), 4), ((3, 64), 2)])
def test_the_real_kernels_equal_the_dense_reference_through_the_real_peers(sim, world, threads, unroll):
    w = world()
    graph, be, state = attach(sim, w, threads=threads, unroll=unroll)
    T = 3
    ins = [[(kit.make_h(r, l, T),) + kit.make_route(r, l, T) for l in range(L)] for r in range(3)]
    shared = [[kit.shared_out(w.W, h) for (h, _i, _w) in rnd] for rnd in ins]
    real_drain, graph.drain = graph.drain, (lambda force=False: None)  # the one-round-late stats drain is host work OUTSIDE the program
    with HostSyncGuard() as g:
        outs = [[graph.moe_forward(l, h, ids, wt, shared_out=shared[r][l]) for l, (h, ids, wt) in enumerate(rnd)] for r, rnd in enumerate(ins)]
    graph.drain = real_drain
    assert g.violations == [], g.summary()
    graph.stats.snapshot_async()
    snap = graph.drain(force=True)  # ... and it finds a clean device state: no abort, no error ids
    assert snap is not None and snap["err"] == 0 and snap["state"][gw.ST_ABORT] == 0
    for r in range(3):
        for l, (h, ids, wt) in enumerate(ins[r]):
            check(w, outs[r][l], l, h, ids, wt)
    assert [k for k, _ in be.kernel_calls] == ["put", "wait_add"] * (3 * L)
    assert w.host.round_no == 3 and state.round_value() == 3 and not w.world.errors


def test_the_window_is_bit_identical_to_the_eager_runtime_with_real_weights(sim, world):
    """'swiglu' experts: sums are order-sensitive; the kernel's seat-order add must reproduce the eager collect exactly."""
    res = {}
    for name in ("eager", "kernel"):
        w = world(kind="swiglu")
        if name == "kernel":
            graph, _be, _st = attach(sim, w)
            f = graph.moe_forward
        else:
            f = w.host.moe_forward
        o = []
        for rnd in range(2):
            for l in range(L):
                h = kit.make_h(rnd, l, 3)
                ids, wt = kit.make_route(rnd, l, 3)
                o.append(f(l, h, ids, wt, shared_out=kit.shared_out(w.W, h)))
        res[name] = o
    for a, b in zip(res["eager"], res["kernel"]):
        assert torch.equal(a, b)


def test_peers_see_the_exact_request_record_and_flags_the_eager_put_writes(sim, world):
    """Same window state after one layer through the kernel as after one through the eager put: header, payload bytes, arrive flag."""
    snaps = {}
    for name in ("eager", "kernel"):
        w = world()
        ex = w.host.exchange
        g = ex.geometry
        h = kit.make_h(0, 0, 3)
        ids, wt = kit.make_route(0, 0, 3)
        w.world.stop.set()  # peers off: only the host's puts land
        for t in w.world.threads:
            t.join(10.0)
        ids32, w32 = ids.to(torch.int32), wt.to(torch.float32)
        if name == "eager":
            for peer in sorted(g.peers):
                ex.place_request_chunk(peer, h, ids32, w32, 0, 0, 0, 1, deadline_s=1.0)
        else:
            graph, be, state = attach(sim, w)
            be.put_request(0, h, ids32, w32)
        snaps[name] = {p: bytes(w.world.fabric.windows[p][:g.peer_req_slot(0) + 16 + 3 * (H * 2 + K * 8)].numpy().tobytes()) for p in g.peers}
    assert snaps["eager"] == snaps["kernel"]


def test_dry_mode_writes_nothing_and_the_wait_returns_at_once(sim, world):
    w = world()
    graph, be, state = attach(sim, w)
    ex = w.host.exchange
    w.world.stop.set()
    for t in w.world.threads:
        t.join(10.0)
    before = {p: w.world.fabric.windows[p].clone() for p in ex.geometry.peers}
    state.arm_dry()
    h = kit.make_h(0, 0, 2)
    ids, wt = kit.make_route(0, 0, 2)
    be.put_request(0, h, ids.to(torch.int32), wt)
    total = torch.ones(2, H)
    t0 = time.perf_counter()
    be.collect_peers(0, total)
    assert time.perf_counter() - t0 < 1.0, "a drained wait must not spin to its deadline"
    assert all(torch.equal(before[p], w.world.fabric.windows[p]) for p in before)
    assert torch.equal(total, torch.ones(2, H)) and state.abort_word() == gw.DRY_WORD


def test_a_silent_peer_aborts_with_deadline_naming_the_seat_and_adds_nothing(sim, world):
    w = world()
    graph, be, state = attach(sim, w, deadline_ns=40_000_000)
    w.world.stop.set()
    for t in w.world.threads:
        t.join(10.0)
    h = kit.make_h(0, 0, 2)
    ids, wt = kit.make_route(0, 0, 2)
    be.put_request(0, h, ids.to(torch.int32), wt)
    total = torch.full((2, H), 5.0)
    t0 = time.perf_counter()
    be.collect_peers(0, total)
    waited = time.perf_counter() - t0
    assert 0.03 < waited < 2.0
    reason, who, seq = (lambda wd: ((wd >> 56) & 0xFF, (wd >> 48) & 0xFF, wd & ((1 << 48) - 1)))(state.abort_word())
    assert reason == door.ABORT_DEADLINE_DONE and who == door.C["FORMHP_PARTICIPANT_PEER0"] + 0 and seq == 0
    assert torch.equal(total, torch.full((2, H), 5.0))
    # sticky: later kernels drain, the round counter does not advance
    be.put_request(1, h, ids.to(torch.int32), wt)
    be.collect_peers(1, total)
    state.d_state[gw.ST_ROUND] = 0
    be.round_advance()
    assert state.round_value() == 0
    assert "deadline_done" in gw.describe_abort(state.abort_word())


def test_a_contradicting_partial_header_aborts_with_protocol_naming_the_seat(sim, world):
    w = world()
    graph, be, state = attach(sim, w, deadline_ns=2_000_000_000)
    ex = w.host.exchange
    g = ex.geometry
    h = kit.make_h(0, 0, 2)
    ids, wt = kit.make_route(0, 0, 2)
    be.put_request(0, h, ids.to(torch.int32), wt)
    flags = [g.host_part_arrive_flag(seat, 0) for seat in (0, 1)]
    t0 = time.time()
    while not all(ex._read_u32(f) != 0 for f in flags):  # the peers answered (their flags moved off the initial 0)
        assert time.time() - t0 < 5.0, "the peers never answered"
        time.sleep(0.001)
    base1 = g.host_part_slot(1, 0)
    ex.window[base1: base1 + 4].view(torch.uint32)[0] ^= 0x10  # seat 1's header seq no longer matches
    total = torch.zeros(2, H)
    be.collect_peers(0, total)
    wd = state.abort_word()
    reason, who = (wd >> 56) & 0xFF, (wd >> 48) & 0xFF
    assert reason == door.ABORT_PROTOCOL and who == door.C["FORMHP_PARTICIPANT_PEER0"] + 1
    assert torch.equal(total, torch.zeros(2, H)), "a contradicting header means NO rows are added"


def test_consumed_flags_are_raised_with_the_use_counter_after_the_rows_are_taken(sim, world):
    w = world()
    graph, be, state = attach(sim, w)
    ex = w.host.exchange
    g = ex.geometry
    T = 2
    for layer in range(3):
        h = kit.make_h(0, layer, T)
        ids, wt = kit.make_route(0, layer, T)
        graph.moe_forward(layer, h, ids, wt)
        use = ex._use(0, layer, 0)
        for peer in sorted(g.peers):
            assert int(w.world.fabric.windows[peer][g.peer_part_consumed_flag(0): g.peer_part_consumed_flag(0) + 4].view(torch.uint32)[0]) == use
            assert int(w.world.fabric.windows[peer][g.peer_req_arrive_flag(0): g.peer_req_arrive_flag(0) + 4].view(torch.uint32)[0]) == use


def test_boot_window_floor_lifts_the_baked_deadline_of_the_partial_wait(sim, world):
    """formhp-bootwindow-1220 (dflash): the partial-arrival deadline is a kernel argument of the captured graph (here
    40 ms); the floor word d_state[FORMHP_DSTATE_DEADLINE_NS] the host fills while its boot window stands is a deadline the wait never goes
    below. Device 20.12.: the first DFlash round after 12 s of cold kernel builds aborted the boot with "deadline_done raised by
    participant 4 at seq 0" (1 s). Mutant: without formhp_boot_floor in the kernel the silent peer aborts after ~40 ms here too."""
    w = world()
    graph, be, state = attach(sim, w, deadline_ns=40_000_000)
    w.world.stop.set()
    for t in w.world.threads:
        t.join(10.0)
    h = kit.make_h(0, 0, 2)
    ids, wt = kit.make_route(0, 0, 2)
    state.set_deadline_floor(400_000_000)                      # the boot window's floor: 0.4 s
    assert int(state.d_state[gw.ST_DEADLINE]) == 400_000_000 and state.floor_ns == 400_000_000
    be.put_request(0, h, ids.to(torch.int32), wt)
    total = torch.full((2, H), 5.0)
    t0 = time.perf_counter()
    be.collect_peers(0, total)
    waited = time.perf_counter() - t0
    assert waited >= 0.38, f"the floor did not lift the 40 ms deadline (waited {waited:.3f} s)"
    assert "deadline_done raised by participant" in gw.describe_abort(state.abort_word())   # a silent peer still ends, by name
    # the floor never lowers a deadline and 0 (no deadline) stays none: the C helper's rule, checked on the reference side
    assert gw.ST_DEADLINE == door.C["FORMHP_DSTATE_DEADLINE_NS"] == 7
