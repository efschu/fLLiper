# SPDX-License-Identifier: Apache-2.0
"""formhp-peerdev-1026: the device window of a Form B expert PEER (formhp_peer_graph.py + the peer kernels of formhp_xchg_kernels.cu).

CPU only. The REAL peer kernel bodies run through the host simulation of the CUDA primitives (formhp_host_sim.h: one block of N
std::threads, std::atomic flags) inside the REAL per-round program (``PeerRoundProgram``) and the REAL round driver
(``FormhpPeerGraphRuntime.serve_round``: header read, arm, wait with liveness / guard, verdict) of each peer thread of the in-process
world, against the eager host runtime and against the host's own simulated kernels. Pinned here:

  * wire format both ways (the eager host and the captured host read the device peer's partials, header and flags; the device peer reads
    their requests): every round equals the dense reference bit for bit, and with SwiGLU weights the device peer is bit-identical to the
    eager peer (same tier function on the same lanes, same seat-order sum);
  * prefill rounds (several chunks) and uncovered row counts DECLINE the graph and the eager loop serves them, interleaved with device
    rounds;
  * abort semantics by name: a silent host = FormhpPeerDeadline naming rank 0 and the layer; the board says the host is gone =
    FormhpPeerGone through the abort mirror long before the deadline; a rows-only header change = FormhpSequenceDisagreement; a foreign seq
    = FormhpHeaderMismatch; an out-of-range id = TierMapError after the round; every one poisons the cursor; DRY touches no window;
  * the ABI / contract tables of the .cu and Python agree both ways; ``classify_lookups`` (the WP15 Triton kernel, TRITON_INTERPRET) equals
    the tier map; the round program performs no host read; the FORMHP-PEERGRAPH instrument; the named eager fall-back of the wiring.

Not pinned (the GPU window's job, listed in the report): PTX ordering on BAR1 / pinned host memory, graph capture of Marlin + Triton on
the 3080, the real per-layer latency.
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
import subprocess
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_construct_wp11b as cw
from flliper.srt import formhp_graph_window as gw
from flliper.srt import formhp_peer_graph as pg
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_graph_guard import HostSyncGuard, as_device_kernel, kernel_scope
from flliper.srt.layers.moe import formhp_door as door
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.srt.layers.moe.formhp_exchange import (
    FormhpHeaderMismatch,
    FormhpPeerDeadline,
    FormhpPeerGone,
    plan_chunks,
)
from flliper.srt.layers.moe.formhp_tier_map import TierMapError
from flliper.srt.layers.moe.formhp_transport import FabricTransport
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

L, E, K, H = kit.L, kit.E, kit.K, kit.H
vp, i32 = ctypes.c_void_p, ctypes.c_int32
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
CU = os.path.join(REPO, "python", "flliper", "srt", "layers", "moe", "formhp_csrc", "formhp_xchg_kernels.cu")


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("sim") / "libformhp_xchg_sim.so")
    r = subprocess.run(["make", "-C", ops.CSRC_DIR, f"SIM_SO={out}", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    pg.check_abi(lib)
    lib.formhp_sim_peer_wait.argtypes = [pg.PeerEndpointC, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_peer_put.argtypes = [pg.PeerEndpointC, vp, i32, i32, i32]
    lib.formhp_sim_put.argtypes = [ops.XchgEndpointC, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_wait_add.argtypes = [ops.XchgEndpointC, vp, i32, i32, i32, i32]
    lib._sim_path = out  # formhp-peerrtt-1026: attach_peers loads a private copy per peer (separate function statics)
    return lib


import itertools as _it

_COPY_SEQ = _it.count()


def _private_lib(sim, tag):
    """A private copy of the simulation library for ONE peer: the sim's ``__shared__`` words are function statics, so two peers launching the
    same kernel function used to be serialised by a lock held for the WHOLE kernel including its spin. That lock deadlocked the harness
    whenever peer A raced one layer ahead and re-took it for wait(l+1) before peer B had entered wait(l): B (whose partial the host awaits)
    could never start, A spun for a request the host only sends after B's partial (seen as FormhpPeerDeadline at load). Each peer now has its
    own dlopen'd copy (own statics, own locks), like its own card."""
    import itertools
    import shutil

    # a UNIQUE file per copy: overwriting a path an earlier test still has mapped (the handle is never closed) would crash that mapping
    path = f"{sim._sim_path}.peer{tag}.{next(_COPY_SEQ)}.so"
    shutil.copy(sim._sim_path, path)
    lib = ctypes.CDLL(path)
    lib.formhp_sim_peer_wait.argtypes = [pg.PeerEndpointC, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_peer_put.argtypes = [pg.PeerEndpointC, vp, i32, i32, i32]
    return lib


@pytest.fixture(autouse=True)
def fabric_window_pointers(monkeypatch):
    monkeypatch.setattr(FabricTransport, "graph_window_ptr", lambda self, dst: int(self.fabric.windows[dst].data_ptr()), raising=False)


class SimPeerKernels:
    """The two peer kernels through the host simulation (unmodified bodies); a launch is a device kernel for the sync guard. The sim's
    ``__shared__`` words are function statics, so two launches of the SAME kernel (peer 1 and peer 2) are serialised per kernel function
    (a lock per function, never across functions: a peer spinning in its wait never blocks the other peer's put -- no artificial
    deadlock); different kernels run concurrently like blocks on two cards."""

    def __init__(self, lib, ep, threads=(8, 16)):
        self.lib, self.ep, self.threads = lib, ep, threads
        self.calls = []
        # per instance: one peer = one private library copy (see _private_lib), so its launches of one function are the only ones on its statics
        self.WAIT_LOCK = threading.Lock()
        self.PUT_LOCK = threading.Lock()

    def wait(self, layer, h, ids, w):
        assert h.dtype == torch.bfloat16 and ids.dtype == torch.int32 and w.dtype == torch.float32 and h.is_contiguous()
        self.calls.append(("wait", layer))
        with kernel_scope(), self.WAIT_LOCK:
            self.lib.formhp_sim_peer_wait(self.ep, h.data_ptr(), ids.data_ptr(), w.data_ptr(), int(h.shape[0]), layer, self.threads[0])

    def put(self, layer, partial):
        assert partial.dtype == torch.float32 and partial.is_contiguous()
        self.calls.append(("put", layer))
        with kernel_scope(), self.PUT_LOCK:
            self.lib.formhp_sim_peer_put(self.ep, partial.data_ptr(), int(partial.shape[0]), layer, self.threads[1])


_CLS_LOCK = threading.Lock()


def attach_peers(sim, w, *, threads=(8, 16), rows=None, triton=False, clock=None, **kw):
    """A device window on both peers of a test world (kernels: the host simulation; classify: the Triton kernel under the interpreter,
    serialised -- the interpreter is not re-entrant -- or the device-op twin)."""
    out = {}
    for r, peer in w.world.peers.items():
        plib = _private_lib(sim, r)
        gr = pg.FormhpPeerGraphRuntime(peer, kernels_factory=lambda ep, _l=plib: SimPeerKernels(_l, ep, threads), rows=rows,
                                       clock=clock(r) if clock else None, **kw)
        if triton:
            real = gr.classify

            def locked(layer, ids, _real=real):
                with _CLS_LOCK:
                    return _real(layer, ids)

            gr.classify = locked
        else:
            gr.classify = (lambda layer, ids, _g=gr: ref_classify(_g, layer, ids))
        gr.peer.experts = as_device_kernel(gr.peer.experts)
        peer.graph = gr
        out[r] = gr
    return out


def ref_classify(gr, layer, ids):
    """Device-op twin of ``classify_lookups(...)[my_tier]`` (no host read): the lane is the arena slot where the lookup is this tier's,
    -1 elsewhere; an out-of-range id is in no tier and sets the sticky err."""
    tm = gr.peer.tier_map
    flat = ids.reshape(-1).long()
    valid = (flat >= 0) & (flat < tm.num_experts)
    safe = flat.clamp(0, tm.num_experts - 1)
    cls = tm.classify(layer, safe.view(ids.shape), check=False)
    mine = cls.masks[gr.peer.my_tier] & valid.view(ids.shape)
    gr.ws.err.copy_(torch.maximum(gr.ws.err, (~valid).any().to(torch.int32).view(1)))
    return torch.where(mine, cls.local_slot.to(torch.int32), torch.full_like(ids, -1, dtype=torch.int32))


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


def wait_for(cond, timeout=20.0):
    t0 = time.monotonic()
    while not cond():
        if time.monotonic() - t0 > timeout:
            return False
        time.sleep(0.005)
    return True


def host_round(w, rnd, T, *, upto=L, ids_fix=None, rows_fix=None, seq_round_fix=None, collect_deadline=5.0):
    """The host side driven by hand through the host exchange (place + collect, zero host partial) -- the abort tests need a host that
    stops, lies about rows or seq, or sends a foreign id."""
    ex = w.world.exchanges[0]
    for layer in range(upto):
        n = rows_fix(layer) if rows_fix else T
        h = kit.make_h(rnd, layer, n).to(torch.bfloat16)
        ids, wt = kit.make_route(rnd, layer, n)
        ids32 = ids.to(torch.int32)
        if ids_fix:
            ids32 = ids_fix(layer, ids32)
        rr = seq_round_fix(layer) if seq_round_fix else rnd
        for peer in (1, 2):
            ex.place_request_chunk(peer, h, ids32, wt.float(), rr, layer, 0, 1)
        total = torch.zeros(n, H)
        ex.collect_chunk(rr, layer, 0, plan_chunks(n, ex.geometry.prefill_sub_chunk_rows), total, deadline_s=collect_deadline)


# ---------------------------------------------------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_abi_and_contract_tables_agree_both_ways(sim):
    pg.check_abi(sim)  # size, three offsets, threads, hdr word
    src = open(CU, encoding="utf-8").read()
    enum = {int(v): n for n, v in re.findall(r"FORMHP_PC_([A-Z_0-9]+)\s*=\s*(\d+)", src)}
    assert set(enum) == set(pg.PEER_CONTRACT_NAMES)
    for code, name in enum.items():
        assert pg.PEER_CONTRACT_NAMES[code].startswith(name + ":"), (code, name)
    body = src[src.index("static cudaError_t check_pep"):src.index("cudaError_t formhp_xchg_launch_peer_wait")]
    assert "cudaErrorInvalidValue" not in body
    assert f"#define FORMHP_PEER_DSTATE_HDR {pg.ST_HDR}" in src
    assert f"#define FORMHP_PEER_WAIT_THREADS {pg.WAIT_THREADS}" in src and f"#define FORMHP_PEER_PUT_THREADS {pg.PUT_THREADS}" in src


def test_endpoint_offsets_and_every_contract_violation_by_name(world):
    w = world()
    ex = w.world.exchanges[2]
    g = ex.geometry
    ep = pg.peer_endpoint(ex, 4096, mirror_ptr=8192, deadline_ns=10**9)
    seat = g.seat_of(2)
    assert seat == 1 and ep.seat == 1
    assert ep.own_win == ex.window.data_ptr() and ep.host_win == w.world.fabric.windows[0].data_ptr()
    assert (ep.req_flag_off, ep.req_slot_off) == (g.peer_req_arrive_flag(0), g.peer_req_slot(0))
    assert (ep.host_part_flag_off, ep.host_part_slot_off) == (g.host_part_arrive_flag(1, 0), g.host_part_slot(1, 0))
    assert ep.host_consumed_flag_off == g.host_req_consumed_flag(0)
    assert pg.peer_endpoint_violation(ep) is None
    cases = [
        (1021, lambda e: setattr(e, "d_state", None)),
        (1022, lambda e: setattr(e, "max_uses_per_window", 0)),
        (1023, lambda e: setattr(e, "hidden", 12)),
        (1024, lambda e: setattr(e, "host_part_slot_off", e.host_part_slot_off + 8)),
        (1025, lambda e: setattr(e, "own_win", e.own_win + 4)),
        (1026, lambda e: setattr(e, "req_flag_off", 2)),
        (1027, lambda e: setattr(e, "abort_mirror", 8196)),
        (1028, lambda e: setattr(e, "probe_mask", 6)),
    ]
    for code, mut in cases:
        e = pg.peer_endpoint(ex, 4096, mirror_ptr=8192, deadline_ns=10**9)
        mut(e)
        assert pg.peer_endpoint_violation(e)[0] == code, code
    with pytest.raises(Exception, match="host of this exchange"):
        pg.peer_endpoint(w.world.exchanges[0], 4096, deadline_ns=1)


def test_classify_lookups_is_the_tier_map_and_counts_err_until_reset():
    from flliper.srt.layers.moe import formhp_classify_kernel as ck

    tm = kit.make_tier_map(3)
    ws = ck.ClassifyWorkspace(4 * K, E, torch.device("cpu"))
    ck.reset_lookup_stats(ws)
    for layer in range(L):
        ids = torch.randint(0, E, (4, K), dtype=torch.int32)
        by = ck.classify_lookups(tm, layer, ids, ws)
        cls = tm.classify(layer, ids)
        for t in range(3):
            assert torch.equal(by[t], torch.where(cls.masks[t], cls.local_slot.to(torch.int32), torch.full_like(ids, -1))), (layer, t)
        assert torch.equal(by[3], torch.where(cls.masks[3], cls.cpu_row, torch.full_like(ids, -1)))
    assert int(ws.err[0]) == 0
    bad = torch.tensor([[0, E, 1]], dtype=torch.int32)
    by = ck.classify_lookups(tm, 0, bad, ws)
    assert int(ws.err[0]) == 1 and all(int(by[t][0, 1]) == -1 for t in range(4))
    ck.classify_lookups(tm, 1, torch.zeros((1, K), dtype=torch.int32), ws)
    assert int(ws.err[0]) == 1  # sticky across windows of the round
    ck.reset_lookup_stats(ws)
    assert int(ws.err[0]) == 0 and int(ws.counts.sum()) == 0


def _settled(pred, timeout=30.0):
    """The peer's round driver counts a round (``replays`` / ``rounds_served``) only AFTER its kernel thread left the last put kernel; the host
    already holds that partial by then, so a counter read right behind the host's last collect can land in the gap (flaky under load: the
    unchanged kernel failed ``replays == 3`` in 1 of 6 runs at load 18). Wait, bounded, for the counters instead of reading the gap."""
    t0 = time.time()
    while not pred() and time.time() - t0 < timeout:
        time.sleep(0.005)
    return pred()


# ---------------------------------------------------------------------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("threads,triton", [((8, 16), False), ((1, 1), False), ((5, 3), True)])
def test_device_peers_serve_the_eager_host_bit_exact(sim, world, threads, triton):
    w = world()
    grs = attach_peers(sim, w, threads=threads, triton=triton)
    for rnd in range(3):
        w.forward(3, rnd)  # checks every layer against the dense reference
    assert _settled(lambda: all(g.replays == 3 and g.declined == 0 for g in grs.values()) and all(p.rounds_served == 3 for p in w.world.peers.values()))
    assert all(g.replays == 3 and g.declined == 0 for g in grs.values())
    assert all(p.rounds_served == 3 for p in w.world.peers.values())
    assert all([c for c, _ in g.kernels.calls] == ["wait", "put"] * (3 * L) for g in grs.values())
    assert not w.world.errors


class SimHostBackend(gw.ReferenceGraphBackend):
    """The HOST's captured exchange through its real (simulated) kernels: both ends of every layer are kernels."""

    DONE_NS = 5_000_000_000            # how long it waits for a partner: a test whose partners compute a real model's experts on the processor says more

    def __init__(self, lib, exchange, cpu_tier, state):
        super().__init__(exchange, cpu_tier, state, deadline_s=10.0)
        self.lib = lib
        self.ep = ops.xchg_endpoint(exchange, state.ptr, deadline_ns=self.DONE_NS, readback=True)

    def put_request(self, layer, h, ids32, w32):
        self.lib.formhp_sim_put(self.ep, h.data_ptr(), ids32.data_ptr(), w32.data_ptr(), int(h.shape[0]), layer, 16)

    def collect_peers(self, layer, total):
        self.lib.formhp_sim_wait_add(self.ep, total.data_ptr(), int(total.shape[0]), layer, 2, 16)


def test_device_peers_serve_the_captured_host_kernels(sim, world):
    w = world()
    grs = attach_peers(sim, w)
    rt = w.host
    state = gw.GraphState("cpu")
    be = SimHostBackend(sim, rt.exchange, rt.cpu_tier, state)
    rt.host_experts = as_device_kernel(rt.host_experts)
    graph = gw.FormhpGraphRuntime(rt, be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False)
    for rnd in range(3):
        for layer in range(L):
            h = kit.make_h(rnd, layer, 2)
            ids, wt = kit.make_route(rnd, layer, 2)
            out = graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))
            ref = kit.dense_reference(w.W, layer, h, ids, wt)
            assert torch.equal(out.float(), ref.to(kit.DT).float()) or torch.equal(out.float(), ref), (rnd, layer)
    assert _settled(lambda: all(g.replays == 3 for g in grs.values()))
    assert all(g.replays == 3 for g in grs.values()) and state.abort_word() == 0 and not w.world.errors


def test_device_peer_is_bit_identical_to_the_eager_peer_with_swiglu(sim, world):
    outs = {}
    for name in ("eager", "device"):
        w = world(kind="swiglu")
        if name == "device":
            attach_peers(sim, w)
        res = []
        for rnd in range(2):
            for layer in range(L):
                h = kit.make_h(rnd, layer, 4)
                ids, wt = kit.make_route(rnd, layer, 4)
                res.append(w.host.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h)))
        outs[name] = res
        assert not w.world.errors
    assert all(torch.equal(a, b) for a, b in zip(outs["eager"], outs["device"]))


def test_prefill_and_uncovered_rows_decline_to_the_eager_loop_interleaved(sim, world):
    w = world(sub_chunk=8)
    grs = attach_peers(sim, w, rows=(1, 3))
    # rnd 0: decode 3 rows (device); rnd 1: 2 rows (no graph -> eager); rnd 2: 20 rows = 3 chunks (prefill -> eager); rnd 3: 1 row (device)
    for rnd, T in enumerate((3, 2, 20, 1)):
        w.forward(T, rnd)
    assert _settled(lambda: all(g.replays == 2 and g.declined == 2 for g in grs.values()) and all(p.rounds_served == 4 for p in w.world.peers.values()))
    for g in grs.values():
        assert g.replays == 2 and g.declined == 2
    assert all(p.rounds_served == 4 for p in w.world.peers.values()) and not w.world.errors


# ---------------------------------------------------------------------------------------------------------------------------------------
# aborts by name
# ---------------------------------------------------------------------------------------------------------------------------------------
def _peer_errors(w, n=2):
    assert wait_for(lambda: len(w.world.errors) >= n), w.world.errors
    return w.world.errors


def test_a_silent_host_is_a_named_deadline_on_the_device(sim, world):
    w = world(deadline_s=0.4)
    grs = attach_peers(sim, w)
    host_round(w, 0, 3, upto=2)  # layers 0, 1 served; the host never sends layer 2
    errs = _peer_errors(w)
    for e in errs:
        assert isinstance(e, FormhpPeerDeadline) and e.counterparty == 0, e
        assert "layer 2 of round 0" in str(e) and "device window" in str(e)
    for r, g in grs.items():
        assert isinstance(w.world.peers[r]._cursor.broken, FormhpPeerDeadline)
        with pytest.raises(fw.FormhpEpochBroken):
            w.world.peers[r].serve_layer(0)


def test_a_deadline_with_the_request_present_afterwards_is_named_a_visibility_failure(sim, world):
    w = world()
    grs = attach_peers(sim, w)
    w.world.stop.set()
    for t in w.world.threads:
        t.join(10.0)
    gr, ex = grs[1], w.world.exchanges[1]
    g = ex.geometry
    st = [0] * 8
    st[gw.ST_ABORT] = door.abort_word(door.C["FORMHP_ABORT_DEADLINE_REQ"], door.C["FORMHP_PARTICIPANT_HOST"], 1)
    st[door.C["FORMHP_DSTATE_SEQ"]] = 1  # layer 1 of round 0
    gr._h_state.copy_(torch.tensor(st, dtype=torch.int64))
    with pytest.raises(FormhpPeerDeadline, match="really was silent"):
        gr._verdict(2, 0, None, 0.1)
    ex.window[g.peer_req_arrive_flag(0): g.peer_req_arrive_flag(0) + 4].view(torch.int32).fill_(ex._use(0, 1, 0))  # it DID land
    with pytest.raises(FormhpPeerDeadline, match="in-kernel visibility failure.*FLLIPER_FORMHP_PEER_GRAPH=0"):
        gr._verdict(2, 0, None, 0.1)


def test_host_declared_gone_by_the_board_releases_the_device_spin_through_the_mirror(sim, world):
    w = world(deadline_s=30.0)
    for r in (1, 2):
        w.world.exchanges[r].liveness = lambda rank, _t0=time.monotonic(): ("host pid 4242 is gone" if rank == 0 else None)
    attach_peers(sim, w)
    t0 = time.monotonic()
    host_round(w, 0, 2, upto=1)
    errs = _peer_errors(w)
    assert time.monotonic() - t0 < 10.0  # far below the 30 s deadline: the mirror ended the spin
    for e in errs:
        assert isinstance(e, FormhpPeerGone) and e.counterparty == 0 and "host pid 4242 is gone" in str(e), e


def test_a_rows_change_mid_round_is_a_sequence_disagreement(sim, world):
    w = world(deadline_s=5.0)
    attach_peers(sim, w)
    th = threading.Thread(target=lambda: _quiet(host_round, w, 0, 3, rows_fix=lambda l: 3 if l == 0 else 2, collect_deadline=1.0),
                          daemon=True)
    th.start()
    for e in _peer_errors(w):
        assert isinstance(e, fw.FormhpSequenceDisagreement) and "2 rows, the pass started with 3" in str(e), e
    th.join(10.0)  # the host side times out on its own (no thread outlives the test inside a torch call)


def test_a_foreign_seq_is_a_header_mismatch(sim, world):
    w = world(deadline_s=5.0)
    attach_peers(sim, w)
    th = threading.Thread(target=lambda: _quiet(host_round, w, 0, 2, seq_round_fix=lambda l: 0 if l == 0 else 7, collect_deadline=1.0),
                          daemon=True)
    th.start()
    for e in _peer_errors(w):
        assert isinstance(e, FormhpHeaderMismatch) and "expected seq 1 chunk 0" in str(e), e
    th.join(10.0)


def test_an_out_of_range_id_is_a_tier_map_error_after_the_round(sim, world):
    w = world(deadline_s=5.0)
    attach_peers(sim, w)

    def bad(layer, ids):
        if layer == 1:
            ids = ids.clone()
            ids[0, 0] = E
        return ids

    host_round(w, 0, 2, ids_fix=bad)  # the round completes (the foreign lookup is in no tier) ...
    for e in _peer_errors(w):  # ... and is refused right after it
        assert isinstance(e, TierMapError) and "outside 0.." in str(e), e


def _quiet(fn, *a, **k):
    try:
        fn(*a, **k)
    except Exception:  # noqa: BLE001 -- the host side of an abort test may time out; the peers' verdict is what is tested
        pass


def test_dry_touches_no_window_and_the_program_reads_nothing_on_the_host(sim, world):
    w = world()
    grs = attach_peers(sim, w)
    w.world.stop.set()
    for t in w.world.threads:
        t.join(10.0)
    # The drained waits zero-fill the ids, so every lane asks for expert 0: run the program of a (peer, layer) whose tier holds
    # expert 0, else the emulated experts have nothing to read (formhp-int19-1026: the balanced peer deal moved expert 0 of
    # layer 3 from peer1 to peer2 in this world -- the test picks the pair from the tables instead of pinning it).
    tier_of = w.boot.tables.tier_of
    rank, layer = next((int(tier_of[l][0]), l) for l in range(3, -1, -1) if int(tier_of[l][0]) in grs)
    gr = grs[rank]
    host_win = w.world.fabric.windows[0]
    before = host_win.clone()
    gr.state.arm_dry()
    prog = gr.programs[layer]
    with HostSyncGuard() as guard:
        prog.run()
    assert guard.violations == [], guard.summary()
    assert guard.kernel_reads > 0  # the emulated kernels / experts did real work
    assert torch.equal(host_win, before)  # no partial, no consumed flag, no arrival flag
    assert torch.count_nonzero(gr.h_buf[:3]) == 0  # drained waits zero-fill
    assert gr._h_state.tolist()[gw.ST_ABORT] & ((1 << 64) - 1) == gw.DRY_WORD


# ---------------------------------------------------------------------------------------------------------------------------------------
# instrument + wiring
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_peer_segments_arithmetic_and_refusals():
    T = []
    t = 1_000_000
    for _l in range(3):
        row = [0] * 8
        row[pg.T_WAIT_ENTER] = t
        row[pg.T_WAIT_OK] = t + 2_000      # 2 us wait
        row[pg.T_COPY_END] = t + 5_000     # 3 us copy
        row[pg.T_STORE_ENTER] = t + 85_000  # 80 us compute
        row[pg.T_REQ_STORED] = t + 90_000  # 5 us put
        T.append(row)
        t += 100_000                       # next request seen 10 us after the flag (+ its wait)
    seg = pg.peer_segments(T, 3)
    assert seg["turn"] == [88.0] * 3 and seg["compute"] == [80.0] * 3 and seg["put"] == [5.0] * 3 and seg["copy"] == [3.0] * 3
    assert seg["host_turn"] == [12.0, 12.0] and seg["wait"] == [2.0] * 3
    assert seg["span"] == [pytest.approx((T[2][pg.T_REQ_STORED] - T[0][pg.T_WAIT_OK]) / 1e6)]
    T[1][pg.T_COPY_END] = 0
    assert pg.peer_segments(T, 3) is None
    T[1][pg.T_COPY_END] = T[1][pg.T_STORE_ENTER] + 1
    assert pg.peer_segments(T, 3) is None


def test_the_peergraph_line_from_a_live_world(sim, world):
    w = world()
    lines = []
    attach_peers(sim, w, clock=lambda r: pg.PeerGraphClock(L, "cpu", rank=r, seat=r - 1, every=1, per_line=2, emit=lines.append))
    for rnd in range(4):
        w.forward(2, rnd)
    assert wait_for(lambda: len(lines) >= 4)
    vals = pg_line(lines[0])
    assert vals["samples"] == "2" and vals["rows"] == "2" and vals["invalid"] == "0"
    assert float(vals["turn_layer_us"].split("/")[0]) > 0 and float(vals["span_ms"].split("/")[0]) > 0
    assert set(vals) >= {"wall_ms", "compute_layer_us", "put_us", "copy_us", "host_turn_us", "wait_layer_us", "arm_us", "replays"}


def pg_line(line):
    assert line.startswith("FORMHP-PEERGRAPH ")
    return dict(kv.split("=", 1) for kv in line.split()[1:])


def test_attach_falls_back_by_name_and_attaches_on_success(sim, world, caplog):
    w = world()
    peer = w.world.peers[1]

    with caplog.at_level(logging.WARNING, logger="flliper.formhp.peergraph"):
        gr, why = pg.attach_peer_graph(peer, device="cpu", lib=_AbiLib(drift=True))
    assert gr is None and peer.graph is None and why.startswith("kernels: ") and "ABI drift" in why
    assert any(pg.FALLBACK_TAG in r.message and "(kernels)" in r.message and "peer rank 1" in r.message for r in caplog.records)
    with caplog.at_level(logging.INFO, logger="flliper.formhp.peergraph"):
        gr, why = pg.attach_peer_graph(peer, device="cpu", lib=sim, rows=(2,), kernels_factory=lambda ep: SimPeerKernels(sim, ep))
    assert why is None and peer.graph is gr and gr.rows == (2,) and not gr.graphs  # CPU: no capture, the program runs eagerly
    assert any(r.message.startswith("FORMHP-PEERGRAPH ON rank 1 seat 0") for r in caplog.records)
    with pytest.raises(pg.FormhpPeerGraphRefused, match="outside 1..4"):
        pg.peer_graph_rows(4, "2,9")
    assert pg.peer_graph_rows(4, "") == (1, 2, 3, 4) and pg.peer_graph_rows(4, "4, 1") == (1, 4)


class _AbiLib:
    """A library whose peer ABI drifted (the loader must refuse it, the wiring must fall back by name)."""

    def __init__(self, drift):
        self.drift = drift

        def abi(buf, n):
            want = pg.abi_expected()
            for i in range(7):
                buf[i] = want[i] + (1 if drift and i == 0 else 0)
            return 7

        self.formhp_peer_abi = _CFn(abi)


class _CFn:
    def __init__(self, fn):
        self.fn, self.argtypes, self.restype = fn, None, None

    def __call__(self, *a):
        return self.fn(*a)
