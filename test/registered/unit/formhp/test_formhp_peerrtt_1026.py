"""formhp-peerrtt-1026: the shortened peer round trip -- kernel-level contracts (real kernel source over the host simulation).

C: the host's wait kernel awaits BOTH seats concurrently (thread 0 / thread 32) and still makes the verdict in seat order:
   * seat 0 answered, seat 1 silent  -> DEADLINE_DONE naming seat 1, nothing added;
   * seat 0 header contradicts, seat 1 silent -> PROTOCOL naming seat 0 at once (the silent seat's deadline is NOT waited out);
   * both silent -> DEADLINE naming seat 0 (the sequential kernel's choice);
   * both answered -> the rows of seat 0 + seat 1 in that order (bit-exact), at block sizes 1 / 3 / 7 (sequential fallback) and 64 (parallel).
D: the add is exact at unroll 1..5 / 512 threads (one pass over 4 rows).
A / B (the peer): the request copy is exact over several passes (rows 1..8, blocks of 1 / 7 / 64 / 256 threads); the wait kernel no longer
   raises the request-consumed flag, the put kernel does, AFTER the partial flag, with the use counter.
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
from flliper.srt.layers.moe import formhp_door as door
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.srt import formhp_peer_graph as pg
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

H = kit.H
vp, i32 = ctypes.c_void_p, ctypes.c_int32


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("sim") / "libformhp_xchg_sim.so")
    r = subprocess.run(["make", "-C", ops.CSRC_DIR, f"SIM_SO={out}", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    lib.formhp_sim_wait_add.argtypes = [ops.XchgEndpointC, vp, i32, i32, i32, i32]
    lib.formhp_sim_peer_wait.argtypes = [pg.PeerEndpointC, vp, vp, vp, i32, i32, i32]
    lib.formhp_sim_peer_put.argtypes = [pg.PeerEndpointC, vp, i32, i32, i32]
    return lib


class Win:
    """The host window + two peer windows as plain tensors; the test plays the two peers by hand (flags and rows written directly)."""

    def __init__(self, rows: int = 2, layers: int = 4):
        base = dict(host_rank=0, peers=(1, 2), hidden_size=H, top_k=4, layers_per_round=layers, max_decode_rows=4, window_bytes=1)
        probe = FormhpExchangeGeometry(**base)
        base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
        self.g = FormhpExchangeGeometry(**base)
        self.rows = rows
        n = max(self.g.required_host_window_bytes, self.g.required_peer_window_bytes) + 4096
        self.host = torch.zeros(n, dtype=torch.uint8)
        self.peers = [torch.zeros(n, dtype=torch.uint8), torch.zeros(n, dtype=torch.uint8)]
        self.state = torch.zeros(door.C["FORMHP_DSTATE_WORDS"], dtype=torch.int64)
        e = ops.XchgEndpointC()
        e.peer_win[0], e.peer_win[1] = self.peers[0].data_ptr(), self.peers[1].data_ptr()
        e.host_win = self.host.data_ptr()
        e.d_state = self.state.data_ptr()
        e.trace = None
        e.deadline_ns = 0
        e.layers_per_round = self.g.layers_per_round
        e.max_uses_per_window = self.g.max_uses_per_window
        e.peer_req_flag_off = self.g.peer_req_arrive_flag(0)
        e.peer_req_slot_off = self.g.peer_req_slot(0)
        e.peer_consumed_flag_off = self.g.peer_part_consumed_flag(0)
        for s in (0, 1):
            e.host_part_flag_off[s] = self.g.host_part_arrive_flag(s, 0)
            e.host_part_slot_off[s] = self.g.host_part_slot(s, 0)
        e.counter_base = 0
        e.hidden, e.topk, e.readback, e.probe_mask, e.part_bytes = H, 4, 1, 0, 4
        self.ep = e
        self.use = int(self.g.slot_use(0, 0, 0)) & 0xFFFFFFFF  # counter_base 0

    def answer(self, seat: int, value: float, *, seq: int = 0, flag: bool = True) -> None:
        base = self.g.host_part_slot(seat, 0)
        hdr = self.host[base: base + 16].view(torch.uint32)
        hdr[0], hdr[1], hdr[2], hdr[3] = seq, 0, 1, self.rows
        rows = self.host[base + 16: base + 16 + self.rows * H * 4].view(torch.float32)
        rows.fill_(value)
        if flag:
            f = self.g.host_part_arrive_flag(seat, 0)
            self.host[f: f + 4].view(torch.uint32)[0] = self.use

    def collect(self, sim, threads: int, deadline_ns: int, unroll: int = 2):
        self.ep.deadline_ns = deadline_ns
        total = torch.full((self.rows, H), 1.0)
        t0 = time.perf_counter()
        sim.formhp_sim_wait_add(self.ep, total.data_ptr(), self.rows, 0, unroll, threads)
        return total, time.perf_counter() - t0

    def verdict(self):
        wd = int(self.state[door.C["FORMHP_DSTATE_ABORT"]])
        return ((wd >> 56) & 0xFF, (wd >> 48) & 0xFF) if wd else None


@pytest.mark.parametrize("threads", [1, 3, 7, 64])
def test_both_seats_answered_sum_in_seat_order(sim, threads):
    w = Win()
    w.answer(0, 0.1)
    w.answer(1, 0.2)
    total, _ = w.collect(sim, threads, 1_000_000_000)
    expect = (torch.full((w.rows, H), 1.0) + torch.full((w.rows, H), 0.1)) + torch.full((w.rows, H), 0.2)
    assert torch.equal(total, expect) and w.verdict() is None


@pytest.mark.parametrize("threads", [1, 64])
def test_a_silent_seat_one_is_named_after_seat_zero_answered(sim, threads):
    w = Win()
    w.answer(0, 0.5)
    total, waited = w.collect(sim, threads, 40_000_000)
    assert 0.03 < waited < 2.0
    assert w.verdict() == (door.ABORT_DEADLINE_DONE, door.C["FORMHP_PARTICIPANT_PEER0"] + 1)
    assert torch.equal(total, torch.full((w.rows, H), 1.0)), "an aborted wait adds nothing"


@pytest.mark.parametrize("threads", [1, 64])
def test_both_silent_names_seat_zero(sim, threads):
    w = Win()
    total, waited = w.collect(sim, threads, 40_000_000)
    assert w.verdict() == (door.ABORT_DEADLINE_DONE, door.C["FORMHP_PARTICIPANT_PEER0"] + 0)
    assert torch.equal(total, torch.full((w.rows, H), 1.0))


@pytest.mark.parametrize("threads", [1, 64])
def test_a_contradicting_seat_zero_header_does_not_wait_out_the_silent_seats_deadline(sim, threads):
    w = Win()
    w.answer(0, 0.5, seq=77)  # seq != expected 0
    total, waited = w.collect(sim, threads, 5_000_000_000)
    assert w.verdict() == (door.ABORT_PROTOCOL, door.C["FORMHP_PARTICIPANT_PEER0"] + 0)
    assert waited < 2.0, f"the verdict of seat 0 must end the wait of seat 1 ({waited:.2f} s)"
    assert torch.equal(total, torch.full((w.rows, H), 1.0))


# D: the add pass reads the partials with up to 5 loads in flight per thread (one pass over 4 rows at the production 512 threads)
def test_the_unroll_ceiling_is_five_in_kernel_and_python():
    assert ops.XCHG_UNROLL_MAX == 5
    import re

    src = open(os.path.join(ops.CSRC_DIR, "formhp_xchg_kernels.cu")).read()
    assert re.search(r"#define FORMHP_XCHG_UNROLL_MAX 5\b", src)


@pytest.mark.parametrize("threads,unroll,rows", [(512, 5, 4), (512, 5, 8), (64, 5, 4), (7, 5, 3), (512, 1, 4)])
def test_the_add_is_exact_at_every_unroll_and_row_count(sim, threads, unroll, rows):
    w = Win(rows=rows)
    w.answer(0, 0.25)
    w.answer(1, 0.5)
    total, _ = w.collect(sim, threads, 1_000_000_000, unroll=unroll)
    expect = (torch.full((rows, H), 1.0) + torch.full((rows, H), 0.25)) + torch.full((rows, H), 0.5)
    assert torch.equal(total, expect) and w.verdict() is None


def test_an_unroll_above_the_ceiling_is_refused_by_the_launcher_contract():
    from flliper.srt.layers.moe.formhp_graph_ops import XCHG_CONTRACT_NAMES

    assert "UNROLL" in XCHG_CONTRACT_NAMES[1014] and "XCHG_UNROLL_MAX" in XCHG_CONTRACT_NAMES[1014]


class PeerWin:
    """One peer (seat 0): its own window (the host's request lands there) and the host window (its partial + consumed flag land there)."""

    def __init__(self, rows: int):
        self.w = Win(rows=rows)
        g = self.w.g
        self.own = torch.zeros_like(self.w.peers[0])
        e = pg.PeerEndpointC()
        e.own_win, e.host_win, e.d_state = self.own.data_ptr(), self.w.host.data_ptr(), self.w.state.data_ptr()
        e.abort_mirror = None
        e.trace = None
        e.deadline_ns = 1_000_000_000
        e.layers_per_round, e.max_uses_per_window = g.layers_per_round, g.max_uses_per_window
        e.req_flag_off, e.req_slot_off = g.peer_req_arrive_flag(0), g.peer_req_slot(0)
        e.host_consumed_flag_off = g.host_req_consumed_flag(0)
        e.host_part_flag_off, e.host_part_slot_off = g.host_part_arrive_flag(0, 0), g.host_part_slot(0, 0)
        e.counter_base, e.hidden, e.topk, e.readback, e.probe_mask, e.seat = 0, H, 4, 1, 255, 0
        e.part_bytes, e.src_bf16 = 4, 0
        self.ep = e
        self.rows = rows
        self.use = self.w.use

    def request(self):
        T, K = self.rows, 4
        h = (torch.arange(T * H, dtype=torch.float32).reshape(T, H) % 251 - 125).to(torch.bfloat16)
        ids = (torch.arange(T * K, dtype=torch.int32).reshape(T, K) * 7 + 3)
        wt = torch.arange(T * K, dtype=torch.float32).reshape(T, K) / 8 + 0.5
        base = self.w.g.peer_req_slot(0)
        hdr = self.own[base: base + 16].view(torch.uint32)
        hdr[0], hdr[1], hdr[2], hdr[3] = 0, 0, 1, T
        body = self.own[base + 16:]
        n_h, n_i = T * H * 2, T * K * 4
        body[:n_h].view(torch.bfloat16)[:] = h.reshape(-1)
        body[n_h: n_h + n_i].view(torch.int32)[:] = ids.reshape(-1)
        body[n_h + n_i: n_h + 2 * n_i].view(torch.float32)[:] = wt.reshape(-1)
        f = self.w.g.peer_req_arrive_flag(0)
        self.own[f: f + 4].view(torch.uint32)[0] = self.use
        return h, ids, wt

    def consumed(self) -> int:
        f = self.w.g.host_req_consumed_flag(0)
        return int(self.w.host[f: f + 4].view(torch.uint32)[0])

    def arrived(self) -> int:
        f = self.w.g.host_part_arrive_flag(0, 0)
        return int(self.w.host[f: f + 4].view(torch.uint32)[0])


@pytest.mark.parametrize("threads", [1, 7, 64, 256])
@pytest.mark.parametrize("rows", [1, 3, 4, 8])
def test_the_peer_request_copy_is_exact_over_every_pass_count_and_does_not_raise_consumed(sim, threads, rows):
    p = PeerWin(rows)
    h, ids, wt = p.request()
    h_out = torch.full((rows, H), 77, dtype=torch.bfloat16)
    ids_out = torch.full((rows, 4), -9, dtype=torch.int32)
    w_out = torch.full((rows, 4), -1.0)
    sim.formhp_sim_peer_wait(p.ep, h_out.data_ptr(), ids_out.data_ptr(), w_out.data_ptr(), rows, 0, threads)
    assert torch.equal(h_out, h) and torch.equal(ids_out, ids) and torch.equal(w_out, wt)
    assert int(p.w.state[door.C["FORMHP_DSTATE_ABORT"]]) == 0
    assert p.consumed() == 0, "B: the wait kernel no longer raises the request-consumed flag"


@pytest.mark.parametrize("threads", [1, 64, 512])
def test_the_put_raises_consumed_after_the_partial_with_the_use_counter(sim, threads):
    p = PeerWin(4)
    p.request()
    h_out = torch.zeros((4, H), dtype=torch.bfloat16)
    ids_out = torch.zeros((4, 4), dtype=torch.int32)
    w_out = torch.zeros((4, 4))
    sim.formhp_sim_peer_wait(p.ep, h_out.data_ptr(), ids_out.data_ptr(), w_out.data_ptr(), 4, 0, 64)
    part = torch.arange(4 * H, dtype=torch.float32).reshape(4, H) * 0.5
    sim.formhp_sim_peer_put(p.ep, part.data_ptr(), 4, 0, threads)
    base = p.w.g.host_part_slot(0, 0)
    assert p.arrived() == p.use and p.consumed() == p.use
    assert list(p.w.host[base: base + 16].view(torch.uint32)) == [0, 0, 1, 4]
    assert torch.equal(p.w.host[base + 16: base + 16 + 4 * H * 4].view(torch.float32).reshape(4, H), part)


def test_an_aborted_round_puts_no_partial_and_no_consumed_flag(sim):
    p = PeerWin(2)
    p.request()
    p.w.state[door.C["FORMHP_DSTATE_ABORT"]] = 1  # sticky abort: the wait drains, the put returns at once
    part = torch.ones((2, H))
    sim.formhp_sim_peer_put(p.ep, part.data_ptr(), 2, 0, 64)
    assert p.arrived() == 0 and p.consumed() == 0


# ---------------------------------------------------------------------------------------------------------------------------
# G: decode partials in bf16 (the experts' own precision)
# ---------------------------------------------------------------------------------------------------------------------------
def _bf16_values(rows, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, H, generator=g) * 3).to(torch.bfloat16)  # what the Marlin call returns


def test_decode_partial_dtype_rule_follows_decode_partial_bytes_and_leaves_prefill_alone():
    def geo(pre, dec):
        base = dict(host_rank=0, peers=(1, 2), hidden_size=H, top_k=4, max_decode_rows=4, prefill_sub_chunk_rows=8, buffer_depth=2,
                    layers_per_round=4, window_bytes=1, prefill_partial_bytes=pre, decode_partial_bytes=dec)
        probe = FormhpExchangeGeometry(**base)
        base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
        return FormhpExchangeGeometry(**base)

    g = geo(2, 2)
    assert g.partial_dtype(4, 1) == torch.bfloat16 and g.partial_dtype(1, 1) == torch.bfloat16 and g.partial_dtype(5, 1) == torch.bfloat16
    assert geo(4, 2).partial_dtype(4, 1) == torch.bfloat16 and geo(4, 2).partial_dtype(5, 1) == torch.float32
    assert geo(2, 4).partial_dtype(4, 1) == torch.float32 and geo(2, 4).partial_dtype(5, 1) == torch.bfloat16
    assert geo(4, 4).partial_dtype(4, 1) == torch.float32
    assert g.part_chunk_bytes == geo(4, 4).part_chunk_bytes, "the slot stays fp32-sized: no window change"
    from flliper.srt.layers.moe.formhp_exchange import FormhpShapeMismatch

    with pytest.raises(FormhpShapeMismatch):
        geo(2, 3)


@pytest.mark.parametrize("threads,unroll,rows", [(1, 1, 3), (7, 3, 3), (64, 5, 4), (512, 5, 4), (512, 5, 8), (512, 1, 2)])
def test_host_wait_adds_bf16_partials_bit_identically_to_the_fp32_wire(sim, threads, unroll, rows):
    """The same two bf16-origin partials through the fp32 wire (part_bytes 4) and the bf16 wire (part_bytes 2): the fp32 totals are equal
    bit for bit and equal to (total + p0.float()) + p1.float() in that order."""
    a, b = _bf16_values(rows, 1), _bf16_values(rows, 2)
    totals = {}
    for pb in (4, 2):
        w = Win(rows=rows)
        w.ep.part_bytes = pb
        for seat, part in ((0, a), (1, b)):
            base = w.g.host_part_slot(seat, 0)
            hdr = w.host[base: base + 16].view(torch.uint32)
            hdr[0], hdr[1], hdr[2], hdr[3] = 0, 0, 1, rows
            if pb == 4:
                w.host[base + 16: base + 16 + rows * H * 4].view(torch.float32)[:] = part.float().reshape(-1)
            else:
                w.host[base + 16: base + 16 + rows * H * 2].view(torch.bfloat16)[:] = part.reshape(-1)
            f = w.g.host_part_arrive_flag(seat, 0)
            w.host[f: f + 4].view(torch.uint32)[0] = w.use
        total, _ = w.collect(sim, threads, 1_000_000_000, unroll=unroll)
        assert w.verdict() is None
        totals[pb] = total
    expect = (torch.full((rows, H), 1.0) + a.float()) + b.float()
    assert torch.equal(totals[4], expect) and torch.equal(totals[2], expect)


@pytest.mark.parametrize("wire,src_bf16", [(2, True), (2, False), (4, True), (4, False)])
@pytest.mark.parametrize("threads", [1, 64, 512])
def test_peer_put_writes_the_wire_dtype_from_either_source_exactly(sim, wire, src_bf16, threads):
    rows = 4
    p = PeerWin(rows)
    p.ep.part_bytes, p.ep.src_bf16 = wire, int(src_bf16)
    p.request()
    h_out = torch.zeros((rows, H), dtype=torch.bfloat16)
    ids_out = torch.zeros((rows, 4), dtype=torch.int32)
    w_out = torch.zeros((rows, 4))
    sim.formhp_sim_peer_wait(p.ep, h_out.data_ptr(), ids_out.data_ptr(), w_out.data_ptr(), rows, 0, 64)
    bf = _bf16_values(rows, 5)
    part = bf.contiguous() if src_bf16 else bf.float().contiguous()
    sim.formhp_sim_peer_put(p.ep, part.data_ptr(), rows, 0, threads)
    base = p.w.g.host_part_slot(0, 0)
    assert list(p.w.host[base: base + 16].view(torch.uint32)) == [0, 0, 1, rows]
    if wire == 2:
        got = p.w.host[base + 16: base + 16 + rows * H * 2].view(torch.bfloat16).reshape(rows, H)
        assert torch.equal(got, bf)
    else:
        got = p.w.host[base + 16: base + 16 + rows * H * 4].view(torch.float32).reshape(rows, H)
        assert torch.equal(got, bf.float())
    assert p.arrived() == p.use and p.consumed() == p.use


@pytest.mark.parametrize("threads", [1, 64])
def test_the_fp32_to_bf16_wire_rounds_like_torch_for_arbitrary_values(sim, threads):
    rows = 4
    p = PeerWin(rows)
    p.ep.part_bytes, p.ep.src_bf16 = 2, 0
    p.request()
    g = torch.Generator().manual_seed(11)
    x = torch.randn(rows, H, generator=g) * 100
    x[0, :4] = torch.tensor([0.0, -0.0, 1e-38, 3.4e38])
    h_out = torch.zeros((rows, H), dtype=torch.bfloat16)
    ids_out = torch.zeros((rows, 4), dtype=torch.int32)
    w_out = torch.zeros((rows, 4))
    sim.formhp_sim_peer_wait(p.ep, h_out.data_ptr(), ids_out.data_ptr(), w_out.data_ptr(), rows, 0, 64)
    sim.formhp_sim_peer_put(p.ep, x.data_ptr(), rows, 0, threads)
    base = p.w.g.host_part_slot(0, 0)
    got = p.w.host[base + 16: base + 16 + rows * H * 2].view(torch.bfloat16).reshape(rows, H)
    assert torch.equal(got.view(torch.int16), x.to(torch.bfloat16).view(torch.int16))


def test_the_endpoints_carry_the_wire_dtype_and_refuse_a_bad_one_by_name():
    w = Win()
    assert ops.xchg_endpoint_violation(w.ep) is None
    w.ep.part_bytes = 3
    code, why = ops.xchg_endpoint_violation(w.ep)
    assert code == 1007 and "PART_BYTES" in why
    p = PeerWin(2)
    assert pg.peer_endpoint_violation(p.ep) is None
    p.ep.part_bytes = 8
    code, why = pg.peer_endpoint_violation(p.ep)
    assert code == 1029 and "PART_BYTES" in why
    p.ep.part_bytes, p.ep.src_bf16 = 2, 2
    assert pg.peer_endpoint_violation(p.ep)[0] == 1029


def test_the_eager_exchange_carries_decode_partials_in_bf16_with_the_same_total():
    """The eager reference (send_partial / collect_chunk) on a decode window: bf16 wire total == fp32 wire total, bit for bit."""
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2, plan_chunks
    from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric

    rows = 3
    totals = {}
    for dec in (4, 2):
        base = dict(host_rank=0, peers=(1, 2), hidden_size=H, top_k=4, max_decode_rows=4, prefill_sub_chunk_rows=8, buffer_depth=2,
                    layers_per_round=4, window_bytes=1, prefill_partial_bytes=4, decode_partial_bytes=dec)
        probe = FormhpExchangeGeometry(**base)
        base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
        geo = FormhpExchangeGeometry(**base)
        fabric = InProcessFabric()
        ex = {r: FormhpExchangeV2(FabricTransport(fabric, r), geo, r, dtype=torch.bfloat16) for r in (0, 1, 2)}
        plan = plan_chunks(rows, geo.prefill_sub_chunk_rows)
        parts = {1: _bf16_values(rows, 21), 2: _bf16_values(rows, 22)}
        for p_ in (1, 2):
            ex[p_].send_partial(parts[p_].float(), 0, 1, 0, plan.n_chunks)
        base0 = geo.host_part_slot(0, 0)
        wire_bytes = rows * H * (2 if dec == 2 else 4)
        tail = ex[0].window[base0 + 16 + wire_bytes: base0 + 16 + rows * H * 4]  # beyond the wire rows the fp32-sized slot stays untouched
        assert int(tail.to(torch.int64).sum()) == 0 and (dec == 2) == (tail.numel() > 0)
        total = torch.full((rows, H), 0.5)
        ex[0].collect_chunk(0, 1, 0, plan, total)
        totals[dec] = total
    assert torch.equal(totals[2], totals[4])


# ---------------------------------------------------------------------------------------------------------------------------
# F: the instrument (trace slots, legs, the split tool)
# ---------------------------------------------------------------------------------------------------------------------------
def test_trace_slots_are_in_the_generated_protocol_header_and_agree_everywhere():
    from flliper.srt import formhp_graphclock as gc

    assert door.emit_header() == open(door.header_path()).read(), "formhp_door_protocol.h is out of date (run --emit-header)"
    # formhp-fenster2-1027 (int2): FLAG_SEEN / FENCED are PEER-trace slots; the host exchange trace keeps peerpipe's seat stamps in 5 / 6 / 7
    assert (door.C["FORMHP_TRACE_FLAG_SEEN"], door.C["FORMHP_TRACE_FENCED"]) == (5, 7) and "FORMHP_TRACE_FLAG2_SEEN" not in door.C
    assert (door.C["FORMHP_TRACE_SEAT0_SEEN"], door.C["FORMHP_TRACE_SEAT1_SEEN"], door.C["FORMHP_TRACE_SEATS_STAMPED"]) == (5, 6, 7)
    assert (gc.SEAT_SEEN, gc.SEATS_STAMPED) == ((5, 6), 7) and (pg.T_FLAG_SEEN, pg.T_FENCED) == (5, 7)
    assert gc.LEG_TERMS == ("seat0", "seat1", "skew", "detect")
    assert door.C["FORMHP_TRACE_STRIDE"] == 8


def _peer_trace(layers=3, *, fine=True):
    """Peer trace rows [layers, 8] in ns: layer l starts at 1_000_000 * (l + 1); wait 200 us (flag seen at +190), hdr 4, copy 8, compute 80, put 16
    (payload+fence 9, read-back 7)."""
    rows = []
    for l in range(layers):
        t0 = 1_000_000 * (l + 1)
        we, fs, wo = t0, t0 + 190_000, t0 + 194_000
        ce = wo + 8_000
        se = ce + 80_000
        fe, rs = se + 9_000, se + 16_000
        r = [0] * 8
        r[0], r[1], r[2], r[3], r[4] = se, rs, we, wo, ce
        if fine:
            r[5], r[7] = fs, fe
        rows.append(r)
    return rows


def test_peer_segments_split_the_put_and_the_header_when_the_fine_stamps_exist():
    seg = pg.peer_segments(_peer_trace(), 3)
    assert seg is not None
    assert seg["hdr"] == [4.0] * 3 and seg["payload"] == [9.0] * 3 and seg["readback"] == [7.0] * 3
    assert seg["put"] == [16.0] * 3 and seg["copy"] == [8.0] * 3 and seg["compute"] == [80.0] * 3 and seg["turn"] == [104.0] * 3
    old = pg.peer_segments(_peer_trace(fine=False), 3)  # an older library: the coarse terms stay, the fine ones are empty
    assert old is not None and old["hdr"] == [] and old["payload"] == [] and old["readback"] == [] and old["turn"] == [104.0] * 3
    bad = _peer_trace()
    bad[1][7] = bad[1][1] + 5  # FENCED after REQ_STORED: out of order -> that layer's fine terms are dropped, never a negative number
    s2 = pg.peer_segments(bad, 3)
    assert s2 is not None and len(s2["payload"]) == 2 and all(v >= 0 for v in s2["readback"])


def _host_trace(layers=3, *, fine=True):
    rows = []
    for l in range(layers):
        t0 = 2_000_000 * (l + 1)
        se, fe, rs = t0, t0 + 6_000, t0 + 9_000  # put: payload+fence 6, read-back 3
        f0, f1, wo = rs + 120_000, rs + 128_000, rs + 133_000  # seat 0 answered at +120, seat 1 at +128, headers checked at +133
        r = [0] * 8
        r[0], r[1], r[2], r[3], r[4] = se, rs, rs + 50_000, wo, wo + 4_000
        if fine:  # the tier-skip wait's seat stamps (int2): seat 0 / seat 1 seen, the stamped word
            r[5], r[6], r[7] = f0, f1, 1
        rows.append(r)
    return rows


def test_host_legs_from_the_exchange_trace():
    from flliper.srt import formhp_graphclock as gc

    legs = gc.legs_from_trace(_host_trace(), 3)
    assert "put_pay" not in legs and "put_rb" not in legs  # no free host trace slot for the request put's split (int2)
    assert legs["seat0"] == [120.0] * 3 and legs["seat1"] == [128.0] * 3 and legs["skew"] == [8.0] * 3 and legs["detect"] == [5.0] * 3
    none = gc.legs_from_trace(_host_trace(fine=False), 3)
    assert all(v == [] for v in none.values())
    short = gc.legs_from_trace([[1, 2, 3, 4, 5]] * 3, 3)  # a 5-slot table (no fine stamps at all)
    assert all(v == [] for v in short.values())
    skipped = _host_trace()
    skipped[1][6] = 0  # seat 1 had no entries in layer 1 (not waited on): that layer has no seat legs
    s2 = gc.legs_from_trace(skipped, 3)
    assert len(s2["seat0"]) == 2 and len(s2["skew"]) == 2


def test_the_split_tool_joins_the_host_seat_round_trip_with_the_peers_own_turn(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("formhp_peerrtt_split", os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "devtools",
                                                                                           "formhp_peerrtt_split.py"))
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    log = tmp_path / "boot.log"
    log.write_text(
        "noise FORMHP-GRAPHCLOCK mentioned in prose only\n"
        "12:00:00 FORMHP-GRAPHCLOCK rank=0 samples=8 every=16 invalid=0 span_ms=40.0/41.0 host_tier_ms=2.80/3.00 peer_rtt_layer_us=140.0/150.0 "
        "put_pay_us=6.0/7.0 put_rb_us=3.0/4.0 seat0_us=138.0/148.0 seat1_us=120.0/130.0 skew_us=-18.0/9.0 detect_us=3.0/5.0 (legend a=b)\n"
        "12:00:00 FORMHP-PEERGRAPH rank=1 seat=0 rounds=128 turn_layer_us=100.0/110.0 hdr_us=2.0/3.0 copy_us=6.0/7.0 compute_layer_us=80.0/90.0 "
        "put_us=12.0/13.0 payload_us=8.0/9.0 readback_us=4.0/5.0\n"
        "12:00:00 FORMHP-PEERGRAPH rank=2 seat=1 rounds=128 turn_layer_us=90.0/95.0 hdr_us=2.0/3.0 copy_us=6.0/7.0 compute_layer_us=74.0/80.0 "
        "put_us=10.0/11.0 payload_us=7.0/8.0 readback_us=3.0/4.0\n")
    res = tool.split(tool.parse(str(log)))
    assert res["graphclock_lines"] == 1 and res["peer_rtt_layer_us"] == 140.0 and res["host_tier_layer_us"] == pytest.approx(2.8e3 / 48)
    r1, r2 = res["peers"]["1"], res["peers"]["2"]
    assert r1["extern_us"] == pytest.approx(38.0) and r2["extern_us"] == pytest.approx(30.0)
    assert r1["back_est_us"] == pytest.approx(4.0 / 2 + 3.0) and r1["hin_est_us"] == pytest.approx(38.0 - 5.0)
    assert res["extern_us_slowest_peer"] == pytest.approx(38.0)
    assert tool.main([str(log)]) == 0
