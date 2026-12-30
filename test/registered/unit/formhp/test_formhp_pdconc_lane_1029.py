"""formhp-pdconc1b-lane-1029 -- stage 1b-L: a SECOND window lane for decode (layers/moe/formhp_lane.py).

Runs the REAL protocol modules (two host lane runtimes, two peers with two lane runtimes each and the lane-P thread, exchange v2
over the in-process fabric, the Python CPU door + poller, control tail with HostControl / PeerControl) under the WP11 tiny model.

Pinned here:
  (a) lane geometry: every offset of lane D lies behind lane P's slots, pull area and control tail, inside the grown window,
      16-byte aligned; nothing of lane P moves; the plan's booking covers the lane; the captured endpoints of lane D (host
      ``xchg_endpoint``, peer ``peer_endpoint``) address lane D while the control inbox offset of the peer's pre-armed kernel stays
      the same non-negative value as lane P's;
  (b) a lane-P round (prefill, thread B) and lane-D rounds (decode, thread A) are OPEN AT THE SAME TIME (decode rounds complete
      while the prefill round is open) and every output is BIT-IDENTICAL to the serial run and to the dense reference;
  (c) the CPU door counts lane-D rounds only: no ``submit_empty`` from lane P, the door's sequence numbers are dense over D;
  (d) a tier-map record is REFUSED while a lane-P round is open (publisher and HostControl gate, host map untouched), decode
      rounds keep running meanwhile, and after the P round it goes out, every peer applies it at a lane boundary (acked,
      fingerprints equal) and the next P and D rounds run on the NEW map (the old slot is removed from the peer arena);
  (e) switch off: no lane, the geometry / declaration / plan of before, key for key;
  (f) a lane that cannot be built on ONE rank is a named one-lane fallback on EVERY rank (group vote), the boot agrees and serves.
"""

from __future__ import annotations

import logging
import os
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import formhp_wp11_kit as kit
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_door as door
from flliper.srt.layers.moe import formhp_lane as fl
from flliper.srt.layers.moe.formhp_control import (
    ControlLayout,
    FormhpPublishMidRound,
    HostControl,
    PeerControl,
    apply_cells,
    geometry_with_control,
    tier_map_digest,
)
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

L, H, E, K = kit.L, kit.H, kit.E, kit.K
HOST, P1, P2 = kit.HOST, kit.P1, kit.P2
MAXC = 64


@pytest.fixture(autouse=True)
def _clean_lanes():
    fl.clear()
    yield
    fl.clear()


def p_geometry(sub_chunk=8, rows=4, depth=2, lane=True):
    g = geometry_with_control(kit.geometry(sub_chunk_rows=sub_chunk, max_decode_rows=rows, depth=depth), MAXC)
    return fl.geometry_with_lane(g, MAXC) if lane else g


class PtrFabricTransport(FabricTransport):
    """The fabric transport plus the device-visible window pointer the captured endpoints ask for."""

    def graph_window_ptr(self, dst):
        return int(self.fabric.windows[dst].data_ptr())


# ---------------------------------------------------------------------------------------------------------------------
# (a) geometry, offsets, window size, endpoints
# ---------------------------------------------------------------------------------------------------------------------
def test_lane_geometry_lies_behind_lane_p_and_inside_the_grown_window():
    g0 = p_geometry(lane=False)
    g = p_geometry()
    d = fl.lane_geometry(g, MAXC)
    assert fl.check_lane_layout(g, d, MAXC) is None
    # nothing of lane P moves: slots, flags, pull area and control tail are functions of the geometry, not of window_bytes
    for name in ("host_part_slot", "peer_req_slot"):
        assert getattr(g, name)(*((1, 1) if name == "host_part_slot" else (1,))) == \
            getattr(g0, name)(*((1, 1) if name == "host_part_slot" else (1,)))
    assert g.pull_depth == g0.pull_depth and ControlLayout.of(g, MAXC).base == ControlLayout.of(g0, MAXC).base
    lay = ControlLayout.of(g0, MAXC)
    assert d.lane_base >= lay.end and d.lane_base % fl.LANE_ALIGN == 0
    assert g.window_bytes == d.window_bytes == d.lane_end > g0.window_bytes
    assert fl.lane_extra_bytes(g0, MAXC) == g.window_bytes - g0.window_bytes
    # lane D: depth 1, its rows = lane P's decode rows, no pull area; every offset shifted by lane_base and 16 B aligned
    assert d.buffer_depth == 1 and d.max_decode_rows == d.prefill_sub_chunk_rows == g.max_decode_rows and d.pull_depth == 0
    plain = FormhpExchangeGeometry(**{f: getattr(d, f) for f in (
        "host_rank", "peers", "hidden_size", "top_k", "dtype_bytes", "max_decode_rows", "prefill_sub_chunk_rows", "buffer_depth",
        "layers_per_round", "window_bytes", "max_uses_per_window", "prefill_partial_bytes", "decode_partial_bytes")})
    for seat in (0, 1):
        assert d.host_part_slot(seat, 0) == d.lane_base + plain.host_part_slot(seat, 0)
        assert d.host_part_arrive_flag(seat, 0) == d.lane_base + plain.host_part_arrive_flag(seat, 0)
        assert d.host_part_slot(seat, 0) % 16 == 0
    assert d.peer_req_slot(0) == d.lane_base + plain.peer_req_slot(0) and d.peer_req_slot(0) % 16 == 0
    assert d.peer_req_arrive_flag(0) == d.lane_base and d.host_req_consumed_flag(0) == d.lane_base
    # a window that was not grown is refused by name
    assert "geometry_with_lane" in fl.check_lane_layout(g0, fl.lane_geometry(g0, MAXC), MAXC) or \
        fl.check_lane_layout(g0, fl.lane_geometry(g0, MAXC), MAXC).startswith("lane D")


def test_the_plan_books_the_lane_for_every_door_slot_up_to_64_rows():
    for rows in (8, 32, 48, 64):
        base = dict(host_rank=0, peers=(1, 2), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=rows,
                    prefill_sub_chunk_rows=2048, buffer_depth=2, layers_per_round=48, window_bytes=1,
                    prefill_partial_bytes=2, decode_partial_bytes=2)
        probe = FormhpExchangeGeometry(**base)
        base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
        g0 = geometry_with_control(FormhpExchangeGeometry(**base), 1024)
        assert 0 < fl.lane_extra_bytes(g0, 1024) <= fl.booked_bytes(), rows
    # the NF numbers: ~1 MiB per region at 48 rows
    assert fl.booked_bytes() < 2 * 2**20


def test_lane_exchange_shares_the_window_but_not_the_transport_and_its_endpoints_address_lane_d():
    from flliper.srt import formhp_peer_graph as pg
    from flliper.srt.layers.moe import formhp_graph_ops as go

    g = p_geometry()
    fabric = InProcessFabric()
    exs = {r: FormhpExchangeV2(PtrFabricTransport(fabric, r), g, r, dtype=kit.DT) for r in (HOST, P1, P2)}
    made = []

    def mk(r):
        t = PtrFabricTransport(fabric, r)
        made.append(t)
        return t

    ld = {r: fl.make_lane_exchange(exs[r], mk, max_cells=MAXC) for r in (HOST, P1, P2)}
    for r in (HOST, P1, P2):
        assert ld[r].window.data_ptr() == exs[r].window.data_ptr()
        assert ld[r].transport.inner is not exs[r].transport and ld[r].transport.inner in made
        assert fabric.windows[r].data_ptr() == exs[r].window.data_ptr()  # the lane did not register a fresh window
        assert isinstance(ld[r].geometry, fl.FormhpLaneGeometry) and ld[r].pull is False
    gd = ld[HOST].geometry
    ep = go.xchg_endpoint(ld[HOST], 64)
    assert ep.host_win == exs[HOST].window.data_ptr()  # the window base, the offsets carry the lane
    assert (ep.peer_win[0], ep.peer_win[1]) == (exs[P1].window.data_ptr(), exs[P2].window.data_ptr())
    assert ep.peer_req_slot_off == gd.peer_req_slot(0) >= gd.lane_base
    assert ep.host_part_slot_off[0] == gd.host_part_slot(0, 0) and ep.host_part_slot_off[1] == gd.host_part_slot(1, 0)
    assert max(gd.host_part_slot(1, 0) + gd.part_chunk_bytes - gd.lane_base,
               gd.peer_req_slot(0) + gd.req_chunk_bytes - gd.lane_base) <= gd.window_bytes - gd.lane_base
    pep = pg.peer_endpoint(ld[P1], 64, deadline_ns=10**9)
    assert pep.own_win == exs[P1].window.data_ptr() and pep.req_slot_off == gd.peer_req_slot(0)
    assert pep.host_part_slot_off == gd.host_part_slot(0, 0) and pg.peer_endpoint_violation(pep) is None
    assert go.xchg_endpoint_violation(ep) is None
    # the pre-armed kernel's control inbox offset (arm[0] >= 0 = checked) is lane P's -- valid relative to the SAME own_win
    ctl = PeerControl(fl.clone_exchange(exs[P1], mk), kit.make_tier_map(0), MAXC)
    assert 0 <= ctl.layout.inbox_flag < gd.lane_base
    # the boot self-tests' scratch windows (put+door, tail) cover lane D's offsets from their lowest one: a few KiB, not lane_base
    lay = door.MailboxLayout(max_rows=4, hidden=H, topk=K)
    dep = go.DoorEndpointC()
    dep.geom = go.GeomC(4, H, K, lay.nslot)
    dep.layers_per_round = L
    payload = 16 + 4 * H * 2 + 4 * K * 8
    for xe, lane in ((ep, True), (go.xchg_endpoint(exs[HOST], 0), False)):
        a = go._PutDoorScratch(xe, dep, lambda n: torch.zeros(int(n), dtype=torch.uint8), 4, round_no=3)
        assert a.peer[0].numel() < 64 * 1024 and (a.peer_lo >= gd.lane_base - 256) == lane and (a.peer_lo == 0) != lane
        lo, hi = a.peer[0].data_ptr(), a.peer[0].data_ptr() + a.peer[0].numel()
        assert lo <= a.xep.peer_win[0] + xe.peer_req_slot_off and a.xep.peer_win[0] + xe.peer_req_slot_off + payload <= hi
        assert lo <= a.xep.peer_win[0] + xe.peer_req_flag_off < hi and lo <= a.xep.peer_win[0] + xe.peer_consumed_flag_off < hi
        t = go._TailScratch(xe, dep, "cpu", rows=4, layer=0, want=(1, 1), cpu=False, gen=torch.Generator().manual_seed(1))
        host = t.t["host"]
        assert host.numel() < 64 * 1024
        for seat in (0, 1):
            off = t.xep.host_win + xe.host_part_slot_off[seat] - host.data_ptr()
            assert 0 <= off and off + 16 + 4 * H * 4 <= host.numel()
            assert host[off: off + 16].view(torch.int32).tolist()[1:] == [0, 1, 4]
            f = t.xep.host_win + xe.host_part_flag_off[seat] - host.data_ptr()
            assert 0 <= f < host.numel() and int(host[f: f + 4].view(torch.int32)[0]) != 0


class _Gather:
    def __init__(self, n=3):
        self.n, self.slots, self.barrier = n, {}, threading.Barrier(n)

    def for_rank(self, rank):
        def gather(obj):
            self.slots[rank] = obj
            self.barrier.wait(timeout=30)
            out = [self.slots[r] for r in range(self.n)]
            self.barrier.wait(timeout=30)
            return out

        return gather


class _DroppingTransport(FabricTransport):
    """A route that silently loses its payload (the failure the boot byte check must name)."""

    def put(self, dst, source_ptr, nbytes, offset=0):
        return None


@pytest.mark.parametrize("broken", [False, True])
def test_the_boot_byte_check_passes_on_a_working_lane_and_names_a_lost_payload_on_every_rank(broken):
    g = p_geometry()
    fabric = InProcessFabric()
    exs = {r: FormhpExchangeV2(FabricTransport(fabric, r), g, r, dtype=kit.DT) for r in (HOST, P1, P2)}
    mk = lambda r: (_DroppingTransport if (broken and r == HOST) else FabricTransport)(fabric, r)  # noqa: E731
    ld = {r: fl.make_lane_exchange(exs[r], mk, max_cells=MAXC) for r in (HOST, P1, P2)}
    gather = _Gather()
    res = {}
    ts = [threading.Thread(target=lambda r=r: res.__setitem__(r, fl.byte_check(ld[r], gather.for_rank(r)))) for r in (HOST, P1, P2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    if not broken:
        assert res == {HOST: None, P1: None, P2: None}
    else:
        assert len(set(res.values())) == 1 and res[HOST].startswith("lane byte check rank 1:") and "bytes differ" in res[HOST]
    gd = ld[HOST].geometry
    for r in (P1, P2):  # the checked bytes are zero again (the lane starts clean)
        assert int(exs[r].window[gd.peer_req_slot(0): gd.peer_req_slot(0) + fl.CHECK_BYTES].sum()) == 0
    assert int(exs[HOST].window[gd.host_part_slot(0, 0): gd.host_part_slot(0, 0) + fl.CHECK_BYTES].sum()) == 0


# ---------------------------------------------------------------------------------------------------------------------
# the lane rig: two host lane runtimes, two peers with two lanes each, the Python door, the control tail
# ---------------------------------------------------------------------------------------------------------------------
class RecDoorTier(fw.DoorCpuTier):
    """The Python door with the C++ door's DENSE rule switched on and every request recorded."""

    dense = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.seqs = []
        self.empty = []
        self.lock = threading.Lock()

    def submit(self, round_no, layer, h, slots, weights):
        with self.lock:
            self.seqs.append(door.door_seq(round_no, layer, self.layers_per_round))
        return super().submit(round_no, layer, h, slots, weights)

    def submit_empty(self, round_no, layer):
        with self.lock:
            self.empty.append(door.door_seq(round_no, layer, self.layers_per_round))
        return None


class SlowPrefillExperts:
    """A peer's tier experts; a prefill-size call sleeps (keeps the lane-P round open long enough to decode beside it)."""

    def __init__(self, apply, rows, sleep_s):
        self.inner = fw.ReferenceTierExperts(apply)
        self.rows, self.sleep_s = rows, sleep_s

    def __call__(self, layer, h, slots, weights):
        if int(h.shape[0]) > self.rows and self.sleep_s:
            time.sleep(self.sleep_s)
        return self.inner(layer, h, slots, weights)


class LaneRig:
    def __init__(self, *, lanes=True, sleep_s=0.004, control=True, sub_chunk=8, rows=4):
        self.geo = p_geometry(sub_chunk=sub_chunk, rows=rows, lane=lanes)
        self.W = kit.make_weights("exact")
        self.tmaps = {r: kit.make_tier_map(0) for r in (HOST, P1, P2)}
        self.arenas = {t: kit.Arena(t, self.tmaps[HOST], self.W) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU)}
        self.fabric = InProcessFabric()
        mk = lambda r: FabricTransport(self.fabric, r)  # noqa: E731
        self.ex = {r: FormhpExchangeV2(mk(r), self.geo, r, dtype=kit.DT) for r in (HOST, P1, P2)}
        self.exd = {r: fl.make_lane_exchange(self.ex[r], mk, max_cells=MAXC) for r in (HOST, P1, P2)} if lanes else {}
        self.ctl_ex = {r: fl.clone_exchange(self.ex[r], mk) for r in (HOST, P1, P2)} if lanes else dict(self.ex)
        self.stop = threading.Event()
        self.errors = []
        self.threads = []
        mb = door.BytesMailbox(door.MailboxLayout(max_rows=rows, hidden=H, topk=K))
        mirrors = fw.DoorAbortMirrors()
        self.door = RecDoorTier(mb, mirrors, layers_per_round=L, deadline_ns=20_000_000_000)
        cpu_apply = self.arenas[TIER_CPU].apply
        self.poller = fw.DoorCpuPoller(mb, mirrors, lambda layer, x, r, w: fw.reference_masked_partial(cpu_apply, layer, x, r, w),
                                       layers_per_round=L)
        self.cold_calls = 0

        def cold(layer, h, slots, w):
            self.cold_calls += 1
            return fw.reference_masked_partial(cpu_apply, layer, h, slots, w)

        hx = fw.ReferenceTierExperts(self.arenas[TIER_HOST].apply)
        kw = dict(cpu_tier=self.door, cold_wave=cold, deadline_s=20.0)
        self.rt_p = fw.FormhpHostRuntime(self.ex[HOST], self.tmaps[HOST], hx, **kw)
        self.rt_d = fw.FormhpHostRuntime(self.exd[HOST], self.tmaps[HOST], hx, **kw) if lanes else None
        self.lanes = fl.HostLanes(self.rt_p, self.rt_d, control_exchange=self.ctl_ex[HOST]) if lanes else None
        self.control = None
        if control:
            self.control = HostControl(self.ctl_ex[HOST], MAXC)
            if self.lanes is not None:
                self.control.gate = self.lanes.publish_block
                self.control.after_send = self.lanes.note_control_sent
            self.rt_p.after_layer0 = lambda: self.control.verify(deadline_s=20.0, block=False)
            if self.lanes is not None:
                self.lanes.share_hooks()
        self.peers = {}
        self.peer_lanes = {}
        for r, tier in ((P1, TIER_PEER1), (P2, TIER_PEER2)):
            experts = SlowPrefillExperts(self.arenas[tier].apply, self.geo.max_decode_rows, sleep_s)
            pc = PeerControl(self.ctl_ex[r], self.tmaps[r], MAXC) if control else None
            main = fw.FormhpPeerRuntime(self.exd[r] if lanes else self.ex[r], self.tmaps[r], tier, experts, deadline_s=20.0,
                                        control=pc)
            if lanes:
                side = fw.FormhpPeerRuntime(self.ex[r], self.tmaps[r], tier, experts, deadline_s=20.0, control=pc)
                self.peer_lanes[r] = fl.PeerLanes(main, side)
            self.peers[r] = main
            self._spawn(lambda p=main: p.serve_forever(self.stop.is_set))
        self._spawn(lambda: self.poller.run(self.stop.is_set))

    def _spawn(self, fn):
        def run():
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001
                self.errors.append(exc)

        t = threading.Thread(target=run, daemon=True)
        t.start()
        self.threads.append(t)

    def runtime_for(self, T):
        return self.lanes.runtime_for(T) if self.lanes is not None else self.rt_p

    def round(self, job, T, *, between=None, rt=None):
        """One forward (L windows) of job ``job`` with ``T`` rows; inputs depend on (job, layer) only."""
        rt = rt if rt is not None else self.runtime_for(T)
        outs = []
        for layer in range(L):
            h = kit.make_h(job, layer, T)
            ids, w = kit.make_route(job, layer, T)
            outs.append(rt.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(self.W, h)))
            if between is not None:
                between(layer)
        return outs

    def reference(self, job, T):
        out = []
        for layer in range(L):
            h = kit.make_h(job, layer, T)
            ids, w = kit.make_route(job, layer, T)
            out.append(kit.dense_reference(self.W, layer, h, ids, w).to(kit.DT))
        return out

    def close(self):
        self.stop.set()
        for t in self.threads:
            t.join(10.0)
        assert not self.errors, self.errors


def _eq(a, b):
    return all(torch.equal(x.float(), y.float()) for x, y in zip(a, b))


# ---------------------------------------------------------------------------------------------------------------------
# (b) + (c) prefill on thread B beside decode on thread A: open at the same time, bit-identical, the door counts D only
# ---------------------------------------------------------------------------------------------------------------------
def test_prefill_round_and_decode_rounds_are_open_together_bit_identical_and_the_door_counts_only_d():
    P_JOBS, T_P, T_D = (100, 101, 102), 20, 3
    # serial run (a fresh rig: identical construction): every job alone, in order
    serial = LaneRig(control=False)
    try:
        ser = {j: serial.round(j, T_P) for j in P_JOBS}
        d_ser = {j: serial.round(j, T_D) for j in range(8)}
    finally:
        serial.close()
    rig = LaneRig(control=False)
    got_p, got_d, beside = {}, {}, [0]
    errs = []
    done = threading.Event()

    def prefill():
        try:
            for j in P_JOBS:
                got_p[j] = rig.round(j, T_P)
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)
        finally:
            done.set()

    try:
        tb = threading.Thread(target=prefill, name="lane-p-host")
        tb.start()
        j = 0
        while not done.is_set() or j < 8:
            p_open = rig.lanes.is_open(fl.LANE_P)
            got_d[j] = rig.round(j % 8 if j >= 8 else j, T_D)
            if p_open and rig.lanes.is_open(fl.LANE_P):
                beside[0] += 1  # a whole decode round ran while the prefill round stayed open
            j += 1
            if j > 400:
                break
        tb.join(30)
        assert not errs, errs
        assert beside[0] >= 1, "no decode round completed while a prefill round was open"
        for jj in P_JOBS:
            assert _eq(got_p[jj], ser[jj]) and _eq(got_p[jj], rig.reference(jj, T_P)), jj
        for jj, outs in got_d.items():
            assert _eq(outs, d_ser[jj % 8] if jj >= 8 else d_ser[jj]) and _eq(outs, rig.reference(jj % 8 if jj >= 8 else jj, T_D))
        # (c) the door: lane P never submitted (not even the dense empty request), the D windows' seqs are dense from 1
        n_d = rig.rt_d.round_no
        assert rig.door.empty == []
        assert rig.door.seqs == list(range(1, n_d * L + 1))
        assert rig.rt_p.round_no == len(P_JOBS) and rig.cold_calls > 0  # lane P's cold experts went to the wave path
        # each lane counts its own rounds on both sides; the peers' lane-P thread served lane P
        for r in (P1, P2):
            assert rig.peers[r].round_no == n_d and rig.peer_lanes[r].rt[fl.LANE_P].round_no == len(P_JOBS)
        assert rig.lanes.stats["rounds_P"] == len(P_JOBS) and rig.lanes.stats["rounds_D"] == n_d
    finally:
        rig.close()


def test_one_lane_rig_sends_empty_door_requests_for_prefill_the_lane_rig_does_not():
    rig = LaneRig(lanes=False, control=False, sleep_s=0.0)
    try:
        rig.round(1, 20)
        rig.round(2, 3)
        assert len(rig.door.empty) == L  # the dense door of today: one empty request per prefill window
        assert rig.door.seqs == list(range(L + 1, 2 * L + 1))  # the decode round after it numbers on from the prefill round
    finally:
        rig.close()


# ---------------------------------------------------------------------------------------------------------------------
# (d) a tier-map record during an open lane-P round: refused, decode goes on, published after it and applied by every peer
# ---------------------------------------------------------------------------------------------------------------------
def _host_publish(rig, cells):
    """The publisher's order (HostTablePublisher.publish): boundary check, host map, record."""
    if rig.rt_p.next_layer != 0:
        raise FormhpPublishMidRound("mid round")
    apply_cells(rig.tmaps[HOST], cells)
    return rig.control.send(cells, tier_map_digest(rig.tmaps[HOST]))


def test_a_record_is_refused_while_a_prefill_round_is_open_and_applied_by_every_peer_after_it():
    rig = LaneRig(control=True, sleep_s=0.0)
    try:
        tm = rig.tmaps[HOST]
        e = int(np.flatnonzero(tm.tier_of[0].numpy() == TIER_PEER1)[0])
        old_slot = int(tm.slot_of[0, e])
        new_slot = kit.COUNTS[TIER_PEER1]  # unused so far
        ar = rig.arenas[TIER_PEER1]
        ar.rows[(0, new_slot)] = ar.rows[(0, old_slot)]
        cells = np.array([[0, e, TIER_PEER1, new_slot, -1]], np.int32)
        fp_before = tier_map_digest(tm)
        paused, resume = threading.Event(), threading.Event()
        res, errs = {}, []

        def between(layer):
            if layer == 1:
                paused.set()
                resume.wait(30)

        def prefill():
            try:
                res["p"] = rig.round(200, 20, between=between)
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        tb = threading.Thread(target=prefill)
        tb.start()
        assert paused.wait(30)
        # lane P is mid-round: every boundary view says so, the record is refused before anything changes
        assert rig.lanes.is_open(fl.LANE_P) and rig.rt_p.next_layer != 0 and rig.rt_d.next_layer != 0
        with pytest.raises(FormhpPublishMidRound):
            _host_publish(rig, cells)
        with pytest.raises(FormhpPublishMidRound, match="lane P has a round open"):
            rig.control.send(cells, fp_before)
        assert tier_map_digest(tm) == fp_before and rig.control.n_sent == 0
        # decode runs beside the paused prefill round, on the old map
        d1 = rig.round(300, 3)
        assert _eq(d1, rig.reference(300, 3))
        resume.set()
        tb.join(30)
        assert not errs, errs
        assert _eq(res["p"], rig.reference(200, 20))
        # now every lane is at its boundary: the record goes out, the next decode round's peers apply + ack it
        assert rig.rt_p.next_layer == 0
        _host_publish(rig, cells)
        d2 = rig.round(301, 3)
        assert rig.control.verify(deadline_s=20.0) is True
        for r in (P1, P2):
            assert tier_map_digest(rig.tmaps[r]) == tier_map_digest(tm) != fp_before
        # the old slot is gone: a peer still on the old map would fail; both lanes run on the new one
        del ar.rows[(0, old_slot)]
        p2 = rig.round(202, 20)
        d3 = rig.round(302, 3)
        assert _eq(d2, rig.reference(301, 3)) and _eq(p2, rig.reference(202, 20)) and _eq(d3, rig.reference(302, 3))
        assert rig.lanes.stats["publish_refused"] >= 1
    finally:
        rig.close()


def test_swap_step_and_kv_elastic_edits_are_locked_while_a_prefill_round_is_open():
    """Risk 6 (design section 4 #5): the swap cascade's step / tier-map publish and KV-elastic's fill_free / land do not run
    while a lane-P round is open -- the lockstep driver skips by name, a KV-elastic edit section blocks a lane round start."""
    from flliper.srt import formhp_kv_elastic as fke
    from flliper.srt.layers.moe.formhp_control import LockstepSwapDriver

    rig = LaneRig(control=True, sleep_s=0.0)
    try:
        drv = LockstepSwapDriver(executor=None, host_runtime=rig.rt_p, control=rig.control, publisher=None)
        paused, resume = threading.Event(), threading.Event()

        def between(layer):
            if layer == 1:
                paused.set()
                resume.wait(30)

        tb = threading.Thread(target=lambda: rig.round(400, 20, between=between))
        tb.start()
        assert paused.wait(30)
        assert drv.step() is None and drv.last_skip == "mid_round"  # executor untouched (None would raise)
        resume.set()
        tb.join(30)
        fl.install_host(rig.lanes)
        held, started = threading.Event(), threading.Event()
        release = threading.Event()

        @fke._lane_edit_section
        def edit():
            held.set()
            release.wait(30)

        te = threading.Thread(target=edit)
        te.start()
        assert held.wait(10)
        tp = threading.Thread(target=lambda: (rig.rt_p._lane_round_start(None), started.set(), rig.lanes.end(fl.LANE_P)))
        tp.start()
        time.sleep(0.05)
        assert not started.is_set()  # no lane round starts inside the map edit
        release.set()
        te.join(10)
        tp.join(10)
        assert started.is_set()
        fl.abort("side read failed (test)")
        ok, why = fl.ready()
        assert ok is False and "aborted: side read failed (test)" in why
    finally:
        rig.close()


def test_a_peer_lane_never_applies_a_record_while_its_other_lane_is_mid_round():
    """R-L3 on one peer, driven directly: lane D open -> lane P's apply defers; lane P's begin waits until lane D ends, then applies."""

    class Ctl:
        def __init__(self):
            self.flag, self.applied = 0, 0

        def pending(self):
            return self.flag > self.applied

        def apply_pending(self):
            n = self.flag - self.applied
            self.applied = self.flag
            return n

    class Rt:
        def __init__(self, ctl):
            self.control, self.exchange = ctl, type("X", (), {"window": None, "liveness": None})()

    ctl = Ctl()
    d, p = Rt(ctl), Rt(ctl)
    lanes = fl.PeerLanes(d, p, wait_s=0.001)
    assert lanes.begin(d)
    ctl.flag = 1
    assert lanes.apply_control(p) == 0 and ctl.applied == 0 and lanes.stats["deferred"] == 1
    started = threading.Event()
    t = threading.Thread(target=lambda: (lanes.begin(p), started.set()))
    t.start()
    time.sleep(0.05)
    assert not started.is_set() and ctl.applied == 0  # waits: the record must not be applied mid lane-D round
    lanes.end(d)
    t.join(5)
    assert started.is_set() and ctl.applied == 1 and lanes.is_open(fl.LANE_P) and lanes.stats["begin_waits"] == 1
    lanes.end(p)


# ---------------------------------------------------------------------------------------------------------------------
# (e) switch off / (f) named one-lane fallback / ready()
# ---------------------------------------------------------------------------------------------------------------------
def test_switch_off_is_the_path_before(monkeypatch):
    from flliper.srt import formhp_plan as fp

    monkeypatch.setenv(fl.ENV, "0")
    assert fl.enabled() is False and fl.booked_bytes() == 0 and fp.pdconc_lane_bytes() == 0
    ok, why = fl.ready()
    assert ok is False and fl.ENV in why
    g0 = geometry_with_control(kit.geometry(), MAXC)
    ex = FormhpExchangeV2(FabricTransport(InProcessFabric(), HOST), g0, HOST, dtype=kit.DT)
    decl = fw.formhp_declaration(kit.make_tier_map(0), ex)
    assert "pdconc_lane" not in decl
    rt = fw.FormhpHostRuntime(ex, kit.make_tier_map(0), fw.ReferenceTierExperts(lambda *a: None))
    assert rt.lanes is None and rt.lane_no_door is False and rt.next_layer == rt._cursor.next_layer == 0
    monkeypatch.setenv(fl.ENV, "1")
    assert fp.pdconc_lane_bytes() > 0
    d_on = fw.formhp_declaration(kit.make_tier_map(0), ex, lane_exchange=None, lane_on=True)
    assert d_on["pdconc_lane"] == {"on": False} and {k: v for k, v in d_on.items() if k != "pdconc_lane"} == decl


def test_vote_one_failing_rank_turns_the_lane_off_everywhere():
    votes = [None, "lane transport refused", None]
    gathered = [{"pdconc_lane_vote": v or ""} for v in votes]
    for r in range(3):
        why = fl.vote(lambda d: gathered, votes[r])
        assert why == "rank 1: lane transport refused"
    assert fl.vote(lambda d: [{"pdconc_lane_vote": ""}] * 3, None) is None


avx2 = pytest.importorskip("flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2")


@pytest.mark.skipif(not avx2.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")
@pytest.mark.parametrize("mode", ["on", "fallback", "off"])
def test_construct_rank_builds_the_lanes_or_falls_back_by_name_and_serves(mode, tmp_path, caplog, monkeypatch):
    import test_formhp_construct_nvfp4_wp11b as nv
    import test_formhp_construct_rank_wp11b as cr
    from flliper.srt import formhp_construct as fc

    monkeypatch.setenv(fl.ENV, "0" if mode == "off" else "1")
    boot = nv.make_boot(tmp_path)
    src = nv.SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    fabric = InProcessFabric()
    gather = cr.ThreadGather()
    roles = ("host", "peer1", "peer2")
    tier = {"host": TIER_HOST, "peer1": TIER_PEER1, "peer2": TIER_PEER2}
    parts, errors = {}, {}

    def go(rank):
        role = roles[rank]
        calls = [0]

        def make_transport(r):
            calls[0] += 1
            if mode == "fallback" and rank == 2 and calls[0] == 2:
                return None  # lane D's transport cannot be built on this one rank
            return FabricTransport(fabric, r)

        try:
            cpu_priv = None
            if role == "host":
                cpu_priv = {l: [cr.k.ExpertGGML(e.gu.clone(), e.down.clone(), e.sg, e.su, e.sd) for e in v] for l, v in cpu.items()}
            parts[rank] = fc.construct_rank(role, boot, cr.fake_moe_blocks(gpu[tier[role]]), make_transport=make_transport,
                                            gather=gather.for_rank(rank), cpu_arenas=cpu_priv, sub_chunk_rows=8,
                                            max_decode_rows=4, deadline_s=20.0, door_rows=4, swaps=True)
        except BaseException as exc:  # noqa: BLE001
            errors[rank] = exc
            try:
                gather.barrier.abort()
            except Exception:  # noqa: BLE001
                pass

    with caplog.at_level(logging.WARNING, logger="flliper.srt.formhp_construct"):
        ts = [threading.Thread(target=go, args=(r,)) for r in range(3)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(90)
    assert not errors, errors
    host, p1, p2 = parts[0], parts[1], parts[2]
    lanes = host.host.lanes
    decls = [x.declaration for x in (host, p1, p2)]
    if mode == "on":
        assert lanes is not None and fl.host_lanes() is lanes and fl.ready()[0] is True
        assert lanes.rt[fl.LANE_P] is host.host.runtime and host.host.control.ex is lanes.control_exchange
        assert host.host.control.gate is not None and host.host.driver.host is lanes.rt[fl.LANE_D]
        assert p1.peer.lanes is not None and p1.peer.lane == fl.LANE_D and p1.peer.lanes.rt[fl.LANE_P].exchange is p1.exchange
        assert all(d["pdconc_lane"]["on"] is True for d in decls)
    else:
        assert lanes is None and p1.peer.lanes is None and fl.ready()[0] is False
        if mode == "fallback":
            assert all(d["pdconc_lane"] == {"on": False} for d in decls)
            assert "one lane: rank 2" in fl.ready()[1]
            assert sum(1 for r in caplog.records if "FORMHP-PDCONC-LANE FALLBACK" in r.getMessage()) == 3
        else:
            assert all("pdconc_lane" not in d for d in decls)
    host.start()
    stop = threading.Event()
    errs = []
    ts = [threading.Thread(target=lambda p=p: cr._serve(p.peer, stop, errs), daemon=True) for p in (p1, p2)]
    for t in ts:
        t.start()
    try:
        for T in (3, 12, 3):
            rt = lanes.runtime_for(T) if lanes is not None else host.host.runtime
            rnd = rt.round_no
            for layer in range(cr.L):
                h_, ids, wt = nv._stream(src, rnd, layer, T)
                out = rt.moe_forward(layer, h_, ids, wt)
                assert nv.rel_err(out, nv.dense_moe(src, layer, h_, ids, wt)) < 0.04, (mode, T, layer)
        if lanes is not None:
            assert lanes.rt[fl.LANE_D].round_no == 2 and lanes.rt[fl.LANE_P].round_no == 1
    finally:
        stop.set()
        for t in ts:
            t.join(10)
        host.close()
    assert not errs, errs


def test_thread_b_side_context_runs_every_window_on_lane_p_and_1b_s_finds_the_lane():
    """Merge with 1b-S / 1b-T: thread B's scope forces the PROTOCOL lane P (a short last chunk must not take lane D from the decode
    rounds); 1b-S's adapter lookup finds formhp_lane.ready / abort."""
    from flliper.srt import formhp_pdconc as pdc
    from flliper.srt import formhp_pdconc_tsafe as T

    assert fl.forced_lane() is None
    with T.side_context(stream=None, inference=False):
        assert fl.forced_lane() == fl.LANE_P
    assert fl.forced_lane() is None
    pdc.reset_adapters_for_tests()
    ok, why = pdc.lane_ready()
    assert ok is False and "lane not ready" in why  # no host lanes in this process: named, via formhp_lane.ready
    fn, where = pdc._adapter("lane_abort", pdc.LANE_ABORT_AT)
    assert fn is fl.abort and where == "flliper.srt.layers.moe.formhp_lane.abort"
    pdc.reset_adapters_for_tests()
