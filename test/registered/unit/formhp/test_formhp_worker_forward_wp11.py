"""WP11 -- Form B worker forward v2 + host insertion (design 6 row WP11).

Everything here runs the REAL protocol modules (WP4 exchange v2, WP6 door, WP3
tier map, WP13 instruments) over the WP4 fake fabric with real threads: one
host thread (the test), two peer threads running the flag loop, one CPU poller
thread on a door mailbox. No CUDA, no torch.distributed.

Acceptance pinned here:
  * a fake-transport end-to-end MoE layer on tiny dims equals the dense fp32
    reference (bit-for-bit with integer-valued experts; tolerance for SwiGLU),
    for decode, for prefill sub-chunking with credit, and for mixed passes on
    one exchange pair;
  * zero collectives (the whole end-to-end run executes inside a
    ``CollectiveTrace(forbid=True)``);
  * host and peers agree on sequence numbers (``check_flag_agreement`` over
    the recorded traces; the door seq is the protocol seq + 1) and the
    agreement check is not vacuous (tampered traces are refused);
  * the CPU tier interface (door, stub, descheduled poller, protocol abort),
    the WP13 FORMHP-ROUND line per pass, the hook points.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_exchange_1025 as wp4
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_instruments import FormhpRoundCollector, parse_round_line
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_door as door
from flliper.srt.layers.moe.formhp_exchange import FormhpHeaderMismatch, seq_of
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

L = kit.L


class CapturingCollector(FormhpRoundCollector):
    def __init__(self, layers):
        super().__init__(layers)
        self.lines = []

    def finish_round(self):
        line = super().finish_round()
        self.lines.append(line)
        return line


class Rig:
    """Host + two peer threads + CPU poller thread over the fake fabric."""

    def __init__(self, *, kind="exact", sub_chunk=8, cpu="door", cold_wave=True,
                 overflow_threshold=6, tmap_seed=0, door_deadline_ns=10_000_000_000,
                 start_poller=True, swap_source=None, peer_threads=True, peer_deadline_s=2.0):
        self.geo = kit.geometry(sub_chunk_rows=sub_chunk)
        self.tmap = kit.make_tier_map(tmap_seed)
        self.W = kit.make_weights(kind)
        _fabric, self.transports, self.ex = wp4._make(self.geo, "put")
        self.arenas = {t: kit.Arena(t, self.tmap, self.W) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU)}
        self.stop = threading.Event()
        self.errors = []
        self.traces = {r: fw.FormhpFlagTrace(r, "host" if r == kit.HOST else "peer") for r in (0, 1, 2)}
        self.peers = {
            kit.P1: fw.FormhpPeerRuntime(self.ex[kit.P1], self.tmap, TIER_PEER1,
                                         fw.ReferenceTierExperts(self.arenas[TIER_PEER1].apply),
                                         trace=self.traces[kit.P1], deadline_s=peer_deadline_s),
            kit.P2: fw.FormhpPeerRuntime(self.ex[kit.P2], self.tmap, TIER_PEER2,
                                         fw.ReferenceTierExperts(self.arenas[TIER_PEER2].apply),
                                         trace=self.traces[kit.P2], deadline_s=peer_deadline_s),
        }
        cpu_apply = self.arenas[TIER_CPU].apply
        self.cold_calls = 0

        def cold_wave_fn(layer, h, slots, w):
            self.cold_calls += 1
            return fw.reference_masked_partial(cpu_apply, layer, h, slots, w)

        self.mailbox = door.BytesMailbox(door.MailboxLayout(max_rows=4, hidden=kit.H, topk=kit.K))
        self.mirrors = fw.DoorAbortMirrors()
        self.cpu_tier = None
        self.poller = None
        if cpu == "door":
            self.cpu_tier = fw.DoorCpuTier(self.mailbox, self.mirrors, layers_per_round=L,
                                           deadline_ns=door_deadline_ns)
            self.poller = fw.DoorCpuPoller(
                self.mailbox, self.mirrors,
                lambda layer, x, rows, w: fw.reference_masked_partial(cpu_apply, layer, x, rows, w),
                layers_per_round=L,
            )
        self.collector = CapturingCollector(L)
        self.host = fw.FormhpHostRuntime(
            self.ex[kit.HOST], self.tmap, fw.ReferenceTierExperts(self.arenas[TIER_HOST].apply),
            cpu_tier=self.cpu_tier, cold_wave=cold_wave_fn if cold_wave else None,
            collector=self.collector, swap_bytes_source=swap_source,
            trace=self.traces[kit.HOST], overflow_threshold=overflow_threshold,
        )
        self.threads = []
        if peer_threads:
            for peer in self.peers.values():
                self._spawn(lambda p=peer: p.serve_forever(self.stop.is_set))
        if self.poller is not None and start_poller:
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

    def forward(self, T, *, check=True):
        """One pass over L layers on the host; returns the outputs."""
        rnd = self.host.round_no
        outs = []
        for layer in range(L):
            h = kit.make_h(rnd, layer, T)
            ids, w = kit.make_route(rnd, layer, T)
            out = self.host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(self.W, h))
            if check:
                ref = kit.dense_reference(self.W, layer, h, ids, w)
                if self.W.kind == "exact":
                    assert torch.equal(out.float(), ref.to(kit.DT).float()) or torch.equal(
                        out.float(), ref
                    ), (rnd, layer)
                else:
                    torch.testing.assert_close(out.float(), ref.to(kit.DT).float(), atol=0.1, rtol=0.02)
            outs.append(out)
        return outs

    def close(self):
        self.stop.set()
        for t in self.threads:
            t.join(10.0)
        assert not self.errors, self.errors


@pytest.fixture
def rig_factory():
    rigs = []

    def make(**kw):
        r = Rig(**kw)
        rigs.append(r)
        return r

    yield make
    for r in rigs:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


# ==========================================================================
# 1. End to end == dense reference, zero collectives
# ==========================================================================
def test_the_placement_really_exercises_all_four_tiers():
    tmap = kit.make_tier_map()
    for layer in range(L):
        counts = {t: int((tmap.tier_of[layer] == t).sum()) for t in (0, 1, 2, 3)}
        assert counts == kit.COUNTS
    # the tiers differ per layer (random heat), so a layer-indexing bug cannot hide
    assert not all(torch.equal(tmap.tier_of[0], tmap.tier_of[i]) for i in range(1, L))


def test_a_tier_arena_holds_only_its_own_experts(rig_factory):
    rig = rig_factory()
    for tier, n in ((TIER_HOST, 4), (TIER_PEER1, 3), (TIER_PEER2, 2), (TIER_CPU, 3)):
        assert rig.arenas[tier].n_experts == n * L
    rig.close()


def test_decode_end_to_end_equals_the_dense_reference_with_zero_collectives(rig_factory):
    rig = rig_factory()
    with fw.CollectiveTrace(forbid=True).active() as trace:
        for _ in range(3):  # three consecutive passes on ONE exchange pair
            rig.forward(3)
    assert trace.ops == []
    rig.close()
    assert rig.host.round_no == 3
    # both peers did real work: some lookup of the run went to each peer tier
    assert rig.poller.served == 3 * L  # the door is hit EVERY layer (dense seq)


def test_decode_end_to_end_swiglu_float_matches_within_tolerance(rig_factory):
    rig = rig_factory(kind="swiglu")
    for _ in range(2):
        rig.forward(4)
    rig.close()


def test_the_tiered_sum_is_bit_identical_to_the_documented_order(rig_factory):
    """(host + shared) + peer1 + peer2 + cpu, computed independently per tier."""
    rig = rig_factory(kind="swiglu")
    layer, T = 0, 3
    h = kit.make_h(0, layer, T)
    ids, w = kit.make_route(0, layer, T)
    out = rig.host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(rig.W, h))
    cls = rig.tmap.classify(layer, ids.to(torch.int32))
    w32 = w.float()
    parts = []
    for tier in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU):
        slots, wt = fw.tier_inputs(cls, tier, w32)
        parts.append(fw.reference_masked_partial(rig.arenas[tier].apply, layer, h, slots, wt))
    expect = (parts[0] + kit.shared_out(rig.W, h))
    expect = expect + parts[1]
    expect = expect + parts[2]
    expect = expect + parts[3]
    assert torch.equal(out, expect.to(kit.DT))
    # finish the round so the threads end cleanly
    for lay in range(1, L):
        rig.host.moe_forward(lay, kit.make_h(0, lay, T), *kit.make_route(0, lay, T))
    rig.close()


def test_prefill_sub_chunking_with_credit_equals_the_dense_reference(rig_factory):
    """T=21 rows, 8-row sub-chunks, buffer depth 2 -> 3 chunks per window:
    the credit wait of chunk 2 is exercised; T > the door's rows, so the cold
    lookups go through the cold-wave hook."""
    rig = rig_factory()
    with fw.CollectiveTrace(forbid=True).active() as trace:
        rig.forward(21)
    assert trace.ops == []
    rig.close()
    assert rig.cold_calls > 0 and rig.poller.served == 0
    assert any(e.n_chunks == 3 for e in rig.traces[kit.HOST].events)


def test_mixed_decode_and_prefill_passes_on_one_exchange_pair(rig_factory):
    rig = rig_factory(sub_chunk=8)
    for T in (2, 21, 4, 9, 1):
        rig.forward(T)
    rig.close()
    assert rig.host.round_no == 5


def test_a_cold_lookup_beyond_the_door_without_a_wave_path_is_refused_by_name(rig_factory):
    rig = rig_factory(cold_wave=False)
    h = kit.make_h(0, 0, 21)
    ids, w = kit.make_route(0, 0, 21)
    with pytest.raises(fw.FormhpColdTierUnavailable, match="cold-wave"):
        rig.host.moe_forward(0, h, ids, w)
    # the window failed: the cursor is poisoned, never silently continued
    with pytest.raises(fw.FormhpEpochBroken):
        rig.host.moe_forward(0, h, ids, w)


# ==========================================================================
# 2. Sequence numbers
# ==========================================================================
def test_host_and_peers_agree_on_every_sequence_number(rig_factory):
    rig = rig_factory()
    for T in (3, 21, 2):
        rig.forward(T)
    rig.close()
    peers = {kit.P1: rig.traces[kit.P1], kit.P2: rig.traces[kit.P2]}
    fw.check_flag_agreement(rig.traces[kit.HOST], peers, L)
    # concretely: window (round 1, layer 2) is seq 1*4+2 on the wire and 7 on the door
    ev = [e for e in rig.traces[kit.HOST].events if e.kind == "put_request" and e.round_no == 1 and e.layer == 2]
    assert ev and all(e.seq == seq_of(1, 2, L) == 6 for e in ev)
    cpu = [e for e in rig.traces[kit.HOST].events if e.kind == "cpu_submit" and e.round_no == 0 and e.layer == 3]
    assert cpu[0].seq == door.door_seq(0, 3, L) == seq_of(0, 3, L) + 1 == 4


def _done_rig_traces(rig_factory):
    rig = rig_factory()
    rig.forward(3)
    rig.forward(3)
    rig.close()
    return rig


def test_the_agreement_check_refuses_a_skipped_window(rig_factory):
    rig = _done_rig_traces(rig_factory)
    peer = rig.traces[kit.P1]
    drop = next(i for i, e in enumerate(peer.events) if e.kind == "await_request" and e.layer == 2)
    del peer.events[drop]
    with pytest.raises(fw.FormhpSequenceDisagreement, match="first divergence"):
        fw.check_flag_agreement(rig.traces[kit.HOST], {kit.P1: peer, kit.P2: rig.traces[kit.P2]}, L)


def test_the_agreement_check_refuses_a_wrong_seq_and_a_wrong_door_seq(rig_factory):
    rig = _done_rig_traces(rig_factory)
    host = rig.traces[kit.HOST]
    peers = {kit.P1: rig.traces[kit.P1], kit.P2: rig.traces[kit.P2]}
    i = next(i for i, e in enumerate(host.events) if e.kind == "put_request")
    e = host.events[i]
    host.events[i] = type(e)(e.kind, e.round_no, e.layer, e.chunk, e.seq + 1, e.rows, e.n_chunks, e.peer)
    with pytest.raises(fw.FormhpSequenceDisagreement, match="expected"):
        fw.check_flag_agreement(host, peers, L)
    host.events[i] = e
    j = next(j for j, x in enumerate(host.events) if x.kind == "cpu_submit")
    x = host.events[j]
    host.events[j] = type(x)(x.kind, x.round_no, x.layer, x.chunk, x.seq - 1, x.rows, x.n_chunks, x.peer)
    with pytest.raises(fw.FormhpSequenceDisagreement, match="door seq"):
        fw.check_flag_agreement(host, peers, L)


def test_a_header_seq_mismatch_is_a_named_error_not_a_hang():
    """A rank that counts differently dies on the header check at once."""
    geo = kit.geometry()
    _f, _t, ex = wp4._make(geo, "put")
    tmap = kit.make_tier_map()
    h, (ids, w) = kit.make_h(0, 0, 2), kit.make_route(0, 0, 2)
    ex[kit.HOST].send_request(h, ids.to(torch.int32), w, round_no=5, layer=1)  # host is in round 5
    peer = fw.FormhpPeerRuntime(ex[kit.P1], tmap, TIER_PEER1, lambda *a: None, deadline_s=0.2)
    # the peer is at round 0 layer 0 but the flag already announces a NEWER window:
    # it wakes and the header check names the disagreement at once
    with pytest.raises(FormhpHeaderMismatch, match="header with seq 21, expected 0"):
        peer.serve_layer(0)
    with pytest.raises(fw.FormhpEpochBroken):
        peer.serve_layer(0)


# ==========================================================================
# 3. Cursor, empty batch, refusals
# ==========================================================================
def test_a_layer_out_of_order_is_refused_on_both_sides(rig_factory):
    rig = rig_factory(start_poller=False, cpu=None)
    h = kit.make_h(0, 1, 2)
    ids, w = kit.make_route(0, 1, 2)
    with pytest.raises(fw.FormhpLayerOrderError, match="layer 1.*layer 0"):
        rig.host.moe_forward(1, h, ids, w)
    peer = fw.FormhpPeerRuntime(rig.ex[kit.P1], rig.tmap, TIER_PEER1, lambda *a: None)
    with pytest.raises(fw.FormhpLayerOrderError):
        peer.serve_layer(2)


def test_an_empty_batch_consumes_no_window(rig_factory):
    rig = rig_factory()
    h = torch.zeros(0, kit.H, dtype=kit.DT)
    out = rig.host.moe_forward(0, h, torch.zeros(0, kit.K, dtype=torch.int64), torch.zeros(0, kit.K))
    assert out.shape == (0, kit.H) and rig.host.round_no == 0 and rig.host.next_layer == 0
    rig.forward(2)  # the next real pass is still window (0, 0)
    rig.close()


def test_a_collective_shaped_transport_is_refused_not_run_degraded():
    geo = kit.geometry()
    _f, _t, ex = wp4._make(geo, "collective")
    tmap = kit.make_tier_map()
    with pytest.raises(fw.FormhpDegradedExchange, match="0 collectives"):
        fw.FormhpHostRuntime(ex[kit.HOST], tmap, lambda *a: None)
    with pytest.raises(fw.FormhpDegradedExchange):
        fw.FormhpPeerRuntime(ex[kit.P1], tmap, TIER_PEER1, lambda *a: None)


def test_tier_and_seat_must_agree_and_roles_are_checked():
    geo = kit.geometry()
    _f, _t, ex = wp4._make(geo, "put")
    tmap = kit.make_tier_map()
    with pytest.raises(fw.FormhpForwardError, match="seat 0"):
        fw.FormhpPeerRuntime(ex[kit.P1], tmap, TIER_PEER2, lambda *a: None)
    with pytest.raises(fw.FormhpForwardError, match="not the host"):
        fw.FormhpHostRuntime(ex[kit.P1], tmap, lambda *a: None)
    with pytest.raises(fw.FormhpForwardError, match="cannot run the peer"):
        fw.FormhpPeerRuntime(ex[kit.HOST], tmap, TIER_PEER1, lambda *a: None)


def test_a_bad_partial_from_an_expert_pass_is_named(rig_factory):
    rig = rig_factory(cpu=None, cold_wave=False)
    rig.host.host_experts = lambda layer, h, s, w: torch.zeros(h.shape[0], kit.H, dtype=torch.float16)
    # lookups that avoid the (stub) cpu tier; the host's own pass fails first
    hot = [e for e in range(kit.E) if int(rig.tmap.tier_of[0, e]) != TIER_CPU][: kit.K]
    h = kit.make_h(0, 0, 2)
    ids, w = torch.tensor([hot, hot]), torch.full((2, kit.K), 0.25)
    with pytest.raises(fw.FormhpForwardError, match="host tier"):
        rig.host.moe_forward(0, h, ids, w)


def test_the_stub_cpu_tier_refuses_a_cold_lookup_by_name_and_passes_an_empty_request(rig_factory):
    rig = rig_factory(cpu="stub", cold_wave=False)
    # a pass whose lookups avoid the cpu tier is served; one that hits it is refused
    tmap = rig.tmap
    layer = 0
    cpu_ids = [e for e in range(kit.E) if int(tmap.tier_of[layer, e]) == TIER_CPU]
    hot_ids = [e for e in range(kit.E) if int(tmap.tier_of[layer, e]) != TIER_CPU]
    ok = torch.tensor([hot_ids[:kit.K]])
    h = kit.make_h(0, layer, 1)
    w = torch.full((1, kit.K), 0.25)
    out = rig.host.moe_forward(layer, h, ok, w)
    ref = kit.dense_reference(rig.W, layer, h, ok, w, with_shared=False)
    assert torch.equal(out.float(), ref.to(kit.DT).float())
    bad = torch.tensor([cpu_ids[:1] + hot_ids[: kit.K - 1]])
    with pytest.raises(fw.FormhpColdTierUnavailable, match="no CPU tier is installed"):
        rig.host.moe_forward(1, kit.make_h(0, 1, 1), bad, w)


# ==========================================================================
# 4. WP13 instrument wired per layer
# ==========================================================================
def test_the_round_line_is_emitted_per_pass_with_measured_cold_counts(rig_factory):
    banks = {"n": 0}

    def swap_total():
        banks["n"] += 1000
        return banks["n"]

    rig = rig_factory(swap_source=fw.swap_bytes_delta_source(swap_total))
    rig.forward(3)
    rig.forward(3)
    rig.close()
    assert len(rig.collector.lines) == 2
    p0 = parse_round_line(rig.collector.lines[0])
    assert p0["round"] == 0 and p0["layers"] == L
    # the histogram IS the unique cold experts per layer, recomputed independently
    for rnd, line in enumerate(rig.collector.lines):
        counts = []
        for layer in range(L):
            ids, _ = kit.make_route(rnd, layer, 3)
            tiers = rig.tmap.tier_of[layer][ids.long()]
            counts.append(len(set(ids[tiers == TIER_CPU].tolist())))
        parsed = parse_round_line(line)
        assert list(parsed["cold_counts"]) == counts, (rnd, counts)
        assert parsed["door_wait_p50_ms"] is not None  # the door was waited on
        assert parsed["xchg_wait_p50_ms"] is not None
    # swap bytes: the first call to the delta source (construction) took the baseline
    assert parse_round_line(rig.collector.lines[1])["swap_bytes"] == 1000


def test_overflow_is_counted_and_routes_cold_lookups_to_the_wave_path(rig_factory):
    rig = rig_factory(overflow_threshold=0)  # any cold expert overflows
    with fw.CollectiveTrace(forbid=True).active():
        rig.forward(3)
    rig.close()
    line = parse_round_line(rig.collector.lines[0])
    assert line["overflow"] >= 1 and rig.host.overflow_events == line["overflow"]
    assert rig.cold_calls >= 1
    # the door stayed dense: an (empty) request every layer
    assert rig.poller.served == L


def test_the_collector_is_on_by_default_and_can_be_switched_off():
    geo = kit.geometry()
    _f, _t, ex = wp4._make(geo, "put")
    tmap = kit.make_tier_map()
    on = fw.FormhpHostRuntime(ex[kit.HOST], tmap, lambda *a: None)
    assert isinstance(on.collector, FormhpRoundCollector) and on.collector.layers == L
    off = fw.FormhpHostRuntime(ex[kit.HOST], tmap, lambda *a: None, instruments=False)
    assert off.collector is None


# ==========================================================================
# 5. The CPU door
# ==========================================================================
def _door_pair(deadline_ns=50_000_000):
    mailbox = door.BytesMailbox(door.MailboxLayout(max_rows=4, hidden=kit.H, topk=kit.K))
    mirrors = fw.DoorAbortMirrors()
    tier = fw.DoorCpuTier(mailbox, mirrors, layers_per_round=L, deadline_ns=deadline_ns)
    poller = fw.DoorCpuPoller(
        mailbox, mirrors, lambda layer, x, rows, w: torch.full((x.shape[0], kit.H), float(layer + 1)),
        layers_per_round=L, poll_sleep_s=1e-5,
    )
    return mailbox, mirrors, tier, poller


def _req(T=2):
    h = kit.make_h(0, 0, T)
    slots = torch.full((T, kit.K), -1, dtype=torch.int32)
    slots[0, 0] = 1
    w = torch.zeros(T, kit.K)
    w[0, 0] = 0.5
    return h, slots, w


def test_door_round_trip_carries_rows_slots_and_weights():
    mailbox, mirrors, tier, poller = _door_pair()
    seen = {}

    def engine(layer, x, rows, w):
        seen.update(layer=layer, x=x.clone(), rows=rows.clone(), w=w.clone())
        return torch.full((x.shape[0], kit.H), 2.0)

    poller.engine = engine
    h, slots, w = _req(3)
    t = threading.Thread(target=lambda: poller.serve_one())
    t.start()
    ticket = tier.submit(2, 3, h, slots, w)
    out = tier.collect(ticket)
    t.join(5)
    assert ticket.seq == door.door_seq(2, 3, L) == 12
    assert torch.equal(out, torch.full((3, kit.H), 2.0))
    assert seen["layer"] == 3 and torch.equal(seen["x"], h)
    assert torch.equal(seen["rows"], slots) and torch.equal(seen["w"], w)


def test_a_descheduled_poller_times_out_into_an_abort_and_publishes_nothing():
    mailbox, mirrors, tier, poller = _door_pair(deadline_ns=20_000_000)
    h, slots, w = _req()
    ticket = tier.submit(0, 0, h, slots, w)
    with pytest.raises(fw.FormhpCpuTierDeadline, match="(?i)descheduled or dead"):
        tier.collect(ticket)  # nobody polls: the poller is "descheduled"
    reason, who, seq = door.decode_abort_word(mirrors.load(0))
    assert (reason, who, seq) == (door.ABORT_DEADLINE_DONE, 0, 1)
    assert mirrors.load(1) == mirrors.load(0)  # every participant told
    assert mailbox.load_u64(door.OFF_REQ) == door.RELEASE_WORD
    assert mailbox.load_u64(door.OFF_DIAG) == 1  # the diag record is published
    # the poller wakes up late: it leaves without a DONE anyone could consume
    assert poller.serve_one() == "aborted"
    assert mailbox.load_u64(door.OFF_DONE) == 0 and poller.served == 0


def test_a_stamp_that_contradicts_the_request_is_a_protocol_abort():
    mailbox, mirrors, tier, poller = _door_pair()
    h, slots, w = _req()
    ticket = tier.submit(0, 1, h, slots, w)
    poller.serve_one()
    base = mailbox.layout.resp_slot_off(ticket.seq) + mailbox.layout.resp_trailer_off
    mailbox.store_u64(base + door.WORD_BYTES, ticket.seq + 5)  # corrupt the stamp
    with pytest.raises(fw.FormhpCpuTierAborted, match="(?i)protocol"):
        tier.collect(ticket)
    assert door.decode_abort_word(mirrors.load(0))[0] == door.ABORT_PROTOCOL


def test_a_corrupt_request_stamp_aborts_the_poller_and_releases_the_host():
    mailbox, mirrors, tier, poller = _door_pair()
    h, slots, w = _req()
    ticket = tier.submit(0, 0, h, slots, w)
    base = mailbox.layout.req_slot_off(ticket.seq) + mailbox.layout.req_trailer_off
    mailbox.store_u64(base + door.WORD_BYTES, 99)
    assert poller.serve_one() == "aborted"
    with pytest.raises(fw.FormhpCpuTierAborted, match="(?i)protocol"):
        tier.collect(ticket)


def test_a_door_request_over_the_slot_is_refused_and_a_stop_ends_an_idle_poller():
    mailbox, mirrors, tier, poller = _door_pair()
    h = kit.make_h(0, 0, 5)
    with pytest.raises(fw.FormhpColdTierUnavailable, match="exceeds the mailbox slot"):
        tier.submit(0, 0, h, torch.full((5, kit.K), -1, dtype=torch.int32), torch.zeros(5, kit.K))
    assert poller.serve_one(stop=lambda: True) == "stopped"


# ==========================================================================
# 6. Boot-time agreement
# ==========================================================================
def test_declarations_agree_and_a_different_tier_map_is_named():
    geo = kit.geometry()
    _f, _t, ex = wp4._make(geo, "put")
    a = fw.formhp_declaration(kit.make_tier_map(0), ex[kit.HOST])
    b = fw.formhp_declaration(kit.make_tier_map(0), ex[kit.P1])
    fw.check_declarations([a, b])
    assert a["collectives_per_layer"] == 0
    c = fw.formhp_declaration(kit.make_tier_map(7), ex[kit.P2])
    with pytest.raises(fw.FormhpSequenceDisagreement, match="tier_map"):
        fw.check_declarations([a, c])


# ==========================================================================
# 7. Hook points: the model forward and the model runner
# ==========================================================================
class FakeMlp:
    """The surface formhp_host_mlp drives: gate, topk, _forward_shared_experts."""

    layer_id = 0

    def __init__(self, W, ids_w):
        self.W, self._ids_w = W, ids_w

    def gate(self, h):
        return torch.zeros(h.shape[0], kit.E), None

    def topk(self, h, logits):
        ids, w = self._ids_w
        return SimpleNamespace(topk_ids=ids, topk_weights=w)

    def _forward_shared_experts(self, h):
        return kit.shared_out(self.W, h)


def test_the_host_hook_runs_router_shared_and_moe_through_the_runtime(rig_factory):
    rig = rig_factory()
    fw.install_formhp_host_runtime(rig.host)
    try:
        for layer in range(L):
            h = kit.make_h(0, layer, 3)
            ids, w = kit.make_route(0, layer, 3)
            out = fw.formhp_host_mlp(FakeMlp(rig.W, (ids, w)), h, SimpleNamespace(), layer)
            ref = kit.dense_reference(rig.W, layer, h, ids, w)
            assert torch.equal(out.float(), ref.to(kit.DT).float())
    finally:
        fw.clear_formhp_runtimes()
    rig.close()


def test_the_host_hook_marks_the_host_tier_for_the_wp16_prefill_hook(rig_factory):
    from flliper.srt.layers.moe import formhp_host_prefill_moe as hp

    rig = rig_factory()
    fw.install_formhp_host_runtime(rig.host)
    try:
        mlp = FakeMlp(rig.W, kit.make_route(0, 0, 2))
        mlp.experts = SimpleNamespace()
        assert not hp.host_tier_marked(mlp.experts)
        h = kit.make_h(0, 0, 2)
        fw.formhp_host_mlp(mlp, h, SimpleNamespace(), 0)
        assert mlp.experts.formhp_host_tier is True and hp.host_tier_marked(mlp.experts)
        assert fw.mark_host_tier(mlp) is False  # idempotent
        for lay in range(1, L):
            rig.host.moe_forward(lay, kit.make_h(0, lay, 2), *kit.make_route(0, lay, 2))
    finally:
        fw.clear_formhp_runtimes()
    rig.close()
    # the peers' construction never marks: their runtime has no hook that does
    assert not hasattr(rig.peers[kit.P1], "formhp_host_tier")


def test_construction_marks_every_moe_block_of_a_model():
    blocks = [SimpleNamespace(mlp=SimpleNamespace(experts=SimpleNamespace(), layer_id=i), layer_id=i)
              for i in range(3)]
    dense = SimpleNamespace(mlp=SimpleNamespace(), layer_id=3)  # a dense layer: no experts
    model = SimpleNamespace(layers=blocks + [dense], start_layer=0)
    assert fw.mark_host_tier_layers(model) == 3
    assert all(b.mlp.experts.formhp_host_tier is True for b in blocks)
    assert not hasattr(dense.mlp, "formhp_host_tier")


def test_the_hook_without_an_installed_runtime_refuses_instead_of_falling_back():
    fw.clear_formhp_runtimes()
    with pytest.raises(fw.FormhpRuntimeMissing, match="Form A carrier"):
        fw.formhp_host_mlp(FakeMlp(kit.make_weights(), None), kit.make_h(0, 0, 1), None, 0)
    with pytest.raises(fw.FormhpRuntimeMissing):
        fw.get_formhp_peer_runtime()


def test_a_layer_that_is_not_a_windowed_moe_layer_is_refused(rig_factory):
    rig = rig_factory(cpu=None, cold_wave=False)
    fw.install_formhp_host_runtime(rig.host)
    try:
        with pytest.raises(fw.FormhpLayerOrderError, match="not one of the"):
            fw.formhp_host_mlp(FakeMlp(rig.W, None), kit.make_h(0, 0, 1), None, 99)
    finally:
        fw.clear_formhp_runtimes()


def _route_scenario(rig_factory, monkeypatch, num_tokens, rows=3):
    """peer1 is served through ``formhp_worker_route`` (main thread), peer2 and
    the CPU poller by threads, the host issues one pass from a thread."""
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    rig = rig_factory(peer_threads=False)
    fw.install_formhp_peer_runtime(rig.peers[kit.P1])
    box = {}

    def host_pass():
        try:
            rig.forward(rows, check=False)
        except BaseException as exc:  # noqa: BLE001
            box["err"] = exc

    p2 = threading.Thread(target=lambda: rig.peers[kit.P2].serve_round())
    ph = threading.Thread(target=host_pass)
    p2.start()
    ph.start()
    try:
        got = fw.formhp_worker_route(None, None, num_tokens)
    finally:
        fw.clear_formhp_runtimes()
        ph.join(15)
        p2.join(15)
        rig.stop.set()
        for t in rig.threads:
            t.join(10)
    assert "err" not in box, box
    return got


def test_the_worker_route_is_a_noop_off(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    assert fw.formhp_worker_route(None, None, 3) is None  # Form A continues untouched


def test_the_worker_route_serves_a_whole_pass_when_on(rig_factory, monkeypatch):
    assert _route_scenario(rig_factory, monkeypatch, num_tokens=3) == 3


def test_the_worker_route_refuses_a_row_count_the_host_did_not_send(rig_factory, monkeypatch):
    with pytest.raises(fw.FormhpSequenceDisagreement, match="batch has 7 tokens"):
        _route_scenario(rig_factory, monkeypatch, num_tokens=7)


def test_the_qwen4_exp_insertion_replaces_the_carrier_and_the_block_call():
    """Source-level pin of the single insertion point (design: l.2111)."""
    import inspect

    from flliper.srt.models import qwen4_exp

    src = inspect.getsource(qwen4_exp.Qwen4ExpLayerExtensionMixin._run_qwen4_exp_mlp) if hasattr(
        qwen4_exp, "Qwen4ExpLayerExtensionMixin"
    ) and hasattr(qwen4_exp.Qwen4ExpLayerExtensionMixin, "_run_qwen4_exp_mlp") else None
    if src is None:
        for obj in vars(qwen4_exp).values():
            if inspect.isclass(obj) and "_run_qwen4_exp_mlp" in vars(obj):
                src = inspect.getsource(vars(obj)["_run_qwen4_exp_mlp"])
                break
    assert src is not None
    assert "formhp_on = formhp_active() and not getattr(self, \"is_nextn\", False)" in src
    assert "and not formhp_on" in src  # the carrier all-reduce is skipped under Form B
    assert "formhp_host_mlp(" in src and "self.mlp(hidden_states, forward_batch)" in src
    assert src.index("formhp_host_mlp(") < src.index("self.mlp(hidden_states, forward_batch)")


def test_the_model_forward_hook_is_off_without_the_flag_and_on_with_it(monkeypatch, rig_factory):
    """Drive the REAL ``_run_qwen4_exp_mlp`` on a stand-in layer."""
    import inspect

    from flliper.srt.models import qwen4_exp

    cls = next(o for o in vars(qwen4_exp).values()
               if inspect.isclass(o) and "_run_qwen4_exp_mlp" in vars(o))
    fn = vars(cls)["_run_qwen4_exp_mlp"]
    rig = rig_factory()
    mlp = FakeMlp(rig.W, None)
    plain = {"calls": 0}

    def plain_mlp(h, fb):
        plain["calls"] += 1
        return h * 2

    layer = SimpleNamespace(
        config=SimpleNamespace(num_experts=kit.E), is_nextn=False, layer_id=0,
        _qwen4_exp_use_dp_moe_gather=lambda: False,
        _qwen4_exp_use_attn_tp_a2a_scatter=lambda: False,
        mlp=plain_mlp,
    )
    monkeypatch.setattr(qwen4_exp, "form_a_dense_is_unsharded", lambda: False)
    monkeypatch.setattr(qwen4_exp, "get_moe_a2a_backend",
                        lambda: SimpleNamespace(is_none=lambda: True))
    from flliper.srt.layers.moe.formhp_phase import current_phase

    fb = SimpleNamespace(forward_mode=SimpleNamespace(
        is_idle=lambda: False, is_extend=lambda: True, is_target_verify=lambda: False))
    h = kit.make_h(0, 0, 2)
    seen = []
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    plain_inner = plain_mlp

    def plain_mlp(hs, fb_):  # noqa: F811 -- records the phase the WP16 scope published
        seen.append(("plain", current_phase()))
        return plain_inner(hs, fb_)

    layer.mlp = plain_mlp
    out = fn(layer, h, fb)
    assert plain["calls"] == 1 and torch.equal(out, h * 2)
    assert seen == [("plain", "prefill")]  # WP16's phase scope is intact on the plain path

    # Form B on: the block call is NOT made, the runtime serves the layer.
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    ids, w = kit.make_route(0, 0, 2)
    layer.mlp = FakeMlp(rig.W, (ids, w))
    layer.mlp.experts = SimpleNamespace()
    host_phase = []
    orig_route = rig.host.route_fn
    rig.host.route_fn = lambda m, hs, fb_: (host_phase.append(current_phase()), orig_route(m, hs, fb_))[1]
    fw.install_formhp_host_runtime(rig.host)
    try:
        out = fn(layer, h, fb)
    finally:
        fw.clear_formhp_runtimes()
    assert host_phase == ["prefill"] and layer.mlp.experts.formhp_host_tier is True
    ref = kit.dense_reference(rig.W, 0, h, ids, w)
    assert torch.equal(out.float(), ref.to(kit.DT).float())
    # the draft (is_nextn) keeps the plain call even with Form B on
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    layer.is_nextn = True
    layer.mlp = plain_mlp
    out = fn(layer, h, fb)
    assert plain["calls"] == 2
    # finish the pass the host started so peer threads end cleanly
    for lay in range(1, L):
        rig.host.moe_forward(lay, kit.make_h(0, lay, 2), *kit.make_route(0, lay, 2))
    rig.close()


# ==========================================================================
# 8. The collective instrument itself
# ==========================================================================
def test_the_collective_trace_sees_a_real_collective_and_forbid_raises(tmp_path):
    import torch.distributed as dist

    store = str(tmp_path / "store")
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=0, world_size=1)
    original_all_reduce = dist.all_reduce
    try:
        with fw.CollectiveTrace().active() as tr:
            dist.all_reduce(torch.ones(2))
            dist.barrier()
        assert tr.ops == [("world", "all_reduce"), ("world", "barrier")]
        assert tr.per_group() == {"world": ["all_reduce", "barrier"]}
        with pytest.raises(fw.FormhpCollectiveInMoePath, match="all_reduce"):
            with fw.CollectiveTrace(forbid=True).active():
                dist.all_reduce(torch.ones(2))
        # the patch is gone after the span
        assert dist.all_reduce is original_all_reduce
        # a Form A carrier on the same instrument: 2 collectives per layer
        with fw.CollectiveTrace().active() as tr:
            hs = torch.ones(2, 4)
            for _ in range(3):
                fa = __import__("flliper.srt.form_a_worker_forward", fromlist=["x"])
                fa.publish_moe_input(hs, all_reduce=lambda t: (dist.all_reduce(t), t)[1])
        assert [n for _, n in tr.ops] == ["all_reduce"] * 3
    finally:
        dist.destroy_process_group()
