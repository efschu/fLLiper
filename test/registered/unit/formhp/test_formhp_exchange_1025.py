# SPDX-License-Identifier: Apache-2.0
"""Hermetic falsifier for the Form-B (FormHP) exchange v2 (spec 6 WP4).

No CUDA, no BAR1, no second process. The transport is a FAKE following the
pattern of ``tests/moe_offload/test_host_moe_exchange_0920.py``: an
in-process object implementing the barlink-shaped operations (``put``,
``set_flag``, ``read_flag``, ``broadcast``, ``reduce``, ``all_reduce``)
against shared uint8 windows, so the host/peer1/peer2 round trip runs in one
thread. Serialized callers drive the chunk-level API (place_request_chunk /
collect_chunk / await_request / send_partial), which is exactly what the
credit waits model -- in production the interleaving is concurrency, here it
is the test driver.

What is pinned, per the WP4 acceptance line:
  * ORDERING: the total is summed host-first then by ascending peer seat,
    chunk by chunk -- byte-identical whichever posted write lands first;
  * SEQ WRAP: the protocol seq wraps mod 2**32 (spec 3.1: seq = round*48 +
    layer) and the per-slot use counters wrap with NCCL serial arithmetic --
    a run whose counters cross the modulus must still reject stale and
    accept new;
  * STALE-FLAG REJECTION: a flag older than the expected use does not end
    the acquire-spin; the correct value does;
  * DEADLINE ABORT NAMES THE PEER: a silent peer's deadline error carries
    that rank, the kind of wait, and what was expected;
  * CHUNK PLAN COVERS T ROWS EXACTLY: plan_chunks is an exact cover with a
    remainder tail; prefill goes through it with double-buffered credit
    wait;
  * the degradation is NAMED through ``exchange_mode`` (never silent), and
    rows+ids+weights arrive bit-identical at the peer.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import os
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.moe.formhp_exchange import (  # noqa: E402
    HEADER_BYTES,
    SEQ_MODULUS,
    FormhpChunkPlan,
    FormhpExchangeGeometry,
    FormhpExchangeV2,
    FormhpHeaderMismatch,
    FormhpPeerDeadline,
    FormhpShapeMismatch,
    FormhpTransportUnusable,
    FormhpWindowTooSmall,
    plan_chunks,
    seq_is_stale,
    seq_not_older,
    seq_of,
)

HOST = 0
P1 = 1
P2 = 2
HIDDEN = 16  # test geometry; production 2560 is exercised by shape math only
TOP_K = 2
DT = torch.bfloat16
ROWS = 3  # decode rows (<= max_decode_rows)
DEADLINE_S = 0.05  # real-clock budget for the two deadline tests


def _geo(**kw):
    base = dict(
        host_rank=HOST,
        peers=(P1, P2),
        hidden_size=HIDDEN,
        top_k=TOP_K,
        dtype_bytes=2,
        max_decode_rows=4,
        prefill_sub_chunk_rows=8,
        buffer_depth=2,
        layers_per_round=48,
        window_bytes=None,
    )
    base.update(kw)
    if base["window_bytes"] is None:
        probe = FormhpExchangeGeometry(**{**base, "window_bytes": 1})
        base["window_bytes"] = max(
            probe.required_host_window_bytes, probe.required_peer_window_bytes
        )
    return FormhpExchangeGeometry(**base)


# ---------------------------------------------------------------------------
# Fake fabric and transports (the existing pattern, widened to the v2 ops)
# ---------------------------------------------------------------------------
class FakeFabric:
    def __init__(self):
        self.windows = {}
        self.puts = []
        self.bcast = None
        self.reduce_acc = {}

    def register(self, rank, window):
        self.windows[rank] = window


class PutTransport:
    """exchange_mode 'put': posted put + out-of-band flag write/read."""

    def __init__(self, fabric, rank):
        self.fabric = fabric
        self.rank = rank
        self._pending = None

    def stage(self, tensor):
        self._pending = tensor

    def put(self, dst, source_ptr, nbytes, offset=0):
        payload = self._pending
        assert source_ptr == payload.data_ptr(), "the ptr must be the staged bytes"
        assert nbytes == payload.numel(), "nbytes must be the staged bytes"
        window = self.fabric.windows[dst]
        window[offset : offset + nbytes] = payload
        self.fabric.puts.append((self.rank, dst, offset, nbytes))

    def set_flag(self, dst, offset, value):
        self.fabric.windows[dst][offset : offset + 4].view(torch.uint32).fill_(value % SEQ_MODULUS)

    def read_flag(self, offset):
        return int(self.fabric.windows[self.rank][offset : offset + 4].view(torch.uint32).item())

    def broadcast(self, tensor, src):  # only the collective transports use this
        raise AssertionError("put mode must not broadcast")


def _hiding(cls, *names):
    """Class whose instances report *names* as absent (hasattr False)."""

    class _Hidden(cls):
        def __getattribute__(self, name):
            if name in names:
                raise AttributeError(name)
            return super().__getattribute__(name)

    _Hidden.__name__ = cls.__name__ + "Hidden" + "_".join(names)
    return _Hidden


class CollectiveTransport:
    """No put at all: broadcast + reduce. The named degraded shape."""

    def __init__(self, fabric, rank, host=HOST):
        self.fabric = fabric
        self.rank = rank
        self.host = host

    def broadcast(self, tensor, src):
        if self.rank == src:
            self.fabric.bcast = tensor.clone()
        else:
            tensor.copy_(self.fabric.bcast)
        return tensor

    def reduce(self, tensor, dst):
        if self.rank == dst:
            total = tensor.clone()
            for _other_rank, other in list(self.fabric.reduce_acc.items()):
                total = total + other
            self.fabric.reduce_acc.clear()
            return total
        self.fabric.reduce_acc[self.rank] = tensor.clone()
        return None


class NoReduceTransport(_hiding(CollectiveTransport, "reduce")):
    """No native reduce either -> all_reduce fallback. It emulates the
    collective by summing every contribution seen since the last round; the
    host's call (last in the serialized test) sees the full sum."""

    def all_reduce(self, tensor):
        self.fabric.reduce_acc[self.rank] = tensor.clone()
        total = None
        for _rank, t in list(self.fabric.reduce_acc.items()):
            total = t.clone() if total is None else total + t
        if self.rank == self.host:
            self.fabric.reduce_acc.clear()
        return total


def _make(geo, mode="put", counter_start=0):
    """Build fabric + one exchange per rank with registered windows."""
    fabric = FakeFabric()
    fabric.reduce_acc = {}
    transports, ex = {}, {}
    for r in (HOST, P1, P2):
        if mode == "put":
            t = PutTransport(fabric, r)
        elif mode == "in_band":
            t = _hiding(PutTransport, "set_flag")(fabric, r)
            t.ordered_puts = True
        elif mode == "collective":
            t = CollectiveTransport(fabric, r)
        elif mode == "all_reduce":
            t = NoReduceTransport(fabric, r)
        else:
            raise ValueError(mode)
        transports[r] = t
        ex[r] = FormhpExchangeV2(t, geo, r, dtype=DT, counter_start=counter_start)
        fabric.register(r, ex[r].window)
    return fabric, transports, ex


def _request(rows=ROWS, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(rows, HIDDEN, generator=g, dtype=torch.float32).to(DT)
    ids = torch.randint(0, 512, (rows, TOP_K), generator=g, dtype=torch.int32)
    w = torch.rand(rows, TOP_K, generator=g, dtype=torch.float32)
    return h, ids, w


def _decode_round_trip(mode="put", *, delivery=(P1, P2), rows=ROWS, counter_start=0,
                       geo=None, round_no=7, layer=11):
    """One decode layer-window: host puts, peers compute h*peer/2, host
    collects. Returns (exchanges, host_total, expected)."""
    geo = geo or _geo()
    _fabric, _transports, ex = _make(geo, mode, counter_start=counter_start)
    h, ids, w = _request(rows=rows, seed=counter_start + rows)
    plan = ex[HOST].send_request(h, ids, w, round_no, layer, deadline_s=10.0)
    assert plan.n_chunks == 1 and plan.counts == (rows,)

    host_partial = torch.full((rows, HIDDEN), 0.25, dtype=torch.float32)
    partials = {HOST: host_partial}
    for peer in (P1, P2):  # compute happens on the RECEIVED rows
        hr, ir, wr, n = ex[peer].await_request(round_no, layer, 0, deadline_s=10.0)
        assert torch.equal(hr, h) and torch.equal(ir, ids) and torch.equal(wr, w) and n == 1
        partials[peer] = hr.to(torch.float32) * (0.5 * peer)
    for peer in delivery:  # posted writes may land in any order
        assert ex[peer].send_partial(partials[peer], round_no, layer, 0, 1,
                                     deadline_s=10.0) is None
    total = ex[HOST].collect_partials(round_no, layer, host_partial, 1, deadline_s=10.0)
    expected = host_partial + partials[P1] + partials[P2]
    return ex, total, expected


# ==========================================================================
# 1. The round trip: answer, payload integrity, direction, ORDERING
# ==========================================================================
def test_the_round_trip_sums_host_and_both_peers_in_seat_order():
    _ex, total, expected = _decode_round_trip()
    assert torch.equal(total, expected)


def test_peers_receive_rows_ids_and_weights_bit_identically():
    geo = _geo()
    _f, _t, ex = _make(geo, "put")
    h, ids, w = _request(seed=3)
    ex[HOST].send_request(h, ids, w, 1, 0, deadline_s=1.0)
    hr, ir, wr, n = ex[P1].await_request(1, 0, 0, deadline_s=1.0)
    assert torch.equal(ir, ids) and ir.dtype == torch.int32
    assert torch.equal(wr, w) and wr.dtype == torch.float32
    assert torch.equal(hr, h) and n == 1


def test_a_partial_sender_gets_nothing_back():
    geo = _geo()
    _f, _t, ex = _make(geo, "put")
    p = torch.ones(ROWS, HIDDEN, dtype=torch.float32)
    assert ex[P1].send_partial(p, 2, 0, 0, 1, deadline_s=1.0) is None


def test_the_sum_does_not_depend_on_who_pushed_first():
    _ex, a, _expected = _decode_round_trip(delivery=(P1, P2))
    _ex, b, _e = _decode_round_trip(delivery=(P2, P1))
    assert torch.equal(a, b)


# ==========================================================================
# 2. STALE-FLAG REJECTION and DEADLINE ABORT NAMING THE PEER
# ==========================================================================
def test_a_stale_flag_does_not_end_the_spin_the_real_one_does():
    geo = _geo()
    _f, transports, ex = _make(geo, "put", counter_start=5)
    h, ids, w = _request(seed=4)
    ex[HOST].place_request_chunk(P1, h, ids, w, 0, 0, 0, 1, deadline_s=1.0)
    use_expected = (5 + 0 + 1) % SEQ_MODULUS
    assert transports[P1].read_flag(geo.peer_req_arrive_flag(0)) == use_expected
    # Rewind the flag to the PREVIOUS window's use: a stale landing.
    transports[HOST].set_flag(P1, geo.peer_req_arrive_flag(0), use_expected - 1)
    # The real delivery arrives 30 ms later, as a concurrent peer would.
    t = threading.Timer(
        0.03, lambda: transports[HOST].set_flag(P1, geo.peer_req_arrive_flag(0), use_expected)
    )
    t.start()
    try:
        hr, ir, wr, _n = ex[P1].await_request(0, 0, 0, deadline_s=5.0)
    finally:
        t.cancel()
    assert torch.equal(hr, h) and torch.equal(ir, ids)
    assert ex[P1].stats["stale"] >= 1  # the spin saw the old use and kept going


def test_a_silent_peer_is_aborted_by_name():
    geo = _geo()
    _f, _t, ex = _make(geo, "put")
    host_partial = torch.zeros(ROWS, HIDDEN, dtype=torch.float32)
    with pytest.raises(FormhpPeerDeadline) as e:
        ex[HOST].collect_partials(3, 5, host_partial, 1, deadline_s=DEADLINE_S)
    assert e.value.counterparty == P1  # the first silent seat
    assert "rank 1" in str(e.value) and "arrival" in str(e.value)
    assert e.value.kind == "arrival"


def test_credit_wait_aborts_naming_the_peer_that_skipped_consuming():
    geo = _geo(prefill_sub_chunk_rows=2, max_decode_rows=2)
    _f, _t, ex = _make(geo, "put")
    h, ids, w = _request(rows=4)  # plan: 2 chunks of 2
    dl = DEADLINE_S
    ex[HOST].place_request_chunk(P1, h[:2], ids[:2], w[:2], 0, 0, 0, 3, deadline_s=1.0)
    ex[HOST].place_request_chunk(P1, h[2:], ids[2:], w[2:], 0, 0, 1, 3, deadline_s=1.0)
    # Chunk 2 reuses slot 0; P1 never consumed chunk 0 -> credit deadline.
    with pytest.raises(FormhpPeerDeadline) as e:
        ex[HOST].place_request_chunk(P1, h[:2], ids[:2], w[:2], 0, 0, 2, 3, deadline_s=dl)
    assert e.value.counterparty == P1 and e.value.kind == "credit"
    assert "rank 1" in str(e.value)


# ==========================================================================
# 3. SEQ WRAP
# ==========================================================================
def test_seq_of_wraps_and_serial_arithmetic_crosses_the_modulus():
    assert seq_of(0, 0) == 0
    assert seq_of(1, 1) == 49
    big_round = (SEQ_MODULUS - 1) // 48
    assert seq_of(big_round, 47) == (big_round * 48 + 47) % SEQ_MODULUS
    wrapped = seq_of(big_round + 1, 0)
    assert wrapped < 48  # it wrapped
    assert seq_not_older(wrapped, SEQ_MODULUS - 1)  # new round after wrap is NEW
    assert seq_is_stale(SEQ_MODULUS - 1, wrapped)  # and the old flag is stale
    assert seq_not_older(wrapped, wrapped) and not seq_is_stale(wrapped, wrapped)


def test_a_full_prefill_round_trip_across_the_counter_modulus():
    # counters start at 2**32-2: chunk 0/1 flag 2**32-1, chunk 2 wraps to 0.
    # The run crosses the modulus and must still reject stale and accept new.
    geo = _geo(prefill_sub_chunk_rows=3, max_decode_rows=3)
    _f, _t, ex = _make(geo, "put", counter_start=SEQ_MODULUS - 2)
    h, ids, w = _request(rows=7, seed=9)  # plan (3,3,1): 3 chunks
    plan = plan_chunks(7, 3)
    assert plan.counts == (3, 3, 1)
    host_partial = torch.rand(7, HIDDEN, dtype=torch.float32)
    total = host_partial.clone()
    got = {P1: [], P2: []}
    dl = 1.0
    for k in range(plan.n_chunks):
        start, count = sum(plan.counts[:k]), plan.counts[k]
        for peer in (P1, P2):
            ex[HOST].place_request_chunk(peer, h[start : start + count],
                                         ids[start : start + count], w[start : start + count],
                                         42, 0, k, plan.n_chunks, deadline_s=dl)
        if k == 2:
            # free partial slot 0 (chunk 2 reuses it) before peers may send
            ex[HOST].collect_chunk(42, 0, 0, plan, total, deadline_s=dl)
        for peer in (P1, P2):
            hr, ir, wr, n = ex[peer].await_request(42, 0, k, deadline_s=dl)
            assert n == plan.n_chunks
            partial = hr.to(torch.float32) * (0.5 * peer)
            got[peer].append(partial)
            ex[peer].send_partial(partial, 42, 0, k, plan.n_chunks, deadline_s=dl)
    for k in (1, 2):
        ex[HOST].collect_chunk(42, 0, k, plan, total, deadline_s=dl)
    expected = host_partial.clone()
    for k in range(plan.n_chunks):
        start, count = sum(plan.counts[:k]), plan.counts[k]
        # collect_chunk accumulates the peers sequentially (sorted seat order): ((host + p1) + p2). Float addition is not
        # associative, so the oracle must use the same order or the bit-exact compare depends on the torch.rand draw.
        expected[start : start + count] += got[P1][k]
        expected[start : start + count] += got[P2][k]
    assert torch.equal(total, expected)


# ==========================================================================
# 4. CHUNK PLAN COVERS T ROWS EXACTLY + plan/caller agreement
# ==========================================================================
def test_chunk_plan_covers_the_rows_exactly():
    plan = plan_chunks(8192, 2048)  # spec 3.3's chunk and sub-chunk
    assert plan.counts == (2048, 2048, 2048, 2048)
    tail = plan_chunks(5000, 2048)
    assert tail.counts == (2048, 2048, 904) and sum(tail.counts) == 5000
    assert plan_chunks(1, 4096).counts == (1,)
    assert plan_chunks(2048, 2048).counts == (2048,)
    assert [s for s, _ in plan] == [0, 2048, 4096, 6144]
    with pytest.raises(FormhpShapeMismatch, match="rows must be >= 1"):
        plan_chunks(0, 2048)
    with pytest.raises(FormhpShapeMismatch, match="sub_chunk_rows must be >= 1"):
        plan_chunks(10, 0)
    with pytest.raises(FormhpShapeMismatch, match="does not cover the rows"):
        FormhpChunkPlan(rows=10, sub_chunk_rows=4, counts=(4, 4))


def test_collect_refuses_when_the_caller_and_the_plan_disagree_on_chunks():
    geo = _geo(prefill_sub_chunk_rows=3, max_decode_rows=3)
    _f, _t, ex = _make(geo, "put")
    host_partial = torch.zeros(7, HIDDEN, dtype=torch.float32)
    with pytest.raises(FormhpShapeMismatch, match="says 2 chunks"):
        ex[HOST].collect_partials(0, 0, host_partial, 2, deadline_s=1.0)


# ==========================================================================
# 5. The window refusal (risk R8's arithmetic)
# ==========================================================================
def test_a_window_too_small_refuses_by_name_with_its_numbers():
    geo = _geo(window_bytes=900, prefill_sub_chunk_rows=8)
    assert geo.required_host_window_bytes > 900
    with pytest.raises(FormhpWindowTooSmall) as e:
        FormhpExchangeV2(PutTransport(FakeFabric(), HOST), geo, HOST, dtype=DT)
    msg = str(e.value)
    assert "host partial inbox" in msg and str(geo.required_host_window_bytes) in msg
    assert "900" in msg and "--barlink-bar1-window-mib" in msg
    # ... and a peer with the SAME window is fine: the refusal is per side.
    FormhpExchangeV2(PutTransport(FakeFabric(), P1), geo, P1, dtype=DT)


def test_a_peer_window_too_small_refuses_naming_the_peer_side():
    from dataclasses import replace

    geo = _geo(prefill_sub_chunk_rows=8)
    tiny = replace(geo, window_bytes=geo.peer_flag_bytes + 8)
    with pytest.raises(FormhpWindowTooSmall, match="peer request inbox"):
        FormhpExchangeV2(PutTransport(FakeFabric(), P1), tiny, P1, dtype=DT)


# ==========================================================================
# 6. The degradation is NAMED, never silent
# ==========================================================================
def test_a_transport_without_put_says_collective_and_still_sums():
    _ex, total, expected = _decode_round_trip(mode="collective")
    assert _ex[HOST].exchange_mode == "collective"
    assert _ex[P1].exchange_mode == "collective"
    assert torch.equal(total, expected)


def test_an_all_reduce_only_transport_is_also_named():
    _ex, total, _expected = _decode_round_trip(mode="all_reduce")
    assert _ex[HOST].exchange_mode == "collective"
    assert total is not None


def test_in_band_flag_mode_round_trips_and_declares_itself():
    _ex, total, expected = _decode_round_trip(mode="in_band")
    assert _ex[HOST].exchange_mode == "in_band_flag"
    assert torch.equal(total, expected)


def test_an_unordered_put_transport_without_set_flag_refuses():
    t = _hiding(PutTransport, "set_flag")(FakeFabric(), HOST)
    t.ordered_puts = False
    with pytest.raises(FormhpTransportUnusable, match="ordered_puts=False"):
        FormhpExchangeV2(t, _geo(), HOST, dtype=DT)


def test_a_transport_that_can_do_nothing_refuses_at_construction():
    class Nothing:
        pass

    with pytest.raises(FormhpTransportUnusable, match="neither put"):
        FormhpExchangeV2(Nothing(), _geo(), HOST, dtype=DT)


# ==========================================================================
# 7. Refusals before a byte moves; header contradiction after a wake-up
# ==========================================================================
def test_geometry_refusals():
    # formhp-v100-1106: any number of peers >= 1 (the v1 "exactly two" is gone; test_formhp_npeer_v100_1106 pins N = 2 / 4)
    assert _geo(peers=(1,)).n_peers == 1
    with pytest.raises(FormhpShapeMismatch, match="at least one"):
        _geo(peers=())
    with pytest.raises(FormhpShapeMismatch, match="repeat a rank"):
        _geo(peers=(1, 1))
    with pytest.raises(FormhpShapeMismatch, match="also listed as a peer"):
        _geo(peers=(0, 2))
    with pytest.raises(FormhpShapeMismatch, match="window_bytes"):
        _geo(window_bytes=0)
    with pytest.raises(FormhpShapeMismatch, match="outside the round"):
        seq_of(0, 48)


def test_rank_dtype_and_counter_start_refusals():
    geo = _geo()
    with pytest.raises(FormhpShapeMismatch, match="neither the host"):
        FormhpExchangeV2(PutTransport(FakeFabric(), 5), geo, 5, dtype=DT)
    with pytest.raises(FormhpShapeMismatch, match="bytes but the geometry"):
        FormhpExchangeV2(PutTransport(FakeFabric(), HOST), geo, HOST, dtype=torch.float32)
    with pytest.raises(FormhpShapeMismatch, match="counter_start"):
        FormhpExchangeV2(PutTransport(FakeFabric(), HOST), geo, HOST, dtype=DT, counter_start=-1)


def test_payload_shape_refusals():
    geo = _geo()
    _f, _t, ex = _make(geo, "put")
    h, ids, w = _request()
    with pytest.raises(FormhpShapeMismatch, match="must be int32"):
        ex[HOST].send_request(h, ids.to(torch.int64), w, 0, 0)
    with pytest.raises(FormhpShapeMismatch, match="weights must be fp32"):
        ex[HOST].send_request(h, ids, w.to(torch.bfloat16), 0, 0)
    with pytest.raises(FormhpShapeMismatch, match=r"must be \(rows, 16\)"):
        ex[HOST].send_request(torch.ones(3, 12, dtype=DT), ids, w, 0, 0)
    with pytest.raises(FormhpShapeMismatch, match="do not match h"):
        ex[HOST].send_request(h, ids[:, :1], w, 0, 0)
    with pytest.raises(FormhpShapeMismatch, match="must be fp32"):
        ex[P1].send_partial(h.to(torch.bfloat16), 0, 0, 0, 1)
    with pytest.raises(FormhpShapeMismatch, match="row slot stride"):
        ex[HOST].place_request_chunk(P1, torch.ones(9, HIDDEN, dtype=DT),
                                     torch.zeros(9, TOP_K, dtype=torch.int32),
                                     torch.zeros(9, TOP_K, dtype=torch.float32), 0, 0, 0, 1)


def test_a_header_contradicting_the_flag_is_named():
    geo = _geo()
    fabric, transports, ex = _make(geo, "put")
    # Fake a flag that says "arrived" while the slot still holds a header
    # for chunk 999: the flag said arrived, the bytes did not.
    base = geo.host_part_slot(0, 0)
    bad = torch.tensor([seq_of(3, 5), 999, 1, ROWS], dtype=torch.uint32)
    fabric.windows[HOST][base : base + HEADER_BYTES] = bad.view(torch.uint8)
    # WP11: the use counter is per-window now (slot_use); a hand-set flag must be
    # the value window (3, 5) chunk 0 really carries.
    transports[HOST].set_flag(HOST, geo.host_part_arrive_flag(0, 0), ex[HOST]._use(3, 5, 0))
    host_partial = torch.zeros(ROWS, HIDDEN, dtype=torch.float32)
    with pytest.raises(FormhpHeaderMismatch, match="chunk 999"):
        ex[HOST].collect_partials(3, 5, host_partial, 1, deadline_s=1.0)


def test_put_slots_and_flags_are_disjoint_by_construction():
    geo = _geo()
    slots = [geo.host_part_slot(seat, s) for seat in (0, 1) for s in (0, 1)]
    assert len(set(slots)) == 4
    assert all(s + geo.part_chunk_bytes <= geo.required_host_window_bytes for s in slots)
    assert geo.peer_req_slot(0) + geo.req_chunk_bytes <= geo.required_peer_window_bytes
    assert geo.host_flag_bytes <= min(slots)
    assert geo.peer_flag_bytes <= geo.peer_req_slot(0)


def test_a_short_round_uses_only_the_front_of_its_slot():
    """The window keeps the max stride; stale bytes behind a shorter round's
    rows must not leak into the total (the Form A rule, re-pinned here)."""
    geo = _geo()
    fabric, _t, ex = _make(geo, "put")
    h, ids, w = _request(rows=2, seed=9)
    ex[HOST].send_request(h, ids, w, 0, 0, deadline_s=1.0)
    hr, _ir, _wr, _n = ex[P1].await_request(0, 0, 0, deadline_s=1.0)
    # Poison the tails of BOTH partial slots before the partials are sent.
    for seat in (0, 1):
        base = geo.host_part_slot(seat, 0)
        tail = base + HEADER_BYTES + 2 * HIDDEN * 4
        end = base + geo.part_chunk_bytes
        fabric.windows[HOST][tail:end] = 0xFF  # fp32-viewed: NaN garbage
    host_partial = torch.ones(2, HIDDEN, dtype=torch.float32)
    total = host_partial.clone()
    plan = plan_chunks(2, geo.prefill_sub_chunk_rows)
    for peer in (P1, P2):
        ex[peer].send_partial(hr.to(torch.float32) * 2.0, 0, 0, 0, 1, deadline_s=1.0)
    ex[HOST].collect_chunk(0, 0, 0, plan, total, deadline_s=1.0)
    assert torch.equal(total, host_partial + 2 * (hr.to(torch.float32) + hr.to(torch.float32)))


def test_boot_window_floor_lifts_the_hosts_eager_arrival_deadline(tmp_path, monkeypatch):
    """formhp-bootwindow-1220 (dflash b16): while THIS host's boot window stands, its eager arrival wait (collect_chunk) waits at least the
    boot's deadline -- device 20.12.: the first prefill of a boot whose peers rebuilt their libraries (silent 20 s) ended the boot
    after the 10 s serving deadline. Outside the window the serving deadline holds. MUTANT (no floor in collect_chunk): ~DEADLINE_S."""
    import time

    from flliper.srt import formhp_boot_window as bw

    monkeypatch.setenv(bw.ENV_DIR, str(tmp_path))
    monkeypatch.setenv(bw.ENV_DEADLINE_S, "0.5")
    monkeypatch.setenv(bw.ENV, "1")
    monkeypatch.setenv(bw.ENV_DONE, "1")
    bw.reset_for_tests()
    try:
        geo = _geo()
        _f, _t, ex = _make(geo, "put")
        host_partial = torch.zeros(ROWS, HIDDEN, dtype=torch.float32)
        t0 = time.perf_counter()
        with pytest.raises(FormhpPeerDeadline):
            ex[HOST].collect_partials(3, 5, host_partial, 1, deadline_s=0.05)
        plain = time.perf_counter() - t0
        assert plain < 0.45, plain                                   # no window: the serving deadline
        bw.open_host("test boot")
        t0 = time.perf_counter()
        with pytest.raises(FormhpPeerDeadline) as e:
            ex[HOST].collect_partials(3, 6, host_partial, 1, deadline_s=0.05)
        lifted = time.perf_counter() - t0
        assert lifted >= 0.48, f"the boot window did not lift the eager arrival deadline (waited {lifted:.3f} s)"
        assert e.value.kind == "arrival"                              # a silent peer still ends, by name
    finally:
        bw.close("test end")
        bw.reset_for_tests()
