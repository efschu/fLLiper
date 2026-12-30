# SPDX-License-Identifier: Apache-2.0
"""formhp-se5-1108 (S-E5 stage 3): DEVCOLLECT -- the prefill chunk collected device-ordered (per seat WAIT -> slot out -> CREDIT -> event,
the adds on the compute stream), the host thread never spinning on a peer.

CPU only (the CPU build of the stream ops; the chain runs on the calling thread, ``FormhpExchangeV2.DC_ALLOW_CPU``), on the in-process fabric
with the live shape's four push seats (2x 3080 + 2 V100). The card path (streams, events, the watchdog's release, arrivals on the card) is
the boot smoke / boot measurement."""

from __future__ import annotations

import os
import sys
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt import formhp_devorder as D
from flliper.srt.layers.moe import formhp_exchange as FX
from flliper.srt.layers.moe import formhp_pfcpp
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2, plan_chunks
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H = 16
LAYER = 2
PEERS = (1, 2, 3, 4)


@pytest.fixture(scope="module", autouse=True)
def _cpu_lib():
    formhp_pfcpp.prepare(("cpu",), wait=True)
    if not formhp_pfcpp.se5_available("cpu"):
        pytest.skip(f"cpu stream ops unavailable: {formhp_pfcpp._FAILED.get('cpu')}")
    yield


@pytest.fixture(autouse=True)
def _allow_cpu(monkeypatch):
    monkeypatch.setattr(FormhpExchangeV2, "DC_ALLOW_CPU", True)
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "1")


def _geo(peers=PEERS):
    base = dict(host_rank=0, peers=tuple(peers), hidden_size=H, top_k=2, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=8, buffer_depth=2, layers_per_round=4, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


def _world(peers=PEERS):
    geo = _geo(peers)
    fab = ft.InProcessFabric()
    exs = {r: FormhpExchangeV2(ft.FabricTransport(fab, r), geo, r, dtype=torch.bfloat16) for r in (0, *peers)}
    return geo, exs


def _send(exs, geo, plan, rnd, k, peers):
    _s, c = exs[0]._slice_of(plan, k)
    for p in peers:
        exs[p].send_partial(torch.full((c, H), float(geo.peers.index(p) + 1)), rnd, LAYER, k, plan.n_chunks)


def test_dense_seats_are_collected_by_the_device_path_every_seat_once_credits_out():
    geo, exs = _world()
    host = exs[0]
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    total = torch.zeros(16, H)
    waits0 = host.stats["waits"]
    for k in range(plan.n_chunks):
        _send(exs, geo, plan, 0, k, PEERS)
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
        use = host._use(0, LAYER, k)
        for p in PEERS:   # the credit of every seat is out
            assert exs[p]._read_u32(geo.peer_part_consumed_flag(k % geo.buffer_depth)) == use
        assert host.last_collect is None   # unmeasured on the host: the PFBAL price learns nothing from it
    assert torch.equal(total, torch.full((16, H), 10.0))
    assert host.stats["waits"] == waits0   # the host's flag waits never ran
    st = host._dc()
    assert st["on"] and st["chunks"] == plan.n_chunks and len(st["links"]) == plan.n_chunks * len(PEERS)
    line = host.devcollect_round_end()
    assert line.startswith("FORMHP-SE5-DEVCOLLECT round=0 chunks=2 links=8 modes=host:8 ")
    assert host._dc()["links"] == [] and host.devcollect_round_end() is None


def test_a_late_seat_is_waited_for_by_the_chain_not_by_the_host_spin():
    geo, exs = _world()
    host = exs[0]
    plan = plan_chunks(8, geo.prefill_sub_chunk_rows)
    _send(exs, geo, plan, 0, 0, (2, 3, 4))
    th = threading.Timer(0.05, lambda: _send(exs, geo, plan, 0, 0, (1,)))
    th.start()
    total = torch.zeros(8, H)
    host.collect_chunk(0, LAYER, 0, plan, total, deadline_s=5.0)
    th.join()
    assert torch.equal(total, torch.full((8, H), 10.0))
    assert host.stats.get("ready_collects", 0) == 0 and host.stats.get("scan_cpp", 0) == 0


def _spy_credit_order(monkeypatch, geo, exs, swap=False):
    """Record per link whether the peer's consumed word was ALREADY the new use when the land ran (it must not be)."""
    seen = []
    orig = D.DevOrderChain.link

    def link(self, flag, want, *, land=None, credit=None, peer=None, label=""):
        cons = geo.peer_part_consumed_flag(int(label.split(":")[1]) % geo.buffer_depth)

        def spy_land():
            seen.append(exs[peer]._read_u32(cons) == want)
            if land is not None:
                land()

        if swap:   # the mutant: the credit before the land
            if isinstance(credit, tuple):
                w, v = credit
                formhp_pfcpp.stream_write_u32(w.addr, v, None, device=False, kind="cpu")
            else:
                credit()
            return orig(self, flag, want, land=spy_land, credit=None, peer=peer, label=label)
        return orig(self, flag, want, land=spy_land, credit=credit, peer=peer, label=label)

    monkeypatch.setattr(D.DevOrderChain, "link", link)
    return seen


@pytest.mark.parametrize("mutant", [False, True], ids=["credit-after-land", "mutant-credit-before-land"])
def test_the_credit_goes_out_only_after_the_slot_was_read(monkeypatch, mutant):
    geo, exs = _world()
    host = exs[0]
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    seen = _spy_credit_order(monkeypatch, geo, exs, swap=mutant)
    total = torch.zeros(16, H)
    for k in range(plan.n_chunks):
        _send(exs, geo, plan, 0, k, PEERS)
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
    assert len(seen) == plan.n_chunks * len(PEERS)
    if mutant:
        assert all(seen), "the mutant must be seen: the credit was out before the land"
    else:
        assert not any(seen), "a credit was out before its slot was read"


def test_a_bad_header_is_found_at_the_rounds_end():
    geo, exs = _world()
    host = exs[0]
    plan = plan_chunks(8, geo.prefill_sub_chunk_rows)
    _send(exs, geo, plan, 0, 0, PEERS)
    base = geo.host_part_slot(1, 0)
    host.window[base: base + 4].view(torch.uint32).fill_(12345)   # seat 1's header names another seq
    total = torch.zeros(8, H)
    host.collect_chunk(0, LAYER, 0, plan, total, deadline_s=5.0)   # queued without reading the header ...
    with pytest.raises(FX.FormhpHeaderMismatch):
        host.devcollect_round_end()                                 # ... checked at the round's end


def test_switch_off_is_the_ready_order_host_collect(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "0")
    geo, exs = _world()
    host = exs[0]
    plan = plan_chunks(8, geo.prefill_sub_chunk_rows)
    _send(exs, geo, plan, 0, 0, PEERS)
    total = torch.zeros(8, H)
    host.collect_chunk(0, LAYER, 0, plan, total, deadline_s=5.0)
    assert torch.equal(total, torch.full((8, H), 10.0))
    assert host.stats.get("ready_collects", 0) == 1 and host._dc()["on"] is False
    assert "FLLIPER_FORMHP_SE5_DEVCOLLECT=0" in host._dc()["why"]
    assert host.devcollect_round_end() is None


def test_a_seat_without_a_stream_writable_credit_keeps_the_host_collect_named(monkeypatch, caplog):
    monkeypatch.setattr(ft.FabricTransport, "flag_word", lambda self, dst, off: None if dst == 3 else (int(self.fabric.windows[dst].data_ptr()) + off, False))
    geo, exs = _world()
    host = exs[0]
    plan = plan_chunks(8, geo.prefill_sub_chunk_rows)
    _send(exs, geo, plan, 0, 0, PEERS)
    total = torch.zeros(8, H)
    with caplog.at_level("INFO"):
        host.collect_chunk(0, LAYER, 0, plan, total, deadline_s=5.0)
    assert torch.equal(total, torch.full((8, H), 10.0))
    assert host.stats.get("ready_collects", 0) == 1 and host._dc()["fallback_chunks"] == 1
    assert host._dc()["seat_why"] == {2: "the route has no stream-writable consumed flag"}
    assert any("FORMHP-SE5-DEVCOLLECT SEAT-OFF" in r.getMessage() and "seat 2 (rank 3)" in r.getMessage() for r in caplog.records)


def test_not_the_host_and_no_card_without_the_test_switch(monkeypatch):
    monkeypatch.setattr(FormhpExchangeV2, "DC_ALLOW_CPU", False)
    geo, exs = _world()
    host = exs[0]
    plan = plan_chunks(8, geo.prefill_sub_chunk_rows)
    _send(exs, geo, plan, 0, 0, PEERS)
    host.collect_chunk(0, LAYER, 0, plan, torch.zeros(8, H), deadline_s=5.0)
    assert host._dc()["on"] is False and host._dc()["why"] == "the accumulator is not on a card"


def test_compact_seat_x4_device_path_sums_to_the_dense_reference():
    """The compact seat (x4 V100) through the device collect: hit rows scattered with the device hit count, the whole round equals the dense
    reference byte for byte (pfcompact's scenario), and the deferred compact headers pass at the round's end."""
    import test_formhp_pfcompact_1106 as pcm

    tmap = pcm._tier_map4()
    holder = {}
    orig_world = pcm._world

    def world(geo, pull):
        fab, ex = orig_world(geo, pull=pull)
        holder["host"] = ex[0]
        return fab, ex

    pcm._world = world
    put_cls = pcm._Put
    put_cls.flag_word = lambda self, dst, off: (int(self.fabric.windows[dst].data_ptr()) + int(off), False)   # as FabricTransport.flag_word
    try:
        totals, got_rows, host = pcm._run_round(pcm._geo(), tmap, pcm._arenas(tmap), compact=True, pull=False, mode="random")
    finally:
        pcm._world = orig_world
        del put_cls.flag_word
    st = host._dc()
    assert st["on"] and st["chunks"] > 0 and host.stats.get("ready_collects", 0) == 0
    assert pcm.X4 in host._compact
    line = host.devcollect_round_end()
    assert line is not None and "hdr_unchecked=0" in line


# ---------------------------------------------------------------------------------------------------------------------------------------------
# oomfix-1109 F1 ((b)): the landing buffers of the device collect are released by formhp_pendfree (an event of the
# compute stream after the adds), NOT by Tensor.record_stream -- under the pass pool's route torch 2.11 parks every record_stream'd free until the
# pass ends (0.94 MiB per row and pass: 230v7x9 died twice on the 5090 at 2752 / 2048 rows with a short context).
class _FakePF:
    """formhp_pendfree stand-in: records the order hold -> (adds) -> release."""

    def __init__(self, events, ticket=True):
        self.events, self.ticket = events, ticket
        self.holds, self.releases = [], []

    def hold(self, tensors, streams, rows=0, on_drop=False, on_free=None):
        self.holds.append((len(list(tensors)), list(streams), int(rows)))
        self.events.append("hold")   # pfchunk-1109: ONE hold per chunk (every seat's landing buffer; a compact seat's ridx + n_dev ride along)
        return object() if self.ticket else None

    def release(self, tk, poll="all"):
        self.polls = getattr(self, "polls", []) + [poll]
        if tk is None:   # as formhp_pendfree.release
            return
        self.releases.append(tk)
        self.events.append("release")


class _AddSpy(torch.Tensor):
    log = None

    def add_(self, other, *a, **kw):
        _AddSpy.log.append("add")
        return super().add_(other, *a, **kw)


def test_f1_dense_seats_hold_their_landing_buffers_in_pendfree_and_release_after_the_last_add(monkeypatch):
    geo, exs = _world()
    host = exs[0]
    events = []
    _AddSpy.log = events
    fake = _FakePF(events)
    monkeypatch.setattr(FX, "_pendfree", fake, raising=False)
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    total = torch.zeros(16, H).as_subclass(_AddSpy)
    for k in range(plan.n_chunks):
        _send(exs, geo, plan, 0, k, PEERS)
        n0 = len(events)
        host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
        ev = events[n0:]
        # pfchunk-1109: ONE hold and ONE release per chunk, not one per seat
        assert ev.count("hold") == 1 and ev.count("add") == len(PEERS) and ev.count("release") == 1, ev
        last_add = max(i for i, e in enumerate(ev) if e == "add")
        assert min(i for i, e in enumerate(ev) if e == "release") > last_add, f"the ticket was released before the last add: {ev}"
        assert max(i for i, e in enumerate(ev) if e == "hold") < min(i for i, e in enumerate(ev) if e == "add")
    # one hold per chunk: every seat's landing buffer, [cur]; rows=0 (review oomfix-1109: rows would overwrite the put payload's B/row, the pendfree physics)
    assert all(n == len(PEERS) and len(sts) == 1 and rows == 0 for n, sts, rows in fake.holds)
    assert set(fake.polls) == {"head"}   # the release polls the queue head only, never the whole queue
    assert torch.equal(total.as_subclass(torch.Tensor), torch.full((16, H), 10.0))


def test_f1_a_hold_that_answers_none_keeps_record_stream_the_switch_off_and_the_capture_path():
    class _T:
        def __init__(self):
            self.rs = []

        def record_stream(self, st):
            self.rs.append(st)

    a, b, st = _T(), _T(), object()
    import flliper.srt.formhp_pendfree as pfr

    pfr.reset_for_tests()
    os.environ["FLLIPER_FORMHP_PENDFREE"] = "0"
    try:
        assert FX._dc_hold([a, b], st, rows=8) is None
    finally:
        del os.environ["FLLIPER_FORMHP_PENDFREE"]
        pfr.reset_for_tests()
    assert a.rs == [st] and b.rs == [st]
    # no stream (the CPU build): nothing to record on
    c = _T()
    assert FX._dc_hold([c], None, rows=8) is None and c.rs == []


def test_f1_a_ticket_leaves_record_stream_alone(monkeypatch):
    class _T:
        def record_stream(self, st):
            raise AssertionError("record_stream called although the ticket holds the buffer")

    ev = []
    monkeypatch.setattr(FX, "_pendfree", _FakePF(ev), raising=False)
    assert FX._dc_hold([_T()], object(), rows=3) is not None


def test_f1_compact_seat_holds_ridx_and_ndev_in_the_chunk_ticket_released_after_the_links(monkeypatch):
    import test_formhp_pfcompact_1106 as pcm

    events = []
    fake = _FakePF(events)
    monkeypatch.setattr(FX, "_pendfree", fake, raising=False)
    orig_link = D.DevOrderChain.link

    def link(self, *a, **kw):
        events.append("link")
        return orig_link(self, *a, **kw)

    monkeypatch.setattr(D.DevOrderChain, "link", link)
    tmap = pcm._tier_map4()
    orig_world = pcm._world
    put_cls = pcm._Put
    put_cls.flag_word = lambda self, dst, off: (int(self.fabric.windows[dst].data_ptr()) + int(off), False)
    try:
        pcm._run_round(pcm._geo(), tmap, pcm._arenas(tmap), compact=True, pull=False, mode="random")
    finally:
        pcm._world = orig_world
        del put_cls.flag_word
    # pfchunk-1109: a chunk's ticket = the seats' landing buffers + 2 tensors (ridx, n_dev) per compact seat; ONE hold, ONE release per chunk, and the
    # hold comes after every link of the chunk (the lands, the readers of ridx / n_dev, are queued) and before its release
    assert events.count("hold") == events.count("release") and events.count("link") > 0
    assert fake.holds and all(h[0] == 4 + 2 for h in fake.holds), fake.holds   # 4 seats (PEERS of the pfcompact world), seat X4 compact: + ridx + n_dev
    for h in [i for i, e in enumerate(events) if e == "hold"]:
        before = events[:h]
        nxt = events[h + 1:]
        assert "release" in nxt and (not before or "link" in before), events
        assert "link" not in nxt[:nxt.index("release")], f"a link after the chunk's hold: {events[h:h + 6]}"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review oomfix-1109 (Punkt 4): a MODEL of torch 2.11's parking rule over a whole pass -- does F1 really take the 0.94 MiB/row away?
# torch 2.11 under the pass pool's route (captures_underway non-empty): a block freed WITH stream_uses (record_stream) is parked without an event
# until the pass ends, whichever stream allocated it; a block freed WITHOUT stream_uses goes straight back to its pool. The model runs the real
# _collect_chunk_device over every layer of a pass (the CPU build: the substitute stream S stands for cur, the real formhp_pendfree with events that
# the "device" passes one layer behind the host -- the design's host lead) and books, at every window entry, the landing bytes still pinned beyond
# their own layer: parked (record_stream'd, dead) + alive from an earlier layer. Live shape: 48 layers x 4 dense seats x 2560 x 2 B = 0.9375 MiB/row
# parked (230v7x9: 0.918), the fix's bound 2 layers x 4 x 5120 B = 0.039 MiB/row (acceptance <= 0.04).
def _park_model_pass(monkeypatch, pendfree_on: bool, layers: int = 4):
    import weakref

    import flliper.srt.formhp_oom_retry as OR
    import flliper.srt.formhp_pendfree as pfr

    monkeypatch.setenv("FLLIPER_FORMHP_PENDFREE", "1" if pendfree_on else "0")
    geo = _geo()
    geo = FormhpExchangeGeometry(**{**{k: getattr(geo, k) for k in ("host_rank", "peers", "hidden_size", "top_k", "dtype_bytes", "max_decode_rows",
                                                                       "prefill_sub_chunk_rows", "buffer_depth")}, "layers_per_round": layers,
                                    "window_bytes": geo.window_bytes})
    fab = ft.InProcessFabric()
    exs = {r: FormhpExchangeV2(ft.FabricTransport(fab, r), geo, r, dtype=torch.bfloat16) for r in (0, *PEERS)}
    host = exs[0]
    m = {"L": 0, "alive": {}, "parked": 0, "recorded": set(), "rs_calls": 0}

    class _Ev:
        def __init__(self, st):
            self.layer = m["L"]

        def query(self):   # the device runs one layer behind the host: at window entry L it passed everything recorded in layer <= L - 2
            return self.layer <= m["L"] - 2

    pfr.reset_for_tests()
    pfr._PF = pfr.PendFree(event_factory=_Ev, capturing=lambda: False)
    S = object()   # stands for the compute stream (None on the CPU build)
    real_hold = FX._dc_hold
    monkeypatch.setattr(FX, "_dc_hold", lambda tensors, stream, rows=0, on_free=None: real_hold(tensors, S if stream is None else stream, rows, on_free=on_free))

    def _rs(self, stream):
        m["rs_calls"] += 1
        m["recorded"].add(id(self))

    monkeypatch.setattr(torch.Tensor, "record_stream", _rs)

    def _died(key, nbytes):
        m["alive"].pop(key, None)
        if key in m["recorded"]:
            m["recorded"].discard(key)
            m["parked"] += nbytes   # stream_uses + route standing: parked until the pass ends

    real_alloc = OR.alloc_staged

    def spy(fn, nbytes, what, device=None, **kw):
        got = real_alloc(fn, nbytes, what, device, **kw)
        t = got[0]   # oomfix-1109 stage 2: land()'s staged allocation answers (part, in_slot); the model tracks the landing buffer itself
        key = id(t)
        m["alive"][key] = (m["L"], int(nbytes))
        weakref.finalize(t, _died, key, int(nbytes))
        return got

    monkeypatch.setattr(OR, "alloc_staged", spy)
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    rows = 16
    worst = 0
    try:
        for layer in range(layers + 1):
            m["L"] = layer
            pfr.window_entry(layer)   # formhp_worker_forward: every prefill window entry polls
            pinned = m["parked"] + sum(nb for (lay, nb) in m["alive"].values() if lay < layer)
            worst = max(worst, pinned)
            if layer == layers:
                break
            total = torch.zeros(rows, H)
            for k in range(plan.n_chunks):
                _s, c = host._slice_of(plan, k)
                for p in PEERS:
                    exs[p].send_partial(torch.full((c, H), float(geo.peers.index(p) + 1)), 0, layer, k, plan.n_chunks)
                host.collect_chunk(0, layer, k, plan, total, deadline_s=5.0)
            assert torch.equal(total, torch.full((rows, H), 10.0))
        host.devcollect_round_end()
    finally:
        pfr.reset_for_tests()
    isz = geo.partial_dtype(8, plan.n_chunks).itemsize
    return worst / rows, m["rs_calls"], len(PEERS) * H * isz


def test_review_park_model_record_stream_parks_every_layer_of_the_pass(monkeypatch):
    per_row, rs, seat_row = _park_model_pass(monkeypatch, pendfree_on=False, layers=4)
    assert rs > 0
    assert per_row >= 4 * seat_row, (per_row, seat_row)   # the old path: every layer's landing buffers parked until the pass ends (48 x 4 x 5120 B = 0.94 MiB/row live)


def test_review_park_model_pendfree_pins_at_most_two_layers_of_landing_buffers(monkeypatch):
    per_row, rs, seat_row = _park_model_pass(monkeypatch, pendfree_on=True, layers=4)
    assert rs == 0                                         # no landing buffer carries a stream use
    assert per_row <= 2 * seat_row, (per_row, seat_row)    # live: <= 2 x 4 x 5120 B = 0.039 MiB/row, independent of the pass's 48 layers
    assert 48 * 4 * 2560 * 2 / float(1 << 20) > 0.9 and 2 * 4 * 2560 * 2 / float(1 << 20) <= 0.04


# ---------------------------------------------------------------------------------------------------------------------------------------------
# pfchunk-1109 (230v7xa: issue_ms 45.0 -> 50.5 ms per 48-chunk pass after F1): the cost of the pendfree bookkeeping is O(chunks) per pass, not
# O(chunks x seats), and the release does not poll the whole queue. The real formhp_pendfree with events that the "device" passes two layers behind.
def _pf_counts_pass(monkeypatch, layers=6):
    import flliper.srt.formhp_pendfree as pfr

    monkeypatch.setenv("FLLIPER_FORMHP_PENDFREE", "1")
    geo = _geo()
    geo = FormhpExchangeGeometry(**{**{k: getattr(geo, k) for k in ("host_rank", "peers", "hidden_size", "top_k", "dtype_bytes", "max_decode_rows",
                                                                       "prefill_sub_chunk_rows", "buffer_depth")}, "layers_per_round": layers,
                                    "window_bytes": geo.window_bytes})
    fab = ft.InProcessFabric()
    exs = {r: FormhpExchangeV2(ft.FabricTransport(fab, r), geo, r, dtype=torch.bfloat16) for r in (0, *PEERS)}
    host = exs[0]
    m = {"L": 0, "queries": 0, "events": 0}

    class _Ev:
        def __init__(self, st):
            self.layer = m["L"]
            m["events"] += 1

        def query(self):
            m["queries"] += 1
            return self.layer <= m["L"] - 2

    pfr.reset_for_tests()
    pf = pfr._PF = pfr.PendFree(event_factory=_Ev, capturing=lambda: False)
    S = object()   # stands for the compute stream (None on the CPU build)
    real_hold = FX._dc_hold
    monkeypatch.setattr(FX, "_dc_hold", lambda tensors, stream, rows=0, on_free=None: real_hold(tensors, S if stream is None else stream, rows, on_free=on_free))
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    q_collect = 0
    try:
        for layer in range(layers):
            m["L"] = layer
            pfr.window_entry(layer)
            q0 = m["queries"]
            total = torch.zeros(16, H)
            for k in range(plan.n_chunks):
                _s, c = host._slice_of(plan, k)
                for p in PEERS:
                    exs[p].send_partial(torch.full((c, H), float(geo.peers.index(p) + 1)), 0, layer, k, plan.n_chunks)
                host.collect_chunk(0, layer, k, plan, total, deadline_s=5.0)
            q_collect += m["queries"] - q0
        stats = dict(pf.stats)   # before the round's end: its one full poll (review pfchunk-1109 H1) is not part of the per-chunk figures
        line = host.devcollect_round_end()
    finally:
        pfr.reset_for_tests()
    return plan.n_chunks * layers, stats, m, q_collect, line


def test_pfchunk_pendfree_bookkeeping_is_per_chunk_not_per_seat_and_the_release_polls_only_the_head(monkeypatch):
    chunks, stats, m, q_collect, line = _pf_counts_pass(monkeypatch)
    assert len(PEERS) >= 2 and chunks >= 6
    assert stats["holds"] == chunks and stats["released"] == chunks, stats          # one ticket per chunk (before: chunks x seats)
    assert m["events"] == chunks, m                                                  # one event per chunk (one stream: cur)
    # the release polls (head only) are one per chunk; the queue's full poll is the window entry's, not the release's
    assert stats.get("head_polls", 0) == chunks, stats
    assert stats["polls"] == 6, stats                                                # = the window entries of the test, no poll from a release
    # event queries inside the collects: each entry is found done at most once + one failed query per head poll -- never the whole queue per release
    assert q_collect <= 2 * chunks, (q_collect, chunks)
    # the effect is in the round's line
    assert f"pf_tickets={chunks} " in line and f"pf_polls={chunks}" in line, line


# ---------------------------------------------------------------------------------------------------------------------------------------------
# review pfchunk-1109 A1: the exception path of the chunk ticket. A chunk that dies half queued releases ONE ticket over what its seats left on cur and
# on the chain streams (later than the old per-buffer records, never earlier); a chunk refused on its FIRST seat holds nothing and puts the compact
# entries back. (The CPU build has no streams: the ticket's stream list is [cur] + chain streams = [] here; the order and the count are the contract.)
def _one_chunk_world(monkeypatch, refuse_on=None, compact_seats=()):
    geo, exs = _world()
    host = exs[0]
    events = []
    fake = _FakePF(events)
    monkeypatch.setattr(FX, "_pendfree", fake, raising=False)
    monkeypatch.setattr(host, "_compact", {PEERS[s]: 1 for s in compact_seats}, raising=False)
    calls = {"n": 0}
    orig_link = D.DevOrderChain.link

    def link(self, *a, **kw):
        calls["n"] += 1
        if refuse_on is not None and calls["n"] == refuse_on:
            events.append("refused")
            return None
        events.append("link")
        return orig_link(self, *a, **kw)

    monkeypatch.setattr(D.DevOrderChain, "link", link)
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    _send(exs, geo, plan, 0, 0, PEERS)
    return geo, host, plan, events, fake


def test_pfchunk_a1a_refusal_on_the_second_seat_releases_one_ticket_over_the_queued_seat_and_raises(monkeypatch):
    from flliper.srt.layers.moe.formhp_exchange import FormhpTransportUnusable

    geo, host, plan, events, fake = _one_chunk_world(monkeypatch, refuse_on=2)
    total = torch.zeros(16, H)
    with pytest.raises(FormhpTransportUnusable, match="refused after 1 seat"):
        host.collect_chunk(0, LAYER, 0, plan, total, deadline_s=5.0)
    assert len(fake.holds) == 1 and fake.holds[0][0] == 1 and fake.holds[0][2] == 0, fake.holds     # exactly the one queued seat's part, rows=0
    assert events.count("hold") == 1 and events.count("release") == 1, events
    assert events.index("refused") < events.index("hold") < events.index("release"), events
    assert fake.polls == ["all"]   # the exception path takes the safe default: one full poll


def test_pfchunk_a1b_header_mismatch_on_a_compact_seat_after_a_dense_one_releases_the_dense_part(monkeypatch):
    from flliper.srt.layers.moe.formhp_exchange import FormhpHeaderMismatch

    geo, host, plan, events, fake = _one_chunk_world(monkeypatch, compact_seats=(1,))   # seat 1 is compact, but sent a dense partial: no compact put
    total = torch.zeros(16, H)
    with pytest.raises(FormhpHeaderMismatch, match="without a compact put"):
        host.collect_chunk(0, LAYER, 0, plan, total, deadline_s=5.0)
    assert len(fake.holds) == 1 and fake.holds[0][0] == 1, fake.holds       # seat 0's part
    assert events.count("link") == 1 and events.index("link") < events.index("hold") < events.index("release"), events


def test_pfchunk_a1c_refusal_on_the_first_seat_holds_nothing_and_puts_the_compact_entries_back(monkeypatch):
    geo, host, plan, events, fake = _one_chunk_world(monkeypatch, refuse_on=1, compact_seats=(0,))
    seq = FX.seq_of(0, LAYER, geo.layers_per_round)
    key = (seq % FX.SEQ_MODULUS, 0, 0)
    ent, nd = (torch.arange(8, dtype=torch.int32), None), (torch.tensor(8, dtype=torch.int32), None)
    host._compact_puts[key] = ent
    host._compact_ndev = {key: nd}
    total = torch.zeros(16, H)
    assert host._collect_chunk_device(0, LAYER, 0, plan, total, [(0, PEERS[0])]) is None   # the named fallback, not a raise
    assert fake.holds == [] and "hold" not in events and "release" not in events, events
    assert host._compact_puts.get(key) is ent and host._compact_ndev.get(key) is nd        # back where the host collect finds them
    assert host._dc()["hdr_n"] == 0                                                         # the header row is given back


# review pfchunk-1109 H1: the head polls of the chunk releases leave what stands behind a pending head of ANOTHER stream; the round's end polls once in full
# (inside the pass, O(Q) once). H2: pf_polls counts this release's own head poll -- a full poll of another thread in between does not count.
def test_pfchunk_h1_h2_the_rounds_end_polls_the_queue_once_and_pf_polls_counts_only_own_head_polls(monkeypatch):
    import flliper.srt.formhp_pendfree as pfr

    monkeypatch.setenv("FLLIPER_FORMHP_PENDFREE", "1")
    geo, exs = _world()
    host = exs[0]
    m = {"done": False}

    class _Ev:
        def __init__(self, st):
            self.foreign = st == "foreign"

        def query(self):
            return False if self.foreign else m["done"]

    pfr.reset_for_tests()
    pf = pfr._PF = pfr.PendFree(event_factory=_Ev, capturing=lambda: False)
    S = object()
    real_hold = FX._dc_hold
    monkeypatch.setattr(FX, "_dc_hold", lambda tensors, stream, rows=0, on_free=None: real_hold(tensors, S if stream is None else stream, rows, on_free=on_free))
    orig_head = pf.poll_head

    def head_plus_foreign_full_poll():   # another thread's full poll lands between the release and its own head poll
        pf.stats["polls"] += 1
        return orig_head()

    pf.poll_head = head_plus_foreign_full_poll
    try:
        foreign = torch.zeros(4)
        pfr.release(pfr.hold((foreign,), ["foreign"], rows=0), poll="none")   # a head that never passes (another stream's entry)
        del foreign
        plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
        total = torch.zeros(16, H)
        for k in range(plan.n_chunks):
            _send(exs, geo, plan, 0, k, PEERS)
            host.collect_chunk(0, LAYER, k, plan, total, deadline_s=5.0)
        st = host._dc()
        assert st["pf_tickets"] == plan.n_chunks and st["pf_polls"] == plan.n_chunks, (st["pf_tickets"], st["pf_polls"])   # H2
        assert pf.stats["freed"] == 0 and len(pf._queue) == plan.n_chunks + 1       # the foreign head blocks the head polls: nothing freed
        m["done"] = True                                                            # the chunks' events passed; the foreign head still pends
        full0 = pf.stats["polls"]
        line = host.devcollect_round_end()
        assert pf.stats["polls"] == full0 + 1, "the round's end did not poll the queue once"          # H1
        assert pf.stats["freed"] == plan.n_chunks and len(pf._queue) == 1, (pf.stats, len(pf._queue))  # what stood behind the foreign head is back
        assert f"pf_tickets={plan.n_chunks} " in line and f"pf_polls={plan.n_chunks}" in line, line
    finally:
        pfr.reset_for_tests()
