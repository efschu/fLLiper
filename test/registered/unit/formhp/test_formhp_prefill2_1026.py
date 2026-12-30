# SPDX-License-Identifier: Apache-2.0
"""formhp-prefill2-1026: the prefill window's host-side ordering.

Pinned here (CPU only, fake CUDA objects where a stream is involved):
  * a peer's partial leaves the host-staged inbox on a dedicated inbox stream: the host waits for THAT copy's event only
    (never the compute stream), the compute stream waits for it on the device, the copy's buffer is kept alive for the
    compute stream; ``FLLIPER_FORMHP_INBOX_ASYNC=0`` is the old synchronous copy; a CPU accumulator keeps ``.to``;
  * in a prefill window with the cold stream, the host tier of EVERY chunk is queued before the cold stream (it no longer
    waits behind the cold experts' copies), results equal the dense reference.
One file, plain pytest (never -n).
"""

from __future__ import annotations

import contextlib
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

sys.path.insert(0, os.path.dirname(__file__))


class _FakeDev:
    """Stands for a CUDA tensor: logs copy_ / record_stream."""

    def __init__(self, shape, dtype, log):
        self.shape, self.dtype, self.log = shape, dtype, log

    def copy_(self, src, non_blocking=False):
        self.log.append(("copy", non_blocking))
        self.src = src
        return self

    def record_stream(self, s):
        self.log.append(("record_stream", s.name))


def _fake_cuda(monkeypatch, log):
    class Ev:
        def record(self, stream=None):
            log.append(("record", getattr(stream, "name", None)))

        def synchronize(self):
            log.append(("event_sync",))

    class St:
        def __init__(self, name="inbox", device=None):
            self.name = name

        def wait_event(self, ev):
            log.append(("wait_event", self.name))

        def synchronize(self):
            log.append(("stream_sync", self.name))

    cur = St("compute")
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: St("inbox"))
    monkeypatch.setattr(torch.cuda, "Event", Ev)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


def _exchange():
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2

    ex = FormhpExchangeV2.__new__(FormhpExchangeV2)
    ex.stats = {}
    return ex


def test_inbox_copy_waits_for_its_own_event_only(monkeypatch):
    from flliper.srt.layers.moe import formhp_exchange as X

    log = []
    _fake_cuda(monkeypatch, log)
    real_empty = torch.empty
    monkeypatch.setattr(X.torch, "empty", lambda shape, dtype=None, device=None: _FakeDev(shape, dtype, log)
                        if (device is not None and torch.device(device).type == "cuda") else real_empty(shape, dtype=dtype))
    ex = _exchange()
    part = torch.randn(4, 8)
    dev = ex._inbox_to_device(part, torch.device("cuda", 0), [])   # rsrest-1109: a caller always passes its ticket list; no route stands here -> record_stream
    assert isinstance(dev, _FakeDev) and dev.src is part
    assert log == [("copy", True), ("record", "inbox"), ("event_sync",), ("wait_event", "compute"),
                   ("record_stream", "compute")]
    assert not any(e[0] == "stream_sync" for e in log)  # never a whole-stream sync
    assert ex.stats["inbox_async"] == 1


def test_inbox_copy_switch_and_cpu_accumulator(monkeypatch):
    ex = _exchange()
    part = torch.randn(3, 5)
    got = ex._inbox_to_device(part, torch.device("cpu"), [])
    assert torch.equal(got, part) and "inbox_async" not in ex.stats
    monkeypatch.setenv("FLLIPER_FORMHP_INBOX_ASYNC", "0")
    ex2 = _exchange()
    assert ex2._inbox_async() is False
    calls = []

    class P:
        def to(self, device):
            calls.append(device)
            return "synced"

    assert ex2._inbox_to_device(P(), torch.device("cuda", 0), []) == "synced" and calls


@pytest.fixture
def rig_factory():
    import test_formhp_worker_forward_wp11 as wp11

    rigs = []

    def make(**kw):
        r = wp11.Rig(**kw)
        rigs.append(r)
        return r

    yield make
    for r in rigs:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


def test_host_tier_of_every_chunk_is_queued_before_the_cold_stream(rig_factory):
    import test_formhp_prefill_stream_1026 as p1

    rig = rig_factory()
    tier_calls = []
    inner = rig.host.host_experts

    def counting(layer, h, slots, w):
        tier_calls.append((rig.host.round_no, layer, int(h.shape[0])))
        return inner(layer, h, slots, w)

    rig.host.host_experts = counting
    seen = []

    class OrderedStream(p1.FakeStream):
        def __call__(self, layer, h, slots, w):
            seen.append(sum(1 for r, l, _n in tier_calls if r == rig.host.round_no and l == layer))
            return super().__call__(layer, h, slots, w)

    rig.host.cold_stream = OrderedStream(rig)
    rig.host.prefillclock.emit = lambda line: None
    rig.forward(12)  # 2 sub-chunks of 8 / 4 rows; every layer checked against the dense reference
    rig.close()
    assert seen and all(n == 2 for n in seen)  # both chunks' host tier queued before the stream ran
    assert rig.cold_calls == 0


# ---------------------------------------------------------------------------------------------------------------------
# peer partials in the experts' own precision --------------------------------------------------------------------------------------------------------------------
# -
HX, KX = 16, 3


def _geo(partial_bytes, sub=8):
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry

    base = dict(host_rank=0, peers=(1, 2), hidden_size=HX, top_k=KX, max_decode_rows=4, prefill_sub_chunk_rows=sub,
                buffer_depth=2, layers_per_round=4, window_bytes=1, prefill_partial_bytes=partial_bytes)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


def _exchanges(geo):
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2
    from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric

    fabric = InProcessFabric()
    return {r: FormhpExchangeV2(FabricTransport(fabric, r), geo, r, dtype=torch.bfloat16) for r in (0, 1, 2)}


def test_partial_dtype_rule():
    from flliper.srt.layers.moe.formhp_exchange import FormhpShapeMismatch

    g2, g4 = _geo(2), _geo(4)
    assert g2.partial_dtype(4, 1) == torch.float32           # decode window: fp32 (captured kernels)
    assert g2.partial_dtype(5, 1) == torch.bfloat16          # more rows than a decode window
    assert g2.partial_dtype(2, 3) == torch.bfloat16          # the small tail chunk of a prefill window
    assert all(g4.partial_dtype(r, n) == torch.float32 for r, n in ((4, 1), (5, 1), (2, 3)))
    assert g2.part_chunk_bytes == g4.part_chunk_bytes        # the slot stays fp32-sized: no window change
    with pytest.raises(FormhpShapeMismatch):
        _geo(3)


def _bf16_origin(rows, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, HX, generator=g) * 3).to(torch.bfloat16)  # what the Marlin call returns


@pytest.mark.parametrize("rows", [12, 3])
def test_bf16_wire_total_is_bit_identical_to_the_fp32_wire(rows):
    """The peer's partial IS bf16 (the Marlin output widened to fp32 by the tier): the bf16 wire equals fp32 -> bf16 bit
    for bit and the host's fp32 total is bit-identical to the fp32 wire's; a decode window keeps the fp32 wire."""
    from flliper.srt.layers.moe.formhp_exchange import plan_chunks

    totals = {}
    for pb in (2, 4):
        geo = _geo(pb)
        ex = _exchanges(geo)
        plan = plan_chunks(rows, geo.prefill_sub_chunk_rows)
        host_part = torch.randn(rows, HX, generator=torch.Generator().manual_seed(9))
        parts = {p: _bf16_origin(rows, p) for p in (1, 2)}
        total = host_part.clone()
        for k, (s, c) in enumerate(plan):
            for p in (1, 2):
                ex[p].send_partial(parts[p][s : s + c].float(), 0, 1, k, plan.n_chunks)
            ex[0].collect_chunk(0, 1, k, plan, total)
            if pb == 2:
                slot_dt = geo.partial_dtype(c, plan.n_chunks)
                assert slot_dt == (torch.bfloat16 if rows > geo.max_decode_rows else torch.float32)
        totals[pb] = total
        expect = host_part.clone()
        expect += parts[1].float()
        expect += parts[2].float()
        assert torch.equal(total, expect)
    assert torch.equal(totals[2], totals[4])


def test_prefill_partial_bytes_follows_the_tier_precision(monkeypatch):
    from flliper.srt import formhp_construct as fc

    assert fc.prefill_partial_bytes(True) == 2 and fc.prefill_partial_bytes(False) == 4
    monkeypatch.setenv("FLLIPER_FORMHP_PARTIAL_BF16", "0")
    assert fc.prefill_partial_bytes(True) == 4


# ---------------------------------------------------------------------------------------------------------------------
# the prefill chunk: launcher derivation + the plan's booking
# ---------------------------------------------------------------------------------------------------------------------
def test_prefill_chunk_tokens_derivation(monkeypatch):
    from flliper.srt.pdflip import formhp_launch as F

    assert F.prefill_chunk_tokens(env_value=0, max_prefill_tokens=16384) == 16384
    assert F.prefill_chunk_tokens(env_value=0) == 16384  # the server's own --max-prefill-tokens default
    assert F.prefill_chunk_tokens(env_value=5000) == 4096  # whole exchange sub-chunks
    assert F.prefill_chunk_tokens(env_value=100) == 2048  # never below one sub-chunk
    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_CHUNK_TOKENS", "8192")
    assert F.prefill_chunk_tokens() == 8192


def test_launcher_group_d_chunk_is_form_b_only(monkeypatch):
    from flliper.srt.pdflip import launcher as Lr

    monkeypatch.setitem(Lr._SPEC_FORM, "formhp", False)
    assert Lr._d_chunked_prefill_tokens() == Lr.CHUNKED_PREFILL_TOKENS == 4096
    monkeypatch.setitem(Lr._SPEC_FORM, "formhp", True)
    assert Lr._d_chunked_prefill_tokens() == 16384


def test_plan_books_the_chunk_transient_from_the_measured_slope():
    from flliper.srt import formhp_plan as P

    assert P.prefill_chunk_growth_mib(4096) == P.PREFILL_GROWTH_MEASURED_MIB == 747.0
    assert P.prefill_chunk_growth_mib(1024) == 747.0  # the measured anchor is the floor
    g16 = P.prefill_chunk_growth_mib(16384)
    assert abs(g16 - (747.0 + (925.0 - 519.0) / 4066 * 12288)) < 1e-6
    a = P.FormHPPosts.measured_formb(2.51)
    b = P.FormHPPosts.measured_formb(2.51, prefill_chunk_tokens=16384)
    # formhp-planer-1026: the chunk's growth is booked in the allocator-cache post (measured at 4096 rows + the slope), less the
    # HC mix block peak that its own post books (formhp-dense-1026: never booked twice)
    assert b.host_runtime_gib == a.host_runtime_gib
    # formhp-dense-1026 books the hc mix block peak as its own post; the allocator-cache growth gives those MiB back
    hc16 = P.hc_mix_transient_mib(16384)
    assert abs((b.allocator_cache_gib - a.allocator_cache_gib) * 1024 - (g16 - 747.0 - hc16)) < 1e-6
    assert abs((b.allocator_cache_gib + b.hc_mix_transient_gib) * 1024 - (a.allocator_cache_gib * 1024 + g16 - 747.0)) < 1e-6
    assert "16384-row chunk" in b.source_of("allocator_cache_gib")[1]
    # formhp-hostslots-1026: with the chunk room the posts keep only the decode cache -- the chunk size books nothing fixed
    ra, rb = P.chunk_room_posts(a), P.chunk_room_posts(b)
    assert ra.allocator_cache_gib == rb.allocator_cache_gib == P.DECODE_ALLOC_CACHE_MIB / 1024.0
    assert rb.hc_mix_transient_gib == rb.ple_conv_transient_gib == 0.0


def test_boot_plan_spends_host_slots_on_the_bigger_chunk():
    from flliper.srt import formhp_construct as fc

    # without the chunk room the chunk is a fixed host post (formhp-hostslots-1026: with the room it is lent from the slots)
    base = dict(budgets_mib=(32607, 20480, 20480), card_names=("rank0", "rank1", "rank2"), chunk_room=False)
    p4 = fc.solve_boot_plan(fc.BootInputs(**base))
    p16 = fc.solve_boot_plan(fc.BootInputs(prefill_chunk_tokens=16384, **base))
    assert fc.solve_boot_plan(fc.BootInputs(prefill_chunk_tokens=4096, **base)).slots_of("host") == p4.slots_of("host")
    assert p16.slots_of("host") < p4.slots_of("host")
    assert p16.slots_of("peer1") == p4.slots_of("peer1")  # the peers' transient is per sub-chunk
    room = dict(base, chunk_room=True)
    r4 = fc.solve_boot_plan(fc.BootInputs(**room))
    r16 = fc.solve_boot_plan(fc.BootInputs(prefill_chunk_tokens=16384, **room))
    assert r16.slots_of("host") == r4.slots_of("host") > p16.slots_of("host")  # the chunk size no longer costs host slots


# ---------------------------------------------------------------------------------------------------------------------
# no host sync in a streamed prefill window's classify
# ---------------------------------------------------------------------------------------------------------------------
class _Observer:
    """A heat observer with both entry points: ``__call__(layer, ids)`` (the synced path) and ``counts(layer, row)``."""

    def __init__(self, E):
        self.E = E
        self.rows = {}

    def __call__(self, layer, ids):
        self.counts(layer, torch.bincount(ids.reshape(-1).long(), minlength=self.E))

    def counts(self, layer, row):
        self.rows.setdefault(layer, []).append(row.clone())


def _round_lines(rig_factory, monkeypatch, nosync):
    import test_formhp_prefill_stream_1026 as p1
    from flliper.srt.formhp_instruments import parse_round_line

    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_NOSYNC", "1" if nosync else "0")
    rig = rig_factory(overflow_threshold=1)
    assert rig.host.prefill_nosync is nosync
    rig.host.cold_stream = p1.FakeStream(rig)
    rig.host.prefillclock.emit = lambda line: None
    obs = _Observer(rig.tmap.num_experts)
    rig.host.observe = obs
    rig.forward(12)
    rig.forward(12)
    rig.close()
    lines = [parse_round_line(x) for x in rig.collector.lines]
    return lines, obs.rows, rig.host.overflow_events


def test_nosync_round_records_equal_the_synced_ones(rig_factory, monkeypatch):
    a_lines, a_rows, a_over = _round_lines(rig_factory, monkeypatch, nosync=True)
    b_lines, b_rows, b_over = _round_lines(rig_factory, monkeypatch, nosync=False)
    assert len(a_lines) == len(b_lines) == 2
    for a, b in zip(a_lines, b_lines):
        for key in ("cold_total", "cold_counts", "overflow", "overflow_layers"):
            assert a[key] == b[key], key
    assert a_over == b_over >= 1
    assert sorted(a_rows) == sorted(b_rows)
    for layer in a_rows:
        assert all(torch.equal(x, y) for x, y in zip(a_rows[layer], b_rows[layer]))


def test_nosync_out_of_range_id_is_still_refused_by_name(rig_factory):
    """No-sync: the host's range verdict is read at the round end, so an out-of-range router id reaches the peers first; the
    peer's own classify refuses it BY NAME (TierMapError) and the host's wait on that window ends (no silent wrong sum)."""
    import test_formhp_prefill_stream_1026 as p1
    import test_formhp_worker_forward_wp11 as wp11
    import formhp_wp11_kit as kit
    from flliper.srt.layers.moe.formhp_tier_map import TierMapError

    rig = rig_factory(peer_deadline_s=1.0)
    rig.host.deadline_s = 1.0
    rig.host.cold_stream = p1.FakeStream(rig)
    rig.host.prefillclock.emit = lambda line: None
    rnd = rig.host.round_no
    with pytest.raises(Exception) as got:
        for layer in range(wp11.L):
            h = kit.make_h(rnd, layer, 12)
            ids, w = kit.make_route(rnd, layer, 12)
            if layer == 1:
                ids = ids.clone()
                ids[0, 0] = rig.tmap.num_experts + 3  # out of range
            rig.host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(rig.W, h))
    rig.stop.set()
    for t in rig.threads:
        t.join(10.0)
    assert isinstance(got.value, TierMapError) or any(isinstance(e, TierMapError) for e in rig.errors), (got.value, rig.errors)


def test_put_stream_only_on_a_card_and_switchable(monkeypatch, rig_factory):
    rig = rig_factory()
    assert rig.host.prefill_put_stream is True
    assert rig.host._put_stream_for(torch.zeros(2, 2)) is None  # CPU rows: the old in-stream puts
    rig.close()
    monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_PUT_STREAM", "0")
    rig2 = rig_factory()
    assert rig2.host.prefill_put_stream is False
    rig2.close()


# ---------------------------------------------------------------------------------------------------------------------
# cross-layer prefetch of a stream-all chunk
# ---------------------------------------------------------------------------------------------------------------------
def _cs_and_window(prefetch, layers=3, wave=4):
    import test_formhp_prefill_stream_1026 as p1
    from flliper.srt.layers.moe import formhp_cold_stream as CS

    arenas = {l: [p1.expert(100 * l + 10 * i + 1) for i in range(p1.E)] for l in range(layers)}
    cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=wave, stream_all_min=1, sub_chunk_rows=8,
                              tier_fn=p1.marlin_dense_tier_fn, pin=False, prefetch=prefetch)
    return p1, arenas, cs


def test_prefetch_lands_the_next_layers_first_waves_and_results_are_unchanged():
    p1, arenas, cs = _cs_and_window(True)
    _p, _a, ref_cs = _cs_and_window(False)
    for layer in range(3):
        h, slots, w = p1.window(10 + layer)
        got = cs(layer, h, slots, w)
        ref = ref_cs(layer, h, slots, w)
        assert torch.equal(got, ref)
        p1.assert_near(got, p1.dense_reference(arenas[layer], h, slots, w))
    # layers 1 and 2 each found their first two waves already copied; the last layer queues nothing
    assert cs.stats["prefetched_waves"] == 4 and cs.stats["prefetch_hits"] == 4
    assert cs._ring is not None and not cs._ahead
    cs.end_round()
    assert cs._ring is None and cs._next_half == 0
    assert ref_cs.stats["prefetch_hits"] == 0 and ref_cs._ring is None


def test_prefetch_reads_the_arena_when_copied_and_a_small_chunk_drops_the_ring():
    p1, arenas, cs = _cs_and_window(True)
    h, slots, w = p1.window(3)
    cs(0, h, slots, w)  # queues layer 1's first waves now
    assert 1 in cs._ahead
    cs.stream_all_min = 1 << 30  # a routed-only chunk next: the ring and the queued prefetch are dropped
    got = cs(1, h, slots, w)
    assert cs._ring is None and not cs._ahead and cs.stats["prefetch_hits"] == 0
    p1.assert_near(got, p1.dense_reference(arenas[1], h, slots, w))


def test_window_ends_the_round_of_the_stream(rig_factory):
    import test_formhp_prefill_stream_1026 as p1

    rig = rig_factory()
    ends = []

    class Ending(p1.FakeStream):
        def end_round(self):
            ends.append(self.rig.host.round_no)

    rig.host.cold_stream = Ending(rig)
    rig.host.prefillclock.emit = lambda line: None
    rig.forward(12)
    rig.forward(12)
    rig.close()
    assert ends == [0, 1]


def test_ring_ordering_protocol_on_fake_cuda(monkeypatch):
    import test_formhp_prefill_stream_1026 as p1
    from flliper.srt.layers.moe import formhp_cold_stream as CS

    log = []
    St = p1._fake_cuda(monkeypatch, log)
    arenas = {l: [p1.expert(100 * l + 10 * i + 1) for i in range(p1.E)] for l in range(2)}
    cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=3, stream_all_min=1, tier_fn=p1.marlin_dense_tier_fn, pin=False)
    cs.cuda = True
    cs.spans = CS._Spans(True, enabled=False)
    cs._copy_stream = St("copy")
    cs._to_device = lambda t: t
    for layer in range(2):
        h, slots, w = p1.window(20 + layer)
        p1.assert_near(cs(layer, h, slots, w), p1.dense_reference(arenas[layer], h, slots, w))
    waves = -(-p1.E // 3)
    assert sum(1 for e in log if e[0] == "wait_event" and e[1] == "cur") == 2 * waves  # every wave's copy, hits included
    assert cs.stats["prefetch_hits"] == 2
    assert ("wait_stream", "cur", "copy") not in log  # the round ring is NOT handed back per call ...
    cs.end_round()
    assert log[-1] == ("wait_stream", "cur", "copy")  # ... but at the round end, behind the copy stream


def test_prefillclock_splits_other_into_outside_and_inside_the_windows(rig_factory):
    import time as _t
    import test_formhp_prefill_stream_1026 as p1
    import test_formhp_worker_forward_wp11 as wp11
    import formhp_wp11_kit as kit

    rig = rig_factory()
    rig.host.cold_stream = p1.FakeStream(rig)
    lines = []
    rig.host.prefillclock.emit = lines.append
    for _round in range(2):
        rnd = rig.host.round_no
        for layer in range(wp11.L):
            if layer:
                _t.sleep(0.01)  # stands for the dense layers' host time between two windows
            h = kit.make_h(rnd, layer, 12)
            ids, w = kit.make_route(rnd, layer, 12)
            rig.host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(rig.W, h))
    rig.close()
    assert len(lines) == 2
    vals = dict(kv.split("=", 1) for kv in lines[0].split(" (")[0].split() if "=" in kv)
    assert int(vals["windows"]) == wp11.L
    assert float(vals["between_host_ms"]) >= 10.0 * (wp11.L - 1) * 0.9
    assert float(vals["moe_host_ms"]) > 0 and float(vals["dense_card_ms"]) == 0.0  # CPU rig: no card events
    assert float(vals["since_prev_ms"]) == -1.0
    vals2 = dict(kv.split("=", 1) for kv in lines[1].split(" (")[0].split() if "=" in kv)
    assert float(vals2["since_prev_ms"]) >= 0.0


def test_agentpass_1106_other_is_split_into_named_parts_that_add_up(rig_factory):
    """formhp-agentpass-1106 (11b): ``other_ms`` = pre + between_card + between_wait + inwin + post (signed, before the clamp at 0)."""
    import time as _t
    import test_formhp_prefill_stream_1026 as p1
    import test_formhp_worker_forward_wp11 as wp11
    import formhp_wp11_kit as kit

    rig = rig_factory()
    rig.host.cold_stream = p1.FakeStream(rig)
    lines = []
    rig.host.prefillclock.emit = lines.append
    rnd = rig.host.round_no
    _t.sleep(0.02)  # stands for the layers before the first window ... (the round starts at begin_window, the first window follows)
    for layer in range(wp11.L):
        if layer:
            _t.sleep(0.01)
        h = kit.make_h(rnd, layer, 12)
        ids, w = kit.make_route(rnd, layer, 12)
        rig.host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(rig.W, h))
    _t.sleep(0.015)   # ... and after the last one
    rig.close()
    assert lines
    vals = dict(kv.split("=", 1) for kv in lines[0].split(" (")[0].split() if "=" in kv)
    parts = [float(vals[k]) for k in ("other_pre_ms", "other_between_card_ms", "other_between_wait_ms", "other_inwin_ms", "other_post_ms")]
    assert all(k in vals for k in ("issue_ms", "assign_ms"))
    assert sum(parts) == pytest.approx(float(vals["other_ms"]), abs=1.5) or float(vals["other_ms"]) == 0.0
    assert float(vals["other_between_wait_ms"]) >= 10.0 * (wp11.L - 1) * 0.9   # the sleeps between windows land in the host wait on the CPU rig


def test_plan_ahead_caches_the_next_layers_plan_and_results_stay_bit_identical(monkeypatch):
    """formhp-coldplan-1102 (LEVER 3): finishing a layer's prefetch also builds that layer's host plan (during the copies of the
    running window); the layer's own call finds it cached. Same inputs -> same plan tensors; a rows mismatch plans inline."""
    p1, arenas, cs = _cs_and_window(True)
    _p, _a, ref_cs = _cs_and_window(False)
    for layer in range(3):
        h, slots, w = p1.window(10 + layer)
        cs.pump(capped=False)                      # the collect-spin pump of the window's end: queues AND plans ahead
        got = cs(layer, h, slots, w)
        ref = ref_cs(layer, h, slots, w)
        assert torch.equal(got, ref)
    assert cs.stats.get("plans_ahead", 0) >= 1 and cs.stats.get("plans_cached", 0) >= 1
    # stale entry: rows differ -> inline plan, still bit-identical to the plain engine on the same rows
    h, slots, w = p1.window(12)
    rows = sorted({int(r) for r in slots[slots >= 0].reshape(-1).tolist()})
    cs.pump(capped=False)
    got = cs(0, h, slots, w, rows=rows)
    ref = ref_cs(0, h, slots, w, rows=rows)
    assert torch.equal(got, ref)
    # review 49: scales of one CPU row change between walk and call (swap commit / KV-elastic copy-down), rows tuple identical
    # -> the cached plan must NOT apply: plans_stale counts it and the call replans with the new scales, bit-equal to a fresh engine
    h2, slots2, w2 = p1.window(77)
    rows2 = list(range(p1.E))
    cs._note_ahead_plan(2, arenas[2], rows2)
    arenas[2][0] = p1.expert(202)                      # another expert at CPU row 0: different sg/sd, same shape
    ref = ref_cs(2, h2, slots2, w2)
    got_stale = cs(2, h2, slots2, w2)                  # snapshot differs -> inline replan (plans_stale)
    assert torch.equal(got_stale, ref) and cs.stats.get("plans_stale", 0) == 1
    # control: same scales again -> cached plan; the cached-plan call must match the inline one. formhp-coldplan-1103 (strand 4): a
    # repeated call on a layer of the ring round takes the SIDE path (own buffers + copy stream) -- not bit-equal to a first call
    # even with every plan inline (measured: switch off, two calls in a row: the second differs). So the cached call is compared
    # with the same side-path call planned inline (the switch off for that one call), not with the first-call reference.
    cs._note_ahead_plan(2, arenas[2], rows2)
    got_cached = cs(2, h2, slots2, w2)
    assert cs.stats.get("plans_cached", 0) >= 2
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_PLAN_AHEAD", "0")
    got_inline = cs(2, h2, slots2, w2)
    assert torch.equal(got_cached, got_inline)
    cs.end_round()


def test_plan_ahead_switch_off_plans_inline_and_the_effect_line_scopes_to_stream_all_rounds(monkeypatch):
    """formhp-coldplan-1102: FLLIPER_FORMHP_COLD_PLAN_AHEAD=0 builds no ahead plan (bit-identical inline path); the FEATURE-EFFECT
    cold-plan-ahead line measures only rounds that ran the prefetch walk -- a routed (small-pass) round is out of scope, named."""
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_coldplan_effect as cpe

    monkeypatch.setenv("FLLIPER_FORMHP_COLD_PLAN_AHEAD", "0")
    p1, arenas, cs = _cs_and_window(True)
    _p, _a, ref_cs = _cs_and_window(False)
    h, slots, w = p1.window(10)
    cs.pump(capped=False)
    assert torch.equal(cs(0, h, slots, w), ref_cs(0, h, slots, w))
    assert cs.stats.get("plans_ahead", 0) == 0 and cs.stats.get("plans_cached", 0) == 0
    cs.end_round()
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    fe.tick()
    cpe.note_round(0.4, 12, 48, 47, 1)      # a stream-all round: plan off the call path
    cpe.note_round(9.9, 0, 0, 0, 0)         # a routed small pass: out of scope
    t["now"] += fe.window_s() + 1.0
    ln = [x for x in fe.tick() if f"name={cpe.NAME} " in x][0]
    assert "verdict=OK" in ln and "stream_all_rounds=1 routed_rounds=1" in ln and "plans_cached=47 plans_stale=1" in ln
    assert "preboot_plan_ms=16.9" in ln
    fe.reset_for_tests()
