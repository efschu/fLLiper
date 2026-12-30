# SPDX-License-Identifier: Apache-2.0
"""formhp-prefill-1026: prefill cold experts stream to the host card (Basalt's prefill layout on our kernels), the prefill
instrument, and a slow door that never kills the rank.

Pinned here (CPU only; ``TRITON_INTERPRET=1`` runs the Triton conversion source the card compiles):
  * ``ggml_gate_up_to_marlin_gpu`` (the CPU tier's [gate, up] ggml experts -> Marlin, no half swap) equals the torch reference
    chain ggml -> native -> Marlin BIT FOR BIT;
  * ``GpuStreamColdWave`` with the real conversion kernel and a dense Marlin reference equals the dense reference of the ggml
    experts themselves (routed-only and stream-all modes, several waves, ring of 1 and 2 buffers); it reads the arena at call
    time (an in-place swap write is seen), counts experts / bytes / waves, counts a gate/up global-scale mismatch, returns zeros
    for a window without cold lookups;
  * ``pin_cold_arenas`` registers each distinct arena mapping once, counts failures by name and never raises;
  * ``FormhpHostRuntime`` (WP11 rig, host + two peer threads + door poller): a prefill window calls ``cold_stream`` AFTER the
    peers got the window's requests, the CPU cold wave is not called, results equal the dense reference; a raising stream is a
    named fall-back to the CPU cold wave (results unchanged); a decode window never reaches the stream; FORMHP-PREFILLCLOCK
    writes one line per prefill round with the stages;
  * ``attach_cold_stream`` wires the stream from the cold-wave engine's arenas and turns every failure into a named fall-back;
  * the production door's in-round REQ deadline is none unless pinned; ``GraphDoorTier.collect`` waits on while the poller's
    heartbeat advances and raises only when it stood still.
One file, plain pytest (never -n).
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

sys.path.insert(0, os.path.dirname(__file__))

H, I, E, K = 128, 64, 10, 4


def proj(n, kk, seed, gs):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g)
    s = (torch.rand((n, kk // 16), generator=g) * 0.2 + 0.01).to(torch.float8_e4m3fn)
    return (w, s, gs)


def expert(seed, su_differs=False):
    gs = 0.5 * (1 + seed % 3)  # O(1) outputs: a tolerance must be able to see a wrong expert half
    return k.expert_from_native_projections(proj(I, H, seed, gs), proj(I, H, seed + 1, gs * (1.5 if su_differs else 1.0)),
                                            proj(H, I, seed + 2, 0.7 * (1 + seed % 2)))


def arena(n=E):
    return [expert(10 * i + 1) for i in range(n)]


def dense_ggml(e: k.ExpertGGML, x: torch.Tensor) -> torch.Tensor:
    """fp32 SwiGLU of one ggml expert through the float64-oracle dequant (gate uses sg for gate AND up, as Marlin does)."""
    from flliper.srt.layers.moe.formhp_cpu_nvfp4 import dequant_modelopt_float64

    w, s = nl.ggml_to_native(e.gu)
    wg = dequant_modelopt_float64(w[:I], s[:I], torch.tensor(e.sg)).to(torch.float32)
    wu = dequant_modelopt_float64(w[I:], s[I:], torch.tensor(e.sg)).to(torch.float32)
    w2, s2 = nl.ggml_to_native(e.down)
    wd = dequant_modelopt_float64(w2, s2, torch.tensor(e.sd)).to(torch.float32)
    x = x.to(torch.float32)
    g = x @ wg.T
    return ((g * torch.sigmoid(g)) * (x @ wu.T)) @ wd.T


def dense_reference(experts, h, slots, w):
    out = torch.zeros(h.shape[0], h.shape[1], dtype=torch.float32)
    for t in range(h.shape[0]):
        for j in range(slots.shape[1]):
            r = int(slots[t, j])
            if r >= 0:
                out[t] += float(w[t, j]) * dense_ggml(experts[r], h[t : t + 1])[0]
    return out


def assert_near(got, ref):
    """fp32 summation order differs (waves vs columns); everything else is the same dequantised arithmetic."""
    assert float(ref.abs().max()) > 1e-2  # a vacuous scale would pass anything
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4 * float(ref.abs().max()))


def marlin_dense_tier_fn(block, h, slots, w):
    return fc.ReferenceMarlinExperts(fc.MarlinArenas({0: block}))(0, h, slots, w)


def window(seed, T=12, cold=6, n_rows=E):
    g = torch.Generator().manual_seed(seed)
    pick = torch.randperm(n_rows, generator=g)[:cold]
    slots = torch.full((T, K), -1, dtype=torch.int32)
    for t in range(T):
        for j in range(K):
            if (t + j + seed) % 3 != 0:
                slots[t, j] = int(pick[(t * K + j) % cold])
    w = torch.rand(T, K, generator=g)
    w = torch.where(slots >= 0, w, torch.zeros_like(w))
    h = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
    return h, slots, w


# ---------------------------------------------------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------------------------------------------------
def test_ggml_gate_up_to_marlin_kernel_equals_the_reference_chain():
    from flliper.srt.layers.quantization.nvfp4_expert_layout_kernels import ggml_gate_up_to_marlin_gpu

    ex = arena(3)
    w13 = torch.stack([e.gu for e in ex])
    w2 = torch.stack([e.down for e in ex])
    g13 = torch.tensor([e.sg for e in ex])
    g2 = torch.tensor([e.sd for e in ex])
    got = ggml_gate_up_to_marlin_gpu(w13, w2, g13, g2)
    ref = CS.reference_ggml_gate_up_to_marlin(w13, w2, g13, g2)
    for f in ("w13", "w2", "s13", "s2", "gs13", "gs2", "gs13_f32", "gs2_f32"):
        a, b = getattr(got, f), getattr(ref, f)
        assert a.shape == b.shape and a.dtype == b.dtype, f
        assert torch.equal(a.view(torch.uint8) if a.dtype == torch.float8_e4m3fn else a,
                           b.view(torch.uint8) if b.dtype == torch.float8_e4m3fn else b), f


# ---------------------------------------------------------------------------------------------------------------------
# the executor
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("wave,all_min", [(4, 1 << 30), (32, 1 << 30), (3, 1)])
def test_stream_equals_the_dense_reference_of_the_ggml_experts(wave, all_min):
    ex = arena()
    cs = CS.GpuStreamColdWave({0: ex}, device="cpu", wave=wave, stream_all_min=all_min, sub_chunk_rows=5,
                              tier_fn=marlin_dense_tier_fn, pin=False)
    h, slots, w = window(1)
    got = cs(0, h, slots, w)
    ref = dense_reference(ex, h, slots, w)
    assert_near(got, ref)
    routed = len(set(slots[slots >= 0].tolist()))
    streamed = E if all_min == 1 else routed
    assert cs.stats["experts"] == streamed
    assert cs.stats["waves"] == -(-streamed // wave)
    assert cs.stats["bytes"] == streamed * (ex[0].gu.numel() + ex[0].down.numel())
    assert cs.stats["stream_all"] == (1 if all_min == 1 else 0)
    times = cs.take_times()
    assert set(times) >= {"cold_h2d", "cold_convert", "cold_compute"}


def test_stream_reads_the_arena_at_call_time_and_counts_a_scale_mismatch():
    ex = arena()
    ex[2] = expert(999, su_differs=True)
    cs = CS.GpuStreamColdWave({0: ex}, device="cpu", wave=4, sub_chunk_rows=64, tier_fn=marlin_dense_tier_fn, pin=False)
    h, slots, w = window(2, cold=E)
    cs(0, h, slots, w)
    assert cs.stats["gs_mismatch"] == 1
    new = expert(4242)
    ex[5].gu.copy_(new.gu)
    ex[5].down.copy_(new.down)
    ex[5].sg, ex[5].su, ex[5].sd = new.sg, new.su, new.sd
    got = cs(0, h, slots, w)
    assert_near(got, dense_reference(ex, h, slots, w))


def test_stream_window_without_cold_lookups_is_zero_and_streams_nothing():
    cs = CS.GpuStreamColdWave({0: arena()}, device="cpu", tier_fn=marlin_dense_tier_fn, pin=False)
    h, slots, w = window(3)
    got = cs(0, h, torch.full_like(slots, -1), torch.zeros_like(w))
    assert torch.count_nonzero(got) == 0 and cs.stats["experts"] == 0


def test_pin_registers_each_arena_mapping_once_and_never_raises():
    from flliper.srt.layers.moe import formhp_cpu_tier as T

    if not k.cpu_has_avx2():
        pytest.skip("needs avx2/fma/f16c for the CPU tier pool")
    ccd = T.detect_ccds()[0]
    try:
        pool_cm = T.CpuTier(ccds=[ccd], threads_per_ccd=1)
    except RuntimeError as exc:  # e.g. run under taskset off the CPU tier's cores (the live server owns them)
        pytest.skip(f"no usable CPU-tier cpu here: {exc}")
    with pool_cm as pool:
        placed = {0: pool.place(arena(4)), 1: pool.place(arena(3))}
        if getattr(placed[0][0], "_arena", None) is None:
            pytest.skip("hugepage arena placement is off (FLLIPER_FORMHP_CPU_HUGEPAGES=0)")
        calls = []
        rep = CS.pin_cold_arenas(placed, register=lambda a, s: calls.append((a, s)) or 0)
        assert rep.arenas == 2 and rep.pinned == 2 and len(calls) == 2 and rep.failed == 0
        assert rep.pinned_bytes == sum(s for _a, s in calls)
        bad = CS.pin_cold_arenas(placed, register=lambda a, s: 712)
        assert bad.pinned == 0 and bad.failed == 2 and "712" in bad.error

        def boom(a, s):
            raise OSError("no")

        assert CS.pin_cold_arenas(placed, register=boom).failed == 2
    assert CS.pin_cold_arenas({0: arena(2)}, register=lambda a, s: 0).unmapped_experts == 2


# ---------------------------------------------------------------------------------------------------------------------
# FormhpHostRuntime (WP11 rig)
# ---------------------------------------------------------------------------------------------------------------------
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


class FakeStream:
    """Stands for GpuStreamColdWave on the rig: the reference partial of the rig's CPU arena, plus the call log."""

    runs_on_gpu = True

    def __init__(self, rig, fail=False):
        from flliper.srt import formhp_worker_forward as fw
        from formhp_wp11_kit import HOST  # noqa: F401

        self.fw = fw
        self.rig = rig
        self.fail = fail
        self.calls = []
        self.stats = {"experts": 0, "bytes": 0}
        self.apply = rig.arenas[fw.TIER_CPU].apply

    def __call__(self, layer, h, slots, w):
        trace = self.rig.traces[0]
        puts = [e for e in trace.events if e.kind == "put_request" and e.layer == layer and e.round_no == self.rig.host.round_no]
        self.calls.append((layer, int(h.shape[0]), len(puts)))
        if self.fail:
            raise RuntimeError("ring did not fit (test)")
        self.stats["experts"] += len(set(slots[slots >= 0].tolist()))
        self.stats["bytes"] += 1 << 20
        return self.fw.reference_masked_partial(self.apply, layer, h, slots, w)

    def take_times(self):
        return {"cold_h2d": 1.0, "cold_convert": 0.5, "cold_compute": 0.25}


def test_prefill_window_streams_after_the_peer_puts_and_never_calls_the_cpu_wave(rig_factory):
    import test_formhp_worker_forward_wp11 as wp11

    rig = rig_factory()
    fake = FakeStream(rig)
    rig.host.cold_stream = fake
    lines = []
    assert rig.host.prefillclock is not None
    rig.host.prefillclock.emit = lines.append
    rig.forward(12)  # T > the door's 4 rows: a prefill window; every layer checked against the dense reference
    rig.forward(3)   # decode-size window: the door, never the stream
    rig.close()
    assert rig.cold_calls == 0
    assert fake.calls and all(T == 12 for _l, T, _p in fake.calls)
    assert len(fake.calls) <= wp11.L
    assert all(p >= 1 for _l, _T, p in fake.calls)  # the peers held their requests before the stream ran
    assert len(lines) == 1 and "FORMHP-PREFILLCLOCK" in lines[0]
    assert " tokens=12 " in lines[0] and "cold_path=gpu" in lines[0] and "cold_h2d_ms=1.0" in lines[0]
    for stage in ("classify_ms=", "put_ms=", "host_tier_ms=", "collect_ms=", "tok_s=", "wall_ms="):
        assert stage in lines[0]


def test_a_raising_stream_falls_back_to_the_cpu_wave_by_name(rig_factory, caplog):
    rig = rig_factory()
    rig.host.cold_stream = FakeStream(rig, fail=True)
    rig.host.prefillclock.emit = lambda line: None
    with caplog.at_level("WARNING"):
        rig.forward(12)
    rig.close()
    assert rig.cold_calls >= 1 and rig.host.cold_stream_fallbacks == rig.cold_calls
    assert any("FORMHP-COLDSTREAM FALLBACK cpu" in r.getMessage() for r in caplog.records)


def test_without_a_stream_the_old_route_is_unchanged(rig_factory):
    rig = rig_factory()
    assert rig.host.cold_stream is None
    rig.host.prefillclock.emit = lambda line: None
    rig.forward(12)
    rig.close()
    assert rig.cold_calls >= 1


# ---------------------------------------------------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------------------------------------------------
def _host_parts():
    eng = types.SimpleNamespace(arenas={0: arena(2)})
    cold = fc.ColdWavePrefill(fc.CpuWaveExecutor(eng))
    return types.SimpleNamespace(cold_wave=cold, runtime=types.SimpleNamespace(cold_stream=None))


def test_attach_cold_stream_wires_and_falls_back_by_name(caplog):
    host = _host_parts()
    seen = {}

    def factory(arenas, device, sub_chunk_rows):
        seen.update(arenas=arenas, device=device, rows=sub_chunk_rows)
        return types.SimpleNamespace(describe=lambda: "fake")

    cs = fc.attach_cold_stream(host, sub_chunk_rows=1024, device="cpu", factory=factory)
    assert host.runtime.cold_stream is cs and seen["rows"] == 1024 and seen["arenas"] is host.cold_wave.executor.engine.arenas

    host2 = _host_parts()

    def boom(*a, **kw):
        raise RuntimeError("cudaHostRegister exploded")

    with caplog.at_level("ERROR"):
        assert fc.attach_cold_stream(host2, device="cpu", factory=boom) is None
    assert host2.runtime.cold_stream is None
    assert any("FORMHP-COLDSTREAM FALLBACK cpu (construction)" in r.getMessage() for r in caplog.records)
    assert fc.attach_cold_stream(host2, device="cpu", factory=lambda *a, **kw: None) is None
    assert fc.attach_cold_stream(None) is None


def test_cold_stream_from_env_default_on_and_switch(monkeypatch):
    cs = CS.cold_stream_from_env({0: arena(2)}, device="cpu", tier_fn=marlin_dense_tier_fn)
    assert isinstance(cs, CS.GpuStreamColdWave) and cs.wave == CS.DEFAULT_WAVE and cs.stream_all_min == CS.DEFAULT_STREAM_ALL_MIN
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_STREAM", "0")
    assert CS.cold_stream_from_env({0: arena(2)}, device="cpu") is None


# ---------------------------------------------------------------------------------------------------------------------
# the door: slowness is never an abort
# ---------------------------------------------------------------------------------------------------------------------
def test_production_door_deadline_is_none_unless_pinned():
    from flliper.srt import formhp_graph_wiring as gw

    assert gw.production_deadline_req_ns(1_000_000_000, env_value=0) == gw.DEADLINE_REQ_NONE_NS
    assert gw.production_deadline_req_ns(1_000_000_000, env_value=600_000_000_000) == 600_000_000_000
    assert gw.production_deadline_req_ns(40_000_000, explicit=True, env_value=600) == 40_000_000


class _FakeR:
    def __init__(self, seq, answer_after, beat_moves):
        self.seq, self.answer_after, self.beat_moves = seq, answer_after, beat_moves
        self.done_reads = 0
        self.beat = 0

    def load_u64(self, addr):
        from flliper.srt.layers.moe import formhp_door as D

        if addr == D.OFF_DONE:
            self.done_reads += 1
            return self.seq if self.done_reads > self.answer_after else self.seq - 1
        if addr == D.OFF_BEAT:
            if self.beat_moves:
                self.beat += 1
            return self.beat
        if addr == 1000:
            return 0  # n_rows of the empty response
        if addr == 1008:
            return self.seq  # stamp
        raise AssertionError(addr)


def _graph_tier(fake):
    from flliper.srt import formhp_graph_wiring as gw
    from flliper.srt import formhp_worker_forward as fw

    t = [0]

    def clock():
        t[0] += 1_000_000
        return t[0]

    door = types.SimpleNamespace(base=0, layout=types.SimpleNamespace(resp_slot_off=lambda seq: 1000, resp_trailer_off=0),
                                 block=types.SimpleNamespace(mirror=lambda who: 0))
    tier = gw.GraphDoorTier.__new__(gw.GraphDoorTier)
    tier._R, tier.door, tier.max_rows, tier.layers_per_round = fake, door, 8, 4
    tier.deadline_ns, tier.clock_ns, tier.relax, tier.late_waits = 5_000_000, clock, (lambda: None), 0
    return tier, fw


def test_graph_door_collect_waits_on_a_slow_but_living_poller(caplog):
    fake = _FakeR(seq=9, answer_after=200, beat_moves=True)
    tier, fw = _graph_tier(fake)
    with caplog.at_level("WARNING"):
        assert tier.collect(fw._DoorTicket(seq=9, rows=0, layer=1)) is None
    assert tier.late_waits >= 1
    assert any("FORMHP-DOOR-LATE" in r.getMessage() for r in caplog.records)


def test_graph_door_collect_raises_when_the_poller_heartbeat_stands_still():
    fake = _FakeR(seq=9, answer_after=10 ** 9, beat_moves=False)
    tier, fw = _graph_tier(fake)
    with pytest.raises(fw.FormhpCpuTierDeadline, match="heartbeat stood still"):
        tier.collect(fw._DoorTicket(seq=9, rows=0, layer=1))


def test_stage_spans_off_without_the_instrument_and_bounded():
    sp = CS._Spans(False, enabled=False)
    assert sp.mark() is None
    sp.add("cold_h2d", None, None)
    assert sp.resolve() == {}
    host = _host_parts()
    cs = CS.GpuStreamColdWave(host.cold_wave.executor.engine.arenas, device="cpu", tier_fn=marlin_dense_tier_fn, pin=False)
    fc.attach_cold_stream(host, device="cpu", factory=lambda *a, **kw: cs)
    assert cs.spans.enabled is False  # the runtime has no FORMHP-PREFILLCLOCK: nobody would read the events
    host.runtime.prefillclock = object()
    fc.attach_cold_stream(host, device="cpu", factory=lambda *a, **kw: cs)
    assert cs.spans.enabled is True


class _Log(list):
    pass


def _fake_cuda(monkeypatch, log):
    """torch.cuda Event / Stream / current_stream / stream() stand-ins that log the ordering calls (no GPU here)."""

    class Ev:
        n = 0

        def __init__(self, enable_timing=False):
            Ev.n += 1
            self.id = Ev.n
            self.timing = enable_timing

        def record(self, stream=None):
            log.append(("record", self.id, getattr(stream, "name", "cur")))

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return 1.0

    class St:
        def __init__(self, name):
            self.name = name

        def wait_event(self, ev):
            assert ev is not None, "waited on a missing event"
            log.append(("wait_event", self.name, ev.id))

        def wait_stream(self, other):
            log.append(("wait_stream", self.name, other.name))

    cur = St("cur")
    monkeypatch.setattr(torch.cuda, "Event", Ev)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur)

    import contextlib

    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    return St


@pytest.mark.parametrize("timing", [True, False])
def test_cuda_ordering_protocol_with_and_without_timing(monkeypatch, timing):
    log = _Log()
    St = _fake_cuda(monkeypatch, log)
    ex = arena()
    cs = CS.GpuStreamColdWave({0: ex}, device="cpu", wave=3, stream_all_min=1, tier_fn=marlin_dense_tier_fn, pin=False,
                              prefetch=False)  # the per-call ring protocol (the round ring: test_formhp_prefill2_1026)
    cs.cuda = True
    cs.spans = CS._Spans(True, enabled=timing)
    cs._copy_stream = St("copy")
    cs._to_device = lambda t: t  # pinned + non_blocking on a card
    h, slots, w = window(5)
    got = cs(0, h, slots, w)
    assert_near(got, dense_reference(ex, h, slots, w))
    waves = -(-E // 3)
    assert log[0] == ("wait_stream", "copy", "cur")  # the ring was allocated on the compute stream
    assert log[-1] == ("wait_stream", "cur", "copy")  # nothing freed while a copy may run
    assert sum(1 for e in log if e[0] == "wait_event" and e[1] == "cur") == waves  # compute waits every wave's copy
    # the copy into a ring half waits for the convert that last read it (waves 3.. reuse halves 0/1)
    assert sum(1 for e in log if e[0] == "wait_event" and e[1] == "copy") == waves - 2
    times = cs.take_times()
    assert (set(times) >= {"cold_h2d", "cold_convert", "cold_compute"}) == timing
