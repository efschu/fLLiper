"""formhp-req1 (26.10.2026): the FIRST request on Form B -- device boundaries of the exchange and the round.

The CPU tests of the exchange ran every tensor on the CPU, so a CPU header next to CUDA rows, a CPU (host-staged) inbox
added into a CUDA accumulator, or CPU request tensors classified against a CUDA tier map never failed there. Here the
rank's card is a ``FakeTensorMode`` CUDA device (no GPU needed): a fake tensor carries a device and raises on a
mixed-device op exactly like the real kernel dispatch does, while the window stays a real CPU tensor (the host-staged
inbox IS CPU memory). Reads of real window words run outside the fake mode (``unset_fake_temporarily``).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily

from flliper.srt.layers.moe.formhp_exchange import HEADER_WORDS, FormhpExchangeGeometry, FormhpExchangeV2
from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

H, K = 16, 3


def _geo(**kw):
    base = dict(host_rank=0, peers=(1, 2), hidden_size=H, top_k=K, max_decode_rows=8, prefill_sub_chunk_rows=2048,
                buffer_depth=2, layers_per_round=4, window_bytes=1)
    base.update(kw)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


def _exchanges(geo):
    fabric = InProcessFabric()
    return {r: FormhpExchangeV2(FabricTransport(fabric, r), geo, r, dtype=torch.bfloat16) for r in (0, 1, 2)}


def test_pack_puts_the_header_on_the_device_of_the_rows():
    """Host put of the first window: h / ids / w are CUDA on the 5090; the 16-byte header must join them there."""
    ex = _exchanges(_geo())[0]
    ring = torch.empty((64, HEADER_WORDS), dtype=torch.int32)      # the pinned ring of headers (a fake tensor cannot be pinned, nor read back)
    ex._hdr_ring, ex._hdr_np, ex._hdr_i = ring, ring.numpy(), -1
    with FakeTensorMode(allow_non_fake_inputs=True):
        h = torch.empty(5, H, dtype=torch.bfloat16, device="cuda")
        ids = torch.empty(5, K, dtype=torch.int32, device="cuda")
        w = torch.empty(5, K, dtype=torch.float32, device="cuda")
        payload = ex._pack(7, 0, 1, (h, ids, w))
        part = ex._pack(7, 0, 1, (torch.empty(5, H, dtype=torch.float32, device="cuda"),))
    assert payload.device.type == "cuda" and payload.dtype == torch.uint8
    assert payload.numel() == 16 + 5 * H * 2 + 5 * K * 4 * 2
    assert part.device.type == "cuda" and part.numel() == 16 + 5 * H * 4
    # CPU payloads (the CPU tests, the control records) are unchanged
    cpu = ex._pack(7, 0, 1, (torch.zeros(2, H, dtype=torch.float32),))
    assert cpu.device.type == "cpu" and cpu[:16].view(torch.uint32).tolist() == [7, 0, 1, 2]


def _real(fn):
    """Run a window word read / flag write on the REAL window (outside the fake mode)."""

    def wrapped(*a, **kw):
        with unset_fake_temporarily():
            return fn(*a, **kw)

    return wrapped


def test_host_collect_moves_the_host_staged_inbox_onto_the_accumulator_device():
    """The host's inbox is pinned CPU memory (to_host is host-staged on this rig), its accumulator ``total`` lives on
    the 5090: the partial must be copied onto the accumulator's device before the add."""
    geo = _geo()
    ex = _exchanges(geo)
    rows, rnd, layer = 5, 0, 1
    parts = {p: torch.full((rows, H), float(p), dtype=torch.float32) for p in (1, 2)}
    for p in (1, 2):  # the peers answered (real CPU partials through the fabric into the host's window)
        ex[p].send_partial(parts[p], rnd, layer, 0, 1)
    host = ex[0]
    for name in ("_read_u32", "_read_header", "_write_flag"):
        setattr(host, name, _real(getattr(host, name)))
    from flliper.srt.layers.moe.formhp_exchange import plan_chunks

    plan = plan_chunks(rows, geo.prefill_sub_chunk_rows)
    with FakeTensorMode(allow_non_fake_inputs=True):
        total = torch.zeros(rows, H, dtype=torch.float32, device="cuda")
        out = host.collect_chunk(rnd, layer, 0, plan, total)
    assert out.device.type == "cuda"
    # and on real CPU tensors the sum is the seat-order sum, the consumed flags are written
    for p in (1, 2):
        ex[p].send_partial(parts[p], rnd, layer + 1, 0, 1)
    real = torch.zeros(rows, H, dtype=torch.float32)
    host.collect_chunk(rnd, layer + 1, 0, plan, real)
    assert torch.equal(real, torch.full((rows, H), 3.0))


@pytest.mark.skip(reason="the peer's tier map reads its host mirror back with numpy, a fake card tensor cannot: needs a card (every start runs this path)")
def test_peer_moves_a_host_staged_request_onto_its_compute_device():
    """A peer whose own window is the host-staged CPU window (barlink did not come up -- a logged reason, never a
    refusal) receives h / ids / w as CPU tensors; classify (CUDA tier map) and the Marlin call need them on the card."""
    from flliper.srt import formhp_worker_forward as fw
    from flliper.srt.formhp_placement import TIER_PEER1
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    geo = _geo()
    ex = _exchanges(geo)[1]
    rows, E = 5, 12
    seen = {}

    def await_request(round_no, layer, chunk_k, *, deadline_s=10.0):
        with unset_fake_temporarily():  # what _unpack hands out of a CPU window: real CPU clones
            return (torch.zeros(rows, H, dtype=torch.bfloat16), torch.zeros(rows, K, dtype=torch.int32),
                    torch.zeros(rows, K, dtype=torch.float32), 1)

    def experts(layer, h, slots, weights):
        seen["devices"] = {h.device.type, slots.device.type, weights.device.type}
        return torch.zeros(h.shape[0], H, dtype=torch.float32, device=h.device)

    sent = []
    ex.await_request = await_request
    ex.send_partial = lambda partial, *a, **kw: sent.append(partial.device.type)
    with FakeTensorMode(allow_non_fake_inputs=True):
        tmap = ExpertTierMap(torch.zeros(geo.layers_per_round, E, dtype=torch.uint8),
                             torch.zeros(geo.layers_per_round, E, dtype=torch.int16),
                             torch.zeros(geo.layers_per_round, E, dtype=torch.int32), device="cuda")
        orig = tmap.classify
        tmap.classify = lambda layer, ids, check=True: orig(layer, ids, check=False)  # no data-dependent read on fakes
        peer = fw.FormhpPeerRuntime(ex, tmap, TIER_PEER1, experts)
        assert peer.serve_layer(0) == rows
    assert seen["devices"] == {"cuda"} and sent == ["cuda"]


# ---------------------------------------------------------------------------------------------------------------------
# One request end to end through the REAL construction path (construct_rank x 3 threads, real exchange protocol, real
# CPU door + poller, real cold-wave hook, real AVX2 engine) with the PRODUCTION exchange knobs (EXCHANGE_KW: 2048-row
# sub-chunks, 8 decode rows, an 8-row door) and the T sequence of a first request on nf-nvfp4-b: chunked prefill (4096 =
# chunked_prefill_size, 2 sub-chunks; 4097 = 3 sub-chunks, the credit path), a short prompt, DFlash verify windows
# (block 4 at bs 1), the door/wave edge (8 / 9 rows), an empty batch, and a window whose lookups all sit on the host tier
# (peers and the CPU tier serve an EMPTY tier).
# ---------------------------------------------------------------------------------------------------------------------
def _dense_cache(src, layers, experts):
    from flliper.srt import formhp_construct as fc

    out = {}
    for layer in range(layers):
        for e in range(experts):
            ne = src.native_expert(layer, e)
            out[layer, e] = tuple(fc._dequant(p) for p in (ne.gate, ne.up, ne.down))
    return out


def _dense(cache, layer, h, ids, wt):
    x = h.float()
    out = torch.zeros(h.shape[0], x.shape[1])
    for e in torch.unique(ids).tolist():
        wg, wu, wd = cache[layer, int(e)]
        y = (torch.nn.functional.silu(x @ wg.T) * (x @ wu.T)) @ wd.T
        wsum = torch.where(ids == e, wt, torch.zeros_like(wt)).sum(dim=1, keepdim=True)
        out += wsum * y
    return out


def test_first_request_sequence_end_to_end_with_production_exchange_knobs():
    import threading

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_worker_forward as fw
    from flliper.srt.formhp_placement import TIER_HOST, TIER_PEER1, TIER_PEER2
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    if not k.cpu_has_avx2():
        pytest.skip("needs avx2/fma/f16c for the CPU tier engine")
    import tempfile

    import test_formhp_construct_nvfp4_wp11b as nv
    import test_formhp_construct_rank_wp11b as cr

    tmp = tempfile.mkdtemp(prefix="formhp-req1-")
    import pathlib

    boot = nv.make_boot(pathlib.Path(tmp))
    src = nv.SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    kw = dict(fc.EXCHANGE_KW)
    fabric = InProcessFabric()
    gather = cr.ThreadGather()
    roles = ("host", "peer1", "peer2")
    tier = {"host": TIER_HOST, "peer1": TIER_PEER1, "peer2": TIER_PEER2}
    parts, errors = {}, {}

    def go(rank):
        role = roles[rank]
        try:
            from flliper.srt.layers.moe.formhp_transport import make_exchange_transport

            cpu_priv = None
            if role == "host":
                cpu_priv = {l: [k.ExpertGGML(e.gu.clone(), e.down.clone(), e.sg, e.su, e.sd) for e in v]
                            for l, v in cpu.items()}
            parts[rank] = fc.construct_rank(
                role, boot, cr.fake_moe_blocks(gpu[tier[role]]),
                make_transport=lambda r: make_exchange_transport("fabric", r, fabric=fabric),
                gather=gather.for_rank(rank), cpu_arenas=cpu_priv, deadline_s=60.0, swaps=True, **kw)
        except BaseException as exc:  # noqa: BLE001
            errors[rank] = exc
            try:
                gather.barrier.abort()
            except Exception:  # noqa: BLE001
                pass

    ths = [threading.Thread(target=go, args=(r,)) for r in range(3)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(120)
    assert not errors, errors
    host, p1, p2 = parts[0], parts[1], parts[2]
    g = host.exchange.geometry
    assert (g.prefill_sub_chunk_rows, g.max_decode_rows, host.host.runtime.cpu_tier.max_rows) == (2048, 8, 8)
    rt = host.host.runtime
    host.start()
    stop = threading.Event()
    errs = []
    peers = [threading.Thread(target=cr._serve, args=(p.peer, stop, errs), daemon=True) for p in (p1, p2)]
    for t in peers:
        t.start()
    cache = _dense_cache(src, nv.L, nv.E)
    hmap = host.tier_map
    try:
        with fw.CollectiveTrace(forbid=True).active() as trace:
            for T in (4096, 4097, 300, 4, 4, 1, 8, 9, 0, "host-only"):
                rnd = rt.round_no
                for layer in range(nv.L):
                    if T == "host-only":
                        own = torch.nonzero(hmap.tier_of[layer] == TIER_HOST).squeeze(1)
                        assert own.numel() >= nv.K
                        h_, _ids, wt = nv._stream(src, rnd, layer, 4)
                        ids = own[: nv.K].repeat(4, 1)
                    else:
                        h_, ids, wt = nv._stream(src, rnd, layer, T)
                    out = rt.moe_forward(layer, h_, ids, wt)
                    if T == 0:
                        assert out.shape[0] == 0
                        continue
                    assert out.dtype == h_.dtype and tuple(out.shape) == tuple(h_.shape)
                    err = nv.rel_err(out, _dense(cache, layer, h_, ids, wt))
                    assert err < 0.04, (T, layer, err)
                if T == 0:
                    assert rt.round_no == rnd  # an empty batch consumes no window on either side
        assert trace.ops == []
        # the model seam: qwen4_exp -> formhp_host_mlp -> the block's own router (real TopK) + shared expert
        from flliper.srt.layers.moe.topk import TopK

        class _Gate(torch.nn.Module):
            def __init__(self, seed):
                super().__init__()
                self.w = torch.randn(nv.E, nv.H, generator=torch.Generator().manual_seed(seed))

            def forward(self, x):
                return x.float() @ self.w.T, None

        class _Mlp:
            def __init__(self, layer):
                self.gate = _Gate(100 + layer)
                self.topk = TopK(top_k=nv.K, renormalize=True, layer_id=layer)
                self.experts = torch.nn.Module()
                self.shared = torch.randn(nv.H, nv.H, generator=torch.Generator().manual_seed(200 + layer)) * 0.01

            def _forward_shared_experts(self, x):
                return (x.float() @ self.shared).to(x.dtype)

        mlps = [_Mlp(layer) for layer in range(nv.L)]
        fw.install_formhp_host_runtime(rt)
        try:
            for T in (300, 4):
                rnd = rt.round_no
                for layer in range(nv.L):
                    h_, _i, _w = nv._stream(src, rnd, layer, T)
                    mlp = mlps[layer]
                    out = fw.formhp_host_mlp(mlp, h_, None, layer)
                    o = mlp.topk(h_, mlp.gate(h_)[0])
                    want = _dense(cache, layer, h_, o.topk_ids, o.topk_weights) + mlp._forward_shared_experts(h_).float()
                    err = nv.rel_err(out, want)
                    assert err < 0.04, ("formhp_host_mlp", T, layer, err)
                    assert getattr(mlp.experts, "formhp_host_tier", False) is True
        finally:
            fw.clear_formhp_runtimes()
        assert host.host.cold_wave.stats["calls"] > 0  # prefill windows took the wave path
        assert host.host.cpu_service.poller.served > 0  # decode windows took the door
    finally:
        stop.set()
        for t in peers:
            t.join(20)
        host.close()
    assert not errs, errs
    lanes = getattr(rt, "lanes", None)
    if lanes is None:
        assert p1.peer.round_no == p2.peer.round_no == rt.round_no
    else:  # formhp-pdconc1b-lane-1029: each lane counts its own rounds on both sides (lane D on the peers' main runtime)
        for p in (p1, p2):
            assert p.peer.round_no == lanes.rt["D"].round_no
            assert p.peer.lanes.rt["P"].round_no == lanes.rt["P"].round_no == rt.round_no


def test_nan_guard_does_not_recompute_a_form_b_window_through_the_block(monkeypatch, caplog):
    """FLLIPER_NAN_GUARD=1 is in the nf-nvfp4-b profile. A non-finite MoE output under Form B must not be recomputed
    through ``layer.mlp``: that is the block's own module (host-tier slots only, router ids 0..E-1 -> out of range on the
    card) and a second exchange window the peers never get."""
    import logging
    from types import SimpleNamespace

    from flliper.srt.models import qwen4_exp as q

    calls = []
    layer = SimpleNamespace(layer_id=3, mlp=lambda x, fb: calls.append(x) or x)
    mlp_in = torch.ones(4, H)
    mlp_out = torch.ones(4, H)
    mlp_out[2, 5] = float("nan")
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    with caplog.at_level(logging.ERROR):
        q._nan_discriminate(layer, mlp_in, mlp_out, None)
    assert calls == []
    assert any("no recompute" in r.getMessage() for r in caplog.records)
    # Form B off: the recompute still runs (unchanged instrument)
    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    q._nan_discriminate(layer, mlp_in, mlp_out, None)
    assert len(calls) == 1
