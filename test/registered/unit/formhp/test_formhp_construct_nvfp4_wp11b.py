"""WP11b -- construction with REAL NVFP4 numerics on tiny geometry (CPU).

The experts are synthetic ModelOpt NVFP4 tensors (E2M1 codes, e4m3 block scales, per-tensor fp32 scales) read through
the ``ExpertSource`` interface the checkpoint reader implements. The chain is the one a boot runs: placement ->
per-tier Marlin arenas (variant (a), real ``native_to_marlin``) -> cold tier in ggml block layout with the global
scale kept separate (real ``native_to_ggml``) -> the REAL AVX2 engine behind the door and the cold-wave hook -> three
ranks on the exchange. GPU tiers are computed by the CPU reference over the Marlin arena (slot -> exact inverse
conversion -> dequant -> fp32 SwiGLU), so a wrong slot, a wrong layout or a wrong tier is a wrong number.

Reference = dense fp32 SwiGLU of the SAME source experts over the global table (no tiers). GPU-tier lookups agree to
fp32 rounding; the CPU tier runs Q8_0 activations (cosine ~0.9999 per expert), so the end-to-end check is a relative
error bound, not bit equality.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe.expert_heat_migration import HeatMigrationConfig
from flliper.srt.layers.moe.formhp_swaps import SwapExecutorConfig
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c for the CPU tier engine")

from test_formhp_construct_wp11b import tiny_inputs  # noqa: E402

L, E, K, H, I = 3, 12, 3, 128, 64


class SyntheticNvfp4Source(fc.ExpertSource):
    """Deterministic random NVFP4 experts: ``native_expert(layer, expert)``."""

    def __init__(self, seed=0):
        self.seed = seed
        self.done_layers = []

    def _proj(self, n, kk, seed, gs):
        g = torch.Generator().manual_seed(seed)
        w = torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g)
        s = (torch.rand((n, kk // 16), generator=g) * 0.2 + 0.05).to(torch.float8_e4m3fn)
        return (w, s, gs)

    def native_expert(self, layer, expert):
        base = self.seed * 100_003 + layer * 1009 + expert * 17
        gs13 = 0.01 + 0.001 * ((layer + expert) % 5)
        return fc.NativeExpert(self._proj(I, H, base, gs13), self._proj(I, H, base + 1, gs13),
                               self._proj(H, I, base + 2, 0.012 + 0.001 * (expert % 3)))

    def layer_done(self, layer):
        self.done_layers.append(layer)


def make_boot(tmp_path):
    # slot = L x 256 MiB = 768 MiB -> budgets for 4 / 3 / 2 slots, 3 cold
    return fc.solve_boot_plan(tiny_inputs(tmp_path, hidden=H, top_k=K, layers=L, experts=E, caps=(3072, 2304, 1536)))


def dense_moe(src, layer, h, ids, wt):
    out = torch.zeros(h.shape[0], H)
    x = h.float()
    for t in range(h.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            out[t] += wt[t, j] * fc.dense_expert_forward(src.native_expert(layer, e), x[t:t + 1])[0]
    return out


def rel_err(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("nvfp4")
    boot = make_boot(tmp)
    src = SyntheticNvfp4Source()
    gpu = {t: fc.MarlinArenas(fc.build_marlin_arenas(src, boot.tables, t)) for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)}
    cpu = fc.build_cpu_arenas(src, boot.tables)
    return boot, src, gpu, cpu


def test_arenas_are_built_in_slot_order_and_streamed_layer_by_layer(built):
    boot, src, gpu, cpu = built
    assert src.done_layers[:L] == list(range(L))  # WP7: layer by layer, the source drops its page cache per layer
    t = boot.tables
    for tier, arenas in gpu.items():
        n = boot.capacity[tier]
        for layer in range(L):
            blk = arenas.blocks[layer]
            assert blk.num_experts == n and blk.hidden == H and blk.inter == I
            order = fc._layer_order(t, layer, tier)
            for slot in (0, n - 1):  # the slot holds exactly the expert the placement dealt there
                ne = fc._read_native_from_marlin(blk, slot)
                want = src.native_expert(layer, order[slot])
                for got_p, want_p in ((ne.gate, want.gate), (ne.up, want.up), (ne.down, want.down)):
                    assert torch.equal(got_p[0], want_p[0]) and torch.equal(got_p[1].view(torch.uint8), want_p[1].view(torch.uint8))
                    assert got_p[2] == pytest.approx(want_p[2])
    for layer in range(L):
        assert len(cpu[layer]) == boot.capacity[TIER_CPU]
        e0 = cpu[layer][0]
        want = src.native_expert(layer, fc._layer_order(t, layer, TIER_CPU)[0])
        assert (e0.sg, e0.su, e0.sd) == pytest.approx((want.gate[2], want.up[2], want.down[2]))  # global scale separate


def test_gate_up_with_different_global_scales_is_refused_by_name():
    class Bad(SyntheticNvfp4Source):
        def native_expert(self, layer, expert):
            ne = super().native_expert(layer, expert)
            return fc.NativeExpert(ne.gate, (ne.up[0], ne.up[1], ne.up[2] * 2), ne.down)

    boot_inputs = None  # no plan needed: the stack itself refuses
    with pytest.raises(fc.FormhpConstructError, match="gate and up weight_scale_2 differ"):
        fc._native_block([Bad().native_expert(0, 0)])


def _world(built, **kw):
    boot, src, gpu, cpu = built
    # the CPU tier is shared state of the module fixture: place a private copy per world
    engine = fc.Avx2CpuEngine({l: [k.ExpertGGML(e.gu.clone(), e.down.clone(), e.sg, e.su, e.sd) for e in v]
                               for l, v in cpu.items()})
    return boot, src, engine, fc.construct_in_process(
        boot, host_experts=fc.ReferenceMarlinExperts(gpu[TIER_HOST]),
        peer_experts={1: fc.ReferenceMarlinExperts(gpu[TIER_PEER1]), 2: fc.ReferenceMarlinExperts(gpu[TIER_PEER2])},
        cpu_engine=engine, door_rows=4, sub_chunk_rows=8, max_decode_rows=4, deadline_s=20.0, **kw)


def _stream(src, rnd, layer, T):
    g = torch.Generator().manual_seed(7000 + rnd * 31 + layer)
    h = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.rand(T, E, generator=g).topk(K).indices
    wt = torch.softmax(torch.randn(T, K, generator=g), dim=1)
    return h, ids, wt


def test_the_gpu_tiers_agree_with_dense_to_fp32_rounding_and_the_cpu_tier_to_q8(built, tmp_path):
    boot, src, gpu, cpu = built
    engine = fc.Avx2CpuEngine(cpu)
    t = boot.tier_map()
    layer, T = 1, 5
    h, ids, wt = _stream(src, 0, layer, T)
    cls = t.classify(layer, ids.to(torch.int32))
    w32 = wt.float()
    for tier in (TIER_HOST, TIER_PEER1, TIER_PEER2):
        slots, tw = fw.tier_inputs(cls, tier, w32)
        part = fc.ReferenceMarlinExperts(gpu[tier])(layer, h, slots, tw)
        # dense over just this tier's lookups
        mask = cls.masks[tier]
        want = torch.zeros(T, H)
        for tt in range(T):
            for j in range(K):
                if bool(mask[tt, j]):
                    want[tt] += w32[tt, j] * fc.dense_expert_forward(src.native_expert(layer, int(ids[tt, j])), h[tt:tt + 1].float())[0]
        if bool(mask.any()):
            assert rel_err(part, want) < 1e-5, TIER_NAME(tier)
    slots, tw = fw.tier_inputs(cls, TIER_CPU, w32)
    cpart = engine(layer, h, slots, tw)
    mask = cls.masks[TIER_CPU]
    want = torch.zeros(T, H)
    for tt in range(T):
        for j in range(K):
            if bool(mask[tt, j]):
                want[tt] += w32[tt, j] * fc.dense_expert_forward(src.native_expert(layer, int(ids[tt, j])), h[tt:tt + 1].float())[0]
    assert bool(mask.any()) and rel_err(cpart, want) < 0.03
    engine.close()


def TIER_NAME(t):
    from flliper.srt.formhp_placement import TIER_NAME as N

    return N[t]


def test_end_to_end_three_ranks_real_arenas_real_avx2_engine(built):
    boot, src, engine, world = _world(built)
    world.start_peers()
    host = world.host.runtime
    with fw.CollectiveTrace(forbid=True).active() as trace:
        for T in (3, 14):  # decode through the door; prefill 14 rows = 2 sub-chunks through the cold waves
            rnd = host.round_no
            for layer in range(L):
                h, ids, wt = _stream(src, rnd, layer, T)
                out = host.moe_forward(layer, h, ids, wt)
                ref = dense_moe(src, layer, h, ids, wt)
                assert rel_err(out, ref) < 0.04, (T, layer, rel_err(out, ref))
    assert trace.ops == []
    world.close()
    assert not world.errors, world.errors
    assert engine.calls > 0 and world.host.cold_wave.stats["experts"] > 0
    engine.close()


def test_swap_round_with_the_real_data_plane_keeps_three_maps_equal_and_results_correct(built):
    boot, src, gpu, cpu = built
    # private copies: this test moves experts between arenas
    gpu_priv = {t: fc.MarlinArenas({l: _clone_marlin(b) for l, b in a.blocks.items()}) for t, a in gpu.items()}
    cpu_priv = {l: [k.ExpertGGML(e.gu.clone(), e.down.clone(), e.sg, e.su, e.sd) for e in v] for l, v in cpu.items()}
    engine = fc.Avx2CpuEngine(cpu_priv, place=False)
    store = fc.Nvfp4ArenaStore(gpu_priv, cpu_priv)
    cfg = SwapExecutorConfig(heat=HeatMigrationConfig(enabled=True, period_forwards=1, min_observations=1, decay=0.5,
                                                      hysteresis=0.1, min_gain=1.0, max_swaps=3),
                             expert_bytes=1000, max_bytes_per_step=40 * 2000)
    world = fc.construct_in_process(
        boot, host_experts=fc.ReferenceMarlinExperts(gpu_priv[TIER_HOST]),
        peer_experts={1: fc.ReferenceMarlinExperts(gpu_priv[TIER_PEER1]), 2: fc.ReferenceMarlinExperts(gpu_priv[TIER_PEER2])},
        cpu_engine=engine, door_rows=4, sub_chunk_rows=8, max_decode_rows=4, deadline_s=20.0, swap_cfg=cfg,
        data_backend=fc.ArenaSwapBackend(store))
    world.start_peers()
    host, parts = world.host.runtime, world.host
    tm = world.tier_maps["host"]
    swapped = 0
    for rnd in range(4):
        T = 6
        for layer in range(L):  # skew: hammer one cold and one peer expert per layer
            cold = [e for e in range(E) if int(tm.tier_of[layer, e]) == TIER_CPU]
            peer = [e for e in range(E) if int(tm.tier_of[layer, e]) == TIER_PEER1]
            h, _i, wt = _stream(src, rnd, layer, T)
            ids = torch.tensor([[cold[0], peer[0], cold[1]]] * T)
            out = host.moe_forward(layer, h, ids, wt)
            assert rel_err(out, dense_moe(src, layer, h, ids, wt)) < 0.04, (rnd, layer)
        rep = parts.driver.step()
        swapped += int(rep is not None and bool(rep.programs))
    h, ids, wt = _stream(src, 99, 0, 3)
    for layer in range(L):  # applies the last record; verifies the acks
        h, ids, wt = _stream(src, 99, layer, 3)
        out = host.moe_forward(layer, h, ids, wt)
        assert rel_err(out, dense_moe(src, layer, h, ids, wt)) < 0.04
    assert swapped >= 2 and parts.executor.stats.swaps > 0
    m = world.tier_maps
    for r in ("peer1", "peer2"):
        assert torch.equal(m["host"].tier_of, m[r].tier_of) and torch.equal(m["host"].slot_of, m[r].slot_of)
        assert torch.equal(m["host"].cpu_row, m[r].cpu_row)
    assert (m["host"].tier_of != boot.tier_map().tier_of).any()  # something really moved
    world.close()
    assert not world.errors, world.errors
    engine.close()


def _clone_marlin(b):
    import dataclasses

    return dataclasses.replace(b, **{f.name: (getattr(b, f.name).clone() if getattr(b, f.name) is not None else None)
                                     for f in dataclasses.fields(b)})
