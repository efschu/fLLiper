# SPDX-License-Identifier: Apache-2.0
"""WP5 rework acceptance: Basalt AVX2 NVFP4 expert kernel + per-CCD pool runtime (CPU only).

Run with CUDA_VISIBLE_DEVICES="" (NF holds the GPUs), one file at a time, plain pytest.
Real-expert tests read layer-0 experts 0..3 of the Qwen3.8-Flash-Next-NVFP4-nvidia safetensors via safe_open (a few MiB).
Observed numbers are printed (pytest -s) and recorded.
"""

from __future__ import annotations

import os
import resource

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_cpu_tier as T
from flliper.srt.layers.moe.formhp_cpu_nvfp4 import load_expert_projection
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

CKPT = os.environ.get(
    "FLLIPER_FORMHP_CKPT", "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
)
HAS_CKPT = os.path.isdir(CKPT)
needs_ckpt = pytest.mark.skipif(not HAS_CKPT, reason=f"checkpoint not present at {CKPT}")
COS_ACCEPT = 0.9999
H, I = 2560, 640

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.to(torch.float64).reshape(-1), b.to(torch.float64).reshape(-1)
    return float((a @ b) / (a.norm() * b.norm()))


def synthetic_proj(n, kk, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g)
    s = (torch.rand((n, kk // 16), generator=g) * 0.2 + 0.01).to(torch.float8_e4m3fn)
    return (w, s, 0.0021)


def synthetic_expert(seed):
    return (synthetic_proj(I, H, seed), synthetic_proj(I, H, seed + 1), synthetic_proj(H, I, seed + 2))


@pytest.fixture(scope="module")
def real_experts():
    out = {}
    for e in range(4):
        raw = {p: load_expert_projection(CKPT, 0, e, p) for p in ("gate_proj", "up_proj", "down_proj")}
        out[e] = tuple((r["weight"], r["weight_scale"], float(r["weight_scale_2"])) for r in raw.values())
    return out


# --------------------------------------------------------------------------- kernel vs float64 oracle


def test_kernel_matches_float64_oracle_on_synthetic_expert():
    gate, up, down = synthetic_expert(7)
    e = k.expert_from_native_projections(gate, up, down)
    x = torch.randn(4, H, generator=torch.Generator().manual_seed(1))
    c = cosine(k.expert_forward_single(e, x), k.expert_forward_oracle_float64(x, gate, up, down))
    print(f"[synthetic] cosine {c:.7f}")
    assert c >= COS_ACCEPT


@needs_ckpt
@pytest.mark.parametrize("nt", [1, 4])
def test_real_experts_0_to_3_cosine_vs_float64_oracle_at_q8_activations(real_experts, nt):
    worst = 1.0
    for ex in range(4):
        gate, up, down = real_experts[ex]
        e = k.expert_from_native_projections(gate, up, down)
        assert e.gu.shape == (2 * I, H // 64, 36) and e.down.shape == (H, I // 64, 36)
        x = torch.randn(nt, H, generator=torch.Generator().manual_seed(100 + ex))
        out = k.expert_forward_single(e, x)
        ref = k.expert_forward_oracle_float64(x, gate, up, down)
        c = cosine(out, ref)
        rel = float((out.double() - ref).norm() / ref.norm())
        print(f"[real] nt={nt} expert {ex}: cosine {c:.7f} rel.err {rel:.5f}")
        worst = min(worst, c)
        assert c >= COS_ACCEPT, (ex, c)
    print(f"[real] nt={nt} worst cosine {worst:.7f}")


@needs_ckpt
def test_real_experts_heavy_tailed_activations_reported_not_gated_tightly(real_experts):
    """Hidden states have outliers; one outlier per Q8_0 block inflates that block's step. Informational, loose bound."""
    worst = 1.0
    for ex in range(4):
        gate, up, down = real_experts[ex]
        e = k.expert_from_native_projections(gate, up, down)
        g = torch.Generator().manual_seed(200 + ex)
        x = torch.randn(4, H, generator=g) * (1 + 6 * (torch.rand(4, H, generator=g) > 0.995))
        c = cosine(k.expert_forward_single(e, x), k.expert_forward_oracle_float64(x, gate, up, down))
        print(f"[real, outliers] expert {ex}: cosine {c:.7f}")
        worst = min(worst, c)
    assert worst >= 0.999


# --------------------------------------------------------------------------- global scale is NOT folded (WP13 finding)


def test_global_scale_stays_a_separate_fp32_factor_in_the_regime_where_folding_flushes_blocks():
    """Folding weight_scale_2 into ggml's ue4m3 block scales is lossy (WP13: cosine 0.989 at weight std 0.02, most blocks
    flushed to zero at std 0.002). The CPU tier keeps the raw e4m3 block-scale bytes and applies sg/su/sd on the row
    sums. Regime here: block scales 1..8, global scale 1e-4 -> effective scale 1e-4..8e-4, weights of std ~1e-3: the
    effective scales sit below ue4m3's smallest normal (2**-6 / 2 in ggml units), so a fold flushes/coarsens them."""
    g = torch.Generator().manual_seed(21)

    def proj(n, kk):
        w = torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g)
        s = (1.0 + 7.0 * torch.rand((n, kk // 16), generator=g)).to(torch.float8_e4m3fn)
        return (w, s, 1.0e-4)

    gate, up, down = proj(I, H), proj(I, H), proj(H, I)
    eff = torch.cat([gate[1].float().flatten(), down[1].float().flatten()]) * 1.0e-4
    below = float((eff < 2.0**-6).float().mean())
    assert below > 0.99, below  # the lossy regime: every effective scale is under ue4m3's smallest normal
    e = k.expert_from_native_projections(gate, up, down)
    assert (e.sg, e.su, e.sd) == (1.0e-4, 1.0e-4, 1.0e-4)
    assert torch.equal(e.gu[:I, :, :4].reshape(I, -1), gate[1].view(torch.uint8))  # raw e4m3 bytes, untouched
    assert torch.equal(e.down[:, :, :4].reshape(H, -1), down[1].view(torch.uint8))
    x = torch.randn(2, H, generator=torch.Generator().manual_seed(9))
    out, ref = k.expert_forward_single(e, x), k.expert_forward_oracle_float64(x, gate, up, down)
    c = cosine(out, ref)
    print(f"[no-fold, {below:.0%} of effective scales below ue4m3 min normal] cosine {c:.7f}, |out| {float(out.abs().mean()):.3e}")
    assert float(out.abs().max()) > 0 and c >= COS_ACCEPT


@needs_ckpt
def test_real_expert_ggml_blob_carries_checkpoint_block_scale_bytes_and_raw_global_scales(real_experts):
    for ex in range(4):
        gate, up, down = real_experts[ex]
        e = k.expert_from_native_projections(gate, up, down)
        assert torch.equal(e.gu[:I, :, :4].reshape(I, -1), gate[1].view(torch.uint8))
        assert torch.equal(e.gu[I:, :, :4].reshape(I, -1), up[1].view(torch.uint8))
        assert torch.equal(e.down[:, :, :4].reshape(H, -1), down[1].view(torch.uint8))
        assert (e.sg, e.su, e.sd) == (gate[2], up[2], down[2])


# --------------------------------------------------------------------------- converters are the existing ones


@needs_ckpt
def test_marlin_resident_path_gives_the_same_ggml_bytes_as_the_direct_path(real_experts):
    """Variant (a): Marlin stays resident; the CPU copy is marlin -> native -> ggml. Must be bit-identical to the
    direct checkpoint -> ggml conversion (weights and block scales are permutations; the fp32 sidecar keeps the scale)."""
    ids = [0, 1, 2, 3]
    w13 = torch.stack([torch.cat((real_experts[e][0][0], real_experts[e][1][0]), 0) for e in ids])
    s13 = torch.stack([torch.cat((real_experts[e][0][1], real_experts[e][1][1]), 0) for e in ids])
    w2 = torch.stack([real_experts[e][2][0] for e in ids])
    s2 = torch.stack([real_experts[e][2][1] for e in ids])
    gs13 = torch.tensor([real_experts[e][0][2] for e in ids])
    gs2 = torch.tensor([real_experts[e][2][2] for e in ids])
    nb = nl.native_block_from_checkpoint(w13, w2, s13, s2, gs13, gs2)
    mb = nl.native_to_marlin(nb)
    for impl in ("ref", "gather"):
        via = k.experts_from_marlin_block(mb, [2, 0], impl=impl)  # a subset wave, requested order
        for got, ex in zip(via, (2, 0)):
            ref = k.expert_from_native_projections(*real_experts[ex])
            assert torch.equal(got.gu, ref.gu) and torch.equal(got.down, ref.down), (impl, ex)
            assert (got.sg, got.su, got.sd) == (ref.sg, ref.su, ref.sd)
    for got, ex in zip(k.experts_from_native_block(nb), ids):
        ref = k.expert_from_native_projections(*real_experts[ex])
        assert torch.equal(got.gu, ref.gu) and torch.equal(got.down, ref.down)


# --------------------------------------------------------------------------- pools: bit-identical to one thread


@pytest.mark.parametrize("pools_per_ccd,threads", [(1, None), (2, None), (1, 3), (3, 6)])
def test_pooled_batch_is_bit_identical_to_single_thread(pools_per_ccd, threads):
    experts = [k.expert_from_native_projections(*synthetic_expert(10 * i)) for i in range(3)]
    g = torch.Generator().manual_seed(5)
    calls = [(experts[0], torch.randn(1, H, generator=g)), (experts[1], torch.randn(3, H, generator=g)),
             (experts[2], torch.randn(4, H, generator=g))]
    ref = [k.expert_forward_single(e, x) for e, x in calls]
    with T.CpuTier(pools_per_ccd=pools_per_ccd, threads_per_ccd=threads) as tier:
        for got, want in zip(tier.run(calls), ref):
            assert torch.equal(got, want)
        placed = tier.place(experts)
        for p, e in zip(placed, experts):
            assert torch.equal(p.gu, e.gu) and torch.equal(p.down, e.down)
        for got, want in zip(tier.run([(p, x) for p, (_, x) in zip(placed, calls)]), ref):
            assert torch.equal(got, want)


def test_threads_are_pinned_where_the_pool_says():
    with T.CpuTier(pools_per_ccd=2) as tier:
        assert tier.probe_pinning() == [list(c) for _, c in tier.pool_cpus]


# --------------------------------------------------------------------------- byte split


def _covered_once(plan, geoms, phase):
    rows = [(f if phase == 0 else h) for h, f in geoms]
    seen = [[0] * r for r in rows]
    for sl in plan:
        for item, r0, r1 in sl:
            for r in range(r0, r1):
                seen[item][r] += 1
    return all(c == 1 for s in seen for c in s)


@pytest.mark.parametrize("phase", [0, 1])
@pytest.mark.parametrize("geoms", [[(H, I)], [(H, I)] * 6, [(H, I), (1280, 320), (H, I)]])
@pytest.mark.parametrize("shares", [[1.0] * 16, [1.0] * 8 + [1.0] * 8, [1.0, 1.0], [2.0, 1.0], [1.0, 0.0, 1.0], [3.0, 1.0, 1.0, 1.0]])
def test_byte_split_is_even_covers_every_row_once_and_follows_shares(geoms, phase, shares):
    plan = T.plan_byte_split(geoms, shares, phase)
    assert _covered_once(plan, geoms, phase)
    got = T.split_bytes(geoms, plan, phase)
    total = sum(got)
    want_total = sum((f if phase == 0 else h) * (2 * (h // 64) * 36 if phase == 0 else (f // 64) * 36) for h, f in geoms)
    assert total == want_total
    ssum = sum(shares)
    # one row pair of the widest row is the largest rounding we allow per cut (two cuts touch a consumer)
    row_pair = max(2 * (2 * (h // 64) * 36 if phase == 0 else (f // 64) * 36) for h, f in geoms)
    for g_b, s in zip(got, shares):
        assert abs(g_b - total * s / ssum) <= 2 * row_pair, (g_b, total * s / ssum)
        if s == 0:
            assert g_b == 0
    if len(set(shares)) == 1:  # equal shares -> max-min spread bounded by one row pair
        assert max(got) - min(got) <= 2 * row_pair
    if phase == 1:  # down rows stay pair-aligned (the 2-row kernel) except the very last cut of an item
        for sl in plan:
            for item, r0, r1 in sl:
                assert r0 % 2 == 0 and (r1 % 2 == 0 or r1 == H)


def test_two_ccd_pools_split_one_expert_into_equal_halves_by_bytes():
    geoms = [(H, I)]
    for phase in (0, 1):
        got = T.split_bytes(geoms, T.plan_byte_split(geoms, [1.0, 1.0], phase), phase)
        assert got[0] == got[1], (phase, got)
        print(f"[balance] phase {phase}: pool bytes {got}")


# --------------------------------------------------------------------------- shrink-to-CCD0, capacity (fake 2-CCD topology)


def _fake_two_ccds():
    allowed = sorted(os.sched_getaffinity(0))
    phys = [c for c in allowed if c < 8][:8]
    if len(phys) < 4:
        pytest.skip("needs 4 allowed cpus")
    half = len(phys) // 2
    return [T.Ccd(0, tuple(phys[:half]), tuple(phys[:half])), T.Ccd(1, tuple(phys[half:]), tuple(phys[half:]))]


def test_shrink_to_ccd0_hook_and_capacity_halving():
    topo = _fake_two_ccds()
    with T.CpuTier(ccds=topo, ccd_bytes_per_s=20e9) as tier:
        assert tier.active_ccds == (0, 1)
        cap = tier.capacity()
        assert cap.total_bytes_per_s == 40e9 and cap.per_ccd_bytes_per_s == {0: 20e9, 1: 20e9} and cap.source == "given"
        assert tier.pool_weights() == [20e9, 20e9]
        e = k.expert_from_native_projections(*synthetic_expert(3))
        x = torch.randn(2, H, generator=torch.Generator().manual_seed(2))
        ref = k.expert_forward_single(e, x)
        assert torch.equal(tier.run([(e, x)])[0], ref)
        tier.set_seat_state(True)  # a guest seat started
        assert tier.active_ccds == (0,) and tier.pool_weights() == [20e9, 0.0]
        cap = tier.capacity()
        assert cap.total_bytes_per_s == 20e9 and cap.active_ccds == (0,) and cap.threads == len(topo[0].physical)
        assert torch.equal(tier.run([(e, x)])[0], ref)  # CCD0 alone computes the whole expert, same bits
        tier.set_seat_state(False)
        assert tier.active_ccds == (0, 1) and tier.capacity().total_bytes_per_s == 40e9
        assert torch.equal(tier.run([(e, x)])[0], ref)
        with pytest.raises(ValueError):
            tier.set_active_ccds([5])


def test_seat_policy_is_pure():
    assert T.active_ccds_for_seat_state(False, (0, 1)) == (0, 1)
    assert T.active_ccds_for_seat_state(True, (0, 1)) == (0,)
    assert T.active_ccds_for_seat_state(True, (0,)) == (0,)
    assert T.active_ccds_for_seat_state(True, (1,)) == (1,)  # only CCD1 usable: nothing to shrink to


def test_topology_detection_on_this_host():
    ccds = T.detect_ccds()
    assert len(ccds) >= 1 and all(len(c.physical) <= len(c.cpus) for c in ccds)
    assert not set(ccds[0].cpus) & set(ccds[-1].cpus) or len(ccds) == 1
    with T.CpuTier() as tier:
        usable = set(tier.usable_ccds)
        allowed = set(os.sched_getaffinity(0))
        # formhp-swaplfu-1026b: a CCD is usable when ANY of its cpus is allowed -- physical cores first, the SMT siblings
        # when the affinity holds only those
        assert usable == {c.index for c in ccds if allowed & set(c.cpus)}
        print(f"[topology] known CCDs {[c.index for c in ccds]}, usable {sorted(usable)}, unusable {tier.unusable_ccds}")


def test_rss_stays_small_after_placing_many_copies():
    e = k.expert_from_native_projections(*synthetic_expert(1))
    with T.CpuTier() as tier:
        placed = tier.place([e] * 32)
        assert len(placed) == 32
    rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(f"[rss] peak {rss_gib:.2f} GiB")
    assert rss_gib < 2.0
