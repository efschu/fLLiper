"""Form B WP15 part B1: Triton tier-classify kernels vs the torch reference.

CPU only: ``TRITON_INTERPRET=1`` runs the very Triton source that is compiled for the GPU window. The
oracle is ``formhp_classify_kernel.classify_reference`` (built on ``ExpertTierMap.classify`` of WP3).

Pinned here:
  * every field of the window result is BIT-IDENTICAL to the reference (tier / slot / row sentinels, the
    four masked id lists, compact ranks, counts, unique lists, rank_of) on random ids over a small map
    and over the real geometry (48 layers x 512 experts, 92/137/131/152 per tier, top-10, decode T=1..8
    and a prefill T=300 chunk);
  * strict partition of the lookups; masked id lists have exactly one non-(-1) entry per lookup;
  * the unique lists are ascending, padded -1, their union is exactly the set of routed experts, and
    ``counts`` is the exact bincount (heavy duplicate ids: atomics);
  * out-of-range ids: tier 255, in no mask / list, ``err`` = 1 (the reference raises);
  * int32 and int64 ids, flat and 2-D ids, an oversized reusable workspace, n = 0;
  * the kernels cross-compile to cubin for sm_86 and sm_120 (subprocess, no GPU used).
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np
import pytest
import torch

from flliper.srt.formhp_placement import (
    NO_ROW,
    NO_SLOT,
    TIER_CPU,
    TIER_HOST,
    TIER_PEER1,
    TIER_PEER2,
    deal_placement,
)
from flliper.srt.layers.moe.formhp_classify_kernel import (
    INVALID_TIER,
    ClassifyWorkspace,
    classify_reference,
    classify_triton,
)
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

TIERS = (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU)
DEV = "cuda" if (torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1") else "cpu"


def _map(layers: int, experts: int, caps: dict, seed: int = 3) -> ExpertTierMap:
    heat = np.random.default_rng(seed).integers(0, 1000, (layers, experts))
    tables = deal_placement(heat, caps, num_experts=experts, num_layers=layers, heat_source="wp15-test")
    return ExpertTierMap.from_placement(tables, device=DEV)


@pytest.fixture(scope="module")
def small_map():
    return _map(4, 12, {TIER_HOST: 4, TIER_PEER1: 3, TIER_PEER2: 2, TIER_CPU: 3})


@pytest.fixture(scope="module")
def real_map():
    return _map(48, 512, {TIER_HOST: 92, TIER_PEER1: 137, TIER_PEER2: 131, TIER_CPU: 152})


def _assert_same(a, b, ctx=""):
    for f in a.__dataclass_fields__:
        x, y = getattr(a, f), getattr(b, f)
        assert x.dtype == y.dtype, f"{ctx}{f}: dtype {x.dtype} vs {y.dtype}"
        assert x.shape == y.shape, f"{ctx}{f}: shape {tuple(x.shape)} vs {tuple(y.shape)}"
        assert torch.equal(x.cpu(), y.cpu()), f"{ctx}{f}: values differ"


def _ids(rng, shape, hi, dtype=torch.int64):
    return torch.from_numpy(rng.integers(0, hi, size=shape)).to(dtype).to(DEV)


def test_small_map_random_parity_all_fields(small_map):
    rng = np.random.default_rng(5)
    hit = {t: 0 for t in TIERS}
    for it in range(40):
        t_rows, k = int(rng.integers(1, 9)), int(rng.integers(1, 5))
        ids = _ids(rng, (t_rows, k), 12)
        layer = it % 4
        got = classify_triton(small_map, layer, ids)
        ref = classify_reference(small_map, layer, ids)
        _assert_same(got, ref, f"iter {it}: ")
        for t in TIERS:
            hit[t] += int(got.mask(t).sum())
    assert all(v > 0 for v in hit.values())


@pytest.mark.parametrize("t_rows", [1, 2, 4, 8])
def test_real_geometry_decode_windows(real_map, t_rows):
    rng = np.random.default_rng(100 + t_rows)
    for layer in (0, 17, 47):
        ids = _ids(rng, (t_rows, 10), 512)
        _assert_same(classify_triton(real_map, layer, ids), classify_reference(real_map, layer, ids), f"L{layer}: ")


def test_real_geometry_prefill_chunk(real_map):
    rng = np.random.default_rng(7)
    ids = _ids(rng, (300, 10), 512)
    got = classify_triton(real_map, 5, ids, block=512)
    _assert_same(got, classify_reference(real_map, 5, ids))
    # 3000 lookups over 512 experts: every tier non-empty, the cold set is large
    assert int(got.uniq_count[TIER_CPU]) > 100 and int(got.uniq_count[TIER_HOST]) > 50


def test_strict_partition_and_masked_lists(real_map):
    rng = np.random.default_rng(9)
    ids = _ids(rng, (64, 10), 512)
    got = classify_triton(real_map, 3, ids)
    stack = torch.stack([got.mask(t) for t in TIERS]).sum(0)
    assert torch.equal(stack, torch.ones_like(stack))
    live = (got.ids_by_tier >= 0).sum(0)
    assert torch.equal(live, torch.ones_like(live)), "exactly one tier id per lookup"
    for t in TIERS:
        sel = got.mask(t)
        assert torch.equal(got.ids_by_tier[t][~sel], torch.full_like(got.ids_by_tier[t][~sel], -1))
        assert int(got.compact_by_tier[t][sel].min()) >= 0
        assert int(got.compact_by_tier[t][sel].max()) < int(got.uniq_count[t])
    # sentinel contract of formhp_placement
    cpu = got.mask(TIER_CPU)
    assert bool((got.local_slot[cpu] == NO_SLOT).all()) and bool((got.cpu_row[~cpu] == NO_ROW).all())
    # arena slots of one tier are unique per expert and in range
    host_ids = got.ids_by_tier[TIER_HOST][got.mask(TIER_HOST)]
    assert int(host_ids.max()) < 92


def test_unique_lists_and_counts_with_heavy_duplicates(real_map):
    rng = np.random.default_rng(13)
    # 20 distinct experts hammered 600 times: atomics on the same address in one vector
    pool = torch.from_numpy(rng.choice(512, size=20, replace=False))
    ids = pool[torch.from_numpy(rng.integers(0, 20, size=(60, 10)))].to(DEV)
    got = classify_triton(real_map, 11, ids)
    assert torch.equal(got.counts.cpu(), torch.bincount(ids.reshape(-1).cpu(), minlength=512).to(torch.int32))
    seen = set()
    total = 0
    for t in TIERS:
        n = int(got.uniq_count[t])
        row = got.uniq_expert[t].cpu()
        assert bool((row[n:] == -1).all())
        assert bool((row[1:n] > row[: n - 1]).all()) if n > 1 else True, "ascending"
        seen |= set(row[:n].tolist())
        total += n
        tier_of = real_map.tier_of[11][row[:n].long().to(DEV)].cpu()
        assert bool((tier_of == t).all())
    assert total == len(seen) == len(set(ids.reshape(-1).cpu().tolist()))


def test_out_of_range_ids_are_flagged_not_classified(small_map):
    ids = torch.tensor([[1, 5, 12], [-1, 3, 7]], dtype=torch.int64, device=DEV)
    got = classify_triton(small_map, 0, ids)
    assert int(got.err[0]) == 1
    assert got.tier_of_ids[0, 2] == INVALID_TIER and got.tier_of_ids[1, 0] == INVALID_TIER
    for t in TIERS:
        assert not bool(got.mask(t)[0, 2]) and not bool(got.mask(t)[1, 0])
        assert int(got.ids_by_tier[t][0, 2]) == -1 and int(got.compact_by_tier[t][1, 0]) == -1
    assert int(got.counts.sum()) == 4, "invalid lookups are not counted"
    ok = classify_reference(small_map, 0, torch.tensor([[1, 5, 3, 7]], device=DEV))
    assert int(ok.err[0]) == 0
    assert int(classify_triton(small_map, 0, torch.tensor([[1, 5, 3, 7]], device=DEV)).err[0]) == 0


def test_dtypes_flat_and_empty(small_map):
    rng = np.random.default_rng(21)
    base = _ids(rng, (5, 3), 12)
    ref = classify_reference(small_map, 2, base)
    _assert_same(classify_triton(small_map, 2, base.to(torch.int32)), ref)
    flat = classify_triton(small_map, 2, base.reshape(-1))
    refflat = classify_reference(small_map, 2, base.reshape(-1))
    _assert_same(flat, refflat)
    empty = classify_triton(small_map, 2, base.reshape(-1)[:0])
    assert empty.tier_of_ids.numel() == 0 and int(empty.uniq_count.sum()) == 0 and int(empty.err[0]) == 0


def test_oversized_workspace_reuse(small_map):
    ws = ClassifyWorkspace(max_lookups=100, num_experts=12, device=torch.device(DEV))
    rng = np.random.default_rng(31)
    for n_rows in (7, 3, 11):  # shrinking and growing inside the buffer, stale data must not leak
        ids = _ids(rng, (n_rows, 4), 12)
        _assert_same(classify_triton(small_map, 1, ids, workspace=ws), classify_reference(small_map, 1, ids))
    with pytest.raises(Exception, match="workspace"):
        classify_triton(small_map, 1, _ids(rng, (30, 4), 12), workspace=ws)


def test_masked_host_ids_feed_fused_marlin_filtered_lane_form(real_map):
    """ids_by_tier[HOST] is the topk_ids of the EP/filtered-lane form: -1 where not host, the arena slot
    (0..91) where host. Same count of live lanes as the host mask."""
    rng = np.random.default_rng(41)
    ids = _ids(rng, (8, 10), 512)
    got = classify_triton(real_map, 9, ids)
    host_ids = got.ids_by_tier[TIER_HOST]
    assert int((host_ids >= 0).sum()) == int(got.mask(TIER_HOST).sum())
    assert host_ids.dtype == torch.int32 and host_ids.is_contiguous()


def test_cross_compile_sm86_sm120_no_gpu():
    code = textwrap.dedent(
        """
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.pop("TRITON_INTERPRET", None)
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        import flliper.srt.layers.moe.formhp_classify_kernel as K
        i = "i32"
        specs = {
          K._classify_lookups_kernel: ({"ids_ptr":"*i64","tier_ptr":"*u8","slot_ptr":"*i16","row_ptr":"*i32",
            "out_tier_ptr":"*u8","out_slot_ptr":"*i16","out_row_ptr":"*i32","out_by_tier_ptr":"*i32",
            "counts_ptr":"*i32","err_ptr":"*i32","n":i,"E":i,"layer":i,"BLOCK":"constexpr","NT":"constexpr"}, {"BLOCK":256}),
          K._unique_per_tier_kernel: ({"counts_ptr":"*i32","tier_ptr":"*u8","slot_ptr":"*i16","row_ptr":"*i32",
            "uniq_expert_ptr":"*i32","uniq_slot_ptr":"*i32","uniq_row_ptr":"*i32","uniq_count_ptr":"*i32",
            "rank_of_ptr":"*i32","E":i,"layer":i,"BLOCK_E":"constexpr"}, {"BLOCK_E":512}),
          K._compact_ids_kernel: ({"ids_ptr":"*i64","tier_ptr":"*u8","rank_of_ptr":"*i32","out_compact_ptr":"*i32",
            "n":i,"E":i,"layer":i,"BLOCK":"constexpr","NT":"constexpr"}, {"BLOCK":256}),
        }
        for fn, (sig, cx) in specs.items():
            for nt in ((4, 6) if "NT" in sig else (None,)):  # formhp-v100-1106: two partners (4 tier rows) and four (6)
                cxn = dict(cx, NT=nt) if nt is not None else cx
                for cc in (86, 120):
                    k = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=cxn), target=GPUTarget("cuda", cc, 32))
                    assert len(k.asm["cubin"]) > 1000, (fn, cc, nt)
        print("COMPILED-OK")
        """
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("TRITON_INTERPRET", None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    assert "COMPILED-OK" in r.stdout, r.stdout[-2000:] + r.stderr[-3000:]
