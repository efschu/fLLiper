# SPDX-License-Identifier: Apache-2.0
"""formhp-leanlane-1031: the FORMHP-MOE-LEAN boot self-test no longer depends on the chance of its data.

Metal (formb 31.10. 12:10, image 8c7379a811, NVFP4, TP0 = 5090): ``CAPTURE SELF-TEST FAILED (rows=48 host replay 0: 53 of 122880
outputs differ in rows [36] (rows with a -1 lane among them: 1/1 ...))``; the same on 30.10. 21:51 (bc166d9280: rows [36, 47], 86 outputs
= 53 + 33, the 1029 form failing too, with row 47 -- a row WITHOUT any -1 lane -- as its only difference); 28 other boots with the same
seeded data PASSED. Findings pinned here:

  * the -1 lane is not the discriminator: with ~40 % dead lanes (k = 10) 99.4 % of the rows have one, so "1/1 rows with a -1 lane" says
    nothing (``test_a_random_row_almost_always_has_a_dead_lane``);
  * the lean chain equals the old chain bit for bit on every dead-lane pattern (the 1029 tests: ``cache3`` zeroed, epilog sums every
    lane) -- what makes the comparison flaky is the DATA: ``moe_align_block_size`` (> 64 buckets) sorts an expert's tokens by
    ``atomicAdd`` (order changes per launch) and Marlin's stripe partition gives the second block of an expert another k-split than the
    first, so a token that lands in the second block has other bf16 bits. That only matters for an expert with MORE live lanes than
    ``block_size_m`` (``test_the_sort_order_decides_the_bits_only_for_an_expert_above_one_block``) -- uniform random slots put one into
    ~5 % of the (T = 48, slots 134) data sets (``test_old_data_of_the_self_test_hit_a_hot_expert``);
  * the self-test's data are now a FIXED -1 pattern (every lane position dead alone and live alone, parities, the residues of lane % 3 = a
    host / peers / CPU split of one routing, halves; row 0 all dead and the last row all live from 8 rows on; T = 1 is a mixed row, no
    longer the vacuous all-dead one) with slots dealt out balanced (no slot above ceil(live / slots) lanes), for any seed.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import flliper.srt.layers.moe.formhp_marlin_grouped as G  # noqa: E402
from flliper.srt.layers.moe import formhp_moe_lean as lean  # noqa: E402
from flliper.srt.layers.moe import fused_moe_triton as pkg  # noqa: E402
from flliper.srt.layers.moe.fused_moe_triton import fused_marlin_moe as fm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_moe_lean_1029 import (FakeCapture, H, K, S, Stand, _inputs, _masked, _same_bits, stand)  # noqa: E402,F401

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


def _fill(T, k, slots, seed, rot=None):
    g = torch.Generator().manual_seed(seed)
    h = torch.empty(T, 8, dtype=torch.bfloat16)
    ids = torch.empty(T, k, dtype=torch.int32)
    w = torch.empty(T, k)
    add = torch.empty(T, 8, dtype=torch.bfloat16)
    if rot is None:
        G._lean_capture_fill(h, ids, w, add, slots, g, dirty=False)
    else:
        G._lean_capture_fill(h, ids, w, add, slots, g, dirty=False, rot=rot)
    return ids, w


# --------------------------------------------------------------------------------------------------------------------------
# the data of the self-test
# --------------------------------------------------------------------------------------------------------------------------
def test_a_random_row_almost_always_has_a_dead_lane():
    """The metal line 'rows with a -1 lane among them: 1/1' is no evidence: P(no -1 lane in a row) = 0.6^10 = 0.6 %."""
    g = torch.Generator().manual_seed(5)
    dead = torch.rand(20000, 10, generator=g) < 0.4
    assert float(dead.any(dim=1).float().mean()) > 0.99


@pytest.mark.parametrize("T,k", [(1, 10), (2, 10), (8, 10), (48, 10), (8, 8), (48, 8), (3, 3)])
def test_every_self_test_call_has_dead_and_live_lanes_whatever_the_data(T, k):
    for rot in range(4):
        live = G.lean_lane_mask(T, k, rot)
        assert live.shape == (T, k) and live.dtype == torch.bool
        assert not bool(live.all()), "at least one -1 lane in every call"
        assert bool(live.any()), "never a vacuous all-dead call"
        if T >= 8:
            assert not bool(live[0].any()) and bool(live[T - 1].all()), "row 0 entirely -1, last row entirely live"
        if T < 8:  # every row of a small call is a MIXED row: a dead lane AND a live lane
            assert bool((live.any(dim=1) & ~live.all(dim=1)).all())


def test_t1_is_a_mixed_row_not_the_vacuous_all_dead_row():
    live = G.lean_lane_mask(1, 10)
    assert int((~live).sum()) == 1 and int(live.sum()) == 9
    ids, w = _fill(1, 10, 150, seed=1)
    assert int((ids < 0).sum()) == 1 and bool((w[ids < 0] == 0).all()) and bool((w[ids >= 0] > 0).all())


def test_the_pattern_covers_every_lane_position_and_every_split_at_48_rows():
    k = 10
    live = G.lean_lane_mask(48, k)
    rows = {tuple(r.tolist()) for r in live}
    for i in range(k):  # every lane position dead alone / live alone
        assert tuple(j != i for j in range(k)) in rows, f"lane {i} dead alone"
        assert tuple(j == i for j in range(k)) in rows, f"lane {i} live alone"
    for c in range(3):  # the three tiers of a host / peers / CPU split of one routing, each as its own row, and they partition the lanes
        assert tuple(j % 3 == c for j in range(k)) in rows
    split = torch.stack([torch.arange(k) % 3 == c for c in range(3)])
    assert bool((split.sum(dim=0) == 1).all())
    assert tuple(j % 2 == 0 for j in range(k)) in rows and tuple(j % 2 == 1 for j in range(k)) in rows
    assert tuple(j < 5 for j in range(k)) in rows and tuple(j >= 5 for j in range(k)) in rows
    # rot walks the pattern: the next replay sees other rows in the same places
    assert not torch.equal(live, G.lean_lane_mask(48, k, 1))


@pytest.mark.parametrize("slots", [122, 134, 150, 12])
def test_the_data_never_hit_a_hot_expert_for_any_seed(slots):
    """No slot carries more live lanes than ``ceil(live / slots)`` -- far below ``block_size_m`` (8 at these shapes) -- and a token
    never routes twice to one slot, for ANY seed; the weights are +0.0 exactly on the -1 lanes. (On the uniform random slots of the
    1029 form ~5 % of the seeds at slots 134 put 9+ lanes on one expert: this test is red there.)"""
    T, k = 48, 10
    worst = 0
    for seed in range(300):
        ids, w = _fill(T, k, slots, seed)
        n_live = int((ids >= 0).sum())
        worst = max(worst, G.max_lanes_per_slot(ids))
        if slots >= 122:  # block_size_m = 8 at 480 lanes: a hot expert = a second block = the sort order decides its tokens' bits
            assert G.max_lanes_per_slot(ids) <= 8, f"hot expert at seed {seed}"
        assert G.max_lanes_per_slot(ids) <= -(-n_live // slots), (seed, slots)
        for r in range(T):
            row = ids[r][ids[r] >= 0]
            assert row.numel() == row.unique().numel() or slots < k, (seed, r)
        assert bool((w[ids < 0].view(torch.int32) == 0).all()) and bool((w[ids >= 0] > 0).all())
        assert bool((ids < slots).all()) and bool((ids >= -1).all())


def test_old_data_of_the_self_test_hit_a_hot_expert():
    """The 1029 data (uniform random slots, 40 % dead): how often one expert gets more live lanes than a block holds (the 8 of
    block_size_m at T = 48, slots 134). Documents the rate behind the flaky metal verdict; a model of the old fill, not of the new."""
    hot = 0
    for seed in range(400):
        g = torch.Generator().manual_seed(seed)
        i = torch.randint(0, 134, (48, 10), generator=g, dtype=torch.int32)
        dead = torch.rand(48, 10, generator=g) < 0.4
        dead[0] = True
        dead[47] = False
        i = torch.where(dead, torch.full_like(i, -1), i)
        hot += int(G.max_lanes_per_slot(i) > 8)
    assert 4 <= hot <= 60, hot  # ~5 %


# --------------------------------------------------------------------------------------------------------------------------
# the mechanism: a block-rank dependent GEMM + an atomics-ordered align (stand-ins of Marlin's stripe cut and the sgl sort)
# --------------------------------------------------------------------------------------------------------------------------
class NoisyStand(Stand):
    """Marlin's k-split differs for the ``rank``-th block of an expert (stripe partition by block rank): the GEMM's result for a row
    carries a rank dependent rounding; the align orders an expert's tokens by an ATOMICS race (here: a new shuffle per call)."""

    def __init__(self, arena, seed=0, noise=0):
        super().__init__(arena, seed)
        self.noise = torch.Generator().manual_seed(noise)

    def align(self, topk_ids, block_size, num_experts):  # instance method: the sort order changes with every launch
        flat = topk_ids.reshape(-1).tolist()
        numel = len(flat)
        pad = numel * block_size if numel < num_experts + 1 else numel + (num_experts + 1) * (block_size - 1)
        sorted_ids = torch.full((pad,), numel, dtype=torch.int32)
        expert_ids = torch.full(((pad + block_size - 1) // block_size,), -1, dtype=torch.int32)
        pos = 0
        for e in [-1] + list(range(num_experts)):
            ln = [i for i, x in enumerate(flat) if x == e]
            if not ln:
                continue
            order = torch.randperm(len(ln), generator=self.noise).tolist()
            ln = [ln[j] for j in order]
            nb = (len(ln) + block_size - 1) // block_size
            sorted_ids[pos:pos + len(ln)] = torch.tensor(ln, dtype=torch.int32)
            expert_ids[pos // block_size:pos // block_size + nb] = e
            pos += nb * block_size
        return sorted_ids, expert_ids, torch.tensor([pos], dtype=torch.int32)

    def gemm(self, a, c, bq, bias, bs, gs, bz, gidx, perm, ws, sorted_ids, expert_ids, ntpp, tw, *, moe_block_size, top_k,
             mul_topk_weights, is_ep, **kw):
        self.calls.append("gemm")
        assert int(ws.count_nonzero()) == 0
        W = self.dense[bq.data_ptr()]
        lanes = kw["size_m"] * top_k
        n = int(ntpp.reshape(-1)[0])
        seen = {}
        for b in range(n // moe_block_size):
            e = int(expert_ids[b])
            if e == -1:
                continue
            rank = seen.get(e, 0)
            seen[e] = rank + 1
            for r in sorted_ids[b * moe_block_size:(b + 1) * moe_block_size].tolist():
                if r >= lanes:
                    continue
                y = (a[r // top_k].float() @ W[e]) * (1.0 + 0.02 * rank)  # the stripe cut of the rank-th block
                if mul_topk_weights:
                    y = y * tw.reshape(-1)[r].float()
                c[r] = y.to(c.dtype)
        return c


@pytest.fixture
def noisy(stand, monkeypatch):
    st = NoisyStand(stand.arena)
    monkeypatch.setattr(fm, "moe_wna16_marlin_gemm", st.gemm, raising=False)
    monkeypatch.setattr(pkg, "moe_align_block_size", st.align)
    return st


def _both(noisy, arena, T, ids, seed):
    h, _, w, _ = _inputs(T, seed=seed)
    wm = _masked(ids, w)
    plan = G.check_marlin_call(h, arena, ids, wm, "filtered")
    ref = G._old_chain(h, arena, ids, wm, plan, None, False, None)
    mine = lean.lean_marlin_moe(h, arena, ids, wm, num_experts=S)
    return mine, ref


def test_capture_selftest_with_a_noisy_sort_passes_on_the_fixed_data(stand, noisy):
    a = stand.arena
    hs = torch.zeros(48, H, dtype=torch.bfloat16)
    plan = G.check_marlin_call(hs, a, torch.zeros(48, K, dtype=torch.int32), torch.zeros(48, K), "filtered")
    old = lambda h, i, w: G._old_chain(h, a, i, w, plan, None, False, None)  # noqa: E731
    for n in range(3):
        noisy.noise.manual_seed(n)
        ok, why = G._lean_capture_selftest(hs, a, plan, None, old, harness=FakeCapture())
        assert ok, why


# --------------------------------------------------------------------------------------------------------------------------
# the verdict lines
# --------------------------------------------------------------------------------------------------------------------------
def test_failure_line_names_the_reference_noise_and_the_hottest_slot(stand, monkeypatch):
    real = lean.launch_epilog

    def bad(c3, ids, out, scale, add=None, mask_ids=False):
        r = real(c3, ids, out, scale, add, mask_ids=mask_ids)
        if r.dtype == torch.float32:
            r.mul_(1.5)  # a real error, in place: the chain returns ``out`` (formhp-p2b-1107: 2^-20 is within the tolerance)
        return r

    monkeypatch.setattr(lean, "launch_epilog", bad)
    a = stand.arena
    hs = torch.zeros(8, H, dtype=torch.bfloat16)
    plan = G.check_marlin_call(hs, a, torch.zeros(8, K, dtype=torch.int32), torch.zeros(8, K), "filtered")
    old = lambda h, i, w: G._old_chain(h, a, i, w, plan, None, False, None)  # noqa: E731
    ok, why = G._lean_capture_selftest(hs, a, plan, None, old, harness=FakeCapture())
    assert not ok and "host replay 0" in why, why
    assert "old chain vs itself: 0 outputs differ" in why and "most live lanes on one slot:" in why, why


def test_eager_selftest_data_of_one_row_has_a_live_and_a_dead_lane(stand, monkeypatch):
    seen = []
    real = lean.lean_marlin_moe

    def spy(h, arena, ids, *a, **kw):
        seen.append(ids.clone())
        return real(h, arena, ids, *a, **kw)

    monkeypatch.setattr(lean, "lean_marlin_moe", spy)
    tx = stand.tx
    h, ids, w, sh = _inputs(1)
    tx.call_add(0, h, ids, _masked(ids, w), sh)
    assert G._LEAN["ok"] is True, G._LEAN
    first = seen[0]  # the self-test's own call (synthetic ids), before the real one
    assert first.shape[0] == 1 and bool((first < 0).any()) and bool((first >= 0).any())
