"""Form B ExpertTierMap (WP3) -- nf-formb-design-1025.md section 6 row 3.

Pinned here (CPU, torch reference only -- the Triton kernel lands in WP15 and
will be parity-tested against exactly these invariants):
  * random top-k over the real geometry: the four tier masks are a STRICT
    PARTITION -- their union covers every lookup and no id sits in two tiers;
  * a dense fp32 reference MoE (tiny dims) equals the sum of the tier partial
    sums BIT-FOR-BIT (integer-valued operands keep every float32 sum exact,
    so grouping by tier may not move the result at all);
  * sentinels: CPU-resident ids classify to NO_SLOT, GPU-resident to NO_ROW;
  * classify refuses bad layer/id inputs by name;
  * the LFU-decay reference reproduces the closed form sum(counts_i *
    decay^(n-i)) and the decay-then-add ordering.
"""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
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
from flliper.srt.layers.moe.formhp_tier_map import (
    ExpertTierMap,
    HeatCounterReference,
    TierMapError,
    lfu_decay_update,
)

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

TIER_ORDER = (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU)


def small_map() -> ExpertTierMap:
    """4 layers x 12 experts; flat heat -> id-order dealing: host 0-3, the
    peer block 4-8 round-robin (formhp-int19-1026 balanced peers: peer1 4,6,8,
    peer2 5,7), cpu 9-11."""
    tables = deal_placement(
        np.zeros((4, 12), np.int64),
        {TIER_HOST: 4, TIER_PEER1: 3, TIER_PEER2: 2, TIER_CPU: 3},
        num_experts=12,
        num_layers=4,
        heat_source="test",
    )
    return ExpertTierMap.from_placement(tables, device="cpu")


class TestClassifyPartition(unittest.TestCase):
    def setUp(self):
        self.tier_map = small_map()

    def test_random_topk_is_strict_partition(self):
        rng = np.random.default_rng(11)
        covered = {t: 0 for t in TIER_ORDER}
        for _ in range(200):
            ids = torch.from_numpy(rng.integers(0, 12, size=(6, 3)))
            cls = self.tier_map.classify(0, ids)
            stack = torch.stack([cls.masks[t] for t in TIER_ORDER])
            self.assertTrue(torch.equal(stack.sum(dim=0), torch.ones_like(stack[0], dtype=torch.int64)),
                            "union of tier masks must cover every lookup exactly once")
            for t in TIER_ORDER:
                covered[t] += int(cls.masks[t].sum())
            # per-id tier code agrees with the masks
            for t in TIER_ORDER:
                self.assertTrue(torch.equal(cls.masks[t], cls.tier_of_ids == t))
        self.assertTrue(all(v > 0 for v in covered.values()), "test must reach all tiers")

    def test_slot_and_cpu_sentinels(self):
        ids = torch.tensor([[1, 6, 10]])  # host, peer1, cpu
        cls = self.tier_map.classify(0, ids)
        self.assertEqual(int(cls.local_slot[0, 0]), 1 - 0)  # host row: id 1 -> slot 1
        self.assertEqual(int(cls.local_slot[0, 1]), 1)      # peer1 row: id 6 -> slot 1 (peer1 holds 4,6,8)
        self.assertEqual(int(cls.local_slot[0, 2]), NO_SLOT)
        self.assertEqual(int(cls.cpu_row[0, 2]), 10 - 9)    # cpu row: id 10 -> row 1
        self.assertEqual(int(cls.cpu_row[0, 0]), NO_ROW)
        self.assertEqual(int(cls.cpu_row[0, 1]), NO_ROW)

    def test_bad_inputs_refuse_by_name(self):
        with self.assertRaises(TierMapError):
            self.tier_map.classify(9, torch.tensor([[1]]))
        with self.assertRaises(TierMapError):
            self.tier_map.classify(0, torch.tensor([[12]]))
        with self.assertRaises(TierMapError):
            self.tier_map.classify(0, torch.tensor([[-2]]))
        # formhp-adaptk-1028: -1 is a masked verify row (FORMHP-ADAPTIVE-K) -- no tier, not an error
        cls = self.tier_map.classify(0, torch.tensor([[-1]]))
        self.assertEqual(int(cls.tier_of_ids[0, 0]), 255)
        self.assertFalse(any(bool(m.any()) for m in cls.masks.values()))

    def test_real_geometry_partition(self):
        from flliper.srt.formhp_plan import (
            QWEN38_FLASH_NEXT_GEOMETRY, FormHPPosts, RIG_CARDS_FORM_B, solve_form_hp,
        )
        plan = solve_form_hp(RIG_CARDS_FORM_B(), FormHPPosts.section_2_3(mtp_gib=2.51),
                             QWEN38_FLASH_NEXT_GEOMETRY)
        tables = deal_placement(
            np.random.default_rng(3).multinomial(50_000, np.ones(512) / 512, size=48),
            {TIER_HOST: plan.slots[0], TIER_PEER1: plan.slots[1],
             TIER_PEER2: plan.slots[2], TIER_CPU: plan.cold_slots},
            num_experts=512, num_layers=48, heat_source="test",
        )
        tier_map = ExpertTierMap.from_placement(tables, device="cpu")
        ids = torch.from_numpy(np.random.default_rng(5).integers(0, 512, size=(8, 8)))
        cls = tier_map.classify(7, ids)
        stack = torch.stack([cls.masks[t] for t in TIER_ORDER])
        self.assertTrue(torch.equal(stack.sum(dim=0), torch.ones_like(stack[0], dtype=torch.int64)))


class TestDenseReferenceEquivalence(unittest.TestCase):
    def test_tier_partials_bit_equal_dense(self):
        tier_map = small_map()
        rng = np.random.default_rng(23)
        T, k, E, H = 6, 3, 12, 4
        ids = torch.from_numpy(rng.integers(0, E, size=(T, k)))
        # Integer-valued operands: every float32 addend and partial sum stays
        # below 2**24, so all three summation schemes are EXACT integer sums
        # and must agree bit for bit.
        y = torch.from_numpy(rng.integers(-4, 5, size=(T, E, H)).astype(np.float32))
        w = torch.from_numpy(rng.integers(1, 6, size=(T, k)).astype(np.float32))

        dense = torch.zeros((T, H), dtype=torch.float32)
        for t in range(T):
            for j in range(k):
                dense[t] += w[t, j] * y[t, int(ids[t, j])]

        cls = tier_map.classify(2, ids)
        total = torch.zeros((T, H), dtype=torch.float32)
        for tier in TIER_ORDER:
            partial = torch.zeros((T, H), dtype=torch.float32)
            mask = cls.masks[tier]
            for t in range(T):
                for j in range(k):
                    if bool(mask[t, j]):
                        partial[t] += w[t, j] * y[t, int(ids[t, j])]
            total += partial
        self.assertTrue(torch.equal(dense, total),
                        "sum of tier partial sums must equal the dense reference bit-for-bit")


class TestLfuDecayReference(unittest.TestCase):
    def test_closed_form_exponential_weights(self):
        decay = 0.5
        counters = HeatCounterReference(num_layers=2, num_experts=6, decay=decay)
        rounds = [
            (0, torch.tensor([[1, 1], [2, 1]])),   # counts: 1->3, 2->1
            (1, torch.tensor([[4]])),              # layer 1
            (0, torch.tensor([[2, 2]])),           # counts: 2->2
        ]
        for layer, ids in rounds:
            counters.update(layer, ids)
        n = len(rounds)
        # expert 1: 3*decay^2, expert 2: 1*decay^2 + 2, expert 4: 1*decay^1
        expected0 = torch.zeros(6, dtype=torch.float64)
        expected0[1] = 3 * decay ** 2
        expected0[2] = 1 * decay ** 2 + 2
        self.assertTrue(torch.allclose(counters.heat[0], expected0))
        self.assertAlmostEqual(float(counters.heat[1, 4]), decay ** (n - 2))

    def test_decay_then_add_ordering(self):
        heat = torch.zeros(4, dtype=torch.float64)
        counts = torch.tensor([0, 5, 0, 0], dtype=torch.float64)
        out = lfu_decay_update(heat, counts, 0.5)
        self.assertEqual(out.tolist(), [0.0, 5.0, 0.0, 0.0])  # add happens AFTER decay
        out2 = lfu_decay_update(out, counts, 0.5)
        self.assertEqual(out2.tolist(), [0.0, 7.5, 0.0, 0.0])  # 5*0.5 + 5
        with self.assertRaises(TierMapError):
            lfu_decay_update(heat, counts, 0.0)

    def test_counts_round_does_not_age_other_layers(self):
        counters = HeatCounterReference(num_layers=2, num_experts=4, decay=0.5)
        counters.update(0, torch.tensor([[1]]))
        before = counters.heat[1].clone()
        out = counters.counts_round(0, torch.tensor([[1]]))
        self.assertTrue(torch.equal(out[1], before))
        self.assertAlmostEqual(float(out[0, 1]), 1 * 0.5 + 1)


if __name__ == "__main__":
    unittest.main()
