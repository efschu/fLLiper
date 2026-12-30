"""Form B WP12 part 1: the three-tier ordered-promotion planner.

`plan_tiered_swaps` is `plan_heat_swaps` generalised to host (5090) > peers
(3080s) > CPU with STRICT order and promotions from a peer to the host
(change of 25.10. to design nf-formb-design-1025 §4.3). These tests pin
the planner's contract on its own; the executor/simulation tests live in
test_formhp_swaps_wp12.py.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import random
import unittest

from flliper.srt.layers.moe.expert_heat_migration import (
    DEFAULT_TIER_CLASS,
    TIER_CPU,
    TIER_HOST,
    TIER_PEER1,
    TIER_PEER2,
    HeatMigrationConfig,
    HeatWindow,
    plan_heat_swaps,
    plan_tiered_swaps,
)
from flliper.test.test_utils import CustomTestCase


def _layout(host, p1, p2, cpu):
    """tier_of row from four id lists."""
    n = len(host) + len(p1) + len(p2) + len(cpu)
    row = [None] * n
    for tier, ids in (
        (TIER_HOST, host),
        (TIER_PEER1, p1),
        (TIER_PEER2, p2),
        (TIER_CPU, cpu),
    ):
        for e in ids:
            row[e] = tier
    assert None not in row
    return row


def _apply(row, swaps):
    row = list(row)
    for s in swaps:
        assert row[s.promote] == s.promote_from
        assert row[s.demote] == s.demote_from
        row[s.promote], row[s.demote] = row[s.demote], row[s.promote]
    return row


class TestTieredPlanner(CustomTestCase):
    def test_peer_promoted_to_host_when_hotter(self):
        # host {0,1}, peers {2,3 | 4,5}, cpu {6,7}; expert 3 (peer1) is hotter
        # than host expert 1: ordered promotion peer -> host, as a PAIR.
        row = _layout([0, 1], [2, 3], [4, 5], [6, 7])
        heat = {0: 100, 1: 20, 2: 15, 3: 90, 4: 12, 5: 11, 6: 2, 7: 1}
        swaps = plan_tiered_swaps(heat, row, hysteresis=0.25, min_gain=1, max_swaps=4)
        self.assertEqual([(s.promote, s.demote) for s in swaps], [(3, 1)])
        self.assertEqual(swaps[0].promote_from, TIER_PEER1)
        self.assertEqual(swaps[0].demote_from, TIER_HOST)
        after = _apply(row, swaps)
        self.assertEqual(after[3], TIER_HOST)
        self.assertEqual(after[1], TIER_PEER1)

    def test_cpu_promoted_to_peer_and_host(self):
        row = _layout([0, 1], [2, 3], [4, 5], [6, 7])
        # 6 is hot on CPU: best pair is against the COLDEST better-class
        # member, which is a peer (heat 11), not the host.
        heat = {0: 100, 1: 80, 2: 15, 3: 14, 4: 12, 5: 11, 6: 70, 7: 1}
        swaps = plan_tiered_swaps(heat, row, hysteresis=0.25, min_gain=1, max_swaps=1)
        self.assertEqual([(s.promote, s.demote) for s in swaps], [(6, 5)])
        self.assertEqual(swaps[0].demote_from, TIER_PEER2)
        # cpu expert hotter than everything and the host-min is the coldest
        # better-class member (peers hotter than host-min): host swap.
        heat2 = {0: 30, 1: 20, 2: 50, 3: 60, 4: 70, 5: 80, 6: 200, 7: 1}
        sw2 = plan_tiered_swaps(heat2, row, hysteresis=0.25, min_gain=1, max_swaps=1)
        self.assertEqual((sw2[0].promote, sw2[0].demote), (6, 1))
        self.assertEqual(sw2[0].demote_from, TIER_HOST)

    def test_no_swap_between_the_two_peers(self):
        row = _layout([0], [1], [2], [3])
        heat = {0: 100, 1: 5, 2: 90, 3: 1}  # peer2 expert far hotter than peer1
        swaps = plan_tiered_swaps(heat, row, hysteresis=0.0, min_gain=0, max_swaps=8)
        for s in swaps:
            self.assertNotEqual(
                {DEFAULT_TIER_CLASS[s.promote_from], DEFAULT_TIER_CLASS[s.demote_from]},
                {1},
            )
        # 2 (peer2, 90) must not pair with 1 (peer1, 5)
        self.assertNotIn((2, 1), [(s.promote, s.demote) for s in swaps])

    def test_hysteresis_relative_and_absolute(self):
        row = _layout([0], [1], [], [2])
        heat = {0: 100, 1: 120, 2: 0}
        self.assertEqual(plan_tiered_swaps(heat, row, hysteresis=0.25, min_gain=0), [])
        self.assertEqual(plan_tiered_swaps(heat, row, hysteresis=0.0, min_gain=25), [])
        self.assertEqual(len(plan_tiered_swaps(heat, row, hysteresis=0.1, min_gain=10)), 1)

    def test_pinned_never_leave_and_never_promote(self):
        row = _layout([0, 1], [2], [3], [4])
        heat = {0: 1, 1: 50, 2: 100, 3: 90, 4: 80}
        swaps = plan_tiered_swaps(
            heat, row, pinned=frozenset({0}), hysteresis=0.0, min_gain=0, max_swaps=8
        )
        self.assertTrue(all(s.demote != 0 and s.promote != 0 for s in swaps))

    def test_disjoint_experts_and_max_swaps(self):
        rng = random.Random(7)
        n = 64
        ids = list(range(n))
        rng.shuffle(ids)
        row = _layout(ids[:8], ids[8:24], ids[24:40], ids[40:])
        heat = {e: rng.random() * 100 for e in range(n)}
        swaps = plan_tiered_swaps(heat, row, hysteresis=0.1, min_gain=1, max_swaps=5)
        self.assertLessEqual(len(swaps), 5)
        touched = [e for s in swaps for e in (s.promote, s.demote)]
        self.assertEqual(len(touched), len(set(touched)))

    def test_pairs_keep_per_tier_counts_and_converge_to_strict_order(self):
        rng = random.Random(3)
        n = 96
        ids = list(range(n))
        rng.shuffle(ids)
        row = _layout(ids[:10], ids[10:30], ids[30:48], ids[48:])
        counts0 = [row.count(t) for t in range(4)]
        heat = {e: float(rng.randint(1, 500)) for e in range(n)}
        hyst, gain = 0.2, 3.0
        for _ in range(200):
            swaps = plan_tiered_swaps(
                heat, row, hysteresis=hyst, min_gain=gain, max_swaps=4
            )
            if not swaps:
                break
            row = _apply(row, swaps)
        else:
            self.fail("planner did not converge")
        self.assertEqual([row.count(t) for t in range(4)], counts0)
        by_class = {}
        for e, t in enumerate(row):
            by_class.setdefault(DEFAULT_TIER_CLASS[t], []).append(heat[e])
        for u in range(3):
            for l in range(u + 1, 3):
                mn, mx = min(by_class[u]), max(by_class[l])
                self.assertTrue(
                    mx <= mn * (1 + hyst) or mx - mn < gain,
                    f"class {u} min {mn} vs class {l} max {mx}",
                )

    def test_potential_strictly_increases(self):
        rng = random.Random(11)
        n = 60
        ids = list(range(n))
        rng.shuffle(ids)
        row = _layout(ids[:6], ids[6:20], ids[20:34], ids[34:])
        heat = {e: float(rng.randint(1, 300)) for e in range(n)}
        value = {TIER_HOST: 2, TIER_PEER1: 1, TIER_PEER2: 1, TIER_CPU: 0}

        def pot(r):
            return sum(heat[e] * value[t] for e, t in enumerate(r))

        for _ in range(50):
            swaps = plan_tiered_swaps(heat, row, hysteresis=0.1, min_gain=1, max_swaps=3)
            if not swaps:
                break
            new = _apply(row, swaps)
            self.assertGreater(pot(new), pot(row))
            row = new

    def test_two_tier_degenerate_matches_plan_heat_swaps(self):
        # With only host-class and cpu-class members the tiered planner must
        # propose the same pairs as the original planner (resident = host).
        rng = random.Random(5)
        n = 40
        ids = list(range(n))
        rng.shuffle(ids)
        host, cpu = ids[:10], ids[10:]
        row = _layout(host, [], [], cpu)
        heat = {e: float(rng.randint(0, 200)) for e in range(n)}
        kw = dict(hysteresis=0.25, min_gain=8.0, max_swaps=4)
        old = plan_heat_swaps(heat, host, **kw)
        new = plan_tiered_swaps(heat, row, **kw)
        self.assertEqual(old, [(s.promote, s.demote) for s in new])

    def test_deterministic(self):
        row = _layout([0, 1], [2, 3], [4, 5], [6, 7])
        heat = {e: 10.0 * (e % 3 + 1) for e in range(8)}
        a = plan_tiered_swaps(heat, row, hysteresis=0.0, min_gain=0)
        b = plan_tiered_swaps(dict(reversed(list(heat.items()))), row, hysteresis=0.0, min_gain=0)
        self.assertEqual(a, b)

    def test_window_plan_tiered_and_observe_counts(self):
        w = HeatWindow(
            HeatMigrationConfig(
                enabled=True, period_forwards=1, min_observations=1,
                hysteresis=0.1, min_gain=1.0, max_swaps=2,
            )
        )
        row = _layout([0], [1], [2], [3])
        w.observe_counts({0: 5, 1: 5, 2: 5, 3: 400}, resident_ids=frozenset({0, 1, 2}))
        self.assertTrue(w.due())
        self.assertEqual(w.stats.window_miss_activations, 400)
        swaps = w.plan_tiered(row)
        self.assertEqual(swaps[0].promote, 3)

    def test_budget_does_not_block_tiered_plan(self):
        w = HeatWindow(
            HeatMigrationConfig(
                enabled=True, period_forwards=1, min_observations=1,
                hysteresis=0.1, min_gain=1.0, miss_budget=0.5,
            )
        )
        row = _layout([0], [1], [], [2])
        w.observe_counts({0: 10, 1: 100, 2: 1}, resident_ids=frozenset({0, 1}))
        self.assertTrue(w.budget_holds())  # miss rate tiny, budget holds
        self.assertEqual(w.plan([0, 1]), [])
        self.assertEqual(len(w.plan_tiered(row)), 1)  # host<-peer still planned


if __name__ == "__main__":
    unittest.main()
