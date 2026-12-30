"""formhp-int19-1026: the peers' block is split by BALANCED heat, not in sequence.

Live Form B (26.10.): peer1 carried 19.2 % of the expert traffic, peer2 6.9 % -- deal_placement handed the
hotter half of the peer block to peer1 and the colder half to peer2, and the host waits for the slower peer on
every layer. Pinned here (pure numpy, no device):

  * the host prefix and the peer block as a whole are unchanged (hottest prefix -> host, next block -> peers);
  * within the block the peers' heat is balanced per layer (Zipf heat: within a few percent of each other; the
    old sequential deal is shown to be > 1.5x apart on the same table);
  * any number of peers -- 1, 2, 3, 5 -- through ``balance_peer_block``; capacities exact; nothing assumes two
    cards (deal_placement with only host + peer1 works too);
  * uniform heat (the no-prior fallback) deals the block round-robin; the result is a pure function of
    (heat, capacity);
  * slot 0 of every peer arena is that peer's hottest member (the deal-order convention);
  * ``tier_heat_shares`` reports the split the placement promises.
"""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

from flliper.srt.formhp_placement import (
    TIER_CPU,
    TIER_HOST,
    TIER_PEER1,
    TIER_PEER2,
    PlacementError,
    balance_peer_block,
    deal_placement,
    tier_heat_shares,
)
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

E, L = 512, 48
CAP = {TIER_HOST: 127, TIER_PEER1: 142, TIER_PEER2: 142, TIER_CPU: 101}


def zipf_heat(seed: int = 3) -> np.ndarray:
    """Per-layer heavy-tailed counts with the hot experts at random ids (as a live heat dump looks)."""
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, E + 1) ** 1.1
    p /= p.sum()
    return np.stack([rng.permutation(rng.multinomial(200_000, p)) for _ in range(L)]).astype(np.float64)


class TestDealBalancesPeers(unittest.TestCase):
    def setUp(self):
        self.heat = zipf_heat()
        self.tables = deal_placement(self.heat, CAP, E, L, heat_source="zipf")

    def test_host_and_peer_block_unchanged(self):
        for layer in (0, 13, 47):
            order = np.argsort(-self.heat[layer], kind="stable")
            host = set(self.tables.experts_of(TIER_HOST, layer))
            peers = set(self.tables.experts_of(TIER_PEER1, layer)) | set(self.tables.experts_of(TIER_PEER2, layer))
            self.assertEqual(host, set(order[:127].tolist()))
            self.assertEqual(peers, set(order[127:127 + 284].tolist()))
            self.assertEqual(set(self.tables.experts_of(TIER_CPU, layer)), set(order[411:].tolist()))
        self.tables.validate()

    def test_peers_balanced_per_layer_and_old_deal_was_not(self):
        worst = 0.0
        for layer in range(L):
            h = self.heat[layer]
            h1 = h[self.tables.tier_of[layer] == TIER_PEER1].sum()
            h2 = h[self.tables.tier_of[layer] == TIER_PEER2].sum()
            worst = max(worst, abs(h1 - h2) / max(h1 + h2, 1.0))
        self.assertLess(worst, 0.02, f"peer heat differs by {100 * worst:.2f} % on some layer")
        shares = tier_heat_shares(self.tables, self.heat)
        self.assertAlmostEqual(shares[TIER_PEER1], shares[TIER_PEER2], delta=0.002)
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=9)
        # the old sequential deal on the same table: peer1 = order[127:269], peer2 = order[269:411]
        o = np.argsort(-self.heat, axis=1, kind="stable")
        old1 = sum(self.heat[l, o[l, 127:269]].sum() for l in range(L))
        old2 = sum(self.heat[l, o[l, 269:411]].sum() for l in range(L))
        self.assertGreater(old1 / old2, 1.5)

    def test_slot_zero_is_the_peers_hottest(self):
        for layer in (0, 21):
            h = self.heat[layer]
            for tier in (TIER_PEER1, TIER_PEER2):
                members = np.flatnonzero(self.tables.tier_of[layer] == tier)
                by_slot = members[np.argsort(self.tables.slot_of[layer, members])]
                self.assertTrue(np.all(np.diff(h[by_slot]) <= 0), "slot order must be descending heat")

    def test_uniform_heat_round_robin_and_deterministic(self):
        t = deal_placement(None, {TIER_HOST: 4, TIER_PEER1: 3, TIER_PEER2: 2}, 12, 2)
        self.assertEqual(t.experts_of(TIER_HOST, 0), [0, 1, 2, 3])
        self.assertEqual(t.experts_of(TIER_PEER1, 0), [4, 6, 8])
        self.assertEqual(t.experts_of(TIER_PEER2, 0), [5, 7])
        self.assertEqual(t.experts_of(TIER_CPU, 1), [9, 10, 11])
        again = deal_placement(self.heat, CAP, E, L)
        self.assertTrue(np.array_equal(again.tier_of, self.tables.tier_of))
        self.assertTrue(np.array_equal(again.slot_of, self.tables.slot_of))

    def test_single_peer(self):
        t = deal_placement(self.heat[:4], {TIER_HOST: 100, TIER_PEER1: 200}, E, 4)
        order = np.argsort(-self.heat[2], kind="stable")
        self.assertEqual(set(t.experts_of(TIER_PEER1, 2)), set(order[100:300].tolist()))
        t.validate()


class TestBalancePeerBlockAnyPeerCount(unittest.TestCase):
    def _check(self, caps):
        rng = np.random.default_rng(len(caps))
        heat = np.sort(rng.pareto(1.5, size=sum(caps)))[::-1] * 100.0
        block = np.arange(sum(caps))  # already descending heat
        out = balance_peer_block(block, heat, [(10 + i, c) for i, c in enumerate(caps)])
        self.assertEqual([len(out[10 + i]) for i in range(len(caps))], list(caps))
        self.assertEqual(sorted(e for m in out.values() for e in m), block.tolist())
        loads = [heat[out[10 + i]].sum() for i in range(len(caps))]
        # greedy LPT under capacity: no peer is more than the block's hottest item above the lightest
        self.assertLessEqual(max(loads) - min(loads), heat[0] + 1e-9)
        return out

    def test_one_two_three_five_peers(self):
        for caps in ((40,), (30, 30), (20, 20, 20), (12, 12, 12, 12, 12)):
            with self.subTest(caps=caps):
                self._check(caps)

    def test_capacity_mismatch_refused(self):
        with self.assertRaises(PlacementError):
            balance_peer_block(np.arange(5), np.ones(5), [(1, 2), (2, 2)])

    def test_zero_capacity_peer_takes_nothing(self):
        out = balance_peer_block(np.arange(6), np.arange(6, 0, -1, dtype=float), [(1, 0), (2, 3), (3, 3)])
        self.assertEqual(out[1], [])
        self.assertEqual(len(out[2]) + len(out[3]), 6)


if __name__ == "__main__":
    unittest.main()
