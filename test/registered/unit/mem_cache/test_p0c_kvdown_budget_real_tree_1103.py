"""P0C-PUBLISH-BUDGET against the REAL tree (UnifiedRadixCache.publish_unbacked_sweep), not a double.

The fake sweeps in ``formhp/test_p0c_kvdown_publish_budget_1103.py`` are only as good as their model of the real sweep. This file pins the three facts the
budget stands on, on the real one:

  * the sweep asks ``clock.expired()`` before every node and ends with ``stopped=budget`` (the interface of xsn342's ``SweepClock``);
  * ``walked`` is the number of ``first`` nodes it reached, so the first unreached node (the next pass's start) is known;
  * passes of such a budget back every chain of the tree, root first, and nothing is lost on the way (every node is backed once, exactly once).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import unittest
from unittest import mock

from flliper.srt import formhp_kv_down as kd
from flliper.srt.environ import envs
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from flliper.test.test_utils import CustomTestCase

import test_sweep_full_arena_skip_1007 as S


class _Tick:
    """A pass clock that moves one (fake) second per reading."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


def _world():
    cache = S._tree()
    nodes = [n for n in cache._collect_all_nodes() if n is not cache.root_node]
    pool = S._DirectPool(room={n.hash_value[0] for n in nodes})
    chains = S._chains(cache)
    return cache, pool, chains, [c[-1] for c in chains]


def _publish(cache, pool, leaves, budget_ms, clock):
    with envs.FLLIPER_PDFLIP_ENABLE_SWEEP_FULL_ARENA_SKIP.override(True), \
            mock.patch.object(UnifiedRadixCache, "_pdflip_direct_pool", lambda self: pool), \
            mock.patch.object(UnifiedRadixCache, "_mamba_write_through_pin_admissible",
                              lambda self, node, write_back=False: True):
        return kd._publish_chains(cache, leaves, 256, budget_ms=budget_ms, res=kd.DownResult(), clock=clock)


class TestTheBudgetOnTheRealSweep(CustomTestCase):
    def setUp(self):
        kd._reset_publish_state_for_tests()

    def test_the_real_sweep_stops_at_the_budget_and_walked_names_the_cursor(self):
        cache, pool, chains, leaves = _world()
        res = kd.DownResult()
        # 1 fake second per reading, budget 3.5 s: t0=0, t_pub=1, expired() reads 2 (no), 3 (no), 4 (yes) -> two nodes are reached
        with envs.FLLIPER_PDFLIP_ENABLE_SWEEP_FULL_ARENA_SKIP.override(True), \
                mock.patch.object(UnifiedRadixCache, "_pdflip_direct_pool", lambda self: pool), \
                mock.patch.object(UnifiedRadixCache, "_mamba_write_through_pin_admissible",
                                  lambda self, node, write_back=False: True):
            issued, why = kd._publish_chains(cache, leaves, 256, budget_ms=3500.0, res=res, clock=_Tick())
        self.assertTrue(res.publish_cut)
        self.assertEqual((res.publish_nodes, res.publish_walked, res.publish_deferred), (2 * S.CHAIN, 2, 2 * S.CHAIN - 2))
        self.assertIn("stopped=budget", why)
        self.assertEqual(issued, 2)
        self.assertEqual([n.backuped for n in chains[0]], [True, True, False], "root first: the head and the mid, the tail waits")
        self.assertTrue(all(not n.backuped for n in chains[1]))
        self.assertEqual(kd._PUB["above"]["cursor"], id(leaves[1]),
                         "the cut fell inside the chain this pass began with: the next pass starts at the next chain (review P1), not at the same prefix again")

    def test_passes_of_such_a_budget_back_every_chain_once(self):
        cache, pool, chains, leaves = _world()
        total = 0
        for _ in range(6):
            live = [lf for lf in leaves if not lf.backuped]
            if not live:
                break
            issued, _why = _publish(cache, pool, live, 3500.0, _Tick())
            total += issued
        self.assertTrue(all(n.backuped for c in chains for n in c), "every node backed")
        self.assertEqual(total, 2 * S.CHAIN, "each node issued exactly once: no node twice, none lost")
        self.assertEqual(sorted(pool.claims), sorted(set(pool.claims)), "no claim made twice")

    def test_without_a_budget_the_sweep_is_the_unbounded_one_of_before(self):
        cache, pool, chains, leaves = _world()
        res = kd.DownResult()
        with envs.FLLIPER_PDFLIP_ENABLE_SWEEP_FULL_ARENA_SKIP.override(True), \
                mock.patch.object(UnifiedRadixCache, "_pdflip_direct_pool", lambda self: pool), \
                mock.patch.object(UnifiedRadixCache, "_mamba_write_through_pin_admissible",
                                  lambda self, node, write_back=False: True):
            issued, _why = kd._publish_chains(cache, leaves, 256, budget_ms=None, res=res, clock=_Tick())
        self.assertEqual(issued, 2 * S.CHAIN)
        self.assertFalse(res.publish_cut)
        self.assertIsNone(kd._PUB["above"]["cursor"])


if __name__ == "__main__":
    unittest.main()
