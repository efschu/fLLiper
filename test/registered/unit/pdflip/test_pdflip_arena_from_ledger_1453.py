# SPDX-License-Identifier: Apache-2.0
"""The L2 KV arena is sized from the host ledger's headroom.

The rule 2026-09-16.  The arena is the
largest host term; when the priced run peak sits above the guard the arena
gives that excess back (rounded up to 0.25 GiB, never below 8 GiB = one 262k
request) and the ledger prices once more -- boot weg2xsn207 ran 93.15 GiB
against a guard of 93.00 only under a named deviation.

Hermetic: the pure sizing function and source pins for the re-price wiring.
"""
import inspect
import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import launcher
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class Sizing(CustomTestCase):
    def test_over_the_guard_gives_the_excess_back_rounded_up(self):
        new, why = launcher.arena_from_ledger(22.0, 93.15, 93.0)
        self.assertEqual(new, 21.75)          # 0.15 over -> 0.25 back
        self.assertIn("re-pricing", why)
        self.assertIn("KV slots", why)
        new, _ = launcher.arena_from_ledger(22.0, 95.4, 93.0)
        self.assertEqual(new, 19.5)           # 2.4 over -> 2.5 back

    def test_under_the_guard_stays(self):
        new, why = launcher.arena_from_ledger(22.0, 92.0, 93.0)
        self.assertIsNone(new)
        self.assertIn("headroom 1.00", why)

    def test_floor_and_missing_inputs(self):
        new, why = launcher.arena_from_ledger(8.0, 99.0, 93.0)
        self.assertIsNone(new)
        self.assertIn("floor", why)
        new, _ = launcher.arena_from_ledger(9.0, 99.0, 93.0)
        self.assertEqual(new, 8.0)            # never below the floor
        self.assertIsNone(launcher.arena_from_ledger(22.0, None, 93.0)[0])
        self.assertIsNone(launcher.arena_from_ledger(22.0, 99.0, None)[0])
        self.assertIsNone(launcher.arena_from_ledger(22.0, 99.0, 93.0, enabled=False)[0])
        self.assertEqual(launcher.ARENA_FROM_LEDGER_FLOOR_GIB, 8.0)


class OneSession(CustomTestCase):
    """The arena holds one whole session of group D, counted with the share of it that the controller lends to a read. With the README's memory cap it was cut to 8 GiB = 262144 tokens, of which 235929 are lent, and the
    launcher ended both groups 26 minutes later: "the carrier is below D's session"."""

    TOKEN = 32768

    def test_the_share_is_the_controllers_own(self):
        from flliper.srt.managers.cache_controller import HICACHE_LOAD_POOL_USAGE_FRACTION, HiCacheController

        self.assertEqual(launcher.carrier_of_arena(262144), int(HICACHE_LOAD_POOL_USAGE_FRACTION * 262144))
        self.assertEqual(launcher.carrier_of_arena(262144), 235929)                                      # the two readings of the runs
        self.assertEqual(launcher.carrier_of_arena(385024), 346521)
        self.assertIn("HICACHE_LOAD_POOL_USAGE_FRACTION", inspect.getsource(HiCacheController.prefetch_capacity_fraction.fget))

    def test_the_floor_is_the_smallest_quarter_that_holds_the_session(self):
        from flliper.srt.mem_cache.pool_host.arena_pool import arena_slots_for

        for session, token, page in ((262144, 32768, 1), (262144, 32768, 64), (262144, 65536, 1), (524288, 32768, 1), (262144, 12288, 64), (40000, 32768, 64), (1048576, 12288, 64)):
            with self.subTest(session=session, token=token, page=page):
                gib = launcher.arena_floor_gib(session, token, page)
                lent = lambda g: launcher.carrier_of_arena(arena_slots_for(g, token * page) * page)  # noqa: E731
                self.assertGreaterEqual(lent(gib), session)
                if gib > 0.25:                                                                         # the ranks make no arena of fewer than 1024 pages
                    self.assertLess(lent(gib - 0.25), session)
        self.assertEqual(launcher.arena_floor_gib(262144, self.TOKEN), 9.0)

    def test_a_small_cap_gives_the_arena_back_down_to_one_session_and_no_further(self):
        new, _ = launcher.arena_from_ledger(22.0, 99.30, 74.53, floor_gib=launcher.arena_floor_gib(262144, self.TOKEN))      # the numbers of the run that was refused
        self.assertTrue(launcher.carrier_covers_d_session(launcher.carrier_of_arena(int(new * 2**30) // self.TOKEN), 262144)[0], new)

    def test_the_cap_does_not_say_that_the_memory_is_there(self):
        g = launcher.arena_guard_gib
        self.assertAlmostEqual(g(93.0, 80.0, 0.6, 1.47), 79.13)       # a cap of 104 GiB on a computer with 80 GiB free
        self.assertEqual(g(74.53, 105.0, 0.6, 1.47), 74.53)           # a cap of 76 GiB with 105 GiB free: the cap decides
        self.assertEqual(g(93.0, None, 0.6, 1.47), 93.0)
        self.assertIsNone(g(None, 80.0, 0.6, 1.47))
        self.assertEqual(g(93.0, 50.0, None, None), 50.0)


class Wiring(CustomTestCase):
    def test_what_ends_a_start_behind_the_loading_is_asked_in_front_of_it(self):
        src = inspect.getsource(launcher.main)
        early = src.index("carrier_covers_d_session(carrier_of_arena(")
        self.assertLess(src.index("= _price_host_ledger()", src.index("= _price_host_ledger()") + 1), early)             # on the arena as it was priced last
        self.assertLess(early, src.index("GroupSpec("))                                                                 # before any group exists, so in a dry run too
        self.assertLess(early, src.index("raise PdFlipLaunchRefused(", early))
        self.assertIn("floor_gib=arena_floor_gib(", src)
        self.assertIn("arena_guard_gib(", src)

    def test_main_prices_twice_when_the_arena_moves(self):
        src = inspect.getsource(launcher.main)
        self.assertIn("def _price_host_ledger():", src)
        # 29.09.: a third pricing after the map is written (cold_tier_shm post)
        self.assertEqual(src.count("= _price_host_ledger()"), 3)
        self.assertIn("arena_from_ledger(", src)
        self.assertIn('os.environ["FLLIPER_HICACHE_ARENA_GIB"] = f"{_arena_new:g}"', src)
        # the env the groups inherit is the same one the ledger term reads
        self.assertLess(src.index('os.environ["FLLIPER_HICACHE_ARENA_GIB"]'), src.index("= _price_host_ledger()", src.index("= _price_host_ledger()") + 1))


if __name__ == "__main__":
    unittest.main()
