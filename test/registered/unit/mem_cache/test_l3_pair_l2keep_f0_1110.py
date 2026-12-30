"""EVICT-SPILL 1110 F0 (boot 7xc3c): the L3 evictor keeps the QSA index file of a KV page that is
COMPLETE in L2 while the index page itself is not -- else the KV page loses its index in BOTH tiers and the pair rule can never write it.

METAL: (QSA arena full, the S109d clock freed every L3-secured index page) ``L3-EVICT-FILE comp=qsa_indexer why=cap_bg`` took 140-300
index files per 10 min (age 1469 s) whose KV pages were still waiting in L2 (the write-behind writes the index BEFORE the KV page, so the
index is the older file); ``held_distinct`` 0 (03:30) -> 5921 (03:55) -> 9144 (04:13), the write-behind livelock and prep_ms 14-32 s followed.

Two routes, both pinned: A) the index file is the LRU victim (its KV page is not on disk yet); B) the index file is the sidecar of a KV file
this very step unlinks (``_unlink_pair_sidecars_locked``) while that KV page is still in L2. The L2 side is the injected resolver
(``LRUFileEvictor._pair_l2_live``: ``stems -> [COMPLETE in an L2 arena]``, C header reads, no I/O).

MUTANT (the old rule: ``_kv_twin_on_disk_locked`` only): every route-A / route-B test goes red.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os
import tempfile
import time
import unittest
from unittest import mock

from flliper.srt import feature_effect as _fe
from flliper.srt.mem_cache.storage.file.lru_file_evictor import LRUFileEvictor

from test_l3_sidecar_pair_evict_0930 import KV_BYTES, QSA_BYTES, _evict_bytes, _ev, _exists, _kv, _qsa, _write


class _L2:
    """The L2 side: which stems are COMPLETE in an arena (a plain set), and how often the evictor asked."""

    def __init__(self, live=()):
        self.live = set(live)
        self.calls = 0

    def __call__(self, stems):
        self.calls += 1
        return [s in self.live for s in stems]


class TestF0QsaTwinStaysWhileKvLivesInL2(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.d = self._td.name
        self.t0 = time.time() - 10_000

    def tearDown(self):
        self._td.cleanup()

    def _store_a(self):
        """Route A: index page 5 is the OLDEST file, its KV page is NOT on disk (only in L2); an orphan index page 9 and a real pair 1."""
        _write(self.d, _qsa(5), QSA_BYTES, self.t0)
        _write(self.d, _qsa(9), QSA_BYTES, self.t0 + 5)
        _write(self.d, _kv(1), KV_BYTES, self.t0 + 10)
        _write(self.d, _qsa(1), QSA_BYTES, self.t0 + 11)

    def test_route_a_index_of_a_kv_page_that_lives_in_l2_is_not_the_victim(self):
        self._store_a()
        ev = _ev(self.d)
        ev._pair_l2_live = _L2(live={_kv(5)})              # KV 5 COMPLETE in L2, its index page (qsa 5) is not
        _evict_bytes(ev, 1)
        self.assertTrue(_exists(self.d, _qsa(5)), "F0: the index file of a KV page that waits in L2 was evicted (the page becomes unpairable)")
        self.assertFalse(_exists(self.d, _qsa(9)), "an orphan index page (its KV page nowhere) is a plain victim, as before")
        self.assertGreaterEqual(ev._pair_l2_deferred, 1)
        self.assertEqual(ev._pair_l2_kept_bytes, QSA_BYTES * ev._pair_l2_deferred)

    def test_route_a_the_kv_page_is_gone_from_l2_the_index_is_a_plain_victim(self):
        self._store_a()
        ev = _ev(self.d)
        ev._pair_l2_live = _L2(live=set())                 # KV 5 is nowhere
        _evict_bytes(ev, 1)
        self.assertFalse(_exists(self.d, _qsa(5)))
        self.assertEqual(ev._pair_l2_deferred, 0)

    def test_route_a_the_index_page_itself_still_in_l2_is_a_plain_victim(self):
        """The write-behind copies the index from L2 again (S109-A5): no twin is lost, nothing to keep."""
        self._store_a()
        ev = _ev(self.d)
        ev._pair_l2_live = _L2(live={_kv(5), _qsa(5)})
        _evict_bytes(ev, 1)
        self.assertFalse(_exists(self.d, _qsa(5)))
        self.assertEqual(ev._pair_l2_deferred, 0)

    def test_route_a_no_resolver_or_a_failing_one_is_the_old_rule(self):
        for resolver in (None, mock.Mock(side_effect=RuntimeError("unreadable header"))):
            with self.subTest(resolver=resolver):
                d = tempfile.mkdtemp(dir=self.d)
                _write(d, _qsa(5), QSA_BYTES, self.t0)
                _write(d, _kv(1), KV_BYTES, self.t0 + 10)
                ev = _ev(d)
                ev._pair_l2_live = resolver
                _evict_bytes(ev, 1)
                self.assertFalse(_exists(d, _qsa(5)), "no answer = no protection (the rule before F0)")

    def test_route_b_the_sidecar_of_an_evicted_kv_file_stays_while_that_kv_page_lives_in_l2(self):
        """Route B: KV file 7 is the oldest victim (its page is still COMPLETE in L2, S109-A5 will copy it back); its index page is
        unlinked WITH it today -- and the page is then unpairable."""
        _write(self.d, _kv(7), KV_BYTES, self.t0)
        _write(self.d, _qsa(7), QSA_BYTES, self.t0 + 1)
        _write(self.d, _kv(1), KV_BYTES, self.t0 + 10)
        _write(self.d, _qsa(1), QSA_BYTES, self.t0 + 11)
        ev = _ev(self.d)
        ev._pair_l2_live = _L2(live={_kv(7)})
        _evict_bytes(ev, 1)
        self.assertFalse(_exists(self.d, _kv(7)), "the KV file is the victim")
        self.assertTrue(_exists(self.d, _qsa(7)), "F0 route B: its index file went with it while the KV page waits in L2")
        self.assertGreaterEqual(ev._pair_l2_deferred, 1)
        self.assertEqual(ev._pair_with_kv, 0)

    def test_route_b_a_kv_page_that_is_gone_from_l2_takes_its_index_with_it_as_before(self):
        _write(self.d, _kv(7), KV_BYTES, self.t0)
        _write(self.d, _qsa(7), QSA_BYTES, self.t0 + 1)
        _write(self.d, _kv(1), KV_BYTES, self.t0 + 10)
        _write(self.d, _qsa(1), QSA_BYTES, self.t0 + 11)
        ev = _ev(self.d)
        ev._pair_l2_live = _L2(live=set())
        _evict_bytes(ev, 1)
        self.assertFalse(_exists(self.d, _kv(7)))
        self.assertFalse(_exists(self.d, _qsa(7)))
        self.assertEqual(ev._pair_with_kv, 1)

    def test_a_run_over_a_store_of_kept_files_ends_and_frees_the_rest(self):
        """The kept files never starve the run: 40 kept index files, 5 real pairs behind them -- the run still frees the pairs."""
        for i in range(100, 140):
            _write(self.d, _qsa(i), QSA_BYTES, self.t0 + i)
        for i in range(1, 6):
            _write(self.d, _kv(i), KV_BYTES, self.t0 + 1000 + 10 * i)
            _write(self.d, _qsa(i), QSA_BYTES, self.t0 + 1000 + 10 * i + 1)
        ev = _ev(self.d)
        ev._pair_l2_live = _L2(live={_kv(i) for i in range(100, 140)})
        freed = _evict_bytes(ev, 3 * (KV_BYTES + QSA_BYTES))
        self.assertGreaterEqual(freed, 3 * (KV_BYTES + QSA_BYTES))
        self.assertTrue(all(_exists(self.d, _qsa(i)) for i in range(100, 140)))
        self.assertGreaterEqual(ev._pair_l2_deferred, 40)

    @mock.patch.dict(os.environ, {"FLLIPER_FEATURE_EFFECT_WINDOW_S": "100000"})   # no window close between the booking and the reading
    def test_feature_effect_line_books_what_was_kept(self):
        self._store_a()
        ev = _ev(self.d)
        ev._pair_l2_live = _L2(live={_kv(5)})
        before = float((_fe._FEATURES.get("l3pair-l2keep").counters.get("kept", 0)) if "l3pair-l2keep" in _fe._FEATURES else 0)
        _evict_bytes(ev, 1)
        f = _fe._FEATURES.get("l3pair-l2keep")
        self.assertIsNotNone(f, "FEATURE-EFFECT l3pair-l2keep is registered by the evictor's first run")
        self.assertGreaterEqual(f.counters.get("kept", 0), before + 1)
        self.assertGreaterEqual(f.counters.get("kept_bytes", 0), QSA_BYTES)
        v, why, extra = f.verdict_fn(f, 60.0)
        self.assertIn("kept=", extra)

    def test_pair_report_line_names_the_new_counter(self):
        self._store_a()
        ev = _ev(self.d)
        ev._pair_l2_live = _L2(live={_kv(5)})
        _evict_bytes(ev, 1)
        with self.assertLogs("flliper.srt.mem_cache.storage.file.lru_file_evictor", level="INFO") as cm:
            ev._pair_report()
        self.assertTrue(any("pair_l2_deferred=" in m and "pair_l2_kept_mib=" in m for m in cm.output), cm.output)

    def test_mutant_the_old_rule_is_red(self):
        """The mutant of the order: the old predicate (the KV twin on disk, nothing about L2) -- route A and B go red."""
        self._store_a()
        ev = _ev(self.d)
        ev._pair_l2_live = _L2(live={_kv(5)})
        with mock.patch.object(LRUFileEvictor, "_pair_l2_keep_locked", lambda self, q, k: False):
            _evict_bytes(ev, 1)
        self.assertFalse(_exists(self.d, _qsa(5)), "mutant (old predicate): the index file IS evicted -- what the tests above forbid")


if __name__ == "__main__":
    unittest.main()
