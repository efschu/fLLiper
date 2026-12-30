# SPDX-License-Identifier: Apache-2.0
"""L3ANCHOR-1102 follow-up (review 50b): the resume anchor a QUEUED request's L3 prefetch claimed is hard-pinned from the
claim until the prefetch ends / aborts / the request finishes.

Without it the anchor of a request that has not started prefill was only soft-protected (a leaf): a full store's
leaf pass could delete it mid-read -- not wrong (the read path stat-verifies: a clean miss and a recompute) but expensive
for exactly the agent turns that should come back from L3.

Hermetic, CPU only: the real ``HybridCacheController._storage_hit_query`` against a real ``HiCacheFile`` (stand-in ``self``,
as ``test_zero_answer_partition_1035c``), the real ``LRUFileEvictor``.
"""
from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import test_l3_anchor_policy_1102 as pol  # noqa: E402
import test_zero_answer_partition_1035c as zap  # noqa: E402
from flliper.srt.mem_cache import l3_anchor_policy as ap  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as urc  # noqa: E402
from flliper.srt.mem_cache.hicache_storage import PoolName, PoolTransferResult  # noqa: E402
from flliper.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController  # noqa: E402

KEYS = zap.KEYS


def _drive(store, rid, transfers, keys=KEYS):
    me = SimpleNamespace(get_hash_str=lambda *a, **k: list(keys), storage_backend=store, page_size=1,
                         extra_host_mem_release_entries=None, _draft_presence_transfer=lambda: None)
    op = SimpleNamespace(is_terminated=lambda: False, request_id=rid, token_ids=[1, 2, 3], last_hash=None,
                         prefix_keys=None, pool_transfers=transfers, pool_storage_result=PoolTransferResult.empty())
    return HybridCacheController._storage_hit_query(me, op)


class TestPrefetchPin(pol._Base):
    def test_the_claim_pins_the_anchor_it_claimed_and_the_end_or_abort_releases_it(self):
        with tempfile.TemporaryDirectory() as sd:
            store = zap._store(sd)
            for k in KEYS:
                zap._write(store, k)
                zap._write(store, k, component=PoolName.MAMBA)
            hashes, toks = _drive(store, "rid-q", [zap._mamba_transfer(KEYS)])
            self.assertEqual(list(hashes), KEYS)
            self.assertTrue(ap.BOOK.hard_protected(KEYS[-1]), "the claimed resume anchor is not pinned")
            self.assertFalse(ap.BOOK.hard_protected(KEYS[0]))
            urc.UnifiedRadixCache._l3anchor_prefetch_end("rid-q")          # release_aborted_request / the read's end
            self.assertFalse(ap.BOOK.hard_protected(KEYS[-1]))

    def test_no_anchor_in_the_claim_pins_nothing(self):
        with tempfile.TemporaryDirectory() as sd:
            store = zap._store(sd)
            for k in KEYS:
                zap._write(store, k)                                        # KV pages only: the claim is capped to 0
            _drive(store, "rid-n", [zap._mamba_transfer(KEYS)])
            self.assertEqual(ap.BOOK._live, {})

    def test_a_finished_request_releases_its_prefetch_pin_too(self):
        ap.BOOK.pin_prefetch("rid-f", "aa03")
        urc.UnifiedRadixCache._l3anchor_release(SimpleNamespace(__dict__={}), SimpleNamespace(rid="rid-f"))
        self.assertFalse(ap.BOOK.hard_protected("aa03"))

    def test_the_prefetch_pin_is_separate_from_the_requests_own_pin(self):
        ap.BOOK.pin_live("rid-x", "own")
        ap.BOOK.pin_prefetch("rid-x", "claimed")
        self.assertTrue(ap.BOOK.hard_protected("own") and ap.BOOK.hard_protected("claimed"))
        ap.BOOK.release_prefetch("rid-x")
        self.assertTrue(ap.BOOK.hard_protected("own") and not ap.BOOK.hard_protected("claimed"))

    def test_queued_request_with_a_running_prefetch_and_a_full_store_keeps_its_resume_anchor(self):
        """The 50b test: the store is full of leaves, the OLDEST is the queued request's resume anchor (claimed by its
        running L3 prefetch). A new anchor is admitted; the oldest UNPINNED leaf goes, the claimed one stays. After the
        abort the pin is gone and the same pressure takes it."""
        sfx = pol.SFX
        stems = ["aa03.mamba" + sfx] + ["bb%02d.mamba%s" % (i, sfx) for i in range(4)]    # the claimed one is the oldest
        for i, st in enumerate(stems):
            pol._write(self.d, st, pol.ANCHOR_BYTES, self.t0 + i)
        ev = pol._ev(self.d, max_size=5 * pol.ANCHOR_BYTES + 4096)
        ev._anchor_book = ap.BOOK
        for i, st in enumerate(stems):
            ap.BOOK.note(ap.key_of_stem(st), 20000 + i, None, now=1e9)
            ap.BOOK.bind_stem(ap.key_of_stem(st), st)
        with tempfile.TemporaryDirectory() as sd:                                      # the prefetch's claim, for real
            store = zap._store(sd)
            for k in KEYS:
                zap._write(store, k)
                zap._write(store, k, component=PoolName.MAMBA)
            _drive(store, "rid-queued", [zap._mamba_transfer(KEYS)])
        self.assertTrue(ap.BOOK.hard_protected("aa03"))
        new = "cc00.mamba" + sfx
        self.assertTrue(ev.reserve(new, pol.ANCHOR_BYTES), "the write was refused")
        pol._write(self.d, new, pol.ANCHOR_BYTES, 2e9)
        ev.commit(new)
        self.assertTrue(pol._exists(self.d, stems[0]), "the queued request's claimed resume anchor was evicted mid-prefetch")
        self.assertFalse(pol._exists(self.d, stems[1]), "the oldest unpinned leaf did not go")
        # the prefetch is aborted: the pin goes, the same pressure now takes it like any leaf (the skip re-pinned it at
        # the MRU end, so it goes after the older ones)
        urc.UnifiedRadixCache._l3anchor_prefetch_end("rid-queued")
        pol._evict_bytes(ev, 10 ** 9)
        self.assertFalse(pol._exists(self.d, stems[0]), "the released anchor was still protected")

    # ------------------------------------------------------------------------------------ review 54 (1): thread safety
    def test_every_access_of_the_live_map_holds_the_books_lock(self):
        """RED before: pin_live / release_live / clear_live / pin_prefetch / release_prefetch and both readers
        (``hard_protected``, ``pick_surplus``) touched ``_live`` without the lock."""
        taken = []

        class _Rec:
            def __init__(self, inner):
                self.inner = inner

            def __enter__(self):
                taken.append(1)
                return self.inner.__enter__()

            def __exit__(self, *a):
                return self.inner.__exit__(*a)

        bk = ap.AnchorBook()
        bk._lock = _Rec(bk._lock)
        calls = [lambda: bk.pin_live("r", "k"), lambda: bk.release_live("r"), lambda: bk.clear_live(),
                 lambda: bk.pin_prefetch("r", "k"), lambda: bk.release_prefetch("r"), lambda: bk.hard_protected("k"),
                 lambda: bk.pick_surplus(lambda st: True), lambda: bk.release_stale_prefetch()]
        for i, c in enumerate(calls):
            n0 = len(taken)
            c()
            self.assertGreater(len(taken), n0, "call %d did not take the book's lock" % i)

    def test_two_threads_pin_release_against_evictor_reads_no_error_and_a_consistent_result(self):
        bk = ap.BOOK
        errors, stop = [], threading.Event()
        old = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)

        def writer(tag):
            try:
                for i in range(4000):
                    rid = "%s%d" % (tag, i % 7)
                    bk.pin_live(rid, "k%d" % (i % 5))
                    bk.pin_prefetch(rid, "p%d" % (i % 5), timeout_s=50.0)
                    bk.release_prefetch(rid)
                    bk.release_live(rid)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        def reader():
            try:
                while not stop.is_set():
                    for k in ("k0", "k3", "p2", "none"):
                        bk.hard_protected(k)
                    bk.pick_surplus(lambda st: True)
                    bk.stats()
                    bk.release_stale_prefetch()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        ts = [threading.Thread(target=writer, args=(t,)) for t in "ab"] + [threading.Thread(target=reader) for _ in range(2)]
        try:
            for t in ts:
                t.start()
            for t in ts[:2]:
                t.join(60)
            stop.set()
            for t in ts[2:]:
                t.join(60)
        finally:
            sys.setswitchinterval(old)
        self.assertEqual(errors, [])
        self.assertEqual(bk._live, {})                       # every writer released what it pinned
        self.assertEqual(bk._pf_t, {})

    # ------------------------------------------------------------------------------------ review 54 (2): the leak bound
    def test_a_pin_still_standing_at_the_requests_admission_is_released_counted_and_named(self):
        ap.BOOK.pin_prefetch("rid-leak", "aa03", 30.0)
        fake = SimpleNamespace(_prefetch_span_pins={}, _unpin_prefetched_span=lambda rid: None, _pdflip_dormant_done={},
                               prefetch_loaded_tokens_by_reqid={"rid-leak": 0})
        with self.assertLogs("flliper.srt.mem_cache.l3_anchor_policy", level=logging.INFO) as cm:
            urc.UnifiedRadixCache.pop_prefetch_loaded_tokens(fake, "rid-leak")
        self.assertFalse(ap.BOOK.hard_protected("aa03"))
        self.assertEqual(ap.BOOK.stale_released, 1)
        self.assertTrue(any("stale_release n=1 rid=rid-leak why=admission" in m for m in cm.output), cm.output)

    def test_a_normal_end_is_not_a_stale_release(self):
        ap.BOOK.pin_prefetch("rid-ok", "aa03", 30.0)
        urc.UnifiedRadixCache._l3anchor_prefetch_end("rid-ok")                    # check_prefetch_progress's end
        fake = SimpleNamespace(_prefetch_span_pins={}, _unpin_prefetched_span=lambda rid: None, _pdflip_dormant_done={},
                               prefetch_loaded_tokens_by_reqid={})
        urc.UnifiedRadixCache.pop_prefetch_loaded_tokens(fake, "rid-ok")           # the admission after it: nothing left
        self.assertEqual(ap.BOOK.stale_released, 0)

    def test_a_pin_past_the_prefetch_timeout_is_released_counted_and_named(self):
        bk = ap.BOOK
        bk.pin_prefetch("rid-t", "aa03", timeout_s=2.0, now=100.0)
        self.assertEqual(bk.release_stale_prefetch(now=101.0), 0)
        self.assertTrue(bk.hard_protected("aa03"))
        with self.assertLogs("flliper.srt.mem_cache.l3_anchor_policy", level=logging.INFO) as cm:
            self.assertEqual(bk.release_stale_prefetch(now=103.0), 1)
        self.assertFalse(bk.hard_protected("aa03"))
        self.assertEqual(bk.stale_released, 1)
        self.assertTrue(any("stale_release n=1 (+1) why=timeout rids=['rid-t']" in m for m in cm.output), cm.output)

    def test_the_evictors_pass_sweeps_stale_prefetch_pins(self):
        pol._write(self.d, "dd00.mamba" + pol.SFX, pol.ANCHOR_BYTES, self.t0)
        ev = pol._ev(self.d)
        ev._anchor_book = ap.BOOK
        ap.BOOK.pin_prefetch("rid-s", "zz99", timeout_s=0.0, now=time.time() - 10.0)
        with ev._lock:
            ev._anchor_pruned_at = 0.0
            ev._evict_while(lambda r: r < 1)
        self.assertFalse(ap.BOOK.hard_protected("zz99"))
        self.assertEqual(ap.BOOK.stale_released, 1)

    def test_the_timeout_is_the_prefetch_timeout_policy_not_a_new_number(self):
        self.assertAlmostEqual(ap.prefetch_timeout_s(16 * 1024), 18.0)            # PrefetchTimeoutConfig: 2 s + 1 s/KiToken
        self.assertAlmostEqual(ap.prefetch_timeout_s(10 ** 7), 60.0)              # ... capped at its max
        ap.note_prefetch_claim("rid-c", ["h1", "h2"], 2, 2, page_size=64)
        self.assertAlmostEqual(ap.BOOK._pf_t["pf:rid-c"][1], 2.0 + 128 / 1024.0)

    def test_the_sites_are_wired(self):
        import inspect

        self.assertIn("_l3anchor_prefetch_end(req_id)", inspect.getsource(urc.UnifiedRadixCache.check_prefetch_progress))
        self.assertIn("_l3anchor_prefetch_end(rid)", inspect.getsource(urc.UnifiedRadixCache.release_aborted_request))
        self.assertIn("release_prefetch", inspect.getsource(urc.UnifiedRadixCache._l3anchor_release))
        self.assertIn("note_prefetch_claim", inspect.getsource(HybridCacheController._storage_hit_query))
        self.assertIn("_l3anchor_prefetch_end(req_id, stale=True)", inspect.getsource(urc.UnifiedRadixCache.pop_prefetch_loaded_tokens))


if __name__ == "__main__":
    unittest.main()
