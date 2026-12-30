# SPDX-License-Identifier: Apache-2.0
"""L3ANCHOR-1102: the L3 policy of the GDN mamba anchors (module ``flliper.srt.mem_cache.l3_anchor_policy`` and the
``LRUFileEvictor`` hooks): surplus anchors first, the deepest anchor of a running request never, a write never refused for an anchor, honest accounting.

THE METAL (02.11., strand 2/2b): ``/var/lib/flliper/l3/nf/l3-nextflash-...-42c1951087`` held 128 of 150 GB as 1110 mamba anchors
x ~115 MB (36 GDN layers x (3145728 + 61440) B); the evictor was a plain LRU (one anchor = ~1800 KV pages of cap).

Builds on b19991b4e / 7be79575c (stale index entries named / swept: restore stays state-aligned, no KV without its
anchor) and 65dcd0fc0 / 5872b572f (turn-end anchors are kept last in L2 -- unchanged; L3 is the next tier down).
Hermetic, CPU only: a temp store directory, the real ``LRUFileEvictor``.
"""
from __future__ import annotations

import logging
import os
import random
import tempfile
import time
import unittest
from unittest import mock

from flliper.srt.mem_cache import l3_anchor_policy as ap
from flliper.srt.mem_cache.storage.file.lru_file_evictor import LRUFileEvictor
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SFX = "_Qwen3.8-Flash-Next-ABLITERATED-NVFP4-dealignai_42c1951087"
KV_BYTES = 4096
ANCHOR_BYTES = 262144        # scaled-down anchor (the production blob is ~115 MB); the ratio KV : anchor is what matters
SP = 16384


def _h(i: int) -> str:
    return f"{i:064x}"


def _kv(i: int) -> str:
    return f"{_h(i)}{SFX}"


def _st(i: int) -> str:
    return f"{_h(i)}.mamba{SFX}"


def _write(d: str, stem: str, n: int, mtime: float) -> None:
    p = os.path.join(d, stem + ".bin")
    with open(p, "wb") as f:
        f.write(b"\x07" * n)
    os.utime(p, (mtime, mtime))


def _exists(d: str, stem: str) -> bool:
    return os.path.exists(os.path.join(d, stem + ".bin"))


def _ev(d: str, policy: str = "1", max_size: int = 10 ** 9) -> LRUFileEvictor:
    def _iter_existing():
        for name in os.listdir(d):
            if name.endswith(".bin"):
                yield name[:-4], os.stat(os.path.join(d, name))

    env = {"FLLIPER_PDFLIP_GROUP": "D", "FLLIPER_PDFLIP_STORE_JOURNAL": "0", ap.POLICY_ENV: policy,
           ap.SPACING_ENV: str(SP)}
    with mock.patch.dict(os.environ, env):
        return LRUFileEvictor(d, SFX, tp_rank=0, pp_rank=0, attn_cp_rank=0, writes_shared_keys=True,
                              scan_suffixes=(SFX,), extra_config={"max_size": str(max_size), "max_size_scope": "shared", "eviction_ratio": "1.0"},
                              writer_count=1, iter_existing=_iter_existing)


def _evict_bytes(ev: LRUFileEvictor, n_bytes: int) -> int:
    with ev._lock:
        return ev._evict_while(lambda r: r < n_bytes)


class _Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.d = self._td.name
        self.t0 = time.time() - 50_000
        ap.BOOK.__init__()    # the process-wide book, empty
        self._env = mock.patch.dict(os.environ, {ap.SPACING_ENV: str(SP), ap.POLICY_ENV: "1"})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        ap.BOOK.__init__()
        self._td.cleanup()


class TestGridAndCapacityArithmetic(unittest.TestCase):
    def test_grid_due(self):
        self.assertFalse(ap.grid_due(16383, 0, SP))
        self.assertTrue(ap.grid_due(16384, 0, SP))
        self.assertFalse(ap.grid_due(20000, 16384, SP))
        self.assertTrue(ap.grid_due(32768, 16384, SP))
        self.assertFalse(ap.grid_due(10 ** 6, 0, 0))          # spacing 0: never

    def test_thin_plan_keeps_the_leaf_and_never_opens_a_gap_over_spacing(self):
        rnd = random.Random(1102)
        for _ in range(300):
            depths = sorted(rnd.sample(range(1000, 400_000, 500), rnd.randint(1, 40)))
            keep = ap.thin_plan(depths, SP)
            self.assertEqual(keep[-1], depths[-1])                          # the deepest anchor is always kept
            self.assertTrue(set(keep) <= set(depths))
            full_gaps = max(b - a for a, b in zip([0] + depths, depths))
            gaps = [b - a for a, b in zip([0] + keep, keep)]
            self.assertLessEqual(max(gaps), max(SP, full_gaps))              # eviction never widens a gap beyond max(spacing, original)
            # exhausted: no further anchor is removable
            for i in range(len(keep) - 1):
                self.assertGreater(keep[i + 1] - (keep[i - 1] if i else 0), SP)

    def test_capacity_effect_of_the_275k_conversation(self):
        c = ap.capacity_effect(275_000, 3_700, SP, 150 * 10 ** 9)
        self.assertEqual(c["anchors_every_chunk"], 74)
        self.assertEqual(c["anchors_grid"], 17)
        self.assertAlmostEqual(c["bytes_every_chunk"] / 1e9, 8.55, places=1)     # Review 29: ~8.5 GB
        self.assertAlmostEqual(c["bytes_grid"] / 1e9, 1.96, places=1)
        self.assertEqual(c["conversations_every_chunk"], 17)
        self.assertEqual(c["conversations_grid"], 76)
        print("L3ANCHOR capacity 275k conversation: every-chunk %d anchors = %.2f GB -> %d conversations in 150 GB; "
              "16k grid %d anchors = %.2f GB -> %d conversations" % (
                  c["anchors_every_chunk"], c["bytes_every_chunk"] / 1e9, c["conversations_every_chunk"],
                  c["anchors_grid"], c["bytes_grid"] / 1e9, c["conversations_grid"]))


class TestAnchorBook(_Base):
    def _chain(self, depths, t=None):
        keys = [_h(1000 + i) for i in range(len(depths))]
        prev = None
        for k, d in zip(keys, depths):
            ap.BOOK.note(k, d, prev, now=t)
            prev = k
        return keys

    def test_lineage_leaf_fork_and_surplus(self):
        a, b, c = self._chain([4000, 8000, 30000])
        bk = ap.BOOK
        self.assertTrue(bk.is_leaf(c) and not bk.is_leaf(a))
        self.assertTrue(bk.is_surplus(a, SP))                  # gap 0 -> 8000 <= spacing: a is redundant (b is the neighbour)
        self.assertFalse(bk.is_surplus(b, SP))                 # removing b leaves 4000 -> 30000 = 26000 > spacing
        self.assertFalse(bk.is_surplus(c, SP))                 # a leaf is never surplus
        bk.note(_h(7), 9000, b)                                 # a second branch below b: b is a FORK
        self.assertFalse(bk.is_surplus(b, SP))
        self.assertTrue(bk.is_leaf(_h(7)))

    def test_forget_relinks_the_children(self):
        a, b, c = self._chain([4000, 20000, 30000])
        ap.BOOK.forget(b)
        self.assertNotIn(b, ap.BOOK)
        self.assertTrue(ap.BOOK.is_surplus(a, SP) is False)     # a -> c: 30000 > spacing, a stays
        self.assertFalse(ap.BOOK.is_leaf(a))                    # c hangs below a now
        self.assertTrue(ap.BOOK.is_leaf(c))

    def test_a_leaf_is_soft_protected_and_only_a_running_requests_anchor_is_hard_protected(self):
        a, b = self._chain([5000, 9000])
        bk = ap.BOOK
        self.assertFalse(bk.protected(a))                 # has a child: not the deepest of its path
        self.assertTrue(bk.protected(b))                  # the leaf: soft (orders the eviction)
        self.assertFalse(bk.hard_protected(b))
        bk.pin_live("rid-run", b)
        self.assertTrue(bk.hard_protected(b) and not bk.hard_protected(a))
        bk.pin_live("rid-run", a)                         # its deepest anchor changed: the pin moves with it
        self.assertTrue(bk.hard_protected(a) and not bk.hard_protected(b))
        bk.release_live("rid-run")
        self.assertFalse(bk.hard_protected(a))

    def test_journal_round_trip_drops_files_that_are_gone_and_survives_a_torn_line(self):
        a, b, c = self._chain([4000, 8000, 30000], t=500.0)
        ap.BOOK.attach_store(self.d, {a: "sa", b: "sb", c: "sc"})
        ap.BOOK.note(_h(9), 40000, c, now=501.0)
        ap.BOOK.forget(b)
        with open(os.path.join(self.d, ap.JOURNAL_NAME), "a") as f:
            f.write("N torn-line\n")
        fresh = ap.AnchorBook()
        got = fresh.attach_store(self.d, {a: "sa", c: "sc", _h(9): "s9"}, {a: 900.0, c: 910.0, _h(9): 920.0})
        self.assertEqual(sorted(fresh._recs), sorted([a, c, _h(9)]))
        self.assertEqual(fresh._recs[c].prev, a)                # b was forgotten: c hangs below a
        self.assertEqual(fresh._recs[_h(9)].prev, c)
        self.assertEqual(fresh._recs[a].t, 900.0)               # the file's mtime is the last touch
        self.assertEqual(fresh._recs[a].stem, "sa")
        self.assertGreaterEqual(got["journal_records"], 4)
        gone = ap.AnchorBook()
        gone.attach_store(self.d, {a: "sa"})                    # only a is still in the store
        self.assertEqual(list(gone._recs), [a])


class TestGhosts(_Base):
    def test_a_record_without_a_file_is_a_ghost_and_must_not_make_its_parent_look_superseded(self):
        a, c = _h(1), _h(2)
        ap.BOOK.note(a, 9000, None, now=100.0)
        ap.BOOK.note(c, 20000, a, now=100.0)               # the claim for c never landed (no stem bound)
        ap.BOOK.bind_stem(a, _st(1))
        self.assertFalse(ap.BOOK.protected(a, now=101.0))    # judged superseded by the ghost ...
        self.assertEqual(ap.BOOK.prune_unbound(max_age_s=3600.0, now=100.0 + 7200.0), 1)
        self.assertTrue(ap.BOOK.protected(a, now=101.0))     # ... leaf again (P0D Fix 2: protection is judged inside the grace; 'now' pinned to the note's time)
        self.assertNotIn(c, ap.BOOK)

    def test_an_aborted_claim_leaves_no_record_but_a_bound_one_stays(self):
        ap.BOOK.note(_h(1), 9000, None, now=1.0)
        ap.BOOK.note(_h(2), 9500, None, now=1.0)
        ap.BOOK.bind_stem(_h(2), _st(2))
        self.assertTrue(ap.BOOK.forget_if_unbound(_h(1)))
        self.assertFalse(ap.BOOK.forget_if_unbound(_h(2)))
        self.assertNotIn(_h(1), ap.BOOK)
        self.assertIn(_h(2), ap.BOOK)

    def test_the_wiring_of_the_chunk_anchor_through_the_real_pool_classes(self):
        import inspect

        from flliper.srt.mem_cache import memory_pool_host as mph
        from flliper.srt.mem_cache.pool_host import arena_mamba_pool as amp

        # an S108 op's MAMBA transfer reaches the funnel that carries the device finite check (state_finite.check_before_d2h)
        grp = inspect.getsource(mph.HostPoolGroup.backup_from_device_indices)
        self.assertIn("backup_from_device_indices", grp)
        self.assertIn("backup_from_device_all_layer", inspect.getsource(amp.ArenaMambaPoolHost.backup_from_device_indices))
        self.assertIn("check_before_d2h", inspect.getsource(amp.ArenaMambaPoolHost.backup_from_device_all_layer))
        self.assertIsNone(amp.ArenaMambaPoolHost._pending_mask)     # the dict claim path the test rig's mamba pool mimics


class TestEvictorPolicy(_Base):
    def _store(self):
        """One path of three anchors (4000 / 8000 / 30000 tokens deep; the 8000 one has a close neighbour below it) plus 40
        KV pages. Mtimes: the DEEPEST anchor is the oldest file of the store; every KV page is younger than every anchor
        except the first intermediate."""
        t0 = self.t0
        a, b, c = _h(1), _h(2), _h(3)
        _write(self.d, _st(3), ANCHOR_BYTES, t0)                 # the leaf: oldest file in the store
        _write(self.d, _st(1), ANCHOR_BYTES, t0 + 10)            # surplus intermediate (gap to its child <= spacing)
        _write(self.d, _st(2), ANCHOR_BYTES, t0 + 20)            # grid intermediate (removing it opens > spacing)
        for i in range(40):
            _write(self.d, _kv(100 + i), KV_BYTES, t0 + 100 + i)
        ev = _ev(self.d)
        ap.BOOK.note(a, 4000, None, now=time.time())
        ap.BOOK.note(b, 8000 + 0, a, now=time.time())            # a -> b gap: removing a leaves 0 -> 8000 <= SP: surplus
        ap.BOOK.note(c, 30000, b, now=time.time())
        for h, i in ((a, 1), (b, 2), (c, 3)):
            ap.BOOK.bind_stem(h, _st(i))
        return ev

    def test_surplus_goes_first_even_though_older_files_exist_and_the_live_leaf_is_never_the_victim(self):
        ev = self._store()
        ev._anchor_book = ap.BOOK
        # the LRU head is the deepest anchor (oldest file): base evicts it first. Policy: surplus anchor 1 first, the
        # leaf is skipped, then the KV pages in LRU order, then the grid intermediate; never the leaf.
        freed = _evict_bytes(ev, ANCHOR_BYTES)
        self.assertGreaterEqual(freed, ANCHOR_BYTES)
        self.assertFalse(_exists(self.d, _st(1)), "the surplus anchor was not taken first")
        self.assertTrue(_exists(self.d, _st(3)), "the deepest anchor of a live path was evicted")
        self.assertTrue(_exists(self.d, _st(2)))
        self.assertTrue(all(_exists(self.d, _kv(100 + i)) for i in range(40)), "KV pages went before a redundant anchor")
        self.assertEqual(ev._anchor_surplus, 1)

    def test_leaves_go_last_by_lru_under_cap_pressure_with_a_named_line(self):
        """Review 50 (d): protection only ORDERS the eviction. Everything else goes first, then the leaf; the
        eviction is never refused for an anchor."""
        ev = self._store()
        ev._anchor_book = ap.BOOK
        with self.assertLogs("flliper.srt.mem_cache.storage.file.lru_file_evictor", level=logging.WARNING) as cm:
            freed = _evict_bytes(ev, 10 ** 9)
        self.assertFalse(any(_exists(self.d, _st(i)) for i in (1, 2, 3)))
        self.assertFalse(any(_exists(self.d, _kv(100 + i)) for i in range(40)))
        self.assertGreater(freed, 3 * ANCHOR_BYTES)
        self.assertEqual(ev._anchor_leaf_evicted, 1)
        self.assertTrue(any("L3ANCHOR LEAF-EVICT n=1" in m and _st(3) in m for m in cm.output), cm.output)

    def test_a_running_requests_deepest_anchor_survives_everything(self):
        ev = self._store()
        ev._anchor_book = ap.BOOK
        ap.BOOK.pin_live("rid-run", _h(3))
        _evict_bytes(ev, 10 ** 9)
        self.assertTrue(_exists(self.d, _st(3)), "the deepest anchor of a running request was evicted")
        self.assertFalse(_exists(self.d, _st(1)) or _exists(self.d, _st(2)))
        self.assertFalse(any(_exists(self.d, _kv(100 + i)) for i in range(40)))
        self.assertGreaterEqual(ev._anchor_skips, 1)
        ap.BOOK.release_live("rid-run")                  # the request finished: a plain leaf, evictable
        _evict_bytes(ev, 10 ** 9)
        self.assertFalse(_exists(self.d, _st(3)))

    def test_pinned_anchor_is_not_taken_as_surplus_either(self):
        a, b, c = _h(1), _h(2), _h(3)
        for i in (1, 2, 3):
            _write(self.d, _st(i), ANCHOR_BYTES, self.t0 + i)
        ev = _ev(self.d)
        ap.BOOK.note(a, 4000, None, now=time.time())
        ap.BOOK.note(b, 8000, a, now=time.time())
        for h, i in ((a, 1), (b, 2)):
            ap.BOOK.bind_stem(h, _st(i))
        ap.BOOK.pin_live("rid-run", a)                   # a is surplus (child b within spacing) but a request's deepest
        self.assertIsNone(ap.BOOK.pick_surplus(lambda st: True))

    def test_anchors_the_book_does_not_know_are_plain_lru(self):
        _write(self.d, _st(50), ANCHOR_BYTES, self.t0)           # legacy anchor, no lineage
        _write(self.d, _kv(60), KV_BYTES, self.t0 + 5)
        ev = _ev(self.d)
        ev._anchor_book = ap.BOOK
        _evict_bytes(ev, 1)
        self.assertFalse(_exists(self.d, _st(50)))
        self.assertTrue(_exists(self.d, _kv(60)))

    def test_base_behaviour_with_the_policy_off_is_plain_lru(self):
        """The red side of the tests above: with ``FLLIPER_FORMHP_L3_ANCHOR_POLICY=0`` (== the evictor before this change)
        the LRU head -- the deepest, live anchor -- is the first victim."""
        t0 = self.t0
        _write(self.d, _st(3), ANCHOR_BYTES, t0)
        _write(self.d, _kv(100), KV_BYTES, t0 + 100)
        ev = _ev(self.d, policy="0")
        self.assertIsNone(ev._anchor_book)
        ap.BOOK.note(_h(3), 30000, None, now=time.time())
        _evict_bytes(ev, 1)
        self.assertFalse(_exists(self.d, _st(3)), "the base evictor protects nothing (this is the defect)")

    def test_a_store_full_of_leaves_still_admits_the_new_anchor_oldest_leaf_goes_running_one_stays(self):
        """Review 50 (d), through ``reserve``: 5 anchors (all leaves, all 'protected'), the cap full, a new anchor
        arrives. It is written; the OLDEST leaf that no running request pins goes; the running request's anchor stays."""
        t0 = self.t0
        for i in range(5):
            _write(self.d, _st(i + 1), ANCHOR_BYTES, t0 + i)
        ev = _ev(self.d, max_size=5 * ANCHOR_BYTES + 4096)
        ev._anchor_book = ap.BOOK
        for i in range(5):
            ap.BOOK.note(_h(i + 1), 20000 + i, None, now=time.time())
            ap.BOOK.bind_stem(_h(i + 1), _st(i + 1))
        ap.BOOK.pin_live("rid-run", _h(1))               # the OLDEST leaf belongs to a running request
        self.assertTrue(ev.reserve(_st(99), ANCHOR_BYTES), "a write was refused because of protected anchors")
        _write(self.d, _st(99), ANCHOR_BYTES, time.time())
        ev.commit(_st(99))
        self.assertTrue(_exists(self.d, _st(1)), "the running request's anchor was evicted")
        self.assertFalse(_exists(self.d, _st(2)), "the oldest unpinned leaf did not go")
        self.assertTrue(all(_exists(self.d, _st(i)) for i in (3, 4, 5, 99)))
        # P0D Fix 2: five fresh leaves are over the share (0.5 x cap) -- the oldest leaf inside its grace goes as the share's last resort (counted
        # ``_anchor_share_evicted``) or, without it, through the leaf pass (``_anchor_leaf_evicted``): exactly one leaf left the store
        self.assertEqual(ev._anchor_leaf_evicted + ev._anchor_share_evicted, 1)

    def test_only_running_requests_anchors_can_exhaust_the_attempts_and_refuse(self):
        t0 = self.t0
        for i in range(3):
            _write(self.d, _st(i + 1), ANCHOR_BYTES, t0 + i)
        ev = _ev(self.d)
        ev._anchor_book = ap.BOOK
        for i in range(3):
            ap.BOOK.note(_h(i + 1), 20000 + i, None, now=time.time())
            ap.BOOK.pin_live("rid%d" % i, _h(i + 1))
        self.assertEqual(_evict_bytes(ev, 10 ** 9), 0)   # the hard protection: the only way an anchor stops an eviction
        self.assertEqual(len(ev._lru), 3)

    def test_state_aligned_restore_survives_the_eviction_of_every_surplus_anchor(self):
        """The restore extent is clamped to the deepest anchor the match finds (``state_aligned_extent``); the policy
        never removes it, so the extent a running request restores to never drops because of an intermediate eviction."""
        from flliper.srt.managers.pp_admission_congruence import state_aligned_extent

        ev = self._store()
        ev._anchor_book = ap.BOOK
        before = {d: state_aligned_extent(kv=34000, anchor=d, device_len=0, key_depth=None)[0]
                  for d in (4000, 8000, 30000)}
        ap.BOOK.pin_live("rid-run", _h(3))                       # the running request's deepest anchor
        _evict_bytes(ev, 10 ** 9)
        survivors = [d for d, i in ((4000, 1), (8000, 2), (30000, 3)) if _exists(self.d, _st(i))]
        self.assertEqual(max(survivors), 30000)
        self.assertEqual(state_aligned_extent(kv=34000, anchor=max(survivors), device_len=0, key_depth=None)[0],
                         before[30000])

    def test_accounting_names_hard_leaf_surplus_and_legacy_bytes_and_reclaimable_excludes_only_the_hard(self):
        ev = self._store()
        ev._anchor_book = ap.BOOK
        ap.BOOK.pin_live("rid-run", _h(3))
        _write(self.d, _st(77), ANCHOR_BYTES, self.t0)           # legacy
        with ev._lock:
            ev._install_census([(self.t0, _st(77), ANCHOR_BYTES)], own_known=None)
        s = ev.stats()
        self.assertEqual(s["anchor_state_entries"], 4)
        self.assertEqual(s["anchor_hard_entries"], 1)
        self.assertEqual(s["anchor_hard_bytes"], ANCHOR_BYTES)
        self.assertEqual(s["anchor_leaf_entries"], 0)
        self.assertEqual(s["anchor_surplus_entries"], 1)
        self.assertEqual(s["anchor_legacy_entries"], 1)
        self.assertEqual(s["reclaimable_bytes"], s["used_bytes"] - ANCHOR_BYTES)

    def test_attach_arms_the_policy_and_binds_the_stems_from_the_journal(self):
        a, b = _h(1), _h(2)
        _write(self.d, _st(1), ANCHOR_BYTES, self.t0)
        _write(self.d, _st(2), ANCHOR_BYTES, self.t0 + 1)
        ap.BOOK.attach_store(self.d, {a: _st(1), b: _st(2)})
        ap.BOOK.note(a, 4000, None, now=time.time())
        ap.BOOK.note(b, 9000, a, now=time.time())
        ap.BOOK.__init__()                                       # a new process: empty book, the journal remains
        ev = _ev(self.d)
        self.assertIs(ev._anchor_book, ap.BOOK)
        self.assertEqual(sorted(ap.BOOK._recs), sorted([a, b]))
        self.assertEqual(ap.BOOK._recs[a].stem, _st(1))
        self.assertTrue(ap.BOOK.is_surplus(a, SP) and ap.BOOK.protected(b, now=self.t0 + 2))      # b: a leaf (soft; judged at its mtime + 1 s: P0D Fix 2 grace)

    def test_commit_and_touch_keep_the_book_current(self):
        _write(self.d, _st(1), ANCHOR_BYTES, self.t0)
        ev = _ev(self.d)
        ev._anchor_book = ap.BOOK
        ap.BOOK.note(_h(1), 5000, None, now=1.0)
        ev.touch(_st(1), os.path.join(self.d, _st(1) + ".bin"), mtime=False)
        self.assertGreater(ap.BOOK._recs[_h(1)].t, 1e9)          # touched now
        ev.commit(_st(1))
        self.assertEqual(ap.BOOK._recs[_h(1)].stem, _st(1))

    def test_clear_wipes_the_lineage(self):
        ev = self._store()
        ev._anchor_book = ap.BOOK
        self.assertEqual(len(ap.BOOK), 3)
        ev.clear()
        self.assertEqual(len(ap.BOOK), 0)

    def test_the_evict_line_names_the_policy(self):
        ev = self._store()
        ev._anchor_book = ap.BOOK
        with self.assertLogs("flliper.srt.mem_cache.storage.file.lru_file_evictor", level=logging.INFO) as cm:
            with ev._lock:
                ev._evict_while(lambda r: r < ANCHOR_BYTES)
                ev._anchor_logged = (-1, -1)
                ev._anchor_report()
        self.assertTrue(any("L3ANCHOR EVICT surplus_first=1" in m for m in cm.output), cm.output)


if __name__ == "__main__":
    unittest.main()
