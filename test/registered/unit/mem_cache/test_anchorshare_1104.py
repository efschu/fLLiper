"""anchorshare (live check 230bh, 04.11.): ``L3-HEALTH anchor_share`` read 0.73 (944 anchor files, 101.5 GB) while the P0D quota (anchors <= 0.50 of the cap) saw 0.34 (468 book
records, 47.7 GB): 476 state files / 56 GB (``legacy_entries=486 legacy_bytes=56112623616`` in the ``L3ANCHOR EVICT`` accounting) were in the index but not in the anchor book
(the journal had 468 records for 944 files -- anchors of earlier boots the book never noted or lost). The quota, the path cap, the dead-anchor judgement and the oldest-first order all
work on the BOOK, so those 56 GB were plain LRU only and never counted. THE FIX: every state file of the index becomes a book record at the attach (``attach_store``: a leaf of
unknown depth, last touch = the file's mtime) and at every commit of a file the book never noted (``AnchorBook.adopt``); a later real ``note`` upgrades the record's depth and lineage.
Mutants: no adoption at the attach, none at the commit, no upgrade, adopted anchors dated 'now' (never aged), the health line without ``unbooked``."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import logging
import os
import time
import unittest
from unittest import mock

from flliper.srt.mem_cache import l3_anchor_policy as ap

from test_l3_anchor_policy_1102 import (  # noqa: E402
    ANCHOR_BYTES, KV_BYTES, SFX, _Base, _ev, _evict_bytes, _exists, _h, _kv, _st, _write)

A = ANCHOR_BYTES


def _legacy_store(test, n_known=3, n_unknown=9, kv_for=()):
    """``n_known`` anchors the journal knows, ``n_unknown`` the book never noted (files only, old mtimes). Returns the evictor (attach adopted the unknown ones)."""
    now = time.time()
    for i in range(1, n_known + n_unknown + 1):
        _write(test.d, _st(i), A, now - 50_000 + i)
        if i in kv_for:
            _write(test.d, _kv(i), KV_BYTES, now - 50_000 + i)
    ap.BOOK.attach_store(test.d, {_h(i): _st(i) for i in range(1, n_known + 1)})      # the journal gets the first ones
    for i in range(1, n_known + 1):
        ap.BOOK.note(_h(i), 20000 + i, None, now=now - 50_000 + i)
        ap.BOOK.bind_stem(_h(i), _st(i))
    ap.BOOK.__init__()                                                                  # a new process: the journal remains, the book is empty
    ev = _ev(test.d, max_size=100 * A)
    return ev


class TestAdoption(_Base):
    def setUp(self):
        super().setUp()
        e = mock.patch.dict(os.environ, {ap.DEAD_ENV: "0"})
        e.start()
        self.addCleanup(e.stop)

    def test_every_state_file_of_the_index_is_in_the_book_after_the_attach(self):
        ev = _legacy_store(self)
        self.assertEqual(len(ap.BOOK), 12, "the book must hold all 12 state files, not the 3 of the journal")
        self.assertEqual(ap.BOOK.adopted_n, 9)
        a = ev._anchor_accounting_locked()
        self.assertEqual(a["legacy_entries"], 0, "no state file may stay outside the book")
        r = ap.BOOK._recs[_h(7)]
        self.assertTrue(r.adopted and r.stem == _st(7) and r.depth == 0)
        self.assertLess(r.t, time.time() - 40_000, "an adopted anchor carries its file's mtime (aged), not 'now'")

    def test_the_quota_counts_and_orders_the_adopted_anchors(self):
        """12 anchors = 12 A in a 10 A cap, share 0.5 = 5 A: the oldest ones go, adopted or not (before: the 9 unknown ones were invisible to the quota)."""
        ev = _legacy_store(self)
        ev.max_size_bytes = 10 * A
        ev._ANCHOR_PLAN_TTL_S = 0.0
        _evict_bytes(ev, 4 * A)
        gone = [i for i in range(1, 13) if not _exists(self.d, _st(i))]
        self.assertEqual(gone, [1, 2, 3, 4], "oldest first by file mtime across known and adopted anchors")
        self.assertEqual(ev._anchor_share_evicted + ev._anchor_leaf_evicted, 4)

    def test_without_adoption_the_quota_sees_only_the_journal_the_defect(self):
        ev = _legacy_store(self)
        for k in [k for k, r in ap.BOOK._recs.items() if r.adopted]:      # the 230bh state: the unknown files are not in the book
            ap.BOOK.forget(k)
        ev.max_size_bytes = 10 * A
        c = ap.BOOK.census(ev._lru.get, depth=False)
        self.assertEqual(c["anchors"], 3)
        held_book = (c["prot_b"] + c["evict_leaf_b"] + c["inner_b"] + c["hard_b"]) / ev.max_size_bytes
        held_real = sum(sz for st, sz in ev._lru.items() if ".mamba" in st) / ev.max_size_bytes
        self.assertLess(held_book, 0.5)
        self.assertGreater(held_real, 1.0, "the quota read %.2f while the files held %.2f" % (held_book, held_real))

    def test_a_commit_of_a_file_the_book_never_noted_adopts_it_and_a_later_note_gives_it_its_depth(self):
        ev = _legacy_store(self, n_known=1, n_unknown=1)
        new = _st(50)
        self.assertTrue(ev.reserve(new, A))
        _write(self.d, new, A, time.time())
        self.assertNotIn(_h(50), ap.BOOK)
        ev.commit(new)
        r = ap.BOOK._recs[_h(50)]
        self.assertTrue(r.adopted and r.stem == new)
        ap.BOOK.note(_h(1), 16384, None)                                # an ancestor (noted)
        ap.BOOK.note(_h(50), 32768, _h(1))                              # the claim's note arrives after the commit
        r = ap.BOOK._recs[_h(50)]
        self.assertFalse(r.adopted)
        self.assertEqual((r.depth, r.prev), (32768, _h(1)))
        self.assertIn(_h(50), ap.BOOK._recs[_h(1)].children)

    def test_adopted_anchors_without_kv_are_judged_dead_and_go_first(self):
        with mock.patch.dict(os.environ, {ap.DEAD_ENV: "1"}):
            ev = _legacy_store(self, kv_for=(2, 5))                      # only anchors 2 and 5 have their end KV page
            ev.max_size_bytes = 1000 * A
            ev._ANCHOR_PLAN_TTL_S = 0.0
            ev._anchor_alive_l2 = lambda stems: [False] * len(stems)
            ev.dead_judge_now("seed")
            dead = sorted(int(k, 16) for k, r in ap.BOOK._recs.items() if r.dead)
            self.assertEqual(dead, [1, 3, 4, 6, 7, 8, 9, 10, 11, 12], "the adopted anchors without KV are dead like the noted ones")
            _evict_bytes(ev, 3 * A)
            self.assertTrue(_exists(self.d, _st(2)) and _exists(self.d, _st(5)), "an anchor with its KV page was taken before a dead one")

    def test_the_health_line_counts_unbooked_files_and_agrees_with_the_quota_census(self):
        ev = _legacy_store(self)
        with self.assertLogs("flliper.srt.mem_cache.storage.file.lru_file_evictor", level=logging.INFO) as cm:
            ev._anchor_alive_l2 = lambda stems: [True] * len(stems)
            ev.dead_judge_now("seed")
        text = "\n".join(cm.output)
        self.assertRegex(text, r"L3-HEALTH seed .*anchors=12 \(book=12\) .*unbooked=0 adopted=9")
        c = ap.BOOK.census(ev._lru.get, depth=False)
        held = c["prot_b"] + c["evict_leaf_b"] + c["inner_b"] + c["hard_b"]
        self.assertEqual(held, sum(sz for st, sz in ev._lru.items() if ".mamba" in st), "the census the quota uses must equal what the health line measures")

    def test_the_health_line_names_files_outside_the_book(self):
        ev = _legacy_store(self)
        ap.BOOK.forget(_h(8))
        ap.BOOK.forget(_h(9))
        with self.assertLogs("flliper.srt.mem_cache.storage.file.lru_file_evictor", level=logging.INFO) as cm:
            ev._anchor_alive_l2 = lambda stems: [True] * len(stems)
            ev.dead_judge_now("seed")
        self.assertRegex("\n".join(cm.output), r"L3-HEALTH seed .*anchors=12 \(book=10\) .*unbooked=2 ")

    def test_the_journal_carries_the_adopted_records_and_their_mark_so_a_later_note_still_upgrades_them(self):
        """Review: after a restart an adopted record (depth 0) lost its mark and ``note()`` never gave it its depth (probe: ``RELOAD adopted=False depth=0``)."""
        ev = _legacy_store(self)
        ap.BOOK.__init__()                                              # the next boot: empty book, the journal written by this attach
        _ev(self.d, max_size=100 * A)
        self.assertEqual(len(ap.BOOK), 12)
        self.assertEqual(ap.BOOK.adopted_n, 0, "nothing new to adopt: all 12 came from the journal")
        self.assertTrue(all(ap.BOOK._recs[_h(i)].adopted for i in range(4, 13)), "the adopted mark survives the restart (depth 0)")
        self.assertFalse(any(ap.BOOK._recs[_h(i)].adopted for i in (1, 2, 3)), "a noted record has a depth")
        ap.BOOK.note(_h(1), 16384, None)
        ap.BOOK.note(_h(7), 32768, _h(1))                               # the real claim arrives after the restart
        r = ap.BOOK._recs[_h(7)]
        self.assertEqual((r.adopted, r.depth, r.prev), (False, 32768, _h(1)), "the lineage must be filled in after the reload too")

    def test_commit_adoptions_are_counted_apart_and_the_first_ones_are_named_with_their_writer(self):
        ev = _legacy_store(self, n_known=1, n_unknown=1)
        self.assertEqual((ap.BOOK.adopted_commit_n, ap.BOOK.adopted_n), (0, 1))     # the attach adoption is not a commit adoption
        with self.assertLogs("flliper.srt.mem_cache.storage.file.lru_file_evictor", level=logging.INFO) as cm:
            for i in (60, 61):
                st = _st(i)
                self.assertTrue(ev.reserve(st, A))
                _write(self.d, st, A, time.time())
                ev.commit(st)
            ev._anchor_alive_l2 = lambda stems: [True] * len(stems)
            ev.dead_judge_now("seed")
        self.assertEqual((ap.BOOK.adopted_commit_n, ap.BOOK.adopted_n), (2, 3))
        text = "\n".join(cm.output)
        self.assertRegex(text, r"L3ANCHOR ADOPT-COMMIT n=1 stem=\S+ writer=\w+ thread=")
        self.assertRegex(text, r"L3-HEALTH seed .*unbooked=0 adopted=3 adopted_commit=2")

    def test_the_suffix_check_runs_per_anchor_a_foreign_suffix_leaves_only_that_anchor_unjudged(self):
        with mock.patch.dict(os.environ, {ap.DEAD_ENV: "1"}):
            ev = _legacy_store(self, n_known=0, n_unknown=2)
            _write(self.d, _h(70) + SFX, KV_BYTES, time.time())                      # a KV page of the index (suffix SFX)
            ev._lru[_h(70) + SFX] = KV_BYTES
            foreign = _h(80) + ".mamba_Other-Model_deadbeef"
            _write(self.d, foreign, A, time.time() - 50_000)
            ev._lru[foreign] = A
            ap.BOOK.adopt(_h(80), foreign, time.time() - 50_000, source="attach")
            ev._anchor_alive_l2 = lambda stems: [False] * len(stems)
            with ev._lock:
                ev._dead_scan_locked(time.monotonic())
            self.assertTrue(ap.BOOK._recs[_h(1)].dead and ap.BOOK._recs[_h(2)].dead, "the anchors of the index's own suffix are judged")
            self.assertFalse(ap.BOOK._recs[_h(80)].dead, "the foreign-suffix anchor is left unjudged")


if __name__ == "__main__":
    unittest.main()
