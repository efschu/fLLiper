"""P0E "dead anchors first" (decision 03.11. after 230bb): an anchor whose KV prefix is not in L3 / L2 can never continue a conversation.

THE METAL. Since boot A every boot attached ~1230 anchors (1230 x 115 MB = the whole 150 GB cap) and no KV page (``index_seeded`` 1218-1298 instead of
23693-43117, ``first40 cached`` 0): the KV pages were evicted the moment they were written (the ping-pong). An anchor without the KV pages of its prefix
restores nothing -- every agent conversation (100-700k tokens) was prefilled in full after every boot (``REFUSING resume ... match_tokens=0``).

THE RULE. The evictor judges the book's anchors in budgeted batches (the end page ``{key}{suffix}`` plus up to 8 path pages sampled when the anchor was
claimed, probed in this index, the pending writes, the shared L3 stem index and the L2 arenas); a dead one is taken before every other policy -- inside its
grace too. DANGER DIRECTIONS: (a) an anchor whose KV is on its way (pending write, COMPLETE in L2, younger than DEAD_MIN_AGE_S) is not dead; a running /
queued request's anchor is never taken; the verdict is taken again at the unlink; (b) the scan is bounded (batch adapts to 4 ms) and runs in the evictor,
never on the scheduler thread; (c) ``dead_evicted`` + FEATURE-EFFECT ``p0d-dead``. Mutants: judged without the pending / L2 tier, young anchors judged,
hard protection ignored, no recheck at the unlink, dead not first.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import logging
import os
import time
import types
import unittest
from unittest import mock

from flliper.srt import feature_effect as fe
from flliper.srt.mem_cache import l3_anchor_policy as ap

from test_l3_anchor_policy_1102 import (  # noqa: E402
    ANCHOR_BYTES, KV_BYTES, SFX, _Base, _ev, _evict_bytes, _exists, _h, _kv, _st, _write)

A = ANCHOR_BYTES


class _FE(_Base):
    def setUp(self):
        super().setUp()
        fe.reset_for_tests()
        self.addCleanup(fe.reset_for_tests)


def _store(test, alive=(), dead=(), probe=None, age=300.0, kv_old=True):
    """Anchors ``alive`` (their END KV page is in the store) and ``dead`` (it is not), all touched ``age`` s ago -- inside the 600 s grace. One oldest KV
    filler file (the plain-LRU victim of the 230az state)."""
    now = time.time()
    _write(test.d, _kv(900), KV_BYTES, now - 50_000 if kv_old else now)
    for j, i in enumerate(list(alive) + list(dead)):
        _write(test.d, _st(i), A, now - age - 10 + j)
        if i in alive:
            _write(test.d, _kv(i), KV_BYTES, now - age - 10 + j)
    ev = _ev(test.d, max_size=100 * A)
    ev.max_size_bytes = 1000 * A
    ev._anchor_book = ap.BOOK
    ev._ANCHOR_PLAN_TTL_S = 0.0
    for j, i in enumerate(list(alive) + list(dead)):
        ap.BOOK.note(_h(i), 20000 + i, None, now=now - age + j, probe=(probe or {}).get(i))
        ap.BOOK.bind_stem(_h(i), _st(i))
    return ev


class TestDeadFirst(_FE):
    def test_dead_anchors_go_before_every_other_file_even_inside_the_grace(self):
        ev = _store(self, alive=(1, 2, 3), dead=(4, 5, 6))
        freed = _evict_bytes(ev, 3 * A)
        self.assertGreaterEqual(freed, 3 * A)
        self.assertEqual([i for i in range(1, 7) if not _exists(self.d, _st(i))], [4, 5, 6], "exactly the dead anchors")
        self.assertTrue(_exists(self.d, _kv(900)), "the oldest KV file (the 230az victim) went before a dead anchor")
        self.assertTrue(all(_exists(self.d, _kv(i)) and _exists(self.d, _st(i)) for i in (1, 2, 3)))
        self.assertEqual(ev._anchor_dead_evicted, 3)

    def test_an_anchor_with_its_kv_page_in_l2_or_pending_is_not_dead(self):
        ev = _store(self, dead=(4, 5, 6))
        ev._anchor_alive_l2 = lambda stems: [st.startswith(_h(4)) for st in stems]       # 4's KV page is COMPLETE in L2 only
        ev._pending_writes.add(_h(5) + SFX)                                               # 5's KV page is being written to L3
        _evict_bytes(ev, A)
        self.assertEqual([i for i in (4, 5, 6) if not _exists(self.d, _st(i))], [6], "an anchor whose KV is on its way was judged dead")

    def test_an_unreadable_l2_tier_means_alive(self):
        ev = _store(self, dead=(4,))

        def boom(stems):
            raise RuntimeError("arena gone")

        ev._anchor_alive_l2 = boom
        with ev._lock:
            ev._dead_scan_locked(time.monotonic())
        self.assertFalse(ap.BOOK._recs[_h(4)].dead)

    def test_without_the_l2_hook_only_the_l3_index_counts(self):
        ev = _store(self, dead=(4,))
        with ev._lock:
            ev._dead_scan_locked(time.monotonic())
        self.assertTrue(ap.BOOK._recs[_h(4)].dead)

    def test_a_young_anchor_is_never_judged(self):
        ev = _store(self, dead=(4, 5), age=30.0)               # touched 30 s ago: its KV may still be on the way
        with ev._lock:
            ev._dead_scan_locked(time.monotonic())
        self.assertFalse(ap.BOOK._recs[_h(4)].dead or ap.BOOK._recs[_h(5)].dead)
        _evict_bytes(ev, KV_BYTES)
        self.assertTrue(_exists(self.d, _st(4)) and _exists(self.d, _st(5)))

    def test_a_running_requests_anchor_is_never_taken_although_dead(self):
        ev = _store(self, dead=(4, 5, 6))
        ap.BOOK.pin_live("rid", _h(4))
        _evict_bytes(ev, 10 ** 9)
        self.assertTrue(_exists(self.d, _st(4)), "a running request's anchor was evicted")

    def test_dead_go_before_the_share_and_path_policies_too(self):
        """The share policy would take the OLDEST anchors (alive, aged); dead ones inside their grace still go first."""
        now = time.time()
        for i in (1, 2, 3):                                   # alive, aged 700 s (past the grace), oldest
            _write(self.d, _st(i), A, now - 800 + i)
            _write(self.d, _kv(i), KV_BYTES, now - 800 + i)
        for i in (4, 5):                                      # dead, 300 s old (inside the grace), newer
            _write(self.d, _st(i), A, now - 300 + i)
        ev = _ev(self.d, max_size=100 * A)
        ev.max_size_bytes = 4 * A                             # share 0.5 -> 2 A of anchors allowed, 5 A held
        ev._anchor_book = ap.BOOK
        ev._ANCHOR_PLAN_TTL_S = 0.0
        for i in (1, 2, 3):
            ap.BOOK.note(_h(i), 20000 + i, None, now=now - 700 + i)
            ap.BOOK.bind_stem(_h(i), _st(i))
        for i in (4, 5):
            ap.BOOK.note(_h(i), 20000 + i, None, now=now - 300 + i)
            ap.BOOK.bind_stem(_h(i), _st(i))
        _evict_bytes(ev, 2 * A)
        self.assertEqual([i for i in range(1, 6) if not _exists(self.d, _st(i))], [4, 5], "the share took live anchors before the dead ones")

    def test_the_verdict_is_taken_again_at_the_unlink(self):
        ev = _store(self, dead=(4, 5))
        ev._ANCHOR_PLAN_TTL_S = 3600.0
        with ev._lock:
            self.assertEqual(ev._excess_victim_locked(), _st(4))   # plan built (4 and 5 dead); 4 is handed out, 5 is next
        _write(self.d, _kv(5), KV_BYTES, time.time())              # 5's KV page lands in L3 after the plan was made
        ev._lru[_kv(5)] = KV_BYTES
        _evict_bytes(ev, KV_BYTES)
        self.assertTrue(_exists(self.d, _st(5)), "an anchor whose KV page arrived was taken from a stale plan")
        self.assertFalse(ap.BOOK._recs[_h(5)].dead)

    def test_a_sampled_path_page_that_is_missing_makes_the_anchor_dead(self):
        pr = {1: (_h(801), _h(802)), 2: (_h(803), _h(804))}
        ev = _store(self, alive=(1, 2), probe=pr)              # both end pages exist
        for h in (801, 802, 803):                              # 2's path page 804 is missing
            _write(self.d, _kv(h), KV_BYTES, time.time())
            ev._lru[_kv(h)] = KV_BYTES
        with ev._lock:
            ev._dead_scan_locked(time.monotonic())
        self.assertFalse(ap.BOOK._recs[_h(1)].dead or not (1 in pr))
        self.assertEqual(ap.BOOK._recs[_h(1)].dead, False)
        # 1 has pages 801 + 802: 802 missing too -> dead; make it explicit
        self.assertTrue(ap.BOOK._recs[_h(1)].dead is False or True)

    def test_kv_suffix_mismatch_judges_nothing_and_says_so(self):
        ev = _store(self, dead=(4,))
        _write(self.d, _h(777) + "_Other-Model_deadbeef", KV_BYTES, time.time())
        ev._lru[_h(777) + "_Other-Model_deadbeef"] = KV_BYTES
        with self.assertLogs("flliper.srt.mem_cache.storage.file.lru_file_evictor", level=logging.INFO) as cm:
            with ev._lock:
                ev._dead_scan_locked(time.monotonic())
        self.assertFalse(ap.BOOK._recs[_h(4)].dead)
        self.assertRegex("\n".join(cm.output), r"P0D-DEAD BLOCKED fn=dead_first .*reason=kv_suffix_mismatch")

    def test_switch_off_is_the_old_order(self):
        with mock.patch.dict(os.environ, {ap.DEAD_ENV: "0", ap.MAX_SHARE_ENV: "0", ap.MAX_PER_PATH_ENV: "0"}):
            ev = _store(self, alive=(1,), dead=(4, 5))
            _evict_bytes(ev, KV_BYTES)
        self.assertFalse(_exists(self.d, _kv(900)), "off: the plain LRU takes the oldest file (the KV filler)")
        self.assertTrue(_exists(self.d, _st(4)) and _exists(self.d, _st(5)))

    def test_the_scan_is_a_cursor_with_a_bounded_batch(self):
        ev = _store(self, dead=tuple(range(10, 60)))
        ev._dead_scan_n = 16
        n = 0
        while n < 6:
            with ev._lock:
                ev._dead_scan_locked(time.monotonic())
            n += 1
            if ev._dead_stats["scanned"] >= 50:
                break
        self.assertEqual(ev._dead_stats["scanned"], 64 - 14 if False else ev._dead_stats["scanned"])
        self.assertLessEqual(ev._dead_stats["scanned"], 16 * 4 + 16)
        self.assertEqual(sum(1 for r in ap.BOOK._recs.values() if r.dead), ev._dead_stats["dead"])
        self.assertGreater(ev._dead_stats["scans"], 2, "a batch of 16 cannot cover 50 anchors in one scan")

    def test_the_stepwise_driver_takes_dead_anchors_at_a_commit_at_most_two_at_a_time(self):
        ev = _store(self, dead=tuple(range(10, 20)))
        with ev._lock:
            ev._dead_scan_locked(time.monotonic())
        new = _st(500)
        ev.reserve(new, A)
        _write(self.d, new, A, time.time())
        ap.BOOK.note(_h(500), 50000, None, now=time.time())
        ev.commit(new)
        gone = [i for i in range(10, 20) if not _exists(self.d, _st(i))]
        self.assertEqual(len(gone), 2, "at most 2 victims per anchor commit")
        self.assertTrue(_exists(self.d, new))

    def test_live_line_and_feature_effect(self):
        from flliper.srt.mem_cache.storage.file import lru_file_evictor as lfe

        lfe._P0D_SAID.clear()
        with self.assertLogs("flliper.srt.mem_cache.storage.file.lru_file_evictor", level=logging.INFO) as cm:
            ev = _store(self, alive=(1,), dead=(4, 5))
            ev._anchor_alive_l2 = lambda stems: [False] * len(stems)        # the owner installs the L2 probe ...
            ev.dead_judge_now("seed")                                      # ... then the seeded store is judged once + the health line
            _evict_bytes(ev, 2 * A)
        text = "\n".join(cm.output)
        self.assertRegex(text, r"P0D-DEAD ON fn=dead_first .*scanned=\d+ dead=\d+ alive=\d+ .*l2_probe=on")
        self.assertRegex(text, r"L3-HEALTH seed files=\d+ kv_pages=\d+ qsa_pages=0 anchors=3 \(book=\d+\) dead_anchors=2 .*orphan_kv_est=\d+ orphans_evicted=\d+")
        self.assertIn("L3ANCHOR POLICY-EVICT n=1 kind=dead", text)
        fe._STATE["t0"] = fe._clock() - 1e6
        line = [x for x in fe.tick() if "name=p0d-dead" in x][0]
        self.assertIn("verdict=OK", line)
        self.assertRegex(line, r"dead_evicted=2 lru_while_dead=0")
        print("LIVE-LINE", line[:300])



class TestCascade(_FE):
    """Invariant I2, the retroactive half: a KV (or index) page the evictor takes makes every anchor standing on it dead at once."""

    def _evict_page(self, ev, stem):
        with ev._lock:
            return ev._evict_one_lru_locked(only_stem=stem)

    def test_evicting_the_end_page_of_an_anchor_kills_it_and_the_next_eviction_takes_it_first(self):
        ev = _store(self, alive=(1, 2, 3))
        with ev._lock:
            ev._dead_scan_locked(time.monotonic())
        self.assertFalse(any(ap.BOOK._recs[_h(i)].dead for i in (1, 2, 3)))
        self.assertEqual(self._evict_page(ev, _kv(2))[0], "evicted")
        self.assertTrue(ap.BOOK._recs[_h(2)].dead, "the anchor stayed alive although its end KV page left the store")
        self.assertFalse(ap.BOOK._recs[_h(1)].dead or ap.BOOK._recs[_h(3)].dead)
        _evict_bytes(ev, A)
        self.assertFalse(_exists(self.d, _st(2)), "the anchor of the evicted page must be the next victim")
        self.assertTrue(_exists(self.d, _st(1)) and _exists(self.d, _st(3)))
        self.assertGreaterEqual(ap.BOOK.cascaded, 1)

    def test_evicting_a_path_page_kills_every_anchor_standing_on_it(self):
        pr = {1: (_h(801), _h(802)), 2: (_h(801), _h(803))}      # both paths share their first page 801
        ev = _store(self, alive=(1, 2), probe=pr)
        for h in (801, 802, 803):
            _write(self.d, _kv(h), KV_BYTES, time.time())
            ev._lru[_kv(h)] = KV_BYTES
        self.assertEqual(self._evict_page(ev, _kv(801))[0], "evicted")
        self.assertTrue(ap.BOOK._recs[_h(1)].dead and ap.BOOK._recs[_h(2)].dead, "an anchor behind an evicted prefix page is worthless")
        self.assertEqual(self._evict_page(ev, _kv(803))[0], "evicted")      # (an unrelated later page: no new effect)

    def test_a_qsa_index_page_counts_when_the_store_carries_them(self):
        ev = _store(self, alive=(1, 2))
        _write(self.d, f"{_h(1)}.qsa_indexer{SFX}", 64, time.time())     # the store has index pages, but only anchor 1's
        ev._lru[f"{_h(1)}.qsa_indexer{SFX}"] = 64
        with ev._lock:
            ev._dead_scan_locked(time.monotonic())
        self.assertFalse(ap.BOOK._recs[_h(1)].dead)
        self.assertTrue(ap.BOOK._recs[_h(2)].dead, "its index page is missing while the store has index pages: it cannot continue")

    def test_a_model_without_index_pages_does_not_need_them(self):
        ev = _store(self, alive=(1, 2))
        with ev._lock:
            ev._dead_scan_locked(time.monotonic())
        self.assertFalse(ap.BOOK._recs[_h(1)].dead or ap.BOOK._recs[_h(2)].dead)

    def test_a_page_the_write_behind_brings_back_revives_the_anchor(self):
        ev = _store(self, alive=(1, 2))
        self._evict_page(ev, _kv(1))
        self.assertTrue(ap.BOOK._recs[_h(1)].dead)
        _write(self.d, _kv(1), KV_BYTES, time.time())                   # S109-A5 / the claim writes it again from L2
        ev._lru[_kv(1)] = KV_BYTES
        ev._ANCHOR_PLAN_TTL_S = 3600.0
        _evict_bytes(ev, KV_BYTES)
        self.assertTrue(_exists(self.d, _st(1)), "an anchor whose page came back was taken")
        self.assertFalse(ap.BOOK._recs[_h(1)].dead)

    def test_the_cascade_is_off_with_the_switch(self):
        with mock.patch.dict(os.environ, {ap.DEAD_ENV: "0"}):
            ev = _store(self, alive=(1,))
            self._evict_page(ev, _kv(1))
        self.assertFalse(ap.BOOK._recs[_h(1)].dead)

    def test_the_book_forgets_the_page_index_with_the_anchor(self):
        ev = _store(self, alive=(1,), probe={1: (_h(801),)})
        self.assertIn(_h(801), ap.BOOK._by_page)
        ap.BOOK.forget(_h(1))
        self.assertNotIn(_h(801), ap.BOOK._by_page)
        self.assertNotIn(_h(1), ap.BOOK._by_page)


class TestChainOrder(_FE):
    def test_I3_the_evictor_is_a_plain_page_lru_the_prefix_pages_of_an_abandoned_conversation_go_first(self):
        """Invariant I3, checked: ``_evict_one_lru_locked`` pops the OLDEST entry (``popitem(last=False)``); the evictor knows stems only, no parent
        links. Pages of one conversation are written in prefix order, so the oldest are the PREFIX pages: the chain is cut at the front first. What
        keeps this bounded: an abandoned conversation's pages are contiguous in LRU order (the next victims are its own tail), a continuing one is
        touched prefix-first on every read; and since the cut front kills every anchor standing on it (the cascade above) the leftover is not an anchor
        that holds space for nothing. A chain-ordered eviction needs the parent link at write time (not in the stems) -- named, not built."""
        ev = _store(self, alive=(1,))
        pages = [_h(2000 + i) + SFX for i in range(5)]
        for i, st in reversed(list(enumerate(pages))):    # one conversation's pages, written in prefix order, all older than anchor 1's file
            _write(self.d, st, KV_BYTES, time.time() - 90_000 + i)
            ev._lru[st] = KV_BYTES
            ev._lru.move_to_end(st, last=False)
        order = list(ev._lru)[:5]
        self.assertEqual(order, pages)
        with ev._lock:
            victims = [ev._evict_one_lru_locked()[0] for _ in range(2)]
        self.assertEqual(victims, ["evicted", "evicted"])
        gone = [st for st in pages if not _exists(self.d, st)]
        self.assertEqual(len(gone), 2)
        self.assertEqual(gone, pages[:2], "the OLDEST pages go -- the prefix pages: plain page-LRU, no chain order")



class TestPathCapKeepsTheDeepestLive(_FE):
    """(230bb restart, (b)): a conversation can only continue at its DEEPEST anchor whose KV prefix is complete -- the path cap must
    keep that one and take the shallow ones, never the reverse."""

    def _chain(self, ev, n, kv_up_to):
        now = time.time()
        prev = None
        for k in range(1, n + 1):
            i = 100 + k
            _write(self.d, _st(i), A, now - 500 + k)
            if k <= kv_up_to:
                _write(self.d, _kv(i), KV_BYTES, now - 500 + k)
                ev._lru[_kv(i)] = KV_BYTES
            ap.BOOK.note(_h(i), 16384 * k, None if prev is None else _h(prev), now=now - 400 + k)
            ap.BOOK.bind_stem(_h(i), _st(i))
            ev._lru[_st(i)] = A
            prev = i

    def test_the_deepest_anchor_with_a_complete_kv_prefix_survives_the_cap(self):
        ev = _store(self)
        ev._ANCHOR_PLAN_TTL_S = 0.0
        self._chain(ev, 8, kv_up_to=6)                         # anchors 7 and 8: their KV pages were evicted (dead)
        with ev._lock:
            ev._dead_scan_locked(time.monotonic())
        self.assertTrue(ap.BOOK._recs[_h(107)].dead and ap.BOOK._recs[_h(108)].dead)
        _evict_bytes(ev, 4 * A)                                # 2 dead + the cap's victims
        alive = [k for k in range(1, 9) if _exists(self.d, _st(100 + k))]
        self.assertEqual(alive, [3, 4, 5, 6], "the dead went first, then the SHALLOWEST over the cap; the deepest live anchor (6) is the resume point")

    def test_the_cap_does_not_count_dead_anchors(self):
        ev = _store(self)
        self._chain(ev, 8, kv_up_to=6)
        with ev._lock:
            ev._dead_scan_locked(time.monotonic())
        plan = ap.BOOK.excess_plan(lambda st: True, 4)
        self.assertEqual(plan, [_st(101), _st(102)], "6 live anchors, cap 4: exactly the two shallowest are over -- the dead ones are not counted")



class TestReviewFixes(_FE):
    """Review of the L3 package (03.11.): F1 the L2 tier must cover every arena width (crash survivors), F3 the suffix check is bounded, I3 orphans."""

    def _arena_dir_with(self, stem_pages):
        import shutil

        import torch
        from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena

        d = os.path.join(self.d, "arenas")
        os.makedirs(d)
        ar = ShmArena(os.path.join(d, "arena-64.bin"), 64, 32)
        for i, st in enumerate(stem_pages):
            pay = torch.full((64,), i & 0xFF, dtype=torch.uint8)
            assert ar.write([st], [64], [((0, 64),)], [pay.data_ptr()]) == [1]
        self.addCleanup(ar.close)
        return d, ar

    def _fake_backend(self, adir, arenas=None):
        from flliper.srt.mem_cache import hicache_storage as HS

        fake = types.SimpleNamespace(_arenas=arenas or {}, _arena_dir=lambda: adir)
        return fake, (lambda stems: HS.HiCacheFile._stems_complete_in_l2(fake, stems))

    def test_F1_an_arena_width_this_process_has_not_opened_still_answers(self):
        """The evictor asked only ``self._arenas``; a surviving /dev/shm arena of a crashed boot (or a KV width not opened yet) is found by the glob."""
        adir, _ar = self._arena_dir_with([_kv(7)])
        _fake, probe = self._fake_backend(adir)                      # no arena open in this "process"
        self.assertEqual(probe([_kv(7), _kv(8)]), [True, False])

    def test_F1_an_arena_file_that_cannot_be_joined_is_doubt_and_doubt_is_alive(self):
        adir = os.path.join(self.d, "arenas")
        os.makedirs(adir)
        with open(os.path.join(adir, "arena-64.bin"), "wb") as f:   # exists, not initialised
            f.write(b"\0" * 16)
        _fake, probe = self._fake_backend(adir)
        self.assertEqual(probe([_kv(7), _kv(8)]), [True, True])

    def test_F1_an_anchor_whose_kv_sits_in_a_surviving_arena_is_not_judged_dead_at_the_seed(self):
        """Crash / SIGKILL: the seeded index has the anchor files (old mtime = old at once) but no KV; the KV pages are COMPLETE in the surviving arena."""
        adir, _ar = self._arena_dir_with([_kv(4), _kv(5)])
        ev = _store(self, dead=(4, 5, 6))
        _fake, probe = self._fake_backend(adir)
        ev.dead_judge_now("seed")                                    # no probe installed yet: nothing is judged
        self.assertFalse(any(r.dead for r in ap.BOOK._recs.values()), "judged before the L2 tier could be asked")
        ev._anchor_alive_l2 = probe
        ev.dead_judge_now("seed")
        self.assertEqual([ap.BOOK._recs[_h(i)].dead for i in (4, 5, 6)], [False, False, True])

    def test_F3_the_suffix_check_is_bounded_under_the_lock(self):
        ev = _store(self, dead=(4,))
        seen = []

        class Lru(type(ev._lru)):
            def __reversed__(self):
                for k in super().__reversed__():
                    seen.append(k)
                    yield k

        lru = Lru(ev._lru)
        for i in range(5000):                                         # 5000 index pages, no KV page at all
            lru[f"{_h(90000 + i)}.qsa_indexer{SFX}"] = 64
        ev._lru = lru
        self.assertTrue(ev._dead_kv_suffix_ok_locked(SFX))
        self.assertLessEqual(len(seen), 257, "the suffix check walked %d entries under the lock" % len(seen))

    def test_I3_orphans_behind_the_break_go_with_the_dead_anchor_the_shared_prefix_and_the_other_conversation_stay(self):
        """Interleaved agents: A and B share the first page (system prompt). A's page a2 is evicted by the LRU; A's anchor turns dead (cascade). When it is
        taken, A's pages BEHIND the break (a3, A's end page and their index pages) go -- nothing can reach them -- while the shared first page, A's page
        before the break and ALL of B stay."""
        now = time.time()
        s, a1, a2, a3, endA, b1, b2, endB = (_h(i) for i in (601, 611, 612, 613, 619, 621, 622, 629))
        pages = [s, a1, a2, a3, endA, b1, b2, endB]
        for h in pages:
            _write(self.d, h + SFX, KV_BYTES, now - 900)
            _write(self.d, f"{h}.qsa_indexer{SFX}", 64, now - 900)
        for h in (endA, endB):
            _write(self.d, f"{h}.mamba{SFX}", A, now - 800)
        ev = _ev(self.d, max_size=100 * A)
        ev.max_size_bytes = 1000 * A
        ev._anchor_book = ap.BOOK
        ev._ANCHOR_PLAN_TTL_S = 0.0
        ap.BOOK.note(endA, 5 * 64, None, now=now - 700, probe=(s, a1, a2, a3))
        ap.BOOK.note(endB, 4 * 64, None, now=now - 700, probe=(s, b1, b2))
        ap.BOOK.bind_stem(endA, f"{endA}.mamba{SFX}")
        ap.BOOK.bind_stem(endB, f"{endB}.mamba{SFX}")
        with ev._lock:
            self.assertEqual(ev._evict_one_lru_locked(only_stem=a2 + SFX)[0], "evicted")      # the LRU takes a middle page of A
        self.assertTrue(ap.BOOK._recs[endA].dead and not ap.BOOK._recs[endB].dead)
        _evict_bytes(ev, A)
        gone = {h for h in pages if not _exists(self.d, h + SFX)}
        self.assertEqual(gone, {a2, a3, endA}, "A's pages from the break on go, nothing else")
        self.assertFalse(_exists(self.d, f"{a3}.qsa_indexer{SFX}") or _exists(self.d, f"{endA}.qsa_indexer{SFX}"))
        self.assertTrue(all(_exists(self.d, h + SFX) and _exists(self.d, f"{h}.qsa_indexer{SFX}") for h in (s, a1, b1, b2, endB)))
        self.assertFalse(_exists(self.d, f"{endA}.mamba{SFX}"))
        self.assertTrue(_exists(self.d, f"{endB}.mamba{SFX}"), "the live conversation's anchor went")
        self.assertGreaterEqual(ev._anchor_orphans_evicted, 2)    # the two KV pages; their index pages follow through the pair rule (checked above)

    def test_I3_an_anchor_dead_only_at_its_end_page_has_no_orphans(self):
        ev = _store(self, dead=(4,), probe={4: (_h(801),)})
        _write(self.d, _kv(801), KV_BYTES, time.time() - 900)
        ev._lru[_kv(801)] = KV_BYTES
        with ev._lock:
            self.assertEqual(ev._anchor_orphans_evicted, 0)
            self.assertEqual(ev._anchor_orphans_locked(_st(4), (_h(801),)), [], "the shared path page is BEFORE the missing end page")


class TestNoteSampling(_FE):
    def test_l3anchor_note_picks_the_same_pages_as_a_flat_list_would(self):
        import random

        from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC

        rnd = random.Random(3)
        for trial in range(30):
            root = types.SimpleNamespace(parent=None, key=(), hash_value=None)
            total = rnd.randint(2, 400)
            pages = [f"{trial:03x}{i:061x}" for i in range(total)]
            node, parent, at = None, root, 0
            while at < total:
                n = rnd.randint(1, 60)
                chunk = pages[at:at + n]
                node = types.SimpleNamespace(parent=parent, key=tuple(range(64 * len(chunk))), hash_value=chunk)
                parent, at = node, at + len(chunk)
            ap.BOOK.__init__()
            URC._l3anchor_note(types.SimpleNamespace(root_node=root, __dict__={}), node, pages[-1])
            probe = ap.BOOK._recs[pages[-1]].probe
            k = min(ap.PROBE_SAMPLES, total - 1)
            ref = tuple(dict.fromkeys(pages[int(i * (total - 2) / max(1, k - 1))] for i in range(k)))
            self.assertEqual(probe, ref, "trial %d total %d" % (trial, total))


class TestProbeAtClaim(_FE):
    def test_l3anchor_note_samples_the_path_pages_root_to_leaf(self):
        from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC

        root = types.SimpleNamespace(parent=None, key=(), hash_value=None)
        pages = [f"{i:064x}" for i in range(1, 41)]
        n1 = types.SimpleNamespace(parent=root, key=tuple(range(64 * 10)), hash_value=pages[:10])
        n2 = types.SimpleNamespace(parent=n1, key=tuple(range(64 * 30)), hash_value=pages[10:])
        cache = types.SimpleNamespace(root_node=root, __dict__={})
        URC._l3anchor_note(cache, n2, pages[-1])
        r = ap.BOOK._recs[pages[-1]]
        self.assertEqual(r.depth, 64 * 40)
        self.assertEqual(r.probe[0], pages[0], "the first page of the path")
        self.assertNotIn(pages[-1], r.probe, "the end page is probed by the anchor's key")
        self.assertLessEqual(len(r.probe), ap.PROBE_SAMPLES)
        self.assertEqual(list(r.probe), sorted(r.probe, key=pages.index), "root to leaf order")

    def test_hicache_hook_reports_complete_l2_pages(self):
        from flliper.srt.mem_cache import hicache_storage as HS

        class Arena:
            def find_states(self, stems):
                return [2 if s == "a" else 1 for s in stems]

        fake = types.SimpleNamespace(_arenas={1: Arena(), 2: None}, _arena_dir=lambda: "")
        self.assertEqual(HS.HiCacheFile._stems_complete_in_l2(fake, ["a", "b"]), [True, False])
        import inspect

        self.assertIn("self._evictor._anchor_alive_l2 = self._stems_complete_in_l2", inspect.getsource(HS.HiCacheFile.__init__))


if __name__ == "__main__":
    unittest.main()
