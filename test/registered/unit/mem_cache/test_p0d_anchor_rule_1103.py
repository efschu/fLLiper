"""P0D Fix 2 (the rule 24.09. points 1-3 + the order of 03.11.): the anchor rule of the L3 evictor.

THE METAL (230az). L3 cap 150 GB (target 135 GB): 1234 leaf anchors = 142.5 GB, ``leaf_evicted=0``, ``surplus_picked=0``,
``leaf_protected_skips=16446149``. Three defects:
  (1) the soft protection of a leaf had no end (Form B has no hand-over to D): every NEW file was the victim, at the age of 0-2 s
      (mamba age_s=0 6171x in 30 min, one anchor 1113 times), and S109-A5 wrote it again: 60-78 GB/min NVMe ping-pong;
  (2) ``surplus_picked=0`` by construction: ``is_surplus`` needs a gap <= SPACING after the removal, and the anchors sit ON the 16k grid
      (a removal always opens 32768): no grid anchor is ever surplus;
  (3) the leaf pass sits behind the background batch (256 calls / 5 ms), which the skips over 1234 leaves used up.

THE RULE. A leaf is soft-protected only inside ``FLLIPER_FORMHP_L3_ANCHOR_LEAF_GRACE_S`` (600 s) after its last touch, a fork until its children
are gone, a running / queued request's anchor (and a prefetch pin) HARD. At most ``..._MAX_PER_PATH`` (4) anchors per path: the shallowest inner
single-child ones beyond it go first. THE INVARIANT: the anchors hold at most ``..._MAX_SHARE`` (0.5) of the cap whenever the evictor must make room:
the oldest past their grace go first, forks and leaves inside their grace only as the last resort, a hard-protected one never.

DANGER DIRECTIONS. (a) an anchor a running request needs is evicted; (b) a fork / the newest leaf is evicted while aged ones exist; (c) starvation: a
leaf lives forever (the state before this fix); (d) the new file dies at age 0 while aged anchors exist. Mutants: grace never ends, policy victims
never chosen, fork evicted, running anchor evicted, grace 0.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import logging
import os
import random
import time
import unittest
from unittest import mock

import numpy as np

from flliper.srt import feature_effect as fe
from flliper.srt.mem_cache import l3_anchor_policy as ap
from flliper.srt.mem_cache import l3_secured as l3s

from test_l3_anchor_policy_1102 import (  # noqa: E402
    ANCHOR_BYTES, KV_BYTES, SP, _Base, _ev, _evict_bytes, _exists, _h, _kv, _st, _write)

A = ANCHOR_BYTES
GRACE = getattr(ap, "DEFAULT_LEAF_GRACE_S", 600.0)   # (getattr: on the base without 0d the module has no such name -- the tests must fail, not fail to import)


def _bind(ev, i, depth, prev, now):
    ap.BOOK.note(_h(i), depth, None if prev is None else _h(prev), now=now)
    ap.BOOK.bind_stem(_h(i), _st(i))


def _full_of_leaves(test, old=12, fresh=0, kv=True, cap_a=10):
    """``old`` aged leaf anchors (book times / mtimes increasing, leaf 1 oldest, all 14 h old), ``fresh`` leaves touched 60 s ago, one NEW KV page
    (the newest file). Cap ``cap_a`` x A, ratio 1.0 (the share limit 0.5 -> ``cap_a / 2`` A of anchors)."""
    t0, now = test.t0, time.time()
    for i in range(1, old + 1):
        _write(test.d, _st(i), A, t0 + i)
    for j in range(1, fresh + 1):
        _write(test.d, _st(old + j), A, now - 60 + j)
    if kv:
        _write(test.d, _kv(900), KV_BYTES, now)
    ev = _ev(test.d, max_size=100 * A)                    # attach must not trim the store: the cap is lowered below
    ev.max_size_bytes = cap_a * A
    ev._anchor_book = ap.BOOK
    ev._ANCHOR_PLAN_TTL_S = 0.0                           # a fresh plan on every call (a test drives the clock itself)
    for i in range(1, old + 1):
        _bind(ev, i, 20000 + i, None, t0 + i)
    for j in range(1, fresh + 1):
        _bind(ev, old + j, 20000 + old + j, None, now - 60 + j)
    return ev


class _FE(_Base):
    def setUp(self):
        super().setUp()
        # these tests isolate the grace / path-cap / share policies on stores of bare anchors (no KV pages): with P0E's dead-first rule such an anchor is
        # dead, so the rule is switched off here (test_p0e_dead_anchor_1103 pins it)
        _e = mock.patch.dict(os.environ, {ap.DEAD_ENV: "0"})
        _e.start()
        self.addCleanup(_e.stop)
        fe.reset_for_tests()
        self.addCleanup(fe.reset_for_tests)


class TestGraceAndShare(_FE):
    def test_the_protection_of_a_leaf_ends_with_its_grace_a_fork_stays_an_inner_anchor_never(self):
        bk = ap.BOOK
        bk.note("a", 16384, None, now=1000.0)
        bk.note("b", 32768, "a", now=1000.0)               # a: inner (one child), b: leaf
        bk.note("c", 32768, "a", now=1000.0)               # a: fork now
        self.assertTrue(bk.protected("b", now=1000.0 + GRACE - 1))
        self.assertFalse(bk.protected("b", now=1000.0 + GRACE + 1), "a leaf stayed protected past its grace (the 230az state)")
        self.assertTrue(bk.protected("a", now=1000.0 + 10 * GRACE), "a fork must stay")
        bk.forget("c")
        self.assertFalse(bk.protected("a", now=1000.0), "an inner anchor (one child) is never protected")
        with mock.patch.dict(os.environ, {ap.LEAF_GRACE_ENV: "-1"}):
            self.assertTrue(bk.protected("b", now=1e12), "negative grace = the old unbounded behaviour")
        with mock.patch.dict(os.environ, {ap.LEAF_GRACE_ENV: "0"}):
            self.assertFalse(bk.protected("b", now=1000.0))

    def test_an_aged_leaf_is_evictable_by_the_plain_lru_alone(self):
        """THE 230az STATE, red side of the starvation mutant: with the policy victims off (path cap 0, share off) a store full of AGED leaves must
        give way to the plain LRU -- the NEW file survives, the oldest leaf goes. With a never-ending protection the NEW file is the victim."""
        with mock.patch.dict(os.environ, {ap.MAX_SHARE_ENV: "0", ap.MAX_PER_PATH_ENV: "0"}):
            ev = _full_of_leaves(self)
            _evict_bytes(ev, 2 * A)
        self.assertTrue(_exists(self.d, _kv(900)), "the NEW file was the victim (a leaf protection that never ends)")
        self.assertFalse(_exists(self.d, _st(1)) or _exists(self.d, _st(2)), "the two oldest leaves must have gone")
        self.assertTrue(all(_exists(self.d, _st(i)) for i in range(3, 13)))

    def test_grace_unbounded_is_the_old_behaviour_the_new_file_dies(self):
        with mock.patch.dict(os.environ, {ap.LEAF_GRACE_ENV: "-1", ap.MAX_SHARE_ENV: "0", ap.MAX_PER_PATH_ENV: "0"}):
            ev = _full_of_leaves(self)
            _evict_bytes(ev, KV_BYTES)
        self.assertFalse(_exists(self.d, _kv(900)), "red side: the unbounded protection makes the newest file the victim")
        self.assertTrue(all(_exists(self.d, _st(i)) for i in range(1, 13)))

    def test_the_share_invariant_takes_the_oldest_anchors_first_and_the_new_file_stays(self):
        calls = []
        ev = _full_of_leaves(self)                          # 12 A of aged leaves against 5 A of share
        ev._on_policy_evict = calls.append
        freed = _evict_bytes(ev, 3 * A)
        self.assertGreaterEqual(freed, 3 * A)
        self.assertTrue(_exists(self.d, _kv(900)), "the NEW file was evicted (the ping-pong victim)")
        self.assertEqual([i for i in range(1, 13) if not _exists(self.d, _st(i))], [1, 2, 3], "oldest book time first")
        self.assertEqual(ev._anchor_share_evicted, 3)
        self.assertEqual(calls, [_st(1), _st(2), _st(3)], "the policy hook (no rewrite of a policy victim) was not told")

    def test_leaves_inside_their_grace_stay_while_aged_ones_cover_the_surplus_and_go_last_when_not(self):
        ev = _full_of_leaves(self, old=6, fresh=6)          # 12 A of anchors, share 5 A -> 7 A over; 6 are aged
        _evict_bytes(ev, 6 * A)
        self.assertEqual([i for i in range(1, 13) if not _exists(self.d, _st(i))], [1, 2, 3, 4, 5, 6])
        self.assertTrue(all(_exists(self.d, _st(i)) for i in range(7, 13)), "a leaf inside its grace went while aged ones existed")
        self.assertTrue(_exists(self.d, _kv(900)))
        # the surplus is still 1 A: the invariant outranks the grace, the OLDEST leaf inside it is the last resort
        _evict_bytes(ev, A)
        self.assertFalse(_exists(self.d, _st(7)))
        self.assertTrue(all(_exists(self.d, _st(i)) for i in range(8, 13)))
        self.assertTrue(_exists(self.d, _kv(900)))
        self.assertGreaterEqual(fe._FEATURES["p0d-evict"].counters.get("share_in_grace", 0), 1)

    def test_a_fork_is_the_last_resort_never_before_an_aged_leaf(self):
        ev = _full_of_leaves(self, old=11, kv=True)         # leaves 1..11
        t0 = self.t0
        _write(self.d, _st(20), A, t0 - 100)                # a fork, the OLDEST anchor of the store
        _bind(ev, 20, 15000, None, t0 - 100)
        ev._lru[_st(20)] = A
        ev._lru.move_to_end(_st(20), last=False)
        ev._total_bytes += A
        # two children below the fork
        _write(self.d, _st(21), A, t0 + 30)
        _write(self.d, _st(22), A, t0 + 31)
        for i in (21, 22):
            _bind(ev, i, 30000 + i, 20, t0 + i + 10)
            ev._lru[_st(i)] = A
            ev._total_bytes += A
        self.assertEqual(len(ap.BOOK._recs[_h(20)].children), 2)
        _evict_bytes(ev, 7 * A)
        self.assertTrue(_exists(self.d, _st(20)), "a fork was evicted while aged leaves existed (the oldest-first order must not take it)")
        self.assertTrue(_exists(self.d, _kv(900)))
        self.assertEqual(sum(1 for i in list(range(1, 12)) + [21, 22] if not _exists(self.d, _st(i))), 7)

    def test_the_hard_protection_is_untouched_a_running_requests_anchor_and_a_prefetch_pin_stay(self):
        ev = _full_of_leaves(self)
        ap.BOOK.pin_live("rid-run", _h(1))                  # the OLDEST leaf belongs to a running request
        ap.BOOK.pin_prefetch("rid-pf", _h(2))               # the second oldest is a queued request's resume anchor
        _evict_bytes(ev, 5 * A)
        self.assertTrue(_exists(self.d, _st(1)) and _exists(self.d, _st(2)), "a hard-protected anchor was evicted")
        self.assertEqual([i for i in range(1, 13) if not _exists(self.d, _st(i))], [3, 4, 5, 6, 7])
        _evict_bytes(ev, 10 ** 9)                           # unbounded pressure: the running request's anchor still stays
        self.assertTrue(_exists(self.d, _st(1)) and _exists(self.d, _st(2)))

    def test_a_policy_victim_is_checked_against_the_hard_protection_again_at_the_unlink(self):
        """The plan is up to 2 s old: a request that started inside that window pins its anchor -- the victim loop must re-check."""
        ev = _full_of_leaves(self)
        ev._ANCHOR_PLAN_TTL_S = 3600.0
        with ev._lock:
            self.assertIsNotNone(ev._excess_victim_locked())    # the plan is built (the first victim is leaf 1)
        ap.BOOK.pin_live("rid-late", _h(2))                      # leaf 2 is the next in the plan: a running request pins it now
        _evict_bytes(ev, 4 * A)
        self.assertTrue(_exists(self.d, _st(2)), "a request pinned after the plan was built, the anchor was evicted")

    def test_the_share_and_the_path_cap_off_leave_the_lru_alone(self):
        with mock.patch.dict(os.environ, {ap.MAX_SHARE_ENV: "0", ap.MAX_PER_PATH_ENV: "0"}):
            ev = _full_of_leaves(self)
            with ev._lock:
                self.assertIsNone(ev._excess_victim_locked())


class TestPathCap(_FE):
    def _chain(self, ev, n, base=100, old=True):
        now = self.t0 if old else time.time()
        prev = None
        for k in range(n):
            i = base + k
            _write(self.d, _st(i), A, now + k)
            _bind(ev, i, 16384 * (k + 1), prev, now + k)
            ev._lru[_st(i)] = A
            ev._total_bytes += A
            prev = i

    def test_at_most_four_per_path_the_deepest_stay_the_leaf_and_forks_included(self):
        ev = _ev(self.d, max_size=1000 * A)
        ev._anchor_book = ap.BOOK
        ev._ANCHOR_PLAN_TTL_S = 0.0
        self._chain(ev, 8)
        _evict_bytes(ev, 4 * A)
        self.assertEqual([i for i in range(100, 108) if _exists(self.d, _st(i))], [104, 105, 106, 107],
                         "the four DEEPEST anchors of the path (the leaf last) must stay, the shallow inner ones go")
        self.assertEqual(ev._anchor_excess_evicted, 4)
        self.assertEqual(ev._anchor_share_evicted, 0)

    def test_a_fork_inside_the_path_is_never_taken_by_the_cap(self):
        ev = _ev(self.d, max_size=1000 * A)
        ev._anchor_book = ap.BOOK
        ev._ANCHOR_PLAN_TTL_S = 0.0
        self._chain(ev, 8)
        _write(self.d, _st(200), A, self.t0 + 50)           # a second child of the 2nd anchor: it becomes a fork
        _bind(ev, 200, 16384 * 2 + 4096, 101, self.t0 + 50)
        ev._lru[_st(200)] = A
        ev._total_bytes += A
        plan = ap.BOOK.excess_plan(lambda st: True, 4)
        self.assertNotIn(_st(101), plan, "a fork was planned for eviction")
        _evict_bytes(ev, 6 * A)
        self.assertTrue(_exists(self.d, _st(101)), "the fork went")
        self.assertEqual(sum(1 for i in list(range(100, 108)) + [200] if not _exists(self.d, _st(i))), 6)

    def test_a_running_requests_anchor_beyond_the_cap_stays(self):
        ev = _ev(self.d, max_size=1000 * A)
        ev._anchor_book = ap.BOOK
        ev._ANCHOR_PLAN_TTL_S = 0.0
        self._chain(ev, 8)
        ap.BOOK.pin_live("rid", _h(101))                    # an inner anchor a running request restores from
        _evict_bytes(ev, 10 * A)
        self.assertTrue(_exists(self.d, _st(101)), "a running request's anchor was evicted by the path cap")

    def test_the_read_path_falls_back_to_the_next_existing_anchor_per_node(self):
        """No grid: after the cap the surviving anchors are the deepest ones; ``_pdflip_aor_fallback`` tries the deepest ANCHOR_FALLBACK_MAX
        (= 4 = the cap) secured ancestors, deepest first, and moves on when the store gives none -- an evicted inner anchor costs one probe, never the
        resume. The restore extent follows the deepest anchor found (state_aligned_extent)."""
        from flliper.srt.managers.pp_admission_congruence import state_aligned_extent
        from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        self.assertEqual(UnifiedRadixCache.ANCHOR_FALLBACK_MAX, ap.DEFAULT_MAX_PER_PATH)
        ev = _ev(self.d, max_size=1000 * A)
        ev._anchor_book = ap.BOOK
        ev._ANCHOR_PLAN_TTL_S = 0.0
        self._chain(ev, 8)
        _evict_bytes(ev, 4 * A)
        survivors = [16384 * (i - 99) for i in range(100, 108) if _exists(self.d, _st(i))]
        self.assertEqual(survivors, [16384 * k for k in (5, 6, 7, 8)])
        # the leaf is gone later (past its grace): the next survivor is the resume point
        os.remove(os.path.join(self.d, _st(107) + ".bin"))
        survivors = [d for d in survivors if d != 16384 * 8]
        ext, _r = state_aligned_extent(kv=16384 * 8, anchor=max(survivors), device_len=0, key_depth=16384 * 8)
        self.assertEqual(ext, 16384 * 7)


class TestBookUnits(_FE):
    def test_census_classes_and_excess_plan_and_share_plan(self):
        bk = ap.BOOK
        t0 = 1000.0
        bk.note("r", 16384, None, now=t0 - 10)                  # inner (1 child)
        bk.note("f", 32768, "r", now=t0)                     # fork (2 children)
        bk.note("l1", 49152, "f", now=t0)                    # leaves
        bk.note("l2", 49152, "f", now=t0 + 1)
        bk.note("x", 16384, None, now=t0 + 2000)             # a fresh leaf
        for k in ("r", "f", "l1", "l2", "x"):
            bk.bind_stem(k, k + ".mamba")
        bk.pin_live("rid", "l2")
        c = bk.census(lambda st: 10, now=t0 + 2000.0 + 5)
        self.assertEqual((c["anchors"], c["inner_n"], c["hard_n"], c["evict_leaf_n"]), (5, 1, 1, 1))
        self.assertEqual(c["prot_n"], 2)                     # the fork and the fresh leaf
        self.assertEqual(c["max_path"], 3)
        self.assertEqual(bk.excess_plan(lambda st: True, 3), [], "chains of <= cap need no victim")
        self.assertEqual(bk.excess_plan(lambda st: True, 1), ["r.mamba"], "path r-f-l1 is 3 deep: only the shallowest inner one is over")
        plan = bk.share_plan(lambda st: True, lambda st: 10, 25, now=t0 + 2000.0 + 5)
        self.assertEqual([s for s, _g in plan], ["r.mamba", "l1.mamba", "f.mamba"], "aged first (inner r, aged leaf l1), the fork after; l2 is hard")
        self.assertEqual([g for _s, g in plan], [False, False, True])
        self.assertNotIn("l2.mamba", [s for s, _g in bk.share_plan(lambda st: True, lambda st: 10, 10 ** 9, now=t0 + 10 ** 6)])

    def test_share_parsing(self):
        self.assertEqual(ap.max_share({}), 0.5)
        self.assertEqual(ap.max_share({ap.MAX_SHARE_ENV: "0.25"}), 0.25)
        self.assertEqual(ap.max_share({ap.MAX_SHARE_ENV: "1"}), 0.0)
        self.assertEqual(ap.max_share({ap.MAX_SHARE_ENV: "0"}), 0.0)
        self.assertEqual(ap.max_share({ap.MAX_SHARE_ENV: "junk"}), 0.5)
        self.assertEqual(ap.leaf_grace_s({}), 600.0)
        self.assertEqual(ap.max_per_path({}), 4)


class TestSurplusWhyZero(_FE):
    def test_on_the_16k_grid_no_anchor_is_surplus_by_construction_the_path_cap_takes_them(self):
        """THE CAUSE OF ``surplus_picked=0``: a grid anchor's removal always opens 2 x SPACING > SPACING."""
        bk = ap.BOOK
        prev = None
        for k in range(1, 7):
            bk.note("g%d" % k, SP * k, prev, now=1000.0)
            bk.bind_stem("g%d" % k, "g%d.mamba" % k)
            prev = "g%d" % k
        self.assertEqual(sum(1 for k in range(1, 7) if bk.is_surplus("g%d" % k, SP)), 0)
        self.assertIsNone(bk.pick_surplus(lambda st: True, spacing=SP))
        self.assertEqual(bk.excess_plan(lambda st: True, 4), ["g1.mamba", "g2.mamba"], "the rule of the rule does take them")


class TestPolicyHook(_FE):
    def test_a_policy_victim_is_not_written_again_unless_a_claim_asks_for_its_slot(self):
        class Arena:
            slots = 8

            def __init__(self):
                self.gen = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=np.int64)

            def find_slots(self, stems):
                return [(3, 0)] if "x" in stems else []

            def slot_gens_np(self, s):
                return self.gen[np.asarray(s)]

        a = Arena()
        self.assertIsNone(l3s.declined_mask(a, [3], [5]))
        self.assertEqual(l3s.decline_stems(a, ["x"]), 1)
        self.assertEqual(l3s.declined_mask(a, [2, 3], [5, 5]).tolist(), [False, True])
        a.gen[3] = 6                                         # the slot was reused: another page, new again
        self.assertEqual(l3s.declined_mask(a, [3], [6]).tolist(), [False])
        self.assertEqual(l3s.decline_stems(a, ["nope"]), 0)



class TestBootStore(_FE):
    def test_a_store_full_of_aged_anchors_from_earlier_boots_shrinks_stepwise_not_in_one_blow(self):
        """Pflicht 4: 40 aged leaf anchors (earlier boots, 0.67 of a 60 A cap, share limit 0.5) are in the store at the boot. The stepwise driver takes at
        most 2 per newly written anchor, oldest first, through the evictor only (index, journal, book stay consistent); nothing goes at the boot."""
        t0 = self.t0
        for i in range(1, 41):
            _write(self.d, _st(i), A, t0 + i)
        ev = _ev(self.d, max_size=100 * A)
        ev.max_size_bytes = 60 * A
        ev._anchor_book = ap.BOOK
        ev._ANCHOR_PLAN_TTL_S = 0.0
        for i in range(1, 41):
            _bind(ev, i, 20000 + i, None, t0 + i)
        self.assertEqual(len(ev._lru), 40)
        now = time.time()
        gone = []
        for n in range(1, 7):                                  # six new anchors (each in its grace: never the victim)
            new = _st(500 + n)
            self.assertTrue(ev.reserve(new, A))
            _write(self.d, new, A, now + n)
            _bind(ev, 500 + n, 70000 + n, None, now + n)
            ev.commit(new)
            gone_now = [i for i in range(1, 41) if not _exists(self.d, _st(i))]
            self.assertLessEqual(len(gone_now) - len(gone), 2, "more than the step bound (2) left at one anchor commit: a store-wide delete")
            self.assertEqual(gone_now, list(range(1, len(gone_now) + 1)), "oldest first")
            gone = gone_now
        self.assertEqual(len(gone), 12, "2 per new anchor while the anchors are over the share")
        self.assertTrue(all(_exists(self.d, _st(500 + n)) for n in range(1, 7)), "a new anchor (inside its grace) was taken by the step")
        # index consistency: file <=> LRU entry <=> book record
        on_disk = {n[:-4] for n in os.listdir(self.d) if n.endswith(".bin")}
        self.assertEqual(on_disk, set(ev._lru), "the evictor's index and the directory disagree")
        self.assertTrue(all(_h(i) not in ap.BOOK for i in gone), "an evicted anchor stayed in the book")
        self.assertEqual(ev._anchor_share_evicted, 12)



class TestLiveLines(_FE):
    def _tick(self, name, lines=None):
        if lines is None:
            fe._STATE["t0"] = fe._clock() - 1e6
            lines = fe.tick()
        return [x for x in lines if "name=%s" % name in x]

    def test_the_on_and_blocked_lines_name_the_inputs_and_the_policy_victims(self):
        from flliper.srt.mem_cache.storage.file import lru_file_evictor as lfe

        lfe._P0D_SAID.clear()
        with self.assertLogs("flliper.srt.mem_cache.storage.file.lru_file_evictor", level=logging.INFO) as cm:
            ev = _full_of_leaves(self)
            _evict_bytes(ev, A)
            with mock.patch.dict(os.environ, {ap.LEAF_GRACE_ENV: "-1"}):
                ev._anchor_census_note_locked(time.monotonic(), force=True)
            with mock.patch.dict(os.environ, {ap.MAX_SHARE_ENV: "0"}):
                ev._anchor_census_note_locked(time.monotonic(), force=True)
        text = "\n".join(cm.output)
        self.assertRegex(text, r"P0D-ANCHOR ON fn=anchor_policy \(leaf grace 600 s, <= 4 anchors per path, anchors <= 0\.50 of the cap.*"
                               r"anchors=\d+ anchor_gb=[\d.]+ of cap_gb=[\d.]+ share=[\d.]+ protected\(running or touched within the grace\)=\d+/")
        self.assertRegex(text, r"evictable_leaves\(older\)=\d+/[\d.]+ GB .*path_cap_evicted=0 share_evicted=1 leaf_evicted=0")
        self.assertIn("P0D-ANCHOR BLOCKED fn=anchor_policy reason=grace<0", text)
        self.assertIn("P0D-ANCHOR BLOCKED fn=anchor_policy reason=share_off", text)
        self.assertIn("L3ANCHOR POLICY-EVICT n=1 kind=share", text)

    def test_feature_effect_anchor_share_and_young_evictions(self):
        """FEATURE-EFFECT p0d-anchor (Soll: the anchors' share of the cap <= the invariant) and p0d-evict (Soll: 0 files evicted at the age of <= 2 s)."""
        ev = _full_of_leaves(self)                              # 12 A of anchors in a 10 A cap: 1.2, evictable ones exist
        ev._anchor_census_note_locked(time.monotonic(), force=True)
        line = self._tick("p0d-anchor")[0]
        self.assertIn("verdict=IMPL_GAP", line)                 # over the invariant with evictable anchors left
        self.assertRegex(line, r"evictable_leaves=12 ")
        _evict_bytes(ev, 7 * A)                                 # the invariant restored (5 A of anchors left)
        ev._anchor_census_note_locked(time.monotonic(), force=True)
        fe._STATE["t0"] = fe._clock() - 1e6
        lines = fe.tick()                                       # one window closes every feature
        line = self._tick("p0d-anchor", lines)[0]
        self.assertIn("verdict=OK", line)
        self.assertRegex(line, r"share_evicted=7")
        line = self._tick("p0d-evict", lines)[0]
        self.assertIn("verdict=OK", line)                       # 7 files of 14 h age: none younger than 2 s
        self.assertRegex(line, r"evicted=7 young_le2s=0")
        print("LIVE-LINE", line[:300])
        fe.reset_for_tests()
        # the ping-pong victim (the new file) shows as IMPL_GAP
        import tempfile

        with tempfile.TemporaryDirectory() as d2, mock.patch.dict(
                os.environ, {ap.LEAF_GRACE_ENV: "-1", ap.MAX_SHARE_ENV: "0", ap.MAX_PER_PATH_ENV: "0"}):
            for i in range(1, 13):
                _write(d2, _st(i), A, self.t0 + i)
            _write(d2, _kv(900), KV_BYTES, time.time())
            ap.BOOK.__init__()
            ev3 = _ev(d2, max_size=100 * A)
            ev3.max_size_bytes = 10 * A
            ev3._anchor_book = ap.BOOK
            for i in range(1, 13):
                ap.BOOK.note(_h(i), 20000 + i, None, now=self.t0 + i)
                ap.BOOK.bind_stem(_h(i), _st(i))
            _evict_bytes(ev3, KV_BYTES)                         # the 230az state: the new file dies young
        line = self._tick("p0d-evict")[0]
        self.assertIn("verdict=IMPL_GAP", line)
        self.assertRegex(line, r"young_le2s=[1-9]")



class TestCensusCache(_FE):
    def test_the_census_is_computed_once_per_ttl_not_once_per_anchor_commit(self):
        """Review M1: the census (O(B), under the book lock) ran at EVERY anchor commit; it is cached for ``_ANCHOR_PLAN_TTL_S`` and the chain
        walk (``depth``) only runs for the minute line."""
        ev = _full_of_leaves(self, old=30)
        ev._ANCHOR_PLAN_TTL_S = 2.0
        calls = []
        real = ap.AnchorBook.census

        def spy(book, size_of, now=None, depth=True):
            calls.append(depth)
            return real(book, size_of, now, depth)

        with mock.patch.object(ap.AnchorBook, "census", spy):
            t = time.monotonic()
            ev._anchor_census_note_locked(t, force=True)               # computes (with the chain walk: the first / minute line)
            for k in range(50):                                         # 50 anchor commits inside the TTL
                ev._anchor_census_note_locked(t + 0.01 * k)
            self.assertEqual(calls, [True], "the census ran again inside the TTL: %r" % calls)
            ev._anchor_census_note_locked(t + 3.0)                      # past the TTL, the minute line not due: no chain walk
            self.assertEqual(calls, [True, False])
            ev._anchor_census_note_locked(t + 70.0)                     # the minute line is due: the walk once
            self.assertEqual(calls, [True, False, True])

    def test_the_on_line_names_forks_and_max_path(self):
        from flliper.srt.mem_cache.storage.file import lru_file_evictor as lfe

        lfe._P0D_SAID.clear()
        with self.assertLogs("flliper.srt.mem_cache.storage.file.lru_file_evictor", level=logging.INFO) as cm:
            ev = _full_of_leaves(self, old=3)
            for i, d, pv in ((40, 16384, None), (41, 32768, 40), (42, 32768, 40)):   # 40 is a fork of 41 / 42
                _write(self.d, _st(i), A, self.t0)
                _bind(ev, i, d, pv, self.t0)
                ev._lru[_st(i)] = A
            ev._anchor_census_note_locked(time.monotonic(), force=True)
        self.assertRegex("\n".join(cm.output), r"forks=1 max_path=2 ")


class TestLongRunSimulation(_FE):
    """Pflicht 5: many conversations one after another (create, leave, partly return) over a span equal to many hours of agent load -- the clock is a
    simulated one (book time and every grace judgement); the files and the evictor are real."""

    def _run(self, hours=14.0, seed=7, arrival_s=120.0, cap_a=60, env=None):
        rnd = random.Random(seed)
        sim = [self.t0]
        ap.BOOK._clock = lambda: sim[0]
        with mock.patch.dict(os.environ, env or {}):
            ev = _ev(self.d, max_size=10 ** 12)
            ev.max_size_bytes = cap_a * A
            ev._anchor_book = ap.BOOK
            ev._ANCHOR_PLAN_TTL_S = 0.0
            stats = dict(created=0, returns_in_grace=0, return_hits=0, returns_late=0, late_hits=0, running_lost=0, max_share=0.0,
                         max_dir=0, young_evicted=0, cap_breaches=0, kv_written=0, writes_refused=0)
            convs, running, events = [], {}, []
            kvn = [0]
            n_conv = int(hours * 3600 / arrival_s)
            for c in range(n_conv):
                events.append((c * arrival_s, "start", c))
            heap = sorted(events)
            i_next = [1000]
            end_anchor = {}

            written_at = {}

            def _gone(stem):
                a = sim[0] - written_at.get(stem, -1e9)
                if a <= 2.0:
                    stats["young_evicted"] += 1

            ev._on_evict = _gone

            def commit(stem, size):
                written_at[stem] = sim[0]
                ok = ev.reserve(stem, size)
                if not ok:
                    stats["writes_refused"] += 1
                    return False
                _write(self.d, stem, size, sim[0])
                ev.commit(stem)
                return True

            def check():
                held = sum(sz for st, sz in ev._lru.items() if ".mamba" in st)
                stats["max_share"] = max(stats["max_share"], held / ev.max_size_bytes)
                stats["max_dir"] = max(stats["max_dir"], ev._directory_bytes_locked() / ev.max_size_bytes)
                for rid, h in list(running.items()):
                    if not _exists(self.d, _st_of[h]):
                        stats["running_lost"] += 1

            _st_of = {}
            queue = list(heap)
            while queue:
                queue.sort()
                t, kind, c = queue.pop(0)
                sim[0] = self.t0 + t
                if kind == "start":
                    stats["created"] += 1
                    convs.append(c)
                    turns = rnd.randint(2, 6)
                    queue.append((t + 1, "turn", (c, 0, turns, None)))
                elif kind == "turn":
                    cid, k, turns, prev = c
                    i = i_next[0]
                    i_next[0] += 1
                    depth = 16384 * (k + 1)
                    if commit(_st(i), A):
                        _bind(ev, i, depth, prev, sim[0])
                        _st_of[_h(i)] = _st(i)
                        # a running request pins its deepest anchor
                        ap.BOOK.pin_live("conv%d" % cid, _h(i))
                        running[cid] = _h(i)
                        end_anchor[cid] = (i, sim[0])
                        # its KV pages (the other files the cap must hold)
                        for _ in range(rnd.randint(3, 7)):
                            kvn[0] += 1
                            if commit(_kv(500000 + kvn[0]), KV_BYTES * 8):
                                stats["kv_written"] += 1
                    queue.append((t + 20, "release", (cid, k, turns, i)))
                elif kind == "release":
                    cid, k, turns, i = c
                    ap.BOOK.release_live("conv%d" % cid)
                    running.pop(cid, None)
                    if k + 1 < turns:
                        queue.append((t + rnd.uniform(5, 60), "turn", (cid, k + 1, turns, i)))
                    else:
                        # the conversation is left; with 35 % it returns -- a third inside the grace, the rest hours later
                        if rnd.random() < 0.35:
                            gap = rnd.uniform(30, GRACE - 30) if rnd.random() < 0.5 else rnd.uniform(GRACE + 600, 4 * 3600)
                            queue.append((t + gap, "return", (cid, gap < GRACE)))
                elif kind == "return":
                    cid, inside = c
                    i, _tt = end_anchor[cid]
                    present = _exists(self.d, _st(i))
                    if inside:
                        stats["returns_in_grace"] += 1
                        stats["return_hits"] += int(present)
                    else:
                        stats["returns_late"] += 1
                        stats["late_hits"] += int(present)
                    if present:
                        ev.touch(_st(i), os.path.join(self.d, _st(i) + ".bin"), mtime=False)
                check()
            stats["ev"] = ev
            return stats

    def test_14_hours_of_agent_load_hold_the_invariant_lose_no_running_anchor_and_every_return_in_grace_hits(self):
        s = self._run()
        ev = s.pop("ev")
        self.assertGreater(s["created"], 300)
        self.assertEqual(s["running_lost"], 0, "an anchor of a RUNNING request was evicted: %s" % s)
        self.assertLessEqual(s["max_share"], ap.DEFAULT_MAX_SHARE + 1.5 * A / ev.max_size_bytes,
                             "the anchors left the invariant (share of the cap): %s" % s)
        self.assertLessEqual(s["young_evicted"], 2, "files died at the age of <= 2 s although aged anchors existed: %s" % s)
        self.assertLessEqual(s["max_dir"], 1.0 + 1e-9, s)
        self.assertGreater(s["returns_in_grace"], 20)
        self.assertEqual(s["return_hits"], s["returns_in_grace"], "a return inside the grace found no end anchor: %s" % s)
        self.assertGreater(ev._anchor_share_evicted + ev._anchor_excess_evicted, 50, "the policy never acted over 14 h: %s" % s)
        self.assertEqual(s["writes_refused"], 0, s)
        # the store is bounded by the cap, not by the anchors: new KV pages were never starved
        self.assertGreater(s["kv_written"], 1000)

    def test_without_the_rule_the_store_fills_with_anchors_and_young_files_die(self):
        """The 230az state reproduced by the switches: grace unbounded, share and path cap off."""
        env = {ap.LEAF_GRACE_ENV: "-1", ap.MAX_SHARE_ENV: "0", ap.MAX_PER_PATH_ENV: "0"}
        s = self._run(hours=6.0, env=env)
        ev = s.pop("ev")
        self.assertGreater(s["max_share"], 0.75, "red side: anchors must fill the store without the rule: %s" % s)
        self.assertGreater(s["young_evicted"], 20, "red side: young files must die without the rule: %s" % s)
        self.assertGreater(ev._anchor_leaf_evicted, 0)



if __name__ == "__main__":
    unittest.main()
