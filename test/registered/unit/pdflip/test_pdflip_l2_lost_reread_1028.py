"""L2-LOST REREAD (formb145, 28.10.): a queued request whose L2 chain was spilled while it waited reads it back
from L3 before admission instead of recomputing it.

Metal (formb145 bd5bc7a8ae, D TP0, boot ..._1028_122123.D.log), rid 16587db5:
  intake read 114880 tokens L3 -> L2, ``#1040 EXTENT STATE-ALIGN kv=173824 anchor_depth=173824``
  ``W3-HOST-LEAF SPILL released_pages=2524 l3=on_disk:2524`` (room for another load-back)
  ``D-ADMIT-REFUSED ... uncached=155736`` (match fell to the 18944-token system prefix)
  ``#988 LOADBACK ... prefix moved to 18944`` -> 155736 tokens recomputed, every page on L3.
Red on bd5bc7a8a (no re-read exists: the module and the scheduler hook are absent), green after.
"""

import inspect
import os
import types
import unittest
from unittest import mock

from flliper.srt.pdflip import l2_lost_reread as l2l

RID = "16587db50d5946f2a6b39f97f19712d6"


def _req(reach, rid=RID):
    return types.SimpleNamespace(rid=rid, num_matched_prefix_tokens=reach, prefetch_deferred=None)


def _sched(queue, world=1, pp=1):
    calls = []
    tree = types.SimpleNamespace(ongoing_prefetch={}, _attn_reduce_world=lambda: world)

    def _prefetch(req):
        calls.append(req.rid)
        tree.ongoing_prefetch[req.rid] = object()   # the read registers, as at intake
        return "issued"

    s = types.SimpleNamespace(
        enable_hicache_storage=True, waiting_queue=queue, chunked_req=None, tree_cache=tree,
        ps=types.SimpleNamespace(pp_size=pp), _prefetch_kvcache=_prefetch,
        _apply_prefetch_deferral=lambda req, verdict, site: None)
    return s, tree, calls


class _Env(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ, {l2l.ENV: "1", l2l.MIN_TOKENS_ENV: "2048", l2l.MAX_ENV: "4"})
        p.start()
        self.addCleanup(p.stop)
        l2l._n_scope = 0


class TestMetalReplay(_Env):
    def test_spilled_chain_is_reread_before_admission(self):
        r = _req(173824)
        s, tree, calls = _sched([r])
        self.assertEqual(l2l.scan(s), frozenset())            # Whole context reachable
        r.num_matched_prefix_tokens = 18944                    # Spill -> match
        self.assertEqual(l2l.scan(s), frozenset({RID}))       # re-read issued, admission skips it this pass
        self.assertEqual(calls, [RID])
        self.assertEqual(l2l.scan(s), frozenset())            # read in flight: not issued twice
        tree.ongoing_prefetch.clear()
        r.num_matched_prefix_tokens = 173824                   # landed: the match is whole again
        self.assertEqual(l2l.scan(s), frozenset())
        self.assertEqual(calls, [RID])

    def test_a_second_spill_is_a_second_loss_event(self):
        r = _req(173824)
        s, tree, calls = _sched([r])
        l2l.scan(s)
        r.num_matched_prefix_tokens = 18944
        l2l.scan(s)
        tree.ongoing_prefetch.clear()
        r.num_matched_prefix_tokens = 173824
        l2l.scan(s)
        r.num_matched_prefix_tokens = 18944
        self.assertEqual(l2l.scan(s), frozenset({RID}))
        self.assertEqual(calls, [RID, RID])

    def test_a_store_that_does_not_hold_it_ends_after_one_read(self):
        r = _req(173824)
        s, tree, calls = _sched([r])
        l2l.scan(s)
        r.num_matched_prefix_tokens = 18944
        l2l.scan(s)
        tree.ongoing_prefetch.clear()                          # landed short: the match stays short
        for _ in range(10):
            self.assertEqual(l2l.scan(s), frozenset())
        self.assertEqual(calls, [RID])

    def test_cascade_twin_request_is_reread_too(self):
        # 16587db5's recompute spilled 9869a915's 155392-token chain (W3-HOST-LEAF SPILL 2182 pages)
        a, b = _req(173824), _req(155392, rid="9869a91584de47aab067e3c7974d30b6")
        s, _tree, calls = _sched([a, b])
        l2l.scan(s)
        a.num_matched_prefix_tokens = 18944
        b.num_matched_prefix_tokens = 18944
        self.assertEqual(l2l.scan(s), frozenset({a.rid, b.rid}))
        self.assertEqual(calls, [a.rid, b.rid])


class TestBounds(_Env):
    def test_small_drop_is_recomputed(self):
        r = _req(135616)
        s, _t, calls = _sched([r])
        l2l.scan(s)
        r.num_matched_prefix_tokens = 135488                   # one page (658b5c8a): not worth a read
        self.assertEqual(l2l.scan(s), frozenset())
        self.assertEqual(calls, [])

    def test_bounded_per_request(self):
        r = _req(173824)
        s, tree, calls = _sched([r])
        for _ in range(10):
            r.num_matched_prefix_tokens = 173824
            tree.ongoing_prefetch.clear()
            l2l.scan(s)
            r.num_matched_prefix_tokens = 18944
            l2l.scan(s)
        self.assertEqual(len(calls), 4)

    def test_group_forms_are_named_not_read(self):
        for world, pp in ((3, 1), (1, 3)):
            r = _req(173824)
            s, _t, calls = _sched([r], world=world, pp=pp)
            l2l.scan(s)
            r.num_matched_prefix_tokens = 18944
            with self.assertLogs(l2l.logger, "INFO") as cm:
                self.assertEqual(l2l.scan(s), frozenset())
            self.assertIn("kind=scope", cm.output[0])
            self.assertEqual(calls, [])

    def test_off_switch(self):
        with mock.patch.dict(os.environ, {l2l.ENV: "0"}):
            r = _req(173824)
            s, _t, calls = _sched([r])
            l2l.scan(s)
            r.num_matched_prefix_tokens = 18944
            self.assertEqual(l2l.scan(s), frozenset())
            self.assertEqual(calls, [])

    def test_default_is_on(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(l2l.ENV, None)
            self.assertTrue(l2l.enabled())

    def test_chunked_marked_or_reading_requests_are_left_to_their_read(self):
        r1, r2, r3 = _req(173824, "c"), _req(173824, "d"), _req(173824, "f")
        s, tree, calls = _sched([r1, r2, r3])
        l2l.scan(s)
        s.chunked_req = r1
        r2.prefetch_deferred = "rate_limited"
        tree.ongoing_prefetch["f"] = object()
        for r in (r1, r2, r3):
            r.num_matched_prefix_tokens = 18944
        self.assertEqual(l2l.scan(s), frozenset())
        self.assertEqual(calls, [])

    def test_a_deferred_reread_is_skipped_too(self):
        r = _req(173824)
        s, _t, calls = _sched([r])
        s._prefetch_kvcache = lambda req: (calls.append(req.rid), "declined:rate_limited")[1]

        def _apply(req, verdict, site):
            req.prefetch_deferred = "rate_limited"
            return "deferred"

        s._apply_prefetch_deferral = _apply
        l2l.scan(s)
        r.num_matched_prefix_tokens = 18944
        self.assertEqual(l2l.scan(s), frozenset({RID}))


class TestSchedulerWiring(unittest.TestCase):
    def test_scan_runs_after_the_match_and_the_loop_skips_its_rids(self):
        from flliper.srt.managers.scheduler import Scheduler

        src = inspect.getsource(Scheduler._get_new_batch_prefill_raw)
        i_match = src.index("self.policy.calc_priority(self.waiting_queue")
        i_scan = src.index("_pdflip_l2_lost.scan(self)")
        i_loop = src.index("for req in self.waiting_queue:")
        i_skip = src.index("_note_skip(_pdflip_l2_lost.SKIP_KIND, req.rid)")
        i_hold = src.index("self._admission_held_for_deferred_prefetch(req)")
        self.assertLess(i_match, i_scan)
        self.assertLess(i_scan, i_loop)
        self.assertLess(i_loop, i_skip)
        self.assertLess(i_skip, i_hold)


if __name__ == "__main__":
    unittest.main()
