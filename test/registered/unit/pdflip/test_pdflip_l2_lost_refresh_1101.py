"""formhp-reachrefresh-1101 (NF 230q, rid 06241861f2144d43): a queued request had reached 346368 tokens of KV at intake; while it waited the tree
dropped that node (``UD-LAST DROP-AFTER dropped_nodes=1 held_tokens=344832``); the request was admitted on match 0 and 346594 tokens were recomputed
although L3 held them. No ``L2-LOST REREAD``: D runs fcfs, ``calc_priority`` does not re-match, ``scan`` read the fields of the intake match and the
admission loop's own re-match comes AFTER ``scan``. ``refresh`` re-matches a waiting request when the tree removed enough tokens since its last match."""
import os
import types
import unittest
from unittest import mock

from flliper.srt.pdflip import l2_lost_reread as l2l

RID = "06241861f2144d438ed6e5fa9fd228b6"


class _Idx(list):
    pass


def _req(reach_dev, host=0, rid=RID):
    return types.SimpleNamespace(rid=rid, prefix_indices=_Idx(range(0)), host_hit_length=host, prefetch_deferred=None, _reach_dev=reach_dev)


def _set(req, reach):
    req.prefix_indices = _Idx(range(reach))
    req.host_hit_length = 0


def _sched(queue, world=1, pp=1):
    calls = []
    tree = types.SimpleNamespace(ongoing_prefetch={}, _attn_reduce_world=lambda: world, _l2l_loss_tokens=0)

    def _prefetch(req):
        calls.append(req.rid)
        tree.ongoing_prefetch[req.rid] = object()
        return "issued"

    s = types.SimpleNamespace(enable_hicache_storage=True, waiting_queue=queue, chunked_req=None, tree_cache=tree, ps=types.SimpleNamespace(pp_size=pp),
                              _prefetch_kvcache=_prefetch, _apply_prefetch_deferral=lambda req, verdict, site: None)
    return s, tree, calls


class _Env(unittest.TestCase):
    def setUp(self):
        for p in (mock.patch.dict(os.environ, {l2l.ENV: "1", l2l.MIN_TOKENS_ENV: "2048", l2l.MAX_ENV: "4", l2l.REFRESH_ENV: "1"}),
                  mock.patch.object(l2l, "REFRESH_MIN_S", 0.0)):
            p.start()
            self.addCleanup(p.stop)
        self.fresh = {}
        pm = mock.patch.object(l2l, "_match", lambda tree, req: _set(req, self.fresh.get(req.rid, 0)))
        pm.start()
        self.addCleanup(pm.stop)


class TestRefresh(_Env):
    def test_a_node_dropped_while_the_request_waits_is_seen_and_reread(self):
        r = _req(0)
        _set(r, 346368)                                   # the intake's match
        s, tree, calls = _sched([r])
        self.assertEqual(l2l.scan(s), frozenset())        # first sight: baseline + high-water mark
        tree._l2l_loss_tokens += 344832                   # UD-LAST DROP-AFTER: the node left the tree
        self.fresh[RID] = 0                               # the fresh match: nothing reachable
        self.assertEqual(l2l.scan(s), frozenset({RID}))   # the store read is re-issued BEFORE the admission loop re-matches
        self.assertEqual(calls, [RID])

    def test_without_the_refresh_the_loss_is_invisible_to_scan_as_on_230q(self):
        r = _req(0)
        _set(r, 346368)
        s, tree, calls = _sched([r])
        l2l.scan(s)
        tree._l2l_loss_tokens += 344832
        self.fresh[RID] = 0
        with mock.patch.dict(os.environ, {l2l.REFRESH_ENV: "0"}):
            self.assertEqual(l2l.scan(s), frozenset())    # the fields still hold the intake match
        self.assertEqual(calls, [])

    def test_a_request_whose_last_reach_was_below_the_threshold_is_never_re_matched(self):
        r = _req(0)
        _set(r, 500)
        s, tree, calls = _sched([r])
        n = []
        with mock.patch.object(l2l, "_match", lambda t, q: n.append(1)):
            l2l.scan(s)
            tree._l2l_loss_tokens += 10 ** 6
            l2l.scan(s)
        self.assertEqual(n, [])

    def test_small_removals_and_the_rate_limit_do_not_re_match(self):
        r = _req(0)
        _set(r, 100000)
        s, tree, calls = _sched([r])
        l2l.scan(s)
        n = []
        with mock.patch.object(l2l, "_match", lambda t, q: n.append(1)):
            tree._l2l_loss_tokens += 1024                 # below the threshold
            l2l.scan(s)
            self.assertEqual(n, [])
            tree._l2l_loss_tokens += 4096
            l2l.scan(s)
            self.assertEqual(len(n), 1)
            tree._l2l_loss_tokens += 4096
            with mock.patch.object(l2l, "REFRESH_MIN_S", 3600.0):
                l2l.scan(s)
            self.assertEqual(len(n), 1)                   # rate-limited

    def test_chunked_marked_reading_and_group_form_requests_are_not_re_matched(self):
        n = []
        with mock.patch.object(l2l, "_match", lambda t, q: n.append(q.rid)):
            for mode in ("chunked", "deferred", "inflight", "scope"):
                r = _req(0, rid=mode)
                _set(r, 50000)
                s, tree, calls = _sched([r], world=2 if mode == "scope" else 1)
                l2l.scan(s)
                tree._l2l_loss_tokens += 10 ** 6
                if mode == "chunked":
                    s.chunked_req = r
                elif mode == "deferred":
                    r.prefetch_deferred = object()
                elif mode == "inflight":
                    tree.ongoing_prefetch[r.rid] = object()
                l2l.scan(s)
        self.assertEqual(n, [])

    def test_a_match_that_raises_leaves_the_old_path(self):
        r = _req(0)
        _set(r, 50000)
        s, tree, calls = _sched([r])
        l2l.scan(s)
        tree._l2l_loss_tokens += 10 ** 6
        with mock.patch.object(l2l, "_match", side_effect=RuntimeError("x")):
            self.assertEqual(l2l.scan(s), frozenset())

    def test_requests_without_match_fields_keep_the_old_behaviour(self):
        r = types.SimpleNamespace(rid="x", num_matched_prefix_tokens=100000, prefetch_deferred=None)
        s, tree, calls = _sched([r])
        tree._l2l_loss_tokens += 10 ** 6
        self.assertEqual(l2l.scan(s), frozenset())


class TestTreeCounter(unittest.TestCase):
    def test_a_node_removed_from_the_real_tree_adds_its_tokens(self):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "mem_cache"))
        import test_pdflip_prefetch_anchor_attach_0930 as A

        cache, pool, toks = A._device_path(n_tokens=128)
        leaf = [x for x in cache._collect_all_nodes() if x is not cache.root_node and not x.children][0]
        before = cache.__dict__.get("_l2l_loss_tokens", 0)
        cache.evictable_device_leaves.discard(leaf)
        cache._remove_leaf_from_parent(leaf)
        self.assertEqual(cache.__dict__["_l2l_loss_tokens"] - before, len(leaf.key))


if __name__ == "__main__":
    unittest.main()
