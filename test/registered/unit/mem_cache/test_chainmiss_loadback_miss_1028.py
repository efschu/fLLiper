"""CHAINMISS (NF Form B 28.10., boot ..._1028_075310.D.log line 88786).

TP0 died in ``load_back`` -> ``_1424_verify_load_chain`` -> ``verify_load_chain``:
``ArenaChainMismatch: #1424 CHAIN MISMATCH node=607 page=0 of 64 bad=64: key slot -1 (state 0)``.
Root: ``K12 A2-ORPHAN DIRECT-ACK node=607 orphaned_pages=64`` -- the write lost its key,
all 64 rows orphaned -- and NO ``K12 A2-ORPHAN REPUBLISH`` followed (the release returns silently while a
host lock is held or the device copy is gone). Node 607 kept a host value no COMPLETE slot proves; once its
device copy went, the match counted it as a host hit and the load proof refused it uncaught (Form B is not
group P, so ``retreat_chain_mismatch`` returned None and the scheduler re-raised).

(a) the refused load is a cache MISS on a local tree (pp 1, attention-reduce world 1): False from
    ``load_back``, host lock unwound, chain marked, counter + WARN.
(b) an orphan the republish could not release is marked; a match whose host part crosses a marked host
    value is cut to its device part (no host hit).
Group replicas (pp > 1 or TP attention world > 1) keep the old named stop.
"""

import types
import unittest
from unittest import mock

import torch

from flliper.srt.mem_cache.pool_host.arena_pool import ArenaChainMismatch
from flliper.srt.mem_cache.unified_radix_cache import BASE_COMPONENT_TYPE, UnifiedRadixCache as URC


def _node(nid, parent=None, value=None, host_value=None, evicted=False):
    cd = types.SimpleNamespace(value=value, host_value=host_value, host_lock_ref=0)
    return types.SimpleNamespace(id=nid, parent=parent, component_data={BASE_COMPONENT_TYPE: cd},
                                 evicted=evicted, children={})


def _chain():
    root = _node(0)
    dev = _node(587, parent=root, value=torch.arange(4))
    n607 = _node(607, parent=dev, host_value=torch.arange(4096), evicted=True)
    n608 = _node(608, parent=n607, host_value=torch.arange(4096, 8192), evicted=True)
    return root, dev, n607, n608


class _Lock:
    def to_dec_params(self):
        return "dec"


def _fake_tree(nodes, pp_size=1, attn_world=1):
    calls = types.SimpleNamespace(host_dec=0, lock_inc=0)
    kv_xfer = types.SimpleNamespace(nodes_to_load=list(nodes), host_indices=torch.arange(64))

    def verify(kv_xfer, req=None):
        raise ArenaChainMismatch(
            "#1424 CHAIN MISMATCH node=607 page=0 of 64 bad=64: key slot -1 (state 0), rows 4543808..4543808 "
            "-- the page key names no COMPLETE slot, so the rows cannot be proven -- the load is refused",
            page=0, node=nodes[0], node_page=0)

    def dec_host(node, params):
        calls.host_dec += 1

    def inc_lock(node):
        calls.lock_inc += 1
        raise AssertionError("device lock must never be taken after a refused chain")

    comp = types.SimpleNamespace(build_hicache_transfers=lambda node, phase, **kw: [kv_xfer])
    tree = types.SimpleNamespace(
        cache_controller=object(), pp_size=pp_size, _attn_reduce_world=lambda: attn_world,
        inc_host_lock_ref=lambda node: _Lock(), dec_host_lock_ref=dec_host, inc_lock_ref=inc_lock,
        components={BASE_COMPONENT_TYPE: comp}, _1424_verify_load_chain=verify,
    )
    tree._chainmiss_to_miss = lambda *a: URC._chainmiss_to_miss(tree, *a)
    tree._chainmiss_cut_match = lambda *a: URC._chainmiss_cut_match(tree, *a)
    return tree, calls


class TestChainMissA(unittest.TestCase):
    def test_refused_chain_is_a_miss_not_a_death(self):
        _, dev, n607, n608 = _chain()
        tree, calls = _fake_tree([n607, n608])
        req = types.SimpleNamespace(rid="19e3334e")
        with self.assertLogs("flliper.srt.mem_cache.unified_radix_cache", level="WARNING") as cm:
            ok = URC.load_back(tree, n608, req=req)
        self.assertIs(ok, False)
        self.assertEqual(calls.host_dec, 1, "host lock unwound exactly once")
        self.assertEqual(calls.lock_inc, 0)
        self.assertTrue(any("CHAINMISS LOADBACK-MISS" in m and "node=607" in m for m in cm.output))
        self.assertEqual(tree._chainmiss_counts["loadback_miss"], 1)
        # the unproven host values are marked; the next match is cut to its device part
        self.assertTrue(URC._chainmiss_is_bad(n607) and URC._chainmiss_is_bad(n608))
        self.assertIs(tree._chainmiss_cut_match(n608, dev), dev)

    def test_init_load_back_returns_the_device_prefix_for_recompute(self):
        _, dev, n607, n608 = _chain()
        tree, _ = _fake_tree([n607, n608])
        tree.load_back = lambda node, quota, req=None: URC.load_back(tree, node, quota, req=req)
        tree._empty_match_result = types.SimpleNamespace(device_indices=torch.empty(0, dtype=torch.int64))
        req = types.SimpleNamespace(rid="r", last_node=dev, swa_host_hit_length=0, mamba_host_hit_length=0)
        params = types.SimpleNamespace(best_match_node=n608, mem_quota=None, req=req, host_hit_length=8192)
        idx, last = URC.init_load_back(tree, params)
        self.assertEqual(int(idx.numel()), 0)
        self.assertIs(last, dev)

    def test_group_replica_keeps_the_named_stop(self):
        for pp, aw in ((2, 1), (1, 3)):
            _, _, n607, n608 = _chain()
            tree, calls = _fake_tree([n607, n608], pp_size=pp, attn_world=aw)
            with self.assertRaises(ArenaChainMismatch):
                URC.load_back(tree, n608, req=None)
            self.assertEqual(calls.host_dec, 1)
            self.assertFalse(URC._chainmiss_is_bad(n607))

    def test_mutant_catch_removed_dies(self):
        """MUTANT: with the miss conversion neutralised the repro dies exactly as the boot did."""
        _, _, n607, n608 = _chain()
        tree, _ = _fake_tree([n607, n608])
        with mock.patch.object(URC, "_chainmiss_to_miss", lambda *a, **k: False):
            with self.assertRaises(ArenaChainMismatch):
                URC.load_back(tree, n608, req=None)

    def test_other_exceptions_still_propagate(self):
        _, _, n607, n608 = _chain()
        tree, calls = _fake_tree([n607, n608])

        def boom(kv_xfer, req=None):
            raise RuntimeError("not a chain refusal")

        tree._1424_verify_load_chain = boom
        with self.assertRaises(RuntimeError):
            URC.load_back(tree, n608, req=None)
        self.assertEqual(calls.host_dec, 1)


class TestChainMissB(unittest.TestCase):
    def _k12_tree(self):
        tree = types.SimpleNamespace(pp_size=1, _attn_reduce_world=lambda: 1,
                                     _pdflip_release_chain_piece_host=lambda node: None)  # release cannot run
        tree._chainmiss_cut_match = lambda *a: URC._chainmiss_cut_match(tree, *a)
        return tree

    def test_unreleased_orphan_is_never_a_host_hit(self):
        _, dev, n607, n608 = _chain()
        tree = self._k12_tree()
        with mock.patch.object(URC, "_pdflip_l3_present_strict", staticmethod(lambda: True)):
            with self.assertLogs("flliper.srt.mem_cache.unified_radix_cache", level="WARNING") as cm:
                URC._k12_direct_l3_verdict(tree, n607, 64)
        self.assertTrue(any("CHAINMISS ORPHAN-UNPROVEN node=607" in m for m in cm.output))
        self.assertTrue(URC._chainmiss_is_bad(n607))
        # the boot's match: device 587, host 607..608 -> cut to the device part
        self.assertIs(tree._chainmiss_cut_match(n608, dev), dev)
        self.assertEqual(tree._chainmiss_counts["match_cut"], 1)

    def test_match_post_processor_reports_no_host_hit_past_the_orphan(self):
        _, dev, n607, n608 = _chain()
        URC._chainmiss_mark_bad(n607)
        tree = self._k12_tree()
        tree.cache_controller = object()
        base = types.SimpleNamespace(component_type=BASE_COMPONENT_TYPE,
                                     finalize_match_result=lambda result, **kw: result)
        tree._components_tuple = (base,)
        tree._empty_match_result = types.SimpleNamespace(device_indices=torch.empty(0, dtype=torch.int64))
        tree._state_anchor_depth = lambda node: 0
        res = URC._match_post_processor(tree, None, [], n608, dev, 0)
        self.assertIs(res.best_match_node, dev)
        self.assertIs(res.last_host_node, dev)

    def test_fresh_host_value_is_not_marked(self):
        _, dev, n607, n608 = _chain()
        URC._chainmiss_mark_bad(n607)
        n607.component_data[BASE_COMPONENT_TYPE].host_value = torch.arange(10)  # republished: a fresh copy
        tree = self._k12_tree()
        self.assertIs(tree._chainmiss_cut_match(n608, dev), n608)

    def test_unmarked_match_untouched(self):
        _, dev, n607, n608 = _chain()
        tree = self._k12_tree()
        self.assertIs(tree._chainmiss_cut_match(n608, dev), n608)
        self.assertIs(tree._chainmiss_cut_match(dev, dev), dev)

    def test_cut_is_rank_local_only_on_a_local_tree(self):
        _, dev, n607, n608 = _chain()
        URC._chainmiss_mark_bad(n607)
        tree = self._k12_tree()
        tree._attn_reduce_world = lambda: 3
        self.assertIs(tree._chainmiss_cut_match(n608, dev), n608)

    def test_mutant_no_match_cut_counts_the_orphan(self):
        """MUTANT: without the cut the orphan's host value would be matched (the boot's death path)."""
        _, dev, n607, n608 = _chain()
        URC._chainmiss_mark_bad(n607)
        tree = self._k12_tree()
        with mock.patch.object(URC, "_chainmiss_is_bad", staticmethod(lambda n: False)):
            self.assertIs(tree._chainmiss_cut_match(n608, dev), n608)


if __name__ == "__main__":
    unittest.main()
