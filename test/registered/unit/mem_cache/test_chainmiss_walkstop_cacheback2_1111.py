"""formhp-cacheback2-1111 (hf6a boot ..._a83b354726_1111_190103.D.log): ONE unproven node deep in a long host chain cost the whole chain.

``CHAINMISS ORPHAN-UNPROVEN node=572`` sat at depth 116736 (256 tokens) of a ~119k-token chain: the old cut returned the match to the DEVICE end
(``MATCH-CENSUS-DEEP reached=21120 accepted=12096``), 107k tokens were recomputed although the host chain up to 116736 was proven. The walk now ends in front
of an unproven host-only node (the precedent: a ``_nan_poisoned`` node), so the deepest accepted node ABOVE it is the match.

Real UnifiedRadixCache (FULL + MAMBA, CPU) from the shared hybrid builder; chunks 3..6 are made host-only (value None, host rows).
"""
from __future__ import annotations

import importlib.util
import os
from array import array
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC  # noqa: E402

_B = os.path.join(os.path.dirname(__file__), "_hybrid_tree_builder.py")
_spec = importlib.util.spec_from_file_location("_t_build_walkstop_cb2", _B)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
FULL = ComponentType.FULL
CH = 64


def _tree(host_from=2):
    cache, pool, kalloc = T._build()
    toks = list(range(1000, 1000 + 6 * CH))
    for k in range(1, 7):
        slot = pool.mamba_allocator.alloc(1)
        n = k * CH
        cache.insert(InsertParams(key=RadixKey(array("q", toks[:n])), value=kalloc.alloc(n), mamba_value=slot.reshape(1)))
    nodes, n = [], cache.root_node
    while n.children:
        n = list(n.children.values())[0]
        nodes.append(n)
    cache.cache_controller = SimpleNamespace()   # HiCache mode: host-backed nodes are match boundaries
    for x in nodes[host_from:]:
        cd = x.component_data[FULL]
        cd.host_value = torch.arange(len(x.key))
        cd.value = None
    return cache, nodes, toks


def _match(cache, toks):
    return cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", toks))))


def test_unmarked_chain_matches_to_its_end():
    cache, nodes, toks = _tree()
    r = _match(cache, toks)
    assert r.best_match_node is nodes[5] and r.host_hit_length == 4 * CH


def test_an_unproven_node_deep_in_the_chain_keeps_the_proven_chain_above_it():
    """RED before formhp-cacheback2-1111: the match fell back to the device end (host_hit 0)."""
    cache, nodes, toks = _tree()
    URC._chainmiss_mark_bad(nodes[4])           # chunk 5 of 6
    r = _match(cache, toks)
    assert r.best_match_node is nodes[3], "the walk ends in front of the unproven node: chunk 4 is the match"
    assert r.host_hit_length == 2 * CH, "chunks 3 and 4 stay a host hit"
    assert len(r.device_indices) == 2 * CH
    assert cache._chainmiss_counts["walk_stop"] == 1


def test_an_unproven_first_host_node_leaves_the_device_part_only():
    cache, nodes, toks = _tree()
    URC._chainmiss_mark_bad(nodes[2])
    r = _match(cache, toks)
    assert r.best_match_node is nodes[1] and r.host_hit_length == 0


def test_a_mark_on_a_node_with_a_device_copy_does_not_stop_the_walk():
    cache, nodes, toks = _tree(host_from=4)
    URC._chainmiss_mark_bad(nodes[1])           # chunk 2 is on the device: its host value is irrelevant
    nodes[1].component_data[FULL].host_value = nodes[1].component_data[FULL].host_value  # keep the object the mark names
    r = _match(cache, toks)
    assert r.best_match_node is nodes[5]


def test_group_replica_keeps_the_old_behaviour():
    cache, nodes, toks = _tree()
    URC._chainmiss_mark_bad(nodes[4])
    cache.pp_size = 2
    r = _match(cache, toks)
    assert r.best_match_node is nodes[5], "no rank-local edit on a replica: the old named stop stays"
    assert "walk_stop" not in getattr(cache, "_chainmiss_counts", {})


def test_no_proof_runs_in_the_match_however_often_the_node_is_hit(monkeypatch):
    """Nothing re-checks a marked node by polling: the match only READS the mark."""
    cache, nodes, toks = _tree()
    URC._chainmiss_mark_bad(nodes[4])
    from flliper.srt.mem_cache.pool_host import arena_pool as ap

    calls = {"n": 0}
    real = ap.verify_load_chain

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(ap, "verify_load_chain", counting)
    for _ in range(50):
        assert _match(cache, toks).best_match_node is nodes[3]
    assert calls["n"] == 0


def test_a_marked_node_under_a_node_without_an_anchor_matches_at_the_last_anchor_above():
    """Review: the walk stops in front of the marked node, but the match is the deepest node the validators ACCEPT -- the node above the
    marked one has no mamba state, so the match is the last anchor above it (chunk 3), not the parent."""
    cache, nodes, toks = _tree()
    mamba = ComponentType.MAMBA
    nodes[3].component_data[mamba].value = None
    nodes[3].component_data[mamba].host_value = None
    URC._chainmiss_mark_bad(nodes[4])
    r = _match(cache, toks)
    assert r.best_match_node is nodes[2], "the last node with a state above the marked node"
    assert r.host_hit_length == CH


def test_a_split_keeps_the_mark_on_both_halves():
    """Review (pre-existing gap): a split clones host_value, the identity mark would be lost with the old object."""
    cache, nodes, toks = _tree()
    URC._chainmiss_mark_bad(nodes[4])
    child = nodes[4]
    upper = cache._split_node(child.key, child, 32)
    assert URC._chainmiss_is_bad(upper) and URC._chainmiss_is_bad(child)
    assert not URC._chainmiss_is_bad(nodes[3]) and not URC._chainmiss_is_bad(nodes[5])
