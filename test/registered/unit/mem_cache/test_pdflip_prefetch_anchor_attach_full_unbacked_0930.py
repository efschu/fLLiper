"""PREFETCH-ANCHOR-ATTACH without full host (NF y5h 30.09., rc12z30y5h, a54a22e54d).

The metal chain (D log ..._a54a22e54d_0930_201824, TP1/TP2, Form-A-Worker):
* ``PDFLIP PREFETCH-ANCHOR-ATTACH n=6 node=540 depth=24320`` -- the
  store read of pdflip-32-82 (``matched=24320 loaded=0``) already found its whole
  span in the tree (device KV, NO full-host copy), and d5d75f328a attached
  the read mamba anchor as host_value to the end node.
* ATTACH fires exactly when ``_insert_helper_host`` names no
  ``inserted_host_node`` -- in other words exactly when the end node has NO
  full-host copy. So every ATTACH wrote "aux host without full host".
  So far the next safeguard healed that (PUBLISH-SWEEP -> write_backup sets
  Full.host_value); at the end of the boot the sweep refused the node
  (``unbacked=1 issued=0 refused=1``), and the idle check killed TP1/TP2:
  ``Sanity check FAILED (1 violations across 45 nodes): node 540 mamba host
  present but Full.host_value=None``.

Now: ATTACH only attaches the anchor to a node with a full-host copy. If
the end node has none, it takes over the KV rows that the same read
delivered for exactly its span (so far they were released as "already in the tree");
the caller then does not release these rows. If that does not work (write_through
and the parent node without a host copy, no rows), the anchor is rejected
and returned to the pool, with ``PDFLIP PREFETCH-ANCHOR-ATTACH dropped``.
Additionally the net in the eviction funnel: if the full-host copy leaves a
node, its aux-host states go first.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import (  # noqa: E402
    ComponentType,
    EvictLayer,
)

_spec = importlib.util.spec_from_file_location(
    "_t_attach_aa", os.path.join(os.path.dirname(__file__), "test_pdflip_prefetch_anchor_attach_0930.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)
MC = ComponentType.MAMBA
FULL = ComponentType.FULL


class _CtlWT(A._Ctl):
    write_policy = "write_through"


def _two_node_path(ctl_cls=A._Ctl):
    """Device path of two nodes (64 + 64 tokens), no state, no host copy."""
    cache, pool, toks = A._device_path(64, anchor=None)
    from flliper.srt.mem_cache.base_prefix_cache import InsertParams

    toks2 = toks + list(range(7000, 7064))
    kalloc = cache.token_to_kv_pool_allocator
    cache.insert(InsertParams(key=RadixKey(array("q", toks2)), value=torch.cat(
        [cache.root_node.children[next(iter(cache.root_node.children))].component_data[FULL].value,
         kalloc.alloc(64)])))
    cache.cache_controller = ctl_cls()
    return cache, pool, toks2


def test_y5h_attach_on_a_node_without_full_host_keeps_the_tree_law():
    """The metal chain: Read-Span is already in the tree as a Device-Path (without
    Full-Host), ATTACH, then the idle check. On a54a22e54d:
    "node N mamba host present but Full.host_value=None"."""
    cache, pool, toks = A._device_path(128, anchor=None)
    res = A._read_span(cache, toks, 96)
    assert res.inserted_host_node is None and res.matched_end_node is not None
    A._commit(cache, res)
    cache.sanity_check()   # the idle check that killed TP1/TP2
    node = A._node_at(cache, 96)
    assert node.component_data[MC].host_value is not None, "the anchor stays (y5a)"
    assert node.component_data[FULL].host_value is not None, "Aux-Host verlangt Full-Host"


def test_the_node_takes_exactly_its_own_rows_of_the_read():
    """The full-host copy of the end node are the KV rows that the read delivered
    for its span (read rows 10000.., span [0, 96)), and the
    caller does not free exactly these rows."""
    cache, pool, toks = A._device_path(128, anchor=None)
    res = A._read_span(cache, toks, 96)
    A._commit(cache, res)
    node = A._node_at(cache, 96)
    assert node.component_data[FULL].host_value.tolist() == list(range(10000, 10096))
    assert res.anchor_adopted_tokens == 96
    assert cache._prefetch_head_free_to(res) == 0
    assert node.hash_value == ["h%d" % i for i in range(96)]
    assert node.l3_present, "the rows came from the Store"
    assert node in cache.evictable_host_leaves or not cache._is_host_leaf(node)


def test_deeper_end_node_adopts_only_its_own_span_and_the_head_is_released():
    """Read ends in the SECOND node (64 + 32): only the end node [64, 96)
    takes on rows; the head [0, 64) does not belong to the tree and is
    freed as before. write_back: a child with host below a parent node
    without host is allowed (sanity_check only checks that without write_back).
    """
    cache, pool, toks = _two_node_path()
    res = A._read_span(cache, toks, 96)
    A._commit(cache, res)
    node = A._node_at(cache, 96)
    assert node.component_data[FULL].host_value.tolist() == list(range(10064, 10096))
    assert res.anchor_adopted_tokens == 32
    assert cache._prefetch_head_free_to(res) == 64
    assert node.parent.component_data[FULL].host_value is None
    cache.sanity_check()


def test_write_through_with_unbacked_parent_drops_and_releases_the_anchor(caplog):
    """write_through: the parent node without a host copy forbids the takeover
    -> anchor rejected, slot to the pool (append_host_mem_release),
    named row, the tree stays law-abiding."""
    cache, pool, toks = _two_node_path(_CtlWT)
    res = A._read_span(cache, toks, 96)
    with caplog.at_level(logging.INFO):
        A._commit(cache, res)
    node = A._node_at(cache, 96)
    assert node.component_data[MC].host_value is None
    assert node.component_data[FULL].host_value is None
    assert len(cache.cache_controller.released) == 1, "the Mamba-slot goes to the Pool"
    assert int(getattr(res, "anchor_adopted_tokens", 0) or 0) == 0
    assert cache._prefetch_head_free_to(res) == 96
    assert "PDFLIP PREFETCH-ANCHOR-ATTACH dropped" in caplog.text
    assert "why=parent_unbacked" in caplog.text
    cache.sanity_check()


def test_write_through_under_the_root_adopts():
    cache, pool, toks = A._device_path(128, anchor=None)
    cache.cache_controller = _CtlWT()
    res = A._read_span(cache, toks, 96)
    A._commit(cache, res)
    node = A._node_at(cache, 96)
    assert node.component_data[MC].host_value is not None
    assert node.component_data[FULL].host_value is not None
    cache.sanity_check()


def test_no_read_rows_for_the_node_drops(caplog):
    """Without rows of the read for the end node there is no full-host copy:
    rejected, not attached."""
    cache, pool, toks = A._device_path(128, anchor=None)
    res = A._read_span(cache, toks, 96)
    res.matched_end_host_kv = None
    with caplog.at_level(logging.INFO):
        A._commit(cache, res)
    node = A._node_at(cache, 96)
    assert node.component_data[MC].host_value is None
    assert len(cache.cache_controller.released) == 1
    assert "why=no_read_rows" in caplog.text
    cache.sanity_check()


def test_the_next_match_still_resumes_at_the_attached_anchor():
    from flliper.srt.mem_cache.base_prefix_cache import MatchPrefixParams

    cache, pool, toks = A._device_path(128, anchor=None)
    res = A._read_span(cache, toks, 96)
    A._commit(cache, res)
    m = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", toks[:120]))))
    assert m.state_anchor_depth == 96
    assert m.best_match_node is res.matched_end_node


def test_full_host_leaving_a_node_takes_its_aux_host_first(caplog):
    """The net in the funnel: every path that only releases the full-host rows of a
    node (W3-spill, PUBLISH-CHAIN-Release, ...) takes the
    aux-host states along before it -- never an aux-host without a full-host."""
    cache, pool, toks = A._device_path(128, anchor=None)
    res = A._read_span(cache, toks, 96)
    A._commit(cache, res)
    node = A._node_at(cache, 96)
    assert node.component_data[MC].host_value is not None
    base = cache.components[FULL]
    type(cache)._aux_host_with_full_n = 0   # the line is rate-capped per process
    with caplog.at_level(logging.INFO):
        cache._evict_component_and_detach_lru(node, base, target=EvictLayer.HOST, tracker=None)
    cache.evictable_host_leaves.discard(node)
    assert node.component_data[FULL].host_value is None
    assert node.component_data[MC].host_value is None
    assert not cache.host_lru_lists[MC].in_list(node)
    assert "PDFLIP AUX-HOST-WITH-FULL" in caplog.text
    cache.sanity_check()


def test_a_node_that_already_has_a_full_host_copy_keeps_the_old_path():
    """End node WITH full host copy: ``inserted_host_node`` is itself,
    ATTACH does not take hold, the anchor hangs as always, nothing is taken over."""
    cache, pool, toks = A._device_path(128, anchor=None)
    res = A._read_span(cache, toks, 96)
    A._commit(cache, res)
    # second read of the same span: now the node carries a host copy
    cache.cache_controller = A._Ctl()
    node = A._node_at(cache, 96)
    comp = cache.components[MC]
    comp.evict_component(node, target=EvictLayer.HOST)
    cache.host_lru_lists[MC].remove_node(node) if cache.host_lru_lists[MC].in_list(node) else None
    res2 = A._read_span(cache, toks, 96)
    assert res2.inserted_host_node is node
    A._commit(cache, res2)
    assert int(getattr(res2, "anchor_adopted_tokens", 0) or 0) == 0
    assert node.component_data[MC].host_value is not None
    cache.sanity_check()
