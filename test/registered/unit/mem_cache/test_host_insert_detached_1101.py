"""formhp-orphan-1101: NF 230p D TP0 rank death ("Sanity check FAILED: H-leaf extra [763] / stale nodes in host_leaves [763] / mamba host LRU
+lru={763}"). The chain: a prefetch's registration node (an un-backed device leaf) is deleted from the tree while the prefetch is in flight
(``LEAF-SET DETACHED node=733 caller=check_prefetch_progress/_insert_helper_host``), the fetched tail is then hung UNDER the detached node
(``INSERT-PLACED reg_node=733 inserted=24000 deepest=763``) and its deepest node is a host leaf / on the mamba host LRU that the tree cannot reach.
Real UnifiedRadixCache (the 0930 builder); the sequence is replayed, the sanity check is the judge."""
from __future__ import annotations

import logging
import os
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt.environ import envs  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import InsertParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402

import test_pdflip_prefetch_anchor_attach_0930 as A  # noqa: E402

T = A.T


def _tree_with_device_leaf(n=128):
    cache, pool, toks = A._device_path(n_tokens=n)
    leaves = [x for x in cache._collect_all_nodes() if x is not cache.root_node and not x.children]
    assert len(leaves) == 1
    return cache, leaves[0], toks


def _host_span(cache, node, toks, n):
    hv = torch.arange(20000, 20000 + n, dtype=torch.int64)
    return cache._insert_helper_host(node, RadixKey(array("q", toks[:n])), hv, ["h%d" % i for i in range(n)])


def _no_orphans(cache):
    reach = set(cache._collect_all_nodes())
    assert cache.evictable_host_leaves <= reach and cache.evictable_device_leaves <= reach
    for lru in list(cache.host_lru_lists.values()):
        ids = {n.id for n in reach}
        assert set(lru.cache.keys()) <= ids


def _detach(cache, node):
    """What the eviction's un-backed drop does to the registration node: out of its parent's children (and the sets)."""
    cache.evictable_device_leaves.discard(node)
    cache.evictable_host_leaves.discard(node)
    cache._remove_leaf_from_parent(node)


def test_a_chain_under_a_detached_registration_node_is_refused_and_the_tree_stays_sane(caplog):
    cache, reg, toks = _tree_with_device_leaf()
    _detach(cache, reg)
    tail = [900000 + i for i in range(256)]
    with caplog.at_level(logging.WARNING):
        res = _host_span(cache, reg, tail, 256)
    assert res.host_span_unclaimed and res.inserted_host_node is None and res.prefix_len == 0
    assert any("HOST-INSERT-DETACHED" in r.getMessage() and "start=%s" % reg.id in r.getMessage() for r in caplog.records)
    assert not reg.children                                    # nothing hung under the detached node
    _no_orphans(cache)                                         # what the idle sanity_check judged on 230p: no unreachable host leaf / LRU entry


def test_b_the_unguarded_path_reproduces_the_230p_orphan(caplog):
    """The mutant: with the guard off the replay IS the 230p shape (an unreachable host leaf), so the test above is not vacuous."""
    cache, reg, toks = _tree_with_device_leaf()
    _detach(cache, reg)
    tail = [900000 + i for i in range(256)]
    with envs.FLLIPER_PDFLIP_HOST_INSERT_DETACHED_GUARD.override(False):
        res = _host_span(cache, reg, tail, 256)
    assert res.inserted_host_node is not None
    reach = set(cache._collect_all_nodes())
    assert res.inserted_host_node not in reach and res.inserted_host_node in cache.evictable_host_leaves
    try:
        cache.sanity_check()
    except AssertionError as e:
        assert "stale nodes in host_leaves" in str(e) or "H-leaf extra" in str(e)
    else:
        raise AssertionError("the orphan chain must trip the sanity check")


def test_c_an_attached_node_and_the_root_still_take_host_inserts():
    cache, reg, toks = _tree_with_device_leaf()
    res = _host_span(cache, reg, [800000 + i for i in range(128)], 128)       # attached registration node: as before
    assert res.inserted_host_node is not None and res.inserted_host_node in cache._collect_all_nodes()
    res2 = _host_span(cache, cache.root_node, [700000 + i for i in range(128)], 128)   # the root is never "detached"
    assert res2.inserted_host_node is not None
    _no_orphans(cache)


def test_d_a_detached_ANCESTOR_counts_too():
    cache, reg, toks = _tree_with_device_leaf(256)
    child = _host_span(cache, reg, [800000 + i for i in range(128)], 128).inserted_host_node
    assert child is not None
    # the parent leaves the tree with its subtree (the child below it is not detached itself, only unreachable)
    cache.evictable_device_leaves.discard(reg)
    cache._remove_leaf_from_parent(reg)
    assert type(cache)._chain_detached_node(cache, child) is reg
    res = _host_span(cache, child, [600000 + i for i in range(128)], 128)
    assert res.host_span_unclaimed and res.inserted_host_node is None


def test_e_an_unbacked_device_leaf_under_a_host_lock_is_no_d_leaf_until_the_unlock():
    """Befund 4: the prefetch's registration node (un-backed, host-locked) must not be a D-leaf the eviction can DELETE."""
    cache, reg, toks = _tree_with_device_leaf()
    assert not reg.backuped and cache._is_device_leaf(reg)
    for cd in reg.component_data:
        cd.host_lock_ref = 1
    assert not cache._is_device_leaf(reg)
    with envs.FLLIPER_PDFLIP_DEVLEAF_HOSTLOCK.override(False):                      # Notaus: as before
        assert cache._is_device_leaf(reg)
    for cd in reg.component_data:
        cd.host_lock_ref = 0
    assert cache._is_device_leaf(reg)                                                # the unlock files it again


def test_f_a_host_locked_unbacked_node_is_booked_as_blocked_in_the_deliverable_count_and_released_on_unlock():
    """Review follow-up (a): the node is no leaf (DEVLEAF_HOSTLOCK) but its FULL rows stay in component_evictable_size_ -- the admission must not count them as
    payable (PrefillOutOfPages / ROW-ROOM SHORT). Booked like an aux lock at the host lock, released at the unlock."""
    from flliper.srt.mem_cache import evict_frontier_census as EF
    from flliper.srt.mem_cache.unified_radix_cache import BASE_COMPONENT_TYPE as FCT

    cache, reg, toks = _tree_with_device_leaf(128)
    reported = int(cache.component_evictable_size_[FCT])
    assert reported >= 128 and EF.blocked_tokens(cache, FCT) == 0
    cache.inc_host_lock_ref(reg) if reg.component_data[FCT].host_value is not None else None
    if reg.component_data[FCT].host_value is None:                       # a device-only node: the lock is taken the way the prefetch's registration does
        for cd in reg.component_data:
            cd.host_lock_ref = 1
        EF.note_host_lock_state(cache, reg)
    assert not cache._is_device_leaf(reg)
    assert EF.blocked_tokens(cache, FCT) == 128                          # the node's own rows
    for cd in reg.component_data:
        cd.host_lock_ref = 0
    EF.note_host_lock_state(cache, reg)
    assert EF.blocked_tokens(cache, FCT) == 0 and cache._is_device_leaf(reg)


def test_g_a_host_locked_node_that_became_backed_or_left_is_not_blocked():
    from flliper.srt.mem_cache import evict_frontier_census as EF
    from flliper.srt.mem_cache.unified_radix_cache import BASE_COMPONENT_TYPE as FCT

    cache, reg, toks = _tree_with_device_leaf(128)
    for cd in reg.component_data:
        cd.host_lock_ref = 1
    EF.note_host_lock_state(cache, reg)
    assert EF.blocked_tokens(cache, FCT) == 128
    reg.component_data[FCT].host_value = torch.arange(128)               # backed: demoted, never deleted -> payable
    assert EF.blocked_tokens(cache, FCT) == 0
    assert not getattr(cache, EF.HOST_LOCKED_ATTR)                       # pruned


def test_h_a_reset_and_a_direct_host_lock_zeroing_leave_no_stale_blocked_node():
    """Follow-up (1): ``_reset_full`` / the keep-set block zero ``host_lock_ref`` without ``note_host_lock_state``."""
    from flliper.srt.mem_cache import evict_frontier_census as EF
    from flliper.srt.mem_cache.unified_radix_cache import BASE_COMPONENT_TYPE as FCT

    cache, reg, toks = _tree_with_device_leaf(128)
    for cd in reg.component_data:
        cd.host_lock_ref = 1
    EF.note_host_lock_state(cache, reg)
    assert EF.blocked_tokens(cache, FCT) == 128
    v0 = cache._ef_aux_version
    for cd in reg.component_data:
        cd.host_lock_ref = 0                                  # a path that never calls note_host_lock_state
    assert EF.blocked_tokens(cache, FCT) == 0                 # the scan re-checks the host lock itself
    assert not getattr(cache, EF.HOST_LOCKED_ATTR) and cache._ef_aux_version > v0     # pruned, the memo's version moved
    for cd in reg.component_data:
        cd.host_lock_ref = 1
    EF.note_host_lock_state(cache, reg)
    assert getattr(cache, EF.HOST_LOCKED_ATTR)
    cache.cache_controller = None                             # the stub controller has no reset(); the tree-only reset path
    cache._reset_full()
    assert not cache.__dict__.get(EF.HOST_LOCKED_ATTR)        # the set goes with the tree
