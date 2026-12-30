# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2y-1111 (step 1's hf6p inventory: TreeView.anchors walks the WHOLE Radix tree in Python -- _collect_all_nodes over every node -- before the
ONE D2H copy; the DONE line's tree: slice carried it). The anchors now come from the tree's OWN LRU lists in O(anchors): mamba_lru_list (LRUList,
mamba_radix_cache.py -- insert_mru stamps a node when its device value is set and asserts the value, remove_node drops it at eviction / tombstone / deletion;
locked nodes stay in the list, the lock only skips them at eviction pick time; write-through / load-back in-flight nodes stay in it too -- their dicts steer
the copy, not the membership) and, on the unified line, lru_lists[ct] (UnifiedLRUList, unified_radix_cache.py). Safety before believing the list: its own
dict count vs the linked walk, and -- on the mamba line -- the tree's cheap counters (held states = mamba_evictable_size + mamba_protected_size) vs the
states the list yields. A deviation, a missing list or any unreadable shape falls back to the old walk and says ONE hint per process. anchors() itself
(the one torch.cat(...).tolist(), the pin_why / hard_pin logic, the return shape) is unchanged -- only the node source moves."""

from __future__ import annotations

import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.pdflip import d_seat_compact as C  # noqa: E402
from flliper.srt.mem_cache.mamba_radix_cache import LRUList  # noqa: E402  (the real list class: pure python, no device)
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh():
    C._LRU_NOTE["said"] = False
    yield
    C._LRU_NOTE["said"] = False


def _mk(nid, slots, lock):
    # a plain object (no slots): LRUList writes its link attrs onto the node via setattr, the real class needs nothing else
    n = type("Node", (), {})()
    n.id = nid
    n.mamba_value = torch.tensor(slots, dtype=torch.int64) if slots is not None else None
    n.mamba_lock_ref = lock
    n.mamba_host_value = None
    return n


def _mamba_cache(anchors, worthless=50, root_value=(0,), drop_for_link_check=False):
    """A mamba-kind tree: a real LRUList holds the anchored nodes, 50 worthless nodes exist for the walk only."""
    root = _mk("root", list(root_value), 0)
    lst = LRUList(mamba=True)
    for n in anchors:
        lst.insert_mru(n)
    junk = [_mk(f"x{i}", None if False else [0], 0) for i in range(worthless)]      # NOT in the list: value None would be filtered anyway
    for j in junk:
        j.mamba_value = None
    counter = [0]

    def collect():
        counter[0] += 1
        return [root] + list(anchors) + junk

    cache = type("Cache", (), {})()
    cache.root_node = root
    cache._collect_all_nodes = collect
    cache.ongoing_write_through = {}
    cache.ongoing_load_back = {}
    cache.mamba_lru_list = lst
    states = sum(len(n.mamba_value) if n.mamba_value is not None else 0 for n in anchors)
    cache.mamba_evictable_size = lambda: states
    cache.mamba_protected_size = lambda: 0
    return cache, counter, lst


def _sig(anchors_list):
    return sorted((int(a.slot), bool(a.pinned), a.pin_why, a.hard_pin) for a in anchors_list)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (a) the fast path equals the walk and does NOT walk: 3 anchors + 50 worthless nodes
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_a_the_lru_list_yields_exactly_what_the_walk_yields_without_walking():
    a1 = _mk("a1", [7], 0)
    a2 = _mk("a2", [20], 1)                                       # a locked anchor: it stays in the list
    a3 = _mk("a3", [28], 0)
    cache, counter, lst = _mamba_cache([a1, a2, a3])
    got = C.TreeView(cache).anchors()
    assert counter[0] == 0, "the fast path must not call _collect_all_nodes"
    # the walk over the SAME tree (a cache without the list): same anchors, one D2H each
    cache_walk = type("Cache", (), {})()
    for k in ("root_node", "_collect_all_nodes", "ongoing_write_through", "ongoing_load_back", "mamba_evictable_size", "mamba_protected_size"):
        setattr(cache_walk, k, getattr(cache, k))                  # no mamba_lru_list -> the walk fallback
    walk = C.TreeView(cache_walk).anchors()
    assert _sig(got) == _sig(walk) == [(7, False, "", ""), (20, True, "lock:1", ""), (28, False, "", "")], (_sig(got), _sig(walk))
    assert len(got) == 3, "the 50 worthless nodes never enter the result -- nor the root's id"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (b) a locked node stays a member of the list and arrives named with its lock count
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_b_a_locked_anchor_is_in_the_list_and_names_lock_with_the_count():
    a1 = _mk("a1", [7], 1)
    cache, counter, lst = _mamba_cache([a1])
    assert a1.id in lst.cache, "the lock does not take the node out of the list (get_prev_no_lock only skips it at pick time)"
    got = C.TreeView(cache).anchors()
    assert len(got) == 1 and got[0].pin_why == "lock:1" and got[0].hard_pin == "" and bool(got[0].pinned)
    assert counter[0] == 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (c) no list on the cache -> the old walk + the hint said exactly once per process
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_c_a_missing_list_falls_back_to_the_walk_and_notes_once(caplog):
    a1 = _mk("a1", [7], 0)
    cache, counter, _lst = _mamba_cache([a1])
    del cache.mamba_lru_list
    with caplog.at_level(logging.INFO, logger=C.logger.name):
        one = C.TreeView(cache).anchors()
        two = C.TreeView(cache).anchors()
    hints = [r.getMessage() for r in caplog.records if "LRU list not usable" in r.getMessage()]
    assert len(hints) == 1, hints
    assert "no lru list on the cache" in hints[0] and "tree walk" in hints[0]
    assert counter[0] == 2, "both calls took the walk"
    assert _sig(one) == _sig(two) == [(7, False, "", "")]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (d) the list disagrees with its own count -> walk, complete set
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_d_a_broken_list_falls_back_to_the_walk_and_still_yields_every_anchor(caplog):
    a1 = _mk("a1", [7], 0)
    a2 = _mk("a2", [20], 0)
    a3 = _mk("a3", [28], 0)
    cache, counter, lst = _mamba_cache([a1, a2, a3])
    lst._remove_node(a3)                                          # unlinked from the chain, still counted in the dict: the list lies about its own size
    with caplog.at_level(logging.INFO, logger=C.logger.name):
        got = C.TreeView(cache).anchors()
    assert _sig(got) == [(7, False, "", ""), (20, False, "", ""), (28, False, "", "")], "the fallback walk still sees all three anchors"
    assert counter[0] == 1
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "LRU list not usable" in text and "dict holds 3" in text, text


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (e) the unified line: the same from lru_lists[ct], no walk
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _mkcd(ct, value, lock):
    d = type("CompData", (), {})()
    d.value = torch.tensor(value, dtype=torch.int64) if value is not None else None
    d.lock_ref = lock
    d.host_value = None
    return d


def _uline(nodes, pt=2):
    """A UnifiedLRUList in miniature: head/tail sentinels + per-node lru_next/lru_next slot arrays, plus the id->node dict."""
    head = type("H", (), {})()
    tail = type("T", (), {})()
    head.lru_next = [None] * (pt + 2)
    head.lru_prev = [None] * (pt + 2)
    tail.lru_next = [None] * (pt + 2)
    tail.lru_prev = [None] * (pt + 2)
    cache_dict = {}
    prev = head
    for n in nodes:
        n.lru_next = [None] * (pt + 2)
        n.lru_prev = [None] * (pt + 2)
        prev.lru_next[pt] = n
        n.lru_prev[pt] = prev
        prev = n
        cache_dict[n.id] = n
    prev.lru_next[pt] = tail
    tail.lru_prev[pt] = prev
    lst = type("L", (), {})()
    lst.head, lst.tail, lst._pt, lst.cache = head, tail, pt, cache_dict
    return lst


def test_e_the_unified_line_reads_lru_lists_for_its_component_without_walking():
    ct = ComponentType.MAMBA
    n1, n2 = type("N", (), {})(), type("N", (), {})()
    n1.id, n2.id = "u1", "u2"
    data1 = [_mkcd(ct, [5], 0) for _ in range(int(ct) + 1)]
    data1[int(ct)] = _mkcd(ct, [9], 1)                            # a locked anchor on id 9
    data2 = [_mkcd(ct, None, 0) for _ in range(int(ct) + 1)]      # a valueless node: stays out of the anchors
    n1.component_data, n2.component_data = data1, data2
    lst = _uline([n1, n2])
    root = type("R", (), {})()
    root.id = "root"
    root.component_data = [_mkcd(ct, None, 0) for _ in range(int(ct) + 1)]
    counter = [0]

    def collect():
        counter[0] += 1
        return [root, n1, n2]

    cache = type("Cache", (), {})()
    cache.components = {ct: object()}
    cache.lru_lists = {ct: lst}
    cache.root_node = root
    cache._collect_all_nodes = collect
    cache.ongoing_write_through = {}
    cache.ongoing_load_back = {}
    got = C.TreeView(cache).anchors()
    assert counter[0] == 0, "the unified line reads lru_lists[ct], it does not walk"
    assert _sig(got) == [(9, True, "lock:1", "")], _sig(got)      # the valueless node never enters; the locked anchor stays named


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (f) the unified line gets the same external count as the mamba line (review 3): component counters vs the states the list yields
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _unified_cache(counter_ev=None):
    ct = ComponentType.MAMBA
    n1 = type("N", (), {})()
    n1.id = "u1"
    data = [_mkcd(ct, None, 0) for _ in range(int(ct) + 1)]
    data[int(ct)] = _mkcd(ct, [9], 0)
    n1.component_data = data
    lst = _uline([n1])
    root = type("R", (), {})()
    root.id = "root"
    root.component_data = [_mkcd(ct, None, 0) for _ in range(int(ct) + 1)]
    counter = [0]

    def collect():
        counter[0] += 1
        return [root, n1]

    cache = type("Cache", (), {})()
    cache.components = {ct: object()}
    cache.lru_lists = {ct: lst}
    cache.root_node = root
    cache._collect_all_nodes = collect
    cache.ongoing_write_through = {}
    cache.ongoing_load_back = {}
    if counter_ev is not None:                                   # the per-component dicts (unified_radix_cache.py:2705-2706; +/- always carry len(cd.value))
        cache.component_evictable_size_ = {ct: counter_ev}
        cache.component_protected_size_ = {ct: 0}
    return cache, counter


def test_f_the_unified_counter_check_falls_back_on_a_deviation_and_notes(caplog):
    C._LRU_NOTE["said"] = False
    cache, counter = _unified_cache(counter_ev=2)                # the list yields ONE state, the component counters say two
    with caplog.at_level(logging.INFO, logger=C.logger.name):
        got = C.TreeView(cache).anchors()
    assert counter[0] == 1, "the deviation sends the anchors to the named walk fallback"
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "component counters say 2 held states, the lru list yields 1" in text, text
    assert _sig(got) == [(9, False, "", "")]                     # the walk still yields the full set


def test_f_a_matching_unified_counter_keeps_the_fast_path():
    cache, counter = _unified_cache(counter_ev=1)
    got = C.TreeView(cache).anchors()
    assert counter[0] == 0 and _sig(got) == [(9, False, "", "")]
