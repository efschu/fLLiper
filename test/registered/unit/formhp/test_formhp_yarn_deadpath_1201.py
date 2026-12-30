# SPDX-License-Identifier: Apache-2.0
"""formhp-yarn-deadpath-1201 (433): at a YaRN stage crossing the session's old path goes first and without a backup. Measured Z1E60 30.11.:
the old path stayed the most recently used cache, PF2b's 245 760-token extends found no room, the KV stage grew and pinned host allocations failed."""

from __future__ import annotations

import inspect

import pytest

from flliper.srt import formhp_rope_deadpath as DP


class CD:
    def __init__(self):
        self.lock_ref = 0
        self.host_lock_ref = 0


class Node:
    n = 0

    def __init__(self, parent=None, toks=4096):
        Node.n += 1
        self.id = Node.n
        self.parent = parent
        self.children = {}
        self.key = list(range(toks))
        self.component_data = [CD(), CD()]
        self.write_through_pending_id = None
        self.lru_prev = [None, None]
        self.lru_next = [None, None]
        if parent is not None:
            parent.children[self.id] = self


class LRU:
    """The list shape of UnifiedLRUList: head side = most recent, the walk for a victim starts at the tail."""

    def __init__(self, pt=0):
        self._pt = pt
        self.head, self.tail = Node(toks=0), Node(toks=0)
        self.head.lru_next[pt] = self.tail
        self.tail.lru_prev[pt] = self.head
        self.cache = {}

    def _add_node_after(self, prev, new):
        pt = self._pt
        new.lru_prev[pt] = prev
        new.lru_next[pt] = prev.lru_next[pt]
        prev.lru_next[pt].lru_prev[pt] = new
        prev.lru_next[pt] = new

    def _remove_node(self, node):
        pt = self._pt
        node.lru_prev[pt].lru_next[pt] = node.lru_next[pt]
        node.lru_next[pt].lru_prev[pt] = node.lru_prev[pt]

    def insert_mru(self, node):
        self.cache[node.id] = node
        self._add_node_after(self.head, node)

    def in_list(self, node):
        return node is not None and node.id in self.cache

    def order_cold_first(self):
        out, x = [], self.tail.lru_prev[self._pt]
        while x is not self.head:
            out.append(x)
            x = x.lru_prev[self._pt]
        return out


class Tree:
    def __init__(self):
        self.root_node = Node(toks=0)
        self.lru_lists = {0: LRU(0)}
        self.dropped = []

    def _ud_drop_unbacked_leaf(self, node, tracker):
        self.dropped.append(node)
        tracker[0] = tracker.get(0, 0) + len(node.key)
        node.parent.children.pop(node.id, None)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(DP.ENV, raising=False)
    DP.reset_for_tests()
    yield


def _chain(tree, n, parent=None):
    out, p = [], parent or tree.root_node
    for _ in range(n):
        p = Node(p)
        tree.lru_lists[0].insert_mru(p)
        out.append(p)
    return out


def test_the_old_path_is_dead_and_its_leaf_is_the_coldest_node():
    t = Tree()
    other = _chain(t, 3)                 # another session, older
    path = _chain(t, 4)                  # the crossing session's path: used last = most recent
    assert t.lru_lists[0].order_cold_first()[0] is other[0]
    assert DP.mark(t, path[-1], "rid", 2) == (4, 4 * 4096)
    cold = t.lru_lists[0].order_cold_first()
    assert cold[:4] == [path[3], path[2], path[1], path[0]]            # the leaf first, then its parents: the peel drops the chain bottom-up
    assert all(getattr(n, DP.FLAG, False) for n in path) and not any(getattr(n, DP.FLAG, False) for n in other)
    assert DP.STATS["marked_nodes"] == 4 and DP.STATS["paths"] == 1


def test_a_shared_or_locked_node_ends_the_dead_part_and_keeps_its_place():
    t = Tree()
    stem = _chain(t, 2)
    a = _chain(t, 3, parent=stem[-1])    # the crossing session's continuation
    b = _chain(t, 1, parent=stem[-1])    # another continuation of the same stem
    assert DP.mark(t, a[-1], "rid", 2)[0] == 3
    assert not getattr(stem[-1], DP.FLAG, False) and not getattr(b[0], DP.FLAG, False) and DP.STATS["shared_stops"] == 1
    t2 = Tree()
    p = _chain(t2, 3)
    p[1].component_data[0].lock_ref = 1  # another request reads it
    assert DP.mark(t2, p[-1], "rid", 2)[0] == 1 and getattr(p[2], DP.FLAG, False) and not getattr(p[1], DP.FLAG, False)
    t3 = Tree()
    q = _chain(t3, 2)
    _chain(t3, 1, parent=q[-1])          # the deepest node has a continuation of its own: nothing is this path's alone
    assert DP.mark(t3, q[-1], "rid", 2) == (0, 0)


def test_a_dead_leaf_is_dropped_before_the_write_back_and_only_a_dead_childless_unlocked_one():
    t = Tree()
    path = _chain(t, 3)
    DP.mark(t, path[-1], "rid", 2)
    tr = {0: 0}
    assert DP.drop_now(t, path[0], tr) is False and not t.dropped          # it still has a child
    assert DP.drop_now(t, path[2], tr) is True and t.dropped == [path[2]] and tr[0] == 4096
    assert DP.drop_now(t, path[1], tr) is True and DP.STATS["dropped_nodes"] == 2 and DP.STATS["dropped_tokens"] == 8192
    alive = _chain(t, 1)[0]
    assert DP.drop_now(t, alive, tr) is False                              # no flag: the ordinary way
    path[0].component_data[1].host_lock_ref = 1
    assert DP.drop_now(t, path[0], tr) is False                            # locked: never dropped
    path[0].component_data[1].host_lock_ref = 0
    path[0].write_through_pending_id = 7
    assert DP.drop_now(t, path[0], tr) is False                            # a write in flight owns it


def test_off_is_the_old_way_and_a_broken_tree_never_raises(monkeypatch):
    t = Tree()
    path = _chain(t, 2)
    monkeypatch.setenv(DP.ENV, "0")
    assert DP.mark(t, path[-1], "rid", 2) == (0, 0) and not getattr(path[-1], DP.FLAG, False)
    monkeypatch.delenv(DP.ENV)
    assert DP.mark(None, path[-1]) == (0, 0) and DP.mark(t, None) == (0, 0)
    assert DP.mark(object(), path[-1])[0] == 2                              # no LRU lists: the flag alone still spares the backup


def test_both_crossing_sites_mark_after_the_release_and_the_eviction_asks_before_the_write_back():
    from flliper.srt.managers import schedule_batch as SB
    from flliper.srt.mem_cache import unified_radix_cache as UR
    from flliper.srt.speculative import formhp_yarn_run as YR

    for src in (inspect.getsource(YR.retract), inspect.getsource(SB)):
        i, j, k = src.find('_dead433 = getattr(req, "last_node", None)'), src.find("retain=False", src.find("_dead433 =")), src.find("_fdp433.mark(")
        assert 0 <= i < j < k
    ev = inspect.getsource(UR.UnifiedRadixCache._evict_device_leaf)
    assert 0 <= ev.find("_fdp433.drop_now(self, node, tracker)") < ev.find("_pdflip_l3_drop(self, node, tracker)")
