"""GIL inventory (1102): ``tree_anchors`` (the turn-end spill's whole-tree walk) built a tuple and a generator step per child just to carry a depth.
The fast form walks bare nodes and takes the depth of the few tagged nodes from their parent chain. Pinned: the SAME list in the SAME order
(victim ties break by position, and the ranks' trees are replicas) as the old walk on random trees, with held / not-held / releasable anchors, the
fallbacks (untagged mode, a chain that does not reach the root) and the switch."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import random

import pytest

from flliper.srt.pdflip import mamba_arena_displace as mad


class _N:
    def __init__(self, parent, klen, rid=None):
        self.parent, self.key, self.children, self.pdflip_anchor_rid = parent, [0] * klen, {}, rid
        if parent is not None:
            parent.children[id(self)] = self


def _random_tree(seed, n=400):
    rng = random.Random(seed)
    root = _N(None, 0)
    nodes = [root]
    for _ in range(n):
        p = rng.choice(nodes)
        nodes.append(_N(p, rng.randint(1, 9), rid=rng.choice([None, None, "r1", "r2", "r3"])))
    return root, nodes


def _anchor_of(held_ids, free_ids):
    def f(n):
        if id(n) not in held_ids:
            return False, None
        return True, ((id(n) % 7, id(n) % 11) if id(n) in free_ids else None)
    return f


def _same(a, b):
    assert [(x.node, x.depth, x.rid, x.slots) for x in a] == [(x.node, x.depth, x.rid, x.slots) for x in b]


@pytest.mark.parametrize("seed", range(12))
def test_the_fast_walk_gives_the_old_walks_list_in_the_old_order(seed):
    root, nodes = _random_tree(seed)
    rng = random.Random(seed + 100)
    held = {id(n) for n in nodes if rng.random() < 0.5}
    free = {i for i in held if rng.random() < 0.5}
    f = _anchor_of(held, free)
    old = mad._tree_anchors_walk(root=root, anchor_of=f)
    new = mad.tree_anchors(root=root, anchor_of=f)
    assert old and len(old) == len(new)
    _same(old, new)


def test_untagged_mode_and_the_switch_run_the_old_walk(monkeypatch):
    root, nodes = _random_tree(3)
    f = _anchor_of({id(n) for n in nodes}, set())
    calls = []
    real = mad._tree_anchors_walk
    monkeypatch.setattr(mad, "_tree_anchors_walk", lambda **kw: (calls.append(kw["include_untagged"]), real(**kw))[1])
    full = mad.tree_anchors(root=root, anchor_of=f, include_untagged=True)
    assert calls == [True] and len(full) >= len([n for n in nodes[1:]]) - 0
    monkeypatch.setenv("FLLIPER_FORMHP_TREE_ANCHORS_FAST", "0")
    _same(mad.tree_anchors(root=root, anchor_of=f), real(root=root, anchor_of=f))
    assert calls == [True, False]


def test_a_parent_chain_that_does_not_reach_the_root_falls_back_to_the_old_walk(monkeypatch):
    root, nodes = _random_tree(5)
    tagged = [n for n in nodes if n.pdflip_anchor_rid][0]
    tagged.parent = None                                        # detached parent pointer, still reachable through the children dicts
    f = _anchor_of({id(n) for n in nodes}, set())
    calls = []
    real = mad._tree_anchors_walk
    monkeypatch.setattr(mad, "_tree_anchors_walk", lambda **kw: (calls.append(1), real(**kw))[1])
    _same(mad.tree_anchors(root=root, anchor_of=f), real(root=root, anchor_of=f))
    assert calls
