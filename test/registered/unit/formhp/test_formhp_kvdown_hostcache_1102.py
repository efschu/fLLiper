"""GIL inventory (1102): FORMHP-KV-DOWN ``above_nodes`` read every device node's pages back from the card on EVERY pass (torch.cat of all
values + ``.to("cpu")`` of the mask: line 233, a stream wait, 10 py-spy samples on boot 230t). The values are read once per node value now and
kept (weakly, with the tensor's version counter); a pass compares host arrays. Pinned: the same dict as the one-read-per-pass form for both
directions and edge limits, ONE card read for new nodes and none on the next pass, a replaced / in-place-written value is read again, nodes that
left the tree are dropped, the switch."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

import pytest
import torch

from flliper.srt import formhp_kv_down as kd
from flliper.srt.mem_cache.unified_cache_components.tree_component import BASE_COMPONENT_TYPE


class _CD:
    def __init__(self, value):
        self.value = value


class _Node:
    def __init__(self, slots, parent=None):
        self.children, self.evicted = {}, False
        v = torch.tensor(list(slots), dtype=torch.int64) if slots is not None else None
        self.component_data = {BASE_COMPONENT_TYPE: _CD(v)}
        if parent is not None:
            parent.children[id(self)] = self


def _tree():
    root = _Node(None)
    a = _Node(range(1, 901), root)
    b = _Node(range(901, 3001), a)
    c = _Node(list(range(500, 1500)), a)          # straddles the limit
    d = _Node([7, 1200, 9, 2500, 3], b)           # mixed, unsorted
    e = _Node(range(3001, 3500), root)
    _Node([], root)                               # an empty value is not a device node
    return types.SimpleNamespace(root_node=root), [a, b, c, d, e]


@pytest.fixture
def card(monkeypatch):
    """Every tensor counts as a card tensor; the card -> host door is counted."""
    reads = []
    monkeypatch.setattr(kd, "_is_card", lambda v: isinstance(v, torch.Tensor))
    monkeypatch.setattr(kd, "_host_read", lambda flat: (reads.append(int(flat.numel())), flat)[1])
    return reads


@pytest.mark.parametrize("limit", [0, 1, 500, 1001, 1500, 2500, 3000, 3499, 3500, 99999])
@pytest.mark.parametrize("below", [False, True])
def test_the_host_form_gives_exactly_the_dict_of_the_one_read_per_pass_form(card, monkeypatch, limit, below):
    tree, _ = _tree()
    got = kd.above_nodes(tree, limit, below=below)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_HOSTCACHE", "0")
    assert kd.host_cache_on() is False
    assert got == kd.above_nodes(tree, limit, below=below)


def test_new_nodes_are_read_once_and_the_next_passes_read_nothing(card):
    tree, nodes = _tree()
    kd.above_nodes(tree, 1001)
    assert card == [sum(len(n.component_data[BASE_COMPONENT_TYPE].value) for n in nodes)]     # ONE read of every new value
    kd.above_nodes(tree, 2000)
    kd.above_nodes(tree, 1001, below=True)
    assert len(card) == 1                                                                     # later passes: host arrays only


def test_a_replaced_value_an_in_place_write_and_a_new_node_are_read_again_and_gone_nodes_are_dropped(card):
    tree, nodes = _tree()
    kd.above_nodes(tree, 1001)
    del card[:]
    c = nodes[2].component_data[BASE_COMPONENT_TYPE]
    c.value = torch.tensor([5000, 5001], dtype=torch.int64)                     # split: a NEW tensor object
    assert kd.above_nodes(tree, 1001)[id(nodes[2])] == 2 and card == [2]
    del card[:]
    nodes[4].component_data[BASE_COMPONENT_TYPE].value[0] = 1                   # in place: the version counter moved
    assert kd.above_nodes(tree, 3001)[id(nodes[4])] == 498 and card == [499]
    del card[:]
    n = _Node([4000, 4001, 4002], tree.root_node)                               # a new node
    assert kd.above_nodes(tree, 4000)[id(n)] == 3 and card == [3]
    del card[:]
    tree.root_node.children.pop(id(n))
    kd.above_nodes(tree, 4000)
    assert id(n) not in tree._kvdown_host_vals and not card


def test_a_cpu_tree_never_reads_the_card(monkeypatch):
    called = []
    monkeypatch.setattr(kd, "_host_read", lambda flat: (called.append(1), flat)[1])
    tree, nodes = _tree()
    out = kd.above_nodes(tree, 1001)
    assert out and not called
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_HOSTCACHE", "0")
    assert out == kd.above_nodes(tree, 1001)
