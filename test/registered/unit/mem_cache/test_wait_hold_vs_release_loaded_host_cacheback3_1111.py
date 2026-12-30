"""formhp-cacheback3-1111: WAIT-HOLD's host lock vs ``park_l3.release_loaded_host`` (the load-back's tail in loading_check).

hf6g's ANCHOR-KEPT-LEAVES lines (node 17 node 19: ``at=release_loaded_host host_after=0 device=1 lock_ref=1 host_lock_ref=0``) were read as
'the hold is torn down by release_loaded_host'. The code says otherwise: ``release_loaded_host`` skips every node with a host lock (park_l3.py,
``not any(host_lock_ref > 0 ...)``); the lines are the NORMAL end of a load-back of a request that was just SEATED (the seat released its hold, the
load's own lock was dec'd right before), the anchor sits on the device, locked by the running request. Pinned here: a node under a wait hold survives
release_loaded_host, and after the release (the seat) the same call releases it as before."""
from __future__ import annotations

import importlib.util
import os
from array import array
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt.mem_cache.base_prefix_cache import InsertParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.srt.pdflip import park_l3 as PL3  # noqa: E402
from flliper.srt.pdflip import wait_hold as W  # noqa: E402

_B = os.path.join(os.path.dirname(__file__), "_hybrid_tree_builder.py")
_spec = importlib.util.spec_from_file_location("_t_build_wh_rlh_cb3", _B)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
FULL = ComponentType.FULL


def _tree(monkeypatch):
    cache, pool, kalloc = T._build()
    toks = list(range(1000, 1000 + 4 * 64))
    for k in range(1, 5):
        slot = pool.mamba_allocator.alloc(1)
        cache.insert(InsertParams(key=RadixKey(array("q", toks[:k * 64])), value=kalloc.alloc(k * 64), mamba_value=slot.reshape(1)))
    nodes, n = [], cache.root_node
    while n.children:
        n = list(n.children.values())[0]
        nodes.append(n)
    for x in nodes:                       # device AND host copy: the shape release_loaded_host acts on
        x.component_data[FULL].host_value = torch.arange(len(x.key))
    cache._pdflip_arena_pools = lambda: {FULL: object()}
    monkeypatch.setattr(PL3, "enabled", lambda: True)
    monkeypatch.setattr(PL3, "_group_d", lambda: True)
    monkeypatch.setattr(PL3, "record_l2_shadow", lambda *a, **k: None, raising=False)
    return cache, nodes


def _released(nodes):
    return [x.component_data[FULL].host_value is None for x in nodes]


def test_a_node_under_a_wait_hold_survives_release_loaded_host_and_is_released_after_the_seat(monkeypatch):
    cache, nodes = _tree(monkeypatch)
    cache.cache_controller = SimpleNamespace()
    assert cache._pin_prefetched_span("wait:r1", nodes[2], nodes[1]) == 1     # the hold on node 2 (key space wait:)
    PL3.release_loaded_host(cache, nodes[3])                                    # a load-back of a sibling ends below it
    r = _released(nodes)
    assert r[2] is False, "the held node keeps its host copy"
    assert r[3] is True and r[1] is True and r[0] is True, "its unlocked neighbours are released as before"
    W.release(cache, "r1")                                                      # the seat
    assert nodes[2].component_data[FULL].host_lock_ref == 0
    PL3.release_loaded_host(cache, nodes[3])
    assert _released(nodes)[2] is True, "after the seat the same call releases it"


def test_mutant_without_the_lock_check_the_held_node_is_released(monkeypatch):
    """MUTANT: if the hold did not lock (pin neutralised), release_loaded_host takes the node (the first test is red)."""
    cache, nodes = _tree(monkeypatch)
    monkeypatch.setattr(type(cache), "_pin_prefetched_span", lambda self, *a, **k: 0)
    cache._pin_prefetched_span("wait:r1", nodes[2], nodes[1])
    PL3.release_loaded_host(cache, nodes[3])
    assert _released(nodes)[2] is True
