"""formhp-cacheback2-1111 WAIT-HOLD: the matched host chain of a WAITING request is host-LOCKED until it is seated, aborted or gone.

hf6a: 15 of 22 big re-prefills (90-155k tokens) had matched 89k-173k tokens during their 110-220 s wait and lost the chain before the admission
(nothing locked it; the spill and the arena room take any unlocked host leaf). Real UnifiedRadixCache (FULL + MAMBA, CPU), chunks 3..6 host-only.
Pinned: the chain is locked and out of the spill's candidate set; the lock follows the match; it falls at the seat, at the abort, when the request
leaves the queue (sweep), at the age limit, never above the token cap; device rows are never locked; a group replica is untouched.
"""
from __future__ import annotations

import importlib.util
import os
from array import array
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache.base_prefix_cache import InsertParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.srt.pdflip import wait_hold as W  # noqa: E402

_B = os.path.join(os.path.dirname(__file__), "_hybrid_tree_builder.py")
_spec = importlib.util.spec_from_file_location("_t_build_waithold_cb2", _B)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
FULL = ComponentType.FULL
CH = 64


def _tree():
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
    cache.cache_controller = SimpleNamespace()
    for x in nodes[2:]:
        cd = x.component_data[FULL]
        cd.host_value = torch.arange(len(x.key))
        cd.value = None
    return cache, nodes


def _req(rid, nodes, end=5, dev=1):
    return SimpleNamespace(rid=rid, last_host_node=nodes[end], last_node=nodes[dev], host_hit_length=sum(len(n.key) for n in nodes[dev + 1:end + 1]))


def _sched(cache, *reqs, chunked=None):
    return SimpleNamespace(tree_cache=cache, waiting_queue=list(reqs), chunked_req=chunked)


def _locks(nodes):
    return [x.component_data[FULL].host_lock_ref for x in nodes]


def test_a_waiting_requests_host_chain_is_locked():
    """RED without WAIT-HOLD: nothing locks the chain of a waiter."""
    cache, nodes = _tree()
    r = _req("r1", nodes)
    assert W.scan(_sched(cache, r)) == 1
    assert _locks(nodes) == [0, 0, 1, 1, 1, 1], "host-only nodes locked, device nodes untouched"
    assert W.held_rids(cache) == ["r1"]


def test_the_lock_follows_the_match_and_never_stacks():
    cache, nodes = _tree()
    r = _req("r1", nodes, end=5)
    W.scan(_sched(cache, r))
    W.scan(_sched(cache, r))
    assert _locks(nodes) == [0, 0, 1, 1, 1, 1], "a second pass with the same match locks nothing twice"
    r.last_host_node = nodes[3]
    r.host_hit_length = 2 * CH
    W.scan(_sched(cache, r))
    assert _locks(nodes) == [0, 0, 1, 1, 0, 0], "a shorter match: the old span is unlocked, the new one locked"


def test_the_seat_releases_the_lock():
    cache, nodes = _tree()
    r = _req("r1", nodes)
    W.scan(_sched(cache, r))
    assert W.release(cache, "r1") > 0
    assert _locks(nodes) == [0, 0, 0, 0, 0, 0]
    assert W.release(cache, "r1") == 0, "a second release is harmless"


def test_the_abort_releases_the_lock():
    cache, nodes = _tree()
    r = _req("r1", nodes)
    W.scan(_sched(cache, r))
    cache.release_aborted_request("r1")
    assert _locks(nodes) == [0, 0, 0, 0, 0, 0]


def test_a_request_that_left_the_queue_loses_its_lock_in_the_sweep():
    cache, nodes = _tree()
    r1, r2 = _req("r1", nodes), _req("r2", nodes, end=3)
    W.scan(_sched(cache, r1, r2))
    assert sorted(W.held_rids(cache)) == ["r1", "r2"]
    W.scan(_sched(cache, r2))                       # r1 vanished without a release call (e.g. dropped by another path)
    assert W.held_rids(cache) == ["r2"]
    assert _locks(nodes) == [0, 0, 1, 1, 0, 0]
    W.scan(_sched(cache))
    assert W.held_rids(cache) == [] and _locks(nodes) == [0] * 6, "an empty queue holds nothing: no lock outlives its request"


def test_the_token_cap_locks_the_head_of_the_queue_only(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_WAIT_HOLD_MAX_TOKENS", str(4 * CH))
    cache, nodes = _tree()
    a, b = _req("a", nodes), _req("b", nodes)       # each 256 host tokens
    W.scan(_sched(cache, a, b))
    assert W.held_rids(cache) == ["a"], "the head fits the cap, the second would exceed it"


def test_the_age_limit_makes_the_lock_fall_and_it_is_not_taken_again(monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_WAIT_HOLD_MAX_S", "10")
    cache, nodes = _tree()
    r = _req("r1", nodes)
    W.scan(_sched(cache, r), now=100.0)
    assert W.held_rids(cache) == ["r1"]
    W.scan(_sched(cache, r), now=105.0)
    assert W.held_rids(cache) == ["r1"]
    W.scan(_sched(cache, r), now=111.0)
    assert W.held_rids(cache) == [] and _locks(nodes) == [0] * 6
    W.scan(_sched(cache, r), now=120.0)
    assert W.held_rids(cache) == [], "an expired waiter is not locked again"


def test_the_chunked_request_and_a_device_only_match_are_not_locked():
    cache, nodes = _tree()
    r = _req("r1", nodes)
    assert W.scan(_sched(cache, r, chunked=r)) == 0
    d = _req("d", nodes, end=1, dev=1)              # no host part
    d.host_hit_length = 0
    assert W.scan(_sched(cache, d)) == 0
    assert _locks(nodes) == [0] * 6


def test_group_replica_and_switch_off_lock_nothing(monkeypatch):
    cache, nodes = _tree()
    r = _req("r1", nodes)
    cache.pp_size = 2
    assert W.scan(_sched(cache, r)) == 0 and _locks(nodes) == [0] * 6
    cache.pp_size = 1
    monkeypatch.setenv("FLLIPER_PDFLIP_WAIT_HOLD", "0")
    assert W.scan(_sched(cache, r)) == 0 and _locks(nodes) == [0] * 6


def test_a_locked_chain_is_no_host_leaf_candidate_and_unlocking_returns_it():
    """The point of the lock: the spill's candidate set (``evictable_host_leaves``) does not hold the waiter's chain end."""
    cache, nodes = _tree()
    r = _req("r1", nodes)
    W.scan(_sched(cache, r))
    assert nodes[5] not in cache.evictable_host_leaves, "a host-locked leaf is no spill candidate"
    W.release(cache, "r1")
    cache._update_evictable_leaf_sets(nodes[5])
    assert nodes[5] in cache.evictable_host_leaves


def test_mutant_no_pin_leaves_the_chain_open(monkeypatch):
    """MUTANT: with the pin neutralised the waiter's chain stays unlocked (the first test is red)."""
    cache, nodes = _tree()
    monkeypatch.setattr(type(cache), "_pin_prefetched_span", lambda self, *a, **k: 0)
    assert W.scan(_sched(cache, _req("r1", nodes))) == 0 and _locks(nodes) == [0] * 6
