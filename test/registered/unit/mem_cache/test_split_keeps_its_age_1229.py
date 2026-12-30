"""What was not used for the longest time leaves first -- also the rest of a long text of which only the end has left (pdflip/evict_fit), or which was published in pieces.

A split counts as a use in ``_split_node``: the match and the insert that call it are one. An eviction that takes only the end of a leaf asked the same split, and the head it left on the card was the youngest of all from then on: the
next room was made with the conversations that had been used since. On the real tree of test_evict_fit_spill_memo_1021."""

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_evict_fit_spill_memo_1021 as E  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType  # noqa: E402
from flliper.srt.pdflip import pp_slot_fidelity as SF  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

OLD, YOUNG = 1, 1000                                                              # first tokens of the two texts


@pytest.fixture
def t(monkeypatch):
    monkeypatch.setenv(SF.ENV, "1")
    t = E._Tree()
    t.insert(range(OLD, OLD + 200))
    t.insert(range(YOUNG, YOUNG + 60))
    t.old, t.young = t.node_at(OLD, 200), t.node_at(YOUNG, 60)
    t.back(t.old)
    t.back(t.young)
    t.asked = lambda first, n: len(t.cache.match_prefix(MatchPrefixParams(key=RadixKey(list(range(first, first + n)), None))).device_indices)
    t.on_card = lambda first, n: sum(len(x.key) for x in _path(t.cache, first) if not x.evicted)
    return t


def _path(tree, first):
    node = next((n for n in tree.root_node.children.values() if n.key.token_ids[0] == first), None)
    while node is not None:
        yield node
        node = next(iter(node.children.values()), None)


def test_the_rest_of_the_old_text_goes_before_the_younger_one(t):
    """MUTANT: the split makes the rest young; the second eviction takes the younger text."""
    assert t.evict(30) == 30 and (t.on_card(OLD, 200), t.on_card(YOUNG, 60)) == (170, 60)
    assert t.evict(50) == 50 and (t.on_card(OLD, 200), t.on_card(YOUNG, 60)) == (120, 60)
    assert t.evict(120) == 120 and (t.on_card(OLD, 200), t.on_card(YOUNG, 60)) == (0, 60)
    assert t.evict(10) == 10 and t.on_card(YOUNG, 60) == 50


def test_both_halves_are_as_old_as_the_text_was(t):
    """The end lies in host RAM from now on, where the order is the same time."""
    used = t.old.last_access_time
    t.evict(30)
    assert t.old.evicted and t.old.last_access_time == t.old.parent.last_access_time == used < t.young.last_access_time


def test_a_text_that_is_asked_for_again_is_young_as_ever(t):
    """A match that ends inside a node splits it, and that is a use: the younger text of before goes first then."""
    t.cache.match_prefix(MatchPrefixParams(key=RadixKey(list(range(OLD, OLD + 100)), None)))
    assert t.old.parent is not t.cache.root_node and len(t.old.key) == 100
    t.evict(20)
    assert (t.on_card(OLD, 200), t.on_card(YOUNG, 60)) == (200, 40)


def test_a_text_published_in_pieces_keeps_its_place_among_the_states(monkeypatch):
    """MUTANT: its state is the last one to leave the card, behind those of the texts used since."""
    monkeypatch.setenv(SF.ENV, "1")
    t = E._Tree()
    for first, n in ((OLD, 200), (YOUNG, 60), (3000, 60)):
        rows, state = t.alloc.alloc(n), t.cache.components[ComponentType.MAMBA]._alloc_mamba_slot()
        t.cache.insert(InsertParams(key=RadixKey(list(range(first, first + n)), None), value=rows.to(dtype=torch.int64), mamba_value=state))
    old = t.node_at(OLD, 200)
    used, lru = old.last_access_time, t.cache.lru_lists[ComponentType.MAMBA]
    assert lru.get_lru_no_lock() is old
    tail = t.cache._pdflip_split_for_publish(old, 64)
    pieces = list(_path(t.cache, OLD))
    assert tail is old and [len(p.key) for p in pieces] == [64, 64, 64, 8] and {p.last_access_time for p in pieces} == {used}
    order, at = [], lru.get_lru_no_lock()
    while at is not None:
        order.append(at.key.token_ids[0])
        at = lru.get_prev_no_lock(at)
    assert order == [OLD + 192, YOUNG, 3000]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
