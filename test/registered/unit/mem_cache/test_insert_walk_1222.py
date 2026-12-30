# SPDX-License-Identifier: Apache-2.0
"""An insert into the prefix tree walks its key by position.

Off the server the insert of a finished prompt took 36 ms on a path of 400 nodes and 550k tokens and 8 on one of 40: at every node it cut ``key = key[prefix_len:]``, a
copy of all that was left. The match had lost that in formhp-matchcache-1110; the insert has now. On the 95B the whole processing of a prefill's result, every insert in it,
is 4 ms (median, 188 passes) at 40-80k tokens and 22 (5 passes) above 400k -- that is what there is to win, not more.

  * the tree against a plain model of it (a dict of prefixes, no tree at all): the first request that brought a prefix gives its rows, every later one's rows of the same
    prefix are freed, once -- random traffic with shared prefixes, splits in the middle of a node, evictions; plain and bigram keys, pages of 1 and 4;
  * the position helpers against the slices they replace;
  * the tokens an insert copies do not grow with the nodes of the path;
  * mutants: a value slice one off, a child looked up at the wrong place.

CPU."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import random
from array import array
from unittest import mock

import pytest
import torch

from flliper.srt.mem_cache import unified_radix_cache as urc
from flliper.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams
from flliper.srt.mem_cache.radix_cache import RadixKey
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType

import test_unified_radix_cache_unittest as U


def build(eagle, page):
    with mock.patch.object(U, "get_device", lambda *a, **k: "cpu"):
        return U.build_fixture(U.CacheConfig(components=(ComponentType.FULL,), is_eagle=eagle, page_size=page, kv_size=8192, max_context_len=2048))


class Model:
    """What the tree has to say, without a tree: the rows of every prefix that was ever inserted, page by page. A unit is a token, or a pair of neighbours."""

    def __init__(self, eagle, page):
        self.eagle, self.page, self.rows = eagle, page, {}

    def units(self, ids):
        u = list(zip(ids, ids[1:])) if self.eagle else [(t,) for t in ids]
        return u[: len(u) // self.page * self.page]

    def pages(self, ids):
        u = self.units(ids)
        return [(tuple(u[: k + self.page]), k) for k in range(0, len(u), self.page)]

    def insert(self, ids, value):
        """-> (length already there, the rows of ``value`` that came too late)."""
        late, known = [], 0
        for prefix, k in self.pages(ids):
            if prefix in self.rows:
                late += value[k : k + self.page]
                known = k + self.page
            else:
                self.rows[prefix] = value[k : k + self.page]
        return known, late

    def match(self, ids):
        out = []
        for prefix, _k in self.pages(ids):
            if prefix not in self.rows:
                break
            out += self.rows[prefix]
        return out


def traffic(eagle, page, seed, rounds=70):
    cache, alloc, _pool = build(eagle, page)
    model, rnd, seen = Model(eagle, page), random.Random(seed), [[]]
    freed = []
    real = alloc.free
    with mock.patch.object(alloc, "free", lambda rows: (freed.extend(rows.tolist()), real(rows))[1]):
        for k in range(rounds):
            base = rnd.choice(seen)
            ids = base[: rnd.randrange(len(base) + 1)] + [rnd.randrange(3) for _ in range(rnd.randrange(1, 40))]       # three tokens: many shared beginnings
            seen.append(ids)
            n = len(model.units(ids))
            rows = alloc.alloc(max(page, (n + page - 1) // page * page))
            value = rows[:n].clone()
            freed.clear()
            known, late = model.insert(ids, value.tolist())
            got = cache.insert(InsertParams(key=RadixKey(array("q", ids), None), value=value))
            assert got.prefix_len == known, (k, got.prefix_len, known)
            assert sorted(freed) == sorted(late), (k, "rows freed", sorted(freed), "came too late", sorted(late))
            for probe in (ids, rnd.choice(seen)):
                m = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", probe), None)))
                assert m.device_indices.tolist() == model.match(probe), (k, probe)
    return cache, model


@pytest.mark.parametrize("eagle", [False, True])
@pytest.mark.parametrize("page", [1, 4])
def test_the_tree_says_what_a_dict_of_prefixes_says(eagle, page):
    for seed in range(6):
        cache, _ = traffic(eagle, page, seed)
        nodes, stack = 0, [cache.root_node]
        while stack:
            n = stack.pop()
            nodes += len(n.children)
            stack.extend(n.children.values())
        assert nodes > 30, "the traffic made no tree worth the name"


def test_mutants_are_caught():
    match_at, child_key_at = RadixKey.match_at, RadixKey.child_key_at

    def one_further(self, start, page_size=1):
        return child_key_at(self, min(start + 1, len(self) - 1), page_size)

    def from_the_front(self, other, start, page_size=1):
        return match_at(self, other, 0, page_size)

    for name, mutant in (("child_key_at", one_further), ("match_at", from_the_front)):
        with mock.patch.object(RadixKey, name, mutant), pytest.raises((AssertionError, IndexError, RuntimeError)):
            traffic(True, 1, 0)


@pytest.mark.parametrize("eagle", [False, True])
@pytest.mark.parametrize("page", [1, 4])
def test_a_position_says_what_the_slice_said(eagle, page):
    rnd = random.Random(7)
    for _ in range(3000):
        a = array("q", [rnd.randrange(2) for _ in range(rnd.randrange(page + 2, 40))])
        whole = RadixKey(array("q", [rnd.randrange(2) for _ in range(rnd.randrange(60))]) + a, None, is_bigram=eagle)
        whole = whole.page_aligned(page)
        node = RadixKey(a, None, is_bigram=eagle).page_aligned(page)
        start = rnd.randrange(0, max(1, len(whole) // page)) * page
        if start + page > len(whole) or not len(node):
            continue
        assert node.match_at(whole, start, page_size=page) == node.match(whole[start:], page_size=page)
        assert whole.child_key_at(start, page) == whole[start:].child_key(page)


def test_an_insert_does_not_copy_its_key_again_at_every_node():
    cache, alloc, _pool = build(True, 1)
    ids = [i % 1000 for i in range(4000)]
    copied = []
    get = RadixKey.__getitem__

    def counted(self, idx):
        out = get(self, idx)
        copied.append(len(out.token_ids))
        return out

    def insert(n):
        copied.clear()
        with mock.patch.object(RadixKey, "__getitem__", counted):
            cache.insert(InsertParams(key=RadixKey(array("q", ids[:n]), None), value=alloc.alloc(n - 1)))
        return sum(copied)

    for n in range(40, 4000, 40):                       # a path of 99 nodes, grown turn by turn
        assert insert(n) <= 3 * n, n
    path, node = 0, cache.root_node
    while node.children:
        (node,) = node.children.values()
        path += 1
    assert path > 90
    assert insert(4000) <= 3 * 4000                     # before: 99 copies of what was left, 200 000 tokens


def test_an_evicted_and_a_locked_path_take_an_insert_like_before():
    """The rows of an evicted leaf are gone, the next insert brings its own; a locked path stays."""
    cache, alloc, _pool = build(False, 1)
    a, b = list(range(100)), list(range(60)) + [7] * 40
    va = alloc.alloc(100)
    cache.insert(InsertParams(key=RadixKey(array("q", a), None), value=va.clone()))
    vb = alloc.alloc(100)
    assert cache.insert(InsertParams(key=RadixKey(array("q", b), None), value=vb.clone())).prefix_len == 60
    m = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", b), None)))
    assert m.device_indices.tolist() == va[:60].tolist() + vb[60:].tolist()
    lock = cache.inc_lock_ref(m.last_device_node)
    cache.evict(EvictParams(num_tokens=40))
    assert len(cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", a), None))).device_indices) == 60        # a's own leaf went
    vc = alloc.alloc(100)
    assert cache.insert(InsertParams(key=RadixKey(array("q", a), None), value=vc.clone())).prefix_len == 60
    assert cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", a), None))).device_indices.tolist() == va[:60].tolist() + vc[60:].tolist()
    assert cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", b), None))).device_indices.tolist() == va[:60].tolist() + vb[60:].tolist()
    assert lock is not None
    assert isinstance(cache, urc.UnifiedRadixCache) and torch.is_tensor(vc)
