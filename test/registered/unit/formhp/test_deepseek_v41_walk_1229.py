# SPDX-License-Identifier: Apache-2.0
"""The walk through a long conversation (mem_cache/state_radix_cache): it finds, cuts and counts what RadixCache's does, copies no text on the way, and a waiting prompt is matched again only when something has come or gone. And the
size of an expert a prompt's price asks for over and over is reckoned once (expfmt/formats/gguf)."""
import os
import sys
from array import array

os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import test_formhp_match_again_1224 as MA
import torch
from test_formhp_match_again_1224 import _clean  # noqa: F401

from flliper.srt import formhp_scheduler_hooks as H
from flliper.srt.expfmt.formats import gguf as FG
from flliper.srt.mem_cache import radix_cache as RC
from flliper.srt.mem_cache import state_radix_cache as SR
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from flliper.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams
from flliper.srt.mem_cache.cache_init_params import CacheInitParams
from flliper.srt.mem_cache.memory_pool import ReqToTokenPool
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


class Anchor:
    def __init__(self, *at):
        self.sums, self.marks, self.dead = {a: 0 for a in at}, 0, False


class Keeper:
    """The model's half, as far as the tree asks it: all rows are there, every anchor serves."""

    page = 2

    def __init__(self):
        self.held, self.seats, self.heard, self.gone, self.why, self.place, self.rows = {}, [], [], [], None, None, 1 << 30

    def reset(self):
        pass

    def there(self, pages):
        return min(len(pages), self.rows)

    def seat_of(self, req):
        return "a place" if req is self.place else None

    def serves(self, a, at, ids, plain):
        return "gone" if a.dead else None

    def expects(self, req, pages):
        self.heard.append((req, len(pages)))

    def nothing(self, req, why):
        self.why = why

    def forget(self, pages):
        self.gone.append(len(pages))

    def let_go(self, a):
        a.marks -= 1
        if a.marks <= 0:
            a.dead = True
            self.held.pop(a, None)


class Before(SR.StateRadixCache):
    """The walks as they were: RadixCache's own, in front of the first node that was computed wrong."""

    def _match_prefix_helper(self, node, key):
        if self._nan_marks_live:
            at, rest, x = 0, key, node
            while len(rest):
                x = x.children.get(rest.child_key(self.page_size))
                if x is None or getattr(x, "_nan_poisoned", False):
                    key = key if x is None else key[:at]
                    break
                n = x.key.match(rest, page_size=self.page_size)
                at, rest = at + n, rest[n:]
                if n < len(x.key):
                    break
            if not len(key):
                return [], node
        return RC.RadixCache._match_prefix_helper(self, node, key)

    _insert_helper = RC.RadixCache._insert_helper


def make(cls=SR.StateRadixCache, tokens=4096):
    pool, alloc = ReqToTokenPool(2, 64, "cpu", False), PagedTokenToKVPoolAllocator(tokens, 2, torch.float32, "cpu", None, False)
    return cls(CacheInitParams(disable=False, req_to_token_pool=pool, token_to_kv_pool_allocator=alloc, page_size=2), Keeper())


def looks(tree):
    """Everything the walks leave behind, but for the times."""
    def of(node):
        return (list(node.key.token_ids) if node.key is not None else [], [] if node.value is None or node is tree.root_node else node.value.tolist(), node.hit_count, node.priority, node.lock_ref,
                getattr(node, "_nan_poisoned", False), sorted((off, id(a)) for off, a in getattr(node, "marks", ())), sorted((repr(k), of(c)) for k, c in node.children.items()))

    return of(tree.root_node), tree.evictable_size_, sorted(tuple(x.key.token_ids) for x in tree.evictable_leaves)


def path(tree, node):
    out = []
    while node is not tree.root_node:
        out[:0], node = list(node.key.token_ids), node.parent
    return out


@pytest.mark.parametrize("seed", range(6))
def test_the_walk_finds_cuts_and_counts_what_it_did(seed):
    rng = np.random.default_rng(seed)
    new, old = make(), make(Before)
    texts, cut, wrong = [[int(x) for x in rng.integers(0, 3, 40)]], 0, 0
    for step in range(400):
        base = texts[int(rng.integers(len(texts)))]
        text = base[: int(rng.integers(0, len(base) + 1))] + [int(x) for x in rng.integers(0, 3, int(rng.integers(0, 24)))]
        key, what = (lambda: RC.RadixKey(array("q", text), None if step % 7 else "other")), rng.random()
        if what < 0.45:
            value, chunked, priority = torch.arange(len(text)) + 1000 * step, bool(rng.integers(2)), int(rng.integers(3))
            got = [t.insert(InsertParams(key=key(), value=value.clone(), chunked=chunked, priority=priority)) for t in (new, old)]
            assert got[0].prefix_len == got[1].prefix_len and path(new, got[0].last_device_node) == path(old, got[1].last_device_node)
            texts.append(text)
        elif what < 0.95:
            before = looks(new)
            found = []
            for t in (new, old):
                t.whole = True
                r = t.match_prefix(MatchPrefixParams(key=key()))
                found.append((r.device_indices.tolist(), path(t, r.last_device_node)))
            assert found[0] == found[1] and new._right(new.root_node, key()) == old._right(old.root_node, key())
            cut += looks(new) != before
        else:
            for t in (new, old):                             # (a node on this text's path was computed wrong, and all below it)
                r = t._match_prefix_helper(t.root_node, key().page_aligned(2))[1]
                below = [r] if r is not t.root_node else []
                while below:
                    x = below.pop()
                    x._nan_poisoned, t._nan_marks_live = True, 1
                    below += x.children.values()
            wrong += 1
        assert looks(new) == looks(old), step
    assert cut > 5 and wrong > 5 and len(new.root_node.children) > 2


def _long(tree, nodes=100, step=40):
    """A conversation that came piece by piece. -> its text"""
    text = array("q")
    for i in range(nodes):
        text.extend(range(1000 * i, 1000 * i + step))
        tree.insert(InsertParams(key=RC.RadixKey(array("q", text), None), value=torch.arange(len(text))))
    return text


@pytest.mark.parametrize("cls,copies", ((SR.StateRadixCache, False), (Before, True)))
def test_a_walk_copies_no_text(monkeypatch, cls, copies):
    """``copies`` = as it was: what is left of the text at every node, half of it a node on the average."""
    tree = make(cls)
    text = _long(tree)
    n, moved, real = len(text), [], RC.RadixKey.__getitem__
    monkeypatch.setattr(RC.RadixKey, "__getitem__", lambda self, idx: (lambda k: (moved.append(len(k)), k)[1])(real(self, idx)))
    tree.whole = True
    assert len(tree.match_prefix(MatchPrefixParams(key=RC.RadixKey(array("q", text), None))).device_indices) == n
    found, moved[:] = sum(moved), []
    longer = array("q", text)
    longer.extend(range(7, 17))
    assert tree.insert(InsertParams(key=RC.RadixKey(longer, None), value=torch.arange(len(longer)))).prefix_len == n
    put = sum(moved)
    assert (found > 40 * n and put > 40 * n) if copies else (found <= n and put <= n + 20), (found / n, put / n)      # (once, to whole pages; an insert keeps its new end)


def _waits():
    """A server where a prompt of a long conversation waits for its rows, matched when it came."""
    tree = make()
    text = _long(tree, 12)
    a = Anchor(len(text))
    tree.keeper.held[a] = None
    tree._mark(tree.end_of(np.array(text), None), len(text), a)
    srv = MA.Server()
    srv.s.tree_cache = tree
    req = srv.comes(MA.Req(text + array("q", range(5, 25))))
    assert len(req.prefix_indices) == len(text) and len(tree.keeper.heard) == 1
    tree.keeper.place = req
    n, real = [], tree.match_prefix
    tree.match_prefix = lambda *k, **kw: (n.append(1), real(*k, **kw))[1]
    return srv, tree, req, n, a


def _rounds(srv, k):
    for _ in range(k):
        srv.s.forward_ct += 1
        H.match_again(srv.s)


def test_a_prompt_that_waits_beside_rounds_is_not_matched_in_each(monkeypatch):
    srv, tree, req, n, _a = _waits()
    leaf = req.last_node
    was = leaf.last_access_time
    _rounds(srv, 10)
    assert not n and len(tree.keeper.heard) == 11 and tree.keeper.heard[-1] == tree.keeper.heard[0], "the model hears of its rows each time: another copy may have been under way"
    x = leaf
    while x is not tree.root_node:
        assert x.last_access_time > was, "nobody's text goes in the place of one that waits"
        x = x.parent
    monkeypatch.setattr(SR.StateRadixCache, "changed", None)            # MUTANT: as it was, by the rounds that ran
    _rounds(srv, 10)
    assert len(n) == 10


@pytest.mark.parametrize("what", ("a text comes", "a text goes", "an anchor comes", "an anchor goes", "computed wrong", "nobody is found any more", "an answer ends", "reset"))
def test_whatever_may_change_a_match_has_it_made_again(what):
    srv, tree, req, n, a = _waits()
    tree.insert(InsertParams(key=RC.RadixKey(array("q", [3, 3, 3, 3]), None), value=torch.arange(4)))
    _rounds(srv, 1)
    n.clear()
    _rounds(srv, 3)
    assert not n
    if what == "a text comes":
        tree.insert(InsertParams(key=RC.RadixKey(array("q", [4, 4]), None), value=torch.arange(2)))
    elif what == "a text goes":
        tree._delete_leaf(tree.root_node.children[(3, 3)])
    elif what == "an anchor comes":
        b = Anchor(4)
        tree.keeper.held[b] = None
        tree._mark(tree.end_of(np.array(req.origin_input_ids[:40]), None), 40, b)
    elif what == "an anchor goes":
        tree.keeper.let_go(a)
    elif what == "computed wrong":
        tree._nan_marks_live = 1
    elif what == "nobody is found any more":                            # (as many marks as before, on other nodes)
        tree._nan_marks_live = len(tree.root_node.children)
        _rounds(srv, 1)
        n.clear()
        for x in tree.root_node.children.values():
            x._nan_poisoned = True
    elif what == "an answer ends":
        tree.keeper.seats.append(type("Seat", (), {"end": a})())
    else:
        tree.reset()
    _rounds(srv, 3)
    assert len(n) == 1


def test_rows_that_have_gone_have_a_match_made_again():
    """Nothing happens in the tree when the model gives up rows of a text: the memory of a place on the card goes to somebody else."""
    srv, tree, req, n, _a = _waits()
    _rounds(srv, 3)
    tree.keeper.rows = 100
    _rounds(srv, 1)
    assert len(n) == 1 and len(req.prefix_indices) == 0, "no anchor in front of them: it is read from its beginning"


def test_several_wait_and_each_is_told_of_its_own():
    srv, tree, req, n, _a = _waits()
    other = srv.comes(MA.Req(array("q", [9, 9, 9, 9])))
    heard = tree.keeper.heard
    n.clear(), heard.clear()
    _rounds(srv, 2)
    assert not n and [r is req for r, _k in heard] == [True, True] and heard[0][1] == len(req.prefix_indices) // 2
    tree.keeper.place = other
    _rounds(srv, 1)
    assert not n and len(heard) == 2, "nothing is kept of its text"
    assert tree.remind(MA.Req(array("q")))                              # (never matched: it has no path)


def test_the_largest_expert_is_reckoned_once(monkeypatch):
    H_, I_ = 2560, 640
    count, real = [], FG.gguf_arena_slot_bytes
    monkeypatch.setattr(FG, "gguf_arena_slot_bytes", lambda *k: (count.append(1), real(*k))[1])
    monkeypatch.setattr(FG, "_LARGEST", {})
    monkeypatch.setitem(FG._BOOT, "types", {l: [(2, 2, 2), (8, 8, 8), (2, 2, 8)][l % 3] for l in range(40)})
    ask = lambda: FG._GgufOps.plan_layer_bytes(None, H_, I_, None)                                          # noqa: E731
    by_hand = lambda: max(real(l, H_, I_) for l in FG._BOOT["types"])                                       # noqa: E731
    first = ask()
    assert first == by_hand() and len(count) == 3, "layers of the same types once"
    count.clear()
    assert [ask() for _ in range(50)] == [first] * 50 and not count
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_ROW_PAD", "0")
    assert ask() == by_hand() < first, "a switch is asked each time"
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_ROW_PAD")
    monkeypatch.setitem(FG._BOOT, "types", {0: (2, 2, 2)})
    assert ask() == by_hand() < first, "another checkpoint"
    monkeypatch.setitem(FG._BOOT, "types", {})
    with pytest.raises(FG.ExpertFormatError):
        ask()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
