# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-FREE-SEGMENT): a tree node's rows go back to the K/V pool without a wait for the card (allocator/paged.free_segment, after SGLang #32701).

* the free list is the one ``free`` leaves, id for id: page sizes 1, 4 and 64, pages in any order, both kinds of list; the listeners hear the same rows;
* nothing asks the card: no ``torch.unique``, no number read back;
* rows that are not what a node's are -- a page with a foreign row, a page twice -- are never handed out: the entry door's sentinel stands in their place, by name, and is taken out again;
* what is no whole pages, a window of staged frees, the door off: the old way, said once; the switch off: the old way, unsaid;
* the real tree over the real allocator, two of them side by side through the same life -- prompts read piece by piece, given up in the middle, two sessions on one prefix, room made again and again:
  the same free list after every step, and no page in two hands."""
import logging
import random

import pytest
import torch

from flliper.srt.mem_cache.allocator import paged as P
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from flliper.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams
from flliper.srt.mem_cache.cache_init_params import CacheInitParams
from flliper.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from flliper.srt.mem_cache.radix_cache import RadixKey
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from flliper.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

ENV = "FLLIPER_FORMHP_FREE_SEGMENT"


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(P, "segment_ordered", lambda: True)


def _alloc(pages=64, page=4, need_sort=False, kv=None):
    return PagedTokenToKVPoolAllocator(pages * page, page_size=page, dtype=torch.float16, device="cpu", kvcache=kv, need_sort=need_sort)


def _rows(pages, page):
    return (torch.tensor(pages, dtype=torch.int64)[:, None] * page + torch.arange(page)).reshape(-1)


def _lists(a):
    return a.free_pages.tolist(), a.release_pages.tolist()


def _door(a):
    return a.door_entry_counts(a._door.tolist())


@pytest.mark.parametrize("need_sort", [False, True])
@pytest.mark.parametrize("page", [1, 4, 64])
def test_the_free_list_is_the_one_free_leaves(page, need_sort):
    new, old, heard = _alloc(page=page, need_sort=need_sort), _alloc(page=page, need_sort=need_sort), {"new": [], "old": []}
    for a, k in ((new, "new"), (old, "old")):
        a.register_free_listener(lambda rows, _k=k: heard[_k].append(rows.tolist()))
        a.alloc(40 * page)                                                       # pages 1 .. 40 are out
    for pages in ([7], [3, 1, 2], [40, 12, 13, 14, 8], list(range(20, 30))):
        new.free_segment(_rows(pages, page), start_pos=5 * page)
        old.free(_rows(pages, page))
        assert _lists(new) == _lists(old)
    assert heard["new"] == heard["old"] and len(heard["new"]) == 4
    # ... and it is the list this allocator keeps them in: beside the open one where it sorts before it hands out
    kept = new.release_pages if need_sort else new.free_pages
    assert kept[:19].tolist() == [*range(20, 30), 8, 12, 13, 14, 40, 1, 2, 3, 7] and (not need_sort or new.free_pages[0] == 41)
    assert _door(new) == {}
    taken = [a.alloc(8 * page).tolist() for a in (new, old)]
    assert taken[0] == taken[1]


def test_nothing_asks_the_card(monkeypatch):
    a = _alloc(page=64)
    a.alloc(20 * 64)
    a.free_segment(_rows([9], 64))                                               # (the door's tensor and the line are made once)
    for name in ("item", "tolist", "nonzero", "cpu", "__bool__", "__int__", "__index__"):
        monkeypatch.setattr(torch.Tensor, name, lambda self, *x, _n=name, **k: pytest.fail(f"the release waited for the card through {_n}"))
    monkeypatch.setattr(torch, "unique", lambda *x, **k: pytest.fail("the release asked how many pages there are"))
    monkeypatch.setattr(a, "_watch", lambda *x: None)                            # (the witness reads a host tensor on the spot; on a card it copies aside and asks an event: its own tests)
    a.free_segment(_rows([5, 4, 11], 64), start_pos=128)
    monkeypatch.undo()
    assert a.free_pages[:4].tolist() == [4, 5, 11, 9]


@pytest.mark.parametrize("name, spoil, lost, back", [
    ("a foreign row inside a page", lambda r: r.index_put((torch.tensor([6]),), torch.tensor(33)), 1, [3, 9]),
    ("the first row is another page's", lambda r: r.index_put((torch.tensor([4]),), torch.tensor(33)), 1, [3, 9]),
    ("two halves of two pages", lambda r: torch.cat((r[:4], r[6:8], r[4:6] + 8, r[8:])), 1, [3, 9]),
    ("the same page twice", lambda r: torch.cat((r[:4], r[:4], r[8:])), 1, [3, 9]),
])
def test_rows_that_are_no_nodes_are_lost_by_name_and_never_handed_out(name, spoil, lost, back, caplog):
    a = _alloc(page=4)
    a.alloc(20 * 4)
    free_before = a.free_pages.tolist()
    a.free_segment(spoil(_rows([3, 5, 9], 4)))
    assert _door(a) == {"free_segment": lost}
    with caplog.at_level(logging.ERROR, logger=P.logger.name):
        a.door_poll()
    assert any("ALLOC-DOOR ENTRY" in m and "free_segment" in m for m in caplog.messages)
    assert sorted(a.free_pages.tolist()) == sorted(back + free_before), "the page in question goes to nobody, the others are free"


@pytest.mark.parametrize("name, act, word", [
    ("a page that is not whole", lambda a, r: a.free_segment(r[:-1]), "no whole pages"),
    ("a start inside a page", lambda a, r: a.free_segment(r, start_pos=2), "begin inside a page"),
    ("the door is off", lambda a, r: a.free_segment(r), "door is off"),
])
def test_what_is_no_run_of_whole_pages_goes_the_old_way_and_says_so_once(monkeypatch, caplog, name, act, word):
    if "door" in name:
        monkeypatch.setenv("FLLIPER_ALLOC_DOOR", "0")
    new, old = _alloc(page=4), _alloc(page=4)
    with caplog.at_level(logging.INFO, logger=P.logger.name):
        for pages in ([3, 5, 9], [2, 1]):
            for a in (new, old):
                a.alloc(10 * 4) if a.free_pages.numel() == a.num_pages else None
            r = _rows(pages, 4)
            try:
                act(new, r)
            except RuntimeError as exc:
                raise AssertionError(f"rows that are no whole pages were taken for pages: {exc}") from exc
            old.free(r[:-1] if "whole" in name else r)
            assert _lists(new) == _lists(old)
    said = [m for m in caplog.messages if "FORMHP-FREE-SEGMENT" in m]
    assert len(said) == 1 and word in said[0]


def test_a_window_of_staged_frees_stays_one():
    a = _alloc(page=4)
    a.alloc(10 * 4)
    a.free_group_begin()
    a.free_segment(_rows([3, 5], 4))
    assert a.free_pages.tolist() == list(range(11, 65)), "nothing is free before the window ends"
    a.free_segment(_rows([2], 4))
    a.free_group_end()
    assert a.free_pages.tolist()[:3] == [2, 3, 5]


def test_switched_off_it_is_free(monkeypatch, caplog):
    monkeypatch.setenv(ENV, "0")
    a, seen = _alloc(page=4), []
    a.alloc(8)
    monkeypatch.setattr(a, "free", lambda rows: seen.append(rows.tolist()))
    with caplog.at_level(logging.INFO, logger=P.logger.name):
        a.free_segment(_rows([2], 4))
    assert seen == [_rows([2], 4).tolist()] and not [m for m in caplog.messages if "FREE-SEGMENT" in m]


def test_where_no_order_is_made_the_switch_does_nothing_and_says_so_once(monkeypatch, caplog):
    """Rows cleared on another stream are read there; where nobody knows the planner's stream it may have given their memory away by then. ``free`` waits for the card, so it stays the way."""
    monkeypatch.setattr(P, "segment_ordered", lambda: False)
    monkeypatch.setattr(P, "_SEGMENT_SHUT_SAID", [False])
    a, seen = _alloc(page=4), []
    a.alloc(8)
    monkeypatch.setattr(a, "free", lambda rows: seen.append(rows.tolist()))
    with caplog.at_level(logging.WARNING, logger=P.logger.name):
        a.free_segment(_rows([2], 4)), a.free_segment(_rows([1], 4))
    assert seen == [_rows([2], 4).tolist(), _rows([1], 4).tolist()] and sum("stays off" in m for m in caplog.messages) == 1 and not P.free_segment_on()
    monkeypatch.setenv(ENV, "0")
    assert not P.free_segment_on()


# ---- the tree over it ----------------------------------------------------------------------------------------------------------------------------------------------------------------
PAGE = 4


class World:
    """The operation's tree over the operation's allocator; the requests are this side's: what they hold, and what the tree took from them."""

    def __init__(self, pages=48):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=PAGE))
        kv = MHATokenToKVPool(size=pages * PAGE, page_size=PAGE, dtype=torch.float16, head_num=2, head_dim=4, layer_num=1, device="cpu", enable_memory_saver=False)
        self.a = _alloc(pages=pages, page=PAGE, kv=kv)
        self.t = UnifiedRadixCache(params=CacheInitParams(req_to_token_pool=ReqToTokenPool(size=8, max_context_len=512, device="cpu", enable_memory_saver=False),
                                                          token_to_kv_pool_allocator=self.a, page_size=PAGE, disable=False, tree_components=(ComponentType.FULL,)))
        self.held = {}

    def begin(self, rid, text):
        m = self.t.match_prefix(MatchPrefixParams(key=RadixKey(list(text))))
        self.t.inc_lock_ref(m.last_device_node)
        self.held[rid] = [list(text), m.device_indices.to(torch.int64).clone(), m.last_device_node]
        return int(m.device_indices.numel())

    def piece(self, rid, n):
        """The next ``n`` rows of a prompt: room is made, the rows are taken, what is whole goes to the tree, which hands the request its own copy of what it knew already."""
        text, rows, node = self.held[rid]
        n = min(n, (len(text) - rows.numel()) // PAGE * PAGE)
        if n <= 0:
            return False
        lack = n - int(self.a.available_size())
        if lack > 0:
            self.t.evict(EvictParams(num_tokens=lack))
        got = self.a.alloc(n)
        if got is None:
            return False
        had, rows = int(rows.numel()), torch.cat((rows, got.to(torch.int64)))
        self.t.insert(InsertParams(key=RadixKey(text[: rows.numel()]), value=rows.clone(), prev_prefix_len=had))      # (what somebody else read meanwhile the tree has: it frees ours, from ``had`` on)
        m = self.t.match_prefix(MatchPrefixParams(key=RadixKey(text[: rows.numel()])))
        self.t.inc_lock_ref(m.last_device_node)
        self.t.dec_lock_ref(node)
        self.held[rid] = [text, m.device_indices.to(torch.int64).clone(), m.last_device_node]
        return True

    def end(self, rid):
        """Answered or given up in the middle: the tree keeps what it has, the request lets go."""
        self.t.dec_lock_ref(self.held.pop(rid)[2])

    def owners(self):
        """Every page in one hand: the free list, or one node of the tree."""
        free, out, stack = self.a.free_pages.tolist() + self.a.release_pages.tolist(), [], [self.t.root_node]
        while stack:
            node = stack.pop()
            stack += list(node.children.values())
            v = node.component_data[ComponentType.FULL].value
            if v is not None and node is not self.t.root_node:
                out += sorted(set((v // PAGE).tolist()))
        both = free + out
        assert len(both) == len(set(both)), "a page in two hands"
        return len(free), len(out)


@pytest.mark.parametrize("seed", range(6))
def test_the_tree_lives_the_same_life_with_and_without_it(monkeypatch, seed):
    rnd, new, old, texts, freed = random.Random(seed), World(), World(), {}, []
    seen = PagedTokenToKVPoolAllocator.free_segment
    monkeypatch.setattr(PagedTokenToKVPoolAllocator, "free_segment", lambda self, rows, **k: (freed.append((self is new.a, int(rows.numel()))), seen(self, rows, **k))[1])
    stem, n = [rnd.randrange(50) for _ in range(40)], 0
    for step in range(160):
        what = rnd.random()
        if what < 0.35 and len(texts) < 3:
            n += 1
            texts[n] = stem[: rnd.randrange(0, 40)] + [rnd.randrange(50) for _ in range(rnd.randrange(5, 60))]          # two sessions share a prefix, cut anywhere
            job = lambda w: w.begin(n, texts[n])                                 # noqa: E731, B023
        elif what < 0.85 and texts:
            rid, rows = rnd.choice(sorted(texts)), rnd.choice((4, 8, 20))
            job = lambda w: w.piece(rid, rows)                                   # noqa: E731, B023
        elif texts:
            rid = rnd.choice(sorted(texts))
            del texts[rid]
            job = lambda w: w.end(rid)                                           # noqa: E731, B023
        else:
            continue
        said = []
        for w, on in ((new, "1"), (old, "0")):
            monkeypatch.setenv(ENV, on)
            said.append(job(w))
        assert said[0] == said[1] and _lists(new.a) == _lists(old.a) and new.owners() == old.owners(), step
    assert sum(1 for mine, _r in freed if mine) >= 10, "the pool never filled: this life says nothing"
    assert _door(new.a) == {}, "a node's rows are whole pages in their order"
