# SPDX-License-Identifier: Apache-2.0
"""The runtime's radix tree for a model that keeps a conversation's state itself (DeepSeek-V4.1: ``models/deepseek_v41_keep``).

Everything a tree does is :class:`RadixCache`'s: which tokens are known, where conversations part, what a running request holds, what goes first. Its values are pages of the runtime's token pool; nothing
is stored in that pool, a page is the name the model's rows of these tokens go by. Added here: the places on a path where the model can take a conversation up again (``marks`` of a node: tokens from its
beginning, the model's anchor there), and that a match ends at the last of them -- if every row in front of it is still there and the anchor is of these very tokens. The model is told what the tree
keeps (:meth:`_stands`) and what it gives up (:meth:`_delete_leaf`).

A WALK COPIES NOTHING. RadixCache's cuts what is left of the text off at every node, 8 bytes a token each time: with conversations of 500 000 tokens in some hundred nodes a match took 21 ms, a waiting prompt was matched a
dozen times, and the scheduler's thread came too late for the rounds of the others. Here a place in the text goes along the path instead (SGLang's PR 53027, Apache-2.0, does the same to its match; the walk of an insert is
RadixCache's own, in that form). And who asks again whether another match would come out has an answer for it (:meth:`changed`).

One process decides: under Form B the partner cards have left the scheduler (formhp_detach)."""

from __future__ import annotations

import dataclasses
import logging
import time
from typing import Any, List, Optional, Tuple

import numpy as np
import torch

from flliper.srt.mem_cache import host_lists
from flliper.srt.mem_cache.base_prefix_cache import EvictParams, EvictResult, InsertParams, MatchPrefixParams, MatchResult
from flliper.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode

logger = logging.getLogger(__name__)


class _Owed(list):
    """The places of leaves that are gone, until the token pool gets them back."""

    free = list.append


class StateRadixCache(RadixCache):
    """``keeper``: the model's half (``deepseek_v41_keep.Keeper``)."""

    #: nodes in the tree whose rows were computed wrong (formhp_nan_purge has marked them, and all that hangs below them)
    _nan_marks_live = 0

    def __init__(self, params: Any, keeper: Any):
        self.owed = _Owed()
        self.keeper, self.whole = keeper, False                      # ``whole``: a match is as long as the tokens say
        self.at_hand = 0                                             # tokens of the prompt that was asked for last
        self.turns = 0                                               # how often a text or an anchor has come or gone (:meth:`changed`)
        super().__init__(params)
        if self.page_size != keeper.page:
            raise ValueError(f"the model's rows go by pages of {keeper.page} tokens, the tree's have {self.page_size} (--page-size {keeper.page})")
        keeper.tree = self

    def reset(self) -> None:
        super().reset()
        self.turns += 1
        self.owed.clear()                                            # (whoever resets the tree clears the token pool)
        self.keeper.reset()

    # -- a prompt comes
    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        if params.req is not None:
            self.at_hand = len(params.key.token_ids)
            params.req._state_pages = None                           # (:meth:`remind`)
        r = super().match_prefix(params)
        if self.whole or self.disable:
            return r
        node, end, at, _a = self._last_place(params, r)
        if node is None:
            return self._empty_match_result
        if at < end:
            node = self._split_node(node.key, node, len(node.key) - (end - at))
        if params.req is not None:
            params.req._state_pages = pages = self.pages(r.device_indices[:at])
            self.keeper.expects(params.req, pages)
        return MatchResult(device_indices=r.device_indices[:at], last_device_node=node, last_host_node=node, best_match_node=node)

    def _match_prefix_helper(self, node: TreeNode, key: RadixKey) -> Tuple[List[Any], TreeNode]:
        """Every way into the tree by a text goes through here. It ends in front of a node that was computed wrong, from the moment that is marked, whether anybody can take it out or not: neither its rows nor the places to go on
        from behind it are found again."""
        now, values, at, n, page, marks = time.monotonic(), [], 0, len(key), self.page_size, self._nan_marks_live
        node.last_access_time = now
        while n - at >= page:
            child = node.children.get(key.child_key_at(at, page))
            if child is None or marks and getattr(child, "_nan_poisoned", False):
                break
            child.last_access_time = now
            same = child.key.match_at(key, at, page)
            if same < len(child.key):
                node = self._split_node(child.key, child, same)
                values.append(node.value)
                break
            values.append(child.value)
            node, at = child, at + same
        return values, node

    def _right(self, node: TreeNode, key: RadixKey) -> int:
        """So many tokens of ``key`` lie in front of the first marked node on its path (all of them: there is none)."""
        at, n, page = 0, len(key), self.page_size
        while n - at >= page:
            node = node.children.get(key.child_key_at(at, page))
            if node is None:
                break
            if getattr(node, "_nan_poisoned", False):
                return at
            same = node.key.match_at(key, at, page)
            at += same
            if same < len(node.key):
                break
        return n

    def _insert_helper(self, node: TreeNode, key: RadixKey, value: Any, priority: int = 0, chunked: bool = False) -> Tuple[int, TreeNode]:
        """RadixCache's, step by step, with a place in the text for what it cuts off."""
        now, at, n, page, priority = time.monotonic(), 0, len(key), self.page_size, 0 if priority is None else priority
        node.last_access_time = now
        node.priority = max(node.priority, priority)
        while n - at >= page:
            child = node.children.get(key.child_key_at(at, page))
            if child is None:
                break
            node = child
            node.last_access_time = now
            same = node.key.match_at(key, at, page)
            at += same
            if same < len(node.key):
                node = self._split_node(node.key, node, same)
            node.priority = max(node.priority, priority)
            self._inc_hit_count(node, chunked)
        if at < n:
            new = TreeNode(priority=priority)
            new.parent, new.key, new.value = node, key[at:] if at else key, value[at:].clone()
            self._inc_hit_count(new, chunked)
            node.children[new.key.child_key(page)] = new
            self.evictable_size_ += len(new.key)
            self._update_leaf_status(node)
            self._update_leaf_status(new)
            self._record_store_event(new)
            node = new
            self.turns += 1
        return at, node

    def changed(self) -> Tuple[int, ...]:
        """The same as before: the last match of a prompt would come out again. (Texts and anchors that came or went, nodes marked as wrong, anchors the model has, ends of answers that still stand on the card.) What the model
        gives up on its own of a text's rows is not in it; whoever goes on from a match asks for it anew."""
        k, wrong = self.keeper, int(self._nan_marks_live)
        if wrong:                                                    # (where taking them out has failed every text is marked at its beginning, and the count may be what it was: formhp_nan_purge._none_is_found)
            wrong += sum(getattr(x, "_nan_poisoned", False) for x in self.root_node.children.values()) << 32
        return self.turns, wrong, len(getattr(k, "held", ())), sum(getattr(s, "end", None) is not None for s in getattr(k, "seats", ()))

    def _last_place(self, params: MatchPrefixParams, r: MatchResult) -> Tuple[Optional[TreeNode], int, int, Any]:
        """The last place on the matched path the model can go on from: its node, where that ends, the place, the anchor. No node: none, and the model is told why."""
        ids, known, req = np.array(params.key.token_ids, np.int64), len(r.device_indices), params.req
        if not known:
            why = "nothing is kept" if not self.root_node.children else "no conversation kept begins with these tokens (or with this strength of the projection)"
            self.keeper.nothing(req, why)
            return None, 0, 0, None
        there = self.keeper.there(self.pages(r.device_indices)) * self.page_size
        plain = req is not None and not any(getattr(req, x, False) for x in ("return_logprob", "return_hidden_states", "is_prefill_only"))
        why = f"{known} tokens are known, no place to go on from in front of their end" if there >= known else f"{known} tokens are known, the rows of those behind {there} are gone"
        for node, end, at, a in self._places(r.last_device_node, known):
            if at <= there and at < len(ids):                        # (at least the last token is computed: its row names the first one of the answer)
                no = self.keeper.serves(a, at, ids, plain)
                if no is None:
                    return node, end, at, a
                why = f"{known} tokens are known, but {no}" if no != "gone" else why
        self.keeper.nothing(req, why)
        return None, 0, 0, None

    def _places(self, node: TreeNode, end: int):
        """(node, its end, place, anchor) on the path to ``node``, the last one first."""
        while node is not self.root_node:
            start = end - len(node.key)
            for off, a in sorted(getattr(node, "marks", ()), key=lambda m: -m[0]):
                yield node, end, start + off, a
            node, end = node.parent, start

    def remind(self, req: Any) -> bool:
        """What another match of this waiting prompt would do beside finding the same (:meth:`changed`): the model hears of its rows again -- it has not begun to fetch them if another copy was under way --, and its path counts as
        used now, so that nobody's text goes in its place. False = the model has a place for it, and no longer all of its rows: a match finds an earlier place. (It is a forecast in either case, for the price and the width of its
        pass: the admission makes a match of its own, and that is what the prompt goes on from.)"""
        pages = getattr(req, "_state_pages", None)
        if pages is not None and self.keeper.seat_of(req) is not None:
            if self.keeper.there(pages) < len(pages):
                return False
            self.keeper.expects(req, pages)
        now, node = time.monotonic(), getattr(req, "last_node", None)
        while node is not None:
            node.last_access_time, node = now, node.parent
        return True

    # -- the model asks
    def known(self, req: Any) -> np.ndarray:
        """The pages the tree has of a waiting prompt."""
        return self._path(req.origin_input_ids + req.output_ids, req.extra_key)[0]

    def look(self, req: Any) -> None:
        """The place a waiting prompt goes on from is looked for now, and the model told of it."""
        self.match_prefix(MatchPrefixParams(key=RadixKey(req.origin_input_ids + req.output_ids, req.extra_key), req=req))

    def pages(self, values: Any) -> np.ndarray:
        """int32: the pages of these places in the token pool. (Worked out on the host: nothing is allocated on the card for it.)"""
        return (values.cpu().numpy()[:: self.page_size] // self.page_size).astype(np.int32)

    def _path(self, ids: Any, extra_key: Optional[str]) -> Tuple[np.ndarray, TreeNode]:
        """The pages the tree has of these tokens, and the node they end in. (Its own match joins their places into one list on the card.)"""
        key = RadixKey(ids, extra_key).page_aligned(self.page_size)
        values, node = self._match_prefix_helper(self.root_node, key) if len(key) else ([], self.root_node)
        return np.concatenate([np.zeros(0, np.int32), *(self.pages(v) for v in values)]), node

    def end_of(self, ids: np.ndarray, extra_key: Optional[str]) -> TreeNode:
        """The node the path of these tokens ends in, as far as the tree has it."""
        return self._path(_array(ids), extra_key)[1]

    def lists_bytes(self) -> int:
        """What the tree takes of the card beside a prompt's pass: three lists of places at once, 8 bytes a token each, in the allocator's whole segments -- of the prompt, when a piece of it is taken in (all of
        them, the new ones for the tree, all of them joined again), or of the longest leaf, where leaves have to go for it (its places, sorted, and the room to sort them). A post in the card's books
        (``formhp_chunk_fit.tree_lists_bytes``)."""
        n = self.at_hand
        if self.disable or not n or host_lists.here(self.req_to_token_pool):
            return 0
        if self.evictable_leaves and self.token_to_kv_pool_allocator.available_size() < n:
            n = max(n, max(len(x.key) for x in self.evictable_leaves))
        segment = (20 if 8 * n > 1 << 20 else 2) << 20
        return -(-3 * 8 * n // segment) * segment

    def anchor(self, ids: np.ndarray, extra_key: Optional[str], at: int) -> Any:
        """The anchor a prompt that begins with ``ids`` goes on from at ``at``: the one its match has found."""
        pages, last = self._path(_array(ids[:at]), extra_key)
        if len(pages) * self.page_size == at:
            for _node, _end, p, a in self._places(last, at):
                if p < at:
                    break
                if self.keeper.serves(a, at, ids, True) is None:
                    return a
        return None

    def drop_oldest(self, but: Optional[np.ndarray] = None) -> bool:
        """The leaf used longest ago goes, for the room its rows take in the model's store. Asked inside a prompt's pass: the token pool makes its list of free pages anew for every leaf it gets back (4 MiB for a
        million tokens), and that would stand in the pass's memory from then on -- it gets this one behind the pass (:meth:`_give_back`). ``but``: not a leaf with one of these pages."""
        if but is not None and self.evictable_leaves:
            oldest = min(self.evictable_leaves, key=self.eviction_strategy.get_priority)
            if np.isin(self.pages(oldest.value), but).any():
                return False
        pool, self.token_to_kv_pool_allocator = self.token_to_kv_pool_allocator, self.owed
        try:
            return super().evict(EvictParams(num_tokens=1)).num_tokens_evicted > 0
        finally:
            self.token_to_kv_pool_allocator = pool

    def cut(self, node: TreeNode, n: int) -> None:
        """The first ``n`` tokens of ``node`` become a node of their own in front of it, as far as they are whole pages."""
        n = n // self.page_size * self.page_size
        if 0 < n < len(node.key):
            self._split_node(node.key, node, n)

    def drop_leaf(self, node: TreeNode) -> None:
        """This leaf goes now, whoever used it last: it was computed wrong (formhp_nan_purge, between two rounds). Nobody holds it, nothing hangs below it."""
        self.token_to_kv_pool_allocator.free(node.value)
        self._delete_leaf(node)
        self._record_remove_event(node)

    def stood_on(self, req: Any) -> Optional[TreeNode]:
        """The end of what the tree has of an answer that waits for the others' rows (:meth:`Keeper.pauses`): it has left the card, and its beginning is out. None: this one does not wait like that."""
        return next((node for r, node in self.keeper.paused if r is req), None)

    def _give_back(self) -> int:
        """-> tokens' places the pool has got back."""
        n = 0
        while self.owed:
            self.token_to_kv_pool_allocator.free(self.owed[-1])
            n += len(self.owed.pop())
        return n

    def evict(self, params: EvictParams) -> EvictResult:
        n = self._give_back()
        if n >= params.num_tokens:
            return EvictResult(num_tokens_evicted=n)
        r = super().evict(dataclasses.replace(params, num_tokens=params.num_tokens - n))
        return dataclasses.replace(r, num_tokens_evicted=r.num_tokens_evicted + n)

    # -- what is kept, and what no longer
    def cache_unfinished_req(self, req: Any, chunked: bool = False) -> None:
        self._give_back()
        self.whole = True
        try:
            super().cache_unfinished_req(req, chunked=chunked)
        finally:
            self.whole = False
        self._stands(req, req.get_fill_ids(), False)

    def cache_finished_req(self, req: Any, is_insert: bool = True) -> None:
        self._give_back()
        ids = (req.origin_input_ids + req.output_ids)[: req._cache_commit_len()]
        seat = self.keeper.of(req)
        super().cache_finished_req(req, is_insert=is_insert and seat is not None)             # (what the model has never begun has no rows: nobody could go on from it)
        self._stands(req, ids, True)
        if seat is not None and not self.disable:
            self.keeper.leave(seat)
            self._give_back()

    def _stands(self, req: Any, ids: Any, over: bool) -> None:
        """The conversation on the card is this request's, ``ids``: the tables there hold the rows of its path, its new anchors get their places on it. Only as far as the model says it has computed these
        very tokens: it may be further than the runtime, or a pass of it has failed. (A request that is given up in front of its first pass is not on the card.)"""
        seat = None if self.disable else self.keeper.of(req)
        if seat is None:
            return
        with self.keeper.about(seat):
            pages, node = self._path(ids, req.extra_key)
            good = self.keeper.agrees(np.array(ids, np.int64))
            self.keeper.stands(pages[: good // self.page_size])
            new, end = self.keeper.anchors(good, over), len(pages) * self.page_size
            for a in new:
                self._mark(node, end, a)
                if not a.marks:
                    self.keeper.drop(a)
            self.keeper.trim([a for *_at, a in self._places(node, end)])
            for a in new:
                self.keeper.tell(a)

    def bring(self, ids: np.ndarray, extra_key: Optional[str], places: np.ndarray, a: Any, known: int = 0) -> bool:
        """A conversation comes back from the disk tier (``deepseek_v41_keep.Keeper.bring``): the pages the tree does not have get places in the token pool, all of them their rows' places, the anchor its place on the path."""
        k, p, pool = self.keeper, self.page_size, self.token_to_kv_pool_allocator
        n = (known + len(places)) * p
        if self.disable or not n or len(ids) != n or a.rows is None or max(a.sums) > n:
            k.unlend(places)
            return False
        self._give_back()
        key = RadixKey(_array(ids), extra_key).page_aligned(p)
        if self._nan_marks_live and self._right(self.root_node, key) < len(key):
            k.unlend(places)                                         # (what was computed wrong of this text is still here, and waits to go)
            return False
        had, node = self._match_prefix_helper(self.root_node, key)
        if sum(len(v) for v in had) < known * p or k.there(np.concatenate([np.zeros(0, np.int32), *(self.pages(v) for v in had)])[:known]) < known:
            k.unlend(places)                                         # (they have gone since they were looked for)
            return False
        need = n - sum(len(v) for v in had)
        self.inc_lock_ref(node)                                      # (what is there does not go for the room of the rest)
        try:
            if need > pool.available_size():
                self.evict(EvictParams(num_tokens=need - pool.available_size()))
            got = pool.alloc(need) if need else None
            if need and got is None:
                k.unlend(places)
                return False
            if need:
                self.insert(InsertParams(key=key, value=torch.cat([*had, got.to(torch.int64)])))
        finally:
            self.dec_lock_ref(node)
        pages, node = self._path(_array(ids), extra_key)
        k.adopt(pages[known:], places)
        k.held[a] = None
        self._mark(node, n, a)
        k.trim([x for *_at, x in self._places(node, n)])
        return bool(a.marks)

    def _mark(self, node: TreeNode, end: int, a: Any) -> None:
        for at in sorted((p for p in a.sums if p <= end), reverse=True):
            while end - len(node.key) >= at:
                node, end = node.parent, end - len(node.key)
            off, marks = at - (end - len(node.key)), getattr(node, "marks", [])
            for o, old in marks:
                if o == off:
                    self.keeper.let_go(old)
            a.marks += 1
            node.marks = [m for m in marks if m[0] != off] + [(off, a)]
            self.turns += 1

    def _split_node(self, key: RadixKey, child: TreeNode, split_len: int) -> TreeNode:
        new, marks = super()._split_node(key, child, split_len), getattr(child, "marks", [])
        new.marks, child.marks = [m for m in marks if m[0] <= split_len], [(off - split_len, a) for off, a in marks if off > split_len]
        if getattr(child, "_nan_poisoned", False):
            new._nan_poisoned = True
        return new

    def _delete_leaf(self, node: TreeNode) -> None:
        self.keeper.forget(self.pages(node.value))                   # (first: these pages are somebody else's from now on)
        super()._delete_leaf(node)
        self.turns += 1
        for _off, a in getattr(node, "marks", ()):
            self.keeper.let_go(a)


def _array(ids: np.ndarray) -> Any:
    from array import array

    out = array("q")
    out.frombytes(ids.astype(np.int64).tobytes())
    return out


def cache_for(ctx: Any) -> Optional[Any]:
    """The cache of a model that keeps its conversations' state itself; None = the model does not. (``ctx``: registry.TreeCacheBuildContext)"""
    model = getattr(getattr(ctx.tp_worker, "model_runner", None), "model", None)
    if not hasattr(type(model), "keeps_conversations") or ctx.disable_radix_cache:
        return None
    from flliper.srt.mem_cache.chunk_cache import ChunkCache

    why = model.keeps_conversations()
    if why is None:
        logger.info("STATE-RADIX: the model keeps its conversations' state, the tree knows their tokens (pages of %d, anchors: models/deepseek_v41_keep)", ctx.params.page_size)
        return StateRadixCache(ctx.params, model.keeper)
    logger.info("STATE-RADIX: every prompt is read from its first token on (%s)", why)
    return ChunkCache(ctx.params)
