# SPDX-License-Identifier: Apache-2.0
"""FORMHP-HOST-LISTS: the runtime's lists of token slots in host RAM, for a model that never reads them on the card.

The scheduler counts tokens by slots of a pool: which are free (the allocator), which a request has (``req_to_token``), which a known beginning has (the prefix tree). For nearly every model a slot is a row of the
K/V on the card, the attention looks the rows up in these lists, and they have to be there. A model that keeps its sequence state itself (DeepSeek-V4.1) has no row there: to it a slot is a name, given out and taken
back by the scheduler, and never looked up. Its lists took the card's memory all the same, for one conversation of 1 048 576 tokens as measured: a K/V pool of one layer nobody writes 32 MiB,
``req_to_token`` 4 MiB a request and one row more, the free pages 4 MiB, the tree's 8 bytes a token; on every partner card ``req_to_token`` and the free pages, for a scheduler that has left it. Four conversations
would have taken 196 MiB of the main card and 36 of every other one.

WHO. A model says so itself: ``runtime_lists = "host"``. It promises that none of its passes reads ``out_cache_loc``, ``req_to_token`` or the pool. The runtime's attention backend does, in front of every pass it
prepares: such a model gets one that has nothing to prepare and refuses to compute (:class:`NoAttention`). Every other model goes the way it always went; the places that ask are :data:`ASKED`, one ``if`` each.

HOW. The pools are made as ever and then moved (:func:`move`): the same classes with their tensors in host RAM and what the kernels did in numpy (:class:`HostPages`, :class:`HostRows`). A batch's own tensors
stay on the card (``HostRows.device``): who asks a pool for the device to put a batch on means that. What the scheduler does with the lists (:func:`extend`, :func:`decode`, :func:`more`) launches nothing.

``FLLIPER_FORMHP_HOST_LISTS=0`` (read at the start) = on the card, as before.

Third-party projects: the pools and what they do are SGLang's (Apache-2.0, in this repository)."""

from __future__ import annotations

import logging
import os
from typing import Any, List, Optional, Sequence, Tuple

import torch

from flliper.srt.layers.attention.base_attn_backend import AttentionBackend
from flliper.srt.mem_cache.allocator.base import note_drawn
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator, get_num_new_pages
from flliper.srt.mem_cache.memory_pool import ReqToTokenPool

logger = logging.getLogger(__name__)
MARK, ENV = "FORMHP-HOST-LISTS", "FLLIPER_FORMHP_HOST_LISTS"
HOST = torch.device("cpu")
#: where the runtime asks: (module, function). Everything else of the runtime does not know of this module (tests/.../test_host_lists_1228.py holds it to that)
ASKED = (("model_executor/model_runner_kv_cache_mixin.py", "_init_pools"), ("model_executor/model_runner.py", "init_attention_backend"), ("mem_cache/common.py", "alloc_for_extend"),
         ("mem_cache/common.py", "alloc_for_decode"))


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def wanted(model: Any) -> bool:
    """Does this model leave the lists alone, and may they go?"""
    return getattr(model, "runtime_lists", None) == "host" and on()


class NoAttention(AttentionBackend):
    """For a model whose attention is its own: nothing is prepared in front of a pass (the base class's methods do nothing), nothing can be computed here."""

    form_a_dcp = None
    needs_cpu_seq_lens = False

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        pass

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return 1

    def _refuse(self, *a: Any, **k: Any) -> Any:
        raise RuntimeError(f"{MARK}: this model said that it computes its attention itself (runtime_lists = \"host\"), and here the runtime is asked for it")

    forward_extend = forward_decode = forward = _refuse


class HostRows(ReqToTokenPool):
    """``req_to_token`` in host RAM. ``device`` stays the card: a batch puts its own tensors there."""

    def __init__(self, size: int, max_context_len: int, device: Any):
        super().__init__(size, max_context_len, "cpu", False)
        self.device = device

    def write(self, indices: Any, values: torch.Tensor) -> None:
        self.req_to_token[tuple(i.to(HOST) if isinstance(i, torch.Tensor) else i for i in indices)] = values.to(HOST, self.req_to_token.dtype)


class HostPages(PagedTokenToKVPoolAllocator):
    """The free pages in host RAM. What comes back is kept beside the free list and sorted into it when that runs out: a list of millions is not written anew for every answer.
    (Nobody looks for pages that lie side by side, as the class it comes from does for a prompt: a name has no neighbours.)"""

    def __init__(self, size: int, page_size: int, dtype: torch.dtype, kvcache: Any):
        super().__init__(size, page_size, dtype, "cpu", kvcache, True)

    def alloc_extend(self, prefix_lens: torch.Tensor, prefix_lens_cpu: torch.Tensor, seq_lens: torch.Tensor, seq_lens_cpu: torch.Tensor, last_loc: torch.Tensor, extend_num_tokens: int,
                     num_new_pages: Optional[int] = None) -> Optional[torch.Tensor]:
        """``alloc_extend_kernel``: every request's tokens [prefix, seq) first fill the page its last one lies in, then new ones, off the head of the free list one request after the other."""
        ps, first, last = self.page_size, prefix_lens_cpu.tolist(), seq_lens_cpu.tolist()
        need = get_num_new_pages(seq_lens=seq_lens_cpu, page_size=ps, prefix_lens=prefix_lens_cpu) if num_new_pages is None else int(num_new_pages)
        if extend_num_tokens // ps + len(first) + 1 > len(self.free_pages):              # (as early as the class it comes from: the same slots, then)
            self.merge_and_sort_free()
        return self._take(first, last, last_loc.tolist(), need, int(extend_num_tokens))

    def _take(self, first: List[int], last: List[int], locs: List[int], need: int, tokens: int) -> Optional[torch.Tensor]:
        ps = self.page_size
        if need > len(self.free_pages):
            return None
        out, at, page = [], 0, torch.arange(ps, dtype=torch.int64)
        for a, b, loc in zip(first, last, locs):
            head = min(b - a, -a % ps)
            pages = -(-(b - a - head) // ps)
            new = self.free_pages[at: at + pages]
            self._door_pages(new)
            out += [torch.arange(loc + 1, loc + 1 + head, dtype=torch.int64), (new[:, None] * ps + page).flatten()[: b - a - head]]
            at += pages
        got = torch.cat(out)
        if at != need or int(got.numel()) != tokens:
            raise RuntimeError(f"{MARK}: {tokens} tokens in {need} new pages were counted, {int(got.numel())} in {at} are asked for ({first} -> {last})")
        note_drawn(self, self.free_pages[:need])          # (as every place that shortens the list; nobody hands this allocator filled rows today)
        self.free_pages = self.free_pages[need:]
        return got

    def alloc_decode(self, seq_lens: torch.Tensor, seq_lens_cpu: torch.Tensor, last_loc: torch.Tensor) -> Optional[torch.Tensor]:
        """``alloc_decode_kernel``: one token more for everybody."""
        last = seq_lens_cpu.tolist()
        if len(last) > len(self.free_pages):
            self.merge_and_sort_free()
        return self._take([n - 1 for n in last], last, last_loc.tolist(), sum(n % self.page_size == 1 for n in last) if self.page_size > 1 else len(last), len(last))


def move(runner: Any) -> None:
    """The pools of a model that wants them there (:func:`wanted`) into host RAM, at the end of their making."""
    if runner.is_draft_worker or not wanted(runner.model):
        return
    rows, pages, kv = runner.req_to_token_pool, runner.token_to_kv_pool_allocator, runner.token_to_kv_pool
    why = (f"the request pool is a {type(rows).__name__}" if type(rows) is not ReqToTokenPool else f"the allocator is a {type(pages).__name__}" if type(pages) is not PagedTokenToKVPoolAllocator
           else "requests hold slots already" if len(rows.free_slots) != rows.size else "")
    if why:
        logger.error("%s NOT IN USE: %s. The lists stay on the card", MARK, why)
        return
    kv_bytes, freed = 0, rows.req_to_token.numel() * rows.req_to_token.element_size() + pages.free_pages.numel() * pages.free_pages.element_size()
    for name in ("k_buffer", "v_buffer"):
        held = getattr(kv, name, None)
        if isinstance(held, (list, tuple)):
            kv_bytes += sum(t.numel() * t.element_size() for t in held)
            setattr(kv, name, type(held)(t.new_empty((0, *t.shape[1:])) for t in held))
    runner.req_to_token_pool = HostRows(rows.size, rows.max_context_len, rows.device)
    runner.token_to_kv_pool_allocator = HostPages(pages.size, pages.page_size, pages.dtype, kv)
    del rows, pages
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("%s ON: %s never looks a token's slot up: req_to_token, the free pages and the prefix tree's lists are in host RAM, the K/V pool nobody writes is gone: %.0f MiB of this card (%s=0 = on the card)",
                MARK, type(runner.model).__name__, (freed + kv_bytes) / 2**20, ENV)


def here(pool: Any) -> bool:
    return isinstance(pool, HostRows)


# ---- what the scheduler does with them (mem_cache/common asks: here(pool))
def extend(batch: Any, slots: Any, allocate: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``common.alloc_for_extend``; ``slots`` and ``allocate`` = its ``alloc_req_slots`` and ``alloc_paged_token_slots_extend``, with all they do where the pool is short."""
    known, pool = [r.prefix_indices.to(HOST) for r in batch.reqs], batch.req_to_token_pool
    first = torch.tensor(batch.prefix_lens, dtype=torch.int64)
    who = slots(pool, batch.reqs, batch.tree_cache)
    from flliper.srt import formhp_page_again

    if formhp_page_again.BAD:
        formhp_page_again.check(batch.tree_cache)
    last = torch.tensor([int(t[-1]) if len(t) else -1 for t in known], dtype=torch.int64)
    got = allocate(tree_cache=batch.tree_cache, prefix_lens=first, prefix_lens_cpu=first, seq_lens=batch.seq_lens_cpu, seq_lens_cpu=batch.seq_lens_cpu, last_loc=last,
                   extend_num_tokens=batch.extend_num_tokens, batch=batch)
    at = 0
    for i, t, a, b in zip(who, known, first.tolist(), batch.seq_lens_cpu.tolist()):
        row = pool.req_to_token[i]
        row[:a], row[a:b] = t[:a], got[at: at + b - a]
        at += b - a
    who = torch.tensor(who, dtype=torch.int64)
    return got.to(batch.device, non_blocking=True), who.to(batch.device, non_blocking=True), who


def _next(batch: Any, counts: Sequence[int], allocate: Any, one_each: bool = False) -> torch.Tensor:
    """``counts`` tokens more for the batch's requests, behind the ``seq_lens_cpu`` they have."""
    pool, have, who = batch.req_to_token_pool, batch.seq_lens_cpu, [int(r.req_pool_idx) for r in batch.reqs]
    then = have + torch.tensor(counts, dtype=have.dtype)
    last = torch.stack([pool.req_to_token[i, n - 1] for i, n in zip(who, have.tolist())]).to(torch.int64)
    if one_each:
        got = allocate(tree_cache=batch.tree_cache, seq_lens=then, seq_lens_cpu=then, last_loc=last, batch=batch)
    else:
        got = allocate(tree_cache=batch.tree_cache, prefix_lens=have, prefix_lens_cpu=have, seq_lens=then, seq_lens_cpu=then, last_loc=last, extend_num_tokens=int(sum(counts)), batch=batch)
    at = 0
    for i, a, n in zip(who, have.tolist(), counts):
        pool.req_to_token[i, a: a + n] = got[at: at + n].to(torch.int32)
        at += n
    return got


def decode(batch: Any, allocate: Any) -> torch.Tensor:
    """``common.alloc_for_decode`` of one token a request; ``allocate`` = its ``alloc_paged_token_slots_decode``."""
    return _next(batch, [1] * len(batch.reqs), allocate, one_each=True).to(batch.device, non_blocking=True)


def more(batch: Any, counts: List[int], allocate: Any = None) -> None:
    """A step brought its requests ``counts`` tokens beyond the one it was planned for: their slots, and everything that counts a request's tokens, as so many steps more would have left it."""
    if not any(counts):
        return
    if allocate is None:
        from flliper.srt.mem_cache.common import alloc_paged_token_slots_extend as allocate
    _next(batch, counts, allocate)
    for r, n in zip(batch.reqs, counts):
        r.decode_batch_idx += n
        r.kv_committed_len += n
        r.kv_allocated_len += n
    add = torch.tensor(counts, dtype=batch.seq_lens_cpu.dtype)
    there = add.to(batch.seq_lens.device, batch.seq_lens.dtype, non_blocking=True)
    batch.seq_lens, batch.seq_lens_cpu, batch.orig_seq_lens = batch.seq_lens + there, batch.seq_lens_cpu + add, batch.orig_seq_lens + there.to(batch.orig_seq_lens.dtype)
    batch.seq_lens_sum = None
