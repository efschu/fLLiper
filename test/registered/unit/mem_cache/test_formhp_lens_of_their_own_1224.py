# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (start 16, 74b8a40c1e, 24.12.2026): K/V row numbers in the free list of the state slots, pages handed out twice, the server gone.

Two reservations a few milliseconds apart on ONE draft input (the planner's for a round, the engine's offer for its run; a prompt that joins a run the same way) wrote their lengths into the same two pinned
buffers, and the card fetches them when its stream comes to it. Where something held the stream up, the first reservation ran with the lengths of the second: ``alloc_extend_kernel`` wrote the run's 2 000 row
numbers into the round's block of 64 and over whatever lay behind, and the rows of the first one kept what an older conversation had left in the table.
Here the card is a queue: copies and kernels are taken down in order and run when it is told to -- the real reservation, the real page allocator, the real kernels (Triton's interpreter).
Red on 667a93d5be and 74b8a40c1e. Mutant: without buffers of its own the kernel's own bound still keeps every foreign byte, and the host hears of it."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import logging
import random
import types

import pytest
import torch

from flliper.srt import formhp_alloc_sentinel as SENT
from flliper.srt.mem_cache import common
from flliper.srt.mem_cache.allocator import paged as P
from flliper.srt.speculative import dflash_info_v2 as D

PG, BEHIND, UNTOUCHED = 64, 4096, -7


class Card:
    """What the host asks of the card, in order; nothing happens before :meth:`run`."""

    def __init__(self):
        self.todo, self.done, self.damage, self.asked = [], 0, 0, 0

    def later(self, fn):
        self.todo.append(fn)

    def run(self):
        while self.todo:
            self.todo.pop(0)()
            self.done += 1

    def mark(self, *_a):
        at = self.done + len(self.todo)
        return types.SimpleNamespace(query=lambda: self.done >= at)


class LateBuffer:
    """A length buffer on the card: a copy into it reads its source when the card comes to it."""

    def __init__(self, card, t):
        self.card, self.t = card, t

    def numel(self): return self.t.numel()
    def __len__(self): return len(self.t)
    def __getattr__(self, k): return getattr(self.t, k)
    def __getitem__(self, i): return LateBuffer(self.card, self.t[i])
    def copy_(self, src, non_blocking=False): self.card.later(lambda: self.t.copy_(src))     # by reference: the pinned buffer, fetched late


def _t(x): return x.t if isinstance(x, LateBuffer) else x


@pytest.fixture
def rig(monkeypatch):
    return _rig(monkeypatch)


def _rig(monkeypatch, pages=200):
    card = Card()
    alloc = P.PagedTokenToKVPoolAllocator(size=PG * pages, page_size=PG, dtype=torch.bfloat16, device="cpu", kvcache=None, need_sort=False)
    real = P.alloc_extend_kernel
    monkeypatch.setattr(alloc, "_watch", lambda *a: None)                             # (its witness reads the rows behind the kernel: here the kernel comes later)
    monkeypatch.setattr(common, "get_server_args", lambda: types.SimpleNamespace(attention_backend="flashinfer"))

    class Kernel:
        def __getitem__(self, grid):
            def ask(pre, seq, last, free, out, *rest):
                card.asked += 1

                def go():
                    block = torch.full((out.numel() + BEHIND,), UNTOUCHED, dtype=torch.int64)      # the block and the memory behind it
                    block[: out.numel()] = out
                    real[grid](_t(pre), _t(seq), _t(last), free, block[: out.numel()], *rest)
                    out.copy_(block[: out.numel()])
                    card.damage += int((block[out.numel():] != UNTOUCHED).sum())

                card.later(go)
            return ask

    monkeypatch.setattr(P, "alloc_extend_kernel", Kernel())
    last_loc, assign = D.get_last_loc, D.assign_req_to_token_pool_func

    def late_last(table, idx, cur):
        got = torch.zeros(len(idx), dtype=torch.int32)
        card.later(lambda: got.copy_(last_loc(table, idx, _t(cur))))
        return got

    monkeypatch.setattr(D, "get_last_loc", late_last)
    monkeypatch.setattr(D, "assign_req_to_token_pool_func", lambda idx, table, a, b, loc, bs: card.later(lambda: assign(idx, table, _t(a), _t(b), loc, bs)))
    if hasattr(D, "is_pin_memory_available"):                                       # (667a93d5be: the two pinned buffers)
        monkeypatch.setattr(D, "is_pin_memory_available", lambda device=None: False)
    monkeypatch.setattr(D, "get_server_args", lambda: types.SimpleNamespace(speculative_num_draft_tokens=8))
    monkeypatch.setattr(D, "get_alloc_reserve_per_decode", lambda alloc_len: 2 * alloc_len)
    if hasattr(D, "_fetched_mark"):
        monkeypatch.setattr(D, "_fetched_mark", card.mark)
    ensure = D.DFlashDraftInputV2._ensure_prepare_length_buffers

    def buffers(self, bs, device):
        for n in ("_prepare_cur_kv_lens_gpu_buf", "_prepare_nxt_kv_lens_gpu_buf"):
            b = getattr(self, n)
            setattr(self, n, _t(b))
        ensure(self, bs, device)
        for n in ("_prepare_cur_kv_lens_gpu_buf", "_prepare_nxt_kv_lens_gpu_buf"):
            setattr(self, n, LateBuffer(card, getattr(self, n)))

    monkeypatch.setattr(D.DFlashDraftInputV2, "_ensure_prepare_length_buffers", buffers)
    table = torch.zeros((4, PG * 100), dtype=torch.int32)
    tree = types.SimpleNamespace(token_to_kv_pool_allocator=alloc, is_chunk_cache=lambda: False)
    return types.SimpleNamespace(card=card, alloc=alloc, table=table, tree=tree, info=lambda: D.DFlashDraftInputV2.create_idle_input(torch.device("cpu")))


def _batch(rig, lens):
    """Requests whose prompts of ``lens`` rows are computed: their rows stand in the table, the rest of each row is what an older conversation left there."""
    rig.table[:] = 777
    reqs = []
    for i, n in enumerate(lens):
        pages = rig.alloc.alloc(-(-n // PG) * PG)
        rig.table[i, :n] = pages[:n].to(torch.int32)
        reqs.append(types.SimpleNamespace(kv_committed_len=n, kv_allocated_len=n, sampling_params=types.SimpleNamespace(top_k=1), req_pool_idx=i, pages=pages))
    b = types.SimpleNamespace(device="cpu", reqs=reqs, batch_size=lambda: len(reqs), token_to_kv_pool_allocator=rig.alloc, tree_cache=rig.tree, spec_info=rig.info(),
                              req_pool_indices=torch.arange(len(lens)), req_to_token_pool=types.SimpleNamespace(req_to_token=rig.table))
    return b


def _rows_right(rig, b, lens):
    """Every row up to what is reserved has a row number of its own, the first ones behind the prompt in the prompt's own last page."""
    seen = set()
    for r, n in zip(b.reqs, lens):
        row = rig.table[r.req_pool_idx, : r.kv_allocated_len].tolist()
        if len(set(row)) != len(row) or seen & set(row) or min(row) < PG or max(row) >= PG * (rig.alloc.num_pages + 1):
            return False
        if any(x % PG != i % PG for i, x in enumerate(row)) or (n % PG and row[n] != row[n - 1] + 1):
            return False
        seen |= set(row)
    return True


@pytest.mark.parametrize("lens", [[13510], [12100, 45], [63, 64, 65]], ids=["one", "two", "at_the_page"])
@pytest.mark.parametrize("held_up", [False, True], ids=["fetched_at_once", "fetched_late"])
def test_two_reservations_in_a_row_each_run_with_their_own_lengths(monkeypatch, lens, held_up):
    lens = [n if n < PG * 60 else n % (PG * 40) + PG for n in lens]
    rig = _rig(monkeypatch)
    b, late0 = _batch(rig, lens), getattr(D, "LENS_LATE", {"n": 0})["n"]
    b.spec_info.prepare_for_decode(b)                                                 # the planner: a round
    if not held_up:
        rig.card.run()
    b.spec_info.prepare_for_decode(b, reserve_override=16 + 20 * 8)                   # the engine's offer (or the join of a running one): its run
    rig.card.run()
    assert rig.card.asked == 2 and rig.card.damage == 0
    assert _rows_right(rig, b, lens)
    if hasattr(D, "LENS_LATE"):
        assert D.LENS_LATE["n"] - late0 == int(held_up)                               # counted: how often the old code would have done it
        assert int(rig.alloc._door_tensor()[P.PagedTokenToKVPoolAllocator._DOOR_R]) == 0


def test_mutant_one_pair_of_buffers_for_both_the_kernel_keeps_the_foreign_memory_and_the_host_hears_of_it(monkeypatch, caplog):
    rig = _rig(monkeypatch)
    pair, real = {}, torch.empty

    def empty(shape, *a, **k):                                                        # what stood there: the same host buffers for every call
        if not a and set(k) == {"dtype"} and k["dtype"] is torch.int32:
            pair.setdefault("n", 0)
            pair["n"] += 1
            return pair.setdefault(pair["n"] % 2, real(shape, **k))
        return real(shape, *a, **k)

    b = _batch(rig, [1000])
    monkeypatch.setattr(D.torch, "empty", empty)
    b.spec_info.prepare_for_decode(b)
    b.spec_info.prepare_for_decode(b, reserve_override=16 + 20 * 8)
    monkeypatch.setattr(D.torch, "empty", real)
    rig.card.run()
    assert rig.card.damage == 0                                                       # (without the kernel's bound: hundreds of entries behind the block)
    assert not _rows_right(rig, b, [1000])
    with caplog.at_level(logging.ERROR):
        rig.alloc.door_poll()
    assert any("ALLOC-DOOR REFUSED n=1" in r.message for r in caplog.records)
    # the rows behind the prompt are still the older conversation's: the scheduler hook finds the request by its row and ends it; another one beside it goes on
    rig.table[2, :130] = rig.alloc.alloc(192)[:130].to(torch.int32)
    ended = _hook(monkeypatch, rig, [("other", 2, 130), ("q", 0, b.reqs[0].kv_allocated_len)])
    assert ended == [("q", 1000)]


@pytest.mark.parametrize("n,old", [(1000, "free"), (1024, "free"), (1024, "tree")], ids=["in_the_page", "a_whole_page_free", "a_whole_page_the_trees"])
def test_a_row_an_older_conversation_left_is_found_wherever_the_prompt_ends(monkeypatch, n, old):
    rig = _rig(monkeypatch)
    own, foreign = rig.alloc.alloc(-(-n // PG) * PG), rig.alloc.alloc(PG)
    rig.table[0, :n] = own[:n].to(torch.int32)
    rig.table[0, n: n + PG] = foreign.to(torch.int32)[torch.arange(n, n + PG) % PG]
    if old == "free":
        rig.alloc.free(foreign)
    rig.alloc.sentinel_alloc_pending = rig.alloc.order_refused_pending = True
    assert _hook(monkeypatch, rig, [("q", 0, n + PG)], tree=foreign if old == "tree" else None) == [("q", n)]
    rig.alloc.sentinel_alloc_pending = rig.alloc.order_refused_pending = True
    assert _hook(monkeypatch, rig, [("q", 0, n)]) == []                               # a sound row: nobody is ended


def _hook(monkeypatch, rig, live, tree=None):
    from flliper.srt.mem_cache.allocator import free_trail

    ended = []
    monkeypatch.setattr(SENT, "_purge", lambda s, r, pos, why, kind: ended.append((r.rid, pos)) or True)
    monkeypatch.setattr(free_trail, "tree_rows", lambda t: tree)
    reqs = [types.SimpleNamespace(rid=rid, req_pool_idx=i, kv_allocated_len=k, kv_committed_len=k, cache_protected_len=0, to_finish=None, finished=lambda: False) for rid, i, k in live]
    sched = types.SimpleNamespace(token_to_kv_pool_allocator=rig.alloc, req_to_token_pool=types.SimpleNamespace(req_to_token=rig.table), running_batch=types.SimpleNamespace(reqs=reqs), last_batch=None, chunked_req=None,
                                  tree_cache=types.SimpleNamespace(tp_world_size=1))
    assert SENT.pending(sched) and SENT.scheduler_tick(sched) == len(ended) and not SENT.pending(sched)
    return ended


def test_what_the_first_call_left_with_the_batch_the_second_does_not_change(monkeypatch):
    rig = _rig(monkeypatch)
    b = _batch(rig, [1000, 70])
    b.spec_info.prepare_for_decode(b)
    first, seq = b.spec_info.nxt_kv_lens_cpu, b.seq_lens_cpu
    was = first.tolist()
    b.spec_info.prepare_for_decode(b, reserve_override=16 + 20 * 8)
    assert first.tolist() == was and seq.tolist() == [1000, 70] and b.spec_info.nxt_kv_lens_cpu.tolist() == [r.kv_allocated_len for r in b.reqs] != was


# ---- the kernel's own bound ------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _ask(pre, seq, free, n, pages, out_len=None):
    bs = len(pre)
    i32 = lambda x: torch.tensor(x, dtype=torch.int32)  # noqa: E731
    word, block = torch.zeros(1, dtype=torch.int64), torch.full((n + BEHIND,), UNTOUCHED, dtype=torch.int64)
    P.alloc_extend_kernel[(bs,)](i32(pre), i32(seq), i32([1000 * PG + (p - 1) % PG for p in pre]), free, block[:n], P.next_power_of_2(bs), PG, word, n if out_len is None else out_len, pages)
    return block[:n], int(word), int((block[n:] != UNTOUCHED).sum())


def test_an_order_that_fits_is_what_it_was():
    rng = random.Random(3)
    for _ in range(12):
        bs = rng.choice([1, 2, 3, 8])
        pre = [rng.randrange(0, 700) for _ in range(bs)]
        seq = [p + rng.choice([0, 1, 5, 64, 200, 1500]) for p in pre]
        n, need = sum(seq) - sum(pre), sum(-(-s // PG) - (-(-p // PG)) for p, s in zip(pre, seq))
        if not n:
            continue
        free = torch.arange(5, 5 + need + rng.choice([0, 3]), dtype=torch.int64)
        got, refused, behind = _ask(pre, seq, free, n, need)
        want, at, k = [], 0, 0
        for p, s in zip(pre, seq):
            loc = 1000 * PG + (p - 1) % PG
            for i in range(p, s):
                if i % PG:
                    loc += 1
                else:
                    loc = int(free[k]) * PG
                    k += 1
                want.append(loc)
        assert got.tolist() == want and refused == 0 and behind == 0, (pre, seq)


@pytest.mark.parametrize("pre,seq,n,pages", [
    ([1024], [3072], 58, 1),             # the run's lengths in the round's block (the crash)
    ([1000], [1024], 200, 3),            # fewer than counted: the rest of the block would be read as rows
    ([1024], [1000], 24, 0),             # the lengths of two calls mixed: backwards
    ([1000, 64], [900, 400], 236, 4),    # .. one of two
    ([1000, 64], [1064, 464], 400, 7),   # the second of two too long: the first must not write either
    ([10], [70], 60, 2),                 # another number of pages than was taken off the list
], ids=["too_long", "too_short", "backwards", "one_backwards", "one_of_two", "pages"])
def test_an_order_that_does_not_fit_writes_nothing_and_says_so(pre, seq, n, pages):
    got, refused, behind = _ask(pre, seq, torch.arange(5, 105, dtype=torch.int64), n, pages)
    assert behind == 0 and refused == 1 and set(got.tolist()) == {UNTOUCHED}
