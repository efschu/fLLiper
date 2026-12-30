# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (pd-v100, FORMHP-POOL-REBUILD): the first number that is foreign or stands twice in a free list closes the door for new requests until everything is made anew. The real tree (K/V and
states), the real row table, the real lists; the scheduler is what it asks of one."""
from __future__ import annotations

import importlib.util
import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_pool_rebuild as R
from flliper.srt import formhp_scheduler_hooks as H
from flliper.srt.mem_cache.allocator import free_trail as FT
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
_spec = importlib.util.spec_from_file_location("_t_nanpurge_for_rebuild", os.path.join(os.path.dirname(__file__), "..", "formhp", "test_formhp_nanpurge_1104.py"))
NT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(NT)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(R.ENV, raising=False)
    R.reset_for_tests(), FT.reset_for_tests()
    yield
    R.reset_for_tests(), FT.reset_for_tests()


class Sched(NT._Sched):
    def __init__(self, cache, pool, kalloc, **k):
        super().__init__(cache, **k)
        self.req_to_token_pool, self.token_to_kv_pool_allocator, self.under_way = pool, kalloc, []

    def abort_request(self, recv):
        super().abort_request(recv)
        self.waiting_queue = [r for r in self.waiting_queue if r.rid != recv.rid]

    def end_round(self):
        """What the round behind an abort does: whoever has a reason to end is gone, his rows go back."""
        for r in [r for r in self.running_batch.reqs if r.to_finish is not None]:
            self.running_batch.reqs.remove(r)
            r._fin = True

    def idle_blockers(self):
        return (["running_batch"] if self.running_batch.reqs else []) + (["waiting"] if self.waiting_queue else []) + list(self.under_way)

    def is_fully_idle(self):
        return not self.idle_blockers()


def _world():
    cache, pool, kalloc, toks = NT._chain(3)
    run, wait = NT._req("agent-1", toks), NT._req("agent-2", toks[:100])
    pool.free_slots.pop(), pool.free_slots.pop()                                                                       # two rows are out
    own = kalloc.alloc(40), pool.mamba_allocator.alloc(2)                                                              # what the running one holds beside the tree
    return Sched(cache, pool, kalloc, running=[run], waiting=[wait]), toks, own


def _as_new(s):
    kv, st = s.token_to_kv_pool_allocator, s.req_to_token_pool.mamba_allocator
    free = torch.cat((kv.free_pages, kv.release_pages))
    return (sorted(free.tolist()) == list(range(1, kv.size + 1)) and sorted(st.free_slots.tolist()) == list(range(1, st.size + 1)) and len(s.req_to_token_pool.free_slots) == s.req_to_token_pool._alloc_size - 1
            and not int(st.slot_used.sum()) and not s.tree_cache.root_node.children)


@pytest.mark.parametrize("what", ["a page twice", "the tree's page", "a foreign state slot", "a foreign page"])
def test_the_first_finding_closes_the_door_and_everything_is_made_anew(what, caplog):
    s, toks, _own = _world()
    kv, st = s.token_to_kv_pool_allocator, s.req_to_token_pool.mamba_allocator
    if what == "a page twice":
        kv.free_pages = torch.cat((kv.free_pages, kv.free_pages[3:5]))
        FT.diagnose(kv, tree=s.tree_cache)
    elif what == "the tree's page":
        kv.free_pages = torch.cat((kv.free_pages, NT._node_at(s.tree_cache, toks, 64).component_data[0].value[:2].to(kv.free_pages.dtype)))
        FT.diagnose(kv, tree=s.tree_cache)
    elif what == "a foreign state slot":                                                                               # start 16: 62428 of 137
        st.free(torch.tensor([62428]))
        st._drain_oor(wait=True)
    else:
        p = PagedTokenToKVPoolAllocator(1 << 12, page_size=64, dtype=torch.float16, device="cpu", kvcache=None, need_sort=False)
        p.free(torch.arange(64 * 5000, 64 * 5001))                                                                     # page 5 000 of 64
        p.door_poll()
    assert R.closed() and H.pool_closed()
    with caplog.at_level("INFO"):
        assert R.tick(s, now=100.0) is False                                                                           # the running one is told, its round is still out
    assert sorted(a.rid for a in s.aborts) == ["agent-1", "agent-2"] and all(int(a.finished_reason["status_code"]) == 503 and "ask again" in a.finished_reason["message"] for a in s.aborts)
    assert all(a.finished_reason["message"].startswith(R.MARK) for a in s.aborts) and not _as_new(s) and "waiting for running_batch" in caplog.text
    s.end_round()
    s.under_way = ["hicache_backup(1)"]
    assert R.tick(s, now=101.0) is False and R.closed() and not _as_new(s)                                             # a copy to the host is still under way: nothing is touched
    s.under_way = []
    late = NT._req("agent-3", toks[:50])
    s.waiting_queue.append(late)
    assert R.tick(s, now=102.0) is True                                                                                # somebody who came meanwhile is told, too
    assert [a.rid for a in s.aborts][-1] == "agent-3" and _as_new(s) and not R.closed() and not H.pool_closed()
    assert NT._match_len(s.tree_cache, toks) == 0 and len(s.aborts) == 3
    assert R.tick(s) is False and len(s.aborts) == 3                                                                   # and that was that


def test_afterwards_it_is_a_server_again():
    s, toks, _own = _world()
    kv, st = s.token_to_kv_pool_allocator, s.req_to_token_pool.mamba_allocator
    R.lost("test")
    R.tick(s), s.end_round(), R.tick(s)
    slot = st.alloc(1)
    s.tree_cache.insert(NT.InsertParams(key=NT.RadixKey(NT.array("q", toks[:64])), value=kv.alloc(64), mamba_value=slot.reshape(1)))
    assert NT._match_len(s.tree_cache, toks) == 64 and kv.available_size() == kv.size - 64
    assert R.lost("again") is True and R._ST["ended"] == 0                                                             # the next finding is a finding again


def test_the_first_finding_counts_and_the_switch_leaves_it_as_before(monkeypatch):
    s, _toks, _own = _world()
    kv = s.token_to_kv_pool_allocator
    assert R.lost("one") is True and R.lost("two") is False and R._ST["why"] == "one"
    R.reset_for_tests()
    monkeypatch.setenv(R.ENV, "0")
    n = kv.available_size()
    kv.free_pages = torch.cat((kv.free_pages, kv.free_pages[:2]))
    assert "TWICE" in FT.diagnose(kv, tree=s.tree_cache) and kv.available_size() == n                                  # said and mended
    assert not R.closed() and not H.pool_closed() and R.tick(s) is False and s.aborts == []


def test_an_error_in_the_step_keeps_the_door_closed(monkeypatch, caplog):
    s, _toks, _own = _world()
    s.running_batch.reqs.clear()
    R.lost("test")
    monkeypatch.setattr(type(s.tree_cache), "reset", lambda self: 1 / 0)
    with caplog.at_level("ERROR"):
        H._pool_rebuild_step(s)
    assert R.closed() and "step failed (ZeroDivisionError)" in caplog.text


def test_where_it_is_asked():
    from flliper.srt.managers.scheduler import Scheduler

    src = inspect.getsource(Scheduler._get_new_batch_prefill_raw)
    assert src.index("_formhp_hooks.pool_closed()") < src.index("_formhp_hooks.haus_wait_pending(self)") < src.index("_formhp_hooks.chunk_fit_width(self, chunked_prefill_size)")
    tick = inspect.getsource(H.round_tick)
    assert tick.index("_pool_rebuild_step(self)") < tick.index("_asn.pending(self)")
    s = types.SimpleNamespace()
    R.lost("test")
    assert H.pool_closed() and s is not None
    hold = [f for n, f in vars(H).items() if inspect.isfunction(f) and '"pool_rebuild"' in inspect.getsource(f)]
    assert len(hold) == 1                                                                                              # the idle loop's hold lets the step run
