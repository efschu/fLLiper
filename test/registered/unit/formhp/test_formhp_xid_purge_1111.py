# SPDX-License-Identifier: Apache-2.0
"""formhp-xid-door-1111 N2: a request that holds a slot outside the pool is PURGED -- aborted AND its radix nodes marked and dropped -- not only aborted.

Chunked prefill inserts its chunks into the radix tree BEFORE the next forward, so the garbage cells (the allocator's sentinel page, a slot a QSA reader refused) may already sit
in tree nodes: every later request with that prefix would match them and be aborted again, and so on. The hook (``formhp_alloc_sentinel.scheduler_tick``) therefore hands the
request to ``formhp_nan_purge`` (``queue_external``, the poison depth = the first position holding the bad cell); that module's own machinery aborts, marks and drops. Pinned on a
REAL ``UnifiedRadixCache`` (FULL + MAMBA, CPU) with the nan-purge test builders:

  * the twin's match on the poisoned prefix is cut at the poison depth after the purge (red without the fix: the plain abort leaves the nodes matchable);
  * nodes below the poison depth survive, the request is aborted through the scheduler's abort (503, by name) with ``skip_radix_cache_insert`` first, the marked nodes are
    dropped once released;
  * both sources (the sentinel page, a QSA first case) take this path; a stale first case, a finished request and a TP tree touch nothing.
"""

from __future__ import annotations

import importlib.util
import os
from array import array
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_alloc_sentinel as AS  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_purge as P  # noqa: E402
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

_SRC = os.path.join(os.path.dirname(__file__), "test_formhp_nanpurge_1104.py")
_spec = importlib.util.spec_from_file_location("_t_nanpurge_for_xid", _SRC)
NT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(NT)

CHUNK, D0 = NT.CHUNK, NT.D0


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_NAN_PURGE", raising=False)
    P._reset_for_tests()
    AS.LINES.clear()
    AS._SAID["tp"] = False
    yield
    P._reset_for_tests()


def _sched(cache, req, row_cell_at, cell, tp=1):
    """The nan-purge scheduler stand-in plus what the xid hook reads: the pool rows, the allocator, ``tp_world_size``."""
    s = NT._Sched(cache, chunked=req)
    r2t = torch.zeros(4, 1024, dtype=torch.int64)
    r2t[0, :row_cell_at] = torch.arange(1, row_cell_at + 1)
    r2t[0, row_cell_at] = cell
    s.req_to_token_pool = SimpleNamespace(req_to_token=r2t)
    s.token_to_kv_pool_allocator = PagedTokenToKVPoolAllocator(1 << 14, page_size=64, dtype=torch.float16, device="cpu", kvcache=None, need_sort=False)
    s.tree_cache.tp_world_size = tp if hasattr(s.tree_cache, "tp_world_size") else tp
    return s


def _poisoned_world():
    cache, pool, kalloc, toks = NT._chain(4)
    twin = toks + NT._toks(40, 9000)
    R = NT._req("rid-xid-1", toks, last_node=NT._node_at(cache, toks, 4 * CHUNK))
    R.kv_allocated_len = 4 * CHUNK
    return cache, kalloc, toks, twin, R


def test_the_sentinel_holder_is_purged_its_nodes_are_marked_from_the_first_sentinel_cell_and_the_twin_stops_there():
    cache, kalloc, toks, twin, R = _poisoned_world()
    sched = _sched(cache, R, D0, 0)
    a = sched.token_to_kv_pool_allocator
    sched.req_to_token_pool.req_to_token[0, D0] = a.sentinel_page() * a.page_size      # the garbage cell at the poison depth
    a.sentinel_alloc_pending = True
    assert NT._match_len(cache, twin) == 4 * CHUNK, "before: the twin matches the garbage-carrying chunks"
    assert AS.scheduler_tick(sched) == 1
    assert P.pending(), "the purge record is queued in nan_purge"
    P.scheduler_tick(sched, now=20.0)
    assert NT._match_len(cache, twin) == D0, "the twin's match stops at the poison depth -- the garbage nodes are never matched again"
    assert sched.aborts and sched.aborts[0].rid.startswith("rid-xid-1"), "the holder is aborted through the scheduler's own path"
    assert R.skip_radix_cache_insert is True
    assert NT._match_len(cache, toks[:D0] + NT._toks(10, 7000)) == D0, "the clean prefix below the poison depth still matches"


def test_the_plain_abort_without_the_purge_would_leave_the_garbage_nodes_matchable(monkeypatch):
    cache, kalloc, toks, twin, R = _poisoned_world()
    sched = _sched(cache, R, D0, 0)
    monkeypatch.setattr(P, "queue_external", lambda *a, **k: 0)             # the mutant: no purge record (switch-off shape)
    a = sched.token_to_kv_pool_allocator
    sched.req_to_token_pool.req_to_token[0, D0] = a.sentinel_page() * a.page_size
    a.sentinel_alloc_pending = True
    AS.scheduler_tick(sched)
    P.scheduler_tick(sched, now=20.0)
    assert NT._match_len(cache, twin) == 4 * CHUNK, "with only the abort the twin would still match the garbage nodes and be aborted in its turn"


def test_a_qsa_first_case_takes_the_same_purge_path_from_its_position():
    from flliper.srt.layers.attention.qsa import oob_door as od

    od.reset_for_tests()
    cache, kalloc, toks, twin, R = _poisoned_world()
    bad_slot = 301059 * 64
    sched = _sched(cache, R, D0, bad_slot)
    od.note_first_for_hook({"slot": bad_slot, "req": 0, "pos": D0, "src": 1, "src_name": od.src_name(1), "device": "cpu:0"})
    assert AS.scheduler_tick(sched) == 1
    P.scheduler_tick(sched, now=20.0)
    assert NT._match_len(cache, twin) == D0 and sched.aborts, "abort + marked nodes from the case's position"


def test_a_stale_case_a_finished_request_and_a_tp_tree_touch_nothing():
    from flliper.srt.layers.attention.qsa import oob_door as od

    od.reset_for_tests()
    cache, kalloc, toks, twin, R = _poisoned_world()
    bad_slot = 301059 * 64
    # STALE: the row no longer holds the slot
    sched = _sched(cache, R, D0, 17)
    od.note_first_for_hook({"slot": bad_slot, "req": 0, "pos": D0, "src": 1, "src_name": od.src_name(1), "device": "cpu:0"})
    assert AS.scheduler_tick(sched) == 0 and not P.pending() and not sched.aborts
    # finished
    od.reset_for_tests()
    R._fin = True
    sched = _sched(cache, R, D0, bad_slot)
    od.note_first_for_hook({"slot": bad_slot, "req": 0, "pos": D0, "src": 1, "src_name": od.src_name(1), "device": "cpu:0"})
    assert AS.scheduler_tick(sched) == 0 and not P.pending() and not sched.aborts
    # a TP tree refuses
    R._fin = False
    od.reset_for_tests()
    sched = _sched(cache, R, D0, bad_slot)
    sched.tree_cache.tp_world_size = 2
    od.note_first_for_hook({"slot": bad_slot, "req": 0, "pos": D0, "src": 1, "src_name": od.src_name(1), "device": "cpu:0"})
    assert AS.scheduler_tick(sched) == 0 and not P.pending() and not sched.aborts
    assert NT._match_len(cache, twin) == 4 * CHUNK, "nothing was marked"


def test_p1_the_abort_text_of_an_external_purge_names_the_slot_not_a_corrupt_expert():
    """P1: the client's reason for a qsa-oob / sentinel purge must not say "corrupt expert / not finite"; a nan incident keeps its text."""
    cache, kalloc, toks, twin, R = _poisoned_world()
    sched = _sched(cache, R, D0, 0)
    a = sched.token_to_kv_pool_allocator
    sched.req_to_token_pool.req_to_token[0, D0] = a.sentinel_page() * a.page_size
    a.sentinel_alloc_pending = True
    msgs = []
    orig = P._abort
    P._abort = lambda sc, r, why: msgs.append(why) or orig(sc, r, why)
    try:
        AS.scheduler_tick(sched)
        P.scheduler_tick(sched, now=20.0)
    finally:
        P._abort = orig
    assert msgs and all("slot outside the pool" in m or "held a slot outside the pool" in m for m in msgs), msgs
    assert not any("corrupt expert" in m or "not finite" in m for m in msgs), msgs
    assert "slot outside the pool" in sched.aborts[0].finished_reason["message"], sched.aborts[0].finished_reason
    # a nan incident keeps the expert text
    P._reset_for_tests()
    cache2, kalloc2, toks2, twin2, R2 = _poisoned_world()
    sched2 = NT._Sched(cache2, chunked=R2)
    NT._record([R2.rid], {R2.rid: D0})
    P.scheduler_tick(sched2, now=11.0)
    assert "corrupt expert" in sched2.aborts[0].finished_reason["message"]
