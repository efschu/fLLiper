# SPDX-License-Identifier: Apache-2.0
"""formhp-xid-door-1111 (a): the allocator's ENTRY door -- a page id of the wrong unit never reaches a request as a real page.

hf6s (857 024 x 64) and hf6w (301 059 x 64): a page id of the wrong unit sat in a request's req_to_token row. Every id that enters a free list through
``free`` is range-checked on the device WITHOUT a sync: outside 0..num_pages it is replaced by the SENTINEL page ``num_pages + 1`` (rows >= size: APPEND-OOB and the QSA
readers refuse every access to it) and counted per source. The count is read late (``door_poll``), a hit COMPACTS the free lists once (the defect path, a named sync), and a
sentinel that was handed out before the compaction is a named SENTINEL-ALLOC whose holders the scheduler hook aborts. Pinned here on the CPU allocator:

  * the replacement keeps the length, the valid ids and their order bit for bit, counts the replaced ids, never syncs (``.item`` / ``.tolist`` / ``.nonzero`` are forbidden);
  * poll -> ``ALLOC-DOOR ENTRY`` once (ERROR), compaction, and then NO allocation over the whole list ever returns the sentinel (need_sort off AND on);
  * the case ``already allocated``: the alloc extreme is num_pages + 1 -> ``SENTINEL-ALLOC`` + ``sentinel_alloc_pending``, the extreme is reset and the NEXT one is seen again;
  * the scheduler hook names ``SENTINEL-ALLOC rid=..`` and aborts exactly the requests whose req_to_token row holds the sentinel page;
  * the switch off (``FLLIPER_ALLOC_DOOR=0``) returns the very same tensor.
"""

import logging
from types import SimpleNamespace

import pytest
import torch

from flliper.srt import formhp_alloc_sentinel as AS
from flliper.srt.mem_cache.allocator import paged as P
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator


def _alloc(size=256, page=4, need_sort=False):
    return PagedTokenToKVPoolAllocator(size, page_size=page, dtype=torch.float16, device="cpu", kvcache=None, need_sort=need_sort)


def _entry_total(a):
    return sum(a.door_entry_counts(a._door.tolist()).values())


def test_sanitize_keeps_length_valid_ids_and_order_counts_the_replaced_and_never_syncs(monkeypatch):
    a = _alloc()
    pages = torch.tensor([5, 857024, 7, -3, 64, 65, 0, 301059], dtype=torch.int64)
    for name in ("item", "tolist", "nonzero", "cpu"):
        monkeypatch.setattr(torch.Tensor, name, lambda self, *x, _n=name, **k: pytest.fail(f"sanitize_pages synced through {_n}"))
    out = a.sanitize_pages(pages, "free")
    monkeypatch.undo()
    s = a.sentinel_page()
    assert s == 65
    assert out.tolist() == [5, s, 7, s, 64, s, 0, s]          # 64 = num_pages is valid; 65, -3, 857024, 301059 -> the sentinel; page 0 untouched
    assert pages.tolist() == [5, 857024, 7, -3, 64, 65, 0, 301059], "the input is not modified"
    assert _entry_total(a) == 4 and a.door_entry_counts(a._door.tolist()) == {"free": 4}


def test_a_clean_free_is_bit_identical_with_and_without_the_door(monkeypatch):
    a, b = _alloc(), _alloc()
    monkeypatch.setenv("FLLIPER_ALLOC_DOOR", "0")
    off = _alloc()
    monkeypatch.undo()
    for al in (a, b, off):
        idx = al.alloc(40)
        al.free(idx[:20])
        al.free(idx[20:])
    assert torch.equal(a.free_pages, off.free_pages) and torch.equal(a.release_pages, off.release_pages) and torch.equal(a.free_pages, b.free_pages)
    assert _entry_total(a) == 0


def test_the_switch_off_returns_the_same_tensor(monkeypatch):
    monkeypatch.setenv("FLLIPER_ALLOC_DOOR", "0")
    a = _alloc()
    t = torch.tensor([1, 2, 10 ** 9])
    assert a.sanitize_pages(t, "free") is t


@pytest.mark.parametrize("need_sort", [False, True])
def test_poll_names_the_entry_once_compacts_and_the_sentinel_is_never_allocated(need_sort, caplog):
    a = _alloc(size=64, page=4, need_sort=need_sort)      # 16 pages
    idx = a.alloc(8)                                      # pages 1, 2
    a.free(torch.cat((idx, torch.tensor([857024 * 4], dtype=torch.int64))))   # two valid token ranges + one token index far outside the pool
    lst = a.release_pages if need_sort else a.free_pages
    assert int((lst > a.num_pages).sum()) == 1, "the sentinel is on the list until the poll compacts it"
    caplog.set_level(logging.ERROR, logger=P.logger.name)
    a.door_poll()
    entry = [m for m in caplog.messages if m.startswith("ALLOC-DOOR ENTRY")]
    comp = [m for m in caplog.messages if m.startswith("ALLOC-DOOR COMPACT")]
    assert len(entry) == 1 and "first" in entry[0] and "'free': 1" in entry[0], entry
    assert len(comp) == 1 and "removed=1" in comp[0] and "sync=yes" in comp[0], comp
    for name in ("free_pages", "release_pages"):
        assert not bool((getattr(a, name) > a.num_pages).any()), name
    for _ in range(5):
        a.door_poll()                                     # nothing new: no second line
    assert len([m for m in caplog.messages if m.startswith("ALLOC-DOOR ENTRY")]) == 1
    seen = []
    while True:
        got = a.alloc(4)
        if got is None:
            break
        seen.append(int(got[0]) // 4)
    assert seen and max(seen) <= a.num_pages and min(seen) >= 1, seen
    assert a.door_state() == (None, 857024 * 4) or a.door_state()[0] is None, "no alloc extreme above the pool"


def test_a_second_entry_after_the_compaction_is_named_and_compacted_again(caplog):
    a = _alloc(size=64, page=4)
    caplog.set_level(logging.ERROR, logger=P.logger.name)
    a.free(torch.tensor([10 ** 6], dtype=torch.int64))
    a.door_poll()
    a.free(torch.tensor([10 ** 7], dtype=torch.int64))
    a.door_poll()
    assert len([m for m in caplog.messages if m.startswith("ALLOC-DOOR ENTRY")]) == 2
    assert len([m for m in caplog.messages if m.startswith("ALLOC-DOOR COMPACT")]) == 2
    assert not bool((a.free_pages > a.num_pages).any())


def test_a_sentinel_handed_out_before_the_compaction_is_a_named_sentinel_alloc_and_is_seen_again(caplog):
    a = _alloc(size=64, page=4)                           # need_sort off: the freed head is handed out at once
    a.free(torch.tensor([10 ** 6], dtype=torch.int64))
    got = a.alloc(4)
    assert int(got[0]) // 4 == a.sentinel_page(), "the sentinel went to the head and was handed out"
    caplog.set_level(logging.ERROR, logger=P.logger.name)
    # the compaction of the entry hit must not hide the alloc: it runs in the same poll, the alloc extreme is judged in it too
    a.door_poll()
    sent = [m for m in caplog.messages if m.startswith("ALLOC-DOOR SENTINEL-ALLOC")]
    assert len(sent) == 1 and a.sentinel_alloc_pending is True, (sent, caplog.messages)
    assert not [m for m in caplog.messages if m.startswith("ALLOC-DOOR HIT") and "alloc_extreme=None" not in m], "the sentinel is named as such, not as a generic alloc extreme"
    assert a.door_state()[0] is None, "the alloc extreme was reset"
    a.sentinel_alloc_pending = False
    a.free(torch.tensor([10 ** 8], dtype=torch.int64))
    a.alloc(4)
    a.door_poll()
    assert len([m for m in caplog.messages if m.startswith("ALLOC-DOOR SENTINEL-ALLOC")]) == 2 and a.sentinel_alloc_pending is True


def _sched(a, rows, reqs, tp=1):
    r2t = torch.zeros(len(rows), 16, dtype=torch.int64)
    for i, row in enumerate(rows):
        r2t[i, : len(row)] = torch.tensor(row, dtype=torch.int64)
    return SimpleNamespace(token_to_kv_pool_allocator=a, req_to_token_pool=SimpleNamespace(req_to_token=r2t), chunked_req=None,
                           running_batch=SimpleNamespace(reqs=reqs), last_batch=None, tree_cache=SimpleNamespace(tp_world_size=tp))


def _queue_spy(monkeypatch):
    from flliper.srt.layers.moe import formhp_nan_purge as NP

    got = []
    monkeypatch.setattr(NP, "queue_external", lambda rid_start, why, kind, now=None: got.append((dict(rid_start), kind, why)) or len(rid_start))
    monkeypatch.setattr(NP, "_abort", lambda *a, **k: pytest.fail("the nan_purge machinery aborts, not the hook directly"))
    return got


def test_the_scheduler_hook_names_and_purges_exactly_the_requests_that_hold_the_sentinel_from_their_first_position(monkeypatch):
    AS.LINES.clear()
    a = _alloc(size=64, page=4)
    s = a.sentinel_page() * 4                              # the first cell of the sentinel page
    ok = SimpleNamespace(rid="r-ok", req_pool_idx=0, kv_allocated_len=6)
    bad = SimpleNamespace(rid="r-bad", req_pool_idx=1, kv_allocated_len=6)
    other = SimpleNamespace(rid="r-other", req_pool_idx=2, kv_allocated_len=6)    # a cell one page PAST the sentinel: a different bad value, not the placeholder
    done = SimpleNamespace(rid="r-done", req_pool_idx=3, kv_allocated_len=6, finished=lambda: True)
    aborting = SimpleNamespace(rid="r-aborting", req_pool_idx=4, kv_allocated_len=6, to_finish=object())
    sched = _sched(a, [[4, 5, 6, 7, 8, 9], [4, 5, s, s + 1, 8, 9], [4, 5, s + 4, 7, 8, 9], [s, 1, 1, 1, 1, 1], [s, 1, 1, 1, 1, 1]], [ok, bad, other, done, aborting])
    a.sentinel_alloc_pending = True
    got = _queue_spy(monkeypatch)
    n = AS.scheduler_tick(sched)
    assert n == 1 and len(got) == 1, got
    assert got[0][0] == {"r-bad": 2} and got[0][1] == "sentinel", got   # the poison depth = the FIRST position holding a sentinel cell
    assert a.sentinel_alloc_pending is False
    assert any(m.startswith("ALLOC-DOOR SENTINEL-ALLOC rid=r-bad") and "position 2" in m for m in AS.LINES), AS.LINES
    assert not any(x in m for m in AS.LINES for x in ("r-ok", "r-other", "r-done", "r-aborting")), "finished / aborting / unrelated requests are never named"
    assert AS.scheduler_tick(sched) == 0, "nothing pending: no scan, no purge"


def test_the_scheduler_hook_says_so_when_no_live_row_holds_the_sentinel(monkeypatch):
    AS.LINES.clear()
    a = _alloc(size=64, page=4)
    sched = _sched(a, [[4, 5, 6, 7]], [SimpleNamespace(rid="r1", req_pool_idx=0, kv_allocated_len=4)])
    a.sentinel_alloc_pending = True
    got = _queue_spy(monkeypatch)
    assert AS.scheduler_tick(sched) == 0 and not got
    assert any("no live request" in m for m in AS.LINES), AS.LINES


def test_a_tp_tree_refuses_the_purge_by_name_once_and_aborts_nobody(monkeypatch):
    AS.LINES.clear()
    AS._SAID["tp"] = False
    a = _alloc(size=64, page=4)
    s = a.sentinel_page() * 4
    sched = _sched(a, [[s, 1, 1, 1]], [SimpleNamespace(rid="r1", req_pool_idx=0, kv_allocated_len=4)], tp=2)
    got = _queue_spy(monkeypatch)
    for _ in range(3):
        a.sentinel_alloc_pending = True
        assert AS.scheduler_tick(sched) == 0
    assert not got and len([m for m in AS.LINES if "purge refused" in m and "tp_world_size=2" in m]) == 1, AS.LINES


def test_the_round_tick_calls_the_sentinel_hook_before_everything_else():
    from pathlib import Path

    import flliper.srt.formhp_scheduler_hooks as H

    src = Path(H.__file__).read_text()
    i_sent = src.index("formhp_alloc_sentinel")
    i_nan = src.index("formhp_nan_purge as _nanp", i_sent)
    assert 0 < i_sent < i_nan and "_asn.pending(self)" in src[i_sent: i_nan]
