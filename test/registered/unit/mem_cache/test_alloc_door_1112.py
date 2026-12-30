"""ALLOC-DOOR (formhp-alloc-door-1112): the paged allocator range-checks every page id it hands out and every index ``free`` receives.

hf6s Xid 13: append_kernel got KV row 54 849 536 = 857 024 x 64 -- 857 024 is itself a page-aligned TOKEN index, so a token index entered the free list
(a writer bypassing ``free``'s ``// page_size``) or garbage was ``free()``d. The door counts, on the device and without a sync, ids outside 1..num_pages when they
leave the free list (alloc / alloc_extend / alloc_decode) and indices outside 0..size+page_size-1 at ``free``; ``door_poll`` (the pool-stats census) reads it and names
the first hit once with a stack. Instrument only: the allocation itself is unchanged.
"""

import logging

import pytest
import torch

from flliper.srt.mem_cache.allocator import paged as P
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator


@pytest.fixture(autouse=True)
def _off_the_head_of_the_list(monkeypatch):
    """The door is shown a bad id by putting it in front of the free list; FORMHP-KV-FEW-PIECES takes the pages of an order from where they lie together."""
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FEW_PIECES", "0")


def _alloc(size=256, page=4):
    return PagedTokenToKVPoolAllocator(size, page_size=page, dtype=torch.float16, device="cpu", kvcache=None, need_sort=False)


def test_a_clean_run_never_hits_the_door():
    a = _alloc()
    idx = a.alloc(16)
    a.free(idx)
    assert a.door_state() == (None, None)


def test_a_token_index_on_the_free_list_is_seen_as_the_extreme_when_it_is_handed_out():
    a = _alloc()
    page_aligned_token_index = 857024                     # hf6s: a page-aligned TOKEN index where a page id belongs
    a.free_pages = torch.cat((torch.tensor([page_aligned_token_index], dtype=torch.int64), a.free_pages))
    a.alloc(4)                                            # takes the first page = the bad id
    assert a.door_state() == (page_aligned_token_index, None)


def test_alloc_extend_and_decode_fold_the_ids_they_take(monkeypatch):
    class _K:
        def __getitem__(self, grid):
            return lambda *a, **k: None
    monkeypatch.setattr(P, "alloc_extend_kernel", _K())
    monkeypatch.setattr(P, "alloc_decode_kernel", _K())
    a = _alloc()
    a.free_pages = torch.cat((torch.tensor([10 ** 6, 10 ** 7], dtype=torch.int64), a.free_pages))
    pl = torch.tensor([0], dtype=torch.int64)
    sl = torch.tensor([8], dtype=torch.int64)
    a.alloc_extend(pl, pl.cpu(), sl, sl.cpu(), torch.tensor([-1], dtype=torch.int64), 8)       # 2 new pages: both bad, the MAX is the extreme
    assert a.door_state()[0] == 10 ** 7
    a.free_pages = torch.cat((torch.tensor([10 ** 8], dtype=torch.int64), a.free_pages))
    a.alloc_decode(torch.tensor([5], dtype=torch.int64), torch.tensor([5]), torch.tensor([3], dtype=torch.int64))   # a new page: the bad one
    assert a.door_state()[0] == 10 ** 8


def test_a_page_id_below_one_is_an_extreme_too():
    a = _alloc()
    a.free_pages = torch.cat((torch.tensor([0], dtype=torch.int64), a.free_pages))      # the padded slot's page handed out
    a.alloc(4)
    assert a.door_state()[0] == 0


def test_free_sees_indices_outside_the_id_space_device_and_host_tensors():
    a = _alloc(size=256, page=4)
    a.free(torch.tensor([260, 4], dtype=torch.int64))      # 260 = size + page: out of range
    assert a.door_state() == (None, 260)
    a.free(torch.tensor([-5], dtype=torch.int64))          # below 0 does not hide the larger extreme
    assert a.door_state()[1] == 260
    b = _alloc(size=256, page=4)
    b.free(torch.tensor([-5], dtype=torch.int64))
    assert b.door_state() == (None, -5)


def test_the_door_uses_three_launches_and_no_size_n_helper_tensor(monkeypatch):
    a = _alloc()
    calls = {"aminmax": 0, "minimum": 0, "maximum": 0, "where": 0, "zeros_like": 0}
    for name in calls:
        real = getattr(torch, name)

        def wrap(*args, _n=name, _real=real, **kw):
            calls[_n] += 1
            return _real(*args, **kw)
        monkeypatch.setattr(torch, name, wrap)
    a._door_free(torch.arange(100, dtype=torch.int64))
    assert calls == {"aminmax": 1, "minimum": 1, "maximum": 1, "where": 0, "zeros_like": 0}, calls


def test_the_switch_off_does_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_ALLOC_DOOR", "0")
    a = _alloc()
    a.free_pages = torch.cat((torch.tensor([999999], dtype=torch.int64), a.free_pages))
    a.alloc(4)
    a.free(torch.tensor([10 ** 9], dtype=torch.int64))
    assert a.__dict__.get("_door") is None, "no door tensor, no GPU op"
    a.door_poll()                                          # silent, no armed line


def test_the_door_does_not_change_the_allocation():
    a, b = _alloc(), _alloc()
    a.free_pages = torch.cat((torch.tensor([999999], dtype=torch.int64), a.free_pages))
    b.free_pages = torch.cat((torch.tensor([999999], dtype=torch.int64), b.free_pages))
    x = a.alloc(8)
    P_door = P.PagedTokenToKVPoolAllocator._door_pages
    try:
        P.PagedTokenToKVPoolAllocator._door_pages = lambda self, pages: None      # the mutant: no door
        y = b.alloc(8)
    finally:
        P.PagedTokenToKVPoolAllocator._door_pages = P_door
    assert torch.equal(x, y) and torch.equal(a.free_pages, b.free_pages)
    assert b.door_state()[0] is None and a.door_state()[0] == 999999, "without the door nothing is seen (mutant red)"


def test_door_poll_writes_an_armed_line_first_then_names_the_first_hit_once_with_a_stack(caplog):
    a = _alloc()
    caplog.set_level(logging.INFO, logger=P.logger.name)
    a.door_poll()
    assert any(m.startswith("ALLOC-DOOR armed") and "num_pages=64" in m for m in caplog.messages), caplog.messages
    a.free_pages = torch.cat((torch.tensor([857024], dtype=torch.int64), a.free_pages))
    a.alloc(4)
    for _ in range(40):
        a.door_poll()
    hits = [m for m in caplog.messages if m.startswith("ALLOC-DOOR HIT")]
    assert len(hits) == 1, hits
    assert "alloc_extreme=857024 (% page_size == 0: True; // page_size = 214256)" in hits[0] and "Stack of the READ boundary" in hits[0], hits[0]
    assert len([m for m in caplog.messages if m.startswith("ALLOC-DOOR armed")]) == 1


def test_door_poll_is_silent_on_a_clean_allocator(caplog):
    a = _alloc()
    a.free(a.alloc(8))
    caplog.set_level(logging.ERROR, logger=P.logger.name)
    for _ in range(20):
        a.door_poll()
    assert not [m for m in caplog.messages if m.startswith("ALLOC-DOOR HIT")]


# ---- the read never waits for the device (follow-up): pinned host buffer + event query, one stats line late ------------------------

class _FakeStage:
    """Stands in for the pinned buffer + CUDA event: ``copy`` snapshots the device words, ``done`` is a query the test controls; ``waits`` counts any blocking call."""
    instances = []

    def __init__(self, device):
        self.snap = [0, 0, 0, 0]
        self.finished = False
        self.copies = 0
        _FakeStage.instances.append(self)

    def copy(self, d):
        self.snap = [int(x) for x in d.tolist()]       # the "device -> host copy"
        self.copies += 1
        self.finished = False

    def done(self):
        return self.finished

    def values(self):
        return list(self.snap)


def test_door_poll_reads_the_previous_copy_one_line_late_and_never_waits(caplog):
    _FakeStage.instances.clear()
    a = _alloc()
    a._door_stage_factory = _FakeStage
    a.free_pages = torch.cat((torch.tensor([857024], dtype=torch.int64), a.free_pages))
    a.alloc(4)
    caplog.set_level(logging.ERROR, logger=P.logger.name)
    a.door_poll()                                     # first line: issues the copy, nothing to read yet
    st = _FakeStage.instances[0]
    assert st.copies == 1 and not [m for m in caplog.messages if m.startswith("ALLOC-DOOR")]
    a.door_poll()                                     # the copy is not finished: no wait, no new copy, no line
    assert st.copies == 1 and not [m for m in caplog.messages if m.startswith("ALLOC-DOOR")]
    st.finished = True                                # the device caught up
    a.door_poll()                                     # reads the PREVIOUS copy -> the hit, and issues the next copy
    hits = [m for m in caplog.messages if m.startswith("ALLOC-DOOR HIT")]
    assert len(hits) == 1 and "alloc_extreme=857024" in hits[0], hits
    assert st.copies == 2
    st.finished = True
    for _ in range(5):
        a.door_poll()
    assert len([m for m in caplog.messages if m.startswith("ALLOC-DOOR HIT")]) == 1, "named once"


def test_door_poll_never_calls_the_synchronising_read(monkeypatch):
    _FakeStage.instances.clear()
    a = _alloc()
    a._door_stage_factory = _FakeStage
    monkeypatch.setattr(PagedTokenToKVPoolAllocator, "door_state", lambda self: pytest.fail("door_poll used the synchronising read"))
    for _ in range(20):
        a.door_poll()
        _FakeStage.instances[0].finished = True
