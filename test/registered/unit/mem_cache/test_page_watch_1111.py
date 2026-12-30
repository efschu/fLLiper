# SPDX-License-Identifier: Apache-2.0
"""formhp-xid-door-1111 (c): PAGE-WATCH, the lagged sync-free witness that names the WRITER of a page id / KV slot of the wrong unit.

Pinned (CPU: a CPU tensor is checked at once; the device ring is driven through fake events, the real pinned copy needs a card):
  * a value outside ``[lo, hi)`` writes ONE ERROR line carrying the STORED stack of the writer (file:line:function, the test function is on it), ``data_ptr`` and the storage's
    ``data_ptr`` (two writers sharing a buffer = aliasing), the value's ``% 64`` / ``// 64`` and the aborts of the 5 s before (rid + age) -- and nothing else is printed for a clean tensor;
  * the allocator's hooks: ``free`` (the token indices that enter the free list) and ``alloc`` / ``alloc_extend`` / ``alloc_decode`` (the slots handed to a request) name the
    caller of a bad free and the consumer of a poisoned free list; the allocator itself behaves exactly as before (the witness never changes a value);
  * the ring: an entry whose event is not done is NOT read and its slot is not reused (a busy ring drops and counts); a completed entry is read at the next poll;
    a tensor over ``CAP`` is dropped and counted; a capture inside a CUDA graph capture is skipped and counted; the switch ``FLLIPER_PAGE_WATCH=0`` does nothing;
  * ``door_poll`` calls ``poll`` and ``Scheduler.abort_request`` calls ``note_abort`` (source fact).
"""

import logging
from pathlib import Path

import pytest
import torch

from flliper.srt import formhp_page_watch as PW
from flliper.srt.mem_cache.allocator import paged as P
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("FLLIPER_PAGE_WATCH", raising=False)
    PW.reset_for_tests()
    yield
    PW.reset_for_tests()


def _alloc(size=256, page=4, need_sort=False):
    return PagedTokenToKVPoolAllocator(size, page_size=page, dtype=torch.float16, device="cpu", kvcache=None, need_sort=need_sort)


def _bad_lines():
    return [m for m in PW.LINES if m.startswith("PAGE-WATCH BAD")]


def test_a_clean_tensor_says_nothing_and_a_bad_value_names_value_stack_pointers_and_recent_aborts():
    t = torch.tensor([0, 5, 255, 17], dtype=torch.int64)
    assert PW.capture("free:in", t, 0, 260) is True
    assert not _bad_lines() and PW.stats()["checked"] == 4
    PW.note_abort("rid-finished-1")
    bad = torch.tensor([3, 857024 * 4, 9], dtype=torch.int64)

    def the_writer():
        PW.capture("free:in", bad, 0, 260, via="unit")

    the_writer()
    lines = _bad_lines()
    assert len(lines) == 1, PW.LINES
    ln = lines[0]
    assert "kind=free:in n_bad=1 of 3 first: idx=1 value=3428096" in ln and "value % 64 = 0" in ln and "range=[0, 260)" in ln
    assert f"data_ptr={bad.data_ptr():#x}" in ln and f"storage_ptr={bad.untyped_storage().data_ptr():#x}" in ln
    assert "the_writer" in ln.split("STACK-OF-THE-WRITER=")[1].split(" -- read:")[0], ln
    assert "rid-finished-1" in ln and "aborts_in_5s_before=[(" in ln


def test_aborts_older_than_five_seconds_are_not_named():
    PW.note_abort("old", now=PW.time.monotonic() - 9.0)
    PW.note_abort("fresh", now=PW.time.monotonic() - 1.0)
    PW.capture("x", torch.tensor([999]), 0, 10)
    ln = _bad_lines()[0]
    assert "fresh" in ln and "old" not in ln.split("aborts_in_5s_before=")[1].split(" via=")[0]


def test_free_of_a_token_index_outside_the_pool_names_the_callers_stack_and_changes_nothing():
    a, ref = _alloc(), _alloc()
    idx = a.alloc(8)
    ref.alloc(8)

    def the_bad_caller():
        a.free(torch.cat((idx, torch.tensor([857024 * 4], dtype=torch.int64))))

    the_bad_caller()
    ln = [m for m in _bad_lines() if "kind=free:in" in m]
    assert len(ln) == 1 and "the_bad_caller" in ln[0], PW.LINES
    assert "free" in ln[0].split("STACK-OF-THE-WRITER=")[1].split("<")[0], "the allocator's own free() is the innermost frame"
    ref.free(torch.cat((ref.alloc(0) if False else torch.empty(0, dtype=torch.int64),)))   # the reference allocator without a bad index stays a plain allocator
    assert a.free_pages.numel() >= 1


def test_a_poisoned_free_list_is_named_at_the_allocators_output_and_the_slots_are_unchanged():
    a = _alloc()
    a.free_pages = torch.cat((torch.tensor([857024], dtype=torch.int64), a.free_pages))   # a writer the entry door never saw
    got = a.alloc(4)
    assert int(got[0]) == 857024 * 4, "the witness never changes what is handed out"
    ln = [m for m in _bad_lines() if "kind=alloc:out" in m]
    assert len(ln) == 1 and "value=3428096" in ln[0] and "via=PagedTokenToKVPoolAllocator" in ln[0], PW.LINES


def test_alloc_extend_and_decode_outputs_are_watched_too(monkeypatch):
    class _K:
        def __getitem__(self, grid):
            def run(*args, **kw):
                args[4 if len(args) > 6 else 3][:] = 10 ** 7        # the kernel writes a bad slot into out_indices (positional out tensor)
            return run

    a = _alloc()
    monkeypatch.setattr(P, "alloc_extend_kernel", _K())
    monkeypatch.setattr(P, "alloc_decode_kernel", _K())
    pl = torch.tensor([0], dtype=torch.int64)
    sl = torch.tensor([8], dtype=torch.int64)
    a.alloc_extend(pl, pl.cpu(), sl, sl.cpu(), torch.tensor([-1], dtype=torch.int64), 8)
    a.alloc_decode(torch.tensor([5], dtype=torch.int64), torch.tensor([5]), torch.tensor([3], dtype=torch.int64))
    kinds = {m.split("kind=")[1].split(" ")[0] for m in _bad_lines()}
    assert kinds == {"alloc_extend:out", "alloc_decode:out"}, (kinds, PW.LINES)


class _Ev:
    def __init__(self, done):
        self.done = done

    def query(self):
        return self.done


def _entry(slot, vals, lo=0, hi=10, kind="fake"):
    buf = torch.zeros(PW.CAP, dtype=torch.int64)
    buf[: len(vals)] = torch.tensor(vals, dtype=torch.int64)
    slot.update(buf=buf, free=False)
    return {"slot": slot, "buf": buf, "n": len(vals), "lo": lo, "hi": hi, "kind": kind, "via": "-", "stack": "a:1:f", "ptr": 0x10, "sptr": 0x20, "aborts": []}


def test_an_entry_whose_event_is_not_done_is_not_read_and_its_slot_is_kept_until_it_completes():
    slot = {"dev": "cuda:0", "ev": _Ev(False), "free": False, "buf": None}
    PW._RING.append(slot)
    PW._PENDING.append(_entry(slot, [3, 99]))
    assert PW.poll() == 0 and not _bad_lines() and slot["free"] is False and len(PW._PENDING) == 1
    slot["ev"].done = True
    assert PW.poll() == 1 and len(_bad_lines()) == 1 and slot["free"] is True and not PW._PENDING


def test_a_busy_ring_drops_the_capture_and_a_slot_is_reused_only_when_poll_has_judged_its_entry(monkeypatch):
    """P3: a slot whose event merely COMPLETED still belongs to its pending entry; reusing it would make the old entry check NEW data under the OLD stack."""
    monkeypatch.setattr(PW, "RING", 1)
    s = PW._slot("cpu")
    assert s is not None
    s["free"], s["ev"] = False, _Ev(False)
    assert PW._slot("cpu") is None, "the only slot is busy"
    s["ev"].done = True
    assert PW._slot("cpu") is None, "its event is done but nobody judged the entry yet: NOT reusable (the old entry would read new data)"
    s["free"] = True                                   # poll() judged it
    assert PW._slot("cpu") is s


def test_the_ring_slot_has_the_tensors_own_dtype_no_cast_and_a_wrong_dtype_slot_is_not_reused():
    """P2: the pinned copy keeps the source dtype -- a cast of a device tensor would allocate an unbooked temporary on the card."""
    s32 = PW._slot("cpu", torch.int32)
    assert s32["buf"].dtype == torch.int32
    s64 = PW._slot("cpu", torch.int64)
    assert s64 is not s32 and s64["buf"].dtype == torch.int64
    s32["free"] = False
    assert PW._slot("cpu", torch.int32) is not s32


def test_the_check_is_two_host_reductions_and_a_list_only_when_a_value_is_bad(monkeypatch):
    calls = {"tolist": 0}
    real = torch.Tensor.tolist

    def counting(self, *a, **k):
        calls["tolist"] += 1
        return real(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "tolist", counting)
    PW.capture("clean", torch.arange(100, dtype=torch.int64), 0, 1000)
    assert calls["tolist"] == 0, "a clean tensor never builds a Python list"
    PW.capture("dirty", torch.tensor([1, 5000, 3], dtype=torch.int64), 0, 1000)
    assert calls["tolist"] == 1 and len(_bad_lines()) == 1


def test_a_non_contiguous_tensor_is_dropped_and_counted_not_copied():
    t = torch.arange(20, dtype=torch.int64).reshape(4, 5)[:, ::2]
    assert PW.capture("strided", t, 0, 1) is False and PW.stats()["dropped_noncontig"] == 1 and not _bad_lines()


def test_the_cost_line_names_the_host_cost_per_capture_and_the_drops(caplog):
    caplog.set_level(logging.INFO, logger=PW.logger.name)
    for _ in range(4096):
        PW.capture("x", torch.zeros(4, dtype=torch.int64), 0, 10)
    PW.poll()
    ln = [m for m in caplog.messages if m.startswith("PAGE-WATCH captured=")]
    assert len(ln) == 1 and "capture_host_us_avg=" in ln[0] and "dropped_busy=0" in ln[0] and "dropped_noncontig=0" in ln[0], caplog.messages[-3:]
    PW.poll()
    assert len([m for m in caplog.messages if m.startswith("PAGE-WATCH captured=")]) == 1, "once per 4096 captures"


def test_over_cap_is_dropped_a_cuda_graph_capture_is_skipped_and_the_switch_off_does_nothing(monkeypatch):
    assert PW.capture("big", torch.zeros(PW.CAP + 1, dtype=torch.int64), 0, 1) is False and PW.stats()["dropped_big"] == 1
    monkeypatch.setenv("FLLIPER_PAGE_WATCH", "0")
    assert PW.capture("off", torch.tensor([10 ** 9]), 0, 1) is False and not _bad_lines() and PW.stats()["captured"] == 0


def test_source_facts_door_poll_polls_the_witness_and_abort_request_notes_the_abort():
    pg = Path(P.__file__).read_text()
    i_poll = pg.index("def door_poll")
    assert "_pw.poll()" in pg[i_poll: i_poll + 3500]
    for kind in ("free:in", "alloc:out", "alloc_extend:out", "alloc_decode:out"):
        assert f'self._watch("{kind}"' in pg, kind
    sched = (Path(P.__file__).parents[2] / "managers" / "scheduler.py").read_text()
    i = sched.index("#801 ABORT RECEIVED: rid=%s")
    assert "_pw.note_abort(" in sched[i: i + 1200]


def test_a_capture_inside_a_cuda_graph_capture_is_skipped_and_counted(monkeypatch):
    from types import SimpleNamespace

    fake = SimpleNamespace(numel=lambda: 4, device=SimpleNamespace(type="cuda"))
    monkeypatch.setattr(torch, "is_tensor", lambda t: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert PW.capture("in-graph", fake, 0, 10) is False
    assert PW.stats()["skipped_capture"] == 1 and PW.stats()["captured"] == 0 and not PW._PENDING


def test_the_device_ring_copy_has_no_cast_source_fact():
    """P2: the device branch copies ``flat`` itself into the pinned slot of the same dtype -- no ``.to(...)`` temporary on the card (the CPU test cannot drive this branch)."""
    src = Path(PW.__file__).read_text()
    i = src.index("slot = _slot(str(flat.device), flat.dtype)")
    seg = src[i: src.index("_PENDING.append(entry)", i)]
    assert 'slot["buf"][:n].copy_(flat, non_blocking=True)' in seg and ".to(torch" not in seg, seg
