# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2ab-1111 postzero (review A1): ``SeatPosts.apply`` zeroes what the NATIVE extent list says is fresh -- before ``mapped_rows`` rises.

hf6s Xid 13: the KV-append kernel read ``out_cache_loc = 54849536`` -- far outside the pool. The zones are zeroed when mapped (zerofence), the span
posts were not. The native truth (``pdflip/l15_hold_share.list_extents`` ~75; ``tms_csrc/core.cpp`` set_spans ~503): the stock is ONE extent ``[0, alloc)`` and a live
``tms_set_spans`` keeps only extents WHOLLY inside one range of the new plan -- every other extent is released and mapped fresh (bytes gone). So the FIRST apply after
the birth re-maps everything below its line (hf6s: first apply was the shrink 9 -> 3, rows 0-2 raw from then on) and must zero all of it; the pad row 0 reads
zeros again. Pinned:
  * (a) grow 2 -> 6 after a settled boot form: only the added cells are zeroed, markers (0x5A) in kept extents survive, ``mapped_rows`` 7;
  * (b) shrinking zeroes nothing (the seam is not called);
  * (c) the FIRST apply after the birth zeroes the whole new plan (stock extent lies in no cell);
  * (d) a failing zero is the named job error, ``mapped_rows`` keeps its old value;
  * (e) ``SeatPosts._span_diff`` pure: equal / disjoint / contained / several extents / straddling prev extent;
  * (f) the zeroing runs WHILE ``mapped_rows`` still shows the old area;
  * (g) first apply = shrink 9 -> 3: every byte of rows 0..3 (pad row 0 included) reads zero after it;
  * (h) lister None: the Mindestform (last applied spans, else the stock extent) decides -- first apply zeroes all, later applies only the added cells; no INFO;
  * (i) rc != 0 after a partial change: the native list is the truth -- the next apply diffs against IT, not against the aged ``p['spans']``;
  * (j) a raising lister: Mindestform + the naming INFO exactly once per process;
  * (k) ``SeatMapper._record_end``: a failed end-event synchronize on the SUCCESS path is the job's failure (job.ok False, job.exc named); the error path keeps swallowing.
Plain pytest, never -n. The fake tms keeps per ptr an EXTENT list + bytearray: at the birth the stock is one extent over the whole allocation (born zeroed);
``set_spans`` keeps an old extent only when it lies wholly inside ONE new range, fills everything else the new plan covers with the raw byte 0xAB, and leaves the
extent list at the new plan's ranges. The zero seam writes zeroes into the SAME bytearray and notes ``(ptr, nbytes, mapped_rows at the call)`` -- in operation the
map thread's stream does this and ``SeatMapper._record_end`` (event + synchronize) has it done before the seats are let in.
"""

from __future__ import annotations

import contextlib
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROWS_PTR, ROWS_ALLOC = 1000, 200        # req_to_token: rows 9 x 16 bytes
SLOTS_PTR, SLOTS_ALLOC = 5000, 320      # spec ring: layers 2 x slots 9 x 16 bytes + allocator slack to 320
G, CAP = 4, 8


class FakeTms:
    """``tms`` in miniature on the NATIVE extent rule. The birth stands as the STOCK mapping -- one extent per allocation, born zeroed.
    ``set_spans`` keeps an old extent only wholly inside one new range; everything else the new plan covers reads raw (0xAB); afterwards the native list
    IS the new plan's ranges. ``fail_second``: the second ``set_spans`` call still updates the extent list (partial unmap already happened) and returns -12."""

    def __init__(self):
        self.available = True
        self.bufs = {ROWS_PTR: bytearray(b"\x00" * ROWS_ALLOC), SLOTS_PTR: bytearray(b"\x00" * SLOTS_ALLOC)}
        self.ext = {ROWS_PTR: [(0, ROWS_ALLOC)], SLOTS_PTR: [(0, SLOTS_ALLOC)]}   # NATIVE extents: [(offset, size)]; stock at the birth
        self.n_set = 0

    def info(self, ptr):
        size = {ROWS_PTR: ROWS_ALLOC, SLOTS_PTR: SLOTS_ALLOC}.get(int(ptr))
        return None if size is None else types.SimpleNamespace(size=size)

    def set_spans(self, ptr, spans, now=False):
        ptr = int(ptr)
        self.n_set += 1
        new = [(int(a), int(b)) for a, b in spans]
        if self.n_set == 2 and getattr(self, "fail_second", False):   # a partial unmap went through, THEN the rc (extents are (offset, size))
            self.ext[ptr] = [(0, 32), (32, 16), (288, 32)] if ptr == SLOTS_PTR else new
            return -12
        old = [(o, o + z) for o, z in self.ext[ptr]]
        inside = [(a, b) for a, b in old if any(na <= a and b <= nb for na, nb in new)]     # wholly inside ONE new range: kept with its bytes
        keep = bytearray(len(self.bufs[ptr]))
        for a, b in inside:
            keep[a:b] = b"\x01" * (b - a)
        for a, b in new:
            for i in range(a, b):
                if not keep[i]:
                    self.bufs[ptr][i] = 0xAB                                          # raw byte of a freshly mapped page
        self.ext[ptr] = [(a, b - a) for a, b in new]
        return 0


def _mk(zero=None, lister="std"):
    """One SeatPosts with both boot posts on a FakeTms; the lister seam reads the fake's NATIVE extent list (ctypes layout like ``list_extents``)."""
    tms = FakeTms()
    calls = []

    def _seam(ptr, nbytes):
        ptr = int(ptr)
        calls.append((ptr, int(nbytes), posts.mapped_rows))          # reads the OLD mapped_rows -- test (f)
        base = ROWS_PTR if ptr < SLOTS_PTR else SLOTS_PTR
        start = ptr - base
        tms.bufs[base][start:start + int(nbytes)] = bytes(int(nbytes))

    seen_idx = [0]

    def _lister(base, cap, offs, sizes):
        # the C side hands a c_void_p; the harness pairs the reads with the set order instead of decoding it: rows, slots, rows, slots -- the same order ``apply`` walks
        ptr = ROWS_PTR if seen_idx[0] % 2 == 0 else SLOTS_PTR
        seen_idx[0] += 1
        ext = tms.ext[ptr]
        n = min(len(ext), len(offs))   # the arrays carry their own capacity; the ctypes scalars need no int() here
        for i in range(n):
            offs[i], sizes[i] = ext[i]
        return n

    def _boom_lister(base, cap, offs, sizes):
        raise RuntimeError("no symbol")

    pick = {"std": _lister, "none": None, "boom": _boom_lister}[lister]
    posts = FS.SeatPosts(tms, G, CAP, zero=zero if zero is not None else _seam, lister=pick)
    posts.add_rows("req_to_token", types.SimpleNamespace(data_ptr=lambda: ROWS_PTR), rows=9, row_bytes=16)
    posts.add_slots("spec_ring", types.SimpleNamespace(data_ptr=lambda: SLOTS_PTR), layers=2, rows=9, row_bytes=16)
    return posts, tms, calls


def _rel(calls):
    return [(p - (ROWS_PTR if p < SLOTS_PTR else SLOTS_PTR), n, seen) for p, n, seen in calls]


def test_a_grow_after_a_settled_form_zeroes_only_the_added_cells():
    posts, tms, calls = _mk()
    posts.apply(2)                       # the birth's stock is one extent: everything below rows 0..3 comes in fresh -- the whole plan is zeroed here
    # formhp-bs16fix-b3-1113: the rows post keeps its allocation's slack (144..200) mapped too -- it is a range of its own, zeroed fresh at the first apply
    assert _rel(calls) == [(0, 48, None), (144, 56, None), (0, 48, None), (144, 48, None), (288, 32, None)]
    calls.clear()
    rb, sb = tms.bufs[ROWS_PTR], tms.bufs[SLOTS_PTR]
    for i in range(0, 48):               # the mapped areas: rows 0..2 of req_to_token; layer rows, layer-1 rows and the slack of the ring
        rb[i] = sb[i] = 0x5A
    for i in range(144, 200):            # the slack behind req_to_token (a tensor the caching allocator put there): a kept cell, it survives the grow
        rb[i] = 0x5A
    for i in range(144, 192):
        sb[i] = 0x5A
    for i in range(288, 320):
        sb[i] = 0x5A
    posts.apply(6)                       # rows 0..7: the cells 48..112 and (ring, layer 1) 192..256 come in fresh, everything else lies wholly inside the new plan
    assert [(p - ROWS_PTR, n) for p, n, _s in calls if p < SLOTS_PTR] == [(48, 64)]
    assert [(p - SLOTS_PTR, n) for p, n, _s in calls if p >= SLOTS_PTR] == [(48, 64), (192, 64)]
    assert all(v == 0 for v in rb[48:112]), "every fresh row of req_to_token (the granule remainder behind row 6 included) reads zero"
    assert all(v == 0 for v in sb[48:112]) and all(v == 0 for v in sb[192:256])
    assert rb[10] == 0x5A and sb[150] == 0x5A and sb[300] == 0x5A, "bytes the live apply keeps keep their content"
    assert all(v == 0x5A for v in rb[144:200]), "the slack cell of the rows post is kept with its bytes"
    assert posts.mapped_rows == 7


def test_b_a_shrink_zeroes_nothing():
    posts, tms, calls = _mk()
    posts.apply(4)
    calls.clear()
    rb = tms.bufs[ROWS_PTR]
    for i in range(0, 80):
        rb[i] = 0x5A
    posts.apply(3)                       # rows 0..4 stay: every kept extent lies wholly inside the new plan -- only the extent ABOVE the line is released
    assert calls == [] and posts.mapped_rows == 4
    assert all(v == 0x5A for v in rb[0:80])


def test_c_the_first_apply_zeroes_the_whole_new_plan():
    posts, tms, calls = _mk()
    posts.apply(4)                       # stock = ONE extent over the allocation: it lies in no cell -> everything below rows 0..5 is fresh
    assert _rel(calls) == [(0, 80, None), (144, 56, None), (0, 80, None), (144, 80, None), (288, 32, None)]   # + the rows post's slack (formhp-bs16fix-b3-1113)
    assert posts.mapped_rows == 5
    assert all(v == 0 for v in tms.bufs[ROWS_PTR][0:80])


def test_d_a_failing_zero_is_the_named_job_error_and_the_old_mapped_rows_stands():
    posts, tms, calls = _mk()
    posts.apply(2)

    def _boom(ptr, nbytes):
        raise RuntimeError("stream gone")

    posts._zero = _boom
    with pytest.raises(RuntimeError) as ei:
        posts.apply(6)
    assert "req_to_token" in str(ei.value) and posts.mapped_rows == 3, "the seat rows stay on the OLD mapped area -- no mapping on with raw pages"


def test_e_the_span_diff_is_the_fresh_part_of_the_new_plan():
    d = FS.SeatPosts._span_diff
    assert d([(0, 10)], [(0, 10)]) == []
    assert d([(4, 8)], [(0, 2)]) == [(4, 8)], "disjoint prev: the whole new extent is fresh"
    assert d([(2, 5)], [(0, 10)]) == [(2, 5)], "prev NOT wholly inside a new range: the live apply releases it, its bytes are gone -- the new range reads fresh"
    assert d([(0, 10), (20, 30)], [(0, 10), (20, 25)]) == [(25, 30)], "several extents: the wholly-inside parts stay, the rest is fresh"
    assert d([(0, 10), (20, 30)], [(5, 25)]) == [(0, 10), (20, 30)], "a straddling prev extent is released whole -- every covered byte of the new plan reads fresh"


def test_f_the_zeroing_runs_before_mapped_rows_rises():
    posts, tms, calls = _mk()
    posts.apply(2)
    calls.clear()
    posts.apply(6)
    assert calls, "the seam ran"
    assert all(seen == 3 for _p, _n, seen in calls), "while the zeroing ran, mapped_rows still showed the OLD area (rows 0..3)"
    assert posts.mapped_rows == 7


def test_g_the_first_apply_a_shrink_zeroes_every_row_below_the_line():
    posts, tms, calls = _mk()                            # the hf6s picture: boot born at the cap, the first apply shrinks to 3 seats
    posts.apply(3)
    assert _rel(calls) == [(0, 64, None), (144, 56, None), (0, 64, None), (144, 64, None), (288, 32, None)]   # + the rows post's slack (formhp-bs16fix-b3-1113)
    rb, sb = tms.bufs[ROWS_PTR], tms.bufs[SLOTS_PTR]
    assert all(v == 0 for v in rb[0:64]), "rows 0..2 -- the PAD ROW 0 included -- read zeros after the first apply"
    assert all(v == 0 for v in sb[0:64]) and all(v == 0 for v in sb[144:208])


def test_h_a_missing_lister_falls_back_to_the_mindestform_without_info(monkeypatch, caplog):
    from flliper.srt.pdflip import l15_hold_share as LH

    monkeypatch.setattr(LH, "_list_symbol", lambda: None)          # this build has no tms_list_extents: list_extents answers None (not an exception)
    posts, tms, calls = _mk(lister="none")
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        posts.apply(3)                                   # no native reading, no p['spans'] yet -> the stock extent: everything below the line is fresh
        assert _rel(calls) == [(0, 64, None), (144, 56, None), (0, 64, None), (144, 64, None), (288, 32, None)]
        calls.clear()
        posts.apply(5)                                   # from here the Mindestform uses the LAST APPLIED spans -- only the added cells are fresh
    assert [(p - (ROWS_PTR if p < SLOTS_PTR else SLOTS_PTR), n) for p, n, _s in calls] == [(64, 32), (64, 32), (208, 32)]
    assert all(seen == 4 for _p, _n, seen in calls)
    assert not [r for r in caplog.records if "native extents unreadable" in str(r.getMessage())], "None is a known build state: silent Mindestform"


def test_i_a_failed_set_ages_p_spans_the_native_list_is_the_truth():
    posts, tms, calls = _mk()
    posts.apply(2)
    tms.n_set = 0
    tms.fail_second = True
    with pytest.raises(RuntimeError, match="spec_ring"):
        posts.apply(6)                                   # the rows post went through, the ring post unmapped partly and returned rc=-12
    calls.clear()
    tms.fail_second = False
    posts.apply(6)                                       # the NEXT apply diffs against the NATIVE list -- layer-1 rows are really unmapped there
    assert [(p - ROWS_PTR, n) for p, n, _s in calls if p < SLOTS_PTR] == [], "the rows post had already gone through the failed attempt -- its native list needs nothing"
    assert [(p - SLOTS_PTR, n) for p, n, _s in calls if p >= SLOTS_PTR] == [(48, 64), (144, 112)], "against the aged p['spans'] the layer-1 cell 144..192 would count kept"
    assert posts.mapped_rows == 7


def test_j_a_raising_lister_names_the_fallback_once_per_process(caplog):
    FS._POSTS_EXT_SAID["said"] = 0                       # once PER PROCESS: start from a known state
    posts, tms, calls = _mk(lister="boom")
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        posts.apply(3)
        posts.apply(5)
    hints = [r.getMessage() for r in caplog.records if "SEAT-POSTS native extents unreadable" in str(r.getMessage())]
    assert len(hints) == 1 and "no symbol" in hints[0], hints


class _Ev:
    def __init__(self, fail):
        self.fail = fail

    def record(self, stream):
        pass

    def synchronize(self):
        if self.fail:
            raise RuntimeError("endsync failed")


class _Cu:
    def __init__(self, fail=False):
        self.fail = fail

    def Stream(self):
        return object()

    def stream(self, s):
        return contextlib.nullcontext()

    def Event(self):
        return _Ev(self.fail)


def _mapper(monkeypatch, fail):
    ops = types.SimpleNamespace(map_pair=lambda p: 704, apply_big=lambda job: 0, apply_posts=lambda seats: 0, apply_ring=lambda seats, grow: 0)
    monkeypatch.setattr(FS, "_cuda", lambda: _Cu(fail=fail))
    return FS.SeatMapper(ops, gate=types.SimpleNamespace(foreign=lambda what: contextlib.nullcontext()))


def test_k_a_failed_end_sync_on_the_success_path_is_the_job_failure(monkeypatch):
    mapper = _mapper(monkeypatch, fail=True)
    job = FS.Job("map", [0], 2)
    mapper._run(job)
    assert job.ok is False and isinstance(job.exc, RuntimeError) and "endsync failed" in str(job.exc), "the zero/fill kernels are not known to have run"
    ok_job = FS.Job("map", [0], 2)
    mapper2 = _mapper(monkeypatch, fail=False)
    mapper2._run(ok_job)
    assert ok_job.ok is True and ok_job.exc is None
