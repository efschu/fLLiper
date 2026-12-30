# SPDX-License-Identifier: Apache-2.0
"""formhp-vramnext-1111 A: the cold ring sizes itself to the room BEFORE it allocates -- every allocation caught, none uncaught.

Image 7 died on the 5090: "FORMHP-COLDSTREAM FALLBACK cpu round=55466 layer=0 rows=15794 ..." then torch
"Tried to allocate 226.00 MiB ... 73.06 MiB is free". The first ``_alloc_ring`` of ``_ring_for`` was caught (OOM -> the two-wave ring), the SECOND one
in the except branch stood there unguarded. VRAM rules 24.10./11.10.: runtime allocations post to the hard line (near-OOM + user reserve + OOM step);
hard is only that line. Now ``_ring_for`` reads the room first (driver-free + allocator cache less the hard line, ``_ring_room_bytes``) and shrinks
into it (groups down to 2 first, then the wave width halved to 1, each step counted ``ring_sized``, named once per pattern as "RING SIZED to the room");
every allocation attempt is caught; when even the minimum does not fit, the named fall-back of ``formhp_worker_forward._stream_cold`` (CPU cold wave)
takes the window -- no uncaught OutOfMemoryError leaves ``_ring_for``. CPU only, plain pytest, never -n.
MUTANTS: shrink removed -> (a) red; hard line without the OOM step -> (d) red; the retry after a caught OOM removed -> the retry test red; the second
(already caught) allocation unguarded again -> the retry test red. Checked red, restored.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as cs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
W13 = (2, 4)      # 8 bytes per slot
W2 = (3,)         # 3 bytes per slot


def _wave(**kw):
    kw.setdefault("device", "cpu")
    kw.setdefault("wave", 8)
    kw.setdefault("grouped", False)
    kw.setdefault("copy_stream", False)
    kw.setdefault("pin", False)
    kw.setdefault("convert", lambda *a, **k: None)
    return cs.GpuStreamColdWave({}, **kw)


def _ring_bytes(g, w):
    return cs._ring_size_bytes(g, w, W13, W2)


def test_tight_room_shrinks_groups_then_width():
    """(a) rows-heavy window, knapp free: the requested 4x8 ring (352 B) misses the room, the shrunk one fits -- returned, never raised."""
    w = _wave()
    calls = []

    def room(device, cuda):
        calls.append(1)
        return 200                                       # fits 2x8 (176 B), not 4x8 (352 B)

    orig = cs._ring_room_bytes
    cs._ring_room_bytes = room
    try:
        bufs = w._ring_for(8, W13, W2, groups=4)
    finally:
        cs._ring_room_bytes = orig
    assert len(bufs) == 2 and int(bufs[0][0].shape[0]) == 8          # groups shrank, width kept (the order of the shrink)
    assert w.stats.get("ring_sized", 0) >= 1 and w._ring_short
    assert calls, "the room was read before the allocation"


def test_only_the_minimum_fits_after_a_caught_oom():
    """The except-path: every attempt is caught; after the first OOM the retry loop keeps shrinking (width halves) until the allocation lands."""
    w = _wave()
    seen = []

    def alloc(g, W, s13, s2):
        seen.append((g, W))
        if W > 1:
            raise torch.OutOfMemoryError("stub: card full")
        return [(torch.empty((W, *s13), dtype=torch.uint8), torch.empty((W, *s2), dtype=torch.uint8))] * g

    orig_room = cs._ring_room_bytes
    orig_alloc = w._alloc_ring
    cs._ring_room_bytes = lambda device, cuda: None                  # NOT readable (None) -> sizing on the caught-OOM retry alone
    w._alloc_ring = alloc
    try:
        bufs = w._ring_for(8, W13, W2, groups=4)
    finally:
        cs._ring_room_bytes = orig_room
        del w._alloc_ring
    assert seen and seen[-1] == (2, 1), seen                         # shrank width to the minimum, still returned
    assert len(bufs) == 2
    assert w.stats.get("ring_short", 0) >= 1


def test_nothing_fits_names_the_cpu_fall_back_instead_of_raising_oom(monkeypatch):
    """(b) even the minimum misses: a NAMED RuntimeError (the fall-back carrier of ``formhp_worker_forward._stream_cold``), not a leaked OOM."""
    w = _wave()

    def alloc(g, W, s13, s2):
        raise torch.OutOfMemoryError("stub: card full")

    monkeypatch.setattr(cs, "_ring_room_bytes", lambda device, cuda: 1)   # even 2x1 (22 B) misses 1 B
    monkeypatch.setattr(w, "_alloc_ring", alloc, raising=False)
    with pytest.raises(RuntimeError) as ei:
        w._ring_for(8, W13, W2, groups=4)
    assert "does not fit" in str(ei.value)


def test_enough_room_keeps_the_requested_ring_byte_identical():
    """(c) ample room: the old path unchanged -- g and W as asked, no sized-counting, no short flag."""
    w = _wave()
    bufs = w._ring_for(8, W13, W2, groups=4)
    assert len(bufs) == 4 and int(bufs[0][0].shape[0]) == 8
    assert not w._ring_short and not w.stats.get("ring_sized", 0)


def test_room_zero_goes_straight_to_the_named_fallback_without_allocating(monkeypatch):
    """(review A 1.2) a REAL room of 0 is not "unreadable": no ring is built at all, the named fall-back takes the window."""
    w = _wave()
    calls = []
    monkeypatch.setattr(cs, "_ring_room_bytes", lambda device, cuda: 0)
    monkeypatch.setattr(w, "_alloc_ring", lambda g, W, s1, s2: calls.append(1) or [], raising=False)
    with pytest.raises(RuntimeError) as ei:
        w._ring_for(8, W13, W2, groups=4)
    assert "does not fit the room" in str(ei.value)
    assert calls == []


def test_unreadable_room_is_named_once_and_sizes_on_retries_only(monkeypatch, caplog):
    """(review A 1.2) None = unreadable: named once; the sizing itself comes from the caught-OOM retry, not from a phantom room."""
    import logging

    w = _wave()
    monkeypatch.setattr(cs, "_ring_room_bytes", lambda device, cuda: None)
    with caplog.at_level(logging.INFO, logger="flliper.srt.layers.moe.formhp_cold_stream"):
        bufs = w._ring_for(8, W13, W2, groups=4)                      # ample CPU torch: the requested size lands
        w._ring = None                                                # force a rebuild to check the once-only naming
        bufs2 = w._ring_for(8, W13, W2, groups=4)
    assert len(bufs) == 4 and len(bufs2) == 4
    lines = [r.getMessage() for r in caplog.records if "ring room unreadable" in r.getMessage()]
    assert len(lines) == 1, lines


def test_room_reading_carries_reserve_and_oom_step_in_the_hard_line(monkeypatch):
    """(d) room = free + GENERAL cache (the decide figure) - (near-OOM + user reserve + OOM step); all three hard-line parts must be in."""
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (1000 * MIB, 32000 * MIB), raising=False)
    monkeypatch.setattr(cf, "general_cache_bytes", lambda t, device=None: 400 * MIB)   # the decide figure, not the raw reserved-less-allocated
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 300 * MIB)
    monkeypatch.setattr(cf, "lend_keep_oom_step_mib", lambda: 128)
    got = cs._ring_room_bytes(torch.device("cpu"), True)
    assert got == (1000 + 400 - cf.NEAR_OOM_MIB - 300 - 128) * MIB, got // MIB


def test_general_cache_is_the_decide_figure_not_the_raw_cache(monkeypatch):
    """(review A 1.3) the ring takes ONLY the general cache: graph-private shares and the kept pass pools are not its to take."""
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (1000 * MIB, 32000 * MIB), raising=False)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: 600 * MIB, raising=False)      # raw reserved-less-allocated would be 400 MiB here
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: 200 * MIB, raising=False)
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(cf, "lend_keep_oom_step_mib", lambda: 0)
    calls = []

    def gc(t, device=None):
        calls.append(1)
        return 42 * MIB

    monkeypatch.setattr(cf, "general_cache_bytes", gc)
    got = cs._ring_room_bytes(torch.device("cpu"), True)
    assert calls and got == (1000 + 42 - cf.NEAR_OOM_MIB) * MIB, got // MIB   # via the shared helper, with its exclusions


def test_pinned_pool_share_is_off_the_ring_room_too(monkeypatch):
    """(Auflage 2) decide subtracts pool_book from avail; the ring room must not count the pools' booked share either."""
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (1000 * MIB, 32000 * MIB), raising=False)
    monkeypatch.setattr(cf, "general_cache_bytes", lambda t, device=None: 400 * MIB)
    monkeypatch.setattr(cf, "pool_book_bytes", lambda t, general=None, device=None: 7 * MIB)   # the pools' booked share
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(cf, "lend_keep_oom_step_mib", lambda: 0)
    got = cs._ring_room_bytes(torch.device("cpu"), True)
    assert got == (1000 + 400 - 7 - cf.NEAR_OOM_MIB) * MIB, got // MIB


def test_unreadable_room_names_a_dash_in_the_fall_back_message(monkeypatch):
    """(Auflage 1) room None + failing allocations: the named RuntimeError must carry '-' -- a None // _MIB inside the message would
    replace the named fall-back with a TypeError."""
    w = _wave()
    monkeypatch.setattr(cs, "_ring_room_bytes", lambda device, cuda: None)

    def alloc(g, W, s13, s2):
        raise torch.OutOfMemoryError("stub")

    monkeypatch.setattr(w, "_alloc_ring", alloc, raising=False)
    with pytest.raises(RuntimeError) as ei:
        w._ring_for(8, W13, W2, groups=2)
    assert "does not fit the room (- MiB)" in str(ei.value), str(ei.value)


def test_sized_step_is_logged_once_per_pattern(caplog):
    import logging

    w = _wave()
    orig_room = cs._ring_room_bytes
    cs._ring_room_bytes = lambda device, cuda: 200
    try:
        with caplog.at_level(logging.INFO, logger="flliper.srt.layers.moe.formhp_cold_stream"):
            w._ring_for(8, W13, W2, groups=4)
            w._ring_for(8, W13, W2, groups=4)                        # second call: same ring, same pattern -- no second line
    finally:
        cs._ring_room_bytes = orig_room
    lines = [r.getMessage() for r in caplog.records if "RING SIZED to the room" in r.getMessage()]
    assert len(lines) == 1, lines
    assert "g=2" in lines[0] and "W=8" in lines[0] and "free=" in lines[0], lines[0]   # the pattern fields are named
