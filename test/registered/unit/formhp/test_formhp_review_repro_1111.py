# SPDX-License-Identifier: Apache-2.0
"""Reviewer repro pins for formhp-vramnext-1111 A (taken from the review scratchpad rev1111).

P1: after a sizing step the ring is NARROWER than the requested wave; pump() must slice waves by the ring's REAL width
(``self._ring[0][0].shape[0]``) -- with the requested W it indexes past the group and the IndexError lands outside every try, killing the pass.
P2: a genuine room of 0 (card at/below the hard line) must NOT be read as "unreadable": at 0 room there is no ring at all, the named CPU fall-back
takes the window directly. Both were red on ffead22fd0, green on the Nachbesserung. The third scratchpad test (preevict budget) is NOT part of
this file -- D' lands separately. CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_cold_stream as cs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

W13 = (2, 4)
W2 = (3,)


def _arena(n):
    return [types.SimpleNamespace(gu=torch.zeros(W13, dtype=torch.uint8), down=torch.zeros(W2, dtype=torch.uint8), sg=1.0, sd=1.0)
            for _ in range(n)]


def test_pump_after_width_shrink(monkeypatch):
    """A1: ring shrunk to width 4 (requested 8); pump() passes _ring_key[0]=8 as W."""
    arenas = {0: _arena(16), 1: _arena(16), 2: _arena(16)}
    w = cs.GpuStreamColdWave(arenas, device="cpu", wave=8, grouped=False, copy_stream=False, pin=False, convert=lambda *a, **k: None)
    w.prefetch = True
    # room fits 2 x 4 slots (2*4*11 = 88 B) but not 2 x 8 (176 B)
    monkeypatch.setattr(cs, "_ring_room_bytes", lambda d, c: 100)
    bufs = w._ring_for(8, W13, W2, groups=2)
    assert int(bufs[0][0].shape[0]) == 4, bufs[0][0].shape
    w._pump_layer = 0
    w._main_layer = 0
    err = None
    try:
        w.pump(capped=False)
    except Exception as e:  # noqa: BLE001
        err = e
    print("PUMP RESULT:", type(err).__name__ if err else None, str(err)[:300] if err else "")
    assert err is None, f"pump after width shrink raised {type(err).__name__}: {err}"


def test_room_zero_allocates_full_ring(monkeypatch):
    """A2: a genuine room of 0 (card at/below the hard line) is read as 'unreadable' -> the FULL ring is allocated."""
    w = cs.GpuStreamColdWave({}, device="cpu", wave=8, grouped=False, copy_stream=False, pin=False, convert=lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (300 << 20, 32000 << 20), raising=False)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: 0, raising=False)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: 0, raising=False)
    room = cs._ring_room_bytes(torch.device("cpu"), True)
    print("ROOM:", room)
    assert room == 0
    bufs = None
    err = None
    try:
        bufs = w._ring_for(8, W13, W2, groups=4)
    except Exception as e:  # noqa: BLE001 -- the named fall-back IS the expected outcome at room 0
        err = e
    print("RING:", None if bufs is None else (len(bufs), int(bufs[0][0].shape[0])), "err:", type(err).__name__ if err else None)
    assert err is not None and "does not fit the room" in str(err), err
    if bufs is not None:
        assert not (len(bufs) == 4 and int(bufs[0][0].shape[0]) == 8), "room 0 -> full requested ring allocated"
