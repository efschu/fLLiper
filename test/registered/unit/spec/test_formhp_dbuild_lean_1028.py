# SPDX-License-Identifier: Apache-2.0
"""formhp-dbuild-1028: FLLIPER_FORMHP_DBUILD_LEAN (dflash_solo_pool.py) -- the window pool's per-round draft prep with fewer
small torch calls must leave EXACTLY the same state as the previous bodies.

CPU only. Two mappers from the same seed, one lean, one not, run the same decode-prep sequence (window-tail marks, the
per-request tail clear with lookback, the sync-free row rebuild with and without hole return, the write translate) over
random batches incl. out-of-range / negative / unmapped / padded entries; every output tensor and every mapper buffer
(map, reverse map, epochs, tail marks, counters, free stack) and the draft req_to_token table must be equal.
Switch off = the previous bodies (the flag is read per mapper).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.speculative import dflash_solo_pool as P
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_BUFS = ("map", "_slot_global", "_slot_epoch", "_slot_tail", "_free", "_counters", "_alias_carried")


def _mapper(lean: bool, num_global: int, num_draft: int, monkeypatch) -> P.DraftKVSlotMapper:
    monkeypatch.setenv("FLLIPER_FORMHP_DBUILD_LEAN", "1" if lean else "0")
    m = P.DraftKVSlotMapper(num_global, num_draft, 64, device="cpu", sync_free=True)
    assert m._lean is lean
    return m


def _state(m):
    return {k: getattr(m, k).clone() for k in _BUFS if isinstance(getattr(m, k, None), torch.Tensor)}


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("target_dtype", [torch.int32, torch.int64])
def test_lean_prep_is_bit_identical(seed, target_dtype, monkeypatch):
    num_global, num_draft, width, dwidth, rows = 4000, 700, 400, 320, 12
    ms = [_mapper(False, num_global, num_draft, monkeypatch), _mapper(True, num_global, num_draft, monkeypatch)]
    tables = [torch.full((rows, dwidth), -7, dtype=torch.int32) for _ in ms]
    gen = torch.Generator().manual_seed(seed)
    target = torch.randint(0, num_global + 1, (rows, width), generator=gen).to(target_dtype)  # incl. slot 0 + unmapped
    mapped = torch.randperm(num_global, generator=gen)[:500] + 1
    for m in ms:
        m.translate_write(mapped.clone())
        m.mark_window_tail(mapped[:200].clone())
    for rnd in range(4):
        bs = int(torch.randint(1, 7, (1,), generator=gen))
        rpi = torch.randperm(rows, generator=gen)[:bs]
        lengths = torch.randint(0, 220, (bs,), generator=gen).to(torch.int32)
        start = torch.randint(0, 150, (bs,), generator=gen)
        max_len = int(lengths.max()) + int(torch.randint(0, 9, (1,), generator=gen))
        holes_on = bool(rnd % 2)
        outs = []
        for m, tab in zip(ms, tables):
            m.begin_round()
            m.clear_window_tail_for_rows(target, rpi, start, lengths, max_len, lookback=64)
            h = P.rebuild_window_rows_sync_free(
                mapper=m, target_req_to_token=target, draft_req_to_token=tab, req_pool_indices=rpi,
                start=start, lengths=lengths, max_len=max_len, return_holes=holes_on,
            )
            blk = m.translate_write(torch.randint(1, num_global + 1, (bs * 4,), generator=torch.Generator().manual_seed(rnd)))
            outs.append((h, blk))
        (h0, b0), (h1, b1) = outs
        assert (h0 is None) == (h1 is None)
        if h0 is not None:
            assert torch.equal(h0, h1)
        assert torch.equal(b0, b1)
        assert torch.equal(tables[0], tables[1])
        s0, s1 = _state(ms[0]), _state(ms[1])
        assert s0.keys() == s1.keys()
        for k in s0:
            assert torch.equal(s0[k], s1[k]), k


def test_tail_slots_out_of_range_and_negative(monkeypatch):
    a = _mapper(False, 100, 40, monkeypatch)
    b = _mapper(True, 100, 40, monkeypatch)
    for m in (a, b):
        m.translate_write(torch.arange(1, 30))
    g = torch.tensor([-5, 0, 1, 7, 29, 30, 99, 100, 101, 10 ** 6])
    da, la = a._tail_slots(g)
    db, lb = b._tail_slots(g)
    assert torch.equal(da, db) and torch.equal(la, lb) and da.dtype == db.dtype == torch.int64


def test_ramp_is_a_cached_view_and_grows(monkeypatch):
    m = _mapper(True, 100, 40, monkeypatch)
    r1 = m._ramp_view(10, torch.device("cpu"))
    assert torch.equal(r1, torch.arange(10))
    base = m._ramp
    r2 = m._ramp_view(300, "cpu")
    assert m._ramp is base and torch.equal(r2, torch.arange(300))  # inside the 4096 floor: no new ramp
    r3 = m._ramp_view(5000, "cpu")
    assert m._ramp is not base and torch.equal(r3, torch.arange(5000))


def test_switch_off_is_the_previous_body(monkeypatch):
    m = _mapper(False, 100, 40, monkeypatch)
    m.clear_window_tail_for_rows(torch.zeros(4, 50, dtype=torch.int32), torch.tensor([1]), torch.tensor([3]),
                                 torch.tensor([5]), 5, lookback=4)
    assert m._ramp is None  # the old body allocates its own arange, the cached ramp is never built
