"""GIL inventory (1102): ``l3_secured.request`` ran a python ``int()`` over every slot of an arena-wide unsecured set after ``tolist()`` (already ints), and
``unsecured_keys_lo`` ended in ``np.unique`` (flatten copy + sort + mask) on an array it had just copied. Pinned: the same queued set / count and the same
sorted distinct keys as the old forms, the URGENT_MAX clear, and the switch ``FLLIPER_FORMHP_L3SEC_FAST=0``."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

import numpy as np
import pytest

from flliper.srt.mem_cache import l3_secured as l3s


@pytest.mark.parametrize("seed", range(6))
def test_sorted_unique_is_np_unique(seed):
    rng = np.random.default_rng(seed)
    for n in (0, 1, 2, 3, 50, 5000):
        a = rng.integers(0, 2 ** 64 - 1, size=n, dtype=np.uint64) if seed % 2 else rng.integers(0, 40, size=n).astype(np.uint64)
        got = l3s.sorted_unique_u64(a.copy())
        want = np.unique(a)
        assert got.dtype == want.dtype == np.uint64 and np.array_equal(got, want)


def test_request_queues_the_same_set_and_count_with_and_without_the_switch(monkeypatch):
    out = {}
    for sw in ("1", "0"):
        monkeypatch.setenv("FLLIPER_FORMHP_L3SEC_FAST", sw)
        arena = types.SimpleNamespace()
        slots = np.array([5, 3, 3, 9, 100000], dtype=np.int64)
        n = l3s.request(arena, slots)
        n2 = l3s.request(arena, np.array([1, 5], dtype=np.int64))
        out[sw] = (n, n2, sorted(arena._l3wb_urgent), all(type(x) is int for x in arena._l3wb_urgent))
    assert out["1"] == out["0"] == (5, 2, [1, 3, 5, 9, 100000], True)
    assert l3s.request(types.SimpleNamespace(), np.zeros(0, dtype=np.int64)) == 0


def test_the_urgent_cap_still_clears_the_set_first(monkeypatch):
    monkeypatch.setattr(l3s, "URGENT_MAX", 4)
    arena = types.SimpleNamespace()
    l3s.request(arena, np.array([1, 2, 3], dtype=np.int64))
    l3s.request(arena, np.array([7, 8], dtype=np.int64))
    assert sorted(arena._l3wb_urgent) == [7, 8]
