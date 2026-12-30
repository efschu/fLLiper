# SPDX-License-Identifier: Apache-2.0
"""A card that has no room to work out the order of the pool's free ids does not end the server: the host works out the same one.

The order (``d_token_placement.weighted_interleave``) takes some ten fields of the number of ids, 6 MB each for the 27B's 750 000. That request failed on a card with 20 MiB left, inside the scheduler."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.pdflip import d_token_placement as P
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _pool(size=640):
    from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

    a = PagedTokenToKVPoolAllocator(size, page_size=1, dtype=torch.float16, device="cpu", kvcache=None, need_sort=True)
    a.set_owner_placement(P.OwnerPlacement(P.PlacementSpec("bandwidth", P.RC9_EFF_BW_GBS, reapply_every=1), prefix_fn=lambda: (0, 10, 21, 32)))
    return a


def _once(monkeypatch, where, name):
    """The card has no room for the next call of ``where.name``."""
    real, left = getattr(where, name), [1]

    def f(*a, **k):
        if left[0]:
            left[0] -= 1
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB.")
        return real(*a, **k)

    monkeypatch.setattr(where, name, f)
    return left


@pytest.mark.parametrize("where", ["the order", "the sorting of what came back"])
def test_a_full_card_does_not_end_the_server_and_the_order_is_the_same(monkeypatch, where):
    full, free = _pool(), _pool()
    held = [(full.alloc(64), free.alloc(64)) for _ in range(5)]
    assert all(torch.equal(a, b) for a, b in held)
    for a, b in held[1:3]:
        full.free(a)
        free.free(b)
    before = full.free_pages
    if where == "the order":
        full._merge_and_sort_free_unbiased(), free._merge_and_sort_free_unbiased()
        before = full.free_pages
        left = _once(monkeypatch, P, "weighted_interleave")
    else:
        assert len(full.release_pages) > 0
        left = _once(monkeypatch, torch, "sort")
    full._apply_owner_placement()
    assert left == [0]
    free._apply_owner_placement()
    assert torch.equal(full.free_pages, free.free_pages) and len(full.release_pages) == len(free.release_pages) == 0
    if where == "the order":
        assert full.free_pages.data_ptr() == before.data_ptr(), "the place it has, no other one"
    taken = torch.cat([held[0][0], held[3][0], held[4][0], full.free_pages])
    assert torch.equal(torch.sort(taken).values, torch.arange(1, 641)), "an id is lost, or there twice"
    assert torch.equal(full.alloc(32), free.alloc(32))
