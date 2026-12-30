# SPDX-License-Identifier: Apache-2.0
"""formhp-visionlease-hotfix-1107: the rows the in-rank vision stage (leased tower) attaches as precomputed_embeddings are taken by the
chunked path, and a mixed batch never raises -- before, both asked the tower a leased boot does not hold (230v5p)."""

import torch

from flliper.srt.managers import mm_utils as mu
from flliper.srt.managers.schedule_batch import Modality, MultimodalDataItem


def _item(start, n, rows=None, h=7):
    it = MultimodalDataItem(modality=Modality.IMAGE, hash=h, pad_value=h, offsets=[(start, start + n - 1)])
    if rows is not None:
        it.precomputed_embeddings = rows
    return it


def _no_tower(items):
    raise RuntimeError("image input reached a model whose vision tower was not built")


def test_chunked_path_takes_precomputed_rows(monkeypatch):
    monkeypatch.setattr(mu, "embedding_cache", mu.MultiModalStaticCache(1 << 20))
    rows = torch.randn(10, 8)
    it = _item(5, 10, rows)
    out = mu._get_chunked_embedding_by_item(_no_tower, [it], [(5, 14)], 0, 32, torch.device("cpu"))
    assert out is not None and torch.equal(out, rows)


def test_chunked_path_takes_a_partial_chunk_of_precomputed_rows(monkeypatch):
    monkeypatch.setattr(mu, "embedding_cache", mu.MultiModalStaticCache(1 << 20))
    rows = torch.randn(10, 8)
    it = _item(5, 10, rows)
    out = mu._get_chunked_embedding_by_item(_no_tower, [it], [(5, 14)], 0, 10, torch.device("cpu"))  # chunk [0,10): rows 0..4
    assert out is not None and torch.equal(out, rows[:5])


def test_mixed_batch_returns_none_instead_of_raising():
    a = _item(0, 4, torch.randn(4, 8), h=1)
    b = _item(0, 4, None, h=2)
    out = mu._get_precomputed_embedding([a, b], [0, 1, 2], [0, 0], [8, 8], [[(0, 3)], [(0, 3)]])
    assert out is None


def test_wrong_row_count_still_misses(monkeypatch):
    monkeypatch.setattr(mu, "embedding_cache", mu.MultiModalStaticCache(1 << 20))
    it = _item(5, 10, torch.randn(9, 8))
    try:
        mu._get_chunked_embedding_by_item(_no_tower, [it], [(5, 14)], 0, 32, torch.device("cpu"))
    except RuntimeError as e:
        assert "vision tower" in str(e)
    else:
        raise AssertionError("a row-count mismatch must not be taken as the image's rows")
