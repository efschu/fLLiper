# SPDX-License-Identifier: Apache-2.0
"""formhp-qsalens-1102: the QSA extend path's sequence lengths beside a side read. CPU only, plain pytest.

230z4-6 (gpucore.717 / .726 / .833, Xid 13): ``_sparse_gqa_chunk_prefill`` read a top-k position >= n. The indexer selects positions below the DEVICE
``seq_lens``; the extend's ``n`` (staged K/V rows, ``req_to_token[row, :n]``, ``cu_seqlens_k``, the metadata's ``max_length``) came from the HOST mirror
``seq_lens_cpu``. 9009426a4 masks the kernel (no crash, but the rows beyond n are missing from the attention). Beside a side read every row now takes
max(host, device) (one read-back per forward, cached); elsewhere the host list as before. This is the defensive half: WHERE the host mirror falls behind is
what the FORMHP-QSA-CKBOUND probe measures.
"""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.attention import flashinfer_backend as fb
from flliper.srt.layers.attention import qwen_sparse_attn_backend as qb


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FLASHINFER_KV_INDICES_FIT", raising=False)
    if hasattr(qb, "_QSA_LENS_SAID"):
        qb._QSA_LENS_SAID[0] = 0


def _fb(host, dev):
    return types.SimpleNamespace(seq_lens_cpu=torch.tensor(host), seq_lens=torch.tensor(dev), rids=["rid-a", "rid-b"][: len(host)])


def test_beside_a_side_read_the_device_length_wins_and_is_named(monkeypatch, caplog):
    monkeypatch.setattr(fb, "_side_read_guard", lambda: True)
    f = _fb_r2t([10, 7], [14, 7], allocated_to=[20, 20])
    with caplog.at_level(logging.WARNING):
        assert qb.qsa_forward_lens(f) == [14, 7]  # RED on 9009426a4: [10, 7] -- n shorter than the indexer's length, the newest rows missing
    assert any("FORMHP-QSA-LENS" in r.getMessage() and "(0, 10, 14)" in r.getMessage() and "rid-a" in r.getMessage() for r in caplog.records)
    f.seq_lens = None  # cached on the forward batch: one read-back per forward, never per layer
    assert qb.qsa_forward_lens(f) == [14, 7]


def test_without_a_side_read_or_with_the_notaus_or_in_a_capture_the_host_list_stands(monkeypatch):
    f = _fb([10, 7], [14, 7])
    monkeypatch.setattr(fb, "_side_read_guard", lambda: False)
    assert qb.qsa_forward_lens(f) == [10, 7]
    monkeypatch.setattr(fb, "_side_read_guard", lambda: True)
    monkeypatch.setenv("FLLIPER_FLASHINFER_KV_INDICES_FIT", "0")
    assert qb.qsa_forward_lens(_fb([10, 7], [14, 7])) == [10, 7]
    monkeypatch.delenv("FLLIPER_FLASHINFER_KV_INDICES_FIT")
    assert qb.qsa_forward_lens(_fb([10, 7], [10, 7])) == [10, 7]  # an exact mirror: nothing to say
    assert qb.qsa_forward_lens(_fb([10, 7], [8, 7])) == [10, 7]  # the host longer than the device: the host stays (max)
    assert qb.qsa_forward_lens(types.SimpleNamespace(seq_lens_cpu=None, seq_lens=torch.tensor([1]))) is None
    f2 = types.SimpleNamespace(seq_lens_cpu=torch.tensor([10]), seq_lens=None)
    assert qb.qsa_forward_lens(f2) == [10]  # unreadable device lengths: the host list


def test_both_extend_sites_use_the_helper():
    import inspect

    src = inspect.getsource(qb)
    assert "sequence_lens = qsa_forward_lens(forward_batch)" in src
    assert "max_length = int(max(qsa_forward_lens(forward_batch)[:batch_size]))" in src


# ---------------------------------------------------------------------------------------------------------------------------------
# condition: max(host, device) only over ALLOCATED positions
# ---------------------------------------------------------------------------------------------------------------------------------
def _fb_r2t(host, dev, allocated_to):
    r2t = torch.zeros(4, 64, dtype=torch.int32)
    for row, upto in enumerate(allocated_to):
        r2t[row + 1, :upto] = torch.arange(1, upto + 1, dtype=torch.int32) + 100 * row  # pool row row+1: slots allocated for [0, upto)
    f = _fb(host, dev)
    f.req_to_token_pool = types.SimpleNamespace(req_to_token=r2t)
    f.req_pool_indices = torch.arange(1, len(host) + 1)
    return f


def test_the_device_length_counts_only_when_its_last_position_is_allocated(monkeypatch, caplog):
    monkeypatch.setattr(fb, "_side_read_guard", lambda: True)
    with caplog.at_level(logging.WARNING):
        assert qb.qsa_forward_lens(_fb_r2t([10, 7], [14, 7], allocated_to=[20, 20])) == [14, 7]  # allocated through 14: trusted
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        # the device counts a position whose slot is NOT allocated (req_to_token == 0 there): the host length stays, named
        assert qb.qsa_forward_lens(_fb_r2t([10, 7], [14, 7], allocated_to=[12, 20])) == [10, 7]
    assert any("NO allocated slot" in r.getMessage() and "(0, 10, 14)" in r.getMessage() for r in caplog.records)
    # beyond the table's width: not trusted either
    assert qb.qsa_forward_lens(_fb_r2t([10, 7], [100, 7], allocated_to=[64, 20])) == [10, 7]
    # no req_to_token on the batch: not provable, the host length stays
    assert qb.qsa_forward_lens(_fb([10, 7], [14, 7])) == [10, 7]
