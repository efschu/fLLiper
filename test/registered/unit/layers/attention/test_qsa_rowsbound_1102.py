# SPDX-License-Identifier: Apache-2.0
"""formhp-qsa-rowsbound-1102: the rows path's eager top-k translation is independent of the HOST length.

The extend / verify metadata masks ``logical < sequence_lengths`` with the DEVICE lengths (the ones the indexer selected with), but the eager
route translated through ``token_slot_table = req_to_token[row, :max_length]`` with ``max_length`` from the HOST lengths (qsa_forward_lens).
With host < device (the side-read class of FORMHP-QSA-LENS / CKBOUND) a valid position >= max_length was clamped to the last column: the
newest cells read an OLDER token's slot, silently. Now the eager route reads ``req_to_token`` (the graph route's code): the true slot for
those positions, bit-identical below max_length, and FORMHP-QSA-ROWSBOUND names the gap. CPU, no Triton."""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from flliper.srt.layers.attention import qwen_sparse_attn_backend as be  # noqa: E402


def _setup(device_lens, host_width, rows_per_seq=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    B = len(device_lens)
    req_rows = torch.arange(1, B + 1, dtype=torch.int32)
    width = max(device_lens) + 16
    r2t = torch.zeros((B + 1, width), dtype=torch.int32)
    for b in range(B):
        r2t[b + 1] = torch.randperm(50000, generator=g)[:width].to(torch.int32) + 64  # scattered slots
    rows_per_seq = rows_per_seq or [1] * B
    seq_ids = torch.repeat_interleave(torch.arange(B, dtype=torch.int32), torch.tensor(rows_per_seq))
    md = be.QwenSparseAttnMetadata(
        sequence_lengths=torch.tensor(device_lens, dtype=torch.int32),
        token_to_batch_idx=seq_ids,
        token_slot_table=r2t[req_rows.long(), :host_width],  # what the eager metadata builds from the HOST max_length
        indexer_metadata=None,
        row_req_pool_indices=req_rows,
        is_cuda_graph=False,
    )
    bk = object.__new__(be.QwenSparseAttnBackend)
    bk.req_to_token = r2t
    bk.dcp_size = 1
    return bk, md, r2t, req_rows, seq_ids


def _truth(topk, r2t, req_rows, seq_ids, device_lens):
    out = torch.full_like(topk, -1)
    for i in range(topk.shape[0]):
        b = int(seq_ids[i])
        for j in range(topk.shape[1]):
            p = int(topk[i, j])
            if 0 <= p < device_lens[b]:
                out[i, j] = r2t[int(req_rows[b]), p]
    return out


def test_gap_positions_read_their_own_slot_not_the_clamped_one(caplog):
    device_lens, host_width = [120, 80], 100  # seq 0: host 100 < device 120 (the gap: positions 100..119)
    bk, md, r2t, req_rows, seq_ids = _setup(device_lens, host_width)
    topk = torch.tensor([[0, 50, 99, 100, 110, 119, 120, -1], [0, 5, 79, 80, -1, -1, -1, -1]], dtype=torch.int32)
    be._ROWSBOUND.update(calls=0, logged=0, acc=None, pin=None, ev=None, seen=0)
    with caplog.at_level(logging.WARNING):
        got = be.QwenSparseAttnBackend._topk_rows(bk, topk, md)
    want = _truth(topk, r2t, req_rows, seq_ids, device_lens)
    assert torch.equal(got, want)
    # the old eager route (still the fallback without req_to_token): the gap lanes read column 99's slot -- the defect
    old = be.QwenSparseAttnBackend._logical_to_physical(topk, md)
    assert int(old[0, 3]) == int(r2t[1, 99]) != int(want[0, 3])
    assert any("FORMHP-QSA-ROWSBOUND 3 top-k position(s)" in r.getMessage() for r in caplog.records)


def test_bit_identical_to_the_old_route_inside_the_width_and_quiet(caplog):
    torch.manual_seed(3)
    device_lens = [700, 333, 1024]
    rows = [4, 1, 8]  # a verify-like fan-out and a decode row
    bk, md, r2t, req_rows, seq_ids = _setup(device_lens, max(device_lens), rows_per_seq=rows, seed=4)
    topk = torch.full((sum(rows), 64), -1, dtype=torch.int32)
    for i in range(topk.shape[0]):
        n = device_lens[int(seq_ids[i])]
        k = int(torch.randint(1, 64, ()))
        topk[i, :k] = torch.randint(0, n + 8, (k,), dtype=torch.int32)  # includes positions past the device length (masked)
    be._ROWSBOUND.update(calls=0, logged=0, acc=None, pin=None, ev=None, seen=0)
    with caplog.at_level(logging.WARNING):
        got = be.QwenSparseAttnBackend._topk_rows(bk, topk, md)
    assert torch.equal(got, be.QwenSparseAttnBackend._logical_to_physical(topk, md))
    assert not any("ROWSBOUND" in r.getMessage() for r in caplog.records)


def test_without_req_to_token_the_old_route_stays():
    bk, md, r2t, req_rows, seq_ids = _setup([50], 50)
    bk.req_to_token = None
    topk = torch.tensor([[0, 10, 49, -1]], dtype=torch.int32)
    assert torch.equal(be.QwenSparseAttnBackend._topk_rows(bk, topk, md), be.QwenSparseAttnBackend._logical_to_physical(topk, md))


def test_the_probe_reports_deltas_and_never_reads_the_device_in_the_forward(caplog):
    """Review 30: the gap count lives in a device counter; the forward never calls .item() on it (a lagged pinned read on the card,
    an immediate read only on a CPU tensor). Two calls with 3 and 2 gap lanes -> two lines, 3 then 2 (deltas), total 5."""
    import inspect

    src = inspect.getsource(be._rowsbound_probe)
    body = src.split('"""', 2)[2]
    assert ".item()" not in body.replace('_ROWSBOUND["pin"].item()', "")  # the only host read: the pinned copy after its event
    assert "pin_memory" in body and "ev.query()" in body and "non_blocking=True" in body
    device_lens, host_width = [120, 80], 100
    bk, md, r2t, req_rows, seq_ids = _setup(device_lens, host_width)
    be._ROWSBOUND.update(calls=0, logged=0, acc=None, pin=None, ev=None, seen=0)
    t1 = torch.tensor([[100, 110, 119, -1], [0, -1, -1, -1]], dtype=torch.int32)
    t2 = torch.tensor([[101, 102, -1, -1], [1, -1, -1, -1]], dtype=torch.int32)
    with caplog.at_level(logging.WARNING):
        be.QwenSparseAttnBackend._topk_rows(bk, t1, md)
        be.QwenSparseAttnBackend._topk_rows(bk, t2, md)
    msgs = [r.getMessage() for r in caplog.records if "ROWSBOUND" in r.getMessage()]
    assert len(msgs) == 2 and msgs[0].startswith("FORMHP-QSA-ROWSBOUND 3 ") and msgs[1].startswith("FORMHP-QSA-ROWSBOUND 2 "), msgs
    assert "total 5" in msgs[1]
