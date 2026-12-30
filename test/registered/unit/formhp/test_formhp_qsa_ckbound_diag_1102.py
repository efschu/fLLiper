# SPDX-License-Identifier: Apache-2.0
"""formhp-qsa-ckbound-diag-1102: the streamed prefix extend names a host/device sequence-length mismatch.

The indexer drops positions >= its own sequence length, so a top-k position >= the attention's n (seq_lens_cpu) means n is
shorter than the device length -- the 230z5/z6 Xid 13 class (masked in the kernel since formhp-qsa-ckbound-1102)."""

from __future__ import annotations

import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.attention import qwen_sparse_attn_backend as B
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _FB:
    def __init__(self, dev_lens):
        self.seq_lens = torch.tensor(dev_lens)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(B, "_CKBOUND", {"calls": 0, "logged": 0})


def test_a_position_past_the_host_length_is_named_with_both_lengths(caplog):
    caplog.set_level(logging.WARNING, logger=B.logger.name)
    rows = torch.tensor([[0, 5, 9, -1], [3, 10, 11, -1]], dtype=torch.int32)  # 10, 11 >= n=10
    B._ckbound_probe(rows, 10, 2, _FB([12]), 0, 7)
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "FORMHP-QSA-CKBOUND" in msg and "n_host=10" in msg and "n_device=12" in msg and "max_idx=11" in msg


def test_in_range_positions_log_nothing(caplog):
    caplog.set_level(logging.WARNING, logger=B.logger.name)
    rows = torch.tensor([[0, 5, 9, -1]], dtype=torch.int32)
    B._ckbound_probe(rows, 10, 1, _FB([10]), 0, 7)
    assert not [r for r in caplog.records if "CKBOUND" in r.getMessage()]


def test_sampling_and_the_line_cap(caplog):
    caplog.set_level(logging.WARNING, logger=B.logger.name)
    bad = torch.tensor([[99]], dtype=torch.int32)
    for _ in range(300):
        B._ckbound_probe(bad, 10, 1, _FB([100]), 0, 7)
    assert sum("FORMHP-QSA-CKBOUND top-k" in r.getMessage() for r in caplog.records) == 20
    B._CKBOUND.update(calls=300, logged=0)
    B._ckbound_probe(bad, 10, 1, _FB([100]), 0, 7)  # call 301: not sampled (> 256, not a multiple of 512)
    assert sum("FORMHP-QSA-CKBOUND top-k" in r.getMessage() for r in caplog.records) == 20
