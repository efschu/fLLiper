# SPDX-License-Identifier: Apache-2.0
"""formhp-p2pselftest-1102: the P2P direct-swap boot self-test no longer fails on a layer that holds one expert slot. CPU only, plain pytest.

Every boot since 22.10. (boot_..._9009426a41_1102_100637 line 922): ``FORMHP-SWAP-P2P-CHECKSUM MISMATCH direct selftest rank 0: IndexError: index 1 is out
of bounds for dimension 0 with size 1`` -> the adoption was undone on every rank, p2p=off, all host <-> 3080 moves through the host mailbox. The self-test
took its two experts as rows 0..1 of the 5090's LAYER 0 block -- which holds ONE slot there (the resident set is a placement result). The 3080 side read its
first layer's slots 0..1 the same way. Now: ``selftest_source_rows`` = n distinct (layer, row) pairs, lowest layer first, on both sides.
"""

from __future__ import annotations

import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_direct as sd


def _block(rows, width=8):
    return types.SimpleNamespace(**{f: torch.arange(rows * width, dtype=torch.uint8).reshape(rows, width) + 10 * rows for f in sd._fields()})


def test_the_logged_failure_old_rows_0_to_n_of_a_one_slot_layer_0():
    blocks = {0: _block(1), 1: _block(5)}
    f = sd._fields()[0]
    with pytest.raises(IndexError, match=r"index 1 is out of bounds for dimension 0 with size 1"):
        torch.cat([sd.field_rows(getattr(blocks[0], f))[j].reshape(-1) for j in range(sd.SELFTEST_EXPERTS)])  # what _selftest did: RED


def test_source_rows_are_distinct_lowest_layer_first_and_a_short_card_is_named():
    rows = {0: 1, 1: 5, 2: 3}
    assert sd.selftest_source_rows(list(rows), 2, rows.__getitem__) == [(0, 0), (1, 0)]
    assert sd.selftest_source_rows([2, 0, 1], 4, rows.__getitem__) == [(0, 0), (1, 0), (1, 1), (1, 2)]  # unsorted input, sorted walk
    assert sd.selftest_source_rows([5], 1, lambda l: 1) == [(5, 0)]
    assert len(set(sd.selftest_source_rows(list(rows), 9, rows.__getitem__))) == 9
    with pytest.raises(RuntimeError, match=r"holds 9 expert row\(s\) in all, the self-test needs 10"):
        sd.selftest_source_rows(list(rows), 10, rows.__getitem__)
    with pytest.raises(RuntimeError, match="holds 0 expert row"):
        sd.selftest_source_rows([], 2, rows.__getitem__)


def test_the_selftest_builds_its_source_from_the_pairs_on_both_sides():
    src = inspect.getsource(sd._selftest)
    assert src.count("selftest_source_rows(") == 2  # the 5090's source rows and the 3080's own arena rows
    assert "for j in range(n) for f in _fields()" not in src  # no rows 0..n-1 of one layer on the host
    assert "for j in range(n) for _f, name in _field_params()" not in src  # nor on the 3080
    assert "landed, arena_ck, r_pairs = got[r][0]" in src  # the host reads exactly the rows the 3080 checksummed
