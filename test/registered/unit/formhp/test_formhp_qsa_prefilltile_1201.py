# SPDX-License-Identifier: Apache-2.0
"""formhp-qsa-prefilltile-1201 (454): the prefill MQA grid and the logits workspace come from the card, not from a fixed figure.

Measured (qsa/prefill_tiling.py has the lines): at 1M tokens the row-only grid launched 8 thread blocks on a 170-SM card, 16 times a 2048-row
block: 117.3 ms a block and layer on the 5090; the split grid 12.5 ms with the same workspace and bit-identical logits. CPU only: the grid and the
workspace are host arithmetic; the kernels' bit-identity is the bench's (test/registered/kernel/qsa/bench_qsa_prefill_tiling_1201.py)."""
from __future__ import annotations

import logging

import pytest
import torch

from flliper.srt import formhp_pfpool as PP
from flliper.srt.layers.attention.qsa import mqa
from flliper.srt.layers.attention.qsa import prefill_tiling as PT
from flliper.srt.layers.attention.qsa import qsa_indexer as QI

MIB = 1 << 20
CARD_5090 = (170, 32110 * MIB)
CARD_3080 = (68, 20480 * MIB)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (PT.SPLIT_ENV, PT.SPLIT_LIVE_ENV, PT.LOGITS_ENV, PP.STAGE_CTX_ENV):
        monkeypatch.delenv(k, raising=False)
    PT.reset_for_tests()
    saved = dict(PP._QSA)
    yield
    PP._QSA.clear()
    PP._QSA.update(saved)
    PT.reset_for_tests()


def _card(monkeypatch, facts):
    monkeypatch.setattr(PT, "card_facts", lambda device=None: facts)


def test_the_figures_of_the_measured_case():
    keys = 250000                                            # 1M tokens, one key per 4
    assert keys * 4 == 1000000 and (128 * MIB) // (keys * 4) == 134 and (64 * MIB) // (keys * 4) == 67
    assert 134 // 16 * 16 == 128 and 67 // 16 * 16 == 64      # rows a launch in 128 / 64 MiB: 8 / 4 row groups of 16
    assert -(-2048 // 128) == 16 and -(-2048 // 64) == 32     # launches a 2048-row block
    assert round(16 * 7.47, 1) == 119.5 and round(32 * 7.22) == 231   # ms a block from the bench's launch (measured whole: 117.3 / 227.8)


def test_the_grid_fills_the_card_and_never_exceeds_the_tiles():
    R = PT.resolve_prefill_split
    assert R(8, 250000, 170) == 85                           # 5090, 128 rows a launch: 8 x 85 = 680 thread blocks = 4 per SM
    assert R(4, 250000, 68) == 68                            # 3080, 64 rows a launch: 4 x 68 = 272 = 4 per SM
    assert R(128, 15625, 170) == 6                           # a whole 2048-row block at a short context
    assert R(1, 128, 170) == 2 and R(1, 64, 170) == 1        # never more thread blocks than 64-key tiles
    assert R(1, 1, 170) == 1 and R(0, 0, 170) == 1
    assert R(8, 250000, None) == 85 and R(8, 250000, 0) == 85   # a device that does not say: the resolver's default
    assert R(8, 250000, 24) == 12                            # a small card: 4 x 24 SMs over 8 row groups


def test_the_switch_pins_or_takes_the_grid_away_and_the_live_name_goes_first(monkeypatch):
    R = PT.resolve_prefill_split
    for off in ("0", "off", "OFF", "false", "no"):
        assert R(8, 250000, 170, off) == 1
    assert R(8, 250000, 170, "7") == 7 and R(8, 250, 170, "7") == 4 and R(8, 250000, 170, "viel") == 1
    monkeypatch.setenv(PT.SPLIT_ENV, "3")
    assert PT.split_spec() == "3" and R(8, 250000, 170) == 3
    monkeypatch.setenv(PT.SPLIT_LIVE_ENV, "off")             # the PF2b switch file's name: read first, no boot
    assert PT.split_spec() == "off" and R(8, 250000, 170) == 1
    monkeypatch.setenv(PT.SPLIT_LIVE_ENV, " ")               # an empty entry is no entry
    assert PT.split_spec() == "3"


def test_the_workspace_is_a_share_of_the_card():
    A = PT.auto_logits_bytes
    assert A(32110 * MIB) == 64 * MIB and A(32607 * MIB) == 64 * MIB     # 5090: 125 / 127 MiB -> the power of two below
    assert A(20480 * MIB) == 64 * MIB and A(16384 * MIB) == 64 * MIB     # 3080 (20 GiB), a 16 GiB card
    assert A(8192 * MIB) == 32 * MIB and A(49152 * MIB) == 128 * MIB and A(81920 * MIB) == 256 * MIB
    assert A(4096 * MIB) == 16 * MIB and A(2048 * MIB) == 16 * MIB       # never below one row group at 1M
    assert A(0) == PT.NO_CARD_BYTES == 128 * MIB                         # no card (torch reference path): the import's figure


def test_the_indexer_tiles_to_the_cards_share_and_the_switch_pins_it(monkeypatch):
    assert QI._qsa_prefill_logits_budget() == 128 * MIB      # this process has no card
    _card(monkeypatch, CARD_5090)
    assert PT.logits_budget_bytes() == 64 * MIB == QI._qsa_prefill_logits_budget()
    assert QI._qsa_prefill_row_chunk_size(2048, 250000, 8) == 64 and QI._qsa_prefill_row_chunk_size(2048, 18016, 8) == 928
    assert QI._qsa_prefill_row_chunk_size(2048, 512, 8) == 2048
    monkeypatch.setenv(PT.LOGITS_ENV, "256")
    assert PT.logits_budget_bytes() == 256 * MIB and QI._qsa_prefill_row_chunk_size(2048, 250000, 8) == 256
    monkeypatch.setenv(PT.LOGITS_ENV, "viel")                # not a number: the card's share
    assert PT.logits_budget_bytes() == 64 * MIB
    assert not hasattr(QI, "_QSA_PREFILL_LOGITS_BUDGET_BYTES")   # the fixed figure is gone


def test_the_pool_price_reads_the_same_workspace(monkeypatch):
    _card(monkeypatch, CARD_5090)
    PP.note_qsa_geometry(4, -1, 16)                          # what QSAIndexer.__init__ registers: "the card's share"
    assert PP._QSA["budget"] == -1
    assert PP.qsa_logits_bytes(16384, 262144) == 64 * MIB    # sliced to the workspace -> its class
    assert PP.qsa_logits_bytes(64, 1024) == 64 * 256 * 4     # small: exact
    monkeypatch.setenv(PT.LOGITS_ENV, "128")
    assert PP.qsa_logits_bytes(16384, 262144) == 128 * MIB   # the switch moves price and tiling together
    PP.note_qsa_geometry(4, 128 * MIB, 32)                   # an explicit figure (older callers / tests) stays what it says
    assert PP._QSA["budget"] == 128 * MIB


def test_a_stage_takes_its_cards_share_and_the_switch_file_still_pins_it(monkeypatch):
    _card(monkeypatch, CARD_3080)
    assert PP.stage_ctx_bytes() == 0                         # off a stage thread
    with PP.stage_exempt():
        assert PP.stage_ctx_bytes() == 64 * MIB == QI._qsa_prefill_logits_budget()      # auto
        monkeypatch.setenv(PP.STAGE_CTX_ENV, "512")          # the operating entry of 01.12. (the interim of before the split grid)
        assert PP.stage_ctx_bytes() == 512 * MIB and QI._qsa_prefill_row_chunk_size(2048, 250000, 8) == 528
        monkeypatch.setenv(PP.STAGE_CTX_ENV, "auto")
        assert PP.stage_ctx_bytes() == 64 * MIB
        monkeypatch.setenv(PP.STAGE_CTX_ENV, "0")            # no stage workspace: the indexer's own budget, exact buffers
        assert PP.stage_ctx_bytes() == 0 and QI._qsa_prefill_logits_budget() == 64 * MIB
        monkeypatch.setenv(PP.STAGE_CTX_ENV, "viel")
        assert PP.stage_ctx_bytes() == 64 * MIB
    _card(monkeypatch, (40, 8192 * MIB))
    with PP.stage_exempt():
        assert PP.stage_ctx_bytes() == 32 * MIB              # another card, another share


def test_the_launch_asks_the_grid_and_says_it_once(monkeypatch, caplog):
    monkeypatch.setattr(mqa, "_sm_count", lambda device: 170)
    _card(monkeypatch, CARD_5090)
    with caplog.at_level(logging.INFO):
        assert mqa.prefill_grid(128, 250000, 16, "cuda:0") == 85
        assert mqa.prefill_grid(128, 250000, 16, "cuda:0") == 85
        assert mqa.prefill_grid(16, 64, 16, "cuda:0") == 1   # one tile: the row-only kernel
    assert PT.STATS == {"launches": 3, "split_launches": 2, "split_max": 85, "ctas_max": 680}
    assert caplog.text.count(PT.MARK) == 1 and "8 row group(s) x split 85 = 680 thread blocks over 250000 keys" in caplog.text
    assert "workspace of one launch 64 MiB" in caplog.text
    monkeypatch.setenv(PT.SPLIT_LIVE_ENV, "0")
    assert mqa.prefill_grid(128, 250000, 16, "cuda:0") == 1


def test_the_split_grid_covers_every_tile_exactly_once():
    # the kernel's index arithmetic, on the host: CTA s walks tiles s*stride .. s*stride+stride-1 below n_tiles
    for n_tiles in (1, 2, 61, 3907):
        for split in (1, 2, 22, 85, 170):
            if split > n_tiles:
                continue
            stride = -(-n_tiles // split)
            seen = []
            for s in range(split):
                first = s * stride
                seen += list(range(first, first + max(0, min(stride, n_tiles - first))))
            assert seen == list(range(n_tiles)), (n_tiles, split)


def test_the_torch_reference_does_not_depend_on_how_rows_are_tiled():
    g = torch.Generator().manual_seed(11)
    q, k = torch.randn(48, 8, 16, generator=g), torch.randn(200, 1, 16, generator=g)
    starts, ends = torch.zeros(48, dtype=torch.int32), torch.full((48,), 200, dtype=torch.int32)
    whole = mqa.torch_qsa_mqa_prefill(q, k, starts, ends)
    tiled = torch.cat([mqa.torch_qsa_mqa_prefill(q[a: a + 16], k, starts[a: a + 16], ends[a: a + 16]) for a in range(0, 48, 16)])
    assert torch.allclose(whole, tiled, atol=1e-5, rtol=0)   # (the device kernels are bit-identical: the bench's same=True)
