# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-stagectx-1124 (95): a PF2b stage pass carves its QSA prefill logits from ONE block size for the whole episode.

Z1C14 / Z1C15 (23.11.): a stage card died in its third / fourth pass with "Tried to allocate 100 / 128 MiB ... 47 / 29 MiB is free", both in
qsa/mqa.py tilelang_qsa_mqa_prefill -> _logits_buffer. On the stage thread the kept pass pool is out (stage_exempt), so the buffer was EXACT -- and it
grows with the context block by block: every block stranded its predecessor's segment in the stage pool. CPU only."""
from __future__ import annotations

import torch

from flliper.srt import formhp_pfpool as PP
from flliper.srt.layers.attention.qsa import qsa_indexer as QI

MIB = 1 << 20


def test_off_the_stage_thread_nothing_changes(monkeypatch):
    monkeypatch.delenv(PP.STAGE_CTX_ENV, raising=False)
    assert not PP.stage_exempt_on() and PP.stage_ctx_bytes() == 0
    assert QI._qsa_prefill_logits_budget() == 128 * MIB                      # (454) no card in this process: prefill_tiling.NO_CARD_BYTES
    assert QI._qsa_prefill_row_chunk_size(2048, 18016, 8) == 1856           # 128 MiB // (18016 keys x 4 B) = 1862 rows -> whole 16-row blocks
    t = PP.context_buffer((256, 1024), torch.float32, torch.device("cpu"), 0.0)
    assert t.shape == (256, 1024) and t.untyped_storage().nbytes() == 256 * 1024 * 4    # exact, as before


def test_a_stage_pass_tiles_to_the_stages_workspace_and_carves_every_buffer_from_one_block_size(monkeypatch):
    monkeypatch.delenv(PP.STAGE_CTX_ENV, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_SIZE_CLASS", "1")
    # (454) the default is the card's share (qsa/prefill_tiling): a 3080 (20 GiB) -> 64 MiB, the figure this test was written for
    from flliper.srt.layers.attention.qsa import prefill_tiling as PT

    monkeypatch.setattr(PT, "card_facts", lambda device=None: (68, 20480 * MIB))
    monkeypatch.delenv(PT.LOGITS_ENV, raising=False)
    with PP.stage_exempt():
        assert PP.stage_ctx_bytes() == 64 * MIB and QI._qsa_prefill_logits_budget() == 64 * MIB
        assert QI._qsa_prefill_row_chunk_size(2048, 18016, 8) == 928        # 72 064 tokens of context: 3 tiles a block instead of 2
        assert QI._qsa_prefill_row_chunk_size(2048, 512, 8) == 2048         # a short context: the whole block, one tile
        sizes = set()
        for keys in (512, 4096, 8192):                                      # the context grows block by block: 4 / 32 / 64 MiB of logits
            rows = QI._qsa_prefill_row_chunk_size(2048, keys, 8)
            t = PP.context_buffer((rows, keys), torch.float32, torch.device("cpu"), 0.0)
            assert t.shape == (rows, keys) and t.is_contiguous() and float(t.abs().sum()) == 0.0
            assert rows * keys * 4 <= 64 * MIB
            sizes.add(int(t.untyped_storage().nbytes()))
            del t
        assert sizes == {64 * MIB}                                          # ONE block size: torch re-uses the freed block call after call
        big = PP.context_buffer((8, 3 * 8 * MIB), torch.float32, torch.device("cpu"), None)   # 96 MiB > the workspace: not this path's buffer
        assert big.untyped_storage().nbytes() == 8 * 3 * 8 * MIB * 4
        del big
        monkeypatch.setenv(PP.STAGE_CTX_ENV, "32")
        assert QI._qsa_prefill_row_chunk_size(2048, 18016, 8) == 464
        t = PP.context_buffer((16, 1024), torch.float32, torch.device("cpu"), None)
        assert t.untyped_storage().nbytes() == 32 * MIB
        monkeypatch.setenv(PP.STAGE_CTX_ENV, "0")                           # off: the indexer's own budget ((454): the card's share), exact buffers
        assert PP.stage_ctx_bytes() == 0 and QI._qsa_prefill_row_chunk_size(2048, 18016, 8) == 928
        t = PP.context_buffer((16, 1024), torch.float32, torch.device("cpu"), None)
        assert t.untyped_storage().nbytes() == 16 * 1024 * 4
    assert PP.stage_ctx_bytes() == 0                                        # the scope ended: the thread is no stage thread any more


def test_the_rows_selected_do_not_depend_on_the_tiling():
    # top-k is per row: the same rows through 1 tile or 3 give the same selection (the kernel's own contract, stated here for the stage's smaller tiles)
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(48, 300, generator=g)
    whole = logits.topk(8, dim=1).indices
    tiled = torch.cat([logits[a: a + 16].topk(8, dim=1).indices for a in range(0, 48, 16)])
    assert torch.equal(whole, tiled)
