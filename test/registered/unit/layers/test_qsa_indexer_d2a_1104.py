# SPDX-License-Identifier: Apache-2.0
"""formhp-mqafill-1104 (H4, ``FLLIPER_QSA_INDEXER_NOFILL``; D2a-1 of forward-paketplan-v8-1104, decode-langkontext-1104 §3/§5), CPU tests,
plus the FEATURE-EFFECT ``qsa-indexer`` line.

The decode selection's logits skip the -inf pre-fill. The bit-identity argument has two halves: (a) every reader of the buffer is
bounded by the row's length -- the SAME tensor the kernel takes as context_lens -- pinned here through the real
``QSAIndexer.select_decode_tokens`` with a kernel double that writes [0, len) exactly like the TileLang kernel and POISONS the tail
(+inf / NaN / 3e38: the values that would win a top-k if anything read them); (b) the kernel writes every position below that length
-- the grid model in test_qsa_indexer_split_1104.py and the GPU half test/registered/kernel/qsa/test_qsa_indexer_d2a_gpu_1104.py
(poisoned allocator, graph replay).

Danger direction (plan v8: "falsche Top-k-Auswahl, also Fehltoken"): mutants -- a reader that reads past the length, a top-k length
that is not the kernel's length -- must turn the checks red.

CPU only (CUDA_VISIBLE_DEVICES=), plain pytest, never -n.
"""

from __future__ import annotations

import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt.layers.attention.qsa import indexer_effect as ie  # noqa: E402
from flliper.srt.layers.attention.qsa import mqa  # noqa: E402
from flliper.srt.layers.attention.qsa import qsa_indexer as qi  # noqa: E402
from flliper.srt.layers.attention.qsa.kernel import qsa_fast_topk  # noqa: E402

POISONS = (float("inf"), float("nan"), 3.0e38)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("FLLIPER_QSA_INDEXER_NOFILL", "FLLIPER_QSA_INDEXER_ROPE_NOSYNC", "FLLIPER_QSA_INDEXER_SPLIT", "FLLIPER_QSA_TOPK_SORTED",
              "FLLIPER_ATTN_SAME_KERNEL"):
        monkeypatch.delenv(k, raising=False)
    ie.reset_for_tests()
    fe.reset_for_tests()
    yield
    ie.reset_for_tests()
    fe.reset_for_tests()


# ----------------------------------------------------------------------------------------------------------------------------- H4

def test_logits_buffer_none_is_unfilled_and_fills_unchanged():
    t = mqa._logits_buffer(3, 17, torch.device("cpu"), None)
    assert t.shape == (3, 17) and t.dtype == torch.float32
    assert torch.equal(mqa._logits_buffer(2, 5, "cpu", 0.0), torch.zeros(2, 5))
    assert torch.isneginf(mqa._logits_buffer(2, 5, "cpu", -float("inf"))).all()


def test_switch_defaults_on_and_off_restores_the_fill(monkeypatch):
    assert ie.nofill_on()
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_NOFILL", "0")
    assert not ie.nofill_on()


def test_public_decode_contract_unchanged():
    """The default of the public entry stays the -inf tail (test_qsa.py:test_qsa_decode_mqa_reads_paged_cache pins it on GPU)."""
    assert inspect.signature(mqa.tilelang_qsa_mqa_decode).parameters["fill_tail"].default is True
    assert inspect.signature(mqa.qsa_mqa_decode).parameters["fill_tail"].default is True


def _indexer(block_topk: int = 4, ratio: int = 4) -> qi.QSAIndexer:
    ix = object.__new__(qi.QSAIndexer)
    ix.block_topk = block_topk
    ix.compress_ratio = ratio
    ix.token_topk = block_topk * ratio
    return ix


def _kernel_double(poison: float, calls: list):
    """What the TileLang decode kernel leaves in the buffer: the reference scores at [0, context_len), and -- without the fill --
    whatever the (graph) pool held past it: here the poison."""

    def fake(q, k_cache, page_table, context_lens, max_model_len, score_scale=None, fill_tail=True):
        calls.append(fill_tail)
        ref = mqa.torch_qsa_mqa_decode(q, k_cache, page_table, context_lens, max_model_len, score_scale)
        if fill_tail:
            return ref
        out = torch.full_like(ref, poison)
        for b, n in enumerate(context_lens.tolist()):
            out[b, :n] = ref[b, :n]
        return out

    return fake


def _decode_case(seed: int = 3):
    g = torch.Generator().manual_seed(seed)
    rows, heads, dim, ps, max_pages = 5, 8, 32, 16, 6
    q = torch.randn(rows, heads, dim, generator=g).to(torch.bfloat16)
    cache = torch.randn(12, ps, 1, dim, generator=g).to(torch.bfloat16)
    table = torch.randint(0, 12, (rows, max_pages), generator=g, dtype=torch.int32)
    # lengths: 0, below top-k, == top-k, inside, the whole table
    lens = torch.tensor([0, 3, 4, 37, max_pages * ps], dtype=torch.int32)
    qpos = lens * 4 + 3
    seq = qpos + 1
    return q, cache, table, lens, max_pages * ps, qpos, seq


@pytest.mark.parametrize("poison", POISONS)
def test_select_decode_tokens_bit_identical_with_a_poisoned_tail(monkeypatch, poison):
    q, cache, table, lens, mml, qpos, seq = _decode_case()
    calls: list = []
    monkeypatch.setattr(qi, "qsa_mqa_decode", _kernel_double(poison, calls))
    ix = _indexer()
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_NOFILL", "0")
    filled = ix.select_decode_tokens(q, cache, table, lens, mml, qpos, seq)
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_NOFILL", "1")
    lean = ix.select_decode_tokens(q, cache, table, lens, mml, qpos, seq)
    assert calls == [True, False]
    assert torch.equal(filled, lean)


def test_mutant_reader_past_the_length_turns_red(monkeypatch):
    """Mutant (danger direction): a top-k that reads the WHOLE row (length = max_model_len instead of the kernel's lengths) picks the
    poisoned tail -- the selection changes. Proves the test above can see a Fehltoken path."""
    q, cache, table, lens, mml, qpos, seq = _decode_case()
    calls: list = []
    monkeypatch.setattr(qi, "qsa_mqa_decode", _kernel_double(float("inf"), calls))
    real = qi.qsa_fast_topk

    def reads_whole_row(logits, row_starts, row_ends, topk):
        return real(logits, row_starts, torch.full_like(row_ends, logits.shape[1]), topk)

    ix = _indexer()
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_NOFILL", "0")
    monkeypatch.setattr(qi, "qsa_fast_topk", reads_whole_row)
    filled = ix.select_decode_tokens(q, cache, table, lens, mml, qpos, seq)
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_NOFILL", "1")
    lean = ix.select_decode_tokens(q, cache, table, lens, mml, qpos, seq)
    assert not torch.equal(filled, lean)


def test_mutant_topk_length_not_the_kernel_length_turns_red():
    """Mutant: the top-k is bounded by a LONGER length than the one the kernel wrote (e.g. a second lengths tensor that drifted by one
    group) -> it reads unwritten bytes."""
    logits = torch.randn(1, 64)
    written = 20
    poisoned = logits.clone()
    poisoned[:, written:] = float("inf")
    starts = torch.zeros(1, dtype=torch.int32)
    good = qsa_fast_topk(poisoned, starts, torch.tensor([written]), topk=8)
    ref = qsa_fast_topk(logits, starts, torch.tensor([written]), topk=8)
    assert torch.equal(good, ref)
    bad = qsa_fast_topk(poisoned, starts, torch.tensor([written + 4]), topk=8)
    assert not torch.equal(bad, qsa_fast_topk(logits, starts, torch.tensor([written + 4]), topk=8))


def test_select_decode_tokens_bounds_the_reader_by_the_kernel_lengths():
    """Source pin: both top-k branches take ``compressed_lengths`` (the kernel's context_lens) and nothing else as the bound."""
    src = inspect.getsource(qi.QSAIndexer.select_decode_tokens)
    kernel_call = src.split("qsa_mqa_decode(")[1].split(")")[0]
    assert "compressed_lengths" in kernel_call and "fill_tail=not _indexer_effect.nofill_on()" in src
    jit_call = src.split("fast_topk(\n")[1].split("\n            )")[0]
    assert "compressed_lengths.to(torch.int32)" in jit_call and "row_starts=None" in jit_call
    ref_call = src.split("qsa_fast_topk(\n")[1].split("\n            )")[0]
    assert "row_starts, compressed_lengths" in ref_call


# ------------------------------------------------------------------------------------------------------------- FEATURE-EFFECT

def test_feature_effect_line_from_the_fine_medians(monkeypatch):
    ie.note_launch(48, 262144, False, 48 * 15, 15)
    ie.observe_fine({"attn_block.qkv": 84.0, "attn_block.indexer_join": 18.0, "gdn_block.core": 26.0})
    f = fe._FEATURES[ie.NAME]
    line = fe.line_for(f, 60.0)
    assert "FEATURE-EFFECT name=qsa-indexer" in line and "verdict=OK" in line
    assert "qkv_p50=84.0" in line and "join_p50=18.0" in line and "nofill=1" in line
    assert "graphs=r48:fill_skip_mib=48.0/ctas=720/split=15" in line
    fe.reset_for_tests()
    ie.reset_for_tests()
    ie.observe_fine({"attn_block.qkv": 267.0, "attn_block.indexer_join": 40.0})
    assert "verdict=IMPL_GAP" in fe.line_for(fe._FEATURES[ie.NAME], 60.0)


def test_feature_effect_ignores_windows_without_the_side_stream_indexer():
    ie.observe_fine({"attn_block.qkv": 84.0, "attn_block.indexer": 30.0})   # eager indexer (no overlap): no join mark
    assert ie.NAME not in fe._FEATURES
