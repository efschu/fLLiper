# SPDX-License-Identifier: Apache-2.0
"""formhp-idxsync-1104 (``FLLIPER_QSA_INDEXER_ROPE_NOSYNC``; D2a-1 Nebenbefund of forward-paketplan-v8-1104), CPU tests.

``project_qk`` / ``apply_rope`` skip ``positions.max().item()`` (one device sync per QSA layer and eager pass) only for a lazy RoPE
reserve -- filled per batch by ``ModelRunner._ensure_rope_cache_for_batch`` from host numbers, the guarantee the main attention of the
same layer reads the same rows with. A non-lazy cache keeps the read (it may still have to grow); a capture never reads (as before).
Mutant (danger direction: unfilled cos/sin rows -> wrong q -> wrong selection): a nosync for a non-lazy cache must be caught.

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


# ---------------------------------------------------------------------------------------------------------- RoPE sync (D2a-1)

class _Rope:
    rotary_dim = 8
    is_neox_style = True

    def __init__(self, lazy: bool):
        self._lazy_cos_sin = object() if lazy else None
        self.calls = []

    def _ensure_cos_sin_cache_length(self, n):
        self.calls.append(n)


def test_switch_default_on():
    assert ie.rope_nosync_on()


@pytest.mark.parametrize("lazy,switch,capture,expect_read", [
    (True, "1", False, False),     # lazy reserve, switch on: the runner owns the fill -> no sync
    (True, "0", False, True),      # switch off: the old read
    (False, "1", False, True),     # non-lazy cache: the read stays (it may have to grow)
    (True, "1", True, False),      # capture: never (as before)
    (False, "0", True, False),
])
def test_rope_fill_device_read_only_where_needed(monkeypatch, lazy, switch, capture, expect_read):
    monkeypatch.setenv("FLLIPER_QSA_INDEXER_ROPE_NOSYNC", switch)
    monkeypatch.setattr(qi, "get_is_capture_mode", lambda: capture)
    ix = object.__new__(qi.QSAIndexer)
    ix.rotary_emb = _Rope(lazy)
    assert ix._rope_fill_needs_device_max() is expect_read


def test_mutant_nosync_for_a_non_lazy_cache_is_caught(monkeypatch):
    """Mutant: dropping the read for every cache would skip a needed growth of a non-lazy cache (positions past its rows -> garbage
    cos/sin -> wrong q -> wrong selection). The gate must keep it."""
    monkeypatch.setattr(qi, "get_is_capture_mode", lambda: False)
    ix = object.__new__(qi.QSAIndexer)
    ix.rotary_emb = _Rope(lazy=False)
    assert ix._rope_fill_needs_device_max()
    src = inspect.getsource(qi.QSAIndexer._rope_fill_needs_device_max)
    assert '"_lazy_cos_sin", None) is not None' in src


def test_both_rope_sites_use_the_gate():
    for fn in (qi.QSAIndexer.project_qk, qi.QSAIndexer.apply_rope):
        src = inspect.getsource(fn)
        assert "self._rope_fill_needs_device_max()" in src
        assert "get_is_capture_mode() and hasattr" not in src


def test_apply_rope_reads_no_device_max_for_a_lazy_cache(monkeypatch):
    """apply_rope end-to-end up to the gate: a lazy cache -> positions.max() is never called."""
    monkeypatch.setattr(qi, "get_is_capture_mode", lambda: False)
    ix = object.__new__(qi.QSAIndexer)
    ix.rotary_emb = _Rope(lazy=True)
    pos = torch.arange(4)
    called = {"n": 0}
    orig = torch.Tensor.max

    def counting_max(self, *a, **k):
        called["n"] += 1
        return orig(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "max", counting_max)
    with pytest.raises(Exception):
        # stops after the gate at get_cos_sin_with_position (the stub has no tables) -- the point is the read count before it
        ix.apply_rope(pos, torch.zeros(4, 2, 8))
    assert called["n"] == 0 and ix.rotary_emb.calls == []


def test_feature_effect_counts_skipped_and_paid_reads(monkeypatch):
    monkeypatch.setattr(qi, "get_is_capture_mode", lambda: False)
    ix = object.__new__(qi.QSAIndexer)
    ix.rotary_emb = _Rope(lazy=True)
    for _ in range(12):
        ix._rope_fill_needs_device_max()
    line = fe.line_for(fe._FEATURES[ie.NAME_ROPE], 60.0)
    assert "name=qsa-idx-ropesync" in line and "verdict=OK" in line and "reads=0 skipped=12" in line
    ix.rotary_emb = _Rope(lazy=False)
    ix._rope_fill_needs_device_max()
    line = fe.line_for(fe._FEATURES[ie.NAME_ROPE], 60.0)
    assert "verdict=IMPL_GAP" in line and "reads=1 skipped=12" in line


def test_capture_is_not_counted(monkeypatch):
    monkeypatch.setattr(qi, "get_is_capture_mode", lambda: True)
    ix = object.__new__(qi.QSAIndexer)
    ix.rotary_emb = _Rope(lazy=True)
    ix._rope_fill_needs_device_max()
    assert ie.NAME_ROPE not in fe._FEATURES
