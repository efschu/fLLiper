# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-stagerope-1201 (434): the QSA indexer of a PF2b stage layer does not grow the stage's own RoPE cache by the pass's device maximum.
Measured Z1E60 / Z1E61 (524k tokens): once per episode and 3080 "VRAMLEDGER OOM ... tried 642 MiB" = 2 629 632 rows x 256 B, the whole staged table."""

from __future__ import annotations

import types

import pytest

from flliper.srt import formhp_pf2b_stagesvc as SV
from flliper.srt.layers.attention.qsa import qsa_indexer as QI


class Rope:
    def __init__(self):
        self.asked = []

    def _ensure_cos_sin_cache_length(self, n):
        self.asked.append(int(n))


def _idx(rope):
    return types.SimpleNamespace(rotary_emb=rope)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(QI.STAGE_ROPE_NOGROW_ENV, raising=False)
    monkeypatch.setattr(QI, "get_is_capture_mode", lambda: False)


def test_the_whole_staged_table_is_what_the_refused_request_asked_for():
    rows = (262144 * (1 + 2 + 3 + 4) + 8192)
    assert rows == 2629632 and round(rows * 256 / (1 << 20)) == 642


def test_the_stage_fill_marks_the_rope_and_the_indexer_then_reads_no_device_max():
    rope = Rope()
    lm = types.SimpleNamespace(layers={35: types.SimpleNamespace(rotary_emb=rope), 39: types.SimpleNamespace(rotary_emb=rope), 36: types.SimpleNamespace()})
    assert SV._ensure_stage_rope(lm, [35, 39], 785856) == 2
    assert rope.asked == [785856, 785856] and rope._formhp_stage_filled == 785856
    assert QI.QSAIndexer._rope_fill_needs_device_max(_idx(rope)) is False


def test_a_rope_no_stage_filled_keeps_the_read_and_the_switch_gives_the_old_read_back(monkeypatch):
    plain = Rope()
    assert QI.QSAIndexer._rope_fill_needs_device_max(_idx(plain)) is True      # a non-lazy cache outside a stage episode: unchanged
    staged = Rope()
    staged._formhp_stage_filled = 1000
    monkeypatch.setenv(QI.STAGE_ROPE_NOGROW_ENV, "0")
    assert QI.QSAIndexer._rope_fill_needs_device_max(_idx(staged)) is True
    monkeypatch.delenv(QI.STAGE_ROPE_NOGROW_ENV)
    assert QI.QSAIndexer._rope_fill_needs_device_max(_idx(staged)) is False


def test_a_capture_never_reads_and_an_object_without_a_cache_never_reads(monkeypatch):
    monkeypatch.setattr(QI, "get_is_capture_mode", lambda: True)
    assert QI.QSAIndexer._rope_fill_needs_device_max(_idx(Rope())) is False
    monkeypatch.setattr(QI, "get_is_capture_mode", lambda: False)
    assert QI.QSAIndexer._rope_fill_needs_device_max(_idx(object())) is False


def test_436_the_finite_probe_judges_the_swapped_weights_not_the_rope_table_and_not_the_expert_rows():
    """Z1E63: 'OOM-STACK tried 642 MiB thread=pf2b-stage: formhp_pf2b_meta.py:493 finite < ... _finite_begin < _block' -- the probe read the
    whole 640 MiB lazy RoPE reservation (a table the dense swap never brings)."""
    import inspect

    assert SV.finite_probe_skips("attn.rotary_emb.cos_sin_cache") and SV.finite_probe_skips("indexer.rotary_emb.cos_sin_cache")
    assert SV.finite_probe_skips("mlp.experts.w13") and SV.finite_probe_skips("experts.w2")
    assert not SV.finite_probe_skips("attn.q_proj.weight") and not SV.finite_probe_skips("mlp.router.weight") and not SV.finite_probe_skips("norm.weight")
    src = inspect.getsource(SV)
    i = src.find("def _finite_begin")
    assert 0 <= i < src.find("if finite_probe_skips(n):", i) < src.find('out["weights"] = MT.bad_tensors(named)', i)
