# SPDX-License-Identifier: Apache-2.0
"""formhp-cxxwriteguard-1102: a buffer the recorded CXXLOOP tail WRITES (or reads) that is re-allocated after the recording makes the recording
stale -- it is re-recorded, named, never launched against the freed address (CPU, no GPU).

formb230ai (6237a6311, boot_..._1102_205149.D.log): GPU MMU fault at 20:57:4x in _fused_norm_rope_kernel_stacked writing k_out (grid 24x8x5 = the
bs3 draft-KV append of the recorded tail). k_out = the fused KV helper's persistent workspace; _ensure_workspace doubles it when a prefill's
draft append brings more rows (the boot's largest prefill: 790 rows before the recordings, 923 after them).
"""

from __future__ import annotations

import logging
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.kernels.ops.speculative.fused_kv_materialize import FusedKVMaterializeHelper
from flliper.srt.speculative import formhp_cxx_tail as ct
from flliper.srt.speculative import formhp_round_record as rr

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _helper(tile=8192):
    h = types.SimpleNamespace(_workspace_capacity=0, _workspace_dtype=None, _proj_workspace=None, _k_workspace=None, _v_workspace=None,
                              n_layers=5, layer_out_dim=16, num_kv_heads=8, head_dim=2, device=torch.device("cpu"))
    h.tile_rows = lambda dtype: tile
    return h


def _ensure(h, rows):
    FusedKVMaterializeHelper._ensure_workspace(h, rows, torch.bfloat16)


def _tail(w):
    import test_formhp_recpool_1102 as base

    tail = object.__new__(ct.CxxTail)
    tail.w = w
    tail._named = set()
    tail._ctx_hidden_attr = lambda: "hidden_states"
    return tail, types.SimpleNamespace(logits_output=base._LOGITS, on_publish=None)


@pytest.fixture(autouse=True)
def _gen(monkeypatch):
    monkeypatch.setitem(rr._REALLOC, "gen", 0)
    monkeypatch.setitem(rr._REALLOC, "named", {})
    monkeypatch.setattr(rr._TLS, "rec", None, raising=False)


def test_the_boot_sequence_regrows_the_workspace_at_923_rows():
    """The doubling rule on the boot's rows: 592 -> capacity 922; 790 fits; 923 re-allocates (the prefill)."""
    h = _helper()
    for rows in (226, 461, 592):
        _ensure(h, rows)
    assert h._workspace_capacity == 922
    p = h._k_workspace.data_ptr()
    _ensure(h, 790)
    assert h._k_workspace.data_ptr() == p                       # fits: no move
    g0 = rr.realloc_generation()
    _ensure(h, 923)
    assert h._workspace_capacity == 1844 and h._k_workspace.data_ptr() != p and rr.realloc_generation() == g0 + 1


def test_a_workspace_regrow_after_the_recording_makes_the_key_record_again_named(caplog):
    """Red before formhp-cxxwriteguard-1102: the fingerprint held neither the helper's workspaces nor a re-allocation generation -- the armed
    key kept launching its program against the freed k_out (the MMU fault)."""
    import test_formhp_recpool_1102 as base

    h = _helper()
    for rows in (226, 461, 592):                                  # the boot's prefills before the recordings: capacity 922
        _ensure(h, rows)
    w = base._worker(_fused_kv_helper=h)
    tail, c = _tail(w)
    e = ct.Entry(key=(3, True, 256, False, None), state="armed")
    e.fingerprint = tail._fingerprint(c)
    _ensure(h, 790)
    assert tail._fingerprint(c) == e.fingerprint                # no move, the recording stands
    _ensure(h, 923)                                              # the prefill after the recording
    with caplog.at_level(logging.WARNING):
        why = tail._gates(e, c)
    assert why == "fingerprint" and e.state == "warm" and e.seen == 0
    assert "REARM" in caplog.text and "fused_kv_helper._k_workspace" in caplog.text and "realloc_generation" in caplog.text


def test_a_regrow_inside_a_recording_is_refused():
    h = _helper()
    _ensure(h, 24)
    rr._TLS.rec = object()                                        # a recording is running on this thread
    try:
        _ensure(h, 24)                                            # fits: nothing happens
        with pytest.raises(rr.RecordDeferred, match="fused_kv.workspace re-allocation"):   # v2 (review 75 item 3): the round, not the key
            _ensure(h, 4096)
    finally:
        rr._TLS.rec = None


def test_note_realloc_counts_only_real_moves_and_names_them(caplog):
    with caplog.at_level(logging.WARNING):
        assert rr.note_realloc("x", 0, 0x1000) == 0               # first allocation: nothing baked it yet
        assert rr.note_realloc("x", 0x1000, 0x1000) == 0          # same address
        assert rr.note_realloc("x", 0x1000, 0x2000) == 1
    assert "FORMHP-CXXLOOP REALLOC x 0x1000 -> 0x2000" in caplog.text


def test_a_grown_rope_cache_moves_the_generation_and_a_lazy_reserve_does_not():
    class _Rot:
        def __init__(self, lazy):
            self.cos_sin_cache = torch.zeros(16, 4)
            self.lazy = lazy

        def _ensure_cos_sin_cache_length(self, n):
            if self.lazy:
                self.cos_sin_cache[: n + 1] = 1.0                # filled in place: same tensor
            else:
                self.cos_sin_cache = torch.zeros(2 * (n + 1), 4)  # re-allocated

    for lazy, moves in ((False, 1), (True, 0)):
        rr._REALLOC["gen"] = 0
        h = types.SimpleNamespace(_reserved_rope_cache_len=8, rotary_emb=_Rot(lazy), device=torch.device("cpu"))
        if lazy:
            h.rotary_emb._lazy_cos_sin = types.SimpleNamespace(filled=16)
        FusedKVMaterializeHelper._ensure_rope_cache(h, 12)
        assert rr.realloc_generation() == moves, lazy


def test_every_fingerprint_entry_is_named():
    import test_formhp_recpool_1102 as base

    tail, c = _tail(base._worker(_fused_kv_helper=_helper()))
    fp = tail._fingerprint(c)
    assert len(tail._fp_names) == len(fp) and "?" not in tail._fp_names
