# SPDX-License-Identifier: Apache-2.0
"""formhp-yarnstages-1101 (fixes 2-6 + review): per-module lazy bounds, host-side read rule, ONE module-fixed lookahead,
retract notes without the D-park. CPU only.

Pinned:
  * ``ensure_capacity_for_position(needed, staged_extra)`` lifts ONLY the staged module (the one carrying ``stage_offsets``)
    by the staged offset; a normal lazy module (the draft's RoPE) keeps the unshifted bound -- a stage-3 growth must not push
    it past its reserved rows into relinquish; ``verify_positions_are_filled`` applies the same split;
  * the model runner hook reads the device max ONLY for multimodal batches (review item 3): staged and plain text batches are
    bounded on the host by seq_lens + stash;
  * ``spec_lookahead()`` is derived once and kept on the module (review item 5): blocks and crossings price against the SAME figure;
  * ``crossing_indices`` fires a draft-window early (``n + lookahead >= stage * original``), the birth stage is priced with the
    lookahead, a re-enqueue keeps ONE ``|rope`` suffix, and the top cache block widens by the lookahead;
  * the scheduler notes crossing retracts with ``_969ad_note_retract`` but NOT with the D-park note (review item 2: the crossing
    keeps its span, a PRESSURE park would gate the re-prefill behind "no older request live").
"""

from __future__ import annotations

import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lazy
from flliper.srt.layers.rotary_embedding import yarn_staged as ys
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _fresh_lookahead():
    # the lookahead is fixed on the module at its first call (review item 5); every test here prices its own env value
    ys._LA_CACHE["v"] = None
    yield
    ys._LA_CACHE["v"] = None


class _Mod:
    """Records the bounds its ``_ensure_cos_sin_cache_length`` receives (weak-referenceable -- SimpleNamespace is NOT
    weak-referenceable on this interpreter and the registry is a WeakSet)."""

    def __init__(self, staged: bool) -> None:
        self.calls: list = []
        if staged:
            self.stage_offsets = [0, 0, 100, 300]

    def _ensure_cos_sin_cache_length(self, n: int) -> None:
        self.calls.append(int(n))


class _Fill:
    def __init__(self, filled: int) -> None:
        self.filled = filled
        self.capacity = filled + 100


class _VMod:
    def __init__(self, filled: int, staged: bool) -> None:
        self._lazy_cos_sin = _Fill(filled)
        if staged:
            self.stage_offsets = [0, 0, 100, 300]


class _Req:
    def __init__(self, n: int) -> None:
        self.rope_stage = 1
        self.origin_input_ids = list(range(n))
        self.output_ids: list = []

    def finished(self) -> bool:
        return False


# --------------------------------------------------------------------------------------------------------------
def test_per_module_bound_staged_vs_plain(monkeypatch):
    # the 16:45 shape: one shared shifted bound inflated the DRAFT's RoPE past its reserved rows;
    # with the split, staged sees seq+OFF and the plain draft module sees exactly seq
    monkeypatch.setattr(lazy, "_MIN_FILLED", 0)
    staged, plain = _Mod(True), _Mod(False)
    lazy._LAZY_MODULES.update([staged, plain])
    lazy.ensure_capacity_for_position(300, staged_extra=262)
    assert staged.calls == [562]
    assert plain.calls == [300]
    # without a staged offset both modules take the plain bound
    lazy.ensure_capacity_for_position(300)
    assert staged.calls == [562, 300] and plain.calls == [300, 300]


def test_verify_applies_the_same_split():
    plain = _VMod(400, False)      # unshifted bound 300 stays inside its fill
    staged = _VMod(563, True)      # shifted bound 300+262 = 562 stays inside its fill
    lazy._LAZY_MODULES.update([plain, staged])
    lazy.verify_positions_are_filled(300, 262, where="unit")
    # the staged read really needs the lifted bound: the same state raises for it, not for plain
    tight = _VMod(562, True)
    lazy._LAZY_MODULES.update([tight])
    with pytest.raises(AssertionError):
        lazy.verify_positions_are_filled(300, 262, where="unit")


def test_device_read_only_for_multimodal_batches(monkeypatch):
    # review item 3: every text batch (staged or stage-1) must be bounded on the host; the device max belongs to mm only
    from flliper.srt.model_executor.forward_batch_info import ForwardMode
    from flliper.srt.model_executor.model_runner import ModelRunner

    seen: list = []
    monkeypatch.setattr(lazy, "any_installed", lambda: True)
    monkeypatch.setattr(lazy, "ensure_capacity_for_position", lambda n, e=0: seen.append((n, e)))
    self_stub = types.SimpleNamespace(_rope_lazy_batch_margin=16)

    # staged text batch: seq 40, OFF stash 262 -> host bound, NO dependence on the device tensor
    fb = types.SimpleNamespace(
        forward_mode=ForwardMode.DECODE,  # the hook reads it since formhp-cxxselftest-1108 (rope_bad_pos_prefill_pass); a decode batch takes no flag read
        seq_lens_cpu=torch.tensor([40]),
        mrope_positions=torch.tensor([400]),
        multimodal_inputs=[None],
        _rope_staged_extra=262,
    )
    ModelRunner._ensure_rope_cache_for_batch(self_stub, fb)
    assert seen == [(56, 262)]

    # mm batch: the device max (400) pays and carries OFF inside -> the extra is not stacked on top
    seen.clear()
    fb = types.SimpleNamespace(
        forward_mode=ForwardMode.DECODE,  # the hook reads it since formhp-cxxselftest-1108 (rope_bad_pos_prefill_pass); a decode batch takes no flag read
        seq_lens_cpu=torch.tensor([40]),
        mrope_positions=torch.tensor([400]),
        multimodal_inputs=[object()],
        _rope_staged_extra=262,
    )
    ModelRunner._ensure_rope_cache_for_batch(self_stub, fb)
    assert seen == [(416, 0)]


def test_lookahead_is_fixed_once_at_the_module(monkeypatch):
    # review item 5: derived once; a later env change must not move the figure the cache was built with
    monkeypatch.setenv("FLLIPER_FORMHP_YARN_LOOKAHEAD", "10")
    assert ys.spec_lookahead() == 10
    monkeypatch.setenv("FLLIPER_FORMHP_YARN_LOOKAHEAD", "24")
    assert ys.spec_lookahead() == 10      # the SAME figure the rows were built with
    ys._LA_CACHE["v"] = None
    assert ys.spec_lookahead() == 24      # a fresh derivation (a new process would do this at construction)


@pytest.fixture()
def _geo(monkeypatch):
    monkeypatch.setitem(ys._ACTIVE, "original", 100)
    monkeypatch.setitem(ys._ACTIVE, "stages", 3)
    return ys._ACTIVE


def test_crossing_fires_one_lookahead_early(_geo, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_YARN_LOOKAHEAD", "10")
    ys._LA_CACHE["v"] = None
    at = lambda n: ys.crossing_indices([_Req(n)])
    assert at(89) == []      # 89 + 10 <  100
    assert at(90) == [0]     # 90 + 10 >= 100
    monkeypatch.setenv("FLLIPER_FORMHP_YARN_LOOKAHEAD", "0")
    ys._LA_CACHE["v"] = None
    assert ys.spec_lookahead() == 0
    assert at(99) == [] and at(100) == [0]


def test_birth_stage_priced_with_lookahead(_geo, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_YARN_LOOKAHEAD", "10")
    ys._LA_CACHE["v"] = None
    req = types.SimpleNamespace(extra_key=None)
    ys.init_request_stage(req, 95)          # 95 + 10 crosses 100 -> born at stage 2
    assert req.rope_stage == 2
    monkeypatch.setenv("FLLIPER_FORMHP_YARN_LOOKAHEAD", "0")
    ys._LA_CACHE["v"] = None
    req = types.SimpleNamespace(extra_key=None)
    ys.init_request_stage(req, 95)          # without the lookahead stage 1 stands
    assert req.rope_stage == 1


def test_reenqueue_single_rope_suffix_and_offsets(_geo):
    req = types.SimpleNamespace(extra_key="base")
    ys.set_request_stage(req, 2)
    assert req.extra_key == "base|rope2" and req.rope_stage == 2
    ys.set_request_stage(req, 3)            # re-enqueued and crossing again: ONE suffix
    assert req.extra_key == "base|rope3" and req.rope_stage == 3
    assert ys.offsets_for([2], 100, 3) == [100]
    assert ys.request_offsets([1, 2]) == [0, 100]


def test_top_block_widens_by_lookahead(_geo, monkeypatch):
    from flliper.srt.layers.rotary_embedding import base as rope_base
    from flliper.srt.layers.rotary_embedding import mrope as mrope_mod

    class _Args:
        def __getattr__(self, name: str):
            return None

    # unit context: no server boot behind a CPU test, the rotary base only reads these flags
    monkeypatch.setattr(rope_base, "get_server_args", lambda: _Args())
    monkeypatch.setattr(mrope_mod, "get_server_args", lambda: _Args())
    monkeypatch.setenv("FLLIPER_FORMHP_YARN_LOOKAHEAD", "10")
    ys._LA_CACHE["v"] = None
    emb = ys.StagedYaRNMRotaryEmbedding(
        head_size=4, rotary_dim=4, max_position_embeddings=100, base=10000,
        is_neox_style=True, scaling_factor=3, dtype=torch.float32,
    )
    rows = emb._cos_sin_cache_rows()
    assert rows == 300 + 300 + 10          # OFF[3] + width(3) + lookahead
    built = emb._build_cos_sin_rows(0, rows)
    assert built.shape[0] == rows          # every row of the widened top block really builds


def test_crossing_retract_notes_without_the_park_note():
    # review item 2: the crossing re-prefill keeps its span (retain=False, new stage key); the PRESSURE park note would hold
    # that span and gate the re-prefill -- the wiring must keep _969ad_note_retract and skip _pdflip_d_park_note_retracted
    from flliper.srt.managers import scheduler as sched_mod

    src = inspect.getsource(sched_mod.Scheduler.update_running_batch)
    start = src.index("retract_rope_crossings")
    block = src[start:]
    assert "_969ad_note_retract" in block
    assert "_pdflip_d_park_note_retracted" not in block
