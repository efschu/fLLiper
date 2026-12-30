# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b A1 (review 1ac05046f2): track_cuts on the CPU mirrors -- no device read when nothing is tracked.

Pinned (CPU):
  * a pass whose mamba_track_mask is None answers [] after ONE host-side attribute check: mamba_track_aligned_lens() is
    never called and no tensor's tolist() runs (the batch counts every attribute read through __getattr__);
  * with the plain-list mirrors (mamba_track_mask_cpu / mamba_track_seqlens_cpu / extend_prefix_lens_cpu) the aligned-len
    math runs on ints -- same numbers as the device path of test_formhp_pf2b_extrabuf_1109 (prefix [13440,0,0,640],
    seqlens [26881,70,31,1640], mask [T,F,T,T], idx [9,8,7,6], chunk 64 -> cuts at 26880 and 1600) -- and the ONE device
    read that stays (mamba_track_indices.tolist for the host_slot) happens exactly once; the mask/seqlens/prefix tensors
    are poison objects whose tolist() raises, so any device read fails loudly;
  * mirrors present but no row tracked (every aligned len 0): [] and NOT EVEN the indices are read;
  * no CPU mirrors (SimpleNamespace + tensors, the extrabuf batches): the old device path answers the same;
  * prepare_for_decode drops both mirrors to None (no host-Python list build per decode step; old extend mirrors
    must not survive into a decode batch) while keeping the unchanged mask H2D; prepare_for_extend keeps assigning
    both mirrors beside its tensors (source-checked through ast);
  * ScheduleBatch and ForwardBatch carry the two mirror fields (None by default). This fork has no separate
    ModelWorkerBatch class -- ScheduleBatch is handed to ForwardBatch.init_new directly -- so the field pair on
    ScheduleBatch covers both sides named in the briefing.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import ast
import os
import pathlib
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt import formhp_pf2b_pools as SP  # noqa: E402
from flliper.srt import runtime_context as rc  # noqa: E402


class _Poison:
    """Tensor stand-in: reading it through tolist() is a defect in the CPU path."""

    def tolist(self):
        raise AssertionError("device read")


class _CountingIndices:
    """Stand-in for mamba_track_indices: counts every tolist() (the ONE allowed device read)."""

    def __init__(self, values):
        self.reads = 0
        self._values = list(values)

    def tolist(self):
        self.reads += 1
        return self._values


class _NoTrackBatch:
    """(a) Nothing tracked. Every attribute the code reads is counted through __getattr__
    (it fires only for names the instance/class does not carry); calling mamba_track_aligned_lens
    raises -- the early-out must not need it."""

    def __init__(self):
        self.touched = []
        self.lens_calls = 0

    def __getattr__(self, name):
        self.touched.append(name)
        return None

    def mamba_track_aligned_lens(self):
        self.lens_calls += 1
        raise AssertionError("device read")


class _CpuMirrorBatch:
    """(b)/(c) The mirrors as plain lists; every tensor slot holds a poison object."""

    def __init__(self, mask_cpu, seq_cpu, pre_cpu, idx):
        self.lens_calls = 0
        self.mamba_track_mask = _Poison()
        self.mamba_track_mask_cpu = mask_cpu
        self.mamba_track_seqlens = _Poison()
        self.mamba_track_seqlens_cpu = seq_cpu
        self.extend_prefix_lens = _Poison()
        self.extend_prefix_lens_cpu = pre_cpu
        self.mamba_track_indices = idx

    def mamba_track_aligned_lens(self):
        self.lens_calls += 1
        raise AssertionError("device read")


def _patch_chunk(monkeypatch, chunk=64):
    # Same accessor ForwardBatch.mamba_track_aligned_lens uses (runtime_context.get_server_args);
    # track_cuts imports it lazily, so patching the module attribute reaches it.
    monkeypatch.setattr(
        rc, "get_server_args", lambda: types.SimpleNamespace(mamba_cache_chunk_size=chunk)
    )


def test_no_track_answers_without_reading_the_device():
    fb = _NoTrackBatch()
    assert SP.track_cuts(fb) == []
    # exactly the host-side mask check -- and nothing else: no aligned_lens(), no tolist().
    assert fb.touched == ["mamba_track_mask"]
    assert fb.lens_calls == 0


def test_cpu_mirrors_reproduce_the_device_path_cuts(monkeypatch):
    _patch_chunk(monkeypatch)
    idx = _CountingIndices([9, 8, 7, 6])
    fb = _CpuMirrorBatch(
        [True, False, True, True], [26881, 70, 31, 1640], [13440, 0, 0, 640], idx
    )
    cuts = SP.track_cuts(fb)
    # the same numbers as test_track_cuts_from_the_batch in test_formhp_pf2b_extrabuf_1109
    assert cuts == [SP.TrackCut(0, 13440 + 13440, 9), SP.TrackCut(3, 640 + 960, 6)]
    # the ONE device read stays exactly once; aligned_lens() was not needed.
    assert idx.reads == 1
    assert fb.lens_calls == 0


def test_no_tracked_row_never_reads_even_the_indices(monkeypatch):
    _patch_chunk(monkeypatch)
    idx = _CountingIndices([9, 8, 7, 6])
    fb = _CpuMirrorBatch(
        [True, False, True, True], [63, 70, 31, 40], [0, 0, 0, 0], idx
    )
    assert SP.track_cuts(fb) == []
    assert idx.reads == 0
    assert fb.lens_calls == 0


def _fb(mask, prefix, seqlens, idx, chunk=64):
    # the extrabuf pattern: tensor-only batch, no CPU mirrors -> fallback path
    fb = types.SimpleNamespace(mamba_track_mask=torch.tensor(mask), extend_prefix_lens=torch.tensor(prefix),
                               mamba_track_seqlens=torch.tensor(seqlens), mamba_track_indices=torch.tensor(idx))
    fb.mamba_track_aligned_lens = lambda: ((fb.mamba_track_seqlens - fb.extend_prefix_lens) // chunk) * chunk
    return fb


def test_fallback_without_the_mirrors_matches_the_old_path():
    fb = _fb([True, False, True, True], [13440, 0, 0, 640], [13440 + 13441, 70, 31, 640 + 1000], [9, 8, 7, 6])
    assert SP.track_cuts(fb) == [SP.TrackCut(0, 13440 + 13440, 9), SP.TrackCut(3, 640 + 960, 6)]
    assert SP.track_cuts(types.SimpleNamespace(mamba_track_aligned_lens=lambda: None)) == []


def _func_dump(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in schedule_batch.py")


def _self_assigned_none_names(fn):
    names = set()
    for n in ast.walk(fn):
        if (
            isinstance(n, ast.Assign)
            and isinstance(n.value, ast.Constant)
            and n.value.value is None
        ):
            for t in n.targets:
                if (
                    isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "self"
                ):
                    names.add(t.attr)
    return names


def _self_assign_target_names(fn):
    names = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if (
                    isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "self"
                ):
                    names.add(t.attr)
    return names


def test_prepare_for_decode_drops_the_mirrors_without_host_python_per_step():
    """Decode must not build list mirrors every step (host-Python in the round
    path costs each step), and an old extend's mirrors must not survive into a
    decode batch. Checked on the shipping source -- driving the real
    prepare_for_decode needs pools, allocator and server args, which a CPU
    unit test should not stand up: prepare_for_decode assigns None to both
    mirrors, keeps the unchanged H2D expression (pin_memory + non_blocking)
    and holds no tolist(); prepare_for_extend still assigns both mirrors
    beside its tensors so extend keeps them."""
    src = (
        pathlib.Path(__file__).resolve().parents[4]
        / "python"
        / "flliper"
        / "srt"
        / "managers"
        / "schedule_batch.py"
    ).read_text()
    tree = ast.parse(src)
    dec = _func_dump(tree, "prepare_for_decode")
    ext = _func_dump(tree, "prepare_for_extend")
    none_dec = _self_assigned_none_names(dec)
    assert {"mamba_track_mask_cpu", "mamba_track_seqlens_cpu"} <= none_dec
    assert "tolist" not in ast.dump(dec)
    assert "pin_memory" in ast.dump(dec)  # the mask H2D line itself unchanged
    assigned_ext = _self_assign_target_names(ext)
    assert {"mamba_track_mask_cpu", "mamba_track_seqlens_cpu"} <= assigned_ext


def test_the_mirror_fields_are_declared_on_both_batch_classes():
    from flliper.srt.managers.schedule_batch import ScheduleBatch
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch

    for cls in (ScheduleBatch, ForwardBatch):
        fields = cls.__dataclass_fields__
        assert "mamba_track_mask_cpu" in fields and "mamba_track_seqlens_cpu" in fields
        assert fields["mamba_track_mask_cpu"].default is None
        assert fields["mamba_track_seqlens_cpu"].default is None
