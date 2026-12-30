# SPDX-License-Identifier: Apache-2.0
"""formb222 (GGUF 8c7379a811): round 1 layer 0 rows 3883 -- the first chunk after a chunk-room lend -- died in the cold
ring's wave copy (``torch._foreach_copy_`` -> ``CUDA error: invalid argument``); the CPU fall-back ran, then the scheduler died of the
SAME error one call later (the code stayed in the runtime's last-error slot). Pinned here (CPU only, plain pytest, never -n):
  * a failed wave copy is a named ColdCopyError: the failing (row, field) pair -- sizes, addresses, RESERVE flags -- and the CUDA
    codes it cleared;
  * the host runtime's fall-back clears the last-error slot, drops the stream's ring state and returns the CPU wave's partial;
  * a new round that began without end_round drops the old ring (never reused across rounds / passes).
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import test_formhp_prefill_stream_1026 as p1  # noqa: E402


def _cs(layers=2):
    arenas = {l: [p1.expert(100 * l + 10 * i + 1) for i in range(p1.E)] for l in range(layers)}
    cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=2, stream_all_min=1, sub_chunk_rows=8, tier_fn=p1.marlin_dense_tier_fn,
                              pin=False, prefetch=True, ring_slots=12)
    cs.ring_rows_per_group = 1
    cs.live_rows = lambda layer: list(range(p1.E))
    return arenas, cs


def test_failed_wave_copy_names_the_bad_row(monkeypatch):
    arenas, cs = _cs()
    bad = arenas[0][1]
    bad.gu = bad.gu.reshape(-1)[:-8].clone()  # a row whose bytes do not fill the ring slot (e.g. a lend band of another type)

    def boom(*a, **k):
        raise RuntimeError("CUDA error: invalid argument")

    monkeypatch.setattr(torch, "_foreach_copy_", boom)
    monkeypatch.setattr(CS, "_foreach_on", lambda: True)
    h, slots, w = p1.window(1)
    with pytest.raises(CS.ColdCopyError) as ei:
        cs(0, h, slots, w)
    msg = str(ei.value)
    assert "invalid argument" in msg and "SIZE row 1 gu" in msg and "cleared CUDA codes" in msg


def test_copy_diagnosis_without_a_bad_pair_says_transient():
    arenas, cs = _cs()
    W = 2
    buf = (torch.empty((W, *arenas[0][0].gu.shape), dtype=torch.uint8), torch.empty((W, *arenas[0][0].down.shape), dtype=torch.uint8))
    msg = CS.copy_diagnosis(arenas[0], [0, 1], buf, RuntimeError("x"), cuda=False)
    assert "no single pair fails" in msg and "SIZE" not in msg


def test_new_round_without_end_round_drops_the_old_ring():
    arenas, cs = _cs()
    for layer in (0, 1):
        h, slots, w = p1.window(10 + layer)
        cs(layer, h, slots, w)
    old = cs._ring
    h, slots, w = p1.window(20)
    got = cs(0, h, slots, w)  # round 2, no end_round in between
    p1.assert_near(got, p1.dense_reference(arenas[0], h, slots, w))
    assert cs.stats["round_resets"] == 1 and cs._ring is not old


def test_runtime_fallback_clears_the_cuda_error_and_resets_the_stream(monkeypatch):
    from flliper.srt import formhp_worker_forward as FW
    from flliper.srt.utils import cuda_tolerated as CT

    cleared, resets = [], []
    monkeypatch.setattr(CT, "clear_last_error", lambda rts=None: cleared.append(1) or [1])

    class _Stream:
        stats = {"experts": 0, "bytes": 0}
        arenas = {0: [None] * 4}

        def __call__(self, *a, **k):
            raise RuntimeError("CUDA error: invalid argument")

        def end_round(self):
            resets.append(1)

    T, H = 3, 8
    part = torch.ones(T, H)
    rt = SimpleNamespace(cold_stream=_Stream(), cold_stream_fallbacks=0, cold_wave=lambda *a: part)
    got = FW.FormhpHostRuntime._stream_cold(rt, 0, 1, torch.zeros(T, H), torch.zeros((T, 2), dtype=torch.int32),
                                            torch.zeros(T, 2), T, H, 0, None)
    assert torch.equal(got, part) and cleared and resets == [1] and rt._cold_cleared == [1]
