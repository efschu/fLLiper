# SPDX-License-Identifier: Apache-2.0
"""formhp-coldh2d-1031: the CPU split / PFHYB price the CPU tier of the BOOT format, never the NVFP4 seeds for another kernel.

formb219 (GGUF): "FORMHP-PREFILL-CPUSPLIT on: cpu=52.9us/expert,23.5us/row (seed formb43 FORMHP-TIER-COST cpu 52.91 us/expert)" --
the seeds were measured on the NVFP4 AVX2 kernel (formb18 / formb43); the GGUF rows run the ggml vec_dot kernel (KERNEL_EXT, its own
FORMHP-TIER-COST key). Now: a format's own CPU kernel is unpriced until THIS boot measured it (every cold row streams to the cards),
then its per-expert fit prices it and the per-row price follows that measurement; the native kernels keep their seeds as before.
CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.layers.moe import formhp_prefill_cpu_split as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture
def no_recorder(monkeypatch):
    from flliper.srt import formhp_tier_cost as tc

    monkeypatch.setattr(tc, "active", lambda: None)


def test_native_kernel_keeps_the_seed(monkeypatch, no_recorder):
    monkeypatch.setattr(S, "native_cpu_kernel", lambda: True)
    pe, src = S.cpu_costs_from_store()
    assert pe == S.SEED_CPU_PER_EXPERT_US and src.startswith("seed")
    sp = S.PrefillCpuSplit(lambda *a: None, cpu_per_expert_us=pe, cpu_source=src)
    assert sp.pr == S.SEED_CPU_PER_ROW_US
    sp.set_cpu_costs(80.0, "fit")
    assert sp.pe == 80.0 and sp.pr == S.SEED_CPU_PER_ROW_US  # unchanged behaviour for NVFP4 / INT4


def test_format_kernel_is_unpriced_until_measured_and_streams_every_row(monkeypatch, no_recorder):
    monkeypatch.setattr(S, "native_cpu_kernel", lambda: False)
    pe, src = S.cpu_costs_from_store()
    assert pe == S.UNMEASURED_US and src.startswith("unmeasured")
    sp = S.PrefillCpuSplit(lambda *a: None, cpu_per_expert_us=pe, cpu_source=src)
    assert sp.pr == S.UNMEASURED_US
    cpu, stream, pred = sp.decide({3: 1, 7: 2, 9: 40})
    assert cpu == [] and sorted(stream) == [3, 7, 9] and pred == 0.0
    sp.set_cpu_costs(1300.0, "fit of this boot")  # e.g. ggml vec_dot: 1.3 ms per touched expert
    assert sp.pe == 1300.0
    assert sp.pr == pytest.approx(S.SEED_CPU_PER_ROW_US * 1300.0 / S.SEED_CPU_PER_EXPERT_US)
    sp.set_cpu_costs(S.UNMEASURED_US, "unmeasured")
    assert sp.pr == S.UNMEASURED_US


def test_this_boots_fit_wins_over_unmeasured(monkeypatch):
    from flliper.srt import formhp_tier_cost as tc

    class _Fit:
        n = 12

        @staticmethod
        def solve():
            return (100.0, 950.0)

    class _Rec:
        fits = {"cpu": _Fit()}
        previous = None

    monkeypatch.setattr(tc, "active", lambda: _Rec())
    monkeypatch.setattr(S, "native_cpu_kernel", lambda: False)
    pe, src = S.cpu_costs_from_store()
    assert pe == 950.0 and "fit of this boot" in src
