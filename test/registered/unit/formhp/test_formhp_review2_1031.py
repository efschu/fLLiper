# SPDX-License-Identifier: Apache-2.0
"""formhp-review2-1031: findings of the second review before formb226 (CPU only, never -n).

1. ``grouped_common.unpack_int32_cols`` byte path: a [A, 1] int32 tensor that is the transposed view of a [1, A] row counts as
   contiguous (size-1 dims) and ``contiguous().view(uint8)`` died on ``stride(-1) != 1``. ``unpack_int32_rows`` hands exactly that
   shape to it when a projection has ONE packed row (K = 32 / bits). The result must equal the bit-plane reference.
2. The two Notaus that were read from ``os.environ`` only (``FLLIPER_FORMHP_GGUF_DECODE_MMQ``, ``FLLIPER_FORMHP_LOADER_FASTPACK``)
   are registered in ``environ.Envs``, default ON.
"""

from __future__ import annotations

import os

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.expfmt.loaders import grouped_common as G  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _both(fn, monkeypatch, *a):
    monkeypatch.setenv("FLLIPER_FORMHP_LOADER_FASTPACK", "1")
    fast = fn(*a)
    monkeypatch.setenv("FLLIPER_FORMHP_LOADER_FASTPACK", "0")
    ref = fn(*a)
    monkeypatch.setenv("FLLIPER_FORMHP_LOADER_FASTPACK", "1")
    return fast, ref


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_unpack_cols_of_a_transposed_single_word_column_equals_the_reference(bits, monkeypatch):
    g = torch.Generator().manual_seed(11)
    for a in (1, 3, 5):
        w = torch.randint(-(2**31), 2**31 - 1, (1, a), generator=g, dtype=torch.int64).to(torch.int32).t()  # [a, 1], stride (1, a)
        assert w.shape == (a, 1) and w.is_contiguous()
        fast, ref = _both(G.unpack_int32_cols, monkeypatch, w, bits)
        assert fast.dtype == ref.dtype and torch.equal(fast, ref)


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_unpack_rows_with_one_packed_row_equals_the_reference(bits, monkeypatch):
    g = torch.Generator().manual_seed(12)
    for cols in (1, 2, 7):
        w = torch.randint(-(2**31), 2**31 - 1, (1, cols), generator=g, dtype=torch.int64).to(torch.int32)  # K = 32 / bits values
        fast, ref = _both(G.unpack_int32_rows, monkeypatch, w, bits)
        assert fast.shape == (32 // bits, cols) and torch.equal(fast, ref)


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_unpack_cols_strided_and_offset_sources_equal_the_reference(bits, monkeypatch):
    g = torch.Generator().manual_seed(13)
    base = torch.randint(-(2**31), 2**31 - 1, (40,), generator=g, dtype=torch.int64).to(torch.int32)
    for src in (base[3:15].reshape(3, 4), base[:24].reshape(4, 6).t(), base[:24].reshape(6, 4)[:, ::2]):
        fast, ref = _both(G.unpack_int32_cols, monkeypatch, src, bits)
        assert torch.equal(fast, ref)


def test_the_two_unregistered_notaus_are_registered_and_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_GGUF_DECODE_MMQ.get() is True
    assert envs.FLLIPER_FORMHP_LOADER_FASTPACK.get() is True
    assert envs.FLLIPER_FORMHP_FP8_TIER_MARLIN.get() is True


# ---- fmtinv-1031 review: the ``--moe-runner-backend marlin`` allowance of the GPTQ / AWQ MoE runner builders is Form B tier scope only -----------
class _Backend:
    def __init__(self, kind):
        self.kind = kind

    def is_auto(self):
        return self.kind == "auto"

    def is_marlin(self):
        return self.kind == "marlin"

    def __str__(self):
        return self.kind


def _runner_builders():
    import types

    from flliper.srt.hardware_backend.gpu.quantization import gptq_kernels as gk
    from flliper.srt.layers.quantization.awq.schemes import awq_moe as am

    def gptq(self_cfg=None):
        gk.GPTQMarlinMoEKernel.create_moe_runner(types.SimpleNamespace(), object(), object())

    def awq(self_cfg=None):
        am.AWQMoEScheme.create_moe_runner(types.SimpleNamespace(kernel=types.SimpleNamespace()), object(), object())

    return (gk, gptq), (am, awq)


@pytest.mark.parametrize("which", [0, 1])
def test_marlin_backend_is_refused_outside_a_tier_module_and_allowed_inside(which, monkeypatch):
    from flliper.srt import formhp_construct as fc

    mod, call = _runner_builders()[which]
    monkeypatch.setattr(mod, "MoeRunner", lambda *a, **k: object())
    monkeypatch.setattr(mod, "get_moe_runner_backend", lambda: _Backend("marlin"))
    tok = fc._TIER_SCOPE.set(False)
    try:
        with pytest.raises(AssertionError, match="conflicts"):
            call()
        fc._TIER_SCOPE.reset(tok)
        tok = fc._TIER_SCOPE.set(True)
        call()  # inside a tier module: the Marlin runner is what the method builds anyway
    finally:
        fc._TIER_SCOPE.reset(tok)
    monkeypatch.setattr(mod, "get_moe_runner_backend", lambda: _Backend("auto"))
    call()  # auto: always
    monkeypatch.setattr(mod, "get_moe_runner_backend", lambda: _Backend("triton"))
    tok = fc._TIER_SCOPE.set(True)
    try:
        with pytest.raises(AssertionError, match="conflicts"):
            call()  # any other backend stays a conflict, tier scope or not
    finally:
        fc._TIER_SCOPE.reset(tok)
