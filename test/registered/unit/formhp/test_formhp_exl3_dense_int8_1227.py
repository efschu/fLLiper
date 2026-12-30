# SPDX-License-Identifier: Apache-2.0
"""422b-1227: the dense EXL3 products of a prompt's pass on the INT8 tensor cores (``FLLIPER_EXL3_DENSE_INT8``, off unless asked for). CPU only: the three launches are stood in for by what
they compute (the transforms left out on both sides); their arithmetic on the cards is measured there."""

from __future__ import annotations

import os
import types

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_pf2b_switches as SW  # noqa: E402
from flliper.srt.layers.quantization import exl3 as Q  # noqa: E402

K, N = 128, 384


class Kernels:
    STEP = 0.03125

    def __init__(self, whole):
        self.whole, self.calls = whole, []           # int8 [N, K]

    def had_r_128_quant_int8(self, x, q, scales, suh, pre):
        assert x.dtype == torch.float16 and x.is_contiguous() and q.is_contiguous() and pre == 1.0
        m = (x.float() * suh.float()).abs().amax(1).clamp_min(1e-9) / 127.0
        scales.copy_(m)
        q.copy_((x.float() * suh.float() / m[:, None]).round().to(torch.int8))
        self.calls.append("rows")

    def reconstruct_int8_slice(self, w, trellis, bits, mcg, mul1, n0):
        assert w.dtype == torch.int8 and w.is_contiguous() and (mcg, mul1) == (False, True) and n0 % 128 == 0
        w.copy_(self.whole[n0: n0 + w.shape[0]])
        self.calls.append(("weight", n0, int(w.shape[0])))
        return self.STEP

    def igemm_had_dequant(self, q, w, y, scales, svh, step):
        assert y.stride(1) == 1 and svh.numel() == w.shape[0] == y.shape[1]
        y.copy_((q.float() @ w.float().T) * scales[:, None] * step * svh.float())
        self.calls.append("product")


@pytest.mark.parametrize("dtype", (torch.float16, torch.float32))
def test_the_product_over_slices_into_a_strided_view(monkeypatch, dtype):
    monkeypatch.setattr(Q, "UNPACK_SLICE_N", 256)
    monkeypatch.setattr(Q, "_UNPACK_BUF", {})
    g = torch.Generator().manual_seed(3)
    ext = Kernels(torch.randint(-31, 32, (N, K), generator=g, dtype=torch.int8))
    a = torch.randn((9, K), generator=g).to(torch.float16)
    suh, svh = torch.randn(K, generator=g).sign().half(), torch.randn(N, generator=g).sign().half()
    out = torch.full((9, N + 40), 5.0, dtype=dtype)
    Q.int8_product(ext, a, torch.zeros(1, dtype=torch.int16), suh, svh, 5.0, out[:, 24: 24 + N])
    want = ((a.float() * suh.float()) @ (ext.whole.float().T * ext.STEP)) * svh.float()
    assert float((out[:, 24: 24 + N].float() - want).norm() / want.norm()) < 0.01
    assert bool((out[:, :24] == 5).all()) and bool((out[:, 24 + N:] == 5).all()), "nothing beside its own columns"
    assert ext.calls == ["rows", ("weight", 0, 256), "product", ("weight", 256, 128), "product"], "the rows are rounded once"
    assert sum(int(b.numel()) * 2 for b in Q._UNPACK_BUF.values()) == 256 * K, "half of what the fp16 weight takes"


def test_off_unless_asked_for_and_only_where_the_weights_lose_nothing(monkeypatch):
    cpu = torch.device("cpu")
    monkeypatch.delenv(Q.ENV_DENSE_INT8, raising=False)
    assert not Q.dense_int8_on(cpu, 5.0, "mul1")
    monkeypatch.setenv(Q.ENV_DENSE_INT8, "1")
    assert Q.dense_int8_on(cpu, 5.0, "mul1") and Q.dense_int8_on(cpu, 3.0, "mul1")
    assert not Q.dense_int8_on(cpu, 6.0, "mul1") and not Q.dense_int8_on(cpu, 5.0, "mcg")
    for major, want in ((7, False), (8, True), (12, True)):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d, m=major: types.SimpleNamespace(major=m))
        assert Q.dense_int8_on(torch.device("cuda", 0), 5.0, "mul1") is want
    assert Q.ENV_DENSE_INT8 in SW.NAMES
