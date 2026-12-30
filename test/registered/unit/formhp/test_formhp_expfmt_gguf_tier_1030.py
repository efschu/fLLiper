# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-gguf-1030: GGUF rows in the CPU tier POOL (formhp_nvfp4_avx2.cpp KERNEL_EXT -> the GGUF library), CPU only.

The pool runs the external row kernel on rows that carry a format word (bit 24 + ggml types); placement copies them with the
format's row geometry; the result equals the single-thread reference (expfmt/kernel_impl/gguf_cpu.expert_forward) BIT FOR BIT for
every thread split (llama arithmetic: one q8 quantisation per token, vec_dot per row, swiglu on 8-lane blocks) -- and the NVFP4 /
INT4 pool paths are unchanged (their own tests)."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import expfmt as ef
from flliper.srt.expfmt.formats import gguf as fg
from flliper.srt.expfmt.formats import gguf_types as gt
from flliper.srt.expfmt.kernel_impl import gguf_cpu as gc
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_cpu_tier as ct

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")
H, I = 512, 128


def _rows(types, seed):
    g = torch.Generator().manual_seed(seed)

    def b(t, r, c):
        x = torch.randint(0, 256, (r, gt.row_bytes(t, c)), generator=g, dtype=torch.uint8)
        nb = c // gt.ggml_type(t).block_values
        v = x.view(r, nb, gt.ggml_type(t).block_bytes)
        v[:, :, 0:2] = torch.full((r, nb), 0.01, dtype=torch.float16).view(torch.uint8).view(r, nb, 2)  # finite fp16 d
        return x

    tg, tu, td = types
    return gc.rows_from_projections(fg._projection(b(tg, I, H), tg), fg._projection(b(tu, I, H), tu), fg._projection(b(td, H, I), td))


@pytest.fixture(autouse=True)
def _gguf():
    fg._BOOT.update(types={0: (21, 21, 20), 1: (8, 8, 8), 2: (20, 23, 8)}, model_dir=None, geometry=(H, I))
    ef.set_current(ef.FORMATS["gguf"])
    k._reset_tier_kernel_for_tests()
    yield
    ef.set_current(None)
    fg.set_boot_checkpoint(None)
    k._reset_tier_kernel_for_tests()


@pytest.mark.parametrize("arith", ["llama", "a16"])
def test_pool_equals_single_thread_reference(monkeypatch, arith):
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_ARITH", arith)
    k._EXT_SET = None
    assert k.tier_kernel() == k.KERNEL_EXT
    experts = [_rows((21, 21, 20), 1), _rows((8, 8, 8), 2), _rows((20, 23, 8), 3)]
    for threads in (1, 3):
        with ct.CpuTier(threads_per_ccd=threads) as tier:
            assert tier.knobs["kernel"] == k.KERNEL_EXT if hasattr(tier, "knobs") else True
            placed = tier.place(experts)
            for p, e in zip(placed, experts):
                assert isinstance(p, gc.GgufCpuRows) and p.types == e.types and p.fmt_word == e.fmt_word
                assert torch.equal(p.gu.reshape(-1), e.gu.reshape(-1)) and torch.equal(p.down, e.down)
            xs = [torch.randn(nt, H, generator=torch.Generator().manual_seed(nt)) for nt in (1, 4, 7)]
            outs = tier.run([(placed[i % 3], x) for i, x in enumerate(xs)])
            a = gc.ARITH_LLAMA if arith == "llama" else gc.ARITH_A16
            for i, (x, o) in enumerate(zip(xs, outs)):
                ref = gc.expert_forward(experts[i % 3], x, arith=a)
                assert torch.equal(o.view(torch.int32), ref.view(torch.int32)), (threads, i)


def test_knob_must_match_format():
    with ct.CpuTier(threads_per_ccd=1) as tier:
        with pytest.raises(ValueError):
            tier.set_knobs(kernel=k.KERNEL_W4A16)


def test_abi_sizes():
    import ctypes

    L = k.lib()
    assert L.formhp_expertref_size() == ctypes.sizeof(k.ExpertRef) == 40  # fmt filled the old tail padding
    assert L.formhp_copyitem_size() == ctypes.sizeof(k.CopyItem) == 48


def test_gguf_tier_takes_prefill_work():
    """formhp-expfmt-gguf-1030: the prefill CPU split / PFHYB gate admits the GGUF row kernel (tier_can_prefill), not only W4A16."""
    assert k.tier_kernel() == k.KERNEL_EXT and k.tier_can_prefill() and not k.tier_is_w4a16()
    from flliper.srt.layers.moe import formhp_pfhyb, formhp_prefill_cpu_split

    assert formhp_prefill_cpu_split._cpu_w4a16() is True
    from flliper.srt import formhp_tier_cost

    assert formhp_tier_cost.cpu_arith() == "ext-gguf-ggml"
