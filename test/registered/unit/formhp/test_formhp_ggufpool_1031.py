# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufpool-1031: the CPU tier's pool run of the GGUF external row kernel (kernel 4) == ggml's single-thread driver.

formb222 (GGUF IQ3_S / IQ4_NL / IQ4_XS / Q8_0 mixed per layer) logged "FORMHP-CPU-W4A16 pool selftest=FAILED tier 0: kernel 4 T=1:
pool run differs from the single-thread kernel (max 4.89e+06)" and the host window fell back to eager (decode bs1 335 ms/round).
Root: ``formhp_cpu_tier.arith_selftest`` built an NVFP4 ``ExpertGGML`` (format word 0) under the GGUF boot -- the pool ran it with
kernel 4's fp32 records through the NVFP4 Q8 rows while the reference computed Q8_0: two arithmetics, not a pool defect. The
GGUF self-test now runs the boot's own type triples (types per layer) as GgufCpuRows through the pool against
``gguf_cpu.expert_forward``. This file: the self-test passes on a multi-thread pool, and the real per-layer experts of a written
GGUF checkpoint run bit-equal pool vs single thread at T = 1 / 3 / 7. CPU only, never -n.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import formhp_conformance_synth_1031 as Y  # noqa: E402


@pytest.fixture(scope="module")
def gguf_boot(tmp_path_factory):
    from flliper.srt import formhp_expert_format as E
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    case = next(c for c in Y.CASES if c.id == "gguf")
    data = Y.Data(case)
    data.root = data.write(str(tmp_path_factory.mktemp("ggufpool")))
    os.environ.pop("FLLIPER_FORMHP_EXPERT_FORMAT", None)
    k._reset_tier_kernel_for_tests()
    fmt = E.activate_from_checkpoint(data.root)
    assert fmt.name == "gguf"
    yield data, fmt
    E.set_current(None)
    fg.set_boot_checkpoint(None)
    k._reset_tier_kernel_for_tests()


def test_boot_has_types_per_layer(gguf_boot):
    from flliper.srt.expfmt.formats import gguf as fg

    assert len(set(fg.boot_types().values())) == 2, fg.boot_types()


def test_pool_selftest_passes_with_the_boot_types(gguf_boot):
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe import formhp_cpu_tier as ct

    if not k.cpu_has_avx2():
        pytest.skip("host without AVX2")
    kern = k.tier_kernel()
    assert kern == k.KERNEL_EXT
    with ct.CpuTier(threads_per_ccd=4, knobs={"kernel": kern}) as tier:
        ok, why = ct.arith_selftest(tier)
    assert ok, why
    assert "ext gguf" in why and "types" in why, why


def test_pool_equals_single_thread_on_the_checkpoint_experts(gguf_boot):
    from flliper.srt.expfmt.kernel_impl import gguf_cpu as gg
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe import formhp_cpu_tier as ct

    if not k.cpu_has_avx2():
        pytest.skip("host without AVX2")
    data, fmt = gguf_boot
    kern = k.tier_kernel()
    rows = [fmt.ggml_from_native(*data.expert(l, e)) for l in range(Y.LAYERS) for e in range(Y.EXPERTS)]
    assert len({r.types for r in rows}) == 2
    g = torch.Generator().manual_seed(5)
    with ct.CpuTier(threads_per_ccd=4, knobs={"kernel": kern}) as tier:
        placed = tier.place(rows)
        for nt in (1, 3, 7):
            x = (torch.randn(nt, Y.H, generator=g) * 0.6).to(torch.bfloat16).float()
            outs = tier.run([(p, x) for p in placed])   # one pool run over experts of both layers (mixed types per item)
            for i, (r, y) in enumerate(zip(rows, outs)):
                want = gg.expert_forward(r, x)
                assert torch.equal(y.view(torch.int32), want.view(torch.int32)), \
                    f"expert {i} types {r.types} T={nt}: pool != single thread (max {float((y - want).abs().max()):.3g})"
