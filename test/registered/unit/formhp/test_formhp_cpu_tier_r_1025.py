# SPDX-License-Identifier: Apache-2.0
"""formhp-r acceptance: the CPU tier fast path (spin pool, fused launch, pre-permuted activations, vector scale decode,
huge-page arena) is BIT-IDENTICAL to the Basalt path as adopted (kernel=0, fuse=0, sleeping pool), for every token count.

CPU only, one file, plain pytest (never -n). Synthetic experts, no checkpoint needed.
"""

from __future__ import annotations

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_cpu_tier as T

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")

H, I = 2560, 640
LEGACY = dict(kernel=0, fuse=0, spin_us=0, hugepages=0, prefetch_bytes=0, steal=0)
FAST = dict(kernel=1, fuse=1, spin_us=2000, hugepages=1, prefetch_bytes=1024, r1_min_nt=3)


def proj(n, kk, seed, all_scale_codes=False):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g)
    if all_scale_codes:   # every UE4M3 code incl. subnormals, 0 and the NaN code 0x7F (kernel treats it as 0)
        s = torch.randint(0, 256, (n, kk // 16), dtype=torch.uint8, generator=g).view(torch.float8_e4m3fn)
    else:
        s = (torch.rand((n, kk // 16), generator=g) * 0.2 + 0.01).to(torch.float8_e4m3fn)
    return (w, s, 0.0021)


def expert(seed, all_codes=False):
    return k.expert_from_native_projections(proj(I, H, seed, all_codes), proj(I, H, seed + 1, all_codes), proj(H, I, seed + 2, all_codes))


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32)


def tier(knobs, **kw):
    ccd = T.detect_ccds()[0]
    return T.CpuTier(ccds=[ccd], threads_per_ccd=kw.pop("threads", 4), knobs=knobs, **kw)


def run_all(knobs, experts, xs, **kw):
    with tier(knobs, **kw) as t:
        placed = t.place(experts)
        return t.run(list(zip(placed, xs)))


@pytest.mark.parametrize("nt", [1, 2, 3, 4, 5, 8, 11])
@pytest.mark.parametrize("all_codes", [False, True])
def test_fast_path_bit_identical_to_basalt(nt, all_codes):
    ex = [expert(10, all_codes), expert(20, all_codes), expert(30, all_codes)]
    g = torch.Generator().manual_seed(nt)
    xs = [torch.randn(nt, H, generator=g) * (1 + i) for i in range(3)]
    a = run_all(LEGACY, ex, xs)
    b = run_all(FAST, ex, xs)
    for i, (u, v) in enumerate(zip(a, b)):
        assert torch.equal(bits(u), bits(v)), f"expert {i} nt={nt}: fast path differs from the Basalt path"


@pytest.mark.parametrize("variant", [dict(fuse=0), dict(r1_min_nt=1), dict(r1_min_nt=9), dict(prefetch_bytes=0), dict(spin_us=0), dict(kernel=0)])
def test_each_knob_alone_is_bit_identical(variant):
    ex = [expert(40), expert(50)]
    g = torch.Generator().manual_seed(7)
    xs = [torch.randn(4, H, generator=g) for _ in range(2)]
    ref = run_all(FAST, ex, xs)
    got = run_all({**FAST, **variant}, ex, xs)
    for u, v in zip(ref, got):
        assert torch.equal(bits(u), bits(v)), f"knob {variant} changes the result"


def test_split_over_two_pools_and_thread_counts_does_not_change_the_result():
    ex = [expert(60), expert(70), expert(80), expert(90)]
    g = torch.Generator().manual_seed(3)
    xs = [torch.randn(4, H, generator=g) for _ in range(4)]
    ref = run_all(FAST, ex, xs, threads=1)
    for kw in (dict(threads=4), dict(threads=8), dict(threads=8, pools_per_ccd=2)):
        got = run_all(FAST, ex, xs, **kw)
        for u, v in zip(ref, got):
            assert torch.equal(bits(u), bits(v)), f"layout {kw} changes the result"


def test_batch_equals_single_calls_and_repeats_are_stable():
    ex = [expert(100), expert(110)]
    g = torch.Generator().manual_seed(5)
    xs = [torch.randn(4, H, generator=g) for _ in range(2)]
    with tier(FAST) as t:
        placed = t.place(ex)
        batch = t.run(list(zip(placed, xs)))
        for _ in range(200):   # many back-to-back calls through the spin barrier: no lost wakeup, no stale ff
            again = t.run(list(zip(placed, xs)))
            for u, v in zip(batch, again):
                assert torch.equal(bits(u), bits(v))
        for i in range(2):
            single = t.run([(placed[i], xs[i])])[0]
            assert torch.equal(bits(single), bits(batch[i]))


def test_sleeping_pool_wakes_after_idle():
    import time

    ex = [expert(120)]
    xs = [torch.randn(1, H, generator=torch.Generator().manual_seed(1))]
    with tier({**FAST, "spin_us": 100}) as t:   # workers fall asleep on the condvar between calls
        placed = t.place(ex)
        ref = t.run(list(zip(placed, xs)))[0]
        for _ in range(5):
            time.sleep(0.05)
            assert torch.equal(bits(t.run(list(zip(placed, xs)))[0]), bits(ref))


def test_hugepage_place_is_a_faithful_copy_and_knob_off_is_plain_torch():
    e = expert(130)
    with tier(FAST) as t:
        p = t.place([e, e])
        assert getattr(p[0], "_arena", None) is not None
        assert torch.equal(p[0].gu, e.gu) and torch.equal(p[1].down, e.down)
        assert p[0].gu.data_ptr() % 64 == 0 and p[0].down.data_ptr() % 64 == 0
    with tier({**FAST, "hugepages": 0}) as t:
        p = t.place([e])
        assert getattr(p[0], "_arena", None) is None and torch.equal(p[0].gu, e.gu)


def test_unknown_knob_is_refused_and_defaults_are_on():
    with tier({}) as t:
        # formhp-cpuw4a16-1029: the default kernel is W4A16 (2); 1 / 0 are the Q8_0 kernels of FLLIPER_FORMHP_CPU_W4A16=0
        assert t.knobs["fuse"] == 1 and t.knobs["kernel"] == k.KERNEL_W4A16 and t.knobs["hugepages"] == 1 and t.knobs["spin_us"] > 0
        with pytest.raises(ValueError):
            t.set_knobs(bogus=1)
