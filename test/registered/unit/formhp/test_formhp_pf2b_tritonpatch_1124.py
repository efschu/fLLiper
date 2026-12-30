# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-v100stage-1124 (151): the triton override of ``next_power_of_2`` must stay a function a KERNEL may reference.

Z1C61: "PF2B-V100-STAGE BOOT-CAPTURE FAILED ... RuntimeError: Unsupported function referenced: <function next_power_of_2 ...>" on both
V100 -- the V100 environment's GDN kernels name ``triton.next_power_of_2`` in the kernel body, the override was a plain Python function."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

triton = pytest.importorskip("triton")
import triton.language as tl  # noqa: E402

from flliper.srt.utils import triton_patch as TP  # noqa: E402


def _k(x_ptr, DIM: tl.constexpr):
    BLOCK: tl.constexpr = triton.next_power_of_2(DIM)
    offs = tl.arange(0, BLOCK)
    tl.store(x_ptr + offs, tl.load(x_ptr + offs))


def _kernel():
    """A fresh kernel object (its cache key is computed once): the compiling class itself -- ``triton.jit`` hands out the interpreter's
    class where no card is visible."""
    from triton.runtime.jit import JITFunction

    return JITFunction(_k)


def test_151_a_kernel_may_reference_the_override():
    own = triton.next_power_of_2
    try:
        if getattr(triton, "constexpr_function", None) is None:
            pytest.skip("this triton has no constexpr_function: its kernels cannot name the helper either")
        # the finding: the plain override in a kernel's body
        setattr(triton, "next_power_of_2", TP.next_power_of_2)
        with pytest.raises(RuntimeError) as ei:
            _kernel().cache_key
        assert "Unsupported function referenced" in str(ei.value)
        # the patch as it is applied now
        TP.apply_patch(triton)
        f = triton.next_power_of_2
        assert f is not TP.next_power_of_2 and f.__module__ == TP.__name__, "still recognisable as the override (test_triton_patch_ordering_673)"
        assert [f(n) for n in (0, 1, 2, 3, 100, 1024, 1025)] == [1, 1, 2, 4, 128, 1024, 2048], "host code gets the int, as before"
        assert isinstance(_kernel().cache_key, str)
    finally:
        setattr(triton, "next_power_of_2", own)


def test_151_a_triton_without_the_decorator_keeps_the_plain_override():
    from types import SimpleNamespace

    m = SimpleNamespace(next_power_of_2=len)                    # no constexpr_function: the plain override, as before
    TP.apply_patch(m)
    assert m.next_power_of_2 is TP.next_power_of_2
    m2 = SimpleNamespace(next_power_of_2=TP.next_power_of_2, constexpr_function=lambda fn: ("wrapped", fn))
    TP.apply_patch(m2)                                          # decided by the decorator, not by what stands there (an override already)
    assert m2.next_power_of_2 == ("wrapped", TP.next_power_of_2)

    def _boom(fn):
        raise TypeError("cannot wrap")

    m3 = SimpleNamespace(next_power_of_2=len, constexpr_function=_boom)
    TP.apply_patch(m3)
    assert m3.next_power_of_2 is TP.next_power_of_2
