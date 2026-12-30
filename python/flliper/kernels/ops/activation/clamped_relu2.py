# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219: ``relu(c * tanh(x / c))^2`` with the clamped value ROUNDED to the activation dtype before the square (Mistral
Large 5's routed experts, reference ``moe.clamped_relu2``) as ONE elementwise kernel from ``x`` into a caller-given ``out``.

Why a kernel: the torch chain (``fused_marlin_moe.clamped_relu2_rounded``: float(), tanh, the rounding cast, relu, square) makes four
temporaries of the cache's size -- at a prefill sub-chunk of 2048 rows x top-10 x 4096 that is 320 MiB of float32 each, none of them in
the peer's booked prefill transient (FORMHP-PEER-PFBOOK): the 3080 peer ran out of memory there (FORMHP-VRAMLEDGER OOM 19.12.2026,
"the allocation above was not booked by the plan"). This kernel reads the first GEMM's cache and writes the booked second
cache; nothing else is allocated. Template: ``softcap.py`` (libdevice.tanh = CUDA's tanhf, what torch.tanh runs on the device).

nemochonk-1220 (v100 r2, main):
``ROUND_FIRST=False`` is the dense / shared feed-forward (``models.mistral_large_5.clamped_relu2(..., False)``: relu
and square in float32, ONE rounding at the end) -- one kernel for the seven of the torch chain (BUnary x / c, tanh, AUnary c *, relu,
pow 2, bf16 copy + the float copy: 0.25 ms a decode round, karte/v100/glue-1220). The division is IEEE (``div_rn``): torch's
``x.float() / c`` (for the model's c = 16, a power of two, any rounding of x / c is exact either way).
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

__all__ = ["clamped_relu2_out", "clamped_relu2_new"]

_BLOCK = 1024


def _interpreting() -> bool:
    import os

    return str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")


@triton.jit
def _clamped_relu2_kernel(out_ptr, x_ptr, n_ele, CLAMP: tl.constexpr, BLOCK_SIZE: tl.constexpr, ROUND_FIRST: tl.constexpr = True,
                          INTERP: tl.constexpr = False):
    pid = tl.program_id(axis=0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ele
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    u = tl.math.div_rn(x, CLAMP)                                    # IEEE division
    if INTERP:
        e = tl.exp(-2.0 * tl.abs(u))                                # Triton's interpreter has no libdevice (the tests):
        t = tl.where(u < 0.0, -1.0, 1.0) * (1.0 - e) / (1.0 + e)    # tanh to about an ulp, no cancellation near 0
    else:
        t = libdevice.tanh(u)                                       # tanhf: what torch.tanh runs on the card
    c = CLAMP * t                                                   # the clamp in float32
    if ROUND_FIRST:
        r = c.to(x_ptr.dtype.element_ty).to(tl.float32)             # rounded to the activation dtype BEFORE the square (routed)
    else:
        r = c                                                       # dense / shared: relu and square in float32
    r = tl.where(r < 0.0, 0.0, r)                                   # relu that keeps a NaN a NaN (as torch's; never hidden as 0)
    tl.store(out_ptr + offs, (r * r).to(out_ptr.dtype.element_ty), mask=mask)


def clamped_relu2_out(x: torch.Tensor, out: torch.Tensor, clamp: float, round_first: bool = True) -> torch.Tensor:
    """``out = relu(round_dtype(clamp * tanh(x / clamp)))^2`` elementwise (``round_first``; else the square in float32, rounded once);
    ``out`` may be ``x``. Both contiguous, the same number of elements and dtype (bfloat16 / float16 / float32), on one CUDA device.
    Allocates nothing."""
    n = int(x.numel())
    if int(out.numel()) != n or x.dtype != out.dtype or not (x.is_contiguous() and out.is_contiguous()):
        raise ValueError(f"clamped_relu2_out: x {tuple(x.shape)} {x.dtype} contiguous={x.is_contiguous()} against out "
                         f"{tuple(out.shape)} {out.dtype} contiguous={out.is_contiguous()}")
    if n:
        _clamped_relu2_kernel[(triton.cdiv(n, _BLOCK),)](out, x, n, CLAMP=float(clamp), BLOCK_SIZE=_BLOCK,
                                                         ROUND_FIRST=bool(round_first), INTERP=_interpreting(), num_warps=4)
    return out


def clamped_relu2_new(x: torch.Tensor, clamp: float, round_first: bool) -> torch.Tensor:
    """The same into a new tensor shaped like ``x`` (contiguous ``x``)."""
    return clamped_relu2_out(x, torch.empty_like(x), clamp, round_first)
