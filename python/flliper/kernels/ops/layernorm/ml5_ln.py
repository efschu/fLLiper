# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (ln1): the SDSA indexer's two
layer norms (``DSAIndexer._ln``: q_norm over the 3072-wide read, k_norm over the 128-wide key) as ONE kernel each.

Measured (a decode profile of the 95B, 22 rounds): torch's chain ``F.layer_norm(x.float(), (D,), w.float(),
b.float(), eps).to(x.dtype)`` is five kernels a norm -- the three float copies (x, weight, bias: the weight and bias copied EVERY call),
vectorized_layer_norm_kernel, the BF16 copy back: q_norm 12.0 us, k_norm 6.4 us, ~8.7 times a round each (8 SDSA layers + the MTP
head's), ~0.16 ms a round in 87 launches.

The kernel: a program a row, the row and the BF16 weight / bias widened through their bits (exact), the mean and the variance in
float32 (two passes over the row in registers), ``(x - mean) * rsqrt(var + eps) * w + b`` in float32, rounded to BF16 (nearest even, as
torch). VALUES: the same float32 arithmetic as torch's chain up to the order of the mean / variance sums (torch: Welford) -- a BF16
result can move by one unit in the last place next to a rounding boundary (named). ``FLLIPER_ML5_LN_FUSED`` (default 1)."""
import os

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover
    _HAVE_TRITON = False

__all__ = ["ln_wanted", "ln_fits", "ln_bf16"]


def ln_wanted() -> bool:
    """``FLLIPER_ML5_LN_FUSED``: 1 (default) = the indexer's norms through :func:`ln_bf16`; 0 = torch's chain."""
    return str(os.environ.get("FLLIPER_ML5_LN_FUSED", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _interp() -> bool:
    return str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")


def ln_fits(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> bool:
    """BF16 rows [M, D] (unit inner stride) with BF16 weight / bias [D] (contiguous), on the card or under the interpreter."""
    if not (_HAVE_TRITON and ln_wanted()):
        return False
    if x.dtype != torch.bfloat16 or x.dim() != 2 or x.stride(-1) != 1 or int(x.shape[0]) == 0:
        return False
    d = int(x.shape[1])
    for t in (w, b):
        if t is None or t.dtype != torch.bfloat16 or t.dim() != 1 or int(t.shape[0]) != d or not t.is_contiguous():
            return False
        if t.device != x.device:
            return False
    return x.is_cuda or _interp()


if _HAVE_TRITON:

    @triton.jit
    def _w(bits):
        return (bits.to(tl.int32) << 16).to(tl.float32, bitcast=True)

    @triton.jit
    def _r(v):
        u = v.to(tl.int32, bitcast=True)
        r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        return tl.where(v != v, 0x7FC0, r).to(tl.int16)

    @triton.jit
    def _ln_kernel(x_ptr, w_ptr, b_ptr, y_ptr, D, stride_x, stride_y, eps, BD: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        o = tl.arange(0, BD)
        m = o < D
        x = _w(tl.load(x_ptr.to(tl.pointer_type(tl.int16)) + row * stride_x + o, mask=m, other=0))
        mean = tl.sum(x, 0) / D
        dx = tl.where(m, x - mean, 0.0)
        var = tl.sum(dx * dx, 0) / D
        w = _w(tl.load(w_ptr.to(tl.pointer_type(tl.int16)) + o, mask=m, other=0))
        b = _w(tl.load(b_ptr.to(tl.pointer_type(tl.int16)) + o, mask=m, other=0))
        y = dx * (1.0 / tl.sqrt(var + eps)) * w + b
        tl.store(y_ptr.to(tl.pointer_type(tl.int16)) + row * stride_y + o, _r(y), mask=m)


def ln_bf16(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    """``F.layer_norm(x.float(), (D,), w.float(), b.float(), eps).to(torch.bfloat16)`` as one kernel (check :func:`ln_fits`)."""
    if not ln_fits(x, w, b):
        raise ValueError(f"ln_bf16: x {tuple(x.shape)} {x.dtype} stride {tuple(x.stride())}, w / b {tuple(w.shape)} {w.dtype}")
    m, d = int(x.shape[0]), int(x.shape[1])
    y = torch.empty((m, d), dtype=torch.bfloat16, device=x.device)
    bd = triton.next_power_of_2(d)
    _ln_kernel[(m,)](x, w, b, y, d, x.stride(0), y.stride(0), float(eps), BD=bd, num_warps=8 if bd >= 2048 else 4)
    return y
