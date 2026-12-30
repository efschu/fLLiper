# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (v100 r3, main): ``a.float() + b.float()`` as ONE kernel (Mistral Large 5's MoE update:
the latent-up product plus the shared expert, both in the model dtype, the sum in float32 for the residual write) -- for the three of the
torch chain (two float copies and the add: 0.12 ms a decode round, karte/v100/glue-1220). The same bits: the widening is exact and the one
float32 addition rounds as torch's does (IEEE, round to nearest even)."""
import torch
import triton
import triton.language as tl

__all__ = ["add_f32"]

_BLOCK = 1024


@triton.jit
def _add_f32_kernel(out_ptr, a_ptr, b_ptr, n_ele, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_ele
    a = tl.load(a_ptr + offs, mask=mask).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask).to(tl.float32)
    tl.store(out_ptr + offs, a + b, mask=mask)


def add_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a.float() + b.float()`` into a new float32 tensor shaped like ``a`` (both contiguous, the same shape, on one CUDA device)."""
    if a.shape != b.shape or not (a.is_contiguous() and b.is_contiguous()):
        raise ValueError(f"add_f32: a {tuple(a.shape)} contiguous={a.is_contiguous()} against b {tuple(b.shape)} "
                         f"contiguous={b.is_contiguous()}")
    out = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    n = int(a.numel())
    if n:
        _add_f32_kernel[(triton.cdiv(n, _BLOCK),)](out, a, b, n, BLOCK_SIZE=_BLOCK, num_warps=4)
    return out
