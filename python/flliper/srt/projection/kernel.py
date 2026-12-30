# SPDX-License-Identifier: Apache-2.0
"""One rank-1 projection of a layer's attention output, in place, one program per row.

    y <- y - gain * scale[row // rows_per_seat] * (y . d) * d

``scale`` is DATA on the device (one float per seat, or one for a whole prompt pass), so a recorded graph never bakes a request's strength.
``scale == 0`` leaves the row bit-identical (``y - 0 * x`` in FP32, cast back to the row's own dtype).

Pattern: ``layers/elementwise.py`` ``_fused_gate_sigmoid_mul_add_kernel`` (one program per row: a dot product, then an axpy over the same row).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flliper.srt.utils import is_hip

_is_hip = is_hip()


@triton.jit
def _project_rows_kernel(
    y_ptr,  # [rows, hidden_dim]
    direction_ptr,  # [hidden_dim], FP32, unit length
    scale_ptr,  # [seats], FP32
    gain,
    rows_per_seat,
    stride_row,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim

    strength = gain * tl.load(scale_ptr + pid // rows_per_seat)
    d = tl.load(direction_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + pid * stride_row + offsets, mask=mask, other=0.0).to(tl.float32)
    y = y - strength * tl.sum(y * d, axis=0) * d
    tl.store(y_ptr + pid * stride_row + offsets, y, mask=mask)


def project_rows_reference(y: torch.Tensor, direction: torch.Tensor, scale: torch.Tensor, gain: float, rows_per_seat: int) -> torch.Tensor:
    """The same formula in plain torch (host tensors, and the reference of the kernel's test). In place."""
    rows = int(y.shape[0])
    seat = torch.arange(rows, device=y.device) // int(rows_per_seat)
    f = y.to(torch.float32)
    coef = (f @ direction) * scale[seat] * float(gain)
    y.copy_(torch.where(coef[:, None] == 0, f, f - coef[:, None] * direction[None, :]))
    return y


def project_rows_(y: torch.Tensor, direction: torch.Tensor, scale: torch.Tensor, gain: float, rows_per_seat: int) -> torch.Tensor:
    """In place on ``y`` ([rows, hidden]); returns ``y``."""
    if y.dim() != 2 or direction.dtype != torch.float32 or scale.dtype != torch.float32 or int(direction.shape[0]) != int(y.shape[1]):
        raise ValueError(f"projection: rows {tuple(y.shape)} {y.dtype}, direction {tuple(direction.shape)} {direction.dtype}, scale {scale.dtype}")
    rows, hidden = int(y.shape[0]), int(y.shape[1])
    if rows == 0:
        return y
    if not y.is_cuda or int(y.stride(1)) != 1:
        return project_rows_reference(y, direction, scale, gain, rows_per_seat)
    block = triton.next_power_of_2(hidden)
    warps = max(4, min(triton.next_power_of_2(triton.cdiv(hidden, 256)), 16 if _is_hip else 32))
    if rows >= 1024:
        warps = min(warps, 8)
    _project_rows_kernel[(rows,)](y, direction, scale, float(gain), int(rows_per_seat), int(y.stride(0)), hidden_dim=hidden, BLOCK_SIZE=block,
                                  num_warps=warps)
    return y
