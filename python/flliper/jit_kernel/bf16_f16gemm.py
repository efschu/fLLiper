# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-DENSE-H): a prompt pass's dense product, BF16 rows x BF16 weights, with FP16 sums folded into FP32 (csrc/gemm/bf16_f16gemm.cuh says how, why, and whose frame it is)."""
from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

TILE, KS = 128, 64
FOLDS = (64, 128, 256)
FOLD = 128
F16_MAX = 65504.0


@cache_once_per_arch
def _jit_module() -> "Module":
    return load_jit("bf16_f16gemm", cuda_files=["gemm/bf16_f16gemm.cuh"], cuda_wrappers=[("bf16_f16gemm", "bf16_f16gemm")])


def scratch_bytes(rows: int, k: int) -> int:
    """The rows as FP16 and a scale each."""
    return int(rows) * (2 * int(k) + 4)


def unfit(device: torch.device, n: int, k: int, wmax: float, fold: int = FOLD) -> Optional[str]:
    """Why a weight [n, k] with the largest magnitude ``wmax`` cannot be multiplied this way on ``device`` (None = it can)."""
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    if int(n) % TILE or int(k) % KS or int(n) <= 0 or int(k) <= 0:
        return f"[{n} x {k}] off the {TILE} x {KS} grid"
    if not float(wmax) * 2.0 * int(fold) < F16_MAX:                      # (NaN: refused too)
        return f"a weight of {wmax:.3g}: {fold} products could leave FP16's range"
    major, minor = torch.cuda.get_device_capability(device)
    if major < 12:
        return f"compute capability {major}.{minor} (built and measured for 12.0)"
    return None


@functools.lru_cache(maxsize=None)
def _sms(index: int) -> int:
    return int(torch.cuda.get_device_properties(index).multi_processor_count)


def gemm_into(x: torch.Tensor, w: torch.Tensor, wmax: float, y: torch.Tensor, scratch: torch.Tensor, fold: int = FOLD, sms: Optional[int] = None) -> torch.Tensor:
    """``y`` [M, N] = ``x`` [M, K] x ``w`` [N, K]^T, all BF16; ``scratch``: a flat tensor on the card of :func:`scratch_bytes`, used behind everything queued on the current stream."""
    if int(x.shape[0]):
        _jit_module().bf16_f16gemm(w, x, y, scratch, float(wmax), int(fold), int(sms or _sms(x.device.index or 0)))
    return y
