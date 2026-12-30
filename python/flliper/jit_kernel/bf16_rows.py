# SPDX-License-Identifier: Apache-2.0
"""pd-v100 1223: a BF16 weight [N, K] x at most 64 BF16 rows, the weight streamed from memory straight into registers -- csrc/gemm/bf16_rows.cuh, the mechanism of ml5_w8a16_mmv.cuh (itself from Basalt v0.10.0,
MIT) on a weight that needs no decoding. For the BF16 matrices of a decode round and the head: cuBLAS reads them at 860-1 470 GB/s, our Triton split-K kernel at 720-1 400 (FORMHP-BF16-GEMV, start 11b), of
1 792. Values: exact products, fp32 sums, one BF16 rounding -- cuBLAS's arithmetic, another order of the sums. No workspace."""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

ROWS_MAX, SPAN = 64, 128
Config = Tuple[int, int, int, int]
#: (CT, RT, KW, XS) = (column tiles of 8 rows a block, row tiles of 16 weight rows, K warps a row tile, K values an activation load brings): what the source builds (BF16_ROWS_VARIANTS, the same list)
VARIANTS: Tuple[Config, ...] = (
    (1, 1, 4, 16), (1, 1, 5, 16), (1, 1, 8, 16), (1, 1, 10, 16), (1, 1, 12, 16), (1, 1, 16, 16), (1, 1, 20, 16), (1, 1, 24, 16), (1, 2, 4, 16), (1, 2, 5, 16), (1, 2, 10, 16), (1, 4, 5, 16),
    (2, 1, 5, 16), (2, 1, 10, 16), (2, 1, 20, 16), (2, 2, 4, 16), (2, 2, 5, 16), (4, 1, 5, 8), (4, 1, 10, 8), (4, 1, 20, 8), (4, 2, 4, 8), (4, 2, 5, 8), (4, 2, 10, 8), (8, 1, 10, 8),
    (8, 2, 4, 8), (8, 2, 5, 8), (8, 4, 2, 8))


@cache_once_per_arch
def _jit_module() -> "Module":
    return load_jit("bf16_rows", cuda_files=["gemm/bf16_rows.cuh"], cuda_wrappers=[("bf16_rows", "bf16_rows")])


def unfit_device(device: torch.device) -> Optional[str]:
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    major, minor = torch.cuda.get_device_capability(device)
    return None if major >= 10 else f"compute capability {major}.{minor} (the 256-bit loads need 10.0+)"


def fits(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Can :func:`mm` take ``x`` [M <= 64, K] against ``w`` [N, K]: BF16 both, whole spans, whole 16-row tiles, rows on 32-byte lines?"""
    return (x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.dim() == 2 and w.dim() == 2 and 1 <= int(x.shape[0]) <= ROWS_MAX and x.stride(1) == 1 and w.stride(1) == 1
            and int(x.shape[1]) == int(w.shape[1]) and int(w.shape[1]) % SPAN == 0 and int(w.shape[0]) % 16 == 0
            and (int(x.data_ptr()) | 2 * int(x.stride(0)) | int(w.data_ptr()) | 2 * int(w.stride(0))) % 32 == 0)


def candidates(m: int, n: int, k: int) -> List[Config]:
    """The built variants worth a race for ``m`` rows of an [n, k] weight: its rows fill whole tiles, no warp without a span, at most two columns of blocks, not twice the rows it needs."""
    spans = k // SPAN
    return [c for c in VARIANTS if n % (16 * c[1]) == 0 and c[2] <= spans and (m + 8 * c[0] - 1) // (8 * c[0]) <= 2 and (c[0] == 1 or 8 * c[0] < 2 * m)]


#: the order of the tries above 8 rows (card check 23.12. at 64 rows; 16 and 32 rows: the next check's table)
_ORDER = {16: ((2, 1, 20, 16), (1, 1, 20, 16), (2, 1, 10, 16), (2, 2, 5, 16)), 32: ((4, 1, 20, 8), (4, 2, 5, 8), (2, 1, 20, 16), (4, 2, 10, 8)), 64: ((8, 4, 2, 8), (4, 2, 5, 8), (4, 1, 20, 8), (8, 2, 4, 8))}


def preferred(m: int, n: int, k: int) -> List[Config]:
    """:func:`candidates`, the likeliest first. Up to 8 rows (card check 23.12., 12 shapes): one row tile a block and as many warps as the K spans divide into, up to 24, was the fastest or within 1 % of it."""
    spans, order = k // SPAN, next((_ORDER[b] for b in (16, 32, 64) if m <= b), ()) if m > 8 else ()
    return sorted(candidates(m, n, k), key=lambda c: (order.index(c) if c in order else len(order), spans % c[2] != 0, -c[1] * c[2], c[1], c))


def mm(x: torch.Tensor, w: torch.Tensor, cfg: Config) -> torch.Tensor:
    """``x`` [M <= 64, K] BF16 x ``w`` [N, K] BF16 -> [M, N] BF16 (``F.linear(x, w)``)."""
    y = torch.empty((int(x.shape[0]), int(w.shape[0])), dtype=torch.bfloat16, device=x.device)
    _jit_module().bf16_rows(w, x, y, *(int(v) for v in cfg))
    return y
