# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-DRAFT-VOCAB): the LISTED rows of a BF16 weight [N, K] x at most 64 BF16 rows, read in place, and every other row for those activation rows whose byte on the card asks for it --
csrc/gemm/bf16_rows_picked.cuh, adapted from bf16_rows.cuh of this repository (its mechanism is Basalt v0.10.0's, MIT). Values: exact products, fp32 sums, one BF16 rounding, as cuBLAS."""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from flliper.jit_kernel import bf16_rows as _all
from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

ROWS_MAX, SPAN = _all.ROWS_MAX, _all.SPAN
#: weight rows the longest row tile holds: the list and the rows behind it come in multiples of this
TILE = 64
Config = Tuple[int, int, int, int]
#: (CT, RT, KW, XS), as bf16_rows.VARIANTS; the source builds the same list (BF16_PICKED_VARIANTS). By rows, the likeliest first (card check of the whole head, 23.12.2026)
BY_ROWS = {8: ((1, 1, 20, 16), (1, 2, 10, 16), (1, 4, 5, 16), (1, 1, 10, 16)), 16: ((2, 1, 20, 16), (2, 1, 10, 16), (2, 2, 5, 16)), 32: ((4, 1, 20, 8), (4, 2, 5, 8), (4, 2, 10, 8)),
           64: ((8, 4, 2, 8), (8, 2, 4, 8), (8, 2, 5, 8))}
VARIANTS: Tuple[Config, ...] = tuple(sorted({c for v in BY_ROWS.values() for c in v}))


@cache_once_per_arch
def _jit_module() -> "Module":
    return load_jit("bf16_rows_picked", cuda_files=["gemm/bf16_rows_picked.cuh"], cuda_wrappers=[("bf16_rows_picked", "bf16_rows_picked")])


def unfit_device(device: torch.device) -> Optional[str]:
    return _all.unfit_device(device)


def fits(x: torch.Tensor, w: torch.Tensor, order: torch.Tensor, listed: int) -> bool:
    """Can :func:`mm` take these: BF16 both, whole spans, rows on 32-byte lines, the list and all rows in whole tiles?"""
    return (_all.fits(x, w[: int(w.shape[0]) // 16 * 16]) and order.dtype == torch.int32 and order.dim() == 1 and int(order.shape[0]) % TILE == 0 and int(listed) % TILE == 0
            and TILE <= int(listed) <= int(order.shape[0]))


def candidates(m: int, k: int) -> List[Config]:
    """The variants worth a race for ``m`` rows, the likeliest first: those of its own tile and, above 8 rows, the narrower ones that read the weight twice."""
    spans, bucket = int(k) // SPAN, next(b for b in (8, 16, 32, 64) if int(m) <= b)
    own = [c for c in BY_ROWS[bucket] if c[2] <= spans]
    return own + ([c for c in BY_ROWS[bucket // 2] if c[2] <= spans][:1] if bucket > 8 else [])


def mm(x: torch.Tensor, w: torch.Tensor, order: torch.Tensor, whole: torch.Tensor, listed: int, cfg: Config) -> torch.Tensor:
    """``x`` [M <= 64, K] BF16 against the rows ``order`` [N'] int32 of ``w`` [N, K] BF16 -> [M, N'] BF16: the first ``listed`` columns, the others for the rows whose byte in ``whole`` [>= M] uint8 is not 0,
    else -inf."""
    y = torch.empty((int(x.shape[0]), int(order.shape[0])), dtype=torch.bfloat16, device=x.device)
    _jit_module().bf16_rows_picked(w, x, y, order, whole, int(listed), *(int(v) for v in cfg))
    return y
