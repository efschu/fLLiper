# SPDX-License-Identifier: Apache-2.0
"""pd-v100 1223 (the drafter's own weights may be 8 bit with a fine scale, activations stay 16 bit): an int8 weight with one FP16 scale per 32 values of a row x BF16 rows -> BF16 rows, for the few
rows of a draft -- csrc/gemm/q8g32_rows.cuh, ADAPTED from Basalt v0.10.0 src/kernels/cuda/q8_mma.cu (MIT), itself from NInfer's Q8G32 x A16 kernels (Apache-2.0); what is ours stands there.

Two shapes of it: SLICED = (tokens a block, K warps, scales staged): a block owns 16 weight rows and streams them once for its tokens, for up to 64 tokens; TILES = (weight rows, tokens, K a tile) for
more. The codes are exact in BF16, the products and the groups' scales in FP32, one BF16 rounding at the end. No workspace, no repack: codes [N, K] and scales [N, K / 32] as they are loaded."""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

GROUP = 32
#: what the source builds (Q8G32_SLICED_VARIANTS / Q8G32_TILE_VARIANTS, the same lists): (tokens a block, K warps, scales staged) and (weight rows, tokens, K)
SLICED = ((8, 4, 1), (8, 8, 0), (8, 8, 1), (8, 16, 1), (16, 4, 1), (16, 8, 1), (16, 16, 1), (24, 8, 1), (32, 4, 1), (32, 8, 1), (40, 4, 1), (48, 4, 1), (64, 4, 1))
TILES = ((32, 64, 64), (64, 64, 64), (64, 128, 64), (64, 64, 128))
Config = Tuple[int, int, int, int]                                        # (0 = sliced / 1 = tiles, a, b, c)


@cache_once_per_arch
def _jit_module() -> "Module":
    return load_jit("q8g32_rows", cuda_files=["gemm/q8g32_rows.cuh"], cuda_wrappers=[("q8g32_rows", "q8g32_rows")])


def unfit(n: int, k: int) -> Optional[str]:
    """Why an [n, k] weight has no variant here (None = it has one at every number of rows)."""
    if n % 16 or k % 256:
        return f"[{n}, {k}]: whole 16-row tiles and K a multiple of 256 (the narrowest K group)"
    return None


def candidates(t: int, n: int, k: int) -> List[Config]:
    """Every built variant that takes ``t`` rows of an [n, k] weight in at most two columns of blocks -- what a bench compares."""
    out: List[Config] = [(0, c, w, s) for c, w, s in SLICED if k % (64 * w) == 0 and (t + c - 1) // c <= 2 and (c <= 8 or c < 2 * t)]
    return out + ([(1, *v) for v in TILES] if t > 16 else [])


#: (n, k) -> the fastest variant at up to 8 / 16 / 32 / 64 rows: the Qwen's drafter on the RTX 5090, L2-cold (card check 23.12.; the tiles took their scale before the product then)
MEASURED = {(6144, 2560): ((0, 8, 4, 1), (0, 16, 4, 1), (0, 32, 4, 1), (1, 32, 64, 64)), (2560, 4096): ((0, 8, 16, 1), (0, 16, 8, 1), (0, 32, 4, 1), (0, 32, 4, 1)),
            (15360, 2560): ((0, 8, 8, 1), (0, 16, 4, 1), (0, 32, 4, 1), (1, 64, 64, 64)), (2560, 7680): ((0, 8, 8, 1), (0, 16, 8, 1), (0, 32, 4, 1), (0, 32, 4, 1)),
            (640, 2560): ((0, 8, 8, 1), (0, 8, 8, 1), (0, 16, 8, 1), (0, 32, 4, 1))}


def config(t: int, n: int, k: int) -> Config:
    """The variant for ``t`` rows of an [n, k] weight: what the card measured for the drafter's shapes, else NInfer's tables for its own on the RTX 5090 (Basalt q8_mma.cu: split_small, swiglu_small, add_small,
    fc_small) with the widest K group that fills this K."""
    if t <= 64 and (n, k) in MEASURED:
        return MEASURED[(n, k)][0 if t <= 8 else 1 if t <= 16 else 2 if t <= 32 else 3]
    wide = 16 if k % 1024 == 0 and k <= 4096 else 8 if k % 512 == 0 else 4
    if t <= 8:
        return 0, 8, wide, 1
    if t <= 16:
        return 0, 16, min(wide, 16 if t <= 12 else 8), 1
    if t <= 32:
        return 0, 32, min(wide, 8), 1
    if t <= 48:
        return 0, 48, 4, 1
    return (0, 64, 4, 1) if t <= 64 and n < 8192 else (1, 32, 64, 64) if t <= 256 else (1, 64, 128, 64)


def mm(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, cfg: Optional[Config] = None) -> torch.Tensor:
    """``x`` [T, K] BF16 (rows on 16-byte lines) x (codes int8 [N, K], scales FP16 [N, K / 32]) -> [T, N] BF16."""
    t, n, k = int(x.shape[0]), int(codes.shape[0]), int(codes.shape[1])
    y = torch.empty((t, n), dtype=torch.bfloat16, device=x.device)
    _jit_module().q8g32_rows(codes, scales, x, y, *(config(t, n, k) if cfg is None else tuple(int(v) for v in cfg)))
    return y


def quantize(w: torch.Tensor, chunk_rows: int = 8192) -> Tuple[torch.Tensor, torch.Tensor]:
    """A float [N, K] weight -> (int8 codes [N, K], FP16 scales [N, K / 32]): symmetric, scale = the group's largest magnitude / 127 as FP16 stores it, the codes rounded against the STORED scale."""
    n, k = w.shape
    if k % GROUP:
        raise ValueError(f"q8g32: K = {k} is no multiple of {GROUP}")
    codes, scales = torch.empty((n, k), dtype=torch.int8, device=w.device), torch.empty((n, k // GROUP), dtype=torch.float16, device=w.device)
    for r0 in range(0, n, chunk_rows):
        g = w[r0: r0 + chunk_rows].to(torch.float32).reshape(-1, k // GROUP, GROUP)
        top = g.abs().amax(dim=-1)
        s = (top / 127.0).to(torch.float16)
        s = (s.view(torch.int16) + (s.to(torch.float32) * 127.5 < top).to(torch.int16)).view(torch.float16)      # FP16 rounded it down too far (tiny weights: its steps are coarse there): the next one up
        f = s.to(torch.float32).unsqueeze(-1)
        q = torch.where(f > 0, torch.round(g / f.clamp_min(1e-30)), torch.zeros_like(g)).clamp_(-127, 127)
        codes[r0: r0 + chunk_rows].copy_(q.reshape(-1, k).to(torch.int8))
        scales[r0: r0 + chunk_rows].copy_(s)
    return codes, scales


def dequantize(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The FP32 weight the kernel multiplies by, exactly."""
    n, k = codes.shape
    return (codes.to(torch.float32).reshape(n, k // GROUP, GROUP) * scales.to(torch.float32).unsqueeze(-1)).reshape(n, k)
