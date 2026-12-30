# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100 W8A16; the decode window's W8A16 product at W8A8's level): the MXFP8 projections (ml5_mxfp8.MxView: E4M3
codes + UE8M0 scales a 32-block in the 128x4 blocked layout) x at most 64 BF16 rows, the weights streamed from memory straight into registers --
csrc/gemm/ml5_w8a16_mmv.cuh, ADAPTED from Basalt v0.10.0 src/kernels/cuda/native_mmvq_mx.cu (MIT): the mechanism and what differs stand there.

A block takes 16 RT weight rows, its RT x KW warps the K spans of 128 values in turn; CT column tiles of 8 activation rows a block
(M <= 8 CT in one block, more in further ones); XS the K values an activation load brings. :func:`config` picks the variant by the rows and the
shape; the bench it is taken from is named there. No workspace: the partial sums live in shared memory. VALUES: the exact BF16 value of every
scaled code, exact products, fp32 sums, one BF16 rounding -- the arithmetic of kernels.ops.gemm.ml5_w8a16, another order of the sums."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

#: the decode window's rows (ml5_mxfp8.decode_rows_max)
ROWS_MAX = 64
SPAN = 128                       # K values of a warp's step
#: the largest scale byte whose block decodes exactly (2^(S - 7) a finite BF16): magnitudes up to 448 * 2^7 a block
SCALE_BYTE_MAX = 134
#: the variants (CT, RT, KW, XS) the source builds (csrc/gemm/ml5_w8a16_mmv.cuh ML5_MMV_VARIANTS, the same list)
VARIANTS = ((1, 1, 4, 32), (1, 1, 8, 32), (1, 1, 12, 32), (1, 1, 24, 32), (2, 1, 12, 32), (2, 2, 4, 32), (2, 2, 8, 32), (2, 4, 2, 32),
            (4, 1, 12, 16), (4, 1, 16, 8), (4, 2, 8, 16), (4, 8, 2, 16), (8, 2, 4, 8))


@cache_once_per_arch
def _jit_module() -> "Module":
    return load_jit("ml5_w8a16_mmv", cuda_files=["gemm/ml5_w8a16_mmv.cuh"], cuda_wrappers=[("ml5_w8a16_mmv", "ml5_w8a16_mmv")])


def unfit_device(device: torch.device) -> Optional[str]:
    """Why the kernel cannot run on ``device`` (None = it can)."""
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    major, minor = torch.cuda.get_device_capability(device)
    if major < 10:
        return f"compute capability {major}.{minor} (the 256-bit loads need 10.0+)"
    return None


def fits(x: torch.Tensor, codes: torch.Tensor) -> bool:
    """Can :func:`mmv` take ``x`` [M <= 64, K] (BF16) against ``codes`` [N, K]: whole spans, whole 16-row tiles, rows aligned to 32 bytes?"""
    return (x.dtype == torch.bfloat16 and x.dim() == 2 and 1 <= int(x.shape[0]) <= ROWS_MAX and x.stride(1) == 1 and codes.stride(1) == 1
            and int(x.shape[1]) == int(codes.shape[1]) and int(codes.shape[1]) % SPAN == 0 and int(codes.shape[0]) % 32 == 0
            and (int(x.data_ptr()) | 2 * int(x.stride(0)) | int(codes.data_ptr()) | int(codes.stride(0))) % 32 == 0)


def config(m: int, n: int, k: int) -> Tuple[int, int, int, int]:
    """(CT, RT, KW, XS) for ``m`` activation rows of an [n, k] weight -- the fastest measured variant (or one within 4 % of it) of the cold benches
    on the 5090, karte/v100/mxfp8-bench/out_w16b_1222_072225 and, for 16 and 32 rows, out_w16d_1222_081622 (22.12., >= 512 MB of
    different weights a replay; 64 rows: the first one only):

      * <= 8 rows the weights' stream decides: few warps a block where the rows fill the card (n >= 8192: 4), all K spans at once where they do
        not (n <= 1024: 24), the head's 262144 rows in long blocks (24), long K 12 warps;
      * 16 .. 64 rows the activations' re-reads decide: row tiles of one block share them through the SM's L1, and a load of 16 values beats two of 8
        (gdp_in at 32 rows: 98 us with one row tile a block, 57 with two, 44 with four, 41.5 with eight; W8A8: 37.1). A start span rotated from block
        to block and evict-first weight loads changed nothing beyond the noise (window 2)."""
    spans = k // SPAN
    if m <= 8:
        kw = 24 if n >= 65536 or n <= 1024 else 4 if n >= 8192 else 12 if spans >= 48 else 8
        return 1, 1, next(w for w in (24, 12, 8, 4) if w <= max(4, min(kw, spans))), 32
    if m <= 16:
        if n <= 1024:
            return 2, 1, 12, 32
        return (2, 4, 2, 32) if 8192 <= n < 65536 else (2, 2, (8 if n >= 65536 or spans >= 32 else 4), 32)
    if m <= 32:
        if n <= 1024:
            return 4, 1, 12, 16
        return (4, 8, 2, 16) if n >= 8192 else (4, 2, 8, 16)
    return (4, 1, 16, 8) if n <= 1024 else (8, 2, 4, 8)


def mmv(x: torch.Tensor, codes: torch.Tensor, sw: torch.Tensor, cfg: Optional[Tuple[int, int, int, int]] = None) -> torch.Tensor:
    """``x`` [M <= 64, K] BF16 x the MXFP8 weight (``codes`` uint8 [N, K], ``sw`` its blocked scale bytes) -> [M, N] BF16."""
    m, n, k = int(x.shape[0]), int(codes.shape[0]), int(codes.shape[1])
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _jit_module().ml5_w8a16_mmv(codes, sw, x, y, *(config(m, n, k) if cfg is None else tuple(int(v) for v in cfg)))
    return y
