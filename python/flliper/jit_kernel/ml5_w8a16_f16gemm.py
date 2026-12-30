# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100, prefill): the MXFP8 projections (ml5_mxfp8.MxView: E4M3 codes + UE8M0 scales a 32-block in the 128x4 blocked layout) x the
BF16 rows of a PREFILL pass with the tensor cores adding in FP16 -- twice the rate of the FP32 sums cuBLASLt's BF16 GEMM uses on a GeForce 5090 --
and the partial sums folded into FP32 every :data:`FOLD` K values: csrc/gemm/ml5_w8a16_f16gemm.cuh (the frame ADAPTED from NInfer's bulk-copy FP8
GEMM, Apache-2.0, as Basalt v0.10.0 carries it; what differs stands there). The decode window never comes here (ml5_w8a16_mmv: FP32 sums).

TWO WAYS (``fold``): an FP16 fold as described here, or :data:`HALVES` -- every BF16 activation (8 significant bits) as the sum of two E4M3 numbers of 4 bits
under a power of two a run of 32 values, both multiplied with the weights as stored by the block-scaled FP8 instruction (as fast, two of them, as one FP16
product with FP16 sums) into the same FP32 sums: exact products, no FP16 rounding, no overflow, no second pass. The sum IS the activation for every
value down to 2^-13 of its run's largest; below it is off by at most 2^-21 of that largest one (:func:`halves_ref` is the rule in torch).

VALUES (FP16): a row's power of two makes |x| < 2, the matrix's largest block scale makes |w| <= 448, both exact in FP16; at most 64 products a partial
sum: |sum| <= 57344 < 65504 whatever the activations (:func:`bound` names a matrix's own largest). A block that meets a non-finite sum all the
same is computed again with FP32 sums by the kernel itself and counted. The price against FP32 sums is the FP16 rounding of the partial sums.

MEMORY: the activations' FP16 copy lives in the prefill's booked unpack scratch (ml5_mxfp8.w16_scratch_*), a launch's rows at a time; the weights
are read as they are stored (no unpacked copy)."""
from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, get_jit_cuda_arch, load_jit, override_jit_cuda_arch

if TYPE_CHECKING:
    from tvm_ffi.module import Module

#: a block of the kernel: activation rows, weight rows, K values a stage
TILE = 128
#: the FP16 folds the source builds and the one the prefill takes; HALVES: the way without FP16 sums (csrc/gemm/ml5_w8a16_f16gemm.cuh ML5_F16_FOLDS names
#: FOLDS + (HALVES,))
FOLDS = (64, 32, 16)
FOLD = 64
HALVES = 0
#: FP16's largest value
F16_MAX = 65504.0


@cache_once_per_arch
def _jit_module() -> "Module":
    # the block-scaled FP8 instruction of the halves needs the architecture-specific target (sm_120a; PTX manual, mma, Target ISA Notes)
    a = get_jit_cuda_arch()
    with override_jit_cuda_arch(a.major, a.minor, "a"):
        return load_jit("ml5_w8a16_f16gemm", cuda_files=["gemm/ml5_w8a16_f16gemm.cuh"], cuda_wrappers=[("ml5_w8a16_f16gemm", "ml5_w8a16_f16gemm")])


def unfit_device(device: torch.device) -> Optional[str]:
    """Why the kernel cannot run on ``device`` (None = it can)."""
    if device.type != "cuda":
        return f"device {device} (CUDA only)"
    major, minor = torch.cuda.get_device_capability(device)
    if major < 10:
        return f"compute capability {major}.{minor} (built and measured for 12.0)"
    return None


def unfit(x: torch.Tensor, codes: torch.Tensor, sw: torch.Tensor, scratch_bytes: int) -> Optional[str]:
    """Why :func:`gemm` cannot take ``x`` [M, K] (BF16) against ``codes`` [N, K] with a scratch of ``scratch_bytes`` (None = it can)."""
    n, k = int(codes.shape[0]), int(codes.shape[1])
    if n % TILE or k % TILE:
        return f"[{n} x {k}] off the {TILE} grid"
    if x.dtype != torch.bfloat16 or x.dim() != 2 or x.stride(1) != 1 or not codes.is_contiguous() or not sw.is_contiguous():
        return "operands with gaps"
    if (int(x.data_ptr()) | 2 * int(x.stride(0)) | int(codes.data_ptr()) | int(sw.data_ptr())) % 16:
        return "rows off the 16-byte grid"
    if TILE * row_bytes(k) > scratch_bytes:
        return f"a scratch of {scratch_bytes} B (one tile of K={k} needs {TILE * row_bytes(k)})"
    return None


def row_bytes(k: int) -> int:
    """Scratch bytes an activation row takes, either way: 2 bytes a value, then its scales (FP16: one FP32; the halves: one byte a run of 32)."""
    return 2 * k + max(4, k // 32)


@functools.lru_cache(maxsize=4096)
def chunk_rows(m: int, n: int, k: int, scratch_bytes: int, sms: int) -> int:
    """Activation rows a launch, whole tiles whose FP16 copy fits the scratch: a block holds one SM for all of K, so the card's time is the number of
    full or partial WAVES of ``sms`` blocks over all launches -- the fewest waves win, then the fewest launches."""
    r, t = n // TILE, -(-m // TILE)
    top = max(1, min(t, scratch_bytes // (TILE * row_bytes(k))))

    def cost(c: int):
        return (t // c) * -(-(r * c) // sms) + -(-(r * (t % c)) // sms), -(-t // c)

    return TILE * min(range(1, top + 1), key=cost)


@cache_once_per_arch
def _sms() -> int:
    return int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)


def gemm(x: torch.Tensor, codes: torch.Tensor, sw: torch.Tensor, sref: int, scratch: torch.Tensor, counts: torch.Tensor, fold: int = FOLD,
         chunk: Optional[int] = None) -> torch.Tensor:
    """``x`` [M, K] BF16 x the MXFP8 weight (``codes`` uint8 [N, K], ``sw`` its blocked scale bytes, ``sref`` the largest of them) -> [M, N] BF16.
    ``scratch``: a flat tensor on the card, used behind everything queued on the current stream; ``counts``: two int32, [0] blocks the kernel
    computed again with FP32 sums, [1] those whose activations were not finite (:data:`HALVES`: the rows with such activations, their outputs NaN)."""
    m, n, k = int(x.shape[0]), int(codes.shape[0]), int(codes.shape[1])
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    c = chunk_rows(m, n, k, int(scratch.numel()) * scratch.element_size(), _sms()) if chunk is None else int(chunk)
    _jit_module().ml5_w8a16_f16gemm(codes, sw, x, y, scratch, counts, int(sref), int(fold), c)
    return y


@torch.no_grad()
def halves_ref(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The kernel's rule in torch: ``x`` [M, K] BF16 -> (hi codes, lo codes: uint8 [M, K] E4M3, scale bytes uint8 [M, K / 32]): x = (hi + lo / 16) * 2^(S - 127)."""
    m, k = int(x.shape[0]), int(x.shape[1])
    b = x.to(torch.float32).view(m, k // 32, 32)
    field = ((x.contiguous().view(torch.int16).to(torch.int32) & 0x7FFF) >> 7).view(m, k // 32, 32).amax(-1)
    e = torch.where(field == 0, 134, torch.where(field == 255, 254, field.clamp_min(11)))
    v = b * torch.pow(torch.tensor(2.0, dtype=torch.float64), (134 - e).double()).float()[..., None]
    hi = v.clamp(-448, 448).to(torch.float8_e4m3fn)
    lo = ((v - hi.float()) * 16).clamp(-448, 448).to(torch.float8_e4m3fn)
    return hi.view(torch.uint8).view(m, k), lo.view(torch.uint8).view(m, k), torch.where(field == 255, 255, e - 7).to(torch.uint8)


@torch.no_grad()
def halves_value(hi: torch.Tensor, lo: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """The value two halves stand for, float64 [M, K]."""
    v = hi.view(torch.float8_e4m3fn).double() + lo.view(torch.float8_e4m3fn).double() / 16
    p = torch.where(s == 255, float("nan"), torch.pow(torch.tensor(2.0, dtype=torch.float64), s.double() - 127))
    return (v.view(*s.shape, 32) * p[..., None]).view(hi.shape)


@torch.no_grad()
def bound(codes: torch.Tensor, sbytes: torch.Tensor, sref: int, fold: int = FOLD, rows: int = 2048) -> float:
    """The largest FP16 partial sum ANY activations can make with this matrix: 2 * max over its rows and fold windows of the sum of |w| (``sbytes``:
    the scale bytes [N, K / 32] in reading order). Below :data:`F16_MAX` by construction for ``fold`` <= 64; the boot names it a projection."""
    from flliper.srt.models.ml5_mxfp8 import dequant_mxfp8

    best = 0.0
    k = int(codes.shape[1])
    for r in range(0, int(codes.shape[0]), rows):
        w = dequant_mxfp8(codes[r:r + rows], sbytes[r:r + rows], torch.float32).abs_()
        best = max(best, float(w.view(-1, k // fold, fold).sum(-1).max()))
    return 2.0 * best * 2.0 ** (127 - int(sref))
