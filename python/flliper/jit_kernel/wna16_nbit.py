"""desk/wna16-nbit-native-1030: CUDA GEMV / dequant for N-bit (1..8) compressed-tensors DENSE-bitstream weights, read exactly
as they sit in the checkpoint (``csrc/gemm/wna16_nbit.cuh``). Decode multiplies with the exact checkpoint weight values
(fp32 accumulation); prefill dequantizes one RNE rounding of the exact product into a transient and multiplies with cuBLAS.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SCALE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_ACT_DTYPES = (torch.float16, torch.bfloat16)


@cache_once_per_arch
def _module(bits: int, act_dtype: torch.dtype, scale_dtype: torch.dtype) -> Module:
    args = make_cpp_args(bits, act_dtype, scale_dtype)
    return load_jit(
        "wna16_nbit",
        *args,
        cuda_files=["gemm/wna16_nbit.cuh"],
        cuda_wrappers=[
            ("gemv", f"wna16_nbit_gemv<{args}>"),
            ("mma", f"wna16_nbit_mma<{args}>"),
            ("dequant", f"wna16_nbit_dequant<{args}>"),
        ],
        extra_cuda_cflags=["-lineinfo"],
    )


def supported(x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, bits: int, k: int, group: int) -> bool:
    """Shapes and dtypes the CUDA kernels take (dense bitstream, K and group multiples of 32, 16-byte aligned rows)."""
    return (
        x.is_cuda
        and 1 <= bits <= 8
        and x.dtype in _ACT_DTYPES
        and scale.dtype in _SCALE_DTYPES
        and k % 32 == 0
        and group % 32 == 0
        and w.dtype == torch.int32
        and w.dim() == 2
        and w.stride(1) == 1
        and w.shape[1] * 32 == k * bits
        and scale.stride(1) == 1
    )


def gemv(
    x2: torch.Tensor,
    w: torch.Tensor,
    scale: torch.Tensor,
    *,
    bits: int,
    group: int,
    zero_point: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """out [M, N] = x2 [M, K] @ W.T, W = (code - zero) * scale exactly; x2 rows contiguous and 16-byte aligned."""
    m, n = x2.shape[0], w.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=x2.dtype, device=x2.device)
    mod = _module(bits, x2.dtype, scale.dtype)
    mod.gemv(
        out, x2, w, scale,
        zero_point if zero_point is not None else w,
        bias if bias is not None else x2,
        int(group), int(zero_point is not None), int(bias is not None),
    )
    return out


@functools.lru_cache(maxsize=64)
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


#: columns of one block per tile code (cfg bits 0-7; see wna16_nbit_mma in the .cuh)
TILE_COLS = {1: 128, 2: 64, 3: 128, 5: 256, 7: 256}


def mma_slices(m: int, n: int, k: int, device_index: int, cols: int = 64) -> int:
    """Split-K slices for the tensor-core kernel: about 1.5 CTAs per SM over the ``cols``-column tiles, each slice at
    least four 64-code chunks (host ints only)."""
    tiles = -(-n // cols)
    chunks = k // 64
    want = -(-3 * _sm_count(device_index) // (2 * tiles))
    return max(1, min(want, chunks // 4 if chunks >= 4 else 1, 32))


@functools.lru_cache(maxsize=4)
def _table(path: str) -> dict:
    import json

    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _table_path() -> str:
    import os

    return os.environ.get("FLLIPER_WNA16_NBIT_MMA_TABLE") or os.path.join(os.path.dirname(__file__), "wna16_nbit_table.json")


@functools.lru_cache(maxsize=16)
def _sm_tag(device_index: int) -> str:
    cap = torch.cuda.get_device_capability(device_index)
    return f"sm{cap[0]}{cap[1]}"


def table_choice(m: int, n: int, k: int, device_index: int) -> Optional[tuple]:
    """(cfg, slices) measured for this card, shape and the smallest tuned M >= m (devtools/wna16_nbit_tune_1030.py writes
    the table; FLLIPER_WNA16_NBIT_MMA_TABLE overrides the shipped file). cfg -1 = the CUDA-core GEMV wins there.
    None = no entry."""
    rows = _table(_table_path()).get(_sm_tag(device_index), {}).get(f"{n},{k}")
    if not rows:
        return None
    ms = sorted(int(x) for x in rows)
    for mm in ms:
        if mm >= m:
            c = rows[str(mm)]
            return int(c[0]), int(c[1])
    c = rows[str(ms[-1])]
    return int(c[0]), int(c[1])


def mma_cfg(m: int, n: int, k: int) -> int:
    """Heuristic tile choice where the table has no entry (bits: 0-7 tile, 8-11 pipeline stages, 16-19 K warp groups),
    from the 31.10. RTX 3080 sweep over the Minachist shapes: 64-column tiles, 2 stages, two K warp groups for
    N <= 6144 at M <= 16."""
    kw = 2 if (n <= 6144 and m <= 16) else 1
    return 2 | (2 << 8) | (kw << 16)


def mma(
    x2: torch.Tensor,
    w: torch.Tensor,
    scale: torch.Tensor,
    *,
    bits: int,
    group: int,
    zero_point: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    slices: Optional[int] = None,
    sem: Optional[torch.Tensor] = None,
    cfg: Optional[int] = None,
) -> torch.Tensor:
    """Tensor-core variant of :func:`gemv` (same contract, exact codes, scale after the MMA). K % 64 == 0, group % 64 == 0.
    ``sem``: int32 zeros [>= ceil(N/64)] owned by the caller (one per layer: never shared by launches that may run
    concurrently); the kernel leaves it zero."""
    m, n = x2.shape[0], w.shape[0]
    k = x2.shape[1]
    if out is None:
        out = torch.empty((m, n), dtype=x2.dtype, device=x2.device)
    dev = x2.device.index or 0
    if cfg is None and slices is None:
        tc = table_choice(m, n, k, dev)
        if tc is not None and tc[0] >= 0:
            cfg, slices = tc
    if cfg is None:
        cfg = mma_cfg(m, n, k)
    sl = slices or mma_slices(m, n, k, dev, TILE_COLS.get(cfg & 255, 64))
    cps = -(-(k // 64) // sl)
    sl = -(-(k // 64) // cps)
    ws = torch.empty((sl * min(m, 64) * n,) if sl > 1 else (1,), dtype=torch.float32, device=x2.device)
    if sem is None:
        sem = torch.zeros((-(-n // 64),), dtype=torch.int32, device=x2.device)
    mod = _module(bits, x2.dtype, scale.dtype)
    mod.mma(
        out, x2, w, scale,
        zero_point if zero_point is not None else w,
        bias if bias is not None else x2,
        ws, sem,
        int(group), int(zero_point is not None), int(bias is not None), int(sl), int(cfg),
    )
    return out


def dequant(
    w: torch.Tensor,
    scale: torch.Tensor,
    *,
    bits: int,
    k: int,
    group: int,
    out_dtype: torch.dtype,
    zero_point: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """[N, K] ``out_dtype`` = RNE((code - zero) * scale) (one rounding of the exact product)."""
    if out is None:
        out = torch.empty((w.shape[0], k), dtype=out_dtype, device=w.device)
    mod = _module(bits, out_dtype, scale.dtype)
    mod.dequant(out, w, scale, zero_point if zero_point is not None else w, int(group), int(zero_point is not None))
    return out
