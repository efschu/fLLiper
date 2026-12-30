from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch

from flliper.kernels.jit.utils import (
    cache_once_per_arch,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_FAST_TOPK_SUPPORTED_K = (512, 2048)

SAMPLE_ENV = "FLLIPER_QSA_TOPK_SAMPLE_FROM"
#: scores a row from which its candidates are found by a sample and ONE scan of the row (fast_topk.cuh); a shorter one is scanned twice for less than the sample costs
SAMPLE_FROM = 12288
#: what holds where nothing is said. Timed on a 5090 for 512 of a row, 8 and 512 rows: from SAMPLE_FROM on 0.94 to 12 times the speed of the two scans, the more the longer the row and the closer its scores
DEFAULT = SAMPLE_FROM


def sample_from() -> int:
    """``FLLIPER_QSA_TOPK_SAMPLE_FROM`` = <scores>: rows this long take the sample's way (:data:`DEFAULT`: where it pays), 0 = none does. Which scores are chosen does not hang on it. Read at every call; what is recorded keeps the length it was recorded with."""
    said = os.environ.get(SAMPLE_ENV, "").strip()
    try:
        return max(0, int(said)) if said else DEFAULT
    except ValueError:
        return DEFAULT


@cache_once_per_arch
def _jit_fast_topk_module(topk: int, first_of_equal: bool = False) -> Module:
    """Compile and cache the JIT fast top-k module for a given k."""
    # Checks on the compile key live here, not in `fast_topk`: `cache_once_per_arch`
    # keys on `topk`, so this runs once per specialisation.
    if topk not in _FAST_TOPK_SUPPORTED_K:
        raise RuntimeError(
            f"Unsupported topk {topk}. Supported: {_FAST_TOPK_SUPPORTED_K}"
        )
    args = make_cpp_args(topk, is_arch_support_pdl(), *([True] if first_of_equal else []))
    return load_jit(
        "fast_topk",
        *args,
        cuda_files=["elementwise/fast_topk.cuh"],
        cuda_wrappers=[("fast_topk", f"FastTopKKernel<{args}>::run")],
    )


def fast_topk(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
    seen: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    *,
    first_of_equal: bool = False,
    sampled_from: Optional[int] = None,
) -> torch.Tensor:
    """
    Per-row top-k selection over a fp32 score matrix.

    Row b selects the `topk` largest values in
    ``score[b, row_starts[b] : row_starts[b] + lengths[b]]`` and returns their
    indices relative to ``row_starts[b]``. Slots beyond ``lengths[b]`` are -1.
    Output order within a row is unspecified (atomic collection order).

    Parameters
    ----------
    score      : CUDA fp32 tensor [B, L]
    lengths    : CUDA int32 tensor [B]
    topk       : number of indices per row; 512 or 2048
    row_starts : optional CUDA int32 tensor [B]; defaults to zeros
    seen       : optional CUDA int64 tensor [8] the kernel adds to when a row has more
        candidates in the threshold bin than its staging buffer holds (fast_topk.cuh)
    out        : optional CUDA int32 tensor [B, topk], contiguous: the picks are written there and it is returned
    first_of_equal : of scores equal to the k-th one those that come first in the row, as ``torch.topk`` takes them on a card; False = any of them (a kernel of its own)
    sampled_from : the length from which a row takes the sample's way, 0 = none does; None = :func:`sample_from`

    Returns
    -------
    CUDA int32 tensor [B, topk]
    """
    batch = score.shape[0]
    if row_starts is None:
        row_starts = torch.zeros(batch, dtype=torch.int32, device=score.device)
    indices = score.new_empty((batch, topk), dtype=torch.int32) if out is None else out

    module = _jit_fast_topk_module(topk, True) if first_of_equal else _jit_fast_topk_module(topk)
    if seen is None:
        seen = score.new_empty((0,), dtype=torch.int64)
    module.fast_topk(score, row_starts, indices, lengths, seen, sample_from() if sampled_from is None else int(sampled_from))
    return indices
