# SPDX-License-Identifier: Apache-2.0
"""formhp-int4gil-1031: native nibble codes -> ggml 64-value blocks in ONE C call outside the GIL.

WHY (boot dkrnfint4bbar1sw310312039 vs dkrnfnvfp4bbar1sw310312028, bs6, same Rev f42d382544): the ROOM-RAM-COPY thread
(``formhp-room-copy``) fills the lend band from the CHECKPOINT where the packed CPU-tier store has no record yet (INT4: the
store held the 3772 CPU-tier experts, the band is 5633; src_ckpt=10387 vs NVFP4 src_ckpt=1). Each such expert went through
``native_to_ggml_i4`` / ``native_to_ggml``: ~12 torch ops (nibble stack, shifts, cat, repeat_interleave), ~20 passes over the
2.6 MiB expert with a fresh temporary each (~60 MB of memory traffic beside the CPU tier's streaming), every op a GIL round trip.
Thread CPU of that worker in the bs6 window: 14 ms/round median, 28-55 ms early (``thr=formhp-room-copy``), the scheduler's
``sleep_ms`` 16.4 ms against NVFP4's 2.1; at bs1 ``offcpu`` 3.0 ms with the thread running against 0.6 without it.

WHAT: ``formhp_ggml_from_native`` (csrc/formhp_nvfp4_avx2.cpp) is the same permutation in one pass; this module is its
binding. Byte for byte the torch reference (kept as the fallback and the test's oracle):
``FLLIPER_FORMHP_GGML_CPP`` (default ON, Notaus 0), CPU contiguous uint8 codes only; everything else takes the reference.

Fremdprojekte: none new (ggml's block layout is the one Basalt's ``nvfp4_rows`` writes; the loops are the torch reference's).
"""

from __future__ import annotations

import os
from typing import Optional

import torch

_KIND = {None: 0, torch.float16: 1, torch.bfloat16: 2, torch.float32: 3}


def enabled() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_GGML_CPP.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_GGML_CPP", "") or "").strip().lower()
        return raw not in ("0", "false", "off", "no")


def native_to_ggml_cpp(w: torch.Tensor, s: torch.Tensor, kind_dtype: Optional[torch.dtype],
                       out: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """``(uint8 [R, C/2], scales) -> uint8 [R, C/64, 36]`` or None when this call is not the C path's (switch off, not a contiguous
    CPU uint8 tensor, C % 64 (% 128 for the group scales), library unavailable): the caller takes its torch reference.
    ``kind_dtype`` None = ``s`` holds the 4 raw scale bytes per 64-block (NVFP4 e4m3 [R, C/16]); fp16 / bf16 / fp32 = one scale per
    128-group, widened to fp32 into both 64-blocks (INT4 g128). ``out`` = a contiguous uint8 [R, C/64, 36] CPU tensor to write into."""
    if not enabled() or w.dtype != torch.uint8 or w.dim() != 2 or w.device.type != "cpu" or not w.is_contiguous():
        return None
    if s.device.type != "cpu" or not s.is_contiguous() or kind_dtype not in _KIND:
        return None
    rows, c2 = int(w.shape[0]), int(w.shape[1])
    cols = c2 * 2
    if cols % 64 or (kind_dtype is not None and cols % 128):
        return None
    if kind_dtype is None:
        if s.dtype.itemsize != 1 or tuple(s.shape) != (rows, cols // 16):
            return None
    elif s.dtype != kind_dtype or tuple(s.shape) != (rows, cols // 128):
        return None
    try:
        from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

        L = k.lib()
    except Exception:  # noqa: BLE001 -- no compiler / no avx2: the reference
        return None
    if out is None:
        out = torch.empty((rows, cols // 64, 36), dtype=torch.uint8)
    elif out.dtype != torch.uint8 or tuple(out.shape) != (rows, cols // 64, 36) or not out.is_contiguous() or out.device.type != "cpu":
        return None
    if rows == 0:
        return out
    if L.formhp_ggml_from_native(w.data_ptr(), rows, cols, s.data_ptr(), _KIND[kind_dtype], out.data_ptr()) != 0:
        return None
    return out
