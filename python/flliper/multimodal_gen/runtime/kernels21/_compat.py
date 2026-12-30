# SPDX-License-Identifier: Apache-2.0
"""Small stand-ins for upstream helpers the fork does not carry.

``current_arch`` replaces ``sglang.kernels.arch.current_arch`` (only ``is_sm``
and ``is_sm_at_least`` are used on this path); the FP8 names replace
``sglang.kernels.ops.quantization.fp8_kernel`` / ``fp8_utils`` for the FP8
variants of the LayerNorm-modulate kernel.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton.language as tl


class _Arch:
    def __init__(self) -> None:
        self.capability = (
            torch.cuda.get_device_capability()
            if torch.version.hip is None and torch.cuda.is_available()
            else (0, 0)
        )
        self.major, self.minor = self.capability

    def is_sm(self, major: int, minor: Optional[int] = None) -> bool:
        return self.major == major and (minor is None or self.minor == minor)

    def is_sm_at_least(self, major: int, minor: int = 0) -> bool:
        return self.capability >= (major, minor)


_ARCH: Optional[_Arch] = None


def current_arch() -> _Arch:
    global _ARCH
    if _ARCH is None:
        _ARCH = _Arch()
    return _ARCH


fp8_dtype = torch.float8_e4m3fn
fp8_max = torch.finfo(fp8_dtype).max
fp8_min = -fp8_max


def fp8_dtype_to_triton(dtype: torch.dtype):
    if dtype == torch.float8_e4m3fn:
        return tl.float8e4nv
    if dtype == torch.float8_e5m2:
        return tl.float8e5
    raise ValueError(f"unsupported FP8 dtype for Triton: {dtype}")
