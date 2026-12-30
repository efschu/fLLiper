# SPDX-License-Identifier: Apache-2.0
"""Gated residual add for the Qwen-Image 2.1 path, plain torch.

Upstream (SGLang f101650, ``kernels/kda_kernels/residual_gate_add_jit.py``)
routes this through a JIT CUDA kernel and falls back to exactly the expression
below when the kernel does not apply. The fork has no ``kernels.jit`` source
tree for that kernel, so this module keeps only the fallback. The fused kernel
is documented upstream as bit-identical to this expression, so results do not
change; only the per-step time does.
"""

from __future__ import annotations

import torch


def residual_gate_add(
    residual: torch.Tensor, update: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    return residual + update * gate


def residual_gate_add_sum2(
    residual: torch.Tensor, a: torch.Tensor, b: torch.Tensor, gate: torch.Tensor
):
    """Two-rank TP variant. ``None`` tells the caller to take its own slow path
    (same contract as upstream when the fused kernel does not apply)."""
    return None
