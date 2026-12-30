# SPDX-License-Identifier: Apache-2.0
"""Compute kernels of the Qwen-Image 2.1 path (DiT and VAE).

Taken from SGLang f101650 ``kernels/ops/diffusion/**`` and
``kernels/kda_kernels/**`` and kept inside the diffusion package on purpose:
the fork's ``flliper/kernels`` tree belongs to the inference server and is not
touched. Triton kernels are carried over unchanged; the two JIT CUDA kernels
(Q/K-norm + RoPE packing, gated residual add) are not carried, see
``residual_gate_add.py`` and ``can_use_qknorm_complex_rope_cuda`` below.
"""

from flliper.multimodal_gen.runtime.kernels21.bitexact_gate import (
    BitExactFusionGate,
    tensors_equal,
)
from flliper.multimodal_gen.runtime.kernels21.complex_rope_triton import (
    fused_complex_rope,
)
from flliper.multimodal_gen.runtime.kernels21.layernorm_modulate_triton import (
    can_use_fused_layernorm_modulate,
    fused_layernorm_modulate,
)
from flliper.multimodal_gen.runtime.kernels21.residual_gate_add import (
    residual_gate_add,
    residual_gate_add_sum2,
)
from flliper.multimodal_gen.runtime.kernels21.silu_mul_bitexact import (
    fused_packed_silu_mul_bitexact,
    fused_silu_mul_bitexact,
)
from flliper.multimodal_gen.runtime.kernels21.wan_causal_cache_triton import (
    dup_up3d_add,
)


def can_use_qknorm_complex_rope_cuda(*_args, **_kwargs) -> bool:
    """The JIT CUDA variant is not carried; callers take the Triton kernel."""
    return False


def qknorm_complex_rope_cuda(*_args, **_kwargs):
    raise RuntimeError("qknorm_complex_rope_cuda is not available in this build")


def qknorm_complex_rope_pack_(*_args, **_kwargs):
    raise RuntimeError("qknorm_complex_rope_pack_ is not available in this build")


__all__ = [
    "BitExactFusionGate",
    "can_use_fused_layernorm_modulate",
    "can_use_qknorm_complex_rope_cuda",
    "dup_up3d_add",
    "fused_complex_rope",
    "fused_layernorm_modulate",
    "fused_packed_silu_mul_bitexact",
    "fused_silu_mul_bitexact",
    "qknorm_complex_rope_cuda",
    "qknorm_complex_rope_pack_",
    "residual_gate_add",
    "residual_gate_add_sum2",
    "tensors_equal",
]
