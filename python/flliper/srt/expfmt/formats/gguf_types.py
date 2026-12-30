# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-gguf-1030: ggml block geometry of GGUF routed experts and which Form B stage computes which ggml type.

A GGUF checkpoint chooses the ggml type PER LAYER AND PER PROJECTION (the unsloth Qwen3.8-Flash-Next UD-IQ4_XS export: gate/up
IQ3_S on 47 layers and IQ4_XS on one, down IQ4_NL on 43 and Q8_0 on 5). Nothing here assumes a type: the geometry comes from
gguf-py's ``GGML_QUANT_SIZES`` (the ggml type table llama.cpp ships), the per-stage kernel sets are named below and checked
against the kernels themselves by the tests.

Stage kernels (all compute the checkpoint's own blocks -- no repack of the codes, no requantisation; arithmetic as llama.cpp):

* GPU arena (default ``llama``): llama.cpp's CUDA kernels as vendored in sgl-kernel -- mmvq ``ggml_moe_a8_vec`` / mmq
                             ``ggml_moe_a8`` and the IQ-MMQ JIT of PR #36122 (G6), q8_1 activations (Form A's fused_moe_gguf).
* GPU arena ``a16`` (measurement switch): llama.cpp's CUDA dequantisers (``ggml_dequantize``) into fp32 + an fp32 GEMM.
* CPU tier (default ``llama``): ggml-cpu's quantize_row_q8_* + vec_dot (vendored, kernel_impl/gguf_cpu.py); ``a16`` = ggml's
                             reference to_float + the line's fixed-order fp32 FMA.

Fremdprojekte: gguf-py (ggml-org/llama.cpp, MIT) type table + numpy dequantisation (the oracle of the tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Optional

__all__ = [
    "GgmlType",
    "ggml_type",
    "row_bytes",
    "matrix_bytes",
    "CPU_A16_TYPES",
    "GPU_DEQUANT_TYPES",
    "GPU_MMVQ_TYPES",
    "GPU_MMQ_TYPES",
    "GPU_IQ_MMQ_TYPES",
    "GgufTypeError",
    "descriptor_for",
]


class GgufTypeError(ValueError):
    """A ggml type id no Form B stage knows, or a shape that is no whole number of its blocks (named, never guessed)."""


@dataclass(frozen=True)
class GgmlType:
    id: int
    name: str
    block_values: int
    block_bytes: int

    @property
    def bits_per_weight(self) -> float:
        return 8.0 * self.block_bytes / self.block_values

    @property
    def nominal_bits(self) -> int:
        """The code width the FormatDescriptor's ``bits`` axis carries (2..8; scales live in the block)."""
        n = self.name
        for b, keys in ((8, ("Q8",)), (6, ("Q6",)), (5, ("Q5",)), (4, ("Q4", "IQ4", "MXFP4", "NVFP4")), (3, ("Q3", "IQ3")),
                        (2, ("Q2", "IQ2", "TQ2", "IQ1", "TQ1", "Q1"))):
            if n.startswith(keys):
                return b
        return 8


#: ggml type ids the vendored CPU to_float decodes (csrc/formhp_gguf_cpu.cpp ``type_info``; test pins the two lists equal)
CPU_A16_TYPES: FrozenSet[int] = frozenset({2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39})
#: sgl-kernel ``ggml_get_to_cuda`` (sgl-kernel/csrc/quantization/gguf/dequantize.cuh): the same twenty types
GPU_DEQUANT_TYPES: FrozenSet[int] = frozenset({2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39})
#: the wheel's MoE mmvq (``ggml_moe_a8_vec``) = layers/quantization/gguf.py MMVQ_QUANT_TYPES (A8, measurement switch only)
GPU_MMVQ_TYPES: FrozenSet[int] = frozenset({2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29})
#: the wheel's MoE mmq (``ggml_moe_a8``) = MMQ_QUANT_TYPES (legacy + K-quants)
GPU_MMQ_TYPES: FrozenSet[int] = frozenset({2, 3, 6, 7, 8, 10, 11, 12, 13, 14})
#: the IQ-MMQ JIT (jit_kernel/gguf_iq_mmq.py, PR #36122 vendored as G6)
GPU_IQ_MMQ_TYPES: FrozenSet[int] = frozenset({16, 17, 18, 19, 20, 21, 22, 23, 29})

_TABLE: Optional[Dict[int, GgmlType]] = None


def _table() -> Dict[int, GgmlType]:
    global _TABLE
    if _TABLE is None:
        from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

        t = {}
        for q in GGMLQuantizationType:
            sz = GGML_QUANT_SIZES.get(q)
            if sz is not None:
                t[int(q.value)] = GgmlType(int(q.value), q.name, int(sz[0]), int(sz[1]))
        _TABLE = t
    return _TABLE


def ggml_type(t) -> GgmlType:
    """The geometry of ggml type ``t`` (id or name)."""
    tab = _table()
    if isinstance(t, str):
        for g in tab.values():
            if g.name == t.upper():
                return g
        raise GgufTypeError(f"ggml type name {t!r} unknown")
    try:
        return tab[int(t)]
    except (KeyError, ValueError, TypeError):
        raise GgufTypeError(f"ggml type id {t!r} unknown") from None


def row_bytes(t, cols: int) -> int:
    g = ggml_type(t)
    if int(cols) <= 0 or int(cols) % g.block_values:
        raise GgufTypeError(f"{g.name}: a row of {cols} values is no whole number of {g.block_values}-value blocks")
    return int(cols) // g.block_values * g.block_bytes


def matrix_bytes(t, rows: int, cols: int) -> int:
    return int(rows) * row_bytes(t, cols)


def descriptor_for(t):
    """The format layer's FormatDescriptor of ONE ggml type (number ``k-quant``, packing ``gguf-block``; the block geometry is
    the ggml type's, ``group_size`` = values per block, the block scale is fp16 / e8m0 as ggml ships it)."""
    from flliper.srt.formhp_expert_format import FormatDescriptor

    g = ggml_type(t)
    sd = "float8_e8m0fnu" if g.name == "MXFP4" else "float16"
    return FormatDescriptor("k-quant", g.nominal_bits, g.block_values, sd, "gguf-block", gguf_type=g.name)
