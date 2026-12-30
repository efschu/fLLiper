# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030: the AXES of a routed-expert format (FormatDescriptor) and the layer's errors.

Bytes, kernel choice and every Form B stage's decision come from a descriptor, never from a format name. Fremdprojekte:
the axes follow compressed-tensors' ``QuantizationArgs`` (num_bits / type / symmetric / strategy / group_size / actorder,
neuralmagic, Apache-2.0), GPTQModel / AutoAWQ checkpoint conventions (qweight / qzeros / scales / g_idx), ModelOpt's NVFP4
export and gguf-py's ``GGMLQuantizationType`` (llama.cpp, MIT) -- names only, no code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

__all__ = ["ExpertFormatError", "FormatStageRefused", "FormatDescriptor", "NUMBER_KINDS", "SECOND_SCALES", "PACKINGS",
           "E8M0_BIAS", "E8M0_NAN_CODE", "e8m0_to_float", "ggml_block", "ggml_row_bytes"]


class ExpertFormatError(ValueError):
    """The checkpoint's routed experts are in no format Form B computes (or a forced format contradicts it)."""


# =====================================================================================================================
# THE AXES
#
# A routed-expert format is a point on independent axes, never a special case:
#   number       how a code becomes a value: int-sym (q - offset) x s | int-zp (q - z) x s | fp4-e2m1 | fp8-e4m3 | k-quant (GGUF)
#   bits         2..8
#   blocks       group_size (values per first-level scale, -1 = per channel), scale dtype, a second scale level
#                (none | global (per projection, ModelOpt weight_scale_2) | superblock (GGUF K-quants) | e8m0 (MX)), zero-point
#                dtype, act_order / g_idx
#   packing      how the checkpoint stores the codes: ct-pack-quantized | gptq | awq (nibble order) | modelopt | gguf-block
# A LOAD ADAPTER per checkpoint convention reads one expert into the canonical record (named tensors + descriptor, values
# unchanged); every stage works on record + descriptor; bytes come from the descriptor; the KERNEL REGISTRY picks, per
# (stage, card, descriptor), a kernel whose own repack puts the record into that kernel's layout. A stage with no kernel for a
# descriptor refuses it by name (e.g. no CPU placement) -- nothing is ever requantised.
# =====================================================================================================================
#: formhp-exl3-1121: "trellis" = ExLlamaV3's trellis-coded quantisation (a value is a codebook entry of a 16-bit state that slides
#: over the tile's bit stream, K bits per value; bits = K, group_size = 256 = one 16 x 16 tile, the "scales" are the per-input and
#: per-output sign-scale vectors suh / svh around two Hadamard rotations; packing "exl3")
NUMBER_KINDS = ("int-sym", "int-zp", "fp4-e2m1", "fp8-e4m3", "k-quant", "trellis")
SECOND_SCALES = ("none", "global", "superblock", "e8m0")
PACKINGS = ("ct-pack-quantized", "ct-int-quantized", "ct-float-quantized", "gptq", "awq", "modelopt", "fp8-block", "mxfp4-ocp",
            "gguf-block", "exl3")
_DT_BYTES = {"float8_e4m3fn": 1, "float8_e8m0fnu": 1, "uint8": 1, "int8": 1, "float16": 2, "bfloat16": 2, "float32": 4,
             "int32": 4}


class FormatStageRefused(ExpertFormatError):
    """A stage has no kernel for a format (descriptor): the stage refuses the format by name -- never a requantisation."""


@dataclass(frozen=True)
class FormatDescriptor:
    """The axes of one routed-expert format (module comment above). Bytes, kernel choice and every stage's decisions are
    computed from this, never from a format name."""

    number: str                      # NUMBER_KINDS
    bits: int                        # 2..8
    group_size: int                  # values per first-level scale; -1 = per output channel
    scale_dtype: str                 # torch dtype name of the first-level scale as the checkpoint ships it
    packing: str                     # PACKINGS
    second_scale: str = "none"       # SECOND_SCALES
    second_scale_dtype: Optional[str] = None
    zp_dtype: Optional[str] = None   # zero points (int-zp): their dtype as shipped (packed int4 -> "int4", or a float dtype)
    act_order: bool = False          # GPTQ desc_act: a g_idx permutes the group assignment
    #: GGUF ggml type name for k-quant / gguf-block formats (Q4_K, Q4_0, ...); the gguf entry reads its block geometry from it
    gguf_type: Optional[str] = None
    #: rows sharing one first-level scale (1 = per-row groups; e.g. 128 for block-FP8 [128 x 128] weight blocks)
    block_rows: int = 1
    #: trellis formats: the codebook that turns a state into a value (exl3_codec.CODEBOOKS: 3inst / mcg / mul1)
    codebook: Optional[str] = None

    def __post_init__(self):
        if self.number not in NUMBER_KINDS:
            raise ExpertFormatError(f"number kind {self.number!r} not in {NUMBER_KINDS}")
        if not (2 <= int(self.bits) <= 8) and self.bits != 1.5:
            raise ExpertFormatError(f"bits {self.bits} outside 2..8")
        if self.bits != int(self.bits) and (self.number != "trellis" or self.bits not in (1.5, 2.5, 3.5)):
            raise ExpertFormatError(f"bits {self.bits}: half steps exist as trellis 1.5 / 2.5 / 3.5 only")
        if self.second_scale not in SECOND_SCALES:
            raise ExpertFormatError(f"second scale {self.second_scale!r} not in {SECOND_SCALES}")
        if self.packing not in PACKINGS:
            raise ExpertFormatError(f"packing {self.packing!r} not in {PACKINGS}")
        if (self.number == "int-zp") != (self.zp_dtype is not None):
            raise ExpertFormatError("int-zp needs zp_dtype, and only int-zp has zero points")

    @property
    def key(self) -> str:
        """A stable string of every axis (store keys, logs, the kernel registry's cache)."""
        g = "ch" if self.group_size < 0 else str(self.group_size)
        sec = self.second_scale + (f":{self.second_scale_dtype}" if self.second_scale_dtype else "")
        zp = f"/zp:{self.zp_dtype}" if self.zp_dtype else ""
        ao = "/act_order" if self.act_order else ""
        gg = f"/{self.gguf_type}" if self.gguf_type else ""
        gg += f"/br{self.block_rows}" if int(self.block_rows) != 1 else ""
        gg += f"/cb:{self.codebook}" if self.codebook else ""
        return f"{self.number}:{self.bits}b/g{g}/{self.scale_dtype}/{sec}{zp}{ao}/{self.packing}{gg}"

    def ckpt_matrix_bytes(self, rows: int, cols: int) -> int:
        """Payload bytes of ONE [rows, cols] projection as shipped: codes + first-level scales + zero points + second level
        (global: one per projection; superblock / e8m0 / GGUF: the k-quant entry overrides ``ckpt_layer_bytes`` instead)."""
        codes = rows * cols * int(2 * self.bits) // 16             # (an EXL3 half step is a float: 2.5)
        groups = rows if self.group_size < 0 else (rows // max(1, int(self.block_rows))) * cols // int(self.group_size)
        scales = groups * _DT_BYTES.get(self.scale_dtype, 2)
        zp = 0
        if self.zp_dtype is not None:  # a float / int8 zero point: its dtype's bytes; a packed one ("int4"): bits per group
            zp = groups * _DT_BYTES[self.zp_dtype] if self.zp_dtype in _DT_BYTES else groups * int(self.bits) // 8
        sec = _DT_BYTES.get(self.second_scale_dtype or "float32", 4) if self.second_scale == "global" else 0
        gidx = cols * 4 if self.act_order else 0
        return int(codes + scales + zp + sec + gidx)


# ---------------------------------------------------------------------------------------------------------------------
# E8M0 (MX scales) -- ONE definition for every stage (Strata ro99 is self-contradictory: once 0.0, once 2**-127)
# OCP Microscaling Formats spec v1.0, section 5.4.1: E8M0 = 8 exponent bits, bias 127, no sign, no mantissa, NO zero:
# code c in 0..254 is 2**(c - 127) -- code 0 is 2**-127, NOT 0.0 -- and code 255 (0xFF) is NaN. A loader that meets code 255
# refuses the checkpoint by name (a NaN scale is no value); code 0 is a legal, tiny scale.
# ---------------------------------------------------------------------------------------------------------------------
E8M0_BIAS = 127
E8M0_NAN_CODE = 255


def e8m0_to_float(code: int) -> float:
    c = int(code)
    if not 0 <= c <= 255:
        raise ExpertFormatError(f"E8M0 code {c} outside 0..255")
    return float("nan") if c == E8M0_NAN_CODE else 2.0 ** (c - E8M0_BIAS)


# ---------------------------------------------------------------------------------------------------------------------
# ggml block geometry (values per block, bytes per block) -- gguf-py's GGML_QUANT_SIZES (llama.cpp, MIT) when installed,
# else the same numbers for the common types
# ---------------------------------------------------------------------------------------------------------------------
_GGML_FALLBACK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22),
                  "Q5_1": (32, 24), "Q8_0": (32, 34), "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144),
                  "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_K": (256, 292), "IQ4_NL": (32, 18), "IQ4_XS": (256, 136)}


def ggml_block(gguf_type: str):
    """(values, bytes) of one block of the ggml type ``gguf_type`` (e.g. "Q6_K" -> (256, 210))."""
    name = str(gguf_type).upper()
    try:
        from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

        return tuple(int(x) for x in GGML_QUANT_SIZES[GGMLQuantizationType[name]])
    except Exception:  # noqa: BLE001 -- gguf-py absent / an older one: the table
        if name not in _GGML_FALLBACK:
            raise ExpertFormatError(f"ggml type {gguf_type!r}: block geometry unknown")
        return _GGML_FALLBACK[name]


def ggml_row_bytes(gguf_type: str, cols: int) -> int:
    vals, nb = ggml_block(gguf_type)
    if int(cols) % vals:
        raise ExpertFormatError(f"ggml type {gguf_type}: a row of {cols} values is not a whole number of {vals}-value blocks")
    return int(cols) // vals * nb
