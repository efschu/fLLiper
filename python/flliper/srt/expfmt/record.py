# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030: the CANONICAL expert record -- what a load adapter reads and every stage consumes.

A projection is named tensors with the values exactly as shipped (``codes`` as a bit stream per row in the format's native
order -- 4-bit: uint8 [R, C/2], 8-bit: [R, C]; ``scales`` first level as shipped; ``factor`` the per-projection second level;
optional ``zeros`` [R, C/g] -- in the record always UNPACKED uint8 (descriptor.zp_dtype describes how the checkpoint ships
them, e.g. "int4" for compressed-tensors' packed zero points) --, ``g_idx`` [C]; ``extra`` for a packing's own sidecars). Index 0..2 = (codes, scales, factor): the
3-tuple every pre-1030 path built, so old code reads a Projection unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

from flliper.srt.expfmt.descriptor import FormatDescriptor

__all__ = ["Projection", "ExpertRecord"]


@dataclass
class ExpertRecord:
    """The canonical expert: ONE routed expert of one layer as its load adapter read it -- per projection a :class:`Projection`
    (named tensors, values exactly as shipped) + the descriptor. Every stage reads this (or the format's arena form of it)."""

    descriptor: FormatDescriptor
    gate: "Projection"
    up: "Projection"
    down: "Projection"


class Projection(NamedTuple):
    """One projection of an expert, named: ``codes`` (uint8 [R, C x bits / 8] in the format's native order), ``scales``
    (first-level, [R, C / group] as shipped), ``factor`` (the per-projection second level as a float, 1.0 = none),
    ``zeros`` (int-zp: zero points as shipped), ``g_idx`` (act_order: the group index per input channel), ``extra``
    (anything a packing carries beyond these -- GGUF super-block mins / sub-scales live in its own codes / scales)."""

    codes: Any
    scales: Any
    factor: float = 1.0
    zeros: Any = None
    g_idx: Any = None
    extra: Any = None
