# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030: Form B's generic routed-expert FORMAT layer.

    descriptor.py   the AXES (number kind, bits, groups / scale dtype / second level / zp / act_order, packing) + errors
    record.py       the canonical expert record (Projection: named tensors, values as shipped)
    registry.py     load adapters (checkpoint convention -> record) + the kernel library (stage x card x descriptor)
    entry.py        ExpertFormat (what every stage asks), ExpertFormatOps (the per-format contract), the boot's format
    formats/        one module per entry (its ops + its kernels): nvfp4 (ModelOpt), int4 (int-sym 4 bit g128)
    loaders/        one load adapter per checkpoint convention: modelopt, compressed_tensors, gptq
    (kernel_impl/   per-kernel repackers when a kernel needs its own layout; adapters/ and kernels/ are reserved names: they
                    would shadow the functions expfmt.adapters() / expfmt.kernels())

A new format = a new module under formats/ (or anywhere) that calls register_format / register_adapter / register_kernel.
Every Form B stage (GPU arenas, peers, swap codec, cold ring, CPU tier, zero-copy, CPU store, plan / ledger bytes) reaches a
format only through ExpertFormat / ExpertFormatOps; a stage without a kernel for a descriptor refuses it by name.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from flliper.srt.expfmt.descriptor import (E8M0_BIAS, E8M0_NAN_CODE, NUMBER_KINDS, PACKINGS, SECOND_SCALES, ExpertFormatError,
                                           FormatDescriptor, FormatStageRefused, e8m0_to_float, ggml_block, ggml_row_bytes)
from flliper.srt.expfmt.entry import (ARENA_MARLIN, DEFAULT_FORMAT, FORMATS, ExpertFormat, ExpertFormatOps,
                                      activate_from_checkpoint, current, detect, format_of_arena, format_of_layer,
                                      entry_named, format_of_marlin_block, format_of_projection, from_env_or_checkpoint,
                                      has_foreign_arenas,
                                      register_format, set_current)
from flliper.srt.expfmt.record import ExpertRecord, Projection
from flliper.srt.expfmt.registry import (STAGES, KernelEntry, LoadAdapter, adapters, check_slot_stride, detect_descriptor,
                                         expert_base_name, kernels, kernels_for, register_adapter, register_kernel, register_refusal,
                                         select_kernel, slot_layout, stage_matrix)
from flliper.srt.expfmt.formats.nvfp4 import NVFP4  # noqa: E402 -- registration order = detection order
from flliper.srt.expfmt.formats.int4 import INT4G128  # noqa: E402
from flliper.srt.expfmt import loaders as _loaders  # noqa: E402,F401 -- the load adapters (formats first: adapters name entries)
from flliper.srt.expfmt.formats.gguf import GGUF  # noqa: E402 -- formhp-expfmt-gguf-1030 (entry + its adapter + kernels)
from flliper.srt.expfmt.formats.grouped import GROUPED  # noqa: E402 -- formhp-expfmt-more-1030: AWQ / GPTQ / int8 / FP8 / MXFP4
from flliper.srt.expfmt.formats.exl3 import EXL3  # noqa: E402 -- formhp-exl3-1121: ExLlamaV3 trellis experts (entry + adapter + kernels)


def detect_from_config(cfg: Mapping[str, Any], hf_quant: Optional[Mapping[str, Any]] = None) -> Tuple[ExpertFormat, str]:
    """(format, evidence) from a ``config.json`` dict (and ``hf_quant_config.json``) -- the load adapters' config detection
    without a checkpoint directory."""
    for ad in adapters():
        got = ad.detect(None, cfg or {}, hf_quant)
        if got:
            return FORMATS[ad.format_name], f"{got[1]} [adapter {ad.name}, {got[0].key}]"
    q = (cfg or {}).get("quantization_config")
    if not isinstance(q, Mapping) and isinstance((cfg or {}).get("text_config"), Mapping):
        q = cfg["text_config"].get("quantization_config")
    if isinstance(q, Mapping) and str(q.get("quant_method") or "") == "compressed-tensors":
        from flliper.srt.expfmt.loaders.compressed_tensors import _int4g128_group

        _g, why = _int4g128_group(q)
        raise ExpertFormatError(f"compressed-tensors checkpoint without a Form B expert format: {why}")
    if isinstance(q, Mapping):
        raise ExpertFormatError(f"quantization_config quant_method {q.get('quant_method')!r}: no load adapter for these experts")
    raise ExpertFormatError("no quantization_config and no hf_quant_config.json: Form B needs quantised routed experts")


__all__ = [
    "NUMBER_KINDS", "PACKINGS", "SECOND_SCALES", "ExpertFormatError", "FormatDescriptor", "FormatStageRefused",
    "ARENA_MARLIN", "DEFAULT_FORMAT", "FORMATS", "ExpertFormat", "ExpertFormatOps", "activate_from_checkpoint", "current",
    "detect", "detect_from_config", "entry_named", "format_of_arena", "format_of_layer", "format_of_marlin_block", "format_of_projection",
    "from_env_or_checkpoint", "has_foreign_arenas", "register_format", "set_current", "ExpertRecord", "Projection", "STAGES",
    "KernelEntry", "LoadAdapter", "adapters", "detect_descriptor", "expert_base_name", "kernels", "kernels_for",
    "register_adapter", "register_kernel", "select_kernel", "NVFP4", "INT4G128", "GROUPED", "E8M0_BIAS", "E8M0_NAN_CODE",
    "e8m0_to_float", "ggml_block", "ggml_row_bytes", "register_refusal", "stage_matrix", "slot_layout", "check_slot_stride",
    "GGUF", "EXL3",
]
