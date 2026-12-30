# SPDX-License-Identifier: Apache-2.0
"""Comfy quantized-checkpoint helpers used by the ComfyUI single-file loader.

Upstream (SGLang f101650) keeps these next to its MiniMax-H3 inspection code,
hence the module name, which ``comfyui_checkpoints/spec.py`` imports. The fork
carries the Qwen-Image 2.1 path only: the generic parts are kept, the H3-only
parts (AdaLN table inspection, NVFP4 companion layout) are refused by name.
"""

from typing import Any

from flliper.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from flliper.multimodal_gen.runtime.utils.comfy_quant_markers import (
    resolve_comfy_checkpoint_quantization,
)


def comfy_quant_key_filter(name: str) -> bool:
    return not name.endswith(".comfy_quant")


def inspect_minimax_h3_safetensors(safetensors_list: list[str]):
    raise NotImplementedError("MiniMax-H3 checkpoints are not carried into this build")


def resolve_minimax_h3_checkpoint_quantization(
    layer_markers: dict[str, dict[str, Any]],
    safetensors_list: list[str] | None = None,
    param_names_mapping: dict | None = None,
    reverse_param_names_mapping: dict | None = None,
) -> QuantizationConfig | None:
    formats = {str(marker.get("format")) for marker in layer_markers.values()}
    if "nvfp4" in formats:
        raise NotImplementedError(
            "Comfy NVFP4 checkpoints are not carried into this build"
        )
    return resolve_comfy_checkpoint_quantization(layer_markers)


def validate_minimax_h3_checkpoint_variant(
    checkpoint_paths: list[str], selected_variant: str
) -> None:
    raise NotImplementedError("MiniMax-H3 checkpoints are not carried into this build")


__all__ = [
    "comfy_quant_key_filter",
    "inspect_minimax_h3_safetensors",
    "resolve_minimax_h3_checkpoint_quantization",
    "validate_minimax_h3_checkpoint_variant",
]
