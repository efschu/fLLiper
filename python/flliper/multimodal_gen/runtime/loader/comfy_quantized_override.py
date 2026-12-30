# SPDX-License-Identifier: Apache-2.0
"""Serialized Comfy quantized DiT files as ``--transformer-weights-path``.

A Comfy-Org single file such as ``qwen_image_2.1_turbo_int8_convrot.safetensors``
carries finished 8-bit weights and says so per layer (``<layer>.comfy_quant``),
not in the safetensors header. SGLang f101650 reads these files only in its
ComfyUI mode; its server path refuses them ("quantized tensors but no supported
native quantization declaration") and can only quantize a BF16 checkpoint at
load time. In the fork the server path reads the finished file directly: file
to card, no BF16 checkpoint involved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterator

import torch

from flliper.multimodal_gen.runtime.distributed import get_local_torch_device
from flliper.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from flliper.multimodal_gen.runtime.loader.comfyui_checkpoints import (
    find_comfyui_spec_for_dit,
)
from flliper.multimodal_gen.runtime.loader.minimax_h3_weights import (
    comfy_quant_key_filter,
)
from flliper.multimodal_gen.runtime.loader.weight_load_plan import WeightLoadPlan
from flliper.multimodal_gen.runtime.loader.direct_safetensors import (
    direct_safetensors_iterator,
)
from flliper.multimodal_gen.runtime.utils.comfy_quant_markers import (
    resolve_comfy_checkpoint_quantization,
)
from flliper.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


@dataclass
class ComfyQuantizedOverride:
    quant_config: QuantizationConfig
    weights_iterator: Iterator[tuple[str, torch.Tensor]]
    checkpoint_key_filter: Callable[[str], bool]
    weight_load_plan: WeightLoadPlan
    strict: bool
    layer_count: int


def resolve_comfy_quantized_override(
    *, dit_cls_name: str, safetensors_list: list[str], dit_config: Any
) -> ComfyQuantizedOverride | None:
    """Describe how to load ``safetensors_list`` when it is a serialized Comfy
    quantized DiT of a model with a registered spec; None for anything else
    (the caller then takes the ordinary path)."""
    spec = find_comfyui_spec_for_dit(dit_cls_name)
    if spec is None or spec.quant_markers is None:
        return None
    layer_markers = spec.quant_markers(safetensors_list)
    if not layer_markers:
        return None

    quant_config = resolve_comfy_checkpoint_quantization(layer_markers)
    # read each tensor straight onto the card
    weight_load_plan = WeightLoadPlan(checkpoint_load_device=get_local_torch_device())
    # positioned reads through one small host buffer: the file never enters the
    # page cache (the mmap reader left all of it there)
    weights = direct_safetensors_iterator(
        safetensors_list, weight_load_plan.checkpoint_load_device
    )
    if spec.convert_weights is not None:
        weights = spec.convert_weights(weights, dit_config)
    spec_filter = spec.checkpoint_key_filter
    key_filter = (
        comfy_quant_key_filter
        if spec_filter is None
        else lambda key: comfy_quant_key_filter(key) and spec_filter(key)
    )
    weights = ((name, tensor) for name, tensor in weights if key_filter(name))
    logger.info(
        "Serialized Comfy quantized DiT: %d marked layers, formats %s; loading "
        "the finished weights directly (no load-time quantization)",
        len(layer_markers),
        sorted({str(m.get("format")) for m in layer_markers.values()}),
    )
    return ComfyQuantizedOverride(
        quant_config=quant_config,
        weights_iterator=weights,
        checkpoint_key_filter=key_filter,
        weight_load_plan=weight_load_plan,
        strict=spec.strict,
        layer_count=len(layer_markers),
    )


# --- text encoder -----------------------------------------------------------
#
# Comfy-Org's quantized Qwen3-VL files (qwen3vl_8b_int8_convrot.safetensors) use
# the flat Hugging Face layout "model.layers.N..." / "model.embed_tokens" /
# "model.visual..." / "lm_head", the native encoder nests the language model
# under "model.language_model". 254 layers carry markers: the 252 linear layers
# of the 36 decoder blocks, the token embedding and lm_head.


def _text_encoder_param_name(name: str) -> str:
    """Checkpoint tensor name -> parameter name of the native encoder."""
    if name.startswith(("model.visual.", "model.language_model.")):
        return name
    if name.startswith("model."):
        return "model.language_model." + name[len("model.") :]
    return name


def _text_encoder_layer_prefix(prefix: str) -> str:
    """Checkpoint layer prefix -> the prefix the language model gives its layers
    ("layers.0.mlp.up_proj", "embed_tokens")."""
    for head in ("model.language_model.", "model."):
        if prefix.startswith(head):
            return prefix[len(head) :]
    return prefix


@dataclass
class ComfyQuantizedTextEncoder:
    quant_config: QuantizationConfig
    weights_file: str
    layer_count: int

    def weights(self, device: torch.device) -> Iterator[tuple[str, torch.Tensor]]:
        """``(parameter name, tensor)`` read straight onto ``device``. Markers and
        the unused lm_head are skipped before their tensors are read."""
        for name, tensor in direct_safetensors_iterator(
            [self.weights_file],
            torch.device(device),
            key_filter=lambda key: comfy_quant_key_filter(key)
            and not key.startswith("lm_head."),
        ):
            yield _text_encoder_param_name(name), tensor


def resolve_comfy_quantized_text_encoder(
    weights_file: str,
) -> ComfyQuantizedTextEncoder | None:
    """Describe a serialized Comfy quantized text encoder file; None when the
    file carries no per-layer quantization markers."""
    from flliper.multimodal_gen.runtime.utils.comfy_quant_markers import (
        inspect_comfy_quant_markers,
    )

    layer_markers = inspect_comfy_quant_markers(
        [weights_file], param_name_mapper=_text_encoder_layer_prefix
    )
    # lm_head is not part of an encoder; it is neither built nor loaded
    layer_markers.pop("lm_head", None)
    if not layer_markers:
        return None
    quant_config = resolve_comfy_checkpoint_quantization(layer_markers)
    # the token embedding is stored like a rotated linear weight; name it so the
    # language model builds an INT8 lookup table for it
    if layer_markers.get("embed_tokens", {}).get("convrot"):
        quant_config.rotated_embedding_prefixes = {"embed_tokens"}
    logger.info(
        "Serialized Comfy quantized text encoder: %d marked layers, formats %s; "
        "loading the finished weights directly (no load-time quantization)",
        len(layer_markers),
        sorted({str(m.get("format")) for m in layer_markers.values()}),
    )
    return ComfyQuantizedTextEncoder(
        quant_config=quant_config,
        weights_file=weights_file,
        layer_count=len(layer_markers),
    )
