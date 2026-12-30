# SPDX-License-Identifier: Apache-2.0
"""Comfy per-layer quantization markers: read, validate, resolve.

``inspect_comfy_quant_markers`` and its helpers are SGLang f101650
``runtime/utils/quantization_utils.py`` lines 104-413, unchanged. They live in
their own module because the fork's ``quantization_utils`` is the July state
and does not import the newer config classes.

``resolve_comfy_checkpoint_quantization`` is cut down to the one format the
fork can serve today: ``int8_tensorwise`` (ConvRot INT8). The other Comfy
formats upstream resolves (W4A8, W4A4, comfy FP8, NVFP4, MXFP8) have no layer
implementation here and are refused by name.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from safetensors import safe_open

from flliper.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)


def _merge_comfy_quant_marker(
    markers: dict[str, dict[str, Any]], prefix: str, marker: dict[str, Any]
) -> None:
    # Headers may summarize a layer whose tensor marker includes more fields.
    previous = markers.setdefault(prefix, {})
    if any(key in previous and previous[key] != value for key, value in marker.items()):
        raise ValueError(f"Conflicting Comfy quantization markers for {prefix!r}")
    previous.update(marker)


# Model prefixes ComfyUI strips before matching _quantization_metadata layer names.
_COMFY_MODEL_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "model.")


def _checkpoint_prefix(layer: str, names: set[str]) -> str:
    """The checkpoint name of a _quantization_metadata layer.

    Some converters write layer names relative to the diffusion model
    (``blocks.0.attn.qkv_proj``) while the tensors keep the full prefix.
    """
    if f"{layer}.weight" in names:
        return layer
    for model_prefix in _COMFY_MODEL_PREFIXES:
        if f"{model_prefix}{layer}.weight" in names:
            return model_prefix + layer
    return layer


def inspect_comfy_quant_markers(
    safetensors_list: list[str],
    param_name_mapper: Callable[[str], str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Read and validate Comfy's tensor-level quantization markers."""
    checkpoint_meta: dict[str, tuple[str, tuple[int, ...]]] = {}
    raw_markers: dict[str, dict[str, Any]] = {}
    marked_dtype_weight_prefixes: set[str] = set()
    global_quant_formats: set[str] = set()
    metadata_markers: list[tuple[str, str, dict[str, Any]]] = []

    for path in safetensors_list:
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            metadata = checkpoint.metadata() or {}
            if quant_format := metadata.get("quant_format"):
                global_quant_formats.add(quant_format.lower())
            serialized_metadata = metadata.get("_quantization_metadata")
            if serialized_metadata is not None:
                try:
                    metadata_config = json.loads(serialized_metadata)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid _quantization_metadata in {path}"
                    ) from exc
                if not isinstance(metadata_config, dict):
                    raise ValueError(
                        f"_quantization_metadata in {path} must contain an object"
                    )
                metadata_layers = metadata_config.get("layers")
                if not isinstance(metadata_layers, dict):
                    raise ValueError(
                        f"_quantization_metadata in {path} must contain a layers object"
                    )
                for prefix, marker in metadata_layers.items():
                    if not isinstance(marker, dict):
                        raise ValueError(
                            f"Comfy quantization metadata for {prefix!r} must be an object"
                        )
                    metadata_markers.append((path, prefix, marker))
            keys = list(checkpoint.keys())
            names = set(keys)
            for path_, prefix, marker in metadata_markers:
                if path_ == path:
                    _merge_comfy_quant_marker(
                        raw_markers, _checkpoint_prefix(prefix, names), marker
                    )
            for key in keys:
                tensor_slice = checkpoint.get_slice(key)
                checkpoint_meta[key] = (
                    tensor_slice.get_dtype(),
                    tuple(tensor_slice.get_shape()),
                )
                if key.endswith(".weight") and tensor_slice.get_dtype() in (
                    "F8_E4M3",
                    "I8",
                    "U8",
                ):
                    marked_dtype_weight_prefixes.add(key.removesuffix(".weight"))
                if not key.endswith(".comfy_quant"):
                    continue
                try:
                    marker = json.loads(checkpoint.get_tensor(key).numpy().tobytes())
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise ValueError(
                        f"Invalid Comfy quantization marker {key!r} in {path}"
                    ) from exc
                if not isinstance(marker, dict):
                    raise ValueError(
                        f"Comfy quantization marker {key!r} must contain a JSON object"
                    )
                prefix = key.removesuffix(".comfy_quant")
                _merge_comfy_quant_marker(raw_markers, prefix, marker)

    if global_quant_formats == {"mxfp8"}:
        for prefix in marked_dtype_weight_prefixes:
            weight_meta = checkpoint_meta[f"{prefix}.weight"]
            scale_meta = checkpoint_meta.get(f"{prefix}.weight_scale")
            weight_dtype, weight_shape = weight_meta
            if (
                weight_dtype != "F8_E4M3"
                or len(weight_shape) != 2
                or weight_shape[1] % 32 != 0
                or scale_meta != ("U8", (weight_shape[0], weight_shape[1] // 32))
            ):
                raise ValueError(
                    f"MXFP8 layer {prefix!r} has incompatible weight/scale metadata: "
                    f"{weight_meta} and {scale_meta}"
                )
            raw_markers.setdefault(prefix, {"format": "mxfp8"})

    missing_markers = marked_dtype_weight_prefixes - raw_markers.keys()
    if missing_markers:
        raise ValueError(
            "Quantized weights are missing comfy_quant metadata: "
            f"{sorted(missing_markers)[:5]}"
        )

    for prefix, marker in raw_markers.items():
        marker_format = marker.get("format")
        required = {f"{prefix}.weight", f"{prefix}.weight_scale"}
        if marker_format == "asym_w4a8_int8":
            required = {
                f"{prefix}.weight",
                f"{prefix}.weight_s_rel",
                f"{prefix}.weight_s_channel",
            }
        if marker_format == "nvfp4":
            required.add(f"{prefix}.weight_scale_2")
        if marker_format not in (
            "float8_e4m3fn",
            "int8_tensorwise",
            "asym_w4a8_int8",
            "convrot_w4a4",
            "nvfp4",
        ):
            continue
        missing = required - checkpoint_meta.keys()
        if missing:
            raise ValueError(
                f"Comfy layer {prefix!r} is missing checkpoint tensors: "
                f"{sorted(missing)}"
            )
        if marker_format == "float8_e4m3fn":
            marker["_activation_scheme"] = (
                "static" if f"{prefix}.input_scale" in checkpoint_meta else "dynamic"
            )
            continue
        if marker_format == "asym_w4a8_int8":
            weight_dtype, weight_shape = checkpoint_meta[f"{prefix}.weight"]
            scale_dtype, scale_shape = checkpoint_meta[f"{prefix}.weight_s_rel"]
            channel_dtype, channel_shape = checkpoint_meta[f"{prefix}.weight_s_channel"]
            group_size = int(marker.get("group_size", 16))
            if group_size < 4:
                raise ValueError(
                    f"Comfy W4A8 layer {prefix!r} has invalid group_size={group_size}"
                )
            if weight_dtype != "I8" or scale_dtype != "F8_E4M3":
                raise ValueError(
                    f"Comfy W4A8 layer {prefix!r} needs I8 weights and FP8 "
                    f"group scales, got {weight_dtype} and {scale_dtype}"
                )
            if channel_dtype != "F32":
                raise ValueError(
                    f"Comfy W4A8 layer {prefix!r} needs F32 channel scales, "
                    f"got {channel_dtype}"
                )
            if len(weight_shape) != 2:
                raise ValueError(
                    f"Comfy W4A8 layer {prefix!r} needs a 2D packed weight, "
                    f"got {weight_shape}"
                )
            logical_input_size = weight_shape[1] * 2
            expected_scale_shape = (weight_shape[0], logical_input_size // group_size)
            if scale_shape != expected_scale_shape or channel_shape != (
                weight_shape[0],
            ):
                raise ValueError(
                    f"Comfy W4A8 layer {prefix!r} has incompatible weight/scale "
                    f"shapes: {weight_shape}, {scale_shape}, and {channel_shape}"
                )
            codebook_key = f"{prefix}.weight_codebook"
            correction_key = f"{prefix}.weight_correction"
            marker["_has_codebook"] = codebook_key in checkpoint_meta
            marker["_has_correction"] = correction_key in checkpoint_meta
            if marker["_has_codebook"] and checkpoint_meta[codebook_key] != (
                "F32",
                (16,),
            ):
                raise ValueError(
                    f"Comfy W4A8 layer {prefix!r} needs an F32[16] codebook"
                )
            expected_correction = (
                logical_input_size // group_size,
                weight_shape[0],
            )
            if marker["_has_correction"] and checkpoint_meta[correction_key] != (
                "F32",
                expected_correction,
            ):
                raise ValueError(
                    f"Comfy W4A8 layer {prefix!r} has an incompatible correction tensor"
                )
            continue
        if marker_format == "convrot_w4a4":
            weight_dtype, weight_shape = checkpoint_meta[f"{prefix}.weight"]
            scale_dtype, scale_shape = checkpoint_meta[f"{prefix}.weight_scale"]
            if weight_dtype != "I8" or scale_dtype != "F32":
                raise ValueError(
                    f"Comfy W4A4 layer {prefix!r} needs I8 packed weights and "
                    f"F32 scales, got {weight_dtype} and {scale_dtype}"
                )
            if len(weight_shape) != 2 or scale_shape != (weight_shape[0],):
                raise ValueError(
                    f"Comfy W4A4 layer {prefix!r} has incompatible weight/scale "
                    f"shapes: {weight_shape} and {scale_shape}"
                )
            logical_input_size = weight_shape[1] * 2
            convrot_group_size = int(marker.get("convrot_groupsize", 256))
            if convrot_group_size not in (16, 64, 256):
                raise ValueError(
                    f"Comfy W4A4 layer {prefix!r} has unsupported "
                    f"convrot_groupsize={convrot_group_size}"
                )
            if logical_input_size % 64 or logical_input_size % convrot_group_size:
                raise ValueError(
                    f"Comfy W4A4 layer {prefix!r} has input size "
                    f"{logical_input_size}, incompatible with quant_group_size=64 "
                    f"and convrot_groupsize={convrot_group_size}"
                )
            continue
        if marker_format == "nvfp4":
            weight_dtype, weight_shape = checkpoint_meta[f"{prefix}.weight"]
            scale_dtype, scale_shape = checkpoint_meta[f"{prefix}.weight_scale"]
            scale_2_dtype, scale_2_shape = checkpoint_meta[f"{prefix}.weight_scale_2"]
            if weight_dtype != "U8" or scale_dtype != "F8_E4M3":
                raise ValueError(
                    f"Comfy NVFP4 layer {prefix!r} needs U8 packed weights and "
                    f"FP8 block scales, got {weight_dtype} and {scale_dtype}"
                )
            if scale_2_dtype != "F32" or scale_2_shape not in ((), (1,)):
                raise ValueError(
                    f"Comfy NVFP4 layer {prefix!r} needs a scalar F32 "
                    f"weight_scale_2, got {scale_2_dtype}{scale_2_shape}"
                )
            if len(weight_shape) != 2:
                raise ValueError(
                    f"Comfy NVFP4 layer {prefix!r} needs a 2D packed weight, "
                    f"got {weight_shape}"
                )
            logical_input_size = weight_shape[1] * 2
            expected_scale_shape = (weight_shape[0], logical_input_size // 16)
            if logical_input_size % 16 or scale_shape != expected_scale_shape:
                raise ValueError(
                    f"Comfy NVFP4 layer {prefix!r} has incompatible weight/scale "
                    f"shapes: {weight_shape} and {scale_shape}"
                )
            pre_quant_scale_key = f"{prefix}.pre_quant_scale"
            marker["_has_pre_quant_scale"] = pre_quant_scale_key in checkpoint_meta
            if marker["_has_pre_quant_scale"]:
                pre_scale_dtype, pre_scale_shape = checkpoint_meta[pre_quant_scale_key]
                if pre_scale_dtype not in ("BF16", "F16", "F32") or (
                    pre_scale_shape != (logical_input_size,)
                ):
                    raise ValueError(
                        f"Comfy NVFP4 layer {prefix!r} has an incompatible "
                        f"pre_quant_scale: {pre_scale_dtype}{pre_scale_shape}"
                    )
            continue
        if marker_format != "int8_tensorwise":
            continue
        weight_dtype, weight_shape = checkpoint_meta[f"{prefix}.weight"]
        scale_dtype, scale_shape = checkpoint_meta[f"{prefix}.weight_scale"]
        if weight_dtype == "I8" and scale_dtype == "F32" and scale_shape == ():
            if len(weight_shape) != 2:
                raise ValueError(
                    f"Comfy tensorwise INT8 layer {prefix!r} needs a 2D weight, "
                    f"got {weight_shape}"
                )
            marker["_is_tensorwise_scalar"] = True
            continue
        if weight_dtype != "I8" or scale_dtype != "F32":
            raise ValueError(
                f"Comfy INT8 layer {prefix!r} needs I8 weights and F32 scales, "
                f"got {weight_dtype} and {scale_dtype}"
            )
        if len(weight_shape) != 2 or scale_shape != (weight_shape[0], 1):
            raise ValueError(
                f"Comfy INT8 layer {prefix!r} has incompatible weight/scale "
                f"shapes: {weight_shape} and {scale_shape}"
            )
        marker["_is_rowwise"] = True

    mapped_markers: dict[str, dict[str, Any]] = {}
    for prefix, marker in raw_markers.items():
        mapped_prefix = param_name_mapper(prefix) if param_name_mapper else prefix
        if mapped_prefix in mapped_markers:
            raise ValueError(
                f"Comfy markers collide after parameter mapping at {mapped_prefix!r}"
            )
        mapped_markers[mapped_prefix] = marker
    return mapped_markers



def resolve_comfy_checkpoint_quantization(
    layer_markers: dict[str, dict[str, Any]],
) -> QuantizationConfig | None:
    if not layer_markers:
        return None
    formats = sorted({str(marker.get("format")) for marker in layer_markers.values()})
    if formats == ["int8_tensorwise"]:
        from flliper.multimodal_gen.runtime.layers.quantization.configs.convrot_int8_config import (
            ConvRotInt8Config,
        )

        return ConvRotInt8Config(layer_markers=layer_markers)
    raise NotImplementedError(
        "Comfy quantization format(s) not carried into this build: "
        + ", ".join(formats)
        + " (only int8_tensorwise / ConvRot INT8 is)"
    )
