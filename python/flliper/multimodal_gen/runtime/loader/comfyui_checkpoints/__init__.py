# SPDX-License-Identifier: Apache-2.0
"""ComfyUI single-file checkpoints the fork can read.

Importing this package registers the per-model specs. Only Qwen-Image 2.1 is
carried (SGLang f101650 also has FLUX, LTX-2, MiniMax-H3, Qwen-Image, Z-Image).
"""

from flliper.multimodal_gen.runtime.loader.comfyui_checkpoints import (  # noqa: F401
    qwen_image21,
)
from flliper.multimodal_gen.runtime.loader.comfyui_checkpoints.spec import (
    _SPEC_REGISTRY,
    ComfyUICheckpointSpec,
    get_comfyui_checkpoint_spec,
    get_registered_comfyui_pipeline_names,
    is_comfyui_single_file,
)


def find_comfyui_spec_for_dit(dit_cls_name: str) -> ComfyUICheckpointSpec | None:
    """The spec whose DiT class is ``dit_cls_name``, or None."""
    for spec in _SPEC_REGISTRY.values():
        if spec.dit_cls_name == dit_cls_name:
            return spec
    return None


__all__ = [
    "ComfyUICheckpointSpec",
    "find_comfyui_spec_for_dit",
    "get_comfyui_checkpoint_spec",
    "get_registered_comfyui_pipeline_names",
    "is_comfyui_single_file",
]
