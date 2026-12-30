# SPDX-License-Identifier: Apache-2.0
"""Upscaling support for fLLiper diffusion pipelines."""

from flliper.multimodal_gen.runtime.postprocess.realesrgan_upscaler import (
    ImageUpscaler,
    batch_upscale_frames,
    upscale_frames,
)

__all__ = [
    "ImageUpscaler",
    "batch_upscale_frames",
    "upscale_frames",
]
