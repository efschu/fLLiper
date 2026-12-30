# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, ClassVar

import torch

from flliper.multimodal_gen.configs.models.dits.qwenimage21 import QwenImage21DitConfig
from flliper.multimodal_gen.configs.models.encoders.qwen3vl import Qwen3VLConfig
from flliper.multimodal_gen.configs.models.vaes.qwenimage21 import QwenImage21VAEConfig
from flliper.multimodal_gen.configs.pipeline_configs.base import ImagePipelineConfig
from flliper.multimodal_gen.configs.task_type import ModelTaskType
from flliper.multimodal_gen.runtime.platforms import current_platform
from flliper.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


@lru_cache(maxsize=4)
def _decode_scale_and_shift(latents_mean, latents_std, z_dim, device, dtype):
    # uploaded once per (device, dtype): a per-request upload blocks the host
    mean = torch.tensor(latents_mean, device=device, dtype=dtype).view(
        1, z_dim, 1, 1, 1
    )
    std = torch.tensor(latents_std, device=device, dtype=dtype).view(1, z_dim, 1, 1, 1)
    return std.reciprocal(), mean


@dataclass
class QwenImage21PipelineConfig(ImagePipelineConfig):
    native_only_components: tuple[str, ...] = ("transformer", "text_encoder", "vae")
    # performance_mode=speed must not switch torch.compile on for this model:
    # with it the first request took about 6 minutes and a 2048x2048 request did
    # not finish within 4 (dynamo hit its recompile limit per layer; 2026-11-29,
    # RTX 5090). Upstream keeps it off for this model as well.
    speed_mode_enable_torch_compile_by_default: ClassVar[bool] = False
    task_type: ModelTaskType = ModelTaskType.TI2I
    should_use_guidance: bool = False
    enable_autocast: bool = False
    # On by default in the fork: a full-frame 2048x2048 decode runs out of memory
    # on a 32 GiB card next to the resident DiT and encoder (measured 2026-11-29,
    # RTX 5090; tiled decode peaks at 24.2 GiB). Explicit CLI, config-file and
    # Python API values still take precedence.
    vae_tiling: bool = True
    vae_sp: bool = False
    vae_precision: str = "bf16"
    generator_device: str = "cpu"
    dit_config: QwenImage21DitConfig = field(default_factory=QwenImage21DitConfig)
    vae_config: QwenImage21VAEConfig = field(default_factory=QwenImage21VAEConfig)
    text_encoder_configs: tuple = field(default_factory=lambda: (Qwen3VLConfig(),))
    text_encoder_precisions: tuple[str, ...] = ("bf16",)
    sample_sigmas: list[float] | None = None

    def supports_dynamic_batching(self):
        # the scheduler excludes reference-image requests from cross-request merging
        return True

    def prepare_sigmas(self, sigmas, num_inference_steps):
        if sigmas is None:
            sigmas = self.sample_sigmas
        return list(self._prepare_sigmas(sigmas, num_inference_steps))

    def get_classifier_free_guidance_scale(self, batch, guidance_scale):
        return (
            batch.true_cfg_scale if batch.true_cfg_scale is not None else guidance_scale
        )

    def prepare_latent_shape(self, batch, batch_size, num_frames):
        return (
            batch_size,
            1,
            self.dit_config.in_channels,
            batch.height // 16,
            batch.width // 16,
        )

    def maybe_pack_latents(self, latents, batch_size, batch):
        return latents.reshape(batch_size, self.dit_config.in_channels, -1).transpose(
            1, 2
        )

    def shard_latents_for_sp(self, batch, latents):
        # the DiT shards only the target stream; its condition prefix stays replicated
        return latents, False

    def gather_latents_for_sp(self, latents, batch=None):
        return latents

    def prepare_pos_cond_kwargs(self, batch, device, rotary_emb, dtype):
        return batch.extra["qwen21_positive"]

    def prepare_neg_cond_kwargs(self, batch, device, rotary_emb, dtype=None):
        return batch.extra["qwen21_negative"]

    def post_denoising_loop(self, latents, batch):
        # decode consumes only target latents, not the condition prefix or its KV cache
        batch.extra.pop("qwen21_positive", None)
        batch.extra.pop("qwen21_negative", None)
        height, width = batch.extra.pop(
            "qwen21_latent_hw", (batch.height // 16, batch.width // 16)
        )
        return latents.transpose(1, 2).reshape(latents.shape[0], -1, 1, height, width)

    def get_decode_scale_and_shift(self, device, dtype, vae):
        ac = self.vae_config.arch_config
        return _decode_scale_and_shift(
            tuple(ac.latents_mean), tuple(ac.latents_std), ac.z_dim, device, dtype
        )

    def preprocess_condition_image(self, image, **kwargs):
        return image


def register():
    from flliper.multimodal_gen.configs.sample.qwenimage21 import (
        QwenImage21SamplingParams,
    )
    from flliper.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=QwenImage21SamplingParams,
        pipeline_config_cls=QwenImage21PipelineConfig,
        hf_model_paths=["Qwen/Qwen-Image-2.1", "Qwen/Qwen-Image-2.1-Turbo"],
        model_detectors=[lambda hf_id: "qwen-image-2.1" in hf_id.lower()],
    )
