# SPDX-License-Identifier: Apache-2.0
from flliper.multimodal_gen.configs.pipeline_configs.qwen_image21 import (
    QwenImage21PipelineConfig,
)
from flliper.multimodal_gen.configs.sample.qwenimage21 import QwenImage21SamplingParams
from flliper.multimodal_gen.runtime.disaggregation.roles import RoleType
from flliper.multimodal_gen.runtime.pipelines_core import LoRAPipeline
from flliper.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from flliper.multimodal_gen.runtime.pipelines_core.stages import (
    ComfyUILatentPreparationStage,
)
from flliper.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.qwen_image21 import (
    QwenImage21ComfyUIConditionStage,
    QwenImage21DenoisingStage,
    QwenImage21EncodingStage,
    QwenImage21InputValidationStage,
    prepare_qwen21_mu,
)


class QwenImage21Pipeline(LoRAPipeline, ComposedPipelineBase):
    pipeline_name = "QwenImage21Pipeline"
    # Config for a ComfyUI single-file DiT, which has no model_index.json.
    pipeline_config_cls = QwenImage21PipelineConfig
    sampling_params_cls = QwenImage21SamplingParams
    _required_config_modules = [
        "processor",
        "text_encoder",
        "transformer",
        "vae",
        "scheduler",
    ]

    def _load_config(self):
        model_index = super()._load_config()
        sample_sigmas = model_index.pop("sample_sigmas", None)
        if self.server_args.pipeline_config.sample_sigmas is None:
            self.server_args.pipeline_config.sample_sigmas = sample_sigmas
        return model_index

    def _get_extra_allowed_modules_for_role(self, role, task_name):
        # The encoder section encodes the reference images, and the denoiser
        # section decodes its own latents (the VAE is ~250 MiB): both keep the VAE.
        allowed = super()._get_extra_allowed_modules_for_role(role, task_name)
        if role in (RoleType.ENCODER, RoleType.DENOISER):
            allowed.add("vae")
        return allowed

    def _should_add_stage_for_role(self, role_affinity, stage_name):
        if self._disagg_role == RoleType.DENOISER and role_affinity == RoleType.DECODER:
            return True
        return super()._should_add_stage_for_role(role_affinity, stage_name)

    def create_pipeline_stages(self, server_args):
        self.add_stage(QwenImage21InputValidationStage())
        self.add_stage_factory(
            RoleType.ENCODER,
            lambda: QwenImage21EncodingStage(
                self.get_module("text_encoder"),
                self.get_module("processor"),
                self.get_module("vae"),
                self.get_module("scheduler"),
            ),
            "conditioning_stage",
        )
        self.add_standard_latent_preparation_stage()
        self.add_standard_timestep_preparation_stage(
            prepare_extra_kwargs=[prepare_qwen21_mu]
        )
        self.add_stage_factory(
            RoleType.DENOISER,
            lambda: QwenImage21DenoisingStage(
                transformer=self.get_module("transformer"),
                scheduler=self.get_module("scheduler"),
            ),
            "denoising_stage",
        )
        self.add_standard_decoding_stage()

    def create_comfyui_stages(self, server_args):
        if server_args.enable_cfg_parallel:
            # ComfyUI owns CFG; each CFG rank would recompute the same DiT call.
            raise ValueError(
                "enable_cfg_parallel is not supported for Qwen-Image 2.1 in "
                "ComfyUI mode; use sp_degree or tp_size"
            )
        transformer = self.get_module("transformer")
        scheduler = self.get_module("scheduler")
        self.add_stages(
            [
                ComfyUILatentPreparationStage(scheduler, transformer),
                QwenImage21ComfyUIConditionStage(),
                QwenImage21DenoisingStage(transformer, scheduler),
            ]
        )


EntryClass = QwenImage21Pipeline
