# SPDX-License-Identifier: Apache-2.0
"""``model_type: deepseek_v41`` -- the nested ``config.json`` (``text_config`` / ``vision_config``) as one flat text config with the names the
runtime reads (``hidden_size``, ``num_hidden_layers``, ``vocab_size``, ...); every key of ``text_config`` stays readable under its own name."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from transformers.configuration_utils import PretrainedConfig


class DeepseekV41VisionConfig(PretrainedConfig):
    """The checkpoint's ``vision_config`` (32 layers x 1024, patches of 14 pixels, 3 x 3 of them a token), and the names the in-rank vision stage reads off any tower's config (``pdflip/vision_rank_runner``)."""

    model_type = "deepseek_v41_vision"
    #: whose tensors, module and work memory the stage takes (``vision_rank_runner.TowerFamily``)
    tower_family = "deepseek-v41"

    def __init__(self, num_hidden_layers: int = 32, hidden_size: int = 1024, num_attention_heads: int = 16, intermediate_size: int = 2816, patch_size: int = 14, rope_theta: float = 10000.0, downsample_ratio: int = 3,
                 max_image_tokens: int = 1024, min_pixels: int = 295936, max_wh_ratio: Optional[int] = None, out_hidden_size: int = 5120, image_token_id: int = 129264, **kwargs):
        self.num_hidden_layers, self.hidden_size, self.num_attention_heads, self.intermediate_size = num_hidden_layers, hidden_size, num_attention_heads, intermediate_size
        self.patch_size, self.rope_theta, self.downsample_ratio = patch_size, rope_theta, downsample_ratio
        self.max_image_tokens, self.min_pixels, self.max_wh_ratio = max_image_tokens, min_pixels, max_wh_ratio
        #: the text's width, and the token every place of an image has in a prompt until its content's number takes its place
        self.out_hidden_size, self.image_token_id = out_hidden_size, image_token_id
        self.num_channels = self.in_channels = 3
        self.num_heads, self.spatial_merge_size, self.temporal_patch_size = num_attention_heads, downsample_ratio, 1
        self.deepstack_visual_indexes: List[int] = []
        super().__init__(**kwargs)


def decide_images(hf_config: Any) -> Tuple[bool, str]:
    """Does this start take images? -> (yes, why not). No encoder is ever resident: Form B's vision lease encodes an image before its prompt is read, and that is what a start does that says nothing about it
    (``FLLIPER_FORMHP_VISION=off``: no images, a request with one is refused by name)."""
    from flliper.srt.configs.mistral_large_5 import publish_vision_lease_default, vision_served

    if getattr(hf_config, "vision_config", None) is None:
        return False, "the checkpoint has no image encoder"
    publish_vision_lease_default(hf_config)
    if not vision_served():
        return False, "they are switched off (FLLIPER_FORMHP_VISION; lease, the default, serves them)"
    return True, ""


class DeepseekV41Config(PretrainedConfig):
    model_type = "deepseek_v41"
    #: a token's place is its number in the prompt, an image's too: a rank loads no processor to work places out (``managers/scheduler``)
    plain_positions = True

    def __init__(self, text_config: Optional[Any] = None, vision_config: Optional[Any] = None, **kwargs):
        text = dict(text_config.to_dict() if isinstance(text_config, PretrainedConfig) else (text_config or {}))
        for k in ("model_type", "architectures", "transformers_version"):
            text.pop(k, None)
        rope = text.pop("rope_scaling", None)
        for k, v in text.items():
            kwargs.setdefault(k, v)
        kwargs.pop("rope_scaling", None)
        #: the runtime sizes its K/V pool from ``head_dim``; this model keeps its rows itself (models/deepseek_v41.V41State) and reads its own widths from
        #: the checkpoint, so the pool holds token slots only: 32 B a token in one layer instead of 2 KiB (2 GiB at a context of 1M)
        self.attention_head_dim = kwargs.get("head_dim")
        kwargs["head_dim"] = 8
        super().__init__(**kwargs)
        #: the model reads its rotary table from the checkpoint's own config (models/deepseek_v41.V41Config); the runtime is not handed a scaling to apply
        self.yarn = rope
        seen = vision_config if isinstance(vision_config, dict) or vision_config is None else vision_config.to_dict()
        if seen and int(seen.get("num_hidden_layers") or 0) > 0:
            seen = {k: v for k, v in seen.items() if k not in ("model_type", "transformers_version", "architectures", "dtype", "torch_dtype")}
            self.vision_config = DeepseekV41VisionConfig(**{**seen, "out_hidden_size": int(self.hidden_size), "image_token_id": int(getattr(self, "image_token_id", None) or 129264)})
