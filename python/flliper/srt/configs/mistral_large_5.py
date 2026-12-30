# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 family (NemoChonk) -- configuration from a Mistral-native ``params.json`` and the checkpoint's names.

The model is a stack of BLOCKS: one mixer (``M`` Gated DeltaProduct, ``*`` sparse MQA) and at most one feed-forward (``-``
dense, ``E`` latent shortcut MoE). ``params.json`` counts SUBLAYERS (``n_layers`` = the length of ``hybrid_layer_pattern``,
72 for NemoChonk-Nano) and the checkpoint names its tensors by sublayer (``layers.<sublayer>.``): a mixer's tensors under the
mixer's position, a feed-forward's (its norm, its residual connection, router, experts) under the feed-forward's position.
This file turns both into block terms.

Fremdprojekte (uebernommen als Rechenvorschrift / Abbildung, nicht als Code-Abhaengigkeit):
  * mistral/Mistral5-NemoChonk-Preview (vLLM fork @16916ca, Apache-2.0): ``vllm/models/mistral/common/layer_pattern.py``
    (pattern -> blocks), ``vllm/transformers_utils/configs/mistral.py:_remap_mistral_large5_args`` (field meanings and the
    values the implementation requires), ``.../mistral_large5/nvidia/model.py:map_ml5_weight_name`` (name families).
  * sgl-project/sglang PR #59290 (Apache-2.0): ``configs/mistral_large_5.py`` -- the same mapping onto the Nemotron Shortcut
    stack, which counts a dense MLP as a layer of its own (44 layers); flliper keeps the reference's 40 blocks, because the
    states (GDP state, K/V rows) and Form B's layer lists are per block.
"""
from __future__ import annotations

import functools
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from transformers.configuration_utils import PretrainedConfig

logger = logging.getLogger(__name__)

MISTRAL_LARGE_5_MODEL_TYPE = "mistral_large_5"
MISTRAL_LARGE_5_ARCH = "MistralLarge5ForCausalLM"

MIXER_GDP = "gdp"
MIXER_ATTN = "attn"
FFN_NONE = "none"
FFN_DENSE = "dense"
FFN_MOE = "moe"


@dataclass(frozen=True)
class BlockSpec:
    idx: int
    mixer: str                 # MIXER_GDP | MIXER_ATTN
    ffn: str                   # FFN_NONE | FFN_DENSE | FFN_MOE
    mixer_sublayer: int        # ``layers.<n>.`` of the mixer's tensors
    ffn_sublayer: Optional[int]


def parse_hybrid_layer_pattern(pattern: str) -> List[BlockSpec]:
    """``M`` / ``*`` open a block, ``-`` / ``E`` give the block before them its feed-forward (at most one)."""
    blocks: List[BlockSpec] = []
    for pos, sym in enumerate(pattern):
        if sym in "M*":
            blocks.append(BlockSpec(len(blocks), MIXER_GDP if sym == "M" else MIXER_ATTN, FFN_NONE, pos, None))
        elif sym in "-E" and blocks and blocks[-1].ffn_sublayer is None:
            last = blocks[-1]
            blocks[-1] = BlockSpec(last.idx, last.mixer, FFN_DENSE if sym == "-" else FFN_MOE, last.mixer_sublayer, pos)
        else:
            raise ValueError(f"unexpected {sym!r} at position {pos} of hybrid_layer_pattern {pattern!r}: a block is a mixer "
                             "(M or *) and at most one feed-forward (- or E)")
    return blocks


@functools.lru_cache(maxsize=16)
def _blocks_of(pattern: str) -> Tuple[BlockSpec, ...]:
    return tuple(parse_hybrid_layer_pattern(pattern))


def is_mistral_large_5_params(params: Dict[str, Any]) -> bool:
    return bool(params.get("gdp")) and bool(params.get("hybrid_layer_pattern"))


class MistralLarge5VisionConfig(PretrainedConfig):
    """nemochonk-1219 (f2): the checkpoint's Pixtral tower (params.json ``vision_encoder``: 30 layers x 2048, patch 14, 2 x 2 patch
    merge, images up to 1540 px) under Pixtral's own field names (``models/pixtral.VisionEncoderArgs`` reads them), plus the names
    the in-rank vision stage reads off any tower's config (``pdflip/vision_victim.encode_work_for``, ``vision_rank_runner._tower_
    width``): ``num_heads``, ``in_channels``, ``temporal_patch_size``, ``out_hidden_size`` (the text width the adapter writes),
    ``deepstack_visual_indexes`` (none)."""

    model_type = "mistral_large_5_vision"
    #: how the checkpoint spells the tower: these top-level prefixes, names 1:1 the module's (``pdflip/vision_rank_runner``)
    tower_family = "mistral-pixtral"

    def __init__(self, hidden_size: int = 2048, num_channels: int = 3, image_size: int = 1540, patch_size: int = 14,
                 intermediate_size: int = 6144, num_hidden_layers: int = 30, num_attention_heads: int = 16,
                 rope_theta: float = 10000.0, image_token_id: int = 10, image_break_token_id: int = 12,
                 image_end_token_id: int = 13, adapter_bias: bool = False, spatial_merge_size: int = 2,
                 add_pre_mm_projector_layer_norm: bool = True, mm_projector_id: str = "patch_merge",
                 projector_gelu_tanh_approximate: bool = True, max_image_size: Optional[int] = None,
                 out_hidden_size: int = 3072, **kwargs):
        self.hidden_size = hidden_size
        self.num_channels = num_channels
        self.image_size = image_size
        self.max_image_size = max_image_size or image_size
        self.patch_size = patch_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.rope_theta = rope_theta
        self.image_token_id = image_token_id
        self.image_break_token_id = image_break_token_id
        self.image_end_token_id = image_end_token_id
        self.adapter_bias = adapter_bias
        self.spatial_merge_size = spatial_merge_size
        self.add_pre_mm_projector_layer_norm = add_pre_mm_projector_layer_norm
        self.mm_projector_id = mm_projector_id
        self.projector_gelu_tanh_approximate = projector_gelu_tanh_approximate
        self.out_hidden_size = out_hidden_size
        # the stage's names
        self.num_heads = num_attention_heads
        self.in_channels = num_channels
        self.temporal_patch_size = 1
        self.deepstack_visual_indexes: List[int] = []
        super().__init__(**kwargs)


#: nemochonk-1219 (f2): the top-level names of the tower in the checkpoint (``map_checkpoint_name`` assigns them KIND_VISION)
VISION_TOWER_PREFIXES = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")


def vision_served(env: Optional[Dict[str, str]] = None) -> bool:
    """Does this process family serve images? The tower (3.1 GiB BF16) is never resident beside the experts: Form B LEASES
    it per image request (``formhp_vision``: FLLIPER_FORMHP_VISION=lease, the launch's default for this model -- ``arg_groups/
    overrides._mistral_large_5_overrides``). Every other boot builds no tower and takes no image: named at the front."""
    from flliper.srt.formhp_vision import formhp_vision_lease_active

    return formhp_vision_lease_active(env)


def image_transform_ready() -> Tuple[bool, str]:
    """Can THIS process turn an image into the model's pixels? mistral_common does it (``tokens/tokenizers/image.transform_
    image``: resize with opencv's INTER_AREA, normalise) and has no other way: without an importable ``cv2`` every image --
    the stand-in the chat request is encoded with included -- raises ImportError. -> (ready, why not)."""
    try:
        from mistral_common.imports import is_opencv_installed

        if is_opencv_installed():
            return True, ""
    except Exception as exc:  # noqa: BLE001 -- a mistral_common without the check: named
        return False, f"mistral_common's image support cannot be read ({type(exc).__name__}: {str(exc)[:120]})"
    return False, ("opencv (cv2) is not importable in this image: mistral_common resizes and normalises an image with it and "
                   "has no other path -- install opencv-python-headless (python/pyproject.toml names it)")


def publish_vision_lease_default(hf_config: Any) -> bool:
    """The launch's default for this model under Form B: a start that names no vision mode LEASES the checkpoint's tower
    per image request (the word the Qwen start chain's launcher publishes for an unset --pdflip-vision). Published into the
    environment of THIS process -- the one every rank and the front inherit theirs from -- unless the start names a mode
    itself (any other value = no tower is served, images are refused by name), the boot is not Form B, or the checkpoint
    carries no tower. Idempotent; True when this call published it.

    Called by whoever decides FIRST whether the boot takes images (``decide_images``: the launch's first ModelConfig) and by
    the launch's overrides. f2 published it in the overrides only -- which are handed the hf_config of a ModelConfig that
    had already decided: that first config said 'Multimodal is DISABLED ... Image requests are refused by name' in a boot
    that served images (device 20.12., one line of the start process; every later config was right)."""
    import os

    from flliper.srt.formhp_vision import VISION_LEASE, VISION_LEASE_ENV

    if getattr(hf_config, "vision_config", None) is None:
        return False
    if str(os.environ.get("FLLIPER_FORMHP", "") or "").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    if str(os.environ.get(VISION_LEASE_ENV, "") or "").strip():
        return False
    os.environ[VISION_LEASE_ENV] = VISION_LEASE
    logger.info("Lease the vision tower per image request for %s under Form B (%s=%s; nothing resident, "
                "no plan post).", "DeepSeek-V4.1" if getattr(hf_config, "model_type", "") == "deepseek_v41" else "Mistral Large 5", VISION_LEASE_ENV, VISION_LEASE)
    return True


def decide_images(hf_config: Any) -> Tuple[bool, str]:
    """ModelConfig's question for this architecture, in the order it must be asked: first the launch's default
    (``publish_vision_lease_default``), then ``images_served`` on the process's environment."""
    publish_vision_lease_default(hf_config)
    return images_served(hf_config)


def images_served(hf_config: Any, env: Optional[Dict[str, str]] = None) -> Tuple[bool, str]:
    """Does this boot take images for a Mistral Large 5 checkpoint? -> (yes, the reason when not). Three things must hold:
    the checkpoint carries a tower, the Form B vision lease runs (``vision_served``: no tower is ever resident), and the
    process can prepare an image (``image_transform_ready``). ``ModelConfig`` decides ``enable_multimodal`` with it, once,
    by name -- a boot that cannot take images is a text server and refuses an image at the front."""
    if getattr(hf_config, "vision_config", None) is None:
        return False, "the checkpoint carries no vision tower"
    if not vision_served(env):
        return False, ("the Pixtral tower is served by the Form B vision lease only (FLLIPER_FORMHP=1 with "
                       "FLLIPER_FORMHP_VISION=lease, the launch's default under Form B)")
    return image_transform_ready()


class MistralLarge5Config(PretrainedConfig):
    """Text configuration. Field names of the sizes follow flliper's hybrid models where one exists
    (``linear_*`` as in qwen3_next), the rest is named after what it is."""

    model_type = MISTRAL_LARGE_5_MODEL_TYPE

    def __init__(self, hidden_size: int = 3072, hybrid_layer_pattern: str = "", num_attention_heads: int = 16,
                 num_key_value_heads: int = 1, head_dim: int = 256, intermediate_size: int = 12288, rms_norm_eps: float = 1e-5,
                 vocab_size: int = 262144, max_position_embeddings: int = 1048576, activation_clamp: float = 16.0,
                 linear_num_heads: int = 24, linear_key_head_dim: int = 128, linear_value_head_dim: int = 64,
                 linear_conv_kernel_dim: int = 4, linear_num_householder: int = 3,
                 linear_decay_lower_bound: Optional[float] = None,
                 index_topk: int = 2048, index_n_heads: int = 4, index_head_dim: int = 128, index_norm_eps: float = 1e-6,
                 dsa_fp8_indexer: bool = True, dsa_fp8_kv_cache: bool = True,
                 n_routed_experts: int = 512, num_experts_per_tok: int = 10, routed_scaling_factor: float = 1.0,
                 moe_intermediate_size: int = 4096, moe_latent_size: int = 768, n_shared_experts: int = 1,
                 router_bias_space: str = "score", use_load_balancing_bias: bool = True, experts_format: str = "mxfp4",
                 exl3_dense_bits: Optional[Dict[str, int]] = None, mtp_shortcut_norm: bool = True,
                 num_residual_streams: int = 3, wide_residual_max_forget: float = 0.1,
                 lm_head_in_fp32: bool = True, mtp_depth: int = 0, has_vision: bool = False,
                 vision_config: Optional[Any] = None,
                 tie_word_embeddings: bool = False, **kwargs):
        self.hidden_size = hidden_size
        self.hybrid_layer_pattern = hybrid_layer_pattern
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.rms_norm_eps = rms_norm_eps
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.activation_clamp = activation_clamp
        self.linear_num_heads = linear_num_heads
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_num_householder = linear_num_householder
        self.linear_decay_lower_bound = linear_decay_lower_bound
        self.index_topk = index_topk
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_norm_eps = index_norm_eps
        self.dsa_fp8_indexer = dsa_fp8_indexer
        self.dsa_fp8_kv_cache = dsa_fp8_kv_cache
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.routed_scaling_factor = routed_scaling_factor
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.n_shared_experts = n_shared_experts
        self.router_bias_space = router_bias_space
        self.use_load_balancing_bias = use_load_balancing_bias
        self.experts_format = experts_format
        #: formhp-422b-1222: the MTP layer has its own ``shortcut_moe_pre_norm`` (the 95B: router and routed experts read the layer INPUT); False = the
        #: checkpoint ships none (the 422B): they read what the shared expert reads, the normed residual AFTER the attention
        self.mtp_shortcut_norm = bool(mtp_shortcut_norm)
        #: formhp-422b-1222: {model target: bits} of the dense projections the checkpoint ships as EXL3 (models/ml5_exl3.dense_table); None = none
        self.exl3_dense_bits = dict(exl3_dense_bits) if exl3_dense_bits else None
        self.num_residual_streams = num_residual_streams
        self.wide_residual_max_forget = wide_residual_max_forget
        self.lm_head_in_fp32 = lm_head_in_fp32
        self.mtp_depth = mtp_depth
        self.has_vision = has_vision
        # nemochonk-1219 (f2): the tower's configuration (None: a checkpoint without one) and the ids the prompt marks an image
        # with ([IMG] rows closed by [IMG_BREAK] / [IMG_END]); ``image_token_id`` is what the runtime's multimodal path reads
        if isinstance(vision_config, dict):
            vision_config = MistralLarge5VisionConfig(
                **{k: v for k, v in vision_config.items() if k not in ("model_type", "transformers_version")})
        self.vision_config = vision_config
        if vision_config is not None:
            self.image_token_id = self.image_token_index = int(vision_config.image_token_id)
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    # ---- derived -----------------------------------------------------------------------------------------------------
    @property
    def blocks(self) -> List[BlockSpec]:
        """A list of the caller's own. The pattern is parsed once: the boot's plan and the loader ask per checkpoint tensor (58 686
        times in the plan alone, 8 of its 32 s under the profiler, on every rank)."""
        return list(_blocks_of(self.hybrid_layer_pattern))

    @property
    def num_hidden_layers(self) -> int:              # blocks, not sublayers
        return sum(1 for s in self.hybrid_layer_pattern if s in "M*")

    @num_hidden_layers.setter
    def num_hidden_layers(self, value):              # PretrainedConfig.__init__ may try to set it; the pattern decides
        pass

    @property
    def gdp_q_dim(self) -> int:
        return self.linear_num_heads * self.linear_key_head_dim

    @property
    def gdp_k_dim(self) -> int:
        return self.linear_num_heads * self.linear_num_householder * self.linear_key_head_dim

    @property
    def gdp_v_dim(self) -> int:
        return self.linear_num_heads * self.linear_num_householder * self.linear_value_head_dim

    @property
    def gdp_out_dim(self) -> int:
        return self.linear_num_heads * self.linear_value_head_dim

    @property
    def gdp_conv_dim(self) -> int:
        return self.gdp_q_dim + self.gdp_k_dim + self.gdp_v_dim

    @property
    def gdp_state_shape(self) -> Tuple[int, int, int]:
        """[heads, value dim, key dim] float32 per GDP block and sequence."""
        return (self.linear_num_heads, self.linear_value_head_dim, self.linear_key_head_dim)

    @property
    def moe_block_ids(self) -> List[int]:
        return [b.idx for b in self.blocks if b.ffn == FFN_MOE]

    # ---- the runtime's pools (nemochonk-1219 s4): what the hybrid machinery reads off a config ------------------------------------
    @property
    def gdp_layer_ids(self) -> List[int]:
        """Blocks whose mixer keeps a recurrent state (the runtime's state pool has one layer for each)."""
        return [b.idx for b in self.blocks if b.mixer == MIXER_GDP]

    @property
    def full_attention_layer_ids(self) -> List[int]:
        """Blocks whose mixer keeps K/V rows (the runtime's K/V pool has one layer for each)."""
        return [b.idx for b in self.blocks if b.mixer == MIXER_ATTN]

    @property
    def sparse_mqa_index_head_dim(self) -> Optional[int]:
        """Width of the token-exact index key a sparse-MQA K/V pool keeps beside every K/V row -- what the runtime's pool builder
        and pool sizing read off a config. None unless the sequence state lives in the runtime's pools (``FLLIPER_ML5_STATE=pool``):
        with the model's own buffers the runtime's pool holds no key."""
        return int(self.index_head_dim) if state_mode() == "pool" else None

    @property
    def mamba2_cache_params(self):
        """The GDP state of one request in the runtime's state pool: the conv window ``(conv_dim, kernel - 1)`` in the model
        dtype and ``S`` ``(heads, value dim, key dim)`` float32 per GDP block. The pool's shape class is the one every hybrid
        model uses: its conv width ``intermediate + 2 * groups * state`` is GDP's ``R H V + (R + 1) H K`` with
        ``intermediate = R H V`` and ``groups = (R + 1) H / 2`` (the form of sglang PR 59290, ``NemotronShortcutLayout``).
        The trunk is never sharded: under an uneven rank plan (Form B, ``--rank-tp-ratio 1,0,0``) the host holds all of it and a
        peer a zero-width state, as with every hybrid model there."""
        world, rank = 1, None
        try:
            from flliper.srt.distributed.utils import tp_plan_active
            from flliper.srt.runtime_context import get_parallel

            size = int(get_parallel().attn_tp_size)
            if tp_plan_active(size):
                world, rank = size, int(get_parallel().attn_tp_rank)
        except Exception:  # noqa: BLE001 -- no server context (a planner run, a test): the unsharded shape
            pass
        return self._gdp_cache_params(world, rank)

    @property
    def mamba2_cache_params_host(self):
        """:attr:`mamba2_cache_params` of the rank that holds the trunk, whatever rank asks (the planner's posts must be the
        same on every rank: a peer's own state shape is zero-width)."""
        return self._gdp_cache_params(1, None)

    def _gdp_cache_params(self, world: int, rank):
        from flliper.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape, mamba2_state_dtype

        r, h = int(self.linear_num_householder), int(self.linear_num_heads)
        if ((r + 1) * h) % 2:
            raise ValueError(f"Mistral Large 5: (householder + 1) x heads = {(r + 1) * h} is odd -- the state pool's conv shape "
                             "counts key-sized groups in pairs")
        shape = Mamba2StateShape.create(
            tp_world_size=world, intermediate_size=r * h * int(self.linear_value_head_dim), n_groups=(r + 1) * h // 2,
            num_heads=h, head_dim=int(self.linear_value_head_dim), state_size=int(self.linear_key_head_dim),
            conv_kernel=int(self.linear_conv_kernel_dim), tp_rank=rank, tp_units=h)
        if shape.conv_dim != self.gdp_conv_dim:
            raise ValueError(f"Mistral Large 5: the state pool's conv width {shape.conv_dim} is not the GDP row {self.gdp_conv_dim}")
        return Mamba2CacheParams(shape=shape, layers=self.gdp_layer_ids, dtype=mamba2_state_dtype(self))


def _require(name: str, got, want) -> None:
    if got != want:
        raise ValueError(f"Mistral Large 5: params.json {name}={got!r}; this implementation computes {want!r} only")


def mistral_large_5_config_dict(params: Dict[str, Any]) -> Dict[str, Any]:
    """kwargs of :class:`MistralLarge5Config` from a ``params.json`` dict. Anything the implementation does not compute is
    refused by name instead of being run as something else."""
    gdp, moe, dsa = params["gdp"], params["moe"], params["dsa"]
    wide = params["residual"]["wide_residual"]
    pattern = params["hybrid_layer_pattern"]
    _require("layer_naming_convention", params.get("layer_naming_convention"), "megatron")
    _require("ffn_type", params.get("ffn_type"), "squared_relu")
    _require("nope", params.get("nope"), "nope")
    _require("yarn", params.get("yarn"), None)
    _require("moe.shortcut_moe_pos1", moe.get("shortcut_moe_pos1"), True)
    _require("moe.expert_latent_rms_norm", moe.get("expert_latent_rms_norm"), True)
    _require("moe.renorm_strategy", moe.get("renorm_strategy", "NORMALIZED_SIGMOID"), "NORMALIZED_SIGMOID")
    _require("moe.num_expert_groups", moe.get("num_expert_groups", 1), 1)
    _require("moe.first_k_dense_replace", moe.get("first_k_dense_replace", 0), 0)
    _require("gdp.output_gate", gdp.get("output_gate"), "mamba2")
    _require("gdp.n_qk_heads == gdp.n_v_heads", gdp["n_qk_heads"] == gdp["n_v_heads"], True)
    _require("len(hybrid_layer_pattern) == n_layers", len(pattern) == params["n_layers"], True)
    _require("residual.wide_residual.wide_embedding", bool(wide.get("wide_embedding", False)), False)
    decay = gdp.get("decay") or {"activation": "softplus", "lower_bound": gdp.get("decay_lower_bound")}
    _require("gdp.decay.activation", decay.get("activation"), "softplus")
    sharing = dsa.get("sharing")
    if sharing is not None:
        modes = sharing.split(",")
        _require("len(dsa.sharing) == n_layers", len(modes) == len(pattern), True)
        for pos, (sym, mode) in enumerate(zip(pattern, modes)):
            _require(f"dsa.sharing[{pos}] for {sym!r}", mode, "full" if sym == "*" else "off")
    if moe.get("experts_fake_quant") not in ("mxfp4", None):
        raise ValueError(f"Mistral Large 5: moe.experts_fake_quant={moe.get('experts_fake_quant')!r} not supported")
    parse_hybrid_layer_pattern(pattern)
    mtp = params.get("mtp") or {}
    return dict(
        hidden_size=params["dim"], hybrid_layer_pattern=pattern, num_attention_heads=params["n_heads"],
        num_key_value_heads=params["n_kv_heads"], head_dim=params["head_dim"], intermediate_size=params["hidden_dim"],
        rms_norm_eps=params["norm_eps"], vocab_size=params["vocab_size"],
        max_position_embeddings=params.get("max_position_embeddings") or params.get("max_seq_len") or 128000,
        activation_clamp=float(params["squared_relu_tanh_clamp_scale"]),
        linear_num_heads=gdp["n_qk_heads"], linear_key_head_dim=gdp["qk_head_dim"], linear_value_head_dim=gdp["v_head_dim"],
        linear_conv_kernel_dim=gdp["conv_kernel_size"], linear_num_householder=gdp["num_householder"],
        linear_decay_lower_bound=decay.get("lower_bound"),
        index_topk=int(dsa["topk"]), index_n_heads=int(dsa["n_heads"]), index_head_dim=int(dsa["head_dim"]),
        index_norm_eps=float(dsa.get("norm_eps", 1e-6)), dsa_fp8_indexer=bool(dsa.get("fp8_indexer", True)),
        dsa_fp8_kv_cache=bool(dsa.get("fp8_kv_cache", False)),
        n_routed_experts=moe["num_experts"], num_experts_per_tok=moe["num_experts_per_tok"],
        routed_scaling_factor=float(moe.get("routed_scale", 1.0)), moe_intermediate_size=moe["expert_hidden_dim"],
        moe_latent_size=moe["expert_latent_dim"], n_shared_experts=moe.get("num_shared_experts", 1),
        router_bias_space=moe.get("router_bias_space", "score"),
        use_load_balancing_bias=bool(moe.get("use_load_balancing_bias", True)),
        # formhp-422b-1222: an EXL3 export keeps the release's params.json (``PackMxfp4RoutedExperts`` included); what its tensors are says the
        # ``quantization_config`` of its config.json, which :func:`read_params` hands along
        experts_format=("exl3" if str((params.get("quantization_config") or {}).get("quant_method") or "").lower() == "exl3" else
                        "mxfp4" if (params.get("converted") or {}).get("PackMxfp4RoutedExperts") else "bf16"),
        num_residual_streams=wide["num_residuals"], wide_residual_max_forget=float(wide["retention"]["max_forget"]),
        lm_head_in_fp32=bool(params.get("unemb_logits_in_fp32", False)),
        mtp_depth=int(mtp.get("depth", 0)) if mtp.get("n_layers") else 0,
        has_vision=params.get("vision_encoder") is not None,
        vision_config=(dict(params["vision_encoder"], out_hidden_size=params["dim"])
                       if params.get("vision_encoder") is not None else None),
        tie_word_embeddings=bool(params.get("tied_embeddings", False)),
        architectures=[MISTRAL_LARGE_5_ARCH], torch_dtype="bfloat16",
    )


PARAMS_FILE = "params.json"
#: the shard index: the release's own name first, an HF-style export's second
INDEX_FILES = ("consolidated.safetensors.index.json", "model.safetensors.index.json")


def read_params(model_dir: Any) -> Optional[Dict[str, Any]]:
    """formhp-422b-1222: the checkpoint's ``params.json`` as a dict, with the ``quantization_config`` of a ``config.json`` beside it when that names EXL3
    (an EXL3 export ships both files; the release ships no ``config.json``). None = no readable params.json of this architecture."""
    import json
    import os

    try:
        with open(os.path.join(str(model_dir or ""), PARAMS_FILE), encoding="utf-8") as fh:
            params = json.load(fh)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(params, dict) or not is_mistral_large_5_params(params):
        return None
    if "quantization_config" not in params:
        try:
            with open(os.path.join(str(model_dir), "config.json"), encoding="utf-8") as fh:
                q = (json.load(fh) or {}).get("quantization_config")
        except (OSError, ValueError, TypeError, AttributeError):
            q = None
        if isinstance(q, dict) and str(q.get("quant_method") or "").lower() == "exl3":
            params["quantization_config"] = q
    return params


def mtp_has_shortcut_norm(model_dir: Any) -> bool:
    """Does the checkpoint's MTP layer ship ``shortcut_moe_pre_norm`` (:class:`MistralLarge5Config` ``mtp_shortcut_norm``)? True without a readable
    index or without an MTP layer (nothing to decide)."""
    import json

    try:
        with open(index_path(model_dir), encoding="utf-8") as fh:
            names = json.load(fh)["weight_map"]
    except (OSError, ValueError, KeyError):
        return True
    return "mtp_layers.0.shortcut_moe_pre_norm.weight" in names or "mtp_layers.0.gate.weight" not in names


def index_path(model_dir: Any) -> str:
    """The checkpoint's shard index (:data:`INDEX_FILES`); FileNotFoundError names both when neither is there."""
    import os

    for f in INDEX_FILES:
        p = os.path.join(str(model_dir or ""), f)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"{model_dir}: no {' / '.join(INDEX_FILES)}")


def declared_config_view(model_dir: Any) -> Any:
    """nemochonk-1219 (k1): the config of a Mistral Large 5 checkpoint DIRECTORY in the shape a reader of a ``config.json`` expects,
    or None (no directory / no ``params.json`` of this architecture there). A Mistral-format checkpoint ships ``params.json`` and no
    ``config.json``; the server builds its config from it (:func:`mistral_large_5_config_dict`). A process that only DECLARES the
    model before a server exists -- the pdflip launcher (``launcher._model_config``, ``form.checkpoint_arch``) -- reads the same
    dict here plus the three declarations such readers ask a ``config.json`` for: ``num_hidden_layers`` (the blocks),
    ``layer_types`` (``full_attention`` for the sparse-MQA blocks, ``linear_attention`` for the GDP blocks -- the markers
    ``server_args.declared_layer_kinds_from_config`` reads) and ``num_experts`` (the routed experts a layer). Never raises."""
    try:
        params = read_params(model_dir)
        if params is None:
            return None
        view = dict(mistral_large_5_config_dict(params))
        cfg = mistral_large_5_config_from_params(params)
        full = set(int(i) for i in cfg.full_attention_layer_ids)
        n = len(cfg.blocks)
        view.setdefault("num_hidden_layers", n)
        view.setdefault("layer_types", ["full_attention" if i in full else "linear_attention" for i in range(n)])
        view.setdefault("num_experts", int(view.get("n_routed_experts") or 0))
        return view
    except Exception:  # noqa: BLE001 -- a declaration read: the caller names what is missing
        return None


def mistral_large_5_config_from_params(params: Dict[str, Any]) -> MistralLarge5Config:
    return MistralLarge5Config(**mistral_large_5_config_dict(params))


# ----------------------------------------------------------------------------------------------------------------------
# checkpoint names
# ----------------------------------------------------------------------------------------------------------------------
_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
_CONN = {"reader.read_logit": "read_logit", "writer.write_logit": "write_logit",
         "writer.discount.retention_logit": "retention_logit"}
_GDP = {"wq.weight": "wq", "wk.weight": "wk", "wv.weight": "wv", "wo_gate.weight": "wo_gate", "w_decay.weight": "w_decay",
        "w_beta.weight": "w_beta", "wo.weight": "wo", "q_conv1d.weight": "q_conv1d", "k_conv1d.weight": "k_conv1d",
        "v_conv1d.weight": "v_conv1d", "decay.A_log": "A_log", "decay.dt_bias": "dt_bias", "o_norm.weight": "o_norm"}
_ATTN = {"wq.weight": "wq", "wk.weight": "wk", "wv.weight": "wv", "wo.weight": "wo",
         "indexer.q_input_norm.weight": "indexer.q_norm_weight", "indexer.q_input_norm.bias": "indexer.q_norm_bias",
         "indexer.wq_b.weight": "indexer.wq", "indexer.wk.weight": "indexer.wk",
         "indexer.k_norm.weight": "indexer.k_norm_weight", "indexer.k_norm.bias": "indexer.k_norm_bias",
         "indexer.weights_proj.weight": "indexer.weights_proj"}
_MOE = {"gate.weight": "gate", "router_biases": "router_biases", "routed_expert_down_proj.weight": "down_proj",
        "routed_expert_norm.weight": "latent_norm", "routed_expert_up_proj.weight": "up_proj",
        "shared_experts.w1.weight": "shared_w1", "shared_experts.w2.weight": "shared_w2",
        "shortcut_moe_pre_norm.weight": "shortcut_norm", "shortcut_moe_reader.read_logit": "shortcut_read_logit"}
_TOP = {"tok_embeddings.weight": "embed_tokens", "norm.weight": "norm", "output.weight": "lm_head",
        "wide_residual_readout.read_logit": "readout_logit"}
_VISION_PREFIXES = VISION_TOWER_PREFIXES + (
                    "mm_embeddings.vision_encoder.", "mm_embeddings.patch_merger.", "mm_embeddings.pre_mm_projector_norm.",
                    "mm_embeddings.vision_language_projection.")
QSCALE_SUFFIX = ".qscale_weight"

# what a checkpoint tensor is to the text model
KIND_PARAM = "param"            # (target parameter name, expert index or None)
KIND_FP8_SCALE = "fp8-scale"    # QAT block scales of a BF16 weight (FP8-E4M3, 1 x 32): knowledge about ``target``
KIND_MTP = "mtp"                # multi-token-prediction head: not part of the text forward
KIND_VISION = "vision"          # Pixtral tower: not part of the text forward


@dataclass(frozen=True)
class Assignment:
    kind: str
    target: Optional[str] = None
    expert: Optional[int] = None


_MTP_TOP = {"mtp_linear.weight": "proj", "mtp_norm.weight": "norm", "mtp_norm_e.weight": "norm_e", "mtp_norm_h.weight": "norm_h"}
_MTP_LAYER = "mtp_layers.0."


def map_mtp_name(name: str) -> Assignment:
    """What the checkpoint tensor ``name`` (``mtp_*``) is to the MTP head (``models.mistral_large_5.MistralLarge5MTPHead``):
    the input fusion (``mtp_norm_e`` / ``mtp_norm_h`` / ``mtp_linear``), the ONE repeated layer ``mtp_layers.0`` (sparse MQA
    with its own indexer, the latent MoE with 512 routed experts, on a plain residual: no connection tensors, no shortcut
    reader) and the final ``mtp_norm``. The layer's tensor families are the text blocks' (the same tables). Raises
    ``KeyError`` for a name of no known family."""
    if name.endswith(QSCALE_SUFFIX):
        return Assignment(KIND_FP8_SCALE, map_mtp_name(name[: -len(QSCALE_SUFFIX)] + ".weight").target)
    if name in _MTP_TOP:
        return Assignment(KIND_PARAM, _MTP_TOP[name])
    if not name.startswith(_MTP_LAYER):
        raise KeyError(f"Mistral Large 5 MTP: checkpoint tensor {name!r} belongs to no known family (one layer: {_MTP_LAYER}*)")
    rest = name[len(_MTP_LAYER):]
    if rest == "attention_norm.weight":
        return Assignment(KIND_PARAM, "attn_norm")
    if rest == "ffn_norm.weight":
        return Assignment(KIND_PARAM, "ffn_norm")
    if rest.startswith("attention.") and rest[len("attention."):] in _ATTN:
        return Assignment(KIND_PARAM, "mixer." + _ATTN[rest[len("attention."):]])
    if rest in _MOE and rest != "shortcut_moe_reader.read_logit":
        return Assignment(KIND_PARAM, "moe." + _MOE[rest])
    e = _EXPERT_RE.match(rest)
    if e is not None:
        return Assignment(KIND_PARAM, f"moe.experts_{e.group(2)}_" + ("packed" if e.group(3) == "weight" else "scale"), int(e.group(1)))
    raise KeyError(f"Mistral Large 5 MTP: {name!r} is not a tensor of the MTP layer")


def sublayer_index(blocks: List[BlockSpec]) -> Dict[int, BlockSpec]:
    """sublayer position -> block. The checkpoint (megatron naming) stores a MoE's tensors -- router, experts, shared
    expert, ``ffn_norm``, ``ffn_connection``, the shortcut read -- under the MIXER's position (the ``E`` positions carry no
    tensors), a dense feed-forward's under its own ``-`` position. As the reference (``map_ml5_weight_name``) the mapping
    goes by block: the tensor's family decides what it is, whichever of the block's positions it is filed under."""
    out: Dict[int, BlockSpec] = {}
    for b in blocks:
        out[b.mixer_sublayer] = b
        if b.ffn_sublayer is not None:
            out[b.ffn_sublayer] = b
    return out


def map_checkpoint_name(name: str, blocks: List[BlockSpec], index: Optional[Dict[int, BlockSpec]] = None) -> Assignment:
    """What the checkpoint tensor ``name`` is. Raises ``KeyError`` for a name of no known family -- an unknown tensor is a
    finding, not something to skip."""
    if name.endswith(QSCALE_SUFFIX):
        base = map_checkpoint_name(name[: -len(QSCALE_SUFFIX)] + ".weight", blocks, index)
        if base.kind != KIND_PARAM:
            return base
        return Assignment(KIND_FP8_SCALE, base.target)
    if name.startswith("mtp_"):
        return Assignment(KIND_MTP)
    if name.startswith(_VISION_PREFIXES) or ".image_tokens_fake_quantizer" in name:
        return Assignment(KIND_VISION)
    if name in _TOP:
        return Assignment(KIND_PARAM, _TOP[name])
    if name == "mm_embeddings.tok_embeddings.weight":
        return Assignment(KIND_PARAM, "embed_tokens")
    m = _LAYER_RE.match(name)
    if m is None:
        raise KeyError(f"Mistral Large 5: checkpoint tensor {name!r} belongs to no known family")
    index = index if index is not None else sublayer_index(blocks)
    sub, rest = int(m.group(1)), m.group(2)
    if sub not in index:
        raise KeyError(f"Mistral Large 5: {name!r}: sublayer {sub} is not in the pattern")
    block = index[sub]
    pre = f"blocks.{block.idx}."
    if rest.startswith("attention_connection."):
        return Assignment(KIND_PARAM, pre + "mixer_conn." + _CONN[rest[len("attention_connection."):]])
    if rest == "attention_norm.weight":
        return Assignment(KIND_PARAM, pre + "input_norm")
    if rest.startswith("attention."):
        table = _GDP if block.mixer == MIXER_GDP else _ATTN
        key = rest[len("attention."):]
        if key in table:
            return Assignment(KIND_PARAM, pre + "mixer." + table[key])
        raise KeyError(f"Mistral Large 5: {name!r} is not a tensor of a {block.mixer} mixer")
    if block.ffn != FFN_NONE:
        if rest.startswith("ffn_connection."):
            return Assignment(KIND_PARAM, pre + "ffn_conn." + _CONN[rest[len("ffn_connection."):]])
        if rest == "ffn_norm.weight":
            return Assignment(KIND_PARAM, pre + "ffn_norm")
    if block.ffn == FFN_DENSE:
        if rest in ("ffn.ffn.w1.weight", "ffn.ffn.w2.weight"):
            return Assignment(KIND_PARAM, pre + "mlp." + rest.split(".")[2])
    elif block.ffn == FFN_MOE:
        if rest in _MOE:
            return Assignment(KIND_PARAM, pre + "moe." + _MOE[rest])
        e = _EXPERT_RE.match(rest)
        if e is not None:
            eid, proj, what = int(e.group(1)), e.group(2), e.group(3)
            return Assignment(KIND_PARAM, pre + f"moe.experts_{proj}_" + ("packed" if what == "weight" else "scale"), eid)
    raise KeyError(f"Mistral Large 5: {name!r} is not a tensor of block {block.idx} ({block.mixer} mixer, {block.ffn} "
                   "feed-forward)")


# ----------------------------------------------------------------------------------------------------------------------
# the sequence state's home (nemochonk-1219 s4)
# ----------------------------------------------------------------------------------------------------------------------
STATE_ENV = "FLLIPER_ML5_STATE"
#: ``pool`` (the default since s4e): K/V + indexer rows in the runtime's K/V pool, the GDP state in the runtime's state pool (the
#: hybrid machinery every other linear-attention model uses: prefix cache, HiCache, K/V in host RAM). ``static`` / ``dict``: the
#: model's own buffers (s3a; the comparison path -- a server then needs --disable-radix-cache and --attention-backend triton, and
#: a script that builds the model outside a server sets FLLIPER_ML5_STATE=static). Served on the device 19.12. (nc-serve boots
#: 4 .. 8, karte/serve/pool_boot_8.log: needle chain 58872 tokens 96 of 96, follow-up turns 1.4 .. 2.3 s from the prefix cache).
STATE_MODES = ("static", "dict", "pool")
STATE_DEFAULT = "pool"
MISTRAL_LARGE_5_MTP_ARCH = "MistralLarge5MTP"
GDP_BACKEND = "flliper.srt.layers.attention.linear.gdp_backend.GDPAttnBackend"


def state_mode() -> str:
    import os

    mode = (os.environ.get(STATE_ENV, "") or STATE_DEFAULT).strip().lower()
    if mode not in STATE_MODES:
        raise ValueError(f"{STATE_ENV}={mode!r}: one of {STATE_MODES}")
    return mode


def register_runtime_pools() -> bool:
    """Under ``FLLIPER_ML5_STATE=pool`` Mistral Large 5 is one of the runtime's hybrid linear-attention models (the registry every
    such model enters through): the runner then builds the state pool from :attr:`MistralLarge5Config.mamba2_cache_params`, the
    hybrid K/V pool for :attr:`MistralLarge5Config.full_attention_layer_ids` and the hybrid attention backend (GDP backend +
    ``--attention-backend sparse_mqa``). Any other mode: not registered, the runtime sees a plain model (as before). -> registered."""
    if state_mode() != "pool":
        return False
    from flliper.srt.configs.linear_attn_model_registry import (LinearAttnModelSpec, get_linear_attn_spec_by_arch,
                                                               register_linear_attn_model)

    if get_linear_attn_spec_by_arch(MISTRAL_LARGE_5_ARCH) is None:
        register_linear_attn_model(LinearAttnModelSpec(
            config_class=MistralLarge5Config, backend_class_name=GDP_BACKEND,
            arch_names=[MISTRAL_LARGE_5_ARCH, MISTRAL_LARGE_5_MTP_ARCH], uses_mamba_radix_cache=True, support_mamba_cache=True,
            support_mamba_cache_extra_buffer=True))
    return True


register_runtime_pools()
