# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/transformers_utils/configs/mistral.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import logging
import json
import os
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from transformers import AutoConfig, PretrainedConfig, WhisperConfig

from flliper.srt.utils import logger

from .common import (
    _cached_file_exists,
    _ensure_sub_configs,
    _remote_file_exists,
    download_from_hf,
)

logger = logging.getLogger(__name__)


def adapt_config_dict(
    config_dict: dict[str, Any], model: str, **kwargs
) -> tuple[dict, PretrainedConfig]:
    config_dict.update(kwargs)
    # nemochonk-1219: the Mistral Large 5 family (GDP / sparse-MQA hybrid: params.json carries ``gdp`` and
    # ``hybrid_layer_pattern``) has its own configuration class; nothing of the remaps below applies to it
    from flliper.srt.configs.mistral_large_5 import (
        MistralLarge5Config,
        is_mistral_large_5_params,
        mistral_large_5_config_dict,
    )

    if is_mistral_large_5_params(config_dict):
        # formhp-422b-1222: an EXL3 export of the family -- its quantization_config stands in the config.json beside params.json, the bit rates of its
        # dense projections in the shard headers
        from flliper.srt.configs.mistral_large_5 import read_params

        config_dict.setdefault("quantization_config", (read_params(model) or {}).get("quantization_config"))
        ml5 = mistral_large_5_config_dict(config_dict)
        from flliper.srt.configs.mistral_large_5 import mtp_has_shortcut_norm

        ml5["mtp_shortcut_norm"] = mtp_has_shortcut_norm(model)
        if ml5["experts_format"] == "exl3":
            from flliper.srt.models.ml5_exl3 import dense_table

            ml5["exl3_dense_bits"] = dense_table(model, MistralLarge5Config(**ml5))
        return ml5, MistralLarge5Config(**ml5)
    config_dict = _remap_general_mistral_args(config_dict)

    if bool(config_dict.get("quantization")):
        config_dict = _remap_mistral_quantization_args(config_dict)

    is_moe = bool(config_dict.get("moe"))
    is_mistral_large_3 = (
        is_moe and (config_dict["moe"].get("num_shared_experts") or 0) > 0
    )
    is_eagle = "eagle" in model.lower()
    is_mla_eagle = is_eagle and any(
        config_dict.get(k) is not None
        for k in ("kv_lora_rank", "q_lora_rank", "v_head_dim")
    )
    if is_eagle and not is_moe and is_mla_eagle:
        # Dense MLA EAGLE draft model (e.g. Mistral Small 4 EAGLE).
        # Uses MLA attention like MistralLarge3 but has no MoE layers.
        # Set model_type to deepseek_v3 for MLA support, and override
        # MoE fields so all layers are dense.
        config_dict["model_type"] = "deepseek_v3"
        config_dict["architectures"] = ["MistralLarge3ForCausalLMEagle"]
        num_layers = config_dict.get("num_hidden_layers", 0)
        config_dict["n_routed_experts"] = 1
        config_dict["first_k_dense_replace"] = num_layers
        config_dict["moe_layer_freq"] = 1
        config_dict["n_shared_experts"] = 0
        config_dict["n_group"] = 1
        config_dict["topk_group"] = 1
        config_dict["num_experts_per_tok"] = 1
        config_dict["moe_intermediate_size"] = 1
        config_dict["routed_scaling_factor"] = 1.0
        config_dict["topk_method"] = None
        config_dict["scoring_func"] = "softmax"
        config_dict["routing_method_type"] = 1
    elif is_eagle and not is_moe:
        # Dense GQA EAGLE draft model (e.g. Mistral Medium 3.5 EAGLE).
        # Routes to a Llama-backbone draft body — no MoE shimming required.
        config_dict["architectures"] = ["MistralForCausalLMEagle"]
        config_dict["model_type"] = "mistral"
        config_dict["rope_is_neox_style"] = False
        for mla_key in (
            "q_lora_rank",
            "qk_rope_head_dim",
            "qk_nope_head_dim",
            "kv_lora_rank",
            "v_head_dim",
        ):
            if config_dict.get(mla_key) is None:
                config_dict.pop(mla_key, None)
    elif is_moe:
        if is_mistral_large_3:
            config_dict = _remap_moe_args(config_dict)
            config_dict["model_type"] = "deepseek_v3"
            if is_eagle:
                config_dict["architectures"] = ["MistralLarge3ForCausalLMEagle"]
            else:
                config_dict["architectures"] = ["MistralLarge3ForCausalLM"]

            assert (
                "llama_4_scaling" in config_dict
            ), "MistralLarge3 expect llama4 scaling config."
            llama_4_scaling_config_keys = ["original_max_position_embeddings", "beta"]
            assert all(
                [
                    key in config_dict["llama_4_scaling"]
                    for key in llama_4_scaling_config_keys
                ]
            ), (
                "llama_4_scaling config should define the keys: "
                f"{','.join(llama_4_scaling_config_keys)}"
            )
        else:
            config_dict["architectures"] = ["MixtralForCausalLM"]
    else:
        config_dict["architectures"] = ["MistralForCausalLM"]
        config_dict["model_type"] = "mistral"
        # Mistral models use non-interleaved RoPE (is_neox_style=False),
        # unlike Llama which defaults to True.
        config_dict["rope_is_neox_style"] = False
        # Remove None-valued MLA fields that would shadow defaults in
        # model_config._derive_model_shapes (getattr returns None instead
        # of the fallback when the attribute exists but is None).
        for mla_key in (
            "q_lora_rank",
            "qk_rope_head_dim",
            "qk_nope_head_dim",
            "kv_lora_rank",
            "v_head_dim",
        ):
            if config_dict.get(mla_key) is None:
                config_dict.pop(mla_key, None)

    if bool(config_dict.get("yarn")):
        config_dict = _remap_mistral_yarn_args(config_dict)

    is_vision = bool(
        (config_dict.get("multimodal") or {}).get("vision_encoder_args")
        or config_dict.get("vision_encoder")
    )
    is_audio = bool(
        ((config_dict.get("multimodal") or {}).get("whisper_model_args") or {}).get(
            "encoder_args"
        )
    )

    assert not (is_vision and is_audio), "Vision and audio are mutually exclusive"

    if is_vision:
        config_dict = _remap_mistral_vision_args(config_dict)
    if is_audio:
        config_dict = _remap_mistral_audio_args(config_dict)

    config = PretrainedConfig.from_dict(config_dict)

    logger.debug("Initialized config %s", config)

    return config_dict, config


def _remap_mistral_vision_args(config: dict) -> dict:
    if config.get("multimodal"):
        vision_config = config.pop("multimodal")
    else:
        vision_config = config.pop("vision_encoder")

    quant_config = config.get("quantization_config")

    config = {
        "model_type": "pixtral",
        "architectures": ["PixtralForConditionalGeneration"],
        "text_config": config,
        "vision_config": {"model_type": "pixtral", **vision_config},
    }
    if quant_config:
        config["quantization_config"] = quant_config
    return config


def _remap_mistral_yarn_args(config: dict) -> dict:
    yarn_config_map = {
        "factor": "factor",
        "original_max_position_embeddings": "original_max_position_embeddings",
        "beta": "beta_fast",
        "alpha": "beta_slow",
        "apply_scale": "apply_yarn_scaling",
    }
    yarn_config = config.get("yarn") or {}
    config["rope_scaling"] = {
        "rope_type": "deepseek_yarn",
        "mscale_all_dim": 1,
    }
    # Include rope_theta in rope_scaling if present at the top level,
    # as transformers yarn validation requires it.
    if "rope_theta" in config:
        config["rope_scaling"]["rope_theta"] = config["rope_theta"]
    for old_name, new_name in yarn_config_map.items():
        if old_name in yarn_config:
            value = yarn_config.pop(old_name)
            if new_name is not None:
                config["rope_scaling"][new_name] = value

    assert len(yarn_config) == 0, f"Unparsed yarn config: {yarn_config}"

    return config


def _remap_general_mistral_args(config: dict) -> dict:
    # Mistral key -> HF key
    config_mapping = {
        "dim": "hidden_size",
        "norm_eps": "rms_norm_eps",
        "n_kv_heads": "num_key_value_heads",
        "n_layers": "num_hidden_layers",
        "n_heads": "num_attention_heads",
        "hidden_dim": "intermediate_size",
    }
    # HF key -> (Mistral key, default value)
    top_level_mapping_with_default = {
        "model_type": ("model_type", "transformer"),
        "hidden_act": ("activation", "silu"),
        "tie_word_embeddings": ("tied_embeddings", False),
        "max_seq_len": ("max_seq_len", 128_000),
        "max_position_embeddings": ("max_position_embeddings", 128_000),
    }

    for key, new_key in config_mapping.items():
        if key in config:
            config[new_key] = config.pop(key)

    for new_key, (key, default_value) in top_level_mapping_with_default.items():
        config[new_key] = config.pop(key, default_value)

    return config


def _remap_mistral_quantization_args(config: dict) -> dict:
    if config.get("quantization"):
        quantization = config.pop("quantization", {})
        if quantization.get("qformat_weight") == "fp8_e4m3":
            qscheme_act = quantization.get("qscheme_act")
            assert qscheme_act in (
                "NO_SCALES",
                "TENSOR",
                None,
            ), "Only NO_SCALES and TENSOR (default) are supported for qscheme_act"
            is_dynamic = qscheme_act == "NO_SCALES"
            config["quantization_config"] = {
                "quant_method": "fp8",
                "activation_scheme": "dynamic" if is_dynamic else "static",
            }
        else:
            raise ValueError(f"Found unknown quantization='{quantization}' in config")

    return config


def _remap_mistral_audio_args(config: dict) -> dict:
    whisper_args = config["multimodal"].pop("whisper_model_args")
    encoder_args = whisper_args["encoder_args"]
    downsample_args = whisper_args["downsample_args"]

    quant_config = config.get("quantization_config")
    config = {
        "model_type": "whixtral",
        "architectures": ["VoxtralForConditionalGeneration"],
        "text_config": PretrainedConfig.from_dict(config),
        "audio_config": WhisperConfig(
            num_mel_bins=encoder_args["audio_encoding_args"]["num_mel_bins"],
            window_size=encoder_args["audio_encoding_args"]["window_size"],
            sampling_rate=encoder_args["audio_encoding_args"]["sampling_rate"],
            hop_length=encoder_args["audio_encoding_args"]["hop_length"],
            downsample_factor=downsample_args["downsample_factor"],
            d_model=encoder_args["dim"],
            encoder_layers=encoder_args["n_layers"],
            encoder_ffn_dim=encoder_args["hidden_dim"],
            encoder_attention_heads=encoder_args["n_heads"],
            vocab_size=encoder_args["vocab_size"],
            max_source_positions=encoder_args["max_source_positions"],
            is_encoder_decoder=False,  # Override WhisperConfig default
        ),
    }
    if quant_config:
        config["quantization_config"] = quant_config
    return config


def _remap_moe_args(config: dict) -> dict:
    moe_config_map = {
        "route_every_n": "moe_layer_freq",
        "first_k_dense_replace": "first_k_dense_replace",
        "num_experts_per_tok": "num_experts_per_tok",
        "num_experts": "n_routed_experts",
        "expert_hidden_dim": "moe_intermediate_size",
        "routed_scale": "routed_scaling_factor",
        "num_shared_experts": "n_shared_experts",
        "num_expert_groups": "n_group",
        "num_expert_groups_per_tok": "topk_group",
    }
    moe_config = config.get("moe", {})
    for old_name, new_name in moe_config_map.items():
        if old_name in moe_config:
            value = moe_config.pop(old_name)
            config[new_name] = value

    config["topk_method"] = None
    config["scoring_func"] = "softmax"
    config["routing_method_type"] = 1  # RoutingMethodType.Renormalize

    return config


class MistralConfigParser:
    def get_hf_file_to_dict(
        self, file_name: str, model: str | Path, revision: str | None = "main"
    ):
        file_path = Path(model) / file_name
        if not file_path.is_file():
            raise FileNotFoundError(f"File not found {model}, {file_name}")

        with open(file_path) as file:
            return json.load(file)

    def _download_mistral_config_file(self, model, revision) -> dict:
        config_file_name = "params.json"
        config_dict = self.get_hf_file_to_dict(config_file_name, model, revision)
        if config_dict is None:
            raise ValueError(
                f"Failed to load mistral '{config_file_name}' config for model "
                f"{model}. Please check if the model is a mistral-format model "
                f"and if the config file exists."
            )
        assert isinstance(config_dict, dict)
        return config_dict

    def parse(
        self,
        model: str | Path,
        revision: str | None = None,
        **kwargs,
    ) -> tuple[dict, PretrainedConfig]:
        config_dict = self._download_mistral_config_file(model, revision)
        if config_dict.get("max_position_embeddings") is None:
            logger.warning(
                "The params.json file is missing 'max_position_embeddings'"
                " and could not get a value from the HF config."
                " Defaulting to 128000"
            )
            config_dict["max_position_embeddings"] = 128_000

        config_dict, config = adapt_config_dict(config_dict, model)

        # Mistral configs may define sliding_window as list[int]. Convert it
        # to int and add the layer_types list[str] to make it HF compatible
        if (sliding_window := getattr(config, "sliding_window", None)) and isinstance(
            sliding_window, list
        ):
            pattern_repeats = config.num_hidden_layers // len(sliding_window)
            layer_types = sliding_window * pattern_repeats
            config.layer_types = [
                "full_attention" if layer_type is None else "sliding_attention"
                for layer_type in layer_types
            ]
            config.sliding_window = next(filter(None, sliding_window), None)

        return config_dict, config


def is_mistral_model(name) -> bool:
    """Return True if *name* refers to a Mistral model needing the custom parser."""
    lower = str(name).lower()
    if "mistral-large-3" in lower or "mistral-small-4" in lower or "leanstral" in lower:
        return True
    # EAGLE drafts for Mistral targets OFTEN ship native-format only
    # (params.json + consolidated.safetensors, no config.json), so a name
    # carrying both "eagle" and "mistral" is a hint that the custom parser is
    # wanted. It is only a hint: the name states what the checkpoint is CALLED,
    # and the parser choice is about what FORMAT it is IN. Community EAGLE3
    # drafts for the same targets ship plain HF-format (config.json, no
    # params.json), and routing one of those here fails with
    # "File not found <dir>, params.json" -- at argument resolution, before any
    # weight load, with an error naming a file the checkpoint is not supposed
    # to have. Measured on cvalgian/EAGLE3-Mistral-Small-24B-Instruct-2501
    # against a Mistral-Small-24B FP8 target.
    #
    # So for a LOCAL path, let the filesystem answer the format question it is
    # the authority on; the name only decides when there is nothing to look at
    # (a bare HF repo id that has not been fetched yet).
    if "eagle" in lower and "mistral" in lower:
        native, hf = _local_config_formats(name)
        if native or hf:
            return native
        return True
    # nemochonk-1219: a LOCAL directory that holds params.json and NO config.json is native format whatever it is called
    # (mistralai/NemoChonk-Nano-95B-A7B-Preview ships exactly that; the HF parser could only answer "no config.json").
    # A repo id that is not fetched yet is decided by the family's name.
    native, hf = _local_config_formats(name)
    if native and not hf:
        return True
    if native:
        # formhp-422b-1222: an EXL3 export of the Mistral Large 5 family ships BOTH files; its config.json names keys no HF class of ours reads
        from flliper.srt.configs.mistral_large_5 import read_params

        if (read_params(str(name)) or {}).get("quantization_config"):
            return True
    if "nemochonk" in lower and not hf:
        return True
    return False


def _local_config_formats(name) -> tuple:
    """(has params.json, has config.json) for a local dir, else (False, False).

    Returning both -- rather than a single verdict -- keeps the caller's rule
    visible: a checkpoint carrying BOTH is native-first (that is what the
    Mistral releases look like), one carrying only config.json is HF, and a
    path that is not a local directory answers neither so the name decides.
    """
    import os

    try:
        if not os.path.isdir(str(name)):
            return (False, False)
        return (
            os.path.isfile(os.path.join(str(name), "params.json")),
            os.path.isfile(os.path.join(str(name), "config.json")),
        )
    except OSError:
        return (False, False)


@lru_cache(maxsize=2)
def load_mistral_config(
    model_path: str,
    trust_remote_code: bool = False,
    revision: Optional[str] = None,
):
    """Load and parse a Mistral model config via the custom params.json format.

    Returns a ``PretrainedConfig`` with dict sub-configs (text_config,
    vision_config) converted to proper AutoConfig objects.
    """
    local_path = download_from_hf(model_path)
    parser = MistralConfigParser()
    config_dict, parsed = parser.parse(local_path)
    from flliper.srt.configs.mistral_large_5 import MistralLarge5Config

    if isinstance(parsed, MistralLarge5Config):
        # nemochonk-1219: its own configuration class -- AutoConfig knows no such model_type, and there are no sub-configs
        return parsed

    with tempfile.NamedTemporaryFile(mode="w+", suffix=".json") as f:
        json.dump(config_dict, f)
        f.flush()
        loaded_config = AutoConfig.from_pretrained(
            f.name, trust_remote_code=trust_remote_code, revision=revision
        )
    _ensure_sub_configs(loaded_config, "text_config", "vision_config")

    return loaded_config


def wrap_as_pixtral(processor, config):
    """Wrap a tokenizer as a PixtralProcessor for Mistral vision models."""
    from transformers.models.pixtral.image_processing_pixtral import (
        PixtralImageProcessor,
    )
    from transformers.models.pixtral.processing_pixtral import (
        PixtralProcessor as HFPixtralProcessor,
    )

    vision_config = config.vision_config
    patch_size = vision_config.patch_size
    image_size = vision_config.image_size
    spatial_merge_size = getattr(vision_config, "spatial_merge_size", 1)

    effective_patch = patch_size * spatial_merge_size
    image_processor = PixtralImageProcessor(
        do_resize=True,
        size={"longest_edge": image_size},
        patch_size={"height": effective_patch, "width": effective_patch},
    )
    return HFPixtralProcessor(
        image_processor=image_processor,
        tokenizer=processor,
        patch_size=patch_size,
        spatial_merge_size=spatial_merge_size,
    )


# kwargs that MistralCommon tokenizers reject.
_MISTRAL_COMMON_REJECTED_KWARGS = frozenset(
    {
        "trust_remote_code",
        "tokenizer_revision",
        "use_fast",
        "_from_auto",
        "clean_up_tokenization_spaces",
    }
)

# Models whose tokenizer should be loaded from a different checkpoint.
_MISTRAL_TOKENIZER_REDIRECTS = {
    # TODO(Xinyuan): Remove this once we have a proper tokenizer for Devstral
    "mistralai/Devstral-Small-2505": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
}


def is_bare_tekken_checkpoint(tokenizer_name, revision=None) -> bool:
    """True iff the checkpoint ships tekken.json but no tokenizer.json.

    AutoTokenizer converts tekken.json on the fly, but the converter assigns
    BPE ids from rank 0, dropping the 1000 special-token slots that precede
    the BPE vocab in tekken's id space — every encoded id is shifted and
    generation produces garbage. Such checkpoints must load through the
    mistral-common backed tokenizer instead.
    """

    local_dir = Path(tokenizer_name)
    if local_dir.is_dir():
        if (local_dir / "tekken.json").is_file():
            # formhp-422b-1222: an EXL3 export of the Mistral Large 5 family ships a converted tokenizer.json beside the release's tekken.json -- without a
            # chat template and with the wrong regex (transformers says so at load); the release's own tokenizer is the one the model was trained with
            from flliper.srt.configs.mistral_large_5 import read_params

            if (read_params(str(tokenizer_name)) or {}).get("quantization_config"):
                return True
        return (local_dir / "tekken.json").is_file() and not (
            local_dir / "tokenizer.json"
        ).is_file()

    if _cached_file_exists(tokenizer_name, "tokenizer.json", revision):
        return False
    if _cached_file_exists(tokenizer_name, "tekken.json", revision):
        return True

    # Cold cache: the tokenizer loads before weights, so tekken.json isn't
    # cached yet on a first launch — HEAD-probe the hub to still detect it.
    if not _remote_file_exists(tokenizer_name, "tekken.json", revision):
        return False
    return not _remote_file_exists(tokenizer_name, "tokenizer.json", revision)


def retry_without_mistral_common_kwargs(tokenizer_name, *args, **common_kwargs):
    """Retry ``AutoTokenizer.from_pretrained`` without kwargs that MistralCommon rejects.

    Returns the loaded tokenizer, or *None* if the error is not a
    MistralCommon kwargs rejection.
    """
    from transformers import AutoTokenizer

    stripped = {
        k: v
        for k, v in common_kwargs.items()
        if k not in _MISTRAL_COMMON_REJECTED_KWARGS
    }
    return AutoTokenizer.from_pretrained(tokenizer_name, *args, **stripped)


def patch_mistral_common_tokenizer(tokenizer):
    """Patch MistralCommonTokenizer/Backend to be compatible with HF tokenizer API.

    MistralCommon tokenizers (used by Voxtral, Pixtral, etc.) reject several
    standard kwargs and lack some attributes that flliper expects.  We wrap the
    offending methods once at load time so that the rest of the codebase does
    not need any special-casing.
    """
    cls_name = type(tokenizer).__name__
    if "MistralCommon" not in cls_name:
        return tokenizer
    if getattr(tokenizer, "_mistral_common_patched", False):
        return tokenizer
    tokenizer._mistral_common_patched = True

    if not hasattr(tokenizer, "get_added_vocab"):
        tokenizer.get_added_vocab = lambda: {}

    # Keep the old no-op pad add working on transformers 5.12 MistralCommon.
    _orig_add_special_tokens = tokenizer.add_special_tokens

    def _safe_add_special_tokens(special_tokens_dict, *args, **kwargs):
        if set(special_tokens_dict) == {"pad_token"}:
            tokenizer.pad_token = special_tokens_dict["pad_token"]
            return 0
        return _orig_add_special_tokens(special_tokens_dict, *args, **kwargs)

    tokenizer.add_special_tokens = _safe_add_special_tokens

    # Set a chat_template containing "audio" so that flliper's content format
    # detector returns "openai" (which preserves audio_url extraction).
    if not hasattr(tokenizer, "chat_template") or tokenizer.chat_template is None:
        tokenizer.chat_template = "<!-- audio/image multimodal -->"

    _orig_convert = tokenizer.convert_tokens_to_ids

    def _safe_convert(val):
        try:
            return _orig_convert(val)
        except AssertionError:
            logger.debug(
                "convert_tokens_to_ids failed for %r, returning unk_token_id", val
            )
            return getattr(tokenizer, "unk_token_id", None)

    tokenizer.convert_tokens_to_ids = _safe_convert

    def _drop_kwargs(fn, keys):
        def wrapper(*args, **kwargs):
            for k in keys:
                kwargs.pop(k, None)
            return fn(*args, **kwargs)

        return wrapper

    tokenizer.decode = _drop_kwargs(tokenizer.decode, ["spaces_between_special_tokens"])
    tokenizer.batch_decode = _drop_kwargs(
        tokenizer.batch_decode, ["spaces_between_special_tokens"]
    )

    if hasattr(tokenizer, "_text_to_ids"):
        _orig_text_to_ids = tokenizer._text_to_ids
        marker_to_id = {
            "[IMG]": tokenizer.convert_tokens_to_ids("[IMG]"),
            "[IMG_BREAK]": tokenizer.convert_tokens_to_ids("[IMG_BREAK]"),
            "[IMG_END]": tokenizer.convert_tokens_to_ids("[IMG_END]"),
        }

        # nemochonk-1219 (f1): a text that IS one special token's piece encodes to that token. mistral_common never parses
        # special tokens out of text (rightly: user text is data), but the server resolves its markers by encoding them alone
        # -- scheduler.think_end_id, the reasoner grammar's think end, the thinking budget's markers: on NemoChonk
        # encode("[/THINK]") gave [40002, 10339, 46300, 1093] and think_end_id became 40002 ("[/"), so the reasoning counter
        # never saw the end of the think block. Only the WHOLE text counts; a marker inside other text stays text.
        special_exact = _special_piece_ids(tokenizer)

        def _text_to_ids_with_pixtral_markers(text, add_special_tokens):
            if isinstance(text, str) and text in special_exact:
                ids = [special_exact[text]]
                return tokenizer.build_inputs_with_special_tokens(ids) if add_special_tokens else ids
            if not isinstance(text, str) or not any(
                marker in text for marker in marker_to_id
            ):
                return _orig_text_to_ids(text, add_special_tokens)

            ids = []
            pos = 0
            while pos < len(text):
                next_marker = None
                next_idx = len(text)
                for marker in marker_to_id:
                    marker_idx = text.find(marker, pos)
                    if marker_idx != -1 and marker_idx < next_idx:
                        next_marker = marker
                        next_idx = marker_idx

                if next_marker is None:
                    ids.extend(_orig_text_to_ids(text[pos:], False))
                    break
                if next_idx > pos:
                    ids.extend(_orig_text_to_ids(text[pos:next_idx], False))
                ids.append(marker_to_id[next_marker])
                pos = next_idx + len(next_marker)

            if add_special_tokens:
                return tokenizer.build_inputs_with_special_tokens(ids)
            return ids

        tokenizer._text_to_ids = _text_to_ids_with_pixtral_markers

    tokenizer._orig_apply_chat_template = tokenizer.apply_chat_template

    def _adapt_placeholder_content_for_mistral_common(content):
        if not isinstance(content, list):
            return content

        if getattr(tokenizer, "_ml_image_standins", False):
            # nemochonk-1219 (f2): the multimodal processor of this model expands image blocks itself
            # (multimodal/processors/mistral_large_5). An image part without data (the front took the data out) becomes a
            # STAND-IN image: mistral_common encodes its block where an image of this turn belongs -- its own ordering
            # rules, not ours -- and the processor puts the real image's block there.
            return [
                {"type": "image_url", "image_url": {"url": standin_image_url()}}
                if isinstance(part, dict) and part.get("type") == "image"
                and not any(key in part for key in ("url", "path", "base64"))
                else part
                for part in content
            ]

        rendered_parts = []
        has_placeholder = False
        for part in content:
            if not isinstance(part, dict):
                return content
            part_type = part.get("type")
            if part_type in ("text", "input_text"):
                rendered_parts.append(part.get("text", ""))
            elif part_type == "image" and not any(
                key in part for key in ("url", "path", "base64")
            ):
                has_placeholder = True
                rendered_parts.append("[IMG]")
            elif part_type in ("audio", "video") and not any(
                key in part for key in ("url", "path", "base64")
            ):
                has_placeholder = True
                continue
            else:
                return content

        return "".join(rendered_parts) if has_placeholder else content

    def _adapt_placeholder_messages_for_mistral_common(messages):
        if not isinstance(messages, (list, tuple)):
            return messages

        adapted = []
        for msg in messages:
            if isinstance(msg, (list, tuple)):
                adapted.append(_adapt_placeholder_messages_for_mistral_common(msg))
            elif isinstance(msg, dict):
                adapted.append(
                    {
                        **msg,
                        "content": _adapt_placeholder_content_for_mistral_common(
                            msg.get("content", "")
                        ),
                    }
                )
            else:
                adapted.append(msg)
        return adapted

    # nemochonk-1219: the reasoning efforts THIS model's tokenizer accepts (mistral_common 2.x validates the request against the
    # model's settings: NemoChonk-Nano takes low / high / max and has no "none" -- it always reasons). A client's effort outside
    # that set (the rig's router sends "xhigh", OpenAI clients "medium" / "minimal") is mapped to the nearest allowed one instead
    # of failing the request with HTTP 500; the mapping is logged once per value.
    allowed, default = None, None
    try:
        _b = tokenizer.tokenizer._instruct_request_normalizer._model_settings_builder.reasoning_effort
        if _b is not None:
            allowed = [str(getattr(v, "value", v)) for v in _b.values]
            default = str(getattr(_b.default, "value", _b.default)) if _b.default is not None else None
    except Exception:  # noqa: BLE001 -- an older mistral_common / a tokenizer without model settings: nothing to map
        allowed = None
    tokenizer._ml_reasoning_efforts = allowed
    tokenizer._ml_reasoning_default = default
    tokenizer._ml_always_reasons = bool(allowed) and "none" not in allowed
    _rank = {"none": 0, "no_think": 0, "minimal": 0, "low": 1, "medium": 2, "high": 3, "xhigh": 4, "max": 4}
    _mapped_seen = set()
    # What a request gets that names no effort, and one that names a level this model does not have
    # (21.12.). (a) A request that sends NO effort gets FLLIPER_ML5_REASONING_DEFAULT (default
    # "low") instead of the model's own default (NemoChonk: high). (b) A sent effort this model does not know (medium, xhigh,
    # minimal, none, ...) becomes FLLIPER_ML5_REASONING_FOREIGN (default "low"); "nearest" keeps the old nearest-rank mapping.
    # (c) An effort the model knows (low / high / max) is honoured as sent. Neither value applies when it is not one of the
    # model's efforts -- then the old behaviour stays and the boot line names it.
    _env_default = os.environ.get("FLLIPER_ML5_REASONING_DEFAULT", "low").strip().lower()
    _env_foreign = os.environ.get("FLLIPER_ML5_REASONING_FOREIGN", "low").strip().lower()
    _req_default = _env_default if (allowed and _env_default in allowed) else None
    _foreign_to = _env_foreign if (allowed and _env_foreign in allowed) else None
    if allowed:
        logger.info("MISTRAL-EFFORT efforts %s, model default %r: a request without an effort gets %r "
                    "(FLLIPER_ML5_REASONING_DEFAULT=%r), an unknown effort gets %s (FLLIPER_ML5_REASONING_FOREIGN=%r)",
                    allowed, default, _req_default or default, _env_default,
                    repr(_foreign_to) if _foreign_to else "the nearest one", _env_foreign)
    tokenizer._ml_reasoning_request_default = _req_default

    def _map_effort(effort):
        e = str(getattr(effort, "value", effort)).strip().lower()
        if not allowed or e in allowed:
            return e if allowed else effort
        if _foreign_to is not None:
            best = _foreign_to
        else:
            want = _rank.get(e, 3)
            best = max(allowed, key=lambda v: (-abs(_rank.get(v, 3) - want), _rank.get(v, 3)))
        if e not in _mapped_seen:
            _mapped_seen.add(e)
            logger.info("Mistral reasoning_effort %r is not one of this model's %s: mapped to %r", e, allowed, best)
        return best

    # nemochonk-1219 (f1i): an assistant turn that carries NOTHING in the history, and what mistral_common refuses.
    # Device 20.12. (ladder boot, needle chain at 253k): one answer came back with an empty content, the client put
    # {"role": "assistant", "content": ""} into its history like every OpenAI client does (Open WebUI keeps such a turn too),
    # and the next two requests died with HTTP 500 -- "mistral_common.exceptions.InvalidAssistantMessageException: Assistant
    # message must have either content or tool_calls, but not none" out of the tokenizer's request validator, uncaught.
    # (1) What mistral_common takes (2.0.0rc1, read and tried): content "" / None / [] / [empty text] without tool calls is
    #     refused; the same turn WITH the client's reasoning_content / reasoning is taken as a think-only turn
    #     ([THINK] .. [/THINK] </s>); whitespace is taken. Qwen's template renders an empty assistant turn and goes on, the
    #     OpenAI interface takes "" -- a client expects the conversation to go on. So the turn that carries nothing is LEFT
    #     OUT of the request handed to the tokenizer (its normalizer then joins the two user turns around it, the form
    #     the model knows for "no answer came") and the log says so, per request: no rebuild of a history without a line.
    # (2) Every other refusal of the tokenizer's request validation is the CLIENT's request, not a server fault: re-raised
    #     as ValueError with its class and text -- the chat endpoint answers ValueError with HTTP 400 (serving_base._serve).
    try:
        import mistral_common.exceptions as _mc_exc

        _request_refusals = tuple(
            c for n, c in vars(_mc_exc).items()
            if isinstance(c, type) and issubclass(c, Exception)
            and (n.startswith("Invalid") or n in ("ImageDecodeException", "AudioDecodeException",
                                                  "UnsupportedTokenizerFeatureException")))
    except Exception:  # noqa: BLE001 -- a mistral_common without the module: nothing to translate
        _request_refusals = ()
    _silent_turns = {"n": 0}

    def _says_nothing(msg) -> bool:
        """An assistant message mistral_common refuses as empty: no content, no tool calls, no reasoning."""
        if not isinstance(msg, dict) or msg.get("role") != "assistant" or msg.get("tool_calls"):
            return False
        if msg.get("reasoning_content") or msg.get("reasoning"):
            return False                                   # a turn that was only thinking: a think-only turn, kept
        content = msg.get("content")
        if content is None or content == "":
            return True
        if isinstance(content, (list, tuple)):
            return all(isinstance(c, dict) and c.get("type") == "text" and not c.get("text") for c in content)
        return False

    def _without_silent_assistant_turns(messages):
        if not isinstance(messages, (list, tuple)) or not messages:
            return messages
        if isinstance(messages[0], (list, tuple)):          # a batch of conversations
            return [_without_silent_assistant_turns(m) for m in messages]
        gone = [i for i, m in enumerate(messages) if _says_nothing(m)]
        if not gone:
            return messages
        _silent_turns["n"] += 1
        logger.info("MISTRAL-HISTORY %d assistant message(s) without content, tool calls or reasoning left out of the prompt "
                    "(position(s) %s of %d messages; request %d of this process with such a turn): mistral_common takes no "
                    "empty assistant turn, the user turns around it are joined by its normalizer. A client that sends the "
                    "turn's reasoning back (reasoning_content) keeps it as a think-only turn",
                    len(gone), gone, len(messages), _silent_turns["n"])
        return [m for i, m in enumerate(messages) if i not in set(gone)]

    def _safe_apply_chat_template(messages, **kwargs):
        kwargs.pop("add_generation_prompt", None)
        _sent = kwargs.get("reasoning_effort")
        if _sent is not None:
            kwargs["reasoning_effort"] = _map_effort(_sent)
        elif _req_default is not None:
            kwargs["reasoning_effort"] = _req_default      # No effort sent -> low, not the model's high
        try:  # What was sent and what the model is given, for the request's line and /v1/loads (observation only)
            from flliper.srt import formhp_effort as _fe

            _fe.note(_sent, kwargs.get("reasoning_effort") or default)
        except Exception:  # noqa: BLE001
            pass
        messages = _adapt_placeholder_messages_for_mistral_common(messages)
        messages = _without_silent_assistant_turns(messages)
        _t0, _m0 = time.perf_counter(), dict(_memo.stats) if _memo is not None else {}
        try:
            out = tokenizer._orig_apply_chat_template(messages, **kwargs)
        except _request_refusals as refusal:
            raise ValueError(f"{type(refusal).__name__}: {refusal}") from refusal
        if _memo is not None:
            _d = {k: _memo.stats[k] - _m0[k] for k in _m0}
            if _d["hit_tokens"] + _d["miss_tokens"] >= 2000:      # one line a long conversation: what its ids cost this turn
                logger.info("MISTRAL-ENCODE-MEMO %d messages encoded in %.1f ms: %d tokens from the memo (%d texts), %d tokens of %d texts encoded | %d texts, "
                            "%.1f of %.0f MiB, %d evicted", len(messages) if isinstance(messages, (list, tuple)) else 1, (time.perf_counter() - _t0) * 1e3,
                            _d["hit_tokens"], _d["hits"], _d["miss_tokens"], _d["misses"], len(_memo), _memo.bytes / 2**20, _memo.limit / 2**20,
                            _memo.stats["evicted"])
        return out

    # nemochonk-1222 (v100): the texts of a conversation the turn before had already are not tokenized again (mistral_encode_memo: the result of the
    # library's own encode call a whole text, token for token the full path). Default ON; FLLIPER_ML5_ENCODE_MEMO_MIB bounds it (0 = off)
    try:
        from flliper.srt.utils.hf_transformers.mistral_encode_memo import install as _install_memo

        _memo = _install_memo(_mistral_inner_tokenizer(tokenizer), int(float(os.environ.get("FLLIPER_ML5_ENCODE_MEMO_MIB", "64") or 0) * 2**20))
    except Exception as _memo_exc:  # noqa: BLE001 -- the full path, as before
        _memo = None
        logger.warning("MISTRAL-ENCODE-MEMO off: %s: %s", type(_memo_exc).__name__, _memo_exc)
    logger.info("MISTRAL-ENCODE-MEMO %s", "off (every turn tokenizes its whole conversation)" if _memo is None else
                f"on: at most {_memo.limit / 2**20:.0f} MiB of texts and their ids, least recently used first out (FLLIPER_ML5_ENCODE_MEMO_MIB)")

    # ... and the tools' schemas, which the library holds against draft 7 on every request, are checked once each (function_call/utils.check_json_schema)
    try:
        from mistral_common.protocol.instruct import validator as _mc_validator

        from flliper.srt.function_call.utils import check_json_schema as _check_once

        _draft7 = _mc_validator.validate_json_schema_by_draft7
        if not getattr(_draft7, "_flliper_once", False):
            def _draft7_once(value):
                _check_once(value, _draft7)

            _draft7_once._flliper_once = True
            _mc_validator.validate_json_schema_by_draft7 = _draft7_once
    except Exception as _draft7_exc:  # noqa: BLE001 -- another version of the library: it checks on every request, as before
        logger.info("mistral_common's own schema check runs on every request: %s: %s", type(_draft7_exc).__name__, _draft7_exc)

    tokenizer.apply_chat_template = _safe_apply_chat_template
    tokenizer._chat_template_tokenizes = True      # serving_chat: take the ids, there is no rendered text to encode
    # .. and a turn's ``reasoning_content`` becomes [THINK] .. [/THINK] as the tokens they are, where this tokenizer has them (serving_chat.supports_native_reasoning_history)
    tokenizer._encodes_reasoning_content = {"[THINK]", "[/THINK]"} <= set(_special_piece_ids(tokenizer))
    # nemochonk-1219 (f1): structured output. (a) the grammar backend's hook for a tokenizer xgrammar cannot read itself
    # (constrained/xgrammar_backend.py: ``init_xgrammar``, the hook the tiktoken tokenizer uses); (b) whether THIS model's
    # tokenizer writes a response format into [MODEL_SETTINGS] (tekken.json ``model_settings_builder.json_schema``) -- then
    # serving_chat hands the request's response_format to the template, so the model reads the schema the grammar enforces.
    tokenizer.init_xgrammar = lambda: mistral_xgrammar_tokenizer_info(tokenizer)
    try:
        _msb = tokenizer.tokenizer._instruct_request_normalizer._model_settings_builder
        tokenizer._ml_json_schema_setting = getattr(_msb, "json_schema", None) is not None
    except Exception:  # noqa: BLE001 -- an older mistral_common / a tokenizer without model settings
        tokenizer._ml_json_schema_setting = False
    return tokenizer


@lru_cache(maxsize=1)
def standin_image_url() -> str:
    """nemochonk-1219 (f2): a 1 x 1 pixel PNG as a data URL -- the image the chat request is encoded with in the place of
    every real one (mistral_common decodes a data URL itself, nothing is fetched). Its token block is the smallest one."""
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (1, 1), (0, 0, 0)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


#: nemochonk-1219 (f1): the control tokens a grammar may spell -- the tool-call frame of the Mistral formats
#: ([TOOL_CALLS] name [ARGS] {json}, [CALL_ID] of v11). Every other control token is never generated under a grammar.
_GRAMMAR_CONTROL_PIECES = ("[TOOL_CALLS]", "[ARGS]", "[CALL_ID]")


def _mistral_inner_tokenizer(tokenizer):
    """The mistral_common base tokenizer (Tekkenizer / SentencePiece) under the transformers backend, None when absent."""
    try:
        return tokenizer.tokenizer.instruct_tokenizer.tokenizer
    except Exception:  # noqa: BLE001
        return None


def _special_piece_ids(tokenizer) -> dict:
    """{piece: id} of the tokenizer's special tokens (tekken: ids below ``num_special_tokens``); empty when unreadable."""
    inner = _mistral_inner_tokenizer(tokenizer)
    out: dict = {}
    try:
        for i in range(int(inner.num_special_tokens)):
            out.setdefault(inner.id_to_piece(i), i)
    except Exception:  # noqa: BLE001 -- a SentencePiece tokenizer / an older mistral_common: no exact pieces
        return {}
    return out


def mistral_compact_tool_calls(tokenizer) -> bool:
    """True when this tokenizer's tool-call format is ``[TOOL_CALLS]name[ARGS]{json}`` (Tekken, version >= v11) -- the rule
    of mistral_common's own grammar factory (``guidance.grammar_factory.GrammarFactory.is_supported``), read from there."""
    try:
        from mistral_common.guidance.grammar_factory import GrammarFactory

        return bool(GrammarFactory.is_supported(tokenizer.tokenizer))
    except Exception:  # noqa: BLE001 -- mistral_common without the guidance module (1.x): the JSON-array format
        return False


def mistral_xgrammar_tokenizer_info(tokenizer):
    """``(xgrammar.TokenizerInfo, override_stop_tokens)`` for a mistral_common tokenizer -- the ``init_xgrammar`` hook.

    xgrammar's ``TokenizerInfo.from_huggingface`` refuses the class ("Unsupported tokenizer type ... MistralCommonBackend")
    and its ``get_vocab()`` is lossy anyway (tokens that are not valid UTF-8 collapse: 260 614 names for 262 144 ids on
    NemoChonk). The vocabulary is therefore built by hand, as vLLM does for Mistral tokenizers
    (``vllm/v1/structured_output/backend_xgrammar.py``: ``TokenizerInfo(encoded_vocab, VocabType.RAW if tekken else
    BYTE_FALLBACK, vocab_size, stop_token_ids=[eos])``), but from the token BYTES (``Tekkenizer.id_to_byte_piece``, what
    mistral_common's own llguidance wrapper ``guidance.tokenizer.MistralLLGTokenizer`` reads), so no token is ambiguous.

    Special tokens: a special token gets the empty string -- xgrammar counts an empty token as special and never allows it
    (EOS is the stop token) -- so no grammar can let [INST] / <pad> / [IMG] stand for text. Kept by their piece: only the
    tool-call frame (``_GRAMMAR_CONTROL_PIECES``: a tool-call structural tag spells them). The think markers are NOT
    kept (f1g), printable as the tokenizer declares them: with their piece a JSON string or a character class that has
    room for the text "[/THINK]" allowed the MARKER TOKEN in the middle of the constrained answer (found by
    test_mistral_spec_grammar_rounds_1219.py: a target that takes any allowed token took it). The marker that opens the
    block is allowed where it belongs by the reasoner object itself (the head of an answer: ``allow_token_fn``), the
    one that closes it is never asked of the grammar (the think block is outside it)."""
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from xgrammar import TokenizerInfo, VocabType

    inner = _mistral_inner_tokenizer(tokenizer)
    if inner is None:
        return None, None
    n = int(inner.n_words)
    eos = int(tokenizer.eos_token_id)
    if not hasattr(inner, "id_to_byte_piece"):
        # SentencePiece (pre-Tekken Mistral models): the pieces with byte fallback, the form vLLM passes
        vocab = [inner.id_to_piece(i) for i in range(n)]
        return TokenizerInfo(vocab, vocab_type=VocabType.BYTE_FALLBACK, vocab_size=n, stop_token_ids=[eos],
                             add_prefix_space=True), None
    n_special = int(inner.num_special_tokens)
    vocab: list = []
    for i in range(n):
        if i >= n_special:
            vocab.append(inner.id_to_byte_piece(i, SpecialTokenPolicy.RAISE))
            continue
        piece = inner.id_to_piece(i)
        vocab.append(piece.encode("utf-8") if piece in _GRAMMAR_CONTROL_PIECES else b"")
    info = TokenizerInfo(vocab, vocab_type=VocabType.RAW, vocab_size=n, stop_token_ids=[eos], add_prefix_space=False)
    logger.info("Mistral tokenizer -> XGrammar TokenizerInfo: %d tokens (%s, raw bytes), %d special token(s) never "
                "generated under a grammar, stop token %d", n, getattr(getattr(inner, "version", None), "value", "?"),
                len(info.special_token_ids), eos)
    return info, None
