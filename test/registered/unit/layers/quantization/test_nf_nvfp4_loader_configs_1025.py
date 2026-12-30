"""NF loads the two NVFP4 ModelOpt checkpoints: quantization-config resolution (CPU).

nvidia/Qwen3.8-Flash-Next-NVFP4 (MIXED_PRECISION + ``quantized_layers``) and
dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4 (flat ``NVFP4`` + glob ``ignore``
list, experts split over ``layer-NNNNN-experts-AAAA-BBBB.safetensors`` files,
BF16 MTP with fused expert tensors, PLE table in ``model-plefp8-*.safetensors``):
routed experts -> NVFP4, every BF16 module (attention, linear attention, router,
shared expert, hyper connections, PLE, vision, lm_head, MTP) -> not quantized.
The config dicts below are the checkpoints' own quantization configs (the layer
lists generated), no tensor is read.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import unittest

from flliper.srt.layers.quantization import nvfp4_moe_per_arch as pa
from flliper.test.test_utils import CustomTestCase

N_LAYERS = 48

# --- the two real quantization configs (config.json "quantization_config" of
# --- the checkpoints, abridged to what the loader reads; layer lists generated)

# dealignai: flat NVFP4, glob ignore list (hf_quant_config.json / config.json)
DEALIGN_IGNORE = [
    "model.embed_tokens",
    "mtp.*",
    "model.mtp.*",
    "*.self_attn.*",
    "*.linear_attn.*",
    "*.mlp.gate*",
    "*.mlp.shared_expert.*",
    "*.mlp.shared_expert_gate*",
    "*hyper_connection*",
    "*.ple.*",
    "model.visual.*",
    "model.language_model.embed_tokens",
    "lm_head",
]
DEALIGN_CFG = {
    "config_groups": {
        "group_0": {
            "input_activations": {"dynamic": False, "group_size": 16, "num_bits": 4, "type": "float"},
            "targets": ["Linear"],
            "weights": {"dynamic": False, "group_size": 16, "num_bits": 4, "type": "float"},
        }
    },
    "ignore": DEALIGN_IGNORE,
    "producer": {"name": "modelopt", "version": "0.46.0"},
    "quant_algo": "NVFP4",
    "quant_method": "modelopt",
}


def _nvidia_cfg():
    layers = {
        f"model.language_model.layers.{i}.mlp.experts": {"group_size": 16, "quant_algo": "NVFP4"}
        for i in range(N_LAYERS)
    }
    layers["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"] = {"quant_algo": "FP8"}
    layers["mtp.layers.0.mlp.experts"] = {"group_size": 128, "quant_algo": "FP8_BLOCK_SCALES"}
    return {
        "quant_algo": "MIXED_PRECISION",
        "quant_method": "modelopt",
        "ignore": ["lm_head", "model.language_model.embed_tokens", "model.visual*"],
        "quantized_layers": layers,
    }


def _text_prefixes(root):
    """Module prefixes the Qwen4-Exp text stack asks the quant config about."""
    out = {"nvfp4": [], "bf16": []}
    for i in (0, 3, 17, 47):
        p = f"{root}.layers.{i}"
        out["nvfp4"].append(f"{p}.mlp.experts")
        out["bf16"] += [
            f"{p}.self_attn.qkv_proj",
            f"{p}.self_attn.o_proj",
            f"{p}.self_attn.indexer.index_qk_proj",
            f"{p}.linear_attn.in_proj_qkv",
            f"{p}.linear_attn.in_proj_qkvz",
            f"{p}.linear_attn.in_proj_ba",
            f"{p}.linear_attn.out_proj",
            f"{p}.self_attn.attn",
            f"{p}.mlp.gate",
            f"{p}.mlp.shared_expert.gate_up_proj",
            f"{p}.mlp.shared_expert.gate_proj",
            f"{p}.mlp.shared_expert.down_proj",
            f"{p}.mlp.shared_expert_gate",
            f"{p}.attn_hyper_connection.input_mix_weight_up",
            f"{p}.mlp_hyper_connection.block_inject_weight",
            f"{p}.ple.key_proj",
            f"{p}.ple.value_proj",
        ]
    return out


class TestRealConfigsResolve(CustomTestCase):
    def test_dealignai_flat_config_excludes_everything_but_experts(self):
        from flliper.srt.layers.quantization.modelopt_quant import ModelOptFp4Config

        cfg = ModelOptFp4Config.from_config(DEALIGN_CFG)
        self.assertEqual(cfg.group_size, 16)
        self.assertTrue(cfg.is_checkpoint_nvfp4_serialized)
        for root in ("model", "model.language_model"):
            pre = _text_prefixes(root)
            for name in pre["nvfp4"]:
                self.assertFalse(cfg.is_layer_excluded(name), name)
            for name in pre["bf16"]:
                self.assertTrue(cfg.is_layer_excluded(name), name)
        for name in (
            "lm_head",
            "model.visual.blocks.3.attn.qkv",
            "mtp.layers.0.mlp.experts",
            "mtp.layers.0.self_attn.qkv_proj",
            "mtp.fc_embedding",
        ):
            self.assertTrue(cfg.is_layer_excluded(name), name)

    def test_dealignai_hf_quant_config_nested_form_agrees(self):
        from flliper.srt.layers.quantization.modelopt_quant import ModelOptFp4Config

        nested = {
            "producer": {"name": "modelopt", "version": "0.46.0"},
            "quantization": {"exclude_modules": DEALIGN_IGNORE, "group_size": 16, "quant_algo": "NVFP4"},
        }
        a = ModelOptFp4Config.from_config(nested)
        b = ModelOptFp4Config.from_config(DEALIGN_CFG)
        self.assertEqual(a.exclude_modules, b.exclude_modules)
        self.assertEqual(a.group_size, b.group_size)

    def test_dealignai_mtp_is_built_unquantized(self):
        """mtp.* is excluded and ships BF16 (fused [E, 2I, H] gate_up_proj, [E, H, I]
        down_proj, as the cyankiwi checkpoint already does): the draft must be built
        with quant_config None so its experts allocate BF16 shapes."""
        from flliper.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
        from flliper.srt.models.qwen3_5_mtp import _mtp_quant_config

        cfg = ModelOptFp4Config.from_config(DEALIGN_CFG)
        self.assertIsNone(_mtp_quant_config(cfg))

    def test_nvidia_mixed_config_resolves_experts_and_mtp(self):
        from flliper.srt.layers.quantization.modelopt_quant import ModelOptMixedPrecisionConfig
        from flliper.srt.models.qwen3_5_mtp import _mtp_quant_config

        cfg = ModelOptMixedPrecisionConfig.from_config(_nvidia_cfg())
        for root in ("model", "model.language_model"):
            for name in _text_prefixes(root)["nvfp4"]:
                self.assertEqual(cfg.resolve_quant_algo(name), "NVFP4", name)
            for name in _text_prefixes(root)["bf16"]:
                self.assertIsNone(cfg.resolve_quant_algo(name), name)
        # the draft keeps the target's quantized_layers: its experts are block FP8
        self.assertIs(_mtp_quant_config(cfg), cfg)
        self.assertEqual(cfg.resolve_quant_algo("mtp.layers.0.mlp.experts"), "FP8_BLOCK_SCALES")

    def test_nvfp4_experts_detection(self):
        self.assertTrue(pa.checkpoint_has_nvfp4_experts(DEALIGN_CFG))
        self.assertTrue(pa.checkpoint_has_nvfp4_experts(_nvidia_cfg()))
        only_mtp = {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"mtp.layers.0.mlp.experts": {"quant_algo": "NVFP4"}},
        }
        self.assertFalse(pa.checkpoint_has_nvfp4_experts(only_mtp))
        self.assertFalse(pa.checkpoint_has_nvfp4_experts({"quant_algo": "FP8"}))
        self.assertFalse(pa.checkpoint_has_nvfp4_experts(None))
        self.assertFalse(pa.checkpoint_has_nvfp4_experts({}))


class TestFp8PleTableIsDetectedForBothExports(CustomTestCase):
    """The PLE n-gram table is F8_E4M3 in both exports (128 shards [2500012, 160]
    plus one BF16 ``ngram_embedding.weight_scale``), in other files than the
    dense weights (nvidia: model-fp8-mtp-ple.safetensors, dealignai:
    model-plefp8-0000N.safetensors). How the loader learns it differs: nvidia
    lists it in ``quantized_layers`` (FP8), dealignai declares it in the text
    config (``ple_embedding_dtype``) because its quantization config is flat."""

    def test_nvidia_declares_it_in_quantized_layers(self):
        from flliper.srt.configs.qwen4_exp import Qwen4ExpTextConfig
        from flliper.srt.layers.quantization.modelopt_quant import ModelOptMixedPrecisionConfig
        from flliper.srt.models.qwen4_exp import _ple_table_is_fp8

        cfg = ModelOptMixedPrecisionConfig.from_config(_nvidia_cfg())
        self.assertTrue(
            _ple_table_is_fp8(
                Qwen4ExpTextConfig(), cfg, "model.layers.1.ple.ple_embedding.ngram_embedding"
            )
        )

    def test_dealignai_declares_it_in_the_text_config(self):
        from flliper.srt.configs.qwen4_exp import Qwen4ExpTextConfig
        from flliper.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
        from flliper.srt.models.qwen4_exp import _ple_table_is_fp8

        cfg = ModelOptFp4Config.from_config(DEALIGN_CFG)
        text = Qwen4ExpTextConfig(ple_embedding_dtype="float8_e4m3fn")
        self.assertTrue(
            _ple_table_is_fp8(text, cfg, "model.layers.1.ple.ple_embedding.ngram_embedding")
        )
        # without the text-config key the flat config says nothing about the table:
        # the key is what the dealignai export relies on (it ships it)
        self.assertFalse(
            _ple_table_is_fp8(
                Qwen4ExpTextConfig(), cfg, "model.layers.1.ple.ple_embedding.ngram_embedding"
            )
        )


if __name__ == "__main__":
    unittest.main()
