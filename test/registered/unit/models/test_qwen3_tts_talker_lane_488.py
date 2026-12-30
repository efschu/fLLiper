# SPDX-License-Identifier: Apache-2.0
"""The configuration of the Qwen3-TTS talker (``configs/qwen3_tts.py``).

1. **The M-RoPE key trap.** The checkpoint writes ``rope_scaling.interleaved``;
   ``layers/rotary_embedding/factory.py`` reads ``mrope_interleaved``. The gate
   lives in ``configs/qwen3_tts.py`` and fires before a weight is touched. The
   can-fail arm below feeds it the raw checkpoint dict.

2. **The tp=3 head geometry.** 16 q heads over 8 kv heads do not divide across
   3 ranks, so the classic even branch cannot represent this checkpoint at all.
   The uneven-TP plan can: the split is asserted here against the partition
   functions, not against a restatement of them.
"""

import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "99")


from flliper.srt.configs.qwen3_tts import (
    MRopeMappingError,
    Qwen3TTSTalkerConfig,
    assert_mrope_mapped,
    normalize_rope_scaling,
)
from flliper.srt.distributed.utils import (
    attn_q_partition_groups,
    attn_q_partition_units,
    set_tp_partition_ratios,
    tp_partition_sizes,
)
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


#: Verbatim from the checkpoint's ``config.json`` -- the trap as written.
_RAW_ROPE_SCALING = {
    "interleaved": True,
    "mrope_section": [24, 20, 20],
    "rope_type": "default",
    "type": "default",
}

_TALKER_KWARGS = dict(
    hidden_size=1024,
    intermediate_size=3072,
    num_hidden_layers=28,
    num_attention_heads=16,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=3072,
    num_code_groups=16,
    text_hidden_size=2048,
    text_vocab_size=151936,
    rope_scaling=_RAW_ROPE_SCALING,
    max_position_embeddings=32768,
    position_id_per_seconds=13,
)


class TestQwen3TTSMRopeGate(CustomTestCase):
    """Trap 1: the two key names."""

    def test_normalize_copies_the_checkpoint_key(self):
        scaling = normalize_rope_scaling(_RAW_ROPE_SCALING)
        self.assertTrue(scaling["mrope_interleaved"])
        # The original key survives -- nothing here rewrites the checkpoint.
        self.assertTrue(scaling["interleaved"])

    def test_gate_refuses_the_raw_checkpoint_dict(self):
        """CAN-FAIL ARM. Without the normalisation the factory would build
        NON-interleaved M-RoPE silently; the gate must refuse instead."""
        with self.assertRaises(MRopeMappingError) as ctx:
            assert_mrope_mapped(_RAW_ROPE_SCALING, head_dim=128)
        self.assertIn("mrope_interleaved", str(ctx.exception))

    def test_gate_refuses_a_section_that_does_not_sum_to_half_head_dim(self):
        bad = dict(_RAW_ROPE_SCALING, mrope_section=[24, 20, 21])
        with self.assertRaises(MRopeMappingError):
            assert_mrope_mapped(normalize_rope_scaling(bad), head_dim=128)

    def test_gate_refuses_disagreeing_keys(self):
        both = dict(_RAW_ROPE_SCALING, mrope_interleaved=False)
        with self.assertRaises(MRopeMappingError):
            normalize_rope_scaling(both)

    def test_config_construction_runs_the_gate(self):
        config = Qwen3TTSTalkerConfig(**_TALKER_KWARGS)
        self.assertTrue(config.rope_scaling["mrope_interleaved"])
        self.assertEqual(config.code_predictor_config.num_hidden_layers, 5)


class TestQwen3TTSHeadGeometry(CustomTestCase):
    """Trap 2: 16 q / 8 kv over 3 ranks."""

    def tearDown(self):
        set_tp_partition_ratios(None)

    def test_uniform_ratio_is_already_uneven_here(self):
        set_tp_partition_ratios([1, 1, 1])
        units = attn_q_partition_units(16, 8, 3)
        groups = attn_q_partition_groups(8, 3)
        self.assertEqual(tp_partition_sizes(16, 3, units, groups=groups), [6, 6, 4])
        self.assertEqual(tp_partition_sizes(8, 3, 8), [3, 3, 2])
        # The MLP family coarsens to the 16-element activation vector.
        self.assertEqual(tp_partition_sizes(3072, 3, 16), [1152, 960, 960])

    def test_heterogeneous_ratio_shifts_mass_to_the_big_card(self):
        set_tp_partition_ratios([5, 3, 3])
        units = attn_q_partition_units(16, 8, 3)
        groups = attn_q_partition_groups(8, 3)
        q = tp_partition_sizes(16, 3, units, groups=groups)
        self.assertEqual(q, [8, 4, 4])
        self.assertEqual(sum(q), 16)
        self.assertEqual(tp_partition_sizes(8, 3, 8), [4, 2, 2])
        mlp = tp_partition_sizes(3072, 3, 16)
        self.assertEqual(sum(mlp), 3072)
        self.assertGreater(mlp[0], mlp[1])


if __name__ == "__main__":
    unittest.main()
