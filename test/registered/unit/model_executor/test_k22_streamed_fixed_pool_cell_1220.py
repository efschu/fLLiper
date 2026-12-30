"""nemochonk-1219 (k22): a FIXED K/V pool whose rows live in pinned host RAM (FORMHP-KVSTREAM) is sized by its CARD bytes a token.

The pool build streams the rows of a token-exact sparse-MQA pool (Mistral Large 5) and of a QSA pool (model_runner_kv_cache_mixin); the
plan books only the per-token keys and the ring (formhp_construct: kv_bytes_per_token = the index keys, kv_ring_bytes = the ring). The pool
sizing (pool_configurator) still divided the budget by the row + key cell: Mistral at 1 048 576 tokens -- 11 520 B a token with the rows,
3 328 B on the card -- would have been cut near 370 000. Under the K/V ladder (Qwen's group D: formhp_kv_elastic.armed) the stages size
themselves and the boot stage keeps its cell: unchanged."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock, patch

from flliper.srt import formhp_kvstream as kvs
from flliper.srt.runtime_context import get_parallel
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Mistral Large 5 (NemoChonk): 8 attention blocks of 40, one K/V head x 256 (bf16), V 256, a 128-wide bf16 index key; the MTP head is ONE layer
ATTN = [3, 8, 13, 18, 23, 28, 33, 38]
ROW = 1 * (256 + 256) * 2          # 1024 B K + V a layer
KEY = 128 * 2                      # 256 B index key a layer
SOLO = {"FLLIPER_FORMHP": "1"}                                  # the Mistral operating start: Form B, no pdflip group
LADDER = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D"}   # Qwen's group D: the K/V ladder armed (FLLIPER_FORMHP_KV_ELASTIC default on)
#: nemochonk-1220 (k36): the bf16 rows and keys these numbers are written in -- since k36 the target pool's rows are int8 (272 B) and its keys
#: e4m3 (132 B) by default (test_ml5_kv_int8_1220 pins those cells); the k22 rule (rows in host RAM: the card cell is the keys) is the same
BF16 = {"FLLIPER_ML5_KV_INT8": "0", "FLLIPER_ML5_INDEX_FP8": "0"}


def _mistral_runner():
    mr = MagicMock()
    mr.use_mla_backend = False
    mr.is_draft_worker = False
    mr.is_draft_pool_worker = False
    mr.num_effective_layers = 40
    mr.start_layer, mr.end_layer = 0, 40
    mr.owned_layer_ids = None
    mr.pp_rank, mr.pp_size = 0, 1
    mr.dp_size = 1
    mr.page_size = 1
    mr.is_hybrid_swa = False
    mr.mambaish_config = SimpleNamespace(full_attention_layer_ids=list(ATTN))
    mc = SimpleNamespace(head_dim=256, v_head_dim=256, is_hybrid_swa=False, num_hidden_layers=40,
                         full_attention_layer_ids=list(ATTN), swa_attention_layer_ids=[])
    mc.get_num_kv_heads = lambda tp_size: 1
    mc.get_total_num_kv_heads = lambda: 1
    mc.hf_config = SimpleNamespace(architectures=["MistralLarge5ForCausalLM"], sparse_mqa_index_head_dim=128)
    mr.model_config = mc
    mr.kv_cache_dtype = "fake_bf16"
    mr.server_args = SimpleNamespace(page_size=1, disable_radix_cache=False, speculative_algorithm="NEXTN", enable_dsa_cache_layer_split=False,
                                     swa_pool_sizing="ratio", disaggregation_mode="null", max_running_requests=8,
                                     speculative_num_draft_tokens=4, chunked_prefill_size=4096)
    mr._swa_hybrid_dcp_lane.return_value = False
    spec = MagicMock()
    spec.is_eagle.return_value = True                  # NEXTN runs as EAGLE (MTP head as the draft)
    spec.is_standalone.return_value = False
    spec.is_dflash.return_value = False
    spec.is_dflash_family.return_value = False
    spec.is_none.return_value = False
    mr.spec_algorithm = spec
    mr.eagle_draft_num_layers = 1
    return mr


def _cell(env):
    """The configurator's cell (bytes a token) for the Mistral host under ``env``."""
    mr = _mistral_runner()
    with mock.patch.dict(os.environ, env, clear=True), patch("torch._utils._element_size", return_value=2), \
            get_parallel().override(attn_tp_size=1), \
            patch("flliper.srt.model_executor.pool_configurator.draft_kv_pool_on_this_rank", return_value=True), \
            patch("flliper.srt.rank_role.this_rank_is_form_a_worker", return_value=False):
        from flliper.srt.model_executor.pool_configurator import DefaultPoolConfigurator

        return int(DefaultPoolConfigurator(mr)._cell_size), mr


class TestTheStreamedFixedPool(CustomTestCase):
    def test_without_the_stream_the_cell_is_rows_and_keys_plus_the_draft_layer(self):
        cell, _ = _cell(dict(SOLO, FLLIPER_FORMHP_KV_STREAM="0", **BF16))
        self.assertEqual(cell, int((8 * (ROW + KEY)) * (1 + 1 / 8)))       # 11520: the operating boots' "cell_size=11520"

    def test_the_streamed_fixed_pool_is_sized_by_its_card_bytes(self):
        cell, _ = _cell(dict(SOLO, **BF16))                                  # the stream at its default (ON)
        self.assertEqual(cell, 8 * KEY + (ROW + KEY))                      # 3328: the keys + the draft layer's row and key (not streamed)

    def test_the_cell_agrees_with_the_plan(self):
        """The plan (formhp_construct._measure_posts_ml5) books kv_bytes_per_token = the keys and kv_mtp_extra_bytes_per_token = row + key."""
        from flliper.srt.mem_cache.sparse_mqa_kv_pool import index_bytes_per_token

        cell, _ = _cell(dict(SOLO, **BF16))
        self.assertEqual(cell, index_bytes_per_token(128, 8) + (ROW + index_bytes_per_token(128, 1)))
        cell, _ = _cell(SOLO)                                                # k36 defaults: e4m3 keys on the target, the draft's stay bf16
        self.assertEqual(cell, index_bytes_per_token(128, 8, fp8=True) + (ROW + index_bytes_per_token(128, 1)))

    def test_under_the_ladder_the_cell_is_unchanged(self):
        """Qwen's group D (K/V ladder armed): the boot stage keeps the row + key cell, the stages size themselves."""
        for env in (BF16, {}):
            cell_ladder, _ = _cell(dict(LADDER, **env))
            cell_off, _ = _cell(dict(SOLO, FLLIPER_FORMHP_KV_STREAM="0", **env))
            self.assertEqual(cell_ladder, cell_off)

    def test_a_million_tokens_fit_where_the_plan_booked_them(self):
        """The budget the plan leaves for a 1 048 576-token pool: keys + draft cell, no rows (the ring is its own post)."""
        cell, _ = _cell(dict(SOLO, **BF16))
        budget = 1_048_576 * cell
        self.assertEqual(budget // cell, 1_048_576)
        self.assertLess(budget // int((8 * (ROW + KEY)) * (1 + 1 / 8)), 400_000)   # with the old cell: cut below 400 000


class TestTheDecision(CustomTestCase):
    def _mr(self, **kw):
        mr = SimpleNamespace(is_draft_worker=False, is_draft_pool_worker=False,
                             model_config=SimpleNamespace(hf_config=SimpleNamespace(sparse_mqa_index_head_dim=128)))
        for k, v in kw.items():
            setattr(mr, k, v)
        return mr

    def test_rows_in_host_ram_follows_the_pool_build(self):
        with patch("flliper.srt.rank_role.this_rank_is_form_a_worker", return_value=False):
            with mock.patch.dict(os.environ, SOLO, clear=True):
                self.assertTrue(kvs.rows_in_host_ram(self._mr()))
                self.assertTrue(kvs.card_cell_only(self._mr()))
                self.assertFalse(kvs.rows_in_host_ram(self._mr(is_draft_pool_worker=True)))   # the draft pool stays on the card
                self.assertFalse(kvs.rows_in_host_ram(self._mr(model_config=SimpleNamespace(hf_config=SimpleNamespace()))))
            with mock.patch.dict(os.environ, dict(SOLO, FLLIPER_FORMHP_KV_STREAM="0"), clear=True):
                self.assertFalse(kvs.rows_in_host_ram(self._mr()))                          # the Notaus
            with mock.patch.dict(os.environ, {"FLLIPER_FORMHP_KV_STREAM": "1"}, clear=True):
                self.assertFalse(kvs.rows_in_host_ram(self._mr()))                          # no Form B: no stream
            with mock.patch.dict(os.environ, LADDER, clear=True):
                self.assertTrue(kvs.rows_in_host_ram(self._mr()))
                self.assertFalse(kvs.card_cell_only(self._mr()))                            # the ladder sizes its stages
        with patch("flliper.srt.rank_role.this_rank_is_form_a_worker", return_value=True), mock.patch.dict(os.environ, SOLO, clear=True):
            self.assertFalse(kvs.rows_in_host_ram(self._mr()))                              # a Form A worker holds no host copy


if __name__ == "__main__":
    unittest.main()
