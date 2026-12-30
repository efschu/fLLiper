# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (k32): the FORMHP-STATECACHE on Mistral Large 5 -- the GDP state post priced from params.json, the cache armed by the
group-D ROLE, the profile's 12 anchors a seat as the default of a server without the pdflip groups.

Device 20.12. (1-Mio. boot e4e2e99101): the Mistral operating start ran ``max_mamba_cache_size: 40`` whole in VRAM (40 x 27 MiB); the
radix lost its anchors to LRU (``MAMBA-SLOT EVICT ... cumulative: 975 eviction(s)``) and a re-ask re-prefilled 901 101 tokens. ncl12
(group D) showed ``FORMHP-STATECACHE ON ... probe ok`` and still ``mamba_pool=40/40``: ``formhp_gdn_state.post_from_server_args``
reads config.json / GDN layers -- Mistral ships params.json, no post, no placement. Main 20.12.: the geometry from
params.json, the size from the profile (12 anchors a seat, under the KV ceiling), booked in the host account (``gdn_statecache``),
default ON."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nc_ref as R  # noqa: E402

from flliper.srt import formhp_gdn_state as G  # noqa: E402
from flliper.srt import formhp_statecache as SC  # noqa: E402
from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=2, suite="stage-a-test-cpu")

SOLO = {"FLLIPER_FORMHP": "1"}
QWEN_D = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D"}
QWEN_P = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "P"}
CEIL = 2097152                                     # --max-total-tokens of the 1-Mio. form
GRAN = 2 << 20


def _sa(seats=8, chunk=4096, pinned=None):
    return SimpleNamespace(speculative_algorithm="EAGLE", max_speculative_num_draft_tokens=None, speculative_num_draft_tokens=4,
                           enable_linear_replayssm_spec=False, linear_replayssm_cache_len=0, max_running_requests=seats,
                           chunked_prefill_size=chunk, disable_radix_cache=False, mamba_track_interval=None,
                           max_mamba_cache_size=pinned)


#: NemoChonk-Nano-95B's GDP block (params.json "gdp"): 24 heads, k 128, v 64, 3 Householder steps -- a slot's SSM is 768 KiB a block, so
#: the 2 MiB granule holds only a few ids and the host part is real (the small test model's 512 B a block fit one granule whole)
REAL_GDP = {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3}


class _Dir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.params = R.small_params()
        self.params["gdp"] = dict(REAL_GDP)
        with open(os.path.join(self.dir, "params.json"), "w") as fh:
            json.dump(self.params, fh)

    def tearDown(self):
        self._tmp.cleanup()

    def _post(self, env, **kw):
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("flliper.srt.mem_cache.mamba_pool_floor.mamba_hard_floor", lambda sa, n: 3 * max(1, int(n))):
            return G.post_from_server_args(_sa(**kw), self.dir, CEIL, statecache=True, statecache_granule=GRAN)


class TestTheMistralGeometry(_Dir):
    def test_the_state_pool_parameters_of_the_trunk(self):
        cp = G.ml5_cache_params(self.dir)
        self.assertIsNotNone(cp)
        cfg = mistral_large_5_config_from_params(self.params)
        self.assertEqual(list(cp.layers), list(cfg.gdp_layer_ids))
        geom = G.geometry_from_cache_params(cp, draft_tokens=4)
        self.assertEqual(geom.layers, len(cfg.gdp_layer_ids))
        self.assertEqual(geom.slot_bytes, int(cp.mamba_cache_per_req))           # = the runtime pool's bytes a slot
        self.assertEqual(geom.ssm_slot_bytes, int(np.prod(cfg.gdp_state_shape)) * 4 * geom.layers)   # fp32 [H, V, K] a block
        self.assertEqual(geom.ssm_slot_bytes // geom.layers, 24 * 64 * 128 * 4)                        # 768 KiB a block
        self.assertEqual(geom.spec_row_bytes, geom.slot_bytes * 4)
        self.assertIsNone(G.ml5_cache_params(os.path.join(self.dir, "nowhere")))

    def test_the_post_holds_12_anchors_a_seat_in_host_ram(self):
        post = self._post(SOLO)
        self.assertIsNotNone(post)
        self.assertIsNotNone(post.statecache)
        self.assertEqual(post.anchor_tokens, 4096)                               # the prefill chunk
        self.assertEqual(post.anchors, 8 * SC.ANCHORS_PER_SEAT)                 # 96, not 2 097 152 / 4096 = 512
        self.assertEqual(post.pool_slots, 8 * 3 + 96 + post.align_slots)
        self.assertGreater(post.host_bytes, 0)
        self.assertLess(post.state_bytes, (post.pool_slots + 1) * post.geometry.slot_bytes)   # only the hot ids' SSM in VRAM
        self.assertIn("FORMHP-STATECACHE", post.line())

    def test_an_explicit_pool_size_keeps_todays_pool(self):
        """The operating start pins ``--max-mamba-cache-size 40``: the runtime builds exactly that (the explicit branch of
        handle_max_mamba_cache), so no post of another size may be priced -- None, named; the plan keeps its runtime-pool post."""
        with self.assertLogs(G.logger.name, "WARNING") as cm:
            self.assertIsNone(self._post(SOLO, pinned=40))
        self.assertTrue(any("--max-mamba-cache-size=40 pins" in r for r in cm.output))

    def test_mutant_without_the_params_path_no_post(self):
        """The state before k32: no config.json, no post -- the plan booked the runtime pool of --max-mamba-cache-size whole in VRAM."""
        with mock.patch.object(G, "ml5_cache_params", lambda d: None):
            self.assertIsNone(self._post(SOLO))


class TestTheGateAndTheDepth(unittest.TestCase):
    def test_armed_by_the_role(self):
        self.assertTrue(SC.armed(SOLO))
        self.assertTrue(SC.armed(QWEN_D))
        self.assertFalse(SC.armed(QWEN_P))
        self.assertFalse(SC.armed({"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_DUAL_LAYOUT": "1"}))
        self.assertFalse(SC.armed({"FLLIPER_PDFLIP_GROUP": "D"}))              # no Form B
        self.assertFalse(SC.armed(dict(SOLO, **{SC.ENV: "0"})))

    def test_mutant_the_literal_group_leaves_the_solo_server_off(self):
        env = SOLO
        self.assertNotEqual(str(env.get("FLLIPER_PDFLIP_GROUP", "")).strip().upper(), "D")   # the rule before k32 said no here
        self.assertTrue(SC.armed(env))

    def test_the_depth_default_of_a_server_without_groups(self):
        self.assertEqual(SC.anchor_tokens(CEIL, SOLO, seats=8, spacing=4096), 8 * 12 * 4096)
        self.assertEqual(SC.anchor_tokens(CEIL, SOLO, seats=100, spacing=4096), CEIL)              # capped at the KV ceiling
        self.assertEqual(SC.anchor_tokens(CEIL, dict(SOLO, **{SC.ENV_ANCHOR_TOKENS: "65536"}), seats=8, spacing=4096), 65536)
        self.assertEqual(SC.anchor_tokens(CEIL, QWEN_D, seats=8, spacing=16384), CEIL)             # a launcher boot: unchanged
        self.assertEqual(SC.anchor_tokens(CEIL, SOLO), CEIL)                                       # no seats named: unchanged


if __name__ == "__main__":
    unittest.main()
