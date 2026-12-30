# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (k35): a Form B server without the pdflip groups takes the UnifiedRadixCache for a hybrid-SSM model.

Device 20.12. (candidate ce6d617135, the operation; the Mistral Large 5 start runs no hierarchy): "Tree cache initialized:
source=default impl=MambaRadixCache" -- group D's anchor machinery lives in the UnifiedRadixCache only (the turn / branch insert
``_pdflip_turn_insert``: 8 turn plans, 0 inserted; the Form B per-path cap ``_pdflip_cap_path_states_d``; the fork flag; the D-fork
donation revoke; MambaComponent's observers such as MATCH-BRANCH-RANKS). Qwen's Form B reaches the unified tree through its hierarchy.
Main 20.12.: the factory, default ON, no start variable; an explicit FLLIPER_ENABLE_UNIFIED_RADIX_TREE=0 keeps MambaRadixCache."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from flliper.srt.mem_cache import registry as reg
from flliper.srt.mem_cache import state_radix_cache as _state  # noqa: F401 -- the factory asks it first, and its class derives from RadixCache: loaded before a stand-in takes that name
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-test-cpu")

SOLO = {"FLLIPER_FORMHP": "1"}
QWEN_D = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D"}


def _ctx(hybrid_ssm=True, hierarchical=False):
    sa = SimpleNamespace(enable_lmcache=False, enable_flexkv=False)
    return SimpleNamespace(server_args=sa, params=SimpleNamespace(), effective_chunked_prefill_size=4096, disable_radix_cache=False,
                           is_hybrid_swa=False, full_tokens_per_layer=1, is_hybrid_ssm=hybrid_ssm, enable_hierarchical_cache=hierarchical,
                           tp_worker=None)


def _built(env, ctx):
    with mock.patch.dict(os.environ, env, clear=True), \
            mock.patch.object(reg, "_create_unified_radix_cache", lambda c, s, p: "UnifiedRadixCache"), \
            mock.patch("flliper.srt.mem_cache.mamba_radix_cache.MambaRadixCache", lambda params: "MambaRadixCache"), \
            mock.patch("flliper.srt.mem_cache.radix_cache.RadixCache", lambda params: "RadixCache"):
        return reg.default_radix_cache_factory(ctx)


class TestTheFactory(unittest.TestCase):
    def test_the_solo_form_b_hybrid_server_takes_the_unified_tree(self):
        self.assertEqual(_built(SOLO, _ctx()), "UnifiedRadixCache")

    def test_launcher_boots_and_other_models_are_unchanged(self):
        self.assertEqual(_built(QWEN_D, _ctx()), "MambaRadixCache")                         # a group set: as before
        self.assertEqual(_built(QWEN_D, _ctx(hierarchical=True)), "UnifiedRadixCache")       # Qwen's hierarchy: as before
        self.assertEqual(_built(SOLO, _ctx(hybrid_ssm=False)), "RadixCache")                 # no recurrent state: as before
        self.assertEqual(_built({}, _ctx()), "MambaRadixCache")                              # a stock server
        self.assertEqual(_built({"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_DUAL_LAYOUT": "1"}, _ctx()), "MambaRadixCache")

    def test_an_explicit_zero_keeps_the_old_tree(self):
        self.assertEqual(_built(dict(SOLO, FLLIPER_ENABLE_UNIFIED_RADIX_TREE="0"), _ctx()), "MambaRadixCache")
        self.assertEqual(_built(dict(QWEN_D, FLLIPER_ENABLE_UNIFIED_RADIX_TREE="1"), _ctx()), "UnifiedRadixCache")

    def test_mutant_without_k35_the_solo_server_lands_on_the_plain_tree(self):
        with mock.patch.object(reg, "solo_formb_takes_unified", lambda env=None: False):
            self.assertEqual(_built(SOLO, _ctx()), "MambaRadixCache")                       # the operation's tree before k35


if __name__ == "__main__":
    unittest.main()
