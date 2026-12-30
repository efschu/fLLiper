# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (k30): the BRANCH TRACK's gates (pdflip/turn_anchor.py, formhp-cacheback3-1111 / formhp-linec-1112)
read group D's ROLE -- a Form B server without the pdflip groups plays group D (k21).

The branch track hands a match's branching point (a fork whose KV the tree has but no state) to a SECOND track of the step that
computes past it; the step keeps its own track (the end anchor), the fork node takes no place under the per-path cap. Its gates
``branch_formb_on`` / ``d_branch_rides`` read FLLIPER_PDFLIP_GROUP == "D" literally; the Mistral Large 5 operating start sets no group.

The ride keeps its geometry rule (``page % chunk == 0``: the branching point -- the KV match end floored to the FLA chunk -- is then
the match end itself, a node boundary on every rank). The Mistral boot runs ``page_size=1`` (boot e4e2e99101): there the ride stays
off and upstream's replacement stays (the branching point takes the step's own track), named in the test below."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from flliper.srt.pdflip import turn_anchor as ta
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-test-cpu")

SOLO = {"FLLIPER_FORMHP": "1"}
QWEN_D = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D", ta.TOKEN_ENV: "248045"}
QWEN_P = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "P", ta.TOKEN_ENV: "248045"}


def _sa():
    return SimpleNamespace(enable_mamba_extra_buffer=lambda: True, mamba_checkpoint_interval=None, disable_overlap_schedule=False)


class TestTheBranchGates(unittest.TestCase):
    def setUp(self):
        self._saved = dict(ta._MODEL)
        ta.set_model_token(3, "inst", "test: [INST] from tekken.json")

    def tearDown(self):
        ta._MODEL.clear()
        ta._MODEL.update(self._saved)

    def _env(self, env):
        return mock.patch.dict(os.environ, env, clear=True)

    def test_the_solo_server_runs_the_branch_track(self):
        with self._env(SOLO):
            self.assertTrue(ta.branch_formb_on())
            self.assertTrue(ta.d_branch_rides(_sa(), 64, 64, False))        # page a multiple of the chunk: rides
            self.assertFalse(ta.d_branch_rides(_sa(), 64, 64, True))        # a request with output keeps upstream's form
        with self._env(dict(SOLO, **{ta.FORMB_BRANCH_TRACK_ENV: "0", ta.TOKEN_ENV: "0"})):
            self.assertFalse(ta.branch_formb_on())                          # the switch stays the switch

    def test_page_1_keeps_upstreams_replacement_while_every_rank_has_a_tree(self):
        """The Mistral boot (page_size=1): the branching point is the KV match end floored to the chunk -- not the match end, so not a
        node boundary every rank has -- the ride stays off (named: upstream lets the branching point take the step's own track).
        nemochonk-1224: only until the peers' detach; behind it test_formhp_branch_small_page_1224."""
        with self._env(SOLO):
            self.assertFalse(ta.d_branch_rides(_sa(), 1, 64, False))

    def test_qwens_groups_are_unchanged(self):
        with self._env(QWEN_D):
            self.assertTrue(ta.branch_formb_on())
            self.assertTrue(ta.d_branch_rides(_sa(), 64, 64, False))
        with self._env(QWEN_P):
            self.assertFalse(ta.branch_formb_on())
            self.assertFalse(ta.d_branch_rides(_sa(), 64, 64, False))
        with self._env({"FLLIPER_PDFLIP_GROUP": "D"}):
            self.assertFalse(ta.branch_formb_on())                          # group D without Form B (the 27B line)
        with self._env({}):
            self.assertFalse(ta.branch_formb_on())

    def test_mutant_the_literal_group_leaves_the_solo_server_without_it(self):
        with self._env(SOLO):
            with mock.patch.object(ta, "_plays_d", lambda env=None: str(os.environ.get("FLLIPER_PDFLIP_GROUP", "")).upper() == "D"):
                self.assertFalse(ta.branch_formb_on())
                self.assertFalse(ta.d_branch_rides(_sa(), 64, 64, False))


if __name__ == "__main__":
    unittest.main()
