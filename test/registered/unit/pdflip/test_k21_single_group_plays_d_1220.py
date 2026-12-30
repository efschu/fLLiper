"""nemochonk-1219 (k21): a Form B server started WITHOUT the pdflip groups (no FLLIPER_PDFLIP_GROUP, FLLIPER_FORMHP on) plays group D
in the cache hierarchy -- its finished turns go to L2 (S108), its round-end anchors stay under the per-path cap, its idle publish runs.

Device 20.12. (boot fd918c626c: the hierarchy on the Mistral operating path, flliper.launch_server without the launcher):
"REPREFILL ... prompt=59532 matched=19904 (device=19904 host=0 store=0) ... lost=39488 cause=anchor_miss" and 0 x "S108 TURN-END-L2";
the same tree through the launcher (group D, ncl14) read "matched=59520 (device=35840 host=23680 store=0) ... lost=0".
The capability, not the name: Qwen's groups (P, D, the 27B dual layout) answer exactly as before, and the group-D FEATURES of a Form B
boot (K/V ladder, state cache, dynamic seats) keep reading the group itself."""

import os
import unittest
from unittest import mock

from flliper.srt.managers import pdflip_flush_nonblock as fnb
from flliper.srt.mem_cache import mamba_ckpt_utils as mcu
from flliper.srt.pdflip import d_turn_end_l2 as te
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="stage-a-test-cpu")

SOLO = {"FLLIPER_FORMHP": "1"}                                   # the Mistral operating start: Form B, no pdflip group
QWEN_D = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D"}   # the launcher's Form B group D
QWEN_P = {"FLLIPER_PDFLIP_GROUP": "P"}
DUAL_D = {"FLLIPER_PDFLIP_GROUP": "D", "FLLIPER_PDFLIP_DUAL_LAYOUT": "1"}   # the 27B dual layout (no Form B)


class TestTheRole(CustomTestCase):
    def test_a_form_b_server_without_groups_plays_group_d(self):
        self.assertTrue(te.plays_group_d(SOLO))
        self.assertTrue(te.turn_end_on(SOLO))

    def test_the_launchers_groups_answer_as_before(self):
        self.assertTrue(te.plays_group_d(QWEN_D))
        self.assertTrue(te.turn_end_on(QWEN_D))
        self.assertFalse(te.plays_group_d(QWEN_P))
        self.assertFalse(te.turn_end_on(QWEN_P))
        self.assertFalse(te.plays_group_d({"FLLIPER_PDFLIP_GROUP": "X", "FLLIPER_FORMHP": "1"}))   # a set group is the answer
        self.assertTrue(te.plays_group_d(DUAL_D))         # the dual layout's D is group D (the anchor rules read Form B themselves)
        self.assertFalse(te.turn_end_on(DUAL_D))          # ... and its turn end stays off as before

    def test_without_form_b_and_without_groups_nothing_plays_d(self):
        self.assertFalse(te.plays_group_d({}))
        self.assertFalse(te.turn_end_on({}))
        self.assertFalse(te.plays_group_d({"FLLIPER_FORMHP": "0"}))
        self.assertFalse(te.plays_group_d({"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_DUAL_LAYOUT": "1"}))


class TestTheAnchorCap(CustomTestCase):
    def test_the_solo_form_b_server_keeps_two_anchors_a_path_at_4096_apart(self):
        self.assertEqual(mcu.pdflip_max_states_per_path(SOLO), mcu.FORMB_MAX_STATES_PER_PATH)
        self.assertEqual(mcu.pdflip_min_anchor_gap(SOLO), mcu.FORMB_MIN_ANCHOR_GAP)
        self.assertTrue(mcu.pdflip_cap_group_d(SOLO))
        self.assertEqual(mcu.pdflip_max_states_per_path(dict(SOLO, **{mcu.MAX_STATES_PER_PATH_ENV: "0"})), -1)   # 0 = off, as on group D

    def test_qwens_groups_are_unchanged(self):
        self.assertEqual(mcu.pdflip_max_states_per_path(QWEN_D), mcu.FORMB_MAX_STATES_PER_PATH)
        self.assertEqual(mcu.pdflip_max_states_per_path(DUAL_D), -1)        # group D without Form B: unbounded
        self.assertEqual(mcu.pdflip_min_anchor_gap(DUAL_D), 0)
        self.assertFalse(mcu.pdflip_cap_group_d(DUAL_D))
        self.assertEqual(mcu.pdflip_max_states_per_path({}), -1)            # no group, no Form B: upstream
        self.assertEqual(mcu.pdflip_min_anchor_gap({}), 0)


class TestTheIdlePublish(CustomTestCase):
    def test_the_solo_server_publishes_when_idle_like_group_d(self):
        with mock.patch.dict(os.environ, SOLO, clear=True):
            self.assertEqual(fnb._group(), "D")
            self.assertTrue(fnb.idle_publish_on())
        with mock.patch.dict(os.environ, QWEN_P, clear=True):
            self.assertEqual(fnb._group(), "P")
            self.assertFalse(fnb.idle_publish_on())
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(fnb._group(), "")
            self.assertFalse(fnb.idle_publish_on())


if __name__ == "__main__":
    unittest.main()
