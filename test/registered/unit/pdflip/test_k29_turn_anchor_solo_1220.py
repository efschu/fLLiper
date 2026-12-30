# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (k29): the TURN ANCHOR (pdflip/turn_anchor.py) on a Form B server WITHOUT the pdflip groups -- Qwen's Form B feature
(tools/profiles/profconv/nf-nvfp4-b.env:268, formhp-turnkeep-1120: the state at the start of the prompt's last
message as a SECOND extend track of the same forward, the end anchor stays; P2B102: returns without a loss 96.5 % against 91.5 %).

The Mistral Large 5 operating start sets no group and no token: the gates read FLLIPER_PDFLIP_GROUP == "D" literally and the token was the
launcher profile's variable. Main 20.12.: no new start variable -- the token from the model's tokenizer files (tekken.json
"[INST]" = 3), the gates through the role (k21 ``plays_group_d``), default ON, Qwen's launcher boots unchanged. Mistral's template has no
generation prompt (the prompt ends with "[/INST]"), so its turn position is the LAST "[INST]" itself, not the opener before the generation
prompt's."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from flliper.srt.pdflip import turn_anchor as ta
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="stage-a-test-cpu")

SOLO = {"FLLIPER_FORMHP": "1"}
QWEN_D = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D"}
QWEN_P = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "P"}
QTOK = {ta.TOKEN_ENV: "248045"}                    # Qwen's <|im_start|>, what its Form B profile exports
INST, END_INST, EOS = 3, 4, 2


def _sa(extra_buffer=True, interval=None, no_overlap=False):
    return SimpleNamespace(enable_mamba_extra_buffer=lambda: extra_buffer, mamba_checkpoint_interval=interval,
                           disable_overlap_schedule=no_overlap)


def _mistral_chat(sys_len=200, last_q=30):
    """<s> [SYSTEM_PROMPT] sys [/SYSTEM_PROMPT] [INST] u1 [/INST] a1 </s> [INST] u2 [/INST] -- the last turn start far from the end."""
    return ([1, 17] + [100] * sys_len + [18] + [INST] + [200] * 50 + [END_INST] + [500] * 40 + [EOS]
            + [INST] + [300] * last_q + [END_INST])


def _qwen_chat():
    """<|im_start|>system ... <|im_end|>\\n<|im_start|>user q<|im_end|>\\n<|im_start|>assistant\\n<think>\\n (248045 / 248046)."""
    return ([248045] + [9] * 300 + [248046, 198] + [248045] + [7] * 40 + [248046, 198] + [248045, 77091, 198, 248068, 198])


class _Model(unittest.TestCase):
    def setUp(self):
        self._saved = dict(ta._MODEL)
        ta.set_model_token(INST, "inst", "test: [INST] from tekken.json")

    def tearDown(self):
        ta._MODEL.clear()
        ta._MODEL.update(self._saved)


class TestTheModelToken(unittest.TestCase):
    def test_read_from_the_tokenizer_files(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "tekken.json"), "w") as fh:
                json.dump({"config": {}, "vocab": [{"rank": 0, "token_bytes": "AA=="}] * 3,
                           "special_tokens": [{"rank": 0, "token_str": "<unk>", "is_control": True},
                                              {"rank": 3, "token_str": "[INST]", "is_control": True},
                                              {"rank": 4, "token_str": "[/INST]", "is_control": True}]}, fh)
            self.assertEqual(ta._token_from_files(d)[:3], (3, "[INST]", "inst"))
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "tokenizer.json"), "w") as fh:
                json.dump({"added_tokens": [{"id": 248045, "content": "<|im_start|>", "special": True}]}, fh)
            self.assertEqual(ta._token_from_files(d)[:3], (248045, "<|im_start|>", "chatml"))
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(ta._token_from_files(d)[0])

    def test_model_token_reads_once_and_names_the_form(self):
        saved = dict(ta._MODEL)
        try:
            ta._MODEL.update(done=False, tok=None, form="chatml", why="")
            with tempfile.TemporaryDirectory() as d:
                with open(os.path.join(d, "tekken.json"), "w") as fh:
                    fh.write('{"special_tokens": [{"rank": 3, "token_str": "[INST]", "is_control": true}]}')
                self.assertEqual(ta.model_token(d), 3)
            self.assertEqual(ta.model_token("/nonexistent"), 3)       # read once
            self.assertEqual(ta.turn_form(3), "inst")
            self.assertEqual(ta.turn_form(248045), "chatml")
        finally:
            ta._MODEL.clear()
            ta._MODEL.update(saved)


class TestTheGates(_Model):
    def _env(self, env):
        return mock.patch.dict(os.environ, env, clear=True)

    def test_the_solo_server_derives_the_token_and_is_armed(self):
        with self._env(SOLO):
            self.assertEqual(ta.token(), INST)
            self.assertEqual(ta.armed(_sa()), INST)
            self.assertTrue(ta.d_mode())
            self.assertIsNone(ta.armed(_sa(extra_buffer=False)))          # the track form it needs, as for group D
            self.assertIsNone(ta.armed(_sa(interval=4096)))

    def test_zero_switches_it_off_and_the_variable_wins(self):
        with self._env(dict(SOLO, **{ta.TOKEN_ENV: "0"})):
            self.assertIsNone(ta.token())
            self.assertIsNone(ta.armed(_sa()))
        with self._env(dict(SOLO, **{ta.TOKEN_ENV: "11"})):
            self.assertEqual(ta.token(), 11)

    def test_qwens_launcher_boots_are_unchanged(self):
        with self._env(dict(QWEN_D, **QTOK)):
            self.assertEqual(ta.armed(_sa()), 248045)
            self.assertTrue(ta.d_mode())
        with self._env(QWEN_D):
            self.assertIsNone(ta.token())                                   # a launcher boot: the variable alone
        with self._env(dict(QWEN_P, **QTOK)):
            self.assertIsNone(ta.armed(_sa()))                              # P: only without the overlap schedule
            self.assertEqual(ta.armed(_sa(no_overlap=True)), 248045)
            self.assertFalse(ta.d_mode())
        with self._env({}):
            self.assertIsNone(ta.token())                                   # a stock server
        with self._env({"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_DUAL_LAYOUT": "1"}):
            self.assertIsNone(ta.token())                                   # the 27B dual layout names its groups

    def test_mutant_the_literal_group_gates_leave_the_solo_server_off(self):
        with self._env(SOLO):
            with mock.patch.object(ta, "_plays_d", lambda env=None: str(os.environ.get("FLLIPER_PDFLIP_GROUP", "")).upper() == "D"):
                self.assertIsNone(ta.token())
                self.assertIsNone(ta.armed(_sa()))
                self.assertFalse(ta.d_mode())


class TestTheMistralPosition(_Model):
    def test_the_turn_position_is_the_last_inst(self):
        ids = _mistral_chat()
        last = max(i for i, t in enumerate(ids[:-1]) if t == INST)
        self.assertEqual(ta.boundary(ids, INST), last)
        self.assertEqual(ta.anchor_pos(ids, INST, 64), (last // 64) * 64)
        # the old rule (a generation prompt among the last 16 ids) finds none in a Mistral prompt
        with mock.patch.object(ta, "turn_form", lambda tok: "chatml"):
            self.assertIsNone(ta.boundary(ids, INST))

    def test_one_message_behind_a_system_prompt_anchors_the_system_prompt(self):
        ids = [1, 17] + [100] * 300 + [18] + [INST] + [200] * 5000 + [END_INST]
        self.assertEqual(ta.anchor_pos(ids, INST, 64), (303 // 64) * 64)

    def test_no_gen_or_close_fork_on_mistral(self):
        ids = [1, 17] + [100] * 200 + [18, INST] + [200] * 50 + [END_INST] + [500] * 9 + [EOS, INST] + [300] * 5 + [END_INST]
        self.assertIsNone(ta.gen_fork_pos(ids, INST, 64))
        self.assertIsNone(ta.close_fork_pos(ids, INST, 64))

    def test_a_step_plans_the_turn_track_on_its_grid_below_the_inst(self):
        """Page 1 (the Mistral boot): the "[INST]" index is on the step's 64-grid only by chance -- the planned track is the deepest
        grid point of the step at or below it, strictly below the step's own track, with a drawn slot."""
        ids = _mistral_chat(sys_len=200, last_q=300)
        last = max(i for i, t in enumerate(ids[:-1]) if t == INST)          # 296
        req = SimpleNamespace(rid="c7620af8", origin_input_ids=ids, output_ids=[], cache_protected_len=0)
        prefix, end = 10, len(ids)
        main = prefix + ((end - prefix) // 64) * 64
        batch = SimpleNamespace()
        with mock.patch.object(ta, "_draw_slot", lambda b: ("slot7", False)), \
                mock.patch.object(ta, "_put_plan", lambda b, d, r, row, attr, t, slot, p, e: ("planned", t, slot)), \
                mock.patch.object(ta, "note_d_planned", lambda *a, **k: None), \
                mock.patch.dict(os.environ, SOLO, clear=True):
            got = ta._note_turn_twin_steps(batch, None, req, 0, prefix, end, main, 64, 1, INST, ())
        self.assertEqual(got, ("planned", prefix + ((last - prefix) // 64) * 64, "slot7"))
        self.assertLessEqual(got[1], last)
        self.assertLess(got[1], main)

    def test_mutant_without_the_grid_snap_page_1_plans_nothing(self):
        ids = _mistral_chat(sys_len=200, last_q=300)
        last = max(i for i, t in enumerate(ids[:-1]) if t == INST)
        self.assertNotEqual((last - 10) % 64, 0)
        self.assertIsNone(ta.step_target(10, len(ids), last, 64, 10 + ((len(ids) - 10) // 64) * 64))

    def test_qwens_positions_are_unchanged(self):
        ids = _qwen_chat()
        # the generation prompt's opener is the last 248045; the turn position the 248045 before it (the user message)
        self.assertEqual(ta.boundary(ids, 248045), 303)
        self.assertEqual(ta.gen_fork_pos(ids, 248045, 64), (346 // 64) * 64)


if __name__ == "__main__":
    unittest.main()
