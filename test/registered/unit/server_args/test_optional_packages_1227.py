# SPDX-License-Identifier: Apache-2.0
"""A start that needs a package which is not installed says which, what for, what happens without it and how to get it -- before a rank starts, and only then. None of the models' own start commands
needs one."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from flliper.srt import optional_packages as op
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4]


def without(*modules):
    """These packages are not there, every other one is."""
    return mock.patch.object(op, "have", lambda p: p.module not in modules)


class TestWhatIsSaid(unittest.TestCase):
    def test_a_backend_nobody_can_compute_is_refused(self):
        args = SimpleNamespace(linear_attn_decode_backend="cutedsl", attention_backend="fa4", moe_runner_backend="marlin")
        with without("cutlass", "quack", "flash_attn"):
            with self.assertRaises(ValueError) as c:
                op.check(args)
        text = str(c.exception)
        self.assertIn("cutlass and quack are not installed, and --linear-attn-decode-backend cutedsl computes with them. Choose another backend, or install: "
                      "pip install 'nvidia-cutlass-dsl[cu13]==4.7.1' 'quack-kernels>=0.6.5'", text)
        self.assertIn("flash_attn and cutlass are not installed, and --attention-backend fa4 computes with them", text)
        self.assertNotIn("marlin", text)
        with without():
            op.check(args)
        with without("quack"):
            self.assertEqual(len(op.missing_for(args)), 1)

    def test_a_slower_way_is_a_warning(self):
        qsa = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace()))
        with mock.patch("flliper.srt.layers.attention.qsa.config.is_qwen_qsa", return_value=True), without("tilelang"), self.assertLogs(op.logger, "WARNING") as said:
            op.check(qsa)
        self.assertRegex(said.output[0], r"tilelang is not installed, and this model picks with it .*long prompts take longer.*To install it: pip install 'tilelang==")
        for model, gone in ((True, ()), (False, ("tilelang",))):                                    # it is there; or the model has no use for it
            with mock.patch("flliper.srt.layers.attention.qsa.config.is_qwen_qsa", return_value=model), without(*gone), self.assertNoLogs(op.logger, "WARNING"):
                op.check(qsa)

    def test_a_missing_package_is_seen_without_an_import(self):
        self.assertTrue(op.have(op.Package("json", "")))
        self.assertFalse(op.have(op.Package("no_such_package_1227", "")))
        with mock.patch.dict(sys.modules, {"a_stand_in": SimpleNamespace(__spec__=None)}):
            self.assertFalse(op.have(op.Package("a_stand_in", "")))


class TestTheTables(unittest.TestCase):
    def test_every_setting_and_every_value_exists(self):
        from flliper.srt import server_args as SA

        fields = {f for f in SA.ServerArgs.__dataclass_fields__}
        self.assertEqual(sorted(set(op._SETTINGS) - fields), [])
        text = Path(SA.__file__).read_text(encoding="utf-8")
        for flag in op._SETTINGS.values():
            self.assertTrue(f'"{flag}"' in text or flag[2:].replace("-", "_") in fields, flag)
        choices = {v for n, c in vars(SA).items() if n.endswith("_CHOICES") for v in c if isinstance(v, str)}
        self.assertEqual(sorted(set(op._NEEDS) - choices), [])

    def test_the_words_that_install_a_package_are_those_of_the_project(self):
        """Not in the list every installation gets, but in a group of its own; tilelang is in the list."""
        text = (ROOT / "python/pyproject.toml").read_text(encoding="utf-8") if (ROOT / "python/pyproject.toml").exists() else self.skipTest("no pyproject.toml beside the tests")
        always, groups = text.split("[project.optional-dependencies]")
        for p in (op.CUTLASS, op.FLASH_ATTN, op.QUACK, op.DEEP_GEMM, op.TOKENSPEED):
            self.assertIn(f'"{p.requirement}"', groups)
            self.assertNotIn(re.split(r"[\[=>]", p.requirement)[0], always)
        self.assertIn(f'"{op.TILELANG.requirement}"', always)


class TestTheModels(unittest.TestCase):
    def test_no_start_command_of_ours_asks_for_one(self):
        """Read off the scripts themselves: the settings they pass to the server."""
        import argparse

        from flliper.srt.server_args import ServerArgs

        for script in sorted((ROOT / "scripts/serve").glob("*.sh")):
            if script.name == "common.sh":
                continue
            with tempfile.TemporaryDirectory() as t:
                out = subprocess.run(["bash", str(script)], env={"PATH": os.environ["PATH"], "DRY": "1", "MODEL_DIR": t, "DATA_DIR": t, "HOME": t}, capture_output=True, text=True, timeout=60).stdout.rstrip("\n").split("\n")
            p = argparse.ArgumentParser(exit_on_error=False)
            ServerArgs.add_cli_args(p)
            args, _ = p.parse_known_args(out[out.index("flliper.launch_server") + 1:])
            with without(*(q.module for q in (op.CUTLASS, op.FLASH_ATTN, op.QUACK, op.CUDNN, op.DEEP_GEMM, op.TOKENSPEED))):
                self.assertEqual(op.missing_for(args), [], script.name)


if __name__ == "__main__":
    unittest.main()
