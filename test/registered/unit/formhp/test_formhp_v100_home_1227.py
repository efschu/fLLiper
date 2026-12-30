# SPDX-License-Identifier: Apache-2.0
"""Everything a start looks for has ONE place in the image and a variable that names another: the V100 cards' Python environment (formhp_v100_home), the files of the picture model. No default names a
folder of the machine this was written on. No card, no process of a rank."""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from flliper.srt import formhp_v100_home as home
from flliper.srt.entrypoints import foreign_rank as fr
from flliper.srt.entrypoints import foreign_rank_gate as gate
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

PACKAGE = Path(fr.__file__).resolve().parents[2]
CONTAINER = PACKAGE / "srt/layers/moe/formhp_v100_container"


class TestOnePlace(unittest.TestCase):
    def test_the_folder_and_what_names_another(self):
        self.assertEqual((home.home({}), home.python({}), home.tms_dir({})), ("/opt/flliper/v100", "/opt/flliper/v100/bin/python", "/opt/flliper/v100/tms"))
        env = {home.ENV: "/e"}
        self.assertEqual((home.python(env), home.tms_dir(env)), ("/e/bin/python", "/e/tms"))
        env.update({home.PYTHON_ENV: "/p/python", home.TMS_ENV: "/t", home.ONECAT_ENV: "/c"})
        self.assertEqual((home.python(env), home.tms_dir(env), home.onecat_dir(env)), ("/p/python", "/t", "/c"))

    def test_a_rank_takes_the_1cat_libraries_of_its_own_interpreter(self):
        """Two copies of one library in a process register its operators twice and end it (formhp_v100_extload)."""
        lib = "lib/python%d.%d/site-packages/vllm" % sys.version_info[:2]
        with tempfile.TemporaryDirectory() as t, mock.patch.object(sys, "path", ["/nowhere", t]):
            self.assertEqual(home.onecat_dir({}), f"/opt/flliper/v100/{lib}")                       # the server's own process has none
            (Path(t) / "vllm").mkdir()
            self.assertEqual(home.onecat_dir({home.ENV: "/e"}), f"/e/{lib}")                        # another vllm without them is not it
            (Path(t) / "vllm/_C.abi3.so").write_bytes(b"")
            self.assertEqual(home.onecat_dir({home.ENV: "/e"}), f"{t}/vllm")

    def test_the_shell_scripts_have_the_same_default(self):
        for name in ("v100_run.sh", "v100_init.sh", "v100_graphlib.sh"):
            text = (CONTAINER / name).read_text(encoding="utf-8")
            self.assertIn(f"${{{home.ENV}:-{home.DEFAULT}}}", text, name)
            self.assertIn(f"${{{home.PYTHON_ENV}:-", text, name)

    def test_a_missing_environment_is_said_with_its_name(self):
        spec = fr.parse_specs('[{"tp_rank": 3, "bdf": "0000:14:00.0", "python": "/not/there/python"}]')[3]
        for call, error in ((lambda: fr.launch_scheduler_rank(spec, "x"), fr.ForeignRankError), (lambda: gate.preflight(spec), gate.ForeignRankStaticFault)):
            with self.assertRaisesRegex(error, r"'/not/there/python'.*the V100 cards' own Python environment: FLLIPER_V100_HOME=/opt/flliper/v100"):
                call()

    def test_the_rank_gets_the_memory_saver_of_that_environment(self):
        spec = fr.parse_specs('[{"tp_rank": 3, "bdf": "0000:14:00.0"}]')[3]
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "tms/torch_memory_saver").mkdir(parents=True)
            hook = Path(t) / "tms/torch_memory_saver_hook_mode_preload_cu12_ring_current.so"
            hook.write_bytes(b"")
            got = fr.child_env(spec, {home.ENV: t})
            self.assertEqual((got["FLLIPER_V100_TMS_DIR"], got["FLLIPER_V100_TMS_SO"], got[home.ENV]), (f"{t}/tms", str(hook), t))


class TestPictures(unittest.TestCase):
    def test_files_nobody_named_are_asked_for_by_name(self):
        spec = importlib.util.spec_from_file_location("inprocess_alone", PACKAGE / "multimodal_gen/inprocess.py")      # (the package around it needs what only the picture part installs)
        I = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(I)
        with mock.patch.dict(os.environ):
            for k in I.DEFAULT_PATHS:
                os.environ.pop(k, None)
            for k in ("FLLIPER_IMAGE_MODEL_PATH", "FLLIPER_IMAGE_TRANSFORMER_WEIGHTS", "FLLIPER_IMAGE_TEXT_ENCODER_WEIGHTS"):
                with self.assertRaisesRegex(ValueError, f"{k} is not set: pictures need the files of Qwen-Image 2.1 Turbo"):
                    I.configured_path(k)
                os.environ[k] = "/named"
                self.assertEqual(I.configured_path(k), "/named")
            self.assertEqual(I.configured_path("FLLIPER_IMAGE_TRITON_CACHE_DIR"), os.path.expanduser("~/.triton-pictures"))


class TestNoFolderOfOneMachine(unittest.TestCase):
    MACHINE = re.compile(r"/media/\w|192\.168\.")

    def test_no_string_the_code_uses(self):
        """Comments and docstrings do not count: they are looked through before the release, by people."""
        found = []
        for p in sorted(PACKAGE.rglob("*.py")):
            name = p.relative_to(PACKAGE).as_posix()
            text = p.read_text(encoding="utf-8", errors="replace")
            if name.startswith("test/") or not self.MACHINE.search(text):
                continue
            tree = ast.parse(text)
            said = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
            found += [f"{name}:{n.lineno}: {n.value[:80]!r}" for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in said and self.MACHINE.search(n.value)]
        self.assertEqual(found, [])

    def test_no_line_of_a_shell_script(self):
        found = []
        for p in sorted(PACKAGE.rglob("*.sh")):
            name = p.relative_to(PACKAGE).as_posix()
            found += [f"{name}:{i}: {z.strip()[:100]}" for i, z in enumerate(p.read_text(encoding="utf-8").split("\n"), 1) if self.MACHINE.search(z.split(" #")[0]) and not z.lstrip().startswith("#")]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
