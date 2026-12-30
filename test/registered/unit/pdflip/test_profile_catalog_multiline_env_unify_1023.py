"""UNIFY-1023: the catalog generator reads an ``environ.py`` field whose Env call spans lines.

The 27B registry defaults are written ``FLLIPER_X = EnvBool(\\n    _profile_default("FLLIPER_X", False))``; the
one-line regex skipped them, so four names of the 27B environ.py (FLLIPER_DFLASH_PLAN_SYNC_FREE,
FLLIPER_DFLASH_WINDOW_POOL_SYNC_FREE, FLLIPER_DFLASH_WINDOW_POOL_DEDUP_CARRY, ...) reached the shipped catalog only
through the NF tree's one-line form. In the unified tree the 27B form stands alone.
"""

import importlib.util
import os
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "python"))
PDFLIP = os.path.join(PY, "flliper", "srt", "pdflip")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PC = _load("t_pc_multiline_1023", os.path.join(PDFLIP, "profile_catalog.py"))

ENV = textwrap.dedent('''\
    class Envs:
        # one line
        FLLIPER_ONE = EnvBool(False)
        # spans two lines
        FLLIPER_TWO = EnvBool(
            _profile_default("FLLIPER_TWO", False))
        FLLIPER_THREE = EnvInt(
            _profile_default(
                "FLLIPER_THREE", 7))  # trailing
        FLLIPER_FOUR = EnvBool(_profile_default("FLLIPER_FOUR", True))
''')


class MultiLineEnv(unittest.TestCase):
    def test_multiline_fields_are_read(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "environ.py")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(ENV)
            f = PC.environ_fields(p)
        self.assertEqual(sorted(f), ["FLLIPER_FOUR", "FLLIPER_ONE", "FLLIPER_THREE", "FLLIPER_TWO"])
        self.assertEqual(f["FLLIPER_TWO"]["kind"], "EnvBool")
        self.assertEqual(f["FLLIPER_TWO"]["default"], '_profile_default("FLLIPER_TWO", False)')
        self.assertEqual(f["FLLIPER_TWO"]["comment"], "spans two lines")
        self.assertEqual(f["FLLIPER_TWO"]["line"], 5)
        self.assertEqual(f["FLLIPER_THREE"]["kind"], "EnvInt")
        self.assertIn('"FLLIPER_THREE", 7', f["FLLIPER_THREE"]["default"])
        self.assertEqual(f["FLLIPER_ONE"]["default"], "False")

    def test_the_tree_environ_carries_the_27b_registry_defaults(self):
        f = PC.environ_fields(os.path.join(PY, "flliper", "srt", "environ.py"))
        for n in ("FLLIPER_DFLASH_PLAN_SYNC_FREE", "FLLIPER_DFLASH_WINDOW_POOL_SYNC_FREE",
                  "FLLIPER_DFLASH_WINDOW_POOL_DEDUP_CARRY"):
            self.assertIn(n, f, n)
            self.assertEqual(f[n]["kind"], "EnvBool", n)


if __name__ == "__main__":
    unittest.main()
