# SPDX-License-Identifier: Apache-2.0
"""The persistent disk store of a Form B server that the pdflip launcher did not start (nemochonk-1220 k37, wired for ``scripts/serve`` on 27.12.2026).

Device 20.12. (operation 4b3112506f): right after READY a user session of ~340k tokens was read anew with cached=0: the launcher writes the store's
identity file and attaches it (epoch, suffixes), a server started without it did neither, so every start took the store for one of its own boot.
``pdflip.solo_l3.attach`` does the launcher's part in the server's parent before the ranks start, with the launcher's own functions. A store of another identity,
or pages without one, are moved aside by name, never deleted.

Who has attached is told by the launcher's mark, not by the group: the start command of Qwen3.8-Flash-Next runs ``flliper.launch_server`` as group D."""

from __future__ import annotations

import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from flliper.srt.pdflip import solo_l3 as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="stage-a-test-cpu")

SRT = Path(S.__file__).resolve().parents[1]
ALONE = {"FLLIPER_FORMHP": "1"}
AS_D = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D"}
BY_LAUNCHER = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D", "FLLIPER_PDFLIP_BOOT_TOKEN": "sw312261806"}


def _sa(model, hier=True, backend="file"):
    return SimpleNamespace(enable_hierarchical_cache=hier, hicache_storage_backend=backend, model_path=model, kv_cache_dtype="auto", json_model_override_args="{}")


class _Tmp(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.root = self._t.name
        self.model = os.path.join(self.root, "m")
        os.makedirs(self.model)
        with open(os.path.join(self.model, "params.json"), "w") as fh:
            json.dump({"dim": 8}, fh)
        self.store = os.path.join(self.root, "l3", "conversations")

    def tearDown(self):
        self._t.cleanup()

    def _env(self, base, **extra):
        return mock.patch.dict(os.environ, dict(base, FLLIPER_HICACHE_FILE_BACKEND_STORAGE_DIR=self.store, **extra), clear=True)


class TestWanted(_Tmp):
    def test_the_truth_table(self):
        for base, want in ((ALONE, True), (AS_D, True), (BY_LAUNCHER, False), (dict(AS_D, FLLIPER_PDFLIP_GROUP="P"), False), ({}, False)):
            with self._env(base):
                self.assertIs(S.wanted(_sa(self.model)), want, base)
        with self._env(AS_D):
            self.assertFalse(S.wanted(_sa(self.model, hier=False)))
            self.assertFalse(S.wanted(_sa(self.model, backend="mooncake")))
        with self._env(AS_D, FLLIPER_PDFLIP_L3_PERSIST="0"):
            self.assertFalse(S.wanted(_sa(self.model)))                      # the store of one boot, as before

    def test_the_launcher_writes_its_mark_for_every_group(self):
        """The mark is what keeps a launcher's store from being attached twice: it is written without a condition, and it is never empty."""
        text = (SRT / "pdflip" / "launcher.py").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"^( *)env\[\"" + S.LAUNCHER_ENV + r"\"\] = pdflip_boot_token$", text, re.M), ["    "])
        from flliper.srt.pdflip import launcher as L

        self.assertTrue(L.pdflip_boot_token(SimpleNamespace(tag="t")))


class TestAttach(_Tmp):
    def test_the_first_start_writes_the_identity_and_the_next_one_finds_it(self):
        for base in (ALONE, AS_D):
            with self._env(base):
                got = S.attach(_sa(self.model))
                self.assertEqual(got["state"], "new" if base is ALONE else "match")
                self.assertTrue(os.path.isfile(os.path.join(self.store, "L3_IDENTITY.json")))
                self.assertGreater(float(os.environ["FLLIPER_PDFLIP_L3_EPOCH"]), 0)
                self.assertEqual(os.environ["FLLIPER_HICACHE_FILE_BACKEND_STORAGE_DIR"], self.store)
                with open(os.path.join(self.store, "L3_SUFFIXES.D.json"), "w") as fh:
                    json.dump({"group": "D", "suffixes": ["-D"]}, fh)            # what the ranks record when they attach
                self.assertEqual(S.attach(_sa(self.model))["state"], "match")
                self.assertEqual(json.loads(os.environ["FLLIPER_PDFLIP_L3_INHERITED_SUFFIXES"]), ["-D"])

    def test_a_store_without_a_conversation_is_said(self):
        """A start that forgot to name its folder would begin anew elsewhere, unseen."""
        from flliper.srt.pdflip import launcher as L

        for found in ((0, 0, 0), (3, 48, 0)):
            with self._env(ALONE), mock.patch.object(L, "l3_persist_attach", return_value=found), self.assertLogs(S.logger.name, "INFO") as cm:
                S.attach(_sa(self.model))
            self.assertEqual(any("WARNING" in r and f"L3-PERSIST EMPTY dir={self.store} holds no conversation yet" in r for r in cm.output), found[0] == 0, cm.output)

    def test_pages_without_an_identity_are_moved_aside_by_name(self):
        os.makedirs(os.path.join(self.store, "00"))
        with open(os.path.join(self.store, "00", "abc.bin"), "wb") as fh:
            fh.write(b"x" * 16)
        with self._env(AS_D), self.assertLogs(S.logger.name, "WARNING") as cm:
            got = S.attach(_sa(self.model))
        self.assertEqual(got["state"], "new")
        kept = [d for d in os.listdir(os.path.dirname(self.store)) if os.path.isfile(os.path.join(os.path.dirname(self.store), d, "00", "abc.bin"))]
        self.assertEqual(len(kept), 1)                                            # moved or left beside, never deleted
        self.assertTrue(any("L3-PERSIST" in r for r in cm.output))

    def test_not_wanted_touches_nothing(self):
        with self._env(BY_LAUNCHER):
            self.assertIsNone(S.attach(_sa(self.model)))
        self.assertFalse(os.path.exists(self.store))


class TestTheServerAttaches(_Tmp):
    def test_before_any_rank_starts(self):
        """The environment the attach sets is the ranks', so it stands in front of the launch in ``Engine._launch_subprocesses``, once."""
        text = (SRT / "entrypoints" / "engine.py").read_text(encoding="utf-8")
        body = text[text.index("    def _launch_subprocesses("):]
        self.assertEqual(text.count("solo_l3.attach(server_args)"), 1)
        self.assertLess(body.index("solo_l3.attach(server_args)"), body.index("cls._launch_scheduler_processes("))

    def test_without_the_attach_no_start_ever_keeps_its_store(self):
        """The server before: two starts, no identity file, no epoch: the backend sees a store of one boot both times. With the attach it is kept from the first."""
        from flliper.srt.mem_cache.hicache_storage import HiCacheFile

        probe = SimpleNamespace(file_path=self.store, _l3p_on=HiCacheFile._l3p_on)
        with self._env(AS_D):
            os.makedirs(self.store, exist_ok=True)
            self.assertFalse(HiCacheFile._l3p_persistent_dir(probe))
            self.assertNotIn("FLLIPER_PDFLIP_L3_EPOCH", os.environ)
            self.assertEqual(HiCacheFile._l3p_group(), "D")                       # the ranks record under this name
            S.attach(_sa(self.model))
            self.assertTrue(HiCacheFile._l3p_persistent_dir(probe))


if __name__ == "__main__":
    unittest.main()
