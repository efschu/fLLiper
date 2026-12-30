"""U3c (23.10.): the PRODUCT layer is fLLiper (``FLLIPER_*``, ``/opt/flliper``, ``/var/lib/flliper``, ``x-flliper``, ``flliper-*.service``);
what a user or a rig persisted under the old product name is still READ.

Pinned here, without GPU, docker or network:

* ``name_compat.fold_product_env`` / ``canonical_env``: the old prefix moves onto ``FLLIPER_*`` (``<old>_TAG`` -> ``FLLIPER_BOOT_TAG``), the
  new name wins, the old one is dropped and reported as legacy, a shell-only switch (``P_CHUNK_POLICY``) is never folded;
* ``compat_shims.product_path``: a state directory that exists only under the old product name is used, the new one wins when both
  exist, nothing is created;
* ``training.service.parse_extension``: the old ``x-<product>`` object and metadata keys are read, the new key wins;
* ``profile_json``: ``${<old>_X}`` references of stored user profiles are read as the new names;
* the container entrypoint's ``ep_fold_legacy_names`` (extracted and run in bash): new wins, one deprecation line, the old names are gone.
"""

import os
import re
import subprocess
import tempfile
import unittest
from unittest import mock

from flliper.srt import compat_shims as cs
from flliper.srt import name_compat as nc
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

OLD_PREFIX = "HTS" + "GLANG_"     # the old product prefix, built so that this file names it only here
OLD_NAME = "hts" + "glang"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


class TestFoldProductEnv(CustomTestCase):
    def test_old_prefix_moves_onto_the_new_name(self):
        env = {OLD_PREFIX + "PROFILE": "27b", OLD_PREFIX + "TRANSPORT": "nccl", "PATH": "/bin"}
        rep = {}
        nc.fold_product_env(env, rep)
        self.assertEqual(env, {"FLLIPER_PROFILE": "27b", "FLLIPER_TRANSPORT": "nccl", "PATH": "/bin"})
        self.assertEqual(sorted(rep["legacy"]), [OLD_PREFIX + "PROFILE", OLD_PREFIX + "TRANSPORT"])

    def test_tag_goes_to_boot_tag(self):
        env = {OLD_PREFIX + "TAG": "dkr1"}
        nc.fold_product_env(env)
        self.assertEqual(env, {"FLLIPER_BOOT_TAG": "dkr1"})

    def test_new_wins_and_a_differing_pair_is_reported(self):
        env = {OLD_PREFIX + "FORCE": "0", "FLLIPER_FORCE": "1", OLD_PREFIX + "DRAFT": "x", "FLLIPER_DRAFT": "x"}
        rep = {}
        nc.fold_product_env(env, rep)
        self.assertEqual(env, {"FLLIPER_FORCE": "1", "FLLIPER_DRAFT": "x"})
        self.assertEqual(rep["conflicts"], [(OLD_PREFIX + "FORCE", "FLLIPER_FORCE")])
        self.assertNotIn("legacy", rep)

    def test_a_shell_only_switch_is_never_folded_by_python(self):
        # FLLIPER_P_CHUNK_POLICY is also the runtime policy variable of the P group; "dynamic" without a spec is an error elsewhere
        env = {OLD_PREFIX + "P_CHUNK_POLICY": "dynamic"}
        nc.fold_product_env(env)
        self.assertEqual(env, {OLD_PREFIX + "P_CHUNK_POLICY": "dynamic"})
        self.assertIsNone(nc.product_env_new_name(OLD_PREFIX + "P_CHUNK_POLICY"))

    def test_canonical_env_does_it_first_and_reports(self):
        env = {OLD_PREFIX + "INSTRUMENTS": "1"}
        rep = {}
        nc.canonical_env(env, report=rep)
        self.assertEqual(env, {"FLLIPER_INSTRUMENTS": "1"})
        self.assertIn(OLD_PREFIX + "INSTRUMENTS", rep["legacy"])

    def test_the_import_bridge_announces_the_old_prefix_once(self):
        from flliper import _compat_boot

        _compat_boot.reset_announcements()
        env = {OLD_PREFIX + "PROFILE": "nf"}
        with self.assertLogs("flliper._compat_boot", level="WARNING") as cm:
            _compat_boot.bridge_environ(env)
        self.assertEqual(env, {"FLLIPER_PROFILE": "nf"})
        self.assertIn(OLD_PREFIX + "PROFILE", "\n".join(cm.output))
        _compat_boot.reset_announcements()


class TestProductPath(CustomTestCase):
    def test_legacy_spelling_of_a_product_path(self):
        self.assertEqual(cs.legacy_product_path("/var/lib/flliper/evidence"), "/var/lib/%s/evidence" % OLD_NAME)
        self.assertEqual(cs.legacy_product_path("/c/flliper-planner/bench_runs"), "/c/%s-planner/bench_runs" % OLD_NAME)
        self.assertEqual(cs.legacy_product_path("/x/y"), "/x/y")

    def test_old_directory_is_used_only_when_the_new_one_is_absent(self):
        with tempfile.TemporaryDirectory() as td:
            new = os.path.join(td, "flliper", "training")
            old = os.path.join(td, OLD_NAME, "training")
            self.assertEqual(cs.product_path(new), new)                 # neither exists: the new name
            os.makedirs(old)
            self.assertEqual(cs.product_path(new), old)                 # only the old one exists: it is used
            os.makedirs(new)
            self.assertEqual(cs.product_path(new), new)                 # both exist: the new one wins
            self.assertTrue(os.path.isdir(old))                         # nothing is moved or deleted

    def test_default_roots_follow_the_new_name(self):
        from flliper.srt.training import feasibility as TF
        from flliper.srt.workbench import service as WS

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"XDG_CACHE_HOME": td}):
            os.environ.pop("FLLIPER_TRAINING_ROOT", None)
            os.environ.pop("FLLIPER_WORKBENCH_ROOT", None)
            self.assertEqual(str(TF.default_artifact_root()), os.path.join(td, "flliper", "training"))
            self.assertEqual(str(WS.default_artifact_root()), os.path.join(td, "flliper", "workbench"))
            os.makedirs(os.path.join(td, OLD_NAME, "workbench"))
            self.assertEqual(str(WS.default_artifact_root()), os.path.join(td, OLD_NAME, "workbench"))


class TestApiNamespace(CustomTestCase):
    def test_old_extension_key_is_read_and_the_new_one_wins(self):
        from flliper.srt.training import service as TS
        from flliper.srt.training import store as ST

        self.assertEqual(ST.EXTENSION_KEY, "x-flliper")
        old_key = "x-" + OLD_NAME
        body = {"metadata": {old_key + ".method": "lora", "x-flliper.method": "qlora", "unrelated": "1"},
                old_key: {"total_steps": 10}, "x-flliper": {"save_steps": 5}}
        self.assertEqual(TS.parse_extension(body), {"method": "qlora", "total_steps": 10, "save_steps": 5})
        self.assertEqual(TS.parse_extension({old_key: '{"method": "freeze"}'}), {"method": "freeze"})

    def test_model_card_emits_the_new_field_name(self):
        from flliper.srt.entrypoints.openai.protocol import ModelCard

        card = ModelCard(id="m", root="m", **{"x-flliper": {"served_by": "local"}})
        self.assertEqual(card.model_dump(by_alias=True, exclude_none=True)["x-flliper"], {"served_by": "local"})

    def test_workbench_routes_answer_under_both_namespaces(self):
        src = open(os.path.join(ROOT, "python/flliper/srt/entrypoints/http_server.py"), encoding="utf-8").read()
        for tail in ("", "/events", "/pause", "/enqueue"):
            self.assertIn('"/x-flliper/workbench%s"' % tail, src)
            self.assertIn('"/x-%s/workbench%s"' % (OLD_NAME, tail), src)


class TestProfileJsonStoredRefs(CustomTestCase):
    def test_old_references_of_stored_user_profiles_are_read_as_the_new_names(self):
        from flliper.srt.pdflip import profile_json as PJ

        self.assertEqual(PJ._modernize_refs("pre-${%sTAG}-post" % OLD_PREFIX), "pre-${FLLIPER_BOOT_TAG}-post")
        self.assertEqual(PJ._modernize_refs("$%sDRAFT" % OLD_PREFIX), "$FLLIPER_DRAFT")
        self.assertEqual(PJ._modernize_refs("${FLLIPER_BOOT_TAG}"), "${FLLIPER_BOOT_TAG}")
        self.assertIn("FLLIPER_BOOT_TAG", PJ.PLACEHOLDERS)
        self.assertEqual(PJ._from_placeholders("x-${%sTAG}" % OLD_PREFIX), "x-@@FLLIPER_BOOT_TAG@@")
        self.assertEqual(PJ._q("a${%sTAG}b" % OLD_PREFIX), PJ._q("a${FLLIPER_BOOT_TAG}b"))


class TestEntrypointFold(CustomTestCase):
    """The container entrypoint (docker/pdflip-release/entrypoint.sh): the fold function, extracted, run in bash."""

    @staticmethod
    def _fold(env_lines):
        text = open(os.path.join(ROOT, "docker/pdflip-release/entrypoint.sh"), encoding="utf-8").read()
        m = re.search(r"^_ep_log\(\).*?^ep_resolve_product_names\(\) \{.*?^\}\n", text, flags=re.S | re.M)
        assert m, "ENTRYPOINT-NAMES block not found"
        script = "set -Eeuo pipefail\n%s\n%s\nep_resolve_product_names\n" \
                 'echo "PROFILE=${FLLIPER_PROFILE-} TAG=${FLLIPER_BOOT_TAG-} PCP=${FLLIPER_P_CHUNK_POLICY-} OLD=$(compgen -v %s | tr "\\n" " ")"\n' \
                 % (env_lines, m.group(0), OLD_PREFIX)
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}, timeout=30)
        return r

    def test_old_names_are_read_announced_once_and_removed(self):
        r = self._fold("export %sPROFILE=nf %sTAG=t1 %sP_CHUNK_POLICY=fixed" % (OLD_PREFIX, OLD_PREFIX, OLD_PREFIX))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertRegex(r.stdout, r"PROFILE=nf TAG=t1 PCP=fixed OLD=\s*$")
        self.assertEqual(r.stderr.count("DEPRECATED"), 1, r.stderr)

    def test_new_wins_and_a_conflict_is_loud(self):
        r = self._fold("export FLLIPER_PROFILE=27b %sPROFILE=nf" % OLD_PREFIX)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("PROFILE=27b", r.stdout)
        self.assertIn("CONFLICT", r.stderr)
        self.assertNotIn("DEPRECATED", r.stderr)      # the old name was not USED: the new one was set


if __name__ == "__main__":
    unittest.main()
