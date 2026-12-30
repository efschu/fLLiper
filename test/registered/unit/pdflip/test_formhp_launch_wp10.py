"""WP10: Form B single-group launcher mode (--formhp) and profile nf-nvfp4-b.

Design: nf-formb-design-1025.md (E1, D1, C2, WP10); configuration C2 is the default (online FP8 of the
dense set + FP8 head, DFlash2 drafter, MTP selectable), the KLD check is REPORTED not a refusal, a BF16-dense switch stays.

* ``TestOptionsAndWords``   the pure builder: drafter words, env, option validation, option/words consistency
* ``TestProfileArgvSnapshot``  ``tools/profiles/profconv/nf-nvfp4-b.env`` evaluated like the entrypoint: committed argv snapshot
                            (regenerate with FORMHP_REGEN_GOLDEN=1), the row-by-row diff against nf-nvfp4-d, the switches
* ``TestGates``             flip/front/SCHEDULER_RULES gate, KV-token-cut, inventory, dual layout, drafter mismatch
* ``TestLauncherWiring``    the parser flags, an early refusal through ``launcher.main``, default path untouched
* ``TestPlannerStub``       the hook names the WP1 gap; a real boot is refused while the runtime modules are missing

CPU only: no NVML, no CUDA, no network, no Docker.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shlex
import types
import unittest
from unittest import mock

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

try:
    from flliper.srt.pdflip import formhp_launch as F
    from flliper.srt.pdflip import launcher
    from flliper.srt.pdflip import propose_oracle as O
except Exception as exc:  # pragma: no cover
    pytest.skip(f"pdflip launcher unavailable: {exc}", allow_module_level=True)

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

HERE = pathlib.Path(__file__).resolve().parent
TREE = pathlib.Path(launcher.__file__).resolve().parents[4]
PROFILES = TREE / "tools" / "profiles" / "profconv"
PROFILE = str(PROFILES / "nf-nvfp4-b.env")
BASE = str(PROFILES / "nf-nvfp4-d.env")
GOLDEN = HERE / "fixtures" / "formhp" / "nf_nvfp4_b_argv.json"


def _li(path=PROFILE, **env):
    # the profile works its seats out with formhp_rows.py of the tree it starts (in the image: /opt/flliper/src-nf); here that is this tree
    with mock.patch.dict(os.environ, {"FLLIPER_TREE": str(TREE), **env}, clear=False):
        return O.profile_launch_input(path, asset_dirs=())


def _val(argv, flag):
    return argv[argv.index(flag) + 1]


def _values(words, flag):
    out = []
    for i, w in enumerate(words):
        if w == flag and i + 1 < len(words):
            out.append(words[i + 1])
    return out


class _Card:
    def __init__(self, total_mib):
        self.total_mib = total_mib


REF = [_Card(32607), _Card(20480), _Card(20480)]


def _ns(argv):
    ap = launcher.build_parser()
    return ap.parse_args(["--tree", "/t", "--tag", "x"] + list(argv))


class TestOptionsAndWords(unittest.TestCase):
    def test_defaults_are_dflash2_and_checkpoint_bf16(self):
        # formhp-densebf16-1030 (dense + head as in the original checkpoint): C2's fp8/fp8 is a switch
        o = F.FormHpOptions()
        self.assertEqual((o.drafter, o.dense_quant, o.head_quant, o.kld_report), ("dflash2", "bf16", "bf16", True))
        o.validate()
        self.assertEqual(F.formhp_env(o), {
            "FLLIPER_FORMHP": "1", "FLLIPER_FORMHP_DRAFTER": "dflash2", "FLLIPER_FORMHP_DENSE_QUANT": "bf16",
            "FLLIPER_FORMHP_HEAD_QUANT": "bf16", "FLLIPER_FORMHP_KLD_REPORT": "1",
            # formhp-sharedhc-1030 / formhp-a16-1030: shared experts + HC BF16, dense W8A16 above 16 rows too
            "FLLIPER_FORMHP_SHARED_HC_QUANT": "bf16", "FLLIPER_FORMHP_DENSE_PREFILL_ACT": "a16",
            # formhp-vision-lease-1026: the Form B default is the leased tower (--pdflip-vision transient)
            "FLLIPER_FORMHP_VISION": "lease"})
        self.assertEqual(F.formhp_env(F.FormHpOptions(vision="resident"))["FLLIPER_FORMHP_VISION"], "resident")
        self.assertEqual(F.formhp_env(F.FormHpOptions(vision="off"))["FLLIPER_FORMHP_VISION"], "off")

    def test_dflash2_words_are_the_port_report_flags(self):
        w = F.drafter_words(F.FormHpOptions())
        self.assertEqual(w, [
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", os.environ.get("FLLIPER_MODELS_DIR", "/models") + "/Qwen3.8-Flash-Next-DFlash2-incoai",
            "--speculative-draft-model-quantization", "unquant", "--speculative-num-draft-tokens", "8",
            "--mamba-ssm-dtype", "float32", "--linear-attn-decode-backend", "triton"])

    def test_mtp_words_use_the_checkpoint_mtp(self):
        w = F.drafter_words(F.FormHpOptions(drafter="mtp", model_path="/m/ckpt"))
        self.assertEqual(_val(w, "--speculative-algorithm"), "NEXTN")
        self.assertEqual(_val(w, "--speculative-draft-model-path"), "/m/ckpt")
        self.assertNotIn("DFLASH", w)
        self.assertNotIn("--linear-attn-decode-backend", w)

    def test_option_validation(self):
        with self.assertRaisesRegex(F.FormHpRefused, "drafter"):
            F.FormHpOptions(drafter="eagle3").validate()
        with self.assertRaisesRegex(F.FormHpRefused, "dense-quant"):
            F.FormHpOptions(dense_quant="int8").validate()
        # formhp-int8g32-1030: head and dense are decoupled (measured apart) -- BF16 dense + FP8 head is a valid pair now
        F.FormHpOptions(dense_quant="bf16", head_quant="fp8").validate()
        F.FormHpOptions(dense_quant="bf16", head_quant="int8g32").validate()
        F.FormHpOptions(dense_quant="bf16", head_quant="bf16").validate()
        F.FormHpOptions(dense_quant="fp8", head_quant="bf16").validate()  # FP8 dense + BF16 head is allowed

    def test_kld_report_is_a_switch_not_a_refusal(self):
        o = F.FormHpOptions(kld_report=False)
        o.validate()
        self.assertEqual(F.formhp_env(o)["FLLIPER_FORMHP_KLD_REPORT"], "0")
        self.assertIn("never a refusal", F.apply_formhp(_ns(self._argv(kld="off")), self._argv(kld="off"), {}))

    @staticmethod
    def _argv(drafter="dflash2", kld="on", extra_d=None):
        words = F.drafter_words(F.FormHpOptions(drafter=drafter, model_path="/m/ckpt"))
        return ["--formhp", "--formhp-drafter", drafter, "--formhp-kld-report", kld, "--model", "/m/ckpt",
                "--extra-d", extra_d if extra_d is not None else shlex.join(words)]

    def test_words_must_match_the_switch(self):
        o = F.FormHpOptions()
        F.check_options_vs_words(o, shlex.split("--speculative-algorithm DFLASH --speculative-draft-model-quantization unquant "
                                                 "--linear-attn-decode-backend triton"))
        for words, msg in [
            ("", "no --speculative-algorithm"),
            ("--speculative-algorithm NEXTN", "needs --speculative-algorithm DFLASH"),
            ("--speculative-algorithm DFLASH --linear-attn-decode-backend triton", "unquant"),
            ("--speculative-algorithm DFLASH --speculative-draft-model-quantization unquant", "triton"),
        ]:
            with self.assertRaisesRegex(F.FormHpRefused, msg):
                F.check_options_vs_words(o, shlex.split(words))
        with self.assertRaisesRegex(F.FormHpRefused, "needs --speculative-algorithm NEXTN"):
            F.check_options_vs_words(F.FormHpOptions(drafter="mtp"), ["--speculative-algorithm", "DFLASH"])

    def test_env_registry_defaults_are_form_b_off(self):
        from flliper.srt.environ import envs

        self.assertIs(envs.FLLIPER_FORMHP.get(), False)
        self.assertEqual(envs.FLLIPER_FORMHP_DRAFTER.get(), "dflash2")
        self.assertEqual(envs.FLLIPER_FORMHP_DENSE_QUANT.get(), "bf16")  # formhp-densebf16-1030
        self.assertEqual(envs.FLLIPER_FORMHP_HEAD_QUANT.get(), "bf16")
        self.assertIs(envs.FLLIPER_FORMHP_KLD_REPORT.get(), True)
        self.assertEqual(envs.FLLIPER_FORMHP_HEAT_PRIOR.get(), "")
        for k in F.formhp_env(F.FormHpOptions(heat_prior="/h.json")):
            self.assertTrue(hasattr(envs, k), k)

    def test_server_args_accept_the_drafter_words(self):
        from flliper.srt.server_args import ServerArgs

        p = argparse.ArgumentParser()
        ServerArgs.add_cli_args(p)
        for drafter in ("dflash2", "mtp"):
            w = F.drafter_words(F.FormHpOptions(drafter=drafter, model_path="/m"))
            a = p.parse_args(["--model-path", "m"] + w)
            self.assertEqual(a.speculative_algorithm, "DFLASH" if drafter == "dflash2" else "NEXTN")


class TestProfileArgvSnapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree = mock.patch.dict(os.environ, {"FLLIPER_TREE": str(TREE)})     # (as :func:`_li`, for the tests that read the profile by themselves)
        tree.start()
        cls.addClassCleanup(tree.stop)
        cls.li = _li()
        cls.base = _li(BASE)

    def test_argv_equals_the_committed_snapshot(self):
        snap = {"profile": "nf-nvfp4-b", "argv": self.li.argv,
                "vars": {k: self.li.vars[k] for k in sorted(self.li.vars) if k.startswith("PROFILE_") and k != "PROFILE_REQUIRED_PATHS"}}
        if os.environ.get("FORMHP_REGEN_GOLDEN") == "1":
            GOLDEN.write_text(json.dumps(snap, indent=1) + "\n")
        want = json.loads(GOLDEN.read_text())
        self.assertEqual(snap["argv"], want["argv"])
        self.assertEqual(snap["vars"], want["vars"])

    def test_the_seats_and_the_kv_ceiling(self):
        # Without a word 32 seats share 2097152 tokens, and the decode graphs follow the ladder of formhp_rows; the base nf-nvfp4-d stays the bs1 D-only
        # form. A start that says six seats gets six (formhp-bs6-1026).
        # formhp-longctx-1101 + formhp-longctx-bs6-1101: NF_FORMB_LONGCTX=1 (default) raises context and per-request maximum to 1048576 for all seats
        # (elastic, the rest born on demand), adds the staged YaRN x4 override to BOTH groups' EXTRA and ROPE_LAZY_CACHE
        # to --env-d only; NF_FORMB_LONGCTX=0 is the old 524288/262144 form. The test pins the DEFAULT (LONGCTX=1).
        six = _li(NF_FORMB_SEATS="6", NF_FORMB_KV_TOKENS="1048576").argv
        for argv, seats, tokens, graphs in ((self.li.argv, "32", "2097152", "1 2 3 4 5 6 7 8 10 12 16 20 24 28 32"), (six, "6", "1048576", "1 2 3 4 5 6")):
            words = _val(argv, "--extra-d")
            self.assertIn(f"--max-running-requests {seats} ", words)
            self.assertIn(f"--max-total-tokens {tokens} ", words)
            self.assertIn(f"--cuda-graph-bs-decode {graphs} ", words)
            self.assertEqual(_val(argv, "--d-bs"), seats)
            self.assertEqual(_val(argv, "--extra-p").count(f"--max-total-tokens {tokens} "), 1)
        d = _val(self.li.argv, "--extra-d")
        self.assertIn("--context-length 1048576 ", d)
        self.assertIn("--max-kv-per-request 1048576 ", d)
        self.assertNotIn("--max-running-requests 1 ", d)
        # staged YaRN x4 on the text config (original 262144), same in both groups (PdFlipStoreDiskRefused needs both)
        self.assertIn("rope_type", d)
        self.assertIn("yarn", d)
        self.assertIn("staged", d)
        self.assertEqual(_val(self.li.argv, "--max-kv-per-request"), "1048576")  # the launcher's front cap follows
        self.assertIn("FLLIPER_ROPE_LAZY_CACHE=1", _val(self.li.argv, "--env-d"))
        b = _val(self.base.argv, "--extra-d")
        self.assertIn("--max-running-requests 1 ", b)
        self.assertEqual(_val(self.base.argv, "--d-bs"), "1")
        # group P's EXTRA (inert, P never starts) carries the same pool and context, once each
        p = _val(self.li.argv, "--extra-p")
        self.assertIn("--context-length 1048576 ", p)
        self.assertIn("staged", p)

    def test_fp8_uniform_marlin_is_in_the_profile_once(self):
        # ModelOpt NVFP4 + the inherited --pdflip-weight-source exchange is refused (W160 PdFlipFp8LayoutRefused) without it
        self.assertEqual(self.li.argv.count("--fp8-uniform-marlin"), 1)
        self.assertNotIn("--fp8-uniform-marlin", self.base.argv)

    def test_tmpfs_gib_is_sized_from_the_checkpoint_not_inherited(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            for i, size in enumerate((10 * 2**30, 20 * 2**30 + 1)):
                with open(os.path.join(d, f"layer-{i:05d}-experts-0000-0127.safetensors"), "wb") as fh:
                    fh.truncate(size)                       # sparse: apparent size only
            with open(os.path.join(d, "model-bf16-0001.safetensors"), "wb") as fh:
                fh.truncate(50 * 2**30)                     # not an expert shard: must not count
            li = _li(NF_FORMB_CKPT_DIR=d)
        # ceil(30 GiB + 1 B) = 31, + 2 GiB slack
        self.assertEqual(li.vars["PROFILE_TMPFS_GIB"], "33")
        self.assertNotEqual(li.vars["PROFILE_TMPFS_GIB"], self.base.vars["PROFILE_TMPFS_GIB"])

    def test_tmpfs_gib_without_a_visible_checkpoint_keeps_the_inherited_value_and_says_so(self):
        self.assertEqual(_li(NF_FORMB_CKPT_DIR="/nonexistent-formb-ckpt").vars["PROFILE_TMPFS_GIB"],
                         self.base.vars["PROFILE_TMPFS_GIB"])

    def test_default_switches_are_dflash2_and_checkpoint_bf16(self):
        a = self.li.argv
        # formhp-sharedhc-1030 / formhp-a16-1030: shared experts + HC BF16, dense W8A16 above 16 rows too
        # formhp-densebf16-1030: dense + head in the checkpoint's precision BF16 (C2's fp8 is a switch)
        self.assertEqual(a[:13], ["--formhp", "--formhp-drafter", "dflash2", "--formhp-dense-quant", "bf16",
                                  "--formhp-head-quant", "bf16", "--formhp-shared-hc-quant", "bf16",
                                  "--formhp-dense-prefill-act", "a16", "--formhp-kld-report", "on"])
        self.assertEqual(_val(a, "--d-kv-token-cut"), "off")
        self.assertEqual(a.count("--d-only"), 1)
        self.assertEqual(self.li.vars["PROFILE_D_ONLY"], "1")
        self.assertEqual(self.li.vars["PROFILE_SERVE_PORT"], "30032")
        self.assertEqual(self.li.vars["PROFILE_NAME"], "nf-nvfp4-b")

    def test_model_is_the_host_dealignai_path_everywhere(self):
        a = self.li.argv
        m = "/models/Qwen3.8-Flash-Next-ABLITERATED-NVFP4-dealignai"
        self.assertEqual(_val(a, "--model"), m)
        self.assertEqual(self.li.model, m)
        self.assertNotIn("Qwen3.8-Flash-Next-NVFP4-nvidia", " ".join(a))
        self.assertNotIn("albucino", " ".join(a))

    def test_extra_d_carries_exactly_the_dflash2_words(self):
        extra = shlex.split(_val(self.li.argv, "--extra-d"))
        self.assertEqual(_values(extra, "--speculative-algorithm"), ["DFLASH"])
        want = F.drafter_words(F.FormHpOptions())
        for i in range(0, len(want), 2):
            self.assertEqual(_values(extra, want[i]), [want[i + 1]], want[i])    # each word pair exactly once
        F.check_options_vs_words(F.FormHpOptions(), extra)
        for gone in ("NEXTN", "--speculative-num-steps", "--speculative-eagle-topk"):
            self.assertNotIn(gone, extra)

    def test_mtp_is_selectable_at_launch(self):
        li = _li(NF_FORMB_DRAFTER="mtp")
        a = li.argv
        self.assertEqual(_val(a, "--formhp-drafter"), "mtp")
        extra = shlex.split(_val(a, "--extra-d"))
        F.check_options_vs_words(F.FormHpOptions(drafter="mtp"), extra)
        self.assertEqual(_values(extra, "--speculative-draft-model-path"), [_val(a, "--model")])
        self.assertEqual(_values(extra, "--speculative-num-steps"), ["3"])
        self.assertNotIn("DFLASH", extra)
        self.assertNotIn("--linear-attn-decode-backend", extra)

    def test_bf16_dense_switch_keeps_the_head_bf16_too(self):
        a = _li(NF_FORMB_DENSE_QUANT="bf16").argv
        self.assertEqual(_val(a, "--formhp-dense-quant"), "bf16")
        self.assertEqual(_val(a, "--formhp-head-quant"), "bf16")      # follows
        a = _li(NF_FORMB_DENSE_QUANT="bf16", NF_FORMB_HEAD_QUANT="fp8").argv
        self.assertEqual((_val(a, "--formhp-dense-quant"), _val(a, "--formhp-head-quant")), ("bf16", "fp8"))
        # formhp-densebf16-1030: the FP8 measurement switch (former C2) -- the head follows it too
        a = _li(NF_FORMB_DENSE_QUANT="fp8").argv
        self.assertEqual((_val(a, "--formhp-dense-quant"), _val(a, "--formhp-head-quant")), ("fp8", "fp8"))
        a = _li(NF_FORMB_KLD_REPORT="off").argv
        self.assertEqual(_val(a, "--formhp-kld-report"), "off")

    def test_vision_switch_off_is_the_text_only_form(self):
        # formhp-vision-1026: NF_FORMB_VISION=off restores nf-nvfp4-d's `off` AND its language_model_only EXTRA-D
        a = _li(NF_FORMB_VISION="off").argv
        self.assertEqual(_val(a, "--pdflip-vision"), "off")
        self.assertIn("language_model_only", _val(a, "--extra-d"))
        self.assertEqual(a.count("--pdflip-vision"), 1)
        on = _li(NF_FORMB_VISION="resident").argv
        self.assertEqual(_val(on, "--pdflip-vision"), "resident")
        self.assertNotIn("language_model_only", _val(on, "--extra-d"))
        self.assertEqual(on.count("--pdflip-vision"), 1)
        # the profile's argv passes the launcher's own vision gate (no EXTRA override that would drop the tower)
        F.check_vision(F.FormHpOptions(vision="resident"), shlex.split(_val(on, "--extra-d")))

    def test_vision_default_is_the_lease(self):
        # formhp-vision-lease-1026: the default NF_FORMB_VISION=lease passes --pdflip-vision transient (= the lease under
        # --formhp) and KEEPS the language_model_only EXTRA-D (no tower in the model); the pixel ceiling is in the form env
        li = _li()
        self.assertEqual(_val(li.argv, "--pdflip-vision"), "transient")
        self.assertEqual(li.argv.count("--pdflip-vision"), 1)
        self.assertIn("language_model_only", _val(li.argv, "--extra-d"))
        F.check_vision(F.FormHpOptions(vision="transient"), shlex.split(_val(li.argv, "--extra-d")))
        self.assertEqual(li.env.get("FLLIPER_MM_IMAGE_MAX_PIXELS"), "4194304")
        self.assertEqual(_li(NF_FORMB_IMAGE_MAX_PIXELS="8388608").env.get("FLLIPER_MM_IMAGE_MAX_PIXELS"), "8388608")
        self.assertNotIn("FLLIPER_MM_IMAGE_MAX_PIXELS", _li(NF_FORMB_VISION="off").env)

    def test_bad_switch_values_fail_the_profile_read(self):
        from flliper.srt.pdflip import profile_json as PJ

        self.assertEqual(PJ.dump_env(PROFILE, "0")["rc"], "0")
        for k, v in (("NF_FORMB_DRAFTER", "eagle"), ("NF_FORMB_DENSE_QUANT", "int8"), ("NF_FORMB_HEAD_QUANT", "int4"),
                     ("NF_FORMB_KLD_REPORT", "maybe"), ("NF_FORMB_VISION", "transient"),
                     ("NF_FORMB_IMAGE_MAX_PIXELS", "4MP")):
            with mock.patch.dict(os.environ, {k: v}):
                raw = PJ.dump_env(PROFILE, "0")
            self.assertNotEqual(raw["rc"], "0", k)
            self.assertNotIn("--formhp", raw["arrays"].get("PROFILE_ARGS", []), k)   # stopped before this profile's argv was built

    def test_row_by_row_difference_against_nf_nvfp4_d(self):
        a, b = self.li.argv, self.base.argv
        # 1) the first sixteen tokens are ours: the --formhp switches, --d-kv-token-cut off and --fp8-uniform-marlin (W160)
        self.assertEqual(a[:16], ["--formhp", "--formhp-drafter", "dflash2", "--formhp-dense-quant", "bf16",
                                  "--formhp-head-quant", "bf16", "--formhp-shared-hc-quant", "bf16",
                                  "--formhp-dense-prefill-act", "a16", "--formhp-kld-report", "on", "--d-kv-token-cut", "off",
                                  "--fp8-uniform-marlin"])
        # 2) the base minus the two dropped front/flip flags (each with its value)
        rest_b, dropped, skip = [], [], False
        for t in b:
            if skip:
                dropped.append(t)
                skip = False
            elif t in ("--x-ceiling-tokens", "--wake-credit-reference-logs"):
                dropped.append(t)
                skip = True
            else:
                rest_b.append(t)
        self.assertEqual(sorted(dropped[0::2]), ["--wake-credit-reference-logs", "--x-ceiling-tokens"])
        rest_a = a[16:]
        self.assertEqual(len(rest_a), len(rest_b))
        # 3) everything else is carried byte for byte except exactly --model's value, --env-d (formhp-lazyrope-1101 /
        #    formhp-l2arena-1101: ROPE_LAZY_CACHE=1 + ARENA_GIB 4->12 + MAMBA_SLOTS 32->64 on the D group only),
        #    --pdflip-vision (formhp-vision-lease-1026: transient = the lease, instead of the base's off),
        #    --max-kv-per-request (formhp-longctx-1101: the front cap follows the 1M context), --d-bs, --extra-p, --extra-d
        diff = [i for i, (x, y) in enumerate(zip(rest_a, rest_b)) if x != y]
        self.assertEqual([rest_b[i - 1] for i in diff],
                         ["--model", "--env-d", "--pdflip-vision", "--max-kv-per-request", "--d-bs", "--extra-p", "--extra-d"])
        self.assertEqual(_val(a, "--pdflip-vision"), "transient")
        self.assertEqual(_val(b, "--pdflip-vision"), "off")
        # the lease builds NO tower: the language_model_only EXTRA-D stays (the processor still tokenizes images)
        self.assertIn("language_model_only", _val(a, "--extra-d"))
        self.assertIn("language_model_only", _val(b, "--extra-d"))
        self.assertNotIn("--x-ceiling-tokens", a)
        self.assertNotIn("--wake-credit-reference-logs", a)

    def test_dead_form_a_moe_words_are_dropped_from_extra_d(self):
        """formhp-int19-1026: --rank-moe-ratio / --rank-moe-resident-fraction are Form A words; no Form B rank reads
        them (tier module moe_tp_size 1, resident fraction 1.0 under FLLIPER_FORMHP) and the launcher only builds
        Form A artifacts from them. The D body drops both; the base keeps them; everything else of --extra-d stays."""
        d_b, d_base = shlex.split(_val(self.li.argv, "--extra-d")), shlex.split(_val(self.base.argv, "--extra-d"))
        for flag in ("--rank-moe-ratio", "--rank-moe-resident-fraction"):
            self.assertNotIn(flag, d_b)
            self.assertIn(flag, d_base)
        for flag in ("--rank-role", "--rank-tp-ratio", "--rank-user-reserve-mib"):
            self.assertEqual(_values(d_b, flag), _values(d_base, flag))

    def test_no_flip_arming_flag_or_env_survives_in_the_profile(self):
        self.assertEqual(F.flip_arming_violations(self.li.argv, [self.li.env]), [])
        # the guard is not vacuous: the base profile (a flip-form D-only) carries them
        self.assertTrue(F.flip_arming_violations(self.base.argv, [self.base.env]))
        for k in F.FLIP_ARMING_ENV:
            self.assertNotIn(k, self.li.env)

    def test_required_paths_have_no_wake_reference_logs(self):
        text = (PROFILES / "nf-nvfp4-b.env").read_text()
        self.assertNotIn("boot_weg2_fnFL2x162", text.split("PROFILE_REQUIRED_PATHS=(")[1].split(")")[0])

    def test_instruments_off_and_on_still_have_no_flip_env(self):
        li1 = O.profile_launch_input(PROFILE, instruments="1", asset_dirs=())
        for k in F.FLIP_ARMING_ENV:
            self.assertNotIn(k, li1.env)


class TestGates(unittest.TestCase):
    def _apply(self, argv, env=None, **ns_over):
        full = list(argv)
        ns = _ns(full)
        for k, v in ns_over.items():
            setattr(ns, k, v)
        return ns, F.apply_formhp(ns, full, env if env is not None else {})

    def _profile_argv(self):
        return list(_li().argv)

    def test_profile_argv_is_accepted_and_arms_the_single_group_mode(self):
        argv = self._profile_argv()
        argv = [a for a in argv if a != "--d-only"]       # --formhp implies it
        ns, line = self._apply(argv)
        self.assertTrue(ns.d_only)
        self.assertIn("FORMHP-LAUNCH", line)
        env = F.parse_env_spec(ns.env_d)
        for k, v in F.formhp_env(F.FormHpOptions()).items():
            self.assertEqual(env[k], v)
        self.assertEqual(env["FLLIPER_MOE_SCRATCH_SLOTS"], "66,48,48")        # the carried env is kept, ours appended

    def test_without_the_flag_nothing_changes(self):
        ns = _ns(["--d-bs", "1"])
        before = dict(vars(ns))
        self.assertIsNone(F.apply_formhp(ns, ["--d-bs", "1"], {"FLLIPER_PDFLIP_HALF_FLIP_S": "4.5"}))
        self.assertEqual(vars(ns), before)

    def test_flip_and_front_flags_are_refused_by_name(self):
        base = [a for a in self._profile_argv()]
        for flag, val in (("--x-ceiling-tokens", "12288"), ("--tp-prefill-max-tokens", "4096"), ("--x-mode", "fixed"),
                          ("--wake-credit-reference-logs", "a.log"), ("--x-curves", "c.json")):
            with self.assertRaisesRegex(F.FormHpRefused, "flag " + flag):
                self._apply(base + [flag, val])
        with self.assertRaisesRegex(F.FormHpRefused, "flag --x-mode"):
            self._apply(base + ["--x-mode=fixed"])

    def test_scheduler_soll_and_front_env_is_refused_in_env_d_and_process_env(self):
        base = [a for a in self._profile_argv()]
        i = base.index("--env-d")
        for name in ("FLLIPER_PDFLIP_HALF_X_FRAC", "FLLIPER_PDFLIP_HALF_FLIP_S", "FLLIPER_PDFLIP_CTL_KICK_ARRIVAL",
                     "FLLIPER_PDFLIP_DC_OFF_PATH", "FLLIPER_PDFLIP_P_QUEUE_AHEAD"):
            argv = list(base)
            argv[i + 1] = argv[i + 1] + f";{name}=1"
            with self.assertRaisesRegex(F.FormHpRefused, "env " + name):
                self._apply(argv)
            with self.assertRaisesRegex(F.FormHpRefused, "env " + name):
                self._apply(base, env={name: "1"})
        # the old spelling is the same knob
        with self.assertRaisesRegex(F.FormHpRefused, "SGLANG_PDFLIP_HALF_FLIP_S"):
            self._apply(base, env={"SGLANG_PDFLIP_HALF_FLIP_S": "2"})

    def test_dual_layout_and_contradicting_env_are_refused(self):
        base = self._profile_argv()
        with self.assertRaisesRegex(F.FormHpRefused, "flag --dual-layout"):
            self._apply(base + ["--dual-layout"])
        argv = list(base)
        i = argv.index("--env-d")
        argv[i + 1] += ";FLLIPER_FORMHP_DENSE_QUANT=fp8"   # formhp-densebf16-1030: the profile's flag says bf16 now
        with self.assertRaisesRegex(F.FormHpRefused, "contradicts"):
            self._apply(argv)

    def test_drafter_switch_without_matching_extra_d_is_refused(self):
        base = self._profile_argv()
        i = base.index("--formhp-drafter")
        argv = list(base)
        argv[i + 1] = "mtp"
        with self.assertRaisesRegex(F.FormHpRefused, "needs --speculative-algorithm NEXTN"):
            self._apply(argv)

    def test_dense_head_mixture_is_accepted_in_the_launcher_too(self):
        # formhp-int8g32-1030: head and dense decoupled -- fp8 dense with the profile's bf16 head launches (measured apart;
        # formhp-densebf16-1030: the profile's default pair is bf16/bf16 now)
        argv = self._profile_argv()
        j = argv.index("--formhp-dense-quant")
        argv[j + 1] = "fp8"                   # head stays bf16
        self._apply(argv)
        argv[j + 1] = "int8g32"
        self._apply(argv)

    def test_dflash2_makes_the_launcher_spec_form_dflash_via_the_form_axis(self):
        # the launcher's NEXTN family (num-steps/topk/replay words, form draft=mtp) must not precede the DFlash2 words
        argv = [a for a in self._profile_argv() if a != "--d-only"]
        ns, _ = self._apply(argv)
        self.assertEqual(ns.form_draft, "dflash")
        self.assertEqual(ns.dflash_draft_path, F._flag_value(shlex.split(argv[argv.index("--extra-d") + 1]), "--speculative-draft-model-path"))      # the profile's own folder
        self.assertEqual(ns.dflash_block, 8)

    def test_mtp_drafter_keeps_the_nextn_family_and_refuses_a_dflash_form_statement(self):
        argv = [a for a in _li(NF_FORMB_DRAFTER="mtp").argv if a != "--d-only"]
        ns, _ = self._apply(argv)
        self.assertIsNone(getattr(ns, "form_draft", None))
        with self.assertRaises(F.FormHpRefused):
            self._apply(argv, form_draft="dflash")

    def test_dflash2_refuses_a_stated_mtp_form(self):
        argv = [a for a in self._profile_argv() if a != "--d-only"]
        with self.assertRaises(F.FormHpRefused):
            self._apply(argv, form_draft="mtp")

    def test_no_kld_record_is_needed_to_boot(self):
        # The KLD check is reported, never a refusal -- fp8 dense is accepted with no record anywhere
        # (formhp-densebf16-1030: fp8 is the measurement switch now, the profile's default pair is bf16/bf16)
        ns, line = self._apply(self._profile_argv())
        self.assertIn("dense_quant=bf16 head_quant=bf16", line)
        argv = self._profile_argv()
        for flag in ("--formhp-dense-quant", "--formhp-head-quant"):
            argv[argv.index(flag) + 1] = "fp8"
        ns, line = self._apply(argv)
        self.assertIn("dense_quant=fp8 head_quant=fp8", line)
        self.assertIn("kld_report=on", line)

    def test_inventory(self):
        self.assertIn("host rank0 32607", F.check_inventory(REF))
        for cards, msg in (([_Card(32607), _Card(20480)], "2 card"),
                           ([_Card(32607)] + [_Card(20480)] * 3, "4 card"),
                           ([_Card(20480)] * 3, "no unique largest"),
                           ([_Card(20480), _Card(32607), _Card(20480)], "no unique largest"),
                           ([_Card(32607), _Card(32607), _Card(20480)], "no unique largest"),
                           ([], "0 card")):
            with self.assertRaisesRegex(F.FormHpRefused, msg):
                F.check_inventory(cards)

    def test_kv_token_cut_is_refused(self):
        F.check_form("qsa_forma", "off")
        F.check_form(None, None)
        with self.assertRaisesRegex(F.FormHpRefused, "d-kv-token-cut"):
            F.check_form("qsa_forma_dcp", "owned")
        with self.assertRaisesRegex(F.FormHpRefused, "kv=qsa_forma_dcp"):
            F.check_form("qsa_forma_dcp", "off")
        with self.assertRaisesRegex(F.FormHpRefused, "'owned'"):
            F.check_form(None, "owned")


class TestPlannerStub(unittest.TestCase):
    def test_hook_names_the_wp1_gap(self):
        h = F.planner_hook(find_module=lambda m: False)
        self.assertEqual(h.status, "gap")
        self.assertEqual(h.missing, ("flliper.srt.formhp_plan.solve_form_hp",))
        self.assertIn("solve_form_hp", h.line())
        self.assertIn("wip/formhp-a-1025", h.line())
        self.assertTrue(h.line().startswith("FORMHP-PLANNER-GAP"))

    def test_hook_when_wp1_is_merged_says_the_launcher_calls_it(self):
        h = F.planner_hook(find_module=lambda m: True)
        self.assertEqual(h.status, "present")
        self.assertIn("calls solve_form_hp through formhp_construct.solve_boot_plan", h.line())

    def test_runtime_gaps_listing(self):
        n = len(F.RUNTIME_MODULES)
        self.assertGreaterEqual(n, 5)  # WP1/2/3/11 + the WP11b construction modules
        self.assertEqual(len(F.runtime_gaps(lambda m: False)), n)
        self.assertEqual(F.runtime_gaps(lambda m: True), [])
        self.assertEqual(len(F.runtime_gaps(lambda m: m.endswith("formhp_plan"))), n - 1)
        self.assertTrue(any("flliper.srt.formhp_construct" in g for g in F.runtime_gaps(lambda m: False)))

    def test_preflight_dry_run_prints_and_goes_on_real_boot_is_refused(self):
        lines = []
        F.preflight(REF, True, lines.append, find_module=lambda m: False)
        self.assertTrue(any(l.startswith("FORMHP-INVENTORY") for l in lines))
        self.assertTrue(any(l.startswith("FORMHP-PLANNER-GAP") for l in lines))
        self.assertTrue(any("FORMHP-RUNTIME-GAP (dry run" in l for l in lines))
        with self.assertRaisesRegex(F.FormHpRefused, "runtime modules missing.*WP1.*WP11"):
            F.preflight(REF, False, lines.append, find_module=lambda m: False)
        # all modules there: a real boot passes the preflight
        lines.clear()
        F.preflight(REF, False, lines.append, find_module=lambda m: True)
        self.assertFalse(any("GAP" in l and "PLANNER-GAP" not in l for l in lines))

    def test_preflight_refuses_a_wrong_inventory_before_anything_else(self):
        with self.assertRaisesRegex(F.FormHpRefused, "2 card"):
            F.preflight([_Card(32607), _Card(20480)], True, lambda s: None, find_module=lambda m: True)


class TestLauncherWiring(unittest.TestCase):
    def test_parser_flags_and_defaults(self):
        ns = _ns([])
        self.assertIs(ns.formhp, False)
        # formhp-densebf16-1030: the dense default is the checkpoint's bf16
        self.assertEqual((ns.formhp_drafter, ns.formhp_dense_quant, ns.formhp_kld_report), ("dflash2", "bf16", "on"))
        self.assertIsNone(ns.formhp_head_quant)
        ns = _ns(["--formhp", "--formhp-drafter", "mtp", "--formhp-dense-quant", "bf16", "--formhp-head-quant", "bf16"])
        self.assertTrue(ns.formhp)
        o = F.options_from_namespace(ns)
        self.assertEqual((o.drafter, o.dense_quant, o.head_quant), ("mtp", "bf16", "bf16"))
        # head follows dense when not named
        o = F.options_from_namespace(_ns(["--formhp-dense-quant", "bf16"]))
        self.assertEqual(o.head_quant, "bf16")

    def test_main_refuses_a_flip_flag_before_anything_else(self):
        argv = ["--tree", "/t", "--tag", "x", "--formhp", "--x-ceiling-tokens", "4096",
                "--extra-d", shlex.join(F.drafter_words(F.FormHpOptions()))]
        with mock.patch.object(launcher, "set_card_selection"):
            with self.assertRaisesRegex(launcher.PdFlipLaunchRefused, "FORMHP-REFUSED.*flag --x-ceiling-tokens"):
                launcher.main(argv)

    def test_main_hooks_are_present_once_each(self):
        src = pathlib.Path(launcher.__file__).read_text()
        self.assertEqual(src.count("_fhp.apply_formhp("), 1)
        self.assertEqual(src.count("_fhp.check_form("), 1)
        self.assertEqual(src.count("_fhp.preflight("), 1)
        # every hook sits behind the flag: exactly three statement guards (apply_formhp / check_form / preflight) ...
        guard = 'if getattr(ns, "formhp", False)'
        tern = 'True if getattr(ns, "formhp", False) else None'
        stmt_guards = sum(1 for ln in src.splitlines() if ln.lstrip().startswith(guard))
        self.assertEqual(stmt_guards, 3)
        # ... plus exactly three ternary sites since formhp-kvint8-1104 (f73cc88db, 05.11.: the L3 kv-cell resolve /
        # model-config calls pass formhp=True/None; lines 28244, 28256, 28456 of the launcher). The total is a static
        # source count (no runtime variance): 3 before f73cc88db, 6 since. Exact, not >=: a new flag read must be named here.
        self.assertEqual(src.count(tern), 3)
        self.assertEqual(src.count(guard), stmt_guards + src.count(tern))  # no other form of the guard exists
        self.assertEqual(src.count(guard), 6)

    def test_default_launch_never_imports_the_module_path(self):
        # ns without --formhp: apply is a no-op, even with the flip env set
        ns = _ns([])
        self.assertIsNone(F.apply_formhp(ns, [], {"FLLIPER_PDFLIP_HALF_X_FRAC": "0.5"}))
        self.assertFalse(ns.d_only)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))


class TestPlanInThePreflight(unittest.TestCase):
    """WP11b: the launcher calls the planner (it used to only say it was importable)."""

    @staticmethod
    def slots(lines):
        """([expert slots a layer of the host card and the two others], experts a layer keeps in host RAM) of a plan's lines."""
        text = "\n".join(lines)
        return [int(n) for _r, n in sorted(re.findall(r"rank([0-9]) \[[a-z +]*\] budget .*? -> ([0-9]+) slots", text))], int(re.search(r"COLD ([0-9]+) slots", text)[1])

    def test_preflight_with_options_prints_the_plan_lines_for_the_reference_inventory(self):
        lines = []
        F.preflight(REF, True, lines.append, find_module=lambda m: True, opts=F.FormHpOptions(vision="resident"))
        plan = [l for l in lines if l.startswith("FORMHP-PLAN")]
        # The three ways to have images are held against each other, not against numbers: what a start books moves with every measurement.
        # resident: the tower and its largest image's encode are booked on the host card, whose expert rows pay for them
        self.assertTrue(any("vision tower BUILT on the HOST" in l for l in plan))
        self.assertTrue(any("rank0 [host +vision] budget" in l for l in plan), plan)
        # --pdflip-vision off: text-only, no vision post anywhere (formhp-resident-1026)
        off = []
        F.preflight(REF, True, off.append, find_module=lambda m: True, opts=F.FormHpOptions(vision="off"))
        self.assertTrue(any("vision tower NOT BUILT" in l for l in off))
        # formhp-vision-lease-1026: the default (the lease) plans the host like text-only, with its own note
        lease = []
        F.preflight(REF, True, lease.append, find_module=lambda m: True, opts=F.FormHpOptions())
        self.assertTrue(any("vision tower LEASED on the HOST" in l for l in lease), lease)
        self.assertFalse(any("NOT BUILT" in l for l in lease))
        (built, built_cold), (text, text_cold), (lent, lent_cold) = (self.slots(ls) for ls in (plan, off, lease))
        self.assertEqual((lent, lent_cold), (text, text_cold), lease)
        self.assertLess(built[0], text[0])
        self.assertEqual(built[1:], text[1:])                               # the partner cards have nothing to do with it
        self.assertEqual(built_cold - text_cold, text[0] - built[0])         # what the host card gives up lies in host RAM
        self.assertTrue(all(sum(n) + cold == 512 and min(n) > 0 for n, cold in ((built, built_cold), (text, text_cold))))
        self.assertTrue(any("heat" in l and "uniform" in l for l in plan))  # no prior given: the section 4.2 fallback
        # formhp-pinsv3-1102 (review 12b): forbid any line containing GAP other than the named PLANNER-GAP rule; the planner's own
        # source tag FLLIPER_FORMHP_PEER_POST_GAP is STRIPPED from the line before the check (it names a measurement budget inside the
        # parenthesis, not a gap naming) -- the whole FORMHP-PLAN post line stays under the rule. find_module=True: no gap may be named at all.
        self.assertFalse(any("GAP" in l.replace("FLLIPER_FORMHP_PEER_POST_GAP", "") and "PLANNER-GAP" not in l
                             for l in lines), lines[:3])

    def test_preflight_without_options_does_not_solve(self):
        lines = []
        F.preflight(REF, True, lines.append, find_module=lambda m: True)
        self.assertFalse(any(l.startswith("FORMHP-PLAN ") for l in lines))

    def test_an_unsolvable_plan_is_a_named_launch_refusal(self):
        cards = [_Card(32607), _Card(1024), _Card(1024)]
        with self.assertRaisesRegex(F.FormHpRefused, "plan cannot be solved.*FormHP"):
            F.preflight(cards, True, lambda s: None, find_module=lambda m: True, opts=F.FormHpOptions())

    def test_a_missing_heat_prior_file_is_a_named_launch_refusal(self):
        with self.assertRaises(F.FormHpRefused) as cm:
            F.preflight(REF, True, lambda s: None, find_module=lambda m: True,
                        opts=F.FormHpOptions(heat_prior="/nonexistent/heat.json"))
        self.assertIn("/nonexistent/heat.json", str(cm.exception))
