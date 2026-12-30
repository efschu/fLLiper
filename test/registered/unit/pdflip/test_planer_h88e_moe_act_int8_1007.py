"""H88-E (plan PLAN-H88-W4A8-1007 D3, row H88-E): the switch ``--moe-act-int8 {on,off}`` / ``FLLIPER_MOE_ACT_INT8``, the profile
``docker/profiles/nf-int4-w4a8.env``, the catalog entries + edges, and the planner pass-through.  GPU-free, Docker-free.

* ``TestRegistration``   env ``FLLIPER_MOE_ACT_INT8`` = EnvBool default False; ServerArgs field ``moe_act_int8`` (choices on/off, default
                         off) parsed by the real argument parser; both visible in the catalog harvest.
* ``TestSwitchReader``   ``layers/quantization/moe_act_int8``: flag OR env switches it on; nothing else does.
* ``TestDispatch``       the compressed-tensors WNA16 MoE scheme dispatch: switch on + no W4A8 scheme in this tree = the named
                         RuntimeError ``MOE-ACT-INT8 requested but no W4A8 MoE scheme in this tree``; switch off = the W4A16 scheme as
                         before (default path unchanged).
* ``TestProfile``        ``nf-int4-w4a8.env`` = ``nf-int4-h6-abl.env`` + the switch in both groups and the launcher env, nothing else.
* ``TestCatalog``        two CURATED entries (text from the sources, benefit/cost 'unverified'), three edges with anchors on the NF line.
* ``TestPlannerPassThrough``  ``propose()`` keeps the switch as a profile scalar with its origin; the release profile gets no record.
* ``TestDryRun``         the launcher dry run of the abl profile = the NF golden (diff 0 is ``test_planer_reference_n3_1006``); the dry run
                         of ``nf-int4-w4a8.env`` differs from it ONLY by lines that carry the switch, and the plan dump shows it in the
                         P and D group environment.
"""

from __future__ import annotations

import collections
import importlib.util
import json
import os
import pathlib
import re
import sys
import tempfile
import unittest

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
#: An image names the folders of its own files. The launcher reads these names once, as it is imported, and prints them in the plan: the stored plans are of a machine that names none.
for _folder in ("EVIDENCE_DIR", "GPU_ARB", "STORE_ROOT", "DEVTOOLS_DIR", "VENV"):
    for _product in ("FLLIPER_PDFLIP_", "SGLANG_WEG2_"):
        os.environ.pop(_product + _folder, None)
os.environ.pop("HICACHE_STORAGE_DIR", None)

try:
    from flliper.srt.pdflip import launcher
    from flliper.srt.pdflip import model_profile as MP
    from flliper.srt.pdflip import propose as P
    from flliper.srt.pdflip import propose_oracle as O
    from flliper.srt.pdflip import propose_rules as R
except Exception as exc:  # pragma: no cover - no pdflip launcher in this build
    pytest.skip(f"pdflip launcher unavailable: {exc}", allow_module_level=True)

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = str(pathlib.Path(launcher.__file__).resolve().parents[4])
SRT = os.path.join(TREE, "python", "flliper", "srt")
PDFLIP = os.path.join(SRT, "pdflip")
FIX = os.path.join(HERE, "fixtures", "planer_1006")
PROFILES = os.path.join(FIX, "profiles")
CKPT = os.path.join(FIX, "checkpoints")
GOLDEN = os.path.join(FIX, "golden")
REPLAY_REF = os.path.join(HERE, "fixtures", "xchg_launch_replay_0911", "nvml_devices_1378.json")
W4A8_PROFILE = os.path.join(TREE, "docker", "profiles", "nf-int4-w4a8.env")
ABL_PROFILE = os.path.join(PROFILES, "nf-int4-h6-abl.env")
MSG = "MOE-ACT-INT8 requested but no W4A8 MoE scheme in this tree"
_NF = ("Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp", "Qwen3.8-Flash-Next-MTP-INT4-g32-albucino-abl-wxp")
_LINE = O.launcher_line()
MEASURED_RATES = {"RTX 5090": 203.42, "RTX 3080 20GB": 50.97}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PC = _load("t_h88e_profile_catalog", os.path.join(PDFLIP, "profile_catalog.py"))
CU = _load("t_h88e_profile_catalog_curated", os.path.join(PDFLIP, "profile_catalog_curated.py"))


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


class _SwitchEnv(unittest.TestCase):
    """Start every test with the switch unset and put the process environment back."""

    def setUp(self):
        self._before = os.environ.pop("FLLIPER_MOE_ACT_INT8", None)

    def tearDown(self):
        os.environ.pop("FLLIPER_MOE_ACT_INT8", None)
        if self._before is not None:
            os.environ["FLLIPER_MOE_ACT_INT8"] = self._before


class TestRegistration(_SwitchEnv):
    def test_env_is_a_bool_default_false(self):
        from flliper.srt.environ import EnvBool, envs

        self.assertIsInstance(type(envs).__dict__["FLLIPER_MOE_ACT_INT8"], EnvBool)
        self.assertIs(envs.FLLIPER_MOE_ACT_INT8.get(), False)
        os.environ["FLLIPER_MOE_ACT_INT8"] = "1"
        self.assertIs(envs.FLLIPER_MOE_ACT_INT8.get(), True)
        os.environ["FLLIPER_MOE_ACT_INT8"] = "0"
        self.assertIs(envs.FLLIPER_MOE_ACT_INT8.get(), False)

    def test_flag_is_on_off_default_off_in_the_real_parser(self):
        import argparse

        from flliper.srt.server_args import ServerArgs

        ap = argparse.ArgumentParser()
        ServerArgs.add_cli_args(ap)
        base = ["--model-path", "x"]
        self.assertEqual(ap.parse_known_args(base)[0].moe_act_int8, "off")
        self.assertEqual(ap.parse_known_args(base + ["--moe-act-int8", "on"])[0].moe_act_int8, "on")
        self.assertEqual(ap.parse_known_args(base + ["--moe-act-int8", "off"])[0].moe_act_int8, "off")
        with self.assertRaises(SystemExit):
            ap.parse_args(base + ["--moe-act-int8", "maybe"])

    def test_the_catalog_harvest_sees_both(self):
        server = PC.server_args_flags(os.path.join(SRT, "server_args.py"))
        envs = PC.environ_fields(os.path.join(SRT, "environ.py"))
        self.assertEqual(server["--moe-act-int8"]["choices"], ["on", "off"])
        self.assertEqual(server["--moe-act-int8"]["default"], "off")
        self.assertIn("W4A8", server["--moe-act-int8"]["help"])
        self.assertIn("FLLIPER_MOE_ACT_INT8", envs)
        self.assertIn("W4A8", envs["FLLIPER_MOE_ACT_INT8"]["comment"])

    def test_the_launcher_has_no_flag_of_its_own_and_is_not_edited(self):
        """The switch reaches both groups through the existing --env-p/--env-d and --extra-p/--extra-d; the launcher's
        argument parser neither names it nor needs to (R1: no launcher change for a pass-through)."""
        self.assertNotIn("--moe-act-int8", PC.launcher_flags(os.path.join(PDFLIP, "launcher.py")))


class TestSwitchReader(_SwitchEnv):
    def setUp(self):
        super().setUp()
        from flliper.srt.layers.quantization import moe_act_int8 as M

        self.M = M

    def test_default_is_off(self):
        self.assertFalse(self.M.moe_act_int8_requested())

    def test_env_switches_it_on(self):
        os.environ["FLLIPER_MOE_ACT_INT8"] = "1"
        self.assertTrue(self.M.moe_act_int8_requested())

    def test_flag_switches_it_on(self):
        class SA:
            moe_act_int8 = "on"

        class SAoff:
            moe_act_int8 = "off"

        self.assertTrue(self.M.moe_act_int8_requested(SA()))
        self.assertFalse(self.M.moe_act_int8_requested(SAoff()))
        self.assertFalse(self.M.moe_act_int8_requested(object()))          # a server-args object without the field: off

    def test_either_one_is_enough(self):
        class SAoff:
            moe_act_int8 = "off"

        os.environ["FLLIPER_MOE_ACT_INT8"] = "1"
        self.assertTrue(self.M.moe_act_int8_requested(SAoff()))

    def test_this_tree_has_the_w4a8_scheme_since_h88b(self):
        self.assertTrue(self.M.HAS_W4A8_MOE_SCHEME)
        os.environ["FLLIPER_MOE_ACT_INT8"] = "1"
        self.M.require_w4a8_moe_scheme()                                   # on + scheme in the tree: returns

    def test_a_tree_without_the_scheme_names_itself(self):
        # H88-B set HAS_W4A8_MOE_SCHEME = True; the guard itself is still what a tree WITHOUT the scheme hits
        self.assertEqual(self.M.NO_SCHEME_MESSAGE, MSG)
        old = self.M.HAS_W4A8_MOE_SCHEME
        self.M.HAS_W4A8_MOE_SCHEME = False
        try:
            self.M.require_w4a8_moe_scheme()                               # off: returns
            os.environ["FLLIPER_MOE_ACT_INT8"] = "1"
            with self.assertRaises(RuntimeError) as cm:
                self.M.require_w4a8_moe_scheme()
            self.assertEqual(str(cm.exception), MSG)
        finally:
            self.M.HAS_W4A8_MOE_SCHEME = old

    def test_a_tree_with_the_scheme_passes(self):
        os.environ["FLLIPER_MOE_ACT_INT8"] = "1"
        old = self.M.HAS_W4A8_MOE_SCHEME
        self.M.HAS_W4A8_MOE_SCHEME = True
        try:
            self.M.require_w4a8_moe_scheme()
        finally:
            self.M.HAS_W4A8_MOE_SCHEME = old


class TestDispatch(_SwitchEnv):
    """``CompressedTensorsConfig.get_moe_scheme`` for an int4 group-quantised expert layer (the WNA16 branch)."""

    def setUp(self):
        super().setUp()
        import types

        from flliper.srt.layers.quantization.compressed_tensors import compressed_tensors as CT

        self.CT = CT
        self.sentinel = object()
        self._patched = []

        def patch(obj, name, value):
            self._patched.append((obj, name, getattr(obj, name)))
            setattr(obj, name, value)

        patch(CT, "_is_npu", False)
        patch(CT, "_is_hip", False)
        patch(CT, "get_moe_runner_backend", lambda: types.SimpleNamespace(is_triton=lambda: False, is_flashinfer_trtllm=lambda: False))
        patch(CT, "CompressedTensorsWNA16MoE", lambda cfg, weight_quant=None: self.sentinel)
        wq = types.SimpleNamespace(strategy="group", dynamic=False, num_bits=4, type="int", symmetric=True, group_size=128)
        cfg = object.__new__(CT.CompressedTensorsConfig)
        cfg._add_fused_moe_to_target_scheme_map = lambda: None
        cfg.get_scheme_dict = lambda layer, name: {"weights": wq, "input_activations": None}
        self.cfg = cfg

    def tearDown(self):
        for obj, name, old in reversed(self._patched):
            setattr(obj, name, old)
        super().tearDown()

    def test_switch_off_is_the_w4a16_scheme_as_before(self):
        self.assertIs(self.cfg.get_moe_scheme(object(), "model.layers.0.mlp.experts"), self.sentinel)

    def test_switch_on_without_a_w4a8_scheme_stops_with_the_named_error(self):
        # since H88-B the tree has the scheme (HAS_W4A8_MOE_SCHEME = True); the dispatch still stops
        # with the named error in a tree that has none, so the flag is patched back here
        from flliper.srt.layers.quantization import moe_act_int8 as M

        os.environ["FLLIPER_MOE_ACT_INT8"] = "1"
        old = M.HAS_W4A8_MOE_SCHEME
        M.HAS_W4A8_MOE_SCHEME = False
        try:
            with self.assertRaises(RuntimeError) as cm:
                self.cfg.get_moe_scheme(object(), "model.layers.0.mlp.experts")
        finally:
            M.HAS_W4A8_MOE_SCHEME = old
        self.assertEqual(str(cm.exception), MSG)

    def test_the_flag_form_stops_the_same_way(self):
        import types

        from flliper.srt.layers.quantization import moe_act_int8 as M

        real = M.moe_act_int8_requested
        old = M.HAS_W4A8_MOE_SCHEME
        M.HAS_W4A8_MOE_SCHEME = False
        M.moe_act_int8_requested = lambda server_args=None: real(types.SimpleNamespace(moe_act_int8="on"))
        try:
            with self.assertRaises(RuntimeError) as cm:
                self.cfg.get_moe_scheme(object(), "model.layers.0.mlp.experts")
        finally:
            M.moe_act_int8_requested = real
            M.HAS_W4A8_MOE_SCHEME = old
        self.assertEqual(str(cm.exception), MSG)

    def test_switch_on_with_the_scheme_on_a_non_cuda_box_stays_w4a16(self):
        # H88-B: _is_cuda is False on this box, so the W4A8 branch is not taken (the CUDA case is
        # test_ct_wna16a8_moe_h88b_1007.TestDispatch)
        os.environ["FLLIPER_MOE_ACT_INT8"] = "1"
        self.assertIs(self.cfg.get_moe_scheme(object(), "model.layers.0.mlp.experts"), self.sentinel)


class TestProfile(unittest.TestCase):
    #: the profile still has the names of before the product was renamed; the snapshot has today's
    NAMES = (("HTSGLANG_TAG", "FLLIPER_BOOT_TAG"), ("HTSGLANG_", "FLLIPER_"), ("${FLLIPER_MODELS_DIR:-/models}", "/models"), ("/var/lib/htsglang/", "/var/lib/flliper/"))

    def _code(self, path):
        """The lines a shell runs: no comments, no empty lines, today's names."""
        out = []
        for ln in _read(path).split("\n"):
            for old, new in self.NAMES:
                ln = ln.replace(old, new)
            ln = re.sub(r"\s+#.*$", "", ln).rstrip()
            if ln and not ln.lstrip().startswith("#"):
                out.append(ln)
        return out

    def test_the_profile_is_abl_plus_the_switch_and_nothing_else(self):
        abl, new = self._code(ABL_PROFILE), self._code(W4A8_PROFILE)
        removed, added = collections.Counter(abl) - collections.Counter(new), collections.Counter(new) - collections.Counter(abl)
        # removed: exactly the NAME and STATUS lines (replaced); everything else abl does is done, line for line
        self.assertEqual(sorted(x.split("=")[0] for x in removed.elements()), ["PROFILE_NAME", "PROFILE_STATUS"])
        switch = ["export FLLIPER_MOE_ACT_INT8=1", 'NF_ENV_P="$NF_ENV_P;FLLIPER_MOE_ACT_INT8=1"', 'NF_ENV_D="$NF_ENV_D;FLLIPER_MOE_ACT_INT8=1"']
        # added: the switch, and the one pot of all models on the disk, which every profile has and the snapshot is from before
        self.assertEqual(sorted(added.elements()), sorted(["PROFILE_NAME=nf-int4-w4a8", "PROFILE_STATUS=experimentell", "  _form FLLIPER_L3_POT_GB 280", *switch]))
        # and the groups get it: the lines stand in front of the last loop, which puts both environments into the arguments
        self.assertLess(max(new.index(x) for x in switch), len(new) - 1 - new[::-1].index('for _efi in "${!PROFILE_ARGS[@]}"; do'))
        # what is left is in the order of abl
        both = collections.Counter(abl) & collections.Counter(new)
        self.assertEqual([x for x in abl if x in both and "_efi" not in x and "--env-" not in x], [x for x in new if x in both and "_efi" not in x and "--env-" not in x])

    def test_the_profile_header_says_identity_and_census(self):
        head = "\n".join(x for x in _read(W4A8_PROFILE).split("\n")[:16] if x.startswith("#"))
        for needle in ("L3", "Census", "W4A8", "abl"):
            self.assertIn(needle, head)

    def test_launch_input_carries_the_switch_into_both_groups_and_the_launcher_env(self):
        a = O.profile_launch_input(ABL_PROFILE)
        b = O.profile_launch_input(W4A8_PROFILE)
        self.assertNotIn("FLLIPER_MOE_ACT_INT8", a.env)
        self.assertEqual(b.env.get("FLLIPER_MOE_ACT_INT8"), "1")
        la, lb = P.LaunchArgv(a.argv, a.env), P.LaunchArgv(b.argv, b.env)
        for g in ("p", "d"):
            self.assertIsNone(la.env_get(g, "FLLIPER_MOE_ACT_INT8"), g)
            self.assertEqual(lb.env_get(g, "FLLIPER_MOE_ACT_INT8"), "1", g)
            # nothing else of the group environment moved
            la.env_del(g, "FLLIPER_MOE_ACT_INT8")
            lb.env_del(g, "FLLIPER_MOE_ACT_INT8")
            self.assertEqual(la.gtext("env", g), lb.gtext("env", g), g)
        self.assertEqual(la.t, lb.t)                                                # the whole argv is byte-identical
        rest_a = {k: v for k, v in a.env.items()}
        rest_b = {k: v for k, v in b.env.items() if k != "FLLIPER_MOE_ACT_INT8"}
        self.assertNotIn("FLLIPER_L3_POT_GB", rest_a)                               # (the snapshot is from before all models shared one pot on the disk; the profile in the tree has it)
        self.assertEqual(rest_b.pop("FLLIPER_L3_POT_GB"), "280")
        self.assertEqual(rest_a, rest_b)
        self.assertEqual(b.vars.get("PROFILE_NAME"), "nf-int4-w4a8")
        self.assertEqual(b.vars.get("PROFILE_STATUS"), "experimentell")
        self.assertEqual(a.vars.get("PROFILE_NAME"), "nf-int4-abl")


class TestCatalog(unittest.TestCase):
    NAMES = ("--moe-act-int8", "FLLIPER_MOE_ACT_INT8")

    def test_the_two_curated_entries_are_sourced_and_the_benefit_is_unverified(self):
        for n in self.NAMES:
            c = CU.CURATED[n]
            self.assertTrue(c.get("satz_quelle"), n)
            self.assertEqual(c["depends"], [], n)                       # edges live only in the edge catalog (with evidence)
            self.assertIn("unverified", c["gain"], n)
            self.assertIn("unverified", c["cost"], n)
            self.assertIn(MSG, c["text"], n)
            self.assertIn("W4A8", c["text"], n)
        self.assertEqual(CU.CURATED["--moe-act-int8"]["kind"], "flag")
        self.assertEqual(CU.CURATED["FLLIPER_MOE_ACT_INT8"]["kind"], "env")

    def test_the_text_says_nothing_the_sources_do_not(self):
        """The sentence is built from the help= of server_args.py and the environ.py comment: every number-like claim of it
        (W4A8, W4A16, int8, the RuntimeError text) is in one of them."""
        server = PC.server_args_flags(os.path.join(SRT, "server_args.py"))["--moe-act-int8"]["help"]
        comment = PC.environ_fields(os.path.join(SRT, "environ.py"))["FLLIPER_MOE_ACT_INT8"]["comment"]
        for needle in ("W4A8", "W4A16", "int8", MSG, "FLLIPER_MOE_ACT_INT8"):
            self.assertIn(needle, server + " " + comment, needle)

    def test_the_edges(self):
        with open(os.path.join(PDFLIP, "kantenkatalog_1004.json"), encoding="utf-8") as fh:
            edges = {k["id"]: k for k in json.load(fh)["kanten"]}
        want = {"K140": ("--moe-act-int8", "--quantization", "requires"),
                "K141": ("FLLIPER_MOE_ACT_INT8", "--quantization", "requires")}
        for i, (von, nach, rel) in want.items():
            e = edges[i]
            self.assertEqual((e["von"], e["nach"], e["rel"]), (von, nach, rel), i)
            self.assertEqual(e["trees"], ["27b", "nf"], i)             # UNIFY U6 23.10.: the one tree carries it for both lines
            self.assertIsNone(e["value"])
        self.assertIn("compressed-tensors", edges["K140"]["satz"])
        self.assertIn("Dual", edges["K140"]["satz"])                    # 'Dual not affected' is in the words, with its plan source
        self.assertIn("not affected", edges["K140"]["satz"])
        # H88-F (08.10.): the L3-identity edge is proven now that H88-D is merged: K142 (K134 in the old NF chain) anchors at the line that
        # appends the field to the storage identity; open_edges.txt Nr. 17 (the question for that anchor) is gone
        k134 = edges["K142"]
        self.assertEqual((k134["von"], k134["nach"], k134["rel"]), ("--moe-act-int8", "--hicache-storage-backend", "scales_with"))
        self.assertEqual(k134["trees"], ["27b", "nf"])  # UNIFY U6 23.10.
        self.assertEqual(k134["evidence"]["file"], "python/flliper/srt/mem_cache/hicache_storage.py")
        # planer decision 1008: the rank part carries the scale encoding ("int8;s16" = moe_act_switch.IDENTITY_VALUE)
        self.assertEqual(k134["evidence"]["anchor"], 'identity_parts.append(f"moe_act={_moe_act_switch.IDENTITY_VALUE}")')
        self.assertIn("launcher.py:7709", k134["satz"])
        with open(os.path.join(PDFLIP, "open_edges.txt"), encoding="utf-8") as fh:
            offen = fh.read()
        self.assertNotRegex(offen, r"(?m)^17\. --moe-act-int8")

    def test_the_edge_anchors_resolve_in_this_tree(self):
        with open(os.path.join(PDFLIP, "kantenkatalog_1004.json"), encoding="utf-8") as fh:
            edges = [k for k in json.load(fh)["kanten"] if k["id"] in ("K140", "K141", "K142")]
        res = PC.resolve_edge_evidence_items(edges, TREE, "nf")
        for i, r in res.items():
            self.assertIn(r["status"], PC.ANCHOR_OK, (i, r))
        # UNIFY U6 23.10.: one tree carries both lines -- the edges name both trees and resolve on the 27B label too
        res27 = PC.resolve_edge_evidence_items(edges, TREE, "27b")
        self.assertTrue(all(r["status"] in PC.ANCHOR_OK for r in res27.values()), res27)

    def test_the_shipped_catalog_carries_entries_and_edges(self):
        path = os.path.join(TREE, "tools", "rig_dashboard", "rigdash", "profil_data", "catalog.json")
        with open(path, encoding="utf-8") as fh:
            cat = json.load(fh)
        for n in self.NAMES:
            e = cat["entries"][n]
            self.assertEqual(e["status"], "curated", n)
            self.assertEqual(e["trees"], ["27b", "nf"], n)  # UNIFY U6 23.10.: one tree, both labels
            self.assertTrue(e["satz_quelle"] if "satz_quelle" in e else True)
            self.assertIn("unverified", e["gain"])
        deps = {d["to"]: d for d in cat["entries"]["--moe-act-int8"]["depends"]}
        self.assertEqual(deps["--quantization"]["rel"], "requires")
        self.assertEqual(deps["--quantization"]["edge"], "K140")
        self.assertEqual((deps["--hicache-storage-backend"]["rel"], deps["--hicache-storage-backend"]["edge"]), ("scales_with", "K142"))
        self.assertEqual({d["to"]: d["edge"] for d in cat["entries"]["FLLIPER_MOE_ACT_INT8"]["depends"]}, {"--quantization": "K141"})
        self.assertTrue(all(d["belegt"] for n in self.NAMES for d in cat["entries"][n]["depends"]))
        self.assertEqual((cat["kanten"]["edges_total"], cat["kanten"]["kanten_belegt"]), (144, 144))  # H88 K140-K142 + NF-GGUF G5 K143-K144 (oldfam port 23.10.) on top of the RC5 tree's 139

    def test_no_text_says_the_tree_has_no_w4a8_scheme_yet(self):
        """H88-F fix round 1: since H88-B the tree HAS the scheme (HAS_W4A8_MOE_SCHEME = True), so the help=, the environ.py
        comment, the curated text and the shipped catalog must not tell the user the switch aborts the start for lack of one."""
        stale = ("no W4A8 MoE scheme yet", "not yet W4A8-MoE schema")
        from flliper.srt.layers.quantization import moe_act_int8 as M

        self.assertTrue(M.HAS_W4A8_MOE_SCHEME)
        server = PC.server_args_flags(os.path.join(SRT, "server_args.py"))["--moe-act-int8"]["help"]
        comment = PC.environ_fields(os.path.join(SRT, "environ.py"))["FLLIPER_MOE_ACT_INT8"]["comment"]
        texts = [server, comment] + [CU.CURATED[n]["text"] for n in self.NAMES]
        path = os.path.join(TREE, "tools", "rig_dashboard", "rigdash", "profil_data", "catalog.json")
        with open(path, encoding="utf-8") as fh:
            cat = json.load(fh)
        for n in self.NAMES:
            e = cat["entries"][n]
            texts += [str(e.get("text", "")), str(e.get("help", ""))]
        for t in texts:
            for needle in stale:
                self.assertNotIn(needle, t)
        for t in (server, CU.CURATED["--moe-act-int8"]["text"]):
            self.assertIn("CompressedTensorsWNA16A8MoE", t)


# ---------------------------------------------------------------------------
# the planner
# ---------------------------------------------------------------------------

_TMP = None
_MODEL = None


def setUpModule():
    global _TMP, _MODEL
    _TMP = tempfile.TemporaryDirectory(prefix="h88e-models-")
    os.environ["FLLIPER_CARD_LIBRARY"] = os.path.join(_TMP.name, "no-card-library.json")
    for name in _NF:
        O.materialize_checkpoint(os.path.join(CKPT, name), _TMP.name)
    mp = MP.estimate_or_state(os.path.join(_TMP.name, _NF[0]))
    assert mp["ok"], mp
    _MODEL = (mp["profile"], MP.estimate_draft(os.path.join(_TMP.name, _NF[1])))


def tearDownModule():
    os.environ.pop("FLLIPER_CARD_LIBRARY", None)
    if _TMP is not None:
        _TMP.cleanup()


def _propose(profile_path):
    from flliper.srt.planner.card_library import CardLibrary

    rows = O.read_replay(REPLAY_REF)
    model, draft = _MODEL
    return P.propose(rows, model, "flip", {}, basis=O.profile_launch_input(profile_path), draft=draft, rates=MEASURED_RATES,
                     library=CardLibrary())


class TestPlannerPassThrough(unittest.TestCase):
    def test_rules_parse_both_spellings(self):
        for v in ("1", "true", "yes", "y", "on", "ON", "'on'"):
            self.assertIs(R.parse_switch(v), True, v)
        for v in ("0", "false", "no", "n", "off"):
            self.assertIs(R.parse_switch(v), False, v)
        self.assertIsNone(R.parse_switch(None))
        self.assertIsNone(R.parse_switch("maybe"))
        self.assertEqual(R.MOE_ACT_INT8_ENV, "FLLIPER_MOE_ACT_INT8")
        self.assertEqual(R.MOE_ACT_INT8_FLAG, "--moe-act-int8")

    def test_the_w4a8_profile_keeps_the_switch_with_its_origin(self):
        v = _propose(W4A8_PROFILE)
        w = {x["key"]: x for x in v["values"]}
        for key in ("--env-p FLLIPER_MOE_ACT_INT8", "--env-d FLLIPER_MOE_ACT_INT8", "env FLLIPER_MOE_ACT_INT8"):
            self.assertIn(key, w, sorted(w))
            x = w[key]
            self.assertEqual((x["alt"], x["value"], x["changed"]), ("1", "1", False), key)
            self.assertEqual(x["state"], R.PROPOSED, key)
            self.assertTrue(x["source"].startswith("from the profile nf-int4-w4a8"), x)
            self.assertIn("unverified", x["reason"], key)
            self.assertEqual(x["policy"], "scalar", key)
        self.assertTrue(any("MOE-ACT-INT8" in h for h in v["notes"]), v["notes"])
        # a pass-through: the argv and the environment are the profile's, byte for byte
        li = O.profile_launch_input(W4A8_PROFILE)
        self.assertEqual(v["argv"], list(li.argv))
        self.assertEqual(v["env"], dict(li.env))
        self.assertTrue(v["vectors_ok"])
        self.assertEqual(v["blocker"], [])

    def test_the_release_profile_has_no_record_of_it(self):
        v = _propose(ABL_PROFILE)
        self.assertFalse([x for x in v["values"] if "MOE_ACT_INT8" in x["key"] or "moe-act-int8" in x["key"]])
        self.assertFalse([h for h in v["notes"] if "MOE-ACT-INT8" in h])

    def test_the_flag_in_the_group_extras_is_kept_too(self):
        b = O.profile_launch_input(ABL_PROFILE)
        la = P.LaunchArgv(b.argv, b.env)
        la.extra_set("p", "--moe-act-int8", "on")
        la.extra_set("d", "--moe-act-int8", "off")
        basis = {"argv": list(la.t), "env": dict(b.env), "vars": dict(b.vars), "name": "nf-int4-h6-abl.env"}
        from flliper.srt.planner.card_library import CardLibrary

        model, draft = _MODEL
        v = P.propose(O.read_replay(REPLAY_REF), model, "flip", {}, basis=basis, draft=draft, rates=MEASURED_RATES, library=CardLibrary())
        w = {x["key"]: x for x in v["values"]}
        self.assertEqual(w["--extra-p --moe-act-int8"]["value"], "on")
        self.assertEqual(w["--extra-d --moe-act-int8"]["value"], "off")
        self.assertTrue(any("MOE-ACT-INT8" in h for h in v["notes"]))        # one place says on

    def test_an_unreadable_value_is_named_not_guessed(self):
        b = O.profile_launch_input(ABL_PROFILE)
        la = P.LaunchArgv(b.argv, b.env)
        la.env["FLLIPER_MOE_ACT_INT8"] = "maybe"
        basis = {"argv": list(la.t), "env": dict(la.env), "vars": dict(b.vars), "name": "x.env"}
        from flliper.srt.planner.card_library import CardLibrary

        model, draft = _MODEL
        v = P.propose(O.read_replay(REPLAY_REF), model, "flip", {}, basis=basis, draft=draft, rates=MEASURED_RATES, library=CardLibrary())
        x = {w["key"]: w for w in v["values"]}["env FLLIPER_MOE_ACT_INT8"]
        self.assertEqual(x["value"], "maybe")
        self.assertIn("unreadable", x["reason"])
        self.assertFalse([h for h in v["notes"] if "MOE-ACT-INT8" in h])


class TestHwSimNote(unittest.TestCase):
    """``hw_sim`` (the hardware simulation grid) passes the switch as a profile scalar with its origin: a note, never a refusal."""

    @staticmethod
    def _model(path):
        from flliper.srt.pdflip import hw_sim

        li = O.profile_launch_input(path)
        m = hw_sim.MODELS["NF"]
        return hw_sim, hw_sim.SimModel(m.key, m.profile, m.weight_format, m.ckpt_mib, tuple(li.argv), dict(li.env), path + " (PROFILE_ARGS)", m.kv_heads)

    def test_the_w4a8_profile_gets_one_note_with_its_origin(self):
        hw_sim, m = self._model(W4A8_PROFILE)
        notes = hw_sim._moe_act_int8_notes(m)
        self.assertEqual(len(notes), 1, notes)
        self.assertIn("MOE-ACT-INT8", notes[0])
        self.assertIn("nf-int4-w4a8.env", notes[0])
        self.assertIn("--env-p FLLIPER_MOE_ACT_INT8=1", notes[0])
        self.assertIn("--env-d FLLIPER_MOE_ACT_INT8=1", notes[0])
        self.assertIn("unverified", notes[0])

    def test_the_release_profile_gets_none(self):
        hw_sim, m = self._model(ABL_PROFILE)
        self.assertEqual(hw_sim._moe_act_int8_notes(m), [])
        self.assertEqual(hw_sim._moe_act_int8_notes(hw_sim.MODELS["NF"]), [])        # the embedded release model: nothing


# ---------------------------------------------------------------------------
# the launcher dry run
# ---------------------------------------------------------------------------

def _snapshots():
    out = {}
    for n in sorted(os.listdir(CKPT)):
        if os.path.isfile(os.path.join(CKPT, n, "manifest.json")):
            out[O.read_snapshot_manifest(os.path.join(CKPT, n))["name"]] = os.path.join(CKPT, n)
    return out


def _on_any_disk(dump: str) -> str:
    """Which file system lies under the expert store is the machine's (overlay, zfs, ...). The plan's is that it is a disk, whose pages the host takes back: that word stays in the line."""
    return re.sub(r"(COLD-TIER post \S+ [\d.]+ GiB: store \S+ on fs=)(?:overlay|zfs|ext4|xfs|btrfs)(?= mount=)", r"\1<disk>", dump)


class TestDryRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not all(n in _snapshots() for n in _NF):
            raise unittest.SkipTest("NF header snapshots missing")
        cls.abl = O.run_profile(ABL_PROFILE, O.read_replay(REPLAY_REF), tree=TREE, snapshots=_snapshots())
        # without the pot of all models on the disk: the golden is that of the snapshot, which is from before it. Otherwise the launcher's lines on the store (L3-ROOT-CAP, store residue) differ as well
        li = O.profile_launch_input(W4A8_PROFILE)
        cls.pot = li.env.pop("FLLIPER_L3_POT_GB", None)
        cls.w4a8 = O.run_profile(W4A8_PROFILE, O.read_replay(REPLAY_REF), tree=TREE, snapshots=_snapshots(), launch_input=li)

    def test_the_pot_is_all_that_was_taken_out(self):
        self.assertEqual(self.pot, "280")

    def test_both_plan_without_a_refusal(self):
        for run in (self.abl, self.w4a8):
            self.assertIsNone(run.result.exc_type, "%s: %s" % (run.result.exc_type, run.result.exc_msg[:300]))
            self.assertEqual(run.result.rc, 0)
            self.assertEqual(run.result.forced, [])

    def test_the_release_form_is_the_golden(self):
        want = _on_any_disk(_read(O.golden_path(GOLDEN, "plan_nf_abl_n3.txt", _LINE)))
        d = O.diff_lines(want, _on_any_disk(self.abl.result.dump()))
        self.assertEqual(d, [], "\n".join(x[:200] for x in d[:8]))
        self.assertNotIn("FLLIPER_MOE_ACT_INT8", self.abl.result.dump())

    def test_the_switch_form_differs_from_the_golden_only_by_the_switch_and_what_follows_from_it(self):
        """H88-F (08.10.): with H88-B/C/D merged the switch has consequences in the dump, all named and nothing else:
        (1) the switch itself in PDFLIP-GROUP-ENV P/D (H88-E), (2) the L3 store directory/identity carries ``moe_act=int8;s16``
        (H88-D: dir suffix and the front's --store-dir), (3) the expert-store identity carries the layout (H88-C: H2c
        STORE-IDENTITY id + ' layout=marlin_w4a8') and (4) ONE new line 'H88C MOE-LAYOUT layout=marlin_w4a8 P=.. D=..'.
        Take those four out of the new lines and they ARE the golden lines."""
        want = _on_any_disk(_read(O.golden_path(GOLDEN, "plan_nf_abl_n3.txt", _LINE)))
        d = [x for x in O.diff_lines(want, _on_any_disk(self.w4a8.result.dump())) if x[:1] in "+-" and x[:3] not in ("+++", "---")]
        plus = [x[1:] for x in d if x[0] == "+"]
        minus = [x[1:] for x in d if x[0] == "-"]
        self.assertTrue(plus)
        layout_lines = [x for x in plus if "PDFLIP-LAUNCH H88C MOE-LAYOUT layout=marlin_w4a8 P=marlin_w4a8 D=marlin_w4a8" in x]
        self.assertEqual(len(layout_lines), 1, plus)
        rest = [x for x in plus if x not in layout_lines]
        self.assertEqual(len(rest), len(minus))
        for x in minus:
            self.assertNotIn("FLLIPER_MOE_ACT_INT8", x)
            self.assertNotIn("moe_act", x)
            self.assertNotIn("marlin_w4a8", x)
        # the L3 dir suffix: the golden's suffix (03a5fb6b55) is replaced by the identity hash that carries moe_act
        m_old = re.search(r"-abl-wxp-([0-9a-f]{10})\b", "\n".join(minus))
        m_new = re.search(r"-abl-wxp-([0-9a-f]{10})\b", "\n".join(rest))
        self.assertTrue(m_old and m_new)
        self.assertNotEqual(m_old.group(1), m_new.group(1))
        self.assertTrue(any('"moe_act": "int8;s16"' in x for x in rest))
        self.assertTrue(any("FLLIPER_MOE_ACT_INT8=1" in x for x in rest))
        norm = []
        for x in rest:
            x = x.replace(";FLLIPER_MOE_ACT_INT8=1", "").replace("FLLIPER_MOE_ACT_INT8=1;", "")
            x = x.replace(m_new.group(1), m_old.group(1)).replace(' "moe_act": "int8;s16",', "")
            x = re.sub(r"(STORE[-_]IDENTITY[=_ ](?:id=)?)[0-9a-f]{24}", r"\1<ID>", x).replace(" layout=marlin_w4a8", "")
            norm.append(x)
        want_minus = [re.sub(r"(STORE[-_]IDENTITY[=_ ](?:id=)?)[0-9a-f]{24}", r"\1<ID>", x) for x in minus]
        self.assertEqual(norm, want_minus)

    def test_the_plan_dump_shows_the_switch_in_both_group_environments(self):
        dump = self.w4a8.result.dump()
        groups = {}
        for line in dump.splitlines():
            m = re.search(r"PDFLIP-GROUP-ENV ([PD]): (\S+)", line)
            if m:
                groups[m.group(1)] = m.group(2).split(";")
        self.assertEqual(sorted(groups), ["D", "P"])
        for g in ("P", "D"):
            self.assertIn("FLLIPER_MOE_ACT_INT8=1", groups[g], g)


if __name__ == "__main__":
    unittest.main()
