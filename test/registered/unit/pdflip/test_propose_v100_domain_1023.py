"""V100 plan 1023 (plan-v100-zwei-treiber-1023.md section 12, decision 23.10.): ``propose`` knows the legacy driver domain.

* WITHOUT a V100 every proposal is BYTE-IDENTICAL to the reference head c1be34f429 (the planner head before the wiring, 97a397b8c7, plus exactly
  NF Fix A 648e0166b3): the golden ``fixtures/propose_v100_1023/no_v100_golden.json`` was written by THIS module run against that tree
  (``--write-golden``, see below); the only deviation from 97a397b8c7 is exactly NF Fix A 648e0166b3;
* WITH the legacy node's cards (hardware field ``legacy_cards``, i.e. the 580 NVML of docker/v100): node 0 = open-domain cards first, node 1 = the
  V100 after them (contiguous ranks for the two-node start), ``driver_domain``/``node`` per card, ``FLLIPER_LEGACY_NODE_UUIDS`` in the env, and
  the named blocker V100-LEGACY-NODE (prepared, not bootable); NVFP4/FP8 get FORMAT-SM70;
* a V100 reported by the host NVML, or one UUID in both sources, is refused by name.

No ratio or cut arithmetic is added to the planner (the launcher solves them).  Pure CPU; run on the remote desk.

RE-BASED 24.10. (NF Fix A 648e0166b3, P_ACTIVATION_MIB in card currency, nf.env P transient 5984/2952/2944 -> 7672/5360/5112): the golden was regenerated
with this module on c1be34f429 (``--write-golden``); the only values that moved are the NF resident fractions / P-cut capacities that follow the larger P transient.

REGENERATE the golden only from the reference head c1be34f429 (pre-wiring planner + exactly NF Fix A 648e0166b3; it pins that output)::

    CUDA_VISIBLE_DEVICES= PYTHONPATH=<tree at c1be34f429>/python python3 test/registered/unit/pdflip/test_propose_v100_domain_1023.py \\
        --write-golden test/registered/unit/pdflip/fixtures/propose_v100_1023/no_v100_golden.json
"""

import json
import os
import pathlib
import re
import sys
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import launcher  # noqa: E402
from flliper.srt.pdflip import model_profile as MP  # noqa: E402
from flliper.srt.pdflip import propose as P  # noqa: E402
from flliper.srt.pdflip import propose_oracle as O  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = str(pathlib.Path(launcher.__file__).resolve().parents[4])
FIX = os.path.join(HERE, "fixtures", "planer_1006")
PROFILES = os.path.join(FIX, "profiles")
CKPT = os.path.join(FIX, "checkpoints")
REPLAY_REF = os.path.join(HERE, "fixtures", "xchg_launch_replay_0911", "nvml_devices_1378.json")
GOLDEN = os.path.join(HERE, "fixtures", "propose_v100_1023", "no_v100_golden.json")
MEASURED_RATES = {"RTX 5090": 203.42, "RTX 3080 20GB": 50.97}
_NF = ("Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp", "Qwen3.8-Flash-Next-MTP-INT4-g32-albucino-abl-wxp")
_27B = ("Qwen3.8-27B-INT8-gdncov-vocabembed", "Qwen3.8-27B-DFlash2-W8-lued")
#: (case, model, inventory, form)
CASES = (("27b ref3 flip", "27b", "ref3", "flip"), ("nf ref3 flip", "nf", "ref3", "flip"), ("27b n2 flip", "27b", "n2", "flip"),
         ("nf n2-3080 flip", "nf", "n2_3080", "flip"), ("27b n5-3090 flip", "27b", "n5_3090", "flip"), ("nf n4-mixed tp", "nf", "n4_mixed", "tp"))

_TMP = None
_MODELS = {}


def _setup():
    global _TMP
    if _TMP is not None:
        return
    _TMP = tempfile.TemporaryDirectory(prefix="v100-propose-")
    os.environ["FLLIPER_CARD_LIBRARY"] = os.path.join(_TMP.name, "no-card-library.json")
    for name in _NF + _27B:
        O.materialize_checkpoint(os.path.join(CKPT, name), _TMP.name)
    for key, (model, draft) in (("nf", _NF), ("27b", _27B)):
        mp = MP.estimate_or_state(os.path.join(_TMP.name, model))
        assert mp["ok"], mp
        _MODELS[key] = (mp["profile"], MP.estimate_draft(os.path.join(_TMP.name, draft)))


def _profile(key):
    return O.profile_launch_input(os.path.join(PROFILES, {"nf": "nf-int4-h6-abl", "27b": "27b-base"}[key] + ".env"))


def _catalog():
    import importlib.util

    spec = importlib.util.spec_from_file_location("v100_kartenplan_catalog", os.path.join(TREE, "tools", "rig_dashboard", "rigdash",
                                                                                          "kartenplan_catalog.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {e["id"]: e for e in mod.CATALOG}


def _inventory(name):
    rows = O.read_replay(REPLAY_REF)
    if name == "ref3":
        return rows
    if name == "n2":
        return [dict(r, index=i) for i, r in enumerate(r for r in rows if r["index"] in (1, 0))]
    if name == "n2_3080":
        return [dict(r, index=i) for i, r in enumerate(r for r in rows if r["index"] in (0, 2))]
    cat = _catalog()
    ids = {"n5_3090": ["rtx3090-24"] * 5, "n4_mixed": ["rtx5090-32"] * 2 + ["rtx3080-20"] * 2}[name]
    return [cat[i] for i in ids]


def _propose(model, hw, form="flip"):
    from flliper.srt.planner.card_library import CardLibrary

    spec, draft = _MODELS[model]
    return P.propose(hw, spec, form, {}, basis=_profile(model), draft=draft, rates=MEASURED_RATES, library=CardLibrary())


def _norm(obj):
    """Byte comparison across trees: the tree path and the temp dir are not part of a proposal's meaning."""
    text = json.dumps(obj, sort_keys=True, default=str)
    # the exchange census is resolved to whichever copy the box has (/srv/flliper/gpu-arb/... on the rig, /srv/flliper/profiles/... in the image,
    # <tree>/docker/flliper/profile_data since the W71 fixture): the file is the same, its directory is box state -- masked BEFORE the tree
    # path, so a census inside the tree masks the same way as one outside it
    text = re.sub(r"/[^\s\"',=]*/(xchg_census_[^\s\"',/]+)", r"<CENSUS>/\1", text)
    text = text.replace(TREE, "<TREE>").replace(_TMP.name, "<TMP>")
    # the same for the corridor-budget sample and the other profile artifacts the image keeps under /srv/flliper/profiles/<line>/
    # 07.11.: the image keeps the profiles under /opt/flliper/profiles/<line>/ since the move -- the same box state, masked the same way
    text = re.sub(r"(/(?:srv|opt)/flliper/profiles/(?:27b|nf)|/srv/flliper/gpu-arb/weg2|/srv/flliper/evidence-665-f1)/(?=[^\s\"',/]+\.(?:json|log)\b)",
                  "<PROFDIR>/", text)
    # 07.11.: the htsglang -> flliper rename of two env keys is a name, not a proposal's meaning -- mapped back to the names the golden
    # (written on c1be34f429, before the rename) carries
    text = text.replace('"FLLIPER_BOOT_TAG"', '"HTSGLANG_TAG"').replace('"FLLIPER_INSTRUMENTS"', '"HTSGLANG_INSTRUMENTS"')
    return json.loads(text)


def proposals():
    _setup()
    return {case: _norm(_propose(model, _inventory(inv), form)) for case, model, inv, form in CASES}


def _hw_doc(cards, legacy=()):
    def doc(c):
        return {"nvml_index": c["nvml_index"], "uuid": c["uuid"], "name": c["name"], "vram_total_mib": {"v": c["total_mib"]}, "cc": list(c["cc"]),
                "pcie": {"max_gen": c.get("gen"), "max_width": 16}}
    return {"schema": "flliper.hardware/1", "cards": [doc(c) for c in cards], "legacy_cards": [doc(c) for c in legacy]}


C3080A = {"nvml_index": 0, "uuid": "GPU-3080A", "name": "NVIDIA GeForce RTX 3080", "total_mib": 20480, "cc": (8, 6), "gen": 4}
C3080B = {"nvml_index": 1, "uuid": "GPU-3080B", "name": "NVIDIA GeForce RTX 3080", "total_mib": 20480, "cc": (8, 6), "gen": 4}
C5090 = {"nvml_index": 2, "uuid": "GPU-5090", "name": "NVIDIA GeForce RTX 5090", "total_mib": 32607, "cc": (12, 0), "gen": 5}
V100A = {"nvml_index": 0, "uuid": "GPU-V100A", "name": "Tesla V100-PCIE-16GB", "total_mib": 16384, "cc": (7, 0), "gen": 3}
V100B = {"nvml_index": 1, "uuid": "GPU-V100B", "name": "Tesla V100-PCIE-16GB", "total_mib": 16384, "cc": (7, 0), "gen": 3}


class NoV100IsByteIdentical(unittest.TestCase):
    def test_every_case_equals_the_pre_wiring_golden(self):
        with open(GOLDEN) as fh:
            golden = json.load(fh)
        now = proposals()
        self.assertEqual(sorted(now), sorted(golden))
        for case in sorted(golden):
            self.assertEqual(json.dumps(now[case], sort_keys=True), json.dumps(golden[case], sort_keys=True), case)

    def test_no_domain_keys_without_a_legacy_card(self):
        v = proposals()["27b ref3 flip"]
        self.assertFalse(any("driver_domain" in c for c in v["cards"]))
        self.assertNotIn(P.NS_ENV, v["env"])


class WithTheLegacyNode(unittest.TestCase):
    def setUp(self):
        _setup()

    def test_tp4_form_nodes_contiguous_and_named(self):
        v = _propose("27b", _hw_doc([C3080A, C3080B], [V100A, V100B]))
        self.assertEqual(v["n"], 4)
        self.assertEqual([c["uuid"] for c in v["cards"]], ["GPU-3080A", "GPU-3080B", "GPU-V100A", "GPU-V100B"])
        self.assertEqual([c["node"] for c in v["cards"]], [0, 0, 1, 1])
        self.assertEqual([c["driver_domain"] for c in v["cards"]], ["open-595"] * 2 + ["closed-580-legacy"] * 2)
        self.assertEqual([c["ordinal"] for c in v["cards"]], [0, 1, 2, 3])
        self.assertEqual(v["env"][P.NS_ENV], "GPU-V100A,GPU-V100B")
        self.assertTrue(any(b.startswith("V100-LEGACY-NODE") for b in v["blocker"]), v["blocker"])
        self.assertFalse(any(b.startswith("FORMAT-SM70") for b in v["blocker"]))          # INT8 is not FP4/FP8

    def test_legacy_refs_are_unique_by_domain(self):
        """review 23.10. (3) V5: V100A has nvml_index 0 beside 3080A = 0; the blocker and the cards name domain:index"""
        v = _propose("27b", _hw_doc([C3080A, C3080B], [V100A, V100B]))
        self.assertEqual([c["nvml_ref"] for c in v["cards"]],
                         ["open-595:0", "open-595:1", "closed-580-legacy:0", "closed-580-legacy:1"])
        b = [x for x in v["blocker"] if x.startswith("V100-LEGACY-NODE")][0]
        self.assertIn("closed-580-legacy:0, closed-580-legacy:1", b)
        self.assertNotIn("nvml0", b)

    def test_the_v100_blocker_locks_the_oracle_result(self):
        """review 23.10. (3) V5: a clean dry run does not make a legacy-node inventory 'geht' on the page"""
        from flliper.srt.pdflip import propose_verdict as PV

        clean = O.DryRunResult(0, None, "", "PLAN\n", "PLAN\n", [], ["--x"], "")
        v = _propose("27b", _hw_doc([C3080A, C3080B], [V100A, V100B]))
        d = PV.build_verdict(4, clean, None, proposal=v)
        self.assertEqual(d["outcome"], "verweigert")
        self.assertFalse(d["geht"])
        self.assertFalse(d["ok_with_force"])
        self.assertTrue(d["planer_gesperrt"][0].startswith("V100-LEGACY-NODE"))
        plain = PV.build_verdict(3, clean, None, proposal=dict(v, blocker=["some other planner blocker"]))
        self.assertEqual(plain["outcome"], "geht")                                      # other PLANER blockers keep their old effect
        self.assertNotIn("planer_gesperrt", plain)

    def test_tp5_form_puts_the_5090_first(self):
        v = _propose("nf", _hw_doc([C3080A, C3080B, C5090], [V100A, V100B]))
        self.assertEqual(v["n"], 5)
        self.assertEqual([c["uuid"] for c in v["cards"]][:1], ["GPU-5090"])               # open-domain order as before (biggest first)
        self.assertEqual([c["node"] for c in v["cards"]], [0, 0, 0, 1, 1])

    def test_env_name_is_the_gate_s(self):
        from flliper.srt.pdflip import card_identity as CI

        self.assertEqual(P.NS_ENV, CI.LEGACY_NODE_ENV)

    def test_misreported_cards_are_refused_by_name(self):
        with self.assertRaises(P.ProposeError) as cm:
            P.cards_from_hardware(_hw_doc([C3080A, V100A]))                                # a V100 in the host (595) NVML
        self.assertIn("closed-580-legacy", str(cm.exception))
        with self.assertRaises(P.ProposeError):
            P.cards_from_hardware(_hw_doc([C3080A, C3080B], [dict(V100A, uuid="GPU-3080A")]))

    def test_catalog_rows_are_tagged(self):
        cat = _catalog()
        rows = P.cards_from_hardware([cat["rtx3080-20"], cat["rtx3080-20"], cat["tesla-v100-16"]])
        self.assertEqual([r.get("driver_domain") for r in rows], [None, None, "closed-580-legacy"])


def tearDownModule():
    os.environ.pop("FLLIPER_CARD_LIBRARY", None)
    if _TMP is not None:
        _TMP.cleanup()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--write-golden":
        out = proposals()
        os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])), exist_ok=True)
        with open(sys.argv[2], "w") as fh:
            json.dump(out, fh, sort_keys=True, indent=1)
            fh.write("\n")
        print("wrote %d proposals to %s" % (len(out), sys.argv[2]))
        tearDownModule()
    else:
        unittest.main()
