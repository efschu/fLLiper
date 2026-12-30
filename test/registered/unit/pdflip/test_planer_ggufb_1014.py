"""NF-GGUF stage B preparation (2026-10-14, AP ggufb): the G series on the int24f8 line.

* ``TestMerge``          the merge of ``desk/nf-gguf-1018`` (G1..G16) into ``desk/nf-int24f8-1013`` (f4afb10f28): the files of the G
                         series are there, the edge ids are unique (K137/K138 = the lanes envs of int24f5 in the renamed tree, K143/K144 = the two GGUF
                         edges, K138/K139 in the old NF chain, renumbered at the oldfam port 23.10.), every edge has its anchor.

GPU-free, NVML-free, Docker-free.
"""

from __future__ import annotations

import json
import os
import pathlib
import unittest

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

try:
    from flliper.srt.pdflip import launcher
except Exception as exc:  # pragma: no cover - no pdflip launcher in this build
    pytest.skip(f"pdflip launcher unavailable: {exc}", allow_module_level=True)

TREE = str(pathlib.Path(launcher.__file__).resolve().parents[4])


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


# ---------------------------------------------------------------------------
# the merge
# ---------------------------------------------------------------------------

class TestMerge(unittest.TestCase):
    #: files the G series (G1..G16) brought; the merge must carry every one
    G_FILES = (
        "python/flliper/srt/model_loader/gguf_qwen4exp.py",
        "python/flliper/srt/layers/moe/gguf_presplit.py",
        "python/flliper/srt/layers/moe/gguf_layout.py",
        "python/flliper/srt/planner/expert_layer_rows.py",
        "python/flliper/srt/pdflip/xchg_gguf_census.py",
        "python/flliper/srt/pdflip/gguf_census.py",
        "python/flliper/srt/models/qwen4_exp_mtp.py",
        "tools/profiles/profconv/nf-gguf.env",
        "tools/profiles/profconv/nf-gguf-d.env",
        "tools/profiles/make_nf_gguf_sibling.sh",
        "tools/profiles/make_nf_gguf_draft_dir.sh",
        "docker/profiles_release/nf-gguf-d.env",
    )
    #: and the int24f8 files that must NOT have been lost to a conflict resolution
    LINE_FILES = (
        "python/flliper/srt/pdflip/pp_void_pass.py",
    )

    def test_the_files_of_both_lines_are_there(self):
        for rel in self.G_FILES + self.LINE_FILES:
            self.assertTrue(os.path.isfile(os.path.join(TREE, rel)), rel)

    def test_g16_freeze_and_the_g14_payload_marker_are_in_the_merged_sources(self):
        mtp = _read(os.path.join(TREE, "python/flliper/srt/models/qwen4_exp_mtp.py"))
        self.assertIn("def freeze_parameters", mtp)
        self.assertIn("is_lazy", mtp)                           # G16: lazy GGUF parameters are skipped
        wu = _read(os.path.join(TREE, "python/flliper/srt/model_loader/weight_utils.py"))
        self.assertIn("G14 GGUF-DENSE-PAYLOAD", wu)

    def test_the_int24f8_defaults_survive_the_merge(self):
        env = _read(os.path.join(TREE, "python/flliper/srt/environ.py"))
        self.assertIn("FLLIPER_PDFLIP_LANES = EnvBool(True)", env)
        from flliper.srt.pdflip import pp_void_pass

        self.assertTrue(pp_void_pass.enabled({}))                  # the switch's own reader: default on, not an EnvBool in environ.py
        self.assertFalse(pp_void_pass.enabled({pp_void_pass.ENV: "0"}))

    def test_edge_ids_are_unique_and_the_gguf_edges_are_renumbered(self):
        path = os.path.join(TREE, "python/flliper/srt/pdflip/kantenkatalog_1004.json")
        kanten = json.loads(_read(path))["kanten"]
        ids = [k["id"] for k in kanten]
        self.assertEqual(len(ids), len(set(ids)))
        by = {k["id"]: k for k in kanten}
        self.assertEqual(by["K137"]["von"], "FLLIPER_PDFLIP_LANE_KEEPALIVE_S")           # int24f5 (lanes), unchanged number
        self.assertEqual(by["K138"]["von"], "FLLIPER_PDFLIP_LANE_PREEMPT_CHUNK_TOKENS")
        self.assertEqual((by["K143"]["von"], by["K143"]["nach"], by["K143"]["value"]), ("--load-format", "--tokenizer-path", "gguf"))
        self.assertEqual((by["K144"]["von"], by["K144"]["nach"], by["K144"]["value"]), ("--load-format", "--pdflip-vision", "gguf"))
        self.assertEqual(len(ids), 144)                                                  # + H88 K140-K142 in the renamed tree (oldfam port 23.10.)

    def test_the_two_gguf_anchors_are_in_the_launcher_once(self):
        """The text is the anchor, not the line (``profile_catalog.resolve_anchor``): lines move with every change of the launcher."""
        path = os.path.join(TREE, "python/flliper/srt/pdflip/kantenkatalog_1004.json")
        by = {k["id"]: k for k in json.loads(_read(path))["kanten"]}
        lines = _read(os.path.join(TREE, "python/flliper/srt/pdflip/launcher.py")).splitlines()
        for eid in ("K143", "K144"):
            self.assertEqual(sum(by[eid]["evidence"]["anchor"] in z for z in lines), 1, eid)


if __name__ == "__main__":
    unittest.main()
