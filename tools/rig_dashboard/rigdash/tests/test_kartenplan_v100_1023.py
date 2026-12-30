"""V100 plan (plan-v100-zwei-treiber-1023.md §12, decision 23.10.): the card catalog knows Volta (sm70) as a PREPARED,
disabled entry with its driver domain (proprietary 580 legacy node), Gen3 x16 and no bf16/FP8/NVFP4; every other card keeps the
open-595 domain. arch_status refuses sm70 by name until the sm_70 kernel set exists.
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from rigdash import kartenplan_catalog as CAT  # noqa: E402


class V100Catalog(unittest.TestCase):
    def test_entry_prepared_and_disabled(self):
        v = CAT.card("tesla-v100-16")
        self.assertEqual(v["arch"], "sm70")
        self.assertEqual(v["cc"], [7, 0])
        self.assertEqual(v["usable_mib"], 16 * 1024)
        self.assertEqual(v["mem_bw_gbs"], 900)
        self.assertEqual(v["pcie_native"]["gen"], 3)
        self.assertEqual(v["pcie_native"]["lanes"], 16)
        self.assertFalse(v["enabled"])
        self.assertIn("580", v["off_reason"])
        self.assertEqual(v["nvml_name"], "Tesla V100-PCIE-16GB")
        self.assertFalse(v["measured_on_rig"])

    def test_arch_flags(self):
        a = CAT.ARCHS["sm70"]
        self.assertEqual(a["cc"], (7, 0))
        self.assertFalse(a["bf16"])
        self.assertFalse(a["fp8_native"])
        self.assertFalse(a["nvfp4_native"])

    def test_driver_domains(self):
        self.assertEqual(CAT.card("tesla-v100-16")["driver_domain"], "closed-580-legacy")
        for cid in ("rtx5090-32", "rtx3080-20", "rtx3090-24", "rtx2080ti-11"):
            self.assertEqual(CAT.card(cid)["driver_domain"], "open-595", cid)
        self.assertEqual(CAT.driver_domain("sm999"), "unknown")

    def test_arch_status_refuses_sm70_by_name(self):
        for fmt in ("int4", "int8", "nvfp4", "fp8"):
            st = CAT.arch_status([7, 0], fmt)
            self.assertFalse(st["ok"])
            self.assertEqual(st["level"], "gesperrt")
            self.assertIn("legacy node", st["why"])

    def test_v100_texts_render_german(self):
        """review 23.10. (3) V4: the off_reason of the V100 entry and the sm70 arch_status text have a German entry (static/i18n_de.json)"""
        import json

        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(CAT.__file__))), "rigdash", "static", "i18n_de.json")
        if not os.path.exists(path):
            path = os.path.join(os.path.dirname(os.path.abspath(CAT.__file__)), "static", "i18n_de.json")
        with open(path, encoding="utf-8") as fh:
            de = json.load(fh)["de"]
        for en in (CAT.card("tesla-v100-16")["off_reason"], CAT.arch_status([7, 0], "int4")["why"]):
            self.assertIn(en, de)
            self.assertNotEqual(de[en], en)
            self.assertTrue(de[en].startswith("sm70 (Volta): "), de[en])
            for word in (" only ", " runs ", " not built", " refuses "):
                self.assertNotIn(word, de[en])

    def test_rig_cards_unchanged(self):
        self.assertTrue(CAT.card("rtx3080-20")["enabled"])
        self.assertTrue(CAT.card("rtx5090-32")["enabled"])
        self.assertEqual(CAT.arch_status([8, 6], "int8")["level"], "metall")


if __name__ == "__main__":
    unittest.main()
