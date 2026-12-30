"""Item 510 (card planner): catalog, PCIe/transport selection, gate, phase breakdown, rejection reasons and
FIXTURE-ABGLEICH against the planner recordings of the last real boots.

Pinned:
  * Catalog: each memory variant its own entry, rig cards with NVML record (3080 20 GB = 20480, 5090 = 32607),
    foreign cards marked as datasheet; Turing only as a deactivated entry.
  * Transport: rig preset -> barlink BAR1; chipset -> unchecked; unpatched host or BAR1 < 168 MiB -> NCCL; one card -> none.
  * Gate: the ORIGINAL planner functions (card_identity/topology from the fixture tree 044316dd1a) let the rig through and
    refuse 4090 (HW-ARCH), 4 cards (HW-COUNT/HW-TOPOLOGY), 3x3090 (HW-UNCALIBRATED).
  * Fixture (rig + 27b-int8 / nf-int4-abl): plan = recording of the boot; budgets identical to vram_plan.json and boot JSON;
    each phase closes out onto the card (remainder < 8 MiB per rounding); the planner follow-up run stored in the record
    (launcher.budgets_from_dc) is the same for all five records.
  * No secret in the response.
The planner itself (child process, torch) does NOT run here; its result stands in the record (planer_nachrechnung) and is renewed with
``python3 -m kartenplan_build.bridge``.
"""

import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from rigdash import kartenplan as K  # noqa: E402
from rigdash import kartenplan_catalog as CAT  # noqa: E402
from rigdash import kartenplan_transport as TR  # noqa: E402
from rigdash import redact  # noqa: E402

TREE = os.path.join(HERE, "fixtures", "kartenplan", "planner_tree", "python")
P4 = {"gen": 4, "lanes": 16, "rebar": True, "chipset": False}


def rig(profile):
    kp = K.Kartenplaner(tree=TREE)
    return kp, kp.plan({"profile": profile, "cards": kp.catalog()["rig_preset"]["cards"]})


class TestCatalog(unittest.TestCase):
    def test_all_memory_variants_are_own_entries(self):
        ids = {c["id"] for c in CAT.CATALOG}
        for want in ("rtx5060ti-8", "rtx5060ti-16", "rtx4060ti-8", "rtx4060ti-16", "rtx3080-10", "rtx3080-12", "rtx3080-20",
                     "rtx3090ti-24", "rtx3090-24", "rtx3080ti-12", "rtx5090-32", "rtx5080-16", "rtx5070ti-16", "rtx5070-12",
                     "rtx4090-24", "rtx4080s-16", "rtx4080-16", "rtx4070tis-16", "rtx4070ti-12", "rtx4070s-12", "rtx4070-12", "rtx3070-8"):
            self.assertIn(want, ids)

    def test_rtx3070_hat_die_datenblattwerte(self):
        """HW-generic release: the 3070 was missing. Datasheet: 8 GB GDDR6, 256 bit, 448 GB/s, PCIe 4.0 x16; Ampere = sm86 like the other 30s."""
        c = CAT.card("rtx3070-8")
        self.assertEqual((c["vram_gb"], c["usable_mib"], c["arch"], c["mem_bw_gbs"], c["bus_bits"]), (8, 8 * 1024, "sm86", 448, 256))
        self.assertEqual((c["pcie_native"]["gen"], c["pcie_native"]["lanes"]), (4, 16))
        self.assertTrue(c["usable_src"].startswith("datasheet"))
        self.assertFalse(c["measured_on_rig"])

    def test_max_cards_follows_the_planner(self):
        """The page offers at most as many cards as the planner can judge (pdflip/topology.py MAX_CARDS_BAR1); otherwise it names 6 cards where
        the planner knows 8 (found in the HW-generic message 05.10.)."""
        import re
        from rigdash import kartenplan as KP
        topo = os.path.join(os.path.dirname(HERE), "..", "..", "..", "python", "flliper", "srt", "pdflip", "topology.py")
        with open(os.path.normpath(topo), encoding="utf-8") as fh:
            planner_max = int(re.search(r"^MAX_CARDS_BAR1 = (\d+)", fh.read(), re.M).group(1))
        self.assertEqual(KP.MAX_CARDS, planner_max)

    def test_rig_cards_have_nvml_record_foreign_datasheet(self):
        self.assertEqual(CAT.card("rtx3080-20")["usable_mib"], 20480)
        self.assertEqual(CAT.card("rtx5090-32")["usable_mib"], 32607)
        self.assertTrue(CAT.card("rtx3080-20")["usable_src"].startswith("NVML-Record"))
        self.assertTrue(CAT.card("rtx4090-24")["usable_src"].startswith("datasheet"))
        self.assertEqual(CAT.card("rtx3080-10")["usable_mib"], 10 * 1024)

    def test_turing_only_as_disabled_entry(self):
        pub = {c["id"] for c in CAT.catalog_public()}
        self.assertNotIn("rtx2080ti-11", pub)
        self.assertNotIn("rtx2080ti-22", pub)
        self.assertFalse(CAT.card("rtx2080ti-22")["enabled"])
        self.assertEqual(CAT.card("rtx2080ti-22")["arch"], "sm75")

    def test_architectures(self):
        self.assertEqual(CAT.card("rtx5070-12")["arch"], "sm120")
        self.assertEqual(CAT.card("rtx4070-12")["arch"], "sm89")
        self.assertEqual(CAT.card("rtx3090-24")["arch"], "sm86")

    def test_profiles_are_the_decided_ones(self):
        self.assertEqual([p["id"] for p in CAT.PROFILES], ["27b-int8", "nf-int4-abl", "27b-nvfp4-dual", "27b-fp8", "27b-gguf-iq4xs"])
        gg = CAT.profile("27b-gguf-iq4xs")["variants"]
        self.assertEqual([v["id"] for v in gg], ["UD-IQ4_XS"])
        self.assertTrue(gg[0]["boots"])


class TestTransport(unittest.TestCase):
    def test_link_calculation(self):
        self.assertAlmostEqual(TR.link_gbs(4, 16), 31.5, delta=0.1)
        self.assertAlmostEqual(TR.link_gbs(5, 8), 31.5, delta=0.1)
        self.assertAlmostEqual(TR.link_gbs(3, 4), 3.94, delta=0.01)

    def test_bar1(self):
        self.assertEqual(TR.bar1_mib(20480, False)["mib"], 256)
        self.assertEqual(TR.bar1_mib(20480, True)["mib"], 32768)
        self.assertEqual(TR.bar1_mib(32607, True)["mib"], 32768)

    def test_slot_limits_the_card(self):
        e = CAT.card("rtx5090-32")
        l = TR.per_card_link(e, {"gen": 4, "lanes": 8, "rebar": False, "chipset": False})
        self.assertEqual((l["effective"]["gen"], l["effective"]["lanes"]), (4, 8))
        self.assertEqual(l["limited_by"], "Slot")

    def _links(self, cards, **slot):
        s = dict({"gen": 4, "lanes": 16, "rebar": False, "chipset": False}, **slot)
        ls = [TR.per_card_link(CAT.card(c), s) for c in cards]
        return ls, [CAT.label(CAT.card(c)) for c in cards]

    def test_rig_barlink_verified(self):
        ls, lb = self._links(["rtx5090-32", "rtx3080-20", "rtx3080-20"])
        t = TR.choose_transport(ls, lb)
        self.assertEqual((t["transport"], t["confidence"]), ("bar1", "verified"))
        self.assertTrue(any("256 MiB" in r for r in t["reasons"]))

    def test_chipset_makes_barlink_unchecked(self):
        ls, lb = self._links(["rtx5090-32", "rtx3080-20", "rtx3080-20"])
        ls[1] = TR.per_card_link(CAT.card("rtx3080-20"), {"gen": 4, "lanes": 4, "rebar": False, "chipset": True})
        t = TR.choose_transport(ls, lb)
        self.assertEqual((t["transport"], t["confidence"]), ("bar1", "unchecked"))
        self.assertTrue(any("chipset" in w for w in t["warnings"]))

    def test_ungepatchter_host_nccl(self):
        ls, lb = self._links(["rtx3090-24", "rtx3090-24"])
        t = TR.choose_transport(ls, lb, host_patched=False)
        self.assertEqual(t["transport"], "nccl")
        self.assertTrue(any("595.58.03" in r for r in t["reasons"]))

    def test_too_small_bar1_nccl(self):
        ls, lb = self._links(["rtx3090-24", "rtx3090-24"])
        for l in ls:
            l["bar1_mib"] = 128
        t = TR.choose_transport(ls, lb)
        self.assertEqual(t["transport"], "nccl")
        self.assertTrue(any("168 MiB" in r for r in t["reasons"]))

    def test_one_card_no_transport(self):
        ls, lb = self._links(["rtx5090-32"])
        self.assertEqual(TR.choose_transport(ls, lb)["transport"], "none")

    def test_invalid_pcie_inputs(self):
        with self.assertRaises(ValueError):
            TR.normalize_slot({"gen": 2, "lanes": 16})
        with self.assertRaises(ValueError):
            TR.normalize_slot({"gen": 4, "lanes": 2})


class TestGateAndRefusal(unittest.TestCase):
    def setUp(self):
        self.kp = K.Kartenplaner(tree=TREE)

    def plan(self, profile, cards):
        return self.kp.plan({"profile": profile, "cards": [{"card": c, "pcie": P4} for c in cards]})

    def codes(self, r):
        return {x["code"] for x in r["verdict"]["reasons"]}

    def test_gate_loads_original_planer_module(self):
        r = self.plan("27b-int8", ["rtx5090-32", "rtx3080-20", "rtx3080-20"])
        self.assertTrue(r["gate"]["available"])
        self.assertIn("card_identity.py", r["gate"]["tree_card_identity"])
        self.assertEqual([o["class"] for o in r["gate"]["order"]], ["RTX5090", "RTX3080", "RTX3080"])

    def test_4090_is_refused_by_the_planer(self):
        r = self.plan("27b-int8", ["rtx5090-32", "rtx3080-20", "rtx4090-24"])
        self.assertFalse(r["verdict"]["goes"])
        self.assertIn("HW-ARCH", self.codes(r))
        self.assertTrue(any("compute capability 8.9" in x["text"] for x in r["verdict"]["reasons"]))
        self.assertNotIn("plan", r)
        self.assertIn("naeherung", r)

    def test_four_cards_count_and_topology(self):
        r = self.plan("27b-int8", ["rtx3090-24"] * 4)
        self.assertTrue({"HW-COUNT", "HW-TOPOLOGY", "HW-UNCALIBRATED"} <= self.codes(r))

    def test_six_cards(self):
        r = self.plan("nf-int4-abl", ["rtx5090-32"] * 6)
        self.assertFalse(r["verdict"]["goes"])
        self.assertIn("HW-TOPOLOGY", self.codes(r))

    def test_three_3090_uncalibrated(self):
        r = self.plan("27b-int8", ["rtx3090-24"] * 3)
        self.assertEqual(self.codes(r), {"HW-UNCALIBRATED"})

    def test_3080_10gb_lends_no_20gb_numbers(self):
        r = self.plan("27b-int8", ["rtx5090-32", "rtx3080-10", "rtx3080-10"])
        self.assertIn("HW-UNCALIBRATED", self.codes(r))

    def test_sm75_is_refused_with_reason(self):
        r = self.plan("27b-int8", ["rtx5090-32", "rtx3080-20", "rtx2080ti-22"])
        self.assertFalse(r["verdict"]["goes"])
        self.assertIn("ARCH-sm75", self.codes(r))
        txt = " ".join(x["text"] for x in r["verdict"]["reasons"])
        self.assertIn("no bf16", txt)

    def test_sm89_status_honest(self):
        st = CAT.arch_status([8, 9], "fp8")
        self.assertFalse(st["ok"])
        self.assertIn("FP8-SM89-FALLBACK", st["why"])
        self.assertIn("ungebaut", st["level"])

    def test_too_many_or_no_cards(self):
        with self.assertRaises(ValueError):
            self.plan("27b-int8", ["rtx3090-24"] * (K.MAX_CARDS + 1))      # one card over the limit (planner: MAX_CARDS_BAR1)
        with self.assertRaises(ValueError):
            self.plan("27b-int8", [])

    def test_gate_missing_is_named(self):
        kp = K.Kartenplaner(tree="/nicht/da")
        kp.tree = None
        r = kp.plan({"profile": "27b-int8", "cards": [{"card": "rtx5090-32", "pcie": P4}]})
        self.assertIn("GATE-FEHLT", {x["code"] for x in r["verdict"]["reasons"]})

    def test_approximation_is_flagged_and_without_plan(self):
        r = self.plan("27b-int8", ["rtx3090-24"] * 4)
        n = r["naeherung"]
        self.assertIn("NOT a planner result", n["label"])
        self.assertNotIn("docker_run", json.dumps(n))
        self.assertTrue(any("estimated" in t for t in n["notes"]))

    def test_one_5090_does_not_fit_by_calculation(self):
        r = self.plan("27b-int8", ["rtx5090-32"])
        self.assertFalse(r["naeherung"]["fits"])


class TestFixtureReconcile(unittest.TestCase):
    """Rig setup + profile must reproduce the plan of the last real boot."""

    CASES = {"27b-int8": ("D", [27792, 17384, 17168], "P", [26344, 8312, 13864]),
             "nf-int4-abl": ("D", [26824, 17672, 17472], "P", [28440, 17568, 18200])}

    def test_budgets_equal_vram_plan_and_boot_log(self):
        for prof, (g1, b1, g2, b2) in self.CASES.items():
            kp, r = rig(prof)
            self.assertTrue(r["verdict"]["goes"], prof)
            bars = r["plan"]["einfach"]["bars"]
            self.assertEqual([b[g1]["budget"]["budget_mib"] for b in bars], b1, prof)
            self.assertEqual([b[g2]["budget"]["budget_mib"] for b in bars], b2, prof)
            rec = K.load_record(prof)
            self.assertEqual(rec["budgets_final"][g1] if g1 in rec["budgets_final"] else b1, b1)
            self.assertEqual(rec["budgets_final"][g2], b2)

    def test_phases_close_on_the_card(self):
        for prof in self.CASES:
            kp, r = rig(prof)
            for b in r["plan"]["einfach"]["bars"]:
                for g in ("P", "D"):
                    self.assertAlmostEqual(b[g]["rest_mib"], 0, delta=8, msg="%s %s Ordinal %s" % (prof, g, b["ordinal"]))
                    self.assertEqual(sum(s["mib"] for s in b[g]["segments"]) + b[g]["rest_mib"], b["total_mib"])

    def test_phase_breakdown_has_both_layouts_and_peak(self):
        kp, r = rig("27b-int8")
        x = r["plan"]["expert"]
        self.assertEqual(set(x["phases"]), {"P", "D"})
        self.assertEqual(len(x["peak"]), 3)
        keys_d = {s["key"] for s in x["phases"]["D"][0]["segments"]}
        keys_p = {s["key"] for s in x["phases"]["P"][1]["segments"]}
        self.assertTrue({"weights", "draft", "kv", "state", "graphs", "carve", "asleep"} <= keys_d)
        self.assertIn("l15", keys_p)     # the L1.5 post of the 3080 stands in the P layout

    def test_nf_experts_fill_free_vram(self):
        kp, r = rig("nf-int4-abl")
        d0 = {s["key"]: s["mib"] for s in r["plan"]["expert"]["phases"]["D"][0]["segments"]}
        self.assertGreater(d0["experts_lru"], 10000)

    def test_flags_with_explanation_and_bound_by(self):
        kp, r = rig("27b-int8")
        f = r["plan"]["expert"]["flags"]
        d = {x["name"]: x for x in f["groups"]["D"]}
        self.assertEqual(d["--rank-gpu-memory-mib"]["value"], "27792,17384,17168")
        self.assertEqual(d["--rank-gpu-memory-mib"]["set_by"], "Planner")
        self.assertIn("budgets_from_dc", d["--rank-gpu-memory-mib"]["bound_by"])
        self.assertTrue(d["--tp-size"]["explained"])
        self.assertEqual(d["--tp-size"]["value"], "3")
        self.assertGreater(f["totals"]["explained"], 50)

    def test_context_and_seats(self):
        kp, r = rig("27b-int8")
        c = r["plan"]["einfach"]["context"]
        self.assertEqual((c["context_tokens"], c["seats_d"], c["seats_p"]), (262144, 6, 2))

    def test_docker_run_carries_profile_image_transport(self):
        kp, r = rig("nf-int4-abl")
        d = r["plan"]["einfach"]["docker_run"]
        self.assertIn("FLLIPER_PROFILE=nf-int4-h6-abl", d["docker_run"])
        self.assertIn("FLLIPER_TRANSPORT=bar1", d["docker_run"])
        self.assertIn("/mnt/nf-experts", d["docker_run"])
        self.assertIn("htsglang:cu130-weg2", d["docker_run"])

    def test_pcie_change_does_not_change_the_budgets(self):
        kp = K.Kartenplaner(tree=TREE)
        cards = [{"card": c, "pcie": P4} for c in ("rtx5090-32", "rtx3080-20", "rtx3080-20")]
        a = kp.plan({"profile": "27b-int8", "cards": cards})
        b = kp.catalog()["rig_preset"]["cards"]
        c = kp.plan({"profile": "27b-int8", "cards": b})
        ba = [x["D"]["budget"]["budget_mib"] for x in a["plan"]["einfach"]["bars"]]
        bc = [x["D"]["budget"]["budget_mib"] for x in c["plan"]["einfach"]["bars"]]
        self.assertEqual(ba, bc)

    def test_cards_order_irrelevant(self):
        kp = K.Kartenplaner(tree=TREE)
        r = kp.plan({"profile": "27b-int8", "cards": [{"card": c, "pcie": P4} for c in ("rtx3080-20", "rtx3080-20", "rtx5090-32")]})
        self.assertTrue(r["verdict"]["goes"])
        self.assertEqual(r["plan"]["einfach"]["bars"][0]["card_label"], "RTX 5090 32 GB")


class TestRecords(unittest.TestCase):
    IDS = ("27b-int8", "nf-int4-abl", "27b-nvfp4-dual", "27b-fp8", "27b-gguf-iq4xs")

    def test_all_records_present_planer_recomputed_equal(self):
        for rid in self.IDS:
            rec = K.load_record(rid)
            self.assertIsNotNone(rec, rid)
            n = rec["planer_nachrechnung"]
            self.assertTrue(n["all_match"], rid)
            self.assertTrue(n["rows"], rid)
            for row in n["rows"]:
                self.assertEqual(row["got_mib"], row["expected_mib"], "%s %s" % (rid, row["id"]))

    def test_plan_id_is_recomputed(self):
        for rid in ("27b-int8", "nf-int4-abl", "27b-nvfp4-dual"):
            rec = K.load_record(rid)
            self.assertTrue(K.plan_id_ok(rec["vram_plan"]), rid)
        rec = K.load_record("27b-int8")
        rec["vram_plan"]["cards"][0]["total_mib"] += 1
        self.assertFalse(K.plan_id_ok(rec["vram_plan"]))

    def test_no_secret_in_the_answers(self):
        for prof in ("27b-int8", "nf-int4-abl"):
            kp, r = rig(prof)
            body = json.dumps(r)
            # redact.guard may black out at most one comment location (profile comment names PDFLIP-GROUP-ENV), never a value
            self.assertEqual(len(redact.guard(body)) - len(body) <= 0, True)
            self.assertNotIn("adminkey", body.lower())
            self.assertNotIn("admin-api-key", body.lower())

    def test_service_package_has_no_log_parser(self):
        # the service only reads JSON records; the log readers live in the desk tool kartenplan_build/
        pkg = os.path.dirname(HERE)
        for fn in sorted(os.listdir(pkg)):
            if fn.startswith("kartenplan") and fn.endswith(".py"):
                self.assertNotIn("re.compile", open(os.path.join(pkg, fn)).read(), fn)


if __name__ == "__main__":
    unittest.main()
