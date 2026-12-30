"""Review planer-hosttree2 (23.10.), the three RISKs, fixed on 24.10. (planer-hosttree3):

* R1 ``hardware_profile.compare`` never looked at ``host_tree``: a changed link without an identity change left the persisted tree "vorhanden";
* R2 ``propose.cards_from_hardware`` paired the h2d value (newest probe WITH a value) with the link of the newest probe in general -- two different probes;
* R3 a tree node without gen/width made stage A accept a stale probe (``unknown``), while the launcher (NVML maximum as the yardstick) rejects it.

Pure stdlib + the planner/launcher imports; NO GPU.  Run on the remote desk (remote_desk.sh), not on the rig.
"""

import os
import unittest
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import host_link_tree as H  # noqa: E402

U5090, U3080A, U3080B = "GPU-5090", "GPU-3080A", "GPU-3080B"
RIG = [
    {"name": "uplink", "parent": None, "gen": 4, "width": 16},
    {"name": "port5090", "parent": "uplink", "gen": 4, "width": 16},
    {"name": "gpu5090", "parent": "port5090", "gen": 4, "width": 16, "card": U5090},
    {"name": "port3080", "parent": "uplink", "gen": 4, "width": 16},
    {"name": "gpu3080a", "parent": "port3080", "gen": 4, "width": 16, "card": U3080A},
    {"name": "gpu3080b", "parent": "port3080", "gen": 4, "width": 16, "card": U3080B},
]
CAP = 1.969 * 16 * H.DEFAULT_LINK_EFFICIENCY


def _doc(host_tree=None, driver="595.58"):
    """A minimal ``flliper.hardware/1`` document for ``compare`` (it reads identity fields only)."""
    d = {"schema": "flliper.hardware/1", "driver": driver, "cards": [
        {"uuid": u, "name": "NVIDIA GeForce RTX 3080", "vram_total_mib": {"v": 20480}, "cc": [8, 6], "pci_bus_id": "0000:%02x:00.0" % i}
        for i, u in enumerate((U3080A, U3080B))]}
    if host_tree is not None:
        d["host_tree"] = host_tree
    return d


def _retrained(width, name="gpu3080a"):
    return [dict(n, width=width) if n["name"] == name else dict(n) for n in RIG]


class R1CompareHostTree(unittest.TestCase):
    def test_a_changed_link_is_named_and_the_profile_is_stale(self):
        from flliper.srt.rigmon import hardware_profile as HPF

        r = HPF.compare(_doc(RIG), _doc(_retrained(8)))
        self.assertFalse(r["same"])
        txt = " | ".join(r["changes"])
        self.assertIn("host link tree", txt)
        self.assertIn("gpu3080a", txt)                                       # the node is named
        self.assertIn("x16", txt)                                            # was
        self.assertIn("x8", txt)                                             # now

    def test_a_tree_the_saved_profile_never_had_is_a_change_when_the_live_box_reads_one(self):
        from flliper.srt.rigmon import hardware_profile as HPF

        r = HPF.compare(_doc(None), _doc(RIG))
        self.assertFalse(r["same"])
        self.assertIn("host link tree", " | ".join(r["changes"]))

    def test_a_node_that_appears_or_vanishes_is_named(self):
        from flliper.srt.rigmon import hardware_profile as HPF

        fewer = [n for n in RIG if n["name"] != "gpu3080b"]
        for a, b, word in ((RIG, fewer, "gpu3080b"), (fewer, RIG, "gpu3080b")):
            r = HPF.compare(_doc(a), _doc(b))
            self.assertFalse(r["same"])
            self.assertIn(word, " | ".join(r["changes"]))

    def test_the_same_tree_in_another_order_is_the_same(self):
        from flliper.srt.rigmon import hardware_profile as HPF

        r = HPF.compare(_doc(RIG), _doc(list(reversed(RIG))))
        self.assertTrue(r["same"], r["changes"])

    def test_a_live_view_without_a_tree_proves_no_change(self):
        """an injected card list / unreadable sysfs reads no tree: that is not a changed link (and a profile without a tree on both sides stays 'same')"""
        from flliper.srt.rigmon import hardware_profile as HPF

        self.assertTrue(HPF.compare(_doc(RIG), _doc(None))["same"])
        self.assertTrue(HPF.compare(_doc(None), _doc(None))["same"])

    def test_capture_reports_the_stale_tree_and_keeps_the_file(self):
        import tempfile

        from flliper.srt.rigmon import hardware_profile as HPF

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "hardware.json")
            HPF.capture(path, live=_doc(RIG), now=1.0)
            raw = open(path, encoding="utf-8").read()
            r = HPF.capture(path, live=_doc(_retrained(8)), now=2.0)
            self.assertEqual(r["state"], "abweichend")
            self.assertIn("host link tree", " | ".join(r["drift"]["changes"]))
            self.assertEqual(open(path, encoding="utf-8").read(), raw)


def _node(v, probe, at=100.0):
    return {"v": v, "src": "gemessen", "at": at, "probe": probe}


def _hw(h2d_probe, link_probe, h2d=6.47):
    return {"schema": "flliper.hardware/1", "host_tree": RIG, "cards": [
        {"nvml_index": 0, "uuid": U3080B, "name": "NVIDIA GeForce RTX 3080", "vram_total_mib": {"v": 20480}, "cc": [8, 6], "pcie": {},
         "h2d": {"gbs": _node(h2d, h2d_probe)},
         "link": {"gen_cur": _node(4, link_probe), "width_cur": _node(4, link_probe)}}]}


class R2SameProbePairing(unittest.TestCase):
    def test_a_value_and_a_link_of_one_probe_are_paired(self):
        from flliper.srt.pdflip import propose as P

        c = P.cards_from_hardware(_hw("card_probe-a.json", "card_probe-a.json"))[0]
        self.assertEqual((c["h2d_probe_gen"], c["h2d_probe_width"]), (4, 4))
        self.assertNotIn("h2d_probe_link_dropped", c)

    def test_a_link_of_another_probe_is_not_the_yardstick_of_that_value_and_is_named(self):
        from flliper.srt.pdflip import propose as P

        c = P.cards_from_hardware(_hw("card_probe-old.json", "card_probe-new.json"))[0]
        self.assertNotIn("h2d_probe_gen", c)
        self.assertNotIn("h2d_probe_width", c)
        self.assertIn("card_probe-old.json", c["h2d_probe_link_dropped"])
        self.assertIn("card_probe-new.json", c["h2d_probe_link_dropped"])
        self.assertEqual(c["h2d_gbs"], 6.47)                                  # the value stays; only the foreign link is not paired with it

    def test_a_dropped_link_is_named_in_the_stage_a_source(self):
        from flliper.srt.pdflip import propose as P
        from flliper.srt.pdflip import propose_rules as R

        hw = _hw("card_probe-old.json", "card_probe-new.json")
        hw["cards"].append({"nvml_index": 1, "uuid": U3080A, "name": "NVIDIA GeForce RTX 3080", "vram_total_mib": {"v": 20480}, "cc": [8, 6], "pcie": {}})
        out = R.with_concurrent_h2d(P.cards_from_hardware(hw))
        self.assertIn("probe link dropped", out[0]["h2d_concurrent_src"])
        self.assertNotIn("probe link dropped", out[1]["h2d_concurrent_src"])

    def test_a_probe_without_a_probe_field_is_taken_as_before(self):
        """hand-written / older profile nodes carry no ``probe``: nothing to compare, nothing dropped (byte-identical to f1082d132e)"""
        from flliper.srt.pdflip import propose as P

        hw = _hw(None, None)
        for n in (hw["cards"][0]["h2d"]["gbs"], hw["cards"][0]["link"]["gen_cur"], hw["cards"][0]["link"]["width_cur"]):
            n.pop("probe")
        c = P.cards_from_hardware(hw)[0]
        self.assertEqual((c["h2d_probe_gen"], c["h2d_probe_width"]), (4, 4))
        self.assertNotIn("h2d_probe_link_dropped", c)

    def test_the_real_assembler_never_pairs_across_probes(self):
        """end to end through ``hardware_profile.build``: the newest probe has a link but no h2d, an older one has both -- the h2d value (older probe) must not be
        judged against the newer probe's link"""
        import json
        import sys
        import tempfile

        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rigmon"))
        import _hwprofile_fixture_1006 as fx
        from flliper.srt.pdflip import propose as P
        from flliper.srt.rigmon import hardware_profile as HPF

        with tempfile.TemporaryDirectory() as d:
            fx.write_probe(d, name="card_probe-old.json", created=fx.NOW - 7200,
                           cards=[fx.probe_card(fx.U0, "NVIDIA GeForce RTX 3080", h2d_gbs=6.5, pcie_gen_cur=4, pcie_width_cur=4)])
            fx.write_probe(d, name="card_probe-new.json", created=fx.NOW - 3600,
                           cards=[fx.probe_card(fx.U0, "NVIDIA GeForce RTX 3080", h2d_gbs=None, pcie_gen_cur=4, pcie_width_cur=16)])
            doc = HPF.build(cache_dir=d, nvml=fx.nvml(n=1), now=fx.NOW, host_tree=None)
            doc = json.loads(json.dumps(doc))
            c0 = doc["cards"][0]
            self.assertEqual(c0["h2d"]["gbs"]["v"], 6.5)
            self.assertNotEqual(c0["h2d"]["gbs"].get("probe"), c0["link"]["width_cur"].get("probe"))     # the premise: two probes
            doc["host_tree"] = [{"name": "p", "parent": None, "gen": 4, "width": 16},
                                {"name": "c", "parent": "p", "gen": 4, "width": 16, "card": fx.U0}]
            card = P.cards_from_hardware(doc)[0]
            self.assertNotIn("h2d_probe_width", card)
            self.assertIn("h2d_probe_link_dropped", card)


def _stage_a_cards(node_gen, node_width, **extra):
    tree_doc = [dict(n, gen=node_gen, width=node_width) if n.get("card") else dict(n) for n in RIG]
    return [dict({"uuid": u, "host_tree": tree_doc, "h2d_gbs": 6.47, "h2d_probe_gen": 4, "h2d_probe_width": 4}, **extra) for u in (U3080A, U3080B)]


class R3StageAJudgesLikeTheLauncher(unittest.TestCase):
    def test_a_node_without_a_link_falls_back_to_the_nvml_maximum_and_drops_the_stale_probe(self):
        from flliper.srt.pdflip import propose_rules as R

        cards = _stage_a_cards(None, None, pcie_max_gen=4, pcie_max_width=16)
        out = R.with_concurrent_h2d(cards)
        for c in out:
            self.assertAlmostEqual(c["h2d_concurrent_gbs"], CAP / 2, 3)             # fair share of the port, no stale 6.47 ceiling
            self.assertIn("probe stale (probe x4 vs link x16) ignored", c["h2d_concurrent_src"])
            self.assertNotIn("own ceiling", c["h2d_concurrent_src"])

    def test_the_nvml_maximum_below_a_known_node_lowers_the_yardstick_like_the_launcher(self):
        from flliper.srt.pdflip import propose_rules as R

        # node says x16, NVML says the card is x4-capable: the launcher takes min(card, port) -> a x4 probe is CURRENT
        cards = _stage_a_cards(4, 16, pcie_max_gen=4, pcie_max_width=4)
        out = R.with_concurrent_h2d(cards)
        self.assertAlmostEqual(out[0]["h2d_concurrent_gbs"], 6.47, 3)
        self.assertIn("own ceiling", out[0]["h2d_concurrent_src"])
        self.assertNotIn("stale", out[0]["h2d_concurrent_src"])

    def test_no_link_anywhere_is_accepted_and_named_like_the_launcher(self):
        from flliper.srt.pdflip import propose_rules as R

        out = R.with_concurrent_h2d(_stage_a_cards(None, None))                     # neither node nor NVML maximum
        self.assertAlmostEqual(out[0]["h2d_concurrent_gbs"], 6.47, 3)
        self.assertIn("own ceiling", out[0]["h2d_concurrent_src"])
        self.assertIn("link now unknown, accepted", out[0]["h2d_concurrent_src"])

    def test_planner_and_launcher_give_the_same_rates_for_the_same_card_and_probe(self):
        from flliper.srt.pdflip import launcher as L
        from flliper.srt.pdflip import propose_rules as R

        # the launcher side: replay (no sysfs), NVML maximum x16, probe taken at x4
        lc = [L.Card(nvml_index=i, uuid=u, name="X", total_mib=20480, pcie_max_gen=4, pcie_max_width=16, pcie_cur_width=1)
              for i, u in enumerate((U3080A, U3080B))]
        nodeless = H.from_nodes([dict(n, gen=None, width=None) if n.get("card") else dict(n) for n in RIG])
        with mock.patch.object(L, "_host_link_tree_for", return_value=nodeless), \
                mock.patch.object(L.nvml_registry, "replay_armed", return_value=True), \
                mock.patch("flliper.srt.layers.moe.expert_offload._card_probe_h2d_table", return_value={U3080A: 6.47, U3080B: 6.47}), \
                mock.patch("flliper.srt.layers.moe.expert_offload._card_probe_width_table", return_value={U3080A: 4, U3080B: 4}), \
                mock.patch("flliper.srt.layers.moe.expert_offload._card_probe_gen_table", return_value={U3080A: 4, U3080B: 4}):
            l_rates, l_src = L.d_owned_extend_h2d(lc)
        p_rates = [c["h2d_concurrent_gbs"] for c in R.with_concurrent_h2d(_stage_a_cards(None, None, pcie_max_gen=4, pcie_max_width=16))]
        self.assertIn("STALE probe ignored", l_src)
        for a, b in zip(l_rates, p_rates):
            self.assertAlmostEqual(a, b, 3)


if __name__ == "__main__":
    unittest.main()


class R1MeasuredCapNotCompared(unittest.TestCase):
    """Review 24.10.: ``cap_gbs`` is a measured ceiling -- a new measurement is not a different machine (compare() docstring)."""

    def test_a_measured_cap_alone_is_no_change(self):
        from flliper.srt.rigmon import hardware_profile as HP
        node = {"name": "0000:01:00.0", "parent": None, "gen": 4, "width": 16, "card": None}
        saved = {"host_tree": [dict(node, cap_gbs=12.6)]}
        live = {"host_tree": [dict(node)]}
        self.assertEqual(HP._host_tree_changes(saved, live), [])
