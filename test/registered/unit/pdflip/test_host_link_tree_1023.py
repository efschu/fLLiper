"""Decision 23.10. (decision): the host->card link is a TREE with a shared ceiling (CPU root -> ONE Gen4 x16 uplink -> switch -> port -> card;
the two RTX 3080 share one downstream port), not a per-card nominal x16 or a single-card probe.  ``pdflip/host_link_tree.py`` + its three consumers
(``propose_rules.link_rate`` / ``with_concurrent_h2d``, ``launcher.d_owned_extend_h2d``, the replay rows of ``propose_oracle``).

Pure stdlib + the launcher import for the consumer tests; NO GPU.  Run on the remote desk (remote_desk.sh), not on the rig.
"""

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import host_link_tree as H  # noqa: E402

U5090, U3080A, U3080B = "GPU-5090", "GPU-3080A", "GPU-3080B"
#: a machine with a switch (lspci): CPU root port -> uplink of the switch -> one port (5090) / another one -> two more ports (the two 3080); all Gen4 x16
RIG = [
    {"name": "uplink", "parent": None, "gen": 4, "width": 16},
    {"name": "port5090", "parent": "uplink", "gen": 4, "width": 16},
    {"name": "gpu5090", "parent": "port5090", "gen": 4, "width": 16, "card": U5090},
    {"name": "port3080", "parent": "uplink", "gen": 4, "width": 16},
    {"name": "gpu3080a", "parent": "port3080", "gen": 4, "width": 16, "card": U3080A},
    {"name": "gpu3080b", "parent": "port3080", "gen": 4, "width": 16, "card": U3080B},
]
CAP = 1.969 * 16 * H.DEFAULT_LINK_EFFICIENCY          # 25.2 GB/s


def tree(doc=RIG):
    return H.from_nodes(doc)


class Tree(unittest.TestCase):
    def test_capacity_is_gen_x_width_x_efficiency_and_a_measured_cap_wins(self):
        t = tree()
        self.assertAlmostEqual(t.nodes["uplink"].cap_gbs, CAP, 3)
        self.assertAlmostEqual(CAP, 25.2, 1)                                 # the ~25 GB/s of the rig owner
        t2 = H.from_nodes([dict(RIG[0], cap_gbs=22.0)] + RIG[1:])
        self.assertEqual(t2.nodes["uplink"].cap_gbs, 22.0)

    def test_single_rates_and_the_contention_points(self):
        t = tree()
        for u in (U5090, U3080A, U3080B):
            self.assertAlmostEqual(t.single_rates()[u], CAP, 3)
        shared = t.shared_nodes()
        self.assertEqual(sorted(shared["uplink"]), sorted([U5090, U3080A, U3080B]))
        self.assertEqual(sorted(shared["port3080"]), sorted([U3080A, U3080B]))
        self.assertNotIn("port5090", shared)                                 # the 5090 has its port alone

    def test_a_bad_tree_is_refused(self):
        with self.assertRaises(ValueError):
            H.from_nodes([{"name": "a", "parent": "nowhere", "gen": 4, "width": 16}])
        with self.assertRaises(ValueError):
            H.from_nodes([{"name": "a", "parent": None, "gen": 4, "width": 16}, {"name": "a", "parent": None, "gen": 4, "width": 16}])


class FairShare(unittest.TestCase):
    def test_all_three_copying_share_the_uplink(self):
        r = H.share_rates(tree())
        for u in (U5090, U3080A, U3080B):
            self.assertAlmostEqual(r[u], CAP / 3, 3)                         # 8.4 GB/s each: the uplink, not the port, binds
        self.assertAlmostEqual(sum(r.values()), CAP, 3)

    def test_the_two_3080_alone_split_their_port(self):
        r = H.share_rates(tree(), [U3080A, U3080B])
        self.assertAlmostEqual(r[U3080A], CAP / 2, 3)
        self.assertAlmostEqual(r[U3080B], CAP / 2, 3)

    def test_a_card_alone_gets_the_full_path(self):
        self.assertAlmostEqual(H.share_rates(tree(), [U3080A])[U3080A], CAP, 3)

    def test_a_slow_card_gives_the_rest_to_the_others(self):                # progressive filling: demand 6.47 frees uplink capacity
        r = H.share_rates(tree(), demand={U3080B: 6.47})
        self.assertAlmostEqual(r[U3080B], 6.47, 3)
        self.assertAlmostEqual(r[U5090], (CAP - 6.47) / 2, 3)
        self.assertAlmostEqual(r[U3080A], (CAP - 6.47) / 2, 3)

    def test_a_demand_under_the_share_is_kept(self):
        r = H.share_rates(tree(), demand={U5090: 3.0})
        self.assertAlmostEqual(r[U5090], 3.0, 3)
        self.assertAlmostEqual(r[U3080A], (CAP - 3.0) / 2, 3)

    def test_a_card_with_no_capacity_anywhere_is_unknown_never_invented(self):
        t = H.from_nodes([{"name": "x", "parent": None, "gen": None, "width": None, "card": "GPU-X"}])
        self.assertEqual(H.share_rates(t), {})

    def test_the_measured_pair_sum_of_the_3080_is_the_port_ceiling(self):
        """Boot 1023_201915: 15.11 + 9.22 = 24.3 GB/s of the two 3080 -- the shared port (25.2) is binding when they copy together; max-min says 12.6 each,
        the measured split is 62:38 (arbitration is not fair); the SUM is what the tree must hold."""
        self.assertAlmostEqual(15.11 + 9.22, 24.33, 2)
        self.assertLessEqual(15.11 + 9.22, CAP + 1e-9)
        self.assertGreater((15.11 + 9.22) / CAP, 0.95)


class Bursts(unittest.TestCase):
    def test_a_burst_finishes_by_the_uplink_ceiling(self):
        gb = {U5090: 8.44, U3080A: 6.15, U3080B: 2.89}                       # rows x 2.53 MB of the S54 extend of boot 201915 (3337/2432/1144 rows)
        done = H.completion_times(tree(), gb)
        self.assertGreaterEqual(max(done.values()), sum(gb.values()) / CAP - 1e-6)     # nobody beats total bytes over the uplink
        self.assertAlmostEqual(max(done.values()), sum(gb.values()) / CAP, 3)          # work-conserving: the last one ends exactly there
        self.assertLess(done[U3080B], done[U3080A])                           # the smaller burst finishes first
        # the per-card model prices each rank alone at the card's own rate: faster than the tree for every card with real work
        self.assertGreater(done[U5090], gb[U5090] / CAP)

    def test_alone_equals_bytes_over_rate(self):
        self.assertAlmostEqual(H.completion_times(tree(), {U3080A: 5.04})[U3080A], 5.04 / CAP, 3)

    def test_duty_rates_between_the_two_bounds(self):
        sync, alone = H.synchronous_rates(tree()), tree().single_rates()
        self.assertEqual(H.duty_rates(tree(), 1.0), sync)
        for u in alone:
            self.assertAlmostEqual(H.duty_rates(tree(), 0.0)[u], alone[u], 6)
            self.assertAlmostEqual(H.duty_rates(tree(), 0.5)[u], 0.5 * (alone[u] + sync[u]), 6)
        with self.assertRaises(ValueError):
            H.duty_rates(tree(), 1.5)


class Sysfs(unittest.TestCase):
    """A fake /sys/bus/pci/devices with the rig's chain, symlinked like the kernel does."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="pcitree_")
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        base = os.path.join(self.tmp, "devices", "pci0000:00")
        chain_5090 = ["0000:00:03.1", "0000:0d:00.0", "0000:0e:04.0", "0000:15:00.0"]
        chain_a = ["0000:00:03.1", "0000:0d:00.0", "0000:0e:08.0", "0000:17:00.0", "0000:18:00.0"]
        chain_b = ["0000:00:03.1", "0000:0d:00.0", "0000:0e:08.0", "0000:17:10.0", "0000:19:00.0"]
        self.sys = os.path.join(self.tmp, "bus", "pci", "devices")
        os.makedirs(self.sys)
        for chain in (chain_5090, chain_a, chain_b):
            d = base
            for bdf in chain:
                d = os.path.join(d, bdf)
                os.makedirs(d, exist_ok=True)
                # the CURRENT link of an idle box is Gen1 (2.5 GT/s): the tree must NOT read it (review 23.10. (3) P3b); the capability is Gen4 x16,
                # the 5090 itself can Gen5 (32 GT/s) but its port only Gen4 -> the link trains Gen4
                with open(os.path.join(d, "current_link_speed"), "w") as fh:
                    fh.write("2.5 GT/s PCIe\n")
                with open(os.path.join(d, "current_link_width"), "w") as fh:
                    fh.write("16\n")
                with open(os.path.join(d, "max_link_speed"), "w") as fh:
                    fh.write(("32.0 GT/s PCIe" if bdf == "0000:15:00.0" else "16.0 GT/s PCIe") + "\n")
                with open(os.path.join(d, "max_link_width"), "w") as fh:
                    fh.write("16\n")
            link = os.path.join(self.sys, chain[-1])
            if not os.path.lexists(link):
                os.symlink(d, link)
        # sysfs files of the intermediate bridges are read by name under the device dir the symlink does NOT contain: mirror them flat
        for root, dirs, files in os.walk(base):
            bdf = os.path.basename(root)
            if bdf.count(":") == 2 and not os.path.lexists(os.path.join(self.sys, bdf)):
                os.symlink(root, os.path.join(self.sys, bdf))

    def test_the_tree_of_the_box_has_the_shared_uplink_and_the_shared_port(self):
        t = H.build_from_sysfs({U5090: "0000:15:00.0", U3080A: "0000:18:00.0", U3080B: "0000:19:00.0"}, sysfs=self.sys)
        self.assertIsNotNone(t)
        shared = t.shared_nodes()
        self.assertEqual(sorted(shared["0000:0d:00.0"]), sorted([U5090, U3080A, U3080B]))
        self.assertEqual(sorted(shared["0000:0e:08.0"]), sorted([U3080A, U3080B]))
        self.assertNotIn("0000:0e:04.0", shared)
        r = H.share_rates(t)
        for u in r:
            self.assertAlmostEqual(r[u], CAP / 3, 3)

    def test_a_card_that_is_not_in_sysfs_gives_no_tree(self):
        self.assertIsNone(H.build_from_sysfs({U5090: "0000:ff:00.0"}, sysfs=self.sys))

    def test_a_bus_id_without_the_domain_is_read(self):
        t = H.build_from_sysfs({U5090: "15:00.0"}, sysfs=self.sys)
        self.assertIsNotNone(t)

    def test_the_nvml_bus_id_form_is_read(self):
        """Review 23.10. (3) P3a: NVML prints ``00000000:15:00.0`` (8-digit domain); before, the lookup missed and the live tree was None"""
        t = H.build_from_sysfs({U5090: "00000000:15:00.0", U3080A: "00000000:18:00.0", U3080B: "00000000:19:00.0"}, sysfs=self.sys)
        self.assertIsNotNone(t)
        r = H.share_rates(t)
        for u in r:
            self.assertAlmostEqual(r[u], CAP / 3, 3)                          # Gen4 caps from max_link_*, not the idle Gen1 current link
        self.assertEqual(H.trainable_link("00000000:15:00.0", sysfs=self.sys), (4, 16))   # 5090 Gen5 under a Gen4 port

    def test_the_hardware_profile_carries_the_tree(self):
        """review 23.10. (3) P3 / live probe: the planner page priced no tree because the hardware profile never carried ``host_tree``; the profile
        builder writes it from sysfs for a LIVE NVML read (NVML bus-id form), an injected card list stays byte-identical"""
        from flliper.srt.rigmon import hardware_profile as HPF

        rows = [{"uuid": u, "pci_bus_id": b} for u, b in ((U5090, "00000000:15:00.0"), (U3080A, "00000000:18:00.0"), (U3080B, "00000000:19:00.0"))]
        nodes = HPF.host_tree_of(rows, sysfs=self.sys)
        self.assertIsNotNone(nodes)
        self.assertEqual(sorted(n["card"] for n in nodes if n.get("card")), sorted([U5090, U3080A, U3080B]))
        self.assertTrue(all(n["gen"] == 4 and n["width"] == 16 for n in nodes))          # max_link (trainable), not the idle Gen1 current link
        r = H.share_rates(H.from_nodes(nodes))
        for u in r:
            self.assertAlmostEqual(r[u], CAP / 3, 3)
        self.assertIsNone(HPF.host_tree_of([dict(rows[0], pci_bus_id=None)] + rows[1:], sysfs=self.sys))
        self.assertEqual(H.build_from_sysfs({r["uuid"]: r["pci_bus_id"] for r in rows}, sysfs=self.sys).single_rates(),
                         H.from_nodes(nodes).single_rates())                                # one reader, two forms

    def test_bus_id_normalisation(self):
        self.assertEqual(H.norm_bus_id("00000000:0A:00.0"), "0000:0a:00.0")
        self.assertEqual(H.norm_bus_id("00000000:15:00.0"), "0000:15:00.0")
        self.assertEqual(H.norm_bus_id("0000:15:00.0"), "0000:15:00.0")
        self.assertEqual(H.norm_bus_id("15:00.0"), "0000:15:00.0")
        self.assertEqual(H.norm_bus_id(""), "")

    def test_the_launcher_reads_the_live_tree_without_a_mock(self):
        """``launcher._host_link_tree_for`` live (no replay) with NVML's bus-id form against a fake sysfs: the tree is built, not None"""
        import types
        from flliper.srt.pdflip import launcher as L

        devs = [types.SimpleNamespace(uuid=u, pci_bus_id=b) for u, b in
                ((U5090, "00000000:15:00.0"), (U3080A, "00000000:18:00.0"), (U3080B, "00000000:19:00.0"))]
        cards = [types_card(i, u, 16) for i, u in enumerate((U5090, U3080A, U3080B))]
        with mock.patch.object(H, "SYSFS_PCI", self.sys), \
                mock.patch.object(L.nvml_registry, "replay_armed", return_value=False), \
                mock.patch.object(L.nvml_registry, "list_devices", return_value=devs):
            t = L._host_link_tree_for(cards)
        self.assertIsNotNone(t)
        self.assertEqual(sorted(t.shared_nodes()["0000:0d:00.0"]), sorted([U5090, U3080A, U3080B]))


class Peer(unittest.TestCase):
    def test_without_a_replica_no_peer_serves_the_miss(self):
        c = H.miss_source_costs(2_650_000, 8.4, 20.0, replica=False)
        self.assertEqual((c["cheaper"], c["peer_ms"], c["peer_saves_ms"]), ("host", None, 0.0))

    def test_a_replica_over_the_switch_is_cheaper_than_the_shared_host_link(self):
        c = H.miss_source_costs(2_650_000, 8.4, 20.0, replica=True)
        self.assertEqual(c["cheaper"], "peer")
        self.assertAlmostEqual(c["host_ms"], 2_650_000 / 8.4e9 * 1e3, 6)
        self.assertGreater(c["peer_saves_ms"], 0)

    def test_a_peer_slower_than_the_host_is_not_chosen(self):
        self.assertEqual(H.miss_source_costs(2_650_000, 15.0, 6.5, replica=True)["cheaper"], "host")


class ProbeAge(unittest.TestCase):
    def test_a_probe_at_another_width_is_stale(self):
        self.assertFalse(H.probe_is_current({"pcie_gen_cur": 4, "pcie_width_cur": 4}, 4, 16))
        self.assertTrue(H.probe_is_current({"pcie_gen_cur": 4, "pcie_width_cur": 16}, 4, 16))
        self.assertFalse(H.probe_is_current({}, 4, 16))                      # unknown age is not current


class ProbeVerdict(unittest.TestCase):
    """Review hostlinktree 23.10.: (a) generation AND width, (b) an entry without width is accepted and named, (c) the yardstick is the
    trainable link (card max AND the port above), not NVML's current link of an idle card."""

    def test_generation_mismatch_is_stale(self):
        self.assertEqual(H.probe_link_verdict(5, 16, 4, 16), ("stale", "probe gen5 vs link gen4"))   # optimistic before: width alone passed
        self.assertEqual(H.probe_link_verdict(4, 16, 4, 16)[0], "current")
        self.assertEqual(H.probe_link_verdict(None, 16, 4, 16)[0], "current")                      # gen unknown in the probe: width decides
        self.assertEqual(H.probe_link_verdict(4, 8, 4, 16), ("stale", "probe x8 vs link x16"))

    def test_entry_without_width_is_accepted_and_named(self):
        self.assertEqual(H.probe_link_verdict(4, None, 4, 16), ("unknown", "width unknown, accepted"))
        self.assertEqual(H.probe_link_verdict(4, 16, None, None), ("unknown", "link now unknown, accepted"))

    def test_trainable_link_is_card_max_and_parent_port(self):
        with tempfile.TemporaryDirectory() as d:
            port = os.path.join(d, "pci0000:00", "0000:0e:08.0")
            card = os.path.join(port, "0000:17:00.0")
            os.makedirs(card)
            for path, speed, width in ((port, "8.0 GT/s PCIe", "8"), (card, "16.0 GT/s PCIe", "16")):
                with open(os.path.join(path, "max_link_speed"), "w") as fh:
                    fh.write(speed + "\n")
                with open(os.path.join(path, "max_link_width"), "w") as fh:
                    fh.write(width + "\n")
            devs = os.path.join(d, "devices")
            os.makedirs(devs)
            os.symlink(card, os.path.join(devs, "0000:17:00.0"))
            self.assertEqual(H.trainable_link("0000:17:00.0", sysfs=devs), (3, 8))          # the port caps a x16 Gen4 card at Gen3 x8
            self.assertEqual(H.trainable_link("17:00.0", 4, 16, sysfs=devs), (3, 8))       # NVML maximum given: still capped by the port
            self.assertEqual(H.trainable_link("0000:99:00.0", 4, 16, sysfs=devs), (4, 16))  # no sysfs entry: the NVML maximum stands
            self.assertEqual(H.trainable_link("", sysfs=devs), (None, None))


class Consumers(unittest.TestCase):
    def test_link_rate_prefers_the_concurrent_share_over_nominal_and_probe(self):
        from flliper.srt.pdflip import propose_rules as R

        base = {"uuid": U3080A, "h2d_gbs": 6.47, "pcie_max_gen": 4, "pcie_max_width": 16}
        self.assertEqual(R.link_rate(base)[0], 6.47)                         # the old behaviour is unchanged without a tree
        r, src = R.link_rate(dict(base, h2d_concurrent_gbs=8.4, h2d_concurrent_src="tree"))
        self.assertEqual((r, src), (8.4, "tree"))

    def test_with_concurrent_h2d_prices_the_selected_cards_only(self):
        from flliper.srt.pdflip import propose_rules as R

        cards = [{"uuid": u, "host_tree": RIG} for u in (U3080A, U3080B)]
        out = R.with_concurrent_h2d(cards)
        # review 23.10. (3) P3c: the same rule as the launcher -- a measured h2d is the card's own ceiling, the rest of the port goes to the other card
        meas = R.with_concurrent_h2d([dict(cards[0], h2d_gbs=6.47), cards[1]])
        self.assertAlmostEqual(meas[0]["h2d_concurrent_gbs"], 6.47, 3)
        self.assertAlmostEqual(meas[1]["h2d_concurrent_gbs"], CAP - 6.47, 3)
        self.assertIn("own ceiling", meas[0]["h2d_concurrent_src"])
        for c in out:
            self.assertAlmostEqual(c["h2d_concurrent_gbs"], CAP / 2, 3)      # two 3080: the port, 12.6 each
            self.assertIn("unverified", c["h2d_concurrent_src"])
        three = R.with_concurrent_h2d([{"uuid": u, "host_tree": RIG} for u in (U5090, U3080A, U3080B)])
        self.assertAlmostEqual(three[0]["h2d_concurrent_gbs"], CAP / 3, 3)
        plain = [{"uuid": U3080A}, {"uuid": U3080B, "host_tree": RIG}]       # one card without a tree: nothing is invented
        self.assertEqual(R.with_concurrent_h2d(plain), plain)

    def test_stage_a_ignores_a_stale_probe_like_the_launcher(self):
        """The 06.10. probe (x8/x8/x4 before the switch) is no ceiling against today's x16 tree: every card gets its fair share,
        the source says so; a CURRENT probe (read at x16) stays the card's own ceiling; a probe without a recorded link is accepted (as before)"""
        from flliper.srt.pdflip import propose_rules as R

        old = [{"uuid": U5090, "host_tree": RIG, "h2d_gbs": 14.42, "h2d_probe_gen": 4, "h2d_probe_width": 8},
               {"uuid": U3080A, "host_tree": RIG, "h2d_gbs": 13.40, "h2d_probe_gen": 4, "h2d_probe_width": 8},
               {"uuid": U3080B, "host_tree": RIG, "h2d_gbs": 6.47, "h2d_probe_gen": 4, "h2d_probe_width": 4}]
        out = R.with_concurrent_h2d(old)
        for c in out:
            self.assertAlmostEqual(c["h2d_concurrent_gbs"], CAP / 3, 3)                       # 8.40 each: no stale probe caps a card
            self.assertNotIn("own ceiling", c["h2d_concurrent_src"])
        self.assertIn("probe stale (probe x4 vs link x16) ignored", out[2]["h2d_concurrent_src"])
        self.assertIn("probe stale (probe x8 vs link x16) ignored", out[0]["h2d_concurrent_src"])
        # the 3080 that the stale x4 probe priced at 6.47 now gets the share; a CURRENT x16 probe of 6.47 would still be its ceiling (then 9.37 for the others)
        cur = [dict(old[0], h2d_probe_width=16), dict(old[1], h2d_probe_width=16), dict(old[2], h2d_probe_width=16)]
        out2 = R.with_concurrent_h2d(cur)
        self.assertAlmostEqual(out2[2]["h2d_concurrent_gbs"], 6.47, 3)
        self.assertAlmostEqual(out2[0]["h2d_concurrent_gbs"], (CAP - 6.47) / 2, 3)          # 9.37
        self.assertNotIn("stale", out2[2]["h2d_concurrent_src"])
        unknown = [{k: v for k, v in c.items() if not k.startswith("h2d_probe_")} for c in old]
        out3 = R.with_concurrent_h2d(unknown)                                                   # no recorded link: accepted, as before
        self.assertAlmostEqual(out3[2]["h2d_concurrent_gbs"], 6.47, 3)
        self.assertIn("own ceiling", out3[2]["h2d_concurrent_src"])

    def test_the_hardware_profile_hands_the_probe_link_to_stage_a(self):
        from flliper.srt.pdflip import propose as P

        hw = {"schema": "flliper.hardware/1", "host_tree": RIG, "cards": [
            {"nvml_index": 0, "uuid": U3080B, "name": "NVIDIA GeForce RTX 3080", "vram_total_mib": {"v": 20480}, "cc": [8, 6], "pcie": {},
             "h2d": {"gbs": {"v": 6.47}}, "link": {"gen_cur": {"v": 4}, "width_cur": {"v": 4}}},
            {"nvml_index": 1, "uuid": U3080A, "name": "NVIDIA GeForce RTX 3080", "vram_total_mib": {"v": 20480}, "cc": [8, 6], "pcie": {}}]}
        cards = P.cards_from_hardware(hw)
        self.assertEqual((cards[0]["h2d_probe_gen"], cards[0]["h2d_probe_width"]), (4, 4))
        self.assertNotIn("h2d_probe_width", cards[1])                                          # no probe, no probe link

    def test_equal_shared_links_make_equal_spill_weights(self):
        """The spill of Form A is split by the link weights: two cards with the same share get the same weight (ratio 1.0)."""
        from flliper.srt.pdflip import propose_rules as R

        out = R.with_concurrent_h2d([{"uuid": u, "host_tree": RIG} for u in (U3080A, U3080B)])
        a, b = (R.link_rate(c)[0] for c in out)
        self.assertEqual(a, b)

    def test_the_hardware_profile_tree_reaches_the_cards_and_the_replay_rows(self):
        from flliper.srt.pdflip import propose as P
        from flliper.srt.pdflip import propose_oracle as O

        hw = {"schema": "flliper.hardware/1", "host_tree": RIG, "cards": [
            {"nvml_index": i, "uuid": u, "name": "NVIDIA GeForce RTX 3080", "vram_total_mib": {"v": 20480}, "cc": [8, 6], "pcie": {}}
            for i, u in enumerate((U3080A, U3080B))]}
        cards = P.cards_from_hardware(hw)
        self.assertTrue(all(c["host_tree"] == RIG for c in cards))
        rows = O.replay_from_hardware_profile(hw)
        self.assertTrue(all(r["host_tree"] == RIG for r in rows))
        no_tree = P.cards_from_hardware({k: v for k, v in hw.items() if k != "host_tree"})
        self.assertFalse(any("host_tree" in c for c in no_tree))

    def test_the_launcher_prices_the_extend_term_at_the_concurrent_share_and_ignores_a_stale_probe(self):
        from flliper.srt.pdflip import launcher as L

        card = lambda i, u, w: types_card(i, u, w)                           # noqa: E731
        cards = [card(0, U5090, 16), card(1, U3080A, 16), card(2, U3080B, 16)]
        probe = {U5090: 14.42, U3080A: 13.40, U3080B: 6.47}
        widths_old = {U5090: 8, U3080A: 8, U3080B: 4}                          # the 06.10. probe: the x4/x8 era
        with mock.patch.object(L, "_host_link_tree_for", return_value=tree()), \
                mock.patch("flliper.srt.layers.moe.expert_offload._card_probe_h2d_table", return_value=probe), \
                mock.patch("flliper.srt.layers.moe.expert_offload._card_probe_width_table", return_value=widths_old):
            rates, src = L.d_owned_extend_h2d(cards)
        for r in rates:
            self.assertAlmostEqual(r, CAP / 3, 3)                              # all three at the shared share, the stale probe is not the ceiling
        self.assertIn("STALE probe ignored", src)
        self.assertIn("unverified", src)
        widths_now = {U5090: 16, U3080A: 16, U3080B: 16}
        with mock.patch.object(L, "_host_link_tree_for", return_value=tree()), \
                mock.patch("flliper.srt.layers.moe.expert_offload._card_probe_h2d_table", return_value=probe), \
                mock.patch("flliper.srt.layers.moe.expert_offload._card_probe_width_table", return_value=widths_now):
            rates, src = L.d_owned_extend_h2d(cards)
        self.assertAlmostEqual(rates[2], 6.47, 3)                              # a CURRENT probe is the card's own ceiling
        self.assertAlmostEqual(rates[0], (CAP - 6.47) / 2, 3)
        self.assertNotIn("STALE", src)

    def test_an_idle_downtrained_card_keeps_a_valid_probe_and_a_widthless_probe_is_named(self):
        """(c) NVML current x1 (idle) but the card trains x16: the x16 probe is VALID; (a) a Gen5 probe on that Gen4 card is STALE; (b) an entry
        without width is accepted and named in the source line."""
        from flliper.srt.pdflip import launcher as L

        idle = [L.Card(nvml_index=i, uuid=u, name="X", total_mib=20480, pcie_cur_width=1, pcie_max_gen=4, pcie_max_width=16)
                for i, u in enumerate((U5090, U3080A, U3080B))]
        probe = {U5090: 14.0, U3080A: 13.0, U3080B: 6.0}
        with mock.patch.object(L, "_host_link_tree_for", return_value=tree()), \
                mock.patch.object(L.nvml_registry, "replay_armed", return_value=True), \
                mock.patch("flliper.srt.layers.moe.expert_offload._card_probe_h2d_table", return_value=probe), \
                mock.patch("flliper.srt.layers.moe.expert_offload._card_probe_width_table", return_value={U5090: 16, U3080A: 16}), \
                mock.patch("flliper.srt.layers.moe.expert_offload._card_probe_gen_table", return_value={U5090: 5, U3080A: 4}):
            rates, src = L.d_owned_extend_h2d(idle)
        self.assertIn("STALE probe ignored (nvml0 probe gen5 vs link gen4)", src)            # (a)
        self.assertNotIn("nvml1 probe x16", src)                                              # (c): x16 probe vs idle x1 is NOT stale
        self.assertIn("probe nvml2 width unknown, accepted", src)                             # (b)
        self.assertAlmostEqual(rates[2], 6.0, 3)                                              # the accepted widthless probe is the card's ceiling

    def test_without_a_tree_the_launcher_keeps_the_probe(self):
        from flliper.srt.pdflip import launcher as L

        cards = [types_card(0, U5090, 16), types_card(1, U3080A, 16)]
        probe = {U5090: 14.42, U3080A: 13.40}
        with mock.patch.object(L, "_host_link_tree_for", return_value=None), \
                mock.patch("flliper.srt.layers.moe.expert_offload._card_probe_h2d_table", return_value=probe):
            rates, src = L.d_owned_extend_h2d(cards)
        self.assertEqual(rates, [14.42, 13.40])
        self.assertTrue(src.startswith("Kartenprobe H2D GB/s"))
        with mock.patch.object(L, "_host_link_tree_for", return_value=None), \
                mock.patch("flliper.srt.layers.moe.expert_offload._card_probe_h2d_table", return_value={U5090: 1.0}):
            self.assertIsNone(L.d_owned_extend_h2d(cards)[0])


def types_card(i, uuid, width):
    from flliper.srt.pdflip import launcher as L

    return L.Card(nvml_index=i, uuid=uuid, name="X", total_mib=20480, pcie_cur_width=width)


if __name__ == "__main__":
    unittest.main()
