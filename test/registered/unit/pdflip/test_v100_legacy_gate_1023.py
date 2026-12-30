"""V100 plan (plan-v100-zwei-treiber-1023.md §12, decision 23.10.): the arch gate admits sm_70 ONLY for cards the legacy node
names (FLLIPER_LEGACY_NODE_UUIDS, set by docker/v100/entrypoint.sh); the default stays a HW-ARCH refusal.  Plus the V100 links on the
host link tree (Gen3 x16 card edge under the shared Gen4 uplink).

Pure stdlib, NO GPU.  Run on the remote desk (remote_desk.sh), not on the rig.
"""

import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import card_identity as CI  # noqa: E402
from flliper.srt.pdflip import host_link_tree as H  # noqa: E402

A3080 = {"nvml_index": 1, "uuid": "GPU-3080A", "name": "NVIDIA GeForce RTX 3080", "total_mib": 20480, "cc": (8, 6)}
V100A = {"nvml_index": 0, "uuid": "GPU-V100A", "name": "Tesla V100-PCIE-16GB", "total_mib": 16384, "cc": (7, 0)}
V100B = {"nvml_index": 1, "uuid": "GPU-V100B", "name": "Tesla V100-PCIE-16GB", "total_mib": 16384, "cc": (7, 0)}
T2080 = {"nvml_index": 2, "uuid": "GPU-2080", "name": "NVIDIA GeForce RTX 2080 Ti", "total_mib": 11264, "cc": (7, 5)}


class LegacyGate(unittest.TestCase):
    def test_default_refuses_sm70(self):
        with self.assertRaises(CI.CardInventoryRefused) as cm:
            CI.arch_gate([A3080, V100A], environ={})
        msg = str(cm.exception)
        self.assertTrue(msg.startswith(CI.CODE_ARCH))
        self.assertIn("nvml0 'Tesla V100-PCIE-16GB'", msg)
        self.assertNotIn("nvml1", msg)
        self.assertIn(CI.LEGACY_NODE_ENV, msg)

    def test_named_uuid_admitted_in_the_legacy_node(self):
        CI.arch_gate([A3080, V100A, V100B], environ={CI.LEGACY_NODE_ENV: "GPU-V100A, GPU-V100B"}, legacy_here=(True, ""))

    def test_leaked_variable_on_the_host_node_is_refused(self):
        """Review 23.10. RISK: the variable leaked into the host container and the host NVML sees a V100 -> refused, the node is named"""
        with self.assertRaises(CI.CardInventoryRefused) as cm:
            CI.arch_gate([A3080, V100A], environ={CI.LEGACY_NODE_ENV: "GPU-V100A"}, legacy_here=(False, "no legacy-node marker /x"))
        self.assertIn("not the legacy node: no legacy-node marker", str(cm.exception))

    def test_a_legacy_tag_never_replaces_the_node_proof(self):
        """review 23.10. (3) V3: the tag comes from a hardware DOCUMENT (a claim); without the node proof it is refused"""
        tagged = dict(V100A, driver_domain=CI.LEGACY_DOMAIN)
        with self.assertRaises(CI.CardInventoryRefused) as cm:
            CI.arch_gate([tagged], environ={CI.LEGACY_NODE_ENV: "GPU-V100A"}, legacy_here=(False, "no legacy-node marker /x"))
        self.assertIn("not the legacy node", str(cm.exception))
        CI.arch_gate([tagged], environ={CI.LEGACY_NODE_ENV: "GPU-V100A"}, legacy_here=(True, ""))   # with the proof it passes

    def test_card_reported_by_the_host_source_never_passes(self):
        with self.assertRaises(CI.CardInventoryRefused) as cm:
            CI.arch_gate([dict(V100A, driver_domain="open-595")], environ={CI.LEGACY_NODE_ENV: "GPU-V100A"}, legacy_here=(True, ""))
        self.assertIn("reported by the open-595 NVML source", str(cm.exception))

    def test_node_probe_needs_marker_and_580_driver(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            marker, ver = os.path.join(d, "legacy-node"), os.path.join(d, "version")
            with open(ver, "w") as fh:
                fh.write("NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.196.07  Release Build\n")
            self.assertFalse(CI.legacy_node_here(marker, ver)[0])                     # no marker
            open(marker, "w").close()
            self.assertEqual(CI.legacy_node_here(marker, ver), (True, ""))
            with open(ver, "w") as fh:
                fh.write("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.58.03  Release Build\n")
            ok, why = CI.legacy_node_here(marker, ver)
            self.assertFalse(ok)
            self.assertIn("not the 580 legacy driver", why)
            self.assertFalse(CI.legacy_node_here(marker, os.path.join(d, "missing"))[0])

    def test_only_named_ones(self):
        with self.assertRaises(CI.CardInventoryRefused) as cm:
            CI.arch_gate([V100A, V100B], environ={CI.LEGACY_NODE_ENV: "GPU-V100A"}, legacy_here=(True, ""))
        self.assertIn("nvml1", str(cm.exception))
        self.assertNotIn("nvml0 ", str(cm.exception))

    def test_env_does_not_open_other_archs(self):
        """the legacy admission is for LEGACY_NODE_ARCHS only: naming a Turing card does not admit it"""
        with self.assertRaises(CI.CardInventoryRefused):
            CI.arch_gate([T2080], environ={CI.LEGACY_NODE_ENV: "GPU-2080"})

    def test_sm70_not_in_supported(self):
        """sm_70 stays out of SUPPORTED_ARCHS (no kernels in the release image); hence also not an uncalibrated arch"""
        self.assertNotIn((7, 0), CI.SUPPORTED_ARCHS)
        self.assertNotIn((7, 0), CI.UNCALIBRATED_ARCHS)

    def test_uuids_parse(self):
        self.assertEqual(CI.legacy_node_uuids({}), ())
        self.assertEqual(CI.legacy_node_uuids({CI.LEGACY_NODE_ENV: " a,,b ,"}), ("a", "b"))


#: the switch after the V100 install (lspci 23.10., read-only): uplink 0d:00.0 -> 0e:00.0 -> 10:10.0 (V100 slot #16);
#: 0e:04.0 -> 13:00.0 (V100 slot #32) and 13:10.0 (5090); 0e:08.0 -> 17:00.0/17:10.0 (3080s). V100 = PCIe Gen3 x16.
TREE5 = [
    {"name": "uplink", "parent": None, "gen": 4, "width": 16},
    {"name": "0e:00.0", "parent": "uplink", "gen": 4, "width": 16},
    {"name": "v100a", "parent": "0e:00.0", "gen": 3, "width": 16, "card": "GPU-V100A"},
    {"name": "0e:04.0", "parent": "uplink", "gen": 4, "width": 16},
    {"name": "v100b", "parent": "0e:04.0", "gen": 3, "width": 16, "card": "GPU-V100B"},
    {"name": "gpu5090", "parent": "0e:04.0", "gen": 4, "width": 16, "card": "GPU-5090"},
    {"name": "0e:08.0", "parent": "uplink", "gen": 4, "width": 16},
    {"name": "gpu3080a", "parent": "0e:08.0", "gen": 4, "width": 16, "card": "GPU-3080A"},
    {"name": "gpu3080b", "parent": "0e:08.0", "gen": 4, "width": 16, "card": "GPU-3080B"},
]


class V100LinkTree(unittest.TestCase):
    def setUp(self):
        self.t = H.from_nodes(TREE5)

    def test_v100_alone_is_gen3_bound(self):
        r = self.t.single_rates()
        gen3 = 0.985 * 16 * H.DEFAULT_LINK_EFFICIENCY
        gen4 = 1.969 * 16 * H.DEFAULT_LINK_EFFICIENCY
        self.assertAlmostEqual(r["GPU-V100A"], gen3, places=3)
        self.assertAlmostEqual(r["GPU-3080A"], gen4, places=3)

    def test_all_five_share_the_uplink(self):
        s = H.share_rates(self.t)
        cap = 1.969 * 16 * H.DEFAULT_LINK_EFFICIENCY
        self.assertLessEqual(sum(s.values()), cap + 1e-6)
        self.assertEqual(len(s), 5)

    def test_v100_slot32_shares_port_with_5090(self):
        shared = self.t.shared_nodes()
        members = {k: sorted(v) for k, v in shared.items()}
        self.assertIn("0e:04.0", members)
        self.assertEqual(members["0e:04.0"], ["GPU-5090", "GPU-V100B"])


if __name__ == "__main__":
    unittest.main()
