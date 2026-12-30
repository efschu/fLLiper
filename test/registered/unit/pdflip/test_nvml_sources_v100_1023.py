"""V100 plan section 12: one inventory from the host NVML (595) and the legacy node NVML (580); both forms (TP5 with the 5090,
TP4 without it); routes between ranks.  Pure stdlib, NO GPU.  Run on the remote desk."""

import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import nvml_sources as N  # noqa: E402

HOST = [{"uuid": "GPU-5090", "name": "NVIDIA GeForce RTX 5090", "cc": (12, 0), "total_mib": 32607},
        {"uuid": "GPU-3080A", "name": "NVIDIA GeForce RTX 3080", "cc": (8, 6), "total_mib": 20480},
        {"uuid": "GPU-3080B", "name": "NVIDIA GeForce RTX 3080", "cc": (8, 6), "total_mib": 20480}]
LEG = [{"uuid": "GPU-V100A", "name": "Tesla V100-PCIE-16GB", "cc": (7, 0), "total_mib": 16384},
       {"uuid": "GPU-V100B", "name": "Tesla V100-PCIE-16GB", "cc": (7, 0), "total_mib": 16384}]


class Merge(unittest.TestCase):
    def test_five_ranks_nodes_contiguous(self):
        inv = N.merge(HOST, LEG)
        self.assertEqual([c.rank for c in inv], [0, 1, 2, 3, 4])
        self.assertEqual([c.node for c in inv], [0, 0, 0, 1, 1])
        self.assertEqual([c.domain for c in inv], [N.DOMAIN_OPEN] * 3 + [N.DOMAIN_LEGACY] * 2)
        self.assertEqual(N.legacy_node_uuids(inv), "GPU-V100A,GPU-V100B")

    def test_forms_with_and_without_seat(self):
        f = N.forms(HOST, LEG, seat_uuid="GPU-5090")
        self.assertEqual(sorted(f), ["tp4", "tp5"])
        self.assertEqual([c.uuid for c in f["tp4"]], ["GPU-3080A", "GPU-3080B", "GPU-V100A", "GPU-V100B"])
        self.assertEqual([c.rank for c in f["tp4"]], [0, 1, 2, 3])
        self.assertEqual(len(f["tp5"]), 5)
        self.assertEqual(sorted(N.forms(HOST, LEG, seat_uuid=None)), ["tp5"])

    def test_unknown_seat_uuid_is_a_named_error(self):
        """Review 23.10. BUG: forms(HOST3, LEG2, "GPU-509X") gave tp4 with all 5 cards, the seat card included"""
        with self.assertRaises(N.InventoryError) as cm:
            N.forms(HOST, LEG, seat_uuid="GPU-509X")
        self.assertIn("GPU-509X", str(cm.exception))
        with self.assertRaises(N.InventoryError):
            N.merge(HOST, LEG, seat_uuids=["GPU-509X"])

    def test_seat_card_never_in_the_form_without_it(self):
        for seat in ("GPU-5090", "GPU-3080B", "GPU-V100A"):
            f = N.forms(HOST, LEG, seat_uuid=seat)
            self.assertNotIn(seat, [c.uuid for c in f["tp4"]])
            self.assertEqual(len(f["tp4"]), 4)
            self.assertIn(seat, [c.uuid for c in f["tp5"]])

    def test_missing_fields_are_named(self):
        for key in ("total_mib", "uuid", "cc"):
            bad = [dict(HOST[0])] + HOST[1:]
            bad[0].pop(key)
            with self.assertRaises(N.InventoryError) as cm:
                N.merge(bad, LEG)
            self.assertIn("has no %s" % key, str(cm.exception))

    def test_duplicate_uuid_refused(self):
        with self.assertRaises(N.InventoryError):
            N.merge(HOST, LEG + [dict(HOST[1])])

    def test_wrong_source_refused(self):
        with self.assertRaises(N.InventoryError) as cm:
            N.merge(HOST + [LEG[0]], [])
        self.assertIn("legacy", str(cm.exception))
        with self.assertRaises(N.InventoryError):
            N.merge(HOST[:2], [HOST[2]])

    def test_routes(self):
        inv = N.merge(HOST, LEG)
        self.assertEqual(N.peer_route(inv[1], inv[2]), "barlink-bar1")
        self.assertEqual(N.peer_route(inv[3], inv[4]), "cuda-p2p")
        self.assertEqual(N.peer_route(inv[1], inv[3]), "barlink-cross-driver")
        self.assertEqual(N.peer_route(inv[4], inv[0]), "barlink-cross-driver")


if __name__ == "__main__":
    unittest.main()
