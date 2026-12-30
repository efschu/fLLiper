"""formhp-v100-1106: the launcher's plan sees the external partners (5-card boot 230v5 refused: "FORMHP-PEER-CARDS:
4 entries for 2 partner seats" -- boot_plan_lines planned only the TP cards' NVML totals)."""
import os
import unittest
from unittest import mock

from flliper.srt.pdflip import formhp_launch as F

PEER_CARDS_230V5 = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
                    "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,vram=14500,bdf=0000:14:00.0;"
                    "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,vram=14500,"
                    "bdf=0000:11:00.0")


class _Card:
    def __init__(self, total_mib):
        self.total_mib = total_mib


REF = [_Card(32607), _Card(20480), _Card(20480)]


class TestLauncherPlansExternalPeers(unittest.TestCase):
    def test_230v5_env_plans_five_cards(self):
        env = {"FLLIPER_FORMHP_PEER_CARDS": PEER_CARDS_230V5, "FLLIPER_FORMHP_EXTERNAL_PEERS": "2"}
        with mock.patch.dict(os.environ, env):
            lines = F.boot_plan_lines(REF, F.FormHpOptions())
        txt = "\n".join(lines)
        self.assertIn("v100a", txt)
        self.assertIn("v100b", txt)

    def test_no_external_peers_unchanged(self):
        with mock.patch.dict(os.environ, {"FLLIPER_FORMHP_EXTERNAL_PEERS": "0", "FLLIPER_FORMHP_PEER_CARDS": ""}):
            lines = F.boot_plan_lines(REF, F.FormHpOptions())
        self.assertFalse(any("v100" in l for l in lines))

    def test_external_without_vram_refuses_by_name(self):
        bad = PEER_CARDS_230V5.replace(",vram=14500", "")
        env = {"FLLIPER_FORMHP_PEER_CARDS": bad, "FLLIPER_FORMHP_EXTERNAL_PEERS": "2"}
        with mock.patch.dict(os.environ, env):
            with self.assertRaisesRegex(F.FormHpRefused, "FORMHP-PEER-CARDS.*vram"):
                F.boot_plan_lines(REF, F.FormHpOptions())


class TestColdTiersOnce(unittest.TestCase):
    """230v5b refused: cold_tiers_of gave (4, 5, 5) -- the compact-row x4 V100 is a non-Marlin prefill card AND a cold seat;
    the per-layer deal then gave its block twice (numpy shape mismatch (43,) vs (0,))."""

    def test_each_cold_tier_once_x16_then_x4(self):
        from flliper.srt import formhp_topology as tp
        from flliper.srt.formhp_layer_slots import cold_tiers_of
        from flliper.srt.formhp_placement import peer_tier

        cards = tp.parse_peer_cards(PEER_CARDS_230V5, 4)
        self.assertEqual(cold_tiers_of(cards), (peer_tier(2), peer_tier(3)))

    def test_duplicate_cold_tier_refused_by_name(self):
        import numpy as np
        from flliper.srt import formhp_placement as fp

        t = fp.peer_tier(3)
        with self.assertRaisesRegex(fp.PlacementError, "name a tier twice"):
            fp.deal_placement(np.ones((2, 8)), {fp.TIER_HOST: 2, t: 2}, 8, 2, heat_source="t", cold_tiers=(t, t))


if __name__ == "__main__":
    unittest.main()
