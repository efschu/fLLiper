# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 (S5b): boot plan, Python side modules, lane P seats and the detach board for N partner cards.

N=2 byte-identical: ``formhp_npeer_golden2_1106.golden2_snapshot`` (boot plan with a slot override, swap cascade rule +
inversions + directions, WP12 swap tables, cold-wave links, place cost, zero-copy cost model + line, graph clock segments /
legs, KV-elastic ladder, 3-chunk exchange sum) equals its output on 87557879e, frozen below. N=4: 2x 3080, V100 x16, V100 x4
(prefill=False), both V100 swaps=False lane_d=False pull=False.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import formhp_npeer_golden2_1106 as golden2
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_detach as fd
from flliper.srt import formhp_placement as fp
from flliper.srt import formhp_topology as topo
from flliper.srt.layers.moe import expert_heat_migration as ehm
from flliper.srt.layers.moe import formhp_cold_waves as cw
from flliper.srt.layers.moe import formhp_lane as fl
from flliper.srt.layers.moe import formhp_place_cost as plc
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_swaps as sw
from flliper.srt.layers.moe import formhp_zc as zc
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2, FormhpPeerDeadline, FormhpShapeMismatch

#: golden2_snapshot() on 87557879e (S5 HEAD before S5b), CPU, build machine 06.11.
#: re-taken 06.11. on the line HEAD 290d19f43 (desk/formhp-b230-1101, without this branch): the same 127 keys, unchanged
GOLDEN_87557879E_JSON = (
    '{"boot_plan": {"cap_role": [null, null, null], "capacity": {"0": 120, "1": 130, "2": 128, "3": 134}, "roles": '
    '["host", "peer1", "peer2"], "tables": "46c9880f67bb8756dfada816", "tier_of_role": {"host": 0, "peer1": 1, "pee'
    'r2": 2}}, "cascade": {"dirs": {"cpu>host": 0, "cpu>peer1": 1, "cpu>peer2": 0, "host>cpu": 0, "host>peer1": 0, '
    '"host>peer2": 0, "peer1>cpu": 0, "peer1>host": 1, "peer2>cpu": 1, "peer2>host": 0}, "inv0": [50, 44], "inv1": '
    '[49, 45], "inv2": [49, 45], "inv_all": [196, 177], "lfu0": "[(\'TieredSwap\', 63.209617142638656, \'TieredSwap(pr'
    "omote=54, demote=44, promote_from=3, demote_from=0, gain=63.209617142638656)'), ('TieredSwap', 42.001934158795"
    "22, 'TieredSwap(promote=62, demote=27, promote_from=3, demote_from=0, gain=42.00193415879522)'), ('SwapChain',"
    " 37.51328645539139, 'SwapChain(hops=(TieredSwap(promote=20, demote=53, promote_from=3, demote_from=0, gain=37."
    '51328645539139), TieredSwap(promote=53, demote=21, promote_from=3, demote_from=2, gain=3.300327668670292)), ga'
    "in=37.51328645539139)'), ('SwapChain', 35.491826651651245, 'SwapChain(hops=(TieredSwap(promote=42, demote=45, "
    'promote_from=3, demote_from=0, gain=35.491826651651245), TieredSwap(promote=45, demote=46, promote_from=3, dem'
    "ote_from=2, gain=4.717506361554383)), gain=35.491826651651245)'), ('SwapChain', 30.67336526589896, 'SwapChain("
    'hops=(TieredSwap(promote=15, demote=6, promote_from=3, demote_from=0, gain=30.67336526589896), TieredSwap(prom'
    "ote=6, demote=12, promote_from=3, demote_from=2, gain=4.473811627341195)), gain=30.67336526589896)'), ('SwapCh"
    "ain', 27.183079836954114, 'SwapChain(hops=(TieredSwap(promote=0, demote=58, promote_from=3, demote_from=0, gai"
    'n=27.183079836954114), TieredSwap(promote=58, demote=24, promote_from=3, demote_from=2, gain=5.779663376100777'
    ")), gain=27.183079836954114)'), ('SwapChain', 18.892484875482104, 'SwapChain(hops=(TieredSwap(promote=28, demo"
    'te=63, promote_from=3, demote_from=0, gain=18.892484875482104), TieredSwap(promote=63, demote=18, promote_from'
    "=3, demote_from=2, gain=6.213040806735904)), gain=18.892484875482104)'), ('SwapChain', 6.5628075021176535, 'Sw"
    'apChain(hops=(TieredSwap(promote=38, demote=11, promote_from=3, demote_from=0, gain=6.5628075021176535), Tiere'
    "dSwap(promote=11, demote=8, promote_from=3, demote_from=1, gain=14.06363018529389)), gain=6.5628075021176535)'"
    "), ('SwapChain', 2.8758761027536615, 'SwapChain(hops=(TieredSwap(promote=14, demote=2, promote_from=3, demote_"
    'from=0, gain=2.8758761027536615), TieredSwap(promote=2, demote=49, promote_from=3, demote_from=2, gain=8.98111'
    "308160065)), gain=2.8758761027536615)'), ('TieredSwap', 6.099191361118109, 'TieredSwap(promote=56, demote=9, p"
    "romote_from=3, demote_from=2, gain=6.099191361118109)'), ('TieredSwap', 16.301866726140716, 'TieredSwap(promot"
    "e=34, demote=57, promote_from=3, demote_from=1, gain=16.301866726140716)'), ('TieredSwap', 9.38934189185607, '"
    "TieredSwap(promote=31, demote=22, promote_from=3, demote_from=1, gain=9.38934189185607)'), ('TieredSwap', 5.94"
    "3023462524321, 'TieredSwap(promote=23, demote=59, promote_from=3, demote_from=1, gain=5.943023462524321)'), ('"
    "TieredSwap', 2.9075604970039004, 'TieredSwap(promote=1, demote=16, promote_from=3, demote_from=1, gain=2.90756"
    '04970039004)\')]", "lfu1": "[(\'TieredSwap\', 655.1312827223998, \'TieredSwap(promote=2, demote=18, promote_from=3'
    ", demote_from=0, gain=655.1312827223998)'), ('TieredSwap', 86.29673633754032, 'TieredSwap(promote=60, demote=0"
    ", promote_from=2, demote_from=0, gain=86.29673633754032)'), ('SwapChain', 32.21374716922801, 'SwapChain(hops=("
    'TieredSwap(promote=61, demote=57, promote_from=3, demote_from=0, gain=32.21374716922801), TieredSwap(promote=5'
    "7, demote=16, promote_from=3, demote_from=2, gain=2.337947583855447)), gain=32.21374716922801)'), ('TieredSwap"
    "', 30.0989597508169, 'TieredSwap(promote=46, demote=10, promote_from=2, demote_from=0, gain=30.0989597508169)'"
    "), ('TieredSwap', 25.36247045320306, 'TieredSwap(promote=38, demote=35, promote_from=1, demote_from=0, gain=25"
    ".36247045320306)'), ('SwapChain', 22.529090548419862, 'SwapChain(hops=(TieredSwap(promote=7, demote=30, promot"
    'e_from=3, demote_from=0, gain=22.529090548419862), TieredSwap(promote=30, demote=21, promote_from=3, demote_fr'
    "om=2, gain=4.714811354011231)), gain=22.529090548419862)'), ('TieredSwap', 18.053873693305828, 'TieredSwap(pro"
    "mote=58, demote=11, promote_from=1, demote_from=0, gain=18.053873693305828)'), ('TieredSwap', 16.6832864722495"
    "8, 'TieredSwap(promote=45, demote=37, promote_from=2, demote_from=0, gain=16.68328647224958)'), ('SwapChain', "
    "15.190509909886881, 'SwapChain(hops=(TieredSwap(promote=5, demote=41, promote_from=3, demote_from=0, gain=15.1"
    '90509909886881), TieredSwap(promote=41, demote=39, promote_from=3, demote_from=2, gain=6.945045870722521)), ga'
    "in=15.190509909886881)'), ('SwapChain', 5.752898855786519, 'SwapChain(hops=(TieredSwap(promote=12, demote=52, "
    'promote_from=3, demote_from=0, gain=5.752898855786519), TieredSwap(promote=52, demote=31, promote_from=3, demo'
    "te_from=2, gain=15.822270053396839)), gain=5.752898855786519)'), ('TieredSwap', 24.235263996947406, 'TieredSwa"
    "p(promote=27, demote=17, promote_from=3, demote_from=1, gain=24.235263996947406)'), ('TieredSwap', 17.19414012"
    "55564, 'TieredSwap(promote=34, demote=33, promote_from=3, demote_from=2, gain=17.1941401255564)'), ('TieredSwa"
    "p', 11.442413488516586, 'TieredSwap(promote=29, demote=51, promote_from=3, demote_from=2, gain=11.442413488516"
    "586)'), ('TieredSwap', 16.22989961141466, 'TieredSwap(promote=55, demote=59, promote_from=3, demote_from=1, ga"
    "in=16.22989961141466)'), ('TieredSwap', 6.413817945205638, 'TieredSwap(promote=3, demote=14, promote_from=3, d"
    "emote_from=2, gain=6.413817945205638)'), ('TieredSwap', 11.781334227584003, 'TieredSwap(promote=9, demote=63, "
    "promote_from=3, demote_from=1, gain=11.781334227584003)'), ('TieredSwap', 11.013369734725664, 'TieredSwap(prom"
    "ote=49, demote=40, promote_from=3, demote_from=1, gain=11.013369734725664)'), ('TieredSwap', 6.620795188726902"
    ', \'TieredSwap(promote=32, demote=6, promote_from=3, demote_from=1, gain=6.620795188726902)\')]", "lfu2": "[(\'Ti'
    "eredSwap', 131.49861504211287, 'TieredSwap(promote=38, demote=45, promote_from=2, demote_from=0, gain=131.4986"
    "1504211287)'), ('SwapChain', 96.88619587777505, 'SwapChain(hops=(TieredSwap(promote=9, demote=17, promote_from"
    '=3, demote_from=0, gain=96.88619587777505), TieredSwap(promote=17, demote=53, promote_from=3, demote_from=2, g'
    "ain=2.4429185944118146)), gain=96.88619587777505)'), ('SwapChain', 66.11089156090459, 'SwapChain(hops=(TieredS"
    'wap(promote=58, demote=25, promote_from=3, demote_from=0, gain=66.11089156090459), TieredSwap(promote=25, demo'
    "te=21, promote_from=3, demote_from=1, gain=4.248728513782081)), gain=66.11089156090459)'), ('TieredSwap', 53.4"
    "04698573830096, 'TieredSwap(promote=60, demote=24, promote_from=2, demote_from=0, gain=53.404698573830096)'), "
    "('SwapChain', 51.52990683185203, 'SwapChain(hops=(TieredSwap(promote=37, demote=48, promote_from=3, demote_fro"
    'm=0, gain=51.52990683185203), TieredSwap(promote=48, demote=39, promote_from=3, demote_from=2, gain=4.00418708'
    "1983753)), gain=51.52990683185203)'), ('SwapChain', 39.73919062081211, 'SwapChain(hops=(TieredSwap(promote=26,"
    ' demote=49, promote_from=3, demote_from=0, gain=39.73919062081211), TieredSwap(promote=49, demote=27, promote_'
    "from=3, demote_from=2, gain=4.103241786691118)), gain=39.73919062081211)'), ('SwapChain', 33.20479077839232, '"
    'SwapChain(hops=(TieredSwap(promote=43, demote=42, promote_from=3, demote_from=0, gain=33.20479077839232), Tier'
    'edSwap(promote=42, demote=15, promote_from=3, demote_from=1, gain=5.807878024129614)), gain=33.20479077839232)'
    "'), ('TieredSwap', 31.479441428368947, 'TieredSwap(promote=10, demote=23, promote_from=1, demote_from=0, gain="
    "31.479441428368947)'), ('TieredSwap', 20.326842552002045, 'TieredSwap(promote=35, demote=8, promote_from=2, de"
    "mote_from=0, gain=20.326842552002045)'), ('SwapChain', 10.492157473723399, 'SwapChain(hops=(TieredSwap(promote"
    '=0, demote=28, promote_from=3, demote_from=0, gain=10.492157473723399), TieredSwap(promote=28, demote=61, prom'
    "ote_from=3, demote_from=2, gain=8.922436049409157)), gain=10.492157473723399)'), ('TieredSwap', 10.01763888200"
    "8704, 'TieredSwap(promote=12, demote=63, promote_from=3, demote_from=2, gain=10.017638882008704)'), ('TieredSw"
    "ap', 6.3428402913295585, 'TieredSwap(promote=1, demote=11, promote_from=3, demote_from=2, gain=6.3428402913295"
    "585)'), ('TieredSwap', 3.530354730436285, 'TieredSwap(promote=20, demote=36, promote_from=3, demote_from=2, ga"
    "in=3.530354730436285)'), ('TieredSwap', 13.986438192558953, 'TieredSwap(promote=33, demote=34, promote_from=3,"
    " demote_from=1, gain=13.986438192558953)'), ('TieredSwap', 7.328569863804264, 'TieredSwap(promote=59, demote=3"
    ", promote_from=3, demote_from=1, gain=7.328569863804264)'), ('TieredSwap', 1.7112977297484164, 'TieredSwap(pro"
    'mote=50, demote=13, promote_from=3, demote_from=1, gain=1.7112977297484164)\')]"}, "cold_place": {"layer_times"'
    ': "{8: {0: 91.63476126188147, 1: 78.65629984880515, 2: 82.59148811067624}, 48: {0: 97.31390310637526, 1: 90.48'
    '37681247295, 2: 93.85572172501764}}", "links": "(ColdLink(tier=0, gibps=24.0, wave_slots=34), ColdLink(tier=1,'
    ' gibps=24.0, wave_slots=34), ColdLink(tier=2, gibps=24.0, wave_slots=34))", "pairs": "[(45, 0, 12, 1, 2.840880'
    '304109646)]"}, "graphclock": {"legs": {"detect": [1.2, 0.8, 0.1, 0.5], "rtt_stamped": [2.29, 3.19, 2.89, 3.49]'
    ', "rtt_waited": [2.29, 3.19, 2.89, 3.49], "seat0": [2.29, 2.59, 2.89, 3.49], "seat1": [1.79, 3.19, 1.79, 1.79]'
    ', "seat_layers": [1, 2, 3, 5], "skew": [-0.5, 0.6, -1.1, -1.7]}, "seg": {"add": 3900.0, "cpu_rtt": 30040.0, "c'
    'pu_rtt_l": [3690, 4190, 9590, 3690, 4190, 4690], "dense": 2000.0, "dense_l": [400, 400, 400, 400, 400], "door_'
    'binds": 1, "door_store": 48.0, "door_wait": 5500.0, "gap": 72.0, "gap_l": [12, 12, 12, 12, 12, 12], "host_tier'
    '": 60.0, "last": {"cpu": 1, "host": 0, "peer": 0, "peer1": 4, "peer2": 1}, "moe_span": 32460.0, "peer_rtt": 20'
    '940.0, "peer_rtt_l": [2990, 3490, 3990, 2990, 3490, 3990], "peer_wait": 20820.0, "peer_wait_l": [2970, 3470, 3'
    '970, 2970, 3470, 3970], "put": 60.0, "skips": {"cpu": 1, "peer1": 0, "peer2": 1}, "tiermax_l": [3000, 3500, 96'
    '10, 3000, 3500, 4000]}}, "kv_ladder": {"l0": "[(0, 3, 2), (9, 28, 1), (16, 25, 2)]", "l1": "[(7, 9, 1), (1, 20'
    ', 2)]", "l2": "[(3, 33, 1), (5, 8, 2)]"}, "sum_order": "2748e9a7b38786b78c617080", "swaps": {"counts": {"0": 3'
    ', "1": 2, "2": 2, "3": 5}, "gpu_tiers": [0, 1, 2], "tables": "164923127e343d20f8642097"}, "zc": {"counts": {"0'
    '": 23, "1": 0, "2": 7, "3": 7}, "finish": {"0": 1.778, "1": 0.52, "2": 1.839, "3": 1.839}, "line": "FORMHP-ZC '
    'round=7 finish_ms cpu=3.56 host=1.04 peer1=3.68 peer2=3.68 wait_ms=2.64 experts cpu/host/peer1/peer2=46/0/14/1'
    '4 (finish = existing load + transfer over the shared PCIe + compute, per stage summed over the layers; wait = '
    'sum over layers of the latest minus the earliest stage)", "names": {"0": "cpu", "1": "host", "2": "peer1", "3"'
    ': "peer2"}, "rows": {"1": 0, "10": 0, "11": 0, "12": 0, "13": 0, "14": 0, "15": 0, "16": 0, "17": 0, "18": 0, '
    '"19": 0, "2": 0, "20": 0, "21": 0, "22": 0, "23": 0, "24": 0, "25": 0, "26": 0, "27": 3, "28": 3, "29": 3, "3"'
    ': 0, "30": 3, "31": 3, "32": 3, "33": 3, "34": 2, "35": 2, "36": 2, "37": 2, "38": 2, "39": 2, "4": 0, "40": 2'
    ', "5": 0, "6": 0, "7": 0, "8": 0, "9": 0}, "tie": [1, 2, 3, 0]}}'
)

CARDS_ENV = ("name=3080a,prefill=1;name=3080b,prefill=1;"
             "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,swaps=0,lane_d=0,pull=0;"
             "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=0,swaps=0,lane_d=0,pull=0")


def test_n2_s5b_modules_are_byte_identical_to_87557879e():
    want = json.loads("".join(GOLDEN_87557879E_JSON))
    got = json.loads(json.dumps(golden2.golden2_snapshot(), sort_keys=True, default=repr))
    # nemochonk-422b-1223: two more owner codes EXIST (V100 seats 2 / 3); the plan of a two-partner boot stays what it was
    assert got["zc"]["names"].pop("4") == "peer3" and got["zc"]["names"].pop("5") == "peer4" and got["zc"]["tie"] == [1, 2, 3, 4, 5, 0]
    got["zc"]["tie"] = [o for o in got["zc"]["tie"] if o not in (4, 5)]
    # nemochonk-422b-1225: the clock also keeps the wait for the processor layer by layer (FORMHP-RAM-SHARE); its sum was always there
    assert sum(got["graphclock"]["seg"].pop("door_wait_l")) == got["graphclock"]["seg"]["door_wait"]
    # deepseek-v41-1227: .. and the 5090's own experts layer by layer (the price of a shared one is learnt from it)
    assert sum(got["graphclock"]["seg"].pop("host_tier_l")) == got["graphclock"]["seg"]["host_tier"]
    for key in sorted(set(want) | set(got)):
        assert got.get(key) == want.get(key), f"N=2 differs from 87557879e at {key!r}"


# ------------------------------------------------------------------------------------------------------------------ cards
def test_the_first_boot_cards_parse_with_their_capabilities():
    cards = topo.parse_peer_cards(CARDS_ENV, 4)
    assert topo.prefill_seats(cards) == (0, 1, 2) and topo.cold_seats(cards) == (3,)
    assert topo.static_seats(cards) == (2, 3)
    assert [c.lane_d for c in cards] == [True, True, False, False] and [c.pull for c in cards] == [True, True, False, False]
    line = topo.cards_line(cards)
    assert "static_seats=[2, 3]" in line and "no_lane_d=[2, 3]" in line and "push_only=[2, 3]" in line


# ------------------------------------------------------------------------------------------------------------------ (B) boot plan
def test_roles_and_tier_of_role_are_generic_and_keep_the_v2_entries():
    assert fc.roles(3) == fc.ROLES == ("host", "peer1", "peer2")
    assert fc.roles(5) == ("host", "peer1", "peer2", "peer3", "peer4")
    assert dict(fc.TIER_OF_ROLE) == {"host": 0, "peer1": 1, "peer2": 2}
    assert fc.TIER_OF_ROLE["peer3"] == 4 and fc.TIER_OF_ROLE["peer4"] == 5
    with pytest.raises(KeyError):
        fc.TIER_OF_ROLE["cpu"]
    assert fc._tier_dict((10, 11, 12, 13, 14)) == {0: 10, 1: 11, 2: 12, 4: 13, 5: 14}


def test_a_five_card_boot_plan_deals_every_partner_its_own_tier():
    inp = fc.BootInputs(budgets_mib=(32607, 20480, 20480, 16384, 16384), capacity_override=(100, 100, 100, 100, 100))
    b = fc.solve_boot_plan(inp)
    t = b.tables
    assert t.capacity == {0: 100, 1: 100, 2: 100, 4: 100, 5: 100, 3: 12}
    assert set(np.unique(t.tier_of).tolist()) == {0, 1, 2, 3, 4, 5}
    tm = b.tier_map("cpu")
    assert tm.n_peers == 4 and tm.tiers == (0, 1, 2, 4, 5, 3)
    with pytest.raises(fc.FormhpConstructError, match="user reserves"):
        fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480), user_reserve_mib=(0, 0, 0)))


def test_the_component_limits_carry_four_partners_and_name_what_stops_more(monkeypatch):
    assert topo.PLANNED_PEERS == 2 and topo.MAX_PEERS == 6 and topo.check_planned(3) == "" and topo.check_planned(5) == ""
    gap = topo.check_planned(8)
    assert "7 peers" in gap and "decode exchange kernels" in gap and "TIER_CPU=3" in gap and "zero-copy owner codes" in gap
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "2")
    assert topo.external_peers() == 2 and topo.total_world(3) == 5
    assert topo.check_world(3) == ""  # the first N=4 boot: TP world 3 (two 3080s) + the two external V100s
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "5")
    assert "decode exchange kernels" in topo.check_world(3)  # 7 partners exceed the kernels' 6
    monkeypatch.setenv(topo.EXTERNAL_PEERS_ENV, "0")
    assert topo.check_world(3) == ""


# ------------------------------------------------------------------------------------------------------------------ (C) swaps
def test_tier_class_table_marks_static_partners_outside_every_pair():
    assert ehm.tier_class_table(2) == ehm.DEFAULT_TIER_CLASS == (0, 1, 1, 2)
    assert ehm.tier_class_table(4, static_seats=(2, 3)) == (0, 1, 1, 2, ehm.STATIC_CLASS, ehm.STATIC_CLASS)
    assert ehm.tier_class_table(4) == (0, 1, 1, 2, 1, 1)
    assert sc.peer_tiers_of(ehm.DEFAULT_TIER_CLASS) == sc.PEER_TIERS == (1, 2)
    assert sc.peer_tiers_of((0, 1, 1, 2, ehm.STATIC_CLASS, ehm.STATIC_CLASS)) == (1, 2) and sc.peer_tiers_of((0, 1, 1, 2, 1, 1)) == (1, 2, 4, 5)


def _row4(rng, E=96):
    return rng.permutation(np.repeat([0, 1, 2, 4, 5, 3], [12, 10, 10, 12, 12, 40])).astype(np.int64)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_the_cascade_never_moves_a_static_v100_expert(seed):
    rng = np.random.default_rng(seed)
    tc = ehm.tier_class_table(4, static_seats=(2, 3))
    u = rng.pareto(1.2, size=96) * 10
    row = _row4(rng)
    static = set(np.flatnonzero(np.isin(row, (4, 5))).tolist())
    moves = sc.plan_lfu_layer(u, row, tier_class=tc)
    assert moves, "the layer has inversions among the swapping tiers"
    for m in moves:
        for hop in getattr(m, "hops", (m,)):
            assert hop.promote not in static and hop.demote not in static
            assert hop.promote_from not in (4, 5) and hop.demote_from not in (4, 5)
    # inversions ignore the static class: equal to the same row with the static experts removed
    keep = ~np.isin(row, (4, 5))
    assert sc.tier_inversions(u, row, tc) == sc.tier_inversions(u[keep], row[keep])
    swaps = ehm.plan_tiered_swaps({int(e): float(u[e]) for e in range(96)}, row.tolist(), tier_class=tc, max_swaps=16, min_gain=0.0)
    assert all(s.promote not in static and s.demote not in static for s in swaps)


def test_swapping_v100_tiers_join_the_peer_side_of_the_rule():
    rng = np.random.default_rng(7)
    tc = ehm.tier_class_table(4)
    u = rng.pareto(1.2, size=96) * 10
    row = _row4(rng)
    moves = sc.plan_lfu_layer(u, row, tier_class=tc, peer_tiers=sc.peer_tiers_of(tc))
    tiers = {h.promote_from for m in moves for h in getattr(m, "hops", (m,))} | \
            {h.demote_from for m in moves for h in getattr(m, "hops", (m,))}
    assert tiers <= {0, 1, 2, 3, 4, 5} and tiers & {4, 5}


def test_wp12_tables_cold_links_place_cost_zc_and_ladder_for_four_partners():
    cap = {0: 3, 1: 2, 2: 2, 4: 2, 5: 1, 3: 4}
    t = sw.TierTables.initial(2, 14, cap)
    sw.check_tier_invariants(t, cap)
    assert t.tier_counts(0) == {0: 3, 1: 2, 2: 2, 4: 2, 5: 1, 3: 4}
    links = cw.default_links((21.8, 10.1, 10.1, 11.1, 3.3))
    assert [l.tier for l in links] == [0, 1, 2, 4, 5]
    with pytest.raises(cw.ColdWaveError):
        cw.default_links((21.8,))
    m = plc.PlaceCost.seed()
    p = np.full(14, 1 / 14)
    lt = plc.layer_times({8: plc.expected_touched(p, 80)}, np.asarray(t.tier_of[0]), m, (0, 1, 2, 4))
    assert sorted(lt[8]) == [0, 1, 2, 4]
    assert zc.ZC_GPU_OWNERS == (1, 2, 3, 4, 5) and zc.OWNER_NAMES == {0: "cpu", 1: "host", 2: "peer1", 3: "peer2", 4: "peer3", 5: "peer4"}
    # the owner codes of the V100 seats exist (2 + seat) -- a stage of the plan once their seat is READY (formhp_v100_zc)
    assert [zc.owner_of_seat(s) for s in range(4)] == [2, 3, 4, 5] and zc.owner_name(5) == "peer4" and zc.ZC_OWNER_SEATS == 4
    from flliper.srt import formhp_kv_elastic as kve

    assert kve.LADDER_PEER_TIERS == (1, 2)  # the static V100 tiers never take a ladder victim


def test_live_audit_reads_only_swapping_partners():
    from types import SimpleNamespace

    from flliper.srt.layers.moe import formhp_live_audit as la

    d2 = SimpleNamespace(cfg=SimpleNamespace(tier_class=ehm.DEFAULT_TIER_CLASS))
    assert la.tiers_of(d2) == la.TIERS
    d4 = SimpleNamespace(cfg=SimpleNamespace(tier_class=ehm.tier_class_table(4, static_seats=(2, 3))))
    assert la.tiers_of(d4) == la.TIERS
    d4s = SimpleNamespace(cfg=SimpleNamespace(tier_class=ehm.tier_class_table(4)))
    assert la.tiers_of(d4s) == (("host", 0), ("peer1", 1), ("peer2", 2), ("peer3", 4), ("peer4", 5), ("cpu", 3))


def test_prompt_split_takes_only_the_prefill_cards(monkeypatch):
    from flliper.srt import formhp_prompt_split as ps

    assert ps._prefill_cards(3) == [1, 2]
    monkeypatch.setenv(topo.PEER_CARDS_ENV, CARDS_ENV)
    assert ps._prefill_cards(5) == [1, 2, 3]


# ------------------------------------------------------------------------------------------------------------------ (D) lane P seats
class _Fab:
    def __init__(self):
        self.w = {}


class _Put:
    def __init__(self, fab, rank):
        self.fab, self.rank, self._p = fab, rank, None

    def stage(self, t):
        self._p = t

    def put(self, dst, source_ptr, nbytes, offset=0):
        self.fab.w[dst][offset: offset + nbytes] = self._p

    def set_flag(self, dst, offset, value):
        self.fab.w[dst][offset: offset + 4].view(torch.uint32).fill_(value % 2**32)

    def read_flag(self, offset):
        return int(self.fab.w[self.rank][offset: offset + 4].view(torch.uint32).item())


def _ex4():
    base = dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=16, top_k=2, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=3, buffer_depth=2, layers_per_round=48, window_bytes=1)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    g = FormhpExchangeGeometry(**base)
    fab, ex = _Fab(), {}
    for r in (0, 1, 2, 3, 4):
        ex[r] = FormhpExchangeV2(_Put(fab, r), g, r, dtype=torch.bfloat16)
        fab.w[r] = ex[r].window
    return g, ex


def test_lane_p_puts_to_and_collects_from_the_prefill_seats_only():
    g, ex = _ex4()
    cards = topo.parse_peer_cards(CARDS_ENV, 4)
    assert fl.prefill_peers_of(g, cards) == (1, 2, 3)
    assert fl.apply_prefill_seats(ex[0], cards) == (1, 2, 3) and ex[0].prefill_peers == (1, 2, 3)
    gen = torch.Generator().manual_seed(3)
    rows = 7  # prefill: 3 chunks of <= 3 rows
    h = torch.randn(rows, 16, generator=gen).to(torch.bfloat16)
    ids = torch.randint(0, 512, (rows, 2), generator=gen, dtype=torch.int32)
    w = torch.rand(rows, 2, generator=gen)
    plan = ex[0].send_request(h[:3], ids[:3], w[:3], 2, 0)  # one 3-row chunk: a decode-size window -> every seat
    assert all(ex[r].transport.read_flag(g.peer_req_arrive_flag(0)) for r in (1, 2, 3, 4))
    _g, ex = _ex4()
    fl.apply_prefill_seats(ex[0], cards)
    host = torch.randn(rows, 16, generator=gen)
    total = host.clone()
    from flliper.srt.layers.moe.formhp_exchange import plan_chunks

    plan = plan_chunks(rows, 3)
    parts = {}
    for k, (s, c) in enumerate(plan):
        for peer in ex[0].prefill_peers:
            ex[0].place_request_chunk(peer, h[s: s + c], ids[s: s + c], w[s: s + c], 5, 1, k, plan.n_chunks, deadline_s=5.0)
        if k == 2:
            ex[0].collect_chunk(5, 1, 0, plan, total, deadline_s=5.0)
        for peer in (1, 2, 3):
            hr, *_ = ex[peer].await_request(5, 1, k, deadline_s=5.0)
            parts[(peer, k)] = hr.to(torch.float32) * (peer + 0.5)
            ex[peer].send_partial(parts[(peer, k)], 5, 1, k, plan.n_chunks, deadline_s=5.0)
    for k in (1, 2):
        ex[0].collect_chunk(5, 1, k, plan, total, deadline_s=0.5)  # never waits for rank 4 (prefill=False)
    want = host.clone()
    for k, (s, c) in enumerate(plan):
        for peer in (1, 2, 3):
            want[s: s + c] += parts[(peer, k)]
    assert torch.equal(total, want)
    assert ex[4].transport.read_flag(g.peer_req_arrive_flag(0)) == 0  # rank 4 never saw a prefill request
    # a decode window still needs every seat: the x4 V100 silent -> named
    ex[0].send_request(h[:2], ids[:2], w[:2], 6, 0)
    for peer in (1, 2, 3):
        ex[peer].await_request(6, 0, 0, deadline_s=5.0)
        ex[peer].send_partial(torch.ones(2, 16), 6, 0, 0, 1, deadline_s=5.0)
    with pytest.raises(FormhpPeerDeadline, match="rank 4"):
        ex[0].collect_partials(6, 0, torch.zeros(2, 16), 1, deadline_s=0.05)
    with pytest.raises(FormhpShapeMismatch):
        ex[0].set_prefill_peers(())
    with pytest.raises(FormhpShapeMismatch):
        ex[0].set_prefill_peers((1, 9))
    ex[0].set_prefill_peers((4, 3, 2, 1))
    assert ex[0].prefill_peers == (1, 2, 3, 4) and ex[0]._prefill_peers is None  # every seat = the v2 exchange


# ------------------------------------------------------------------------------------------------------------------ (E) board
class _Rv:
    rank = 0

    def gather(self, obj):
        return [obj]


def test_the_board_holds_external_partner_slots_and_stays_linked_until_they_joined(tmp_path):
    b = fd.open_board(_Rv(), 3, directory=str(tmp_path), external=2)
    assert b.world == 5 and b.external == (3, 4) and os.path.exists(b.path)
    assert fd.external_ranks(3, 2) == (3, 4)
    b.register(0)
    # what the V100 peer's own board writer does (formhp_v100_peer.Board.register): pid word 0 (another pid namespace), state BOOT,
    # a heartbeat -- through a second mapping of the same file
    pb = fd.DetachBoard(b.path, 5, create=False)
    pb.set_state(3, fd.STATE_BOOT, "V100 peer booting")
    pb.beat(3)
    assert b.pid(3) == 0 and b.state(3) == fd.STATE_BOOT
    t = [0.0]
    missing = fd.wait_external_join(b, (3, 4), 1.0, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s))
    assert missing == (4,) and not os.path.exists(b.path)
    now = [100.0]
    mon = fd.PeerHealthMonitor(b, (1, 2, 3, 4), join_deadline={3: 200.0, 4: 200.0}, clock=lambda: now[0],
                               alive=lambda pid: pid != 4242)
    for r in (1, 2):
        b.register(r, pid=1000 + r)
    assert mon.poll() == {}  # rank 4 not joined yet, before its deadline; rank 3 has pid 0: no pid check
    now[0] = 300.0
    assert "never joined" in mon.poll()[4] and 3 not in mon.failures
    b.close()


def test_a_board_without_external_partners_is_unlinked_as_before(tmp_path):
    b = fd.open_board(_Rv(), 3, directory=str(tmp_path))
    assert b.world == 3 and b.external == () and not os.path.exists(b.path)
    b.close()


# ------------------------------------------------------------------------------------------------------------------ CPU tier empty
def test_an_empty_cpu_tier_is_a_valid_placement_uniform_and_per_layer():
    rng = np.random.default_rng(4)
    heat = np.floor(rng.pareto(1.2, size=(6, 64)) * 100)
    cap = {0: 20, 1: 14, 2: 14, 4: 10, 5: 6}  # 64 = every expert on a GPU
    t = fp.deal_placement(heat, cap, 64, 6, cold_tiers=(5,))
    t.validate()
    assert t.tier_counts()[fp.TIER_CPU] == 0 and int((t.tier_of == fp.TIER_CPU).sum()) == 0
    t2 = fp.deal_placement(heat, cap, 64, 6, layer_capacity={k: [v] * 6 for k, v in cap.items()})
    t2.validate()
    with pytest.raises(fp.PlacementError, match="more experts than the model has"):
        fp.deal_placement(heat, {**cap, 0: 21}, 64, 6)
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    m = ExpertTierMap.from_placement(t, device="cpu")
    c = m.classify(0, torch.arange(64).reshape(16, 4))
    assert not bool(c.masks[fp.TIER_CPU].any()) and m.host_cpu_rows().max() == -1 and m.live_cpu_rows(0) == []


# ------------------------------------------------------------------------------------------------------------------ late acks (x4)
def test_a_seat_without_prefill_acks_a_table_record_late_and_is_still_checked():
    from flliper.srt.layers.moe import formhp_control as ctl

    base = dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=16, top_k=2, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=3, buffer_depth=2, layers_per_round=48, window_bytes=1)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    g = ctl.geometry_with_control(FormhpExchangeGeometry(**base), 64)
    fab, ex = _Fab(), {}
    for r in (0, 1, 2, 3, 4):
        ex[r] = FormhpExchangeV2(_Put(fab, r), g, r, dtype=torch.bfloat16)
        fab.w[r] = ex[r].window
    hc = ctl.HostControl(ex[0], 64)
    hc.lazy_seats = frozenset({3})
    hc.n_sent, hc.expected_fp, hc.last_kind = 1, bytes(range(8)), ctl.KIND_COMMIT

    def ack(seat, fpb):
        lay = hc.layout
        ex[0].window[lay.ack_fp(seat): lay.ack_fp(seat) + 8] = torch.tensor(list(fpb), dtype=torch.uint8)
        ex[0].window[lay.ack_flag(seat): lay.ack_flag(seat) + 4].view(torch.uint32).fill_(1)

    for s in (0, 1, 2):
        ack(s, bytes(range(8)))
    assert hc.verify(deadline_s=0.05) is True  # the prefill round: seat 3 (x4) is not waited for
    assert 3 in hc._late and hc.acked() is False  # ... but the next record waits for it (one outstanding record)
    ack(3, bytes(8))  # its next decode round: applied -- with a DIFFERENT map
    with pytest.raises(ctl.FormhpTierMapDivergence, match="late ack"):
        hc.acked()
    hc.lazy_seats = frozenset()
    hc.n_sent, hc.expected_fp = 2, bytes(range(8))
    with pytest.raises(ctl.FormhpControlError, match="never acked"):  # the v2 host waits for every seat
        hc.verify(deadline_s=0.05)
