# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode V100 world members in the LAUNCHER (13.11.2026, decision: dry run of the launcher with the 5-rank vector, no cards; fix what it refuses).

The dry run (replay rig 3080/5090/3080, stub checkpoint, ``--dry-run``) of the unchanged launcher refused the 5-rank world twice: the Form B plan over the host cards only
("4 entries for 2 partner seats" -- the launcher plans the HOST's NVML cards; the V100 are in no NVML of this host), and, once the V100 budgets were planned as plain TP cards, the slots overran the
model ("562 > 512 experts per layer": the planner caps the V100 kind per layer and fills them by class balance only as EXTERNAL-kind cards). Pinned here:

* ``formhp_topology.world_member_cards / world_member_count``: the members are the foreign specs with ``"mode": "scheduler"``; their ranks continue the world right after the host's; the card of rank r is
  partner seat r - 1 of FLLIPER_FORMHP_PEER_CARDS (the profile's own vram=, kernel, link); no member = ``()`` (the world as before)
* ``formhp_launch.boot_plan_lines``: the launcher plans host totals + member budgets, the members as EXTERNAL-KIND cards (identical to the 3 TP + 2 external plan), nothing changes without members
* ``formhp_construct.formhp_prepare_process`` (rank side): the same, the members' budgets/reserves come from the gathered vectors (not added twice)
* ``launcher``: D's ``--tp-size`` / ``--rank-gpu-id`` (virtual ordinals) / ``--rank-gpu-memory-mib`` carry the members; P's argv and everything without members are byte-identical
"""
from __future__ import annotations

import json
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt import formhp_topology as ft  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SRT = os.path.join(ROOT, "python", "flliper", "srt")
PEER_CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,vram=15000,bdf=0000:14:00.0;"
              "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,vram=15000,bdf=0000:11:00.0")
MEMBERS = json.dumps([{"tp_rank": 3, "bdf": "0000:14:00.0", "mode": "scheduler"}, {"tp_rank": 4, "bdf": "0000:11:00.0", "mode": "scheduler"}])
ENV5 = {"FLLIPER_FOREIGN_RANKS": MEMBERS, "FLLIPER_FORMHP_PEER_CARDS": PEER_CARDS, "FLLIPER_FORMHP_EXTERNAL_PEERS": "0"}
# LA13B: the 3+2 external form is an EXPLICIT "peer" now (no mode = member)
ENV3 = {"FLLIPER_FOREIGN_RANKS": json.dumps([{"tp_rank": 3, "bdf": "0000:14:00.0", "mode": "peer"}, {"tp_rank": 4, "bdf": "0000:11:00.0", "mode": "peer"}]), "FLLIPER_FORMHP_PEER_CARDS": PEER_CARDS,
        "FLLIPER_FORMHP_EXTERNAL_PEERS": "2"}


# ---------------------------------------------------------------------------------------------------------------- topology
def test_world_member_cards_are_the_scheduler_mode_specs_with_the_profiles_own_numbers():
    c = ft.world_member_cards(3, ENV5)
    assert [x.name for x in c] == ["v100a", "v100b"] and [x.vram_mib for x in c] == [15000, 15000] and c[0].bdf == "0000:14:00.0" and c[0].kernel == "sm70_nvfp4_fp16"
    assert ft.world_member_count(ENV5) == 2


def test_no_member_means_the_world_as_before():
    assert ft.world_member_cards(3, ENV3) == () and ft.world_member_count(ENV3) == 0
    assert ft.world_member_cards(3, {}) == () and ft.world_member_count({}) == 0 and ft.world_member_count({"FLLIPER_FOREIGN_RANKS": "not json"}) == 0


def test_member_ranks_must_continue_the_world_and_name_their_vram():
    gap = {**ENV5, "FLLIPER_FOREIGN_RANKS": json.dumps([{"tp_rank": 4, "bdf": "0000:14:00.0", "mode": "scheduler"}])}
    with pytest.raises(ValueError, match="must continue the world directly after the 3 host rank"):
        ft.world_member_cards(3, gap)
    novram = {**ENV5, "FLLIPER_FORMHP_PEER_CARDS": PEER_CARDS.replace("vram=15000,", "")}
    with pytest.raises(ValueError, match="name no vram"):
        ft.world_member_cards(3, novram)


# ---------------------------------------------------------------------------------------------------------------- launcher plan
def _capture_plan(monkeypatch, env, totals_mib=(32607, 20480, 20480)):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.pdflip import formhp_launch as fl

    for k in ("FLLIPER_FOREIGN_RANKS", "FLLIPER_FORMHP_PEER_CARDS", "FLLIPER_FORMHP_EXTERNAL_PEERS"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    got = {}
    monkeypatch.setattr(fc, "solve_boot_plan", lambda inputs: got.setdefault("inputs", inputs) and "boot")
    monkeypatch.setattr(fc, "plan_lines", lambda boot: [])
    cards = [types.SimpleNamespace(total_mib=t) for t in totals_mib]
    fl.boot_plan_lines(cards, fl.FormHpOptions())
    return got["inputs"]


def test_the_launcher_plans_the_members_as_external_kind_cards_like_the_three_plus_two_world(monkeypatch):
    five = _capture_plan(monkeypatch, ENV5)
    three_two = _capture_plan(monkeypatch, ENV3)
    assert five.budgets_mib == three_two.budgets_mib == (32607, 20480, 20480, 15000, 15000)
    assert five.external_cards == three_two.external_cards == 2 and five.card_names == three_two.card_names == ("rank0", "rank1", "rank2", "v100a", "v100b")
    assert five.prefill_mirror == three_two.prefill_mirror, "the plan of the member world is the plan of the 3 TP + 2 external world"


def test_without_members_the_launcher_plan_is_untouched(monkeypatch):
    plain = _capture_plan(monkeypatch, {"FLLIPER_FORMHP_PEER_CARDS": PEER_CARDS.split(";")[0] + ";" + PEER_CARDS.split(";")[1]})
    assert plain.budgets_mib == (32607, 20480, 20480) and plain.external_cards == 0


def test_the_rank_side_plan_counts_the_members_once():
    src = open(os.path.join(SRT, "formhp_construct.py")).read()
    a = src.index("n_members = _topo_x.world_member_count()")
    seg = src[a:a + 3400]   # LA11: the static-seat loop sits inside the window now
    assert "n_host = len(totals) - n_members" in seg and "_members = _topo_x.world_member_cards(n_host, need_vram=False) if n_members else ()" in seg   # LA10: the member's total is in the gather, vram= is the launcher's number
    assert "_ext = tuple(_members) + tuple(_real_ext)" in seg and "totals = list(totals) + [int(c.vram_mib) for c in _real_ext]" in seg, "the members are already in the gathered totals: only real external cards are appended"
    assert "external_user_reserves(getattr(sa, \"rank_user_reserve_mib\", None), len(totals) - len(_real_ext), _real_ext)" in seg
    assert "external_cards=len(_ext)" in seg and "_mirror_cards(len(totals) - len(_ext), _ext)" in seg


# ---------------------------------------------------------------------------------------------------------------- launcher argv
def _argv_d(monkeypatch, env):
    from flliper.srt.pdflip import launcher as L

    for k in ("FLLIPER_FOREIGN_RANKS", "FLLIPER_FORMHP_PEER_CARDS", "FLLIPER_FORMHP_EXTERNAL_PEERS"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return L.argv_d("py", "model", [26160, 17288, 17480], 1, 1, L.RING_FORM_SENTINEL_STORE_CFG, [], d_bs=2)


def _val(argv, flag):
    return argv[argv.index(flag) + 1]


def test_d_argv_carries_the_members_and_is_unchanged_without_them(monkeypatch):
    a5 = _argv_d(monkeypatch, ENV5)
    assert _val(a5, "--tp-size") == "5" and _val(a5, "--rank-gpu-id") == "0,1,2,1003,1004" and _val(a5, "--rank-gpu-memory-mib") == "26160,17288,17480,15000,15000"
    a3 = _argv_d(monkeypatch, ENV3)
    assert _val(a3, "--tp-size") == "3" and _val(a3, "--rank-gpu-id") == "0,1,2" and _val(a3, "--rank-gpu-memory-mib") == "26160,17288,17480"
    # everything else of the argv is the same word for word
    drop = {"--tp-size", "--rank-gpu-id", "--rank-gpu-memory-mib", "--barlink-transport"}   # the transport word has its own test (LA8)

    def rest(a):
        return [w for i, w in enumerate(a) if w not in drop and (i == 0 or a[i - 1] not in drop)]

    assert rest(a5) == rest(a3)


def test_p_argv_is_untouched_by_members(monkeypatch):
    from flliper.srt.pdflip import launcher as L

    for k, v in ENV5.items():
        monkeypatch.setenv(k, v)
    p = L.argv_p("py", "model", [26160, 17288, 17480], 1, 1, L.RING_FORM_SENTINEL_STORE_CFG, [], p_bs=2) if hasattr(L, "argv_p") else None
    if p is not None:
        assert _val(p, "--rank-gpu-id") == "0,1,2" and _val(p, "--pp-size") == "3" and _val(p, "--rank-gpu-memory-mib") == "26160,17288,17480"


# ---------------------------------------------------------------------------------------------------------------- LA8: the group transport of a world with V100 members
def test_a_world_with_v100_members_runs_its_group_collectives_over_the_host_transport(monkeypatch):
    five = _argv_d(monkeypatch, ENV5)
    assert _val(five, "--barlink-transport") == "host", "BAR1 cannot carry a V100 member: nv-dmabuf.c of the 580 module is a stub, the binary RM refuses the V100<->V100 BAR1 edge; 'host' is the cross-driver capturable transport"
    three = _argv_d(monkeypatch, ENV3)
    assert _val(three, "--barlink-transport") == "bar1", "without members: exactly as before"
    drop = {"--barlink-transport", "--tp-size", "--rank-gpu-id", "--rank-gpu-memory-mib"}

    def rest(a):
        return [w for i, w in enumerate(a) if w not in drop and (i == 0 or a[i - 1] not in drop)]

    assert rest(five) == rest(three), "the transport word is the only other change"


def test_group_p_keeps_bar1_even_with_members(monkeypatch):
    from flliper.srt.pdflip import launcher as L

    for k in ("FLLIPER_FOREIGN_RANKS", "FLLIPER_FORMHP_PEER_CARDS", "FLLIPER_FORMHP_EXTERNAL_PEERS"):
        monkeypatch.delenv(k, raising=False)
    for k, v in ENV5.items():
        monkeypatch.setenv(k, v)
    p = L.argv_p("py", "model", [26160, 17288, 17480], 1, 1, L.RING_FORM_SENTINEL_STORE_CFG, [], p_bs=2)
    assert _val(p, "--barlink-transport") == "bar1"


def test_the_host_transport_is_registered_capturable_and_fail_hard():
    from flliper.srt.distributed import parallel_state as ps
    from flliper.srt.distributed.device_communicators import barlink

    assert "host" in barlink.TRANSPORT_REGISTRY and "host" in ps.CAPTURABLE_BARLINK_TRANSPORTS and "host" in barlink._NO_FALLBACK, "capturable (no host sync), a build failure is named, never a silent gloo fallback"
    src = open(os.path.join(SRT, "distributed", "device_communicators", "barlink_host.py")).read()
    assert "an NVIDIA and an AMD rank can share one segment" in src and "page-locked with each rank's OWN runtime" in src, "the segment is registered per rank with its own runtime: the two drivers need no shared GPU mapping"
