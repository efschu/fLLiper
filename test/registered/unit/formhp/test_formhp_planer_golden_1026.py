# SPDX-License-Identifier: Apache-2.0
"""formhp-planer-1026: the profile planner's Form B proposal (``pdflip/propose_formhp``) -- golden flags, slots and post
sources for the rig inventory (5090 host + 2 x 3080), and the pieces the flags are computed from."""

from __future__ import annotations

import os

import pytest

from flliper.srt import formhp_plan as fp
from flliper.srt.pdflip import propose_formhp as PF
from test_formhp_gdn_state_1026 import QWEN38_FLASH_NEXT

NEXT = "/models/Qwen3.8-Flash-Next-NVFP4-nvidia"
RIG = [PF.FormhpCard("RTX 5090", 32607, 0, 256), PF.FormhpCard("RTX 3080", 20480), PF.FormhpCard("RTX 3080", 20480)]
FORMB22_COSTS = PF.CostLookups(0.164, 1.01, 7.65, "formb22 FORMHP-SWAP-TUNE 12:36:15")

#: the rig proposal without a checkpoint (geometry seeds) and with the Qwen3.8-Flash-Next GDN config
GOLDEN_FLAGS = [
    "--rank-role = host,worker,worker  [geometry]",
    "--rank-tp-ratio = 1,0,0  [geometry]",
    "--rank-user-reserve-mib = 256,0,0  [input]",
    "--max-running-requests = 6  [goal]",
    "--cuda-graph-bs-decode = 1 2 3 4 5 6  [goal]",
    "--max-total-tokens = 524288  [goal]",
    # formhp-statecache-1029: the ladder starts at 4096 (Basalt's batch-slot floor) and doubles to the 65536 step
    "FLLIPER_FORMHP_KV_STAGE_TOKENS = 4096,8192,16384,32768,65536,131072,196608,262144,327680,393216,458752,524288"
    "  [goal]",
    "--chunked-prefill-size = 16384  [goal]",
    # formhp-statecache-1029 (review Q1 SOLL-7): the L2 anchor pool backs all 63 device ids of the GDN pool (#1035,
    # (3 x 63 + 6 + 1) x 56.11 MiB) -- the tree's states on the host-RAM ids need the same L2 backup
    # qwen-1228 (FORMHP-ONE-PIECE): a slot is whole pages by itself, the pool needs no id more to make a layer's slots end on one: 62, was 10998
    "--hicache-mamba-host-mib = 10830  [geometry]",
    # formhp-statecache-1029: KV 0.797 -> 0.050 GiB and GDN 2.147 -> 0.726 GiB VRAM = +18 host slots (the base commit
    # 4cf36229e already gave host=135 peer1=136 peer2=136 cpu=105 here: this golden was stale, 123/140/140/109)
    # formhp-densebf16-1030 (dense + head in checkpoint precision BF16): the planner solves the BF16 dense
    # post 6.85 + the BF16 embed+head 2.37 GiB (spec posts) instead of FP8 -> host 136 -> 110 (-26), cpu 102 -> 128; the
    # line ff3dbd98b gave host=136 peer1=138 peer2=136 cpu=102 here (FP8; the golden 152/136/136/88 was stale there)
    # 10.11 re-pin (head 02ff1c123): the seats-dependent ring plan (formhp-ringplan-1110) and the int8 pack
    # scratch (formhp-kvint8-1104) price the host differently; recomputed from the line on this tree.
    # 10.11 re-pin 2 (v100set @713f2140e): the 60 MiB pieces seed per 3080 (formhp_plan.peer_pf_pieces_seed_mib; the
    # sum stays 512 MiB) takes a peer slot each and gives the external partner two: 136/134/134 -> 135/133/136.
    # qwen-1226: the pieces are counted now (87 MiB instead of the fixed 60): one more slot off each 3080, 135/133/136 -> 134/132/138.
    # qwen-1228 (FORMHP-ONE-PIECE): the states that rest take their convolutions' inputs with them into host RAM, 0.15 GiB of the 5090: one slot a layer more, was 108 / 138
    "slots host=109 peer1=134 peer2=132 cpu=137",
]
#: the Notaus form (FLLIPER_FORMHP_STATECACHE=0, FLLIPER_FORMHP_KV_SMALLSTART=0): the 26.10. ladder and the all-VRAM pool
GOLDEN_FLAGS_OFF_TAIL = [
    "FLLIPER_FORMHP_KV_STAGE_TOKENS = 65536,131072,196608,262144,327680,393216,458752,524288  [goal]",
    "--chunked-prefill-size = 16384  [goal]",
    "--hicache-mamba-host-mib = 6116  [geometry]",
    # formhp-densebf16-1030: BF16 dense + head (ff3dbd98b FP8: host=119 peer1=138 peer2=136 cpu=119; stale golden 135/136/136/105)
    # recomputed with the form above on head 02ff1c123: host 93 -> 94, peers 136 / 134, cpu 145 -> 148
    # 10.11 re-pin 2 (v100set @713f2140e): the 60 MiB pieces seed per 3080 (sum stays 512 MiB): 136/134/151 -> 135/133/153
    # qwen-1226: the pieces are counted, 87 MiB instead of 60: 135/133/153 -> 134/132/155
    # qwen-1229 (FORMHP-PENALTY): the tables that count for the penalties, and the rounds recorded with them: this form had room to the last level, one slot a layer less, was 91 / 155
    "slots host=90 peer1=134 peer2=132 cpu=156",
]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_MAMBA_SSM_DTYPE", "bfloat16")
    for k in ("FLLIPER_FORMHP_KV_ELASTIC", "FLLIPER_FORMHP", "FLLIPER_FORMHP_ALLOC_CACHE_LOGS",
              "FLLIPER_FORMHP_GDN_ANCHOR_TOKENS", "FLLIPER_FORMHP_KV_STAGE_TOKENS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_WIDE_ROUND", "0")        # nemochonk-1223: the golden rig has no one-request round to book


def _rig(**goals):
    return PF.propose_formhp(RIG, "", PF.FormhpGoals(**goals), FORMB22_COSTS, gdn_cfg=QWEN38_FLASH_NEXT)


def test_golden_rig_proposal():
    p = _rig()
    lines = PF.proposal_env_lines(p)
    assert lines[:len(GOLDEN_FLAGS)] == GOLDEN_FLAGS
    # every post line carries a source; the GDN post is the six-seat geometry, not the bs1 constant
    posts = lines[len(GOLDEN_FLAGS):]
    assert len(posts) == len(fp.POST_FIELDS) and all(" source=" in ln and "source=unset" not in ln for ln in posts)
    gdn = next(ln for ln in posts if ln.startswith("post gdn_spec_state_gib"))
    assert "source=geometry" in gdn and "6 seats" in gdn
    # the plan keeps the corridor as a PLANNING target: what is left per card is >= the 1 GiB line
    # regr-1031: 933987502 (formhp-vramledger-1029): one exact
    # booking per card replaces the 1-GB corridor (corridor post 0; floor = user reserve / near-OOM 400 + OOM step, the measured ledger remainder is
    # booked by name) -- the free VRAM left per card is what the ledger does not book, never negative (35 / 52 / 50 MiB on the rig plan)
    assert all(m >= 0 for m in p["plan"]["planned_free_mib"])
    assert "FORMHP-ONE-PIECE" in gdn and "pinned host RAM" in gdn
    off = PF.proposal_env_lines(_rig(statecache=False, small_start=False))
    assert off[6:6 + len(GOLDEN_FLAGS_OFF_TAIL)] == GOLDEN_FLAGS_OFF_TAIL


def test_the_altlast_words_are_replaced_or_named():
    p = _rig()
    flags = {f["flag"]: f for f in p["flags"]}
    # computed, no longer hand values: the anchor pool from the GDN geometry (was 300), the reserve from the inventory
    # (3 x 34 device slots + 6 seats + 1) x 56.11 MiB -- the hand value 300 MiB held five slots
    assert flags["--hicache-mamba-host-mib"]["value"] == PF.hicache_mamba_host_mib(62, 6, 58_834_944) == 10830
    off = {f["flag"]: f for f in _rig(statecache=False, small_start=False)["flags"]}
    assert off["--hicache-mamba-host-mib"]["value"] == PF.hicache_mamba_host_mib(34, 6, 58_834_944) == 6116
    assert flags["--rank-user-reserve-mib"]["value"] == "256,0,0"
    emitted = set(flags)
    for word, proof in PF.NOT_READ_BY_FORM_B:
        assert proof
        assert not any(w.strip() in emitted for w in word.replace("(", "/").replace(")", "").split("/")), word
    assert all(f["source"] in ("geometry", "measured", "seed", "rule", "goal", "input") for f in p["flags"])


def test_the_host_is_the_biggest_card_and_must_be_rank_0():
    assert PF.host_rank(RIG) == 0
    swapped = [RIG[1], RIG[0], RIG[2]]
    assert PF.host_rank(swapped) == 1
    with pytest.raises(ValueError, match="rank 0"):
        PF.propose_formhp(swapped, "", PF.FormhpGoals(), gdn_cfg=QWEN38_FLASH_NEXT)
    with pytest.raises(ValueError, match="3-card"):
        PF.propose_formhp(RIG[:2], "", PF.FormhpGoals(), gdn_cfg=QWEN38_FLASH_NEXT)


def test_a_user_reserve_costs_host_slots_and_only_on_its_card():
    base = _rig()["plan"]["slots"]
    more = PF.propose_formhp([PF.FormhpCard("RTX 5090", 32607, 1024, 256), RIG[1], RIG[2]], "", PF.FormhpGoals(),
                             FORMB22_COSTS, gdn_cfg=QWEN38_FLASH_NEXT)["plan"]["slots"]
    assert more["host"] < base["host"] and more["peer1"] == base["peer1"] and more["peer2"] == base["peer2"]


def test_more_seats_book_more_gdn_state_and_fewer_host_slots():
    s6, s2 = _rig()["plan"], _rig(seats=2)["plan"]
    assert s2["slots"]["host"] > s6["slots"]["host"]


def test_kv_start_stage_and_ladder():
    g = PF.FormhpGoals()
    assert PF.kv_start_tokens(g) == 4096 and PF.kv_ladder(g)[:5] == [4096, 8192, 16384, 32768, 65536]
    assert PF.kv_ladder(g)[-1] == 524288
    g0 = PF.FormhpGoals(small_start=False)
    assert PF.kv_start_tokens(g0) == 65536 and PF.kv_ladder(g0)[0] == 65536 and PF.kv_ladder(g0)[-1] == 524288
    g2 = PF.FormhpGoals(kv_start_tokens=131072)
    assert PF.kv_ladder(g2) == [131072, 196608, 262144, 327680, 393216, 458752, 524288]
    assert _rig(kv_start_tokens=131072)["plan"]["slots"]["host"] < _rig()["plan"]["slots"]["host"]
    with pytest.raises(ValueError):
        PF.kv_start_tokens(PF.FormhpGoals(kv_start_tokens=10**7))


def test_stage_cost_from_the_measured_lookups():
    st = _rig()["kv_stages"]
    assert st[0]["host_slots_displaced"] == 0 and st[0]["lookup_cost_us_per_round"] == 0.0
    assert [s["host_slots_displaced"] for s in st] == sorted(s["host_slots_displaced"] for s in st)
    # one slot = one expert in all 48 layers, uniform heat: 48 x (48 rows x top-10 / 512) lookups x (7.65 - 0.164) us
    one = PF.stage_lookup_cost_us(1, layers=48, experts=512, rows=48, top_k=10, costs=FORMB22_COSTS)
    assert one == pytest.approx(48 * 48 * 10 / 512 * (7.65 - 0.164))
    assert PF.stage_lookup_cost_us(1, layers=48, experts=512, rows=48, top_k=10, costs=PF.CostLookups()) is None


def test_costs_are_read_from_the_swap_tune_line(tmp_path):
    log = tmp_path / "boot_z.D.log"
    log.write_text("[x TP0] FORMHP-SWAP-TUNE t_round_s=0.04(measured) cost_lookup_host_us=-(seed) cost_lookup_peer_us=-(seed) "
                   "cost_lookup_cpu_us=-(seed)\n"
                   "[x TP0] FORMHP-SWAP-TUNE t_round_s=0.03959(measured) cost_lookup_host_us=0.164(measured) "
                   "cost_lookup_peer_us=1.01(measured) cost_lookup_cpu_us=7.65(measured) gap_host_peer=365.8(measured)\n")
    c = PF.costs_from_logs([str(log)])
    assert (c.host_us, c.peer_us, c.cpu_us) == (0.164, 1.01, 7.65) and "boot_z.D.log" in c.source
    assert not PF.costs_from_logs([str(tmp_path / "missing.log")]).measured


def test_the_oracle_worker_serves_form_b():
    from flliper.srt.pdflip import propose_verdict as PV

    r = PV.run_propose({"form": "formhp", "inventory": {"cards": [
        {"name": "RTX 5090", "total_mib": 32607, "oom_step_reserve_mib": 256},
        {"name": "RTX 3080", "total_mib": 20480}, {"name": "RTX 3080", "total_mib": 20480}]},
        "model_path": "", "goals": {"seats": 6}}, tree="")
    assert r["ok"], r
    assert r["proposal"]["form"] == "formhp" and r["verdict"]["art"] == PF.VERDICT_ART
    assert {v["key"] for v in r["proposal"]["values"]} >= {"--rank-role", "--hicache-mamba-host-mib"}
    bad = PV.run_propose({"form": "formhp", "inventory": {"cards": []}, "goals": {"nope": 1}}, tree="")
    assert not bad["ok"] and "unknown goals" in bad["error"]


@pytest.mark.skipif(not os.path.isdir(NEXT), reason="the NVFP4 checkpoint is not on this box")
def test_golden_rig_proposal_from_the_real_checkpoint():
    p = PF.propose_formhp(RIG, NEXT, PF.FormhpGoals(), FORMB22_COSTS)
    # formhp-statecache-1029: +18 host slots (base 4cf36229e: 134/136/136/106 -- the old golden 122/140/140/110 was stale)
    # formhp-densebf16-1030: BF16 dense + head on the host (ff3dbd98b FP8: 135/138/136/103) -> host -25
    assert p["plan"]["slots"] == {"host": 110, "peer1": 138, "peer2": 136, "cpu": 128}
    kinds = {ln.split(" = ")[0][5:]: ln.split("source=")[1].split(" ")[0] for ln in p["plan"]["post_lines"]}
    for name in ("dense_gib", "embed_head_gib", "mtp_gib", "vision_gib", "vision_transient_gib", "dense_fp8_savings_gib",
                 "gdn_spec_state_gib"):
        assert kinds[name] == "geometry", name
    assert kinds["allocator_cache_gib"] == "measured" and kinds["corridor_gib"] == "rule"
