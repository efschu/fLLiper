# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode LA12b (CPU only): the boot plan of a rank world with V100 MEMBERS -- boot LA12B5 (226f801389) died BEFORE READY, TP3 + TP4 in formhp_prepare_process -> solve_boot_plan:
"the 5 cards' slots (109, 138, 138, 106, 106) sum to 597 > 512 experts: the CPU tier would be empty".

Cause (belegt): ``foreign_rank.child_env`` leaves FLLIPER_FOREIGN_RANKS out of the child's environment, but the member's boot plan reads it (``formhp_topology.world_member_count``) -- the member
solved a plan with NO external cards, a different plan from TP0..TP2 (fill_external / the V100 cap never ran). Fixes: (1) ``member_env_pairs`` hands the member the server's world description; (2) a
plan whose budgets buy more slots than the model has experts is CLIPPED (coldest card first, the CPU tier empty) instead of refused (weaknesses are fixed, never refused).
The dry run: ``formhp_prepare_process`` of ranks 0..4 with the environment each rank really gets, a 5-card gather, no card.
"""
from __future__ import annotations

import json
import logging
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_construct as fc
from flliper.srt.entrypoints import foreign_rank as fr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

MEASURED = 16144
TOTALS = (32607, 20480, 20480, MEASURED, MEASURED)
E = 512
FOREIGN = json.dumps([{"tp_rank": 3, "mode": "scheduler", "bdf": "0000:14:00.0", "python": "/p", "wrapper": "/w"},
                      {"tp_rank": 4, "mode": "scheduler", "bdf": "0000:11:00.0", "python": "/p", "wrapper": "/w"}])
CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
         "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:11:00.0")
SERVER_ENV = {"FLLIPER_FOREIGN_RANKS": FOREIGN, "FLLIPER_FORMHP_PEER_CARDS": CARDS, "FLLIPER_FORMHP_EXTERNAL_PEERS": "0", "FLLIPER_PDFLIP_EVIDENCE_DIR": "/tmp"}
WATCHED = ("FLLIPER_FOREIGN_RANKS", "FLLIPER_FORMHP_PEER_CARDS", "FLLIPER_FORMHP_EXTERNAL_PEERS")


@pytest.fixture(autouse=True)
def _no_ledger_leak():
    from flliper.srt import formhp_vram_ledger as fvl

    card, plan_, boot = dict(fvl._CARD), dict(fvl._PLAN), fc.get_process_boot()
    try:
        yield
    finally:
        fvl._CARD.clear()
        fvl._CARD.update(card)
        fvl._PLAN.clear()
        fvl._PLAN.update(plan_)
        fc._PROCESS_BOOT = boot
        fc.reset_join_static()


# ---------------------------------------------------------------------------------------------------------------- (1) the child's environment
def _member_child_env(tp_rank):
    spec = fr.with_member_env(fr.parse_specs(FOREIGN)[tp_rank], environ=SERVER_ENV)   # the engine closure: the server's own environment
    return fr.child_env(spec, parent=SERVER_ENV)


def test_a_members_child_environment_carries_the_servers_world_description():
    env = _member_child_env(3)
    assert env["FLLIPER_FOREIGN_RANKS"] == FOREIGN, "the member's boot plan asks it (formhp_topology.world_member_count)"
    assert env["FLLIPER_FORMHP_PEER_CARDS"] == CARDS


def test_an_external_peers_environment_still_has_no_world_description():
    spec = fr.parse_specs(FOREIGN)[3]    # child_env WITHOUT with_member_env = the peer line (the lean V100 peer never reads it)
    assert "FLLIPER_FOREIGN_RANKS" not in fr.child_env(spec, parent=SERVER_ENV)


def test_member_env_pairs_hands_over_the_value_only_when_the_server_has_one():
    spec = fr.parse_specs(FOREIGN)[3]
    assert dict(fr.member_env_pairs(spec, environ={}))  .get("FLLIPER_FOREIGN_RANKS") is None
    assert dict(fr.member_env_pairs(spec, environ={"FLLIPER_FOREIGN_RANKS": FOREIGN}))["FLLIPER_FOREIGN_RANKS"] == FOREIGN
    explicit = fr.ForeignRankSpec(tp_rank=3, env=(("FLLIPER_FOREIGN_RANKS", "[]"),))
    assert "FLLIPER_FOREIGN_RANKS" not in dict(fr.member_env_pairs(explicit, environ={"FLLIPER_FOREIGN_RANKS": FOREIGN})), "an explicit spec.env word wins"


# ---------------------------------------------------------------------------------------------------------------- the dry run: formhp_prepare_process on every rank
def _prepare(monkeypatch, tp_rank, env):
    import flliper.srt.distributed as dist_mod
    import flliper.srt.layers.moe.formhp_transport as ft
    import flliper.srt.runtime_context as rc

    for k in WATCHED:
        if k in env:
            monkeypatch.setenv(k, env[k])
        else:
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(fc.fw, "formhp_active", lambda: True)
    monkeypatch.setattr(dist_mod, "get_tp_group", lambda: SimpleNamespace())
    monkeypatch.setattr(ft, "bounded_gather_object", lambda g, o, label, **kw: [(t, 0, False, "x", 0) for t in TOTALS])
    monkeypatch.setattr(fc, "_card_total_mib", lambda mr: TOTALS[tp_rank])
    monkeypatch.setattr(rc, "get_server_args", lambda: SimpleNamespace(model_path="", max_total_tokens=131072, context_length=262144, enable_multimodal=False))
    monkeypatch.setattr(fc, "_plan_draft_kv_gib", lambda mr: None)
    runner = SimpleNamespace(tp_size=5, tp_rank=tp_rank, gpu_id=0, is_draft_worker=False, _formhp_user_reserve_mib=lambda: 0)
    fc.reset_join_static()
    try:
        return fc.formhp_prepare_process(runner)
    finally:
        fc.set_process_boot(None)


def _env_of_rank(r):
    return SERVER_ENV if r < 3 else _member_child_env(r)


def test_every_rank_of_the_world_solves_the_same_plan_with_the_environment_it_really_gets(monkeypatch, caplog):
    plans = {r: _prepare(monkeypatch, r, _env_of_rank(r)) for r in range(5)}
    ref = plans[0]
    assert ref.inputs.external_cards == 2 and len(ref.inputs.budgets_mib) == 5
    assert ref.inputs.budgets_mib[3] == ref.inputs.budgets_mib[4] == MEASURED, "the member's budget is its gathered NVML total, never vram="
    for r in range(1, 5):
        assert plans[r].inputs.external_cards == 2, f"rank {r} sees the members"
        assert plans[r].capacity == ref.capacity and plans[r].inputs.budgets_mib == ref.inputs.budgets_mib, f"rank {r} solved another plan than rank 0"
    assert sum(v for t, v in ref.capacity.items() if t != fc.TIER_CPU) + ref.capacity[fc.TIER_CPU] == E


def test_without_the_world_description_a_member_plans_without_external_cards_the_boots_defect(monkeypatch):
    no_env = {k: v for k, v in SERVER_ENV.items() if k != "FLLIPER_FOREIGN_RANKS"}   # what child_env gave a member before the fix
    broken = _prepare(monkeypatch, 3, no_env)
    good = _prepare(monkeypatch, 0, SERVER_ENV)
    assert broken.inputs.external_cards == 0 and good.inputs.external_cards == 2
    assert broken.capacity != good.capacity, "a different plan from TP0..TP2: the world would not have agreed"


# ---------------------------------------------------------------------------------------------------------------- (2) clip instead of refuse
def _expected_clip(raw, E_, budgets=None, external=0):
    """The rule in the test's own words: the coldest (last) card gives up first, then the one before, ... the host last.
    nemochonk-1219 (e25): partner cards of the tensor-parallel set with EQUAL budgets (the same card) give up together, one row at a time
    from the one holding the most (ties: the colder); the external cards each alone, coldest first, as before."""
    out, over = list(raw), sum(raw) - E_
    n_tp = len(out) - int(external)
    groups = [[i] for i in range(len(out) - 1, n_tp - 1, -1)]
    i = n_tp - 1
    while i >= 1:
        g = [i]
        while budgets is not None and i - 1 >= 1 and budgets[i - 1] == budgets[i]:
            i -= 1
            g.append(i)
        groups.append(g)
        i -= 1
    groups.append([0])
    for g in groups:
        while over > 0 and any(out[j] > 0 for j in g):
            j = max(g, key=lambda k: (out[k], k))
            cut = 1 if len(g) > 1 else min(out[j], over)
            out[j] -= cut
            over -= cut
    return tuple(out)


def _clip_record(caplog):
    recs = [r for r in caplog.records if "FORMHP-PLAN slots-clip" in r.getMessage()]
    assert recs, "the clip is named"
    n, raw, tot, e_, clipped = recs[-1].args    # (cards, raw slots, their sum, experts per layer, clipped slots)
    return tuple(raw), int(tot), int(e_), tuple(clipped)


@pytest.mark.parametrize("budgets", [(32607, 20480, 20480, 16144, 16144), (32607,) * 4], ids=["five_cards_the_boots_case", "four_big_cards"])
def test_slots_over_the_expert_count_are_clipped_coldest_card_first_and_named(monkeypatch, caplog, budgets):
    monkeypatch.delenv("FLLIPER_FORMHP_SLOTS_CLIP", raising=False)
    with caplog.at_level(logging.WARNING):
        boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=budgets, external_cards=0))
    raw, tot, e_, clipped = _clip_record(caplog)
    assert tot > e_ == E and tot == sum(raw), "the plan did buy more slots than the model has experts (the refusal of the boot)"
    assert clipped == _expected_clip(raw, E, budgets) and sum(clipped) == E
    cap = boot.capacity
    assert cap[fc.TIER_CPU] == 0, "the CPU tier is empty -- the good result, no refusal"
    got = (cap[0], cap[fc.TIER_PEER1], cap[fc.TIER_PEER2]) + tuple(cap[fc.peer_tier(s)] for s in range(2, len(budgets) - 1))
    assert got == clipped, "the plan's tiers carry exactly the clipped slots"
    assert clipped[0] == raw[0], "the host is not touched while colder cards can give"


def test_the_switch_restores_the_refusal_and_the_mutant_is_red(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SLOTS_CLIP", "0")
    with pytest.raises(fc.FormhpConstructError, match="the CPU tier would be empty"):
        fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480, 16144, 16144), external_cards=0))


def test_a_plan_that_fits_is_bit_identical_with_and_without_the_clip(monkeypatch):
    out = {}
    for sw in ("0", "1"):
        monkeypatch.setenv("FLLIPER_FORMHP_SLOTS_CLIP", sw)
        b = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480)))
        out[sw] = (b.capacity, tuple(b.plan.slots), b.notes)
    assert out["0"] == out["1"] and out["1"][0][fc.TIER_CPU] > 0, "sum(slots) <= E: nothing is touched"
    c0 = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(25920, 16792, 17376, 16144, 16144), external_cards=2))   # the real rank-gpu-memory-mib: fits too
    assert c0.capacity[fc.TIER_CPU] >= 0


# ---------------------------------------------------------------------------------------------------------------- the next constructions of rank 3 / 4 on the same plan
@pytest.mark.parametrize("fixture_plan", ["world", "clipped"])
def test_the_members_expert_assignment_matches_the_plans_slots_for_every_layer(monkeypatch, fixture_plan):
    """``finish_tier_modules`` builds the 1cat library from ``onecat_assignment(boot, role)``; ``_onecat_tier_experts`` (construct_rank) then compares its rows with ``boot.slots_of(role, layer)``.
    Both read the plan the dry run above solved -- so a plan (clipped or not) must give them the same numbers, or the boot would stop one step after this one."""
    if fixture_plan == "world":
        boot = _prepare(monkeypatch, 3, _env_of_rank(3))
    else:
        boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480, 16144, 16144), external_cards=0))
    for role in ("peer3", "peer4"):
        assign = fc.onecat_assignment(boot, role)
        assert sorted(assign) == list(range(boot.num_layers))
        for L in range(boot.num_layers):
            assert len(assign[L]) == int(boot.slots_of(role, L)), f"{role} layer {L}: the library would hold {len(assign[L])} rows, the plan gave {boot.slots_of(role, L)}"
        assert sum(len(v) for v in assign.values()) > 0 or fixture_plan == "clipped"
