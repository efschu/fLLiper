"""formhp-resident-1026 -- more NF experts resident in Form B: what the plan books must be what the boot builds.

Evidence (formb12, boot_weg2_dkrnfnvfp4bbar1sw310260657_5dea20603f_1026_065748.D.log):
  * FORMHP-PLAN host fixed 19.22 = dense 6.85 + embed/head 2.37 + drafter[dflash2] 1.30 + kv 3.45 + gdn 0.25 + runtime
    4.00 + corridor 1.00 -> 102 slots; peers fixed 2.95 / 3.79 (+vision 0.84) -> 137 / 131; RESIDENT 370, COLD 142.
  * "MTP measured ... 4.856 GiB" is NOT in the host's 19.22 (drafter=dflash2) and ``weight_name_needed`` vetoes every
    ``mtp`` tensor before the read: rank 0's census has no mtp bytes (experts 12.61, linear_attn 3.89, other 1.21,
    hyper_connection 1.19, embed 1.18, lm_head 1.18, shared 0.44, gate 0.12, ple 0.06). Not booked, not loaded.
  * "Qwen3-VL vision tower NOT BUILT: --no-enable-multimodal" on TP0, TP1 AND TP2 (server args enable_multimodal=False);
    rank 2 census = experts 16.19 + other 0.06, ledger free 2.251 GiB vs rank 1's 1.505 at 137 slots -- the 0.84 GiB
    vision post bought nothing.
  * dense fp8 / head fp8 requested, DENSE_QUANT_WIRED = False -> BF16 priced. The merge of wip/formhp-fp8-1026 wires it.
"""

import dataclasses
import inspect
import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_construct as fc
from flliper.srt.formhp_loader_plan import (
    DEST_CPU_DRAFT,
    DEST_CPU_PINNED,
    DEST_NOT_BUILT,
    route_tensor_table,
)
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2, deal_placement
from flliper.srt.formhp_plan import FormHPCard, FormHPExpertGeometry, FormHPPosts, solve_form_hp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CARDS = (32607, 20480, 20480)  # formb12 NVML totals: 5090 host, 2 x 3080 peers
MTP_DEALIGNAI = 4.856
FP8_SAVING = 3.3125312  # dense_fp8_census_from_dir on both NVFP4 exports (formhp-fp8-1026)
DRAFT_KV = 60.7 / 1024  # formhp-hostplan-1026: 6213 window-pool rows x 10240 B


def _posts(**kw):
    return dataclasses.replace(FormHPPosts.section_2_3(mtp_gib=MTP_DEALIGNAI), dense_fp8_savings_gib=FP8_SAVING, **kw)


def test_formb12_before_is_what_the_boot_planned():
    # formb12 booked the vision post on peer2 (spec layout); vision_on="peer2" reproduces that plan (formhp-vision-1026)
    b = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, posts=FormHPPosts.section_2_3(mtp_gib=MTP_DEALIGNAI),
                                         dense_precision="bf16", head_precision="bf16", vision_on="peer2"))
    assert b.capacity == {TIER_HOST: 102, TIER_PEER1: 137, TIER_PEER2: 131, TIER_CPU: 142}
    assert [round(f, 2) for f in b.plan.fixed_gib] == [19.22, 2.95, 3.79]


def test_after_fp8_exact_draft_kv_and_no_vision_tower():
    # formb12's dense set held the shared experts + HC mixers in FP8 = shared_hc "follow" (formhp-sharedhc-1030)
    # formb12 booted FP8 dense + FP8 head (C2); formhp-densebf16-1030 made BF16 the default, so the FP8 arm is named
    fp8 = dict(dense_precision="fp8", head_precision="fp8")
    after = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, posts=_posts(), draft_kv_gib=DRAFT_KV,
                                             vision_built=False, shared_hc_precision="follow", **fp8))
    assert after.capacity == {TIER_HOST: 134, TIER_PEER1: 137, TIER_PEER2: 137, TIER_CPU: 104}
    assert [round(f, 2) for f in after.plan.fixed_gib] == [15.28, 2.95, 2.95]
    assert not any(c.carries_vision for c in after.plan.cards)
    assert after.plan.residency_total == 408
    assert any("vision tower NOT BUILT" in n and "134 slots instead of 127" in n for n in after.notes), after.notes
    # vision built (resident form, or no server args): formhp-vision-1026 books the post on the HOST
    kept = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, posts=_posts(), draft_kv_gib=DRAFT_KV, shared_hc_precision="follow",
                                            **fp8))
    assert kept.capacity == {TIER_HOST: 127, TIER_PEER1: 137, TIER_PEER2: 137, TIER_CPU: 111}
    assert kept.plan.cards[0].carries_vision and not kept.plan.cards[2].carries_vision
    assert any("vision tower BUILT on the HOST" in n and "127 slots instead of 134" in n for n in kept.notes), kept.notes
    # the default (shared experts + HC BF16): the host alone pays, the peers keep their slots
    shc = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, posts=_posts(), draft_kv_gib=DRAFT_KV, vision_built=False, **fp8))
    assert shc.capacity[TIER_HOST] < 134 and (shc.capacity[TIER_PEER1], shc.capacity[TIER_PEER2]) == (137, 137)
    # formhp-densebf16-1030 default (BF16 dense + BF16 head): the host pays the FP8 savings back, peers unchanged
    bf = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, posts=_posts(), draft_kv_gib=DRAFT_KV, vision_built=False))
    assert bf.capacity[TIER_HOST] < shc.capacity[TIER_HOST] and (bf.capacity[TIER_PEER1], bf.capacity[TIER_PEER2]) == (137, 137)


def test_mtp_is_neither_booked_nor_loaded_under_dflash2():
    with_mtp = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, posts=_posts()))
    no_mtp = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, posts=_posts(mtp_gib=0.0)))
    assert with_mtp.plan.fixed_gib == no_mtp.plan.fixed_gib and with_mtp.capacity == no_mtp.capacity
    assert any("MTP head 4.856 GiB" in n and "NOT booked and NOT loaded" in n for n in with_mtp.notes)
    assert not any("MTP head" in n for n in no_mtp.notes)
    # drafter=mtp books it on the host (and says nothing about not loading it)
    mtp = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, posts=_posts(), drafter="mtp"))
    assert mtp.plan.drafter_post_gib == pytest.approx(MTP_DEALIGNAI)
    assert not any("MTP head" in n for n in mtp.notes)
    # the loader veto the note relies on: every mtp name is skipped before the read
    from flliper.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration as M

    me = SimpleNamespace(language_model_only=False)
    for name in ("mtp.fc.weight", "mtp.layers.0.mlp.experts.3.gate_proj.weight", "mtp.norm.weight"):
        assert M.weight_name_needed(me, name) is False, name


def test_vision_built_follows_the_server_args_tristate():
    assert fc.vision_built_from_server_args(SimpleNamespace(enable_multimodal=False)) is False
    assert fc.vision_built_from_server_args(SimpleNamespace(enable_multimodal=None)) is True
    assert fc.vision_built_from_server_args(SimpleNamespace(enable_multimodal=True)) is True
    assert fc.vision_built_from_server_args(SimpleNamespace()) is True
    # the process plan passes it (same predicate the model build uses: qwen3_vl.vision_tower_forced_off)
    src = inspect.getsource(fc.formhp_prepare_process)
    assert "vision_built=vision_built_from_server_args(sa)" in src


def test_launcher_plan_follows_pdflip_vision():
    from flliper.srt.pdflip import formhp_launch as fl

    # formhp-vision-lease-1026: Form B's vision default is the LEASE (transient); resident is a stated option
    assert fl.options_from_namespace(SimpleNamespace()).vision == "transient"
    assert fl.options_from_namespace(SimpleNamespace(pdflip_vision="off")).vision == "off"
    cards = [SimpleNamespace(total_mib=t) for t in CARDS]
    off = "\n".join(fl.boot_plan_lines(cards, fl.FormHpOptions(vision="off")))
    res = "\n".join(fl.boot_plan_lines(cards, fl.FormHpOptions(vision="resident")))
    lease = "\n".join(fl.boot_plan_lines(cards, fl.FormHpOptions()))
    assert "rank 0 rank0 [host] budget" in lease and "vision tower LEASED on the HOST" in lease
    assert "rank 0 rank0 [host] budget" in off and "rank 2 rank2 [peer] budget" in off and "vision tower NOT BUILT" in off
    assert "rank 0 rank0 [host +vision] budget" in res and "rank 2 rank2 [peer] budget" in res
    assert "vision tower BUILT on the HOST" in res and "vision tower NOT BUILT" not in res


def test_loader_plan_routes_an_unbuilt_tower_nowhere():
    geom = FormHPExpertGeometry(num_experts=4, num_layers=2, expert_layer_bytes=1000, source="synthetic")
    posts = FormHPPosts(dense_gib=0.01, embed_head_gib=0.002, mtp_gib=500 / 2**30, kv_bytes_per_token=1000,
                        context_tokens=100, gdn_spec_state_gib=0.001, host_runtime_gib=0.01, peer_runtime_gib=0.01,
                        dispatch_buffer_gib=0.001, vision_gib=0.001, corridor_gib=0.001, source="synthetic")
    cards = [FormHPCard(0, "h", 4096, role="host"), FormHPCard(1, "p1", 4096, role="peer"),
             FormHPCard(2, "p2", 4096, role="peer", carries_vision=False)]
    rows = []
    for layer in range(2):
        for expert in range(4):
            base = f"model.language_model.layers.{layer}.mlp.experts.{expert}.gate_proj"
            rows += [(f"{base}.weight", 640, "e"), (f"{base}.weight_scale", 300, "e"),
                     (f"{base}.weight_scale_2", 30, "e"), (f"{base}.input_scale", 30, "e")]
    rows += [("mtp.fc_hidden.weight", 500, "m"), ("model.visual.blocks.0.mlp.linear_fc1.weight", 100, "v"),
             ("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight", 700, "p")]
    plan = solve_form_hp(cards, posts, geom, dense_precision="bf16", head_precision="bf16")
    placement = deal_placement(np.zeros((2, 4)), {TIER_HOST: 1, TIER_PEER1: 1, TIER_PEER2: 1, TIER_CPU: 1},
                               num_experts=4, num_layers=2, heat_source="flat")
    lp = route_tensor_table(rows, plan, placement, geom, posts, vision_built=False)
    assert lp.bytes_per_dest[DEST_NOT_BUILT] == 100
    assert lp.bytes_per_dest[DEST_CPU_PINNED] == 700  # the PLE table only, no tower bytes added to pinned RAM
    assert lp.bytes_per_dest[DEST_CPU_DRAFT] == 500
    old = route_tensor_table(rows, plan, placement, geom, posts)  # default: the off-GPU lever (pinned)
    assert old.bytes_per_dest[DEST_CPU_PINNED] == 800 and DEST_NOT_BUILT not in old.bytes_per_dest
