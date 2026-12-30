"""formhp-slots-1026: the Form B plan books MEASURED posts, not section 2.3's guesses (CPU only, no device).

Sources (the boots' own lines, /srv/flliper/docker-acceptance/nf-formb/evidence):
  formb16/18 (image 16c0becba, 134/137/137): KV pool cell_size=13056 x 262144 rows; "mamba state pool=0.384,
      speculative intermediate state=0.025"; draft census 1.25 GiB on the card; worst host state card_free 1259 MiB
      (reserved 29688, allocated 28644); peer ledger total 19.585 free 1.779 reserved 17.465 experts 16.933 GiB.
  formb12 (the only formb boot with a 4096-row chunk): reserved - allocated 1918 MiB at card_free 455 MiB, load
      leftover 0.611 GiB -> a 4096-row chunk leaves +747 MiB of cache over formb16's small chunks.
What changes:
  * host runtime 4.00 [guess] -> 4.56 GiB measured (the 134-slot plan ended at ~0.45 GiB free on formb12, not 1.00);
  * peer runtime + dispatch 1.75 + 0.20 -> 1.36 + 0.08 (measured idle bytes + a computed 2048-row sub-chunk);
  * KV cell 14143 (NEXTN, MTP layer inside) -> 13056 target cell, the MTP layer's 1088 B only under drafter=mtp;
  * gdn/spec state 0.25 -> 0.409, DFlash2 weights 1.2 -> 1.25 GiB on the card;
  * a built vision tower books its encode transient (largest image) next to its post;
  * the user reserve is deducted per card BEFORE the slots are bought (the peers build no pool).
"""

import dataclasses
import json
from types import SimpleNamespace

import pytest

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_plan as fp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

GIB = 2.0**30
MIB = 2.0**20
CARDS = (32607, 20480, 20480)
FP8_SAVING = 3.3125312  # the checkpoint's measured FP8 set (both NVFP4 exports)
DRAFT_KV = 60.7 / 1024  # formb16 "exact draft KV 60.7 MiB"


@pytest.fixture(autouse=True)
def _no_wide_round(monkeypatch):
    """nemochonk-1223: the boots these numbers are from recorded no one-request round (test_formhp_wide_round_1223 pins what it books)."""
    monkeypatch.setenv("FLLIPER_FORMHP_WIDE_ROUND", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "0")                    # (nor did they count penalties, and the engine's recordings stood with the formula's 8 MiB: test_formhp_recordings_book_1224)
    monkeypatch.setattr(fp, "cxxloop_record_pool_mib", lambda: fp.CXXLOOP_RECORD_POOL_MIB)


@pytest.fixture(autouse=True)
def _no_ledger_leak():
    """07.11.: formhp_prepare_process / solve_boot_plan arm the process' VRAM ledger (card + plan ledger, OOM step 640 MiB) and
    left it armed -- a later test in the same process (test_formhp_stagedyn_1106) then read that OOM step in
    ``lend_keep_floor_bytes``. Every test here restores both ledger slots and the process boot to what it found."""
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


def _boot(**kw):
    return fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, **kw))


def _formb16_posts(**kw):
    """The posts a formb16-style boot solves with: measured posts + the checkpoint's measured FP8 set."""
    # formb16 ran before the prefill-transient posts of formhp-dense-1026 (the hc mix block peak, the PLE short conv): they are pinned in
    # test_hc_mix_transient_1026 / test_ple_short_conv_transient_1026, the formb16 reproduction below books neither
    return dataclasses.replace(fp.FormHPPosts.measured_formb(mtp_gib=4.856), dense_fp8_savings_gib=FP8_SAVING,
                               **{"hc_mix_transient_gib": 0.0, "ple_conv_transient_gib": 0.0, **kw})


# --------------------------------------------------------------------------- the measured posts
def test_measured_posts_carry_the_boot_numbers():
    p = fp.FormHPPosts.measured_formb(mtp_gib=4.856)
    m = fp.FORMB_MEASURED_POSTS
    assert m["host_runtime_mib"] == 3922 + 747
    # formhp-planer-1026: the allocator cache left the runtime lump and is its own MEASURED post (worst PEAK
    # reserved - allocated of the measured boots, formb12 1918 MiB at a 4096-row chunk)
    # formhp-pdconc-1029 (36f0282bf): the host runtime lump also carries the side-thread booking, the PF2b
    # regions and the host-side exchange/lane/zone bytes next to the formb16 non-cache census; the measured
    # value follows those terms (3.35 on the rig box, 2.89 in a bare env) -- read it from the same helpers.
    assert p.host_runtime_gib == pytest.approx(
        (fp.HOST_RUNTIME_NONCACHE_MIB + fp.pdconc_side_mib() + fp.draft_vocab_mib() + fp.pf2b_regions_mib(True)
         + (fp.EXCHANGE_REGION_HOST_BYTES + fp.pdconc_lane_bytes() + fp.swap_host_zone_bytes()) / MIB) / 1024)
    assert p.allocator_cache_gib == pytest.approx(1918 / 1024)
    # formhp-planer-rig-1026: measured on the 32607-MiB card it was taken on, a named seed for an unknown card
    assert p.source_of("allocator_cache_gib")[0] == "seed" and "SEED" in p.source_of("allocator_cache_gib")[1]
    on_rig = fp.FormHPPosts.measured_formb(mtp_gib=4.856, host_total_mib=32607, peer_total_mib=20480)
    assert on_rig.source_of("allocator_cache_gib")[0] == "measured"
    assert on_rig.source_of("host_runtime_gib")[0] == "measured" and on_rig.source_of("peer_runtime_gib")[0] == "measured"
    assert m["peer_idle_non_expert_mib"] == 425 + 349 + 545
    # formhp-pdconc1b-lane-1029 + formhp-p2p: the peer dispatch post is the exchange region PLUS the lane D span
    # and the BAR1 swap region -- read it from the same helpers (the bare env books the exchange region alone).
    assert p.dispatch_buffer_gib == pytest.approx(
        (fp.EXCHANGE_REGION_PEER_BYTES + fp.pdconc_lane_bytes() + fp.swap_peer_post_bytes()) / GIB)
    # the exchange region is inside the measured idle bytes: booked once, as the dispatch post
    # formhp-pfhost-1028 (formb170g): the measured plan gap became a named part of the post; decomposition:
    assert p.peer_runtime_gib * 1024 == pytest.approx(1319 - fp.EXCHANGE_REGION_PEER_BYTES / MIB
                                                      + fp.peer_prefill_transient_mib() + fp.peer_cold_ring_mib()
                                                      + fp.peer_runtime_gap_mib()
                                                      # formhp-v100set-1110 B4: the 3080 prefill graph pieces' plan seed
                                                      # (60 MiB per 3080, read from the helper) is its own named part
                                                      + fp.peer_pf_pieces_seed_mib())
    assert p.kv_bytes_per_token == 13056 and p.kv_mtp_extra_bytes_per_token == 1088
    assert p.gdn_spec_state_gib == pytest.approx(0.409, abs=1e-3)
    assert p.dflash2_gib == pytest.approx(1.25)
    assert p.corridor_gib == 1.0
    assert "measured" in p.source and "measured" in p.host_runtime_lump_note


def test_the_kv_post_is_the_attention_cell_and_the_mtp_layer_only_under_mtp():
    p = fp.FormHPPosts.measured_formb(mtp_gib=4.856)
    assert p.kv_gib_for("dflash2") == pytest.approx(13056 * 262144 / GIB) == pytest.approx(3.1875)
    assert p.kv_gib_for("mtp") == pytest.approx((13056 + 1088) * 262144 / GIB)
    # the old NEXTN cell overbooked the DFlash2 default by ~0.27 GiB (formhp-mtp-1026 open point)
    spec = fp.FormHPPosts.section_2_3(mtp_gib=4.856)
    assert spec.kv_gib_for("dflash2") == spec.kv_gib_for("mtp") == pytest.approx(14143 * 262144 / GIB)
    assert spec.kv_gib_for("dflash2") - p.kv_gib_for("dflash2") == pytest.approx(0.2654, abs=1e-3)


def test_computed_transients():
    # 2048 x 10 lanes: cache13 100 + cache2 25 + in/out 30 + align 0.4 MiB
    assert fp.peer_prefill_transient_mib() == pytest.approx(155.4, abs=0.1)
    # 65 536 patches: pixels 576 + block input/residual 288 + fc1/act 1076 + rotary 36 MiB
    assert fp.vision_encode_transient_mib() == pytest.approx(1976.0)
    assert fp.vision_encode_transient_mib(max_pixels=4 * 1024 * 1024) == pytest.approx(1976.0 / 4)


# --------------------------------------------------------------------------- the slots
def test_formb16_cards_buy_128_142_142_and_keep_the_corridor(monkeypatch):
    # the formb16 boot ran before formhp-peercold-1026 booked the peers' cold ring (test_formhp_peercold_1026 pins that post)
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_VOCAB", "0")  # the boot had no list for its draft (2 MiB of the runtime lump)
    # formhp-planer-1026: 129 -> 128 host slots -- the allocator cache is booked as MEASURED (formb12 worst 1918 MiB,
    # formb22 1896 MiB at 93 MiB card free), 127 MiB above the old derived 1044 + 747
    b = _boot(posts=_formb16_posts(dflash2_draft_kv_gib=DRAFT_KV), vision_built=False)
    # 10.11 re-pin (head 02ff1c123): the peer floors now deduct near-OOM 400 + the seeded OOM step next to the
    # user reserve (formhp-vramledger-1029 seeds), the peers lose slots to the booked cold ring; recomputed on
    # the gate box: host buys 92, the peers 138 / 138, the external partner 144.
    # 10.11 re-pin 2 (v100set @713f2140e): the 60 MiB pieces seed per 3080 (formhp_plan.peer_pf_pieces_seed_mib, the
    # sum stays 512 MiB) costs the peers one slot each and moves the partner: {0: 92, 1: 137, 2: 137, 3: 146}.
    assert b.capacity == {0: 92, 1: 137, 2: 137, 3: 146}
    assert b.plan.residency_total == 366  # 368 -> 366 with the pieces seed: one slot less on each 3080 (138 -> 137)
    host, peer = b.plan.expert_gib[0], b.plan.expert_gib[1]
    # what is left after the floor is extra headroom on top of the 1.00 corridor, never a deficit
    assert 0 <= host - b.capacity[0] * b.plan.geometry.slot_gib < b.plan.geometry.slot_gib
    assert 0 <= peer - b.capacity[1] * b.plan.geometry.slot_gib < b.plan.geometry.slot_gib
    lines = "\n".join(fc.plan_lines(b))
    # 10.11 re-pin (head 02ff1c123): dense + head moved to checkpoint BF16 (formhp-densebf16-1030) and the hc mix
    # transient left the fixed line (formhp-hostslots-1026); recomputed from the line on this tree.
    assert "host posts: dense 6.850 + embed/head 2.370 + drafter 1.309 + kv 3.188 (13056 B/token x 262144" in lines
    assert "runtime 3.352 + allocator cache 1.873 + corridor 1.00" in lines  # gate box (build machine): side-thread + PF2b bookings ride the runtime lump (formhp-pdconc-1029, formhp-pf2b-runner-1108)
    # v100set @713f2140e: 1.763 + the 60 MiB pieces seed (60 / 1024 = 0.0586 GiB, fp.peer_pf_pieces_seed_mib) = 1.822
    # qwen-1226: the pieces are counted, 87 MiB instead of 60: 1.822 -> 1.848
    assert "peer posts: runtime 1.848 + dispatch 0.179 + corridor 1.00" in lines
    assert f"RESIDENT {b.plan.residency_total} of 512" in lines


def test_the_old_134_slot_host_does_not_keep_the_corridor_at_a_4096_row_chunk():
    """Danger direction: formb12 ended at 455 MiB free. Against the measured posts the 134-slot host leaves less than
    the corridor, so the measured plan must buy fewer host slots than the guess did."""
    posts = _formb16_posts(dflash2_draft_kv_gib=DRAFT_KV)
    b = _boot(posts=posts, vision_built=False)
    slot = b.plan.geometry.slot_gib
    free_at_134 = b.plan.cards[0].budget_gib - (b.plan.fixed_gib[0] - posts.corridor_gib) - 134 * slot
    assert free_at_134 < posts.corridor_gib - 0.4  # ~0.45 GiB, the formb12 reading
    assert b.plan.slots[0] < 134


def test_the_drafter_switch_moves_only_the_host():
    dfl = _boot(posts=_formb16_posts(dflash2_draft_kv_gib=DRAFT_KV), vision_built=False)
    mtp = _boot(posts=_formb16_posts(mtp_gib=1.487), vision_built=False, drafter="mtp")
    assert mtp.plan.slots[1:] == dfl.plan.slots[1:]
    # MTP: weights 1.487 + its KV layer 0.266 vs DFlash2 1.309
    assert mtp.plan.fixed_gib[0] - dfl.plan.fixed_gib[0] == pytest.approx(1.487 + 1088 * 262144 / GIB - 1.309,
                                                                          abs=1e-3)


def test_a_built_tower_books_its_encode_transient_on_the_host():
    on = _boot(posts=_formb16_posts(dflash2_draft_kv_gib=DRAFT_KV))
    off = _boot(posts=_formb16_posts(dflash2_draft_kv_gib=DRAFT_KV), vision_built=False)
    p = on.plan.posts
    assert on.plan.fixed_gib[0] == pytest.approx(off.plan.fixed_gib[0] + p.vision_gib + p.vision_transient_gib)
    assert on.plan.fixed_gib[1:] == off.plan.fixed_gib[1:]
    lines = "\n".join(fc.plan_lines(on))
    assert "vision encode transient 1.930" in lines and "encode transient 1.930 GiB (largest image" in lines
    # the spec posts book no transient (section 2.3 reproduces as before)
    assert fp.FormHPPosts.section_2_3(mtp_gib=2.51).vision_transient_gib == 0.0


def test_the_processor_limit_sizes_the_transient(tmp_path):
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({"size": {"longest_edge": 4 * 1024 * 1024}}))
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": {
        "patch_size": 16, "temporal_patch_size": 2, "in_channels": 3, "hidden_size": 1152, "intermediate_size": 4304,
        "num_heads": 16}}))
    mib, px = fc._vision_transient_mib_of_dir(str(tmp_path))
    assert px == 4 * 1024 * 1024 and mib == pytest.approx(1976.0 / 4)
    assert fc._vision_transient_mib_of_dir(str(tmp_path / "missing")) is None


# --------------------------------------------------------------------------- the user reserve
def test_the_user_reserve_is_deducted_per_card_before_the_slots():
    base = _boot(posts=_formb16_posts(dflash2_draft_kv_gib=DRAFT_KV), vision_built=False)
    res = _boot(posts=_formb16_posts(dflash2_draft_kv_gib=DRAFT_KV), vision_built=False, user_reserve_mib=(0, 512, 0))
    assert res.plan.cards[1].budget_mib == 20480 - 512 and res.plan.cards[0].budget_mib == 32607
    assert res.plan.slots[0] == base.plan.slots[0] and res.plan.slots[2] == base.plan.slots[2]
    assert res.plan.slots[1] < base.plan.slots[1]
    # the reserve stays free: the slots fit in the budget left after it
    slot = res.plan.geometry.slot_gib
    assert res.plan.fixed_gib[1] + res.plan.slots[1] * slot <= (20480 - 512) / 1024
    assert any("user reserve [0, 512, 0] MiB deducted" in n for n in res.notes)
    assert not any("user reserve" in n for n in base.notes)


def test_prepare_process_gathers_each_ranks_reserve_and_the_context(monkeypatch):
    seen = {}

    class Group:
        pass

    def gather(group, obj, label, **kw):
        seen["obj"] = obj
        return [(32607, 0), (20480, 256), (20480, 0)]

    import flliper.srt.distributed as dist_mod
    import flliper.srt.layers.moe.formhp_transport as ft
    import flliper.srt.runtime_context as rc

    monkeypatch.setattr(fc.fw, "formhp_active", lambda: True)
    monkeypatch.setattr(dist_mod, "get_tp_group", lambda: Group())
    monkeypatch.setattr(ft, "bounded_gather_object", gather)
    monkeypatch.setattr(fc, "_card_total_mib", lambda mr: 32607)
    monkeypatch.setattr(rc, "get_server_args", lambda: SimpleNamespace(
        model_path="", max_total_tokens=131072, context_length=262144, enable_multimodal=False))
    monkeypatch.setattr(fc, "_plan_draft_kv_gib", lambda mr: None)
    runner = SimpleNamespace(tp_size=3, tp_rank=0, gpu_id=0, is_draft_worker=False,
                             _formhp_user_reserve_mib=lambda: 0)
    try:
        boot = fc.formhp_prepare_process(runner)
    finally:
        fc.set_process_boot(None)
    # the gather tuple grew since (more per-rank fields after total and reserve); this test pins the first two
    assert seen["obj"][:2] == (32607, 0)
    assert boot.inputs.user_reserve_mib == (0, 256, 0)
    # the floor on a peer card is the user reserve PLUS the near-OOM line since formhp-vramledger-1029 (400):
    # 20480 - 256 - 400 = 19824
    assert boot.plan.cards[1].budget_mib == 20480 - 256 - 400
    assert boot.plan.posts.context_tokens == 131072  # the pool is clamped to --max-total-tokens


def test_plan_context_tokens_prefers_the_pool_clamp():
    assert fc._plan_context_tokens(SimpleNamespace(max_total_tokens=262144, context_length=131072)) == 262144
    assert fc._plan_context_tokens(SimpleNamespace(max_total_tokens=None, context_length=131072)) == 131072
    assert fc._plan_context_tokens(SimpleNamespace()) is None
    assert fc._rank_user_reserve_mib(SimpleNamespace(_formhp_user_reserve_mib=lambda: 384)) == 384
    assert fc._rank_user_reserve_mib(SimpleNamespace()) == 0
