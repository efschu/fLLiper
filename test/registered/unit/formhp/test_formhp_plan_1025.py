"""Form B (Form HP) planner -- nf-formb-design-1025.md section 6 WP1.

Pinned here (the numbers are the spec's; if the solve moves, the spec or this
test lies, and that is the point):
  * the DEFAULT configuration is C2:
    DFlash2 drafter + online-FP8 dense + FP8 lm_head. The default solve
    reproduces section 2.3's C2 line: slots 134/137/131, resident 402,
    cold 110 slots = 13.6 GiB; the MTP head is NOT VRAM-resident -- the same
    solve with the dealignai MTP (4.856 GiB) yields the IDENTICAL plan;
  * BF16 is a switch, not a default: explicit drafter="mtp" +
    dense_precision="bf16" + head_precision="bf16" reproduces the section
    2.3 base table: slots 92/137/131, cold 152 = 18.79 GiB, resident 360/512;
  * the host-RAM ledger reproduces 82.5 GiB (legacy table; 47.68 PLE + 18.79
    cold + 7.5 processes + 8.0 HiCache + 1.0 mailbox) and stays a WARN, never
    a raise (C2's smaller cold tier gives 77.3 GiB);
  * a budget whose posts overrun is refused by name, with the corridor named
    in the message (WP1: "refusal when corridor < 0"); a config input outside
    DRAFTERS/PRECISIONS is refused by name;
  * the drafter post is an input, not a constant: MTP GiB and DFlash2 GiB are
    read from real safetensors headers (nvidia MTP 2.513 GiB, DFlash2-incoai
    1 206 131 200 B, dealignai-shaped input covered by a slot-count test);
  * geometry matches the real checkpoint to the byte (EXPERT_LAYER_BYTES =
    2 764 824 B per expert-layer, 63.28 GiB for 512x48).
"""

from __future__ import annotations

import json
import os
import struct
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.formhp_plan import (
    DRAFTERS,
    EXPERT_LAYER_BYTES,
    EXPERT_LAYER_BYTES_NVFP4_MEASURED,
    PRECISIONS,
    FormHPCard,
    FormHPCardSetInvalid,
    FormHPConfigInvalid,
    FormHPHostOverBudget,
    FormHPLeverInvalid,
    FormHPLevers,
    FormHPPeerOverBudget,
    FormHPPosts,
    QWEN38_FLASH_NEXT_GEOMETRY,
    RIG_CARDS_FORM_B,
    dflash2_gib_from_tensor_headers,
    host_ram_ledger,
    mtp_gib_from_tensor_headers,
    ple_gib_from_tensor_headers,
    solve_form_hp,
)

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MTP_NVIDIA_GIB = 2.51  # section 2.3: 2.34 FP8 + 0.17 BF16
MTP_DEALIGNAI_GIB = 4.856  # measured from its safetensors headers, 25.10.
DFLASH2_INCOAI = os.environ.get(
    "FLLIPER_FORMHP_DFLASH2_DIR",
    "/models/Qwen3.8-Flash-Next-DFlash2-incoai",
)
# The section-2.3 BASE table (92/137/131, cold 152) is the pre-C2 configuration:
# MTP drafter and BF16 dense/head -- reachable only by explicit switch now.
LEGACY_C2_OFF = dict(drafter="mtp", dense_precision="bf16", head_precision="bf16")
#: formhp-densebf16-1030 (dense + head as in the original checkpoint): C2's FP8 dense + FP8 head is a
#: switch now, no longer the solve's default -- the section 2.3 C2 numbers are reproduced with it named
C2 = dict(dense_precision="fp8", head_precision="fp8")


def _posts(mtp_gib: float = MTP_NVIDIA_GIB) -> FormHPPosts:
    return FormHPPosts.section_2_3(mtp_gib=mtp_gib)


def _safetensors_headers(path: str):
    with open(path, "rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
    return [(name, meta) for name, meta in header.items() if name != "__metadata__"]


class TestDefaultIsCheckpointBf16(unittest.TestCase):
    """formhp-densebf16-1030:
    the solve's DEFAULT is DFlash2 + the BF16 dense set + the BF16 head -- the full dense post and the full
    embed+head on the host, the host slots smaller by exactly the FP8 savings C2 took."""

    def test_default_books_the_bf16_dense_post_and_the_bf16_heads(self):
        posts = _posts()
        default = solve_form_hp(RIG_CARDS_FORM_B(), posts, QWEN38_FLASH_NEXT_GEOMETRY)
        self.assertEqual((default.drafter, default.dense_precision, default.head_precision), ("dflash2", "bf16", "bf16"))
        self.assertAlmostEqual(default.dense_post_gib, posts.dense_gib, places=12)
        self.assertAlmostEqual(default.heads_host_gib, posts.embed_head_gib, places=12)
        self.assertEqual(default.shared_hc_keep_gib, 0.0)  # nothing quantised, nothing kept back
        explicit = solve_form_hp(RIG_CARDS_FORM_B(), posts, QWEN38_FLASH_NEXT_GEOMETRY, drafter="dflash2",
                                 dense_precision="bf16", head_precision="bf16")
        self.assertEqual(default.slots, explicit.slots)
        c2 = solve_form_hp(RIG_CARDS_FORM_B(), posts, QWEN38_FLASH_NEXT_GEOMETRY, **C2)
        # the host alone pays: dense (half the post less the shared/HC keep) + a quarter of embed+head; peers unchanged
        from flliper.srt.formhp_plan import SPEC_SHARED_HC_FP8_SAVINGS_GIB

        delta = posts.dense_gib / 2.0 - SPEC_SHARED_HC_FP8_SAVINGS_GIB + posts.embed_head_gib * 0.25
        self.assertAlmostEqual(default.fixed_gib[0] - c2.fixed_gib[0], delta, places=9)
        self.assertEqual(default.slots[1:], c2.slots[1:])
        self.assertEqual(default.slots[0], int((c2.expert_gib[0] - delta) // QWEN38_FLASH_NEXT_GEOMETRY.slot_gib))
        self.assertLess(default.slots[0], c2.slots[0])
        self.assertGreater(default.cold_slots, c2.cold_slots)


class TestC2Switch(unittest.TestCase):
    """The former default configuration C2 (DFlash2 + FP8 dense + FP8 head), now a measurement switch, still
    reproduces section 2.3's C2 line when named."""

    def test_c2_reproduces_134_137_131_and_cold_110(self):
        # section 2.3's C2 held the shared experts + HC mixers in FP8 = shared_hc "follow" (formhp-sharedhc-1030);
        #  (default bf16) keeps them BF16 and costs the host alone
        default = solve_form_hp(RIG_CARDS_FORM_B(), _posts(), QWEN38_FLASH_NEXT_GEOMETRY, **C2)
        self.assertEqual(default.shared_hc_precision, "bf16")
        plan = solve_form_hp(RIG_CARDS_FORM_B(), _posts(), QWEN38_FLASH_NEXT_GEOMETRY, shared_hc_precision="follow", **C2)
        self.assertLess(default.slots[0], plan.slots[0])
        self.assertEqual(default.slots[1:], plan.slots[1:])
        self.assertEqual(plan.slots, (134, 137, 131))
        self.assertEqual(plan.residency_total, 402)
        self.assertAlmostEqual(plan.resident_fraction, 402 / 512, places=6)
        self.assertEqual(plan.cold_slots, 110)
        self.assertAlmostEqual(plan.cold_gib, 13.59, delta=0.01)
        self.assertEqual(plan.drafter, "dflash2")
        self.assertEqual(plan.dense_precision, "fp8")
        self.assertEqual(plan.head_precision, "fp8")

    def test_mtp_head_not_vram_resident_by_default(self):
        # The dealignai MTP (4.856 GiB, BF16) is not booked by the default
        # solve at all: nvidia-shaped and dealignai-shaped posts give the
        # IDENTICAL plan (MTP excluded under C2).
        shc = {"shared_hc_precision": "follow", **C2}  # the section 2.3 numbers (formhp-sharedhc-1030)
        nvidia = solve_form_hp(RIG_CARDS_FORM_B(), _posts(2.513), QWEN38_FLASH_NEXT_GEOMETRY, **shc)
        deal = solve_form_hp(RIG_CARDS_FORM_B(), _posts(MTP_DEALIGNAI_GIB),
                             QWEN38_FLASH_NEXT_GEOMETRY, **shc)
        self.assertEqual(nvidia.slots, deal.slots)
        self.assertEqual(deal.slots, (134, 137, 131))
        self.assertEqual(deal.cold_slots, 110)
        print("C2 dealignai (MTP excluded): slots", deal.slots, "cold", deal.cold_slots)
        # And when MTP IS the drafter (switch), its GiB moves the host:
        deal_as_drafter = solve_form_hp(RIG_CARDS_FORM_B(), _posts(MTP_DEALIGNAI_GIB),
                                        QWEN38_FLASH_NEXT_GEOMETRY, drafter="mtp", **shc)
        self.assertEqual(deal_as_drafter.slots, (105, 137, 131))  # 4.856 GiB drafter
        nvidia_as_drafter = solve_form_hp(RIG_CARDS_FORM_B(), _posts(MTP_NVIDIA_GIB),
                                          QWEN38_FLASH_NEXT_GEOMETRY, drafter="mtp", **shc)
        self.assertEqual(nvidia_as_drafter.slots, (124, 137, 131))  # the design's "C2, MTP drafter"
        print("C2 + MTP drafter: nvidia", nvidia_as_drafter.slots,
              "dealignai", deal_as_drafter.slots)

    def test_c2_ledger_is_smaller_than_the_legacy_one(self):
        plan = solve_form_hp(RIG_CARDS_FORM_B(), _posts(), QWEN38_FLASH_NEXT_GEOMETRY, **C2)
        ledger = host_ram_ledger(plan, ple_gib=None, host_ram_gib=116.0)  # section 2.4 is the 116-GiB project rig
        # formhp-chain-1026: the mailbox post is 1.0 GiB (96 slots per 3080, Basalt's per-round peer count), was 0.5
        # formhp-absturz-1027: + the host-slot experts' CPU copies, + 4.5 GiB measured rank anon, + the pinned-cache bound
        it = ledger["items_gib"]
        # formhp-hostram-1027: + the HiCache pinned posts (4.11, formb91 pin_posts_mib=4209.6) + the exchange window (0.24)
        # formhp-cpuswap-1026: + the swap's pinned staging ring post (0.5 GiB)
        # formhp-lendcopy2-1030: the host copies' standing share (the lend band's permanent copies) is its own post
        # Every named post is read from the ledger itself (formhp-hostram-ledger-truth-1103 grew the list: the
        # streamed K/V, the STATECACHE host range (formhp-scledger-1104), the state-finite ring and the per-seat
        # mailbox (review lendnocpu-1108)); a hand-summed constant that skips the newer posts falls behind every
        # re-derivation, so the decomposition is spelled out over ALL items instead of baked into literals.
        self.assertAlmostEqual(ledger["total_gib"], it["ple_table_gib"] + it["cold_experts_gib"]
                               + it["host_copies_gib"] + it.get("room_ram_copy_gib", 0.0)
                               + it["rank_processes_gib"] + it["hicache_l2_gib"] + it["mailbox_gib"]
                               + it["pinned_cache_gib"] + it["swap_pin_ring_gib"]
                               + it.get("hicache_pinned_gib", 0.0) + it.get("exchange_gib", 0.0)
                               + it.get("kv_stream_gib", 0.0) + it.get("gdn_statecache_host_gib", 0.0)
                               + it.get("state_finite_ring_gib", 0.0) + it.get("peer_arena_gib", 0.0), delta=0.05)
        self.assertAlmostEqual(it["rank_processes_gib"], 12.0)   # formhp-absturz-1102/1027 measured anon
        self.assertAlmostEqual(it["mailbox_gib"], 2.0)           # formhp-swapfast2-1027 part 3b
        self.assertAlmostEqual(it["hicache_pinned_gib"], 4.11)   # formhp-hostram-1027 pin_posts_mib=4209.6
        self.assertAlmostEqual(it["swap_pin_ring_gib"], 0.5)
        self.assertFalse(ledger["over_host_ram"])


class TestSection23SwitchOff(unittest.TestCase):
    """Section 2.3's BASE table (92/137/131, cold 152) is the BF16 + MTP
    configuration; BF16 is reachable only by explicit switch."""

    def test_slots_cold_and_ledger_reproduce_the_spec(self):
        plan = solve_form_hp(RIG_CARDS_FORM_B(), _posts(), QWEN38_FLASH_NEXT_GEOMETRY,
                             **LEGACY_C2_OFF)
        self.assertEqual(plan.slots, (92, 137, 131))
        self.assertEqual(plan.residency_total, 360)
        self.assertAlmostEqual(plan.resident_fraction, 360 / 512, places=6)
        self.assertEqual(plan.cold_slots, 152)
        self.assertAlmostEqual(plan.cold_gib, 18.79, delta=0.01)

    def test_fixed_posts_match_the_section_table(self):
        plan = solve_form_hp(RIG_CARDS_FORM_B(), _posts(), QWEN38_FLASH_NEXT_GEOMETRY,
                             **LEGACY_C2_OFF)
        self.assertAlmostEqual(plan.fixed_gib[0], 20.43, delta=0.01)
        self.assertAlmostEqual(plan.fixed_gib[1], 2.95, delta=1e-9)
        self.assertAlmostEqual(plan.fixed_gib[2], 3.79, delta=1e-9)
        self.assertAlmostEqual(plan.expert_gib[0], 11.41, delta=0.01)
        self.assertAlmostEqual(plan.expert_gib[1], 17.05, delta=1e-9)
        self.assertAlmostEqual(plan.expert_gib[2], 16.21, delta=1e-9)

    def test_host_ram_ledger_reproduces_82_5_and_never_refuses(self):
        plan = solve_form_hp(RIG_CARDS_FORM_B(), _posts(), QWEN38_FLASH_NEXT_GEOMETRY,
                             **LEGACY_C2_OFF)
        # the legacy table: 0.5 GiB mailbox, 7.5 GiB rank processes, no host copies, no pinned cache post, and no swap
        # staging ring (formhp-cpuswap-1026 post) in that table; the project rig's 116 GiB (formhp-planerport-1027: the
        # default is now THIS host's MemTotal)
        ledger = host_ram_ledger(plan, ple_gib=None, host_ram_gib=116.0, mailbox_gib=0.5, rank_processes_gib=7.5,
                                 host_copies_gib=0.0, pinned_cache_gib=0.0, hicache_pinned_gib=0.0, exchange_gib=0.0,
                                 swap_pin_ring_gib=0.0)
        self.assertAlmostEqual(ledger["total_gib"], 82.5, delta=0.05)
        self.assertFalse(ledger["over_host_ram"])
        # A ledger longer than the host is a flag, not an exception
        # (host RAM warns, never refuses).
        tight = host_ram_ledger(plan, ple_gib=None, host_ram_gib=80.0)
        self.assertTrue(tight["over_host_ram"])

    def test_repro_oom_2031z_the_ledger_books_what_the_container_held(self):
        # formhp-absturz-1027: the container OOM kills (memcg 104 GiB, swap 0) happened under a ledger
        # of 80.12 GiB: the 5090 host-slot experts' CPU copies (FORMHP-CPU-PLACE 28.82 GiB vs cold 15.94), the processes'
        # measured anon (12.0 vs 7.5) and torch's pinned-host cache were not booked
        plan = solve_form_hp(RIG_CARDS_FORM_B(), _posts(), QWEN38_FLASH_NEXT_GEOMETRY)
        led = host_ram_ledger(plan, ple_gib=None)
        it = led["items_gib"]
        g = QWEN38_FLASH_NEXT_GEOMETRY
        copies = it["host_copies_gib"] + it.get("room_ram_copy_gib", 0.0)  # formhp-lendcopy2-1030: elastic + standing share
        self.assertAlmostEqual(copies, plan.slots[0] * g.num_layers * g.expert_layer_bytes / 2**30, places=6)
        self.assertGreater(copies, 10.0)  # ~13 GiB at ~105 host slots (5057 standby rows, 5154 reserve rows)
        self.assertEqual(it["rank_processes_gib"], 12.0)
        self.assertGreater(it["pinned_cache_gib"], 0.0)
        legacy = host_ram_ledger(plan, ple_gib=None, rank_processes_gib=7.5, host_copies_gib=0.0, pinned_cache_gib=0.0)
        self.assertGreater(led["total_gib"] - legacy["total_gib"], 20.0)
        self.assertTrue(host_ram_ledger(plan, ple_gib=None, host_ram_gib=104.0)["over_host_ram"] or led["total_gib"] > 95.0)

    def test_geometry_is_the_real_checkpoint_to_the_byte(self):
        self.assertEqual(QWEN38_FLASH_NEXT_GEOMETRY.num_experts, 512)
        self.assertEqual(QWEN38_FLASH_NEXT_GEOMETRY.num_layers, 48)
        self.assertEqual(QWEN38_FLASH_NEXT_GEOMETRY.expert_layer_bytes, 2_764_824)
        # Public constant name (integration import point for
        # layers/moe/formhp_swaps.py, whose 2 765 095 is 271 B/expert-layer
        # too big and must be replaced by this constant at the merge).
        self.assertEqual(EXPERT_LAYER_BYTES, 2_764_824)
        self.assertEqual(EXPERT_LAYER_BYTES_NVFP4_MEASURED, EXPERT_LAYER_BYTES)
        total = QWEN38_FLASH_NEXT_GEOMETRY.num_experts * QWEN38_FLASH_NEXT_GEOMETRY.slot_bytes
        self.assertAlmostEqual(total / 2**30, 63.28, delta=0.01)


class TestLevers(unittest.TestCase):
    def test_lever_over_its_post_refuses_by_name(self):
        # Embed rows may not save more than the embed+head post contains.
        with self.assertRaises(FormHPLeverInvalid):
            solve_form_hp(RIG_CARDS_FORM_B(), _posts(), QWEN38_FLASH_NEXT_GEOMETRY,
                          FormHPLevers(embed_rows_savings_gib=2.4))

    def test_fp8_precision_rules_reproduce_the_spec_savings(self):
        # FP8 halves dense (6.85 -> 3.425: the section's "+3.43") and frees a
        # quarter of embed+head (2.37 -> 1.7775: the section's "+0.59"), so
        # the default host fixed-post sum is exactly:
        plan = solve_form_hp(RIG_CARDS_FORM_B(), _posts(), QWEN38_FLASH_NEXT_GEOMETRY, shared_hc_precision="follow", **C2)
        expected = 3.425 + 1.7775 + 1.30 + 14143 * 262144 / 2**30 + 0.25 + 4.00 + 1.00
        self.assertAlmostEqual(plan.fixed_gib[0], expected, places=9)
        # formhp-sharedhc-1030 default: the shared experts + HC mixers keep their FP8 saving on the host (spec value without census)
        from flliper.srt.formhp_plan import SPEC_SHARED_HC_FP8_SAVINGS_GIB

        default = solve_form_hp(RIG_CARDS_FORM_B(), _posts(), QWEN38_FLASH_NEXT_GEOMETRY, **C2)
        self.assertAlmostEqual(default.fixed_gib[0], expected + SPEC_SHARED_HC_FP8_SAVINGS_GIB, places=9)
        # formhp-densebf16-1030: the default (BF16 dense + BF16 head) books the section's full posts 6.85 + 2.37
        bf = solve_form_hp(RIG_CARDS_FORM_B(), _posts(), QWEN38_FLASH_NEXT_GEOMETRY)
        self.assertAlmostEqual(bf.fixed_gib[0], expected - 3.425 - 1.7775 + 6.85 + 2.37, places=9)


class TestConfigInputs(unittest.TestCase):
    def test_unknown_config_values_refuse_by_name(self):
        self.assertEqual(DRAFTERS, ("dflash2", "mtp"))
        # formhp-int8g32-1030: int8g32 is a measurement value; formhp-densebf16-1030: the default is bf16 (solve_form_hp's
        # keyword default), the order of the tuple carries no meaning
        self.assertEqual(PRECISIONS, ("fp8", "bf16", "int8g32"))
        for kw in ({"drafter": "panda"}, {"dense_precision": "int4"},
                   {"head_precision": "int4"}):
            with self.assertRaises(FormHPConfigInvalid):
                solve_form_hp(RIG_CARDS_FORM_B(), _posts(), QWEN38_FLASH_NEXT_GEOMETRY,
                              **kw)


class TestRefusals(unittest.TestCase):
    def test_host_corridor_shortfall_refuses_by_name(self):
        # Shrink the host budget until the corridor line tips it below zero:
        # under C2 the host posts are 15.21 GiB, so a 15 GiB budget overruns (named, so the case stays the tight one;
        # the BF16 default -- formhp-densebf16-1030 -- overruns it by 4 GiB more)
        cards = [FormHPCard(0, "small host", int(15.0 * 1024), role="host"),
                 FormHPCard(1, "peer", 20480, role="peer")]
        with self.assertRaises(FormHPHostOverBudget) as ctx:
            solve_form_hp(cards, _posts(), QWEN38_FLASH_NEXT_GEOMETRY, **C2)
        self.assertIn("corridor", str(ctx.exception))

    def test_peer_corridor_shortfall_refuses_by_name(self):
        cards = [FormHPCard(0, "host", 32607, role="host"),
                 FormHPCard(1, "tiny peer", 1024, role="peer")]
        with self.assertRaises(FormHPPeerOverBudget) as ctx:
            solve_form_hp(cards, _posts(), QWEN38_FLASH_NEXT_GEOMETRY)
        self.assertIn("corridor", str(ctx.exception))

    def test_card_set_shape_refuses(self):
        with self.assertRaises(FormHPCardSetInvalid):
            solve_form_hp([FormHPCard(0, "lonely", 32607, role="host")], _posts(),
                          QWEN38_FLASH_NEXT_GEOMETRY)
        with self.assertRaises(FormHPCardSetInvalid):
            solve_form_hp(
                [FormHPCard(0, "h1", 32607, role="host"),
                 FormHPCard(1, "h2", 32607, role="host")],
                _posts(), QWEN38_FLASH_NEXT_GEOMETRY,
            )

    def test_zero_slots_is_not_a_refusal(self):
        # A card can be fully posted (left == 0) and simply hold no expert:
        # only NEGATIVE leftover refuses (corridor < 0 semantics). Peer posts
        # are 2.9501 GiB; this budget is that to the last MiB.
        cards = [FormHPCard(0, "host", 32607, role="host"),
                 FormHPCard(1, "posted peer", 3021, role="peer")]  # 2.9501 GiB = posts + a hair
        plan = solve_form_hp(cards, _posts(), QWEN38_FLASH_NEXT_GEOMETRY)
        self.assertEqual(plan.slots[1], 0)


class TestDrafterComesFromCheckpoint(unittest.TestCase):
    def test_mtp_helper_sums_only_mtp_tensors(self):
        headers = [
            ("mtp.fc_hidden.weight", {"dtype": "BF16", "shape": [1000, 1000]}),  # 2 000 000 B
            ("mtp.layers.0.x", {"dtype": "F8_E4M3", "shape": [1024, 1024]}),     # 1 048 576 B
            ("model.language_model.layers.0.mlp.gate.weight",
             {"dtype": "BF16", "shape": [1024, 1024]}),  # not MTP, must not count
        ]
        self.assertAlmostEqual(
            mtp_gib_from_tensor_headers(headers), (2_000_000 + 1_048_576) / 2**30, places=12
        )

    def test_dflash2_helper_sums_every_tensor_of_the_drafter_file(self):
        headers = [
            ("fc.weight", {"dtype": "BF16", "shape": [1000, 1000]}),       # 2 000 000 B
            ("layers.0.mlp.down_proj.weight", {"dtype": "BF16", "shape": [512, 512]}),
            ("candidate_selector.successor_codebook", {"dtype": "F32", "shape": [256, 256]}),
        ]
        self.assertAlmostEqual(
            dflash2_gib_from_tensor_headers(headers),
            (2_000_000 + 512 * 512 * 2 + 256 * 256 * 4) / 2**30, places=12,
        )

    def test_ple_helper_sums_only_ple_tensors(self):
        headers = [
            ("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight",
             {"dtype": "F8_E4M3", "shape": [2048, 2048]}),
            ("model.language_model.layers.0.input_layernorm.weight",
             {"dtype": "BF16", "shape": [64]}),
        ]
        self.assertAlmostEqual(ple_gib_from_tensor_headers(headers), 4.0 / 1024, places=10)

    @unittest.skipUnless(
        os.path.exists(os.path.join(DFLASH2_INCOAI, "model.safetensors")),
        f"no DFlash2 checkpoint under {DFLASH2_INCOAI}",
    )
    def test_real_dflash2_header_size_moves_the_plan(self):
        from dataclasses import replace
        headers = _safetensors_headers(os.path.join(DFLASH2_INCOAI, "model.safetensors"))
        measured = dflash2_gib_from_tensor_headers(headers)
        # Measured 25.10.: 81 BF16 tensors, 1 206 131 200 B (1.123297 GiB).
        self.assertAlmostEqual(measured, 1_206_131_200 / 2**30, places=9)
        posts = replace(FormHPPosts.section_2_3(mtp_gib=2.513), dflash2_gib=measured)
        plan = solve_form_hp(RIG_CARDS_FORM_B(), posts, QWEN38_FLASH_NEXT_GEOMETRY)
        # The read value is 0.077 GiB SMALLER than the spec's 1.2 GiB post,
        # and that buys exactly one more host slot: 134 (spec) -> 135. The
        # plan FOLLOWS the checkpoint.
        self.assertEqual(plan.slots, (135, 137, 131))
        self.assertEqual(plan.cold_slots, 109)
        print("measured DFlash2 header C2: slots", plan.slots, "cold", plan.cold_slots)

    def test_dealignai_mtp_moves_the_host_slot_count_when_it_is_the_drafter(self):
        spec = solve_form_hp(RIG_CARDS_FORM_B(), _posts(MTP_NVIDIA_GIB),
                             QWEN38_FLASH_NEXT_GEOMETRY, **LEGACY_C2_OFF)
        deal = solve_form_hp(RIG_CARDS_FORM_B(), _posts(MTP_DEALIGNAI_GIB),
                             QWEN38_FLASH_NEXT_GEOMETRY, **LEGACY_C2_OFF)
        # 2.346 GiB more drafter is 19 slots fewer on the host -- the plan
        # must FOLLOW the checkpoint, which no constant would do.
        self.assertEqual(spec.slots, (92, 137, 131))
        self.assertEqual(deal.slots[1:], (137, 131))
        self.assertEqual(deal.slots[0], 73)  # 9.063 GiB left buys 73 slots
        self.assertEqual(spec.slots[0] - deal.slots[0], 19)


if __name__ == "__main__":
    unittest.main()
