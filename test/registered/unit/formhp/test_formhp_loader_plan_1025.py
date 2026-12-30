"""Form B loader plan (WP7) -- nf-formb-design-1025.md section 6 row 7.

Pinned here:
  * the REAL local NVFP4 index (Qwen3.8-Flash-Next-NVFP4-nvidia, 299 545
    entries; header bytes only, never payloads): routed-expert total is
    63.28 GiB; per-tier expert bytes equal the WP1 slot counts x the WP2
    placement x the byte-exact slot size TO THE BYTE; every expert tensor is
    assigned exactly once; mtp -> host card ONLY under the drafter="mtp"
    switch -- under the DEFAULT config C2 (DFlash2) the MTP head is not
    VRAM-resident and goes to host RAM ("cpu:draft"); ple -> pinned host
    RAM, visual -> the vision peer (section 2.2);
  * the drafter is READ, not known: the plan reports the deviation against
    the posts it was solved with (nvidia MTP 2.513 GiB vs the spec post 2.51
    -> +0.003; a dealignai-shaped table shows its +2.3 GiB instead);
  * read order lists every shard exactly once and every shard carries the
    fadvise action (section 2.4 loader discipline);
  * ragged expert coverage, a missing expert, a duplicate tensor name and
    short tier bytes are each refused by name (synthetic tables, no files).

The real-index test skips cleanly off this box or without the model dir; the
synthetic tests always run.
"""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

from flliper.srt.formhp_plan import (
    FormHPCard,
    FormHPExpertGeometry,
    FormHPPosts,
    QWEN38_FLASH_NEXT_GEOMETRY,
    RIG_CARDS_FORM_B,
    solve_form_hp,
)
from flliper.srt.formhp_placement import (
    TIER_CPU,
    TIER_HOST,
    TIER_PEER1,
    TIER_PEER2,
    deal_placement,
    heat_from_ranking_json,
)
from flliper.srt.formhp_loader_plan import (
    DEST_CPU_COLD,
    DEST_CPU_DRAFT,
    DEST_CPU_PINNED,
    LoaderPlanError,
    build_loader_plan,
    read_tensor_table,
    route_tensor_table,
)

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

NF_MODEL_DIR = os.environ.get(
    "FLLIPER_FORMHP_NF_MODEL_DIR",
    "/models/Qwen3.8-Flash-Next-NVFP4-nvidia",
)
HEAT_FILE = os.environ.get(
    "FLLIPER_FORMHP_HEAT_FILE",
    "/srv/flliper/work/done/formhp-d-1025-heat-basalt-nvfp4.json",
)


def spec_plan():
    return solve_form_hp(RIG_CARDS_FORM_B(), FormHPPosts.section_2_3(mtp_gib=2.51),
                         QWEN38_FLASH_NEXT_GEOMETRY)


def spec_placement():
    plan = spec_plan()
    heat = None
    if os.path.exists(HEAT_FILE):
        heat = heat_from_ranking_json(HEAT_FILE)
    return plan, deal_placement(
        heat, {TIER_HOST: plan.slots[0], TIER_PEER1: plan.slots[1],
               TIER_PEER2: plan.slots[2], TIER_CPU: plan.cold_slots},
        num_experts=512, num_layers=48,
        heat_source="basalt ranking" if heat is not None else "flat fallback",
    )


class TestRealNvfp4Index(unittest.TestCase):
    def setUp(self):
        if not os.path.exists(os.path.join(NF_MODEL_DIR, "model.safetensors.index.json")):
            self.skipTest(f"no index under {NF_MODEL_DIR}")
        self.plan, self.placement = spec_placement()
        self.loader = build_loader_plan(NF_MODEL_DIR, self.plan, self.placement,
                                        QWEN38_FLASH_NEXT_GEOMETRY,
                                        FormHPPosts.section_2_3(mtp_gib=2.51))

    def test_routed_expert_total_is_63_28_gib(self):
        gib = self.loader.bytes_per_group["routed_experts"] / 2**30
        self.assertAlmostEqual(gib, 63.28, delta=0.01)

    def test_per_tier_bytes_match_plan_and_placement_to_the_byte(self):
        counts = self.placement.tier_counts()
        for tier, name in ((TIER_HOST, "host"), (TIER_PEER1, "peer1"),
                           (TIER_PEER2, "peer2"), (TIER_CPU, "cpu")):
            self.assertEqual(
                self.loader.expert_bytes_per_tier[tier],
                counts[tier] * QWEN38_FLASH_NEXT_GEOMETRY.slot_bytes,
                f"tier {name}",
            )
        self.assertEqual(sum(counts.values()), 512)

    def test_every_expert_tensor_assigned_exactly_once(self):
        counts = self.loader.expert_tensor_count_per_expert
        self.assertTrue(np.all(counts == counts[0]))
        self.assertEqual(int(counts[0]) * 512,
                         294_912)  # 48 layers x 3 proj x (w, ws, ws2, in) tensors
        self.assertGreater(self.loader.total_tensors, 294_912)  # plus non-expert

    def test_section_2_2_routing_of_mtp_ple_vision(self):
        # DEFAULT config C2 (DFlash2 drafter): the MTP head exists in the
        # checkpoint but is NOT VRAM-resident -- its bytes stay in host RAM,
        # separate from the cold expert arena.
        self.assertEqual(self.loader.bytes_per_group["mtp"], 2_698_026_496)  # 2.513 GiB
        self.assertEqual(self.loader.bytes_per_dest[DEST_CPU_DRAFT], 2_698_026_496)
        self.assertNotIn("mtp", str(self.loader.bytes_per_dest.get("gpu:rank0", "")))
        # With the drafter="mtp" switch the SAME bytes go to the host card:
        plan_mtp = solve_form_hp(RIG_CARDS_FORM_B(),
                                 FormHPPosts.section_2_3(mtp_gib=2.513),
                                 QWEN38_FLASH_NEXT_GEOMETRY, drafter="mtp")
        _, placement = spec_placement()
        loader_mtp = route_tensor_table(
            list(read_tensor_table(NF_MODEL_DIR)),
            plan_mtp, placement, QWEN38_FLASH_NEXT_GEOMETRY)
        self.assertGreaterEqual(loader_mtp.bytes_per_dest["gpu:rank0"], 2_698_026_496)
        self.assertNotIn(DEST_CPU_DRAFT, loader_mtp.bytes_per_dest)
        # PLE n-gram table pinned in host RAM
        self.assertEqual(self.loader.bytes_per_group["ple"], 51_265_925_402)  # 47.745 GiB
        self.assertEqual(self.loader.bytes_per_dest[DEST_CPU_PINNED], 51_265_925_402)
        # vision tower on the peer that carries it (rank 2)
        self.assertEqual(self.loader.bytes_per_group["visual"], 897_862_112)  # 0.836 GiB
        self.assertGreaterEqual(self.loader.bytes_per_dest["gpu:rank2"], 897_862_112)
        # cold tier lands in host RAM as planned
        self.assertEqual(self.loader.bytes_per_dest[DEST_CPU_COLD],
                         self.loader.expert_bytes_per_tier[TIER_CPU])

    def test_mtp_deviation_against_posts_is_measured_not_assumed(self):
        # nvidia MTP is 2.513 GiB vs the spec post 2.51: small deviation.
        self.assertIn("mtp", self.loader.deviations_gib)
        self.assertLess(abs(self.loader.deviations_gib["mtp"]), 0.01)
        # dense/embed_head posts are spec-rounded values; deviation stays small
        for key in ("embed_head", "dense"):
            self.assertLess(abs(self.loader.deviations_gib.get(key, 0.0)), 0.1)

    def test_read_order_and_fadvise_plan_cover_every_shard_once(self):
        from flliper.srt.formhp_loader_plan import read_tensor_table

        shards = {shard for _, _, shard in read_tensor_table(NF_MODEL_DIR)}
        self.assertEqual(sorted(self.loader.read_order), sorted(shards))
        self.assertEqual(len(self.loader.read_order), len(set(self.loader.read_order)))
        for rec in self.loader.shards:
            self.assertEqual(rec.fadvise, "DONTNEED")
        # expert-bearing shards are ordered by ascending layer (section 2.4)
        expert_layers = [r.min_expert_layer for r in self.loader.shards if r.min_expert_layer >= 0]
        self.assertEqual(expert_layers, sorted(expert_layers))
        # pinned-table shards stream last (they land in pinned memory)
        kinds = [r.kind for r in self.loader.shards]
        pinned_idx = [i for i, k in enumerate(kinds) if k == "pinned"]
        if pinned_idx:
            self.assertEqual(pinned_idx, list(range(len(kinds) - len(pinned_idx), len(kinds))))


class TestSyntheticRouting(unittest.TestCase):
    """Tiny geometry, byte-exact by construction; no files, no heat file."""

    GEOM = FormHPExpertGeometry(num_experts=4, num_layers=2, expert_layer_bytes=1000,
                                source="synthetic")
    POSTS = FormHPPosts(
        dense_gib=0.01, embed_head_gib=0.002, mtp_gib=500 / 2**30,  # exactly the table's MTP
        kv_bytes_per_token=1000, context_tokens=100, gdn_spec_state_gib=0.001,
        host_runtime_gib=0.01, peer_runtime_gib=0.01, dispatch_buffer_gib=0.001,
        vision_gib=0.001, corridor_gib=0.001, source="synthetic",
    )

    def _cards(self):
        return [FormHPCard(0, "h", 4096, role="host"),
                FormHPCard(1, "p1", 4096, role="peer"),
                FormHPCard(2, "p2", 4096, role="peer", carries_vision=True)]

    def _table(self, scalars=60):
        rows = []
        for layer in range(2):
            for expert in range(4):
                base = f"model.language_model.layers.{layer}.mlp.experts.{expert}"
                rows.append((f"{base}.gate_proj.weight", 640, "experts.safetensors"))
                rows.append((f"{base}.gate_proj.weight_scale", 300, "experts.safetensors"))
                rows.append((f"{base}.gate_proj.weight_scale_2", scalars // 2, "experts.safetensors"))
                rows.append((f"{base}.gate_proj.input_scale", scalars - scalars // 2,
                             "experts.safetensors"))
        rows += [
            ("mtp.fc_hidden.weight", 500, "mtp.safetensors"),
            ("model.visual.blocks.0.mlp.linear_fc1.weight", 100, "visual.safetensors"),
            ("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight",
             700, "ple.safetensors"),
            ("model.language_model.embed_tokens.weight", 300, "host.safetensors"),
            ("lm_head.weight", 300, "host.safetensors"),
            ("model.language_model.layers.0.mlp.gate.weight", 40, "host.safetensors"),
        ]
        return rows

    def _plan_placement(self):
        # This tiny table carries its drafter as mtp.* tensors and its POSTS
        # set mtp_gib to exactly those bytes, so it is an MTP-drafter world:
        # solve it with the explicit switch (the solve's default is C2 with a
        # separate DFlash2 file, which a different test below covers).
        plan = solve_form_hp(self._cards(), self.POSTS, self.GEOM,
                             drafter="mtp", dense_precision="bf16",
                             head_precision="bf16")
        # capacity 1/1/1 leaves the 4th expert cold
        placement = deal_placement(np.zeros((2, 4)), {TIER_HOST: 1, TIER_PEER1: 1, TIER_PEER2: 1,
                                                      TIER_CPU: 1},
                                   num_experts=4, num_layers=2, heat_source="flat")
        return plan, placement

    def test_routing_bytes_and_destinations(self):
        plan, placement = self._plan_placement()
        loader = route_tensor_table(self._table(), plan, placement, self.GEOM, self.POSTS)
        self.assertEqual(loader.bytes_per_group["routed_experts"], 4 * 2000)  # 4 slots
        self.assertEqual(loader.expert_bytes_per_tier,
                         {TIER_HOST: 2000, TIER_PEER1: 2000, TIER_PEER2: 2000, TIER_CPU: 2000})
        self.assertEqual(loader.bytes_per_group["mtp"], 500)
        self.assertEqual(loader.bytes_per_group["visual"], 100)
        self.assertEqual(loader.bytes_per_group["ple"], 700)
        self.assertEqual(loader.bytes_per_group["embed_head"], 600)
        self.assertEqual(loader.bytes_per_group["dense"], 40)
        self.assertEqual(loader.bytes_per_dest[DEST_CPU_PINNED], 700)
        self.assertGreaterEqual(loader.bytes_per_dest["gpu:rank2"], 100)  # vision peer
        self.assertGreaterEqual(loader.bytes_per_dest["gpu:rank0"], 500 + 600 + 40 + 2000)

    def test_per_layer_routing_with_disagreeing_layers(self):
        # Placement whose layers disagree (section 4.1: expert ids carry no
        # cross-layer meaning): layer 0 puts expert 0 on the host, layer 1
        # puts expert 3 there. Routing must follow EACH layer's own row, and
        # the per-tier byte check stays exact because COUNTS are uniform.
        plan, _ = self._plan_placement()
        placement = deal_placement(np.array([[3.0, 2.0, 1.0, 0.0],
                                             [0.0, 1.0, 2.0, 3.0]]),
                                   {TIER_HOST: 1, TIER_PEER1: 1, TIER_PEER2: 1,
                                    TIER_CPU: 1},
                                   num_experts=4, num_layers=2,
                                   heat_source="disagreeing")
        self.assertNotEqual(placement.tier_of[0].tolist(),
                            placement.tier_of[1].tolist())
        loader = route_tensor_table(self._table(), plan, placement, self.GEOM)
        self.assertEqual(loader.expert_bytes_per_tier,
                         {TIER_HOST: 2000, TIER_PEER1: 2000,
                          TIER_PEER2: 2000, TIER_CPU: 2000})
        self.assertEqual(loader.bytes_per_group["routed_experts"], 4 * 2000)

    def test_mtp_bytes_leave_vram_under_default_drafter(self):
        # C2 default (drafter="dflash2"): the table's mtp.* bytes are NOT
        # host-card bytes; they land in host RAM under their own destination,
        # and the cold expert arena stays exactly the expert bytes.
        plan = solve_form_hp(self._cards(), self.POSTS, self.GEOM)
        self.assertEqual(plan.drafter, "dflash2")
        placement = deal_placement(np.zeros((2, 4)),
                                   {TIER_HOST: 1, TIER_PEER1: 1, TIER_PEER2: 1,
                                    TIER_CPU: 1},
                                   num_experts=4, num_layers=2, heat_source="flat")
        loader = route_tensor_table(self._table(), plan, placement, self.GEOM,
                                    self.POSTS)
        self.assertEqual(loader.bytes_per_dest[DEST_CPU_DRAFT], 500)
        self.assertEqual(loader.bytes_per_dest[DEST_CPU_COLD], 2000)

    def test_short_tier_bytes_refuses_by_name(self):
        plan, placement = self._plan_placement()
        with self.assertRaises(LoaderPlanError) as ctx:
            route_tensor_table(self._table(scalars=40), plan, placement, self.GEOM, self.POSTS)
        self.assertIn("tier", str(ctx.exception))

    def test_missing_expert_refuses(self):
        plan, placement = self._plan_placement()
        table = [row for row in self._table() if ".experts.3." not in row[0]]
        with self.assertRaises(LoaderPlanError) as ctx:
            route_tensor_table(table, plan, placement, self.GEOM, self.POSTS)
        self.assertIn("no routed expert tensor", str(ctx.exception))

    def test_ragged_coverage_refuses(self):
        plan, placement = self._plan_placement()
        table = [row for row in self._table() if row[0] !=
                 "model.language_model.layers.1.mlp.experts.2.gate_proj.input_scale"]
        with self.assertRaises(LoaderPlanError) as ctx:
            route_tensor_table(table, plan, placement, self.GEOM, self.POSTS)
        self.assertIn("ragged", str(ctx.exception))

    def test_duplicate_tensor_refuses(self):
        plan, placement = self._plan_placement()
        table = self._table() + [("mtp.fc_hidden.weight", 500, "mtp.safetensors")]
        with self.assertRaises(LoaderPlanError):
            route_tensor_table(table, plan, placement, self.GEOM, self.POSTS)

    def test_dealignai_shaped_mtp_shows_as_deviation(self):
        # A BF16 MTP (the dealignai shape): the plan must report the excess
        # against the posts instead of silently under-booking the host.
        plan, placement = self._plan_placement()
        table = self._table()
        table = [(n, b * 2 if n.startswith("mtp.") else b, s) for (n, b, s) in table]
        loader = route_tensor_table(table, plan, placement, self.GEOM, self.POSTS)
        self.assertIn("mtp", loader.deviations_gib)
        self.assertGreater(loader.deviations_gib["mtp"], 0.0)


if __name__ == "__main__":
    unittest.main()
