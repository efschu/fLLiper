"""Form B placement builder (WP2 parts a and c) -- nf-formb-design-1025.md
section 6 row 2 without part (b).

Pinned here (no network anywhere; torch only where an oracle dump is read):
  * synthetic per-layer Zipf heat -> dealing is a bijection PER LAYER,
    capacities are EXACT on every layer (92/137/131/152 from the WP1 plan),
    and the heat order property holds PER LAYER: on each layer every host
    expert is at least as hot as every peer expert of that layer, every
    peer expert at least as hot as every cold expert -- ranked by THAT
    LAYER's own heat row, not by a cross-layer aggregate; WITHIN the peer
    block the peers are balanced by heat (formhp-int19-1026; the old
    sequential deal put the hotter half on peer1 -- live 19.2 % vs 6.9 %,
    test_formhp_peer_balance_1026.py pins the balance);
  * layers whose heat disagrees place DIFFERENT expert sets in the same tier
    (expert ids carry no cross-layer meaning); the COUNTS stay uniform;
  * the encoding is section 4.1's: codes 0/1/2/3, dtypes uint8/int16/int32,
    NO_SLOT=-1 on the cpu tier, NO_ROW=-1 on GPU tiers (the same constants
    layers/moe/formhp_swaps.py fixed on branch wip/formhp-e-1025);
  * expert_stats dumps (schema sglang.expert_stats/1) load and SUM; a foreign
    schema is refused by name;
  * the uniform-heat fallback places by id order deterministically;
  * expert_placement.json round-trips and revalidates; a capacity mismatch is
    refused;
  * tie handling is id order, stable across runs.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

from flliper.srt.formhp_plan import (
    QWEN38_FLASH_NEXT_GEOMETRY,
    RIG_CARDS_FORM_B,
    solve_form_hp,
    FormHPPosts,
)
from flliper.srt.formhp_placement import (
    NO_ROW,
    NO_SLOT,
    PLACEMENT_SCHEMA,
    TIER_CPU,
    TIER_HOST,
    TIER_NAME,
    TIER_PEER1,
    TIER_PEER2,
    ExpertStatsHeatError,
    PlacementError,
    deal_placement,
    heat_from_expert_stats,
    heat_from_oracle_dump,
    heat_from_ranking_json,
    read_placement_json,
    write_placement_json,
)

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def plan_capacity():
    # Section 2.3 BASE configuration (MTP drafter, BF16 dense+head): the
    # asymmetric 92/137/131/152 capacity pins the dealing on every test in
    # this file. The solve's DEFAULT configuration is C2 (134/137/131/110)
    # since the 25.10. order; BF16+MTP is the explicit switch, tested here.
    plan = solve_form_hp(RIG_CARDS_FORM_B(), FormHPPosts.section_2_3(mtp_gib=2.51),
                         QWEN38_FLASH_NEXT_GEOMETRY,
                         drafter="mtp", dense_precision="bf16", head_precision="bf16")
    return {TIER_HOST: plan.slots[0], TIER_PEER1: plan.slots[1], TIER_PEER2: plan.slots[2],
            TIER_CPU: plan.cold_slots}


def synthetic_zipf(seed: int = 7) -> np.ndarray:
    """Per-layer Zipf-ish counts: 48 layers x 512 experts, heavy-tailed."""
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, 513)
    p /= p.sum()
    return rng.multinomial(100_000, p, size=48)


class TestDealing(unittest.TestCase):
    def setUp(self):
        self.cap = plan_capacity()
        self.heat = synthetic_zipf()
        self.tables = deal_placement(self.heat, self.cap, num_experts=512, num_layers=48,
                                     heat_source="synthetic")

    def test_capacities_exact_and_bijection(self):
        counts = self.tables.tier_counts()
        self.assertEqual(counts[TIER_HOST], 92)
        self.assertEqual(counts[TIER_PEER1], 137)
        self.assertEqual(counts[TIER_PEER2], 131)
        self.assertEqual(counts[TIER_CPU], 152)
        self.assertEqual(sum(counts.values()), 512)
        self.tables.validate()  # raises on any bijection break

    def test_heat_sorted_property_per_layer(self):
        """The order property is a PER-LAYER statement, checked against that
        layer's own heat row (section 4.1: expert e in layer 3 is unrelated
        to expert e in layer 10, so no cross-layer aggregate may rank it)."""
        for layer in (0, 1, 23, 47):
            heat = self.heat[layer]
            host = np.array(self.tables.experts_of(TIER_HOST, layer))
            peer1 = np.array(self.tables.experts_of(TIER_PEER1, layer))
            peer2 = np.array(self.tables.experts_of(TIER_PEER2, layer))
            cold = np.array(self.tables.experts_of(TIER_CPU, layer))
            peers = np.concatenate([peer1, peer2])
            self.assertGreaterEqual(heat[host].min(), heat[peers].max())
            self.assertGreaterEqual(heat[peers].min(), heat[cold].max())
            # The host holds exactly that layer's hottest 92 (ties by id), the
            # peers together the next 137+131, split by balanced heat
            # (formhp-int19-1026); membership is checked as a set, arena ORDER
            # is checked via slot_of in test_encoding_and_sentinels.
            order = np.argsort(-heat, kind="stable")
            self.assertEqual(set(host.tolist()), set(order[:92].tolist()))
            self.assertEqual(set(peers.tolist()), set(order[92:360].tolist()))
            self.assertEqual(set(cold.tolist()), set(order[360:].tolist()))
            h1, h2 = float(heat[peer1].sum()), float(heat[peer2].sum())
            # unequal capacities (137 vs 131): the larger peer takes the block's
            # coldest tail once the smaller is full -- balanced within 3 %
            self.assertLessEqual(abs(h1 - h2), 0.03 * (h1 + h2),
                                 f"layer {layer}: peers unbalanced {h1} vs {h2}")

    def test_counts_uniform_but_membership_per_layer(self):
        """Counts identical on every layer (section 4.1 uniform capacity in
        count); WITH synthetic heat whose layers disagree, the host sets
        differ between layers -- the per-layer sets are the whole point."""
        counts_seen = []
        for layer in range(self.tables.num_layers):
            row = self.tables.tier_of[layer]
            counts_seen.append(tuple(int((row == t).sum())
                                     for t in (TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU)))
        self.tables.validate()
        self.assertEqual(len(set(counts_seen)), 1)
        self.assertEqual(counts_seen[0], (92, 137, 131, 152))
        # synthetic_zipf draws every layer independently: the dealt host
        # sets must disagree, otherwise "per-layer" would be untested.
        host_sets = {frozenset(self.tables.experts_of(TIER_HOST, layer))
                     for layer in range(48)}
        self.assertGreater(len(host_sets), 1)

    def test_layers_disagreed_different_host_sets(self):
        """Explicitly disagreeing tiny heat table: the dealt host set per
        layer is that layer's hottest, NOT any cross-layer compromise."""
        heat = np.zeros((2, 8), np.float64)
        heat[0, 0] = 1.0   # layer 0 hottest: ids 0,1,2 (ties by id)
        heat[1, 7] = 1.0   # layer 1 hottest: id 7, then ids 0,1 (tie-by-id)
        tables = deal_placement(heat, {TIER_HOST: 3, TIER_PEER1: 2, TIER_PEER2: 1},
                                num_experts=8, num_layers=2, heat_source="disagree")
        self.assertEqual(tables.experts_of(TIER_HOST, 0), [0, 1, 2])
        self.assertEqual(tables.experts_of(TIER_HOST, 1), [0, 1, 7])
        self.assertNotEqual(set(tables.experts_of(TIER_HOST, 0)),
                            set(tables.experts_of(TIER_HOST, 1)))
        tables.validate()  # bijection + uniform counts still hold

    def test_encoding_and_sentinels(self):
        self.assertEqual(self.tables.tier_of.dtype, np.uint8)
        self.assertEqual(self.tables.slot_of.dtype, np.int16)
        self.assertEqual(self.tables.cpu_row.dtype, np.int32)
        cold = self.tables.tier_of[0] == TIER_CPU
        self.assertTrue(np.all(self.tables.slot_of[0][cold] == NO_SLOT))
        gpu = ~cold
        self.assertTrue(np.all(self.tables.cpu_row[0][gpu] == NO_ROW))
        # tier codes exactly 0/1/2/3
        self.assertEqual(sorted(set(self.tables.tier_of[0].tolist())), [0, 1, 2, 3])
        # arena rows are 0..n-1 and follow the deal of THAT LAYER (row 0 =
        # that layer's hottest member, per its own heat row)
        for layer in (0, 23, 47):
            heat = self.heat[layer]
            hottest_host = max(self.tables.experts_of(TIER_HOST, layer),
                               key=lambda e: (heat[e], -e))
            self.assertEqual(int(np.flatnonzero(self.tables.slot_of[layer] == 0)[0]),
                             hottest_host)

    def test_deterministic_tie_breaking(self):
        flat = np.zeros((48, 512), np.int64)
        first = deal_placement(flat, self.cap, 512, 48)
        second = deal_placement(flat, self.cap, 512, 48)
        self.assertTrue(np.array_equal(first.tier_of, second.tier_of))
        # uniform heat -> id order on EVERY layer: host must hold ids 0..91
        for layer in range(48):
            self.assertEqual(first.experts_of(TIER_HOST, layer), list(range(92)))

    def test_capacity_over_expert_count_refuses(self):
        cap = dict(self.cap)
        cap[TIER_HOST] = 400
        cap[TIER_PEER1] = 137
        cap[TIER_PEER2] = 131
        with self.assertRaises(PlacementError):
            deal_placement(self.heat, cap, 512, 48)


class TestHeatSources(unittest.TestCase):
    def _stats_payload(self, activations_by_layer):
        return {
            "schema": "sglang.expert_stats/1",
            "reason": "test",
            "totals": {},
            "layers": [
                {"layer_id": l, "num_experts": 8, "expert_activations": list(a)}
                for l, a in enumerate(activations_by_layer)
            ],
        }

    def test_expert_stats_loads_and_sums(self):
        a = self._stats_payload([[1, 2, 3, 4, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]])
        b = self._stats_payload([[1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 5, 0, 0, 0]])
        heat = heat_from_expert_stats([a, b])
        self.assertEqual(heat.shape, (2, 8))
        self.assertEqual(heat[0].tolist(), [2, 2, 3, 4, 0, 0, 0, 0])
        self.assertEqual(heat[1].tolist(), [0, 1, 0, 0, 5, 0, 0, 0])

    def test_foreign_schema_refused_by_name(self):
        with self.assertRaises(ExpertStatsHeatError):
            heat_from_expert_stats({"schema": "sglang.other/1", "layers": []})

    def test_expert_count_mismatch_refused(self):
        with self.assertRaises(ExpertStatsHeatError):
            heat_from_expert_stats(
                {"schema": "sglang.expert_stats/1",
                 "layers": [{"layer_id": 0, "expert_activations": [1, 2]},
                            {"layer_id": 1, "expert_activations": [1, 2, 3]}]}
            )

    @unittest.skipUnless(__import__("importlib").util.find_spec("torch"), "torch required")
    def test_oracle_dump_counts(self):
        import torch

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r0_target_00000.pt")
            records = [
                {"t": 1.0, "layer": 0, "hidden": torch.zeros(2, 4, dtype=torch.bfloat16),
                 "ids": torch.tensor([[3, 7], [3, 1]], dtype=torch.int16)},
                {"t": 2.0, "layer": 2, "hidden": torch.zeros(1, 4, dtype=torch.bfloat16),
                 "ids": torch.tensor([[7]], dtype=torch.int16)},
            ]
            torch.save(records, path)
            heat = heat_from_oracle_dump([path])
            self.assertEqual(heat.shape, (3, 8))
            self.assertEqual(heat[0].tolist(), [0, 1, 0, 2, 0, 0, 0, 1])
            self.assertEqual(heat[2].tolist(), [0, 0, 0, 0, 0, 0, 0, 1])


class TestRankingHeatSource(unittest.TestCase):
    """The WP2b producer (tools/formhp_basalt_profile.py, branch
    wip/formhp-d-1025) writes {"<layer>": [512 floats]} -- a RANKING, zeros
    after the routed prefix. Loading and ordering-only consumption pinned."""

    def _write(self, rows_by_layer):
        import tempfile

        d = tempfile.mkdtemp()
        path = os.path.join(d, "heat.json")
        with open(path, "w") as handle:
            json.dump({str(k): list(v) for k, v in rows_by_layer.items()}, handle)
        return path

    def test_loads_ranking_and_places_by_order_per_layer(self):
        rows = {0: [0.0] * 8, 1: [0.0] * 8}
        # Layer 0: no information (all zero -> id order). Layer 1: expert 0
        # hottest, 1 second, ... -- the two layers DISAGREE about the ranking
        # as far as possible, so per-layer dealing must place different sets.
        for e in range(8):
            rows[1][e] = (8 - e) / 10.0
        rows[0][7] = 0.0  # keep layer 0 uniform
        path = self._write(rows)
        heat = heat_from_ranking_json(path)
        self.assertEqual(heat.shape, (2, 8))
        self.assertAlmostEqual(heat[1][0], 0.8)
        tables = deal_placement(heat, {TIER_HOST: 3, TIER_PEER1: 2, TIER_PEER2: 1},
                                num_experts=8, num_layers=2, heat_source="ranking")
        # ORDER decides placement, values never enter the arithmetic -- and
        # each layer is dealt by ITS OWN ranking row.
        # Layer 1: ranked row -> host = ids 0,1,2; the peer block 3,4,5 is
        # split by balanced heat (formhp-int19-1026): 3 -> peer1, 4 -> peer2
        # (lighter), 5 -> peer1 (peer2 full).
        self.assertEqual(tables.experts_of(TIER_HOST, 1), [0, 1, 2])
        self.assertEqual(tables.experts_of(TIER_PEER1, 1), [3, 5])
        self.assertEqual(tables.experts_of(TIER_PEER2, 1), [4])
        # Layer 0: zero tail ties break by id ascending -> same deal.
        self.assertEqual(tables.experts_of(TIER_HOST, 0), [0, 1, 2])
        self.assertEqual(tables.experts_of(TIER_CPU, 0), [6, 7])
        # A ranking row that DISAGREES with the other layer places a
        # different host set on its own layer.
        rows[0] = [0.1 * (e + 1) for e in range(8)]  # layer 0: HOTTEST id 7
        path2 = self._write(rows)
        tables2 = deal_placement(heat_from_ranking_json(path2),
                                 {TIER_HOST: 3, TIER_PEER1: 2, TIER_PEER2: 1},
                                 num_experts=8, num_layers=2, heat_source="ranking")
        self.assertEqual(tables2.experts_of(TIER_HOST, 0), [5, 6, 7])  # id ascending
        self.assertEqual(tables2.experts_of(TIER_HOST, 1), [0, 1, 2])  # other layer
        tables2.validate()

    def test_rejects_bad_ranking_rows(self):
        import tempfile

        for bad, exc in (({0: [1.0, float("nan"), 0.0]}, ExpertStatsHeatError),
                         ({0: [1.0, -0.5]}, ExpertStatsHeatError)):
            path = self._write(bad)
            with self.assertRaises(exc):
                heat_from_ranking_json(path)
        path = os.path.join(tempfile.mkdtemp(), "ragged.json")
        with open(path, "w") as handle:
            json.dump({"0": [1.0, 2.0], "1": [1.0]}, handle)
        with self.assertRaises(ExpertStatsHeatError):
            heat_from_ranking_json(path)

    @unittest.skipUnless(
        os.path.exists("/srv/flliper/work/done/formhp-d-1025-heat-basalt-nvfp4.json"),
        "WP2b heat file not on this box",
    )
    def test_real_basalt_heat_file_places(self):
        heat = heat_from_ranking_json(
            "/srv/flliper/work/done/formhp-d-1025-heat-basalt-nvfp4.json"
        )
        self.assertEqual(heat.shape, (48, 512))
        cap = plan_capacity()
        tables = deal_placement(heat, cap, num_experts=512, num_layers=48,
                                heat_source="basalt ranking")
        counts = tables.tier_counts()
        self.assertEqual((counts[TIER_HOST], counts[TIER_PEER1], counts[TIER_PEER2],
                          counts[TIER_CPU]), (92, 137, 131, 152))
        tables.validate()
        # PER-LAYER check: every layer's host/peer sets are that layer's own
        # top by the Basalt ranking row (ties by id ascending), and the real
        # ranking makes the layers disagree.
        host_sets = set()
        for layer in range(48):
            order = np.argsort(-heat[layer], kind="stable")
            self.assertEqual(set(tables.experts_of(TIER_HOST, layer)),
                             set(order[:92].tolist()), f"layer {layer} host set")
            self.assertEqual(set(tables.experts_of(TIER_PEER1, layer))
                             | set(tables.experts_of(TIER_PEER2, layer)),
                             set(order[92:360].tolist()), f"layer {layer} peer block")
            self.assertEqual(set(tables.experts_of(TIER_CPU, layer)),
                             set(order[360:].tolist()), f"layer {layer} cpu set")
            host_sets.add(frozenset(tables.experts_of(TIER_HOST, layer)))
        self.assertGreater(len(host_sets), 1,
                           "the Basalt ranking must place different expert "
                           "sets on different layers")


class TestPlacementJson(unittest.TestCase):
    def test_round_trip_and_capacity_check(self):
        cap = plan_capacity()
        tables = deal_placement(synthetic_zipf(), cap, 512, 48, heat_source="synthetic")
        with tempfile.TemporaryDirectory() as d:
            path = write_placement_json(os.path.join(d, "expert_placement.json"), tables)
            with open(path) as handle:
                payload = json.load(handle)
            self.assertEqual(payload["schema"], PLACEMENT_SCHEMA)
            self.assertEqual(payload["capacity"], {TIER_NAME[t]: c for t, c in cap.items()})
            self.assertEqual(payload["tier_counts"]["host"], 92)
            self.assertEqual(payload["tier_counts"]["cpu"], 152)
            back = read_placement_json(path, expect_capacity=cap)
            self.assertTrue(np.array_equal(back.tier_of, tables.tier_of))
            # slot arenas are rebuilt per-tier canonical; the DEAL order
            # (hottest first) is file-invisible and re-derived by id.
            self.assertEqual(sorted(back.experts_of(TIER_HOST)), sorted(tables.experts_of(TIER_HOST)))
            with self.assertRaises(PlacementError):
                read_placement_json(path, expect_capacity={TIER_HOST: 1, TIER_PEER1: 137,
                                                           TIER_PEER2: 131, TIER_CPU: 152})

    def test_read_rejects_foreign_schema(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.json")
            with open(path, "w") as handle:
                json.dump({"schema": "other/1"}, handle)
            with self.assertRaises(PlacementError):
                read_placement_json(path)


if __name__ == "__main__":
    unittest.main()
