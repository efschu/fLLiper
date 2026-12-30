"""Form B WP9: prefill cold-wave planner (nf-formb-design-1025.md section 6 row 9).

Acceptance (CPU, pure):
  * closed form, chunk 8192, 152 cold experts per layer (config C1): 0.50 s stream, 0.72 s compute; at chunk 4096
    the chunk is stream bound (0.50 s, ~8.1k tok/s);
  * the real per-layer wave plan reproduces the closed-form stream time and every cold expert is fetched exactly
    once per chunk and layer (property test over random demands, links and scratch sizes);
  * the CPU rule: a running guest seat halves the DRAM budget (one CCD), both CCDs otherwise, and the bytes of
    every wave are spread evenly over the usable CCDs;
  * the link weights are the ones of expert_compute_placement.
"""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2, deal_placement
from flliper.srt.formhp_plan import EXPERT_LAYER_BYTES_NVFP4_MEASURED as EB
from flliper.srt.layers.moe import expert_compute_placement as ecp
from flliper.srt.layers.moe import formhp_cold_waves as W
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

COLD = 152  # config C1: slots 92/137/131 of 512


def uniform_demands(layers=48, cold=COLD, count=160):
    return [W.LayerDemand(l, tuple(range(cold)), tuple([count] * cold)) for l in range(layers)]


class TestClosedFormAcceptance(unittest.TestCase):
    def test_chunk_8192_is_compute_bound_0_72_with_stream_0_50(self):
        r = W.closed_form_chunk(
            layers=48,
            cold_experts_per_layer=COLD,
            links=W.default_links(),
            dram=W.HostDram(),
            compute=W.ChunkComputeModel(tokens=8192),
        )
        self.assertAlmostEqual(r["stream_s"], 0.50, delta=0.01)
        self.assertAlmostEqual(r["compute_s"], 0.72, delta=0.01)
        self.assertAlmostEqual(r["chunk_s"], 0.72, delta=0.01)
        self.assertEqual(r["bound"], "compute")
        self.assertAlmostEqual(r["tok_per_s"], 11_350, delta=250)  # "11.4k tok/s ceiling"
        # 18.8 GiB of cold experts, DRAM bound (3 x 24 GiB/s of links > 40 GB/s)
        self.assertAlmostEqual(r["cold_bytes"] / 2**30, 18.79, delta=0.01)
        self.assertAlmostEqual(r["stream_rate_gbps"], 40.0)

    def test_chunk_4096_is_stream_bound(self):
        r = W.closed_form_chunk(
            layers=48,
            cold_experts_per_layer=COLD,
            links=W.default_links(),
            dram=W.HostDram(),
            compute=W.ChunkComputeModel(tokens=4096),
        )
        self.assertEqual(r["bound"], "stream")
        self.assertAlmostEqual(r["chunk_s"], 0.50, delta=0.01)
        self.assertAlmostEqual(r["tok_per_s"], 8_100, delta=200)

    def test_peers_and_host_experts_do_not_bind_at_8192(self):
        c = W.ChunkComputeModel(tokens=8192)
        self.assertAlmostEqual(c.peer_s, 0.167, delta=0.002)
        self.assertAlmostEqual(c.host_expert_s, 0.10)
        self.assertEqual(c.compute_s, c.dense_s)


class TestPlanReproducesClosedForm(unittest.TestCase):
    def test_wave_plan_stream_matches_closed_form(self):
        links, dram = W.default_links(), W.HostDram()
        plan = W.plan_chunk(uniform_demands(), links, dram)
        closed = W.closed_form_chunk(
            layers=48, cold_experts_per_layer=COLD, links=links, dram=dram, compute=W.ChunkComputeModel()
        )
        # wave rounding (152 does not split evenly over 3 links) costs well under 1 %
        self.assertAlmostEqual(plan.stream_s, closed["stream_s"], delta=0.01 * closed["stream_s"])
        self.assertEqual(plan.bytes, 48 * COLD * EB)
        pred = W.predict_chunk(plan, W.ChunkComputeModel())
        self.assertAlmostEqual(pred.closed_form_s, 0.72, delta=0.01)
        self.assertEqual(pred.bound, "compute")
        # the pipelined replay exposes the first layer's stream: above the closed form, below one extra layer
        self.assertGreaterEqual(pred.pipelined_s, pred.closed_form_s)
        self.assertLess(pred.pipelined_s, pred.closed_form_s + 0.03)
        self.assertGreater(pred.serial_s, pred.pipelined_s)

    def test_every_cold_expert_fetched_exactly_once_per_chunk(self):
        plan = W.plan_chunk(uniform_demands(), W.default_links(), W.HostDram())
        for lw in plan.layers:
            got = lw.fetched()
            self.assertEqual(len(got), COLD)
            self.assertEqual(sorted(got), list(range(COLD)))

    def test_quotas_follow_link_weights(self):
        links = W.default_links(link_gibps=(24.0, 12.0, 12.0))
        lw = W.plan_layer_waves(uniform_demands(1)[0], links, W.HostDram(total_gbps=1000))
        self.assertEqual(lw.quotas, (76, 38, 38))
        # every link finishes together: per-wave times equal to within one expert's bytes
        for wv in lw.waves:
            t = [b / l.bytes_per_s for b, l in zip(wv.bytes_per_link, links) if b]
            self.assertLess(max(t) - min(t), EB / links[1].bytes_per_s + 1e-12)

    def test_link_bound_when_dram_is_not_the_cap(self):
        links = W.default_links(link_gibps=(13.3, 13.3, 13.3))  # the old rig's rates
        dram = W.HostDram(total_gbps=1000.0)
        lw = W.plan_layer_waves(uniform_demands(1)[0], links, dram)
        self.assertTrue(all(wv.dram_scale == 1.0 for wv in lw.waves))
        expect = COLD * EB / (3 * 13.3 * 2**30)
        self.assertAlmostEqual(lw.stream_s, expect, delta=0.03 * expect)

    def test_dram_cap_slows_every_active_link_equally(self):
        lw = W.plan_layer_waves(uniform_demands(1)[0], W.default_links(), W.HostDram())
        w0 = lw.waves[0]
        self.assertAlmostEqual(w0.dram_scale, 40e9 / (3 * 24 * 2**30), places=9)


class TestCpuRule(unittest.TestCase):
    def test_each_ccd_is_half_and_a_guest_seat_halves_the_budget(self):
        both = W.HostDram.from_seat_state(False)
        one = W.HostDram.from_seat_state(True)
        self.assertEqual(both.per_ccd_gbps, 20.0)
        self.assertEqual(both.cap_gbps, 40.0)
        self.assertEqual(one.cap_gbps, 20.0)

    def test_seat_running_doubles_the_stream_and_makes_the_chunk_stream_bound(self):
        links, comp = W.default_links(), W.ChunkComputeModel()
        for seat, stream, bound in ((False, 0.504, "compute"), (True, 1.008, "stream")):
            dram = W.HostDram.from_seat_state(seat)
            plan = W.plan_chunk(uniform_demands(), links, dram)
            pred = W.predict_chunk(plan, comp)
            self.assertAlmostEqual(pred.stream_s, stream, delta=0.01 * stream)
            self.assertEqual(pred.bound, bound)
        self.assertGreater(pred.closed_form_s, 1.0)

    def test_wave_bytes_are_spread_evenly_over_the_usable_ccds(self):
        for seat, ccds in ((False, 2), (True, 1)):
            lw = W.plan_layer_waves(uniform_demands(1)[0], W.default_links(), W.HostDram.from_seat_state(seat))
            for wv in lw.waves:
                self.assertEqual(len(wv.ccd_bytes), ccds)
                self.assertEqual(sum(wv.ccd_bytes), wv.bytes)
                self.assertLessEqual(max(wv.ccd_bytes) - min(wv.ccd_bytes), EB)

    def test_other_host_traffic_is_subtracted(self):
        self.assertEqual(W.HostDram(other_gbps=8.0).cap_gbps, 32.0)
        with self.assertRaises(W.ColdWaveError):
            W.plan_layer_waves(uniform_demands(1)[0], W.default_links(), W.HostDram(other_gbps=40.0))

    def test_refuses_nonsense_budgets(self):
        with self.assertRaises(W.ColdWaveError):
            W.HostDram(ccds_usable=3)
        with self.assertRaises(W.ColdWaveError):
            W.HostDram(total_gbps=0)


class TestLinkWeightsAreThePlacementModulesOnes(unittest.TestCase):
    def test_equal_links_equal_shares_and_unequal_follow(self):
        self.assertTrue(np.allclose(W.cold_link_weights(W.default_links()), [1 / 3] * 3))
        w = W.cold_link_weights(W.default_links(link_gibps=(24.0, 12.0, 12.0)))
        self.assertTrue(np.allclose(w, [0.5, 0.25, 0.25]))

    def test_matches_solve_link_proportional_expert_vector_directly(self):
        links = W.default_links(link_gibps=(24.0, 13.3, 20.0))
        slots = (92, 137, 131)
        w = W.cold_link_weights(links, resident_slots=slots, num_experts=512)
        direct = ecp.solve_link_proportional_expert_vector(
            base_plan=slots, resident_fractions=[sum(slots) / 512.0] * 3, link_weights=[24.0, 13.3, 20.0]
        )
        tot = sum(direct.cold_shares)
        self.assertTrue(np.allclose(w, [c / tot for c in direct.cold_shares]))
        # independent of the resident base: only the links matter for the cold mass
        w2 = W.cold_link_weights(links)
        self.assertTrue(np.allclose(w, w2))

    def test_traffic_coefficients_shift_the_cold_mass(self):
        links = W.default_links()
        w = W.cold_link_weights(links, traffic_coefficients=(1.0, 2.0, 1.0))  # link 1 costs 2x bytes per expert
        self.assertAlmostEqual(w[1], 0.2)
        self.assertAlmostEqual(w[0], 0.4)

    def test_unusable_links_take_nothing(self):
        links = (W.ColdLink(TIER_HOST, 24.0, 34), W.ColdLink(TIER_PEER1, 24.0, 0), W.ColdLink(TIER_PEER2, 24.0, 34))
        w = W.cold_link_weights(links)
        self.assertEqual(w[1], 0.0)
        lw = W.plan_layer_waves(uniform_demands(1)[0], links, W.HostDram())
        self.assertEqual(lw.quotas[1], 0)
        self.assertEqual(sum(lw.quotas), COLD)
        with self.assertRaises(W.ColdWaveError):
            W.cold_link_weights((W.ColdLink(TIER_HOST, 0.0, 34),))

    def test_no_cold_tier_is_a_named_refusal(self):
        with self.assertRaises(W.ColdWaveError):
            W.cold_link_weights(W.default_links(), resident_slots=(200, 200, 200), num_experts=512)


class TestPropertyFetchedOnceAndScratchBound(unittest.TestCase):
    def test_random_demands_links_and_scratch(self):
        rng = np.random.default_rng(1025)
        for trial in range(300):
            n_cold = int(rng.integers(0, 200))
            ids = sorted(rng.choice(512, size=n_cold, replace=False).tolist())
            counts = rng.integers(1, 400, size=n_cold).tolist()
            links = tuple(
                W.ColdLink(t, float(rng.uniform(4, 30)), int(rng.integers(1, 60)))
                for t in (TIER_HOST, TIER_PEER1, TIER_PEER2)
            )
            dram = W.HostDram(total_gbps=float(rng.uniform(10, 80)), ccds_usable=int(rng.integers(1, 3)))
            lw = W.plan_layer_waves(W.LayerDemand(0, tuple(ids), tuple(counts)), links, dram)
            self.assertEqual(sorted(lw.fetched()), ids)  # exactly once, nothing extra
            self.assertEqual(lw.n_experts, n_cold)
            for wv in lw.waves:
                for r, p in enumerate(wv.per_link):
                    self.assertLessEqual(len(p), links[r].wave_slots)
                self.assertGreaterEqual(wv.time_s, 0.0)
            self.assertEqual(lw.bytes, n_cold * EB)
            # the stream can never beat the DRAM cap or the sum of the links
            floor = lw.bytes / min(dram.cap_bytes_per_s, sum(l.bytes_per_s for l in links))
            self.assertGreaterEqual(lw.stream_s + 1e-12, floor)

    def test_plan_is_deterministic_and_rank_uniform(self):
        d = W.LayerDemand(3, tuple(range(0, 300, 2)), tuple(range(1, 151)))
        a = W.plan_layer_waves(d, W.default_links(), W.HostDram())
        b = W.plan_layer_waves(d, W.default_links(), W.HostDram())
        self.assertEqual(a, b)

    def test_validate_catches_a_double_fetch_and_a_missing_expert(self):
        links = W.default_links()
        d = uniform_demands(1, cold=10)[0]
        lw = W.plan_layer_waves(d, links, W.HostDram())
        w0 = lw.waves[0]
        dup_wave = W.Wave(0, ((0, 0, 1),) + w0.per_link[1:], w0.bytes_per_link, w0.ccd_bytes, 1.0, 0.0)
        bad = W.LayerWaves(0, (dup_wave,), lw.quotas, lw.n_experts, lw.bytes, 0.0)
        with self.assertRaisesRegex(W.ColdWaveError, "more than once"):
            W.validate_layer_waves(bad, d, links)
        short = W.LayerWaves(0, (), lw.quotas, lw.n_experts, lw.bytes, 0.0)
        with self.assertRaisesRegex(W.ColdWaveError, "missing"):
            W.validate_layer_waves(short, d, links)

    def test_heavy_experts_are_interleaved_over_the_links(self):
        # 3 heavy experts must not all land on one link
        d = W.LayerDemand(0, tuple(range(9)), (900, 800, 700, 5, 5, 5, 5, 5, 5))
        lw = W.plan_layer_waves(d, W.default_links(), W.HostDram())
        heavy_links = {r for wv in lw.waves for r, p in enumerate(wv.per_link) if set(p) & {0, 1, 2}}
        self.assertEqual(len(heavy_links), 3)


class TestDemandFromRouting(unittest.TestCase):
    def setUp(self):
        tables = deal_placement(
            np.zeros((2, 16), np.int64),
            {TIER_HOST: 4, TIER_PEER1: 3, TIER_PEER2: 3, TIER_CPU: 6},
            num_experts=16,
            num_layers=2,
            heat_source="test",
        )
        self.tier_map = ExpertTierMap.from_placement(tables, device="cpu")  # cpu tier = ids 10..15

    def test_cold_set_and_counts_come_from_the_tier_map(self):
        ids = torch.tensor([[0, 10, 11], [10, 15, 2], [10, 12, 4]])
        d = W.layer_demand_from_routing(self.tier_map, 1, ids)
        self.assertEqual(d.ids, (10, 11, 12, 15))
        self.assertEqual(d.counts, (3, 1, 1, 1))
        # untouched cold experts (13, 14) are never demanded
        self.assertNotIn(13, d.ids)

    def test_layer_demand_helper_drops_untouched(self):
        counts = [0] * 16
        counts[10], counts[12] = 4, 1
        d = W.layer_demand(0, [10, 11, 12, 13], counts)
        self.assertEqual((d.ids, d.counts), ((10, 12), (4, 1)))

    def test_empty_demand_plans_to_nothing(self):
        lw = W.plan_layer_waves(W.LayerDemand(0, (), ()), W.default_links(), W.HostDram())
        self.assertEqual((lw.waves, lw.stream_s, lw.bytes), ((), 0.0, 0))

    def test_demand_refuses_zero_counts_and_unsorted_ids(self):
        with self.assertRaises(W.ColdWaveError):
            W.LayerDemand(0, (1, 2), (3, 0))
        with self.assertRaises(W.ColdWaveError):
            W.LayerDemand(0, (2, 1), (3, 3))


if __name__ == "__main__":
    unittest.main()
