"""nemochonk-1219 (q1): the model plan profile -- measured post-pool items of the boot's model, the host's side posts booked by
need, and the prefill pass as a fixed post when the chunk room has no lender. Without a profile every table reads as before."""

import math
import unittest
from unittest import mock

from flliper.srt import formhp_plan as P
from flliper.srt import formhp_vram_ledger as L
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="stage-a-test-cpu")

PROFILE = {"post_pool_items": {"attention backends + workspaces": 16}, "side_by_need": True, "pass_mib_at_4096": 1468.0, "source": "test"}


class TestModelPlanProfile(CustomTestCase):
    def setUp(self):
        P.set_model_profile(None)
        self.addCleanup(P.set_model_profile, None)
        self._ca_patch = mock.patch.object(L, "copy_ahead_slots_book_mib", lambda cold_max=None: 306)
        self._ca_patch.start()
        self.addCleanup(mock.patch.stopall)

    def _armed(self, on):
        m = mock.patch.object(L, "room_lender_armed", lambda: bool(on))
        m.start()
        self.addCleanup(m.stop)

    def test_post_pool_items_take_the_models_measured_value(self):
        self.assertEqual(P.host_post_pool_items_mib()["attention backends + workspaces"], 530)
        P.set_model_profile(PROFILE)
        self.assertEqual(P.host_post_pool_items_mib()["attention backends + workspaces"], 16)
        self.assertEqual(P.host_post_pool_items_mib()["post-capture runtime"], 281)      # an item the profile does not name stays
        P.set_model_profile(None)
        self.assertEqual(P.host_post_pool_items_mib()["attention backends + workspaces"], 530)

    def test_an_unknown_item_is_refused_by_name(self):
        with self.assertRaisesRegex(KeyError, "no such item"):
            P.set_model_profile({"post_pool_items": {"no such item": 1}})
        self.assertEqual(P.model_profile(), {})

    def test_without_a_profile_the_side_posts_are_as_before(self):
        for armed in (True, False):
            self._armed(armed)
            side = L.host_side_items_mib(None, cold_possible=False, pass_rows=4096)
            self.assertEqual(side["kv-ahead pool"], L.SEED_AHEAD_POOL_MIB)
            self.assertEqual(side[L.CA_SLOTS_ITEM], 306)
            self.assertNotIn(L.PASS_POST_NAME, side)

    def test_no_lender_books_the_pass_and_not_the_ladders_pool(self):
        P.set_model_profile(PROFILE)
        self._armed(False)
        side = L.host_side_items_mib(None, pass_rows=4096)
        self.assertNotIn("kv-ahead pool", side)
        self.assertEqual(side[L.CA_SLOTS_ITEM], 306)                       # cold experts not ruled out: the copy-ahead stays
        self.assertEqual(side[L.PASS_POST_NAME], 1468)
        self.assertIn("swap staging room", side)
        self.assertIn("sampling verify", side)
        side = L.host_side_items_mib(None, cold_possible=False, pass_rows=4096)
        self.assertNotIn(L.CA_SLOTS_ITEM, side)                            # a plan without a cold expert and no ladder
        self.assertEqual(L.host_side_items_mib(None, pass_rows=2048)[L.PASS_POST_NAME], math.ceil(1468 * 2048 / 4096))
        self.assertNotIn(L.PASS_POST_NAME, L.host_side_items_mib(None, pass_rows=0))

    def test_an_armed_ladder_lends_the_room_no_pass_post(self):
        P.set_model_profile(PROFILE)
        self._armed(True)
        side = L.host_side_items_mib(None, cold_possible=False, pass_rows=4096)
        self.assertEqual(side["kv-ahead pool"], L.SEED_AHEAD_POOL_MIB)
        self.assertEqual(side[L.CA_SLOTS_ITEM], 306)                       # the ladder demotes: cold experts exist
        self.assertNotIn(L.PASS_POST_NAME, side)
        self.assertEqual(L.pass_post_mib(4096), 0)

    def test_a_model_whose_copy_ahead_cannot_run_books_no_slots(self):
        """(q2) ``copy_ahead`` False: no 'copy-ahead slots' with or without a lender, cold experts or not; absent = as before."""
        P.set_model_profile(dict(PROFILE, copy_ahead=False))
        for armed in (True, False):
            self._armed(armed)
            for cold in (None, True, False):
                self.assertNotIn(L.CA_SLOTS_ITEM, L.host_side_items_mib(None, cold_possible=cold, pass_rows=4096), (armed, cold))
        self._armed(True)
        self.assertEqual(L.host_side_items_mib(None)["kv-ahead pool"], L.SEED_AHEAD_POOL_MIB)   # the ladder's own pool stays
        P.set_model_profile(dict(PROFILE, copy_ahead=True))
        self.assertEqual(L.host_side_items_mib(None)[L.CA_SLOTS_ITEM], 306)
        P.set_model_profile(None)                                              # no profile: the Qwen rule, whatever the key
        self.assertEqual(L.host_side_items_mib(None, cold_possible=False)[L.CA_SLOTS_ITEM], 306)

    def test_the_gates_class_question(self):
        """(q3) ONE attribute for the gate and the plan: absent = the decoder layers are walked (open, booked as before), a method =
        the model's adapter (open), None = no router (closed)."""
        from flliper.srt.layers.moe import formhp_copy_ahead as CA

        class Walked:
            pass

        class Adapter:
            def formhp_copy_ahead_layers(self, layer_ids):
                return {o: ("block", lid) for o, lid in enumerate(layer_ids)}

        class NoRouter:
            formhp_copy_ahead_layers = None

        self.assertEqual(CA.class_gate(Walked)[0], True)
        self.assertEqual(CA.class_gate(Adapter), (True, "model adapter"))
        self.assertEqual(CA.class_gate(NoRouter), (False, "no_router"))
        self.assertEqual(CA.class_gate(None)[0], True)                         # unreadable: booked, as before

    def test_the_estimator_registers_what_the_class_hands_it(self):
        """(q3) ``install_layers`` reads the same attribute: the adapter's blocks, none for None, the walk for a class without it."""
        from flliper.srt.layers.moe import formhp_copy_ahead as CA

        est = CA.CopyAheadEstimate.__new__(CA.CopyAheadEstimate)
        est.learner = None

        class Adapter:
            def formhp_copy_ahead_layers(self, layer_ids):
                return {o: ("block", lid) for o, lid in enumerate(layer_ids)}

        class NoRouter:
            formhp_copy_ahead_layers = None
            layers = ["never walked"]

        class Mlp:
            experts = object()

        class Layer:
            def __init__(self, i):
                self.layer_id, self.mlp = i, Mlp()

        class Walked:
            start_layer = 0

            def __init__(self):
                self.layers = [Layer(0), Layer(1), Layer(2)]

        self.assertEqual(est.install_layers(Adapter(), [3, 5]), 2)
        self.assertEqual(est.layers, {0: ("block", 3), 1: ("block", 5)})
        self.assertEqual(est.install_layers(NoRouter(), [0, 1]), 0)
        self.assertEqual(est.layers, {})
        self.assertEqual(est.install_layers(Walked(), [0, 2]), 2)              # the Qwen walk, unchanged
        self.assertEqual(sorted(est.layers), [0, 1])

    def test_the_mistral_layer_model_has_its_adapter_and_the_profile_follows(self):
        """(q3) the Mistral profile's ``copy_ahead`` is the gate's answer for the layer model the construction hands the estimator.
        (e15) The class carries its adapter now -- the gate is open AND the plan books the slots; a class without a router the estimator
        can use (``None`` in this place, the state up to e15) closes both. One attribute, no second place to edit."""
        from types import SimpleNamespace

        from flliper.srt import formhp_construct as C
        from flliper.srt.layers.moe import formhp_copy_ahead as CA
        from flliper.srt.models.mistral_large_5 import MistralLarge5TextModel

        with mock.patch.object(MistralLarge5TextModel, CA.LAYERS_ATTR, None), mock.patch.object(C, "_ml5_pool_checkpoint", lambda d: True):
            self.assertEqual(CA.class_gate(MistralLarge5TextModel), (False, "no_router"))
            self.assertEqual(C._ml5_copy_ahead_gate(), (False, "no_router"))
            C._ml5_plan_profile(SimpleNamespace(posts=None, model_dir="x"))
            prof = P.model_profile()
            self.assertIs(prof["copy_ahead"], False)
            self.assertEqual(prof["copy_ahead_why"], "no_router")
            self.assertNotIn(L.CA_SLOTS_ITEM, L.host_side_items_mib(None, pass_rows=4096))
        self.assertEqual(CA.class_gate(MistralLarge5TextModel), (True, "model adapter"))
        self.assertEqual(C._ml5_copy_ahead_gate(), (True, "model adapter"))
        with mock.patch.object(C, "_ml5_pool_checkpoint", lambda d: True):
            C._ml5_plan_profile(SimpleNamespace(posts=None, model_dir="x"))
            self.assertIs(P.model_profile()["copy_ahead"], True)               # the adapter is there: the plan books again
            self._armed(True)
            self.assertEqual(L.host_side_items_mib(None)[L.CA_SLOTS_ITEM], 306)
        self.assertFalse(hasattr(C, "ML5_POOL_COPY_AHEAD_RUNS"))               # no constant that could be left behind

    def test_the_pairs_are_booked_at_the_rows_their_allocation_takes(self):
        """(q5) ONE size function for allocation and booking (``formhp_cold_stream.ca_pair_rows``): the pairs of a plan with two cold experts a
        layer are 8 rows each, not a wave of 32; unknown = a wave; an armed ladder = a wave; a cold stream without the function = a wave."""
        from flliper.srt import formhp_plan as FP
        from flliper.srt.layers.moe import formhp_cold_stream as CS

        for m in (self._ca_patch,):
            m.stop()                                                           # the real booking function in this test
        row = int(FP.expert_layer_bytes())
        wave = math.ceil(3 * 32 * row / (1 << 20))

        def pair_rows(need, cold=None):
            n = max(int(need), min(32, 32 if cold is None else int(cold)))
            return -(-n // 8) * 8

        with mock.patch.object(CS, "ca_pair_rows", pair_rows, create=True):
            self.assertEqual(L.copy_ahead_slots_book_mib(), wave)              # unknown: one wave, every caller before
            self.assertEqual(L.copy_ahead_slots_book_mib(2), math.ceil(3 * 8 * row / (1 << 20)))
            self.assertEqual(L.copy_ahead_slots_book_mib(9), math.ceil(3 * 16 * row / (1 << 20)))
            self.assertEqual(L.copy_ahead_slots_book_mib(500), wave)           # never more than a wave
            self.assertEqual(L.copy_ahead_slots_book_mib(0), 0)                # no cold expert: no pair
            P.set_model_profile(dict(PROFILE, copy_ahead=True))
            self._armed(False)
            self.assertEqual(L.host_side_items_mib(None, cold_max=2)[L.CA_SLOTS_ITEM], math.ceil(3 * 8 * row / (1 << 20)))
            self._armed(True)
            self.assertEqual(L.host_side_items_mib(None, cold_max=2)[L.CA_SLOTS_ITEM], wave)      # the ladder can cool a whole wave
            P.set_model_profile(None)
            self.assertEqual(L.host_side_items_mib(None, cold_max=2)[L.CA_SLOTS_ITEM], wave)      # no profile: the Qwen rule
        with mock.patch.object(CS, "ca_pair_rows", None, create=True):
            self.assertEqual(L.copy_ahead_slots_book_mib(2), wave)             # a cold stream without the size function
        self._ca_patch.start()

    def test_the_pairs_are_booked_at_the_bytes_the_allocation_takes(self):
        """(q6) booked >= allocated: a pair's rows are rows in the CPU tier's form (formhp_cold_stream.ca_row_bytes, line experten e20), which a grouped
        format holds larger than the card slot (Mistral Large 5: 3 538 944 B a row against 3 342 336 B a slot -- device 20.12. "3 persistent pairs
        of 8 rows (81 MiB held" beside a post of 77). The post follows the allocation's size; a cold stream without the function books the slot price."""
        from flliper.srt import formhp_plan as FP
        from flliper.srt.layers.moe import formhp_cold_stream as CS

        self._ca_patch.stop()                                                  # the real booking function in this test
        try:
            slot = int(FP.expert_layer_bytes())
            self.assertEqual(int(CS.ca_row_bytes()), slot)                     # NVFP4 at the seed: ONE size, the Qwen post does not move
            self.assertEqual(L.copy_ahead_slots_book_mib(), math.ceil(3 * 32 * slot / (1 << 20)))
            with mock.patch.object(CS, "ca_row_bytes", lambda layer=None: 3538944), mock.patch.object(FP, "expert_layer_bytes", lambda *a, **k: 3342336):
                self.assertEqual(L.copy_ahead_slots_book_mib(2), 81)           # 3 x 8 x 3.375 MiB: the device's "81 MiB held"
                self.assertEqual(L.copy_ahead_slots_book_mib(), 324)           # a wave: the device's 324 (the slot price booked 306)
                self.assertEqual(L.copy_ahead_slots_book_mib(2) * (1 << 20), CS.ca_pairs_bytes(2))   # the allocation's own sum
                with mock.patch.object(CS, "CA_SLOT_PAIRS", 4):
                    self.assertEqual(L.copy_ahead_slots_book_mib(2), 108)      # the pair count is the cold stream's too
            with mock.patch.object(CS, "ca_row_bytes", None), mock.patch.object(FP, "expert_layer_bytes", lambda *a, **k: 3342336):
                self.assertEqual(L.copy_ahead_slots_book_mib(2), 77)           # no size function: the slot price, as before q6

            def broken(layer=None):
                raise RuntimeError("no geometry")

            with mock.patch.object(CS, "ca_row_bytes", broken), mock.patch.object(FP, "expert_layer_bytes", lambda *a, **k: 3342336):
                self.assertEqual(L.copy_ahead_slots_book_mib(2), 77)           # it cannot say: the slot price rather than no booking
        finally:
            self._ca_patch.start()

    def test_the_peer_runtime_post_is_the_models_measured_items_each_in_its_phase(self):
        """(q9, order e21) a profile with ``peer_runtime_items`` books THEM on a peer card -- context + driver at init, the idle rest at the load, the
        capture's growth at the capture, the serve growth at serve -- instead of the Qwen split (sub-chunk transient + cold ring at serve, the rest at
        the load). Device 20.12.: peers "phase=serve booked=20078 used=19089 / 19021", "phase=capture booked=18977 used=19041", "phase=init booked=0
        used=715 / 765". Without the key (the Qwen boots) the split is as it was."""
        from types import SimpleNamespace as NS

        from flliper.srt import formhp_construct as C

        items = tuple(C.ML5_POOL_PEER_RUNTIME_ITEMS_MIB)
        total = sum(m for _n, m, _ph in items)
        self.assertEqual([ph for _n, _m, ph in items], ["init", "load", "capture", "serve"])
        self.assertEqual(total, 2090.0)                                        # 2.041 GiB; the Qwen lump is 2811 MiB
        bp = NS(plan=NS(card_terms=({}, {"runtime": total / 1024.0}, {}), posts=None))
        P.set_model_profile(dict(PROFILE, peer_runtime_items=items))
        ents = L.entries_for_card(bp, 1)
        self.assertEqual([(e.name, round(e.mib), e.phase) for e in ents],
                         [("runtime: " + n, round(m), ph) for n, m, ph in items])   # every item, its phase, and NO empty rest entry
        by_phase = {}
        for e in ents:
            by_phase[e.phase] = by_phase.get(e.phase, 0.0) + e.mib
        experts, dispatch = 191 * 89.25, 184.0                                 # a 3080's rows; the dispatch post books at the load
        upto = lambda ph: sum(v for k, v in by_phase.items() if L._PHASE_IDX[k] <= L._PHASE_IDX[ph])   # noqa: E731
        self.assertGreaterEqual(upto("init"), 765)                             # booked >= used in EVERY phase, both boots:
        self.assertGreaterEqual(upto("pools") + experts + dispatch, 17961)     #   ncl12 pools 17961 (A' 17873)
        self.assertGreaterEqual(upto("capture") + experts + dispatch, 19041)   #   A' capture 19041 (ncl12 18929)
        self.assertGreaterEqual(upto("serve") + experts + dispatch, 19149)     #   A' end of the whole run: 20480 - 1331 free
        P.set_model_profile(None)                                              # the Qwen boots: the split as it was
        qw = L.entries_for_card(NS(plan=NS(card_terms=({}, {"runtime": 2811.0 / 1024.0}, {}), posts=None)), 1)
        self.assertIn("runtime: idle non-expert (driver-reserved, context, torch)", [e.name for e in qw])
        self.assertIn("runtime: cold ring", [e.name for e in qw])
        self.assertFalse([e for e in qw if e.phase == "init"])

    def test_a_plan_with_cold_experts_is_solved_until_the_pairs_post_stands(self):
        """(q5) the side rule: no cold expert -> no pairs; cold experts -> the pairs at the plan's most cold experts of a layer, solved again while
        the post moves (it takes rows, which can cool more experts)."""
        from types import SimpleNamespace

        from flliper.srt import formhp_construct as C

        class T:
            def __init__(self, cold):
                self.cold = cold

            def layer_counts(self, tier):
                return [self.cold] * 28

            def tier_totals(self):
                return {C.TIER_CPU: self.cold * 28}

        seen = []

        def solve(inputs):
            cm, cp = C._SOLVE_CTX.get("cold_max"), C._SOLVE_CTX.get("cold_possible")
            seen.append((cp, cm))
            cold = 2 if cm is None else (9 if cm <= 8 else 9)                  # the pairs' rows cool seven more experts a layer
            return SimpleNamespace(plan=SimpleNamespace(cold_slots=0), tables=T(cold), notes=[])

        P.set_model_profile(dict(PROFILE, copy_ahead=True))
        self._armed(False)
        self._ca_patch.stop()
        with mock.patch.object(C, "_solve_boot_plan", solve), mock.patch.object(C, "_ml5_plan_profile", lambda i: None), \
                mock.patch.object(L, "copy_ahead_slots_book_mib", lambda cold_max=None: 0 if cold_max == 0 else (77 if (cold_max or 32) <= 8 else 153)):
            bp = C.solve_boot_plan(SimpleNamespace(posts=None))
        self._ca_patch.start()
        self.assertEqual(seen, [(False, None), (None, 2), (None, 9)])          # without pairs -> pairs for 2 -> the post moved: pairs for 9 -> stands
        self.assertEqual(bp.tables.cold, 9)
        self.assertEqual(C._SOLVE_CTX["cold_max"], None)

    def test_the_pass_post_books_at_serve(self):
        self.assertEqual(L._TERM_PHASE[L.PASS_POST_NAME], "serve")

    def test_the_pass_post_is_the_formula_of_its_measured_parts(self):
        """(q10) The post without a lender = fresh pool a row x cap + the outside share at the cap + the pool's creep, each the largest
        measured -- and it is at or above EVERY hold of a full-width pass measured on the pool path (pool_after_mib + outside_gross_mib)."""
        from flliper.srt import formhp_construct as C

        parts = C.ML5_POOL_PASS_POOL_MIB_PER_ROW * C.ML5_POOL_PASS_CAP_ROWS + C.ML5_POOL_PASS_OUTSIDE_MIB_AT_CAP + C.ML5_POOL_PASS_CREEP_SURCHARGE_MIB
        self.assertEqual(C.ML5_POOL_PASS_MIB_AT_4096, math.ceil(parts))
        self.assertEqual(C.ML5_POOL_PASS_MIB_AT_4096, 1529.0)
        # (rows, pool_after_mib, outside_gross_mib) of the measured passes, the largest holds of each boot (FORMHP-PFPOOL PASS, 20.12.)
        measured = [(4096, 1060, 406),   # f1i (9eb87565d1) -- the old post 1468 = this + 2
                    (4096, 1100, 406),   # f2a385f059 id=136: 1506, over the old post
                    (4096, 1122, 0),     # the same boot id=137: the kept pool crept by 22
                    (3936, 986, 390),    # 6895a6d3f0
                    (3936, 986, 386),    # ab7e325d0b
                    (3980, 942, 386)]    # 09376b2a12
        for rows, pool, outside in measured:
            self.assertGreaterEqual(C.ML5_POOL_PASS_MIB_AT_4096, pool + outside, (rows, pool, outside))
        self.assertGreater(1100 + 406, 1468)                                       # the old number stood under a measured hold
        P.set_model_profile({"side_by_need": True, "pass_mib_at_4096": C.ML5_POOL_PASS_MIB_AT_4096})
        self._armed(False)
        self.assertEqual(L.host_side_items_mib(None, pass_rows=4096)[L.PASS_POST_NAME], 1529)


if __name__ == "__main__":
    unittest.main()
