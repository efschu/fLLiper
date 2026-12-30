"""THE RANK TAKES ITS RESIDENCY FROM THE CARD.

`expert_map.resident_of()` has existed since and had NULL CALLERS.
The card thus described a residency that nobody produced --
`resident_fraction_for_rank()` kept doing what it always did. Without
a mirror this does not stand out (both say "the first N"), with a mirror
the boot dies immediately:

    fnFL2w133: RuntimeError: 113 own cold experts have no slot in the
    CARD (first: [236, 237, 238, 239], Phase P, lo=0)

This is the fourth instance of the same class in ONE day -- (Fraction
computed, never set), (reserve_mib_by_stage, never passed),
(FLLIPER_MOE_EXPERT_MAP read, never written) -- and this one here
I built myself. That is why this test checks not only THAT the
reader computes correctly, but also that someone actually CALLS it.
"""

import inspect
import unittest

from flliper.srt.layers.moe import expert_map as em
from flliper.srt.layers.moe import expert_offload as eo


class FakeLayer:
    """The minimum that `_layer_expert_window` and the reader touch."""

    def __init__(self, num_experts, num_local, rank=0, layer_id=0,
                 shard=False, lo=0):
        self.num_experts = num_experts
        self.num_local_experts = num_local
        self.moe_tp_rank = rank
        self.layer_id = layer_id
        self._expert_shard_generic = shard
        if shard:
            self._gguf_expert_range = (lo, lo + num_local - 1)


class TestReaderExistsAndIsCalled(unittest.TestCase):
    def test_resident_of_now_has_callers(self):
        """THE lesson of the day: a reader without a caller is not a feature.

        Crosscheck to a guard behind what it secures -- there it was
        a reader WITHOUT WRITER, here a reader WITHOUT CALLER. Both times
        the code looked complete.
        """
        source = inspect.getsource(eo)
        self.assertIn(
            "resident_of", source,
            "expert_offload does not call resident_of -- the card describes "
            "then something again that nobody produces",
        )

    def test_presplit_asks_map_before_hotset(self):
        """Real alternatives, no preamble (2)."""
        source = inspect.getsource(eo.presplit_expert_offload_after_repack)
        self.assertIn("_card_residency_local", source)
        i_card = source.index("_card_residency_local")
        i_hotset = source.index("_hotset_local_ids")
        self.assertLess(i_card, i_hotset, "the card must be asked FIRST")
        self.assertIn("else:", source[i_card:i_hotset],
                      "the hotset must stand in the else branch, not beside it")


class TestGlobalToLocalConversion(unittest.TestCase):
    def test_unsharded_pp_stage_local_is_global(self):
        self.assertEqual(eo._layer_expert_window(FakeLayer(512, 512)), (0, False))

    def test_expert_shard_has_window_and_pad(self):
        L = FakeLayer(512, 145, shard=True, lo=192)
        self.assertEqual(eo._layer_expert_window(L), (192, True))

    def test_ep_slice_has_no_window(self):
        """Neither unsharded nor expert shard -> None, everything stays as before."""
        self.assertIsNone(eo._layer_expert_window(FakeLayer(512, 170)))

    def test_band_starts_at_scaled_boundary(self):
        """D-rank 1 holds global ids from 192 -- NOT from 183 (#RATIOS).

        The raw ratios 183,137,168 sum to 488; the server scales to
        192,144,176. fnFL2w49 died at exactly the five ids in between.
        """
        emap = em.build(512, [183, 137, 168], 0.377, [0.006, 0.545, 0.449])
        self.assertEqual(em.resident_of(emap, "D", 1)[0], 192)

    def test_without_map_nothing_changes(self):
        """No guessing: without card the hotset applies, without hotset the old rule."""
        self.assertIsNone(eo._card_residency_local(FakeLayer(512, 512), 512))


class TestMapIsActuallyRead(unittest.TestCase):
    def _with_map(self, tmpdir, **kw):
        import json
        import os
        from flliper.srt.layers.moe import expert_store as es

        emap = em.build(**kw)
        file_path = os.path.join(tmpdir, "karte.json")
        with open(file_path, "w") as f:
            json.dump(emap, f)
        es._EXPERT_MAP_CACHE.clear()
        os.environ["FLLIPER_MOE_EXPERT_MAP"] = file_path
        return emap

    def setUp(self):
        import tempfile
        self._tmp = tempfile.mkdtemp()

    def tearDown(self):
        import os
        from flliper.srt.layers.moe import expert_store as es
        os.environ.pop("FLLIPER_MOE_EXPERT_MAP", None)
        es._EXPERT_MAP_CACHE.clear()

    def test_pp_stage_gets_exactly_the_map_set(self):
        k = self._with_map(self._tmp, total=512, ratios=[183, 137, 168],
                            fr_pp=[0.377, 0.700, 0.442],
                            fr_tp=[0.006, 0.545, 0.449])
        import os
        os.environ["FLLIPER_PDFLIP_GROUP"] = "P"
        try:
            L = FakeLayer(512, 512, rank=0)
            local_ids = eo._card_residency_local(L, 512)
            self.assertIsNotNone(local_ids, "the reader can't find the card")
            self.assertEqual(list(local_ids), k["phases"]["P"]["resident"][0],
                             "PP: lokal == global, also 1:1 die Kartenmenge")
            # this pays off here: the card set IS the number that
            # resident_slot_count returns for the same fraction.
            self.assertEqual(len(local_ids),
                             eo.resident_slot_count(512, 0.377))
        finally:
            os.environ.pop("FLLIPER_PDFLIP_GROUP", None)

    def test_d_rank_converts_band_back_to_local(self):
        """The difficult case: window from 192 AND the pad expert at local 0.

        global -> local is ``g - lo + 1`` for pad. The pad itself has no
        global counterpart (#82) and must remain resident anyway --
        otherwise EVERY foreign top-k hit falls into the spill pool.
        """
        k = self._with_map(self._tmp, total=512, ratios=[183, 137, 168],
                            fr_pp=[0.377, 0.700, 0.442],
                            fr_tp=[0.006, 0.545, 0.449])
        import os
        os.environ["FLLIPER_PDFLIP_GROUP"] = "D"
        try:
            glob = k["phases"]["D"]["resident"][1]        # Band ab 192
            L = FakeLayer(512, 145, rank=1, shard=True, lo=192)
            local_ids = eo._card_residency_local(L, 145)
            self.assertIsNotNone(local_ids)
            expected = sorted({0} | {g - 192 + 1 for g in glob})
            self.assertEqual(list(local_ids), expected)
            self.assertEqual(local_ids[0], 0, "the pad expert stays resident")
            self.assertEqual(len(local_ids), len(glob) + 1,
                             "exactly the card set plus the pad")
        finally:
            os.environ.pop("FLLIPER_PDFLIP_GROUP", None)

    def test_foreign_ids_are_dropped_not_crashing(self):
        """The card carries ALL ranks; foreign bands are no error."""
        self._with_map(self._tmp, total=512, ratios=[183, 137, 168],
                        fr_pp=[0.377, 0.700, 0.442],
                        fr_tp=[0.006, 0.545, 0.449])
        import os
        os.environ["FLLIPER_PDFLIP_GROUP"] = "D"
        try:
            # Rank 2 holds from 336 on; with a window from 192 on its ids lie
            # partly outside -- the reader may only omit them.
            L = FakeLayer(512, 145, rank=2, shard=True, lo=192)
            local_ids = eo._card_residency_local(L, 145)
            self.assertTrue(local_ids is None or all(0 <= e < 145 for e in local_ids))
        finally:
            os.environ.pop("FLLIPER_PDFLIP_GROUP", None)

    def test_mutant_map_does_not_match_fraction(self):
        """The refusal that replaces the silent contradiction."""
        k = self._with_map(self._tmp, total=512, ratios=[183, 137, 168],
                            fr_pp=[0.377, 0.700, 0.442],
                            fr_tp=[0.006, 0.545, 0.449])
        import os
        os.environ["FLLIPER_PDFLIP_GROUP"] = "P"
        try:
            L = FakeLayer(512, 512, rank=0)
            local_ids = eo._card_residency_local(L, 512)
            # The presplit compares against resident_slot_count(E, frac).
            # With a fraction OTHER than the one the card was built
            # was, the numbers must diverge -- that's exactly what catches
            # the refusal, before anything is allocated.
            self.assertNotEqual(len(local_ids), eo.resident_slot_count(512, 0.50),
                                "otherwise the denial tests nothing")
        finally:
            os.environ.pop("FLLIPER_PDFLIP_GROUP", None)


if __name__ == "__main__":
    unittest.main()
