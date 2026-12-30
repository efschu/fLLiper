"""CARD AND RANK MUST MEAN THE SAME SET -- one formula, not two.

fnFL2w133 died on `113 own cold experts have no slot in the KARTE
`. The visible trigger was the half-built mirror, but
the SILENT cause is older and hits EVERY boot, even without
mirror: the card and the rank compute their residency size with
DIFFERENT FORMULAS.

    Rank  (expert_offload.resident_slot_count):  max(1, ceil(f * n))
    Card (expert_map.resident_sharded/_unsharded):   round(n * f)

Measured against the eight fractions that were really run today,
SEVEN diverge. Example P-stage 0 at FR_P 0.459 over 512
experts: the rank holds 236 resident, the card writes down 235. The
Card therefore calls id 235 cold and gives it a store slot that the
rank never uses -- and in the mirrored form this becomes the
abort, because the shift no longer conceals the off-by-one.

This is two sides of a seam asking the same: both sides must
ask the SAME function with the SAME argument. The card is the
younger side, so it follows the existing code -- `resident_slot_count`
depends on the VRAM sizing (latch) and has consumers that the card does not.
"""

import math
import unittest

from flliper.srt.layers.moe.expert_map import (
    bounds,
    build,
    resident_sharded,
    resident_unsharded,
    scaled_spans,
)
from flliper.srt.layers.moe.expert_offload import resident_slot_count


# The fractions that were really run on 22.09. (arm + boot logs).
REAL_CASES = [
    ("P Stufe 0, w133", 512, 0.459),
    ("P uniform, w132", 512, 0.309),
    ("D Rang 0, w133", 192, 0.400),
    ("D Rang 1, w133", 144, 0.545),
    ("D Rang 2, w133", 176, 0.449),
    ("D Rang 1, Bestform", 137, 0.564),
    ("D Rang 2, Bestform", 168, 0.467),
]


class TestOneFormulaForBothSides(unittest.TestCase):
    def test_unsharded_counts_like_the_rank(self):
        """P: the card writes exactly as many resident as the rank holds."""
        for name, total, f in [(n, t, x) for n, t, x in REAL_CASES if t == 512]:
            with self.subTest(name):
                emap = resident_unsharded([f], total)[0]
                self.assertEqual(
                    len(emap),
                    resident_slot_count(total, f),
                    f"{name}: Karte {len(emap)} != Rang "
                    f"{resident_slot_count(total, f)} -- die eine Id "
                    f"in between is resident in rank and cold in card",
                )

    def test_sharded_counts_per_rank_like_the_rank(self):
        """D: same per band, against the SCALED spans."""
        ratios, fr = [183, 137, 168], [0.400, 0.545, 0.449]
        spans = scaled_spans(ratios, 512)
        res = resident_sharded(ratios, fr, 512)
        for i, (span, f) in enumerate(zip(spans, fr)):
            with self.subTest(rang=i, span=span, f=f):
                self.assertEqual(len(res[i]), resident_slot_count(span, f))

    def test_formula_is_shared_not_copied(self):
        """The guard against the regression: expert_map CALLS the function.

        A test for numeric equality alone would let a rebuilt
        `ceil` copy through -- and a copy diverges again the
        next time. That's why this test reads the source.
        """
        import inspect

        from flliper.srt.layers.moe import expert_map as em

        source = inspect.getsource(em)
        self.assertIn(
            "resident_slot_count",
            source,
            "expert_map must CALL the rank's counting, not rebuild it",
        )
        for fn in (em.resident_sharded, em.resident_unsharded):
            self.assertNotIn(
                "round(",
                inspect.getsource(fn),
                f"{fn.__name__} rounds on its own instead of asking",
            )

    def test_lower_bound_one_moves_along(self):
        """`max(1, ...)`: FR_D[0]=0.006 over 183 -> the rank holds 2, never 0.

        The old card formula gave 1 here; a rank holding 2 thus
        had one id too many booked as 'cold'.
        """
        self.assertEqual(len(resident_sharded([183, 137, 168], [0.006, 0.5, 0.5], 512)[0]),
                         resident_slot_count(scaled_spans([183, 137, 168], 512)[0], 0.006))

    def test_map_stays_self_consistent(self):
        """After the rebuild the card must still add up: resident + slots."""
        k = build(512, [183, 137, 168], 0.459, [0.400, 0.545, 0.449])
        for phase in ("P", "D"):
            res = k["phases"][phase]["resident"]
            slot_of = k["phases"][phase]["slot_of"]
            for i, r in enumerate(res):
                überlappung = set(r) & {int(g) for g in slot_of}
                self.assertEqual(
                    überlappung, set(),
                    f"{phase}/{i}: {len(überlappung)} ids are resident AND in the store",
                )

    def test_mutant_round_dies(self):
        """Crosscheck: with `round` the real cases diverge again."""
        divergent = [
            name for name, n, f in REAL_CASES
            if round(n * f) != resident_slot_count(n, f)
        ]
        self.assertGreaterEqual(
            len(divergent), 5,
            "If `round` and `ceil` coincided here, this test would be "
            "blind -- he lives off the fact that they do NICHT do it",
        )


if __name__ == "__main__":
    unittest.main()
