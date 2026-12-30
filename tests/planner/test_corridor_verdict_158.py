"""The verdict rates the corridor -- separate from the physics.

fnFL2w130 and w131 both died because the verdict said green and the
card then ran on 124 MiB free. The bytes FIT (fits=True); it was the
operating rule that broke.
"""
from flliper.srt.planner.pp_cut import d_rank_budget_verdict as budget_verdict

# The measured shape of fnFL2w131, order TP0,TP1,TP2 = nvml1,nvml0,nvml2
W131 = dict(budgets_mib=[28240, 16672, 16672],
            card_total_mib=[32607, 20480, 20480],
            foreign_context_mib=[1446, 896, 894],
            nontorch_mib=[1981, 528, 524])
FLOOR = 1055.0


def test_without_floor_not_silently_green():
    """A missing term means 'not booked', not 'does not exist'."""
    for v in budget_verdict(**W131):
        assert v.corridor_ok is True
        assert "NICHT GEPRUEFT" in v.corridor_note


def test_5090_breaks_corridor_although_bytes_fit():
    v0 = budget_verdict(**W131, corridor_floor_mib=FLOOR)[0]
    assert v0.fits is True, "the physics fits -- that was never the problem"
    assert v0.corridor_ok is False
    assert round(v0.rest_mib) == 940
    assert "115 MiB below the Floor" in v0.corridor_note


def test_the_3080s_are_fine():
    for v in budget_verdict(**W131, corridor_floor_mib=FLOOR)[1:]:
        assert v.corridor_ok is True and v.fits is True


def test_mutant_without_145_terms_looks_green():
    """The state BEFORE today's fix: fremd=0, nichttorch=0.

    Exactly like this every boot ran until 22.09. -- and exactly for that reason it went
    unnoticed that the 5090 runs at the limit."""
    blind = dict(W131, foreign_context_mib=[0, 0, 0], nontorch_mib=[0, 0, 0])
    v0 = budget_verdict(**blind, corridor_floor_mib=FLOOR)[0]
    assert v0.corridor_ok is True, "without the terms nothing stands out"
    assert round(v0.rest_mib) == 4367
    # With the terms it is 940 -- 3427 MiB difference, which the planner
    # booked as free.
    assert round(budget_verdict(**W131, corridor_floor_mib=FLOOR)[0].rest_mib) == 940


def test_mutant_just_above_and_just_below():
    v = budget_verdict(**W131, corridor_floor_mib=940.0)[0]
    assert v.corridor_ok is True, "exactly on the floor is ok"
    v = budget_verdict(**W131, corridor_floor_mib=941.0)[0]
    assert v.corridor_ok is False, "one MiB below it is not"
