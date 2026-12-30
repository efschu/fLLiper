"""The PP fractions go as VECTOR into the card.

Two layouts exist so that each phase gets its optimum -- one
number for all three stages throws that away. The layer-weighted
mean had been formed; fnFL2w64 died from that with "95 own cold experts have
no slot in the CARD", because the card assumed a residency that
has NO stage.
"""
import inspect

from flliper.srt.layers.moe import expert_map as em


def test_vector_is_computed_per_stage():
    res = em.resident_unsharded([0.367, 0.75, 0.95], 512)
    # 487 instead of 486 -- the card now counts like the rank.
    # ceil(512*0.95) = 487, round(512*0.95) = 486. The 188 and 384 are
    # untouched, because 0.367 and 0.75 give the same on both paths.
    assert [len(x) for x in res] == [188, 384, 487]


def test_scalar_keeps_the_old_form():
    assert [len(x) for x in em.resident_unsharded(0.367, 512)] == [188]


def test_cold_is_what_worst_stage_does_not_hold():
    """Not the union (that would see 26) -- the store must be able to serve
    stage 0, which only holds 188 of 512."""
    k = em.build(512, [183, 137, 168], [0.367, 0.75, 0.95], [0.70, 0.60, 0.55])
    assert k["slots"] == 512 - 188, k["slots"]


def test_map_sees_good_supply_of_3080s():
    """shared_resident must rise when the later stages hold more
    -- otherwise the flip plans moves that are unneeded."""
    hoch = em.build(512, [183, 137, 168], [0.367, 0.75, 0.95], [0.70, 0.60, 0.55])
    flat = em.build(512, [183, 137, 168], 0.367, [0.70, 0.60, 0.55])
    assert hoch["shared_resident"] > flat["shared_resident"]


def test_launcher_passes_vector_through():
    from flliper.srt.pdflip import launcher as L

    src = inspect.getsource(L)
    i = src.index("_pp_frac = ")
    code = "\n".join(z for z in src[i:i + 200].split("\n")
                     if not z.lstrip().startswith("#"))
    assert "list(_fr_p)" in code, "the launcher averages again"
