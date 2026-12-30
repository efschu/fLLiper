"""The D-side of the planner spits out its VRAM numbers.


 This was done for the P-stages;
here is the counterpart for the D-ranks.

THE TABLES IN THIS FILE ARE MEASURED, NOT EXPECTED. Sources per number
are next to the number; everything comes from /srv/flliper/evidence-665-f1:

  * ``vramwatch_fnFL2w80..w89.csv``  (ts,idx,name,used_mib,total_mib,pct)
  * ``boot_weg2_fnFL2w8*.D.log``     ([ct-stream-presplit] layer N ... |
    torch allocated X GiB reserved Y GiB, and [vram-census] ... after load)
  * ``fnFL2w83_374996e86478_0922_133145.log`` (the budget-D rows of the arm)

Rank -> NVML is NOT guessed: the D log row ``rank->card vector`` and the
``budget D ... ordinal=i nvml_idx=j`` rows consistently say
rank0 -> nvml1 (5090), rank1 -> nvml0 (3080), rank2 -> nvml2 (3080).
"""
import pytest

from flliper.srt.planner.pp_cut import (
    d_rank_available_mib,
    d_rank_budget_verdict,
    solve_expert_fraction_per_d_rank,
)

# --- THE MEASURED TABLES, in rank/ordinal order (5090 first) ----

#: NVML total size. vramwatch column ``total_mib``, all seven boots.
CARD_MIB = [32607.0, 20480.0, 20480.0]

#: TERM (b) -- the foreign context of the SLEEPING phase per card. Plateau
#: between P's falling asleep and D's rise, IDENTICAL across seven boots
#: (w80/w81/w82/w83/w86/w87/w89; each 6-10 consecutive samples):
#:     nvml0 = 852, nvml1 = 1342, nvml2 = 844
FREMD_MIB = [1342.0, 852.0, 844.0]

#: TERM (c) -- what the rank holds OUTSIDE the torch allocator, measured
#: as ``nvml_used - fremd - torch_reserved`` at the end of loading:
#:     rank1/nvml0: 18498 - 852 - 17091 =  555   (w86, w89)
#:     rank2/nvml2: 20034 - 844 - 18668 =  522   (w83, w86, w89)
#:     rank0/nvml1: 31860 - 1342 - 26890 = 3628  (w83) -- LOWER BOUND!
#: rank 0 never finished the load (cu_mem_create OOM), w86 read at the same
#: Position 32050 -> 3818. The 3628 is thus a lower end, not a final state.
NICHTTORCH_MIB = [3628.0, 555.0, 522.0]

#: What the launcher gave the ranks in w83 -- the three
#: ``PDFLIP-LAUNCH budget D group=D ordinal=i`` rows of the arm log, identical
#: with ``rank_gpu_memory_mib=[29680, 18560, 18552]`` in D's server_args.
BUD_D_W83 = [29680.0, 18560.0, 18552.0]

#: What the ranks REALLY occupied at the end of loading, without the foreign context
#: (vramwatch last state before death minus FREMD_MIB):
#:     rank0/nvml1: >= 32050 - 1342 = 30708 (w86; still rising, then OOM)
#:     rank1/nvml0:    18498 -  852 = 17646
#:     rang2/nvml2:    20034 -  844 = 19190
OCCUPIED_W83 = [30708.0, 17646.0, 19190.0]


# ---------------------------------------------------------------------------
# 1. The arithmetic, checked by hand
# ---------------------------------------------------------------------------

def test_available_is_card_minus_three_terms():
    a = d_rank_available_mib(
        card_total_mib=[10000.0], foreign_context_mib=[1000.0],
        nontorch_mib=[500.0], reserve_mib_by_rank=[2000.0],
    )
    assert a == [6500.0]


def test_without_reserve_it_is_ceiling_not_recommendation():
    without = d_rank_available_mib(
        card_total_mib=[10000.0], foreign_context_mib=[1000.0],
        nontorch_mib=[500.0],
    )[0]
    mit = d_rank_available_mib(
        card_total_mib=[10000.0], foreign_context_mib=[1000.0],
        nontorch_mib=[500.0], reserve_mib_by_rank=[2000.0],
    )[0]
    assert without == 8500.0 and mit == 6500.0 and mit < without


def test_half_balance_is_refused():
    with pytest.raises(ValueError, match="a half balance"):
        d_rank_available_mib(
            card_total_mib=[1.0, 2.0, 3.0], foreign_context_mib=[1.0],
            nontorch_mib=[1.0, 1.0, 1.0],
        )


# ---------------------------------------------------------------------------
# 2. THE W83-NACHSPIELTEST -- the actual point of this file
# ---------------------------------------------------------------------------

def test_w83_verdict_names_rank_zero_only():
    """With the measured terms the verdict falls, which w83 was missing.

    Rank 0 asks for 29680 MiB against 32607 - 1342 - 3628 = 27637 available.
    Rank 1 and rank 2 fit. The solver must name EXACTLY rank 0 -- a
    verdict that suspects all three is as worthless as none.
    """
    v = d_rank_budget_verdict(
        budgets_mib=BUD_D_W83, card_total_mib=CARD_MIB,
        foreign_context_mib=FREMD_MIB, nontorch_mib=NICHTTORCH_MIB,
    )
    assert [x.rank for x in v if not x.fits] == [0]
    assert v[0].available_mib == pytest.approx(27637.0)
    assert v[0].over_mib == pytest.approx(2043.0)
    # and both 3080s fit, with a nameable remainder
    assert v[1].available_mib == pytest.approx(20480 - 852 - 555)   # 19073
    assert v[2].available_mib == pytest.approx(20480 - 844 - 522)   # 19114
    assert v[1].over_mib == pytest.approx(-513.0)
    assert v[2].over_mib == pytest.approx(-562.0)


def test_w83_without_foreign_context_rank_zero_undetected():
    """MUTANT (b): term (b) removed -> the verdict flips.

    Without the foreign context rank 0 only reports 701 MiB of overshoot
    instead of 2043, and -- the actual damage -- the second term alone
    can no longer balance the card correctly: the available number is
    exactly the foreign context too high, on EVERY rank.
    """
    without_b = d_rank_budget_verdict(
        budgets_mib=BUD_D_W83, card_total_mib=CARD_MIB,
        foreign_context_mib=[0.0, 0.0, 0.0], nontorch_mib=NICHTTORCH_MIB,
    )
    mit = d_rank_budget_verdict(
        budgets_mib=BUD_D_W83, card_total_mib=CARD_MIB,
        foreign_context_mib=FREMD_MIB, nontorch_mib=NICHTTORCH_MIB,
    )
    for i, (a, b) in enumerate(zip(without_b, mit)):
        assert a.available_mib - b.available_mib == pytest.approx(FREMD_MIB[i]), (
            f"rank {i}: the missing term --d-foreign-context-mib shifts "
            f"the balance by exactly {FREMD_MIB[i]} MiB"
        )
    assert without_b[0].over_mib == pytest.approx(701.0)


def test_w83_without_non_torch_term_verdict_is_wrong():
    """MUTANT (c): term (c) removed -> rank 0 looks like it fits.

    This is the mutant that counts: WITHOUT --d-nontorch-mib the verdict reads
    'all three fit', and exactly this verdict sent w83 to its death.
    The test names the missing term explicitly.
    """
    without_c = d_rank_budget_verdict(
        budgets_mib=BUD_D_W83, card_total_mib=CARD_MIB,
        foreign_context_mib=FREMD_MIB, nontorch_mib=[0.0, 0.0, 0.0],
    )
    assert [x.rank for x in without_c if not x.fits] == [], (
        "without --d-nontorch-mib w83 looks like a fitting boot -- "
        "that was exactly the defect"
    )
    assert without_c[0].fits and without_c[0].over_mib == pytest.approx(-1585.0)
    # with the term it tips over
    mit_c = d_rank_budget_verdict(
        budgets_mib=BUD_D_W83, card_total_mib=CARD_MIB,
        foreign_context_mib=FREMD_MIB, nontorch_mib=NICHTTORCH_MIB,
    )
    assert not mit_c[0].fits


def test_measured_occupancy_matches_the_balance():
    """Crosscheck on the metal, not on the model.

    What the ranks REALLY occupied at the end (BELEGT_W83, from vramwatch minus
    foreign context) must match 'card minus foreign': the two 3080s
    below it, the 5090 at the ceiling. On the 5090, of 31265
    available MiB only 557 remain -- and the rank was still growing.
    """
    free_mib = [k - f for k, f in zip(CARD_MIB, FREMD_MIB)]
    assert free_mib == [31265.0, 19628.0, 19636.0]
    rest = [a - b for a, b in zip(free_mib, OCCUPIED_W83)]
    assert rest[0] == pytest.approx(557.0)      # 5090: at the physical edge
    assert rest[1] == pytest.approx(1982.0)
    assert rest[2] == pytest.approx(446.0)
    # Rank 1 stayed below its budget, rank 2 EXCEEDED its --
    # measured, not expected: 19190 occupied against 18552 given.
    assert OCCUPIED_W83[1] < BUD_D_W83[1]
    assert OCCUPIED_W83[2] > BUD_D_W83[2]
    assert OCCUPIED_W83[2] - BUD_D_W83[2] == pytest.approx(638.0)


def test_presplit_transient_is_measured_zero():
    """REFUTATION, with counter-evidence, instead of an adopted assumption.

    The working hypothesis was: 'the peak that the expert presplit requires
    beyond the final state' is the missing term. It is not. Over
    six boots (w80/w81/w82/w83/w86/w89) the MAXIMUM of
    ``torch ... reserved`` over all 48 ``[ct-stream-presplit] layer N``
    lines of a rank is IDENTICAL to the ``[vram-census] ... after load``
    value of the same rank. The presplit does not overshoot -- it grows linearly.

    The test holds the measured pairs fast, so the hypothesis does not
    come back.
    """
    # (rang, max reserved waehrend Presplit GiB, reserved after load GiB)
    measured = [(1, 16.69, 16.69), (2, 18.23, 18.23)]
    for rang, peak, final_state in measured:
        assert peak - final_state == pytest.approx(0.0), rang
    # Rank 0 ran the presplit COMPLETELY through (layer 47, reserved
    # 26.26 GiB = 26890 MiB) and only died AFTER that, behind
    # '#68 WORKER-TRANSPOSE'. 26890 + 555 (own context, like rank 1) +
    # 1342 (foreign) = 28787 MiB would have fit in 32607 -- the death came from
    # what was added outside of torch AFTER the presplit.
    assert 26890.0 + 555.0 + 1342.0 < CARD_MIB[0]


# ---------------------------------------------------------------------------
# 3. The fraction ceiling per D rank (the counterpart)
# ---------------------------------------------------------------------------

#: The row size, measured independently twice and equal:
#:   Launcher row PP-CUT FRACTION-SOLVE: 1238 MiB/Layer on 512 rows
#:   D-log w83, TP0 layer 47: 'resident buffers 0.42 GiB' over 180 rows
EXPERT_LAYER_MIB = 1238.0
NUM_EXPERTS = 512
N_LAYERS = 48


def test_fraction_ceiling_inverts_the_condition():
    f = solve_expert_fraction_per_d_rank(
        card_total_mib=[10000.0], foreign_context_mib=[1000.0],
        nontorch_mib=[500.0], n_layers=10,
        dense_layer_mib_by_rank=[100.0], expert_layer_mib=1000.0,
        num_experts=500, expert_span_by_rank=[250],
        scratch_rows_by_rank=[0],
    )[0]
    # available 8500; dense 10*100 = 1000; row = 1000/500 = 2 MiB
    # -> 7500 / (10 * 2 * 250) = 1.5 -> clamped to 1.0
    assert f == 1.0
    f2 = solve_expert_fraction_per_d_rank(
        card_total_mib=[10000.0], foreign_context_mib=[1000.0],
        nontorch_mib=[500.0], n_layers=10,
        dense_layer_mib_by_rank=[100.0], expert_layer_mib=1000.0,
        num_experts=500, expert_span_by_rank=[500],
        scratch_rows_by_rank=[0], reserve_mib_by_rank=[3000.0],
    )[0]
    # verfuegbar 5500; -1000 dense = 4500 / (10*2*500) = 0.45
    assert f2 == pytest.approx(0.45)


def test_scratch_rows_are_charged():
    without = solve_expert_fraction_per_d_rank(
        card_total_mib=[10000.0], foreign_context_mib=[0.0],
        nontorch_mib=[0.0], n_layers=10, dense_layer_mib_by_rank=[0.0],
        expert_layer_mib=1000.0, num_experts=500, expert_span_by_rank=[500],
        scratch_rows_by_rank=[0],
    )[0]
    mit = solve_expert_fraction_per_d_rank(
        card_total_mib=[10000.0], foreign_context_mib=[0.0],
        nontorch_mib=[0.0], n_layers=10, dense_layer_mib_by_rank=[0.0],
        expert_layer_mib=1000.0, num_experts=500, expert_span_by_rank=[500],
        scratch_rows_by_rank=[50],
    )[0]
    # 50 rows x 2 MiB x 10 layers = 1000 MiB less for the residency
    assert mit < without
    assert (without - mit) * (10 * 2 * 500) == pytest.approx(1000.0)


def test_half_geometry_is_refused():
    with pytest.raises(ValueError, match="half a geometry"):
        solve_expert_fraction_per_d_rank(
            card_total_mib=[1.0, 2.0, 3.0], foreign_context_mib=[0.0] * 3,
            nontorch_mib=[0.0] * 3, n_layers=1,
            dense_layer_mib_by_rank=[1.0], expert_layer_mib=1.0,
            num_experts=1, expert_span_by_rank=[1, 1, 1],
        )


def test_die_w83_form_je_rang():
    """The real shape: 48 layers, 512 experts at 1238 MiB/layer, spans from
    --rank-moe-ratio 183,137,168, scratch 44,48,48, with the measured
    terms (b) and (c). No verdict on the numbers -- what is recorded is
    that each rank yields ITS OWN ceiling and that the 5090 with the
    measured non-torch term no longer carries the run 0.70.
    """
    span = [192, 144, 176]  # 183/137/168 scaled to 512, rest to the last
    f = solve_expert_fraction_per_d_rank(
        card_total_mib=CARD_MIB, foreign_context_mib=FREMD_MIB,
        nontorch_mib=NICHTTORCH_MIB, n_layers=N_LAYERS,
        dense_layer_mib_by_rank=[62.0, 0.0, 0.0],   # --rank-tp-ratio 1,0,0
        expert_layer_mib=EXPERT_LAYER_MIB, num_experts=NUM_EXPERTS,
        expert_span_by_rank=span, scratch_rows_by_rank=[44, 48, 48],
    )
    assert len(f) == 3 and all(0.0 <= x <= 1.0 for x in f)
    used_fractions = [0.70, 0.60, 0.55]

    # OWN ASSUMPTION, DISPROVEN BY THE TEST (the same class as before, where
    # 'f[0] < f[1] < f[2]' failed): I had expected the ceiling names rank 0.
    # MEASURED without reserve: [0.878, 0.808, 0.663] -- ALL THREE are above
    # the run fractions. The ceiling alone decides even on the
    # nothing on the D side; the RESERVE (KV pool, draft, activations) is the
    # load-bearing input, and without it the ceiling says 'fits' over a boat,
    # that has died. That's exactly what --d-reserve-mib is for.
    assert all(m > g for g, m in zip(used_fractions, f)), f
    assert f == pytest.approx([0.8775, 0.8079, 0.6630], abs=1e-3), f

    # HOW the reserve works, as a MEASURED table instead of a claimed
    # Threshold (all three ranks the same reserve, MiB):
    #        0 -> 0.878 / 0.808 / 0.663
    #     2000 -> 0.788 / 0.688 / 0.565
    #     3400 -> 0.725 / 0.604 / 0.497
    #     4000 -> 0.698 / 0.569 / 0.467
    #     6000 -> 0.608 / 0.449 / 0.369
    # And the ORDER in which the ranks under their run fraction
    # fall (bisection on the same geometry):
    #     Rank 2 at 2308 MiB reserve -> Rank 1 at 3474 -> Rank 0 at 3955
    # This also contradicts my expectation "the 5090 first" -- and uncovers
    # agrees with the metal, where exactly rank 2 exceeded its budget.
    # The test binds the MONOTONY and this ORDER, not a number,
    # that no boot measured.
    before = f
    for r in (1000.0, 2000.0, 3000.0, 4000.0, 6000.0):
        now = solve_expert_fraction_per_d_rank(
            card_total_mib=CARD_MIB, foreign_context_mib=FREMD_MIB,
            nontorch_mib=NICHTTORCH_MIB, n_layers=N_LAYERS,
            dense_layer_mib_by_rank=[62.0, 0.0, 0.0],
            expert_layer_mib=EXPERT_LAYER_MIB, num_experts=NUM_EXPERTS,
            expert_span_by_rank=span, scratch_rows_by_rank=[44, 48, 48],
            reserve_mib_by_rank=[r, r, r],
        )
        assert all(a <= b for a, b in zip(now, before)), (r, now, before)
        before = now
    # Rank 2 is the tightest relative to its run fraction -- and that
    # matches the metal: rank 2 is the only one that has its budget
    # exceeded (19190 occupied against 18552 given, test above).
    def _above(r):
        now = solve_expert_fraction_per_d_rank(
            card_total_mib=CARD_MIB, foreign_context_mib=FREMD_MIB,
            nontorch_mib=NICHTTORCH_MIB, n_layers=N_LAYERS,
            dense_layer_mib_by_rank=[62.0, 0.0, 0.0],
            expert_layer_mib=EXPERT_LAYER_MIB, num_experts=NUM_EXPERTS,
            expert_span_by_rank=span, scratch_rows_by_rank=[44, 48, 48],
            reserve_mib_by_rank=[r, r, r],
        )
        return [i for i, (g, m) in enumerate(zip(used_fractions, now)) if g > m]

    assert _above(2000.0) == []            # below 2308 no one is above yet
    assert _above(2400.0) == [2]           # rank 2 first
    assert _above(3500.0) == [1, 2]        # then rank 1
    assert _above(4000.0) == [0, 1, 2]     # the 5090 last

    # MUTANT (c), one level deeper than in the verdict: without --d-nontorch-mib
    # every ceiling rises, and the 5090's the most -- the rank that holds the
    # lost boot is exactly the one for which the missing term matters most
    # pretends headroom.
    without_c = solve_expert_fraction_per_d_rank(
        card_total_mib=CARD_MIB, foreign_context_mib=FREMD_MIB,
        nontorch_mib=[0.0, 0.0, 0.0], n_layers=N_LAYERS,
        dense_layer_mib_by_rank=[62.0, 0.0, 0.0],
        expert_layer_mib=EXPERT_LAYER_MIB, num_experts=NUM_EXPERTS,
        expert_span_by_rank=span, scratch_rows_by_rank=[44, 48, 48],
    )
    assert all(a > b for a, b in zip(without_c, f)), (without_c, f)
    growth = [a - b for a, b in zip(without_c, f)]
    assert growth[0] == max(growth), (
        "without --d-nontorch-mib rank 0 (5090) gets the largest phantom headroom "
        f"({growth[0]:.3f} against {growth[1]:.3f} / {growth[2]:.3f}) -- the "
        "is the false statement that w83 died from"
    )
