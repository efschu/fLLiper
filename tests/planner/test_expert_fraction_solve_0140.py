"""The planner spits out the expert fraction instead of taking it.



The occasion with number, fnFL2w73: PP2 holds 487 of 512 experts at FR_P 0.95,
after which 4,93 GB remain and the draft KV producer dies silently in C++
(`cu_mem_create: out of memory`, no Python traceback).
"""
import pytest

from flliper.srt.planner.pp_cut import solve_expert_fraction_per_stage


def test_solution_fits_budget_exactly():
    # One stage, 10 layers, 100 MiB dense + 1000 MiB experts per layer,
    # Budget 6000 MiB -> (6000 - 1000) / 10000 = 0.5
    f = solve_expert_fraction_per_stage(
        budgets_mib=[6000], stage_layers=[10], mean_layer_mib=100.0,
        expert_layer_mib=1000.0, num_experts=512, lru_rows=[0],
    )
    assert f == [0.5]
    # and the back-calculation hits the budget
    assert 10 * (100.0 + 1000.0 * f[0]) == 6000.0


def test_reserve_is_deducted_which_is_the_point():
    """Without reserve the result is the CEILING, not the recommendation -- the
    draft, the KV and the activations are still pending. w73 died exactly in
    this gap."""
    without = solve_expert_fraction_per_stage(
        budgets_mib=[6000], stage_layers=[10], mean_layer_mib=100.0,
        expert_layer_mib=1000.0, num_experts=512, lru_rows=[0],
    )[0]
    mit = solve_expert_fraction_per_stage(
        budgets_mib=[6000], stage_layers=[10], mean_layer_mib=100.0,
        expert_layer_mib=1000.0, num_experts=512, lru_rows=[0],
        reserve_mib_by_stage=[2000],
    )[0]
    assert mit < without and mit == pytest.approx(0.3)


def test_lru_rows_are_charged():
    f = solve_expert_fraction_per_stage(
        budgets_mib=[6000], stage_layers=[10], mean_layer_mib=100.0,
        expert_layer_mib=1024.0, num_experts=512, lru_rows=[32],
    )[0]
    # row_mib = 1024/512 = 2; 32 Zeilen = 64 MiB je Layer
    assert f == pytest.approx((6000 - 10 * (100 + 64)) / (10 * 1024))


def test_stage_that_cannot_carry_dense_gives_zero():
    """Clamped, but the caller shall name it: 0.0 here means NOT
    'fits tight', but 'this stage does not carry its dense weights'."""
    f = solve_expert_fraction_per_stage(
        budgets_mib=[500], stage_layers=[10], mean_layer_mib=100.0,
        expert_layer_mib=1000.0, num_experts=512, lru_rows=[0],
    )
    assert f == [0.0]


def test_above_one_is_clamped():
    f = solve_expert_fraction_per_stage(
        budgets_mib=[999999], stage_layers=[1], mean_layer_mib=1.0,
        expert_layer_mib=10.0, num_experts=512, lru_rows=[0],
    )
    assert f == [1.0]


def test_half_geometry_is_refused():
    with pytest.raises(ValueError, match="a half geometry"):
        solve_expert_fraction_per_stage(
            budgets_mib=[1000, 1000], stage_layers=[10, 10, 10],
            mean_layer_mib=1.0, expert_layer_mib=1.0, num_experts=1,
            lru_rows=[0, 0, 0],
        )


def test_w73_form_per_stage():
    """The real shape: PP cut 29/11/8, budgets from the arm (BUD_P
    25900/16000/15600 MiB), 512 experts. No verdict on the numbers --
    the test records that each stage yields ITS OWN ceiling and
    that the tightest stage has the smallest one."""
    f = solve_expert_fraction_per_stage(
        budgets_mib=[25900, 16000, 15600], stage_layers=[29, 11, 8],
        mean_layer_mib=60.0, expert_layer_mib=800.0, num_experts=512,
        lru_rows=[32, 32, 32],
    )
    assert len(f) == 3 and all(0.0 <= x <= 1.0 for x in f)
    # MEASURED, not expected: [0.979, 1.0, 1.0]. My first version
    # required f[0] < f[1] < f[2] and was wrong -- stage 1 and 2 are
    # CLAMPED, its computed ceiling lies above 1.0. That is exactly the
    # Finding: WITHOUT reserve the ceiling says "0.95 fits", and w73 is
    # died anyway, because the draft comes after. The ceiling alone
    # decides nothing; the RESERVE is the load-bearing entry.
    assert f[1] == 1.0 and f[2] == 1.0, f
    assert f[0] < 1.0, f          # 29 layers at 25,9 GB are the tight stage

    # HOW the reserve acts, as a table instead of an asserted threshold.
    # My second assumption ("5 GB draft pushes stage 2 below 0.95") was
    # also wrong -- measured:
    #     Reserve     0 MiB -> 0.979 / 1.000 / 1.000
    #     Reserve  5000 MiB -> 0.763 / 1.000 / 1.000
    #     reserve 11000 MiB -> 0.505 / 0.431 / 0.581
    # Stage 2 (8 layers at 15,6 GB) holds its full residency up to ~11 GB
    # reserve. The test binds the MONOTONICITY and the direction, not a
    # number that I did not measure.
    before = f
    for r in (2000, 5000, 8000, 11000):
        now = solve_expert_fraction_per_stage(
            budgets_mib=[25900, 16000, 15600], stage_layers=[29, 11, 8],
            mean_layer_mib=60.0, expert_layer_mib=800.0, num_experts=512,
            lru_rows=[32, 32, 32], reserve_mib_by_stage=[r, r, r],
        )
        assert all(a <= b for a, b in zip(now, before)), (r, now, before)
        before = now
    assert before[2] < 0.95, (
        f"with 11 GB reserve even the smallest stage must be below the "
        f"gefahrenen 0.95 fallen: {before}"
    )
