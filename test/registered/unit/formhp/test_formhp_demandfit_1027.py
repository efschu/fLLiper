# SPDX-License-Identifier: Apache-2.0
"""formhp-demandfit-1027: CHUNK-FIT prices a large chunk by its MEASURED allocation growth (a + b rows, upper hull), not by the
reserved peak that double-counts the held cache -- the f8e2ad38e6 chunk widths (16320 rows, 5813-6096 tok/s) come back.

The rule 27.10. (f8e2ad38e6 = prefill base, 26.10.). Figures pinned here (CPU only, one file):

  * f8e2 boot _1026_201743: "FORMHP-CHUNK-FIT rows=16320 cap=16384 need=6179 MiB avail=6877 MiB ... source=measured 3208 MiB at
    3776 rows"; its 16320-row chunks peaked at PDFLIP-VRAM-PEAK transient_mib=3917 / 3875 (no OOM);
  * formb84 7b5337f398: "rows=8768 ... need=5635 MiB ... measured 5635 MiB at 8768 rows" for a chunk whose real
    transient was 2276 MiB; then "rows=6656 need=4997 avail=5400" -- 6656-row chunks with 62927 tokens pending, decode idle;
    real transients 3023:1182 3849:1544 4032:1210 4564:1379 5440:1917 6450:2068 6656:2317 8768:2276 MiB;
  * formb86 c0dc803df5: "rows=4096 ... need=4339 MiB avail=5550 MiB ... measured 6200 MiB at 3086 rows small=4339 MiB
    ... measured/plan need 6602 MiB" -- the width sat at SMALL_MAX_ROWS (the small price ends there).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_chunk_fit as F
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

M = F.MIB
FORMB84 = [(3023, 1182), (3849, 1544), (4032, 1210), (4564, 1379), (5440, 1917), (6450, 2068), (6656, 2317), (8768, 2276)]


def _no_ring(rows):
    return 0


def test_hull_lies_above_every_point_and_extrapolates_at_most_twice_the_largest():
    a, b, rmax = F.demand_hull(FORMB84)
    assert all(a + b * r >= g - 1e-6 for r, g in FORMB84)
    assert 0.1 <= b <= 0.4 and rmax == 2 * 8768
    assert F.demand_hull([(3023, 1182)]) is None  # one size: no slope, the old prices
    assert F.demand_hull([(512, 900)]) is None  # below MIN_SAMPLE_ROWS: not a sample


def test_formb84_state_takes_about_twice_the_6656_rows():
    fit = F.demand_hull(FORMB84)
    sample = (8768, 5635 * M)  # the reserved-peak sample formb84 decided with
    old = F.fit_rows(16384, 5400 * M, 64, sample, mib_per_row=0.89, ring=_no_ring)
    new = F.fit_rows(16384, 5400 * M, 64, sample, mib_per_row=0.89, ring=_no_ring, fit=fit)
    # formb84 decided 6656 rows at need 4997 MiB (budget 5000). The drift is ONE commit, bisected 31.10. (CPU, this probe on each tree):
    # 0d34c92a1 formhp-hcpeak-1028 (merge e4be11ce3, 28.10.): the PLE short-conv booking counts its input x, 2 -> 3 x [rows, 10240] bf16
    # + 32 B index per row (ple_short_conv_transient_mib, 641 -> 961 MiB at 16384 rows). INTENDED (review r_qh6: x is held by the
    # caller's frame), not a cheaper plan: plan(6656) 3970.8 -> 4101.0 MiB and plan(8768) 4477.7 -> 4649.2 MiB both ROSE; but need(rows)
    # = plan(rows) x sample / plan(8768) with the formb84 sample, and the per-row share grew, so plan(6656)/plan(8768) fell 0.8868 ->
    # 0.8821 and need(6656) 4997.0 -> 4970.5 MiB; the old width therefore sits one page (64 rows) higher, 6720. The commit message
    # names this effect ("the steeper plan shape scales the sample one page above avail", oomab_1027). Nothing after it moved the
    # numbers (HEAD = e4be11ce3 here). The test's claim is the ratio, not formb84's knife edge: the hull takes about twice.
    assert old <= 6656 + 64 and new >= 12288 and new >= 1.9 * old  # 13184 rows (f8e2 ran 16320 with avail 6877)


def test_the_new_width_carries_its_real_transient_with_the_slack():
    fit = F.demand_hull(FORMB84)
    rows = F.fit_rows(16384, 5400 * M, 64, (8768, 5635 * M), mib_per_row=0.89, ring=_no_ring, fit=fit)
    a, b, _r = fit
    # f8e2's 16320-row chunk really needed 3917 MiB; the price of the chosen width keeps SLACK over the hull and the near-OOM line
    price = F.effective_need_bytes(rows, (8768, 5635 * M), mib_per_row=0.89, ring=_no_ring, fit=fit)
    assert price >= F.SMALL_SLACK * (a + b * rows) * M and price <= (5400 - F.NEAR_OOM_MIB) * M
    if rows >= 16000:
        assert price >= 3917 * M


def test_without_a_hull_the_prices_are_unchanged():
    for rows in (1024, 4096, 6656, 16384):
        assert F.effective_need_bytes(rows, (8768, 5635 * M), mib_per_row=0.89, ring=_no_ring) == \
            F.effective_need_bytes(rows, (8768, 5635 * M), mib_per_row=0.89, ring=_no_ring, fit=None)


def test_beyond_twice_the_largest_measured_chunk_the_old_price_holds():
    fit = F.demand_hull([(3015, 983), (3912, 1392)])  # formb86: largest measured 3912 rows
    assert fit[2] == 2 * 3912
    far = F.effective_need_bytes(16384, (3086, 6200 * M), mib_per_row=0.67, ring=_no_ring, fit=fit)
    assert far == F.need_bytes(16384, (3086, 6200 * M))


def test_chunkfit_collects_the_growth_points():
    cf = F.ChunkFit(16384, 64)
    for r, g in FORMB84:
        cf.note_demand(r, g * M)
    cf.note_demand(512, 300 * M)  # too small: ignored
    assert len(cf.demand_points) == len(FORMB84) and cf.demand_fit() == F.demand_hull(FORMB84)
