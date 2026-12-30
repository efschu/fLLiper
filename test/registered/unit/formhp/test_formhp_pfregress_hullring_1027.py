# SPDX-License-Identifier: Apache-2.0
"""formhp-pfregress-1027 HULL-RING: the demand hull's points are allocation growths of whole prefill forwards -- the stream-all
ring is allocated INSIDE the round (formhp_cold_stream._ring_for, torch.empty) and dropped at its last window
(formhp_worker_forward end_round), so every point already contains it. Adding ``ring`` to the hull price counted it twice.

Pinned (formb98 d04fcaf411): "FORMHP-CHUNK-FIT rows=8896 cap=16384 need=4841 MiB avail=5260 MiB ... hull=4841 MiB
(1.25 x (644 + 0.279 MiB/row) + 256 + ring 675 ...)", while the chunk's PDFLIP-VRAM-PEAK transient_mib was 2234 (2205-2365 for the
following ~8.9k-row chunks). f8e2ad38e6 ran 16320-row chunks (transient 3917 MiB).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_chunk_fit as F
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

M = F.MIB
FIT_FORMB98 = (644.0, 0.279, 20352)


def _ring675(rows):
    return 675 * M if rows >= 4096 else 337 * M


def _no_ring(rows):
    return 0


def test_the_hull_price_carries_no_second_ring():
    for rows in (4096, 8896, 12800, 16320):
        assert F.hull_need_bytes(rows, FIT_FORMB98, _ring675) == F.hull_need_bytes(rows, FIT_FORMB98, _no_ring)


def test_formb98_state_runs_wider_than_8896_rows_and_keeps_the_slack_over_its_transient():
    sample = (9344, 5523 * M)
    rows = F.fit_rows(16384, 5260 * M, 64, sample, mib_per_row=0.40, ring=_ring675, fit=FIT_FORMB98)
    assert rows >= 10816, rows
    price = F.effective_need_bytes(rows, sample, mib_per_row=0.40, ring=_ring675, fit=FIT_FORMB98)
    # the measured transient scales ~0.25 MiB/row (2234 MiB at 8896 rows): the price stays far above it
    assert price >= 1.5 * (2234 * M) * rows / 8896
    assert price <= 5260 * M - F.NEAR_OOM_MIB * M


def test_small_chunks_and_the_old_price_are_untouched():
    for rows in (512, 2048, 4096):
        assert F.small_need_bytes(rows, 0.40, _ring675) == int((F.SMALL_SLACK * 0.40 * rows + F.SMALL_FIXED_MIB) * M) + _ring675(rows)
