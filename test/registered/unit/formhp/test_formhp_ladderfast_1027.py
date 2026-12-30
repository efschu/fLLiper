# SPDX-License-Identifier: Apache-2.0
"""formhp-plancpp-1027: ladder_pairs (set membership) and _referenced_rows (vectorised) equal their former forms."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import formhp_kv_elastic as ke
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _ladder_old(heat_row, tier_row, victims, min_gap=ke.LADDER_MIN_GAP):
    heat = np.asarray(heat_row, dtype=np.float64)
    tier_row = np.asarray(tier_row)
    vic = [int(e) for e in victims if int(tier_row[int(e)]) == ke.TIER_HOST]
    n = len(vic)
    if not n:
        return []
    peers = [int(e) for e in np.nonzero((tier_row == ke.TIER_PEER1) | (tier_row == ke.TIER_PEER2))[0].tolist()]
    if not peers:
        return []
    merged = sorted([(float(heat[e]), 0, e) for e in vic] + [(float(heat[e]), 1, e) for e in peers])
    cold = merged[:n]
    out_v = sorted((e for e in vic if (float(heat[e]), 0, e) not in cold), key=lambda e: (-float(heat[e]), e))
    in_w = sorted((e for h, side, e in cold if side == 1), key=lambda e: (float(heat[e]), e))
    pairs = []
    for v, w in zip(out_v, in_w):
        if float(heat[v]) < float(heat[w]) + float(min_gap):
            break
        pairs.append((v, w, int(tier_row[w])))
    return pairs


@pytest.mark.parametrize("seed", range(30))
def test_ladder_pairs_equal_old(seed):
    rng = np.random.default_rng(seed)
    E = 256
    tier = rng.choice([0, 1, 2, 3], size=E, p=[0.3, 0.15, 0.15, 0.4])
    heat = np.round(rng.gamma(0.6, 4.0, size=E), 1)
    host = np.nonzero(tier == 0)[0]
    vic = rng.choice(host, size=min(len(host), int(rng.integers(1, 60))), replace=False).tolist()
    assert ke.ladder_pairs(heat, tier, vic) == _ladder_old(heat, tier, vic)


@pytest.mark.parametrize("seed", range(10))
def test_referenced_rows_equal_old(seed):
    rng = np.random.default_rng(seed)
    E = 256
    tier = rng.choice([0, 1, 2, 3], size=E)
    rows = rng.integers(-1, 120, size=E)
    old = {int(rows[e]) for e in np.nonzero(tier == ke.TIER_CPU)[0].tolist() if int(rows[e]) >= 0}
    assert ke._referenced_rows(tier, rows) == old
