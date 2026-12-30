# SPDX-License-Identifier: Apache-2.0
"""formhp-lfunoise-1028: the decayed-LFU pair test does not swap on the sampling noise of the heat. CPU only.

formb171 8dbf436b00 bs6: 10.6 % of 35246 moves were reversals (in the jobs with ladder pairs: ladder 26.6 %
of the moves -- formhp-ladderhold-1028 handles that part); gap_peer_cpu 0.43 and gap_host_peer 17 lookups against ~470 lookups
per expert, sigma ~15 (decayed Poisson count, d 0.998: sqrt(H / (1 + d))).

Pinned (one file, plain pytest, never -n):
  * repro: a 3080 candidate 10 lookups above a 5090 victim at H ~470 (below the noise) -> no pair (RED on the line: a pair);
  * a gap far above the noise (230 lookups) -> the pair as before (MUTANT GUARD, danger direction: a margin that blocks real
    moves would freeze the placement on the boot prior);
  * resampled heat around two near-equal experts: over 40 plans the placement flips at most once with the margin;
  * FLLIPER_FORMHP_SWAP_LFU_NOISE_Z=0 = the old pair test; lfu_noise_heat keeps the order inside a tier.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_kvahead_ladder_1027 as KL  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_LFU_NOISE_Z", raising=False)


def _heat(cand: float, victim: float = 470.0):
    #      host 0-3 (0 = the coldest 5090 expert)   peer1 4-7 (4 = the candidate)   peer2 8-11   cpu 12-15
    return [victim, 2000, 2000, 2000] + [cand, 300, 300, 300] + [300, 300, 300, 300] + [0, 0, 0, 0]


def _plan(heat):
    _t, ex = KL.world(heat, peer_margin=0.0)
    return KL.moves(ex, ex.plan_programs()[0])


def test_repro_formb171_a_gap_below_the_noise_makes_no_pair():
    mv = _plan(_heat(480.0))
    assert (0, 4) not in mv and (0, 0) not in mv, mv


def test_switch_off_is_the_old_pair_test(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LFU_NOISE_Z", "0")
    mv = _plan(_heat(480.0))
    assert mv.get((0, 4)) == (TIER_PEER1, TIER_HOST) and mv.get((0, 0), (0, 0))[0] == TIER_HOST, mv


def test_mutant_guard_a_gap_far_above_the_noise_still_pairs():
    mv = _plan(_heat(700.0))
    assert mv.get((0, 4)) == (TIER_PEER1, TIER_HOST), mv


def test_resampled_heat_does_not_flip_the_placement(monkeypatch):
    def flips(z: str) -> int:
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_LFU_NOISE_Z", z)
        rng = np.random.default_rng(7)
        tabs, ex = KL.world(_heat(470.0), peer_margin=0.0)
        n, last = 0, int(np.asarray(tabs.tier_of[0])[0])
        for _ in range(40):
            h = np.asarray(_heat(470.0), dtype=np.float64)
            h[[0, 4]] = rng.poisson(470.0, 2)  # the two near-equal experts: same rate, sampled
            ex.heat[0] = h
            ch, *_ = ex.plan_programs()
            ex.apply_edits(ch)
            now = int(np.asarray(tabs.tier_of[0])[0])
            n += int(now != last)
            last = now
        return n

    off, on = flips("0"), flips("2")
    assert on <= 1 and on <= off, (off, on)  # one 2-sigma event in 40 plans at most


def test_noise_heat_keeps_the_order_inside_a_tier_and_shifts_by_role():
    H = np.array([[100.0, 400.0, 100.0, 400.0, 50.0]])
    rows = np.array([[TIER_HOST, TIER_HOST, TIER_PEER1, TIER_PEER1, TIER_CPU]])
    h = sc.lfu_noise_heat(H, rows, 2.0, 0.998, "host")
    assert h[0, 0] > 100 and h[0, 1] > 400 and h[0, 2] < 100 and h[0, 3] < 400 and h[0, 4] < 50
    assert h[0, 0] < h[0, 1] and h[0, 2] < h[0, 3]
    p = sc.lfu_noise_heat(H, rows, 2.0, 0.998, "peers")
    assert p[0, 2] > 100 and p[0, 4] < 50
    assert np.array_equal(sc.lfu_noise_heat(H, rows, 0.0, 0.998, "host"), H)
