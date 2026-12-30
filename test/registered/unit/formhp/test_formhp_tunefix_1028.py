"""formhp-tunefix-1028: the per-tier lookup counts the swap tuner divides the DECODE graph clock by hold decode windows only.

formb150 (f5ac20a35, LANG load, prefills running): FORMHP-SWAP-TUNE cost_lookup_cpu_us=0.895 vs the night's 142 (formb129) --
the prompt windows (60k+ lookups each) were counted in tier_lookups, the clock they were divided into is decode only, so the
CPU tier looked cheaper than the 5090 (1.79 us) and the plan kept the decode's hot experts on the CPU (~790 per round).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.expert_heat_migration import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe.formhp_swaps import TierTables
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

E = 16
CAP = {TIER_HOST: 4, TIER_PEER1: 4, TIER_PEER2: 4, TIER_CPU: 4}


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _exec(L):
    s = sc.CascadeSettings(period_rounds=16, decay=0.75, min_observations=1, max_swaps_per_layer=4, slots_per_peer=8,
                           background=False, summary_every_s=0.0)
    assert s.lfu
    tabs = TierTables.initial(L, E, CAP)
    return sc.CascadeExecutor(tabs, s.executor_config(), s, clock=Clock()), tabs


def _cpu_mask(tabs, l):
    return np.asarray(tabs.tier_of[l]) == TIER_CPU


def _decode_then_prompt(L):
    decode = np.ones((L, E))
    prompt = np.full((L, E), 5000.0)  # far above one memory's worth of decode lookups: a prompt window
    return decode, prompt


def test_prompt_rows_stay_out_of_the_tier_lookups_row_path():
    L = 2
    ex, tabs = _exec(L)
    decode, prompt = _decode_then_prompt(L)
    for _ in range(20):
        for l in range(L):
            ex.observe_row(l, decode[l])
    before = ex.tier_lookups[TIER_CPU]
    for l in range(L):
        ex.observe_row(l, prompt[l])
    assert ex.tier_lookups[TIER_CPU] == before  # the prompt window adds nothing to the decode cost denominator
    for l in range(L):
        ex.observe_row(l, decode[l])
    assert ex.tier_lookups[TIER_CPU] == before + int(sum(decode[l][_cpu_mask(tabs, l)].sum() for l in range(L)))


def test_prompt_rows_stay_out_of_the_tier_lookups_matrix_path():
    L = 3
    ex, tabs = _exec(L)
    decode, prompt = _decode_then_prompt(L)
    for _ in range(20):
        ex.observe_rows(decode)
    before = ex.tier_lookups[TIER_CPU]
    ex.observe_rows(prompt)
    assert ex.tier_lookups[TIER_CPU] == before
    mixed = decode.copy()
    mixed[1] = prompt[1]  # one prompt layer among decode layers: only the decode layers count
    ex.observe_rows(mixed)
    want = int(sum(decode[l][_cpu_mask(tabs, l)].sum() for l in (0, 2)))
    assert ex.tier_lookups[TIER_CPU] == before + want


def test_decode_only_counts_are_unchanged():
    """Without prompts the counts are exactly the routed decode lookups per tier (the pre-fix behaviour)."""
    L = 2
    ex, tabs = _exec(L)
    rng = np.random.default_rng(3)
    total = 0
    for _ in range(10):
        R = rng.integers(0, 3, (L, E)).astype(np.float64)
        ex.observe_rows(R)
        total += int(sum(R[l][_cpu_mask(tabs, l)].sum() for l in range(L)))
    assert ex.tier_lookups[TIER_CPU] == total
