# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-bpfix-1106: CPU micro-benchmark of the swap cascade's pair plan with external V100 partners (230v5i).

Not a test (no ``test_`` prefix): ``python bench_formhp_v100plan_1106.py [reps] [--profile]`` prints ms per call of the driver's
``_plan_compute`` (the scheduler thread's inline plan: ``plan_programs`` + the lane admission) on the 230v5i form -- 48 layers x 512
experts, 5090 107 slots, two 3080s (BAR1 lanes), two V100s as tiers 4 / 5 (mailbox-only seats, 96 slots per seat and direction),
the rest on the CPU tier -- once with the V100s SWAPPING (tier class 1, swaps=1) and once STATIC (swaps only on the 3080s).
``--profile`` adds a cProfile of the swapping form (top 25 by cumulative time).
"""

from __future__ import annotations

import dataclasses
import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.expert_heat_migration import tier_class_table
from flliper.srt.layers.moe.formhp_swaps import TierTables

L, E = 48, 512
T4, T5 = 4, 5
CAP = {TIER_HOST: 107, TIER_PEER1: 132, TIER_PEER2: 132, T4: 89, T5: 40, TIER_CPU: 12}
SEATS = {TIER_PEER1: 0, TIER_PEER2: 1, T4: 2, T5: 3}
MAILBOX_SLOTS = 96


def world(swapping_v100: bool, seed: int = 0, v100_hot: bool = False):
    rng = np.random.default_rng(seed)
    order = np.stack([rng.permutation(E) for _ in range(L)])
    tabs = TierTables.initial(L, E, CAP, order=order)
    s = dataclasses.replace(sc.CascadeSettings(), background=False, summary_every_s=0.0, tune_every_s=0.0)
    tc = tier_class_table(4, static_seats=() if swapping_v100 else (2, 3))
    ex = sc.CascadeExecutor(tabs, s.executor_config(s.class_pairs(), tier_class=tc), s, top_k=8)
    ex.heat[:] = np.round(rng.gamma(0.6, 4.0, size=ex.heat.shape), 2)
    if v100_hot:  # 230v5i steady state: the V100 tiers hold hot experts the plan wants on the 5090 (no V100 pair ever commits: NOFLIP)
        tier = np.asarray(tabs.tier_of)
        ex.heat[np.isin(tier, (T4, T5))] *= 4.0
    ex._busy_layers = lambda *a: (np.ones(L, bool), np.ones(L, bool))  # every layer busy (the worst, a fresh window)
    rates = {TIER_PEER1: 20.45, TIER_PEER2: 20.45, T4: 11.1, T5: 3.3}  # 230v5i "FORMHP-SWAP v100 seats [2, 3]: ... link rates"
    ex.peer_bw = dict(rates)
    if swapping_v100:
        ex.peer_margin_scale = {t: v / max(rates.values()) for t, v in rates.items()}  # = formhp_construct
    ex.saturated, ex.peer_saturated = True, False  # 230v5i FORMHP-SWAP-SUMMARY: host_cap=384 saturated=1 peer_cap=96 peer_saturated=0
    return ex


def driver(ex):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.executor = ex
    d.seat_of_tier = dict(SEATS)
    d.external_seats = frozenset({2, 3})
    d.mailbox = types.SimpleNamespace(slots=MAILBOX_SLOTS, bar=types.SimpleNamespace(slots=MAILBOX_SLOTS, disabled=""))
    d.store = types.SimpleNamespace(cpu={})
    d.settings = types.SimpleNamespace(flip=False, idle_push=False)
    d.skips = {}
    d._lookups_at_commit = (0, 0)
    d.urgent_now = lambda: False
    d.room_now = lambda: False
    d._flip_hint = False
    return d


def plan_once(swapping_v100: bool, v100_hot: bool = False):
    import copy

    ex = copy.deepcopy(world(swapping_v100, v100_hot=v100_hot))
    d = driver(ex)
    d._flip_hint = False
    t0 = time.perf_counter()
    res = sc.CascadeSwapDriver._plan_compute(d, False)
    return (time.perf_counter() - t0) * 1e3, res, ex


def main(reps: int = 10, profile: bool = False) -> None:
    for hot in (False, True):
        for sw in (True, False):
            ms = []
            for _ in range(reps):
                dt, res, ex = plan_once(sw, hot)
                ms.append(dt)
            ms.sort()
            chosen, deferred = res[0], res[3]
            v100 = sum(1 for p in chosen if int(p.swap.promote_from) in (T4, T5) or int(p.swap.demote_from) in (T4, T5))
            print(f"heat {'v100hot' if hot else 'gamma  '} v100 {'swapping' if sw else 'static  '}: _plan_compute "
                  f"{ms[len(ms) // 2]:.2f} / {ms[0]:.2f} ms (med / min) chosen={len(chosen)} (v100 pairs {v100}) deferred={deferred} "
                  f"mailbox={ex.gated.get('mailbox', 0)} cap={ex.gated.get('cap', 0)} prebuild={getattr(ex, 'refused_prebuild', '-')}",
                  flush=True)
    if profile:
        import copy
        import cProfile
        import pstats

        pr = cProfile.Profile()
        ex = copy.deepcopy(world(True, v100_hot=True))
        d = driver(ex)
        pr.enable()
        sc.CascadeSwapDriver._plan_compute(d, False)
        pr.disable()
        pstats.Stats(pr).sort_stats("tottime").print_stats(15)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(int(args[0]) if args else 10, "--profile" in sys.argv)
