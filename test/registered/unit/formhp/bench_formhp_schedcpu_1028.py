# SPDX-License-Identifier: Apache-2.0
"""formhp-schedcpu-1028: CPU micro-benchmark of the Form B host scheduler's per-round plan paths at the real size
(48 layers x 512 experts, 117 5090 slots per layer, two 3080 tiers, the rest on the CPU tier, 6 decode seats).

Not a test (no ``test_`` prefix): ``python bench_formhp_schedcpu_1028.py [reps]`` prints ms per call of

* ``plan_programs`` (the swap cascade's LFU plan: C++ ranking + the Python take loop), cold and with ladder victims;
* ``ladder_pairs`` over all 48 layers (the KV-AHEAD ladder, called by the plan, ``ahead_due`` and ``ahead_pump``).
"""

from __future__ import annotations

import dataclasses
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.formhp_swaps import TierTables

L, E = 48, 512
CAP = {TIER_HOST: 117, TIER_PEER1: 130, TIER_PEER2: 130, TIER_CPU: E - 117 - 260}
N_VICTIMS = 24  # victims per layer of a predicted grow (117 -> 93 slots)


def world(seed: int = 0):
    rng = np.random.default_rng(seed)
    order = np.stack([rng.permutation(E) for _ in range(L)])
    tabs = TierTables.initial(L, E, CAP, order=order)
    s = dataclasses.replace(sc.CascadeSettings(), background=False, summary_every_s=0.0, tune_every_s=0.0)
    ex = sc.CascadeExecutor(tabs, s.executor_config(s.class_pairs()), s, top_k=8)
    ex.heat[:] = np.round(rng.gamma(0.6, 4.0, size=ex.heat.shape), 2)
    tier = np.asarray(tabs.tier_of)
    vic = {}
    for l in range(L):
        host = np.nonzero(tier[l] == TIER_HOST)[0]
        vic[l] = sorted(host.tolist(), key=lambda e: (ex.heat[l, e], e))[:N_VICTIMS]
    return ex, vic


def timeit(fn, reps: int) -> str:
    """median / min ms per call (the host runs a live boot beside the bench: the min is the work, the median the load)."""
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return f"{ts[len(ts) // 2]:.2f} / {ts[0]:.2f}"


def main(reps: int = 20) -> None:
    import copy

    ex0, vic = world()

    def plan(with_ladder: bool):
        ex = copy.deepcopy(ex0)
        ex.kv_ahead = (lambda: vic) if with_ladder else None
        ex._busy_layers = lambda *a: (np.ones(L, bool), np.ones(L, bool))  # every layer busy (the worst, a fresh window)
        return ex

    for lad in (False, True):
        exs = [plan(lad) for _ in range(reps + 1)]
        it = iter(exs)
        ms = timeit(lambda: next(it).plan_programs(), reps)
        print(f"plan_programs ladder={lad}: {ms} ms/call (med / min)")
    tier = np.asarray(ex0.tables.tier_of)
    H = ex0.heat
    ms = timeit(lambda: [ke.ladder_pairs(H[l], tier[l], vic[l]) for l in range(L)], reps)
    print(f"ladder_pairs x{L} layers: {ms} ms/call (med / min)")
    # one KV-AHEAD scan's row bookkeeping (ahead_pump): row_holders + _standby_of per layer, ~200 CPU rows per layer
    from types import SimpleNamespace

    rng = np.random.default_rng(5)
    n_rows = 200
    cpu_row = np.full((L, E), -1, np.int32)
    holder = {}
    for l in range(L):
        cpu = np.nonzero(tier[l] == TIER_CPU)[0]
        cpu_row[l, cpu] = rng.choice(n_rows, size=cpu.size, replace=False)
        hold = {int(r): int(e) for r, e in zip(cpu_row[l, cpu].tolist(), cpu.tolist())}
        host = np.nonzero(tier[l] == TIER_HOST)[0]
        free = sorted(set(range(n_rows)) - set(hold))
        hold.update({int(r): int(e) for r, e in zip(free, host.tolist())})  # host experts' standby copies
        holder[l] = hold
    fake = SimpleNamespace(holder=holder, store=SimpleNamespace(), _ahead_reserved={}, _n_rows=lambda l: n_rows)

    def scan():
        for l in range(L):
            ke.row_holders(tier[l], cpu_row[l], holder[l])
            ke.HostKvElastic._standby_of(fake, l, tier[l], cpu_row[l])

    print(f"ahead scan rows x{L} layers (row_holders + _standby_of): {timeit(scan, reps)} ms/call (med / min)")
    # one decode pass with a queue: ChunkFit decide()'s fit_rows + room()'s _room_saves (fit without the held room), hull read
    # twice; avail jitters by a few MiB per pass (the card's free VRAM), demand points / sample fixed between forwards
    from flliper.srt import formhp_chunk_fit as cf

    MIB = cf.MIB
    fit = cf.ChunkFit(16384, 64)
    for r in (2048, 3000, 4096, 6000, 8192, 8896, 10880, 12000):
        fit.note_demand(r, int((600 + 0.28 * r) * MIB))
    fit.sample, fit.demand_mib_per_row = (8896, 4000 * MIB), 0.3
    jit = iter(np.random.default_rng(1).integers(-24, 24, size=100000).tolist())
    memo = hasattr(fit, "_need_fn")

    def chunk_pass():
        fit._avail = (4000 + next(jit)) * MIB
        hull = fit.demand_fit()
        if memo:
            cf.fit_rows(fit.cap, fit._avail, fit.page, fit.sample, mib_per_row=fit.demand_mib_per_row, fit=hull,
                        need=fit._need_fn(hull))
        else:
            cf.fit_rows(fit.cap, fit._avail, fit.page, fit.sample, mib_per_row=fit.demand_mib_per_row, fit=hull)
        fit._fit_without(512 * MIB)

    print(f"chunk-fit pass (decide fit_rows + room _fit_without): {timeit(chunk_pass, reps * 20)} ms/call (med / min)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
