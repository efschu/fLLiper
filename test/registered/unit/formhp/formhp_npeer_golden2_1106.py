# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 (S5b): the N=2 snapshot of the modules S5b makes generic -- boot plan (solve_boot_plan with a slot override),
swap cascade rule + inversions, the WP12 swap tables, cold-wave links, place cost, zero-copy cost model, graph clock, KV-elastic
ladder, exchange send/collect of a prefill window. Only APIs that existed at 87557879e are called; the output on that commit is
frozen in ``test_formhp_npeer_s5b_1106.GOLDEN_87557879E``."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict

import numpy as np
import torch

from formhp_npeer_golden_1106 import _h, _heat, _sum_order_hash


def _cascade() -> Dict[str, Any]:
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    rng = np.random.default_rng(5)
    out: Dict[str, Any] = {}
    E = 64
    for i in range(3):
        u = rng.pareto(1.3, size=E) * 10
        tier = rng.permutation(np.repeat([0, 1, 2, 3], [12, 10, 10, 32])).astype(np.int64)
        moves = sc.plan_lfu_layer(u, tier)
        out[f"lfu{i}"] = repr([(type(m).__name__, getattr(m, "gain", None),
                                tuple(getattr(m, "swaps", ())) if hasattr(m, "swaps") else repr(m)) for m in moves])
        out[f"inv{i}"] = list(sc.tier_inversions(u, tier, decay=0.9))
    U = rng.pareto(1.3, size=(4, E)) * 10
    T = np.stack([rng.permutation(np.repeat([0, 1, 2, 3], [12, 10, 10, 32])) for _ in range(4)])
    out["inv_all"] = list(sc.tier_inversions_all(U, T, decay=0.9))
    out["dirs"] = sc.move_directions([(0, 1, 3, 0, 1, 2), (0, 2, 1, 1, 0, 3), (1, 3, 2, 0, 3, 4)])
    return out


def _swaps() -> Dict[str, Any]:
    from flliper.srt.layers.moe import formhp_swaps as sw

    cap = {0: 3, 1: 2, 2: 2, 3: 5}
    order = np.stack([np.random.default_rng(l).permutation(12) for l in range(3)])
    t = sw.TierTables.initial(3, 12, cap, order)
    sw.check_tier_invariants(t, cap)
    return {"tables": _h(t.tier_of, t.slot_of, t.cpu_row), "counts": {str(k): v for k, v in t.tier_counts(1).items()},
            "gpu_tiers": list(sw.GPU_TIERS)}


def _cold_and_place() -> Dict[str, Any]:
    from flliper.srt.layers.moe import formhp_cold_waves as cw
    from flliper.srt.layers.moe import formhp_place_cost as plc

    links = cw.default_links()
    out: Dict[str, Any] = {"links": repr(links)}
    rng = np.random.default_rng(9)
    u = rng.pareto(1.2, size=48) * 5
    tr = rng.permutation(np.repeat([0, 1, 2, 3], [10, 8, 8, 22])).astype(np.int64)
    m = plc.PlaceCost.seed()
    p = u / u.sum()
    P = {R: plc.expected_touched(p, R * m.top_k) for R in m.rows}
    out["layer_times"] = repr(plc.layer_times(P, tr, m, (0, 1, 2)))
    out["pairs"] = repr(plc.plan_cost_pairs(u, tr, m, (0, 1, 2), max_pairs=3))
    return out


def _zc() -> Dict[str, Any]:
    from flliper.srt.layers.moe import formhp_zc as zc

    m = zc.ZcCostModel()
    out: Dict[str, Any] = {"names": {str(k): v for k, v in zc.OWNER_NAMES.items()}, "tie": list(zc.TIE_ORDER)}
    c, f = zc.plan_owners(37, m)
    out["counts"] = {str(k): v for k, v in c.items()}
    out["finish"] = {str(k): round(v, 9) for k, v in f.items()}
    out["rows"] = {str(k): v for k, v in zc.assign_rows(list(range(40, 0, -1)), c).items()}
    out["line"] = zc.plan_line(7, [c, c], [f, f])
    return out


def _graphclock() -> Dict[str, Any]:
    from flliper.srt import formhp_graphclock as gc

    L = 6
    X, D = [], []
    t = 1000
    for l in range(L):
        x = [0] * 8
        d = [0] * 8
        x[0], x[1] = t, t + 10
        d[0], d[1] = t + 12, t + 20
        x[2], x[3], x[4] = t + 30, t + 3000 + 500 * (l % 3), t + 3600 + 500 * (l % 3)
        x[5], x[6], x[7] = (t + 2000 + 300 * l, t + 2500 + (-1) ** l * 700, 1) if l != 4 else (t + 2100, 0, 1)
        d[2] = x[4] + 10
        d[3] = d[2] + (5000 if l == 2 else 100)
        d[4] = d[3] + 50
        d[5] = 1 if l == 5 else 0
        X.append(x)
        D.append(d)
        t = d[4] + 400
    seg = gc.segments_from_trace(X, D, L)
    legs = gc.legs_from_trace(X, L)
    return {"seg": json.loads(json.dumps(seg, sort_keys=True, default=repr)), "legs": legs}


def _kv_ladder() -> Dict[str, Any]:
    from flliper.srt import formhp_kv_elastic as kve

    rng = np.random.default_rng(13)
    out = {}
    for i in range(3):
        heat = rng.pareto(1.2, size=40) * 3
        tr = rng.permutation(np.repeat([0, 1, 2, 3], [8, 6, 6, 20])).astype(np.uint8)
        vic = [int(e) for e in np.flatnonzero(tr == 0)[:4]]
        out[f"l{i}"] = repr(kve.ladder_pairs(heat, tr, vic))
    return out


def _boot_plan() -> Dict[str, Any]:
    from flliper.srt import formhp_construct as fc

    inp = fc.BootInputs(budgets_mib=(32607, 20480, 20480), capacity_override=(120, 130, 128), heat_prior="")
    try:
        b = fc.solve_boot_plan(inp)
    except Exception as exc:  # noqa: BLE001 -- the snapshot records the refusal itself
        return {"err": f"{type(exc).__name__}: {str(exc)[:200]}"}
    t = b.tables
    return {"tables": _h(t.tier_of, t.slot_of, t.cpu_row), "capacity": {str(k): v for k, v in t.capacity.items()},
            "roles": list(fc.ROLES), "tier_of_role": {k: v for k, v in fc.TIER_OF_ROLE.items()},
            "cap_role": [b.capacity_of(r) if hasattr(b, "capacity_of") else None for r in fc.ROLES]}


def golden2_snapshot() -> Dict[str, Any]:
    return {"cascade": _cascade(), "swaps": _swaps(), "cold_place": _cold_and_place(), "zc": _zc(),
            "graphclock": _graphclock(), "kv_ladder": _kv_ladder(), "boot_plan": _boot_plan(),
            "sum_order": _sum_order_hash()}


if __name__ == "__main__":
    print(json.dumps(golden2_snapshot(), sort_keys=True, default=repr))
