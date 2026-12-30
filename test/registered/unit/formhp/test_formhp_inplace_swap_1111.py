"""formhp-inplace-1111 (a swap of two occupied homes needs NO free home; review B1: the swaps must actually pass
ALL three gates -- _check_flip, stale_moves AND the take-time _aux_check_moves -- not just rise the counters).

Driver-level: a FULL layer (no spare home), an inversion, the swap moves pass _check_flip + _aux_check_moves + stale_moves and
order the layer; no_spare=0. Mutant: FLLIPER_FORMHP_SWAP_INPLACE=0 (free-home Pflicht back) -> every gate refuses (red).
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.pace import pace  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver


def _full_layer(L=1, E=8):
    """Every home occupied (NO spare): v100a (tier 4, fast) holds the COLDEST experts, v100b (tier 5, slow) the HOTTEST --
    an inversion at v100a|v100b. 5090 / 3080 empty in this layer."""
    tier_of = np.zeros((L, E), np.int8)
    slot_of = np.zeros((L, E), np.int32)
    cpu_row = np.full((L, E), -1, np.int32)
    heat = np.zeros((L, E), np.float64)
    half = E // 2
    for e in range(half):
        tier_of[0, e] = 4
        slot_of[0, e] = e
        heat[0, e] = 10.0 + e
    for e in range(half, E):
        tier_of[0, e] = 5
        slot_of[0, e] = e - half
        heat[0, e] = 100.0 + e
    tables = types.SimpleNamespace(tier_of=tier_of, slot_of=slot_of, cpu_row=cpu_row)
    return tables, heat


def _drv(tables):
    d = object.__new__(D)
    d.executor = types.SimpleNamespace(tables=tables)
    d.lent_code_override = 99
    d.seat_of_tier = {1: 0, 2: 1, 4: 2, 5: 3}
    d.seats_off = ()
    d.settings = types.SimpleNamespace(tier_classes={})
    d._v100_held = lambda l, t: False
    d._spares = lambda l, tier, taken=None: []          # FULL layer: no spare home on any tier
    return d


def _swap_moves(tables, heat):
    """The hot-up / cold-down permutation: cold expert e (tier4 slot e) <-> hot expert e+half (tier5 slot e)."""
    half = tables.tier_of.shape[1] // 2
    moves = []
    for e in range(half):
        h = e + half
        moves.append((0, e, 4, e, 5, e))                # cold -> the hot expert's tier5 home
        moves.append((0, h, 5, e, 4, e))                # hot -> the cold expert's tier4 home
    return moves


def _apply(moves, tables):
    for (l, e, st, ss, dt, ds) in moves:
        tables.tier_of[l, e] = dt
        tables.slot_of[l, e] = ds


def test_full_layer_no_spare_and_inversion():
    tables, heat = _full_layer()
    d = _drv(tables)
    assert d._spares(0, 4) == [] and d._spares(0, 5) == []
    row = tables.tier_of[0]
    assert float(heat[0, np.nonzero(row == 5)[0]].min()) > float(heat[0, np.nonzero(row == 4)[0]].max())


def test_swap_passes_all_three_gates_and_orders(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_INPLACE", raising=False)   # default ON
    tables, heat = _full_layer()
    d = _drv(tables)
    moves = _swap_moves(tables, heat)
    D._check_flip(d, moves)                                   # gate 1: build-time
    assert sc.stale_moves(tables, moves, flip=True) == []     # gate 2: take-time recheck
    assert D._aux_check_moves(d, moves) is None               # gate 3 (review B1): the aux take -- MUST accept, not "no free home now"
    _apply(moves, tables)
    row = tables.tier_of[0]
    # ordered: every tier4 (fast) expert now hotter than every tier5 (slow) expert
    assert float(heat[0, np.nonzero(row == 4)[0]].min()) > float(heat[0, np.nonzero(row == 5)[0]].max())
    assert d._spares(0, 4) == [] and d._spares(0, 5) == []    # still full: no free home used (no_spare=0)


def test_mutant_free_home_requirement_every_gate_refuses(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_INPLACE", "0")    # MUTANT: free-home Pflicht back
    tables, heat = _full_layer()
    d = _drv(tables)
    moves = _swap_moves(tables, heat)
    with pytest.raises(sc.FormhpControlError, match="would overwrite the live home"):
        D._check_flip(d, moves)
    assert sc.stale_moves(tables, moves, flip=True) != []
    assert D._aux_check_moves(d, moves) is not None           # "no free home now" (the defect)


def test_genuine_overwrite_still_refused(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_INPLACE", raising=False)
    tables, heat = _full_layer()
    d = _drv(tables)
    bad = [(0, 0, 4, 0, 5, 0)]                                # expert 0 -> tier5 slot0 held by expert 4, which does NOT move
    with pytest.raises(sc.FormhpControlError, match="would overwrite the live home"):
        D._check_flip(d, bad)
    assert D._aux_check_moves(d, bad) is not None


def test_cost_large_layer(monkeypatch):
    """Review: the cost at L=60, E=512 -- the gates stay linear-ish, no per-move full-table scan blowup."""
    import time
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_INPLACE", raising=False)
    L, E = 60, 512
    tier_of = np.zeros((L, E), np.int8)
    slot_of = np.zeros((L, E), np.int32)
    cpu_row = np.full((L, E), -1, np.int32)
    heat = np.zeros((L, E), np.float64)
    half = E // 2
    for l in range(L):
        for e in range(half):
            tier_of[l, e] = 4; slot_of[l, e] = e; heat[l, e] = 10.0 + e
        for e in range(half, E):
            tier_of[l, e] = 5; slot_of[l, e] = e - half; heat[l, e] = 100.0 + e
    tables = types.SimpleNamespace(tier_of=tier_of, slot_of=slot_of, cpu_row=cpu_row)
    d = _drv(tables)
    moves = []
    for l in range(L):
        for e in range(half):
            moves.append((l, e, 4, e, 5, e))
            moves.append((l, e + half, 5, e, 4, e))
    t0 = time.perf_counter()
    D._check_flip(d, moves)
    sc.stale_moves(tables, moves, flip=True)
    D._aux_check_moves(d, moves)
    dt = time.perf_counter() - t0
    assert dt < 5.0 * pace()                                           # 60*512 swaps through all three gates well under 5 s