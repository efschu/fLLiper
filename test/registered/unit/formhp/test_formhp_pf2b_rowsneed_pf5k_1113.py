# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5k-1113 (PF5k): a PF2b place swap that cannot get enough MAPPED 5090 rows is refused by name BEFORE its plan.

Boot PF5J (d1cf2f9f09, boot_weg2_..._1d..._235933.D.log, READY): forced #1/#2 planned early, then
  "SWAPBUILD HOSTROWS mapped: 27 host row(s) kept, 9669 free in the map but UNMAPPED (lent to the chunk room) left out of the plan"
  "FORMHP-PF2B-RUN episode=1 refused: place swap refused: XferRefused: card 1: no layer can free 83886080 contiguous bytes for 'model.layers.0.linear_attn/in_proj_qkvz.weight' within the 5090's free rows (rows per layer: {2:1,3:1,...})"
and the 96k probe: "the room lent in this pass widens it: 2624 -> 14976 rows (remaining 89753)", then "HOSTROWS mapped: 24 kept, 9861 UNMAPPED", episode=4 refused the same way.
The need is ~1430 rows (PF5F: dense_mib=3776.5, expert_moves=1429, host_rows=1478): the dense tensors of a stage card are written into slots that moved-out experts free (one freed slot = one expert's bytes in every field),
the moved experts go to host rows of THEIR layer; the chunk room holds the rest of the 5090's rows (unmapped by torch_memory_saver). The conflict is a capacity conflict -- the refusal now comes with its numbers, before plan_xfer.
  R1  rows_need_lower_bound = ceil(dense bytes / expert bytes) minus the card's already free slots; equals plan_xfer's own expert_moves on a full arena (the bound is tight)
  R2  build() refuses with the numbers when the bound exceeds the mapped free rows, BEFORE plan_xfer; the switch off leaves the plan to refuse later
MUTANTS: the bound ignoring the free slots, the check removed."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_swapbuild as SB  # noqa: E402
from flliper.srt import formhp_pf2b_xfer as X  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

SRC = pathlib.Path(SB.__file__)
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]
MB = 1 << 20


def _mutant(old: str, new: str, tag: str):
    src = SRC.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_pf5k_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(SRC)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(SRC), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(SB.ROWSNEED_ENV, raising=False)


def _arena(slots=8, experts=8, layers=(0, 1), per=(2 * MB, 1 * MB, 256 * 1024, 64 * 1024)):
    """One 3080 arena: ``layers`` layers of ``slots`` slots, ``experts`` of them held; fields w13 / w2 / s13 / s2 of ``per`` bytes per expert."""
    names = ("w13", "w2", "s13", "s2")
    fields, off = {}, 0
    for l in layers:
        fs = {}
        for f, p in zip(names, per):
            fs[f] = X.Field(off, p, slots)
            off += p * slots
        fields[l] = fs
    slot_of = {(l, e): e for l in layers for e in range(experts)}
    return X.CardArena(card=1, tier=2, fields=fields, slot_of=slot_of)


def scenario_bound(mod=SB):
    ar = _arena()
    exp_b = sum((2 * MB, 1 * MB, 256 * 1024, 64 * 1024))
    need = {1: [("a/w", 5 * MB), ("b/w", 3 * MB)]}
    rows, dense, eb = mod.rows_need_lower_bound([ar], need)
    assert eb == exp_b and dense == 8 * MB and rows == -(-8 * MB // exp_b), (rows, dense, eb)
    # the same arena with 3 free slots per layer (6 in all): they take dense bytes without moving an expert
    ar2 = _arena(experts=5)
    rows2, _d, _e = mod.rows_need_lower_bound([ar2], need)
    assert rows2 == max(0, rows - 6), (rows2, rows)
    # tight against plan_xfer on the full arena: the planner moves at least the bound
    free = {0: list(range(100, 140)), 1: list(range(100, 140))}
    plan = X.plan_xfer([ar], np.zeros((2, 8)), need, free)
    assert len(plan.to_host) >= rows and len(plan.to_host) <= rows + 2 * len(need[1]), (len(plan.to_host), rows)


def test_r1_the_bound_is_dense_over_expert_bytes_minus_free_slots_and_tight():
    scenario_bound()


def test_mutant_r1_the_bound_ignoring_free_slots_is_caught():
    mut = _mutant("        out_rows += max(0, -(-nb // per_exp) - free_slots)", "        out_rows += max(0, -(-nb // per_exp))", "r1")
    with pytest.raises(CAUGHT):
        scenario_bound(mut)


def test_r2_build_checks_before_the_plan():
    src = SRC.read_text()
    i = src.index("    need, srcs = dense_need(model, by_card)")
    assert src.index("check_rows_need(arenas, need, free, int(n_unmapped) + int(n_unbounded), can_stream=", i) < src.index("xplan = X.plan_xfer(arenas, heat, need, free, host_tier=host_tier, cpu_rows_base=", i)   # pf5l3h: the overhang is streamed


def scenario_refusal(mod=SB):
    ar = _arena()
    need = {1: [("a/w", 80 * MB)]}
    free = {0: list(range(5)), 1: [0]}
    with pytest.raises(X.XferRefused) as ei:
        mod.check_rows_need([ar], need, free, n_unmapped=9669)
    m = str(ei.value)
    assert "need at least" in m and "6 MAPPED free row(s)" in m and "9669 more are free in the map but UNMAPPED" in m, m
    mod.check_rows_need([ar], need, {0: list(range(100)), 1: list(range(100))}, 0)      # enough rows: no refusal


def test_r2_a_need_over_the_mapped_rows_is_refused_with_the_numbers_enough_rows_pass():
    scenario_refusal()


def test_mutant_r2_the_check_removed_is_caught():
    mut = _mutant("    if lb_rows > have:", "    if False:", "r2")
    with pytest.raises(CAUGHT + (pytest.fail.Exception,)):
        scenario_refusal(mut)


def test_r2_the_switch_off_leaves_it_to_the_plan(monkeypatch):
    monkeypatch.setenv(SB.ROWSNEED_ENV, "0")
    SB.check_rows_need([_arena()], {1: [("a/w", 80 * MB)]}, {0: [0]}, 0)


# ---------------------------------------------------------------------------------------------------------------------------------------------- PF5l: the state line
def test_l1_the_state_line_names_rows_need_and_the_household(caplog):
    import logging

    from flliper.srt import formhp_vram_haus as vh

    vh.reset_for_tests()
    h = vh.Haushalt(0, 32607, plan_line_mib=1024.0, hard_floor_mib=400.0)
    h.measure(free_mib=7866.0, owners={vh.ROOM: 8228.0, vh.EXPERTS: 4856.0}, slot_mib=125.0, room_ceiling_mib=12279.0)
    line = SB.rows_state_line({0: [1, 2], 1: [], 2: [3]}, 9669, 1430, int(2.64 * MB), h)
    assert "mapped_free_rows=3" in line and "per_layer[min/med/max]=0/1/2" in line and "unmapped_free_in_map=9669" in line and "need_rows>=1430" in line, line
    assert "room=8228 MiB" in line and "experts=4856 MiB" in line and "free=7866 MiB" in line and "slot=125.0 MiB" in line and "room_ceiling=12279 MiB" in line, line
    assert "household=-" in SB.rows_state_line({}, 0, 0, 1, None)
    vh.reset_for_tests()


def test_l1_check_rows_need_logs_the_state_before_it_decides():
    src = SRC.read_text()
    i = src.index("def check_rows_need(")
    seg = src[i:src.index("def dense_need(", i)]
    assert seg.index("rows_state_line(") < seg.index("if lb_rows > have:")


# ---------------------------------------------------------------------------------------------------------------------------------------------- PF5l2: the geometry line
def test_l2_the_geometry_finds_the_lattice_level_per_layer():
    import torch

    from flliper.srt.layers.moe import formhp_swap_direct as SD

    class Blk:
        def __init__(self, rows):
            for f, _p in SD._field_params():
                setattr(self, f, torch.zeros(rows, 16, dtype=torch.uint8))

    b0, b1 = Blk(40), Blk(40)
    f0 = SD._fields()[0]
    t0, t1 = getattr(b0, f0), getattr(b1, f0)
    lim = {int(t0[0].data_ptr()): 25, int(t1[0].data_ptr()): 30}      # layer 0: rows 0..24 known, layer 1: rows 0..29

    def probe(addr):
        for t, k in ((t0, 25), (t1, 30)):
            base = int(t[0].data_ptr())
            if base <= addr < base + 40 * 16:
                return (addr - base) // 16 < k
        return True

    g = SB.rows_geometry({0: b0, 1: b1}, {0: 20, 1: 22}, lambda l: 40, probe=probe)
    assert g["rows"] == {0: 40, 1: 40} and g["level"] == {0: 25, 1: 30} and g["used"] == {0: 20, 1: 22}, g
    line = SB.geometry_line(g)
    assert "tensor_rows=40/40/40" in line and "occupied_by_experts=20/22/22" in line and "mapped_level_k=25/30/30" in line, line
    assert "unavailable" in SB.geometry_line({})


def test_l2_build_logs_the_geometry_before_the_filter():
    src = SRC.read_text()
    i = src.index("    free = host_free_rows(live_map, host_tier, rows_of, range(L), cap=cap)")
    assert src.index("geometry_line(rows_geometry(", i) < src.index("filter_mapped_rows(free,", i)
