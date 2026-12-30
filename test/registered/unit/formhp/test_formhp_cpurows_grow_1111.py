# SPDX-License-Identifier: Apache-2.0
"""formhp-verein-1111 (cascade fix, int12b 32 seats 11.11.): the CPU tier is the last stage of the chain 5090 -> 3080 -> V100 -> CPU, and its capacity is host RAM (no limit).
Evidence
 with "free CPU rows 0 of 38 rows ... unaccounted rows 0 (structural CPU-row capacity)" -- 21 times, the seats' graph-rung room refused, 32 seats
could not run. The reserve rows were sized by the host experts of the BOOT's stage; the refill / the seats' hold deepen the demotion beyond them.

Pinned: a layer whose displaced hosts find no CPU row gets reserve rows (uncommitted, unfilled, not pinned, the layer's own geometry) ONCE per grow and the stage lands at the
level it needed (no layer floor, no refusal); the rows are bounded by the experts the layer has; the switch off keeps the old floor path; the plan cache of the layer is dropped.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import test_formhp_kv_elastic_1026 as kt  # noqa: E402
from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from test_formhp_lendrows_1102 import short_world  # noqa: E402


_REAL_APPENDER = ke.append_reserve_rows_layer


def _fake_appender(cpu, l, n):
    """The kv-elastic test world's CPU rows are plain namespaces (value ``v``); the real builder is pinned on real ExpertGGML rows below."""
    import types

    for _ in range(int(n)):
        cpu.setdefault(int(l), []).append(types.SimpleNamespace(v=-1.0, _reserve=True, _arena=None, _filled=False))
    return int(n)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_KV_CPU_ROWS_GROW", raising=False)
    monkeypatch.setattr(ke, "append_reserve_rows_layer", _fake_appender)
    fe.reset_for_tests()
    yield
    fe.reset_for_tests()


def test_a_short_layer_gets_cpu_rows_and_the_stage_lands_without_a_floor():
    w = short_world()
    n0 = len(w.store.cpu[0])
    assert n0 == 4
    ch = w.ex.grow(7000)
    assert w.ex.counters.get("cpu_rows_grown", 0) >= 2, w.ex.counters
    assert len(w.store.cpu[0]) > n0
    assert w.ex.arena.floors() == {} and not w.ex.counters.get("layer_floor") and not w.ex.counters.get("lend_rows_short")
    assert ch.k_to == 3, (ch.k_from, ch.k_to)                           # the level the stage needed: layer 0 gave all its victims away (no floor, no deeper level)
    kt._host_bytes_match(w)


def test_the_new_rows_are_reserve_rows_uncommitted_and_unpinned():
    w = short_world()
    w.ex.grow(7000)
    new = w.store.cpu[0][4:]
    assert new and all(getattr(r, "_reserve", False) and getattr(r, "_arena", 0) is None for r in new)


def test_the_rows_are_bounded_by_the_experts_of_the_layer():
    w = short_world()
    e_layer = int(w.mirror.tier_of.shape[1])
    have = len(w.store.cpu[0])
    assert w.ex.extend_cpu_rows(0, 10_000) == e_layer - have
    assert len(w.store.cpu[0]) == e_layer
    assert w.ex.extend_cpu_rows(0, 5) == 0                              # at the bound: nothing more


def test_the_switch_off_keeps_the_floor_path(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_CPU_ROWS_GROW", "0")
    w = short_world()
    ch = w.ex.grow(7000)
    assert (ch.k_from, ch.k_to) == (6, 1) and w.ex.arena.floors() == {0: 5} and not w.ex.counters.get("cpu_rows_grown")


def test_b_budget_short_keeps_the_old_path_and_grows_no_rows():
    """(A) The grow only when the ROWS bind (same guard as the layer floor, test_repro_formb51): a layer whose plan is short ONLY because the
    per-change conversion budget is short (free rows > budget) keeps the old path -- prestage + retry -- its rows exist, growing them changes nothing."""
    w = short_world()
    w.ex.max_convert = 0                                     # rows exist (layer 0: free 1), only the budget is missing: diag free 1 > budget 0
    calls: list = []
    real = ke.HostKvElastic.extend_cpu_rows

    def spy(l, miss):
        calls.append((int(l), int(miss)))
        return real(w.ex, l, miss)

    w.ex.extend_cpu_rows = spy
    n0 = len(w.store.cpu[0])
    with pytest.raises(ke.ElasticRefused, match="found no CPU row"):
        w.ex.grow(7000)
    assert not calls and w.ex.counters.get("cpu_rows_grown", 0) == 0 and len(w.store.cpu[0]) == n0
    assert w.ex.counters.get("lend_rows_short") == 1 and w.ex.arena.floors() == {}     # the old path ran: named refusal, prestage + retry


def test_c_growth_at_the_experts_bound_still_reaches_the_layer_floor():
    """(B) Growth ON (default): the layer already holds as many CPU rows as it has experts, so extend_cpu_rows adds nothing (bound reached) --
    the layer floor still takes over for the remaining miss. This is what test_formhp_lendrows_1102 could only reach by switching the growth off."""
    w = short_world()
    e_layer = int(w.mirror.tier_of.shape[1])
    n0 = len(w.store.cpu[0])                                                          # 4 rows at boot
    assert w.ex.extend_cpu_rows(0, 50) == e_layer - n0                                # rows at the bound: 4 -> 12 experts' worth
    grown = w.ex.counters.get("cpu_rows_grown", 0)
    w.ex._copy_busy_rows = lambda: {0: frozenset({3, 4, 5, 6, 7, 8})}                  # a running room RAM copy still writes those rows: fewer free rows than the deeper level asks
    ch = w.ex.grow(7200)
    assert w.ex.counters.get("layer_floor", 0) >= 1 and "layer floor" in ch.note, ch.note
    assert w.ex.counters.get("cpu_rows_grown", 0) == grown                              # the bound held: the grow added no rows
    assert len(w.store.cpu[0]) == e_layer and w.ex.arena.floors() == {0: 3} and ch.k_to == 2
    kt._host_bytes_match(w)


def test_the_real_builder_makes_uncommitted_unfilled_rows_with_the_layers_own_geometry_and_registers_at_the_write():
    import types

    import torch

    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML

    cpu = {0: [ExpertGGML(torch.full((4, 1, 36), e, dtype=torch.uint8), torch.full((2, 1, 36), e, dtype=torch.uint8), 1.0, 1.0, 2.0) for e in (9, 10, 11)]}
    assert _REAL_APPENDER(cpu, 0, 5) == 5 and len(cpu[0]) == 8
    new = cpu[0][3:]
    assert all(e._reserve and e._arena is None and e._placed and not e._filled and not ke.door_visible(e) for e in new)
    assert tuple(new[0].gu.shape) == (4, 1, 36) and len({e.gu.data_ptr() for e in new}) == 5
    assert _REAL_APPENDER(cpu, 0, 0) == 0 and _REAL_APPENDER({}, 0, 3) == 0
    reg = []
    store = sc.HostSwapStore(types.SimpleNamespace(blocks={}), cpu, door_register=lambda l, a, e: reg.append((l, a, e)))
    staged = ExpertGGML(torch.full((4, 1, 36), 7, dtype=torch.uint8), torch.full((2, 1, 36), 7, dtype=torch.uint8), 3.0, 3.0, 4.0)
    store.write(ke.TIER_CPU, 0, 6, staged)                                   # a row beyond the boot's count is registered with the door by its write
    assert ke.door_visible(cpu[0][6]) and reg == [(0, 6, cpu[0][6])]


def test_the_real_builder_sizes_an_empty_cpu_tier_from_the_formats_cpu_row_shapes(monkeypatch):
    """(C) The V100 standby form's EMPTY CPU tier (FORMHP-CPU-PLACE experts=0): the real builder appends rows anyway when the boot
    format knows its per-layer row geometry (``ops.cpu_row_shapes``, the same source ``append_reserve_rows`` uses); without a row AND
    without that hook there is no geometry -> 0."""
    import types

    fmt = types.SimpleNamespace(ops=types.SimpleNamespace(cpu_row_shapes=lambda layer: ((4, 1, 36), (2, 1, 36))))
    monkeypatch.setattr(ke, "_ef_cur", lambda: fmt)
    cpu: dict = {}
    assert _REAL_APPENDER(cpu, 3, 2) == 2 and len(cpu[3]) == 2
    new = cpu[3]
    assert tuple(new[0].gu.shape) == (4, 1, 36) and tuple(new[0].down.shape) == (2, 1, 36)
    assert all(e._reserve and e._arena is None and e._placed and not e._filled and not ke.door_visible(e) for e in new)
    monkeypatch.setattr(ke, "_ef_cur", lambda: types.SimpleNamespace(ops=types.SimpleNamespace()))
    assert _REAL_APPENDER({}, 0, 3) == 0                                    # no row, no format shapes: no geometry, nothing appended
