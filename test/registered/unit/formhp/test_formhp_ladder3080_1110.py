# SPDX-License-Identifier: Apache-2.0
"""formhp-ladder3080-1110: the 3080 peers capture the SAME decode ladder as the V100 seats -- ``formhp_rows.decode_ladder`` -- not a list of their own.

Before: ``formhp_construct.peer_graph_rows_for`` = ``decode_buckets`` (bs x 8) + 1..8 = 1..8,16,24,..,64 (15 graphs at 8 seats) while the V100 got 1..64 in the same boot; a
decode / short-extend window of 9..63 rows that is no multiple of 8 had no 3080 graph and ran the Python loop (7xb4: soft_declines rows 1639, ~41 not prefill).

(1) the 3080 rungs == the V100's buckets (``formhp_v100_host.ladder_for_launch``) for 6, 8 and 16 seats (and 32), one source;
(2) no row count 1..min(rows, 64) without a rung, every host window bs x block is a rung, the top is the exchange's rows, nothing above it; mutant: the old list is red;
(3) the construction has no second source (AST: ``decode_ladder`` in, the old ``decode_buckets`` formula out); the env pin of the rows still wins;
(4) end to end on the in-process world (host + two simulated 3080 device windows): a 13-row window replays on the graph (the old rungs declined it);
(5) the instruments: FORMHP-PEER-LADDER ON names the ladder; FORMHP-PEERGRAPH-POOL is the measured cost of the graphs (driver free memory), None when nothing was measured.
"""
from __future__ import annotations

import ast
import inspect
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

import test_formhp_bs6_rows_1026 as b6
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_peer_graph as pg
from flliper.srt import formhp_rows as fr
from flliper.srt.layers.moe import formhp_v100_host as vh
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

# the end to end test borrows the fixtures of the 6-seat rows test (the in-process world, the simulated kernels)
world, sim, _graph, _round, tpg = b6.world, b6.sim, b6._graph, b6._round, b6.tpg
fabric_window_pointers = b6.fabric_window_pointers   # autouse fixture of the peer graph tests

SEATS = (6, 8, 16, 32)
TPB = 8


def _sa(seats, profile="ladder"):
    bs = list(fr.seat_ladder(seats)) if profile == "ladder" else None
    return types.SimpleNamespace(speculative_algorithm="DFLASH", speculative_num_draft_tokens=TPB, max_running_requests=seats, cuda_graph_bs_decode=bs)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.setattr(envs.FLLIPER_FORMHP_DOOR_MAX_ROWS, "get", lambda: 0)
    monkeypatch.setattr(envs.FLLIPER_FORMHP_PEER_GRAPH_ROWS, "get", lambda: "")


def _rows(sa):
    return int(fc.exchange_kw_for(sa)["max_decode_rows"])


def _old_list(sa, rows):
    """the MUTANT: the 3080 list before this change (the host's windows united with 1..8)"""
    return tuple(sorted(set(fr.decode_buckets(sa, rows)) | set(range(1, min(8, int(rows)) + 1))))


def _problems(rungs, sa):
    """what is wrong with a 3080 rung list of this launch (empty = fine)"""
    rows, bad = _rows(sa), []
    tpb, rungs = fr.tokens_per_bs(sa), sorted(rungs)
    dense = set(range(1, min(rows, fr.V100_DENSE_ROWS) + 1))
    windows = {b * tpb for b in fr._capture_bs(sa) if 0 < b * tpb <= rows}
    if dense - set(rungs):
        bad.append(f"counts without a graph: {sorted(dense - set(rungs))}")
    if windows - set(rungs):
        bad.append(f"host windows without a graph: {sorted(windows - set(rungs))}")
    if not rungs or rungs[-1] != rows:
        bad.append(f"top {rungs[-1:] } != rows {rows}")
    if [r for r in rungs if not 1 <= r <= rows]:
        bad.append("a rung outside 1..rows")
    return bad


# ---------------------------------------------------------------------------------------------------------------------------------- (1) one source
@pytest.mark.parametrize("seats", SEATS)
def test_1_the_3080_rungs_are_the_v100_buckets(seats):
    sa = _sa(seats)
    rows = _rows(sa)
    got = fc.peer_graph_rows_for(sa, rows)
    v100 = vh.ladder_for_launch(types.SimpleNamespace(geometry=types.SimpleNamespace(max_decode_rows=rows, peers=(1, 2, 3, 4))), sa)
    assert list(got) == list(v100) == list(fr.decode_ladder(seats, TPB, rows=rows, bs_sizes=fr._capture_bs(sa)))


def test_1b_the_known_ladders():
    def rungs(seats):
        sa = _sa(seats)
        return fc.peer_graph_rows_for(sa, _rows(sa))

    assert rungs(6) == tuple(range(1, 49))
    assert rungs(8) == tuple(range(1, 65))
    assert rungs(16) == tuple(range(1, 65)) + (80, 96, 128)
    assert rungs(32)[-1] == 256 and len(rungs(32)) == 71


@pytest.mark.parametrize("profile", ("ladder", "stock"))
def test_1c_the_launchs_own_capture_list_decides_the_windows_above_64(profile):
    sa = _sa(16, profile)
    got = fc.peer_graph_rows_for(sa, _rows(sa))
    assert got[-1] == 128 and all(b * TPB in got for b in fr._capture_bs(sa) if b * TPB <= 128)


# ---------------------------------------------------------------------------------------------------------------------------------- (2) no count without a graph
@pytest.mark.parametrize("seats", SEATS)
def test_2_no_row_count_without_a_graph(seats):
    sa = _sa(seats)
    assert _problems(fc.peer_graph_rows_for(sa, _rows(sa)), sa) == []


@pytest.mark.parametrize("seats", (6, 8, 16))
def test_2b_mutant_the_old_list_is_red(seats):
    sa = _sa(seats)
    old = _old_list(sa, _rows(sa))
    bad = _problems(old, sa)
    assert bad and "counts without a graph" in bad[0], bad
    assert 9 in set(range(1, 65)) - set(old)   # the window the 3080 ran eager: 9 rows has no old rung
    assert _problems(fc.peer_graph_rows_for(sa, _rows(sa)), sa) == []


def test_2c_a_launch_with_one_seat_and_a_pinned_slot():
    sa = types.SimpleNamespace(speculative_algorithm=None, max_running_requests=1, cuda_graph_bs_decode=[1])
    assert fc.peer_graph_rows_for(sa, 8) == tuple(range(1, 9))
    assert fc.peer_graph_rows_for(sa, 300)[-1] == 256   # never above the one row cap


# ---------------------------------------------------------------------------------------------------------------------------------- (3) no second source
def test_3_the_construction_has_one_source_and_the_env_pin_wins(monkeypatch):
    fn = ast.parse(inspect.getsource(fc.peer_graph_rows_for))
    calls = {n.func.attr for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    # formhp-sitze16-1110: the argument list of decode_ladder is formed ONCE, in formhp_rows.ladder_for_seats; the construction (and the V100 host) call only that
    assert "ladder_for_seats" in calls and "decode_ladder" not in calls and "decode_buckets" not in calls
    # formhp-ladder3080b-1110 (B2): and the one function really is decode_ladder's caller -- V100 host and 3080 construction share the chain ladder_for_seats -> decode_ladder
    assert "decode_ladder(" in inspect.getsource(fr.ladder_for_seats)
    assert "_fr.ladder_for_seats(" in inspect.getsource(vh.ladder_for_launch) and "_fr.decode_ladder(" not in inspect.getsource(vh.ladder_for_launch)
    from flliper.srt.environ import envs

    monkeypatch.setattr(envs.FLLIPER_FORMHP_PEER_GRAPH_ROWS, "get", lambda: "8,48")
    assert fc.peer_graph_rows_for(_sa(6), 48) == (8, 48)


# ---------------------------------------------------------------------------------------------------------------------------------- (4) end to end
def test_4_a_13_row_window_replays_on_the_3080_graph(sim, world):
    sa = _sa(6)
    w = world(max_decode_rows=48, door_rows=48, sub_chunk=64)
    rungs = fc.peer_graph_rows_for(sa, 48)
    grs = tpg.attach_peers(sim, w, rows=rungs)
    graph = _graph(w, backend=lambda rt, st: tpg.SimHostBackend(sim, rt.exchange, rt.cpu_tier, st))
    rnd = 0
    for T in (48, 13, 9):   # 13 and 9: no old rung (1..8, 16, 24, ..): the peers' eager loop served them
        _round(w, graph, T, rnd)
        rnd += 1
    assert all(g.replays == 3 and g.declined == 0 for g in grs.values())
    assert graph.state.abort_word() == 0 and not w.world.errors


# ---------------------------------------------------------------------------------------------------------------------------------- (5) instruments
def test_5_the_on_line_names_the_ladder():
    sa = _sa(16)
    rungs = fc.peer_graph_rows_for(sa, 128)
    line = fc.peer_ladder_line(sa, 128, rungs, 1, "peer")
    assert line.startswith("FORMHP-PEER-LADDER ON rank=1 role=peer seats=16 tokens_per_bs=8 rows=128 rungs=67 dense=1..64 above_dense=[80, 96, 128] top=128")


def test_5b_the_pool_line_is_measured_or_absent():
    mib = 1 << 20
    line = pg.graph_pool_line(1, 0, 15, 5000 * mib, 4850 * mib, 4900 * mib, {48: 3 * mib, 56: 2 * mib, 64: 5 * mib})
    assert "15 round graphs cost 100.0 MiB" in line and "untrimmed 150.0 MiB" in line and "64: 5.00 MiB" in line and line.startswith("FORMHP-PEERGRAPH-POOL rank 1 seat 0")
    assert pg.graph_pool_line(1, 0, 15, None, None, None) is None and pg.graph_pool_line(1, 0, 15, 1, 1, None) is None
    assert pg._device_free_bytes("cpu") is None
