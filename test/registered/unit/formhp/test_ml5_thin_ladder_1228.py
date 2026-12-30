# SPDX-License-Identifier: Apache-2.0
"""A model whose rounds are whole windows (Mistral Large 5: four rows an answer) records those widths alone, and what a prompt leaves over is run at the next of them. CPU only.

(1) the widths: what a round can have, and never more than one seat had, 422B; the same list for the host, the 3080s and the V100s; every other model as before;
(2) in the in-process world with simulated cards: a rest of 1 to 7 and 9 to 15 rows comes out exactly as without rows behind it, every card serves it recorded, nobody declines;
(3) the shared expert's part, given or as work beside the window, is made of the rows there are;
(4) such a pass is priced as the width it is run at."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_bs6_rows_1026 as b6
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_rows as fr
from flliper.srt.configs import mistral_large_5 as ML
from flliper.srt.layers.moe import formhp_v100_host as vh
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

world, sim, _graph, _round, tpg = b6.world, b6.sim, b6._graph, b6._round, b6.tpg
fabric_window_pointers = b6.fabric_window_pointers
FOUR = (1, 2, 3, 4, 8, 12, 16)


def _sa(seats, **kw):
    return types.SimpleNamespace(**{**dict(speculative_algorithm="NEXTN", speculative_num_draft_tokens=4, max_running_requests=seats, cuda_graph_bs_decode=None, model_path="/m"), **kw})


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.setattr(envs.FLLIPER_FORMHP_DOOR_MAX_ROWS, "get", lambda: 0)
    monkeypatch.setattr(envs.FLLIPER_FORMHP_PEER_GRAPH_ROWS, "get", lambda: "")
    monkeypatch.setattr(ML, "read_params", lambda path: {} if path == "/m" else None)
    monkeypatch.delenv(fr.THIN_ENV, raising=False)
    yield
    fr.note_rungs(())


@pytest.fixture(autouse=True)
def _patience(monkeypatch):
    monkeypatch.setattr(tpg.SimHostBackend, "DONE_NS", 60_000_000_000)


# ---- (1) the widths ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seats, want", [(1, (1, 2, 3, 4, 8)), (2, (1, 2, 3, 4, 8)), (4, FOUR), (8, (*FOUR, 20, 24, 28, 32))])
def test_the_widths_are_those_a_round_can_have(seats, want):
    sa = _sa(seats)
    kw = fc.exchange_kw_for(sa)
    rows = kw["max_decode_rows"]
    host = types.SimpleNamespace(geometry=types.SimpleNamespace(max_decode_rows=rows, peers=(1, 2, 3, 4)))
    assert want == fr.ladder_for_seats(sa) == fc.peer_graph_rows_for(sa, rows) == kw["decode_buckets"] == tuple(vh.ladder_for_launch(host, sa))
    assert len(FOUR) < 8, "four seats cost the cards less than one did"


def test_every_other_launch_keeps_every_count(monkeypatch):
    dense = tuple(range(1, 17))
    assert fr.ladder_for_seats(_sa(4, model_path="/other")) == dense
    assert fr.ladder_for_seats(_sa(16, speculative_algorithm=None)) == dense, "a round of one row an answer has any width"
    monkeypatch.setenv(fr.THIN_ENV, "0")
    assert fr.ladder_for_seats(_sa(4)) == dense
    monkeypatch.delenv(fr.THIN_ENV)
    monkeypatch.setattr(ML, "read_params", lambda path: 1 / 0)
    assert fr.ladder_for_seats(_sa(4)) == dense


def test_the_next_width():
    assert [fr.rung_for(n, frozenset(FOUR)) for n in (1, 4, 5, 7, 8, 9, 13, 16, 17, 64)] == [1, 4, 8, 8, 8, 12, 16, 16, 17, 64]
    assert fr.rung_for(5, None) == fr.rung_for(5, ()) == 5


# ---- (2) (3) the window --------------------------------------------------------------------------------------------------------------
def _thin(w):
    """The launch's widths, on the host's side of the exchange as at a start."""
    geo = w.host.exchange.geometry
    object.__setattr__(geo, "decode_buckets", FOUR), object.__setattr__(geo, "_decode_rungs", frozenset(FOUR))


def test_a_rest_of_a_prompt_is_run_recorded_and_comes_out_exactly(sim, world):
    """MUTANT (no rows behind it): every partner declines the count, and computes it in its slow loop."""
    w = world(max_decode_rows=16, door_rows=16, sub_chunk=64)
    _thin(w)
    grs = tpg.attach_peers(sim, w, rows=FOUR, triton=True)                      # (the partners' own kernel reads the rows without an expert; the tests' twin of it takes them for a fault)
    graph = _graph(w, backend=lambda rt, st: tpg.SimHostBackend(sim, rt.exchange, rt.cpu_tier, st))
    rests, run, seen = (5, 7, 9, 13, 3, 16), graph.window.run, []
    graph.window.run = lambda layer, h, ids, wt, *a: seen.append((int(h.shape[0]), int((ids >= 0).any(-1).sum()), bool((wt[(ids < 0).all(-1)] == 0).all()))) or run(layer, h, ids, wt, *a)
    for rnd, n in enumerate(rests):
        _round(w, graph, n, rnd)
    assert all(g.replays == len(rests) and g.declined == 0 for g in grs.values())
    assert seen[:: kit.L] == [(8, 5, True), (8, 7, True), (12, 9, True), (16, 13, True), (3, 3, True), (16, 16, True)], "a row behind them asks for no expert: nobody loads or counts one"
    assert graph.state.abort_word() == 0 and not w.world.errors and w.host.round_no == len(rests)
    graph.stats.snapshot_async()
    graph.drain(force=True)                                                     # (an id outside the table would be raised here)


def test_the_shared_part_is_made_of_the_rows_there_are(sim, world):
    w = world(max_decode_rows=16, door_rows=16, sub_chunk=64)
    _thin(w)
    tpg.attach_peers(sim, w, rows=FOUR, triton=True)
    graph = _graph(w, backend=lambda rt, st: tpg.SimHostBackend(sim, rt.exchange, rt.cpu_tier, st))
    seen = []
    for layer in range(kit.L):
        h = kit.make_h(0, layer, 5)
        ids, wt = kit.make_route(0, layer, 5)
        out = graph.moe_forward(layer, h, ids, wt, shared_fn=lambda h=h: seen.append(tuple(h.shape)) or kit.shared_out(w.W, h))
        assert out.shape == h.shape and torch.equal(out.float(), kit.dense_reference(w.W, layer, h, ids, wt).to(kit.DT).float())
    assert seen == [(5, h.shape[1])] * kit.L


# ---- (4) the price -------------------------------------------------------------------------------------------------------------------
def test_a_pass_is_priced_at_the_width_it_is_run_at():
    """MUTANT (the rows there are): a rest of five rows is let in with the memory of five, and takes that of eight."""
    from flliper.srt import formhp_chunk_fit as cf

    fit = object.__new__(cf.ChunkFit)
    asked = []
    fit.__dict__.update(sample=None, demand_mib_per_row=None, _need_key=None, _need_memo={}, _pf_ctx=None)
    real, cf._effective_raw = cf._effective_raw, lambda r, *a: asked.append(r) or r * (1 << 20)
    try:
        assert [fit._need_fn(None, live=False)(n) >> 20 for n in (5, 9)] == [5, 9]
        fr.note_rungs(FOUR)
        fit._need_key = None
        need = fit._need_fn(None, live=False)
        assert [need(n) >> 20 for n in (4, 5, 7, 8, 9, 13, 16, 17, 64)] == [4, 8, 8, 8, 12, 16, 16, 17, 64]
    finally:
        cf._effective_raw = real
