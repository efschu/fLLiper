# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode LA12f (CPU only): FORMHP-PFCOMPACT on the RANK path. Boot LA12B5d (8d4d933939): the host compacted seat 3 (``FORMHP-PFCOMPACT on: seats [3] (ranks [4])``,
D-log Z.7935), the V100 x4 rank 4 ran the rank-path peer loop (``FormhpPeerRuntime._serve`` -> ``await_request``), which does not speak the compact form, and died on the header word
ROWS = 0x8080002a = COMPACT_BIT | 128 << 16 | 42 (``FormhpHeaderMismatch: header rows 2155872298 exceed the stride 2048 (seq 96, chunk 0)``); the host then lost rank 4 and the
other ranks ran into their deadlines 10 s later (consequences, not causes).

Pinned: the failing header is exactly a compact one; the peer without the form still refuses by name; the peer with it (``request_compact``) decodes it, the whole
``FormhpPeerRuntime`` window over a compact seat sums to the dense reference bit for bit (random routes, ZERO hit rows, EVERY row a hit), the seat policy of the peer is the host's,
the switch ``FLLIPER_FORMHP_PEER_COMPACT=0`` puts the refusal back. UNTESTED here: the V100 itself (a real window over BAR1 / the order of flag and header on that edge).
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import formhp_wp11_kit as kit
from flliper.srt import formhp_placement as fp
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_prefill_compact as pc
from flliper.srt.layers.moe.formhp_exchange import FormhpHeaderMismatch, plan_chunks
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_pfcompact_1106 import CODE, PEERS, X4, X16, _arenas, _geo, _route, _tier_map4, _world

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

T = 6  # two chunks of 3 rows: both partial slots (buffer depth 2) are free at once, so a peer serves its whole window before the host collects


def _round(*, compact: bool, peer_compact: bool, mode: str, round_no: int = 0, pull: bool = False, host_hook=None):
    """One prefill round over every layer through four real ``FormhpPeerRuntime`` s; returns (totals per layer, the x4 runtime, the host exchange)."""
    tmap = _tier_map4()
    geo = _geo(sub=3, max_dec=2)
    arenas = _arenas(tmap)
    _f, ex = _world(geo, pull=pull)
    if host_hook is not None:
        host_hook(ex[0])
    if compact:
        ex[0].set_compact_peers({X4: CODE[X4]}, lambda: tmap)
    ex[X4].request_compact = peer_compact
    rts = {r: fw.FormhpPeerRuntime(ex[r], tmap, fp.peer_tier(geo.seat_of(r)), fw.ReferenceTierExperts(arenas[fp.peer_tier(geo.seat_of(r))].apply), deadline_s=5.0)
           for r in PEERS}
    totals = {}
    for layer in range(kit.L):
        h = kit.make_h(round_no, layer, T)
        ids, wt = _route(layer, T, tmap, mode, 0)
        ids32 = ids.to(torch.int32)
        plan = plan_chunks(T, geo.prefill_sub_chunk_rows)
        assert plan.n_chunks == 2
        cls = tmap.classify(layer, ids)
        host = torch.zeros(T, kit.H)
        for t in (fp.TIER_HOST, fp.TIER_CPU):
            s, w_ = fw.tier_inputs(cls, t, wt)
            host += fw.reference_masked_partial(arenas[t].apply, layer, h, s, w_)
        total = host.clone()
        for k, (s0, c) in enumerate(plan):
            for peer in geo.seat_order:
                ex[0].place_request_chunk(peer, h[s0: s0 + c], ids32[s0: s0 + c], wt[s0: s0 + c], round_no, layer, k, plan.n_chunks, deadline_s=5.0)
        for r in reversed(PEERS):
            rts[r].serve_layer(layer)
        for k in range(plan.n_chunks):
            ex[0].collect_chunk(round_no, layer, k, plan, total, deadline_s=5.0)
        want = kit.dense_reference(kit.make_weights("exact"), layer, h, ids, wt, with_shared=False)
        assert torch.equal(total, want), f"layer {layer}: total differs from the dense reference"
        totals[layer] = total
    return totals, rts[X4], ex[0]


def test_the_failing_header_of_boot_la12b5d_is_a_compact_header():
    w = 2155872298
    assert w == 0x8080002A and pc.decode_rows(w) == (128, 42)   # COMPACT_BIT | 128 dense rows << 16 | 42 hit rows
    assert not 1 <= w <= 2048                                   # what the dense check (await_request) saw: "header rows 2155872298 exceed the stride 2048"


def test_a_peer_without_the_compact_form_still_refuses_by_name():
    tmap = _tier_map4()
    geo = _geo(sub=3, max_dec=2)
    _f, ex = _world(geo)
    ex[0].set_compact_peers({X4: CODE[X4]}, lambda: tmap)
    h = kit.make_h(0, 1, 3)
    ids, wt = _route(1, 3, tmap, "all", 0)
    ex[0].place_request_chunk(X4, h, ids.to(torch.int32), wt, 0, 1, 0, 2, deadline_s=5.0)
    assert ex[X4].request_compact is False                      # the default: the exchange is unchanged
    with pytest.raises(FormhpHeaderMismatch, match="exceed the stride"):
        ex[X4].await_request(0, 1, 0, deadline_s=5.0)


def test_await_request_decodes_a_compact_header_and_publishes_the_dense_rows():
    tmap = _tier_map4()
    geo = _geo(sub=3, max_dec=2)
    _f, ex = _world(geo)
    ex[0].set_compact_peers({X4: CODE[X4]}, lambda: tmap)
    ex[X4].request_compact = True
    h = kit.make_h(0, 1, 3)
    ids, wt = _route(1, 3, tmap, "random", 0)
    ex[0].place_request_chunk(X4, h, ids.to(torch.int32), wt, 0, 1, 0, 2, deadline_s=5.0)
    hr, ir, wr, n = ex[X4].await_request(0, 1, 0, deadline_s=5.0)
    hit = pc.rows_hit(tmap.tier_of[1], ids, CODE[X4])
    assert n == 2 and ex[X4].request_dense_rows == 3 and torch.equal(hr, h[hit]) and torch.equal(ir, ids.to(torch.int32)[hit])
    # a DENSE request (a decode window) to the same seat: the ordinary return, no dense-rows note
    h2 = kit.make_h(1, 2, 2)
    ids2, wt2 = kit.make_route(1, 2, 2)
    ex[0].send_request(h2, ids2.to(torch.int32), wt2, 1, 2, deadline_s=5.0)
    hr2, _ir2, _wr2, n2 = ex[X4].await_request(1, 2, 0, deadline_s=5.0)
    assert ex[X4].request_dense_rows is None and n2 == 1 and torch.equal(hr2, h2)


@pytest.mark.parametrize("mode", ["random", "none", "all"])
def test_a_rank_path_runtime_over_a_compact_seat_sums_to_the_dense_reference_bit_for_bit(mode):
    dense, _rt, _hx = _round(compact=False, peer_compact=False, mode=mode)
    comp, rt, hx = _round(compact=True, peer_compact=True, mode=mode)
    for layer in dense:
        assert torch.equal(dense[layer].view(torch.int32), comp[layer].view(torch.int32)), f"layer {layer} not byte-identical"
    st = hx.compact_stats.by_seat[_geo().seat_of(X4)]
    assert st[0] == kit.L * 2                                    # every chunk of every layer went compact
    if mode == "none":
        assert st[1] == 0                                        # ZERO hit rows: the empty partial path
    if mode == "all":
        assert st[1] == st[2]


def test_the_peer_decides_like_the_host_and_the_switch_puts_the_refusal_back():
    class Card:
        def __init__(self, prefill_rows="", link_gbs=0.0, prefill=True):
            self.prefill_rows, self.link_gbs, self.prefill = prefill_rows, link_gbs, prefill

    cards = [Card("full"), Card("full"), Card("", 12.0), Card("compact")]
    env = {}
    for seat, card in enumerate(cards):
        assert pc.peer_accepts_compact(seat, card, env) == (seat in pc.compact_seats(cards, env)) == (seat == 3)
    assert pc.peer_accepts_compact(3, cards[3], {"FLLIPER_FORMHP_PEER_COMPACT": "0"}) is False
    assert pc.peer_accepts_compact(3, cards[3], {"FLLIPER_FORMHP_PF_COMPACT": "off"}) is False
    assert pc.peer_accepts_compact(2, cards[2], {"FLLIPER_FORMHP_PF_COMPACT": "2,3"}) is True
    assert pc.peer_accepts_compact(3, Card("compact", prefill=False), env) is False   # a seat that takes no prefill rows is inert on the host too


def test_construct_sets_the_peer_side_for_a_non_host_role():
    import inspect

    from flliper.srt import formhp_construct as fc

    src = inspect.getsource(fc)
    i = src.index("peer_accepts_compact(_seat, _pcards[_seat])")
    assert 'if role != "host":' in src[i - 400: i] and "ex.request_compact = True" in src[i: i + 400]


# ======================================================================================================================
# the second wall of boot LA12B5d: the peer window's classify workspace had four lanes, a seat >= 2 reads lane 4 / 5
# ======================================================================================================================
def test_the_peer_window_workspace_has_the_lane_of_a_seat_above_two():
    from flliper.srt import formhp_peer_graph as pg

    tm4 = _tier_map4()                                                   # host + FOUR partners + cpu: tier codes 0 1 2 4 5 + 3
    assert pg.peer_ws_tiers(tm4, 1) == 4 and pg.peer_ws_tiers(tm4, 2) == 4   # the 3080 seats: four lanes, as before
    assert pg.peer_ws_tiers(tm4, 4) == 6 and pg.peer_ws_tiers(tm4, 5) == 6   # the V100 seats 2 / 3
    tm2 = kit.make_tier_map(3)
    assert pg.peer_ws_tiers(tm2, 1) == 4 and pg.peer_ws_tiers(tm2, 2) == 4


@pytest.mark.parametrize("my_tier", [4, 5])
def test_classify_with_that_workspace_is_the_tier_map_for_a_seat_above_two(my_tier):
    os.environ.setdefault("TRITON_INTERPRET", "1")
    from flliper.srt import formhp_peer_graph as pg
    from flliper.srt.layers.moe import formhp_classify_kernel as ck

    tm = _tier_map4()
    ws = ck.ClassifyWorkspace(4 * kit.K, kit.E, torch.device("cpu"), n_tiers=pg.peer_ws_tiers(tm, my_tier))
    ck.reset_lookup_stats(ws)
    for layer in range(kit.L):
        ids = torch.randint(0, kit.E, (4, kit.K), dtype=torch.int32)
        by = ck.classify_lookups(tm, layer, ids, ws)
        cls = tm.classify(layer, ids)
        s, _w = fw.tier_inputs(cls, my_tier, torch.ones(4, kit.K))
        assert torch.equal(by[my_tier], s), (layer, my_tier)           # the lane the peer graph reads: ``by_tier[rt.my_tier]``
    assert int(ws.err[0]) == 0


def test_the_peer_graph_builds_its_workspace_with_that_helper():
    import inspect

    from flliper.srt import formhp_peer_graph as pg

    src = inspect.getsource(pg)
    assert "n_tiers=peer_ws_tiers(tm, int(peer.my_tier))" in src
