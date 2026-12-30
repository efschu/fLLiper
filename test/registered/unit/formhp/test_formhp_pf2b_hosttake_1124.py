# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-hosttake-1124 (128): the 5090 TAKES in the exchange of a layer-bound episode.

Plan 0a item 5 ("TAUSCH statt Ueberschreiben ... danach liegt auf jeder Stufenkarte, was von ihren Schichten draufpasst").
Pinned here: what is taken and
where it goes (few tier calls), the placement reads it card -> card after the 5090's own writes and before the ring fill, the 5090 computes it
from its pool rows and does not stream it, a row a room lend took leaves the pool, and the end gives every expert back card -> card -- both ways --
before the ring restores the rest; a row of the 5090 that stays foreign is an error by name.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_lbhost_1121 as LH  # noqa: E402
import test_formhp_pf2b_lbswap_1121 as SW  # noqa: E402
from flliper.srt import formhp_pf2b_lbpool as LB  # noqa: E402
from flliper.srt import formhp_pf2b_lbswap as LS  # noqa: E402
from flliper.srt.formhp_placement import TIER_HOST  # noqa: E402
from flliper.srt.formhp_worker_forward import reference_masked_partial  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv(LS.WORK_MIB_ENV, "0")
    monkeypatch.setenv(LB.HOST_TAKE_MIN_ENV, "1")
    monkeypatch.delenv(LS.HOST_TAKE_ENV, raising=False)
    del LS.OUT[:]
    del LS.RETURNING[:]
    yield
    del LS.OUT[:]
    del LS.RETURNING[:]


def _card(card, p2p, ring, back):
    return LB.CardPool(card=card, tier=card, stage_layers=(), pool_layers=(), lent={}, pool=[], p2p=list(p2p), ring=list(ring), back=list(back))


def _two_cards():
    """Two stage cards (layers 30.. and 40..), the 5090's layers 0..3. Card 1 got 5 experts of layer 30 and 3 of layer 31 from the 5090; card 2 got 4
    of layer 40. On offer: card 1's ring-filled rows of layers 0 (4 rows) and 1 (2 rows), card 2's of layer 0 (3 rows) and 2 (6 rows)."""
    c1 = _card(1,
               p2p=[(30, e, 100 + e, 0, 50 + e) for e in range(5)] + [(31, e, 200 + e, 1, 60 + e) for e in range(3)],
               ring=[(30, 400 + i, 0, 10 + i) for i in range(4)] + [(31, 410 + i, 1, 20 + i) for i in range(2)],
               back=[(0, 70 + i, 0, 10 + i) for i in range(4)] + [(1, 80 + i, 1, 20 + i) for i in range(2)]
               + [(0, 90 + e, 0, 50 + e) for e in range(5)] + [(1, 95 + e, 1, 60 + e) for e in range(3)])
    c2 = _card(2,
               p2p=[(40, e, 300 + e, 3, 70 + e) for e in range(4)],
               ring=[(40, 420 + i, 0, 30 + i) for i in range(3)] + [(41, 430 + i, 2, 40 + i) for i in range(6)],
               back=[(0, 170 + i, 0, 30 + i) for i in range(3)] + [(2, 180 + i, 2, 40 + i) for i in range(6)])
    return [c1, c2]


def test_the_plan_gives_every_free_row_of_the_5090_one_expert_of_its_own_layers_in_few_pairs():
    takes = LB.plan_host_take(_two_cards(), [0, 1, 2, 3], min_group=1)
    assert len(takes) == 12, "12 rows of the 5090 came free card -> card (5 + 3 + 4), 15 experts are on offer"
    assert len({(t.pool_layer, t.pool_row) for t in takes}) == 12 and len({(t.card, t.layer, t.row) for t in takes}) == 12, "a row named twice"
    assert all(t.layer in (0, 1, 2, 3) and t.pool_layer in (30, 31, 40) for t in takes)
    # the offered row's own expert (``back``) is what is taken, from the card that holds it
    offered = {(1, 0, 10 + i): 70 + i for i in range(4)} | {(1, 1, 20 + i): 80 + i for i in range(2)} | {(2, 0, 30 + i): 170 + i for i in range(3)} \
        | {(2, 2, 40 + i): 180 + i for i in range(6)}
    assert all(offered[(t.card, t.layer, t.row)] == t.expert for t in takes)
    # the row's own expert and where the 5090 wrote it (the way back)
    home = {(30, 100 + e): (e, 1, 0, 50 + e) for e in range(5)} | {(31, 200 + e): (e, 1, 1, 60 + e) for e in range(3)} \
        | {(40, 300 + e): (e, 2, 3, 70 + e) for e in range(4)}
    assert all(home[(t.pool_layer, t.pool_row)] == (t.own_expert, t.home_card, t.home_layer, t.home_row) for t in takes)
    # few tier calls: the 5 free rows of pool layer 30 take 5 experts of ONE layer (layer 0 has 7 on offer), never 5 pairs
    pairs = {(t.layer, t.pool_layer) for t in takes}
    assert len(pairs) <= 5 and {t.layer for t in takes if t.pool_layer == 30} == {0}
    assert takes == LB.plan_host_take(_two_cards(), [0, 1, 2, 3], min_group=1), "the plan is deterministic"


def test_rows_the_5090_did_not_write_are_not_free_and_small_groups_are_left_out():
    cards = _two_cards()
    written = {1: cards[0].p2p[:5], 2: []}                       # card 1's job for layer 31 and card 2's were not taken by the lanes
    takes = LB.plan_host_take(cards, [0, 1, 2, 3], written=written, min_group=1)
    assert {(t.pool_layer) for t in takes} == {30} and len(takes) == 5
    # a group below the minimum is one more tier call for a handful of experts: left out
    assert [t.pool_layer for t in LB.plan_host_take(cards, [0, 1, 2, 3], min_group=5)].count(31) == 0
    assert len(LB.plan_host_take(cards, [0, 1, 2, 3], min_group=6)) == 0
    # an offered row of a layer the 5090 does not compute is no offer
    assert all(t.layer != 2 for t in LB.plan_host_take(cards, [0, 1, 3], min_group=1))


# -- the 5090's MoE with a pool -----------------------------------------------------------------------------------------------------------------
def _pool_rig(monkeypatch, takes_of):
    """The 5090 holds experts 0..4 of layer 0, nothing of layer 1, every expert of layer 2 (test_formhp_pf2b_lbhost_1121.HOST). ``takes_of`` =
    [(layer, expert, pool layer, pool row, own expert)]: the pool row is a row of the 5090's block of ``pool layer`` that the tables name for
    ``own expert`` and that now carries (layer, expert)."""
    r = LH._rig(monkeypatch, LH.HOST, wave=4, cache=64)
    content = {}
    for l in range(LH.L):
        for s, e in enumerate(LH.HOST[l]):
            content[(l, s)] = (l, e)
    takes = []
    for l, e, pl, row, own in takes_of:
        assert content[(pl, row)] == (pl, own)
        content[(pl, row)] = (l, e)
        takes.append(LB.HostTake(layer=l, expert=e, card=1, row=e, pool_layer=pl, pool_row=row, own_expert=own, home_card=1, home_layer=0, home_row=row))
    calls = {"host": []}

    def host_experts(layer, h, slots, weights):
        calls["host"].append(int(layer))
        return reference_masked_partial(lambda ll, s, x: x * LH._scale(*content[(ll, int(s))]), layer, h, slots, weights)

    r.rt.host_experts = host_experts
    pool = LS.HostPool(takes, LH.E, TIER_HOST, r.rt.tier_map.host_tables)
    return r, pool, calls


def test_the_5090_computes_what_it_took_from_its_pool_rows_and_does_not_stream_it(monkeypatch):
    # layer 1 (the 5090 holds none of it): experts 3, 5, 7 lie in rows 0, 1, 2 of its block of layer 2 (the rows of layer 2's experts 0, 1, 2)
    r, pool, calls = _pool_rig(monkeypatch, [(1, 3, 2, 0, 0), (1, 5, 2, 1, 1), (1, 7, 2, 2, 2)])
    own, rest = LS.host_parts(r.rt, r.fw, TIER_HOST, lambda: pool)(1, r.h, r.ids, r.w)
    assert torch.allclose(own + rest + r.sh, LH._full(r, 1), atol=1e-3), "resident + pool + stream is the layer's full MoE"
    routed = {int(e) for e in r.ids.reshape(-1).tolist()}
    assert sorted({e for _l, e in r.st.taken}) == sorted(routed - {3, 5, 7}), "what lies in a pool row is not streamed"
    assert calls["host"] == [1, 2] and pool.stats == {"calls": 1, "tier_calls": 1}, "ONE more tier call: the pool's block of layer 2"
    n_own, streamed, foreign = LS.host_census(r.rt, TIER_HOST, lambda: pool)(1)
    assert n_own == 3 and sorted(streamed) == sorted(set(range(LH.E)) - {3, 5, 7}) and foreign == []
    # without a pool: as before
    r2 = LH._rig(monkeypatch, LH.HOST, wave=4, cache=64)
    assert LS.host_census(r2.rt, TIER_HOST)(1)[0] == 0 and LS.host_census(r2.rt, TIER_HOST, lambda: None)(1)[0] == 0


def test_a_pool_row_a_room_lend_took_sends_its_layer_back_to_the_stream(monkeypatch):
    r, pool, calls = _pool_rig(monkeypatch, [(1, 3, 2, 0, 0), (1, 5, 2, 1, 1)])
    assert pool.live(1) and pool.has(1)[[3, 5]].all()
    # the tables stop naming row 1 of layer 2 for its own expert 1 (a room lend discarded it: the row's bytes are a pass's now)
    tier, slot = r.rt.tier_map.host_tables()[:2]
    tier[2, 1] = 3
    assert not pool.live(1) and not pool.has(1).any() and pool.dropped == {1: 2}
    own, rest = LS.host_parts(r.rt, r.fw, TIER_HOST, lambda: pool)(1, r.h, r.ids, r.w)
    assert torch.allclose(own + rest + r.sh, LH._full(r, 1), atol=1e-3), "the layer is streamed whole again: no row of the pool is read"
    assert 2 not in calls["host"] and pool.stats["tier_calls"] == 0
    assert LS.host_census(r.rt, TIER_HOST, lambda: pool)(1)[0] == 0


# -- the placement and the way back (the real lane board and loader of test_formhp_pf2b_lbswap_1121) ----------------------------------------------
def _swap_rig(monkeypatch, *, read_ok=lambda phase: True):
    g = SW._rig(monkeypatch)
    reads, state = [], {"phase": "place"}

    def read_cross(seat, job, items, hb):
        if not read_ok(state["phase"]):
            return None
        for sl, e, s, dl, dr in items:
            hb[dl].w[dr].copy_(g.r.blocks[sl].w[s])
            reads.append((state["phase"], sl, e, s, dl, dr))
        return SW.REC * len(items)

    g.ing["lanes"].read_cross = read_cross
    g.reads, g.state = reads, state
    g.host_before = {l: b.w.clone() for l, b in g.ing["host_blocks"].items()}
    return g


def test_the_placement_takes_card_to_card_what_the_ring_fill_overwrites_and_the_end_gives_it_back_both_ways(monkeypatch):
    g = _swap_rig(monkeypatch)
    sw, hb = g.sw, g.ing["host_blocks"]
    sw.place()
    cp = sw.plan.cards[0]
    (t,) = sw.host_taken
    (ring_row,) = [(pl, r) for _l, _e, pl, r in cp.ring]
    (p2p,) = cp.p2p
    assert (t.layer, t.row) == ring_row and t.card == 1, "taken: the own expert of the row the ring fill overwrites"
    assert (t.pool_layer, t.pool_row, t.own_expert) == (p2p[0], p2p[2], p2p[1]) and (t.home_layer, t.home_row) == (p2p[3], p2p[4])
    own = {(int(l), int(r)): int(e) for l, e, _dl, r in cp.back}[ring_row]
    assert t.expert == own and hb[t.pool_layer].w[t.pool_row].tolist() == [SW._val(t.layer, own)] * SW.REC, "the 5090's row carries the 3080's expert"
    assert g.reads == [("place", t.layer, own, t.row, t.pool_layer, t.pool_row)]
    assert g.r.blocks[ring_row[0]].w[ring_row[1]].tolist() != [SW._val(t.layer, own)] * SW.REC, "the ring fill came after the read"
    assert sw.host_pool is not None and sw.host_pool.has(t.layer)[own] and sw.host_pool.live(t.layer)
    n_cross, leased = len(g.crossed), len(g.ing["store"].leased)
    g.state["phase"] = "back"
    sw.request_end()
    assert g.crossed[n_cross:] == [(t.pool_layer, own, t.pool_row, t.layer, t.row)], "the taken expert went home card -> card"
    assert g.reads[1:] == [("back", t.home_layer, t.own_expert, t.home_row, t.pool_layer, t.pool_row)], "the 5090's row got its own expert back"
    assert all(torch.equal(hb[l].w, w0) for l, w0 in g.host_before.items()), "a row of the 5090 is not what it was"
    assert SW._live_same(g), "a row of the stage card is not what it was"
    assert (t.layer, own) not in g.ing["store"].leased[leased:], "the ring was asked for a row that came home card -> card"
    assert not sw.host_taken and sw.host_pool is None and not sw.out


def test_128b_a_row_that_carries_a_taken_expert_has_no_exact_scale_of_its_own_expert(monkeypatch):
    """The 5090's blocks carry fp32 exact-scale sidecars per row, a 3080's arena none: a cross read leaves the sidecar -- the OWN expert's exact
    scale beside a FOREIGN expert's fields. NaN ("none: the processed field") while taken; the own value back with the own expert."""
    g = _swap_rig(monkeypatch)
    hb = g.ing["host_blocks"]
    for l, b in hb.items():
        b.gs13_f32 = torch.arange(8, dtype=torch.float32) + 10 * l + 0.5
        b.gs2_f32 = torch.arange(8, dtype=torch.float32) + 10 * l + 0.25
    before = {l: (b.gs13_f32.clone(), b.gs2_f32.clone()) for l, b in hb.items()}
    g.sw.place()
    (t,) = g.sw.host_taken
    for l, b in hb.items():
        for side, was in zip((b.gs13_f32, b.gs2_f32), before[l]):
            nan = torch.isnan(side)
            assert nan.tolist() == [(l, r) == (t.pool_layer, t.pool_row) for r in range(8)], "exactly the taken row says: no exact scale"
            assert torch.equal(side[~nan], was[~nan])
    g.state["phase"] = "back"
    g.sw.request_end()
    assert all(torch.equal(b.gs13_f32, before[l][0]) and torch.equal(b.gs2_f32, before[l][1]) for l, b in hb.items()), "an exact scale did not come back"
    assert g.sw._side_saved == {(t.pool_layer, "gs13_f32"): {}, (t.pool_layer, "gs2_f32"): {}}
    # a read the lanes do not take: the rows keep their own experts AND their own exact scales
    g = _swap_rig(monkeypatch, read_ok=lambda phase: False)
    hb = g.ing["host_blocks"]
    for l, b in hb.items():
        b.gs13_f32 = torch.arange(8, dtype=torch.float32) + 10 * l + 0.5
    g.sw.place()
    assert not g.sw.host_taken and all(torch.equal(b.gs13_f32, torch.arange(8, dtype=torch.float32) + 10 * l + 0.5) for l, b in hb.items())
    g.sw.request_end()


def test_switched_off_or_without_the_read_lane_the_5090_only_gives(monkeypatch):
    monkeypatch.setenv(LS.HOST_TAKE_ENV, "0")
    g = _swap_rig(monkeypatch)
    g.sw.place()
    assert not g.sw.host_taken and g.sw.host_pool is None and not g.reads and LS.HOST_TAKE_ENV in g.sw.take_why
    g.sw.request_end()
    assert SW._live_same(g) and all(torch.equal(g.ing["host_blocks"][l].w, w0) for l, w0 in g.host_before.items())
    monkeypatch.delenv(LS.HOST_TAKE_ENV)
    g = SW._rig(monkeypatch)                                       # the lanes of this boot have no read_cross
    g.sw.place()
    assert not g.sw.host_taken and "read_cross" in g.sw.take_why
    g.sw.request_end()
    assert SW._live_same(g)


def test_a_read_the_lanes_do_not_take_leaves_the_5090s_row_as_it_was(monkeypatch):
    g = _swap_rig(monkeypatch, read_ok=lambda phase: False)
    g.sw.place()
    assert not g.sw.host_taken and g.sw.host_pool is None and "did not take" in g.sw.take_why
    assert all(torch.equal(g.ing["host_blocks"][l].w, w0) for l, w0 in g.host_before.items())
    g.sw.request_end()
    assert SW._live_same(g)


def test_a_taken_row_a_room_lend_took_is_neither_written_home_nor_restored_the_ring_restores_the_stage_cards_row(monkeypatch):
    g = _swap_rig(monkeypatch)
    sw = g.sw
    sw.place()
    (t,) = sw.host_taken
    tier, _slot = g.ing["live_map"].host_tables()
    tier[t.pool_layer, t.own_expert] = 7                           # the 5090's row is a pass's memory now
    n_cross, n_read = len(g.crossed), len(g.reads)
    g.state["phase"] = "back"
    sw.request_end()
    assert len(g.crossed) == n_cross and len(g.reads) == n_read, "a row the tables no longer name was read or written"
    assert SW._live_same(g) and not sw.host_taken and not sw.out


def test_a_row_of_the_5090_that_stays_foreign_is_an_error_by_name_and_the_next_ask_finishes_it(monkeypatch):
    ok = {"back": False}
    g = _swap_rig(monkeypatch, read_ok=lambda phase: phase == "place" or ok["back"])
    sw, hb = g.sw, g.ing["host_blocks"]
    sw.place()
    (t,) = sw.host_taken
    g.state["phase"] = "back"
    with pytest.raises(LS.LayerSwapRefused, match="did not get their own expert back"):
        sw.back("episode end")
    assert sw.out and sw in LS.OUT and sw.host_taken == [t], "the swap must stay out: a decode round would read a foreign expert in the 5090's row"
    assert hb[t.pool_layer].w[t.pool_row].tolist() != g.host_before[t.pool_layer][t.pool_row].tolist()
    ok["back"] = True
    sw.request_end()
    assert all(torch.equal(hb[l].w, w0) for l, w0 in g.host_before.items()) and SW._live_same(g) and not sw.host_taken and not sw.out
