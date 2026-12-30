# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-layerbound-1121 (10): the episode pool of a layer-bound stage card (formhp_pf2b_lbpool).

A 3080 holds 128..145 experts of a layer, a layer has 512: for the episode the missing experts of the card's STAGE layers sit in rows of the layers the
card does not compute; the tables do not change. Pinned here, CPU only, on the REAL tier map and the real masked-id reference: the plan places every
missing expert on a live row of a foreign layer (card -> card from the 5090 where the 5090 holds it, else from the ring), the stage card's sum over its
own block + the pool blocks IS the full MoE of the layer, the put-back list restores every row, a block that does not fit is refused by name, and the
table survives the wire behind a dense manifest.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flliper.srt import formhp_pf2b_lbpool as LB
from flliper.srt import formhp_pf2b_sender as SD
from flliper.srt.formhp_placement import NO_ROW, NO_SLOT, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.formhp_worker_forward import reference_masked_partial
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

L, E, H, K, T = 6, 12, 8, 3, 10
ME = TIER_PEER1
ROWS = 6                      # rows of the card's arena per layer (4 live experts + 2 free buffer rows)


def _tables():
    """Per layer: 4 experts on the stage card (rows 0, 1, 3, 4 -- 2 and 5 are free buffer rows), 5 on the 5090, 3 on the other 3080."""
    tier = torch.zeros((L, E), dtype=torch.uint8)
    slot = torch.full((L, E), NO_SLOT, dtype=torch.int16)
    rng = np.random.default_rng(11)
    for l in range(L):
        perm = rng.permutation(E).tolist()
        for s, e in zip((0, 1, 3, 4), perm[:4]):
            tier[l, e], slot[l, e] = ME, s
        for s, e in enumerate(perm[4:9]):
            tier[l, e], slot[l, e] = TIER_HOST, 20 + s
        for s, e in enumerate(perm[9:]):
            tier[l, e], slot[l, e] = TIER_PEER2, s
    return tier, slot


def _rig(stage=(1, 2), *, heat=None, lend_min_rows=0, p2p=True):
    tier, slot = _tables()
    tm = ExpertTierMap(tier, slot, torch.full((L, E), NO_ROW, dtype=torch.int32), device="cpu")
    slot_of = {(l, e): int(slot[l, e]) for l in range(L) for e in range(E) if int(tier[l, e]) == ME}
    plan = LB.plan_card(1, ME, {l: ROWS for l in range(L)}, slot_of, stage, tier.numpy(), slot.numpy(), heat, host_tier=TIER_HOST,
                        lend_min_rows=lend_min_rows, p2p=p2p)
    g = torch.Generator().manual_seed(5)
    W = torch.randn(L, E, H, H, generator=g)
    content = {(l, s): (l, e) for (l, e), s in slot_of.items()}        # what each row of the card's arena carries: (layer, expert) of the weight
    calls = []

    def experts(layer, h, slots, weights):
        calls.append(int(layer))
        return reference_masked_partial(lambda l, s, x: x @ W[content[(l, s)]].T, layer, h, slots, weights)

    rt = SimpleNamespace(tier_map=tm, my_tier=ME, device=torch.device("cpu"), experts=experts)
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])
    w = torch.rand(T, K, generator=g)
    h = torch.randn(T, H, generator=g)
    sh = torch.randn(T, H, generator=g)
    return SimpleNamespace(plan=plan, tier=tier, slot=slot, slot_of=slot_of, W=W, content=content, rt=rt, ids=ids, w=w, h=h, sh=sh, calls=calls)


def _place(r):
    for l, e, p, row in r.plan.pool:
        r.content[(p, row)] = (l, e)


def _stage(r, table=None):
    table = table or LB.PoolTable(r.plan.pool, E)
    return SD.StageMoeLocal(1, census=LB.pool_census(r.rt, table), parts=LB.pool_parts(r.rt, table), hidden=H,
                            route_fn=lambda mlp, hh, fb: (r.ids, r.w), shared_fn=lambda mlp, hh: r.sh, layers=r.plan.stage_layers, card="3080a",
                            episode=3)


def _full(r, layer):
    out = torch.zeros(T, H)
    for t in range(T):
        for j in range(K):
            out[t] += r.w[t, j] * (r.h[t] @ r.W[layer, int(r.ids[t, j])].T)
    return out + r.sh


@pytest.mark.parametrize("layer", [1, 2])
def test_the_stage_card_alone_computes_the_full_moe_of_a_stage_layer_from_its_own_block_and_the_pool_blocks(layer):
    r = _rig()
    _place(r)
    st = _stage(r)
    y = st.moe(None, r.h, None, layer)
    assert torch.allclose(y, _full(r, layer), atol=1e-4)
    assert r.calls[0] == layer and set(r.calls[1:]) <= set(r.plan.pool_layers) and len(r.calls) >= 2, "own block first, then pool blocks only"
    assert st.bound(layer) == (E, [])


def test_without_the_placement_the_sum_is_wrong_so_the_test_proves_the_pool_rows_are_read():
    r = _rig()
    y = _stage(r).moe(None, r.h, None, 1)            # the table is there, the rows still carry their own experts
    assert not torch.allclose(y, _full(r, 1), atol=1e-4)


def test_the_plan_places_every_missing_expert_on_a_live_row_of_a_foreign_layer():
    r = _rig()
    p = r.plan
    assert p.stage_layers == (1, 2) and p.resident == 8 and len(p.pool) == 2 * (E - 4)
    assert {(l, e) for l, e, _p, _r in p.pool} == {(l, e) for l in (1, 2) for e in range(E) if int(r.tier[l, e]) != ME}
    assert all(pl not in (1, 2) for _l, _e, pl, _r in p.pool) and len({(pl, row) for _l, _e, pl, row in p.pool}) == len(p.pool)
    assert all(row in (0, 1, 3, 4) for _l, _e, _p, row in p.pool), "a free buffer row was taken (a shadow copy may sit there)"
    assert sorted(p.pool_layers) == [0, 3, 4, 5] and p.lent == {} and p.lent_rows == 0     # 16 experts need all 4 foreign layers x 4 live rows


def test_card_to_card_only_for_the_5090s_experts_the_rest_from_the_ring():
    r = _rig()
    p = r.plan
    host = {(l, e) for l in (1, 2) for e in range(E) if int(r.tier[l, e]) == TIER_HOST}
    assert {(l, e) for l, e, _s, _p, _r in p.p2p} == host and len(p.p2p) == 10
    assert all(s == int(r.slot[l, e]) for l, e, s, _p, _r in p.p2p), "the source slot is the 5090's row of the expert"
    assert {(l, e) for l, e, _p, _r in p.ring} == {(l, e) for l in (1, 2) for e in range(E) if int(r.tier[l, e]) == TIER_PEER2}
    dst = {(l, e): (pl, row) for l, e, pl, row in p.pool}
    assert all(dst[(l, e)] == (pl, row) for l, e, _s, pl, row in p.p2p) and all(dst[(l, e)] == (pl, row) for l, e, pl, row in p.ring)
    q = _rig(p2p=False).plan
    assert q.p2p == [] and len(q.ring) == 16


def test_the_put_back_list_restores_every_overwritten_row():
    r = _rig(stage=(2,))
    before = dict(r.content)
    _place(r)
    assert r.content != before
    for l, e, dl, row in r.plan.back:
        assert l == dl
        r.content[(dl, row)] = (l, e)
    assert r.content == before
    # one stage layer: 8 experts = 2 pool layers; the 3 other foreign layers are lent whole (their live rows are put back too)
    assert len(r.plan.pool_layers) == 2 and sorted(r.plan.lent) == sorted(set(range(L)) - {2} - set(r.plan.pool_layers))
    assert r.plan.lent_rows == 3 * ROWS and len(r.plan.back) == 8 + 3 * 4


def test_the_hottest_missing_experts_come_first():
    heat = np.zeros((L, E))
    heat[1] = np.arange(E)                               # layer 1: expert 11 the hottest
    r = _rig(stage=(1,), heat=heat)
    got = [e for l, e, _p, _r in r.plan.pool if l == 1]
    assert got == sorted(got, reverse=True)


def test_a_block_that_does_not_fit_is_refused_by_name_only_with_the_stream_off():
    """formhp-pf2b-stagestream-1123 (86): by default the rest is the card's stream list (test_formhp_pf2b_stagestream_1123.py); the refusal of before
    is the form with the stream switched off."""
    tier, slot = _tables()
    slot_of = {(l, e): int(slot[l, e]) for l in range(L) for e in range(E) if int(tier[l, e]) == ME}

    def plan(stage, **kw):
        return LB.plan_card(1, ME, {l: ROWS for l in range(L)}, slot_of, stage, tier.numpy(), slot.numpy(), None, host_tier=TIER_HOST, **kw)

    with pytest.raises(LB.PoolRefused) as ei:
        plan((1, 2, 3), stream=False)                    # 24 experts to place, 3 foreign layers x 4 live rows
    assert "cannot hold 3 stage layers" in str(ei.value) and "24 experts to place" in str(ei.value)
    with pytest.raises(LB.PoolRefused) as ei:
        plan((1, 2), lend_min_rows=1, stream=False)      # every foreign layer is a pool layer: nothing left to lend
    assert "rows left to lend" in str(ei.value)
    assert len(plan((1, 2, 3)).stream) == 12 and len(plan((1, 2), lend_min_rows=1).stream) == 4
    assert _rig(stage=(2,), lend_min_rows=3 * ROWS).plan.lent_rows == 3 * ROWS


def test_an_expert_without_a_pool_row_leaves_the_layer_unbound_by_name():
    r = _rig()
    _place(r)
    short = LB.PoolTable(r.plan.pool[1:], E)
    with pytest.raises(SD.StageLayerUnbound) as ei:
        _stage(r, short).moe(None, r.h, None, r.plan.pool[0][0])
    assert "is not bound to this card" in str(ei.value)


def test_the_table_survives_the_wire_behind_a_dense_manifest():
    from flliper.srt import formhp_pf2b_stagesvc as SV

    r = _rig()
    puts = [SimpleNamespace(key="model.layers.1.attn/weight", layer=4, byte_off=4096, nbytes=640),
            SimpleNamespace(key="model.layers.2.mlp.gate/w", layer=5, byte_off=0, nbytes=123)]
    dense = SV.pack_manifest(puts, 9)
    buf = dense + LB.pack_pool(r.plan.pool, 9)
    assert SV.unpack_manifest(buf) == SV.unpack_manifest(dense), "the dense reader must not see the section behind its entries"
    ep, items = LB.unpack_pool(buf)
    assert ep == 9 and [tuple(x) for x in items.tolist()] == r.plan.pool
    assert LB.unpack_pool(dense) is None and LB.unpack_pool(b"") is None
    assert LB.unpack_pool(SV.pack_manifest([], 9) + LB.pack_pool([], 9))[1].shape == (0, 4)
    with pytest.raises(LB.PoolRefused):
        LB.pack_pool([(0, 1, 2, 40000)], 1)


@pytest.mark.parametrize("items, text", [
    ([(1, 3, 0, 0), (1, 3, 4, 1)], "named twice"),
    ([(1, 3, 0, 0), (2, 4, 0, 0)], "row (layer 0, row 0) named twice"),
    ([(1, 3, 1, 0)], "no pool block"),
    ([(1, E, 0, 0)], "outside 0.."),
])
def test_a_wrong_table_is_refused_before_anything_is_computed(items, text):
    with pytest.raises(ValueError) as ei:
        LB.PoolTable(items, E)
    assert text in str(ei.value)


def test_the_switch_is_on_by_default(monkeypatch):
    monkeypatch.delenv(LB.ON_ENV, raising=False)
    assert LB.on()
    monkeypatch.setenv(LB.ON_ENV, "0")
    assert not LB.on()


def test_the_links_and_the_pass_wait_are_settings_with_the_trees_defaults(monkeypatch):
    monkeypatch.delenv(LB.LINK_TIMEOUT_ENV, raising=False)
    monkeypatch.delenv(LB.PASS_TIMEOUT_ENV, raising=False)
    assert LB.timeout_s(LB.LINK_TIMEOUT_ENV, 30.0) == 30.0 and LB.timeout_s(LB.PASS_TIMEOUT_ENV, 120.0) == 120.0
    monkeypatch.setenv(LB.LINK_TIMEOUT_ENV, "180")
    monkeypatch.setenv(LB.PASS_TIMEOUT_ENV, "x")
    assert LB.timeout_s(LB.LINK_TIMEOUT_ENV, 30.0) == 180.0 and LB.timeout_s(LB.PASS_TIMEOUT_ENV, 120.0) == 120.0
    monkeypatch.setenv(LB.LINK_TIMEOUT_ENV, "0")
    assert LB.timeout_s(LB.LINK_TIMEOUT_ENV, 30.0) == 30.0, "0 is no wait: the default stands"
