# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-stagestream-1123 (86) -- a stage card lands the experts of its stage layers that found no row ITSELF, out of the system RAM ring.

Plan 0a. On the cut
24/12/12: ONE
ring in the system RAM, no second buffer.

(1) the plan: a block that does not fit is not refused -- as many experts are placed as the card has rows beside what the stage itself needs
    (dense views + working memory + the stream block), every stage layer the same share, the experts a CARD holds first; the rest is the stream list;
(2) the wire: the stream table (stage layer, expert, ring offset) behind the pool section of the card's manifest;
(3) the stage card: own block + pool blocks + the stream (the 5090's FormWave over the ring the card maps) = the layer's full MoE; a later call of the
    same layer lands nothing again; a block smaller than a layer's stream keeps what fits and re-lands only the overflow;
(4) the host: the ring slots of the stream are held from the placement to the put-back (released BEFORE the put-back's own leases), a ring too small
    for the cut is refused by name;
(5) the cut 24/12/12 passes the recut (FLLIPER_FORMHP_PF2B_LB_CUT).
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import test_formhp_pf2b_lbpool_1121 as LP
import test_formhp_pf2b_lbswap_1121 as SWT
import test_formhp_pf2b_pool_1121 as PT
from flliper.srt import formhp_pf2b_lbpool as LB
from flliper.srt import formhp_pf2b_lbswap as LS
from flliper.srt import formhp_pf2b_sender as SD
from flliper.srt.formhp_placement import TIER_HOST, TIER_PEER2
from flliper.srt.formhp_worker_forward import reference_masked_partial
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

L, E, H, ROWS, ME = LP.L, LP.E, LP.H, LP.ROWS, LP.ME
RECB = H * H * 4                       # a toy record: the expert's weight matrix, fp32


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (LS.STREAM_ENV, LS.STREAM_BLOCK_ENV, LS.STREAM_RING_FRAC_ENV, LS.CUT_ENV, LS.MAX_LAYERS_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(LS.WORK_MIB_ENV, "0")
    monkeypatch.setenv(LS.STREAM_WORK_ENV, "0")           # (the toy card's rows are 16 B: the real 384 MiB of a group's streams are no rows here)
    monkeypatch.delenv(LB.STAGE_GROUP_ENV, raising=False)
    del LS.OUT[:]
    del LS.RETURNING[:]
    yield
    del LS.OUT[:]
    del LS.RETURNING[:]


def _plan(stage, **kw):
    tier, slot = LP._tables()
    slot_of = {(l, e): int(slot[l, e]) for l in range(L) for e in range(E) if int(tier[l, e]) == ME}
    return tier, slot, LB.plan_card(1, ME, {l: ROWS for l in range(L)}, slot_of, stage, tier.numpy(), slot.numpy(), kw.pop("heat", None),
                                    host_tier=TIER_HOST, **kw)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (1) the plan
# ---------------------------------------------------------------------------------------------------------------------------------------------

def test_1_as_many_as_fit_are_placed_every_layer_the_same_share_the_rest_is_the_stream():
    tier, slot, p = _plan((1, 2, 3))                     # 24 experts to place, 3 foreign layers x 4 live rows
    need = {(l, e) for l in (1, 2, 3) for e in range(E) if int(tier[l, e]) != ME}
    placed = {(l, e) for l, e, _p, _r in p.pool}
    assert len(p.pool) == 12 and len(p.stream) == 12 and placed | set(p.stream) == need and not placed & set(p.stream)
    assert all(sum(1 for l, _e in p.stream if l == sl) == 4 for sl in (1, 2, 3)), "every stage layer lands the same number itself"
    assert p.stream_block == 4 and "streamed=12" in p.line() and "block 4 experts" in p.line()
    # the experts a CARD holds are placed first ("zuerstmal wird getauscht"): here the 5090's (card -> card); what is streamed is the other tier's
    assert all(int(tier[l, e]) == TIER_HOST for l, e in placed) and len(p.p2p) == 12 and p.ring == []
    assert sum(1 for l, e in p.stream if int(tier[l, e]) == TIER_PEER2) == 9
    # the rows: live rows of the foreign layers only, each once; the put-back names every one of them
    assert sorted(p.pool_layers) == [0, 4, 5] and len({(pl, r) for _l, _e, pl, r in p.pool}) == 12 and len(p.back) == 12
    assert all(r in (0, 1, 3, 4) for _l, _e, _pl, r in p.pool)
    # the stream keeps the order of the need (layer by layer, the hottest first)
    heat = np.zeros((L, E))
    heat[2] = np.arange(E)
    _t, _s, q = _plan((1, 2, 3), heat=heat, p2p=False)   # no card source at all: the hottest are placed, the coldest streamed
    st2 = [e for l, e in q.stream if l == 2]
    pl2 = [e for l, e, _p, _r in q.pool if l == 2]
    assert st2 == sorted(st2, reverse=True) and min(pl2) > max(st2)


def test_1b_the_lent_layers_keep_what_the_stage_itself_needs_and_the_stream_block():
    _t, _s, p = _plan((1, 2, 3), lend_min_rows=6, stream_block=3)        # 18 rows in 3 foreign layers; 9 stay for the stage
    assert len(p.pool_layers) == 1 and p.lent_rows == 12 and len(p.pool) == 4 and len(p.stream) == 20
    per = sorted(sum(1 for l, _e in p.stream if l == sl) for sl in (1, 2, 3))
    assert per == [6, 7, 7] and p.stream_block == 3, "the block is the largest rest of a layer, at most what was reserved"
    assert len(p.back) == 4 + 2 * 4                                       # the pool rows + the live rows of the two lent layers
    with pytest.raises(LB.PoolRefused) as ei:
        _plan((1, 2, 3), lend_min_rows=16, stream_block=3)                # 19 > 18 rows: not even the stage's own needs fit
    assert "the stage alone needs 19" in str(ei.value)
    with pytest.raises(LB.PoolRefused) as ei:
        _plan((1, 2, 3), stream=False)
    assert "cannot hold 3 stage layers" in str(ei.value) and "switched off" in str(ei.value)
    # nothing fits beside the stage's needs: EVERYTHING is streamed (no pool layer), still a plan
    _t, _s, z = _plan((1, 2, 3), lend_min_rows=15, stream_block=3)
    assert z.pool == [] and len(z.stream) == 24 and z.pool_layers == () and z.lent_rows == 18


def test_1c_a_block_that_fits_is_planned_as_before():
    _t, _s, p = _plan((1, 2))
    assert p.stream == [] and p.stream_block == 0 and len(p.pool) == 16 and "streamed=0" in p.line()
    _t, _s, q = _plan((2,), lend_min_rows=3 * ROWS, stream_block=64)      # the reserve of the block is asked only when something is streamed
    assert q.stream == [] and q.lent_rows == 3 * ROWS


def test_1d_what_another_stage_card_holds_counts_as_on_a_card():
    tier, slot = LP._tables()
    slot_of = {(l, e): int(slot[l, e]) for l in range(L) for e in range(E) if int(tier[l, e]) == ME}
    psrc = {(l, e): (2, int(slot[l, e])) for l in (1, 2, 3) for e in range(E) if int(tier[l, e]) == TIER_PEER2}
    p = LB.plan_card(1, ME, {l: ROWS for l in range(L)}, slot_of, (1, 2, 3), tier.numpy(), slot.numpy(), None, host_tier=TIER_HOST, p2p=False,
                     peer_src=psrc, peer_layers=(4, 5))
    # without the 5090's direct lanes only the other 3080's experts are on a card: all 3 of every layer are placed (card -> card), 1 more from the ring
    assert {(l, e) for l, e, *_ in p.peer} | {(l, e) for l, e, _p, _r in p.ring} == {(l, e) for l, e, _p, _r in p.pool}
    assert all(k in {(l, e) for l, e, _p, _r in p.pool} for k in psrc) and len(p.stream) == 12
    assert all(k not in psrc for k in p.stream)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (2) the wire
# ---------------------------------------------------------------------------------------------------------------------------------------------

def test_2_the_stream_table_rides_behind_the_pool_section():
    from flliper.srt import formhp_pf2b_stagesvc as SV

    _t, _s, p = _plan((1, 2, 3))
    puts = [SimpleNamespace(key="model.layers.1.attn/weight", layer=4, byte_off=4096, nbytes=640)]
    dense = SV.pack_manifest(puts, 9)
    at = [(l, e, (l * E + e) * 2768896) for l, e in p.stream]              # real ring offsets do not fit 16 bits: int64 on the wire
    buf = dense + LB.pack_pool(p.pool, 9) + LB.pack_stream(at, 9, 2764992, p.stream_block)
    assert SV.unpack_manifest(buf) == SV.unpack_manifest(dense)
    ep, items = LB.unpack_pool(buf)
    assert ep == 9 and [tuple(x) for x in items.tolist()] == p.pool, "the pool reader must not see the section behind its entries"
    ep, tri, rec, block = LB.unpack_stream(buf)
    assert (ep, rec, block) == (9, 2764992, 4) and [tuple(x) for x in tri.tolist()] == at
    assert LB.unpack_stream(dense + LB.pack_pool(p.pool, 9)) is None and LB.unpack_stream(dense) is None and LB.unpack_stream(b"") is None
    with pytest.raises(ValueError):
        LB.unpack_stream(buf[:-8])
    with pytest.raises(LB.PoolRefused):
        LB.pack_stream([(1, 2, -5)], 1, 16, 1)


def test_2b_the_tables_validation_and_the_rings_records():
    t = LB.StreamTable([(1, 3, 32), (1, 5, 0), (2, 3, 16)], E, 16, 2)
    assert t.n == 3 and t.layers() == [1, 2] and t.off(1, 5) == 0 and t.off(2, 5) is None and t.block == 2
    assert t.has(1).nonzero()[0].tolist() == [3, 5] and t.lut(2, "cpu").nonzero().reshape(-1).tolist() == [3]
    for items, text in (([(1, 3, 0), (1, 3, 16)], "named twice"), ([(1, E, 0)], "outside 0.."), ([(1, 2, -1)], "ring offset")):
        with pytest.raises(ValueError, match=text):
            LB.StreamTable(items, E, 16, 1)
    with pytest.raises(ValueError, match="a record of 0 B"):
        LB.StreamTable([(1, 2, 0)], E, 0, 1)
    ring = torch.arange(48, dtype=torch.uint8)
    rr = LB.RingRecords(ring, t)
    a, b, c, d = rr.get_many([(1, 3), (1, 5), (2, 5), (2, 3)])
    assert a.tolist() == list(range(32, 48)) and b.tolist() == list(range(16)) and c is None and d.tolist() == list(range(16, 32))
    assert rr.stats == {"records": 3, "bytes": 48, "missing": 1}
    assert LB.RingRecords(ring[:40], t).get_many([(1, 3)]) == [None], "a record beyond the mapped ring is no record"
    rr.release_now(1, 3)
    rr.release_after(1, 3, None)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (3) the stage card
# ---------------------------------------------------------------------------------------------------------------------------------------------

def _stage_rig(monkeypatch, stage=(1, 2, 3), *, block=None, wave=2, **kw):
    """test_formhp_pf2b_lbpool_1121's card (its own block + pool rows) + a ring of every expert's record and the card's stream over it."""
    tier, slot, plan = _plan(stage, **kw)
    r = LP._rig(stage=(1,))                      # the card's runtime, weights and routing (its plan is replaced by ``plan``)
    r.plan = plan
    LP._place(r)
    ring = torch.zeros(L * E * RECB, dtype=torch.uint8)
    for l in range(L):
        for e in range(E):
            ring[(l * E + e) * RECB: (l * E + e + 1) * RECB] = r.W[l, e].contiguous().view(-1).view(torch.uint8)
    at = [(l, e, (l * E + e) * RECB) for l, e in plan.stream]
    table = LB.StreamTable(at, E, RECB, plan.stream_block if block is None else block)
    landed = []

    def land(blk, lp, recs, addrs, codec):
        for rec, a in zip(recs, addrs):
            blk.W[int(a)] = rec.clone().view(torch.float32).view(H, H)
            landed.append(int(a))
        return RECB * len(recs)

    monkeypatch.setattr(SC, "land_records", land)
    tiers = []

    def tier_fn(blk, h, slots, w):
        tiers.append(sorted({int(x) for x in slots[slots >= 0].tolist()}))
        return reference_masked_partial(lambda _l, s, x: x @ blk.W[int(s)].T, 0, h, slots, w)

    fw = LB.stage_wave(ring, table, lambda l: SimpleNamespace(fields=("w",)), torch.device("cpu"), tier_fn=tier_fn, wave=wave)
    fw._block = lambda codec: fw.__dict__.get("blk") or fw.__dict__.__setitem__("blk", SimpleNamespace(W=torch.zeros(fw.cap, H, H))) or fw.blk
    fw.plan = ["plan"]
    ptab = LB.PoolTable(plan.pool, E)
    st = SD.StageMoeLocal(1, census=LB.pool_census(r.rt, ptab, table), parts=LB.pool_parts(r.rt, ptab, fw, table), hidden=H,
                          route_fn=lambda mlp, hh, fb: (r.ids, r.w), shared_fn=lambda mlp, hh: r.sh, layers=plan.stage_layers, card="3080a", episode=3)
    return SimpleNamespace(r=r, plan=plan, fw=fw, st=st, table=table, landed=landed, tiers=tiers, ptab=ptab, tier=tier)


@pytest.mark.parametrize("layer", [1, 2, 3])
def test_3_own_block_pool_blocks_and_the_stream_are_the_layers_full_moe(monkeypatch, layer):
    g = _stage_rig(monkeypatch)
    assert g.fw.cap == 4 and g.fw.cache_on is False and g.fw.keep_over is True and g.fw.side is None
    y = g.st.moe(None, g.r.h, None, layer)
    assert torch.allclose(y, LP._full(g.r, layer), atol=1e-4)
    own_n, streamed = g.st.bound(layer)
    assert own_n == E - 4 and sorted(streamed) == sorted(e for l, e in g.plan.stream if l == layer), "4 own + 4 in pool rows; 4 landed by the card"
    routed = {int(e) for e in g.r.ids.reshape(-1).tolist()}
    want = sorted(e for l, e in g.plan.stream if l == layer and e in routed)
    assert g.fw.stats["landed"] == len(want) and g.fw.store.stats["records"] == len(want) and g.fw.store.stats["missing"] == 0
    # the next block of the SAME layer (the stage runs a piece layer by layer): nothing is read from the ring again
    y2 = g.st.moe(None, g.r.h, None, layer)
    assert torch.allclose(y2, LP._full(g.r, layer), atol=1e-4) and g.fw.stats["landed"] == len(want) and g.fw.stats["reused"] == len(want)
    # another layer starts over
    other = 1 if layer != 1 else 2
    y3 = g.st.moe(None, g.r.h, None, other)
    assert torch.allclose(y3, LP._full(g.r, other), atol=1e-4) and g.fw.stats["resets"] == 2


def test_3b_without_the_stream_the_sum_is_wrong_so_the_test_proves_the_ring_is_read(monkeypatch):
    g = _stage_rig(monkeypatch)
    st = SD.StageMoeLocal(1, census=LB.pool_census(g.r.rt, g.ptab, g.table), parts=LB.pool_parts(g.r.rt, g.ptab, None, g.table), hidden=H,
                          route_fn=lambda mlp, hh, fb: (g.r.ids, g.r.w), shared_fn=lambda mlp, hh: g.r.sh, layers=g.plan.stage_layers)
    assert not torch.allclose(st.moe(None, g.r.h, None, 1), LP._full(g.r, 1), atol=1e-4)
    # and an expert that is neither own nor in a pool row nor in the stream table leaves the layer unbound, by name
    short = LB.StreamTable([(l, e, (l * E + e) * RECB) for l, e in g.plan.stream[1:]], E, RECB, 4)
    st2 = SD.StageMoeLocal(1, census=LB.pool_census(g.r.rt, g.ptab, short), parts=LB.pool_parts(g.r.rt, g.ptab, g.fw, short), hidden=H,
                           route_fn=lambda mlp, hh, fb: (g.r.ids, g.r.w), shared_fn=lambda mlp, hh: g.r.sh, layers=g.plan.stage_layers)
    with pytest.raises(SD.StageLayerUnbound, match="is not bound to this card"):
        st2.moe(None, g.r.h, None, g.plan.stream[0][0])


def test_3c_a_block_smaller_than_the_layers_stream_keeps_what_fits_and_re_lands_only_the_overflow(monkeypatch):
    """A 3080's stream block lies in ONE field tail of a lent layer (~138 rows); a layer may have a few more to land. Landing everything again at
    every call (the small-block form of (54)) would be the Z1B80 cost on the stage card."""
    g = _stage_rig(monkeypatch, lend_min_rows=12, stream_block=6, block=6, wave=2)       # nothing placed: 8 experts a layer, a block of 6
    assert g.plan.pool == [] and all(len(g.table.by[l]) == 8 for l in (1, 2, 3)) and g.fw.cap == 6
    layer = 2
    routed = sorted({int(e) for e in g.r.ids.reshape(-1).tolist()} & set(g.table.by[layer]))
    assert len(routed) > 6 - 2, "the routing must overflow the kept part for this test"
    y = g.st.moe(None, g.r.h, None, layer)
    assert torch.allclose(y, LP._full(g.r, layer), atol=1e-4)
    kept = dict(g.fw._slot)
    scratch = min(2, 3, max(8, 8 - 6))                     # = min(wave, cap // 2, ...) = 2 -> 4 experts stay, the others pass through slots 4, 5
    assert scratch == 2 and len(kept) == 4 and sorted(kept.values()) == [0, 1, 2, 3]
    n1 = g.fw.stats["landed"]
    assert n1 == len(routed)
    y2 = g.st.moe(None, g.r.h, None, layer)                # the layer's next block: only the overflow is landed again
    assert torch.allclose(y2, LP._full(g.r, layer), atol=1e-4)
    assert g.fw.stats["landed"] - n1 == len(routed) - 4 and g.fw._slot == kept and g.fw.stats["reused"] == 4
    assert all(max(a) <= 5 for a in g.tiers if a) and g.fw.stats["resets"] == 1


def test_3c2_without_the_layers_total_the_kept_part_shrinks_when_the_overflow_shows(monkeypatch):
    """``layer_total`` unknown (not the stage card's case, which names it): the first calls fill the whole block; once the layer asks for more than
    the block holds, the experts in the scratch slots are no kept experts any more -- every sum stays the lanes' exact partial."""
    g = _stage_rig(monkeypatch, lend_min_rows=12, stream_block=6, block=6, wave=2)
    fw, r, layer = g.fw, g.r, 2
    fw.layer_total = None
    stream = sorted(g.table.by[layer])                       # 8 experts of the layer, none on the card
    assert len(stream) == 8

    def call(experts):
        ids = torch.tensor([experts], dtype=torch.int32).T.contiguous()          # one lane per row
        w = torch.ones(len(experts), 1)
        h = r.h[: len(experts)]
        y = fw(layer, h, ids, w, torch.ones_like(ids, dtype=torch.bool))
        ref = torch.stack([h[i] @ r.W[layer, e].T for i, e in enumerate(experts)])
        assert torch.allclose(y, ref, atol=1e-4)

    call(stream[:5])
    assert sorted(fw._slot.values()) == [0, 1, 2, 3, 4] and fw.stats["landed"] == 5       # all kept: nothing said the layer has more
    call(stream[3:8])                                        # 3 new ones: 8 > 6 -> two scratch slots, the expert in slot 4 is no kept one any more
    assert sorted(fw._slot.values()) == [0, 1, 2, 3] and set(fw._slot) == set(stream[:4])
    call(stream)                                             # the kept four are reused, the other four pass through the scratch slots
    assert fw.stats["reused"] >= 4 + 1 and set(fw._slot) == set(stream[:4])


def test_3d_the_stage_block_is_allocated_in_the_stages_pool_and_like_the_cards_own_blocks(monkeypatch):
    import contextlib

    from flliper.srt.layers.quantization import nvfp4_expert_layouts as NL

    used = []

    @contextlib.contextmanager
    def pool_ctx():
        used.append("in")
        yield
        used.append("out")

    from flliper.srt import formhp_expert_format as EF

    made, fmts = [], []

    class Blk:
        def __init__(self, **kw):
            # nemochonk-1220 (v15): the builder also names the boot's expert format (``fmt``, as the card's own blocks do) -- no fp32 sidecar, so the
            # key list stays the block's fields and the format is checked by its VALUE
            made.append((sorted(k for k in kw if k != "fmt"), tuple(used)))
            fmts.append(kw.get("fmt", "<no fmt>"))
            self.__dict__.update(kw)

    monkeypatch.setattr(NL, "MarlinExpertBlock", Blk)
    monkeypatch.setattr(SC, "record_land_plan", lambda blk, codec: (["plan"], None))
    codec = SimpleNamespace(fields=("w13", "gs13"), shapes={"w13": ((4,), torch.int32), "gs13": ((1,), torch.bfloat16)})
    t = LB.StreamTable([(7, 1, 0), (7, 2, 16), (9, 1, 32)], E, 16, 2)
    fw = LB.stage_wave(torch.zeros(64, dtype=torch.uint8), t, lambda l: codec, torch.device("cpu"), side=False, pool_ctx=pool_ctx)
    assert used == ["in", "out"] and made == [(["gs13", "w13"], ("in",))], "the block is cut NOW, inside the stage's pool, without the fp32 sidecars"
    assert fmts == [EF.current().name], "the stage block names the boot's expert format (v15: a Marlin block from form records carries it)"
    assert fw.blk.w13.shape[0] == 2 and fw.layer_total(7) == 2 and fw.layer_total(9) == 1 and fw.layer_total(3) == 0
    del made[:]
    del fmts[:]
    fw2 = LB.stage_wave(torch.zeros(64, dtype=torch.uint8), t, lambda l: codec, torch.device("cpu"), side=None, pool_ctx=pool_ctx)
    assert made[0][0] == ["gs13", "gs13_f32", "gs2_f32", "w13"] and fw2.close() > 0 and fw2.blk is None     # the 5090's form; the teardown frees it
    assert fmts == [EF.current().name]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (4) the host
# ---------------------------------------------------------------------------------------------------------------------------------------------

class _Ring(PT._Store):
    """The form ring with what the stream's hold uses beside the fill: slots, a background read, a release."""

    def __init__(self, n_slots=64, **kw):
        super().__init__(**kw)
        self.n_slots, self.released, self.pre, self.log = int(n_slots), [], [], []

    def prefetch(self, keys, limit=None):
        self.pre.append(list(keys))
        return len(keys)

    def lease(self, keys):
        self.log.append(("lease", [tuple(k) for k in keys]))
        return super().lease(keys)

    def release_now(self, layer, expert):
        self.released.append((int(layer), int(expert)))
        self.log.append(("release", (int(layer), int(expert))))


def _host_rig(monkeypatch, **kw):
    monkeypatch.setenv(LS.STREAM_BLOCK_ENV, "1")
    g = SWT._rig(monkeypatch)
    ring = _Ring(**kw)
    g.ing["store"] = ring
    sw = LS.LayerSwap({1: [0, 1]}, g.ing, episode=6)     # two stage layers: 4 experts to place; the one foreign layer is what the stage itself needs
    return g, ring, sw


def test_4_the_host_holds_the_streams_ring_slots_from_the_placement_to_the_put_back(monkeypatch):
    from flliper.srt import formhp_pf2b_exec as EX

    g, ring, sw = _host_rig(monkeypatch)
    sw.place()
    cp = sw.plan.cards[0]
    assert cp.pool == [] and cp.stream == [(0, 2), (0, 3), (1, 2), (1, 3)] and cp.stream_block == 1 and sorted(cp.lent) == [2]
    assert cp.stream_at == [(l, e, PT._Store.k((l, e)) * SWT.REC) for l, e in cp.stream] and cp.stream_rec == SWT.REC
    assert cp.stream in ring.pre and ring.released == [] and sw.clock["stream_held"] == 4
    assert sw.plan.stream_of(1) == (cp.stream_at, SWT.REC, 1) and sw.plan.stream_of(2) == ([], 0, 0)
    # the card's manifest carries the table behind the pool section
    order = SimpleNamespace(segments=[SimpleNamespace(card_rank=0), SimpleNamespace(card_rank=1)], episode=6)
    man = EX.manifests(order, sw, 3)[1]
    ep, tri, rec, block = LB.unpack_stream(man)
    assert (ep, rec, block) == (6, SWT.REC, 1) and [tuple(x) for x in tri.tolist()] == cp.stream_at and LB.unpack_pool(man)[1].shape == (0, 4)
    # the end: released BEFORE the put-back leases its records (a release behind them would free a slot a card still reads)
    del ring.log[:]
    sw.request_end()
    kinds = [k for k, _v in ring.log]
    assert sorted(ring.released) == cp.stream and kinds.index("lease") > max(i for i, k in enumerate(kinds) if k == "release")
    assert SWT._live_same(g) and not sw.out and LS.OUT == []
    n = len(ring.released)
    sw.request_end()
    assert len(ring.released) == n, "released once"


def test_4b_a_ring_too_small_for_the_cut_is_refused_by_name_and_everything_goes_back(monkeypatch):
    g, ring, sw = _host_rig(monkeypatch, n_slots=6)       # the stream may hold half of it: 3 < 4
    with pytest.raises(LS.LayerSwapRefused) as ei:
        sw.place()
    msg = str(ei.value)
    assert "land 4 experts themselves" in msg and "the ring has 6 slots and gives the stream 3" in msg and "FLLIPER_FORMHP_FORMSTORE_HOST_MARLIN_MIB" in msg
    assert ring.released == [] and SWT._live_same(g) and not sw.out and not sw.placed
    monkeypatch.setenv(LS.STREAM_RING_FRAC_ENV, "1.0")
    g2, ring2, sw2 = _host_rig(monkeypatch, n_slots=6)
    sw2.place()
    assert sw2.placed and len(sw2.plan.cards[0].stream_at) == 4
    sw2.request_end()


def test_4c_a_record_the_ring_cannot_give_ends_the_placement_by_name_and_releases_what_was_held(monkeypatch):
    g, ring, sw = _host_rig(monkeypatch, bad={(1, 2)})
    with pytest.raises(LS.LayerSwapRefused, match=r"no readable record of \[\(1, 2\)\]"):
        sw.place()
    assert sorted(ring.released) == [(0, 2), (0, 3), (1, 3)] and SWT._live_same(g) and not sw.out


def test_4d_without_a_stream_nothing_is_held_and_no_section_is_written(monkeypatch):
    from flliper.srt import formhp_pf2b_exec as EX

    g = SWT._rig(monkeypatch)
    ring = _Ring()
    g.ing["store"] = ring
    g.sw.place()
    assert g.sw.plan.cards[0].stream == [] and "stream_held" not in g.sw.clock and not any(k == "lease" and len(v) > 1 for k, v in ring.log)
    order = SimpleNamespace(segments=[SimpleNamespace(card_rank=0), SimpleNamespace(card_rank=1)], episode=5)
    assert LB.unpack_stream(EX.manifests(order, g.sw, 3)[1]) is None
    g.sw.request_end()
    assert ring.released == []


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (5) the cut
# ---------------------------------------------------------------------------------------------------------------------------------------------

def test_5_the_cut_24_12_12_passes_the_recut(monkeypatch):
    from flliper.srt import formhp_pf2b_program as P

    names = {r: c for c, r in P.RANKS.items()}
    h, a, b = names[0], names[1], names[2]
    st = lambda c, l0, l1: SimpleNamespace(card=c, l0=l0, l1=l1)  # noqa: E731
    plan = SWT._plan([(b, 0, 12), (a, 12, 25), (h, 25, 48)]) if hasattr(SWT, "_plan") else SimpleNamespace(stages=[st(b, 0, 12), st(a, 12, 25), st(h, 25, 48)])
    q, _note = LS.recut(plan)                                        # unset: the cap of 9 layers a partner card (the default cut 30 / 9 / 9)
    assert [(s.card, int(s.l0), int(s.l1)) for s in q.stages] == [(h, 0, 30), (b, 30, 39), (a, 39, 48)]
    monkeypatch.setenv(LS.CUT_ENV, f"{a}:12,{b}:12")
    q, note = LS.recut(plan)
    assert [(s.card, int(s.l0), int(s.l1)) for s in q.stages] == [(h, 0, 24), (b, 24, 36), (a, 36, 48)] and LS.CUT_ENV in note
    assert LS.stage_stream_on() and LS.stage_stream_block() == 128 and LS.stage_stream_ring_frac() == 0.5
    monkeypatch.setenv(LS.STREAM_ENV, "0")
    assert not LS.stage_stream_on()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (6) formhp-pf2b-stagegroup-1123 (87): a stage that lands experts itself runs its micro-batches in groups, layer by layer
# ---------------------------------------------------------------------------------------------------------------------------------------------

def test_6_the_host_collects_a_group_behind_while_a_stage_card_lands_experts_itself(monkeypatch):
    from flliper.srt import formhp_pf2b_exec as EX

    monkeypatch.delenv(LB.STAGE_GROUP_ENV, raising=False)
    assert LB.stage_group() == 8
    run = lambda cards: SimpleNamespace(run=SimpleNamespace(swap=SimpleNamespace(plan=SimpleNamespace(cards=cards))))  # noqa: E731
    f = EX._PassRunner._collect_behind
    assert f(run([SimpleNamespace(stream=[]), SimpleNamespace(stream=[(30, 4)])])) == 7     # a group of 8: block k is collected behind block k + 7
    assert f(run([SimpleNamespace(stream=[])])) == 1 and f(run([])) == 1 and f(SimpleNamespace(run=SimpleNamespace())) == 1   # the order of before
    monkeypatch.setenv(LB.STAGE_GROUP_ENV, "3")
    assert f(run([SimpleNamespace(stream=[(30, 4)])])) == 2
    monkeypatch.setenv(LB.STAGE_GROUP_ENV, "1")
    assert f(run([SimpleNamespace(stream=[(30, 4)])])) == 1
    # the plan keeps a group's streams lent beside the working memory (only where the stage runs groups)
    monkeypatch.delenv(LS.STREAM_WORK_ENV)
    assert LS.stage_stream_work_mib() == 384.0
    _t, _s, p = _plan((1, 2, 3), lend_min_rows=6, stream_block=3, stream_work_rows=6)        # 15 of 18 rows stay for the stage: no pool layer
    assert p.pool == [] and len(p.stream) == 24 and p.lent_rows == 18
    with pytest.raises(LB.PoolRefused, match="6 a group's streams"):
        _plan((1, 2, 3), lend_min_rows=10, stream_block=3, stream_work_rows=6)


@pytest.mark.parametrize("group", [1, 2, 3, 8])
def test_6b_a_group_runs_layer_by_layer_over_the_real_wire_with_the_results_of_the_block_order(monkeypatch, group):
    """The stage's _RealStage on rank 1 against formhp_pf2b_exec's wire helpers on rank 0 (test_formhp_pf2b_stagesvc_1109's rig), 4 micro-batches:
    the host hands over and collects ``group - 1`` blocks behind (its order in execute); the stage takes every block of a group, runs the segment
    layer by layer over them and sends every block's results. What arrives at the host -- logit rows, KV_OUT per block, STATE_OUT per request --
    is what the block order gives; nothing hangs."""
    import threading
    import types

    import test_formhp_pf2b_stagesvc_1109 as SVT
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_meta as MT
    from flliper.srt import formhp_pf2b_order as OR
    from flliper.srt import formhp_pf2b_passes as PS
    from flliper.srt import formhp_pf2b_regions as RG
    from flliper.srt import formhp_pf2b_stagesvc as SV
    from flliper.srt.formhp_pf2b_program import HandoffLayout
    from flliper.srt.layers.moe import formhp_pfcpp
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
    from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry

    formhp_pfcpp.prepare(("cpu",), wait=True)
    W, Hd, HC = 16, 2560, 4
    order = OR.order_from_plan([("5090", 0, 2), ("3080a", 2, 4)], W, 2, episode=3, max_reqs=2)
    padded, _pad_in = EX.link_segments(order.plan_segments())
    g = FormhpExchangeGeometry(host_rank=0, peers=(1, 2), hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=8,
                               prefill_sub_chunk_rows=16, buffer_depth=2, layers_per_round=48, window_bytes=1 << 22,
                               prefill_partial_bytes=4, decode_partial_bytes=4, partial_slot_bytes=4)
    ms = MultiSenderGeometry(base=g, senders=(0, 1, 2))
    fam = EX._qsa_layers(4)
    rp = RG.plan_regions(ms, padded, HandoffLayout(width=W, depth=2), ranks=OR.RANKS, tp_world=3, host=EX.HOST, kv_depth=order.kv_depth,
                         requests=order.max_reqs, qsa=fam, state_bytes=4096, kv_rows=64, kv_cell_bytes=64)
    bw = SVT._boot_pair(rp)
    attn, gdn = [3], [2]
    pools = SVT._Pools(attn, gdn, 4096, 4)
    rtp = types.SimpleNamespace(req_index_to_mamba_index_mapping=torch.arange(4), get_mamba_indices=lambda t: t.clone())
    srun = types.SimpleNamespace(req_to_token_pool=rtp)
    slots = types.SimpleNamespace(req_slot=lambda o: int(o) + 1, loc_of=lambda o, p, n: list(range(1000 * (o + 1) + p, 1000 * (o + 1) + p + n)))
    calls = []

    def fake_run_stage(runner, meta, l0, l1, x, *, first, last, layer_model=None, mrope=False):
        calls.append((int(l0), int(l1), int(meta.out_cache_loc[0])))
        for l in range(int(l0), int(l1)):
            if l == 3:
                locs = meta.out_cache_loc[: meta.spec.rows].long()
                pools.k[3][locs] = 3.0
                pools.v[3][locs] = -3.0
            if l == 2:
                for o in meta.spec.req_slots:
                    pools.st[2][0][o] += 1.0                       # layer 2's GDN state: once per micro-batch the request is in
            x = x.float().mul(2).to(x.dtype)
        return x

    monkeypatch.setattr(MT, "run_stage", fake_run_stage)
    b = SV.StageBuild(order=order, passes=PS.EpisodePasses(W, 48, episode=3, max_reqs=2), workers=[])
    wire1 = SV.StageWire(order, rp, bw[1], rank=1, tp_world=3, timeout_s=20.0)
    sg = SV._Seg(si=1, li=1, l0=2, l1=4, src=0, dst=0, attn=attn, gdn=gdn, aux=[], first=False, last=True)
    stage = SV._RealStage(b, [sg], wire1, pools, slots, {1: MT.StageMeta(W, 2)}, srun, None, hc_cols=HC * Hd, hidden=Hd, dtype=torch.bfloat16, ratio=0,
                          device=torch.device("cpu"), aux_on=False)
    stage.group = group
    bt = SVT._batch([40, 24], [0, 0], ["A", "B"])
    reqs = PS.pass_reqs_from_batch(bt)
    pb = b.passes.pass_blocks(reqs, last=True)
    host_pb = PS.EpisodePasses(W, 48, episode=3, max_reqs=2).pass_blocks(reqs, last=True)
    assert len(pb.blocks) == 4
    hp = SVT._Pools(attn, gdn, 4096, 4)
    monkeypatch.setattr(EX, "credit_index", SV.credit_index)
    wire0 = EX.Wire(order, rp, bw[0], tp_world=3, timeout_s=20.0)
    got = {"out": {}, "kv": [], "state": []}
    errors = []
    behind = max(1, group - 1)                                      # _PassRunner._collect_behind

    def collect(blk):
        sel = host_pb.logit_rows.get(blk.seq, [])
        if sel:
            y = torch.empty(len(sel), HC * Hd, dtype=torch.bfloat16)
            wire0.receiver("hand", 2, 1).take(wire0.next_use("hand", 2, "r"), len(sel), y)
            for j, (o, _r) in enumerate(sel):
                got["out"][o] = y[j].clone()
        spec = EX.payload_spec(attn, [], hp.kv_of, hp.state_of, int(blk.rows), 0, gdn_wb=False)
        n = EX.spec_bytes(spec)
        rcv = wire0.receiver("kv", 1, 1)
        buf = torch.empty(n, dtype=torch.uint8)
        SV.recv_bytes(rcv, wire0.next_use("kv", 1, "r", EX.byte_puts(n, rcv.L)), n, buf)
        got["kv"].append((blk.seq, EX.unpack_payload(buf.clone(), spec)))

    def host():
        try:
            lag = []
            for blk in host_pb.blocks:                              # the order of _PassRunner.execute
                x = torch.full((int(blk.rows), HC * Hd), float(blk.seq + 1), dtype=torch.bfloat16)
                wire0.sender("hand", 1, 1).put(wire0.next_use("hand", 1, "s"), blk.pack(), x, ids=torch.arange(int(blk.rows), dtype=torch.int32))
                lag.append(blk)
                while len(lag) > behind:
                    collect(lag.pop(0))
            while lag:
                collect(lag.pop(0))
            for _r in reqs:
                spec = EX.payload_spec([], gdn, hp.kv_of, hp.state_of, 0, 1, gdn_wb=True)
                n = EX.spec_bytes(spec)
                rcv = wire0.receiver("state", 1, 1)
                buf = torch.empty(n, dtype=torch.uint8)
                SV.recv_bytes(rcv, wire0.next_use("state", 1, "r", EX.byte_puts(n, rcv.L)), n, buf)
                got["state"].append(EX.unpack_payload(buf.clone(), spec))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def stage_run():
        try:
            stage.run(pb, reqs)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    th = [threading.Thread(target=host, daemon=True), threading.Thread(target=stage_run, daemon=True)]
    for t in th:
        t.start()
    for t in th:
        t.join(60)
    assert not any(t.is_alive() for t in th), "the pass hangs: the host waits for results of a group whose last block it has not handed over"
    assert not errors, [f"{type(e).__name__}: {e}" for e in errors]
    # the order on the stage: block by block (group 1) or every block of a group through layer 2, then through layer 3
    first_loc = [int(MT.batch_spec(blk, slots.req_slot, slots.loc_of).out_cache_loc[0]) if hasattr(MT.batch_spec(blk, slots.req_slot, slots.loc_of), "out_cache_loc")
                 else None for blk in pb.blocks]
    if group == 1:
        assert [(a, z) for a, z, _l in calls] == [(2, 4)] * 4
    else:
        want = []
        for a_ in range(0, 4, group):
            n = len(pb.blocks[a_: a_ + group])
            want += [(2, 3)] * n + [(3, 4)] * n
        assert [(a, z) for a, z, _l in calls] == want
        assert stage.clock["groups"] == -(-4 // group)
        if all(x is not None for x in first_loc):
            order_of = [first_loc.index(l_) for _a, _z, l_ in calls]
            assert order_of == [k for a_ in range(0, 4, group) for _rep in (0, 1) for k in range(a_, min(4, a_ + group))]
    # what the host got is the block order's: the logit rows of the micro-batch that holds them (x * 2 * 2), K/V per block, the state per request
    seq_of = {o: s for s, rows in host_pb.logit_rows.items() for o, _r in rows}
    for o in (0, 1):
        assert torch.all(got["out"][o].float() == 4.0 * (seq_of[o] + 1))
    assert [s for s, _p in got["kv"]] == [blk.seq for blk in host_pb.blocks]
    for _s, p in got["kv"]:
        assert torch.all(p["swing_k:3"] == 3.0) and torch.all(p["swing_v:3"] == -3.0)
    nb = {o: sum(1 for blk in host_pb.blocks for s_ in blk.segs if s_.req == o) for o in (0, 1)}
    assert torch.all(got["state"][0]["swing_ssm:2.0"] == float(nb[0])) and torch.all(got["state"][1]["swing_ssm:2.0"] == float(nb[1]))
    assert stage.clock["kv_out"] == 4 and stage.clock["state_out"] == 2


def test_6c_the_group_order_applies_only_to_one_segment_that_is_not_the_chains_first():
    from flliper.srt import formhp_pf2b_stagesvc as SV

    f = SV._RealStage._group_size
    seg = lambda first: SimpleNamespace(first=first)  # noqa: E731
    assert f(SimpleNamespace(group=8, segs=[seg(False)])) == 8
    assert f(SimpleNamespace(group=8, segs=[seg(True)])) == 1          # the chain's first segment embeds: block by block
    assert f(SimpleNamespace(group=8, segs=[seg(False), seg(False)])) == 1
    assert f(SimpleNamespace(group=1, segs=[seg(False)])) == 1 and f(SimpleNamespace(segs=[seg(False)])) == 1
    assert SV._RealStage.group == 1, "the default: block by block (the build sets a group only where the stage lands experts itself)"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (91) Z1C13: the first group of the cut 24/12/12 hung -- a card that is not the last sends a group's hand puts FIRST, the host collects at
# a group's edge only, every stage card of such an episode runs in groups


def test_91_a_card_that_is_not_the_last_sends_the_groups_hand_puts_before_what_goes_home(monkeypatch):
    import collections

    from flliper.srt import formhp_pf2b_meta as MT
    from flliper.srt import formhp_pf2b_stagesvc as SV

    calls = []

    class St:
        hc_cols, dtype, dev, aux_on, srun, lm = 4, torch.bfloat16, torch.device("cpu"), False, None, None
        clock = collections.defaultdict(float)
        metas = {1: SimpleNamespace(fill=lambda *a, **k: None)}
        slots = SimpleNamespace(req_slot=None, loc_of=None)
        wire = SimpleNamespace(receiver=lambda *a: SimpleNamespace(take=lambda *a, **k: None), next_use=lambda *a: 0)

        def _emit(self, sg, blk, pb, y, ids, caps):
            calls.append(("emit", blk.seq))

        def _emit_hand(self, sg, blk, pb, y, ids):
            calls.append(("hand", blk.seq))

        def _emit_side(self, sg, blk, caps):
            calls.append(("side", blk.seq))

    monkeypatch.setattr(MT, "run_stage", lambda runner, meta, l0, l1, x, **k: x)
    monkeypatch.setattr(MT, "batch_spec", lambda *a, **k: None)
    monkeypatch.setattr(SV, "_handoff", lambda *a: None)
    blks = [SimpleNamespace(rows=2, seq=i) for i in range(3)]
    sg = SimpleNamespace(si=1, li=1, l0=2, l1=4, src=0, aux=[], last=False)
    SV._RealStage._group(St(), sg, blks, None)
    assert calls == [("hand", 0), ("hand", 1), ("hand", 2), ("side", 0), ("side", 1), ("side", 2)]
    calls.clear()
    sg.last = True                                      # the last segment: [rows, K/V, aux] block by block, the order the host collects in
    SV._RealStage._group(St(), sg, blks, None)
    assert calls == [("emit", 0), ("emit", 1), ("emit", 2)]
    # _emit itself = hand, then home (the block-by-block order of before)
    calls.clear()
    SV._RealStage._emit(SimpleNamespace(_emit_hand=lambda *a: calls.append("hand"), _emit_side=lambda *a: calls.append("side")), sg, blks[0], None, None, None, {})
    assert calls == ["hand", "side"]
    assert SV.StageBuild(order=None, passes=None, workers=[]).group_episode is False


def test_91_the_host_collects_at_a_groups_edge_only(monkeypatch):
    import contextlib

    from flliper.srt import formhp_pf2b_exec as EX

    ev = []

    class R:
        run = SimpleNamespace(owner=None)
        _collect_group = EX._PassRunner._collect_group
        _execute = EX._PassRunner._execute

        def __init__(self, n, group, piece=0):
            self.pb = SimpleNamespace(blocks=[SimpleNamespace(seq=i) for i in range(n)])
            self._g, self._p = group, piece

        def _first_appearance(self):
            pass

        def _pieces(self):
            b = list(self.pb.blocks)
            return [b] if not self._p else [b[i: i + self._p] for i in range(0, len(b), self._p)]

        def _collect_behind(self):
            return max(1, self._g - 1)

        def _host_layerwise(self, piece=None):
            ev.append("lw")
            return None

        @contextlib.contextmanager
        def _handover(self):
            @contextlib.contextmanager
            def beside(_x):
                yield

            yield beside

        def _block(self, blk, a):
            ev.append(f"h{blk.seq}")

        def _collect(self, blk):
            ev.append(f"c{blk.seq}")

        def _stage_verdicts(self):        # (166d) the host reads the stage cards' verdicts before its state comes home: none here
            return None

        def _state_home(self):
            pass

        def _track_home(self):
            pass

        def _logits(self):
            return "L"

    monkeypatch.setattr(EX, "_note_aux_row", lambda s: None)
    monkeypatch.setattr(EX, "_aux_pieces_for", lambda s, p: None)
    assert EX._PassRunner.execute(R(5, 3)) == "L"                      # groups of 3: nothing is collected between the hand-overs of a group
    assert ev == ["lw", "h0", "h1", "h2", "c0", "c1", "c2", "h3", "h4", "c3", "c4"]
    ev.clear()
    EX._PassRunner.execute(R(3, 1))                                    # no group: one block behind, the order of before
    assert ev == ["lw", "h0", "h1", "c0", "h2", "c1", "c2"]
    ev.clear()
    EX._PassRunner.execute(R(6, 4, piece=2))                           # pieces of 2 blocks, groups of 4: the host computes piece 3 BEFORE it collects group 1
    assert ev == ["lw", "h0", "h1", "lw", "h2", "h3", "lw", "c0", "c1", "c2", "c3", "h4", "h5", "c4", "c5"]
    ev.clear()
    EX._PassRunner.execute(R(4, 1, piece=2))
    assert ev == ["lw", "h0", "h1", "c0", "lw", "h2", "c1", "h3", "c2", "c3"]
    # G of the host = the stage cards' setting; a plan without a streaming card has no group
    monkeypatch.delenv(LB.STAGE_GROUP_ENV, raising=False)
    run = lambda cards: SimpleNamespace(run=SimpleNamespace(swap=SimpleNamespace(plan=SimpleNamespace(cards=cards))))  # noqa: E731
    g = lambda cards: EX._PassRunner._collect_group(SimpleNamespace(_collect_behind=lambda: EX._PassRunner._collect_behind(run(cards))))  # noqa: E731
    assert g([SimpleNamespace(stream=[]), SimpleNamespace(stream=[(30, 4)])]) == 8 and g([SimpleNamespace(stream=[])]) == 0
    assert EX._plan_streams(SimpleNamespace(plan=SimpleNamespace(cards=[SimpleNamespace(stream=[], stream_at=[(30, 4, 0)])]))) is True
    assert EX._plan_streams(SimpleNamespace(plan=SimpleNamespace(cards=[SimpleNamespace(stream=[])]))) is False and EX._plan_streams(None) is False


def test_91_every_stage_card_of_a_grouped_episode_gets_the_stream_section(monkeypatch):
    from flliper.srt import formhp_pf2b_exec as EX

    buf = LB.pack_stream([], 7, 0, 0)                                  # the EMPTY section: "the episode runs in groups, this card lands nothing itself"
    assert len(buf) == LB._SH.size
    src = open(EX.__file__).read()
    assert "if items or _plan_streams(swap):" in src
