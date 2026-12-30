# SPDX-License-Identifier: Apache-2.0
"""formhp-generic-1031: the swap cascade's payload codec takes ANY expert format's arena (byte rows), CPU only.

* A uniform model (NVFP4 / INT4 ...) keeps exactly one codec: ``from_blocks`` == ``from_block`` of the first layer (same
  fields, offsets, nbytes) -- the mailbox layout is byte-identical to before.
* A GGUF arena (w13 / w2 / tt, uint8 ggml rows, per-layer types) is no longer refused; layers of different slot shapes get a
  TABLE codec: one shared slot stride (the largest layer), each layer packs / lands at its own offsets, a run may mix layers.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

import pytest
import torch

from flliper.srt.expfmt.formats import gguf as fg
from flliper.srt.expfmt.formats import gguf_types as gt
from flliper.srt.expfmt.kernel_impl import gguf_arena as ga
from flliper.srt.layers.moe import formhp_swap_cascade as sc

H, I = 512, 256
# per-layer (gate, up, down) ggml types -- IQ3_S / IQ4_XS / Q8_0 mixed as the IQ4_XS UD checkpoint does
TYPES = {0: (21, 21, 20), 1: (23, 23, 8), 2: (21, 21, 8)}


def _proj(t, r, c, g):
    codes = torch.randint(0, 256, (r, gt.row_bytes(t, c)), dtype=torch.uint8, generator=g)
    return fg._projection(codes, t)


def _gguf_blocks(n_exp=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {l: ga.block_from_projections([(_proj(tg, I, H, g), _proj(tu, I, H, g), _proj(td, H, I, g))
                                          for _ in range(n_exp)])
            for l, (tg, tu, td) in TYPES.items()}


def _empty_like(blocks):
    out = {}
    for l, b in blocks.items():
        nb = ga.GgufArenaBlock(w2=torch.zeros_like(b.w2), t1=b.t1, t3=b.t3, t2=b.t2, w13=torch.zeros_like(b.w13))
        nb.tt.zero_()
        out[l] = nb
    return out


def _marlin_ns(n_exp=4, seed=0):
    g = torch.Generator().manual_seed(seed)

    def r(*s, dt=torch.int32):
        return torch.randint(0, 100, s, generator=g).to(dt)

    return types.SimpleNamespace(w13=r(n_exp, 32, 128), w2=r(n_exp, 16, 256), s13=r(n_exp, 4, 512, dt=torch.uint8),
                                 s2=r(n_exp, 2, 512, dt=torch.uint8), gs13=r(n_exp, 1, dt=torch.bfloat16),
                                 gs2=r(n_exp, 1, dt=torch.bfloat16), gs13_f32=None, gs2_f32=None)


def test_uniform_model_keeps_the_single_codec_layout():
    blocks = {l: _marlin_ns(seed=l) for l in range(3)}
    one = sc.MarlinPayloadCodec.from_block(blocks[0])
    many = sc.MarlinPayloadCodec.from_blocks(blocks)
    assert not many.layered
    assert many.fields == one.fields == sc.MARLIN_FIELDS
    assert many.offsets == one.offsets and many.nbytes == one.nbytes and many.exact_off == one.exact_off
    assert many.for_layer(2) is many


def test_gguf_arena_is_not_refused_and_keeps_its_fields():
    b = _gguf_blocks()[1]
    c = sc.MarlinPayloadCodec.from_block(b)
    assert c.fields == ("w13", "w2", "tt")
    assert c.shapes["tt"] == ((3,), torch.int32)


def test_gguf_table_codec_shares_the_largest_stride():
    blocks = _gguf_blocks()
    t = sc.MarlinPayloadCodec.from_blocks(blocks)
    assert t.layered
    sizes = {l: sc.MarlinPayloadCodec.from_block(b).nbytes for l, b in blocks.items()}
    assert t.nbytes == max(sizes.values())
    for l in blocks:
        c = t.for_layer(l)
        assert not c.layered and c.nbytes == t.nbytes
        assert c.shapes["w13"][0] == tuple(blocks[l].w13.shape[1:])
        assert t.of_block(blocks[l]) is c


def test_mailbox_put_get_roundtrip_per_layer():
    blocks = _gguf_blocks()
    t = sc.MarlinPayloadCodec.from_blocks(blocks)
    mb = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(t, 4), dtype=torch.uint8), t, 4)
    for k, l in enumerate(blocks):
        mb.put(0, sc.DOWN, k, job=7, layer=l, expert=k, fields=sc.block_read(blocks[l], k), exact=sc.block_exact(blocks[l], k))
    for k, l in enumerate(blocks):
        got, ex = mb.get(0, sc.DOWN, k, job=7, layer=l, expert=k)
        for f in blocks[l].fields():
            assert torch.equal(got[f], getattr(blocks[l], f)[k:k + 1]), (l, f)


def test_mixed_layer_run_packs_and_lands_bit_exact():
    blocks = _gguf_blocks(seed=3)
    t = sc.MarlinPayloadCodec.from_blocks(blocks)
    stride = sc._align(sc._HDR_BYTES + t.nbytes, sc._SLOT_ALIGN)
    items = [(blocks[0], 1, 0), (blocks[1], 3, 1), (blocks[2], 0, 2), (blocks[1], 2, 3)]
    rows = torch.zeros((len(items), stride), dtype=torch.uint8)
    sc.pack_rows_multi(t, items, rows)
    dst = _empty_like(blocks)
    sc.scatter_rows_multi(t, [(dst[l], a, j) for (blk, a, j), l in zip(items, (0, 1, 2, 1))], rows)
    for (blk, a, _j), l in zip(items, (0, 1, 2, 1)):
        for f in blk.fields():
            assert torch.equal(getattr(dst[l], f)[a], getattr(blk, f)[a]), (l, a, f)


def test_stacked_fields_pick_their_layer_codec():
    blocks = _gguf_blocks(seed=5)
    t = sc.MarlinPayloadCodec.from_blocks(blocks)
    stride = sc._align(sc._HDR_BYTES + t.nbytes, sc._SLOT_ALIGN)
    b = blocks[2]
    fields = {f: getattr(b, f)[:3].contiguous() for f in b.fields()}
    rows = torch.zeros((3, stride), dtype=torch.uint8)
    sc.pack_fields_rows(t, fields, torch.full((3, 2), float("nan")), rows)
    v = sc.payload_views(t.for_layer(2), rows, sc._HDR_BYTES)
    for f in b.fields():
        assert torch.equal(v[f], fields[f]), f


def test_fields_of_no_layer_are_named():
    t = sc.MarlinPayloadCodec.from_blocks(_gguf_blocks())
    with pytest.raises(sc.FormhpControlError, match="fit no layer codec"):
        t.match({"w13": torch.zeros((1, 7, 9), dtype=torch.uint8), "w2": torch.zeros((1, 3), dtype=torch.uint8),
                 "tt": torch.zeros((1, 3), dtype=torch.int32)})


@pytest.mark.parametrize("types_", [(21, 21, 20), (23, 23, 8), (21, 23, 8)])
def test_gguf_cpu_row_shapes_match_the_rows_the_tier_builds(types_):
    # formhp-generic-1031: the KV-elastic reserve rows are cut per layer by the format's geometry (one geometry for every
    # layer misaddressed the reserve rows of a layer with other ggml types)
    tg, tu, td = types_
    old = dict(fg._BOOT)
    fg._BOOT.update(types={0: types_}, geometry=(H, I))
    from flliper.srt.expfmt.kernel_impl.gguf_cpu import rows_from_projections

    g = torch.Generator().manual_seed(1)
    rows = rows_from_projections(_proj(tg, I, H, g), _proj(tu, I, H, g), _proj(td, H, I, g))
    ops = __import__("flliper.srt.expfmt.entry", fromlist=["FORMATS"]).FORMATS["gguf"].ops
    try:
        gu, dn = ops.cpu_row_shapes(0)
    finally:
        fg._BOOT.clear()
        fg._BOOT.update(old)
    assert tuple(gu) == tuple(rows.gu.shape) and tuple(dn) == tuple(rows.down.shape)


def test_reserve_rows_take_each_layers_own_geometry():
    from flliper.srt import formhp_kv_elastic as ke

    a = types.SimpleNamespace(gu=torch.zeros(4, 10, dtype=torch.uint8), down=torch.zeros(3, 7, dtype=torch.uint8))
    b = types.SimpleNamespace(gu=torch.zeros(4, 12, dtype=torch.uint8), down=torch.zeros(3, 9, dtype=torch.uint8))
    arenas = {0: [a], 1: [b], 2: []}
    assert ke._layer_row_shapes(arenas, 1, a) == ((4, 12), (3, 9))
    assert ke._layer_row_shapes(arenas, 0, b) == ((4, 10), (3, 7))


def test_relattice_fields_of_any_format_module():
    # formhp-generic-1031 (conformance gate R8): a ct int4 / AWQ / GPTQ-act_order module joins with EVERY per-expert tensor,
    # the main weight named w13 / w2 like Marlin and GGUF; NVFP4 keeps exactly ARENA_FIELDS
    from flliper.srt import formhp_kv_elastic as ke

    z = lambda *s: torch.zeros(*s, dtype=torch.int32)  # noqa: E731
    awq = types.SimpleNamespace(w13_weight_packed=z(4, 8, 16), w2_weight_packed=z(4, 8, 8), w13_weight_scale=z(4, 2, 16),
                                w2_weight_scale=z(4, 2, 8), w13_weight_zero_point=z(4, 2, 2), w2_weight_zero_point=z(4, 2, 1),
                                w13_weight_g_idx=z(4, 64), w2_weight_g_idx=z(4, 32), w13_global=z(1, 3))
    fields, el = ke._arena_fields_of(awq)
    names = [s for s, _a in fields]
    assert el and names[:2] == ["w13", "w2"] and "w13_weight_zero_point" in names and "w13_weight_g_idx" in names
    assert "w13_global" not in names  # not per expert (first dim != slots)
    nv = types.SimpleNamespace(**{a: z(4, 2) for _s, a in ke.ARENA_FIELDS}, w13_weight_scale_2=z(4))
    assert ke._arena_fields_of(nv) == (ke.ARENA_FIELDS, True)


def test_stacked_conversion_groups_rows_by_geometry():
    # formhp-generic-1031 (formb223 FORMHP-SWAP DISABLED in cpu_to_marlin_stacked: 'Expected size 1360 but got size 1100'): a
    # flip job's CPU batch spans layers of different ggml types -> one stacked conversion per row geometry
    old = dict(fg._BOOT)
    fg._BOOT.update(types=dict(TYPES), geometry=(H, I))
    from flliper.srt.expfmt.kernel_impl.gguf_cpu import rows_from_projections

    g = torch.Generator().manual_seed(2)
    try:
        rows = [rows_from_projections(_proj(tg, I, H, g), _proj(tu, I, H, g), _proj(td, H, I, g))
                for (tg, tu, td) in (TYPES[0], TYPES[1], TYPES[0], TYPES[2], TYPES[1])]
    finally:
        fg._BOOT.clear()
        fg._BOOT.update(old)
    assert sc.row_shape_groups(rows) == [[0, 2], [1], [3], [4]] or sc.row_shape_groups(rows) == [[0, 2], [1, 4], [3]]
    for grp in sc.row_shape_groups(rows):
        assert len({(tuple(rows[i].gu.shape), tuple(rows[i].down.shape)) for i in grp}) == 1
    uni = [types.SimpleNamespace(gu=torch.zeros(4, 8), down=torch.zeros(2, 8)) for _ in range(3)]
    assert sc.row_shape_groups(uni) == [[0, 1, 2]]  # a uniform format: one group, the path as before


def test_reserve_rows_never_share_a_page():
    # formhp-generic-1031 (formb224 COLDSTREAM FIRST FAILING row 65 gu ... pinned=1 src=type1 -> CUDA invalid argument): GGUF
    # rows are not whole pages; a row sharing a page with its neighbour got cudaHostRegister 712 and its copy ran past the
    # neighbour's registration. Every reserve row now starts on a page and its pin span touches no neighbour.
    import numpy as np

    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import ExpertGGML

    assert ke._row_stride(2304000, 460800) == 2764800  # NVFP4 row: 675 whole pages, stride unchanged
    assert ke._row_stride(1408000, 480000) % 4096 == 0
    gu, dn = (2, 1100), (1, 1360)  # 2200 + 1360 B: well below one page, never page-aligned
    tier = np.array([ke.TIER_HOST] * 3 + [ke.TIER_CPU], np.uint8)
    slot = np.array([0, 1, 2, -1], np.int16)
    row = np.array([-1, -1, -1, 0], np.int32)
    tables = types.SimpleNamespace(tier_of=tier[None], slot_of=slot[None], cpu_row=row[None], num_layers=1)
    cpu = {0: [ExpertGGML(torch.ones(gu, dtype=torch.uint8), torch.ones(dn, dtype=torch.uint8), 1.0, 1.0, 1.0)]}
    ke.append_reserve_rows(cpu, tables)
    res = [e for e in cpu[0] if getattr(e, "_reserve", False)]
    assert len(res) >= 2
    spans = [sc._row_span(e) for e in res]
    for (a, n), e in zip(spans, res):
        assert a == e.gu.data_ptr() and a % 4096 == 0
    for (a0, n0), (a1, _n1) in zip(spans, spans[1:]):
        assert a0 + n0 <= a1  # page-rounded pin spans of neighbours never overlap
