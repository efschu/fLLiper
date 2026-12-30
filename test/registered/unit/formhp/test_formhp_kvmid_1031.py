# SPDX-License-Identifier: Apache-2.0
"""formhp-kvmid-1031: the KV elastic takes the fields that sit INSIDE a bigger saver allocation ("mid-segment") and the ones under two
granules ("small") -- CPU only.

AWQ boot a1152642b4 (31.10.): 125 of 288 fields elastic. After formhp-kvgrp-1031 (a field with live slack behind it) two classes
stayed whole: ``small`` (under 2 granules, z2 ~3.3 MB) and ``mid-segment`` (s2 / z13 in the free rest of a shared 20 MiB segment,
``spans.info(ptr)`` None). Pinned here:

  * the lattice of one field at offset 0 is bit for bit the one before (``_alloc_spans`` == the old ``_arena_spans``): NVFP4 and every
    field that starts its own saver allocation plan exactly as before;
  * two fields in one segment are re-mapped by ONE saver call (one plan per allocation), every live byte of the segment (the
    fields, the foreign live blocks) comes back after the re-map, and a later row cut unmaps whole granules INSIDE the fields only
    -- never a foreign live block, never the free hole (the allocator may hand it out);
  * a refused re-map restores every byte and names the field; ``FLLIPER_FORMHP_KV_MID_KEEP=0`` is the old behaviour;
  * a grouped arena (``group_alloc``: fields at granule offsets, the padding behind each owned) makes a field under 2 granules elastic
    (the granule that holds its tail and its padding goes with the rows); ``group_layout`` / ``group_views`` give the shapes and bytes ``torch.empty`` gives; the NVFP4 field set is unchanged.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt.pdflip import d_seat_vram as V
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

G = 4096


def _legacy_arena_spans(geom, rows_on, granule):
    """The single-field lattice as it stood before formhp-kvmid-1031 (formhp_kv_elastic._arena_spans, 31.10. 14:23)."""
    g = int(granule)
    alloc, rb, rows = int(geom.alloc_bytes), int(geom.row_bytes), int(geom.rows_max)
    tb = rows * rb
    end = alloc if int(rows_on) >= rows else min(alloc, V.align_up(int(rows_on) * rb, g))
    ranges = [(0, end)]
    if alloc > tb and int(rows_on) < rows:
        ranges.append((V.align_down(tb, g), alloc))
    cuts = [min(alloc, V.align_up(c * rb, g)) for c in range(1, rows)] + ([V.align_down(tb, g)] if alloc > tb else [])
    return V.split_at(V._coalesce(ranges), cuts)


def test_single_field_lattice_is_the_old_one_for_every_geometry():
    n = 0
    for g in (G, 2 << 20):
        for rows in (1, 2, 5, 6, 48):
            for rb in (1, 777, g // 3, g, 2 * g + 5, 3 * g, 5 * g + 123):
                tb = rows * rb
                for extra in (0, 1, 511, g // 2, g, 3 * g + 7):
                    alloc = V.align_up(tb, g) + extra if extra else V.align_up(tb, g)
                    geom = V.RowTensorGeom("f", rows, rows, rb, alloc)
                    for r in range(0, rows + 2):
                        assert ke._arena_spans(geom, r, g) == _legacy_arena_spans(geom, r, g), (g, rows, rb, alloc, r)
                        n += 1
    assert n > 1000


# --------------------------------------------------------------------------------------------------------------------------
# a shared segment: [live foreign][F1][free hole][F2][live foreign][free rest], one saver allocation of 20 granules
# --------------------------------------------------------------------------------------------------------------------------
class ZeroingSpans:
    """tms_set_spans: every byte of the allocation is fresh (zero) after a re-map. ``fail`` = ptrs whose re-map is refused."""

    available = True

    def __init__(self, sizes, flats, fail=()):
        self.sizes, self.flats, self.fail, self.calls = sizes, flats, set(fail), []

    def info(self, ptr):
        n = self.sizes.get(int(ptr))
        return None if n is None else V.AllocInfo(size=n, mapped=n, planned=n, active=True)

    def set_spans(self, ptr, spans, now):
        self.calls.append((int(ptr), tuple(spans)))
        self.flats[int(ptr)].zero_()
        if int(ptr) in self.fail and tuple(spans) != ((0, self.sizes[int(ptr)]),):
            return 2
        return 0


ROWS = 6
RB = G  # one granule per row
F1_OFF, F2_OFF = 2 * G + 512, 10 * G + 256
X1 = (0, 2 * G + 512)                        # live foreign block before F1
HOLE = (F1_OFF + ROWS * RB, 3 * G - 512 - 0)  # free hole (filled below)
SEG = 20 * G


def _seg_world(seed=7, with_w13=True):
    gen = torch.Generator().manual_seed(seed)
    flat = torch.randint(0, 256, (SEG,), dtype=torch.uint8, generator=gen)
    f1_end = F1_OFF + ROWS * RB
    f2_end = F2_OFF + ROWS * RB
    hole = (f1_end, F2_OFF - f1_end)             # free: between the two fields
    x2 = (f2_end, 700)                           # a live foreign block right behind F2
    rest = (f2_end + 700, SEG - f2_end - 700)    # free rest
    blocks = [{"size": X1[1], "state": "active_allocated"},
              {"size": ROWS * RB, "state": "active_allocated"},
              {"size": hole[1], "state": "inactive"},
              {"size": ROWS * RB, "state": "active_allocated"},
              {"size": x2[1], "state": "active_allocated"},
              {"size": rest[1], "state": "inactive"}]
    assert sum(b["size"] for b in blocks) == SEG
    p = int(flat.data_ptr())
    f1 = flat[F1_OFF:f1_end].view(ROWS, RB)
    f2 = flat[F2_OFF:f2_end].view(ROWS, RB)
    big_rows = ROWS * 2 * G
    big = torch.randint(0, 256, (big_rows,), dtype=torch.uint8, generator=gen)  # starts its own allocation, no slack
    mod = types.SimpleNamespace(w13_weight_packed=torch.nn.Parameter(big.view(ROWS, -1), requires_grad=False),
                                w2_weight_scale=torch.nn.Parameter(f1, requires_grad=False),
                                w2_weight_zero_point=torch.nn.Parameter(f2, requires_grad=False))
    pb = int(big.data_ptr())
    sizes = {p: SEG, pb: big_rows}
    flats = {p: flat, pb: big}
    segs = {p: {"address": p, "total_size": SEG, "blocks": blocks},
            pb: {"address": pb, "total_size": big_rows, "blocks": [{"size": big_rows, "state": "active_allocated"}]}}
    live = [(0, X1[1]), (F1_OFF, ROWS * RB), (F2_OFF, ROWS * RB), x2]
    return mod, flat, p, sizes, flats, segs, live, hole


def _intact(flat, snap, live):
    return all(torch.equal(flat[o:o + n], snap[o:o + n]) for o, n in live)


def test_two_fields_in_one_segment_are_remapped_by_one_call_and_every_live_byte_comes_back():
    mod, flat, p, sizes, flats, segs, live, hole = _seg_world()
    snap = flat.clone()
    want = (mod.w2_weight_scale.data.clone(), mod.w2_weight_zero_point.data.clone())
    spans = ZeroingSpans(sizes, flats)
    arena = ke.ArenaRows.relattice([(0, mod)], spans=spans, granule=G, segments=segs)
    by = {t.name: t for t in arena.tensors}
    assert by["w2_weight_scale"].elastic and by["w2_weight_scale"].why == "mid-kept", [(t.name, t.why) for t in arena.tensors]
    assert by["w2_weight_zero_point"].elastic and by["w2_weight_zero_point"].why == "mid-kept"
    assert by["w2_weight_scale"].off == F1_OFF and by["w2_weight_zero_point"].off == F2_OFF
    seg_calls = [c for c in spans.calls if c[0] == p]
    assert len(seg_calls) == 1                                          # ONE plan per allocation
    assert torch.equal(mod.w2_weight_scale.data, want[0]) and torch.equal(mod.w2_weight_zero_point.data, want[1])
    assert _intact(flat, snap, live)                                    # the fields AND the foreign live blocks
    assert int(mod.w2_weight_scale.data_ptr()) == p + F1_OFF            # in place
    c = arena.census()
    assert "mid_kept=2" in c and "allocations=2" in c, c


def test_row_cut_unmaps_whole_granules_inside_the_fields_only():
    mod, flat, p, sizes, flats, segs, live, hole = _seg_world()
    spans = ZeroingSpans(sizes, flats)
    arena = ke.ArenaRows.relattice([(0, mod)], spans=spans, granule=G, segments=segs)
    assert arena.freed(ROWS) == 0
    assert arena.freed(2) > 0
    assert arena.set_rows(2) == 0
    plan = [c for c in spans.calls if c[0] == p][-1][1]
    mapped = [(a, b) for a, b in plan]
    gaps, cur = [], 0
    for a, b in mapped:
        if a > cur:
            gaps.append((cur, a))
        cur = b
    if cur < SEG:
        gaps.append((cur, SEG))
    assert gaps
    ext = [(F1_OFF, F1_OFF + ROWS * RB), (F2_OFF, F2_OFF + ROWS * RB)]
    for a, b in gaps:
        assert a % G == 0 and b % G == 0                                      # whole granules
        assert any(lo <= a and b <= hi for lo, hi in ext), (a, b)            # inside one field: no foreign byte, no free hole
    # the mapped total moved by exactly what the plan unmapped; its absolute value is the bytes of the arena fields (the foreign
    # tenants and the free hole of the shared segment are not counted: room-copy / chunk-fit divide it per slot)
    assert arena.mapped(ROWS) - arena.mapped(2) == sum(b - a for a, b in gaps) + sum(
        V.span_bytes(arena._plan(s, ms, ROWS)) - V.span_bytes(arena._plan(s, ms, 2)) for b_, s, ms in arena._allocs if b_ != p)
    assert arena.mapped(ROWS) == 2 * ROWS * RB + ROWS * 2 * G
    # rows come back: the plan maps everything again (extents wholly inside the plan keep their bytes)
    assert arena.set_rows(ROWS) == 0
    assert [c for c in spans.calls if c[0] == p][-1][1] == tuple(
        arena._plan(SEG, [t for t in arena.tensors if t.ptr - t.off == p], ROWS))


def test_refused_remap_restores_every_byte_and_names_the_field():
    mod, flat, p, sizes, flats, segs, live, hole = _seg_world()
    snap = flat.clone()
    want = (mod.w2_weight_scale.data.clone(), mod.w2_weight_zero_point.data.clone())
    spans = ZeroingSpans(sizes, flats, fail={p})
    arena = ke.ArenaRows.relattice([(0, mod)], spans=spans, granule=G, segments=segs)
    assert any(t.why == ke.WHY_RC for t in arena.tensors) and "tms_set_spans rc=2 on w2_weight_scale" in arena.reason
    assert torch.equal(mod.w2_weight_scale.data, want[0]) and torch.equal(mod.w2_weight_zero_point.data, want[1])
    assert _intact(flat, snap, live)


def test_kill_switch_and_unknown_segment_keep_the_old_behaviour(monkeypatch):
    mod, flat, p, sizes, flats, segs, live, hole = _seg_world()
    monkeypatch.setenv("FLLIPER_FORMHP_KV_MID_KEEP", "0")
    arena = ke.ArenaRows.relattice([(0, mod)], spans=ZeroingSpans(sizes, flats), granule=G, segments=segs)
    assert {t.name: t.why for t in arena.tensors}["w2_weight_scale"] == ke.WHY_MID
    monkeypatch.delenv("FLLIPER_FORMHP_KV_MID_KEEP")
    # a snapshot that does not tile the saver's allocation: whole, named
    bad = {**segs, p: {**segs[p], "total_size": SEG + G}}
    arena = ke.ArenaRows.relattice([(0, mod)], spans=ZeroingSpans(sizes, flats), granule=G, segments=bad)
    assert {t.name: t.why for t in arena.tensors}["w2_weight_scale"] == ke.WHY_MID
    arena = ke.ArenaRows.relattice([(0, mod)], spans=ZeroingSpans(sizes, flats), granule=G, segments={})
    assert {t.name: t.why for t in arena.tensors}["w2_weight_zero_point"] == ke.WHY_MID


# --------------------------------------------------------------------------------------------------------------------------
# the grouped arena (group_alloc): fields at granule offsets, the allocation holds fields and padding only
# --------------------------------------------------------------------------------------------------------------------------
def _group_world():
    rows = 6
    rb = G // 4 + 0                      # 1 KiB rows: a field of 6 KiB = 1.5 granules -> UNDER two granules
    specs = [("w2_weight_scale", (rows, rb), torch.uint8),
             ("w2_weight_zero_point", (rows, rb), torch.uint8),
             ("w13_weight_scale", (rows, 3 * rb), torch.uint8)]  # 18 KiB
    offs, end = {}, 0
    for a, shape, dt in specs:
        nb = ke.spec_bytes(shape, dt)
        offs[a] = (end, nb)
        end += V.align_up(nb, G)
    total = V.align_up(end, G)
    gen = torch.Generator().manual_seed(3)
    buf = torch.randint(0, 256, (total,), dtype=torch.uint8, generator=gen)
    views = ke.group_views(buf, specs, offs)
    mod = types.SimpleNamespace(**{a: torch.nn.Parameter(v, requires_grad=False) for a, v in views.items()})
    mod._formhp_kv_group = {"base": int(buf.data_ptr()), "size": total, "fields": dict(offs)}
    return mod, buf, specs, offs, total


def test_grouped_arena_makes_a_field_under_two_granules_elastic_and_never_maps_its_padding():
    mod, buf, specs, offs, total = _group_world()
    # field 0 is 6144 B (1.5 granules) at offset 0 with a 2048 B pad: pageable 2 granules thanks to the owned padding
    assert ke.spec_bytes(specs[0][1], specs[0][2]) < 2 * G
    snap = buf.clone()
    p = int(buf.data_ptr())
    spans = ZeroingSpans({p: total}, {p: buf})
    arena = ke.ArenaRows.relattice([(0, mod)], spans=spans, granule=G, segments={})
    assert all(t.elastic and t.why == "grouped" for t in arena.tensors), [(t.name, t.why) for t in arena.tensors]
    assert len(arena._allocs) == 1 and len(spans.calls) == 1
    for a, (o, n) in offs.items():
        assert torch.equal(buf[o:o + n], snap[o:o + n])                      # every field byte back
    assert arena.mapped(arena.slots_boot) == total                           # all rows: everything mapped
    # field 0 is 6144 B at offset 0 with 2048 B of owned padding behind it: its 2nd granule [4096, 8192) holds the rows 4..5 and
    # the padding, so it goes when only 4 rows stay -- as a shared-segment tenant (no padding of its own) it could free nothing
    arena.set_rows(4)
    plan = spans.calls[-1][1]
    assert all(b <= 4096 or a >= 8192 for a, b in plan)                      # [4096, 8192) is unmapped
    assert arena.freed(4) >= G
    legacy_like = V.RowTensorGeom("f", 6, 6, G // 4, total)           # the same field with no padding of its own: nothing to free
    assert V.span_bytes(ke._arena_spans(legacy_like, 4, G)) == total


def test_group_layout_and_views_give_what_torch_empty_gives():
    specs = [("a", (5, 7, 9), torch.bfloat16), ("b", (5, 3, 11), torch.int32), ("c", (4, 1), torch.float32)]
    g = 2 << 20
    assert ke.group_layout(specs, g) is None                     # under 10 MiB: no own segment, the stock path
    big = [("a", (48, 60, 2048), torch.bfloat16), ("b", (48, 60, 256), torch.int32)]
    offs, total = ke.group_layout(big, g)
    assert total % (2 << 20) == 0 and total >= ke.OWN_SEGMENT_MIN_BYTES
    assert all(o % g == 0 for o, _n in offs.values())
    assert offs["b"][0] == V.align_up(ke.spec_bytes(big[0][1], big[0][2]), g)
    buf = torch.empty(total, dtype=torch.uint8)
    v = ke.group_views(buf, big, offs)
    for a, shape, dt in big:
        ref = torch.empty(shape, dtype=dt)
        assert v[a].shape == ref.shape and v[a].dtype == ref.dtype and v[a].is_contiguous()
        assert int(v[a].data_ptr()) == int(buf.data_ptr()) + offs[a][0]


def test_group_alloc_is_off_without_the_armed_cuda_host(monkeypatch):
    lay = types.SimpleNamespace(_formhp_tier_module=True)
    specs = [("a", (48, 60, 2048), torch.bfloat16), ("b", (48, 60, 256), torch.int32)]
    assert ke.group_alloc(lay, specs) is None and not hasattr(lay, "_formhp_kv_group")   # no CUDA here
    monkeypatch.setenv("FLLIPER_FORMHP_KV_GROUP", "0")
    assert ke.group_alloc(lay, specs) is None
    assert ke.group_alloc(types.SimpleNamespace(), specs) is None                        # not a tier module


def test_nvfp4_field_set_is_unchanged_and_hint_of_a_replaced_tensor_is_ignored():
    nv = types.SimpleNamespace(**{a: torch.zeros(4, 2, dtype=torch.int32) for _s, a in ke.ARENA_FIELDS},
                               w13_weight_scale_2=torch.zeros(4))
    assert ke._arena_fields_of(nv) == (ke.ARENA_FIELDS, True)
    assert [s for s, _a in ke.ARENA_FIELDS] == ["w13", "w2", "s13", "s2"]
    hint = {"base": 1000, "size": 8192, "fields": {"x": (0, 100), "y": (4096, 100)}}
    assert ke._hinted(hint, "x", 1000, 100) == (1000, 0, 3996)
    assert ke._hinted(hint, "y", 5096, 100) == (1000, 4096, 4096 - 100)
    assert ke._hinted(hint, "x", 1001, 100) is None and ke._hinted(hint, "x", 1000, 99) is None
    assert ke._hinted(None, "x", 1000, 100) is None
