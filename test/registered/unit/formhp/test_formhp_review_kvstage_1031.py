# SPDX-License-Identifier: Apache-2.0
"""formhp-review-1031: every live byte of a saver allocation survives ``ArenaRows.relattice`` -- CPU only.

Review of formhp-kvgrp / formhp-kvmid (31.10.): ``tms_set_spans`` hands every byte of the re-mapped allocation back FRESH (zero), so
relattice stages whatever lives in the allocation and puts it back. Two holes let a live byte be zeroed silently:

  1. a ``group_alloc`` allocation holds a field that is too small to be re-mapped (``small``, a non-candidate) next to one that is:
     only the candidates were staged, the small field (group scales / zero points of a small model) came back as zeros;
  2. the group buffer landed at the START of a bigger saver allocation (the caching allocator split a cached free segment): the
     first field takes the ``own`` path whose slack check sees only the FREE rest behind the buffer, the other group fields are
     live bytes inside the buffer's own block and were not staged either.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt.pdflip import d_seat_vram as V
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

G = 4096


class ZeroingSpans:
    available = True

    def __init__(self, sizes, flats):
        self.sizes, self.flats, self.calls = sizes, flats, []

    def info(self, ptr):
        n = self.sizes.get(int(ptr))
        return None if n is None else V.AllocInfo(size=n, mapped=n, planned=n, active=True)

    def set_spans(self, ptr, spans, now):
        self.calls.append((int(ptr), tuple(spans)))
        self.flats[int(ptr)].zero_()
        return 0


def _group(total_alloc):
    """[A: 3 granules, rows 6 -> a candidate][B: 600 B, under one granule -> small, NOT a candidate] in a group buffer of 4 granules
    that sits in a saver allocation of ``total_alloc`` bytes."""
    gen = torch.Generator().manual_seed(11)
    flat = torch.randint(1, 256, (total_alloc,), dtype=torch.uint8, generator=gen)
    specs = [("w2_weight_scale", (6, G // 2), torch.uint8), ("w2_weight_zero_point", (6, 100), torch.uint8)]
    offs, end = {}, 0
    for a, shape, dt in specs:
        nb = ke.spec_bytes(shape, dt)
        offs[a] = (end, nb)
        end += V.align_up(nb, G)
    buf = flat[:end]
    views = ke.group_views(buf, specs, offs)
    mod = types.SimpleNamespace(**{a: torch.nn.Parameter(v, requires_grad=False) for a, v in views.items()})
    mod._formhp_kv_group = {"base": int(flat.data_ptr()), "size": end, "fields": dict(offs)}
    return mod, flat, end, offs


def test_a_small_group_field_next_to_an_elastic_one_keeps_its_bytes():
    mod, flat, end, offs = _group(4 * G)
    snap = flat.clone()
    p = int(flat.data_ptr())
    arena = ke.ArenaRows.relattice([(0, mod)], spans=ZeroingSpans({p: end}, {p: flat}), granule=G, segments={})
    by = {t.name: t for t in arena.tensors}
    assert by["w2_weight_scale"].elastic and not by["w2_weight_zero_point"].elastic
    o, n = offs["w2_weight_zero_point"]
    assert torch.equal(flat[o:o + n], snap[o:o + n]), "the small field's live bytes were zeroed by the re-map"
    o, n = offs["w2_weight_scale"]
    assert torch.equal(flat[o:o + n], snap[o:o + n])


def test_a_group_buffer_inside_a_bigger_saver_allocation_keeps_every_field():
    end = 4 * G
    total = 10 * G
    mod, flat, end, offs = _group(total)
    snap = flat.clone()
    p = int(flat.data_ptr())
    segs = {p: {"address": p, "total_size": total, "blocks": [{"size": end, "state": "active_allocated"},
                                                                {"size": total - end, "state": "inactive"}]}}
    arena = ke.ArenaRows.relattice([(0, mod)], spans=ZeroingSpans({p: total}, {p: flat}), granule=G, segments=segs)
    for a, (o, n) in offs.items():
        assert torch.equal(flat[o:o + n], snap[o:o + n]), f"{a}: live bytes zeroed by the re-map"


def test_a_group_buffer_in_a_bigger_allocation_the_snapshot_cannot_tile_stays_whole():
    end = 4 * G
    total = 10 * G
    mod, flat, end, offs = _group(total)
    snap = flat.clone()
    p = int(flat.data_ptr())
    spans = ZeroingSpans({p: total}, {p: flat})
    arena = ke.ArenaRows.relattice([(0, mod)], spans=spans, granule=G, segments={})
    assert not any(t.elastic for t in arena.tensors)
    assert not spans.calls and torch.equal(flat, snap)


def test_verify_back_names_the_first_item_whose_sampled_window_differs():
    a = torch.randint(0, 256, (50_000,), dtype=torch.uint8)
    items = [("x", a, a.clone()), ("y", a, a.clone())]
    assert ke._verify_back(items) == ""
    for pos in (0, 25_000, 49_999):  # first / middle / last window
        b = a.clone()
        b[pos] ^= 1
        assert ke._verify_back([("x", a, a.clone()), ("y", a, b)]) == "y", pos
    assert ke._verify_back([("e", a[:0], a[:0])]) == ""


def test_relattice_refuses_loudly_when_a_byte_does_not_come_back(monkeypatch):
    mod, flat, end, offs = _group(4 * G)
    p = int(flat.data_ptr())
    spans = ZeroingSpans({p: end}, {p: flat})
    real = torch.Tensor.copy_

    def lossy(self, src, *a, **k):  # the card hands back zeros instead of the staged bytes
        out = real(self, src, *a, **k)
        if int(self.data_ptr()) == p:  # only the put-back into the field in the allocation
            self.zero_()
        return out

    monkeypatch.setattr(torch.Tensor, "copy_", lossy)
    import pytest

    with pytest.raises(RuntimeError, match="silently corrupted"):
        ke.ArenaRows.relattice([(0, mod)], spans=spans, granule=G, segments={})
