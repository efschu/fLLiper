# SPDX-License-Identifier: Apache-2.0
"""formhp-kvgrp-1031: the grouped (AWQ / int-zp) host arena is elastic in the KV elastic -- CPU only.

formb 31.10. (a1152642b4, AWQ cyankiwi): ``FORMHP-KVELASTIC ON ... 125 of 288 fields elastic`` (NVFP4 172 of 192, GGUF 96 of 96) and
``w13_weight_packed of layer 0: 1441792 B of slack behind it hold a live block``. The six per-expert fields of an int-zp layer
(w13 / w2 packed, s13 / s2 scales, z13 / z2 zero points) are allocated one after the other in the weights tag pool; the caching
allocator splits the slack behind a big field off (> 1 MiB) and hands it to the next tensor, so ``relattice`` (which re-maps the
WHOLE saver allocation) kept the field whole. Pinned here:

  * a field with LIVE blocks behind it is re-mapped now: the field and the live blocks are staged through host memory around
    the re-map (the fake saver ZEROES the whole allocation, the worst case) and every byte is back afterwards;
  * ``FLLIPER_FORMHP_KV_TAIL_KEEP=0``, an unknown segment or a segment that is not the saver's allocation keep the old behaviour
    (whole, named);
  * the NVFP4 field set (``ARENA_FIELDS``, 4 per layer) and the GGUF one are unchanged; the census names every whole field.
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
MIB = 1 << 20


class ZeroingSpans:
    """A saver that rewrites the allocation like tms_set_spans does: every byte of the allocation is zero after a re-map."""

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


def _layer(l, seed, *, tail_live=True):
    """One int-zp layer: w13 / w2 packed int32 + a segment tail of 1.5 MiB behind w13 with two live blocks and a free one."""
    gen = torch.Generator().manual_seed(seed)
    rows = 6
    w13_bytes = rows * 2 * G                      # 2 granules per row -> 12 granules
    seg = w13_bytes + 3 * MIB // 2                # 1.5 MiB of slack: above SPLIT_MIN_BYTES
    flat = torch.randint(0, 256, (seg,), dtype=torch.uint8, generator=gen)
    w13 = flat[:w13_bytes].view(torch.int32).view(rows, -1)
    live_a = (w13_bytes, 100_000)                 # a live block directly behind the field
    live_b = (w13_bytes + 600_000, 4096)          # a live block after a free hole
    blocks = [{"size": w13_bytes, "state": "active_allocated"},
              {"size": 100_000, "state": "active_allocated"},
              {"size": 500_000, "state": "inactive"},
              {"size": 4096, "state": "active_allocated"},
              {"size": seg - w13_bytes - 100_000 - 500_000 - 4096, "state": "inactive"}]
    w2 = torch.randint(-5, 5, (rows, 1024), dtype=torch.int32, generator=gen)
    z = torch.ones(rows, 4)
    mod = types.SimpleNamespace(w13_weight_packed=torch.nn.Parameter(w13, requires_grad=False),
                                w2_weight_packed=torch.nn.Parameter(w2, requires_grad=False),
                                w13_weight_scale=torch.nn.Parameter(z.clone(), requires_grad=False),
                                w13_weight_zero_point=torch.nn.Parameter(z.clone(), requires_grad=False))
    return mod, flat, seg, (live_a, live_b), blocks


def _same_live(flat, snap, live):
    """The field and the live blocks are intact (a free block is allowed to be zero: nothing was staged for it)."""
    w13_bytes = 6 * 2 * G
    return torch.equal(flat[:w13_bytes], snap[:w13_bytes]) and all(
        torch.equal(flat[o:o + n], snap[o:o + n]) for o, n in live)


def _world(monkey_env=None):
    mods, sizes, flats, segs, lives = [], {}, {}, {}, []
    for l in range(2):
        mod, flat, seg, live, blocks = _layer(l, 10 + l)
        p = int(flat.data_ptr())
        mods.append(mod)
        sizes[p] = seg
        flats[p] = flat
        segs[p] = {"address": p, "total_size": seg, "blocks": blocks}
        lives.append((p, live, flat.clone()))
    return mods, sizes, flats, segs, lives


def test_field_with_live_blocks_in_its_slack_is_remapped_and_every_byte_comes_back():
    mods, sizes, flats, segs, lives = _world()
    want = [m.w13_weight_packed.data.clone() for m in mods]
    spans = ZeroingSpans(sizes, flats)
    arena = ke.ArenaRows.relattice(list(enumerate(mods)), spans=spans, granule=G, segments=segs)
    w13 = [t for t in arena.tensors if t.name == "w13_weight_packed" or t.name == "w13"]
    assert w13 and all(t.elastic and t.why == "tail-kept" for t in w13), [(t.name, t.elastic, t.why) for t in arena.tensors]
    for m, w, (p, live, snap) in zip(mods, want, lives):
        assert torch.equal(m.w13_weight_packed.data, w)                     # the field
        fl = flats[p]
        assert _same_live(fl, snap, live)                                     # the field AND the live blocks behind it
        assert int(m.w13_weight_packed.data_ptr()) == p                       # in place
    # the zeroing saver was called once per elastic field and the lattice keeps the slack mapped for good
    assert spans.calls
    tail_start = V.align_down(6 * 2 * G, G)
    arena.set_rows(2)
    last = spans.calls[-1][1]
    assert last[-1][1] == sizes[last_ptr(spans)] and last[-1][0] >= tail_start


def last_ptr(spans):
    return spans.calls[-1][0]


def test_tail_keep_off_or_unknown_segment_keeps_the_field_whole_and_named(monkeypatch):
    mods, sizes, flats, segs, _l = _world()
    monkeypatch.setenv("FLLIPER_FORMHP_KV_TAIL_KEEP", "0")
    spans = ZeroingSpans(sizes, flats)
    arena = ke.ArenaRows.relattice(list(enumerate(mods)), spans=spans, granule=G, segments=segs)
    assert all(not t.elastic for t in arena.tensors) and "slack behind it hold a live block" in arena.reason
    assert all(t.why in (ke.WHY_TAIL, ke.WHY_SMALL, ke.WHY_MID) for t in arena.tensors) and not spans.calls
    monkeypatch.delenv("FLLIPER_FORMHP_KV_TAIL_KEEP")
    # a segment of another size than the saver's allocation (or no snapshot at all) can not be staged
    bad = {p: {**sg, "total_size": sg["total_size"] + 4096} for p, sg in segs.items()}
    arena = ke.ArenaRows.relattice(list(enumerate(mods)), spans=ZeroingSpans(sizes, flats), granule=G, segments=bad)
    assert all(not t.elastic for t in arena.tensors)
    arena = ke.ArenaRows.relattice(list(enumerate(mods)), spans=ZeroingSpans(sizes, flats), granule=G, segments={})
    assert all(not t.elastic for t in arena.tensors) and "slack behind it hold a live block" in arena.reason


def test_failed_remap_restores_field_and_live_blocks():
    mods, sizes, flats, segs, lives = _world()
    want = [m.w13_weight_packed.data.clone() for m in mods]

    class Refusing(ZeroingSpans):
        def set_spans(self, ptr, spans, now):
            self.calls.append((int(ptr), tuple(spans)))
            self.flats[int(ptr)].zero_()
            return 0 if len(self.calls) % 2 == 0 else 2  # the lattice call fails, the restore to the whole allocation works

    spans = Refusing(sizes, flats)
    arena = ke.ArenaRows.relattice(list(enumerate(mods)), spans=spans, granule=G, segments=segs)
    assert all(not t.elastic for t in arena.tensors) and "tms_set_spans rc=2" in arena.reason
    for m, w, (p, live, snap) in zip(mods, want, lives):
        assert torch.equal(m.w13_weight_packed.data, w) and _same_live(flats[p], snap, live)
    assert any(t.why == ke.WHY_RC for t in arena.tensors)


def test_census_names_every_whole_field_and_nvfp4_keeps_its_four_fields():
    mods, sizes, flats, segs, _l = _world()
    arena = ke.ArenaRows.relattice(list(enumerate(mods)), spans=ZeroingSpans(sizes, flats), granule=G, segments=segs)
    c = arena.census()
    assert c.startswith("2 of 8 fields elastic") and "tail_kept=2" in c
    assert "w13_weight_scale:small x2" in c and "w2:mid-segment x2" in c  # w2 starts no saver allocation here: named
    nv = types.SimpleNamespace(**{a: torch.zeros(4, 2, dtype=torch.int32) for _s, a in ke.ARENA_FIELDS},
                               w13_weight_scale_2=torch.zeros(4))
    assert ke._arena_fields_of(nv) == (ke.ARENA_FIELDS, True)   # 4 per layer: 48 layers = 192, unchanged
