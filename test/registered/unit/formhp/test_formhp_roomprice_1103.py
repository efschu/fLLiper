# SPDX-License-Identifier: Apache-2.0
"""formhp-roomprice-1103 (CPU only): the price of a KV-elastic room grow / give-back on the scheduler thread.

Live: 230ap2 (boot ..._d279c394bc_1103_021252) ``grow ... ms=16655.0 ... parts=pre:4.8,plan:16184.7,...`` with 16 layer floors;
py-spy (stall_022602, boot ..._1103_022210): ``align_up <- _alloc_spans <- _plan <- mapped <- freed <- slots_for_stage <- k_at
<- k_for <- _grow``. 230an: give-backs ``shrink ms=107-138`` (``FORMHP-ROOM-HANDBACK shrink_ms=137.6 ...``), 136 of 181 right after a decode
round -- the shrink's device fence waited for that round though a give-back only maps rows back.

Pinned:
  (1) identical decisions: the new ``_alloc_spans`` equals the old one, ``ArenaRows.mapped`` equals the old byte sum, the bisected level
      search (``k_paying``) equals the old walk -- on many floor / ladder / rows_on states (the booking reads these bytes);
  (2) the level search asks O(log levels) levels, not ~all (RED before: the walk);
  (3) a give-back that only maps rows back runs no device fence (RED before) -- and a shrink that unmaps KV pages fences BEFORE the
      first unmap (use-after-unmap), a grow fences before its unmap; the rows come back and the experts are refilled (decode protection);
  (4) FEATURE-EFFECT room-price.
"""
from __future__ import annotations

import os
import random
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402

import test_formhp_kv_elastic_1026 as kt  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------
# the code before formhp-roomprice-1103, verbatim (reference)
# ---------------------------------------------------------------------------------------------------------------------
def _old_alloc_spans(alloc, parts, granule):
    g, alloc = int(granule), int(alloc)
    freed, cuts = [], []
    for geom, off, pad, rows_on in parts:
        rb, rows, off, pad = int(geom.row_bytes), int(geom.rows_max), int(off), int(pad)
        tb = rows * rb
        end_f = off + tb + pad
        hi = alloc if end_f >= alloc else V.align_down(end_f, g)
        if int(rows_on) < rows:
            freed.append((V.align_up(off + max(0, int(rows_on)) * rb, g), hi))
        if pad > 0:
            freed.append((V.align_up(off + tb, g), hi))
        cuts.extend(min(alloc, V.align_up(off + c * rb, g)) for c in range(1, rows))
        if hi < alloc:
            cuts.append(hi)
    keep, cur = [], 0
    for a, b in V._coalesce([(max(0, a), min(alloc, b)) for a, b in freed]):
        if a > cur:
            keep.append((cur, a))
        cur = max(cur, b)
    if cur < alloc:
        keep.append((cur, alloc))
    return V.split_at(keep, cuts)


def _old_mapped(ar, k):
    return (sum(V.span_bytes(_old_alloc_spans(size, [(t.geom, t.off, t.pad, ar.rows_of(t.layer, k)) for t in ms], ar.granule))
                - ar._foreign.get(b, 0) for b, size, ms in ar._allocs)
            + sum(int(t.geom.alloc_bytes) for t in ar.tensors if not t.elastic))


def _old_walk(need, freed, boot, min_slots=ke.MIN_HOST_SLOTS):
    if need <= 0:
        return int(boot)
    for k in range(int(boot), int(min_slots) - 1, -1):
        if freed(k) >= need:
            return k
    return None


# ---------------------------------------------------------------------------------------------------------------------
# an arena like the host's: per layer w13 + w2 (one allocation each) and a grouped allocation with offsets / padding
# ---------------------------------------------------------------------------------------------------------------------
G = 4096


def _arena(L=8, seed=0):
    rng = random.Random(seed)
    tensors = []
    base = 1 << 32
    for l in range(L):
        rows = rng.choice([48, 56, 64, 72])
        for name, rb in (("w13", rng.choice([3000, 5000, 6144])), ("w2", rng.choice([1500, 2500, 3072]))):
            alloc = V.align_up(rows * rb, G) + rng.choice([0, G, 3 * G])  # the allocator's slack behind it
            tensors.append(ke._RowTensor(l, name, base, V.RowTensorGeom(f"L{l}.{name}", rows, rows, rb, alloc), True))
            base += alloc + (1 << 20)
        # a grouped allocation: two fields, the second at an offset with its own padding
        rb1, rb2 = 700, 900
        off2 = V.align_up(rows * rb1, G)
        pad2 = G
        alloc = off2 + rows * rb2 + pad2 + G
        tensors.append(ke._RowTensor(l, "s13", base, V.RowTensorGeom(f"L{l}.s13", rows, rows, rb1, alloc), True, off=0))
        tensors.append(ke._RowTensor(l, "s2", base + off2, V.RowTensorGeom(f"L{l}.s2", rows, rows, rb2, alloc), True, off=off2, pad=pad2))
        base += alloc + (1 << 20)
    return ke.ArenaRows(tensors, 72, G, kt.FakeSpans())


def _states(ar, rng, n=40):
    """Random floor (pending vs applied) / ladder / rows_on states."""
    for i in range(n):
        ar._floor, ar._floor_next = {}, {}
        ar._floors_changed()
        ar.rows_on = ar.slots_boot
        if i % 3 == 1:
            costs = {l: [rng.random() for _ in range(80)] for l in ar.layer_rows}
            ar.set_ladder(costs)
        elif i % 3 == 2:
            ar.set_ladder(None)
        ar.rows_on = rng.randrange(ke.MIN_HOST_SLOTS, ar.slots_boot + 1)
        for l in rng.sample(sorted(ar.layer_rows), rng.randrange(0, 4)):
            ar._floor[l] = rng.randrange(1, 30)
        ar._floor_next = dict(ar._floor)
        for l in rng.sample(sorted(ar.layer_rows), rng.randrange(0, 4)):
            ar._floor_next[l] = rng.randrange(1, 40)
        ar._floors_changed()
        yield i


# ---------------------------------------------------------------------------------------------------------------------
# (1) identical decisions
# ---------------------------------------------------------------------------------------------------------------------
def test_alloc_spans_identical_to_the_old_walk():
    ar = _arena()
    rng = random.Random(1)
    for b, size, ms in ar._allocs:
        for _ in range(12):
            parts = [(t.geom, t.off, t.pad, rng.randrange(0, int(t.geom.rows_max) + 2)) for t in ms]
            assert ke._alloc_spans(size, parts, G) == _old_alloc_spans(size, parts, G)
            assert ke._alloc_keep_bytes(size, parts, G) == V.span_bytes(_old_alloc_spans(size, parts, G))


def test_mapped_freed_and_plans_identical_on_every_state():
    ar = _arena()
    for _ in _states(ar, random.Random(2)):
        for k in range(ke.MIN_HOST_SLOTS, ar.slots_boot + 1, 3):
            assert ar.mapped(k) == _old_mapped(ar, k), k
        for b, size, ms in ar._allocs[:6]:
            for k in (ke.MIN_HOST_SLOTS, ar.rows_on, ar.slots_boot // 2, ar.slots_boot):
                assert ar._plan(size, ms, k) == _old_alloc_spans(size, [(t.geom, t.off, t.pad, ar.rows_of(t.layer, k)) for t in ms], G)


def test_bisected_level_equals_the_old_walk_on_every_state():
    ar = _arena()
    rng = random.Random(3)
    total = ar.mapped(ar.slots_boot)
    for _ in _states(ar, rng, n=60):
        for need in [0, 1, G, total // 50, total // 7, total // 3, total // 2, int(total * 0.8), total * 2] + [rng.randrange(1, total) for _ in range(6)]:
            assert ke.slots_for_stage(need, ar.freed, ar.slots_boot) == _old_walk(need, ar.freed, ar.slots_boot), (need, ar.rows_on)


# ---------------------------------------------------------------------------------------------------------------------
# (2) the level search asks O(log levels) levels -- RED before (the walk from the boot rows)
# ---------------------------------------------------------------------------------------------------------------------
def test_level_search_asks_logarithmically_many_levels():
    ar = _arena()
    asked = []
    real = ke.ArenaRows.freed

    def counting(self, k):
        asked.append(int(k))
        return real(self, k)

    ar.freed = types.MethodType(counting, ar)       # a bound method of the arena (the fast path recognises ArenaRows.freed only)
    ke_freed = ke.ArenaRows.freed
    try:
        ke.ArenaRows.freed = counting                # ... so the class attribute counts too
        need = ar.mapped(ar.slots_boot) // 2
        k = ke.slots_for_stage(need, ar.freed, ar.slots_boot)
    finally:
        ke.ArenaRows.freed = ke_freed
    assert k is not None and k < ar.slots_boot
    assert len(asked) <= 12, f"{len(asked)} levels asked for {ar.slots_boot - ke.MIN_HOST_SLOTS + 1} candidates"


# ---------------------------------------------------------------------------------------------------------------------
# (3) the give-back fence -- RED before; the danger directions pinned
# ---------------------------------------------------------------------------------------------------------------------
def _room_world():
    w = kt._world()
    w.calls = []
    w.ex.sync = lambda: w.calls.append("sync")
    kv_map = w.ex.kv.map

    def kmap(tokens):
        w.calls.append(("kvmap", int(tokens)))
        return kv_map(tokens)

    w.ex.kv.map = kmap
    real_set = w.spans.set_spans

    def spans(ptr, sp, now):
        w.calls.append(("spans", int(ptr)))
        return real_set(ptr, sp, now)

    w.spans.set_spans = spans
    return w


def test_a_room_give_back_runs_no_device_fence():
    """230an: give-back shrink 107-138 ms, the fence waited for the decode round in flight; it only maps rows back."""
    w = _room_world()
    ex = w.ex
    ex.transient = 400                               # a chunk room: the KV stage stays, host rows are lent
    ex.grow(1000)
    assert ex.k < 6 and ex.tokens == 1000
    ex.transient = 0
    w.calls.clear()
    ch = ex.shrink(1000)                             # the give-back: rows come back, no page goes
    assert ex.k == 6 and ch.arena_mib > 0
    assert "sync" not in w.calls, w.calls
    assert ex.counters.get("shrink_fence_skipped") == 1 and "fence=skipped" in ch.note


def test_a_shrink_that_unmaps_kv_pages_fences_before_the_first_unmap():
    """Use-after-unmap: a KV page a kernel in flight may read goes only after the fence."""
    w = _room_world()
    ex = w.ex
    ex.grow(7000)
    w.calls.clear()
    ex.shrink(1000)                                  # KV 7000 -> 1000 tokens: pages go
    kv = [i for i, c in enumerate(w.calls) if isinstance(c, tuple) and c[0] == "kvmap"]
    assert "sync" in w.calls and kv and w.calls.index("sync") < kv[0], w.calls


def test_a_grow_fences_before_it_unmaps_rows():
    w = _room_world()
    ex = w.ex
    ex.transient = 400
    ex.grow(1000)
    sp = [i for i, c in enumerate(w.calls) if isinstance(c, tuple) and c[0] == "spans"]
    assert "sync" in w.calls and sp and w.calls.index("sync") < sp[0], w.calls


def test_the_give_back_still_brings_the_experts_back():
    """Decode protection (decode is never displaced): the give-back maps the rows and the hottest CPU experts land."""
    w = _room_world()
    ex = w.ex
    ex.room_copy = None
    ex.transient = 400
    ex.grow(1000)
    ex.transient = 0
    ex.shrink(1000)
    assert ex.k == 6 and ex._refill is not None and ex._refill["items"]
    ch = ex.land()
    assert ch is not None and ch.promoted > 0
    for l in range(w.L):
        assert int((w.live.tier_of[l] == kt.H).sum()) == 6


def test_the_old_fence_is_one_switch_away(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_SHRINK_FENCE_ALWAYS", "1")
    w = _room_world()
    ex = w.ex
    ex.transient = 400
    ex.grow(1000)
    ex.transient = 0
    w.calls.clear()
    ex.shrink(1000)
    assert "sync" in w.calls


# ---------------------------------------------------------------------------------------------------------------------
# (4) FEATURE-EFFECT room-price
# ---------------------------------------------------------------------------------------------------------------------
def test_room_price_effect_line(monkeypatch):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    w = _room_world()
    ex = w.ex
    ex.transient = 400
    ex.grow(1000)
    ex.transient = 0
    ex.shrink(1000)
    t["now"] = 120.0
    lines = [ln for ln in fe.tick() if "name=room-price" in ln]
    assert lines, "a room-price line per window with data"
    ln = lines[0]
    for f in ("metric=room_change_ms", "grow_ms_p50=", "shrink_ms_p90=", "plan_ms_p90=", "shrink_fence_skipped=1", "peak_ms=",
              "target=10"):
        assert f in ln, (f, ln)
    fe.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------
# formhp-planmemo-1103 (review MEDIUM): the plan memo is bounded by levels (LRU), decisions unchanged
# ---------------------------------------------------------------------------------------------------------------------
def test_plan_memo_keeps_only_a_few_levels_and_stays_exact(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_PLAN_MEMO_LEVELS", "4")
    ar = _arena()
    n = len(ar._allocs)
    levels = list(range(ke.MIN_HOST_SLOTS, ar.slots_boot + 1))
    for k in levels:                                 # every level visited (the old cap: 65536 entries, ~2.5 GB live)
        for b, size, ms in ar._allocs:
            ar._plan(size, ms, k)
    assert len(ar._plans) <= 4 * n, (len(ar._plans), n)
    for k in (levels[0], levels[len(levels) // 2], levels[-1]):   # evicted plans come back identical
        for b, size, ms in ar._allocs:
            assert ar._plan(size, ms, k) == _old_alloc_spans(size, [(t.geom, t.off, t.pad, ar.rows_of(t.layer, k)) for t in ms], G)
    assert len(ar._plans) <= 4 * n


def test_plan_memo_lru_keeps_the_level_in_use(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_PLAN_MEMO_LEVELS", "2")
    ar = _arena()
    b0, size0, ms0 = ar._allocs[0]
    hot = ar._plan(size0, ms0, ar.slots_boot)        # the level mapped now, asked again and again
    for k in range(ke.MIN_HOST_SLOTS, ar.slots_boot):
        ar._plan(size0, ms0, k)
        assert ar._plan(size0, ms0, ar.slots_boot) is hot   # a hit refreshes it: never evicted while in use
