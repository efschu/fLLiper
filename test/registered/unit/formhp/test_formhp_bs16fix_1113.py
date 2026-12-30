# SPDX-License-Identifier: Apache-2.0
"""formhp-bs16fix-b3-1113: a row post (``req_to_token``) keeps the slack of its saver allocation mapped -- the 16-seat Xid 13 of boot 095554_6429a75613.

The boot (NF_FORMB_SEATS=16): the first warm verify (bs=1, two seats mapped, ``replay_idx`` = 1) died with Xid 13 on the 5090. GPU core (cuda-gdb on gpucore.1051): kernel
``gdn_replayssm_spec_circular_kernel`` (2,1,48), error PC = the 4-byte ``STG.E`` of ``tl.store(p_cur_g, g_s)`` -- row stride 0xC00 = 48 heads x 16 x 4 B, 64 B per head -- by the
``i_v == 0`` programs only (48 of 96 blocks, 48 SMs in the Xid lines). The g cache of the spec ring (``replayssm_g``) was the ONE post the seats did not manage ("not saver
allocations: spec:replayssm_g", in every 16-seat boot and in no 8-seat boot). Why:
  * ``req_to_token`` = 17 rows x 4194320 B = 71303440 B = 68.00005 MiB; the saver allocation is 70 MiB -> 1.99995 MiB of slack behind the tensor;
  * ``replayssm_g`` = 36 x 17 x 48 x 16 x 4 B = 1880064 B = 1.79 MiB: above the 1 MiB small-pool limit, so the caching allocator takes the free remainder of that 70 MiB block
    (best fit) -- g lives INSIDE req_to_token's allocation (``tms.info(g_ptr)`` is None: an interior pointer). With 8 seats g is 0.95 MiB (small pool, a segment of its own, a
    managed post of 2 MiB) and the slack stays empty;
  * ``d_seat_vram.row_spans`` maps the row PREFIX only: the engage (2 seats = rows 0..2) unmapped everything behind it, g included. ``slot_spans`` keeps the slack for exactly
    this reason ("the caching allocator may place a small block there"), ``row_spans`` did not.
Pinned here: (a) the geometry of the real 16- and 8-seat numbers, (b) a whole life of applies on an interval model of the native saver (extents kept wholly inside a new range
keep their bytes, the rest is fresh; an access to an unmapped byte is the MMU fault): engage, grow to all rows, shrink, grow -- the g bytes are mapped at every step and survive
every step after the first apply, (c) the lattice: a map-up to all rows leaves the slack its own cell, (d) the bookkeeping that prices a pair (``bytes_at``) is unchanged by the
constant slack, (e) ``row_spans`` itself (the expert banks) is untouched. Plain pytest, never -n."""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
GRANULE = 2 * MIB
R2T_ROW = 4194320            # (1048576 context + 4) x int32
D_ROW, K_ROW = 48 * 16 * 128 * 2, 16 * 16 * 128 * 2     # one request row of one layer: HV x L x V x bf16, H x L x K x bf16
G_ROW = 48 * 16 * 4          # 3072 = 0xC00


def _align_up(x, g=GRANULE):
    return -(-x // g) * g


def _cover(spans, lo, hi):
    """[lo, hi) lies inside the UNION of the ranges (the lattice splits a plan into adjacent cells: they are one mapped area)."""
    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return any(a <= lo and hi <= b for a, b in merged)


class IntervalTms:
    """The native saver on intervals. Per ptr the NATIVE EXTENTS (``ext``: the stock mapping is ONE extent over the allocation, after a live ``set_spans`` they are exactly the
    ranges of the plan -- one extent per range, as ``pdflip/tms_csrc/core.cpp`` set_spans and ``d_seat_vram.slot_spans`` say) and the CONTENT RUNS ``(a, b, gen)`` of the mapped
    bytes. ``set_spans`` keeps an extent only when it lies wholly inside ONE range of the new plan (its runs survive); every other covered byte is fresh (new ``gen``), what the
    plan does not cover is UNMAPPED. ``touch`` is a kernel access: a byte outside every run is the MMU fault. ``gen_at`` names the generation of the bytes at an offset."""

    def __init__(self, allocs):
        self.available = True
        self.alloc = dict(allocs)
        self.ext = {p: [(0, a)] for p, a in allocs.items()}                # the birth: the stock mapping, ONE extent
        self.runs = {p: [(0, a, 0)] for p, a in allocs.items()}
        self.gen = 0

    def info(self, ptr):
        a = self.alloc.get(int(ptr))
        return None if a is None else types.SimpleNamespace(size=a)

    def set_spans(self, ptr, spans, now=False):
        ptr = int(ptr)
        new = [(int(a), int(b)) for a, b in spans]
        kept = sorted((a, b) for a, b in self.ext[ptr] if any(na <= a and b <= nb for na, nb in new))
        runs = []
        for a, b, g in self.runs[ptr]:
            for ka, kb in kept:
                lo, hi = max(a, ka), min(b, kb)
                if lo < hi:
                    runs.append((lo, hi, g))
        for na, nb in new:
            cur = na
            for ka, kb in kept:
                if kb <= cur or ka >= nb:
                    continue
                if ka > cur:
                    self.gen += 1
                    runs.append((cur, ka, self.gen))
                cur = max(cur, kb)
            if cur < nb:
                self.gen += 1
                runs.append((cur, nb, self.gen))
        self.runs[ptr] = sorted(runs)
        self.ext[ptr] = new
        return 0

    def touch(self, ptr, off, n):
        end, cur = off + n, off
        for a, b, _g in self.runs[int(ptr)]:
            if a <= cur < b:
                cur = b
            if cur >= end:
                return
        raise AssertionError(f"Xid 13: access to unmapped bytes {off}..{off + n} of allocation {ptr:#x}")

    def gen_at(self, ptr, off):
        for a, b, g in self.runs[int(ptr)]:
            if a <= off < b:
                return g
        return None


R2T_PTR, D_PTR, K_PTR = 0xCC2000000, 0x126E000000, 0x1276000000


def _world16(monkeypatch, zero_log=None):
    """The 16-seat birth: req_to_token 17 rows in 70 MiB, the spec ring's d / k posts, and ``replayssm_g`` INSIDE the rows allocation, behind the tensor."""
    from flliper.srt.pdflip import l15_hold_share as LH

    monkeypatch.setattr(LH, "_list_symbol", lambda: None)               # no native list reading: the Mindestform (last applied spans), the native truth here
    tms = IntervalTms({R2T_PTR: 70 * MIB, D_PTR: 116 * MIB, K_PTR: 40 * MIB})
    seam = (lambda ptr, n: zero_log.append((int(ptr), int(n)))) if zero_log is not None else (lambda ptr, n: None)
    posts = FS.SeatPosts(tms, GRANULE, 16, zero=seam, lister=None)
    posts.add_rows("req_to_token", types.SimpleNamespace(data_ptr=lambda: R2T_PTR), rows=17, row_bytes=R2T_ROW)
    posts.add_slots("spec:replayssm_d", types.SimpleNamespace(data_ptr=lambda: D_PTR), layers=36, rows=17, row_bytes=D_ROW)
    posts.add_slots("spec:replayssm_k", types.SimpleNamespace(data_ptr=lambda: K_PTR), layers=36, rows=17, row_bytes=K_ROW)
    g_off = -(-(17 * R2T_ROW) // 512) * 512             # the caching allocator rounds the block to 512 B: g starts right behind the tensor
    return posts, tms, g_off


def test_a_geometry_of_the_real_numbers_16_and_8_seats():
    g16 = V.RowTensorGeom("req_to_token", 17, 17, R2T_ROW, 70 * MIB)
    tensor16 = 17 * R2T_ROW
    assert 68 * MIB < tensor16 < 68 * MIB + 1000 and 70 * MIB - tensor16 > 1_880_064, "the 16-seat slack (1.99995 MiB) holds the 1.79 MiB g cache"
    cuts = sorted({n + 1 for n in range(1, 17)})
    spans = V.row_spans_keep_slack(g16, 3, GRANULE, cuts=cuts)            # the engage: rows 0..2
    g_off = -(-tensor16 // 512) * 512
    assert _cover(spans, g_off, g_off + 1_880_064), "g (inside the allocation, behind the tensor) is mapped at the engage"
    assert not _cover(V.row_spans(g16, 3, GRANULE, cuts=cuts), g_off, g_off + 1_880_064), "the old plan unmapped it -- the boot's Xid 13"
    assert _cover(spans, 0, 12 * MIB) and not _cover(spans, 20 * MIB, 40 * MIB), "the rows above the seats stay unmapped: the saving of the seats is intact"
    assert V.span_bytes(spans) == 14 * MIB + 2 * MIB, "rows 0..2 (14 MiB) + the slack granule (2 MiB: the last row's granule is mapped, as the slot posts do)"
    # 8 seats: req_to_token 9 rows in 38 MiB (slack 1.99995 MiB), g 0.95 MiB is a small-pool block elsewhere -- the slack is kept all the same (nothing lives there)
    g8 = V.RowTensorGeom("req_to_token", 9, 9, R2T_ROW, 38 * MIB)
    s8 = V.row_spans_keep_slack(g8, 3, GRANULE, cuts=sorted({n + 1 for n in range(1, 9)}))
    assert _cover(s8, 36 * MIB, 38 * MIB)


def test_b_no_slack_means_the_plain_row_plan_and_the_whole_allocation_is_unchanged():
    g = V.RowTensorGeom("t", 8, 8, 4 * MIB, 32 * MIB)                      # tensor == allocation
    assert V.row_spans_keep_slack(g, 3, GRANULE) == V.row_spans(g, 3, GRANULE)
    assert V.row_spans_keep_slack(g, 8, GRANULE, cuts=[2, 3]) == V.row_spans(g, 8, GRANULE, cuts=[2, 3])
    gs = V.RowTensorGeom("t", 8, 8, 4 * MIB, 34 * MIB)                     # 2 MiB behind
    assert V.row_spans_keep_slack(gs, 8, GRANULE) == ((0, 34 * MIB),), "all rows: the whole allocation"
    assert V.row_spans_keep_slack(gs, 3, GRANULE) == ((0, 12 * MIB), (32 * MIB, 34 * MIB))


def test_c_the_g_cache_is_mapped_and_keeps_its_bytes_through_a_whole_life_of_applies(monkeypatch):
    posts, tms, g_off = _world16(monkeypatch)
    row1 = g_off + 1 * G_ROW                                               # layer 0, request row 1: the first warm request
    last = g_off + (35 * 17 + 1) * G_ROW + 47 * 64 + 4 * 4                 # layer 35, row 1, head 47, position 4
    posts.apply(2)                                                         # the ENGAGE (first apply after the birth: everything is fresh, zeroed by the seam)
    tms.touch(R2T_PTR, row1, 4)                                            # the boot's first verify: tl.store(p_cur_g) -- no fault
    tms.touch(R2T_PTR, last, 4)
    gen, gen_last = tms.gen_at(R2T_PTR, row1), tms.gen_at(R2T_PTR, last)
    posts.apply(16)                                                        # warm hold: all 16 seats -- the whole allocation
    tms.touch(R2T_PTR, row1, 4)
    assert tms.gen_at(R2T_PTR, row1) == gen, "the live map-up keeps the g cell (its extent lies wholly inside the new plan)"
    posts.apply(2)                                                         # the hold ends: back to two seats -- the lattice keeps the slack cell
    tms.touch(R2T_PTR, row1, 4)
    tms.touch(R2T_PTR, last, 4)
    assert tms.gen_at(R2T_PTR, row1) == gen, "a shrink after a full map must not release the g cell (bytes gone mid-flight)"
    posts.apply(6)
    posts.apply(3)
    assert tms.gen_at(R2T_PTR, row1) == gen and tms.gen_at(R2T_PTR, last) == gen_last, "grow 3 -> 7 -> shrink 4: the g bytes stand through every step"
    with pytest.raises(AssertionError, match="Xid 13"):
        tms.touch(R2T_PTR, 30 * MIB, 4)                                    # a row above the seats IS unmapped (the model is not trivially all-mapped)


def test_d_the_first_apply_zeroes_the_slack_like_every_fresh_byte(monkeypatch):
    zlog = []
    posts, tms, g_off = _world16(monkeypatch, zero_log=zlog)
    posts.apply(2)
    z = [(p, n) for p, n in zlog if p >= R2T_PTR and p < R2T_PTR + 70 * MIB]
    assert any(p <= R2T_PTR + g_off and R2T_PTR + g_off + 1_880_064 <= p + n for p, n in z), "g reads zeros (write_pos 0, a fresh ring) after the engage, never raw pages"


def test_e_pricing_the_slack_is_a_constant_two_mib_of_every_partial_plan(monkeypatch):
    posts, _tms, _g = _world16(monkeypatch)
    rows_post = next(p for p in posts.posts if p["name"] == "req_to_token")
    cuts = sorted({posts._keep(k) for k in range(1, 17)})
    old = lambda n: V.span_bytes(V.row_spans(V.RowTensorGeom("r", 17, 17, R2T_ROW, 70 * MIB), posts._keep(n), GRANULE, cuts=cuts))   # noqa: E731
    new = lambda n: V.span_bytes(posts._spans(rows_post, posts._keep(n)))                                                          # noqa: E731
    assert new(8) - new(2) == old(8) - old(2) and new(12) - new(4) == old(12) - old(4), "two PARTIAL plans: the slack cancels, the price of seats is unchanged"
    assert new(16) == old(16) == 70 * MIB, "all seats: the whole allocation, as before"
    assert old(2) + 2 * MIB == new(2) and old(8) + 2 * MIB == new(8), "every partial plan maps the slack granule on top (what the ledger sees from ``apply``'s mapped delta)"


def test_f_row_spans_itself_is_untouched_the_expert_banks_still_map_the_prefix_only():
    g = V.RowTensorGeom("bank", 10, 12, MIB, 14 * MIB)
    assert V.row_spans(g, 4, GRANULE) == ((0, 4 * MIB),)


def test_g_the_posts_use_the_slack_keeping_plan():
    import inspect

    src = inspect.getsource(FS.SeatPosts._spans)
    assert "row_spans_keep_slack" in src, "SeatPosts._spans must plan the rows post with the slack kept"


def test_h_the_boot_names_where_an_unmanaged_tensor_lives(monkeypatch):
    posts, tms, g_off = _world16(monkeypatch)
    g_t = types.SimpleNamespace(data_ptr=lambda: R2T_PTR + g_off, numel=lambda: 36 * 17 * 48 * 16, element_size=lambda: 4)
    posts.add_slots("spec:replayssm_g", g_t, layers=36, rows=17, row_bytes=G_ROW)          # tms.info(interior ptr) is None: no saver allocation of its own
    assert posts.unmanaged == ["spec:replayssm_g"] and "spec:replayssm_g" in posts.unmanaged_at
    lines = posts.unmanaged_where()
    assert len(lines) == 1 and "INSIDE the saver allocation of post req_to_token" in lines[0] and "in the slack" in lines[0], lines
    far = types.SimpleNamespace(data_ptr=lambda: 0x5000000000, numel=lambda: 1000, element_size=lambda: 4)
    posts.add_slots("spec:other", far, layers=1, rows=2, row_bytes=2000)
    assert any("spec:other" in ln and "lies in no post's allocation" in ln for ln in posts.unmanaged_where())
    inside = types.SimpleNamespace(data_ptr=lambda: R2T_PTR + 1000, numel=lambda: 4, element_size=lambda: 4)
    posts.add_slots("spec:bad", inside, layers=1, rows=1, row_bytes=16)
    assert any("spec:bad" in ln and "INSIDE ITS TENSOR RANGE (defect)" in ln for ln in posts.unmanaged_where()), "a tensor inside a post's TENSOR range is named a defect"


def _world(monkeypatch, seats, extra_in_r2t_slack=None):
    """Seat posts at ``seats`` seats on the interval saver: req_to_token (rows = seats + 1) in its 2 MiB-rounded allocation, d / k, and g as a MANAGED post in its own 20 MiB
    caching-allocator segment when it is too big for any slack (32 seats: 3.48 MiB)."""
    from flliper.srt.pdflip import l15_hold_share as LH

    monkeypatch.setattr(LH, "_list_symbol", lambda: None)
    rows = seats + 1
    r2t_t = rows * R2T_ROW
    d_t, k_t, g_t = 36 * rows * D_ROW, 36 * rows * K_ROW, 36 * rows * G_ROW
    ptrs = {"r2t": 0xCC2000000, "d": 0x126E000000, "k": 0x1276000000, "g": 0x1280000000}
    allocs = {ptrs["r2t"]: _align_up(r2t_t), ptrs["d"]: _align_up(d_t), ptrs["k"]: _align_up(k_t)}
    if g_t > MIB and g_t > _align_up(r2t_t) - r2t_t:          # above the small pool and too big for the rows slack: a 20 MiB segment of its own
        allocs[ptrs["g"]] = 20 * MIB
    tms = IntervalTms(allocs)
    posts = FS.SeatPosts(tms, GRANULE, seats, zero=lambda p, n: None, lister=None)
    mk = lambda p: types.SimpleNamespace(data_ptr=lambda: p)                                  # noqa: E731
    posts.add_rows("req_to_token", mk(ptrs["r2t"]), rows=rows, row_bytes=R2T_ROW)
    posts.add_slots("spec:replayssm_d", mk(ptrs["d"]), layers=36, rows=rows, row_bytes=D_ROW)
    posts.add_slots("spec:replayssm_k", mk(ptrs["k"]), layers=36, rows=rows, row_bytes=K_ROW)
    if ptrs["g"] in allocs:
        posts.add_slots("spec:replayssm_g", mk(ptrs["g"]), layers=36, rows=rows, row_bytes=G_ROW)
    return posts, tms, ptrs, r2t_t, g_t


@pytest.mark.parametrize("seats", [8, 16, 24, 32])
def test_i_every_seat_count_keeps_what_lives_in_a_slack_mapped(monkeypatch, seats):
    posts, tms, ptrs, r2t_t, g_t = _world(monkeypatch, seats)
    rows = seats + 1
    slack = _align_up(r2t_t) - r2t_t
    tail = -(-r2t_t // 512) * 512                                    # a tensor of the caching allocator right behind req_to_token (<= the slack)
    probes = [(ptrs["r2t"], tail, min(slack - (tail - r2t_t), 4096))]
    if ptrs["g"] in tms.alloc:                                       # g as a managed post: its whole 20 MiB segment (its slack hosts later tensors)
        probes.append((ptrs["g"], 3 * MIB, 4096))
        probes.append((ptrs["g"], 19 * MIB, 4096))
    posts.apply(2)
    gens = []
    for p, off, n in probes:
        tms.touch(p, off, n)
        gens.append(tms.gen_at(p, off))
    for seats_now in (seats, 4, seats, 2, max(3, seats // 2), 2):
        posts.apply(seats_now)
        for (p, off, n), gen in zip(probes, gens):
            tms.touch(p, off, n)
            assert tms.gen_at(p, off) == gen, f"{seats} seats: the bytes behind a post's tensor stand through apply({seats_now})"
    with pytest.raises(AssertionError, match="Xid 13"):
        tms.touch(ptrs["r2t"], (rows - 2) * R2T_ROW - MIB, 4096)      # the rows above the two seats are unmapped: the saving stays


def test_j_32_seats_g_is_a_post_of_its_own_and_the_rows_slack_is_too_small_for_it():
    rows = 33
    r2t_t = rows * R2T_ROW
    slack = _align_up(r2t_t) - r2t_t
    g_t = 36 * rows * G_ROW
    assert g_t > 3 * MIB and slack < 2 * MIB and g_t > slack, "32 seats: g (3.48 MiB) no longer fits req_to_token's slack -- it takes a 20 MiB segment of its own (managed, slack kept)"
    assert 36 * 17 * G_ROW < slack, "16 seats: it did fit (the boot's defect); 8 seats: g < 1 MiB, the small pool"
    assert 36 * 9 * G_ROW < MIB
