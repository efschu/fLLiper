# SPDX-License-Identifier: Apache-2.0
"""formhp-attncompact-always-1103 (P1 + P5).

P1: the staged extend compacts whenever the index width is known (buffer ``min(n, m c)``; only the named cells cross the uplink) -- the old gate ``2 m c <= n``
kept it off for every 182-row pass at a 406k prefix (boot 230au: FEATURE-EFFECT attn-stage-compact ``eligible=0`` of 264 calls). Large lane counts take the
bitmap compaction (O(n) scratch). Both paths give the kernel the same values in the same order as the whole sequence: ``torch.equal`` of out AND lse on the
CPU twin of ``_sparse_gqa_chunk_prefill``.
P5: the kernel metadata comes from one pinned tensor per call (no pageable ``torch.tensor(..., device=cuda)``, no ``.item()``).
CPU only (CUDA_VISIBLE_DEVICES=)."""

from __future__ import annotations

import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402

from test_formhp_attnstage_compact_1103 import gather, kernel_twin  # noqa: E402  (the CPU twin of the kernel and of gather_rows)


@pytest.fixture(autouse=True)
def _clean():
    fe.reset_for_tests()
    ks.note_geometry(0)
    ks._STAGE["reqs"] = ()
    ks._STAGE["priced"] = 0
    ks.take_attn_stage(emit=False)
    yield
    ks.note_geometry(0)
    ks._STAGE["reqs"] = ()
    ks._STAGE["priced"] = 0
    ks.take_attn_stage(emit=False)
    fe.reset_for_tests()


def _indices(n, m, topk, seed, three=False, dtype=torch.int32, invalid_share=0.0):
    g = torch.Generator().manual_seed(seed)
    shape = (m, 2, topk) if three else (m, topk)
    idx = torch.randint(0, n, shape, generator=g, dtype=torch.int64)
    idx[..., 0] = n - m                                                          # a chunk-internal cell
    idx[..., 1] = n - 1                                                          # the newest cell
    idx[..., 2] = idx[..., 3]                                                    # a duplicate lane
    idx[..., topk - 1] = -1                                                      # a -1 lane
    idx[..., topk - 2] = n + 5                                                   # a lane >= n
    if invalid_share > 0:
        bad = torch.rand(shape, generator=g) < invalid_share
        idx[bad] = -1
        idx[..., 0] = n - m
    return idx.to(dtype)


@pytest.mark.parametrize("n,m,topk,three,dtype,inv,chunk", [
    (4000, 8, 64, False, torch.int32, 0.0, None),
    (4000, 8, 64, True, torch.int32, 0.0, 37),          # several lane steps, a step that does not divide the lanes
    (9001, 5, 128, False, torch.int64, 0.0, 100),
    (300, 64, 64, False, torch.int32, 0.0, 1000),       # m c >> n: the buffer is the whole sequence
    (500, 40, 64, False, torch.int32, 0.95, 64),        # mostly invalid lanes
    (257, 1, 16, True, torch.int32, 0.0, None),
])
def test_bitmap_compaction_equals_the_sort_compaction(n, m, topk, three, dtype, inv, chunk):
    idx = _indices(n, m, topk, seed=n + m, three=three, dtype=dtype, invalid_share=inv)
    lanes = idx.numel()
    nb = min(n, lanes)
    u_s, new_s, c_s = ks.compact_topk(idx, n)
    u_b, new_b, c_b = ks.compact_topk_bitmap(idx, n, nb, chunk=chunk)
    assert int(c_s) == int(c_b) and c_b.dtype == torch.int64 and c_b.dim() == 0
    assert torch.equal(u_s[:nb], u_b) and u_b.shape == (nb,)
    assert torch.equal(new_s, new_b) and new_b.dtype == idx.dtype and new_b.shape == idx.shape
    named = idx[(idx >= 0) & (idx < n)].to(torch.int64).unique()
    assert int(c_b) == named.numel() and torch.equal(u_b[: int(c_b)], named) and bool((u_b[int(c_b):] == -1).all())


def test_bitmap_edge_cases_every_lane_invalid_one_cell_empty_sequence():
    idx = torch.full((3, 16), -1, dtype=torch.int32)
    cells, new, count = ks.compact_topk_bitmap(idx, 100, 48)
    assert int(count) == 0 and bool((cells == -1).all()) and bool((new == -1).all())
    idx = torch.full((2, 8), 41, dtype=torch.int32)
    cells, new, count = ks.compact_topk_bitmap(idx, 100, 16)
    assert int(count) == 1 and int(cells[0]) == 41 and bool((cells[1:] == -1).all()) and bool((new == 0).all())
    cells, new, count = ks.compact_topk_bitmap(torch.tensor([[0, 3]], dtype=torch.int32), 0, 0)
    assert int(count) == 0 and cells.numel() == 0 and bool((new == -1).all())


@pytest.mark.parametrize("path", ["sort", "bitmap"])
@pytest.mark.parametrize("n,m,topk,three,inv", [(3000, 6, 64, False, 0.0), (3000, 6, 64, True, 0.0), (200, 48, 32, False, 0.0), (700, 30, 64, False, 0.9)])
def test_compact_staging_through_either_path_is_bit_identical_to_the_whole_sequence(path, n, m, topk, three, inv, monkeypatch):
    """The whole staged extend on the CPU twin: m small (buffer m c < n) and m large (m c >= n, buffer = n), -1 / >= n / duplicate / mostly invalid lanes."""
    g = torch.Generator().manual_seed(n * 7 + m)
    kh, h, d = 2, 4, 8
    pool_rows = 2 * n + 16
    kpool, vpool = torch.randn(pool_rows, kh, d, generator=g), torch.randn(pool_rows, kh, d, generator=g)
    slots = torch.randperm(pool_rows, generator=g)[:n].to(torch.int32)
    q = torch.randn(m, h, d, generator=g)
    idx = _indices(n, m, topk, seed=n + 3 * m, three=three, invalid_share=inv)
    out_a, lse_a = kernel_twin(q, gather(kpool, slots.to(torch.int64)), gather(vpool, slots.to(torch.int64)), idx, n, 0.37)
    monkeypatch.setattr(ks, "compact_path", lambda *a, **k: path)
    nb = min(n, idx.numel())
    cells, new_idx, count, got = ks.compact_cells(idx, n, nb)
    assert got == path and cells.shape == (nb,)
    rows = slots.index_select(0, cells.clamp(min=0))                       # the backend's slot conversion
    rows.masked_fill_(cells < 0, -1)
    out_b, lse_b = kernel_twin(q, gather(kpool, rows), gather(vpool, rows), new_idx, n, 0.37)
    assert torch.equal(out_a, out_b) and torch.equal(lse_a, lse_b)
    assert int((rows >= 0).sum()) == int(count)                             # the uplink rows = the named cells, nothing else reads the host


def test_red_without_the_fix_a_182_row_pass_at_406k_compacts_and_is_eligible():
    """ROT ohne Fix: the old gate ``2 m c <= n`` made this call ineligible (182 x 2051 x 2 = 746564 > 406124) -- staged whole, eligible 0 (boot 230au)."""
    n, m, cpr = 406_124, 182, 2051
    ks.note_geometry(512)
    ks.note_topk_cells(cpr)
    assert ks.staged_cells(n, m) == m * cpr == 373_282
    ks.note_attn_stage(n, m, 1 << 20, 0.1, 0.1)
    assert ks._ATT["elig"] == 1


def test_stage_plan_compacts_within_the_booking_and_the_first_pass_never_stages_above_it():
    n, m, cpr = 406_124, 182, 2051
    ks.note_geometry(512)
    ks.note_topk_cells(cpr)
    nb, compact, scr = ks.stage_plan(n, m, cpr)                             # no pass priced with this width yet (priced_cpr 0): only if it fits the whole booking
    assert compact and nb == m * cpr and nb * 1024 + scr <= n * 1024         # 373282 KiB + 13.2 MB <= 406124 KiB: fits
    nb, compact, scr = ks.stage_plan(200_000, 182, cpr)                      # m c > n: buffer n + scratch > the whole booking -> stays whole in the first pass
    assert (nb, compact, scr) == (200_000, False, 0)
    ks.note_priced(ks.staging_need_bytes(182, 200_000 - 182))                # a pass priced WITH the width
    assert ks._STAGE["priced_cpr"] == cpr
    nb, compact, scr = ks.stage_plan(200_000, 182, cpr)
    assert compact and nb == 200_000 and nb * 1024 + scr <= ks.priced()      # the booking covers buffer + scratch
    nb, compact, scr = ks.stage_plan(200_000, 182, cpr + 1)                  # a wider index than the booking knew: back to the whole-booking rule
    assert not compact
    ks.note_geometry(512)                                                    # a new geometry forgets the priced width
    assert ks._STAGE["priced_cpr"] == 0
    from flliper.srt import formhp_kvstream as _k

    assert _k.stage_plan(n, m, 0) == (n, False, 0)                           # width unknown: whole


def test_switch_off_stages_whole(monkeypatch):
    ks.note_geometry(512)
    ks.note_topk_cells(2051)
    ks.note_priced(1)
    monkeypatch.setattr(ks, "compact_on", lambda: False)
    assert ks.stage_plan(406_124, 182, 2051) == (406_124, False, 0) and ks.staged_cells(406_124, 182) == 406_124


@pytest.mark.parametrize("m,cpr", [(1, 2051), (8, 2051), (64, 2048), (182, 2051), (1024, 2051), (2287, 2051)])
def test_review_f1_the_price_bounds_buffer_plus_scratch_of_every_shorter_prefix(m, cpr):
    """Review F1 holds by monotonicity: the price at a forecast prefix >= what the backend allocates (buffer + scratch, ``stage_plan``) at ANY shorter actual one."""
    ks.note_geometry(512)
    ks.note_topk_cells(cpr)
    ks.note_priced(1)                                                        # a pass priced with the width: the backend compacts
    for forecast in (m + 10, 50_000, 262_144, 406_124 + m, 1_000_000):
        price = ks._seq_price_bytes(forecast, m)
        prev = 0
        for actual in list(range(m, forecast + 1, max(1, forecast // 211))) + [forecast]:
            nb, compact, scr = ks.stage_plan(actual, m, cpr)
            ran = nb * ks.staging_cell_bytes() + scr
            assert ran <= price, (forecast, actual, ran, price)
            p_a = ks._seq_price_bytes(actual, m)
            assert p_a >= prev and p_a == ran                                # monotone, and the price of a prefix IS what that prefix allocates
            prev = p_a


def test_scratch_per_lane_and_path_choice():
    """The scratch numbers the report quotes; the path with the smaller scratch is taken, and the bitmap path stays O(n) + the renumbered indices."""
    L = 182 * 2051
    assert ks.compact_path(L, 406_124) == "bitmap"
    assert ks.compact_path(8 * 2051, 406_124) == "sort"                       # few lanes against a long sequence: the sort is cheaper
    s_sort = ks._sort_scratch(L, 4, L, 4)
    s_bm = ks._bitmap_scratch(L, 4, 406_124, L, 4)
    assert ks.compact_scratch_bytes(L, 4, 406_124) == min(s_sort, s_bm) == s_bm < s_sort
    assert s_sort == 79 * L + 8                                               # 75 + the int32 cast per lane + the trash slot
    big = 2287 * 2051                                                         # a 2287-row chunk at 351k: lanes >> n, the bitmap keeps the temporaries per step
    s_big = ks._bitmap_scratch(big, 4, 351_407, 351_407, 4)
    assert s_big < 79 * big / 3 and s_big >= big * 4                          # the renumbered indices (4 B/lane) are its only lane term


def test_take_reports_the_uplink_share_and_counts_the_compact_bytes_from_the_device_count():
    class Ev:
        def query(self):
            return True

    ks.note_geometry(512)
    ks.note_topk_cells(2051)
    before = ks._STAGE["bytes_total"]
    ks.note_attn_stage(406_124, 182, 373_282 << 10, 0.4, 0.9, eligible=True, compacted=True)
    ks.note_compact(406_124, 373_282, (torch.tensor([20_000], dtype=torch.int64), Ev()))
    ks.note_attn_stage(100_000, 10, 100_000 << 10, 0.4, 0.9, eligible=False, compacted=False)
    line = ks.take_attn_stage()
    assert "attn_compact=1/2" in line and "attn_uniq=20000/1" in line and f"attn_uplink_mib={(120_000 * 1024) >> 20}" in line, line
    assert ks._STAGE["bytes_total"] - before == 20_000 * 1024                  # the compact call's named cells (K + V); the whole call's bytes book in gather_rows
    now = __import__("time").monotonic()
    fe._STATE["t0"] = now
    lines = [ln for ln in fe.tick(now + 61) if " name=attn-stage-compact " in ln]
    assert lines and "eligible=1" in lines[0] and "uniq_over_n_p50=0.05" in lines[0], lines
    assert "p50=0.24" in lines[0], lines                                       # metric = uplink cells 120000 / sequence cells 506124


def test_p5_meta_equals_the_old_tensors_and_the_backend_has_no_sync_left():
    meta = ks.extend_meta(torch.device("cpu"), [406_124, 77], [182, 5])
    assert meta.dtype == torch.int32 and meta.shape == (2, 4)
    for i, (n, m) in enumerate([(406_124, 182), (77, 5)]):
        assert torch.equal(meta[i, 0:2], torch.tensor([0, m], dtype=torch.int32))
        assert torch.equal(meta[i, 2:4], torch.tensor([0, n], dtype=torch.int32))
        assert torch.equal(meta[i, 3:4], torch.tensor([n], dtype=torch.int32))
        assert meta[i, 0:2].is_contiguous() and meta[i, 3:4].is_contiguous()
    import ast
    import textwrap

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as qb
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    tree = ast.parse(textwrap.dedent(inspect.getsource(qb.QwenSparseAttnBackend._forward_streamed_prefix_extend)))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert not [c for c in calls if c.func.attr in ("tensor", "item") and isinstance(c.func.value, ast.Name) and c.func.value.id in ("torch",)]
    assert not [c for c in calls if c.func.attr == "item"]
    ck = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sparse_gqa_fwd_interface_triton_ck"]
    assert len(ck) == 1 and any(k.arg == "max_q" for k in ck[0].keywords)
    src = inspect.getsource(sa.sparse_gqa_fwd_interface_triton_ck)
    assert "if max_q is None:\n        max_q = int((cu_q[1:] - cu_q[:-1]).max().item())" in src      # the device read only without a host max_q
    tree = ast.parse(textwrap.dedent(inspect.getsource(ks.compact_topk_bitmap)))
    banned = {"unique", "item", "nonzero", "tolist", "masked_select", "cpu", "numpy"}
    called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert not (called & banned), called & banned


def test_p5_meta_is_built_once_per_pass_and_rebuilt_when_the_lengths_change():
    import types

    fb = types.SimpleNamespace()
    a = ks.extend_meta_for(fb, torch.device("cpu"), [406_124], [182])
    b = ks.extend_meta_for(fb, torch.device("cpu"), [406_124], [182])            # the next QSA layer of the same pass
    assert a is b
    c = ks.extend_meta_for(fb, torch.device("cpu"), [406_306], [100])            # a new pass on a reused batch object
    assert c is not a and torch.equal(c[0], torch.tensor([0, 100, 0, 406_306], dtype=torch.int32))

    class Frozen:
        __slots__ = ()

    d = ks.extend_meta_for(Frozen(), torch.device("cpu"), [10], [2])
    assert torch.equal(d[0], torch.tensor([0, 2, 0, 10], dtype=torch.int32))
