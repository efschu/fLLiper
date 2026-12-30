# SPDX-License-Identifier: Apache-2.0
"""formhp-attnstage-compact-1103: the staged extend stages only the cells its top-k indices name. The kernel's arithmetic is the same on the compact buffer as on the whole
sequence (same values, same order), so the CPU twin of the kernel -- the validity / visible rules of ``_sparse_gqa_chunk_prefill`` on gathered rows -- must give
``torch.equal`` out AND lse on both paths. CPU only; what only a GPU can check is listed in the last test's docstring."""

from __future__ import annotations

import inspect
import re
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    fe.reset_for_tests()
    ks._STAGE["topk_cells"] = 0
    ks._STAGE["row_bytes"] = 0
    ks._STAGE["reqs"] = ()
    ks.take_attn_stage()
    yield
    ks._STAGE["topk_cells"] = 0
    ks._STAGE["row_bytes"] = 0
    ks._STAGE["reqs"] = ()
    ks.take_attn_stage()
    fe.reset_for_tests()


def kernel_twin(q, k, v, idx, kv_len, scale):
    """The arithmetic of ``_sparse_gqa_chunk_prefill`` on tightly packed ``k`` / ``v`` of ``[rows, kv_heads, dim]``: per query row ``r`` of ``m`` the first
    ``min(topk, r + kv_len - m + 1)`` index columns, a lane counts only when ``0 <= token < kv_len``; scores in fp32, softmax over the lanes in the given order.
    ``idx`` is ``[m, topk]`` (shared by the groups) or ``[m, kv_heads, topk]``. Returns ``(out [m, H, D], lse [m, H])``."""
    m, H, D = q.shape
    KH = k.shape[1]
    G = H // KH
    topk = idx.shape[-1]
    out = torch.zeros(m, H, D, dtype=torch.float32)
    lse = torch.full((m, H), float("-inf"), dtype=torch.float32)
    for r in range(m):
        visible = r + kv_len - m + 1
        row_topk = min(topk, visible)
        for g in range(KH):
            tok = (idx[r, g] if idx.dim() == 3 else idx[r])[:row_topk].to(torch.int64)
            ok = (tok >= 0) & (tok < kv_len)
            if not bool(ok.any()):
                continue
            t = tok[ok]
            for h in range(g * G, (g + 1) * G):
                s = (k[t, g].to(torch.float32) @ q[r, h].to(torch.float32)) * scale
                mx = s.max()
                p = torch.exp(s - mx)
                den = p.sum()
                out[r, h] = (p[:, None] * v[t, g].to(torch.float32)).sum(0) / den
                lse[r, h] = mx + torch.log(den)
    return out, lse


def make(n, m, topk, kh=2, h=4, d=8, three=False, seed=0, dtype=torch.int32):
    g = torch.Generator().manual_seed(seed)
    pool_rows = 2 * n + 16
    kpool = torch.randn(pool_rows, kh, d, generator=g)
    vpool = torch.randn(pool_rows, kh, d, generator=g)
    slots = torch.randperm(pool_rows, generator=g)[:n].to(torch.int32)         # req_to_token row: the sequence's cells are scattered through the pool
    q = torch.randn(m, h, d, generator=g)
    shape = (m, kh, topk) if three else (m, topk)
    idx = torch.randint(0, n, shape, generator=g, dtype=torch.int64)
    idx[..., 0] = n - m                                                          # a chunk-internal token (the chunk's own first row) is always named
    idx[..., 1] = n - 1                                                          # the newest cell
    idx[..., 2] = idx[..., 3]                                                    # a duplicate lane
    idx[..., topk - 1] = -1                                                      # a -1 lane
    idx[..., topk - 2] = n + 5                                                   # an out-of-range lane (position >= kv_len: no row)
    return kpool, vpool, slots, q, idx.to(dtype)


def gather(pool, idx):
    """``LayerStream.gather_rows``: the pool rows ``idx`` (< 0 gives a zero row)."""
    out = torch.zeros(idx.shape[0], *pool.shape[1:])
    ok = idx >= 0
    out[ok] = pool[idx[ok].to(torch.int64)]
    return out


def compact_path(kpool, vpool, slots, idx, n, m):
    cells = m * (idx.numel() // m)
    uniq, new_idx, count = ks.compact_topk(idx, n)
    cell = uniq[:cells]
    rows = torch.where(cell >= 0, slots.index_select(0, cell.clamp(min=0)).to(torch.int64), torch.full_like(cell, -1)).to(torch.int32)
    return gather(kpool, rows), gather(vpool, rows), new_idx, int(count), uniq


@pytest.mark.parametrize("n,m,topk,three,dtype", [(4000, 8, 64, False, torch.int32), (4000, 8, 64, True, torch.int32), (9001, 5, 128, False, torch.int64),
                                                  (300, 4, 64, False, torch.int32), (257, 1, 16, True, torch.int32)])
def test_compact_staging_is_bit_identical_to_the_whole_sequence_out_and_lse(n, m, topk, three, dtype):
    kpool, vpool, slots, q, idx = make(n, m, topk, three=three, dtype=dtype, seed=n)
    k_full, v_full = gather(kpool, slots.to(torch.int64)), gather(vpool, slots.to(torch.int64))
    out_a, lse_a = kernel_twin(q, k_full, v_full, idx, n, 0.37)
    k_c, v_c, new_idx, count, uniq = compact_path(kpool, vpool, slots, idx, n, m)
    out_b, lse_b = kernel_twin(q, k_c, v_c, new_idx, n, 0.37)               # kv_len stays the TRUE length: the validity / visible rules read it
    assert torch.equal(out_a, out_b) and torch.equal(lse_a, lse_b)
    named = idx[(idx >= 0) & (idx < n)].unique()
    assert count == named.numel() and torch.equal(uniq[:count], named.to(torch.int64).sort().values) and bool((uniq[count:] == -1).all())
    assert new_idx.shape == idx.shape and new_idx.dtype == idx.dtype
    assert bool((new_idx[(idx < 0) | (idx >= n)] == -1).all()) and int(new_idx.max()) < count
    assert torch.equal(uniq[new_idx[new_idx >= 0].to(torch.int64)], idx[new_idx >= 0].to(torch.int64))   # every lane still names the same cell


def test_every_lane_invalid_stages_nothing_and_a_single_cell_works():
    idx = torch.full((3, 16), -1, dtype=torch.int32)
    uniq, new_idx, count = ks.compact_topk(idx, 100)
    assert int(count) == 0 and bool((uniq == -1).all()) and bool((new_idx == -1).all())
    idx = torch.full((2, 8), 41, dtype=torch.int32)
    uniq, new_idx, count = ks.compact_topk(idx, 100)
    assert int(count) == 1 and int(uniq[0]) == 41 and bool((new_idx == 0).all())


def test_compaction_has_no_data_dependent_shape_or_host_read():
    """AST, not text: the docstring names what the function avoids. No call of a data-dependent / host-reading torch op in the code of ``compact_topk``."""
    import ast
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(ks.compact_topk)))
    banned = {"unique", "item", "nonzero", "tolist", "masked_select", "cpu", "numpy"}
    called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert not (called & banned), called & banned
    assert not any(isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Name) and n.slice.id in ("valid", "is_new") for n in ast.walk(tree))   # no boolean-mask indexing


def test_staged_cells_follows_the_buffer_bound_and_the_price_equals_the_staging():
    """formhp-attncompact-always-1103: the buffer is min(n, m c) once the width is known (no ``2 m c <= n`` gate any more); the price is that buffer + the scratch
    of the path the backend takes for the shapes."""
    ks.note_geometry(512)                                                    # 512 B of K per cell, 1 KiB of K + V
    assert ks.staged_cells(525000, 64) == 525000                              # topk cells per row unknown yet: the whole sequence (the safe side)
    ks.note_topk_cells(2048)
    assert ks.staged_cells(525000, 64) == 64 * 2048                           # min(n, m c)
    assert ks.staged_cells(130000, 64) == 130000                              # m c = 131072 > n: the buffer is the sequence (compacted all the same)
    assert ks.staged_cells(525000, 64, 1) == 64                               # an explicit cells-per-row (the backend passes its own)
    scr = ks.compact_scratch_bytes(64 * 2048, 4, 525000)                      # review F2: the index scratch is booked with the buffer
    assert ks.staging_need_bytes(64, 525000 - 64) == 64 * 2048 * 1024 + scr
    scr2 = ks.compact_scratch_bytes(64 * 2048, 4, 100064)
    assert ks.staging_need_bytes(64, 100000) == 100064 * 1024 + scr2          # m c > n: the buffer n + the scratch (the uplink carries the named cells only)
    ks.set_pass_requests([(525000 - 64, 64), (130000, 64)])
    assert ks.staging_need_bytes(64, 0) == max(64 * 2048 * 1024 + scr, 130064 * 1024 + ks.compact_scratch_bytes(64 * 2048, 4, 130064))
    ks.set_pass_requests(())


def test_the_switch_off_stages_the_whole_sequence(monkeypatch):
    ks.note_geometry(512)
    ks.note_topk_cells(2048)
    monkeypatch.setattr(ks, "compact_on", lambda: False)
    assert ks.staged_cells(525000, 64) == 525000 and ks.staging_need_bytes(64, 524936) == 525000 * 1024


def test_the_default_is_on():
    from flliper.srt.environ import envs

    assert bool(envs.FLLIPER_FORMHP_KV_STAGE_COMPACT.get()) is True and ks.compact_on() is True


def test_take_reports_compact_calls_buffer_cells_and_the_feature_effect_line():
    class Ev:
        def query(self):
            return True

    ks.note_topk_cells(2048)                                                   # review F3: the calls are only eligible when the width is known
    ks.note_attn_stage(525000, 64, 128 << 20, 0.4, 0.9)
    ks.note_compact(525000, 131072, (torch.tensor([9000], dtype=torch.int64), Ev()))
    ks.note_attn_stage(525000, 64, 128 << 20, 0.5, 1.0)
    ks.note_compact(525000, 131072, (torch.tensor([8000], dtype=torch.int64), Ev()))
    line = ks.take_attn_stage()
    assert "attn_compact=2/2" in line and "attn_buf_cells=262144/1050000" in line and "attn_uniq=17000/2" in line, line
    now = __import__("time").monotonic()
    fe._STATE["t0"] = now
    lines = [ln for ln in fe.tick(now + 61) if " name=attn-stage-compact " in ln]
    assert lines and "staged_over_seq" in lines[0], lines


def test_effect_line_flags_a_long_prefix_staged_whole():
    now = __import__("time").monotonic()
    import flliper.srt.feature_effect_lines as fel

    fel.attn_stage_compact(12, 0, 0, 0, -1.0, 525000, 4.0, 10.0, 250.0)
    fe._STATE["t0"] = now
    lines = [ln for ln in fe.tick(now + 61) if " name=attn-stage-compact " in ln]
    assert lines and "IMPL_GAP" in lines[0], lines


def test_the_backend_uses_the_compact_buffer_and_keeps_kv_lens_and_cu_q():
    """Only a GPU can check: (1) the Triton ``_sparse_gqa_chunk_prefill`` on the compact buffer equals the whole-sequence call bit for bit (this file proves the gather /
    renumbering on its CPU twin); (2) ``formhp_kvs_gather`` writes a zero row for an index < 0 without reading the host copy; (3) the sort / bitmap compaction on a
    device vector inside the eager break (time, and no stream wait); (4) the pinned count copy + event read at the take; (5) the staged MiB the periodic KVSTREAM
    line and the CHUNK-FIT price report agree (no UNDER-PRICED). formhp-attncompact-always-1103: cu_q / cu_k / kv_lens are views of the per-call meta tensor (P5)."""
    from flliper.srt.layers.attention import qwen_sparse_attn_backend as qb

    src = inspect.getsource(qb.QwenSparseAttnBackend._forward_streamed_prefix_extend)
    i_c = src.index("compact_cells(ti, n, n_buf)")
    i_g = src.index('ls.gather_rows(slots, "k"', i_c)                       # the gather AFTER the compaction branch (the staged rows are the compact ones)
    # ... and the kernel gets the renumbered indices after it (formhp-stagepersist-1103: inside the lease's try; since formhp-kvint8 the ck call sits in the
    # ``else`` of the int8 branch: indentation-agnostic)
    i_k = re.search(r"v_i,\n\s+ti_k,", src[i_g:]).start() + i_g
    assert i_c < i_g < i_k
    assert "stage_plan(n, m, cpr," in src[:i_c]
    assert "meta[i, 0:2]" in src[i_k:] and "meta[i, 2:4]" in src[i_k:] and "meta[i, 3:4]" in src[i_k:] and "max_q=m" in src[i_k:]


def test_a_new_geometry_forgets_the_index_width_so_the_price_is_whole_again():
    """The width is learned from the first extend call and kept in module state; ``note_geometry`` (pool build, and every test fixture of the pricing tests) resets it:
    until the next call the staging is priced as the whole sequence, the safe side."""
    ks.note_geometry(512)
    ks.note_topk_cells(4)
    assert ks.staged_cells(300000, 4096) == 300000 or ks.staged_cells(300000, 4096) == 4096 * 4          # (2 * 4096 * 4 <= 300000: compact)
    ks.note_geometry(512)
    assert ks._STAGE["topk_cells"] == 0 and ks.staged_cells(300000, 4096) == 300000
    assert ks.staging_need_bytes(rows=4096, prefix=300000 - 4096) == 300000 * 1024


def test_the_chunk_fit_booking_in_the_compact_state_is_never_negative_and_never_below_the_staged_buffer():
    """The kvstream_1102 pin ``ctx_term >= 0`` subtracted the WHOLE-sequence staging from the price; with the width learned (compaction applies) the price is the compact
    buffer, so that subtraction goes negative -- the test's arithmetic, not the booking: ``effective_need_bytes`` is max(0, raw - credit) + the staging price. Pinned here:
    the booking is >= 0, >= the compact buffer the backend stages (m x width x 1 KiB), and is exactly the memo-free part plus that buffer."""
    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_pfpool as pp

    try:
        ks.note_geometry(512)
        ks.note_topk_cells(2048)
        pp.set_pass_prefix(500_000)
        need = cf.effective_need_bytes(64, None)
        buf = ks.staged_cells(500_000 + 64, 64) * 1024                         # what the backend stages for this pass
        assert buf == 64 * 2048 * 1024 < (500_000 + 64) * 1024                  # compact applies at this prefix
        # review F1: priced at min(n, m c) (monotone in n since formhp-attncompact-always-1103); review F2: plus the index scratch
        scr = ks.compact_scratch_bytes(64 * 2048, 4, 500_064)
        assert need >= buf >= 0 and cf._kv_staging(64) == ks.staging_need_bytes(64, 500_000) == buf + scr
        ks.note_geometry(512)                                                   # width unknown again: priced whole
        assert cf._kv_staging(64) == (500_000 + 64) * 1024
        ks.note_geometry(0)
        assert cf._kv_staging(64) == 0
    finally:
        pp.set_pass_prefix(0)
        ks.note_geometry(0)


def test_review_f1_the_price_never_falls_below_the_staging_of_any_shorter_prefix():
    """formhp-attnstage-price-1103 (review F1): staged_cells drops from n to m c at n = 2 m c; a forecast prefix that is too high must still book >= what any actual
    shorter prefix stages (the L2/L3-evicted match: forecast 600k, actual 200k, m 64, c 2048)."""
    ks.note_geometry(512)
    ks.note_topk_cells(2048)
    m = 64
    for forecast in (100_000, 262_144, 300_000, 600_000, 1_000_000):
        price = ks.priced_cells(forecast, m)
        assert price <= forecast
        for actual in range(m, forecast + 1, 997):
            assert ks.staged_cells(actual, m) <= price, (forecast, actual)
    assert ks.staging_need_bytes(64, 600_000 - 64) >= ks.staged_cells(200_064, 64) * 1024


def test_review_f2_the_index_scratch_is_in_the_price_and_in_the_ran_note():
    """Review F2: ``compact_topk`` keeps about ten int64-sized temporaries per index lane alive on top of the compact buffer, and the slot conversion adds the
    int64/int32 chain -- the CHUNK-FIT price must book them (else the compact case is systematically under-priced toward an OOM), and the backend must note
    them into ``note_staged`` so ``priced >= ran`` compares the same bytes. Exact from lane count and dtype, so the term is a computed sum, not a surcharge."""
    ks.note_geometry(512)
    ks.note_topk_cells(2048)
    lanes = 64 * 2048
    scr = ks.compact_scratch_bytes(lanes)
    assert scr > 0 and 75 * lanes <= scr <= 130 * lanes                       # ~8-10 % of the buffer the lanes stage (lanes x 1 KiB of K + V)
    assert scr == ks.compact_scratch_bytes(lanes, 4) and ks.compact_scratch_bytes(0) == 0
    assert ks.compact_scratch_bytes(lanes, 8) < ks.compact_scratch_bytes(lanes, 4)   # an already-int64 index needs no dtype-conversion copies
    scr_n = ks.compact_scratch_bytes(lanes, 4, 525000)
    assert ks.staging_need_bytes(64, 525000 - 64) == lanes * 1024 + scr_n     # (a) the compact-case price carries the scratch of the path for these shapes
    ks.note_geometry(512)                                                     # width unknown: the whole sequence, no scratch
    assert ks.staging_need_bytes(64, 100000) == (100000 + 64) * 1024
    # (b) the ran side: the backend adds the exact term into note_staged (its lane count and real dtype there), so the staging line sees it
    from flliper.srt.layers.attention import qwen_sparse_attn_backend as qb
    import inspect

    src = inspect.getsource(qb.QwenSparseAttnBackend._forward_streamed_prefix_extend)
    assert "n_buf, compact, _scr = _kvstream.stage_plan(" in src
    # formhp-stagepersist-1103: the per-call buffer notes its tensors' bytes, the persistent pair the bytes THIS call made (capacity at the first call, 0 after) -- both + the scratch
    assert "int(k_i.numel() * k_i.element_size() + v_i.numel() * v_i.element_size()) if lease is None else lease.new_bytes) + _scr)" in src


def test_review_f3_only_eligible_calls_are_judged_and_none_at_all_is_no_data():
    """Review F3: ``staged_over_seq <= 0.5`` is trivially met wherever the gate let compaction run; rounds whose calls all had ``2 m c > n`` (every big
    chunk-prefill of 1600 rows x 2048 at n < 6.5M, every 64-row chunk at 64k-262k) must not drive the verdict. No eligible call = NO_EFFECT (the framework's
    no-data word); eligible calls that still staged whole at a long prefix = IMPL_GAP."""
    import time

    import flliper.srt.feature_effect_lines as fel

    now = time.monotonic()
    fel.attn_stage_compact(12, 0, 0, 0, -1.0, 525000, 4.0, 10.0, 250.0, eligible=0)     # gate never held: compaction correctly stayed off
    fe._STATE["t0"] = now
    lines = [ln for ln in fe.tick(now + 61) if " name=attn-stage-compact " in ln]
    assert lines and "verdict=NO_EFFECT" in lines[0] and "eligible=0" in lines[0], lines
    fe.reset_for_tests()
    fel.attn_stage_compact(12, 0, 0, 0, -1.0, 525000, 4.0, 10.0, 250.0, eligible=12)    # the gate held and NOTHING compacted
    fe._STATE["t0"] = now
    lines = [ln for ln in fe.tick(now + 61) if " name=attn-stage-compact " in ln]
    assert lines and "verdict=IMPL_GAP" in lines[0], lines


def test_review_f4_the_instrument_lists_are_bounded_and_the_discard_take_emits_nothing():
    ks.take_attn_stage()
    for _ in range(ks._ATT_CAP + 50):
        ks.note_attn_stage(1000, 1, 1024, 0.0, 0.0, ev=(None, None, None))
        ks.note_compact(1000, 10, (None, None))
    assert len(ks._ATT["ev"]) == ks._ATT_CAP and len(ks._ATT["cmp_cnt"]) == ks._ATT_CAP
    assert ks.take_attn_stage(emit=False) == "" and ks._ATT["calls"] == 0 and ks._ATT["ev"] == [] and ks._ATT["cmp_cnt"] == []
