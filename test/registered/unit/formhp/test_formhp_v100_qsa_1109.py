"""v100qsa-1109: the V100 stage's QSA side.

D1 (R-B): the warm-up / capture scratch request writes its compressed index keys INSIDE its one indexer page (cells wrap like kv_loc);
without the wrap a width-4096 prime wrote up to iscratch_cell + 1023 -- out of the pool, a device fault at the first real QSA run.
Everything here is a TOLERANCE or structure check; nothing asserts bit equality of a computation.
"""

from __future__ import annotations

import dataclasses
import os
import sys
import threading
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_pf2b_compute_1cat_1110 as S  # noqa: E402  (the compute tests' CPU doubles: FakeOps, ToyParts, make_stage, spec_dict, _service ...)

from flliper.srt import formhp_pf2b_compute_1cat as VS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


def _pages(page: int, reqs=((0, 0, 20), (1, 0, 8))):
    g = dict(VS.G)
    g["kv_page"] = page
    return VS.Pages(list(reqs), g)


def _prime(W: int, n: int, page: int):
    pages = _pages(page)
    m = VS.Meta(W, n, ppr=pages.ppr, ippr=pages.ippr, dev="cpu", pin=False, ring=1)
    img = m.prime_image(pages)
    v = {nm: m._view(img, nm) for nm in m.spans}
    return pages, m, v


def _assert_prime_inside(W, n, page):
    pages, m, v = _prime(W, n, page)
    pool = pages.ipages_total * pages.page
    lo, hi = pages.iscratch_cell, pages.iscratch_cell + pages.page
    il = v["idx_loc"][:W]
    assert int(il.min()) >= lo and int(il.max()) < hi <= pool, (int(il.min()), int(il.max()), lo, hi, pool)
    ck = v["ck_cell"][: m.n_ck]
    assert m.n_ck > 0 or W < 4 * n
    if m.n_ck:
        assert int(ck.min()) >= lo and int(ck.max()) < hi <= pool
    ce = v["ck_end"][:W]
    ce = ce[ce >= 0]                                               # the pre-indexer's cells (design 4.2) obey the same bound
    if ce.numel():
        assert int(ce.min()) >= lo and int(ce.max()) < hi <= pool, (int(ce.min()), int(ce.max()), lo, hi, pool)


@pytest.mark.parametrize("page", [64, 16])
@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("W", [8, 64, 1000, 2048, 4096, 8192])
def test_prime_cells_stay_in_the_scratch_indexer_page(W, n, page):
    """EVERY target cell of the prime (idx_loc of every row, ck_cell of the group starts) lies inside the scratch page, hence inside the pool
    (``ipages_total * page`` cells)."""
    if n > W:
        pytest.skip("more requests than rows")
    _assert_prime_inside(W, n, page)


def test_mutant_without_the_wrap_is_caught(monkeypatch):
    """The pre-fix code (D1): no ``% page`` for the scratch request, in the idx_loc AND the ck cells -- the check above turns red."""
    real = VS.group_store_locs
    monkeypatch.setattr(VS, "group_store_locs", lambda pos, end, R, icell0, scratch, wrap=None: real(pos, end, R, icell0, scratch))
    with pytest.raises(AssertionError):
        _assert_prime_inside(4096, 1, 64)
    monkeypatch.undo()
    monkeypatch.setattr(VS.Pages, "icell", lambda self, r, j: self.icell0(r) + j)
    with pytest.raises(AssertionError):
        _assert_prime_inside(4096, 1, 64)


def test_the_device_test_layout_w4096_would_have_overrun_the_pool():
    """The layout of the first device test (layers [4,8), requests 4096/2048/8192/6144): the pool has 5184 cells, W=4096 reached 6143."""
    pages = VS.Pages([(0, 0, 4096), (1, 0, 2048), (2, 0, 8192), (3, 0, 6144)], VS.G)
    assert pages.ipages_total * pages.page == 5184 and pages.iscratch_cell == 5120
    m = VS.Meta(4096, 1, ppr=pages.ppr, ippr=pages.ippr, dev="cpu", pin=False, ring=1)
    v = {nm: m._view(m.prime_image(pages), nm) for nm in m.spans}
    assert int(v["idx_loc"][:4096].max()) < 5184


def test_a_real_request_keeps_its_straight_cells_and_the_scratch_sentinel():
    """The wrap is for the SCRATCH request only: a real request's cells are icell0 + pos // R (its pages are sized to hold every slot), and the
    non-start rows keep writing the single scratch cell."""
    pages = VS.Pages([(0, 16, 20), (5, 0, 8)], VS.G)
    m = VS.Meta(8, 2, ppr=pages.ppr, ippr=pages.ippr, dev="cpu", pin=False, ring=1)
    pos = torch.arange(16, 21)
    locs = VS.group_store_locs(pos, 21, 4, pages.icell0(0), pages.iscratch_cell)
    assert locs.tolist() == [pages.icell0(0) + 4, pages.iscratch_cell, pages.iscratch_cell, pages.iscratch_cell, pages.iscratch_cell]
    assert pages.icell(0, 5) == pages.icell0(0) + 5
    assert pages.icell(-1, 70) == pages.iscratch_cell + 70 % pages.page
    # the wrap of group_store_locs is the scratch form only when asked
    pos = torch.arange(0, 400)
    w = VS.group_store_locs(pos, 400, 4, 1000, -1, wrap=64)
    assert int(w[w != -1].max()) < 1000 + 64


# =====================================================================================================================================
# the pre-indexer's metadata (Meta.image): ck_end / ks_slot / k_work / ks_tail
# =====================================================================================================================================
def _image(segs_spec, W=None):
    reqs = [(i, p0, ln) for i, (p0, ln) in enumerate(segs_spec)]
    pages = VS.Pages(reqs, VS.G)
    W = W or sum(ln for _p, ln in segs_spec)
    m = VS.Meta(W, len(segs_spec), ppr=pages.ppr, ippr=pages.ippr, dev="cpu", pin=False, ring=1)
    segs, st = [], 0
    for i, (p0, ln) in enumerate(segs_spec):
        segs.append(VS.Seg(req=i, start=st, length=ln, prefix=p0, pos0=p0))
        st += ln
    img = m.image(VS.Block(seq=0, pass_no=0, row0=0, rows=W, layer0=0, layer1=1, segs=tuple(segs)), 0, pages)
    return pages, m, {nm: m._view(img, nm).clone() for nm in m.spans}


def test_pre_indexer_metadata_groups_are_stored_at_their_last_row_and_the_open_tail_goes_to_the_ring_tail():
    pages, m, v = _image([(16, 6), (0, 9), (40, 8)])          # req0: groups 16..19 (done) + open 20,21 | req1: 0..3, 4..7 + open 8 | req2: 40..47 (2 groups)
    R = 4
    ce = v["ck_end"][:23].tolist()
    exp = {3: pages.icell(0, 4), 9: pages.icell(1, 0), 13: pages.icell(1, 1), 18: pages.icell(2, 10), 22: pages.icell(2, 11)}
    assert {r: c for r, c in enumerate(ce) if c >= 0} == exp, "a group's cell sits at the row where pos % 4 == 3 (the group's LAST row), only for whole groups"
    assert v["ks_slot"][:23].tolist() == [pages.slot_of(0) * R + p % R for p in range(16, 22)] + [pages.slot_of(1) * R + p % R for p in range(9)] \
        + [pages.slot_of(2) * R + p % R for p in range(40, 48)]
    kw = v["k_work"].view(-1, 2).tolist()
    assert kw[:5] == [[0, 0], [1, 0], [1, 1], [2, 0], [2, 1]] and all(r == [-1, 0] for r in kw[5:]), kw     # one item per group, >= 1 per request
    assert len(kw) == 23 // R + 3 and m.n_groups == 1 + 2 + 2
    assert m.n_ks == 2 + 1 and v["ks_tail"][:3].tolist() == [pages.slot_of(0) * R + 0, pages.slot_of(0) * R + 1, pages.slot_of(1) * R + 0]


def test_a_request_without_a_group_still_has_work_item_zero_for_the_ring():
    _p, m, v = _image([(0, 3), (8, 4)])
    kw = v["k_work"].view(-1, 2).tolist()
    assert kw[0] == [0, 0] and kw[1] == [1, 0]                # request 0 has no complete group but is present (it commits its 3 raw keys)
    assert m.n_groups == 1 and m.n_ks == 3


@pytest.mark.parametrize("segs", [[(0, 16)], [(0, 13)], [(8, 22), (0, 4)], [(16, 6), (0, 9), (40, 8), (4, 1)], [(0, 1)], [(0, 4096)]])
def test_the_work_list_always_fits_and_the_cells_equal_the_torch_placement(segs):
    """Capacity of the kernel's work list (W // R + n items) and the SAME cell set as the torch rebuild's idx_loc (start-row placement)."""
    pages, m, v = _image(segs)
    kw = v["k_work"].view(-1, 2)
    assert int((kw[:, 0] >= 0).sum()) <= kw.shape[0]
    W = sum(ln for _p, ln in segs)
    new = set(c for c in v["ck_end"][:W].tolist() if c >= 0)
    old = set(c for c in v["idx_loc"][:W].tolist() if c != pages.iscratch_cell)
    assert new == old and len(new) == m.n_groups


def test_the_work_list_of_a_full_width_prime_is_complete():
    for n in (1, 2, 3):
        pages, m, v = _prime(4096, n, 64)
        kw = v["k_work"].view(-1, 2).tolist()
        per = {}
        for r, g in kw:
            if r >= 0:
                per[r] = per.get(r, 0) + 1
        assert sorted(per) == list(range(n)) and sum(per.values()) <= 4096 // 4 + n


# =====================================================================================================================================
# raw norm weights (design section 3): the table holds 1 + w, the kernel adds the 1 -> the stage derives w = t - 1 into reserved buffers
# =====================================================================================================================================
class PreToy(S.ToyParts):
    """The stage test's toy parts with the pre-indexer's buffers asked for (uses_pre) and the checkpoint-shaped random weights."""

    uses_pre = True
    needs_weights = True
    forms = {"idx.prep": "wheel qsa_pre_indexer"}


def _pre_stage(monkeypatch, layers=(4, 8), kinds=("gdn", "gdn", "gdn", "qsa"), reqs=((0, 0, 20), (1, 0, 8)), max_seq=64, shapes=((8, 1), (8, 2), (6, 1)), regs=None, **extra):
    monkeypatch.setattr(VS, "weight_table", lambda kind, g=VS.G: ([("qsa.idx_q_norm", (128,), torch.float16), ("qsa.idx_k_norm", (128,), torch.float16)]
                                                                  if kind == "qsa" else [("gdn.norm", (128,), torch.float16)]))
    ops = S.FakeOps()
    d = S.spec_dict(layers=list(layers), kinds=list(kinds), reqs=[list(r) for r in reqs], max_seq=max_seq,
                      shapes=[list(x) for x in shapes], **extra)
    st, _ = S.make_stage(d, ops, PreToy(ops), regs=regs)
    return st, ops


def test_v100_idx_norm_raw_roundtrip(monkeypatch):
    st, ops = _pre_stage(monkeypatch)
    S._accept(st)
    g = torch.Generator().manual_seed(11)
    for name in ("qsa.idx_q_norm", "qsa.idx_k_norm"):
        w = (torch.randn(128, generator=g) * 0.15).clamp(-0.3, 0.3).bfloat16()
        st.weights[7][name].copy_((1.0 + w.float()).half())                      # the host's 'gemma' transform (formhp_pf2b_v100w): 1 + w -> fp16
    st._derive_weights()
    for raw, eff in (("qsa.idx_q_raw", "qsa.idx_q_norm"), ("qsa.idx_k_raw", "qsa.idx_k_norm")):
        got = st.pools.wraw[7][raw]
        assert got.dtype == torch.float16 and got.shape == (128,)
        torch.testing.assert_close(1.0 + got.float(), st.weights[7][eff].float(), atol=1e-3, rtol=0)     # tolerance, never bit equality


def test_the_raw_weights_follow_the_bulk_after_it_lands_not_before(monkeypatch):
    """The bulk lands AFTER the ARM ack: the graphs hold the raw buffers' ADDRESSES, the values arrive with land_bulk (_derive_weights at its end)."""
    st, ops = _pre_stage(monkeypatch)
    S._accept(st)
    src = inspect_source(VS.V100Stage.land_bulk)
    assert "_derive_weights()" in src


def inspect_source(fn):
    import inspect

    return inspect.getsource(fn)


def _roundtrip_holds(st):
    w = st.weights[7]["qsa.idx_k_norm"]
    w.copy_((1.0 + torch.linspace(-0.2, 0.2, 128)).half())
    st._derive_weights()
    raw = st.pools.wraw[7]["qsa.idx_k_raw"]
    return bool(torch.allclose(1.0 + raw.float(), w.float(), atol=1e-3, rtol=0))


def test_mutant_without_the_minus_one_is_red(monkeypatch):
    """SOURCE mutant: the real _derive_weights is replaced by a copy without the in-place ``- 1`` -- the same round trip turns false."""
    st, ops = _pre_stage(monkeypatch)
    S._accept(st)
    assert _roundtrip_holds(st)

    def derive_without_minus_one(self):
        for l, dd in self.pools.wraw.items():
            for raw, eff in (("qsa.idx_q_raw", "qsa.idx_q_norm"), ("qsa.idx_k_raw", "qsa.idx_k_norm")):
                if eff in self.weights.get(l, {}):
                    dd[raw].copy_(self.weights[l][eff])
    monkeypatch.setattr(VS.V100Stage, "_derive_weights", derive_without_minus_one)
    assert not _roundtrip_holds(st)


# =====================================================================================================================================
# episode-scoped buffers (PF2b room only per episode, never at boot) and their booking
# =====================================================================================================================================
def test_pre_indexer_buffers_are_allocated_per_episode_booked_and_freed_at_end(monkeypatch):
    st, ops = _pre_stage(monkeypatch)
    before = st.planned_bytes()
    st.uses_pre = False
    base = st.planned_bytes()
    st.uses_pre = True
    assert before - base > 0, "the raw weights + the RoPE table are the wheel form's part of the booking (the ring is booked for both forms)"
    S._accept(st)
    p = st.pools
    assert set(p.ks) == {7} and p.ks[7].shape == (st.spec.nslots + 1, 4, 128) and p.ks[7].dtype == torch.float16
    assert p.cos_sin.shape == (VS.rope_rows(st.spec), 64) and p.cos_sin.dtype == torch.float32 and p.cos_sin.is_contiguous()
    held = sum(t.numel() * t.element_size() for t in [p.ks[7], p.cos_sin] + list(p.wraw[7].values()))
    assert held == st.pre_indexer_bytes(), "what the plan books is exactly what the pools hold"
    st.end_episode()
    assert st.pools is None, "freed with the episode (nothing is held between episodes)"


def test_the_episode_booking_through_set_stage_mib_carries_the_ring_and_the_rope_table(monkeypatch):
    """publish_booked (the household's set_stage_mib, BEFORE the allocation) includes the episode's pre-indexer buffers: at a 262144-token episode the
    RoPE table alone is 64 MiB (256 B per token of max_seq), the plan books it per EPISODE -- never at boot."""
    a, _ = _pre_stage(monkeypatch, max_seq=262144)
    b, _ = _pre_stage(monkeypatch, max_seq=262144)
    b.uses_pre = False
    got_a, got_b = [], []
    a.mib_fn, b.mib_fn = got_a.append, got_b.append
    ma, mb = a.publish_booked(), b.publish_booked()
    assert got_a == [ma] and got_b == [mb] and ma - mb >= 64 and ma - mb <= 65, (ma, mb)
    assert a.pre_indexer_bytes() >= 262144 * 256


def test_a_gdn_only_segment_holds_no_pre_indexer_buffers(monkeypatch):
    st, ops = _pre_stage(monkeypatch, layers=(0, 3), kinds=("gdn", "gdn", "gdn"))
    S._accept(st)
    assert not st.pools.ks and not st.pools.wraw and st.pools.cos_sin is None and st.pre_indexer_bytes() == 0


def test_the_rope_table_is_the_torch_rebuilds_arithmetic():
    """cos|sin of pos * inv_freq in fp32, cos first (the kernel reads pos * 64 + pair and + 32): equal to _rope's own angles."""
    rows, rd, theta = 300, 64, 1.0e7
    tab = VS.rope_cos_sin_table(rows, rd, theta, "cpu", chunk=128)                  # a chunk smaller than the rows: the chunking changes nothing
    inv = 1.0 / (theta ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
    f = torch.arange(rows, dtype=torch.float32)[:, None] * inv[None, :]
    assert torch.equal(tab[:, :32], torch.cos(f)) and torch.equal(tab[:, 32:], torch.sin(f)) and tab.is_contiguous()
    x = torch.randn(rows, 1, 128)
    pos = torch.arange(rows)
    want = VS._rope(x, pos, inv, rd)
    r0, r1 = x[..., :32], x[..., 32:64]
    got = torch.cat([r0 * tab[:, None, :32] - r1 * tab[:, None, 32:], r1 * tab[:, None, :32] + r0 * tab[:, None, 32:], x[..., 64:]], dim=-1)
    torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-6)


# =====================================================================================================================================
# the named fallback and the wiring of the part
# =====================================================================================================================================
def test_the_geometry_assumptions_are_checked_and_named():
    g = dict(VS.G)
    assert VS.pre_indexer_assumptions(g) is None
    assert "rotary_dim" in VS.pre_indexer_assumptions(dict(g, rotary_dim=32))
    assert "power of two" in VS.pre_indexer_assumptions(dict(g, idx_ratio=3))
    assert "power of two" in VS.pre_indexer_assumptions(dict(g, idx_ratio=1))
    fn, why = VS.load_pre_indexer(dict(g, rotary_dim=32))
    assert fn is None and "rotary_dim" in why


def test_a_missing_wheel_module_is_the_named_torch_rebuild_with_a_log_line(monkeypatch):
    import importlib

    real = importlib.import_module

    def imp(name, *a, **k):
        if name == VS.PRE_INDEXER_MODULE:
            raise ModuleNotFoundError("No module named 'vllm.models'")
        return real(name, *a, **k)
    monkeypatch.setattr(importlib, "import_module", imp)
    fn, why = VS.load_pre_indexer(VS.G)
    assert fn is None and VS.PRE_INDEXER_MODULE in why and "ModuleNotFoundError" in why
    lines = []
    monkeypatch.setattr(VS, "log", lines.append)
    fac = _onecat(monkeypatch)
    assert fac.pre is None and not fac.uses_pre and fac.forms["idx.prep"].startswith("torch F4 (") and "ModuleNotFoundError" in fac.forms["idx.prep"]
    assert any("IDX-PREP" in l and "torch F4" in l and "ModuleNotFoundError" in l for l in lines), lines


def _onecat(monkeypatch, pre=None):
    """An OneCatParts over a fake 1Cat native module (no vllm in this venv)."""
    import importlib

    ops = types.SimpleNamespace(qsa=object(), gdn=object(), hc=object(), conv=object(), norm=object())
    nat = types.SimpleNamespace(load_native_ops=lambda cuda_ok=True: (ops, {}))
    monkeypatch.setattr(VS, "load_onecat", lambda: nat)
    if pre is not None:
        real = importlib.import_module
        monkeypatch.setattr(importlib, "import_module",
                            lambda name, *a, **k: types.SimpleNamespace(qsa_pre_indexer=pre) if name == VS.PRE_INDEXER_MODULE else real(name, *a, **k))
    sp = VS.StageSpec.from_dict(S.spec_dict(layers=[4, 8], kinds=["gdn", "gdn", "gdn", "qsa"]))
    return VS.OneCatParts(sp)


def test_the_part_calls_the_kernel_with_the_stage_buffers_and_the_kernels_own_asserts_hold(monkeypatch):
    """idx.q_norm_rope hands the wheel kernel exactly the buffers its asserts demand (shape / stride / dtype), the raw weights, the Meta views."""
    calls = []

    def fake_pre(q, k, positions, cos_sin, qw, kw, eps, q_out, state_cache, state_slots, table, cu, logical, cache, slots, kwork, *, compress_ratio,
                 mrope_section, rope_pos_offset):
        n = q.shape[0]
        assert q.shape == (n, 512) and k.shape == (n, 128) and q.stride(-1) == 1 and k.stride(-1) == 1 and q.stride(0) == k.stride(0) == 640
        assert q.dtype == k.dtype == q_out.dtype == state_cache.dtype == cache.dtype == torch.float16 and q_out.shape[1:] == (4, 128)
        assert cos_sin.shape[-1] * 2 == 128 and cos_sin.is_contiguous() and cos_sin.dtype == torch.float32
        assert positions.shape == (n,) and positions.dtype == torch.int64 and logical.data_ptr() == positions.data_ptr()
        assert state_cache.shape[1] == compress_ratio == 4 and state_cache.stride(-1) == 1 and cache.stride(-1) == 1 and cache.shape[1] == 64
        assert kwork.ndim == 2 and kwork.shape[1] == 2 and kwork.dtype == torch.int32 and cu.dtype == torch.int32 and table.shape[1] == 1
        assert mrope_section is None and rope_pos_offset is None and qw.shape == kw.shape == (128,)
        calls.append((qw.data_ptr(), kw.data_ptr(), slots.data_ptr(), state_slots.data_ptr(), kwork.data_ptr(), cu.data_ptr(), table.data_ptr()))

    fac = _onecat(monkeypatch, pre=fake_pre)
    assert fac.uses_pre and fac.forms["idx.prep"] == "wheel qsa_pre_indexer"
    monkeypatch.setattr(VS, "weight_table", lambda kind, g=VS.G: [])
    sp = VS.StageSpec.from_dict(S.spec_dict(layers=[4, 8], kinds=["gdn", "gdn", "gdn", "qsa"], reqs=[[0, 0, 20], [1, 0, 8]], max_seq=64))
    pages = VS.Pages(sp.reqs, sp.g)
    pools = VS.Pools(sp, pages, "cpu", pre=True)
    W, n = 8, 2
    a, m = VS.Acts(W, sp.g, "cpu"), VS.Meta(W, n, ppr=pages.ppr, ippr=pages.ippr, dev="cpu", pin=False, ring=1)
    m.load(m.prime_image(pages))
    parts = {p.name: p for p in fac.parts(7, "qsa", a, m, pools, {}, first=False, last=False)}
    assert {"idx.q_norm_rope", "qsa.kv_append", "idx.select"} <= set(parts)
    parts["idx.q_norm_rope"].fn()
    parts["idx.q_norm_rope"].fn()
    assert len(calls) == 2 and calls[0] == calls[1]
    mv = m.v
    assert calls[0][0] == pools.wraw[7]["qsa.idx_q_raw"].data_ptr() and calls[0][1] == pools.wraw[7]["qsa.idx_k_raw"].data_ptr()
    assert calls[0][2:] == (mv["ck_end"].data_ptr(), mv["ks_slot"].data_ptr(), mv["k_work"].data_ptr(), mv["cu"].data_ptr(), mv["slot32"].data_ptr())
    assert fac.jit_ms is not None and fac.jit_ms >= 0


def test_the_torch_rebuild_keeps_its_compression_in_kv_append_and_the_prefill_names_stay(monkeypatch):
    """Without the kernel (named fallback) the part list is the F4 form; with it the SAME part names exist (BENCH / STAGE names are pinned)."""
    for pre in (None, lambda *a, **k: None):
        fac = _onecat(monkeypatch, pre=pre) if pre is not None else _onecat(monkeypatch)
        monkeypatch.setattr(VS, "weight_table", lambda kind, g=VS.G: [])
        sp = VS.StageSpec.from_dict(S.spec_dict(layers=[4, 8], kinds=["gdn", "gdn", "gdn", "qsa"], reqs=[[0, 0, 20]], max_seq=64, shapes=[[8, 1]]))
        pages = VS.Pages(sp.reqs, sp.g)
        pools = VS.Pools(sp, pages, "cpu", pre=fac.uses_pre)
        a, m = VS.Acts(8, sp.g, "cpu"), VS.Meta(8, 1, ppr=pages.ppr, ippr=pages.ippr, dev="cpu", pin=False, ring=1)
        names = [p.name for p in fac.parts(7, "qsa", a, m, pools, {}, first=False, last=False)]
        assert [n for n in VS.STAGE_PARTS["qsa"] if n in names] == [n for n in names if n in VS.STAGE_PARTS["qsa"]]
        assert {"idx.q_norm_rope", "qsa.kv_append"} <= set(names)
        assert bool(pools.ks), "the ring exists for BOTH forms (it carries the open end group to the host)"
        assert (pools.cos_sin is not None) == fac.uses_pre


# =====================================================================================================================================
# R-D: the ARM cell and the named refusal (the V100 has no staged-YaRN port and no mRoPE)
# =====================================================================================================================================
def _arm_with_qsa(order, *, text_only=None, stage1=None):
    cells = S._arm_cells(order)
    if text_only is None and stage1 is None:
        return cells
    import numpy as np

    lim = int(stage1 or 0)
    row = np.asarray([[VS.H_QSA, VS.QSA_FLAG_TEXT_ONLY if text_only else 0, lim & 0x7FFFFFFF, lim >> 31, 0]], dtype=np.int32)
    return np.concatenate([cells, row], axis=0)






@pytest.mark.parametrize("text_only,stage1,end,kinds,reason", [
    (True, 0, 64, ("gdn", "gdn", "gdn", "qsa"), None),                 # text only, no staged YaRN
    (True, 262144, 262144, ("gdn", "gdn", "gdn", "qsa"), None),        # exactly at the limit
    (True, 262144, 262145, ("gdn", "gdn", "gdn", "qsa"), "yarn"),
    (False, 0, 64, ("gdn", "gdn", "gdn", "qsa"), "mrope"),
    (False, 262144, 300000, ("gdn", "gdn", "gdn", "qsa"), "mrope"),    # both: image positions are named first
    (None, 0, 64, ("gdn", "gdn", "gdn", "qsa"), None),                 # an older host: states neither
    (False, 100, 300000, ("gdn", "gdn", "gdn", "gdn"), None),          # GDN-only segments are free of both
])
def test_qsa_refusal_by_name(text_only, stage1, end, kinds, reason):
    sp = VS.StageSpec.from_dict(dict(S.spec_dict(kinds=list(kinds), reqs=[[0, 0, 20]], max_seq=end), qsa=dict(text_only=text_only, rope_stage1_max=stage1)))
    got = sp.qsa_refusal()
    assert (got[0] if got else None) == reason
    if reason == "yarn":
        assert str(end) in got[1] and str(stage1) in got[1] and "staged-YaRN" in got[1]
    if reason == "mrope":
        assert "mRoPE" in got[1]


def test_mutant_each_refusal_condition_removed_is_red(monkeypatch):
    """SOURCE mutants of StageSpec.qsa_refusal (the real method replaced by one without a condition): the case that needed it is no longer refused."""
    spec = lambda **kw: VS.StageSpec.from_dict(dict(S.spec_dict(kinds=["gdn", "gdn", "gdn", "qsa"], reqs=[[0, 0, 20]], max_seq=300000),
                                                    qsa=dict(text_only=kw.get("t", True), rope_stage1_max=kw.get("lim", 262144))))
    assert spec().qsa_refusal()[0] == "yarn" and spec(t=False, lim=0).qsa_refusal()[0] == "mrope"
    real = VS.StageSpec.qsa_refusal

    def no_yarn(self):
        return real(dataclasses.replace(self, rope_stage1_max=0))

    def no_mrope(self):
        return real(dataclasses.replace(self, qsa_text_only=True))
    monkeypatch.setattr(VS.StageSpec, "qsa_refusal", no_yarn)
    assert spec().qsa_refusal() is None, "without the yarn condition the episode would be accepted"
    monkeypatch.setattr(VS.StageSpec, "qsa_refusal", no_mrope)
    assert spec(t=False, lim=0).qsa_refusal() is None, "without the mrope condition the episode would be accepted"


def _arm_service(monkeypatch, order_kw, qsa):
    monkeypatch.setattr(VS, "weight_table", lambda kind, g=VS.G: [])
    monkeypatch.setattr(VS, "BULK_CHUNK", 1 << 16)
    ops = S.FakeOps()
    ops.spinning = True
    fac = S._AuxToy(ops)
    regs = S._regs()
    order = S._rs5_order(**order_kw)
    fac.spec = VS.specs_from_order(order, 3, S.OFFER)[0]
    lines = []
    svc = VS.StageService(dict(S.OFFER, window_bytes=4 << 20), rank=3, dev=torch.device("cpu"), shm_dir="/x",
                          windows=lambda n: types.SimpleNamespace(t=torch.zeros(int(n), dtype=torch.uint8), size=int(n), reply={"kind": "test"}),
                          regions=lambda s: regs[s["name"]], logf=lines.append, ops_factory=lambda sp: ops, factory=lambda sp: fac,
                          quiet=S.spin_quiet(ops)).start()
    return svc, order, lines, ops






# =====================================================================================================================================
# R-G: the handshake bit
# =====================================================================================================================================




def _probe_ops(monkeypatch, pre=None, why="ModuleNotFoundError: x"):
    ops = types.SimpleNamespace(qsa=object(), gdn=object(), hc=object(), conv=object())
    monkeypatch.setattr(VS, "load_onecat", lambda: types.SimpleNamespace(load_native_ops=lambda cuda_ok=True: (ops, {})))
    monkeypatch.setattr(VS, "load_pre_indexer", lambda g: (pre, why if pre is None else ""))
    return ops


def test_probe_qsa_is_one_with_the_ring_on_the_wire_for_both_forms(monkeypatch):
    """R-C is built (KS_WIRE True): qsa = 1 for the wheel form AND for the named torch rebuild (H5: it fills the ring too), when D1 is a fact."""
    _probe_ops(monkeypatch, pre=lambda *a, **k: None)
    r = VS.probe_qsa()
    assert r["qsa"] == 1 and r["qsa_ring"] == 1 and r["qsa_why"] == "" and r["qsa_form"] == "wheel qsa_pre_indexer"
    _probe_ops(monkeypatch)
    r = VS.probe_qsa()
    assert r["qsa"] == 1 and r["qsa_form"].startswith("torch F4 (")
    monkeypatch.setattr(VS, "_d1_fixed", lambda: False)
    r = VS.probe_qsa()
    assert r["qsa"] == 0 and "D1" in r["qsa_why"], "an unfixed D1 keeps the bit at 0 even with the ring"


def test_probe_qsa_is_zero_with_the_reason_while_the_ring_payload_is_off(monkeypatch):
    """V1: qsa needs the ring payload on the wire; with KS_WIRE off it is 0 with the reason, and 0 when the ops do not import."""
    ops = _probe_ops(monkeypatch, pre=lambda *a, **k: None)
    monkeypatch.setattr(VS.V100Stage, "KS_WIRE", False)
    r = VS.probe_qsa()
    assert r["qsa"] == 0 and r["qsa_ring"] == 0 and "ring payload" in r["qsa_why"] and "pending (R-C)" in r["qsa_why"]
    ops.qsa = None
    r = VS.probe_qsa()
    assert r["qsa"] == 0 and "qsa" in r["qsa_why"] and "ring payload" not in r["qsa_why"]


def test_ks_wire_cannot_be_flipped_without_the_code_that_packs_the_ring():
    """The 'fact of the code' guard: KS_WIRE True is only legal when the kv payload really carries the ring (WB_QS packed in _kv_out)."""
    import inspect

    if VS.V100Stage.KS_WIRE:
        assert "WB_QS" in inspect.getsource(VS.V100Stage._kv_out), "KS_WIRE is True but _kv_out packs no ring tail"
    else:
        assert "WB_QS" not in inspect.getsource(VS.V100Stage._kv_out)
    assert VS._d1_fixed() is True




# =====================================================================================================================================
# the pass / effect lines name what is held back
# =====================================================================================================================================
def test_ks_pending_is_counted_and_warned_once_while_the_ring_wire_is_off(monkeypatch):
    monkeypatch.setattr(VS.V100Stage, "KS_WIRE", False)
    st, ops = _pre_stage(monkeypatch)
    lines = []
    st.log = lines.append
    _p, m, _v = _image([(0, 6)])                          # 6 rows: 4 + an open tail of 2
    st._ks_out(m, 2)
    st._ks_out(m, 2)
    assert st.stats["ks_tail"] == 4 and st.stats["ks_pending"] == 4 and st.stats["ks_sent"] == 0 and st.stats["ck"] == 4
    assert sum("ks_pending=" in l and "WARN" in l for l in lines) == 1, "named once per episode, never silent"
    assert "ks_pending=4" in st.qsa_effect() and "qsa_layers=1" in st.qsa_effect()


# =====================================================================================================================================
# V3: the episode's VRAM (booked BEFORE the allocation, per episode, never at boot) matches the planner's constants
# =====================================================================================================================================
def _spec_with_prefix(monkeypatch, prefix0=1000, rest=64, kinds=("gdn", "gdn", "gdn", "qsa"), layers=(4, 8)):
    monkeypatch.setattr(VS, "weight_table", lambda kind, g=VS.G: [])
    d = S.spec_dict(layers=list(layers), kinds=list(kinds), reqs=[[0, 0, prefix0 + rest]], max_seq=prefix0 + rest, prefix0=prefix0, rest_tokens=rest,
                    state_in_link=dict(offset=0, nbytes=1 << 20, framed=False, salt=1, credit_region={"name": "down"}))
    ops = S.FakeOps()
    st, _ = S.make_stage(d, ops, PreToy(ops))
    return st


def test_the_kv_in_buffer_is_the_planners_1120_bytes_per_prefix_token_and_qsa_layer(monkeypatch):
    st = _spec_with_prefix(monkeypatch, prefix0=4096, kinds=("qsa", "qsa", "qsa", "qsa"))
    assert st.spec.kv_in_prefix == 4096 and len(st.attn_layers) == 4 and not st.gdn_layers
    n = st.kv_in_bytes()
    want = 4 * 4096 * (2 * 528 + 128 * 2 // 4)                                  # formhp_pf2b_stages.V100_QSA_KVIN_BYTES = 1120
    assert want <= n <= want + 4 * 256, (n, want)
    st2 = _spec_with_prefix(monkeypatch, prefix0=0)
    assert st2.kv_in_bytes() == 0, "no prefix, no KV_IN buffer"
    st3 = _spec_with_prefix(monkeypatch, prefix0=4096)
    assert st3.kv_in_bytes() > 1120 * 4096, "GDN layers of the segment add their conv / temporal state to the same buffer"


def test_planned_bytes_adds_kv_in_the_ring_the_rope_table_and_the_select_workspace(monkeypatch):
    st = _spec_with_prefix(monkeypatch, prefix0=65536, rest=64, kinds=("gdn", "gdn", "gdn", "qsa"))
    base, pre_b, in_b, hr = st.planned_bytes(), st.pre_indexer_bytes(), st.kv_in_bytes(), st.headroom()
    st.uses_pre, st.spec.state_in_link = False, None
    ring_only = st.pre_indexer_bytes()
    assert 0 < ring_only < pre_b
    assert base - st.planned_bytes() == (pre_b - ring_only) + in_b, "the booking carries exactly the ring + raw weights + RoPE table and the KV_IN buffer"
    assert pre_b >= (65536 + 64) * 256, "the RoPE table is sized after the episode's prefix_end, 256 B per token (the planner's V100_ROPE_BYTES)"
    assert VS.SELECT_WORKSPACE_BYTES == 128 << 20 and hr >= VS.HEADROOM_MIN + VS.SELECT_WORKSPACE_BYTES
    assert in_b >= 65536 * 1120


def test_the_rope_table_follows_prefix_end_not_a_model_maximum(monkeypatch):
    st = _spec_with_prefix(monkeypatch, prefix0=1000, rest=64)
    assert st.spec.prefix_end == 1064 and VS.rope_rows(st.spec) == 1064
    assert st.pre_indexer_bytes() == 1 * (st.spec.nslots + 1) * 4 * 128 * 2 + 1 * 2 * 128 * 2 + 1064 * 64 * 4
    S._accept(st)
    assert st.pools.cos_sin.shape == (1064, 64)


def test_a_gdn_only_stage_books_no_select_workspace_and_no_rope_table(monkeypatch):
    a = _spec_with_prefix(monkeypatch, kinds=("gdn", "gdn", "gdn", "gdn"))
    b = _spec_with_prefix(monkeypatch, kinds=("gdn", "gdn", "gdn", "qsa"))
    assert a.pre_indexer_bytes() == 0 and b.headroom() - a.headroom() >= VS.SELECT_WORKSPACE_BYTES




# =====================================================================================================================================
# V4: the device test's rate file in the planner's input format
# =====================================================================================================================================
def _rows(prefix_free=True):
    return [dict(layer="gdn", width=2048, graph_ms=8.2), dict(layer="qsa", width=2048, graph_ms=27.9), dict(layer="gdn", width=4096, graph_ms=16.2),
            dict(layer="qsa", width=4096, graph_ms=50.4)]


def test_rates_json_carries_prefix_and_qsa_rate_and_the_planner_reads_it(tmp_path):
    import json

    d = VS.rates_json("v100a", _rows(), 0, qsa_rate="stage", device="Tesla V100-SXM2-16GB")
    assert d["prefix"] == 0 and d["qsa_rate"] == "stage" and d["label"] == "v100a" and d["kind"] == "PF2B-V100GRAPH" and len(d["results"]) == 4
    f = tmp_path / "v100a-stage-rates.json"
    f.write_text(json.dumps(d))
    from flliper.srt import formhp_pf2b_stages as PS

    got = PS.v100_graph_rates([str(f)], PS.SEED)["v100a"]
    assert dict(got.gdn) == {2048: 8.2, 4096: 16.2} and dict(got.qsa0) == {2048: 27.9, 4096: 50.4} and got.src == "G"


@pytest.mark.parametrize("kw,match", [
    (dict(qsa_rate="x"), "qsa_rate"), (dict(prefix=-1), "prefix"), (dict(label="0000:3b:00.0"), "planner reads only"), (dict(label="v100c"), "planner reads only"),
    (dict(results=[dict(layer="moe", width=1, graph_ms=1.0), dict(layer="gdn", width=1, graph_ms=1.0)]), "layer gdn|qsa"),
    (dict(results=[dict(layer="gdn", width=2048, graph_ms=1.0)]), "both layer kinds"),
    (dict(results=[dict(layer="gdn", width=2048, graph_ms=0.0), dict(layer="qsa", width=2048, graph_ms=1.0)]), "graph_ms > 0"),
])
def test_rates_json_refuses_what_the_planner_could_not_read(kw, match):
    args = dict(label="v100a", results=_rows(), prefix=0, qsa_rate="stage")
    args.update(kw)
    with pytest.raises(VS.StageRefused, match=match):
        VS.rates_json(args.pop("label"), args.pop("results"), args.pop("prefix"), **args)


# =====================================================================================================================================
# the device test's instruments (C1 ... C9): each one the device script calls is exercised here on the CPU
# =====================================================================================================================================
def test_c1_the_unfixed_prime_runs_out_of_the_pool_and_the_fixed_one_leaves_every_real_cell_alone(monkeypatch):
    """C1 (prime_cells_in_scratch): the fixed prime writes only inside the scratch page -> the checksum of the REAL index pages is unchanged; on the
    pre-fix layout the same index_copy_ is out of the pool (a CPU IndexError here, a device fault on the card)."""
    pages = VS.Pages([(0, 0, 4096), (1, 0, 2048), (2, 0, 8192), (3, 0, 6144)], VS.G)       # the device test's layout: pool 5184 cells
    sp = VS.StageSpec.from_dict(S.spec_dict(layers=[4, 8], kinds=["gdn", "gdn", "gdn", "qsa"], reqs=[[0, 0, 4096], [1, 0, 2048], [2, 0, 8192], [3, 0, 6144]], max_seq=8192))
    pools = VS.Pools(sp, pages, "cpu", pre=True)
    pools.ik[7][: pages.iscratch_page].fill_(0.25)
    before = VS.index_checksum(pools, pages)
    assert before == 0.25 * pages.iscratch_page * 64 * 128

    def prime(W=4096):
        m = VS.Meta(W, 1, ppr=pages.ppr, ippr=pages.ippr, dev="cpu", pin=False, ring=1)
        v = {nm: m._view(m.prime_image(pages), nm) for nm in m.spans}
        pools.ik[7].view(-1, 128).index_copy_(0, v["idx_loc"][:W], torch.ones(W, 128, dtype=torch.float16))
    prime()
    assert VS.index_checksum(pools, pages) == before, "the fixed prime touches no real cell"
    monkeypatch.setattr(VS.Pages, "icell", lambda self, r, j: self.icell0(r) + j)
    real = VS.group_store_locs
    monkeypatch.setattr(VS, "group_store_locs", lambda pos, end, R, icell0, scratch, wrap=None: real(pos, end, R, icell0, scratch))
    with pytest.raises(IndexError):
        prime()


def test_c4_the_ring_tail_is_counted_independent_of_the_kv_link(monkeypatch):
    """Wire ON (default): the open end group's rows are counted as tail rows; with no KV link nothing is sent and nothing is pending."""
    st, ops = _pre_stage(monkeypatch)
    S._accept(st)
    ops.phase = "queue"
    assert st.spec.kv_link is None
    b = S.blk(0, [(0, 0, 6, 0, 0)], layers=(4, 8))                                          # positions 0..5: one group + an open tail group of 2 rows
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(b,), out_rows=(None,))))
    assert st.stats["ks_tail"] == 2 and st.stats["ks_pending"] == 0 and st.stats["ks_sent"] == 0
    assert st.metas[(6, 1)].n_ks == 2


def test_c4_with_the_wire_off_the_ring_tail_is_named_pending_once(monkeypatch):
    monkeypatch.setattr(VS.V100Stage, "KS_WIRE", False)
    st, ops = _pre_stage(monkeypatch)
    S._accept(st)
    ops.phase = "queue"
    lines = []
    st.log = lines.append
    b = S.blk(0, [(0, 0, 6, 0, 0)], layers=(4, 8))
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(b,), out_rows=(None,))))
    assert st.stats["ks_pending"] == 2 and st.stats["ks_sent"] == 0
    assert any("ks_pending=2" in l for l in lines) and "ks_pending=2" in st.effect_line()


def test_c2_c3_the_export_carries_the_input_the_indexer_buffers_and_the_output_of_the_last_qsa_layer(monkeypatch):
    st, ops = _pre_stage(monkeypatch)
    S._accept(st)
    ops.phase = "queue"
    b = S.blk(0, [(0, 0, 6, 0, 0)], layers=(4, 8))
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(b,), out_rows=(None,))))
    ex = VS.qsa_export(st, b)
    assert ex["layer"] == 7 and ex["width"] == 6 and ex["nreq"] == 1 and ex["rope_theta"] == st.spec.rope_theta and ex["form"] == "wheel qsa_pre_indexer"
    assert ex["blk_in"].shape == (6, 2560) and ex["idxp"].shape == (6, 640) and ex["qi"].shape == (6, 4, 128) and ex["blk_out"].shape == (6, 2560)
    assert ex["gated"].shape == (6, 24 * 256) and ex["pos"].tolist() == list(range(0, 6)) and bytes.fromhex(ex["block"]) == b.pack()
    assert ex["ik_cells"].numel() == 1 and ex["ik_keys"].shape == (1, 128) and ex["ks_tail"].shape == (2, 128), "one complete group (0..3), 2 tail rows (4, 5)"
    assert ex["w_idx_q_eff"].shape == ex["w_idx_k_eff"].shape == (128,)
    assert all(not t.requires_grad and t.device.type == "cpu" for t in (ex["blk_in"], ex["idxp"], ex["qi"], ex["ik_keys"]))


def test_c3_the_export_refuses_when_a_later_layer_has_overwritten_the_buffers(monkeypatch):
    st, ops = _pre_stage(monkeypatch, kinds=("gdn", "gdn", "qsa", "gdn"))
    S._accept(st)
    with pytest.raises(VS.StageRefused, match="last layer"):
        VS.qsa_export(st, S.blk(0, [(0, 0, 8, 0, 0)], layers=(4, 8)))


def test_a_block_past_the_rope_table_is_refused_by_name_before_anything_is_read(monkeypatch):
    """The guard in queue_block (the kernel reads cos|sin at pos * 64 unchecked): positions past the table are a named refusal, nothing replays.
    prefix 0 / pos0 100 so that no other refusal (STATE_IN) can stand in for it; the SOURCE mutant without the guard is red (mutants2 M-M)."""
    st, ops = _pre_stage(monkeypatch, max_seq=64)
    S._accept(st)
    ops.phase = "queue"
    assert st.pools.cos_sin.shape[0] == 64
    bad = S.blk(0, [(0, 0, 8, 0, 100)], layers=(4, 8))                                      # positions 100..107 > 64 rows
    with pytest.raises(VS.StageRefused, match="past the RoPE table"):
        st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(bad,), out_rows=(None,)))
    assert st.stats["replayed"] == 0
    ok = S.blk(0, [(0, 0, 8, 0, 56)], layers=(4, 8))                                         # the last 8 rows of the table: accepted
    st.finish_pass(st.queue_pass(VS.Manifest(seq=2, episode=3, flags=0, blocks=(ok,), out_rows=(None,))))


def test_mutant_without_the_oob_guards_lets_the_block_through(monkeypatch):
    """SOURCE mutants of the real queue_block: without the RoPE guard the episode-end guard still refuses (defence in depth, other message); without BOTH
    the block goes through -- the tests above would be red."""
    import inspect
    import textwrap

    src = textwrap.dedent(inspect.getsource(VS.V100Stage.queue_block))
    assert "if top > cs.shape[0]:" in src and "if top_ > self.spec.prefix_end:" in src

    def run(mut_src):
        ns = dict(vars(VS))
        exec(mut_src, ns)
        monkeypatch.setattr(VS.V100Stage, "queue_block", ns["queue_block"])
        st, ops = _pre_stage(monkeypatch, max_seq=64)
        S._accept(st)
        ops.phase = "queue"
        bad = S.blk(0, [(0, 0, 8, 0, 100)], layers=(4, 8))
        st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(bad,), out_rows=(None,)))
    with pytest.raises(VS.StageRefused, match="past the episode end"):
        run(src.replace("if top > cs.shape[0]:", "if False:"))
    run(src.replace("if top > cs.shape[0]:", "if False:").replace("if top_ > self.spec.prefix_end:", "if False:"))      # no refusal: both guards are what refused


# =====================================================================================================================================
# R-C, the V100 side: pf2b_qsa_ks on the wire (runner cbb5d4e21: payload_spec(qsa_ks=, n_ks=), ks_tail_positions)
# =====================================================================================================================================
def _runner():
    """The SHARED function module (formhp_pf2b_program): the host, the 3080s and this stage call the same payload_spec."""
    return VS.load_program()


#: segment lists (pos0, length) of one block with end % 4 in {0, 1, 2, 3}, single and several segments
KS_CASES = [[(0, 8)], [(0, 9)], [(0, 10)], [(0, 11)], [(8, 3), (0, 4)], [(4, 5), (0, 6), (16, 7)], [(0, 1), (4, 2), (8, 3), (12, 4)]]


def _runner_spec(R, segs, attn, n_loc, n_ck):
    n_ks = len(R.ks_tail_positions([types.SimpleNamespace(req=i, pos0=p0, length=ln) for i, (p0, ln) in enumerate(segs)], 4))
    kbuf = torch.zeros(4, 1, 528, dtype=torch.uint8)
    ck = torch.zeros(4, 1, 128, dtype=torch.bfloat16)
    ring = torch.zeros(4, 1, 128, dtype=torch.bfloat16)
    return n_ks, R.payload_spec(attn, [], lambda l: (kbuf, kbuf), lambda l: (), n_loc, 1, gdn_wb=False, qsa_ck=lambda l: ck, n_ck=n_ck,
                                qsa_ks=lambda l: ring, n_ks=n_ks)


@pytest.mark.parametrize("segs", KS_CASES)
@pytest.mark.parametrize("attn", [[7], [3, 7, 11]])
def test_the_v100_payload_spec_equals_the_runners_with_the_ring_tail(segs, attn):
    """The stage's wire payload = the shared payload_spec called with the stage's row descriptors (shapes / dtypes / order), end % 4 in {0..3}, several segments."""
    R = _runner()
    n_loc = sum(ln for _p, ln in segs)
    n_ck = sum(1 for p0, ln in segs for p in range(p0, p0 + ln) if p % 4 == 0)
    n_ks, theirs = _runner_spec(R, segs, attn, n_loc, n_ck)
    mine = VS.kv_payload_spec(attn, [], n_loc, 1, n_ck, gdn_wb=False, n_ks=n_ks)
    # the runner's state rows are n_state = 1 only for gdn; with no gdn layers nothing depends on it
    assert mine == theirs, (mine, theirs)
    keys = [k for k, _s, _d in mine]
    assert keys == sorted(keys)
    if n_ks:
        assert all(dict((k, (s_, d_)) for k, s_, d_ in mine)[f"pf2b_qsa_ks:{l}"] == ((n_ks, 1, 128), torch.bfloat16) for l in attn)
        assert keys.index("pf2b_qsa_ck:7") < keys.index("pf2b_qsa_ks:7") < keys.index("swing_k:7")
        assert keys.index("pf2b_qsa_ks:7") < keys.index("swing_k:11") if 11 in attn else True
    else:
        assert not any(k.startswith("pf2b_qsa_ks:") for k in keys), "n_ks = 0: the key is absent"


def test_n_ks_of_a_block_is_the_sum_of_end_mod_4_and_the_meta_agrees_with_the_runners_positions():
    R = _runner()
    for segs in KS_CASES:
        pages, m, v = _image(segs)
        pos = R.ks_tail_positions([types.SimpleNamespace(req=i, pos0=p0, length=ln) for i, (p0, ln) in enumerate(segs)], 4)
        assert m.n_ks == len(pos) == sum((p0 + ln) % 4 for p0, ln in segs)
        want = [pages.slot_of(r) * 4 + p % 4 for r, p in pos]
        assert v["ks_tail"][: m.n_ks].tolist() == want, "ring cells in the runner's position order (segment order, ascending)"


def test_the_ring_tail_rows_are_the_wire_content_within_the_cast_tolerance(monkeypatch):
    """Content: after a pass of a stage with a KV link, the pf2b_qsa_ks rows on the wire are the raw keys of the positions [end - end % 4, end) -- the fp16
    ring cast to bf16 (rel 2^-8): a tolerance, not bits."""
    link = {"region": {"name": "home"}, "offset": 1024, "nbytes": 1 << 20, "framed": False, "salt": VS.frame_salt(1, 3)}
    home = types.SimpleNamespace(t=torch.zeros(2 << 20, dtype=torch.uint8))
    st, ops = _pre_stage(monkeypatch, layers=(6, 8), kinds=("gdn", "qsa"), reqs=((0, 0, 16),), shapes=((6, 1),), kv_link=link, regs={"home": home})
    st.open_windows()
    st.land_bulk()
    with st.in_quiet("accept"):
        st.alloc()
        st.capture_all()
    ops.phase = "queue"
    g = torch.Generator().manual_seed(5)
    ring_rows = (torch.randn(2, 128, generator=g) * 3).to(torch.float16)
    pg = st.pages
    st.pools.ks[7].view(-1, 128)[torch.tensor([pg.slot_of(0) * 4 + 0, pg.slot_of(0) * 4 + 1])] = ring_rows        # positions 4, 5 of the request
    b = S.blk(0, [(0, 0, 6, 0, 0)], layers=(6, 8))
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(b,), out_rows=(None,))))
    spec = VS.kv_payload_spec([7], [], 6, 0, 2, gdn_wb=False, n_ks=2)
    assert [k for k, _s, _d in spec] == ["pf2b_qsa_ck:7", "pf2b_qsa_ks:7", "swing_k:7", "swing_v:7"]
    L = VS.byte_layout(1 << 20, depth=2, framed=False)
    off = 1024 + L.hc_off(0) + VS._nb(spec[0][1], spec[0][2])
    wire = home.t[off: off + 2 * 128 * 2].view(torch.bfloat16).view(2, 128)
    assert wire.dtype == torch.bfloat16
    torch.testing.assert_close(wire.float(), ring_rows.float(), rtol=2 ** -8, atol=1e-6)
    assert torch.equal(wire, ring_rows.to(torch.bfloat16)), "the named cast fp16 -> bf16"
    assert st.stats["ks_sent"] == 2 and st.stats["ks_pending"] == 0


def test_a_block_that_ends_on_the_grain_carries_no_ring_key(monkeypatch):
    link = {"region": {"name": "home"}, "offset": 1024, "nbytes": 1 << 20, "framed": False, "salt": VS.frame_salt(1, 3)}
    home = types.SimpleNamespace(t=torch.zeros(2 << 20, dtype=torch.uint8))
    st, ops = _pre_stage(monkeypatch, layers=(6, 8), kinds=("gdn", "qsa"), reqs=((0, 0, 16),), shapes=((8, 1),), kv_link=link, regs={"home": home})
    st.open_windows()
    st.land_bulk()
    with st.in_quiet("accept"):
        st.alloc()
        st.capture_all()
    ops.phase = "queue"
    st.finish_pass(st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(S.blk(0, [(0, 0, 8, 0, 0)], layers=(6, 8)),), out_rows=(None,))))
    assert st.stats["ks_sent"] == 0 and st.metas[(8, 1)].n_ks == 0
    assert not any(k.startswith("pf2b_qsa_ks") for k, _s, _d in VS.kv_payload_spec([7], [], 8, 0, 2, gdn_wb=False, n_ks=0))


def test_mutants_of_the_ring_wire_are_red(monkeypatch):
    """Wrong order / wrong dtype of the spec against the runner's; wrong positions in the image against the runner's positions."""
    R = _runner()
    segs = [(4, 5), (0, 6), (16, 7)]
    n_loc = 18
    n_ck = sum(1 for p0, ln in segs for p in range(p0, p0 + ln) if p % 4 == 0)
    n_ks, theirs = _runner_spec(R, segs, [7], n_loc, n_ck)
    assert VS.kv_payload_spec([7], [], n_loc, 1, n_ck, gdn_wb=False, n_ks=n_ks) == theirs
    real = VS.kv_payload_spec
    unsorted = lambda *a, **k: sorted(real(*a, **k), key=lambda t: (t[0].startswith("pf2b_qsa_ks"), t[0]))     # the ring key behind swing_v: wrong order
    fp16 = lambda *a, **k: [(key, shp, torch.float16 if key.startswith("pf2b_qsa_ks") else dt) for key, shp, dt in real(*a, **k)]   # fp16 instead of bf16
    for mut in (unsorted, fp16):
        monkeypatch.setattr(VS, "kv_payload_spec", mut)
        assert VS.kv_payload_spec([7], [], n_loc, 1, n_ck, gdn_wb=False, n_ks=n_ks) != theirs
    monkeypatch.setattr(VS, "kv_payload_spec", real)
    pages, m, v = _image(segs)
    pos = R.ks_tail_positions([types.SimpleNamespace(req=i, pos0=p0, length=ln) for i, (p0, ln) in enumerate(segs)], 4)
    want = [pages.slot_of(r) * 4 + p % 4 for r, p in pos]
    assert v["ks_tail"][: m.n_ks].tolist() == want
    real_img = VS.Meta._pre_indexer_image

    def wrong_positions(self, segs_, v_, pages_):        # the tail taken from the group START instead of [end - end % 4, end)
        real_img(self, segs_, v_, pages_)
        for k in range(self.n_ks):
            v_["ks_tail"][k] = v_["ks_tail"][k] - 4 if int(v_["ks_tail"][k]) >= 4 else v_["ks_tail"][k] + 1
    monkeypatch.setattr(VS.Meta, "_pre_indexer_image", wrong_positions)
    pages2, m2, v2 = _image(segs)
    assert v2["ks_tail"][: m2.n_ks].tolist() != want


def test_the_torch_rebuild_fills_the_ring_tail_too_h5(monkeypatch):
    """H5: without the wheel kernel the rebuild's kv_append copies the open tail rows into the ring (fixed shape; unused entries land in the scratch slot)."""
    fac = _onecat(monkeypatch)
    assert not fac.uses_pre
    monkeypatch.setattr(VS, "weight_table", lambda kind, g=VS.G: [])
    sp = VS.StageSpec.from_dict(S.spec_dict(layers=[4, 8], kinds=["gdn", "gdn", "gdn", "qsa"], reqs=[[0, 0, 20], [1, 0, 8]], max_seq=64, shapes=[[8, 2]]))
    pages = VS.Pages(sp.reqs, sp.g)
    pools = VS.Pools(sp, pages, "cpu", pre=False)
    a, m = VS.Acts(8, sp.g, "cpu"), VS.Meta(8, 2, ppr=pages.ppr, ippr=pages.ippr, dev="cpu", pin=False, ring=1)
    blk_ = VS.Block(seq=0, pass_no=0, row0=0, rows=8, layer0=4, layer1=8, segs=(VS.Seg(0, 0, 5, 0, 0), VS.Seg(1, 5, 3, 0, 0)))
    m.load(m.image(blk_, 0, pages))
    g = torch.Generator().manual_seed(2)
    a.idxp.copy_((torch.randn(8, 640, generator=g)).to(torch.float16))
    a.qkv.copy_(torch.randn(8, a.qkv.shape[1], generator=g).to(torch.float16))
    a.kh.zero_()
    w = {"qsa.idx_k_norm": torch.ones(128, dtype=torch.float16), "qsa.idx_q_norm": torch.ones(128, dtype=torch.float16)}
    part = {p.name: p for p in fac.parts(7, "qsa", a, m, pools, w, first=False, last=False)}["qsa.kv_append"]
    part.fn()
    assert m.n_ks == 1 + 3                                   # ends 5 (1 row) and 3 (3 rows)
    got = pools.ks[7].view(-1, 128).index_select(0, m.v["ks_tail"][: m.n_ks])
    want = a.idxp[[4, 5, 6, 7], 512:640]
    assert torch.equal(got, want)
    scratch = pools.ks[7][pages.scratch_slot]
    assert pools.ks[7][pages.slot_of(0)].abs().sum() > 0 and scratch.shape == (4, 128)


def test_s1_a_segment_off_the_grain_is_refused_by_name_on_qsa_stages_only(monkeypatch):
    st, ops = _pre_stage(monkeypatch)
    S._accept(st)
    ops.phase = "queue"
    bad = S.blk(0, [(0, 0, 8, 0, 2)], layers=(4, 8))
    with pytest.raises(VS.StageRefused, match="grain"):
        st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(bad,), out_rows=(None,)))
    assert st.stats["replayed"] == 0
    g_only, ops2 = _pre_stage(monkeypatch, layers=(0, 3), kinds=("gdn", "gdn", "gdn"))
    S._accept(g_only)
    ops2.phase = "queue"
    g_only.finish_pass(g_only.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(S.blk(0, [(0, 0, 8, 0, 2)], layers=(0, 3)),), out_rows=(None,))))


def test_j1_both_triton_specialisations_are_warmed_with_their_own_jit_ms():
    calls = []

    def fake_pre(q, k, pos, cs, qw, kw, eps, q_out, ks, ks_slot, table, cu, logical, cache, slots, kwork, *, compress_ratio, mrope_section, rope_pos_offset):
        calls.append(q.shape[0])
        for t in (q, k, pos, cs, qw, kw, q_out, ks, ks_slot, table, cu, logical, cache, slots, kwork):
            assert t.data_ptr() % 16 == 0, "D-J1a: every pointer argument 16-byte aligned, as the stage's own are"
        assert q.shape[1] == 512 and k.shape[1] == 128 and cs.shape[-1] * 2 == 128 and kwork.shape[1] == 2 and cache.shape[1] == 64
    out = VS.prewarm_pre_indexer(fake_pre, torch.device("cpu"))
    assert calls == [64, 4100] and set(out) == {"small", "large"} and all(v == 0.0 for v in out.values()), "a fast call = a cache hit = 0"
    assert 64 <= 4096 < 4100, "the wheel tiles q 2x2 up to 4096 rows and 2x4 above: one dummy block per tile variant"




# =====================================================================================================================================
# the pages follow the EPISODE END (memory only as much and as long as the episode needs it)
# =====================================================================================================================================
def _order_with(prefix0, rest, max_ctx, max_reqs=2):
    o = S._rs5_order(prefix0=prefix0, state_in=prefix0 > 0, rest=rest)
    return dataclasses.replace(o, max_ctx=max_ctx, max_reqs=max_reqs)








def test_a_block_past_the_episode_end_is_refused_by_name_before_anything_is_read(monkeypatch):
    st, ops = _pre_stage(monkeypatch, max_seq=64, shapes=((128, 1), (8, 1)), out=None)
    S._accept(st)
    ops.phase = "queue"
    assert st.pools.cos_sin.shape[0] == 128 and st.spec.prefix_end == 64
    bad = S.blk(0, [(0, 0, 128, 0, 0)], layers=(4, 8))                    # the table holds 128 rows (the widest captured width) but the episode ends at 64
    with pytest.raises(VS.StageRefused, match="past the episode end 64"):
        st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(bad,), out_rows=(None,)))
    assert st.stats["replayed"] == 0


def test_the_planners_kv_hold_formula_matches_this_stages_pages(monkeypatch):
    """The planner's v100_kv_hold_bytes (verbatim fixture of ce885f487) = the K / V + indexer bytes this stage books for one QSA layer, for several episode
    ends and request counts (the planner's ``requests`` = max_reqs)."""
    import importlib.util
    import pathlib

    try:     # the LIVE planner when this tree has the function (after the merge); until then the verbatim extract of ce885f487 (named)
        from flliper.srt import formhp_pf2b_stages as P
        assert hasattr(P, "v100_kv_hold_bytes")
    except (ImportError, AssertionError):
        p = pathlib.Path(__file__).parent / "fixtures_v100qsa" / "planner_kv_hold_ce885.py"
        spec = importlib.util.spec_from_file_location("planner_kv_hold_ce885", p)
        P = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(P)
    g = VS.G
    assert (P.V100_KV_HKV, P.V100_KV_HEAD_DIM, P.V100_IDX_DIM, P.V100_IDX_RATIO, P.V100_KV_PAGE) == (g["hkv"], g["head_dim"], g["idx_dim"], g["idx_ratio"], g["kv_page"])
    for ntok in (1, 63, 64, 65, 1000, 4096, 65537):
        for reqs in (1, 2, 5):
            pg = VS.Pages([(r, 0, ntok) for r in range(reqs)], g)
            mine = 2 * g["hkv"] * pg.pages_total * g["kv_page"] * g["head_dim"] * 2 + pg.ipages_total * g["kv_page"] * g["idx_dim"] * 2
            assert mine == P.v100_kv_hold_bytes(ntok, reqs), (ntok, reqs)




def test_a_stage_with_its_own_copy_of_the_layout_is_red(monkeypatch):
    """SOURCE mutant: kv_payload_spec re-exec'd as a private copy that puts the ring key LAST -- it no longer follows the shared function (mutating the shared one
    changes the stage's answer, the copy does not)."""
    P = VS.load_program()
    base = VS.kv_payload_spec([7], [], 8, 1, 2, gdn_wb=False, n_ks=2)
    monkeypatch.setattr(P, "payload_spec", lambda *a, **k: [("zz", (1,), torch.uint8)])
    assert VS.kv_payload_spec([7], [], 8, 1, 2, gdn_wb=False, n_ks=2) == [("zz", (1,), torch.uint8)] != base       # the stage follows the shared function
    own_copy = lambda *a, **k: base                                                                                # a private copy would answer the old layout
    monkeypatch.setattr(VS, "kv_payload_spec", own_copy)
    assert VS.kv_payload_spec([7], [], 8, 1, 2, gdn_wb=False, n_ks=2) == base != [("zz", (1,), torch.uint8)]


def test_d_j1a_every_meta_view_starts_on_16_bytes_and_the_ring_tail_rows_follow_the_shared_function():
    for W, n in ((64, 1), (4100, 1), (2048, 2), (8, 3)):
        m = VS.Meta(W, n, ppr=3, ippr=2, dev="cpu", pin=False, ring=1)
        assert all(off % 16 == 0 for off, _dt, _cnt, _es in m.spans.values()), {k: v[0] for k, v in m.spans.items() if v[0] % 16}
    segs = [VS.Seg(0, 0, 6, 0, 0), VS.Seg(1, 6, 7, 4, 4)]
    assert VS.ring_tail_rows(segs) == [4, 5, 10, 11, 12]         # seg0 ends at 6 (positions 4, 5), seg1 (pos0 4, start row 6) ends at 11 (positions 8, 9, 10)


def test_a_request_ordinal_beyond_max_reqs_is_a_named_refusal_not_a_keyerror(monkeypatch):
    """Safety net behind the runner's precheck: the pass is lost BY NAME with the ordinal and max_reqs, before any capture or copy; Pages answers the same."""
    st, ops = _pre_stage(monkeypatch)                                   # two requests (ordinals 0, 1)
    S._accept(st)
    ops.phase = "queue"
    bad = S.blk(0, [(2, 0, 6, 0, 0)], layers=(4, 8))
    with pytest.raises(VS.StageRefused, match=r"ordinal\(s\) \[2\] beyond the ARM's max_reqs 2"):
        st.queue_pass(VS.Manifest(seq=1, episode=3, flags=0, blocks=(bad,), out_rows=(None,)))
    assert st.stats["replayed"] == 0 and st.stats["captured"] > 0
    for fn in (st.pages.slot_of, st.pages.cell0, st.pages.icell0):
        with pytest.raises(VS.StageRefused, match="request ordinal 5 is not one of the 2"):
            fn(5)
    with pytest.raises(VS.StageRefused):
        st.pages.icell(5, 3)
    assert st.pages.slot_of(-1) == st.pages.scratch_slot and st.pages.slot_of(1) == 1, "the scratch request and known ordinals are untouched"
    ok = S.blk(0, [(1, 0, 6, 0, 0)], layers=(4, 8))
    st.finish_pass(st.queue_pass(VS.Manifest(seq=2, episode=3, flags=0, blocks=(ok,), out_rows=(None,))))


def test_the_image_cells_come_from_the_shared_ck_cells_and_equal_the_hosts_rule(monkeypatch):
    """ck_cells / ck_group_starts of formhp_pf2b_program decide which cells KV_OUT carries (every position % 4 == 0, also the start of an open end group); the stage's Meta
    calls THEM. Marker in the loaded function shows up; a stage with its own copy would not see it (red)."""
    import inspect

    P = VS.load_program()
    for segs in KS_CASES:
        pages, m, v = _image(segs)
        want = [pages.icell(i, p // 4) for i, (p0, ln) in enumerate(segs) for p in range(p0, p0 + ln) if p % 4 == 0]
        assert v["ck_cell"][: m.n_ck].tolist() == want and m.n_ck == len(want)
        for i, (p0, ln) in enumerate(segs):             # the host's rule on the host's slots: ck_cells(locs, positions, 4) = locs[i] // 4 at the group starts
            pos = list(range(p0, p0 + ln))
            assert P.ck_cells(pos, pos, 4) == [p // 4 for p in pos if p % 4 == 0] == [pos[k] // 4 for k in P.ck_group_starts(pos, 4)]
    seen = []
    real = P.ck_cells
    monkeypatch.setattr(P, "ck_cells", lambda *a, **k: (seen.append(1), real(*a, **k))[1])
    _image([(0, 9), (4, 5)])
    assert len(seen) == 2, "one call per segment"
    src = inspect.getsource(VS.Meta.image)
    assert "if p % R == 0" not in src and "load_program().ck_cells(" in src, "no private copy of the group-start rule in the Meta"
    monkeypatch.setattr(P, "ck_cells", lambda *a, **k: [123456])
    pages, m, v = _image([(0, 8)])
    assert v["ck_cell"][0] == 123456 and m.n_ck == 1, "the stage follows the shared function"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-v100hcraw-1126 (264): the HC norms of a V100 stage layer get their RAW weight (the wheel's HC kernels add the 1 themselves)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _wheel_grouped_gemma_rmsnorm(x, weight, eps, num_groups):
    """vllm.models.qwen4_exp.nvidia.ops.hc._grouped_gemma_rmsnorm_kernel, its lines: ``rrms = rsqrt(sum(x * x) / GROUP_DIM + EPS)``, ``y = x * rrms``,
    ``y += y * w`` ("Gemma's (1 + w) affine is written this way to lower to an FMA") -- the kernel ADDS THE 1."""
    xf = x.float().reshape(x.shape[0], num_groups, -1)
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    y = y.reshape(x.shape[0], -1)
    return (y + y * weight.float()).to(x.dtype)


def test_264_the_wheel_hc_norm_gets_the_raw_weight_and_equals_the_model_s_norm(monkeypatch):
    """Z1D57 (dfac25ee9e) 26.11., 72k tokens, 96 marker lines asked from the cache: today's path 0 of 96 wrong, PF2b on 5090 + both 3080
    0 / 0, with v100a (layers 36-38) 17, with v100b (26) + v100a 71 / 77. The table carried ``1 + w`` (formhp_pf2b_v100w 'gemma') into a kernel that
    adds 1: ``x * rrms * (2 + w)`` at the input of both sub-blocks of every V100 stage layer."""
    from flliper.srt.layers.hyperconnection import GroupedGemmaRMSNorm

    HC, H = 4, 64
    g = torch.Generator().manual_seed(264)
    ref = GroupedGemmaRMSNorm(HC * H, eps=1e-6, group_size=H)                        # the model's: x_norm * (1.0 + weight)
    w = (torch.randn(HC * H, generator=g) * 0.2).clamp(-0.5, 0.5).bfloat16()
    ref.weight.data.copy_(w.float())
    x = (torch.randn(7, HC * H, generator=g) * 3.0).half()
    want = ref(x.float())
    table = (1.0 + w.float()).half()                                                 # the host's 'gemma' transform (formhp_pf2b_v100w)
    seen = []
    p = VS.OneCatParts.__new__(VS.OneCatParts)
    p.g = {"rms_eps": 1e-6, "hc_count": HC}
    p.ops = types.SimpleNamespace(hc=types.SimpleNamespace(_grouped_gemma_rmsnorm=_wheel_grouped_gemma_rmsnorm))
    p._project = lambda xn, w_, pre, a: seen.append(xn.float())
    a = types.SimpleNamespace(h=x)
    raw = table.clone()
    raw.sub_(1.0)                                                                    # what V100Stage._derive_weights makes of it
    p._mix(a, {"hc_attn.norm": table}, "hc_attn", raw)
    torch.testing.assert_close(seen[-1], want, atol=2e-2, rtol=2e-3)                 # the model's norm (fp16 rounding of the table)
    p._mix(a, {"hc_attn.norm": table}, "hc_attn")                                    # the form before: the table into the kernel
    ratio = (seen[-1] / want)[want.abs() > 0.5]
    exp = ((2.0 + w.float()) / (1.0 + w.float())).expand(7, -1)[want.abs() > 0.5]
    torch.testing.assert_close(ratio, exp, atol=2e-2, rtol=2e-2)                     # (2 + w) / (1 + w): 1.67 .. 3 here, about twice too large
    assert float(ratio.min()) > 1.6


def _hc_stage(monkeypatch):
    monkeypatch.setattr(VS, "weight_table", lambda kind, g=VS.G: [("hc_attn.norm", (g["hc_dim"],), torch.float16), ("hc_mlp.norm", (g["hc_dim"],), torch.float16)])
    ops = S.FakeOps()
    d = S.spec_dict(layers=[4, 8], kinds=["gdn", "gdn", "gdn", "qsa"], reqs=[[0, 0, 20], [1, 0, 8]], max_seq=64, shapes=[[8, 1], [8, 2], [6, 1]])
    st, _ = S.make_stage(d, ops, PreToy(ops))
    return st


def test_264_the_stage_derives_the_raw_hc_norm_weights_whenever_the_weights_stand(monkeypatch):
    monkeypatch.delenv(VS.V100_HC_RAW_ENV, raising=False)
    st = _hc_stage(monkeypatch)
    S._accept(st)
    assert sorted(st.pools.hcraw) == [4, 5, 6, 7], "every layer kind has the two HC norms"
    g = torch.Generator().manual_seed(12)
    ws = {}
    for l in (4, 7):
        for name in VS.HC_NORMS:
            w = (torch.randn(VS.G["hc_dim"], generator=g) * 0.15).clamp(-0.3, 0.3).bfloat16()
            st.weights[l][name].copy_((1.0 + w.float()).half())                      # the table: 1 + w
            ws[(l, name)] = w
    st._derive_weights()
    for (l, name), w in ws.items():
        got = st.pools.hcraw[l][name]
        assert got.dtype == torch.float16 and tuple(got.shape) == (VS.G["hc_dim"],)
        torch.testing.assert_close(1.0 + got.float(), st.weights[l][name].float(), atol=0, rtol=0)      # exact: the subtraction of 1 inside [0.5, 2]
        torch.testing.assert_close(got.float(), w.float(), atol=1e-3, rtol=0)
    p4 = {k: int(v.data_ptr()) for k, v in st.pools.hcraw[4].items()}
    # the switch off: the SAME buffers (the graphs baked their addresses) carry the table's value -- the form before, for the comparison at the device
    monkeypatch.setenv(VS.V100_HC_RAW_ENV, "0")
    st._derive_weights()
    assert {k: int(v.data_ptr()) for k, v in st.pools.hcraw[4].items()} == p4
    for (l, name) in ws:
        assert torch.equal(st.pools.hcraw[l][name], st.weights[l][name])
    monkeypatch.delenv(VS.V100_HC_RAW_ENV)
    st._derive_weights()
    assert torch.equal(1.0 + st.pools.hcraw[7]["hc_mlp.norm"].float(), st.weights[7]["hc_mlp.norm"].float())
    # the part list hands the kernels these buffers
    import inspect

    src = inspect.getsource(VS.OneCatParts.parts)
    assert 'self._mix(a, w, "hc_attn", nw_attn)' in src and 'self._combine_and_mix(a, w, "hc_attn", a.pend_blk, a.pend_inj, nw_attn)' in src
    assert 'self._combine_and_mix(a, w, "hc_mlp", a.blk_out, a.pend_inj, nw_mlp)' in src


# =====================================================================================================================================
# (268) formhp-pf2b-v100gate-1126: the GDN layer's gated norm gets the MODEL's output gate (the NF checkpoint: sigmoid), never the kernel's default
# =====================================================================================================================================
def _gated_rmsnorm(x, weight, bias, z=None, eps=1e-6, group_size=None, norm_before_gate=True, activation="swish"):
    """The wheel's ``rmsnorm_fn`` in torch (fla layernorm_guard: norm(x) * gate(z) for norm_before_gate), with the kernel's own default."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight.float()
    zf = z.float()
    gate = {"swish": zf * torch.sigmoid(zf), "silu": zf * torch.sigmoid(zf), "sigmoid": torch.sigmoid(zf)}[activation]
    return (out * gate).to(x.dtype)


def _gdn_norm_part(monkeypatch, model=None):
    seen = []

    def rmsnorm_fn(*a, **k):
        seen.append(k.get("activation", "<the kernel's default: swish>"))
        return _gated_rmsnorm(*a, **k)

    ops = types.SimpleNamespace(qsa=object(), gdn=object(), hc=object(), conv=object(), norm=types.SimpleNamespace(rmsnorm_fn=rmsnorm_fn))
    monkeypatch.setattr(VS, "load_onecat", lambda: types.SimpleNamespace(load_native_ops=lambda cuda_ok=True: (ops, {})))
    monkeypatch.setattr(VS, "weight_table", lambda kind, g=VS.G: [])
    d = S.spec_dict(layers=[4, 8], kinds=["gdn", "gdn", "gdn", "qsa"], reqs=[[0, 0, 20]], max_seq=64, shapes=[[8, 1]])
    if model is not None:
        d["model"] = model
    sp = VS.StageSpec.from_dict(d)
    fac = VS.OneCatParts(sp)
    pages = VS.Pages(sp.reqs, sp.g)
    pools = VS.Pools(sp, pages, "cpu", pre=fac.uses_pre)
    a, m = VS.Acts(8, sp.g, "cpu"), VS.Meta(8, 1, ppr=pages.ppr, ippr=pages.ippr, dev="cpu", pin=False, ring=1)
    g = sp.g
    gen = torch.Generator().manual_seed(268)
    w = {"gdn.norm": (1.0 + 0.1 * torch.randn(g["gdn_dv"], generator=gen)).half()}
    a.core.copy_(torch.randn(a.core.shape, generator=gen).to(a.core.dtype))
    a.qkvz.copy_((2.0 * torch.randn(a.qkvz.shape, generator=gen)).to(a.qkvz.dtype))
    parts = {p.name: p for p in fac.parts(4, "gdn", a, m, pools, w, first=False, last=False)}
    parts["gdn.norm"].fn()
    return sp, a, w, seen


def test_268_the_gdn_norm_gets_the_models_gate_told_by_the_host(monkeypatch):
    """Z1D60 (7af2ec1e44) 26.11., the number probe on one prompt, layer 36 once on a 3080 and once on v100a: ``normed`` rel 3.7. The model's
    ``RMSNormGated(..., activation=config.output_gate_type)`` is "sigmoid" for the NF checkpoint; the stage called the kernel with "swish"."""
    from flliper.srt.layers.attention.fla.layernorm_gated import rms_norm_ref

    sp, a, w, seen = _gdn_norm_part(monkeypatch, model={"gdn_gate": "sigmoid", "hidden_act": "silu", "norm_topk_prob": True, "rms_norm_eps": 1e-6})
    assert sp.gdn_gate == "sigmoid" and sp.gdn_gate_src == "told" and seen == ["sigmoid"]
    g = sp.g
    W, hv, dv = a.W, g["gdn_hv"], g["gdn_dv"]
    x, z = a.core.view(W * hv, dv).float(), a.qkvz[:, g["gdn_qkv"]:].reshape(W * hv, dv).float()
    # the MODEL's sum: norm(x) * weight * sigmoid(z) (qwen3_5.Qwen3_5GatedDeltaNet.norm with output_gate_type "sigmoid")
    want = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + g["rms_eps"]) * w["gdn.norm"].float() * torch.sigmoid(z)
    torch.testing.assert_close(a.normed.view(W * hv, dv).float(), want, atol=2e-2, rtol=2e-2)
    # the form before ("swish") is another vector: each element times its own z
    swish = want * z
    rel = float((swish - want).norm() / want.norm())
    assert rel > 1.0, rel
    # the repo's own reference of the kernel says the same of the two gates (silu(z) = z * sigmoid(z))
    ref = rms_norm_ref(x, w["gdn.norm"].float(), None, z=z, eps=g["rms_eps"], group_size=None, norm_before_gate=True, upcast=True)
    torch.testing.assert_close(ref, swish, atol=1e-4, rtol=1e-4)


def test_268_not_told_is_the_checkpoints_sigmoid_and_never_the_kernels_default(monkeypatch):
    sp, _a, _w, seen = _gdn_norm_part(monkeypatch)
    assert sp.gdn_gate == VS.GDN_GATE_DEFAULT == "sigmoid" and sp.gdn_gate_src == "default" and seen == ["sigmoid"]
    sp2, _a, _w, seen2 = _gdn_norm_part(monkeypatch, model={"gdn_gate": "swish"})          # a model that really gates with swish gets swish
    assert sp2.gdn_gate == "swish" and seen2 == ["swish"]
    import inspect

    assert 'activation="swish"' not in inspect.getsource(VS.OneCatParts), "no gate is written into the part: it is the spec's"


@pytest.mark.parametrize("model,word", [
    ({"gdn_gate": "tanh"}, "gdn_gate"),
    ({"hidden_act": "gelu"}, "hidden_act"),
    ({"norm_topk_prob": False}, "norm_topk_prob"),
    ({"rms_norm_eps": 1e-5}, "rms_norm_eps"),
])
def test_268_a_convention_the_stage_does_not_implement_is_refused_by_name(model, word):
    d = S.spec_dict(layers=[4, 8], kinds=["gdn", "gdn", "gdn", "qsa"], reqs=[[0, 0, 20]], max_seq=64)
    d["model"] = model
    with pytest.raises(VS.StageRefused, match=word):
        VS.StageSpec.from_dict(d)


def test_268_the_gate_is_baked_a_held_stage_with_another_gate_does_not_fit():
    d = S.spec_dict(layers=[4, 8], kinds=["gdn", "gdn", "gdn", "qsa"], reqs=[[0, 0, 20]], max_seq=64)
    old = VS.StageSpec.from_dict(dict(d, model={"gdn_gate": "swish"}))
    new = VS.StageSpec.from_dict(dict(d, model={"gdn_gate": "sigmoid"}))
    held = types.SimpleNamespace(state="warm", spec=old)
    assert VS.V100Stage.fit_reason(held, new) == "gdn_gate differs"
