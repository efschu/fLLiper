# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (5): the tier call of an EXL3 arena through ExLlamaV3's fused kernel (flliper.srt.expfmt.kernel_impl.exl3_cuda).

The kernel itself runs on a card; what is OURS is pinned here on the CPU with a stand-in for ``exllamav3_ext.exl3_moe_coop`` that takes
the real argument list, READS THE ARENA THROUGH THE POINTER TABLES (ctypes) and computes with the reference codec:
  * the nine pointer tables address gate / up / down trellis, suh, svh of every slot of the six row fields -- byte for byte;
  * the call hands the kernel the local ids with the range [0, S): another tier's lane (-1) and a zero weight contribute exactly 0;
  * more rows than one launch holds (256 slots) run in row chunks and give the same rows;
  * the result equals a float64 oracle from the arena's own tensors; ``out_fp32`` / ``add`` (tensor and thunk, evaluated after the
    experts) / ``routed_scaling_factor`` / the input dtype follow the tier call's contract; the result is never a view of the scratch;
  * tables are built once per arena and again for another arena; a missing kernel module refuses the stage by name.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from flliper.srt.expfmt import exl3_codec as C
from flliper.srt.expfmt.descriptor import FormatStageRefused
from flliper.srt.expfmt.kernel_impl import exl3_cuda as X

H, I, K13, K2, S = 256, 128, 4, 3, 5


@dataclass
class Block:                                       # the row fields of expfmt's Exl3ArenaBlock (formhp-exl3-1121 design), duck-typed
    w13: torch.Tensor
    w2: torch.Tensor
    su13: torch.Tensor
    sv13: torch.Tensor
    su2: torch.Tensor
    sv2: torch.Tensor
    codebook: str = "mul1"
    k13: int = K13
    k2: int = K2

    @property
    def num_experts(self):
        return int(self.w13.shape[0])

    @property
    def hidden(self):
        return int(self.su13.shape[-1])

    @property
    def inter(self):
        return int(self.sv13.shape[-1])


def _block(seed=1, slots=S):
    g = torch.Generator().manual_seed(seed)
    r16 = lambda *sh: torch.randint(-32768, 32768, sh, generator=g, dtype=torch.int32).to(torch.int16)           # noqa: E731
    f16 = lambda *sh: (torch.randn(sh, generator=g) * 0.25).to(torch.float16)                                    # noqa: E731
    return Block(r16(slots, 2, H // 16, I // 16, 16 * K13), r16(slots, I // 16, H // 16, 16 * K2), f16(slots, 2, H), f16(slots, 2, I),
                 f16(slots, I), f16(slots, H))


def _weights(b, s):
    wg = C.reconstruct_weight(b.w13[s, 0].numpy(), b.su13[s, 0].numpy(), b.sv13[s, 0].numpy(), b.codebook).astype(np.float64)
    wu = C.reconstruct_weight(b.w13[s, 1].numpy(), b.su13[s, 1].numpy(), b.sv13[s, 1].numpy(), b.codebook).astype(np.float64)
    wd = C.reconstruct_weight(b.w2[s].numpy(), b.su2[s].numpy(), b.sv2[s].numpy(), b.codebook).astype(np.float64)
    return wg, wu, wd


def _oracle(b, x, ids, w):
    out = np.zeros((x.shape[0], H))
    cache = {}
    for t in range(x.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            if e < 0 or float(w[t, j]) == 0.0:
                continue
            wg, wu, wd = cache.setdefault(e, _weights(b, e))
            g = x[t] @ wg
            out[t] += float(w[t, j]) * ((g / (1.0 + np.exp(-g)) * (x[t] @ wu)) @ wd)
    return out


class FakeExt:
    """``exl3_moe_coop`` with the binding's argument list; the weights come from the ADDRESSES in the tables."""

    def __init__(self):
        self.calls = []

    @staticmethod
    def _np(addr, shape, dtype):
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        return np.frombuffer(ctypes.string_at(int(addr), n), dtype=dtype).reshape(shape)

    def exl3_moe_coop(self, x, sel, rw, min_e, max_e, hi, gt, gsu, gsv, ut, usu, usv, dt, dsu, dsv, gb, ub, db, kg, ku, kd, mcg, mul1,
                      act, act_limit, gated, had_g, had_u, gu_g, gu_u, act_out, d_out, ctr, out, sh_out, sh_gate_w):
        assert sel.dtype == torch.int64 and rw.dtype == torch.float16 and x.dtype == torch.float16 and out.dtype == torch.float32
        assert (gb, ub, db, sh_out, sh_gate_w) == (None,) * 5 and act == 0 and gated is True and kg == ku
        assert sel.numel() <= X.MAX_SLOTS and out.shape[0] >= x.shape[0] and (mcg, mul1) == (False, True)
        inter = int(gu_u.shape[-1])
        self.calls.append((int(x.shape[0]), int(min_e), int(max_e)))
        cb = "mul1" if mul1 else ("mcg" if mcg else "3inst")
        xs = x.double().numpy()
        res = np.zeros((x.shape[0], hi))
        for t in range(x.shape[0]):
            for j in range(sel.shape[1]):
                e, w = int(sel[t, j]), float(rw[t, j])
                if w == 0.0 or not (min_e <= e < max_e):
                    continue
                e -= min_e
                rd = lambda tab, shape, dty: self._np(int(tab[e]), shape, dty)                                   # noqa: E731
                wg = C.reconstruct_weight(rd(gt, (hi // 16, inter // 16, int(16 * kg)), np.int16), rd(gsu, (hi,), np.float16),
                                          rd(gsv, (inter,), np.float16), cb).astype(np.float64)
                wu = C.reconstruct_weight(rd(ut, (hi // 16, inter // 16, int(16 * ku)), np.int16), rd(usu, (hi,), np.float16),
                                          rd(usv, (inter,), np.float16), cb).astype(np.float64)
                wd = C.reconstruct_weight(rd(dt, (inter // 16, hi // 16, int(16 * kd)), np.int16), rd(dsu, (inter,), np.float16),
                                          rd(dsv, (hi,), np.float16), cb).astype(np.float64)
                g = xs[t] @ wg
                res[t] += w * ((g / (1.0 + np.exp(-g)) * (xs[t] @ wu)) @ wd)
        out[: x.shape[0]].copy_(torch.from_numpy(res).float())


    # ---- the grouped kernel (exl3_moe + exl3_moe_gather) with the bindings' argument lists; semantics as exl3_moe.cu states them:
    # the fused kernel writes, for every expert with lo <= count <= hi, its count rows -- already weighted -- into the slots
    # fused_base[e] .. + count; the gather adds, per token and in k order, the slots slot_base[e] + (inv_order[a] - expert_start[e])
    # of its assignments a = token * top_k + k with a local expert (kind 1 = weight already applied).
    def exl3_moe_max_concurrency(self, device):
        return 3

    def exl3_moe(self, x, out, count, tok, wts, sg, su, ig, iu, act, kg, ku, kd, gt, gsu, gsv, ut, usu, usv, dt, dsu, dsv, gm, gmul, um, umul,
                 dm, dmul, act_limit, num_active, scratch, fused_base, lo, hi, m_tile):
        assert x.dtype == torch.float16 and x.is_contiguous() and out.dtype == torch.float32 and tuple(out.shape) == tuple(x.shape)
        wide = scratch is None                                    # the wide call: no slots, the weighted rows are added into ``out`` by token
        if wide:
            assert fused_base is None
            fused_base, scratch = torch.cumsum(count, 0) - count, torch.zeros((int(tok.numel()), int(x.shape[1])), dtype=torch.float32)
        assert count.dtype == tok.dtype == fused_base.dtype == torch.int64 and wts.dtype == torch.float16 and tok.is_contiguous() and wts.is_contiguous()
        assert tuple(sg.shape) == tuple(su.shape) and sg.shape[2] == x.shape[1] and tuple(ig.shape) == tuple(iu.shape) and ig.shape[1] == sg.shape[1]
        assert (act, act_limit, num_active) == (0, 0.0, -1) and kg == ku
        assert (lo, hi, m_tile) in (X.ROW_TILES if wide and X.row_tiles(x.device, True) != X.ONE_TILE else X.ONE_TILE)      # 422b-1227: a wide call makes a launch a row tile
        assert (gm, gmul, um, umul, dm, dmul) == (False, True) * 3 and scratch.dtype == torch.float32 and scratch.is_contiguous()
        e_n, hi_w, inter = int(gt.numel()), int(x.shape[1]), int(ig.shape[-1])
        assert int(count.numel()) == e_n + 1 and int(count.sum()) == int(tok.numel()) == int(wts.numel()) == int(scratch.shape[0])
        start = torch.cumsum(count, 0) - count
        assert torch.equal(fused_base, start) and (wide or int(x.shape[0]) <= X.FUSED_ROWS) and int(count[:e_n].max()) <= X.FUSED_ROWS
        xs = x.double().numpy()
        for e in range(e_n):
            c, s0 = int(count[e]), int(start[e])
            if not lo <= c <= hi:
                continue
            rd = lambda tab, shape, dty: self._np(int(tab[e]), shape, dty)                                       # noqa: E731
            wg = C.reconstruct_weight(rd(gt, (hi_w // 16, inter // 16, int(16 * kg)), np.int16), rd(gsu, (hi_w,), np.float16),
                                      rd(gsv, (inter,), np.float16), "mul1").astype(np.float64)
            wu = C.reconstruct_weight(rd(ut, (hi_w // 16, inter // 16, int(16 * ku)), np.int16), rd(usu, (hi_w,), np.float16),
                                      rd(usv, (inter,), np.float16), "mul1").astype(np.float64)
            wd = C.reconstruct_weight(rd(dt, (inter // 16, hi_w // 16, int(16 * kd)), np.int16), rd(dsu, (inter,), np.float16),
                                      rd(dsv, (hi_w,), np.float16), "mul1").astype(np.float64)
            toks = tok[s0:s0 + c]
            assert len(set(toks.tolist())) == c, "a token twice under one expert"
            for j in range(c):
                xt = xs[int(toks[j])]
                g = xt @ wg
                scratch[s0 + j].copy_(torch.from_numpy(float(wts[s0 + j]) * ((g / (1.0 + np.exp(-g)) * (xt @ wu)) @ wd)).float())
                if wide:
                    out[int(toks[j])] += scratch[s0 + j]
        self.fused.append((int(x.shape[0]), int(count[e_n])))
        self.decoded.append(int(((count[:e_n] >= lo) & (count[:e_n] <= hi)).sum()))

    def exl3_moe_gather(self, out, scratch, flat_expert, inv_order, expert_start, slot_base, slot_kind, wts):
        t_n, e_n = int(out.shape[0]), int(slot_base.numel())
        top_k = int(flat_expert.numel()) // t_n
        assert flat_expert.numel() == t_n * top_k == inv_order.numel() and expert_start.numel() == e_n == slot_kind.numel()
        for t in range(t_n):
            for k in range(top_k):
                a = t * top_k + k
                e = int(flat_expert[a])
                if 0 <= e < e_n and int(slot_kind[e]):
                    assert int(slot_kind[e]) == 1
                    out[t] += scratch[int(slot_base[e]) + int(inv_order[a]) - int(expert_start[e])]
        self.gathers += 1


@pytest.fixture()
def fake():
    f = FakeExt()
    f.fused, f.gathers, f.decoded = [], 0, []
    X.set_ext(f)
    X._TABLES.clear()
    X._SCRATCH.clear()
    X._FUSED.clear()
    yield f
    X.set_ext(None)
    X._TABLES.clear()
    X._SCRATCH.clear()
    X._FUSED.clear()


def _call(rows, top_k, seed=0):
    g = torch.Generator().manual_seed(100 + seed)
    x = (torch.randn((rows, H), generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.randint(-1, S, (rows, top_k), generator=g, dtype=torch.int32)
    w = torch.rand((rows, top_k), generator=g, dtype=torch.float32)
    return x, ids, w


def test_the_nine_tables_address_every_slots_projection_bytes():
    b = _block()
    t = X.pointer_tables(b)
    assert len(t) == 9 and all(v.dtype == torch.int64 and tuple(v.shape) == (S,) and v.is_contiguous() for v in t)
    rd = FakeExt._np
    for s in range(S):
        assert np.array_equal(rd(t[0][s], b.w13[s, 0].shape, np.int16), b.w13[s, 0].numpy())
        assert np.array_equal(rd(t[3][s], b.w13[s, 1].shape, np.int16), b.w13[s, 1].numpy())
        assert np.array_equal(rd(t[6][s], b.w2[s].shape, np.int16), b.w2[s].numpy())
        for i, f in ((1, b.su13[s, 0]), (2, b.sv13[s, 0]), (4, b.su13[s, 1]), (5, b.sv13[s, 1]), (7, b.su2[s]), (8, b.sv2[s])):
            assert np.array_equal(rd(t[i][s], f.shape, np.float16), f.numpy()), (s, i)
    assert X.pointer_tables(b) is t                                               # built once per arena
    assert X.pointer_tables(_block(seed=2)) is not t                              # another arena: other addresses, other tables
    view = Block(b.w13[::2], b.w2[::2], b.su13[::2], b.sv13[::2], b.su2[::2], b.sv2[::2])   # every second slot: the stride decides
    tv = X.pointer_tables(view)
    assert np.array_equal(rd(tv[3][1], b.w13[2, 1].shape, np.int16), b.w13[2, 1].numpy())
    bad = Block(b.w13.transpose(1, 2), b.w2, b.su13, b.sv13, b.su2, b.sv2)
    with pytest.raises(FormatStageRefused, match="contiguous"):
        X.pointer_tables(bad)


def test_the_tier_call_equals_the_oracle_and_masks_foreign_lanes(fake):
    b = _block()
    x, ids, w = _call(6, 10)
    ids[2] = -1                                                                    # a row whose experts all live elsewhere
    w[4, 3] = 0.0
    got = X.masked_moe(x, b, ids, w)
    want = _oracle(b, x.to(torch.float16).double().numpy(), ids.numpy(), w.to(torch.float16).double().numpy())
    assert got.dtype == torch.bfloat16 and tuple(got.shape) == (6, H)
    assert np.allclose(got.double().numpy(), want, rtol=2e-2, atol=2e-3)
    assert torch.count_nonzero(got[2]) == 0
    assert fake.calls == [(6, 0, S)]
    assert X.launches_per_layer(1, 10) == 2 and X.launches_per_layer(6, 10) == 3 and X.rows_per_launch(10) == 25


def test_more_rows_than_one_launch_run_in_row_chunks_with_the_same_rows(fake, monkeypatch):
    """The cooperative kernel in row chunks -- the measurement arm (FLLIPER_EXL3_MOE_GROUPED=0; the default runs such a call through
    the grouped kernel, below). This synthetic call repeats an expert within a row, which only this path takes."""
    monkeypatch.setenv(X.ENV_GROUPED, "0")
    b = _block()
    x, ids, w = _call(60, 10, seed=3)
    got = X.masked_moe(x, b, ids, w, out_fp32=True)
    assert [c[0] for c in fake.calls] == [25, 25, 10] and X.launches_per_layer(60, 10) == 9
    want = _oracle(b, x.to(torch.float16).double().numpy(), ids.numpy(), w.to(torch.float16).double().numpy())
    assert got.dtype == torch.float32 and np.allclose(got.double().numpy(), want, rtol=1e-4, atol=1e-5)
    one = X.masked_moe(x[25:26], b, ids[25:26], w[25:26], out_fp32=True)
    assert torch.equal(one[0], got[25])                                           # a row does not depend on its chunk
    with pytest.raises(FormatStageRefused, match="top-k"):
        X.rows_per_launch(300)


def test_out_fp32_add_scaling_and_no_view_of_the_scratch(fake):
    b = _block()
    x, ids, w = _call(3, 4, seed=5)
    base = X.masked_moe(x, b, ids, w, out_fp32=True)
    keep = base.clone()
    order = []
    plus = torch.full((3, H), 2.0, dtype=torch.bfloat16)

    def thunk():
        order.append(len(fake.calls))
        return plus

    n0 = len(fake.calls)
    summed = X.masked_moe(x, b, ids, w, out_fp32=True, add=thunk)
    assert order == [n0 + 1] and torch.allclose(summed, keep + 2.0)                # the thunk ran after the experts
    assert torch.allclose(X.masked_moe(x, b, ids, w, out_fp32=True, add=plus), keep + 2.0)
    assert torch.equal(X.masked_moe(x, b, ids, w, out_fp32=True, add=lambda: None), keep)      # formhp-422b-1222: a thunk with nothing to add
    assert torch.allclose(X.masked_moe(x, b, ids, w, out_fp32=True, routed_scaling_factor=0.5), keep * 0.5)
    assert torch.equal(base, keep), "an earlier result changed: it was a view of the shared scratch"
    f32 = X.masked_moe(x.float(), b, ids, w)
    assert f32.dtype == torch.float32 and f32.data_ptr() != X._SCRATCH[("cpu", H, I)]["out"].data_ptr()
    with pytest.raises(ValueError, match="out_fp32"):
        X.masked_moe(x, b, ids, w, add=plus)
    with pytest.raises(ValueError, match="arena of width"):
        X.masked_moe(x[:, :128], b, ids, w)


def test_without_the_kernel_module_the_stage_refuses_by_name(monkeypatch):
    X.set_ext(None)
    monkeypatch.setitem(sys.modules, "exllamav3_ext", None)                        # import raises ImportError
    with pytest.raises(FormatStageRefused, match="exllamav3_ext"):
        X.ext()
    monkeypatch.setitem(sys.modules, "exllamav3_ext", type(sys)("exllamav3_ext"))  # an old build without the fused kernel
    with pytest.raises(FormatStageRefused, match="exl3_moe_coop"):
        X.ext()


# ---------------------------------------------------------------------------------------------------------------------------------
# formhp-exl3-1121: the GROUPED kernel for tier calls of more rows than one cooperative launch (FINDING 21.11.: 25-row chunks made a
# 4096-row call 164 launches and a bs 8 verify round three per layer and card)

@pytest.mark.parametrize("rows", [171, 173, 300])         # top-3 lanes: one cooperative launch holds 85 rows -- grouped from the third launch (171 rows)
def test_more_rows_than_one_launch_run_grouped_and_give_the_oracles_numbers(fake, rows, monkeypatch):
    monkeypatch.delenv(X.ENV_GROUPED, raising=False)          # the default
    monkeypatch.delenv(X.ENV_GROUPED_MIN_ROWS, raising=False)
    assert X.grouped_on()
    b = _block(seed=3)
    assert rows > X.rows_per_launch(3) and rows >= X.grouped_min_rows(X.rows_per_launch(3))
    g = torch.Generator().manual_seed(rows)
    x = (torch.randn(rows, H, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(S + 3, generator=g)[:3] for _ in range(rows)]).to(torch.int64)      # ids >= S: another tier's lanes
    ids[ids >= S] = -1
    w = torch.rand(rows, 3, generator=g)
    w[torch.rand(rows, 3, generator=g) < 0.15] = 0.0
    out = X.masked_moe(x, b, ids, w, out_fp32=True)
    want = _oracle(b, x.double().numpy(), ids.numpy(), w.to(torch.float16).double().numpy())
    assert float(np.abs(out.double().numpy() - want).max()) <= 2e-3 * max(1.0, float(np.abs(want).max()))
    launches = len(X.ROW_TILES) if rows > X.FUSED_ROWS else 1
    assert not fake.calls and len(fake.fused) == launches and fake.gathers == int(rows <= X.FUSED_ROWS), (fake.calls, fake.fused)
    foreign = int(((ids < 0) | (w.to(torch.float16) == 0)).sum())
    assert sum(f[1] for f in fake.fused) == launches * foreign, "the sentinel bucket holds exactly the foreign and zero-weight lanes"
    none = X.masked_moe(x, b, torch.full((rows, 3), -1, dtype=torch.int64), w, out_fp32=True)
    assert float(none.abs().max()) == 0.0                                                # a card without a lane returns zeros


def test_a_wide_call_is_a_launch_a_tile_and_decodes_an_expert_once_per_256_of_its_own_rows(fake, monkeypatch):
    monkeypatch.delenv(X.ENV_TILES, raising=False)
    b, rows = _block(seed=5), 700
    g = torch.Generator().manual_seed(9)
    x = (torch.randn(rows, H, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(S + 3, generator=g)[:3] for _ in range(rows)]).to(torch.int64)
    ids[ids >= S] = -1
    ids[:, 0] = torch.where((ids[:, 1:] == 0).any(1), torch.tensor(-1), torch.tensor(0))      # expert 0: far more than 256 rows
    w = torch.rand(rows, 3, generator=g)
    out = X.masked_moe(x, b, ids, w, out_fp32=True).clone()
    want = _oracle(b, x.double().numpy(), ids.numpy(), w.to(torch.float16).double().numpy())
    assert float(np.abs(out.double().numpy() - want).max()) <= 2e-3 * max(1.0, float(np.abs(want).max()))
    n = [int(((ids == e) & (w.to(torch.float16) != 0)).sum()) for e in range(S)]
    tiles = len(X.ROW_TILES)
    assert n[0] > 2 * X.FUSED_ROWS and len(fake.fused) == tiles and sum(fake.decoded) == sum(-(-c // X.FUSED_ROWS) for c in n)
    monkeypatch.setenv(X.ENV_TILES, "0")
    one = X.masked_moe(x, b, ids, w, out_fp32=True).clone()
    assert len(fake.fused) == tiles + 1 and fake.decoded[-1] == sum(-(-c // X.FUSED_ROWS) for c in n) and float((one - out).abs().max()) <= 1e-4 * float(out.abs().max())
    monkeypatch.setenv(X.ENV_WIDE, "0")
    old = X.masked_moe(x, b, ids, w, out_fp32=True)
    assert len(fake.fused) == tiles + 1 + 3 and float((old - out).abs().max()) <= 1e-4 * float(out.abs().max())


def test_one_launch_stays_cooperative_and_the_switch_keeps_the_old_path(fake, monkeypatch):
    monkeypatch.delenv(X.ENV_GROUPED, raising=False)
    b = _block(seed=4)
    g = torch.Generator().manual_seed(8)
    monkeypatch.delenv(X.ENV_GROUPED_MIN_ROWS, raising=False)
    per = X.rows_per_launch(3)
    n3 = 2 * per + 5                                                                   # a call of THREE cooperative launches (moe 7)
    x = (torch.randn(n3, H, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(S, generator=g)[:3] for _ in range(n3)]).to(torch.int64)
    w = torch.rand(n3, 3, generator=g)
    X.masked_moe(x[:per], b, ids[:per], w[:per], out_fp32=True)
    assert len(fake.calls) == 1 and not fake.fused                                   # decode-sized: the cooperative kernel, one launch
    assert len(X._FUSED) == 1, "the grouped kernel's buffers exist from the first tier call on (never first made inside a graph capture)"
    fake.calls.clear()
    X.masked_moe(x[:per + 5], b, ids[:per + 5], w[:per + 5], out_fp32=True)
    assert len(fake.calls) == 2 and not fake.fused, "two cooperative launches stay cooperative (moe 7)"
    a = X.masked_moe(x, b, ids, w, out_fp32=True).clone()
    assert len(fake.fused) == 1
    monkeypatch.setenv(X.ENV_GROUPED, "0")
    fake.calls.clear()
    c = X.masked_moe(x, b, ids, w, out_fp32=True)
    assert len(fake.calls) == 3 and len(fake.fused) == 1                             # the measurement arm: row chunks as before
    assert float((a - c).abs().max()) <= 2e-3 * float(a.abs().max())
    assert X.fused_buffer_bytes(x.device, H, I, 3) == 2 * 3 * X.FUSED_ROWS * (H + I) * 2 + X.FUSED_ROWS * 3 * H * 4 + X.FUSED_ROWS * 3 * 8 * 2


def test_the_work_buffers_are_a_plan_post_of_the_host_and_never_a_runtime_hold(fake, monkeypatch):
    """The kernels'
    persistent work buffers are booked BY THE PLAN as one named host post.

    FINDING boots X3A15 (21.11.): they were booked with a plain runtime ``hold`` after they were allocated; the ledger
    counts a plain hold as a transient still to come, took the 161 MiB off the free VRAM a second time and refused the warm-up's seats
    and sampling graph sweeps -- ``CXXWARM BOOT FAIL``, rounds in Python. No allocation site may hold again."""
    from types import SimpleNamespace

    from flliper.srt import formhp_expert_format as ef
    from flliper.srt import formhp_vram_ledger as fvl
    from flliper.srt.layers.quantization import exl3 as Q

    monkeypatch.delenv(X.ENV_GROUPED, raising=False)
    monkeypatch.delenv(Q.ENV_UNPACK_ROWS, raising=False)
    monkeypatch.delenv(Q.ENV_BUNDLE, raising=False)
    total = (X.PLAN_SCRATCH_MIB + X.PLAN_PLE_DECODE_MIB + X.PLAN_MLP_FUSED_MIB + X.PLAN_GROUPED_MIB + X.PLAN_UNPACK_MIB
             + X.PLAN_BUNDLE_MIB)                                                                               # 26 + 24 + 3 + 91 + 60 + 48
    assert X.host_work_buffers_plan_mib() == 256 >= total == 252                                               # -> 8-MiB steps
    monkeypatch.setenv(Q.ENV_BUNDLE, "0")
    assert X.host_work_buffers_plan_mib() == 208
    monkeypatch.setenv(X.ENV_GROUPED, "0")
    assert X.host_work_buffers_plan_mib() == 120
    monkeypatch.setenv(Q.ENV_UNPACK_ROWS, "0")
    assert X.host_work_buffers_plan_mib() == 56
    monkeypatch.delenv(X.ENV_GROUPED, raising=False)
    monkeypatch.delenv(Q.ENV_UNPACK_ROWS, raising=False)
    monkeypatch.delenv(Q.ENV_BUNDLE, raising=False)
    # the plan's host side items carry it under an EXL3 boot only, and it books at the capture phase
    monkeypatch.setattr(ef, "current", lambda: SimpleNamespace(name="exl3"))
    assert fvl.exl3_work_buffers_book_mib() == 256 and fvl.host_side_items_mib(64)[fvl.EXL3_BUFFERS_ITEM] == 256
    assert fvl._TERM_PHASE[fvl.EXL3_BUFFERS_ITEM] == "capture"
    monkeypatch.setattr(ef, "current", lambda: SimpleNamespace(name="nvfp4"))
    assert fvl.exl3_work_buffers_book_mib() == 0 and fvl.EXL3_BUFFERS_ITEM not in fvl.host_side_items_mib(64)
    # no allocation site makes a runtime hold
    monkeypatch.setattr(fvl, "hold", lambda *a, **k: pytest.fail("a work buffer must not be booked with a runtime hold"))
    monkeypatch.setattr(X, "_SCRATCH", {})
    monkeypatch.setattr(X, "_FUSED", {})
    monkeypatch.setattr(Q, "_UNPACK_BUF", {})
    dev = torch.device("cpu")
    X._scratch(dev, 256, 128, 40)
    X._scratch(dev, 256, 128, 4096)
    X._fused_buffers(dev, 256, 128, 3)
    assert int(Q._unpack_buffer(dev, 1000).numel()) == 1000 and int(Q._unpack_buffer(dev, 4000).numel()) == 4000
    assert not hasattr(X, "ledger_hold")


# ---------------------------------------------------------------------------------------------------------------------------------
# moe 7: the grouped kernel from the THIRD cooperative launch on

def test_the_grouped_kernel_starts_where_a_tier_call_would_need_a_third_cooperative_launch(monkeypatch):
    """MEASURED boot gap X3A37 (22.11., top-10 = 25 rows a cooperative launch; ms a tier call grouped / cooperative): 5090 at 40 / 48 /
    56 / 64 rows 0.357/0.245, 0.342/0.277, 0.343/0.352, 0.358/0.371; 3080 0.413/0.429, 0.492/0.522, 0.506/0.700, 0.570/0.732. Two launches stay
    cooperative, the third is where the grouped kernel wins; the bound of before (64) left 56 rows -- seven seats -- on three launches a card."""
    monkeypatch.delenv(X.ENV_GROUPED_MIN_ROWS, raising=False)
    per10 = X.rows_per_launch(10)
    assert per10 == 25 and X.grouped_min_rows(per10) == 51
    assert X.grouped_min_rows(X.rows_per_launch(3)) == 171                      # 85 rows a launch: the third launch begins at row 171
    assert X.grouped_min_rows(4) == X.GROUPED_MIN_ROWS == 26, "never under the floor"
    seats = {n: 8 * n for n in range(1, 9)}                                      # decode rows by seats
    kern = {n: ("grouped" if r > per10 and r >= X.grouped_min_rows(per10) else "cooperative") for n, r in seats.items()}
    assert kern == {1: "cooperative", 2: "cooperative", 3: "cooperative", 4: "cooperative", 5: "cooperative", 6: "cooperative", 7: "grouped", 8: "grouped"}
    monkeypatch.setenv(X.ENV_GROUPED_MIN_ROWS, "64")                             # the bound of before, as a measurement arm
    assert X.grouped_min_rows(per10) == 64
    monkeypatch.setenv(X.ENV_GROUPED_MIN_ROWS, "quatsch")
    assert X.grouped_min_rows(per10) == 51


@pytest.mark.parametrize("rows,grouped", [(170, False), (171, True), (200, True)])       # top-3 lanes: 85 rows a cooperative launch
def test_a_tier_call_takes_the_kernel_of_the_rule(fake, rows, grouped, monkeypatch):
    monkeypatch.delenv(X.ENV_GROUPED, raising=False)
    monkeypatch.delenv(X.ENV_GROUPED_MIN_ROWS, raising=False)
    b = _block(seed=5)
    g = torch.Generator().manual_seed(rows)
    x = (torch.randn(rows, H, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(S, generator=g)[:3] for _ in range(rows)]).to(torch.int64)
    w = torch.rand(rows, 3, generator=g)
    out = X.masked_moe(x, b, ids, w, out_fp32=True)
    want = _oracle(b, x.double().numpy(), ids.numpy(), w.to(torch.float16).double().numpy())
    assert float(np.abs(out.double().numpy() - want).max()) <= 2e-3 * max(1.0, float(np.abs(want).max()))
    if grouped:
        assert fake.fused and not fake.calls, "from the third launch on: the grouped kernel"
    else:
        assert len(fake.calls) == 2 and not fake.fused, "two cooperative launches stay cooperative"


def test_a_wider_window_never_takes_a_buffer_away_from_a_recorded_graph():
    """formhp-422b-1222 (boot4): the slot buffers and every output buffer keep their addresses for the run, whatever widths follow."""
    dev = torch.device("cpu")
    a = dict(X._scratch(dev, 256, 384, 4))
    b = X._scratch(dev, 256, 384, 3000)
    c = X._scratch(dev, 256, 384, 6000)
    again = X._scratch(dev, 256, 384, 4)
    assert all(again[k] is a[k] for k in a) and all(b[k] is a[k] for k in a if k != "out")
    assert b["out"].shape[0] >= 3000 and c["out"].shape[0] >= 6000 and X._scratch(dev, 256, 384, 3000)["out"] is b["out"]


def test_the_tables_of_a_recorded_graph_survive_any_number_of_streamed_arenas(monkeypatch):
    """formhp-422b-1222 (boot5): the table cache is bounded, but never at the cost of a table a captured graph points at."""
    monkeypatch.setattr(X, "_TABLES", {}), monkeypatch.setattr(X, "_PINNED", {}), monkeypatch.setattr(X, "_TABLES_MAX", 4)
    blocks = [_block(seed=50 + i) for i in range(7)]
    now = {"on": True}
    monkeypatch.setattr(X, "_capturing", lambda: now["on"])
    kept = X.pointer_tables(blocks[0])
    now["on"] = False
    warm = X.pointer_tables(blocks[1])
    for b in blocks[2:]:
        X.pointer_tables(b)
        assert X.pointer_tables(blocks[1]) is warm                     # used again and again: never the oldest
    assert len(X._TABLES) <= 4 and X.pointer_tables(blocks[0]) is kept
    now["on"] = True
    assert X.pointer_tables(blocks[1]) is warm and len(X._PINNED) == 2  # recorded later: pinned from then on
