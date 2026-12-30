# SPDX-License-Identifier: Apache-2.0
"""422b-1227: a prompt's experts unpacked together (expfmt/kernel_impl/exl3_recon.py, ExLlamaV3's ragged groups). CPU only: the launches are stood in for by what they compute, the matrices come from the
addresses in the arena's tables; the arithmetic on the cards is measured there."""

from __future__ import annotations

import os
import random
import types

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_pf2b_switches as SW  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_cuda as XG  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_recon as R  # noqa: E402

H, I, S, K = 6, 10, 7, 3


class Ext:
    def __init__(self, gated):
        g = torch.Generator().manual_seed(1)
        self.mat = {**{("in", 100 * j + e): torch.randn((H, I), generator=g) for j in range(2) for e in range(S)}, **{("out", 200 + e): torch.randn((I, H), generator=g) for e in range(S)}}
        self.tabs = [torch.arange(S) + base for base in (0, 0, 0, 100, 100, 100, 200, 200, 200)]
        self.gated, self.groups = gated, []

    def reconstruct_had_batch(self, w, tr, su, sv, bits, mcg, mul1):
        assert (mcg, mul1) == (False, True) and torch.equal(tr, su) and torch.equal(tr, sv) and tr.is_contiguous() and w.is_contiguous()
        for b, a in enumerate(tr.tolist()):
            w[b].copy_(self.mat["out" if a >= 200 else "in", a])

    def exl3_moe_rows(self, x, tok, start, count, xs):
        at = 0
        for a, n in zip(start.tolist(), count.tolist()):
            xs[at: at + n].copy_(x[tok[a: a + n]])
            at += n
        assert at == xs.shape[0]
        self.groups.append(count.tolist())

    def hgemm_ragged(self, a, b, c, counts):
        assert sum(counts) == a.shape[0] == c.shape[0] and len(counts) == b.shape[0]
        at = 0
        for e, n in enumerate(counts):
            c[at: at + n].copy_(a[at: at + n].float() @ b[e].float())
            at += n

    def silu_mul(self, g, u, a, limit):
        a.copy_(torch.nn.functional.silu(g.float()) * u.float())

    def clamped_relu2_mul(self, g, u, a, limit):
        a.copy_((limit * torch.tanh(torch.relu(u.float()) / limit)).square())

    def one(self, e, row):
        u = row @ self.mat["in", 100 + e]
        u = torch.nn.functional.silu(row @ self.mat["in", e]) * u if self.gated else (16.0 * torch.tanh(torch.relu(u) / 16.0)).square()
        return u @ self.mat["out", 200 + e]


def _window(rows, seed=5):
    g = torch.Generator().manual_seed(seed)
    p = torch.tensor([50.0, 9, 4, 0.0, 1, 0.3, 0.05, 20, 20])                        # place 3 gets no row; ids 7 and 8 are another tier's
    sel = torch.multinomial(p.expand(rows, 9) + 1e-9, K, generator=g)
    sel = torch.where(sel < S, sel, torch.full_like(sel, -1))
    w = torch.rand((rows, K), generator=g).half()
    w[4, 0] = 0.0
    return (torch.randn((rows, H), generator=g) * 0.4).half(), sel, w


def _counts(sel, w):
    c = R.RowCounts("cpu", S)
    c.take(sel, w)
    return c.get()


@pytest.mark.parametrize("gated", (False, True))
@pytest.mark.parametrize("group,rows", ((4, 64), (1, 4096), (3, 37)))
def test_every_lane_once_whatever_the_group_s_size(monkeypatch, gated, group, rows):
    monkeypatch.setattr(R, "_BUF", {})
    monkeypatch.setenv(R.ENV_GROUP, str(group))
    monkeypatch.setenv(R.ENV_ROWS, str(rows))
    ext, (x, sel, w) = Ext(gated), _window(300)
    out = torch.full((300, H), 2.0)
    n = _counts(sel, w)
    R.add_experts(ext, x, sel, w, S, I, ext.tabs, 2.5, 2.5, gated, 16.0, n, out)
    want = torch.full((300, H), 2.0)
    for t in range(300):
        for j in range(K):
            e = int(sel[t, j])
            if e >= 0:
                want[t] += float(w[t, j]) * ext.one(e, x[t].float())
    assert float((out - want).abs().max()) < 2e-2 * float(want.abs().max())
    assert all(len(g) <= group and sum(g) <= rows for g in ext.groups) and sum(map(sum, ext.groups)) == sum(n)
    b = next(iter(R._BUF.values()))
    assert sum(int(t.numel()) * t.element_size() for t in b.values() if torch.is_tensor(t)) == R.work_bytes(H, I, gated), "what the plan books"


def test_a_wrong_number_raises_and_never_passes_in_silence(monkeypatch):
    monkeypatch.setattr(R, "_BUF", {})
    monkeypatch.setattr(R, "_CHECKS", [])
    ext, (x, sel, w) = Ext(False), _window(90)
    n = _counts(sel, w)
    n[0], n[1] = n[0] - 1, n[1] + 1
    with pytest.raises(RuntimeError, match="WRONG ROW COUNTS"):
        R.add_experts(ext, x, sel, w, S, I, ext.tabs, 3.0, 3.0, False, 16.0, n, torch.zeros((90, H)))
    with pytest.raises(ValueError, match="6 row counts"):
        R.add_experts(ext, x, sel, w, S, I, ext.tabs, 3.0, 3.0, False, 16.0, n[:-1], torch.zeros((90, H)))


def test_the_groups_hold_every_row_once():
    r = random.Random(1)
    for _ in range(500):
        c = [int(r.random() ** 4 * r.choice((50, 900, 9000))) for _ in range(r.randrange(1, 70))]
        g, rows = r.choice(((4, 4096), (2, 2048), (8, 16384), (1, 64)))
        seen = {}
        for q in R.plan(c, g, rows):
            assert 0 < len(q) <= g and sum(n for *_x, n in q) <= rows
            for e, a, n in q:
                assert n > 0 and seen.get(e, 0) == a
                seen[e] = a + n
        assert all(seen.get(e, 0) == n for e, n in enumerate(c))


def test_who_takes_it_and_that_the_numbers_stay_in_their_block(monkeypatch):
    ext = Ext(False)
    assert R.known() is None
    with R.rows_known([1, 2]):
        assert R.known() == [1, 2]
        with R.rows_known(None):
            assert R.known() is None
    assert R.known() is None
    for env in (R.ENV, R.ENV_FROM):
        monkeypatch.delenv(env, raising=False)
    least = R.EXPERT_ROWS
    assert R.hot(ext, [least, least - 1, 0, 9 * least], True, False) == [0, 3] and R.hot(ext, None, True, False) == []
    assert R.hot(ext, [9999], False, False) == [] and R.hot(object(), [9999], True, True) == []
    monkeypatch.setenv(R.ENV_FROM, "40")
    assert R.hot(ext, [least, 40, 39], True, False) == [0, 1]
    monkeypatch.setenv(R.ENV, "0")
    assert R.hot(ext, [9999], True, False) == [] and R.ENV in SW.NAMES


@pytest.mark.parametrize("gated", (False, True))
@pytest.mark.parametrize("least", (1, 60, 5000))
def test_a_call_whose_experts_go_both_ways_has_every_lane_once(monkeypatch, gated, least):
    """The experts with many rows unpacked, the others through the grouped kernel, in one call."""
    ext, (x, sel, w) = Ext(gated), _window(600, seed=11)
    ext.exl3_moe = lambda *a: None
    seen = []

    def grouped(m, x_, sel_, rw, slots, *rest):
        out = rest[6]
        out.zero_()
        seen.append(set(sel_[sel_ >= 0].tolist()))
        for t, j in ((sel_ >= 0) & (rw != 0)).nonzero().tolist():
            out[t] += float(rw[t, j]) * ext.one(int(sel_[t, j]), x_[t].float())

    for name, v in dict(ext=lambda: ext, pointer_tables=lambda a: ext.tabs, kind_words=lambda n, m: (gated, 0, 0, 16.0), rows_per_launch=lambda k: 8, has_act_limit2=lambda m: False, _fused_buffers=lambda *a: {},
                        _scratch=lambda d, h, i, rows: {"out": torch.full((rows, h), 9.0)}, _grouped_wide=grouped, _capturing=lambda: False).items():
        monkeypatch.setattr(XG, name, v)
    monkeypatch.setattr(R, "_BUF", {})
    monkeypatch.setenv(R.ENV_FROM, str(least))
    monkeypatch.delenv(R.ENV, raising=False)
    arena = types.SimpleNamespace(hidden=H, inter=I, num_experts=S, k13=3.0, k2=3.0, codebook="mul1", w13=torch.zeros((S, 2 if gated else 1, 1, 1, 48)))
    n = _counts(sel, w)
    with R.rows_known(n):
        got = XG.masked_moe(x, arena, sel, w.float(), out_fp32=True)
    want = torch.zeros((600, H))
    for t, j in ((sel >= 0) & (w != 0)).nonzero().tolist():
        want[t] += float(w[t, j]) * ext.one(int(sel[t, j]), x[t].float())
    assert float((got - want).abs().max()) < 2e-2 * float(want.abs().max())
    many = {e for e in range(S) if n[e] >= least}
    assert sum(map(sum, ext.groups)) == sum(n[e] for e in many)
    assert seen == ([] if many == {e for e in range(S) if n[e]} else [{e for e in range(S) if n[e]} - many])


@pytest.mark.parametrize("places", [1, 37, 512, 32767, 32768, 40000])
def test_a_sort_by_the_short_keys_is_the_sort_by_the_long_ones(places):
    """The keys of a call's lanes fit 16 bits (512 experts of a layer); an arena of more places than that keeps the long ones. A stable sort gives the same order either way."""
    from flliper.srt.expfmt.kernel_impl import exl3_recon as R

    fe = torch.randint(0, places + 1, (20000,), generator=torch.Generator().manual_seed(places))
    fe[:3] = places                                                                   # (the bucket of lanes that are not this tier's)
    key = R.short_keys(fe, places)
    assert key.dtype == (torch.int16 if places < 32768 else torch.int64) and torch.equal(key.to(torch.int64), fe)
    assert torch.equal(key.argsort(stable=True), fe.argsort(stable=True))
