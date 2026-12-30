# SPDX-License-Identifier: Apache-2.0
"""422b-1227: a prompt's window runs ExLlamaV3's grouped expert kernel once a row tile (16 / 32 / 64), every launch over the experts whose row count is in its range.
CPU only: the kernel is stood in for by what its contract says (experts outside [count_lo, count_hi] or above the buffers' rows are skipped); its arithmetic is measured on the cards."""

from __future__ import annotations

import os
import types

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_pf2b_switches as SW  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_cuda as XG  # noqa: E402

H, I, S, K = 8, 16, 9, 3
CPU = torch.device("cpu")


class Kernel:
    """``exl3_moe`` by its contract: expert ``e`` (its address in the up-trellis table) turns a row into ``f[e] * row``."""

    def __init__(self, f):
        self.f, self.calls = f, []

    def exl3_moe(self, x, out, count, tok, w, sg, su, ig, iu, act, kg, ku, kd, gt, gs, gv, ut, *rest):
        lo, hi, tile = rest[-3:]
        num_active = rest[-6]
        assert num_active == -1 and rest[-5] is None and rest[-4] is None and tile <= int(sg.shape[1])
        self.calls.append((lo, hi, tile))
        start = torch.cumsum(count, 0) - count
        for e in range(int(count.shape[0]) - 1):
            n = int(count[e])
            if not lo <= n <= hi or n > int(sg.shape[1]):
                continue
            a = slice(int(start[e]), int(start[e]) + n)
            out.index_add_(0, tok[a], x[tok[a]].float() * (self.f[int(ut[e])] * w[a].float())[:, None])


@pytest.fixture()
def rig(monkeypatch):
    monkeypatch.setattr(XG, "FUSED_ROWS", 256)
    buf = {k: torch.zeros((2, 256, H if k in ("sg", "su") else I)) for k in ("sg", "su", "ig", "iu")}
    monkeypatch.setattr(XG, "_fused_buffers", lambda *a: buf)
    monkeypatch.delenv(XG.ENV_TILES, raising=False)
    g = torch.Generator().manual_seed(7)
    f = torch.randn(S, generator=g).double()
    return types.SimpleNamespace(m=Kernel(f), f=f, tabs=[torch.arange(S) for _ in range(9)], g=g)


def _call(rig, x, sel, w, mul1=True):
    out = torch.full((x.shape[0], H), 7.0)
    XG._grouped_wide(rig.m, x, sel, w, S, I, rig.tabs, 3.0, 3.0, not mul1, mul1, out)
    return out


def _whole(rig, x, sel, w):
    out = torch.zeros((x.shape[0], H), dtype=torch.float64)
    for j in range(sel.shape[1]):
        here = (sel[:, j] >= 0) & (sel[:, j] < S)
        out[here] += (rig.f[sel[here, j]] * w[here, j].double())[:, None] * x[here].double()
    return out


@pytest.mark.parametrize("rows", (257, 700, 2048))
def test_every_lane_is_computed_once_whatever_an_expert_s_row_count(rig, rows, monkeypatch):
    p = torch.tensor([60.0, 9, 3, 1, 0.5, 0.12, 0.05, 0.02, 0.008, 40, 40])          # ids 9 and 10 are another tier's
    sel = torch.multinomial(p.expand(rows, 11), K, generator=rig.g)
    sel = torch.where(sel < S, sel, torch.full_like(sel, -1))
    w, x = torch.rand((rows, K), generator=rig.g), torch.randn((rows, H), generator=rig.g)
    w[3, 0] = 0.0
    want = _whole(rig, x, sel, w)
    got = _call(rig, x, sel, w)
    assert rig.m.calls == list(XG.ROW_TILES)
    assert torch.allclose(got.double(), want, atol=1e-3)
    monkeypatch.setenv(XG.ENV_TILES, "0")
    rig.m.calls.clear()
    assert torch.allclose(_call(rig, x, sel, w).double(), want, atol=1e-3) and rig.m.calls == [(1, 256, 16)]


def test_the_ranges_leave_no_count_out_and_take_none_twice():
    for n in range(1, XG.FUSED_ROWS + 1):
        assert sum(lo <= n <= hi for lo, hi, _t in XG.ROW_TILES) == 1
    assert all(t <= XG.FUSED_ROWS for _lo, _hi, t in XG.ROW_TILES)


def test_only_where_the_wide_tiles_exist(monkeypatch):
    monkeypatch.delenv(XG.ENV_TILES, raising=False)
    assert XG.row_tiles(CPU, True) == XG.ROW_TILES and XG.row_tiles(CPU, False) == XG.ONE_TILE
    for major, want in ((7, XG.ONE_TILE), (8, XG.ROW_TILES), (12, XG.ROW_TILES)):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d, m=major: types.SimpleNamespace(major=m))
        assert XG.row_tiles(torch.device("cuda", 0), True) == want
    monkeypatch.setenv(XG.ENV_TILES, "0")
    assert XG.row_tiles(torch.device("cuda", 0), True) == XG.ONE_TILE
    assert XG.ENV_TILES in SW.NAMES
