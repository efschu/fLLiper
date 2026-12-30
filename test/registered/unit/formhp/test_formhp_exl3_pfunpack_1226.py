# SPDX-License-Identifier: Apache-2.0
"""The whole-matrix path of a prompt's window (``FLLIPER_EXL3_PREFILL_UNPACK``): which experts take it and that no row is lost or counted twice.
CPU only: the card's launches are stood in for by the reference; the arithmetic itself is measured on the cards."""

from __future__ import annotations

import os

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.expfmt.descriptor import FormatStageRefused  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_cuda as XG  # noqa: E402

H, S, K = 8, 7, 3


class _Arena:
    hidden, inter, k13, k2 = H, 16, 2.5, 2.5
    w13 = torch.zeros((S, 2, 1, 1, 40))


@pytest.fixture()
def fake(monkeypatch):
    f = torch.randn(S, generator=torch.Generator().manual_seed(1))
    monkeypatch.setattr(XG, "_pf_buffers", lambda d, h, i, m: {"x": torch.empty(XG.PF_UNPACK_ROWS * H, dtype=torch.float16)})
    monkeypatch.setattr(XG, "_pf_expert", lambda m, a, e, x, b, mode, lim: x.float() * f[e])
    monkeypatch.setattr(XG, "PF_UNPACK_ROWS", 16)
    return f


def _whole(x, sel, w, f, only=None):
    out = torch.zeros((x.shape[0], H))
    for t in range(sel.shape[0]):
        for j in range(K):
            e = int(sel[t, j])
            if 0 <= e < S and (only is None or e in only):
                out[t] += w[t, j] * f[e] * x[t].float()
    return out


def test_hot_and_other_experts_together_are_every_lane_once(fake, monkeypatch):
    monkeypatch.setenv(XG.ENV_PF_UNPACK_MIN, "20")
    g = torch.Generator().manual_seed(2)
    p = torch.tensor([9.0, 1, 5, 0.2, 3, 1, 1, 4, 2])                              # ids 7 and 8 are another tier's
    sel = torch.multinomial(p.expand(90, 9), K, generator=g)
    sel = torch.where(sel < S, sel, torch.full_like(sel, -1))
    w, x = torch.rand((90, K), generator=g), torch.randn((90, H), generator=g).half()
    w[5, 1] = 0.0                                                                  # a zero weight is no lane
    n = torch.bincount(sel[(sel >= 0) & (w != 0)], minlength=S)
    hot = {e for e in range(S) if int(n[e]) >= 20}
    assert 0 < len(hot) < S and int(n.max()) > 32, "the case needs both kinds and an expert of several launches"
    rest, add = XG._pf_unpacked(None, x, _Arena, sel, w, S, "int8", 10.0)
    assert not any(bool((rest == e).any()) for e in hot)
    out = _whole(x, rest, w, fake)
    add(out)
    assert torch.allclose(out, _whole(x, sel, w, fake), atol=1e-4)
    monkeypatch.setenv(XG.ENV_PF_UNPACK_MIN, "1000")
    assert XG._pf_unpacked(None, x, _Arena, sel, w, S, "int8", 10.0) is None


def test_the_switch(monkeypatch):
    for v, want in (("", ""), ("0", ""), ("off", ""), ("int8", "int8"), ("FP16", "fp16")):
        monkeypatch.setenv(XG.ENV_PF_UNPACK, v)
        assert XG.pf_unpack_mode() == want
    monkeypatch.setenv(XG.ENV_PF_UNPACK, "int4")
    with pytest.raises(FormatStageRefused):
        XG.pf_unpack_mode()
    monkeypatch.delenv(XG.ENV_PF_UNPACK)
    assert XG.pf_unpack_mode() == "" and XG.pf_unpack_bytes(5120, 2304, "") == 0 < XG.pf_unpack_bytes(5120, 2304, "int8")
