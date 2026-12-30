"""_short_conv extend: building conv_input in place equals the former padded_seq + cat (formb24c/25/26 host OOM)."""
import torch
import torch.nn.functional as F


def _old(state, x, req, off, B, W, C, w, dil):
    padded = x.new_zeros((B, W, C))
    padded[req, off] = x
    ci = torch.cat([state, padded.transpose(1, 2)], dim=-1)
    co = F.conv1d(ci, w, bias=None, dilation=dil, groups=C).transpose(1, 2)
    return ci, F.silu(co[req, off])


def _new(state, x, req, off, B, W, C, w, dil):
    S = state.shape[-1]
    ci = x.new_zeros((B, C, S + W))
    ci[:, :, :S] = state
    ci[req, :, S + off] = x
    co = F.conv1d(ci, w, bias=None, dilation=dil, groups=C).transpose(1, 2)
    out = co[req, off]
    del co
    return ci, F.silu(out, inplace=True)


def test_inplace_build_equals_padded_cat():
    torch.manual_seed(0)
    C, dil, k = 24, 3, 4
    lens = [5, 1, 9]
    B, W = len(lens), max(lens)
    S = dil * (k - 1)
    req = torch.cat([torch.full((n,), i) for i, n in enumerate(lens)])
    off = torch.cat([torch.arange(n) for n in lens])
    x = torch.randn(int(sum(lens)), C)
    state = torch.randn(B, C, S)
    w = torch.randn(C, 1, k)
    ci0, y0 = _old(state, x, req, off, B, W, C, w, dil)
    ci1, y1 = _new(state, x, req, off, B, W, C, w, dil)
    assert torch.equal(ci0, ci1) and torch.equal(y0, y1)
