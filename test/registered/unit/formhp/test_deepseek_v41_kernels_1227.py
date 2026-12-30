"""The fused hyper-connection kernel against its torch form (Triton's interpreter on a machine without a card)."""
import os
import types

import pytest
import torch

if not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models.deepseek_v41_kernels import hc_mix

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("rows", [1, 2, 16, 37])
@pytest.mark.parametrize("spread", [0.3, 6.0])
def test_hc_mix(rows, spread):
    g = torch.Generator().manual_seed(rows)
    m, s, b = (torch.randn(x, generator=g).to(DEV) * spread for x in ((rows, 24), (3,), (24,)))
    me = types.SimpleNamespace(cfg=types.SimpleNamespace(hc=4, hc_iters=20, hc_eps=1e-6))
    for got, want in zip(hc_mix(m, s, b, 4, 20, 1e-6), D.V41Text.balance(me, m, s, b)):
        assert torch.allclose(got, want, rtol=2e-5, atol=1e-6)


@pytest.mark.parametrize("rope_dim", [0, 64, 128])
@pytest.mark.parametrize("norm,quant,back,per", [(True, True, False, 1), (False, False, False, 4), (False, True, True, 4), (True, False, False, 1)])
def test_rows(rope_dim, norm, quant, back, per):
    from flliper.srt.models.deepseek_v41_kernels import rows

    g = torch.Generator().manual_seed(rope_dim + per)
    x = (torch.randn((8, 128), generator=g) * torch.logspace(-6, 3, 8)[:, None]).to(DEV)
    x[3, 32:64] = 0.0
    w = (1 + 0.2 * torch.randn(128, generator=g)).to(DEV)
    a = (torch.rand((8 // per, rope_dim // 2), generator=g) * 6).to(DEV)
    cs = (a.cos(), a.sin())
    want = D.rms(x, w, 1e-6) if norm else x.clone()
    if rope_dim:
        me = types.SimpleNamespace(dim=rope_dim)
        want = D.Rope.turn(me, want, tuple(t.repeat_interleave(per, 0) for t in cs), back=back)
    plain = want
    want = D.quant_e4m3(want) if quant else want
    got = rows(x, w if norm else None, 1e-6, cs if rope_dim else None, rope_dim, per, back, quant)
    if not quant:
        assert torch.allclose(got, want, rtol=1e-5, atol=1e-6 * float(want.abs().max()))
        return
    # a value on the border of two steps may fall either way after another last bit; nothing may be further off than the one step
    assert float((got != want).float().mean()) < 0.01
    assert bool(((got - want).abs() <= 0.13 * plain.abs() + 1e-6 * plain.abs().amax(-1, keepdim=True) + 2 ** -8 * plain.abs().amax(-1, keepdim=True)).all())


def test_rows_round_as_fp8_does():
    from flliper.srt.models.deepseek_v41_kernels import rows

    codes = torch.arange(0, 0x7F, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    codes = codes[codes <= 448]
    mid = (codes[1:] + codes[:-1]) / 2
    v = torch.cat([codes, mid, mid * (1 + 1e-6), mid * (1 - 1e-6), -codes, -mid])
    n = (len(v) + 30) // 31
    x = torch.full((n * 32,), 448.0)                                     # the first of every 32 holds the scale at 1
    x[[i for i in range(n * 32) if i % 32][: len(v)]] = v
    x = torch.cat([x, torch.full((-len(x) % 128,), 448.0)]).view(-1, 128).to(DEV)
    assert torch.equal(rows(x, quant=True), D.quant_e4m3(x))


def _r(*shape, seed=0):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(DEV)


@pytest.mark.parametrize("d", [96, 640])
def test_read_mix_write(d):
    from flliper.srt.models import deepseek_v41_kernels as K

    h, pre, w, x, post, comb, fn = _r(3, 4, d), _r(3, 4, seed=1), _r(d, seed=2), _r(3, d, seed=3), _r(3, 4, seed=4), _r(3, 4, 4, seed=5), _r(24, 4 * d, seed=6)
    want = D.rms((pre[..., None] * h).sum(1), w, 1e-6)
    a, b = K.read_rms(h, pre, w, 1e-6)
    assert torch.allclose(a, want, rtol=1e-4, atol=1e-5) and torch.allclose(b.float(), want, rtol=2e-3, atol=1e-4)
    flat = h.flatten(1)
    want = (flat @ fn.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6)
    assert torch.allclose(K.mix_in(flat, fn, 1e-6), want, rtol=1e-3, atol=1e-3)
    want = post[..., None] * x[:, None] + torch.einsum("tij,tid->tjd", comb, h)
    assert torch.allclose(K.write(x, h, post, comb), want, rtol=1e-4, atol=1e-5)


def test_route_and_gate():
    import torch.nn.functional as F

    from flliper.srt.models import deepseek_v41_kernels as K

    s, bias = _r(5, 384) * 4, _r(384, seed=1) * 0.1
    ids, w = K.route(s, bias, 6, 1.5)
    p = F.softplus(s).sqrt()
    want = (p + bias).topk(6, -1).indices
    ww = p.gather(1, want)
    assert torch.equal(ids, want) and torch.allclose(w, ww / (ww.sum(-1, keepdim=True) + 1e-20) * 1.5, rtol=1e-4)
    g, u = _r(3, 700) * 8, _r(3, 700, seed=2) * 8
    assert torch.allclose(K.gated(g, u, 10.0).float(), F.silu(g.clamp_max(10.0)) * u.clamp(-10, 10), rtol=2e-3, atol=1e-3)


@pytest.mark.parametrize("own,tail,first", [(0, 0, 3), (20, 0, 3), (20, 0, 400), (0, 5, 400), (0, 5, 2)])
def test_probs(own, tail, first):
    from flliper.srt.models import deepseek_v41_kernels as K

    ring, window, T, H = 21, 16, 3, 4
    a, sink = _r(T, H, ring + tail), _r(H, seed=1)
    pos = torch.arange(first, first + T, device=DEV) if not tail else torch.tensor([first], device=DEV)
    at = pos if not tail else pos.expand(T)
    age = (at[:, None] - torch.arange(ring, device=DEV)) % ring
    free = torch.cat([(age >= window) | (age > at[:, None]), torch.zeros((T, tail), dtype=torch.bool, device=DEV)], 1)
    parts = [torch.where(free[:, None], -torch.inf, a * 0.5)]
    b = pick = seen = None
    if own:
        b, pick, seen = _r(T, H, own, seed=2), torch.randint(0, 40, (T, own), generator=torch.Generator().manual_seed(3)).to(DEV), torch.tensor([0, 11, 40], device=DEV)
        parts.append(torch.where((pick >= seen[:, None])[:, None], -torch.inf, b * 0.5))
    want = torch.cat(parts + [sink[None, :, None].expand(T, H, 1)], -1).softmax(-1)[..., :-1]
    K.probs(a, b, pos, pick, seen, sink, 0.5, window, tail, one_pos=bool(tail))
    assert torch.allclose(torch.cat([a] + ([b] if own else []), -1), want, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("T,H,D_,n", [(1, 64, 512, 512), (3, 4, 32, 12), (2, 64, 512, 300), (6, 16, 128, 130)])
def test_match_and_gather(T, H, D_, n):
    from flliper.srt.models import deepseek_v41_kernels as K

    q, own, o = _r(T, H, D_), (_r(T, n, D_, seed=1) * 4).round() / 4, _r(T, H, D_, seed=2)
    want = q @ own.transpose(1, 2)
    assert (K.match(q, own) - want).norm() < 2e-3 * want.norm()
    p = (_r(T, H, n, seed=3) * 3).softmax(-1)
    want = o + p @ own
    got = K.gather(o.clone(), p, own)
    assert (got - want).norm() < 2e-3 * want.norm() and (got - want).abs().max() < 1e-2 * want.abs().max()


@pytest.mark.parametrize("T,D_", [(1, 5120), (3, 96), (6, 5120)])
def test_score(T, D_):
    from flliper.srt.models import deepseek_v41_kernels as K

    x, w = _r(T, D_), _r(20, D_, seed=1)
    assert torch.allclose(K.score(x, w), x @ w.T, rtol=1e-4, atol=2e-3)
    assert torch.allclose(K.score(x, w.half()), x @ w.half().float().T, rtol=1e-4, atol=2e-3)
