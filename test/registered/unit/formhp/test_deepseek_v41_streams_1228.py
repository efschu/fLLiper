"""DeepSeek-V4.1's hyper-connections over a prompt's streams in fp16 (models/deepseek_v41_streams.py): the kernels as they stand over the host simulation of ``deepseek_v41_prompt_attn``, against the torch form in fp32."""
import types

import pytest
import torch

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_prompt_attn as P
from flliper.srt.models import deepseek_v41_streams as S

W = 1280
C = types.SimpleNamespace(hc=4, eps=1e-6, hc_eps=1e-6, hc_iters=20)


@pytest.fixture(scope="module")
def sim():
    return S.Streams(P.load("sim").lib)


def made(T, seed=0, width=W):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(s, generator=g)  # noqa: E731
    h = r(T, 4, width) * torch.tensor([1.0, 0.02, 700.0, 3e-5])[None, :, None]
    s = torch.ldexp(torch.ones(T, 4), torch.frexp(h.abs().amax(-1)).exponent - 15)
    return types.SimpleNamespace(h=(h / s[..., None]).half(), scale=s, pre=r(T, 4).abs(), fn=r(24, 4 * width) * 0.02, hc=torch.tensor([0.7, 1.3, 0.9]), base=r(24), weight=r(width).abs() + 0.2, y=r(T, width) * 3)


def full(m):
    return m.h.float() * m.scale[..., None]


def off(got, want):
    return float((got.float() - want).norm() / want.norm())


@pytest.mark.parametrize("T", [1, 3, 64, 70])
def test_what_a_sublayer_reads_and_its_weights(sim, T):
    m = made(T, T)
    text = D.V41Text.__new__(D.V41Text)
    text.cfg = C
    h = full(m)
    y = h.flatten(1)
    want = text.balance((y @ m.fn.T) * torch.rsqrt(y.square().mean(-1, keepdim=True) + C.eps), m.hc, m.base)
    was = m.h.clone(), m.scale.clone(), m.pre.clone()
    x, *got = sim.read(m.h, m.scale, m.pre, m.fn, m.hc, m.base, m.weight, C)
    assert x.dtype == torch.float16 and off(x, D.rms((m.pre[..., None] * h).sum(1), m.weight, C.eps)) < 6e-4
    assert all(off(a, b) < 2e-5 for a, b in zip(got, want)) and all(torch.equal(a, b) for a, b in zip(was, (m.h, m.scale, m.pre)))
    per_row = (x.float() - D.rms((m.pre[..., None] * h).sum(1), m.weight, C.eps)).norm(dim=1) / x.float().norm(dim=1)
    assert float(per_row.max()) < 1e-3


@pytest.mark.parametrize("half", [True, False])
def test_the_streams_behind_it(sim, half):
    """Every stream of a row has a scale of its own: a small one beside a large one keeps its eleven bits. The scales are ``deepseek_v41_stage.narrow``'s."""
    T = 5
    m = made(T, 9)
    post, comb, y = torch.rand(T, 4), torch.eye(4).expand(T, 4, 4) * 0.9 + 1e-9, m.y.half() if half else m.y
    post[1], post[2, 3] = 0.0, 0.0
    want = post[..., None] * y.float()[:, None] + torch.einsum("tij,tid->tjd", comb, full(m))
    h, scale = m.h.clone(), m.scale.clone()
    sim.write(h, scale, y, post, comb)
    each = (h.float() * scale[..., None] - want).norm(dim=-1) / want.norm(dim=-1)
    assert float(each.max()) < 4e-4, each
    most = h.float().abs().amax(-1)
    assert bool(((most >= 2 ** 14 * 0.999) & (most <= 2 ** 15)).all())
    lo, hi = torch.aminmax(want, dim=-1)
    assert torch.equal(scale, torch.ldexp(D._pow2_up(torch.maximum(hi, -lo).clamp_(1e-30)), torch.tensor(-15)))


def test_rows_of_nothing_and_a_power_of_two(sim):
    h, scale = torch.zeros((2, 4, W), dtype=torch.float16), torch.ones(2, 4)
    y = torch.zeros(2, W)
    y[1, 7] = -4.0
    sim.write(h, scale, y, torch.ones(2, 4), torch.zeros(2, 4, 4))
    assert not bool(h[0].any()) and bool((scale[0] > 0).all()) and bool(h.isfinite().all())
    assert torch.equal(h[1, :, 7].float() * scale[1], torch.full((4,), -4.0)) and float(h[1, 0, 7]) == -(2.0 ** 15)


def test_what_it_does_not_take(sim):
    m = made(2)
    for bad in (dict(h=m.h.float()), dict(h=m.h[:, :3]), dict(h=m.h[..., :640], fn=m.fn[:, :2560]), dict(scale=m.scale.half()), dict(fn=m.fn[:8])):
        a = {**vars(m), **bad}
        with pytest.raises((ValueError, RuntimeError)):
            sim.read(a["h"], a["scale"], a["pre"], a["fn"], a["hc"], a["base"], a["weight"], C)
    with pytest.raises(ValueError, match="one piece"):
        sim.write(m.h, m.scale, torch.zeros((W, 2)).T, torch.ones(2, 4), torch.zeros(2, 4, 4))


def test_a_card_that_answers_wrong_goes_on_as_before(sim, monkeypatch, caplog):
    """The first use on a card probes it; one that is wrong, or has no library, has no such launches. Switched off nothing is asked."""
    far = sim.probe(torch.device("cpu"))
    assert max(far) < 1e-3
    asked, at = [], torch.device("cuda", 0)
    monkeypatch.setattr(P, "kind_of", lambda d: "cuda"), monkeypatch.setattr(P, "prepare", lambda d, wait=False: asked.append(wait)), monkeypatch.setattr(P, "_LIB", {}), monkeypatch.setattr(S, "_CARDS", {})
    assert S.of(at) is None and S.of(at, wait=True) is None and asked == [False, True] and S._CARDS == {}
    lib = types.SimpleNamespace(lib=types.SimpleNamespace(formhp_ds41_streams_read=types.SimpleNamespace(), formhp_ds41_streams_write=types.SimpleNamespace()))
    monkeypatch.setitem(P._LIB, "cuda", lib)
    nan = float("nan")
    for answer, got in (((1e-4, 1e-4, 1e-4), True), ((1e-4, 1e-4, 0.1), False), ((nan, 0.0, 0.0), False), ((0.0, nan, 0.0), False), ((0.0, 0.0, nan), False), (RuntimeError("no"), False)):
        def probe(self, device, answer=answer):
            if isinstance(answer, Exception):
                raise answer
            return answer
        monkeypatch.setattr(S.Streams, "probe", probe), monkeypatch.setattr(S, "_CARDS", {})
        assert (S.of(at) is not None) is got and (S.of(at) is not None) is got
    assert sum("as before" in r.getMessage() for r in caplog.records) == 5
    monkeypatch.setenv(S.ENV, "0")
    asked.clear()
    assert S.of(at) is None and S.of(torch.device("cpu"), wait=True) is None and not asked
    assert S.of(at, wait=True) is None and asked == [True]                      # (the attention's kernel is in the same library: who waits, waits for it)


@pytest.mark.parametrize("default", ["bfloat16", "another device"])
def test_the_probe_while_a_model_is_being_loaded(sim, default):
    """torch's default type is the model's own then, bfloat16."""
    torch.set_default_dtype(torch.bfloat16) if default == "bfloat16" else torch.set_default_device("meta")
    try:
        with torch.inference_mode(default == "bfloat16"):
            far = sim.probe(torch.device("cpu"))
    finally:
        torch.set_default_dtype(torch.float32), torch.set_default_device(None)
    assert max(far) < 1e-3


@pytest.mark.parametrize("which", range(6))
def test_no_number_in_any_answer_is_a_wrong_answer(sim, monkeypatch, which):
    """One value that is none, in what is read, its three kinds of weights, the streams behind it or their powers of two."""
    read, write = sim.read, sim.write

    def spoiled_read(*a):
        out = read(*a)
        if which < 4:
            out[which].flatten()[-1:].fill_(torch.nan)
        return out

    def spoiled_write(h, scale, *a):
        write(h, scale, *a)
        if which >= 4:
            (h, scale)[which - 4].flatten()[-1:].fill_(torch.nan)

    monkeypatch.setattr(sim, "read", spoiled_read), monkeypatch.setattr(sim, "write", spoiled_write)
    assert max(sim.probe(torch.device("cpu"))) == float("inf")


@pytest.mark.parametrize("source", [False, True])
def test_a_stage_s_sublayer_goes_through_it(sim, monkeypatch, source):
    """``deepseek_v41_stage.Part``: the same input for the sublayer and the same streams behind it as through fp32, rows that arrive are waited for, nothing is widened; streams in fp32 and a card without the launches go on as before."""
    import contextlib

    from flliper.srt.models import deepseek_v41_stage as G

    m, name = made(12, 3), "layers.5."
    c = types.SimpleNamespace(**vars(C), kv_sources=(5,) if source else (2,), index_sources=(2,))
    text = D.V41Text.__new__(D.V41Text)
    text.cfg = c
    text.get = {name + "hc_attn_fn": m.fn, name + "hc_attn_scale": m.hc, name + "hc_attn_base": m.base, name + "attn_norm.weight": m.weight}.__getitem__
    text.hyper = lambda h: None
    asked = []

    def part(scale=True):
        p = G.Part.__new__(G.Part)
        p.text, p.supply = text, types.SimpleNamespace(clock=types.SimpleNamespace(part=lambda n: contextlib.nullcontext()))
        p.h, p.scale, p.pre = (m.h.clone(), m.scale.clone(), m.pre.clone()) if scale else (full(m), None, m.pre.clone())
        p.comes, p.here = [(8, None), (12, None)], 0
        return p

    def run(p):
        x, write = p._read(5, "attn", 4, 12)
        assert p.here == 12 and not p.comes
        write(m.y[4:12])
        return x, p.h.float() * p.scale[..., None] if p.scale is not None else p.h, p.pre

    monkeypatch.setattr(G, "streams", lambda device: None)
    want = run(part())
    monkeypatch.setattr(G, "streams", lambda device: asked.append(device) or sim), monkeypatch.setattr(G, "widened", None)
    got = run(part())
    assert asked and got[0].dtype == (torch.float32 if source else torch.float16) and off(got[0], want[0]) < 6e-4 and off(got[1], want[1]) < 6e-4 and off(got[2], want[2]) < 1e-5
    assert torch.equal(got[1][:4], full(m)[:4]) and torch.equal(got[2][:4], m.pre[:4])
    asked.clear()
    assert off(run(part(scale=False))[1], want[1]) < 6e-4 and not asked
