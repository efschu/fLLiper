"""An update into the four streams together with what the next sublayer reads of them (formhp_ds41_round.cuh, round_turn): the launch as it stands over the host simulation against the torch forms; whole rounds that use it
against rounds that write and then read, with a block whose Engram rows change the streams in between and one the drafter looks into; and that a start without it keeps the two."""
import logging
import os
import types

import pytest
import torch

if not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"

import test_deepseek_v41_step_1227 as small_model

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_kernels as K
from flliper.srt.models import deepseek_v41_prompt_attn as P
from flliper.srt.models import deepseek_v41_round_attn as R
from flliper.srt.models import deepseek_v41_round_turn as W
from flliper.srt.models.deepseek_v41_step import Fixed

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def turn():
    return W.WriteRead(P.load("sim").lib, "_sim")


@pytest.mark.parametrize("width", [5120, 64, 6144, 2052])
def test_the_launch_is_the_torch_forms(turn, width):
    """The model's width, fewer values than the block has threads, the widest it takes, one that is no whole number of warps. :func:`_wrong` is the test, under the type a start has set while it loads."""
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.inference_mode():
            assert W._wrong(turn, width, 1e-20, CPU, (2, 1)) == ""
            if width == 64:
                assert "streams for" in W._wrong(lambda y, h, post, comb, *a: turn(y, h, post, comb.transpose(1, 2), *a), width, 1e-20, CPU)
                assert "rows for" in W._wrong(lambda y, h, post, comb, pre, *a: turn(y, h, post, comb, pre.flip(1), *a), width, 1e-20, CPU)
                assert "rows in fp16 for" in W._wrong(lambda *a: (lambda to, x: (to, (x[0], x[1] * torch.nan)))(*turn(*a)), width, 1e-20, CPU)
    finally:
        torch.set_default_dtype(old)


def test_what_it_does_not_take(turn):
    z = torch.zeros
    good = [z(2, 64), z(2, 4, 64), z(2, 4), z(2, 4, 4), z(2, 4), torch.ones(64), 1e-6]
    turn(*good)
    for i, bad in ((0, z(2, 64).half()), (0, z(1, 64)), (1, z(2, 3, 64)), (5, torch.ones(32))):
        with pytest.raises(ValueError):
            turn(*good[:i], bad, *good[i + 1:])
    with pytest.raises(RuntimeError, match="does not take"):
        turn(z(1, 6148), z(1, 4, 6148), z(1, 4), z(1, 4, 4), z(1, 4), torch.ones(6148), 1e-6)


@pytest.mark.parametrize("width", [5120, 64, 6144, 2052])
def test_an_update_in_its_parts(turn, width):
    """bf16 and fp32, one part and two, with something taken out for some of the tokens, for all, for none."""
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.inference_mode():
            assert W._wrong_whole(turn, width, 1e-20, CPU) == ""
    finally:
        torch.set_default_dtype(old)


@pytest.mark.parametrize("spoil, says", [(lambda o: setattr(o, "more", None), "streams"), (lambda o: setattr(o, "terms", None), "streams"), (lambda o: setattr(o, "y", o.y * 1.01), "streams")])
def test_the_check_misses_no_part(turn, spoil, says):
    class Other:
        def __call__(self, *a):
            return turn(*a)

        def whole(self, y, *a, **kw):
            spoil(y)
            return turn.whole(y, *a, **kw)

    assert says in W._wrong_whole(Other(), 64, 1e-20, CPU)


def test_a_direction_nobody_asked_to_take_out_changes_no_bit(turn):
    z, g = torch.zeros, torch.Generator().manual_seed(5)
    y, more, h = (torch.randn(s, generator=g) for s in ((3, 64), (3, 64), (3, 4, 64)))
    rest = (h, torch.ones(3, 4), torch.ones(3, 4, 4), torch.ones(3, 4), torch.ones(64), 1e-6)
    plain, zero = W.Owed(y.to(torch.bfloat16), more), W.Owed(y.to(torch.bfloat16), more)
    zero.terms = (torch.full((64,), 0.125), z(2), 1.0, 2)
    (a, (b, c)), (d, (e, f, xb)) = turn.whole(plain, *rest), turn.whole(zero, *rest, bf16=True)
    assert torch.equal(a, d) and torch.equal(b, e) and torch.equal(c, f) and torch.equal(xb, e.to(torch.bfloat16))


def test_which_parts_it_does_not_take(turn):
    z = torch.zeros
    rest = (z(3, 4, 64), z(3, 4), z(3, 4, 4), z(3, 4), torch.ones(64), 1e-6)
    turn.whole(W.Owed(z(3, 64)), *rest)
    short = W.Owed(z(3, 64))
    short.terms = (torch.ones(64), z(1), 1.0, 2)                # (three tokens, two a strength, one strength)
    for bad in (W.Owed(z(3, 64).half()), W.Owed(z(2, 64)), W.Owed(z(3, 64), z(3, 64).half()), W.Owed(z(3, 64), z(3, 32)), short):
        with pytest.raises(ValueError):
            turn.whole(bad, *rest)


def test_a_round_whose_updates_travel_in_parts(few, monkeypatch):
    """The same rounds as with the update put together first; what is asked of the experts is there in bf16, and block 3, whose streams change behind it, gets its update whole."""
    m, emb = small_model.model(engram_layers=(4,))
    d = torch.nn.functional.normalize(torch.randn(m.cfg.hidden, generator=torch.Generator().manual_seed(3)), dim=0)
    asked, fixed, sent = [], [], []

    class Turn:
        closes = True

        def __call__(self, *a):
            raise AssertionError("an update that was put together")

        def whole(self, y, *a, bf16=False):
            asked.append((y.more is not None, y.terms is not None, bf16))
            to, x = played(y.paid(), *a)
            return to, (*x, x[0].to(torch.bfloat16)) if bf16 else x

    rt = types.SimpleNamespace(layers={(l, s): 0 for l in range(m.cfg.layers) for s in ("mixer", "ffn")}, terms=lambda rows, l, fb, site: (d, torch.tensor([0.5]), 1.0, 1 << 30),
                               apply=lambda y, l, fb, site: y - 0.5 * (y @ d)[:, None] * d)
    monkeypatch.setattr(D._projection, "runtime", lambda: rt)
    real = m.mixture
    m.mixture = lambda l, *a, **kw: sent.append(kw.get("xb")) or real(l, *a, **kw)
    for t in (None, Turn()):
        fx = Fixed(m, 256, wide=6)
        fx.turn, fx.engram = t, torch.zeros((6, 1, 1, 1))
        fx.joined = lambda q, cs, ring, at, *rest: torch.tanh(q + ring[at % len(ring)][:, None]).reshape(len(q), m.cfg.groups, -1).transpose(0, 1).contiguous()
        fixed.append(fx)
    m.engram = types.SimpleNamespace(mix=lambda t, l, h, rows: h * 1.5)
    for start, T in ((0, 1), (1, 3), (4, 6)):
        x, pos = emb[torch.arange(start, start + T) % len(emb)], torch.arange(start, start + T)
        a, sent[:] = fixed[0].step(x, pos, 256), []
        b = fixed[1].step(x, pos, 256)
        assert float((a - b).norm() / a.norm()) < 1e-5 and len(sent) == m.cfg.layers and all(v is not None and v.dtype == torch.bfloat16 and v.shape == (T, m.cfg.hidden) for v in sent)
    assert asked == [k for l in range(m.cfg.layers) for k in ((False, True, True), (True, True, False)) if (l, k[0]) != (3, True)] * 3


def played(y, h, post, comb, pre, weight, eps):
    to = post[..., None] * y[:, None] + torch.einsum("tij,tid->tjd", comb, h)
    return to, (D.rms((pre[..., None] * to).sum(1), weight, eps),) * 2


@pytest.fixture
def few(monkeypatch):
    """A round's kernels in their torch forms."""
    monkeypatch.setattr(D, "small", lambda t: int(t.shape[0]) <= 16)
    monkeypatch.setattr(K, "on", lambda t: False)
    monkeypatch.setattr(K, "mix_in", lambda h, fn, eps, out=None: (h @ fn.T) * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps))
    monkeypatch.setattr(K, "hc_mix", lambda m, scale, base, n, iters, eps, out=None: D.V41Text.balance(types.SimpleNamespace(cfg=types.SimpleNamespace(hc=n, hc_iters=iters, hc_eps=eps)), m, scale, base))
    monkeypatch.setattr(K, "write", lambda x, h, post, comb: post[..., None] * x[:, None] + torch.einsum("tij,tid->tjd", comb, h))
    monkeypatch.setattr(K, "read_rms", lambda h, pre, w, eps, fp32=True: (D.rms((pre[..., None] * h).sum(1), w, eps),) * 2)
    monkeypatch.setattr(K, "rms16", lambda x, w, eps: D.rms(x, w, eps))
    monkeypatch.setattr(K, "score", lambda x, w: x @ w.T)
    monkeypatch.setattr(K, "gated", lambda g, u, limit: torch.nn.functional.silu(g.clamp_max(limit)) * u.clamp(-limit, limit))

    def route(s, bias, k, scale):
        s = torch.nn.functional.softplus(s).sqrt()
        ids = (s + bias).topk(k, -1).indices
        w = s.gather(1, ids)
        return ids, w / (w.sum(-1, keepdim=True) + 1e-20) * scale

    monkeypatch.setattr(K, "route", route)


@pytest.mark.parametrize("engram", [(), (3,), (0, 5)])
def test_rounds_that_write_and_read_at_once_are_the_rounds_that_do_not(few, engram):
    m, emb = small_model.model(engram_layers=engram)
    c, asked, fixed = m.cfg, [], []

    def turn(*a):
        asked.append(len(a[0]))
        return played(*a)

    for t in (None, turn):
        fx = Fixed(m, 256, wide=6)
        fx.turn, fx.taps = t, (2, 3)
        fx.joined = lambda q, cs, ring, at, *rest: torch.tanh(q + ring[at % len(ring)][:, None]).reshape(len(q), c.groups, -1).transpose(0, 1).contiguous()      # (any attention will do)
        fx.engram = torch.full((6, max(len(engram), 1), 1, 1), 0.25) if engram else None
        fixed.append(fx)
    m.engram = types.SimpleNamespace(mix=lambda t, l, h, rows: h * 1.5 + rows.reshape(len(h), 1, 1) + l)
    want_calls = 0
    for start, T in ((0, 1), (1, 3), (4, 6), (10, 2)):
        x, pos = emb[torch.arange(start, start + T) % len(emb)], torch.arange(start, start + T)
        a, b = (fx.step(x, pos, 256) for fx in fixed)
        assert float((a - b).norm() / a.norm()) < 1e-5 and float((fixed[0].tapped - fixed[1].tapped).norm() / fixed[0].tapped.norm()) < 1e-5
        assert all(torch.equal(u, v) or float((u - v).norm() / u.norm()) < 1e-3 for u, v in zip(fixed[0].window, fixed[1].window))
        want_calls += 2 * c.layers - sum(l > 0 for l in engram)
    assert len(asked) == want_calls


def test_rows_that_are_no_rounds_never_go_this_way(monkeypatch):
    monkeypatch.setattr(K, "on", lambda t: False)               # (``deepseek_v41.small``: no card, no round's few rows)
    m, emb = small_model.model()
    fx = Fixed(m, 256, wide=6)

    def turn(*a):
        raise AssertionError("asked for rows of a prompt")

    fx.turn = turn
    assert fx.step(emb[torch.arange(3)], torch.arange(3), 256).shape == (3, m.cfg.hidden)


def test_who_gets_it(monkeypatch, caplog):
    c = dict(heads=P.HEADS, head_dim=P.DIM, rope_dim=P.TURN, groups=8, hc=4, hidden=5120, eps=1e-20)
    text = lambda kind="cuda", **kw: types.SimpleNamespace(device=types.SimpleNamespace(type=kind), cfg=types.SimpleNamespace(**{**c, **kw}))  # noqa: E731
    lib = P.load("sim").lib
    monkeypatch.setattr(R, "library", lambda d: (types.SimpleNamespace(**{n: getattr(lib, n + "_sim") for n in ("formhp_ds41_turn_run", "formhp_ds41_turn_abi", "formhp_ds41_close_run", "formhp_ds41_close_abi")}), ""))
    monkeypatch.setattr(W, "_wrong", lambda *a: "")
    for why, closes in (("", True), ("its streams are off", False)):
        monkeypatch.setattr(W, "_wrong_whole", lambda *a: why)
        assert W.of(text("cpu")) is None and W.of(text()).closes is closes
    monkeypatch.setattr(W, "_wrong_whole", lambda *a: "")
    monkeypatch.setenv(W.ENV_WHOLE, "0")
    assert isinstance(W.of(text()), W.WriteRead) and not W.of(text()).closes
    monkeypatch.delenv(W.ENV_WHOLE)
    monkeypatch.setenv(W.ENV, "0")
    assert W.of(text()) is None
    monkeypatch.delenv(W.ENV)
    with caplog.at_level(logging.ERROR):
        assert W.of(text(hidden=8192)) is None and "the model has 4 of 8192" in caplog.text
        monkeypatch.setattr(W, "_wrong", lambda *a: "its streams are others")
        assert W.of(text()) is None and "DS41-WRITE-READ NOT IN USE: its streams are others" in caplog.text


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
def test_card():
    dev = torch.device("cuda")
    assert W.of(types.SimpleNamespace(device=dev, cfg=types.SimpleNamespace(heads=P.HEADS, head_dim=P.DIM, rope_dim=P.TURN, groups=8, hc=4, hidden=5120, eps=1e-20))) is not None
