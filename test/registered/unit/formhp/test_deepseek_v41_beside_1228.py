"""A round's hyper-connection coefficients on a side stream (models/deepseek_v41_beside): the numbers of a block are the ones it had, what the two streams share is ordered and stays in its place, and whatever goes wrong
leaves the round on the main stream."""
import contextlib
import logging
import types
import weakref

import pytest
import torch

from flliper.srt import formhp_window_fork as WF
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_beside as B
from flliper.srt.models import deepseek_v41_kernels as K
from flliper.srt.models import deepseek_v41_step as S

H, HC, T = 32, 4, 3
CFG = types.SimpleNamespace(hc=HC, hc_iters=5, eps=1e-6, hc_eps=1e-6)


class Stream:
    """Stands for a card's stream: what is launched, and who waits for whom, goes into one list."""

    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(f"{self.name} waits for {other.name}")


class Text(D.V41Text):
    def __init__(self, half=False, device="cpu"):
        g = torch.Generator().manual_seed(5)
        self.cfg, self.device = CFG, torch.device(device)
        self.plain = {}
        for name in ("layers.0.hc_attn", "layers.0.hc_ffn"):
            self.plain.update({f"{name}_fn": torch.randn((24, HC * H), generator=g) * 0.1, f"{name}_scale": torch.randn(3, generator=g), f"{name}_base": torch.randn(24, generator=g)})
        for site in ("attn", "ffn"):
            self.plain[f"layers.0.{site}_norm.weight"] = 1 + 0.1 * torch.randn(H, generator=g)
        self.plain = {k: (v.half() if half else v).to(device) for k, v in self.plain.items()}

    def get(self, name):
        return self.plain[name].float()


@pytest.fixture
def card(monkeypatch):
    """The launches in their torch forms, the streams as names."""
    log = []
    main, side = Stream("main", log), Stream("side", log)
    now = [main]

    @contextlib.contextmanager
    def on(s):
        now.append(s)
        try:
            yield
        finally:
            now.pop()

    def said(what, f):
        def run(*a, **kw):
            log.append(f"{now[-1].name}: {what}")
            return f(*a, **kw)
        return run

    def mix_in(h, fn, eps, out=None):
        got = (h @ fn.T) * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
        return got if out is None else out.copy_(got)

    def hc_mix(m, scale, base, n, iters, eps, out=None):
        got = D.V41Text.balance(types.SimpleNamespace(cfg=types.SimpleNamespace(hc=n, hc_iters=iters, hc_eps=eps)), m, scale, base)
        return got if out is None else tuple(o.copy_(v) for o, v in zip(out, got))

    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: now[-1])
    monkeypatch.setattr(torch.cuda, "stream", on)
    monkeypatch.setattr(K, "mix_in", said("mix_in", mix_in))
    monkeypatch.setattr(K, "hc_mix", said("hc_mix", hc_mix))
    monkeypatch.setattr(K, "write", said("write", lambda x, h, post, comb: post[..., None] * x[:, None] + torch.einsum("tij,tid->tjd", comb, h)))
    monkeypatch.setattr(K, "read_rms", said("read", lambda h, pre, w, eps, fp32=True: (D.rms((pre[..., None] * h).sum(1), w, eps),) * 2))
    monkeypatch.setattr(D, "small", lambda x: int(x.shape[0]) <= 16)
    monkeypatch.setattr(K, "on", lambda x: True)
    return types.SimpleNamespace(log=log, main=main, side=side, now=now)


def run(t, beside, card=None, watch=None):
    g = torch.Generator().manual_seed(9)
    h, pre = torch.randn((T, HC, H), generator=g), torch.rand((T, HC), generator=g)

    def sublayer(what):
        def f(x, x16):
            if card is not None:
                card.log.append(f"{card.now[-1].name}: {what}")
            if watch is not None:
                watch()
            return x * 2 + 1
        return f

    h, pre, x = S.block(t, "layers.0.", h, pre, sublayer("attention"), sublayer("ffn"), beside)
    assert x is None
    return h, pre


def test_the_numbers_are_those_of_the_block_in_a_row(card):
    t = Text()
    for a, b in zip(run(t, None), run(t, B.Beside(card.side))):
        assert torch.equal(a, b)


def test_the_streams_meet_where_the_update_is_written(card):
    run(Text(), B.Beside(card.side), card)
    one = ["main: read", "side waits for main", "side: mix_in", "side: hc_mix", "main: {}", "main waits for side", "main: write"]
    assert card.log == [s.format("attention") for s in one] + [s.format("ffn") for s in one]


def test_what_the_side_stream_reads_and_writes_keeps_its_place(card, monkeypatch):
    """The checkpoint's weights in fp16: the copy a launch reads is nobody else's. Let go before the streams have met, the main stream's next launch would get its place."""
    seen, alive = [], []
    for name in ("mix_in", "hc_mix"):
        real = getattr(K, name)

        def spy(*a, real=real, **kw):
            out = kw["out"]
            seen.extend(weakref.ref(v._base if v._is_view() else v) for v in (*(x for x in a if torch.is_tensor(x) and not x._is_view()), *(out if isinstance(out, tuple) else (out,))))
            return real(*a, **kw)

        monkeypatch.setattr(K, name, spy)
    run(Text(half=True), B.Beside(card.side), card, watch=lambda: alive.append([r() is not None for r in seen]))
    assert len(alive) == 2 and len(alive[0]) == 7               # (the rows, what stands between the launches, scale and base, the three answers)
    assert all(alive[0]) and all(alive[1][len(alive[0]):])


def test_a_launch_on_the_wrong_stream_is_done_again_in_its_order(card, monkeypatch, caplog):
    nodes = iter([(1,), (2,)])
    monkeypatch.setattr(WF, "tail", lambda s: next(nodes))
    b, t = B.Beside(card.side), Text()
    with caplog.at_level(logging.ERROR):
        got = run(t, b, card)
    assert b.off and "went to the main stream" in caplog.text
    at = card.log.index("side: hc_mix")
    assert card.log[at + 1: at + 5] == ["main waits for side", "main: mix_in", "main: hc_mix", "main: attention"]
    assert not any(s.startswith("side") for s in card.log[at + 1:])
    for a, c in zip(got, run(t, None)):
        assert torch.equal(a, c)


def test_the_check_wants_the_same_numbers(card, monkeypatch):
    t = Text()
    assert B._wrong(B.Beside(card.side), t, "layers.0.hc_attn", torch.device("cpu")) == ""
    real = K.hc_mix
    for spoil in (lambda v: v * 1.001, lambda v: v * torch.nan):
        monkeypatch.setattr(K, "hc_mix", lambda *a, out=None, **kw: real(*a, **kw) if out is None else tuple(o.copy_(spoil(v)) for o, v in zip(out, real(*a, **kw))))
        assert "off those of the main stream" in B._wrong(B.Beside(card.side), t, "layers.0.hc_attn", torch.device("cpu"))


@pytest.mark.parametrize("typ", [torch.bfloat16, torch.float32])
def test_the_check_holds_whatever_type_a_start_has_set(card, typ):
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(typ)
        with torch.inference_mode():
            assert B._wrong(B.Beside(card.side), Text(), "layers.0.hc_attn", torch.device("cpu")) == ""
    finally:
        torch.set_default_dtype(old)


def _of(monkeypatch, stream):
    from flliper.srt.layers.attention import formhp_commit_graph as CG

    monkeypatch.setattr(CG, "private_capture_stream", stream)
    t = Text()
    t.device = types.SimpleNamespace(type="cuda")
    return B.of(t, "layers.0.hc_attn")


def test_who_gets_it(card, monkeypatch, caplog):
    assert B.of(Text(), "layers.0.hc_attn") is None              # (no card)
    monkeypatch.setattr(B, "_wrong", lambda *a: "")
    assert _of(monkeypatch, lambda d: card.side).stream is card.side
    monkeypatch.setenv(B.ENV, "0")
    assert _of(monkeypatch, lambda d: card.side) is None
    monkeypatch.delenv(B.ENV)
    with caplog.at_level(logging.ERROR):
        monkeypatch.setattr(B, "_wrong", lambda *a: "its coefficients are others")
        assert _of(monkeypatch, lambda d: card.side) is None
        assert "NOT IN USE: its coefficients are others" in caplog.text

        def refuses(d):
            raise RuntimeError("no stream left")

        assert _of(monkeypatch, refuses) is None
        assert "no stream left" in caplog.text


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
def test_card_a_recorded_block():
    """Recorded, replayed over other streams: the block's numbers are those of the block in a row."""
    t = Text(device="cuda")
    b = B.of(t, "layers.0.hc_attn")
    assert b is not None
    g = torch.Generator("cuda").manual_seed(3)
    h, pre = torch.randn((T, HC, H), device="cuda", generator=g), torch.rand((T, HC), device="cuda", generator=g)
    go = lambda beside: S.block(t, "layers.0.", h, pre, lambda x, y: x * 2 + 1, lambda x, y: x - 3, beside)[:2]  # noqa: E731
    go(b)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = go(b)
    for _ in range(20):
        h.normal_(generator=g)
        graph.replay()
        torch.cuda.synchronize()
        for a, w in zip(got, go(None)):
            assert float((a - w).norm() / w.norm()) <= B.APART
    assert b.off is None
