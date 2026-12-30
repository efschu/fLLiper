"""A prompt's short piece through the rounds' kernels for its small arithmetic (models/deepseek_v41_short): the rows, windows and tables are those of torch's launches, and the start decides by the clock at which widths it
goes that way. CPU only (Triton's interpreter)."""
import dataclasses
import logging
import os

import pytest
import torch

if not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"

import test_deepseek_v41_step_1227 as S
from torch.utils._python_dispatch import TorchDispatchMode

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_kernels as K
from flliper.srt.models import deepseek_v41_short as SH

ALL = {w: True for w in SH.WIDTHS}


@pytest.fixture
def toy(monkeypatch):
    monkeypatch.setattr(K, "on", lambda t: False)                  # (the attention itself in torch's form: it has tests of its own)
    monkeypatch.delenv(SH.ENV, raising=False)
    return S.model()


def own(st):
    """The state, to be written on by somebody else."""
    return dataclasses.replace(st, window=list(st.window), rows={s: t.clone() for s, t in st.rows.items()}, keys={s: t.clone() for s, t in st.keys.items()}, open=dict(st.open), tapped=dict(st.tapped))


def distances(m, emb, monkeypatch, spoil=lambda c: None):
    """Over a prompt in pieces, block by block, each from the same streams and the same state: how far the kernels' block is from torch's, against how far torch's is from itself when its streams are as much off as fp16 rounds.
    (Over the whole prompt says nothing: this small model carries a rounding in its first block to a tenth of its last rows, whoever made it. The model's own blocks round to fp8, and pick experts.)"""
    from test_deepseek_v41_prompt_1227 import ext

    ids, real, out, g = torch.randint(0, S.VOCAB, (230,), generator=torch.Generator().manual_seed(6)), m.block, [], torch.Generator().manual_seed(9)
    far = lambda a, b: float((a - b).norm() / a.norm().clamp_min(1e-9))  # noqa: E731

    def block(l, h, pre, st, shared):
        T, got = int(h.shape[0]), {}
        if T > 16:
            for way in ("torch", "near", "kernels"):
                s, sh, x = own(st), dict(shared), h.clone()
                if way == "near":
                    x = x * (1 + 2.0 ** -11 * (2 * torch.rand(x.shape, generator=g) - 1))
                with monkeypatch.context() as c:
                    c.setattr(D.V41Text, "briefly", lambda self, x: way == "kernels" and int(x.shape[0]) > 16)
                    if way == "kernels":
                        spoil(c)
                    y, own_pre = real(l, x, pre.clone(), s, sh)
                got[way] = y, own_pre, s.window[l]
            out.append((T, l, *(tuple(far(a, b) for a, b in zip(got["torch"], got[way])) for way in ("near", "kernels"))))
        return real(l, h, pre, st, shared)

    st = D.V41State.new(m.cfg)
    with monkeypatch.context() as c:
        c.setattr(D.V41Text, "hyper", lambda self, h: K.Hyper(ext()) if int(h.shape[0]) > 16 else None)
        m.block = block
        for a, e in ((0, 40), (40, 57), (57, 160), (160, 170), (170, 230)):
            m.rows(ids[a:e], st, emb[ids[a:e]])
        m.block = real
    return out


def held(out):
    """The kernels' streams, read weights and windows are no further from torch's than three times what torch's are from themselves, the middle block of all; and none is ten times as far as the worst of those."""
    bad = []
    for i, what in enumerate(("streams", "weights", "window")):
        near, ours = sorted(o[2][i] for o in out), sorted(o[3][i] for o in out)
        if ours[len(ours) // 2] > 3 * near[len(near) // 2] + 1e-5 or ours[-1] > 10 * near[-1] + 1e-5:
            bad.append((what, near[len(near) // 2], ours[len(ours) // 2], near[-1], ours[-1]))
    return bad


def test_every_block_both_ways(toy, monkeypatch):
    m, emb = toy
    out = distances(m, emb, monkeypatch)
    assert {o[0] for o in out} == {40, 17, 103, 60} and {o[1] for o in out} == set(range(m.cfg.layers)) and not held(out), held(out)


@pytest.mark.parametrize("what", ["the window's rows not rounded", "no bias", "the angles of another place", "another norm", "no limit"])
def test_what_would_be_wrong_is_seen(toy, monkeypatch, what):
    m, emb = toy
    rows, route, read, gated = K.rows, K.route, K.read_rms, K.gated

    def spoil(c):
        if what == "the window's rows not rounded":
            c.setattr(K, "rows", lambda *a, **kw: rows(*a, **{**kw, "quant": False}))
        elif what == "no bias":
            c.setattr(K, "route", lambda s, b, k, scale: route(s, torch.zeros_like(b), k, scale))
        elif what == "the angles of another place":
            c.setattr(K, "rows", lambda x, w, eps, cs, *a, **kw: rows(x, w, eps, tuple(t.roll(1, 0) for t in cs), *a, **kw))
        elif what == "another norm":
            c.setattr(K, "read_rms", lambda x, pre, w, eps, **kw: read(x, pre, w.roll(1), eps, **kw))
        else:
            c.setattr(K, "gated", lambda g, u, lim: gated(g, u, 0.01))

    assert held(distances(m, emb, monkeypatch, spoil)), what


def test_the_angles_are_worked_out_once_a_piece(toy):
    """... for the blocks that turn the same rows alike, also where the upper blocks compute the last rows only; and they go with the piece: nothing of them is in what goes on from block to block, or stays behind."""
    m, emb = toy
    ids = torch.randint(0, S.VOCAB, (SH.WIDTHS[-1] + 1,), generator=torch.Generator().manual_seed(1))
    asked, handed, real, at = [], [], m.attention, D.Rope.at

    def looks(l, x, st, shared):
        first, got = st.pos, real(l, x, st, shared)
        for (far, begin, n, _card), (pos, cs) in (m._turns or {}).items():
            assert pos.tolist() == list(range(begin, begin + n)) and all(torch.equal(a, b) for a, b in zip(cs, at(m.rope[far], pos)))
        assert m._turns is None or (bool(m.cfg.ratios[l]), first, int(x.shape[0]), x.device) in m._turns
        handed.append(set(shared))
        return got

    m.attention = looks
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(D.Rope, "at", lambda self, pos: (asked.append(int(pos.shape[0])), at(self, pos))[1])
        st = D.V41State.new(m.cfg)
        for a, e, after in ((0, 7, None), (7, 47, 0)):
            del asked[:]
            m.rows(ids[a:e], st, emb[ids[a:e]], after=after)
            assert m._turns is None and len([n for n in asked if n == e - a]) <= 4, asked              # (two kinds of angles, and those of the groups' rows)
        assert all(k in ("pick", "cand", "blocks", D.IMAGE) for h in handed for k in h)
        del asked[:]
        m.rows(ids, D.V41State.new(m.cfg), emb[ids])
        assert len([n for n in asked if n == len(ids)]) >= m.cfg.layers                                # (a long one's: worked out where they are needed)


def test_an_image_s_tokens_keep_their_own_bias(toy, monkeypatch):
    m, _emb = toy
    monkeypatch.setattr(K, "route", lambda *a: pytest.fail("the kernel reads one row of the bias for all tokens"))
    x, image, asked = torch.randn(20, S.HID), torch.arange(20) % 2 == 0, []
    monkeypatch.setattr(m, "route", lambda l, x, image: asked.append(image) or "torch")
    assert m.picked(0, x, image, True) == m.picked(0, x, None, False) == "torch" and asked[0] is image and asked[1] is None


def test_the_switch_holds_between_two_pieces(toy, monkeypatch):
    """What the start has timed stays: with the switch back on the kernels serve again."""
    m, x = toy[0], torch.zeros((40, toy[0].cfg.hidden))
    monkeypatch.setattr(D, "_on_card", lambda t: True), monkeypatch.setattr(D, "FUSED", True)
    m.short = {64: True}
    for said, quick in ((None, True), ("0", False), ("1", True)):
        monkeypatch.delenv(SH.ENV, raising=False) if said is None else monkeypatch.setenv(SH.ENV, said)
        assert m.briefly(x) is quick


def test_which_pieces_go_this_way(toy, monkeypatch):
    m, _emb = toy
    rows = lambda n: torch.zeros(n, 4)  # noqa: E731
    monkeypatch.setattr(K, "on", lambda t: True)
    m.short = {32: True, 64: True, 128: False, 256: True}
    assert [n for n in (1, 16, 17, 32, 33, 64, 65, 128, 129, 256, 257, 9000) if m.briefly(rows(n))] == [17, 32, 33, 64, 129, 256]
    m.short = {}
    assert not m.briefly(rows(40))
    m.short = ALL
    monkeypatch.setattr(K, "on", lambda t: False)
    assert not m.briefly(rows(40))


def test_the_start_times_both_ways(toy, monkeypatch, caplog):
    m, _emb = toy
    asked = []

    def clock(way, quick, device):
        T = int(way(quick)[0].shape[0])
        asked.append((T, quick))
        return {32: 1.0, 64: 1.0, 128: 1.0, 256: 1.0}[T] if not quick else T / 100.0

    with caplog.at_level(logging.INFO):
        assert SH.settle(m, clock) == m.short == {32: True, 64: True, 128: False, 256: False}
    assert "32: 1.00 -> 0.32, 64: 1.00 -> 0.64, 128: 1.00 -> 1.28 (stays)" in caplog.text and len(asked) == 2 * SH.TURNS * 4
    monkeypatch.setenv(SH.ENV, "0")
    assert SH.settle(m, clock) == m.short == {}


@pytest.mark.parametrize("what", ["route", "rows", "read_rms", "gated", "raises"])
def test_a_kernel_that_is_wrong_is_not_used(toy, monkeypatch, caplog, what):
    m, _emb = toy
    if what == "raises":
        monkeypatch.setattr(K, "rows", lambda *a, **kw: 1 / 0)
    elif what == "route":
        real = K.route
        monkeypatch.setattr(K, "route", lambda s, b, k, scale: real(s, torch.zeros_like(b) + torch.arange(len(b)) * 0.5, k, scale))
    else:
        real = getattr(K, what)
        bad = lambda got: tuple(None if g is None else g * 1.02 for g in got) if isinstance(got, tuple) else got * 1.02  # noqa: E731
        monkeypatch.setattr(K, what, lambda *a, **kw: bad(real(*a, **kw)))
    m.short = ALL
    assert SH.settle(m, lambda way, quick, device: 0.0 if quick else 1.0) == m.short == {} and "NOT IN USE" in caplog.text


class Count(TorchDispatchMode):
    """What torch would launch on a card: every operation that writes a tensor of its own."""

    NONE = ("view", "reshape", "unflatten", "select", "slice", "detach", "transpose", "expand", "empty", "alias", "unsqueeze", "squeeze", "permute", "split", "unbind", "t.")

    def __init__(self):
        super().__init__()
        self.n = 0

    def __torch_dispatch__(self, f, types_, args=(), kwargs=None):
        self.n += not any(str(f).split("aten.")[-1].startswith(n) for n in self.NONE)
        return f(*args, **(kwargs or {}))


def test_how_many_launches_it_saves(toy, monkeypatch):
    m, _emb = toy
    for name, out in (("read_rms", lambda x, *a, **kw: (x[:, 0], x[:, 0])), ("rms16", lambda x, *a: x), ("rows", lambda x, *a, **kw: x), ("gated", lambda g, u, lim: g),
                      ("route", lambda s, b, k, scale: (torch.empty((len(s), k), dtype=torch.int64), s[:, :k]))):
        monkeypatch.setattr(K, name, out)                           # (a launch each, counted by hand)
    way = SH.work(m, 40)
    n = {}
    for quick in (False, True):
        with Count() as c:
            way(quick)
        n[quick] = c.n
    print("launches a block:", n[False], "->", n[True] + 6)
    assert n[True] <= 2 and n[False] >= 45, n
