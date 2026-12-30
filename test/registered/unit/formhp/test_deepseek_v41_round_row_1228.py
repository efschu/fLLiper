"""A token's raw row straight into the ring (formhp_ds41_round.cuh, round_put): the launch as it stands over the host simulation against the torch form, the step that uses it against the step that copies, and that a start
without it keeps the copy."""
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
from flliper.srt.models import deepseek_v41_round_row as W
from flliper.srt.models.deepseek_v41_step import Fixed


@pytest.fixture(scope="module")
def put():
    return W.RingRow(P.load("sim").lib, "_sim")


def test_the_launch_is_the_torch_form(put):
    """:func:`_wrong` is the test, under the type a start has set while it loads: both forms of the product, rows from tiny to loud, where the ring goes round, two rings apart, nothing else written."""
    old, cpu = torch.get_default_dtype(), torch.device("cpu")
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.inference_mode():
            assert W._wrong(put, cpu) == ""
            assert "off the torch form" in W._wrong(lambda x, w, eps, turn, ring, at, behind: put(x, w, eps, turn[::-1], ring, at, behind), cpu)
            assert "off the torch form" in W._wrong(lambda x, w, eps, turn, ring, at, behind: put(x, w, eps, turn, ring, at + 1, behind), cpu)
            assert "no token of the round" in W._wrong(lambda *a: (put(*a), a[4][3].fill_(1.0)), cpu)
    finally:
        torch.set_default_dtype(old)


def test_what_it_does_not_take(put):
    ring, turn = torch.zeros(10, P.DIM), (torch.zeros(1, 32), torch.zeros(1, 32))
    for bad in ((torch.zeros(1, 256), ring), (torch.zeros(1, P.DIM), torch.zeros(10, P.DIM).half()), (torch.zeros(1, P.DIM).to(torch.bfloat16), ring), (torch.zeros(1, P.DIM), torch.zeros(P.DIM, 10).T)):
        with pytest.raises(ValueError):
            put(bad[0], torch.ones(P.DIM), 1e-6, turn, bad[1], torch.zeros(1, dtype=torch.int64))


@pytest.mark.parametrize("small", [True, False])
def test_a_block_that_writes_into_the_ring_is_the_block_that_copies(monkeypatch, small):
    """The step around it; the small model's rows are not the launch's, so the torch form stands for it. A prompt's rows (not ``small``) never go this way."""
    monkeypatch.setattr(K, "on", lambda t: False)
    monkeypatch.setattr(K, "rms16", lambda x, w, eps: D.rms(x, w, eps))
    m = small_model.model()[0]
    c, asked = m.cfg, []

    def write(raw, weight, eps, turn, ring, at, *more):
        asked.append(more)
        ring[at % len(ring)] = D.quant_e4m3(D.Rope.turn(types.SimpleNamespace(dim=c.rope_dim), D.rms(raw, weight, eps), turn))

    g, a, b = torch.Generator().manual_seed(4), Fixed(m, 256, wide=6), Fixed(m, 256, wide=6)
    b.ring_row = write
    joined = lambda q, turn, ring, at, *rest: torch.zeros((c.groups, len(q), c.heads // c.groups * c.head_dim))  # noqa: E731 -- (only the ring is looked at)
    a.joined = b.joined = joined
    monkeypatch.setattr(D, "small", lambda t: small)
    if not small:
        a.joined = b.joined = None
    for start, T in ((0, 1), (1, 3), (4, 6), (40, 3)):
        pos, sa, sb = torch.arange(start, start + T), {}, {}
        for l in range(c.layers):
            x = torch.randn((T, c.hidden), generator=g)
            want, got = a.attention(l, x, x, pos, 256, sa), b.attention(l, x, x, pos, 256, sb)
            assert torch.equal(want, got) and torch.equal(a.window[l], b.window[l])
    assert len(asked) == (4 * c.layers if small else 0) and bool(a.window.any()) and not any(asked)


def test_who_gets_it(put, monkeypatch, caplog):
    c = types.SimpleNamespace(heads=P.HEADS, head_dim=P.DIM, rope_dim=P.TURN, groups=8)
    text = lambda kind="cuda": types.SimpleNamespace(device=types.SimpleNamespace(type=kind), cfg=c)  # noqa: E731
    lib = P.load("sim").lib
    monkeypatch.setattr(R, "library", lambda d: (types.SimpleNamespace(formhp_ds41_put_run=lib.formhp_ds41_put_run_sim, formhp_ds41_put_abi=lib.formhp_ds41_put_abi_sim), ""))
    monkeypatch.setattr(W, "_wrong", lambda *a: "")
    assert W.of(text("cpu")) is None and isinstance(W.of(text()), W.RingRow)
    monkeypatch.setenv(W.ENV, "0")
    assert W.of(text()) is None
    monkeypatch.delenv(W.ENV)
    with caplog.at_level(logging.ERROR):
        monkeypatch.setattr(W, "_wrong", lambda *a: "its rows are others")
        assert W.of(text()) is None and "DS41-RING-ROW NOT IN USE: its rows are others" in caplog.text
        monkeypatch.setattr(R, "library", lambda d: (None, "it cannot be had"))
        assert W.of(text()) is None and "it cannot be had" in caplog.text


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
def test_card():
    dev = torch.device("cuda")
    put = W.of(types.SimpleNamespace(device=dev, cfg=types.SimpleNamespace(heads=P.HEADS, head_dim=P.DIM, rope_dim=P.TURN, groups=8)))
    assert put is not None
