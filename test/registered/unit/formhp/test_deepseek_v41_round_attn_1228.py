"""A decode round's attention in two launches (formhp_ds41_round.cuh): the kernels as they stand over a host simulation of the card's threads and tensor cores, against the rule in fp64; the step that uses them against the
eight launches' forms; and that a start without them keeps those. On a card: the times of both, and their distance."""
import ctypes
import logging
import os
import re
import shutil
import types

import pytest
import torch

CARD = torch.cuda.is_available()
if not CARD:
    os.environ["TRITON_INTERPRET"] = "1"

import test_deepseek_v41_step_1227 as small_model

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_kernels as K
from flliper.srt.models import deepseek_v41_prompt_attn as P
from flliper.srt.models import deepseek_v41_round_attn as R
from flliper.srt.models.deepseek_v41_step import Fixed

H, W, WINDOW = P.HEADS, P.DIM, 128


def rule(q, turn, ring, at, sink, scale, window, groups, table=None, pick=None, seen=None, rope_dim=None):
    """The two launches' job in fp64, for any shapes -> (the sums, the sums rounded to e4m3), both [groups, T, H / groups x D]."""
    me = type("Turn", (), {"dim": rope_dim or 2 * int(turn[0].shape[1])})()
    turn, back = tuple(v.double() for v in turn), at[:, None] - torch.arange(window, device=at.device)
    rows, free = ring.double()[back.clamp_min(0) % len(ring)], back < 0
    if pick is not None:
        got = D.unpack_rows(table[pick.clamp(0, len(table) - 1).flatten()]).double().unflatten(0, pick.shape)
        rows, free = torch.cat([rows, got], 1), torch.cat([free, (pick < 0) | (pick >= seen[:, None])], 1)
    s = ((D.Rope.turn(me, q.double(), turn) @ rows.transpose(1, 2)) * scale).masked_fill(free[:, None], -torch.inf)
    s = torch.cat([s, sink.double()[None, :, None].expand(len(q), -1, 1)], -1).softmax(-1)[..., :-1]
    o = D.Rope.turn(me, s @ rows, turn, back=True).reshape(len(q), groups, -1).transpose(0, 1)
    return o, D.quant_e4m3(o.float()).double()


def made_up(T, start, k, rows=138, n=900, loud=0.7, dev="cpu", groups=8):
    g = torch.Generator().manual_seed(1000 * T + start + k)
    r = lambda *s: torch.randn(s, generator=g)  # noqa: E731
    a = torch.rand((T, P.TURN // 2), generator=g) * 6
    args = [r(T, H, W) * loud, (a.cos(), a.sin()), D.quant_e4m3(r(rows, W)), torch.arange(start, start + T), r(H), W ** -0.5, WINDOW, groups]
    if k:
        pick = torch.stack([torch.randperm(n, generator=g)[:k].sort().values for _ in range(T)])
        pick[0, -3:] = -1
        if T > 1:
            pick[T - 1] = torch.where(torch.arange(k) % 2 == 0, pick[T - 1], -1)
        args += [D.pack_rows(r(n, W) * torch.logspace(-2, 0.5, n)[:, None]), pick, torch.arange(n - 100, n - 100 + T)]
    move = lambda v: tuple(move(x) for x in v) if isinstance(v, tuple) else v.to(dev) if torch.is_tensor(v) else v  # noqa: E731
    return [move(v) for v in args]


def off(got, args):
    """(distance from the rounded sums of fp64, share of the values that came out another step, whether every such one is the neighbouring step)."""
    plain, want = rule(*args)
    got = got.double()
    most = plain.abs().unflatten(-1, (-1, 32)).amax(-1, keepdim=True).expand(-1, -1, -1, 32).flatten(-2)
    return float((got - want).norm() / want.norm()), float((got != want).double().mean()), bool(((got - want).abs() <= 0.13 * plain.abs() + 2 ** -8 * most).all())


@pytest.fixture(scope="module")
def lib():
    return P.load("sim").lib


# the window alone at a conversation's start, in its middle and where the ring goes round between two tokens; with picks: fewer than a block has, as many as the model has
@pytest.mark.parametrize("T,start,k,loud,acc", [(1, 0, 0, 0.7, 32), (2, 5 * 138 - 1, 0, 3.0, 32), (2, 5, 45, 0.7, 32), (2, 5, 45, 0.7, 16), (1, 1000, 512, 0.7, 32)])
def test_the_kernels_are_the_rule(lib, T, start, k, loud, acc):
    args = made_up(T, start, k, loud=loud)
    far, steps, near = off(R.RoundAttention(lib, acc, "_sim")(*args), args)
    print("ABSTAND", T, start, k, acc, far, steps)
    assert far < {32: 6e-3, 16: 1.2e-2}[acc] and steps < {32: 0.02, 16: 0.06}[acc] and near, (far, steps, near)


def test_a_later_token_of_the_round_is_not_seen(lib):
    """The rows of all of a round's tokens stand in the ring; what a draft wrote behind a token does not move its sums."""
    args, run = made_up(2, 200, 0), R.RoundAttention(lib, 32, "_sim")
    want = run(*args)
    args[2][201 % 138: 201 % 138 + 1] = 9.0
    got = run(*args)
    assert torch.equal(got[:, 0], want[:, 0]) and not torch.equal(got[:, 1], want[:, 1])


@pytest.mark.parametrize("step", [1 << 19, (7 * 1040 << 20) + 2048])
def test_conversations_side_by_side(lib, step):
    """Two tokens of two conversations in one round: each has the sums it has alone. The second one's ring and table stand a step of bytes behind the first one's that is no whole number of rows, and what a token does
    not see is no number. (The far step: the eighth conversation's place at 1 048 576 tokens, behind 4 GiB.)"""
    import mmap

    run, (a, b) = R.RoundAttention(lib, 32, "_sim"), (made_up(1, 700, 40), made_up(1, 20, 40, loud=1.5))
    b[4] = a[4]                                                  # (the sinks are the block's)
    b[2][21:] = torch.nan
    for v in (a, b):
        v[8][int(v[10]):] = 255
    place = torch.frombuffer(mmap.mmap(-1, 4 * step + 64, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | 0x4000), dtype=torch.uint8)      # (zeros, their pages there once somebody writes to them)
    place = place[-place.data_ptr() % 64:]
    for i, v in enumerate((a, b)):
        for at, t in ((i * step, v[2]), ((2 + i) * step, v[8])):
            raw = t.contiguous().view(torch.uint8).flatten()
            place[at: at + raw.numel()] = raw
    assert step % 288 and step % (4 * W) == 0
    both = [torch.cat([x, y]) if torch.is_tensor(x) else x for x, y in zip(a, b)]
    both[1], both[4] = tuple(torch.cat(v) for v in zip(a[1], b[1])), a[4]
    both[2], both[8] = place[: 138 * 4 * W].view(torch.float32).view(138, W), place[2 * step: 2 * step + 900 * 288].view(900, 288)
    behind = torch.tensor([0, step])
    got = run(*both, ring_rows=138, ring_from=behind, table_from=behind)
    assert bool(got.isfinite().all())
    assert torch.equal(got[:, :1], run(*a)) and torch.equal(got[:, 1:], run(*b))


def test_groups_and_shapes(lib):
    run = R.RoundAttention(lib, 32, "_sim")
    args = made_up(1, 300, 0, groups=4)
    got = run(*args)
    assert got.shape == (4, 1, 16 * W) and off(got, args)[2]
    args[6] = 200                                                # a window wider than the ring
    with pytest.raises(RuntimeError, match="does not take"):
        run(*args)
    args = made_up(2, 300, 0)
    with pytest.raises(ValueError, match="queries have to be"):
        run(args[0].half(), *args[1:])


def test_the_check(lib):
    """Under the type a start has set while it loads."""
    old, cpu = torch.get_default_dtype(), torch.device("cpu")
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.inference_mode():
            assert R._wrong(R.RoundAttention(lib, 32, "_sim"), cpu, (1,), 2) == ""
            for value in (0.0, torch.nan):
                assert "off the torch form" in R._wrong(lambda q, *a: torch.full((8, len(q), 8 * W), value, dtype=torch.float16), cpu, (1,), 0)
    finally:
        torch.set_default_dtype(old)


@pytest.mark.parametrize("lost", ["ring_from", "table_from"])
def test_the_check_sees_that_a_conversation_reads_another_ones_rows(lib, lost):
    """Two tokens of two conversations, and the launch forgets how far the second one's ring or table is from the first one's."""
    run = R.RoundAttention(lib, 32, "_sim")
    assert "2 conversation(s)" in R._wrong(lambda *a, **k: run(*a, **{**k, lost: None}), torch.device("cpu"), (), 2)


def test_a_block_with_the_two_launches_is_the_block_with_eight(monkeypatch):
    """The step around them, block by block: which ring, which table, whose picks, unturned queries. The small model's shapes are not the kernels', so the rule stands for them."""
    monkeypatch.setattr(K, "on", lambda t: False)
    monkeypatch.setattr(K, "rms16", lambda x, w, eps: D.rms(x, w, eps))
    m = small_model.model()
    m = m[0] if isinstance(m, tuple) else m
    c, width, asked = m.cfg, 256, []

    def two(q, turn, ring, at, sink, scale, window, groups, table=None, pick=None, seen=None):
        asked.append(None if pick is None else int(pick.shape[1]))
        return rule(q, turn, ring, at, sink, scale, window, groups, table, pick, seen, rope_dim=c.rope_dim)[1].float()

    g = torch.Generator().manual_seed(4)
    a, b = Fixed(m, 256, wide=6), Fixed(m, 256, wide=6)
    b.joined = two
    for start, T in ((0, 1), (1, 3), (4, 6), (40, 3)):
        pos, sa, sb = torch.arange(start, start + T), {}, {}
        for l in range(c.layers):
            x = torch.randn((T, c.hidden), generator=g)
            monkeypatch.setattr(D, "small", lambda t: False)
            want = a.attention(l, x, x, pos, width, sa)
            monkeypatch.setattr(D, "small", lambda t: True)
            got = b.attention(l, x, x, pos, width, sb)
            assert float((got - want).norm() / want.norm()) < 2e-2, (start, l)
        assert "own" not in sb
    assert None in asked and any(asked)


def test_who_gets_them(lib, monkeypatch, caplog):
    c = types.SimpleNamespace(heads=H, head_dim=W, rope_dim=P.TURN, groups=8)
    text = lambda kind="cuda", **kw: types.SimpleNamespace(device=types.SimpleNamespace(type=kind), cfg=types.SimpleNamespace(**{**vars(c), **kw}))  # noqa: E731
    whole = types.SimpleNamespace(formhp_ds41_round_run=lib.formhp_ds41_round_run_sim, formhp_ds41_round_abi=lib.formhp_ds41_round_abi_sim)
    monkeypatch.setattr(P, "prepare", lambda *a, **k: None)
    monkeypatch.setattr(P, "kind_of", lambda d: "cuda")
    monkeypatch.setitem(P._LIB, "cuda", types.SimpleNamespace(lib=whole))
    monkeypatch.setattr(R, "_wrong", lambda *a: "")
    assert R.of(text("cpu")) is None
    assert R.of(text()).acc == 32
    monkeypatch.setenv(R.ENV, "16")
    assert R.of(text()).acc == 16
    monkeypatch.setenv(R.ENV, "0")
    assert R.of(text()) is None
    monkeypatch.delenv(R.ENV)
    with caplog.at_level(logging.ERROR):
        assert R.of(text(heads=32)) is None and "32 x 512" in caplog.text
        monkeypatch.setattr(R, "_wrong", lambda *a: "its sums are others")
        assert R.of(text()) is None and "NOT IN USE: its sums are others" in caplog.text
        monkeypatch.setitem(P._LIB, "cuda", None)
        assert R.of(text()) is None and "cannot be had" in caplog.text


@pytest.mark.skipif(shutil.which("nvcc") is None and not os.environ.get("NVCC"), reason="needs nvcc")
def test_what_the_compiler_makes_of_them(tmp_path):
    said = P.build("cuda", extra="-Xptxas -v", out_dir=str(tmp_path))[1]
    parts = [part for part in re.split(r"(?=Function properties for |Compiling entry function )", said) if re.search(r"round_(part|join|put|turn)", part[:300])]
    used = {n: [int(v) for part in parts if f"round_{n}" in part[:300] for v in re.findall(r"Used (\d+) registers", part)] for n in ("part", "join", "put", "turn")}
    spilt = [int(n) for part in parts for n in re.findall(r"(\d+) bytes spill", part)]
    print("KERN", used)
    assert {n: len(v) for n, v in used.items()} == {"part": 4, "join": 2, "put": 2, "turn": 2} and spilt and not any(spilt), said
    assert max(used["part"]) <= 128 and max(used["turn"]) <= 128          # (256 threads: two blocks a processor; 512: one)


@pytest.mark.skipif(not CARD, reason="needs a card")
def test_card():
    dev = torch.device("cuda")
    run = R.of(types.SimpleNamespace(device=dev, cfg=types.SimpleNamespace(heads=H, head_dim=W, rope_dim=P.TURN, groups=8)))
    assert run is not None
    for T in (1, 3, 6):
        args = made_up(T, 5 * 138 - 2, 512, dev=dev)
        assert off(run(*args), args)[0] < 6e-3
