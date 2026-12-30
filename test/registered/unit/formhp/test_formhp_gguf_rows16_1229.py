# SPDX-License-Identifier: Apache-2.0
"""A prompt's IQ1_S / IQ2_XXS experts on the processor with activations of 15 bits (csrc/formhp_gguf_rows16.cpp, ``gguf_cpu.prompt_arith``): as near to the exact result as the fp16 of every card. RED before: 8 bits, 1.1e-2 from it, and a row
that comes in 1e-3 beside another went out 9e-3 beside it, so two readings of one text drifted apart where different experts had lain in RAM."""

from __future__ import annotations

import ctypes
import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt.expfmt.formats import gguf as fg
from flliper.srt.expfmt.kernel_impl import gguf_cpu as G
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as K
from flliper.srt.layers.moe import formhp_cpu_tier as CT
from flliper.srt.layers.moe.formhp_prefill_cpu_split import PrefillCpuSplit
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_gguf_rows32_1229 import C, CARD, H, I, IQ1, IQ2, MIXES, expert, far, limit, pdep, tokens  # noqa: F401 -- the same experts and rows, made up

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

FINE = G.ARITH_FINE


@pytest.mark.parametrize("t", [IQ1, IQ2], ids=["iq1_s", "iq2_xxs"])
def test_a_row_is_the_exact_product(pdep, t):  # noqa: F811
    w = CT._gguf_rows(t, 40, H, torch.Generator().manual_seed(t))
    exact = G.to_float(t, w, H).double()
    for nt in (1, 2, 3, 4, 5, 6, 7, 8, 9, 17):
        x = tokens(nt, H, nt)
        got = G.rows_dot(t, w, x, arith=FINE)
        assert far(got, x.double() @ exact.T) < 4e-4 < 4e-3 < far(G.rows_dot(t, w, x, arith=CARD), x.double() @ exact.T)
        for r0, r1, scale in ((3, 4, 1.0), (17, 40, -0.5)):                                                 # (a pool cuts where it likes)
            part = G.rows_dot(t, w, x, r0, r1, scale, out=torch.full((nt, 40), 7.0), arith=FINE)
            assert torch.equal(part[:, r0:r1], got[:, r0:r1] * scale) and bool((part[:, :r0] == 7.0).all()) and bool((part[:, r1:] == 7.0).all())
        for i in range(nt):                                                                                 # (alone or beside others: the same bits)
            assert torch.equal(G.rows_dot(t, w, x[i: i + 1], arith=FINE)[0], got[i])


@pytest.mark.parametrize("mix", list(MIXES))
def test_an_expert_and_two_rows_that_are_nearly_the_same(limit, mix):  # noqa: F811
    e = expert(MIXES[mix])
    g = torch.Generator().manual_seed(3)
    for c in (0.0, C):
        limit(c)
        for nt in (1, 3, 11):
            x = tokens(nt, H, nt) * (1.0 if c else 0.1)
            want, n = G.exact_forward(e, x, c)[0], torch.randn((nt, H), generator=g)
            got = G.expert_forward(e, x, FINE)
            assert far(got, want) < 1e-3 and far(G.expert_forward(e, x, CARD), want) > 5e-3                 # (the worst row; one in a hundred of its values is twelve times the others)
            other = x + n * (1e-3 * x.norm(dim=1, keepdim=True) / n.norm(dim=1, keepdim=True))
            assert far(G.expert_forward(e, other, FINE), got) < far(G.exact_forward(e, other, c)[0], want) + 1e-3


def _with_index(b, q):
    """One block of the rows ``b`` with the byte ``q`` for every index."""
    one = b.reshape(-1, b.shape[-1])[:1].clone()
    if b.shape[-1] == 50:
        one[:, 2:34] = q
    else:
        one[:, 2:].view(1, 8, 8)[..., :4] = q
    return one


@pytest.mark.parametrize("t", [IQ1, IQ2], ids=["iq1_s", "iq2_xxs"])
def test_the_largest_sum_there_is_fits(t):
    """Every scale at its largest, the indices with the largest magnitudes, every value the largest there is with the sign of its weight: nothing in a block's integers may wrap."""
    b = CT._gguf_rows(t, 24, H, torch.Generator().manual_seed(5)).view(24, H // 256, -1)
    if t == IQ1:
        b[..., 35::2] |= 0x70                                                                              # (bits 12-14 of qh: scale 15)
    else:
        b[..., 9::8] |= 0xF0                                                                               # (the last four bits of the second words: scale 31)
    most = max(range(256), key=lambda q: float(G.to_float(t, _with_index(b, q), 256).abs().sum()))
    if t == IQ1:
        b[..., 2:34] = most
    else:
        grid = b[..., 2:].reshape(24, H // 256, 8, 8).clone()
        grid[..., :4] = most
        b = torch.cat([b[..., :2], grid.reshape(24, H // 256, 64)], -1)
    w = b.reshape(24, -1).contiguous()
    exact = G.to_float(t, w, H).double()
    for r in range(24):
        x = torch.where(exact[r] >= 0, 3.0, -3.0).float()[None]
        got, want = G.rows_dot(t, w, x, r, r + 1, arith=FINE)[0, r], float(x.double()[0] @ exact[r])
        assert want > 0 and abs(float(got) - want) < 1e-4 * want


@pytest.mark.parametrize("t", [IQ1, IQ2], ids=["iq1_s", "iq2_xxs"])
def test_a_token_of_zeros_or_without_a_number(t):
    w = CT._gguf_rows(t, 16, H, torch.Generator().manual_seed(7))
    x = tokens(7, H, 7)
    want = G.rows_dot(t, w, x, arith=FINE)
    x[1], x[2, 300], x[3, 5], x[4], x[5, 256:] = 0.0, float("nan"), float("inf"), 1e-41, 0.0
    got = G.rows_dot(t, w, x, arith=FINE)
    assert torch.equal(got[0], want[0]) and torch.equal(got[6], want[6]) and bool((got[1] == 0).all()) and bool((got[4] == 0).all())
    assert not bool(torch.isfinite(got[2:4]).any())
    exact = G.to_float(t, w, H).double().T
    assert far(got[5:6], x[5:6].double() @ exact) < 4e-4
    big = tokens(1, H, 8) * 1e20
    assert far(G.rows_dot(t, w, big, arith=FINE), big.double() @ exact) < 4e-4


def test_the_switch(monkeypatch):
    for v, a in ((None, FINE), ("16", FINE), ("8", CARD)):
        monkeypatch.delenv(G.ENV_PROMPT, raising=False)
        if v:
            monkeypatch.setenv(G.ENV_PROMPT, v)
        assert G.prompt_arith() == a and G.arith_from_env() == CARD                                         # (an answer's rounds stay)
    monkeypatch.setenv(G.ENV_PROMPT, "12")
    with pytest.raises(ValueError, match=G.ENV_PROMPT):
        G.prompt_arith()
    monkeypatch.delenv(G.ENV_PROMPT)
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_CPU_ROUND", "256")
    assert G.prompt_arith() == G.ARITH_LLAMA
    assert "15 bits" in G.rows_said((IQ1, IQ2), FINE) and G.lib().fgguf_rows_kind(12, FINE) == G.lib().fgguf_rows_kind(12, CARD)


@pytest.fixture
def pool(limit, monkeypatch):  # noqa: F811
    """A start with experts of all mixes: two threads, the kernel registered as the server does it."""
    monkeypatch.setattr(CT, "_gguf_boot", lambda: True)
    monkeypatch.setitem(fg._BOOT, "types", {l: MIXES[m] for l, m in enumerate(("IQ1_S", "down IQ2_XXS", "IQ2_XXS"))})
    monkeypatch.setattr(K, "kernel_for_format", lambda: K.KERNEL_EXT)
    limit(C)
    K.register_ext_kernel("gguf-ggml")
    cpus = tuple(sorted(os.sched_getaffinity(0))[:2])
    with CT.CpuTier(ccds=[CT.Ccd(0, cpus, cpus)], threads_per_ccd=2, knobs={"kernel": K.KERNEL_EXT}) as tier:
        yield tier


def test_the_start_asks_the_pool_and_says_it(pool, monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        assert CT.prompt_selftest(pool) is True
    said = [r.getMessage() for r in caplog.records if CT.MARK_FINE in r.getMessage()]
    assert [m.split(";")[0] for m in said] == [f"GGUF-CPU16 right on the processor, types {a}" for a in ("16 / 16", "19 / 16", "19 / 19")]
    for m in said:
        fine, coarse = zip(*((float(p.split(" rows ")[1].split(" ")[0]), float(p.split("(")[1].split(" ")[0])) for p in m.split("result: ")[1].split(", ")))
        assert max(fine) < 5e-4 and min(coarse) > 5e-3 and "1 rows" in m and "40 rows" in m
    e = pool.place([expert(MIXES["IQ1_S"])])[0]
    x = tokens(7, H, 1)
    assert torch.equal(pool.run([(e, x)], prompt=True)[0], G.expert_forward(e, x, FINE)) and torch.equal(pool.run([(e, x)])[0], G.expert_forward(e, x, CARD))
    # a library that is asked for 15 bits and has 8: named, and prompts go on as the rounds do
    caplog.clear()
    K.lib().formhp_set_ext_prompt(CARD)
    with caplog.at_level(logging.INFO):
        assert CT.prompt_selftest(pool) is False
    said = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("GGUF-CPU16 WRONG on the processor") for m in said) and any(m.startswith("GGUF-CPU16 NOT IN USE: its answers to made-up experts") for m in said)
    real = CT._gguf_selftest_experts
    monkeypatch.setattr(CT, "_gguf_selftest_experts", lambda g: [][0])
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert CT.prompt_selftest(pool) is False                                                            # (a start does not end for it)
    assert [r.getMessage().split(" (")[0] for r in caplog.records] == ["GGUF-CPU16 NOT IN USE: its question failed"]
    monkeypatch.setattr(CT, "_gguf_selftest_experts", real)
    monkeypatch.setenv(G.ENV_PROMPT, "8")
    K.register_ext_kernel("gguf-ggml")
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert CT.prompt_selftest(pool) is False
    assert [r.getMessage().split(". ")[0] for r in caplog.records] == ["GGUF-CPU16 NOT IN USE: FLLIPER_FORMHP_GGUF_CPU_PROMPT=8"]
    assert torch.equal(pool.run([(e, x)], prompt=True)[0], G.expert_forward(e, x, CARD))


def test_a_prompts_window_has_them_and_a_round_has_not(pool):
    """The processor's part of a prompt's window (``PrefillCpuSplit.run``) against the engine's other callers, 70 rows and three experts of one layer."""
    arena = [expert(MIXES["down IQ2_XXS"], seed) for seed in (1, 2, 3)]
    engine = fc.Avx2CpuEngine({5: arena}, pool=pool)
    g = torch.Generator().manual_seed(4)
    x = tokens(70, H, 5).to(torch.bfloat16)
    rows = torch.stack([torch.randperm(4, generator=g)[:2] - 1 for _ in range(70)]).to(torch.int32)
    rows[:, 0] = torch.where((rows == 1).any(1), rows[:, 0], 1)                                             # (expert 1: every row)
    w = torch.rand((70, 2), generator=g) + 0.1
    want = torch.zeros((70, H), dtype=torch.float64)
    for r, e in enumerate(arena):
        want += G.exact_forward(e, x.float(), C)[0] * torch.where(rows == r, w, torch.zeros(())).sum(1, keepdim=True)
    of = lambda y: float((y.double() - want).norm() / want.norm())  # noqa: E731
    assert of(PrefillCpuSplit(engine).run(5, x, rows, w, 3, 140, 0.0)) < 5e-4 and engine.direct_calls == 1
    assert of(engine(5, x, rows, w)) > 5e-3 and engine.direct_calls == 2
    assert of(engine._python(5, x, rows, w, True)) < 5e-4 < 5e-3 < of(engine._python(5, x, rows, w))
    assert of(PrefillCpuSplit(lambda *a: engine(*a)).run(5, x, rows, w, 3, 140, 0.0)) > 5e-3                 # (an engine without a prompt's way)


@pytest.mark.parametrize("prompt", [True, False], ids=["prompt", "round"])
def test_a_thread_rounds_an_experts_input_once(pool, prompt):
    """An expert's input is rounded once a thread and step, not for every piece of him -- and anew for the next expert, the next step and the next run, whose rows may lie where the last one's lay."""
    L, arena = G.lib(), [pool.place([expert(MIXES[m], 7)])[0] for m in ("IQ1_S", "two in front", "IQ2_XXS")]
    n = [5, 1, 9]
    x = [torch.empty((k, H)) for k in n]
    for run in range(3):
        for i, v in enumerate(x):
            v.copy_(tokens(n[i], H, 10 * run + i))                                                         # (the same memory, other rows)
        for y, e, v in zip(pool.run(list(zip(arena, x)), prompt=prompt), arena, x):
            assert torch.equal(y, G.expert_forward(e, v, FINE if prompt else CARD))
    # the thread that says so goes on with what it has rounded; RED for whoever says it once too often: rows of an input that is gone
    e, v = arena[0], tokens(2, H, 1)
    want, other = G.gu_rows(e, v, 0, 8, FINE), tokens(2, H, 2)
    L.fgguf_keep(1)
    try:
        assert torch.equal(G.gu_rows(e, v, 0, 8, FINE), want)
        v.copy_(other)
        assert torch.equal(G.gu_rows(e, v, 0, 8, FINE), want)
        L.fgguf_keep(1)
        new = G.gu_rows(e, v, 0, 8, FINE)
    finally:
        L.fgguf_keep(0)
    assert not torch.equal(new, want) and torch.equal(new, G.gu_rows(e, other, 0, 8, FINE))


def test_the_pieces_of_an_expert_fall_in_size(pool):
    """Large ones first and small ones last: at the end of a step every thread waits for the last piece, and one of 48 KiB took a tenth of a lone expert's time."""
    lib = K.lib()
    assert lib.formhp_ext_fall() == G.LAST_ROWS == 16 and lib.formhp_ext_row_align() == 1 and pool.knobs["falling"] == 1
    it, buf = (K.Item * 1)(), (ctypes.c_int * 3000)()
    it[0].n_embd, it[0].n_ff, it[0].nt, it[0].pad = 5120, 2304, 1, K.fmt_word(expert(MIXES["IQ1_S"]))
    for phase, rows in ((0, 2304), (1, 5120)):                                                             # (a row of the first step is one of gate and one of up)
        n = lib.formhp_steal_cut_falling(it, 1, phase, 16, buf, 1000)
        cut = [(buf[3 * k + 1], buf[3 * k + 2]) for k in range(n)]
        size = [b - a for a, b in cut]
        assert cut[0][0] == 0 and cut[-1][1] == rows and all(a[1] == b[0] for a, b in zip(cut, cut[1:]))
        assert size == sorted(size, reverse=True) and size[0] >= 4 * size[-1] and size[-1] == 16 and all(a % 16 == 0 for a, _b in cut)


def test_switched_off_the_pieces_are_the_old_ones(pool, monkeypatch):
    """FLLIPER_FORMHP_CPU_BIG_PIECES=0 in the running server is the cut from before, row for row: 48 KiB a piece, 24 rows of gate and up, 108 of down. RED with the rows as a row block: 32 of them, 62 KiB."""
    lib, buf = K.lib(), (ctypes.c_int * 2000)()
    it = K.Item()
    it.n_embd, it.n_ff, it.nt, it.pad = 5120, 2304, 1, K.fmt_word(expert(MIXES["IQ1_S"]))
    for phase, rows, piece in ((0, 2304, 24), (1, 5120, 108)):
        n = lib.formhp_steal_cut(ctypes.byref(it), phase, 48 << 10, buf, 1000)
        assert [(buf[2 * k], buf[2 * k + 1]) for k in range(n)] == [(r, min(rows, r + piece)) for r in range(0, rows, piece)]
    e, x = pool.place([expert(MIXES["IQ1_S"], 7)])[0], tokens(1, H, 3)
    pieces, want = {}, G.expert_forward(expert(MIXES["IQ1_S"], 7), x, CARD)
    for off in (False, True, False):
        monkeypatch.setenv(CT.ENV_BIG, "0" if off else "1")
        CT.on_switches({CT.ENV_BIG: "0" if off else None})
        was = pool.steal_stats()
        assert torch.equal(pool.run([(e, x)])[0], want)
        now = pool.steal_stats()
        pieces[off] = sum(now[k] - was[k] for k in ("chunks_caller", "chunks_workers"))
    row = [G.row_bytes(IQ1, H) * 2, G.row_bytes(IQ1, I)]
    each = [(48 << 10) // row[0], (48 << 10) // row[1] & ~1]
    assert pieces[True] == -(-I // each[0]) + -(-H // each[1]) != pieces[False]


def test_no_row_has_the_bit():
    for m in MIXES.values():
        assert K.fmt_word(expert(m)) & K.FMT_EXT and not K.fmt_word(expert(m)) & K.FMT_PROMPT
    with open(K.CSRC) as f:
        assert "kFmtPrompt = 1 << 26" in f.read() and K.FMT_PROMPT == 1 << 26
