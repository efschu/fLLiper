# SPDX-License-Identifier: Apache-2.0
"""IQ1_S / IQ2_XXS experts on the processor with the activations rounded as the cards round them (csrc/formhp_gguf_rows32.cpp): one factor for 32 values, not ggml's one for 256. An expert then is the same expert on a card and in RAM.
RED before: 2 % between the two, so a token that was written with the processor and read back on the cards had other experts chosen now and then (DeepSeek-V4.1 as UD-IQ1_S, 29.12.: ln p 1.90 apart in one of 480 tokens)."""

from __future__ import annotations

import ctypes
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest
import torch

from flliper.srt.expfmt import entry
from flliper.srt.expfmt.kernel_impl import gguf_cpu as G
from flliper.srt.expfmt.registry import ExpertKind
from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as K
from flliper.srt.layers.moe import formhp_cpu_tier as CT
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

CARD, GGML = G.ARITH_CARD, G.ARITH_LLAMA
IQ1, IQ2, H, I, C = 19, 16, 1280, 768, 10.0
MIXES = {"IQ1_S": (IQ1, IQ1, IQ1), "down IQ2_XXS": (IQ1, IQ1, IQ2), "IQ2_XXS": (IQ2, IQ2, IQ2), "two in front": (IQ1, IQ2, IQ1)}
far = lambda got, want: float(((got.double() - want.double()).norm(dim=1) / want.double().norm(dim=1)).max())  # noqa: E731


def tokens(nt, n, seed=0):
    """As a model's: most values small, a few very large ones."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((nt, n), generator=g)
    x[:, torch.randperm(n, generator=g)[: n // 100]] *= 12.0
    return x.to(torch.bfloat16).float()


def expert(types, seed=1):
    g = torch.Generator().manual_seed(seed)
    gu, down = [CT._gguf_rows(t, I, H, g).reshape(-1) for t in types[:2]], CT._gguf_rows(types[2], H, I, g)
    return G.GgufCpuRows(torch.cat(gu), down, *types, H, I)


@pytest.fixture
def limit(monkeypatch):
    def to(c):
        monkeypatch.setattr(entry, "current_kind", lambda: ExpertKind(clamp=c))
        G.configure(entry.current_kind())
    yield to
    G.lib().fgguf_configure(0.0)
    monkeypatch.setattr(K, "_EXT_SET", None)


@pytest.fixture(params=[0, 1], ids=["no pdep", "pdep"])
def pdep(request):
    G.lib().fgguf_pdep(request.param)
    yield
    G.lib().fgguf_pdep(-1)


@pytest.mark.parametrize("t", [IQ1, IQ2], ids=["iq1_s", "iq2_xxs"])
def test_a_row_is_what_a_card_computes(pdep, t):
    w = CT._gguf_rows(t, 40, H, torch.Generator().manual_seed(t))
    exact = G.to_float(t, w, H).double()
    for nt in (1, 2, 3, 4, 5, 6, 7, 8, 9, 17):
        x = tokens(nt, H, nt)
        card = G.card_rounded(x).double() @ exact.T
        got = G.rows_dot(t, w, x, arith=CARD)
        assert far(got, card) < 0.004 and far(got, x.double() @ exact.T) < 0.02
        assert far(G.rows_dot(t, w, x, arith=GGML), card) > 0.01
        for r0, r1, scale in ((3, 4, 1.0), (17, 40, -0.5)):
            part = G.rows_dot(t, w, x, r0, r1, scale, out=torch.full((nt, 40), 7.0), arith=CARD)
            assert torch.equal(part[:, r0:r1], got[:, r0:r1] * scale) and bool((part[:, :r0] == 7.0).all()) and bool((part[:, r1:] == 7.0).all())
        for i in range(nt):                                                                                # (alone or beside others: the same bits)
            assert torch.equal(G.rows_dot(t, w, x[i: i + 1], arith=CARD)[0], got[i])


@pytest.mark.parametrize("mix", list(MIXES))
def test_an_expert_is_what_a_card_computes(limit, mix):
    e = expert(MIXES[mix])
    for c in (0.0, C):
        limit(c)
        for nt in (1, 3, 11):
            x = tokens(nt, H, nt) * (1.0 if c else 0.1)
            card = G.card_forward(e, x, c)
            got = G.expert_forward(e, x, CARD)
            assert far(got, card) < 0.006 and far(G.expert_forward(e, x, GGML), card) > 0.01
            assert torch.equal(G.gu_rows(e, x, 5, 58, arith=CARD)[:, 5:58], G.gu_rows(e, x, arith=CARD)[:, 5:58])    # (a pool cuts where it likes; 53 rows: no multiple of eight)


@pytest.mark.parametrize("t", [IQ1, IQ2], ids=["iq1_s", "iq2_xxs"])
def test_the_largest_sum_there_is_fits(t):
    """Every scale at its largest, every value at the largest magnitude with the sign of its weight: nothing in a block's integers may wrap."""
    g = torch.Generator().manual_seed(5)
    b = CT._gguf_rows(t, 24, H, g).view(24, H // 256, -1)
    if t == IQ1:
        b[..., 35::2] |= 0x70                                                                              # (bits 12-14 of qh: scale 15)
    else:
        b[..., 9::8] |= 0xF0                                                                               # (the last four bits of the second words: scale 31)
        grid = b.view(24, H // 256, 66)[..., 2:].reshape(24, H // 256, 8, 8)
        most = max(range(256), key=lambda q: float(G.to_float(t, _one_index(b, q), 256).abs().sum()))
        grid[..., :4] = most
        b = torch.cat([b[..., :2], grid.reshape(24, H // 256, 64)], -1)
    w = b.reshape(24, -1).contiguous()
    exact = G.to_float(t, w, H).double()
    for r in range(24):
        x = torch.where(exact[r] >= 0, 3.0, -3.0).float()[None]
        got, want = G.rows_dot(t, w, x, r, r + 1, arith=CARD)[0, r], float(G.card_rounded(x).double()[0] @ exact[r])
        assert want > 0 and abs(float(got) - want) < 2e-3 * want


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["above zero", "below zero"])
def test_the_largest_sum_of_a_tokens_own_values(pdep, sign):
    """IQ1_S: the grid stands with 1 added to every value, and what that adds to a row, the sum of the token's codes, comes off again. At its largest here, with every scale at 15 and the 1/8 beside a value with either sign."""
    b = CT._gguf_rows(IQ1, 24, H, torch.Generator().manual_seed(6)).view(24, H // 256, -1)
    b[..., 35::2] |= 0x70                                                                                  # (bits 12-14 of qh: scale 15; bit 15: the sign of the 1/8)
    b[:12, :, 35::2] |= 0x80
    b[12:, :, 35::2] &= 0x7F
    w, x = b.reshape(24, -1).contiguous(), torch.full((3, H), 3.0 * sign)
    exact = G.to_float(IQ1, w, H).double()
    apart = (G.rows_dot(IQ1, w, x, arith=CARD).double() - G.card_rounded(x).double() @ exact.T).abs().max(dim=0).values
    assert bool((apart < 1e-4 * 3.0 * exact.abs().sum(1)).all())


def _one_index(b, q):
    one = b.reshape(-1, 66)[:1].clone()
    one[:, 2:].view(1, 8, 8)[..., :4] = q
    return one


@pytest.mark.parametrize("t", [IQ1, IQ2], ids=["iq1_s", "iq2_xxs"])
def test_a_token_of_zeros_or_without_a_number(t):
    w = CT._gguf_rows(t, 16, H, torch.Generator().manual_seed(7))
    x = tokens(7, H, 7)
    want = G.rows_dot(t, w, x, arith=CARD)
    x[1], x[2, 300], x[3, 5], x[4], x[5, 256:] = 0.0, float("nan"), float("inf"), 1e-41, 0.0
    got = G.rows_dot(t, w, x, arith=CARD)
    assert torch.equal(got[0], want[0]) and torch.equal(got[6], want[6]) and bool((got[1] == 0).all()) and bool((got[4] == 0).all())
    assert not bool(torch.isfinite(got[2:4]).any())
    assert far(got[5:6], G.card_rounded(x[5:6]).double() @ G.to_float(t, w, H).double().T) < 0.004
    big = tokens(1, H, 8) * 1e5                                                                            # (factors at the end of fp16)
    assert far(G.rows_dot(t, w, big, arith=CARD), G.card_rounded(big).double() @ G.to_float(t, w, H).double().T) < 0.004


def test_the_switch(monkeypatch):
    for v, a in ((None, CARD), ("32", CARD), ("256", GGML)):
        monkeypatch.delenv("FLLIPER_FORMHP_GGUF_CPU_ROUND", raising=False)
        if v:
            monkeypatch.setenv("FLLIPER_FORMHP_GGUF_CPU_ROUND", v)
        assert G.arith_from_env() == a
        assert ("as on the cards" in G.rows_said((IQ1, IQ2))) == (a == CARD) and "as on the cards" not in G.rows_said((21, 12))
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_CPU_ROUND", "64")
    with pytest.raises(ValueError, match="FLLIPER_FORMHP_GGUF_CPU_ROUND"):
        G.arith_from_env()
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_CPU_ROUND", "32")
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_ARITH", "a16")
    assert G.arith_from_env() == G.ARITH_A16


def test_the_start_holds_the_pool_against_a_cards_result(limit, monkeypatch):
    from flliper.srt.expfmt.formats import gguf as fg

    monkeypatch.setattr(CT, "_gguf_boot", lambda: True)
    monkeypatch.setitem(fg._BOOT, "types", {l: MIXES[m] for l, m in enumerate(("IQ1_S", "down IQ2_XXS", "IQ2_XXS"))})
    monkeypatch.setattr(K, "kernel_for_format", lambda: K.KERNEL_EXT)
    limit(C)
    K.register_ext_kernel("gguf-ggml")
    cpus = tuple(sorted(os.sched_getaffinity(0))[:2])
    with CT.CpuTier(ccds=[CT.Ccd(0, cpus, cpus)], threads_per_ccd=2, knobs={"kernel": K.KERNEL_EXT}) as tier:
        ok, said = CT.arith_selftest(tier, tokens=(1, 3))
        assert ok and "of a card's" in said, said
        L, to = G.lib(), lambda f: ctypes.cast(f, ctypes.c_void_p)
        K.lib().formhp_set_ext_kernel(to(L.fgguf_gu_rows), to(L.fgguf_rows_dot), to(L.fgguf_row_bytes), GGML)      # .. a pool that rounds as ggml does, and is not asked to
        ok, said = CT.arith_selftest(tier, tokens=(1,))
        assert not ok and "from what a card makes of the same input" in said, said
        monkeypatch.setenv("FLLIPER_FORMHP_GGUF_CPU_ROUND", "256")
        assert K.register_ext_kernel("gguf-ggml") == K.KERNEL_EXT
        ok, said = CT.arith_selftest(tier, tokens=(1, 3))
        assert ok and "card" not in said, said
