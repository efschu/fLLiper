# SPDX-License-Identifier: Apache-2.0
"""A row of DeepSeek-V4.1's rounds takes the draft behind it with min(1, p / q), or says a token out of what is left of p (models/deepseek_v41_take, kernels/ops/sampling/row_taker): the text keeps the distribution its request asked
for, under every kind of parameter and whatever the drafter is worth, and the kernels do what the reference does (in Triton's interpreter: the same code as on the card)."""
import ast
import logging
import math
import os
import pathlib
import subprocess
import sys
import textwrap
import types

os.environ["TRITON_INTERPRET"] = "1"

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.kernels.ops.sampling import row_taker as RT  # noqa: E402
from flliper.srt.models import deepseek_v41_markov as M  # noqa: E402
from flliper.srt.models import deepseek_v41_take as T  # noqa: E402
from flliper.srt.speculative.formhp_row_sampler import kept  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")
CPU, V, OFF = torch.device("cpu"), 24, 1 << 30


# ---- the rule
def _p(row, temp, k, p, m):
    """The distribution a request asks for."""
    if k == 1:
        return torch.nn.functional.one_hot(row.argmax(), len(row)).double()
    w = kept(row.double(), temp, k, p, m)[0]
    return w / w.sum()


def _far(counts, p):
    """Standard deviations of a chi-square between the counts and ``p`` (what is promised less than 8 together as one)."""
    n, few = float(counts.sum()), p * counts.sum() < 8
    want, got = torch.cat([p[~few], p[few].sum()[None]]) * n, torch.cat([counts[~few], counts[few].sum()[None]]).double()
    if float(want[-1]) < 1e-9:
        assert float(got[-1]) == 0, "a token the request rules out"
        want, got = want[:-1], got[:-1]
    free = max(1, want.numel() - 1)
    return (float(((got - want) ** 2 / want.clamp_min(1e-9)).sum()) - free) / math.sqrt(2 * free)


ASKS = [(1.0, OFF, 1.0, 0.0), (0.3, OFF, 1.0, 0.0), (0.7, OFF, 0.9, 0.0), (1.5, OFF, 1.0, 0.0), (1.0, 5, 1.0, 0.0), (0.9, 14, 0.8, 0.05), (1.5, 6, 0.9, 0.0), (1.0, OFF, 1.0, 0.2)]


@pytest.mark.parametrize("drafter", ["good", "bad", "the same"])
@pytest.mark.parametrize("ask", ASKS, ids=lambda a: "/".join(str(x) if x != OFF else "-" for x in a))
def test_the_text_keeps_its_distribution(ask, drafter):
    """The token a row names, over many drafts drawn from q: as often as p says, each of them; and the draft is the one as often as sum(min(p, q))."""
    g, n = torch.Generator().manual_seed(5), 12000
    row = torch.randn(V, generator=g, dtype=torch.float32) * 1.6
    sums = {"good": row + torch.randn(V, generator=g, dtype=torch.float32) * 0.6, "bad": -row, "the same": row.clone()}[drafter]
    heat, p = ask[0], _p(row, *ask)
    q = torch.softmax(sums.double() / heat, 0)
    x = torch.multinomial(q, n, replacement=True, generator=g)
    of = lambda i, t: torch.full((n,), ask[i], dtype=t)  # noqa: E731
    u = torch.rand(2 * n, generator=g, dtype=torch.float32)
    said, _near = T.reference(row.expand(n, -1), of(0, torch.float32), of(1, torch.int32), of(2, torch.float32), of(3, torch.float32), u, torch.zeros(n, dtype=torch.int64), x, sums[None], torch.tensor([heat], dtype=torch.float32))
    assert abs(_far(torch.bincount(said, minlength=V), p)) < 4.5
    stood, hoped = float((said == x).double().mean()), float(torch.minimum(p, q).sum())
    assert abs(stood - hoped) < 4 * math.sqrt(max(hoped * (1 - hoped), 1e-4) / n)
    if drafter == "good" and ask == ASKS[0]:                       # (what the look is worth: the likeliest token compared with a draw, and a draft that is taken wherever p has it at all)
        assert _far(torch.bincount(torch.where(p[x] > 0, x, said), minlength=V), p) > 10


def test_a_draft_that_was_not_drawn_changes_nothing():
    """0 for its temperature, or no draft: the token comes out of p by the second number alone."""
    g, n = torch.Generator().manual_seed(6), 400
    row, u = torch.randn((n, V), generator=g, dtype=torch.float32), torch.rand(2 * n, generator=g, dtype=torch.float32)
    ask = [torch.full((n,), v, dtype=t) for v, t in ((0.8, torch.float32), (OFF, torch.int32), (0.95, torch.float32), (0.0, torch.float32))]
    x, sums, heats = torch.zeros(n, dtype=torch.int64), torch.randn((2, V), generator=g, dtype=torch.float32), torch.tensor([0.0, 0.7])
    a = T.reference(row, *ask, u, torch.zeros(n, dtype=torch.int64), x, sums, heats)[0]
    b = T.reference(row, *ask, u, torch.full((n,), -1), x, sums, heats)[0]
    c = T.reference(row, *ask, torch.cat([u[:n].flip(0), u[n:]]), torch.full((n,), -1), x, None, None)[0]
    assert torch.equal(a, b) and torch.equal(b, c) and not torch.equal(a, T.reference(row, *ask, u, torch.ones(n, dtype=torch.int64), x, sums, heats)[0])
    want = torch.stack([(torch.cumsum(_p(r, 0.8, OFF, 0.95, 0.0), 0) > float(v)).to(torch.int64).argmax() for r, v in zip(row, u[n:])])
    assert int((want != b).sum()) <= 1                             # (a number on the border between two)


# ---- the kernels
@pytest.mark.parametrize("vocab", [5000, 4096])
def test_the_kernels_name_what_the_reference_names(vocab):
    ok, why = T.selftest(CPU, vocab, seeds=2, take=RT.take)
    assert ok, why
    assert "of them the draft behind them" in why


@pytest.fixture
def _the_default_type_goes_back():
    was = torch.get_default_dtype()
    yield
    torch.set_default_dtype(was)


def test_the_start_asks_while_the_model_is_loaded(monkeypatch, caplog, _the_default_type_goes_back):
    """torch's default type is the model's own then, bf16, and not a test's. RED before, on the card and here: the rows the start makes up had numbers of that type, "scatter(): Expected self.dtype to be equal to src.dtype", and no draft was
    drawn in that server. The same words as on a card up to the clock."""
    caplog.set_level(logging.INFO)
    asked = T.selftest
    monkeypatch.setattr(T, "selftest", lambda _card, vocab: asked(CPU, vocab, seeds=2, take=RT.take))
    monkeypatch.setattr(T, "card_us", lambda _card, _vocab, _rows: 1.0)
    monkeypatch.delenv(T.ENV, raising=False)
    said = {}
    for of_the_model in (torch.float32, torch.bfloat16):
        torch.set_default_dtype(of_the_model)                    # (as model_loader.utils.set_default_torch_dtype)
        got = T.of("cuda:0", 4200)
        assert got is not None and got.kernels, caplog.text
        said[of_the_model] = [r.getMessage() for r in caplog.records if T.MARK in r.getMessage()][-1]
    assert said[torch.float32] == said[torch.bfloat16] and f"{T.MARK} right" in said[torch.bfloat16]


WRONG = {"the drafter's temperature": lambda *a: RT.take(*a[:9], a[9] * 0.8), "another draft's sums": lambda *a: RT.take(*a[:8], a[8].roll(1, 0), a[9]), "the numbers the other way round": lambda l, t, k, p, m, u, *a: RT.take(l, t, k, p, m, u.roll(
    len(u) // 2), *a), "drafts nobody drew": lambda *a: RT.take(*a[:9], torch.zeros_like(a[9])), "no filter": lambda l, t, k, p, m, *a: RT.take(l, t, k, torch.ones_like(p), m, *a), "the token after it": lambda *a: RT.take(*a[:7], (a[7] + 1) % a[0].shape[1],
                                                                                                                                                                                                                             *a[8:])}


@pytest.mark.parametrize("what", sorted(WRONG))
def test_the_check_at_the_start_sees_what_is_wrong(what):
    ok, why = T.selftest(CPU, 4200, seeds=2, take=WRONG[what])
    assert not ok and "the reference" in why, why


def test_next_to_nothing_left_is_no_reason_to_turn_a_draft_down():
    """p and q the same but for rounding: whatever the numbers are, the draft stands; and what is a token's certain place in p is never lost."""
    row = torch.zeros((3, 4200), dtype=torch.float32)
    row[:, 7], row[:, 4100] = 9.0, 8.0
    sums = row[:1] + 1e-7
    ask = [torch.full((3,), v, dtype=t) for v, t in ((1.0, torch.float32), (OFF, torch.int32), (1.0, torch.float32), (0.0, torch.float32))]
    x, one = torch.tensor([7, 4100, 11]), 1.0 - 2.0 ** -24
    for take in (RT.take, lambda *a: T.reference(*a)[0]):
        assert torch.equal(take(row, *ask, torch.full((6,), one, dtype=torch.float32), torch.zeros(3, dtype=torch.int64), x, sums, torch.ones(1)), x)


def test_what_it_refuses():
    row, ask = torch.zeros((2, 4200)), [torch.full((2,), v, dtype=t) for v, t in ((1.0, torch.float32), (OFF, torch.int32), (1.0, torch.float32), (0.0, torch.float32))]
    good = dict(u=torch.rand(4), at=torch.zeros(2, dtype=torch.int64), token=torch.zeros(2, dtype=torch.int64), sums=torch.zeros((1, 4200)), heats=torch.ones(1))
    RT.take(row, *ask, *good.values())
    for bad in (dict(at=torch.zeros(2, dtype=torch.int32)), dict(sums=torch.zeros((1, 4096))), dict(token=torch.zeros(3, dtype=torch.int64)), dict(heats=torch.ones(1, dtype=torch.float64)), dict(u=torch.rand(2))):
        with pytest.raises(ValueError):
            RT.take(row, *ask, *{**good, **bad}.values())


_COMPILE = textwrap.dedent(
    """
    import contextlib, torch, triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from flliper.kernels.ops.sampling import row_sampler as K, row_taker as RT
    from flliper.test import triton_compile_check as tcc
    K.fits = lambda l: None
    names, out, n, v = ("_sums_max_kernel", "_sums_mass_kernel", "_left_kernel", "_take_kernel"), [], 12, 129280
    with contextlib.ExitStack() as st:
        recs = [st.enter_context(tcc.capture(m, x)) for m, x in [(RT, x) for x in names] + [(K, x) for x in ("_chunk_max_kernel", "_row_cut_kernel", "_chunk_mass_kernel")]]
        i64 = torch.zeros(n, dtype=torch.int64)
        RT.take(torch.empty(n, v), torch.ones(n), torch.ones(n, dtype=torch.int32), torch.ones(n), torch.zeros(n), torch.zeros(2 * n), i64, i64, torch.empty(20, v), torch.ones(20))
    for x, rec in zip(names, recs):
        for ln in rec:
            sig, cx, attrs, opts, key = tcc._signature(ln)
            ptx = triton.compile(ASTSource(fn=ln.fn, signature=sig, constexprs=cx, attrs=attrs), target=GPUTarget("cuda", 120, 32), options=opts).asm["ptx"]
            out.append((x, "__local_depot" in ptx, ptx.count("ld.global") > 0))
    print("RES", out)
    """
)


def test_every_launch_compiles_for_the_5090_without_spilling():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(pathlib.Path(RT.__file__).resolve().parents[4]))
    p = subprocess.run([sys.executable, "-c", _COMPILE], env=env, capture_output=True, text=True, timeout=1800)
    line = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert line, p.stdout[-1500:] + p.stderr[-2500:]
    got = ast.literal_eval(line[0][4:])
    assert len(got) == 4 and all(not depot and loads for _x, depot, loads in got), got


# ---- who asks
def test_the_taker_reads_the_requests_a_row_each(monkeypatch):
    """By the names the sampler's own list has; a server that draws no drafts has none behind any row."""
    seen, real = [], T.reference
    monkeypatch.setattr(T, "reference", lambda *a: seen.append(a) or real(*a))
    row = torch.randn((3, V), generator=torch.Generator().manual_seed(1), dtype=torch.float32)
    info = types.SimpleNamespace(temperatures=torch.tensor([[1.0], [0.5], [1.0]]), top_ks=torch.tensor([OFF, OFF, 1]), top_ps=torch.tensor([1.0, 0.9, 1.0]), min_ps=torch.zeros(3))
    d = M.Draws(2, 5, V, CPU)
    d.heat[:], at = 1.0, torch.tensor([3, -1, -1])
    said = T.Taker(False)(row, info, at, torch.tensor([4, 0, 0]), d)
    assert said.dtype == torch.int64 and int(said[2]) == int(row[2].argmax()) and seen[0][7].tolist() == [4, 0, 0] and seen[0][6].tolist() == [3, -1, -1] and seen[0][8] is d.rows and tuple(seen[0][5].shape) == (6,)
    said = T.Taker(False)(row, info, at, torch.tensor([4, 0, 0]), None)
    assert seen[1][6].tolist() == [-1] * 3 and int(said[2]) == int(row[2].argmax())


def test_the_switch(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.delenv(T.ENV, raising=False)
    assert T.on() and T.of(CPU, V).kernels is False
    monkeypatch.setenv(T.ENV, "0")
    assert not T.on() and T.of(CPU, V) is None and f"{T.MARK} off" in caplog.text


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
def test_on_the_card():
    ok, why = T.selftest(torch.device("cuda:0"), 129280)
    assert ok, why
