# SPDX-License-Identifier: Apache-2.0
"""One step of the drafter's head of DeepSeek-V4.1 in one launch (models/deepseek_v41_markov, layers/moe/formhp_csrc/formhp_ds41_markov.cuh), on the host simulation: the kernel's own text, a block as 128 threads."""
import shutil

import pytest
import torch

from flliper.srt.models import deepseek_v41_dspark as DS
from flliper.srt.models import deepseek_v41_markov as M
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def step(tmp_path_factory):
    if shutil.which("g++") is None or shutil.which("make") is None:
        pytest.skip("no compiler")
    mp = pytest.MonkeyPatch()
    mp.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path_factory.mktemp("lib")))
    yield M.Step(CPU, "sim")
    mp.undo()


def test_its_own_check(step):
    """What a start asks of the card, here of the simulation: the blocks one way and the other, the last of them hands on the answer whichever it is."""
    for backwards in (0, 1):
        step.lib.formhp_ds41_markov_sim_backwards(backwards)
        assert M._wrong(step, CPU, 512) == ""


def test_the_check_reads_tables_like_the_drafter_s_own(step):
    """There is a kernel for every pair of number formats: the one that will be used is among those that are looked at."""
    seen = []

    class Seen(M.Step):
        def __init__(self, real):
            self.real, self.best, self.done = real, real.best, real.done

        def __call__(self, head, w1, w2, prev, out):
            seen.append((w1.dtype, w2.dtype)), self.real(head, w1, w2, prev, out)

    for own in ((torch.bfloat16, torch.bfloat16), (torch.float16, torch.float16), (torch.bfloat16, torch.float16)):
        del seen[:]
        assert M._wrong(Seen(step), CPU, 256, own) == "" and seen.count(own) >= 8 and seen[0] == own


@pytest.mark.parametrize("what", ["the largest is not kept", "the counter stays", "the best stays", "of two the last", "a sign"])
def test_the_check_sees_what_is_wrong(step, what):
    class Off(M.Step):
        def __init__(self, real):
            self.real, self.best, self.done, self.n = real, real.best, real.done, 0

        def __call__(self, head, w1, w2, prev, out):
            self.real(head.abs() if what == "a sign" else head, w1, w2, prev, out)
            if what == "the largest is not kept" and len(out) == 3:
                out[1] = (out[1] + 1) % head.shape[1]
            if what == "the counter stays":
                self.done.fill_(1)
            if what == "the best stays":
                self.best[0] = 1
            if what == "of two the last" and float(head.max()) == 1e4:
                out[0] = head.shape[1] - 100

    try:
        assert M._wrong(Off(step), CPU, 512) != ""
    finally:
        step.best.zero_(), step.done.zero_()


def whole(logits, token, w1, w2):
    """The drafter's five steps by torch, sums in fp32: (tokens [n, block], how far the second best is behind the best at the least)."""
    out, apart = [token], 1e9
    for i in range(logits.shape[1]):
        row = logits[:, i] + w1[out[-1]].float() @ w2.float().T
        two = row.topk(2).values
        apart = min(apart, float((two[:, 0] - two[:, 1]).min()))
        out.append(row.argmax(-1))
    return torch.stack(out[1:], 1), apart


def head(monkeypatch, step, V, seed):
    g = torch.Generator().manual_seed(seed)
    tables = {"mtp.2.markov_head.markov_w1.weight": (torch.randn((V, 256), generator=g) * 0.4).to(torch.bfloat16), "mtp.2.markov_head.markov_w2.weight": (torch.randn((V, 256), generator=g) * 0.4).to(torch.float16)}
    monkeypatch.setattr(M, "of", lambda w1, w2: step)
    d = object.__new__(DS.Drafter)
    d.stages, d.block, d.raw, d.keep, d.short = 3, 5, tables.__getitem__, None, False
    d.step = d._one_launch()
    return d, g, list(tables.values())


@pytest.mark.parametrize("n", [1, 2, 4])
def test_the_five_drafts_are_the_ones_of_torch(step, monkeypatch, n):
    """Each step begins with the token the one before has named; the rows the confidence head reads are those of the tokens in front."""
    V = 640
    for seed in range(4):
        d, g, (w1, w2) = head(monkeypatch, step, V, seed)
        logits, token = torch.randn((n, 5, V), generator=g) * 6, torch.randint(0, V, (n,), generator=g)
        want, apart = whole(logits, token, w1, w2)
        assert apart > 1e-3
        ids, near = d._chain(logits, token, 0)
        assert torch.equal(ids, want) and ids.shape == (n, 5) and torch.equal(near, w1[torch.cat([token[:, None], want[:, :4]], 1)].to(torch.float16)) and near.dtype == torch.float16
        d.step = None
        ids, before = d._chain(logits, token, 0)
        assert torch.equal(ids, want) and torch.equal(before, near)


def test_who_looks_at_the_rows_or_wants_the_short_list_has_torch_s_launches(step, monkeypatch):
    """The meter keeps every row the drafts are picked from, and the kernel writes none."""
    d, g, (w1, w2) = head(monkeypatch, step, 640, 9)
    logits, token = torch.randn((1, 5, 640), generator=g) * 6, torch.tensor([3])
    asked, rows = [], []
    d.step = lambda *a: asked.append(1) or step(*a)
    want, _apart = whole(logits, token, w1, w2)
    d.keep = lambda i, row, talk, pick: rows.append(row)
    assert torch.equal(d._chain(logits, token, 0)[0], want) and len(rows) == 5 and not asked
    d.keep, d.short = None, True
    d._chain(logits, token, 0)
    assert not asked
    d.short = False
    assert torch.equal(d._chain(logits, token, 0)[0], want) and len(asked) == 5
    many, tokens = logits.expand(M.MOST + 1, -1, -1), token.expand(M.MOST + 1)          # more conversations than a launch takes
    assert torch.equal(d._chain(many, tokens, 0)[0], want.expand(M.MOST + 1, -1)) and len(asked) == 5


def test_what_it_does_not_take(step, monkeypatch, caplog):
    w = lambda V=640, R=256, t=torch.float16: torch.zeros((V, R), dtype=t)  # noqa: E731
    assert M.Step.takes(w(), w(t=torch.bfloat16)) and not M.Step.takes(w(), w(V=512)) and not M.Step.takes(w(V=600), w(V=600)) and not M.Step.takes(w(R=128), w(R=128)) and not M.Step.takes(w(t=torch.float32), w())
    for bad in (dict(head=torch.zeros((1, 512))), dict(head=torch.zeros((1, 640), dtype=torch.float16)), dict(out=torch.zeros(1, dtype=torch.int32)), dict(prev=torch.zeros(5, dtype=torch.int64), out=torch.zeros(5, dtype=torch.int64), head=torch.zeros((5, 640)))):
        a = dict(head=torch.zeros((1, 640)), w1=w(), w2=w(), prev=torch.zeros(1, dtype=torch.int64), out=torch.zeros(1, dtype=torch.int64))
        with pytest.raises(ValueError, match=M.MARK):
            step(**{**a, **bad})
    monkeypatch.setenv(M.ENV, "0")
    assert M.of(w(), w()) is None and not M.on()
    monkeypatch.delenv(M.ENV)
    assert M.on() and M.of(w(), w()) is None                      # (no card)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
def test_on_the_card():
    dev = torch.device("cuda:0")
    if torch.cuda.get_device_capability(dev) < (8, 6):
        pytest.skip("no code for this card")
    assert M._wrong(M.Step(dev), dev, 129280) == ""
