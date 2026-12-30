# SPDX-License-Identifier: Apache-2.0
"""Drafts of DeepSeek-V4.1 that are drawn (models/deepseek_v41_markov.Draws): out of the distribution they are said to come from, by the kernel (on the host simulation) as by torch; and a temperature of 0 is the likeliest token as
ever. What a round makes of them stands in the tests of the round."""
import logging
import math
import shutil

import pytest
import torch

from flliper.srt.models import deepseek_v41_dspark as DS
from flliper.srt.models import deepseek_v41_markov as M
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")
CPU, V = torch.device("cpu"), 128


@pytest.fixture(scope="module")
def step(tmp_path_factory):
    if shutil.which("g++") is None or shutil.which("make") is None:
        pytest.skip("no compiler")
    mp = pytest.MonkeyPatch()
    mp.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path_factory.mktemp("lib")))
    yield M.Step(CPU, "sim")
    mp.undo()


# ---- the numbers
def _squares(ctr, key):
    """B. Widynski's squares32 (arXiv 2004.06278), in whole numbers without an end."""
    m = (1 << 64) - 1
    y = x = ctr * key & m
    z = y + key & m
    for add in (y, z, y):
        x = x * x + add & m
        x = (x >> 32 | x << 32) & m
    return (x * x + z & m) >> 32


def test_the_numbers_are_those_of_the_paper():
    keys = [0xC8E4FD154CE32F6D | 1, 1, (1 << 64) - 1, 0x123456789ABCDEF1]
    ctr = torch.tensor([0, 1, 2, 77, 129279, 1 << 31, 1 << 40])
    for key in keys:
        assert M.squares(ctr, torch.tensor(M._signed(key))).tolist() == [_squares(int(c), key) for c in ctr]


def test_every_draft_has_a_key_of_its_own():
    """None twice over the runs, the conversations and the places; odd, as the numbers want it."""
    keys = torch.cat([M.key_of(M._signed(0xFEDCBA9876543210), torch.tensor([c]), torch.arange(20)) for c in range(4000)])
    assert len(set(keys.tolist())) == keys.numel() and bool((keys & 1).all())


def test_the_noise_at_both_ends():
    """No number of the 2^32 makes an end that is none, and the largest noise is as rare as it has to be: about ln(2^33)."""
    g = M.gumbel(torch.tensor([0, 1, (1 << 31), (1 << 32) - 1]))
    assert bool(torch.isfinite(g).all()) and abs(float(g[0]) - 33 * math.log(2)) < 1e-3 and abs(float(g[2]) - 0.36651) < 1e-4 and -4 < float(g[3]) < -2


# ---- what comes out
def _far(counts, p):
    """How far the counts are from what the distribution ``p`` promises, in standard deviations of a chi-square (tokens that are promised less than 8 together as one)."""
    n, few = float(counts.sum()), p * counts.sum() < 8
    want, got = torch.cat([p[~few], p[few].sum()[None]]) * n, torch.cat([counts[~few], counts[few].sum()[None]]).double()
    want, got = (want[:-1], got[:-1]) if float(want[-1]) == 0 else (want, got)
    chi, free = float(((got - want) ** 2 / want.clamp_min(1e-9)).sum()), want.numel() - 1
    return (chi - free) / math.sqrt(2 * free)


def _rows(kind, g):
    if kind == "flat":
        return torch.randn(V, generator=g) * 0.5
    if kind == "steep":
        return torch.randn(V, generator=g) * 4
    row = torch.full((V,), -30.0)                                 # nearly all of it is in three tokens, one of them the very last
    row[5], row[6], row[V - 1] = 3.0, 2.0, 1.0
    return row


@pytest.mark.parametrize("heat", [0.3, 0.7, 1.0, 1.5])
@pytest.mark.parametrize("kind", ["flat", "steep", "three"])
def test_a_draft_comes_out_of_the_distribution_it_is_said_to_come_from(kind, heat):
    """What a round divides by: softmax(the sums that are kept / the temperature that is kept)."""
    g, runs = torch.Generator().manual_seed(7), 24000
    d, row = M.Draws(2, 1, V, CPU, seed=99), _rows(kind, g)
    d.of(1, heat)
    noisy = torch.cat([d.noisy(row[None].expand(1, -1), torch.tensor([1]), 0, torch.arange(k, k + 1)) for k in range(400)])
    assert torch.equal(noisy.argmax(-1)[:3], torch.cat([d.pick(row[None], torch.tensor([1]), 0) for _ in range(3)]))      # (what is counted below is what a pick does)
    keys = M.key_of(d.seed, torch.arange(runs), torch.tensor([1]))
    drawn = torch.cat([(row + heat * M.gumbel(M.squares(torch.arange(V)[None], k[:, None]))).argmax(-1) for k in keys.split(4000)])
    assert torch.equal(drawn[:400], noisy.argmax(-1))
    p = torch.softmax(d.rows[1].double() / float(d.heat[1]), -1)
    assert abs(_far(torch.bincount(drawn, minlength=V), p)) < 4.5
    assert _far(torch.bincount(drawn, minlength=V), torch.softmax(row.double() / (heat * 1.5), -1)) > 10      # (.. and the look sees another temperature)


def test_two_drafts_know_nothing_of_each_other():
    """Of one conversation one behind the other, of two in one run, and of one place in runs that follow: every pair of tokens comes as often as if each had been drawn alone."""
    row, runs, few = torch.tensor([1.0, 0.3, 0.0, -1.0] + [-40.0] * (V - 4)), 60000, 4
    p = torch.softmax(row[:few].double(), -1)
    keys = lambda draft, add=0: M.key_of(4242, torch.arange(runs) + add, torch.tensor([draft]))  # noqa: E731
    draw = lambda k: torch.cat([(row + M.gumbel(M.squares(torch.arange(V)[None], x[:, None]))).argmax(-1) for x in k.split(4000)])  # noqa: E731
    first = draw(keys(0))
    for other in (draw(keys(1)), draw(keys(5)), draw(keys(0, 1))):
        assert abs(_far(torch.bincount(first * few + other, minlength=few * few), (p[:, None] * p).flatten())) < 4.5


# ---- the kernel
@pytest.fixture(params=[torch.float32, torch.bfloat16], ids=["", "while the model is loaded"])
def _default_type(request):
    """torch's: a test's, and the model's own as the loader sets it (model_loader.utils.set_default_torch_dtype). The start asks under that one."""
    was = torch.get_default_dtype()
    torch.set_default_dtype(request.param)
    yield
    torch.set_default_dtype(was)


@pytest.mark.parametrize("own", [(torch.bfloat16, torch.float16), (torch.bfloat16, torch.bfloat16), (torch.float16, torch.float16)])
def test_the_start_s_own_check(step, own, _default_type):
    for backwards in (0, 1):
        step.lib.formhp_ds41_markov_sim_backwards(backwards)
        assert M._wrong_drawn(step, CPU, 512, own) == "" and M._wrong(step, CPU, 512, own) == ""
    step.lib.formhp_ds41_markov_sim_backwards(0)


@pytest.mark.parametrize("what", ["another temperature", "the same numbers", "the sums", "not noted", "somebody else's", "no noise", "the best stays"])
def test_the_check_sees_what_is_wrong(step, what):
    class Off(M.Step):
        def __init__(self, real):
            self.real, self.best, self.done = real, real.best, real.done

        def __call__(self, head, w1, w2, prev, out, d=None, whose=None, place=0):
            was = d.want.clone()
            if what in ("another temperature", "no noise"):
                d.want.mul_(1.3 if what == "another temperature" else 0.0)
            self.real(head, w1, w2, prev, out, d, whose, place)
            d.want.copy_(was)
            if what == "no noise":
                d.heat[whose * d.block + place] = was[whose]
            if what == "the same numbers" and place == d.block - 1:
                d.count.sub_(1)
            if what == "the sums":
                d.rows[whose * d.block + place, 17] += 1.0
            if what == "not noted":
                d.heat[whose * d.block + place] = 0.0
            if what == "somebody else's" and len(whose) < M.MOST:
                d.rows[0] = 1.0
            if what == "the best stays":
                self.best[0] = 1

    try:
        assert M._wrong_drawn(Off(step), CPU, 512) != ""
    finally:
        step.best.zero_(), step.done.zero_()


# ---- the drafter
def drafter(step, monkeypatch, seed, vocab=640):
    g = torch.Generator().manual_seed(seed)
    tables = {"mtp.2.markov_head.markov_w1.weight": (torch.randn((vocab, 256), generator=g) * 0.4).to(torch.bfloat16), "mtp.2.markov_head.markov_w2.weight": (torch.randn((vocab, 256), generator=g) * 0.4).to(torch.float16)}
    monkeypatch.setattr(M, "of", lambda w1, w2: step)
    d = object.__new__(DS.Drafter)
    d.stages, d.block, d.raw, d.keep, d.short = 3, 5, tables.__getitem__, None, False
    d.step = d._one_launch()
    d.draws = M.Draws(4, 5, vocab, CPU, seed=31)
    return d, g, list(tables.values())


def _from_what_is_kept(d, ids, talks, count):
    """Every draft is the largest of the row that lies ready of it with the noise of its run (or stands beside it by less than rounding)."""
    for c, t in enumerate(talks):
        for i in range(5):
            noisy = d.draws.noisy(d.draws.rows[t * 5 + i][None], torch.tensor([t]), i, count)[0]
            assert float(noisy.max() - noisy[ids[c, i]]) < 1e-4, (t, i)


@pytest.mark.parametrize("talks", [[0], [2], [3, 1], [0, 1, 2, 3]])
def test_the_five_drafts_of_a_run(step, monkeypatch, talks):
    """Each step begins with the token the one before has DRAWN, and what lies ready of every draft is the row it came from, by the kernel as by torch (whose product is rounded to 16 bits). Conversation 1 wants the likeliest."""
    d, g, (w1, w2) = drafter(step, monkeypatch, 5)
    n, whose = len(talks), torch.tensor(talks)
    for t, heat in ((0, 0.7), (2, 1.5), (3, 1.0)):
        d.draws.of(t, heat)
    d.draws.rows.fill_(-1.0), d.draws.heat.fill_(-1.0)
    for run in range(3):
        logits, token = torch.randn((n, 5, 640), generator=g) * 4, torch.randint(0, 640, (n,), generator=g)
        d.step, count = step, d.draws.count.clone()
        ids, near = d._chain(logits, token, whose if talks != [0] else 0)
        assert int(d.draws.count) == int(count) + 1
        rows, heat = d.draws.rows.clone(), d.draws.heat.clone()
        before = torch.cat([token[:, None], ids[:, :4]], 1)
        assert torch.equal(near, w1[before].to(torch.float16))
        for c, t in enumerate(talks):
            assert torch.allclose(rows[t * 5: t * 5 + 5], logits[c] + w1[before[c]].float() @ w2.float().T, atol=1e-3) and heat[t * 5: t * 5 + 5].tolist() == [float(d.draws.want[t])] * 5
            if t == 1:
                assert torch.equal(ids[c], rows[5:10].argmax(-1))
        others = [t for t in range(4) if t not in talks]
        assert all(bool((rows[t * 5: t * 5 + 5] == -1).all() and (heat[t * 5: t * 5 + 5] == -1).all()) for t in others)
        _from_what_is_kept(d, ids, talks, count)
        d.step = None
        d.draws.count.copy_(count)
        again, near = d._chain(logits, token, whose)
        assert int(d.draws.count) == int(count) + 1 and torch.equal(d.draws.heat, heat) and torch.equal(near, w1[torch.cat([token[:, None], again[:, :4]], 1)].to(torch.float16))
        _from_what_is_kept(d, again, talks, count)
        for c, t in enumerate(talks):                             # (the same as the kernel's as long as the tokens in front are)
            same = 1 + int((again[c] == ids[c]).to(torch.int64).cumprod(0).sum())
            assert same > 1 and torch.allclose(d.draws.rows[t * 5: t * 5 + min(same, 5)], rows[t * 5: t * 5 + min(same, 5)], atol=0.05)


def test_no_temperature_is_the_drafter_of_today(step, monkeypatch):
    """The same tokens as without all this, and whoever takes them hears that they were not drawn."""
    d, g, _tables = drafter(step, monkeypatch, 6)
    logits, token, draws = torch.randn((2, 5, 640), generator=g) * 4, torch.tensor([3, 9]), d.draws
    ids, _near = d._chain(logits, token, torch.tensor([2, 0]))
    assert not bool(draws.heat.any())
    d.draws = None
    assert torch.equal(d._chain(logits, token, torch.tensor([2, 0]))[0], ids)


@pytest.mark.parametrize("who", ["the meter", "the short list"])
def test_who_wants_the_likeliest_tokens_gets_them(step, monkeypatch, who):
    """The meter counts how often the likeliest stand, and the short list has no whole row to draw from: whatever was wanted, the drafts are not drawn and are not said to be."""
    d, g, _tables = drafter(step, monkeypatch, 8)
    logits, token, seen = torch.randn((2, 5, 640), generator=g) * 4, torch.tensor([3, 9]), []
    whose = torch.tensor([2, 0])
    d.draws.of(2, 1.5), d.draws.heat.fill_(9.0)
    if who == "the meter":
        d.keep = lambda i, row, talk, pick: seen.append(row)
    else:
        d.short = True
    ids, _near = d._chain(logits, token, whose)
    assert d.draws.heat.tolist() == [0.0] * 5 + [9.0] * 5 + [0.0] * 5 + [9.0] * 5 and int(d.draws.count) == 0
    draws, d.draws = d.draws, None
    assert torch.equal(d._chain(logits, token, whose)[0], ids) and (who != "the meter" or len(seen) == 10)
    assert float(draws.want[2]) == 1.5


# ---- the switch
def test_the_switch(monkeypatch, caplog):
    """Read when a request begins; a start with 0 has no memory for it."""
    caplog.set_level(logging.INFO)
    monkeypatch.delenv(M.ENV_DRAW, raising=False)
    d = M.draws_of(None, 4, 5, 256, CPU, (torch.bfloat16, torch.float16))
    assert isinstance(d, M.Draws) and M.MARK_DRAW in caplog.text and "right" in caplog.text
    assert M.mib(4, 5, 129280) * 2**20 == 4 * 5 * 129280 * 4 and tuple(d.rows.shape) == (20, 256) and not bool(d.want.any())
    d.of(2, 0.7)
    assert abs(float(d.want[2]) - 0.7) < 1e-6
    monkeypatch.setenv(M.ENV_DRAW, "0")
    d.of(2, 0.7)
    assert float(d.want[2]) == 0.0 and M.mib(4, 5, 129280) == 0.0 and M.draws_of(None, 4, 5, 256, CPU, (torch.bfloat16, torch.float16)) is None and "off" in caplog.text


def test_two_starts_have_other_numbers():
    assert M.Draws(1, 1, V, CPU).seed != M.Draws(1, 1, V, CPU).seed


def test_what_the_launch_does_not_take(step):
    d, w = M.Draws(4, 5, 640, CPU), torch.zeros((640, 256), dtype=torch.float16)
    a = lambda draws=d, whose=torch.tensor([1]), place=0: step(torch.zeros((1, 640)), w, w, torch.zeros(1, dtype=torch.int64), torch.zeros(1, dtype=torch.int64), draws, whose, place)  # noqa: E731
    a()
    for bad in (dict(place=5), dict(place=-1), dict(whose=torch.tensor([1, 2])), dict(whose=torch.tensor([1], dtype=torch.int32)), dict(draws=M.Draws(4, 5, 128, CPU))):
        with pytest.raises(ValueError, match=M.MARK):
            a(**bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
def test_on_the_card():
    dev = torch.device("cuda:0")
    if torch.cuda.get_device_capability(dev) < (8, 6):
        pytest.skip("no code for this card")
    assert M._wrong_drawn(M.Step(dev), dev, 129280) == ""
