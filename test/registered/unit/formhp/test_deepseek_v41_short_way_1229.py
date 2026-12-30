"""Between the drafter's word and the launch of the next round the card waits for the host. What the host does there got shorter, and is gone through once while the drafter runs (deepseek_v41_ahead.Ahead._once_more): the same words, the
same widths, the same recordings as before, and nothing of the rehearsal reaches a round."""
import logging
import math
import random
import types

import numpy as np
import pytest
import torch
from test_deepseek_v41_ahead_1227 import Judge, Served, _nobody_owes_the_next_test_a_row, played, text_of, toy  # noqa: F401
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_ahead as A
from flliper.srt.models import deepseek_v41_server as S
from flliper.srt.models import deepseek_v41_step as ST
from flliper.srt.models import deepseek_v41_widths as W

M = S.DeepseekV41ForCausalLM


def words_before(R, P, wide, block, parts, number, drawn=()):
    """A round's words, one after the other."""
    to = np.full(4 * R + 2 * P + 1, -7, np.int64)
    n, talk, at, first = sum(len(t) for _w, _a, t in parts), parts[0][0], parts[0][1], len(parts[0][2]) if len(parts) == 1 else wide
    to[:n] = [t for _w, _a, tokens in parts for t in tokens]
    to[R: 2 * R] = [a + i for _w, a, tokens in parts for i in range(len(tokens))] + [at + min(first + i, wide) for i in range(R - n)]
    to[2 * R: 2 * R + P] = [len(t) for _w, _a, t in parts] + [0] * (P - len(parts))
    to[2 * R + P: 3 * R + P] = [w for w, _a, tokens in parts for _ in tokens] + [talk] * (R - n)
    rows = [sum(len(t) for _w, _a, t in parts[:i]) for i in range(len(parts))]
    to[3 * R + P: 3 * R + 2 * P] = rows + [0] * (P - len(parts))
    to[3 * R + 2 * P: 4 * R + 2 * P] = -1
    for (w, _a, tokens), row, k in zip(parts, rows, drawn):
        for j in range(min(k, len(tokens) - 1)):
            to[3 * R + 2 * P + row + j] = w * block + j
    to[-1] = number
    return to


@pytest.mark.parametrize("P,R,wide", [(1, 16, 16), (4, 24, 16), (4, 16, 6)])
def test_the_words_of_a_round(P, R, wide):
    """1 000 rounds of every kind, each kind several times (the second time out of what is kept), into words that have others in them. MUTANT (the places of the kept form are not counted anew): red."""
    g, block = random.Random(R + P), 5
    me = types.SimpleNamespace(fixed=types.SimpleNamespace(most=R, talks=P, wide=wide), drafter=types.SimpleNamespace(block=block), round_words=torch.zeros(4 * R + 2 * P + 1))
    S.word_form.cache_clear()
    to = np.full(4 * R + 2 * P + 1, 99, np.int64)
    for number in range(1000):
        talks = g.sample(range(P), g.randint(1, P))
        most = R // len(talks)
        parts = [(w, g.randrange(1 << 19), [g.randrange(129280) for _ in range(g.randint(1, min(wide, most, 5 if g.random() < 0.7 else 99)))]) for w in talks]
        drawn = [] if g.random() < 0.3 else [g.randint(0, block) for _ in parts]
        n = sum(len(t) for _w, _a, t in parts)
        got = M.words_of(me, parts, number, to, drawn)
        want = words_before(R, P, wide, block, parts, number, drawn)
        assert got is to and got[:n].tolist() == want[:n].tolist() and got[R:].tolist() == want[R:].tolist(), (parts, drawn)
    assert S.word_form.cache_info().hits > 100
    with pytest.raises(ValueError):
        M.words_of(me, [(0, 5, list(range(R + 1)))], 1, to)


def grown_before(s, cost):
    """:func:`deepseek_v41_widths.grow` of one conversation as several have it: every step asks for all larger sizes anew."""
    sizes, N = sorted(cost), 1
    while True:
        bigger = [k for k in sizes if k > N]
        ahead = W._ahead([s], [1.0], bigger[-1] - N) if bigger else []
        rates = [(s.stands + ahead[k - N - 1]) / cost[k] for k in bigger if k - N <= len(ahead)]
        if not rates or max(rates) <= s.stands / cost[N]:
            return [s.n]
        for _ in range(bigger[0] - N):
            s.take()
        N = bigger[0]


def test_the_width_of_one_conversation():
    """5 000 proposals, drawn and not, with and without a text that goes on behind them: the same width, and the same tokens hoped for."""
    g, wide = random.Random(4), set()
    for _ in range(5000):
        a, b, sizes, q = g.uniform(5, 20), g.uniform(0.2, 3), [1, 2, 3, 4, 6, 8, 12, 16][: g.randint(1, 8)], g.choice((0.02, 0.1, 0.4, 1))
        sure, guess, more = ([g.random() ** q for _ in range(k)] for k in (g.randint(0, 5), 5, g.randint(0, 11)))
        drawn, text = g.choice((0, len(sure))), g.random() < 0.6
        both = [W.Said(sure, drawn, guess, (lambda: sure + more) if text else None) if drawn else W.Said(sure + (more if text else [])) for _ in range(2)]
        cost = {k: (a + b * k) * (g.uniform(0.8, 1.25) if g.random() < 0.5 else 1.0) for k in sizes}      # (by a straight line the next size tells as much as all larger ones)
        got, want = W.grow([both[0]], cost, [1.0]), grown_before(both[1], cost)
        assert got == want and both[0].stands == both[1].stands and both[0].p == both[1].p
        wide.add(got[0])
    assert wide == {1, 2, 3, 4, 6, 8, 12, 16}


def test_the_price_line_is_the_price():
    p, g = S.Pace([1, 2, 3, 4, 6, 8]), random.Random(1)
    for _ in range(300):
        n = g.choice(p.sizes)
        p.took(n, 12.0 + n * g.uniform(0.8, 1.4))
        fresh, sure = S.Pace(p.sizes), [g.random() ** 0.3 for _ in range(g.randint(0, 7))]
        fresh.sums = list(p.sums)
        least, per = fresh.line()                            # (as worked out anew, whatever was asked for in between)
        assert all(p.ms(n) == least + per * n for n in range(1, 25))
        hoped = [1.0 + sum(math.prod(sure[: i + 1]) for i in range(n - 1)) for n in range(1, len(sure) + 2)]
        best = max((hoped[n - 1] / p.ms(n), -n) for n in p.sizes if n <= len(hoped))
        got = p.best(sure)
        assert got[0] == pytest.approx(best[0]) and got[2] == pytest.approx(hoped[got[1] - 1]) and got[2] / p.ms(got[1]) == got[0]


@pytest.mark.parametrize("talks,ctx", [(1, 1 << 20), (4, 1 << 20), (1, 65536), (4, 65536), (1, 4096)])
def test_a_round_s_recording(talks, ctx):
    me = types.SimpleNamespace(fixed=types.SimpleNamespace(ctx=ctx, talks=talks, wide=16, most=24, reads=128))
    rungs = M.decode_graph_rungs(me)
    widths = sorted({r // S.RUNG for r in rungs})
    assert widths == list(S.contexts(me.fixed)) and widths[-1] == ctx
    for at in (0, 5, 4000, 8191, 8192, 65530, 65535, 65536, 262143, 262144, 999_999):
        for n in (1, 2, 6, 16):
            assert M.rung_of(me, at, n) == next((w for w in widths if at + n <= w), widths[-1]) * S.RUNG + n
    assert talks == 1 or M.rung_of(me, 7, 12, True) == ctx * S.RUNG + S.APART + 12


def test_the_mapped_tokens_of_a_round():
    """From a list as from a tensor; a token of an image is behind the map."""
    e = types.SimpleNamespace(n=3, pad=77, map=torch.arange(1000, 1100))
    e.mapped = types.MethodType(D.Engram.mapped, e)
    me = types.SimpleNamespace(text=types.SimpleNamespace(engram=e))
    for before, ids in ((None, [3]), (torch.tensor([5, 6]), [1, 2, 99]), (torch.tensor([5, 6]), [4, 100, 7])):
        want = ([77, 77] if before is None else before.tolist()) + [1000 + t if t < 100 else D.DEAD for t in ids]
        for tokens in (ids, torch.tensor(ids)):
            got = ST.Fixed.gram(me, before, tokens)
            assert got.dtype == torch.int64 and got.tolist() == want
    assert ST.Fixed.gram(types.SimpleNamespace(text=types.SimpleNamespace(engram=None)), None, [1]) is None


def answered(toy, monkeypatch, seed=1, n=70, hot=False, harm=None, off=False):
    """An answer, and the words of every round that went out for it."""
    if off:
        monkeypatch.setenv(A.ENV_AGAIN, "0")
    monkeypatch.setattr(S.Pace, "took", lambda self, n, ms: None)                                # (a round's width goes by the clock: here by the line it begins with)
    x, sent, gone = Served(toy, seed, 0.8, hot, True, True), [], []
    a, send, more = x.ahead, x.ahead._send, x.ahead._once_more
    a._send = lambda k: (sent.append((a._words[:k].tolist(), a._words[x.s.fixed.most:].tolist())), send(k))[1]          # (ids no row has are whatever lay there)

    def once(on):
        was = a._words.copy(), None if a._rows is None else a._rows.copy(), x.s.fixed.number, dict(x.s.stats), x.s.draft_lost, [(w.token, w.at, w.ids, w.sure, w.drawn, list(w.guess)) for w in on]
        spare = a._spare
        more(on)
        now = a._words, a._rows, x.s.fixed.number, x.s.stats, x.s.draft_lost, [(w.token, w.at, w.ids, w.sure, w.drawn, list(w.guess)) for w in on]
        assert np.array_equal(was[0], now[0]) and (was[1] is None or np.array_equal(was[1], now[1], equal_nan=was[1].dtype.kind == "f")) and was[2:] == tuple(now[2:]), "it wrote what a round reads"
        gone.append(a._spare is not None and (spare is None or a._spare is spare))

    a._once_more = once
    if harm is not None:
        harm(x)
    ids = text_of(40, seed)
    x.answer(ids, n + 1)
    st, token = x.prompt(ids)
    judge = Judge(x, ids)
    judge.says(token)
    a.begin(st, x)
    said = [token]
    for i in range(n):
        token = a.token(40 + i, token)
        judge.says(token)
        said.append(token)
    a.land()
    return said, sent, gone, a


@played
@pytest.mark.parametrize("hot", [False, True])
def test_the_rehearsal_leaves_nothing_behind(toy, monkeypatch, hot):  # noqa: F811
    """The same rounds, word for word, with it and without; and in front of a round nothing of what the round reads has changed. MUTANT (the words of the rehearsal go where the round's do): red."""
    with monkeypatch.context() as mp:
        said, sent, gone, a = answered(toy, mp, hot=hot)
    with monkeypatch.context() as mp:
        plain, sent_plain, none, _ = answered(toy, mp, hot=hot, off=True)
    assert said == plain and sent == sent_plain and len(sent) > 15
    assert len(gone) > 15 and all(gone) and a.again and not any(none), "it was gone through in front of every round, or of none"


@played
def test_a_step_that_fails_in_the_rehearsal_costs_nothing(toy, monkeypatch, caplog):  # noqa: F811
    def harm(x):
        monkeypatch.setattr(x.s, "widths_for", lambda *a: 1 / 0)

    with caplog.at_level(logging.WARNING), monkeypatch.context() as mp:
        said, sent, _gone, a = answered(toy, mp, harm=harm)
    assert len(said) == 71 and not a.again and sum("not gone through beforehand" in r.message for r in caplog.records) == 1


def test_a_recording_s_name_is_made_once():
    """... and a round that takes another order than its name says is counted under that one."""
    from flliper.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner as R

    made = []
    me = types.SimpleNamespace(num_tokens_per_bs=1, _round_keys=None, _capture_graph_size=lambda bs, num_tokens: bs, _make_graph_key=lambda *a: (made.append(a), types.SimpleNamespace(a=a))[1], _clock_graph_key=lambda k: ("clock", k))
    one, two = R.round_key(me, 131), R.round_key(me, 132)
    assert R.round_key(me, 131) is one and one[1] == ("clock", one[0]) and [a[2] for a in made] == ["ctx131", "ctx132"] and one[0] is not two[0]
