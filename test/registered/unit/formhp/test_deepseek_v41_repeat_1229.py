# SPDX-License-Identifier: Apache-2.0
"""Rounds of DeepSeek-V4.1 with proposals out of the conversation's own text behind the drafter's (models/deepseek_v41_repeat; the library itself: test_formhp_text_repeat_1229)."""
import logging
import re
import types

import numpy as np
import pytest
import test_deepseek_v41_ahead_1227 as T
import torch
from test_deepseek_v41_ahead_1227 import Served, text_of
from test_deepseek_v41_keep_1227 import toy  # noqa: F401
from test_deepseek_v41_places_1228 import many, world  # noqa: F401
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401

from flliper.srt.models import deepseek_v41_repeat as R
from flliper.srt.models import deepseek_v41_server as S
from flliper.srt.models import deepseek_v41_tables as TB
from flliper.srt.speculative import formhp_text_repeat as TR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


class Known:
    """The library's stand-in: it knows the answer, tells the end of what it says wrong now and then, and holds the text it is given against the real one whenever it is asked."""

    def __init__(self, vocab):
        self.text, self.told, self.ties = [], [], 0

    def __len__(self):
        return len(self.text)

    def become(self, tokens):
        self.text = [int(t) for t in tokens]

    def append(self, tokens):
        self.text += [int(t) for t in tokens]

    def cut(self, n):
        assert n <= len(self.text)
        del self.text[n:]

    def _at(self, known):
        """Where the text ends, held against the answer. None = behind the last token that is asked for."""
        at = len(self.text)
        if at >= len(self.real):
            return None
        assert self.text == self.real[:at], at
        if known != self.real[at]:                               # (two tokens as likely as each other: whether they were, T.Judge says)
            self.ties, self.real = self.ties + 1, self.again(self.real[:at] + [known])
        return at

    def _wrong(self, at, more):
        if at % 3 == 0 and more:
            more[-1] = (more[-1] + 1) % T.VOCAB
        return more

    #: at every such place the text goes on behind the known token as well
    every = 0

    def follow(self, more, want):
        assert len(more) == 1
        at = self._at(more[0]) if self.every else None
        if at is None or at % self.every:
            return [], 0
        got = self._wrong(at, self.real[at + 1: at + 1 + want])
        return got, 20 if got else 0

    def alone(self, got, match, ids, sure):
        assert match == 20
        return got, [0.9995] * len(got)

    def passed(self, match):
        assert match == 20

    def extend(self, known, ids, sure, most):
        at = self._at(known)
        if at is None:
            return ids, sure, 0
        more = self._wrong(at, self.real[at + 1 + len(ids): at + 1 + most])
        return ids + more, ([0.999] * len(ids) if not self.every else list(sure)) + [0.999] * len(more), 20 if more else 0

    def heard(self, match, n, k):
        assert match == 20 and 0 <= k <= n and n >= 1
        self.told.append((n, k))


@pytest.fixture
def known(monkeypatch):
    monkeypatch.setattr(TR, "Repeats", Known), monkeypatch.setattr(T, "WIDE", 8), monkeypatch.delenv(TR.ENV, raising=False)


@pytest.mark.parametrize("seed,right,first_said,every", [(0, 1.0, True, 0), (1, 0.95, False, 0), (2, 0.8, True, 0), (3, 1.0, False, 0), (4, 0.2, True, 1), (5, 0.0, False, 2), (6, 0.8, True, 3)])
def test_the_text_goes_on_behind_the_drafter(toy, known, monkeypatch, caplog, seed, right, first_said, every):  # noqa: F811
    """The same answer; rounds of eight tokens among those the server has; the library is told what stood of its own, and hears of nothing where a proposal of the drafter fell. An answer that stands still for another's prompt goes
    on with its text. ``every``: at every so many places the text's own tokens are there to be a round's only ones, whatever the drafter says."""
    monkeypatch.setattr(Known, "every", every)
    x, n = Served(toy, seed, right=right), 160
    ids = text_of(31, seed)
    out = x.answer(ids, n)
    texts = x.ahead.texts = R.Texts(T.VOCAB, 1)
    rep = texts.held[0].rep
    rep.real, rep.again = ids + out, lambda got: got + x.answer(got, len(ids) + n - len(got))
    st, first = x.prompt(ids)
    judge = T.Judge(x, ids)
    judge.says(first)
    said = [first]
    x.conversation = lambda i: ("a request", ids, said if first_said else [])
    x.ahead.begin(st, x)
    with caplog.at_level(logging.INFO, R.__name__):
        stood_still = False
        for i in range(n - 1):
            if i >= 70 and not stood_still and len(ids) + i == x.ahead.now.at + len(x.ahead.now.said):
                x.ahead.land()                                   # (another's prompt)
                x.ahead.begin(st, x)
                stood_still = True
            said.append(x.ahead.token(len(ids) + i, said[-1]))
            judge.says(said[-1])
        x.ahead.land()
    assert ids + said == rep.real[: len(ids) + n] and rep.ties <= judge.ties
    assert rep.told and sum(k for _n, k in rep.told) > 0 and x.s.pace._of(8)[2][0] > 3
    lines = [r.getMessage() for r in caplog.records if "DS41 text:" in r.getMessage()]
    assert stood_still and len(lines) == 2 and all("of them asked it to go on" in line for line in lines), lines
    alone = [int(re.search(r"(\d+) had it in their place", line)[1]) for line in lines]
    assert (min(alone) >= 2 if every else alone == [0, 0]) and (not every or any(n == 7 for n, _k in rep.told)), (alone, rep.told)
    assert right > 0 or not every or x.s.stats["tokens"] / x.s.stats["rounds"] > 2, x.s.stats        # (the drafter alone would have one a round)
    texts.pool.shutdown()


def test_a_round_without_room_for_the_text_says_so(toy, known, monkeypatch):  # noqa: F811
    """Rounds of six at the most by their times, and the text ready behind the drafter's five: its class hears that it was passed over, once a round, and nothing else."""
    x = Served(toy, 3, right=1.0)
    ids = text_of(30, 11)
    texts = x.ahead.texts = R.Texts(T.VOCAB, 1)
    rep, passed = texts.held[0].rep, []
    rep.real = ids + x.answer(ids, 70)
    monkeypatch.setattr(rep, "passed", passed.append, raising=False)
    ms = x.s.pace.ms
    monkeypatch.setattr(x.s.pace, "ms", lambda n: 1e6 if n > 6 else ms(n))
    st, first = x.prompt(ids)
    x.conversation = lambda i: ("a request", ids, [first])
    x.ahead.begin(st, x)
    said = [first]
    for _ in range(60):
        said.append(x.ahead.token(len(ids) + len(said) - 1, said[-1]))
    x.ahead.land(), texts.pool.shutdown()
    assert ids + said == rep.real[: len(ids) + len(said)] and not rep.told and len(passed) >= 5 and set(passed) == {20}


def test_a_token_other_than_the_one_named(toy, known):  # noqa: F811
    """The scheduler goes on from another token than the round has named: what is on its way is dropped, and the text is what stands."""
    x = Served(toy, 5, right=1.0)
    ids = text_of(30, 9)
    out = x.answer(ids, 60)
    texts = x.ahead.texts = R.Texts(T.VOCAB, 1)
    rep = texts.held[0].rep
    rep.real = ids + out
    st, first = x.prompt(ids)
    x.conversation = lambda i: ("a request", ids, [first])
    x.ahead.begin(st, x)
    said = [first]
    while len(said) < 25 or len(ids) + len(said) - 1 != x.ahead.now.at + len(x.ahead.now.said):
        said.append(x.ahead.token(len(ids) + len(said) - 1, said[-1]))
    assert said == out[: len(said)]
    said[-1] = (said[-1] + 1) % T.VOCAB
    rep.real = ids + said + x.answer(ids + said, 40)
    for _ in range(39):
        said.append(x.ahead.token(len(ids) + len(said) - 1, said[-1]))
    assert ids + said == rep.real[: len(ids) + len(said)] and x.ahead.dropped == 1 and rep.told
    x.ahead.land(), texts.pool.shutdown()


def test_several_conversations_have_a_text_each(many, known, monkeypatch):  # noqa: F811
    """Three at once, and their next questions: whoever is asked holds the text of its own conversation, in whichever place that is; what they are answered is what each of them gets alone (the server in small sees to that)."""
    # (memory comes 64 tokens at a time here, not 32. Four rounds of eight in front of its end a conversation counts as short of it: with chunks no longer than that it does so one token behind every chunk's end, if no round of it is under
    # way, and an answer is made to wait. Chunks are 32 768 tokens on a card)
    monkeypatch.setattr(TB, "CHUNK", 64)
    x = many(talks=3, right=1.0)
    texts = x.ahead.texts = R.Texts(T.VOCAB, 3)
    asked = {t: 0 for t in range(3)}

    def extend(rep, talk, known, ids, sure, most):
        r, of, at = next(r for r in x.sched.running_batch.reqs if r.talk == talk), x.oracle.of[talk], len(rep.text)
        prompt = list(r.origin_input_ids)
        assert rep.text[: len(prompt)] == prompt and all(rep.text[p] == of[p] for p in range(len(prompt), at)) and known == of[at], (talk, at)
        asked[talk] += 1
        more = [of[p] for p in range(at + 1 + len(ids), at + 1 + most) if p in of]
        return ids + more, [0.999] * (len(ids) + len(more)), 20 if more else 0

    for t, h in texts.held.items():
        h.rep.extend = lambda *a, rep=h.rep, t=t: extend(rep, t, *a)
    x.conversation = lambda i: (lambda r: (r.rid, r.origin_input_ids, r.output_ids))(x.sched.running_batch.reqs[i])
    talks = [text_of(40 + 30 * i, i) for i in range(3)]
    for turn in range(3):
        rs = [x.asks(t, 14 + 9 * i) for i, t in enumerate(talks)]
        x.answers()
        talks = [list(r.origin_input_ids) + list(r.output_ids) + text_of(5, 10 * turn + i) for i, r in enumerate(rs)]
    assert all(n > 3 for n in asked.values()) and sum(len(h.rep.told) for h in texts.held.values()) > 0, asked
    texts.pool.shutdown()


def test_the_text_that_is_kept(monkeypatch):
    """With the library: a prompt is taken in beside the rounds, what stood meanwhile comes behind it; back to an earlier place; tokens nobody told of end it until the next answer."""
    monkeypatch.delenv(TR.ENV, raising=False)
    texts, code = R.Texts(1000, 2), list(range(100, 140))
    prompt = [5, 6, 7, *code, 8, 9]
    hold, real = [], texts.pool.submit
    monkeypatch.setattr(texts.pool, "submit", lambda fn: hold.append(fn) or types.SimpleNamespace(done=lambda: False, cancel=lambda: None))
    texts.begin(0, "r", prompt, [100])
    h = texts.held[0]
    texts.goes_on(0, len(prompt))                                # (its first round begins with the token it has said)
    drafts, sure = [101, 102, 103, 104, 105], [0.99] * 5

    def extend(talk, known, ids, sure, most, worth=lambda how: 1.0):
        texts.look(talk, known, most)
        got = texts.choose(talk, known, ids, sure, most, worth)
        assert got[2] == len(ids) or got[2] == 0 < got[3]
        return got[0], got[1], got[3]

    assert extend(0, 100, drafts, sure, 7) == (drafts, sure, 0)  # it is not in yet
    texts.stood(0, len(prompt), [100, 101, 102])
    h.job = real(hold[0])
    h.job.result()
    ids, how, match = extend(0, 103, [104, 105, 106, 107, 108], sure, 7)
    assert ids == [104, 105, 106, 107, 108, 109, 110] and len(how) == 7 and match >= 9 and len(h.rep) == len(prompt) + 3
    texts.goes_on(0, len(prompt) + 1)
    assert extend(0, 101, [102, 103, 104, 105, 106], sure, 7)[0][-2:] == [107, 108] and len(h.rep) == len(prompt) + 1
    texts.goes_on(0, 20)                                         # into the prompt
    assert extend(0, 117, [118, 119, 120, 121, 122], sure, 7)[2] == 0 and len(h.rep) == 20
    texts.begin(0, "r", prompt, [100])                           # the same request: it has its text
    assert len(hold) == 1
    texts.begin(0, "r", prompt + [1, 2], [])                     # another question under the same name
    assert len(hold) == 2 and h.base == len(prompt) + 2 and not h.tail
    h.job, h.base = real(lambda: h.rep.become(prompt[:20])), 20
    h.job.result()
    texts.goes_on(0, 30)
    assert h.base is None and extend(0, 1, [2, 3, 4, 5, 6], sure, 7)[2] == 0
    assert extend(1, 1, [2, 3, 4, 5, 6], sure, 7)[2] == 0 and extend(7, 1, [2, 3, 4, 5, 6], sure, 7)[2] == 0          # a place without a text, and none at all
    texts.begin(1, "s", prompt, [])
    assert len(hold) == 3 and texts.held[1].base == len(prompt)
    monkeypatch.setenv(TR.ENV, "0")
    texts.begin(1, "t", prompt, [])                              # switched off, and on again in the middle of an answer: not with the last one's text
    assert texts.held[1].base is None
    monkeypatch.delenv(TR.ENV)
    texts.stood(1, 3, [1, 2])
    assert texts.held[1].base is None and extend(1, 1, [2, 3, 4, 5, 6], sure, 7)[2] == 0
    texts.pool.shutdown()


def test_whichever_is_worth_more(monkeypatch):
    """With the library: a round has the drafter's proposals, those and the text, or the text alone; the last only if it is worth more by a margin, and never for another token than the one it was searched behind."""
    monkeypatch.delenv(TR.ENV, raising=False)
    texts, a = R.Texts(1000, 1), list(range(100, 160))
    texts.begin(0, "r", [5, 6, *a, 7, 8, *a[:30]], [])
    h = texts.held[0]
    h.job.result()
    many = lambda how: sum(np.cumprod(how))  # noqa: E731
    ids, unsure, sure = a[31:36], [0.7, 0.6, 0.5, 0.4, 0.3], [0.99] * 5
    of = lambda ids, how, worth=many, known=a[30]: (texts.look(0, a[30], 7), texts.choose(0, known, ids, how, 7, worth))[1]  # noqa: E731
    got = of(ids, unsure)
    assert got == (a[31:38], h.rep.sure(31, 7), 0, 31) and h.alone == 1
    assert of([1, 2, 3, 4, 5], unsure)[:1] == (a[31:38],) and of([1, 2, 3, 4, 5], [0.85, *unsure[1:]]) == ([1, 2, 3, 4, 5], [0.85, *unsure[1:]], 5, 0)
    assert of(ids, sure) == (a[31:38], sure + h.rep.sure(32, 2), 5, 32)                   # the drafter is surer: its five, and the text behind them
    assert of([], []) == (a[31:38], h.rep.sure(31, 7), 0, 31)                             # it has said nothing
    n = h.alone
    even = lambda how: 1.029 if len(how) == 7 else 1.0  # noqa: E731
    assert of(ids, unsure, even) == (ids, unsure, 5, 0) and of(ids, unsure, lambda how: 1.031 if len(how) == 7 else 1.0)[2] == 0 and h.alone == n + 1
    passed = []
    monkeypatch.setattr(h.rep, "passed", passed.append)
    assert of(ids, unsure, lambda how: 1.0)[3] == 0 and passed == [31]                        # nobody took it: its class hears of it ...
    assert of(ids, sure)[2:] == (5, 32) and of(ids, unsure)[2:] == (0, 31) and passed == [31]  # ... and of nothing where the text had its say
    assert of(ids, unsure, known=a[29])[3] == 0                                               # (searched for behind another token)
    assert texts.choose(0, a[30], ids, unsure, 7, many)[3] == 0                               # (and what was found is asked once)
    texts.pool.shutdown()


def test_beside_drafts_that_were_drawn(monkeypatch):
    """The choice in two halves, and neither can look: the first is not told the drafts, only what was known in front of them, and the second comes when they are computed whatever they are."""
    import inspect

    monkeypatch.delenv(TR.ENV, raising=False)
    texts, a = R.Texts(1000, 1), list(range(100, 160))
    texts.begin(0, "r", [5, 6, *a, 7, 8, *a[:30]], [])
    h = texts.held[0]
    h.job.result()
    many = lambda how: sum(np.cumprod(how))  # noqa: E731
    first = lambda guess, worth=many, known=a[30]: (texts.look(0, a[30], 7), texts.in_place_of(0, known, guess, worth))[1]  # noqa: E731
    assert "ids" not in inspect.signature(texts.in_place_of).parameters
    passed = []
    monkeypatch.setattr(h.rep, "passed", passed.append)
    assert first([0.7, 0.6, 0.5, 0.5, 0.5]) == (a[31:38], h.rep.sure(31, 7), 31) and h.alone == 1 and passed == []
    assert first([], many) == (a[31:38], h.rep.sure(31, 7), 31)                                # (it has said nothing)
    assert first([0.99] * 7) is None and passed == [31]                                       # the drafter is worth more: the class hears that nobody took it
    assert first([0.7] * 5, lambda how: 1.029 if len(how) == 7 else 1.0) is None and first([0.7] * 5, known=a[29]) is None
    assert texts.in_place_of(0, a[30], [0.1], many) is None                                    # (what was found is asked once)
    ids, sure = a[31:36], [0.99] * 5
    assert texts.behind(0, a[30], ids, sure, 7) == (a[31:38], sure + h.rep.sure(32, 2), 32)
    assert texts.behind(0, a[30], [1, 2, 3, 4, 5], sure, 7) == ([1, 2, 3, 4, 5], sure, 0) and texts.behind(0, a[30], ids, sure, 5) == (ids, sure, 0) and texts.behind(5, a[30], ids, sure, 7) == (ids, sure, 0)
    for n, much in ((TR.OTHER, True), (TR.OTHER - 1, False)):                                  # a short repeat says little against a drafter that may name another token
        texts.begin(0, n, [5, 6, *a, 7, 8, *a[10: 9 + n]], [])
        texts.held[0].job.result()
        texts.look(0, a[9 + n], 7)
        assert h.seen[2] == n and (texts.in_place_of(0, a[9 + n], [0.1], many) is not None) == much
    monkeypatch.setenv(TR.ENV, "0")
    assert first([0.1]) is None
    texts.pool.shutdown()


def test_the_best_round_out_of_these_proposals():
    pace = S.Pace([1, 2, 3, 4, 6, 8], start=S.Pace.GGUF)
    me = types.SimpleNamespace(_began=None, pace=pace, stats={"hoped": 0.0})
    for how in ([], [0.3], [0.9] * 5, [0.96] * 7, [0.5, 0.9, 0.9], [0.0] * 5):
        worth, n, stands = pace.best(how)
        by_hand = {k: 1 + sum(float(np.prod(how[: i + 1])) for i in range(k - 1)) for k in pace.sizes if k <= len(how) + 1}
        assert worth == pytest.approx(max(v / pace.ms(k) for k, v in by_hand.items())) and stands == pytest.approx(by_hand[n]) and worth == pytest.approx(stands / pace.ms(n))
        me._began = None                                         # (no round's time comes in between)
        assert S.DeepseekV41ForCausalLM.worth(me, how) == worth and S.DeepseekV41ForCausalLM._tokens_of(me, how) == n
    assert pace.best([0.96] * 7)[1] == 8 and pace.best([0.0] * 5)[1] == 1


@pytest.mark.parametrize("parts,most", [(2, 8), (4, 8), (3, 8), (4, 16)])
def test_what_proposals_are_worth_to_one_of_several(parts, most):
    """A conversation of four has two tokens in a round of eight: the drafter's first proposal counts, what the text has behind its own first ones does not."""
    line = types.SimpleNamespace(ms=lambda n: 20.0 + 1.5 * n)
    me = types.SimpleNamespace(pace=S.Pace([1, 2, 3, 4, 6, 8], start=S.Pace.GGUF), paces=[line] * 4, fixed=types.SimpleNamespace(most=most))
    worth = lambda how: S.DeepseekV41ForCausalLM.worth(me, how, parts)  # noqa: E731
    for how in ([], [0.3], [0.9] * 5, [0.96] * 15, [0.5, 0.99, 0.99]):
        share = most // parts
        assert worth(how) == pytest.approx(max(sum(np.cumprod([1.0, *how])[:n]) / line.ms(n * parts) for n in range(1, min(share, len(how) + 1) + 1)))
    drafter, text = [0.95, 0.2, 0.1, 0.1, 0.1], [0.75] * 7
    assert me.pace.best(text)[0] > me.pace.best(drafter)[0] and (worth(text) > worth(drafter)) == (most // parts > 2)


def test_how_wide_a_round_may_be(monkeypatch):
    monkeypatch.delenv(TR.ENV, raising=False), monkeypatch.delenv(S.ENV_WIDE, raising=False), monkeypatch.delenv(S.ENV_DRAFTS, raising=False)
    monkeypatch.delenv(S.ENV_ROWS, raising=False)
    assert S.widest() == 16
    monkeypatch.setenv(S.ENV_ROWS, "8")                          # (rounds of all together no wider than that: nor are those of one)
    assert S.widest() == 8
    monkeypatch.delenv(S.ENV_ROWS)
    monkeypatch.setenv(S.ENV_WIDE, "7")
    with pytest.raises(ValueError, match="a round has one of"):
        S.widest()
    monkeypatch.setenv(S.ENV_WIDE, "16")
    assert S.widest() == 16
    monkeypatch.setenv(S.ENV_ROWS, "12")
    with pytest.raises(ValueError, match="more than the widest round of all"):
        S.widest()
    monkeypatch.delenv(S.ENV_ROWS), monkeypatch.setenv(S.ENV_WIDE, "6")
    assert S.widest() == 6
    monkeypatch.delenv(S.ENV_WIDE), monkeypatch.setenv(S.ENV_DRAFTS, "3")
    assert S.widest() == 4                                       # (fewer drafts were asked for: narrow rounds were)
    monkeypatch.delenv(S.ENV_DRAFTS), monkeypatch.setenv(TR.ENV, "0")
    assert S.widest() == 6 and R.open_(100, 1, 6, 5) is None


@pytest.mark.parametrize("talks", [1, 4])
def test_every_recording_has_a_number_of_its_own(talks):
    me = types.SimpleNamespace(fixed=types.SimpleNamespace(ctx=1 << 20, talks=talks, wide=8, most=24, reads=128))
    me.decode_graph_rungs = lambda: S.DeepseekV41ForCausalLM.decode_graph_rungs(me)
    rungs = me.decode_graph_rungs()
    assert len(set(rungs)) == len(rungs)
    of = lambda *a: S.DeepseekV41ForCausalLM.rung_of(me, *a)  # noqa: E731
    assert all(of(at, n) in rungs for at in (0, 9000, 1 << 19) for n in S.ROUND_TOKENS if n <= 8) and (talks == 1 or all(of(5, n, True) in rungs for n in S.ROUND_TOKENS))
    assert talks == 1 or of(1 << 19, 8) != of(1 << 19, 1, True)
    assert sorted(rungs)[-3:] == [S.DeepseekV41ForCausalLM.read_rung(me, n) for n in S.READ_TOKENS]          # (those that read a prompt)


def test_a_round_of_more_tokens_than_are_recorded_does_not_go_out():
    """It has no recording, whose number the runner asks for by name, and no words: both raise in front of the launch. (With 28 to 30 tokens its number would be that of a round that reads a prompt: there the words alone do.)"""
    me = types.SimpleNamespace(fixed=types.SimpleNamespace(ctx=1 << 20, talks=4, wide=16, most=S.round_rows(), reads=128), round_words=torch.zeros(4 * S.round_rows() + 2 * 4 + 1))
    me.decode_graph_rungs = lambda: S.DeepseekV41ForCausalLM.decode_graph_rungs(me)
    rungs, words = me.decode_graph_rungs(), lambda *n: S.DeepseekV41ForCausalLM.words_of(me, [(k, 100, list(range(m))) for k, m in enumerate(n)], 7)  # noqa: E731
    assert me.fixed.most == 24 and all(S.DeepseekV41ForCausalLM.rung_of(me, 5, n, True) not in rungs for n in (17, 25, 27, 31))
    assert words(6, 6, 6, 6)[-1] == 7
    for n in ((7, 6, 6, 6), (16, 16), (7, 7, 7, 7)):
        with pytest.raises(ValueError):
            words(*n)
