"""DeepSeek-V4.1's rounds for several conversations at once: every token is the one its conversation gets alone, whoever else is in the round, comes or goes; one place's buffers never hold anything of another; and who
gets how many of a round's rows. The card is played (test_deepseek_v41_ahead_1227), the forms are torch's."""
import contextlib
import itertools
import random
import re
import types

import pytest
import test_deepseek_v41_ahead_1227 as AH
import torch
from test_deepseek_v41_ahead_1227 import NOISE, Judge, Oracle, _nobody_owes_the_next_test_a_row, played, text_of, toy  # noqa: F401
from test_deepseek_v41_seats_1228 import Room
from test_deepseek_v41_step_1227 import DEV, HID, VOCAB, first_of_equals, torch_forms  # noqa: F401

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_dspark as DS
from flliper.srt.models import deepseek_v41_server as S
from flliper.srt.models.deepseek_v41_dspark import Drafter
from flliper.srt.models.deepseek_v41_step import Fixed

TALKS, CTX, WIDE, ROWS = 4, 256, 6, S.ROUND_ROWS


class Oracles(Oracle):
    """... for several conversations: the answers by their places."""

    def __init__(self, right, seed):
        super().__init__(right, seed)
        self.of, self.talk = {}, 0

    def turn_to(self, talk):
        self.talk = talk

    def _says(self, talk, p):
        answer = self.of.get(talk, {})
        return [answer[p + i] if p + i in answer and self.g.random() < self.right else self.g.randrange(VOCAB) for i in range(1, 6)], [self.g.random() ** 0.3 for _ in range(5)]

    def propose(self, token, pos, talk=None):
        ids, sure = self.propose_for(token, pos, torch.tensor([talk]) if isinstance(talk, int) else talk)
        return ids[0], sure[0]

    def propose_for(self, token, pos, talk):
        if self.embed is not None:
            ids = torch.cat([torch.cat([t[None], self.noise]) for t in token])
            self.rows.append(torch.equal((self.embed(ids)).float(), self.table[ids].float()))
        said = [self._says(int(k), int(p)) for k, p in zip(talk, pos)]
        return torch.tensor([a for a, _b in said]), torch.tensor([b for _a, b in said])


class Several(AH.Served):
    """The server with room for :data:`TALKS` conversations, those in ``open_`` with memory."""

    def __init__(self, toy, seed=0, right=0.8, hot=False, open_=range(TALKS), **kw):
        def fixed(text, _ctx, wide):
            fx = Fixed(text, CTX, wide=wide, most=ROWS)
            self.room = Room(fx._mine(), open_)
            fx.share(TALKS, self.room.all)
            return fx

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(AH, "Fixed", fixed), mp.setattr(AH, "Oracle", Oracles)
            super().__init__(toy, seed, right, hot, **kw)
        self.whose, self.judges, self.said, self.states, self.ended = None, {}, {}, {}, set()

    # -- the hooks
    def rows(self, whose):
        self.whose = whose

    def ends(self, tokens, at, i=0):
        return at >= CTX or self.who[i] in self.ended

    def _behind(self, n, draw=None, parts=0):
        s, put = self.s, self.card.put
        put(lambda: s.round_best[:n].copy_(draw(s.round_logits[:n])))
        put(s._name_parts if parts else s._name), put(lambda: s._named_host.copy_(s._named))
        named = self.card.event()
        for f in [s._draft] if not parts else [lambda at=at: s._draft_for(*at) for at in DS.launches(parts, min(TALKS, DS.LAUNCH) if DS.at_once() else 2)]:
            put(f)
        put(lambda: s._told_host.copy_(s._told))
        put(lambda: (s.round_logits.fill_(float("nan")), s.round_tapped.fill_(float("nan")), s.round_best.fill_(0)))
        return named, self.card.event()

    # -- conversations by the place they are in
    def comes(self, talk, ids, n=90):
        """The prompt of a new conversation, read while the others wait."""
        s = self.s
        self.ahead.land()
        s.fixed.lies(None)
        s.turn_to(talk)
        st = s.fixed.state()
        x = self.text.rows(torch.tensor(ids), st, self.emb[ids])[-1:] @ self.w.get("head")
        st.keep()
        s.fixed.lies(st)
        token = int((x + NOISE[len(ids) - 1] if self.hot else x).argmax())
        self.answer(ids, n)
        self.oracle.of[talk] = self.oracle.answer
        self.states[talk], self.said[talk], self.judges[talk] = st, [len(ids), token], Judge(self, list(ids) + [token])

    def goes(self, talk):
        self.states.pop(talk).gone = True
        self.s.fixed.over(talk)

    def decode(self, who, first=False):
        """One step of the scheduler for the conversations ``who``."""
        states = [self.states[k] for k in who]
        if first:
            self.who = list(who)
            self.ahead.begin(states, self)
        elif list(who) != self.who:
            self.who = list(who)
            self.ahead.only(states, self)
        got = self.ahead.round([(self.said[k][0] + len(self.said[k]) - 2, self.said[k][-1]) for k in who])
        for k, tokens in zip(who, got):
            assert tokens
            for t in tokens:
                self.judges[k].says(t)
            self.said[k] += tokens
        self.card.idle()
        return got


@played
@pytest.mark.parametrize("who,right,hot", [((0, 2), 0.9, False), ((3, 1), 0.7, True), ((1, 2, 3), 0.9, False), ((2, 0, 3, 1), 0.8, True)])
def test_every_answer_is_the_one_it_is_alone(toy, who, right, hot):
    x = Several(toy, len(who), right, hot, open_=who, filed=right > 0.75)
    for k in who:
        x.comes(k, text_of(9 + 17 * k, k))
    asked, first = 0, True
    while min(len(x.said[k]) for k in who) < 45:
        x.decode(who, first)
        first, asked = False, asked + 1
    assert x.s.stats["rounds"] <= x.launched and x.ahead.dropped == 0 and x.room.untouched(*who)
    assert x.whose is not None and set(x.whose) <= set(range(len(who)))
    said = sum(len(x.said[k]) - 2 for k in who)
    assert said > 1.2 * len(who) * asked, (said, asked)
    x.ahead.land()
    assert not x.card.todo
    for k in who:                                                            # every state stands behind what was said of it
        assert x.states[k].pos == x.said[k][0] + len(x.said[k]) - 2


@played
def test_they_come_and_go(toy):
    """A second one while the first decodes, two whose prompts end one behind the other before either has a round, one that is over, a new one in its place, the last one alone."""
    x = Several(toy, 5, 0.9)
    x.comes(1, text_of(30, 1))
    x.decode([1], True)
    for _ in range(5):
        x.decode([1])
    x.comes(0, text_of(7, 2)), x.comes(3, text_of(51, 3))                    # (the windows of the first one's prompt lie where the second one's go: they are in its rings by then)
    x.decode([1, 0, 3], True)
    for _ in range(6):
        x.decode([1, 0, 3])
    before = x.launched
    x.goes(0)
    x.decode([1, 3])
    assert x.launched - before <= 2                                          # (the round on its way had all three: the other two take theirs, nothing is computed anew)
    for _ in range(5):
        x.decode([1, 3])
    x.comes(0, text_of(21, 4))
    x.decode([3, 1, 0], True)
    for _ in range(5):
        x.decode([3, 1, 0])
    x.goes(1), x.goes(3)
    for _ in range(5):
        x.decode([0])
    assert x.ahead.dropped == 2                                              # (one for every time a prompt was read beside running answers)


@played
def test_one_that_ends_is_in_no_further_round(toy):
    x = Several(toy, 6, 0.9)
    x.comes(0, text_of(12, 1)), x.comes(1, text_of(13, 2))
    x.decode([0, 1], True)
    x.ended = {1}
    x.decode([0, 1])
    assert [p.who.st.talk for p in x.ahead.out.parts] == [0]
    x.decode([0])
    x.ended = {0}
    x.decode([0])
    assert x.ahead.out is None


@played
def test_one_after_the_other_where_that_is_quicker(toy, monkeypatch):
    """A round of both costs far more than two rounds: each has its own, in turn, and every step brings both of them tokens."""
    x = Several(toy, 7, 0.9)
    monkeypatch.setattr(x.s, "share_of", lambda sures, alone: [])
    x.comes(0, text_of(12, 1)), x.comes(2, text_of(23, 2))
    turns, launch = [], x.ahead._launch
    monkeypatch.setattr(x.ahead, "_launch", lambda who, *a: (turns.append([w.st.talk for w in who]), launch(who, *a))[1])
    x.decode([0, 2], True)
    before = x.launched
    for _ in range(12):
        x.decode([0, 2])
    assert x.launched - before == 24 and all(len(t) == 1 for t in turns) and all(a != b for a, b in zip(turns, turns[1:]))


@played
@pytest.mark.parametrize("filed", [False, True])
def test_a_token_each_when_the_scheduler_samples(toy, filed):
    """One of them has a grammar: rounds the scheduler launches, one token for each; and back to rounds of several tokens when that one is over."""
    x = Several(toy, 8, 0.9, filed=filed)
    who, s = [2, 0, 1], x.s
    for k in who:
        x.comes(k, text_of(10 + 5 * k, k))
        s._states[k] = x.states[k]
    for _ in range(9):
        fb = types.SimpleNamespace(req_pool_indices=torch.tensor(who), positions=torch.tensor([x.said[k][0] + len(x.said[k]) - 2 for k in who]), input_ids=torch.tensor([x.said[k][-1] for k in who]))
        assert s.decode_answer(fb) is None
        s.before_decode_replay(fb)
        rung = s.decode_graph_rung_for(fb)
        assert rung % S.RUNG == S.APART + 3
        rows = s._round_step(rung, None).next_token_logits
        x.card.passed.clear()
        assert rows.shape[0] == 3
        for k, row in zip(who, rows):
            t = int(row.argmax())
            x.judges[k].says(t)
            x.said[k].append(t)
    s.rounds_over()
    x.goes(0)
    x.decode([2, 1], True)
    for _ in range(6):
        x.decode([2, 1])


@played
def test_who_is_alone_has_recordings_of_his_own(toy, monkeypatch):
    """A conversation alone in the first place: rounds that look up nothing. A second one comes, and goes; the first one goes, and the one in the second place decodes on where it is, by the recordings for any place; then
    somebody is alone in the first place again. The change is another recording for the next round and nothing else: no round is dropped or computed anew for it, and every step has its round on the way."""
    x = Several(toy, 21, 0.9)
    s, launch, rungs = x.s, x.launch, []
    monkeypatch.setattr(x, "launch", lambda rung, *a: (rungs.append(rung), launch(rung, *a))[1])
    every, wide = s.decode_graph_rungs(), s.fixed.ctx * S.RUNG
    assert len(set(every)) == len(every) and all(r % S.RUNG for r in every) and [r - wide - S.APART for r in every if r % S.RUNG > S.APART] == list(S.ROUND_TOKENS)

    def steps(who, first, n, new=0):
        """-> did the rounds of these ``n`` steps look up whose their tokens are?"""
        del rungs[:]
        before, dropped = x.launched, x.ahead.dropped
        for i in range(n):
            x.decode(who, first and not i)
            assert x.ahead.out is not None
        assert set(rungs) <= set(every) and x.launched - before == n + new and x.ahead.dropped == dropped
        return {r % S.RUNG > S.APART for r in rungs}

    x.comes(0, text_of(20, 1))
    assert steps([0], True, 6, 1) == {False}
    x.comes(1, text_of(33, 2))                                               # (a prompt: the round on its way is waited for, as in front of every prompt)
    assert steps([0, 1], True, 6, 1) == {True}
    x.goes(1)
    assert steps([0], False, 5) == {False}                                   # (the round of both on its way is taken; the next one is his own)
    x.comes(1, text_of(33, 3))
    assert steps([0, 1], True, 4, 1) == {True}
    x.goes(0)
    assert steps([1], False, 8) == {True} and {r % S.RUNG - S.APART for r in rungs} <= {1, 2, 3, 4, 6}
    x.comes(0, text_of(15, 4))
    assert steps([1, 0], True, 3, 1) == {True}
    x.goes(1)
    assert steps([0], False, 4) == {False}


@played
def test_the_first_drafts_are_the_conversation_s_own(toy, monkeypatch):
    """Behind a prompt nobody has drafted yet: the drafter is asked at once, for the place the conversation is in. It reads the round's rows once more there, and in nobody else's ring."""
    x = Several(toy, 22, 1.0)
    x.comes(0, text_of(20, 1)), x.comes(2, text_of(33, 2))
    s, read = x.s, []
    monkeypatch.setattr(x.oracle, "read", lambda tapped, pos, talk=None: read.append({talk} if isinstance(talk, int) else set(talk.tolist())))
    for k in (0, 2, 0):
        s.turn_to(k)
        s.round_talk.fill_(3 - k), s.round_pos.copy_(s._ahead + 7)            # (as the last round left them: another one's)
        at = x.said[k][0]
        ids, _sure = s.propose(x.said[k][-1], at)
        assert ids == [x.oracle.of[k][at + i] for i in range(1, 6)] and read.pop() == {k} and int(s.round_pos.min()) == at


@played
def test_drafts_have_the_strength_of_their_request(toy, monkeypatch):
    """A round of two of both strengths has gone; then one of them decodes alone through the scheduler, with drafts: all its rows have to read its own strength, not only the first."""
    from flliper.srt import projection as prj

    x = Several(toy, 12, 1.0)
    prj.reset_for_tests()
    rt = prj._RT[0] = prj.Runtime(types.SimpleNamespace(layers=[]), {}, "cpu")
    try:
        x.comes(1, text_of(20, 1))
        s, req = x.s, types.SimpleNamespace(projection_scale=1.0, rid="a")
        s._states[1] = x.states[1]
        rt.write_seats([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        many = 0
        for _ in range(6):
            fb = types.SimpleNamespace(req_pool_indices=torch.tensor([1]), positions=torch.tensor([x.said[1][0] + len(x.said[1]) - 2]), input_ids=torch.tensor([x.said[1][-1]]), reqs=[req], sampling_info=None)
            rows = s.decode_answer(fb)
            if rows is None:
                s.before_decode_replay(fb)
                n = len(s._round[1])
                many = max(many, n)
                assert rt.seats[:n].tolist() == [1.0] * n
                rows = s._round_step(s.decode_graph_rung_for(fb), None)
                x.card.passed.clear()
            t = int(rows.next_token_logits[0].argmax())
            x.judges[1].says(t)
            x.said[1].append(t)
        assert many > 1
        monkeypatch.setattr(s, "decode_answer", lambda fb: None)
        fb.reqs = None
        with pytest.raises(RuntimeError, match="nobody names"):                 # (not a guess: the last round's strengths would stand there)
            s._now = x.said[1][0] + len(x.said[1]) - 2, x.said[1][-1]
            s.before_decode_replay(fb)
    finally:
        prj.reset_for_tests()


@played
def test_who_has_ended_is_in_no_round_of_the_same_step(toy, monkeypatch):
    """One after the other: the first one's answer ends with its round, the second one's comes behind it in the same step. No further round is launched for the first; and what a step has brought him counts as his."""
    x = Several(toy, 13, 0.9)
    monkeypatch.setattr(x.s, "share_of", lambda sures, alone: [])
    x.comes(0, text_of(12, 1)), x.comes(2, text_of(23, 2))
    turns, launch, asked = [], x.ahead._launch, []
    monkeypatch.setattr(x.ahead, "_launch", lambda who, *a: (turns.append([w.st.talk for w in who]), launch(who, *a))[1])
    x.decode([0, 2], True)
    del turns[:]
    ends = x.ends
    monkeypatch.setattr(x, "ends", lambda tokens, at, i=0: (asked.append((i, len(tokens))), i == 0 or ends(tokens, at, i))[1])
    x.decode([0, 2])
    assert [0] not in turns and turns, turns
    assert x.ahead.out is None or [p.who.st.talk for p in x.ahead.out.parts] == [2]
    monkeypatch.setattr(x, "ends", ends)
    x.goes(0)
    for _ in range(3):
        x.decode([2])


@played
def test_the_fence_stands_behind_the_drafter_of_the_scheduler_s_round(toy, monkeypatch):
    """A conversation's place goes back behind everything that still writes there. The drafter's rows are written on a stream beside the rounds', also behind a round the scheduler has launched."""
    x = Several(toy, 15, 0.9)
    x.comes(0, text_of(12, 1)), x.comes(1, text_of(23, 2))
    s = x.s
    monkeypatch.setattr(s, "share_of", lambda sures, alone: [2, 2])          # (both in every round, whatever this machine takes for one)
    assert s._ahead_job is None and x.ahead.fence(0) == []
    s._ahead_job, s._heard = object(), [("named", "told"), ("the last one's", "the last one's")]
    assert x.ahead.fence(0) == ["named", "told"] == x.ahead.fence(1)
    s._ahead_job = None                                                      # (its proposals have been taken, or the job was waited for: the drafter is through)
    assert x.ahead.fence(0) == []
    x.decode([0, 1], True)
    x.decode([0, 1])
    out, now = x.ahead.out, x.ahead.now
    assert x.ahead.fence(1) == [now.named, now.told, out.named, out.told] and x.ahead.fence(3) == []


@played
def test_nobody_hears_of_one_who_has_left(toy, monkeypatch):
    """A round is on the card when one of its conversations ends by a word: what it computed of him is told nobody."""
    x, heard = Several(toy, 14, 0.9), []
    x.comes(0, text_of(12, 1)), x.comes(1, text_of(23, 2))
    monkeypatch.setattr(x.s, "heard", lambda st, at, tokens: heard.append(st.talk))
    x.decode([0, 1], True)
    x.decode([0, 1])
    assert {p.who.st.talk for p in x.ahead.out.parts} == {0, 1} and set(heard) == {0, 1}
    del heard[:]
    x.goes(0)
    x.decode([1])
    x.decode([1])
    assert set(heard) == {1}


# ---- the words, the names, the shares
def test_the_words_of_a_round():
    me = types.SimpleNamespace(fixed=types.SimpleNamespace(most=8, talks=4, wide=6), round_words=torch.zeros(41))
    w = S.DeepseekV41ForCausalLM.words_of(me, [(2, 50, [7, 8]), (0, 9, [3]), (3, 100, [1, 2, 4])], 77).tolist()
    assert w[:6] == [7, 8, 3, 1, 2, 4] and w[8:16] == [50, 51, 9, 100, 101, 102, 56, 56] and w[16:20] == [2, 1, 3, 0] and w[20:28] == [2, 2, 0, 3, 3, 3, 2, 2] and w[28:32] == [0, 2, 3, 0] and w[32:40] == [-1] * 8 and w[40] == 77
    w = S.DeepseekV41ForCausalLM.words_of(me, [(1, 50, [7, 8])], 5).tolist()
    assert w[8:16] == [*range(50, 57), 56] and w[20:28] == [1] * 8 and w[16:20] == [2, 0, 0, 0]


@pytest.mark.parametrize("wide", [6, 8, 16])
@pytest.mark.parametrize("parts", [[(2, 50, [7])], [(2, 50, [7, 8, 9])], [(2, 50, [7]), (0, 9, [3])], [(k, 50 + k, [k] * 3) for k in range(4)], [(k, 50, [k] * 4) for k in range(4)]])
def test_no_row_lies_further_than_the_drafter_s_ring_has_room(wide, parts):
    """What the drafter reads of a round goes into its rings, also the rows no token needs. MUTANT (one behind the other, however many): with sixteen rows they came round to those a conversation still sees."""
    from flliper.srt.models.deepseek_v41_step import standing_rows

    R, P, window = 16, 4, 128
    me = types.SimpleNamespace(fixed=types.SimpleNamespace(most=R, talks=P, wide=wide), round_words=torch.zeros(4 * R + 2 * P + 1))
    w = S.DeepseekV41ForCausalLM.words_of(me, parts, 1).tolist()
    pos, talk, ring = w[R: 2 * R], w[2 * R + P: 3 * R + P], standing_rows(window, wide)[2]
    for whose, at, tokens in parts:
        seen = {p % ring for p in range(at + 1 - window + 1000 * ring, at + 1 + 1000 * ring)}                     # (the next round begins behind the first token at the least)
        assert not seen & {p % ring for p, t in zip(pos, talk) if t == whose and p > at} and all(p >= at + len(tokens) for p, t in list(zip(pos, talk))[sum(len(x[2]) for x in parts):] if t == whose)
        # the round is thrown away, for the answer ended with the first token of the one before it: what the window has in front of that is still there. MUTANT (places as far as two rounds behind): the oldest rows are another place's
        assert not {p % ring for p in range(at + 1 - wide - window, at + 1 - wide)} & {p % ring for p, t in zip(pos, talk) if t == whose}
    n = sum(len(x[2]) for x in parts)
    assert len(pos) == len(talk) == R and set(talk[n:]) <= {parts[0][0]} and all(p <= parts[0][1] + wide for p in pos[n:])


def test_every_part_names_its_own_token():
    M, R, P = S.DeepseekV41ForCausalLM, 8, 4
    rng = random.Random(3)
    for _ in range(60):
        parts, row = [], 0
        for _ in range(rng.randint(1, P)):
            n = rng.randint(1, min(6, R - row)) if row < R else 0
            if n:
                parts.append((row, n, rng.randint(0, n - 1)))
                row += n
        best, ids, pos, n_, at_ = torch.randint(0, 50, (R,)), torch.randint(50, 99, (R,)), torch.zeros(R, dtype=torch.int64), torch.zeros(P, dtype=torch.int64), torch.zeros(P, dtype=torch.int64)
        for p, (a, n, right) in enumerate(parts):
            ids[a + 1: a + 1 + right] = best[a: a + right]
            pos[a: a + n], n_[p], at_[p] = torch.arange(n) + 100 * (p + 1), n, a
        me = types.SimpleNamespace(round_best=best, round_ids=ids, round_pos=pos, _ahead=torch.arange(R), round_n=n_, round_at=at_, next_token=torch.zeros(P, dtype=torch.int64), next_pos=torch.zeros(P, dtype=torch.int64),
                                   _named=torch.zeros(R + 2 * P + 1, dtype=torch.int64), fixed=types.SimpleNamespace(gate=None, talks=P, wide=6), embeds=None)
        M._name_parts(me)
        for p, (a, n, right) in enumerate(parts):
            assert (int(me.next_token[p]), int(me.next_pos[p])) == (int(best[a + right]), 100 * (p + 1) + right + 1)
        assert me._named.tolist() == best.tolist() + me.next_token.tolist() + me.next_pos.tolist() + [0]


def sharing(*price):
    """``price``: ms of a round of n tokens for 1, 2, .. conversations."""
    pace = lambda f, p: types.SimpleNamespace(sizes=[n for n in (1, 2, 3, 4, 6, 8) if n >= p and (p > 1 or n <= 6)], ms=f)  # noqa: E731
    return types.SimpleNamespace(fixed=types.SimpleNamespace(wide=6), paces=[pace(f, p + 1) for p, f in enumerate(price)])


def test_who_gets_how_many_rows():
    share, line = S.DeepseekV41ForCausalLM.share_of, lambda n: 21.0 + 4.9 * n
    me = sharing(line, lambda n: line(n) + 1, lambda n: line(n) + 4, lambda n: line(n) + 5)
    text, code = [0.72] * 5, [0.98] * 5
    assert share(me, [text, text], [0.0, 0.0]) in ([3, 3], [4, 4]) and share(me, [text] * 4, [0.0] * 4) == [2, 2, 2, 2]
    a = share(me, [text, code], [0.0, 0.0])
    assert sum(a) == 8 and a[1] > a[0] >= 1                                                      # (code takes more: its drafts stand)
    for sures in itertools.product(([0.1] * 5, text, code), repeat=3):                           # nobody under half of its fair part, whoever the others are
        alone = [0.0] * 3
        counts = share(me, list(sures), alone)
        if counts:
            ms = me.paces[2].ms(sum(counts))
            assert min(sum(s[0] ** i for i in range(n)) / ms / v for s, n, v in zip(sures, counts, alone)) * 3 >= 0.5, (sures, counts)
    assert share(me, [[], text], [0.0, 0.0])[0] == 1                                             # (no proposals: one token)
    dear = sharing(line, lambda n: 3 * line(n))
    assert share(dear, [text, text], [0.0, 0.0]) == []                                           # one after the other


def every_split(rows, most):
    if len(most) == 1:
        return [(rows,)] if 1 <= rows <= most[0] else []
    return [(n, *rest) for n in range(1, min(most[0], rows - len(most) + 1) + 1) for rest in every_split(rows - n, most[1:])]


def test_the_shares_are_the_best_there_are():
    """Against every split there is, looked at one by one."""
    g = random.Random(5)
    none = 0
    for _ in range(1500):
        P, N = g.randint(1, 4), g.choice((2, 3, 4, 6, 8, 12, 16))
        gains, least = [], []
        for _ in range(P):
            row, p, a = [1.0], 1.0, g.uniform(0.3, 3.0)
            for _ in range(g.choice((0, 2, 5, 7))):
                p *= g.random() ** g.choice((0.1, 0.5, 2.0))
                row.append(row[-1] + p)
            gains.append([x / a for x in row]), least.append(g.uniform(0.0, 1.5))
        worth = lambda c: sum(x[n - 1] for x, n in zip(gains, c))  # noqa: E731
        fair = [c for c in every_split(N, [len(x) for x in gains]) if all(x[n - 1] >= y for x, n, y in zip(gains, c, least))]
        got = S.shared(N, gains, least)
        assert (got is None) == (not fair)
        none += got is None
        if got is not None:
            assert tuple(got) in fair and abs(worth(got) - max(map(worth, fair))) < 1e-9
    assert 200 < none < 1300


def test_more_rows_where_more_drafts_stand(monkeypatch):
    """Four conversations whose drafts stand three times out of four: a round of eight has one draft for each, and wider ones make more a ms, as long as a row costs what it has been measured at; where it costs more the
    rounds stay narrow by themselves."""
    share = S.DeepseekV41ForCausalLM.share_of
    sizes = lambda p: [n for n in S.ROUND_TOKENS if p <= n and (p > 1 or n <= 8)]  # noqa: E731

    def rows(slope, right, wide=8):
        ms = lambda n: 34.0 + slope * (n - 8)  # noqa: E731
        me = types.SimpleNamespace(fixed=types.SimpleNamespace(wide=wide), paces=[types.SimpleNamespace(sizes=sizes(p), ms=ms if p > 1 else lambda n: 20.0 + 1.2 * n) for p in range(1, 5)])
        return share(me, [[right] * (wide - 1)] * 4, [0.0] * 4)

    assert rows(1.2, 0.79) == [5] * 4 and rows(0.8, 0.95, 16) == [6] * 4 and rows(1.7, 0.6) == [3] * 4 and sum(rows(4.0, 0.6)) <= 8 and sum(rows(1.7, 0.1)) == 4
    for word, got in (("16", 4), ("20", 5), ("4", 2), ("99", 6), ("wide", 6), ("", 6)):           # (the switch file: no more than it says, eight at the least; a word that is no number says nothing)
        monkeypatch.setenv(S.ENV_NOW, word)
        assert rows(0.8, 0.95, 16) == [got] * 4, word


def _drafter(toy):
    """A drafter with windows of four conversations; three of them have read something."""
    text, emb, _w = toy
    set_ = dict(dspark_block_size=5, num_nextn_predict_layers=2, dspark_num_experts_per_tok=2, dspark_target_layer_ids=[5, 6, 7], dspark_noise_token_id=1)
    ex = torch.randn((text.cfg.experts, HID, HID), generator=torch.Generator().manual_seed(8)).to(DEV) / HID ** 0.5
    d = Drafter(text, set_, lambda i, x, ids, p: torch.einsum("tkh,tk->th", torch.einsum("th,tkho->tko", x.float(), ex[ids]), p), lambda ids: emb[ids], WIDE)
    d.share(TALKS, torch.zeros((TALKS, d.window.shape[0] * d.window.shape[1], d.window.shape[2]), device=DEV))
    g = torch.Generator().manual_seed(9)
    for talk, at in ((0, 0), (1, 40), (3, 7)):
        d.read(torch.randn((90, 3 * HID), generator=g).to(DEV), torch.arange(at, at + 90, device=DEV), torch.full((90,), talk, device=DEV))
    return d


@pytest.mark.parametrize("n", [2, 3, 4])
def test_the_drafter_for_several_is_the_drafter_for_each(toy, n):
    d = _drafter(toy)
    token, pos, talk = (torch.tensor(v[:n], device=DEV) for v in ([5, 9, 2, 7], [97, 90, 130, 3], [3, 0, 1, 2]))
    ids, sure = d.propose_for(token, pos, talk)
    assert D.FEW_ROWS == [16]
    for i in range(n):
        a, b = d.propose(token[i: i + 1], pos[i: i + 1], talk[i: i + 1])
        assert torch.equal(a, ids[i]) and torch.allclose(b, sure[i], atol=1e-5)
        a, b = d.propose_for(token[i: i + 1], pos[i: i + 1], talk[i: i + 1])
        assert torch.equal(a[0], ids[i]) and torch.allclose(b[0], sure[i], atol=1e-5)


def test_rows_are_few_up_to_sixteen_and_more_for_the_drafter_alone(monkeypatch):
    from flliper.srt.models import deepseek_v41_kernels as K

    monkeypatch.setattr(K, "on", lambda x: True), monkeypatch.setattr(D, "FUSED", True)
    few = lambda: [n for n in range(1, 40) if D.small(torch.zeros(n, 2))][-1]  # noqa: E731
    assert few() == 16
    with D.few_rows(20):
        assert few() == 20
        with D.few_rows(5):
            assert few() == 20
    assert few() == 16
    with pytest.raises(ValueError), D.few_rows(20):
        raise ValueError
    assert few() == 16


def test_which_launches_draft_for_whom(monkeypatch):
    assert [DS.launches(p, 4) for p in (1, 2, 3, 4)] == [[(0, 1)], [(0, 2)], [(0, 3)], [(0, 4)]]
    assert [DS.launches(p, 2) for p in (1, 2, 3, 4)] == [[(0, 1)], [(0, 2)], [(0, 2), (2, 1)], [(0, 2), (2, 2)]]
    assert DS.at_once()
    monkeypatch.setenv(DS.ENV_AT_ONCE, "0")
    assert not DS.at_once()


class Heads:
    """A drafter whose rows follow from the token, the place and the conversation's window, for :meth:`_drafts_apart`; ``wrong(rows)`` spoils them where a launch has more than one conversation."""
    block, spoiled = 5, None

    def __init__(self, wrong=None):
        self._all, self.wrong, self.few = torch.full((TALKS, 3, 40, 8), 7.0), wrong, []

    def heads(self, token, pos, talk):
        n = int(token.shape[0])
        assert not (self._all == 7.0).any()                                # (never the windows that will be somebody's)
        self.few.append(D.FEW_ROWS[0])
        x = (self._all[talk].sum((1, 2)) + token[:, None] + pos[:, None] * 1e-3)[:, None].repeat(1, 5, 1).flatten(0, 1) * torch.arange(1, n * 5 + 1)[:, None].remainder(5).add(1)
        if n > 1 and self.wrong is not None:
            x = self.wrong(x.clone())
        said = (x @ torch.arange(80.0).view(8, 10)).unflatten(0, (n, 5))
        return x, said if n == 1 or self.spoiled is None else said * self.spoiled


def _look(wrong=None, drafter=None):
    told = []
    me = types.SimpleNamespace(drafter=drafter or Heads(wrong), fixed=types.SimpleNamespace(talks=TALKS), home=torch.device("cpu"), cfg=types.SimpleNamespace(vocab=VOCAB, window=32), feed_drafter=lambda *t: told.append(t),
                               _drafts_of=(0, 1))
    was = getattr(me.drafter, "_all", None)
    why, seen = S.DeepseekV41ForCausalLM._drafts_apart(me)
    assert me._drafts_of == (0, 1) and D.FEW_ROWS == [16] and getattr(me.drafter, "_all", None) is was and (was is None or bool((was == 7.0).all()))
    return why, seen, told, me.drafter


def test_one_launch_for_all_is_looked_at_before_it_is_used():
    why, seen, told, d = _look()
    assert why == "" and seen and len(told) == 6 and all(len(t) == TALKS for t in told) and d.few == [16, 16, 16, 16, 20, 16, 16] * 6 + [20] * 4

    def last_rows(x):
        x[16:] = 0.0                                                        # (a kernel that ends at sixteen rows)
        return x

    why = _look(last_rows)[0]
    assert [float(v) <= 2e-2 for v in why.split("conversation by conversation ")[1].split(" off")[0].split(" / ")] == [True, True, True, False]
    assert _look(lambda x: x * float("nan"))[0].count("inf") >= 2 * TALKS
    lost = Heads()
    lost.spoiled = float("nan")                                             # (the head's rows alone are no numbers)
    assert _look(drafter=lost)[0].count("inf") >= 2 * TALKS

    def refused(x):
        raise RuntimeError("the kernel does not take its arguments")

    assert _look(refused)[:2] == ("RuntimeError: the kernel does not take its arguments", "")
    assert _look(drafter=types.SimpleNamespace(block=5))[:3] == ("", "", [])      # (nothing to look at: a stand-in)


def test_two_in_a_launch_are_the_ruler():
    """What two conversations in one launch are off from each alone is how the model rounds; twice that is all right for all of them, more is not, and never more than a quarter."""
    at = lambda four, two: lambda x: x * (1 + (four if len(x) == 20 else two))  # noqa: E731
    assert [_look(at(*v))[0] == "" for v in ((0.05, 0.05), (0.2, 0.03), (0.24, 0.0), (0.26, 0.0), (0.3, 0.3), (0.24, 0.3))] == [True, True, True, False, False, True]
    often = iter(range(1000))
    now_and_then = lambda n: lambda x: x if len(x) < 20 or next(often) % 6 < n else x * 1.5  # noqa: E731
    assert [_look(now_and_then(n))[0] == "" for n in (6, 2)] == [True, False]     # (a fault in four draws of six does not hide behind the two others)

    class Tastes(Heads):
        """Launches of all of them like another token best, by a little."""

        def heads(self, token, pos, talk):
            x, said = super().heads(token, pos, talk)
            if len(token) == TALKS and (next(self.turn) < self.n or self.n == 6):      # (the first draws of the look, or every launch: the counter-check's, too)
                said = said.clone()
                said[..., 8] *= 1.05
            return x, said

    for n, fits in ((0, True), (3, True), (6, False)):                      # (in none, three, all of six draws; far within what rounding may do)
        other = Tastes()
        other.n, other.turn = n, iter(range(1000))
        why, seen = _look(drafter=other)[:2]
        alike, all_ = map(int, re.search(r"best at (\d+) and (\d+) of", seen).groups())
        assert (why == "") == fits and (alike == all_ == 120 if n == 0 else 0.3 * all_ < alike < 0.8 * all_ if n == 3 else 6 * alike < all_ == 480), seen
    turns = iter(range(1000))

    def another_expert(x):
        k = next(turns) % 5                                                 # (two experts all but alike: now this conversation has the other one, now that)
        x[5 * k: 5 * k + 5] *= 1.3
        return x

    assert _look(another_expert)[1].count("0.0e+00") >= TALKS


def test_chance_does_not_send_them_two_by_two():
    """As the card does it: every other draw of four in a launch goes another way than alone, one of six with two in a launch, and is off by more than any bound then; which ones is another start's own. RED before (one look, half as often as
    two): one start in four sent two launches for that alone. Whose rows are wrong in every draw is found all the same, and a fault in four draws of six, where it hits all of them."""
    def start(k, spoil=None, faults=0.0):
        def way(x):
            n = len(x) // 5
            for c in range(n):
                luck = random.Random(f"{k} {n} {float(x[5 * c, 0]):.4f}")        # (the same numbers go the same way for as long as the server runs)
                if luck.random() < (0.51 if n == TALKS else 0.17):
                    x[5 * c: 5 * c + 5] *= 1.6
                if n == TALKS and (c == spoil or luck.random() < faults):
                    x[5 * c: 5 * c + 5] *= 3.0
            return x

        why, seen = _look(way)[:2]
        return why == "", int(re.search(r"of (\d+) draws", seen)[1])

    right, draws = zip(*(start(k) for k in range(80)))
    assert all(right) and {6, 12} <= set(draws) and 0.05 < sum(d > 6 for d in draws) / 80 < 0.4, draws
    assert [start(k, spoil=c) for k in range(6) for c in range(TALKS)] == [(False, 24)] * 6 * TALKS
    assert sum(start(k, faults=2 / 3)[0] for k in range(40)) <= 3


def test_a_conversation_s_rows_follow_its_own_window_alone():
    """The counter-check: a launch whose rows do not follow the windows at all, and one in which a conversation sees a little of the one before it."""
    class Stale(Heads):
        """The windows as they were when somebody was last alone in a launch."""

        def heads(self, token, pos, talk):
            if len(token) == 1:
                self.kept = self._all.clone()
            now, self._all = self._all, self.kept
            try:
                return super().heads(token, pos, talk)
            finally:
                self._all = now

    class Leaks(Heads):
        def heads(self, token, pos, talk):
            x, said = super().heads(token, pos, talk)
            if len(token) == TALKS:
                x = x + self.much * x.roll(5, 0)
            return x, said

    for much, fits in ((0.0, True), (0.5, False), (0.01, False)):                 # (one part in a hundred: less than the ruler allows, and the larger window shows it)
        leaks = Leaks()
        leaks.much = much
        why, seen = _look(drafter=leaks)[:2]
        assert (why == "") == fits, seen
    why = _look(drafter=Stale())[0]
    assert "another window of one changes its rows by 0.0e+00" in why


# ---- a card: the recordings themselves
class KnownOnes(AH.Known):
    """:class:`Known` for several conversations: a table of answers for each."""

    def __init__(self):
        super().__init__()
        self.answers = torch.zeros((TALKS, AH.CTX + 16), dtype=torch.int64, device=DEV)
        self.of = {}

    def propose_for(self, token, pos, talk):
        n = int(token.shape[0])
        if self.embed is not None:
            ids = torch.cat([token[:, None], self.noise[None].expand(n, -1)], 1).flatten()
            self.wrong += (self.embed(ids).float() != self.table[ids].float()).any()
        at, talk = (pos[:, None] + self.next).clamp_max(AH.CTX + 15), torch.full_like(pos, talk) if isinstance(talk, int) else talk
        t, odd = self.answers[talk[:, None], at], at * 7919 % 10
        return torch.where(odd < 2, (t + 1) % VOCAB, t), torch.where(odd < 3, 0.3, 0.97).float()

    def propose(self, token, pos, talk=None):
        ids, sure = self.propose_for(token, pos, talk)
        return ids[0], sure[0]


@pytest.mark.parametrize("said,launches", [("1", 1), ("0", 2)])
def test_the_recordings_of_the_drafter_for_all(monkeypatch, said, launches):
    """A round's parts -> the launches behind it: one for all of them; with the switch at 0, or where the look says no, two for more than two."""
    monkeypatch.setenv(DS.ENV_AT_ONCE, said)
    for why in ("", "conversation by conversation ..."):
        made = []

        class Graph:
            def pool(self):
                return "pool"

        @contextlib.contextmanager
        def taking(g, pool=None):
            made.append(g)
            yield

        me = types.SimpleNamespace(drafter=types.SimpleNamespace(short=False), fixed=types.SimpleNamespace(talks=TALKS), home=torch.device("cpu"), rounds_ahead=None, _drafts_apart=lambda: (why, "seen"), _draft=lambda: calls.append("one"),
                                   _draft_for=lambda first, n: calls.append((first, n)), draft_picks=None, draft_meter=None, _draft_whole=None, _draft_keeping=None)
        calls = []
        monkeypatch.setattr(S, "GUESS", False)
        monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph), monkeypatch.setattr(torch.cuda, "graph", taking), monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
        S.DeepseekV41ForCausalLM.decode_graphs_captured(me)
        got, twos = me._draft_graphs, me._draft_twos
        n, more = launches if not why else 2, [(2, 1), (2, 2)]
        assert [len(got[p]) for p in range(5)] == [1, 1, 1, n, n] and me._draft_graph is got[0][0]
        assert calls == [c for c in ("one", (0, 1), (0, 2), *([(0, 3), (0, 4)] if n == 1 else []), *more) for _ in range(3)] and len(made) == (7 if n == 1 else 5)
        assert (twos is None) == (n == 2) and [len((twos or got)[p]) for p in range(5)] == [1, 1, 1, 2, 2] and (twos or got)[3][0] is (twos or got)[4][0] is got[2][0]     # (the first two's reads the round for all of them)
        for word in ("0", "1"):                                  # the switch file: the launches of a round follow it, where there are both
            monkeypatch.setenv(DS.ENV_AT_ONCE, word)
            assert S.DeepseekV41ForCausalLM._drafting(me) is (twos if twos is not None and word == "0" else got)
        monkeypatch.setenv(DS.ENV_AT_ONCE, said)


class Tape:
    """A recording where there is no card: the calls that were made while it was taken, made again."""
    on = None

    def __init__(self):
        self.calls = []

    def pool(self):
        return None

    def replay(self):
        for f in self.calls:
            f()


class Beside:
    """A stream or an event where everything runs at once."""

    def __init__(self, **kw):
        pass

    def record(self, *a):
        pass

    wait_stream = wait_event = synchronize = record

    def query(self):
        return True

    def elapsed_time(self, other):
        return 1.0


@pytest.fixture
def any_card(monkeypatch):
    """The card; or on the CPU everything a recording needs of one, at once and in order. (The rows of a round's drafts stand in front of its launch then: nobody lays them beside it.)"""
    if DEV != "cpu":
        return
    from flliper.srt import formhp_devorder

    @contextlib.contextmanager
    def taking(g, pool=None):
        Tape.on = g
        yield
        Tape.on = None

    def taped(name, real):
        def call(self, *a):
            def again():
                if name.startswith("_draft") and self.draft_embeds is not None:               # (the host lays the drafter's row as soon as the round has named the token)
                    self.feed_drafter(*self.next_token.tolist())
                real(self, *a)

            if Tape.on is not None:
                Tape.on.calls.append(again)
            return real(self, *a)

        return call

    M = S.DeepseekV41ForCausalLM
    for name in ("_round_step", "_draft", "_draft_for", "_name", "_name_parts"):
        monkeypatch.setattr(M, name, taped(name, getattr(M, name)))
    for name, what in dict(CUDAGraph=Tape, graph=taking, synchronize=lambda *a: None, current_stream=lambda *a: Beside(), stream=lambda s: contextlib.nullcontext(), Event=Beside).items():
        monkeypatch.setattr(torch.cuda, name, what)
    monkeypatch.setattr(formhp_devorder, "own_stream", lambda *a: Beside())


@pytest.mark.parametrize("who,filed", [((0, 2), True), ((3, 1, 2), False), ((2, 0, 3, 1), True), ((0,), True), ((1,), False)])
def test_together_on_the_card(toy, any_card, who, filed):
    """ZEIT: the recorded rounds of several conversations, or of one alone, launched one behind the other: every token is the sequence form's, the places of the others are not touched, and no gate has given up."""
    import time

    room = []

    def fixed(text, _ctx, wide):
        fx = Fixed(text, CTX, wide=wide, most=ROWS)
        room.append(Room(fx._mine(), who))
        fx.share(TALKS, room[0].all)
        return fx

    class Recorded(AH.OnCard):
        rows, ends, comes, goes, decode, answer = Several.rows, Several.ends, Several.comes, Several.goes, Several.decode, AH.Served.answer

        def __init__(self):
            self.whose, self.judges, self.said, self.states, self.ended = None, {}, {}, {}, set()
            self.card, self.used = types.SimpleNamespace(idle=lambda: None), set()
            super().__init__(toy, False, filed)
            self.ahead.late_rows &= DEV != "cpu"

        def launch(self, rung, launched, posted, begun, out=None):
            self.used.add(rung % S.RUNG > S.APART)
            return super().launch(rung, launched, posted, begun or Beside(), out)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(AH, "Fixed", fixed), mp.setattr(AH, "Known", KnownOnes)
        x = Recorded()
    s = x.s
    if 0 not in who:
        room[0].bytes[: room[0].step] = 255                                        # (a recording's own runs write into the first conversation's rows: they are nobody's again)
    for k in who:
        x.comes(k, text_of(9 + 17 * k, k), 100)
        x.oracle.answers[k] = x.oracle.answer
    n, first = 0, True
    s.stats.update(rounds=0, rows=0, tokens=0)
    t0 = time.perf_counter()
    while min(len(x.said[k]) for k in who) < 60:
        x.decode(who, first)
        n, first = n + 1, False
    x.ahead.land()
    said = sum(len(x.said[k]) - 2 for k in who)
    print(f"ZEIT {len(who)} Gespraeche: {n} Schritte, {said} Token, {said / s.stats['rounds']:.2f} Token je Runde zu {s.stats['rows'] / s.stats['rounds']:.2f} Zeilen, {(time.perf_counter() - t0) * 1e3 / n:.1f} ms je Schritt (mit der Pruefung)", flush=True)
    assert room[0].untouched(*who) and all(int(g.count[1]) == 0 for g in (s.fixed.gate, s.embeds, s.draft_embeds) if g is not None) and int(x.oracle.wrong) == 0
    # (where one after the other is quicker the first place's conversation has rounds by its own recordings between the others')
    assert x.used == {False} if who == (0,) else True in x.used and (0 in who or x.used == {True}), x.used
    assert DEV == "cpu" or said > 1.3 * len(who) * s.stats["rounds"]                # (how many tokens a round computes follows from what rounds take: a card's)
