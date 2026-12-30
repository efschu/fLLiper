# SPDX-License-Identifier: Apache-2.0
"""Rounds of DeepSeek-V4.1 whose drafts are drawn, by the server's own code (models/deepseek_v41_ahead, _widths, _take, _markov.Draws; the card is played as in test_deepseek_v41_ahead_1227): every row takes the draft that lies behind
it and what it was drawn from, whoever sits a round out; and the tokens of the texts come as often as the model's own rows say, although how sure the drafter is of a draft hangs on the token in front of it."""
import math
import random
import types

import pytest
import test_deepseek_v41_ahead_1227 as AH
import test_deepseek_v41_together_1228 as TO
import torch
from test_deepseek_v41_ahead_1227 import _nobody_owes_the_next_test_a_row, played, text_of, toy  # noqa: F401
from test_deepseek_v41_ride_1229 import Reads
from test_deepseek_v41_step_1227 import VOCAB, first_of_equals, torch_forms  # noqa: F401

from flliper.srt.models import deepseek_v41_ahead as A
from flliper.srt.models import deepseek_v41_markov as M
from flliper.srt.models import deepseek_v41_take as T
from flliper.srt.models import deepseek_v41_widths as W
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=240, suite="base-a-test-cpu")
TALKS, OFF = TO.TALKS, 1 << 30
#: what the drafter says behind a token, whatever came before it
TASTE = torch.randn((VOCAB, VOCAB), generator=torch.Generator().manual_seed(12), dtype=torch.float32) * 0.3
#: ms of a round: the second row is dear and the ones behind it are not, so that a look at what follows from a draft would pay
MS = {1: 10.0, 2: 14.0, 3: 14.6, 4: 15.2, 6: 16.4, 8: 17.5, 12: 21.0, 16: 25.0, 20: 29.0, 24: 33.0}


class Dice(AH.Oracle):
    """A drafter that draws: from a taste of its own, and it is sure of a draft behind an even token and unsure behind an odd one. (Its first word is about the known token, which is what it is.) ``other``
    = (run, i): there it says the contrary of all behind draft i, as if that one had been another token; ``said``: the drafts of each run."""
    other = None

    def __init__(self, right, seed):
        super().__init__(right, seed)
        self.draws, self.ran, self.of, self.said = M.Draws(TALKS, 5, VOCAB, torch.device("cpu"), seed=seed), 0, {}, []

    def propose(self, token, pos, talk=None):
        ids, sure = self.propose_for(token, pos, torch.tensor([talk or 0]) if not torch.is_tensor(talk) else talk)
        return ids[0], sure[0]

    def propose_for(self, token, pos, talk):
        self.ran += 1
        ids, sure = [token.to(torch.int64)], []
        for i in range(5):
            sure.append(torch.tensor([(int(p) * 7919 % 100) / 180.0 + 0.02 for p in pos]) if i == 0 else torch.where(ids[-1] % 2 == 0, 0.95, 0.05))
            ids.append(self.draws.pick(TASTE[ids[-1]].clone(), talk.to(torch.int64), i))
        if self.other is not None and self.ran == self.other[0]:
            sure[self.other[1] + 1:] = [1.0 - s for s in sure[self.other[1] + 1:]]
        self.said.append(torch.stack(ids[1:], 1).tolist())
        return torch.stack(ids[1:], 1), torch.stack(sure, 1).float()


class Drawing(TO.Several):
    """The server, whose conversations have the temperatures ``heats``; what every row named and how likely an even token was there, for the rows whose token stands."""

    def __init__(self, toy, seed, heats, open_=range(TALKS)):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(TO, "Oracles", Dice)
            super().__init__(toy, seed, open_=open_)
        s = self.s
        s.taker, self.heats, self.log, self.off, self.var, self.kept, self.sat, self.took, self.went = T.Taker(False), heats, [], 0.0, 0.0, 0, 0, [0, 0], []
        real, launch, settle, self.dropped = self.ahead._hear, self.ahead._launch, self.ahead._settle, {}

        def hear(r):
            real(r)
            even, names = self.log.pop(0)
            for p in r.parts:
                for j, t in enumerate(names[p.row: p.row + len(p.said)]):
                    e = float(even[p.row + j])
                    self.off, self.var, self.kept = self.off + (t % 2 == 0) - e, self.var + e * (1 - e), self.kept + 1

        def launched(who, counts, *more):
            self.sat += len(self.who) - len(who)
            self.went.append([(w.i, n, list(w.ids[:5])) for w, n in zip(who, counts)])
            for w, n in zip(who, counts):                                     # (drafts that ride a second time, their round was given up: whether they may still be taken for drawn ones, :meth:`draw` says)
                assert w.drawn == (len(w.ids) if w.heat and w.match == 0 else 0) or self.dropped.get(id(w)) == w.ids and w.drawn == 0
            return launch(who, counts, *more)

        def settled(asked=None):
            out = self.ahead.out
            settle(asked)
            self.log.clear()                                                  # (the round that is given up has named its tokens, and nobody hears them)
            self.dropped = {id(p.who): p.who.ids for p in out.parts} if out is not None else {}

        self.ahead._hear, self.ahead._launch, self.ahead._settle = hear, launched, settled

    def heat(self, i):
        return self.heats[self.who[i]]

    def draw(self, rows):
        s, n = self.s, len(rows)
        heat = [self.heats[self.who[i]] for i in (self.whose or (0,) * n)]
        at, x = s.round_draft[:n].tolist(), s.round_words[1: n + 1].tolist()
        for r, d in enumerate(at):
            if d >= 0:                                                        # the draft that lies behind this row, the row it came from, and its temperature: they belong together
                assert heat[r] > 0 and d // 5 == int(s.round_talk[r]) and torch.equal(self.oracle.draws.rows[d], TASTE[int(s.round_ids[r])]) and float(self.oracle.draws.heat[d]) == pytest.approx(heat[r]) and x[r] < VOCAB
                self.took[0] += 1
        info = types.SimpleNamespace(temperatures=torch.tensor([h or 1.0 for h in heat]), top_ks=torch.tensor([OFF if h else 1 for h in heat]), top_ps=torch.ones(n), min_ps=torch.zeros(n))
        said = s.take_rows(rows, info)
        self.took[1] += sum(d >= 0 and int(said[r]) == x[r] for r, d in enumerate(at))
        p = torch.stack([torch.softmax(row.double() / h, 0) if h else torch.nn.functional.one_hot(row.argmax(), VOCAB).double() for row, h in zip(rows, heat)])
        self.log.append((p[:, ::2].sum(1), said.tolist()))
        return said

    keeps = False                                                             # the round that is out when a prompt comes is heard to its end

    def comes(self, talk, ids, n=90):
        if not self.heats[talk]:
            return super().comes(talk, ids, n)                                # (its answer is known, and it is held against that)
        s = self.s
        self.ahead.land(self.keeps)
        s.fixed.lies(None)
        s.turn_to(talk)
        st = s.fixed.state()
        x = self.text.rows(torch.tensor(ids), st, self.emb[ids])[-1:] @ self.w.get("head")
        st.keep()
        s.fixed.lies(st)
        self.states[talk], self.said[talk], self.judges[talk] = st, [len(ids), int(x.argmax())], types.SimpleNamespace(says=lambda t: None)


class Riding(Reads, Drawing):
    """... whose prompts are read by rounds, with the others' next tokens in them."""

    def begun(self, slot, ids, token, n):
        self.said[slot], self.judges[slot] = [len(ids), token], types.SimpleNamespace(says=lambda t: None)


def _paces(s, dear):
    """Every round costs what the table says; those of several conversations ``dear`` times as much."""
    for k, pace in enumerate(s.paces):
        pace.ms = lambda n, k=k: MS[n] * (dear if k else 1.0)


def _written(toy, heats, seed, until, dear=1.0, who=range(TALKS), guest=None, how="given up"):
    """Texts of the conversations ``who``, begun anew when their room is full, until ``until`` tokens stand. ``guest``: one more, with a new prompt every few steps, in front of which the round that is out is given up, or ``how`` =
    "kept": heard to its end, or "ridden": and the prompt is read by rounds in which the others' next tokens ride."""
    torch.manual_seed(seed)
    g, x, said = random.Random(seed), None, dict(off=0.0, var=0.0, kept=0, sat=0, took=[0, 0], again=0, rounds=0, keeps=0, rides=0)
    while said["kept"] < until:
        x = (Drawing if how == "given up" else Riding)(toy, seed + said["rounds"], heats)
        x.keeps = how != "given up"
        _paces(x.s, dear)
        for k in who:
            x.comes(k, text_of(9 + 11 * k, g.randrange(1000)))
        first, steps = True, 0
        while max(len(x.said[k]) for k in who) < (85 if len(who) > 1 else 200):
            if guest is not None and steps % 3 == 0:
                if guest in x.states:
                    x.goes(guest)
                prompt = text_of(9 + steps % 7, g.randrange(1000))
                x.reads(prompt, slot=guest) if how == "ridden" else x.comes(guest, prompt)
                first = True
            x.decode([*who, *(() if guest is None else (guest,))], first)
            said["again"] += len(x.dropped)
            first, steps = False, steps + 1
        x.ahead.land()
        for n in ("off", "var", "kept", "sat"):
            said[n] += getattr(x, n)
        said["took"] = [a + b for a, b in zip(said["took"], x.took)]
        said["rounds"], said["keeps"], said["rides"] = said["rounds"] + x.launched, said["keeps"] + x.ahead.keeps, said["rides"] + x.ahead.rides
    return said, x


@played
@pytest.mark.parametrize("heats,dear", [((1.0, 0.7, 1.5, 1.0), 1.0), ((1.0, 0.0, 0.6, 1.0), 2.6)], ids=["all of them", "one takes the likeliest, some sit out"])
def test_even_tokens_come_as_often_as_they_should(toy, heats, dear):
    """Summed over all tokens that stand: how often an even one came, against how likely it was in its row. Whoever has no temperature gets the answer he gets alone (the judge of together_1228)."""
    said, x = _written(toy, heats, 5, 3000, dear)
    assert abs(said["off"]) < 4.0 * math.sqrt(said["var"]), said
    assert said["took"][0] > 800 and 0.4 < said["took"][1] / said["took"][0] < 0.95 and (said["sat"] > 20) == (dear > 1), said
    assert x.oracle.draws.want.tolist() == pytest.approx(list(heats))


@played
@pytest.mark.parametrize("place", [0, 2])
def test_and_so_they_do_with_one_alone(toy, place):
    """In the first place, whose rounds have recordings of their own, and in another one."""
    said, _x = _written(toy, {place: 1.5}, 5, 6000, who=[place])
    assert abs(said["off"]) < 4.0 * math.sqrt(said["var"]) and said["took"][0] > 1200, said


@played
def test_and_so_they_do_where_everybody_sits_out_every_other_round(toy, monkeypatch):
    """Two whose common rounds are far too dear: one after the other, and whoever waits keeps the drafts he has and goes on with them. What is usual is all new after every round here (``NEW`` = 1), which is where it shows if somebody's
    waiting drafts are among what is usual for them."""
    monkeypatch.setattr(W.Usual, "NEW", 1.0)
    said, _x = _written(toy, {0: 1.5, 1: 1.5}, 5, 6000, dear=9.0, who=[0, 1])
    assert abs(said["off"]) < 4.0 * math.sqrt(said["var"]) and said["took"][0] > 1200 and said["sat"] > 0.9 * said["rounds"], said


@played
def test_and_so_they_do_when_prompts_come_in_between(toy):
    """In front of another one's prompt the round that is out is given up, and its drafts ride once more behind it. By then the drafter has written the next ones' rows where theirs were."""
    said, _x = _written(toy, {0: 1.5, 1: 1.0, 3: 1.2}, 5, 3000, who=[0, 1], guest=3)
    assert abs(said["off"]) < 4.0 * math.sqrt(said["var"]) and said["took"][0] > 500 and said["again"] > 50, said


@played
@pytest.mark.parametrize("how", ["kept", "ridden"])
def test_and_so_they_do_when_that_round_is_kept(toy, how):
    """It is heard to its end, and the proposals behind it are the next round's, drawn ones: the drafter has written their rows behind that very round. And those behind a round that has read a prompt."""
    said, _x = _written(toy, {0: 1.5, 1: 1.0, 2: 1.2}, 5, 6000, who=[0, 1], guest=2, how=how)
    assert abs(said["off"]) < 4.0 * math.sqrt(said["var"]) and said["took"][0] > 1000 and said["again"] == 0, said
    assert said["keeps"] - said["rides"] > 100 and (said["rides"] > 100) == (how == "ridden"), said


@played
def test_a_ride_that_breaks_off_behind_the_drafter(toy):
    """... has written the next drafts' rows where those of the ones that rode were: these ride once more, and nobody takes them for drawn ones. RED before (:meth:`Drawing.draw`: the row a draft is said to come from)."""
    x = Riding(toy, 5, {0: 1.5, 1: 1.0, 2: 1.2})
    x.keeps = True
    for k in (0, 1):
        x.comes(k, text_of(9 + 11 * k, k))
    for i in range(4):
        x.decode([0, 1], i == 0)
    real, broke = x.ahead._hear, []

    def hear(r):
        if x.reading and not broke:
            broke.append(1)
            x.card.run()
            x.log.clear(), x.dropped.update({id(p.who): p.who.ids for p in r.parts})
            raise OSError("its rows did not come")
        return real(r)

    x.ahead._hear = hear
    with pytest.raises(OSError):
        x.reads(text_of(30, 5), slot=2)
    assert broke and all(w.drawn == 0 and w.ids for w in x.ahead._had)
    x.reads(text_of(30, 5), slot=2)
    for i in range(6):
        x.decode([0, 1, 2], i == 0)


@played
def test_who_sits_out_goes_on_whatever_his_drafts_say(toy, monkeypatch):
    """The same talk twice; in the second one the drafter's word behind draft i of one conversation is the contrary, as if that draft had been another token. Every round up to the one in which these drafts may ride, after one its conversation
    has sat out, is the same, and there draft i rides or stays all the same. (The ones behind it may do as they like: they may hang on it.)"""
    monkeypatch.setattr(W.Usual, "NEW", 1.0)

    def talk(other):
        torch.manual_seed(4)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(Dice, "other", other)
            x = Drawing(toy, 8, {0: 1.5, 1: 1.5})
            _paces(x.s, 9.0)
            for k in (0, 1):
                x.comes(k, text_of(9 + 11 * k, k))
            for i in range(34):
                x.decode([0, 1], i == 0)
            x.ahead.land()
        return x

    was, rode, other = talk(None), 0, 0
    for run in range(5, 25):
        drafts = was.oracle.said[run - 1][0]
        at = next((i for i, r in enumerate(was.went) if any(ids == drafts for _i, _n, ids in r)), None)
        for i in () if at is None else (0, run % 3 + 1):
            now = talk((run, i))
            (w, n, ids), (v, m, same) = was.went[at][0], now.went[at][0]
            assert now.oracle.said[run - 1][0] == drafts == ids == same and v == w and now.went[: at] == was.went[: at] and (n - 1 > i) == (m - 1 > i), (run, i, at, was.went[at], now.went[at])
            rode, other = rode + (n - 1 > i), other + (n != m)
    assert rode > 5 and other > 3                                             # (drafts do ride, and what is behind them does hang on them)


@played
def test_a_width_out_of_the_whole_list_makes_even_tokens_more_frequent(toy, monkeypatch):
    """MUTANT: the width as it is chosen where nothing was drawn, by all the drafter has said. A draft then rides more often if it is even, and the text has more even tokens than the model gives it."""
    real = W.Said.__init__
    monkeypatch.setattr(W.Said, "__init__", lambda self, sure, drawn=0, guess=(), more=None: real(self, sure))
    said, _x = _written(toy, {0: 1.5}, 5, 6000, who=[0])
    assert said["off"] > 5.0 * math.sqrt(said["var"]), said


@played
def test_what_is_usual_is_asked_once_for_the_same_drafts(toy, monkeypatch):
    """Who sits a round out has the same drafts for the next one. By then what is usual has heard how sure the drafter is of them, which follows from their tokens: asked again, it would let them ride by what they are."""
    said, asked, real = [], {}, W.Said

    class Seen(real):
        def __init__(self, sure, drawn=0, guess=(), more=None):
            super().__init__(sure, drawn, guess, more)
            said.append((drawn, tuple(guess)))

    monkeypatch.setattr(A.widths, "Said", Seen)
    grown, again = A.Ahead._grown, 0

    def looked(self, on, most):
        nonlocal again
        said.clear()
        got = grown(self, on, most)
        for w, (drawn, guess) in zip(on, said):                              # (the first ones are of all of them, in their order)
            if drawn:
                key = id(w), w.at, tuple(w.ids[:5])
                again += key in asked
                assert asked.setdefault(key, guess) == guess, "the same drafts, and something else is usual"
        return got

    monkeypatch.setattr(A.Ahead, "_grown", looked)
    _written(toy, (1.0, 0.0, 0.6, 1.0), 5, 900, 2.6)
    assert again > 10


@played
def test_a_request_without_a_temperature_behind_one_that_had_one(toy):
    """The place's next request is greedy: its drafts are the drafter's likeliest again, no row takes one of them for a drawn one, and its answer is the one it gets alone."""
    torch.manual_seed(3)
    x = Drawing(toy, 3, {1: 1.0, 2: 0.0})
    x.comes(1, text_of(30, 1)), x.comes(2, text_of(21, 2))
    x.decode([1, 2], True)
    for _ in range(30):
        x.decode([1, 2])
    assert x.took[0] > 5
    x.goes(1)
    x.heats, x.log, n = {1: 0.0, 2: 0.0}, x.log, x.took[0]
    x.ahead.land()
    x.log.clear()
    x.comes(1, text_of(17, 3))
    x.decode([1, 2], True)
    for _ in range(12):
        x.decode([1, 2])
    assert x.took[0] == n and x.oracle.draws.want.tolist()[1:3] == [0.0, 0.0] and all(w.drawn == 0 and w.heat == 0.0 for w in x.ahead.who)


def test_the_words_name_the_draft_behind_each_row():
    """Which of the conversations' drafts lies behind a row: the first ones of each part, as many as were drawn, by the place of the conversation; none behind a part's last row, nor behind copies."""
    from flliper.srt.models import deepseek_v41_server as S

    R, P = 24, 4
    me = types.SimpleNamespace(fixed=types.SimpleNamespace(most=R, talks=P, wide=16), round_words=torch.zeros(4 * R + 2 * P + 1), drafter=types.SimpleNamespace(block=5))
    of = lambda parts, drawn=(): S.DeepseekV41ForCausalLM.words_of(me, [(w, 100 * w, list(range(n))) for w, n in parts], 7, None, drawn)  # noqa: E731
    w = of([(2, 4), (0, 1), (3, 8)], [5, 5, 5])
    assert w[-1] == 7 and w[3 * R + 2 * P: 4 * R + 2 * P].tolist() == [10, 11, 12, -1, -1, 15, 16, 17, 18, 19, -1, -1, -1] + [-1] * 11
    assert of([(2, 4), (1, 3)], [0, 5])[3 * R + 2 * P: 4 * R + 2 * P].tolist() == [-1] * 4 + [5, 6, -1] + [-1] * 17
    assert (of([(2, 4), (1, 3)])[3 * R + 2 * P: 4 * R + 2 * P] == -1).all()
    me.fixed.wide, me.fixed.most, R = 6, 6, 6
    me.round_words = torch.zeros(4 * R + 2 * P + 1)
    assert of([(1, 6)], [5])[3 * R + 2 * P: 4 * R + 2 * P].tolist() == [5, 6, 7, 8, 9, -1]


def test_a_request_says_its_temperature():
    """The likeliest token stands in a request's parameters as top-k 1 at a temperature of 1."""
    from flliper.srt import formhp_rounds_ahead as RA

    d = object.__new__(RA.Decode)
    d.reqs = [types.SimpleNamespace(sampling_params=types.SimpleNamespace(top_k=k, temperature=t)) for k, t in ((1, 1.0), (-1, 0.7), (OFF, 1.5), (40, 0.6), (-1, 0.0))]
    assert [d.heat(i) for i in range(5)] == [0.0, 0.7, 1.5, 0.6, 0.0]


def test_the_model_draws_only_where_somebody_can_take(monkeypatch):
    """Without the taker, or with its switch at 0, no request that begins has its drafts drawn; a server that draws none takes its rows from the sampler."""
    from flliper.srt.models import deepseek_v41_server as S

    me = types.SimpleNamespace(drafter=types.SimpleNamespace(draws=M.Draws(2, 5, 8, torch.device("cpu"))), taker=T.Taker(False), round_draft=torch.full((4,), -1), round_words=torch.zeros(20, dtype=torch.int64))
    heat = lambda t: S.DeepseekV41ForCausalLM.draw_heat(me, 1, t)  # noqa: E731
    rows = lambda: S.DeepseekV41ForCausalLM.take_rows(me, torch.randn(2, 8), types.SimpleNamespace(temperatures=torch.ones(2), top_ks=torch.full((2,), OFF), top_ps=torch.ones(2), min_ps=torch.zeros(2)))  # noqa: E731
    assert heat(0.7) == 0.7 and float(me.drafter.draws.want[1]) == pytest.approx(0.7) and rows().shape == (2,)
    monkeypatch.setenv(T.ENV, "0")
    assert heat(0.7) == 0.0 and float(me.drafter.draws.want[1]) == 0.0 and rows() is None
    monkeypatch.delenv(T.ENV)
    monkeypatch.setenv(M.ENV_DRAW, "0")
    assert heat(0.7) == 0.0 and rows().shape == (2,)                          # (the rows are taken all the same: by the quicker launches)
    monkeypatch.delenv(M.ENV_DRAW)
    me.taker = None
    assert heat(0.7) == 0.0 and rows() is None
    me.drafter = types.SimpleNamespace()
    assert heat(0.7) == 0.0
    assert A.Talker(None).heat == 0.0
