# SPDX-License-Identifier: Apache-2.0
"""Answers beside a prompt (models/deepseek_v41_ahead: ``land(hold)``, ``ride``; models/deepseek_v41_read): the round that is on its way when it comes is kept, their next tokens ride in the rounds that read it, and the scheduler
hears of all of them behind it. Every token is the one the conversation has alone; the played card of test_deepseek_v41_ahead_1227 runs behind the host."""
import contextlib
import random
import types

import pytest
import test_deepseek_v41_together_1228 as TO
import torch
from test_deepseek_v41_ahead_1227 import NOISE, _nobody_owes_the_next_test_a_row, text_of, toy  # noqa: F401
from test_deepseek_v41_step_1227 import DEV, first_of_equals, torch_forms  # noqa: F401
from test_deepseek_v41_together_1228 import CTX, TALKS, Fixed, Judge, Several

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_ahead as A
from flliper.srt.models import deepseek_v41_read as R
from flliper.srt.models import deepseek_v41_server as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(DEV != "cpu", reason="the card is played on the CPU")


#: ms a row of a round takes in these worlds (what is chosen by it is written down below)
ROW = 0.95


class Reads:
    """A world of several conversations with the recordings for prompts, whose scheduler has a short one read by rounds."""

    def __init__(self, *a, **kw):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(TO, "Fixed", lambda text, ctx, wide, most: Fixed(text, ctx, wide=wide, most=most, reads=128))
            super().__init__(*a, **kw)
        s = self.s
        s._no_pass = lambda: None
        s.reader = R.Reader(s, self._alone)
        s.reader.price.ride = lambda w: R.ROUND + ROW * w + R.HEARD                    # (said, not timed)
        s.reader.price.round = lambda w: R.ROUND + ROW * w
        self.widths, self.breaks = [], None
        unload = self.ahead._unload
        self.ahead._unload, self.ahead._still = lambda cargo, first: self.card.put(lambda: unload(cargo, first)), self.card.run
        for k, pace in enumerate(s.paces):
            pace.ms = pace.lately = lambda n, k=k: R.ROUND + ROW * n + k

    def _alone(self, rung):
        """A round that reads a prompt by itself."""
        assert not self.card.todo, "read while an answer's round was on the card"
        self.widths.append((self._rows(rung), ()))
        self.card.passed.clear(), self.s._round_step(rung, None), self.card.passed.clear()

    @staticmethod
    def _rows(rung):
        n = rung % S.RUNG
        return S.READ_TOKENS[n - S.READ] if n >= S.READ else n % S.APART

    def launch(self, rung, launched, posted, begun):
        if self.reading:
            self.widths.append((self._rows(rung), tuple(self.whose)))                           # (its rows, and which answers have some of them)
            if self.breaks is not None and self.breaks():
                self.prepared = 0
                raise OSError("no more")
        return super().launch(rung, launched, posted, begun)

    reading, strength = False, 0.0

    def rows(self, whose, more=0):
        self.whose = whose

    def goes_on(self, i, scale=None):
        return self.who[i] in self.states

    def reads(self, ids, n=36, first=0, slot=None):
        """A prompt comes while the others decode: read by rounds, as the scheduler has it read. -> the place it is in"""
        s, slot = self.s, slot if slot is not None else next(k for k in range(TALKS) if k not in self.states)
        s._states = {k: st for k, st in self.states.items() if k != slot}
        self.ahead.land(hold=True)
        assert not self.card.todo
        self.ahead.land()
        req = types.SimpleNamespace(rid="r", origin_input_ids=ids, output_ids=[], projection_scale=self.strength)
        self.reading = True
        try:
            row = s.reader.read(torch.tensor(ids), first, slot, req, s.reader.begins())
        finally:
            self.reading = False
        st = s._states[slot]
        assert not self.card.todo and st.pos == len(ids) and row.shape == (1, self.w.get("head").shape[1])
        assert st.talk == slot
        self.states[slot] = st
        self.begun(slot, ids, int((row[0] + NOISE[len(ids) - 1] if self.hot else row[0]).argmax()), n)
        return slot

    def begun(self, slot, ids, token, n):
        """The answer behind the prompt begins with ``token``."""
        self.answer(ids, n)
        self.oracle.of[slot] = self.oracle.answer
        self.said[slot], self.judges[slot] = [len(ids), token], Judge(self, list(ids) + [token])


class Riding(Reads, Several):
    pass


def told(x):
    return {k: len(v) for k, v in x.said.items()}


#: (a world takes seconds to make: where the number of answers has no part in it there are two of them)
two = pytest.mark.parametrize("beside", [(2, 0.7, True)], ids=["two, drawn"], indirect=True)


@pytest.fixture(params=[(1, 0.9, False), (2, 0.7, True), (3, 0.8, False)], ids=["one answer", "two, drawn", "three"])
def beside(request, toy):  # noqa: F811
    """A world in which so many answers have begun."""
    n, right, hot = request.param

    def make(seed=0, steps=5, **kw):
        x = Riding(toy, seed, right, hot, **kw)
        for k in range(n):
            x.comes(k, text_of(20 + 9 * k, k), 45)
        for i in range(steps):
            x.decode(range(n), i == 0)
        x.n = n
        return x

    return make


@pytest.mark.parametrize("new", [1, 14, 30, 100, 150])
def test_every_answer_is_the_one_it_is_alone(beside, new):
    x = beside(seed=new)
    was, dropped = told(x), x.ahead.dropped
    k = x.reads(text_of(new, 50 + new))
    assert x.ahead.dropped == dropped and x.ahead.keeps >= 1 and told(x) == {**was, k: 2}
    rides = [w for w, n in x.widths if n]
    assert len(rides) == x.ahead.rides <= x.ahead.KEEP - 1, x.widths
    assert rides or (new, x.n) == (30, 3), x.widths                                             # (33 rows are one more than a round of 32 has: the prompt is read by itself, the answers have a round of their own behind it)
    got = x.decode(range(k + 1), True)
    assert all(len(g) > len(rides) for g in got[: x.n]), (got, rides)                           # (a token of the round that was on its way, and one at the least of every ride)
    for _ in range(4):
        x.decode(range(k + 1))
    x.ahead.land()


def test_prompts_one_behind_the_other(beside):
    """Three of them, and no step in between: no more than so many rounds are held back, the last prompt is read by itself."""
    x = beside(seed=3)
    n = TALKS - x.n
    for j in range(max(2, n)):
        k = x.reads(text_of(40 + j, 70 + j)) if len(x.states) < TALKS else x.goes(TALKS - 1) or x.reads(text_of(40 + j, 70 + j))
        assert len(x.ahead.kept) <= x.ahead.KEEP
    assert len(x.ahead.kept) == x.ahead.KEEP
    for i in range(4):
        x.decode(sorted(x.states), i == 0)
    assert k in x.states


@two
@pytest.mark.parametrize("hold,ride", [("0", "1"), ("1", "0"), ("0", "0")])
def test_the_switches(beside, monkeypatch, hold, ride):
    x = beside(seed=5)
    monkeypatch.setenv(A.ENV_HOLD, hold), monkeypatch.setenv(A.ENV_RIDE, ride)
    out = x.ahead.out is not None
    assert out
    k = x.reads(text_of(60, 9))
    assert x.ahead.dropped == (hold == "0") and (x.ahead.rides > 0) == (ride == "1") and x.ahead.keeps == (hold == "1") + x.ahead.rides
    for i in range(4):
        x.decode(range(k + 1), i == 0)


def test_an_answer_that_ends_in_what_is_held_back(beside):
    """... has no rows in the rounds behind that, and none in the step that hands its last tokens over."""
    x = beside(seed=7)
    ends, x.ended = x.n - 1, {x.n - 1}
    k = x.reads(text_of(100, 4))
    assert all(ends not in whose for _w, whose in x.widths)                                     # (his last one was the round on its way)
    held = {w.st.talk: len(w.held) for w in x.ahead._had}
    got = x.decode(range(k + 1), True)
    assert len(got[ends]) == held[ends] and (x.n == 1 or len(got[0]) > held[0])


@two
@pytest.mark.parametrize("seed", range(2))
def test_somebody_else_takes_it_from_where_the_scheduler_is(beside, seed):
    """The batch behind the prompt is one whose rounds the scheduler launches itself: what was held back is computed again."""
    x = beside(seed=seed)
    k = x.reads(text_of(90, 40 + seed))
    x.ahead.take_back()
    for j in range(k):
        assert x.states[j].pos == x.said[j][0] + len(x.said[j]) - 2
    for i in range(4):
        x.decode(range(k + 1), i == 0)


@two
def test_one_that_does_not_come_back(beside):
    """An answer that stands still for longer than one prompt (its turn is another batch's) goes on from where the scheduler knows it to be."""
    x = beside(seed=11)
    k = x.reads(text_of(64, 12))
    for i in range(3):
        x.decode([k], i == 0)
    x.ahead.land()
    for i in range(4):
        x.decode(range(k + 1), i == 0)


@two
@pytest.mark.parametrize("ended", [False, True])
@pytest.mark.parametrize("takes", [1, 2])
def test_a_step_that_takes_less(beside, takes, ended):
    """There are no slots for all that was held back: the scheduler takes over so many tokens, and goes on from there. (``ended``: by what the hooks say every answer was over with these, so no round was launched behind them.)"""
    x = beside(seed=20 + takes)
    k = x.reads(text_of(100, 14))
    if ended:
        x.states.pop(k).gone = True
        x.ended, k = set(range(x.n)), x.n - 1
    x.who = list(range(k + 1))
    x.ahead.begin([x.states[j] for j in x.who], x)
    for step in range(3):
        got = x.ahead.round([(x.said[j][0] + len(x.said[j]) - 2, x.said[j][-1]) for j in x.who])
        less = step == 0 and any(len(g) > takes for g in got[: x.n]) or step > 0 and less
        for j, tokens in zip(x.who, got):
            for t in tokens[: takes]:
                x.judges[j].says(t)
            x.said[j] += tokens[: takes]
        x.ended = set()
    assert less and (x.ahead.back or ended)


def test_the_scheduler_s_side(monkeypatch):
    """A prompt comes: the answers' round is kept, but for a request whose last step was cut short, or where a step takes one token. Another batch's: nothing is kept. And whoever launches his rounds himself has all given back."""
    from flliper.srt import formhp_rounds_ahead as RA

    said = []
    ahead = types.SimpleNamespace(land=lambda hold=False: said.append(("land", hold)), take_back=lambda: said.append("back"), begin=lambda st, d: said.append("begin"))
    model = types.SimpleNamespace(rounds_ahead=ahead, _states={0: types.SimpleNamespace(talk=0)}, _round=None, draw_heat=lambda *a: 0.0, rounds_over=lambda: None)
    mode = lambda decode: types.SimpleNamespace(is_decode=lambda: decode)  # noqa: E731
    monkeypatch.setattr(RA.Decode, "_leave_tokens", lambda self: None), monkeypatch.setattr(RA.host_lists, "here", lambda _p: True)
    ended = []
    r = types.SimpleNamespace(req_pool_idx=0, finished=lambda: bool(ended), projection_scale=0.5)
    sched = types.SimpleNamespace(forward_stream_ctx=contextlib.nullcontext(), tp_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(model=model)))

    def held(whole=True, cut=False):
        d = object.__new__(RA.Decode)
        d.sched, d.reqs, d.ahead, d.whole, d.cut = sched, [r], ahead, whole, cut
        sched.__dict__[RA.HELD] = d
        del said[:]
        return d

    prompt = types.SimpleNamespace(forward_mode=mode(False), reqs=[object()])
    for whole, cut, keeps in ((True, False, True), (False, False, False), (True, True, False)):
        held(whole, cut)
        assert RA.step(sched, prompt) is None and said == [("land", keeps)] and sched.__dict__[RA.HELD] is None
    monkeypatch.setattr(RA, "not_plain", lambda batch, whole: "grammar")
    held()
    assert RA.step(sched, types.SimpleNamespace(forward_mode=mode(True), reqs=[r, types.SimpleNamespace(req_pool_idx=0)], req_to_token_pool=None)) is None and said == [("land", False), "back"]
    d = held()
    assert d.goes_on(0) and d.goes_on(0, 0.5) and not d.goes_on(0, 0.0)
    r.req_pool_idx = None
    assert not d.goes_on(0)
    r.req_pool_idx = 0
    ended.append(1)
    assert not d.goes_on(0)


@two
@pytest.mark.parametrize("where", ["_launch", "_hear", "_proposed"])
@pytest.mark.parametrize("which", [1, 2])
def test_a_ride_that_breaks_off(beside, which, where):
    """Launched (:meth:`Reads.launch`), over and the drafter behind it, too (``_hear``), or heard and its tokens held back (``_proposed``): the answers go on from where they stand, the prompt is read again. What was drawn before the
    drafter ran is not taken for drawn any more. RED before: at "_proposed" the state stood in front of the tokens held back, and every one of them was refused."""
    x, went = beside(seed=13), []
    ids, was, real = text_of(200, 21), told(x), None if where == "_launch" else getattr(x.ahead, where)

    def breaks():
        went.append(1)
        return x.reading and len(went) == which

    def late(*a):
        if x.reading and breaks():
            x.card.run()
            raise OSError("no more")
        return real(*a)

    if where == "_launch":
        x.breaks = breaks
    else:
        setattr(x.ahead, where, late)
    with pytest.raises(OSError, match="no more"):
        x.reads(ids)
    x.breaks = None
    if where != "_launch":
        delattr(x.ahead, where)
    assert told(x) == was and x.s._states[x.n].pos == 0 and all(w.drawn == 0 for w in x.ahead._had)
    assert all(w.st.pos == w.at for w in x.ahead._had)
    k = x.reads(ids)
    for i in range(4):
        x.decode(range(k + 1), i == 0)


@two
@pytest.mark.parametrize("new", [5, 40])
def test_the_prompt_s_rows_have_its_strength(beside, monkeypatch, new):
    """A round reads a strength a row, one that is recorded for prompts a single one. RED before: only the answers' rows were said, and where these had the right one already nothing was written: the prompt's had what a round of two
    kinds of conversations had left there."""
    from flliper.srt import formhp_rounds_ahead as RA
    from flliper.srt import projection as P

    x, rt = beside(seed=19), P.Runtime.__new__(P.Runtime)
    rt.seats, rt.seat_values, rt.counts = torch.zeros(P.SEATS), [0.0] * P.SEATS, dict.fromkeys(("seat_writes", "rounds"), 0)
    rt.layers = {}                                               # (no direction for any block: what is written for whom is asked here, not what it does)
    monkeypatch.setattr(P, "_RT", [rt])
    d = object.__new__(RA.Decode)
    d.reqs, x.strength, read = [types.SimpleNamespace(projection_scale=1.0)] * x.n, 1.0, []
    x.rows = lambda whose, more=0: (d.rows(whose, more), setattr(x, "whose", list(whose)))
    launch = x.launch

    def launched(rung, *a):
        if x.reading:
            n = x._rows(rung)
            read.append((n, len(x.whose), rt.seats[: n if n <= x.s.fixed.most else 1].tolist()))
        return launch(rung, *a)

    x.launch = launched
    rt.write_seats([1.0] * 10 + [0.0] * 14)                                                      # (two conversations with it, others without)
    x.reads(text_of(new, 3))
    assert read and all(set(seats) == {1.0} for _n, _k, seats in read), read
    assert (min(n for n, _k, _s in read) <= x.s.fixed.most) == (new < 24) and all(k <= 10 < n for n, k, _s in read if new < 24), read      # (more rows of theirs would hide the prompt's)


@two
def test_nobody_rides(beside):
    """A strength of its own, an answer that is over, a place somebody else has, rings somebody has left."""
    x = beside(seed=17)
    x.s._states = dict(x.states)
    x.ahead.land(hold=True)
    a, all_ = x.ahead, list(range(x.n))
    on = lambda **k: [w.st.talk for w in a.aboard(**k)]  # noqa: E731
    assert on() == all_
    asked, x.goes_on = [], lambda i, scale=None: (asked.append(scale), scale != 0.5)[1]
    assert x.s.reader._aboard(None, types.SimpleNamespace(projection_scale=0.5)) != []          # (nobody has a strength in this start)
    assert on(scale=0.5) == [] and on(scale=0.0) == all_ and set(asked) == {None, 0.5, 0.0}
    del x.goes_on
    x.ended = {0}
    assert on() == all_[1:]
    x.ended = set()
    st = x.s._states.pop(0)
    assert on() == all_[1:]
    x.s._states[0], owner = st, x.s.fixed._stands[0].owner
    x.s.fixed._stands[0].owner = None
    assert on() == all_[1:]
    x.s.fixed._stands[0].owner = owner
    a.kept = a.kept * (a.KEEP + 1)
    assert on() == []
    a.kept = []
    a.begin([x.states[k] for k in all_], x)
    assert on() == []


def test_the_head_of_their_rows_is_a_launch_of_its_own(toy, monkeypatch):  # noqa: F811
    """A round that reads a prompt by itself computes one row of the head; where answers ride, theirs follow, and as few rows as a round's: the packed product goes no way that a recording must not keep (an unpacked weight in the card's
    one scratch). MUTANT (without ``few_rows``: with a limit of 24 rows or fewer it would)."""
    x, seen = Riding(toy, 3, 0.9), []
    lin = x.s.trunk.lin
    x.s.trunk.lin = lambda name, rows: (seen.append((name, int(rows.shape[0]), D.FEW_ROWS[0])), lin(name, rows))[1]
    x.reads(text_of(60, 1))                                                                         # (nobody decodes)
    assert [(n, k) for n, k, _f in seen] == [("head", 1)]
    for i in range(3):
        x.decode([0], i == 0)
    del seen[:]
    x.reads(text_of(100, 2))
    wide = [(k, few) for _n, k, few in seen if k > 1]
    assert x.ahead.rides and (x.s.fixed.most, x.s.fixed.most) in [(k, min(few, k)) for k, few in wide], seen


@two
@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize("new,rides", [(150, True), (40, True), (90, False)])
def test_the_exchange_of_experts_goes_on_beside_them(beside, monkeypatch, on, new, rides):
    """formhp_graph_window, asked in front of the prompt's first round, whoever rides in it, and once a round: how long it takes, for what its scan orders, and one look at what that has loaded. RED before: with answers on board it was
    asked behind their rounds, its time counted as the last one's, and those were rounds of the usual length for the exchange. ``on`` False (FLLIPER_FORMHP_PROMPTS_BESIDE=0): the look is an answer's, as it was."""
    from flliper.srt import formhp_graph_window as GW

    x, log = beside(seed=23), []
    r = x.s.reader
    monkeypatch.setenv("FLLIPER_FORMHP_PROMPTS_BESIDE", "01"[on]), monkeypatch.setenv(A.ENV_RIDE, "01"[rides])

    @contextlib.contextmanager
    def takes(seconds):
        log.append(("takes", round(1e3 * seconds, 3)))
        yield
        log.append("out")

    monkeypatch.setattr(GW, "takes", takes), monkeypatch.setattr(GW, "reading_begins", lambda: log.append("begins")), monkeypatch.setattr(GW, "look_reading", lambda: log.append("look"))
    took, late = r._took, x.late
    monkeypatch.setattr(r, "_took", lambda key, begin: (log.append(("was", key[0])), took(key, begin))[1])
    x.late = lambda left: (log.append("late") if x.reading else None, late(left))[1]
    x.reads(text_of(new, 6))
    launches = [("ride" if whose else "round", R.ROUND + ROW * w) for w, whose in x.widths]
    assert (launches[0][0] == "ride") is rides and log[:2] == ["begins", ("was", "begin")] and log.count("begins") == 1, log
    want = ["begins"]
    for k, (kind, ms) in enumerate(launches):
        want += [("was", "begin" if k == 0 else launches[k - 1][0]), ("takes", round(ms, 3)), "out"]
        want += ["look"] if (on if kind == "ride" else k + 1 < len(launches)) else []
    assert log.count("late") <= (0 if on else x.ahead.rides), log                                   # (none at all where the round is over by then)
    assert [e for e in log if e != "late"] == [*want, ("was", launches[-1][0]), ("was", "end")], (log, want)


def test_which_round_carries_them(beside):
    """(tokens the round reads, rows the answers may have) by what the rounds take: the prompt is read as soon as it can be, some ms later where the answers' drafts have rows for it, and by itself where they would hold it up."""
    x = beside()
    r, n = x.s.reader, x.n
    room = lambda tokens, at=0: r._ride_room(tokens, at, n)  # noqa: E731
    sizes = r._ride_sizes(n)
    assert sizes[-3:] == [32, 64, 128] and sizes[0] == n + 1
    for tokens in (1, 2, 5, 20, 57, 100):
        read, rows, late = room(tokens)
        assert late <= R.LATE
        w = min(k for k in sizes if k >= tokens + n and (k > 24 or tokens <= x.s.fixed.wide))
        assert read == tokens and min(24, w - tokens) <= rows <= min(24, w + 11 - tokens), (tokens, read, rows)
    assert room(200)[:2] == (128 - 3 * n, 3 * n)
    assert r._ride_room(57, 0, n, 1.0) is None                                                  # (what an earlier round has cost it is gone)
    alone = sum(r.price.round(w) for _k, w in r.windows(57))
    assert r.price.ride(64) <= alone + R.HEARD + R.EASE + ROW * 7
    r.price.ride = lambda w: 1e4
    assert room(40) is None
    r.price.ride = lambda w: r.price.round(w) + R.HEARD
    assert room(100, CTX - 100)[0] <= 100 and all(CTX - 100 + w - n <= CTX + x.s.fixed.wide for w in [room(100, CTX - 100)[0] + n])


@two
def test_a_prompt_beside_answers_goes_by_rounds_where_it_is_near(beside):
    """100 tokens took a pass 41 ms less than rounds in start 91. The answers stand still beside a pass, and beside rounds they go on: that counts, for as long as a prompt may wait for a ride. RED without it."""
    x = beside(seed=29)
    r = x.s.reader
    x.s._states = dict(x.states)
    way = lambda ms: (setattr(r, "asks", types.SimpleNamespace(projection_scale=0.0)), r.price.__dict__.update(a_pass=lambda n: ms), r.by_rounds(100))[-1]  # noqa: E731
    itself = sum(r.price.round(w) for _k, w in r.windows(100)) + sum(R.AROUND.values())
    assert way(itself + 1.0) and not way(itself - 1.0), "nobody stands still yet"
    x.ahead.land(hold=True)
    gain = min(R.LATE, min(len(r.windows(100)), x.ahead.may_keep() - 1) * x.s.paces[x.n - 1].lately(x.n))
    assert gain > 10 and way(itself - gain + 1.0) and not way(itself - gain - 1.0) and r.asks is None
    x.ahead.kept = x.ahead.kept * x.ahead.KEEP                                                       # (as many rounds are held back as may be)
    assert not way(itself - 1.0)


def test_what_a_round_with_answers_takes(monkeypatch):
    """Nobody has timed one: as much as the others lie off by now, and the time in which the host hears it. Its own times then, and back to what the others are by now if none comes."""
    p, mark = R.Price(), lambda t: types.SimpleNamespace(t=t, passed=lambda: True, until=lambda e: e.t - t)
    first = lambda kind, w: R.Price.start(kind, w)  # noqa: E731
    assert p.ride(64) == p.round(64) + R.HEARD
    for _ in range(R.KEEP):
        p.note(("round", 64), mark(0.0), mark(1.5 * first("round", 64)))
    assert p.ride(128) == pytest.approx(1.5 * first("ride", 128), rel=0.12)
    for _ in range(R.KEEP):
        p.note(("ride", 64), mark(0.0), mark(2.4 * first("ride", 64)))
    assert p.ride(64) == pytest.approx(2.4 * first("ride", 64), rel=0.12) and p.round(64) < 1.7 * first("round", 64)
    p.prompts += 40
    assert p.ride(128) == pytest.approx(first("ride", 128), rel=0.05)


def test_how_many_rows_each_has(beside):
    x = beside()
    x.ahead.land(hold=True)
    for w in x.ahead._had:
        w.drawn, w.ids, w.sure = 0, [5] * 5, [0.9, 0.9, 0.5, 0.01, 0.9]
    rows = x.ahead.share(x.ahead._had, 31)
    assert len(rows) == x.n and set(rows) <= {3, 4} and 4 in rows, rows                         # (the fourth draft is not worth its row, and nothing behind it is)
    assert sum(x.ahead.share(x.ahead._had, x.n)) == x.n


@pytest.mark.parametrize("seed", range(4))
def test_a_morning(toy, seed):  # noqa: F811
    """Prompts come and answers end as they like."""
    g = random.Random(seed)
    x = Riding(toy, seed, g.choice((0.5, 0.9)), g.random() < 0.5, filed=g.random() < 0.5)
    x.comes(0, text_of(30, seed), 60)
    x.decode([0], True)
    fresh, reads = False, 0
    for step in range(30):
        if len(x.states) < TALKS and g.random() < 0.3:
            k = x.reads(text_of(g.choice((2, 17, 33, 60, 90)), 100 * seed + step), 60)
            fresh, reads = True, reads + 1
        long = [k for k, st in x.states.items() if st.pos > CTX - 60 or len(x.said[k]) > 38]
        if long and len(x.states) > 1:
            x.ahead.land(), x.goes(long[0])
            fresh = True
        x.decode(sorted(x.states), fresh)
        fresh = False
    assert reads > 2 and x.ahead.rides > 1
