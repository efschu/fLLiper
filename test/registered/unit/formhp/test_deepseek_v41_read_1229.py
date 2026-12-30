"""The last tokens of a prompt through the recorded rounds (models/deepseek_v41_read): every row, key and window is what a fresh read of the whole prompt leaves, the answer is the one it gets there, and the next question
goes on from what was kept. And which way a prompt goes, and why. The card is played (test_deepseek_v41_ahead_1227), the forms are torch's."""
import functools
import logging
import math
import random
import types

import pytest
import torch
from test_deepseek_v41_ahead_1227 import DEV, _nobody_owes_the_next_test_a_row, text_of  # noqa: F401
from test_deepseek_v41_keep_1227 import Chat, toy  # noqa: F401
from test_deepseek_v41_places_1228 import many  # noqa: F401
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401
from test_deepseek_v41_tables_1228 import world  # noqa: F401
import test_deepseek_v41_keep_1227 as KT
import test_deepseek_v41_places_1228 as PL

from flliper.srt.models import deepseek_v41_read as R
from flliper.srt.models import deepseek_v41_server as SV
from flliper.srt.models import deepseek_v41_step as ST


class Row:
    """The logits, where the scheduler's side of these tests multiplies the last row by the head."""

    def __init__(self, logits):
        self.logits = logits

    def __getitem__(self, _last):
        return self

    def __matmul__(self, _head):
        return self.logits


def by_rounds(x, monkeypatch, which=lambda n: True):
    """The world ``x`` reads by rounds what may go that way and ``which`` (its tokens) says; -> [(first token, tokens, recordings)] of those prompts."""
    s, went, rungs, real = x.s, [], [], x._read
    s.reader = R.Reader(s, lambda rung: (rungs.append(rung), x.card.passed.clear(), s._round_step(rung, None), x.card.passed.clear()))          # (the played card passes a round's gates once)
    monkeypatch.setattr(R.Reader, "by_rounds", lambda self, n: which(n))
    monkeypatch.setattr(s, "_no_pass", lambda: None, raising=False)

    def read(req, first, n, whole):
        del rungs[:]
        got = real(req, first, n, whole)
        if not hasattr(got, "next_token_logits"):
            return got
        went.append((first, n, list(rungs)))
        st, f = s._states[req.req_pool_idx], s.fixed
        assert f.owner is st and st.pos == first + n and got.next_token_logits.shape[0] == 1
        ring, k = int(f.window.shape[1]), min(st.pos, f.text.cfg.window - 1)
        at = torch.arange(st.pos - k, st.pos) % ring
        st.window = [w[at].clone() for w in f.window]            # (for who compares it with a fresh read's: it stays in the rings)
        st.open = {q: tuple(t[(st.pos - 1) % int(t.shape[0])][None].clone() for t in f.open[q]) if st.pos % f.text.cfg.ratios[q] else None for q in f.text.cfg.kv_sources}
        return Row(got.next_token_logits)

    x._read = read
    return went


@pytest.fixture
def wide(monkeypatch):
    """The worlds of this file have the recordings for prompts alone, too: 32, 64 and 128 rows. (What a round takes is said, not timed: this machine's own time says nothing about a card's.)"""
    monkeypatch.setattr(R, "ROUND_ROW", 0.95)
    monkeypatch.setattr(R.Price, "round", lambda self, w: R.ROUND + R.ROUND_ROW * w)
    for m in (KT, PL):
        monkeypatch.setattr(m, "Fixed", functools.partial(ST.Fixed, reads=128))
    monkeypatch.setattr(PL.TB, "rings", functools.partial(PL.TB.rings, reads=128))
    return lambda rungs: [SV.READ_TOKENS[r % SV.RUNG - SV.READ] if r % SV.RUNG >= SV.READ else r % SV.RUNG % SV.APART for r in rungs]


@pytest.mark.parametrize("filed", [False, True])
@pytest.mark.parametrize("n,rows", [(20, [32]), (33, [32, 1]), (64, [64]), (65, [64, 1]), (100, [128]), (127, [128]), (128, [128]), (129, [128, 1]), (200, [128, 64, 6, 2])])
def test_a_first_question_by_wide_rounds(toy, wide, monkeypatch, n, rows, filed):  # noqa: F811
    x = Chat(toy, monkeypatch, filed=filed)
    went = by_rounds(x, monkeypatch)
    x.ask(text_of(n, n), 14)
    (first, k, rungs), = went
    assert (first, k) == (0, n) and x.s.reader.widths == (*x.s.reader.answers, 32, 64, 128)
    assert wide(rungs) == rows


@pytest.mark.parametrize("new", [32, 33, 64, 65, 127, 128])
def test_a_conversation_goes_on_by_wide_rounds(toy, wide, monkeypatch, new):  # noqa: F811
    """... and one question takes the last answer back: the prompt's end stands in the rings behind a round that had more rows than it had tokens."""
    x = Chat(toy, monkeypatch, right=0.6)
    went, ids = by_rounds(x, monkeypatch), text_of(40, 1)
    for k in range(2):
        _cached, said = x.ask(ids, 9)
        before, ids = ids, ids + said + text_of(new, k)
    x.ask(ids, 9), x.ask(before + text_of(new, 9), 8)
    assert len(went) == 4 and all(a > 0 and new <= n < new + 9 for a, n, _r in went[1:]) and all(max(wide(r)) >= 32 for _a, _n, r in went[1:])


def test_the_widths_are_switched_between_two_prompts(toy, wide, monkeypatch):  # noqa: F811
    x = Chat(toy, monkeypatch, right=0.6)
    went, ids = by_rounds(x, monkeypatch), text_of(40, 1)
    for k, (said, most) in enumerate(((None, 64), ("0", 6), ("32", 32), ("128", 64), ("", 64))):
        monkeypatch.delenv(R.ROWS_ENV, raising=False) if said is None else monkeypatch.setenv(R.ROWS_ENV, said)
        assert R.wide_on() is (said != "0")
        ids = ids + x.ask(ids, 5)[1] + text_of(45, k)
        x.ask(ids, 3)
        assert max(wide(went[-1][2])) == most, (said, went[-1])


def test_the_exchange_is_told_how_long_a_round_takes_and_looks_in_front_of_the_next_one(toy, wide, monkeypatch):  # noqa: F811
    """What a round's scan has loaded switches while it runs. MUTANTS (no look between two rounds; one behind the last, too: the sampler would be launched when the round is over; the time stays said)."""
    from flliper.srt import formhp_graph_window as GW

    x = Chat(toy, monkeypatch)
    went, said, looks, begun = by_rounds(x, monkeypatch), [], [], []
    launch = x.s.reader.launch
    monkeypatch.setattr(GW, "reading_begins", lambda: begun.append(len(said)))
    took = R.Reader._took
    monkeypatch.setattr(R.Reader, "_took", lambda self, key, begin: begun.append(key) or took(self, key, begin))
    x.s.reader.launch = lambda rung: (said.append((GW.BESIDE["s"], len(looks))), launch(rung))
    monkeypatch.setattr(GW, "look_reading", lambda: looks.append(len(said)))
    x.ask(text_of(200, 1), 5)
    (_first, _n, rungs), = went
    assert [round(1e3 * s, 3) for s, _k in said] == [round(R.ROUND + R.ROUND_ROW * w, 3) for w in wide(rungs)] and len(said) == 4
    assert looks == [1, 2, 3] and [k for _s, k in said] == [0, 1, 2, 3] and GW.BESIDE["s"] is None
    assert begun[:3] == [0, ("begin", 0), ("round", 128)] and begun.count(0) == 1                        # (the switch in front of the first round is no part of what a round takes)


def test_the_context_ends(toy, wide, monkeypatch):  # noqa: F811
    """Rows behind the prompt's end have places, too: near the end of the context the answers' rounds read."""
    x = Chat(toy, monkeypatch)
    went, ctx = by_rounds(x, monkeypatch), x.s.fixed.ctx
    reader, n = x.s.reader, ctx - 10
    assert reader.windows(100, 0) == [(100, 128)] and max(w for _k, w in reader.windows(100, ctx - 100)) == 64 and reader.windows(64, ctx - 64) == [(64, 64)]
    ids = text_of(n, 4)
    x.ask(ids, 9)
    assert len(went) == 1 and len(ids) + sum(wide(went[0][2])) - went[0][1] <= ctx + x.s.fixed.wide


def test_several_places_by_wide_rounds(many, wide, monkeypatch):  # noqa: F811
    x = many()
    went = by_rounds(x, monkeypatch)
    first = [x.asks(text_of(40 + 30 * k, k), 12 + 5 * k) for k in range(3)]
    x.answers()
    again = [x.asks(list(r.origin_input_ids) + list(r.output_ids) + text_of((33, 64, 100)[k], 20 + k), 9) for k, r in enumerate(first)]
    x.answers()
    assert len(went) == 6 and {r.talk for r in first} == {0, 1, 2} and all(r.cached > 40 for r in again) and all(max(wide(r)) >= 32 for _a, _n, r in went)
    x.sound()


def test_the_first_wide_rounds_are_said_one_by_one(toy, wide, monkeypatch, caplog):  # noqa: F811
    x = Chat(toy, monkeypatch, right=0.6)
    by_rounds(x, monkeypatch)
    ids = text_of(64, 1)
    with caplog.at_level(logging.INFO):
        for k in range(3):
            ids = ids + x.ask(ids, 3)[1] + text_of(40, k)
        x.s.reader.price.of(("round", 64))
    said = [r.getMessage() for r in caplog.records if " for a prompt alone took " in r.getMessage()]
    assert [m.split(": ")[1].split(" took")[0] for m in said] == ["round 1 of 64 rows for a prompt alone", "round 2 of 64 rows for a prompt alone", "round 3 of 64 rows for a prompt alone"], said
    n = R.FIRST + 3
    for _ in range(n):
        x.s.reader._timed(("round", 64), 1.0), x.s.reader._timed(("round", 6), 1.0), x.s.reader._timed(("pass", 64), 1.0)
    assert x.s.reader.first == {64: R.FIRST}


@pytest.mark.parametrize("last", [1, 2])
def test_a_wide_reading_that_breaks_off_is_done_again(toy, wide, monkeypatch, last):  # noqa: F811
    x = Chat(toy, monkeypatch, right=0.6)
    went, ids = by_rounds(x, monkeypatch), text_of(40, 1)
    _cached, said = x.ask(ids, 11)
    told = breaks_off(x, monkeypatch, went, last)
    x.ask(ids + said + text_of(150, 2), 9)
    assert len(told) == 1 and not went


def test_a_ring_that_is_too_short_is_seen(toy, wide, monkeypatch):  # noqa: F811
    """MUTANT: the ring as the answers' rounds need it. A round of 128 writes over the rows its first tokens look back at."""
    monkeypatch.setattr(KT, "Fixed", lambda *a, **kw: _short(ST.Fixed(*a, **{**kw, "reads": 128})))
    x = Chat(toy, monkeypatch, right=0.6)
    by_rounds(x, monkeypatch)
    with pytest.raises(AssertionError):
        x.ask(text_of(128 + 100, 2), 9)


def _short(f):
    w = f.window
    f.window = torch.zeros((w.shape[0], ST.standing_rows(f.text.cfg.window, f.wide, f.text.back, 10)[0], w.shape[2]), dtype=w.dtype)
    f._each = [f._mine()]
    f._all = {name: t[None] for name, t in f._each[0].items()}
    return f


@pytest.mark.parametrize("filed", [False, True])
@pytest.mark.parametrize("n", [1, 2, 5, 6, 7, 12, 31, 64])
def test_a_first_question(toy, monkeypatch, n, filed):  # noqa: F811
    x = Chat(toy, monkeypatch, filed=filed)
    went = by_rounds(x, monkeypatch)
    x.ask(text_of(n, n), 14)
    (first, k, rungs), = went
    assert (first, k) == (0, n) and len(rungs) == -(-n // max(x.s.reader.widths))


@pytest.mark.parametrize("new", [1, 2, 9, 20])
def test_a_conversation_goes_on(toy, monkeypatch, new):  # noqa: F811
    """Three questions, each behind the answer to the last one; and one that takes the second answer back. All are judged against a fresh read of all their tokens."""
    x = Chat(toy, monkeypatch, right=0.6)
    went = by_rounds(x, monkeypatch)
    ids = text_of(40, 1)
    for k in range(3):
        _cached, said = x.ask(ids, 11)
        before, ids = ids, ids + said + text_of(new, k)
    x.ask(before + text_of(new, 9), 8)
    assert [a for a, _n, _r in went][0] == 0 and all(a > 0 and n < 40 for a, n, _r in went[1:]) and len(went) == 4


def test_a_pass_and_rounds_in_turn(toy, monkeypatch):  # noqa: F811
    x = Chat(toy, monkeypatch, right=0.6)
    turn = iter([False, True] * 9)
    went, ids = by_rounds(x, monkeypatch, lambda n: next(turn)), text_of(30, 2)
    for k in range(6):
        _cached, said = x.ask(ids, 7)
        ids = ids + said + text_of(4 + k, k)
    assert len(went) == 3 and len(x.passes) == 6


def breaks_off(x, monkeypatch, went, last, between=lambda: None):
    """The next prompt's reading fails behind its round number ``last``, for want of memory, and is done again; ``between`` = what happens before that. -> how often the runtime was told that a pass it had booked is not run."""
    read, real, rounds, told = x._read, R.Reader._round, [], []

    def one(self, *a):
        real(self, *a), rounds.append(1)
        if len(rounds) == last:
            raise RuntimeError("CUDA out of memory")

    def twice(*a):
        x._read = read
        with pytest.raises(RuntimeError, match="out of memory"):
            read(*a)
        assert x.s.fixed.owner is None and not went
        between()
        return read(*a)

    del went[:]
    monkeypatch.setattr(R.Reader, "_round", one), monkeypatch.setattr(x.s, "_no_pass", lambda: told.append(1), raising=False)
    x._read = twice
    return told


@pytest.mark.parametrize("new,last", [(31, 6), (110, 18)])
def test_a_reading_that_breaks_off_is_done_again(toy, monkeypatch, new, last):  # noqa: F811
    """... from what stood in front of it: the rings' oldest rows have been written over by then. (By a pass: a conversation that stands where its last piece ended goes on with the next one, by all anybody can tell.)"""
    x = Chat(toy, monkeypatch, right=0.6)
    went, ids = by_rounds(x, monkeypatch), text_of(40, 1)
    _cached, said = x.ask(ids, 11)
    f = x.s.fixed
    assert new == 31 or (last - 1) * max(x.s.reader.widths) + f.text.cfg.window > int(f.window.shape[1])
    told = breaks_off(x, monkeypatch, went, last)
    x.ask(ids + said + text_of(new, 2), 9)
    assert len(told) == 1 and not went


def test_a_first_question_that_breaks_off(toy, monkeypatch):  # noqa: F811
    x = Chat(toy, monkeypatch)
    went = by_rounds(x, monkeypatch)
    told = breaks_off(x, monkeypatch, went, 6)
    x.ask(text_of(64, 5), 9)
    assert len(told) == 2 and len(went) == 1


def test_a_round_that_is_out_is_waited_for(toy, monkeypatch):  # noqa: F811
    """A reading breaks off while the card has not come to its last round yet. Nobody may lay the next round's rows over that one's, or name them: it would count its own as lost, and every round behind it with them."""
    x, out, n = Chat(toy, monkeypatch), [], []
    went = by_rounds(x, monkeypatch)
    read, launch = x._read, x.s.reader.launch

    def late(rung):
        n.append(rung)
        if len(n) != 6:
            return launch(rung)
        out.append(rung)
        raise RuntimeError("CUDA out of memory")

    def comes_to_it():
        while out:
            launch(out.pop(0))

    def twice(*a):
        x._read = read
        with pytest.raises(RuntimeError, match="out of memory"):
            read(*a)
        assert not out
        return read(*a)

    x._read, x.s.reader.launch = twice, late
    monkeypatch.setattr(R.Reader, "_behind", lambda self: types.SimpleNamespace(synchronize=comes_to_it))
    x.ask(text_of(64, 5), 9)
    assert len(went) == 1 and len(n) > 6 and not x.s.fixed.gate.count[1:].any()


@pytest.mark.parametrize("said", ["CUDA error: device-side assert", None])
def test_what_broke_it_off_is_said(toy, monkeypatch, said):  # noqa: F811
    """... and not what the wait for the card says then."""
    x = Chat(toy, monkeypatch)
    by_rounds(x, monkeypatch)

    def fails(*_a):
        raise RuntimeError("the first")

    def waits():
        if said:
            raise RuntimeError(said)

    x.s.reader.launch = fails
    monkeypatch.setattr(R.Reader, "_behind", lambda self: types.SimpleNamespace(synchronize=waits))
    with pytest.raises(RuntimeError, match="the first"):
        x.ask(text_of(20, 5), 3)


def test_somebody_else_is_read_before_it_is_done_again(many, monkeypatch):  # noqa: F811
    """His windows come where this one's lie, so these go into the rings first."""
    x = many()
    went = by_rounds(x, monkeypatch)
    first = [x.asks(text_of(40 + 9 * k, k), 12 + 5 * k) for k in range(2)]
    x.answers()
    told = breaks_off(x, monkeypatch, went, 17, between=lambda: x.s.fixed.lies(None))
    r = first[0]
    x.asks(list(r.origin_input_ids) + list(r.output_ids) + text_of(110, 20), 9)
    x.answers()
    assert len(told) == 1 and not went
    x.sound()


def test_the_rows_behind_its_end_are_nobody_s(toy, monkeypatch):  # noqa: F811
    """Whatever stands in them: the answer is the same."""
    said = []
    for other in (0, 5):
        with pytest.MonkeyPatch.context() as mp:
            x = Chat(toy, mp)
            went, real = by_rounds(x, mp), R.Reader._round
            mp.setattr(R.Reader, "_round", lambda self, st, at, tokens, n, rows, req: real(self, st, at, tokens[:n] + [t + other for t in tokens[n:]], n, rows, req))
            said.append(x.ask(text_of(15, 3), 20)[1])
            assert went[0][1] == 15
    assert said[0] == said[1]


def test_several_places(many, monkeypatch):  # noqa: F811
    """Three conversations at once, and their next questions: prompts are read by rounds while the others' answers wait, in whichever place."""
    x = many()
    went = by_rounds(x, monkeypatch)
    first = [x.asks(text_of(40 + 9 * k, k), 12 + 5 * k) for k in range(3)]
    x.answers()
    again = [x.asks(list(r.origin_input_ids) + list(r.output_ids) + text_of(3 + k, 20 + k), 9) for k, r in enumerate(first)]
    x.answers()
    assert len(went) == 6 and {r.talk for r in first} == {0, 1, 2} and all(r.cached > 40 for r in again) and all(n < 12 for _a, n, _r in went[3:])
    x.sound()


def test_every_row_has_the_strength_of_its_own_request(many, monkeypatch):  # noqa: F811
    """Requests of both names of the server: where several conversations may share a round its rows read a strength each, and what stands there is somebody else's until it is written. The rows behind a prompt's end as well."""
    from flliper.srt import projection as prj

    x, seen, real, read, asks = many(), [], R.Reader._round, R.Reader.read, [1.0, 0.0, 1.0, 0.0]
    went = by_rounds(x, monkeypatch)
    prj.reset_for_tests()
    rt = prj._RT[0] = prj.Runtime(types.SimpleNamespace(layers=[]), {}, "cpu")

    def of(self, own, first, slot, req, begin):
        req.projection_scale = asks.pop(0)
        return read(self, own, first, slot, req, begin)

    def one(self, st, at, tokens, n, rows, req):
        real(self, st, at, tokens, n, rows, req)
        seen.append((req.projection_scale, rt.seats[: len(tokens)].tolist()))

    monkeypatch.setattr(R.Reader, "read", of), monkeypatch.setattr(R.Reader, "_round", one)
    try:
        first = [x.asks(text_of(40 + 9 * k, k), 8) for k in range(2)]
        x.answers()
        for k, r in enumerate(first):
            x.asks(list(r.origin_input_ids) + list(r.output_ids) + text_of(3 + k, 20 + k), 4)
        x.answers()
    finally:
        prj.reset_for_tests()
    assert len(went) == 4 and not asks and all(row == [s] * len(row) for s, row in seen) and max(len(row) for _s, row in seen) > 2
    assert [s for s, _row in seen][0] == 1.0 and {s for s, _row in seen} == {0.0, 1.0}


def test_windows():
    w = (1, 2, 3, 4, 6, 8, 12, 16)
    assert [R.windows(n, w) for n in (1, 5, 16, 17, 41)] == [[(1, 1)], [(5, 6)], [(16, 16)], [(16, 16), (1, 1)], [(16, 16), (16, 16), (9, 12)]]
    for n in range(1, 200):
        got = R.windows(n, w)
        assert sum(k for k, _w in got) == n and all(k <= width and width in w for k, width in got) and all(k == 16 for k, _w in got[:-1])
    wide, ms = (*w, 32, 64, 128), lambda rows: 14.0 + rows
    took = lambda rounds: sum(ms(width) for _k, width in rounds)  # noqa: E731
    for n in range(1, 300):
        got = R.windows(n, wide, ms)
        assert sum(k for k, _w in got) == n and all(0 < k <= width and width in wide for k, width in got) and all(k == width for k, width in got[:-1])
        assert took(got) <= took([(1, 128)] * -(-n // 128)) and took(got) <= took(R.windows(n, w))
    assert [R.windows(n, wide, ms) for n in (33, 65, 120, 139)] == [[(32, 32), (1, 1)], [(64, 64), (1, 1)], [(120, 128)], [(128, 128), (11, 12)]]
    assert R.windows(120, wide, lambda rows: 14.0 if rows < 128 else 900.0)[0][1] == 64                    # (dear for whatever reason: then not)


def reader(monkeypatch, **kw):
    m = types.SimpleNamespace(home=torch.device("cpu"), pace=types.SimpleNamespace(sizes=[1, 2, 3, 4, 6, 8, 12, 16]), keeper=None, _states={}, _bench=None, text=types.SimpleNamespace(tap=None),
                              fixed=types.SimpleNamespace(reads=0, ctx=1 << 20, wide=16), **kw)
    monkeypatch.delenv(R.ENV, raising=False), monkeypatch.delenv("FLLIPER_DS41_TRACE", raising=False)
    monkeypatch.setattr(R.deepseek_v41_trace, "folder", lambda: "")
    return R.Reader(m, None)


def test_what_takes_the_pass(monkeypatch):
    r, req = reader(monkeypatch), types.SimpleNamespace(multimodal_inputs=None)
    why = lambda first=0, slots=(0,), lens=(5,), whole=(5,), reqs=(req,): r.why_not(first, slots, lens, whole, reqs)  # noqa: E731
    assert why() is None and why(slots=(0, 1)) == "several at once" and why(whole=None) == "somebody reads more than its last row" and why(whole=(9,)) == "not its end"
    assert why(first=8, whole=(13,)) == "a piece of a longer one"          # (nobody keeps conversations: it can only be that)
    r.m.keeper = types.SimpleNamespace(tree=object(), continues=lambda req, st, first: first == 8)
    assert why(first=8, whole=(13,)) == "a piece of a longer one" and why(first=10, whole=(15,)) is None
    assert why(reqs=(types.SimpleNamespace(multimodal_inputs=object()),)) == "an image"
    r.m.middle = types.SimpleNamespace(req=req)                    # (the card is further than the runtime's pass: nobody "continues" there)
    assert why(first=10, whole=(15,)) == "a piece of a longer one"
    r.m.middle.req = object()
    assert why(first=10, whole=(15,)) is None
    r.m.text.tap = print
    assert why() == "somebody listens to the blocks"


@pytest.mark.parametrize("beside", [False, True])
def test_nobody_reads_by_rounds_beside_the_answers(monkeypatch, beside):
    """A prompt on a thread of its own: its rounds would go through the buffers of theirs."""
    from flliper.srt import formhp_prefill_first
    from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM as M

    monkeypatch.setattr(formhp_prefill_first, "pdconc_env_on", lambda env=None: beside)
    m = types.SimpleNamespace(host=True, fixed=types.SimpleNamespace(wide=16, reads=0), pace=types.SimpleNamespace(sizes=[1, 16]), reader=None)
    M.rounds_recorded(m, None)
    assert (m.reader is None) is beside


class Card:
    """Its clock, and what it takes: a round ``rounds`` times as long as in the start the reader begins with, a pass ``passes`` times."""

    def __init__(self, monkeypatch, wide=False):
        self.r, self.now, self.rounds, self.passes, self.n = reader(monkeypatch), 0.0, 1.0, 1.0, 0
        if wide:
            self.r.widths = self.r.answers + (32, 64, 128)
        monkeypatch.setattr(R.short.time, "perf_counter", lambda: self.now)

    def asks(self, n, odd=1.0):
        """A prompt of ``n`` tokens; -> it went by rounds. ``odd``: these rounds take so many times as long, for a reason of their own."""
        r, start = self.r, R.Price.start
        self.n += 1
        r.whose = f"no. {self.n}, {n} tokens behind 0"
        begin = r.begins()
        if not r.by_rounds(n):
            self.now += self.passes * start("pass", n) / 1e3
            r.passed(n, begin)
            return False
        for key in [("begin", 0), *(("round", w) for _k, w in r.windows(n)), ("end", 0)]:
            self.now += (self.rounds * odd if key[0] == "round" else 1.0) * start(*key) / 1e3
            begin = r._took(key, begin)
        r._count("rounds", n)
        return True


def test_the_way_that_takes_least(monkeypatch, caplog):
    """Up to where so many rounds take as long as a pass; where all rounds are dearer by a new text, fewer; and passes are what they are."""
    x = Card(monkeypatch)
    lengths = (16, 60, 100, 200, 400)
    assert {n: x.asks(n) for n in lengths} == {16: True, 60: True, 100: True, 200: False, 400: False}            # (at once: these are measured times)
    with caplog.at_level(logging.INFO):
        for _ in range(14):
            for n in lengths:
                x.asks(n)
    assert R.MARK in caplog.text and "16: 35.6" in caplog.text and "reckoned with now: a round {1: 15," in caplog.text
    x.rounds = 2.2
    for _ in range(2 * R.KEEP):
        x.asks(60)
    assert not x.asks(100) and x.asks(16)
    monkeypatch.setenv(R.ENV, "0")
    assert not x.r.by_rounds(1)
    monkeypatch.setenv(R.ENV, "8")
    assert x.r.by_rounds(8) and not x.r.by_rounds(9)


def test_a_way_that_is_not_taken_is_asked_again(monkeypatch):
    """Start 91: rounds of 64 rows took three times as long for a while, prompts went by passes, and they still did when the rounds were quick again: 52 of 64. RED before: nothing measures what nobody takes."""
    x = Card(monkeypatch, wide=True)
    lengths = (57, 90, 120, 60, 110)
    assert all(x.asks(n) for n in lengths * 4)
    x.rounds = 3.2
    slow = [x.asks(n) for n in lengths * 12]
    assert 1 <= sum(slow[30:]) <= 6 and not any(a and b for a, b in zip(slow[20:], slow[21:])), slow      # (now and then one looks whether they still are, less and less often)
    x.rounds = 1.0
    again = [x.asks(n) for n in lengths * 8]
    assert True in again[:20] and again[again.index(True) + 1:].count(False) <= 2, again             # (the first one that looks is enough; the two are those that go the other way now and then)


@pytest.mark.parametrize("now", [1.0, 1.7, 2.0, 2.2, 2.5])
def test_rounds_that_are_quicker_again_but_not_as_quick_as_at_first(monkeypatch, now):
    """112 ms by a round of 64 rows against 285 by a pass, rounds 3.2 times as dear for a while and then ``now`` times. RED with all nine old times kept: a new one that lies nearer to them than to the first ones left them standing, and
    some 30 prompts went the slower way."""
    x = Card(monkeypatch, wide=True)
    x.rounds = 3.2
    for _ in range(30):
        x.asks(57)
    x.rounds = now
    way = [x.asks(57) for _ in range(45)]
    assert way.count(False) <= 17 and way[17:].count(False) <= 2, way


@pytest.mark.parametrize("n", [57, 100, 190])
def test_the_rounds_of_one_prompt_ask_once(monkeypatch, n):
    """Rounds are dear and stay so: they are asked again less and less often, however many of them a prompt has. RED before for more than one: the second round came with no gap, and what the first had found out was forgotten."""
    x = Card(monkeypatch, wide=True)
    monkeypatch.setattr(R, "RETRY", 10 ** 6)
    x.rounds = 3.2
    way = [x.asks(n) for _ in range(200)]
    assert len(x.r.windows(n)) >= (1 if n == 57 else 2) and way[:3].count(True) and way[60:].count(True) <= 14, way


@pytest.mark.parametrize("rows,ms", [(161, 362), (210, 395), (353, 452), (434, 498), (2821, 936), (3293, 1009), (4249, 1162), (4871, 1144), (5670, 1228), (6865, 1725), (9516, 2054), (15680, 2946), (15879, 2737)])
def test_a_pass_of_any_width_is_held_to_what_such_a_pass_took(rows, ms):
    """As a server with users had them. RED before: more than 1 024 rows were held to take as much more as there were more of them, 3 710 ms for 4 871."""
    assert 0.7 < R.Price().a_pass(rows) / ms < 1.5
    assert R.Price.start("wide pass", 20000) > R.Price.start("wide pass", 16384)


def test_wide_passes_say_nothing_of_narrow_ones(monkeypatch):
    """Between the questions of 150 to 250 tokens came prompts of 3 000 to 16 000. RED before: by their times a pass was held to take less than half, and a question of 161 went by one that took 362 ms, held to take 149."""
    p, mark = R.Price(), lambda t: types.SimpleNamespace(t=t, passed=lambda: True, until=lambda e: e.t - t)
    was = p.a_pass(161)
    for n in (5300, 6865, 4249, 15680, 15879, 9516, 4278, 7091, 2891):
        p.note((R._pass(n), R._step(n)), mark(0.0), mark(0.4 * R.Price.start("wide pass", n)), n)
    assert p.a_pass(161) == was and p.a_pass(6865) < 0.6 * R.Price.start("wide pass", 6865)
    p.note((R._pass(210), R._step(210)), mark(0.0), mark(2.0 * R.Price.start("pass", 210)), 210)
    assert p.a_pass(161) >= was


def machine(rounds, passes, prompts, dear=lambda i: 1.0, sizes=(20, 400), seed=1):
    """A machine on which rounds take ``rounds`` times and passes ``passes`` times what the reader begins with (rounds of prompt ``i`` ``dear(i)`` times that), and times lie some 12 % apart: -> the price, and of every prompt (it went by
    rounds, how much longer than the better way, in its time)."""
    p, g, went, start = R.Price(), random.Random(seed), [], R.Price.start
    mark = lambda t: types.SimpleNamespace(t=t, passed=lambda: True, until=lambda e: e.t - t)
    note = lambda key, ms, n=None: p.note(key, mark(0.0), mark(ms * math.exp(g.gauss(0.0, 0.12))), n)
    for i in range(prompts):
        n, f = g.randint(*sizes), rounds * dear(i)
        takes = {w: p.round(w) for w in (1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128)}
        widths = [w for _k, w in R.windows(n, tuple(takes), takes.get)]
        true = {True: sum(f * start("round", w) for w in widths) + rounds * sum(R.AROUND.values()), False: passes * start(R._pass(n), n)}
        way = p.by_rounds(n, widths)
        for w in widths if way else ():
            note(("round", w), f * start("round", w))
        for kind in R.AROUND if way else ():
            note((kind, 0), rounds * R.AROUND[kind])
        if not way:
            note((R._pass(n), R._step(n)), true[False], n)
        went.append((way, true[way] / min(true.values()) - 1.0))
    return p, went


@pytest.mark.parametrize("speed", [0.25, 0.5, 1.0, 2.0, 4.0])
def test_a_machine_that_is_slower_or_faster_than_the_one_the_times_are_from(speed):
    """The times a server begins with are those of one machine. RED before: what nobody measured for a while went back to them, and on a machine twice as fast 170 of 400 prompts took the slower way (a pass looked twice as dear as it is
    there), on one twice as slow 38."""
    for seed in (1, 2):
        p, went = machine(speed, speed, 400, seed=seed)
        assert p._here() == pytest.approx(speed, rel=0.25)
        assert sum(more > 0.05 for _way, more in went) <= 16 and sum(more for _way, more in went) / len(went) < 0.015, speed
        assert sum(more > 0.05 for _way, more in went[:40]) <= 8


@pytest.mark.parametrize("speed", [0.5, 2.0])
def test_rounds_with_answers_on_board_say_how_fast_the_machine_is_too(speed):
    """Several talk, and every prompt is read by such rounds. RED before: none of them counted, and on a machine twice as fast a pass went on looking twice as dear."""
    p, mark = R.Price(), lambda t: types.SimpleNamespace(t=t, passed=lambda: True, until=lambda e: e.t - t)
    for _ in range(8):
        p.by_rounds(200, [128, 64])
        p.note(("ride", 64), mark(0.0), mark(speed * R.Price.start("ride", 64)))
    if speed > 1.0:                                              # (a pass has shown nothing yet: it looks cheap, and is asked)
        assert p.a_pass(200) == R.Price.start("pass", 200)
        for _ in range(R.SOME):
            p.note(("pass", R._step(200)), mark(0.0), mark(speed * R.Price.start("pass", 200)), 200)
    assert p.ride(64) == pytest.approx(speed * R.Price.start("ride", 64), rel=0.2)
    assert p._here() == pytest.approx(speed) and p.a_pass(200) == pytest.approx(speed * R.Price.start("pass", 200), rel=0.05)


@pytest.mark.parametrize("rounds,passes", [(2.0, 1.0), (1.0, 2.0), (0.5, 1.0), (1.0, 0.5)])
def test_a_machine_whose_cards_are_of_another_kind(rounds, passes):
    """One way is twice as quick there, the other is not."""
    _p, went = machine(rounds, passes, 400)
    assert sum(more > 0.05 for _way, more in went) <= 32 and sum(more for _way, more in went) / len(went) < 0.06


@pytest.mark.parametrize("speed", [0.5, 1.0, 2.0])
def test_an_hour_of_dear_rounds_is_not_the_machine(speed):
    """Rounds alone take three times as long for sixty prompts: soon after it nobody goes the slower way any more, on any machine."""
    p, went = machine(speed, speed, 250, dear=lambda i: 3.2 if 40 <= i < 100 else 1.0, sizes=(57, 57))
    assert p._here() == pytest.approx(speed, rel=0.25) and sum(way for way, _more in went[45:100]) <= 20
    assert sum(not way for way, _more in went[100:]) <= 20 and all(way for way, _more in went[130:160])


def test_a_time_that_is_read_late_is_no_gap(monkeypatch):
    """The card is still at the last prompt when the next one's way is chosen: its time comes a prompt later. RED with the number of the prompt that read it: every one of them counted as asked again."""
    p, mark = R.Price(), lambda t, there=True: types.SimpleNamespace(t=t, passed=lambda: there, until=lambda e: e.t - t)
    ms, late = 2.0 * R.Price.start("round", 64), []
    monkeypatch.setattr(R, "RETRY", 10 ** 6)
    for i in range(12):
        p.by_rounds(57, [64])
        end = mark(ms, there=False)
        p.note(("round", 64), mark(0.0), end)
        late.append(end)
        if i:
            late[-2].passed = lambda: True
        p.of(("round", 64))
        assert p.held.get("round", 0) == 0 and p._usual("round") >= p._lately("round") * 0.999
    assert p.round(64) == pytest.approx(ms, rel=0.12)
    p.note(("round", 64), mark(5.0), mark(5.0))                                                     # (a clock that stands still is no error)
    late[-1].passed = lambda: True
    p.of(("round", 64))


def test_one_that_took_long_for_a_reason_of_its_own_moves_nothing(monkeypatch):
    """The first round of 32 rows ever took 189 ms, and that was the price of all of them for the rest of the start. RED before."""
    x = Card(monkeypatch, wide=True)
    before = x.r.price.round(32)
    assert x.asks(30, odd=189.0 / before)
    x.r.price.of(("round", 32))
    assert x.r.price.round(32) < 1.15 * before and x.r.price.round(64) < 1.05 * R.Price.start("round", 64)
    assert x.asks(30) and x.asks(60)


def test_a_width_of_its_own_and_a_text_of_its_own(monkeypatch):
    """What all widths have in common is known from any of them at once; what one of them has beside that is learnt slowly."""
    x = Card(monkeypatch, wide=True)
    p = x.r.price
    x.rounds = 1.6
    for _ in range(R.KEEP):
        x.asks(16)
    assert p.round(64) == pytest.approx(1.6 * p.start("round", 64), rel=0.12) and p.round(16) == pytest.approx(1.6 * p.start("round", 16), rel=0.05)
    start, mark = R.Price.start, lambda t: types.SimpleNamespace(t=t, passed=lambda: True, until=lambda e: e.t - t)
    for _ in range(80):
        for w in (16, 64, 128):
            p.note(("round", w), mark(0.0), mark(start("round", w) * (1.4 if w == 128 else 1.0)))
        p.of(("round", 1))
    assert p.round(128) == pytest.approx(1.4 * start("round", 128), rel=0.06) and p.round(16) == pytest.approx(start("round", 16), rel=0.06)


def test_a_jump_is_said_with_the_prompt_it_came_from(monkeypatch, caplog):
    """A time more than twice off what it was held to be, and the turn of all of them; not each time again."""
    x = Card(monkeypatch, wide=True)
    caplog.set_level(logging.INFO)
    said = lambda level: [r.getMessage() for r in caplog.records if r.levelno == level and "held to take" in r.getMessage()]  # noqa: E731
    for n in (57, 90, 57):
        x.asks(n)
    assert not said(logging.INFO) and not said(logging.WARNING)
    x.asks(57, odd=3.0)
    x.r.price.of(("round", 64))
    line, = said(logging.INFO)
    assert "a round of 64 rows took 301 ms, held to take 100 (no. 1 of those more than twice off): prompt no. 4, 57 tokens behind 0 | a round of any width is held to take x1.0" in line, line
    x.rounds = 3.0
    for _ in range(12):
        x.asks(57)
    turned, = said(logging.WARNING)
    assert ", 57 tokens behind 0 | " in turned and " now, x1.00 when that was last said" in turned
    assert len(said(logging.INFO)) <= R.JUMPS


@pytest.mark.parametrize("said,most", [(None, None), ("", None), ("1", None), ("on", None), ("0", 0), ("off", 0), ("48", 48), ("-3", 0), ("many", None)])
def test_the_switch(monkeypatch, said, most):
    monkeypatch.delenv(R.ENV, raising=False) if said is None else monkeypatch.setenv(R.ENV, said)
    assert R.most() == most and R.on() is (most != 0)


def test_the_other_way_now_and_then(monkeypatch):
    """If it may be the quicker one by now; not if it is far from it."""
    p = R.Price()
    monkeypatch.setattr(p, "rounds", lambda widths: 45.0 * len(widths)), monkeypatch.setattr(p, "a_pass", lambda n: 140.0)
    assert [p.by_rounds(30, [16, 16]) for _ in range(2 * R.RETRY)].count(False) == 2
    monkeypatch.setattr(p, "a_pass", lambda n: 900.0)
    assert all(p.by_rounds(60, [16] * 4) for _ in range(2 * R.RETRY))


def test_what_a_pass_takes_by_its_rows():
    p = R.Price()
    ms = [p.a_pass(n) for n in (1, 16, 40, 64, 100, 128, 200, 256, 400, 512, 1024, 4096)]
    assert ms == sorted(ms) and ms[0] == ms[1] == 175.0 and ms[3] == 285.0 and ms[5] == 310.0 and ms[-2] == 590.0 and ms[-1] == 1130.0
