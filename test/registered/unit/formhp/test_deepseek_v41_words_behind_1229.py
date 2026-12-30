"""A round goes out as soon as it is known how many tokens it has; its words and rows are laid by another thread meanwhile, and the card takes them behind its first gate (deepseek_v41_words)."""
import logging
import os
import re
import threading
import time

import pytest
import test_deepseek_v41_ahead_1227 as AH
import test_deepseek_v41_together_1228 as TO
import torch
from test_deepseek_v41_ahead_1227 import _nobody_owes_the_next_test_a_row, played, text_of  # noqa: F401
from test_deepseek_v41_engram_rows_1229 import _the_reader_s_thread_needs_nobody, toy  # noqa: F401
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401

from flliper.srt.models import deepseek_v41_ahead as A
from flliper.srt.models import deepseek_v41_server as S
from flliper.srt.models import deepseek_v41_words as W


def answered(x, prompt, seed, n=60):
    """An answer, judged token by token; -> what was said."""
    ids = text_of(prompt, seed)
    x.answer(ids, n + 1)
    st, token = x.prompt(ids)
    judge, said = AH.Judge(x, ids + [token]), [token]
    x.ahead.begin(st, x)
    for i in range(n):
        token = x.ahead.token(prompt + i, token)
        judge.says(token)
        said.append(token)
        x.card.idle()
    x.ahead.land()
    return said


def words_of_every_round(x):
    """What the card computes each round from: its words, once they are there."""
    seen, step = [], x.s.fixed.step

    def stepped(*a, **k):
        s = x.s
        n, got = int(s.round_n.sum()), s.round_words.tolist()
        seen.append((got[:n], got[s.fixed.most:]))
        return step(*a, **k)

    x.s.fixed.step = stepped
    return seen


@played
@pytest.mark.parametrize("filed", [False, True])
@pytest.mark.parametrize("prompt,right,hot", [(1, 0.8, False), (17, 0.95, False), (40, 0.3, False), (33, 0.8, True)])
def test_the_same_rounds_either_way(toy, monkeypatch, prompt, right, hot, filed):  # noqa: F811
    """Every round but an answer's first goes out in front of its words, and is computed from the same as if they had been copied. (Its last one is dropped.) The embedding's table is in RAM, as a server has it that names no folder for it, or in a
    file. RED before with the table in RAM: no round did, and nothing said so. MUTANTS: the words' number is not looked at and the round is one that was launched the other way; the gate opens in front of the words: red."""
    monkeypatch.setattr(S.Pace, "took", lambda self, n, ms: None)                                # (a round's width goes by the clock: here by the line it begins with)
    got = {}
    for on in (True, False):
        monkeypatch.setenv(W.ENV, str(int(on)))
        x = AH.Served(toy, prompt, right, hot, True, filed)
        assert x.ahead.hand is not None and (x.ahead.table is not None) == filed
        seen = words_of_every_round(x)
        said = answered(x, prompt, prompt)
        assert x.firsts == (x.launched - 1 if on else 0) and x.launched > 15 and x.s.draft_lost == 0
        got[on] = said, {w[1][-1]: w for w in seen}
    assert got[True][0] == got[False][0]
    both = set(got[True][1]) & set(got[False][1])
    assert len(both) > 15 and all(got[True][1][k] == got[False][1][k] for k in both)


@played
def test_the_line_says_how_late_the_words_came(toy, monkeypatch, caplog):  # noqa: F811
    """... of the rounds that went out in front of them, from the launch's call on."""
    monkeypatch.setattr(A, "EVERY", 16)
    x = AH.Served(toy, 3, 0.7, False, True, True)
    with caplog.at_level(logging.INFO):
        answered(x, 14, 3, 70)
    said = [re.search(r"(\d+) rounds went out in front of their words: those were laid ([\d.]+) ms behind the launch's call \(90 %: ([\d.]+), most ([\d.]+)\)", r.getMessage()) for r in caplog.records if "DS41 ahead: 16 rounds" in r.getMessage()]
    assert said and all(said) and all(1 <= int(m[1]) <= 17 and float(m[2]) <= float(m[3]) + 0.01 for m in said)


@played
def test_the_reader_is_asked_for_in_front_of_the_launch(toy):  # noqa: F811
    """Its switch may turn while the words are laid. RED before: the thread asked again, got nobody, and the card stood at its gate."""
    x = AH.Served(toy, 15, 0.9, False, True, True)
    launch, fixed = x.launch, x.s.fixed

    def launched(rung, there, posted, begun, out=None):
        if out is None:
            return launch(rung, there, posted, begun)

        def goes():
            fixed.reader = lambda: None
            out()

        def is_there():
            there()
            del fixed.reader

        return launch(rung, is_there, posted, begun, out=goes)

    x.launch = launched
    answered(x, 16, 15, 40)
    assert x.firsts > 8


@played
def test_the_switch_turns_in_the_middle_of_an_answer(toy, monkeypatch):  # noqa: F811
    """A round that was launched with its words in front of it finds another's in the host's memory, and keeps its own."""
    x = AH.Served(toy, 5, 0.8, False, True, False)
    ways, launch = [], x.launch

    def launched(*a, **k):
        ways.append(k.get("out") is not None)
        monkeypatch.setenv(W.ENV, str(len(ways) // 3 % 2))
        return launch(*a, **k)

    x.launch = launched
    answered(x, 21, 5, 80)
    assert sum(ways) > 8 and len(ways) - sum(ways) > 8


@played
@pytest.mark.parametrize("who,right,filed", [((0, 2), 0.9, False), ((1, 2, 3), 0.8, True), ((2, 0, 3, 1), 0.8, False)])
def test_the_rounds_of_several(toy, who, right, filed):  # noqa: F811
    x = TO.Several(toy, len(who), right, False, open_=who, filed=filed)
    for k in who:
        x.comes(k, text_of(9 + 17 * k, k))
    first = True
    while min(len(x.said[k]) for k in who) < 40:
        x.decode(who, first)
        first = False
    x.ahead.land()
    assert x.firsts > 0.8 * x.launched > 10


@played
@pytest.mark.parametrize("filed", [False, True])
def test_the_card_waits_for_a_thread_that_is_slow(toy, filed):  # noqa: F811
    """The words take 50 ms now and then: the card stands at the round's first gate, and computes from the right ones behind it."""
    x = AH.Served(toy, 7, 0.9, False, True, filed)
    late, n = x.s.late_words, []
    laid = late.open

    def slow(number):
        n.append(threading.current_thread().name)
        if len(n) % 5 == 0:
            time.sleep(0.05)
        laid(number)

    late.open = slow
    answered(x, 12, 7, 50)
    assert x.firsts > 10 and x.card.stood > 0 and set(n) == {"ds41-words"} and len(n) == x.firsts


@played
def test_a_launch_that_never_came_leaves_nobody_waiting(toy, monkeypatch):  # noqa: F811
    """It had said that its words come late, and nothing was launched. Whoever comes next with his words in front of him does not wait for those. MUTANT (the card waits as long as a number stands there, and nobody puts it back): it stands at the
    gate until it gives up."""
    x = AH.Served(toy, 17, 0.9, False, True, False)
    late, launch, n = x.s.late_words, x.launch, []

    def launched(*a, out=None, **k):
        n.append(out is None)
        monkeypatch.setenv(W.ENV, str(int(len(n) % 4 == 0)))
        if out is None:
            number = x.s.fixed.number - 1                                           # (the one that failed: numbers are never used twice)
            x.card.put(lambda: late.late.fill_(number))
        return launch(*a, **k, **({} if out is None else {"out": out}))

    x.launch = launched
    answered(x, 18, 17, 80)
    assert sum(n) > 10 and len(n) - sum(n) > 1 and int(late.count.sum()) == 0


@played
@pytest.mark.parametrize("hot", [False, True])
def test_what_a_round_computes_is_decided_when_it_goes_out(toy, hot):  # noqa: F811
    """The thread that lays the words comes to it late, and whatever is kept of the conversation has changed by then: the round has the words it was launched with. MUTANT (they are read off the conversation when they are laid): red."""
    x = AH.Served(toy, 13, 0.8, hot, True, True)
    give, launch, late, asked = x.ahead.hand.give, x.launch, [], []

    def held(job):
        got = W.Given(job)
        late.append(got)
        return got

    def launched(rung, there, posted, begun, out=None):
        if out is None:
            return launch(rung, there, posted, begun)

        def goes():
            x.ahead.hand.give = held
            try:
                out()
            finally:
                x.ahead.hand.give = give
            w, g = x.ahead.who[0], late.pop()
            was = w.at, w.token, w.ids, w.before, w.drawn, w.sure
            w.at, w.token, w.ids, w.before, w.drawn, w.sure = 7, 0, [0] * 5, torch.zeros_like(w.before), 0, [0.0] * 5
            try:
                g.job()
            finally:
                w.at, w.token, w.ids, w.before, w.drawn, w.sure = was
                g._over.release()
            asked.append(rung)

        return launch(rung, there, posted, begun, out=goes)

    x.launch = launched
    answered(x, 23, 13, 60)
    assert len(asked) > 15


@played
def test_what_breaks_the_laying_off_is_said_by_the_launch(toy):  # noqa: F811
    """A row that cannot be read ends the answer with that error, not with a card that waits; the next answer has its own words."""
    x = AH.Served(toy, 9, 0.9, False, True, True)
    ids, take, on = text_of(15, 9), x.s.trunk.embed.take, []
    x.answer(ids, 40)
    st, token = x.prompt(ids)
    x.ahead.begin(st, x)
    token = x.ahead.token(15, token)

    def fails(t):
        if threading.current_thread().name == "ds41-words":
            on.append(1)
            raise OSError(5, "a row: played")
        return take(t)

    x.s.trunk.embed.take = fails
    with pytest.raises(OSError, match="a row: played"):
        for i in range(12):
            token = x.ahead.token(16 + i, token)
    assert on
    # what the round that broke off left behind: its words never came, and nobody computes it
    x.s.trunk.embed.take = take
    x.card.todo.clear(), x.card.passed.clear()
    y = AH.Served(toy, 11, 0.8, False, True, True)
    answered(y, 19, 11, 40)


def late_words(n, device="cpu"):
    both = W.room(torch.arange(n, dtype=torch.int64, device=device))
    return W.Words(both), both


def test_the_runs_in_front_of_a_recording_keep_their_words():
    """They have the number 0, and nobody has laid anything yet."""
    w, both = late_words(20)
    both[19] = 0
    was = both.clone()
    w.wait()
    assert torch.equal(both, was)


def test_the_words_of_another_round_are_left_alone():
    """The card takes the host's words if it was told to wait for them and they have its number, all or none of them."""
    w, both = late_words(20)
    w.rows[:] = 100 + torch.arange(20).numpy()
    w.rows[-1] = 19
    w.open(19)
    w.wait()
    assert both[:-1].tolist() == list(range(20))                                    # (its words stood there: nobody asked for others)
    w.of(21)
    with pytest.raises(RuntimeError, match="the words of round 21 are not there, those of round 19 are"):
        w.wait()
    with pytest.raises(RuntimeError, match="round 21 are said to be there, those of round 19 are"):
        w.open(21)
    w.rows[-1] = 21
    w.open(21)
    w.wait()
    assert both[:-1].tolist() == [100 + i for i in range(19)] + [21]
    both[:-1] = torch.arange(100, 120)                                              # the next round is launched the other way: it has another number
    w.rows[:-1] = -7
    w.wait()
    assert both[:-1].tolist() == list(range(100, 120))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need a card")
@pytest.mark.parametrize("n", [15, 65, 107, 233])
def test_the_kernels(n):
    w, both = late_words(n, "cuda")
    w.rows[:] = 1000 + torch.arange(n).numpy()
    w.rows[-1] = 500
    w.wait()
    assert both[:-1].tolist() == list(range(n)) and w.count.tolist() == [0, 0, 0]
    w.of(500)
    w.open(500)
    w.wait()
    assert both[:-1].tolist() == [1000 + i for i in range(n - 1)] + [500] and w.count.tolist() == [1, 0, 0]
    w.of(501)
    from flliper.srt.models import deepseek_v41_kernels as K

    K.hold(w.card[-1:], w.late, w.at, w.count, 1000)                                # (nobody lays them: it goes on, and has counted that)
    K.fetch(w.card, w._from, w.late)
    assert both[:-1].tolist() == [1000 + i for i in range(n - 1)] + [501] and w.count.tolist() == [1, 1, 0]


@pytest.mark.parametrize("n", [15, 65, 107, 233])
def test_the_kernels_without_a_card(monkeypatch, n):
    from triton.runtime.interpreter import InterpretedFunction

    from flliper.srt.models import deepseek_v41_kernels as K

    monkeypatch.setattr(K, "_HOLD", None), monkeypatch.setattr(K, "_FETCH", None)
    was = K._late_kernels()
    for name, k in zip(("_HOLD", "_FETCH"), was):
        monkeypatch.setattr(K, name, k if isinstance(k, InterpretedFunction) else InterpretedFunction(k.fn))
    w, both = late_words(n)
    go = lambda looks=50: (K.hold(w.card[-1:], w.late, w.at, w.count, looks), K.fetch(w.card, w._from, w.late))  # noqa: E731
    w.rows[:] = 1000 + torch.arange(n).numpy()
    w.rows[-1] = 500
    go()
    assert both[:-1].tolist() == list(range(n)) and w.count.tolist() == [0, 0, 0]
    w.of(500), w.open(500)
    go()
    assert both[:-1].tolist() == [1000 + i for i in range(n - 1)] + [500] and w.count.tolist() == [1, 0, 0]
    w.of(501), w.rows[:-1].fill(-7)
    go()
    assert both[:-1].tolist() == [1000 + i for i in range(n - 1)] + [501] and w.count.tolist() == [1, 1, 0]


def test_a_round_that_went_on_without_its_words_is_nobody_s(toy):  # noqa: F811
    """What the words' gate has counted is among what the card names behind the round, as with the rows of the tables."""
    x = AH.Served(toy, 1, 0.9, False, True, False)
    x.s._name()
    assert int(x.s._named[-1]) == 0
    x.s.late_words.count[1] += 1
    x.s._name()
    assert int(x.s._named[-1]) == 1


@pytest.mark.parametrize("late,gate,reader,why", [(None, 1, 1, "no place"), (1, None, 1, "no gate"), (1, 1, None, "nobody of the library's"), (1, 1, 1, "")])
def test_the_start_says_whether_it_is_in_use(monkeypatch, caplog, late, gate, reader, why):
    """RED before: with the table in RAM nobody laid anything behind a launch, and no line said so."""
    monkeypatch.setattr(W, "Hand", lambda name: name)
    with caplog.at_level(logging.INFO):
        assert (W.hand_for(late, gate, reader) is None) == bool(why)
    assert ("NOT IN USE" in caplog.text and why in caplog.text) if why else "DS41-WORDS-BEHIND right" in caplog.text


def test_the_thread_does_one_thing_after_the_other():
    hand, did = W.Hand("a hand"), []
    try:
        gave = [hand.give(lambda i=i: (time.sleep(0.002 * (i % 3)), did.append(i))) for i in range(20)]
        broke = hand.give(lambda: 1 / 0)
        last = hand.give(lambda: did.append("last"))
        for g in gave:
            g.result()
        with pytest.raises(ZeroDivisionError):
            broke.result()
        last.result(), last.result()
        assert did == [*range(20), "last"]
    finally:
        hand.close()


def test_the_thread_keeps_off_the_processors_that_are_somebody_s(monkeypatch):
    """Those of the experts' threads and of the scheduler, also when they are taken after it has begun. RED without: on an expert's processor it waits for a thread that never gives way, and the card with it."""
    from flliper.srt import formhp_bg_pin as bg

    all_of_them = sorted(os.sched_getaffinity(0))
    if len(all_of_them) < 4:
        pytest.skip("fewer than four processors")
    monkeypatch.setattr(W.Hand, "LOOK", 1)
    taken: list = []
    monkeypatch.setattr(bg, "reserved_cpus", lambda: tuple(taken))
    hand, seen = W.Hand("a hand"), []
    try:
        for now in ([], all_of_them[:2], all_of_them[:2] + all_of_them[-1:]):
            taken[:] = now
            hand.give(lambda: seen.append(sorted(os.sched_getaffinity(0)))).result()
            assert seen[-1] == [c for c in all_of_them if c not in now]
        assert sorted(os.sched_getaffinity(0)) == all_of_them, "it moved the one that gives"
    finally:
        hand.close()


def test_a_start_without_pinned_memory_copies_them(monkeypatch, caplog):
    monkeypatch.setattr(W, "Words", lambda both: 1 / 0)
    assert W.open_(W.room(torch.zeros(3, dtype=torch.int64))) is None and "NOT IN USE" in caplog.text


def test_the_switch(monkeypatch):
    monkeypatch.delenv(W.ENV, raising=False)
    assert W.on()
    for v in ("0", "off", "false", "no"):
        monkeypatch.setenv(W.ENV, v)
        assert not W.on()
