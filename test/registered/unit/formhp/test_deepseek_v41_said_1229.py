"""Which of a round's tokens stand, the token behind them and its place, in one launch: against torch's launches and against the words of the thing (Triton's interpreter on a machine without a card)."""
import logging
import os

import pytest
import torch

if not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"

from test_deepseek_v41_ahead_1227 import Judge, Served, _nobody_owes_the_next_test_a_row, played, text_of, toy  # noqa: E402,F401
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: E402,F401

from flliper.srt.models import deepseek_v41_said as SAID  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def by_hand(alone, best, ids, pos, many, at, lost, was, R, P):
    token, place = was[0].tolist(), was[1].tolist()
    for p in range(1 if alone else P):
        a, n = (0 if alone else int(at[p])), int(many[p])
        k = 0
        while k + 1 < n and best[a + k] == ids[a + k + 1]:
            k += 1
        token[p], place[p] = int(best[a + k]), int(pos[a]) + k + 1
    return token, place, best.tolist() + token + place + [sum(int(g[1]) for g in lost)]


@pytest.mark.parametrize("R,P,wide", [(16, 1, 16), (24, 4, 16), (8, 4, 6), (24, 2, 16), (1, 1, 1)])
def test_the_launch_and_torch_say_the_same(R, P, wide):
    """200 rounds of each shape: all drafts right, none, some, those behind a wrong one right again; a conversation without a row; the first one alone, where the others' next tokens stay. MUTANTS (the drafts behind a wrong one count; the
    rows of the conversation behind it are looked at; the others' tokens go): red."""
    seen = set()
    for alone, args, lost, was in SAID.rounds(R, P, wide, DEV, 200, R + P):
        want = by_hand(alone, *(t.cpu() for t in args), [t.cpu() for t in lost], [t.cpu() for t in was], R, P)
        for way in (SAID.by_torch, SAID.by_kernel):
            got = [t.clone() for t in was]
            way(alone, *args, lost, *got, wide)
            assert tuple(t.tolist() for t in got) == want, (way.__name__, alone, args[3].tolist())
        seen.add(want[1][0] - int(args[2][0]))
    assert len(seen) >= min(5, wide) and SAID.differs(R, P, wide, DEV, 30, 3) == ""


@played
@pytest.mark.parametrize("right,hot", [(0.9, False), (0.5, True)])
def test_an_answer_with_it(toy, right, hot):  # noqa: F811
    x = Served(toy, 21, right, hot)
    x.s._none_lost, x.s.said_at_once = torch.zeros(3, dtype=torch.int32), True
    ids = text_of(19, 21)
    x.answer(ids, 40)
    st, token = x.prompt(ids)
    judge = Judge(x, ids + [token])
    x.ahead.begin(st, x)
    for i in range(39):
        token = x.ahead.token(19 + i, token)
        judge.says(token)
    x.ahead.land()


def test_another_answer_keeps_torch_s_launches(monkeypatch, caplog):
    """... and so does an error; the switch; a round that has more rows than the launch looks at."""
    dev = torch.device("cuda")
    monkeypatch.setattr(SAID, "differs", lambda *a: "3 for 4")
    assert not SAID.settle(16, 1, 16, dev) and "NOT IN USE: 3 for 4" in caplog.text
    monkeypatch.setattr(SAID, "differs", lambda *a: 1 / 0)
    assert not SAID.settle(16, 1, 16, dev) and "ZeroDivisionError" in caplog.text
    assert not SAID.settle(32, 4, 16, dev) and "a round of 32 rows" in caplog.text
    monkeypatch.setenv(SAID.ENV, "0")
    assert not SAID.on() and not SAID.settle(16, 1, 16, dev)


@pytest.fixture(params=[torch.float32, torch.bfloat16])
def _of_the_model(request):
    """torch's default type, as model_loader.utils.set_default_torch_dtype sets it while a model is loaded."""
    was = torch.get_default_dtype()
    torch.set_default_dtype(request.param)
    yield
    torch.set_default_dtype(was)


def test_a_right_one_is_let_in(monkeypatch, caplog, _of_the_model):
    """The whole question, as a start asks it: while the model is loaded, when torch's default type is the model's."""
    from flliper.srt.models import deepseek_v41_small

    monkeypatch.setattr(SAID, "rounds", lambda *a, real=SAID.rounds: real(*a[:3], "cpu", *a[4:]))
    monkeypatch.setattr(deepseek_v41_small, "card_times", lambda ways, dev: [w() or 3.0 + i for i, w in enumerate(ways)])
    with caplog.at_level(logging.INFO):
        assert SAID.settle(24, 4, 16, torch.device("cuda")), caplog.text
    assert "DS41-SAID right" in caplog.text and "3 us on the card in the place of 4" in caplog.text
