"""What a round takes is learnt from rounds alone: a prompt that is read between two of them is no round's time (deepseek_v41_server.timed)."""
import time

from test_deepseek_v41_ahead_1227 import _nobody_owes_the_next_test_a_row, text_of  # noqa: F401
from test_deepseek_v41_keep_1227 import Chat, toy  # noqa: F401
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401

from flliper.srt.models import deepseek_v41_server as S


def test_a_prompt_between_two_rounds_is_no_round_s_time(toy, monkeypatch):  # noqa: F811
    """Three questions, one behind the other as fast as they can be asked, each read in 2 s (a round on a processor that has other work takes up to half a one). MUTANT (the last round's beginning stands while the prompt is read): the first round of the next answer
    brings 2 000 ms."""
    x, took, real = Chat(toy, monkeypatch), [], S.Pace.took
    monkeypatch.setattr(S.Pace, "took", lambda self, n, ms: (took.append(ms), real(self, n, ms))[1])
    pieces = x.s._pieces
    monkeypatch.setattr(x.s, "_pieces", lambda *a: (time.sleep(2.0), pieces(*a))[1])
    for k in range(3):
        x.ask(text_of(30 + k, k), 12)
    assert len(took) >= 6 and max(took) < 2000.0, sorted(took)[-4:]
    assert x.s._began is not None                                  # (rounds are timed as before)
