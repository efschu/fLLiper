# SPDX-License-Identifier: Apache-2.0
"""DS41 DISK: the end of a prompt that recorded rounds have read goes to the disk like one a pass has read, and is gone on from behind a restart.

Such a prompt has no pass whose memory its windows stand in: they are kept out of the rings (models/deepseek_v41_read, ``Keeper.rounds_read``). The worlds are those of test_deepseek_v41_disk_1228 and
test_deepseek_v41_places_1228, the rounds that read are test_deepseek_v41_read_1229's. Every token of every answer, and every row and window it goes on from, is judged by the sequence form that read the same text from its first
token on, so an answer behind a restart is the one there would have been without it."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import types

import pytest
import test_deepseek_v41_disk_1228 as DK
from test_deepseek_v41_ahead_1227 import text_of
from test_deepseek_v41_disk_1228 import P, _folder, many, serve, talk, toy, world  # noqa: F401 -- (the fixtures)
from test_deepseek_v41_keep_1227 import ARGS
from test_deepseek_v41_read_1229 import by_rounds
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: F401

from flliper.srt.models import deepseek_v41_disk as DISK
from flliper.srt.models import deepseek_v41_keep as KEEP


def whole(n):
    """So many of ``n`` tokens are whole pages."""
    return n // 2 * 2


@pytest.mark.parametrize("new", [1, 2, 9, 20])
def test_who_goes_on_behind_the_prompt_finds_its_end_behind_a_restart(serve, monkeypatch, new):  # noqa: F811
    """The next question goes on from the prompt and not from its answer, as when somebody has an answer given anew: only the place rounds have left is there for him."""
    x = serve()
    went = by_rounds(x, monkeypatch, lambda n: n <= 24)
    _c, text = talk(x, text_of(60, 1))
    ids = text + text_of(new, 2)
    talk(x, ids, 9 + KEEP.BACK)                                                                      # (the end of a shorter answer would serve the end of the prompt, too)
    assert len(went) == 1 and went[0][0] > 60 and new <= went[0][1] <= 24, went                      # (the first prompt by a pass, the second one's new tokens by rounds)
    y = serve()
    by_rounds(y, monkeypatch, lambda n: n <= 24)
    cached, text = talk(y, ids + text_of(7, 3))
    assert cached == whole(len(ids)) == y.restored[-1]
    z = serve()
    assert talk(z, text + text_of(5, 4))[0] == whole(len(text) - 1) == z.restored[-1]               # (and what y has said behind it, by rounds as well)


def test_mutant_rounds_leave_no_place(serve, monkeypatch):  # noqa: F811
    """... and the test above sees it if the end rounds have read is not kept: behind the restart the last question is read once more, from the answer in front of it on."""
    def nothing(self, st):
        self._turn_to(st)
        self.n, self.was = st.pos, None

    monkeypatch.setattr(KEEP.Keeper, "rounds_read", nothing)
    x = serve()
    went = by_rounds(x, monkeypatch, lambda n: n <= 24)
    _c, text = talk(x, text_of(60, 1))
    ids = text + text_of(9, 2)
    talk(x, ids, 9 + KEEP.BACK)
    y = serve()
    assert len(went) == 1 and talk(y, ids + text_of(7, 3))[0] == whole(len(text) - 1)


def behind(x, monkeypatch, folder):
    """The disk tier behind a world of several places (as in test_an_answer_that_waits_is_not_over)."""
    _folder(monkeypatch, folder)
    s, d, over = x.sched, DISK.Disk(P), x._over
    s.tree_cache, s.server_args, s.tp_rank, s.running_batch.is_empty = x.tree, ARGS(), 0, lambda: not s.running_batch.reqs
    x._over = lambda r: (setattr(r, "to_finish", True), over(r))                                   # (the scheduler has said so to everybody)
    assert d.attach(s, start=False), d.why
    d.store.open(d.ident)
    d.state = "ready"
    x.disk, x.threads, x.restored = d, False, []
    x.comes = types.MethodType(DK.Kept.comes, x)
    DK.SERVERS[id(x.tree)] = x
    return d


def turns(x, done, most=3000):
    for _ in range(most):
        if done():
            return
        x.turn()
        x.disk.service(x.sched)
        while x.disk.persist_q:
            x.disk._run_persist(x.disk.persist_q.popleft())
    raise AssertionError("it never ends")


def answered(x):
    """Everybody has his answer, and what they leave is on the disk."""
    turns(x, lambda: not x.sched.waiting_queue and not x.sched.running_batch.reqs)
    rest = iter(range(60))
    turns(x, lambda: next(rest) > 20 and not x.disk.told)
    bad = {k: v for k, v in x.disk.stats.items() if v and k in ("persist_failed", "persist_hook_error", "service_error", "restore_failed")}
    assert not bad, bad


def test_prompts_rounds_have_read_beside_the_answers_of_others(many, serve, monkeypatch, tmp_path):  # noqa: F811
    """Three conversations at once and their next questions, all read by rounds while the others wait in the middle of their answers. Behind the restart each goes on from where its last prompt ended."""
    x = many()
    went = by_rounds(x, monkeypatch)
    behind(x, monkeypatch, tmp_path / "l3" / "ds41")
    first = [x.asks(text_of(40 + 9 * k, k), 12 + 5 * k) for k in range(3)]
    answered(x)
    again = [x.asks(list(r.origin_input_ids) + list(r.output_ids) + text_of(3 + k, 20 + k), 9 + KEEP.BACK) for k, r in enumerate(first)]
    answered(x)
    assert len(went) == 6 and all(n < 12 for _a, n, _r in went[3:]), went
    y = many()
    by_rounds(y, monkeypatch)
    behind(y, monkeypatch, tmp_path / "l3" / "ds41")
    on = [y.asks(list(r.origin_input_ids) + text_of(5, 60 + k), 9) for k, r in enumerate(again)]
    answered(y)
    assert [r.cached for r in on] == [whole(len(r.origin_input_ids)) for r in again] and all(n > 0 for n in y.restored), (y.restored, [r.cached for r in on])
    y.sound()
