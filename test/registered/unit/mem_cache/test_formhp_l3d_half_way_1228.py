# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D: a restore fails while its copies onto the card are on their way. Its rows go back to the pool, and another conversation writes its own there: what came late would lie under that one's tokens, and every search of
its own would go by somebody else's keys. Real here: the tree, the pools, the store and its files, the restore and its waits, the other conversation (test_formhp_l3d_1221's server); the card's queue is the test's. CPU only."""
from __future__ import annotations

import contextlib
import logging

import pytest

from flliper.srt import formhp_l3d as L3
from flliper.test.ci.ci_register import register_cpu_ci

from test_formhp_l3d_1221 import _check_rows, _no_tier_left_behind, _Server, _session, _turn  # noqa: F401 -- with its fixture (autouse)
from test_formhp_l3d_damaged_1226 import MORE, OTHER, _plan, root  # noqa: F401 -- a fixture

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class Card:
    """What was launched is made when somebody waits for it, or when the test says that its time has come. ``then`` = does it still answer once the keys are on their way?"""

    def __init__(self, then):
        self.todo, self.answers, self.then = [], True, then

    def launch(self, copy):
        self.todo.append(copy)

    def make(self):
        while self.todo:
            self.todo.pop(0)()

    def synchronize(self):
        if not self.answers:
            raise RuntimeError("the card does not answer")
        self.make()

    def query(self):                                          # (as the event behind all of it)
        if self.answers:
            self.make()
        return self.answers


class Keys:
    """The search keys of a layer on the card."""

    def __init__(self, t, card, fails):
        self.t, self.card, self.fails = t, card, fails

    def index_copy_(self, dim, ids, keys):
        self.card.answers = self.card.then
        if self.fails:
            raise RuntimeError("CUDA out of memory")
        ids, keys = ids.clone(), keys.clone()
        self.card.launch(lambda: self.t.index_copy_(dim, ids, keys))


@pytest.fixture
def back(monkeypatch, root):  # noqa: F811
    """A conversation on the disk, the next start, and its return: everything but the reading is done. The pool has as many free rows as it needs, not one more."""
    def make(then):
        _s1, prompt, out, _states = _session(monkeypatch, root)
        s, card = _Server(monkeypatch, root), Card(then)
        said = list(prompt) + list(out)
        s.held = s.allocator.alloc(s.allocator.available_size() - len(said) + 1)
        s.l3.streams = (None, card)
        monkeypatch.setattr(L3.L3D, "_stream_ctx", staticmethod(lambda _s: contextlib.nullcontext()))
        monkeypatch.setattr(L3.L3D, "_record", lambda self, _s: [card])
        rj = _plan(s, "back", said + MORE)
        assert rj.d == len(said) - 1 and s.allocator.available_size() == 0
        return s, card, rj

    return make


class Bell:
    """What wakes the read thread: once."""

    class Over(Exception):
        pass

    def __init__(self):
        self.rung = False

    def wait(self, timeout=None):
        if self.rung:
            raise Bell.Over
        self.rung = True

    def clear(self):
        pass

    set = clear


def read(s, rj):
    """The read thread's own loop reads it, and the scheduler takes it in."""
    s.l3.restore_q.append(rj)
    s.l3.wake_r = Bell()
    with pytest.raises(Bell.Over):
        s.l3._read_loop()
    s.l3.service(s.sched)


def another(s, rj):
    """Another conversation comes, in the rows that are free. -> did it get the first one's?"""
    if s.allocator.available_size() < len(OTHER):
        s.allocator.free(s.held)
    before = set(rj.slots.tolist())
    said = OTHER[:120]
    r = _turn(s, "other", said, [8001, 8002], ((64, 64), (120, 119)))
    r = s.req("other again", said + [8001, 8002] + MORE)
    assert len(r.prefix_indices) > 100
    return r, said + [8001, 8002], bool(before & set(r.prefix_indices.tolist()))


@pytest.mark.parametrize("answers", [True, False], ids=["the card answers", "the card does not answer any more"])
def test_the_keys_of_a_later_layer_cannot_be_launched(monkeypatch, back, caplog, answers):
    """RED before: the first layer's keys came when the other conversation had written its own."""
    s, card, rj = back(answers)
    s.l3._idx2d = [Keys(t, card, fails=l == 1) for l, t in enumerate(s.l3._idx2d)]
    with caplog.at_level(logging.WARNING):
        read(s, rj)
    assert "RESTORE FAILED rid=back" in caplog.text and "CUDA out of memory" in rj.why and not s.l3.holds(rj.req), "the request computes its prompt"
    (r, said, same), late = another(s, rj), len(card.todo)
    card.make()                                               # (whatever comes late comes now)
    _check_rows(s, r, said, len(r.prefix_indices))            # every byte of the K/V and of the keys
    assert same == answers and bool(late) != answers and ("nobody's from here on" in caplog.text) != answers


def test_the_card_has_not_answered_for_minutes(monkeypatch, back, caplog):
    """RED before: the wait was over, the rows were free, the copy came afterwards."""
    s, card, rj = back(False)
    monkeypatch.setattr(L3, "_EVENT_WAIT_MAX_S", 0.05)
    s.l3._idx2d = [Keys(t, card, fails=False) for t in s.l3._idx2d]
    with caplog.at_level(logging.WARNING):
        read(s, rj)
    assert "a CUDA event did not complete within" in rj.why and not s.l3.holds(rj.req)
    (r, said, same), late = another(s, rj), len(card.todo)
    card.make()
    _check_rows(s, r, said, len(r.prefix_indices))
    assert not same and late == len(s.l3._idx2d) and "nobody's from here on" in caplog.text


@pytest.mark.parametrize("answers", [True, False], ids=["the card answers", "the card does not answer any more"])
def test_the_state_is_on_its_way_when_the_restore_fails(monkeypatch, back, caplog, answers):
    """RED before: the state came into a place that was another conversation's."""
    s, card, rj = back(True)
    ids, sid, copy, ssm_in = s.cache.req_to_token_pool.mamba_allocator, int(rj.sid.reshape(-1)[0]), L3._kcopy, L3.L3D._ssm_in
    card.state = False

    def state(self, *a):
        card.state = True
        return ssm_in(self, *a)

    def event(_self, _stream):
        if card.state:
            card.answers = answers
            raise RuntimeError("no event can be made")
        return [card]

    monkeypatch.setattr(L3, "_kcopy", lambda to, what: card.launch(lambda what=what.clone(): copy(to, what)))
    monkeypatch.setattr(L3.L3D, "_ssm_in", state), monkeypatch.setattr(L3.L3D, "_record", event)
    with caplog.at_level(logging.WARNING):
        read(s, rj)
    assert "no event can be made" in rj.why
    rows, late = s.allocator.available_size(), len(card.todo)
    given = sid in ids.alloc(ids.available_size()).reshape(-1).tolist()
    if given:
        there = s.l3.mamba.mamba_cache.temporal[:, sid]
        there.fill_(0.25)                                     # (another conversation's state)
        card.make()
        assert bool((there == 0.25).all()), "a state that came late lies in another conversation's place"
    assert given == answers and bool(late) != answers and (rows == rj.d) == answers
