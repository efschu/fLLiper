# SPDX-License-Identifier: Apache-2.0
"""ds41-1229 (FORMHP-LEND-PAUSE, CPU only): the lent levels the next prompt is likely to need go back while nobody writes, not while it waits.

The world of test_formhp_k48_lend_height_1222 (the REAL tick / note_extend / before_prefill, the module's clock) with the height rule off, as DeepSeek-V4.1's start has it, and pauses between an answer and the next
prompt:

  * a prompt that needs what the ones before it needed waits for nothing; the answer behind it has every level again;
  * the most one of the last three took counts, a long prompt's passes as one; a level more than that is given back in front of the pass, as before;
  * nothing goes back before a prompt was seen, while somebody writes, or with the switch off;
  * a pause that is too short: the prompt ends what has begun; an answer that was: what the page thread was still to bring goes back, too;
  * what a pause is: nobody writes, nobody waits, no batch is out, no prompt is half read -- what cannot be read is none."""
from __future__ import annotations

import os
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_k48_lend_height_1222 as LH  # noqa: E402
from flliper.srt import formhp_lend_rows as LR  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as SH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

FULL, ROUND = LH.FULL, LH.ROUND
left = lambda need: int((2.0 * FULL - need) / 2.0)                          # noqa: E731 -- the levels a pass of ``need`` MiB leaves


class _World(LH._World):
    def pause(self, seconds, step=0.0015, commit=True):
        """Nobody is there: the scheduler's idle ticks."""
        end = self.now + seconds
        while self.now < end - 1e-9:
            self.now += step
            self.run_mib = 0.0
            before = self.z.lent_levels()
            LR.tick(self, prefill_waits=False, pause=True)
            if commit:
                self.commit()
            if self.z.lent_levels() != before:
                self.log.append((self.now, "pause", self.z.lent_levels()))

    def turn(self, need, pause=1.4, answer=3.0, chunks=1):
        """A prompt and its answer, then a pause. -> levels that went back while the prompt waited."""
        t, lv = self.now, self.z.lent_levels()
        for i in range(chunks):
            self.extend(need, rest=i < chunks - 1)
        gone = lv - min([k for x, what, k in self.log if what == "back" and x >= t] + [lv])
        self.decode(answer)
        assert self.z.lent_levels() == FULL                                 # the answer has every level
        self.pause(pause)
        return gone


@pytest.fixture
def world(monkeypatch, tmp_path):
    for k in (LR.REGROW_DECODE_ENV, LR.HEIGHT_WINDOW_ENV, LR.PAUSE_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(LR.HEIGHT_STAND_ENV, "0")
    LR.reset_for_tests()
    monkeypatch.setenv(LR.HOLD_ENV, str(tmp_path / "no.hold"))
    w = _World(monkeypatch)
    w.decode(1.0)
    assert w.z.lent_levels() == FULL
    yield w
    LR.reset_for_tests()


def test_the_next_prompt_waits_for_nothing(world):
    assert world.turn(10.0) == FULL - left(10.0)                            # the first one waits, as before
    assert world.z.lent_levels() == left(10.0)                              # the pause behind its answer
    for _ in range(5):
        assert world.turn(10.0) == 0
    assert world.turn(20.0) == left(10.0) - left(20.0)                      # one that needs more waits for the difference
    assert world.turn(20.0) == 0 and world.z.pause_levels() == left(20.0)


def test_the_most_of_the_last_three_counts_and_a_long_prompt_is_one(world):
    world.turn(LH.LARGE, chunks=6)
    assert list(world.z.left) == [left(LH.LARGE)] and world.z.lent_levels() == left(LH.LARGE)
    world.turn(10.0), world.turn(6.0)
    assert world.z.lent_levels() == left(LH.LARGE)                          # it is one of the last three yet
    world.turn(8.0)
    assert list(world.z.left) == [left(10.0), left(6.0), left(8.0)] and world.z.lent_levels() == left(10.0)


def test_the_widest_pass_of_a_long_prompt_counts(world):
    world.extend(LH.LARGE, rest=True), world.extend(10.0)                   # the rest of it is short
    world.decode(3.0), world.pause(1.0)
    assert list(world.z.left) == [left(LH.LARGE)] and world.z.lent_levels() == left(LH.LARGE)


def test_nothing_goes_back_before_a_prompt_was_seen(world):
    world.pause(2.0)
    assert world.z.pause_levels() is None and world.z.lent_levels() == FULL and not world.backs()


def test_a_prompt_that_took_nothing_asks_for_nothing(world):
    assert world.turn(0.0) == 0
    assert world.z.lent_levels() == FULL and world.z.pause_levels() == FULL


def test_the_switch(world, monkeypatch):
    monkeypatch.setenv(LR.PAUSE_ENV, "0")
    for _ in range(3):
        assert world.turn(10.0) == FULL - left(10.0) and world.z.lent_levels() == FULL
    monkeypatch.setenv(LR.PAUSE_ENV, "1")                                   # read at every tick: what was learnt meanwhile counts
    world.pause(0.1)
    assert world.z.lent_levels() == left(10.0)


def test_an_answer_of_somebody_else_keeps_its_levels(world):
    world.extend(10.0)
    world.decode(30.0)
    assert world.z.lent_levels() == FULL and world.z.pause_levels() == left(10.0)


def test_a_lend_that_stands_lower_grows_no_higher_than_the_next_prompt_leaves(world):
    world.turn(20.0)
    world.extend(LH.LARGE)                                                  # an answer that ends at once
    assert world.z.lent_levels() == left(LH.LARGE)
    world.z.left.clear(), world.z.left.append(left(20.0))
    world.pause(3.0)
    assert world.z.lent_levels() == left(20.0)


def test_a_pause_lends_no_more_than_the_card_has(world, monkeypatch):
    world.turn(10.0)
    monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: -20.0)            # somebody holds 20 MiB of the room meanwhile
    world.pause(0.5)
    assert world.z.lent_levels() == left(20.0) < world.z.pause_levels() == left(10.0)


def test_the_prompt_ends_what_a_short_pause_began(world):
    world.turn(10.0, pause=0.0)
    world.pause(0.0015, commit=False)
    assert world.z.back_job is not None and world.z.lent_levels() == FULL   # the switch is on its way
    world.extend(10.0)
    assert world.z.lent_levels() == left(10.0) and world.z.back_job is None
    world.decode(3.0)
    assert world.z.lent_levels() == FULL


class _Pages(LH._Arena):
    """.. with a page thread: it backs a level whenever it is looked at (``every`` = at every so many looks), and goes on until its order is done."""

    def __init__(self, every=1, **kw):
        super().__init__(**kw)
        self.backed_to, self._job, self.every, self.looks, self.trims = self.rows_on, None, every, 0, []

    def work(self):
        job = self._job
        if job is None or job["done"].is_set():
            return
        self.looks += 1
        if self.looks % self.every == 0:
            self.backed_to += 1
        if self.backed_to >= job["target"]:
            job["done"].set()

    def prepare(self, k):
        if k > self.backed_to and (self._job is None or self._job["done"].is_set() or self._job["target"] < k):
            self._job = {"target": int(k), "cancel": False, "done": threading.Event(), "levels": 0, "ms": 0.0}
        return "running"

    def _stop(self):
        if self._job is not None:
            self._job["cancel"] = True
            self._job["done"].set()

    def trim(self, k):
        k = max(self.rows_on, int(k))
        if self.backed_to <= k and (self._job is None or self._job["done"].is_set() or self._job["target"] <= k):
            return 0
        self._stop()
        n, self.backed_to = max(0, self.backed_to - k), min(self.backed_to, k)
        self.trims.append(n)
        return n

    def set_rows(self, k):
        self.rows_on = int(k)
        self.backed_to = max(self.backed_to, self.rows_on) if k >= self.backed_to else (self._stop(), int(k))[1]
        return 0


@pytest.mark.parametrize("rounds, backed", [(1, 0), (1, 3), (6, 1)], ids=["nothing backed yet", "three levels backed, none switched on", "five of them switched on"])
def test_what_the_page_thread_was_still_to_bring_does_not_lie_there_through_the_pause(world, monkeypatch, rounds, backed):
    z, booked = world.z, []
    world.turn(20.0)                                                        # it leaves 28 of 38 levels
    a = z.arena = _Pages(boot=z.k_boot, h=z.k_max - z.k_boot)
    a.rows_on = a.backed_to = z.k_boot + left(20.0)
    book = z._book
    monkeypatch.setattr(z, "_book", lambda: (book(), booked.append(z.booked_levels)))
    for _ in range(rounds):                                                 # an answer of a few rounds: the page thread is at it
        world.decode(ROUND)
        for _ in range(backed):
            a.work()
    on = left(20.0) + max(0, rounds - 1)
    assert z.lent_levels() == on < z.claimed_levels() == FULL and a.backed_to == z.k_boot + left(20.0) + rounds * backed
    LR.tick(world, prefill_waits=False)                                     # (beside an answer it stays)
    assert z.claimed_levels() == FULL and not a._job["done"].is_set()
    world.pause(0.0015)
    if on == left(20.0) and not backed:
        assert z.claimed_levels() == left(20.0) == booked[-1] and a.trims == [0]       # .. at the first look
    world.pause(0.2)
    assert z.lent_levels() == z.claimed_levels() == left(20.0) and z.booked_levels == left(20.0) and a._job["done"].is_set()
    n = len(a.trims)
    for _ in range(50):
        world.pause(0.01), a.work()
    assert z.claimed_levels() == left(20.0) and len(a.trims) == n           # .. and nobody brings it again
    world.extend(20.0)
    for _ in range(100):
        world.decode(ROUND), a.work()
    assert z.lent_levels() == FULL                                          # the answer has every level


def test_only_what_is_above_the_line_goes_back_and_only_in_a_pause(world, monkeypatch):
    z = world.z
    world.turn(20.0)
    a = z.arena = _Pages(boot=z.k_boot, h=z.k_max - z.k_boot)
    a.rows_on, a.backed_to = z.k_boot + 20, z.k_boot + 33                   # 20 levels are on, 33 on the card, the page thread is at the 34th; the line is at 28
    a.prepare(z.k_boot + FULL)
    with monkeypatch.context() as mp:
        mp.setattr(LR, "_kv_index_idle_mib", lambda: -20.0)                 # beside an answer, whatever the memory asks back: as before
        mp.setattr(z, "grow", lambda *_a: 0)
        LR.tick(world, prefill_waits=False)
        assert a.trims == [] and z.claimed_levels() == FULL
    LR.tick(world, prefill_waits=False, pause=True)
    assert a.trims == [5] and z.lent_levels() == left(20.0)                 # what lies below it is switched on, not brought once more


def test_a_give_back_in_a_pause_stands_in_the_exchanges_line(world, monkeypatch):
    world.turn(10.0, pause=0.0)
    asked = []
    monkeypatch.setattr(LR, "line_up", lambda drv, who, on=True: asked.append(on))
    monkeypatch.setattr(LR, "_back_step", lambda *a: "busy")
    LR.tick(world, prefill_waits=False, pause=True)
    assert asked == [True] and world.z.want[1] == left(10.0)
    LR.tick(world, prefill_waits=False)                                     # somebody writes again: nobody waits for it
    assert asked == [True, False] and world.z.want is None
    monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: -20.0)            # .. and what the memory asks back beside an answer has no hurry, as before
    LR.tick(world, prefill_waits=False)
    assert asked == [True, False] and world.z.want is None


def test_the_line_says_why(world, caplog):
    world.turn(10.0, pause=0.0)
    with caplog.at_level("INFO", logger=LR.logger.name):
        world.pause(0.1)
    assert any("GIVE-BACK" in r.getMessage() and f"nobody writes; the last 1 prompt(s) left {left(10.0)}" in r.getMessage() for r in caplog.records)


# -- the pause -----------------------------------------------------------------------------------------------------------------------------------------------
def _batch(n):
    return types.SimpleNamespace(is_empty=lambda: n == 0, reqs=[None] * n)


def _sched(**kw):
    return types.SimpleNamespace(**{**dict(running_batch=_batch(0), last_batch=None, cur_batch=None, chunked_req=None, waiting_queue=[]), **kw})


def test_what_a_pause_is():
    assert SH._pause(_sched()) and SH._pause(_sched(last_batch=_batch(0))) and SH._pause(_sched(running_batch=None))
    for kw in (dict(running_batch=_batch(1)), dict(last_batch=_batch(1)), dict(cur_batch=_batch(2)), dict(chunked_req=object()), dict(waiting_queue=[object()])):
        assert not SH._pause(_sched(**kw)), kw
    assert not SH._pause(_sched(running_batch=types.SimpleNamespace())) and SH._pause(types.SimpleNamespace())


def test_the_scheduler_says_so(monkeypatch):
    asked = []
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_lend_rows", types.SimpleNamespace(installed=lambda: object(), tick=lambda drv, **kw: asked.append(kw)))
    monkeypatch.setattr(SH, "_armed_exchange_driver", lambda: object())
    monkeypatch.setattr(SH, "_lend_pass_ask", lambda s: (100.0, 500))
    monkeypatch.setattr(SH, "match_again_on", lambda: False)
    SH._lend_tick(False, _sched()), SH._lend_tick(False, _sched(running_batch=_batch(1))), SH._lend_tick(True, _sched(waiting_queue=[object()])), SH._lend_tick(False, None)
    assert [k["pause"] for k in asked] == [True, False, False, False]
