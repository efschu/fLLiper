# SPDX-License-Identifier: Apache-2.0
"""A switch of experts that is announced for a round of the RUN, and a pause of that RUN in front of it (formhp-nohalt-1120, ``RunDriver.post_flush``, ``formhp_round_run.at_rest``).

MEASURED (FORMHP-ROUND-TALLY): decode rounds in which some 20 of 3 800 lookups were computed by no card. Each was the last one in front of a pause, and each time a switch was announced for
a later round. A pause that is reached says the rounds in front of it are LAUNCHED; two of them still ran. The switch went out there: the other cards' record was made due at once, so they took it over for the round they
began next, while the 5090's own edit lay behind the rounds it had launched. The experts that moved to the 5090 were nobody's in between.

Here the REAL driver and the C++ round engine launch the rounds, on a card that begins a round when the test lets it: the pause is reached with two, one or no round still to come. The swap is the one of
test_formhp_nohalt_1120 (its driver, its executor); the other cards take a record over in front of the round they begin (``stamp_due``), as ``PeerControl`` does. CPU only."""
from __future__ import annotations

import importlib.util
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from flliper.srt import formhp_handback_nopause as NP  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


NB = _sibling("test_formhp_nohalt_1120")
S1 = _sibling("test_formhp_cxxrun_s1_1105")
PB, FIRST = NB.PB, 5
LONG = 20.0


class Card(S1.World):
    """The real ``RunDriver`` on the real engine; a round begins when the test lets it (``upto``: every round below it may)."""

    def __init__(self, L, begins):
        self.begins, self.upto, self.cv = begins, FIRST, threading.Condition()
        super().__init__(L)

    def _round(self):
        r = len(self.stamps)
        with self.cv:
            if not self.cv.wait_for(lambda: r < self.upto, LONG):
                raise AssertionError(f"round {r} was never let go")
        self.begins(r)
        super()._round()

    def let(self, n=1):
        with self.cv:
            self.upto += n
            self.cv.notify_all()


class Flight(NB.NH):
    """test_formhp_nohalt_1120's swap in a RUN of the real engine. The round that begins on the card is the moment the other cards begin it, too: they look at their inbox, then everybody sums with the table it has."""

    def __init__(self, monkeypatch):
        rr.reset_for_tests()
        L = NB.HB._lib()
        self.two_maps, self.flipped, self.errors = [], {}, []
        self.live = None
        self.card = Card(L, self._begins)
        S1._skip_python_rounds(self.card, FIRST)
        run = self.card.run
        run.sim = self.card.drv
        run.pauses_asked = 0
        monkeypatch.setattr(NB, "NDrv", lambda _L: run)
        super().__init__(monkeypatch)
        self.live = (self.w.live.tier_of, self.w.live.slot_of)
        run.install(0, self.card.body)
        assert run.start(0, FIRST, grant=1 << 40)

    def run_on(self):
        d = self.d
        d._run_hold_commit, d._run_commit_wanted = True, False
        d._run_drv, d._run_plan_base = self.drv, PB

    def _begins(self, r):
        """On the card's thread: round ``r`` begins on every card."""
        if self.live is None:
            return
        n = len(self.cards.applied)
        self.cards.boundary(r + PB)
        if len(self.cards.applied) > n:
            self.flipped["cards"] = r
        T, S = (x.numpy().copy() for x in self.live)
        if self.flipped.get("before") is not None and "5090" not in self.flipped and not np.array_equal(T, self.flipped["before"]):
            self.flipped["5090"] = r
        moved = np.argwhere((T != self.cards.T) | (S != self.cards.S))
        if len(moved):
            self.two_maps.append((r, len(moved)))

    # -- the scheduler's thread ------------------------------------------------------------------------------------------------------
    def until(self, what, why):
        t0 = time.monotonic()
        while not what():
            assert self.drv.step() is None, "the RUN ended"
            assert time.monotonic() - t0 < LONG, why
            time.sleep(0.0005)

    def one(self):
        """One round is let go, comes in and is consumed."""
        c = int(self.drv.consumed.value)
        self.card.let()
        self.until(lambda: int(self.drv.consumed.value) > c, f"round {c} did not come in")

    def rnd(self, tick=True):
        """.. and the engine is its two rounds ahead again before the swap's tick."""
        self.rig.pump()
        self.rig.kv_tick()
        self.one()
        if self.drv.paused_round() is None and not int(self.drv.pause.req):
            self.until(lambda: int(self.drv.engine.next_round()) >= int(self.drv.consumed.value) + 2, "the engine is not ahead")
        if tick:
            self.tick()
        assert not self.rig.violations, "; ".join(self.rig.violations)

    def paused(self, on_their_way):
        """An announced switch, then a pause that somebody else asks for, reached with so many rounds still to begin on the card. -> (the job, the round that waits)"""
        self.rig.heat[0, 7] = 20.0
        job = self.until_sent()
        self.flipped["before"] = self.live[0].numpy().copy()
        assert self.drv.request_pause() is not None
        time.sleep(0.05)
        if self.drv.paused_round() is None:                                  # the engine was inside a round already: it launches that one once the card lets it, and stops in front of the next
            self.one()
            self.until(lambda: self.drv.paused_round() is not None, "the pause was not reached")
        p = self.drv.paused_round()
        assert p - int(self.drv.consumed.value) == 2 and int(self.drv.engine.next_round()) == p, "the pause is reached with two rounds on their way"
        while int(self.drv.consumed.value) < p - on_their_way:
            self.one()
        assert p <= job.nohalt["w"] - 1 and int(self.drv.post.done) < job.nohalt["seq"], "the switch is still announced, for the round that waits or a later one"
        return job, p

    def serve(self, p):
        """formhp_round_run_sched.loop_step at a reached pause: nothing before the rounds in front of it are in; then the post, the tick, and the RUN goes on at once."""
        assert int(self.drv.consumed.value) >= p
        NP.at_boundary(self.drv, "pause")
        self.d._run_hold_commit = False
        self.tick()
        self.d._run_hold_commit = True
        self.drv.resume_pause(p)

    def close(self):
        self.card.let(1 << 20)
        self.card.close()
        rr.reset_for_tests()


@pytest.fixture
def flight(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    t = Flight(monkeypatch)
    yield t
    t.close()
    NP.SINK_FACTORY = None
    NP.reset_for_tests()


@pytest.mark.parametrize("on_their_way", [2, 1, 0])
def test_a_pause_in_front_of_an_announced_switch_is_one_round_for_all_cards(flight, on_their_way):
    t = flight
    job, p = t.paused(on_their_way)
    t.tick()                                                                 # the swap's own tick, beside the rounds that still run
    early = t.cards.restamps, int(t.drv.post.done) - job.nohalt["seq"] if job.nohalt else 0
    for _ in range(on_their_way):
        t.rnd()
    t.serve(p)                                                               # (nobody waits for an answer of the other cards)
    for _ in range(4):
        t.rnd()
    assert t.two_maps == [], f"(round, experts that sat elsewhere on another card): {t.two_maps}; the pause stood in front of round {p}"
    if on_their_way:
        assert early == (0, -1) and t.d.skips["nohalt_wait_rounds"] == 1, "it stayed where it was announced for until the last of them was in, and is counted once"
    assert t.flipped["cards"] == t.flipped["5090"] == p and t.cards.restamps == 1
    assert t.d.job is not job and int(job.id) in t.done and t.d.skips["nohalt_confirmed"] >= 1
    assert int(t.drv.post.holds) == 0 and t.drv.pauses == 1, "no round waited for the switch: the one pause is the one that was asked for"


def test_the_switch_that_no_pause_meets_holds_from_its_round(flight):
    t = flight
    t.rig.heat[0, 7] = 20.0
    job = t.until_sent()
    w = job.nohalt["w"]
    t.flipped["before"] = t.live[0].numpy().copy()
    while int(job.id) not in t.done:
        t.rnd()
    assert t.two_maps == [] and t.flipped["cards"] == t.flipped["5090"] == w - 1 and t.cards.restamps == 0 and t.drv.pauses == 0


@pytest.mark.parametrize("on_their_way", [2, 1])
def test_the_driver_itself_keeps_a_coupled_post_back(flight, on_their_way):
    """Whoever asks (``post_flush``): the driver knows its rounds, a caller may not."""
    t = flight
    job, p = t.paused(on_their_way)
    assert not rr.at_rest(t.drv) and t.drv.post_flush("somebody") is False
    assert t.cards.restamps == 0 and int(t.drv.post.done) < job.nohalt["seq"] and t.drv.post_flush_waits == 1
    for _ in range(on_their_way):
        t.rnd(tick=False)
    assert rr.at_rest(t.drv) and t.drv.post_flush("somebody") is True and t.cards.restamps == 1
    t.serve(p)
    for _ in range(3):
        t.rnd()
    assert t.two_maps == [] and t.flipped["cards"] == t.flipped["5090"] == p


def test_at_rest_means_the_rounds_are_in_not_that_they_are_launched():
    class Drv:
        def __init__(self, running, paused, consumed):
            self.running, self.p = running, paused
            self.consumed = type("C", (), {"value": consumed})()

        def paused_round(self):
            return self.p

    assert rr.at_rest(Drv(None, None, 0)) and rr.at_rest(Drv((0, 5), 9, 9))
    assert not rr.at_rest(Drv((0, 5), None, 9)) and not rr.at_rest(Drv((0, 5), 9, 8)) and not rr.at_rest(Drv((0, 5), 9, 7))
