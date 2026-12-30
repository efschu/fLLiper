# SPDX-License-Identifier: Apache-2.0
"""FLLIPER_FORMHP_XCHG_ROUND_REST: the exchange of experts beside a round ends as much earlier than the round as the host needs for what it does behind it (BufSwapHost._over_soon), by the layers the card counts itself.

The world is test_formhp_ram_rule_1225's: the real driver, executor and lanes. The clock is the exchange's own: a group that sets out takes this thread a millisecond."""

import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
import test_formhp_ram_rule_1225 as W
from test_formhp_ram_rule_1225 import _clean  # noqa: F401
from test_formhp_round_end_1229 import E, L

from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_door as D

ENV = "FLLIPER_FORMHP_XCHG_ROUND_REST"
LEAST = BX.BufSwapHost.LEAST_RAM
MS = 1e-3


class Clock:
    """``time`` for the exchange: ``at`` is now, ``cpu`` what this thread has computed; both stand still unless somebody moves them on."""

    at = cpu = 0.0

    def perf_counter(self):
        return self.at

    def thread_time(self):
        return self.cpu

    def __getattr__(self, name):
        return getattr(time, name)


class Card:
    """The 7th round: a layer every ``pace`` ms, it has begun ``there`` of them when the scan begins. ``req``: the word in which the card counts them, all rounds in one (formhp_door); ``gone``: ms after which the door is
    given up."""

    def __init__(self, clock, pace, there=0, gone=1e9):
        self.clock, self.pace, self.there, self.gone, self.t0 = clock, pace * MS, there, gone * MS, clock.at

    def begun(self):
        return self.there + int((self.clock.at - self.t0) / self.pace + 1e-6)

    def req(self):
        return D.RELEASE_WORD if self.clock.at - self.t0 >= self.gone else 7 * L + min(L, self.begun())

    def query(self):
        return self.begun() >= L


def _scan(mp, behind, pace=3.0, tier=lambda card: NS(door=card, layers_per_round=L), **card):
    """The first scan of an answer on sixteen experts of every layer who all lie in RAM: some fifty would come up. ``behind``: ms the host was busy behind the last scans. -> how many set out"""
    w = W.World(mp, [[2, 5, 5, 4, 4]] * L, E, np.tile(np.arange(E, 0, -1, dtype=np.float64), (L, 1)))
    bx, clock, rng, launch = w.bx, Clock(), np.random.default_rng(3), w.bx._launch
    mp.setattr(BX, "time", clock)

    def launched(*a, **kw):
        gid = bx.next_gid
        try:
            return launch(*a, **kw)
        finally:
            clock.at += (bx.next_gid - gid) * MS

    bx._launch = launched
    bx._behind_s = [x * MS for x in behind]
    R = np.zeros((L, E))
    for l in range(L):
        R[l, rng.choice(np.arange(E - 16, E), 8, replace=False)] = 1.0
    c = Card(clock, pace, **card)
    w.d.host = NS(replay_done_event=c, next_layer=0, cpu_tier=tier(c))
    gid = bx.next_gid
    w.round(R)
    return bx.next_gid - gid


A_LAYER = 2 * len(W.CARDS)                          # (the RAM's part of a scan asks in front of every layer)


def test_the_scan_ends_as_much_earlier_as_the_host_needs_behind_it(monkeypatch):
    """A round of 36 ms. With 9 ms to do the host stops when the card has three layers left; the longest of the last times counts. (And one ms more: the record of its switch has to be out a moment before
    the card is through.)"""
    with_the_round = _scan(monkeypatch, [])
    assert 36 <= with_the_round < 36 + A_LAYER and BX.STATS["round_end_cuts"] >= 1 and not BX.STATS.get("round_end_soon")
    before = BX.STATS["round_end_cuts"]
    earlier = _scan(monkeypatch, [2.0, 9.0, 4.0])
    assert 26 <= earlier < 26 + A_LAYER and earlier < with_the_round - 4, (earlier, with_the_round)
    assert BX.STATS["round_end_soon"] == BX.STATS["round_end_cuts"] - before == 1 and BX.STATS["round_rest_ms"] == 10.0
    monkeypatch.setenv("FLLIPER_FORMHP_LATE_RECORD", "0")
    assert _scan(monkeypatch, [2.0, 9.0, 4.0]) >= 27 and BX.STATS["round_rest_ms"] == 9.0      # (no record goes out beside a round)


def test_switched_off_it_ends_with_the_round(monkeypatch):
    monkeypatch.setenv(ENV, "0")
    assert 36 <= _scan(monkeypatch, [9.0]) < 36 + A_LAYER and not BX.STATS.get("round_end_soon")


def test_the_layers_are_those_of_the_round_that_runs(monkeypatch):
    """The card is in its fifth layer when the scan begins (what lies in front of a scan is seldom the same): three layers are left after 15 ms, not after 27."""
    n = _scan(monkeypatch, [9.0], there=4)
    assert 15 <= n < 15 + A_LAYER, n


def test_a_scan_has_half_of_the_round_in_any_case(monkeypatch):
    """The thread was busy for a second behind one scan: that is no reason to give the exchange up for three rounds."""
    n = _scan(monkeypatch, [2.0, 1000.0, 2.0])
    assert 18 <= n < 18 + A_LAYER, n


@pytest.mark.parametrize("tier", [lambda card: None, lambda card: NS(max_rows=8)])
def test_where_nobody_counts_layers_it_ends_with_the_round(monkeypatch, tier):
    assert 36 <= _scan(monkeypatch, [9.0], tier=tier) < 36 + A_LAYER and not BX.STATS.get("round_end_soon")


@pytest.mark.parametrize("gone", [0.0, 10.0])
def test_the_word_of_a_door_that_was_given_up_says_nothing(monkeypatch, gone):
    """Whoever gives a round up writes the largest number there is into the word (RELEASE_WORD), in front of the scan or in the middle of it."""
    assert 36 <= _scan(monkeypatch, [9.0], gone=gone) < 36 + A_LAYER and not BX.STATS.get("round_end_soon")


def test_the_host_knows_how_long_it_was_busy_behind_the_last_scans(monkeypatch):
    """From the scan's end until it has nothing to do but wait (:meth:`waits`): what it computed, not what it waited for; three rounds; nothing of a round whose scan sent nobody out."""
    w = W.World(monkeypatch, [[2, 5, 5, 4, 4]] * L, E, np.tile(np.arange(E, 0, -1, dtype=np.float64), (L, 1)))
    bx, clock = w.bx, Clock()
    monkeypatch.setattr(BX, "time", clock)
    w.d.host = NS(replay_done_event=None, next_layer=0)

    def round_(sent, busy, waited=0.0):
        bx._scan_due, bx.exchange_now = True, lambda: sent
        type(bx).after_launch(bx)
        clock.cpu, clock.at = clock.cpu + busy * MS, clock.at + (busy + waited) * MS
        bx.waits()
        return [round(1e3 * r, 6) for r in bx.__dict__.get("_behind_s", ())]

    assert round_(0, 5.0) == [] and round_(3, 5.0, waited=40.0) == [5.0]
    assert round_(3, 6.0) == [5.0, 6.0] and round_(0, 9.0) == [5.0, 6.0]
    bx.waits()                                      # (asked twice in a round: once is enough)
    assert round_(1, 7.0) == [5.0, 6.0, 7.0] and round_(1, 8.0) == [6.0, 7.0, 8.0]


@pytest.mark.parametrize("breaks", [False, True])
def test_the_look_late_in_a_round_is_the_last_of_it(monkeypatch, breaks):
    """The driver says so behind its look (CascadeSwapDriver.late_switch), whatever became of that."""
    from test_formhp_late_record_1227 import _behind_the_launch, _driver

    BI, rig, cards = _driver(monkeypatch)
    try:
        for r in range(1 if breaks else 4):                # (what is never switched keeps its rows: the next scan sends nobody)
            cards.launch()
            _behind_the_launch(BI, rig, cards, r)
            assert rig.bx._scan_over is not None and len(rig.bx.__dict__.get("_behind_s", ())) == min(r, 3)
            if breaks:
                monkeypatch.setattr(type(rig.bx), "late_switch", lambda self, *a: 1 / 0)
            BI.SC.CascadeSwapDriver.late_switch(rig.d, time.monotonic(), None)
            assert rig.bx._scan_over is None and min(rig.bx._behind_s) > 0.0
        assert getattr(rig.d, "bufswap_errors", 0) == int(breaks)
    finally:
        BI.ke.install(None)
