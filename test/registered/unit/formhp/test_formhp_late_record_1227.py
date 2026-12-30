# SPDX-License-Identifier: Apache-2.0
"""FORMHP-LATE-RECORD (formhp_swap_cascade.CascadeSwapDriver.late_switch): the switch of a round's late look is sent in that round and holds from the next one -- a switch a round instead of one every
other round. The executor, its tables and the driver's own order of a tick are the real ones (the rig of test_formhp_bufswap_integration_1120); the partners are played (:class:`Cards`): each round
that goes out is computed by the 5090 with the tables as they stand and by the partners with the records whose round has come. Both must be the same tables, in every round."""
from __future__ import annotations

import os
import random
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from test_deepseek_v41_ahead_1227 import Judge, Served, played, text_of, toy  # noqa: E402,F401
from test_deepseek_v41_step_1227 import first_of_equals, torch_forms  # noqa: E402,F401
from test_formhp_bufswap_after_launch_1220 import _rig  # noqa: E402

from flliper.srt import formhp_graph_window as W  # noqa: E402


class Cards:
    """The control channel and the partners behind it. A partner takes a record over before the round it names and answers ``lag()`` rounds later (0: as it does so)."""

    lazy_seats = (1,)                                      # (a V100 among them: a record names its round)

    def __init__(self, rig, lag=lambda: 0):
        self.rig, self.t, self.lag, self.out, self.records, self.answered = rig, rig.w.mirror, lag, 0, [], 0
        self.mine = [np.array(x) for x in (self.t.tier_of, self.t.slot_of, self.t.cpu_row)]

    def preflight(self, n):
        return None if self.out >= self.answered else "the record before is not answered"

    def send(self, cells, fp, kind=None, job=None, stamp=None):
        assert self.preflight(1) is None, "two records at a time"
        assert stamp == self.out + 1, f"a record for round {stamp}, round {self.out} is out"
        self.records.append((stamp, np.array(cells)))
        self.rig.records.append((len(cells), kind, job))
        self.answered = stamp + self.lag()

    def launch(self):
        self.out += 1
        for stamp, cells in self.records:
            if stamp == self.out:
                for l, e, *to in cells.tolist():
                    for table, x in zip(self.mine, to):
                        table[l, e] = x
        for mine, host in zip(self.mine, (self.t.tier_of, self.t.slot_of, self.t.cpu_row)):
            assert np.array_equal(mine, np.asarray(host)), f"round {self.out}: the partners compute with another table than the 5090"


def _driver(monkeypatch, lag=lambda: 0):
    """The rig with the driver's own order: a tick gives the executor its turn, then the open job its commit entry."""
    BI, rig = _rig(monkeypatch)
    d, SC = rig.d, BI.SC
    cards = d.control = Cards(rig, lag)
    d.host = types.SimpleNamespace(next_layer=0, round_no=1, replay_done_event=None)
    d.settings.seed_round_s, d.records_sent, d._replay_tick, d.job, d.state = 0.05, 0, False, None, d.IDLE
    d.skips["publish_busy"] = 0
    d._launch = lambda job: (setattr(d, "job", job), setattr(d, "state", d.STAGING_UP))
    d._bg_finished = lambda: True

    def commit():
        if SC.CascadeSwapDriver._flip_preflight(d, len(d.job.moves), d.job):
            rig.commit()
            d.records_sent += 1

    d._commit = commit
    monkeypatch.setattr(SC, "_INSTALLED", d)
    return BI, rig, cards


def _behind_the_launch(BI, rig, cards, r):
    """What the scheduler's thread does behind the launch of a round: the tick, the scan; the copies land beside the round."""
    d = rig.d
    d.host.round_no = cards.out + 1
    T = np.asarray(rig.w.mirror.tier_of)
    rig.heat *= 0.5                                        # a topic that never settles: in every layer another expert of a slower card is wanted now
    for l in range(rig.L):
        below = [e for e in range(rig.E) if int(T[l, e]) in (1, 2)]
        rig.heat[l, below[r % len(below)]] += 100.0
    d._replay_tick = W.LATE["tick"] = True
    try:
        rig.kv_tick()
        BI.SC.CascadeSwapDriver._advance(d)
    finally:
        d._replay_tick = W.LATE["tick"] = False
    rig.check()
    BI.SC.CascadeSwapDriver.after_launch(d)
    for _ in range(6):
        rig.pump()
    W.LATE["t"] = time.monotonic()


def _rounds(monkeypatch, on, n=30, lag=lambda: 0):
    monkeypatch.setenv("FLLIPER_FORMHP_LATE_RECORD", on)
    BI, rig, cards = _driver(monkeypatch, lag)
    try:
        f0 = rig.flips
        for r in range(n):
            cards.launch()
            _behind_the_launch(BI, rig, cards, r)
            W.late_switch()
        assert not rig.violations, rig.violations[:3]
        return rig.flips - f0, cards
    finally:
        BI.ke.install(None)


def test_a_switch_a_round_instead_of_one_every_other(monkeypatch):
    before, _ = _rounds(monkeypatch, "0")
    after, cards = _rounds(monkeypatch, "1")
    assert 10 <= before <= 16 and after >= 1.7 * before, (before, after)       # (30 rounds)
    assert len(cards.records) == after


@pytest.mark.parametrize("on", ["0", "1"])
def test_a_partner_that_answers_late_holds_the_next_switch_and_nothing_else(monkeypatch, on):
    g = random.Random(3)
    slow, cards = _rounds(monkeypatch, on, n=60, lag=lambda: g.choice((0, 1, 2, 3)))
    quick, _ = _rounds(monkeypatch, on, n=60)
    assert 5 <= slow < quick


class Swapped(Served):
    """The played model of the rounds ahead, its rounds launched into the exchange."""

    def __init__(self, toy, monkeypatch, lag, **k):  # noqa: F811
        super().__init__(toy, **k)
        self.BI, self.rig, self.partners = _driver(monkeypatch, lag)
        self.looks = 0

    def launch(self, rung, launched, posted, begun):
        self.partners.launch()
        n = super().launch(rung, launched, posted, begun)
        _behind_the_launch(self.BI, self.rig, self.partners, self.launched)
        return n

    def late(self, left):
        self.looks += 1
        W.late_switch(60.0)                                # (the model on the CPU takes its time)


@played
@pytest.mark.parametrize("late", [False, True])
def test_with_the_rounds_ahead_a_record_never_meets_a_round_that_is_out(toy, monkeypatch, late):  # noqa: F811
    """The next round goes out before the scheduler has the tokens of the last one. The switch of a round is sent while it runs, the one it names is launched behind that: by the partners' own
    tables, in every round, also where a partner answers rounds later and the record has to wait for it."""
    g = random.Random(5)
    x = Swapped(toy, monkeypatch, (lambda: g.choice((0, 0, 1, 2))) if late else (lambda: 0), seed=4, right=0.9, filed=True)
    try:
        ids, f0 = text_of(24, 4), x.rig.flips
        x.answer(ids, 90)
        st, token = x.prompt(ids)
        x.ahead.begin(st, x)
        judge = Judge(x, ids + [token])
        for i in range(89):
            token = x.ahead.token(24 + i, token)
            judge.says(token)
            x.card.idle()
        x.ahead.land()
        rounds, flips = x.launched, x.rig.flips - f0
        n = dict((x.rig.d.__dict__.get("_late_sec") or {"n": {}})["n"])
        assert x.looks + x.ahead.unseen == rounds and rounds > 25 and not x.rig.violations             # (a round that is over when the scheduler comes to it is not looked at)
        assert len(x.partners.records) == flips and (0.35 * x.looks < flips if late else flips > 0.8 * x.looks), (rounds, x.looks, flips, n)
        assert (x.rig.d.skips["publish_busy"] > x.looks // 8) == late, (x.rig.d.skips["publish_busy"], x.looks)
    finally:
        x.BI.ke.install(None)


@played
def test_mutant_a_record_that_names_the_round_that_runs(toy, monkeypatch):  # noqa: F811
    x = Swapped(toy, monkeypatch, lambda: 0, seed=4, right=0.9)
    real = x.late
    x.late = lambda left: (setattr(x.rig.d.host, "round_no", x.partners.out), real(left))
    said = []
    monkeypatch.setattr(x.BI.SC.CascadeSwapDriver, "_disable", lambda self, exc: said.append(str(exc)))
    try:
        ids = text_of(24, 4)
        x.answer(ids, 40)
        st, token = x.prompt(ids)
        x.ahead.begin(st, x)
        try:
            for i in range(20):
                token = x.ahead.token(24 + i, token)
        except AssertionError:
            pass                                           # (the tables differ from the next round on)
        assert said and "a record for round" in said[0]
    finally:
        x.BI.ke.install(None)


def test_a_round_that_is_nearly_over_is_left_alone(monkeypatch):
    """... that ends before the commit would be through, by what the last ones took, or that is over: the switch stays open, the tick behind the next launch sends it, as before."""
    monkeypatch.setenv("FLLIPER_FORMHP_LATE_RECORD", "1")
    BI, rig, cards = _driver(monkeypatch)
    d = rig.d
    try:
        for how, took, left in (("ends", 0.005, 0.006), ("ends", 0.030, 0.031), ("over", 0.005, None), ("over", 0.005, 1.0)):
            for r in range(12):
                cards.launch()
                _behind_the_launch(BI, rig, cards, r)
                n = len(cards.records)
                d._late_took = took
                if how == "over":
                    d.host.replay_done_event = types.SimpleNamespace(query=lambda: True)
                opened = W.late_switch(left)
                assert len(cards.records) == n and (d.job is not None) == bool(opened)
                if opened:
                    cards.launch()
                    _behind_the_launch(BI, rig, cards, r)
                    assert len(cards.records) == n + 1 and cards.records[-1][0] == cards.out + 1
                    break
            else:
                raise AssertionError(how)
            d.host.replay_done_event = None
        assert d._replay_tick is False
        cards.launch()                                     # ... and with a millisecond more than the last commits took it goes out, and says how long it took
        _behind_the_launch(BI, rig, cards, 5)
        n, d._late_took = len(cards.records), 0.030
        assert W.late_switch(0.5) and len(cards.records) == n + 1 and abs(d._late_took - 0.027) < 1e-6
    finally:
        BI.ke.install(None)


def test_one_long_commit_does_not_end_the_records_for_good(monkeypatch):
    """Start 40, 27.12.: a commit of 100.7 ms, then rounds of 60 ms with half of them left. The longest one was only forgotten by a record that went out, so none ever did."""
    monkeypatch.setenv("FLLIPER_FORMHP_LATE_RECORD", "1")
    BI, rig, cards = _driver(monkeypatch)
    d = rig.d
    try:
        d._late_took, held, sent = 0.1007, 0, 0
        for r in range(80):
            cards.launch()
            _behind_the_launch(BI, rig, cards, r)
            n = len(cards.records)
            opened = W.late_switch(0.030)
            if opened and len(cards.records) == n + 1:
                sent += 1
                break
            held += bool(opened)
        assert sent == 1 and 3 <= held <= 20, (sent, held, d._late_took)          # 100.7 ms are 28 after a dozen looks
        assert d._late_took < 0.030
        for r in range(6):                                                       # .. and what a short round does not wait for, it does not forget either
            d._late_took = 0.0015
            cards.launch()
            _behind_the_launch(BI, rig, cards, r)
            W.late_switch(0.003)
            assert d._late_took == 0.0015
    finally:
        BI.ke.install(None)


def test_a_round_much_longer_than_the_tuner_s_still_sends_its_record(monkeypatch):
    """Start 38: the look came 27 ms behind the tick, rounds took 58 ms, the tuner's figure was 30: every record was called too late."""
    monkeypatch.setenv("FLLIPER_FORMHP_LATE_RECORD", "1")
    BI, rig, cards = _driver(monkeypatch)
    try:
        rig.d.settings.seed_round_s, sent = 0.030, 0
        for r in range(20):
            cards.launch()
            _behind_the_launch(BI, rig, cards, r)
            W.LATE["t"] -= 0.027
            W.late_switch(0.025)
            sent += len(cards.records) and cards.records[-1][0] == cards.out + 1
        assert sent >= 16, sent
    finally:
        BI.ke.install(None)


def test_the_line_says_how_many_rounds_switched_and_how_many_the_old_way(monkeypatch, caplog):
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    now = [100.0]
    monkeypatch.setattr(SC.time, "monotonic", lambda: now[0])
    d = types.SimpleNamespace()
    with caplog.at_level("INFO"):
        for i in range(24):
            SC.CascadeSwapDriver._late_note(d, ("sent", "sent, the round was over by then", "still out", "too late", "nothing ready", "refused")[i % 6])
            now[0] += 0.05
        now[0] += 30.0
        SC.CascadeSwapDriver._late_note(d, "sent")
    lines = [r.message for r in caplog.records if "LATE-RECORD SECOND" in r.message]
    assert len(lines) == 1 and ("rounds=21.0/s switches=14.3/s: 8 records in their own round (4 while it ended), 7 behind the next launch (too late 4, refused 3) | rounds without a switch: "
                                "3 nothing ready, 4 one still out | a record is out after 2.0 ms, its books take 0.0 more") in lines[0], lines
