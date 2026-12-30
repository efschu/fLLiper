# SPDX-License-Identifier: Apache-2.0
"""ds41-1229: the record of a round's switch is out as early as it can be, and in time (formhp_swap_cascade.late_switch, formhp_bufswap_exec.late_switch).

The world is test_formhp_ram_rule_1225's with the REAL commit on top of it: the driver's own job, table edit, digest, books and control channel; the partners are played. Each takes a record over before the round
it names, and in every round that goes out all of them and the 5090 have to compute by the same tables.

  * the record goes out as soon as the switch's job is open; everybody's books come behind it;
  * what counts against the round's end is the time until it is out, not the books'; how far the card is says when that end is, where it says so, not what the last rounds took;
  * a record that missed its round has its time in the next scan;
  * the count of rounds an expert is on his way;
  * what the driver no longer does twice, or for nobody: the look at its tables a moment after the executor's, an empty book of shadows, a step a number."""
from __future__ import annotations

import collections
import os
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import test_formhp_ram_rule_1225 as W
import torch
from test_formhp_ram_rule_1225 import C, CARDS, H, L_, _clean  # noqa: F401

from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_control as FC
from flliper.srt.layers.moe import formhp_shadow as SHD
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

D = SC.CascadeSwapDriver
TOPICS = (np.arange(24, 44), np.arange(4, 24), np.arange(14, 40))


class _Window:
    """The 5090's end of the exchange with four partners. What it puts to them is kept; their answers are written by :class:`Whole`."""

    is_host, exchange_mode, rank, _counter_base = True, "put", 0, 7

    def __init__(self):
        self.geometry = types.SimpleNamespace(required_host_window_bytes=0, required_peer_window_bytes=0, peers=(1, 2, 3, 4), window_bytes=1 << 18)
        self.window = torch.zeros(1 << 18, dtype=torch.uint8)

    def _read_u32(self, off):
        return int(self.window[off:off + 4].view(torch.uint32).item())

    def _put_payload(self, dst, payload, off):
        pass

    def _write_flag(self, dst, off, value):
        pass

    def _spin(self, ready, **kw):
        assert ready()


class Whole(W.World):
    """The world, its commit the driver's own. ``said``: what happened in which order."""

    def __init__(self, mp, KS=None, E=W.E_, heat=None):
        super().__init__(mp, W.KS if KS is None else KS, E, np.tile(np.arange(E, 0, -1, dtype=np.float64), (L_, 1)) if heat is None else heat)
        d, t = self.d, self.tables
        for n in ("_launch", "_note_record", "_commit_fence"):
            d.__dict__.pop(n)
        self.partners = [np.array(x) for x in (t.tier_of, t.slot_of, t.cpu_row)]
        d.live_map = ExpertTierMap(*(torch.from_numpy(x.copy()) for x in self.partners))
        c = d.control = FC.HostControl(_Window())
        c.attach_map(d.live_map)
        c.lazy_seats = frozenset((2, 3))                                    # (the V100s: a record names its round)
        c.late_expert_open, self.out, self.records, self.said = (lambda s, l, e: False), 0, [], []
        d.host = types.SimpleNamespace(next_layer=0, round_no=1, replay_done_event=None, cpu_tier=None)
        c.round_fn, send = (lambda: d.host.round_no), c.send

        def put(cells, fp, **kw):
            self.said.append("record")
            self.records.append((int(kw["stamp"]), np.array(cells), bytes(fp)))
            return send(cells, fp, **kw)

        c.send = put
        d._done, d._up_idle, d._bg_error, d._up_error = threading.Event(), (lambda: True), None, None
        d.totals, d.flip_totals, d.commit_ev_stats, d.skips = (collections.defaultdict(float) for _ in range(4))
        d.dir_totals, d.records_sent, d.jobs_done, d.chains_total, d._replay_tick = {}, 0, 0, 0, False
        d.settings.background, d.settings.adapt_swaps, d.settings.lfu, d.settings.seed_round_s = True, 96, False, 0.03
        d.mailbox.xfer, d.store.mover = {"direct": 0, "staged": 0, "chunks": 0}, types.SimpleNamespace(d2h_pinned=0, d2h_pageable=0, d2h_calls=0)
        self.ex.tuner.t_round = lambda: types.SimpleNamespace(value=0.03)
        self.bx._promo_budget.per_scan = lambda n: 16
        self.bx.cpu_first_budget_s = self.bx.take_budget_s = 0.0
        mp.setenv("FLLIPER_FORMHP_RAM_COPY_THREAD", "0")
        mp.setattr(BX, "XCHG_EXACT_EVERY", 1)                               # (three layers can all be full at once; a scan that finds no row anywhere is left out)
        self.now = 1000.0                                                   # a round lasts 50 ms, however long the machine takes for it
        mp.setattr(time, "monotonic", self._monotonic)

    def _monotonic(self):
        self.now += 1e-7                                                    # (just enough for whoever waits in a loop)
        return self.now

    def launch(self):
        """A round goes out: whoever has a record for it takes it over first, and answers."""
        d, ctl, t = self.d, self.d.control, self.tables
        self.now = round(self.now, 2) + 0.05
        self.out += 1
        d.host.round_no = self.out + 1
        for stamp, cells, fp in self.records:
            if stamp == self.out:
                for l, e, *to in cells.tolist():
                    for table, x in zip(self.partners, to):
                        table[l, e] = x
                for seat in range(ctl.layout.n_peers):
                    f, p = ctl.layout.ack_flag(seat), ctl.layout.ack_fp(seat)
                    ctl.ex.window[f:f + 4] = torch.tensor([ctl.want], dtype=torch.uint32).view(torch.uint8)
                    ctl.ex.window[p:p + 8] = torch.from_numpy(np.frombuffer(fp, np.uint8).copy())
        for mine, host, live in zip(self.partners, (t.tier_of, t.slot_of, t.cpu_row), (d.live_map.tier_of, d.live_map.slot_of, d.live_map.cpu_row)):
            assert np.array_equal(mine, np.asarray(host)) and np.array_equal(mine, live.numpy()), f"round {self.out}: the partners compute with another table than the 5090"
        ctl.verify(block=False)

    def beside(self, R):
        """Behind the launch: the tick, the round's lookups, the scan, the cards' lanes."""
        d = self.d
        d._replay_tick = True
        if d.job is not None:
            D._bufswap_inflight_tick(d)
        D._advance(d)
        d._replay_tick = False
        W.PM.feed(self.ex, np.asarray(R, np.float64), self.L, self.E, None)
        self.bx.after_launch()
        for p in self.peers:
            for _ in range(4):
                p.poll()

    def look(self, left=None):
        n, m = self.d.records_sent, BX.STATS.get("switched_moves", 0)
        D.late_switch(self.d, time.monotonic() - 1.0, left)                 # (the scan and the scheduler had their turn since the launch: the look waits for nobody)
        assert self.d.disabled is None, self.d.disabled
        if BX.STATS.get("switched_moves", 0) > m:                           # who is through is switched in one go, those whose copy in RAM was found ready by the same look among them
            assert not any(f.demote for f in self.bx.flights)
        return self.d.records_sent - n

    def live(self, rounds, seed=3, left=None, look=True):
        rng = np.random.default_rng(seed)
        for i in range(rounds):
            self.launch()
            self.beside(W._lookups(rng, TOPICS[i * len(TOPICS) // rounds]))
            if look:
                self.look(left)
            self.check()

    def until_a_look_switches(self, rng, before=lambda: None, left=None, most=60):
        for _ in range(most):
            self.launch()
            self.beside(W._lookups(rng, TOPICS[0]))
            before()
            n, m = BX.STATS.get("switched_moves", 0), self.look(left)
            if BX.STATS.get("switched_moves", 0) > n:
                return m
        raise AssertionError("nothing to switch")


@pytest.mark.parametrize("late", ["1", "0"])
def test_every_card_computes_by_the_same_table_in_every_round(monkeypatch, late):
    monkeypatch.setenv("FLLIPER_FORMHP_LATE_RECORD", late)
    w = Whole(monkeypatch)
    w.live(150)                                                             # (launch() and check() look at every table and every row behind every round)
    assert len(w.records) >= (90 if late == "1" else 45) and w.d.jobs_done == len(w.records) and not w.d.skips.get("books_errors"), (len(w.records), dict(w.d.skips))
    T = np.asarray(w.tables.tier_of)
    assert (T[:, 14:40] == C).mean() < 0.35                                 # the last topic is on the cards
    assert BX.STATS["ram_demotes_at_once"] > 10
    d, last = w.d, w.records[-1][1]
    homes = {(l, e): (t, r if t == C else s) for l, e, t, s, r in last.tolist()}
    assert {(l, e): (t, a) for l, e, t, a, _id in list(d._recent_moves)[-len(last):]} == homes and {m[4] for m in list(d._recent_moves)[-len(last):]} == {d.next_job - 1}
    n = sum(len(c) for _s, c, _f in w.records)
    assert sum(d.dir_totals.values()) == n == d.flip_totals["moves"]


def test_the_record_is_out_before_anybody_s_books(monkeypatch):
    w = Whole(monkeypatch)
    for k, n in ((w.bx, "_settle"), (w.bx, "_late_line"), (w.bx, "_bufrow_note")):
        monkeypatch.setattr(k, n, lambda *a, _n=n, **kw: w.said.append(_n))
    monkeypatch.setattr(D, "_commit_flip_after", lambda self, *a, _f=D._commit_flip_after: (w.said.append("books"), _f(self, *a))[1])
    assert w.until_a_look_switches(np.random.default_rng(3), before=lambda: w.said.clear()) == 1
    assert w.said[0] == "record" and sorted(w.said[1:]) == ["_bufrow_note", "_late_line", "_settle", "books"], w.said
    d = w.d
    assert d.job is None and d.state == d.IDLE and w.bx.switched            # .. and the switch is through with the look


class _Clock:
    def __init__(self):
        self.at = 100.0

    def monotonic(self):
        return self.at

    def __getattr__(self, n):
        return getattr(time, n)


def test_what_counts_is_the_time_until_the_record_is_out(monkeypatch):
    """The books take 50 ms here, the record 1.5: a look with 5 ms left sends it."""
    w, clock = Whole(monkeypatch), _Clock()
    monkeypatch.setattr(SC, "time", clock)
    send, after = w.d.control.send, D._commit_flip_after
    w.d.control.send = lambda *a, **kw: (setattr(clock, "at", clock.at + 0.0015), send(*a, **kw))[1]
    monkeypatch.setattr(D, "_commit_flip_after", lambda self, *a: (setattr(clock, "at", clock.at + 0.050), after(self, *a))[1])
    rng = np.random.default_rng(3)
    for _ in range(12):
        assert w.until_a_look_switches(rng, left=0.005) == 1
    assert w.d._late_took == pytest.approx(0.0015, abs=2e-4) and w.d._late_books == pytest.approx(0.050) and D.late_gap(w.d) == 0.0
    assert w.until_a_look_switches(rng, left=0.003) == 0                    # 1.5 + 2 are more than 3


def test_a_round_that_was_over_when_the_record_went_out_is_one_that_was_over(monkeypatch):
    w, over = Whole(monkeypatch), [False]
    after = D._commit_flip_after
    monkeypatch.setattr(D, "_commit_flip_after", lambda self, *a: (over.__setitem__(0, True), after(self, *a))[1])      # it ends while the books are made: no matter
    w.d.host.replay_done_event = types.SimpleNamespace(query=lambda: over[0])
    said = []
    monkeypatch.setattr(D, "_late_note", lambda self, out: said.append(out))
    assert w.until_a_look_switches(np.random.default_rng(3), before=lambda: over.__setitem__(0, False)) == 1 and said[-1] == "sent"
    send = w.d.control.send
    w.d.control.send = lambda *a, **kw: (over.__setitem__(0, True), send(*a, **kw))[1]
    assert w.until_a_look_switches(np.random.default_rng(4), before=lambda: over.__setitem__(0, False)) == 1 and said[-1] == "sent, the round was over by then"


def test_a_switch_that_sends_no_record_of_its_own_is_counted_as_before(monkeypatch):
    """The exchange's batches (formhp_xchg_batch) go out as one record of their own: no job is left, and the second's line says so."""
    w, said = Whole(monkeypatch), []
    monkeypatch.setattr(D, "_late_note", lambda self, out: said.append(out))
    for n in (3, 0):
        monkeypatch.setattr(w.bx, "late_switch", lambda launched, round_s, record, _n=n: _n)
        assert w.look() == 0
    assert said == ["no job", "nothing ready"]


def test_how_far_the_card_is_says_more_than_what_the_last_rounds_took(monkeypatch):
    """Two layers before the last one there are 2 ms and the record needs 1.2 and one on its way: not in this round, however long the rounds before were. And the other way round."""
    w, left = Whole(monkeypatch), [0.0]
    monkeypatch.setattr(BX.BufSwapHost, "round_left", lambda self: left[0])
    rng, set_ = np.random.default_rng(3), lambda x: (lambda: (left.__setitem__(0, x), w.d.__dict__.__setitem__("_late_took", 0.0012)))
    assert w.until_a_look_switches(rng, before=set_(0.0020), left=5.0) == 0
    assert w.until_a_look_switches(rng, before=set_(0.0023), left=5.0) == 1
    assert w.until_a_look_switches(rng, before=set_(0.5), left=0.001) == 1
    assert w.until_a_look_switches(rng, before=set_(None), left=0.001) == 0  # nobody counts: the pace decides, as before
    assert w.until_a_look_switches(rng, before=set_(None), left=5.0) == 1


@pytest.mark.parametrize("begun, want", [(26, 13.5 * 0.5), (39, 0.25), (40, 0.0), (20, 9.75), (19, None), (41, None)])
def test_the_layers_left_at_the_pace_since_the_scan_began(monkeypatch, begun, want):
    bx = W._world(monkeypatch).bx
    monkeypatch.setattr(BX, "time", types.SimpleNamespace(perf_counter=lambda: 7.0 + (begun - 10) * 0.5e-3))      # half a ms a layer, the scan began in the tenth of the third round
    bx._seen = (7.0, 80 + 10, 40, lambda: 80 + begun, 0.009)
    got = bx.round_left()
    assert (got is None) == (want is None) and (want is None or got == pytest.approx(want * 1e-3))
    bx.waits()                                                              # (this round's count is over with its look: the next one may have no scan)
    assert bx._seen is None and bx.round_left() is None


def test_a_record_that_missed_its_round_has_its_time_in_the_next_scan(monkeypatch):
    w = Whole(monkeypatch)
    clock = types.SimpleNamespace(cpu=0.0)
    monkeypatch.setattr(BX, "time", types.SimpleNamespace(**{n: getattr(time, n) for n in ("perf_counter", "monotonic", "sleep", "time")}, thread_time=lambda: clock.cpu))
    w.d._late_took, w.d._late_books = 0.0016, 0.0007
    rng = np.random.default_rng(3)

    def four_ms():                                                          # what the scheduler had to do since the scan's end
        w.bx._scan_over, clock.cpu = clock.cpu, clock.cpu + 0.004

    assert w.until_a_look_switches(rng, left=0.001, before=four_ms) == 0
    assert w.bx._behind_s[-1] == pytest.approx(0.004 + 0.0016 + 0.0007, abs=1e-9) and "_late_missed" not in w.d.__dict__
    w.d._late_took = 0.1007                                                 # one that took for ever is not taken for that long
    assert w.until_a_look_switches(rng, left=0.001, before=four_ms) == 0
    assert w.bx._behind_s[-1] == pytest.approx(0.004 + 0.005, abs=1e-9)
    w.d._late_books = 0.0004
    assert D.late_gap(w.d) == pytest.approx(0.0006)
    w.bx._behind_s = [0.002, 0.006, 0.003]
    w.d.host.cpu_tier = types.SimpleNamespace(door=types.SimpleNamespace(req=lambda: 90), layers_per_round=40)
    assert w.bx._sees_the_card()[4] == pytest.approx(0.0066)
    monkeypatch.setenv("FLLIPER_FORMHP_LATE_RECORD", "0")
    assert D.late_gap(w.d) == 0.0 and w.bx._sees_the_card()[4] == pytest.approx(0.006)


def test_for_how_many_rounds_an_expert_is_on_his_way(monkeypatch):
    def life(late):
        with monkeypatch.context() as mp:
            mp.setenv("FLLIPER_FORMHP_LATE_RECORD", late)
            w = Whole(mp)
            lines = []
            w.live(90, look=True)
            text = w.bx.arrive_text()
            lines.append(text)
            assert w.bx.arrive_text() == ""                                 # (asked: the count begins anew)
            return text

    assert life("1").startswith(" | an expert is on his way for 1 rounds, nine of ten for 1 at the most (")
    assert life("0").startswith(" | an expert is on his way for 2 rounds")

    bx = W._world(monkeypatch).bx
    flight = lambda rnd, n, **kw: BX._Flight(gid=1, moves=[(0, i, C, 0, H, i) for i in range(n)], rnd=rnd, **kw)      # noqa: E731
    bx.switched = [flight(7, 5), flight(4, 4), flight(0, 3), flight(3, 1, demote=True), flight(-200, 1)]
    bx.arrived(8)                                                           # 5 in 2 rounds, 4 in 5; nobody knows of 3; one goes away from a card; one was on his way for ever
    assert bx.arrive_text() == " | an expert is on his way for 2 rounds, nine of ten for 5 at the most (10)"
    bx.arrived(8, [flight(8, 2)])
    assert "for 1 rounds, nine of ten for 1 at the most (2)" in bx.arrive_text()
    asked = []
    monkeypatch.setattr(bx, "arrived", asked.append)
    for batch, want in ((True, []), (False, [9])):                          # a batch's are counted where it is made (formhp_xchg_batch)
        d = types.SimpleNamespace(host=types.SimpleNamespace(round_no=9), _bufswap=bx, job=types.SimpleNamespace(batch=batch))
        D._note_record_out(d)
        assert asked == want and d._record_out[1] is False
    D._note_record_out(types.SimpleNamespace())                             # (a stand-in driver)


def test_a_switch_a_round_pays_for_the_line_of_who_lives_where_once_in_a_while(monkeypatch):
    """FORMHP-RESIDENCY (formhp_residency) sorts every layer, behind the record and in front of the next launch. All switches are in it, whenever it comes."""
    from flliper.srt import formhp_residency as RES

    w, lines = Whole(monkeypatch), []
    monkeypatch.setattr(time, "time", lambda: 1e9 + w.now)
    monkeypatch.setattr(SC, "RESLINE_S", 1.0)                               # (20 rounds)
    seen = types.SimpleNamespace(decode_counts=lambda: np.ones(np.asarray(w.tables.tier_of).shape))
    res = w.d._residency = RES.Residency(w.ex, seen, every=1, emit=lambda text: lines.append((w.now, text)))
    w.live(70)
    assert w.d.jobs_done == res.jobs_total > 40 and 3 <= len(lines) <= 4 and not res.skipped
    at = [t for t, _text in lines]
    assert min(b - a for a, b in zip(at, at[1:])) >= 1.0
    moves = [int(text.split(" moves=")[1].split()[0]) for _t, text in lines]
    assert sum(moves) + res.moves == sum(len(c) for _s, c, _f in w.records)


def test_the_directions_are_counted_once_a_job(monkeypatch):
    w, counted = Whole(monkeypatch), []
    monkeypatch.setattr(SC, "move_directions", lambda m, _f=SC.move_directions: (counted.append(1), _f(m))[1])
    assert w.until_a_look_switches(np.random.default_rng(3)) == 1 and counted == [1]
    assert {k: v for k, v in w.d._swap_sec["dirs"].items() if v} == {k: v for k, v in w.d.dir_totals.items() if v} != {}


def test_who_sets_out_has_the_number_of_the_next_round(monkeypatch):
    w = Whole(monkeypatch)
    w.launch()
    w.beside(W._lookups(np.random.default_rng(3), TOPICS[0]))
    assert w.bx.flights and {f.rnd for f in w.bx.flights} == {2} == {w.d.host.round_no}
    first, cards, w.peers = list(w.bx.flights), w.peers, []
    monkeypatch.setattr(w.bx, "_state", lambda f: "wait")                   # (a round later they are still on their way)
    w.launch()                                                              # .. and keeps it
    w.beside(W._lookups(np.random.default_rng(4), TOPICS[0]))
    assert w.d.host.round_no == 3 and all(any(f is g for g in w.bx.flights) for f in first) and {f.rnd for f in first} == {2}
    w.peers = cards


def test_the_tables_are_asked_once_where_nothing_came_between(monkeypatch):
    """The executor asks them for the moves of its switch, and the commit of the same call does not ask again; a commit behind the next launch does, and a job that no longer fits goes."""
    w, asked = Whole(monkeypatch), []
    monkeypatch.setattr(SC, "stale_moves", lambda *a, _f=SC.stale_moves, **kw: (asked.append(1), _f(*a, **kw))[1])
    rng = np.random.default_rng(3)
    assert w.until_a_look_switches(rng) == 1 and not asked and w.d.__dict__.get("_seen_now") is None
    assert w.until_a_look_switches(rng, left=0.0) == 0 and not asked        # too late: the job waits for the tick
    job = w.d.job
    assert job is not None and w.d.__dict__.get("_seen_now") is None
    l, e, st, sa, _dt, _da = next(m for m in job.moves if m[2] != C)
    w.tables.slot_of[l, e] = sa + 1                                         # .. and somebody has moved one of them meanwhile
    n = len(w.records)
    w.d._replay_tick = True
    D._advance(w.d)
    assert asked and len(w.records) == n and w.d.skips["stale_drop"] == 1 and w.d.job is None


def test_a_job_opened_behind_a_launch_is_looked_at_again(monkeypatch):
    w, rng = Whole(monkeypatch), np.random.default_rng(3)
    for _ in range(3):
        w.launch()
        w.beside(W._lookups(rng, TOPICS[0]))
        ready = [f for f in w.bx.collect() if f.moves]
        if ready:
            break
    assert w.bx._all_free([m for f in ready for m in f.moves]) and w.bx.switch(ready) and w.d.job is not None      # (.. as in the scan's place, :meth:`after_launch`)
    assert w.d.__dict__.get("_seen_now") is None
    monkeypatch.setenv("FLLIPER_FORMHP_LATE_RECORD", "0")
    w = Whole(monkeypatch)
    assert w.until_a_look_switches(rng) == 0 and w.d.job is not None and w.d.__dict__.get("_seen_now") is None and not w.d._looking


def test_an_empty_book_of_shadows_costs_nothing_and_a_full_one_is_kept(monkeypatch):
    w, told = Whole(monkeypatch), []
    monkeypatch.setattr(D, "_shadow_book_report", staticmethod(lambda drv: told.append(1)))
    rng = np.random.default_rng(3)
    book = SHD.book_of(w.d.executor).shadow
    book.add(0, W.P1, 3, 1)
    book.drop(0, W.P1, 3)                                                   # (the layer's book is there, and empty)
    assert SHD.enabled() and w.until_a_look_switches(rng) == 1 and not told
    job = types.SimpleNamespace(moves=[(1, 7, C, 0, W.P1, 2), (1, 8, W.P1, 2, C, 0)])
    book.add(1, W.P1, 2, 9), book.add(1, W.P2, 4, 7)
    D._shadow_stale_homes(w.d, job)
    assert told == [1] and {k: set(v) for k, v in book.tiers.items() if v} == {(1, W.P2): {4}}
    other = types.SimpleNamespace(id=5, moves=[(1, 7, C, 0, W.P2, 4)], flip_dst={})      # whoever else takes the last one out says so himself, and says nothing where there was none
    D._drop_launch_shadows(w.d, other), D._drop_launch_shadows(w.d, other)
    assert told == [1, 1] and not any(book.tiers.values())
    book.add(2, W.P1, 6, 3)
    D._drop_tail_shadows(w.d, W.P1, {2: 7}), D._drop_tail_shadows(w.d, W.P1, {2: 6}), D._drop_tail_shadows(w.d, W.P1, {2: 6})
    assert told == [1, 1, 1] and not any(book.tiers.values())


def _cells(moves):
    return [[l, e, C, SC.NO_SLOT, da] if dt == C else [l, e, dt, da, SC.NO_ROW] for l, e, _st, _sa, dt, da in moves]


def test_the_switch_s_cells_and_books_are_those_of_a_step_a_number(monkeypatch):
    w, rng = Whole(monkeypatch), np.random.default_rng(1)
    d = w.d
    monkeypatch.setattr(D, "_launch", lambda self, job: None)
    monkeypatch.setattr(D, "_row_backed", lambda self, l, r: True)
    for i in range(40):
        n = int(rng.integers(1, 30))
        moves = [(int(l), int(e), int(s), int(rng.integers(0, 9)), int(t), int(rng.integers(0, 9)))
                 for (l, e), s, t in zip(((i_ // 48, i_ % 48) for i_ in rng.choice(L_ * 48, n, replace=False)), rng.choice(CARDS + (C,), n), rng.choice(CARDS + (C,) * (1 + i % 2), n))]
        d.holder = {l: {} for l in range(L_)}
        kept = {}
        for m in moves:                                                     # a RAM row has one expert
            if m[4] != C or kept.setdefault((m[0], m[5]), m) is m:
                d.holder[m[0]][m[5]] = m[1] if m[4] == C else d.holder[m[0]].get(m[5])
        moves = [m for m in moves if m[4] != C or kept[(m[0], m[5])] is m]
        jobs = []
        monkeypatch.setattr(D, "_launch", lambda self, job: jobs.append(job))
        given = [tuple(np.int64(x) for x in m) for m in moves] if i % 3 == 0 else [list(m) + [0] for m in moves] if i % 3 == 1 else moves
        assert D.bufswap_flip(d, given, checked=True), d.skips
        job = jobs[0]
        assert job.moves == moves and all(type(x) is int for m in job.moves for x in m)
        assert job.ring_cells.tolist() == _cells(moves) and job.ring_cells.dtype == np.int32
        assert set(job.zero_copy or ()) == {(m[0], m[1]) for m in moves if m[4] == C} and job.flip_dst == {(m[0], m[1]): (m[4], m[5]) for m in moves}
        want = dict.fromkeys(SC.DIRECTIONS, 0)
        for m in moves:
            k = f"{SC._tname(m[2])}>{SC._tname(m[4])}"
            want[k] = want.get(k, 0) + 1
        assert list(SC.move_directions(given).items()) == list(want.items())
    assert not D.bufswap_flip(d, []) and not D.bufswap_flip(d, None)


def test_a_way_into_ram_is_asked_for_once_a_scan(monkeypatch):
    """``FLLIPER_FORMHP_BUFSWAP_DEMOTE``: as the scan's first question finds it."""
    w, asked = Whole(monkeypatch), []
    monkeypatch.setattr(BX, "demote_on", lambda: (asked.append(1), len(asked) != 2)[1])
    rows = BX.RF.FreeRows(w.d)
    e = int(np.flatnonzero(np.asarray(w.tables.tier_of)[0] == W.P1)[0])
    w.d.store.cpu[0].append(w.d.store.cpu[0][0])
    r = len(w.d.store.cpu[0]) - 1
    w.d.holder[0] = {r: e}
    monkeypatch.setattr(D, "_row_backed", lambda self, l, q: True)
    assert [w.bx._demote_target(0, e, W.P1, rows) for _ in range(3)] == [r] * 3 and asked == [1]
    assert w.bx._demote_target(0, e, W.P1, BX.RF.FreeRows(w.d)) is None and asked == [1, 1]
    assert w.bx._demote_target(0, e, W.P1) == r and asked == [1, 1, 1]
