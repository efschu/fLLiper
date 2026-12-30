# SPDX-License-Identifier: Apache-2.0
"""FORMHP-RECORD-FIRST (CascadeSwapDriver._record_first): the record of the last boundary's switch goes out in front of the executor's turn, so every boundary sends one and opens the next.

The world is that of test_formhp_ram_rule_1225 (the real exchange, refill, lane board and switch over five stand-in cards, every row's bytes looked at after every round), with the driver's own ``_advance`` in front: the
switch opens in STAGING_UP and its record is a call of its own, as on the server."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from types import SimpleNamespace as NS

import numpy as np
import pytest
import test_formhp_ram_rule_1225 as TR

from flliper.srt.layers.moe import formhp_buffer_swap as BS
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

SC, C, L_, E_ = TR.SC, TR.C, TR.L_, TR.E_
_clean = TR._clean                                                      # (the fixture)
ENV = "FLLIPER_FORMHP_RECORD_FIRST"


def test_it_is_off_unless_somebody_asks_for_it(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert SC.record_first_on() is False
    monkeypatch.setenv(ENV, "1")
    assert SC.record_first_on() is True


@pytest.fixture(autouse=True)
def _asked_for(monkeypatch):
    monkeypatch.setenv(ENV, "1")



class Beat(TR.World):
    """``busy_acks`` = at how many boundaries in a row the control refuses a record (the one before is not answered)."""

    def __init__(self, mp, K, E, heat, **kw):
        super().__init__(mp, K, E, heat, **kw)
        d = self.d
        d._launch = lambda job: (setattr(d, "job", job), setattr(d, "state", d.STAGING_UP))
        d._bg_finished, d._commit_due, d._commit = (lambda: True), (lambda *a, **k: True), self._send
        self.n, self.refuse, self.sent, self.stood = 0, 0, [], []        # rounds; records; (round, groups in ``leaving``) at every scan

    def _send(self):
        d, job = self.d, self.d.job
        if self.refuse > 0:
            self.refuse -= 1
            return
        T, S, R = self.tables.tier_of, self.tables.slot_of, self.tables.cpu_row
        for l, e, t, s, r in np.asarray(job.ring_cells, np.int64).tolist():
            T[l][e], S[l][e], R[l][e] = t, s, r
        for own in (False, True):
            for l, e, st, sa, dt, da in job.moves:
                row = int(da) if own and int(dt) == C else int(sa) if not own and int(st) == C else -1
                if row >= 0:
                    d.holder.setdefault(int(l), {})[row] = int(e)
        d.job, d.state = None, d.IDLE
        self.sent.append(self.n)

    def round(self, R):
        d, self.n = self.d, self.n + 1
        was = [np.asarray(x).copy() for x in (self.tables.tier_of, self.tables.cpu_row)]        # the table the round under way was launched with
        d._replay_tick = True
        SC.CascadeSwapDriver._advance(d)
        d._replay_tick = False
        self.stood.append([(f, self.n) for f in self.bx.leaving])
        TR.PM.feed(self.ex, np.asarray(R, np.float64), self.L, self.E, None)
        self.bx.after_launch()
        for p in self.peers:
            p.poll()
        self.check()
        for l in range(self.L):                                        # the processor still computes for that round, out of the rows that table names
            for e in np.flatnonzero(was[0][l] == C):
                got = self.d.store.cpu[l][int(was[1][l, e])].gu.numpy()[:4].view(np.int32)[0]
                assert got == TR.name_of(l, int(e)), f"round {self.n}, layer {l} expert {e}: his RAM row holds {got} while the round launched with the old table reads it"


def _world(mp):
    return Beat(mp, TR.KS, E_, np.tile(np.arange(E_, 0, -1, dtype=np.float64), (L_, 1)))


def _go(w, seed, rounds, topics=4):
    rng, topic = np.random.default_rng(seed), None
    for i in range(rounds):
        if i % (rounds // topics) == 0:
            topic = rng.choice(E_, 14, replace=False)
        w.round(TR._lookups(rng, topic))


@pytest.mark.parametrize("seed", range(3))
def test_every_boundary_sends_a_record_and_opens_the_next(monkeypatch, seed):
    """New subjects, so that there is always somebody to move. RED before (the switch off): a record every other boundary at the most."""
    n = {}
    for how in ("1", "0"):
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(ENV, how)
            w = _world(mp)
            _go(w, seed, 48)
            n[how] = len(w.sent)
            in_a_row = sum(b - a == 1 for a, b in zip(w.sent, w.sent[1:]))
            assert (in_a_row > 10) == (how == "1") and (how == "1" or in_a_row == 0), (how, w.sent)
    assert n["1"] > 1.3 * n["0"], n


def test_who_has_just_gone_stays_booked_for_one_boundary_and_no_longer(monkeypatch):
    """Records at boundary after boundary. RED when the list grows (its layers never exchange again), or is empty (the RAM rows they left are written while the round reads them: ``round`` looks)."""
    w = _world(monkeypatch)
    _go(w, 5, 60)
    held = [s for s in w.stood if s]
    assert len(held) > 10
    for a, b in zip(w.stood, w.stood[1:]):
        assert not {id(f) for f, _n in a} & {id(f) for f, _n in b}, "a group stands there for a second boundary"
    assert not (w.bx.leaving and not w.bx._left_now and w.bx.leaving in w.stood)


def test_the_rows_left_a_moment_ago_are_nobodys(monkeypatch):
    """MUTANT: the groups that have just gone are not booked. RED: a card's coldest expert is copied into a RAM row the round under way still reads."""
    with pytest.raises(AssertionError, match="while the round launched with the old table reads it"):
        for seed in range(12):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(BS, "booked", lambda bx: [*bx.flights, *bx.switched])
                _go(_world(mp), seed, 48)


def test_a_record_that_cannot_go_leaves_everything_as_before(monkeypatch):
    """The control has no answer to the last one: the job stays, the executor has its turn beside it, nothing is lost and nothing goes twice."""
    w, rng = _world(monkeypatch), np.random.default_rng(2)
    topic = rng.choice(E_, 14, replace=False)
    while w.d.job is None:
        w.round(TR._lookups(rng, topic))
    job, n, w.refuse = w.d.job, len(w.sent), 4                         # (twice a boundary: in front of the executor's turn and behind it, as before)
    for _ in range(2):
        w.round(TR._lookups(rng, topic))
        assert w.d.job is job and len(w.sent) == n and w.bx.switched and not w.bx.leaving
    w.round(TR._lookups(rng, topic))
    assert w.d.job is not job and len(w.sent) == n + 1
    _go(w, 3, 40)


def test_in_a_run_of_the_loop_a_boundary_tries_once(monkeypatch):
    """The RUN counts the tries of a switch, and after three of them it stops the loop for it (``_nohalt_try``). RED before: two a round, so the pause came a round earlier (Qwen, the Nano)."""
    w, rng = _world(monkeypatch), np.random.default_rng(2)
    topic, tries = rng.choice(E_, 14, replace=False), []
    while w.d.job is None:
        w.round(TR._lookups(rng, topic))
    send, w.d._run_hold_commit, w.refuse = w.d._commit, True, 3
    w.d._commit = lambda: tries.append(w.n) or send()
    for _ in range(4):
        w.round(TR._lookups(rng, topic))
    assert len(tries) >= 4 and len(tries) == len(set(tries)), tries


def test_a_prompt_through_all_cards_behind_the_last_round_waits_for_nobody(monkeypatch):
    """The answer ends with a record, no round and no tick follows, and a long prompt asks for the rows (``idle_for_pf2b``). RED when it waits for a turn of the executor that nobody gives it; RED when it is told yes while
    the last round still runs."""
    w, rng = _world(monkeypatch), np.random.default_rng(4)
    for i in range(200):
        w.round(TR._lookups(rng, rng.choice(E_, 14, replace=False) if i % 12 == 0 else np.arange(14)))
        if w.bx.leaving:
            break
    assert w.bx.leaving
    w.bx.flights.clear()
    w.bx.switched, w.d.job, w.d.state, over = [], None, w.d.IDLE, [False]
    w.d._commit_pending = [(NS(query=lambda: over[0]), ())]             # (the event behind the edit of the table)
    assert w.bx.idle_for_pf2b() is False and w.bx.leaving
    over[0] = True
    assert w.bx.idle_for_pf2b() is True and not w.bx.leaving


def test_a_host_several_rounds_ahead_frees_them_behind_the_last_old_round(monkeypatch):
    """The rounds launched with the old table still run at the next turn of the executor, and at the one behind it: somebody turns it by hand (``formhp_pd_room.host_rest``), or the host is rounds ahead. RED when a turn is
    taken for the end of those rounds."""
    w, rng = _world(monkeypatch), np.random.default_rng(6)
    for i in range(200):
        w.round(TR._lookups(rng, rng.choice(E_, 14, replace=False) if i % 12 == 0 else np.arange(14)))
        if w.bx.leaving:
            break
    gone, over = list(w.bx.leaving), [False]
    assert gone
    w.bx.pf2b_hold, w.d._commit_pending = "a prompt through all cards", [(NS(query=lambda: over[0]), ())]
    for _ in range(3):
        w.bx.tick()
        assert w.bx.leaving == gone and all(f in BS.booked(w.bx) for f in gone)
    over[0] = True
    w.bx.tick()
    assert not w.bx.leaving


def test_it_is_off_unless_asked_for(monkeypatch):
    monkeypatch.delenv(ENV)
    assert not SC.record_first_on()


def test_off_is_as_before(monkeypatch):
    monkeypatch.setenv(ENV, "0")
    w = _world(monkeypatch)
    _go(w, 1, 30)
    assert not w.bx.leaving and not w.d.skips.get("record_first") and BX.STATS["switched_groups"] > 0
    d = NS(state="staging_up", STAGING_UP="staging_up", _bufswap=NS())
    monkeypatch.setenv(ENV, "1")
    assert SC.CascadeSwapDriver._record_first(d) is False              # (an executor without the book: a stand-in)


def test_the_line_behind_a_prompt_says_what_the_exchange_took(monkeypatch):
    """50 rounds of 100 ms, 7 ms of the launching thread in each: nobody had to add up three lines of the log to see that the exchange held the rounds up."""
    PM, cascade = TR.PM, sys.modules[SC.CascadeSwapDriver.__module__]
    ex = NS(tables=NS(tier_of=np.zeros((2, 4), np.uint8)), tuner=NS(top_k=1), movebacks=3, L=2, _prompt_state=(False, 1))
    d = NS(executor=ex, _bufswap=NS(expert_bytes=lambda: 10_000_000), thread_ms=100.0, dir_totals={"cpu>host": 10, "peer1>cpu": 5})
    monkeypatch.setattr(cascade, "_INSTALLED", d)
    now = [10.0]
    monkeypatch.setattr(PM.time, "perf_counter", lambda: now[0])
    heat, a = np.ones((2, 4), np.uint32), PM.AfterPrompt()
    st = NS(heat_peek=lambda: heat.copy())
    a.round(ex, st)
    d.thread_ms += 350.0
    d.dir_totals = {"cpu>host": 510, "peer1>cpu": 255}
    ex.movebacks += 100
    BX.STATS["ram_far_waits"] = BX.STATS.get("ram_far_waits", 0) + 4
    for _ in range(50):
        now[0] += 0.1
        a.round(ex, st)
    assert len(a.out) == 1 and a.out[0].endswith("ms=100.00 prefill=0 xchg_ms=7.0 moves=15.0 back=2.0 to_5090=1.00GB/s waits=4"), a.out
    monkeypatch.setattr(cascade, "_INSTALLED", None)                    # (no exchange: the line is as it was)
    for _ in range(50):
        now[0] += 0.1
        a.round(ex, st)
    assert a.out[1].endswith("prefill=0")
