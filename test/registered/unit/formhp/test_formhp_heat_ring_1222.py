# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: every decode round's routed lookups reach the placement although the host is a round ahead of the card (FLLIPER_FORMHP_HEAT_RING).

The host launches round R+1 while R runs. One "copied" event, re-recorded by every launch, is then never complete when it is asked right before a launch: the
exchange saw nothing of the decode (787479362f, real traffic 22.12.: one take per 107 rounds). Two events in turn, one cumulative counter.

The card here is a stream of closures that runs only as far as the test lets it; an event answers like CUDA's: for its LATEST record. The runtime's hooks
(before_replay / after_replay / drain) and the host mirror are the real ones.
* switch off (default): as today -- blind while the host is ahead;
* switch on: every round taken once, its lookups, its number; nothing lost and nothing twice, whatever the card's pace, across a change of the switch, rounds
  posted by the C++ engine, a forced read; an abort is still named;
* mutants: one event for both turns (blind again), the rounds still out counted twice.
"""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt import formhp_pf2b_switches as sw  # noqa: E402
from flliper.srt.layers.moe import formhp_window_launch as fwl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

L, E = 4, 16


class Card:
    """One stream: what was put runs in order, when the card gets there."""

    def __init__(self):
        self.q, self.finished = [], -1

    def put(self, fn):
        self.q.append(fn)

    def finish(self, r):
        """Run until round ``r`` with its copies and events is through."""
        while self.finished < r:
            self.q.pop(0)()

    def everything(self):
        while self.q:
            self.q.pop(0)()


class Ev:
    """A CUDA event: ``query`` speaks of the LATEST record only."""

    def __init__(self, card):
        self.card, self.recorded, self.done = card, 0, 0

    def record(self):
        self.recorded += 1
        n = self.recorded
        self.card.put(lambda: setattr(self, "done", n))

    def query(self):
        return self.done >= self.recorded

    def synchronize(self):
        while not self.query():
            self.card.q.pop(0)()


class Launcher:
    """The native window launcher's part of the contract: the copies and its OWN stats event, queued."""

    def __init__(self, card, stats, ev):
        self.card, self.stats, self.ev, self.posts = card, stats, ev, 0
        self.replay_event = object()

    def pre(self, round_no, clear_abort):
        return True

    def post(self, record_replay=True):
        st = self.stats
        for host, dev in ((st._h_err, st.err), (st._h_cold, st.cold), (st._h_state, st.state.d_state), (st._h_heat, st.heat)):
            self.card.put(lambda h=host, d=dev: h.copy_(d))
        self.ev.record()
        self.posts += 1
        return True


class Obs:
    takes_rounds = True

    def __init__(self):
        self.calls = []

    def counts_all(self, heat, rnd=None, rounds=1):
        self.calls.append((np.array(heat).astype(np.int64), rnd, int(rounds)))


class Host:
    """The scheduler's overlap order: launch R, then wait for the result of R-1."""

    def __init__(self, monkeypatch, on, native=True):
        monkeypatch.setenv("FLLIPER_FORMHP_HEAT_CUM", "1")
        monkeypatch.setenv(gw.HEAT_RING_ENV, "1" if on else "0")
        self.mp, self.card = monkeypatch, Card()
        st = gw.GraphState("cpu")
        stats = gw.GraphStats(L, E, st, heat=True)
        stats._event, stats._event2 = Ev(self.card), Ev(self.card)
        cur = types.SimpleNamespace(round=0, next_layer=0, expect=lambda *a: None)
        cur.advance_round = lambda: setattr(cur, "round", cur.round + 1)
        self.obs = Obs()
        rt = types.SimpleNamespace(_cursor=cur, hostclock=None, after_layer0=None, round_start=None, collector=None, observe=self.obs, exchange=types.SimpleNamespace(),
                                   replay_done_event=None, tier_map=types.SimpleNamespace(num_experts=E), overflow_threshold=0, swap_bytes_source=None)
        g = object.__new__(gw.FormhpGraphRuntime)
        g.rt, g.state, g.stats, g.clock, g.window = rt, st, stats, None, types.SimpleNamespace(zc=None)
        g.rounds_replayed, g.errors, g._door_late_seen = 0, [], 0
        g.check_tier_map_unmoved = lambda: None
        g.check_peers_alive = lambda where: None
        g._wl_tried = True
        g._wl = Launcher(self.card, stats, stats._event) if native else None
        self.second = []

        def for_runtime(graph_rt, *, sim=False, stats_event=None):
            assert graph_rt is g and stats_event is stats._event2
            self.second.append(Launcher(self.card, stats, stats_event))
            return self.second[-1]

        monkeypatch.setattr(fwl, "for_runtime", for_runtime)
        self.g, self.r, self.adds = g, 0, []

    def switch(self, on):
        self.mp.setenv(gw.HEAT_RING_ENV, "1" if on else "0")

    def round(self, rng, pace=None, engine=False, n=40):
        """Launch the next round; then the card gets as far as the result of the round before it (``pace`` rounds more)."""
        r = self.r
        add = np.zeros((L, E), np.int64)
        for l in range(L):
            np.add.at(add[l], rng.integers(0, E, n), 1)
        self.adds.append(add)
        self.g.before_replay()
        self.card.put(lambda: self.g.stats.heat.add_(torch.from_numpy(add.astype(np.int32))))
        if engine:
            self.g._wl.post()                                  # the C++ round engine issues the launcher's copies itself
        self.g.after_replay(device=not engine)
        self.card.put(lambda: setattr(self.card, "finished", r))
        self.r += 1
        self.card.finish(r - 1 + (pace or 0))

    def idle(self):
        """The decode paused: the card is through, the next launch's drain finds everything."""
        self.card.everything()
        for _ in range(3):
            self.g.drain()

    def taken(self):
        return sum((h for h, _r, _n in self.obs.calls), np.zeros((L, E), np.int64))


def test_as_today_the_placement_is_blind_while_the_host_is_ahead(monkeypatch):
    monkeypatch.setenv(gw.HEAT_EVERY_ENV, "0")                 # (without the take every few rounds, nemochonk-422b-1225)
    h, rng = Host(monkeypatch, on=False), np.random.default_rng(0)
    for _ in range(100):
        h.round(rng)
    assert h.obs.calls == [] and h.second == []                # nothing in 100 rounds
    h.idle()
    assert len(h.obs.calls) == 1 and h.obs.calls[0][2] == 100 and np.array_equal(h.taken(), sum(h.adds))   # late, not lost (the counter is cumulative)


def test_every_round_is_taken_once_and_under_its_own_number(monkeypatch):
    h, rng = Host(monkeypatch, on=True), np.random.default_rng(1)
    for _ in range(100):
        h.round(rng)
    assert len(h.obs.calls) == 98                              # at the launch of R+1 the round R-1 is taken; the last two are still out
    for i, (heat, rnd, n) in enumerate(h.obs.calls):
        assert rnd == i and n == 1 and np.array_equal(heat, h.adds[i]), i
    h.idle()
    assert np.array_equal(h.taken(), sum(h.adds)) and sum(n for _h, _r, n in h.obs.calls) == 100
    assert len(h.second) == 1 and h.g._wl.posts == h.second[0].posts == 50                   # the two launchers in turn
    feed = h.g.stats.__dict__["_feed"]
    assert feed["rounds"] == 100 and feed["n"] == len(h.obs.calls)                           # FORMHP-HEAT-FEED: rounds / takes ~ 1


@pytest.mark.parametrize("seed", range(6))
def test_nothing_is_lost_or_counted_twice_at_any_pace_of_the_card(monkeypatch, seed):
    h, rng = Host(monkeypatch, on=True), np.random.default_rng(100 + seed)
    for _ in range(200):
        r = h.r
        h.round(rng, engine=bool(seed % 2) and rng.random() < 0.3, n=int(rng.integers(1, 60)))
        for _k in range(int(rng.integers(0, 6))):               # the card runs on by single ops: a copy of R may land between two others when the read comes
            if h.card.q:
                h.card.q.pop(0)()
        if rng.random() < 0.1:
            h.switch(rng.random() < 0.5)
        if rng.random() < 0.03:
            h.idle()
        assert h.r == r + 1
    h.idle()
    assert np.array_equal(h.taken(), sum(h.adds)), "lookups were lost or counted twice"
    assert h.g.stats.heat_resets == 0 and all(n >= 1 for _h, _r, n in h.obs.calls)
    assert all((heat >= 0).all() for heat, _r, _n in h.obs.calls)


def test_the_round_clock_counts_every_round_once(monkeypatch):
    h, rng = Host(monkeypatch, on=True), np.random.default_rng(3)
    for i in range(60):
        h.round(rng, pace=1 if i % 7 == 3 else 0)               # now and then the card is through with R as well: one take covers two rounds
    h.idle()
    assert sum(n for _h, _r, n in h.obs.calls) == 60 and {n for _h, _r, n in h.obs.calls} == {1, 2}


def test_switched_off_and_on_in_the_middle(monkeypatch):
    monkeypatch.setenv(gw.HEAT_EVERY_ENV, "0")                 # (without the take every few rounds, nemochonk-422b-1225)
    h, rng = Host(monkeypatch, on=True), np.random.default_rng(4)
    for i in range(90):
        if i in (30, 60):
            h.switch(i == 60)
        h.round(rng)
        if i == 29:
            before = len(h.obs.calls)
        if i == 59:
            assert len(h.obs.calls) - before <= 2               # off: what was out with its own event is still taken, then blind as today
    h.idle()
    assert np.array_equal(h.taken(), sum(h.adds)) and h.g.stats._due == []


def test_a_forced_read_waits_for_every_round_that_is_out(monkeypatch):
    h, rng = Host(monkeypatch, on=True), np.random.default_rng(5)
    for _ in range(11):
        h.round(rng)
    assert h.g.stats._due and h.g.stats._pending
    h.g.drain(force=True)
    assert h.g.stats._due == [] and not h.g.stats._pending
    assert np.array_equal(h.taken(), sum(h.adds)) and sum(n for _h, _r, n in h.obs.calls) == 11


def test_without_a_native_launcher_the_torch_copies_carry_the_same_events(monkeypatch):
    h, rng = Host(monkeypatch, on=True, native=False), np.random.default_rng(6)
    for _ in range(40):
        h.round(rng)
    assert len(h.obs.calls) == 38 and h.second == []
    h.idle()
    assert sum(n for _h, _r, n in h.obs.calls) == 40


def test_an_abort_is_named_by_the_ring_too(monkeypatch):
    h, rng = Host(monkeypatch, on=True), np.random.default_rng(7)
    for _ in range(5):
        h.round(rng)
    h.card.put(lambda: h.g.state.d_state.__setitem__(gw.ST_ABORT, 0x01_02_000000000038))
    with pytest.raises(gw.FormhpGraphWindowAborted):
        for _ in range(3):
            h.round(rng)


def test_mutant_one_event_for_both_turns_is_blind_again(monkeypatch):
    monkeypatch.setenv(gw.HEAT_EVERY_ENV, "0")                 # (without the take every few rounds, nemochonk-422b-1225)
    monkeypatch.setattr(gw.GraphStats, "next_event", lambda self: (0, self._event))
    h, rng = Host(monkeypatch, on=True), np.random.default_rng(1)
    for _ in range(100):
        h.round(rng)
    assert h.obs.calls == []


def test_mutant_the_rounds_still_out_are_counted_twice(monkeypatch):
    real = gw.GraphStats.read_ring

    def read_ring(self):
        n = self.heat_rounds
        out = real(self)
        if out is not None:
            out["heat_rounds"] = n                              # the mutant: "behind" forgotten
        return out

    monkeypatch.setattr(gw.GraphStats, "read_ring", read_ring)
    h, rng = Host(monkeypatch, on=True), np.random.default_rng(3)
    for _ in range(60):
        h.round(rng)
    h.idle()
    assert sum(n for _h, _r, n in h.obs.calls) > 100


def test_the_second_launcher_is_built_over_the_same_buffers_with_its_own_event(monkeypatch):
    seen = {}

    class WL:
        def __init__(self, d_state, snaps, zero, *, replay_event=None, stats_event=None, sim=False):
            seen.update(d_state=d_state, snaps=snaps, zero=zero, replay_event=replay_event, stats_event=stats_event)

    monkeypatch.setenv(fwl.ENV, "1")
    monkeypatch.setattr(fwl, "_BROKEN", None)
    monkeypatch.setattr(fwl, "WindowLauncher", WL)
    monkeypatch.setenv("FLLIPER_FORMHP_HEAT_CUM", "1")
    st = gw.GraphState("cpu")
    stats = gw.GraphStats(L, E, st, heat=True)
    stats._event, stats._event2, rd = object(), object(), object()
    rt = types.SimpleNamespace(stats=stats, state=st, _replay_done_ev=rd)
    assert fwl.for_runtime(rt) is not None and seen["stats_event"] is stats._event
    first = list(seen["snaps"])
    assert fwl.for_runtime(rt, stats_event=stats._event2) is not None
    assert seen["stats_event"] is stats._event2 and seen["replay_event"] is rd and seen["zero"] is None
    assert all(a is c and b is d for (a, b), (c, d) in zip(first, seen["snaps"]))


def test_a_measuring_switch_off_by_default_and_reachable_at_runtime(monkeypatch):
    monkeypatch.delenv(gw.HEAT_RING_ENV, raising=False)
    assert gw.heat_ring_on() is False
    monkeypatch.setenv(gw.HEAT_RING_ENV, "1")
    assert gw.heat_ring_on() is True and gw.HEAT_RING_ENV in sw.NAMES
