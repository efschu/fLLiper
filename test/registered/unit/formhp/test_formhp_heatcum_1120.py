# SPDX-License-Identifier: Apache-2.0
"""formhp-heatcum-1120: every decode round's routed lookups reach the usage heat -- also the rounds of the C++ decode RUN.

Measured P2B94 (fca23c0411), ONE session decoding: 2331 rounds of the C++ decode RUN and 35 Python rounds in the minute; the heat
(FORMHP-RESIDENCY decode_lookups) grew by 91 680 lookups = 24 rounds' worth. At bs6: 661 + 116 rounds, 43 rounds' worth. Every RUN round
copied its counts into the ONE pinned mirror and zeroed the device counter; the mirror was read only now and then -- ~98 % of the decode's
lookups were overwritten unread. Effect: FORMHP-RESIDENCY cover_live 99 % (the 5090 holds the heat table's top-K) but resident_win 10-30 % of
the window's lookups on the 5090 (22 % = a random placement); the exchange stood still (0 launches) -- by its table everything was in place.

Now the device counter is cumulative (never zeroed) and a read takes the difference to the last read:
* no round is lost whatever the read cadence; a read of a mirror the engine is writing (torn) loses nothing and counts nothing twice;
* the native launcher / the engine's post ops carry no heat zero;
* a take that covers n rounds advances the usage's round clock by n (decay, re-rank period);
* inside a RUN the heat is fed at least every HEAT_FEED_EVERY consumed rounds, also when the stats snapshot is not due.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_construct as fcn  # noqa: E402
from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt.layers.moe import formhp_window_launch as fwl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

L, E = 4, 16


def _stats(monkeypatch, cum=True):
    monkeypatch.setenv("FLLIPER_FORMHP_HEAT_CUM", "1" if cum else "0")
    return gw.GraphStats(L, E, gw.GraphState("cpu"), heat=True)


def _round(st, rng, n=40):
    """One decode round's lookups on the 'device' counter; -> what was added."""
    add = np.zeros((L, E), np.int64)
    for l in range(L):
        ids = rng.integers(0, E, n)
        np.add.at(add[l], ids, 1)
    st.heat.add_(torch.from_numpy(add.astype(np.int32)))
    return add


def test_the_counter_is_cumulative_and_a_take_is_the_difference(monkeypatch):
    st = _stats(monkeypatch)
    rng = np.random.default_rng(0)
    assert st.heat_cum is True
    total = np.zeros((L, E), np.int64)
    got = np.zeros((L, E), np.int64)
    for i in range(200):                                   # 200 RUN rounds: the engine copies the counter into the ONE mirror every round ...
        total += _round(st, rng)
        st.snapshot_async()                                # (the copy; no zero)
        if i % 37 == 5:                                    # ... and it is read only now and then
            snap = st.read(force=True)
            got += snap["heat"].numpy()
    got += st.heat_take().numpy()                          # the rest at the RUN's end
    assert np.array_equal(got, total), "lookups were lost or counted twice"
    assert np.array_equal(st.heat.numpy(), total)          # never zeroed
    assert int(st.heat_take().sum()) == 0                  # nothing new: a second take is empty (idempotent)


def test_the_old_way_lost_every_round_but_the_one_that_was_read(monkeypatch):
    """The contract before (FLLIPER_FORMHP_HEAT_CUM=0): copy + zero per round into one mirror -- the reason for the measured 1-5 %."""
    st = _stats(monkeypatch, cum=False)
    rng = np.random.default_rng(0)
    total = np.zeros((L, E), np.int64)
    got = np.zeros((L, E), np.int64)
    for i in range(200):
        total += _round(st, rng)
        st.snapshot_async()
        if i % 37 == 5:
            got += st.read(force=True)["heat"].numpy()
    assert int(st.heat.sum()) == 0 and got.sum() * 20 < total.sum()      # 6 of 200 rounds reached the consumer


def test_a_torn_read_loses_nothing_and_a_counter_that_went_back_is_a_fresh_start(monkeypatch):
    st = _stats(monkeypatch)
    rng = np.random.default_rng(1)
    total = _round(st, rng)
    st.snapshot_async()
    a = st.heat_take().numpy().astype(np.int64)
    more = _round(st, rng)
    total += more
    st._h_heat[: L // 2].copy_(st.heat[: L // 2])          # the engine's copy of the next round has landed for half of the layers only
    b = st.heat_take().numpy().astype(np.int64)
    st.snapshot_async()                                    # ... and now for all of them
    c = st.heat_take().numpy().astype(np.int64)
    assert (b >= 0).all() and (c >= 0).all() and np.array_equal(a + b + c, total)
    st.heat.zero_()                                        # a zero from an old path / a reset
    fresh = _round(st, rng, n=7)
    st.snapshot_async()
    d = st.heat_take().numpy().astype(np.int64)
    assert np.array_equal(d, fresh) and st.heat_resets == 1 and int(d.max()) < 100          # never a wrapped 4e9 into the usage heat


def test_a_counter_wrap_is_exact(monkeypatch):
    st = _stats(monkeypatch)
    st.heat.fill_(2 ** 31 - 3)                             # just below the int32 edge
    st.snapshot_async()
    st.heat_take()
    st.heat.add_(5)                                        # wraps to negative int32
    st.snapshot_async()
    d = st.heat_take().numpy()
    assert (d == 5).all() and st.heat_resets == 0


def test_the_read_names_the_rounds_a_take_covers(monkeypatch):
    st = _stats(monkeypatch)
    rng = np.random.default_rng(2)
    for _ in range(5):
        _round(st, rng)
        st.heat_rounds += 1
    st.snapshot_async()
    snap = st.read(force=True)
    assert snap["heat_rounds"] == 5 and st.heat_rounds == 0 and int(snap["heat"].sum()) == 5 * 40 * L


def test_the_native_launcher_carries_no_heat_zero_in_cumulative_mode(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HEAT_CUM", "1")
    if not fwl.switch_on():
        pytest.skip("FORMHP-WINDOW-CPP is off")
    st = gw.GraphState("cpu")
    stats = gw.GraphStats(L, E, st, heat=True)
    try:
        wl = fwl.for_runtime(types.SimpleNamespace(stats=stats, state=st), sim=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"launcher unavailable: {exc}")
    if wl is None:
        pytest.skip("launcher unavailable")
    assert wl._zero is None                                # no fwl_set_zero: neither fwl_post nor engine_ops_post zero the counter
    stats.heat.fill_(3)
    assert wl.post()
    assert int(stats.heat.sum()) == 3 * L * E and int(stats._h_heat.sum()) == 3 * L * E      # copied, not zeroed
    monkeypatch.setenv("FLLIPER_FORMHP_HEAT_CUM", "0")
    stats0 = gw.GraphStats(L, E, st, heat=True)
    wl0 = fwl.for_runtime(types.SimpleNamespace(stats=stats0, state=st), sim=True)
    assert wl0._zero is not None                           # the old contract with the switch off


class _Exec:
    def __init__(self):
        self.rows, self.adv = [], 0
        self.tier_lookups = None

    def observe_rows(self, m):
        self.rows.append(np.array(m))

    def advance_rounds(self, n):
        self.adv += int(n)


def test_a_take_over_n_rounds_advances_the_usage_round_clock_by_n():
    ex = _Exec()
    obs = fcn.ExecutorObserver(ex, E)
    assert obs.takes_rounds is True
    h = torch.ones((L, E), dtype=torch.int32)
    obs.counts_all(h, 7)
    assert len(ex.rows) == 1 and ex.adv == 0               # one round: the clock moves in observe_rows itself
    obs.counts_all(h, 8, rounds=12)
    assert len(ex.rows) == 2 and ex.adv == 11              # 12 rounds in one take: 11 more than observe_rows counted


def test_the_cascade_executor_counts_the_rounds(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    ex = types.SimpleNamespace(since=np.zeros(L, np.int64), win=np.zeros(L, np.int64))
    cls = next(c for c in vars(sc).values() if isinstance(c, type) and "advance_rounds" in vars(c))
    cls.advance_rounds(ex, 11)
    cls.advance_rounds(ex, 0)
    assert (ex.since == 11).all() and (ex.win == 11).all()


class _Obs:
    takes_rounds = True

    def __init__(self):
        self.calls = []

    def counts_all(self, heat, rnd=None, rounds=1):
        self.calls.append((int(heat.sum()), int(rounds)))


def test_inside_a_run_the_heat_is_fed_every_few_rounds_also_when_the_stats_read_is_not_due(monkeypatch):
    st = _stats(monkeypatch)
    rng = np.random.default_rng(3)
    obs = _Obs()
    g = types.SimpleNamespace(stats=st, rt=types.SimpleNamespace(observe=obs, _cursor=types.SimpleNamespace(round=100)))
    total = 0
    for i in range(gw.HEAT_FEED_EVERY * 3):
        total += int(_round(st, rng).sum())
        st.snapshot_async()                                # the engine's copy of this round
        st.heat_rounds += 1                                # run_lagged: one more consumed round; the stats read is not due (the engine is ahead)
        if st.heat_rounds >= gw.HEAT_FEED_EVERY:
            gw.FormhpGraphRuntime._consume_heat(g)
    assert len(obs.calls) == 3 and all(r == gw.HEAT_FEED_EVERY for _s, r in obs.calls)
    assert sum(s for s, _r in obs.calls) == total and st.heat_midrun == 3
    assert st.__dict__["_feed"]["rounds"] == gw.HEAT_FEED_EVERY * 3 and st.__dict__["_feed"]["lookups"] == total


def test_rounds_launched_one_by_one_feed_the_heat_too_while_the_stats_event_is_out(monkeypatch):
    """nemochonk-422b-1225: 1611 rounds behind one take (seen on the 422B). The host launches a round ahead, so ``drain`` finds no finished event; ``after_replay`` takes all the same.
    MUTANT: without ``_heat_midrun`` in ``after_replay`` not one call comes."""
    st, rng, obs = _stats(monkeypatch), np.random.default_rng(5), _Obs()
    st.heat_rounds = 0
    none = types.SimpleNamespace(enter=lambda *a: None, leave=lambda *a: None)
    monkeypatch.setattr(gw, "_round_gate", none)
    monkeypatch.setattr(gw, "heat_ring_on", lambda: False)
    rt = types.SimpleNamespace(observe=obs, _cursor=types.SimpleNamespace(round=0, advance_round=lambda: None), lanes=None, after_layer0=None, hostclock=None)
    g = types.SimpleNamespace(stats=st, rt=rt, clock=None, _wl=None, rounds_replayed=0, _record_replay_done=lambda: None, _release_grant=lambda: None, window=None)
    g._heat_midrun = lambda: gw.FormhpGraphRuntime._heat_midrun(g)
    total = 0
    for _ in range(gw.HEAT_FEED_EVERY * 4 + 3):
        total += int(_round(st, rng).sum())
        try:
            gw.FormhpGraphRuntime.after_replay(g)
        except AttributeError as exc:                      # (what stands behind the heat in after_replay is not this test's)
            assert "_heat" not in str(exc)
    assert [r for _s, r in obs.calls] == [gw.HEAT_FEED_EVERY] * 4 and st.heat_rounds == 3
    gw.FormhpGraphRuntime._consume_heat(g)
    assert sum(s for s, _r in obs.calls) == total          # nothing lost, nothing twice
