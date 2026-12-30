# SPDX-License-Identifier: Apache-2.0
"""formhp-plansafe-1028: the plan thread (formhp-planasync-1028) shares no mutable state with the scheduler thread. CPU only.

formb163 (fc92a4e44) died TP0 in SwapTuner.on_tick: ``BufferError: cannot resize an array that is exporting
buffers`` -- the plan thread's np.median held a buffer export of the tuner's live history while the scheduler appended (fixed
in 0aa71fa3b). The same class across the plan, each pinned here with the plan thread STOPPED inside its plan (at its
``plan_heat`` call) while the test thread plays the scheduler's writer, then let go:

  * the gate counters: the plan added keys to the executor's live ``gated`` dict while the summary iterates it
    (``dictionary changed size during iteration``);
  * the driver's ``skips``: the admission's ``no_spare`` count added a key to the live dict the same way;
  * the heat: the plan ranked the LIVE heat the drain writes in place (and the decay ran on the plan thread);
  * the tuner's block history: ``on_block`` (append + pop of ``_blocks``) ran on the plan thread;
  * the repair window: the plan set the executor's urgent / peers_only flags for its duration -- the scheduler read them --
    and decayed ``heat_fresh`` in place (victim_heat -> _fresh_decay);
  * the KV-elastic victims (``kv_ahead``), the reserved CPU rows (``cpu_rows_claimed``) and the 5090's mapped prefix
    (``slot_bound``) were read on the plan thread;
  * the plan thread consumed the scheduler's ``_flip_hint`` (set None) and wrote ``_last_flip``;
  * ``peer_bw`` and ``since_move`` were the live objects.

Each test is red on fc92a4e44 + 0aa71fa3b and green with the hand-over view.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import test_formhp_hostrunde_1027 as H
from flliper.srt.layers.moe import formhp_swap_cascade as sc


@pytest.fixture(autouse=True)
def _async(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PLAN_ASYNC", "1")
    yield


def _on_plan_thread() -> bool:
    return threading.current_thread().name.startswith("formhp-swap-plan")


class _Stop:
    """Stops the plan thread at its plan_heat call; ``on_plan`` runs there (on the plan thread) before and after the
    scheduler's writer."""

    def __init__(self, ex, on_plan=None):
        self.at, self.go, self.seen = threading.Event(), threading.Event(), []
        real = ex.plan_heat

        def plan_heat():
            if _on_plan_thread():
                if on_plan is not None:
                    self.seen.append(on_plan())
                self.at.set()
                assert self.go.wait(10)
                if on_plan is not None:
                    self.seen.append(on_plan())
            return real()

        ex.plan_heat = plan_heat


def _run(d, writer, on_plan=None):
    stop = _Stop(d.executor, on_plan)
    assert d.prewait()
    assert stop.at.wait(10), "the plan never reached plan_heat"
    out = writer()
    stop.go.set()
    t0 = time.monotonic()
    while d._plan_fut is not None and not d._plan_fut.done() and time.monotonic() - t0 < 10:
        time.sleep(0.002)
    return out, stop.seen


def _take(d):
    d.ticks += 1
    return d._take_pre(unbounded=False)


def _close(d):
    pool = getattr(d, "_plan_pool", None)
    if pool is not None:
        pool.shutdown(wait=True)


def _driver(seed=7):
    d = H._bare_driver(H._noisy_executor(seed))
    d.skips = {}
    return d


def _flip_driver(seed=7):
    """The bare driver with the flip's inputs: CPU rows to spare in every layer, the 5090 and the 3080s without a spare."""
    d = _driver(seed)
    t = d.executor.tables
    L = len(t.tier_of)
    cpu_rows = [int(np.max(np.where(np.asarray(t.tier_of[l]) == sc.TIER_CPU, np.asarray(t.cpu_row[l]), -1))) + 2
                for l in range(L)]
    d.store = SimpleNamespace(cpu={l: list(range(cpu_rows[l])) for l in range(L)},
                              host=SimpleNamespace(blocks=[SimpleNamespace(w13=np.zeros((0, 1))) for _ in range(L)]))
    d.slot_bound = None
    d._caps = {}
    return d


def test_gate_counts_never_grow_the_live_dict_the_summary_iterates():
    twin, d = _driver(), _driver()
    twin.executor.gated = {k: 0 for k in sc.GATES}
    twin._plan_compute(unbounded=False)
    ex = d.executor
    ex.gated = {k: 0 for k in sc.GATES}
    held = {}

    def summary_half_way():
        it = iter(ex.gated.items())
        next(it)
        held["it"] = it

    _run(d, summary_half_way)
    list(held["it"])  # before: RuntimeError dictionary changed size during iteration
    assert _take(d) is not None and d.prewait_stats["used"] == 1
    assert ex.gated == twin.executor.gated and set(ex.gated) - set(sc.GATES)  # the plan's counts arrive at the take
    _close(d)


def test_skip_counts_never_grow_the_live_dict_the_summary_iterates():
    d = _flip_driver()
    d.skips = {"mid_round": 0}
    held = {}

    def summary_half_way():
        it = iter(d.skips.items())
        next(it)
        held["it"] = it

    _run(d, summary_half_way)
    list(held["it"])  # before: RuntimeError dictionary changed size during iteration (no_spare)
    assert d.prewait_stats.get("failed", 0) == 0
    _take(d)
    assert d.skips.get("no_spare", 0) > 0  # merged at the take
    _close(d)


def test_the_plan_ranks_the_heat_of_the_hand_over_not_the_drain_after_it():
    a, b = _driver(), _driver()
    inline = a._plan_compute(unbounded=False)

    def drain_writes():
        b.executor.heat[:] = 0.0  # the scheduler's drain writes the live heat in place

    _run(b, drain_writes)
    pre = _take(b)
    assert pre is not None and pre[0], "the plan ranked the drain's heat"
    assert H._key(pre[0]) == H._key(inline[0])
    _close(b)


def test_decay_and_the_tuner_block_run_on_the_scheduler_thread():
    d = _driver()
    ex = d.executor
    ex.block[:] = 1.0
    ex.win = ex.win + 3
    where = {"decay": [], "on_block": []}
    real_decay, real_on_block = ex.decay_usage, ex.tuner.on_block

    def decay_usage():
        where["decay"].append(threading.current_thread().name)
        return real_decay()

    def on_block(counts, rounds):
        where["on_block"].append(threading.current_thread().name)
        return real_on_block(counts, rounds)

    ex.decay_usage = decay_usage
    ex.tuner.on_block = on_block
    _run(d, lambda: None)
    assert where["decay"] and where["on_block"]
    assert not [n for v in where.values() for n in v if n.startswith("formhp-swap-plan")], where
    assert not ex.block.any()  # the block went to the tuner at the hand-over
    _close(d)


def test_repair_window_flags_and_fresh_decay_stay_off_the_plan_thread():
    d = _driver()
    ex = d.executor
    d._urgent_until = time.monotonic() + 100.0
    fresh = []
    real_fresh = ex._fresh_decay

    def fresh_decay(layers, now):
        fresh.append(threading.current_thread().name)
        return real_fresh(layers, now)

    ex._fresh_decay = fresh_decay
    flags, _ = _run(d, lambda: (ex.urgent, ex.peers_only, ex.unbounded_job))
    assert flags == (False, False, False), flags  # before: (True, False, False) -- set by the plan thread
    assert not [n for n in fresh if n.startswith("formhp-swap-plan")], fresh
    pre = _take(d)
    assert pre is not None and d.prewait_stats["used_hot"] == 1  # the repair window's plan is taken
    _close(d)


def test_kv_ahead_claimed_rows_and_slot_bound_are_read_on_the_scheduler_thread():
    d = _flip_driver()
    ex = d.executor
    where = []

    def kv_ahead():
        where.append(("kv_ahead", threading.current_thread().name))
        return {}

    def claimed():
        where.append(("claimed", threading.current_thread().name))
        return {0: {0}}

    def slot_bound(layer):
        where.append(("slot_bound", threading.current_thread().name))
        return 0  # KV-elastic's mapped prefix: no 5090 row free

    ex.kv_ahead = kv_ahead
    d.cpu_rows_claimed = claimed
    d.slot_bound = slot_bound
    _run(d, lambda: None)
    assert {w for w, _ in where} == {"kv_ahead", "claimed", "slot_bound"}, where
    assert not [w for w in where if w[1].startswith("formhp-swap-plan")], where
    _close(d)


def test_peer_bw_and_since_move_reads_are_stable_within_the_plan():
    d = _driver()
    ex = d.executor
    ex.peer_bw = {sc.TIER_PEER1: 5e9}
    ex.last_dir[0, :] = 1
    ex.last_route[0, :] = 0
    ex.since_move[0, :] = 0.0
    gaps = ex.gaps()

    def read():
        return dict(ex.peer_bw), ex.reversing_arrays(0, gaps)[1].tolist()

    def measure():
        ex.peer_bw[sc.TIER_PEER2] = 7e9  # the staging measures the other 3080
        ex.since_move[0, :] = 1e12  # the drain counts lookups

    _, seen = _run(d, measure, on_plan=read)
    assert len(seen) == 2 and seen[0] == seen[1], seen  # before: the second read saw the scheduler's writes
    assert any(seen[0][1])  # the probe is live: every demotion of layer 0 reverses at since_move 0
    _close(d)


def test_the_plan_thread_leaves_the_schedulers_flip_hint_alone():
    d = _flip_driver()
    hint = False  # a hint _plan left at an earlier boundary (the flip is ready now)
    d._flip_hint = hint
    seen = {}

    def scheduler_reads():
        seen["hint"] = d._flip_hint

    _run(d, scheduler_reads)
    # before: the plan thread consumed the scheduler's hint (None) and planned with its stale value
    assert seen["hint"] is hint and d._flip_hint is hint
    _take(d)
    assert d._pre_flip is True  # the commit form the hand-over read
    _close(d)
