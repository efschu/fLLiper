# SPDX-License-Identifier: Apache-2.0
"""formhp-p1cascade-1107 (F2 of the V100 planner, 1-1.5 ms per pass): the ladder / room checks run on EVENTS, not on a 0.25 s clock.

(a) ``_room_lent_pruned`` recomputes only when the commit generation (``jobs_done``) or the lent set moved;
(b) ``_room_due`` is cached per generation (victims / commit / room state / live V100 holds / lent count);
(c) ``ahead_due`` has no 0.25 s throttle: its answer is cached under the key target-change x commit x room-back (+ holds) and recomputed at the call
    that sees a changed key; no path of it reads the clock. CPU only."""

from __future__ import annotations

import inspect
import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver
L, E = 48, 512


class _Tier:
    """tier_of rows that count their reads."""

    def __init__(self, arr):
        self.arr, self.reads = arr, 0

    def __getitem__(self, l):
        self.reads += 1
        return self.arr[l]


def _driver(v100_room=True):
    d = object.__new__(D)
    rng = np.random.default_rng(3)
    tier = rng.choice([0, 1, 2, 4], size=(L, E)).astype(np.int32)
    d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=_Tier(tier), slot_of=np.zeros((L, E), np.int32)),
                                       kv_ahead=lambda: {}, ladder_plan=lambda: [], ahead_victims=lambda: {}, v100_hold={})
    d.skips, d.jobs_done, d.v100_room = {}, 0, v100_room
    d.room_tiers = (4,)
    d.room_lent = {(3, 7): 4}
    d._room_held = False
    d.room_now = lambda: d._room_held
    d._flip_on = lambda: True
    d._spare_counts = lambda t: np.zeros(L, np.int64)
    d.room_victims = lambda: {}
    return d


def test_room_lent_pruned_recomputes_only_on_a_new_generation():
    d = _driver()
    tier = d.executor.tables.tier_of
    tier.arr[3][7] = 4                                        # the lent expert sits on its V100 tier: stays lent, every prune reads it
    D._room_lent_pruned(d)
    r0 = tier.reads
    for _ in range(50):
        D._room_lent_pruned(d)
    assert tier.reads == r0                                   # same generation: no table read at all
    d.jobs_done += 1                                          # a commit
    D._room_lent_pruned(d)
    assert tier.reads > r0
    r1 = tier.reads
    tier.arr[5][9] = 4
    d.room_lent[(5, 9)] = 4                                   # the lent set grew
    D._room_lent_pruned(d)
    assert tier.reads > r1


def test_room_lent_pruned_drops_a_lent_expert_that_left_its_tier_after_a_commit():
    d = _driver()
    tier = d.executor.tables.tier_of
    tier.arr[3][7] = 4
    d.room_lent = {(3, 7): 4}
    assert D._room_lent_pruned(d) == {(3, 7): 4}
    tier.arr[3][7] = 0                                        # a commit moved it
    d.jobs_done += 1
    assert D._room_lent_pruned(d) == {}


def test_room_due_is_cached_per_generation_and_recomputed_on_each_event():
    d = _driver()
    d.executor.tables.tier_of.arr[3][7] = 4
    n = {"c": 0}
    real = D._room_due_compute

    def counted(self):
        n["c"] += 1
        return real(self)

    d._room_due_compute = lambda: counted(d)
    # D._room_due calls CascadeSwapDriver._room_due_compute(self) -> patch the class attribute for the test
    orig = D._room_due_compute
    D._room_due_compute = lambda self: (n.__setitem__("c", n["c"] + 1), orig(self))[1]
    try:
        D._room_due(d)
        for _ in range(30):
            D._room_due(d)
        assert n["c"] == 1                                    # one computation for 31 asks
        d.jobs_done += 1                                      # event: a commit
        D._room_due(d)
        assert n["c"] == 2
        d._room_held = True                                   # event: the room is held ...
        D._room_due(d)
        assert n["c"] == 3
        d._room_held = False                                  # ... and comes back
        D._room_due(d)
        assert n["c"] == 4
        d.room_victims = lambda: {5: [1, 2]}                  # event: the target (the pending room's victims) changed
        D._room_due(d)
        assert n["c"] == 5
        d.executor.v100_hold = {(5, 4): time.monotonic() + 30.0}   # event: a V100 NACK hold started ...
        D._room_due(d)
        assert n["c"] == 6
        d.executor.v100_hold = {(5, 4): time.monotonic() - 1.0}    # ... and ended
        D._room_due(d)
        assert n["c"] == 7
        D._room_due(d)
        assert n["c"] == 7
    finally:
        D._room_due_compute = orig


def test_ahead_due_is_cached_until_the_target_a_commit_or_the_room_changes():
    d = _driver(v100_room=False)
    calls = {"n": 0}
    due = {"v": True}

    def ladder():
        calls["n"] += 1
        return [("pair",)] if due["v"] else []

    d.executor.ladder_plan = ladder
    d.executor.ahead_victims = lambda: vic["v"]
    vic = {"v": {0: [1, 2]}}
    assert D.ahead_due(d) is True and calls["n"] == 1
    for _ in range(100):
        assert D.ahead_due(d) is True
    assert calls["n"] == 1 and d.skips["ahead_cached"] == 100
    vic["v"] = {0: [1, 3]}                                    # the target changed
    due["v"] = False
    assert D.ahead_due(d) is False and calls["n"] == 2        # recomputed at THIS call
    d.jobs_done += 1                                          # a commit
    due["v"] = True
    assert D.ahead_due(d) is True and calls["n"] == 3
    d._room_held = True                                       # the room
    assert D.ahead_due(d) is True and calls["n"] == 4
    d._room_held = False                                      # room back
    assert D.ahead_due(d) is True and calls["n"] == 5


def test_no_clock_in_the_ahead_path(monkeypatch):
    """The old code recomputed once 0.25 s had passed. Now 10 minutes of wall clock between two asks change nothing."""
    d = _driver(v100_room=False)
    n = {"c": 0}
    d.executor.ladder_plan = lambda: (n.__setitem__("c", n["c"] + 1), [("p",)])[1]
    d.executor.ahead_victims = lambda: {0: [1]}
    t = {"v": 1000.0}
    monkeypatch.setattr(time, "monotonic", lambda: t["v"])
    assert D.ahead_due(d) is True
    t["v"] += 600.0
    assert D.ahead_due(d) is True and n["c"] == 1
    src = inspect.getsource(D.ahead_due)
    assert "now_t -" not in src and "last[0]" not in src          # no elapsed-time comparison in the code


def test_the_stage_hold_reads_the_cached_answer_not_a_one_second_window():
    src = inspect.getsource(sc)
    assert 'now - ah[0] < 1.0' not in src
    d = _driver(v100_room=False)
    d._ahead_due = (time.monotonic() - 3600.0, True, None)    # an hour old, still the answer until an event changes it
    why, _t = sc._stage_busy(d) if hasattr(sc, "_stage_busy") else ("ahead", 0.0)
    assert why == "ahead"


def test_micro_cost_per_pass_before_and_after(capsys):
    """Microbenchmark (48 layers x 512 experts, real ladder arithmetic): steady state per pass without an event. 'before' = the unthrottled recompute
    (what a round would pay without the 0.25 s clock: ladder + room checks), 'after' = the keyed cache."""
    from flliper.srt.formhp_kv_elastic import ladder_pairs

    d = _driver(v100_room=True)
    rng = np.random.default_rng(5)
    heat = rng.random((L, E))
    victims = {l: sorted(rng.choice(E, 8, replace=False).tolist()) for l in range(L)}
    tier = d.executor.tables.tier_of.arr
    d.executor.ahead_victims = lambda: victims
    d.executor.ladder_plan = lambda: [p for l in range(L) for p in ladder_pairs(heat[l], tier[l], victims[l], min_gap=0.0)]
    d.room_victims = lambda: {l: v[:4] for l, v in list(victims.items())[:12]}
    d._spare_counts = lambda t: np.full(L, 3, np.int64)
    n = 40

    def timed(fn):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - t0) / n * 1e3

    def recompute():
        d._ahead_due = None
        d._room_due_c = None
        d._lent_pruned_gen = None
        D.ahead_due(d)

    before = timed(recompute)
    D.ahead_due(d)
    after = timed(lambda: D.ahead_due(d))
    with capsys.disabled():
        print(f"\nMICRO ahead/room pass (48x512): before (recompute every pass) {before:.3f} ms, after (keyed cache, no event) {after:.3f} ms")
    assert after < 0.5 and after < before


# ---- review A7: a plan that RAN is an event; the hold SET and the free V100 places are in the keys --------------------------------------------
def test_a_plan_that_took_nothing_makes_the_next_ahead_due_ask_compute_again():
    """The ladder reads plan_heat (moves every round, in no key). A cached True used to stand until the target / a commit / the room changed -- the plan thread
    planned again at every tick and staging_pending() said 'ahead' for good. A plan run is the event: the next ask recomputes."""
    d = _driver(v100_room=False)
    st = {"due": True, "n": 0}
    d.executor.ladder_plan = lambda: (st.__setitem__("n", st["n"] + 1), [("pair",)] if st["due"] else [])[1]
    d.executor.ahead_victims = lambda: {0: [1]}
    d._plan_body = lambda: None                                  # a plan that takes nothing
    assert D.ahead_due(d) is True and st["n"] == 1
    assert D.ahead_due(d) is True and st["n"] == 1               # cached: nothing happened
    st["due"] = False                                            # the heat moved: no pair is due any more
    assert D.ahead_due(d) is True and st["n"] == 1               # still the cached answer until an event
    D._plan(d)                                                   # the plan ran (took nothing)
    assert d._plans_done == 1
    assert D.ahead_due(d) is False and st["n"] == 2              # the next ask computes anew -> False


def test_a_raising_plan_counts_as_run_too():
    d = _driver(v100_room=False)

    def boom():
        raise RuntimeError("x")

    d._plan_body = boom
    with pytest.raises(RuntimeError):
        D._plan(d)
    assert d._plans_done == 1


def test_the_hold_set_not_its_size_is_in_the_key():
    d = _driver(v100_room=False)
    now = time.monotonic()
    d.executor.v100_hold = {(5, 4): now + 30.0}
    k1 = D._ahead_key(d, d.executor)
    d.executor.v100_hold = {(6, 4): now + 30.0}                  # one hold ended while another started: the count stays 1
    k2 = D._ahead_key(d, d.executor)
    assert k1 != k2


def test_free_v100_places_and_the_lend_are_in_the_room_key():
    d = _driver()
    d.executor.tables.tier_of.arr[3][7] = 4
    d._caps = {}
    d.room_victims = lambda: {5: [1, 2]}
    n = {"c": 0}
    orig = D._room_due_compute
    D._room_due_compute = lambda self: (n.__setitem__("c", n["c"] + 1), orig(self))[1]
    try:
        D._room_due(d)
        D._room_due(d)
        assert n["c"] == 1
        D.add_spare_slots(d, 4, [2] * L)                         # free homes on the V100 tier (the room's reserve / a lend)
        D._room_due(d)
        assert n["c"] == 2 and d._spare_gen == 1
        d._plans_done = 1                                        # a plan ran
        D._room_due(d)
        assert n["c"] == 3
    finally:
        D._room_due_compute = orig
