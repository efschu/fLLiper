# SPDX-License-Identifier: Apache-2.0
"""formhp-a2-sc-census-1108 (CPU only): the sc-census side job issues on EVENTS, never on the 20 ms window.

Before (Auflage A2): ``state_fn`` issued the next census once ``period_s``
(FLLIPER_FORMHP_STATECACHE_CENSUS_SIDE_MS, default 20 ms) had passed since the last issue -- while a decode that takes ~24 ms
per round kept the side thread counting nearly every round, a quiet host still re-counted every window with an unchanged answer.
Now: a new part (= one side wake through publish_state) only when the census answer can have changed -- the free list is a new
object or the allocator's census mark moved -- and the previous census has been counted. Pinned:
  (a) unchanged list + unchanged mark -> the SAME part object over any wall time (no wake without an event);
  (b) a new free-list object OR a moved census mark (list object unchanged) -> a new part, counted;
  (c) one in flight: while the previous census is uncounted the same part stands even when the list changed;
  (d) FLLIPER_FORMHP_SC_CENSUS_EVENTS=0 reaches the old window form again (window 0 ms = issue at every boundary);
  (e) each APPLIED census arms ONE delayed safety look (kick after_s=_CS_SAFETY_S on the worker), nothing else arms it, and the
      old mode arms nothing;
  (f) wakes/min + reads/min on the FEATURE-EFFECT line (wakes = counted censuses, reads = taken answers).
"""
from __future__ import annotations

import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.srt import formhp_statecache as S  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _Alloc:
    """Stand-in for MambaSlotAllocator: every change builds a new tensor and moves the census mark (like mamba.py)."""

    def __init__(self, ids):
        self.free_slots = torch.tensor(ids, dtype=torch.int64)
        self.drawn = 0
        self.evicted = 0

    def census_mark(self):
        return (int(self.drawn), 0, int(self.evicted))

    def draw_hot(self, n):
        self.free_slots = self.free_slots[n:]
        self.drawn += n

    def note_census(self, hot_free, cold_free, mark):
        self.bounds = (hot_free, cold_free)


class _SameListAlloc(_Alloc):
    """In-place flavour: the list OBJECT stays, only the counters move -- the mark half of the event must still fire."""


def _world(monkeypatch, ids=(1, 2, 3, 9, 10), hot=3, slots=16):
    S._STATE.clear()
    alloc = _Alloc(list(ids))
    S._STATE.update(allocator=alloc, hot=hot, slots=slots, counters={"hot_alloc": 0, "cold_active": 0, "probed": 0}, probes=[],
                    line_t=time.monotonic())
    monkeypatch.setattr(S, "_cs_record", lambda: object())
    monkeypatch.setattr(S, "_cs_count", lambda fs, hl, ev, cs: int((fs <= hl).sum()))
    sched = types.SimpleNamespace(running_batch=types.SimpleNamespace(reqs=[object()]), chunked_req=None, cur_batch=None,
                                  last_batch=None, tree_cache=None)
    return alloc, sched


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in (rs.ENV, S.ENV_CENSUS_SIDE, S.ENV_CENSUS_SIDE_MS, S.ENV_CENSUS_SIDE_EVENTS):
        monkeypatch.delenv(e, raising=False)
    rs.reset_for_tests()
    fe.reset_for_tests()
    S._STATE.clear()
    yield
    rs.reset_for_tests()
    fe.reset_for_tests()
    S._STATE.clear()


# ------------------------------------------------------------------------------------------------ (a) no event, no wake
def test_a_unchanged_list_issued_no_part_over_any_wall_time(monkeypatch):
    """Over more than the old 20 ms window: without an allocator change the SAME part stands -- publish_state sees no changed
    object, the side thread is never woken, and nothing is counted a second time."""
    monkeypatch.setenv(S.ENV_CENSUS_SIDE_MS, "5")          # the OLD form would issue again after only 5 ms
    alloc, sched = _world(monkeypatch)
    cs = S._cs(S._STATE)
    p1 = S._cs_state(sched)
    assert p1 is not None and cs["stats"]["issued"] == 1
    cs["done"] = p1                                         # the side thread counted it (the boundary may take the next)
    time.sleep(0.03)                                        # >> the old 5 ms window
    p2 = S._cs_state(sched)
    assert p2 is p1, "an unchanged free list must not issue a new census (no event -> no wake)"
    assert cs["stats"]["issued"] == 1


# ------------------------------------------------------------------------------------------------ (b) the change is the event
def test_b_new_list_object_is_the_event(monkeypatch):
    alloc, sched = _world(monkeypatch)
    cs = S._cs(S._STATE)
    p1 = S._cs_state(sched)
    cs["done"] = p1
    alloc.draw_hot(2)                                       # a draw: a new view + the mark moves
    p2 = S._cs_state(sched)
    assert p2 is not p1 and cs["stats"]["issued"] == 2
    assert p2[1] == p1[1] - 2                               # the part carries the shorter list
    assert p2[4] != p1[4]                                   # ... and the newer mark


def test_b_moved_mark_alone_is_the_event(monkeypatch):
    """An allocator that keeps the list object and only moves its counters is still covered (the mark half of the event)."""
    alloc, sched = _world(monkeypatch)
    cs = S._cs(S._STATE)
    p1 = S._cs_state(sched)
    cs["done"] = p1
    keep = alloc.free_slots
    alloc.drawn += 1                                        # counters move, list object stays
    p2 = S._cs_state(sched)
    assert p2 is not p1 and cs["stats"]["issued"] == 2
    assert p2[0] is keep


# ------------------------------------------------------------------------------------------------ (c) one in flight
def test_c_in_flight_part_stands_even_through_a_change(monkeypatch):
    alloc, sched = _world(monkeypatch)
    cs = S._cs(S._STATE)
    p1 = S._cs_state(sched)
    alloc.draw_hot(1)                                       # a change WHILE the census is still uncounted
    p2 = S._cs_state(sched)
    assert p2 is p1                                         # one in flight, as before
    assert cs["stats"]["issued"] == 1
    cs["done"] = p1
    assert S._cs_state(sched) is not p1                     # counted -> the change now issues


# ------------------------------------------------------------------------------------------------ (d) old mode reachable
def test_d_old_window_form_reachable_via_switch(monkeypatch):
    monkeypatch.setenv(S.ENV_CENSUS_SIDE_EVENTS, "0")
    monkeypatch.setenv(S.ENV_CENSUS_SIDE_MS, "0")           # window 0 ms: the old form issues at EVERY boundary
    alloc, sched = _world(monkeypatch)
    cs = S._cs(S._STATE)
    p1 = S._cs_state(sched)
    cs["done"] = p1
    p2 = S._cs_state(sched)                                 # unchanged list, but the window (0 ms) passed
    assert p2 is not p1 and cs["stats"]["issued"] == 2
    assert S.census_events_on() is False and S.census_events_on({}) is True


# ------------------------------------------------------------------------------------------------ (e) the safety look
class _Recorder:
    def __init__(self):
        self.calls = []

    def kick(self, name=None, after_s=None):
        self.calls.append((name, after_s))

    def stop(self):  # rs.reset_for_tests() in the teardown stops the standing worker
        pass


def test_e_applied_census_arms_one_delayed_look(monkeypatch):
    alloc, sched = _world(monkeypatch)
    rec = _Recorder()
    rs._W[0] = rec   # the module-level kick() finds the recorder on the worker slot
    cs = S._cs(S._STATE)
    S._cs_apply((2, 2, 1.0, alloc.census_mark()))           # one landed census
    assert rec.calls == [(S.CENSUS_SIDE_JOB, S._CS_SAFETY_S)]
    assert cs["stats"]["armed"] == 1
    S._cs_apply(None)                                       # nothing landed -> nothing armed
    assert len(rec.calls) == 1


def test_e_old_mode_arms_nothing(monkeypatch):
    monkeypatch.setenv(S.ENV_CENSUS_SIDE_EVENTS, "0")
    alloc, sched = _world(monkeypatch)
    rec = _Recorder()
    rs._W[0] = rec   # the module-level kick() finds the recorder on the worker slot
    S._cs_apply((2, 2, 1.0, alloc.census_mark()))
    assert rec.calls == []


# ------------------------------------------------------------------------------------------------ (f) wakes / reads counting
def test_f_wakes_count_work_only_and_taken_counts_reads(monkeypatch):
    alloc, sched = _world(monkeypatch, ids=(1, 2, 3, 9, 10), hot=3)
    cs = S._cs(S._STATE)
    cs["mode"] = "side"
    part = S._cs_state(sched)
    res = S._cs_tick(types.MappingProxyType({S.CENSUS_SIDE_JOB: part}))
    assert res[:2] == (3, 2) and cs["stats"]["wakes"] == 1       # one counted wake = one counted census
    assert S._cs_tick(types.MappingProxyType({S.CENSUS_SIDE_JOB: part})) is None
    assert cs["stats"]["wakes"] == 1                             # the guarded look did no work -> not a counted wake
    S._cs_apply(res)
    got = S._census_take_side(S._STATE)                          # the boundary takes the answer: one read
    assert got[:2] == (3, 2) and cs["stats"]["taken"] == 1


def test_f_feature_effect_line_names_wakes_and_reads_per_min(monkeypatch):
    alloc, sched = _world(monkeypatch, ids=(1, 2, 3, 9), hot=3)
    cs = S._cs(S._STATE)
    cs["mode"] = "side"
    part = S._cs_state(sched)
    res = S._cs_tick(types.MappingProxyType({S.CENSUS_SIDE_JOB: part}))
    S._cs_apply(res)
    S._census_take_side(S._STATE)
    S._census_side_effect(S._STATE, 0.01)                        # the effect call feeds the window counters
    f = fe._FEATURES.get(S.CENSUS_SIDE_FE)
    assert f is not None and f.verdict_fn is not None
    verdict, why, extra = S._census_fe_verdict(f, 60.0)          # one minute window -> the rates read directly
    assert verdict in ("OK", "AT_PHYSICS", "IMPL_GAP")
    assert "wakes_per_min=1.0 reads_per_min=1.0 issued=1 arms=" in extra
    assert "events=on" in extra
