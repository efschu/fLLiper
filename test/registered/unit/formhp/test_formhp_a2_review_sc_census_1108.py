# SPDX-License-Identifier: Apache-2.0
"""formhp-a2-review-1108 (CPU only): review fixes on formhp-a2-sc-census-1108.

F1 (lost wake, cold direction): the census also feeds the idle RECLAIM (leak estimate -> reclaim, gated by an idle round and the
reclaim interval). In the event form no further census lands while the free list stands still -- a reclaim held at the moment
the last census landed (a round still in flight, or inside the interval) was lost until the next allocator change. Now the held
reclaim keeps the census answer and is re-asked from it while the list is unchanged (same object, same mark, nothing in flight).
Pinned:
  (a) held by a busy round -> the next idle tick reclaims without a new census;
  (b) held by the reclaim interval -> reclaimed at the first idle tick past it, not before;
  (c) a moved free list never re-uses the stale answer (its own census decides);
  (d) the old window form (FLLIPER_FORMHP_SC_CENSUS_EVENTS=0) keeps no wait (old path);
  (e) one safety arm stands at a time; the old form arms nothing (non-vacuous: the census state exists).
"""
from __future__ import annotations

import os
import sys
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
    def __init__(self, ids):
        self.free_slots = torch.tensor(ids, dtype=torch.int64)
        self.drawn = 0

    def census_mark(self):
        return (int(self.drawn), 0, 0)

    def free(self, ids):
        self.free_slots = torch.cat((self.free_slots, torch.tensor(ids, dtype=torch.int64)))

    def note_census(self, hot_free, cold_free, mark):
        pass


class _Recorder:
    def __init__(self):
        self.calls = []

    def kick(self, name=None, after_s=None):
        self.calls.append((name, after_s))

    def stop(self):
        pass


BUSY = types.SimpleNamespace(running_batch=types.SimpleNamespace(reqs=[object()]), chunked_req=None, cur_batch=None, last_batch=None)
IDLE = types.SimpleNamespace(running_batch=None, chunked_req=None, cur_batch=None, last_batch=None)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for e in (rs.ENV, S.ENV_CENSUS_SIDE, S.ENV_CENSUS_SIDE_MS, S.ENV_CENSUS_SIDE_EVENTS, S.ENV_RECLAIM):
        monkeypatch.delenv(e, raising=False)
    rs.reset_for_tests()
    fe.reset_for_tests()
    S._STATE.clear()
    yield
    rs.reset_for_tests()
    fe.reset_for_tests()
    S._STATE.clear()


def _world(monkeypatch, ids=(9, 10), hot=3):
    """hot ids 1..3 all held (free list has only host-RAM ids 9, 10): the census says hot_free=0, a leak once fewer than 3
    requests are active."""
    alloc = _Alloc(list(ids))
    S._STATE.update(allocator=alloc, hot=hot, slots=16, counters={"hot_alloc": 0, "cold_active": 0, "probed": 0}, probes=[],
                    line_t=1e18)
    monkeypatch.setattr(S, "_cs_record", lambda: object())
    monkeypatch.setattr(S, "_cs_count", lambda fs, hl, ev, cs: int((fs <= hl).sum()))
    monkeypatch.setattr(S, "_census_side_active", lambda st: True)
    monkeypatch.setattr(S, "_census_side_effect", lambda st, ms: None)
    calls = []
    monkeypatch.setattr(S, "reclaim", lambda sched, now=None, cause="": calls.append((now, cause)) or (0, 0))
    cs = S._cs(S._STATE)
    return alloc, cs, calls


def _land_census(sched):
    """One boundary issues (if the list moved), the side counts, the next boundary applies -- the tick takes it afterwards."""
    part = S._cs_state(sched)
    res = S._cs_tick(types.MappingProxyType({S.CENSUS_SIDE_JOB: part}))
    S._cs_apply(res)
    return part


def test_a_reclaim_held_by_a_busy_round_runs_at_the_next_idle_tick(monkeypatch):
    alloc, cs, calls = _world(monkeypatch)
    _land_census(BUSY)
    S.tick(BUSY, now=100.0)                  # census lands while a round is in flight: leak 2, reclaim held
    assert calls == [] and S._STATE["leak_est"] == 2
    assert S._cs_state(IDLE) is cs["part"]   # the list stands still: no new census is issued (the event form)
    S.tick(IDLE, now=100.05)                 # the round ended -- no census lands, the held reclaim asks the standing answer
    assert len(calls) == 1, "a reclaim held at the last census must not wait for the next allocator change"
    assert S._STATE["reclaim_wait"] is None
    S.tick(IDLE, now=103.0)                  # it ran: no cadence from the wait itself
    assert len(calls) == 1


def test_b_reclaim_held_by_the_interval_runs_once_past_it(monkeypatch):
    alloc, cs, calls = _world(monkeypatch)
    _land_census(IDLE)
    S.tick(IDLE, now=100.0)                  # idle, leak 3: reclaims at once
    assert len(calls) == 1
    alloc.free([11])                         # the list moves (a host-RAM id back): a new census
    _land_census(IDLE)
    S.tick(IDLE, now=101.0)                  # inside the 2 s interval: held
    assert len(calls) == 1 and S._STATE["reclaim_wait"] is not None
    S.tick(IDLE, now=101.5)
    assert len(calls) == 1                   # still inside
    S.tick(IDLE, now=102.1)                  # the interval ended: the held reclaim runs from the standing answer
    assert len(calls) == 2


def test_c_a_moved_list_never_reuses_the_stale_answer(monkeypatch):
    alloc, cs, calls = _world(monkeypatch)
    _land_census(BUSY)
    S.tick(BUSY, now=100.0)
    assert S._STATE["reclaim_wait"] is not None
    alloc.free([1, 2, 3])                    # the hot ids came back: the stale answer (hot_free=0) would be wrong
    S.tick(IDLE, now=100.05)
    assert calls == [] and S._STATE["reclaim_wait"] is None
    _land_census(IDLE)                       # its own census: hot_free=3, no leak
    S.tick(IDLE, now=100.1)
    assert calls == [] and S._STATE["leak_est"] <= 0


def test_d_old_window_form_keeps_no_wait(monkeypatch):
    monkeypatch.setenv(S.ENV_CENSUS_SIDE_EVENTS, "0")
    alloc, cs, calls = _world(monkeypatch)
    assert cs["events"] is False
    _land_census(BUSY)
    S.tick(BUSY, now=100.0)
    assert S._STATE.get("reclaim_wait") is None
    S.tick(IDLE, now=100.05)
    assert calls == []                       # the old form waits for its next windowed census, as before


def test_e_one_safety_arm_at_a_time_and_none_in_the_old_form(monkeypatch):
    alloc, cs, calls = _world(monkeypatch)
    rec = _Recorder()
    rs._W[0] = rec
    S._cs_apply((0, 2, 1.0, alloc.census_mark()))
    S._cs_apply((0, 2, 1.1, alloc.census_mark()))   # lands inside the standing arm: no second kick (no second side wake)
    assert rec.calls == [(S.CENSUS_SIDE_JOB, S._CS_SAFETY_S)]
    cs["arm_due"] = 0.0                               # the arm fired
    S._cs_apply((0, 2, 1.2, alloc.census_mark()))
    assert len(rec.calls) == 2


def test_e_old_form_arms_nothing_with_the_census_state_present(monkeypatch):
    monkeypatch.setenv(S.ENV_CENSUS_SIDE_EVENTS, "0")
    alloc, cs, calls = _world(monkeypatch)
    rec = _Recorder()
    rs._W[0] = rec
    assert S._STATE.get("cs") is cs
    S._cs_apply((0, 2, 1.0, alloc.census_mark()))
    assert rec.calls == []


def test_f_a_free_alone_is_the_event(monkeypatch):
    """MambaSlotAllocator.free builds a NEW list (torch.cat) but moves no census mark (frees are not counted): the list identity is
    the only event of a free. Without it the census after a request's end never comes (bounds stay low, the leak goes unseen)."""
    alloc, cs, calls = _world(monkeypatch)
    p1 = _land_census(IDLE)
    mark = alloc.census_mark()
    alloc.free([1])
    assert alloc.census_mark() == mark
    p2 = S._cs_state(IDLE)
    assert p2 is not p1 and cs["stats"]["issued"] == 2
