# SPDX-License-Identifier: Apache-2.0
"""formhp-roundside-B3b-1105 H6 (CPU only): the room give-back's map-up runs on the map thread, the round boundary commits it.

230cv (boot_..._1105_102436, A3 spans): hand-back map-up ``set_rows`` 543.5 ms (19641 driver calls) and 429.5 ms =
``rt_handback`` max 463 ms on the scheduler thread; the side-thread empty_cache (A2c) costs 0.04-0.08 ms -- the time is the map-up itself.

Pinned:
  (1) phase 1 (the give-back's shrink) submits the saver work to the map thread and returns at once: no ``set_spans`` on the scheduler
      thread, ``k`` / ``rows_on`` / the readers' bound unchanged (no reader sees a row without pages);
  (2) phase 2 (``mapup_finish`` at the round boundary) commits: the end state equals the synchronous give-back (map, mirror, holder, rows,
      saver plans, readers' bound) -- bit-identical decisions; no driver call on the boundary; nothing waits for a running map-up;
  (3) while a map-up is in flight no grow / shrink edits the arena (refused, retried at the next tick);
  (4) a map-up that fails on the map thread rolls back there, commits nothing, and the rows stay lent and owed;
  (5) switch off / guard-row arenas = the synchronous path; mutant "map-up back in the path" -> red;
  (6) timing with a 200-ms saver: phase 1 and the commit stay in the low milliseconds of Python on the CPU box.
"""
from __future__ import annotations

import concurrent.futures
import os
import sys
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_kv_elastic_1026 as kt  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env():
    ke.set_boot_tokens(None)
    ke.install(None)
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


class ThreadSpans(kt.FakeSpans):
    """The saver: records the thread of every call, optional delay / gate / failure."""

    def __init__(self, delay_s=0.0, gate=None, fail_at=None):
        super().__init__()
        self.threads = []
        self.delay_s, self.gate, self.fail_at = delay_s, gate, fail_at
        self.applied = {}

    def set_spans(self, ptr, spans, now):
        self.threads.append(threading.current_thread().name)
        if self.gate is not None:
            assert self.gate.wait(10.0)
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail_at is not None and len(self.threads) == self.fail_at:
            return 2
        self.applied[int(ptr)] = tuple(spans)
        return super().set_spans(ptr, spans, now)


def _world(spans):
    w = kt._world()
    w.ex.arena.spans = spans
    notes = []
    w.ex.arena.on_rows = lambda rows: notes.append(dict(rows))
    w.notes = notes
    w.spans2 = spans
    return w


@pytest.fixture
def mapthread(monkeypatch):
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdflip-lend-map")
    monkeypatch.setattr(ke, "_mapup_executor", lambda: ex)
    yield ex
    ex.shutdown(wait=True)


def _lend(w):
    w.ex.transient = 400
    w.ex.grow(1000)
    w.ex.transient = 0
    w.spans2.threads.clear()
    w.notes.clear()


def _state(w):
    return (np.array(w.mirror.tier_of).tolist(), np.array(w.mirror.slot_of).tolist(), {l: dict(h) for l, h in w.ex.holder.items()},
            w.ex.k, w.ex.tokens, w.ex.arena.rows_on, dict(w.spans2.applied), w.notes[-1] if w.notes else None)


def _wait(fut):
    concurrent.futures.wait([fut], timeout=10.0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# (1) + (2)
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_give_back_maps_up_on_the_map_thread_and_commits_at_the_boundary(mapthread, monkeypatch):
    a, b = _world(ThreadSpans()), _world(ThreadSpans())
    _lend(a)
    _lend(b)
    k_lent, rows_lent = a.ex.k, a.ex.arena.rows_on
    ch = a.ex.shrink(1000)                                           # phase 1
    assert "map-up=map-thread" in ch.note
    assert a.ex.k == k_lent and a.ex.arena.rows_on == rows_lent      # nothing committed yet
    assert not a.notes                                                # the readers' bound did not rise
    _wait(a.ex._mapup["fut"])
    assert a.spans2.threads and all(t.startswith("pdflip-lend-map") for t in a.spans2.threads), a.spans2.threads
    n_calls = len(a.spans2.threads)
    done = a.ex.mapup_finish()                                        # phase 2 at the round boundary
    assert done is ch and len(a.spans2.threads) == n_calls           # no saver call on the boundary
    monkeypatch.setattr(ke, "mapup_async_on", lambda: False)
    b.ex.shrink(1000)                                                 # the synchronous give-back
    assert _state(a) == _state(b)
    assert a.notes[-1] == b.notes[-1] and a.ex.k == 6


def test_the_boundary_never_waits_for_a_running_map_up(mapthread):
    gate = threading.Event()
    a = _world(ThreadSpans())
    _lend(a)
    a.spans2.gate = gate
    a.ex.shrink(1000)
    t0 = time.perf_counter()
    assert a.ex.mapup_finish() is None                                # still mapping: nothing, no wait
    assert time.perf_counter() - t0 < 0.05
    gate.set()
    _wait(a.ex._mapup["fut"])
    assert a.ex.mapup_finish() is not None and a.ex.k == 6


# ---------------------------------------------------------------------------------------------------------------------------------------
# (3) + (4)
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_no_arena_change_beside_a_map_up_in_flight(mapthread):
    gate = threading.Event()
    a = _world(ThreadSpans())
    _lend(a)
    a.spans2.gate = gate
    a.ex.shrink(1000)
    with pytest.raises(ke.ElasticRefused, match="map-up"):
        a.ex.grow(1000)
    with pytest.raises(ke.ElasticRefused, match="map-up"):
        a.ex.shrink(1000)
    gate.set()
    _wait(a.ex._mapup["fut"])
    a.ex.mapup_finish()
    a.ex.transient = 400
    a.ex.grow(1000)                                                   # after the commit: as before


def test_a_failed_map_up_commits_nothing_and_stays_owed(mapthread):
    a = _world(ThreadSpans())
    _lend(a)
    a.spans2.fail_at = 2                                              # the second allocation fails on the map thread
    k_lent, t0 = a.ex.k, int(a.ex.transient)
    a.ex.shrink(1000)
    _wait(a.ex._mapup["fut"])
    assert a.ex.mapup_finish() is None
    assert a.ex.k == k_lent and a.ex.arena.rows_on == k_lent and not a.notes
    assert int(a.ex.transient) > t0 and a.ex.room_owed is True and ke.MAPUP_STATS["failed"] >= 1


# ---------------------------------------------------------------------------------------------------------------------------------------
# (5) switch, guards, mutant
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_switch_off_and_guard_arenas_stay_synchronous(mapthread, monkeypatch):
    a = _world(ThreadSpans())
    _lend(a)
    monkeypatch.setenv("FLLIPER_FORMHP_MAPUP_ASYNC", "0")
    ch = a.ex.shrink(1000)
    assert "map-up=map-thread" not in ch.note and a.ex.k == 6
    assert all(not t.startswith("pdflip-lend-map") for t in a.spans2.threads)
    monkeypatch.delenv("FLLIPER_FORMHP_MAPUP_ASYNC")
    b = _world(ThreadSpans())
    _lend(b)
    monkeypatch.setattr(b.ex.arena, "has_guards", lambda: True)
    assert "map-up=map-thread" not in b.ex.shrink(1000).note


def _on_map_thread_only(a):
    _lend(a)
    a.ex.shrink(1000)
    m = a.ex.__dict__.get("_mapup")
    if m is not None:
        _wait(m["fut"])
        a.ex.mapup_finish()
    assert a.spans2.threads and all(t.startswith("pdflip-lend-map") for t in a.spans2.threads), a.spans2.threads


def test_mutant_map_up_back_in_the_round_path_goes_red(mapthread, monkeypatch):
    _on_map_thread_only(_world(ThreadSpans()))                        # green
    monkeypatch.setattr(ke.HostKvElastic, "_mapup_async_ok", lambda self: False)   # mutant
    with pytest.raises(AssertionError):
        _on_map_thread_only(_world(ThreadSpans()))


# ---------------------------------------------------------------------------------------------------------------------------------------
# (6) timing
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_the_round_side_costs_milliseconds_with_a_slow_saver(mapthread):
    a = _world(ThreadSpans(delay_s=0.1))                              # 2 allocations x 100 ms = the 200 ms of driver work
    _lend(a)
    t0 = time.perf_counter()
    a.ex.shrink(1000)
    phase1 = (time.perf_counter() - t0) * 1e3
    _wait(a.ex._mapup["fut"])
    t1 = time.perf_counter()
    a.ex.mapup_finish()
    commit = (time.perf_counter() - t1) * 1e3
    print(f"phase1_ms={phase1:.3f} commit_ms={commit:.3f} map_thread_ms={ke.MAPUP_STATS['map_ms']:.1f}")
    assert phase1 < 20.0 and commit < 20.0, (phase1, commit)
    assert ke.MAPUP_STATS["map_ms"] >= 150.0


def test_on_line_and_feature_effect(mapthread, monkeypatch, caplog):
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_side_elastic as se

    fe.reset_for_tests()
    se._reset_for_tests()
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    monkeypatch.setitem(ke.MAPUP_STATS, "said", 0)
    se.mapup_effect()                                                 # the earlier tests' map-ups go into the previous window ...
    fe.reset_for_tests()                                              # ... which is dropped here
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    a = _world(ThreadSpans())
    _lend(a)
    with caplog.at_level("INFO"):
        a.ex.shrink(1000)
    assert any("MAPUP-ASYNC ON" in r.message for r in caplog.records)
    _wait(a.ex._mapup["fut"])
    a.ex.mapup_finish()
    se.mapup_effect()
    t["now"] = 60.0
    ln = [x for x in fe.tick() if "name=mapup_side" in x][0]
    print(ln)
    assert "mapups=1" in ln and "rows_map_side_ms=" in ln and "round_path_ms_per_mapup=" in ln, ln
    fe.reset_for_tests()
