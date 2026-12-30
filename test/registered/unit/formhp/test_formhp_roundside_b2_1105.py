# SPDX-License-Identifier: Apache-2.0
"""formhp-roundside-B2-1105 (CPU only): the grow's layer plans and the room RAM copy's adoption as side jobs.

Pinned:
  (1) eplan: the plans the side thread computes from the boundary snapshot are IDENTICAL to the plans the round path computes (same inputs);
      a grow with the side-installed cache is identical to a grow that plans itself (hits); the round path never plans while the job runs
      (mutant "job back in the path" -> red); switch off = plan on the round path;
  (2) rpump: the store half on the side thread + the claim half at the boundary == the round path's adoption (holder claims, counts); the
      round path never adopts an item the side has in hand (no double ``_adopt_row``); the job's end waits for no side batch (deferred);
      switch off = slices on the round path;
  (3) the boundary's apply functions make no device call.
"""
from __future__ import annotations

import os
import sys
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_kv_elastic_1026 as kt  # noqa: E402
import test_formhp_roomcopy_1030 as rct  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_room_copy as rcm  # noqa: E402
from flliper.srt import formhp_side_elastic as se  # noqa: E402
from flliper.srt import formhp_side_mem as sm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ke, "ahead_sync_max", lambda: 0)
    monkeypatch.setattr(ke, "ladder_wait_s", lambda: 3.0)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 0.0)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_RAM_COPY", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_ROOM_RAM_COPY_MIB", raising=False)
    monkeypatch.setenv(rcm.LANES_ENV, "1")
    rcm.reset_rate()
    sm._reset_for_tests()
    se._reset_for_tests()
    yield
    sm._reset_for_tests()
    se._reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)


def _worker(ex):
    """The local stand-in as formhp_side_mem installs it (no thread: the test steps it), with the two B2 jobs."""
    w = sm.LocalSideWorker()
    w.running = lambda: True
    sm._W.update({"w": w, "local": True})
    assert se.install(ex)
    return w


def _target(w, tokens):
    k = w.ex.k_for(tokens)
    w.ex._ahead = {"k": int(k), "victims": {}, "standing": False, "urgent": True, "t_set": 1000.0, "why": "test", "t_ready": None,
                   "ladder_since": {}, "next_scan": 0.0, "urgent_until": 0.0}


def _cache_key(cache):
    return {l: (e["k_l"], e["sig"], e["holder"], e["budget"], e["m"], e["order"], e["plan"].demote, e["plan"].convert, e["plan"].move,
                e["plan"].short, e["plan"].diag, e["plan"].order_used) for l, e in cache.items()}


def _snap(w):
    return (np.array(w.mirror.tier_of).tolist(), np.array(w.mirror.slot_of).tolist(), np.array(w.mirror.cpu_row).tolist(),
            [p.tolist() for p in w.pub], {l: dict(h) for l, h in w.ex.holder.items()}, w.ex.k)


# ---------------------------------------------------------------------------------------------------------------------------------------
# (1) eplan
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_side_plans_equal_round_path_plans(monkeypatch):
    monkeypatch.setattr(ke, "ahead_on", lambda: False)
    a, b = kt._world(), kt._world()
    for x in (a, b):
        x.ex.clock = lambda: 1000.0
        _target(x, 7000)
    assert a.ex.plan_ahead(now=1000.0).startswith("plans")          # round path
    w = _worker(b.ex)
    assert "offered to the side thread" in se.offer_plan(b.ex, now=1000.0)
    assert not b.ex.__dict__.get("_plan_cache")                     # nothing planned on the round path
    w.step()
    w.apply_ready()                                                 # the boundary installs
    assert _cache_key(a.ex._plan_cache) == _cache_key(b.ex._plan_cache)


def test_grow_with_the_side_cache_is_identical_to_planning_itself(monkeypatch):
    monkeypatch.setattr(ke, "ahead_on", lambda: False)
    a, b = kt._world(), kt._world()
    a.ex.clock = b.ex.clock = (lambda: 1000.0)
    _target(a, 7000)
    w = _worker(a.ex)
    se.offer_plan(a.ex, now=1000.0)
    w.step()
    w.apply_ready()
    ca, cb = a.ex.grow(7000), b.ex.grow(7000)
    assert "plan_cache=hit:2,miss:0" in ca.note, ca.note
    assert _snap(a) == _snap(b)
    assert (ca.demoted, ca.moved, ca.standby, ca.converted) == (cb.demoted, cb.moved, cb.standby, cb.converted)


def test_a_changed_input_after_the_snapshot_misses_and_stays_identical(monkeypatch):
    monkeypatch.setattr(ke, "ahead_on", lambda: False)
    a, b = kt._world(), kt._world()
    a.ex.clock = b.ex.clock = (lambda: 1000.0)
    _target(a, 7000)
    w = _worker(a.ex)
    se.offer_plan(a.ex, now=1000.0)
    for x in (a, b):                                                # after the snapshot: the coldest victim's copy goes
        x.ex.holder[0].pop(4, None)
    w.step()
    w.apply_ready()
    ca, cb = a.ex.grow(7000), b.ex.grow(7000)
    assert "miss:1" in ca.note, ca.note
    assert _snap(a) == _snap(b)


def _round_thread_plans(monkeypatch, w_ex):
    seen = []
    real = ke.plan_compute

    def spy(*a, **k):
        seen.append(threading.current_thread().name)
        return real(*a, **k)

    monkeypatch.setattr(ke, "plan_compute", spy)
    se.offer_plan(w_ex, now=1000.0)
    return seen


def test_mutant_plan_back_in_the_round_path_goes_red(monkeypatch):
    monkeypatch.setattr(ke, "ahead_on", lambda: False)
    a = kt._world()
    a.ex.clock = lambda: 1000.0
    _target(a, 7000)
    _worker(a.ex)
    assert _round_thread_plans(monkeypatch, a.ex) == []             # green: nothing planned on the calling (round) thread
    a.ex._plan_ahead_t = -1e18
    monkeypatch.setattr(se, "eplan_running", lambda: False)         # mutant: the job back in the path
    with pytest.raises(AssertionError):
        assert _round_thread_plans(monkeypatch, a.ex) == []


def test_eplan_switch_off_plans_on_the_round_path(monkeypatch):
    monkeypatch.setattr(ke, "ahead_on", lambda: False)
    monkeypatch.setenv("FLLIPER_FORMHP_SIDE_EPLAN", "0")
    a = kt._world()
    a.ex.clock = lambda: 1000.0
    _target(a, 7000)
    _worker(a.ex)
    assert se.offer_plan(a.ex, now=1000.0).startswith("plans k=") and a.ex._plan_cache


# ---------------------------------------------------------------------------------------------------------------------------------------
# (2) rpump
# ---------------------------------------------------------------------------------------------------------------------------------------
def _rc_world(monkeypatch):
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    w = rct._world()                                                # background=False: the job runs inline and finishes in pump()
    return w


def _started_job(w, hold_finish=True):
    """A finished-but-not-adopted job (as the side would see it before the round path's end handling)."""
    w.rc.background = False
    real = w.rc._finish_job
    w.rc._finish_job = (lambda job: (job.__setitem__("ms", 1.0)) if hold_finish else real(job))
    got = w.rc.pump()
    if got == "scan offered":  # formhp-roundside-B4-1105: with the side worker the scan + start run as the rscan job
        sw = sm._W["w"]
        sw.step()
        sw.apply_ready()
        sw._next.clear()  # the jobs' periods start afresh: the test's own step runs them at once
        got = "started" if w.rc.job is not None else got
    assert got == "started"
    return w.rc.job


def test_side_store_half_plus_boundary_claims_equal_the_round_path(monkeypatch):
    a, b = _rc_world(monkeypatch), _rc_world(monkeypatch)
    ja, jb = _started_job(a), _started_job(b)
    assert len(ja["done"]) == len(jb["done"]) > 0
    # a: the round path adopts everything
    a.rc._adopt_items(ja, None)
    # b: the side thread's store half, the boundary's claim half
    se._STATE["ex"] = b.ex
    out = se._rpump_tick(None)
    assert out and out["n"] == len(jb["done"])
    se._rpump_apply(out)
    assert {l: dict(h) for l, h in a.ex.holder.items()} == {l: dict(h) for l, h in b.ex.holder.items()}
    assert sorted(a.store.adopted) == sorted(b.store.adopted)
    assert a.rc.counters["rows"] == b.rc.counters["rows"] and ja["adopted_i"] == jb["adopted_i"]


def test_round_path_never_adopts_an_item_the_side_has_in_hand(monkeypatch):
    b = _rc_world(monkeypatch)
    jb = _started_job(b)
    se._STATE["ex"] = b.ex
    out = se._rpump_tick(None)                                      # store half done, claims pending
    n_store = len(b.store.adopted)
    b.rc._adopt_items(jb, None)                                     # the round path at its own call: only claims, no second store write
    assert len(b.store.adopted) == n_store and jb["adopted_i"] == len(jb["done"])
    assert se._rpump_apply(out) is None and b.rc.side_apply(out) == 0   # the claims were taken already: nothing twice


def test_the_round_side_never_waits_for_a_side_batch(monkeypatch):
    b = _rc_world(monkeypatch)
    jb = _started_job(b)
    jb["finished"].set()
    assert jb["side_lock"].acquire()                                # the side thread inside a batch
    try:
        assert b.rc._adopt_items(jb, 5.0) == 0                      # a slice: deferred, no wait
        assert b.rc.pump() == "running"                             # the job's end: deferred, no wait
        assert b.rc.side_apply({"job": jb, "n": 1}) == 0
    finally:
        jb["side_lock"].release()
    b.rc.pump()
    assert b.rc.job is None                                         # ended at the next boundary


def test_rpump_switch_off_slices_on_the_round_path(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SIDE_RPUMP", "0")
    b = _rc_world(monkeypatch)
    _worker(b.ex)
    assert not rcm.side_pump_active() and not se.rpump_running()


# ---------------------------------------------------------------------------------------------------------------------------------------
# (3) the boundary makes no device call
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_the_boundary_applies_make_no_device_call(monkeypatch):
    monkeypatch.setattr(ke, "ahead_on", lambda: False)
    a = _rc_world(monkeypatch)
    _target(a, 7000)
    w = _worker(a.ex)
    a.ex.clock = lambda: 1000.0
    _started_job(a)
    se.offer_plan(a.ex, now=1000.0)
    w.step()

    def boom(*a_, **k_):
        raise AssertionError("device call at the round boundary")

    for n in ("synchronize", "empty_cache", "mem_get_info"):
        monkeypatch.setattr(torch.cuda, n, boom)
    assert w.apply_ready() >= 1
    assert a.ex._plan_cache and se.STATS["claimed"] > 0


def test_feature_effect_and_on_line(monkeypatch, caplog):
    from flliper.srt import feature_effect as fe

    monkeypatch.setattr(ke, "ahead_on", lambda: False)
    fe.reset_for_tests()
    t = {"now": 0.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    a = kt._world()
    a.ex.clock = lambda: 1000.0
    _target(a, 7000)
    with caplog.at_level("INFO"):
        w = _worker(a.ex)
    assert any("FORMHP-SIDE-ELASTIC ON" in r.message for r in caplog.records)
    se.offer_plan(a.ex, now=1000.0)
    w.step()
    w.apply_ready()
    se.effect()
    t["now"] = 120.0
    lines = [ln for ln in fe.tick() if "name=side_elastic" in ln]
    assert lines and "plans_side=1" in lines[0] and "saved_round_ms=" in lines[0], lines
    fe.reset_for_tests()


def test_busy_rows_in_the_snapshot_are_planned_around_and_hit(monkeypatch):
    """A copy job's busy row is part of the side plan's inputs: the hit plan avoids it exactly as the grow's own plan (mutant: the side
    plan ignores busy rows -> it flips onto the busy row -> red)."""
    monkeypatch.setattr(ke, "ahead_on", lambda: False)
    a, b = kt._world(), kt._world()
    a.ex.clock = b.ex.clock = (lambda: 1000.0)
    for x in (a, b):
        x.ex._copy_busy_rows = (lambda: {0: {8}})                    # expert 5's copy row is being written by a running copy
    _target(a, 7000)
    w = _worker(a.ex)
    se.offer_plan(a.ex, now=1000.0)
    w.step()
    w.apply_ready()
    ca, cb = a.ex.grow(7000), b.ex.grow(7000)
    assert "plan_cache=hit:2,miss:0" in ca.note, ca.note
    assert _snap(a) == _snap(b)
    assert all(int(a.mirror.cpu_row[0][e]) != 8 for e in range(12) if int(a.mirror.tier_of[0][e]) == kt.C)


def test_round_path_pump_does_not_adopt_while_the_side_job_runs(monkeypatch):
    """Mutant 'rpump back in the path' (slices on the round path beside the side job) -> red."""
    b = _rc_world(monkeypatch)
    _worker(b.ex)
    jb = _started_job(b)
    assert rcm.side_pump_active()
    assert b.rc.pump() == "running"
    assert jb.get("adopted_i", 0) == 0 and not b.store.adopted        # the round path adopted nothing: the side job does it
