# SPDX-License-Identifier: Apache-2.0
"""formhp-fillgrow-1112 (decision (B), admission stall): queued requests waited 24-64 s at free seats in boot B2 (20a05b29fc_1112_205138, ``FORMHP-KVELASTIC waiting rid=... waited_s=64.1
why=FORMHP-KVELASTIC: the fill thread is finishing a batch (a grow waits for it)``; hf7d6 318cbebc53: 36 s).

Cause at the source (log): the grow's ``_fill_settle`` asks an in-flight fill to stop and refuses the grow at once (R(d): the scheduler thread is never held for the batch);
the thread ends in milliseconds and the tick settles the job -- and ``_fill_owed("fill-stopped")`` fires the owed-rows event, which STARTS A NEW fill job (32-80 of 3745 experts issued in 2 ticks)
before the grow's retry gets its turn; the retry finds a fresh job in flight and is refused again: 38 jobs started and stopped in 10 s, 10 grows in 90 s. A grow that the fill refused now holds
the fill from starting a NEW job until its retry has passed the settle (``_fill_grow_hold``: bounded by FILL_GROW_HOLD_S, FLLIPER_FORMHP_FILL_GROW_HOLD).

CPU only, plain pytest, never -n."""

from __future__ import annotations

import importlib.util
import os
import threading
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_fg_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")
RD = _sibling("test_formhp_rd_1111")


class _Boom(RuntimeError):
    """fill_mover was reached: the fill went on to START a job."""


_ARMED = [False]


@pytest.fixture(autouse=True)
def _mover(monkeypatch):
    """``fill_mover`` is what a fill START reaches in ``fill_free``; the grow's own planning asks it too (a None answer = no mover): it raises only once the test arms it."""
    monkeypatch.delenv("FLLIPER_FORMHP_FILL_GROW_HOLD", raising=False)
    _ARMED[0] = False
    real = ke.fill_mover

    def _reached(store):
        if _ARMED[0]:
            raise _Boom("fill_mover")
        return real(store)

    monkeypatch.setattr(ke, "fill_mover", _reached)


def _grow_refused_by_the_fill(w, delay=2.0):
    """The 20:59 situation: a fill job in flight (its thread inside a batch), a KV grow that demotes -- refused at once."""
    job, th = RD._fill_job(w.ex, delay)
    with pytest.raises(ke.ElasticRefused, match="finishing a batch"):
        w.ex.grow(7000)
    _ARMED[0] = True       # from here on a call that reaches the mover is a fill START
    return job, th


def _finish(job, th):
    job["_release"].set()
    th.join(3.0)


def test_a_grow_refused_by_the_fill_holds_the_fill_from_starting_a_new_job():
    w = KV._world()
    ex = w.ex
    job, th = _grow_refused_by_the_fill(w)
    try:
        assert ex.counters["fill_grow_hold_set"] == 1 and ex._fill_grow_hold() is True
        _finish(job, th)
        ex._fill_job = None                 # the tick settled the stopped job ...
        ex._want_fill = True                # ... and the rows are owed again (the owed-rows event of ``_fill_owed("fill-stopped")``)
        assert ex.fill_free() is None       # fill_free returns at the hold: it never reaches ``fill_mover`` (the start)
        assert ex._fill_job is None and ex.counters["fill_held_for_grow"] >= 1
    finally:
        _finish(job, th)


def test_the_retry_of_the_grow_finds_no_fresh_job_passes_and_releases_the_fill():
    w = KV._world()
    ex = w.ex
    job, th = _grow_refused_by_the_fill(w)
    try:
        _finish(job, th)
        ex._fill_job = None
        ex._want_fill = True
        assert ex.fill_free() is None and ex._fill_job is None        # the owed start is held: no job between the two tries of the grow
        _ARMED[0] = False
        ch = ex.grow(7000)                                            # the retry: nothing in flight, it passes
        _ARMED[0] = True
        assert ch.k_to == 3 and ex.k == 3
        assert ex._fill_grow_hold() is False and "_fill_grow_hold_t" not in ex.__dict__
        with pytest.raises(_Boom):                                    # and the fill starts again (it reaches the mover)
            ex.fill_free()
    finally:
        _finish(job, th)


def test_without_the_hold_the_fill_restarts_between_the_two_tries_the_forbidden_state(monkeypatch):
    """The mutant is the switch: the owed start reaches the mover (a NEW job) while the grow still waits for its retry -- the loop of B2."""
    monkeypatch.setenv("FLLIPER_FORMHP_FILL_GROW_HOLD", "0")
    w = KV._world()
    ex = w.ex
    job, th = _grow_refused_by_the_fill(w)
    try:
        assert "fill_grow_hold_set" not in ex.counters and ex._fill_grow_hold() is False
        _finish(job, th)
        ex._fill_job = None
        ex._want_fill = True
        with pytest.raises(_Boom):
            ex.fill_free()
    finally:
        _finish(job, th)


def test_the_hold_is_bounded_a_grow_that_stays_refused_for_another_reason_lets_the_fill_run():
    w = KV._world()
    ex = w.ex
    t = [100.0]
    ex.clock = lambda: t[0]
    job, th = _grow_refused_by_the_fill(w)
    try:
        _finish(job, th)
        ex._fill_job = None
        ex._want_fill = True
        t[0] += ke.FILL_GROW_HOLD_S - 0.5
        assert ex.fill_free() is None                                 # still held
        t[0] += 1.0
        with pytest.raises(_Boom):                                    # expired: the fill starts, the hold is gone
            ex.fill_free()
        assert ex.counters["fill_grow_hold_expired"] == 1 and "_fill_grow_hold_t" not in ex.__dict__
    finally:
        _finish(job, th)


def test_a_held_owed_start_asks_for_no_safe_point():
    """``_step_waited`` (the RUN's readiness for an owed start) answers False while the start is held: no safe point is requested for a step that would return at once."""
    w = KV._world()
    ex = w.ex
    ex._owed_pending = "fill-stopped"
    ex._want_fill = True
    ex._fill_job = None
    ex._fill_grow_hold_t = float(ex.clock())
    assert ex._step_waited() is False
    ex.__dict__.pop("_fill_grow_hold_t")
    assert ex._step_waited() is True                                  # without the hold the owed start is served at the RUN's iteration (as before)


def test_a_job_in_flight_under_the_hold_is_stopped_not_left_running():
    w = KV._world()
    ex = w.ex
    ex._fill_grow_hold_t = float(ex.clock())
    job, th = RD._fill_job(ex, 2.0)
    try:
        why = ex._fill_held_for_room()
        assert why and "KV grow" in why and job["stop"].is_set()      # the held fill asks the running job to stop (non-blocking: R(d))
        assert not job["finished"].is_set()                           # ... and does not wait for it
    finally:
        _finish(job, th)


def test_source_pins():
    src = open(ke.__file__, encoding="utf-8").read()
    assert "self._fill_grow_hold_begin(str(stop))" in src and 'self._fill_grow_hold_end("released by the grow")' in src
    assert "if self._fill_grow_hold(now):" in src


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# review of 71e9e6a94c: (1) the hold is visible in the log (one line per episode), (2) the REAL settle path
# ---------------------------------------------------------------------------------------------------------------------------------------------------
class _Lane:
    cuda = False

    def record(self):
        return None

    def order_after(self, ev):
        pass


def _job_with_lane(ex, delay=2.0):
    job, th = RD._fill_job(ex, delay)
    job.update(lane=_Lane(), ev=None, batches=[], pos=0, n_cells=0, ticks=0, issue_ms=0.0)
    return job, th


@pytest.mark.parametrize("hold", ["1", "0"])
def test_the_real_settle_path_stopped_finished_job_then_the_owed_start_under_the_hold(monkeypatch, hold):
    monkeypatch.setenv("FLLIPER_FORMHP_FILL_GROW_HOLD", hold)
    w = KV._world()
    ex = w.ex
    job, th = _job_with_lane(ex)
    with pytest.raises(ke.ElasticRefused, match="finishing a batch"):
        ex.grow(7000)
    _finish(job, th)
    assert job["finished"].is_set() and job["stop"].is_set()
    _ARMED[0] = True
    if hold == "1":
        assert ex.fill_free() is None                                                     # the settle of the stopped job happens inside the held gate ...
        assert ex._fill_job is None and ex._want_fill is True and ex.__dict__.get("_owed_pending") == "fill-stopped"      # ... the rows are owed again, nothing started
        assert ex._step_waited() is False                                                 # the RUN asks no safe point for the owed start
        assert ex.fill_free() is None and ex._fill_job is None                            # a second call: still no start
        _ARMED[0] = False
        ch = ex.grow(7000)                                                                # the retry of the grow passes
        assert ch.k_to == 3 and "_fill_grow_hold_t" not in ex.__dict__
        assert ex._step_waited() is True                                                  # the owed start is served again after the grow
    else:
        ex.fill_free()                                                                    # the old behaviour: the tick settles ...
        assert ex._fill_job is None
        with pytest.raises(_Boom):                                                        # ... the next owed call starts a NEW job before the grow's retry
            ex.fill_free()


def test_one_log_line_per_hold_episode_set_then_released_by_the_grow_with_ms_and_the_held_starts(caplog):
    import logging

    caplog.set_level(logging.INFO, logger=ke.logger.name)
    w = KV._world()
    ex = w.ex
    t = [50.0]
    ex.clock = lambda: t[0]
    job, th = _grow_refused_by_the_fill(w)
    try:
        t[0] += 0.4
        _ARMED[0] = False
        with pytest.raises(ke.ElasticRefused):                                            # a second refusal while the hold stands: counted, not printed again
            ex.grow(7000)
        _finish(job, th)
        ex._fill_job = None
        ex._want_fill = True
        t[0] += 0.3
        _ARMED[0] = True
        assert ex.fill_free() is None                                                     # one start held
        _ARMED[0] = False
        t[0] += 0.3
        ex.grow(7000)                                                                     # the retry passes: the episode closes
        sets = [r.getMessage() for r in caplog.records if "FILL-GROW-HOLD set" in r.getMessage()]
        ends = [r.getMessage() for r in caplog.records if "FILL-GROW-HOLD released by the grow" in r.getMessage()]
        assert len(sets) == 1 and "the grow was refused by the fill thread" in sets[0]
        assert len(ends) == 1 and "after 1000 ms" in ends[0] and "refusals=2" in ends[0] and "fill starts held=1" in ends[0]
        assert not [r for r in caplog.records if "FILL-GROW-HOLD EXPIRED" in r.getMessage()]
    finally:
        _finish(job, th)


def test_the_expiry_is_named_once_with_its_length(caplog):
    import logging

    caplog.set_level(logging.INFO, logger=ke.logger.name)
    w = KV._world()
    ex = w.ex
    t = [10.0]
    ex.clock = lambda: t[0]
    job, th = _grow_refused_by_the_fill(w)
    try:
        _finish(job, th)
        ex._fill_job = None
        ex._want_fill = True
        _ARMED[0] = False
        t[0] += ke.FILL_GROW_HOLD_S + 1.0
        assert ex._fill_grow_hold() is False and ex._fill_grow_hold() is False           # the second read finds no hold: one line only
        ends = [r.getMessage() for r in caplog.records if "FILL-GROW-HOLD EXPIRED" in r.getMessage()]
        assert len(ends) == 1 and "after 6000 ms" in ends[0] and "expired=1" in ends[0]
    finally:
        _finish(job, th)


def test_the_fill_stopped_line_has_no_double_a(caplog):
    import logging

    caplog.set_level(logging.INFO, logger=ke.logger.name)
    w = KV._world()
    ex = w.ex
    lane = _Lane()
    for why in ("a stop that waited for the fill thread", "grow", "a pending KV grow"):
        fin = threading.Event()
        fin.set()
        ex._fill_job = {"thread": None, "finished": fin, "stop": threading.Event(), "lane": lane, "ev": None, "batches": [], "pos": 0, "n_cells": 0, "ticks": 0, "issue_ms": 0.0, "error": None}
        ex._fill_settle(why)
    msgs = [r.getMessage() for r in caplog.records if "fill stopped by" in r.getMessage()]
    assert len(msgs) == 3 and not any("by a a " in m for m in msgs)
    assert "fill stopped by a stop that waited" in msgs[0] and "fill stopped by a grow" in msgs[1] and "fill stopped by a pending KV grow" in msgs[2]
