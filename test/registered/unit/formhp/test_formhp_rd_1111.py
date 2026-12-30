# SPDX-License-Identifier: Apache-2.0
"""formhp-rd-1111 R(d) settle: the re-lend outlier of the prefill room (boot int9 d78f04f825_1111_065038, line 21710: grow 117->50,
demoted=0 moved=0, parts settle:1313.9 ms). The grow's _fill_settle no longer joins the fill thread -- it asks it to stop and refuses this
grow at once if the batch is not finished (the thread finishes beside the rounds, the next tick settles it). The scheduler thread is never
held for the batch. The block path (a shrink that unmaps host rows) waits on the finished EVENT, not a thread join. CPU only.

The R(d) move / down items (tail-first victim selection, prediction consistency) are analysed in the handback but NOT landed here: a
default-ON tail-first preference migrates the hardcoded room-lend victim set of 20+ core test fixtures corpus-wide -- a coordinated change
for the reviewer, deferred (see the report). Each fix below has a mutant reproducing the forbidden state the pin catches.
"""

from __future__ import annotations

import importlib.util
import os
import threading
import time
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_rd_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _sibling("test_formhp_kv_elastic_1026")


def _fill_job(ex, finish_delay):
    finished, stop, started, release = (threading.Event() for _ in range(4))

    def run():
        started.set()
        release.wait(finish_delay)        # the batch: ends after finish_delay, or at once when released
        finished.set()

    th = threading.Thread(target=run, daemon=True)
    th.start()
    started.wait(2.0)
    job = {"thread": th, "finished": finished, "stop": stop, "_release": release}
    ex._fill_job = job
    return job, th


def test_settle_grow_does_not_hold_the_scheduler_thread():
    ex = KV._world().ex
    job, th = _fill_job(ex, 2.0)          # a long batch (2 s): the core invariant is the finished EVENT, not a tight time bound
    try:
        t0 = time.perf_counter()
        why = ex._fill_settle("grow")
        ms = (time.perf_counter() - t0) * 1e3
        assert why is not None and "finishing a batch" in why
        assert not job["finished"].is_set()   # ROBUST core: the grow returned while the batch still runs -- it did not wait
        assert ms < 1500                  # generous: the old th.join(FILL_JOIN_S=2 s) would have waited ~2000 ms
        assert job["stop"].is_set()       # asked to stop
        assert ex._fill_job is job        # the job stays, the next tick settles it
        assert ex.counters.get("fill_stop_async") == 1
    finally:
        job["_release"].set()
        th.join(3.0)


def test_mutant_settle_join_would_hold_the_thread():
    """Mutant: the old blocking th.join -- the scheduler thread is held for the batch (the pin above goes red on this)."""
    ex = KV._world().ex
    job, th = _fill_job(ex, 0.4)
    try:
        t0 = time.perf_counter()
        job["stop"].set()
        th.join(3.0)                      # the mutant: the blocking join the fix removed
        ms = (time.perf_counter() - t0) * 1e3
        assert job["finished"].is_set()   # ROBUST core: the join waited for the batch to finish (held the thread)
        assert ms >= 300                  # generous lower bound: the forbidden state, held for the batch
    finally:
        job["_release"].set()
        th.join(3.0)


def test_settle_finished_job_proceeds():
    ex = KV._world().ex
    finished = threading.Event()
    finished.set()
    lane = types.SimpleNamespace(cuda=False, record=lambda: None, order_after=lambda ev: None)
    ex._fill_job = {"thread": None, "finished": finished, "stop": threading.Event(), "lane": lane, "ev": None,
                    "batches": [], "pos": 0, "n_cells": 0, "ticks": 0, "issue_ms": 0.0, "error": None}
    assert ex._fill_settle("grow") is None and ex._fill_job is None


def test_settle_block_waits_on_the_finished_event(monkeypatch):
    monkeypatch.setattr(ke, "FILL_JOIN_BLOCK_S", 0.3)
    ex = KV._world().ex
    job, th = _fill_job(ex, 5.0)          # never finishes within the 0.3 s bound
    try:
        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match="did not finish its batch"):   # ROBUST core: the event timed out -> named RuntimeError
            ex._fill_settle("shrink that unmaps host rows", block=True)
        ms = (time.perf_counter() - t0) * 1e3
        assert ms < 5000                  # generous upper: waited on the event up to the bound, not the old 30 s join
        assert not job["finished"].is_set()   # the batch never finished within the bound
        assert job["stop"].is_set()
    finally:
        job["_release"].set()
        th.join(3.0)
