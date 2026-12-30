# SPDX-License-Identifier: Apache-2.0
"""formhp-h3-1105 (H-1ms H3): the scheduler thread's background-job starts go to persistent workers (part T), and the
round-window allocator reading skips torch's Python flattening (part M). CPU only.

Pinned:
  * a handle's ``join`` returns only after the target RETURNED (its finally ran) -- exactly when the thread would have exited
    (mutant: done set before the target runs);
  * ``join(timeout)`` on a running job returns after the timeout with ``is_alive()`` True (stop() refusal path unchanged);
  * sequential jobs of one name run on ONE thread (the point: no bootstrap per job), named like the thread they replace;
  * a job started while the worker is still busy runs CONCURRENTLY on a fresh thread, never queued behind it (mutant: queue
    behind the busy worker -> the interlock below deadlocks into its timeout);
  * an exception in a target is logged and the worker serves the next job;
  * switch off = ``threading.Thread(...).start()`` (a real Thread object);
  * the four call sites hand their target to ``formhp_sched_thread.start`` (no ``threading.Thread`` left there);
  * part M: the fast reading returns the very counter ``memory_allocated`` returns, falls back on another layout, and the
    switch off takes the public call.
"""
from __future__ import annotations

import inspect
import os
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_sched_thread as st
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(st.ENV, raising=False)
    st.reset_for_tests()
    yield
    st.reset_for_tests()


def _uniq(tag):
    return f"t-{tag}-{time.monotonic_ns()}"


def test_join_returns_after_the_target_returned():
    seen = []
    gate = threading.Event()

    def target(x):
        gate.wait(5)
        try:
            seen.append(x)
        finally:
            seen.append("finally")

    h = st.start(_uniq("join"), target, (7,))
    assert isinstance(h, st.JobHandle)
    h.join(0.05)
    assert h.is_alive() and seen == []          # still running: a timed join returns, the job is alive (stop() refuses)
    gate.set()
    h.join(5)
    assert not h.is_alive() and seen == [7, "finally"]


def test_sequential_jobs_reuse_one_named_thread():
    name = _uniq("reuse")
    idents, names = [], []

    def target():
        idents.append(threading.get_ident())
        names.append(threading.current_thread().name)

    for _ in range(5):
        h = st.start(name, target)
        h.join(5)
        assert not h.is_alive()
    assert len(set(idents)) == 1 and names == [name] * 5
    assert st.stats()["queued"] == 5 and st.stats()["fresh_busy"] == 0


def test_busy_worker_never_queues_a_job_behind_it():
    """Job A waits for job B: queued behind A, B could never run (the mutant deadlocks into the timeout)."""
    name = _uniq("busy")
    b_ran = threading.Event()
    a_done = threading.Event()

    def job_a():
        if b_ran.wait(5):
            a_done.set()

    ha = st.start(name, job_a)
    hb = st.start(name, b_ran.set)
    ha.join(6)
    hb.join(6)
    assert a_done.is_set(), "the second job was queued behind the busy worker"
    assert st.stats()["fresh_busy"] == 1


def test_exception_is_logged_and_the_worker_lives(caplog):
    name = _uniq("err")

    def boom():
        raise RuntimeError("x")

    with caplog.at_level("WARNING"):
        h = st.start(name, boom)
        h.join(5)
    assert not h.is_alive() and st.stats()["errors"] == 1
    assert any(st.MARK in r.getMessage() for r in caplog.records)
    out = []
    h2 = st.start(name, out.append, (1,))
    h2.join(5)
    assert out == [1] and isinstance(h2, st.JobHandle)


def test_switch_off_starts_a_thread(monkeypatch):
    monkeypatch.setenv(st.ENV, "0")
    st.reset_for_tests()
    out = []
    th = st.start(_uniq("off"), out.append, (3,))
    assert isinstance(th, threading.Thread)
    th.join(5)
    assert out == [3] and st.stats()["fresh_off"] == 1


def test_the_four_call_sites_use_the_persistent_worker():
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt import formhp_room_copy as RC

    # the job starters found by their thread names in the module source (robust to method renames)
    src = inspect.getsource(KE)
    for nm in ("formhp-kv-ahead", "formhp-kvelastic-refill", "formhp-fill"):
        assert f'_st.start("{nm}"' in src, nm
        assert f'name="{nm}"' not in src, nm
    rsrc = inspect.getsource(RC.RoomRamCopy)
    assert '_st.start("formhp-room-copy"' in rsrc and "threading.Thread(" not in rsrc       # (_start_plan hands a small pass to _run at once)


def test_room_copy_stop_joins_the_handle(monkeypatch):
    """The room copy's stop() keeps its contract on a handle: a job still copying is joined for AHEAD_JOIN_S and the edit
    is refused by name (the handle's timed join returns like the thread's did)."""
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt import formhp_room_copy as RC

    gate = threading.Event()
    job = {"stop": threading.Event(), "finished": threading.Event()}

    def run():
        gate.wait(5)
        job["finished"].set()

    job["thread"] = st.start(_uniq("rcstop"), run)
    obj = types.SimpleNamespace(job=job, counters={"stopped": 0})
    monkeypatch.setattr(KE, "AHEAD_JOIN_S", 0.05)
    t0 = time.monotonic()
    why = RC.RoomRamCopy.stop(obj)
    assert why is not None and KE.AHEAD_REFUSAL in why
    assert job["stop"].is_set() and time.monotonic() - t0 >= 0.04
    gate.set()
    job["thread"].join(5)
    assert job["finished"].is_set() and not job["thread"].is_alive()


# ------------------------------------------------------------------------------------------------ part M
def _fake_torch(nested, flat_value, *, avail=True):
    calls = []

    def nested_fn(device=None):
        calls.append("nested")
        if isinstance(nested, Exception):
            raise nested
        return nested

    def alloc(device=None):
        calls.append("public")
        return flat_value

    cuda = types.SimpleNamespace(is_available=lambda: avail, memory_stats_as_nested_dict=nested_fn, memory_allocated=alloc)
    return types.SimpleNamespace(cuda=cuda), calls


def _mem(monkeypatch, fake, env=None):
    import sys

    from flliper.srt.model_executor import vram_peak_window as vpw

    monkeypatch.setitem(sys.modules, "torch", fake)
    vpw._FAST_MEMSTAT.clear()
    if env is not None:
        monkeypatch.setenv("FLLIPER_FORMHP_FAST_MEMSTAT", env)
    else:
        monkeypatch.delenv("FLLIPER_FORMHP_FAST_MEMSTAT", raising=False)
    try:
        return vpw._mem_allocated()
    finally:
        vpw._FAST_MEMSTAT.clear()


def test_fast_memstat_reads_the_same_counter(monkeypatch):
    nested = {"allocated_bytes": {"all": {"current": 123456789, "peak": 1}, "large_pool": {"current": 5}}}
    fake, calls = _fake_torch(nested, 123456789)
    assert _mem(monkeypatch, fake) == 123456789
    assert calls == ["nested"]


def test_fast_memstat_falls_back_on_another_layout(monkeypatch):
    fake, calls = _fake_torch({}, 42)          # uninitialised cuda: torch returns {} (and memory_allocated 0/its value)
    assert _mem(monkeypatch, fake) == 42
    assert calls == ["nested", "public"]


def test_fast_memstat_switch_off(monkeypatch):
    fake, calls = _fake_torch({"allocated_bytes": {"all": {"current": 1}}}, 77)
    assert _mem(monkeypatch, fake, env="0") == 77
    assert calls == ["public"]


def test_real_torch_layout_matches_the_public_reading():
    """The real torch: memory_allocated IS memory_stats()["allocated_bytes.all.current"], the flattening of exactly this path."""
    import torch

    src = inspect.getsource(torch.cuda.memory_allocated)
    assert '"allocated_bytes.all.current"' in src
    src2 = inspect.getsource(torch.cuda.memory.memory_stats)
    assert "memory_stats_as_nested_dict" in src2 and "_recurse_add_to_result" in src2
