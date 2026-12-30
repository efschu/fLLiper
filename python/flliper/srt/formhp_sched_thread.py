# SPDX-License-Identifier: Apache-2.0
"""formhp-h3-1105 (H-1ms H3, part T): the scheduler thread no longer STARTS a thread per background job.

Why. Four Form B background jobs are started from the scheduler thread with ``threading.Thread(...).start()`` -- the room RAM
copy (``RoomRamCopy._start``), the KV-AHEAD copy-down (``_ahead_start``), the KV-elastic refill and the host-row fill
(``_fill_start``). ``Thread.start()`` returns only after the new thread has run its bootstrap and set ``_started``: the new
thread needs the GIL for that, and on the Form B host the GIL is contended (CPU-stage poller, ~20 background threads, the
swap lanes; one switch interval is 5 ms). The stack sampler of the slow sched span (``LOOP-ITER-SLOW-STACK tier=tail``, host-
takt-1ms-1104.md section 4) caught ``room_copy_tick -> pump -> _start -> threading.start`` 22 times / 0.8 s; the KV-elastic
starts sit in the same spans. Under the MTP (EAGLE v2) order the host runs a whole round ahead of the card, so a sched spike
costs only when it exceeds that lead -- the bs6 spikes (sched max 413 ms per window) do.

What. One PERSISTENT daemon thread per job name. ``start(name, target, args)`` hands the job to that thread's queue (a lock +
an ``Event.set``, no wait for a bootstrap) and returns a :class:`JobHandle` that answers ``join(timeout)`` / ``is_alive()``
like the ``threading.Thread`` it replaces -- the call sites keep ``job["thread"] = handle`` and their ``th.join(...)``
unchanged. ``join`` returns when ``target`` RETURNED (its ``finally`` blocks ran), exactly when the thread would have exited.
A worker that is still busy with an earlier job never queues the new one behind it: that job gets a fresh thread (the old
path), so two jobs that could overlap before still overlap.

Switch ``FLLIPER_FORMHP_SCHED_PERSISTENT_THREADS`` (default on; 0/false/no/off = ``threading.Thread(...).start()`` as before).

Gefahrrichtung: none for tokens (no device op, no map edit moves; the same function runs with the same arguments, on another
thread object). Thread-local state that outlives a job on a reused thread: the four targets pin the thread themselves
(``pin_background_thread``, idempotent per name), the fill sets its device and enters its stream context (``lane.ctx()``)
per job. An exception escaping a target is logged and the worker lives on (``threading.Thread`` would print it and die).

Fremdprojekte: ``concurrent.futures.ThreadPoolExecutor`` (stdlib, PSF) is the persistent-worker pattern; it is not used
directly because its ``Future`` has no ``join(timeout)`` / ``is_alive()`` (the call sites' interface), a pool queues a job
behind a busy worker (would serialise jobs that overlapped before) and its workers are not named per job (the pinning and
the stack dumps read the thread name).
"""

from __future__ import annotations

import collections
import logging
import os
import threading
from typing import Any, Callable, Deque, Dict, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

__all__ = ["ENV", "enabled", "start", "JobHandle", "stats", "reset_for_tests"]

ENV = "FLLIPER_FORMHP_SCHED_PERSISTENT_THREADS"
MARK = "FORMHP-SCHED-THREAD"

_on: Optional[bool] = None
_lock = threading.Lock()
_workers: Dict[str, "_Worker"] = {}
_stats = {"queued": 0, "fresh_busy": 0, "fresh_off": 0, "errors": 0}


def enabled() -> bool:
    global _on
    if _on is None:
        _on = str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
    return _on


class JobHandle:
    """``threading.Thread``'s join / is_alive for one job on a persistent worker."""

    __slots__ = ("name", "_done", "ident")

    def __init__(self, name: str) -> None:
        self.name = name
        self._done = threading.Event()
        self.ident: Optional[int] = None

    def join(self, timeout: Optional[float] = None) -> None:
        self._done.wait(timeout)

    def is_alive(self) -> bool:
        return not self._done.is_set()

    def done(self) -> bool:
        return self._done.is_set()


class _Worker:
    def __init__(self, name: str) -> None:
        self.name = name
        self._cv = threading.Condition(threading.Lock())
        self._q: Deque[Tuple[Callable[..., Any], Tuple[Any, ...], Dict[str, Any], JobHandle]] = collections.deque()
        self.busy = False
        self.thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self.thread.start()  # once per name and process -- the first job of that name pays the bootstrap, no later one

    def submit(self, target: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any], h: JobHandle) -> bool:
        """Queue the job when the worker is idle; False when it is busy (the caller starts a fresh thread)."""
        with self._cv:
            if self.busy or self._q or not self.thread.is_alive():
                return False
            self.busy = True
            self._q.append((target, args, kwargs, h))
            self._cv.notify()
        return True

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not self._q:
                    self._cv.wait()
                target, args, kwargs, h = self._q.popleft()
            h.ident = threading.get_ident()
            try:
                target(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001 -- a thread would print it and die; the worker names it and lives on
                _stats["errors"] += 1
                logger.warning("%s job on %s raised %s: %s", MARK, self.name, type(exc).__name__, exc)
            finally:
                with self._cv:
                    self.busy = False
                h._done.set()


def _fresh(name: str, target: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> threading.Thread:
    th = threading.Thread(target=target, args=args, kwargs=kwargs, name=name, daemon=True)
    th.start()
    return th


FE_NAME = "sched-thread-start"
_said: list = []


def _announce_and_fe():
    if not _said:
        _said.append(1)
        logger.info("%s %s: background jobs of the scheduler thread (room copy, KV-AHEAD, KV refill, host fill) go to one persistent "
                    "worker per name -- no Thread.start() on the scheduler thread%s", MARK, "ON" if enabled() else "OFF",
                    "" if enabled() else f" ({ENV}=0: a fresh thread per job as before)")
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FE_NAME, "sched_ms_per_job_start", 0.05, 0.0,
                    cost="one idle daemon thread per job name", physics_src="a lock + Event.set, no GIL hand-over awaited")
        return fe
    except Exception:  # noqa: BLE001
        return None


def start(name: str, target: Callable[..., Any], args: Sequence[Any] = (), kwargs: Optional[Dict[str, Any]] = None) -> Any:
    """Run ``target(*args, **kwargs)`` in the background, named ``name``. Returns an object with ``join(timeout)`` and
    ``is_alive()`` (a :class:`JobHandle` on the persistent worker, a started ``threading.Thread`` otherwise)."""
    import time as _time

    t0 = _time.perf_counter()
    fe = _announce_and_fe()
    try:
        out = _start(name, target, args, kwargs)
    finally:
        if fe is not None:
            fe.observe(FE_NAME, (_time.perf_counter() - t0) * 1e3)
    if fe is not None:
        fe.count(FE_NAME, "queued" if isinstance(out, JobHandle) else "fresh")
    return out


def _start(name: str, target: Callable[..., Any], args: Sequence[Any] = (), kwargs: Optional[Dict[str, Any]] = None) -> Any:
    args_t = tuple(args)
    kw = dict(kwargs or {})
    if not enabled():
        _stats["fresh_off"] += 1
        return _fresh(name, target, args_t, kw)
    with _lock:
        w = _workers.get(name)
        if w is None or not w.thread.is_alive():
            w = _workers[name] = _Worker(name)
    h = JobHandle(name)
    if w.submit(target, args_t, kw, h):
        _stats["queued"] += 1
        return h
    _stats["fresh_busy"] += 1
    return _fresh(name, target, args_t, kw)


def stats() -> dict:
    return dict(_stats)


def reset_for_tests() -> None:
    """Forget the switch reading and the counters. Running workers stay (daemon threads, idle on their queue)."""
    global _on
    _on = None
    _said.clear()
    for k in _stats:
        _stats[k] = 0
