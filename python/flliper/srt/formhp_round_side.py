# SPDX-License-Identifier: Apache-2.0
"""formhp-roundside-1105 (FORMHP-ROUND-SIDE): the decode round's critical path decoupled from the bookkeeping.

User (Soll)

THE INTERFACE (fixed; builder B programs against it):
  * :class:`SideWorker` -- one persistent, named thread with its own cadence (an event from :func:`publish_state` plus a minimum tick,
    ``FLLIPER_FORMHP_ROUND_SIDE_TICK_MS``, default 5 ms). It runs on the persistent worker of formhp-h3-1105 (``formhp_sched_thread``).
  * ``register(name, tick_fn, apply_fn)`` -- ``tick_fn(state)`` runs on the side thread (it MAY sync there, on its own stream) and returns
    its result or None; a result goes into the job's ONE-SLOT MAILBOX (``collections.deque(maxlen=1)``: ``append`` replaces atomically,
    ``popleft`` takes atomically -- no lock). Additive keyword ``state_fn(sched)`` (optional): the job's part of the published state,
    built by :func:`build_state` at the round boundary on the scheduler thread (references only, O(us), never a sync).
  * ``publish_state(state)`` -- the scheduler publishes an immutable state at the round boundary (reference swap; ``state`` must not be
    mutated afterwards -- :func:`build_state` hands out a ``MappingProxyType``).
  * ``apply_ready()`` -- the scheduler takes the finished results at the round boundary, never blocking: one ``popleft`` per job, then
    ``apply_fn(result)`` (must stay O(us) and never sync). Returns the number applied.
  * A job that raises is named once (``FORMHP-ROUND-SIDE job=<name> FAILED``), counted, and disabled after
    ``MAX_ERRORS`` consecutive failures; the round runs on, the job's consumer sees no fresh result (its own fallback decides).

``round_boundary(sched)`` is what the scheduler loop calls between two rounds: ``publish_state(build_state(sched))`` + ``apply_ready()``.

Switch ``FLLIPER_FORMHP_ROUND_SIDE`` (default on; 0/false/no/off = nothing runs on the side thread: :func:`enabled` is False, every job's
consumer takes its old in-path form). One ``FORMHP-ROUND-SIDE ON`` line at the first registration; one ``FORMHP-ROUND-SIDE`` count line
every ``LINE_EVERY`` boundaries (ticks / results / applies / errors / tick ms per job). The usefulness measure is FORMHP-ROUNDGAP
(``formhp_roundgap``: the host time between taking round N's result and launching round N+1, Soll <= 0.5 ms).

Fremdprojekte: the double-buffer / mailbox hand-over of game-engine and audio render loops (a producer thread publishes, the real-time
thread swaps a pointer at its frame boundary -- e.g. the JUCE / PortAudio "lock-free FIFO, never block the callback" rule) and Basalt's
adapt round beside the draft (generate.cpp, MIT) are the pattern; CPython's ``deque`` (append/popleft are atomic, documented thread-safe)
is the one-slot mailbox -- nothing is ported.
"""

from __future__ import annotations

import collections
import logging
import os
import threading
import time
import types
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

__all__ = ["ENV", "MARK", "enabled", "SideWorker", "register", "unregister", "kick", "publish_state", "apply_ready", "build_state",
           "round_boundary", "worker", "stats", "cpu_effect", "reset_for_tests"]

ENV = "FLLIPER_FORMHP_ROUND_SIDE"
TICK_ENV = "FLLIPER_FORMHP_ROUND_SIDE_TICK_MS"
MARK = "FORMHP-ROUND-SIDE"
MAX_ERRORS = 3
LINE_EVERY = 4096

_on: Optional[bool] = None


def enabled() -> bool:
    global _on
    if _on is None:
        _on = str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
    return _on


def _tick_s() -> float:
    """Legacy (tests): the old fixed cadence. The worker no longer polls on it (formhp-roundside-ondemand-1105)."""
    try:
        return max(0.0005, float(os.environ.get(TICK_ENV, "") or 5.0) / 1e3)
    except ValueError:
        return 0.005


MIN_PERIOD_ENV = "FLLIPER_FORMHP_ROUND_SIDE_MIN_PERIOD_MS"


def _min_period_s() -> float:
    """formhp-roundside-ondemand-1105: the shortest poll period a periodic job gets (default 20 ms; 230cv: the 5-ms wake + a wake per boundary
    kept ``formhp-round-side`` at ~100 % CPU, side_mem 13.6 s in 60 s -- the GIL taken from the scheduler thread)."""
    try:
        return max(0.001, float(os.environ.get(MIN_PERIOD_ENV, "") or 20.0) / 1e3)
    except ValueError:
        return 0.02


class _Job:
    __slots__ = ("name", "tick_fn", "apply_fn", "state_fn", "box", "errors", "fails", "disabled", "ticks", "results", "applies",
                 "tick_ms", "said", "period_s", "due", "kicked", "last_part", "cpu_s", "cpu_s_win", "on_result", "retry_at", "retries", "info_fn")

    def __init__(self, name: str, tick_fn: Callable[[Any], Any], apply_fn: Callable[[Any], Any],
                 state_fn: Optional[Callable[[Any], Any]], period_s: Optional[float] = None,
                 on_result: Optional[Callable[[Any], Any]] = None, event_only: bool = False,
                 info_fn: Optional[Callable[[bool], str]] = None) -> None:
        self.name = name
        #: formhp-tiercost-gate-1109: a job whose result is not handed over (it swaps its own state on the side thread: results=0 / applies=0 by
        #: design) names its own effect here: ``info_fn(reset)`` -> a ``key=value,...`` string appended to the job's part of the count line
        #: (``reset`` True = the count line's window is closed). Called on the thread that writes the line; never raises into it.
        self.info_fn = info_fn
        #: formhp-handback-gate-1107: called by the side thread right AFTER a result was put into ``box`` (a waiter parks on the event it sets)
        self.on_result = on_result
        #: formhp-roundside-ondemand-1105: when the job runs -- on a kick (kick()), when its part of the published state changed
        #: (``state_fn``), and, with a period, at most every max(period, MIN_PERIOD) while nothing else wakes it
        if period_s is None and state_fn is None and not event_only:
            period_s = _min_period_s()   # a job with neither a period nor a state part (an older caller) is polled at the floor, never faster
        #: formhp-sidemem-events-1108: ``event_only`` = no period at all -- the job runs on kick() only (and its first look)
        self.period_s = None if (period_s is None or event_only) else max(float(period_s), _min_period_s())
        #: formhp-sidemem-events-1108: a one-shot delayed kick (kick(name, after_s)) -- monotonic time or None, and how many were armed
        self.retry_at: Optional[float] = None
        self.retries = 0
        self.due = 0.0
        self.kicked = False
        self.last_part: Any = None
        self.cpu_s = 0.0          # thread CPU of this job's ticks (time.thread_time), total
        self.cpu_s_win = 0.0      # ... since the last FEATURE-EFFECT observation
        self.tick_fn = tick_fn
        self.apply_fn = apply_fn
        self.state_fn = state_fn
        self.box: "collections.deque" = collections.deque(maxlen=1)
        self.errors = 0          # consecutive
        self.fails = 0           # total
        self.disabled: Optional[str] = None
        self.ticks = 0
        self.results = 0
        self.applies = 0
        self.tick_ms: List[float] = []
        self.said = False


class SideWorker:
    """The side thread: wakes on a published state or every tick, runs every live job's ``tick_fn`` on the latest state."""

    def __init__(self, name: str = "formhp-round-side") -> None:
        self.name = name
        self.jobs: Dict[str, _Job] = {}
        self._state_ref: List[Any] = [None]
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._handle = None
        self.loops = 0
        self.boundaries = 0
        self.thread_cpu_s = 0.0   # the side thread's own CPU (time.thread_time at its last look: loop + every job)

    # -- scheduler thread ---------------------------------------------------------------------------------------------
    def register(self, name: str, tick_fn: Callable[[Any], Any], apply_fn: Callable[[Any], Any], period_s: Optional[float] = None, *,
                 state_fn: Optional[Callable[[Any], Any]] = None, on_result: Optional[Callable[[Any], Any]] = None,
                 event_only: bool = False, info_fn: Optional[Callable[[bool], str]] = None) -> bool:
        """``period_s`` (optional, positional as the B1 stand-in had it): poll the job at most that often (floored at MIN_PERIOD). None with a
        ``state_fn``: the job runs only on :meth:`kick` or when its state part changed; None without one: polled at MIN_PERIOD.
        ``on_result`` (formhp-handback-gate-1107): called on the side thread after a result is in the job's box.
        ``event_only`` (formhp-sidemem-events-1108): no period, no poll -- the job runs only when kicked."""
        self.jobs[str(name)] = _Job(str(name), tick_fn, apply_fn, state_fn, period_s, on_result,
                                    event_only, info_fn)   # dict item assignment: atomic under the GIL
        self._ensure()
        self._wake.set()   # a new job looks once
        return True

    def unregister(self, name: str) -> None:
        self.jobs.pop(str(name), None)

    def kick(self, name: Optional[str] = None, after_s: Optional[float] = None) -> None:
        """Demand: the named job (None = every job) runs at the side thread's next look. O(1), no lock.
        ``after_s`` (formhp-sidemem-events-1108): a ONE-SHOT kick that far ahead (the earliest armed wins), for a job that deferred its work
        behind something without an end event -- never a period."""
        if after_s is not None:
            j = self.jobs.get(str(name)) if name is not None else None
            if j is None:
                return
            t = time.monotonic() + max(0.0, float(after_s))
            j.retry_at = t if j.retry_at is None else min(j.retry_at, t)
            j.retries += 1
            self._wake.set()   # the side thread recomputes its sleep with the armed time
            return
        if name is None:
            for j in tuple(self.jobs.values()):
                j.kicked = True
        else:
            j = self.jobs.get(str(name))
            if j is None:
                return
            j.kicked = True
        self._wake.set()

    def publish_state(self, state: Any) -> None:
        """Reference swap. Wakes the side thread only when a job's part of the state is a different object than at its last run (a job without
        ``state_fn`` is not woken by a boundary)."""
        self._state_ref[0] = state   # reference swap
        try:
            for j in tuple(self.jobs.values()):
                if j.state_fn is not None and not j.disabled and state.get(j.name) is not j.last_part:
                    self._wake.set()
                    return
        except AttributeError:   # a plain object as state (tests / old callers): wake as before
            self._wake.set()

    def apply_ready(self) -> int:
        n = 0
        for job in tuple(self.jobs.values()):
            try:
                res = job.box.popleft()
            except IndexError:
                continue
            try:
                job.apply_fn(res)
                job.applies += 1
                n += 1
            except Exception as exc:  # noqa: BLE001 -- the round runs on; the job is named
                self._failed(job, "apply", exc)
        return n

    def build_state(self, sched: Any) -> Any:
        parts: Dict[str, Any] = {"t": time.monotonic(), "boundary": self.boundaries}
        for job in tuple(self.jobs.values()):
            if job.state_fn is None or job.disabled:
                continue
            try:
                parts[job.name] = job.state_fn(sched)
            except Exception as exc:  # noqa: BLE001
                self._failed(job, "state", exc)
        return types.MappingProxyType(parts)

    # -- side thread --------------------------------------------------------------------------------------------------
    def _ensure(self) -> None:
        if self._handle is not None and getattr(self._handle, "is_alive", lambda: False)():
            return
        from flliper.srt import formhp_sched_thread as _st

        self._handle = _st.start(self.name, self._loop)

    def _loop(self) -> None:
        try:
            from flliper.srt.formhp_bg_pin import pin_background_thread

            pin_background_thread(self.name)   # off the CPU tier's hot cpus, nice up (as every background thread)
        except Exception:  # noqa: BLE001 -- placement is an optimisation
            pass
        while not self._stop.is_set():
            # formhp-roundside-ondemand-1105: sleep until a kick / a changed state part / the next periodic job is due -- no fixed poll
            now = time.monotonic()
            timeout = None
            for j in tuple(self.jobs.values()):
                if j.period_s is not None and not j.disabled:
                    d = max(0.0, j.due - now)
                    timeout = d if timeout is None else min(timeout, d)
                if j.retry_at is not None and not j.disabled:   # formhp-sidemem-events-1108: an armed one-shot kick
                    d = max(0.0, j.retry_at - now)
                    timeout = d if timeout is None else min(timeout, d)
            self._wake.wait(timeout)
            self._wake.clear()
            state = self._state_ref[0]
            self.loops += 1
            now = time.monotonic()
            for job in tuple(self.jobs.values()):
                if job.disabled:
                    continue
                part = None
                if job.state_fn is not None:
                    try:
                        part = state.get(job.name)
                    except AttributeError:
                        part = state
                changed = job.state_fn is not None and part is not job.last_part
                periodic = job.period_s is not None and now >= job.due
                retry = job.retry_at is not None and now >= job.retry_at
                if not (job.kicked or changed or periodic or retry or job.ticks == 0):
                    continue
                if retry:
                    job.retry_at = None
                job.kicked = False
                job.last_part = part
                if job.period_s is not None:
                    job.due = now + job.period_s
                t0 = time.perf_counter()
                c0 = time.thread_time()
                try:
                    res = job.tick_fn(state)
                    job.errors = 0
                except Exception as exc:  # noqa: BLE001 -- named; after MAX_ERRORS in a row the job goes off
                    self._failed(job, "tick", exc)
                    continue
                finally:
                    job.ticks += 1
                    dc = time.thread_time() - c0
                    job.cpu_s += dc
                    job.cpu_s_win += dc
                    if len(job.tick_ms) < 4096:
                        job.tick_ms.append((time.perf_counter() - t0) * 1e3)
                if res is not None:
                    job.box.append(res)   # one slot: a newer result replaces an untaken older one
                    job.results += 1
                    if job.on_result is not None:
                        try:
                            job.on_result(res)  # AFTER the append: whoever wakes finds the result
                        except Exception:  # noqa: BLE001 -- a waiter's hook never stops the side thread
                            pass
            self.thread_cpu_s = time.thread_time()

    def _failed(self, job: _Job, where: str, exc: BaseException) -> None:
        job.errors += 1
        job.fails += 1
        if not job.said or job.errors >= MAX_ERRORS:
            job.said = True
            logger.warning("%s job=%s FAILED in %s (%s: %s)%s", MARK, job.name, where, type(exc).__name__, exc,
                           " -- disabled for this process; its consumer takes its own fallback" if job.errors >= MAX_ERRORS else
                           " -- the round runs on, the job retries")
        if job.errors >= MAX_ERRORS:
            job.disabled = f"{where}: {type(exc).__name__}: {exc}"

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def line(self) -> str:
        def med(v):
            s = sorted(v)
            return s[len(s) // 2] if s else 0.0

        parts = []
        for j in self.jobs.values():
            extra = ""
            if j.info_fn is not None:
                try:
                    extra = "," + str(j.info_fn(True))
                except Exception:  # noqa: BLE001 -- an instrument never breaks the count line
                    extra = ",info=ERR"
            parts.append(f"{j.name}:ticks={j.ticks},results={j.results},applies={j.applies},fails={j.fails},"
                         f"tick_ms_p50={med(j.tick_ms):.3f},cpu_s={j.cpu_s:.2f}{extra}{',OFF' if j.disabled else ''}")
            j.tick_ms = []
        return f"{MARK} boundaries={self.boundaries} loops={self.loops} jobs=" + (";".join(parts) or "-")


_W: List[Optional[SideWorker]] = [None]
_said: List[int] = []


def worker() -> SideWorker:
    w = _W[0]
    if w is None:
        w = _W[0] = SideWorker()
    return w


def register(name: str, tick_fn: Callable[[Any], Any], apply_fn: Callable[[Any], Any], period_s: Optional[float] = None, *,
             state_fn: Optional[Callable[[Any], Any]] = None, on_result: Optional[Callable[[Any], Any]] = None,
             event_only: bool = False, info_fn: Optional[Callable[[bool], str]] = None) -> bool:
    """Add a side job. False when the switch is off (nothing registered: the caller keeps its in-path form)."""
    if not _said:
        _said.append(1)
        logger.info("%s %s: bookkeeping between two decode rounds runs on its own thread (%s, ON DEMAND: a kick, a changed state part, "
                    "or a periodic job's period >= %.0f ms -- no fixed poll; CPU per job in FEATURE-EFFECT %s, HARM > %.0f %%); the round "
                    "boundary only swaps references (publish_state) and takes finished results (apply_ready)%s", MARK,
                    "ON" if enabled() else "OFF", "formhp-round-side", _min_period_s() * 1e3, FE_CPU, CPU_HARM_PCT,
                    "" if enabled() else f" -- {ENV}=0: every job stays in the round path as before")
    if not enabled():
        return False
    return worker().register(name, tick_fn, apply_fn, period_s, state_fn=state_fn, on_result=on_result, event_only=event_only, info_fn=info_fn)


def kick(name: Optional[str] = None, after_s: Optional[float] = None) -> None:
    """Demand for a job (formhp-roundside-ondemand-1105): it runs at the side thread's next look; nothing polls for it. ``after_s``: a
    one-shot kick that far ahead (formhp-sidemem-events-1108)."""
    w = _W[0]
    if w is not None and enabled():
        w.kick(name, after_s=after_s)


def unregister(name: str) -> None:
    w = _W[0]
    if w is not None:
        w.unregister(name)


def publish_state(state: Any) -> None:
    if enabled():
        worker().publish_state(state)


def apply_ready() -> int:
    w = _W[0]
    return w.apply_ready() if (w is not None and enabled()) else 0


def build_state(sched: Any) -> Any:
    w = _W[0]
    return w.build_state(sched) if w is not None else types.MappingProxyType({})


def round_boundary(sched: Any) -> int:
    """The scheduler loop, between two rounds: publish this boundary's state, take the finished results. O(us) per job, no sync."""
    w = _W[0]
    if w is None or not enabled() or not w.jobs:
        return 0
    w.boundaries += 1
    w.publish_state(w.build_state(sched))
    n = w.apply_ready()
    if w.boundaries % LINE_EVERY == 0:
        logger.info(w.line())
    if w.boundaries % CPU_EVERY == 0:
        cpu_effect()
    return n


#: boundaries between two FEATURE-EFFECT observations of the side thread's CPU (one clock read + a dict walk)
CPU_EVERY = 64
FE_CPU = "round-side-cpu"
CPU_HARM_PCT = 2.0
_CPU: Dict[str, Any] = {"t": None}


def _cpu_verdict(f: Any, win_s: float):
    c = f.counters
    wall_ms = float(c.get("wall_ms", 0.0)) or 1e-9
    jobs = sorted(((k[4:], float(v)) for k, v in c.items() if k.startswith("cpu_") and k != "cpu_total"), key=lambda kv: -kv[1])
    tot = 100.0 * float(c.get("cpu_total", 0.0)) / wall_ms
    extra = "side_cpu_pct=%.2f " % tot + " ".join("side_cpu_pct_%s=%.2f" % (k, 100.0 * v / wall_ms) for k, v in jobs)
    if tot > CPU_HARM_PCT:
        top = jobs[0][0] if jobs else "-"
        return "HARM", f"side thread CPU {tot:.2f} % > {CPU_HARM_PCT} % of the wall (GIL taken from the scheduler thread; top job {top})", extra
    return "OK", f"side thread CPU {tot:.2f} % <= {CPU_HARM_PCT} %", extra


def cpu_effect(now: Optional[float] = None) -> Optional[float]:
    """formhp-roundside-ondemand-1105: FEATURE-EFFECT ``round-side-cpu`` -- the side thread's CPU (time.thread_time per job tick) as % of the wall
    since the last call, per job (``side_cpu_pct_<job>``); HARM above 2 %. Returns the total % of this window (None on the first call)."""
    w = _W[0]
    if w is None:
        return None
    t = time.monotonic() if now is None else float(now)
    t0 = _CPU["t"]
    _CPU["t"] = t
    if t0 is None or t <= t0:
        for j in w.jobs.values():
            j.cpu_s_win = 0.0
        return None
    wall_ms = (t - t0) * 1e3
    try:
        from flliper.srt import feature_effect as fe

        fe.register(FE_CPU, "side_cpu_pct", CPU_HARM_PCT, 0.0, cost="one thread_time pair per job tick",
                    physics_src="on-demand side jobs: no CPU without work", verdict_fn=_cpu_verdict)
        tot = 0.0
        for j in tuple(w.jobs.values()):
            ms = j.cpu_s_win * 1e3
            j.cpu_s_win = 0.0
            tot += ms
            if ms:
                fe.count(FE_CPU, "cpu_" + j.name, ms)
        fe.count(FE_CPU, "cpu_total", tot)
        fe.count(FE_CPU, "wall_ms", wall_ms)
        pct = 100.0 * tot / wall_ms
        fe.observe(FE_CPU, pct)
        return pct
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def stats(info: bool = False) -> dict:
    """Per job counters. ``info=True`` also calls each job's ``info_fn`` (a diagnosis asks for it: tests, a person) -- the default does not: ``stats()`` is
    read on the scheduler thread by the handback gate (``formhp_handback_side.available``), where a job's own line building has no business."""
    w = _W[0]
    if w is None:
        return {}
    return {j.name: {"ticks": j.ticks, "results": j.results, "applies": j.applies, "fails": j.fails, "disabled": j.disabled,
                     "cpu_s": j.cpu_s, "period_s": j.period_s, **({"info": _info(j)} if info and j.info_fn is not None else {})}
            for j in w.jobs.values()}


def _info(j: Any) -> str:
    try:
        return str(j.info_fn(False))
    except Exception:  # noqa: BLE001 -- an instrument
        return "ERR"


def reset_for_tests() -> None:
    global _on
    w = _W[0]
    if w is not None:
        w.stop()
    _W[0] = None
    _on = None
    _said.clear()
    _CPU["t"] = None
