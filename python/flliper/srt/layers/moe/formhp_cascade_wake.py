# SPDX-License-Identifier: Apache-2.0
"""formhp-cascadewake-1109:
the swap cascade's IDLE advance by EVENTS instead of the scheduler loop's per-iteration ``scheduler_idle_tick``.

Before: ``formhp_swap_cascade.scheduler_idle_tick`` ran in every iteration of ``get_next_batch_to_run`` and, while the cascade had work,
held the idle sleep on its zero rung (``idle_sleeper.reset``) so the loop kept driving it -- a busy poll of the scheduler thread.

Now:
  * ``notify(kind)`` (any thread) raises a pending count and writes an eventfd registered in the scheduler's idle poller (the existing idle
    wake: a parked loop wakes at once). Producers: the staging workers when a job's copies are done ("staged"), the ack bell's dispatcher
    at every ack post ("ack"), the plan thread when a plan / aux result is ready ("plan"), the cascade's round tick while it has work
    ("round"), the release of a gate the advance waited on ("hold-off", "audit-off", "nan-off", "room-want-off"), and the advance itself when
    a step made the next one possible ("progress");
  * the scheduler thread's tick reads the pending count (one attribute read per iteration) and calls the cascade only when an event is
    pending -- exactly the due step (the commit at the safe point stays the cascade's own rule);
  * a gate that only TIME can open (the idle gate "two round times without a round", a lendack hold that lapses) arms ONE one-shot deadline
    (``arm_deadline``), never a period.
Without the ack bell's dispatcher (a board slot without the bell mark) acks cannot arrive as events: the old per-iteration tick stays, named
once. ``FLLIPER_FORMHP_CASCADE_EVENTS`` (default ON; 0 = the per-iteration tick as before).
FEATURE-EFFECT ``cascade-wake``: cascade wakes per minute against the iterations the old tick would have spent (skipped per minute).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-CASCADE-WAKE"
ENV = "FLLIPER_FORMHP_CASCADE_EVENTS"
FE_NAME = "cascade-wake"
#: the effect line is folded at most this often (from the scheduler thread's event path, never per iteration)
FE_PERIOD_S = 30.0
#: formhp-bossfe-1109 E8: the cascade WAITS (its last step ended busy without progress), no event is pending, no deadline is armed and nothing woke it
#: for this long = a lost event (a stall instead of the old poll): counted as ``stalls``, named once per episode; the line's verdict is HARM. Longer
#: than a relocation job's staging (seconds): a job that is merely slow posts its "staged" event at the end.
STALL_S = 20.0
#: a chain of progress self-wakes without an outside event is cut after this many steps (a job's states + its commit parts stay far below)
PROGRESS_CHAIN_MAX = 256
#: review §11 F3: lane-round deadlines in a row without progress -- beyond this the step waits for an outside event (a stuck lane must not turn the
#: one-shot deadline into a period, i.e. a clock)
LANE_WAIT_MAX = 64

SAFEPOINT_ENV = "FLLIPER_FORMHP_CASCADE_SAFEPOINT"
CHAIN_ENV = "FLLIPER_FORMHP_CASCADE_CHAIN"
PIPELINE_ENV = "FLLIPER_FORMHP_CASCADE_PIPELINE"
#: formhp-relocev-1109 S3: the most state transitions ONE wake takes (a named safety net, counted ``chain_net``; not a clock -- the chain also ends the moment a step
#: sends a record or changes nothing)
CHAIN_STEPS_MAX = 16

_LOCK = threading.Lock()
_S: Dict[str, Any] = {}


def _flag(name: str) -> bool:
    return str(os.environ.get(name, "1")).strip().lower() not in ("0", "false", "off", "no")


def safepoint_on() -> bool:
    """formhp-relocev-1109 S2 ``FLLIPER_FORMHP_CASCADE_SAFEPOINT`` (default ON; 0 = the 2 x t_round time gate, the in-flight drop and the blanket sync of before)."""
    return _flag(SAFEPOINT_ENV)


def chain_on() -> bool:
    """formhp-relocev-1109 S3 ``FLLIPER_FORMHP_CASCADE_CHAIN`` (default ON; 0 = one state transition per wake)."""
    return _flag(CHAIN_ENV)


def pipeline_on() -> bool:
    """formhp-relocev-1109 S3 ``FLLIPER_FORMHP_CASCADE_PIPELINE`` (default ON; 0 = the next job plans only after the COMMIT's ack)."""
    return _flag(PIPELINE_ENV)


def _fresh() -> Dict[str, Any]:
    return {"pending": 0, "fd": None, "kinds": {}, "notifies": 0, "wakes": 0, "skipped": 0, "progress": 0, "no_progress": 0,
            "deferred_gate": 0, "timer": None, "timer_arms": 0, "timer_fires": 0, "fallback": None, "said_on": False, "said_fallback": False,
            "registered": False, "t0": time.monotonic(), "fe_t": 0.0, "dropped_running": 0}


_S.update(_fresh())


def on() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def _make_fd() -> Optional[int]:
    mk = getattr(os, "eventfd", None)
    if mk is None:
        return None
    try:
        return int(mk(0, getattr(os, "EFD_NONBLOCK", 0) | getattr(os, "EFD_CLOEXEC", 0)))
    except OSError:
        return None


def install(sleeper: Any = None) -> bool:
    """Scheduler thread, once: the eventfd, registered in the idle sleeper's poller (None = the loop does not park: the pending count alone
    carries the event to the next iteration). True = the event path is armed."""
    with _LOCK:
        if _S["fd"] is None:
            _S["fd"] = _make_fd()
        fd = _S["fd"]
    try:
        from flliper.srt import feature_effect as _fe

        _fe.add_collector(_collect)   # formhp-bossfe-1109 E8: the stall check + the fold off the scheduler thread (idempotent)
    except Exception as exc:  # noqa: BLE001
        _fe_error(exc)
    if sleeper is not None and fd is not None and not _S["registered"]:
        try:
            import zmq

            sleeper.poller.register(fd, zmq.POLLIN)
            _S["registered"] = True
        except Exception as exc:  # noqa: BLE001 -- the loop then wakes at its next poll rung; named
            logger.warning("%s WARN: eventfd not registered in the idle poller (%s: %s) -- an event reaches the loop at its next idle rung",
                           MARK, type(exc).__name__, exc)
    return True


def notify(kind: str) -> None:
    """Any thread: an event the cascade's idle advance acts on. O(1): a lock, a count, one eventfd write. Never raises.

    nemochonk-1224 (FORMHP-IDLE-QUIET, 24.12.2026): the count and the eventfd move TOGETHER under the lock, here and in ``take``. The write stood behind the lock: a ``take`` in between took the count, found an
    empty eventfd, and the write came after it -- a readable eventfd without an event. Nobody takes that one (``take`` runs for a count above zero), so the idle poll returned at once in every iteration until the
    next real event: the 95B, state 39eccbfdaf, stood like that at rest, about 200 full iterations a second and 30 MB of log a minute."""
    try:
        with _LOCK:
            _S["pending"] = int(_S["pending"]) + 1
            _S["notifies"] = int(_S["notifies"]) + 1
            k = _S["kinds"]
            k[kind] = int(k.get(kind, 0)) + 1
            fd = _S["fd"]
            if fd is not None:
                try:
                    os.eventfd_write(fd, 1)
                except (BlockingIOError, OSError):
                    pass   # the counter is saturated (cannot be) or the fd is gone: the pending count still carries the event
    except Exception:  # noqa: BLE001
        pass


def pending() -> int:
    """The scheduler thread's per-iteration read: events not yet taken (no lock: a stale read only defers to the next iteration)."""
    return int(_S["pending"])


def take() -> int:
    """Scheduler thread: take every pending event (and drain the eventfd, so the parked loop sleeps again). -> how many."""
    with _LOCK:   # nemochonk-1224: count and eventfd together (see ``notify``); a read behind the lock could take the write of an event that came after the count was read -- a parked loop would sleep over it
        n = int(_S["pending"])
        _S["pending"] = 0
        fd = _S["fd"]
        if fd is not None:
            try:
                os.eventfd_read(fd)
            except (BlockingIOError, OSError):
                pass
    return n


def note_skipped() -> None:
    """An iteration the old per-iteration tick would have spent on the cascade (no event pending): counted only."""
    _S["skipped"] = int(_S["skipped"]) + 1


def arm_deadline(delay_s: float, kind: str) -> bool:
    """A gate only time opens (the idle gate after the last round, a lendack hold that lapses): ONE one-shot wake after ``delay_s`` -- never a
    period; a deadline already armed stays (the earlier one wins, the advance re-arms if still needed). True = armed now."""
    due = time.monotonic() + max(0.0, float(delay_s))
    with _LOCK:
        old = _S["timer"]
        if old is not None:
            # review-vramhaus-s1-1108 §11 F1: the EARLIER deadline wins -- before, any armed timer blocked a new one, so an idle gate opening in 50 ms
            # waited behind a lendack lapse armed for seconds (the cascade's next step, a held prefill's relocation, sat until then)
            if float(_S.get("timer_due", 0.0)) <= due:
                return False
            try:
                old.cancel()
            except Exception:  # noqa: BLE001
                pass
            _S["timer_rearmed"] = int(_S.get("timer_rearmed", 0)) + 1

        def fire() -> None:
            with _LOCK:
                if _S["timer"] is not t:
                    return   # replaced by an earlier deadline (cancel raced the fire): that one notifies
                _S["timer"] = None
                _S["timer_fires"] = int(_S["timer_fires"]) + 1
            notify(kind)

        t = threading.Timer(max(0.0, float(delay_s)), fire)
        t.daemon = True
        t.name = "formhp-cascade-deadline"
        _S["timer"] = t
        _S["timer_due"] = due
        _S["timer_arms"] = int(_S["timer_arms"]) + 1
    t.start()
    return True


def fallback(why: Optional[str]) -> None:
    """The event path cannot carry every event (``why``): the per-iteration tick stays; named once. None = the event path holds."""
    _S["fallback"] = why
    if why and not _S["said_fallback"]:
        _S["said_fallback"] = True
        logger.warning("%s FALLBACK: %s -- the cascade's idle advance stays the per-iteration tick (the old poll) until the event path can carry every "
                       "event (a missing bell mark is re-asked: review §11 F2)", MARK, why)
    if not why and not _S.get("said_s2"):
        _S["said_s2"] = True
        logger.info("%s SAFEPOINT %s: the cascade advances at the PHYSICAL safe point (lanes closed, next_layer 0, no RUN) instead of behind the 2 x t_round gate and the in-flight "
                    "drop; only a live-map edit waits for the device; no blocking sync outside that edit; yield_to_kv waits for nothing (%s=0 = the gates of before). CHAIN %s "
                    "(every transition the events allow in one wake, <= %d; %s=0 = one per wake), PIPELINE %s (the next job plans behind the COMMIT's ack; %s=0 = after it)",
                    MARK, "ON" if safepoint_on() else "OFF", SAFEPOINT_ENV, "ON" if chain_on() else "OFF", CHAIN_STEPS_MAX, CHAIN_ENV,
                    "ON" if pipeline_on() else "OFF", PIPELINE_ENV)
    if not why and not _S["said_on"]:
        _S["said_on"] = True
        logger.info("%s ON: the cascade's idle advance runs only on events (staged / ack / plan / round / gate released / progress, one-shot "
                    "deadlines for time gates); the scheduler loop parks between them (%s=0 = the per-iteration tick)", MARK, ENV)


def counts() -> Dict[str, Any]:
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in _S.items() if k not in ("timer", "fd")}


def stall_check(now: Optional[float] = None) -> bool:
    """formhp-bossfe-1109 E8 (review: a lost event is the danger of the event path -- a stall instead of a poll): NOT on the scheduler thread (the
    feature-effect side thread's collector, ~1 s, the existing tick; tests call it). The cascade has work and waits (``waiting_t``: its last step ended
    busy without progress), no event is pending, no one-shot deadline is armed, and nothing woke it for STALL_S: one ``stalls`` per episode, named.
    Reads only; never raises. -> a stall was counted now."""
    try:
        t = time.monotonic() if now is None else float(now)
        w = _S.get("waiting_t")
        if w is None or int(_S["pending"]) > 0 or _S["timer"] is not None or _S.get("fallback"):
            return False
        if t - float(w) <= STALL_S or _S.get("stall_for") == w:
            return False
        _S["stall_for"] = w
        _S["stalls"] = int(_S.get("stalls", 0)) + 1
        logger.warning("%s STALL: the cascade has work and waits since %.0f s with no event pending and no deadline armed (stalls=%d) -- a lost event? "
                       "(FEATURE-EFFECT cascade-wake verdict HARM)", MARK, t - float(w), int(_S["stalls"]))
        return True
    except Exception as exc:  # noqa: BLE001 -- an instrument: named once
        _fe_error(exc)
        return False


def _fe_error(exc: BaseException) -> None:
    if not _S.get("said_fe_error"):
        _S["said_fe_error"] = True
        logger.warning("FORMHP-VRAMBOSS INSTRUMENT-ERROR where=cascade_wake.effect_tick exc=%s: %s", type(exc).__name__, exc)


def _collect() -> None:
    """The feature-effect side thread's collector (~1 s, off the scheduler thread): the stall check, and the window's fold (the scheduler thread's own
    fold only runs on its event path -- a stalled cascade has none, so the HARM line would never come from there)."""
    stall_check()
    effect_tick()


def effect(now: Optional[float] = None) -> Dict[str, float]:
    """The figures of the WINDOW since the last call (review A4/N3: not rates since the boot): wakes / skipped / progress per minute over that window,
    the deadlines fired and the stalls counted in it, and ``fallback`` (state now)."""
    t = time.monotonic() if now is None else float(now)
    cur = {"wakes": int(_S["wakes"]), "skipped": int(_S["skipped"]), "progress": int(_S["progress"]), "timer_fires": int(_S["timer_fires"]),
           "stalls": int(_S.get("stalls", 0))}
    prev = _S.get("fe_prev") or dict({k: 0 for k in cur}, t=float(_S["t0"]))
    _S["fe_prev"] = dict(cur, t=t)
    mins = max(1e-9, (t - float(prev["t"])) / 60.0)
    d = {k: cur[k] - int(prev.get(k, 0)) for k in cur}
    return {"wakes_per_min": d["wakes"] / mins, "skipped_per_min": d["skipped"] / mins, "progress_per_min": d["progress"] / mins,
            "timer_fires": float(d["timer_fires"]), "stalls": float(d["stalls"]), "window_s": mins * 60.0,
            "fallback": 1.0 if _S["fallback"] else 0.0,
            # formhp-relocev-1109 S2 / S3: steps at the physical safe point, live edits that waited for the device, lane rounds mid-layer, the chain's extra transitions --
            # COUNTS SINCE THE BOOT (relocev's own semantics, pinned by test_formhp_relocev_s2_1109; the 7xb window deltas above stay windowed)
            "safe_steps": float(_S.get("safe_steps", 0)), "edit_defer": float(_S.get("edit_defer", 0)),
            "lane_open_defer": float(_S.get("lane_open_defer", 0)), "chain_extra": float(_S.get("chain_extra", 0)), "chain_net": float(_S.get("chain_net", 0))}


_FE_LOCK = threading.Lock()


def effect_tick(now: Optional[float] = None) -> bool:
    """Folded at most every FE_PERIOD_S, from the event path (never per iteration) and from the side thread's collector; one folder at a time
    (a busy lock = the other one is folding). Never raises."""
    t = time.monotonic() if now is None else float(now)
    if t - float(_S["fe_t"]) < FE_PERIOD_S or not _FE_LOCK.acquire(blocking=False):
        return False
    try:
        if t - float(_S["fe_t"]) < FE_PERIOD_S:
            return False
        _S["fe_t"] = t
        try:
            from flliper.srt import feature_effect_lines as _fel

            _fel.cascade_wake(effect(t))
            return True
        except Exception as exc:  # noqa: BLE001 -- formhp-bossfe-1109 (review E2): named once per boot, never silent
            _fe_error(exc)
            return False
    finally:
        _FE_LOCK.release()


def lane_end() -> None:
    """review-relocev-s0s3-1109 B4: ``HostLanes.end`` (any thread): a lane round just ended. O(1) flag read; rings "lane-end" only when a cascade step was deferred because a lane round was
    open (``step`` set the marker) -- the event that replaces the lane-round deadline of the safe-point step. Never raises."""
    try:
        if _S.get("lane_deferred"):
            _S["lane_deferred"] = False
            notify("lane-end")
    except Exception:  # noqa: BLE001
        pass


def reset_for_tests() -> None:
    t = _S.get("timer")
    if t is not None:
        try:
            t.cancel()
        except Exception:  # noqa: BLE001
            pass
    fd = _S.get("fd")
    _S.clear()
    _S.update(_fresh())
    _S["fd"] = fd   # one eventfd per process
    if fd is not None:
        try:
            os.eventfd_read(fd)
        except (BlockingIOError, OSError):
            pass


def _cascade_fp(d: Any) -> tuple:
    """The cascade's progress fingerprint: a step changed the state, the job, the jobs done, the last record or the last plan."""
    # NOT the plan tick: a plan handed to the plan thread is no progress (its result arrives as the "plan" event) -- counting it would re-notify
    # itself every iteration while the plan thread computes
    return (getattr(d, "state", None), id(getattr(d, "job", None)), int(getattr(d, "jobs_done", 0) or 0), getattr(d, "_last_record_tick", None))


def step(sched: Any, d: Any, running: bool, idle_tick: Callable[..., bool], t_round_s: float, now: Optional[float] = None) -> bool:
    """The scheduler thread, on a pending event: take the events, run the due cascade step, and decide what wakes the next one. -> busy.

    formhp-relocev-1109 S2 (FLLIPER_FORMHP_CASCADE_SAFEPOINT, default ON; the driver offers ``edit_ahead``): the gates are PHYSICAL, not temporal. ``running`` means "the device
    may be busy" (a running batch, a forward in flight, a chunked prefill's pass): only a step that would edit the live map (``edit_ahead``: the flip / a COMMIT part / the PF2b
    place swap) waits for the device -- every other transition (plan, stage start, PREPARE / LAND send) goes now. The 2 x t_round idle gate is gone: the lanes' lock, ``next_layer``
    and the RUN hold, asked inside ``idle_tick``, are what a step needs. Off: the old drop and the old gate."""
    safe = safepoint_on() and callable(getattr(d, "edit_ahead", None))
    if running:
        # a batch / forward runs: the round-start ticks drive the cascade meanwhile; the event STAYS pending -- the first iteration after the
        # forward takes it (no event is lost to a forward that ends without a round tick)
        defer = True
        if safe:
            try:
                defer = bool(d.edit_ahead())
            except Exception:  # noqa: BLE001 -- unreadable: the old rule (wait for the device)
                defer = True
        if defer:
            _S["dropped_running"] = int(_S["dropped_running"]) + 1
            if safe:
                _S["edit_defer"] = int(_S.get("edit_defer", 0)) + 1
            return False
    n = take()
    if n <= 0:
        note_skipped()
        return False
    _S["wakes"] = int(_S["wakes"]) + 1
    t = time.monotonic() if now is None else float(now)
    _S["waiting_t"] = None   # woken: no stall episode stands (set again below when the step ends busy without progress)
    if safe:
        _S["safe_steps"] = int(_S.get("safe_steps", 0)) + 1
    else:
        gate = 2.0 * float(t_round_s) - (t - float(getattr(d, "_last_round_t", 0.0) or 0.0))
        if gate > 0.0:
            # the idle gate (two round times without a round) is not open yet: ONE deadline at its opening
            _S["deferred_gate"] = int(_S["deferred_gate"]) + 1
            arm_deadline(gate, "idle-gate")
            _S["waiting_t"] = t   # work, waits for the armed deadline (a stall only if that deadline is gone and no event came)
            return True
    fp0 = _cascade_fp(d)
    _h0 = getattr(d, "host", None)
    nl0 = int(getattr(_h0, "next_layer", 0) or 0) if safe and _h0 is not None else 0   # review-relocev-s0s3-1109 B4: read BEFORE the step (a lane round that ends during it is not a lost wake)
    busy = bool(idle_tick(running=False, safe=True, device_busy=bool(running))) if safe else bool(idle_tick(running=False))
    if busy and _cascade_fp(d) != fp0:
        _S["lane_chain"] = 0
        _S["progress"] = int(_S["progress"]) + 1
        _S["chain"] = int(_S.get("chain", 0)) + 1
        if getattr(d, "_chain_ran", False) and not getattr(d, "_chain_more", False):
            # formhp-relocev-1109 S3: the chain already took every transition the events allow in this wake and ended on an OUTER event (a record's ack, the staging, a plan, a
            # gate) -- no self-wake: it would find nothing. (The net, ``_chain_more``, does wake itself.)
            _S["chain"] = 0
        elif int(_S["chain"]) <= PROGRESS_CHAIN_MAX:
            notify("progress")   # the next step may be possible right away (a commit part, a plan after a commit): the next iteration takes it
        else:
            # a safety net, not a clock: a state machine that "progresses" this often without any outside event is named and waits for the next one
            _S["chain_capped"] = int(_S.get("chain_capped", 0)) + 1
            if int(_S["chain_capped"]) == 1:
                logger.warning("%s WARN: %d progress steps in a row without an outside event -- the chain waits for the next event (counted "
                               "chain_capped)", MARK, PROGRESS_CHAIN_MAX)
            _S["chain"] = 0
    elif busy:
        _S["chain"] = 0
        _S["no_progress"] = int(_S["no_progress"]) + 1   # waits on an external event (staging, ack, plan, a gate's release / deadline)
        _S["waiting_t"] = t
        host = getattr(d, "host", None)
        if host is not None and (int(getattr(host, "next_layer", 0) or 0) != 0 or nl0 != 0):
            # review-vramhaus-s1-1108 §11 F3: idle_tick returned busy because a lane round of the side thread is mid-layer (host.next_layer != 0) --
            # its end posts no event: ONE deadline of one round time (a time gate like the idle gate), never a period
            _S["lane_wait"] = int(_S.get("lane_wait", 0)) + 1
            if safe:
                # review-relocev-s0s3-1109 B4 ("no clock, no poll"): with the safe point a lane round in progress needs NO deadline -- ``HostLanes.end`` rings ("lane-end", :func:`lane_end`)
                # when a step was deferred by it. (A deadline per round time over a whole lane-P pass was ~40 wakes of the scheduler thread with ``lanes.lock``.)
                _S["lane_open_defer"] = int(_S.get("lane_open_defer", 0)) + 1
                _S["lane_deferred"] = True
                try:
                    still_open = int(getattr(host, "next_layer", 0) or 0) != 0
                except Exception:  # noqa: BLE001
                    still_open = True
                if not still_open:
                    # the round ended between the check inside the step and the marker above: nobody would ring -- ring now (a lost wake closed)
                    _S["lane_deferred"] = False
                    notify("lane-end")
                _S["lane_chain"] = 0
                effect_tick(t)
                return busy
            _S["lane_chain"] = int(_S.get("lane_chain", 0)) + 1
            if int(_S["lane_chain"]) <= LANE_WAIT_MAX:
                arm_deadline(max(0.001, float(t_round_s)), "lane-round")
            else:
                _S["lane_capped"] = int(_S.get("lane_capped", 0)) + 1
                if int(_S["lane_capped"]) == 1:
                    logger.warning("%s WARN: the side lane's round stayed mid-layer over %d deadlines without progress -- no further lane deadline, "
                                   "the step waits for the next outside event (counted lane_capped)", MARK, LANE_WAIT_MAX)
    effect_tick(t)
    return busy
