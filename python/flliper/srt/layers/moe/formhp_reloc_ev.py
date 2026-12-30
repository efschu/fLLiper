# SPDX-License-Identifier: Apache-2.0
"""formhp-relocev-1109 S0: the WAIT DECOMPOSITION of one relocation job.

Why: the fixed ~395 ms of a relocation job (7xa @696afd444, 329 jobs, 14 ticks each) is almost all waiting between an event and the cascade taking it up; the
work is ~35 ms. This module only MEASURES (no behaviour changes): for every job it books, per wait point, the time "transition -> event occurred" (a, the
event's own latency) and "event occurred -> the host took it" (b, the pick-up latency), the gates that held it (named, with their time), the work inside the
cascade's steps, the wakes and the state transitions, and the mode the job ran in (idle | decode | chain | run).

Wait points (the interval between two steps belongs to the cause the PREVIOUS step ended with):
  * ``staged``      -- the staging worker's copies (event: the worker's completion ``_staged_t``);
  * ``ack_<kind>``  -- a control record's ack (land / commit / prepare / rows / stage); event: the peers' ACK-TS (the max over the seats, read by ``verify``),
                       else the ack bell's last post; neither -> the split is unknown (``?``), the whole interval is booked as a;
  * ``gate_<name>`` -- a gate the step ended on (its skip counter rose): commit_cadence, run_hold, kv_hold, lendack ``room_want_<what>``, ...; total time only;
  * ``other``       -- none of those.
``plan`` is the gap between the previous job's end and this job's birth (the plan thread's result: submit / ready / taken); ``fence`` is the commit fence's
blocking time inside the job.

The line (first 8 jobs, then every 32nd, plus every job over 1 s)::

  FORMHP-RELOC-EV job=N kind=out|back|pair|ring mode=idle|decode|chain|run moves=M wall_ms=W work_ms=X wakes=K steps=S waits=plan:a/b,staged:a/b,...

``a/b`` in ms; ``fence:f`` and ``gate_<g>:t`` single numbers. A job over 1 s names its largest wait as ``top=<point>:<ms>`` -- job=325 of 7xa (a 2-move LFU pair job,
45.7 s, 1138 ticks) named the gate it stood on is the point of this line. FEATURE-EFFECT ``reloc-event``: the fit (fixed ms / ms per move) per mode, moves per wake,
transitions per wake, the pick-up latency p50 / p90.

The tracker costs, per ``_advance`` call with a job in flight, two clock reads, one tuple compare and a sum over the skip counters -- no lock, no allocation but
the tuple; with no job in flight one dict lookup. ``FLLIPER_FORMHP_RELOC_EV`` (default ON; 0 = no tracker at all)."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-RELOC-EV"
ENV = "FLLIPER_FORMHP_RELOC_EV"
FE_NAME = "reloc-event"
FE_PERIOD_S = 30.0
#: the first LINE_FIRST jobs, then every LINE_EVERY-th, plus every job slower than LINE_SLOW_S
LINE_FIRST = 8
LINE_EVERY = 32
LINE_SLOW_S = 1.0
#: jobs kept for the effect fold (fit per mode, per-wake medians, pick-up latencies)
KEEP = 512
MODES = ("idle", "decode", "chain", "run")
#: skip counters that are gates (a step that ends with one of them raised held the job there). ``publish_busy`` is the previous record's ack, ``bg_busy`` the staging:
#: both are wait EVENTS and are classified below, not here
GATES = ("run_hold", "kv_hold", "nan_incident", "audit_busy", "kv_cancel_wait", "commit_cadence", "mid_round", "edit_defer")
_ACK_NAME = {1: "commit", 2: "prepare", 3: "land", 4: "rows", 5: "stage"}
#: the lendack hold kinds (``formhp_lendack.defer(what)`` -> the skip counter ``room_want_<what>``)
_WANTS = ("job", "prepare", "land", "commit")
#: review-relocev-s0s3-1109 B8: the skip counters a step's cause is read from, snapshotted as a TUPLE before the step (was a copy of the whole skips dict)
_SNAP_KEYS = GATES + ("publish_busy",) + tuple("room_want_" + w for w in _WANTS)
_ZERO_SNAP = (0,) * len(_SNAP_KEYS)

_CFG: Dict[str, Any] = {"on": None}
_LOCK = threading.Lock()
#: plan thread: the latest submit / ready time (any thread, two float stores)
_PLAN: Dict[str, float] = {"submit": 0.0, "ready": 0.0}


def on() -> bool:
    v = _CFG["on"]
    if v is None:
        v = _CFG["on"] = str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")
    return bool(v)


def set_on(v: Optional[bool]) -> None:
    """Tests: force the switch (None = read the environment again)."""
    _CFG["on"] = v


def note_plan_submit() -> None:
    _PLAN["submit"] = time.monotonic()


def note_plan_ready() -> None:
    _PLAN["ready"] = time.monotonic()


def _ack_kind(control: Any) -> str:
    try:
        from flliper.srt.layers.moe import formhp_control as _fc

        k = int(getattr(control, "last_kind", _fc.KIND_COMMIT))
        return {_fc.KIND_COMMIT: "commit", _fc.KIND_PREPARE: "prepare", _fc.KIND_LAND: "land", _fc.KIND_ROWS: "rows",
                _fc.KIND_STAGE: "stage"}.get(k, f"k{k}")
    except Exception:  # noqa: BLE001 -- a control without the kinds
        return "ack"


def _pct(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    v = sorted(vals)
    return float(v[min(len(v) - 1, int(q * len(v)))])


class JobTrace:
    """The books of ONE job (``Tracker.job``)."""

    __slots__ = ("id", "kind", "moves", "t0", "last_end", "cause", "cause_n", "waits", "gates", "work_s", "wakes", "steps", "calls", "mode_s", "fence0",
                 "plan_a", "plan_b", "unknown", "open", "gate_eps", "gate_prev", "gate_cur")

    def __init__(self, jid: int, kind: str, moves: int, t0: float) -> None:
        self.id, self.kind, self.moves, self.t0 = int(jid), kind, int(moves), float(t0)
        self.last_end = float(t0)
        self.cause: Optional[str] = None       # what the previous step ended on
        self.cause_n = -1                      # the control's n_sent at that moment (the record an ack cause waits for)
        self.waits: Dict[str, List[float]] = {}   # point -> [a_s, b_s, n_known, n_unknown]
        self.gates: Dict[str, float] = {}
        # eps-1110: the gate SUMS above hide how many separate hold EPISODES they were (a job can stand on the RUN pause twice: LAND pause, flip pause).
        # gate_eps[g] = [episode count, longest episode in s]; gate_prev = the gate name of the last booked interval (None: no episode running);
        # gate_cur = the length of the running episode in s. An episode is a run of consecutive booked intervals with the SAME gate cause.
        self.gate_eps: Dict[str, List[float]] = {}
        self.gate_prev: Optional[str] = None
        self.gate_cur = 0.0
        self.work_s = 0.0
        self.wakes = 0
        self.steps = 0
        self.calls = 0
        self.mode_s: Dict[str, float] = {}
        self.fence0 = 0.0
        self.plan_a = self.plan_b = 0.0
        self.unknown = 0
        self.open = True


class Tracker:
    """Per cascade driver (``driver._rev``)."""

    def __init__(self) -> None:
        self.job: Optional[JobTrace] = None
        self.last_job_end = 0.0
        self.jobs = 0
        self.dropped = 0
        self.lines = 0
        self.fe_t = 0.0
        self.done: Deque[Dict[str, Any]] = deque(maxlen=KEEP)
        self.gate_totals: Dict[str, float] = {}
        #: relocev review A1 (delta review 09.11.): what the scheduler thread pays for the plan application (``_launch``: O(moves)) -- (mode, running, ms) per launch. ``running`` = the
        #: device was busy (a safe-point step with ``_dev_busy``, or a RUN tick). The boot's decision rule: ``launch_ms_p99_running`` <= 0.5 ms, else ``_launch`` moves to a side thread.
        self.launches: Deque[Tuple[str, bool, float]] = deque(maxlen=KEEP)
        self.tracer_s = 0.0
        self.tracer_n = 0

    @property
    def active(self) -> bool:
        return self.job is not None


def tracker(d: Any, create: bool = False) -> Optional[Tracker]:
    t = d.__dict__.get("_rev")
    if t is None and create:
        t = d._rev = Tracker()
    return t


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# job begin / end
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def job_kind(job: Any) -> str:
    room = getattr(job, "room", None)
    if room in ("out", "back"):
        return str(room)
    return "ring" if getattr(job, "ring", False) else "pair"


def begin_job(d: Any, job: Any) -> None:
    """``_launch``: the job is built (its plan result is taken). Never raises."""
    try:
        if not on():
            return
        t = tracker(d, create=True)
        if not _CFG.get("said"):
            _CFG["said"] = True
            logger.info("%s ON: every relocation job books its wait decomposition (plan / staged / ack_<kind> as event latency a and pick-up latency b, the gates that held it, "
                        "work, wakes, transitions, mode); the first %d jobs, every %dth and every job over %.0f s are written; FEATURE-EFFECT %s (%s=0 = off)", MARK, LINE_FIRST,
                        LINE_EVERY, LINE_SLOW_S, FE_NAME, ENV)
        now = time.monotonic()
        if t.job is not None and t.job.open:
            t.dropped += 1   # a job that never reached its commit end (dropped / cancelled): its books are discarded, counted
        moves = len(getattr(job, "moves", ()) or ()) or 2 * len(getattr(job, "programs", ()) or ())
        j = JobTrace(int(getattr(job, "id", 0)), job_kind(job), moves, float(getattr(job, "t_plan", 0.0) or now))
        ready = float(_PLAN["ready"])
        sub = float(_PLAN["submit"])
        prev = float(t.last_job_end) or j.t0
        if ready > 0.0:
            # the plan result of THIS job: a = the plan thread's own time (submit -> ready, or from the previous job's end when it was submitted before),
            # b = ready -> taken (the job's birth)
            j.plan_a = max(0.0, ready - max(sub, prev) if sub > 0.0 else ready - prev)
            j.plan_b = max(0.0, j.t0 - max(ready, prev))
        j.fence0 = _fence_ms(d)
        t.job = j
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _fence_ms(d: Any) -> float:
    cs = getattr(d, "commit_ev_stats", None)
    try:
        return float(cs.get("fence_ms", 0.0)) if cs else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def end_job(d: Any, job: Any, wall_s: float) -> None:
    """``_commit_finish``: the job committed. Books the last (partial) step, emits the line, folds the effect. Never raises."""
    try:
        t = d.__dict__.get("_rev")
        if t is None or t.job is None or t.job.id != int(getattr(job, "id", -1)):
            return
        j = t.job
        now = time.monotonic()
        t0 = max(float(d.__dict__.get("_rev_step_t0", j.t0)), j.last_end, j.t0)
        mode = _mode_of(d)
        _book_interval(d, j, j.last_end, t0, mode)   # the wait this very step ended
        j.work_s += max(0.0, now - t0)
        j.mode_s[mode] = j.mode_s.get(mode, 0.0) + max(0.0, now - t0)
        j.calls += 1
        if int(d.__dict__.get("_rev_chain", 0)) == 0:
            j.wakes += 1
        j.steps += 1   # the step that commits is a transition by definition
        j.open = False
        t.job = None
        t.last_job_end = now
        t.jobs += 1
        _emit(d, t, j, max(float(wall_s), 1e-9), job)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def current_mode(d: Any) -> str:
    """The mode the job in flight has spent most time in so far ('' = no tracked job). For ``note_relocation(mode=)`` at the commit."""
    try:
        t = d.__dict__.get("_rev")
        j = t.job if t is not None else None
        if j is None or not j.mode_s:
            return ""
        return max(j.mode_s, key=lambda m: j.mode_s[m])
    except Exception:  # noqa: BLE001
        return ""


def _mode_of(d: Any) -> str:
    if getattr(d, "_run_tick", False):
        return "run"
    if getattr(d, "_idle", False):
        return "idle"
    try:
        if d.room_now():
            return "chain"
    except Exception:  # noqa: BLE001
        pass
    return "decode"


def _fmt_wait(name: str, w: List[float]) -> str:
    """``point:a/b`` in ms; ``a/?`` = the event's moment was unknown for every interval of that point (the whole time is booked as a), a trailing ``~``
    = for some of them."""
    a, b = w[0] * 1e3, w[1] * 1e3
    if int(w[2]) == 0:
        return f"{name}:{a:.1f}/?"
    return f"{name}:{a:.1f}/{b:.1f}" + ("~" if int(w[3]) else "")


def _emit(d: Any, t: Tracker, j: JobTrace, wall_s: float, job: Any) -> None:
    mode = max(j.mode_s, key=lambda m: j.mode_s[m]) if j.mode_s else "idle"
    fence = max(0.0, _fence_ms(d) - j.fence0)
    parts: List[str] = [f"plan:{j.plan_a * 1e3:.1f}/{j.plan_b * 1e3:.1f}"]
    top: Tuple[float, str] = (0.0, "")
    for name in sorted(j.waits):
        w = j.waits[name]
        parts.append(_fmt_wait(name, w))
        if w[0] + w[1] > top[0]:
            top = (w[0] + w[1], name)
    for g in sorted(j.gates):
        parts.append(f"gate_{g}:{j.gates[g] * 1e3:.1f}")
        t.gate_totals[g] = t.gate_totals.get(g, 0.0) + j.gates[g]
        if j.gates[g] > top[0]:
            top = (j.gates[g], "gate_" + g)
    # eps-1110: behind every gate SUM the episode shape -- eps_<g>:<count>/<longest ms>. Only real gates get one ("other" is booked into j.gates but is no gate);
    # the episode still running at the commit is folded in first. All previous tokens keep their order; these are appended before ``fence:``.
    _close_episode(j)
    for g in sorted(j.gate_eps):
        e = j.gate_eps[g]
        parts.append(f"eps_{g}:{int(e[0])}/{e[1] * 1e3:.1f}")
    parts.append(f"fence:{fence:.1f}")
    pickup = [w[1] * 1e3 for w in j.waits.values() if w[2] > 0]   # only the points whose event moment was known
    booked = sum(w[0] + w[1] for w in j.waits.values()) + sum(j.gates.values())
    rec = {"id": j.id, "kind": j.kind, "mode": mode, "moves": j.moves, "wall_ms": wall_s * 1e3, "work_ms": j.work_s * 1e3, "wakes": j.wakes,
           "steps": j.steps, "pickup_ms": pickup, "bundle": int(getattr(job, "bundle", 0) or 0), "booked_ms": booked * 1e3, "waits": {k: list(v) for k, v in j.waits.items()}, "gates": dict(j.gates),
           "gate_eps": {g: [int(v[0]), float(v[1])] for g, v in j.gate_eps.items()}}
    t.done.append(rec)
    slow = wall_s > LINE_SLOW_S
    n = t.jobs
    if n <= LINE_FIRST or n % LINE_EVERY == 0 or slow:
        t.lines += 1
        logger.info("%s job=%d kind=%s mode=%s moves=%d wall_ms=%.1f work_ms=%.1f wakes=%d steps=%d waits=%s%s%s", MARK, j.id, j.kind, mode, j.moves,
                    wall_s * 1e3, j.work_s * 1e3, j.wakes, j.steps, ",".join(parts),
                    f" bundle={rec['bundle']}" if j.kind == "out" else "",
                    f" top={top[1]}:{top[0] * 1e3:.0f}" if slow and top[1] else "")
    effect_tick(d, t)


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# the step wrapper
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def _fp(d: Any) -> tuple:
    job = d.job
    return (d.state, id(job), int(getattr(job, "commit_pos", 0) or 0) if job is not None else 0, int(getattr(d, "records_sent", 0) or 0),
            bool(getattr(job, "land_sent", False)) if job is not None else False, bool(getattr(job, "prepared", False)) if job is not None else False,
            int(getattr(d, "jobs_done", 0) or 0))


def _book(j: JobTrace, point: str, a: float, b: float, known: bool) -> None:
    w = j.waits.get(point)
    if w is None:
        w = j.waits[point] = [0.0, 0.0, 0.0, 0.0]
    w[0] += a
    w[1] += b
    w[2 if known else 3] += 1.0


def _event_time(d: Any, j: JobTrace, cause: str, lo: float, hi: float) -> Optional[float]:
    """The moment the awaited event occurred, inside [lo, hi] -- None when not known."""
    ev: Optional[float] = None
    if cause == "staged":
        ev = float(d.__dict__.get("_staged_t", 0.0)) or None
    elif cause.startswith("ack_"):
        c = getattr(d, "control", None)
        acks = getattr(c, "_rev_ack", None) if c is not None else None
        if acks is not None:
            ev = acks.get(j.cause_n)
        if ev is None:
            try:
                from flliper.srt.layers.moe import formhp_ack_bell as _ab

                lp = float(_ab._DISP.get("last_t", 0.0))
                ts = float(getattr(c, "t_sent", 0.0) or 0.0)
                ev = lp if lp > ts > 0.0 else None
            except Exception:  # noqa: BLE001
                ev = None
    if ev is None or ev < lo or ev > hi:
        return None
    return ev


def _cause_of(d: Any, j: JobTrace, sk: Dict[str, int], before: Tuple[int, ...]) -> str:
    """``before`` = the counters of ``_SNAP_KEYS`` read before the step (a tuple: the gates, publish_busy, the lendack room_want_* of ``_WANTS``)."""
    ng = len(GATES)
    for i, g in enumerate(GATES):
        if sk.get(g, 0) > before[i]:
            return "gate_" + g
    for i, w in enumerate(_WANTS):
        if sk.get("room_want_" + w, 0) > before[ng + 1 + i]:
            return "gate_lendack_" + w
    c = getattr(d, "control", None)
    n_sent = int(getattr(c, "n_sent", 0) or 0) if c is not None else 0
    unacked = c is not None and n_sent > 0 and int(getattr(c, "_rung_n", -1)) != n_sent
    if sk.get("publish_busy", 0) > before[ng] or (unacked and d.state in (getattr(d, "PREPARED", ""), getattr(d, "COMMITTING", ""))):
        return "ack_" + _ack_kind(c)
    st = d.state
    if st in (getattr(d, "STAGING_DOWN", None), getattr(d, "STAGING_UP", None)):
        done = getattr(d, "_done", None)
        if done is not None and not done.is_set():
            return "staged"
        if unacked:
            return "ack_" + _ack_kind(c)
    if unacked:
        return "ack_" + _ack_kind(c)
    return "other"


def wrap_advance(fn: Callable[[Any], None]) -> Callable[[Any], None]:
    """The tracer around ``CascadeSwapDriver._advance`` (module bottom of formhp_swap_cascade). No job in flight: one dict lookup."""

    def advance(self: Any) -> None:
        t = self.__dict__.get("_rev")
        j = t.job if t is not None else None
        if j is None:
            fn(self)
            t = self.__dict__.get("_rev")
            if t is not None and t.job is not None and t.job.calls == 0:
                now = time.monotonic()   # the job was born inside this step (_launch -> begin_job): its first step
                _account(self, t, t.job, now, now, (), _ZERO_SNAP, born=True)
            return None
        t0 = time.monotonic()
        self.__dict__["_rev_step_t0"] = t0
        fp0 = _fp(self)
        sk = getattr(self, "skips", None)
        before = tuple(sk.get(k, 0) for k in _SNAP_KEYS) if isinstance(sk, dict) else _ZERO_SNAP   # review-relocev-s0s3-1109 B8: the 13 counters the cause reads, no dict copy
        try:
            fn(self)
        finally:
            _account(self, t, j, t0, time.monotonic(), fp0, before, born=False)
        return None

    advance.__wrapped__ = fn  # type: ignore[attr-defined]
    advance.__name__ = getattr(fn, "__name__", "_advance")
    return advance


def wrap_launch(fn: Callable[..., None]) -> Callable[..., None]:
    """The timing + bundle counter around ``CascadeSwapDriver._launch`` (delta review A1 + S4): ms of the plan application on the scheduler thread by mode and by "device busy";
    ``job.bundle`` = the index of this room 'out' job in the run of consecutive room 'out' jobs (D6: one job for every victim the caps allow, the rest the next one at once)."""

    def launch(self: Any, job: Any) -> None:
        t0 = time.perf_counter()
        try:
            fn(self, job)
        finally:
            try:
                if getattr(job, "room", None) == "out":
                    self._bundle_n = int(self.__dict__.get("_bundle_n", 0)) + 1
                    job.bundle = self._bundle_n
                else:
                    self._bundle_n = 0
                if on():
                    t = tracker(self, create=True)
                    mode = _mode_of(self)
                    t.launches.append((mode, bool(getattr(self, "_dev_busy", False)) or mode == "run", (time.perf_counter() - t0) * 1e3))
            except Exception:  # noqa: BLE001 -- an instrument
                pass

    launch.__wrapped__ = fn  # type: ignore[attr-defined]
    launch.__name__ = getattr(fn, "__name__", "_launch")
    return launch


def _close_episode(j: JobTrace) -> None:
    """eps-1110: fold the running gate episode into ``gate_eps`` (count + 1, longest = max) and leave no episode running. Pure bookkeeping."""
    g = j.gate_prev
    if g is None:
        return
    e = j.gate_eps.get(g)
    if e is None:
        j.gate_eps[g] = [1.0, j.gate_cur]
    else:
        e[0] += 1.0
        if j.gate_cur > e[1]:
            e[1] = j.gate_cur
    j.gate_prev = None
    j.gate_cur = 0.0


def _book_interval(d: Any, j: JobTrace, lo: float, hi: float, mode: str) -> None:
    """The interval [lo, hi] between two steps belongs to the cause the previous step ended with: an event wait (a = until the event occurred, b = until the host took it),
    a named gate, or ``other``."""
    if hi <= lo:
        return
    cause = j.cause or "other"
    if cause.startswith("gate_"):
        g = cause[5:]
        j.gates[g] = j.gates.get(g, 0.0) + (hi - lo)
        if j.gate_prev == g:
            j.gate_cur += hi - lo                      # the same gate held on: the episode continues
        else:
            _close_episode(j)                          # another cause (another gate, an event wait, other) ended the previous episode
            j.gate_prev = g
            j.gate_cur = hi - lo
    elif cause == "staged" or cause.startswith("ack_"):
        _close_episode(j)                              # an event wait interrupts the gate's hold: the running episode is over
        ev = _event_time(d, j, cause, lo, hi)
        if ev is None:
            _book(j, cause, hi - lo, 0.0, False)
        else:
            _book(j, cause, ev - lo, hi - ev, True)
    else:
        _close_episode(j)
        j.gates["other"] = j.gates.get("other", 0.0) + (hi - lo)
    j.mode_s[mode] = j.mode_s.get(mode, 0.0) + (hi - lo)


def _account(d: Any, t: Tracker, j: JobTrace, t0: float, t1: float, fp0: tuple, before: Tuple[int, ...], born: bool) -> None:
    """After one step: book the interval before it to the previous cause, the work of the step, and decide what the NEXT interval waits on."""
    t_acc = time.perf_counter()
    try:
        if not j.open or t.job is not j:
            return   # the job ended inside this step (end_job booked the rest)
        if d.job is None:
            t.dropped += 1   # dropped / cancelled without a commit end: its books are discarded, counted
            t.job = None
            return
        mode = _mode_of(d)
        if not born:
            _book_interval(d, j, j.last_end, t0, mode)
            j.work_s += t1 - t0
            j.mode_s[mode] = j.mode_s.get(mode, 0.0) + (t1 - t0)
        else:
            j.work_s += max(0.0, t1 - j.t0)
            j.mode_s[mode] = j.mode_s.get(mode, 0.0) + max(0.0, t1 - j.t0)
        j.calls += 1
        if int(d.__dict__.get("_rev_chain", 0)) == 0:
            j.wakes += 1
        progressed = born or _fp(d) != fp0
        if progressed:
            j.steps += 1
        sk = getattr(d, "skips", None)
        j.cause = _cause_of(d, j, sk if isinstance(sk, dict) else {}, before)
        c = getattr(d, "control", None)
        j.cause_n = int(getattr(c, "n_sent", 0) or 0) if c is not None else 0
        j.last_end = t1
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    finally:
        t.tracer_s += time.perf_counter() - t_acc
        t.tracer_n += 1


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# FEATURE-EFFECT
# ---------------------------------------------------------------------------------------------------------------------------------------------------
def _snapshot(t: Tracker) -> Tuple[float, float, List[Dict[str, Any]], Dict[str, float]]:
    """O(512) reference copies: the folding thread reads these, never the live books."""
    return float(t.jobs), float(t.dropped), list(t.done), dict(t.gate_totals)


def effect(t: Tracker, snap: Optional[Tuple[float, float, List[Dict[str, Any]], Dict[str, float]]] = None) -> Dict[str, float]:
    from flliper.srt import formhp_vram_haus as _vh

    jobs, dropped, recs, gate_totals = snap if snap is not None else _snapshot(t)
    out: Dict[str, float] = {"jobs": jobs, "dropped": dropped}
    for m in MODES:
        js = [(r["moves"], r["wall_ms"]) for r in recs if r["mode"] == m and r["moves"] >= 1]
        fixed, per = _vh.fit_move_cost(js) if js else (0.0, 0.0)
        out[f"fit_fixed_ms_{m}"] = float(fixed)
        out[f"fit_ms_per_move_{m}"] = float(per)
        out[f"jobs_{m}"] = float(len(js))
    mpw = [r["moves"] / max(1, r["wakes"]) for r in recs]
    spw = [r["steps"] / max(1, r["wakes"]) for r in recs]
    pk = [x for r in recs for x in r["pickup_ms"]]
    out["moves_per_wake_p50"] = _pct(mpw, 0.5)
    out["steps_per_wake_p50"] = _pct(spw, 0.5)
    out["pickup_ms_p50"] = _pct(pk, 0.5)
    out["pickup_ms_p90"] = _pct(pk, 0.9)
    out["wall_ms_p50"] = _pct([r["wall_ms"] for r in recs], 0.5)
    out["work_ms_p50"] = _pct([r["work_ms"] for r in recs], 0.5)
    for g, s in sorted(gate_totals.items(), key=lambda kv: -kv[1])[:1]:
        out["top_gate_s"] = float(s)
    # delta review A1: the plan application on the scheduler thread (ms per launch)
    ls = [ms for _m, _r, ms in list(t.launches)]
    out["launch_n"] = float(len(ls))
    out["launch_ms_p50"], out["launch_ms_p99"], out["launch_ms_max"] = _pct(ls, 0.5), _pct(ls, 0.99), max(ls) if ls else 0.0
    for m in MODES:
        out[f"launch_ms_p99_{m}"] = _pct([ms for mm, _r, ms in list(t.launches) if mm == m], 0.99)
    run = [ms for _m, r, ms in list(t.launches) if r]
    out["launch_running_n"] = float(len(run))
    out["launch_ms_p99_running"] = _pct(run, 0.99)   # the decision value of the acceptance: <= 0.5 ms
    out["tracer_us_per_step"] = (t.tracer_s / t.tracer_n * 1e6) if t.tracer_n else 0.0   # risk 4: what the tracer itself costs per step
    out["tracer_steps"] = float(t.tracer_n)
    out["bundle_max"] = float(max([r.get("bundle", 0) for r in recs] or [0]))
    return out


def effect_tick(d: Any, t: Tracker, now: Optional[float] = None) -> bool:
    """Every FE_PERIOD_S: the fold (fits, sorts over up to 512 jobs) runs on a short-lived daemon thread over a snapshot -- review-relocev-s0s3-1109 B8: it used to run inside
    ``end_job``, i.e. on the scheduler thread in the commit's tick. The scheduler thread pays the snapshot (reference copies) only."""
    n = time.monotonic() if now is None else float(now)
    if n - t.fe_t < FE_PERIOD_S:
        return False
    t.fe_t = n
    th = t.__dict__.get("_fold_thread") if hasattr(t, "__dict__") else getattr(t, "_fold_thread", None)
    if th is not None and th.is_alive():
        return False
    try:
        snap = _snapshot(t)

        def fold() -> None:
            try:
                from flliper.srt import feature_effect_lines as _fel

                _fel.reloc_event(effect(t, snap))
            except Exception:  # noqa: BLE001 -- an instrument
                pass

        th = threading.Thread(target=fold, name="formhp-reloc-ev-fold", daemon=True)
        t._fold_thread = th
        th.start()
        return True
    except Exception:  # noqa: BLE001
        return False


def reset_for_tests() -> None:
    _CFG["on"] = None
    _CFG["said"] = False
    _PLAN.update(submit=0.0, ready=0.0)
