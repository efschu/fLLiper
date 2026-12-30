# SPDX-License-Identifier: Apache-2.0
"""FEATURE-EFFECT (strand 6 telemetry): every feature states its
effect hypothesis and reports what it measures; once per window (default 60 s) ONE line per feature that had data in the window:

  FEATURE-EFFECT name=<feature> active=<n> metric=<name> p50=<v> p90=<v> max=<v> n=<samples> target=<v> physics=<v> cost=<text>
                 verdict=OK|AT_PHYSICS|IMPL_GAP|NO_EFFECT|HARM why=<one clause> [<feature fields>] window_s=<s>


Verdicts (default rule, a feature may give its own): OK = the window's p90 meets the target; AT_PHYSICS = it misses the target but sits within
``AT_PHYSICS_TOL`` of the physical bound (the target is not reachable, the implementation is at the limit); IMPL_GAP = it misses the target and
is further from the physics than that (the implementation leaves time on the table); NO_EFFECT / HARM need a reference -- the same metric with
the feature off or the previous boot -- and come from the feature's own rule or from the evaluator (devtools: the previous boot's value).
A pure INSTRUMENT may instead let its own rule emit a FINDING label -- a named reading that grades nothing (e.g. kvstream-miss's RING / OVERLAP:
which lever the window's data speaks for). The gauge maps any label outside the five graded codes to -1 ("unclassified") BY DESIGN; consumers of
``verdict=`` treat unknown labels as findings, never as parser errors (formhp-instruments, boot_check, feature_effect_eval all do).

Cost on the scheduler thread: ``observe`` / ``count`` append to a list / bump a counter under an uncontended lock; ``tick`` is one clock read
and a compare; the sorting and the line happen once per window. Never raises into the caller.

Switch: ``FLLIPER_FEATURE_EFFECT`` (default ON, rule 14.10.; 0 = no lines), window ``FLLIPER_FEATURE_EFFECT_WINDOW_S`` (60).

formhp-fe-side-1106 (230dg STALLCATCH, py-spy MainThread at ``formhp_side_elastic.effect`` inside the round tick: the hand-over goes
by mailbox, nobody waits, it is taken at the next boundary; design rules §3c): once the server arms
the side thread (:func:`start_side`, ``FLLIPER_FEATURE_EFFECT_SIDE`` default ON) the round path only books: ``observe`` / ``count`` take
``_LOCK`` WITHOUT waiting -- a busy lock puts the value into the mailbox ``_PENDING`` that the next holder merges -- and a due window only
wakes the thread ``feature-effect-side``, which runs the collectors (:func:`add_collector`: instruments that read their stats off the round
path, every ``FLLIPER_FEATURE_EFFECT_COLLECT_S`` = 1 s and before each close) and closes the window (evaluation, lines, gauges). The window's
snapshot swaps the records out (no copy under the lock). Without the armed thread (tests, a failed start) the window closes inline as
before. Own line: FEATURE-EFFECT ``fe_side`` (the close ms moved off the round path, hand-overs, mailbox merges, drops, inline closes).

nemochonk-1223 (c12 / c13: with 1 or 8 sessions alike, the decode stood still 150-235 ms in the second the table was written): the thread's only
starter sat in the KV elastic tick behind ``installed()``, so a model without KV elastic never had it and the scheduler thread closed the window
itself. Every rank arms it at its start now (``run_scheduler_process``). The close runs in slices: after ``SLICE_S`` of work the thread sleeps
``PAUSE_S`` (:func:`breathe`, also between two percentiles and from a verdict's own long loop), so the round thread never queues for the GIL behind a
whole table. One feature whose verdict fails costs its own line, not the lines behind it.

First feature: ``sched-plan`` -- the
scheduler thread's time per prefill pass before its run (FORMHP-PFGAP sched_ms and its spans), target <= 10 ms a pass, physics = pure CPU
bookkeeping without a wait (every component > 1 ms = IMPL_GAP), see :func:`observe_plan`.

Fremdprojekte: Prometheus client histograms / OpenTelemetry metrics (Apache-2.0) were looked at -- both need an exporter process or an HTTP
endpoint inside the scheduler; the rig's path is log lines -> the watchman -> VictoriaMetrics (the weg2_* series), so a log line per window
is the interface and nothing is imported here.
"""

from __future__ import annotations

import collections
import fnmatch
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FEATURE-EFFECT"
VERDICTS = ("OK", "AT_PHYSICS", "IMPL_GAP", "NO_EFFECT", "HARM")
#: a metric within this fraction above the physical bound counts as AT the physics (lower-is-better metrics)
AT_PHYSICS_TOL = 0.25
#: samples kept per metric and window (a window with more keeps every k-th: the percentiles stay representative, the memory bounded)
MAX_SAMPLES = 4096


def on() -> bool:
    return str(os.environ.get("FLLIPER_FEATURE_EFFECT", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def window_s() -> float:
    try:
        return max(1.0, float(os.environ.get("FLLIPER_FEATURE_EFFECT_WINDOW_S", "") or 60.0))
    except ValueError:
        return 60.0


def pct(vals: Sequence[float], q: float) -> float:
    """The q-quantile (0..1) of ``vals`` by linear interpolation (numpy's default); 0.0 for none."""
    if not vals:
        return 0.0
    breathe(len(vals) * SORT_S)
    return _pct_sorted(sorted(float(v) for v in vals), q)


def _pct_sorted(s: Sequence[float], q: float) -> float:
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    x = q * (len(s) - 1)
    lo = int(x)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (x - lo)


def fmt(v: float) -> str:
    v = float(v)
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


@dataclass
class Hypothesis:
    """What the feature promises: ``metric`` (name of the main measured quantity, with its unit), ``target`` (the value the feature should
    reach), ``physics`` (the physical bound of that quantity, a DERIVED lower bound -- bytes / bandwidth, a measured kernel floor -- or None =
    unknown: then the verdict is judged against the target only; review 65), ``physics_src`` (how the bound is derived, or why it is
    unknown), ``cost`` (the expected price, text), ``lower_is_better`` (the direction)."""

    name: str
    metric: str
    target: float
    physics: Optional[float]
    cost: str = "-"
    lower_is_better: bool = True
    physics_src: str = "unknown"


@dataclass
class Feature:
    hyp: Hypothesis
    samples: Dict[str, List[float]] = field(default_factory=dict)
    seen: Dict[str, int] = field(default_factory=dict)
    counters: Dict[str, float] = field(default_factory=dict)
    active: Optional[int] = None
    #: (feature, window_s) -> (verdict, why, extra fields text); None = the default rule on the main metric
    verdict_fn: Optional[Callable[["Feature", float], Tuple[str, str, str]]] = None
    #: (feature, window_s) -> (physics value or None, derivation) measured at the window: a bound derived from this window's own data
    physics_fn: Optional[Callable[["Feature", float], Tuple[Optional[float], str]]] = None
    #: formhp-fefix-1109: the key (or an fnmatch pattern, e.g. ``tok_s:*``) of the main quantity for an instrument that books under other keys than
    #: ``metric``; None = ``metric`` when it has data, else derived from the booked samples (see :func:`main_of`)
    main_key: Optional[str] = None

    def clear(self) -> None:
        self.samples.clear()
        self.seen.clear()
        self.counters.clear()

    def swap_out(self) -> "Feature":
        """formhp-fe-side-1106: the window's snapshot without copying under the lock -- the records move to the snapshot, fresh ones stay."""
        g = Feature(self.hyp, self.samples, self.seen, self.counters, self.active, self.verdict_fn, self.physics_fn, self.main_key)
        self.samples, self.seen, self.counters = {}, {}, {}
        return g


_LOCK = threading.Lock()
_FEATURES: Dict[str, Feature] = {}
_STATE: Dict[str, Any] = {"t0": None, "lines": 0, "said_fail": False}
#: the window clock (tests replace it)
_clock = time.monotonic

# -- formhp-fe-side-1106: the mailbox, the collectors and the side thread ---------------------------------------------------------------
#: ops booked while ``_LOCK`` was busy: (kind, feature, key, value), merged by the next holder (deque append / popleft are atomic)
PENDING_MAX = 65536
_PENDING: "collections.deque[Tuple[str, Feature, str, float]]" = collections.deque()
#: instruments read their stats on the side thread (formhp_side_elastic.effect & co.), never on the round path
_COLLECTORS: List[Callable[[], None]] = []
_SIDE: Dict[str, Any] = {"thread": None, "wake": threading.Event(), "stop": threading.Event(), "failed": False, "said": False,
                         "handovers": 0, "merged": 0, "dropped": 0, "inline_closes": 0, "collect_errors": 0, "asked": None}
_TLS = threading.local()
SIDE_NAME = "fe_side"
SIDE_THREAD = "feature-effect-side"
#: nemochonk-1223: the side thread works at most this long at a stretch, then sleeps ``PAUSE_S`` without the GIL. Every GIL release of the round
#: thread (a launch, a wait, a read) queues behind a thread that is busy in Python, so a table in ONE piece costs the round its whole CPU time
SLICE_S = 0.0005
PAUSE_S = 0.003
#: what one value of a percentile's sort costs (measured: 4096 values 0.35 ms); a sort is one C call nobody can interrupt, so it is counted BEFORE it runs
SORT_S = 1e-7
#: features whose verdict failed, named once each
_FAILED: Dict[str, int] = {}


def side_on() -> bool:
    return str(os.environ.get("FLLIPER_FEATURE_EFFECT_SIDE", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def collect_s() -> float:
    try:
        return max(0.05, float(os.environ.get("FLLIPER_FEATURE_EFFECT_COLLECT_S", "") or 1.0))
    except ValueError:
        return 1.0


def side_alive() -> bool:
    th = _SIDE["thread"]
    return th is not None and th.is_alive()


def _on_side() -> bool:
    return _SIDE["thread"] is not None and threading.current_thread() is _SIDE["thread"]


def on_side() -> bool:
    """The caller runs on the side thread (a collector whose work may never fall back onto the round path asks)."""
    return _on_side()


def add_collector(fn: Callable[[], None]) -> None:
    """``fn`` runs on the side thread every ``collect_s`` and right before a window closes (idempotent; list append is atomic)."""
    if fn not in _COLLECTORS:
        _COLLECTORS.append(fn)


def breathe(ahead_s: float = 0.0) -> None:
    """nemochonk-1223: ends the side thread's slice once it ran ``SLICE_S``, or would with the ``ahead_s`` of work that comes next: a sleep of
    ``PAUSE_S`` without the GIL. Called between two features, before every percentile and from a verdict's own long loop; a no-op on every other
    thread and inside a collector (it may hold its instrument's lock)."""
    t = getattr(_TLS, "slice_t", None)
    if t is not None and time.perf_counter() - t + ahead_s >= SLICE_S:
        time.sleep(PAUSE_S)
        _TLS.slice_t = time.perf_counter()


def _slices(on_: bool) -> None:
    _TLS.slice_t = time.perf_counter() if on_ and _on_side() else None


def _run_collectors() -> None:
    _TLS.in_tick = True   # the collectors' own counts never close a window from inside the close
    try:
        for fn in list(_COLLECTORS):
            t = time.perf_counter()
            try:
                fn()
            except Exception:  # noqa: BLE001 -- an instrument never breaks the side thread
                _SIDE["collect_errors"] += 1
            if _on_side() and time.perf_counter() - t >= SLICE_S:   # between two collectors, never inside one
                time.sleep(PAUSE_S)
    finally:
        _TLS.in_tick = False


def _pin_side(last: Any) -> Any:
    """The side thread onto the background cpus, again whenever the reserved set changed (it starts before the CPU tier and the scheduler's own core
    are claimed). Not niced: preempted while it holds the GIL it would keep the round waiting. Returns the reserved set it stands for."""
    try:
        from flliper.srt import formhp_bg_pin as bg

        now = tuple(bg.reserved_cpus())
        if now != last:
            bg.pin_background_thread(SIDE_THREAD, nice=0)
        return now
    except Exception:  # noqa: BLE001 -- a placement never stops the thread
        return last


def _side_loop(stop: threading.Event, wake: threading.Event) -> None:
    pinned: Any = ()
    while not stop.is_set():
        wake.wait(collect_s())
        wake.clear()
        if stop.is_set():
            break
        pinned = _pin_side(pinned)
        try:
            _run_collectors()
            tick()
        except Exception:  # noqa: BLE001 -- tick names its own failure once
            pass


_START_LOCK = threading.Lock()


def _side_count(key: str) -> None:
    """review s24 L1: a side counter booked like any count (no lost update against the side thread's transfer); before the side feature
    exists the plain field (transferred at the next close)."""
    f = _FEATURES.get(SIDE_NAME)
    if f is not None:
        _book("c", f, key, 1.0)
    else:
        _SIDE[key] += 1


def start_side() -> bool:
    """Arms the side thread (idempotent, cheap when alive): True = the window closes and the collectors run there, never on the caller."""
    if side_alive():
        return True
    if _SIDE["failed"] or not on() or not side_on():
        return False
    with _START_LOCK:  # review s24 L8: two first callers never start two loopers
        if side_alive():
            return True
        return _start_side_locked()


def _start_side_locked() -> bool:
    stop, wake = threading.Event(), _SIDE["wake"]
    th = threading.Thread(target=_side_loop, args=(stop, wake), name=SIDE_THREAD, daemon=True)
    try:
        th.start()
    except Exception as exc:  # noqa: BLE001 -- no thread: the window closes inline as before, named once
        _SIDE["failed"] = True
        logger.warning("%s SIDE not started (%s: %s): the window closes on the caller's thread", MARK, type(exc).__name__, exc)
        return False
    _SIDE.update(thread=th, stop=stop)
    if not _SIDE["said"]:
        _SIDE["said"] = True
        logger.info("%s SIDE ON thread=feature-effect-side collect_s=%.2f (the window's close and the collectors off the round path; "
                    "count/observe never wait: a busy lock books into the mailbox; FLLIPER_FEATURE_EFFECT_SIDE=0 = inline)", MARK, collect_s())
    _register_side()
    return True


def stop_side(timeout: float = 2.0) -> None:
    th = _SIDE["thread"]
    _SIDE["stop"].set()
    _SIDE["wake"].set()
    if th is not None and th is not threading.current_thread():
        th.join(timeout)
    _SIDE.update(thread=None, stop=threading.Event())
    _SIDE["wake"].clear()


def _side_verdict(f: "Feature", win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    inl, drop = int(c.get("inline_closes", 0)), int(c.get("dropped", 0))
    extra = (f"handovers={int(c.get('handovers', 0))} mailbox_merged={int(c.get('merged', 0))} dropped={drop} inline_closes={inl} "
             f"collect_errors={int(c.get('collect_errors', 0))} collect_ms={float(c.get('collect_ms', 0.0)):.2f}")
    if inl or drop:
        return "IMPL_GAP", f"{inl} window closes on the round path, {drop} values dropped from a full mailbox", extra
    return "OK", "every window closed on the side thread, the round path only booked", extra


def _register_side() -> None:
    register(SIDE_NAME, "close_ms_off_round_path", 0.0, None, cost="side_thread", lower_is_better=False,
             physics_src="the window's evaluation / lines / gauges moved to feature-effect-side", verdict_fn=_side_verdict)


def register(name: str, metric: str, target: float, physics: Optional[float], cost: str = "-", *, lower_is_better: bool = True,
             physics_src: str = "unknown", verdict_fn: Optional[Callable[[Feature, float], Tuple[str, str, str]]] = None,
             physics_fn: Optional[Callable[[Feature, float], Tuple[Optional[float], str]]] = None, main_key: Optional[str] = None) -> Feature:
    """Register (idempotent: the first registration of a name holds) a feature's hypothesis; returns its record. ``main_key``: the key (or an
    fnmatch pattern) the instrument books its main quantity under when that is not ``metric`` (formhp-fefix-1109)."""
    with _LOCK:
        f = _FEATURES.get(name)
        if f is None:
            f = _FEATURES[name] = Feature(Hypothesis(name, metric, float(target), None if physics is None else float(physics), str(cost),
                                                     bool(lower_is_better), str(physics_src)),
                                          verdict_fn=verdict_fn, physics_fn=physics_fn, main_key=main_key)
        return f


def _maybe_flush() -> None:
    """Review 65: the window closes wherever a value arrives -- a decode-only feature never waits for a prefill pass's tick.
    formhp-fe-side-1106: with the side thread armed a due window only wakes it (the caller never evaluates)."""
    if getattr(_TLS, "in_tick", False):
        return
    t0 = _STATE["t0"]
    if t0 is None:
        _STATE["t0"] = _clock()
    elif _clock() - t0 >= window_s():
        tick()


def _book_locked(kind: str, f: Feature, key: str, v: float) -> None:
    if kind == "c":
        f.counters[key] = f.counters.get(key, 0.0) + float(v)
    elif kind == "o":
        n = f.seen.get(key, 0) + 1
        f.seen[key] = n
        lst = f.samples.setdefault(key, [])
        if len(lst) < MAX_SAMPLES:
            lst.append(float(v))
        elif n % max(1, n // MAX_SAMPLES) == 0:
            lst[n % MAX_SAMPLES] = float(v)   # bounded: the list never grows past MAX_SAMPLES (a spread replacement)
    else:  # "s": a component span of observe_plan (no seen count, append while room)
        lst = f.samples.setdefault(key, [])
        if len(lst) < MAX_SAMPLES:
            lst.append(float(v))


def _merge_locked() -> None:
    k = 0
    while True:
        try:
            op = _PENDING.popleft()
        except IndexError:
            break
        _book_locked(*op)
        k += 1
    _SIDE["merged"] += k


def _book(kind: str, f: Feature, key: str, v: float) -> None:
    """formhp-fe-side-1106: never waits -- a busy ``_LOCK`` (the side thread's snapshot, another booker) puts the op into the mailbox."""
    if _LOCK.acquire(blocking=False):
        try:
            if _PENDING:
                _merge_locked()
            _book_locked(kind, f, key, v)
        finally:
            _LOCK.release()
    elif len(_PENDING) < PENDING_MAX:
        _PENDING.append((kind, f, key, float(v)))
    else:
        _SIDE["dropped"] += 1


def observe(name: str, value: float, key: str = "metric") -> None:
    """One measured value of feature ``name`` (``key`` = 'metric' for the main quantity, other keys for its components)."""
    if not on():
        return
    try:
        f = _FEATURES.get(name)
        if f is None:
            return
        _book("o", f, key, value)
        _maybe_flush()
    except Exception:  # noqa: BLE001 -- an instrument never breaks its caller
        pass


def count(name: str, key: str, n: float = 1.0) -> None:
    if not on():
        return
    f = _FEATURES.get(name)
    if f is None:
        return
    _book("c", f, key, n)
    _maybe_flush()


def set_active(name: str, n: int) -> None:
    f = _FEATURES.get(name)
    if f is not None:
        f.active = int(n)


def peek(name: str) -> Optional[Feature]:
    """einecode S2: a COPY of feature ``name``'s OPEN window (nothing closed, nothing cleared, the mailbox merged first) for a reader that wants the figures so
    far -- the V100 peer prints a transition's line at its first notes without waiting for the window; None = the feature is not registered."""
    f = _FEATURES.get(name)
    if f is None:
        return None
    with _LOCK:
        if _PENDING:
            _merge_locked()
        return Feature(f.hyp, {k: list(v) for k, v in f.samples.items()}, dict(f.seen), dict(f.counters), f.active, f.verdict_fn, f.physics_fn, f.main_key)


def peek_line(name: str) -> Optional[str]:
    """The line of feature ``name`` for its open window (:func:`peek`), through the same evaluator and formatter as the window's close; None = no data."""
    g = peek(name)
    if g is None:
        return None
    t0 = _STATE["t0"]
    return line_for(g, (_clock() - t0) if t0 is not None else 0.0)


def physics_of(f: Feature, win_s: float = 0.0) -> Tuple[Optional[float], str]:
    """The window's physical bound: the feature's measured derivation (``physics_fn``) when it gives one, else the hypothesis' value."""
    if f.physics_fn is not None:
        try:
            v, src = f.physics_fn(f, win_s)
            if v is not None:
                return float(v), str(src)
        except Exception:  # noqa: BLE001
            pass
    return f.hyp.physics, f.hyp.physics_src


def _keys_of(f: Feature, spec: str) -> List[str]:
    if any(ch in spec for ch in "*?["):
        return sorted(k for k, v in f.samples.items() if v and fnmatch.fnmatchcase(k, spec))
    return [spec] if f.samples.get(spec) else []


def main_of(f: Feature) -> Tuple[List[str], List[float], int]:
    """formhp-fefix-1109: the keys, the samples and the count of the window's MAIN quantity. Order: the instrument's own ``main_key`` (a key or an
    fnmatch pattern; matching keys are pooled) when it has data, else ``metric`` when it has data, else DERIVED -- the booked key with the most
    observations (ties: the smaller name). An instrument that books only under other keys (v100-events ``ms:*``, pf2-prefill ``tok_s:*``,
    v100-lane ``*_gbps:*``) thus shows its real figures at the head of the line instead of active=0 / p50=0.00. No sample at all: ([], [], 0)."""
    keys: List[str] = _keys_of(f, f.main_key) if f.main_key else []
    if not keys and f.samples.get("metric"):
        keys = ["metric"]
    if not keys:
        cand = [k for k, v in f.samples.items() if v]
        if cand:
            keys = [max(sorted(cand), key=lambda k: f.seen.get(k, len(f.samples[k])))]
    vals: List[float] = []
    n = 0
    for k in keys:
        vals.extend(f.samples[k])
        n += f.seen.get(k, len(f.samples[k]))
    return keys, vals, n


def default_verdict(f: Feature, win_s: float = 0.0) -> Tuple[str, str]:
    h = f.hyp
    phys, _src = physics_of(f, win_s)
    v = pct(main_of(f)[1], 0.9)
    ph = "unknown" if phys is None else fmt(phys)
    if h.lower_is_better:
        if v <= h.target:
            return "OK", f"p90 {fmt(v)} <= target {fmt(h.target)}"
        if phys is not None and h.target < phys and v <= phys * (1.0 + AT_PHYSICS_TOL):
            return "AT_PHYSICS", f"p90 {fmt(v)} misses target {fmt(h.target)} but sits at the physics {ph}"
        return "IMPL_GAP", f"p90 {fmt(v)} > target {fmt(h.target)} (physics {ph})"
    if v >= h.target:
        return "OK", f"p90 {fmt(v)} >= target {fmt(h.target)}"
    if phys is not None and h.target > phys and v >= phys * (1.0 - AT_PHYSICS_TOL):
        return "AT_PHYSICS", f"p90 {fmt(v)} misses target {fmt(h.target)} but sits at the physics {ph}"
    return "IMPL_GAP", f"p90 {fmt(v)} < target {fmt(h.target)} (physics {ph})"


def evaluate(f: Feature, win_s: float) -> Optional[Dict[str, Any]]:
    """The window's figures of ``f``: p50 / p90 / max / n of the main metric, the verdict with its reason and the feature's extra fields
    (None = no data in the window). formhp-fefix-1109: data = a sample under ANY key or a counter (the gate used to look at ``metric`` only: an
    instrument booking under other keys never printed); the head's figures read the main quantity (:func:`main_of`)."""
    if not any(f.samples.values()) and not f.counters:
        return None
    extra = ""
    if f.verdict_fn is not None:
        verdict, why, extra = f.verdict_fn(f, win_s)
    else:
        verdict, why = default_verdict(f, win_s)
    phys, src = physics_of(f, win_s)
    _keys, m, n = main_of(f)   # AFTER the verdict: a verdict_fn may write the window's 'metric' itself (solo-e1 overwrites it with the window total)
    breathe(len(m) * SORT_S)
    m = sorted(float(v) for v in m)   # nemochonk-1223: once for p50, p90 and max
    return {"physics": phys, "physics_src": src, "p50": _pct_sorted(m, 0.5), "p90": _pct_sorted(m, 0.9), "max": m[-1] if m else 0.0, "n": n,
            "active": f.active if f.active is not None else n, "verdict": verdict, "why": why, "extra": extra}


def line_for(f: Feature, win_s: float, ev: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """The window's line of ``f`` (None = no data in the window)."""
    ev = ev if ev is not None else evaluate(f, win_s)
    if ev is None:
        return None
    h = f.hyp
    why = str(ev["why"]).replace(" ", "_")
    extra = ev["extra"]
    return (f"{MARK} name={h.name} active={ev['active']} metric={h.metric} p50={fmt(ev['p50'])} p90={fmt(ev['p90'])} "
            f"max={fmt(ev['max'])} n={ev['n']} target={fmt(h.target)} "
            f"physics={'unknown' if ev['physics'] is None else fmt(ev['physics'])} physics_src={str(ev['physics_src']).replace(' ', '_')} "
            f"cost={h.cost.replace(' ', '_')} verdict={ev['verdict']} why={why}{(' ' + extra) if extra else ''} window_s={win_s:.0f}")


# -- VictoriaMetrics: the same path as the weg2_* series (prometheus multiprocess gauges on the server's /metrics, --enable-metrics;
#    pdflip/rank_metrics.py) -- set once per window, armed only where PROMETHEUS_MULTIPROC_DIR is set ---------------------------------
VERDICT_CODE = {"OK": 0, "AT_PHYSICS": 1, "NO_EFFECT": 2, "IMPL_GAP": 3, "HARM": 4}
_PROM: Dict[str, Any] = {"g": None, "off": False, "errors": 0}


def set_rank(rank: Any) -> None:
    """The process' rank label for the gauges (the host tp0; a peer its own)."""
    _STATE["rank"] = str(rank)


def rank_label() -> str:
    r = _STATE.get("rank")
    if r is not None:
        return str(r)
    return str(os.environ.get("FLLIPER_FEATURE_EFFECT_RANK") or os.environ.get("LOCAL_RANK") or os.environ.get("RANK") or "-")


def _prom() -> Optional[Dict[str, Any]]:
    if _PROM["g"] is not None or _PROM["off"]:
        return _PROM["g"]
    if not os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        _PROM["off"] = True
        return None
    try:
        from prometheus_client import Gauge

        # review 65: liveall keeps every process' value (a peer's feature is not hidden behind the host's max), plus a readable rank label
        mk = lambda n, d, lb: Gauge(n, d, lb, multiprocess_mode="liveall")  # noqa: E731
        _PROM["g"] = {
            "p50": mk("weg2_feature_effect_p50", "FEATURE-EFFECT main metric p50 of the last window", ["name", "rank"]),
            "p90": mk("weg2_feature_effect_p90", "FEATURE-EFFECT main metric p90 of the last window", ["name", "rank"]),
            "max": mk("weg2_feature_effect_max", "FEATURE-EFFECT main metric max of the last window", ["name", "rank"]),
            "target": mk("weg2_feature_effect_target", "FEATURE-EFFECT hypothesis target", ["name", "rank"]),
            "physics": mk("weg2_feature_effect_physics", "FEATURE-EFFECT derived physical bound (absent = unknown)", ["name", "rank"]),
            "verdict": mk("weg2_feature_effect_verdict_code", "FEATURE-EFFECT verdict 0 OK 1 AT_PHYSICS 2 NO_EFFECT 3 IMPL_GAP 4 HARM",
                          ["name", "rank"]),
            "comp": mk("weg2_feature_effect_component_p90", "FEATURE-EFFECT component p90 of the last window", ["name", "rank", "component"]),
        }
    except Exception:  # noqa: BLE001 -- no client / a registry clash: the log line stays the record
        _PROM["off"] = True
        _PROM["errors"] += 1
    return _PROM["g"]


def _export(f: Feature, ev: Dict[str, Any]) -> None:
    g = _prom()
    if g is None:
        return
    try:
        n, rk = f.hyp.name, rank_label()
        for k in ("p50", "p90", "max"):
            g[k].labels(n, rk).set(float(ev[k]))
        g["target"].labels(n, rk).set(f.hyp.target)
        if ev.get("physics") is not None:
            g["physics"].labels(n, rk).set(float(ev["physics"]))
        g["verdict"].labels(n, rk).set(VERDICT_CODE.get(ev["verdict"], -1))
        main = set(main_of(f)[0])
        for c, vals in f.samples.items():
            if c != "metric" and c not in main and vals:
                g["comp"].labels(n, rk, c).set(pct(vals, 0.9))
    except Exception:  # noqa: BLE001
        _PROM["errors"] += 1


def tick(now: Optional[float] = None) -> List[str]:
    """Closes the window when it is due: one line per feature with data, then every record cleared. Cheap when not due. Returns the lines."""
    if not on():
        return []
    t = _clock() if now is None else float(now)
    t0 = _STATE["t0"]
    if t0 is None:
        _STATE["t0"] = t
        return []
    win = t - t0
    if win < window_s():
        return []
    if side_alive() and not _on_side():   # formhp-fe-side-1106: the caller (the round path) hands the close over and goes on
        if _SIDE["asked"] != t0:          # nemochonk-1223: once per window; its later bookings until the close pay this compare only
            _SIDE["asked"] = t0
            _side_count("handovers")
            _SIDE["wake"].set()
        return []
    if getattr(_TLS, "in_tick", False):
        return []
    out: List[str] = []
    _TLS.in_tick = True
    try:
        tc0 = time.perf_counter()
        if _COLLECTORS:
            _run_collectors()
            _TLS.in_tick = True
        tc1 = time.perf_counter()
        with _LOCK:
            if _STATE["t0"] != t0:      # another thread closed this window meanwhile
                return []
            if _PENDING:
                _merge_locked()
            _STATE["t0"] = t
            side = _FEATURES.get(SIDE_NAME)
            if side is not None:        # the side's own window figures (booked under the held lock, before the swap)
                for k in ("handovers", "merged", "dropped", "inline_closes", "collect_errors"):
                    if _SIDE[k]:
                        side.counters[k] = side.counters.get(k, 0.0) + float(_SIDE[k])
                        _SIDE[k] = 0
                if _COLLECTORS:
                    side.counters["collect_ms"] = side.counters.get("collect_ms", 0.0) + (tc1 - tc0) * 1e3
            snaps = [f.swap_out() for f in _FEATURES.values()]
        if _SIDE["said"] and not _on_side():   # armed once, but this close ran on the caller (the side thread is gone)
            _side_count("inline_closes")
        _slices(True)
        for g in snaps:
            got = _line_of(g, win)
            if got is not None:
                out.append(got[1])
                logger.info(got[1])
                _export(g, got[0])
            breathe()
        _STATE["lines"] += len(out)
        if _on_side() and SIDE_NAME in _FEATURES:   # the close's own ms, booked into the next window
            _book("o", _FEATURES[SIDE_NAME], "metric", (time.perf_counter() - tc0) * 1e3)
    except Exception as exc:  # noqa: BLE001
        if not _STATE["said_fail"]:
            _STATE["said_fail"] = True
            logger.warning("%s window failed (%s: %s); the instrument keeps quiet after this", MARK, type(exc).__name__, exc)
    finally:
        _slices(False)
        _TLS.in_tick = False
    return out


def _line_of(g: Feature, win: float) -> Optional[Tuple[Dict[str, Any], str]]:
    """nemochonk-1223: (figures, line) of one closed feature, None = no data. A verdict that reads its instrument's live state may meet it changing
    size under the round thread (RuntimeError): read again. Any other failure costs this feature's line only and is named once per feature."""
    for again in (True, True, False):
        try:
            ev = evaluate(g, win)
            ln = line_for(g, win, ev)
            return (ev, ln) if ln else None
        except Exception as exc:  # noqa: BLE001 -- an instrument
            if again and isinstance(exc, RuntimeError):
                continue
            name = g.hyp.name
            _FAILED[name] = _FAILED.get(name, 0) + 1
            if _FAILED[name] == 1:
                logger.warning("%s name=%s has no line in this window (%s: %s); the other features' lines follow, named once per feature",
                               MARK, name, type(exc).__name__, exc)
            return None
    return None


def reset_for_tests() -> None:
    stop_side()
    with _LOCK:
        _FEATURES.clear()
        _STATE.update(t0=None, lines=0, said_fail=False)
        _STATE.pop("rank", None)
        _PENDING.clear()
        del _COLLECTORS[:]
        _SIDE.update(failed=False, said=False, handovers=0, merged=0, dropped=0, inline_closes=0, collect_errors=0, asked=None)
        _FAILED.clear()


# ======================================================================================================================================
# sched-plan: the scheduler thread's planning time per prefill pass (FORMHP-PFGAP)
# ======================================================================================================================================
PLAN = "sched-plan"
PLAN_COMPONENTS = ("tick", "fit", "room", "grow", "refit", "prep", "other")
#: the hypothesis: <= 10 ms a pass; physics = pure CPU bookkeeping without a wait; any component > 1 ms = IMPL_GAP
PLAN_TARGET_MS = 10.0
PLAN_COMPONENT_MS = 1.0
#: review 65: no derived lower bound of a pass's planning exists (no measured floor of the bookkeeping): physics unknown, the verdict is judged
#: against the target and the per-component limit only
PLAN_PHYSICS_MS = None


def _plan_verdict(f: Feature, win_s: float) -> Tuple[str, str, str]:
    m = f.samples.get("metric", [])
    p90 = pct(m, 0.9)
    parts, gaps = [], []
    for c in PLAN_COMPONENTS:
        vals = f.samples.get(c, [])
        if not vals:
            continue
        c50, c90, cmx = pct(vals, 0.5), pct(vals, 0.9), max(vals)
        parts.append(f"{c}={fmt(c50)}/{fmt(c90)}/{fmt(cmx)}")
        if c90 > PLAN_COMPONENT_MS:
            gaps.append(f"{c}:{fmt(c90)}")
    share = sum(m) / (win_s * 1e3) if win_s > 0 else 0.0
    extra = (f"components_ms={','.join(parts) or '-'} over_1ms_p90={','.join(gaps) or '-'} "
             f"plan_share={share:.3f}")
    if p90 <= PLAN_TARGET_MS and not gaps:
        return "OK", f"p90 {fmt(p90)} ms <= {fmt(PLAN_TARGET_MS)} and no component above {fmt(PLAN_COMPONENT_MS)} ms", extra
    why = f"p90 {fmt(p90)} ms vs target {fmt(PLAN_TARGET_MS)}"
    if gaps:
        why += f"; components above {fmt(PLAN_COMPONENT_MS)} ms at p90: {','.join(g.split(':')[0] for g in gaps)}"
    return "IMPL_GAP", why, extra


def register_plan() -> Feature:
    return register(PLAN, "sched_ms_per_prefill_pass", PLAN_TARGET_MS, PLAN_PHYSICS_MS, cost="instrument_only",
                    physics_src="unknown(no_measured_floor_of_the_bookkeeping)", verdict_fn=_plan_verdict)


def observe_plan(spans: Dict[str, float], sched_ms: float, other_ms: float) -> None:
    """One prefill pass (formhp_pfgap.emit): its scheduler-thread ms and the spans. plan_share = the window's summed planning ms over the window
    wall: the share of the time the scheduler thread spends planning prefill passes instead of issuing forwards."""
    if not on():
        return
    try:
        if PLAN not in _FEATURES:
            register_plan()
        f = _FEATURES[PLAN]
        for k, v in list(spans.items()) + [("other", other_ms)]:
            if k in PLAN_COMPONENTS:
                _book("s", f, k, v)
        observe(PLAN, float(sched_ms))
    except Exception:  # noqa: BLE001
        pass
