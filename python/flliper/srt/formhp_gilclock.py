# SPDX-License-Identifier: Apache-2.0
"""What the GIL costs a prefill round's threads, and the round-scoped switch interval (formhp-pfgil-1028).

Off the GIL. The prefill
window's control already runs its flag spins in C++ with the GIL released (``formhp_pfcpp``, ``ctypes.CDLL``). When the flag is
in, the thread needs the GIL BACK: a background Python thread holding it (KV-AHEAD copies, the swap stager, the heat dump, ...)
keeps it until the interpreter's switch interval asks it to drop (CPython: ``sys.getswitchinterval()``, 5 ms by default). The
wavefront hands its baton between its range threads with a ``threading.Condition``: the woken range needs the GIL too. Neither
delay was measured anywhere; FORMHP-PFPY counted it inside its wait / section ms.

Measured here (one accumulator per process, all threads):

* ``native`` -- the GIL re-entry after a GIL-free native wait: the C side stamps ``end_ns`` (CLOCK_MONOTONIC, the clock of
  ``time.monotonic_ns``) when its wait ended, the Python side reads the clock again once it runs: the difference is the time the
  thread waited for the GIL (plus the ctypes return, a few us). ``formhp_pfcpp.wait_u32`` feeds it.
* ``baton`` -- the wavefront hand-over: the range that gives the baton stamps the time, the woken range adds the time until it
  runs (``formhp_pf_overlap.Wavefront``): the Condition's wake-up + the GIL.

:class:`RoundGil` turns the accumulators into one prefill round's fields (on the FORMHP-PFPY line of every rank): ``gil_ms`` /
``gil_n`` / ``gil_slow`` (re-entries over :data:`SLOW_NS`) / ``gil_max_ms``, the same for ``baton_``, the calling thread's
on-CPU / run-queue / sleep ms and the busiest other Python threads' on-CPU ms of the round (the schedstat reader of
FORMHP-DSTEP's census for decode), and ``switch_us`` (the interval the round ran with, ``-`` = the process's own).

:class:`PrefillSwitch` is the remedy CPython itself offers (``sys.setswitchinterval``): once a prefill round of this rank MEASURED
``gil_ms + baton_slow_ms >= FLLIPER_FORMHP_PF_GIL_ENGAGE_MS``, the following prefill rounds run with the interval capped at
``FLLIPER_FORMHP_PF_GIL_SWITCH_US`` -- a background thread then gives the GIL back after at most that long instead of 5 ms.
The interval is set at the round's begin and the previous value restored at its end (or cancel / the next begin when a round
never ended): decode and everything between rounds keep the process's interval. A base already lower than the cap (another
owner's choice, e.g. ``FLLIPER_GIL_SWITCH_INTERVAL_MS``) is never raised. Engaging is named once (FORMHP-PFGIL line).
``FLLIPER_FORMHP_PF_GIL_SWITCH_US=0`` = never touch the interval (the fields are still printed).
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFGIL"
#: the process's own switch interval (the launcher's setdefault 0.2 ms for the earlier operations, pdflip/launcher.py; the Mistral start's
#: docker run and the PD group's processes bypass the launcher,
#: the value named in the boot log)
ENV_SWITCH_MS = "FLLIPER_GIL_SWITCH_INTERVAL_MS"
GIL_MARK = "FORMHP-GIL"


def env_switch_interval(environ=None, setter: Optional[Callable[[float], None]] = None,
                        getter: Optional[Callable[[], float]] = None) -> str:
    """Sets the interpreter's switch interval from ``FLLIPER_GIL_SWITCH_INTERVAL_MS`` (unset: untouched) -> the line that names what the
    process runs with ("FORMHP-GIL switch interval 0.200 ms (FLLIPER_GIL_SWITCH_INTERVAL_MS=0.2)"). Never raises on a bad value."""
    import os

    e = os.environ if environ is None else environ
    setter = sys.setswitchinterval if setter is None else setter
    getter = sys.getswitchinterval if getter is None else getter
    raw = str(e.get(ENV_SWITCH_MS) or "").strip()
    note = "unset: the interpreter's default"
    if raw:
        try:
            setter(max(0.00005, float(raw) / 1000.0))
            note = f"{ENV_SWITCH_MS}={raw}"
        except ValueError:
            note = f"{ENV_SWITCH_MS}={raw!r} ignored (not a number)"
    return f"{GIL_MARK} switch interval {getter() * 1000.0:.3f} ms ({note})"

#: a re-entry / hand-over longer than this is "slow" (counted, and its time is the switch's evidence)
SLOW_NS = 500_000
KINDS = ("native", "baton")

_LOCK = threading.Lock()
_ACC: Dict[str, Dict[str, int]] = {}
#: formhp-f2gil-1109 (review H2): the running total of every kind's ns (native + baton), one list slot -- ``acc_ns`` is one integer read
_TOT = [0]


def reset() -> None:
    with _LOCK:
        _ACC.clear()
        for k in KINDS:
            _ACC[k] = {"ns": 0, "n": 0, "slow": 0, "slow_ns": 0, "max_ns": 0}
        _TOT[0] = 0


reset()


def _note(kind: str, d: int) -> None:
    d = max(0, int(d))
    with _LOCK:
        a = _ACC[kind]
        a["ns"] += d
        _TOT[0] += d
        a["n"] += 1
        if d > SLOW_NS:
            a["slow"] += 1
            a["slow_ns"] += d
        if d > a["max_ns"]:
            a["max_ns"] = d


def native_wait(end_ns: int) -> int:
    """A GIL-free native wait ended at ``end_ns`` (CLOCK_MONOTONIC): count the time until this thread runs Python again."""
    d = max(0, time.monotonic_ns() - int(end_ns))
    _note("native", d)
    return d


def baton(delay_ns: int) -> None:
    """A wavefront hand-over: ``delay_ns`` from the giver's notify until the woken range ran."""
    _note("baton", delay_ns)


def snapshot() -> Dict[str, Dict[str, int]]:
    with _LOCK:
        return {k: dict(v) for k, v in _ACC.items()}


def acc_ns() -> int:
    """formhp-f2gil-1109 (MP-A / MP-B): the process-wide GIL-wait total (native re-entry + baton hand-over, ns, all threads) as ONE integer
    read of the running total ``_TOT`` (kept by ``_note`` under its lock) -- no lock, no dict, no allocation, nothing that can raise. A ``reset``
    between two stamps gives a smaller number, the callers' deltas clamp at 0."""
    return _TOT[0]


def _env_float(name: str, default: float) -> float:
    try:
        from flliper.srt.environ import envs

        return float(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- a stub env (tests): the default
        return default


def enabled() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PF_GIL.get())
    except Exception:  # noqa: BLE001 -- a stub env (tests): on
        return True


class PrefillSwitch:
    """The round-scoped switch interval: engaged by a measured round, applied from the next round on (see the module)."""

    def __init__(self, engage_ms: Optional[float] = None, interval_s: Optional[float] = None,
                 getter: Callable[[], float] = sys.getswitchinterval, setter: Callable[[float], None] = sys.setswitchinterval,
                 emit: Optional[Callable[[str], None]] = None):
        self.engage_ms = float(_env_float("FLLIPER_FORMHP_PF_GIL_ENGAGE_MS", 5.0) if engage_ms is None else engage_ms)
        self.interval_s = float(_env_float("FLLIPER_FORMHP_PF_GIL_SWITCH_US", 250.0) / 1e6 if interval_s is None else interval_s)
        self._get = getter
        self._set = setter
        self.emit = emit if emit is not None else logger.info
        self.engaged = False
        self.applied: Optional[float] = None  # the interval this round runs with (None = untouched)
        self._prev: Optional[float] = None

    def enter(self) -> None:
        if self._prev is not None:  # the previous round never left (an exception mid-round): its base back first
            self.leave(0.0, judge=False)
        self.applied = None
        if not self.engaged or self.interval_s <= 0.0:
            return
        base = float(self._get())
        if base <= self.interval_s:
            return  # never raised: a lower interval is another owner's choice
        self._prev = base
        self._set(self.interval_s)
        self.applied = self.interval_s

    def leave(self, measured_ms: float, judge: bool = True) -> None:
        if self._prev is not None:
            self._set(self._prev)
            self._prev = None
        if judge and not self.engaged and self.interval_s > 0.0 and float(measured_ms) >= self.engage_ms:
            self.engaged = True
            try:
                self.emit(f"{MARK} SWITCH on: a prefill round waited {float(measured_ms):.1f} ms for the GIL (re-entry after "
                          f"native waits + slow baton hand-overs >= {self.engage_ms:g} ms): the following prefill rounds run with "
                          f"the switch interval capped at {self.interval_s * 1e6:.0f} us (base {self._get() * 1e6:.0f} us, "
                          f"restored at every round end; FLLIPER_FORMHP_PF_GIL_SWITCH_US=0 = off)")
            except Exception:  # noqa: BLE001 -- an instrument never breaks the round
                pass


def _default_threads() -> List[Tuple[str, Optional[int]]]:
    return [(t.name, getattr(t, "native_id", None)) for t in threading.enumerate()]


def census(read: Optional[Callable[[str], Optional[Tuple[float, float]]]] = None,
           threads: Optional[Callable[[], List[Tuple[str, Optional[int]]]]] = None) -> Dict[int, Tuple[str, Tuple[float, float]]]:
    """The thread census: native tid -> (name, (on-CPU ns, run-queue ns)) from ``/proc/self/task/<tid>/schedstat`` of every Python thread
    (the reader FORMHP-DSTEP uses). Shared by :class:`RoundGil` and the formhp-f2gil-1109 window clock (``between_host_thr``)."""
    if read is None:
        from flliper.srt.formhp_dstep import _read_schedstat as read
    out: Dict[int, Tuple[str, Tuple[float, float]]] = {}
    for name, tid in (threads or _default_threads)():
        if tid is None:
            continue
        st = read(f"/proc/self/task/{tid}/schedstat")
        if st is not None:
            out[int(tid)] = (str(name).replace(",", "_").replace(" ", "_").replace(":", "_"), st)
    return out


def census_text(before: Dict[int, Tuple[str, Tuple[float, float]]], now: Dict[int, Tuple[str, Tuple[float, float]]], tid: Optional[int],
                wall_ms: float) -> str:
    """``run_ms= rq_ms= sleep_ms= thr=<name:ms,...>``: the deltas of two censuses for thread ``tid`` (the one that began the round) and the
    six busiest OTHER threads' on-CPU ms (>= 0.05 ms). ``-`` where a census is missing."""
    main = "run_ms=- rq_ms=- sleep_ms=-"
    a, b = before.get(tid if tid is not None else -1), now.get(tid if tid is not None else -1)
    if a is not None and b is not None:
        run = (b[1][0] - a[1][0]) / 1e6
        rq = (b[1][1] - a[1][1]) / 1e6
        main = f"run_ms={run:.1f} rq_ms={rq:.1f} sleep_ms={max(0.0, float(wall_ms) - run - rq):.1f}"
    thr = sorted((((v[1][0] - before[t][1][0]) / 1e6, v[0]) for t, v in now.items()
                  if t != tid and t in before), reverse=True)
    thr = [(ms, nm) for ms, nm in thr if ms >= 0.05][:6]
    return main + " thr=" + (",".join(f"{nm}:{ms:.1f}" for ms, nm in thr) if thr else "-")


class RoundGil:
    """One prefill round's GIL fields of this rank (begin / end around the round, cancel for a round that turned out a decode).

    The thread census is the round's own (``/proc/self/task/<tid>/schedstat`` of every Python thread at begin and end, the reader
    FORMHP-DSTEP uses): ``run_ms`` / ``rq_ms`` / ``sleep_ms`` of the thread that BEGAN the round (the wavefront may end it on a
    range thread), ``thr=`` the six busiest other threads' on-CPU ms."""

    def __init__(self, switch: Optional[PrefillSwitch] = None,
                 read: Optional[Callable[[str], Optional[Tuple[float, float]]]] = None,
                 threads: Optional[Callable[[], List[Tuple[str, Optional[int]]]]] = None):
        self.switch = switch if switch is not None else PrefillSwitch()
        if read is None:
            from flliper.srt.formhp_dstep import _read_schedstat as read
        self._read = read
        self._threads = threads or (lambda: [(t.name, getattr(t, "native_id", None)) for t in threading.enumerate()])
        self._snap: Optional[Dict[str, Dict[str, int]]] = None
        self._tid: Optional[int] = None
        self._st: Dict[int, Tuple[str, Tuple[float, float]]] = {}
        self._quiet = False

    def _census(self) -> Dict[int, Tuple[str, Tuple[float, float]]]:
        return census(self._read, self._threads)

    def begin(self, census: bool = True) -> None:
        """``census`` False (nemochonk-1222): the round goes without reading every thread's schedstat twice; the switch interval is judged as ever."""
        self._snap = snapshot()
        self._tid = threading.get_native_id()
        self._quiet = not census
        try:
            self._st = {} if self._quiet else self._census()
        except Exception:  # noqa: BLE001 -- no census: the fields say "-"
            self._st = {}
        self.switch.enter()

    def cancel(self) -> None:
        self._snap = None
        self.switch.leave(0.0, judge=False)

    def _census_text(self, wall_ms: float) -> str:
        try:
            now = {} if self._quiet else self._census()
        except Exception:  # noqa: BLE001
            now = {}
        return census_text(self._st, now, self._tid, wall_ms)

    def end(self, wall_ms: float) -> str:
        now = snapshot()
        before = self._snap if self._snap is not None else now
        self._snap = None
        d = {k: {f: now[k][f] - before[k][f] for f in ("ns", "n", "slow", "slow_ns")} for k in KINDS}
        applied = self.switch.applied
        cen = self._census_text(wall_ms)
        # max over the round: the process-wide max is monotone, so it is printed only when it grew in this round
        mx = {k: (now[k]["max_ns"] if now[k]["max_ns"] > before[k]["max_ns"] else 0) for k in KINDS}
        measured_ms = (d["native"]["ns"] + d["baton"]["slow_ns"]) / 1e6
        self.switch.leave(measured_ms)
        return (f"gil_ms={d['native']['ns'] / 1e6:.1f} gil_n={d['native']['n']} gil_slow={d['native']['slow']} "
                f"gil_max_ms={mx['native'] / 1e6:.2f} baton_ms={d['baton']['ns'] / 1e6:.1f} baton_n={d['baton']['n']} "
                f"baton_slow={d['baton']['slow']} baton_max_ms={mx['baton'] / 1e6:.2f} {cen} "
                f"switch_us={'-' if applied is None else f'{applied * 1e6:.0f}'}")


def round_gil_from_env() -> Optional[RoundGil]:
    return RoundGil() if enabled() else None
