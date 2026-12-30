# SPDX-License-Identifier: Apache-2.0
"""formhp-f2gil-1109 (head 21cb36fff): how much of ``other_ms`` / ``tick_ms`` is the GIL and
how much is the L3 write-behind thread. MEASUREMENT ONLY: no decision reads any of it, no thread, no timer, no hook between RUNs.

Three measuring points, all on lines that exist (switch ``FLLIPER_FORMHP_F2GIL``, default ON; off = the lines are byte-identical to before; the
cost that stays is a cached switch read per iteration / round / edge, negligible):

* **MP-A** (FORMHP-PREFILLCLOCK, ``formhp_cold_stream.PrefillClock``): ``between_host_gil_ms`` = the growth of the process-wide GIL-wait
  total (``formhp_gilclock.acc_ns``: native re-entry + baton hand-over, ONE integer read) between ``window_end(i-1)`` and ``window_start(i)`` --
  the gap that ``between_host_ms`` measures. Per window edge one integer read and one subtraction / store (no lock, no allocation, no /proc).
  ``between_host_gil_share`` = ``between_host_gil_ms / other_between_wait_ms`` ('-' without a positive wait). NO thread census here (review P2:
  FORMHP-PFPY's RoundGil already carries ``run_ms rq_ms sleep_ms thr=`` of the same round, and a census inside the PREFILLCLOCK wall would shift
  ``note_prefill_round``): join the PREFILLCLOCK line to the FORMHP-PFPY line over ``round=`` in the evaluation. Only the two feeding points of
  the gil clock count -- plain Python pauses between two bytecodes are invisible (MP-B gives the bound).
* **MP-B** (FORMHP-PFGAP): the scheduler pass's ``other_gil_ms`` = pass wall minus the scheduler thread's on-CPU time (``time.thread_time_ns``,
  a real syscall, ~0.8 us, hence stamped only in iterations that can form an extend: ``begin(sched)`` -- a waiting request or a chunked one) = the
  UPPER bound of the GIL wait (every off-CPU ms of the thread: GIL, locks, blocking I/O, gloo waits, a runnable thread without a core);
  ``gil_lo_ms`` = the gil clock's growth over the same pass. The gil clock is process-wide and its feeding points fire in the forward, not in the
  scheduler pass, so ``gil_lo_ms`` is not the scheduler thread's own wait and can exceed ``other_gil_ms``; the line prints it raw, the window sums
  use ``min(lo, hi)`` per pass (the lower figure never above the upper). An extend pass that was not stamped (switch on, no waiting request / chunked
  request at ``begin``) has no f2 fields and is counted as ``f2_ungated`` in the FEATURE-EFFECT window.
* **MP-C** (FORMHP-PFGAP): ``other_l3wb_ms`` = the overlap of the L3 write-behind thread's slices with the scheduler pass window [t0, t1]. The
  write-behind thread (``hicache_storage.l3_write_behind_pass``) stamps every slice with two ``perf_counter`` values (start, end) into the ring
  here (:data:`_SLICES`, bounded; plus the OPEN slice's start so a slice that is still running at the pass's end counts up to it). ONE writer:
  the slice ring and the single open slot assume at most ONE write-behind thread per process (``_l3_write_behind_start``: once per backend, only
  the owner rank); a second backend in the same process would overwrite the open slot and break the ordered scan. Slice ends are monotone, so
  :func:`overlap` scans the ring BACKWARDS and stops at the first slice that ended before the pass began: its cost is O(slices of the pass), not
  O(ring) (review P1: the full copy + set cost ~2.3 ms at a full ring, before every prefill launch). ``l3wb_slice_max_ms`` = the longest
  overlapping slice: the error bound of the sum (inside a slice the busy time is taken as continuous). ``l3wb_trunc=1`` = the ring is full and its
  oldest slice ends after the pass's start (older slices are lost, the sum is a lower figure). The overlap is a CORRELATION figure, not a blocking
  time: the copy itself runs GIL-free; what the scheduler lost to it (core, GIL in the stat / pair segments) cannot be told apart from inside.

The read pattern is the one of ``formhp_pfgap._MATCH``: process-wide state written by another thread, read at ``begin`` / ``emit`` of the pass
with no new path. One ``FORMHP-F2GIL ON`` line names the fields at the first use. FEATURE-EFFECT ``f2-gil-l3wb``: window sums by the formulas of
the design, kept apart for passes that BEGAN while a write-behind slice was open (``ov_*``, the state at t0: independent of the pass's length) and
passes that did not (``cl_*``): an observed A/B of one window (not an experiment: write-behind follows prefill commits). Its verdict is a FINDING label,
grading nothing: ``GIL`` / ``GIL_UB`` from ``lo_eff / sched`` resp. ``hi / sched`` (numerator and denominator of the same pass), ``L3WB`` when the
mean other+tick of the ``ov`` passes exceeds the ``cl`` passes' mean by FINDING_SHARE (needs :data:`MIN_PASSES` passes in EACH class, else
``L3WB_THIN``; no ``cl`` pass, ``L3WB_NOREF``), joined by '+', else ``NEITHER``.

Fremdprojekte: py-spy ``top --gil --nonblocking`` (MIT, installed) is the outside check of the GIL's holding side and a fixed step of the boot's
measuring plan; gil_load (own helper thread with a tick) and Scalene were rejected in the design (a tick thread competes for the very GIL it
measures).
"""

from __future__ import annotations

import collections
import logging
import os
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

from flliper.srt import formhp_gilclock as _gilclock  # stdlib-only module: no import cycle, no import inside the per-iteration functions

logger = logging.getLogger(__name__)

MARK = "FORMHP-F2GIL"
SWITCH = "FLLIPER_FORMHP_F2GIL"
NAME = "f2-gil-l3wb"

#: slices of the write-behind thread kept (perf_counter seconds, (start, end)); ~25 ms slices -> minutes of history
SLICES_MAX = 8192
#: a window share at or above this names the lever in the FEATURE-EFFECT verdict label
FINDING_SHARE = 0.25
#: overlapped passes a window needs before ``L3WB`` is named (fewer: ``L3WB_THIN``)
MIN_PASSES = 20

_ON: List[Optional[bool]] = [None]
_SLICES: "Deque[Tuple[float, float]]" = collections.deque(maxlen=SLICES_MAX)
_OPEN: List[Optional[float]] = [None]
_SAID = [False]


def on() -> bool:
    """The switch (cached after the first read: the environment does not change at run time; tests call :func:`reset_switch`)."""
    v = _ON[0]
    if v is None:
        try:
            from flliper.srt.environ import envs

            v = bool(getattr(envs, SWITCH).get())
        except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
            raw = str(os.environ.get(SWITCH, "") or "").strip().lower()
            v = not raw or raw not in ("0", "false", "off", "no")
        _ON[0] = v
    return v


def reset_switch() -> None:
    _ON[0] = None


def say_on() -> None:
    """One line at the first use: the fields and the switch (a feature names its own effect)."""
    if _SAID[0]:
        return
    _SAID[0] = True
    logger.info("%s ON switch %s=1 fields: PREFILLCLOCK between_host_gil_ms between_host_gil_share (thread census: join FORMHP-PFPY over round=); "
                "PFGAP other_gil_ms gil_lo_ms sched_cpu_ms other_l3wb_ms l3wb_slices l3wb_slice_max_ms l3wb_trunc; FEATURE-EFFECT name=%s "
                "(measurement only; other_gil_ms = upper bound, gil_lo_ms = process-wide lower figure, other_l3wb_ms = overlap, a correlation)",
                MARK, SWITCH, NAME)


# -- MP-C: the write-behind thread's slice stamps -------------------------------------------------------------------------------------
def l3wb_slice_open(a: float) -> None:
    """The write-behind thread starts a slice at ``a`` (perf_counter s): one store."""
    _OPEN[0] = a


def l3wb_slice_done(a: float, b: float) -> None:
    """The slice [a, b] (perf_counter s) is over: one deque append (atomic) and one store."""
    _SLICES.append((a, b))
    _OPEN[0] = None


def l3wb_open_clear() -> None:
    _OPEN[0] = None


def l3wb_reset() -> None:
    _SLICES.clear()
    _OPEN[0] = None


def overlap(t0: float, t1: float, slices: Any = None, open_a: Optional[float] = None, maxlen: int = SLICES_MAX) -> Dict[str, Any]:
    """The overlap of the stamped slices with the window [t0, t1] (perf_counter s): ``ms`` = sum of max(0, min(b, t1) - max(a, t0)), ``n`` =
    slices overlapping, ``slice_max_ms`` = the longest of them (whole slice, the sum's error bound), ``trunc`` = the ring is full and its oldest
    slice ends after t0 (older slices may be lost; O(1)). ``open_a``: the slice running now, counted up to t1 unless a scanned stored slice has its start (it ended since the stamp was read).

    ``slices`` is ordered by end (one writer): the scan runs backwards and stops at the first slice with ``b <= t0``. A deque mutated during the
    scan (``RuntimeError``) is scanned once more -- cheap, the scan touches only the pass's slices."""
    ring = _SLICES if slices is None else slices
    if slices is None:
        open_a = _OPEN[0]   # the open stamp first, the ring second: a slice that ends in between is then the newest ring entry (deduplicated below)
    for attempt in (0, 1):
        tot = 0.0
        n = 0
        mx = 0.0
        seen = set()          # starts of the scanned entries only (O(slices of the pass)): the open slice is matched against ALL of them
        try:
            for a, b in reversed(ring):
                seen.add(a)
                if b <= t0:
                    break
                o = min(b, t1) - max(a, t0)
                if o > 0.0:
                    tot += o
                    n += 1
                    if (b - a) > mx:
                        mx = b - a
            break
        except RuntimeError:
            if attempt:
                raise
    if open_a is not None and open_a not in seen and open_a < t1:
        o = t1 - max(open_a, t0)
        if o > 0.0:
            tot += o
            n += 1
            if (t1 - open_a) > mx:
                mx = t1 - open_a
    try:
        trunc = bool(len(ring) >= maxlen and ring[0][1] > t0)
    except (IndexError, RuntimeError):
        trunc = False
    return {"ms": tot * 1e3, "n": n, "slice_max_ms": mx * 1e3, "trunc": trunc}


# -- MP-B: the scheduler pass's clocks ------------------------------------------------------------------------------------------------
def pass_begin() -> Tuple[int, int, bool]:
    """(thread on-CPU ns, gil-clock ns, write-behind slice open at t0) at the pass's begin: one syscall-backed clock read, one integer read, one
    list read. The third value classes the pass for the FEATURE-EFFECT A/B by the STATE AT t0 (independent of the pass's length: a long pass
    meets a slice more often than a short one, so an overlap-during-the-pass class would sort long passes into ``ov``)."""
    return (time.thread_time_ns(), _gilclock.acc_ns(), _OPEN[0] is not None)


def pass_fields(t0: float, base: Optional[Tuple[int, int, bool]], now: float, cpu_ns: int) -> Optional[Dict[str, Any]]:
    """The MP-B / MP-C figures of one extend pass (called at ``emit``): ``wall`` = now - t0, ``hi`` = wall - on-CPU, ``lo`` = the gil clock's growth,
    the write-behind overlap of [t0, now]. ``now`` and ``cpu_ns`` are read back to back by the caller (the same instant: work after the pass's end
    -- imports, bookkeeping -- sits in neither). None = no base (not stamped at ``begin``)."""
    if base is None:
        return None
    cpu_ms = (cpu_ns - base[0]) / 1e6
    wall_ms = (now - t0) * 1e3
    lo_ms = max(0, _gilclock.acc_ns() - base[1]) / 1e6
    ov = overlap(t0, now)
    return {"wall_ms": wall_ms, "cpu_ms": cpu_ms, "hi_ms": max(0.0, wall_ms - cpu_ms), "lo_ms": lo_ms, "l3wb_ms": ov["ms"],
            "l3wb_n": ov["n"], "l3wb_slice_max_ms": ov["slice_max_ms"], "l3wb_trunc": int(ov["trunc"]), "wb_t0": bool(base[2])}


def pass_text(f: Dict[str, Any]) -> str:
    return (f"other_gil_ms={f['hi_ms']:.1f} gil_lo_ms={f['lo_ms']:.1f} sched_cpu_ms={f['cpu_ms']:.1f} other_l3wb_ms={f['l3wb_ms']:.1f} "
            f"l3wb_slices={f['l3wb_n']} l3wb_slice_max_ms={f['l3wb_slice_max_ms']:.1f} l3wb_trunc={f['l3wb_trunc']}")


# -- MP-A: the window clock's line fields ---------------------------------------------------------------------------------------------
def between_text(gil_ns: int, between_wait_ms: float) -> str:
    """The PREFILLCLOCK fields of MP-A (the thread census is FORMHP-PFPY's: join over ``round=``)."""
    gil_ms = max(0, int(gil_ns)) / 1e6
    share = f"{gil_ms / between_wait_ms:.3f}" if between_wait_ms > 0.0 else "-"
    return f"between_host_gil_ms={gil_ms:.2f} between_host_gil_share={share}"


# -- FEATURE-EFFECT f2-gil-l3wb -------------------------------------------------------------------------------------------------------
def _verdict(f: Any, win_s: float):
    c = f.counters
    den = float(c.get("den_ms", 0.0))
    sched = float(c.get("sched_ms", 0.0))
    hi, lo, wb = float(c.get("hi_ms", 0.0)), float(c.get("lo_ms", 0.0)), float(c.get("l3wb_ms", 0.0))
    bg, bw = float(c.get("between_gil_ms", 0.0)), float(c.get("between_wait_ms", 0.0))
    ovn, cln = int(c.get("ov_passes", 0)), int(c.get("cl_passes", 0))

    def r(a: float, b: float) -> str:
        return f"{a / b:.3f}" if b > 0.0 else "-"

    def mean(key: str, n: int) -> float:
        return float(c.get(key, 0.0)) / n if n > 0 else 0.0

    ov_den, cl_den = mean("ov_den_ms", ovn), mean("cl_den_ms", cln)
    sm = f.samples.get("slice_max", [])
    extra = (f"passes={int(c.get('passes', 0))} f2_ungated={int(c.get('ungated', 0))} f2_err={int(c.get('err', 0))} other_tick_ms={den:.1f} sched_ms={sched:.1f} "
             f"gil_lo_share={r(lo, den)} gil_hi_share={r(hi, den)} l3wb_share={r(wb, den)} "
             f"gil_lo_of_sched={r(lo, sched)} gil_hi_of_sched={r(hi, sched)} l3wb_of_sched={r(wb, sched)} "
             f"passes_ov={ovn} passes_cl={cln} other_tick_mean_ov_ms={ov_den:.2f} other_tick_mean_cl_ms={cl_den:.2f} "
             f"gil_hi_mean_ov_ms={mean('ov_hi_ms', ovn):.2f} gil_hi_mean_cl_ms={mean('cl_hi_ms', cln):.2f} "
             f"sched_mean_ov_ms={mean('ov_sched_ms', ovn):.2f} sched_mean_cl_ms={mean('cl_sched_ms', cln):.2f} "
             f"l3wb_slice_max_ms={(max(sm) if sm else 0.0):.1f} l3wb_trunc_passes={int(c.get('trunc', 0))} "
             f"rounds={int(c.get('rounds', 0))} between_gil_ms={bg:.1f} between_wait_ms={bw:.1f} between_gil_share={r(bg, bw)} "
             f"(share = ms / sum(other_ms + tick_ms) of the window's prefill passes; gil_lo = min(gil clock, gil_hi) per pass, gil_hi = wall - "
             f"on-CPU = upper bound, l3wb = slice overlap = correlation; numerators span the whole pass, a share may exceed 1; *_of_sched over "
             f"sched_ms; ov = passes that began while a write-behind slice was open, cl = not (state at t0, independent of the pass length): the A/B; f2_ungated = extend passes not stamped at begin)")
    if den <= 0.0:
        return "NO_PASS", "no prefill pass with other+tick time in the window (only round fields)", extra
    tags = []
    if sched > 0.0 and lo / sched >= FINDING_SHARE:
        tags.append("GIL")
    elif sched > 0.0 and hi / sched >= FINDING_SHARE:
        tags.append("GIL_UB")
    l3why = ""
    if ovn > 0:
        if cln <= 0:
            tags.append("L3WB_NOREF")
            l3why = f" no clean pass to compare ({ovn} with write-behind running at pass start)"
        elif ovn < MIN_PASSES or cln < MIN_PASSES:
            tags.append("L3WB_THIN")
            thin = ("ov" if ovn < MIN_PASSES else "") + ("+" if ovn < MIN_PASSES and cln < MIN_PASSES else "") + ("cl" if cln < MIN_PASSES else "")
            l3why = f" thin class {thin}: ov {ovn} cl {cln} passes, each class needs {MIN_PASSES}"
        else:
            diff = ov_den - cl_den
            if diff > 0.0 and (diff >= FINDING_SHARE * cl_den if cl_den > 0.0 else diff >= 1.0):
                tags.append("L3WB")
            l3why = (f" other+tick/pass {ov_den:.2f} with write-behind running at pass start vs {cl_den:.2f} without (observation, not an "
                     f"experiment: write-behind follows prefill commits)")
    if not tags:
        return "NEITHER", f"gil_hi {r(hi, sched)} of sched under {FINDING_SHARE:g}, no write-behind effect{l3why}", extra
    return "+".join(tags), (f"gil_lo {r(lo, sched)} gil_hi {r(hi, sched)} of sched (>= {FINDING_SHARE:g} names the lever);{l3why or ' no overlapped pass'}"), extra


def _feature() -> Any:
    from flliper.srt import feature_effect as _fe

    if NAME not in _fe._FEATURES:
        _fe.register(NAME, "other_plus_tick_ms_per_prefill_pass", 0.0, None, cost="instrument_only", lower_is_better=True,
                     physics_src="unknown(instrument: a FINDING label, no target)", verdict_fn=_verdict)
    return _fe


def observe_pass(sched_ms: float, other_ms: float, tick_ms: float, f: Dict[str, Any]) -> None:
    """One stamped extend pass (formhp_pfgap.emit) into the window's sums, split by overlap yes / no. Never raises."""
    try:
        _fe = _feature()
        den = float(other_ms) + float(tick_ms)
        hi = float(f["hi_ms"])
        lo = min(float(f["lo_ms"]), hi)          # review P4: the lower figure is never above the upper one
        cls = "ov_" if f["wb_t0"] else "cl_"      # A2: the class is the write-behind state at t0, not an overlap during the pass
        _fe.observe(NAME, den)
        _fe.observe(NAME, float(f["l3wb_slice_max_ms"]), key="slice_max")
        for k, v in (("passes", 1.0), ("den_ms", den), ("sched_ms", float(sched_ms)), ("hi_ms", hi), ("lo_ms", lo),
                     ("l3wb_ms", float(f["l3wb_ms"])), ("trunc", float(f["l3wb_trunc"])),
                     (cls + "passes", 1.0), (cls + "den_ms", den), (cls + "hi_ms", hi), (cls + "sched_ms", float(sched_ms))):
            _fe.count(NAME, k, v)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the pass
        pass


def observe_err() -> None:
    """The pass's f2 figures failed (a second RuntimeError in the ring scan, ...): counted as ``f2_err``, never lost silently."""
    try:
        _feature().count(NAME, "err", 1.0)
    except Exception:  # noqa: BLE001
        pass


def observe_ungated() -> None:
    """An extend pass that was not stamped at ``begin`` (no waiting / chunked request seen): counted, never swallowed silently."""
    try:
        _feature().count(NAME, "ungated", 1.0)
    except Exception:  # noqa: BLE001
        pass


def observe_between(gil_ns: int, between_wait_ms: float) -> None:
    """One prefill round of the host's window clock (``PrefillClock.end_window``, rank 0) into the window's sums. Never raises."""
    try:
        _fe = _feature()
        _fe.count(NAME, "rounds", 1.0)
        _fe.count(NAME, "between_gil_ms", max(0, int(gil_ns)) / 1e6)
        _fe.count(NAME, "between_wait_ms", max(0.0, float(between_wait_ms)))
    except Exception:  # noqa: BLE001 -- an instrument never breaks the round
        pass
