"""formhp-r4effect-1102 (review 63 (d)): the FEATURE-EFFECT feeder of R4 (NaN-scale gate + room RAM copy
whose edits no longer block the scheduler thread). The line, the window clock, the percentiles and the VictoriaMetrics gauges are the
framework's (``flliper.srt.feature_effect``, strand 6): this module only registers the hypothesis and feeds ``observe`` / ``count``.

Hypothesis (before the build): (1) a non-finite global scale never goes live -- every staging / adoption refuses the ONE expert
(``scale_nonfinite`` named, ``rows_unadopted``, ``quarantine`` size); (2) the edit gates that run on the scheduler thread at every
boundary (``land``, ``fill_free``) never wait on a copy job: wait per site < a few ms (main metric ``edit_wait_ms_nowait_sites``,
target 5 ms), a deferral is retried at the next boundary and settles within ~a second (``defer_age_ms_max``); ``grow`` / ``shrink`` /
``kv_shrink`` still JOIN up to AHEAD_JOIN_S -- measured per site (components), ``joins_over_500ms`` counts the long ones (a stall of that
size on the thread whose 10-s silence kills the peers). Physics: none derived (flag + adopt bookkeeping, no byte or bandwidth bound) ->
``physics=unknown``, so the verdict is OK or IMPL_GAP, never AT_PHYSICS.

Feeds (any thread): ``LEDGER.wait / defer / settled / nonfinite / setter_refused / unadopted``; the line closes in the framework
(``feature_effect.tick``), nothing here writes a line. If the framework is missing every feed is a no-op (never raises)."""
from __future__ import annotations

import threading
import time
from typing import Any, List, Optional, Tuple

NAME = "r4_roomcopy_nanscale"
SITES = ("land", "fill_free", "grow", "shrink", "kv_shrink")
#: sites that must never wait (scheduler-thread boundaries) vs. the three that join the copy job
NOWAIT_SITES = ("land", "fill_free")
WAIT_OK_MS = 5.0          # "a few ms" per no-wait site (the hypothesis' target)
JOIN_LONG_MS = 500.0      # a grow / shrink join longer than this is counted
DEFER_AGE_OK_MS = 1000.0  # a deferred edit retries at the next boundary and must settle within ~a second


def _fe():
    try:
        from flliper.srt import feature_effect as fe

        return fe
    except Exception:  # noqa: BLE001 -- the framework is optional for the feeder
        return None


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    """The feature's own rule (framework ``verdict_fn``): IMPL_GAP when a no-wait site waited > 5 ms, a grow/shrink join took > 500 ms or
    a deferral lived > 1 s; else OK. ``nonfinite_live`` is 0 by construction (every gate refuses before a live write): a gate hit is the
    feature WORKING (named in the line), not HARM."""
    def mx(key: str) -> float:
        v = f.samples.get(key, [])
        return max(v) if v else 0.0

    c = f.counters
    waits = {s: mx(s) for s in SITES}
    age = mx("defer_age_ms")
    pending = LEDGER.pending_age_ms()
    age = max(age, pending)
    named = LEDGER.take_named()
    nowait_worst = max(waits[s] for s in NOWAIT_SITES)
    joins_long = int(c.get("joins_over_500ms", 0))
    reasons: List[str] = []
    if nowait_worst > WAIT_OK_MS:
        reasons.append(f"a no-wait site waited {nowait_worst:.1f} ms > {WAIT_OK_MS:g}")
    if joins_long:
        reasons.append(f"{joins_long} grow/shrink join(s) over {JOIN_LONG_MS:g} ms")
    if age > DEFER_AGE_OK_MS:
        reasons.append(f"a deferred edit lived {age:.0f} ms > {DEFER_AGE_OK_MS:g}")
    extra = (f"scale_nonfinite={int(c.get('scale_nonfinite', 0))} named={'+'.join(named) or '-'} "
             f"setter_refused={int(c.get('setter_refused', 0))} rows_unadopted={int(c.get('rows_unadopted', 0))} "
             f"quarantine={LEDGER.quarantine_size()} edit_deferred={int(c.get('edit_deferred', 0))} "
             + " ".join(f"wait_max_{s}={waits[s]:.2f}" for s in SITES)
             + f" joins_over_500ms={joins_long} defer_age_ms_max={age:.0f} nonfinite_live=0")
    if reasons:
        return "IMPL_GAP", "; ".join(reasons), extra
    return "OK", f"no-wait sites <= {WAIT_OK_MS:g} ms, no long join, no stale deferral, no non-finite scale live", extra


class R4Feeder:
    def __init__(self, clock=time.monotonic) -> None:
        self.clock = clock
        self._lock = threading.Lock()
        self._defer_t: Optional[float] = None
        self._named: List[str] = []

    # -- registration -------------------------------------------------------------------------------------------------
    def _ensure(self):
        fe = _fe()
        if fe is None:
            return None
        if NAME not in fe._FEATURES:
            kw = dict(cost="edit_deferred_retry_at_next_boundary,quarantined_experts_skipped_by_planners", verdict_fn=_verdict)
            try:   # final API (review 65): physics derived or None, with its source
                fe.register(NAME, "edit_wait_ms_nowait_sites", WAIT_OK_MS, None, physics_src=(
                    "none derived: flag+adopt bookkeeping, no byte/bandwidth bound"), **kw)
            except (TypeError, ValueError):   # the framework before review 65: a number is required
                fe.register(NAME, "edit_wait_ms_nowait_sites", WAIT_OK_MS, 0.0, **kw)
        return fe

    # -- feeds ----------------------------------------------------------------------------------------------------------
    def wait(self, site: str, ms: float) -> None:
        fe = self._ensure()
        if fe is None:
            return
        fe.count(NAME, "edits")
        if site in SITES:
            fe.observe(NAME, float(ms), site)
        if site in NOWAIT_SITES:
            fe.observe(NAME, float(ms))                      # the main metric: only the sites that must never wait
        elif site in SITES and ms > JOIN_LONG_MS:
            fe.count(NAME, "joins_over_500ms")

    def defer(self, site: str) -> None:
        fe = self._ensure()
        with self._lock:
            if self._defer_t is None:
                self._defer_t = self.clock()
        if fe is not None:
            fe.count(NAME, "edit_deferred")

    def settled(self, site: str) -> None:
        with self._lock:
            t, self._defer_t = self._defer_t, None
        fe = self._ensure()
        if t is not None and fe is not None:
            fe.count(NAME, "settled")   # a window with only a settle has counters, so its line is written (the age is the point)
            fe.observe(NAME, (self.clock() - t) * 1000.0, "defer_age_ms")

    def nonfinite(self, layer: int, expert: int) -> None:
        """Any thread: the staging gate / flip gate refused ``(layer, expert)`` (non-finite global scale)."""
        fe = self._ensure()
        with self._lock:
            tag = f"{int(layer)}:{int(expert)}"
            if tag not in self._named and len(self._named) < 8:
                self._named.append(tag)
        if fe is not None:
            fe.count(NAME, "scale_nonfinite")

    def setter_refused(self) -> None:
        """Any thread: ``ExpertGGML.__setattr__`` refused a non-finite scale (conversion time, no expert named)."""
        fe = self._ensure()
        if fe is not None:
            fe.count(NAME, "setter_refused")

    def unadopted(self) -> None:
        """``HostKvElastic.note_unadopted``: an adopter refused one expert's row."""
        fe = self._ensure()
        if fe is not None:
            fe.count(NAME, "rows_unadopted")

    def maybe_line(self, ex: Any = None, now: Optional[float] = None) -> List[str]:
        """The window clock (cheap when not due); the framework writes the line. Kept as the call sites' one hook."""
        fe = _fe()
        return fe.tick(now) if fe is not None else []

    # -- the verdict function's reads -------------------------------------------------------------------------------------
    def pending_age_ms(self) -> float:
        with self._lock:
            return (self.clock() - self._defer_t) * 1000.0 if self._defer_t is not None else 0.0

    def take_named(self) -> List[str]:
        with self._lock:
            out, self._named = self._named, []
        return out

    @staticmethod
    def quarantine_size() -> int:
        from flliper.srt import formhp_quarantine as _fq

        return len(_fq.QUARANTINE)

    def reset(self, full: bool = False) -> None:
        """Tests: forget the pending deferral and the named experts (``full`` also drops the framework's features)."""
        with self._lock:
            self._defer_t = None
            self._named = []
        if full:
            fe = _fe()
            if fe is not None:
                fe.reset_for_tests()


LEDGER = R4Feeder()
