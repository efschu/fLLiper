# SPDX-License-Identifier: Apache-2.0
"""formhp-transhost-1029: a CPU budget for the swap / plan threads beside running decode rounds.

Why. formb183l Latte (bs1 / :25Z, FORMHP-DSTEP rank=0 rows=8): wall 24.0 / 24.7 ms against 16.0-17.3 ms warm (formb178d);
the swap threads (``thr=`` swap-stage + plan_0 + lane_0/1 + link) burn 14.1 / 11.4 ms of CPU per round against 3.5-6.3 warm,
the scheduler thread is blocked 9.5 / 7.2 ms (``sleep_ms``) against 1.0-3.8, and its Python marks (v_post, x_chain, s_rest, x_kv) run
1.3-1.8x slower. The transition is exactly when the staging has the most to move (cold 447 -> 50 over ~100 rounds) and, because the
PCIe link is idle, ``_paced`` skips its pace wait (formhp-linkpace-1028): nothing bounds the CPU the staging threads take from the
scheduler thread. Basalt bounds the same work by count (adaptive tier: at most ``--adapt-swaps`` 96 swaps per window,
generate.cpp:498) and runs it on a C++ thread without a GIL; this tree's units are partly Python, so the bound is in CPU time.

What. A token bucket in thread-CPU seconds. Every background unit (staging unit in ``_paced``, lane or stage thread; the plan thread's
``_plan_bg``) :func:`charge` s the ``time.thread_time`` it used; :func:`wait` is called before the next staging unit and, while decode
rounds are live (:func:`mark_round` from the round gate's ``enter``, a round within ``LIVE_S``), sleeps on an Event (GIL released)
until the bucket is non-negative -- bounded by ``max_s`` per call, never a gate the work cannot pass. The plan thread only charges
(its result is taken a bounded number of boundaries later; a deferred plan would be planned inline on the scheduler thread). With no
live decode (idle push, prefill-only) :func:`wait` returns at once. The rate is ``FLLIPER_FORMHP_SWAP_CPU_DUTY`` cores (default 0.35:
~6 ms per 17 ms warm round, the warm swap threads' 3.5-6.3 ms); the burst is ``FLLIPER_FORMHP_SWAP_CPU_BURST_MS`` (default 12).

formhp-govfix-1029. A/B formb187 (GOV on) against formb187b (FLLIPER_FORMHP_SWAP_CPU_GOV=0), same image b07aeda1c3, ctx_probe 90 s:
bs1 16.8 vs 15.8 ms, bs6 37.8 vs 33.4 ms per round (FORMHP-DSTEP medians), cold lookups per round mean 108 vs 83 (p90 235 vs 167),
d_wait +2.4 ms at bs6, FORMHP-GRAPHCLOCK last_cpu +1.1. The benefit it was built for is not in the A/B: scheduler ``sleep_ms`` median / p90
2.5 / 3.4 against 2.4 / 3.5 (bs1), 4.7 / 7.9 against 5.1 / 8.2 (bs6); the swap threads' CPU per round is not lower (4.8 vs 4.3 ms bs1, 12.2 vs
10.0 ms bs6). Cause of the cost: the swap threads use 0.28-0.32 cores on average (BELOW the 0.35 duty), but the bucket held only 12 ms and one
staging unit costs 10-30 ms of thread CPU, so every unit overdrew it and waited for the refill (FORMHP-SWAP-CPUGOV charged 52.5 s, waited
87.2 s, 7834 waits, 2810 hit the 20 ms bound): the cap acted per unit instead of on average, and the delay is moves that stay open -> more
cold lookups. Fix: (1) the bucket holds ``duty x FLLIPER_FORMHP_SWAP_CPU_WINDOW_MS`` (default 200 ms = 70 ms) -- the cap is the AVERAGE over
the window; (2) an urgent (unpaced repair / backlog) job neither waits nor charges.

formhp-restore-1030 (REVERT-4cf36229e-AUDIT-1030.md; new features ON, weaknesses fixed not switched off): the fixed
governor was never in a measured image (formb187b = the governor OFF was the measured good state, bs6 32.5 vs 35.6 ms/round with the
pre-fix bucket on). A load replay of the formb187 shape (units of 10-30 ms thread CPU, Poisson arrivals at 0.285 cores average, 60 s,
test_formhp_swap_cpu_gov_1029): pre-fix 607 waits / 11.3 s, window 200 ms 110 / 1.9 s (3 % of the wall), 500 ms 9 / 0.15 s, 1000 ms
none. So the default window is 1000 ms (bucket 350 ms at duty 0.35) and the governor is ON by default; a sustained overload above
the duty is still capped.

Numerics: none touched -- the staging does the same moves in the same order, later; plans are identical. ``FLLIPER_FORMHP_SWAP_CPU_GOV``
(default on; 0 = no budget, :func:`wait` returns at once) is the A/B switch and Notaus. Instrument: :func:`stats` -> ``FORMHP-SWAP-CPUGOV`` in the
swap summary.

Fremdprojekte: token bucket = textbook rate limiter (no library needed, 40 lines); Basalt generate.cpp:498 (--adapt-swaps) as the
count-based analogue, MIT, not portable (C++ thread).
"""

from __future__ import annotations

import threading
import time
from typing import Dict

__all__ = ["enabled", "mark_round", "live", "charge", "wait", "stats", "reset_for_tests"]

LIVE_S = 0.25
_lock = threading.Lock()
_free = threading.Event()
_free.set()
_state: Dict[str, float] = {"tokens": float("inf"),  # starts full: the first refill clamps to the burst
     "t": time.monotonic(), "round_t": -1e9}
_stats: Dict[str, float] = {"charged_s": 0.0, "free_s": 0.0, "waits": 0, "waited_s": 0.0, "timeouts": 0, "rounds": 0}
_cfg: Dict[str, float] = {}


def _env() -> Dict[str, float]:
    if not _cfg:
        try:
            from flliper.srt.environ import envs

            _cfg["on"] = 1.0 if envs.FLLIPER_FORMHP_SWAP_CPU_GOV.get() else 0.0
            _cfg["duty"] = max(0.0, float(envs.FLLIPER_FORMHP_SWAP_CPU_DUTY.get()))
            _cfg["burst"] = max(0.0, float(envs.FLLIPER_FORMHP_SWAP_CPU_BURST_MS.get())) / 1000.0
            _cfg["window"] = max(0.0, float(envs.FLLIPER_FORMHP_SWAP_CPU_WINDOW_MS.get())) / 1000.0
        except Exception:  # noqa: BLE001 -- no env registry (unit tests): defaults
            _cfg.update(on=1.0, duty=0.35, burst=0.012, window=1.0)  # formhp-restore-1030: on, 1000 ms window
        # formhp-govfix-1029: the bucket holds ``duty x window`` -- the cap is an AVERAGE over the window, not over one unit (below)
        _cfg["cap"] = max(_cfg["burst"], _cfg["duty"] * _cfg.get("window", 0.0))
    return _cfg


def enabled() -> bool:
    c = _env()
    return c["on"] > 0.0 and c["duty"] > 0.0


def mark_round(now: float | None = None) -> None:
    """The scheduler thread starts a decode round's pre-replay stretch (from the round gate's ``enter``)."""
    _state["round_t"] = time.monotonic() if now is None else now


def live(now: float | None = None) -> bool:
    return ((time.monotonic() if now is None else now) - _state["round_t"]) <= LIVE_S


def _refill(now: float) -> None:
    c = _env()
    dt = max(0.0, now - _state["t"])
    _state["t"] = now
    _state["tokens"] = min(c["cap"], _state["tokens"] + dt * c["duty"])


def charge(cpu_s: float, now: float | None = None, free: bool = False) -> None:
    """A background unit used ``cpu_s`` of thread CPU. Only counted while decode rounds are live. ``free`` (an urgent job: a cold
    backlog drains at full speed, :func:`wait` did not delay it either) is not charged, so it does not delay the units after it."""
    if cpu_s <= 0.0 or not enabled():
        return
    if free:
        with _lock:
            _stats["free_s"] += cpu_s
        return
    now = time.monotonic() if now is None else now
    if not live(now):
        return
    with _lock:
        _refill(now)
        _state["tokens"] -= cpu_s
        _stats["charged_s"] += cpu_s


def wait(max_s: float = 0.02, now: float | None = None, free: bool = False) -> float:
    """Before a staging unit: while decode is live and the bucket is empty, sleep (GIL released) until it refills, at most ``max_s``.
    Returns seconds waited. ``free``: an urgent (unpaced repair / backlog) job never waits."""
    if not enabled() or free:
        return 0.0
    now = time.monotonic() if now is None else now
    if not live(now):
        return 0.0
    with _lock:
        _refill(now)
        deficit = -_state["tokens"]
    if deficit <= 0.0:
        return 0.0
    c = _env()
    need = min(float(max_s), deficit / c["duty"])
    t0 = time.monotonic()
    _free.clear()
    _free.wait(need)
    dt = time.monotonic() - t0
    with _lock:
        _stats["waits"] += 1
        _stats["waited_s"] += dt
        if deficit / c["duty"] > float(max_s):
            _stats["timeouts"] += 1  # the bounded wait ended before the bucket refilled
    return dt


def stats() -> Dict[str, float]:
    with _lock:
        s = dict(_stats)
    s["tokens_ms"] = 1000.0 * min(_state["tokens"], _env()["cap"])
    return s


def reset_for_tests(on: bool = True, duty: float = 0.35, burst_ms: float = 12.0, window_ms: float = 0.0) -> None:
    _cfg.clear()
    _cfg.update(on=1.0 if on else 0.0, duty=float(duty), burst=float(burst_ms) / 1000.0, window=float(window_ms) / 1000.0)
    _cfg["cap"] = max(_cfg["burst"], _cfg["duty"] * _cfg["window"])
    with _lock:
        _state.update(tokens=float("inf"), t=time.monotonic(), round_t=-1e9)
        for k in _stats:
            _stats[k] = 0.0 if k.endswith("_s") else 0
