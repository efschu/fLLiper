# SPDX-License-Identifier: Apache-2.0
"""formhp-rundenaufwand-1027: the Form B host's serial stretch before the verify replay, as a gate for background Python.

Why. A Form B decode round at low swap load is ``pre-replay host + GPU window``: formb69 (5ab17f691, bs1) read
FORMHP-DSTEP ``d_wait`` 1.5-3.3 ms (the host waits for the card), pre-replay host (d_build .. v_replay) 7.5-8.1 ms and the
GRAPHCLOCK span 19.6-20.5 ms for walls of 27.4-29.4 ms: between the round's length wait and the verify launch the card has
nothing to do but the draft. Every millisecond the scheduler thread loses there is a millisecond of wall. Background Python
threads of the same process (the swap cascade's staging thread above all: 300-573 tick-paced bursts per job, back to back
jobs) take the GIL from it (``FLLIPER_GIL_SWITCH_INTERVAL_MS`` 0.2 forces a hand-over every 0.2 ms to a waiting thread).

What. :func:`enter` when the round's host lengths are in (the end of the wait), :func:`leave` right after the verify replay
is launched (and at the round's end as a belt). A background loop calls :func:`wait_outside` between two of its units: while
the stretch is open it sleeps on an Event (GIL released, not requested) up to ``max_s`` -- bounded, never a gate the work
cannot pass: the staging always progresses, its units move to the GPU window. A unit already running is not interrupted.

Cost: two Event operations per round on the scheduler thread; one ``is_set`` per unit on the background thread.
``FLLIPER_FORMHP_ROUND_GATE`` (default on; 0/false/no/off = :func:`wait_outside` returns at once).

Fremdprojekte: the shape is the in-tree pdflip PWAKE-237 ``cpu_yield`` (htsglang desk/nf-pwake-237-1024, launch_begin /
launch_end + Slicer.pause on an Event); not on this line, re-done here for the Form B round (decode, not prefill launches).
"""

from __future__ import annotations

import os
import threading
import time

__all__ = ["enabled", "enter", "leave", "in_stretch", "wait_outside", "stats", "reset_for_tests", "set_round_hooks"]

ENV = "FLLIPER_FORMHP_ROUND_GATE"
DEFAULT_MAX_S = 0.015

try:
    from flliper.srt.formhp_swap_cpu_gov import mark_round as _gov_mark
except Exception:  # noqa: BLE001 -- standalone import of the gate
    def _gov_mark() -> None:
        return None

_free = threading.Event()
_free.set()
#: formhp-k5-sideslice-1102: (before, after) called on the scheduler thread when the stretch opens (the decode round's GPU work is about to be
#: launched) and when it closes (the verify replay is launched) -- formhp_pdconc's side slice gate queues the round behind thread B's parked
#: chunk and releases B behind the round (CUDA events, no host sync). None = no hooks (the classic round).
_HOOKS = [None, None]


def set_round_hooks(before=None, after=None) -> None:
    _HOOKS[0], _HOOKS[1] = before, after
_stats = {"enters": 0, "waits": 0, "waited_s": 0.0, "timeouts": 0}


def enabled() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


_ON = enabled()


def enter() -> None:
    """The scheduler thread enters the pre-replay serial stretch (idempotent)."""
    _gov_mark()  # formhp-transhost-1029: a decode round is live (the swap CPU budget only runs beside rounds)
    if _free.is_set():
        _free.clear()
        _stats["enters"] += 1
        h = _HOOKS[0]
        if h is not None:
            try:
                h()
            except Exception:  # noqa: BLE001 -- a hook never stops the round
                pass


def leave() -> None:
    """The verify replay is launched (or the round ended): background work may take the GIL again (idempotent)."""
    if not _free.is_set():
        _free.set()
        h = _HOOKS[1]
        if h is not None:
            try:
                h()
            except Exception:  # noqa: BLE001 -- a hook never stops the round
                pass


def in_stretch() -> bool:
    return not _free.is_set()


def wait_outside(max_s: float = DEFAULT_MAX_S) -> float:
    """Between two background units: while the stretch is open, wait for its end, at most ``max_s``. Returns seconds waited."""
    if not _ON or _free.is_set():
        return 0.0
    t0 = time.perf_counter()
    ok = _free.wait(max(0.0, float(max_s)))
    dt = time.perf_counter() - t0
    _stats["waits"] += 1
    _stats["waited_s"] += dt
    if not ok:
        _stats["timeouts"] += 1
    return dt


def stats() -> dict:
    return dict(_stats)


def reset_for_tests(on: bool = True) -> None:
    global _ON
    _ON = bool(on)
    _free.set()
    for k in _stats:
        _stats[k] = 0.0 if k == "waited_s" else 0
