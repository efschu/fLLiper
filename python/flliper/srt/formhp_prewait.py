# SPDX-License-Identifier: Apache-2.0
"""formhp-hostrunde-1027: FORMHP-PREWAIT -- host work the Form B decode round does inside its length wait.

Why. The DFLASH decode round of Form B waits once per round for the previous round's committed lengths
(``seq_lens_cpu_ready``, FORMHP-DSTEP ``d_wait``): the scheduler thread has queued the accept / draft-KV work of round N and now
waits for the card to finish round N's verify. Clean formb75 (753fd0c40, bs1, no other load) read ``d_wait``
4.0-7.2 ms per round. Right after that wait the round's pre-replay stretch begins (``d_build`` .. ``v_replay``, 5.8 ms on the
same rounds), in which the card has nothing to do but the draft: every host millisecond there is a millisecond of round. The
swap cascade's tick sat in that stretch (``v_tick`` 2.2-2.8 ms median, 28-57 ms for a job-producing plan) although its plan
needs nothing of round N -- only the decayed usage of many rounds and the placement, which does not move while no job runs.

What. A hook list run by the round right BEFORE the blocking wait. The swap cascade installs
``CascadeSwapDriver.prewait``: it computes the next tick's IDLE plan here and the tick applies it (or plans inline when anything
it was built on moved). Same work, same order of effects at the round boundary -- only its place moves from the card's idle
stretch into the host's idle wait. When the host has no wait to spare (POST longer than the GPU window, ``d_wait`` ~0) the work
costs what it cost before.

Cost: one list truth test per round when nothing is installed. ``FLLIPER_FORMHP_PREWAIT_PLAN`` (default on; 0/false/no/off =
nothing installs, every tick plans inline exactly as before).

POST-WAIT (formhp-bs1-1027). A second hook list run right AFTER the length wait returned. At that point round N's verify graph
is complete (the wait returns behind round N's accept, which the stream runs behind that graph), and the host's next window is
this round's verify replay: from here to ``v_replay`` the card has only the draft, and the host's serial pre-replay stretch
(``d_build`` .. ``v_drain``, 2.1-3.6 ms on formb94) runs. The swap cascade installs ``CascadeSwapDriver.postwait``: when the
next tick will land a COMMIT part, it starts that part's CPU-row byte copies (host memcpy, the GIL released inside
``copy_``) on a helper thread here, and the tick joins them and flips -- the copies overlap the pre-replay stretch instead of
sitting in ``v_tick``. ``FLLIPER_FORMHP_SWAP_POSTWAIT`` (default on; 0/false/no/off = nothing installs, every tick copies
inline exactly as before).

Fremdprojekte: the overlap idea is upstream SGLang's overlap scheduler / spec-v2 (the host prepares round N+1 while the card
runs round N, ``managers/overlap_utils`` in this tree) and Basalt's adapt round beside the draft (generate.cpp 9349-9380, MIT,
Basalt) -- the idea, not code; neither has a swap cascade to place.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, List

logger = logging.getLogger(__name__)

__all__ = ["ENV", "ENV_POST", "enabled", "enabled_post", "install", "install_post", "uninstall", "uninstall_post", "run",
           "run_post", "hooks", "hooks_post", "stats", "reset_for_tests"]

ENV = "FLLIPER_FORMHP_PREWAIT_PLAN"
ENV_POST = "FLLIPER_FORMHP_SWAP_POSTWAIT"

_HOOKS: List[Callable[[], Any]] = []
_POST: List[Callable[[], Any]] = []
_stats = {"runs": 0, "ms": 0.0, "errors": 0, "post_runs": 0, "post_ms": 0.0, "post_errors": 0}


def enabled() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def install(fn: Callable[[], Any]) -> bool:
    """Add a hook (idempotent). False when the switch is off (nothing installed)."""
    if not enabled():
        return False
    if fn not in _HOOKS:
        _HOOKS.append(fn)
    return True


def uninstall(fn: Callable[[], Any]) -> None:
    try:
        _HOOKS.remove(fn)
    except ValueError:
        pass


def hooks() -> tuple:
    return tuple(_HOOKS)


def run() -> None:
    """Run every hook once (the decode round, right before its host length wait). A hook that raises is removed and named
    once: the work it did here then runs at its old place (the tick plans inline)."""
    if not _HOOKS:
        return
    t0 = time.perf_counter()
    for fn in tuple(_HOOKS):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 -- an overlap never breaks the round
            _stats["errors"] += 1
            uninstall(fn)
            logger.warning("FORMHP-PREWAIT hook %s removed after %s: %s -- its work runs at its old place",
                           getattr(fn, "__qualname__", fn), type(exc).__name__, exc)
    _stats["runs"] += 1
    _stats["ms"] += (time.perf_counter() - t0) * 1e3


def enabled_post() -> bool:
    return str(os.environ.get(ENV_POST, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def install_post(fn: Callable[[], Any]) -> bool:
    """Add a post-wait hook (idempotent). False when ``FLLIPER_FORMHP_SWAP_POSTWAIT`` is off (nothing installed)."""
    if not enabled_post():
        return False
    if fn not in _POST:
        _POST.append(fn)
    return True


def uninstall_post(fn: Callable[[], Any]) -> None:
    try:
        _POST.remove(fn)
    except ValueError:
        pass


def hooks_post() -> tuple:
    return tuple(_POST)


def run_post() -> None:
    """Run every post-wait hook once (the decode round, right after its host length wait returned). A hook that raises is
    removed and named once: its work then runs at its old place (the tick)."""
    if not _POST:
        return
    t0 = time.perf_counter()
    for fn in tuple(_POST):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 -- an overlap never breaks the round
            _stats["post_errors"] += 1
            uninstall_post(fn)
            logger.warning("FORMHP-POSTWAIT hook %s removed after %s: %s -- its work runs at its old place (the tick)",
                           getattr(fn, "__qualname__", fn), type(exc).__name__, exc)
    _stats["post_runs"] += 1
    _stats["post_ms"] += (time.perf_counter() - t0) * 1e3


def stats() -> dict:
    return dict(_stats)


def reset_for_tests() -> None:
    _HOOKS.clear()
    _POST.clear()
    for k in _stats:
        _stats[k] = 0.0 if k.endswith("ms") else 0
