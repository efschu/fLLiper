# SPDX-License-Identifier: Apache-2.0
"""formhp-tritoncache-1108: every rank process gets its own TRITON_CACHE_DIR sub-directory.

WHY
---
All rank processes of the container share one Triton on-disk cache (deploy env: ``TRITON_CACHE_DIR=/root/.triton``,
bind-mounted from the host). Two failure classes come from that sharing
(boot death 08.11., ``TypeError: function takes exactly
49 arguments (30 given)``):

1. Launcher arity mismatch on a warm load: the on-disk cache key leaves information out, so two different
   specializations of different kernels can share one entry, and the process that loads second binds the launcher of
   the first (upstream triton #12429). The arity difference in the boot's error line is exactly the parameter-count
   difference of the two kernels that were cold-loading in the same second.
2. Concurrent writers on one shared directory disturb each other's read-back during a cold boot (upstream triton
   #11512).

Both disappear when each process writes under its own sub-directory ``base/r<tp_rank>`` -- the downstream pattern of
vllm-windows #85 and prime-rl PR #3877.

WHAT
----
``arm_per_rank_triton_cache`` -- early in ``run_scheduler_process`` (right after the block-sync arm, before this rank
compiles or loads anything through Triton): when ``TRITON_CACHE_DIR`` is set, append this rank's own suffix
``base -> base/r<n>``. Idempotent: a base that already ends on a rank suffix (``r<digits>``) is left alone -- a second
call never stacks ``r0/r0``, and helper processes forked inside a rank keep that rank's directory. An unset
``TRITON_CACHE_DIR`` is kept unset (Triton's own default applies). Never raises.

The env read is still in time because Triton reads the variable LAZILY, at the first cache access:
triton/knobs.py:347 defines ``dir = env_str_callable_default("TRITON_CACHE_DIR", ...)`` whose ``get()``
(triton/knobs.py:117-121) calls ``getenv`` on every attribute read, and triton/runtime/cache.py:51 resolves
``knobs.cache.dir`` inside ``FileCacheManager.__init__`` -- not at import time.

Switch ``FLLIPER_TRITON_CACHE_PER_RANK`` default ON; ``0`` keeps the shared directory untouched. ON logs one line per
process: ``FORMHP-TRITON-CACHE on: per-rank dir=...``.

Boot cost: on the FIRST boot with this on, every rank compiles its kernels into its own directory (the shared warm
cache no longer covers them); that boot takes longer, later boots are warm per rank again.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

#: switch env, default ON; only an explicit ``0`` turns the per-rank split off
ENV_SWITCH = "FLLIPER_TRITON_CACHE_PER_RANK"

#: a trailing path component that already is a rank suffix (r0, r1, ...)
_RANK_SUFFIX = re.compile(r"^r\d+$")


def switch_on() -> bool:
    """True unless the env explicitly says ``0``."""
    return os.environ.get(ENV_SWITCH, "1").strip() != "0"


def _rank_tail(tp_rank: Any) -> str:
    try:
        return f"r{int(tp_rank)}"
    except (TypeError, ValueError):
        return f"r{tp_rank}"


#: formhp-tritoncache-log-1108: the verdict lines of THIS process. The arm runs before
#: configure_scheduler_process sets up the logger, so an INFO line from there goes nowhere (230v7l
#: boot 08.11.: no FORMHP-TRITON-CACHE line although r0..r2 were created). The lines are kept here
#: and report_armed() re-emits them once the logger stands.
_ARMED_LINES: list = []


def _note(log: Any, level: str, msg: str, *args: Any) -> None:
    _ARMED_LINES.append((level, msg, args))
    getattr(log, level)(msg, *args)


def report_armed(log: Any = None) -> int:
    """Re-emit the verdict line(s) of arm_per_rank_triton_cache after the logger is configured.
    Returns the number of lines emitted (0: arm never ran, or nothing to say). Never raises."""
    log = log or logger
    n = 0
    try:
        for level, msg, args in _ARMED_LINES:
            getattr(log, level)(msg, *args)
            n += 1
        if n == 0:
            log.info("FORMHP-TRITON-CACHE unset: no TRITON_CACHE_DIR to split, Triton's own default applies")
            n = 1
    except Exception:  # noqa: BLE001 -- a log line never stops a rank
        return n
    return n


def arm_per_rank_triton_cache(tp_rank: Any, *, log: Any = None) -> str:
    """Split the shared ``TRITON_CACHE_DIR`` for THIS process: ``base`` -> ``base/r<tp_rank>``.

    Called early in ``run_scheduler_process``, before this rank can compile or load anything through Triton
    (Triton resolves the env lazily at the first cache access -- see module docstring). Returns the verdict:
    ``off`` (switch ``FLLIPER_TRITON_CACHE_PER_RANK=0``) / ``unset`` (no shared dir to split) / ``already`` (base
    already ends on a rank suffix, nothing stacked) / ``set``. Never raises: a cache-layout problem must not stop a
    rank."""
    log = log or logger
    try:
        if not switch_on():
            _note(log, "info",
                "FORMHP-TRITON-CACHE off (%s=0): TRITON_CACHE_DIR stays shared for every rank", ENV_SWITCH
            )
            return "off"
        base = os.environ.get("TRITON_CACHE_DIR", "").strip()
        if not base:
            # Nothing set: Triton's own default (~/.triton) applies, unchanged.
            return "unset"
        parts = base.rstrip(os.sep).split(os.sep)
        tail = parts[-1] if parts else ""
        if _RANK_SUFFIX.match(tail):
            # Already split once (a re-arm in this process, or inheritance of the rank's own dir): keep it.
            _note(log, "info", "FORMHP-TRITON-CACHE already per-rank: dir=%s", base)
            return "already"
        new_dir = os.path.join(base, _rank_tail(tp_rank))
        os.environ["TRITON_CACHE_DIR"] = new_dir
        _note(log, "info", "FORMHP-TRITON-CACHE on: per-rank dir=%s", new_dir)
        return "set"
    except Exception as exc:  # noqa: BLE001 -- a cache layout never stops a rank
        _note(log, "warning", "FORMHP-TRITON-CACHE arm raised (%s: %s); TRITON_CACHE_DIR keeps its value",
                    type(exc).__name__, exc)
        return "failed"
