# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: the errors an optimisation or an instrument survives on purpose.

A hook that must never stop a round catches everything. That is right for the round and wrong for whoever looks for the reason afterwards: the thing silently does nothing, or writes the same
line a thousand times a second. :func:`note` counts every such error by place and writes one line a place and minute, with the file and line it came from; :func:`text` is the running total for a
line that comes anyway (FORMHP-SWAP-SUMMARY), so that also the last ones of a burst are named."""
from __future__ import annotations

import logging
import os
import sys
import time
import traceback
from typing import Dict, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-SWALLOWED"
LINE_S = 60.0
#: place -> how often since the boot
COUNTS: Dict[str, int] = {}
_SAID: Dict[str, Tuple[float, int]] = {}


def at(exc: BaseException) -> str:
    """``file.py:123 in function`` of the innermost Python frame the error came from ("?" without a traceback)."""
    tb = traceback.extract_tb(exc.__traceback__)
    return f"{os.path.basename(tb[-1].filename)}:{tb[-1].lineno} in {tb[-1].name}" if tb else "?"


def note(where: str, exc: BaseException, what: str = "") -> int:
    """One more error survived at ``where`` (``what`` = what does not happen because of it). -> how many there since the boot. Never raises."""
    n = COUNTS[where] = COUNTS.get(where, 0) + 1
    try:
        now = time.monotonic()
        t, said = _SAID.get(where, (float("-inf"), 0))
        if now - t >= LINE_S:
            _SAID[where] = (now, n)
            logger.warning("%s where=%s n=%d new=%d last=%s: %s at %s%s", MARK, where, n, n - said, type(exc).__name__, str(exc)[:200], at(exc), f" -- {what}" if what else "")
    except Exception:  # noqa: BLE001 -- the one place that has nobody left to tell
        pass
    return n


def note_poison(where: str, exc: BaseException) -> bool:
    """``barlink_abort_gate.note_poison`` (is the CUDA context gone? the first one is recorded and named) for the modules that the V100s' own process loads, too. That process does not carry the transports: the
    gate's package brings 841 modules with it, and an import that fails inside the handler would end what the handler lets go on. There the error is counted and named here (:func:`note`). -> True = the context
    is gone and the gate knows it."""
    if "flliper.srt.distributed" not in sys.modules:
        note(where, exc)
        return False
    from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison as ask

    return ask(where, exc)


def text() -> str:
    """`` swallowed=place:count,...`` or "" while there is none."""
    return " swallowed=" + ",".join(f"{k}:{v}" for k, v in sorted(COUNTS.items())) if COUNTS else ""
