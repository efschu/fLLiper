# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1225 (FORMHP-STAY-RESIDENT): the process that takes the requests and the one that writes the text keep what they USE in the host's RAM.

Seen on the 422B: the host's RAM is full of experts, cold private memory goes to the swap, and between two requests the front looks cold: 48 MiB in RAM, 1 118 MiB in the swap; splitting a prompt
into tokens took 500 - 850 ms instead of 20 - 60, the first token 2.25 s instead of 0.8. From its first request on such a process locks what is in RAM and whatever it touches from then on
(``mlockall(MCL_CURRENT | MCL_FUTURE | MCL_ONFAULT)``); what only the start needed (imports, model classes) is never touched, so it stays in the swap and costs nothing.
Switch ``FLLIPER_FORMHP_STAY_RESIDENT`` (default on). Never raises."""
from __future__ import annotations

import ctypes
import logging
import os
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)
MARK, ENV = "FORMHP-STAY-RESIDENT", "FLLIPER_FORMHP_STAY_RESIDENT"
MCL_CURRENT, MCL_FUTURE, MCL_ONFAULT = 1, 2, 4
_N: Dict[str, int] = {}


def _mlockall(flags: int) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    return 0 if libc.mlockall(ctypes.c_int(flags)) == 0 else int(ctypes.get_errno() or -1)


def _status() -> str:
    try:
        with open("/proc/self/status") as fh:
            v = dict(line.split(":", 1) for line in fh if line.startswith(("VmRSS", "VmSwap", "VmLck")))
        return ", ".join(f"{k} {int(v[k].split()[0]) >> 10} MiB" for k in ("VmRSS", "VmSwap", "VmLck") if k in v)
    except Exception:  # noqa: BLE001
        return "sizes not readable"


def note(who: str, lock: Optional[Callable[[int], int]] = None) -> Any:
    """Called once a request / batch by the process ``who``: the first call locks, the 64th says what it came to. -> the lock's rc at the first call, else None."""
    n = _N[who] = _N.get(who, 0) + 1
    if n not in (1, 64):
        return None
    try:
        if str(os.environ.get(ENV, "1") or "1").strip().lower() in ("0", "false", "off", "no"):
            return None
        if n == 64:
            logger.info("%s %s after 64: %s", MARK, who, _status())
            return None
        rc = int((lock or _mlockall)(MCL_CURRENT | MCL_FUTURE | MCL_ONFAULT))
        if rc == 0:
            logger.info("%s %s ON: what it touches from here on stays in RAM (%s; %s=0 = off)", MARK, who, _status(), ENV)
        else:
            logger.warning("%s %s not locked (errno %d, %s): it may be swapped out between requests", MARK, who, rc, os.strerror(rc) if rc > 0 else "?")
        return rc
    except Exception as exc:  # noqa: BLE001 -- as before
        logger.warning("%s %s not locked: %s: %s", MARK, who, type(exc).__name__, exc)
        return None
