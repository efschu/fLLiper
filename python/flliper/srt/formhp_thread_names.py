# SPDX-License-Identifier: Apache-2.0
"""formhp-roundside-B3-1105: every Python thread of the Form B host carries its own OS name (htop / top -H / py-spy / perf).

Finding (230cv): all 124 threads of the host process showed as ``flliper::schedu`` -- the process name the main thread set, which every
thread inherits on Linux (``comm`` is per thread, 15 bytes + NUL, copied at clone). Python's ``threading.Thread(name=...)`` names only the
Python object (CPython < 3.14 does not call ``pthread_setname_np``), so the side thread, the swap lanes, the copy workers, the fill and
KV-AHEAD threads were indistinguishable; the 100 % of the side thread looked like the scheduler.

What this does (once per process, :func:`install`):
* future threads: ``threading.Thread._bootstrap_inner`` (runs IN the new thread before ``run``) is wrapped to set the OS name from the Python
  name with ``prctl(PR_SET_NAME)``;
* threads already running: ``pthread_setname_np(ident, name)`` (on Linux ``Thread.ident`` is the ``pthread_t``).
The name is the Python name shortened to 15 bytes: ``formhp-`` -> ``fh-``, ``flliper-`` -> ``fl-`` (``formhp-room-copy-1`` -> ``fh-room-copy-1``).
The main thread keeps its name. C++ threads (``std::thread`` in formhp_bg / the native lanes) name themselves or not -- not reachable here.
Never raises; a platform without prctl / pthread_setname_np leaves names as they are.

Switch ``FLLIPER_FORMHP_THREAD_NAMES`` (default on). Line ``FORMHP-THREAD-NAMES ON`` with the count of threads named at install.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import sys
import threading
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-THREAD-NAMES"
PR_SET_NAME = 15
_STATE: Dict[str, Any] = {"installed": False, "libc": None, "orig": None, "named": 0}


def on() -> bool:
    raw = str(os.environ.get("FLLIPER_FORMHP_THREAD_NAMES", "1") or "").strip().lower()
    return raw not in ("0", "false", "off", "no")


def short_name(name: str) -> bytes:
    """The OS name for a Python thread name: ``formhp-`` -> ``fh-``, ``flliper-`` -> ``fl-``, ASCII, at most 15 bytes."""
    n = str(name or "")
    for long_, short in (("formhp-", "fh-"), ("flliper-", "fl-"), ("ThreadPoolExecutor-", "pool-")):
        if n.startswith(long_):
            n = short + n[len(long_):]
    b = n.encode("ascii", "replace")[:15]
    return b or b"py-thread"


def _libc() -> Any:
    lc = _STATE["libc"]
    if lc is None:
        lc = _STATE["libc"] = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
    return lc


def set_current(name: str) -> bool:
    """Name the CALLING thread (prctl PR_SET_NAME). True on success."""
    try:
        return int(_libc().prctl(PR_SET_NAME, ctypes.c_char_p(short_name(name)), 0, 0, 0)) == 0
    except Exception:  # noqa: BLE001
        return False


def set_other(ident: int, name: str) -> bool:
    """Name another thread by its ``pthread_t`` (``Thread.ident``). True on success."""
    try:
        f = _libc().pthread_setname_np
        f.argtypes = [ctypes.c_ulong, ctypes.c_char_p]
        f.restype = ctypes.c_int
        return int(f(ctypes.c_ulong(int(ident)), short_name(name))) == 0
    except Exception:  # noqa: BLE001
        return False


def install() -> int:
    """Once per process: wrap the thread bootstrap (future threads) and name the running ones. Returns the threads named now."""
    if _STATE["installed"] or not on():
        return 0
    _STATE["installed"] = True
    orig = getattr(threading.Thread, "_bootstrap_inner", None)
    if callable(orig) and not getattr(orig, "_formhp_named", False):
        def _bootstrap_inner(self: threading.Thread) -> Any:
            set_current(self.name)
            sc = sys.modules.get("flliper.srt.formhp_sched_core")
            if sc is not None:
                sc.leave_core()                                     # qwen-1224: a thread scheduler-main starts inherits its core -- it is off it before its first line
            return orig(self)

        _bootstrap_inner._formhp_named = True  # type: ignore[attr-defined]
        _STATE["orig"] = orig
        threading.Thread._bootstrap_inner = _bootstrap_inner  # type: ignore[assignment]
    n = 0
    main = threading.main_thread()
    for t in threading.enumerate():
        if t is main or t.ident is None:
            continue
        if set_other(int(t.ident), t.name):
            n += 1
    _STATE["named"] = n
    logger.info("%s ON: every Python thread carries its own OS name (prctl / pthread_setname_np; formhp- -> fh-, 15 bytes): %d running thread(s) "
                "named now, every later one at its start (formhp-roundside-B3-1105; FLLIPER_FORMHP_THREAD_NAMES=0 = all inherit the process name)",
                MARK, n)
    return n


def os_name(native_id: Optional[int] = None) -> Optional[str]:
    """The OS name of a thread (``/proc/self/task/<tid>/comm``), the calling thread's when ``native_id`` is None."""
    try:
        tid = threading.get_native_id() if native_id is None else int(native_id)
        with open(f"/proc/self/task/{tid}/comm", "r") as fh:
            return fh.read().strip()
    except Exception:  # noqa: BLE001
        return None


def _uninstall_for_tests() -> None:
    orig = _STATE.get("orig")
    if orig is not None:
        threading.Thread._bootstrap_inner = orig  # type: ignore[assignment]
    _STATE.update({"installed": False, "orig": None, "named": 0})
