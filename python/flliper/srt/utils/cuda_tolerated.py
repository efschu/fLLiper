# SPDX-License-Identifier: Apache-2.0
"""A CUDA runtime error that a caller deliberately TOLERATES is named and cleared, never handed on.

A failed runtime call (``cudaHostRegister`` / ``cudaHostUnregister`` / ...) leaves its code in the calling thread's
last-error slot of the libcudart instance it went through. The NEXT call that reads that slot -- torch's kernel launch
check is ``cudaGetLastError`` -- raises it from an unrelated place (the 712 smoke of 26.10.: ``torch.zeros`` died with
'part or all of the requested memory range is already mapped' one line after a register that had merely returned a
non-zero code). A caller that falls back and goes on therefore must

* NAME the error in the log (``CUDA-ERR-TOLERATED <what> -> <rc> (<name>); <consequence>``), and
* CLEAR the slot -- in EVERY libcudart this process has loaded (torch's, barlink's ``CDLL("libcudart.so")``, a helper's):
  which instance a ctypes caller reached is not always the one torch reads (formb65).

formhp-va208-1026: written for the formb64..68 audit (the 3080s' 208 'resource already mapped'); the audit showed the 208
itself was NOT inherited (every checkpoint clean), but it found tolerated codes in the push path and in the host pools
(712 accepted as 'already registered' and left in the slot) that would be. Never raises.
"""
from __future__ import annotations

import ctypes
import logging
import os
from typing import Any, Callable, List, Optional, Sequence

logger = logging.getLogger(__name__)

MARK = "CUDA-ERR-TOLERATED"

#: fallback names when no runtime is loaded (CPU tests) or ``cudaGetErrorName`` is unavailable
_NAMES = {1: "cudaErrorInvalidValue", 2: "cudaErrorMemoryAllocation", 208: "cudaErrorAlreadyMapped",
          712: "cudaErrorHostMemoryAlreadyRegistered", 713: "cudaErrorHostMemoryNotRegistered",
          800: "cudaErrorNotPermitted", 801: "cudaErrorNotSupported"}


def code_of(rc: Any) -> int:
    """``int`` of a cudaError as ctypes (int), torch's binding (enum with ``.value``) or a plain int return it."""
    try:
        return int(getattr(rc, "value", rc))
    except Exception:  # noqa: BLE001
        return -1


def loaded_runtimes() -> List[Any]:
    """Every libcudart instance this process has loaded (``/proc/self/maps``), opened ``RTLD_NOLOAD`` -- the same handles
    torch, barlink and the C++ helpers use. Not cached: a runtime loaded later (a JIT helper) is found too. Only read on
    an error path."""
    out: List[Any] = []
    seen = set()
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 6 and "libcudart" in parts[-1] and parts[-1] not in seen:
                    seen.add(parts[-1])
                    try:
                        out.append(ctypes.CDLL(parts[-1], mode=getattr(os, "RTLD_NOLOAD", 4) | getattr(os, "RTLD_LAZY", 1)))
                    except OSError:
                        pass
    except OSError:
        pass
    return out


def error_name(rc: int, rts: Optional[Sequence[Any]] = None) -> str:
    for rt in (rts if rts is not None else loaded_runtimes()):
        fn = getattr(rt, "cudaGetErrorName", None)
        if fn is None:
            continue
        try:
            fn.restype = ctypes.c_char_p
            got = fn(ctypes.c_int(int(rc)))
            if got:
                return got.decode(errors="replace")
        except Exception:  # noqa: BLE001
            continue
    return _NAMES.get(int(rc), "cudaError")


def clear_last_error(rts: Optional[Sequence[Any]] = None) -> List[int]:
    """``cudaGetLastError`` (read AND reset) in every given / loaded runtime, this thread. -> the non-zero codes found."""
    found: List[int] = []
    for rt in (rts if rts is not None else loaded_runtimes()):
        fn = getattr(rt, "cudaGetLastError", None)
        if fn is None:
            continue
        try:
            c = code_of(fn())
        except Exception:  # noqa: BLE001
            continue
        if c:
            found.append(c)
    return found


def tolerate(what: str, rc: Any, *, consequence: str = "the caller falls back", rts: Optional[Sequence[Any]] = None,
             log: Optional[Callable[..., None]] = logger.warning) -> str:
    """``rc`` of the runtime call ``what`` is non-zero and the caller goes on: clear the last-error slot (``rts``, default:
    every loaded libcudart) and name it. ``log=None``: no log line (the caller raises with the returned text instead).
    -> the text (``""`` for ``rc == 0``)."""
    c = code_of(rc)
    if c == 0:
        return ""
    found = clear_last_error(rts)
    others = sorted({x for x in found if x != c})
    text = (f"{MARK} {what} -> {c} ({error_name(c, rts)}); {consequence}; last error cleared"
            + (f" (also pending and cleared: {', '.join(f'{x} ({error_name(x, rts)})' for x in others)})" if others else ""))
    if log is not None:
        try:
            log(text)
        except Exception:  # noqa: BLE001
            pass
    return text
