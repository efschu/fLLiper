# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222: ``torch.cuda.Stream()`` never hands out the compute stream a second time.

WHY. torch keeps 32 streams per card and priority and hands them out ROUND ROBIN (c10/cuda/CUDAStream.cpp ``get_idx``: ``counter++ % 32``): the 33rd call gets the first
one again, whoever uses it. The decode rank of the 5090 draws 35 in a boot, always in the same order, and the 35th IS the 3rd: the compute stream. Until c11 that was the
switch records' "own" stream (1a35351800, a1f1ae8c18: every record stood behind the round); since those have a driver stream of their own the 35th goes to the next one
that asks (0b97331263, read out of the running process, 22.12.: 35 draws). Several late callers WAIT for their stream on the scheduler thread ("the wait covers
these zero fills only, not the compute queued on the caller's stream": formhp_kv_elastic._guard_stream, formhp_statecache.anchor_grow) -- on the compute stream that is the
rest of the round, or of a whole prefill pass.

WHAT. The scheduler names the streams nobody else may get (:func:`reserve`: the compute stream and the one the results are copied on, which waits for it every round). A draw
that hits one draws again. Every draw past the 32nd is a line in the log with its caller: what it got may be somebody else's stream -- a caller that must not stand behind
anybody takes ``formhp_devorder.own_stream``.

WHAT IT IS NOT. No books about who still holds a stream (4225427335 had them, through weak references to the stream objects): torch 2.11 never tells that a
``torch.cuda.Stream`` died -- ``THCPStream_dealloc`` (torch/csrc/cuda/Stream.cpp) lacks the ``PyObject_ClearWeakRefs`` its base class has, so the callback never comes and the
reference points at freed memory. The probe on the empty card found it before the boot (22.12.: 208 driver streams after 200 short draws). Never take a weak reference
to a CUDA stream or event.

``FLLIPER_FORMHP_STREAM_RESERVE`` (default on; 0 = torch's round robin). Anything unexpected in here: named once, the caller gets the stream torch drew.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from typing import Any, Dict, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-STREAM-RESERVE"
ENV = "FLLIPER_FORMHP_STREAM_RESERVE"
#: c10 kStreamsPerPool
POOL = 32
#: late draws written one by one, after that every LATE_EVERY-th
LATE_FIRST, LATE_EVERY = 12, 256

_RESERVED: Dict[Tuple[int, int], str] = {}                # (card, stream id) -> what it is
_DRAWS: Dict[Tuple[int, int], int] = {}                   # (card, priority) -> draws of this process so far
_ST = {"late": 0, "again": 0, "errors": 0}


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _error(what: str, exc: BaseException) -> None:
    _ST["errors"] += 1
    if _ST["errors"] == 1:
        logger.warning("%s: %s (%s: %s) -- torch's round robin serves", MARK, what, type(exc).__name__, exc)


def reserve(stream: Any, what: str) -> None:
    """``stream`` is ``what`` and is handed to nobody else from here on. Never raises."""
    try:
        if not on() or not int(getattr(stream, "stream_id", 0) or 0) & 1:    # (no card's / the default stream / a driver stream: the pool cannot draw it)
            return
        _RESERVED[(int(stream.device_index), int(stream.stream_id))] = what
        logger.info("%s cuda:%d no. %d of torch's %d streams is %s: no later torch.cuda.Stream() gets it", MARK, int(stream.device_index), int(stream.stream_id) >> 5, POOL, what)
    except Exception as exc:  # noqa: BLE001 -- as before then
        _error(f"{what} could not be reserved", exc)


def _caller() -> str:
    """The frame that asked for a stream: ``file.py:line function <thread>`` (past torch's own and the wrappers around the constructor)."""
    f = sys._getframe(2)
    while f is not None and ("/torch/" in f.f_code.co_filename or f.f_code.co_filename.endswith(("formhp_stream_reserve.py", "formhp_pfpool.py"))):
        f = f.f_back
    return "?" if f is None else f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno} {f.f_code.co_name} <{threading.current_thread().name}>"


def _drawn(again: Any, st: Any, priority: int) -> Any:
    """``st`` is what torch just drew; ``again()`` draws the next one."""
    dev, first = int(st.device_index), int(st.stream_id)
    key = (dev, int(priority))
    n = _DRAWS[key] = _DRAWS.get(key, 0) + 1
    what = _RESERVED.get((dev, first))
    got = st
    if what is not None:
        for _ in range(POOL - 1):
            got = again()
            _DRAWS[key] += 1
            if (dev, int(got.stream_id)) not in _RESERVED:
                break
        _ST["again"] += 1
    if n > POOL or what is not None:
        late = _ST["late"] = _ST["late"] + 1
        if late <= LATE_FIRST or late % LATE_EVERY == 0 or (what is not None and _ST["again"] <= LATE_FIRST):
            logger.info("%s draw no. %d on cuda:%d by %s: torch has %d streams and starts over -- %s no. %d (late draws so far: %d)", MARK, n, dev, _caller(), POOL,
                        "it gets, perhaps with somebody else," if what is None else f"no. {first >> 5} is {what}, it gets", int(got.stream_id) >> 5, late)
    return got


def install(cls: Any = None) -> bool:
    """Look at every draw of ``cls`` (``torch.cuda.Stream``; a stand-in in the tests). Touches no CUDA. The constructor is wrapped the way formhp_pfpool.install_stream_names
    has done it since 01.11.; the two live together in either order. ``torch.cuda.current_stream()`` / ``ExternalStream`` build an object around a stream there is: no draw."""
    if not on():
        logger.info("%s off (%s=0): torch.cuda.Stream() hands its %d streams out round robin, the compute stream among them", MARK, ENV, POOL)
        return False
    if cls is None:
        from torch.cuda import Stream as cls  # type: ignore[no-redef]
    if cls.__dict__.get("_formhp_reserve"):
        return True
    orig = cls.__new__

    def __new__(c, device=None, priority=0, **kwargs):
        st = orig(c, device=device, priority=priority, **kwargs)
        if kwargs or c is not cls:
            return st
        try:
            return _drawn(lambda: orig(c, device=device, priority=priority), st, priority)
        except Exception as exc:  # noqa: BLE001 -- as before then
            _error("a draw could not be checked", exc)
            return st

    cls.__new__ = staticmethod(__new__)
    cls._formhp_reserve = True
    return True


def arm() -> None:
    """A rank's first lines (managers/scheduler.run_scheduler_process), before anything of it draws a stream. Never raises."""
    try:
        install()
    except Exception as exc:  # noqa: BLE001 -- as before then
        _error("not installed", exc)


def _reset_for_tests() -> None:
    _RESERVED.clear()
    _DRAWS.clear()
    _ST.update(late=0, again=0, errors=0)
