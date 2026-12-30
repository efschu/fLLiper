# SPDX-License-Identifier: Apache-2.0
"""formhp-roomchg-1105 STREAMS-BUSY: named CUDA streams for the KV-elastic grow's device fence (instrument only).

The grow's ``sync1`` is ``torch.cuda.synchronize()`` -- device-wide, so it also waits for copies on streams that never read an arena
row (230ci: sync1 outliers 32 / 86 / 98 ms beside S108 TURN-END-COPY 183 ms, L3 write-behind, swap staging). Before a reader-only
fence (Hebel 3) can be designed, the boot must say WHICH stream the fence waited
for. This module is the registry: a stream owner calls :func:`note` once with a short name; :func:`timed_sync` queries every live
named stream, waits on the busy ones one by one (each wait attributed to its name) and then runs the device-wide sync exactly as
before -- the fence itself is unchanged (``torch.cuda.synchronize()`` is always the last call), only its time is split.

No import of anything heavy (the cache controller, the cold stream and the swap cascade import this at construction time).
``FLLIPER_FORMHP_KV_SYNC_ATTRIB=0`` = the plain ``torch.cuda.synchronize()`` without queries.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any, Iterable, List, Optional, Tuple

_LOCK = threading.Lock()
#: (name, callable -> the stream object)
_REG: List[Tuple[str, Any]] = []
_CAP = 64


def attrib_on() -> bool:
    raw = str(os.environ.get("FLLIPER_FORMHP_KV_SYNC_ATTRIB", "1") or "").strip().lower()
    return raw not in ("0", "false", "off", "no")


def note(name: str, stream: Any) -> None:
    """Register ``stream`` under ``name`` (idempotent per object). Never raises."""
    if stream is None:
        return
    try:
        # nemochonk-1222: held, never a weak reference: torch 2.11 does not clear those when a ``torch.cuda.Stream`` dies (THCPStream_dealloc has no PyObject_ClearWeakRefs),
        # ``r()`` would read freed memory. The object is a number around one of the pool's / the driver's streams, which live as long as the process: nothing is kept alive.
        ref: Any = (lambda s=stream: s)
        with _LOCK:
            for n, r in _REG:
                if r() is stream:
                    return
            _REG.append((str(name), ref))
            if len(_REG) > _CAP:
                del _REG[: len(_REG) - _CAP]
    except Exception:  # noqa: BLE001 -- an instrument never breaks its caller
        pass


def named(extra: Iterable[Tuple[str, Any]] = ()) -> List[Tuple[str, Any]]:
    """The live registered streams plus ``extra`` (name, stream) pairs, each object once."""
    out: List[Tuple[str, Any]] = []
    seen: set = set()
    with _LOCK:
        reg = list(_REG)
    for n, r in list(extra) + [(n, r()) for n, r in reg]:
        if r is None or id(r) in seen:
            continue
        seen.add(id(r))
        out.append((n, r))
    return out


def timed_sync(extra: Iterable[Tuple[str, Any]] = (), sync: Optional[Any] = None) -> Tuple[float, str]:
    """The device fence with its wait split by stream: ``(total ms, "name:ms,...,rest:ms")``.

    1. ``query()`` every named stream (+ the caller's current stream as ``cur``): the busy ones are what the fence will wait for;
    2. ``synchronize()`` each busy stream in that order, its wait attributed to its name (a later stream that finished meanwhile
       costs ~0);
    3. ``torch.cuda.synchronize()`` (or ``sync``) -- the unchanged device-wide fence; its own time is ``rest`` (unnamed streams).
    The text is "none" when no named stream was busy and ``rest`` < 1 ms."""
    import torch

    t0 = time.perf_counter()
    if not attrib_on():
        (sync or torch.cuda.synchronize)()
        return (time.perf_counter() - t0) * 1e3, "off"
    parts: List[str] = []
    try:
        pairs = named(list(extra) + [("cur", torch.cuda.current_stream())])
        busy = []
        for n, s in pairs:
            try:
                if not bool(s.query()):
                    busy.append((n, s))
            except Exception:  # noqa: BLE001 -- a stream of a torn-down owner: not named
                continue
        for n, s in busy:
            t = time.perf_counter()
            s.synchronize()
            parts.append(f"{n}:{(time.perf_counter() - t) * 1e3:.1f}")
    except Exception:  # noqa: BLE001 -- the device-wide fence below still runs
        parts.append("err")
    t = time.perf_counter()
    (sync or torch.cuda.synchronize)()
    rest = (time.perf_counter() - t) * 1e3
    if parts or rest >= 1.0:
        parts.append(f"rest:{rest:.1f}")
    return (time.perf_counter() - t0) * 1e3, (",".join(parts) if parts else "none")


def _reset_for_tests() -> None:
    with _LOCK:
        _REG.clear()
