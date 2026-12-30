# SPDX-License-Identifier: Apache-2.0
"""formhp-capwall-1110 (V1): the CAPTURE WALL.

Nine boots died on 10.11. on paths that ran for the first time in that image; two of them (7xc5b2m, 7xc5c) were the same class: a CACHED DEVICE BUFFER created for the
first time INSIDE a CUDA-graph capture -- the copy that fills it is only RECORDED there, the tensor stays unfilled (or lives only in the graph's pool) and later eager
kernels read garbage -- and the exception was swallowed into an eager fallback (7xc5c2: "silent garbage", Xid 13). The rule, now one module for every card:

  1. WHILE A GRAPH IS CAPTURED A FLAG STANDS. ``capture(name)`` is the context every capture wraps itself in (a thread-local depth, so a capture on a stream that is not the
     current one is covered too); ``capturing()`` is that flag OR ``torch.cuda.is_current_stream_capturing()``.
  2. EVERY FIRST CREATION OF A CACHED DEVICE BUFFER THROWS WITH A NAME in a capture: ``device_cache(cache, key, name, build)`` returns the cached value, builds it OUTSIDE a capture,
     and inside a capture on a MISS raises :class:`CaptureWallError` naming the buffer, the key and the caller's file:line -- never an unfilled tensor, never a silent build.
  3. A PREBUILD LIST stands before the capture: every site that owns such a cache registers a builder (``register_prebuild``); ``run_prebuild(device)`` runs them all
     OUTSIDE any capture (it raises inside one) and names each item with its size and time (the line ``FORMHP-CAPTURE-WALL PREBUILD``), so a capture that follows
     finds every buffer in place, and a registered-but-missed buffer is listed instead of found by a dead boot.
  4. NO SILENT FALLBACK TO EAGER: a capture's ``except`` does ``raise no_eager_fallback(what, exc) from exc``: the :class:`CaptureWallError` it returns chains the original
     exception (traceback kept) and the call logs ``FORMHP-CAPTURE-WALL FAIL`` with the first frames of the cause; the caller does not go on eagerly.

stdlib + torch (imported lazily: the module is importable and testable without CUDA).
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, Tuple

TAG = "FORMHP-CAPTURE-WALL"
logger = logging.getLogger("flliper.formhp.capturewall")


class CaptureWallError(RuntimeError):
    """A cached device buffer was missed inside a capture, a prebuild ran inside a capture, or a capture failed and the eager fallback is forbidden."""


_tls = threading.local()
_lock = threading.Lock()
_names: List[str] = []          # the captures running now (any thread), for the line
_active = 0


def _depth() -> int:
    return int(getattr(_tls, "depth", 0))


@contextmanager
def capture(name: str):
    """The flag of a capture. Wrap every graph capture (``torch.cuda.graph``, a low-level capture_begin/end, the CXXLOOP recorder, a V100 piece capture) in it."""
    global _active
    _tls.depth = _depth() + 1
    with _lock:
        _active += 1
        _names.append(name)
    try:
        yield
    finally:
        _tls.depth = _depth() - 1
        with _lock:
            _active -= 1
            try:
                _names.remove(name)
            except ValueError:
                pass


def _torch_capturing() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 -- no torch / no driver: only the flag counts
        return False


def capturing() -> bool:
    """True while THIS thread is inside :func:`capture` or its current stream is being captured."""
    return _depth() > 0 or _torch_capturing()


def active_captures() -> Tuple[str, ...]:
    with _lock:
        return tuple(_names)


def _site(skip: int = 2) -> str:
    try:
        f = sys._getframe(skip)
        while f is not None and f.f_code.co_filename == __file__:
            f = f.f_back
        return f"{f.f_code.co_filename.rsplit('/', 1)[-1]}:{f.f_lineno} {f.f_code.co_name}" if f is not None else "?"
    except Exception:  # noqa: BLE001
        return "?"


# ---------------------------------------------------------------------------------------------------------------------------- the cache + the prebuild list
_PREBUILD: Dict[str, Callable[[Any], Any]] = {}
_BUILT: Dict[str, Tuple[float, int]] = {}


def device_cache(cache: Dict[Any, Any], key: Any, name: str, build: Callable[[], Any]) -> Any:
    """``cache[key]`` or, on a miss OUTSIDE a capture, ``build()`` stored in ``cache``. A miss INSIDE a capture raises :class:`CaptureWallError` naming ``name``, ``key``
    and the caller's file:line (the tensor would only be recorded, never filled)."""
    v = cache.get(key)
    if v is not None:
        return v
    if capturing():
        raise CaptureWallError(
            f"{TAG}: the cached device buffer '{name}' (key {key!r}) was first needed INSIDE a CUDA-graph capture ({', '.join(active_captures()) or 'stream capture'}) at "
            f"{_site()}: a build there is only recorded, the buffer would stay unfilled. Register it with register_prebuild() and build it before the capture "
            f"(run_prebuild)")
    v = build()
    cache[key] = v
    return v


def register_prebuild(name: str, builder: Callable[[Any], Any]) -> None:
    """Declare a cached device buffer that must exist before any capture: ``builder(device)`` creates and caches it. Re-registering a name replaces the builder."""
    with _lock:
        _PREBUILD[name] = builder


def prebuild_list() -> Tuple[str, ...]:
    with _lock:
        return tuple(_PREBUILD)


def run_prebuild(device: Any, emit: Optional[Callable[[str], None]] = None) -> List[Tuple[str, float, Optional[int]]]:
    """Run every registered builder for ``device`` OUTSIDE a capture; ``[(name, ms, bytes or None), ...]``. Inside a capture it raises. A builder that raises is NAMED
    and the error propagates (a boot that cannot prebuild must not capture)."""
    if capturing():
        raise CaptureWallError(f"{TAG}: run_prebuild called INSIDE a capture ({', '.join(active_captures()) or 'stream capture'}) at {_site()}")
    with _lock:
        items = list(_PREBUILD.items())
    out: List[Tuple[str, float, Optional[int]]] = []
    for name, fn in items:
        t0 = time.perf_counter()
        try:
            r = fn(device)
        except BaseException as exc:  # noqa: BLE001 -- named, then propagated
            (emit or logger.error)(f"{TAG} PREBUILD FAIL '{name}': {type(exc).__name__}: {exc}")
            raise
        ms = (time.perf_counter() - t0) * 1e3
        nbytes = int(r) if isinstance(r, int) and not isinstance(r, bool) else None
        _BUILT[name] = (ms, nbytes or 0)
        out.append((name, ms, nbytes))
    (emit or logger.info)(f"{TAG} PREBUILD {len(out)} item(s) before the capture: "
                          + (", ".join(f"{n} {ms:.1f} ms" + (f" {b / 2**20:.1f} MiB" if b else "") for n, ms, b in out) or "(none registered)"))
    return out


def no_eager_fallback(what: str, exc: BaseException, emit: Optional[Callable[[str], None]] = None) -> "CaptureWallError":
    """The error a capture's ``except`` raises instead of going on eagerly -- ``raise no_eager_fallback(what, exc) from exc`` (the original exception stays chained; its first
    frames are in the log line)."""
    tb = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    frames = traceback.extract_tb(exc.__traceback__)[-3:] if exc.__traceback__ is not None else []
    where = " <- ".join(f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno} {f.name}" for f in reversed(frames)) or "?"
    (emit or logger.error)(f"{TAG} FAIL '{what}': {tb} [{where}] -- no eager fallback (it ran garbage on 7xc5c2)")
    return CaptureWallError(f"{TAG}: capture '{what}' failed ({type(exc).__name__}: {exc}); the eager fallback is forbidden")
