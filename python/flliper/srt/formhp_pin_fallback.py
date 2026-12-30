"""formhp-bs32-hf7d5-1112: a pinned host staging that falls back to the pageable tensor when the pinned host pool is exhausted.

hf6b 185511 (16 seats): ``FORMHP-RESERVE-PIN failed=150 cudaHostRegister error 2``, then a CUDA OOM in ``pin_memory()`` of ``_compute_mrope_positions`` killed the rank. Page-locked staging is an
optimisation (an asynchronous H2D), never a precondition. ONLY an allocation failure of the pinned pool is answered with the pageable tensor (``MemoryError``; a ``RuntimeError`` whose text names it:
"out of memory", ``cudaErrorMemoryAllocation``, "error 2"); every other error is thrown on. Named once and every 64th time, counted in ``PIN_FALLBACK``. Stdlib + torch only (importable from any module)."""
from __future__ import annotations

import collections
import logging
import re
import threading
from typing import Any, Dict

logger = logging.getLogger(__name__)

PIN_FALLBACK: Dict[str, Any] = {"n": 0, "last": ""}
_OOM_RE = re.compile(r"out of memory|cudaerrormemoryallocation|memory allocation|cuda error 2\b|error[ =:]*2\b|cudahostalloc", re.I)


def is_pin_alloc_failure(exc: BaseException) -> bool:
    """True only for the pinned pool's allocation failure: a ``MemoryError``, or a ``RuntimeError`` whose text names it."""
    if isinstance(exc, MemoryError):
        return True
    return isinstance(exc, RuntimeError) and bool(_OOM_RE.search(str(exc)))


#: formhp-pinpool-1126 (279): the pinned ALLOCATIONS under the capture gate (formhp_capture_gate.gated_pin / gated_pin_if / pinned_empty) fall
#: back the same way (default on; 0 = the allocation's error is raised, as before)
POOL_FALLBACK_ENV = "FLLIPER_FORMHP_PIN_POOL_FALLBACK"


def pool_fallback_on() -> bool:
    import os

    return str(os.environ.get(POOL_FALLBACK_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def note_fallback(where: str, nbytes: int, exc: BaseException) -> int:
    """One pinned allocation / pin that was answered with pageable memory: counted, named at the first and every 64th time. -> the count."""
    PIN_FALLBACK["n"] += 1
    PIN_FALLBACK["last"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    by = PIN_FALLBACK.setdefault("by", {})
    by[str(where)] = int(by.get(str(where), 0)) + 1
    PIN_FALLBACK["bytes"] = int(PIN_FALLBACK.get("bytes", 0)) + int(nbytes)
    n = PIN_FALLBACK["n"]
    if n == 1 or n % 64 == 0:
        logger.warning("FORMHP-PIN-FALLBACK #%d at %s: pin_memory() of %d bytes failed (%s) -- the values go through the PAGEABLE tensor, the copy waits for the stream "
                       "(pinned host pool exhausted; the rank lives, formhp-bs32-hf7d5-1112)", n, where, int(nbytes), PIN_FALLBACK["last"])
        from flliper.srt.formhp_registered import refused

        refused(str(where), int(nbytes), 2, f"the copy goes through pageable memory (n={n})")       # (how much the card has registered, and that this was too much)
    return int(n)


#: pageable stand-ins, the last ones: whoever asked for page-locked memory copies out of it with ``non_blocking=True`` and lets go of it -- torch keeps a page-locked block until the copy has read it, nobody a
#: pageable one, and CUDA does not promise that the copy has read it when the call returns
_KEPT: "collections.deque[Any]" = collections.deque()
KEEP_N, KEEP_BYTES = 256, 64 << 20
_KEPT_LOCK = threading.Lock()


def _keep(t: Any, nbytes: int) -> None:
    """``t`` lives on for :data:`KEEP_N` refusals behind it, or until the kept ones are more than :data:`KEEP_BYTES`: its memory is nobody else's while a copy may still read it."""
    gone = []                                                                # (they end behind the lock: what a tensor's end does is nobody's business in it)
    with _KEPT_LOCK:
        _KEPT.append((t, int(nbytes)))
        while len(_KEPT) > KEEP_N or len(_KEPT) > 1 and sum(n for _t, n in _KEPT) > KEEP_BYTES:
            gone.append(_KEPT.popleft())


def alloc_pinned_or_pageable(ctor: Any, args: Any, kwargs: Any, where: str) -> Any:
    """formhp-pinpool-1126 (279): ``ctor(*args, pin_memory=True, **kwargs)``; on the pinned pool's allocation failure the SAME tensor pageable
    (``ctor(*args, **kwargs)``), counted and named like :func:`pin_or_pageable`. Any other error, or the switch off: raised.

    Z1D66 (b7e98e2b82), the host at "MemAvailable 2.9-5.6 GiB": "episode=71 dense release not done: AcceleratorError: CUDA error:
    out of memory", "FORMHP-PIN-FALLBACK #1 at _compute_mrope_positions: pin_memory() of 3145728 bytes failed ... (pinned host pool
    exhausted; the rank lives)", and four seconds later "episode=71 END reason=abort: AcceleratorError: CUDA error: out of memory" inside
    the 64-block stage pass -- "WIDE-REFUSED rows=131072 ... aborted", "Scheduler hit an exception", the server ended. A page-locked
    buffer is an optimisation (an asynchronous copy), never a precondition; ~100 sites allocate through the gate's three functions and
    had no fallback. The rule for host RAM: nothing refuses for it, the server lets it come -- and must live when it comes."""
    try:
        return ctor(*args, pin_memory=True, **kwargs)
    except (RuntimeError, MemoryError) as exc:
        if not pool_fallback_on() or not is_pin_alloc_failure(exc):
            raise
        t = ctor(*args, **kwargs)
        try:
            nb = int(t.numel()) * int(t.element_size())
        except Exception:  # noqa: BLE001 -- an instrument
            nb = 0
        note_fallback(where, nb, exc)
        _keep(t, nb)
        try:
            t._formhp_pin_fallback = True      # :func:`was_fallback` -- the caller that keeps a "pinned" flag reads it
        except Exception:  # noqa: BLE001 -- not a tensor that takes attributes
            pass
        return t


def was_fallback(t: Any) -> bool:
    """(279) did :func:`alloc_pinned_or_pageable` answer this allocation with pageable memory?"""
    return bool(getattr(t, "_formhp_pin_fallback", False))


def pin_or_pageable(t: Any, where: str) -> Any:
    """``t.pin_memory()``; on the pinned pool's allocation failure ``t`` itself (pageable) with a named line and a counter; any other error is raised."""
    try:
        return t.pin_memory()
    except (RuntimeError, MemoryError) as exc:
        if not is_pin_alloc_failure(exc):
            raise
        note_fallback(where, int(t.numel()) * int(t.element_size()), exc)
        return t


def pinned(t: Any, where: str) -> Any:
    """``(a tensor with t's bytes, may the copy to a card run behind the caller?)``: the page-locked one and True, or, where the driver registers no more, ``t`` itself and False.

    ``t`` is the caller's: once he lets go of it the next pass gets the same memory. torch keeps a page-locked block until the copy has read it; nobody keeps a pageable one, and of a ``cudaMemcpyAsync`` out of
    pageable memory CUDA says only that it *may* be synchronous (Runtime API, "API synchronization behavior"). So whoever got ``t`` back waits for the copy."""
    if bool(getattr(t, "is_cuda", False)):
        return t, True
    p = pin_or_pageable(t, where)
    return p, p is not t or bool(t.is_pinned())


def to_card(t: Any, device: Any, where: str) -> Any:
    """``t`` on the card through page-locked memory, without waiting for it; through pageable memory, and waited for, where the driver registers no more."""
    p, behind = pinned(t, where)
    return p.to(device, non_blocking=behind)
