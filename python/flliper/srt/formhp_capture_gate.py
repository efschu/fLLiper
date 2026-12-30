# SPDX-License-Identifier: Apache-2.0
"""formhp-capgate-1103: a stream capture on the Form B host is never shared with a capture-unsafe CUDA call of ANOTHER thread.

Defect (NF formb230at, 5d5ab8d59, boot_..._1103_041522.D.log; the same signature in boot_..._1102_145213): the CXXLOOP tail
recording of key bs1/narrow ended ``cudaErrorStreamCaptureInvalidated``; RECORD-READS saw the capture still ACTIVE after aten op #135
(``copy_``, the draft sampler's staged greedy mask) and INVALIDATED after op #136 (``slice``, the first view of ``fill_from``) -- between the two
the recording thread runs only host Python (ModelRunner.forward entry, load_batch preamble), and the runtime's pending error on that thread was
0. The recordings capture in ``thread_local`` mode (formhp_round_record.Recorder._begin_seg), and that mode does NOT protect a capture from
every foreign call: measured on this rig's 3080 (htsglang 4b81d4f148, D-EM-GRAPH-1024, /srv/flliper/emg_smoke*.py) a FOREIGN thread's
``torch.cuda.synchronize()`` invalidates a capture in every capture mode (global / thread_local / relaxed) and raises in that foreign thread
(where the serving threads swallow it); a foreign ``cudaHostRegister`` broke one capture too. The NF host runs a dozen such threads beside the
scheduler thread (swap stage / lanes, KV-elastic fill, reserve pin, room copy, S108 copier, ...), and a recording is milliseconds long, so a hit
is rare and depends on timing -- 2 of the ~11 bs1/narrow recordings, never reproducible from the key alone.

What. The reader-writer gate of htsglang ``em_graph.CaptureGate`` (4b81d4f148, the same author's code on the 27B line; no code from outside the
fork), ported to the NF line: the capture is the WRITER (exclusive; writer preference -- reader preference starved the capture on the 3080);
the capture-unsafe entry points every Python caller reaches by attribute lookup (``torch.cuda.synchronize``, ``torch.cuda.empty_cache``, the
cudart binding's ``cudaHostRegister`` / ``cudaHostUnregister``) are wrapped once per process and take the SHARED side: outside a capture that is
one uncontended lock, inside one the foreign call waits until the capture ended. Two changes against the 27B original, both for liveness on
the host: a reader waits at most ``FLLIPER_FORMHP_CAPTURE_GATE_READER_S`` (2 s, then it proceeds as before and is counted ``overrun``), and a
writer that cannot drain the readers in flight within ``FLLIPER_FORMHP_CAPTURE_GATE_WRITER_S`` (2 s) gets :class:`GateBusy` before it began
anything (the recording is deferred, its key stays warm). The writer is reentrant on its own thread; the writer thread's own calls pass.

Instrument: every foreign call that had to wait is remembered with its thread name and the caller's file:line (the first ``MAX_NAMED`` per hold)
-- the line after a recording then NAMES the thread that would have hit the capture (FORMHP-CXXLOOP CAPTURE-GATE).

``torch.cuda.empty_cache`` is wrapped beyond the 3080 measurement on reasoning: CUDACachingAllocator.release_cached_blocks frees the blocks of
every FREEABLE private pool (a retired recording pool, a dropped self-test graph) with cudaFree whether or not a capture is underway, and
cudaFree synchronizes the device like the measured case.

formhp-capgate-ab-1103 (review of 75e7dde44): (A) the CXXLOOP recorder waits its OWN short writer bound
(``FLLIPER_FORMHP_CXXLOOP_GATE_WRITER_S``, 0.1 s; formhp_round_record.recorder_writer_s) -- the wait runs inline on the decode thread and, by the
writer preference, stalls new foreign calls; a deferral costs one warm round. (B) a hold can carry its own reader bound
(``acquire_writer(reader_wait_s=...)``): the TRACED recording (InvalidTrace, only on the one retry after an INVALIDATED capture) raises it so no
waiting foreign call overruns into the capture under diagnosis; every hold's writer wait and duration are kept (``last_wait_ms`` /
``last_hold_ms``) for the CAPTURE-GATE / FAIL line.

``FLLIPER_FORMHP_CAPTURE_GATE`` (default on; 0/false/no/off = the writer takes nothing and no entry point is wrapped).

Fremdprojekte: htsglang em_graph.CaptureGate / install_foreign_guard (fork-internal, same licence as this tree) -- taken over with the two
liveness bounds above; PyTorch has no cross-thread capture exclusion (torch.cuda.graph only offers the capture modes, which this defect shows
are not enough); the in-tree barlink_abort_gate.pause_polling exclusion covers only the BAR1 watchdog's reads, not the serving threads.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

ENV = "FLLIPER_FORMHP_CAPTURE_GATE"
READER_ENV = "FLLIPER_FORMHP_CAPTURE_GATE_READER_S"
WRITER_ENV = "FLLIPER_FORMHP_CAPTURE_GATE_WRITER_S"
MAX_NAMED = 8


def gate_on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _env_s(name: str, default: float) -> float:
    try:
        return max(0.0, float(os.environ.get(name, "") or default))
    except ValueError:
        return float(default)


class GateBusy(RuntimeError):
    """The writer could not drain the foreign calls in flight in time (nothing was begun)."""


def _caller_site() -> str:
    """'file:line func' of the first frame outside this module / contextlib / functools (the code that called the wrapped CUDA entry point)."""
    try:
        f = sys._getframe(1)
        while f is not None and (f.f_code.co_filename.endswith(("contextlib.py", "functools.py")) or f.f_code.co_filename == __file__):
            f = f.f_back
        if f is None:
            return "?"
        return f"{f.f_code.co_filename.rsplit('/', 2)[-1]}:{f.f_lineno} {f.f_code.co_name}"
    except Exception:  # noqa: BLE001 -- an instrument
        return "?"


class CaptureGate:
    """Reader-writer gate between a stream capture (writer) and capture-unsafe CUDA calls of other threads (readers)."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._readers = 0
        self._writer: Optional[int] = None
        self._depth = 0
        self._writers_waiting = 0
        self.counters: Dict[str, Any] = {"holds": 0, "waited_captures": 0, "waited_readers": 0, "overrun": 0, "busy": 0,
                                         # formhp-capgate-cover-1103: what the gate costs the host -- every foreign call through it, the ms the foreign
                                         # callers waited (total / worst), the ms the recorder waited for the readers to drain (total)
                                         "calls": 0, "wait_ms_total": 0.0, "wait_ms_max": 0.0, "writer_wait_ms_total": 0.0}
        self._named: List[List[Any]] = []  # [what, thread, caller, t0, t_end or None] of the current / last hold
        #: §14c (230da: "1 foreign CUDA call(s) still in flight" -- unnamed): the foreign calls running RIGHT NOW (token -> what,
        #: thread, caller, t0), named in GateBusy
        self._inflight: Dict[int, Tuple[str, str, str, float]] = {}
        self._inflight_seq = 0
        #: formhp-capgate-ab-1103 (B): the reader bound of the CURRENT hold (None = the env bound); a traced recording raises it so a waiting
        #: foreign call does not overrun into the very capture the trace diagnoses
        self._hold_reader_s: Optional[float] = None
        #: (writer wait ms, hold ms) of the last completed hold -- the recording's duration for its CAPTURE-GATE / FAIL line
        self.last_wait_ms = 0.0
        self.last_hold_ms = 0.0
        self._t_hold = 0.0
        #: §52: the reader depth of each thread -- a reader nested in its own thread's reader passes through (a gated batch whose body reaches
        #: another gated entry point must never wait for a writer that waits for this very thread's outer reader)
        self._tl = threading.local()

    # -- readers: a foreign thread's capture-unsafe call ----------------------------------------------------------------
    @contextmanager
    def foreign(self, what: str = "?", max_wait_s: Optional[float] = None):
        me = threading.get_ident()
        depth = getattr(self._tl, "depth", 0)
        if depth > 0:  # §52: nested in this thread's own reader -- already counted, already holding the shared side
            self._tl.depth = depth + 1
            try:
                yield
            finally:
                self._tl.depth = depth
            return
        with self._cv:
            self.counters["calls"] += 1
            if self._writer == me:  # the capturing thread itself: its own calls are its own business (never a deadlock on ourselves)
                pass_through = True
            else:
                pass_through = False
                if self._writer is not None or self._writers_waiting:
                    self.counters["waited_readers"] += 1
                    t0 = time.monotonic()
                    rec = [what, threading.current_thread().name, _caller_site(), t0, None]
                    if len(self._named) < MAX_NAMED:
                        self._named.append(rec)  # named when it STARTS waiting: the hold's line is written before the waiter wakes
                    if max_wait_s is not None:
                        limit = float(max_wait_s)
                    elif self._hold_reader_s is not None:
                        limit = float(self._hold_reader_s)
                    else:
                        limit = _env_s(READER_ENV, 2.0)
                    deadline = t0 + limit
                    while self._writer is not None or self._writers_waiting:
                        left = deadline - time.monotonic()
                        if left <= 0:
                            self.counters["overrun"] += 1  # liveness first: the call proceeds as it did before the gate (named)
                            rec[0] = f"{what} (OVERRUN: ran beside the capture)"
                            break
                        self._cv.wait(left)
                    rec[4] = time.monotonic()
                    w_ms = (rec[4] - t0) * 1e3
                    self.counters["wait_ms_total"] += w_ms
                    self.counters["wait_ms_max"] = max(self.counters["wait_ms_max"], w_ms)
                self._readers += 1
                self._inflight_seq += 1
                tok = self._inflight_seq
                self._inflight[tok] = (what, threading.current_thread().name, "", time.monotonic())  # no stack walk on the hot path
        if pass_through:
            yield
            return
        self._tl.depth = 1
        try:
            yield
        finally:
            self._tl.depth = 0
            with self._cv:
                self._readers -= 1
                self._inflight.pop(tok, None)
                self._cv.notify_all()

    def inflight_text(self) -> str:
        """The foreign calls in flight right now: ``what@thread site for N ms`` (caller holds no lock)."""
        now = time.monotonic()
        with self._cv:
            items = list(self._inflight.values())
        return "; ".join(f"{w}@{t} for {(now - t0) * 1e3:.0f} ms" for w, t, site, t0 in items[:4]) or "-"

    # -- the writer: one capture ------------------------------------------------------------------------------------------
    def acquire_writer(self, timeout_s: Optional[float] = None, reader_wait_s: Optional[float] = None) -> bool:
        """Take the gate for a capture (reentrant on the same thread). Raises :class:`GateBusy` when the readers in flight did not drain.
        ``reader_wait_s``: the bound a foreign call waits during THIS hold (None = ``FLLIPER_FORMHP_CAPTURE_GATE_READER_S``)."""
        me = threading.get_ident()
        limit = _env_s(WRITER_ENV, 2.0) if timeout_s is None else float(timeout_s)
        t_ask = time.monotonic()
        with self._cv:
            if self._writer == me:
                self._depth += 1
                return True
            if self._writer is not None or self._readers > 0:
                self.counters["waited_captures"] += 1
            deadline = time.monotonic() + limit
            self._writers_waiting += 1
            if reader_wait_s is not None:
                self._hold_reader_s = float(reader_wait_s)  # readers that start waiting behind this writer already take its bound
            try:
                while self._writer is not None or self._readers > 0:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        self.counters["busy"] += 1
                        if self._writer is None:
                            self._hold_reader_s = None
                        now = time.monotonic()
                        busy = "; ".join(f"{w}@{t} for {(now - t0) * 1e3:.0f} ms" for w, t, site, t0 in list(self._inflight.values())[:4])
                        raise GateBusy(f"capture gate: {self._readers} foreign CUDA call(s) still in flight after {limit:.1f} s"
                                       + (f" [{busy}]" if busy else "")
                                       + (" (another capture holds the gate)" if self._writer is not None else ""))
                    self._cv.wait(left)
            finally:
                self._writers_waiting -= 1
                self._cv.notify_all()
            self._writer = me
            self._depth = 1
            self._named = []
            self._hold_reader_s = None if reader_wait_s is None else float(reader_wait_s)
            self._t_hold = time.monotonic()
            self.last_wait_ms = (self._t_hold - t_ask) * 1e3
            self.counters["writer_wait_ms_total"] += self.last_wait_ms
            self.counters["holds"] += 1
            return True

    def release_writer(self) -> None:
        me = threading.get_ident()
        with self._cv:
            if self._writer != me:
                return
            self._depth -= 1
            if self._depth <= 0:
                self._writer = None
                self._depth = 0
                self._hold_reader_s = None
                self.last_hold_ms = (time.monotonic() - self._t_hold) * 1e3
                self._cv.notify_all()

    @contextmanager
    def capture(self, timeout_s: Optional[float] = None):
        self.acquire_writer(timeout_s)
        try:
            yield
        finally:
            self.release_writer()

    def held_by_me(self) -> bool:
        return self._writer == threading.get_ident()

    def capture_active(self) -> bool:
        """A capture holds the gate right now (any thread; lock-free read) -- formhp-plewarm-capture-1107: after a foreign call waited out its bound it asks
        whether the capture it waited for is STILL running."""
        return self._writer is not None

    def named(self) -> List[Tuple[str, str, str, float]]:
        """The foreign calls that waited during the current / last hold: (entry point, thread name, caller file:line, waited ms so far)."""
        now = time.monotonic()
        with self._cv:
            return [(r[0], r[1], r[2], ((r[4] if r[4] is not None else now) - r[3]) * 1e3) for r in self._named]

    def describe_named(self) -> str:
        n = self.named()
        return "; ".join(f"{w}@{t} {c} waited {ms:.1f} ms" for w, t, c, ms in n) or "-"


CAPTURE_GATE = CaptureGate()

_GUARD: Dict[str, Any] = {"installed": False, "wrapped": (), "orig": []}


def foreign_cuda_gate(what: str = "?"):
    """For a capture-unsafe call the guard cannot wrap (own ctypes libcudart / libcuda, CUDA RNG on a side thread):
    ``with formhp_capture_gate.foreign_cuda_gate("name"): ...`` waits out a capture of another thread."""
    return CAPTURE_GATE.foreign(what)


def install_foreign_guard() -> Tuple[str, ...]:
    """Wrap, ONCE per process, the capture-unsafe entry points every Python caller reaches by attribute lookup (``torch.cuda.synchronize``,
    ``torch.cuda.empty_cache``, the cudart binding's ``cudaHostRegister`` / ``cudaHostUnregister``). Never raises; returns what it wrapped.

    Those that wait until the card is empty go through ``formhp_blocking_sync.before_empty_card`` first: a kernel there may be waiting for a word of this process."""
    if _GUARD["installed"] or not gate_on():
        return tuple(_GUARD["wrapped"])
    _GUARD["installed"] = True
    import functools

    from flliper.srt.formhp_blocking_sync import before_empty_card

    wrapped: List[str] = []

    def _wrap(owner: Any, name: str, label: str, empties: Optional[bool] = None) -> None:
        """``empties``: it waits for an empty card; True = and holds back what other threads send the card meanwhile."""
        fn = getattr(owner, name, None)
        if fn is None or getattr(fn, "_formhp_capgate", False):
            return

        @functools.wraps(fn)
        def _guarded(*a, **k):
            if empties is not None:
                before_empty_card(empties)
            with CAPTURE_GATE.foreign(label):
                return fn(*a, **k)

        _guarded._formhp_capgate = True
        try:
            setattr(owner, name, _guarded)
            _GUARD["orig"].append((owner, name, fn, _guarded))
            wrapped.append(label)
        except Exception:  # noqa: BLE001 -- a read-only binding stays unguarded (absent from the returned names)
            pass

    try:
        import torch

        _wrap(torch.cuda, "synchronize", "torch.cuda.synchronize", empties=False)
        _wrap(torch.cuda, "empty_cache", "torch.cuda.empty_cache", empties=True)
        # formhp-capgate-1110 (7xb4 aeb82714d6: the map thread's FORMHP-DRVROOM check read ``torch.cuda.mem_get_info`` (cudaMemGetInfo) while the scheduler thread
        # captured a selacc segment graph -> "operation not permitted when stream is capturing", the capture invalidated, the graph pool retired): a foreign cudaMemGetInfo waits out
        # a capture like the other capture-unsafe calls
        _wrap(torch.cuda, "mem_get_info", "torch.cuda.mem_get_info")
        # formhp-capgate-cover-1103 (230ba): a pinned allocation is a cudaHostAlloc on a cache miss of torch's host allocator -- capture-unsafe like
        # cudaHostRegister, and ``.pin_memory()`` sits in the hot paths of the foreign threads (L2 arena pool, cache controller, PLE state, PFHYB, KV
        # stream). One lock per call (~1 us against a 10-50 us op); ``torch.empty(..., pin_memory=True)`` goes through :func:`pinned_empty` at its call sites.
        _wrap(torch.Tensor, "pin_memory", "Tensor.pin_memory")
        try:
            rt = torch.cuda.cudart()
            _wrap(rt, "cudaHostRegister", "cudaHostRegister")
            _wrap(rt, "cudaHostUnregister", "cudaHostUnregister", empties=True)
        except Exception:  # noqa: BLE001 -- no CUDA runtime binding (CPU desk): nothing to wrap there
            pass
    except Exception:  # noqa: BLE001
        pass
    _GUARD["wrapped"] = tuple(wrapped)
    return tuple(wrapped)


def uninstall_foreign_guard() -> None:
    """Put the wrapped entry points back (tests; a process never needs it)."""
    for owner, name, fn, guarded in reversed(_GUARD["orig"]):
        try:
            if getattr(owner, name, None) is guarded:     # only what is still OUR wrapper (a monkeypatch that already put something else back stays)
                setattr(owner, name, fn)
        except Exception:  # noqa: BLE001
            pass
    _GUARD["orig"] = []
    _GUARD["installed"] = False
    _GUARD["wrapped"] = ()


def pinned_empty(size: Any, dtype: Any, what: str = "pinned_empty"):
    """``torch.empty(size, dtype=dtype, pin_memory=True)`` under the capture gate (formhp-capgate-cover-1103): a cudaHostAlloc on a cache miss must not run
    beside another thread's recording. The capturing thread itself passes through."""
    import torch

    from flliper.srt.formhp_pin_fallback import alloc_pinned_or_pageable  # (279) pageable when the pinned pool is exhausted

    with CAPTURE_GATE.foreign(what):
        return alloc_pinned_or_pageable(torch.empty, (size,), {"dtype": dtype}, what)


def gated_pin(ctor: Any, *args: Any, what: str = "gated_pin", **kwargs: Any):
    """``ctor(*args, pin_memory=True, **kwargs)`` (``torch.empty`` / ``zeros`` / ``empty_like`` / ``tensor`` ...) under the capture gate (formhp-capgate-cover-1103,
    review: 5 of ~100 ``pin_memory=True`` sites were gated, the rest could run a cudaHostAlloc on a cache miss beside another thread's recording). The
    allocation is the capture-unsafe call; one uncontended lock outside a capture (~1 us), a bounded named wait inside one, a pass-through on the capturing
    thread. Used at the runtime sites (ones that can run after boot on a thread that is not the recording one); boot-only sites are listed in the commit."""
    from flliper.srt.formhp_pin_fallback import alloc_pinned_or_pageable  # (279) pageable when the pinned pool is exhausted

    with CAPTURE_GATE.foreign(what):
        return alloc_pinned_or_pageable(ctor, args, kwargs, what)


def gated_pin_if(flag: Any, ctor: Any, *args: Any, what: str = "gated_pin_if", **kwargs: Any):
    """``ctor(*args, pin_memory=flag, **kwargs)`` where the flag is a runtime value: only a truthy flag is a pinned (cudaHostAlloc) allocation, only that
    runs under the gate; a falsy flag is the plain call, no lock."""
    if not flag:
        return ctor(*args, pin_memory=flag, **kwargs)
    from flliper.srt.formhp_pin_fallback import alloc_pinned_or_pageable  # (279) pageable when the pinned pool is exhausted

    with CAPTURE_GATE.foreign(what):
        return alloc_pinned_or_pageable(ctor, args, kwargs, what)


#: frames of these files at the top of a stack = the thread is parked (a lock / queue / selector wait), not working
_IDLE_FILES = ("threading.py", "queue.py", "selectors.py", "socket.py", "ssl.py", "subprocess.py", "_base.py", "thread.py", "synchronize.py")


def thread_heads(skip_ident: Optional[int] = None, limit: int = 12, frames: int = 2) -> str:
    """Where the OTHER threads of this process are right now: ``name@file:line func <- caller`` of the ``limit`` threads whose top frame is not a plain wait
    (formhp-capgate-cover-1103: a recording that went INVALIDATED must name the suspects at once -- the invalidating call itself is over by the time the
    capture ends, a thread still inside torch / ctypes / its CUDA wrapper is the one to look at). Never raises."""
    try:
        me = threading.get_ident()
        names = {t.ident: t.name for t in threading.enumerate()}
        busy, parked = [], 0
        for ident, fr in sys._current_frames().items():
            if ident == me or ident == skip_ident:
                continue
            top = fr.f_code.co_filename
            if top.endswith(_IDLE_FILES) and fr.f_code.co_name in ("wait", "_wait", "get", "select", "acquire", "_worker", "recv", "accept", "sleep"):
                parked += 1
                continue
            parts, f = [], fr
            for _ in range(max(1, frames)):
                if f is None:
                    break
                parts.append(f"{f.f_code.co_filename.rsplit('/', 2)[-1]}:{f.f_lineno} {f.f_code.co_name}")
                f = f.f_back
            busy.append(f"{names.get(ident, '?')}@" + " <- ".join(parts))
        head = "; ".join(busy[:limit]) or "-"
        return f"{head} (+{max(0, len(busy) - limit)} more working, {parked} parked)"
    except Exception as exc:  # noqa: BLE001 -- an instrument
        return f"unavailable ({type(exc).__name__})"
    finally:
        fr = f = None  # noqa: F841 -- ds41-1227: the last frame looked at may be this function's own; in its own locals it is a cycle and keeps the whole calling stack until the next collection


def diag_text(skip_ident: Optional[int] = None) -> str:
    """The INVALID-line addition (formhp-capgate-cover-1103): the foreign calls the gate held off, the gate's cost counters, the threads working right now."""
    c = CAPTURE_GATE.counters
    return (f"[gate: held off {CAPTURE_GATE.describe_named()}; calls={c['calls']} waited_readers={c['waited_readers']} wait_ms_total={c['wait_ms_total']:.1f} "
            f"wait_ms_max={c['wait_ms_max']:.1f} writer_wait_ms_total={c['writer_wait_ms_total']:.1f} overrun={c['overrun']} busy={c['busy']}] "
            f"[threads working now: {thread_heads(skip_ident)}]")


def reset_for_tests() -> None:
    global CAPTURE_GATE
    uninstall_foreign_guard()
    CAPTURE_GATE = CaptureGate()
