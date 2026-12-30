# SPDX-License-Identifier: Apache-2.0
"""formhp-pendfree-1104: the prefill request payload (h_wire / ids32 / w32 of a window, and of range A's early puts) is released in
STREAM ORDER by an event the put streams pass -- instead of ``Tensor.record_stream`` -- because torch < 2.13 never frees a
record_stream'd block while a memory pool routes.

Finding (230bq ``boot_..._3b28d66798_1104_163041.D.log``, FORMHP-PF-LAYERMEM, every 4th prefill pass, all 48 window entries): the
allocator's pending (active - allocated) grows LINEARLY over the 48 layers of every pass whose windows put to the 3080s and never
falls inside the pass: pending_last = pending_max = 4075-4289 MiB at 10.7-11.6k rows (0.376 MiB/row), 0 again at the next pass's
first entry. Per row and layer: 5283-5440 B on the sequential passes (= 2 x 2560 bf16 + 10 x 4 int32 + 10 x 4 fp32 = 5200 B, the
window's h_wire + ids32 + w32, Qwen3.8-Flash-Next hidden 2560 / top-k 10) and 8145-8438 B on the wavefront passes
(= 5200 x (T + a_rows) / T: range A's 6144 rows go out twice, once from its own early-put copy). The fp32 partials (10240 B/row per
peer) do not fit either figure.

Why "at the pass end": not a host lead, not a credit wait, not a drained stream -- the events are never even RECORDED in the pass.
The pass runs under ``torch._C._cuda_beginAllocateCurrentStreamToPool`` (formhp_pfpool._stream_routed, the kept pass pool), which in
torch 2.11 / 2.12 enters the pool into ``captures_underway`` (CUDACachingAllocator.cpp v2.11.0 ``beginAllocateToPool`` 2641-2652).
While that list is non-empty, ``free()`` parks every block with ``stream_uses`` in ``deferred_blocks`` without an event (v2.11.0
2004-2015) and ``malloc()`` skips ``process_events`` (v2.11.0 1407). The parked blocks come back only after ``endAllocateToPool``,
at the next malloc's ``insert_events_deferred_until_no_capture``. PyTorch separated graph captures from user pool scopes in
#181830 / #175374 (fixes #175015), first in v2.13.

The fix keeps exactly what record_stream promises (the block is not reused before every stream that reads it passed the point where
the producer let go of it) without the allocator's bookkeeping: :meth:`PendFree.hold` keeps the tensors referenced (no
``record_stream``, so their blocks carry no stream use), :meth:`Ticket.release` records one event per put stream at the point where
the producer is done (the window's last put is queued / range A's early state is closed -- the moment the old code dropped them),
:meth:`PendFree.poll` (non-blocking ``cudaEventQuery``, at every prefill window entry) drops the references whose events every stream
passed; the block then goes straight back to its pool (same stream, same pool, no event). A ticket dropped without ``release`` (an
exception) releases from its finalizer -- later than the old free, never earlier. No sync, no wait on the device, no new buffer, no
ring: nothing is allocated, the payload's lifetime only ends where the GPU work ends. Numerics untouched (bit-identical by
construction: the same tensors, the same copies, the same order).

Under a CUDA graph capture (never a prefill window; checked anyway) and with the switch off the old ``record_stream`` runs.
Switch ``FLLIPER_FORMHP_PENDFREE`` (default ON). FEATURE-EFFECT ``pendfree``: (allocator pending max + payload still held at a window
entry) per row of a full-profile sampled pass against the physics of one window's payload in flight.

Fremdprojekte: PyTorch CUDACachingAllocator ``insert_events`` / ``process_events`` (BSD-3) -- the same event-ordered free, here in
Python because the C++ one is suspended under a pool route in torch < 2.13; the repo's own ``HostStagedExchangeTransport._inflight``
/ ``_reap`` (payload keepalive + event, pruned by ``query``) is the in-house form of it.
"""

from __future__ import annotations

import logging
import os
import threading
import weakref
from collections import deque
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence

logger = logging.getLogger(__name__)

MARK = "FORMHP-PENDFREE"
MIB = float(1 << 20)


def on() -> bool:
    """``FLLIPER_FORMHP_PENDFREE`` (default ON)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_PENDFREE.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get("FLLIPER_FORMHP_PENDFREE", "") or "").strip().lower()
        return not raw or raw not in ("0", "false", "off", "no", "n")


def _cuda_event(stream: Any) -> Any:
    import torch

    ev = torch.cuda.Event()
    ev.record(stream)
    return ev


def _capturing() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


class _Entry:
    __slots__ = ("tensors", "streams", "events", "nbytes", "rows", "finalizer", "by_finalizer", "on_drop", "on_free")

    def __init__(self, tensors: List[Any], streams: List[Any], nbytes: int, rows: int, on_drop: bool = False, on_free: Optional[Callable[[], Any]] = None):
        self.on_drop = bool(on_drop)
        self.on_free = on_free
        self.tensors = tensors
        self.streams = streams
        self.events: List[Any] = []
        self.nbytes = int(nbytes)
        self.rows = int(rows)
        self.finalizer: Optional[Any] = None
        self.by_finalizer = False


class Ticket:
    """The producer's handle on one held payload: :meth:`release` when the last read of it is queued on its streams."""

    __slots__ = ("_owner", "_key", "__weakref__")

    def __init__(self, owner: "PendFree", key: int):
        self._owner = owner
        self._key = key

    def release(self, poll: str = "all") -> Optional[str]:
        """``poll``: what the release itself polls afterwards -- "all" (every queued entry: the old behaviour, O(Q) event queries), "head" (only up
        to the first entry whose events are not all passed: the queue is FIFO per stream, one query in the steady state) or "none"."""
        return self._owner._release(self._key, finalizer=False, poll=poll)


class PendFree:
    """Event-ordered release of tensors read on side streams (the prefill put streams). Thread-safe (the wavefront's range
    threads hold, the window's thread releases); an RLock because a ticket's finalizer may run inside the GC of a locked call."""

    def __init__(self, event_factory: Optional[Callable[[Any], Any]] = None, capturing: Optional[Callable[[], bool]] = None):
        self._event = event_factory or _cuda_event
        self._capturing = capturing or _capturing
        self._lock = threading.RLock()
        self._open: Dict[int, _Entry] = {}
        self._queue: Deque[_Entry] = deque()
        self._next = 0
        self.stats: Dict[str, float] = {"holds": 0, "released": 0, "finalized": 0, "freed": 0, "freed_bytes": 0, "fallback_capture": 0,
                                        "polls": 0, "head_polls": 0, "queries": 0, "held_max_bytes": 0}
        self._pass_held_max = 0
        self.payload_b_per_row = 0.0
        self._said = False

    # -- producer side -----------------------------------------------------------------------------------------------------------
    def hold(self, tensors: Sequence[Any], streams: Iterable[Any], rows: int = 0, on_drop: bool = False,
             on_free: Optional[Callable[[], Any]] = None) -> Optional[Ticket]:
        """In place of ``for st in streams: for t in tensors: t.record_stream(st)``. None = the caller runs that loop (switched off,
        a capture in progress, no stream): the allocator's record_stream as before. ``on_drop``: the ticket is released by design when its
        owner drops it (formhp-pendfree-fix-1104: pfhyb's compact partial; counted as ``dropped``, not as an exception's ``finalized``).
        ``on_free`` (formhp-landbook-1111): ``fn()`` run by the POLL that drops this payload (its last reference goes there) -- in the polling thread, AFTER the
        poll released this object's lock, never from a GC; an exception in it is swallowed. A hold that returns None never runs it (the caller frees its book itself)."""
        sts = [s for s in streams if s is not None]
        if not sts or not on():
            return None
        if self._capturing():
            self.stats["fallback_capture"] += 1
            return None
        ts = [t for t in tensors if t is not None]
        nbytes = 0
        for t in ts:
            try:
                nbytes += int(t.numel()) * int(t.element_size())
            except Exception:  # noqa: BLE001 -- a stub tensor (tests)
                pass
        e = _Entry(ts, sts, nbytes, rows, on_drop, on_free)
        with self._lock:
            self._next += 1
            key = self._next
            self._open[key] = e
            self.stats["holds"] += 1
            if rows > 0:
                self.payload_b_per_row = float(nbytes) / float(rows)
        tk = Ticket(self, key)
        fin = weakref.finalize(tk, self._release, key, True)
        fin.atexit = False
        e.finalizer = fin
        if not self._said:
            self._said = True
            logger.info("%s on: the prefill put payload (%d B/row) is released in stream order by an event of its put streams, not by "
                        "record_stream (torch < 2.13 parks record_stream frees for the whole pass while the pass pool routes: 230bq "
                        "pending 0.376 MiB/row; FLLIPER_FORMHP_PENDFREE=0 = record_stream)", MARK, int(self.payload_b_per_row))
        return tk

    def _release(self, key: int, finalizer: bool = False, poll: str = "all") -> Optional[str]:
        """Returns the poll this release ran itself ("all" / "head"), None = none (nothing to release, "none", a capture): the caller counts its own polls."""
        with self._lock:
            e = self._open.pop(key, None)
            if e is None:
                return None
            if e.finalizer is not None and not finalizer:
                e.finalizer.detach()
            e.finalizer = None
            # the release point: every read of the payload is queued on these streams (the event at the old free's place).
            # formhp-pendfree-fix-1104 v2 (review SOLL, cycle-GC corner): a finalizer can run in the GC of a thread that is recording a graph --
            # an event recorded there could land IN the capture (when the target stream is the one being captured) and a never-recorded event
            # answers query() True. Under a capture the events are DEFERRED (None) and recorded by the next poll outside it: later, never earlier.
            try:
                cap = bool(self._capturing())
            except Exception:  # noqa: BLE001 -- unknown: defer (later is always safe)
                cap = True
            if cap:
                e.events = None
                self.stats["record_deferred_capture"] = self.stats.get("record_deferred_capture", 0) + 1
            else:
                e.events = [self._event(st) for st in e.streams]
            e.by_finalizer = bool(finalizer)
            self._queue.append(e)
            self.stats[("dropped" if e.on_drop else "finalized") if finalizer else "released"] = (
                self.stats.get(("dropped" if e.on_drop else "finalized") if finalizer else "released", 0) + 1)
        # formhp-pendfree-fix-1104 (review SOLL 2): a finalizer may run in the GC of a thread that is recording a graph -- no event query there
        # (the events above are recorded on the put / side streams, which never record); the next window entry / decode window polls instead
        try:
            if self._capturing():
                self.stats["poll_skipped_capture"] = self.stats.get("poll_skipped_capture", 0) + 1
                return None
        except Exception:  # noqa: BLE001 -- unknown: do not query
            return None
        if poll == "none":
            return None
        if poll == "head":
            self.poll_head()
            return "head"
        self.poll()
        return "all"

    # -- reclaim side ----------------------------------------------------------------------------------------------------------------
    def poll(self) -> int:
        """Drop every released payload whose events all streams passed (``query``: never a wait). Returns the bytes freed now."""
        freed = 0
        with self._lock:
            self.stats["polls"] += 1
            if not self._queue:
                return 0
            keep: Deque[_Entry] = deque()
            done: List[_Entry] = []
            cap = None
            for e in self._queue:
                if e.events is None:  # formhp-pendfree-fix-1104 v2: released under a capture -- record now, outside it (or keep deferred)
                    if cap is None:
                        try:
                            cap = bool(self._capturing())
                        except Exception:  # noqa: BLE001
                            cap = True
                    if cap:
                        keep.append(e)
                        continue
                    e.events = [self._event(st) for st in e.streams]
                    self.stats["record_deferred_done"] = self.stats.get("record_deferred_done", 0) + 1
                ok = True
                for ev in e.events:
                    try:
                        self.stats["queries"] += 1
                        if not ev.query():
                            ok = False
                            break
                    except Exception:  # noqa: BLE001 -- an unreadable event: keep it (later, never earlier)
                        ok = False
                        break
                (done if ok else keep).append(e)
            self._queue = keep
            fire = [e.on_free for e in done if e.on_free is not None]
            for e in done:
                freed += e.nbytes
                e.tensors = []  # the last reference: the block goes back to its pool now (no stream use, no allocator event)
                e.events = []
            self.stats["freed"] += len(done)
            self.stats["freed_bytes"] += freed
        self._fire(fire)
        return freed

    def _fire(self, fns: List[Callable[[], Any]]) -> None:
        for fn in fns:
            try:
                fn()
            except Exception:  # noqa: BLE001 -- an instrument (a ledger post); the poll must go on
                pass

    def poll_head(self) -> int:
        """pfchunk-1109: like :meth:`poll`, but stops at the FIRST released entry whose events are not all passed (the queue is FIFO per stream: what
        stands behind a pending entry of the same stream cannot be done either). One event query in the steady state instead of one per queued entry.
        Later is always safe: an entry behind a pending one of ANOTHER stream waits for the next full poll (window entry). Never a wait."""
        freed = 0
        fire: List[Callable[[], Any]] = []
        with self._lock:
            self.stats["head_polls"] += 1
            q = self._queue
            while q:
                e = q[0]
                if e.events is None:  # released under a capture: record now, outside it (or stop: the full poll handles it later)
                    try:
                        if self._capturing():
                            break
                    except Exception:  # noqa: BLE001
                        break
                    e.events = [self._event(st) for st in e.streams]
                    self.stats["record_deferred_done"] = self.stats.get("record_deferred_done", 0) + 1
                ok = True
                for ev in e.events:
                    try:
                        self.stats["queries"] += 1
                        if not ev.query():
                            ok = False
                            break
                    except Exception:  # noqa: BLE001 -- keep it (later, never earlier)
                        ok = False
                        break
                if not ok:
                    break
                q.popleft()
                freed += e.nbytes
                if e.on_free is not None:
                    fire.append(e.on_free)
                e.tensors = []
                e.events = []
                self.stats["freed"] += 1
            self.stats["freed_bytes"] += freed
        self._fire(fire)
        return freed

    def held_bytes(self) -> int:
        """Payload bytes held beyond their producer: released but not yet passed by their streams, plus open tickets."""
        with self._lock:
            return int(sum(e.nbytes for e in self._queue) + sum(e.nbytes for e in self._open.values()))

    def queued_bytes(self) -> int:
        """Released payload not yet passed by its streams (what the allocator would have shown as pending)."""
        with self._lock:
            return int(sum(e.nbytes for e in self._queue))

    def window_entry(self, layer: int) -> int:
        """A prefill window starts: reclaim, then note what is still queued (the pass's max is the pending-equivalent of this feature)."""
        self.poll()
        q = self.queued_bytes()
        with self._lock:
            if int(layer) == 0:
                self._pass_held_max = q
            elif q > self._pass_held_max:
                self._pass_held_max = q
            if q > self.stats["held_max_bytes"]:
                self.stats["held_max_bytes"] = q
        return q

    def pass_held_max(self) -> int:
        return int(self._pass_held_max)


_PF: Optional[PendFree] = None
_PF_LOCK = threading.Lock()


def get() -> PendFree:
    global _PF
    if _PF is None:
        with _PF_LOCK:
            if _PF is None:
                _PF = PendFree()
    return _PF


def hold(tensors: Sequence[Any], streams: Iterable[Any], rows: int = 0, on_drop: bool = False, on_free: Optional[Callable[[], Any]] = None) -> Optional[Ticket]:
    """Module-level :meth:`PendFree.hold` (None = run ``record_stream`` as before). Never raises."""
    try:
        return get().hold(tensors, streams, rows, on_drop=on_drop, on_free=on_free)
    except Exception:  # noqa: BLE001 -- the old path is always correct
        logger.exception("%s hold failed (record_stream instead)", MARK)
        return None


def release(tk: Optional[Ticket], poll: str = "all") -> Optional[str]:
    """``poll`` "all" (default: as before) / "head" (pfchunk-1109: one cheap head poll) / "none". Returns the poll the release ran ("all" / "head" / None)."""
    if tk is None:
        return None
    try:
        return tk.release(poll)
    except Exception:  # noqa: BLE001 -- the ticket's finalizer releases later
        logger.exception("%s release failed (the finalizer releases)", MARK)
        return None


def window_entry(layer: int) -> None:
    """Every prefill window entry (T beyond the door), BEFORE the FORMHP-PF-LAYERMEM reading. Never raises."""
    if _PF is None:
        return
    try:
        _PF.window_entry(layer)
    except Exception:  # noqa: BLE001
        pass


def poll_if_queued() -> None:
    """Every other window (decode, a small extend): the last prefill window's payload must not wait for the next prefill to go back to its
    pool (the room's give-back / the kept pool's release need it). Free when nothing is queued; never under a capture (an event query
    there would invalidate it). Never raises."""
    pf = _PF
    if pf is None or not pf._queue:
        return
    try:
        if pf._capturing():
            return
        pf.poll()
    except Exception:  # noqa: BLE001
        pass


def note_pass_profile(rows: int, ss: Dict[str, float]) -> None:
    """formhp_pf_layermem._flush, a sampled pass: FEATURE-EFFECT pendfree from its pending profile (full profiles only: with the 3-point
    form of formhp-statsus the maxima are lower bounds). Never raises."""
    try:
        if int(rows) <= 0 or not bool(ss.get("full", 1.0)):
            return
        pf = _PF
        held = float(pf.pass_held_max()) / MIB if pf is not None else 0.0
        phys = float(pf.payload_b_per_row) / MIB if (pf is not None and pf.payload_b_per_row > 0) else None
        from flliper.srt import feature_effect_lines as _fel

        _fel.pendfree_pass(int(rows), float(ss.get("pend_max", 0.0)), float(ss.get("pend_last", 0.0)), held, phys, on(),
                           dict(pf.stats) if pf is not None else {})
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def reset_for_tests() -> None:
    global _PF
    _PF = None
