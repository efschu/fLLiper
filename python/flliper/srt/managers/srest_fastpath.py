"""formhp-srest-1028: the scheduler's between-forwards round (s_rest, FORMHP-DSTEP) made cheaper -- Stufe 1, pure Python.

s_rest is the body of ``event_loop_overlap`` between two forwards (measured: ~3.3 ms/round short, 6.7 ms under load, 12-13 ms
under GIL contention). Two of its per-round costs live here:

* **copy_done ring** (``FLLIPER_SREST_COPY_DONE_RING``): ``run_batch``'s overlap branch built a NEW ``torch.cuda.Event`` for every
  round's ``batch_result.copy_done``. Each one costs a ``cudaEventCreateWithFlags`` at its first ``record`` and a
  ``cudaEventDestroy`` in its ``tp_dealloc`` -- and that dealloc RELEASES THE GIL (``torch/csrc/cuda/Event.cpp``
  ``THCPEvent_dealloc``: ``pybind11::gil_scoped_release``), so under GIL contention every round paid one extra hand-over of the
  GIL at the point the previous result was dropped. The ring hands out a small set of events instead and re-records them.

  LIFETIME RULE (the overlap semantics stay exact): an event is re-recorded only after its last waiter is through. The waiter of
  ``copy_done`` is ``synchronize()`` (``process_batch_result_*``, PD prefill, dLLM). The ring's event class marks itself free in
  ``synchronize`` AFTER the device wait returned; ``acquire`` re-uses a slot only when its event is marked free, otherwise it puts
  a FRESH event into the slot (the old one stays with whoever still holds it -- exactly the old behaviour for that round, counted
  in ``fresh_unconsumed``). A result that is never synchronized (dropped pair, boot 54) therefore never gets its event
  re-recorded under it. The only residual case is a SECOND ``synchronize`` on an already re-recorded event: it then waits for a
  LATER record on the same stream (copy_stream, the ring is used only there) -- an over-wait, never an under-wait.

* ``probe_997d_on``: the #997d OUTPUT-FILL probe in the per-request loop of ``process_batch_result_decode`` (a PP-divergence
  instrument, #631 family) runs only where its question exists -- pipeline parallelism (``pp_size > 1``) -- unless
  ``FLLIPER_SREST_997D_PP_ONLY=0`` restores the old always-on probe.

Every switch is read ONCE per process (the first use); 0 = the exact old path.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional

from flliper.srt.environ import envs

logger = logging.getLogger("flliper.srt.managers.scheduler")

MARK = "SREST-FASTPATH"

# Depth of the copy_done ring. The overlap loop holds at most two results (the one just launched + the one popped this
# iteration); 4 leaves headroom for a pop that slips one iteration. A deeper holder never under-waits (see the module doc):
# its slot just gets a fresh event.
COPY_DONE_RING_DEPTH = 4

_RING_CLASSES: Dict[type, type] = {}


def ring_event_class(base: type) -> type:
    """A subclass of the device's Event class whose ``synchronize`` marks the event free for re-use AFTER the device wait
    returned. ``record`` / ``query`` / ``wait`` are the base class's, unchanged."""
    cls = _RING_CLASSES.get(base)
    if cls is not None:
        return cls

    def synchronize(self):  # noqa: ANN001
        out = base.synchronize(self)
        self._srest_free = True
        return out

    cls = type(f"SrestRing{base.__name__}", (base,), {"synchronize": synchronize, "_srest_free": False})
    _RING_CLASSES[base] = cls
    return cls


class CopyDoneRing:
    """A fixed set of ``copy_done`` events handed out round-robin; a slot is re-used only when its event's last waiter is
    through (``_srest_free``), else the slot gets a fresh event. ``acquire`` is one list index + one attribute test."""

    __slots__ = ("_cls", "_slots", "_pos", "depth", "reused", "created", "fresh_unconsumed")

    def __init__(self, event_cls: type, depth: int = COPY_DONE_RING_DEPTH):
        self._cls = ring_event_class(event_cls)
        self.depth = int(depth)
        self._slots = [None] * self.depth
        self._pos = 0
        self.reused = 0  # events re-recorded instead of built
        self.created = 0  # events built (first fill of a slot + replacements)
        self.fresh_unconsumed = 0  # a slot whose event was still held unsynchronized -> replaced (the old behaviour)

    def acquire(self):
        i = self._pos
        self._pos = i + 1 if i + 1 < self.depth else 0
        ev = self._slots[i]
        if ev is not None and ev._srest_free:
            ev._srest_free = False
            n = self.reused = self.reused + 1
            if n == 1024:  # once per boot: the ring is live (the boot's proof that rounds re-use their events)
                logger.info("%s copy_done ring live: %s", MARK, self.census())
            return ev
        if ev is not None:
            n = self.fresh_unconsumed = self.fresh_unconsumed + 1
            if (n & (n - 1)) == 0:  # 1, 2, 4, ...: a result held unsynchronized past the ring depth (named, not hidden)
                logger.info("%s copy_done slot still held unsynchronized -> fresh event (%s)", MARK, self.census())
        ev = self._cls()
        self._slots[i] = ev
        self.created += 1
        return ev

    def census(self) -> str:
        return (f"depth={self.depth} reused={self.reused} created={self.created} "
                f"fresh_unconsumed={self.fresh_unconsumed}")


_UNRESOLVED = object()


def copy_done_ring(sched: Any) -> Optional[CopyDoneRing]:
    """The scheduler's ring, built at the first overlap round; None = switched off / not a CUDA device module (the old
    ``device_module.Event()`` per round)."""
    ring = sched.__dict__.get("_srest_cd_ring", _UNRESOLVED)
    if ring is not _UNRESOLVED:
        return ring
    ring = None
    try:
        if envs.FLLIPER_SREST_COPY_DONE_RING.get():
            import torch

            dm = getattr(sched, "device_module", None)
            if dm is torch.cuda:
                ring = CopyDoneRing(dm.Event)
                logger.info("%s copy_done ring on (depth %d; FLLIPER_SREST_COPY_DONE_RING=0 = a new event per round)",
                            MARK, ring.depth)
    except Exception as exc:  # noqa: BLE001 -- no ring: the old path, named once
        logger.warning("%s copy_done ring not built (%s: %s) -- a new event per round as before", MARK, type(exc).__name__, exc)
        ring = None
    sched._srest_cd_ring = ring
    return ring


_PROBE_997D: list = []


def probe_997d_on(server_args: Any) -> bool:
    """Whether the #997d decode-append probe runs (resolved once per process): always with
    ``FLLIPER_SREST_997D_PP_ONLY=0``, else only under pipeline parallelism."""
    if _PROBE_997D:
        return _PROBE_997D[0]
    if server_args is None:
        return True  # no args to read (a stand-in holder): the old always-on probe, not cached
    on = True
    try:
        if envs.FLLIPER_SREST_997D_PP_ONLY.get():
            on = int(getattr(server_args, "pp_size", 1) or 1) > 1
    except Exception:  # noqa: BLE001 -- unreadable: the probe runs (old behaviour)
        on = True
    _PROBE_997D.append(on)
    return on


def _reset_for_tests() -> None:
    _PROBE_997D.clear()
