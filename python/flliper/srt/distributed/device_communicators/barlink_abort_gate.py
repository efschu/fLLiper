# SPDX-License-Identifier: Apache-2.0
"""Where a tripped BAR1 spin kernel becomes a raised exception (task).

THE DEFECT
----------
``barlink_bar1_ext`` kernels break out of their flag-equality wait when
``clock64() - t0 > A.capCycles``, write ``*A.ctlStatus = 1u`` and RETURN --
leaving the output buffer partially written. The word they write is read by
``BarlinkBar1Transport.status()``, and until this module existed nothing on a
production path ever called it: ``raise_if_aborted`` was reachable only from
three bring-up proofs. The window measured what that costs. A run that
tripped the cap on essentially every collective for 22 minutes produced an
``abort_*.txt`` with ZERO matching lines
(``$FLLIPER_RIG_ROOT/gpu-battery-results/2026-08-02_431_repro/abort_fp8_bar1_decode.txt``):
nothing in the process could distinguish "no kernel tripped" from "every
kernel tripped", and the stream kept running over the partial buffers.

WHY A SEPARATE MODULE
---------------------
The check has to fire at two places that must not import each other:

* the barlink dispatch sites, which already hold the transport, and
* the CUDA-graph replay boundary in ``model_executor``, which holds nothing
  and must not grow an import of ``barlink_bar1`` (ctypes, mmap, dma-buf) in
  a process that never asked for barlink.

So the registry lives here, in a module whose entire import cost is
``threading`` + ``weakref``, and the graph backends import only this.

CAPTURE SAFETY
--------------
Reading ``ctlStatus`` is a device read and therefore synchronizes; inside a
stream capture it is not merely expensive but illegal. Every check in this
family is therefore skipped while ``graph_capture_running()`` is true, and
the transport records that the launch was CAPTURED instead. The kernels those
captures contain execute on replay, and the replay boundary -- host code, no
capture in progress -- is where they get checked.

DEFAULT PATH
------------
With no BAR1 transport in the process the registry is empty and
``check_aborts`` returns after one truth test on a list. Nothing else in this
module runs.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from typing import Any, List, Optional

from flliper.srt.distributed.device_communicators import lockstep_sentinel

logger = logging.getLogger(__name__)

#: Environment kill switch for the whole family. "0" restores the pre
#: behaviour exactly: a tripped kernel stays silent and the stream continues
#: over the partially written buffer. It exists because a check that cannot
#: be switched off is a check nobody can bisect around, not because running
#: without it is a reasonable operating point.
ENV_ENABLE = "FLLIPER_BARLINK_BAR1_ABORT_CHECK"

#: How many BAR1 collectives may run on the host path between two device
#: reads of the status word. 1 = check after every collective, which is the
#: default: the word is 4 bytes, but reading it synchronizes the current
#: stream, so an operator who measures a regression on an eager path has a
#: knob instead of an all-or-nothing switch. Values <= 0 read as 1.
#:
#: REACH. Until this knob could not throttle the CUDA-graph
#: replay boundary at all: at a boundary nothing was launched on the host
#: path, so ``_unchecked_launches == 0`` and the gate at
#: ``barlink_bar1.check_aborted`` was entered through ``_captured_launches``,
#: below the interval test. It now counts boundary entries in their own
#: counter and applies the same interval, so K > 1 throttles BOTH seams.
#: K = 1 (the default) is unchanged in behaviour: every boundary still
#: checks.
ENV_EVERY = "FLLIPER_BARLINK_BAR1_ABORT_CHECK_EVERY"

#: Whether the status word is read ASYNCHRONOUSLY. ``1`` (default)
#: stages the word into pinned host memory with a non-blocking D2H on the
#: current stream and reads the PREVIOUS staged value, so a check costs one
#: copy dispatch and one ``cudaEventQuery`` instead of a stream
#: synchronization. ``0`` restores the pre-#517 blocking ``.item()`` at every
#: check exactly -- which is the bisect switch for the measurement, and
#: the strictest possible reporting latency (zero checks).
#:
#: The guard does not get weaker: ``ctlStatus`` is STICKY (written ``1u`` by a
#: tripped kernel, never cleared -- ``barlink_bar1.py:2172`` is the only
#: writer on the host side and it runs once at bring-up), so a value that
#: arrives one check late is the same value. What changes is WHEN the raise
#: happens, and that is bounded by ``ENV_MAX_LAG``.
ENV_DEFER = "FLLIPER_BARLINK_BAR1_ABORT_DEFER"

#: How many consecutive checks a staged read may stay unresolved before ONE
#: blocking wait is forced. This is the bound that keeps the deferred
#: read a guard rather than a hope: an overlap-scheduled host can run
#: arbitrarily far ahead of the device, and without a bound the staged value
#: could remain in flight for as long as the host keeps queueing work.
#: Values <= 0 read as 1. ``1`` means "resolve at the very next check or
#: block", which is still cheaper than the previous behaviour (block at EVERY
#: check).
#:
#: Default 4: one NEXTN decode round on the measured recipe passes eight
#: checks (three CUDA-graph replay boundaries plus five host-path speculative
#: rank syncs -- see docs/dev/note 517), so 4 bounds the
#: report to well inside the round that produced the abort, while being loose
#: enough that the copy resolves on its own in the steady state. It BINDS
#: whenever the host is more than four checks ahead of the device; the
#: falsifier for that is a never-ready event in
#: ``test_barlink_bar1_abort_deferred_517.py``.
#:
#: SUPERSEDED IN THE STEADY STATE (phase 2), and the reason is the
#: measurement this bound produced. A check-COUNT bound presumes that "the
#: host is far ahead of the device" is a fault precursor. Under the overlap
#: scheduler at bs=1 it is the DESIGN: the host is always more than four
#: checks ahead, so this bound bound EVERY round, and the forced
#: ``event.synchronize()`` became the round's dominant host cost (11/14 py-spy
#: samples, task). The bound now lives in TIME (``ENV_POLL_MS``) and on
#: the watchdog thread. This knob still governs the legacy hot-path deferred
#: read, which is what a transport falls back to when the watchdog is not
#: running -- see ``should_poll_status``.
ENV_MAX_LAG = "FLLIPER_BARLINK_BAR1_ABORT_MAX_LAG"

#: How often the WATCHDOG thread reads the status word, in milliseconds
#: (phase 2). This is the bound that replaced ``ENV_MAX_LAG`` in the
#: steady state, and the unit change is the whole point: a check-COUNT bound
#: asks "how many collectives may run unverified", which at bs=1 is the wrong
#: question, because the overlap scheduler runs the host ahead of the device
#: BY DESIGN. Being N checks ahead is the healthy state there, so a
#: check-count bound fires on every round and turns the guard into a
#: per-round stream synchronization -- measured at bs=1 as 11 of 14 py-spy
#: samples inside ``check_aborted`` and ~7 ms of a 46.5 ms round.
#:
#: A TIME bound asks the question the guard actually promises to answer: how
#: long may a tripped kernel stay unreported. That is independent of how far
#: ahead the host is, so the steady state costs the hot path nothing at all.
#: Default 10 ms: two orders of magnitude below the round time, so a report
#: still lands inside the round that produced it, and far above the cost of
#: the poll itself (one 4-byte D2H on a private stream).
ENV_POLL_MS = "FLLIPER_BARLINK_BAR1_ABORT_POLL_MS"

#: Milliseconds the hot-path staged read may block on its OWN event before it
#: gives up for this check. The legacy deferred read issues its D2H on
#: the compute stream, so the event is ordered behind the collective that just
#: ran; ``event.synchronize()`` on it is bounded by that collective, and when
#: the collective is the fault it is not bounded at all. Three ranks were
#: captured inside that exact call for over ten minutes, emitting nothing.
#: Default 2000 ms -- far above any healthy step (~46 ms) and far below the
#: supervisor's patience. ``0`` restores the previous unbounded wait.
ENV_SYNC_DEADLINE_MS = "FLLIPER_BARLINK_BAR1_ABORT_SYNC_DEADLINE_MS"

#: Consecutive ``ENV_SYNC_DEADLINE_MS`` expiries before the rank raises a
#: stall. ``0`` never raises and keeps the condition a log line.
#: Default 30, i.e. a minute of a compute stream that will not retire four
#: bytes, which no healthy step produces.
ENV_STALL_RAISE_AFTER = "FLLIPER_BARLINK_BAR1_STALL_RAISE_AFTER"

#: Whether the CUDA-graph replay boundary checks. Separate from ENV_ENABLE
#: because it is the one check that can cost a synchronization the host would
#: not otherwise have paid (an overlap-scheduled decode runs ahead of the
#: device on purpose). On by default -- a captured decode is exactly the case
#: where nothing else looks -- and documented so it can be turned off with a
#: reason rather than by disabling the whole family.
ENV_REPLAY = "FLLIPER_BARLINK_BAR1_ABORT_CHECK_REPLAY"

_FALSE = ("0", "false", "no", "off", "")

_lock = threading.Lock()
_transports: List[Any] = []


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in _FALSE


def abort_check_enabled() -> bool:
    """Read per call, not at import: tests and operators change it in place."""
    return _env_flag(ENV_ENABLE, True)


def replay_check_enabled() -> bool:
    return abort_check_enabled() and _env_flag(ENV_REPLAY, True)


def check_every() -> int:
    raw = os.environ.get(ENV_EVERY)
    if raw is None:
        return 1
    try:
        return max(int(raw), 1)
    except ValueError:
        logger.warning("%s=%r is not an integer; using 1.", ENV_EVERY, raw)
        return 1


def defer_enabled() -> bool:
    """Whether the status read is staged asynchronously. Read per call."""
    return _env_flag(ENV_DEFER, True)


def max_lag() -> int:
    """Checks a staged read may stay unresolved before one blocking wait."""
    raw = os.environ.get(ENV_MAX_LAG)
    if raw is None:
        return 4
    try:
        return max(int(raw), 1)
    except ValueError:
        logger.warning("%s=%r is not an integer; using 4.", ENV_MAX_LAG, raw)
        return 4


def sync_deadline_s() -> float:
    """Seconds the staged read may block on its own event before giving up.

    The staged D2H is issued on the COMPUTE stream, so the event that signals
    it is ordered behind whatever collective just ran. ``event.synchronize()``
    on that event is therefore bounded by the collective -- and when the
    collective is the fault, it is not bounded at all. Measured three
    ranks sitting in exactly that call for over ten minutes with no report.

    So the wait gets a wall-clock deadline. Exceeding it is not itself an
    error: the read simply stays unresolved for this check, the accumulated
    window is preserved, and the watchdog's private-stream poll -- which does
    not queue behind the model -- remains the path that can still see a trip.
    0 disables the bound and restores the pre-blocking wait.
    """
    raw = os.environ.get(ENV_SYNC_DEADLINE_MS)
    if raw is None:
        return 2.0
    try:
        return max(float(raw), 0.0) / 1000.0
    except ValueError:
        logger.warning(
            "%s=%r is not a number; using 2000.", ENV_SYNC_DEADLINE_MS, raw
        )
        return 2.0


def stall_raise_after() -> int:
    """Consecutive deadline expiries before the stall is raised, 0 to never.

    A single expiry is a slow step; an unbroken run of them is a compute
    stream that is not retiring a four-byte copy, which no healthy step
    produces -- a decode round on this rig is ~46 ms. The default of 30 at
    the default 2 s deadline means a minute of that before the rank gives up.

    Raising matters because the alternative is what was observed: the host
    thread sat in the guard, the supervisor's health probe saw nothing it
    could attribute, and the wedge stayed a black hole for ten minutes. A
    raise reaches the serving path, names the op and the byte count, and lets
    the supervisor restart a rank that is definitively not coming back.
    """
    raw = os.environ.get(ENV_STALL_RAISE_AFTER)
    if raw is None:
        return 30
    try:
        return max(int(raw), 0)
    except ValueError:
        logger.warning(
            "%s=%r is not an integer; using 30.", ENV_STALL_RAISE_AFTER, raw
        )
        return 30


def poll_interval_s() -> float:
    """Seconds between two watchdog reads of the status word."""
    raw = os.environ.get(ENV_POLL_MS)
    if raw is None:
        return 0.010
    try:
        return max(float(raw), 0.0) / 1000.0
    except ValueError:
        logger.warning("%s=%r is not a number; using 10 ms.", ENV_POLL_MS, raw)
        return 0.010


def make_poll_wait_event(device=None):
    """WDSPIN-1023: the event the watchdog WAITS on for its own status copy.

    WHY. The poll used to end in ``_abort_poll_stream.synchronize()``. With
    the process's default device flags (``cudaDeviceScheduleAuto``: spin when
    the process has fewer contexts than the host has logical CPUs -- always
    here) that call SPINS a host core until the 4-byte D2H retires. Measured
    on NF rc36p D (boot ..._cebd0da264_1023_201915, 23.10., host
    /proc per-TID utime + py-spy --nonblocking): the TP0 watchdog thread
    ("barlink-peer-watchdog") had burnt 1037 s CPU in ~37 min (0.45 core
    average, 0.75 core sampled), 13 of 25 samples inside
    ``synchronize (torch/cuda/streams.py:108)``; TP2's watchdog 127 s, 0 of
    14. The 5090's copy queues behind its own D2H traffic for ms, and the spin
    ran on CCD0, which since 23.10. carries the whole host on 16 threads at
    3.5 GHz -- the D schedulers lost that core.

    THE FIX. A ``blocking=True`` event (``cudaEventBlockingSync``) recorded on
    the private stream right after the copy: ``event.synchronize()`` waits for
    exactly the same work (this copy on this stream, nothing on the compute
    stream) but parks the thread in the driver instead of spinning. Ordering,
    stickiness, the capture exclusion and the build-window stand-aside
    are untouched -- only HOW the thread waits changes.

    Returns None when no event can be built (no CUDA, old torch); the caller
    then keeps the stream synchronize, i.e. exactly the previous behaviour.
    """
    try:
        import torch

        if device is not None:
            with torch.cuda.device(device):
                return torch.cuda.Event(blocking=True)
        return torch.cuda.Event(blocking=True)
    except Exception as e:  # noqa: BLE001 - degrade to the spinning wait
        logger.warning(
            "WDSPIN-1023: no blocking poll event (%s); the watchdog keeps the "
            "spinning stream synchronize.",
            e,
        )
        return None


def wait_poll_copy(stream, event) -> None:
    """Wait for the poll's own copy on ``stream`` without spinning a core.

    ``event`` comes from :func:`make_poll_wait_event`; None keeps the old
    ``stream.synchronize()``. Recorded AFTER the copy was enqueued, so the
    wait covers that copy and nothing else on any other stream.
    """
    if event is None:
        stream.synchronize()
        return
    event.record(stream)
    event.synchronize()


#: Guards the watchdog's device reads against a CUDA-graph capture running in
#: ANOTHER thread. Torch captures with ``cudaStreamCaptureModeGlobal``, under
#: which a synchronizing CUDA call in any thread of the process invalidates
#: the capture -- so the poll may not merely be skipped on a best-effort
#: check, it has to be EXCLUDED for the duration. The lock does that: a
#: capture cannot begin until an in-flight poll has finished, and no poll can
#: begin while one is open.
_capture_lock = threading.Lock()
_capture_depth = 0
#: formhp-peeroom-1029 (formb190 / formb188c, TP2): the docstring above promised "a capture cannot begin until an
#: in-flight poll has finished" -- the code only counted the depth, so a poll that had passed ``polling_paused()`` kept running
#: into a capture that began after it. Now a pass registers itself (``_poll_in_flight``) under the same lock, and entering the
#: exclusion WAITS for a registered pass to leave (bounded: ``PAUSE_WAIT_S``; the poll only waits for its own 4-byte copy).
_poll_in_flight = 0
_capture_cv = threading.Condition(_capture_lock)
PAUSE_WAIT_S = 2.0


class _PausePolling:
    """Context manager form of the capture exclusion. Reentrant per process. Entering it waits for a poll pass that is already
    running (``_poll_in_flight``) to finish, so no device read of the watchdog overlaps the capture that follows."""

    def __enter__(self) -> "_PausePolling":
        global _capture_depth
        with _capture_cv:
            _capture_depth += 1
            if _poll_in_flight > 0:
                deadline = time.monotonic() + PAUSE_WAIT_S
                while _poll_in_flight > 0:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        logger.warning(
                            "BARLINK-POLL-PAUSE a watchdog poll pass is still in flight after %.1f s; the capture proceeds "
                            "(the poll reads on its own private stream, never on a capturing one)", PAUSE_WAIT_S)
                        break
                    _capture_cv.wait(left)
        return self

    def __exit__(self, *exc) -> None:
        global _capture_depth
        with _capture_cv:
            _capture_depth -= 1
        return None


def _enter_poll_pass() -> bool:
    """Register one watchdog pass; False (nothing registered) while a capture / TMS exclusion is open."""
    global _poll_in_flight
    with _capture_cv:
        if _capture_depth > 0:
            return False
        _poll_in_flight += 1
        return True


def _leave_poll_pass() -> None:
    global _poll_in_flight
    with _capture_cv:
        _poll_in_flight -= 1
        if _poll_in_flight <= 0:
            _poll_in_flight = 0
            _capture_cv.notify_all()


def poll_private_stream_enabled() -> bool:
    """``FLLIPER_BARLINK_POLL_PRIVATE_STREAM`` (default on): the watchdog's status copy runs on a stream created by the driver for
    it alone (:func:`make_private_poll_stream`), never on one of torch's pooled streams. 0 = the pooled ``torch.cuda.Stream``."""
    raw = str(os.environ.get("FLLIPER_BARLINK_POLL_PRIVATE_STREAM", "1") or "").strip().lower()
    return raw not in ("0", "false", "off", "no")


#: cuStreamCreate flag (cuda.h CU_STREAM_NON_BLOCKING): like torch's pooled streams, no implicit sync with the legacy stream
_CU_STREAM_NON_BLOCKING = 1


def make_private_poll_stream(device=None, *, lib=None, external=None):
    """formhp-peeroom-1029: a stream that belongs to the watchdog poll and to NOTHING else.

    WHY. ``torch.cuda.Stream()`` does not create a stream: it hands out the next one of torch's 32 pooled streams per device and
    priority, round robin (c10/cuda/CUDAStream.cpp kStreamsPerPoolBits = 5). Every ``torch.cuda.Stream()`` of the process --
    the FORMHP-MOE-LEAN capture harness takes one per capture and one per side join -- advances the same counter, so a capture
    stream can be the very ``cudaStream_t`` the poll copies on. Then the poll's copy and its event record go INTO the other
    thread's capture (thread_local mode does not stop work on the capturing stream itself), the event's synchronize raises
    ``cudaErrorCapturedEvent`` ("operation not permitted on an event last recorded in a capturing stream") and the capture is
    invalidated (``cudaErrorStreamCaptureInvalidated``). formb190 TP2 and formb188c TP2 are that pair, and
    the boots without it (187b, 189, ...) have neither line. A failed capture never reaches ``capture_ended_`` in
    ``CUDAGraph::capture_end_pre``, so ``reset()`` never releases its private pool: TP2 kept ~214 MiB reserved for good
    (FORMHP-PEERGRAPH trim=reserved=660->660 vs 446->446 on every clean boot) and died in the first long prefill.

    THE FIX. ``cuStreamCreate(CU_STREAM_NON_BLOCKING)`` on the device's primary context, wrapped as ``torch.cuda.ExternalStream``:
    no other torch call can ever be handed this stream, so nothing the poll enqueues can land in a capture. Returns None when the
    driver call cannot be made (the caller keeps the pooled stream, named). ``lib`` / ``external`` are test seams."""
    import ctypes

    import torch

    try:
        if lib is None:
            lib = ctypes.CDLL("libcuda.so.1")
        if external is None:
            external = torch.cuda.ExternalStream
        ctx = torch.cuda.device(device) if device is not None else contextlib.nullcontext()
        with ctx:
            torch.cuda.current_stream()  # the primary context is current on this thread from here on
            handle = ctypes.c_void_p()
            rc = int(lib.cuStreamCreate(ctypes.byref(handle), ctypes.c_uint(_CU_STREAM_NON_BLOCKING)))
            if rc != 0 or not handle.value:
                raise RuntimeError(f"cuStreamCreate returned CUresult {rc}")
            return external(int(handle.value), device=device) if device is not None else external(int(handle.value))
    except Exception as e:  # noqa: BLE001 - the pooled stream stays, by name
        if is_poison_error(e):
            record_poison("barlink make_private_poll_stream", e)
            raise
        logger.warning(
            "BARLINK-POLL-STREAM no private poll stream (%s: %s); the watchdog copies on a pooled torch stream, which a capture "
            "in another thread can be handed too (formb190 Bar1AbortPollDisarmed).", type(e).__name__, e)
        return None


# --- a device fault the watchdog cannot survive ------------------------
# `poll_status_words` swallows every exception so the watchdog thread cannot
# die. That is right for a poll that hiccups and WRONG for a CUDA illegal
# memory access: once a context takes one, it is unusable, and EVERY later CUDA
# call in the process raises the same error at whatever site happens to run
# next. Swallowing it therefore does not keep serving alive -- it only decides
# that the crash will be reported somewhere innocent.
#
# W40 (2026-08-25) is the specimen. The first fault in the whole log is
# this poll, logged as "barlink-BAR1 status poll failed" and continued past; the
# scheduler then died in `get_cpu_copy` inside the seam capture, and the boot
# before it died in `load_cpu_copy` inside the seam RESTORE. Three sites, one
# fault, and two of them innocent -- which cost this shift two wrong roots.
#
# THIS MODULE ALREADY OWNS THIS CLASS. Its own docstring opens on: a run
# that tripped the cap on every collective produced a file with ZERO matching
# lines, so "nothing tripped" and "everything tripped" were indistinguishable.
# The handler below had made "a poll hiccuped" and "the CUDA context is dead"
# indistinguishable in exactly the same way.
_poison_lock = threading.Lock()
_poison: Optional[dict] = None

#: Substrings of CUDA errors that leave the context UNUSABLE. Matched on the
#: message because the driver's class does not distinguish them: torch raises
#: `AcceleratorError` for a recoverable OOM and for an illegal access alike.
#: Every error of which CUDA's header (driver_types.h, 13.0) says that the process
#: has to be terminated and relaunched, in the words of cudaGetErrorString.
_POISON_MARKERS = (
    "illegal memory access",  # 700
    "the launch timed out and was terminated",  # 702
    "device-side assert",  # 710
    "hardware stack error",  # 714
    "an illegal instruction",  # 715
    "misaligned address",  # 716
    "operation not supported on global/shared address space",  # 717
    "invalid program counter",  # 718
    "unspecified launch failure",  # 719 (and 53, the same in a launch before)
    "tensor memory not completely freed",  # 721
    "Invalid access of peer GPU memory",  # 226: over nvlink, or a hardware error that the card has contained
    "MPS client has been terminated",  # 810
    "an async error has occured in external entity",  # 911 (their spelling)
)


def is_poison_error(exc: BaseException) -> bool:
    """Does this exception mean the CUDA context is gone?

    Deliberately NOT `isinstance(exc, AcceleratorError)`: torch raises that for
    an out-of-memory too, which is recoverable and must keep being swallowed.
    The message is what carries the distinction the driver makes.
    """
    return any(m in str(exc) for m in _POISON_MARKERS)


def record_poison(source: str, exc: BaseException) -> bool:
    """Record the FIRST poison-class fault. Returns True if this call recorded it.

    First wins, not last: the point of the record is the ORIGIN, and every
    later CUDA call in a poisoned process reports the same error. A record that
    tracked the newest would name the innocent site, which is the defect.
    """
    global _poison
    with _poison_lock:
        if _poison is not None:
            return False
        _poison = {
            "source": source,
            "error": str(exc),
            "type": type(exc).__name__,
            "monotonic": time.monotonic(),
        }
        return True


def poison_record() -> Optional[dict]:
    """The first poison-class fault seen in this process, or None.

    The serving path reads this to attribute its own failure: a CUDA error
    raised while this is set did not originate where it was raised.
    """
    with _poison_lock:
        return dict(_poison) if _poison is not None else None


def note_poison(source: str, exc: BaseException) -> bool:
    """The KIND question for a handler that goes on after an error: does this one mean the CUDA context is gone?

    True = yes; the first one of the process is recorded and said once, by the name of the place that saw it. For the broad
    handlers around a device wait that must not raise themselves (a clean-up, an instrument, a side thread): the next device
    call of the process raises the same error somewhere innocent, and the log then names where it was seen first. Any other
    error: False, nothing is said, the handler does what it always did.
    """
    if not is_poison_error(exc):
        return False
    if record_poison(source, exc):
        logger.error(
            "CUDA-POISON first seen at %s: %s: %s -- the context is unusable from here on; a CUDA error reported later in "
            "this process did not start where it is reported", source, type(exc).__name__, exc)
    return True


def clear_poison_record() -> None:
    """Test-only. A real process does not recover from a poisoned context."""
    global _poison
    with _poison_lock:
        _poison = None


def pause_polling() -> _PausePolling:
    """Exclude the watchdog's device reads for the duration of a capture
    OR of a torch-memory-saver pause/resume.

    Entered by ``parallel_state.graph_capture`` -- the ONE context manager
    that surrounds every CUDA-graph capture in this process, so there is one
    definition of "a capture is happening" rather than a per-backend guess.
    ``barlink.graph_capture_running()`` cannot serve here: it asks whether the
    CALLING THREAD's current stream is capturing, and the watchdog is a
    different thread, where the honest answer is always False.

    This adds the SECOND entrant, and it is the same fact in a different
    coat: ``torch_memory_saver_adapter``'s ``pause``/``resume``. A TMS pause
    unmaps the physical handles behind a tag while KEEPING the virtual
    reservation, so for the length of the call the watchdog can hold a device
    pointer that still LOOKS live and is not backed. The exclusion is the
    structural answer -- the transport-side pre-check below is only the belt.
    """
    return _PausePolling()


def polling_paused() -> bool:
    with _capture_lock:
        return _capture_depth > 0


# --- the gate itself can be disarmed, not just one transport ---------
# Boot weg2xsn406 (2026-09-20) is the specimen that's
# per-transport disarm does not cover. A manual `/pdflip/flip` arrived while D
# was awake; the wake's `resume_memory_occupation` hit
#   [core.cpp] PDFLIP-TMS-RESUME REFUSED tag=kv_cache rc=2 (out of memory)
#              ... every allocation of the tag is PAUSED again
# and left the control word's backing unmapped. The watchdog pass then raised
# `RuntimeError: unknown parameter type` on transport A, disarmed A -- and the
# `for` loop CONTINUED to transport B in the same poisoned context, raised
# again, and the process died with `Fatal Python error: Segmentation fault`
# whose current thread was `poll_status_word` itself.
#
# The per-transport disarm is therefore necessary and NOT sufficient: one
# unmapped mapping is a statement about the PROCESS's device memory, not about
# one transport. The first poll failure of any shape stops the whole gate, by
# name, once.
_gate_lock = threading.Lock()
_gate_disarmed: Optional[str] = None


def disarm_gate(why: str) -> bool:
    """Stop the watchdog's device polling for this process. Returns True once.

    Losing the instrument is strictly better than losing the process, and the
    abort word is sticky, so what a disarmed gate costs is the LAST KNOWN
    verdict and nothing else -- no consumer's view can go backwards.
    """
    global _gate_disarmed
    with _gate_lock:
        if _gate_disarmed is not None:
            return False
        _gate_disarmed = str(why)
    return True


def gate_disarmed() -> Optional[str]:
    """The reason the gate stopped polling, or None while it still polls."""
    with _gate_lock:
        return _gate_disarmed


def rearm_gate() -> None:
    """Test-only. A real process does not un-lose a mapping."""
    global _gate_disarmed
    with _gate_lock:
        _gate_disarmed = None


def poll_status_words() -> int:
    """One watchdog pass over every live BAR1 transport's status word.

    Returns the number of transports that reported a trip on THIS pass. Each
    transport reads its own word on its own private stream, so the read is
    ordered against nothing the compute stream is doing -- which is what makes
    it free for the hot path. The word is sticky, so a poll that observes it
    late observes the same bit.

    Never raises: the raise belongs on the serving path, where the op, the
    byte count and the rank context are known. The poll only flips a flag.
    """
    if not _transports:
        return 0
    if not abort_check_enabled():
        return 0
    if gate_disarmed() is not None:
        # A previous pass already said, by name, that this process's
        # device memory is not safe to read. Asking again every round is the
        # amplifier, not the safety net.
        return 0
    # formhp-peeroom-1029: registered under the capture lock, so a capture that begins now waits for this pass to leave
    if not _enter_poll_pass():
        return 0
    try:
        return _poll_status_words_pass()
    finally:
        _leave_poll_pass()


def _poll_status_words_pass() -> int:
    tripped = 0
    for transport in registered():
        poll = getattr(transport, "poll_status_word", None)
        if poll is None:
            continue
        try:
            if poll():
                tripped += 1
        except Exception as exc:  # a watchdog must not die
            source = f"barlink poll_status_word({type(transport).__name__})"
            if is_poison_error(exc):
                # NOT survivable, so do not pretend it was. The watchdog
                # still does not raise -- raising here kills the thread and
                # loses the record -- but it stops reading devices for the rest
                # of this round (every further read returns this same error and
                # multiplies the misattribution) and it names itself as the
                # origin so the crash that lands later can point back here.
                if record_poison(source, exc):
                    logger.error(
                        "#867 barlink-BAR1 status poll hit an UNSURVIVABLE CUDA "
                        "fault: %s. The context is now unusable and every later "
                        "CUDA call in this process will raise this same error at "
                        "an unrelated site -- so treat THIS as the origin, not "
                        "the traceback that lands next. Device polling stops "
                        "here. (source=%s)",
                        exc,
                        source,
                    )
                break
            logger.exception("barlink-BAR1 status poll failed")
            # AND DISARM THAT TRANSPORT'S POLL. Logging and continuing
            # is what this module's own header at line 317 calls the
            # fault-amplifier -- "three sites, one fault, and two of them
            # innocent" -- and boot weg2xsn7 is the second specimen: an
            # unmapped control word raised here, the loop continued, and the
            # process died in the driver a moment later with a segfault, not
            # at the raise. A poll that failed once will fail every round and
            # each attempt re-poisons the context, so the honest exit is to
            # stop asking. `poll_status_word`'s own pre-check catches the
            # mapped-but-released case BEFORE the copy; this is the belt for
            # every failure shape it cannot see in advance.
            _poll_fault_dump(transport, exc)
            _disarm = getattr(transport, "_abort_poll_disarm", None)
            if callable(_disarm):
                _disarm("the status poll raised; see the traceback above")
            # AND STOP THE WHOLE PASS. Disarming only the transport
            # that raised left the loop free to walk into the NEXT one with
            # the same unmapped backing -- boot weg2xsn406 logged exactly two
            # tracebacks from two transports in one pass and then segfaulted
            # inside `poll_status_word`. One unmapped mapping is a fact about
            # this PROCESS's device memory, not about one transport.
            if disarm_gate(f"{source} raised {type(exc).__name__}: {exc}"):
                logger.error(
                    "#1489 W113 BarlinkPollGateDisarmed source=%s exc=%s -- the "
                    "watchdog's DEVICE polling is now OFF for this whole "
                    "process, not just for the transport that raised. A poll "
                    "that failed once fails every round, and on boot "
                    "weg2xsn406 the second attempt of the same pass took the "
                    "process down with a segfault instead of a raise. The "
                    "abort word is sticky, so what is lost is the last "
                    "verdict and nothing else; host-side peer probing is "
                    "untouched. This is a NAMED refusal, not a silent skip.",
                    source,
                    exc,
                )
            break
    return tripped


def should_poll_status(status_is_cuda: bool, watchdog_running: bool) -> bool:
    """Whether THIS transport hands its status read to the watchdog thread.

    Module-level and importable on purpose -- the single definition of the
    decision, the same pattern as ``should_defer_status`` and
    ``parallel_state.should_build_pynccl``.

    Both inputs are load-bearing. A status word that is not on a device has no
    synchronization to avoid, so the direct read stays (cheaper AND stricter).
    A watchdog that is NOT running would leave the word unread by anyone, so
    the transport must keep the deferred hot-path read instead -- the guard
    degrades to the #517-phase-1 behaviour rather than to blindness.
    """
    return bool(status_is_cuda) and bool(watchdog_running)


def should_defer_status(status_is_cuda: bool, defer_on: bool) -> bool:
    """Whether THIS transport stages its status read instead of blocking.

    Module-level and importable on purpose -- the single definition of the
    decision, the same pattern as ``parallel_state.should_build_pynccl``. A
    test that re-implemented the condition would keep passing after the real
    one was reverted.

    ``status_is_cuda`` is the whole point of the feature: deferring exists to
    avoid a device synchronization, and a status word that is NOT on a device
    has no synchronization to avoid. Reading such a word directly is both
    cheaper and STRICTER (zero reporting latency), so the CPU case must not
    take the deferred path -- which is also why every pre-hermetic test,
    all of which carry a CPU ``_ctl_dev``, keeps its exact meaning.
    """
    return bool(status_is_cuda) and bool(defer_on)


def register(transport: Any) -> None:
    """Publish a live BAR1 transport. Called once per successful bring-up."""
    with _lock:
        if transport not in _transports:
            _transports.append(transport)


def unregister(transport: Any) -> None:
    """Withdraw a transport. Called from ``close()``, before the tensors go."""
    with _lock:
        if transport in _transports:
            _transports.remove(transport)


def rearm_inline_reads() -> int:
    """Give the abort-word read back to the transports (Option B).

    Clears ``_abort_poll_active`` on every registered transport, so
    ``check_aborted`` resumes the pre-#517 in-line device read. Returns how
    many transports were changed.

    WHY THIS EXISTS. ``_arm_status_poll`` hands the read to the watchdog ONCE
    at bring-up and the latch is one-way, so stopping the watchdog afterwards
    would leave the word read by nobody -- ``check_aborted`` short-circuits on
    the latch and would answer "not aborted" forever. ``should_poll_status``
    above already declares the intended degradation, *"the guard degrades to
    the #517-phase-1 behaviour rather than to blindness"*; it is evaluated only
    at bring-up, and this is what makes that sentence true at teardown too.

    THE ABORT-WORD SEMANTICS ARE NOT TOUCHED. The word stays sticky, nothing
    writes it, no code is cleared -- only WHO READS IT changes, back to the
    reader it had before #517 phase 2.

    Cost note: the in-line read is the pre-#517 per-collective device read, so
    it is paid only AFTER a stop -- i.e. during teardown, never during serving.

    Never raises: it runs on the teardown path, and a transport that objects to
    being asked must not take the others down with it.
    """
    changed = 0
    for transport in registered():
        try:
            if getattr(transport, "_abort_poll_active", False):
                transport._abort_poll_active = False
                changed += 1
        except Exception:  # noqa: BLE001 - teardown must not raise
            logger.exception("barlink abort gate: could not re-arm an in-line read")
    return changed


def _poll_fault_dump(transport: Any, exc: BaseException) -> None:
    """xsn317/321: the poll's exception was the last line before an exit(1)
    without a Python traceback. Name the objects the copy touched and take a
    py-spy dump of THIS process (all threads, native frames) so the moment is
    recorded even when the process is gone a second later. Never raises."""
    try:
        parts = []
        for name in ("_ctl_dev", "_abort_poll_dst", "_round_dev", "_round_mirror", "_abort_poll_stream"):
            obj = getattr(transport, name, None)
            if obj is None:
                parts.append(f"{name}=None")
                continue
            try:
                parts.append(f"{name}=({type(obj).__name__} dev={getattr(obj, 'device', '?')} "
                             f"dtype={getattr(obj, 'dtype', '?')} ptr={obj.data_ptr() if hasattr(obj, 'data_ptr') else '?'} "
                             f"numel={obj.numel() if hasattr(obj, 'numel') else '?'})")
            except Exception as e:  # noqa: BLE001
                parts.append(f"{name}=<{type(e).__name__}: {e}>")
                if is_poison_error(e):
                    parts.append("(context poisoned: no further device reads)")
                    break
        logger.error("PDFLIP-BARLINK-POLL-DIAG exc=%s: %s | %s", type(exc).__name__, exc, " ".join(parts))
    except Exception as e:  # noqa: BLE001
        logger.error("PDFLIP-BARLINK-POLL-DIAG failed: %s: %s", type(e).__name__, e)
        if is_poison_error(e):
            return
    if os.environ.get("FLLIPER_PDFLIP_POLL_PYSPY", "1").strip().lower() in ("0", "false", "no", "off"):
        return
    try:
        import shutil
        import subprocess
        import sys
        exe = os.path.join(os.path.dirname(sys.executable), "py-spy")
        if not os.path.exists(exe):
            exe = shutil.which("py-spy")
        if not exe:
            logger.error("PDFLIP-BARLINK-POLL-PYSPY unavailable: no py-spy next to %s", sys.executable)
            return
        out_dir = os.environ.get("FLLIPER_PDFLIP_PYSPY_DIR", "/srv/flliper/evidence-665-f1")
        path = os.path.join(out_dir, f"pyspy_pollfault_{os.getpid()}_{int(time.time())}.txt")
        with open(path, "w") as fh:
            r = subprocess.run([exe, "dump", "--pid", str(os.getpid()), "--native", "--nonblocking"],
                               stdout=fh, stderr=subprocess.STDOUT, timeout=45)
        logger.error("PDFLIP-BARLINK-POLL-PYSPY rc=%s file=%s", r.returncode, path)
    except Exception as e:  # noqa: BLE001
        logger.error("PDFLIP-BARLINK-POLL-PYSPY failed: %s: %s", type(e).__name__, e)
        if is_poison_error(e):
            return


def registered() -> List[Any]:
    with _lock:
        return list(_transports)


def reset_for_test() -> None:
    """Drop the registry. Tests only."""
    with _lock:
        _transports.clear()


# ---------------------------------------------------------------------------
# REPLAY-WINDOW ATTRIBUTION
# ---------------------------------------------------------------------------
# The gap. ``Bar1CollectiveAborted`` raised at a replay boundary says, in its
# own words, that "the kernel that aborted is inside the replayed graph and is
# NOT named here". That is honest and it is also the end of the trail: the
# specimens of 2026-08-05 and 2026-08-07 both stop exactly there,
# with the only named collective being an 8-byte control-plane launch from a
# window that had already closed.
#
# Nothing in the process knew which graph was on the stream, because nobody
# recorded it. A replay makes no host calls, so the collective census
# and the launch record both stay silent through it -- but the HOST still
# knows which graph it just asked for, one frame up, at the replay call site.
# This is that fact, kept where the abort handler can read it.
#
# WHAT IT IS. Four module globals, rank-local, written at every replay launch
# and read only on the already-broken abort path.
#
# ``kind``   which replay site: "full", "breakable", "breakable/seg",
#           "draft/rung". Distinguishes the decode graph from a draft rung
#           without either site having to know about the other.
# ``key``    the runner's own key object, stored BY REFERENCE and never
#           formatted here -- formatting on the hot path would allocate a
#           string per decode step for a value almost never read. It is
#           ``repr``'d once, defensively, at abort time.
# ``index``  the segment / rung ordinal within that graph, or -1.
# ``seq``    a monotonic replay counter. Its only job is to let the reader
#           distinguish "this tag describes the replay we just aborted in"
#           from a stale tag left by a process that stopped replaying.
#
# GRAPH SAFETY. Every write happens on the HOST, at replay LAUNCH time, i.e.
# outside any capture and outside the graph itself. No device read, no
# synchronization, no collective, no ``.item()``. A captured graph cannot
# contain any of this because none of it is a CUDA op.
#
# COST. One function call and five stores per replay. No allocation: the key
# is an existing reference, the ordinals are small ints, the kind strings are
# module constants. Deliberately NOT gated on a live transport -- the gate
# test would cost about what the stores cost, and an instrument that is only
# armed in the configuration you already suspect explains nothing about the
# one you do not.
#
# NOT A LOCK. Concurrent writers would interleave, and that is accepted: the
# value is a rank-local hint on a path that is already failing, and a lock on
# the decode replay path would be a real cost paid every step to protect a
# read that happens once per crash.
_REPLAY_UNSET = "<no replay recorded>"

_replay_kind: str = ""
_replay_key: Any = None
_replay_index: int = -1
_replay_seq: int = 0


def note_replay(kind: str, key: Any = None, index: int = -1) -> None:
    """Record which captured segment this rank is replaying RIGHT NOW.

    Called from the replay call sites immediately BEFORE the launch, so that
    if the graph's kernels abort, the next host point -- the abort check at
    the very same boundary -- can name the graph they were in.
    """
    global _replay_kind, _replay_key, _replay_index, _replay_seq
    _replay_kind = kind
    _replay_key = key
    _replay_index = index
    _replay_seq += 1
    # feed the lockstep sentinel's positional ring. Replays make no
    # host calls, so divergence enters exactly through WHICH graph each rank
    # selects per step — this is the only point that knows the selection.
    lockstep_sentinel.note_replay(kind, key, index)


def current_replay():
    """``(kind, key, index, seq)`` as last recorded. Diagnostics only."""
    return (_replay_kind, _replay_key, _replay_index, _replay_seq)


def format_current_replay() -> str:
    """One line naming the replay window, for the abort message.

    Never raises. This runs on an already-broken run and inside an exception
    path; a diagnostic that throws would replace the real error with its own,
    which is the failure mode that the attribution note was written about. The
    key is arbitrary caller data, so even its ``repr`` is guarded.
    """
    try:
        if not _replay_kind:
            return _REPLAY_UNSET
        try:
            key = repr(_replay_key)
        except Exception:  # noqa: BLE001 - a repr must not break triage
            key = "<unrepresentable key>"
        if len(key) > 200:
            key = key[:200] + "..."
        part = f"{_replay_kind} key={key}"
        if _replay_index >= 0:
            part += f" index={_replay_index}"
        return f"{part} (replay #{_replay_seq} on this rank)"
    except Exception:  # noqa: BLE001 - never mask the abort
        return "<replay tag unreadable>"


def reset_replay_tag_for_test() -> None:
    """Clear the tag. Tests only."""
    global _replay_kind, _replay_key, _replay_index, _replay_seq
    _replay_kind = ""
    _replay_key = None
    _replay_index = -1
    _replay_seq = 0


def format_sibling_transports(raising: Any) -> Optional[str]:
    """The OTHER live transports' flag state, read host-only, at abort time.

    and the gap is not hypothetical. A serving process on this fork
    brings up THREE independent BAR1 transports -- ``world:0``, ``tp:0`` and
    ``dcp:0`` (2026-08-07 06:12 boot log lines 162-164, 213-215, 270-273) --
    and each owns a SEPARATE flag region and a SEPARATE round counter
    (``round_dev`` is a per-transport tensor: ``barlink_bar1_ext.cpp``
    launchers at 1249 and 1461 both take the caller's). ``check_aborts``
    raises at the FIRST transport that reports, and every instrument on the
    abort path -- capture census, own-flag snapshot, peer-flag snapshot -- is
    emitted by ``self``, i.e. by that one transport only.

    So the 2026-08-07 06:12 specimen dumped ``tp:0`` and nothing else, and the
    dump it produced is internally contradictory: every kernel writes its flag
    BEFORE entering its deadline-bearing spin, yet ``tp:0``'s snapshot shows
    every cell already at the round its spin was waiting for. A transport
    whose flags are satisfied cannot be the one that ran out its deadline on
    them. ``dcp:0`` -- 40544 all-gathers and 12768 all-reduces on that run, all
    inside the same replayed decode graph -- was never read.

    HOST-ONLY, DELIBERATELY. This runs on the abort path of an already-broken
    run, where a device read can queue behind a spin that is still going (in
    the 06:12 specimen ``_abort_flag_snapshot``'s ``cuMemcpy`` took 55 s to
    return). So this touches no device: ``_abort_peer_flag_snapshot`` is an
    ordinary host load from an already-mapped BAR window, and the status word
    is taken from the pinned STAGED copy rather than re-read. The staged value
    can therefore be one check old -- it is labelled as such rather than
    refreshed, because refreshing it is the thing that can hang.

    COVERAGE. The peer snapshot omits the reporting rank's OWN region, by
    construction. It does not need it: across the ranks of a group, every
    rank's own region appears in both peers' dumps, so the three lines
    together still cover every (block, sender) cell.

    Returns None when there is nothing to say -- one transport in the process,
    or no sibling that can be read.
    """
    parts = []
    for transport in registered():
        if transport is raising:
            continue
        group = str(getattr(transport, "group", "") or "<unnamed>")
        # Pinned host memory, not a device read. May be one staged copy old;
        # `None` means this transport never staged one.
        staged = "<never staged>"
        try:
            stage = getattr(transport, "_ctl_stage", None)
            if stage is not None:
                staged = str(int(stage[0]))
        except Exception:  # noqa: BLE001 - a diagnostic must not raise
            staged = "<unreadable>"
        snapshot = None
        try:
            fn = getattr(transport, "_abort_peer_flag_snapshot", None)
            if fn is not None:
                snapshot = fn()
        except Exception:  # noqa: BLE001 - a diagnostic must not raise
            snapshot = None
        parts.append(
            f"group {group}: staged status word {staged} "
            f"(possibly one check old, NOT re-read); "
            f"{snapshot if snapshot else 'no peer flag mapping to read'}"
        )
    if not parts:
        return None
    return (
        "barlink-BAR1 SIBLING TRANSPORT state at abort (#622b), read host-only "
        "from the rank that is about to raise. The raising transport's own "
        "dump above covers only ITS flag region and round counter; these are "
        "the other live transports in this process, whose regions and counters "
        "are independent. A sibling whose staged status word is 1, or whose "
        "flag cells disagree across (block, sender), is where the replay "
        "actually stalled -- " + " || ".join(parts)
    )


def check_aborts(where: str) -> None:
    """Raise if any live BAR1 transport's kernels took their abort path.

    The FIRST statement is the empty-registry test, and it is the whole
    default path: a process without a BAR1 transport pays one truth test on a
    list per call, which is why this is safe to put on a per-forward-step
    boundary.

    Raises the transport's own ``Bar1CollectiveAborted``. Deliberately not
    wrapped or aggregated: the first transport to report is the one whose
    buffers are corrupt, and a group-level summary would cost the reader the
    rank/op/rounds context that is the entire point.

    What IS aggregated, just before that raise leaves this function, is
    the host-readable flag state of the transports the raise skips. See
    ``format_sibling_transports`` for why the raising transport's own dump is
    not sufficient evidence, and why this cannot be a device read.
    """
    if not _transports:
        return
    if not abort_check_enabled():
        return
    for transport in registered():
        check = getattr(transport, "check_aborted", None)
        if check is None:
            continue
        try:
            check(where)
        except Exception:
            # ``Exception``, not ``BaseException``: a KeyboardInterrupt or an
            # interpreter shutdown is not a collective fault and must not pay
            # for a flag dump. Warn-never-raise below, same discipline as every
            # other instrument on this path -- the sibling dump must not
            # replace the real error.
            try:
                line = format_sibling_transports(transport)
                if line:
                    logger.error("%s", line)
            except Exception:  # noqa: BLE001 - an instrument must not mask the abort
                pass
            raise


def check_after_graph_replay(where: str = "cuda-graph replay") -> None:
    """The replay-boundary check. See the module docstring for why it exists.

    A captured graph contains the BAR1 kernels but no host code, so the
    per-collective check cannot fire during a replay; this is the next host
    point after it. Separately switchable via ``ENV_REPLAY`` because it is
    the one place where the read can cost a synchronization that the host
    would not otherwise have paid.
    """
    if not _transports:
        return
    if not replay_check_enabled():
        return
    check_aborts(where)


__all__ = [
    "ENV_DEFER",
    "ENV_ENABLE",
    "ENV_EVERY",
    "ENV_MAX_LAG",
    "ENV_POLL_MS",
    "ENV_REPLAY",
    "abort_check_enabled",
    "check_aborts",
    "check_after_graph_replay",
    "disarm_gate",
    "gate_disarmed",
    "check_every",
    "current_replay",
    "format_current_replay",
    "note_replay",
    "reset_replay_tag_for_test",
    "defer_enabled",
    "max_lag",
    "sync_deadline_s",
    "stall_raise_after",
    "clear_poison_record",
    "is_poison_error",
    "pause_polling",
    "poison_record",
    "record_poison",
    "poll_interval_s",
    "poll_status_words",
    "polling_paused",
    "rearm_gate",
    "register",
    "registered",
    "replay_check_enabled",
    "reset_for_test",
    "should_defer_status",
    "should_poll_status",
    "unregister",
]
