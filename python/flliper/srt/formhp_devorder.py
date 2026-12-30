# SPDX-License-Identifier: Apache-2.0
"""formhp-se5-1108 (S-E5 stage 3 building block, shared with PF2b): the device-ordered hand-over chain -- WAIT -> LAND -> CREDIT -> event.

Finding: collect_ms 700-1030 per 13.4k chunk is 81 % the host thread SPINNING on the peers'
flags; while it spins it can queue nothing, and the 5090 idles ~600 ms a chunk (peer_late 48/48). Basalt (prefill.cpp 2837, MIT) lets the
primary's STREAM wait for the peer (cudaStreamWaitEvent) and the host queues on. Across processes and two drivers the only shared thing is
the flag word, so a link of this chain is:

    stream_wait_u32(flag, want)      the chain's stream waits (cuStreamWaitValue32 / spin kernel), never the thread
    land()                           the caller's callback, queued on the same stream: inbox -> device + add, a KV scatter, a state block
    stream_write_u32(credit, value)  the slot handed back on the stream, after the land read it (optional: STATE_* have none)
    arrival event                    a timing event right after the wait: the seat's arrival ON THE CARD (the PFSEAT / PFBAL price input
                                     the host's spin used to give), and the hand-off point for the consuming stream (:meth:`handoff`)

The host's only wait is at the round's end (:meth:`watch`): it blocks on the chain's last event (no poll); a watchdog thread checks the
peers' liveness and the deadline at the exchange's liveness period and, on a fault, RELEASES every pending wait (the host writes the
awaited word itself, formhp_pfcpp.release_u32) so the stream runs dry, then the round raises -- its results are never used. A spin kernel
that ran out of time (mode ``kernel``) sets the chain's status word: :meth:`watch` raises then as well.

CPU build (tests, CPU ranks): the "stream" is the calling thread -- the wait happens in :meth:`link`, the land and credit right after it.

Ops vocabulary: formhp_drvprog (WAIT / LAND / ADD / CREDIT / HANDOFF). Switches live with the callers (FLLIPER_FORMHP_SE5_DEVCOLLECT for
today's collect; PF2b's own for its stages)."""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from typing import Any, Callable, List, Optional, Tuple, Union

import torch

from flliper.srt.layers.moe import formhp_pfcpp as _pf

logger = logging.getLogger("flliper.formhp.devorder")

__all__ = ["Word", "RawWord", "Link", "DevOrderChain", "DevOrderGuard", "DevOrderAbort", "DevOrderTimeout", "available", "watch_all", "own_stream"]


class DevOrderAbort(RuntimeError):
    """A peer died / the deadline passed while the chain's stream waited for it; the pending waits were released, the round is void."""

    def __init__(self, peer: Optional[int], why: str, waited_s: float):
        super().__init__(f"FORMHP-DEVORDER abort: peer {peer} {why} after {waited_s:.1f} s (pending waits released; the round's results are void)")
        self.peer, self.why, self.waited_s = peer, why, waited_s


class DevOrderTimeout(RuntimeError):
    """A spin-kernel wait ran out of its budget (status word set): the stream went on without the flag -- the round is void."""


@dataclasses.dataclass
class Word:
    """One u32 flag / credit word: a 1-element int32 view of a window (pinned host memory or a device / BAR1 window)."""
    view: torch.Tensor

    @property
    def addr(self) -> int:
        return int(self.view.data_ptr())

    @property
    def device(self) -> bool:
        return bool(self.view.is_cuda)

    @classmethod
    def of(cls, window: torch.Tensor, offset: int) -> "Word":
        """The u32 at byte ``offset`` of a byte window (uint8 tensor)."""
        if offset % 4:
            raise ValueError(f"flag offset {offset} not 4-byte aligned")
        return cls(window[offset : offset + 4].view(torch.int32))


@dataclasses.dataclass(frozen=True)
class RawWord:
    """A u32 known only by its address (a peer's consumed flag as the route reaches it: a P2P / BAR1 device pointer or a pinned host word):
    a CREDIT target. It cannot be released from the host (no tensor), so it is never a WAIT target."""
    addr: int
    device: bool


@dataclasses.dataclass
class Link:
    flag: Word
    want: int
    peer: Optional[int]
    label: str
    arrival: Optional[torch.cuda.Event] = None   # timing event right after the wait (CUDA)
    done: Optional[torch.cuda.Event] = None      # after land + credit (CUDA)
    mode: str = ""
    released: bool = False


def available(kind: str = "cuda") -> bool:
    return _pf.se5_available(kind)


#: review se5-fix-1108: why a chain / release stream is a torch POOL stream (None = a dedicated driver stream); named once per cause
_POOL_WHY: dict = {}
_RELEASE_STREAMS: dict = {}


def own_stream(device: torch.device, *, priority: str = "default") -> Any:
    """A CUDA stream of its OWN (cuStreamCreateWithPriority, non-blocking), wrapped as torch.cuda.ExternalStream -- NOT one of torch's
    32-per-priority pool streams. Review se5-fix-1108: ``torch.cuda.Stream()`` hands out the pool round robin, so a chain stream could BE
    the forward stream, a route stream or another seat's chain (same cudaStream_t): a parked WAIT there parks that work too, and the abort
    path's release copy, queued on a pool stream, could land BEHIND the very wait it is meant to release (the round end then blocks forever).
    ``priority`` = "default" | "high" (the release stream: the greatest priority of the device). Falls back to a pool stream, named once."""
    import ctypes

    dev = torch.device(device)
    why = ""
    try:
        cu = ctypes.CDLL("libcuda.so.1")
        with torch.cuda.device(dev):
            torch.empty(1, device=dev)  # the device's primary context is current on this thread
            lo, hi = ctypes.c_int(0), ctypes.c_int(0)
            prio = 0
            if priority == "high" and cu.cuCtxGetStreamPriorityRange(ctypes.byref(lo), ctypes.byref(hi)) == 0:
                prio = int(hi.value)    # the numerically lowest value = the greatest priority
            h = ctypes.c_void_p(0)
            rc = cu.cuStreamCreateWithPriority(ctypes.byref(h), ctypes.c_uint(1), ctypes.c_int(prio))  # CU_STREAM_NON_BLOCKING
            if rc == 0 and h.value:
                return torch.cuda.ExternalStream(int(h.value), device=dev)
            why = f"cuStreamCreateWithPriority rc={rc}"
    except Exception as exc:  # noqa: BLE001 -- named, a pool stream serves
        why = f"{type(exc).__name__}: {exc}"[:200]
    if why not in _POOL_WHY:
        _POOL_WHY[why] = True
        import logging

        logging.getLogger(__name__).warning("FORMHP-DEVORDER own stream unavailable (%s): a torch POOL stream serves -- it may alias another "
                                            "stream of this process (review se5-fix-1108)", why)
    return torch.cuda.Stream(device=dev)


def release_stream(device: torch.device) -> Any:
    """The device's dedicated stream for the abort path's releases (created with the first chain of the device, never during an abort)."""
    key = torch.device(device).index
    st = _RELEASE_STREAMS.get(key)
    if st is None:
        st = _RELEASE_STREAMS[key] = own_stream(device, priority="high")
    return st


#: formhp-pf2b-ownstreams-1128 (317): (device index, name) -> the process's ONE own stream of that name
_NAMED_STREAMS: dict = {}


def named_stream(device: torch.device, name: str, *, priority: str = "default") -> Any:
    """formhp-pf2b-ownstreams-1128 (317): the process's ONE stream ``name`` of ``device`` -- made by the driver (:func:`own_stream`), kept for
    the process (a driver stream is never given back; one per episode would add up), so two holders of DIFFERENT names never share a
    ``cudaStream_t`` and none of them is the forward stream. The holder drains it before it lets go (a pass's end, an episode's end)."""
    key = (torch.device(device).index, str(name))
    st = _NAMED_STREAMS.get(key)
    if st is None:
        st = _NAMED_STREAMS[key] = own_stream(device, priority=priority)
    return st


def stream_if_made(device: Any, name: str) -> Any:
    """:func:`named_stream` for somebody who only waits for what is on it: None while nobody has made it."""
    return _NAMED_STREAMS.get((getattr(device, "index", None), str(name)))


def stream_handle(stream: Any) -> int:
    """The ``cudaStream_t`` of a torch stream as an int (0: the legacy default stream / unknown)."""
    try:
        return int(getattr(stream, "cuda_stream", 0) or 0)
    except Exception:  # noqa: BLE001
        return 0


#: formhp-pf2b-ownstreams-1128 (317): the PF2b side streams of a process (the 5090's hand-over stream, its copy streams) are the driver's own
#: (default on; 0 = torch pool streams as before -- one of 32 handed out round robin, it may BE the forward stream)
PF2B_OWN_STREAMS_ENV = "FLLIPER_FORMHP_PF2B_OWN_STREAMS"


def pf2b_own_streams_on() -> bool:
    import os

    return str(os.environ.get(PF2B_OWN_STREAMS_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def pf2b_stream(device: torch.device, name: str) -> Any:
    """formhp-pf2b-ownstreams-1128 (317): the PF2b side stream ``name`` of ``device`` -- the process's own (:func:`named_stream`), or with the
    switch off a torch pool stream as before."""
    if pf2b_own_streams_on():
        try:
            return named_stream(device, name)
        except Exception:  # noqa: BLE001 -- the pool stream of before
            pass
    return torch.cuda.Stream(device)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-queues-1128 (319): a stream that WAITS for another card must not share the compute stream's hardware queue
# ---------------------------------------------------------------------------------------------------------------------------------------------
#: default on; 0 = a chain's stream is a fresh driver stream as before (whatever queue the driver gives it)
QUEUE_PROBE_ENV = "FLLIPER_FORMHP_PF2B_QUEUE_PROBE"
#: a probe parks a candidate this long (s) and looks this long (s) whether the compute stream runs on meanwhile
PROBE_PARK_S, PROBE_LOOK_S = 0.025, 0.008
#: wait streams proven per device at once / candidates tried at most for them / provings per device and process (a compute stream that
#: changes from pass to pass is not followed for ever)
PROBE_WANT, PROBE_MAX, PROVE_MAX = 16, 64, 3
_Q: dict = {"compute": {}, "proven": {}, "shared": {}, "waits": {}, "keep": [], "said": {}, "stats": {}}


def queue_probe_on() -> bool:
    import os

    return pf2b_own_streams_on() and str(os.environ.get(QUEUE_PROBE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _dev_key(device: Any) -> Any:
    return getattr(device, "index", None) if not isinstance(device, (str, int)) else torch.device(device).index


def _probe_words(dev: Any) -> Tuple[Any, Any, Any, Any]:
    """The probe's words of ``dev`` (made once, alive for the process): the word a park waits on (never written), one scratch word a
    stream, the spin kernel's status word (pinned host memory, as a chain's)."""
    k = ("words", _dev_key(dev))
    got = _Q.get(k)
    if got is None:
        from flliper.srt.formhp_capture_gate import gated_pin_if

        word = torch.zeros(1, dtype=torch.int32, device=dev)
        sa, sb = torch.zeros(1, dtype=torch.int32, device=dev), torch.zeros(1, dtype=torch.int32, device=dev)
        status = gated_pin_if(True, torch.zeros, 2, dtype=torch.int32, what="devorder.queue_probe.status")
        torch.cuda.current_stream(dev).synchronize()          # their zero fill ran (it was queued on the caller's stream)
        got = _Q[k] = (word, sa, sb, status)
    return got


def queue_shared(a: Any, b: Any, device: Any, *, park_s: float = PROBE_PARK_S, look_s: float = PROBE_LOOK_S) -> Optional[bool]:
    """formhp-pf2b-queues-1128 (319): does stream ``a`` share its HARDWARE queue with stream ``b`` (``b`` drained by the caller)? MEASURED:
    ``a`` gets a wait that does not come true for ``park_s`` (the spin kernel of :func:`formhp_pfcpp.stream_wait_u32` on a private word; it
    gives up by itself) and an op behind it; ``b`` gets a tiny op and an event. The event is through while ``a`` still stands = two
    queues (False); it stands as long as ``a`` = one (True). None = not measurable (no stream ops, the park ended first). The park's END
    is waited for before this returns (one park at a time); a park that does not end raises ``RuntimeError`` -- nothing more is parked."""
    dev = torch.device(device)
    word, sa, sb, status = _probe_words(dev)
    if not status.is_pinned():                                # (279) the pinned pool was exhausted: the spin kernel has no word to give up into
        return None
    status.zero_()
    with torch.cuda.stream(a):
        got = _pf.stream_wait_u32(word.data_ptr(), 1, stream_handle(a), device=True, flush=False, mode="kernel",
                                  cuda_device=dev.index if dev.index is not None else -1, timeout_s=float(park_s), status_addr=status.data_ptr())
        if got is None:
            return None
        sa.add_(1)                                            # behind the wait: the queue's head stands at it until the wait ended
        ev_a = torch.cuda.Event()
        ev_a.record(a)
    with torch.cuda.stream(b):
        sb.add_(1)
        ev_b = torch.cuda.Event()
        ev_b.record(b)
    t_end = time.perf_counter() + float(look_s)
    verdict: Optional[bool] = True
    while time.perf_counter() < t_end:
        if ev_b.query():
            verdict = False
            break
        if ev_a.query():
            verdict = None                                    # the park ended inside the look: nothing was measured
            break
        time.sleep(0.0003)
    t_end = time.perf_counter() + float(park_s) + 2.0         # the park is over and ``b`` is drained before the caller goes on (bounded)
    while not (ev_a.query() and ev_b.query()) and time.perf_counter() < t_end:
        time.sleep(0.0005)
    if not ev_a.query():
        raise RuntimeError(f"FORMHP-DEVORDER queue probe: the park on stream {hex(stream_handle(a))} did not end within {park_s + 2.0:.1f} s")
    return verdict


def pf2b_prove_wait_streams(device: Any, compute: Any, *, want: int = PROBE_WANT, log: Any = None) -> int:
    """formhp-pf2b-queues-1128 (319): once per device and compute stream, ``want`` driver streams MEASURED to stand beside ``compute``
    (:func:`queue_shared`) -- the pool :func:`pf2b_wait_stream` hands out of. The caller's compute stream is drained here (a wait of the
    calling thread, once a boot). -> how many are proven now.

    Z1D84 (0a7a5f580c), chain g25u (the 5090 24 layers | v100b 4 | 3080a 8 | v100a 4 | 3080b 8), 28.11., every episode:
    'HANDOVER STREAMS: compute handle=0x236d34f0 hand-over handle=0x1d6996e30 same=false own=True', 'id reads=8 (ahead 8) thread ms sum=10'
    -- and still 'compute stream between two pieces: n=7 ms sum=8027 max=1380' (through_ms sum=12234 max=1777), 'HANDOVER-CLOCK ... put
    15.9 | the collect behind it 172.4 | until the next block's put 191.6': the compute stream stood between two pieces about as long as
    the hand-over before, with NOTHING queued in it. The process has CUDA_DEVICE_MAX_CONNECTIONS=8 hardware queues (entrypoints/engine.py)
    for all its streams; a wire's receiver chains each made a fresh driver stream an episode (:class:`DevOrderChain`) -- eight chains in
    this cut (K/V of four cards, the capture of three, the last card's rows), six in g25t, whose episodes showed the same stand now
    and then ('until the next block's put' 0.0 / 4.9 / 38.9 / 256.0). A chain's wait for the next card parks its queue; what another
    stream of that queue queued behind it stands too (layers/moe/expert_offload.py, P-MINIFWD-THROTTLE 30.09.: 'an isend the next stage
    has not received yet parks on its queue, and every command queued behind it waits')."""
    if not queue_probe_on():
        return 0
    dev = torch.device(device)
    k, h = _dev_key(dev), stream_handle(compute)
    if dev.type != "cuda" or not h:
        return 0
    if _Q["compute"].get(k) == h:
        return len(_Q["proven"].get(k, ()))
    n_prove = int(_Q.setdefault("provings", {}).get(k, 0))
    if n_prove >= PROVE_MAX:
        return len(_Q["proven"].get(k, ()))                   # the pool stays the one proven against the stream before
    _Q["provings"][k] = n_prove + 1
    t0 = time.perf_counter()
    try:
        compute.synchronize()
    except Exception:  # noqa: BLE001 -- no drained compute stream: nothing can be measured
        return 0
    old = list(_Q["proven"].get(k, ())) + list(_Q["shared"].get(k, ())) + [s for (kk, _n), s in _Q["waits"].items() if kk == k]
    proven: list = []
    shared: list = []
    unknown = tried = 0
    cands = old                                               # the compute stream changed: what was made before is measured again first
    while len(proven) < int(want) and tried < PROBE_MAX:
        s = cands.pop(0) if cands else own_stream(dev)
        tried += 1
        v = None
        try:
            v = queue_shared(s, compute, dev)
        except RuntimeError:  # a park that did not end: nothing more is parked on this device
            unknown += 1
            shared.append(s)                                  # never used for a wait
            break
        except Exception:  # noqa: BLE001 -- a probe that failed measured nothing
            v = None
        if v is False:
            proven.append(s)
        elif v is True:
            shared.append(s)
        else:
            unknown += 1
            if unknown >= 4:                                  # the stream ops are not there / the park does not hold: no measurement on this build
                break
    waits = {key: s for key, s in _Q["waits"].items() if key[0] != k or any(s is p for p in proven)}
    for s in waits.values():
        if any(s is p for p in proven):
            proven = [p for p in proven if p is not s]
    _Q["waits"], _Q["proven"][k], _Q["shared"][k], _Q["compute"][k] = waits, proven, shared, h
    st = {"tried": tried, "proven": len(proven) + sum(1 for key in waits if key[0] == k), "shared": len(shared), "unknown": unknown,
          "ms": (time.perf_counter() - t0) * 1e3}
    _Q["stats"][k] = st
    import logging
    import os

    (log or logging.getLogger(__name__).info)(
        "FORMHP-DEVORDER PF2B-QUEUES device=%s: %d driver stream(s) tried against the compute stream (handle %s) in %.0f ms -- %d stand beside it "
        "(the pool the hand-over stream and the receiver chains take theirs from), %d SHARE its hardware queue (handles %s; never used for a "
        "wait), %d not measurable. CUDA_DEVICE_MAX_CONNECTIONS=%s. %s=0 = a fresh driver stream a chain, as before (formhp-pf2b-queues-1128)"
        % (dev, tried, hex(h), st["ms"], st["proven"], len(shared), [hex(stream_handle(s)) for s in shared][:8], unknown,
           os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "unset"), QUEUE_PROBE_ENV))
    return st["proven"]


def pf2b_wait_stream(device: Any, name: str) -> Any:
    """formhp-pf2b-queues-1128 (319): the stream ``name`` WAITS on (a receiver chain's, the hand-over's) -- the process's one of that name,
    taken out of the streams proven beside the compute stream (:func:`pf2b_prove_wait_streams`). Nothing proven (the switch off, a CPU
    build, the probe not run yet, the pool used up): a named driver stream as (317) made it, said once per device."""
    dev = torch.device(device) if isinstance(device, (str, int)) else device
    k = _dev_key(dev)
    key = (k, str(name))
    s = _Q["waits"].get(key)
    if s is not None:
        return s
    pool = _Q["proven"].get(k) or []
    if queue_probe_on() and pool:
        s = pool.pop(0)
    else:
        s = pf2b_stream(dev, "wait:" + str(name))
        if queue_probe_on() and k in _Q["compute"] and not _Q["said"].get(k):
            _Q["said"][k] = True
            import logging

            logging.getLogger(__name__).info("FORMHP-DEVORDER PF2B-QUEUES device=%s: no proven stream left for '%s' -- an unmeasured driver "
                                             "stream serves (it may share the compute stream's hardware queue)", dev, name)
    if isinstance(dev, torch.device):                          # (a test's stand-in device is never kept)
        _Q["waits"][key] = s
    return s


def queue_proven(device: Any) -> bool:
    """(319) was ``device`` proven (is there a compute stream its wait streams were measured against)?"""
    return _dev_key(torch.device(device) if isinstance(device, (str, int)) else device) in _Q["compute"]


def queue_stats(device: Any) -> dict:
    """(319) what the last proving of ``device`` found ({} before one): tried / proven / shared / unknown / ms."""
    return dict(_Q["stats"].get(_dev_key(torch.device(device) if isinstance(device, (str, int)) else device), {}))


class DevOrderChain:
    """One stream's ordered links of a round (a window's collect, a stage's inbox). Not thread-safe: one issuing thread."""

    def __init__(self, *, device: Optional[torch.device] = None, stream: Optional[Any] = None, flush: bool = True, mode: str = "auto",
                 timeout_s: float = _pf.SWAIT_DEFAULT_TIMEOUT_S, name: str = "devorder"):
        self.cuda = device is not None and torch.device(device).type == "cuda"
        self.kind = "cuda" if self.cuda else "cpu"
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        # review se5-fix-1108: a stream of its own (not a torch pool stream that may alias the forward / a route / another chain), and the
        # device's release stream created NOW (an abort must not create one -- see own_stream)
        self.stream = stream if stream is not None else (own_stream(self.device) if self.cuda else None)
        self.release = release_stream(self.device) if self.cuda else None
        self.flush, self.mode, self.timeout_s, self.name = bool(flush), mode, float(timeout_s), name
        # the spin kernel's timeout word: pinned host memory (the host reads it without a sync); 0 = fine
        # capgate-1109: a chain is built lazily at the first round of a seat / link (exchange._dc_chain, pf2b exec / stagesvc), i.e. on a serving thread -- a
        # pinned word is a cudaHostAlloc on a cache miss, capture-unsafe beside another thread's recording; once per chain, never per round (begin() zeroes it)
        from flliper.srt.formhp_capture_gate import gated_pin_if

        self.status = gated_pin_if(self.cuda, torch.zeros, 2, dtype=torch.int32, what="devorder.chain.status")
        self.links: List[Link] = []
        self.t_start: Optional[torch.cuda.Event] = None
        self.modes: dict = {}

    # ----- building ------------------------------------------------------------------------------------------------------------------
    def begin(self) -> None:
        """Start a round: forget the links, a timing event as the arrivals' zero."""
        self.links = []
        self.status.zero_()
        if self.cuda:
            self.t_start = torch.cuda.Event(enable_timing=True)
            self.t_start.record(self.stream)

    def depends_on(self, stream: Any) -> None:
        """The chain's stream runs what is queued next only after everything queued on ``stream`` so far (e.g. the host tier that wrote the
        accumulator the land adds into)."""
        if self.cuda and stream is not None and stream is not self.stream:
            self.stream.wait_stream(stream)

    def link(self, flag: Word, want: int, *, land: Optional[Callable[[], Any]] = None,
             credit: Union[None, Tuple[Union[Word, RawWord], int], Callable[[], Any]] = None, peer: Optional[int] = None, label: str = "") -> Optional[Link]:
        """Queue WAIT(flag >= want) -> land() -> CREDIT on the chain's stream. ``credit`` = ``(word, value)`` (a raw stream write) or a
        callable run with the chain's stream current (a route's own stream-ordered flag writer, e.g. the exchange transport's set_flag
        that waits for the current stream -- the BAR1 put ring with its read-back fence, the host-staged stream flag). Returns the link, or
        None when the stream ops are not available or refused (nothing was queued: the caller runs its host path for this link)."""
        if not available(self.kind):
            return None
        ln = Link(flag=flag, want=int(want), peer=peer, label=label)
        if self.cuda:
            with torch.cuda.stream(self.stream):
                got = _pf.stream_wait_u32(flag.addr, want, self.stream.cuda_stream, device=flag.device, flush=self.flush and flag.device,
                                          mode=self.mode, cuda_device=self.device.index if self.device.index is not None else -1,
                                          timeout_s=self.timeout_s, status_addr=self.status.data_ptr())
                if got is None:
                    return None
                ln.mode = got[0]
                ln.arrival = torch.cuda.Event(enable_timing=True)
                ln.arrival.record(self.stream)
                if land is not None:
                    land()
                if callable(credit):
                    credit()
                elif credit is not None:
                    w, v = credit
                    if _pf.stream_write_u32(w.addr, v, self.stream.cuda_stream, device=w.device,
                                            cuda_device=self.device.index if self.device.index is not None else -1) is None:
                        raise RuntimeError(f"FORMHP-DEVORDER {self.name}: credit write refused after the wait was queued ({label})")
                ln.done = torch.cuda.Event()
                ln.done.record(self.stream)
        else:
            got = _pf.stream_wait_u32(flag.addr, want, None, device=False, kind="cpu", timeout_s=self.timeout_s,
                                      status_addr=self.status.data_ptr())
            if got is None:
                return None
            ln.mode = got[0]
            if int(self.status[0]) != 0:
                raise DevOrderTimeout(f"FORMHP-DEVORDER {self.name}: {label} not in after {self.timeout_s:.1f} s")
            if land is not None:
                land()
            if callable(credit):
                credit()
            elif credit is not None:
                w, v = credit
                if _pf.stream_write_u32(w.addr, v, None, device=False, kind="cpu") is None:
                    raise RuntimeError(f"FORMHP-DEVORDER {self.name}: credit write refused ({label})")
        self.modes[ln.mode] = self.modes.get(ln.mode, 0) + 1
        self.links.append(ln)
        return ln

    def handoff(self, stream: Any) -> None:
        """HANDOFF within a process: ``stream`` (e.g. the compute stream with the next layer) waits for everything the chain queued so far."""
        if self.cuda and stream is not None and stream is not self.stream:
            stream.wait_stream(self.stream)

    # ----- the round's end ---------------------------------------------------------------------------------------------------------
    def watch(self, *, live: Optional[Callable[[int], Optional[str]]] = None, deadline_s: float = 10.0,
              check_every_s: float = 0.25) -> None:
        """Block until every link of the round ran -- :func:`watch_all` over this one chain."""
        watch_all([self], live=live, deadline_s=deadline_s, check_every_s=check_every_s)

    def pending(self) -> List[Link]:
        """The links whose done event has not fired (in queue order; a stream runs them in this order)."""
        return [ln for ln in self.links if ln.done is not None and not ln.done.query()]

    def release_pending(self, *, timeout_s: float = 5.0) -> int:
        """Write every not-yet-satisfied wait's word from the host so the stream runs dry (the abort path). Device words go through the
        chain's own high-priority release stream (never a pool stream: it could be the stream that waits), queued together and waited for
        with a bound -- a release that does not land within ``timeout_s`` is reported by the caller (the streams did not drain), it never
        blocks the abort. Returns how many words were released."""
        n = 0
        last = None
        for ln in self.links:
            if ln.done is not None and not ln.done.query() and not ln.released:
                ev = _pf.release_u32(ln.flag.view, ln.want, stream=self.release, wait=False)
                last = ev if ev is not None else last
                ln.released = True
                n += 1
        if last is not None:
            t_end = time.monotonic() + timeout_s
            while not last.query() and time.monotonic() < t_end:
                time.sleep(0.001)
        return n

    def arrivals_ms(self) -> List[Tuple[Optional[int], str, float]]:
        """After :meth:`watch`: per link (peer, label, ms from :meth:`begin` until its wait ended ON THE CARD) -- the seat's arrival as the card
        saw it (the stream may have reached the wait late: then it is the stream's arrival, an upper bound of the peer's)."""
        if not self.cuda or self.t_start is None:
            return []
        return [(ln.peer, ln.label, float(self.t_start.elapsed_time(ln.arrival))) for ln in self.links if ln.arrival is not None]


class _Scan:
    """Review se5-fix-1108: one look over ALL chains of a round -- each chain's first unfinished link (a cursor; a stream runs its links
    in order), the liveness of every peer with an unfinished link, and the PROGRESS deadline (no link of any chain finished for
    ``deadline_s`` while one is pending). The first fault is kept; from then on every tick releases what is pending on every chain (links
    queued after the fault included), so a host thread blocked anywhere on the card -- not only at the round's end -- gets free.

    formhp-quiet-1224: long before the deadline it SAYS that nobody answers: after ``FLLIPER_FORMHP_PEER_QUIET_S`` (10 s; 0 = never), then each time the silence has doubled, with every partner that owes
    an answer, the first one it owes and how many; and how long it was, should the answer come after all. Nothing ends by it."""

    def __init__(self, live: Optional[Callable[[int], Optional[str]]], deadline_s: float, what: Optional[Callable[[], str]] = None):
        self.live, self.deadline_s, self.what = live, float(deadline_s), what
        self.quiet_s = quiet_s()
        self.say_at, self.said = self.quiet_s, False
        self.cursor: dict = {}
        self.t_prog = time.monotonic()
        self.fault: Optional[Tuple[Optional[int], str]] = None
        self.released = 0

    def tick(self, chains: "List[DevOrderChain]") -> None:
        if self.fault is not None:
            self.released += sum(c.release_pending(timeout_s=0.5) for c in chains)
            return
        now = time.monotonic()
        moved, heads, pend_peers = False, [], []
        for c in chains:
            lst = c.links
            prev, j = self.cursor.get(id(c), (None, 0))
            if prev is not lst:
                j = 0
            j0 = j
            while j < len(lst) and (lst[j].done is None or lst[j].done.query()):
                j += 1
            self.cursor[id(c)] = (lst, j)
            moved = moved or j != j0
            if j < len(lst):
                heads.append(lst[j])
                for ln in lst[j:]:
                    if ln.peer is not None and ln.peer not in pend_peers:
                        pend_peers.append(ln.peer)
        if moved or not heads:
            if self.said:
                logger.warning("%s QUIET over: a partner answered after %.1f s%s", QUIET_MARK, now - self.t_prog, self._pass())
                self.say_at, self.said = self.quiet_s, False
            self.t_prog = now
            if not heads:
                return
        elif 0.0 < self.say_at <= now - self.t_prog:
            self._say(now - self.t_prog, chains)
        if self.live is not None:
            for p in pend_peers:
                g = self.live(p)
                if g is not None:
                    self.fault = (p, f"gone ({g})")
                    break
        if self.fault is None and now - self.t_prog >= self.deadline_s:
            self.fault = (heads[0].peer, f"silent: no link of {len(chains)} chain(s) finished for {self.deadline_s:.1f} s")
        if self.fault is not None:
            self.released += sum(c.release_pending() for c in chains)

    def _pass(self) -> str:
        try:
            return f" ({self.what()})" if self.what is not None else ""
        except Exception:  # noqa: BLE001 -- the line goes out without it
            return ""

    def _say(self, quiet: float, chains: "List[DevOrderChain]") -> None:
        self.say_at, self.said = max(2.0 * quiet, 2.0 * self.quiet_s), True
        owes: dict = {}
        for c in chains:
            _lst, j = self.cursor.get(id(c), (None, 0))
            for ln in c.links[j:]:
                if ln.done is not None and not ln.done.query():
                    owes.setdefault(ln.peer, []).append(ln.label)
        logger.warning("%s no card has answered for %.1f s%s: %s -- the pass ends by name after %.0f s without an answer", QUIET_MARK, quiet, self._pass(),
                       "; ".join(f"TP{p} owes {len(v)}, first layer:piece:seat {v[0]}" for p, v in sorted(owes.items(), key=lambda x: str(x[0]))) or "nothing is owed any more", self.deadline_s)


QUIET_MARK = "FORMHP-PARTNER-QUIET"


def quiet_s() -> float:
    from flliper.srt.environ import envs

    try:
        return max(0.0, float(envs.FLLIPER_FORMHP_PEER_QUIET_S.get()))
    except Exception:  # noqa: BLE001 -- env layer not up (bare unit test)
        return 10.0


class DevOrderGuard:
    """Review se5-fix-1108: the round's watchdog for its WHOLE length (started with the round's first link, stopped at its end), not only
    while the round's end blocks: between them the host thread can block on the card elsewhere (a route stream's sync, an event of the
    compute stream) behind a chain that waits for a dead peer -- with no watchdog that was a hang without a line. ``chains()`` returns the
    round's chains (read every tick). The fault is raised by :func:`watch_all` at the round's end (``scan=guard.stop()``)."""

    def __init__(self, chains: Callable[[], "List[DevOrderChain]"], *, live: Optional[Callable[[int], Optional[str]]] = None,
                 deadline_s: float = 10.0, check_every_s: float = 0.25, name: str = "devorder", what: Optional[Callable[[], str]] = None):
        self.chains, self.check_every_s, self.name = chains, float(check_every_s), name
        self.scan = _Scan(live, deadline_s, what)
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None

    def start(self) -> "DevOrderGuard":
        def run() -> None:
            while not self._stop.wait(self.check_every_s):
                try:
                    self.scan.tick(self.chains())
                except Exception as exc:  # noqa: BLE001 -- a guard never dies silently: the round's end raises it
                    if self.scan.fault is None:
                        self.scan.fault = (None, f"the guard failed: {type(exc).__name__}: {exc}"[:300])

        self._th = threading.Thread(target=run, name=f"formhp-devorder-guard-{self.name}", daemon=True)
        self._th.start()
        return self

    def stop(self) -> "_Scan":
        self._stop.set()
        if self._th is not None:
            self._th.join(5.0)
        if self.scan.said and self.scan.fault is None:
            self.scan.tick(self.chains())     # the last answer came since the last look: the line that says how long it was
        return self.scan


def watch_all(chains: "List[DevOrderChain]", *, live: Optional[Callable[[int], Optional[str]]] = None, deadline_s: float = 10.0,
              check_every_s: float = 0.25, drain_s: float = 10.0, scan: Optional[_Scan] = None) -> None:
    """Review se5-fix-1108: the round's end over ALL chains at once. The chains are coupled (a chain's link can wait for the compute stream,
    which waits for every chain's earlier links), so a dead peer on ONE chain stalls the others: watched chain by chain, a live seat's chain
    watched first blocked on an event that only the dead seat's release could free -- and its own watchdog never looked at that seat (a
    hang without a line). Here a waiter thread blocks on every chain's last event (no poll of the card); this thread wakes every
    ``check_every_s`` and runs :class:`_Scan` (liveness of every peer with a pending link, progress deadline). ``scan`` = the round
    guard's (a fault it found during the round is raised here). On a fault every pending wait of EVERY chain is released and the call
    raises :class:`DevOrderAbort` -- also when the streams do not drain within ``drain_s`` (named in the reason). A spin-kernel timeout
    raises :class:`DevOrderTimeout`."""
    sc = scan if scan is not None else _Scan(live, deadline_s)
    t0 = time.monotonic()
    chains = [c for c in chains if c.links and c.links[-1].done is not None]
    if not chains:
        if sc.fault is not None:
            raise DevOrderAbort(sc.fault[0], f"{sc.fault[1]}; {sc.released} pending wait(s) released during the round", 0.0)
        return
    lasts = [c.links[-1].done for c in chains]
    done = threading.Event()
    err: List[BaseException] = []

    def waiter() -> None:
        try:
            for ev in lasts:
                ev.synchronize()
        except BaseException as exc:  # noqa: BLE001 -- handed to the watching thread
            err.append(exc)
        finally:
            done.set()

    th = threading.Thread(target=waiter, name="formhp-devorder-waiter", daemon=True)
    th.start()
    if sc.fault is None:
        while not done.wait(check_every_s):
            sc.tick(chains)
            if sc.fault is not None:
                break
    if sc.fault is not None:
        sc.released += sum(c.release_pending() for c in chains)
        drained = done.wait(drain_s)
        why = f"{sc.fault[1]}; {sc.released} pending wait(s) of {len(chains)} chain(s) released"
        if not drained:
            why += f" -- the streams did NOT drain within {drain_s:.0f} s after the release (a parked hardware queue?)"
        raise DevOrderAbort(sc.fault[0], why, time.monotonic() - t0)
    if err:
        raise err[0]
    for c in chains:
        if int(c.status[0]) != 0:
            raise DevOrderTimeout(f"FORMHP-DEVORDER {c.name}: a spin-kernel wait ran out of {c.timeout_s:.1f} s (the round is void)")
