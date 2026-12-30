# SPDX-License-Identifier: Apache-2.0
"""formhp-roundside-B1-1105: the Form B host's memory reads and cache trims leave the round path
(design rules §3c).

Two side jobs on the ``formhp_round_side.SideWorker`` interface (``register(name, tick_fn, apply_fn)``; ``tick_fn(state)`` runs on the side
thread and may sync, its result goes into a one-slot mailbox; ``apply_fn(result)`` runs at the round boundary in O(us) and never syncs):

* ``mem`` -- the side thread samples ``mem_get_info`` (driver free), the allocator's reserved / allocated bytes and, every
  ``SNAP_S``, the segment list (``memory_snapshot(include_traces=False)``, 2-7 ms on the scheduler thread at 230t/230cq). The round path reads
  the last sample: :func:`driver_free` / :func:`segments`.
* ``trim`` -- ``empty_cache`` (CACHE-TRIM: 78 in 2 minutes at 230cq, each one a cudaFree = device sync on the scheduler thread; the room
  give-back's ``empty_cache sync`` up to 244 ms) runs on the side thread, and only when it is still needed when the side thread looks
  (driver free under the line and the returnable cache still there). The round path only ASKS (:func:`request_trim`, O(1)).

Safety direction (1-GB corridor -- never under-book): a sample is used only while it is young (``MAX_AGE_S``) and no
VMM change happened since (:func:`invalidate`, called by ``TmsSpans.set_spans`` -- every arena / KV / GDN map and unmap); the driver-free value
handed out is the sample MINUS the allocator's reserved growth since the sample (``memory_reserved`` is a host counter, no driver call): never
above what the driver had at the sample less what torch took since. A stale / invalidated sample falls back to the direct read (counted).
A trim that the round path asked for is not counted as done until the side thread did it: the caller keeps planning with the bytes it has
(CHUNK-FIT's C1 then takes the unreachable cache out of avail -- its existing "no trim now" branch), the next decision sees the trim.

Without ``formhp_round_side`` (part A's frame not merged yet) a local stand-in with the same interface runs the jobs on one daemon thread;
its ``apply_ready`` is called at the existing scheduler hook (``boundary``).

Switches (default on): ``FLLIPER_FORMHP_SIDE_MEM`` (the reads), ``FLLIPER_FORMHP_SIDE_TRIM`` (the trims). 0 = the round path reads and trims
itself, as before. Lines: ``FORMHP-SIDE-MEM ON`` once, FEATURE-EFFECT ``side_mem`` (round-path ms saved, side job ms).

formhp-sidemem-segv-1108 (230v7t pid 826, 08.11., SIGSEGV with this job on top: ``_mem_tick`` -> ``memory_reserved`` ->
``memory_stats`` line 329 = ``collections.OrderedDict(result)``, i.e. AFTER ``torch._C._cuda_memoryStats`` had returned): the allocator
read itself is not what died -- ``DeviceCachingAllocator::getStats`` copies a POD of int64 counters under the allocator mutex, a race there
gives a wrong number, never a fault. What runs at that line in CPython 3.12 is the cyclic GC (3.12 collects at the eval breaker after a
CALL, no longer inside the allocation): ``memory_stats()`` builds ~40 nested dicts, flattens them into ~170 tuples, sorts them and builds an
OrderedDict -- some 200 GC-tracked objects per call, twice per tick (reserved, then allocated), so this side job was a regular trigger of
gen-0/1 passes, run on the side thread in the middle of the scheduler thread's forward. The reserved / allocated pair is therefore read
from ONE raw ``torch._C._cuda_memoryStats`` call (the nested dict only, no flatten / sort / OrderedDict -- the form of
``formhp_swap_cascade.alloc_cache_bytes``, formhp-memstat-1028), on the side thread (``_mem_tick``, ``_trim_do``) and on the round path's
``driver_free`` alike. Same numbers, about a fifth of the tracked objects, one C call instead of two. Switch ``FLLIPER_FORMHP_SIDE_MEM_LEAN``
(default on; 0 = the public ``memory_reserved`` / ``memory_allocated`` as before). Effect: FEATURE-EFFECT ``side_mem`` names the stats reads
per form and how many of them had a GC pass inside (``gc_in_read``, from ``gc.get_count()`` before / after -- no gc callback, no timer).

formhp-sidemem-events-1108 (everything on the event, never a cadence / poll; a Python side thread costs the GIL): the ``mem`` job
was registered with MEM_PERIOD_S = 50 ms (the side thread woke 20x/s for it, read 20x/s while a reader had asked within 2 s) and ``trim``
with 5 ms (floored to the worker's 20 ms: 50 wakes/s although every trim ask already kicks it). Both are EVENT-ONLY now
(``SideWorker.register(event_only=True)``): no period. What wakes ``mem`` are the readers' own events -- a round-path ``driver_free`` that
found no usable sample (the read of a pass start / lend / give-back / hold decision: direct, then a kick so the next read of the same
event window hits), a hit on a sample older than REFRESH_AHEAD_S (one kick per sample), a ``segments`` direct read (the side segment
list). ``trim`` wakes on ``request_trim``; a trim deferred beside a pdconc side read (that read's end has no event) is re-tried ONCE after
TRIM_RETRY_S (counted ``trim_retry``) -- the only delayed wake left. VMM changes (``invalidate``) only void the sample: reading there would
be a read nobody uses; the next reader's event reads. The published sample (``LAST.sample``, applied at the round boundary) is the host
mirror the round path reads. Switch ``FLLIPER_FORMHP_SIDE_MEM_EVENTS`` (default on; 0 = the old periods). FEATURE-EFFECT ``side_mem``:
side reads / wakes per minute and the kicks per source. The side reads and the trim take the capture gate's shared side
(``formhp_capture_gate.CAPTURE_GATE.foreign``): never beside another thread's stream capture, a read that met one waits for its end
(counted ``capture_waits``); switch ``FLLIPER_FORMHP_SIDE_MEM_CAPTURE_GATE`` (default on).

formhp-sidemem-events-fix-1108 (review of 5068505fd): (a) the deferred trim no longer re-tries every
TRIM_RETRY_S -- that retry re-armed itself for as long as the side read lasted (a 20/s poll); ``formhp_pdconc`` now calls
:func:`side_read_ended` at the read's end and that kicks the trim (counted ``kick_readend``). (b) a snapshot the SNAP_MIN_S throttle holds
back gets ONE kick at the throttle's end (``kick_snapwait``) -- the old period took it then, event-only nothing did and the next reader read
the list directly on the round path. (c) ``TmsSpans.set_spans`` invalidates a second time once the mapping is in (a side read during the
GIL-free map carried the new epoch and the free of before the map). (d) FEATURE-EFFECT adds ``trim_wakes_per_min``,
``worker_loops_per_min`` (all jobs of the side thread) and ``capture_overrun``.
"""
from __future__ import annotations

import contextlib
import gc
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-SIDE-MEM"
MIB = 1 << 20
#: a sample older than this is not used (the direct read instead)
MAX_AGE_S = 0.1
#: formhp-roundside-B3-1105 (230cv: side_job_ms 19795 in 60 s, the side thread at ~100 % CPU in top -- GIL taken from the scheduler
#: thread): the side thread works ON DEMAND only. The segment list is taken only after a round-path reader had to read it directly (a VMM
#: change / trim made the last one void, or there was none), at most every SNAP_MIN_S; it serves readers while younger than SNAP_MAX_AGE_S.
SNAP_S = 2.0
SNAP_MIN_S = 2.0
SNAP_MAX_AGE_S = 5.0
#: the driver-free sample: only while a reader asked within DEMAND_S, at most every MEM_PERIOD_S
MEM_PERIOD_S = 0.05
DEMAND_S = 2.0


#: formhp-roundside-B3-1105: the side jobs' CPU share of the window above which FEATURE-EFFECT names HARM (< 2 %)
SIDE_CPU_PCT_MAX = 2.0


def _switch(name: str, default: bool = True) -> bool:
    raw = str(os.environ.get(name, "1" if default else "0") or "").strip().lower()
    return raw not in ("0", "false", "off", "no")


def mem_on() -> bool:
    return _switch("FLLIPER_FORMHP_SIDE_MEM")


def trim_on() -> bool:
    return _switch("FLLIPER_FORMHP_SIDE_TRIM")


def events_on() -> bool:
    """formhp-sidemem-events-1108: the mem / trim side jobs run on events (kicks) only, never on a period (default on)."""
    return _switch("FLLIPER_FORMHP_SIDE_MEM_EVENTS")


#: formhp-sidemem-events-1108: a round-path hit on a sample older than this asks the side job for the next one (once per sample) -- the
#: refresh rides on the readers' own events, no timer
REFRESH_AHEAD_S = MEM_PERIOD_S


def capture_gate_on() -> bool:
    """formhp-sidemem-events-1108: the side reads / trims take the capture gate's shared side (default on)."""
    return _switch("FLLIPER_FORMHP_SIDE_MEM_CAPTURE_GATE")


def lean_on() -> bool:
    """formhp-sidemem-segv-1108: reserved / allocated from one raw ``_cuda_memoryStats`` call (default on)."""
    return _switch("FLLIPER_FORMHP_SIDE_MEM_LEAN")


# ---------------------------------------------------------------------------------------------------------------------------------------
# the state the round path reads (swapped whole by apply_fn: one attribute store)
# ---------------------------------------------------------------------------------------------------------------------------------------
class _Last:
    __slots__ = ("sample", "epoch", "stats", "want_t", "want_snap", "t_snap", "refresh_for", "snap_wait_for", "direct")

    def __init__(self) -> None:
        #: (t, free, total, reserved, allocated, epoch_at_read, segments or None, t_segments)
        self.sample: Optional[Tuple[float, int, int, int, int, int, Any, float]] = None
        #: bumped by every VMM change (invalidate); a sample read before the bump is no longer used
        self.epoch = 0
        #: nemochonk-1222: the segment list the round path read itself: (segments, alloc_stamp before the read, t, epoch)
        self.direct: Optional[Tuple[Any, Tuple[int, ...], float, int]] = None
        #: formhp-roundside-B3-1105: the last round-path read (demand) and a pending segment-list request
        self.want_t = -1e18
        self.want_snap = False
        self.t_snap = -1e18
        #: formhp-sidemem-events-1108: the sample a refresh-ahead kick was already sent for (one kick per sample)
        self.refresh_for: Any = None
        #: formhp-sidemem-events-fix-1108: the snapshot time (t_snap) a throttle-end kick was already armed for (one per deferral)
        self.snap_wait_for: Optional[float] = None
        self.stats: Dict[str, float] = {"hits": 0, "direct": 0, "stale": 0, "invalid": 0, "snap_hits": 0, "snap_direct": 0, "snap_same": 0,
                                        "side_cpu_ms": 0.0, "snaps_side": 0, "idle_ticks": 0,
                                        "saved_ms": 0.0, "side_ms": 0.0, "side_ticks": 0, "trims": 0, "trim_ms": 0.0,
                                        "trim_asked": 0, "trim_skipped": 0, "trim_mib": 0, "said": 0,
                                        # formhp-sidemem-segv-1108: allocator stats reads per form, and reads with a GC pass inside
                                        "reads_lean": 0, "reads_public": 0, "gc_in_read": 0, "gc_in_read_lean": 0,
                                        "gc_in_read_public": 0,
                                        # formhp-sidemem-events-1108: what woke the side jobs (no period any more)
                                        "kick_miss": 0, "kick_refresh": 0, "kick_snap": 0, "kick_retry": 0, "kick_failed": 0,
                                        "trim_retry": 0,
                                        # formhp-sidemem-events-fix-1108: a deferred snapshot woken at its throttle's end, a deferred trim
                                        # woken by the side read's end; trim job wakes; the side worker's loops (all jobs); gate overruns
                                        "kick_snapwait": 0, "kick_readend": 0, "trim_ticks": 0, "worker_loops": 0,
                                        "capture_overrun": 0,
                                        # formhp-sidemem-events-1108: side reads under the capture gate, and those that waited for a capture
                                        "gated_reads": 0, "capture_waits": 0, "capture_wait_ms": 0.0, "gate_missing": 0}


LAST = _Last()
#: the trim the round path asked for: (t, force, min_return_bytes, why) -- one slot, the newest wins
_TRIM_ASK: List[Optional[Tuple[float, bool, int, str]]] = [None]
#: formhp-sidemem-events-fix-1108: a trim is deferred beside a pdconc side read -- the read's end (side_read_ended) kicks it
_TRIM_DEFERRED: List[bool] = [False]


def side_read_ended() -> None:
    """formhp-sidemem-events-fix-1108 (review of 5068505fd): ``formhp_pdconc`` calls this when a side read ended. A trim deferred beside it
    runs NOW (the event), instead of a 50-ms retry that re-armed itself for as long as the read lasted (20 looks/s, each with a driver and an
    allocator read). O(1), any thread; a spurious kick finds no ask and does nothing."""
    if _TRIM_DEFERRED[0]:
        _TRIM_DEFERRED[0] = False
        _kick("trim", "readend")
#: measured direct-read costs on the round path (us), used for the saved-ms estimate (seeded, replaced by the first measured value)
_COST_US = {"mem": 40.0, "snap": 3500.0}


def invalidate(why: str = "") -> None:
    """A VMM change (arena / KV / GDN map or unmap) or a trim happened: no earlier sample is handed out any more. O(1), any thread."""
    LAST.epoch += 1


def _kick(job: str, src: str, after_s: Optional[float] = None) -> None:
    """formhp-sidemem-events-1108: wake a side job on THIS event (counted per source). No-op with the switch off (the jobs then poll on their
    old periods) or without a worker that can be kicked (the local stand-in polls). O(1): a flag and an Event.set on the worker."""
    if not events_on():
        return
    w = _W["w"]
    k = getattr(w, "kick", None) if w is not None else None
    if k is None:
        return
    try:
        if after_s is None:
            k(job)
        else:
            k(job, after_s=after_s)
        LAST.stats["kick_" + src] += 1
    except Exception:  # noqa: BLE001 -- a worker without the one-shot form: never an immediate re-kick (that would spin), counted
        LAST.stats["kick_failed"] += 1


@contextlib.contextmanager
def _capture_side(what: str):
    """formhp-sidemem-events-1108 (formhp_side_mem read without capture protection): the side
    job's CUDA reads / trim run on the capture gate's SHARED side (formhp_capture_gate.CAPTURE_GATE.foreign) -- never beside another thread's
    stream capture. Outside a capture: one uncontended lock. During one: the read waits for its END (the gate's notify on release -- an
    event, no poll; bounded by the gate's reader bound, an overrun is the gate's own counter), counted as ``capture_waits`` / ms."""
    if not capture_gate_on():
        yield
        return
    try:
        from flliper.srt.formhp_capture_gate import CAPTURE_GATE as g
    except Exception:  # noqa: BLE001 -- no gate module: as before, counted
        LAST.stats["gate_missing"] += 1
        yield
        return
    busy = bool(g.capture_active() or getattr(g, "_writers_waiting", 0))
    ov0 = int(getattr(g, "counters", {}).get("overrun", 0)) if busy else 0
    t0 = time.perf_counter()
    with g.foreign(what):
        st = LAST.stats
        st["gated_reads"] += 1
        if busy:
            st["capture_waits"] += 1
            st["capture_wait_ms"] += (time.perf_counter() - t0) * 1e3
            # formhp-sidemem-events-fix-1108: the gate's reader bound ran out -- this side read runs beside the capture (named, counted)
            if int(getattr(g, "counters", {}).get("overrun", 0)) > ov0 and g.capture_active():
                st["capture_overrun"] += 1
        yield


def _torch():
    import torch

    return torch


def _gc_gens() -> Tuple[int, int]:
    """The gen-1 / gen-2 counts: a gen-0 pass bumps gen 1, a gen-1 pass bumps gen 2 -- either changing across a read = a pass ran inside."""
    c = gc.get_count()
    return int(c[1]), int(c[2])


def _res_alloc(torch: Any, need_alloc: bool = True) -> Tuple[int, int]:
    """formhp-sidemem-segv-1108: ``(reserved, allocated)`` bytes of the current card. Lean (default): ONE raw ``_cuda_memoryStats`` call,
    read from its nested dict -- the same counters ``memory_reserved`` / ``memory_allocated`` return, without their flatten + sort +
    OrderedDict (~200 GC-tracked objects per public call, the GC pass of 230v7t ran at that line). Without the raw reader (or switched off):
    the public readers (``need_alloc=False`` reads only reserved; allocated is then 0). Counts the form and whether a GC pass ran inside."""
    g0 = _gc_gens()
    lean = False
    res = alloc = 0
    if lean_on():
        try:
            st = torch._C._cuda_memoryStats(int(torch.cuda.current_device()))
            res, alloc = int(st["reserved_bytes"]["all"]["current"]), int(st["allocated_bytes"]["all"]["current"])
            lean = True
        except Exception:  # noqa: BLE001 -- a torch without the raw reader: the public readers below
            lean = False
    if not lean:
        res = int(torch.cuda.memory_reserved())
        alloc = int(torch.cuda.memory_allocated()) if need_alloc else 0
    st_ = LAST.stats
    form = "lean" if lean else "public"
    st_["reads_" + form] += 1
    if _gc_gens() != g0:
        st_["gc_in_read"] += 1
        st_["gc_in_read_" + form] += 1
    return res, alloc


def raw_counters(torch: Any = None) -> Optional[Dict[str, Any]]:
    """qwen-1224: torch's statistics of the current card as C++ hands them over (``[statistic][pool][current | peak | ..]``), one call for as many of them as the caller wants. ``memory_allocated``,
    ``memory_reserved``, ``max_memory_allocated`` and ``memory_stats`` each flatten and sort the whole table in Python for the one figure they return: 0.12 ms a call on the serving host (24.12.2026, 96 calls in a
    pass of 200 rows: 11.7 of its 225 ms). None = a stand-in torch, no card, no raw reader, or switched off (:func:`lean_on`): ask the public readers."""
    if not lean_on():
        return None
    try:
        t = torch or _torch()
        return t._C._cuda_memoryStats(int(t.cuda.current_device()))
    except Exception:  # noqa: BLE001 -- the public readers then
        return None


def stamp_on() -> bool:
    """nemochonk-1222 ``FLLIPER_FORMHP_ALLOC_STAMP`` (default on): a segment list is read again only when the allocator did something since."""
    return _switch("FLLIPER_FORMHP_ALLOC_STAMP")


#: what :func:`alloc_stamp` counts: (torch's statistic, its pool)
STAMP_OF = (("allocation", "large_pool"), ("active", "large_pool"), ("allocated_bytes", "large_pool"), ("segment", "all"), ("reserved_bytes", "all"))


#: where such a stamp has the bytes torch has handed back to the driver so far
_RETURNED = 3 * STAMP_OF.index(("reserved_bytes", "all")) + 1


def returned_bytes(torch: Any = None) -> Optional[int]:
    """ds41-1227: the bytes torch has handed back to the driver so far (the count only goes up). A segment list, and whatever was counted from one, names memory that is gone once it has moved on: the pass pool that was
    dropped a moment ago stood in a list of five seconds ago, nobody kept it any more, so its 3 000 free bytes counted as the graph pools' (start 43, 27.12.). None = no raw reader."""
    try:
        return int(raw_counters(torch)["reserved_bytes"]["all"]["freed"])
    except (KeyError, TypeError, ValueError):
        return None


def alloc_stamp(torch: Any = None) -> Optional[Tuple[int, ...]]:
    """nemochonk-1222: the caching allocator's event counters. Equal at two moments = between them no block of the LARGE pool (above 1 MiB) was handed out,
    given back or left its stream's pending list, and no segment of either pool was made, grown, shrunk or released -- the segment list is the SAME list
    but for how the small pool's segments are divided, however long ago it was read (all counters only ever count up; the byte totals beside them catch a
    counter somebody reset). The small pool's blocks are left out on purpose: c11 (22.12.) took the walk while idle 110 times and found it current 0 times --
    a request's arrival alone allocates a few KiB -- while its whole reserved size, the most such a list can be off, is some tens of MiB, and a list up to 5 s
    old was good enough whatever had moved. One raw stats call against the walk of every block (5.6 ms, mean of 404 walks in one boot). None = no raw
    reader (or switched off): then nothing is ever called the same. Take it BEFORE the walk: what another thread allocates meanwhile makes the next
    comparison unequal, never falsely equal."""
    if not stamp_on():
        return None
    try:
        torch = torch or _torch()
        st = torch._C._cuda_memoryStats(int(torch.cuda.current_device()))
        out = []
        for k, pool in STAMP_OF:
            v = st[k][pool]
            out += [int(v["allocated"]), int(v["freed"]), int(v["current"])]
        return tuple(out)
    except Exception:  # noqa: BLE001 -- a torch without the raw reader / its keys
        return None


def _direct_free(torch: Any) -> Tuple[int, int]:
    t0 = time.perf_counter()
    free, total = torch.cuda.mem_get_info()
    _COST_US["mem"] = 0.8 * _COST_US["mem"] + 0.2 * (time.perf_counter() - t0) * 1e6
    return int(free), int(total)


def driver_free(torch: Any = None) -> Tuple[int, int]:
    """``(free, total)`` of the driver for the round path. The side sample (young, no VMM change since) less the allocator's reserved
    growth since it was read -- never more than the driver had then minus what torch took; else the direct ``mem_get_info`` (counted)."""
    torch = torch or _torch()
    st = LAST.stats
    s = LAST.sample
    LAST.want_t = time.monotonic()  # formhp-roundside-B3-1105: demand -- the side job samples only while readers read
    if mem_on() and s is not None:
        if s[5] != LAST.epoch:
            st["invalid"] += 1
        elif time.monotonic() - s[0] > MAX_AGE_S:
            st["stale"] += 1
        else:
            grown = max(0, _res_alloc(torch, need_alloc=False)[0] - int(s[3]))
            st["hits"] += 1
            st["saved_ms"] += _COST_US["mem"] / 1e3
            if time.monotonic() - s[0] > REFRESH_AHEAD_S and LAST.refresh_for is not s:
                LAST.refresh_for = s   # formhp-sidemem-events-1108: this reader's event asks for the next sample, once per sample
                _kick("mem", "refresh")
            return max(0, int(s[1]) - grown), int(s[2])
    st["direct"] += 1
    out = _direct_free(torch)
    if mem_on():
        _kick("mem", "miss")   # formhp-sidemem-events-1108: the next read of this event window finds a side sample
    return out


def last_snapshot_t(how: str = "side") -> Optional[float]:
    """formhp-smallgraph-1108 review A4: the monotonic time the side snapshot ``segments`` hands out was taken (None = none)."""
    s, d = LAST.sample, LAST.direct
    try:
        if how in ("same", "kept"):
            return None if d is None else float(d[2])   # nemochonk-1222: the list the round path read itself
        return None if s is None or s[7] is None else float(s[7])
    except Exception:  # noqa: BLE001
        return None


def segments(torch: Any = None, max_age_s: Optional[float] = None) -> Tuple[Any, str]:
    """nemochonk-1222: the list read last while the allocator did nothing since (:func:`alloc_stamp`), whatever its age (how = same); else
    the allocator's segment list for the round path: the side snapshot while young (``max_age_s``, default SNAP_MAX_AGE_S) and no VMM
    change / trim since, or the directly read one under the same rule (how = kept), else the direct ``formhp_chunk_fit._segments_snapshot_
    direct`` (counted). Returns ``(segments, how)``, how in same / side / kept / fast / full."""
    s = LAST.sample
    st = LAST.stats
    age = SNAP_MAX_AGE_S if max_age_s is None else float(max_age_s)
    stamp = alloc_stamp(torch)
    d = LAST.direct
    if stamp is not None and d is not None and d[1] == stamp:
        st["snap_same"] += 1
        st["saved_ms"] += _COST_US["snap"] / 1e3
        LAST.direct = (d[0], d[1], time.monotonic(), LAST.epoch)   # nothing happened since: the list is as good as one read now
        return d[0], "same"
    if mem_on() and s is not None and s[6] is not None and s[5] == LAST.epoch and time.monotonic() - s[7] <= age:
        st["snap_hits"] += 1
        st["saved_ms"] += _COST_US["snap"] / 1e3
        return s[6], "side"
    if stamp is not None and d is not None and mem_on() and d[3] == LAST.epoch and time.monotonic() - d[2] <= age and d[1][_RETURNED:_RETURNED + 1] == stamp[_RETURNED:_RETURNED + 1]:
        st["snap_hits"] += 1
        st["saved_ms"] += _COST_US["snap"] / 1e3
        return d[0], "kept"   # the list the round path read itself, as young as a side list may be, and nothing in it has gone back to the driver since
    st["snap_direct"] += 1
    LAST.want_t = time.monotonic()
    if stamp is None:
        LAST.want_snap = True  # formhp-roundside-B3-1105: the next segment list is taken on the side (on demand, throttled)
        if mem_on():
            _kick("mem", "snap")   # formhp-sidemem-events-1108: on this event, not at the next poll
    from flliper.srt import formhp_chunk_fit as cf

    t0 = time.perf_counter()
    segs, how = cf._segments_snapshot_direct()
    _COST_US["snap"] = 0.8 * _COST_US["snap"] + 0.2 * (time.perf_counter() - t0) * 1e6
    if stamp is not None:
        # nemochonk-1222: this list serves the next readers itself -- before, the side thread walked the same blocks once more right now, its 3-5 ms
        # of GIL in the middle of the pass this decision starts
        LAST.direct = (segs, stamp, time.monotonic(), LAST.epoch)
    return segs, how


def request_trim(why: str, force: bool = False, min_return_bytes: int = 256 * MIB) -> bool:
    """The round path asks for a cache trim instead of running ``empty_cache`` itself (O(1)). Returns True when the side job took the
    request (switch on and a side worker running), False = the caller trims itself as before."""
    if not (trim_on() and _worker_running()):
        return False
    _TRIM_ASK[0] = (time.monotonic(), bool(force), int(min_return_bytes), str(why))
    LAST.stats["trim_asked"] += 1
    try:  # formhp-roundside-ondemand-1105 (part A): the worker no longer polls every 5 ms -- the ask wakes the trim job now
        from flliper.srt import formhp_round_side as _rs

        _rs.kick("trim")
    except Exception:  # noqa: BLE001 -- the job's own period finds the ask
        pass
    return True


# ---------------------------------------------------------------------------------------------------------------------------------------
# the side jobs
# ---------------------------------------------------------------------------------------------------------------------------------------
def _mem_tick(state: Any) -> Optional[Tuple[float, int, int, int, int, int, Any, float]]:
    """Side thread, ON DEMAND (formhp-roundside-B3-1105): a driver-free sample only while a round-path reader asked within DEMAND_S and the
    current one is older than MEM_PERIOD_S or void; the segment list only when a reader had to read it directly (``want_snap``), at most every
    SNAP_MIN_S. Nothing else -- part A's worker wakes every few ms and at every boundary, an idle tick costs two clock reads. The thread
    CPU time of every working tick is counted (``side_cpu_ms``: the GIL this job takes from the scheduler thread, FE ``side_mem``)."""
    now = time.monotonic()
    prev0 = LAST.sample
    young = prev0 is not None and prev0[5] == LAST.epoch and now - prev0[0] < MEM_PERIOD_S
    snap_due = LAST.want_snap and now - LAST.t_snap >= SNAP_MIN_S
    if LAST.want_snap and not snap_due and LAST.snap_wait_for != LAST.t_snap:
        # formhp-sidemem-events-fix-1108 (review of 5068505fd): a snapshot a reader asked for but the SNAP_MIN_S throttle holds back. The old
        # 50-ms period took it the moment the throttle ended; event-only, nothing woke it again and the NEXT reader read the list directly on
        # the round path (2-7 ms). One kick at the throttle's end, once per deferral -- the end of the hold, not a period.
        LAST.snap_wait_for = LAST.t_snap
        _kick("mem", "snapwait", after_s=max(0.0, LAST.t_snap + SNAP_MIN_S - now))
    if (now - LAST.want_t > DEMAND_S or young) and not snap_due:
        LAST.stats["idle_ticks"] += 1
        return None
    with _capture_side("side-mem read"):  # formhp-sidemem-events-1108: never beside another thread's capture
        return _mem_read(now, snap_due)


def _mem_read(now: float, snap_due: bool) -> Tuple[float, int, int, int, int, int, Any, float]:
    """The side read itself (driver free, reserved / allocated, the segment list when due) -- under the capture gate (``_mem_tick``)."""
    c0 = time.thread_time()
    t0 = time.perf_counter()
    torch = _torch()
    ep = LAST.epoch
    free, total = torch.cuda.mem_get_info()
    res, alloc = _res_alloc(torch)  # formhp-sidemem-segv-1108: one raw stats call, not two memory_stats() flattens
    prev = LAST.sample
    segs, t_segs = (prev[6], prev[7]) if (prev is not None and prev[5] == ep) else (None, -1e18)
    if snap_due:
        from flliper.srt import formhp_chunk_fit as cf

        segs, _how = cf._segments_snapshot_direct()
        t_segs = time.monotonic()
        LAST.t_snap = t_segs
        LAST.want_snap = False
        LAST.stats["snaps_side"] += 1
    LAST.stats["side_ms"] += (time.perf_counter() - t0) * 1e3
    LAST.stats["side_cpu_ms"] += (time.thread_time() - c0) * 1e3
    LAST.stats["side_ticks"] += 1
    return (now, int(free), int(total), res, alloc, ep, segs, t_segs)


def _mem_apply(result: Any) -> None:
    """Round boundary: the new sample replaces the old one (one store)."""
    if result is not None:
        LAST.sample = result


def _trim_tick(state: Any) -> Optional[Dict[str, Any]]:
    """Side thread: the trim the round path asked for -- re-checked on fresh figures (driver free under the line, or forced; the
    returnable general cache still >= the minimum), then ``empty_cache`` (the capture gate's shared side: never inside a capture)."""
    LAST.stats["trim_ticks"] += 1   # formhp-sidemem-events-fix-1108: every wake of the trim job (the before/after wake count)
    ask = _TRIM_ASK[0]
    if ask is None:
        return None
    _TRIM_ASK[0] = None
    t_ask, force, min_ret, why = ask
    c0 = time.thread_time()
    try:
        with _capture_side("side-mem trim"):  # formhp-sidemem-events-1108: the reads AND the empty_cache outside any capture
            return _trim_do(ask, t_ask, force, min_ret, why)
    finally:
        LAST.stats["side_cpu_ms"] += (time.thread_time() - c0) * 1e3


def _trim_do(ask: Any, t_ask: float, force: bool, min_ret: int, why: str) -> Optional[Dict[str, Any]]:
    torch = _torch()
    from flliper.srt import formhp_chunk_fit as cf

    free, _tot = torch.cuda.mem_get_info()
    _res, _alloc = _res_alloc(torch)  # formhp-sidemem-segv-1108: one raw stats call
    cache = int(_res) - int(_alloc)
    if (not force and int(free) >= cf.cache_trim_line_bytes()) or cache < int(min_ret):
        LAST.stats["trim_skipped"] += 1
        return {"skipped": why}
    try:
        from flliper.srt import formhp_pdconc as _pdc

        # formhp-sidemem-events-fix-1108: the flag goes up BEFORE the look -- a read that ends after it finds the flag and kicks (a read that
        # ends between flag and look only causes one spurious kick, which finds no ask); deferred, the trim waits for the read's END
        # (side_read_ended, called by formhp_pdconc), no timer
        _TRIM_DEFERRED[0] = True
        if _pdc.side_read_active():
            if _TRIM_ASK[0] is None:
                _TRIM_ASK[0] = ask  # asked again at the read's end: never beside a side read (a newer ask is kept)
            LAST.stats["trim_retry"] += 1
            if not events_on():
                _TRIM_DEFERRED[0] = False   # the old periods find the ask on their own
            return None
        _TRIM_DEFERRED[0] = False
    except Exception:  # noqa: BLE001 -- no side module: no side read
        pass
    from flliper.srt.formhp_blocking_sync import nothing_owed

    if not nothing_owed():                       # (as beside a side read; who still needs the bytes asks again)
        LAST.stats["trim_skipped"] += 1
        return {"skipped": why}
    t0 = time.perf_counter()
    torch.cuda.empty_cache()
    ms = (time.perf_counter() - t0) * 1e3
    invalidate("trim")
    free2, _ = torch.cuda.mem_get_info()
    return {"why": why, "force": force, "ms": ms, "free0": int(free), "free1": int(free2), "cache0": int(cache),
            "wait_ms": (time.monotonic() - t_ask) * 1e3}


def _trim_apply(result: Any) -> None:
    if not result or "ms" not in result:
        return
    st = LAST.stats
    st["trims"] += 1
    st["trim_ms"] += float(result["ms"])
    st["trim_mib"] += max(0, int(result["free1"]) - int(result["free0"])) // MIB
    try:
        from flliper.srt import formhp_chunk_fit as cf

        cf.CACHE_TRIM["n"] += 1
        cf.CACHE_TRIM["mib"] += max(0, int(result["free1"]) - int(result["free0"])) // MIB
        cf.CACHE_TRIM["t"] = time.monotonic()
    except Exception:  # noqa: BLE001
        pass
    if st["trims"] <= 4 or int(st["trims"]) % 64 == 0:
        logger.info("FORMHP-CACHE-TRIM side: driver free %d -> %d MiB, cache %d MiB, empty_cache %.1f ms on the side thread (asked %.1f ms "
                    "before, cause=%s%s); trims=%d returned=%d MiB, skipped (no longer needed)=%d (formhp-roundside-B1-1105, "
                    "FLLIPER_FORMHP_SIDE_TRIM=0 = on the round path)", int(result["free0"]) // MIB, int(result["free1"]) // MIB,
                    int(result["cache0"]) // MIB, float(result["ms"]), float(result["wait_ms"]), result["why"],
                    ", forced" if result["force"] else "", int(st["trims"]), int(st["trim_mib"]), int(st["trim_skipped"]))


# ---------------------------------------------------------------------------------------------------------------------------------------
# the worker: part A's formhp_round_side.SideWorker, else a local stand-in of exactly that interface
# ---------------------------------------------------------------------------------------------------------------------------------------
class LocalSideWorker:
    """Stand-in for ``formhp_round_side.SideWorker`` until part A's frame lands: ``register(name, tick_fn, apply_fn, period_s)``,
    ``publish_state(state)``, ``apply_ready()``; one daemon thread runs every job's ``tick_fn(state)`` on its period and puts the result
    into the job's one-slot mailbox (a dict slot: one store, one pop -- no lock on the round side)."""

    def __init__(self, device: Any = None) -> None:
        self.jobs: Dict[str, Tuple[Callable[[Any], Any], Callable[[Any], None], float]] = {}
        self.box: Dict[str, Any] = {}
        self.state: Any = None
        self.device = device
        self.errors: Dict[str, str] = {}
        self._next: Dict[str, float] = {}
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def register(self, name: str, tick_fn: Callable[[Any], Any], apply_fn: Callable[[Any], None], period_s: Optional[float] = 0.02,
                 event_only: bool = False) -> None:
        # the stand-in has no kick: it keeps polling (event_only = its old 20 ms floor)
        self.jobs[str(name)] = (tick_fn, apply_fn, float(0.02 if (event_only or period_s is None) else period_s))

    def publish_state(self, state: Any) -> None:
        self.state = state

    def apply_ready(self) -> int:
        n = 0
        for name, (_tick, apply_fn, _p) in self.jobs.items():
            if name in self.box:
                r = self.box.pop(name)
                apply_fn(r)
                n += 1
        return n

    def step(self) -> None:
        """One pass of the side loop (the thread's body; tests call it directly)."""
        now = time.monotonic()
        for name, (tick_fn, _apply, period) in list(self.jobs.items()):
            if now < self._next.get(name, 0.0) or name in self.errors:
                continue
            self._next[name] = now + period
            try:
                r = tick_fn(self.state)
            except Exception as exc:  # noqa: BLE001 -- a broken job stops alone, named once; the round path falls back to direct reads
                self.errors[name] = f"{type(exc).__name__}: {exc}"
                logger.error("%s side job %s OFF: %s", MARK, name, self.errors[name])
                continue
            if r is not None:
                self.box[name] = r

    def start(self) -> None:
        if self._thread is not None:
            return

        def run() -> None:
            try:  # formhp-roundside-B3-1105: its own OS name (htop), also without formhp_thread_names.install
                from flliper.srt import formhp_thread_names as _ftn

                _ftn.set_current("formhp-side-b")
            except Exception:  # noqa: BLE001
                pass
            try:
                if self.device is not None:
                    _torch().cuda.set_device(self.device)
            except Exception:  # noqa: BLE001
                pass
            try:
                from flliper.srt.formhp_bg_pin import pin_background_thread

                pin_background_thread("formhp-side-b")
            except Exception:  # noqa: BLE001 -- placement is an optimisation
                pass
            while not self._stop.is_set():
                self.step()
                self._stop.wait(0.005)

        self._thread = threading.Thread(target=run, name="formhp-side-b", daemon=True)
        self._thread.start()

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()


_W: Dict[str, Any] = {"w": None, "local": False, "said": False}


def _a_worker() -> Any:
    """Part A's SideWorker when its module is there (``formhp_round_side.worker()`` / ``WORKER``), else None."""
    try:
        import importlib

        rs = importlib.import_module("flliper.srt.formhp_round_side")
    except Exception:  # noqa: BLE001 -- not merged yet
        return None
    w = getattr(rs, "WORKER", None)
    if w is None and callable(getattr(rs, "worker", None)):
        try:
            w = rs.worker()
        except Exception:  # noqa: BLE001
            w = None
    return w


def _worker_running() -> bool:
    w = _W["w"]
    if w is None:
        return False
    r = getattr(w, "running", None)
    return bool(r()) if callable(r) else True


def install(device: Any = None) -> Optional[Any]:
    """Register the two jobs once per process (host scheduler): on part A's worker when present (its loop calls ``apply_ready``),
    else on the local stand-in (started here; ``boundary`` applies). Returns the worker, None when both switches are off."""
    if _W["w"] is not None:
        return _W["w"]
    if not (mem_on() or trim_on()):
        return None
    w = _a_worker()
    local = w is None
    if local:
        w = LocalSideWorker(device)
    ev = events_on()
    try:
        if ev:  # formhp-sidemem-events-1108: no period -- the readers' events and request_trim kick the jobs
            if mem_on():
                w.register("mem", _mem_tick, _mem_apply, None, event_only=True)
            if trim_on():
                w.register("trim", _trim_tick, _trim_apply, None, event_only=True)
        else:
            if mem_on():
                w.register("mem", _mem_tick, _mem_apply, MEM_PERIOD_S)
            if trim_on():
                w.register("trim", _trim_tick, _trim_apply, 0.005)
    except TypeError:  # a register without the period argument (part A's frame sets its own takt)
        if mem_on():
            w.register("mem", _mem_tick, _mem_apply)
        if trim_on():
            w.register("trim", _trim_tick, _trim_apply)
    if local:
        w.start()
    _W["w"], _W["local"] = w, local
    logger.info("%s ON: mem=%s (on demand: driver free / reserved / allocated at most every %.0f ms while a reader read within 2 s, the segment "
                "list only after a direct read, at most every %.0f ms; used while < %.0f ms and no VMM change since) trim=%s (empty_cache on the "
                "side thread, only when still needed) worker=%s lean=%s (reserved / allocated from ONE raw _cuda_memoryStats call instead "
                "of two memory_stats() flattens: ~1/5 of the GC-tracked objects per read, formhp-sidemem-segv-1108; "
                "FLLIPER_FORMHP_SIDE_MEM_LEAN=0 = the public readers) events=%s (formhp-sidemem-events-1108: mem / trim registered EVENT-ONLY, "
                "no period -- before: mem every %.0f ms (20 wakes/s), trim every 20 ms (50 wakes/s); woken by the readers' events: driver_free "
                "miss / refresh-ahead, segments direct, request_trim; FLLIPER_FORMHP_SIDE_MEM_EVENTS=0 = the old periods) "
                "(formhp-roundside-B1-1105; FLLIPER_FORMHP_SIDE_MEM=0 / FLLIPER_FORMHP_SIDE_TRIM=0 = on the round path)", MARK,
                mem_on(), MEM_PERIOD_S * 1e3, SNAP_MIN_S * 1e3, MAX_AGE_S * 1e3, trim_on(),
                "local stand-in (formhp_round_side not merged)" if local else "formhp_round_side.SideWorker", lean_on(), ev,
                MEM_PERIOD_S * 1e3)
    return w


def boundary() -> None:
    """At the round boundary (the existing host scheduler hook): with the local stand-in, take the jobs' results (O(us), no sync); with
    part A's worker its own loop does that. Plus the FEATURE-EFFECT window."""
    w = _W["w"]
    if w is not None and _W["local"]:
        try:
            w.apply_ready()
        except Exception as exc:  # noqa: BLE001 -- named once; the round path falls back to direct reads (the sample ages out)
            if not _W["said"]:
                _W["said"] = True
                logger.warning("%s apply failed: %s: %s", MARK, type(exc).__name__, exc)
    _effect()


def _effect() -> None:
    """FEATURE-EFFECT ``side_mem``: the round-path ms the side jobs saved (direct reads not made, trims not run there) against the side
    thread's ms; the share of round-path reads still direct (stale / invalidated samples)."""
    try:
        from flliper.srt import feature_effect as fe
    except Exception:  # noqa: BLE001
        return
    name = "side_mem"
    if name not in fe._FEATURES:
        def verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
            c = f.counters
            saved, side = float(c.get("saved_ms", 0.0)), float(c.get("side_ms", 0.0))
            hits, direct = float(c.get("hits", 0.0)), float(c.get("direct", 0.0))
            trims, trim_ms = float(c.get("trims", 0.0)), float(c.get("trim_ms", 0.0))
            cpu = float(c.get("side_cpu_ms", 0.0))
            pct = 100.0 * cpu / max(1.0, float(win_s) * 1e3)
            extra = (f"side_cpu_ms={cpu:.1f} side_cpu_pct={pct:.2f} snaps_side={int(c.get('snaps_side', 0))} "
                     f"saved_round_ms={saved:.1f} side_job_ms={side:.1f} trims_side={int(trims)} trim_side_ms={trim_ms:.1f} "
                     f"reads_side={int(hits)} reads_direct={int(direct)} snap_side={int(c.get('snap_hits', 0))} "
                     f"snap_direct={int(c.get('snap_direct', 0))}")
            # formhp-sidemem-segv-1108: the allocator stats reads per form and those with a GC pass inside
            r_lean, r_pub = float(c.get("reads_lean", 0.0)), float(c.get("reads_public", 0.0))
            extra += (f" stats_reads_lean={int(r_lean)} stats_reads_public={int(r_pub)} gc_in_read={int(c.get('gc_in_read', 0))} "
                      f"gc_in_read_lean={int(c.get('gc_in_read_lean', 0))} gc_in_read_public={int(c.get('gc_in_read_public', 0))} "
                      f"lean={'on' if lean_on() else 'off'}")
            # formhp-sidemem-events-1108: side reads / wakes per minute and what woke them
            per_min = 60.0 / max(1e-9, float(win_s))
            reads, idle = float(c.get("side_ticks", 0.0)), float(c.get("idle_ticks", 0.0))
            extra += (f" side_reads_per_min={reads * per_min:.1f} side_wakes_per_min={(reads + idle) * per_min:.1f} "
                      f"kicks=miss:{int(c.get('kick_miss', 0))},refresh:{int(c.get('kick_refresh', 0))},snap:{int(c.get('kick_snap', 0))},"
                      f"retry:{int(c.get('kick_retry', 0))},snapwait:{int(c.get('kick_snapwait', 0))},"
                      f"readend:{int(c.get('kick_readend', 0))},failed:{int(c.get('kick_failed', 0))} trim_retry={int(c.get('trim_retry', 0))} "
                      # formhp-sidemem-events-fix-1108: the trim job's wakes and the side worker's loops (every job: the GIL wakes of the
                      # thread, comparable with FORMHP-ROUND-SIDE loops= of a boot before the change)
                      f"trim_wakes_per_min={float(c.get('trim_ticks', 0.0)) * per_min:.1f} "
                      f"worker_loops_per_min={float(c.get('worker_loops', 0.0)) * per_min:.1f} "
                      f"events={'on' if events_on() else 'off (periods 50 / 20 ms)'}")
            extra += (f" gated_reads={int(c.get('gated_reads', 0))} capture_waits={int(c.get('capture_waits', 0))} "
                      f"capture_wait_ms={float(c.get('capture_wait_ms', 0.0)):.1f} capture_overrun={int(c.get('capture_overrun', 0))} "
                      f"capture_gate={'on' if capture_gate_on() else 'off'}")
            tot = hits + direct
            if lean_on() and r_pub > 0 and r_pub >= r_lean:
                return "IMPL_GAP", (f"FLLIPER_FORMHP_SIDE_MEM_LEAN on but {int(r_pub)} of {int(r_pub + r_lean)} allocator stats reads took the "
                                    "public memory_stats() flatten (no raw _cuda_memoryStats in this torch?)"), extra
            if pct > SIDE_CPU_PCT_MAX:  # formhp-roundside-B3-1105: the side thread's GIL share is the price on the scheduler thread
                return "HARM", f"side thread CPU {pct:.2f} % of the window > {SIDE_CPU_PCT_MAX:.0f} % (GIL taken from the scheduler thread)", extra
            if tot and direct / tot > 0.5:
                return "IMPL_GAP", f"{int(direct)} of {int(tot)} round-path reads still direct (stale / VMM change)", extra
            return "OK", f"{saved + trim_ms:.1f} ms off the round path in the window", extra

        try:
            fe.register(name, "round_ms_saved", 0.0, None, cost="side_thread", lower_is_better=False,
                        physics_src="direct reads / trims not made on the round path", verdict_fn=verdict)
        except TypeError:
            fe.register(name, "round_ms_saved", 0.0, None)
    st = LAST.stats
    try:  # formhp-sidemem-events-fix-1108: the side worker's loop count (all jobs), read as a delta per window
        st["worker_loops"] = float(getattr(_W["w"], "loops", 0) or 0)
    except Exception:  # noqa: BLE001
        pass
    prev = getattr(_effect, "_prev", None) or {}
    cur = {k: float(v) for k, v in st.items()}
    for k in ("saved_ms", "side_ms", "hits", "direct", "trims", "trim_ms", "snap_hits", "snap_direct", "side_cpu_ms", "snaps_side",
              "reads_lean", "reads_public", "gc_in_read", "gc_in_read_lean", "gc_in_read_public",
              "side_ticks", "idle_ticks", "kick_miss", "kick_refresh", "kick_snap", "kick_retry", "kick_failed", "trim_retry",
              "gated_reads", "capture_waits", "capture_wait_ms", "gate_missing",
              "kick_snapwait", "kick_readend", "trim_ticks", "worker_loops", "capture_overrun"):
        d = cur.get(k, 0.0) - float(prev.get(k, 0.0))
        if d:
            fe.count(name, k, d)
    d_saved = (cur.get("saved_ms", 0.0) + cur.get("trim_ms", 0.0)) - (float(prev.get("saved_ms", 0.0)) + float(prev.get("trim_ms", 0.0)))
    if d_saved > 0:
        fe.observe(name, d_saved)
    _effect._prev = cur


def _reset_for_tests() -> None:
    global LAST
    w = _W["w"]
    if w is not None and getattr(w, "_stop", None) is not None and isinstance(w, LocalSideWorker):
        w._stop.set()
    if w is not None and callable(getattr(w, "unregister", None)):  # Part A's process-wide worker keeps running: take our jobs off it
        for n in ("mem", "trim"):
            try:
                w.unregister(n)
            except Exception:  # noqa: BLE001
                pass
    _W.update({"w": None, "local": False, "said": False})
    LAST = _Last()
    _TRIM_ASK[0] = None
    _TRIM_DEFERRED[0] = False
    if hasattr(_effect, "_prev"):
        del _effect._prev
