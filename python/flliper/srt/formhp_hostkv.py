# SPDX-License-Identifier: MIT AND Apache-2.0
"""FORMHP-KV-HOSTSTAGE (formhp-hostram-1111): the streamed K/V host copy grows with the KV stage instead of standing fully
pinned from the boot. Measured hf6a: ``alloc_pinned`` books 2 097 216 rows x 512 B x 12 layers x 2 = 24.75 GiB at boot while the
working set uses ~0.41 M tokens. The allocator only ever hands out ids below the stage cap (``pdflip/d_seat_vram._engage_kv_cap``
withholds the rest, and the cap is a PREFIX of the ids), so host rows ``[0, stage + slack)`` cover every real access -- the rest
of the VA is never touched. This module reserves each buffer's full virtual address once (cuMemAddressReserve: a stable pointer
the kernels and the ``k_buffer`` views keep) and brings pages in per stage step (cuMemCreate HOST_NUMA + cuMemMap +
cuMemSetAccess with BOTH views -- the device and HOST_NUMA, ``set_access_host`` -- so the CPU reads the host copy through the
same pointer); shrinking unmaps whole chunks above the new level again.

Review round 11.11. (review, on d977d28543): the page work left the scheduler thread (A-A1/A2: one daemon ``HostKvWorker``
thread with inline test seam; growth maps one stage ahead, trim waits on a recorded CUDA Event on that thread); the boot
mapping cleans up after itself and raises so ``formhp_kvstream._host_copy_alloc`` falls back to ``alloc_pinned`` whole
(A-A4). Review round 12.11. (review, on ef0bbcbca3 / d515504d16): an UNCOVERED ask never maps on the scheduler thread (A-a: ``before_cap`` reports what the
mapped rows cover and queues the map on the page thread); the cap every rank engages is the GROUP's MIN (N1: ``group_cap`` at the replicated stage event,
``event_tick`` at a request end / queue change / finished map job -- ``_pdflip_group_min_ints``, entered by every rank alike, on the scheduler thread only);
a refused map is retried only once as many host bytes were released as it lacked (A-c: ``on_release`` with the konto's release amounts, no /proc reading, no
clock). The cap itself is ALWAYS raised by the scheduler thread (``_engage_kv_cap_plain``), never by the page thread: the allocator is scheduler state.

The switch is ``FLLIPER_FORMHP_KV_HOST_STAGED`` -- default ON (rule 14.10.); 0/off boots the host copy fully as before
(``formhp_kvstream.alloc_pinned`` unchanged is the fallback). Hook point: :func:`before_cap` / :func:`after_cap`, called from
``d_seat_vram._engage_kv_cap`` -- growth maps BEFORE the allocator cap rises, shrink unmaps AFTER it fell; the host-KV floor
is the caller's already-checked stage level (``level_rows``), so a later grow never lets a waiting trim cut below it.
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
import threading
import weakref
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-KV-HOSTSTAGE"
ENV = "FLLIPER_FORMHP_KV_HOST_STAGED"
MIB = 2 ** 20
#: s after which a refused map ahead of the need is tried again although nothing was released (:meth:`HostKvStage.ahead_waits`)
AHEAD_AGAIN_S = 1.0
GIB = 2 ** 30
LINES_CAP = 200

#: the boot lines of this component (ON / grow / trim / REFUSED), oldest first, capped -- read by the tests
LINES: List[str] = []

_on: Optional[bool] = None
_STAGE: Optional["HostKvStage"] = None
_ROOM: Optional[Callable[[int, str], int]] = None
_INLINE: bool = False  # test seam: page jobs run in the CALLER thread (deterministic order)


def line(text: str) -> str:
    """One boot line with the mark in front: logged and kept in :data:`LINES` (capped) so a test can pin the numbers."""
    msg = f"{MARK} {text}"
    LINES.append(msg)
    if len(LINES) > LINES_CAP:
        del LINES[: len(LINES) - LINES_CAP]
    logger.info("%s", msg)
    return msg


def staged_on() -> bool:
    """``FLLIPER_FORMHP_KV_HOST_STAGED`` (default ON): the streamed host copy is built staged instead of pinned whole at boot.
    Cached like ``formhp_kvstream_stage.lean_on``; :func:`reset_for_tests` drops the cache."""
    global _on
    if _on is None:
        _on = str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
    return _on


def set_worker_inline(on: bool = True) -> None:
    """Test seam: the NEXT stage built runs its page jobs inline (same order, no thread). Production stays threaded."""
    global _INLINE
    _INLINE = bool(on)


class EnsureResult(NamedTuple):
    """What :meth:`HostKvStage.ensure_rows` decided: the rows mapped now, the bytes this call added, the named refusal (None = ok)."""

    rows_now: int
    delta_bytes: int
    refused: Optional[str]


class _Region:
    """One host buffer: its reserved VA, the row geometry, the mapped chunks in address order."""

    def __init__(self, ptr: int, row_bytes: int, rows_full: int, va_bytes: int) -> None:
        self.ptr = int(ptr)
        self.row_bytes = int(row_bytes)
        self.rows_full = int(rows_full)
        self.va_bytes = int(va_bytes)
        self.chunks: List[Tuple[int, int]] = []  # (byte_lo, nbytes), address order, contiguous
        self.mapped_bytes = 0


#: main-1226: whose maps note the rows a store has written (formhp_kvstream: the pools of the streamed K/V). ``maps_used()``: has anybody stored or looked up a row; ``drop_noted()`` makes them forget
_NOTED: "weakref.WeakSet[Any]" = weakref.WeakSet()


def note_maps(pool: Any) -> None:
    """``pool.drop_noted()`` runs in front of every trim that takes the memory of rows somebody had."""
    _NOTED.add(pool)


def _drop_noted() -> int:
    """main-1226: a store notes the rows it wrote for the card's map of them; the next decode round reads those that are on the card anew, out of the host copy, whoever they belong to by then. A request that
    ends without a round -- one token, a prompt given up while it was read -- leaves its notes standing; the level falls, its rows lose their memory, and the next question's first round read them: an MMU fault
    (Xid 13 in ``resolve_many_kernel``, 26.12.2026, 97 061 notes, three of them behind the end of the copy). So the maps forget, all of them, by the same word a full ring sets.

    The order: the word goes onto the stream the rounds run on, behind the round that is on the card; an event behind it; the wait for that event, on the page thread and under no lock; then the memory goes. The
    round that runs has read its notes while the rows are there, whatever is launched later finds the word. What a round does beside that stream, and what the caller's stream was given, is waited for as well.
    -> maps told. Raises where a map could not be told: nothing is unmapped then"""
    pools = [p for p in list(_NOTED) if p.maps_used()]
    if not pools:
        return 0                                         # (every start falls to its first level behind the self-test, before a round has run: nothing is noted, and no stream is known yet)
    import torch

    on_card, n, evs = torch.cuda.is_available(), 0, []
    fwd = getattr(_sched(), "forward_stream", None) if on_card else None
    if on_card and fwd is None:
        raise RuntimeError("the stream the rounds run on is not known yet: the rows keep their memory")
    with _gate():
        with torch.cuda.stream(fwd) if on_card else contextlib.nullcontext():
            for p in pools:
                n += int(p.drop_noted() or 0)
            if on_card:
                evs.append(torch.cuda.Event())
                evs[0].record()
        if on_card:
            from flliper.srt import formhp_devorder as _do
            from flliper.srt.speculative import formhp_round_record as _rr

            ahead = _do.stream_if_made(getattr(fwd, "device", None), "kvs-roll")      # a prefix is fetched ahead there (formhp_kvstream._side_stream); a pass joins it, but not where it fell back to the old way
            evs += [s.record_event() for s in _rr.beside_streams() + ([ahead] if ahead is not None else [])]
    for ev in evs:
        ev.synchronize()
    return n


def _gate():
    """The capture gate around the driver calls, like ``alloc_pinned`` uses it for cudaHostAlloc (formhp-capgate-cover-1103)."""
    from flliper.srt.formhp_capture_gate import foreign_cuda_gate

    return foreign_cuda_gate("kvstream.host_map")


class HostKvWorker:
    """One daemon thread + one queue for the rank's page jobs (A-A1). ``inline=True`` runs each job in the caller's
    thread -- the deterministic test seam. A job's exception is a named WARN line, never a crash: the scheduler path
    maps on its own when it next needs the rows."""

    def __init__(self, inline: bool = False) -> None:
        import queue as _queue

        self.inline = bool(inline)
        self.jobs: "_queue.Queue" = _queue.Queue()
        self._th: Optional[threading.Thread] = None
        if not self.inline:
            self._th = threading.Thread(target=self._loop, name="formhp-hostkv", daemon=True)
            self._th.start()

    def run(self, job: Callable[[], None]) -> None:
        if self.inline:
            job()
            return
        self.jobs.put(job)

    def _loop(self) -> None:
        while True:
            job = self.jobs.get()
            try:
                job()
            except Exception as exc:  # noqa: BLE001 -- a failed page job is a WARN line, the next event maps again
                line(f"WARN page job failed: {type(exc).__name__}: {exc}")


class HostKvStage:
    """The staged host copy of one rank: one region per host buffer (2 per layer: K and V), each region one reserved VA with
    chunks mapped up to the KV stage. The stage is a prefix of the row ids, so every region maps the SAME row prefix; reads
    take the minimum over the regions. Region state is held under ``lock``; the cap stays scheduler-side."""

    def __init__(self, driver: Any, dev: int, numa: int, granule: int, room: Optional[Callable[[int, str], int]] = None,
                 inline: Optional[bool] = None) -> None:
        self.driver = driver
        self.dev = int(dev)
        self.numa = int(numa)
        self.granule = max(int(granule), 1)
        self.room = room
        self.regions: List[_Region] = []
        self.want_tokens: Optional[int] = None  # tokens a refused grow asked for -- retried when the ask reaches it again
        self.on_said = False
        self.counters = {"grows": 0, "trims": 0, "refusals": 0, "room_calls": 0, "room_freed_bytes": 0}
        #: B1 (two levels): ``lock`` is the BOOKKEEPING lock -- level / water / chunk books / lift flags, held for arithmetic only, NEVER across a driver call, so the
        #: scheduler thread never stands behind a mapping. ``map_lock`` serializes the DRIVER calls (cuMemCreate/Map/SetAccess/Unmap): the page thread, a trim and an
        #: UNCOVERED scheduler ask take it; a COVERED ask never does. Both are RLocks: ensure_rows runs the room maker under map_lock and the account's giver calls back
        #: into trim_rows on the SAME thread -- a plain Lock would self-deadlock there (F1).
        self.lock = threading.RLock()
        self.map_lock = threading.RLock()
        #: A1: the number of the NEWEST shrink (after_cap); a queued trim job whose number is not the newest has been overtaken and does not trim
        self.trim_seq = 0
        #: A-c: the bytes the last REFUSED map lacked, and the host bytes the account released since (konto release events, with their amounts): the retry after a
        #: refusal starts only once the released bytes reach the missing ones -- no /proc reading, no clock, the source is the release event itself
        self.missing_bytes = 0
        self.freed_since = 0
        #: a map AHEAD of the need was refused: what it lacked, what had been released by then (``released``: all of it since the start) and when (:meth:`ahead_waits`)
        self.ahead: Optional[Tuple[int, int, float]] = None
        self.released = 0
        #: the rows the SCHEDULER last asked for (before_cap / after_cap); a waiting trim never cuts below it
        self.level_rows = 0
        #: the scheduler's own token ask BEFORE any truncation by a refusal; the cap lift never exceeds it (F4)
        self.ask_tokens: Optional[int] = None
        #: the page size of the last scheduler ask (the retry maps its rows with it)
        self.page_hint = 1
        #: L3: the highest rows the scheduler asked for since the last COMPLETED trim -- chunks above ``max(level_rows, high_water_rows)``
        #: were never read, so only they may be handed back by ``give_prefetch`` (a waiting shrink may still need the rest)
        self.high_water_rows = 0
        #: the cap (tokens) the scheduler thread last engaged (the GROUP verdict, :func:`group_cap`); provisional after ``before_cap`` until the verdict commits
        self.cap_tokens = 0
        #: Stau: at most ONE retry job in the queue (discrete events must not pile jobs up)
        self.retry_queued = False
        #: the longest the SCHEDULER thread waited for the page thread's mapping (ms): only an ask that needs rows NOT yet mapped waits (on ``map_lock``); a covered ask never does
        self.lock_wait_ms_max = 0.0
        #: A2: the longest a MUST grow held the scheduler thread (ms, wait for map_lock plus its own mapping) and how many ran: the boot instrument of the synchronous path
        self.must_ms_max = 0.0
        self.must_grows = 0
        #: A1/B1: a must engage was refused physically: no further must attempt (no failing cuMemCreate + room() per decode round) until as many host bytes were
        #: released as that attempt lacked (``missing_bytes`` / ``freed_since``) or the deficit is gone
        self.must_refused = False
        #: A2 hand-over: a MUST that waits for ``map_lock`` registers here (thread ids); the page thread, which could retake the unfair lock between two steps at once,
        #: waits on ``handover`` before its next step until no must waits (a failsafe timeout only: a lost must never stalls the page thread for good)
        self._must_tids: Dict[int, int] = {}
        self.handover = threading.Condition(threading.Lock())
        self.worker = HostKvWorker(inline=_INLINE if inline is None else bool(inline))

    # -- geometry ---------------------------------------------------------------------------------------------
    def ceil_g(self, nbytes: int) -> int:
        g = self.granule
        return ((int(nbytes) + g - 1) // g) * g

    def target_bytes(self, reg: _Region, rows: int) -> int:
        rows = min(int(rows), reg.rows_full)
        return min(reg.va_bytes, self.ceil_g(rows * reg.row_bytes))

    def mapped_bytes(self) -> int:
        return sum(r.mapped_bytes for r in self.regions)

    def va_bytes(self) -> int:
        return sum(r.va_bytes for r in self.regions)

    def mapped_rows(self) -> int:
        if not self.regions:
            return 0
        return min(min(r.mapped_bytes // max(1, r.row_bytes), r.rows_full) for r in self.regions)

    def stats(self) -> Dict[str, Any]:
        out = dict(self.counters)
        out["mapped_bytes"] = self.mapped_bytes()
        out["mapped_rows"] = self.mapped_rows()
        out["lock_wait_ms_max"] = round(float(self.lock_wait_ms_max), 3)
        out["must_ms_max"] = round(float(self.must_ms_max), 3)
        out["must_grows"] = int(self.must_grows)
        return out

    # -- regions ----------------------------------------------------------------------------------------------
    def add_region(self, rows: int, row_bytes: int) -> _Region:
        """Reserve the buffer's FULL virtual address (stable pointer for the kernels and the ``k_buffer`` views); maps nothing."""
        rows, rb = int(rows), int(row_bytes)
        va = max(self.ceil_g(rows * rb), self.ceil_g(rb))
        with _gate():
            ptr = int(self.driver.reserve(va, self.granule))
        reg = _Region(ptr, rb, rows, va)
        self.regions.append(reg)
        return reg

    def drop_region(self, reg: _Region) -> None:
        """A refused BOOT mapping is cleaned up whole (A-A4): the chunks this region got, then its whole VA."""
        for lo, nb in list(reg.chunks):
            try:
                with _gate():
                    self.driver.unmap(reg.ptr + lo, nb)
            except Exception:  # noqa: BLE001 -- the book drops the chunk regardless
                pass
            reg.chunks.pop()
            reg.mapped_bytes -= nb
        try:
            with _gate():
                self.driver.address_free(reg.ptr, reg.va_bytes)
        except Exception:  # noqa: BLE001 -- the VA goes with the process otherwise
            pass
        if reg in self.regions:
            self.regions.remove(reg)

    # -- grow / trim ------------------------------------------------------------------------------------------
    def _need_total(self, rows: int) -> int:
        """Bytes still to map for the row prefix ``[0, rows)`` (0 = covered). Reads the book: call it under ``lock``."""
        return sum(max(0, self.target_bytes(reg, rows) - reg.mapped_bytes) for reg in self.regions)

    def refusal_waiting(self) -> bool:
        """A refused map waits for a release: as many host bytes must come back through the konto as it lacked. While true NO forced attempt, no prefetch and no
        must attempt runs (each would fail again and cost a booking, a cuMemCreate and a room giver)."""
        with self.lock:
            return self.missing_bytes > 0 and self.freed_since < self.missing_bytes

    def ahead_waits(self) -> bool:
        """Nobody needs yet what a prefetch maps, and it is asked for at every beat: refused, it asks again when as much has been released as it lacked, or after :data:`AHEAD_AGAIN_S`, for memory that came free outside
        the account. (Whoever needs rows does not ask here, and its own refusals wait for :meth:`refusal_waiting`.)"""
        with self.lock:
            return self.ahead is not None and self.released - self.ahead[1] < self.ahead[0] and time.monotonic() - self.ahead[2] < AHEAD_AGAIN_S

    def is_covered(self, rows: int) -> bool:
        with self.lock:                                  # bookkeeping only: never waits for a mapping
            return self._need_total(int(rows)) <= 0

    def note_wait(self, waited_ms: float) -> None:
        """The scheduler thread's wait for the page thread's mapping, measured; a new maximum above 5 ms is a boot line (stats() keeps the number)."""
        if waited_ms > self.lock_wait_ms_max:
            self.lock_wait_ms_max = waited_ms
            if waited_ms >= 5.0:
                line(f"WAIT the scheduler thread stood {waited_ms:.1f} ms behind a page-thread mapping (new max; only an ask for rows not yet mapped waits)")

    def _step_rows(self) -> int:
        """A2: the rows one driver step may map: ONE granule of the widest region by default (``FLLIPER_FORMHP_KV_HOST_STEP_MIB`` overrides, in MiB) -- 24 regions x
        one granule (2 MiB) = 48 MiB pinned per ``map_lock`` hold, so a must waits for one such step at most (not for a whole stage, not for 192 MiB)."""
        raw = os.environ.get("FLLIPER_FORMHP_KV_HOST_STEP_MIB", "")
        try:
            step_bytes = max(1, int(raw)) * MIB if raw else int(self.granule)
        except ValueError:
            step_bytes = int(self.granule)
        widest = max([int(r.row_bytes) for r in self.regions] or [1])
        return max(1, step_bytes // max(1, widest))

    def _must_enter(self) -> None:
        with self.handover:
            tid = threading.get_ident()
            self._must_tids[tid] = self._must_tids.get(tid, 0) + 1

    def _must_exit(self) -> None:
        with self.handover:
            tid = threading.get_ident()
            n = self._must_tids.get(tid, 0) - 1
            if n <= 0:
                self._must_tids.pop(tid, None)
            else:
                self._must_tids[tid] = n
            self.handover.notify_all()

    def _yield_to_must(self) -> None:
        """The page thread, before its next step: while a MUST waits for the map lock (another thread) stand aside until it is done -- Python locks are not fair, the
        thread that just released ``map_lock`` would otherwise take it again at once."""
        if not self._must_tids:                          # one attribute read in the ordinary case
            return
        me = threading.get_ident()
        with self.handover:
            self.handover.wait_for(lambda: not any(t != me for t in self._must_tids), timeout=2.0)

    def ensure_rows(self, rows: int, why: str = "", quiet: bool = False, measure: bool = False, must: bool = False) -> EnsureResult:
        """``must``: the caller is a MUST (the scheduler thread, running requests / the relief): it registers for the hand-over so the page thread yields between its
        steps. See :meth:`_ensure_rows_steps`."""
        if not must:
            return self._ensure_rows_steps(rows, why, quiet, measure)
        self._must_enter()
        try:
            return self._ensure_rows_steps(rows, why, quiet, measure)
        finally:
            self._must_exit()

    def _ensure_rows_steps(self, rows: int, why: str, quiet: bool, measure: bool) -> EnsureResult:
        """Map the row prefix ``[0, rows)`` in EVERY region (one new chunk per region and STEP; ``zone_map``'s create + map + set_access_host + release). Already mapped
        bytes are never re-mapped. A2: the work runs in bounded STEPS (``_step_rows``): each step is one ``map_lock`` hold, whole across the regions (a failing region
        unwinds this step's chunks, once asks ``room`` for freed bytes, retries) and is published before the lock is let go, so a must that needs rows of a bigger
        job waits for one step at most and a refusal in a later step leaves the earlier steps mapped. Never raises -- a refusal is the named ``refused`` of the
        result (``delta_bytes`` = what is still missing for ``rows``).

        B1: a COVERED ask returns after one short bookkeeping hold -- it never waits for a mapping. ``measure``: the wait for ``map_lock`` is the scheduler's stall
        (``lock_wait_ms_max``)."""
        rows = int(rows)
        with self.lock:
            if self._need_total(rows) <= 0:              # covered -- nothing to do, nobody to wait for
                return EnsureResult(self.mapped_rows(), 0, None)
            prev = self.mapped_rows()
        step = self._step_rows()
        grown = 0
        took = 0.0
        while True:
            with self.lock:
                cur = self.mapped_rows()
                if self._need_total(rows) <= 0:
                    break
            self._yield_to_must()
            res, dt = self._grow_step(min(rows, cur + step), rows, why, measure)
            took += dt
            if res.refused is not None:
                return EnsureResult(self.mapped_rows(), res.delta_bytes, res.refused)
            grown += res.delta_bytes
            if res.delta_bytes == 0:
                with self.lock:                          # another mapper covered the step meanwhile: look again (bounded: each pass changes the book or ends)
                    stuck = self.mapped_rows() == cur and self._need_total(rows) > 0
                    missing = self._need_total(rows)
                if stuck:                                # NIEDRIG: no progress is NOT a success -- the rows are not covered, a cap over them would read unmapped VA
                    return EnsureResult(self.mapped_rows(), missing, "no progress: a step mapped nothing for rows that are still missing")
        now = self.mapped_rows()
        if grown > 0:
            with self.lock:
                self.counters["grows"] += 1
            if not quiet:  # the BOOT mappings are covered by the ON line (one per buffer would bury the event lines)
                line(f"grow rows {prev}->{now} mapped {self.mapped_bytes() / GIB:.2f} GiB (+{grown / MIB:.1f} MiB) "
                     f"of {self.va_bytes() / GIB:.2f} GiB took={took * 1e3:.1f}ms why={why}")
        return EnsureResult(now, grown, None)

    def _grow_step(self, rows: int, rows_full: int, why: str, measure: bool) -> Tuple[EnsureResult, float]:
        """ONE step of :meth:`ensure_rows`: map the prefix ``[0, rows)`` under one ``map_lock`` hold, whole across the regions or not at all. Returns the result
        (``delta_bytes`` = the bytes this step added; on a refusal what is still missing for ``rows_full``) and the step's own driver-phase seconds."""
        rows = int(rows)
        t_wait = time.perf_counter()
        with self.map_lock:
            if measure:
                self.note_wait((time.perf_counter() - t_wait) * 1e3)
            made: List[Tuple[_Region, int, int]] = []
            cause = ""
            t_map = time.perf_counter()                  # A2: the duration of this call's OWN mapping (driver phase), not only the wait for map_lock
            with self.lock:                              # the book may have moved while this call waited for the driver phase
                prev = self.mapped_rows()
                targets = [self.target_bytes(reg, rows) for reg in self.regions]
                need_total = sum(max(0, tgt - reg.mapped_bytes) for tgt, reg in zip(targets, self.regions))
            if need_total <= 0:
                return EnsureResult(prev, 0, None), 0.0
            _bk("kv_host", need_total, why or "grow")    # room is made BEFORE the mapping; the account never holds a lock while a giver runs
            for attempt in (1, 2):
                ok = True
                for reg, tgt in zip(self.regions, targets):
                    need = tgt - reg.mapped_bytes        # mutators of the book hold map_lock: this region's end cannot move under us
                    if need <= 0:
                        continue
                    lo = reg.mapped_bytes
                    mapped = False
                    try:
                        with _gate():
                            h = self.driver.create(need, False, self.numa)
                            try:
                                self.driver.map(reg.ptr + lo, need, h)
                            except Exception:
                                self.driver.release(h)
                                raise
                            mapped = True
                            self.driver.release(h)
                            self.driver.set_access_host(reg.ptr + lo, need, self.dev, self.numa)
                    except Exception as exc:  # noqa: BLE001 -- named into the result, never through to the caller
                        ok = False
                        cause = f"{type(exc).__name__}: {exc}"
                        if mapped:  # the map landed but the step died after it (a failed set_access): give the range back NOW,
                            # or the retry would cuMemMap the same VA again and fail forever
                            try:
                                with _gate():
                                    self.driver.unmap(reg.ptr + lo, need)
                            except Exception as uexc:  # noqa: BLE001 -- named; the book below stays consistent either way
                                logger.warning("%s: rollback unmap [%d, %d) of region at %d failed (%s) -- the next grow names it again",
                                               MARK, lo, lo + need, reg.ptr, uexc)
                        break
                    made.append((reg, lo, need))         # NOT in the book yet: a covering reader never sees a half-made step
                if ok:
                    with self.lock:                      # one short hold publishes the whole step
                        for reg, lo, need in made:
                            reg.chunks.append((lo, need))
                            reg.mapped_bytes += need
                        grown = sum(nb for _r, _l, nb in made)
                        now = self.mapped_rows()
                    return EnsureResult(now, grown, None), time.perf_counter() - t_map
                for reg, lo, nb in reversed(made):  # the step is whole or not at all (zone_map's unwind): unmapped, never booked
                    try:
                        with _gate():
                            self.driver.unmap(reg.ptr + lo, nb)
                    except Exception:  # noqa: BLE001 -- the chunk was never in the book
                        pass
                made.clear()
                if attempt == 1 and self.room is not None:
                    self.counters["room_calls"] += 1
                    try:
                        freed = int(self.room(need_total, why) or 0)
                    except Exception:  # noqa: BLE001 -- a missing room is the refusal's cause, not an exception
                        freed = 0
                    self.counters["room_freed_bytes"] += freed
                    with self.lock:                      # A-e: a giver that ran on THIS thread may have taken chunks of this very stage back: the book of the grow follows
                        need_now = sum(max(0, tgt - reg.mapped_bytes) for tgt, reg in zip(targets, self.regions))
                    if need_now != need_total:
                        _bk("kv_host", need_now - need_total, "room giver moved the need", notify=False)
                        need_total = need_now
                    continue
                self.counters["refusals"] += 1
                _bk("kv_host", -need_total, "refused: " + cause, notify=False)  # rollback: booked back WITHOUT a relief event (F3)
                from flliper.srt.formhp_registered import refused_growth

                refused_growth("the K/V in host RAM", need_total, self.counters["refusals"], cause)
                with self.lock:
                    missing = self._need_total(rows_full)                   # what is still missing for the WHOLE ask (earlier steps stay mapped)
                return EnsureResult(self.mapped_rows(), missing, cause), time.perf_counter() - t_map   # before_cap keeps the wanted TOKENS for the retry
            return EnsureResult(self.mapped_rows(), need_total, cause), time.perf_counter() - t_map   # unreachable: every attempt path returns or continues

    def trim_rows(self, rows: int, why: str = "", *, never_read_only: bool = False, seq: Optional[int] = None) -> int:
        """Give whole chunks back that lie COMPLETELY above the target (partial chunks stay; idempotent). Returns the freed bytes.

        L3(b): NO ``torch.cuda.synchronize`` in here -- cuMemUnmap is not stream ordered, so the CALLER has waited for the reads that could still touch the rows
        BEFORE it calls (the trim job: its recorded Event, outside every lock; ``give_prefetch``: its chunks were never read).
        L3(c): the target is judged INSIDE the bookkeeping hold, after that wait: ``max(rows, level_rows)`` -- a level the scheduler raised while the job waited is
        never undercut -- and, for ``never_read_only`` (the host account's giver), also above ``high_water_rows``. A completed shrink trim makes its target the new never-read floor.
        A1: ``seq`` (the shrink's number) -- an overtaken job (a newer shrink exists) does nothing; only the newest trims, after ITS OWN newer Event.
        B1: the chunks are taken OUT of the book in one short hold (so a covering reader never counts them), then unmapped OUTSIDE ``lock`` under ``map_lock``;
        a failed unmap puts that chunk (and the lower ones of its region, not tried) back. The giver (``never_read_only``) never waits for ``map_lock``: a
        mapping in flight means nothing to give right now."""
        rows, told, takes = int(rows), 0, False
        if never_read_only:                              # (rows nobody was ever given: no note names them)
            if not self.map_lock.acquire(blocking=False):
                return 0
        else:
            with self.lock:
                overtaken, eff = seq is not None and seq != self.trim_seq, max(rows, int(self.level_rows))
                takes = not overtaken and any(r.chunks and r.chunks[-1][0] >= self.target_bytes(r, eff) for r in self.regions)
            if overtaken:
                return 0
            told = _drop_noted() if takes else 0         # in front of every lock, as the wait of L3(b); it raises -> nothing is unmapped
            self.map_lock.acquire()
        try:
            take: List[Tuple[_Region, List[Tuple[int, int]]]] = []
            with self.lock:
                if seq is not None and seq != self.trim_seq:
                    return 0                             # A1: overtaken by a newer shrink
                prev = self.mapped_rows()
                eff = max(rows, int(self.level_rows))
                if never_read_only:
                    eff = max(eff, int(self.high_water_rows))
                for reg in self.regions:
                    tgt = self.target_bytes(reg, eff)
                    popped: List[Tuple[int, int]] = []
                    while (never_read_only or takes) and reg.chunks and reg.chunks[-1][0] >= tgt:      # (``takes``: the maps were told)
                        lo, nb = reg.chunks.pop()
                        reg.mapped_bytes -= nb
                        popped.append((lo, nb))          # highest first
                    if popped:
                        take.append((reg, popped))
                if not never_read_only:
                    self.high_water_rows = eff   # a COMPLETED shrink trim: nothing above its target is mapped, nothing above it was asked since (same hold)
            freed = 0
            for reg, popped in take:
                for k, (lo, nb) in enumerate(popped):
                    try:
                        with _gate():
                            self.driver.unmap(reg.ptr + lo, nb)
                    except Exception as exc:  # noqa: BLE001 -- named; the chunk (and the lower ones, untried) stay booked, the next trim retries
                        logger.warning("%s: unmap of region at %d [%d, %d) failed (%s) -- the bytes stay counted mapped", MARK, reg.ptr, lo, nb, exc)
                        with self.lock:
                            for lo2, nb2 in reversed(popped[k:]):
                                reg.chunks.append((lo2, nb2))
                                reg.mapped_bytes += nb2
                        break
                    freed += nb
            if freed:
                with self.lock:
                    self.counters["trims"] += 1
                line(f"trim rows {prev}->{self.mapped_rows()} mapped {self.mapped_bytes() / GIB:.2f} GiB (-{freed / MIB:.1f} MiB) why={why} maps_told={told}")
                _bk("kv_host", -freed, why or "trim")  # a relief event: the account hands the bytes on to its listeners
            return freed
        finally:
            self.map_lock.release()


# ---------------------------------------------------------------------------------------------------------------------- module API
def _bk(post: str, nbytes: int, why: str, notify: bool = True) -> None:
    """One booking at the host sub-account (Part B): never lets an account hiccup disturb the mapping. ``notify`` False
    on the rollback-after-refusal so it cannot spin its own retry (F3)."""
    try:
        from flliper.srt import formhp_host_konto as _hk
        if _hk.enabled():
            _hk.konto().book(post, nbytes, why, notify=notify)
    except Exception:  # noqa: BLE001 -- the account is an attachment, never a requirement
        pass


def set_room(fn: Optional[Callable[[int, str], int]]) -> None:
    """The room maker: ``fn(need_bytes, why) -> freed_bytes`` runs when a cuMemCreate failed, once per refused step, before the
    retry (the caller frees host RAM the ledger can hand back; 0 = nothing to give)."""
    global _ROOM
    _ROOM = fn
    if _STAGE is not None:
        _STAGE.room = fn


def active() -> bool:
    """The switch AND a stage with regions -- what the pool and the hooks ask before routing through this module."""
    return bool(staged_on() and _STAGE is not None and _STAGE.regions)


def mapped_rows() -> int:
    return _STAGE.mapped_rows() if _STAGE is not None else 0


def stats() -> Dict[str, Any]:
    return _STAGE.stats() if _STAGE is not None else {"mapped_bytes": 0, "mapped_rows": 0, "grows": 0, "trims": 0,
                                                      "refusals": 0, "room_calls": 0, "room_freed_bytes": 0,
                                                      "lock_wait_ms_max": 0.0, "must_ms_max": 0.0, "must_grows": 0}


def bytes_to_come() -> int:
    """What the host copy may still ask the driver for: its whole range less the pages it has."""
    st = _STAGE
    return 0 if st is None else max(0, int(st.va_bytes()) - int(st.mapped_bytes()))


def rows_for_tokens(tokens: int, page_size: int) -> int:
    """Host rows a token count needs: the tokens plus two pages of head/tail slack, capped at the buffer's rows."""
    rows = int(tokens) + 2 * max(1, int(page_size))
    if _STAGE is not None and _STAGE.regions:
        rows = min(rows, _STAGE.regions[0].rows_full)
    return rows


def _next_stage_tokens(tokens: int) -> Optional[int]:
    """The stage ABOVE ``tokens`` from the boot's resolved ladder (the one-stage-ahead prefetch target); None = no prefetch."""
    try:
        from flliper.srt import formhp_kv_elastic as _ke

        for t in _ke.resolved_stage_tokens():
            if int(t) > int(tokens):
                return int(t)
    except Exception:  # noqa: BLE001 -- no ladder read: no prefetch, the events still map everything
        pass
    return None


def _prefetch_job(st: HostKvStage, rows: int, why: str) -> None:
    if st.refusal_waiting() or st.ahead_waits():
        return                                           # a refusal waits for a release: a prefetch would fail the same way
    try:
        res = st.ensure_rows(rows, why=f"prefetch {why}")
        with st.lock:
            st.ahead = None if res.refused is None else (max(1, int(res.delta_bytes)), int(st.released), time.monotonic())
    except Exception as exc:  # noqa: BLE001 -- the scheduler path maps synchronously when it reaches the rows
        line(f"WARN prefetch failed: {type(exc).__name__}: {exc}")


class _Repl:
    """The REPLICATED side of the cap verdict (N1): every rank holds the same values because they come out of the group MIN (``group_cap`` / ``event_tick``) and the
    replicated events (a request ended, the waiting queue changed, a map job finished). It lives outside the stage so a rank whose host copy stayed pinned whole
    still takes part. Form B reality (review 12.11.): only the host rank holds KV and after the detach the group is ONE rank -- the collective is then a local read;
    ``note_scheduler`` names it when a world of more ranks shows up (the page thread's job flag is rank-local, so the replicated entry would need one event source
    per rank)."""

    def __init__(self) -> None:
        self.ask: Optional[int] = None          # the stage machine's last ask (tokens), replicated
        self.cap = 0                            # the cap the group engaged last
        self.deficit: Optional[int] = None      # the ask while the group cap stays below it (a rank's host rows are not mapped yet), else None
        self.event_flag = False                 # a request ended (note_request_end), consumed by the next event_tick
        self.last_waiting = 0                   # the waiting queue's length at the last verdict
        self.sched_ref: Any = None              # the scheduler (weak where it can be), noted on the scheduler thread by the round tick
        self.tid = 0                            # that thread's id (A-d): the verdict and the lift run there and nowhere else


_R = _Repl()


def note_scheduler(sched: Any) -> None:
    """Remember the scheduler and ITS thread (A-d) from the Form B round tick (``formhp_scheduler_hooks``): the group verdict needs ``_pdflip_group_min_ints``, and
    only this thread may run it or touch the allocator cap. Noted once; the same on every rank because every rank runs that tick."""
    if _R.sched_ref is not None and _R.tid == threading.get_ident():
        return
    try:
        _R.sched_ref = weakref.ref(sched)
    except TypeError:
        _R.sched_ref = (lambda s=sched: s)
    _R.tid = threading.get_ident()
    try:
        tp = int(getattr(getattr(sched, "ps", None), "tp_size", 1) or 1)
    except Exception:  # noqa: BLE001
        tp = 1
    if tp != 1:
        line(f"WARN the group is {tp} ranks: the cap verdict is a collective but a map job's event flag is rank-local (Form B: ONE rank holds KV after the detach) "
             f"-- the ranks' entries into the verdict can diverge")


def _sched() -> Any:
    ref = _R.sched_ref
    return ref() if ref is not None else None


def group_participates() -> bool:
    """Whether the cap verdict goes through the group: a scheduler is known and this IS its thread. Same answer on every rank (all run the same tick)."""
    return _sched() is not None and threading.get_ident() == _R.tid


def _group_min(vals: List[int]) -> List[int]:
    sched = _sched()
    gmin = getattr(sched, "_pdflip_group_min_ints", None) if sched is not None else None
    if gmin is None:
        return [int(v) for v in vals]
    return [int(x) for x in gmin([int(v) for v in vals])]


def _cover_tokens(st: HostKvStage, page: int) -> int:
    """The tokens the mapped rows cover (the ask's two pages of slack taken off): the most a cap may engage at on this rank right now."""
    return max(0, ((st.mapped_rows() - 2 * page) // page) * page)


_MUST = threading.local()


class must_growth:
    """Q1: ``with must_growth():`` around a ``_engage_kv_cap`` call marks that growth as one a RUNNING request or the extend relief needs now (the host rows map
    synchronously, no group collective). A scope instead of a keyword so every caller that patches ``_engage_kv_cap`` keeps its signature."""

    def __enter__(self) -> "must_growth":
        _MUST.n = int(getattr(_MUST, "n", 0)) + 1
        return self

    def __exit__(self, *exc: Any) -> None:
        _MUST.n = max(0, int(getattr(_MUST, "n", 0)) - 1)


def must_active() -> bool:
    return int(getattr(_MUST, "n", 0)) > 0


def before_cap(tokens: int, page_size: int, must: bool = False) -> int:
    """The stage event's map side, BEFORE the allocator cap rises. A covered ask: no driver call at all (plus a one-stage-ahead prefetch job). An UNCOVERED
    ADMISSION-driven ask (A-a) never maps on the scheduler thread: the cap this rank can stand behind is what the mapped rows cover, the map job is queued on the page thread and the
    cap rises by an EVENT once the group agrees (``group_cap`` at the next stage event, ``event_tick`` at a request end / queue change / finished map job).
    ``must`` (Q1): growth a RUNNING request or the extend relief needs RIGHT NOW (formb111: the relief grew the stage, engaged the cap and allocated at once -- a
    cap left below the need killed the rank with "Out of memory") maps SYNCHRONOUSLY under ``map_lock``; the scheduler thread's wait for an in-flight mapping is
    measured (the WAIT line, ``lock_wait_ms_max``). Only a physical refusal leaves the cap at the cover. Returns the rank-local tokens the CAP can engage at --
    the caller turns it into the group's MIN through :func:`group_cap`."""
    if not active() or _STAGE is None:
        return int(tokens)
    page = max(1, int(page_size))
    st = _STAGE
    rows = rows_for_tokens(tokens, page)
    t_wait = time.perf_counter()
    with st.lock:                                        # bookkeeping only (B1): the ask, level, water and the coverage read are ONE atomic step against a trim's decision
        st.note_wait((time.perf_counter() - t_wait) * 1e3)
        st.page_hint = page
        st.ask_tokens = int(tokens)                      # the scheduler's RAW ask (replicated)
        st.level_rows = max(int(st.level_rows), rows)    # fixed BEFORE anything maps: a room call never hands back what this ask needs (F2)
        st.high_water_rows = max(int(st.high_water_rows), rows)
        covered = st._need_total(rows) <= 0
        cover = _cover_tokens(st, page)
        waiting = st.missing_bytes > 0 and st.freed_since < st.missing_bytes
        if covered:
            if st.want_tokens is None or int(tokens) >= int(st.want_tokens):
                st.want_tokens = None                    # the ask covers the want: an older want is served, and only THEN the refusal that waited for it is forgotten
                st.missing_bytes = 0
                waiting = False
        elif st.want_tokens is None or int(tokens) >= int(st.want_tokens):
            st.want_tokens = int(tokens)                 # the retry maps this level; a smaller ask does not lower a bigger want
    if covered:
        t_eff = int(tokens)
        nxt = _next_stage_tokens(tokens) if not waiting else None   # no prefetch while a refusal waits for a release
        if nxt is not None:
            rows_next = rows_for_tokens(nxt, page)
            if rows_next > st.mapped_rows():
                st.worker.run(lambda: _prefetch_job(st, rows_next, f"above {tokens}"))
    elif must:
        t_must = time.perf_counter()
        res = st.ensure_rows(rows, why=f"must {tokens}", measure=True, must=True)   # a page job in flight yields between its steps; the wait is measured
        must_ms = (time.perf_counter() - t_must) * 1e3                   # A2: wait + the own mapping: how long the scheduler thread stood here
        with st.lock:
            st.must_grows += 1
            st.must_ms_max = max(float(st.must_ms_max), must_ms)
            if res.refused is None:
                if st.want_tokens is None or int(tokens) >= int(st.want_tokens):
                    st.want_tokens = None
                    st.missing_bytes = 0                 # only a success that covers the want forgets the refusal that waits for it (the rest's refusal stays)
                t_eff = int(tokens)
            else:
                t_eff = min(int(tokens), _cover_tokens(st, page))
                st.want_tokens = int(tokens) if (st.want_tokens is None or int(tokens) >= int(st.want_tokens)) else st.want_tokens
                st.missing_bytes, st.freed_since = int(res.delta_bytes), 0
        if res.refused is None:
            line(f"MUST grow to {int(tokens)} tokens mapped synchronously: scheduler thread held {must_ms:.1f} ms (max {st.must_ms_max:.1f} ms over {st.must_grows} must grows)")
        if res.refused is not None:
            line(f"REFUSED need {res.delta_bytes / MIB:.1f} MiB for a MUST grow to {int(tokens)} tokens ({must_ms:.1f} ms): {res.refused} -- the cap holds at {t_eff}, retried when that much host RAM has been released")
    else:
        t_eff = min(int(tokens), cover)
        line(f"MAP-QUEUED ask {int(tokens)} tokens is not mapped (covers {cover}): the cap holds at {t_eff}, the page thread maps, the group lifts the cap at the next event")
        retry_pending(force=not waiting)                 # the FIRST attempt: no release has to come first (but not against a refusal that still waits for one)
    st.cap_tokens = int(t_eff)
    return t_eff


def _air_tokens() -> int:
    ms = getattr(_sched(), "_formhp_mem_sched", None)
    try:
        return int(getattr(ms, "air_tokens", 0) or 0)
    except Exception:  # noqa: BLE001
        return 0


def must_engage(alloc: Any, page: int, demand: int) -> bool:
    """A1: called at the stage tick (one attribute read per iteration while no deficit stands). ``demand`` = the running requests' tokens + air.
    A deficit stands: the group cap is below the stage ask because an ADMISSION-driven grow was not mapped (or physically refused).
    * H1 (pre-map beside the rounds): the demand + air approaches the cap -- the page thread is told to map the rest of the ask NOW (``retry_pending(force)``), so the
      must case practically never happens; not while a refusal waits for a release.
    * must (B2): the running requests outgrew the cap -- ONLY the rows of the demand (rounded to the page) map synchronously and the cap goes there; the rest of the
      stage maps on the page thread and ``event_tick`` lifts the cap when it is done. Wait for a mapping in flight is named (WAIT line) and counted (must_ms_max).
    * B1: after a physical refusal there is NO further must attempt until as many host bytes were released as that attempt lacked (or the deficit is gone) -- not one
      failing attempt (booking, cuMemCreate, room giver, second try) per decode round while the demand grows.
    Returns True when a must engage ran."""
    r = _R
    st = _STAGE
    if r.deficit is None or alloc is None or st is None:
        return False
    page = max(1, int(page))
    demand = int(demand)
    cap = int(r.cap)
    ask = int(r.ask if r.ask is not None else r.deficit)
    with st.lock:
        released = st.missing_bytes > 0 and st.freed_since >= st.missing_bytes
        if released:
            st.must_refused = False
        waiting_for_release = st.missing_bytes > 0 and not released
        refused = st.must_refused
    if demand <= cap:
        if demand + _air_tokens() >= cap and not waiting_for_release:
            retry_pending(force=True)                    # H1: the next must is coming; the page thread maps the rest of the ask beside the rounds
        return False
    if refused:
        return False                                     # B1
    from flliper.srt.pdflip import d_seat_vram as V

    target = min(ask, ((demand + page - 1) // page) * page)
    with st.lock:
        st.want_tokens = ask                             # the remainder of the stage: the page thread maps it, the event lifts the cap
    local = before_cap(target, page, must=True)          # B2: only the demand's rows map here
    with st.lock:
        st.ask_tokens = ask                              # before_cap noted the TARGET as the ask: the stage machine's ask is still the whole stage
        if int(local) >= target:
            local = min(ask, _cover_tokens(st, page))    # A1: the cap goes to what the mapped rows COVER (granule slack included), not to the demand -- else the
        st.must_refused = int(local) < demand            # next tick's demand (it carries the air) is above the cap again and every round runs a must; a refusal blocks
    V._engage_kv_cap_plain(alloc, int(local), page)
    _commit(int(local), ask)
    line(f"MUST engage: running demand {demand} tokens outgrew the cap {cap} -> cap {int(local)} (ask {ask}); the rest of the stage maps on the page thread")
    if int(local) < ask and not st.must_refused and not st.refusal_waiting():
        retry_pending(force=True)                        # the rest of the stage on the page thread -- not against a refusal that waits for a release
    return True


def group_cap(local_tokens: int, ask_tokens: int, local_only: bool = False) -> int:
    """N1: the cap the whole group engages for ``ask_tokens`` -- the MIN over the ranks of what each can stand behind (``before_cap``'s rank-local result; a rank
    without a staged host copy offers the ask). Called at a REPLICATED point (the stage event) by every rank alike; without a known scheduler (boot) the local
    value stands. ``local_only`` (a MUST grow: the extend relief / a running request's stage -- an emergency whose entry is not replicated) skips the collective.
    Commits the verdict: cap and the replicated deficit (the ask the cap stays below)."""
    ask = int(ask_tokens)
    if local_only or not group_participates():
        _R.ask = ask
        _commit(int(local_tokens), ask, catch_up=True)
        return int(local_tokens)
    g = int(_group_min([int(local_tokens)])[0])
    _R.ask = ask
    _R.last_waiting = _waiting_len()
    _commit(g, ask, catch_up=True)
    return g


def _waiting_len() -> int:
    try:
        return len(getattr(_sched(), "waiting_queue", ()) or ())
    except Exception:  # noqa: BLE001
        return 0


def _commit(g: int, ask: int, catch_up: bool = False) -> None:
    """The verdict lands: the cap, the replicated deficit, and (no deficit) the rank-local want is served. A map job that finished BEFORE the deficit was written
    (it saw no deficit and set no event) is caught here (``catch_up``, the stage event's verdict only -- never the event's own, or a peer that stays short would
    keep setting the flag every iteration): the rows already cover the ask, so the event is set now."""
    _R.cap = int(g)
    deficit = int(g) < int(ask)
    _R.deficit = int(ask) if deficit else None
    st = _STAGE
    if st is None:
        return
    with st.lock:
        st.cap_tokens = int(g)
        if not deficit:
            st.want_tokens = None
            st.missing_bytes = 0
            st.must_refused = False                      # B3: the deficit is gone, a later one starts with a clean slate
            return
        done = bool(catch_up) and st._need_total(rows_for_tokens(int(ask), max(1, int(st.page_hint)))) <= 0
    if done:
        _map_done_event()


def _map_done_event() -> None:
    """Q2, at the source: a map job finished and the rows now cover the ask the group cap stays below -- the event the lift waits for. Any thread; one flag write
    and the RUN loop's bell (``formhp_runwake``: the scheduler thread may sleep in a poller). No clock, no per-iteration re-check."""
    if _R.deficit is None:
        return
    _R.event_flag = True
    try:
        from flliper.srt import formhp_runwake as _rw

        _rw.bell("hostkv")
    except Exception:  # noqa: BLE001 -- a bell never breaks the job
        pass


def note_request_end() -> None:
    """A-b: a request ended (``formhp_seats.note_request_end`` on every rank): the replicated event the cap lift waits for. One flag write; nothing else."""
    if _R.deficit is not None:
        _R.event_flag = True


def event_due(sched: Any = None) -> bool:
    """One attribute read per iteration while no deficit stands. With a deficit: a request ended, a map job finished, or the waiting queue changed."""
    r = _R
    if r.deficit is None:
        return False
    if r.event_flag:
        return True
    try:
        return len(getattr(sched, "waiting_queue", ()) or ()) != r.last_waiting
    except Exception:  # noqa: BLE001
        return False


def _kick_waiting_refusal() -> None:
    """A3: host RAM that comes free OUTSIDE the konto is no release event. A request end / queue change (the replicated events) therefore starts ONE forced attempt
    on the page thread while a refusal waits (the scheduler never maps); its refusal notes what is missing again. Event-driven, no clock."""
    st = _STAGE
    if st is None or _R.deficit is None or not st.refusal_waiting():
        return
    try:  # one read of MemAvailable at the source of the event: an attempt DESTINED to fail (booking, two cuMemCreate, the room giver) every request end is not worth it
        from flliper.srt import formhp_host_konto as _hk

        avail = _hk.konto().avail() if _hk.enabled() else None
    except Exception:  # noqa: BLE001 -- unreadable: the attempt is allowed
        avail = None
    if avail is not None and int(avail) < int(st.missing_bytes):
        return
    retry_pending(force=True)


def event_tick(sched: Any) -> None:
    """N1/B2: the group verdict at an EVENT (see :func:`event_due`): MIN over the ranks of min(ask, what the rank's mapped rows cover). A higher cap than the one engaged is engaged HERE, on the scheduler thread (A-d), and the batch-full gate opens. Idle = not called."""
    if threading.get_ident() != _R.tid or _R.deficit is None:
        return
    _R.event_flag = False
    ask = int(_R.ask if _R.ask is not None else _R.deficit)
    st = _STAGE
    if st is None:
        cand = ask
    else:
        with st.lock:
            page = max(1, int(st.page_hint))
            cand = min(ask, _cover_tokens(st, page))
    g = int(_group_min([cand])[0])
    prev = int(_R.cap)
    _R.last_waiting = _waiting_len()
    _commit(g, ask)
    if g > prev:
        try:
            a, pg = lift_allocator()
            if a is not None:
                from flliper.srt.pdflip import d_seat_vram as V

                V._engage_kv_cap_plain(a, int(g), pg)
                line(f"CAP-LIFT group cap {prev}->{g} tokens (ask {ask}) at a replicated event")
                V._reopen_admission(sched)
        except Exception as exc:  # noqa: BLE001 -- the next stage event engages the cap
            line(f"WARN event lift failed: {type(exc).__name__}: {exc}")
    _kick_waiting_refusal()


def after_cap(tokens: int, page_size: int, live_page: Any = None) -> int:
    """Shrink AFTER the allocator cap fell: the caller (the stage machine) already held the live floor when it lowered the
    cap (``formhp_kv_elastic`` floor_callable, async snapshot -- no device read here), so this only takes ``tokens``: it
    records a CUDA Event (non-blocking; without CUDA no Event) and queues a trim job on the page thread. The job waits on
    the Event (blocks only itself), then unmaps whole chunks above ``max(rows_target, level_rows)`` -- a level the scheduler
    asked for later is never undercut by an older waiting trim. ``live_page`` stays accepted for caller compatibility and is
    NOT read. Returns the freed bytes (inline jobs) / the bytes the queued job will free (threaded)."""
    if not active() or _STAGE is None:
        return 0
    page = max(1, int(page_size))
    st = _STAGE
    rows = rows_for_tokens(int(tokens), page)
    with st.lock:
        st.level_rows = rows                             # F5: the level follows the LOWERED cap FIRST, so a shrink onto fewer rows than the prefetch holds
        # still drops level_rows to the new level (a later give_prefetch trims to it)
        if rows >= st.mapped_rows():
            return 0
        st.trim_seq += 1                                 # A1: this shrink is now the newest; a queued older job no longer trims
        seq = st.trim_seq
    ev: Any = None
    try:
        import torch

        if torch.cuda.is_available():
            ev = torch.cuda.Event()
            ev.record()  # non-blocking: the JOB synchronizes on it, not this thread
    except Exception:  # noqa: BLE001 -- no CUDA/event: the job still trims (unmap after the caller's own checks)
        ev = None
    box = [0]

    def _job() -> None:
        try:
            if ev is not None:
                ev.synchronize()                          # L3(b): the wait is OUTSIDE every lock; trim_rows re-reads the level inside its own hold
        except Exception:  # noqa: BLE001 -- a dead event must not strand the trim
            pass
        try:
            box[0] = st.trim_rows(rows, why=f"tokens {tokens}", seq=seq)   # A1: only the newest shrink trims, after ITS OWN (newer) event
        except Exception as exc:  # noqa: BLE001
            line(f"WARN trim failed: {type(exc).__name__}: {exc}")

    st.worker.run(_job)
    return int(box[0])


def retry_pending(force: bool = False) -> None:
    """Map the wanted rows on the page thread (A-a: the scheduler never does). ``force``: the FIRST attempt of an uncovered ask. Otherwise (A-c) a refused map is
    retried only once the host bytes released since the refusal reach the bytes it lacked (``on_release`` feeds ``freed_since`` from the konto's release events).
    Host RAM that comes free OUTSIDE the konto (another process, memory the kernel returns, a post nobody booked) is not an event here -- it does not count towards
    the missing bytes; the next booked release, or the next ask that finds the rows covered, picks the work up. One job at a time; the job never holds the stage's bookkeeping lock; a refused job notes what it lacked. When it ends with the want still unmapped (a bigger
    ask came meanwhile) it queues the next one -- driven by its own completion, never by a clock."""
    st = _STAGE
    if st is None or st.want_tokens is None or st.retry_queued:   # flags first, before any lock (B1)
        return
    with st.lock:
        if st.want_tokens is None or st.retry_queued:
            return
        wt = int(st.want_tokens)
        if st.ask_tokens is not None:
            wt = min(wt, int(st.ask_tokens))             # never map beyond the scheduler's CURRENT ask (a shrink since then makes the older want moot)
        rows = rows_for_tokens(wt, st.page_hint)
        if st._need_total(rows) <= 0:
            return                                       # already mapped: the next verdict (cover) lifts the cap
        if not force and st.missing_bytes > 0 and st.freed_since < st.missing_bytes:
            return                                       # A-c: not enough has been released since the refusal
        st.retry_queued = True

    def _job() -> None:
        again = False
        ok_mapped = False
        try:
            res = st.ensure_rows(rows, why=f"retry {wt}")
            with st.lock:
                if res.refused is None:
                    ok_mapped = True
                    st.must_refused = False                  # the host could map again: a must attempt is worth trying again
                    st.missing_bytes, st.freed_since = 0, 0
                    line(f"RETRY {wt} tokens mapped -- the cap lifts at the next scheduler iteration")
                    ask = int(st.ask_tokens) if st.ask_tokens is not None else wt
                    w2 = min(int(st.want_tokens), ask) if st.want_tokens is not None else None
                    again = w2 is not None and st._need_total(rows_for_tokens(w2, st.page_hint)) > 0
                else:
                    st.missing_bytes, st.freed_since = int(res.delta_bytes), 0
                    line(f"REFUSED need {res.delta_bytes / MIB:.1f} MiB: {res.refused} -- retried when that much host RAM has been released")
        except Exception as exc:  # noqa: BLE001 -- the next release tries again
            line(f"WARN retry failed: {type(exc).__name__}: {exc}")
        finally:
            st.retry_queued = False
        if ok_mapped:
            _map_done_event()                            # Q2: the job's success IS the event the lift waits for
        if again:
            retry_pending(force=True)

    st.worker.run(_job)


def on_release(freed_bytes: int) -> None:
    """The konto's release event WITH its amount (a trim, a giver, a post's return): the source of every retry after a refusal (A-c)."""
    st = _STAGE
    if st is None:
        return
    with st.lock:
        st.freed_since += max(0, int(freed_bytes))
        st.released += max(0, int(freed_bytes))
    retry_pending()


#: the allocator + page size remembered from the first ``pdflip/d_seat_vram._engage_kv_cap`` call: the cap lift at a
#: relief event needs them WITHOUT a stage event (weak: the allocator outlives nothing here)
_ALLOC: "weakref.ReferenceType" = None  # type: ignore[assignment]
_PAGE = 1


def note_allocator(allocator: Any, page_size: int) -> None:
    global _ALLOC, _PAGE
    try:
        _ALLOC = weakref.ref(allocator)
        _PAGE = max(1, int(page_size))
    except Exception:  # noqa: BLE001 -- only the early allocator gets remembered
        pass


def lift_allocator() -> Tuple[Any, int]:
    """``(allocator_or_None, page)`` from :func:`note_allocator`."""
    a = _ALLOC() if _ALLOC is not None else None
    return a, int(_PAGE)


def give_prefetch(need_bytes: int) -> int:
    """The host account's giver (benefit 1.0): the PREFETCH headroom -- whole chunks above max(level_rows, high_water_rows), i.e. rows
    nobody asked for since the last completed trim (L3: a waiting shrink may still need the rows between the level and the water). Needs no synchronize:
    nothing above that floor was ever read. Returns the freed bytes."""
    st = _STAGE
    if st is None or int(need_bytes) <= 0:
        return 0
    return st.trim_rows(1, why="host give", never_read_only=True)   # the floor (level, water) is judged inside the lock


def _attach_konto() -> None:
    """One-time attachment at the host sub-account: the prefetch giver and the relief-event listener. Guarded -- the
    account is an attachment, never a requirement for the mapping."""
    try:
        from flliper.srt import formhp_host_konto as _hk
        if not _hk.enabled():
            return
        k = _hk.konto()
        # named AFTER the post it feeds ("kv_host") so book()'s exclude=(post,) skips it for kv_host bookings: a grow
        # never takes room from its own prefetch (F1). Other posts still see it at benefit 1.0.
        if all(g.name != "kv_host" for g in k.givers):
            k.register_giver("kv_host", lambda need: give_prefetch(int(need)), 1.0)
        k.add_sized_listener(on_release)
    except Exception:  # noqa: BLE001
        pass


def reset_for_tests() -> None:
    global _on, _STAGE, _ROOM, _ALLOC, _PAGE, _R
    _on = None
    _NOTED.clear()
    _R = _Repl()
    _STAGE = None
    _ROOM = None
    _ALLOC = None
    _PAGE = 1
    del LINES[:]


def alloc_host_staged(shape, boot_rows: int, *, driver: Any = None, as_tensor: Any = None) -> Tuple[Any, int]:
    """One staged host buffer in :func:`formhp_kvstream.alloc_pinned`'s format: ``(uint8 tensor [rows, row_bytes], device ptr)``
    over the RESERVED VA; ``boot_rows`` rows are mapped right away, the rest follows with the KV stage. The stage (driver, NUMA
    node, granule) is built on the first call. A refused BOOT mapping cleans its region up and RAISES (:func:`formhp_kvstream
    ._host_copy_alloc` falls back to the plain pinned copy). ``driver`` / ``as_tensor`` are the test seams of ``born_temporal``."""
    global _STAGE
    import torch

    shape = tuple(int(d) for d in shape)
    rows, rb = shape[0], 1
    for d in shape[1:]:
        rb *= d
    if _STAGE is None:
        drv = driver
        if drv is None:
            drv = _driver_real()
        idx = None
        if torch.cuda.is_available():
            idx = int(torch.cuda.current_device())
        dev = int(drv.device(idx))
        numa = _numa_of(drv, dev)
        granule = max(int(drv.granularity(True, dev)), int(drv.granularity(False, numa)), 1)
        room = _ROOM
        if room is None:
            def room(need: int, why: str) -> int:  # the account's room maker: givers before the retry (never waits)
                try:
                    from flliper.srt import formhp_host_konto as _hk
                    if not _hk.enabled():
                        return 0
                    return int(_hk.konto().make_room(int(need), why=why, exclude=("kv_host",)))
                except Exception:  # noqa: BLE001
                    return 0
        _STAGE = HostKvStage(drv, dev, numa, granule, room=room)
        _attach_konto()
    stage = _STAGE
    reg = stage.add_region(rows, rb)
    br = max(1, min(int(boot_rows), rows))
    with stage.lock:                                     # these rows are the pool's from its first request on. The first level (or the index cap's first beat) says so only later, and until then the host account's giver
        stage.level_rows = max(int(stage.level_rows), br)      # took them for headroom nobody was given. In front of the mapping, as every ask (F2); a level of its own still goes below it (after_cap)
    res = stage.ensure_rows(br, why="boot", quiet=True)
    if res.refused is not None or stage.mapped_rows() <= 0:  # A-A4: a refused BOOT mapping must not leave half a region
        cause = res.refused or "nothing mapped"              # behind -- clean up, raise, and _host_copy_alloc pins whole
        stage.drop_region(reg)
        raise RuntimeError(f"{MARK}: boot mapping refused ({cause}) -- the host copy falls back to the pinned whole form")
    if not stage.on_said:
        stage.on_said = True
        line(f"ON: reserved VA {reg.va_bytes / GIB:.2f} GiB per host buffer ({rows} rows x {rb} B), boot rows {br} "
             f"-- mapped {stage.mapped_bytes() / MIB:.1f} MiB of {stage.va_bytes() / MIB:.0f} MiB VA; NAMED: the page-id door (formhp-xid-door, "
             f"APPEND-OOB) judges ids against the POOL (0..num_pages), not against the mapped rows -- a defective id in [mapped, pool) reads an unmapped host VA "
             f"(Xid) instead of a named door hit")
    nbytes = rows * rb
    ptr = int(reg.ptr)
    raw = as_tensor(ptr, nbytes) if as_tensor is not None else _from_buffer(ptr, nbytes)
    return raw.reshape(shape), ptr


def _from_buffer(ptr: int, nbytes: int):
    import ctypes

    import torch

    buf = (ctypes.c_ubyte * nbytes).from_address(ptr)
    return torch.frombuffer(buf, dtype=torch.uint8)


def _driver_real():
    from flliper.srt.formhp_vram_mapper import VmmDriver

    class _Drv(VmmDriver):
        error = RuntimeError
        mark = MARK

    return _Drv()


def _numa_of(drv: Any, dev: int) -> int:
    try:
        from flliper.srt.formhp_vram_mapper import _CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID  # the mapper's own constant (no second literal)

        n = int(drv.attr(_CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, dev))
    except Exception:  # noqa: BLE001
        n = -1
    return n if n >= 0 else 0
