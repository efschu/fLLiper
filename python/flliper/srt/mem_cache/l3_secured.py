"""S109b (NF 20.10.): WHICH arena pages have their L3 copy -- read without file I/O, written by the write-behind.

The spills that may give an L2 page up (K23 host-leaf, S109 aux anchors, S39 child anchors, the W3
device round, READ-ROOM-D, W3-ROOM-SET, S86 sleep release) all called ``secure_rows_to_l3`` / ``arena_secure_to_disk``
in the SCHEDULER thread: a stat per stem and, for a page without a copy, a ``pageio.write_pages`` with fsync -- the
very synchronous write the order forbids.

THE RULE. The one writer of L2 -> L3 copies is the existing write-behind thread (``HiCacheFile.l3_write_behind_pass``,
thread ``pdflip-l3-write-behind``, D TP0 / P PP0: the store's LRU owner). It already keeps, per arena slot, the
(generation, key) it secured (``arena._l3wb_sec``, its per-process visit baseline -- unchanged). Every page it
secures (written, found on disk, or completed by the sibling group's writer) is now also PUBLISHED into a SHARED
mapping next to the arena (``<arena>.l3sec`` in the boot's /dev/shm arena directory), so every rank of every group
reads it as memory:

* ``secured(arena, slots)`` -- bool per slot: COMPLETE now and the write-behind secured THIS generation of it.
  No stat, no write, no wait. A mapping not there yet (no write-behind in this boot so far) = nothing secured.
* ``request(arena, slots)`` -- the scheduler only queues: the owner's next pass visits these slots first. On a rank
  without the write-behind it is a no-op (the owner's own cycle covers every COMPLETE page anyway).

A spill gives a page up only when ``secured`` says so; otherwise the node stays (``pending``) and the next spill
asks again -- like an anchor in flight. Rank agreement: the decision stays where it was (Form A: TP0 alone, the
workers follow the K23/R12 STATE); the shared record is the same bytes for every reader.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Optional

import numpy as np

from flliper.srt.mem_cache import l3_own_requests as _l3_own

logger = logging.getLogger(__name__)

SUFFIX = ".l3sec"
#: the arena attribute caching this process's attachment of the shared record (the write-behind keeps its own
#: per-process visit baseline ``_l3wb_sec`` as before and PUBLISHES every page it secured into this record)
ATTR = "_l3sec_pub"
#: a reader without the record re-tries attaching it at most this often (s) -- no stat per call
ATTACH_RETRY_S = 1.0
_LOCK = threading.Lock()
#: requested slots kept per arena at most (a rank without the write-behind never drains its set)
URGENT_MAX = 65536
#: FLIPTIME-1023: the stem lookups of ``secured`` / ``unsecured_keys_lo`` as arrays (``_listed_mask``); "0" = the
#: per-slot ``slot_stem`` + ``l3_listed`` form as before (A/B switch, default ON)
STEM_PTRS_ENV = "FLLIPER_L3SEC_STEM_PTRS"
#: FLIPTIME-1023: lookups that fell back to the per-slot form although the switch is on (an arena or backend without
#: the array form, or the array form raised) -- counted, the first ones named
FAST_STATS = {"fast": 0, "fallback": 0}
#: PPHASE-GAPS-1024 (27B rc39a P, boot dkr27bbar1drei10240803_b9cddabda1_1024_080355): every chunk or retain publish
#: whose claim had to make room in the 720896-slot KV arena (``#1427 ARENA-DROP slot_bytes=32768``) cost PP0's
#: scheduler thread 430-1148 ms (int8) / 1326-1863 ms (duo 1024_070103), mean of its publishes; a publish whose claim
#: dropped only in the 112-slot mamba arena cost 20-66 ms, one without a drop 15-23 ms. The arena-size term is this
#: module's census (``unsecured_keys_lo``, called by ``ArenaMHAHostPool._evict_for_claim`` for EVERY claim that needs
#: room): it asks the #1459 index again for every COMPLETE slot the record calls copied -- ~0.5 M C lookups per claim
#: on 27B (page_size 1: one 32 KiB page per token), the FLIPTIME-1023 characterisation's 128-143 ms per 262144 slots,
#: x2.75 for the KV arena, more under the write-behind's GIL. In the P phases that was 29.8 s (int8) / 41.3 s (duo)
#: of card idle on PP0 between forwards.
#:
#: THE MEMO: per arena, the generation at which a slot's stem was last FOUND in the index. A slot whose record names
#: that same generation is not asked again; only slots the record newly calls copied (or whose generation moved) are.
#: The memo is PROCESS-LOCAL (an attribute of this process's ShmArena object); the record (``<arena>.l3sec``) and the
#: #1459 index are SHARED by every rank of both groups. Safety rests on exactly two things, both cross-process:
#:   (a) the RECORD GATE -- the record is read for EVERY slot on EVERY census and the memo is consulted ONLY for slots
#:       the record calls copied at their current generation; a file any process's L3 LRU took voids the shared record
#:       (``invalidate_stems`` from its on_evict), so the slot reads uncopied here whatever this process's memo holds;
#:   (b) the claim's free decision ``verify_candidates`` -> ``secured`` asks the index for every candidate WITHOUT the
#:       memo, so no page leaves L2 without its copy (an unlisted candidate is handed over, S109-A3).
#: ``census(memo) == census(no memo)`` therefore holds only where the record and the index agree. Named rests where
#: they disagree and the memo keeps a page OFF the keep list (the clock may pick it; (b) refuses it): S109-A1's own
#: window (index entry removed, on_evict not yet run); a sister process voiding AND re-publishing the same generation
#: under index lag between two censuses of THIS process (narrowed: a census that sees the record negative forgets the
#: slot's memo entry). ``invalidate_stems`` clears this process's memo; ``void_all`` (HiCacheFile.clear) voids the
#: record of the whole arena (review SOLL 1). Residue: the ``_stat_stems`` strike removes index entries without a
#: record void (a void there stalled the write-behind's QSA pair gate, test_l3_reuse_after_restart_0928 test_b).
#: Only positives are remembered: a slot not listed is asked again next time. ``LISTED_MEMO = False`` = ask every slot
#: (the FLIPTIME-1023 form); no env switch (catalog unchanged).
LISTED_MEMO = True
_MEMO_ATTR = "_l3sec_listed_gen"
#: lookups asked / answered from the memo by ``unsecured_keys_lo`` (instrument + tests)
MEMO_STATS = {"asked": 0, "memo": 0}


def _listed_memo(arena: Any, backend: Any) -> Optional[np.ndarray]:
    """The memo array of ``arena`` for ``backend`` (int64 per slot, -1 = not known listed), created on first use; a new
    backend (another index) starts a fresh memo. None when off or the arena has no slot count."""
    if not LISTED_MEMO:
        return None
    n = int(getattr(arena, "slots_max", 0) or getattr(arena, "slots", 0) or 0)   # formhp-linec-1112: sized for the file's geometry count (the active count moves)
    if n <= 0:
        return None
    cur = getattr(arena, _MEMO_ATTR, None)
    if cur is not None and cur[0] is backend and cur[1].shape[0] == n:
        return cur[1]
    memo = np.full(n, -1, dtype=np.int64)
    try:
        setattr(arena, _MEMO_ATTR, (backend, memo))
    except Exception:  # noqa: BLE001 -- an arena that takes no attribute: no memo (every slot asked, as before)
        return None
    return memo


def void_all(arena: Any) -> int:
    """PPHASE-GAPS-1024 (review SOLL 1): the whole store was cleared (``HiCacheFile.clear``: the #1459 index emptied,
    every file unlinked, no on_evict) -- every slot's record, this process's write-behind baseline and memo are void,
    so no census or spill reads a page as copied whose file is gone, and the write-behind sees every page as new
    again. Memory only. Returns the slots voided (0 = no record attached here)."""
    n = 0
    _bump()   # P0D Fix 3
    sec = arrays(arena, create=False)
    if sec is not None:
        sec[0][:] = -1
        n = int(sec[0].shape[0])
    base = getattr(arena, "_l3wb_sec", None)
    if base is not None:
        try:
            base[0][:] = -1
        except Exception:  # noqa: BLE001 -- a baseline of another shape: the shared record already says "not copied"
            pass
    cur = getattr(arena, _MEMO_ATTR, None)
    if cur is not None:
        cur[1][:] = -1
    _u = getattr(arena, _UNP_ATTR, None)
    if _u is not None:
        _u[:] = -1      # EVICT-SPILL 1110: a cleared store: every page is new again, none is "unpairable" any more
    _sg = getattr(arena, _UNP_STRIKE_ATTR, None)
    if _sg is not None:
        _sg[0][:] = -1
    return n


def _forget_listed(arena: Any, slots) -> None:
    """``invalidate_stems``: these slots' files left L3 -- the memo must not answer for them any more."""
    cur = getattr(arena, _MEMO_ATTR, None)
    if cur is None:
        return
    s = np.asarray(slots, dtype=np.int64)
    s = s[(s >= 0) & (s < cur[1].shape[0])]
    if s.shape[0]:
        cur[1][s] = -1


#: P0D Fix 3: the L3 generation -- raised whenever the record of "which pages have their L3 copy" changes (a copy published, marked, voided,
#: an evicted file invalidated). A spill that released nothing for want of an L3 copy (the common answer at a full arena of uncopied
#: pages) is only as good as this number: ``pdflip/spill_memo.state`` carries it, so a new copy (or a lost one) ends the memo.
_L3_GEN = [0]


def generation() -> int:
    return _L3_GEN[0]


#: formhp-idlepump-1201 (457): the write-behind's CYCLES that copied something and ended caught up (the pass was not cut by its slice: every
#: COMPLETE page it saw has its L3 copy now). One event per cycle -- ``generation`` moves per published chunk (8 pages), ~25 times a second
#: while the writer runs: Z1E85 01.12., an idle pump armed on it walked the tree 187 times in 6.7 s and issued nothing
#: ("PDFLIP-D-IDLE-PUMP end=forward issued=0 sweeps=187 rearmed=187 s=6.7"). The pump waits on THIS number.
_L3_CYCLES = [0]


def cycles() -> int:
    return _L3_CYCLES[0]


def note_cycle(tot) -> None:
    """The write-behind's loop, after every pass: a pass that wrote and was not cut short ends a cycle. Never raises."""
    try:
        if tot and not tot.get("sliced") and int(tot.get("written", 0) or 0) > 0:
            _L3_CYCLES[0] += 1
    except Exception:  # noqa: BLE001 -- an event counter
        pass


def _bump() -> None:
    _L3_GEN[0] += 1


def fast_on() -> bool:
    """``FLLIPER_FORMHP_L3SEC_FAST`` (default on, GIL inventory 1102): ``request`` without the second python ``int()`` pass and the
    keep list's sorted-unique on the already-copied array (sorted in place, no ``np.unique`` flatten copy)."""
    return (os.environ.get("FLLIPER_FORMHP_L3SEC_FAST", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def sorted_unique_u64(a: np.ndarray) -> np.ndarray:
    """``np.unique`` of a 1-D array this caller owns (a boolean-mask copy): the same sorted distinct values, sorted in place."""
    a = np.ascontiguousarray(a).reshape(-1)
    if a.shape[0] <= 1:
        return a
    a.sort()
    m = np.empty(a.shape, dtype=bool)
    m[0] = True
    np.not_equal(a[1:], a[:-1], out=m[1:])
    return a[m]


def stem_ptrs_on() -> bool:
    return (os.environ.get(STEM_PTRS_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _listed_mask(arena: Any, backend: Any, slots) -> Optional[np.ndarray]:
    """FLIPTIME-1023 (boot ..._a45112428e_1023_140032): ``slot_stem(s) non-empty AND l3_listed(stem)`` per slot,
    without a Python call per slot. The S109-A7 quiesce census ran the per-slot form over every COMPLETE slot of the
    KV arena on the scheduler thread (D TP0 / P PP0), twice per flip: PDFLIP-SLEEP-SUB sweep 6 -> 2161 ms as the
    arena filled 1k -> 260k COMPLETE slots, the D>P flip 1.6 -> 6.4 s (9.9 s). Here the slot headers' stem
    addresses go to the same C lookup (``L3Index.has_ptrs``) as one ``char **`` -- the same bytes, the same
    index, the same fail-closed answers (no index = nothing listed, an empty stem = not listed). None = this
    arena/backend has no array form (or the switch is off): the caller keeps the per-slot form."""
    if not stem_ptrs_on():
        return None
    ptrs_fn = getattr(arena, "slot_stem_ptrs", None)
    has_fn = getattr(backend, "l3_listed_ptrs", None) if backend is not None else None
    # the array form answers for ``l3_listed`` only where it IS that method's twin (the same ``_l3idx``): an ``l3_listed``
    # replaced on the instance or in a subclass keeps its own per-slot form
    _ll = getattr(backend, "l3_listed", None) if backend is not None else None
    if not getattr(getattr(_ll, "__func__", _ll), "_l3sec_ptrs_twin", False):
        has_fn = None
    if not callable(ptrs_fn) or not callable(has_fn):
        FAST_STATS["fallback"] += 1
        return None
    try:
        s = np.ascontiguousarray(np.asarray(slots, dtype=np.int64)).reshape(-1)
        if not s.shape[0]:
            return np.zeros(0, dtype=bool)
        ptrs, nonempty = ptrs_fn(s)
        ptrs = np.ascontiguousarray(ptrs, dtype=np.uint64)   # kept alive by this frame across the C call
        import ctypes

        has = has_fn(ptrs.ctypes.data_as(ctypes.POINTER(ctypes.c_char_p)), int(s.shape[0]))
        if has is None:                     # the index has no pointer form: the per-slot form answers
            FAST_STATS["fallback"] += 1
            return None
        out = np.asarray(nonempty, dtype=bool) & (np.asarray(has).reshape(-1) != 0)
        FAST_STATS["fast"] += 1
        return out
    except Exception as exc:  # noqa: BLE001 -- the per-slot form answers instead (named once in a while)
        FAST_STATS["fallback"] += 1
        if FAST_STATS["fallback"] <= 8 or FAST_STATS["fallback"] % 256 == 0:
            logger.warning("FLIPTIME-1023 L3SEC-STEM-PTRS fallback n=%d: %r", FAST_STATS["fallback"], exc)
        return None


def _path(arena: Any) -> Optional[str]:
    p = getattr(arena, "path", None)
    return (str(p) + SUFFIX) if p else None


def _attach(path: str, n: int):
    gens = np.memmap(path, dtype=np.int64, mode="r+", shape=(n,), offset=0)
    lo = np.memmap(path, dtype=np.uint64, mode="r+", shape=(n,), offset=8 * n)
    return gens, lo


def arrays(arena: Any, create: bool = False):
    """``(sec_gen, sec_lo)`` of ``arena``: the shared mapping (attached once per process and cached), created by the
    write-behind (``create=True``). A reader never creates: None until the owner made it. An arena without a path
    (unit scaffolds) keeps process-local arrays when ``create`` is set, as before."""
    sec = getattr(arena, ATTR, None)
    if sec is not None:
        return sec
    n = int(getattr(arena, "slots_max", 0) or getattr(arena, "slots", 0) or 0)   # formhp-linec-1112: the shared record is sized for the file's geometry count
    if n <= 0:
        return None
    path = _path(arena)
    if not create:
        # a reader asks the file system at most once per ATTACH_RETRY_S per arena until the owner made the record
        # (afterwards the attachment is cached: memory reads only)
        import time as _t

        _now = _t.monotonic()
        if _now < float(getattr(arena, "_l3sec_retry_at", 0.0) or 0.0):
            return None
        try:
            arena._l3sec_retry_at = _now + ATTACH_RETRY_S
        except Exception:  # noqa: BLE001
            pass
    with _LOCK:
        sec = getattr(arena, ATTR, None)
        if sec is not None:
            return sec
        try:
            if path and not os.path.exists(path):
                if not create:
                    return None
                tmp = "%s.%d.tmp" % (path, os.getpid())
                with open(tmp, "wb") as f:
                    f.truncate(16 * n)
                g = np.memmap(tmp, dtype=np.int64, mode="r+", shape=(n,), offset=0)
                g[:] = -1
                g.flush()
                del g
                try:
                    os.link(tmp, path)          # atomic: the first creator wins, the others attach
                except FileExistsError:
                    pass
                finally:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
            if path:
                sec = _attach(path, n)
            elif create:
                sec = (np.full(n, -1, dtype=np.int64), np.zeros(n, dtype=np.uint64))
            else:
                return None
        except Exception as exc:  # noqa: BLE001 -- no shared record: nothing reads as secured (fail closed)
            logger.warning("S109b L3-SECURED mapping for %s unavailable: %r", path, exc)
            if not create:
                return None
            sec = (np.full(n, -1, dtype=np.int64), np.zeros(n, dtype=np.uint64))
        try:
            setattr(arena, ATTR, sec)
        except Exception:  # noqa: BLE001 -- an arena object that takes no attribute: not cached
            pass
        return sec


def register_backend(arena: Any, backend: Any) -> None:
    """S109-A1: the store backend that owns ``arena`` (its #1459 index answers ``l3_listed``); set where the backend
    opens the arena, so every reader judges with the index too."""
    try:
        arena._l3sec_backend = backend
    except Exception:  # noqa: BLE001 -- an arena that takes no attribute: callers pass the backend
        pass
    with _LOCK:
        if not any(a is arena and b is backend for a, b in _REG):
            _REG.append((arena, backend))


#: S109-A7: every (arena, backend) this process opened (register_backend) -- the quiesce wake-up walks it
_REG: list = []


def queue_unsecured_all(why: str = "quiesce") -> int:
    """S109-A7 (re-review 20.10.): at a quiesce's entrance (flip or sleep) every COMPLETE slot without an L3 copy is
    queued for the write-behind and the write-behind is woken -- the whole quiesce (53-410 ms, median 98 ms) is its
    time before the S86 veto. Only where the write-behind runs (the store's LRU owner: D TP0 / P PP0); one C census
    plus memory reads per arena (``unsecured_keys_lo``: ~5 ms CPU on a small arena, O(slots) -- see PPHASE-GAPS-1024), never I/O, never a wait. Returns the slots queued."""
    with _LOCK:
        reg = list(_REG)
    n = 0
    for arena, backend in reg:
        if getattr(backend, "_l3wb_thread", None) is None:
            continue
        try:
            n += int(unsecured_keys_lo(arena, backend, keys=False))
        except Exception as exc:  # noqa: BLE001 -- a wake-up, never a failure of the quiesce
            logger.warning("S109-A7 QUIESCE-WAKE %s failed: %r", why, exc)
    if n:
        k = QUIESCE_STATS["n"] = QUIESCE_STATS["n"] + 1
        QUIESCE_STATS["queued"] += n
        if k <= 32 or k % 64 == 0:
            logger.info("S109-A7 QUIESCE-WAKE n=%d why=%s queued=%d (every COMPLETE page without its L3 copy is asked "
                        "of the write-behind at the quiesce entrance; S86 vetoes not_on_l3 only what it could not "
                        "copy in the quiesce)", k, why, n)
    return n


QUIESCE_STATS = {"n": 0, "queued": 0}
#: S109-A5-M: how often the L3 LRU took the file of a page still COMPLETE in L2 (each one a rewrite trigger)
LRU_L2_STATS = {"n": 0, "bytes": 0}


def secured(arena: Any, slots, backend: Any = None, evicting_ok: bool = False) -> np.ndarray:
    """Bool per slot: COMPLETE now AND its page on L3. S109-A1 (review 20.10., R4/R5): BOTH sources must say so --
    the write-behind's published record (this generation was copied) AND the shared L3 stem index
    (``HiCacheFile.l3_listed``: the evictor's exact bookkeeping; its LRU unlink removes the entry, so a file the L3 cap
    took is NOT secured any more). The record alone is never enough while a backend is known (passed, or registered
    with the arena); an unopened index lists nothing (fail closed). Memory reads only; unreadable = False.
    ``evicting_ok``: the clock's own candidates (state EVICTING, 3) are judged too."""
    s = np.ascontiguousarray(np.asarray(slots, dtype=np.int64))
    out = np.zeros(s.shape, dtype=bool)
    if not s.shape[0]:
        return out
    if backend is None:
        backend = getattr(arena, "_l3sec_backend", None)
    sec = arrays(arena, create=False)
    if sec is None and not _l3_own.any_free(arena):
        return out
    try:
        gens = np.asarray(arena.slot_gens_np(s), dtype=np.int64)
        _st_np = getattr(arena, "slot_states_np", None) if stem_ptrs_on() else None
        states = (np.asarray(_st_np(s), dtype=np.int64) if callable(_st_np)
                  else np.asarray(arena.slot_states([int(x) for x in s.tolist()]), dtype=np.int64))
        sec_gen = sec[0] if sec is not None else np.full(int(s.max()) + 1, -1, dtype=np.int64)
        ok = (s >= 0) & (s < sec_gen.shape[0])
        idx = np.where(ok, s, 0)
        _live = (states == 2) | ((states == 3) if evicting_ok else False)
        free = may_go(arena, s, gens)                    # no copy wanted, or no room for one -- it may go as one that has it
        out = ok & _live & (gens >= 0) & (np.asarray(sec_gen[idx]) == gens)
        listed = getattr(backend, "l3_listed", None) if backend is not None else None
        cand = np.nonzero(out)[0]
        if callable(listed) and cand.shape[0]:
            fast = _listed_mask(arena, backend, s[cand])
            if fast is not None:
                out[cand] = fast
            else:
                stems = [arena.slot_stem(int(x)) or "" for x in s[cand].tolist()]
                has = listed(stems)
                out[cand] = np.asarray([bool(st) and bool(h) for st, h in zip(stems, has)], dtype=bool)
        if free is not None:
            out |= ok & _live & free
    except Exception as exc:  # noqa: BLE001 -- fail closed
        logger.warning("S109b L3-SECURED read failed: %r", exc)
        return np.zeros(s.shape, dtype=bool)
    return out


def invalidate_stems(arena: Any, stems) -> int:
    """S109-A1: the L3 LRU evicted these files -- the record entries of their slots in ``arena`` are void (memory)."""
    sec = arrays(arena, create=False)
    if sec is None or not stems:
        return 0
    try:
        found = [int(sl) for sl, _st in arena.find_slots(list(stems)) if int(sl) >= 0]
        if found:
            _f = np.asarray(found, dtype=np.int64)
            sec[0][_f] = -1
            _bump()   # P0D Fix 3: an L3 copy was lost
            _forget_listed(arena, _f)   # PPHASE-GAPS-1024: the memo never answers for a file the LRU took
            # S109-A5 (re-review R11): this process's write-behind visit baseline forgets them too (the pass also
            # compares against the shared record, which covers the sister group's writer)
            base = getattr(arena, "_l3wb_sec", None)
            if base is not None:
                base[0][_f] = -1
        return len(found)
    except Exception as exc:  # noqa: BLE001 -- the index side (AND) still answers "not on L3"
        logger.warning("S109-A1 L3-SECURED invalidate failed: %r", exc)
        return 0


_DECL_ATTR = "_l3sec_declined"


#: INSTRUMENT (hf7d3 -> hf7d5): how the L3 evictor's takes met the anchors the arena still holds. ``(kind, slot_bytes) -> [files taken whose page was still COMPLETE in an arena of that slot size, of those: slots with ANY reader
#: reference (``ref`` = the tree, but also a park, a store prefetch, a dormant hold: every reference of ``arena.slot_refs``, not only the tree's)]``; kind = the class of the take: policy dead / path / share / share_grace, the tree's own
#: ``capped`` drop, ``surplus`` (pick_surplus), ``orphan`` (the pages behind a dead anchor) or ``lru`` (every other take: min_free, cap, plain LRU). Memory only, bumped on the evictor's thread.
EVICT_HELD: dict = {}
_EVICT_HELD_LOCK = threading.Lock()


def note_evict_held(kind: str, slot_bytes: int, l2_complete: int, held: int) -> None:
    with _EVICT_HELD_LOCK:
        a = EVICT_HELD.setdefault((str(kind), int(slot_bytes)), [0, 0])
        a[0] += int(l2_complete)
        a[1] += int(held)


def evict_held_text(slot_bytes: int) -> str:
    """``kind:l2_complete/ref`` per kind for arenas of ``slot_bytes`` (cumulative since the boot); ``ref`` = of those, slots with ANY reader reference (tree, park, prefetch, dormant hold); ``-`` = none yet."""
    with _EVICT_HELD_LOCK:
        parts = ["%s:%d/%d" % (k, v[0], v[1]) for (k, sb), v in sorted(EVICT_HELD.items()) if sb == int(slot_bytes)]
    return " ".join(parts) or "-"


def decline_stems(arena: Any, stems) -> int:
    """P0D Fix 2: the L3 evictor took these ANCHOR files by POLICY (path cap / share of the cap / past the grace) -- not for want of room. The
    slots that hold them stay COMPLETE in L2, and S109-A5 would write each one again at once (the write/evict ping-pong the policy exists to end).
    This records the (slot, generation) as DECLINED in this process: the write-behind skips it unless a claim asked for the slot (``request``:
    a page a claim needs room from is written anyway). The record is not ``secured`` (the page stays an unsecured page: a spill keeps it, a claim
    that needs the slot still gets it through the urgent path); a reused slot has another generation and is new again. Memory only, per process.
    Returns the slots recorded."""
    return _note_gens(arena, stems, _DECL_ATTR)


def _note_gens(arena: Any, stems, attr: str) -> int:
    """The slots that hold these stems, each with its generation, in the per-arena array ``attr``. -> how many"""
    try:
        if not stems:
            return 0
        found = [int(sl) for sl, _st in arena.find_slots(list(stems)) if int(sl) >= 0]
        if not found:
            return 0
        f = np.asarray(found, dtype=np.int64)
        g = np.asarray(arena.slot_gens_np(f), dtype=np.int64)
        d = getattr(arena, attr, None)
        if d is None:
            d = np.full(int(getattr(arena, "slots_max", 0) or arena.slots), -1, dtype=np.int64)
            setattr(arena, attr, d)
        d[f] = g
        return int(f.shape[0])
    except Exception as exc:  # noqa: BLE001 -- without it the page is written once more (as before there was a note)
        logger.warning("%s note failed: %r", attr, exc)
        return 0


def _gens_mask(arena: Any, slots, gens, attr: str):
    d = getattr(arena, attr, None)
    if d is None:
        return None
    s = np.asarray(slots, dtype=np.int64)
    ok = (s >= 0) & (s < d.shape[0])
    out = np.zeros(s.shape, dtype=bool)
    if ok.any():
        out[ok] = d[s[ok]] == np.asarray(gens, dtype=np.int64)[ok]
    return out


def declined_mask(arena: Any, slots, gens):
    """True where (slot, generation) was declined by ``decline_stems``; None = nothing declined in this arena."""
    return _gens_mask(arena, slots, gens, _DECL_ATTR)


# FORMHP-L3-ROOM: a page whose file the disk's cap took while the page lay in host RAM. The write-behind wrote it again at once, every time (S109-A5), and where what lies in RAM does not fit beside
# what the cap keeps, it was taken again, and so on: 892 928 pages, 332 GB in 43 minutes on a store of 15 GB. Once is enough to put it behind the files of pages that are in RAM no longer, if there
# are any. Taken again, it stays off the disk until a conversation goes through it (:func:`used_again`), and it may leave host RAM without a copy, as the store's cap has decided twice.
_TAKEN_ATTR, _TWICE_ATTR = "_l3sec_taken", "_l3sec_taken_twice"
LET_GO = {"n": 0, "back": 0}


def room_on() -> bool:
    from flliper.srt.environ import envs

    return envs.FLLIPER_FORMHP_L3_ROOM.get()


def note_taken(arena: Any, stem: str) -> None:
    """The cap took this file. Under the evictor's lock."""
    twice = False
    first = getattr(arena, _TAKEN_ATTR, None)
    if first is not None:
        found = [int(sl) for sl, _st in arena.find_slots([stem]) if int(sl) >= 0]
        twice = bool(found) and bool((first[found] == np.asarray(arena.slot_gens_np(np.asarray(found, dtype=np.int64)), dtype=np.int64)).all())
    n = _note_gens(arena, [stem], _TWICE_ATTR if twice else _TAKEN_ATTR)
    if twice and n:
        LET_GO["n"] += n
        if LET_GO["n"] <= 4 or LET_GO["n"] % 4096 == 0:
            logger.info("FORMHP-L3-ROOM n=%d: the disk's cap took the file of a page in host RAM a second time, and nobody has used the page between the two: it is not written again until somebody does, "
                        "and may leave host RAM without a copy (%d came back like that)", LET_GO["n"], LET_GO["back"])


def let_go_mask(arena: Any, slots, gens):
    """True where the cap took this page's file twice; None = no such page in this arena, or FLLIPER_FORMHP_L3_ROOM=0."""
    return _gens_mask(arena, slots, gens, _TWICE_ATTR) if getattr(arena, _TWICE_ATTR, None) is not None and room_on() else None


def used_again(arenas, names) -> int:
    """Conversations have been through the pages of these names: the cap's takes before that say nothing about them any more. -> how many of the pages let go are written again"""
    back = 0
    for arena in arenas:
        first, twice = getattr(arena, _TAKEN_ATTR, None), getattr(arena, _TWICE_ATTR, None)
        if first is None:
            continue
        slots, gens = arena.complete_census()[:2]
        slots, gens = np.asarray(slots, dtype=np.int64), np.asarray(gens, dtype=np.int64)
        at = np.nonzero(first[slots] == gens)[0]
        at = at[np.asarray([n in names for n in _l3_own.names_of(arena, slots[at])], dtype=bool)] if at.shape[0] else at
        if twice is not None:
            back += int((twice[slots[at]] == gens[at]).sum())
            twice[slots[at]] = -1
        first[slots[at]] = -1
    LET_GO["back"] += back
    return back


def may_go(arena: Any, slots: np.ndarray, gens: np.ndarray) -> Optional[np.ndarray]:
    """True where a page may leave host RAM without a copy on the disk: nobody wants one (FORMHP-L3-OWN), or the store's cap has taken it twice (FORMHP-L3-ROOM). None = no such page (two attribute reads)."""
    free, gone = _l3_own.free_mask(arena, slots, gens), let_go_mask(arena, slots, gens)
    return free if gone is None else gone if free is None else free | gone


_UNP_ATTR = "_l3sec_unpairable"
_UNP_STRIKE_ATTR = "_l3sec_unp_strike"
#: EVICT-SPILL 1110: seconds a page's twin must stay missing -- a LATER sighting of the same generation -- before it is final. A KV page and its
#: QSA index are published one after the other; the write-behind may see the page in the window between (the old behaviour: "asked again next
#: cycle"). One sighting is a STRIKE, only a second one at least this long after the first makes the state final.
UNP_CONFIRM_S = 5.0
#: counters of the terminal state (instrument): pages made final, first sightings (strikes), slots a ``request`` ignored, wake-ups a ``request``
#: did not send because it added no new slot
UNP_STATS = {"marked": 0, "struck": 0, "ignored": 0, "wake_saved": 0, "healed": 0}


def mark_unpairable(arena: Any, slots, gens, final: bool = False, now: Optional[float] = None) -> int:
    """EVICT-SPILL 1110 F1a (boot 7xc3c, ``evict-spill-prep-1110.md``): the TERMINAL state "unpairable" of a KV page: the pair gate found
    its QSA index twin in neither tier (not on disk, not in the QSA arena), so the pair rule (no KV without its index) can never let the
    page reach L3 -- it is not "pending" (asked again at every spill and every write-behind pass, 9144 stems over and over, the livelock)
    but final for this (slot, generation). Same form as ``decline_stems``: a per-arena ``(slot -> generation)`` array,
    memory only, per process; a reused slot has another generation and is new again. The write-behind takes such a slot out of its
    ``new`` / urgent sets, ``request`` ignores it, the spill counts it apart (``unpairable``) and never asks again. The page is NOT
    ``secured`` and its host copy is never released by this (F1b-keep: no release without an L3 copy).

    Two sightings (``UNP_CONFIRM_S``): the first sighting of a (slot, generation) only records a STRIKE (page and index are published
    one after the other; a write-behind pass between the two must not make a fresh page final); a later sighting of the same generation
    at least ``UNP_CONFIRM_S`` after the first makes it final. ``final=True`` records it at once (tests, callers that know).
    Returns the slots made FINAL by this call."""
    try:
        s = np.asarray(slots, dtype=np.int64).reshape(-1)
        g = np.asarray(gens, dtype=np.int64).reshape(-1)
        if not s.shape[0] or s.shape[0] != g.shape[0]:
            return 0
        n = int(getattr(arena, "slots_max", 0) or getattr(arena, "slots", 0) or 0)   # the strike / mark arrays are created at first use and indexed by later slots: sized for the file's geometry count, never the active one (same defect as _l3wb_sec)
        if n <= 0:
            return 0
        ok = (s >= 0) & (s < int(getattr(arena, "slots", 0) or n)) & (g >= 0)
        s, g = s[ok], g[ok]
        if not s.shape[0]:
            return 0
        if final:
            confirm = np.ones(s.shape, dtype=bool)
        else:
            sg = getattr(arena, _UNP_STRIKE_ATTR, None)
            if sg is None:
                sg = (np.full(n, -1, dtype=np.int64), np.zeros(n, dtype=np.float64))
                setattr(arena, _UNP_STRIKE_ATTR, sg)
            t = time.monotonic() if now is None else float(now)
            same = sg[0][s] == g
            confirm = same & ((t - sg[1][s]) >= float(UNP_CONFIRM_S))
            fresh = ~same
            if fresh.any():
                sg[0][s[fresh]] = g[fresh]
                sg[1][s[fresh]] = t
                UNP_STATS["struck"] += int(fresh.sum())
        if not confirm.any():
            return 0
        d = getattr(arena, _UNP_ATTR, None)
        if d is None:
            d = np.full(n, -1, dtype=np.int64)
            setattr(arena, _UNP_ATTR, d)
        d[s[confirm]] = g[confirm]
        UNP_STATS["marked"] += int(confirm.sum())
        return int(confirm.sum())
    except Exception as exc:  # noqa: BLE001 -- without it the page stays "new" (the behaviour before)
        logger.warning("EVICT-SPILL L3-UNPAIRABLE mark failed: %r", exc)
        return 0


def clear_unpairable(arena: Any, slots, gens) -> int:
    """EVICT-SPILL 1110 A1 (review): the HEALING of the final state. The event is "the QSA twin's copy reached L3" (``HiCacheFile._l3wb_publish``
    of the QSA arena): the KV pages whose twin that is, if they carry the final mark of exactly this generation, lose it (and their strike) --
    they are ``new`` again for the write-behind, which now finds the pair complete. Without it a page whose twin came back later (a re-hit
    that recomputed the index, a QSA claim that failed first and succeeded later) stayed final: never written, never released from L2.
    Memory only. Returns the marks cleared."""
    try:
        s = np.asarray(slots, dtype=np.int64).reshape(-1)
        g = np.asarray(gens, dtype=np.int64).reshape(-1)
        if not s.shape[0] or s.shape[0] != g.shape[0]:
            return 0
        healed = 0
        d = getattr(arena, _UNP_ATTR, None)
        sg = getattr(arena, _UNP_STRIKE_ATTR, None)
        for arr in (d, sg[0] if sg is not None else None):
            if arr is None:
                continue
            ok = (s >= 0) & (s < arr.shape[0]) & (g >= 0)
            m = ok.copy()
            m[ok] = arr[s[ok]] == g[ok]
            if m.any():
                arr[s[m]] = -1
                if arr is d:
                    healed = int(m.sum())
        UNP_STATS["healed"] += healed
        return healed
    except Exception as exc:  # noqa: BLE001 -- the mark stays (the state before)
        logger.warning("EVICT-SPILL L3-UNPAIRABLE heal failed: %r", exc)
        return 0


def unpairable_mask(arena: Any, slots, gens=None):
    """True where (slot, generation) was marked by ``mark_unpairable``; None = nothing marked in this arena (the caller pays nothing).
    ``gens`` None = read the slots' current generations from the arena (memory read)."""
    d = getattr(arena, _UNP_ATTR, None)
    if d is None:
        return None
    s = np.asarray(slots, dtype=np.int64).reshape(-1)
    out = np.zeros(s.shape, dtype=bool)
    ok = (s >= 0) & (s < d.shape[0])
    if not ok.any():
        return out
    if gens is None:
        try:
            g = np.asarray(arena.slot_gens_np(s), dtype=np.int64)
        except Exception:  # noqa: BLE001 -- no generation: not provably the marked page
            return out
    else:
        g = np.asarray(gens, dtype=np.int64).reshape(-1)
    out[ok] = (d[s[ok]] == g[ok]) & (g[ok] >= 0)
    return out


def request(arena: Any, slots) -> int:
    """Queue ``slots`` for the owner's next write-behind pass (visited first) and wake it (S109-A4). Never I/O, never
    a wait.

    EVICT-SPILL 1110 F1a: a slot the pair gate marked UNPAIRABLE (``mark_unpairable``, this generation) is not queued -- asking again for a
    page that can never be written was the write-behind's livelock; and the owner is woken only when the call ADDED a slot to the
    requested set (before: every spill woke it for the same set, 25-35 spill calls per big pass). Returns the slots asked for."""
    # GIL inventory 1102: ``tolist()`` of an int64 array already gives python ints -- the per-element ``int()`` pass over
    # up to a whole arena's unsecured slots (4 py-spy samples on boot 230t) was a second python loop for the same list
    arr = np.asarray(slots, dtype=np.int64)
    if getattr(arena, _UNP_ATTR, None) is not None and arr.size:
        _um = unpairable_mask(arena, arr)
        if _um is not None and _um.any():
            UNP_STATS["ignored"] += int(_um.sum())
            arr = arr[~_um]
    vals = (arr.tolist() if fast_on() else [int(x) for x in arr.tolist()])
    if not vals:
        return 0
    with _LOCK:
        u = getattr(arena, "_l3wb_urgent", None)
        if u is None:
            u = set()
            try:
                arena._l3wb_urgent = u
            except Exception:  # noqa: BLE001
                return 0
        before = len(u)
        if len(u) + len(vals) > URGENT_MAX:
            u.clear()
            before = 0
        u.update(vals)
        added = len(u) - before
    if added > 0:
        WAKE.set()   # S109-A4: the write-behind runs now, not at its next tick
    else:
        UNP_STATS["wake_saved"] += 1
    return len(vals)


def has_urgent(arena: Any) -> bool:
    """P0B-F3: does ``arena`` hold requested slots (``request``) the owner has not drained yet? A peek: nothing is
    taken, never I/O, never a wait."""
    with _LOCK:
        return bool(getattr(arena, "_l3wb_urgent", None))


def peek_urgent(arena: Any) -> np.ndarray:
    """P0D Fix 1a: a COPY of the requested slots, nothing taken. The write-behind pass decides its arena order and takes the slots it will
    serve from ONE snapshot (``drop_urgent`` removes exactly those afterwards): a request that arrives between the decision and the
    visit stays queued for the next pass (before: ``has_urgent`` at the sort, ``take_urgent`` at the visit -- 13 % of the passes lost the race and
    the freshly drained slots were cut with the arena)."""
    with _LOCK:
        u = getattr(arena, "_l3wb_urgent", None)
        if not u:
            return np.zeros(0, dtype=np.int64)
        return np.fromiter(u, dtype=np.int64, count=len(u))


def drop_urgent(arena: Any, slots) -> None:
    """P0D Fix 1a: remove exactly ``slots`` from the requested set (the ones a pass took from its snapshot)."""
    s = np.asarray(slots, dtype=np.int64)
    if not s.shape[0]:
        return
    with _LOCK:
        u = getattr(arena, "_l3wb_urgent", None)
        if u:
            u.difference_update(s.tolist())


def take_urgent(arena: Any) -> np.ndarray:
    """The write-behind thread: the requested slots, drained."""
    with _LOCK:
        u = getattr(arena, "_l3wb_urgent", None)
        if not u:
            return np.zeros(0, dtype=np.int64)
        out = np.fromiter(u, dtype=np.int64, count=len(u))
        u.clear()
    return out


def mark(arena: Any, slots) -> int:
    """The writer: record that ``slots`` (their CURRENT generation) have their L3 copy. Called by the writer's own
    form (``ArenaMHAHostPool.secure_rows_to_l3_now`` / ``forma_l3_subtree._secure_child_anchors_now``) after a proven
    copy; the write-behind pass marks through its own ``sec`` arrays (the same mapping)."""
    s = np.asarray(slots, dtype=np.int64)
    if not s.shape[0]:
        return 0
    sec = arrays(arena, create=True)
    if sec is None:
        return 0
    try:
        gens = np.asarray(arena.slot_gens_np(s), dtype=np.int64)
        ok = (s >= 0) & (s < sec[0].shape[0]) & (gens >= 0)
        sec[0][s[ok]] = gens[ok]
        _bump()   # P0D Fix 3
    except Exception as exc:  # noqa: BLE001 -- an unmarked page stays "pending": safe
        logger.warning("S109b L3-SECURED mark failed: %r", exc)
        return 0
    return int(ok.sum())


def check(arena: Any, slots, backend: Any = None, writer: str = "write_behind") -> np.ndarray:
    """The scheduler's form: ``secured`` plus ``request`` for what is not -- bool per slot. ``backend`` is unused here
    (the writer's form ``check_now`` takes it; the unit tests of the spill LOGIC swap it in as "the write-behind has
    run", conftest seam)."""
    ok = secured(arena, slots, backend)
    if not bool(ok.all()):
        request(arena, [int(s) for s, k in zip(np.asarray(slots, dtype=np.int64).tolist(), ok.tolist()) if not k])
    if ok.any():
        promote(arena, [int(s) for s, k in zip(np.asarray(slots, dtype=np.int64).tolist(), ok.tolist()) if k],
                backend)
    return ok


def check_now(arena: Any, slots, backend: Any = None, writer: str = "write_behind") -> np.ndarray:
    """The WRITER's form (never the scheduler thread): what ``check`` would queue is copied to L3 now by the store's
    own writer (``arena_secure_to_disk``, a page already on disk is not written again) and marked."""
    s = [int(x) for x in np.asarray(slots, dtype=np.int64).tolist()]
    ok = secured(arena, s, backend)
    todo = [x for x, k in zip(s, ok.tolist()) if not k]
    secure = getattr(backend, "arena_secure_to_disk", None)
    if todo and callable(secure):
        total = int(getattr(arena, "slot_bytes", 0) or 0)
        try:
            res = secure(arena, [(x, 0, 0, total) for x in todo], writer=writer)
        except Exception as exc:  # noqa: BLE001 -- not secured
            logger.warning("S109b check_now secure raised: %r", exc)
            return ok
        if not int(res.get("lost", 0) or 0) and int(res.get("on_disk", 0) or 0) + int(res.get("written", 0) or 0) \
                >= len(todo):
            mark(arena, todo)
            return np.ones(len(s), dtype=bool)
    return ok


def publish(arena: Any, slots, gens) -> None:
    """The write-behind: publish secured (slot, generation) pairs into the shared record."""
    sec = arrays(arena, create=True)
    if sec is None:
        return
    try:
        s = np.asarray(slots, dtype=np.int64)
        g = np.asarray(gens, dtype=np.int64)
        if s.shape[0]:
            sec[0][s] = g
            _bump()   # P0D Fix 3: a copy was published
    except Exception as exc:  # noqa: BLE001 -- an unpublished page stays "pending": safe
        logger.warning("S109b L3-SECURED publish failed: %r", exc)


_MEMO_SAID: dict = {}


def _note_census(arena: Any, slots, cand, ask, memo, mine, t0: float) -> None:
    """P0B-LISTED-MEMO live lines (instrument only). ``ON`` once per state change with the census's inputs; ``BLOCKED`` with the reason
    when the memo does not act; ``FEATURE-EFFECT name=p0b-memo``: metric = the census's ms (hypothesis: a census on a mostly copied
    65536-slot arena at <= 10 ms; measured 16 ms with every copied slot asked of the index again, 8 ms with the memo warm -- the rest is the
    O(slots) record read), ``asked`` (index lookups made), ``memo`` (answered from the memo), ``censuses``."""
    try:
        from flliper.srt import feature_effect as fe

        ms = (time.perf_counter() - t0) * 1e3
        if "p0b-memo" not in fe._FEATURES:
            fe.register("p0b-memo", "census_ms", 10.0, None, cost="one_int64_array_per_arena", lower_is_better=True,
                        physics_src="unknown(no_measured_floor_of_the_census)", verdict_fn=_memo_verdict)
        fe.observe("p0b-memo", ms)
        fe.count("p0b-memo", "asked", int(ask.shape[0]))
        fe.count("p0b-memo", "memo", max(0, int(cand.shape[0]) - int(ask.shape[0])) if memo is not None else 0)
        fe.count("p0b-memo", "censuses")
        state = ("on" if memo is not None else ("off" if not LISTED_MEMO else "no_index"))
        if _MEMO_SAID.get("state") != state:
            _MEMO_SAID["state"] = state
            if state == "on":
                logger.info("P0B-MEMO ON fn=LISTED_MEMO census (a slot found listed at its generation is not asked of the #1459 index "
                            "again; port of htsglang PPHASE-GAPS-1024) inputs: slots=%d complete=%d record_copied=%d asked=%d "
                            "memo_hits=%d uncopied=%d census_ms=%.2f", int(getattr(arena, "slots", 0) or 0), int(slots.shape[0]),
                            int(cand.shape[0]), int(ask.shape[0]), max(0, int(cand.shape[0]) - int(ask.shape[0])),
                            int(slots.shape[0]) - int(mine.sum()), ms)
            else:
                logger.info("P0B-MEMO BLOCKED fn=LISTED_MEMO reason=%s (every record-copied slot is asked of the index, as before)",
                            "switch_off" if state == "off" else "no_index_lookup")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _memo_verdict(f, win_s):
    from flliper.srt import feature_effect as fe

    c = f.counters
    v, why = fe.default_verdict(f, win_s)
    asked, memo = int(c.get("asked", 0)), int(c.get("memo", 0))
    share = memo / (asked + memo) if (asked + memo) else 0.0
    return v, why, "censuses=%d asked=%d memo=%d memo_share=%.2f" % (int(c.get("censuses", 0)), asked, memo, share)


def _unsecured_census(arena: Any, backend: Any = None):
    """The census behind ``unsecured_keys_lo``: ``(slots, klo, un)`` of every COMPLETE slot -- ``un`` is the bool mask
    of those WITHOUT an L3 copy (record AND index) -- or None when the arena gives no census. Memory reads and one C
    call; never I/O. The slots are NOT queued here (``unsecured_keys_lo`` queues them)."""
    _t0 = time.perf_counter()
    try:
        slots, gens, klo, _khi = arena.complete_census()
    except Exception as exc:  # noqa: BLE001 -- no census: nothing is known secured -- keep nothing extra, but say so
        logger.warning("S109d unsecured census failed: %r", exc)
        return None
    slots = np.asarray(slots, dtype=np.int64)
    if not slots.shape[0]:
        return slots, np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=bool)
    if backend is None:
        backend = getattr(arena, "_l3sec_backend", None)
    sec = arrays(arena, create=False)
    if sec is not None:
        mine = np.asarray(sec[0][slots]) == np.asarray(gens, dtype=np.int64)
    else:
        mine = np.zeros(slots.shape, dtype=bool)
    # S109-A1: record AND index (a file the L3 LRU took is no copy)
    cand = np.nonzero(mine)[0]
    listed = getattr(backend, "l3_listed", None) if backend is not None else None
    memo = _listed_memo(arena, backend) if callable(listed) else None
    ask = cand[:0]
    if memo is not None and cand.shape[0] < slots.shape[0]:
        # PPHASE-GAPS-1024 (review SOLL 2): the record says "not copied" -- whatever this process remembered of the
        # slot is void (a later re-publish of the same generation must be asked again)
        memo[slots[~mine]] = -1
    if callable(listed) and cand.shape[0]:
        # PPHASE-GAPS-1024: a slot found listed at THIS generation before is not asked again (module note above).
        # The memo is consulted ONLY for record-positive slots (the record gate, (a) above).
        gens_np = np.asarray(gens, dtype=np.int64)
        if memo is not None:
            ask = cand[memo[slots[cand]] != gens_np[cand]]
            MEMO_STATS["memo"] += int(cand.shape[0] - ask.shape[0])
        else:
            ask = cand
        MEMO_STATS["asked"] += int(ask.shape[0])
        if ask.shape[0]:
            fast = _listed_mask(arena, backend, slots[ask])
            if fast is not None:
                mine[ask] = fast
            else:
                stems = [arena.slot_stem(int(x)) or "" for x in slots[ask].tolist()]
                has = listed(stems)
                mine[ask] = np.asarray([bool(st) and bool(h) for st, h in zip(stems, has)], dtype=bool)
            if memo is not None:
                hit = ask[mine[ask]]
                memo[slots[hit]] = gens_np[hit]
    _note_census(arena, slots, cand, ask if (callable(listed) and cand.shape[0]) else cand[:0], memo, mine, _t0)
    free = may_go(arena, slots, np.asarray(gens, dtype=np.int64))
    if free is not None:
        mine |= free
    return slots, klo, ~mine


def unsecured_keys_lo(arena: Any, backend: Any = None, keys: bool = True):
    """S109d: the key low words of every COMPLETE slot WITHOUT an L3 copy (record or index) -- the arena clock's keep
    list, so no room-making frees a page that has no copy -- and those slots queued for the write-behind. One census
    call (``complete_census``, C) plus memory reads; never I/O. Returns a sorted uint64 array; ``keys=False``
    (the S109-A7 quiesce wake-up) the COUNT of slots queued, an int on EVERY path.

    S109-A7-TYPE (W65 22.10., boot 1022_003738: D TP0 x3 and P PP0 x2 "S109-A7 QUIESCE-WAKE quiesce
    failed: TypeError('only length-1 arrays can be converted to Python scalars')"): the first quiesce of a boot finds an
    empty arena, and the two early exits below returned the empty KEY ARRAY to ``int(...)`` in ``queue_unsecured_all``
    -- the count contract held only on the last line."""
    got = _unsecured_census(arena, backend)
    if got is None or not got[0].shape[0]:
        return np.zeros(0, dtype=np.uint64) if keys else 0
    slots, klo, un = got
    if un.any():
        request(arena, slots[un])
    if not keys:
        return int(un.sum())
    if fast_on():
        return sorted_unique_u64(np.asarray(klo, dtype=np.uint64)[un])
    return np.unique(np.asarray(klo, dtype=np.uint64)[un])


def unsecured_unreferenced_count(arena: Any, backend: Any = None) -> Optional[int]:
    """P0-SCHEDFREE (F1): how many COMPLETE slots are BOTH without an L3 copy (the census of ``unsecured_keys_lo``, the
    claim's keep list) AND referenced by no reader -- the pages a claim's clock would take off the list of the
    free-able ones. ``claim_would_refuse`` takes them off its room: the room of a claim is only the unreferenced
    COMPLETE pages WITH their L3 copy (S109d). The unsecured slots are queued for the write-behind exactly as the
    claim's own census queues them (a claim the room question spares would have queued them). None = unreadable
    (no census, no per-slot references): the caller keeps its over-estimating form -- it claims, as before."""
    got = _unsecured_census(arena, backend)
    if got is None:
        return None
    slots, _klo, un = got
    if not slots.shape[0] or not un.any():
        return 0
    try:
        refs = np.asarray(arena.slot_refs_np(), dtype=np.int64)
        un_slots = slots[un]
        n = int((refs[un_slots] == 0).sum())
    except Exception as exc:  # noqa: BLE001 -- unreadable references: fail open (the claim decides)
        logger.warning("P0-SCHEDFREE unsecured census: references unreadable: %r", exc)
        return None
    request(arena, un_slots)
    return n


def unsecured_unreferenced_count_none(arena: Any, backend: Any = None) -> Optional[int]:
    """The WRITER's form of ``unsecured_unreferenced_count`` (conftest seam only): "the write-behind has run" -- every
    COMPLETE page has its copy, none is uncopied."""
    return 0


def unsecured_keys_lo_none(arena: Any, backend: Any = None, keys: bool = True):
    """The WRITER's form of ``unsecured_keys_lo`` (conftest seam only): no keep list -- the old clock, whose writer
    (``verify_candidates_now``) copies what it takes."""
    return np.zeros(0, dtype=np.uint64) if keys else 0


def verify_candidates(arena: Any, cands, backend: Any = None, writer: str = "claim_room") -> dict:
    """S109d, the scheduler's form: the clock's candidates ``(slot, key_lo, key_hi, total)`` -- EVICTING now -- judged
    by the published record AND the index, never written: ``{on_disk, written=0, lost=0, uncopied, mask}``. A
    candidate with ``mask`` False re-completed between the census and the clock: the caller does NOT free it but hands
    it over (``hand_over``: copied on the hand-over writer's own thread, then freed) -- S109-A3."""
    slots = [int(c[0]) for c in cands]
    ok = secured(arena, slots, backend, evicting_ok=True)
    if ok.any():
        over = PROMOTE_STATS["overflow"]
        promote(arena, [s for s, k in zip(slots, ok.tolist()) if k], backend)
        # FORMHP-L2-ROOM: first named, then judged (:func:`relied_on`). The cap's thread takes a file out of the index before it looks whether somebody relies on it; so either it sees the name now, or the index
        # does not list the page any more. The other way round it could take the file between the two, and the page would be gone from both.
        ok = secured(arena, slots, backend, evicting_ok=True) if PROMOTE_STATS["overflow"] == over else np.zeros_like(ok)
    return {"on_disk": int(ok.sum()), "written": 0, "lost": 0, "uncopied": int((~ok).sum()),
            "mask": [bool(x) for x in ok.tolist()]}


def verify_candidates_now(arena: Any, cands, backend: Any = None, writer: str = "claim_room") -> dict:
    """The WRITER's form (never the scheduler thread; conftest seam): the pre-S109d (d) write of the candidates
    by the store's own writer, byte for byte, and the copies marked."""
    secure = getattr(backend, "arena_secure_to_disk", None)
    if not callable(secure):
        return {"on_disk": 0, "written": 0, "lost": len(cands)}
    try:
        sec = secure(arena, cands, writer=writer)
    except TypeError:
        sec = secure(arena, cands)
    if not int(sec.get("lost", 0) or 0):
        mark(arena, [int(c[0]) for c in cands])
    return sec


# ---------------------------------------------------------------------------------------------------------------------
# S109-A3/A4: the hand-over writer and the write-behind's wake-up.
#
# A clock / claim candidate is EVICTING (out of the index) once chosen; one that turns out to have no L3 copy (it
# re-completed between the census and the clock) must neither be freed (no copy) nor written on the scheduler thread.
# It goes to this process's hand-over writer: one daemon thread that copies it with the store's own writer
# (``arena_secure_to_disk``, the evictor's reserve/commit) and then frees it (generation-bound ``free_evicted_named``);
# a failed copy keeps the slot EVICTING and names it (the aged reaper is the old last resort). Every process gets it,
# because the write-behind runs only on the store owner (D TP0 / P PP0) while claims happen on every rank.
#
# ``WAKE`` is set by ``request`` and ``hand_over``: the write-behind and the hand-over writer wait on it, not on their
# tick alone (review S109-4: a fresh copy no longer costs a whole 2 s tick).
WAKE = threading.Event()
_HAND: list = []
_HAND_LOCK = threading.Lock()
_HAND_THREAD: list = []
_HAND_WAKE = threading.Event()
HAND_STATS = {"queued": 0, "freed": 0, "free_refused": 0, "copy_failed": 0, "reaped": 0, "voided": 0, "dropped_without_l3": 0}


def wait_or_stop(stop: "threading.Event", timeout_s: float) -> bool:
    """The write-behind loop: wait up to ``timeout_s`` or until a spill asked for a copy; True = stop."""
    if stop.is_set():
        return True
    WAKE.wait(max(0.0, float(timeout_s)))
    WAKE.clear()
    return stop.is_set()


def hand_over(arena: Any, cands, backend: Any, why: str) -> int:
    """S109-A3: queue EVICTING candidates without a copy for the hand-over writer (never I/O here)."""
    if not cands:
        return 0
    # S109-A8: the generation the clock saw (``evict_candidates`` keeps it, memory) -- the writer copies only while
    # the slot is still EVICTING under it
    try:
        from flliper.srt.mem_cache.storage.file.hicache_arena import _evict_gens_for

        eg = _evict_gens_for(arena.path) if getattr(arena, "path", None) else {}
    except Exception:  # noqa: BLE001
        eg = {}
    items = [(arena, backend, (int(c[0]), int(c[1]), int(c[2]), int(c[3])), str(why), eg.get(int(c[0])))
             for c in cands]
    with _HAND_LOCK:
        _HAND.extend(items)
        HAND_STATS["queued"] += len(items)
    _hand_thread_start()
    logger.warning("S109-A3 EVICT-HANDOVER why=%s n=%d (queued total %d): candidates re-completed between the census "
                   "and the clock have no L3 copy -- NOT freed; the hand-over writer copies them, then frees",
                   why, len(items), HAND_STATS["queued"])
    return len(items)


def _hand_thread_start() -> None:
    with _HAND_LOCK:
        if not _HAND_THREAD:
            t = threading.Thread(target=_hand_loop, name="pdflip-l3-evict-handover", daemon=True)
            _HAND_THREAD.append(t)
            t.start()
    _HAND_WAKE.set()


def _dropped_without_l3(n: int) -> None:
    """S109-A8: a hand-over page that leaves L2 with no L3 copy is the loss -- counted where the claim's
    ``#1427 ARENA-DROP ... dropped_without_l3`` total counts it."""
    try:
        from flliper.srt.mem_cache.pool_host.arena_pool import ArenaMHAHostPool as _P

        _P._257_dropped_without_l3 = getattr(_P, "_257_dropped_without_l3", 0) + int(n)
    except Exception:  # noqa: BLE001
        pass
    HAND_STATS["dropped_without_l3"] = HAND_STATS.get("dropped_without_l3", 0) + int(n)


def _hand_still_ours(arena: Any, slot: int, gen) -> tuple:
    """S109-A8/A8-N1: is ``slot`` still the candidate -- EVICTING under ``gen``? Stamps it against the aged reaper
    first (``ShmArena.touch_evicting``: the reaper re-reads touched_ms after its CAS and backs off), so a True stays
    true for the stale age. ``(ok, state, generation)``."""
    try:
        touch = getattr(arena, "touch_evicting", None)
        touched = bool(touch(int(slot), gen)) if callable(touch) else True
        st = int(arena.slot_states([slot])[0])
        g = int(np.asarray(arena.slot_gens_np([slot]))[0]) if gen is not None else None
    except Exception:  # noqa: BLE001 -- cannot tell: never copy into an unknown slot
        return False, -1, None
    return (touched and st == 3 and (gen is None or g == int(gen))), st, g


def _void_copy(backend: Any, arena: Any, stem: Optional[str]) -> None:
    """S109-A8-N1 backstop: the slot stopped being the candidate WHILE its copy ran (the copy outlived the stale
    age) -- the file written under the old stem may hold new bytes: unlinked, struck from the LRU and the
    index, the record voided (the hand-over thread, never the scheduler)."""
    if not stem:
        return
    try:
        path = backend._sharded_path(stem)
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        ev = getattr(backend, "_evictor", None)
        if ev is not None and callable(getattr(ev, "forget", None)):
            ev.forget([stem])
        idx = getattr(backend, "_l3idx", None)
        if idx is not None and callable(getattr(idx, "remove", None)):
            idx.remove([stem])
        invalidate_stems(arena, [stem])
    except Exception as exc:  # noqa: BLE001 -- named; the counters say it happened
        logger.warning("S109-A8-N1 EVICT-HANDOVER void of %s failed: %r", stem, exc)


def _hand_drain() -> int:
    from flliper.srt.mem_cache.storage.file.hicache_arena import free_evicted_named

    with _HAND_LOCK:
        work, _HAND[:] = list(_HAND), []
    done = 0
    for item in work:
        arena, backend, cand, why = item[:4]
        gen = item[4] if len(item) > 4 else None
        if _PROMOTE:
            _promote_drain()                       # re-review (low): a promotion never waits behind a long drain
        # S109-A8 (re-review): still OUR candidate? EVICTING under the generation the clock saw. A slot the aged
        # reaper (arena_reap_stale, 60 s) freed -- and a new claim may have filled -- is never copied (new bytes under
        # the old stem: the READ-DEPTH 1014 class); its page left L2 without a copy: dropped_without_l3.
        # S109-A8-N1: the check STAMPS the slot first (touch_evicting), so the reaper cannot take it between this
        # check and the copy below.
        ok_slot, st, g = _hand_still_ours(arena, cand[0], gen)
        if not ok_slot:
            HAND_STATS["reaped"] = HAND_STATS.get("reaped", 0) + 1
            _dropped_without_l3(1)
            logger.warning("S109-A8 EVICT-HANDOVER slot=%d why=%s state=%d gen=%s/%s: reaped or re-claimed before its "
                           "copy -- not copied (no new bytes under the old stem); dropped_without_l3=1 (total %d)",
                           cand[0], why, st, g, gen, HAND_STATS["dropped_without_l3"])
            continue
        try:
            stem = (getattr(arena, "_stems", None) or {}).get((int(cand[1]), int(cand[2]))) or arena.slot_stem(cand[0])
        except Exception:  # noqa: BLE001
            stem = None
        secure = getattr(backend, "arena_secure_to_disk", None)
        ok = False
        res = {}
        if callable(secure):
            try:
                res = secure(arena, [cand], writer="evict_handover") or {}
                ok = not int(res.get("lost", 0) or 0) and int(res.get("on_disk", 0) or 0) + \
                    int(res.get("written", 0) or 0) >= 1
            except Exception as exc:  # noqa: BLE001 -- the slot stays EVICTING, named
                logger.warning("S109-A3 EVICT-HANDOVER copy raised for slot %d: %r", cand[0], exc)
        # S109-A8-N1 backstop: the copy outlived the stamp (> the stale age) and the slot moved meanwhile
        still, st2, g2 = _hand_still_ours(arena, cand[0], gen)
        if not still:
            if int(res.get("written", 0) or 0):
                _void_copy(backend, arena, stem)
                HAND_STATS["voided"] = HAND_STATS.get("voided", 0) + 1
            HAND_STATS["reaped"] = HAND_STATS.get("reaped", 0) + 1
            _dropped_without_l3(1)
            logger.warning("S109-A8-N1 EVICT-HANDOVER slot=%d why=%s state=%d gen=%s/%s: the slot moved WHILE its copy "
                           "ran -- the copy is voided (written=%s), dropped_without_l3=1 (total %d)", cand[0], why, st2,
                           g2, gen, res.get("written", 0), HAND_STATS["dropped_without_l3"])
            continue
        if ok:
            freed = free_evicted_named(arena, [cand[0]], "evict_handover")
            if freed is None or int(freed) >= 1:   # S109-A8-N2: counted only when the free really happened
                HAND_STATS["freed"] += 1
                done += 1
            else:
                HAND_STATS["free_refused"] = HAND_STATS.get("free_refused", 0) + 1
                logger.warning("S109-A8-N2 EVICT-HANDOVER slot=%d why=%s: copied, but the generation-bound free was "
                               "refused (the slot moved after the copy) -- not counted freed", cand[0], why)
        else:
            HAND_STATS["copy_failed"] += 1
            _dropped_without_l3(1)
            logger.warning("S109-A3 EVICT-HANDOVER slot=%d why=%s: no L3 copy could be made -- kept EVICTING, the aged "
                           "reaper frees it without a copy: dropped_without_l3=1 (total %d)", cand[0], why,
                           HAND_STATS["dropped_without_l3"])
    return done


# ---------------------------------------------------------------------------------------------------------------------
# S109-A6 (re-review R8, ZERO-ANCHOR 1015): a page that leaves L2 because L3 holds it makes that L3 file the ONLY copy
# -- it must be the youngest in the store's LRU (``HiCacheFile._l3_refresh_kept``, in-memory form), or the LRU takes
# exactly it next (pdflip-40-179: lost from BOTH tiers). The old writer form promoted inside ``arena_secure_to_disk``;
# the scheduler forms (``check``, ``verify_candidates``, ``secure_rows_to_l3``, the S39 child anchors) only QUEUE the
# stems here; the hand-over thread promotes them (the evictor's lock is never taken on the scheduler thread). Only the
# eviction OWNER keeps an LRU (review anchor0 B1): elsewhere this is a no-op, as before.
_PROMOTE: dict = {}
PROMOTE_MAX = 262144
PROMOTE_STATS = {"queued": 0, "refreshed": 0, "missed": 0, "overflow": 0}


def _by_age(backend: Any) -> bool:
    """Does this process keep the store's files in the order of their use (the owner of the directory alone)?"""
    return bool(getattr(getattr(backend, "_evictor", None), "enabled", False)) and callable(getattr(backend, "_l3_refresh_kept", None))


def promote(arena: Any, slots, backend: Any = None) -> int:
    """Queue the L3 LRU promotion of ``slots``' stems (memory: ``slot_stem``); never I/O, never the evictor lock."""
    if backend is None:
        backend = getattr(arena, "_l3sec_backend", None)
    if not _by_age(backend):
        return 0
    stems = []
    for x in slots:
        try:
            st = arena.slot_stem(int(x))
        except Exception:  # noqa: BLE001
            st = None
        if st:
            stems.append(st)
    return rely_on(backend, stems)


def rely_on(backend: Any, stems) -> int:
    """:func:`promote` for pages by their files' names: somebody lets go of another copy of them, their files are to be the youngest of the store, and until they are the cap leaves them alone (:func:`relied_on`)."""
    if not stems or not _by_age(backend):
        return 0
    with _HAND_LOCK:
        ent = _PROMOTE.get(id(backend))
        if ent is None:
            ent = _PROMOTE[id(backend)] = (backend, {})
        if len(ent[1]) + len(stems) > PROMOTE_MAX:
            PROMOTE_STATS["overflow"] += len(stems)
            logger.warning("S109-A6 L3-PROMOTE queue full (%d): %d stems not promoted", len(ent[1]), len(stems))
            return 0
        for st in stems:
            ent[1][st] = None                      # insertion order = release order (the LRU's order of touches)
        PROMOTE_STATS["queued"] += len(stems)
    _hand_thread_start()
    return len(stems)


def relied_on(backend: Any, stem: str) -> bool:
    """FORMHP-L2-ROOM: does this page leave host RAM right now because its file is there? From the release until the file is the youngest of the store (``_promote_drain``, a second at most) the cap may not take it.
    Asked by the evictor under its lock, after it took the page out of the index: a look into a dict, no lock."""
    ent = _PROMOTE.get(id(backend))
    return ent is not None and stem in ent[1]


def _promote_drain() -> int:
    with _HAND_LOCK:
        work = [(b, d, list(d)) for b, d in _PROMOTE.values() if d]
    n = 0
    for backend, named, stems in work:
        try:
            # S109-A6-M: a stem no longer in the LRU when the drain comes was taken in the window between the
            # release and its promotion (missed)
            lru = getattr(getattr(backend, "_evictor", None), "_lru", None)
            if lru is not None:
                PROMOTE_STATS["missed"] += sum(1 for st in stems if st not in lru)
            n += int(backend._l3_refresh_kept(stems, mtime=False) or 0)
        except Exception as exc:  # noqa: BLE001 -- recency is best effort, named
            logger.warning("S109-A6 L3-PROMOTE failed for %d stems: %r", len(stems), exc)
        with _HAND_LOCK:
            for st in stems:                       # (only now: until here the evictor kept its hands off them)
                named.pop(st, None)
    PROMOTE_STATS["refreshed"] += n
    return n


STATS_LOG_S = 60.0
_STATS_LAST = {"t": 0.0, "snap": None}


def stats_line(force: bool = False) -> Optional[str]:
    """S109-A6-M / A5-M: one throttled line with every S109 counter (promotion, hand-over, quiesce wake-up, L3 LRU
    takes of L2 pages) -- at most every STATS_LOG_S, and only when something moved."""
    import time as _t

    now = _t.monotonic()
    snap = (tuple(PROMOTE_STATS.values()), tuple(HAND_STATS.values()), tuple(QUIESCE_STATS.values()),
            tuple(LRU_L2_STATS.values()))
    if not force and (now - _STATS_LAST["t"] < STATS_LOG_S or snap == _STATS_LAST["snap"]):
        return None
    _STATS_LAST["t"], _STATS_LAST["snap"] = now, snap
    line = ("S109 L3-STATS promote queued=%d refreshed=%d missed=%d overflow=%d | handover queued=%d freed=%d "
            "free_refused=%d copy_failed=%d reaped=%d voided=%d dropped_without_l3=%d | quiesce n=%d queued=%d | lru_took_l2 n=%d "
            "bytes=%d" % (PROMOTE_STATS["queued"], PROMOTE_STATS["refreshed"], PROMOTE_STATS["missed"],
                          PROMOTE_STATS["overflow"], HAND_STATS["queued"], HAND_STATS["freed"],
                          HAND_STATS["free_refused"], HAND_STATS["copy_failed"], HAND_STATS["reaped"], HAND_STATS["voided"],
                          HAND_STATS["dropped_without_l3"], QUIESCE_STATS["n"], QUIESCE_STATS["queued"],
                          LRU_L2_STATS["n"], LRU_L2_STATS["bytes"]))
    logger.info(line)
    return line


def _hand_loop() -> None:
    while True:
        try:
            _HAND_WAKE.wait(1.0)
            _HAND_WAKE.clear()
            if _PROMOTE:
                _promote_drain()                   # S109-A6: before a hand-over copy can make the LRU evict
            if _HAND:
                _hand_drain()
            stats_line()                           # S109-A6-M: throttled, only when a counter moved
        except Exception as exc:  # noqa: BLE001 -- the writer never dies
            logger.warning("S109-A3 EVICT-HANDOVER loop error: %r", exc)
