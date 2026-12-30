"""
Copyright 2026 SGLang Team
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Slot allocator for the Mamba state pool.

Mamba caches one whole state tensor per request, so the allocator hands out
fixed-size slots (1 per request) rather than paged token KV indices.  The
underlying tensor storage lives in ``MambaPool``; this class owns only the
free-slot bookkeeping.
"""

from __future__ import annotations

from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin, gated_pin_if as _gated_pin_if  # capgate-1103: capture-unsafe pinned alloc under the gate
import logging
import os
import sys
import traceback
from typing import Any, Iterator, Optional, Sequence

import torch

from flliper.srt.mem_cache import home_stream as _home
from flliper.srt.mem_cache.allocator.base import note_drawn

logger = logging.getLogger(__name__)

#: FORMHP-ALLOC-NOSYNC (formhp-a0-allocsync-1104): the allocator half of the P-NOSYNC cache path, on its own
#: switch. Form B sets neither FLLIPER_PDFLIP_P_NOSYNC nor FLLIPER_PDFLIP_D_CACHE_NOSYNC (neither the launcher's
#: mk_create_args_formb.sh nor boot_formb.sh), so ``cache_path_nosync_on`` alone left this allocator in the blocking
#: scalar-write branch -- 230bo: ``FORMHP-PFGAP pass=353 sched_ms=8110.9 prep_ms=7993.4``, py-spy on the
#: scalar H2D of ``free`` behind the walk's own D2H chain (MAMBA-SNAPSHOT-FENCE). Deliberately ONLY this allocator:
#: the other cache-path sites of ``cache_path_nosync_on`` (mapping write, #924D note, row check, move_indices) stay
#: on their groups' switches. Default ON; ``0`` restores the blocking scalar write (bisect).
ALLOC_NOSYNC_ENV = "FLLIPER_FORMHP_ALLOC_NOSYNC"


def alloc_nosync_on() -> bool:
    """FORMHP-ALLOC-NOSYNC (default ON): the slot ledger is written with ``index_fill_`` -- device scalar, no H2D,
    no ``cudaStreamSynchronize``; bit-equal ledger. Read per call (env fallback like ``formhp_pfpause.on``), so a
    test can flip it."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_ALLOC_NOSYNC.get())
    except Exception:  # noqa: BLE001 -- env layer not up: the variable itself
        raw = str(os.environ.get(ALLOC_NOSYNC_ENV, "") or "").strip().lower()
        return raw not in ("0", "false", "no", "n")


# ---- #924D: the per-request slot trail that decides ----------------
#
# is "a long-context probe answered with an OLDER probe's answer" (O-1
# FAIL on boots 8 and 10). Two carriers can produce it and the boot logs cannot
# tell them apart: mamba slot ALIASING -- the tree resumes from a slot
# alloc() has already handed to somebody else) or a host backup filed under the
# wrong key. The discriminator is the slot ID, printed once per request at each
# station of its state's life. If the B probe's decode slot equals the slot
# A1's tree node still names the sibling; if it does not
# is a separate carrier and stays open.
#
# BOUNDED BY CONSTRUCTION -- per (rid, station), never per step, with a global
# cap. The denominator is printed with the cap line so a missing rid can never
# be read as "that station was not reached".
#: THE SLOT TRAIL SYNCHRONISES THE GPU.  `note_924d` and
#: `_note_slot_event` call `.tolist()` on a CUDA index tensor, and `free()`
#: indexed with a boolean mask -- each is a device sync in the SCHEDULER
#: thread, which then waits for every prefill kernel already queued.
#: MEASURED (py-spy, boot weg2xsn223, PP0, 90 s over three 100k prefills):
#: 284 of 3516 samples inside `_do_alloc` at the trail line, reached from
#: stash_chunked_request -> cache_unfinished_req -> _alloc_mamba_slot; the
#: #1466 PASS-STALL stamp read schedule_ms=350-430 three times per request
#: change (the whole seconds without a forward on all P ranks).  The trail
#: is opt-in (FLLIPER_MAMBA_SLOT_TRAIL=1); the double-free refusal stays,
#: evaluated through a CUDA event once the mask is complete, never by
#: waiting for it.
SLOT_TRAIL_ENV = "FLLIPER_MAMBA_SLOT_TRAIL"
_SLOT_TRAIL = os.environ.get(SLOT_TRAIL_ENV, "") == "1"


def slot_trail_on() -> bool:
    """Whether ``note_924d`` records anything. A caller whose ``extra=`` text
    reads a CUDA tensor (``.tolist()``) asks this first under P-NOSYNC: the
    argument is evaluated before ``note_924d`` can decline, so an off trail
    still paid the device sync."""
    return _SLOT_TRAIL


_924D_SEEN: set = set()
_924D_SEQ = 0
_924D_CAP = 8192
_924D_SUPPRESSED = 0


def note_924d(station: str, *, rid=None, slot=None, node_id=None, extra: str = "", dedup: bool = True) -> None:
    """One ``#924D`` line per (subject, station). Never raises.

    THE SUBJECT IS THE RID WHERE THERE IS ONE AND THE NODE OTHERWISE, and that
    is not a convenience: ``write_backup`` carries no request (it is driven off
    the tree, not off a batch), so keying the backup station on the rid would
    collapse EVERY backup in the process into a single ``rid=None`` line and
    the trail would silently lose the station that names which node holds which
    slot -- the very join needs.
    """
    global _924D_SUPPRESSED
    if not _SLOT_TRAIL:
        return  # opt-in -- `.tolist()` on a CUDA slot is a device sync
    try:
        subject = str(rid) if rid is not None else f"node{node_id}"
        # #Q0-trail: LIFECYCLE STATIONS MUST NOT DEDUP. The (subject, station)
        # key prints ONE line per pair, which is right for a census and WRONG
        # for a trail: a request that allocates a ping-pong buffer TWICE shows
        # one alloc line, and the second -- the one that strands the first
        # pair -- is silently dropped. Measured on boot weg2sn5r: the trail
        # read as complete (alloc [27,28] ... free [9,8]) while the write that
        # swapped them was suppressed by this very key.
        global _924D_SEQ
        if dedup:
            key = (subject, station)
        else:
            _924D_SEQ += 1
            key = (subject, station, _924D_SEQ)
        if key in _924D_SEEN:
            return
        if len(_924D_SEEN) >= _924D_CAP:
            _924D_SUPPRESSED += 1
            if _924D_SUPPRESSED in (1, 100) or _924D_SUPPRESSED % 10000 == 0:
                logger.warning(
                    "#924D CAP REACHED: %d station event(s) suppressed after "
                    "%d distinct (rid, station) pairs. Absence of a rid below "
                    "this line is the cap, not the station.",
                    _924D_SUPPRESSED,
                    _924D_CAP,
                )
            return
        _924D_SEEN.add(key)
        if slot is not None and hasattr(slot, "reshape"):
            slot = [int(x) for x in slot.reshape(-1).tolist()]
        logger.info(
            "#924D station=%s rid=%s mamba_slot=%s node=%s%s",
            station,
            subject,
            slot,
            node_id,
            f" {extra}" if extra else "",
        )
    except Exception:  # noqa: BLE001 - an instrument may never break the pool
        pass


class MambaSlotDoubleFree(RuntimeError):
    """A Mamba state slot was returned to the free list twice.

    Named rather than generic because the free list is a bare
    ``torch.cat``: a duplicate is REPRESENTABLE, and the next ``alloc`` hands
    the same state slot to two requests. Two requests sharing a Mamba state is
    a wrong answer that never crashes -- the class the on-idle ledger only ever
    saw minutes later, as an unattributable ``available=23`` on a 20-slot pool,
    with the duplicate already collapsed by the diagnosis's own ``set()``.
    """


class MambaZonePendInvalid(RuntimeError):
    """formhp-mambaneg-1110: a zone shrink was armed (``zone_pend``) over ids the pool cannot have: a range above its zone's cap, a cap above the pool.

    Named at the ARMING, with the stack of whoever armed it: the host count ``_zone_pend_n`` is subtracted from the free count, so an impossible range reads as
    ``available = -7844`` in a pool of 105 (7xc5) and surfaces only at the next ``alloc_req_slots`` -- far from the cause (a pair counter that had been
    inflated to 993 pairs for a zone of 3)."""


class MambaCounterNegative(RuntimeError):
    """formhp-mambaneg-1110: ``available_size`` would be below zero because more zone ids are pending than the pool has -- a counter no valid arming can produce.

    A SMALL negative value with a valid pending shrink (ids of the range still in use: the map thread reports STRANDED and unpends) stays an ordinary refusal; this is
    the impossible one."""


def _zone_order_env_on() -> bool:
    """formhp-seatmap-1113: ``FLLIPER_FORMHP_SEAT_ZONE_ORDER`` (default ON; 0 = the old free-list order). Called once per allocator (``set_seat_lowest``)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_SEAT_ZONE_ORDER.get())
    except Exception:  # noqa: BLE001 -- the env layer is not up (a bare unit harness): the variable itself, default ON
        return str(os.environ.get("FLLIPER_FORMHP_SEAT_ZONE_ORDER", "") or "").strip().lower() not in ("0", "false", "no", "off")


#: formhp-seatmap-1113 v2 (A1): permanent host ids kept at the FRONT of the host section for an ``alloc_hot`` that overflows its hot ids (0 = none: the overflow takes the zone's highest id)
_ZONE_OVERFLOW_FRONT = 4


def _made_of(ids: Sequence[int], like: torch.Tensor) -> torch.Tensor:
    """``ids`` as a tensor of ``like``'s kind, filled on the card (a copy from the host would be waited for)."""
    one = [torch.full((1,), int(v), dtype=like.dtype, device=like.device) for v in ids]
    return one[0] if len(one) == 1 else torch.cat(one)


class MambaSlotAllocator:
    """Manages the free-list of Mamba pool slot indices.

    Unlike ``BaseTokenToKVPoolAllocator`` which is designed for per-token KV
    pages, Mamba slots are request-level (typically 1 slot per request).
    We keep the interface minimal and do NOT inherit the KV base class.
    """

    def __init__(self, size: int, device: str):
        self.size = size
        self.device = device
        # P-NOSYNC (managers/pdflip_p_overlap.py): no host wait on the stream in
        # alloc()/free(). `slot_used[idx] = True` on a CUDA tensor copies the
        # Python scalar host->device BLOCKING, i.e. cudaStreamSynchronize on the
        # schedule stream -- which holds the fence of the forward that is still
        # running (py-spy weg2xsn422 PP0: 1731 of 2357 samples on that line,
        # #PGAP anchor 409-604 ms per 4096 chunk). Read once; off = unchanged.
        # D-CACHE-NOSYNC: group D asks the same cache-path switch.
        from flliper.srt.managers.pdflip_p_overlap import cache_path_nosync_on

        # FORMHP-ALLOC-NOSYNC (see ALLOC_NOSYNC_ENV): the group switches OR the Form-B allocator switch pick the
        # same proven index_fill_ branch; unset envs = ON through the Form-B half.
        self._nosync = cache_path_nosync_on() or alloc_nosync_on()
        # Active preallocated batch for `alloc_group_begin` / `alloc_group_end`.
        # When non-None, `alloc(1)` consumes the next slot from this iterator
        # instead of calling `_do_alloc(1)` per request. Reset to None outside
        # a group window so `alloc` falls through to the per-call path.
        self._alloc_iter: Optional[Iterator] = None
        self.clear()

    def available_size(self) -> int:
        pend = self._zone_pend_n()
        n = len(self.free_slots) - pend
        if n < 0 and pend > int(self.size):
            # formhp-mambaneg-1110: more pending zone ids than the pool has slots cannot come from a valid ``zone_pend`` (it refuses that at the arming): named here, with the
            # numbers, at the first read -- not as ``mamba_available=-7844`` at the next alloc_req_slots
            raise MambaCounterNegative(
                f"mamba available_size would be {n}: pending zone ids {pend} > pool size {int(self.size)} (free list {len(self.free_slots)}, pending ranges "
                f"{self.zone_pend_ranges()}) -- the pending ranges were written around zone_pend or an older counter ran away"
            )
        return n

    def schedulable_available_size(self) -> int:
        """Planner-facing free count. Identity to ``available_size`` for the
        static pool (slot-count and byte-coordinated views coincide); the shared
        ``UnifiedMambaSlotAllocator`` overrides it with the byte-coordinated view.
        Lets ``alloc_req_slots`` call it uniformly without a getattr fallback."""
        return self.available_size()

    def alloc_group_begin(self, num_reqs: int):
        """Pre-allocate a batch of slots for match_prefix to amortize overhead."""
        # (side finding, own class -- a LEAK, not a double free):
        # dropping a still-open group's iterator discards its un-consumed
        # slots WITHOUT returning them. They stay `slot_used=True` and are on
        # no free list, i.e. exactly the `leaked_mamba_pages` shape the on-idle
        # ledger reports minutes later with nothing left to attribute it to.
        # The single production caller (scheduler.py:10002) pairs begin/end
        # under a carried refusal, so this is unreachable today -- but
        # an exception escaping between the two makes it reachable without any
        # edit to this file, and the correct answer is not "assume the pair".
        self.alloc_group_end()
        if self._last_above() is not None:
            # FORMHP-STATECACHE: a pre-drawn slot would serve whichever ``alloc(1)`` comes next -- an active state
            # (hot) or a track snapshot / anchor (cold) alike; the pool is small, the draw per call is cheap.
            # (:meth:`watch`: with few slots free it would be one that is filled, and would go back unused)
            return
        if num_reqs > 0:
            result = self._do_alloc(num_reqs)
            if result is not None:
                self._alloc_iter = iter(result.split(1))

    def alloc_group_end(self):
        """Return any unused pre-allocated slots from the current group."""
        if self._alloc_iter is not None:
            remaining = list(self._alloc_iter)
            if remaining:
                self.free(torch.cat(remaining))
        self._alloc_iter = None

    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        if self._alloc_iter is not None and need_size == 1:
            slot = next(self._alloc_iter, None)
            if slot is not None:
                return slot
        return self._do_alloc(need_size)

    # ---- FORMHP-STATECACHE (formhp_statecache.py): ids 1..hot_limit have VRAM pages, every id above has pinned host
    # RAM behind the same addresses. ACTIVE states (a request's own slot, its prefix-resume COW target, its host
    # load-back target) take ``alloc_hot``; everything else (track snapshots, donation replacements, anchors) the plain
    # ``alloc``. Off (no limit set): ``alloc_hot`` IS ``alloc`` and the free list keeps its FIFO order.
    #
    # STRICT (after the Form B peer detach, ``formhp_statecache.strict_now``; review Q1 MUSS-1): a snapshot draw never
    # takes a VRAM id while the tree holds an evictable state -- it evicts the tree's LRU state itself first. Without it
    # the full tree of steady operation let every track / donation draw take the free VRAM ids and the next admissions'
    # active states landed in host RAM. The host does not know the free list's split without a device wait, so it
    # keeps LOWER BOUNDS (``_cold_lb`` / ``_hot_lb``): exact at ``set_hot_limit``, refreshed from the lagged census
    # (``note_census``), lowered by every draw, raised by every eviction it ran (the tree's states are host-RAM ids:
    # under STRICT nothing else ever enters the tree). A free of unknown kind is not counted -- the bound only errs
    # low, which costs at most an LRU state evicted a round early, never a VRAM id given to a snapshot.
    # Before the detach (ranks are replicas) the draw is the pure count: no eviction, the back of the list.
    def set_hot_limit(self, hot: Optional[int]) -> None:
        self._hot_limit = None if hot is None else max(0, int(hot))
        self._order_free()
        self._reset_bounds()

    def _reset_bounds(self) -> None:
        """Exact class counts of the free list (a device reduction: boot / clear only)."""
        hl = getattr(self, "_hot_limit", None)
        if hl is None:
            return
        hot_free = int((self.free_slots <= hl).sum()) if self.free_slots.numel() else 0
        self._hot_lb = hot_free
        self._cold_lb = int(self.free_slots.numel()) - hot_free
        self._cls_drawn = getattr(self, "_cls_drawn", [0, 0])  # [hot-draw ids, cold-draw ids] since boot
        self._cls_evicted = getattr(self, "_cls_evicted", 0)

    def set_cold_strict(self, strict: Optional[Any], evict: Optional[Any]) -> None:
        """``strict()`` -> bool (read per draw: the detach flips it), ``evict(n)`` -> tree states evicted."""
        self._cold_strict, self._cold_evict = strict, evict
        self.__dict__.setdefault("_strict_counters", {"strict_evicted": 0, "strict_short": 0})

    def census_mark(self) -> tuple:
        """The draw/evict counters at a census issue (``note_census`` subtracts what came after)."""
        d = getattr(self, "_cls_drawn", [0, 0])
        return (int(d[0]), int(d[1]), int(getattr(self, "_cls_evicted", 0)))

    def note_census(self, hot_free: int, cold_free: int, mark: tuple) -> None:
        """The lagged census (free hot / host-RAM ids as of ``mark``): the bounds become at least what it proves."""
        if getattr(self, "_hot_limit", None) is None:
            return
        d0, d1, ev = self.census_mark()
        hot_lb = int(hot_free) - (d0 - int(mark[0]))
        cold_lb = int(cold_free) - (d1 - int(mark[1])) + (ev - int(mark[2]))
        # a hot draw past the hot bound may have taken host-RAM ids (counted in d1 by ``_do_alloc``)
        self._hot_lb = max(int(getattr(self, "_hot_lb", 0)), hot_lb)
        self._cold_lb = max(int(getattr(self, "_cold_lb", 0)), cold_lb)

    @property
    def hot_limit(self) -> Optional[int]:
        return getattr(self, "_hot_limit", None)

    def alloc_hot(self, need_size: int) -> Optional[torch.Tensor]:
        """An active state's slot: the least recently freed hot id (a host-RAM id only when every hot id is taken --
        correct, slower; counted by ``formhp_statecache``)."""
        if getattr(self, "_hot_limit", None) is None:
            return self.alloc(need_size)
        got = self._do_alloc(need_size, hot=True)
        if got is not None:
            from flliper.srt import formhp_statecache as _sc

            _sc.note_hot_alloc(got)
        return got

    def _strict_make_room(self, need_size: int) -> None:
        """STRICT: before a snapshot draw the host-RAM part must provably hold ``need_size`` free ids -- else the tree's
        LRU states go first (``_cold_evict``). Counted: ``strict_evicted`` (states evicted here), ``strict_short``
        (draws the bound could not cover even after the eviction: the tree had nothing evictable -- the back of the
        list may then be a VRAM id)."""
        strict = getattr(self, "_cold_strict", None)
        cold_lb = int(getattr(self, "_cold_lb", 0))
        if strict is None or need_size <= cold_lb or not strict():
            return
        ev = getattr(self, "_cold_evict", None)
        got = 0
        if ev is not None:
            try:
                got = int(ev(need_size - max(0, cold_lb)) or 0)
            except Exception:  # noqa: BLE001 -- the draw stays the pure count (named by the counter)
                got = 0
        self._cold_lb = cold_lb + got
        self._cls_evicted = int(getattr(self, "_cls_evicted", 0)) + got
        c = self.__dict__.setdefault("_strict_counters", {"strict_evicted": 0, "strict_short": 0})
        c["strict_evicted"] += got
        if need_size > self._cold_lb:
            c["strict_short"] += 1

    def set_cold_low_first(self, on: bool) -> None:
        """formhp-ankerzone-1130 (431): a snapshot / anchor draw takes the LOWEST free permanent host id (``_order_free``)."""
        self._cold_low_first = bool(on)
        self._order_free()

    def set_cold_grow(self, grow: Optional[Any], headroom: int = 0) -> None:
        """formhp-ankerzone-1130 (431): ``grow(need) -> ids added`` pins more host-RAM ids (``formhp_statecache.anchor_grow`` raises the zone "anchor");
        asked before a snapshot draw whose bound of free host-RAM ids is below ``need + headroom`` -- BEFORE the STRICT eviction."""
        self._cold_grow = grow
        self._cold_grow_headroom = max(0, int(headroom))

    def _cold_grow_first(self, need_size: int) -> None:
        g = self.__dict__.get("_cold_grow")
        if g is None or "anchor" not in self._zones_map():
            return   # no zone, or every group has its pages
        want = int(need_size) + int(self.__dict__.get("_cold_grow_headroom", 0))
        lb = int(getattr(self, "_cold_lb", 0))
        if lb >= want:
            return
        try:
            g(want - lb)   # the limit rises inside (``set_zone_limit``: the bound rises with it)
        except Exception:  # noqa: BLE001 -- named by the grower; the draw goes on (the STRICT eviction is next)
            pass

    def hot_free_count(self) -> int:
        """Free hot ids (a device reduction: instruments only)."""
        hl = getattr(self, "_hot_limit", None)
        if hl is None:
            return len(self.free_slots)
        return int((self.free_slots <= hl).sum())

    def _order_free(self) -> None:
        """Hot ids first, host-RAM ids last, each group in its free order (a stable sort: no host wait, no data-
        dependent shape). The same for slots that were filled for somebody who has not come yet (:meth:`watch`)."""
        hl = self._last_above()
        if hl is None or self.free_slots.numel() <= 1:
            return
        if getattr(self, "_seat_lowest", False):
            # formhp-seats-1109: the hot ids ASCENDING (an active draw takes the LOWEST free id: with n states in use the
            # lowest free id is <= n + 1, so the ids a seat count can reach are a prefix -- the top seat pairs fall free first);
            # the host-RAM ids keep their free order behind them. One device sort, no host wait.
            fs = self.free_slots
            pos = torch.arange(fs.numel(), dtype=fs.dtype, device=fs.device)
            key = torch.where(fs <= hl, fs, int(hl) + 1 + pos)
            tz = self._track_zone_for_order()
            if tz is None and self.__dict__.get("_cold_low_first"):         # (no seats' track zone, slots in one piece: the host ids LOWEST FIRST at the back, the top ones stay free and can go back)
                key = torch.where(fs <= hl, fs, int(hl) + 1 + int(self.size) + 1 - fs)
            if tz is not None:
                # formhp-seatmap-1113 (K1F 0952ba6f47_1113_144518: 26 of 29 STRANDED were TRACK ids only -- 'hot ids [], track ids [11, 17]' -- and the PR3B3 log 22 of 24): the ids
                # of a pair that was just MAPPED join the free list at its BACK (``set_zone_limit`` raise = ``cat``), and a snapshot / anchor / ping-pong draw takes from the back --
                # so the first states the next draws made (tree anchors live long) landed in the pair's track range and held its VRAM pair hostage at the next shrink.
                # Order now: hot ids ascending | FRONT = the first ``_ZONE_OVERFLOW_FRONT`` permanent host ids (an ``alloc_hot`` that has run out of hot ids takes from the
                # front: v2 A1, review -- else it took the highest mapped track id = the next shrink pair) | the zone's own ids, DESCENDING (the back of this section = the
                # lowest pair's ids, so the higher pairs stay free for the shrink) | every other permanent host id (BACK: the snapshot / anchor draws take these first).
                zlo, zcap = tz
                k = int(_ZONE_OVERFLOW_FRONT)
                w = int(zcap) - int(zlo)
                cold = fs > int(hl)
                in_zone = cold & (fs > int(zlo)) & (fs <= int(zcap))
                is_perm = cold & ~in_zone
                rank = torch.cumsum(is_perm.to(torch.int64), 0) - 1       # position among the permanent ids in their current free order (device op, no read)
                front = is_perm & (rank < k)
                zkey = int(hl) + 1 + k + (int(zcap) - fs)
                # formhp-ankerzone-1130 (431): with the anchor zone the permanent host ids go LOWEST FIRST (the back = the lowest id), so the zone's top groups
                # stay free and can go back to the OS; else their free order as before
                tail = (int(self.size) + 1 - fs) if self.__dict__.get("_cold_low_first") else pos
                key = torch.where(fs <= hl, fs, torch.where(in_zone, zkey, torch.where(front, int(hl) + 1 + rank, int(hl) + 1 + k + w + tail)))
            pend = self.__dict__.get("_zone_pend")
            if pend:  # the pending zones' ids first (below every other key): the draws skip exactly that many entries
                big = int(self.size) + int(fs.numel()) + 8
                for lo, hi, _cap in pend.values():
                    key = torch.where((fs > int(lo)) & (fs <= int(hi)), fs - big, key)
            self.free_slots = fs[torch.argsort(key, stable=True)]
            return
        key = (self.free_slots > hl).to(torch.int8)
        self.free_slots = self.free_slots[torch.argsort(key, stable=True)]

    def _do_alloc(self, need_size: int, hot: bool = False) -> Optional[torch.Tensor]:
        self._drain_double_free_checks()  # read completed answers, never wait
        self._drain_oor()  # §53: a completed out-of-range answer purges the free list BEFORE this draw
        hl = getattr(self, "_hot_limit", None)
        if hl is not None and not hot:
            self._cold_grow_first(need_size)
            self._strict_make_room(need_size)
        zp_n = self._zone_pend_n()  # formhp-seats-1109: ids of a zone about to be unmapped sit at the FRONT of the free list; no draw takes them
        if need_size > len(self.free_slots) - zp_n:
            return None
        if hl is not None and not hot:
            # FORMHP-STATECACHE: the free list is ordered hot ids first, host-RAM ids last (``_order_free``); a
            # snapshot / anchor / donation slot comes from the back (a hot id only when every host-RAM id is taken --
            # under STRICT only when the tree had nothing evictable)
            select_index = self.free_slots[len(self.free_slots) - need_size:]
            self.free_slots = self.free_slots[: len(self.free_slots) - need_size]
            self._cold_lb = max(0, int(getattr(self, "_cold_lb", 0)) - need_size)
            self._cls_drawn[1] += need_size
        else:
            if zp_n:
                select_index = self.free_slots[zp_n: zp_n + need_size]
                self.free_slots = torch.cat((self.free_slots[:zp_n], self.free_slots[zp_n + need_size:]))
            else:
                select_index = self.free_slots[:need_size]
                self.free_slots = self.free_slots[need_size:]
            if hl is not None:
                hot_lb = int(getattr(self, "_hot_lb", 0))
                past = max(0, need_size - max(0, hot_lb))  # ids that may have come from the host-RAM part
                self._hot_lb = max(0, hot_lb - need_size)
                if past:
                    self._cold_lb = max(0, int(getattr(self, "_cold_lb", 0)) - past)
                self._cls_drawn[0] += need_size - past
                self._cls_drawn[1] += past
        # §53 (230dy, gpucore.800: index_fill_ on this 1-byte ledger with ONE out-of-range index asserted on the card and took
        # the host down): a drawn id outside 1..size never reaches the ledger fill -- it is routed to the dummy row 0 (put back to False) and
        # named (``alloc_masked`` + the first id with its stack, read on the side when the event completed; no sync here)
        okm = (select_index > 0) & (select_index < self.slot_used.numel())
        fill = torch.where(okm, select_index, torch.zeros_like(select_index))
        note_drawn(self, fill)
        if self._nosync:
            self.slot_used.index_fill_(0, fill, True)  # device scalar, no H2D
        else:
            self.slot_used[fill] = True
        self.slot_used[0:1].fill_(False)  # slot 0 is the dummy row: never used (a masked id landed there); a view fill, no scalar H2D
        self._defer_oor_check(select_index, okm.logical_not(), "alloc")
        self._drain_oor()
        self._note_slot_event(select_index, "ALLOC")
        return select_index

    # ---- OWNERSHIP PROVENANCE, the half's instrument was missing.
    #
    # `_refuse_double_free` names its stack "Releasing caller" -- and that is the
    # SECOND releaser, the one that merely arrived last. The FIRST releaser, who
    # actually let go of a slot it did not own (or failed to clear the reference
    # that let someone else let go again), was recorded NOWHERE. Six boots of
    # this defect (1046cut 21, 1048fix 24, 1049n9 12, 1050fix 6, 1050dev 42,
    # 1033edge 3) produced 108 events and not one of them names the offender.
    # Same class as the health-check line that named the detokenizer: the
    # instrument names the visible party, not the responsible one.
    #
    # AND IT MUST DISTINGUISH TWO DIFFERENT DEFECTS THAT LOOK IDENTICAL HERE:
    #   * plain double free  -- freed twice with no alloc in between; the second
    #     releaser holds a reference the first should have cleared.
    #   * USE-AFTER-RECYCLE  -- freed, RE-ALLOCATED to someone else, then freed
    #     again by the first owner's stale reference. This one is far worse: the
    #     slot is live for its new owner at the moment it is handed back to the
    #     free list, so alloc() will shortly serve it to a THIRD request while
    #     the second is still reading it. Distinguished by whether an ALLOC event
    #     sits between the two releases, which is why alloc is recorded too.
    #
    # Strings and ints only -- no tensors, no device work. The mamba pool is ~10
    # slots, so this is a dict of ~10 short entries; it cannot grow with load.
    _PROV_FRAMES = 9

    def _note_slot_event(self, index, kind: str) -> None:
        if not _SLOT_TRAIL:
            return  # opt-in -- `index.tolist()` is a device sync
        try:
            book = getattr(self, "_slot_provenance", None)
            if book is None:
                book = {}
                self._slot_provenance = book
            seq = getattr(self, "_slot_event_seq", 0) + 1
            self._slot_event_seq = seq
            if kind == "FREE":
                # (xsn190 py-spy): `traceback.format_stack` reads source
                # lines through linecache on EVERY free, and the idle PP loop
                # frees a probe slot ~1000x/s (alloc_group_end) -- the main
                # thread spent its idle time here. A raw frame walk records the
                # same provenance (file:line function) at microsecond cost.
                frames = []
                f = sys._getframe(1)
                while f is not None and len(frames) < self._PROV_FRAMES:
                    if f.f_code is not _home.FRAME:
                        frames.append(f"  {f.f_code.co_filename}:{f.f_lineno} {f.f_code.co_name}")
                    f = f.f_back
                where = "\n".join(reversed(frames))
            else:
                where = ""
            for slot in index.tolist() if hasattr(index, "tolist") else [index]:
                slot = int(slot)
                prev = book.get(slot)
                book[slot] = {
                    "kind": kind,
                    "seq": seq,
                    "where": where,
                    "prev_kind": None if prev is None else prev["kind"],
                    "prev_seq": None if prev is None else prev["seq"],
                    "prev_where": None if prev is None else prev["where"],
                }
        except Exception:  # noqa: BLE001 - provenance may never break the pool
            pass

    def _describe_slot_history(self, slot: int) -> str:
        book = getattr(self, "_slot_provenance", None)
        if not book or int(slot) not in book:
            return (
                "  slot %s: NO PROVENANCE RECORDED. It was neither allocated nor "
                "freed through this allocator since the last clear() -- so the "
                "reference the second releaser holds did not come from here."
                % slot
            )
        e = book[int(slot)]
        verdict = (
            "USE-AFTER-RECYCLE"
            if e["kind"] == "ALLOC"
            else ("DOUBLE FREE (no alloc in between)" if e["kind"] == "FREE" else "?")
        )
        head = (
            "  slot %s: %s. Last event before this release was %s (#%s); the "
            "event before that was %s (#%s)."
            % (slot, verdict, e["kind"], e["seq"], e["prev_kind"], e["prev_seq"])
        )
        if e["kind"] == "FREE" and e["where"]:
            return head + "\n  FIRST RELEASER (this is the offender):\n" + e["where"]
        if e["kind"] == "ALLOC" and e["prev_kind"] == "FREE" and e["prev_where"]:
            return (
                head
                + "\n  The slot was RE-ALLOCATED after that free and is LIVE for "
                "its new owner right now. Releaser BEFORE the re-alloc:\n"
                + e["prev_where"]
            )
        return head

    def free(self, free_index: torch.Tensor, own: Optional[Sequence[int]] = None):
        """``own`` (qwen-1226) = the numbers the giver was given, as the host has them (a tree node's: mamba_id_guard.own_ids). They are what goes back, made here, whatever has become of the tensor
        that held them; a tensor that says something else is named once the card has answered (kind "node" of the check below), and the lists are made anew. A number that lies in 1..size is no proof:
        a tensor whose memory got a new owner may as well hold 65, somebody else's slot."""
        if free_index.numel() == 0:
            return
        _home.read_here(free_index)
        self._drain_oor()
        if own is not None:
            said, free_index = free_index.reshape(-1), _made_of(own, free_index)
            self._defer_oor_check(said, said != free_index, "node", own)
        # Ids outside the ledger's span (the ``-1`` sentinel the ping-pong
        # track buffer carries, filtered at memory_pool.py:2213 but not
        # everywhere) would WRAP a bool tensor and answer the membership
        # question about the wrong slot. They are excluded from the ledger
        # rather than answered wrongly; the free list itself is unchanged.
        in_ledger = (free_index >= 0) & (free_index < self.slot_used.numel())
        # no boolean-mask indexing here (a device sync); out-of-ledger
        # ids are routed to slot 0, the unused dummy row (free_slots starts
        # at 1), and masked out of the double-free question.
        safe = torch.where(in_ledger, free_index, torch.zeros_like(free_index))
        self._defer_double_free_check(safe, in_ledger)
        # §53: an id outside 1..size (or the reserved 0) must not reach the free list -- the next draw would hand it out and the ledger fill
        # asserts on the card. Its free-list entry is purged once the side check answered (one host read, only when one occurred), and the
        # first such id is named with its releaser's stack (``free_oor``)
        if own is None:                          # (a number the host has noted lies in range: the question above is the sharper one)
            self._defer_oor_check(free_index, in_ledger.logical_not() | (free_index == 0), "free")
        if self._nosync:
            self.slot_used.index_fill_(0, safe, False)  # device scalar, no H2D
        else:
            self.slot_used[safe] = False
        # recorded AFTER the ledger update, so the book holds only
        # releases that genuinely flipped a slot True->False. A refused release
        # never becomes somebody's "first releaser".
        self._note_slot_event(safe, "FREE")
        if getattr(self, "_phase_limit", None) is not None:
            # H95c: a slot above the phase's limit goes back to the withheld
            # set, never to the free list (unreachable while the limit holds:
            # nothing above it is handed out)
            self._split_phase_withheld(torch.cat((self.free_slots, free_index)))
            self._drain_oor()
            return
        self.free_slots = torch.cat((self.free_slots, free_index))
        self._order_free()
        self._drain_oor()  # §53: on a CPU allocator the answer is there now (CUDA: when its event completed)

    # ---- H95c: the D phase's slot limit (pdflip/d_seat_vram.py) ---------------
    #
    # In a D phase of n < --d-bs seats only slots 1..L(n) have pages behind
    # them (the saver's span map). The allocator is what makes that safe: it
    # hands out nothing above L(n), so no kernel can index an unmapped slot.
    # The limit is a function of replicated inputs (n, the cap, this pool's
    # size and its ownership ledger), so every rank withholds the same slots.

    def _split_phase_withheld(self, candidates: torch.Tensor) -> None:
        limit = int(self._phase_limit)
        prev = getattr(self, "_phase_withheld", None)
        if prev is not None and prev.numel():
            candidates = torch.cat((candidates, prev))
        keep = candidates <= limit
        self.free_slots = candidates[keep]
        self._phase_withheld = candidates[~keep]
        note_drawn(self, self._phase_withheld)  # they lose their pages
        self._order_free()  # FORMHP-STATECACHE: a freed hot id goes to the front under a phase limit too

    def set_phase_limit(self, limit: Optional[int], seats: Optional[int] = None) -> bool:
        """Hand out only slots ``1..limit`` (None or >= size: all of them).
        False -- and nothing changed -- when a slot above ``limit`` is in use:
        its state is live and must stay reachable.

        ``seats`` (H95e): the phase's running-request cap n the limit was cut
        for (``d_seat_vram.on_wake``). The write-through pin budget reads it
        together with the limit (``mamba_pool_floor.mamba_phase_pin_budget``):
        the floor of a phase is n running requests, its pool is 1..limit.
        Replicated like the limit (the wake request's n)."""
        if limit is None or int(limit) >= int(self.size):
            withheld = getattr(self, "_phase_withheld", None)
            if withheld is not None and withheld.numel():
                self.free_slots = torch.cat((self.free_slots, withheld))
            self._phase_withheld = None
            self._phase_limit = None
            self._phase_seats = None
            self._order_free()
            return True
        limit = max(1, int(limit))
        self._drain_double_free_checks(wait=True)
        if bool(self.slot_used[limit + 1:].any()):
            return False
        self._phase_limit = limit
        self._phase_seats = None if seats is None else max(1, int(seats))
        self._split_phase_withheld(self.free_slots)
        return True

    # ---- formhp-seats-1109 (stage 2a): the seats' GROWTH ZONES ---------------------------------------------------------------
    #
    # A zone is an id range ``(lo, cap]`` whose pages (SSM VRAM of the hot ids, pinned host RAM of the seats' track slots) have
    # virtual addresses always but physical pages only while the seats map thread has mapped them (``formhp_seats``), in seat
    # pairs from ``lo`` upward: ``limit`` = the highest id with pages. INVARIANT: the ids above ``limit`` up to ``cap`` are neither
    # in use nor on the free list -- no draw can return one, nothing can free one. Raising the limit (a pair was mapped) puts its
    # ids on the free list with a ``cat`` of host-known ints (no sync); lowering it (a pair is about to be unmapped) is the ONE
    # operation that reads the device: it refuses when an id above the new limit is in use (a stranded seat: the pair stays
    # mapped). ``set_seat_lowest`` makes an active draw take the lowest free hot id (``_order_free``), so the ids in use form a
    # prefix as far as the seat count allows; the scheduler's admission cap (granted seats) keeps ``in use < limit``.
    def set_seat_lowest(self, on: bool = True) -> None:
        self._seat_lowest = bool(on)
        self._zone_order_on = _zone_order_env_on()   # formhp-seatmap-1113 v2 (A4): read ONCE here, never per free() (``_order_free`` runs at every free)
        self._order_free()

    def _zones_map(self) -> dict:
        return self.__dict__.setdefault("_zones", {})

    def _track_zone_for_order(self) -> Optional[tuple]:
        """formhp-seatmap-1113: ``(hot limit, cap)`` of the declared TRACK zone (host ids ``hot limit + 1 .. cap``, the ids of the seat pairs' track pages: ``declare_zones`` starts it right
        behind the hot ids) while the zone-last draw order is on (``FLLIPER_FORMHP_SEAT_ZONE_ORDER``, default ON, read once in ``set_seat_lowest``; 0 = the old order: a freshly mapped
        pair's ids sit at the back and are drawn first), else None. Host ints and one attribute read -- no env access, no import."""
        if not self.__dict__.get("_zone_order_on", True):
            return None
        cap = self.__dict__.get("_track_zone_cap")
        hl = getattr(self, "_hot_limit", None)
        if cap is None or hl is None or int(cap) <= int(hl):
            return None
        return (int(hl), int(cap))

    def zone_limit(self, zone: str = "hot") -> Optional[int]:
        z = self._zones_map().get(zone)
        return None if z is None else int(z[0])

    def zone_cap(self, zone: str = "hot") -> Optional[int]:
        z = self._zones_map().get(zone)
        return None if z is None else int(z[1])

    def zone_withheld_slots(self) -> int:
        """Ids the zones hold out of the free list (a host count): they are free but have no pages (the idle ledger's named
        Posten, like ``phase_withheld_slots``)."""
        return sum(max(0, int(cap) - int(lim)) for lim, cap in self._zones_map().values()) + self._zone_pend_n()

    def zone_withheld_ids(self) -> list:
        out: list = []
        for lim, cap in self._zones_map().values():
            out.extend(range(int(lim) + 1, int(cap) + 1))
        # the PENDING ids are still on the free list (at its front): listing them here too would read as a duplicate in the invariant checker
        return out

    def set_zone_limit(self, limit: Optional[int], cap: int, zone: str = "hot") -> bool:
        """Hand out only the ids ``<= limit`` of the zone ``(.., cap]`` (None / >= cap: the whole zone has pages again).
        Returns False, and changes nothing, when an id in ``(limit, cap]`` is in use (lowering only). Raising is sync-free;
        lowering waits for the device ONCE (the caller names that cost: ``seat_churn_ms``). The first call of a zone that
        lowers it declares it (``limit`` below ``cap``) -- the ids above must then be free."""
        cap = int(cap)
        zs = self._zones_map()
        cur = int(zs[zone][0]) if zone in zs else cap
        new = cap if limit is None or int(limit) >= cap else max(0, int(limit))
        if zone == "track" and new < cap and "_track_zone_cap" not in self.__dict__:
            self._track_zone_cap = cap   # formhp-seatmap-1113: the zone's top is remembered for the draw order (a whole zone is popped from ``_zones``; the zone starts behind the hot ids)
        if new == cur:
            if new >= cap:
                zs.pop(zone, None)
            return True
        if new > cur:  # raise: the pair's pages are mapped; its ids join the free list
            ids = torch.arange(cur + 1, new + 1, dtype=self.free_slots.dtype, device=self.free_slots.device)
            self.free_slots = torch.cat((self.free_slots, ids))
            if new >= cap:
                zs.pop(zone, None)
            else:
                zs[zone] = (new, cap)
            self._order_free()
            hl = getattr(self, "_hot_limit", None)
            if hl is not None:  # the ids are free: the class bounds rise exactly (hot ids <= hot limit, host-RAM ids above)
                n_hot = max(0, min(new, int(hl)) - cur)
                self._hot_lb = int(getattr(self, "_hot_lb", 0)) + n_hot
                self._cold_lb = int(getattr(self, "_cold_lb", 0)) + (new - cur - n_hot)
            return True
        self._drain_double_free_checks(wait=True)
        if bool(self.slot_used[new + 1: cap + 1].any()):
            return False
        fs = self.free_slots
        self.free_slots = fs[(fs <= new) | (fs > cap)]
        note_drawn(self, fs[(fs > new) & (fs <= cap)])
        zs[zone] = (new, cap)
        self._reset_bounds()  # the device was read anyway: the free-class bounds are exact again
        return True

    # -- the sync-free way DOWN (stage 2a, scheduler-thread safe): pend -> (map thread verifies and unmaps) -> commit | unpend -----------------------
    #
    # ``zone_pend`` only re-sorts the free list (device op, no read) and arms the host count ``_zone_pend_n``: the ids of the pending ranges sit at the FRONT of
    # the list and every draw skips that many entries, so nothing can take them (a hot draw: ``free[n:]``, a host-RAM draw: from the back). The MAP THREAD then
    # reads ``slot_used`` over the ranges after the end fence (``zone_ids_in_use``); free -> the scheduler ``zone_commit``s (the verified-free ids are all in the
    # list, so the front ``n`` entries are exactly them: a slice, no read), in use -> ``zone_unpend`` puts them back. No device read on the scheduler thread.
    def _zone_pend_n(self) -> int:
        pend = self.__dict__.get("_zone_pend")
        return 0 if not pend else sum(max(0, int(hi) - int(lo)) for lo, hi, _cap in pend.values())

    def zone_pend(self, limits: dict) -> None:
        """``limits``: ``{zone: (new_limit, old_limit, cap)}`` -- the ids ``(new_limit, old_limit]`` of each zone (the ones with pages now) are about to lose
        them; ``cap`` is the zone's top (the ids above ``old_limit`` are withheld already and not on the free list)."""
        if self.__dict__.get("_zone_pend"):
            raise RuntimeError("a zone shrink is already pending")
        if not getattr(self, "_seat_lowest", False):
            raise RuntimeError("zone_pend needs the lowest-first order (set_seat_lowest)")
        pend = {z: (int(lo), int(hi), int(cap)) for z, (lo, hi, cap) in limits.items() if int(hi) > int(lo)}
        size = int(self.size)
        for z, (lo, hi, cap) in pend.items():
            why = None
            if lo < 0:
                why = f"the new limit {lo} is below zero"
            elif hi > cap:
                why = f"the ids ({lo}, {hi}] reach above the zone cap {cap} (those ids are withheld already and not on the free list)"
            elif cap > size:
                why = f"the zone cap {cap} is above the pool size {size}"
            if why is not None:
                raise MambaZonePendInvalid(
                    f"zone_pend refused for zone {z!r}: {why}; pool {size} slots, free list {len(self.free_slots)}, asked {limits} -- nothing was armed "
                    f"(a pair counter above the zone's pairs asks for ids the pool does not have)"
                )
        total = sum(hi - lo for lo, hi, _cap in pend.values())
        if total > size:
            raise MambaZonePendInvalid(f"zone_pend refused: {total} pending ids in a pool of {size} slots (asked {limits}) -- nothing was armed")
        self._zone_pend = pend
        self._order_free()

    def zone_pend_ranges(self) -> dict:
        return dict(self.__dict__.get("_zone_pend") or {})

    def zone_unpend(self) -> None:
        if self.__dict__.get("_zone_pend"):
            self._zone_pend = {}
            self._order_free()

    def zone_commit(self) -> int:
        """The pending ids are verified free: they leave the free list for good (the zones' new limits). -> ids removed.

        Whatever can fail stands in front of the first change. Between the shorter list and the empty note nothing may: whoever finds the note still there commits a second time (``formhp_seats.read_in_run``), and that takes as many
        ids off the list again."""
        pend = self.__dict__.get("_zone_pend") or {}
        n = self._zone_pend_n()
        if n:
            note_drawn(self, self.free_slots[:n])
            self.free_slots = self.free_slots[n:]
            zs = self._zones_map()
            for z, (lo, hi, cap) in pend.items():
                zs[z] = (lo, cap)
                if z == "track" and "_track_zone_cap" not in self.__dict__:
                    self._track_zone_cap = int(cap)   # formhp-seatmap-1113: a zone first lowered by a commit is remembered for the draw order too
        self._zone_pend = {}
        self._reset_bounds_nosync(n)
        return n

    def _reset_bounds_nosync(self, removed: int) -> None:
        """The class bounds after ``removed`` free ids left: a LOWER bound only ever errs low (it costs an early eviction, never a wrong id)."""
        if getattr(self, "_hot_limit", None) is None or not removed:
            return
        self._hot_lb = max(0, int(getattr(self, "_hot_lb", 0)) - removed)
        self._cold_lb = max(0, int(getattr(self, "_cold_lb", 0)) - removed)

    def zone_snapshot(self, ranges) -> Optional[torch.Tensor]:
        """SCHEDULER THREAD, at the END FENCE (review K2): a device -> device copy of ``slot_used`` over the ranges' ids (``[(lo, hi)]`` inclusive), ENQUEUED on the stream
        the releases run on, right before the fence event -- no read, no wait. The map thread decides on THIS snapshot: an id that is held at the fence strands even if its
        request is released a moment later (that release can come after the fence and before the map thread reads: the overlap path frees at once). None = no ranges."""
        parts = [self.slot_used[int(lo): int(hi) + 1] for lo, hi in ranges if int(hi) >= int(lo)]
        return torch.cat(parts).clone() if parts else None

    def zone_ids_in_use(self, ranges) -> bool:
        """MAP THREAD (after the end fence): is any id of ``ranges`` (``[(lo, hi)]`` inclusive) held by a live state? Reads the device."""
        for lo, hi in ranges:
            if int(hi) >= int(lo) and bool(self.slot_used[int(lo): int(hi) + 1].any()):
                return True
        return False

    def _zone_reapply(self) -> None:
        """``clear``: the fresh free list drops the zones' unmapped ids again."""
        for lim, cap in list(self._zones_map().values()):
            fs = self.free_slots
            self.free_slots = fs[(fs <= int(lim)) | (fs > int(cap))]

    #: [size + 1] bool, True = given out since the table was made (pdflip/direct_handover.py: a free slot whose state is still good); None while nobody
    #: asks, and behind a clear
    drawn: Optional[torch.Tensor] = None
    #: while ``drawn`` is there: the slots above this one were filled for conversations whose requests have not come yet
    _filled_above: Optional[int] = None

    def watch(self, filled: int = 0) -> torch.Tensor:
        """-> ``drawn``, which says from here on which slots were given out.

        The last ``filled`` slots of the pool hold states that wait for their requests. They are free, but the last to be given out, whatever else comes back meanwhile (``_order_free``), and none is drawn ahead
        (``alloc_group_begin``). A request that waits for its rows out of the store is looked at in every pass; the slot that was drawn ahead for it went back to the end of the list, behind these, and after as many passes as the
        pool has slots they had been given out as well, for nothing."""
        self.drawn = torch.zeros(self.size + 1, dtype=torch.bool, device=self.free_slots.device)
        self._filled_above = self.size - int(filled) if filled else None
        return self.drawn

    def _last_above(self) -> Optional[int]:
        """The free slots above this one are given out last; None: in the order in which they came back."""
        hl = getattr(self, "_hot_limit", None)
        return self._filled_above if hl is None and self.drawn is not None else hl

    def claim_free_slots(self, ids: torch.Tensor) -> bool:
        """D-SEAT-REWAKE COMPACT (pdflip/d_seat_compact.py): take exactly these
        FREE slots off the free list -- the destinations of a tree state's
        move below the phase's limit. False, and nothing changed, when one of
        them is in use or not on the free list (withheld, or not free)."""
        if ids.numel() == 0:
            return True
        self._drain_double_free_checks(wait=True)
        ids = ids.to(device=self.free_slots.device, dtype=torch.int64).reshape(-1)
        if int(ids.unique().numel()) != int(ids.numel()):
            return False
        if bool(self.slot_used[ids].any()):
            return False
        on_list = torch.isin(self.free_slots, ids)
        if int(on_list.sum()) != int(ids.numel()):
            return False
        self.free_slots = self.free_slots[~on_list]
        note_drawn(self, ids)
        self.slot_used.index_fill_(0, ids, True)
        self._note_slot_event(ids, "ALLOC")
        return True

    @property
    def phase_limit(self) -> Optional[int]:
        return getattr(self, "_phase_limit", None)

    @property
    def phase_seats(self) -> Optional[int]:
        """H95e: the running-request cap of the phase whose limit holds (None
        without a limit, or when the limit was set without a seat count)."""
        if getattr(self, "_phase_limit", None) is None:
            return None
        return getattr(self, "_phase_seats", None)

    @property
    def phase_withheld_slots(self) -> int:
        """H95d: slot ids the phase's limit holds out of the free list.

        They are free (no owner, ``slot_used`` False -- ``set_phase_limit``
        refuses while one above the limit is live) but not ``available``: they
        have no pages. Without a term of their own the idle ledger reads them
        as a leak -- boot fnFL2h91bb2 died on it at the first idle after the
        first n=1 wake, all three ranks, ``[mamba] total=38, available=7``,
        ``leaked_mamba_pages`` = exactly 8..38. The same NAMED POSTEN as the
        KV pool's ``residency_withheld_slots``. Replicated: a
        function of the limit and of this pool's ledger, like the limit."""
        withheld = getattr(self, "_phase_withheld", None)
        # formhp-seats-1109: the ids of the seats' unmapped growth zones are the same kind of Posten (free, no pages, not ``available``): the idle ledger
        # reads them here, never as a leak
        return (0 if withheld is None else int(withheld.numel())) + self.zone_withheld_slots()

    def phase_withheld_ids(self) -> list:
        """The ids behind ``phase_withheld_slots`` (a list, duplicates kept --
        the idle census asks the double-free question over them too)."""
        withheld = getattr(self, "_phase_withheld", None)
        return ([] if withheld is None else [int(v) for v in withheld.tolist()]) + self.zone_withheld_ids()

    def _defer_double_free_check(self, safe: torch.Tensor, in_ledger: torch.Tensor) -> None:
        """The double-free question, asked WITHOUT waiting.

        The mask is computed on the device now; its answer is read only once a
        CUDA event recorded behind it reports complete (`query()`), i.e. never
        by stalling the scheduler thread behind queued prefill kernels.  Every
        `free()`/`alloc()` first drains the completed entries, so a refusal is
        delayed by at most the passes the mask spent in flight -- still ONE
        boot's attribution with the releaser's stack, recorded at release time.
        On a CPU allocator (tests) the answer is read immediately.
        """
        already_free = self.slot_used[safe].logical_not() & in_ledger
        # formhp-dfree-stack-1102 (formb230t py-spy TP0: a main-thread sample in linecache.checkcache under
        # traceback.format_stack here -- it reads the source of every frame on EVERY free): the raw frame walk the
        # provenance book uses (xsn190) records the same ten frames (the releaser's callers, oldest first, this
        # function and its direct caller dropped as before) at microsecond cost; source lines are not needed for
        # the attribution, file:line function is.
        _fr = []
        _f = sys._getframe(2)
        while _f is not None and len(_fr) < 10:
            if _f.f_code is not _home.FRAME:
                _fr.append(f'  File "{_f.f_code.co_filename}", line {_f.f_lineno}, in {_f.f_code.co_name}\n')
            _f = _f.f_back
        stack = "".join(reversed(_fr))
        pend = getattr(self, "_1467_pending", None)
        if pend is None:
            pend = self._1467_pending = []
        if already_free.is_cuda:
            flag = None
            if self._nosync:
                # The answer travels to PINNED host memory on the stream, so the
                # drain reads host memory once the event is complete -- a
                # `bool(tensor.any())` there would copy device->host BLOCKING on
                # the current stream, i.e. wait for the running forward again.
                flag = _gated_pin(torch.empty, (), dtype=torch.bool, what="mamba._defer_double_free_check")
                flag.copy_(already_free.any(), non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            pend.append((ev, already_free, safe, stack, flag))
        else:
            pend.append((None, already_free, safe, stack, None))
        self._drain_double_free_checks()

    # ---- §53: out-of-range ids (free_oor / alloc_masked) -- counted, named once with the caller's stack, purged from the free list ----------
    OOR_LINE_S = 30.0

    #: review s51-s54 M3: reusable (pinned flag, pinned ids buffer, event) triples of the out-of-range check -- the guard runs at EVERY alloc / free and
    #: allocated two pinned tensors + a fresh event per call; a slot returns to the pool once its answer was read
    OOR_POOL_MAX = 16

    def _oor_slot(self, n: int, dtype: torch.dtype):
        pool = self.__dict__.setdefault("_oor_pool", [])
        for i, sl in enumerate(pool):
            if sl["idc"].numel() >= n and sl["idc"].dtype == dtype:
                return pool.pop(i)
        cap = max(8, 1 << max(0, (int(n) - 1).bit_length()))
        return {"flag": _gated_pin(torch.empty, (), dtype=torch.bool, what="mamba._defer_oor_check"),
                "idc": _gated_pin(torch.empty, (cap,), dtype=dtype, what="mamba._defer_oor_check"), "ev": torch.cuda.Event()}

    def _oor_release(self, sl) -> None:
        if sl is None:
            return
        pool = self.__dict__.setdefault("_oor_pool", [])
        if len(pool) < self.OOR_POOL_MAX:
            pool.append(sl)

    def _defer_oor_check(self, ids: torch.Tensor, bad: torch.Tensor, kind: str, own: Optional[Sequence[int]] = None) -> None:
        """Ask "was any of ``ids`` outside 1..size?" without waiting: the mask's ``any`` and a copy of the ids go to pinned host memory behind an
        event (CUDA, NOSYNC), the answer is read at the next free / alloc once the event completed. On a CPU allocator: at once.
        Review s51-s54 M3: pooled pinned slots + events (no allocation per call); the caller's frames are kept as raw (code, line) pairs -- the string
        is built only when the answer says an id WAS out of range (the walk itself is microseconds, the formatting was the cost)."""
        try:
            fr = []
            f = sys._getframe(2)
            while f is not None and len(fr) < 10:
                if f.f_code is not _home.FRAME:
                    fr.append((f.f_code, f.f_lineno))
                f = f.f_back
            pend = self.__dict__.setdefault("_oor_pending", [])
            if bad.is_cuda:
                n = int(ids.numel())
                sl = self._oor_slot(n, ids.dtype)
                sl["flag"].copy_(bad.any(), non_blocking=True)
                sl["idc"][:n].copy_(ids.reshape(-1), non_blocking=True)
                sl["ev"].record()
                pend.append((sl["ev"], sl["flag"], sl["idc"][:n], bad, kind, fr, sl, own))
            else:
                pend.append((None, bad.any(), ids.clone(), bad, kind, fr, None, own))   # read by the caller's closing _drain_oor
        except Exception as exc:  # noqa: BLE001 -- an instrument / guard: never the allocator's error
            if not getattr(self, "_oor_err_said", False):
                self._oor_err_said = True
                logger.warning("FORMHP-MAMBA-SLOT-OOR check not armed (%s: %s)", type(exc).__name__, exc)

    @staticmethod
    def _oor_site(fr) -> str:
        """The caller chain of a deferred check, oldest first as before, built only for a hit."""
        try:
            return " <- ".join(f"{c.co_filename.rsplit('/', 3)[-1]}:{ln} {c.co_name}" for c, ln in fr)
        except Exception:  # noqa: BLE001
            return "-"

    #: review s51-s54 M2: a free-list purge is a masked select on the device (a stream synchronize) -- at most one per this many seconds, the rest is
    #: counted (``purge_throttled`` in the FORMHP-MAMBA-SLOT-OOR line) and runs at the next drain after the interval
    OOR_PURGE_MIN_S = 5.0

    def _drain_oor(self, wait: bool = False) -> None:
        pend = self.__dict__.get("_oor_pending")
        if not pend:
            self._purge_if_due()
            return
        keep = []
        hit_free = False
        for ent in pend:
            ev, flag, idc, bad, kind, fr, sl, own = ent
            if ev is not None and not wait and not ev.query():
                keep.append(ent)
                continue
            if ev is not None and wait:
                ev.synchronize()
            if not bool(flag.item()):
                self._oor_release(sl)
                continue
            site = self._oor_site(fr)
            st = self.__dict__.setdefault("_oor_stats", {"free_oor": 0, "alloc_masked": 0, "purged": 0, "first": None})
            ids = [int(v) for v in idc.reshape(-1).tolist()]
            self._oor_release(sl)
            if kind == "node":
                self._note_strange_node(st, ids, own, site)
                continue
            n_bad = sum(1 for v in ids if not (0 < v < int(self.slot_used.numel())))
            st["free_oor" if kind == "free" else "alloc_masked"] += max(1, n_bad)
            if kind == "free":
                hit_free = True
            if st["first"] is None:
                st["first"] = f"{kind} ids={ids} size={int(self.size)}"
                logger.error("FORMHP-MAMBA-SLOT-OOR FIRST %s: an id outside 1..%d %s -- caller: %s", kind, int(self.size),
                             "freed into the free list (purged, never handed out after this answer)" if kind == "free"
                             else "drawn from the free list (the ledger fill went to the dummy row 0)", site)
                st["first_site"] = site
            self._oor_dirty = True
            from flliper.srt import formhp_pool_rebuild as _rebuild   # qwen-1224

            _rebuild.lost(f"a state slot outside 1..{int(self.size)} was {'freed into' if kind == 'free' else 'drawn from'} the free list")
        self._oor_pending = keep
        if hit_free:
            import time as _time

            self._purge_pending = True
            if _time.monotonic() - float(self.__dict__.get("_purge_t", -1e9)) < self.OOR_PURGE_MIN_S:
                st2 = self.__dict__.setdefault("_oor_stats", {"free_oor": 0, "alloc_masked": 0, "purged": 0, "first": None})
                st2["purge_throttled"] = int(st2.get("purge_throttled", 0)) + 1   # once per throttled request, not per call
        self._purge_if_due()
        self._oor_line()

    def _note_strange_node(self, st: dict, ids: list, own: Any, site: str) -> None:
        """qwen-1226: the tensor a giver held no longer said what it was given. The right slots went back (:meth:`free`), but somebody writes into memory that has an owner: named, and every list is made anew."""
        n = st["node_other"] = int(st.get("node_other", 0)) + 1
        if n <= 8 or n & (n - 1) == 0:
            logger.error("FORMHP-MAMBA-SLOT-OOR NODE n=%d: a tree node gives back its state slot %s, the tensor it held the number in says %s -- its own slot went back, the memory of that tensor had "
                         "another owner (another stream than the planner's reads the tree, home_stream) -- caller: %s", n, [int(v) for v in own or ()], ids, site)
        from flliper.srt import formhp_pool_rebuild as _rebuild

        _rebuild.lost(f"a tree node's state slot {[int(v) for v in own or ()]} was held as {ids[:4]}")

    def _purge_if_due(self) -> None:
        """Runs the free-list purge a hit asked for, at most once per OOR_PURGE_MIN_S (the first one at once)."""
        if not self.__dict__.get("_purge_pending"):
            return
        import time as _time

        now = _time.monotonic()
        if now - float(self.__dict__.get("_purge_t", -1e9)) < self.OOR_PURGE_MIN_S:
            return
        self._purge_t = now
        self._purge_pending = False
        self._purge_free_oor()

    def _purge_free_oor(self) -> None:
        """The free list without ids outside 1..size (one host read: only after a free that carried such an id)."""
        fs = self.free_slots
        ok = (fs > 0) & (fs < self.slot_used.numel())
        before = int(fs.numel())
        self.free_slots = fs[ok]
        st = self.__dict__.setdefault("_oor_stats", {"free_oor": 0, "alloc_masked": 0, "purged": 0, "first": None})
        st["purged"] += before - int(self.free_slots.numel())
        wh = getattr(self, "_phase_withheld", None)
        if wh is not None and wh.numel():
            okw = (wh > 0) & (wh < self.slot_used.numel())
            n0 = int(wh.numel())
            self._phase_withheld = wh[okw]
            st["purged"] += n0 - int(self._phase_withheld.numel())
        self._order_free()

    def _oor_line(self, force: bool = False) -> Optional[str]:
        st = self.__dict__.get("_oor_stats")
        if not st or not (force or getattr(self, "_oor_dirty", False)):
            return None
        import time as _time

        now = _time.monotonic()
        if not force and now - float(getattr(self, "_oor_t", -1e9)) < self.OOR_LINE_S:
            return None
        self._oor_t = now
        self._oor_dirty = False
        line = (f"FORMHP-MAMBA-SLOT-OOR free_oor={st['free_oor']} alloc_masked={st['alloc_masked']} purged={st['purged']} purge_throttled={st.get('purge_throttled', 0)} "
                f"first={st['first']} first_site={st.get('first_site', '-')} (ids outside 1..size: freed into the free list = free_oor, purged "
                "from it once the side check answered; drawn = alloc_masked, their ledger fill routed to the dummy row 0 instead of a device "
                "assert -- target 0, the releaser is named by first_site)")
        logger.warning(line)
        return line

    def _drain_double_free_checks(self, wait: bool = False) -> None:
        pend = getattr(self, "_1467_pending", None)
        if not pend:
            return
        keep = []
        for ev, already_free, safe, stack, flag in pend:
            if ev is not None and not wait and not ev.query():
                keep.append((ev, already_free, safe, stack, flag))
                continue
            if ev is not None and wait:
                ev.synchronize()
            # P-NOSYNC: the pinned host copy is complete with the event, so this
            # reads host memory; without it the device answer is read as before.
            hit = bool(flag.item()) if flag is not None else bool(already_free.any())
            if hit:
                self._refuse_double_free(safe[already_free], stack=stack)
        self._1467_pending = keep

    def _refuse_double_free(self, free_index: torch.Tensor, stack: Optional[str] = None) -> None:
        """Say WHO returned a slot that is already free, then raise.

        WHY NOT A SILENT DEDUP. Dropping the duplicate here would keep the
        free list sound and leave the second releaser in place -- the surplus
        would stop being observable while the ownership defect that produced it
        went on running. That is symptom treatment, and the on-idle ledger,
        which is the only thing that ever noticed, would go quiet.

        WHY THE CALLER'S STACK. There are twenty-odd call sites that reach
        ``mamba_allocator.free`` (regular finish, radix eviction, the flip's
        slot union, the HiCache ack drain, abort/retraction, the streaming
        session). The 2026-08-27 specimen inflated by ONE slot at a time and
        the death came minutes later at ``on_idle``, by which point nothing in
        the process still knew which of those it was. The first offender's
        stack is recorded, so ONE boot attributes it instead of three.

        WHY IT RAISES. The sibling with the same job -- ``HostKVCache.free``
        (``pool_host/base.py:359-380``, the hardening) -- logs the same
        diagnosis and then asserts. This one is worse if allowed to continue:
        a doubly-freed KV row is caught by the row-ownership authority, while a
        doubly-freed Mamba slot is handed to two requests and answers both.
        """
        # #1033b NAMED GAP -- THIS GUARD SEES ONLY HALF OF ITS OWN SUBJECT, and
        # the half it misses is the worse one. Measured at the desk 2026-08-31
        # (devtools/check_1033b_mamba_provenance.py case 2):
        #
        #   alloc slot 1 -> owner A frees it -> the pool RE-ALLOCATES slot 1 to
        #   owner B -> A's stale reference frees it again.
        #
        # At that second free `slot_used[1]` is True, because B legitimately
        # holds it. `already_free.any()` is therefore False, this function
        # returns without a word, and the slot goes back on the free list WHILE
        # B IS STILL READING IT. alloc() then hands it to C. That is exactly the
        # outcome the docstring below says this guard exists to prevent -- "a
        # doubly-freed Mamba slot is handed to two requests and answers both" --
        # and it happens silently, with no log line and no raise.
        #
        # CONSEQUENCE FOR EVERY #924 COUNT EVER REPORTED: the events in the boot
        # logs (108 across six boots) are only the subset where nothing was
        # re-allocated in between. They are a LOWER BOUND on the ownership
        # defect, never a measure of it. Do not read "= 0" as "no double
        # free"; read it as "none of the visible shape".
        #
        # WHY IT IS NOT CLOSED HERE: catching it needs the RELEASER'S identity
        # at the call site -- a per-slot generation token handed out by alloc()
        # and presented at free() -- which touches all eleven callers of this
        # method. That is a real design change, not a guard tweak, and it is
        # FILED rather than guessed at. What IS built is the provenance book
        # above, which names the first releaser for the visible shape; rooting
        # that is the prerequisite for deciding whether the token is needed.
        if free_index.numel() == 0:
            return
        if stack is None:  # direct call (tests, old callers): the ids passed are the offenders
            already_free = self.slot_used[free_index].logical_not()
            if not bool(already_free.any()):
                return
            free_index = free_index[already_free]
        offenders = free_index.tolist()
        n = getattr(self, "_double_free_count", 0) + 1
        self._double_free_count = n
        trace = stack if stack is not None else "".join(traceback.format_stack(limit=12)[:-2])
        if getattr(self, "_first_double_free_trace", None) is None:
            self._first_double_free_trace = trace
        logger.error(
            "#924 MAMBA SLOT DOUBLE FREE: slot(s) %s are already on the free "
            "list and were returned again. The free list is a bare torch.cat, "
            "so a second release is representable and inflates "
            "available_size() by exactly the duplicate count -- which is how "
            "this surfaced, as available=%d on a %d-slot pool at an on_idle "
            "check minutes later, with the duplicate already collapsed by the "
            "diagnosis's own set(). (%d so far.)\n"
            "#1033b OWNERSHIP PROVENANCE -- BOTH holders, because naming only "
            "the second one is what made this unrootable for six boots:\n%s\n"
            "SECOND RELEASER (the one that merely arrived last -- this is what "
            "the old 'Releasing caller:' line showed, and it is NOT normally "
            "the offender):\n%s",
            offenders,
            len(self.free_slots) + len(offenders),
            self.size,
            n,
            "\n".join(self._describe_slot_history(s) for s in offenders),
            trace,
        )
        raise MambaSlotDoubleFree(
            f"mamba slot(s) {offenders} were already free; a second release "
            f"would let alloc() hand one state slot to two requests"
        )

    def clear(self):
        # D-FORK-ANCHOR review N1: every in-flight fork plan drawn from THIS allocator loses its slot here -- the
        # plans turn split-only before any later donation could revoke (or a stale free release) a slot that a new
        # owner of the fresh generation holds
        self._pdflip_clear_epoch = getattr(self, "_pdflip_clear_epoch", 0) + 1
        from flliper.srt.pdflip import turn_anchor as _ta

        _ta.on_pool_clear(self)
        # a flush/reset invalidates every outstanding slot id, so an
        # open group iterator must die with the generation that minted it.
        # Surviving it would let `alloc()` hand out an id from the OLD
        # free-list generation and `alloc_group_end` return it into the FRESH
        # one -- a duplicate on a free list that is a bare `torch.cat` and
        # cannot represent uniqueness. `UnifiedMambaSlotAllocator.clear`
        # already does this; the static allocator only did it in `__init__`.
        self._alloc_iter = None
        self.drawn = None
        # Slot 0 is reserved as a dummy write target for padded tokens.
        self.free_slots = torch.arange(
            1, self.size + 1, dtype=torch.int64, device=self.device
        )
        # The provenance book describes THIS generation of the pool. A
        # clear() resets ownership wholesale, so a pre-clear releaser must never
        # be reported as the first releaser of a post-clear slot.
        self._slot_provenance = {}
        self._slot_event_seq = 0
        # ownership ledger, the shape ``HostKVCache`` already carries:
        # ``free_slots`` alone cannot answer "is this slot already free?"
        # without an O(n) membership scan, and the answer is what separates a
        # legitimate release from a double free. Sized ``size + 1`` because
        # slot 0 is reserved and never handed out; it stays False forever.
        self.slot_used = torch.zeros(
            self.size + 1, dtype=torch.bool, device=self.device
        )
        # H95c: a flush inside a D phase keeps the phase's slot limit -- the
        # slots above it still have no pages.
        if getattr(self, "_phase_limit", None) is not None:
            self._phase_withheld = None
            self._split_phase_withheld(self.free_slots)
        self._zone_reapply()  # formhp-seats-1109: a flush keeps the seats' unmapped zone out of the free list
        self._order_free()
        self._reset_bounds()


# qwen-1226 (FORMHP-HOME-STREAM): the list is the planner's; whoever takes a slot or gives one back does it on the planner's stream
_home.keep_home(MambaSlotAllocator, "alloc", "alloc_hot", "alloc_group_begin", "alloc_group_end", "free", "claim_free_slots")
