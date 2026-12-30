# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SEATS (formhp-seats-1109, stages 2a / 2b / 3): the Form B host's decode seats are DYNAMIC -- a seat's state is booked at its
admission from the Hauptverteiler and given back after the end fence; unused batch seats hold no VRAM (and no pinned host RAM).

Seats as needed, up to a batch of 32; seats that are not used give their memory back. Design (09.11.):
(Architekt review, section 3 / stages 2a, 2b, 3); stages 4 and 5 (more than 64 rows,
the V100 caps, upper bounds 16 / 32) are NOT built here.

THE PHYSICS (the same as H95c, ``pdflip/d_seat_vram.py``): every captured decode graph holds VIRTUAL addresses, so the pools keep their
virtual range at the cap and only the PAGES behind them follow the seats:

* the GDN SSM state tensor (``formhp_statecache``): ids ``0..A0`` are fixed (1 seat + spare), ids ``A0+1..A_cap`` are the GROWTH ZONE
  "hot" (VRAM), the seats' track / donation / pin slots the zone "track" (pinned host RAM) -- both mapped per SEAT PAIR (``pair_step``
  ids = whole granules per layer; 36 map calls per zone and pair for a 36-layer model);
* the spec ring rows and the req_to_token rows (saver allocations): the span map of H95c (``d_seat_vram.slot_spans`` / ``row_spans``,
  ``tms_set_spans``), rows ``0..granted``.
With FORMHP-ONE-PIECE (formhp_one_piece, the default) a slot of the pool is whole pages and so is a row of the spec ring: a "pair" is ONE seat here, one id with its convolutions' inputs (112 MiB on Qwen3.8-Flash-Next), its row (26)
and its part of the K/V ring. The seats' states in host RAM have no zone then, they are pinned as they are drawn.
The slot allocator makes the pages safe: a hot draw takes the LOWEST free id (``MambaSlotAllocator.set_seat_lowest``; likewise the request
rows), and the ids of an unmapped pair are neither free nor in use (``zone_pend`` / ``zone_commit``, ``set_zone_limit`` up). The scheduler's admission cap (``admission_cap``)
keeps ``in use < granted seats``, so a draw can only reach a mapped id.

THE EVENTS (never a clock, never the round path):
  admission  ``Scheduler.get_num_allocatable_reqs`` asks ``admission_cap``: running + waiting above the granted seats -> ``want`` ->
             ``BOSS.seat_book`` (the decision, O(1), non-blocking lock) -> a MAP job for the missing pairs on the rank's ONE map thread
             (``d_seat_vram._lend_executor``, its own non-blocking stream, the capture gate's shared side); the request WAITS for the map
             thread's end event (``formhp_cascade_wake.notify("seats")`` wakes the scheduler) and is admitted at the next iteration.
  end        ``mem_cache.common.release_kv_cache`` -> ``note_request_end`` (one flag); the next scheduler iteration (``scheduler_tick``, one int test while
             nothing is pending) does host work only: it lowers the admission cap FIRST, re-sorts the allocator's free list so the pairs' ids sit in a PENDING
             prefix no draw can take (``zone_pend``: a device op, no read), moves the ring's device word, records an END FENCE (a stream event) and posts an UNMAP
             job. The MAP THREAD waits for the fence, reads ``slot_used`` over the pairs' ids (the one device read of a shrink -- never on the scheduler thread,
             ``seat_churn_sched_ms`` counts only the scheduler's host part), and unmaps, or reports STRANDED. The scheduler reads the mailbox: ``zone_commit``
             (a slice of the verified-free prefix) + ``BOSS.seat_return`` + ``BOSS.redistribute``, or ``zone_unpend`` + the cap restored.
Nothing waits for the map thread on the scheduler thread: the mailbox is single-producer / single-consumer (the growmap pattern,
``formhp_growmap.Mailbox``, branch desk/formhp-growmap-1108 @e8b57d581, ported with its tests' shape).

BESTANDSSCHUTZ: seats 1..BASE (6, the cap the boot always had) are booked whatever the price (named); seats above BASE (stage 3) only when
the measured gain (DSTEP eff per bs) exceeds the measured price (S4 out + back + cold), else the request WAITS, per event.

Switch ``FLLIPER_FORMHP_SEATS_DYN`` (default ON; 0 = every seat mapped from the boot as before). Wirkung: the lines
``FORMHP-SEATS ARMED / MAP / UNMAP / STRANDED``, ``FORMHP-VRAMBOSS ev=seat_book|seat_return|redistribute`` and FEATURE-EFFECT ``seats-dyn``
(``books returns waits stranded_mib map_ms_p99 unmap_ms_p99 seat_churn_ms mean_live freed_mib_low_bs``).

Fremdprojekte (Pflichttabelle).
"""

from __future__ import annotations

import collections
import contextlib
import logging
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-SEATS"
#: seconds a wish served in part keeps the free bytes for its rest (``SeatRuntime.rest_wanted``): the next ask comes with the next scheduler iteration
REST_S = 1.5
ENV = "FLLIPER_FORMHP_SEATS_DYN"
ENV_BASE = "FLLIPER_FORMHP_SEATS_BASE"
FE_NAME = "seats-dyn"
#: Bestandsschutz: the seats the boot always had (the cap of 7xa / 7xb)
DEFAULT_BASE = 6
_MIB = float(1 << 20)
#: qwen-1224: a seat that is refused for longer than this is said aloud, and again every so many seconds
WAIT_NAMED_S = 3.0
#: qwen-1227: what torch still counts as returnable right behind an ``empty_cache`` does not come back; no seat counts on it for this long (then it is worth another look: the live blocks beside it may be gone)
CACHE_AGAIN_S = 5.0
#: ... and how often a return that brought less than was counted is said (the first one always)
CACHE_SAID_S = 30.0
#: the most rounds between two questions for seats nobody needs (``SeatRuntime._ask_again``)
LEFT_GAP_MAX = 256


def _arena_mib(ex: Any) -> Optional[float]:
    """The pages the experts' arena holds now (MiB); None = an arena that does not tell."""
    a, k = getattr(ex, "arena", None), getattr(ex, "k", None)
    fn = getattr(a, "mapped", None)
    try:
        return float(fn(int(k))) / _MIB if callable(fn) and k is not None else None
    except Exception:  # noqa: BLE001 -- a figure for the line and the book, never the seat's end
        return None
_OFF = ("0", "false", "no", "off")


def _env_on(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = str(env.get(name, "") or "").strip().lower()
    return default if not raw else raw not in _OFF


def armed(env: Optional[Mapping[str, str]] = None) -> bool:
    """Form B (``FLLIPER_FORMHP``) on group D with the state cache and ``FLLIPER_FORMHP_SEATS_DYN`` (default ON). Pure env: every rank
    of the boot answers alike (the plan prices the zones; the peers hold zero-byte pools either way)."""
    env = os.environ if env is None else env
    if not _env_on(env, "FLLIPER_FORMHP", False):
        return False
    if str(env.get("FLLIPER_PDFLIP_GROUP", "")).strip().upper() != "D":
        return False
    return _env_on(env, ENV, True)


def hold_partial_on(env: Optional[Mapping[str, str]] = None) -> bool:
    """formhp-holdpartial-1111: ``FLLIPER_FORMHP_SEATS_HOLD_PARTIAL`` (default ON; 0 = the warm hold is all-or-nothing as before)."""
    env = os.environ if env is None else env
    return str(env.get("FLLIPER_FORMHP_SEATS_HOLD_PARTIAL", "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def base_seats(env: Optional[Mapping[str, str]] = None) -> int:
    env = os.environ if env is None else env
    try:
        v = int(str(env.get(ENV_BASE, "") or "").strip() or DEFAULT_BASE)
    except ValueError:
        v = DEFAULT_BASE
    return max(1, v)


# ---------------------------------------------------------------------------------------------------------------------------------
# geometry (pure)
# ---------------------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ZonePlan:
    """The seat pairs of the GDN pool. ``a_floor`` = A0 (ids ``0..A0`` fixed: 1 seat + spare), ``a_cap`` = ``hot_slot_count(cap)``;
    pair ``p`` (0-based) = hot ids ``A0 + p*step + 1 .. A0 + (p+1)*step`` and the ``step * track_per_seat`` track ids behind the hot
    range at ``a_cap + p*step*track_per_seat + 1 ..``. One pair carries ``step`` seats (one hot id per seat)."""

    cap_seats: int
    spare: int
    step: int
    a_floor: int
    a_cap: int
    track_per_seat: int

    @property
    def pairs(self) -> int:
        return (self.a_cap - self.a_floor) // self.step

    @property
    def track_ids(self) -> int:
        return self.pairs * self.step * self.track_per_seat

    def hot_for_pairs(self, m: int) -> int:
        return self.a_floor + max(0, min(int(m), self.pairs)) * self.step

    def seats_for_pairs(self, m: int) -> int:
        """Seats the hot ids of ``m`` mapped zone pairs carry (one hot id per seat, ``spare`` ids stay free for the transients)."""
        return self.hot_for_pairs(m) - self.spare

    def pairs_for(self, n: int) -> int:
        """The fewest zone pairs whose hot ids carry ``n`` seats (clamped to the cap)."""
        n = max(1, int(n))
        for m in range(self.pairs + 1):
            if self.seats_for_pairs(m) >= n:
                return m
        return self.pairs

    def hot_pair_ids(self, p: int) -> Tuple[int, int]:
        lo = self.a_floor + int(p) * self.step + 1
        return lo, lo + self.step - 1

    def track_pair_ids(self, p: int) -> Tuple[int, int]:
        n = self.step * self.track_per_seat
        lo = self.a_cap + int(p) * n + 1
        return lo, lo + n - 1


def zone_plan(cap_seats: int, layer_slot_bytes: int, granule: int, *, track_per_seat: int, spare: Optional[int] = None,
              env: Optional[Mapping[str, str]] = None) -> Optional[ZonePlan]:
    """The growth zones for ``cap_seats`` seats, or None (the cap fits in the fixed range: nothing to grow)."""
    from flliper.srt import formhp_statecache as sc

    sp = sc.spare_slots(env) if spare is None else int(spare)
    a_floor = sc.hot_slot_count(1, env, layer_slot_bytes=layer_slot_bytes, granule=granule)
    a_cap = sc.hot_slot_count(max(1, int(cap_seats)), env, layer_slot_bytes=layer_slot_bytes, granule=granule)
    if a_cap <= a_floor:
        return None
    return ZonePlan(max(1, int(cap_seats)), sp, sc.pair_step(layer_slot_bytes, granule), a_floor, a_cap, max(0, int(track_per_seat)))


# ---------------------------------------------------------------------------------------------------------------------------------
# the mailbox (ported from formhp_growmap.Mailbox, desk/formhp-growmap-1108 @e8b57d581)
# ---------------------------------------------------------------------------------------------------------------------------------
class Mailbox:
    """Single producer (the map thread) / single consumer (the scheduler thread). ``deque.append`` / ``popleft`` are atomic under the
    GIL; a consumer that finds the deque empty pays one truth test."""

    __slots__ = ("_q", "signal", "puts", "gets")

    def __init__(self) -> None:
        self._q: Deque[Any] = collections.deque()
        self.signal = threading.Event()
        self.puts = 0
        self.gets = 0

    def put(self, ev: Any) -> None:
        self._q.append(ev)
        self.puts += 1
        self.signal.set()

    def take(self) -> Any:
        try:
            ev = self._q.popleft()
        except IndexError:
            return None
        self.gets += 1
        return ev

    def __bool__(self) -> bool:
        return bool(self._q)

    def __len__(self) -> int:
        return len(self._q)


# ---------------------------------------------------------------------------------------------------------------------------------
# the map thread's work (what a job does to the memory)
# ---------------------------------------------------------------------------------------------------------------------------------
class Ops:
    """What the map thread does for a pair; tests inject a fake with the same methods. The production ``StateCacheOps`` calls
    ``formhp_statecache.zone_map / zone_unmap`` (hot VRAM + track host RAM) and applies the span-mapped posts."""

    def map_pair(self, pair: int) -> int:  # bytes
        raise NotImplementedError

    def unmap_pair(self, pair: int) -> int:
        raise NotImplementedError

    def apply_posts(self, seats: int) -> int:
        """The spec ring / req_to_token rows follow ``seats`` (rows ``0..seats``). -> bytes mapped (>0) or released (<0)."""
        return 0

    def apply_ring(self, seats: int, grow: bool) -> int:
        """The KV ring's arena chunks follow ``seats`` (stage 2b). -> bytes."""
        return 0

    def ring_named(self, seats: int) -> int:
        """MAP THREAD, behind the end fence and before anything is unmapped: the blocks the K/V tables still keep at places above ``seats`` seats' ring (:meth:`SeatRing.named_above`)."""
        return 0

    def apply_big(self, job: "Job") -> int:
        """Execute the Hauptverteiler's graph plan of ``job`` (``job.graph_map`` / ``job.graph_release``: rungs to resume / pause). -> bytes (>0 mapped, <0 released)."""
        return 0

    def in_use(self, pairs: Sequence[int], snap: Any = None) -> bool:
        """MAP THREAD, after the end fence: did a live state hold an id of these pairs AT THE FENCE (a stranded pair)? Decided on ``snap`` (review K2: the device-to-device
        copy of ``slot_used`` the scheduler enqueued right before the fence -- a release that comes after the fence cannot un-strand an id, its round may still be
        running); without a snapshot (None) the live ``slot_used`` is read. The ONE device read of a shrink -- never on the scheduler thread."""
        if snap is not None:
            return bool(snap.any())
        a, zp = getattr(self, "alloc", None), getattr(self, "zp", None)
        if a is None or zp is None:
            return False
        return bool(a.zone_ids_in_use(pair_ranges(zp, pairs)))

    def held_ids(self, pairs: Sequence[int], snap: Any = None) -> Dict[str, List[int]]:
        """MAP THREAD, ONLY after ``in_use`` said True (the rare STRANDED case; a normal unmap never calls this): WHICH ids of these pairs the held state names, per
        zone -- the holder naming of the STRANDED line. The fence's snapshot already carries the used bits of the pairs' ranges in the order ``pair_ranges`` builds
        them (``zone_snapshot`` concatenates one part per range), so the naming is ONE host transfer of the bytes the ``in_use`` read touched anyway, no second
        device read. Without a snapshot the live ``slot_used`` is read per range -- still only here, on the map thread, never on the scheduler thread."""
        a, zp = getattr(self, "alloc", None), getattr(self, "zp", None)
        if a is None or zp is None:
            return {}
        out: Dict[str, List[int]] = {"hot": [], "track": []}
        spans: List[Tuple[str, Tuple[int, int]]] = []  # the same walk pair_ranges() does, so the snapshot's concatenation order is kept
        for p in pairs:
            spans.append(("hot", zp.hot_pair_ids(p)))
            if zp.track_per_seat:
                spans.append(("track", zp.track_pair_ids(p)))
        if snap is not None:
            used = [int(j) for j in snap.nonzero().reshape(-1).tolist()]
            pos = 0
            for kind, (lo, hi) in spans:
                lo, hi = int(lo), int(hi)
                if hi >= lo:  # the same empty-range skip zone_snapshot makes
                    out[kind].extend(lo + (j - pos) for j in used if pos <= j <= pos + (hi - lo))
                    pos += hi - lo + 1
            return out
        su = getattr(a, "slot_used", None)
        if su is None:
            return out
        for kind, (lo, hi) in spans:
            lo, hi = int(lo), int(hi)
            if hi >= lo:
                out[kind].extend(lo + int(j) for j in su[lo:hi + 1].nonzero().reshape(-1).tolist())
        return out


def _held_names(held: Dict[str, List[int]]) -> str:
    """The holder naming for the STRANDED line: the first 8 ids per zone plus how many more the id list holds (one line, never a list dump; the naming itself never
    makes a STRANDED line -- it decorates the existing one)."""
    parts = []
    for z in ("hot", "track"):
        ids = list(held.get(z, ()))
        shown = ids[:8]
        extra = len(ids) - len(shown)
        parts.append(f"{z} ids {shown}" + (f" +{extra} more" if extra > 0 else ""))
    return ", ".join(parts)


def pair_ranges(zp: "ZonePlan", pairs: Sequence[int]) -> List[Tuple[int, int]]:
    """The id ranges (inclusive) of the hot and track zones of these seat pairs."""
    out = []
    for p in pairs:
        out.append(zp.hot_pair_ids(p))
        if zp.track_per_seat:
            out.append(zp.track_pair_ids(p))
    return out


class StateCacheOps(Ops):
    def __init__(self, zp: ZonePlan, *, driver: Any = None, posts: Optional["SeatPosts"] = None, zero: Any = None, alloc: Any = None):
        self.zp, self.driver, self.posts, self.zero, self.alloc = zp, driver, posts, zero, alloc
        self.ring: Optional["SeatRing"] = None

    def _has_track(self) -> bool:
        """Do the seats' states in host RAM have a zone (slots in one piece: they are pinned as they are drawn)?"""
        return self.zp is None or bool(self.zp.track_per_seat)

    def map_pair(self, pair: int) -> int:
        from flliper.srt import formhp_statecache as sc

        # formhp-sitze2-1111 live int13b (1): the TRACK zone (pinned host NUMA pages) is the one that fails physically when the host has no page to give (boot, 530x
        # ``cuMemCreate(host NUMA 24 MiB) CUDA_ERROR_OUT_OF_MEMORY``). It maps FIRST: a host failure then costs no VRAM at all -- before, every retry mapped the pair's hot VRAM
        # (36 cuMemCreate + zero kernel) only to unmap it again. A pair is whole or absent either way: a hot failure after the track went in gives the track back.
        if not self._has_track():
            return sc.zone_map("hot", pair, driver=self.driver, zero=self.zero)
        got = sc.zone_map("track", pair, driver=self.driver, zero=self.zero)
        try:
            got += sc.zone_map("hot", pair, driver=self.driver, zero=self.zero)
        except Exception:
            # formhp-zerofence-1111 (boot int12b, Xid 13 MMU fault on the 5090, GPU core: FillFunctor<uchar> grid 3072 = the zero of a pair's pages):
            # the zero kernels ``zone_map("track")`` just queued on this thread's stream have NOT run yet -- ``cuMemUnmap`` is not stream-ordered, so the unmap below
            # would take the pages away from queued kernels. The stream is fenced first; if the fence itself fails nothing is unmapped (formhp-sitze2-1111: with the
            # host side mapped first, the pair's unwind is the TRACK zone, the same fence rule applies to it).
            if _fence_zero_stream():
                sc.zone_unmap("track", pair, driver=self.driver)  # a pair is whole or absent
            raise
        return got

    def unmap_pair(self, pair: int) -> int:
        from flliper.srt import formhp_statecache as sc

        return (sc.zone_unmap("track", pair, driver=self.driver) if self._has_track() else 0) + sc.zone_unmap("hot", pair, driver=self.driver)

    def apply_posts(self, seats: int) -> int:
        return self.posts.apply(seats) if self.posts is not None else 0

    def apply_ring(self, seats: int, grow: bool) -> int:
        return self.ring.apply(seats, grow) if getattr(self, "ring", None) is not None else 0

    def ring_named(self, seats: int) -> int:
        return self.ring.named_above(seats) if getattr(self, "ring", None) is not None else 0

    def apply_big(self, job: "Job") -> int:
        bp = big_pool()
        return bp.execute(job.graph_map, job.graph_release, take_owed=(job.kind == "unmap"), live=job.seats) if bp is not None else 0


def _posts_zero(ptr: int, nbytes: int) -> None:
    """formhp-sitze2ab-1111 postzero default seam: zero a fresh range through ``_zero_range`` -- inside a seat job that runs on the map thread's stream, and the job's end
    event (``SeatMapper._record_end``) has the kernel done before the seats are let in. WITHOUT any CUDA device there is nothing to protect and nobody reads the range
    (pure CPU harness): return silently -- ON A BOOT WITH A DEVICE ``_zero_range`` stays strict and names a failing zero."""
    try:
        import torch

        if not torch.cuda.is_available():
            return
    except Exception:  # noqa: BLE001 -- no torch at all: the same CPU-only case
        return
    _zero_range(ptr, nbytes)


#: formhp-sitze2ab-1111 postzero (review A1): naming the unreadable NATIVE extent list is once per process (the Mindestform repeats every apply, the line must not)
_POSTS_EXT_SAID = {"said": 0}


class SeatPosts:
    """The span-mapped posts that follow the seats (spec ring rows, req_to_token rows): rows ``0..seats`` stay mapped. Each post is
    a saver allocation (``tms().info(ptr)``); one that is not stays booked and is NAMED once (the pages could not be unmapped).
    ``own`` (formhp_one_piece.SeatRows): the spec ring where a row lies in one piece, on pages of its own; it follows the same rows."""

    def __init__(self, tms: Any, granule: int, cap_seats: int, zero: Any = None, lister: Any = None, own: Any = None):
        self.own = own
        self.tms, self.g, self.cap = tms, int(granule), int(cap_seats)
        #: formhp-sitze2ab-1111 postzero: the zeroing of the freshly mapped bytes (test seam; default ``_posts_zero`` -> ``_zero_range`` on the map thread's stream)
        self._zero = zero or _posts_zero
        #: formhp-sitze2ab-1111 postzero (review A1): the reader of the NATIVE extents (``l15_hold_share.list_extents``; None = its own standard symbol, a test puts a fake in)
        self._lister = lister
        self.posts: List[Dict[str, Any]] = []
        self.unmanaged: List[str] = []
        self.unmanaged_at: Dict[str, Tuple[int, int]] = {}   # formhp-bs16fix-b3-1113: name -> (ptr, nbytes) of a tensor that is no saver allocation of its own
        self.mapped_rows = None  # rows 0..mapped_rows are mapped

    def add_slots(self, name: str, t: Any, layers: int, rows: int, row_bytes: int) -> None:
        """A ``[layers, rows, ...]`` tensor keyed by request row (the spec ring): ``slot_spans``."""
        self._add(name, t, "slots", layers=int(layers), rows=int(rows), row_bytes=int(row_bytes))

    def add_rows(self, name: str, t: Any, rows: int, row_bytes: int) -> None:
        """A ``[rows, ...]`` row-major tensor (req_to_token): ``row_spans``."""
        self._add(name, t, "rows", layers=1, rows=int(rows), row_bytes=int(row_bytes))

    def _add(self, name: str, t: Any, kind: str, *, layers: int, rows: int, row_bytes: int) -> None:
        try:
            info = self.tms.info(int(t.data_ptr())) if getattr(self.tms, "available", True) else None
        except Exception:  # noqa: BLE001
            info = None
        if info is None:
            self.unmanaged.append(name)
            try:
                self.unmanaged_at[name] = (int(t.data_ptr()), int(t.numel()) * int(t.element_size()))
            except Exception:  # noqa: BLE001 -- the naming below is an instrument; a tensor stand-in without numel is simply not placed
                pass
            return
        self.posts.append({"name": name, "ptr": int(t.data_ptr()), "kind": kind, "layers": layers, "rows": rows,
                           "row_bytes": row_bytes, "alloc": int(info.size), "mapped": None})

    def _spans(self, p: Dict[str, Any], keep_rows: int):
        from flliper.srt.pdflip import d_seat_vram as V

        cuts = sorted({self._keep(n) for n in range(1, self.cap + 1)})
        if p["kind"] == "slots":
            g = V.SlotTensorGeom(p["name"], p["layers"], p["rows"], p["row_bytes"], p["alloc"])
            return V.slot_spans(g, keep_rows, self.g, cuts=cuts)
        g = V.RowTensorGeom(p["name"], p["rows"], p["rows"], p["row_bytes"], p["alloc"])
        # formhp-bs16fix-b3-1113: the allocation's slack behind the tensor stays mapped, as for the slot posts -- the caching allocator may have put a tensor there
        # (16 seats: the spec ring's replayssm_g, 1.79 MiB, sits in req_to_token's last 2 MiB; unmapped -> Xid 13 at the first verify, boot 095554_6429a75613)
        return V.row_spans_keep_slack(g, keep_rows, self.g, cuts=cuts)

    @staticmethod
    def _keep(n: int) -> int:
        return int(n) + 1  # rows 0..n: row 0 is the padding row

    def bytes_at(self, seats: int) -> int:
        from flliper.srt.pdflip import d_seat_vram as V

        return sum(V.span_bytes(self._spans(p, self._keep(seats))) for p in self.posts) + (self._keep(seats) * int(self.own.row_bytes) if self.own is not None else 0)

    def unmanaged_where(self) -> List[str]:
        """formhp-bs16fix-b3-1113: WHERE each unmanaged tensor lives -- inside the saver allocation of a managed post (behind that post's tensor: the caching allocator put it into the
        allocation's slack; the post's plan keeps the slack mapped, so the tensor stays mapped) or on its own (not a saver allocation at all). One line each, for the boot log: the
        16-seat Xid 13 (boot 095554_6429a75613) was ``replayssm_g`` inside ``req_to_token``'s slack, unmapped by the row plan."""
        out: List[str] = []
        for name, (ptr, nbytes) in sorted(self.unmanaged_at.items()):
            host = next((p for p in self.posts if int(p["ptr"]) <= ptr < int(p["ptr"]) + int(p["alloc"])), None)
            if host is None:
                out.append(f"SEAT-POSTS {name} ptr={ptr:#x} {nbytes} B is no saver allocation and lies in no post's allocation: always mapped")
                continue
            tensor_end = int(host["layers"]) * int(host["rows"]) * int(host["row_bytes"])
            off = ptr - int(host["ptr"])
            out.append(f"SEAT-POSTS {name} ptr={ptr:#x} {nbytes} B lies INSIDE the saver allocation of post {host['name']} (offset {off} of {int(host['alloc'])}, that tensor ends at "
                       f"{tensor_end}): the slack behind a post's tensor stays mapped -- {'in the slack' if off >= tensor_end else 'INSIDE ITS TENSOR RANGE (defect)'}")
        return out

    @staticmethod
    def _span_diff(new, old) -> List[Tuple[int, int]]:
        """formhp-sitze2ab-1111 postzero: the byte ranges a LIVE ``tms_set_spans`` maps FRESH -- pure, sorted interval sets in, sorted disjoint intervals out.
        A prev extent keeps its bytes only when it lies WHOLLY inside ONE range of the new plan (``d_seat_vram.slot_spans`` docstring: a live apply "keeps only extents
        wholly inside one range of the new plan -- every other extent is released and its range mapped FRESH, i.e. its bytes are gone"; ``straddling`` in the same file
        judges exactly this containment). Everything the retained extents do not cover inside the new plan therefore reads as fresh pages."""
        kept = sorted((int(a), int(b)) for a, b in old if any(na <= a and b <= nb for na, nb in ((int(x), int(y)) for x, y in new)))
        out: List[Tuple[int, int]] = []
        for a, b in sorted((int(x), int(y)) for x, y in new):
            cur = int(a)
            for ka, kb in kept:
                if kb <= cur or ka >= b:
                    continue
                if ka > cur:
                    out.append((cur, min(ka, int(b))))
                if kb > cur:
                    cur = min(kb, int(b))
                if cur >= b:
                    break
            if cur < b:
                out.append((cur, int(b)))
        merged: List[Tuple[int, int]] = []
        for a, b in sorted(out):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(int(b), merged[-1][1]))
            else:
                merged.append((a, int(b)))
        return merged

    def _old_extents(self, p: Dict[str, Any]) -> List[Tuple[int, int]]:
        """formhp-sitze2ab-1111 postzero (review A1): what stands mapped NOW, as byte intervals -- the NATIVE extent list of the saver, read BEFORE this post's
        ``set_spans``. The native list is the truth: a failed set leaves it current while ``p['spans']`` ages. ``[]`` = the stock mapping (one extent over the whole
        allocation, ``pdflip/tms_csrc/core.cpp`` set_spans ~503); ``[(offset, size)]`` -> ``[(o, o + size)]``. Unreadable (exception, or None = no ``tms_list_extents``
        in this build): the Mindestform -- the last applied spans when there are some, else the stock extent -- named ONCE per process."""
        ext = None
        why = None
        try:
            from flliper.srt.pdflip import l15_hold_share as L

            ext = L.list_extents(int(p["ptr"]), lister=self._lister)
        except Exception as exc:  # noqa: BLE001 -- the Mindestform below is the OOM-safe reading of the old plan
            why = f"{type(exc).__name__}: {exc}"
        if why is not None and not _POSTS_EXT_SAID["said"]:   # the exception case only: named once per process, the Mindestform itself repeats every apply
            _POSTS_EXT_SAID["said"] = 1
            logger.info("%s SEAT-POSTS native extents unreadable (%s): the stock extent / last applied spans are the old plan", MARK, why)
        if why is not None or ext is None:   # Mindestform: last applied spans when there are some, else the stock extent
            last = p.get("spans")
            if last is None:
                return [(0, int(p["alloc"]))]
            return [(int(a), int(b)) for a, b in last]
        if not ext:
            return [(0, int(p["alloc"]))]   # [] = the stock mapping: ONE extent over the whole allocation (core.cpp set_spans ~503)
        return [(int(o), int(o) + int(z)) for o, z in ext]

    def apply(self, seats: int) -> int:
        """Set every post's spans for ``seats`` (rows ``0..seats``) with ``tms_set_spans(now=True)``. -> the change in mapped bytes.
        formhp-sitze2ab-1111 postzero: the bytes THIS call maps fresh are zeroed before ``mapped_rows`` rises. Fresh = the new plan minus the NATIVE extents that lie
        WHOLLY inside one of its ranges (a live apply releases every other extent and maps its range fresh -- ``slot_spans``, the stock form is one extent so the FIRST
        apply re-maps and re-zeroes everything below its line, hf6s log); a row that was never written would else read RAW VRAM (hf6s Xid 13: out_cache_loc
        54849536 from an uninitialised cell) where the birth's ``zero_()`` used to hand out the padding row 0. A failing zero is the named job error
        (``_zero_range`` raises), never a mapping that goes on with raw pages; the job's end event (``SeatMapper._record_end``) has the zero kernels run before the seats
        are let in."""
        from flliper.srt.pdflip import d_seat_vram as V

        before = sum(int(p["mapped"]) if p["mapped"] is not None else V.span_bytes(self._spans(p, self._keep(self.cap))) for p in self.posts)
        after = 0
        for p in self.posts:
            spans = self._spans(p, self._keep(seats))
            old = self._old_extents(p)   # BEFORE the set: the native list is what the coming apply keeps or releases
            rc = self.tms.set_spans(p["ptr"], spans, now=True)
            if int(rc) != 0:
                raise RuntimeError(f"{MARK}: tms_set_spans of {p['name']} for {seats} seats failed (rc={rc})")
            for a, b in self._span_diff(spans, old):   # BEFORE mapped_rows rises (the loop below sets it only at its end)
                try:
                    self._zero(int(p["ptr"]) + int(a), int(b) - int(a))
                except Exception as exc:   # noqa: BLE001 -- named, with the post; no mapping on with raw pages
                    raise RuntimeError(f"{MARK}: zeroing the fresh bytes of {p['name']} ({int(a)}..{int(b)}) failed: {type(exc).__name__}: {exc}") from exc
            p["spans"] = spans
            p["mapped"] = V.span_bytes(spans)
            after += p["mapped"]
        moved = self.own.set_mapped(self._keep(seats), self._zero) if self.own is not None else 0      # (a shrink's job has waited for the end fence)
        self.mapped_rows = self._keep(seats)
        return after - before + moved


# ---------------------------------------------------------------------------------------------------------------------------------
# stage 2b: the KV ring per seat (formhp_kvstream arenas, prefix-mapped) and the draft window pool's formula
# ---------------------------------------------------------------------------------------------------------------------------------
def ring_pages_for_seats(n: int, n_q_per_seat: int, cap_cells: int = 2051) -> int:
    """Pages per layer the KV ring needs for ``n`` seats: ``formhp_kvstream.safe_slots(n_q_per_seat x n, cap)`` (n_q x (ceil(cap / 4) + 2), at least the
    resolve block): the ring must hold the distinct blocks of ONE call of every seat's verify rows. 6 seats x 8 rows x 515 = 24720 (the boot's ring)."""
    from flliper.srt import formhp_kvstream as kvs

    return kvs.safe_slots(int(n_q_per_seat) * max(1, int(n)), int(cap_cells))


def draft_rows_for_seats(n: int, cap: int, block: int, factor: float, chunk: int = 0, exact: Optional[bool] = None) -> int:
    """The draft window pool's mapper capacity for ``n`` seats: the ONE formula ``dflash_solo_pool.solo_pool_draft_slots`` with ``mrr = n`` (design 3.2:
    the formula is the only source). The pool keeps its virtual size at the cap's formula; only this many rows are handed out / backed."""
    from flliper.srt.speculative.dflash_solo_pool import solo_pool_draft_slots

    return solo_pool_draft_slots(cap, block, max(1, int(n)), factor, chunk, exact)


class PrefixArena:
    """A ``[rows, row_bytes]`` uint8 tensor whose PAGES follow a row prefix (the ring's K or V arena of one layer): the virtual range is the cap's
    (reserved once, the tensor's address never changes), the physical pages are mapped in chunks from the front. Born fully mapped (the boot, the
    graph captures and the self-tests run on the cap, as before); ``unmap_to`` gives the chunks above a row count back, ``map_to`` backs them again.
    One mapping per chunk (a chunk is a whole number of granules), so a chunk can be unmapped alone."""

    def __init__(self, rows: int, row_bytes: int, device: Any, *, chunk_rows: int, driver: Any = None, as_tensor: Any = None, granule: int = 0,
                 map_rows: Optional[int] = None):
        import torch

        from flliper.srt import formhp_statecache as sc

        drv = driver if driver is not None else sc._driver()
        idx = torch.device(device).index
        if idx is None and torch.cuda.is_available():
            idx = int(torch.cuda.current_device())
        self.drv, self.dev = drv, drv.device(None if idx is None else int(idx))
        g = int(granule) or int(drv.granularity(True, self.dev))
        self.rows, self.rb, self.g = int(rows), int(row_bytes), g
        # a chunk = whole granules covering ``chunk_rows`` rows (rounded UP: the rows of the last granule stay mapped, harmless)
        self.chunk_bytes = max(g, -(-int(chunk_rows) * self.rb // g) * g)
        self.nbytes = self.rows * self.rb
        self.va = -(-self.nbytes // self.chunk_bytes) * self.chunk_bytes
        self.ptr = drv.reserve(self.va, g)
        self.n_chunks = self.va // self.chunk_bytes
        self.mapped = [False] * self.n_chunks
        # ``map_rows`` (None = the whole arena, as before): only the chunks of the rows the boot's live ring needs are born -- the rest is virtual address (nothing is
        # held outside its phase; a 32-seat ring is ~6.6 GiB of VA and must not be physical at the boot)
        born = self.n_chunks if map_rows is None else self.chunks_for(map_rows)
        for c in range(born):
            self._map_chunk(c)
        keep = {"ptr": self.ptr, "va": self.va}
        if as_tensor is not None:
            raw = as_tensor(self.ptr, self.nbytes)
        else:
            raw = torch.as_tensor(sc._CudaArray(self.ptr, self.nbytes, keep), device=torch.device(device))
        self.t = raw.view(self.rows, self.rb)
        if born >= self.n_chunks:
            self.t.zero_()
        else:
            flat = raw.reshape(-1)
            for c in range(born):
                off = c * self.chunk_bytes
                flat[off: min(off + self.chunk_bytes, self.nbytes)].zero_()

    def _map_chunk(self, c: int) -> None:
        off = c * self.chunk_bytes
        h = self.drv.create(self.chunk_bytes, True, self.dev)
        try:
            self.drv.map(self.ptr + off, self.chunk_bytes, h)
        except Exception:
            self.drv.release(h)
            raise
        self.drv.release(h)
        self.drv.set_access(self.ptr + off, self.chunk_bytes, self.dev)
        self.mapped[c] = True

    def chunks_for(self, rows: int) -> int:
        return min(self.n_chunks, -(-int(rows) * self.rb // self.chunk_bytes))

    def mapped_rows(self) -> int:
        n = 0
        while n < self.n_chunks and self.mapped[n]:
            n += 1
        return min(self.rows, n * self.chunk_bytes // self.rb)

    def unmap_to(self, rows: int) -> int:
        """Release the chunks above ``rows`` rows (the caller fenced every reader). -> bytes released."""
        keep, freed = self.chunks_for(rows), 0
        for c in range(self.n_chunks - 1, keep - 1, -1):
            if self.mapped[c]:
                self.drv.unmap(self.ptr + c * self.chunk_bytes, self.chunk_bytes)
                self.mapped[c] = False
                freed += self.chunk_bytes
        return freed

    def map_to(self, rows: int, zero: Any = None) -> int:
        """Back the chunks up to ``rows`` rows (zeroed through ``zero(ptr, nbytes)``). A failed create unwinds this call's chunks. -> bytes mapped."""
        want, got, done = self.chunks_for(rows), 0, []
        try:
            for c in range(want):
                if not self.mapped[c]:
                    self._map_chunk(c)
                    done.append(c)
                    got += self.chunk_bytes
        except Exception:
            for c in done:
                try:
                    self.drv.unmap(self.ptr + c * self.chunk_bytes, self.chunk_bytes)
                except Exception:  # noqa: BLE001
                    pass
                self.mapped[c] = False
            raise
        if zero is not None:
            for c in done:
                zero(self.ptr + c * self.chunk_bytes, self.chunk_bytes)
        return got


class SeatRing:
    """The KV ring's seat side: ``arenas`` = every layer's K and V ``PrefixArena``, ``streams`` = the layers' ``LayerStream`` (the device word). The MAP THREAD
    backs / releases the arena chunks (``apply``); the SCHEDULER THREAD moves the device word (``set_live``: enqueued on the resolve stream, no wait) -- on a grow
    after the chunks are mapped, on a shrink BEFORE the end fence (stream order: no resolve that could read the chunks is queued behind it)."""

    def __init__(self, streams: Sequence[Any], arenas: Sequence[PrefixArena], n_q_per_seat: int, cap_cells: int = 2051, zero: Any = None, pages_of: Optional[Callable[[int], int]] = None):
        """``pages_of(seats)`` = the pages a layer needs, where the rule is another one than so many rows a seat (:func:`ring_by`)."""
        self.streams, self.arenas = list(streams), list(arenas)
        self.nq, self.cap_cells, self.zero, self.pages_of = int(n_q_per_seat), int(cap_cells), zero, pages_of
        self.live_pages = max((int(getattr(s, "live_slots", s.n_slots)) for s in self.streams), default=0)

    def pages_for(self, seats: int) -> int:
        if self.pages_of is not None and self.streams and self.arenas:
            a = self.arenas[0]                               # (what is mapped is whole granules: the ring is as large as they are)
            return min(int(self.streams[0].n_slots), a.chunks_for(int(self.pages_of(seats)) * 4) * a.chunk_bytes // (4 * a.rb))
        return min(max(int(s.n_slots) for s in self.streams), ring_pages_for_seats(seats, self.nq, self.cap_cells)) if self.streams else 0

    def bytes_for(self, seats: int) -> int:
        """What the arenas of all layers hold for ``seats`` seats."""
        rows = self.pages_for(seats) * 4
        return sum(a.chunks_for(rows) * a.chunk_bytes for a in self.arenas)

    def mapped_bytes(self) -> int:
        return sum(sum(a.mapped) * a.chunk_bytes for a in self.arenas)

    def stands_for(self, seats: int) -> bool:
        """Has every arena its pages for so many seats?"""
        rows = self.pages_for(seats) * 4
        return all(all(a.mapped[: a.chunks_for(rows)]) for a in self.arenas)

    def per_seat_mib(self, seats_lo: int, seats_hi: int) -> float:
        """MiB (all layers, K and V) the ring holds between two seat counts: what a seat pair's ring costs (rounded to the arenas' chunks)."""
        hi = sum(a.chunks_for(self.pages_for(seats_hi) * 4) for a in self.arenas) * (self.arenas[0].chunk_bytes if self.arenas else 0)
        lo = sum(a.chunks_for(self.pages_for(seats_lo) * 4) for a in self.arenas) * (self.arenas[0].chunk_bytes if self.arenas else 0)
        return (hi - lo) / _MIB

    def set_live(self, seats: int) -> int:
        """Scheduler thread: the live ring size for ``seats`` seats on every layer (one tiny kernel each, enqueued on the CURRENT stream, never waited for; SeatRuntime._ring_live makes that the rounds')."""
        pages = self.pages_for(seats)
        for s in self.streams:
            s.set_live_slots(pages)
        self.live_pages = pages
        return pages

    def named_above(self, seats: int) -> int:
        """Map thread, behind the end fence and in front of :meth:`apply`: how many blocks the layers' tables still keep at places above ``seats`` seats' ring. The memory of such a place may not go: the next round that
        hits the block reads it, which is an MMU fault, or another request's cells once the place has memory again. The order on the rounds' stream (SeatRuntime._ring_live) leaves none; nothing else in the server would
        notice one. The highest place of every layer in one read; counted only when there is something to count."""
        pages, tables = self.pages_for(seats), [s.page_table for s in self.streams]
        if not tables:
            return 0
        import torch

        if int(torch.stack([t.max() for t in tables]).max()) < pages:
            return 0
        return int(torch.stack([(t >= pages).sum() for t in tables]).sum())

    def apply(self, seats: int, grow: bool) -> int:
        """Map thread: back (grow) or release (shrink) the arenas for ``seats`` seats. -> bytes (always positive)."""
        rows = self.pages_for(seats) * 4
        tot = 0
        for a in self.arenas:
            tot += a.map_to(rows, self.zero) if grow else a.unmap_to(rows)
        return tot


_RING: Dict[str, Any] = {"streams": [], "arenas": []}


def ring_by(pages_of: Optional[Callable[[int], int]]) -> None:
    """In front of the pool's birth: the K/V ring has pages of its own, granule by granule, and ``pages_of(seats)`` of them a layer are needed for so many seats (Mistral Large 5: formhp_seat_pages has them follow the
    requests). The whole ring stands at first, the captures use it. None = as before."""
    _RING["pages_of"] = pages_of


def ring_of(zero: Any = None) -> Optional["SeatRing"]:
    """The ring that :func:`ring_by` announced, once it is born; None = there is none."""
    rule = _RING.get("pages_of")
    if rule is None or not _RING["streams"] or len(_RING["arenas"]) != 2 * len(_RING["streams"]):
        return None
    return SeatRing(_RING["streams"], _RING["arenas"], int(_RING.get("nq", 8)), int(_RING.get("cap", 2051)), zero=zero, pages_of=rule)


def ring_device_bytes() -> int:
    """What that ring takes on the card outside torch (the K/V post has it booked)."""
    ring = ring_of()
    return 0 if ring is None else ring.mapped_bytes()


def on_rounds_stream(sched: Any) -> Any:
    """The stream the rounds run on, as the current one (without the overlap they run on the one that is)."""
    cu = _cuda()
    fwd = getattr(sched, "forward_stream", None) if getattr(sched, "enable_overlap", True) else None
    return cu.stream(fwd) if cu is not None and fwd is not None else contextlib.nullcontext()


def n_q_per_seat(plan: Any) -> int:
    """Verify rows one seat puts into a resolve call: the boot plan's ``n_q_max`` over its seats (``max_running_requests``); 8 (the draft block) if unknown."""
    try:
        from flliper.srt.runtime_context import get_server_args

        seats = max(1, int(getattr(get_server_args(), "max_running_requests", 0) or 0))
        return max(1, int(plan.n_q_max) // seats)
    except Exception:  # noqa: BLE001
        return 8


def register_ring_streams(streams: Sequence[Any], nq: int = 8, cap_cells: int = 2051) -> None:
    _RING.update(streams=list(streams), nq=int(nq), cap=int(cap_cells))
    # the arenas were born with the floor seats' chunks only: the layers' live ring size (the device word) starts at the same size -- no resolve places a block in a page nobody mapped
    floor = None if _RING.get("pages_of") is not None else ring_floor_seats()
    if floor is not None and ring_armed() and _RING["arenas"] and len(_RING["arenas"]) == 2 * len(_RING["streams"]):
        pages = ring_pages_for_seats(floor, nq, cap_cells)
        for st in _RING["streams"]:
            if pages < int(st.n_slots):
                st.set_live_slots(pages)


def ring_armed(env: Optional[Mapping[str, str]] = None) -> bool:
    """The ring follows the seats when the seats are dynamic and the stream is on (the same env pair every rank answers alike)."""
    return armed(env) and _env_on(os.environ if env is None else env, "FLLIPER_FORMHP_KV_STREAM", True)


def ring_floor_seats() -> Optional[int]:
    """The seats the boot's ring is sized for: the fixed hot range of the GDN pool (``zone_floor`` - spare, 2 seats at fp32), None when no zone is planned."""
    try:
        from flliper.srt import formhp_statecache as sc
        from flliper.srt.formhp_construct import get_process_boot

        got = get_process_boot()
        post = getattr(got[0], "gdn_post", None) if got else None
        zf = int(getattr(getattr(post, "statecache", None), "zone_floor", 0) or 0)
        return max(1, zf - sc.spare_slots()) if zf else None
    except Exception:  # noqa: BLE001
        return None


def make_arenas(rows: int, row_bytes: int, device: Any, layer: int, n_q_per_seat: int, cap_cells: int = 2051):
    """``formhp_kvstream``'s arena birth: two uint8 ``[rows, row_bytes]`` tensors (K, V) of one layer -- ``PrefixArena`` tensors when the seats are
    dynamic on a CUDA card (chunk = the pages of ONE seat pair's ring step), else plain ``torch.zeros`` as before."""
    import torch

    dev = torch.device(device)
    if _RING.get("pages_of") is not None and dev.type == "cuda":
        ak, av = (PrefixArena(rows, row_bytes, device, chunk_rows=1) for _ in range(2))
        _RING["arenas"].extend([ak, av])
        return ak.t, av.t
    if not ring_armed() or dev.type != "cuda":
        return (torch.zeros((rows, row_bytes), dtype=torch.uint8, device=device), torch.zeros((rows, row_bytes), dtype=torch.uint8, device=device))
    step_pages = max(1, ring_pages_for_seats(2, n_q_per_seat, cap_cells) - ring_pages_for_seats(1, n_q_per_seat, cap_cells))
    floor = ring_floor_seats()
    born_rows = None if floor is None else ring_pages_for_seats(floor, n_q_per_seat, cap_cells) * 4
    ak = PrefixArena(rows, row_bytes, device, chunk_rows=step_pages * 4, map_rows=born_rows)
    av = PrefixArena(rows, row_bytes, device, chunk_rows=step_pages * 4, map_rows=born_rows)
    _RING["arenas"].extend([ak, av])
    return ak.t, av.t


# ---------------------------------------------------------------------------------------------------------------------------------
# stage 4 (4) + bs32-1110 A3: the graph pools of the LARGE buckets -- ONE torch_memory_saver tag (and one private capture pool) PER RUNG of the decode ladder above the small pool.
# WHICH rung is mapped is decided by the Hauptverteiler (formhp_vram_haus.GraphAccount / ``graph_plan_map`` / ``graph_plan_release``);
# this module only EXECUTES (resume / pause a tag) and reports what it did. No threshold lives here.
# ---------------------------------------------------------------------------------------------------------------------------------
BIG_TAG_PREFIX = "seat_graphs_big"
ENV_BIGPOOL = "FLLIPER_FORMHP_SEATS_BIGPOOL"
ENV_SMALL = "FLLIPER_FORMHP_SEATS_SMALL_BS"
DEFAULT_SMALL_BS = 8


def rung_tag(size: int) -> str:
    """The saver tag of the ladder rung ``size`` (= bs): ``seat_graphs_big10``, ``seat_graphs_big12``, ..."""
    return f"{BIG_TAG_PREFIX}{int(size)}"


BIG_TAG = rung_tag(10)   # the first rung of the stock ladder above 8 (the successor of the single tag of formhp-seats-1109 stage 4; tests use it as a sample)


def small_bs(env: Optional[Mapping[str, str]] = None) -> int:
    """The largest bucket of the always-mapped SMALL pool (design 3.4: buckets 1..8); the rungs above it are the Hauptverteiler's accounts."""
    env = os.environ if env is None else env
    try:
        return max(1, int(str(env.get(ENV_SMALL, "") or "").strip() or DEFAULT_SMALL_BS))
    except ValueError:
        return DEFAULT_SMALL_BS


_BIG_ON: Dict[str, Any] = {"on": None}


def big_pool_on() -> bool:
    """Are the rung pools split off? Seats dynamic, ``FLLIPER_FORMHP_SEATS_BIGPOOL`` (default ON), the boot's decode ladder (``--cuda-graph-bs-decode``) has a rung above
    ``small_bs`` and the memory saver is on (a tag can only be paused when its allocations went through the saver). Decided once from the server args; inert for <= 8 seats."""
    on = _BIG_ON["on"]
    if on is None:
        on = False
        try:
            if armed() and _env_on(os.environ, ENV_BIGPOOL, True):
                from flliper.srt.runtime_context import get_server_args

                sa = get_server_args()
                from flliper.srt.formhp_rows import capture_bs_given

                bl = capture_bs_given(sa)
                on = bool(bl) and max(int(b) for b in bl) > small_bs() and bool(getattr(sa, "enable_memory_saver", False))
        except Exception:  # noqa: BLE001
            on = False
        _BIG_ON["on"] = on
    return bool(on)


def graph_tag_for(size: int, is_decode_runner: bool) -> Optional[str]:
    """The saver tag a decode graph of ``size`` (= bs) is captured under: ``seat_graphs_big<size>`` above the small pool (one tag per rung), None at or below it (the stock tag / pool)."""
    return rung_tag(size) if (is_decode_runner and big_pool_on() and int(size) > small_bs()) else None


_BIG_POOLS: Dict[Any, Any] = {}


def big_pool_handle(device_module: Any, key: Any = None) -> Any:
    """The private capture pool of ONE rung of one runner (``key`` = (runner, tag)): a tag never shares a pool's free lists with another tag, or pausing the tag would unmap
    segments the other graphs still use (adaptive_graph_memory's finding). The rungs therefore do not reuse each other's activation memory (the price of the per-rung release)."""
    h = _BIG_POOLS.get(key)
    if h is None:
        h = _BIG_POOLS[key] = device_module.graph_pool_handle()
    return h


def _account() -> Any:
    from flliper.srt import formhp_vram_haus as _haus

    return _haus.GRAPHS


class BigRungRefused(RuntimeError):
    """formhp-bigresume-1110: a graph rung's resume was REFUSED (the Hauptverteiler had no live room for its MiB, or the card answered rc != 0) -- the rung is PAUSED, nothing is mapped, the
    process lives. The seat job that carried it fails like any map failure (``MAP FAILED``, the booking goes back, the request waits for an event)."""


_GRAPH_ROOM: Dict[str, Any] = {"fn": None}


def _graph_room_fn() -> Any:
    """The executor the Hauptverteiler uses to make a rung's room (scheduler thread only): the installed seat runtime's arena seat place. None = none installed."""
    return _GRAPH_ROOM["fn"]


def _mapper() -> Any:
    """The ONE door every saver call of a rung runs through (counts per post, see ``formhp_vram_mapper``)."""
    from flliper.srt import formhp_vram_mapper as _m

    return _m


class BigPool:
    """ONE rung's executor: its tag's state machine on the map thread -- ``mapped`` (born at the boot's capture) -> ``paused`` -> ``resumed`` ... ``adapter`` = the
    torch_memory_saver adapter (``pause(tag)`` / ``resume(tag)`` -- resume VERIFIES the map; a failed one raises) and ``tag_bytes(tag)``. It decides NOTHING: ``resume()`` /
    ``pause()`` run when the Hauptverteiler's plan names the rung; every flip and the rung's MiB are reported to its account (``GraphAccount``). Contents are scratch (graph
    activations and outputs, rewritten by every replay), so nothing is saved or restored."""

    def __init__(self, adapter: Any, size: int = 0, tag: Optional[str] = None):
        self.adapter, self.size = adapter, int(size)
        self.tag = tag if tag is not None else rung_tag(size)
        self.bytes = 0
        self.pauses = self.resumes = 0
        self.refusals = 0          # formhp-bigresume-1110: resumes refused (the Hauptverteiler's live cap, or the card's rc)
        self.pre_victims = 0.0     # MiB the scheduler thread made free for this rung BEFORE the map job (``SeatRuntime._graph_room``); named on the resume line
        self.boss: Any = None      # test seam: the decider this rung's resume is booked at (default: the runtime's / the process's Hauptverteiler)
        self.ms: List[float] = []
        #: bytes a pause at the CAPTURE released before the seat runtime existed -- the first UNMAP job reports them to the Hauptverteiler as a release (what the engage's
        #: pause of the old single pool did)
        self.owed = 0
        self._mapped_s = 0.0
        self._t_state = time.perf_counter()

    @property
    def state(self) -> str:
        """formhp-roomoom-1110 (architekt-review 3.3: the Sitzzustand lives ONLY in the Hauptverteiler's account): a rung is "mapped" or "paused" exactly as the account
        (``GraphAccount.mapped``) says -- the executor keeps no second copy. It writes the account through ``_flip`` (it reports every flip), nowhere else."""
        return "mapped" if _account().mapped.get(self.size, True) else "paused"

    def mib(self) -> float:
        return self.bytes / _MIB

    def mapped_s(self) -> float:
        return self._mapped_s + ((time.perf_counter() - self._t_state) if self.state != "paused" else 0.0)

    def _flip(self, to: str, ev: str, ms: float, cause: str = "", live: Optional[int] = None, extra: str = "") -> None:
        now = time.perf_counter()
        if self.state != "paused":
            self._mapped_s += now - self._t_state
        self._t_state = now
        _account().report_state(self.size, to != "paused")   # the ONLY write of the rung's state
        logger.info("%s BIGPOOL ev=%s rung=%d tag=%s mib=%.1f live=%s ms=%.2f%s%s", MARK, ev, self.size, self.tag, self.mib(), "-" if live is None else int(live), ms,
                    f" {extra}" if extra else "", f" ({cause})" if cause else "")

    def _size(self) -> None:
        try:
            self.bytes = max(self.bytes, int(self.adapter.tag_bytes(self.tag) or 0)) or self.bytes
        except Exception:  # noqa: BLE001 -- the size is an instrument; the pause is what matters
            pass
        _account().report_mib(self.size, self.mib())

    def pause_after_capture(self) -> int:
        """Directly after the rung's capture (a boot lifecycle step, the same for every rung -- the boot's peak is the MAX of the rungs, never their sum): pause the tag.
        Idempotent per allocation in the saver (a second runner that captured into the same tag after a pause is caught by the next call). -> bytes released."""
        t0 = time.perf_counter()
        was, before = self.state, self.bytes
        self._size()
        if was == "paused" and self.bytes <= before:
            return 0   # 10.11. (7xc5c3, seats=16): already paused by pause_above and nothing new captured into the tag -- no second saver pause
        _mapper().pause(self.adapter, self.tag, f"graph rung {self.size}")
        self.pauses += 1
        self.owed += self.bytes if was != "paused" else max(0, self.bytes - before)   # a second runner's graphs into the same tag after a pause add their growth
        self._flip("paused", "pause", (time.perf_counter() - t0) * 1e3, "capture done")
        self.ms.append((time.perf_counter() - t0) * 1e3)
        return self.bytes

    def _boss(self) -> Any:
        """The decider this rung's resume is booked at: an injected one (tests), else the seat runtime's Hauptverteiler, else the process's (``graph_boss``)."""
        if self.boss is not None:
            return self.boss
        rt = _RT
        return book_boss(getattr(rt, "boss", None) if rt is not None else None)

    def _saver_resume(self) -> None:
        """formhp-bigresume-1110 (c): the saver's resume with its CODE -- ``adapter.resume_rc`` (the hook's ``tms_resume_rc``: an out-of-memory map comes back as rc 2 with the tag rolled
        back to PAUSED) instead of the void ``tms_resume``, which exits the rank (7xc5c4 f7189ca0b2: ``tms_resume failed rc=2 tag=seat_graphs_big16 (void ABI: exiting)``). An adapter
        without ``resume_rc`` (a test double, the Noop) resumes as before; its exception (a verified-map failure) passes through unchanged."""
        rc = _mapper().resume(self.adapter, self.tag, f"graph rung {self.size}")
        if rc != 0:
            raise BigRungRefused(f"{MARK} BIGPOOL resume of rung {self.size} ({self.tag}) REFUSED by the card: saver rc={rc} ({'out of memory' if rc == 2 else 'CUresult'}); "
                                 f"the tag is PAUSED again (rolled back), nothing is mapped")

    def resume(self, live: Optional[int] = None) -> int:
        """Map the tag (the plan named this rung). formhp-bigresume-1110: the resume is a BOOKING at the Hauptverteiler -- the rung asks for its MiB first
        (``graph_resume_book``: the driver's live free less the hard floor, the grown rows / cold experts made free where this thread may, never below live - 400 MiB), and only a
        granted ask maps. A refusal (the Hauptverteiler's or the card's rc) raises :class:`BigRungRefused` with the rung still PAUSED: the job fails benignly (MAP FAILED, the request
        waits for an event), the process is never exited. Any other failure of a verified map raises as before. -> bytes mapped."""
        if self.state != "paused":
            return 0
        t0 = time.perf_counter()
        room_fn = None if on_map_thread() else _graph_room_fn()
        grant = self._boss().graph_resume_book(self.size, self.mib(), f"rung {self.size} resume", room_fn)
        victims = float(getattr(grant, "victims_mib", 0.0) or 0.0) + self.pre_victims
        self.pre_victims = 0.0
        cap = getattr(grant, "live_cap_mib", None)
        if not grant.ok:
            self.refusals += 1
            logger.warning("%s BIGPOOL ev=resume_refused rung=%d tag=%s mib=%.1f granted_by=haus live_free=%s victims=%.0f refusals=%d (%s) -- nothing mapped, the rung stays paused",
                           MARK, self.size, self.tag, self.mib(), "-" if cap is None else f"{cap:.0f}", victims, self.refusals, grant.reason)
            raise BigRungRefused(f"{MARK} BIGPOOL resume of rung {self.size} ({self.tag}) REFUSED by the Hauptverteiler: {grant.reason}")
        try:
            self._saver_resume()
        except BigRungRefused:
            self.refusals += 1
            raise
        ms = (time.perf_counter() - t0) * 1e3
        self._flip("resumed", "resume", ms, live=live, extra=f"granted_by={getattr(grant, 'granted_by', 'haus')} live_free={'-' if cap is None else f'{cap:.0f}'} victims={victims:.0f}")
        self.owed = 0
        self.resumes += 1
        self.ms.append(ms)
        return self.bytes

    def pause(self, live: Optional[int] = None) -> int:
        """Unmap the tag (the plan named this rung). A failed pause raises (UNMAP FAILED: the rung stays booked). -> bytes released (negative)."""
        if self.state == "paused":
            return 0
        t0 = time.perf_counter()
        self._size()
        _mapper().pause(self.adapter, self.tag, f"graph rung {self.size}")
        ms = (time.perf_counter() - t0) * 1e3
        self._flip("paused", "pause", ms, live=live)
        self.owed = 0
        self.pauses += 1
        self.ms.append(ms)
        return -self.bytes

    def mapped(self) -> bool:
        return self.state != "paused"


class BigPools:
    """The rung executors (``seat_graphs_big<size>``), keyed by rung. Pure execution: :meth:`execute` runs the Hauptverteiler's plan (which rungs to map, which to pause)."""

    def __init__(self, rungs: Sequence[BigPool] = ()):
        self.rungs: Dict[int, BigPool] = {}
        for r in rungs:
            self.add(r)

    def add(self, r: BigPool) -> BigPool:
        self.rungs[int(r.size)] = r
        return r

    def rung(self, size: int) -> Optional[BigPool]:
        return self.rungs.get(int(size))

    def rung_for(self, bs: int) -> Optional[BigPool]:
        """The executor of the graph a batch of ``bs`` requests replays (the smallest rung >= bs), None at or below the small pool."""
        r = _account().rung_for(bs)
        return self.rungs.get(r) if r is not None else None

    def execute(self, map_sizes: Sequence[int] = (), release_sizes: Sequence[int] = (), take_owed: bool = False, live: Optional[int] = None) -> int:
        """Run the plan: resume the named rungs, pause the named ones; ``take_owed`` (an UNMAP job) also reports the release of the capture pauses once. -> net bytes
        (mapped positive, released negative). Without a plan nothing happens."""
        net = 0
        for sz in map_sizes:
            r = self.rungs.get(int(sz))
            if r is not None:
                net += r.resume(live)
        for sz in release_sizes:
            r = self.rungs.get(int(sz))
            if r is not None:
                net += r.pause(live)
        if take_owed:
            for r in self.rungs.values():
                if r.owed and r.state == "paused":
                    net -= r.owed
                    r.owed = 0
        return net

    def pause_all_after_capture(self) -> int:
        return sum(r.pause_after_capture() for r in self.rungs.values())

    def pause_above(self, size: int) -> int:
        """The boot captures the largest shapes first: when a shape of ``size`` starts, every rung ABOVE it is complete -- paused right now."""
        return sum(r.pause_after_capture() for sz, r in self.rungs.items() if sz > int(size) and r.state != "paused")

    def any_paused(self) -> bool:
        return any(r.state == "paused" for r in self.rungs.values())

    def mib(self) -> float:
        return sum(r.mib() for r in self.rungs.values())

    def mapped(self) -> bool:
        return any(r.mapped() for r in self.rungs.values())

    @property
    def resumes(self) -> int:
        return sum(r.resumes for r in self.rungs.values())

    @property
    def pauses(self) -> int:
        return sum(r.pauses for r in self.rungs.values())

    def describe(self) -> str:
        return " ".join(f"{sz}:{r.state}" for sz, r in sorted(self.rungs.items())) or "-"


_BIG: Dict[str, Any] = {"pool": None}


def big_pool() -> Optional[BigPools]:
    return _BIG["pool"]


def install_big_pool(bp: Any) -> None:
    """Install the executors (a :class:`BigPools`; a single :class:`BigPool` is wrapped, the tests' seam). The account learns the rung (born mapped)."""
    if isinstance(bp, BigPool):
        bp = BigPools([bp])
    _BIG["pool"] = bp
    if bp is not None:
        for sz, r in bp.rungs.items():
            _account().register(sz, small_bs())
            _account().report_mib(sz, r.mib())   # (the state is the account's: nothing to report back)


def register_big_rung(adapter: Any, size: int) -> BigPool:
    """The backend's capture of the graph of rung ``size``: the executor exists from then on (born mapped, paused by :func:`pause_big_rungs_above` / :func:`finish_big_capture`),
    and the Hauptverteiler's account knows the rung."""
    pool = _BIG["pool"]
    if pool is None:
        pool = _BIG["pool"] = BigPools()
    r = pool.rung(size)
    if r is None:
        r = pool.add(BigPool(adapter, size=int(size)))
        _account().register(int(size), small_bs())
    return r


def pause_big_rungs_above(size: int) -> int:
    """Called by the backend before it captures a decode graph of ``size`` (largest first): the rungs above it are done -- paused at once (A3)."""
    pool = _BIG["pool"]
    return pool.pause_above(size) if pool is not None else 0


def finish_big_capture() -> int:
    """Called at the end of a decode runner's capture session: the last rung is paused too (A3)."""
    pool = _BIG["pool"]
    return pool.pause_all_after_capture() if pool is not None else 0


def graph_boss(boss: Any) -> Any:
    """The object that answers the graph plans: the Hauptverteiler instance when it has them (it books the event on its ledger), else the account directly (a seat runtime
    without a boss / a test double) -- the decision is ALWAYS the one in formhp_vram_haus."""
    if boss is not None and callable(getattr(boss, "graph_plan_map", None)):
        return boss
    from flliper.srt import formhp_vram_haus as _haus

    return _haus.GRAPH_ONLY


def book_boss(boss: Any) -> Any:
    """formhp-bigresume-1110: the object a rung's resume / room is booked at -- :func:`graph_boss`, unless it is a double that answers the plans but has no ``graph_resume_book``
    (then the process's Hauptverteiler through ``GRAPH_ONLY``): the booking is never skipped for want of a method."""
    b = graph_boss(boss)
    if callable(getattr(b, "graph_resume_book", None)):
        return b
    from flliper.srt import formhp_vram_haus as _haus

    return _haus.GRAPH_ONLY


# ---------------------------------------------------------------------------------------------------------------------------------
# the jobs
# ---------------------------------------------------------------------------------------------------------------------------------
class Job:
    __slots__ = ("kind", "pairs", "seats", "fence", "t_submit", "t_start", "t_done", "ok", "exc", "bytes", "ms", "cause", "stranded", "prev_cap", "big", "graph_map", "graph_release", "snap", "held", "named", "began", "room_made", "stepped", "done_ev", "late")

    def __init__(self, kind: str, pairs: Sequence[int], seats: int, fence: Any = None, cause: str = ""):
        self.kind, self.pairs, self.seats, self.fence, self.cause = kind, tuple(pairs), int(seats), fence, cause
        self.t_submit = time.perf_counter()
        self.t_start = self.t_done = 0.0
        self.ok = False
        self.exc: Optional[BaseException] = None
        self.bytes = 0
        self.ms = 0.0
        self.stranded = False   # an unmap job whose pairs a live state still holds (read on the map thread): nothing was unmapped
        self.prev_cap = 0
        self.big = 0   # bytes the big graph pool mapped (>0) / released (<0) in this job
        self.graph_map: tuple = ()       # bs32-1110 A3: the rungs the Hauptverteiler's plan says to map / pause in this job (decided on the scheduler thread at the event)
        self.graph_release: tuple = ()
        self.snap = None      # review K2: ``slot_used`` over the pairs' ids, enqueued at the end fence (the map thread decides on it)
        self.held: Dict[str, List[int]] = {}   # the STRANDED naming: which ids of the pairs a live state held at the fence (filled on the map thread, only when the job strands)
        self.named = 0        # blocks the K/V tables still kept at places of the ring this job was to take away (``SeatRing.named_above``): it is stranded, nothing was unmapped
        self.began = False    # review M7: the first unmap / map of a pair started (a failure after that never un-pends)
        self.room_made = False   # formhp-sitze2e-1111: THIS map's ask got a room grant from the arena (``make_graph_room`` lent the seat place as a hold); the flag lets the FAILED branch of ``_map_done`` give the place back even for a PURE seat map (no rungs in ``graph_map``)
        self.late = False        # reading it beside a RUN failed before anything was booked: the round tick reads it
        self.stepped = False     # qwen-sitzraum-1223: the room was made for more pairs than this job maps; what they do not take goes back when they are in
        self.done_ev = threading.Event()


def _cuda() -> Any:
    """``torch.cuda`` when a CUDA context exists in this process (the test seam), else None."""
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return torch.cuda
    except Exception:  # noqa: BLE001
        pass
    return None


_ON_MAP = threading.local()


def on_map_thread() -> bool:
    """True only while a seat job runs on the map thread (tests: the device reads of a shrink must happen here, never on the scheduler thread)."""
    return bool(getattr(_ON_MAP, "on", False))


def _booked_posts_ctx(job: "Job") -> Any:
    """formhp-seatmap-1113 (K1F 0952ba6f47_1113_144518: 54 x ``FORMHP-DRVROOM REFUSED`` of an 8-127 MiB seat post beside ``beyond`` 462 MiB, each ending in ``FORMHP-SEATS MAP FAILED ...
    tms_set_spans of req_to_token ... (rc=-12)`` with the pair already mapped and the request waiting). The posts of a seat MAP are part of the pair the Hauptverteiler granted and the ledger
    booked ahead of the pages (``SeatMapper.submit``); the pair's own pages (hot SSM, ring arenas) are mapped through the driver WITHOUT a line check, so the posts were the ONE consumer of the
    job judged on the map thread -- after the pair had taken its room, which left a mapped and unserved pair behind every refusal. Under ``booked_room`` the posts are judged on the card's hard floor
    alone (user reserve + near-OOM + OOM step), not on the open prefill chunk need beyond the room. HONESTLY: that ``_phys_fits`` had already counted that chunk need is NOT the case in the K1F
    sequence (the CHUNK-FIT need=462 decision followed the plan check; UNBELEGT that it priced the pair) -- the waiver lets the posts take bytes the open chunk need had claimed, by at most
    the posts' own size, never below the hard floor; every waiver that changed a verdict is counted and named (``d_seat_vram.BOOKED_WAIVE``, FEATURE-EFFECT ``seat-zone-order``
    booked_beyond_waived). Only a MAP job (an unmap only shrinks). ``FLLIPER_FORMHP_SEAT_POSTS_BOOKED=0`` = the old line."""
    if job.kind != "map":
        return contextlib.nullcontext()
    try:
        from flliper.srt.pdflip import d_seat_vram as _V

        return _V.booked_room()
    except Exception:  # noqa: BLE001 -- no saver module: the posts are judged as before
        return contextlib.nullcontext()


def _ledger_seat_verify(zone_born: bool, ring_arenas: bool, why: str) -> None:
    """formhp-ledgerlive-1110: the credit stands only for what is really virtual (no zone born: the pool is whole; ring arenas not prefix-mapped: no ring credit). Never raises."""
    try:
        from flliper.srt import formhp_vram_ledger as _vl

        _vl.seat_zones_verify(bool(zone_born), bool(ring_arenas), why)
    except Exception as exc:  # noqa: BLE001 -- an instrument of the booking
        logger.debug("%s ledger seat verify skipped: %s: %s", MARK, type(exc).__name__, exc)


def _ledger_capture(hot_pairs_unmapped: int) -> None:
    """formhp-ledgerlive-1110: the boot's graph capture maps the hot-zone pairs for its warm-ups -- a scope on the host ledger while they hold pages (0 = closed). Never raises."""
    try:
        from flliper.srt import formhp_vram_ledger as _vl

        (_vl.seat_capture_open if int(hot_pairs_unmapped) > 0 else _vl.seat_capture_close)(*(() if int(hot_pairs_unmapped) <= 0 else (int(hot_pairs_unmapped),)))
    except Exception as exc:  # noqa: BLE001 -- an instrument of the booking
        logger.debug("%s ledger capture scope skipped: %s: %s", MARK, type(exc).__name__, exc)


def _ledger_seat(ev: str, pairs: Sequence[int] = (), why: str = "", pair_mib: Optional[float] = None, ring_seat_mib: Optional[float] = None) -> None:
    """formhp-ledgerlive-1110 (V159): the host ledger books the seat-scaled posts (GDN hot-zone ids + K/V ring of the seat pairs) by the pairs that hold pages. ``map``: BEFORE the
    pages exist (a map job's submit, after the Hauptverteiler's grant), ``unmap``: after the pages are gone, ``sync``: the physical truth (engage), ``all``: the old
    all-mapped state (the fallback). The ledger of a rank that has no seat zones (a peer, the switch off, a plan without zones) ignores it. Never raises into the seats."""
    try:
        from flliper.srt import formhp_vram_ledger as _vl

        if ev == "map":
            _vl.seat_zones_mapped(pairs, why)
        elif ev == "unmap":
            _vl.seat_zones_unmapped(pairs, why)
        elif ev == "sync":
            _vl.seat_zones_sync(pairs, why, pair_mib, ring_seat_mib)
    except Exception as exc:  # noqa: BLE001 -- an instrument of the booking
        logger.debug("%s ledger seat booking (%s) skipped: %s: %s", MARK, ev, type(exc).__name__, exc)


class SeatMapper:
    """The map thread's side: runs jobs on the rank's ONE map executor, on its OWN non-blocking stream, every device section under
    the capture gate's shared side; ends every job with a stream event the thread waits for HERE (the map thread may wait), and posts
    the job to the mailbox. The scheduler thread never waits for it."""

    def __init__(self, ops: Ops, executor: Optional[Callable[[], Any]] = None, *, notify: Optional[Callable[[str], None]] = None,
                 gate: Any = None):
        self.ops = ops
        self._executor = executor
        self.mb = Mailbox()
        self._notify = notify
        self._gate = gate
        self._stream: Any = None
        self.map_tid: Optional[int] = None
        self.map_ms: List[float] = []
        self.unmap_ms: List[float] = []

    def executor(self) -> Any:
        fn = self._executor
        if fn is None:
            from flliper.srt.pdflip.d_seat_vram import _lend_executor

            fn = _lend_executor
        return fn()

    def submit(self, job: Job) -> None:
        if job.kind == "map" and job.pairs:
            _ledger_seat("map", job.pairs, f"map ahead of the pages: {job.cause or 'job'}")   # formhp-ledgerlive-1110: booked BEFORE the pages exist (every map path comes through here)
        exe = self.executor()
        exe.submit(self._run, job)

    def _gate_ctx(self, what: str) -> Any:
        g = self._gate
        if g is None:
            try:
                from flliper.srt.formhp_capture_gate import CAPTURE_GATE as g
            except Exception:  # noqa: BLE001
                return contextlib.nullcontext()
        return g.foreign(what)

    def _stream_ctx(self) -> Any:
        cu = _cuda()
        if cu is None:
            return contextlib.nullcontext()
        if self._stream is None:
            self._stream = cu.Stream()  # c10 initSingleStream: cudaStreamNonBlocking, never the legacy default stream
        return cu.stream(self._stream)

    def _run(self, job: Job) -> None:
        self.map_tid = threading.get_ident()
        job.t_start = time.perf_counter()
        _ON_MAP.on = True
        try:
            with self._stream_ctx():
                if job.kind == "unmap":
                    if job.fence is not None:
                        job.fence.synchronize()  # the END FENCE: the device finished every round that could read these ids
                    job.stranded = bool(self.ops.in_use(job.pairs, job.snap))  # the one device read, HERE, on the snapshot taken at the fence -> STRANDED, nothing is unmapped
                    if job.stranded:  # the rare case only (never a normal unmap): name the holders on the map thread, off the snapshot's bytes
                        job.held = self.ops.held_ids(job.pairs, job.snap)
                    else:
                        job.named = int(self.ops.ring_named(job.seats))
                        job.stranded = job.named > 0
                for p in (() if job.stranded else job.pairs):
                    job.began = True
                    with self._gate_ctx(f"seats-{job.kind}"):
                        if job.kind == "map":
                            job.bytes += int(self.ops.map_pair(p))
                        else:
                            job.bytes += int(self.ops.unmap_pair(p))
                if not job.stranded:
                    with self._gate_ctx("seats-big"):
                        job.big = int(self.ops.apply_big(job))
                    with self._gate_ctx("seats-posts"):
                        with _booked_posts_ctx(job):   # formhp-seatmap-1113: the posts of a seat MAP are booked mappings (hard floor only); the ring below is NOT
                            job.bytes += abs(int(self.ops.apply_posts(job.seats)))
                        job.bytes += abs(int(self.ops.apply_ring(job.seats, job.kind == "map")))
                self._record_end(False)   # formhp-sitze2ab-1111 endsync: a failed end-event sync on the SUCCESS path is the job's failure
            job.ok = True
        except BaseException as exc:  # noqa: BLE001 -- the scheduler names it at the read
            job.exc, job.ok = exc, False
            # formhp-zerofence-1111: pairs mapped EARLIER in this job keep their zero kernels queued on the map stream; the failure is reported (and a
            # later unmap job runs) only after they ran -- the success path does the same at its end
            self._record_end()
        finally:
            _ON_MAP.on = False
        job.t_done = time.perf_counter()
        job.ms = (job.t_done - job.t_start) * 1e3
        (self.map_ms if job.kind == "map" else self.unmap_ms).append(job.ms)
        self.mb.put(job)
        job.done_ev.set()
        if self._notify is not None:
            try:
                self._notify("seats")
            except Exception:  # noqa: BLE001 -- the next iteration reads the mailbox anyway
                pass
        if job.kind == "map":
            _ring_seats_bell()

    def _record_end(self, quiet: bool = True) -> None:
        """End the job's stream: an event on it, waited HERE (the map thread may wait, the scheduler never does).
        formhp-sitze2ab-1111 endsync: the SUCCESS path calls this QUIET=FALSE -- when the end event's synchronize fails, the job's kernels are NOT known to have run,
        so the job must count as failed (the seats would go live on half-written pages). The error path (plain call) keeps swallowing: the job's ORIGINAL exception is
        the named one and this second one must not cover it."""
        cu = _cuda()
        if cu is None or self._stream is None:
            return
        try:
            ev = cu.Event()
            ev.record(self._stream)
            ev.synchronize()
        except Exception:  # noqa: BLE001
            if quiet:   # the error path: keep the job's own exception on the record
                return
            raise       # the success path: the scheduler reads the failure (job.exc / job.ok False in ``_run``)


# ---------------------------------------------------------------------------------------------------------------------------------
# the runtime (scheduler thread state)
# ---------------------------------------------------------------------------------------------------------------------------------
def _p(xs: Sequence[float], q: float) -> float:
    v = sorted(float(x) for x in xs)
    return v[min(len(v) - 1, int(math.ceil(q * len(v))) - 1)] if v else 0.0


def _flips_confirmed() -> int:
    """formhp-seatflipwait-1129 (335): the buffer-swap flips the cascade has confirmed so far (``skips['nohalt_confirmed']`` of the installed driver; 0 without
    one). A seat ask the Hauptverteiler made wait for a published flip (formhp_vram_haus.seat_book, "Puffertausch-Umschaltung veroeffentlicht") is re-opened by
    the tick when this figure moves -- the flip's round head, a round or two later -- instead of at the next 256 cascade ticks. One dict read; never an import."""
    try:
        import sys as _sys

        sc = _sys.modules.get("flliper.srt.layers.moe.formhp_swap_cascade")
        drv = getattr(sc, "_INSTALLED", None) if sc is not None else None
        return int((getattr(drv, "skips", None) or {}).get("nohalt_confirmed", 0) or 0)
    except Exception:  # noqa: BLE001 -- unreadable: this term never moves (the other events re-open the ask)
        return 0


class SeatRuntime:
    """The host's seat book. EVERY method runs on the scheduler thread (the map thread only posts to ``mapper.mb``)."""

    #: pd-v100 1223 (``rest_wanted``): the seats the last ask named, and when a map served only a part of them
    _wish_n: int = 0
    _rest_t: float = 0.0

    def __init__(self, zp: ZonePlan, alloc: Any, mapper: SeatMapper, *, per_pair_mib: Mapping[int, float], boss: Any = None,
                 base: int = DEFAULT_BASE, req_pool: Any = None, clock: Callable[[], float] = time.monotonic,
                 fence: Optional[Callable[[], Any]] = None, tpb: int = 8, buckets: Optional[Sequence[int]] = None):
        self.zp, self.alloc, self.mapper, self.boss = zp, alloc, mapper, boss
        self.req_pool = req_pool
        self.ring: Optional[SeatRing] = None
        self.base = int(base)
        self.clock = clock
        self._fence = fence
        self.tpb = int(tpb)
        self.per_pair_mib = dict(per_pair_mib)           # card -> MiB one zone pair holds (hot + posts; host RAM named apart)
        self.mapped_pairs = zp.pairs                      # PHYSICAL: pairs with pages (the boot maps the cap as before; ``engage`` lowers it)
        self._cap_pairs = zp.pairs                        # ADMISSION: the pairs the seat cap carries (lowered first on a shrink, restored if it strands)
        self.inflight: Optional[Job] = None
        #: formhp-mambaneg-1110: a seat ask (``want`` / ``_hold_try``) is in progress on the scheduler thread. ``inflight`` is set only AFTER the Hauptverteiler's book, and the book
        #: measures (``default_surplus_probe`` -> ``prefill_startable_now`` -> ``prefill_can_start`` -> ``get_num_allocatable_reqs`` -> ``admission_cap`` -> ``want``): a nested ask
        #: is the same event, never a second one (7xc5: 331 nested books and MAP jobs of the same pairs, ``mapped_pairs`` 3 -> 993, then ``mamba_available=-7844`` and death)
        self._asking = False
        self.engaged = False
        self.live = 0
        self._end_flag = False
        self._blocked_n = 0                               # a seat ask the Hauptverteiler refused: waits for an EVENT
        self._block_t = 0.0                    # qwen-sitzraum-1223: when the blocked ask was refused (``waiter_due``)
        self._wait_t0, self._wait_asks, self._wait_said = 0.0, 0, 0.0      # qwen-1224: since when a seat is refused, how often it asked, when that was said last
        self._blocked_mib: Dict[int, float] = {}
        self._block_moving = False                        # pd-v100 1223 (``_note_block``)
        self._block_sig: Any = None                       # formhp-sitze2b-1111: the arena/lane signature AT the blockage -- the reference the tick's changed-check compares against (valid only while THIS ask blocks; ``_note_block`` notes it anew)
        self.host_mib_per_pair = 0.0
        self._v100_said = False
        self._ring_pending: Optional[int] = None
        self.per_seat_parts: Dict[str, float] = {}
        self._event_since_block = True
        self.stats: Dict[str, float] = {"books": 0, "returns": 0, "waits": 0, "stranded": 0, "map_failed": 0, "booked_mib": 0.0,
                                        "freed_mib": 0.0, "churn_ms": 0.0, "stranded_mib": 0.0, "exploring": 0,
                                        "stranded_ids": {"hot": [], "track": []}}   # the last seen holder view of a STRANDED unmap (the map thread fills it; a dict among the floats)
        # seats nobody needs still stand (:meth:`_ask_again`): rounds until they are asked for once more, and how many the next refusal makes it
        self._left, self._left_wait, self._left_gap = False, 0, 1
        self._spread: Any = None                          # the memory of a seat that went inside a RUN, until the round tick (:meth:`_spread_late`)
        self._loose = False                               # a map failed: what it had laid until then stands (:meth:`_loose_pairs`), the next try goes on from there -- or it goes back, when nobody waits any more
        self._live_sum = 0.0
        self._live_n = 0
        self.freed_low_bs_mib = 0.0
        self._last_ask_t = 0.0
        # formhp-seathold-1110: the seats HELD for the boot's warm phases (``HostKvElastic.set_seat_hold``): the MiB held, the pairs the hold mapped above the engage's pairs,
        # the per-pair / big-pool MiB it was sized by (the release is sized by what stays mapped)
        self._hold_mib = 0.0
        self._hold_base_pairs = 0
        self._hold_pair_mib = 0.0
        self._hold_bp_mib = 0.0
        self._hold_graph_mib = 0.0   # formhp-bigresume-1110: the seat place the arena gave for a map with graph rungs (``make_graph_room``: the map's pairs AND rungs); part of ``_hold_mib``
        self._room_base_pairs = 0    # the mapped pairs when that place was first made (the pairs above it are part of the place)
        self._hold_t0 = 0.0
        # formhp-seathold-1110 V1b: an arena refusal that names the lane / a map-up / a busy cascade is an OPEN question (``_hold_ask``), asked again when an event moved
        # (``_hold_sig``: the lane's committed room jobs, the finished map-ups, the map-up in flight) -- never a clock; ``_hold_go`` = the signature changed since
        self._hold_ask = False
        self._hold_sig: Any = None
        self._hold_go = False
        self._hold_asks = 0
        self._hold_opens = 0
        self._hold_chunk_beyond: Optional[float] = None   # formhp-bs32-hf7d5-1112 A1: the open chunk's share (MiB) the hold question was left open for; None = not open for the chunk
        self._hold_partial_n = 0   # formhp-holdpartial-1111: holds that took fewer pairs than the cap's
        self._job_done_n = 0   # formhp-seathold-1110 V2: seat jobs read so far -- the end of the job a hold question waits behind is an event
        # formhp-seatcompact-1110: the seat compaction (formhp_seat_compact). ``sched`` is set by ``build_host``; ``_compact_hint`` = the map thread found a
        # pair stranded by an id (a slot / ping-pong id / tree anchor a host-side test cannot see): the next tick tries the compaction; ``_compact_cycle`` =
        # a compaction moved something and its shrink is still to be judged (freed / stranded after)
        self.sched: Any = None
        self._compact_hint = False
        self._compact_cycle = False
        self._compact_tried = False      # a compaction was ordered since the last request end (a STRANDED then asks for no second attempt)
        self.compact_on = True
        self.stats.update({"compact_attempts": 0, "compact_moves": 0, "compact_refused": 0, "compact_ms": 0.0, "compact_freed_mib": 0.0,
                           "stranded_after_compact": 0, "compact_cycles_freed": 0})

    # -- views ---------------------------------------------------------------------------------------------------------------
    @property
    def granted(self) -> int:
        return min(self.zp.cap_seats, self.zp.seats_for_pairs(self._cap_pairs))

    def line_armed(self) -> str:
        z = self.zp
        mib = ",".join(f"{c}:{m:.1f}" for c, m in sorted(self.per_pair_mib.items()))
        parts = ",".join(f"{k}:{v:.1f}" for k, v in sorted(self.per_seat_parts.items())) or "-"
        return (f"{MARK} ARMED cap={z.cap_seats} base={self.base} pair={z.step}seats ids_hot={z.a_floor + 1}..{z.a_cap} "
                f"track_ids={z.track_ids} per_seat_mib={{{parts}}} per_pair_mib={{{mib}}} (hot SSM + posts + ring, VRAM per card; the track zone is pinned host RAM) "
                f"-- seats are booked at admission from the Hauptverteiler, given back after the end fence; seat_compact={'ON' if self.compact_on else 'OFF'} (a request above the target moves down at the request end, FORMHP-SEATCOMPACT)")

    # -- events (scheduler thread) ---------------------------------------------------------------------------------------------
    def event(self, why: str) -> None:
        """Something that can change a refused seat ask's answer happened (a seat returned, bytes redistributed, a request ended)."""
        self._event_since_block = True

    def waiter_due(self) -> bool:
        """qwen-sitzraum-1223 (device 23.12.: two requests waited 19 s for a seat pair whose bytes were free after 0.2 s -- the ask waited for an event, none came inside the C++
        decode run): a refused seat ask is asked again when an event re-opened it, and at the latest ``FLLIPER_FORMHP_SEAT_REASK_S`` (1 s) after the refusal, as long as somebody waits. O(1)."""
        j = self.inflight
        if j is not None:                       # (a seat that was to go stays, somebody still sat there: it is open again when the round tick has read that)
            return self.engaged and self._wish_n > self.granted and j.kind == "unmap" and j.done_ev.is_set()
        if not self._blocked_n or not self.engaged:
            return False
        if self._event_since_block:
            return True
        s = reask_s()
        return s > 0.0 and time.monotonic() - self._block_t >= s

    def read_in_run(self) -> bool:
        """At every turn of the loop beside a C++ RUN: a seat that has gone is read there, not at the round tick, which comes behind the RUN. Until it is read nobody can have the seat again, and whoever came next waited for the RUN's
        end, up to 256 rounds. Only the books: what becomes of the memory (``redistribute``, the arena's hold) moves rows and waits for the tick (:meth:`_spread_late`), and so does a give-back that did not go through. -> was one
        read? A few attribute reads while there is none.

        It is read once, whatever fails: either its ids are still on their way out of the free list, then nothing of it is booked and the tick reads it as if nobody had looked; or they are out, then it is done (what a book says to
        that is named: :meth:`_unmap_done`)."""
        j, mb = self.inflight, self.mapper.mb
        if j is None or j.kind != "unmap" or not j.done_ev.is_set() or not j.ok or j.stranded or j.late:
            return False
        mb.take()
        try:
            self._done(j, defer_ring=True)
        except Exception as exc:  # noqa: BLE001 -- named; the RUN goes on
            j.late = bool(self.alloc.zone_pend_ranges())
            if j.late:
                self.inflight = j
                mb._q.appendleft(j)
            logger.warning("%s UNMAP pair=%s could not be read beside the RUN (%s: %s): %s", MARK, list(j.pairs), type(exc).__name__, exc, "the round tick reads it" if j.late else "the seat has gone and is booked")
        return not j.late

    def _spread_late(self) -> None:
        """Behind a RUN: the memory of a seat that went inside it goes to whoever is next, unless a newcomer has the seat again or is about to."""
        if self.inflight is not None:
            return
        (mib, pairs, cause), self._spread = self._spread, None
        if self._cap_pairs <= pairs and self.boss is not None:
            self.boss.redistribute(sorted(mib), "sitz-rueckgabe", returned_mib=mib)
        self._hold_release_step(cause)

    def rest_wanted(self) -> bool:
        """pd-v100 1223 (start 12b, 23.12.: eight sessions at once, 8 seats wanted, the ladder mapped 2 of 3 pairs; the "seat-served" event handed 766 MiB to the experts in the same moment, the last
        pair found the card short and waited a second for a round boundary): a map served a part of the wish and the rest is asked for next -- until then nobody else takes the free bytes. Bounded by
        ``REST_S``: a wish whose requests went away holds nothing. O(1)."""
        return self._rest_t > 0.0 and self._wish_n > self.granted and time.monotonic() - self._rest_t < REST_S

    def _note_block(self, n: int, mib: Mapping[int, float], moving: bool = False, in_pass: bool = False) -> None:
        """Block a refused/failed seat ask AND note the arena/lane signature of this very moment (``_hold_sig_now``, O(1)): the tick re-opens the ask when the signature
        moved since THIS blockage (formhp-sitze2b-1111: image 7 boot 9c1d0d6f29, a DRVROOM refusal rc=-12 waited 35 s for a foreign event although the card had long
        changed). The reference belongs to this ask: every new blockage notes a fresh one; an event (``_event_since_block``) or the clear (``_blocked_n = 0``) ends its
        validity -- the tick's check sits behind those flags, so ``event()`` needs no signature rewrite of its own. No clock: a compare at the event's reading, never a timeout."""
        now = time.monotonic()
        if in_pass or not self._blocked_n or now - self._block_t > 10.0:                       # qwen-1224: a new wait (a refused ask is asked again after a second at the latest; behind a pass it begins)
            self._wait_t0, self._wait_asks, self._wait_said = now, 0, 0.0
        self._wait_asks += 1
        self._blocked_n, self._blocked_mib, self._event_since_block, self._block_t = int(n), dict(mib), False, now
        if now - self._wait_t0 >= WAIT_NAMED_S and now - self._wait_said >= WAIT_NAMED_S:
            self._wait_said = now
            logger.warning("%s SEAT-WAIT %.1f s: %d seats wanted, %d granted, asked %d times -- a request waits beside a server that has seats left; the lines above it say what was missing", MARK,
                           now - self._wait_t0, int(n), int(self.granted), self._wait_asks)
        self._block_sig = self._hold_sig_now()
        self._block_moving = bool(moving)      # pd-v100 1223: experts are moving out of its rows: every one of them moves the signature, the ask comes when they are through (``note_rows_cleared``)

    def note_request_end(self) -> None:
        self._end_flag = True
        self.event("request_end")

    def engage(self, live: int = 0) -> Optional[Job]:
        """After the peer detach, once the pools exist and the graphs are captured: release the zone down to the seats in use. The
        boot mapped the cap; from here on the seats follow the demand."""
        if self.engaged:
            return None
        self.engaged = True
        self.live = int(live)
        # formhp-ledgerlive-1110: the ledger learns the physical state here -- the pairs that hold pages now, and what the runtime says one pair holds (caps the credit per pair)
        _ledger_seat("sync", range(int(self.mapped_pairs)), f"engage: {int(self.mapped_pairs)} of {self.zp.pairs} pairs hold pages, live {self.live}",
                     pair_mib=self.per_pair_mib.get(0), ring_seat_mib=self.per_seat_parts.get("ring"))
        line = self.line_armed()
        logger.info("%s", line)
        # the zones are born UNMAPPED and the allocator withholds their ids from the first draw (statecache.declare_zones): what the boot still holds is the span-mapped
        # posts (spec ring, req_to_token rows) and the ring arenas -- they go back now, to the seats in use (a job without zone pairs when the zone is already absent)
        has_posts = (getattr(self.mapper.ops, "posts", None) is not None or getattr(self.mapper.ops, "ring", None) is not None
                     or big_pool() is not None)  # the big graph pool is born mapped at the boot's capture and goes back with the first job
        v = self._release_verdict("engage")      # formhp-seatcompact-1110: the Hauptverteiler instructs; no instruction = the pairs stay as they are
        target = v.target_pairs if v is not None else self._cap_pairs
        job = self._shrink_to(target, "engage", force=has_posts and v is not None)
        if warm_pending():
            self._warm_hold(job)   # formhp-seathold-1110: the warm phases bs 6-8 need the seats 3-8 the plan booked
        _posts_zones_lines(self, force=True)   # formhp-sitze2-1111 row-guard: the posts/zone block once at the engage, after the engage job is read or posted
        return job

    # -- formhp-seathold-1110: seats held for the boot's warm phases ------------------------------------------------------------------
    def _warm_hold_fail(self, why: str) -> None:
        """The hold did not come (or went wrong): nothing is held, the engage stands as before (the seats follow the demand), named."""
        _WARM["pending"] = False
        self._hold_ask = False
        self._hold_chunk_beyond = None
        logger.warning("%s HOLD warmup NOT held (%s) -- the seats follow the demand as before (formhp-seathold-1110)", MARK, why)

    def _seat_ex(self) -> Any:
        ex = getattr(self, "hold_ex", None)
        if ex is not None:
            return ex
        try:
            from flliper.srt import formhp_kv_elastic as _fke

            return _fke.installed()
        except Exception:  # noqa: BLE001
            return None

    def _driver_free_mib(self) -> Optional[float]:
        """The driver's free VRAM now (MiB; nothing runs at the engage, a direct read) -- None = unreadable. Test seam: ``self.driver_free`` (a callable -> MiB)."""
        fn = getattr(self, "driver_free", None)
        if fn is not None:
            v = fn()
            return None if v is None else float(v)   # formhp-holdpartial-1111: the seam may answer "unreadable" (None) like the real read below
        try:
            import torch

            return float(torch.cuda.mem_get_info()[0]) / _MIB
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _hard_floor_mib() -> float:
        try:
            from flliper.srt import formhp_vram_haus as _vh

            a = _vh._CARDS.get(0)
            return float(a.snapshot.hard_floor_mib) if a is not None else float(_vh.NEAR_OOM_MIB)
        except Exception:  # noqa: BLE001
            return 400.0

    def _warm_hold(self, engage_job: Optional[Job]) -> None:
        """The boot's engage during the warm phases: the seat pairs up to the cap are mapped and HELD (no per-request shrink, ``tick``), because the warm phases bs 6-8 need
        the seats 3-8 -- and the arena stood 15 slots/layer above its plan on exactly their place (7xc3c: ``FORMHP-SLOTS plan=106 now=121 gap=-15``), so bs 7/8 were
        physically impossible. (1) the engage's own release job is read (nothing decodes at the boot's engage), then ``_hold_try``. The hold ends at an event: the first
        foreign rid at the request intake (``note_request_in``)."""
        if engage_job is not None:
            self.flush_barrier()
        self._hold_try(first=True)

    def _hold_sig_now(self) -> Any:
        """The events an open hold question waits for. The lane holds its target for 5 s only (``urgent_until``), after a refusal ``seat_hold`` is reset and ``ahead_tick`` lets the
        target go, and the stall nets run only at a retry -- so a lane COMMIT alone can fail to come (review V2). The signature therefore moves with: the lane's committed room jobs
        (``formhp_v100_room.STATS['out_jobs']``), the finished map-ups, a map-up in flight (``_mapup`` read directly: ``mapup_busy()`` counts a refusal at every call), the
        cascade's own ticks in steps of ``LANE_JOB_TICKS`` (``drv.ticks // 256``: the stall nets' clock is its ticks; a RAW tick counts at every round boundary and every idle step, a poll in an
        event's clothes -- review V3: one ask per 256 ticks lets the nets run once), the lane target's tip (``_ahead['lane_wait']`` standing or gone), its room-verdict generation, its record / ack signature, and the seat jobs read here
        (the end of the job a question waits behind). No clock. Test seam: ``self.hold_sig`` (a callable)."""
        fn = getattr(self, "hold_sig", None)
        if fn is not None:
            return fn()
        try:
            from flliper.srt import formhp_kv_elastic as _fke
            from flliper.srt import formhp_v100_room as _vr

            ex = self._seat_ex()
            busy = (ex.__dict__.get("_mapup") is not None) if ex is not None and hasattr(ex, "__dict__") else False
            drv = getattr(ex, "v100_room", None) if ex is not None else None
            return (int(_vr.STATS["out_jobs"]), int(_fke.MAPUP_STATS["done"]), busy,
                    int(getattr(drv, "ticks", 0) or 0) // max(1, int(_fke.LANE_JOB_TICKS)), int(getattr(drv, "_room_verdict_gen", 0) or 0),
                    bool((getattr(ex, "_ahead", None) or {}).get("lane_wait")),
                    _fke._lane_event_sig(drv) if drv is not None else (0, 0, -1), int(self._job_done_n),
                    _flips_confirmed(),                      # formhp-seatflipwait-1129 (335): a stamped buffer-swap flip was confirmed (a seat waits for it)
                    (int(getattr(drv, "ticks", 0) or 0) if getattr(self.boss, "_seat_give_wait", False) else 0),   # (336) a seat waits for a refused give that ends by itself: asked again at every cascade tick (only then)
                    int(getattr(ex, "transient", 0) or 0))   # formhp-bootfix-1110: a chunk room lent / handed back (the hold waits for the room's hand-back) -- LAST (its mutant test strips the last term)
        except Exception:  # noqa: BLE001 -- unreadable: the signature never changes (the question ends with the hold)
            return None

    def _hold_event_due(self) -> bool:
        """An open hold question: did an event move since it was asked (O(1); only while the question stands, i.e. the boot's warm phases)?"""
        if not self._hold_ask:
            return False
        if not _WARM["pending"]:
            self._hold_ask = False   # the warm phases ended: the question is gone (named by ``note_request_in``)
            return False
        if self._hold_chunk_beyond is not None:   # formhp-bs32-hf7d5-1112 A1: left open for the open chunk's share -- only its fall is the event
            if float(self._phys_beyond_mib()) < float(self._hold_chunk_beyond) - 1e-6:
                self._hold_chunk_beyond = None
                self._hold_go = True
                return True
            return False
        if self._hold_go:
            return True
        sig = self._hold_sig_now()
        if sig is not None and sig != self._hold_sig:
            self._hold_go = True
        return self._hold_go

    def _hold_retry(self) -> None:
        self._hold_ask = False
        self._hold_asks += 1
        if self._hold_asks == 1 or self._hold_asks % 64 == 0:   # review V3: the 1st and every 64th (the count in the line), never one line per event
            logger.info("%s HOLD warmup asked again (ask %d): an event moved (lane commit / map-up / 256 cascade ticks / lane target tip) -- formhp-seathold-1110", MARK,
                        self._hold_asks)
        self._hold_try(first=False)

    @staticmethod
    def _hold_retryable(exc: BaseException) -> bool:
        """An arena refusal that names the lane / a map-up / a busy cascade is a wait for an event; "no host slot count" / "every host slot" (the place cannot be paid by any
        level) and every other failure are final (physics) and named."""
        try:
            from flliper.srt import formhp_kv_elastic as _fke

            if not isinstance(exc, _fke.ElasticRefused):
                return False
        except Exception:  # noqa: BLE001
            return False
        t = str(exc)
        return not any(h in t for h in ("no host slot count", "every host slot"))

    def _hold_try(self, first: bool) -> None:
        """formhp-mambaneg-1110: the hold's own book measures like the admission's, so it holds the same ask flag (see ``_asking``)."""
        if self._asking:
            return
        self._asking = True
        try:
            self._hold_try_body(first)
        finally:
            self._asking = False

    def _hold_try_body(self, first: bool) -> None:
        """(2) ``HostKvElastic.set_seat_hold`` -- the arena gives the pairs' place (its own post, NOT a room; the victims go to free partner places first, like a room lend), (3) the
        DRIVER's free is read after it: the pairs' MiB must leave the hard floor (400 + the OOM step) free, else nothing is mapped and the hold is given back, named, (4) the
        Hauptverteiler books the seats (rule ``warm-hold``), (5) ONE map job for every missing pair; read at once. A refusal that waits for an event (lane, map-up, busy
        cascade) leaves the question OPEN (``_hold_ask``): the round tick asks again at the event, until the hold ends (the first foreign rid) -- named either way."""
        self._hold_chunk_beyond = None   # a fresh question: the chunk-only memory is set again below if it fails on the chunk again (formhp-bs32-hf7d5-1112 A1)
        if self.inflight is not None:
            self._hold_ask, self._hold_sig = True, self._hold_sig_now()   # a seat job is in flight: asked again at its end's event
            return
        zp = self.zp
        n = int(zp.cap_seats)
        m_full = zp.pairs_for(n)
        grow = list(range(self._cap_pairs, m_full))
        from flliper.srt import formhp_statecache as _sc

        _z = _sc.zone_state()
        need_full = [p for p in grow if _z is None or not all(zn["mapped"][p] for zn in _z["zones"].values() if not zn.get("elastic"))]
        if not need_full:
            # formhp-holdmapped-1121 (the boot defect of 20./21.11., 6 boots in a row at the end): the warm phases' own requests had mapped every pair through the
            # ordinary book while the first hold question still waited for the lane ("HOLD warmup OPEN ... KV-AHEAD: 816 room victim(s) are moving"). The retry then
            # said "NOT held (every pair is mapped already: nothing to hold)" -- and ``_warm_hold_fail`` cleared ``_WARM["pending"]``, the one flag that keeps the
            # per-request shrink away while the warm phases run. So the pairs were UNMAPPED at the next request end ("UNMAP pair=[0, 1] ... seats_granted=2
            # (request_end)") and the next bs8 phase had to win 8 seats back against the refilled experts: "seats not granted after 182 s", BOOT FAIL
            # phase=growbs-*-bs8 by=timeout, twice a MAP FAILED / CUDA OOM, once the start script's fall-back to LA14d. A boot whose retry found one pair still
            # unmapped held it (P2B108: "HOLD warmup held=702 MiB pairs=[2] seats=8 ... asks=117") and ran clean -- hence "sometimes".
            # Nothing is missing, so nothing is placed -- but the warm phases still OWN what is mapped: ``pending`` stays, no shrink until the first foreign rid
            # (``note_request_in`` ends it; with no place of the arena held there is nothing to give back, the seats then follow the demand at the next request end).
            self._hold_ask = False
            self._hold_chunk_beyond = None
            self.stats["hold_mapped"] = self.stats.get("hold_mapped", 0) + 1
            logger.info("%s HOLD warmup: every pair is mapped already (%d seats) -- nothing to place, the mapped pairs STAY for the warm phases (no per-request shrink "
                        "until the first foreign rid; formhp-holdmapped-1121)", MARK, int(self.granted))
            return
        ex = self._seat_ex()
        if ex is None or not hasattr(ex, "set_seat_hold"):
            self._warm_hold_fail("no KVELASTIC executor with set_seat_hold")
            return
        base_pairs = self._cap_pairs
        floor = self._phys_line_mib()   # formhp-sitze2k-1111 K1: the SAME line as the plan check ``_phys_fits`` (floor + the open chunk need beyond the room; at the boot's hold no chunk is open so ``_phys_beyond_mib`` reads 0 there and the line is the floor alone -- one shared line, no second rule)
        # formhp-holdpartial-1111 (re-review B1/B3): the candidates are the cap's pair count, then fewer pairs one at a time (FLLIPER_FORMHP_SEATS_HOLD_PARTIAL=0: the cap's only).
        # EVERY candidate asks the arena for ITS OWN place first -- the arena can refuse the full place for good ("no host slot count frees ...": physics of the host copies), a
        # smaller place may be payable -- and the driver's free is read after the arena moved. Going from a bigger hold to a smaller one makes the arena take rows back
        # (``set_seat_hold`` shrink: the free falls by the difference), so the free is the lower of the fresh read and the earlier read less that difference.
        cands = [m_full] + (list(range(m_full - 1, int(base_pairs), -1)) if hold_partial_on() else [])
        hard_floor_only = self._phys_floor_mib()   # the line WITHOUT the open chunk's share (formhp-bs32-hf7d5-1112 K1 review)
        chunk_only = False
        chosen = None
        first_exc: Optional[BaseException] = None
        first_msg = ""
        prev_hold_mib: Optional[float] = None
        prev_free: Optional[float] = None
        arena_holds = False   # formhp-holdpartial-1111 Auflage: True once a candidate's set_seat_hold landed -- every exit that chooses nothing must give the arena's place back
        for mc in cands:
            need_c = [p for p in need_full if p < mc]
            if not need_c:
                continue
            mib_c = {c: v * len(need_c) for c, v in self.per_pair_mib.items()}
            # formhp-bigresume-1110 (7xc5c4 f7189ca0b2: ``big_pool()`` is the SET of rung executors): the rungs the hold's seat count needs are the Hauptverteiler's plan
            # (``graph_plan_map``), and the hold's map job carries exactly those rungs. A candidate that is only TRIED reads the pure plan (``GRAPHS.plan_map``: no Hauptverteiler line);
            # the chosen one is planned once through the boss below, as the admission does.
            g_c: tuple = ()
            bp_c = 0.0
            if big_pool() is not None:
                g_c, bp_c = _account().plan_map(zp.seats_for_pairs(mc))
                g_c, bp_c = tuple(g_c), float(bp_c)
                if bp_c > 0:
                    mib_c[0] = mib_c.get(0, 0.0) + bp_c
            hold_c = float(mib_c.get(0, 0.0))
            try:
                ex.set_seat_hold(int(hold_c * _MIB))
            except Exception as exc:  # noqa: BLE001 -- ElasticRefused / a map failure: the arena is as it was (set_seat_hold restores its field)
                if self._hold_retryable(exc):
                    if arena_holds:   # formhp-holdpartial-1111 Auflage: an earlier, too big candidate left its hold in the arena: back to nothing before the question stays open
                        try:
                            ex.set_seat_hold(0)
                        except Exception:  # noqa: BLE001
                            pass
                    self._hold_ask, self._hold_sig, self._hold_go = True, self._hold_sig_now(), False
                    self._hold_opens += 1
                    if self._hold_opens == 1 or self._hold_opens % 64 == 0:   # review V3: the 1st and every 64th
                        logger.info("%s HOLD warmup OPEN (open %d, ask %d): the arena waits for an event -- %s: %s -- asked again at the next lane commit / finished map-up / "
                                    "256 cascade ticks (formhp-seathold-1110)", MARK, self._hold_opens, self._hold_asks + 1, type(exc).__name__, str(exc)[:200])
                    return
                if first_exc is None:
                    first_exc = exc
                continue   # a final refusal of THIS place: a smaller one may be payable
            arena_holds = True   # formhp-holdpartial-1111 Auflage: this candidate's place stands in the arena (a smaller one replaces it; the give-backs below clear it)
            free = self._driver_free_mib()
            total_c = float(sum(mib_c.values()))
            if free is not None and prev_hold_mib is not None and prev_free is not None:
                free = min(free, prev_free - (prev_hold_mib - hold_c))   # the shrink gave rows back to the arena: that much VRAM is its again (a map-up may still be on its way)
            if first_msg == "":
                first_msg = (f"driver free after the arena gave the place: {'unreadable' if free is None else f'{free:.0f} MiB'} - {total_c:.0f} MiB of seats < "
                             f"hard floor {floor:.0f} MiB (physical limit; not mapped)")
            if free is not None and free - total_c >= floor:
                chosen = (mc, need_c, mib_c, g_c, bp_c, hold_c, free, total_c)
                break
            if free is None:
                break
            if floor > hard_floor_only and free - total_c >= hard_floor_only:
                # formhp-bs32-hf7d5-1112 (review K1): this candidate fails ONLY on the open prefill chunk's share of the line (``_phys_beyond_mib``): without the chunk it passes the hard
                # floor. A chunk ends (an event: ``transient`` is in ``_hold_sig_now``) -- a passing state, never a final refusal: the question stays OPEN below instead of _warm_hold_fail
                # (which would turn a transient state into the permanent loss of the hold, the hf6b situation)
                chunk_only = True
                break
            if free - hold_c < floor:   # formhp-holdpartial-1111 Auflage: 'free - hold_c' is the driver free BEFORE the arena gave its place (the grow freed hold_c into it); lying under
                # the floor there, no smaller candidate passes the same physics ('free before the hold >= floor') either -- stop here, the give-back below returns the place
                break
            prev_hold_mib, prev_free = hold_c, free
        if chosen is None:
            if arena_holds:   # formhp-holdpartial-1111 Auflage: only a candidate whose set_seat_hold actually landed left a place in the arena; with none, nothing is held to give back
                try:
                    ex.set_seat_hold(0)
                except Exception:  # noqa: BLE001 -- the hold stays booked in the arena; named below
                    logger.error("%s HOLD warmup: giving the arena's hold back failed after a refused map", MARK)
            if chunk_only:   # formhp-bs32-hf7d5-1112 K1 review: only the open chunk's share is missing -- asked again at the chunk's end (an event), the place is back in the arena meanwhile
                self._hold_ask, self._hold_sig, self._hold_go = True, self._hold_sig_now(), False
                self._hold_chunk_beyond = float(self._phys_beyond_mib())   # A1: asked again only when this share FALLS (the arena's own give-back / map-up moves _hold_sig_now and must not re-ask: a self-driven loop of expert moves over PCIe beside the prefill)
                self._hold_opens += 1
                if self._hold_opens == 1 or self._hold_opens % 64 == 0:
                    logger.info("%s HOLD warmup OPEN (open %d, ask %d): only the open prefill chunk's share of the line is missing (%s) -- asked again at the next event (formhp-bs32-hf7d5-1112)",
                                MARK, self._hold_opens, self._hold_asks + 1, first_msg)
                return
            if first_exc is not None and not first_msg:
                self._warm_hold_fail(f"the arena could not give the place (final): {type(first_exc).__name__}: {str(first_exc)[:160]}")
            else:
                self._warm_hold_fail(first_msg or "the arena could not give the place")
            return
        m, need, mib, g_sizes, bp_mib, hold_mib, free, total_mib = chosen
        if m != m_full:
            logger.warning("%s HOLD warmup PARTIAL: %d of %d pair(s) [%d seats of %d] held -- the cap's place was %s; driver free %.0f MiB after the arena's place, %.0f MiB held (rung "
                           "pools %.0f MiB), %.0f MiB hard floor; the warm phases above %d seats are skipped by CATCHUP (formhp-holdpartial-1111)", MARK, len(need), len(need_full),
                           zp.seats_for_pairs(m), n, "refused by the arena" if first_exc is not None else "not payable by the card", free, total_mib, bp_mib, floor,
                           zp.seats_for_pairs(m))
            n = int(zp.seats_for_pairs(m))
            grow = [p for p in grow if p < m]
            self._hold_partial_n += 1
        if big_pool() is not None:
            graph_boss(self.boss).graph_plan_map(zp.seats_for_pairs(m), "warm hold")   # the Hauptverteiler's own plan line for the chosen seat count (the candidates read the pure plan)
        if self.boss is not None:
            from flliper.srt.formhp_vram_haus import SeatAsk

            g = self.boss.seat_book(SeatAsk(n_live=int(self.live), n_want=n, mib=dict(mib), why=f"warm hold: {n} seats for the warm phases", base=int(self.base), hold=True))
            if g is not None and not g.ok:
                try:
                    ex.set_seat_hold(0)
                except Exception:  # noqa: BLE001
                    pass
                self._warm_hold_fail(f"the Hauptverteiler refused: {g.reason}")
                return
        job = Job("map", grow, zp.seats_for_pairs(m), cause="warm-hold")
        job.graph_map = g_sizes
        self.inflight = job
        self.stats["books"] += 1
        self.stats["booked_mib"] += sum(mib.values())
        self.mapper.submit(job)
        self.flush_barrier()
        if self.granted < n:
            try:
                ex.set_seat_hold(0)
            except Exception:  # noqa: BLE001
                pass
            self._warm_hold_fail(f"the map job did not map the pairs (granted {self.granted} of {n} seats)")
            return
        self._hold_mib, self._hold_base_pairs = hold_mib, int(base_pairs)
        self._hold_pair_mib, self._hold_bp_mib = float(self.per_pair_mib.get(0, 0.0)), bp_mib
        self._hold_t0 = self.clock()
        if self.boss is not None and hasattr(self.boss, "seat_hold_note"):
            self.boss.seat_hold_note(hold_mib, "engage" if first else "retry")
        logger.info("%s HOLD warmup held=%.0f MiB pairs=%s seats=%d driver_free_after=%.0f MiB floor=%.0f MiB asks=%d released_at=- "
                    "(the arena gave the place: seat_hold, no room; released at the first foreign rid; formhp-seathold-1110)", MARK, hold_mib, list(grow), self.granted,
                    free, floor, self._hold_asks)

    def _hold_release_step(self, why: str) -> None:
        """After an UNMAP while a hold stands and the warm phases are over: the arena's ``seat_hold`` follows what is still mapped above the engage's pairs (never below it: the
        arena maps rows into free bytes only) -- the rest of the place goes back to the experts through the arena's own shrink. A refused give-back keeps the hold (the safe
        direction) and is asked again at the next unmap."""
        if self._hold_mib <= 0 or warm_pending():
            return
        above = max(0, int(self.mapped_pairs) - int(self._hold_base_pairs))
        remaining = self._hold_pair_mib * above + (self._hold_bp_mib if above > 0 else 0.0)
        if self._hold_graph_mib > 0:   # formhp-bigresume-1110: the place made by ``make_graph_room`` (pairs AND rungs of the map) is held while its pages stay mapped (it shrinks as they go)
            pairs_up = max(0, int(self.mapped_pairs) - int(self._room_base_pairs))
            remaining += min(self._hold_graph_mib, float(_account().mapped_mib()) + self.per_pair_mib.get(0, 0.0) * pairs_up)
        remaining = min(remaining, self._hold_mib)
        if remaining >= self._hold_mib - 1e-6:
            return
        # qwen-1224 (16f, 24.12.2026): the last request ended, all 1 837 MiB went to the experts (14 levels) and 516 MiB were left on the card: the third session found no seat for 52.7 s, and
        # every follow-up of 400 tokens borrowed rows again (690 ms instead of 350). What the next pair with the smallest pass behind it, or the next small pass, would not find free then stays the seats'
        stays = getattr(self.boss, "seat_hold_stays", None)
        if callable(stays):
            remaining = min(self._hold_mib, remaining + float(stays(self._hold_mib - remaining)))
            if remaining >= self._hold_mib - 1e-6:
                return
        ex = self._seat_ex()
        if ex is None or not hasattr(ex, "set_seat_hold"):
            return
        try:
            ex.set_seat_hold(int(remaining * _MIB))
        except Exception as exc:  # noqa: BLE001 -- the hold stays (safe direction)
            logger.warning("%s HOLD warmup release step refused (%s: %s): the arena keeps %.0f MiB, asked again at the next unmap", MARK, type(exc).__name__,
                           str(exc)[:160], self._hold_mib)
            return
        held0 = self._hold_mib
        self._hold_graph_mib = min(self._hold_graph_mib, max(0.0, remaining))
        self._hold_mib = remaining
        if self.boss is not None and hasattr(self.boss, "seat_hold_note"):
            self.boss.seat_hold_note(remaining, why)
        logger.info("%s HOLD warmup held=%.0f MiB (was %.0f) released_at=%s pairs_mapped=%d held_for_s=%.1f (formhp-seathold-1110)", MARK, remaining, held0, why,
                    int(self.mapped_pairs), max(0.0, self.clock() - self._hold_t0))

    def want(self, n_need: int) -> int:
        """Admission: ``n_need`` seats are wanted (running + waiting, clamped to the cap). -> the seats granted NOW. O(1): a refused ask
        returns at once and is asked again only after an EVENT; a granted ask posts a MAP job and the request waits for its end."""
        n = min(int(n_need), self.zp.cap_seats)
        if not self.engaged:
            return self.granted
        self._wish_n = n
        if n <= self.granted:
            # formhp-sitze2-1111 B-1 (review): a demand the GRANTED seats already cover ends the blocked ask on the spot -- the blockage was noted for a bigger want, and a
            # stale ``_blocked_n``/``_blocked_mib`` would keep ``tick``'s signature-check and ``_waiter``'s MiB answering for an ask nobody holds anymore. Same clear the granted
            # book path runs after its MAP job posted (``_blocked_n = 0``): an event-only re-open is for STILL-too-big asks.
            self._blocked_n = 0
            self._blocked_mib = {}
            return self.granted
        if self.inflight is not None:
            return self.granted
        if self._blocked_n and n <= self._blocked_n and not self._event_since_block:
            if not self.waiter_due():
                return self.granted
            self.stats["reasks"] = self.stats.get("reasks", 0) + 1
        if self._asking:
            # formhp-mambaneg-1110: re-entered from inside this very ask (the book's own measurement asks the scheduler for a free seat): the answer is the seats granted NOW --
            # a read. Booking again here is the 7xc5 death (every nested level books and maps the same pairs).
            self.stats["nested_asks"] = self.stats.get("nested_asks", 0) + 1
            if self.stats["nested_asks"] == 1:
                logger.info("%s NESTED-ASK answered with the granted seats (%d): the Hauptverteiler's measurement asked the seat count while the ask for %d seats was open -- "
                            "one book per event (formhp-mambaneg-1110)", MARK, self.granted, n)
            return self.granted
        self._asking = True
        try:
            return self._want_ask(n)
        finally:
            self._asking = False

    def _want_ask(self, n: int, again: bool = False) -> int:
        """The ask of ``want`` after its early answers: plan the grow, book at the Hauptverteiler, post the MAP job. The caller holds ``_asking``. ``again``: torch's cache came back short of what this
        very ask had counted on (``_cache_home``)."""
        m = self.zp.pairs_for(n)
        grow = list(range(self._cap_pairs, m))
        if not grow:
            return self.granted
        from flliper.srt import formhp_statecache as _sc

        _z = _sc.zone_state()
        need = [p for p in grow if _z is None or not all(zn["mapped"][p] for zn in _z["zones"].values() if not zn.get("elastic"))]  # review A4: a pair a failed job left mapped is booked already
        mib = {c: v * len(need) for c, v in self.per_pair_mib.items()}
        # bs32-1110 A3: the Hauptverteiler names the graph rungs the new seat count needs and books their MiB on the same ask (one decision, one book); this runtime executes
        g_sizes, g_mib = graph_boss(self.boss).graph_plan_map(self.zp.seats_for_pairs(m), f"admission n={n}") if big_pool() is not None else ((), 0.0)
        if g_mib > 0:
            mib[0] = mib.get(0, 0.0) + g_mib
        # formhp-ledgerlive-1110 (review A1): the physical line at the PLANNING EVENT, before the Hauptverteiler's book and before any page -- the driver's free now (never the
        # chunk fit's snapshot, up to 5 s old, without the seats booked since) less the bytes of this map must leave the hard floor free. The cap-booking used to reserve these
        # pairs by over-booking; the live booking does not, so the seat path itself looks at the card. Not a corridor gate: the one physical line (near-OOM 400 + the OOM step).
        fits, why_phys = self._phys_fits(float(mib.get(0, 0.0)))
        if not fits:                                                                           # qwen-1224: what the last prompt's passes left goes first, the experts after it
            waited = bool(self.__dict__.get("_pass_wait_t"))
            home = self._pool_home()
            if home is None:
                self.stats["waits"] += 1
                self._note_block(n, mib, in_pass=True)
                if not waited:                                                                 # (once a pass)
                    logger.info("%s SEAT-PHYS wait: %d seats wanted, %d granted -- the place lies in the pool of the prompt pass that runs: its end rings the seat, no expert moves for it", MARK, n,
                                self.granted)
                return self.granted
            if home > 0.0:
                fits, why_phys = self._phys_fits(float(mib.get(0, 0.0)))
        ask_n = n   # the seats this ask names at the Hauptverteiler (the full ask: the wanted n, byte-equal; a ladder step: the seats of the pairs it maps)
        why_book = f"admission: {n} seats wanted, {self.granted} granted"   # formhp-sitze2-1111 part 2: ONE text for the first ask and the step-down re-ask of a refused book
        if not fits and len(need) > 1:
            # formhp-sitze2-1111 Abstufung der Sitzleiter: when the WHOLE map does not pay the physical line, the largest n' that fits maps NOW -- the ladder advances pair by pair
            # at its events instead of sitting on unused place until all pairs fit at once (the boot's own 841-MiB picture: eight seats wanted, four granted, nothing between).
            # formhp-sitze2-1111 Abstufung-Fix (review R4, f9d8355659): (1) the step maps a CONTIGUOUS prefix of ``grow`` up to the k-th needed pair -- never ``need[:k]``,
            # which after the A4 filter can start above ``_cap_pairs`` (MAP DUPLICATE: the pages were mapped, the booking went back = VRAM beside the Hauptverteiler); a pair a
            # failed job left mapped inside the prefix rides in the job like on the full ask, its MiB is not booked again. (2) the seats of the step are
            # ``seats_for_pairs`` over that prefix: the SeatAsk's ``n_want`` and the Job's seats marker name n', not the full wish. (3) the rung plan is asked PER CANDIDATE
            # (``graph_plan_map`` over the candidate's own seat count): a candidate's rungs and MiB are those of ITS seats -- never the full ask's rungs for seats that are not mapped.
            pick = self._ladder_pick(need, len(need) - 1)
            if pick is not None:
                grow, need, m, mib, ask_n, g_sizes, why_phys = self._ladder_apply(pick, n, grow, need, why_phys)
                fits = True
        gg, stepped = None, False
        # formhp-sitze2-1111 A2 (review): the HAUPTVERTEILER decides FIRST, the room comes SECOND. Before A2 the room was made on a short card BEFORE the seat book: a
        # refused book left the made room as dead cost (arena movement, experts out and back -- pendeling). Now: (1) the card fits from the start -> book, post (unchanged);
        # (2) short card: ask the Verteiler FIRST -- a refusal waits WITHOUT touching the arena (no room, no expert movement); (3) his YES only then buys the room, and the
        # SAME grant posts the map (never a second seat_book). Room fails or still does not fit -> the grant goes back with the SAME MiB (seat_return(mib=...)), the room
        # goes back with it, the wait is named as before.
        grant = None
        if self.boss is not None:
            grant = self.boss.seat_book(self._ask(ask_n, mib, why_book, fits, bool(g_sizes)))
        if grant is not None and not grant.ok:
            # formhp-sitze2-1111 part 2: a REFUSED book may name how much still fits (the grant's ``fit_mib`` -- the Hauptverteiler measured his own free bytes on this very ask;
            # None = unknown). With that number and more than one unmapped pair in the wish, the SAME seat ladder steps down (candidates up to his limit) and asks him ONCE more
            # with fewer pairs -- he still decides alone, this site only re-reads his measurement with less. No number, no candidate, or a second refusal: the wait below stands
            # byte-equal to today. The refused first book booked nothing, so no ``seat_return`` is needed for it.
            booked = False
            fit = getattr(grant, "fit_mib", None)
            if fit is not None and len(need) > 1:
                pick = self._ladder_pick(need, len(need) - 1, limit_mib=float(fit))
                if pick is not None:
                    grow, need, m, mib, ask_n, g_sizes, why_phys = self._ladder_apply(pick, n, grow, need, why_phys)
                    fits = True   # the picked candidate pays the own physical line by construction (it passed ``_phys_fits`` in the search): the room path is not needed again
                    retry = self.boss.seat_book(self._ask(ask_n, mib, why_book, fits, bool(g_sizes)))   # ONE re-ask with fewer pairs, the SAME ask text
                    booked = retry is not None and retry.ok
                    if retry is not None:   # the wait line names the LAST refusal's reason, not the full ask's
                        grant = retry
            if not booked:
                if g_sizes:   # formhp-sitze2-1111 A2: the book answers BEFORE the room path here, so only rung maps can hold a lent place at this point -- the old ``gg is not None`` arm of the release check is dead at this site (gg is always None yet) and is out
                    self._hold_release_step("graph room unused")   # byte-equal to the old `if g_sizes:` (formhp-bigresume-1110); without rungs nothing was made here, nothing to give back
                self.stats["waits"] += 1
                self._note_block(n, mib, moving=getattr(grant, "rule", "") == "umzug")
                logger.info("%s SEAT-PHYS wait: %d seats wanted, %d granted -- the Hauptverteiler refused the seat (%s) before any room was made; asked again at the next event "
                            "(a seat returned, bytes redistributed, a request ended), never a clock", MARK, n, self.granted, grant.reason)
                return self.granted
        if fits and self._cache_due:
            # qwen-1227: the driver's own free bytes do not pay for it, torch's cache was counted in. Behind the Hauptverteiler's yes (a refused ask empties nothing) and in front of the first page (they are
            # laid without a line check) the cache goes home, and what the driver has then decides. Short: the booking goes back and the same wish is asked with the truth -- the pool of the last prompt
            # first, the experts after it, those that have to move before they leave included.
            fits, why_phys = self._phys_fits(float(mib.get(0, 0.0)), settle=True)
            if not fits and not again:
                if grant is not None:
                    self.boss.seat_return(self.granted, f"torch's cache came back short: {why_phys}", mib=mib)
                return self._want_ask(n, again=True)
        if not fits:
            # formhp-bigresume-1110 + sitze2a-1111: a short card gets ROOM from the Hauptverteiler BEFORE the map -- maps WITH graph rungs as always, and since sitze2a the PURE seat
            # map too (boot: the old `and g_sizes` kept the pure map from the SAME room path, so 9 requests sat on 4 of 8 seats beside the arena's place; a pure map books
            # size 0). His book answers on HIS hard floor.
            # formhp-sitze2-1111 A3: the pure map's ask carries the DISTANCE between his floor and the seat floor as extra (the two floors must mean the same free bytes, ONE grant
            # for both), and the seat floor ONLY -- NOT the open prefill chunk need beyond the room. That need belongs to the PREFILL, not to the seat: a seat that borrowed it as
            # its room-hold would hold the bytes on stock, against. The chunk need stays in the
            # map thread's check ``_phys_fits`` (floor + beyond, so no rc=-12 there). When the card still does not fit after his granted room because the chunk need is open, that
            # is the WAIT below: the made room goes back at once, the wait names the open chunk, and the ask comes again at the next event (chunk end -> event).
            total = self._room_total_mib(float(mib.get(0, 0.0)), bool(g_sizes))
            gg = self._graph_room(g_sizes, total, f"admission n={n}")
            if gg is None:
                why_phys = f"{why_phys}; no room book at the Hauptverteiler"
            elif gg.ok:
                fits, why_phys = self._phys_fits(float(mib.get(0, 0.0)), settle=True)
            else:
                why_phys = f"{why_phys}; room for the {'graph rungs' if g_sizes else 'seats'} refused: {gg.reason}"
            pick = self._ladder_pick(need, len(need) - 1, settle=True) if not fits and gg is not None and len(need) > 1 else None
            if pick is not None:
                # qwen-sitzraum-1223 (device 23.12.): three pairs asked, "2106 MiB do not fit: live free 2065 MiB above the hard floor after 837 MiB made free" -- 41 short, and ALL of the
                # room went back; the two pairs it paid for were asked for again a second later and made it anew. The pairs the room pays map now; the booking is the smaller ask's.
                if grant is not None:
                    self.boss.seat_return(self.granted, f"the room pays {pick[0]} of {len(need)} pairs: booked anew for those", mib=mib)
                grow, need, m, mib, ask_n, g_sizes, why_phys = self._ladder_apply(pick, n, grow, need, why_phys)
                grant = self.boss.seat_book(self._ask(ask_n, mib, why_book, fits, bool(g_sizes))) if grant is not None else None
                stepped = fits = grant is None or bool(grant.ok)
                if not fits:
                    why_phys, grant = f"{why_phys}; {grant.reason}", None      # nothing is booked: nothing to give back below
            if not fits:
                # The grant stood but the room did not come (or not enough of it): give the Verteiler's booking back with the SAME MiB it counted for this ask (his
                # seat_book adds mib into _seat_mib; seat_return subtracts exactly that dict -- the return undoes the booking one to one), then the room, then the wait.
                if grant is not None:
                    self.boss.seat_return(self.granted, f"room after the seat grant did not come: {why_phys}", mib=mib)
                if gg is not None:
                    self._hold_release_step("graph room unused")   # formhp-bigresume-1110: a room made for a map that now waits goes back (sitze2a: likewise a seat room the arena gave)
                self.stats["waits"] += 1
                self.stats["phys_waits"] = self.stats.get("phys_waits", 0) + 1
                self._note_block(n, mib)
                if self._phys_beyond_mib() > 0:   # formhp-sitze2-1111 A3: the room asked only the floor distance; an still-open chunk need is WHAT the wait waits for -- named, so the reader sees the seat did not borrow it (with beyond == 0 the line stays byte-exact to before)
                    why_phys = f"{why_phys} -- waits for the open prefill chunk, the seat does not borrow its need"
                logger.info("%s SEAT-PHYS wait: %d seats wanted, %d granted -- %s; asked again at the next event (a seat returned, bytes redistributed, a request ended), never a clock", MARK, n,
                            self.granted, why_phys)
                return self.granted
        self._blocked_n = 0
        job = Job("map", grow, self.zp.seats_for_pairs(m), cause=f"admission n={n}")
        job.graph_map = tuple(g_sizes)
        # formhp-sitze2e-1111: the arena made room for THIS map (the grant is ok: it holds the seat place as a hold). A PURE seat map carries no rungs, so the failed branch
        # of ``_map_done`` cannot see the room in ``graph_map`` -- the marker is what lets it give the place back when the map fails (VRAM is never held on stock).
        job.room_made = gg is not None and (bool(gg.ok) or stepped)
        job.stepped = stepped
        self.inflight = job
        self.stats["books"] += 1
        self.stats["booked_mib"] += sum(mib.values())
        self.mapper.submit(job)
        return self.granted

    # -- formhp-sitze2-1111: the seat ladder, shared by BOTH stepping sites (the short card that fails the own physical line, and the refused book that names a fit) ------
    def _ladder_pick(self, need: List[int], k_max: int, limit_mib: Optional[float] = None, settle: bool = False) -> Optional[Tuple[int, int, int, tuple, float]]:
        """Candidate search of the seat ladder: k = k_max DOWN to 1; a candidate is the pair count whose OWN rung plan (``graph_plan_map`` over its own seats, never the full
        ask's rungs) and whose cost -- per-pair MiB x k + rung MiB -- pays the physical line (``_phys_fits``) AND, when the Hauptverteiler measured a limit on his refused
        book, stays on that limit (cost <= ``limit_mib``; None = no limit given, the pure physical search of the short-card site). -> (k, the cap AFTER the step, seats_k,
        rung sizes_k, rung MiB) or None when no candidate pays."""
        k = k_max
        while k >= 1:
            m_k = need[k - 1] + 1                               # the cap AFTER this step: the contiguous end of the k-th needed pair
            seats_k = self.zp.seats_for_pairs(m_k)
            sizes_k, gmib_k = graph_boss(self.boss).graph_plan_map(seats_k, f"admission step n={seats_k}") if big_pool() is not None else ((), 0.0)
            cost = float(self.per_pair_mib.get(0, 0.0)) * k + float(gmib_k)
            if self._phys_fits(cost, settle=settle)[0] and (limit_mib is None or cost <= float(limit_mib)):
                return (k, m_k, seats_k, sizes_k, float(gmib_k))
            k -= 1
        return None

    def _ladder_apply(self, pick: Tuple[int, int, int, tuple, float], n: int, grow: List[int], need: List[int], why_phys: str
                      ) -> Tuple[List[int], List[int], int, Dict[int, float], int, tuple, str]:
        """formhp-sitze2-1111: the TAKEOVER of a picked candidate, shared by both stepping sites: the job's pairs shrink to the contiguous prefix up to the candidate's cap,
        the ask carries the candidate's MiB (pairs + its own rungs), the stats count the step, the log names it. -> (grow, need, m, mib, ask_n, g_sizes, why_phys); the caller
        sets ``fits`` with it (the candidate paid ``_phys_fits`` inside the search)."""
        k, m, ask_n, g_sizes, g_mib = pick
        grow = [p for p in grow if p < m]                   # contiguous from the admission cap: job.pairs[0] == _cap_pairs, the new cap = _cap_pairs + len(grow)
        need = [p for p in need if p < m]                   # = k pairs: only the unmapped ones are booked
        mib = {c: v * k for c, v in self.per_pair_mib.items()}
        if g_mib > 0:
            mib[0] = mib.get(0, 0.0) + g_mib
        why_phys = f"{why_phys}; maps the {k} pair(s) that fit now"
        self.stats["ladder_steps"] = self.stats.get("ladder_steps", 0) + 1
        logger.info("%s SEAT-LADDER step: %d seats asked, %d pair(s) pay the line now (%.0f MiB, %d seats, rungs %s): the largest n' that fits maps, the rest follows at the next event -- Abstufung, never an overbook",
                    MARK, n, k, sum(mib.values()), ask_n, list(g_sizes))
        return grow, need, m, mib, ask_n, g_sizes, why_phys

    def make_graph_room(self, lack_mib: float) -> Tuple[float, str]:
        """formhp-bigresume-1110: the Hauptverteiler's room maker for a rung's resume (``graph_resume_book(room_fn=...)``; SCHEDULER THREAD only): the arena gives ``lack_mib`` of seat
        place through ``HostKvElastic.set_seat_hold`` -- the coldest experts whose copy lies in host RAM are dropped from their slots (the room-discard path, no copy first; partner
        places first, the CPU tier otherwise), the freed rows are the card's free bytes. The place is part of the seat hold (``_hold_mib``) and goes back as the rungs are paused
        (``_hold_release_step``). -> (MiB made free, note); (0.0, why) when the arena refuses (nothing changed)."""
        lack = max(0.0, float(lack_mib))
        ex = self._seat_ex()
        if ex is None or not hasattr(ex, "set_seat_hold"):
            return 0.0, "no KVELASTIC executor with set_seat_hold"
        if lack <= 0.0:
            return 0.0, "nothing asked"
        # qwen-1224 (device 24.12.2026, start 16f): 249 MiB asked, a level of 148 went -- the hold was paid out of what the level before had given too much, which was free already --, "249 MiB
        # made free" was the answer all the same. The hold is the one under which the asked bytes really leave, and what left is what is said
        hold = getattr(ex, "seat_hold_that_frees", None)
        new_hold = max(self._hold_mib + lack, float(hold(int(math.ceil(lack * _MIB)))) / _MIB) if callable(hold) else self._hold_mib + lack
        had = _arena_mib(ex)
        try:
            ex.set_seat_hold(int(new_hold * _MIB))
        except Exception as exc:  # noqa: BLE001 -- ElasticRefused (lane / map-up / no level pays): a refusal of this resume, named by the book
            return 0.0, f"{type(exc).__name__}: {str(exc)[:160]}"
        has = _arena_mib(ex)
        freed = lack if had is None or has is None else max(0.0, had - has)
        if self._hold_graph_mib <= 0.0:
            self._room_base_pairs = int(self.mapped_pairs)
        self._hold_graph_mib += new_hold - self._hold_mib
        self._hold_mib = new_hold
        if self.boss is not None and hasattr(self.boss, "seat_hold_note"):
            self.boss.seat_hold_note(self._hold_mib, "graph resume room")
        return freed, f"arena seat place +{lack:.0f} MiB (hold now {self._hold_mib:.0f} MiB): cold experts dropped to their RAM copy"

    def _room_total_mib(self, need_mib: float, rungs: bool = False) -> float:
        """What must be free over the Hauptverteiler's hard floor for a map of ``need_mib``: its pages, the smallest prompt pass behind them (qwen-1224), and -- a pure seat map (formhp-sitze2-1111 A3) -- the distance
        from his floor to the seats'."""
        return float(need_mib) + self._next_page_mib() + (0.0 if rungs else max(0.0, self._phys_floor_mib() - self._haus_floor_mib()))

    def _short_mib(self, need_mib: float, rungs: bool = False) -> Optional[float]:
        """qwen-1224: what the card lacks for it NOW (0 = nothing), the very bytes the room is asked for (:meth:`_graph_room`); None = the card cannot be read."""
        cap = getattr(getattr(self, "boss", None), "live_cap_mib", None)
        have = cap(0) if callable(cap) else None
        return None if have is None else max(0.0, self._room_total_mib(need_mib, rungs) - float(have))

    def _graph_room(self, sizes: Sequence[int], total_mib: float, why: str) -> Any:
        """formhp-bigresume-1110: the admission found the card short for a map that carries graph rungs: book the WHOLE card-0 need (pairs + rungs) at the Hauptverteiler, which makes
        the room (grown rows, then cold experts) on this thread BEFORE the map job runs. -> its :class:`GraphGrant`. The victims are named on the first rung's resume line.
        formhp-sitze2a-1111: EMPTY ``sizes`` (a PURE seat map) books on the SAME path with size 0 -- the rung-less case of one book, no rung account touched."""
        size = int(sizes[0]) if len(sizes) else 0
        grant = book_boss(self.boss).graph_resume_book(size, float(total_mib), f"{why} rungs={list(sizes)}", self.make_graph_room)
        bp = big_pool()
        r = bp.rung(size) if bp is not None and size else None
        if grant is not None and grant.ok and r is not None:
            r.pre_victims += float(grant.victims_mib)
        return grant

    def map_pending(self) -> bool:
        """formhp-zulassung-1109 F2: a seat MAP job is in flight (booked, or ended and not read yet) -- a head that waits for seats waits for its end. O(1), scheduler thread."""
        j = self.inflight
        return bool(self.engaged and j is not None and j.kind == "map")

    def seat_wait_pending(self) -> bool:
        """formhp-zulassung-1109: a head waits for seats' EVENT -- a map in flight, or a REFUSED ask (``_blocked_n``: the Hauptverteiler had no bytes) that no event has re-opened yet
        (``_waiter`` / ``event`` rings the bell). O(1), scheduler thread."""
        return bool(self.map_pending() or (self.engaged and self._blocked_n and not self._event_since_block))

    # -- formhp-ledgerlive-1110 (review A1): the physical check of a grow ---------------------------------------------------------------
    def _phys_free_mib(self) -> Optional[float]:
        """The driver's free VRAM of this card now (MiB), read at the planning event; None = unreadable. Test seam: ``self.driver_free`` (a callable -> MiB)."""
        fn = getattr(self, "driver_free", None)
        if fn is not None:
            return float(fn())
        try:
            import torch

            return float(torch.cuda.mem_get_info()[0]) / _MIB
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _phys_floor_mib() -> float:
        """The hard floor: the Hauptverteiler's (near-OOM 400) and the ledger's (user reserve + near-OOM + OOM step), the larger."""
        floor = 400.0
        try:
            from flliper.srt import formhp_vram_haus as _vh

            a = _vh._CARDS.get(0)
            floor = float(a.snapshot.hard_floor_mib) if a is not None else float(_vh.NEAR_OOM_MIB)
        except Exception:  # noqa: BLE001
            pass
        try:
            from flliper.srt import formhp_vram_ledger as _vl

            floor = max(floor, float(_vl.card_floor_mib(int(floor))))
        except Exception:  # noqa: BLE001
            pass
        return floor

    @staticmethod
    def _haus_floor_mib() -> float:
        """formhp-sitze2a-1111: the Hauptverteiler's OWN hard floor for card 0 (near-OOM when nothing is registered) -- the line HIS room book computes with. The seats'
        extra MiB (``_want_ask``, formhp-sitze2-1111 A3) is the distance from here to :meth:`_phys_floor_mib` ONLY -- the open chunk need of :meth:`_phys_beyond_mib` is the
        prefill's need, it stays out of the seat's room ask (nothing on stock) and stands in :meth:`_phys_fits`, so both lines mean the same free bytes where THEY both look."""
        try:
            from flliper.srt import formhp_vram_haus as _vh

            a = _vh._CARDS.get(0)
            return float(a.snapshot.hard_floor_mib) if a is not None else float(_vh.NEAR_OOM_MIB)
        except Exception:  # noqa: BLE001
            return 400.0

    @staticmethod
    def _phys_beyond_mib() -> float:
        """formhp-sitze2a-1111: the OPEN prefill chunk need BEYOND the room (``formhp_vram_ledger.open_need_beyond_room_mib``) -- the map thread's line is floor + this
        (pdflip/d_seat_vram ``_room_line_bytes``; boot: rc -12 beside a plan check that only saw the floor), so ONE line for both sides counts it HERE too."""
        try:
            from flliper.srt import formhp_vram_ledger as _vl

            return max(0.0, float(_vl.open_need_beyond_room_mib()))
        except Exception:  # noqa: BLE001
            return 0.0

    @staticmethod
    def _pass_room_mib() -> float:
        """qwen-sitzraum-1223: what the open prompt pass still takes out of the room lent to it -- free at the driver, but not for a seat (``formhp_vram_ledger.open_need_in_room_mib``)."""
        try:
            from flliper.srt import formhp_vram_ledger as _vl

            lent = max(0.0, float(_vl.open_need_in_room_mib()))
        except Exception:  # noqa: BLE001
            return 0.0
        share = _room_ex("room_pass_share_mib") if lent > 0.0 else None      # nemochonk-1223: a room whose rows stay mapped pays the pass's pool THERE, not from the driver
        return lent if share is None else min(lent, float(share))

    @staticmethod
    def _experts_on_the_way_mib() -> float:
        """qwen-sitzraum-1223: what a map-up of the experts' rows that runs on the map thread still takes (``formhp_chunk_fit.ceiling_mapup_pending_bytes``, the term every pass's fit and every
        surplus event subtract): free at the driver, spoken for. Device 23.12.: the place made for three seat pairs went back (816 MiB of rows), the ask for two pairs read 2428 MiB free
        a moment later, both landed: 355 MiB were left at the next pass's peak."""
        try:
            from flliper.srt import formhp_chunk_fit as _cf

            return max(0.0, float(_cf.ceiling_mapup_pending_bytes())) / _MIB
        except Exception:  # noqa: BLE001
            return 0.0

    @staticmethod
    def _next_page_mib() -> float:
        """qwen-1224: a pair is mapped for somebody whose prompt is read next. The smallest pass there is runs whatever the card has, so it has to fit over the hard line BESIDE the pair
        (``formhp_chunk_fit.page_pass_mib``). Start 15c (667a93d5be), 24.12.2026: 924 MiB free, a pair of 702 let through on torch's own free segments as well; the room for the pass was refused (a published
        flip), 60 rows were read all the same, 221 MiB were left. ``FLLIPER_FORMHP_SEAT_NEXT_PASS=0`` = the pair alone has to fit."""
        cf = sys.modules.get("flliper.srt.formhp_chunk_fit")
        if cf is None or not next_pass_on() or _room_ex("room_pass_share_mib") is not None:      # a room whose rows stay mapped (FORMHP-ROOM-VA) gives the next pass its share by itself, in front of it (ChunkFit._pre_chunk_returns -> room_yield_for)
            return 0.0
        return max(0.0, float(cf.page_pass_mib()))

    def _phys_line_mib(self) -> float:
        """formhp-sitze2k-1111 K1: ONE small line for both physical checks of this runtime -- the plan check :meth:`_phys_fits` and the boot's warm hold
        ``_hold_try_body``: the hard floor (:meth:`_phys_floor_mib`) + the open prefill chunk need beyond the room (:meth:`_phys_beyond_mib`, 0 when no chunk
        is open -- the boot's hold meets that case and the line is then the floor alone)."""
        return self._phys_floor_mib() + self._phys_beyond_mib()

    def _torch_cache_returnable_mib(self) -> float:
        """formhp-sitze2k-1111 K2: torch's UNUSED cache the map thread hands back with ``empty_cache`` before its floor verdict (pdflip/d_seat_vram
        ``_ensure_room`` -> ``_trim_cache``; boot: "torch's unused cache handed back first (now 3529 MiB free)") -- bytes the driver already counts
        as used but the trim makes free, so the PLAN check may count them. formhp-bs32-hf7d5-1112 (review K2): ONLY the GENERAL cache --
        ``formhp_chunk_fit.general_cache_bytes`` (the figure ``ChunkFit.decide`` counts its avail from): reserved - allocated, WITHOUT the free blocks of the private
        graph / MemPool pools (``graph_private_free_bytes``) and WITHOUT the kept free bytes of the held pass pools (``formhp_pfpool.kept_free_bytes``) -- ``empty_cache``
        never returns either (the first form counted the pass pools only and over-counted by up to ~2 GiB: ``_phys_fits`` said "fits", the map found no room, MAP FAILED
        loops, starving seats). Host counters only, never a device read. Test seam: ``self.torch_cache_returnable`` (callable -> MiB; None/unreadable/an error -> 0,
        conservative: the plain driver-free line then decides)."""
        fn = getattr(self, "torch_cache_returnable", None)
        try:
            if fn is not None:
                return max(0.0, float(fn()))
            import torch

            if not torch.cuda.is_available() or not torch.cuda.is_initialized():   # no context on this card: no cache to hand back
                return 0.0
            from flliper.srt import formhp_chunk_fit as _cf
            from flliper.srt import formhp_pfpool as _pp

            # nemochonk-1223: ``empty_cache`` returns WHOLE free segments. A free block beside a live one stays (torch's inactive split bytes; ``pool-booked`` on every CHUNK-FIT line): run 7
            # (cbfa805182, 23.12.) had 429 MiB of general cache, 83 of them in whole segments -- 856 MiB free + 429 - 702 "fits", 151 were left at the pass's peak; 15, and the
            # map thread's next 10 MiB failed (CUDA_ERROR_OUT_OF_MEMORY)
            pinned = _pp.general_split_free_bytes(torch)
            return 0.0 if pinned is None else max(0.0, float(int(_cf.general_cache_bytes(torch, 0)) - int(pinned)) / _MIB)
        except Exception:  # noqa: BLE001 -- unreadable: count 0 (never a refusal from an instrument that could not read)
            return 0.0

    def _pool_home(self) -> Optional[float]:
        """The pool the last prompt pass ran in
        (``formhp_pfpool``, kept for the next one) goes to the driver. It goes home with the room lent to the prompt; a pass that needed no room -- it may use the place of the next pair -- had none to give
        back, its pool of up to some GB stood through the decode. Also between two passes of a prompt: a short question gets its own pass there (SCHEDULER_RULES R2, formhp_short_first; its seat is asked for in
        front of the next pass's decision, scheduler_hooks.seat_for_the_short), and the next pass cuts its pool anew (~20 ms) in what the pair leaves. -> MiB the driver has more; None = a pass runs in it, or
        one that was decided with it is about to: its end rings the seat. Scheduler thread; never raises."""
        try:
            from flliper.srt import formhp_pfpool as _pp

            if _pp.kept_bytes() <= 0:
                return 0.0
            if _pp.active() or self._pass_decided():
                self._pass_wait_t = self.__dict__.get("_pass_wait_t") or time.monotonic()
                return None
            t0, had = time.perf_counter(), self._phys_free_mib()
            if int(_pp.release("seat")) <= 0:
                return 0.0
            import torch

            torch.cuda.empty_cache()
            from flliper.srt import formhp_side_mem as _sm

            _sm.invalidate("the seat's empty_cache")                                           # (no reading of the card from before it is used after it)
            has = self._phys_free_mib()
            got = 0.0 if had is None or has is None else max(0.0, has - had)
            self.stats["pool_home"] = self.stats.get("pool_home", 0) + 1
            logger.info("%s SEAT-POOL the last prompt's pass pool went to the driver for a waiting seat: %.0f MiB (free %.0f -> %.0f, %.1f ms) -- before any expert moves", MARK, got, had or 0.0, has or 0.0,
                        (time.perf_counter() - t0) * 1e3)
            return got
        except Exception as exc:  # noqa: BLE001 -- the experts make the room then, as before
            from flliper.srt import formhp_swallowed as _sw

            _sw.note("seat_pool_home", exc, "the experts make the room")
            return 0.0

    def _pass_decided(self) -> bool:
        """The admission asks for seats behind the width decision: that width was priced with the kept pool, and the pass runs in this very iteration -- a half read prompt's next one, or somebody's who has a seat
        already. (Where everybody who waits waits for this seat it does not run, and its price is asked for anew.)"""
        cf, sched = sys.modules.get("flliper.srt.formhp_chunk_fit"), getattr(self, "_warm_sched", None)
        fit = cf._ACTIVE_FIT[-1] if cf is not None and cf._ACTIVE_FIT else None
        if fit is None or not fit.pend_live():
            return False
        run = getattr(getattr(sched, "running_batch", None), "reqs", None)
        return getattr(sched, "chunked_req", None) is not None or int(self.granted) > (int(self.live) if run is None else len(run))

    _cache_due = False                                        # qwen-1227: the last map that fitted did so with torch's cache counted in (:meth:`_phys_fits`): it goes back before a page is laid
    _cache_stays, _cache_t, _cache_said = 0.0, float("-inf"), float("-inf")   # MiB that stayed at the last return, when that was, when a short one was said last (:meth:`_cache_home`)

    def _cache_counted_mib(self) -> float:
        """What of torch's cache a seat may still count on: the estimate (:meth:`_torch_cache_returnable_mib`) without what stayed at the last return (:meth:`_cache_home`)."""
        counted = self._torch_cache_returnable_mib()
        return max(0.0, counted - self._cache_stays) if time.monotonic() - self._cache_t < CACHE_AGAIN_S else counted

    def _cache_home(self, free_mib: float, counted_mib: float) -> Tuple[float, str]:
        """qwen-1227: torch's cache goes to the driver for a waiting pair, and the driver says what came. -> (its free MiB now, the words for the verdict).
        The count is an estimate and was found too high twice: a free block beside a live one stays, and in a segment that grows torch's split figure does not name it (``empty_cache`` gives whole pieces of
        20 MiB back). 1036 MiB free, 201 counted, a pair of 702: that made the line to the MiB, nothing came, 322 were left; in another start up to 629 were counted too many.
        What is still counted right behind the return is what stays. No seat counts on it again for ``CACHE_AGAIN_S``: a waiting one empties the cache once and is then judged by the driver, never once a round
        (a second time only for more than that, and then as much again has to be missing), and what has become whole segments by then is found at the next look. Scheduler thread; never raises."""
        t0, now = time.perf_counter(), None
        try:
            import torch

            torch.cuda.empty_cache()
            from flliper.srt import formhp_side_mem as _sm

            _sm.invalidate("the seat's empty_cache")                                           # (no reading of the card from before it is used after it)
            now = self._phys_free_mib()
        except Exception as exc:  # noqa: BLE001 -- the segments then go at the next empty_cache; the driver's free bytes decide
            logger.warning("%s SEAT-CACHE not given back for a waiting seat (%s: %s): the driver's free bytes decide", MARK, type(exc).__name__, exc)
        now, ms, t = float(free_mib) if now is None else now, (time.perf_counter() - t0) * 1e3, time.monotonic()
        came, self._cache_stays, self._cache_t = max(0.0, now - float(free_mib)), self._torch_cache_returnable_mib(), t
        n = self.stats["cache_returned"] = self.stats.get("cache_returned", 0) + 1
        if came < float(counted_mib) - 1.0:
            m = self.stats["cache_short"] = self.stats.get("cache_short", 0) + 1
            self.stats["cache_short_mib"] = self.stats.get("cache_short_mib", 0.0) + float(counted_mib) - came
            if t - self._cache_said >= CACHE_SAID_S:
                self._cache_said = t
                logger.warning("%s SEAT-CACHE short: %.0f MiB of torch's cache were counted for a waiting seat, %.0f came back (driver free %.0f -> %.0f MiB, %.1f ms); what stays is not counted again for %.0f s, the "
                               "driver's free bytes decide (%d of %d returns came back short, %.0f MiB in all)", MARK, float(counted_mib), came, float(free_mib), now, ms, CACHE_AGAIN_S, m, n,
                               self.stats["cache_short_mib"])
        return now, f" ({came:.0f} of the {float(counted_mib):.0f} MiB counted in torch's cache came back for it)"

    def _phys_fits(self, need_mib: float, settle: bool = False) -> Tuple[bool, str]:
        """free + returnable torch cache - need >= floor + the open chunk need beyond the room, at least the smallest pass's (:meth:`_next_page_mib`)? Nothing to map (need 0) or a free that cannot be read: fits (named
        at debug) -- the check is the ONE physical line of the map thread, never a stall. The returnable cache (``_torch_cache_returnable_mib``) counts HERE ONLY,
        on the scheduler thread's plan; the map thread keeps its hard line at what ``_ensure_room`` really trimmed (formhp-sitze2k-1111).
        qwen-1227: ``_cache_due`` = it fits with that count and not without it. ``settle`` (the last look in front of the pages, which are laid without a line check): the count is not believed then, the cache goes
        home and the driver's free bytes decide. Where these pay by themselves nothing is emptied."""
        self._cache_due, told = False, ""
        if need_mib <= 0:
            return True, "nothing to map"
        free = self._phys_free_mib()
        if free is None:
            logger.debug("%s SEAT-PHYS: the driver's free is unreadable -- not checked", MARK)
            return True, "driver free unreadable"
        floor = self._phys_floor_mib()
        line = self._phys_line_mib()
        beyond = max(0.0, line - floor)
        lent = self._pass_room_mib()
        page = max(0.0, self._next_page_mib() - beyond - lent)   # (behind a pass that is open now its bytes are the next one's, whether it takes them beyond its lent room or out of it)
        line += lent + page
        returnable, coming, yields = self._cache_counted_mib(), self._experts_on_the_way_mib(), lent > 0.0
        while True:                                           # (either source is asked once at the most)
            short = line - (free - coming - need_mib)         # what the driver's own free bytes lack
            if settle and 0.0 < short <= returnable:
                (free, told), returnable = self._cache_home(free, returnable), 0.0
            elif yields and short > returnable:
                yields = False
                if (_room_ex("room_yield_for", float(need_mib), "seat") or 0.0) > 0.0:
                    free = self._phys_free_mib() or free      # nemochonk-1223: a prompt is read and its room stands mapped -- levels no buffer lies in went to the driver for this seat
            else:
                break
        ok = short <= returnable
        self._cache_due = ok and short > 0.0
        why = f"driver free {free:.0f} MiB{told}"
        if returnable > 0:   # formhp-sitze2k-1111 K2: only then the cache term -- the old text stays byte-exact without one
            why += f" + returnable torch cache {returnable:.0f} MiB"
        if coming > 0:
            why += f" - {coming:.0f} MiB the experts' rows on the way take"
        why += f" - {need_mib:.0f} MiB of this map {'>=' if ok else '<'} hard floor {floor:.0f} MiB"
        if beyond > 0:   # only then the map thread's extra term -- the old text stays byte-exact without an open chunk need
            why += f" + the open prefill chunk need beyond the room {beyond:.0f} MiB = {line - lent - page:.0f} MiB"
        if page > 0:
            why += f" + {page:.0f} MiB the smallest prompt pass takes behind it"
        if lent > 0:
            why += f" + {lent:.0f} MiB of the room lent to the open prompt pass"
        if ok or not lent or free + returnable - coming - need_mib < line - lent:
            self._pass_wait_t = 0.0
        elif not self.__dict__.get("_pass_wait_t"):
            self._pass_wait_t = time.monotonic()              # nemochonk-1223: it waits for this pass alone -- the pass's end rings it (:func:`pass_ended`)
            why += " (the pass's end rings the seat)"
        return ok, why

    def v100_seat_limit(self) -> Optional[int]:
        """The seats the registered V100 seats can carry under a graph: ``formhp_vram_haus.v100_max_rows() // tokens_per_bs`` -- the cap each V100 REPORTS in its handshake
        reply (``max_decode_rows`` = formhp_rows.DOOR_ADAPTER_MAX_ROWS, 256 = 32 seats at block 8); a peer that reports none counts the legacy 64 rows (8 seats at block 8).
        None = no V100 in the world, or the cap is lifted (it reaches the zone cap). Until a V100 reports more, more seats would run it eager (V100 always under
        a graph). Named once (``V100-CAP``)."""
        try:
            from flliper.srt import formhp_vram_haus as _vh

            cap_rows = _vh.v100_max_rows()
            if cap_rows is None:
                return None
            lim = max(1, int(cap_rows) // max(1, int(self.tpb)))
        except Exception:  # noqa: BLE001
            return None
        if lim < self.zp.cap_seats and not self._v100_said:
            self._v100_said = True
            # formhp-sitze16-1110 (review A6): WARN (it misses the boot's seat target) and the legacy case -- a peer that reported NOTHING (an old peer) -- is told apart from a peer that REPORTED this many rows
            legacy = _vh.v100_legacy_cards()
            if legacy:
                logger.warning("%s V100-CAP seats held at %d of %d: V100 card(s) %s reported NO max_decode_rows (LEGACY peer: the old %d rows apply, tokens_per_bs %d) -- the seat target is missed; "
                               "the peer runs older code than the host", MARK, lim, self.zp.cap_seats, list(legacy), lim * int(self.tpb), int(self.tpb))
            else:
                logger.warning("%s V100-CAP seats held at %d of %d: the V100 decode work REPORTED %d rows (tokens_per_bs %d) -- the seat target is missed", MARK, lim, self.zp.cap_seats,
                               lim * int(self.tpb), int(self.tpb))
        return lim if lim < self.zp.cap_seats else None

    def _waiter(self, card: int) -> float:
        """``BOSS.redistribute``'s first step: a waiting seat ask is asked again (the bytes are free now). The ask itself runs at the next
        scheduler iteration (``want``), which this wakes; -> the MiB the waiter will take on ``card`` (0 = nobody waits)."""
        if not self._blocked_n:
            return 0.0
        self.event("redistribute")
        _wake("seats")
        _ring_seats_bell()   # formhp-zulassung-1109: the freed bytes are the event a refused ask waits for -- the RUN that read 'full' is asked to end (the pass asks again: ``_event_since_block``)
        return float(self._blocked_mib.get(int(card), 0.0))

    def _ask(self, n: int, mib: Mapping[int, float], why: str, fits: bool = False, rungs: bool = False) -> Any:
        from flliper.srt.formhp_vram_haus import SeatAsk

        # formhp-seatexplore-1110: asked only here (a seat event, never per round): is the CXXWARM-HOLD on (every request of this scheduler a warm phase's)?
        return SeatAsk(n_live=int(self.live), n_want=int(n), mib=dict(mib), why=why, base=int(self.base), warm_hold=warm_hold(getattr(self, "_warm_sched", None)),
                       room=hasattr(self._seat_ex(), "set_seat_hold") and self._pass_room_mib() <= 0.0, fits=bool(fits),
                       short=0.0 if fits else self._short_mib(float(mib.get(0, 0.0)), rungs))

    # -- the tick (scheduler thread, every iteration; O(1) while nothing is pending) -------------------------------------------------
    def pending(self) -> bool:
        return (bool(self.mapper.mb) or self._ring_pending is not None or self._spread is not None or ((self._end_flag or self._compact_hint) and self.engaged and self.inflight is None)
                or (self._left and (self.live > 0 or self._left_gap < LEFT_GAP_MAX))      # (an idle server is not kept awake for good by seats that cannot go)
                or (self._hold_ask and self._hold_event_due()))

    def drain(self, in_run: bool = False) -> None:
        """Read the map thread's finished jobs (host work only: a deque pop, the allocator's slice, the Hauptverteiler's book). ``in_run`` (review A3, inside a C++ RUN, where the
        round tick is skipped and the stream order between seat work and the RUN's resolves is not guaranteed): only a finished MAP is read -- it opens the admission and the ids, the
        ring's device word is DEFERRED to the next call outside a RUN (``_ring_pending``); an UNMAP (redistribute, ``set_transient``) waits for the round tick."""
        if not in_run:
            self._apply_ring_pending()
        while True:
            q = self.mapper.mb._q
            if not q:
                return
            if in_run and q[0].kind != "map":
                return
            job = self.mapper.mb.take()
            if job is None:
                return
            self._done(job, defer_ring=in_run)

    def _apply_ring_pending(self) -> None:
        if self._ring_pending is not None and self.ring is not None:
            seats, self._ring_pending = self._ring_pending, None
            self._ring_live(seats)

    def _ring_live(self, seats: int) -> None:
        """The ring's device word for ``seats`` seats goes onto the stream the ROUNDS run on, never onto the planner's. That one waits for the mark behind a round's last read of the shared buffers, and the mark
        stands in front of the round's kernels: a resolve that has begun still knows the old size and may put a block above the new one when the word's kernel has already been there. Behind that round the
        kernel finds the block and evicts it, and the end fence, which waits for this stream too, stands behind the kernel (formhp_hostkv._drop_noted has the same order for the host copy's rows)."""
        with on_rounds_stream(self.sched):
            self.ring.set_live(seats)

    def flush_barrier(self, timeout_s: float = 30.0) -> None:
        """``flush_cache`` / ``reset_state`` (review K3): wait for a job in flight (a rare idle path; named by its timeout) and read its result, so the zero below sees the
        zone flags AFTER it. Never waits for a job nobody started."""
        job = self.inflight
        if job is not None and not job.done_ev.wait(timeout_s):
            logger.error("%s FLUSH-BARRIER: the map job %s did not end within %.0f s", MARK, job.kind, timeout_s)
        self.drain()

    def tick(self, live: int, need: Optional[int] = None) -> None:
        """``need`` (formhp-zulassung-1109 A2) = the seats the shrink must keep: running + waiting + chunk, counted exactly as ``want`` counts the admission's ask (None = ``live``)."""
        self.live = int(live)
        self._live_sum += live
        self._live_n += 1
        self.drain()
        if self._spread is not None:
            self._spread_late()
        if self._blocked_n and not self._event_since_block and self.engaged and not self._block_moving:
            # formhp-sitze2b-1111: a blocked ask waited 35 s for a FOREIGN event in image 7 (boot 9c1d0d6f29, DRVROOM refusal rc=-12, "no_seat" at free seats) although the
            # card had long changed. The arena/lane signature is THAT change: one O(1) read, only while an ask actually blocks, compared against the reference noted at the
            # blockage (``_note_block``). Moved -> the event this ask waits for; unreadable (None) -> no event. Costs nothing while nothing blocks (the guard above).
            sig = self._hold_sig_now()
            if sig is not None and sig != self._block_sig:
                self.event("signature")   # the reference stays: every later tick sees the SAME change until an event or a re-block ends the ask
        if self._hold_ask and self.engaged and self.inflight is None and (self._hold_go or self._hold_event_due()):
            self._hold_go = False
            self._hold_retry()   # formhp-seathold-1110 V1b: the open hold question, asked again at the event (the round tick runs outside a RUN)
        if (self._end_flag or self._compact_hint) and self.engaged and self.inflight is None and not _WARM["pending"]:   # formhp-seathold-1110: no per-request shrink while the warm phases run
            end, self._end_flag = self._end_flag, False
            hint, self._compact_hint = self._compact_hint, False
            # formhp-seatcompact-1110: the Hauptverteiler DECIDES (how many pairs stay, whether a live request is compacted down for it); this
            # runtime reports facts and executes. No instruction (no Hauptverteiler) = the pairs stay mapped. A tick that only carries the map thread's STRANDED (``hint``,
            # no request end) shrinks again ONLY when the compaction it ordered really moved something -- never a retry loop on a pair that stays held.
            if end:
                self._compact_tried = False
            v = self._release_verdict("request_end" if end else "stranded by an id", blocked=hint, **({"need_seats": need} if need is not None else {}))   # formhp-zulassung-1109 A2: the seats to keep = running + waiting + chunk (only when the tick names it)
            if v is not None and v.target_pairs < self._cap_pairs:
                moved = False
                if v.compact:
                    self._compact_tried = True
                    moved = self._maybe_compact(v.target_pairs)
                if end or moved:
                    self._shrink_to(v.target_pairs, "warm_end" if (self._hold_mib > 0 and _WARM.get("over")) else "request_end")   # formhp-seathold-1110
            if end:
                self._left_wait, self._left_gap = 0, 1
        elif self._left and self.engaged and self.inflight is None and not _WARM["pending"]:
            self._ask_again(need)
        if need is None or self.sched is None or self.boss is None or not self.engaged or _WARM["pending"]:       # (who does not say how many seats are wanted does not know of any too many)
            self._left = False
        else:
            spare = self._cap_pairs - self.zp.pairs_for(max(1, self.live, int(need)))
            self._left = spare > 0 and self.compact_on or spare >= 0 and self._loose

    def _ask_again(self, need: Optional[int]) -> None:
        """Seats nobody needs still stand: the request that ended was below one that runs, and that one could not move at that moment (a prompt was being read in pieces, its first pass was still to come, one of its states was on its
        way to the disk). Nobody asked again until the next request ended: whoever was left kept the memory of two for all of his answer. Asked again here, every round until what can be seen without the card is out of the way,
        and after a refusal that the card was read for behind twice as many rounds as the last time."""
        keep = max(1, self.live, int(need or 0))
        if self._loose and self.zp.pairs_for(keep) <= self._cap_pairs:
            self._loose = False
            self._shrink_to(self._cap_pairs, "what a failed map had laid", force=True)
            return
        if self._left_wait > 0:
            self._left_wait -= 1
            return
        from flliper.srt import formhp_seat_compact as _sc

        if not _sc.ready(self.sched, self.zp.seats_for_pairs(self.zp.pairs_for(keep))):
            return
        self.stats["left_asks"] = self.stats.get("left_asks", 0) + 1
        self._left_wait, self._left_gap = self._left_gap, min(LEFT_GAP_MAX, 2 * self._left_gap)
        v = self._release_verdict("seats nobody needs still stand", blocked=True, need_seats=keep)
        if v is None or v.target_pairs >= self._cap_pairs:
            return
        self._compact_tried = True
        if self._maybe_compact(v.target_pairs) or self._rows_free_above(self.zp.seats_for_pairs(v.target_pairs)):
            self._shrink_to(v.target_pairs, "asked again")

    def _loose_pairs(self) -> List[int]:
        """Pairs above the seats that are open which have pages: a map that failed half way had laid them. None of their ids was ever handed out."""
        from flliper.srt import formhp_statecache as _sc

        zones = [zn for zn in ((_sc.zone_state() or {}).get("zones") or {}).values() if not zn.get("elastic")]
        return [p for p in range(int(self.mapped_pairs), int(self.zp.pairs)) if any(zn["mapped"][p] or (zn.get("part") or {}).get(p) for zn in zones)]

    def _done(self, job: Job, defer_ring: bool = False) -> None:
        self.inflight = None
        self._job_done_n += 1
        if not defer_ring:
            _clear_seats_mark()   # formhp-zulassung-1109 A1: a PASS (outside a RUN) read this map's end -- the landing mark is spent (inside a RUN the RUN's seat read takes it)
        if job.kind == "map":
            self._map_done(job, defer_ring)
        else:
            self._unmap_done(job, in_run=defer_ring)
        _fe_fold(self)
        _posts_zones_lines(self)   # formhp-sitze2-1111 row-guard: one line per job that moved mapped_rows / mapped pairs, never one per round
        _track_pin_account()   # formhp-bs32-hf7d5-1112: the track zone's pinned host pages are a NAMED post of the pinned-host budget after every job

    def _map_done(self, job: Job, defer_ring: bool = False) -> None:
        zp = self.zp
        if not job.ok:
            self.stats["map_failed"] += 1
            self._loose = True
            if "rc=-12" in str(job.exc):   # formhp-seatmap-1113: the driver-room refusal of a seat post (d_seat_vram.ROOM_REFUSED_RC) -- FEATURE-EFFECT ``seat-zone-order`` map_failed_room
                self.stats["map_failed_room"] = self.stats.get("map_failed_room", 0) + 1
            # review A4: pairs that were mapped BEFORE the failing one stay physically mapped (zone_map rolls back only its own pair): only the still-unmapped part is returned
            from flliper.srt import formhp_statecache as _sc

            _z = _sc.zone_state()
            still = [p for p in job.pairs if _z is None or not all(zn["mapped"][p] for zn in _z["zones"].values() if not zn.get("elastic"))]
            # formhp-ledgerlive-1110 (review A4): a pair a failed UNMAP left partly mapped (``part``) still holds pages -- it stays booked (ledger AND Hauptverteiler), only a pair with none is given back
            held = [p for p in still if _z is not None and any((zn.get("part") or {}).get(p) for zn in _z["zones"].values() if not zn.get("elastic"))]
            gone = [p for p in still if p not in held]
            mib = {c: v * len(gone) for c, v in self.per_pair_mib.items()}
            kept = len(job.pairs) - len(gone)
            _ledger_seat("unmap", gone, f"map failed: {type(job.exc).__name__}")   # formhp-ledgerlive-1110: the pairs that got no pages are given back to the ledger
            if kept:
                logger.warning("%s MAP FAILED after %d pair(s) were mapped: they stay mapped and booked (%d seat pair(s) not mapped)", MARK, kept, len(gone))
            acc = _account()
            gm = sum(acc.mib.get(r, 0.0) for r in job.graph_map if not acc.mapped.get(r, True))   # the rungs of the plan that are still unmapped give their booking back
            if gm > 0:
                mib[0] = mib.get(0, 0.0) + gm
            if self.boss is not None:
                self.boss.seat_return(self.granted, f"map failed: {type(job.exc).__name__}: {job.exc}", mib=mib)
            logger.error("%s MAP FAILED pairs=%s: %s: %s -- the request keeps waiting (asked again at the next event)%s", MARK,
                         list(job.pairs), type(job.exc).__name__, job.exc, self._host_failure_note(job.exc))
            # review M2: the failed ask is a BLOCKED ask like a refused one -- it is asked again only after an event (a seat returned, bytes redistributed, a request
            # ended), never at every ``get_num_allocatable_reqs`` (that was a clock at loop speed, 72 cuMemCreate per pair each time)
            self._note_block(int(job.seats), mib)
            if job.graph_map or job.room_made:   # formhp-bigresume-1110: only a job that carried rungs (the 8-seat path stays bit-identical); formhp-sitze2e-1111: OR the arena made its room seat-place (a PURE seat map: no rungs, the marker carries it)
                self._hold_release_step("map failed")   # the place made for a refused rung / a seat room goes back
            return
        if job.pairs and int(job.pairs[0]) != int(self._cap_pairs):
            # formhp-mambaneg-1110: a MAP job maps the pairs ABOVE the admission cap (``want`` / the hold: ``range(_cap_pairs, m)``) and nothing moves the cap while it runs. A job that
            # starts anywhere else is a duplicate of one that was read already (7xc5: 330 of them): adding its pairs again made ``mapped_pairs`` 993 for a zone of 3. Named, the
            # counters stay, its booking goes back to the Hauptverteiler (the pages are the ones the first job mapped).
            self.stats["map_duplicates"] = self.stats.get("map_duplicates", 0) + 1
            mib = {c: v * len(job.pairs) for c, v in self.per_pair_mib.items()}
            logger.error("%s MAP DUPLICATE pairs=%s but the admission cap stands at %d pair(s) (mapped %d): the counters stay, %.0f MiB of its booking go back (cause %s)", MARK,
                         list(job.pairs), int(self._cap_pairs), int(self.mapped_pairs), sum(mib.values()), job.cause)
            if self.boss is not None:
                self.boss.seat_return(self.granted, f"map duplicate: {job.cause}", mib=mib)
            return
        m = self._cap_pairs + len(job.pairs)
        # the ids join the free lists FIRST, the admission cap opens with ``granted`` (derived from mapped_pairs) right after
        self.alloc.set_zone_limit(zp.hot_for_pairs(m), zp.a_cap, "hot")
        self.alloc.set_zone_limit(zp.a_cap + m * zp.step * zp.track_per_seat, zp.a_cap + zp.track_ids, "track")
        self.mapped_pairs = self._cap_pairs = m
        self._blocked_n, self._loose = 0, False
        if self.ring is not None:
            if defer_ring:
                self._ring_pending = zp.seats_for_pairs(m)  # inside a RUN: applied at the next call outside it, BEFORE the admission uses the seat
            else:
                self._ring_live(zp.seats_for_pairs(m))  # the arenas are mapped: the ring grows IN PLACE (a device word, no graph re-recorded)
        _WARM["peak"] = max(int(_WARM.get("peak", 0)), int(self.granted))   # formhp-seathold-1110: what CXXWARM's CATCHUP may still reach
        logger.info("%s MAP pair=%s mib=%.1f ms=%.2f seats_granted=%d%s (%s)", MARK, list(job.pairs), job.bytes / _MIB, job.ms, self.granted,
                    f" big_pool_resumed_mib={job.big / _MIB:.1f}" if job.big > 0 else "", job.cause)
        if job.stepped:
            self._hold_release_step("fewer pairs mapped than the room was made for")   # qwen-sitzraum-1223: nothing is held on stock
        self._rest_t = 0.0
        if self._wish_n > self.granted:
            self._rest_t = time.monotonic()   # pd-v100 1223 (``rest_wanted``): the rest of the wish is asked for now, before the surplus event below reads the card
            self.event("seat_rest")
            _wake("seats")
            _ring_seats_bell()
        # formhp-sitze2-1111 B-2 (review): the seat is SERVED -- the surplus accounting hears it exactly once per served map, on the success path only (a MAP FAILED
        # already runs its own give-back above and must not double-notify). The KV-elastic side answers from its own seat figures (``surplus_notify`` remembers the source when
        # the serve blocks, delivers at the KV tick); a runtime without an installed executor stays silent -- the household's next reading covers it. Never raises.
        ex = self._seat_ex()
        if ex is not None and hasattr(ex, "surplus_notify"):
            ex.surplus_notify("seat-served")

    def _host_failure_note(self, exc: BaseException) -> str:
        """formhp-sitze2-1111 live int13b (1): a map that died on the HOST side (the track zone = pinned host NUMA pages, ``cuMemCreate(host NUMA ...)``) is a PHYSICAL failure --
        named as such, counted (``map_failed_host``), nothing more: host RAM is no refusal rule, the seat path does not price it and does not pre-check it; the
        request waits and is asked again at the next event. '' for every other failure (the line stays byte-equal)."""
        text = str(exc)
        if "host NUMA" not in text:
            return ""
        self.stats["map_failed_host"] = self.stats.get("map_failed_host", 0) + 1
        return (f" [physical: the pinned HOST pages of the track zone did not come from the driver (n={self.stats['map_failed_host']}); no VRAM was mapped for this pair "
                f"-- the host side is tried first; host RAM is no refusal rule, only this failure is named]")

    def _unmap_done(self, job: Job, in_run: bool = False) -> None:
        zp = self.zp
        partial = (not job.ok) and job.began
        if job.stranded or (not job.ok and not partial):
            # nothing was unmapped: the pending ids go back on the free list, the admission cap and the ring return to the mapped seats
            self.alloc.zone_unpend()
            self._cap_pairs = job.prev_cap
            if self.ring is not None:
                # The smaller ring's word once more, behind every round, before the ring is whole again. Behind the first one there is nothing left for it to evict, unless that went astray beside a round: it may have
                # left a place's own words empty under a table that names the place. Until here the block was read right where it is; the whole ring would take the place for free and give it to another block.
                self._ring_live(job.seats)
                self._ring_live(zp.seats_for_pairs(self._cap_pairs))
            if job.named:
                self._ring_named(job)
            elif job.stranded:
                self._stranded(job.pairs[0], "a live state held an id of the pair at the end fence (read on the map thread from the fence's snapshot)", job.held)
                if self._compact_cycle:
                    self._compact_cycle = False
                    self.stats["stranded_after_compact"] += 1
                elif self.compact_on and not self._compact_tried:
                    self._compact_hint = True      # formhp-seatcompact-1110: the next tick tries the compaction (an id of a request / tree anchor holds the pair)
            else:
                logger.error("%s UNMAP FAILED before any pair was touched, pairs=%s: %s: %s -- the pairs stay mapped (booked)", MARK, list(job.pairs),
                             type(job.exc).__name__, job.exc)
            return
        if partial:
            # review M7: a pair already (partly) unmapped must NEVER get its ids back -- the pending ids leave the free list for good (the shrink stands); the statecache
            # remembers which ranges still have pages (``part``) and a later grow maps exactly the missing ones
            logger.error("%s UNMAP PARTIAL pairs=%s: %s: %s -- the ids stay withheld (the shrink stands), the pairs' remaining pages are mapped again by the next grow", MARK,
                         list(job.pairs), type(job.exc).__name__, job.exc)
        self.alloc.zone_commit()  # verified free on the map thread: the ids leave the free list (a slice, no read)
        self.mapped_pairs = self._cap_pairs
        if not partial:   # formhp-ledgerlive-1110: the pages are gone -- the ledger takes the booking back (a PARTIAL unmap keeps its pairs booked: pages may remain)
            _ledger_seat("unmap", job.pairs, job.cause)
        mib = {c: v * len(job.pairs) for c, v in self.per_pair_mib.items()}
        if job.big < 0:
            mib[0] = mib.get(0, 0.0) + (-job.big) / _MIB   # the big graph pool went back with the seats above the small pool
        self.stats["returns"] += 1
        self.stats["freed_mib"] += sum(mib.values())
        if self._compact_cycle:      # formhp-seatcompact-1110: the shrink that followed a compaction freed the pair
            self._compact_cycle = False
            self.stats["compact_cycles_freed"] += 1
            self.stats["compact_freed_mib"] += sum(mib.values())
        if self.live <= 1:
            self.freed_low_bs_mib = max(self.freed_low_bs_mib, self.stats["freed_mib"])
        logger.info("%s UNMAP pair=%s mib=%.1f ms=%.2f seats_granted=%d (%s)", MARK, list(job.pairs), job.bytes / _MIB, job.ms,
                    self.granted, job.cause)
        if self.boss is not None and mib:
            try:
                self.boss.seat_return(self.granted, job.cause, mib=mib)
            except Exception as exc:  # noqa: BLE001 -- the seat has gone, whatever that book says: the rest is written all the same
                logger.warning("%s UNMAP pair=%s: the Hauptverteiler's book failed (%s: %s)", MARK, list(job.pairs), type(exc).__name__, exc)
            if not in_run:
                self.boss.redistribute(sorted(mib), "sitz-rueckgabe", returned_mib=mib)
        if in_run:
            self._spread = (mib, int(self._cap_pairs), job.cause)
        else:
            self._hold_release_step(job.cause)   # formhp-seathold-1110
        self.event("seat_return")

    def _ring_named(self, job: Job) -> None:
        """The map thread found blocks at places of the ring whose memory was about to go (:meth:`SeatRing.named_above`), and took nothing away; the next request that ends asks for it again. An error, said once per
        shrink with its number: something put them there past the order of :meth:`_ring_live`."""
        self._compact_cycle = False
        self.stats["ring_named"] = self.stats.get("ring_named", 0) + 1
        logger.error("%s RING-NAMED #%d: the K/V tables still keep %d block(s) at places above the ring for %d seat(s) (%d a layer) behind the end fence: nothing is unmapped, the pairs %s stay (asked again at the next "
                     "request end)", MARK, int(self.stats["ring_named"]), job.named, job.seats, self.ring.pages_for(job.seats), list(job.pairs))

    def _shrink_to(self, m: int, cause: str, force: bool = False) -> Optional[Job]:
        """Scheduler thread, NO DEVICE READ (events and host ints only): take the pairs ``m..cap`` out of use -- the admission cap first, the allocator's pending
        zones (a device re-sort, no read), the ring's device word, the end fence (a stream event), the UNMAP job. The map thread waits for the fence, reads
        ``slot_used`` over the pairs' ids and unmaps -- or reports STRANDED (a live state holds an id; the pending ids go back at the read of the mailbox)."""
        zp = self.zp
        if m > self._cap_pairs or (m == self._cap_pairs and not force):
            return None
        t0 = time.perf_counter()
        keep = self.mapped_pairs
        if self.live > zp.seats_for_pairs(m):
            self._stranded(m, f"{self.live} seats live > {zp.seats_for_pairs(m)} carried by {m} pairs")
            return None
        if not self._rows_free_above(zp.seats_for_pairs(m)):
            self._stranded(m, "a request row above the new seat count is in use (the spec ring / req_to_token pages of that row stay mapped)")
            if self._compact_cycle:
                self._compact_cycle = False
                self.stats["stranded_after_compact"] += 1
            return None
        prev = self._cap_pairs
        self._cap_pairs = m  # nothing new is admitted above it from now on
        # only the ids that have pages NOW (pairs m..mapped) are pending; ids of pairs that were never mapped are already withheld, not on the free list
        limits = {}
        if keep > m:
            limits["hot"] = (zp.hot_for_pairs(m), zp.hot_for_pairs(keep), zp.a_cap)
            if zp.track_ids:
                tw = zp.step * zp.track_per_seat
                limits["track"] = (zp.a_cap + m * tw, zp.a_cap + keep * tw, zp.a_cap + zp.track_ids)
        self.alloc.zone_pend(limits)
        if self.ring is not None:
            self._ring_live(zp.seats_for_pairs(m))  # BEFORE the fence: no resolve queued behind it can reach a chunk the map thread will unmap
        pairs = list(range(m, keep)) + self._loose_pairs()
        # review K2: the held-id snapshot is enqueued on the releasing stream RIGHT BEFORE the fence event; the map thread decides on it
        snap = self.alloc.zone_snapshot(pair_ranges(zp, pairs)) if pairs else None
        fence = self._fence() if self._fence is not None else None
        job = Job("unmap", pairs, max(zp.seats_for_pairs(m), self.live), fence=fence, cause=cause)
        if big_pool() is not None:   # bs32-1110 A3: the Hauptverteiler names the rungs above the new seat count (event: seats / a request ended); they are paused by this job
            job.graph_release = tuple(graph_boss(self.boss).graph_plan_release(job.seats, cause)[0])
        job.snap = snap
        job.prev_cap = prev
        self.inflight = job
        self.stats["churn_ms"] += (time.perf_counter() - t0) * 1e3
        self.mapper.submit(job)
        return job

    def _rows_free_above(self, seats: int) -> bool:
        """Host-known (the request pool's free list is a python list): every request row above ``seats`` (rows ``1..size``, row 0 is the padding row) is free. The
        rows are a second id space beside the GDN slots: a request can hold a low slot id and a high row, and the spec ring / req_to_token pages follow the ROW."""
        rp = self.req_pool
        if rp is None:
            return True
        free = set(int(x) for x in getattr(rp, "free_slots", ()))
        top = int(getattr(rp, "_alloc_size", 0) or (int(getattr(rp, "size", 0)) + 1))
        return all(r in free for r in range(int(seats) + 1, top))

    def _stranded(self, m: int, why: str, held: Optional[Dict[str, List[int]]] = None) -> None:  # m = the pair count that was asked for
        self.stats["stranded"] += 1
        pairs = self.mapped_pairs - m
        self.stats["stranded_mib"] = sum(v * pairs for v in self.per_pair_mib.values())
        # formhp-seatmap-1113: FEATURE-EFFECT ``seat-zone-order`` -- WHO held the pair: a hot id (VRAM state), a TRACK id only (pinned host RAM state: anchor / ping-pong), a request row
        # or a seat count (host facts). Soll: every one against 0 under load.
        if held:
            kind = "stranded_by_hot" if held.get("hot") else ("stranded_by_track" if held.get("track") else "stranded_by_unnamed")
        else:
            kind = "stranded_by_row" if "request row" in why else "stranded_by_seats"
        self.stats[kind] = self.stats.get(kind, 0) + 1
        if held:
            self.stats["stranded_ids"] = held   # the last seen holder view (the map thread's naming; the host-side strandings already name their holder in ``why``)
            why = f"{why} ({_held_names(held)})"
        logger.info("%s STRANDED pairs=%d..%d mib=%.1f: %s (kept mapped; asked again at the next request end)", MARK, m,
                    self.mapped_pairs - 1, self.stats["stranded_mib"], why)

    def _release_verdict(self, why: str, blocked: bool = False, need_seats: Optional[int] = None) -> Optional[Any]:
        """The Hauptverteiler's instruction for the mapped seat pairs (``BOSS.seat_release``): this runtime reports facts only -- the live seats, the pairs they need
        (geometry), the pairs mapped, what a pair holds, whether a live request holds a row / id above that target (host fact, or the map thread's STRANDED), the driver's
        free VRAM at this event -- and carries out the answer. None = no Hauptverteiler: nothing is released."""
        fn = getattr(self.boss, "seat_release", None) if self.boss is not None else None
        if fn is None:
            if not self.__dict__.get("_no_boss_said"):
                self._no_boss_said = True
                logger.warning("%s no Hauptverteiler instruction (seat_release): the mapped seat pairs are held, nothing is released by this runtime's own rule", MARK)
            return None
        from flliper.srt.formhp_vram_haus import SeatReleaseAsk

        need = self.zp.pairs_for(max(1, self.live, int(need_seats) if need_seats is not None else 0))   # need_seats: formhp-zulassung-1109 A2 (running + waiting + chunk)
        free = None
        try:
            free = self._phys_free_mib()
        except Exception:  # noqa: BLE001
            free = None
        blocked = bool(blocked) or not self._rows_free_above(self.zp.seats_for_pairs(need))
        return fn(SeatReleaseAsk(n_live=int(self.live), need_pairs=int(need), mapped_pairs=int(self._cap_pairs), pair_mib=dict(self.per_pair_mib), blocked=blocked,
                                 driver_free_mib=free, why=why))

    def _maybe_compact(self, m: int) -> bool:
        """formhp-seatcompact-1110. Executes the Hauptverteiler's order to compact (``SeatRelease.compact``). Scheduler thread, OUTSIDE a RUN (``tick`` is the round tick),
        at the request-end event: a live request above the target moves down (``formhp_seat_compact.attempt``: gates, device sync, plan, copy + byte compare, commit,
        release); the shrink that follows finds the pair free. Never raises (a refusal is a named line); a breach of the commit propagates (the references are
        half-moved). -> True when something moved."""
        if not self.compact_on or self.sched is None:
            return False
        if self.live > self.zp.seats_for_pairs(m):
            return False
        from flliper.srt import formhp_seat_compact as _sc

        if not _sc.armed():
            return False
        try:
            res = _sc.attempt(self.sched, self, m)
        except _sc.CompactBreach:
            raise
        except Exception as exc:  # noqa: BLE001 -- a planning / survey error is a refusal of this attempt, named
            self.stats["compact_refused"] += 1
            logger.warning("%s REFUSED reason=error %s: %s", _sc.MARK, type(exc).__name__, exc)
            return False
        if res is not None:
            self._compact_cycle = True
            return True
        return False

    def mean_live(self) -> float:
        return self._live_sum / self._live_n if self._live_n else 0.0

    def effect(self) -> Dict[str, float]:
        s = self.stats
        e = {"books": s["books"], "returns": s["returns"], "waits": s["waits"], "stranded": s["stranded"], "map_failed": s["map_failed"],
                "stranded_mib": s["stranded_mib"], "freed_mib": s["freed_mib"],
                # seat_churn_ms: everything a seat change costs -- the scheduler thread's part (allocator zone limit, ring device word, fence, submit) plus the
                # map thread's map / unmap time (the design's ``seat_churn_ms``: when the churn eats the gain, the numbers are on the table)
                "seat_churn_ms": s["churn_ms"] + sum(self.mapper.map_ms) + sum(self.mapper.unmap_ms), "seat_churn_sched_ms": s["churn_ms"],
                "map_ms_p99": _p(self.mapper.map_ms, 0.99), "unmap_ms_p99": _p(self.mapper.unmap_ms, 0.99),
                "mean_live": self.mean_live(), "freed_mib_low_bs": self.freed_low_bs_mib, "granted": float(self.granted),
                "big_pool_mib": (big_pool().mib() if big_pool() is not None else 0.0), "big_pool_mapped": float(1 if (big_pool() is not None and big_pool().mapped()) else 0),
                "big_resumes": float(big_pool().resumes if big_pool() is not None else 0), "big_pauses": float(big_pool().pauses if big_pool() is not None else 0),
                "graph_mapped_mib": float(_account().mapped_mib()) if big_pool() is not None else 0.0,
                "graph_rungs_mapped": float(_account().mapped_rungs()) if big_pool() is not None else 0.0, "graph_live_seats": float(self.live),
                "mapped_pairs": float(self.mapped_pairs),
                "stranded_by_hot": float(s.get("stranded_by_hot", 0)), "stranded_by_track": float(s.get("stranded_by_track", 0)),
                "stranded_by_row": float(s.get("stranded_by_row", 0)), "stranded_by_seats": float(s.get("stranded_by_seats", 0)),
                "stranded_by_unnamed": float(s.get("stranded_by_unnamed", 0)), "ring_named": float(s.get("ring_named", 0)), "map_failed_room": float(s.get("map_failed_room", 0)),
                **_seatmap_extra_effect(),
                "compact_attempts": float(s["compact_attempts"]), "compact_moves": float(s["compact_moves"]), "compact_refused": float(s["compact_refused"]),
                "compact_ms": float(s["compact_ms"]), "compact_freed_mib": float(s["compact_freed_mib"]), "stranded_after_compact": float(s["stranded_after_compact"]),
                "compact_cycles_freed": float(s["compact_cycles_freed"]),
                # formhp-sitze2v-1111: how often a TREE anchor's pin refused the compaction (the per-condition breakdown lives in stats["compact_pinned_by"],
                # every REFUSED line names its own condition); a sum here keeps the FEATURE-EFFECT dict float-only
                "compact_pinned_total": float(sum((s.get("compact_pinned_by") or {}).values())),
                "compact_moves_per_min": (60.0 * s["compact_moves"] / max(1e-9, time.monotonic() - s["compact_t0"])) if s.get("compact_t0") else 0.0}
        # formhp-sitze2w-1111: one float entry per compaction phase (compact_phase_<name>_ms from stats["compact_phase_ms"], the DONE line's phases_ms as sums)
        for k, v in (s.get("compact_phase_ms") or {}).items():
            e["compact_phase_" + str(k) + "_ms"] = float(v)
        return e


def _seatmap_extra_effect() -> Dict[str, float]:
    """formhp-seatmap-1113 v2: the two counters of FEATURE-EFFECT ``seat-zone-order`` that live outside the runtime -- ``hot_overflow_into_zone`` (active draws that ran out of hot ids and landed in
    a seat pair's track zone, the statecache's lagged probes: a SAMPLE, ``hot_overflow_probed`` is its denominator) and ``booked_beyond_waived`` (+ MiB, + the least free left above the floor;
    d_seat_vram.BOOKED_WAIVE). Never raises."""
    out = {"hot_overflow_into_zone": 0.0, "hot_overflow_probed": 0.0, "booked_beyond_waived": 0.0, "booked_waived_post_mib": 0.0, "booked_waived_min_left_mib": -1.0}
    try:
        from flliper.srt import formhp_statecache as _sc

        if _sc._STATE:   # never on an unborn statecache: ``_drain_probes`` writes ``probes`` into the state, which would make an empty state non-empty (``wants_pool`` asks ``if _STATE``)
            _sc._drain_probes()
        c = (_sc._STATE or {}).get("counters") or {}
        out["hot_overflow_into_zone"] = float(c.get("hot_overflow_into_zone", 0))
        out["hot_overflow_probed"] = float(c.get("probed", 0))
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    try:
        from flliper.srt.pdflip import d_seat_vram as _V

        out["booked_beyond_waived"] = float(_V.BOOKED_WAIVE["n"])
        out["booked_waived_post_mib"] = float(_V.BOOKED_WAIVE["post_mib"])
        out["booked_waived_min_left_mib"] = float(_V.BOOKED_WAIVE["min_left_over_floor_mib"])
    except Exception:  # noqa: BLE001
        pass
    return out


def _fe_fold(rt: "SeatRuntime") -> None:
    """FEATURE-EFFECT ``seats-dyn``, folded at the events (a map / unmap ended), never per iteration. Never raises."""
    try:
        from flliper.srt import feature_effect as fe

        e = rt.effect()
        fe.register(FE_NAME, "freed_mib", 0.0, None, cost="one mailbox truth test per scheduler iteration; the map / unmap run on the map thread",
                    physics_src="the VRAM of seats nobody holds goes back to the Hauptverteiler (and the pinned host RAM of their track slots)")
        for k, v in e.items():
            fe.observe(FE_NAME, float(v), key=k)
        # formhp-seatcompact-1110: FEATURE-EFFECT ``seat-compact`` -- moves per minute, freed MiB, STRANDED before / after the compaction
        fe.register("seat-compact", "compact_freed_mib", 0.0, None, cost="one gate test per request end while a row or an id of a doomed pair is held; the move itself runs once per event on the idle device",
                    physics_src="a live request above the seat target moves down, so the pair above it can be unmapped instead of staying STRANDED")
        for k in ("compact_attempts", "compact_moves", "compact_refused", "compact_moves_per_min", "compact_freed_mib", "compact_cycles_freed", "compact_ms",
                  "compact_pinned_total", "stranded", "stranded_mib", "stranded_after_compact"):
            fe.observe("seat-compact", float(e.get(k, 0.0)), key=k)
        for k, v in e.items():     # formhp-sitze2w-1111: the phase sums (compact_phase_<name>_ms) ride along in the seat-compact group
            if k.startswith("compact_phase_"):
                fe.observe("seat-compact", float(v), key=k)
        # formhp-seatmap-1113: FEATURE-EFFECT ``seat-zone-order`` -- the seat pairs' VRAM follows the seats: STRANDED by a track id (the pair's host-RAM ids were drawn first by every
        # snapshot / anchor draw) and MAP FAILED rc=-12 (a seat post refused after the pair had taken the room) against 0 under load; the other strandings (hot id / request row / seat count)
        # ride along, they are the compaction's business
        fe.register("seat-zone-order", "stranded_by_track", 0.0, 0.0, cost="one counter per STRANDED / MAP FAILED event; the draw order is one stable sort of the free list per free / map, as before",
                    physics_src="a seat pair's VRAM goes back as soon as no live state holds a hot id of it; a host-RAM track id outside the zone is as good as one inside it",
                    main_key="stranded_by_track")
        for k in ("stranded_by_track", "stranded_by_hot", "stranded_by_row", "stranded_by_seats", "stranded_by_unnamed", "map_failed_room", "map_failed", "stranded", "stranded_mib",
                  "hot_overflow_into_zone", "hot_overflow_probed", "booked_beyond_waived", "booked_waived_post_mib", "booked_waived_min_left_mib"):
            fe.observe("seat-zone-order", float(e.get(k, 0.0)), key=k)
        # bs32-1110 A3: FEATURE-EFFECT ``seats-bigpool`` -- the MiB of graph rungs that are mapped against the seats that live (the Hauptverteiler maps a rung only when the seats reach it)
        fe.register("seats-bigpool", "graph_mapped_mib", None, 0.0, cost="a dict read per fold; the rungs flip on the map thread at seat jobs",
                    physics_src="each graph rung above bs 8 is mapped only while the seats reach it; the MiB of the rungs above the live seats are free for the experts")
        for k in ("graph_mapped_mib", "graph_rungs_mapped", "graph_live_seats"):
            fe.observe("seats-bigpool", float(e.get(k, 0.0)), key=k)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


# ---------------------------------------------------------------------------------------------------------------------------------
# module state + the entry points of the scheduler / the allocator (all O(1))
# ---------------------------------------------------------------------------------------------------------------------------------
_RT: Optional[SeatRuntime] = None
#: [0] True while the C++ RUN's seat question (``round_run_sched._seat_free_at``) runs ``get_num_allocatable_reqs``: the admission then drains only what is safe inside a RUN (review A3)
IN_RUN = [False]


def runtime() -> Optional[SeatRuntime]:
    return _RT


def install(rt: Optional[SeatRuntime]) -> None:
    global _RT
    _RT = rt
    _GRAPH_ROOM["fn"] = getattr(rt, "make_graph_room", None) if rt is not None else None   # formhp-bigresume-1110: the Hauptverteiler's room maker for a rung's resume


_ENGAGE = {"tried": False, "why": ""}

#: formhp-seathold-1110: the boot's warm phases (FORMHP-CXXWARM) and the seats. ``pending`` = the warm phases still run (the seats are HELD: no per-request shrink),
#: ``over`` = the first foreign rid came, ``peak`` = the most seats granted so far (CXXWARM's CATCHUP skips batch sizes above it)
_WARM: Dict[str, Any] = {"pending": False, "over": False, "peak": 0}


def engaged() -> bool:
    """formhp-cxxwarm8-1110: the seat ladder is engaged in this process (the Hauptverteiler's seat book decides the admission: ``admission_cap``). One read."""
    rt = _RT
    return rt is not None and bool(getattr(rt, "engaged", False))


def _room_ex(name: str, *a: Any) -> Any:
    """nemochonk-1223 (FORMHP-ROOM-VA): a word of the 5090's arena about the room that stands for a prompt (HostKvElastic); None = there is none. Never raises."""
    try:
        import sys as _sys

        ke = _sys.modules.get("flliper.srt.formhp_kv_elastic")
        fn = getattr(ke.installed() if ke is not None else None, name, None)
        return fn(*a) if callable(fn) else None
    except Exception:  # noqa: BLE001 -- the check then stands on the driver's free as before
        return None


#: when the last prompt pass ended (monotonic), until somebody has looked whether the next pair finds its place (:func:`place_look`); 0.0 = looked at
_PLACE_DUE = [0.0]


def place_due() -> bool:
    """One read per round tick while nothing is due."""
    return _PLACE_DUE[0] > 0.0


def place_look(sched: Any, ex: Any) -> None:
    """Once behind every prompt, when its room is with the experts again (at the latest
    :data:`WAIT_NAMED_S` after its last pass) -- does the next seat pair find its pages and the smallest pass behind them, with what a waiting seat can take back by itself (:meth:`SeatRuntime._pool_home`,
    torch's whole free segments)? Never raises."""
    rt = _RT
    try:
        if getattr(sched, "chunked_req", None) is not None:
            return                                                                             # the prompt goes on
        from flliper.srt import formhp_pfpool as _pp

        if _pp.active():
            return
        lent, late = float(int(getattr(ex, "transient", 0) or 0)) / _MIB, time.monotonic() - _PLACE_DUE[0]
        way = SeatRuntime._experts_on_the_way_mib()
        if late < WAIT_NAMED_S and (lent > 0.0 or way > 0.0 or getattr(ex, "_handback", None) is not None):
            return                                                                             # its room is on the way back
        _PLACE_DUE[0] = 0.0
        pair, page = next_pair_mib()
        free = rt._phys_free_mib() if pair > 0.0 else None
        if free is None or rt.inflight is not None:
            return
        pool, cache, floor = float(_pp.kept_free_bytes()) / _MIB, rt._torch_cache_returnable_mib(), rt._phys_floor_mib()
        short = floor + pair + page - (free + pool + cache - way)
        rt.stats["place_looks"] = rt.stats.get("place_looks", 0) + 1
        if short > 0.0:
            rt.stats["place_short"] = rt.stats.get("place_short", 0) + 1
            logger.warning("%s SEAT-PLACE %.0f MiB short %.1f s after a prompt: the next pair takes %.0f MiB and its first pass %.0f over the hard floor %.0f; free %.0f + the prompt's pool %.0f + torch's whole "
                           "segments %.0f - %.0f the experts' rows on the way take; room still lent %.0f -- the next session waits until experts have moved (%d of %d prompts)", MARK, short, late, pair, page,
                           floor, free, pool, cache, way, lent, rt.stats["place_short"], rt.stats["place_looks"])
            if hasattr(rt.boss, "konto_line"):
                rt.boss.konto_line(0, "Platz des nächsten Sitzpaars fehlt nach einem Prompt")
        elif rt.stats["place_looks"] == 1:
            logger.info("%s SEAT-PLACE there after the first prompt: %.0f MiB more than the next pair and its first pass take (looked at behind every prompt, said when it is missing)", MARK, -short)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        from flliper.srt import formhp_swallowed as _sw

        _PLACE_DUE[0] = 0.0
        _sw.note("seat_place_look", exc, "this prompt was not looked at")


def pass_ended() -> None:
    """nemochonk-1223: a prompt's pass is over and its need has left the ledger. A seat that waited for nothing else is asked again now -- no clock, and without a decode no tick would come.
    From any thread; never raises."""
    rt = _RT
    _PLACE_DUE[0] = time.monotonic()
    try:
        t = float(rt.__dict__.get("_pass_wait_t") or 0.0) if rt is not None else 0.0
        if t <= 0.0:
            return
        rt._pass_wait_t = 0.0
        logger.info("%s SEAT-PHYS the pass that kept the seat waiting is over: rung after %.0f ms", MARK, (time.monotonic() - t) * 1e3)
        ring = globals().get("note_rows_cleared")
        ring() if callable(ring) else rt.event("pass_end")
    except Exception as exc:  # noqa: BLE001 -- the seat asks again within a second by itself
        from flliper.srt import formhp_swallowed as _sw

        _sw.note("seat_pass_ended", exc, "the seat asks again within a second")


def next_pass_on() -> bool:
    """``FLLIPER_FORMHP_SEAT_NEXT_PASS`` (:meth:`SeatRuntime._next_page_mib`)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_SEAT_NEXT_PASS.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (a bare unit test): the default
        return True


def reask_s() -> float:
    """``FLLIPER_FORMHP_SEAT_REASK_S``: a refused seat ask is asked again at the latest after so many seconds while a request waits (0 = events only, as before)."""
    try:
        from flliper.srt.environ import envs

        return max(0.0, float(envs.FLLIPER_FORMHP_SEAT_REASK_S.get()))
    except Exception:  # noqa: BLE001 -- env layer not up: the default
        return 1.0


def map_pending_mib() -> float:
    """qwen-sitzraum-1223: the 5090's MiB of the seat pairs a map job in flight was booked for and whose pages the map thread has not laid yet -- free at the driver, taken in the next moment
    (``formhp_chunk_fit`` takes them off a prompt pass's room). 0 without such a job."""
    rt = _RT
    if rt is None and (sp := sys.modules.get("flliper.srt.formhp_seat_pages")) is not None:
        return sp.pending_mib()
    job = rt.inflight if rt is not None else None
    if job is None or job.kind != "map" or job.done_ev.is_set():
        return 0.0
    return float(rt.per_pair_mib.get(0, 0.0)) * len(job.pairs)


def _who_seats() -> Any:
    """What gives a request its seat here: the Qwen's seats, or the pages of single ones (Mistral Large 5: formhp_seat_pages); None = every seat stands for good."""
    sp = None if _RT is not None else sys.modules.get("flliper.srt.formhp_seat_pages")
    return _RT if sp is None else sp.runtime()


def waiter_due() -> bool:
    """A request waits for a seat that was refused, and it is time to ask again (``SeatRuntime.waiter_due``). One attribute read while nobody waits."""
    rt = _who_seats()
    return rt is not None and rt.waiter_due()


def seat_wait_pending() -> bool:
    """A request waits for the end of something that makes it a seat (``SeatRuntime.seat_wait_pending``): the bell rings then."""
    rt = _who_seats()
    return rt is not None and rt.seat_wait_pending()


def read_in_run() -> bool:
    """Beside a C++ RUN: what the page thread has finished takes effect as far as it can there (``SeatRuntime.read_in_run``). -> did it, so that whoever waits for a seat asks again? A few attribute reads while there is nothing."""
    rt = _who_seats()
    if rt is None:
        return False
    IN_RUN[0] = True
    try:
        return rt.read_in_run()
    finally:
        IN_RUN[0] = False


def granted_seats() -> Optional[int]:
    """B5 round 2 (review 1111): the seats GRANTED (mapped) right now — what the admission may really fill.
    None = the seat runtime is not engaged (no ladder in this process), so the caller keeps its stock fallback. Never raises."""
    try:
        rt = _RT
        if rt is None:
            sp = sys.modules.get("flliper.srt.formhp_seat_pages")
            sp = None if sp is None else sp.runtime()
            return None if sp is None else int(sp.open)
        if not bool(getattr(rt, "engaged", False)):
            return None
        return int(rt.granted)
    except Exception:  # noqa: BLE001 -- unreadable: no cap from here
        return None


def warm_pending() -> bool:
    """One dict read: the seats are held for the boot's warm phases."""
    return bool(_WARM["pending"])


def seats_peak() -> int:
    """The most decode seats granted so far in this process (0 = no runtime engaged: unknown)."""
    return int(_WARM.get("peak", 0) or 0)


def _warm_expected(sched: Any) -> bool:
    """The boot will run the warm phases (FLLIPER_FORMHP_CXXWARM on, a drafter whose round engine it warms) and the hold is on (FLLIPER_FORMHP_SEATS_HOLD_WARMUP, default 1).

    qwen-mtp-1224: "a drafter it warms" is ``formhp_cxxwarm.drafter_kind`` -- the one rule the boot stage itself uses. This asked for DFLASH alone: under the MTP drafter the
    phases for 3 .. 8 requests would have met the two seats of the engage, and a batch size without its phase learns live, in Python."""
    if str(os.environ.get("FLLIPER_FORMHP_SEATS_HOLD_WARMUP", "1")).strip().lower() in ("0", "false", "off", "no"):
        return False
    if _WARM.get("over"):
        return False
    try:
        from flliper.srt import formhp_cxxwarm as _cw

        return bool(_cw.enabled()) and _cw.drafter_kind(getattr(sched, "server_args", None)) is not None
    except Exception:  # noqa: BLE001
        return False


def note_request_in(rid: Any) -> None:
    """The scheduler's request intake (``handle_generate_request``): the FIRST rid that is neither a warm phase's nor a health probe's nor the server's warm-up's is the end of the
    warm phases (the HTTP side held every foreign request back until then): it ends the seats' hold, and a hold asked for LATER is never started (``_warm_expected``, review
    N4). One dict read once it has been seen; before that a prefix compare per request (the boot only)."""
    if _WARM["over"]:
        return
    r = str(rid or "")
    if r.startswith(_WARM_RID_PREFIX) or r.startswith("HEALTH_CHECK") or r.startswith("boot-warmup-"):
        return
    was = bool(_WARM["pending"])
    _WARM["pending"], _WARM["over"] = False, True
    _note_hold_breach(r)
    _warm_end(r, was)


def warm_over(who: str) -> None:
    """v100-1225: the warm phases are over, and ``who`` says so in front of the first foreign request (formhp_pool_rebuild's proof, the last thing behind them): the seats shrink to the ones in use now."""
    if _WARM["over"]:
        return
    was = bool(_WARM["pending"])
    _WARM["pending"], _WARM["over"] = False, True
    _warm_end(str(who), was)


def _warm_end(r: str, was: bool) -> None:
    rt = _RT
    if rt is not None and rt._hold_ask:
        rt._hold_ask = False
        logger.warning("%s HOLD warmup NOT held (the warm phases ended before the arena could place it: first foreign rid %s after %d ask(s)) -- the seats follow the demand "
                       "(formhp-seathold-1110)", MARK, r[:40], rt._hold_asks + 1)
    if not was or rt is None or rt._hold_mib <= 0:
        return   # no hold stood (never asked for, not placed, or already given back): nothing to release
    held_s = 0.0 if not rt._hold_t0 else max(0.0, rt.clock() - rt._hold_t0)
    logger.info("%s HOLD warmup released_at=foreign_rid rid=%s held=%.0f MiB held_for_s=%.1f (the warm phases are over: the seats shrink to the ones in use at the next tick, "
                "the arena takes its place back; formhp-seathold-1110)", MARK, r[:40], float(rt._hold_mib), held_s)
    rt._end_flag = True
    rt.event("warm_end")
    _wake("seats")


def _note_hold_breach(rid: str) -> bool:
    """formhp-boothold-1129: the first foreign rid arrived while the scheduler-side recording still RUNS -- the HTTP side's hold was not
    in force (Z1E11 29.11.: a request that entered in the second between the port's opening and the hold; the warm phases lost
    their seats, BOOT FAIL 11 minutes later without a line that named the cause). Named here, once per boot; nothing is decided. True =
    the line was written. Never raises."""
    try:
        from flliper.srt import formhp_cxxrec as _cr

        st = _cr.status()
        if not st.get("go") or st.get("done"):
            return False
        logger.error("%s HOLD warmup BREACH: foreign rid %s reached the scheduler while the warm recording runs (state=%s phase=%s %d/%d) "
                     "-- the HTTP side's hold was not in force; the warm phases lose their held seats and their keys may not be recorded "
                     "(formhp-boothold-1129)", MARK, str(rid)[:40], st.get("state"), st.get("phase") or "-", int(st.get("phase_idx") or 0),
                     int(st.get("phases") or 0))
        return True
    except Exception:  # noqa: BLE001 -- a name, not a decision
        return False


def _engage_due() -> bool:
    """The runtime is built once, after the peer detach (a world of one) and once the state cache has born its zones: one dict read and one flag
    read per iteration until then, nothing afterwards."""
    if _ENGAGE["tried"]:
        return False
    try:
        from flliper.srt import formhp_statecache as sc

        if not sc.zone_state():
            return False
        from flliper.srt.formhp_detach import host_is_detached

        return bool(host_is_detached())
    except Exception:  # noqa: BLE001
        return False


def pending() -> bool:
    """One attribute read + one truth test per scheduler iteration while nothing is pending."""
    rt = _RT
    if rt is None:
        return _engage_due()
    return rt.pending()


def place_ahead_on() -> bool:
    """``FLLIPER_FORMHP_SEAT_AHEAD`` (:func:`next_pair_mib`)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_SEAT_AHEAD.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (a bare unit test): the default
        return False


def next_pair_mib() -> Tuple[float, float]:
    """qwen-1224: ``(the next seat pair's pages, the smallest prompt pass behind it)`` in MiB of the 5090 -- the experts leave both free (``formhp_vram_haus._next_pass_item``). (0.0, 0.0) = every pair is mapped,
    or no seats here.

    qwen-1228: ... or nobody waits for a seat. Until then the place was kept for whoever might come: 702 MiB, five levels of experts, that a server with one seat has. Its own next question needs no seat, a conversation keeps
    the first one for good; what it needs is the next small pass, and that item stays. Who comes second asks, the experts move, the seat opens (:data:`FLLIPER_FORMHP_SEAT_AHEAD` = 1: as before)."""
    rt = _RT
    try:
        if rt is None or not rt.engaged or int(rt._cap_pairs) >= int(rt.zp.pairs) or not (rt.seat_wait_pending() or place_ahead_on()):
            return 0.0, 0.0
        return float(rt.per_pair_mib.get(0, 0.0)), float(rt._next_page_mib())
    except Exception:  # noqa: BLE001 -- unreadable: the item without the pair
        return 0.0, 0.0


def note_rows_cleared() -> None:
    """pd-v100 1223 (called by ``formhp_move_first``): nobody stands any more in the rows somebody asked for. A waiting seat asks again now, a decode RUN that read "full" is asked to end for it; else the
    Hauptverteiler hears it (a give under the 5090's hard line that waited for them, ``rows_cleared``)."""
    rt = _RT
    if rt is not None and rt._blocked_n:
        rt._waiter(0)
        return
    from flliper.srt import formhp_vram_haus as _vh

    _vh.BOSS.rows_cleared()


def note_request_end(req: Any = None) -> None:
    try:  # formhp-hostram-1111 (A-b): the KV host stage's replicated cap-lift event -- BEFORE the runtime check (every rank, a seat runtime or not): one flag write
        from flliper.srt import formhp_hostkv as _hkv

        _hkv.note_request_end()
    except Exception:  # noqa: BLE001 -- the host account's side, never the request's end
        pass
    rt = _RT
    if rt is None:
        return
    rt.note_request_end()
    if req is not None and rt.boss is not None:
        try:  # the seat's lifetime amortizes a victim move's price (rule 3): perf_counter of the scheduler's receive time
            t0 = float(getattr(getattr(req, "time_stats", None), "scheduler_recv_time", 0.0) or 0.0)
            if t0 > 0:
                rt.boss.note_seat_life(time.perf_counter() - t0)
        except Exception:  # noqa: BLE001 -- an instrument feed
            pass


class _MultiFence:
    """The END FENCE over several streams (review K2): the scheduler's current stream AND the forward stream the decode rounds run on -- the fence no longer rests on the
    WAR barrier's implicit ordering. ``synchronize`` waits for every event."""

    def __init__(self, events: Sequence[Any]):
        self.events = list(events)

    def synchronize(self) -> None:
        for e in self.events:
            e.synchronize()


def _stream_fence(sched: Any = None) -> Any:
    """Events on the scheduler's current stream and on every stream that may still read an id's state: ``forward_stream`` (the decode rounds), ``spill_stream`` (the second
    forward of the KVSO decouple), the HiCache controller's ``write_stream`` / ``load_stream`` (the Mamba host backup, review D5). The pdconc side is covered by the snapshot at the
    fence: an id it holds is held in ``slot_used``. None without CUDA (tests / CPU)."""
    cu = _cuda()
    if cu is None:
        return None
    evs = []
    ev = cu.Event()
    ev.record()
    evs.append(ev)
    streams = []
    if sched is not None:
        cc = getattr(getattr(sched, "tree_cache", None), "cache_controller", None)
        for owner, names in ((sched, ("forward_stream", "spill_stream")), (cc, ("write_stream", "load_stream"))):  # review D5: the HiCache write / load and the spill stream too
            for n in names:
                st = getattr(owner, n, None) if owner is not None else None
                if st is not None and all(st is not x for x in streams):
                    streams.append(st)
    from flliper.srt.speculative.formhp_round_record import beside_streams  # qwen-v100-1223: the rounds' fold of the GDN states writes on a stream of its own

    streams.extend(beside_streams())
    for st in streams:
        e = cu.Event()
        e.record(st)
        evs.append(e)
    return _MultiFence(evs)


def _ring_seats_bell() -> None:
    """formhp-zulassung-1109 F2 (zulassung-freie-sitze-1109.md D2): a seat MAP job ended (the map thread) -- the landing bell of a RUN that read its seats as full while this map was in
    flight asks the RUN's end (``formhp_round_run_sched.note_landing("seats")``: the engine's boundary word, one atomic; the pass then drains the map and seats the head). The cascade
    wake of the job (``_wake``) is not a RUN event: the engine's poller does not hold that fd, and a RUN that read 'full' waited for the 30 s hard limit or a foreign event. Module
    lookup, no import; never raises; one dict read when nothing is armed."""
    try:
        import sys as _sys

        m = _sys.modules.get("flliper.srt.speculative.formhp_round_run_sched")
        if m is not None:
            m.note_landing("seats")
    except Exception:  # noqa: BLE001 -- the RUN ends by its grant / the next event as before
        pass


def _clear_seats_mark() -> None:
    """formhp-zulassung-1109 A1: the scheduler pass drained a finished map -- the 'ended, no pass read it' mark of ``formhp_round_run_sched._LAND_SEATS`` is spent. Module lookup, never raises."""
    try:
        import sys as _sys

        m = _sys.modules.get("flliper.srt.speculative.formhp_round_run_sched")
        if m is not None:
            m._LAND_SEATS["rung"] = False
    except Exception:  # noqa: BLE001
        pass


def _wake(kind: str) -> None:
    try:
        from flliper.srt.layers.moe import formhp_cascade_wake as fcw

        fcw.notify(kind)
    except Exception:  # noqa: BLE001 -- the next iteration reads the mailbox anyway
        pass


def build_host(sched: Any, *, driver: Any = None, executor: Optional[Callable[[], Any]] = None, tms: Any = None, zero: Any = None,
               fence: Any = None) -> Optional[SeatRuntime]:
    """Build the host's seat runtime from the born state cache zones (``formhp_statecache.zone_state``): the zone plan, the span-mapped posts
    (spec ring, req_to_token), the map thread's ops, the booked MiB per pair. None (named) when no zone was born."""
    from flliper.srt import formhp_statecache as sc

    st, z = sc.engaged(), sc.zone_state()
    if not st or not z or st.get("allocator") is None:
        _ENGAGE["why"] = "no zone born / state cache not engaged"
        return None
    hot, trk = z["zones"].get("hot"), z["zones"].get("track")
    step = int(z["step"])
    pairs = len(hot["pairs"]) if hot else 0
    if pairs <= 0:
        _ENGAGE["why"] = "no hot zone"
        return None
    tps = (int(trk["ids"]) // (pairs * step)) if trk else 0
    spare = sc.spare_slots()
    mrr = int(getattr(getattr(sched, "server_args", None), "max_running_requests", 0) or 0)
    cap_seats = int(z["cap"]) - spare
    if mrr > 0:
        cap_seats = min(cap_seats, mrr)   # review N2: the pair rounding may add ids above the launch's cap; the cap is the launch's
    zp = ZonePlan(cap_seats, spare, step, int(z["floor"]), int(z["cap"]), tps)
    alloc, pool = st["allocator"], st["pool"]
    req_pool = getattr(sched, "req_to_token_pool", None)
    if tms is None:
        try:
            from flliper.srt.pdflip import d_seat_vram as V

            tms = V.tms()
        except Exception:  # noqa: BLE001
            tms = None
    posts, own = None, None
    if sc.one_piece() is not None:
        from flliper.srt import formhp_one_piece as _one

        own = _one.rows()
    has_tms = tms is not None and getattr(tms, "available", False)
    if (has_tms or own is not None) and req_pool is not None:
        posts = SeatPosts(tms if has_tms else None, int(st["granule"]), zp.cap_seats, zero=zero if own is not None else None, own=own)
        mc = getattr(getattr(req_pool, "mamba_pool", None), "mamba_cache", None)
        for name in ("replayssm_d", "replayssm_k", "replayssm_g", "replayssm_rawv", "replayssm_rawk") if own is None else ():
            t = getattr(mc, name, None)
            if t is not None and getattr(t, "dim", lambda: 0)() >= 2:
                posts.add_slots(f"spec:{name}", t, int(t.shape[0]), int(t.shape[1]),
                                int(t[0, 0].numel()) * int(t.element_size()))
        r2t = getattr(req_pool, "req_to_token", None)
        if r2t is not None:
            posts.add_rows("req_to_token", r2t, int(r2t.shape[0]), int(r2t[0].numel()) * int(r2t.element_size()))
        if posts.unmanaged:
            logger.info("%s: not saver allocations (their pages stay booked, named): %s", MARK, ", ".join(posts.unmanaged))
            for line in posts.unmanaged_where():   # formhp-bs16fix-b3-1113: where they live (an interior pointer of a post's allocation = its slack, kept mapped)
                logger.info("%s %s", MARK, line)
        if not posts.posts and own is None:
            posts = None
    hot_bytes = sum(ln for rs in hot["pairs"][:1] for _o, ln in rs)
    post_pair = 0.0
    if posts is not None:
        post_pair = (posts.bytes_at(zp.cap_seats) - posts.bytes_at(zp.seats_for_pairs(pairs - 1))) / _MIB
    ring = None
    if _RING["streams"] and len(_RING["arenas"]) == 2 * len(_RING["streams"]):  # stage 2b: the KV ring's arenas were born as PrefixArenas
        ring = SeatRing(_RING["streams"], _RING["arenas"], int(_RING.get("nq", 8)), int(_RING.get("cap", 2051)), zero=zero if zero is not None else _zero_range)
    ring_pair = ring.per_seat_mib(zp.seats_for_pairs(pairs - 1), zp.cap_seats) if ring is not None else 0.0
    per_pair = {0: hot_bytes / _MIB + post_pair + ring_pair}
    zero_fn = zero if zero is not None else _zero_range
    ops = StateCacheOps(zp, driver=driver, posts=posts, zero=zero_fn, alloc=alloc)
    ops.ring = ring
    mapper = SeatMapper(ops, executor, notify=_wake)
    boss = None
    try:
        from flliper.srt.formhp_vram_haus import BOSS as boss
    except Exception:  # noqa: BLE001
        boss = None
    rt = SeatRuntime(zp, alloc, mapper, per_pair_mib=per_pair, boss=boss, base=base_seats(), req_pool=req_pool,
                     fence=fence if fence is not None else (lambda: _stream_fence(sched)))
    rt.ring = ring
    rt.sched = sched
    from flliper.srt import formhp_seat_compact as _scp

    rt.compact_on = _scp.armed()
    m0 = 0
    while m0 < len(hot["mapped"]) and hot["mapped"][m0]:
        m0 += 1
    rt.mapped_pairs = rt._cap_pairs = m0  # the zones are born unmapped: 0 pairs (a zone born mapped, as in older tests, starts at the cap)
    rt.per_seat_parts = {"ssm": hot_bytes / _MIB / step, "spec_r2t": post_pair / step, "ring": ring_pair / step,
                         "track_host": ((sum(ln for rs in trk["pairs"][:1] for _o, ln in rs) / _MIB) / step) if trk else 0.0}
    rt.host_mib_per_pair = (sum(ln for rs in trk["pairs"][:1] for _o, ln in rs) / _MIB) if trk else 0.0
    alloc.set_seat_lowest(True)
    if req_pool is not None and hasattr(req_pool, "set_seat_lowest"):
        req_pool.set_seat_lowest(True)
    if boss is not None:
        boss.seat_tpb = int(getattr(getattr(sched, "server_args", None), "speculative_num_draft_tokens", 0) or 8)
        rt.tpb = boss.seat_tpb
        boss.seat_waiters.append(rt._waiter)
        boss.seat_event_cb = rt.event
        # formhp-sitze2-1111 part 1: the household reads WHETHER a seat waits through ``Hauptverteiler.seat_waiting``, which answers from ``seat_waiting_fn`` -- without this
        # wiring the boss never sees a waiting seat (his default None means "keiner wartet"). The bound predicate is the runtime's own ``seat_wait_pending``.
        boss.seat_waiting_fn = rt.seat_wait_pending
    return rt


def _fence_zero_stream() -> bool:
    """formhp-zerofence-1111: wait until every kernel this thread queued on its current stream (the ``_zero_range`` fills of freshly mapped pairs) has run.
    ``cuMemUnmap`` / ``cuMemRelease`` are NOT stream-ordered: a pair whose zero kernels are still queued must not be unmapped before this returns True.
    No CUDA context in this process (the test seam ``_cuda``) = nothing queued = True. False = the wait itself failed (a sticky error): the caller must
    leave the pages mapped -- an unmap after a failed wait is the MMU fault this fence exists to prevent."""
    cu = _cuda()
    if cu is None:
        return True
    try:
        cu.current_stream().synchronize()
        return True
    except Exception as exc:  # noqa: BLE001 -- named; the caller keeps the pages
        logger.error("%s ZERO-FENCE: waiting for the queued zero kernels failed (%s: %s) -- the pages stay mapped (an unmap now would fault them)", MARK,
                     type(exc).__name__, exc)
        return False


def _zero_range(ptr: int, nbytes: int) -> None:
    """Zero a freshly mapped range on the map thread's stream (the SSM page of a new id starts at zero, like the birth's ``zero_()``)."""
    try:
        import torch

        from flliper.srt.formhp_statecache import _CudaArray

        torch.as_tensor(_CudaArray(ptr, nbytes, None), device=torch.device("cuda")).zero_()
    except Exception as exc:  # noqa: BLE001 -- a page the zero fails on is a named map failure (the job raises)
        raise RuntimeError(f"{MARK}: zeroing {nbytes >> 20} MiB at {ptr:#x} failed: {type(exc).__name__}: {exc}") from exc


@contextlib.contextmanager
def capture_window(driver: Any = None, zero: Any = None):
    """The boot's graph capture (``decode_cuda_graph_runner.capture``): the growth zones are born UNMAPPED, but the capture's warm-up forwards may index any hot id,
    so their pairs are mapped FOR THE CAPTURE and given back directly after it (a line each way: MiB, ms). No seat is running at the boot's capture; a pair a
    seat job owns right now (the runtime's job in flight) is left alone. Never raises into the capture: a map that fails is named and the capture goes on."""
    from flliper.srt import formhp_statecache as sc

    z = sc.zone_state()
    rt = _RT
    # formhp-ledgerlive-1110: the first physical event of the boot -- the credit the ledger took at its arm stands only if the zones are really born unmapped and the ring prefix-mapped
    _ledger_seat_verify(z is not None, bool(_RING["arenas"]), "graph capture window")
    if z is None or not armed() or (rt is not None and rt.inflight is not None):
        yield
        return
    mapped_here: List[Tuple[str, int]] = []
    t0 = time.perf_counter()
    nbytes = 0
    _ledger_capture(sum(1 for m in (z["zones"].get("hot") or {}).get("mapped", ()) if not m))   # formhp-ledgerlive-1110: booked BEFORE the pages exist, dropped after the release
    try:
        for name, zn in z["zones"].items():
            if zn.get("elastic"):
                continue   # formhp-ankerzone-1130 (431): the anchor zone's unpinned ids are withheld from every draw -- no capture can index them
            for p, m in enumerate(zn["mapped"]):
                if not m:
                    nbytes += sc.zone_map(name, p, driver=driver, zero=zero if zero is not None else _zero_range)
                    mapped_here.append((name, p))
    except Exception as exc:  # noqa: BLE001 -- review N1: a capture on unmapped ids would fault the card; release what was mapped, name it, and stop the boot's capture hard
        logger.error("%s CAPTURE-MAP failed after %d pair(s): %s: %s -- the graph capture is stopped (it would touch unmapped ids)", MARK, len(mapped_here), type(exc).__name__, exc)
        if _fence_zero_stream():   # formhp-zerofence-1111: the pairs' zero kernels run before their pages go
            for name, p in reversed(mapped_here):
                try:
                    sc.zone_unmap(name, p, driver=driver)
                except Exception:  # noqa: BLE001
                    pass
        _ledger_capture(0)
        raise
    if mapped_here:
        logger.info("%s CAPTURE-MAP %d pair range(s) %.1f MiB mapped for the graph capture in %.1f ms (the zones are born unmapped; released right after the capture)",
                    MARK, len(mapped_here), nbytes / _MIB, (time.perf_counter() - t0) * 1e3)
    try:
        yield
    finally:
        t1 = time.perf_counter()
        try:  # review N1: the capture's last replays / warm-ups are done before the pages go (cheap at the boot)
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        # review D6: the boot's capture ran resolves on the floor ring (live word = the floor seats' pages): the overflow counter they may have set is sticky and would mark
        # every later KVSTREAM line -- reset every layer stream (boot only, nothing runs; the live word survives a reset)
        for st in list(_RING["streams"]):
            try:
                st.reset(force=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s CAPTURE-RESET of a ring stream failed: %s: %s", MARK, type(exc).__name__, exc)
        freed = 0
        for name, p in reversed(mapped_here):
            try:
                freed += sc.zone_unmap(name, p, driver=driver)
            except Exception as exc:  # noqa: BLE001
                logger.error("%s CAPTURE-RELEASE of %s pair %d failed: %s: %s", MARK, name, p, type(exc).__name__, exc)
        _ledger_capture(0)   # formhp-ledgerlive-1110: the pages are gone (or named above): the capture scope ends
        if mapped_here:
            logger.info("%s CAPTURE-RELEASE %.1f MiB given back after the graph capture in %.1f ms", MARK, freed / _MIB, (time.perf_counter() - t1) * 1e3)


class SeatScopeRefused(RuntimeError):
    """formhp-cxxrec-1111: the Hauptverteiler did not grant the seats a scope asked for."""


@contextlib.contextmanager
def seat_scope(sched: Any, n: int, why: str = "", timeout_s: float = 120.0):
    """A seat range for the in-scheduler C++ recorder (formhp-cxxrec): books ``n`` seats the way an admission would -- through ``rt.want`` and thereby through the
    Hauptverteiler's ``seat_book``, never past him -- and waits until they are really mapped. The wait is a FRIST, not a Takt: ``drain`` and ``flush_barrier`` with the rest of
    the budget decide, a short sleep sits only between two drain attempts (``flush_barrier`` returns at its timeout and names the job, it does not raise -- the budget is
    judged here). Before the ask: ``rt._warm_sched = sched`` (like ``admission_cap``, so the Hauptverteiler's ``_ask`` sees the CXXWARM hold). Without a runtime (``_RT`` None
    or not engaged) nothing is booked and the scope yields None. Refused = named BEFORE the yield (``SeatScopeRefused``). Leaving the scope gives NOTHING back by hand -- the
    seats shrink at the existing request end (``scheduler_tick`` -> ``rt.tick(live, need)``); that is intended: no second release path, no change to the tick."""
    rt = _RT
    if rt is None or not rt.engaged:
        yield None
        return
    rt._warm_sched = sched   # formhp-seatexplore-1110: like ``admission_cap`` -- one attribute write, read by ``_ask`` at a seat event
    logger.info("%s SCOPE n=%d granted=%d why=%s", MARK, int(n), rt.granted, why)   # the ONE scope line, at entry
    rt.want(int(n))
    deadline = time.monotonic() + float(timeout_s)
    while rt.granted < int(n):
        rt.drain()   # host work only: read the map thread's finished jobs, the granted seats rise
        if rt.granted >= int(n):
            break
        left = deadline - time.monotonic()
        if left <= 0.0:
            break
        rt.flush_barrier(timeout_s=left)   # wait for the job in flight up to the rest of the budget; returns at its timeout (named there, never raised)
        time.sleep(0.01)   # ONLY between two drain attempts; the pause is the Frist's remainder, not a clock loop
    if rt.granted < int(n):
        raise SeatScopeRefused(f"seats: wanted {n}, granted {rt.granted} ({why})")
    yield rt.granted


def plan_allows(sa: Any, seats: int) -> Tuple[bool, str]:
    """Review K4: decided at the PLAN (``formhp_gdn_state.post_from_server_args``) -- may the growth zones be born unmapped for this launch? Only when the engage will
    succeed on the boot's graph ladder (``buckets_ok``); else the pool is born whole, as before, and the reason is named."""
    try:
        from flliper.srt.formhp_detach import detach_requested

        if not detach_requested():  # review A2: without the peer detach the runtime never engages -- no zones are planned (the pool is born whole)
            return False, "the peer detach is not requested (FLLIPER_FORMHP_PEER_DETACH=0): the seats would never engage"
    except Exception:  # noqa: BLE001 -- detach module unavailable (bare unit test): no veto from here
        pass
    from flliper.srt.formhp_rows import capture_bs_given

    raw = capture_bs_given(sa)
    if not raw:
        return True, "no ladder given (1..N)"
    return buckets_ok(raw, int(seats))


def map_all_zones(why: str, driver: Any = None) -> int:
    """Review K4/A1/A2/R1 (the honest fallback): the zones were born UNMAPPED and their ids are withheld from the allocators; the KV ring's arenas were born with the floor
    seats' chunks only and its live size set to them; the span posts may be trimmed; the big graph pool may be paused. A path that does not engage must give the pool its OLD
    state: every zone pair mapped, every arena chunk mapped, the posts whole, the big pool resumed -- and ONLY THEN every id drawable (host AND peers: ``undeclare_zones``) and the
    live ring size cleared (n_slots). The release of the ids and of the ring word happens strictly after every mapping succeeded; if ANY part fails nothing is released, the part is named
    and ``SeatsFallbackFailed`` is raised (a hard stop: ids drawable on unmapped pages are an Xid, a floor ring masks KV). Runs ONCE on the scheduler thread (a boot-time cost,
    named: MiB, ms). -> bytes mapped."""
    from flliper.srt import formhp_statecache as sc

    t0 = time.perf_counter()
    total, failed = 0, []
    rt = _RT
    if rt is not None and rt.inflight is not None:  # a job in flight (the engage raised after its submit): never map beside the map thread
        if not rt.inflight.done_ev.wait(30.0):  # review R2: the timeout is a failure, not a go-ahead
            msg = f"{MARK} FALLBACK ({why}): the map job {rt.inflight.kind} did not end within 30 s -- mapping beside the map thread is unsafe"
            logger.error("%s", msg)
            raise SeatsFallbackFailed(msg)
        rt.drain()
    z = sc.zone_state()
    ops = getattr(getattr(rt, "mapper", None), "ops", None)
    posts = getattr(ops, "posts", None)
    if (z is None and not sc._DECLARED and (not _RING["arenas"] or _RING.get("pages_of") is not None) and big_pool() is None and posts is None):       # (a ring of :func:`ring_by` was born whole, and is somebody else's)
        _ledger_seat_verify(False, False, f"{why}: the seats were never planned on this rank")   # formhp-ledgerlive-1110: no credit for a pool that is whole
        return 0  # the seats were never planned on this rank: nothing to restore, nothing to say
    if z is not None and sc.engaged():
        for name, zn in z["zones"].items():
            for p in range(len(zn["pairs"])):
                try:
                    total += sc.zone_map(name, p, driver=driver, zero=_zero_range)
                except Exception as exc:  # noqa: BLE001
                    failed.append(f"{name}[{p}]: {type(exc).__name__}: {exc}")
    ring_mib = 0.0
    for a in list(_RING["arenas"]):
        try:
            ring_mib += a.map_to(a.rows, _zero_range) / _MIB
        except Exception as exc:  # noqa: BLE001
            failed.append(f"ring arena: {type(exc).__name__}: {exc}")
    if posts is not None:
        try:
            posts.apply(rt.zp.cap_seats)
        except Exception as exc:  # noqa: BLE001
            failed.append(f"posts: {type(exc).__name__}: {exc}")
    bp = big_pool()
    if bp is not None and bp.any_paused():
        try:
            bp.execute([sz for sz, r in bp.rungs.items() if r.state == "paused"], (), live=rt.zp.cap_seats)
        except Exception as exc:  # noqa: BLE001
            failed.append(f"big graph pool: {type(exc).__name__}: {exc}")
    if failed:
        msg = (f"{MARK} FALLBACK ({why}): restoring the old state FAILED for {len(failed)} part(s): {'; '.join(failed[:4])} -- NOTHING is released (the zones' ids stay withheld, "
               "the ring word stays at the floor): the process stops here, named (ids drawable on unmapped pages would be an Xid)")
        logger.error("%s", msg)
        raise SeatsFallbackFailed(msg)
    # every mapping stands: NOW the ids become drawable and the ring word covers the whole ring
    _ledger_seat("sync", range(len(z["zones"]["hot"]["pairs"])) if (z is not None and z.get("zones", {}).get("hot")) else (), f"fallback ({why}): every pair mapped again")  # formhp-ledgerlive-1110: the old all-mapped state, booked whole
    n_alloc = sc.undeclare_zones()
    for st in list(_RING["streams"]):
        st.set_live_slots(0)
    ms = (time.perf_counter() - t0) * 1e3
    logger.info("%s FALLBACK (%s): seats not engaged -- all growth-zone pairs mapped again (%.1f MiB), KV ring arenas whole (%.1f MiB mapped), posts whole, big graph pool %s, "
                "THEN ids released on %d allocator(s) and live ring = n_slots; %.1f ms (the old all-mapped state; once, at the boot)",
                MARK, why, total / _MIB, ring_mib, "resumed" if bp is not None else "-", n_alloc, ms)
    _ENGAGE["tried"] = True
    return total


def _graph_buckets(sched: Any) -> Optional[List[int]]:
    """The decode graph batch sizes of this boot (``cuda_graph_bs`` of the server args, else the stock 1..max_running_requests), None = unknown."""
    sa = getattr(sched, "server_args", None)
    from flliper.srt.formhp_rows import capture_bs_given

    return capture_bs_given(sa)


def try_engage(sched: Any, **kw: Any) -> Optional[SeatRuntime]:
    """Once (after the detach): build the runtime and release the boot's cap down to the seats in use. Never raises. ``kw`` = ``build_host``'s test seams. EVERY exit that does
    not engage maps the growth zones again (``map_all_zones``, review K4) -- the zones are born unmapped, so "not engaged" must restore the old state, truthfully logged."""
    _ENGAGE["tried"] = True
    driver = kw.get("driver")
    try:
        rt = build_host(sched, **kw)
        if rt is None:
            logger.info("%s: not engaged (%s)", MARK, _ENGAGE["why"])
            map_all_zones(_ENGAGE["why"], driver)
            return None
        bl = _graph_buckets(sched)
        if bl:
            ok, why = buckets_ok(bl, rt.zp.cap_seats)
            if not ok:
                logger.warning("%s: not engaged (%s)", MARK, why)
                map_all_zones(why, driver)
                return None
            logger.info("%s: graph ladder %s accepted: %s", MARK, sorted(bl), why)
            install_buckets(bl)
        install(rt)
        if _warm_expected(sched):
            _WARM["pending"] = True   # formhp-seathold-1110: the engage holds the seats for the warm phases (``SeatRuntime._warm_hold``)
        (logger.warning if clamps_missed(rt) else logger.info)("%s", clamps_line(rt, bl))   # review A6: a missed seat target (legacy / low V100 cap) is a WARN
        rt.engage(_live_count(sched))
        return rt
    except SeatsFallbackFailed:
        raise  # review R1: a failed fallback is a hard, named stop -- never swallowed here
    except Exception as exc:  # noqa: BLE001 -- the old state: all zones mapped
        _WARM["pending"] = False
        logger.warning("%s: engage failed (%s: %s)", MARK, type(exc).__name__, exc)
        # review D5: BEFORE the runtime is dropped, so a job in flight (the engage raised after its submit) is awaited first; SeatsFallbackFailed passes (R1)
        map_all_zones(f"engage failed: {type(exc).__name__}", driver)
        install(None)
        return None


def clamps_missed(rt: Any) -> bool:
    """formhp-sitze16-1110 (review A6): does a registered V100 hold the seats below the target (a cap under the seat count) or run the LEGACY rows (it reported none)? Never raises."""
    try:
        from flliper.srt import formhp_vram_haus as _vh

        rows = _vh.v100_max_rows()
        return bool(_vh.v100_legacy_cards()) or (rows is not None and rows // max(1, int(rt.tpb)) < int(rt.zp.cap_seats))
    except Exception:  # noqa: BLE001
        return False


def clamps_line(rt: Any, buckets: Optional[Sequence[int]]) -> str:
    """formhp-sitze16-1110: the ON line of the dynamic seats above bs8 -- every clamp that decides whether bs9..16 (..32) run, with its value, in ONE line: the seat count, the host's
    graph ladder and the bs that replay a padded larger bucket, the padding mask (wired + on), THE row cap (``formhp_rows.DOOR_ADAPTER_MAX_ROWS``, from which the V100's
    ``DECODE_WORK_MAX_TOKENS`` / ``MAX_DECODE_BUCKET`` / ``ROUTE_MAX_LANES`` are derived), the V100 profile (dense rows, the cap the registered V100 seats REPORT, the seat limit that
    gives) and the big graph pool. Never raises."""
    try:
        from flliper.srt import formhp_rows as _fr
        from flliper.srt import formhp_vram_haus as _vh

        cap, tpb = int(rt.zp.cap_seats), int(rt.tpb)
        bl = sorted({int(b) for b in (buckets or ()) if int(b) > 0})
        gaps = ladder_gaps(bl, cap) if bl else []
        v100_rows = _vh.v100_max_rows()
        legacy = _vh.v100_legacy_cards()
        rows_txt = "no V100" if v100_rows is None else (f"{v100_rows}(LEGACY: peer card(s) {list(legacy)} reported none)" if legacy else f"{v100_rows}(reported)")
        lim = v100_rows // max(1, tpb) if v100_rows is not None else None
        bp = big_pool()
        return (f"{MARK} SITZE16 ON: seats={cap} tokens_per_bs={tpb} rows={cap * tpb} ladder={bl or 'every bs 1..cap'} padded_bs={gaps} "
                f"mask(wired={MASK_WIRED} on={padding_mask_on()}) row_cap={_fr.DOOR_ADAPTER_MAX_ROWS} "
                f"v100(dense_rows={_fr.V100_DENSE_ROWS} reported_rows={rows_txt} seat_limit={lim if lim is not None else '-'} "
                f"legacy_rows={_fr.V100_LEGACY_MAX_ROWS}) big_pool={'on small=' + str(small_bs()) + ' rungs=' + bp.describe() if bp is not None else 'off'}")
    except Exception as exc:  # noqa: BLE001 -- an instrument, never a reason to stop
        return f"{MARK} SITZE16 ON: (line failed: {type(exc).__name__}: {exc})"


def _live_count(sched: Any) -> int:
    """The requests that sit: those that run, those of the prompt pass that join them at this iteration, and the one whose prompt is half read. A short prompt that was read between the pieces of a long one, or beside a piece,
    comes out of such a pass while the long one is still half read: it is neither running yet nor waiting any more, and counts all the same."""
    try:
        reqs = list(getattr(getattr(sched, "running_batch", None), "reqs", None) or ())
    except Exception:  # noqa: BLE001
        reqs = []
    lb = getattr(sched, "last_batch", None)
    try:
        if lb is not None and getattr(lb, "forward_mode", None) is not None and lb.forward_mode.is_extend():
            reqs += [r for r in lb.reqs if not any(r is x for x in reqs)]
    except Exception:  # noqa: BLE001
        pass
    half = getattr(sched, "chunked_req", None)
    return len(reqs) + int(half is not None and not any(half is x for x in reqs))


def scheduler_tick(sched: Any) -> None:
    rt = _RT
    if rt is None:
        if _engage_due():
            try_engage(sched)
        return
    # formhp-zulassung-1109 A2: the request-end shrink keeps the seats the WAITING heads want (running + waiting + chunk, as ``admission_cap`` asks) -- since F1 the RUN end takes the
    # finished rows out of the running batch BEFORE this tick, ``live`` alone fell below the heads' ask and the shrink (an UNMAP in flight, the cap lowered first) refused the head
    # F1 had freed the seat for. At the existing request_end event; nothing new runs.
    live = _live_count(sched)
    try:
        from flliper.srt.formhp_scheduler_hooks import reads_next

        waiting = len(reads_next(sched))
    except Exception:  # noqa: BLE001
        waiting = 0
    rt.tick(live, need=live + waiting)    # ``_live_count`` already counts the chunked request (the admission's ``chunk``)


#: formhp-cxxwarm ``RID_PREFIX`` (the module lives in the HTTP server's process; the scheduler process sees the phases only through their rids)
_WARM_RID_PREFIX = "formhp-cxxwarm-"


def warm_hold(sched: Any) -> bool:
    """formhp-seatexplore-1110: the CXXWARM-HOLD, seen from the scheduler process. While the warm phases run, the HTTP side holds every foreign request back
    (``formhp_cxxwarm.hold_foreign``), so a scheduler whose running, chunked and waiting requests are ALL warm phases' (rid ``formhp-cxxwarm-*``, at least one) is
    inside the HOLD; one foreign request (the HOLD is over, or a health probe's batch mate does not count: HEALTH_CHECK rids are ignored) ends it. O(seats + waiting);
    called from ``SeatRuntime._ask`` at a seat event only. Unreadable = False (the rule as before)."""
    if sched is None:
        return False
    try:
        rb = getattr(sched, "running_batch", None)
        reqs = list(getattr(rb, "reqs", None) or ()) + list(getattr(sched, "waiting_queue", None) or ())
        cr = getattr(sched, "chunked_req", None)
        if cr is not None:
            reqs.append(cr)
        if not reqs:
            return False
        from flliper.srt.constants import HEALTH_CHECK_RID_PREFIX as _hc

        seen = False
        for r in reqs:
            rid = str(getattr(r, "rid", "") or "")
            if rid.startswith(_hc):
                continue
            if not rid.startswith(_WARM_RID_PREFIX):
                return False
            seen = True
        return seen
    except Exception:  # noqa: BLE001 -- unreadable: no HOLD, the seat waits for its measurement as before
        return False


def pass_wait_ms() -> float:
    """``FLLIPER_FORMHP_SEATS_PASS_WAIT_MS`` (default 500; 0 = never): the longest a prefill pass waits for the pages of a seat (:func:`wait_for_map`)."""
    try:
        return max(0.0, float(str(os.environ.get("FLLIPER_FORMHP_SEATS_PASS_WAIT_MS", "") or "500").strip()))
    except ValueError:
        return 500.0


def wait_for_map() -> float:
    """qwen-ruecknahme-1223 (SCHEDULER_RULES R2: a short request prefills at once). The caller plans a pass of a long prompt that is half read, and a request asked for a
    seat whose pages the map thread puts in place RIGHT NOW: the pass would go without it, the next one is a whole wide pass away (device 23.12.: mapped in 139 ms and 176 ms,
    admitted 1.9 and 1.6 s later). Nobody decodes while a prompt is read, so the planner waits for the map thread's end event -- once per job, at most :func:`pass_wait_ms` -- and
    reads its result as every admission does. -> ms waited (0 = nothing is being mapped). Scheduler thread, outside a C++ RUN."""
    rt = _RT
    if rt is None or not rt.engaged or IN_RUN[0] or getattr(rt, "_asking", False):
        return 0.0
    job, bound = rt.inflight, pass_wait_ms()
    if job is None or job.kind != "map" or bound <= 0.0 or getattr(rt, "_pass_waited", None) is job:
        return 0.0
    rt._pass_waited = job
    t0 = time.perf_counter()
    done = job.done_ev.wait(bound / 1e3)
    rt.drain()
    ms = (time.perf_counter() - t0) * 1e3
    rt.stats["pass_waits"] = rt.stats.get("pass_waits", 0) + 1
    logger.info("%s PASS-WAIT ms=%.1f for %d seat(s), granted now %d%s (a long prompt is half read: its next pass waits for the pages of the seat somebody asked for instead of going without "
                "the request; n=%d, FLLIPER_FORMHP_SEATS_PASS_WAIT_MS)", MARK, ms, int(job.seats), rt.granted, "" if done else " -- NOT there within the bound, the pass goes without",
                rt.stats["pass_waits"])
    return ms


def admission_cap(sched: Any, running_bs: int) -> Optional[int]:
    """``Scheduler.get_num_allocatable_reqs``: at most the granted seats run (None = not engaged: no cap). The ask for more seats is the
    admission event -- running + waiting above the granted seats asks the Hauptverteiler once per event."""
    rt = _RT
    if rt is None:
        sp = sys.modules.get("flliper.srt.formhp_seat_pages")       # (Mistral Large 5: the pages of single seats, FORMHP-SEAT-PAGES)
        return None if sp is None else sp.admission_cap(sched, running_bs)
    if not rt.engaged:
        return None
    try:
        from flliper.srt.formhp_scheduler_hooks import reads_next

        waiting = len(reads_next(sched))
    except Exception:  # noqa: BLE001
        waiting = 0
    chunk = 1 if getattr(sched, "chunked_req", None) is not None else 0
    rt.live = max(rt.live, int(running_bs))
    rt._warm_sched = sched   # formhp-seatexplore-1110: read by ``_ask`` at a seat event (one attribute write; no scan here)
    if getattr(rt, "_asking", False):
        # formhp-mambaneg-1110: asked from inside a seat ask (the book's measurement -> ``prefill_can_start``): the granted seats, a read -- no drain (it would end the job
        # of the ask in progress), no second ask
        lim = rt.v100_seat_limit()
        return min(rt.granted, lim) if lim else rt.granted
    rt.drain(in_run=bool(IN_RUN[0]))  # review M3 / A3: a finished map / unmap is read at the admission too (inside a C++ RUN the round tick is skipped); host work only
    lim = rt.v100_seat_limit()
    want = int(running_bs) + waiting + chunk
    got = rt.want(min(want, lim) if lim else want)
    return min(got, lim) if lim else got


class SeatOverrun(RuntimeError):
    pass


class SeatRowOverrun(SeatOverrun):
    """formhp-sitze2-1111 row-guard: a request of the forward batch sits ABOVE the mapped area -- its request row above ``posts.mapped_rows``,
    or a state id the host can see above the mapped zone pairs. The old ``guard`` only counted the batch against ``granted``; a row or an id
    above the mapped pages is an MMU fault waiting at the first read (Xid 13 family). The message carries the FIRST violation."""


# formhp-sitze2-1111 row-guard: the signature of the last SEAT-POSTS/SEAT-ZONES block (posts rows, mapped pairs) and whether the
# "state ids not checked" INFO was already said this boot. Both are reset by ``reset_for_tests`` (production: one block per boot).
_POSTS_SEEN: Dict[str, Any] = {"sig": None}
_IDS_SAID: Dict[str, bool] = {"said": False}


class SeatsFallbackFailed(RuntimeError):
    """Review R1: restoring the OLD state failed for a part (a zone pair, a ring arena chunk, the posts, the big pool): the process must NOT go on -- ids that are drawable on
    unmapped pages, or a ring word that masks KV, would end in an Xid or in wrong tokens. Raised by ``map_all_zones`` AFTER it named the part; the callers (``try_engage``, the
    refused-detach branch, ``round_tick``) let it through -- a hard, named stop like ``CAPTURE-MAP failed``."""


# stage 3: the graph buckets. The decode graphs are captured for the seat counts of the boot (``--cuda-graph-bs``: 1..cap, the small pool, ALWAYS mapped -- no seat
# event ever touches a graph pool); a batch of ``bs`` replays the SMALLEST bucket >= bs (the stock padding). The bucket list must be gapless up to the cap, else a
# batch of ``bs <= granted`` pads into a bucket ABOVE the mapped seats (rows / ring / state pages nobody mapped): ``buckets_ok`` names it at the engage.
_BUCKETS: Dict[str, Any] = {"list": None}


def padded_bucket(bs: int, buckets: Sequence[int]) -> Optional[int]:
    """The bucket a batch of ``bs`` replays (the smallest >= bs), None when none fits."""
    fit = [int(b) for b in buckets if int(b) >= int(bs)]
    return min(fit) if fit else None


def default_ladder(cap: int) -> Tuple[int, ...]:
    """The explicit graph-bucket ladder for ``cap`` seats (V21): ``formhp_rows.seat_ladder`` -- ONE source of the ladder (formhp-v100bs32-1109: the V100 buckets and the
    host's profile list come from the same function)."""
    from flliper.srt import formhp_rows

    return formhp_rows.seat_ladder(cap)


def ladder_gaps(buckets: Sequence[int], cap: int) -> List[int]:
    """The batch sizes 1..cap that replay a LARGER bucket than their own (they run padded rows); [] = a gapless list."""
    return [b for b in range(1, int(cap) + 1) if padded_bucket(b, buckets) != b]


def buckets_ok(buckets: Sequence[int], cap: int, mask_ok: Optional[bool] = None) -> Tuple[bool, str]:
    """(ok, why). Every bs in 1..cap needs a bucket (the top rung >= cap). A bs without a bucket of its own pads: the padded rows run through the graph, so they
    must route NO expert -- ``topk_ids = -1`` through ``num_token_non_padded`` (``padding_mask_on``); without that mask a gapped ladder is refused (not engaged). The padded
    rows hold no seat pages (``req_pool_indices`` 0 -> the padding row, ``state_indices`` PAD_SLOT_ID), so the mapped seats are those of the REAL requests only."""
    bl = sorted({int(b) for b in buckets if int(b) > 0})
    if not bl or bl[-1] < int(cap):
        return False, f"graph buckets {bl} do not reach {int(cap)} seats: a batch above the top rung has no graph"
    gaps = ladder_gaps(bl, cap)
    if not gaps:
        return True, "gapless buckets 1.." + str(int(cap))
    if mask_ok is None:
        mask_ok = MASK_WIRED and padding_mask_on()
    if not mask_ok:
        return False, (f"bs {gaps} would run padded rows in a larger bucket (graph buckets {bl}) and nothing masks them (topk_ids -1 via num_token_non_padded is off): "
                       "the padded rows would route experts; not engaged")
    return True, f"ladder {bl}: bs {gaps} run padded rows, masked (topk_ids -1 via num_token_non_padded)"


_MASK: Dict[str, Any] = {"on": None}
#: review K5 -> formhp-padmask-1109: ``num_token_non_padded`` now reaches the router of the normal (non-DeepEP) MoE path (``Qwen2MoeSparseMoeBlock._forward_router_experts`` passes it to
#: ``self.topk``; padded rows get ``topk_ids = -1``), and the host window prep treats -1 as "no expert" (``formhp_window_prep.no_expert_lanes``, kernel and torch chain). A ladder with
#: gaps is accepted again. (The peers' classify and the V100 treat id < 0 as foreign: V100 branch 326a053e4.)
MASK_WIRED = True


def padding_mask_on() -> bool:
    """Do the decode graphs carry ``num_token_non_padded`` (so the MoE router masks the padded rows)? True when the seats are dynamic and the boot's decode ladder has gaps
    (``--cuda-graph-bs-decode``) -- decided ONCE from the server args, at the first read (the graph buffers are registered at the boot's capture, long before the
    seats engage). Read by ``forward_batch_info.enable_num_token_non_padded`` (one module read per batch)."""
    on = _MASK["on"]
    if on is None:
        on = False
        try:
            if armed() and MASK_WIRED:
                from flliper.srt.runtime_context import get_server_args

                sa = get_server_args()
                from flliper.srt.formhp_rows import capture_bs_given

                bl = capture_bs_given(sa)
                cap = int(getattr(sa, "max_running_requests", 0) or 0)
                on = bool(bl) and cap > 0 and bool(ladder_gaps(bl, cap))
        except Exception:  # noqa: BLE001 -- server args not up (tests): off
            on = False
        _MASK["on"] = on
    return bool(on)


def pad_mask_rows(topk_ids: Any, num_real_tokens: Any) -> None:
    """The router-side mask the graph runs (``layers.moe.topk._mask_topk_ids_padded_region``): every row at or above ``num_real_tokens`` gets ``topk_ids = -1``."""
    from flliper.srt.layers.moe.topk import _mask_topk_ids_padded_region

    _mask_topk_ids_padded_region(topk_ids, num_real_tokens)


def install_buckets(buckets: Optional[Sequence[int]]) -> None:
    _BUCKETS["list"] = None if buckets is None else [int(b) for b in buckets]


def _state_mirror(alloc: Any) -> Optional[Tuple[Optional[int], Optional[int]]]:
    """formhp-sitze2-1111 row-guard: the allocator's HOST mirror of the handed-out state ids: the zone limits the allocator keeps as host ints
    (``MambaSlotAllocator._zones`` -> ``zone_limit(zone)``, allocator/mamba.py: one ``(limit, cap)`` tuple per zone, maintained by ``set_zone_limit``,
    ``zone_pend``/``zone_commit`` -- and the lowest-first draw (``set_seat_lowest``: the hot ids ASCENDING) keeps every handed-out hot id at or below
    the hot limit). -> ``(hot_limit, track_limit)``, a None entry = the whole zone has pages; None = this allocator names no mirror."""
    fn = getattr(alloc, "zone_limit", None)
    if not callable(fn):
        return None
    try:
        hot, track = fn("hot"), fn("track")
    except Exception:  # noqa: BLE001 -- a bare fake without the zone methods: no mirror, the same as the class missing it
        return None
    return (None if hot is None else int(hot), None if track is None else int(track))


def _posts_zones_lines(rt: Any, force: bool = False) -> None:
    """formhp-sitze2-1111 row-guard: the seat posts and the zone map of this boot. Once at the engage (forced, after the engage job is read or posted),
    otherwise whenever ``mapped_rows`` or the mapped pairs changed (every job end in ``_done``, and the first ``guard`` call) -- never per round.
    The GPU-Kern side reads these lines: the post pointers, the state tensor's base and the mapped pair indexes. Host reads only, no GPU."""
    posts = getattr(getattr(rt.mapper, "ops", None), "posts", None)
    mapped_rows = getattr(posts, "mapped_rows", None) if posts is not None else None
    sig = (mapped_rows, int(rt.mapped_pairs))
    if not force and sig == _POSTS_SEEN["sig"]:
        return
    _POSTS_SEEN["sig"] = sig
    for p in (getattr(posts, "posts", None) or []):
        ptr, mapped = p.get("ptr"), p.get("mapped")
        logger.info("%s SEAT-POSTS name=%s ptr=%s kind=%s rows=%s mapped_rows=%s mapped_bytes=%s", MARK, p.get("name"),
                    "-" if ptr is None else hex(int(ptr)), p.get("kind"), p.get("rows"),
                    "-" if mapped_rows is None else mapped_rows, "-" if mapped is None else mapped)
    zp = rt.zp
    tw = int(zp.step) * int(zp.track_per_seat)
    from flliper.srt import formhp_statecache as sc

    zs = sc.zone_state()
    ptr = sc._STATE.get("ptr")

    def _mapped(name: str) -> str:
        zn = None if zs is None else zs["zones"].get(name)
        return "-" if zn is None else str([i for i, m in enumerate(zn["mapped"]) if m])

    logger.info("%s SEAT-ZONES granted=%d pairs_mapped=%d/%d hot_ids=%d..%d track_ids=%s zone_ptr=%s mapped_pairs_hot=%s mapped_pairs_track=%s",
                MARK, int(rt.granted), int(rt.mapped_pairs), int(zp.pairs), int(zp.a_floor) + 1, int(zp.a_cap),
                "-" if not zp.track_ids else f"{int(zp.a_cap) + 1}..{int(zp.a_cap) + zp.track_ids}",
                "-" if ptr is None else hex(int(ptr)), _mapped("hot"), _mapped("track"))


_TRACK_PIN_POST = "seat track zone (GDN host ids, cuMemCreate HOST_NUMA)"
_TRACK_PIN_SEEN: Dict[str, Any] = {"bytes": None}


def track_pin_bytes() -> int:
    """formhp-bs32-hf7d5-1112: the pinned host bytes the seat zones hold NOW -- every MAPPED pair of a ``host`` zone (the track zone: ``cuMemCreate`` with ``CU_MEM_LOCATION_TYPE_HOST_NUMA``,
    864 MiB a pair at the 8-seat geometry; page-locked driver pages, in no Rss counter). Host ints from the zone state, never a device read; 0 without a zone state."""
    from flliper.srt import formhp_statecache as sc

    z = sc.zone_state()
    if z is None:
        return 0
    total = 0
    for zn in z["zones"].values():
        if zn.get("kind") == "dev" or zn.get("elastic"):   # formhp-ankerzone-1130 (431): the anchor zone is the state cache's own post, not a seat pair
            continue
        for p, m in enumerate(zn["mapped"]):
            if m:
                total += sum(int(ln) for _o, ln in zn["pairs"][p])
    return total


def _track_pin_account() -> None:
    """formhp-bs32-hf7d5-1112 (hf6b 185511: hold of 7 pairs = 6 GiB pinned track pages with NO account, then ``FORMHP-RESERVE-PIN failed=150 cudaHostRegister error 2`` and a pin_memory() OOM in
    ``_compute_mrope_positions``): the track zone's pinned bytes are registered as ONE named post in the pinned-host budget (``mem_cache.pinned_host_budget``: it SUMS, it never caps),
    re-registered after every map / unmap job, dropped at 0. One ``HOST-PIN`` line per change, with the sum of all registered posts and the pinnable host memory left; the budget's own
    verdict is a WARNING ONLY (host RAM is no refusal, the real allocation failure is the verdict). Never raises."""
    try:
        from flliper.srt.mem_cache import pinned_host_budget as phb

        nbytes = int(track_pin_bytes())
        if _TRACK_PIN_SEEN["bytes"] == nbytes:
            return
        _TRACK_PIN_SEEN["bytes"] = nbytes
        if nbytes > 0:
            phb.register_pinned_post(phb.PinnedHostPost(_TRACK_PIN_POST, "NF_FORMB_SEATS", nbytes))
        else:
            phb.unregister_pinned_post(_TRACK_PIN_POST)
        try:   # formhp-statekonto-1121: the same bytes in the host sub-account (the pool's fixed part is booked at its birth)
            from flliper.srt import formhp_statecache as _sck

            _sck.konto_host("gdn_statecache_track", nbytes, "seat pairs' track zone mapped / unmapped")
        except Exception:  # noqa: BLE001 -- a ledger
            pass
        posts = phb.registered_posts()
        total = sum(int(p.nbytes) for p in posts)
        try:
            _tot, avail = phb.pinned_host_memory_bytes()
        except Exception:  # noqa: BLE001 -- no honest number: no verdict
            avail = None
        reserve = phb.pinned_host_reserve_bytes()
        logger.info("%s HOST-PIN track zone %.0f MiB pinned (host NUMA pages of the mapped pairs); registered pinned posts %.0f MiB in all; pinnable host memory left %s MiB, OS reserve %.0f MiB",
                    MARK, nbytes / _MIB, total / _MIB, "unreadable" if avail is None else f"{int(avail) / _MIB:.0f}", reserve / _MIB)
        if avail is not None and int(avail) < int(reserve):
            phb.warn_pinned_host(f"seat track zone {nbytes / _MIB:.0f} MiB + other posts {(total - nbytes) / _MIB:.0f} MiB: pinnable host memory left {int(avail) / _MIB:.0f} MiB < "
                                 f"OS reserve {reserve / _MIB:.0f} MiB (a later cudaHostRegister / pin_memory may fail)", "formhp_seats track zone")
    except Exception:  # noqa: BLE001 -- an account that cannot be kept is never a failure of the seat path
        return


def _row_guard(rt: Any, batch: Any) -> None:
    """formhp-sitze2-1111 row-guard: every request of the forward batch must sit on a MAPPED row and on mapped state ids -- the OLD guard only counted
    ``bs`` against ``granted``, the Xid 13 warm-verify fault (pairs_mapped 0/7, two mapped seats) hid behind that count. The row bound is ``posts.mapped_rows``
    (rows ``0..mapped_rows-1``; the value after a FAILED map job is the one that stands -- the partial ``SeatPosts.apply`` left the earlier posts' rows mapped,
    the later ones not, ``mapped_rows`` only rises at the end of ``apply``). The state ids: a request's own host int when it carries one, else the allocator's
    host mirror (highest handed-out id <= the zone limit, lowest-first); a CUDA tensor behind ``mamba_pool_idx`` is NEVER read (that is a sync). At most 8 named
    lines per call, then ``SeatRowOverrun`` with the first violation. Host ints only, O(bs), no GPU."""
    posts = getattr(getattr(rt.mapper, "ops", None), "posts", None)
    mapped_rows = getattr(posts, "mapped_rows", None) if posts is not None else None
    zp = rt.zp
    m = max(int(rt.mapped_pairs), int(rt._cap_pairs))   # formhp-sitze2-1111 row-guard: max() is a belt: while an unmap job runs the cap is already LOWERED but the pages above it still stand until _unmap_done, so the mapped pairs (the higher number) bound which ids are mapped; in every reachable state mapped_pairs >= _cap_pairs
    hot_lim = zp.hot_for_pairs(m)                        # hot ids 0..hot_lim sit on mapped pages; ids <= a_floor are base ids, always mapped
    track_lim = int(zp.a_cap) + m * int(zp.step) * int(zp.track_per_seat)
    mirror = _state_mirror(getattr(rt, "alloc", None))
    b_bad = mirror is not None and ((mirror[0] is not None and mirror[0] > hot_lim)          # the allocator hands out ids ABOVE the mapped pairs: every
                                    or (mirror[1] is not None and mirror[1] > track_lim))    # draw of this runtime lands on an unmapped pair
    lines: List[str] = []
    for r in getattr(batch, "reqs", None) or ():
        rid, row = getattr(r, "rid", None), getattr(r, "req_pool_idx", None)
        what, sid = None, "-"
        if mapped_rows is not None and row is not None and int(row) >= int(mapped_rows):
            what = "row above the mapped posts"
        else:
            hid = getattr(r, "mamba_pool_idx", None)
            if isinstance(hid, int):
                sid = int(hid)
                if hot_lim < sid <= int(zp.a_cap) or track_lim < sid <= int(zp.a_cap) + int(zp.track_ids):
                    what = "state id in an unmapped zone pair"
            elif b_bad:
                what = "state id in an unmapped zone pair"   # the mirror itself sits above the mapped pairs: every id it handed out is above
            elif hid is not None and mirror is None and not _IDS_SAID["said"]:
                _IDS_SAID["said"] = True
                logger.info("%s SEAT-ROW-GUARD state ids not checked: no host mirror (%s)", MARK,
                            "the request's mamba_pool_idx is a device tensor and the allocator names no zone limit")
        if what is not None and len(lines) < 8:             # formhp-sitze2-1111 row-guard: at most 8 named lines per call, then the raise
            lines.append(f"{MARK} SEAT-ROW-GUARD rid={rid if rid is not None else '-'} row={row if row is not None else '-'} "
                         f"mapped_rows={mapped_rows if mapped_rows is not None else '-'} state_id={sid} granted={int(rt.granted)} "
                         f"pairs_mapped={int(rt.mapped_pairs)}/{int(zp.pairs)} (what: {what})")
    if lines:
        for line in lines:
            logger.warning("%s", line)
        raise SeatRowOverrun(lines[0])


def guard(sched: Any, batch: Any) -> None:
    """W-SEAT (H95c's guard): a forward batch wider than the granted seats never reaches a graph."""
    rt = _RT
    if rt is None and batch is not None and (sp := sys.modules.get("flliper.srt.formhp_seat_pages")) is not None and (sp := sp.runtime()) is not None:
        sp.ensure(len(getattr(batch, "reqs", None) or ()))
    if rt is None or not rt.engaged or batch is None:
        return
    _posts_zones_lines(rt)                                  # formhp-sitze2-1111 row-guard: the posts/zone block once, then on changes only
    bs = len(getattr(batch, "reqs", None) or ())
    bp = big_pool()
    rung = bp.rung_for(bs) if bp is not None else None   # bs32-1110 A3: the rung OF THE BUCKET this batch replays (a 12-request batch needs rung 12 only)
    if rung is not None and not rung.mapped():
        raise SeatOverrun(f"W-SEAT {MARK}: a batch of {bs} requests replays the graph of rung {rung.size} ({rung.tag}) while it is paused -- the pages of its graphs are not mapped")
    # padded rows of a larger graph bucket hold no seat pages (pad row 0 / PAD_SLOT_ID): only the REAL requests need mapped seats
    if bs > rt.granted:
        raise SeatOverrun(f"W-SEAT {MARK}: a forward batch of {bs} requests with {rt.granted} seats granted "
                          f"({rt.mapped_pairs} of {rt.zp.pairs} zone pairs mapped) -- the pages of the seats above are not mapped; "
                          "the admission cap should have held it")
    _row_guard(rt, batch)   # formhp-sitze2-1111 row-guard: rows and state ids against the mapped area (host ints, O(bs))


def pages_settled() -> None:
    """For who writes over all slots or rows at once (a flush): behind this no page comes or goes until the scheduler's thread asks for one again. What a finished job has asked for in its turn is waited for too. A job that does not
    end is no reason to write where a page may be gone, that ends the server: TimeoutError, and nothing is written."""
    rt = _RT
    while rt is not None and rt.inflight is not None:
        job = rt.inflight
        rt.flush_barrier()
        if rt.inflight is job:
            raise TimeoutError(f"{MARK}: the pages of a {job.kind} job ({job.seats} seats) are not settled: nothing is written over them")


def zero_state_mapped(temporal: Any, keep_rows: int = 0) -> bool:
    """``MambaPool.reset_state`` (review K3): zero the SSM table's slots ``[keep_rows, ...)`` except the ids of unmapped growth-zone pairs. False = not the seats' table (the
    caller zeroes whole). A map job in flight is awaited first (:func:`pages_settled`)."""
    from flliper.srt import formhp_statecache as sc

    if sc.zone_state() is None:
        return False
    pages_settled()
    return sc.zero_temporal_mapped(temporal, keep_rows)


def mapped_post_rows() -> Optional[int]:
    """The request-row prefix the span-mapped posts (spec ring) have pages for (``0..rows-1``), None = every row mapped (never trimmed / not engaged)."""
    rt = _RT
    if rt is None:
        return None
    pages_settled()
    ops = getattr(rt.mapper, "ops", None)
    posts = getattr(ops, "posts", None)
    return None if posts is None else posts.mapped_rows


def mapped_parts(table: Any) -> Optional[List[Tuple[int, int]]]:
    """v100-1225: the parts ``[first, end)`` of a request pool's ``req_to_token`` that have pages, in elements of the flat table; None = all of it: this table does not follow the seats (no seats' runtime, another
    pool's, no allocation of the saver). A map job in flight is awaited first. Parts and not rows: a row is no whole number of pages, the last page of the rows in use reaches into the next one, and its bytes stay
    where they are when that one comes back. FORMHP-POOL-REBUILD filled all nine rows while three had pages: an MMU fault on the card (Xid 13), the server ended."""
    posts = getattr(getattr(getattr(_RT, "mapper", None), "ops", None), "posts", None)
    if posts is None:
        return None
    _RT.flush_barrier()
    ptr, size = int(table.data_ptr()), int(table.element_size())
    end = int(table.numel()) * size
    for p in posts.posts:
        if p["kind"] == "rows" and p["ptr"] == ptr:
            out: List[Tuple[int, int]] = []
            for a, b in sorted((int(a), min(int(b), end)) for a, b in posts._old_extents(p)):      # (the saver's own list: the last plan is older where an apply failed behind its first half)
                if b <= a:
                    continue                                         # the allocation's slack behind the table: somebody else's bytes
                if out and a <= out[-1][1]:
                    out[-1] = (out[-1][0], max(out[-1][1], b))
                else:
                    out.append((a, b))
            return [(a // size, b // size) for a, b in out]
    return None


def table_rows() -> Optional[Tuple[int, int]]:
    """v100-1225: (rows of the request table that have pages, all of them), None = it does not follow the seats. Host ints, no wait."""
    posts = getattr(getattr(getattr(_RT, "mapper", None), "ops", None), "posts", None)
    if posts is None:
        return None
    n = next((int(p["rows"]) for p in posts.posts if p["kind"] == "rows"), None)
    return None if n is None else (n if posts.mapped_rows is None else min(n, int(posts.mapped_rows)), n)


def free_rows_with_pages(pool: Any) -> Optional[int]:
    """pd-v100 1223: the free request rows of ``pool`` whose pages are mapped = what a pass can hand out, whatever the count of seats says (``Scheduler.get_num_allocatable_reqs`` takes the smaller one).
    Start 11, 23.12.: the count was one too high, a request drew row 3 of 3 mapped ones and the row guard ended the server. So the one request more stays in the queue, before anything of it is
    allocated; the guard behind it stays the last line. Also a row whose request has ended but has not given it back yet is no free row. None = every row has pages (no seats' runtime, never trimmed).
    A handful of ints; scheduler thread."""
    rt = _RT
    if rt is None or not rt.engaged:
        return None
    rows = getattr(getattr(getattr(rt.mapper, "ops", None), "posts", None), "mapped_rows", None)
    free = getattr(pool, "free_slots", None)
    return None if rows is None or free is None else sum(1 for s in free if int(s) < int(rows))


def reset_for_tests() -> None:
    global _RT
    _RT = None
    _PLACE_DUE[0] = 0.0
    _MASK["on"] = None
    IN_RUN[0] = False
    _BIG_ON["on"] = None
    _BIG["pool"] = None
    _GRAPH_ROOM["fn"] = None
    _BIG_POOLS.clear()
    _TRACK_PIN_SEEN["bytes"] = None   # formhp-bs32-hf7d5-1112
    try:
        from flliper.srt.mem_cache import pinned_host_budget as _phb_reset

        _phb_reset.unregister_pinned_post(_TRACK_PIN_POST)
    except Exception:  # noqa: BLE001
        pass
    _POSTS_SEEN["sig"] = None    # formhp-sitze2-1111 row-guard: the posts/zone block and the one-time info start over with the runtime
    _IDS_SAID["said"] = False
    try:
        _account().reset()
    except Exception:  # noqa: BLE001
        pass
