# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SEAT-PAGES: the pages of a seat stand while a request sits on it. What the seats nobody uses would take is lent to experts.

A start with eight seats booked eight times what one request needs, for good: with one conversation 85 % of it lay idle. Mistral Large 5's pool has every slot and every row of the check on pages of its own (FORMHP-ONE-PIECE), so
here they follow the requests:

- One conversation has the pages of one seat, from its first question to its last: nothing is mapped or taken away for it, whether it pauses or not.
- A second request that comes while the first one runs asks for the pages of a second seat. They are mapped beside the rounds, on the mapping thread, and it is admitted when they stand. If the card has no room at that moment the
  lent rows go back first (the room is no longer idle from the moment somebody asks for it: formhp_lend_rows).
- A request that ends gives its seat's pages back at once. Nothing is kept for later: the state of a conversation that rests lies in host RAM (FORMHP-STATECACHE).

What stands: ``ids``, the ids of the state pool with pages (which one a request drew is known to the card alone, so any of them may have to stay, not the lowest ones), and the first ``n`` rows of the check (a round's requests take
the first rows, whoever they are).

A page goes only when no round reads it any more: the ids are taken out of the free list, a copy of "who is in use" is ordered on the card and behind it an event on every stream that works with states; the mapping thread waits for
that, looks, and then unmaps, or says who still sits there and nothing has happened. (The machinery of formhp_seats, whose seat pairs, account and ladder of graphs are the Qwen's.)

Only on a host that is alone (behind the peers' detach): there is nobody to agree with. FLLIPER_FORMHP_SEAT_PAGES=0: every seat keeps its pages.

Fremdprojekte: Basalt (MIT) sizes a session's buffers at its start and frees them at its end; formhp_seats of this repository."""
from __future__ import annotations

import contextlib
import logging
import math
import os
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set

from flliper.srt import formhp_one_piece as _one
from flliper.srt import formhp_seats as _fs
from flliper.srt import formhp_statecache as _sc
from flliper.srt import formhp_vram_rest as _rest

logger = logging.getLogger(__name__)

MARK = "FORMHP-SEAT-PAGES"
ENV = "FLLIPER_FORMHP_SEAT_PAGES"
MIB = float(1 << 20)
#: formhp_vram_ledger.ROOM_SCOPE_PREFIX: what the seats leave free is room, the lend's use of it is paid from here
ROOM_NAME = "chunk room lent: pages of seats nobody sits on (FORMHP-SEAT-PAGES)"
#: with less than this free behind it the pages wait for lent rows to go back first (the line below which an allocation is nearly refused) ...
NEAR_MIB = 400.0
#: ... for so long at the most. The lend gives back whole levels: a seat smaller than one may move nothing, and what is free is enough all the same. Nobody waits for a line; what does not fit is refused by the card
ROOM_S = 0.1
#: so long between two times that torch gives back what it does not use, while the driver refuses a seat its pages
TRIM_S = 1.0
#: so long nothing may run and nothing move until a request that waits for room is refused; and so long until the log says that one waits, then every SAY_S
GIVE_UP_S, SAY_S = _rest.GIVE_UP_S, 60.0
#: an attempt that failed (no memory; somebody still sat there) is made again after so long
AGAIN_S = 0.05


def on(env: Optional[Mapping[str, str]] = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


class OwnersPart:
    """What the owner of the card keeps free for others (``--rank-user-reserve-mib``; a game, say): the server behaves as if it had not that memory. Nobody takes any of it, however long he waits.

    Who would has to wait while another answer runs, as he would with one seat, whatever is lent. Experts make room: the lend keeps the levels its own reckoning allows, so it is told how many may stand at the most (:meth:`most`,
    read by ``LendRows.levels_lendable``), so many fewer than there are as hold what is missing; while a give-back is on its way nothing is asked for beyond it. Does nothing run and nothing move any more
    (:meth:`hopeless`), he does not fit: the caller refuses him with what is missing. That experts are lent and do not go is an error of its own in the log."""

    def __init__(self, reserve: Callable[[], float], lent: Callable[[], int], level_mib: Callable[[], float], giving: Callable[[], bool], clock: Callable[[], float], who: str, others: Callable[[], bool]):
        self.reserve, self.lent, self.level_mib, self.giving, self.clock, self.who, self.others = reserve, lent, level_mib, giving, clock, who, others
        self.most: Optional[int] = None
        self.since: Optional[float] = None              # somebody waits since ..
        self.still: Optional[float] = None              # .. and nothing runs and no expert goes since
        self.levels: Optional[int] = None
        self.said = 0.0

    def kept(self) -> float:
        return max(0.0, float(self.reserve()))

    def over(self) -> None:
        self.most = self.since = self.still = self.levels = None

    def moves(self) -> bool:
        """Does anything run or move that could make room? (Looked at once a round while somebody waits.)"""
        now, lent = self.clock(), int(self.lent())
        if self.others() or self.giving() or self.levels is not None and lent != self.levels:
            self.still = None
        elif self.still is None:
            self.still = now
        self.levels = lent
        return self.still is None

    def hopeless(self) -> bool:
        return self.still is not None and self.clock() - self.still >= GIVE_UP_S

    def may(self, left: Optional[float]) -> bool:
        """``left`` MiB would be free behind it: may it be taken?"""
        kept, now = self.kept(), self.clock()
        if left is None or kept <= 0.0 or left >= kept:
            self.over()
            return True
        if self.since is None:
            self.since, self.said = now, now + GIVE_UP_S
        self.moves()
        lent = int(self.lent())
        if lent > 0 and not self.giving():
            n = max(0, lent - max(1, math.ceil((kept - left) / max(1.0, float(self.level_mib())))))
            self.most = n if self.most is None else min(self.most, n)
        if now >= self.said:
            self.said = now + SAY_S
            logger.log(logging.ERROR if lent > 0 else logging.WARNING, "%s %s waits since %.0f s: it would leave %.0f of the %.0f MiB the owner of the card keeps free; %s", MARK, self.who, now - self.since, max(0.0, left), kept,
                       f"{lent} levels of experts are lent and do not go" if lent > 0 else "no experts are lent that could make room")
        return False


_TRIM = [float("-inf")]


def unused_back(why: str, must: bool = False) -> bool:
    """Torch's unused blocks go back to the driver, who has just refused somebody memory: they are free to nobody but torch, and a second request waited for them until the first was over. On the scheduler's thread alone:
    the call holds torch's allocator and waits for the card, and a kernel there may wait for a word this thread owes it (formhp_blocking_sync.nothing_owed: then not now). Beside another thread's recording it waits as every
    such call does (formhp_capture_gate.install_foreign_guard). At most once in :data:`TRIM_S`, whoever asks: a running conversation waits for the card meanwhile; ``must``: also sooner, for somebody who cannot be told to wait. -> was it done."""
    from flliper.srt import formhp_vram_mapper
    from flliper.srt.formhp_blocking_sync import nothing_owed

    now = time.monotonic()
    if now - _TRIM[0] < TRIM_S and not must or not nothing_owed():
        return False
    _TRIM[0] = now
    return formhp_vram_mapper.trim(why) > 0.0


class PieceOps(_fs.Ops):
    """The mapping thread's hands: a "pair" is one id of the state pool, the "posts" are the rows of the check."""

    def __init__(self, rows: Optional[_one.Rows], *, driver: Any = None, zero: Any = None, ring: Optional[_fs.SeatRing] = None):
        self.rows, self.driver, self.zero, self.ring = rows, driver, zero, ring

    def map_pair(self, pair: int) -> int:
        return _sc.zone_map(_sc.hot_zone(pair), 0, driver=self.driver, zero=self.zero if self.zero is not None else _fs._zero_range)

    def unmap_pair(self, pair: int) -> int:
        return _sc.zone_unmap(_sc.hot_zone(pair), 0, driver=self.driver)

    def apply_posts(self, seats: int) -> int:
        if self.rows is None:
            return 0
        before = self.rows.mapped
        return (self.rows.set_mapped(seats) - before) * self.rows.row_bytes

    def apply_ring(self, seats: int, grow: bool) -> int:
        """The K/V ring for so many seats. (Up to the second one nothing changes: it never has fewer pages than one request's rows can name.)"""
        return 0 if self.ring is None else self.ring.apply(seats, grow)

    def ring_named(self, seats: int) -> int:
        return 0 if self.ring is None else self.ring.named_above(seats)

    def in_use(self, pairs: Sequence[int], snap: Any = None) -> bool:
        """``snap`` = (the ids with pages, who of them was in use behind the last round)."""
        return snap is not None and bool(set(self.held_ids(pairs, snap)["hot"]) & set(pairs))

    def held_ids(self, pairs: Sequence[int], snap: Any = None) -> Dict[str, List[int]]:
        """Everybody who sits, not of ``pairs`` alone: the next attempt knows whom to ask."""
        return {"hot": [] if snap is None else [int(snap[0][int(j)]) for j in snap[1].nonzero().reshape(-1).tolist()]}


class Mapper(_fs.SeatMapper):
    """formhp_seats' mapping thread without the Qwen's account of seat pairs."""

    def submit(self, job: Any) -> None:
        self.executor().submit(self._run, job)


class SeatPages:
    """The scheduler thread's side. ``open`` requests may run at once; ``asked`` = the seats that are wanted, of ``cap``."""

    def __init__(self, cap: int, alloc: Any, mapper: Any, *, slot_bytes: int, row_bytes: int = 0, spare: int = 0, fence: Optional[Callable[[], Any]] = None, free_mib: Optional[Callable[[], Optional[float]]] = None,
                 lent: Optional[Callable[[], int]] = None, clock: Callable[[], float] = time.monotonic, ring: Optional[_fs.SeatRing] = None, rounds: Optional[Callable[[], Any]] = None,
                 in_run: Callable[[], bool] = lambda: False, reserve: Callable[[], float] = lambda: 0.0, level_mib: Callable[[], float] = lambda: 1.0,
                 giving: Callable[[], bool] = lambda: False, others: Callable[[], bool] = lambda: False):
        self.cap, self.alloc, self.mapper, self.spare = max(1, int(cap)), alloc, mapper, int(spare)
        self.slot_bytes, self.row_bytes = int(slot_bytes), int(row_bytes)
        self.fence, self.free_mib, self.lent, self.clock = fence or (lambda: None), free_mib or (lambda: None), lent or (lambda: 0), clock
        self.ids: Set[int] = set(_sc.hot_mapped())
        self.rows = self.cap if self.row_bytes else 0
        self.open = self.asked = self.cap
        #: the K/V ring: ``rounds()`` = the rounds' stream as the current one (its size is a word that kernel writes, in the order of the rounds); while ``in_run()`` the rounds go out without this thread, and it is not written
        self.ring, self.rounds, self.in_run = ring, rounds or contextlib.nullcontext, in_run
        self.ring_seats = self.cap                      # so many seats' ring has pages
        self.ring_on = 0 if ring is None else ring.mapped_bytes()       # .. and all the ring has, more after a job that broke off
        self.job: Any = None
        self.again, self.held, self.booked = 0.0, set(), None
        self.owner = OwnersPart(reserve, lambda: self.lent(), level_mib, giving, lambda: self.clock(), "a seat", others)
        self.wait_t: Optional[float] = None             # since when a request waits for lent rows to go back, until it has its pages or is gone
        self.turn_t = float("-inf")                     # the last turn (:meth:`tick`)
        self.count = {"grown": 0, "given": 0, "stranded": 0, "waited": 0, "failed": 0, "ms_max": 0.0}

    # -- what stands, what is idle
    def bytes_of(self, ids: int, rows: int, ring: int = 0) -> int:
        """``ring`` = the seats whose ring is counted, 0 = none of it."""
        return int(ids) * self.slot_bytes + (int(rows) * self.row_bytes) + self.ring_bytes(ring)

    def ring_bytes(self, seats: int) -> int:
        return 0 if self.ring is None or seats <= 0 else self.ring.bytes_for(min(int(seats), self.cap))

    @property
    def booked_bytes(self) -> int:
        """What the plan booked: every seat, and the spare ids."""
        return self.bytes_of(self.cap + self.spare, self.cap, self.cap)

    def idle_bytes(self) -> int:
        """What neither stands nor is asked for: the lend may have it."""
        n = self.asked
        return max(0, self.booked_bytes - self.bytes_of(max(len(self.ids), n), max(self.rows, n)) - max(self.ring_on, self.ring_bytes(n)))

    def coming_bytes(self) -> int:
        """What is asked for and does not stand yet: with what stands and what is idle (:meth:`idle_bytes`) all that is booked. The driver calls it free until the pages are laid, and nobody waits longer than :data:`ROOM_S` for
        room in front of that."""
        n, here, rows = self.asked, len(self.ids), self.rows
        return self.bytes_of(max(here, n), max(rows, n)) - self.bytes_of(here, rows) + max(0, self.ring_bytes(n) - self.ring_on)

    def pending_bytes(self) -> int:
        """Pages a job is laying at the moment: free at the driver, and taken in the next."""
        j = self.job
        return 0 if j is None or j.kind != "map" or j.done_ev.is_set() else self.bytes_of(len(j.pairs), max(0, j.seats - self.rows)) + max(0, self.ring_bytes(j.seats) - self.ring_on)

    def _book(self) -> None:
        idle = self.idle_bytes()
        if idle != self.booked:
            self.booked = idle
            try:
                from flliper.srt import formhp_vram_ledger as _fvl

                _fvl.hold(ROOM_NAME, idle / MIB, lent=True)
            except Exception:  # noqa: BLE001 -- a book
                pass

    # -- the requests
    def want(self, n: int) -> int:
        """So many requests want to sit. -> how many may."""
        self.drain()
        self._go(n, grow_only=True)
        return self.open

    def tick(self, n: int) -> None:
        """Once a round: ``n`` requests sit or wait."""
        self.turn_t = self.clock()
        self.drain()
        self._ring_live()
        self._go(n)

    # -- beside a RUN of the C++ loop, where no turns are made (formhp_round_run_sched)
    def seat_wait_pending(self) -> bool:
        """Somebody waits, and the pages are being made: the bell rings when they stand."""
        return self.asked > self.open and self.job is not None and self.job.kind == "map"

    def read_in_run(self) -> bool:
        """What the mapping thread has finished takes effect. -> was there something?"""
        if self.job is None or not self.job.done_ev.is_set():
            return False
        self.drain()
        return True

    def waiter_due(self) -> bool:
        """Somebody waits, and his pages cannot be made yet: lent rows go back first, or the card has refused them. Both go on at a turn. The RUN ends for it when the lend has not heard of him yet, and then as often as for a seat
        of the Qwen that was refused."""
        if self.asked <= self.open or self.job is not None:
            return False
        return self.wait_t is not None and self.turn_t < self.wait_t or self.clock() - self.turn_t >= _fs.reask_s()

    def _ring_live(self, seats: Optional[int] = None) -> None:
        """The ring's size goes onto the rounds' stream: ``seats``, which is fewer, in front of the fence of what is given back; or as many as may run, behind their pages. (A ring that is too small for a while loads more
        often and reads nothing wrong: one request's rows always fit.)"""
        if self.ring is None:
            return
        n = min(self.open, self.ring_seats) if seats is None else int(seats)
        if self.ring.pages_for(n) == self.ring.live_pages or self.in_run():
            return
        with self.rounds():
            self.ring.set_live(n)

    def _go(self, n: int, grow_only: bool = False) -> None:
        n = max(1, min(int(n), self.cap))
        if grow_only and n <= self.open:
            return
        if n > self.open:
            self.asked = n
        elif n < self.open:                             # (nobody above ``n`` runs or waits: the seats close at once, their pages follow)
            self.asked = self.open = n
        else:
            self.asked = n
        if n <= self.open:
            self.wait_t = None
            self.owner.over()
        self._book()
        if self.job is None and self.clock() >= self.again:
            if n > self.open:
                self._map(n)
            elif (len(self.ids) > n or self.rows > n and self.row_bytes or self.ring_on > self.ring_bytes(n)) and (self.ring is None or not self.in_run()):
                self._give(n)                           # (the ring's size goes with it, in the order of the rounds: behind a RUN)

    def _map(self, n: int) -> None:
        new = [k for k in range(1, self.cap + self.spare + 1) if k not in self.ids][: max(0, n - len(self.ids))]
        rows = max(0, n - self.rows) if self.row_bytes else 0
        more = 0 if n <= self.ring_seats else max(0, self.ring_bytes(n) - self.ring_on)
        if not new and not rows and n <= self.ring_seats:
            self.open = n
            return
        need, free = (self.bytes_of(len(new), rows) + more) / MIB, self.free_mib()
        left = None if free is None else free - need
        if left is not None and (left < NEAR_MIB and self.lent() > 0 or left < self.owner.kept()):
            if self.wait_t is None:
                self.wait_t = self.clock()
                logger.info("%s %d requests want to run, %d may: %.0f MiB more are needed, %.0f are free, the experts give theirs back first (%d levels lent)", MARK, n, self.open, need, free, self.lent())
            if self.lent() > 0 and self.clock() - self.wait_t < ROOM_S or not self.owner.may(left):      # (nobody is refused here: one seat stands for good, whoever waits for another has somebody in front of him)
                self.count["waited"] += 1               # (the lend gives back on its own look, right behind this one)
                return
        self.owner.over()
        self.job = _fs.Job("map", new, max(n, self.rows), cause=f"{n} requests")
        self.mapper.submit(self.job)

    def _give(self, n: int) -> None:
        some = sorted(self.ids, reverse=True)
        some = ([k for k in some if k not in self.held] + [k for k in some if k in self.held])[: max(0, len(some) - n)]
        self.held = set()
        job = _fs.Job("unmap", some, n, cause=f"{n} requests")
        if some:
            self.alloc.zone_pend({_sc.hot_zone(k): (k - 1, k, k) for k in some})
            every = sorted(self.ids)
            job.snap = (every, self.alloc.zone_snapshot([(k, k) for k in every]))
        self._ring_live(n)                              # (in front of the fence: no round behind it puts anything above the smaller ring)
        job.fence = self.fence()
        self.job = job
        self.mapper.submit(job)

    def drain(self) -> None:
        """What the mapping thread has finished takes effect: the ids can be drawn, or are gone."""
        job = self.job
        if job is None or not job.done_ev.is_set():
            return
        self.job = None
        self.mapper.mb.take()
        self.count["ms_max"] = max(self.count["ms_max"], job.ms)
        stand = set(_sc.hot_mapped())
        if job.kind == "map":
            for k in sorted(stand - self.ids):
                self.alloc.set_zone_limit(None, k, _sc.hot_zone(k))
        elif job.pairs:
            if job.stranded or (stand & set(job.pairs)):
                self.alloc.zone_unpend()
                for k in sorted(set(job.pairs) - stand):       # (a failure half way: those that went are gone)
                    self.alloc.set_zone_limit(k - 1, k, _sc.hot_zone(k))
            else:
                self.alloc.zone_commit()
        self.ids = stand
        rows = getattr(getattr(self.mapper, "ops", None), "rows", None)
        self.rows = rows.mapped if rows is not None else 0
        if self.ring is not None:
            self.ring_on, self.ring_seats = self.ring.mapped_bytes(), next((k for k in range(self.cap, 1, -1) if self.ring.stands_for(k)), 1)
        if job.kind == "map":
            if not _fs.IN_RUN[0]:
                _fs._clear_seats_mark()                                          # (inside a RUN the question for the seat takes the mark away: it makes the RUN end for it)
            self.open = max(self.open, min([self.asked, len(self.ids), self.ring_seats] + ([self.rows] if self.row_bytes else [])))
            self._ring_live()
            if self.wait_t is not None and job.exc is None:
                logger.info("%s a request has waited %.0f ms for its pages and the experts that lay in their room", MARK, (self.clock() - self.wait_t) * 1e3)
                self.wait_t = None
        if job.exc is not None:
            self.count["failed"] += 1
            self.again = self.clock() + AGAIN_S
            if job.kind == "map" and unused_back("the pages of a seat"):
                self.again = 0.0                                                 # (asked again at once)
            if self.count["failed"] <= 8 or self.count["failed"] % 64 == 0:
                logger.warning("%s %s for %d seats failed (%s: %s; n=%d): %d requests may run, asked again", MARK, job.kind, job.seats, type(job.exc).__name__, str(job.exc)[:160], self.count["failed"], self.open)
        elif job.stranded:
            self.held = set(job.held.get("hot", ()))
            self.count["stranded"] += 1
            self.again = self.clock() + (0.0 if len(self.held) <= self.open else AGAIN_S)      # (another id can go instead; or a request that is over has not given its own back yet)
        else:
            self.count["grown" if job.kind == "map" else "given"] += 1
            n = self.count["grown"] + self.count["given"]
            if n <= 16 or n % 64 == 0:
                logger.info("%s %s for %s: %+.0f MiB in %.1f ms (%.1f ms since it was asked); ids %s and %d rows of the check stand = %.0f MiB, %.0f of the %.0f booked MiB are the lend's (n=%d, stranded %d)", MARK,
                            "pages" if job.kind == "map" else "pages back", job.cause, (1 if job.kind == "map" else -1) * abs(job.bytes) / MIB, job.ms, (time.perf_counter() - job.t_submit) * 1e3, sorted(self.ids), self.rows,
                            (self.bytes_of(len(self.ids), self.rows) + self.ring_on) / MIB, self.idle_bytes() / MIB, self.booked_bytes / MIB, n, self.count["stranded"])
        self._book()

    def barrier(self, timeout_s: float = 30.0) -> None:
        """Nobody maps or gives back a page behind this until the scheduler's thread asks for it again: whoever writes over all slots at once (a flush) must neither meet one whose pages are on their way out, nor one
        between two pages. A job that does not end is no reason to write all the same: TimeoutError."""
        job = self.job
        if job is not None and not job.done_ev.wait(timeout_s):
            raise TimeoutError(f"{MARK}: the pages of {job.seats} seats ({job.kind}) are not settled after {timeout_s:.0f} s: nothing is written over them")
        self.drain()

    def ensure(self, bs: int) -> None:
        """The last look before a round of ``bs`` requests: their rows have pages. (The admission sees to it. If it ever did not, they are made here, and it is said.)"""
        self._ring_live()
        if not self.row_bytes or bs <= self.rows and (self.job is None or self.job.kind == "map" or bs <= self.job.seats):
            return
        job = self.job
        if job is not None:
            job.done_ev.wait(30.0)
            self.drain()
        if bs > self.rows:
            logger.error("%s a round of %d requests with pages for %d rows of the check: they are made now", MARK, bs, self.rows)
            self.mapper.ops.rows.set_mapped(bs)
            self.rows = bs


_RT: Dict[str, Any] = {"rt": None, "tried": False}


def runtime() -> Optional[SeatPages]:
    return _RT["rt"]


def idle_mib_for_lend() -> float:
    rt = _RT["rt"]
    return 0.0 if rt is None else rt.idle_bytes() / MIB


def coming_mib_for_lend() -> float:
    rt = _RT["rt"]
    return 0.0 if rt is None else rt.coming_bytes() / MIB


def most_levels() -> Optional[int]:
    """The levels of experts that may stand at the most while a request waits for a seat (:class:`OwnersPart`); None = as many as the lend's own reckoning allows."""
    rt = _RT["rt"]
    return None if rt is None else rt.owner.most


def barrier() -> None:
    """:meth:`SeatPages.barrier`, where the pages of the seats follow the requests."""
    rt = _RT["rt"]
    if rt is not None:
        rt.barrier()


def pending_mib() -> float:
    rt = _RT["rt"]
    return 0.0 if rt is None else rt.pending_bytes() / MIB


def _lent_levels() -> int:
    from flliper.srt import formhp_lend_rows as _lr

    lend = _lr._INSTALLED["lend"]
    return 0 if lend is None or lend.disabled else int(lend.lent_levels())


def _level_mib() -> float:
    from flliper.srt import formhp_lend_rows as _lr

    lend = _lr._INSTALLED["lend"]
    return 1.0 if lend is None else float(lend.level_bytes) / MIB


def _giving_back() -> bool:
    """Is a give-back of lent levels on its way?"""
    from flliper.srt import formhp_lend_rows as _lr

    lend = _lr._INSTALLED["lend"]
    return lend is not None and (bool(lend.draining) or lend.back_job is not None)


def _in_run(sched: Any) -> bool:
    """Does the C++ engine send the rounds out at the moment?"""
    st = getattr(sched, "__dict__", {}).get("_cxxrun")
    try:
        return st is not None and bool(st.active())
    except Exception:  # noqa: BLE001 -- (nobody can tell: as if it did)
        return True


def _begin(sched: Any) -> Optional[SeatPages]:
    """Once, behind the detach: the pool lies in one piece and more than one seat can run."""
    if not _sc.by_id():
        _RT["tried"] = True
        return None
    from flliper.srt.formhp_detach import host_is_detached

    if not host_is_detached():
        return None
    _RT["tried"] = True
    alloc, cap = _sc._STATE.get("allocator"), max(1, int(getattr(sched, "max_running_requests", 0) or 1))
    rows = _one.rows()
    if not on() or alloc is None:
        logger.info("%s OFF: %s", MARK, f"{ENV}=0" if not on() else "the state pool has no allocator of ids")
        return None
    from flliper.srt import formhp_kv_index_vmm as _kiv
    from flliper.srt.formhp_lend_rows import driver_free_mib
    from flliper.srt.formhp_vram_rest import user_reserve_mib

    def free_mib() -> Optional[float]:
        free = driver_free_mib()
        return None if free is None else free - _kiv.laying_mib()                # (rows of the pool on their way are free at the driver still)

    ring = _fs.ring_of(zero=_fs._zero_range)
    rt = SeatPages(cap, alloc, Mapper(PieceOps(rows, ring=ring), notify=_fs._wake), ring=ring, rounds=lambda: _fs.on_rounds_stream(sched), in_run=lambda: _in_run(sched), slot_bytes=_sc.one_piece().bytes, row_bytes=0 if rows is None else rows.row_bytes, spare=max(0, int(_sc._STATE["hot"]) - cap),
                   fence=lambda: _fs._stream_fence(sched), free_mib=free_mib, lent=_lent_levels, reserve=user_reserve_mib, level_mib=_level_mib, giving=_giving_back,
                   others=lambda: _fs._live_count(sched) > 0)
    _RT["rt"] = rt
    logger.info("%s ON: %d seats, %.0f MiB each (a slot %.0f, a row of the check %.0f), the K/V ring %s, %.0f MiB booked; the pages follow the requests, what nobody needs is lent", MARK, cap, rt.bytes_of(1, 1) / MIB,
                rt.slot_bytes / MIB, rt.row_bytes / MIB, "of one size" if ring is None else f"{rt.ring_bytes(1) / MIB:.0f} to {rt.ring_bytes(cap) / MIB:.0f} MiB", rt.booked_bytes / MIB)
    return rt


def scheduler_tick(sched: Any) -> None:
    """Every round, on the host, before the lend looks at what is idle."""
    rt = _RT["rt"]
    if rt is None:
        rt = None if _RT["tried"] else _begin(sched)
        if rt is None:
            return
    from flliper.srt.formhp_scheduler_hooks import reads_next

    rt.tick(_fs._live_count(sched) + len(reads_next(sched)))


def admission_cap(sched: Any, running: int) -> Optional[int]:
    """``Scheduler.get_num_allocatable_reqs``: at most so many requests at once; None = the pages do not follow them."""
    rt = _RT["rt"]
    if rt is None:
        return None
    from flliper.srt.formhp_scheduler_hooks import reads_next

    return rt.want(int(running) + len(reads_next(sched)) + (1 if getattr(sched, "chunked_req", None) is not None else 0))


def reset_for_tests() -> None:
    _RT.update(rt=None, tried=False)
    _TRIM[0] = float("-inf")
