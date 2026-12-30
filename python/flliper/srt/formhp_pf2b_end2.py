# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-end2-1109 A12.1: the board side of the TWO-PHASE END of a PF2b episode (STOP -> FREE).

Spec: (Zwei-Phasen-END). Phase 1 STOP is the END record itself (flag END2 in its cell): every
rank that applies END(e) stops writing into foreign memory of episode e, finishes its own queued GPU work by EVENT, fences and unmaps every
foreign mapping, and only then writes its STOP word here and rings. Phase 2 FREE needs no second record: every OWNER (5090 = rank 0, the 3080s
= ranks 1, 2) frees its region as soon as EVERY writer of that region shows STOP >= e on this page (quorum). A dead writer (DEAD_NS) means the
owner KEEPS the region (KEPT) -- never freed on suspicion.

The page lies in the detach board (MAP_SHARED, every process of the boot maps it already), BEHIND the ack-bell page::

    E(W) = 64 + 256 * W + 64
    E+0   u64 MAGIC   = 0x32444E4542324650 (b"PF2BEND2" LE)   -- written by the creator LAST
    E+8   u64 WORLD   = W
    E+16  u64 VERSION = 3   (3 = ONE verdict word per rank: STOP and FAILED episodes together; DEAD_NS is the host's alone)
    E+24  u64 END_SEQ the highest episode whose END the host has SENT (R1; only the host writes it; 0 = none)
    E+32  32 B 0
    E+64+64*r (64 B per rank r):
      +0  u64 VERDICT  bits 0-29 STOP episode (highest episode whose phase 1 rank r PROVED complete; 0 = none), bits 32-61 FAILED episode (highest
                       episode whose phase 1 r could NOT prove; 0 = none), bits 30-31 / 62-63 reserved 0. Only rank r writes; both halves monotone
                       (max), a read-modify-write under the process lock; ONE 8-byte store / ONE 8-byte load, so a reader sees both halves of ONE
                       writer state -- there is no load order to get wrong.
      +8  u64 FREED   highest episode whose OWN region r freed (r = 0, 1, 2); only r writes
      +16 u64 KEPT    highest episode whose own region r KEEPS (a writer FAILED or died; final); only r writes
      +24 u64 DEAD_NS death verdict over r (CLOCK_MONOTONIC ns); only the HOST writes it (PeerHealthMonitor); 0 = alive. NO FAILED bit any more.
      +32 sem_t (32 B) RANK BELL of r (pshared, start 0): anybody may post; exactly ONE thread waits: r's close thread (a 3080) or, for r = 0,
          the host's side job J (review P5: never the board's semaphore, which belongs to the A15 dispatcher).

Assumptions the proof rests on (review end2-v3 A0, written out):
  A0  A numpy get / set of ONE element of an aligned, "behaved" ``uint64`` array is ONE 8-byte ``mov`` (``UINT64_setitem`` stores ``*(npy_uint64*)p
      = v``; the scalar path copies 8 bytes with a constant ``memcpy`` the compilers emit as one ``mov``). C does not promise it, the house already
      relies on it (the V100 household word "ONE aligned u64 store (no torn word)"). AMD64 Architecture Programmer's Manual Vol. 2 section 7.3.2:
      naturally aligned loads / stores up to a quadword on cacheable memory are atomic. The rig CPU is a Ryzen 9 5950X (Zen 3, AMD64 model).
      Hence ``verdict()`` is ONE element load and ``set_stop`` / ``set_failed`` ONE element store; nothing else touches the verdict word (AST test).
  A0b AMD64 APM Vol. 2 section 7.2: stores of one processor become visible in program order, loads are not reordered with loads, and the store order
      is the same for every observer (this is also what makes the chain "K reads the V100's verdict -> stores FREED/KEPT -> J reads FREED/KEPT -> J
      reads the V100's verdict and sees it" transitive). So: a rank stores its VERDICT BEFORE its KEPT / FREED (``note_failed``), and every reader loads
      FREED / KEPT / DEAD BEFORE the verdict word (``answered``, ``owner_kept``, ``quorum``, the host's scan). ``sem_post`` / ``sem_wait`` are locked
      instructions (full barriers). No device ever writes these words (W0); they are CPU stores into MAP_SHARED host RAM, not BAR1 postings.

Design. A FAILED(e) is never zeroed (a "reset" at the next ARM resets the SIDE state only): the word binds episode e, so a
reader still deciding e can never lose it, and for e' > e it is without effect. The quorum looks at FAILED BEFORE STOP; a FAILED newer than the
episode asked about (``fa > e``) is ORDER (unreachable under B2: held, named). One verdict per (rank, episode) (I-0), and a rank writes no verdict
for e' while an older episode it held something of is still open (I-1: ``begin``).

Lost-wakeup free: the verdict / FREED / KEPT words are STORED before the post (glibc ``sem_post`` is a release, ``sem_wait`` an acquire, x86-TSO on top);
the waiter reads the words only after its drain (or after a generation jump): drain -> check -> wait.

Importable WITHOUT flliper (stdlib + numpy + ctypes; the V100 peer loads it by PATH under ``python -I``): NO flliper import, not even lazy
(AST test in test_formhp_pf2b_end2_1109). The board-bell layout is re-stated here (formhp_ack_bell: BOARD_HDR 64, BOARD_SLOT 256, BELL_BYTES 64,
BELL_SEM_OFF 32); the test compares both sides.
"""

from __future__ import annotations

import ctypes
import logging
import os
import struct
import threading
import time
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-END2"
MAGIC = 0x32444E4542324650   # b"PF2BEND2" little endian
#: 3 (end2-v3-1109): one verdict word per rank (STOP + FAILED episodes), DEAD_NS the host's alone. A copy of this module at another version fails
#: to ATTACH -- named by :meth:`End2Page.probe` -- instead of attaching silently to a page whose words it reads differently.
VERSION = 3
HDR = 64
SLOT = 64
OFF_VERDICT, OFF_FREED, OFF_KEPT, OFF_DEAD, OFF_SEM = 0, 8, 16, 24, 32
OFF_STOP = OFF_VERDICT                        # alias (the STOP half lives in the verdict word)
#: header word (page byte 24, inside the reserved 40 B): the highest episode whose END the HOST has sent (R1) -- a 3080 inside a stage pass reads it
#: at its checkpoints (one CPU load) and ends the pass cleanly instead of waiting for the control record, which it can only apply at a round boundary
OFF_HDR_END = 24
EP_MASK = 0x3FFFFFFF
FAILED_SHIFT = 32
RESERVED_MASK = (3 << 30) | (3 << 62)
ENV = "FLLIPER_FORMHP_PF2B_END2"
#: the board layout this page sits behind (re-stated; formhp_ack_bell BOARD_HDR / BOARD_SLOT / BELL_BYTES / BELL_SEM_OFF)
BOARD_HDR = 64
BOARD_SLOT = 256
BELL_BYTES = 64
BELL_SEM_OFF = 32


def on() -> bool:
    """``FLLIPER_FORMHP_PF2B_END2`` (default ON; 0 = A11 + B1: no board page, END without the flag)."""
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def ep(episode: int) -> int:
    """The episode as the job word carries it (``split_job``): 30 bits."""
    return int(episode) & EP_MASK


def page_offset(world: int) -> int:
    """Byte offset of the END2 page in the board: behind the slots and the bell page."""
    return BOARD_HDR + BOARD_SLOT * int(world) + BELL_BYTES


def page_bytes(world: int) -> int:
    return HDR + SLOT * int(world)


def bell_sem_offset(world: int) -> int:
    """Byte offset of the BOARD bell's sem_t (formhp_ack_bell.bell_offset + BELL_SEM_OFF)."""
    return BOARD_HDR + BOARD_SLOT * int(world) + BELL_SEM_OFF


_LIBC: Any = None


def _libc() -> Any:
    global _LIBC
    if _LIBC is None:
        lib = ctypes.CDLL("libc.so.6", use_errno=True)
        lib.sem_post.argtypes = [ctypes.c_void_p]
        lib.sem_post.restype = ctypes.c_int
        lib.sem_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint]
        lib.sem_init.restype = ctypes.c_int
        lib.sem_trywait.argtypes = [ctypes.c_void_p]
        lib.sem_trywait.restype = ctypes.c_int
        _LIBC = lib
    return _LIBC


class Quorum(NamedTuple):
    """The answer of :meth:`End2Page.quorum`: ``ok`` = every writer proved its phase 1 of the episode; ``missing`` = no verdict yet (``dead`` of them
    carry the host's death verdict); ``failed`` = the writer FAILED exactly this episode; ``order`` = a verdict newer than the episode (or a corrupt
    word): unreachable under B2, held and named."""
    ok: bool
    missing: List[int]
    dead: List[int]
    failed: List[int]
    order: List[int]

    def wake(self) -> bool:
        """The waiters' predicate (J, K): stop waiting -- proven, or it will never come."""
        return bool(self.ok or self.failed or self.order or self.dead)


#: ONE lock and ONE open-episode set per PROCESS, even if this file is loaded twice under two names (a second copy would otherwise get a second lock
#: and lose a read-modify-write of the FAILED half): the shared state lives on the ``threading`` module object (review P9; test T22). The lock covers
#: ONLY the read-modify-write of the words and ``sem_post`` -- never logging, never object lists (the round thread of a 3080 / V100 takes it too).
_SHARED = getattr(threading, "_pf2b_end2_shared", None)
if _SHARED is None:
    _SHARED = {"lock": threading.RLock(), "open": set()}
    threading._pf2b_end2_shared = _SHARED          # type: ignore[attr-defined]
_LOCK = _SHARED["lock"]


class End2Page:
    """The END2 page of a mapped board. ``mm`` = the board's mmap (kept alive here), ``base`` = the page's byte offset."""

    def __init__(self, mm: Any, world: int, base: int):
        self.mm = mm
        self.world = int(world)
        self.base = int(base)
        self._u64 = np.frombuffer(mm, dtype=np.uint64)
        self._cells: List[Any] = []     # ctypes anchors of the rank sems (keep the buffer exports alive)
        self._bell_cell = None
        self._lib = _libc()
        for r in range(self.world):
            self._cells.append(ctypes.c_char.from_buffer(mm, self._slot(r) + OFF_SEM))
        self._bell_cell = ctypes.c_char.from_buffer(mm, bell_sem_offset(self.world))
        self.posts = 0       # posts issued by THIS process (STOP-Zeile ``posts=``)
        self.post_fails = 0

    # -- layout --------------------------------------------------------------------------------------------------------------------------
    def _slot(self, r: int) -> int:
        if not 0 <= int(r) < self.world:
            raise IndexError(f"{MARK}: rank {r} outside the board's world {self.world}")
        return self.base + HDR + SLOT * int(r)

    def _w(self, r: int, off: int) -> int:
        return (self._slot(r) + off) // 8

    # -- creator / opener ----------------------------------------------------------------------------------------------------------------
    @classmethod
    def init_at(cls, mm: Any, world: int) -> "End2Page":
        """Creator (the board's rank 0, before any other process maps it): zero the page, ``sem_init(pshared=1, 0)`` per rank, MAGIC LAST."""
        base = page_offset(world)
        need = base + page_bytes(world)
        if len(mm) < need:
            raise OSError(22, f"{MARK}: the mapping holds {len(mm)} B, the END2 page needs {need}")
        mm[base: base + page_bytes(world)] = b"\0" * page_bytes(world)
        page = cls(mm, world, base)
        for r in range(int(world)):
            if _libc().sem_init(ctypes.addressof(page._cells[r]), 1, 0) != 0:
                err = ctypes.get_errno()
                raise OSError(err, f"{MARK}: sem_init(pshared=1) of rank {r} failed: {os.strerror(err)}")
        mm[base + 8: base + 16] = struct.pack("<Q", int(world))
        mm[base + 16: base + 24] = struct.pack("<Q", VERSION)
        mm[base: base + 8] = struct.pack("<Q", MAGIC)
        return page

    @classmethod
    def probe(cls, mm: Any, world: int) -> Tuple[Optional["End2Page"], str]:
        """The page of a mapped board and, when there is none, WHY (never silent): ``"file N B < need M"``, ``"magic"``, ``"world page=X module=Y"``,
        ``"VERSION page=X module=Y"``. ``(page, "")`` on success."""
        base = page_offset(world)
        need = base + page_bytes(world)
        if len(mm) < need:
            return None, f"file {len(mm)} B < need {need}"
        magic, w, ver = struct.unpack("<QQQ", bytes(mm[base: base + 24]))
        if magic != MAGIC:
            return None, "magic"
        if w != int(world):
            return None, f"world page={w} module={int(world)}"
        if ver != VERSION:
            return None, f"VERSION page={ver} module={VERSION}"
        return cls(mm, world, base), ""

    @classmethod
    def attach(cls, mm: Any, world: int) -> Optional["End2Page"]:
        """The page of a mapped board; None when it does not carry this module's version (``probe`` says why)."""
        return cls.probe(mm, world)[0]

    # -- words (CPU reads and single aligned u64 stores) ---------------------------------------------------------------------------------
    def verdict_raw(self, r: int) -> int:
        return int(self._u64[self._w(r, OFF_VERDICT)])

    def verdict(self, r: int) -> Tuple[int, int]:
        """``(st, fa)`` of rank ``r`` from ONE 8-byte load: the STOP episode and the FAILED episode (0 = none)."""
        v = self.verdict_raw(r)
        return v & EP_MASK, (v >> FAILED_SHIFT) & EP_MASK

    def corrupt(self, r: int) -> bool:
        """A reserved bit of the verdict word is set (a foreign or damaged page): never read as free."""
        return bool(self.verdict_raw(r) & RESERVED_MASK)

    def stop(self, r: int) -> int:
        return self.verdict(r)[0]

    def failed_ep(self, r: int) -> int:
        return self.verdict(r)[1]

    def freed(self, r: int) -> int:
        return int(self._u64[self._w(r, OFF_FREED)])

    def kept(self, r: int) -> int:
        return int(self._u64[self._w(r, OFF_KEPT)])

    def dead(self, r: int) -> int:
        return int(self._u64[self._w(r, OFF_DEAD)])

    def _set_max(self, r: int, off: int, e: int) -> None:
        e = ep(e)
        i = self._w(r, off)
        with _LOCK:
            if e > int(self._u64[i]):
                self._u64[i] = e

    def set_stop(self, r: int, e: int) -> None:
        """RMW of the STOP half (max); the FAILED half is kept. One 8-byte store under the process lock (re-entrant)."""
        i = self._w(r, OFF_VERDICT)
        with _LOCK:
            v = int(self._u64[i])
            if ep(e) > (v & EP_MASK):
                self._u64[i] = (v & ~EP_MASK & 0xFFFFFFFFFFFFFFFF) | ep(e)

    def set_failed(self, r: int, e: int) -> None:
        """RMW of the FAILED half (max); the STOP half is kept."""
        i = self._w(r, OFF_VERDICT)
        with _LOCK:
            v = int(self._u64[i])
            if ep(e) > ((v >> FAILED_SHIFT) & EP_MASK):
                self._u64[i] = (v & ~(EP_MASK << FAILED_SHIFT) & 0xFFFFFFFFFFFFFFFF) | (ep(e) << FAILED_SHIFT)

    def set_freed(self, r: int, e: int) -> None:
        self._set_max(r, OFF_FREED, e)

    def set_kept(self, r: int, e: int) -> None:
        self._set_max(r, OFF_KEPT, e)

    def _end_word(self) -> int:
        return int(self._u64[(self.base + OFF_HDR_END) // 8])

    def end_seq(self) -> int:
        """R1: the highest episode whose END the host sent (low 32 bits of the header word; one CPU load)."""
        return self._end_word() & 0xFFFFFFFF

    def end_abort(self) -> bool:
        """R1: that END was an ABORT / CANCEL (bit 32 of the word) -- the stage checkpoints end a pass only for those; a DONE / BREAK END finds no pass."""
        return bool(self._end_word() >> 32)

    def set_end(self, e: int, abort: bool = False) -> None:
        """R1, host only, AFTER the END record went out: the episode (monotone) and whether it was an abort, one aligned u64 store."""
        i = (self.base + OFF_HDR_END) // 8
        cur = int(self._u64[i])
        if ep(e) > (cur & 0xFFFFFFFF) or (ep(e) == (cur & 0xFFFFFFFF) and abort and not cur >> 32):
            self._u64[i] = (int(bool(abort)) << 32) | ep(e)

    def set_dead(self, r: int, ns: int) -> None:
        """Only the host (PeerHealthMonitor): the death verdict over ``r`` (CLOCK_MONOTONIC ns, never 0)."""
        self._u64[self._w(r, OFF_DEAD)] = max(1, int(ns))

    # -- bells ---------------------------------------------------------------------------------------------------------------------------
    def sem_addr(self, r: int) -> int:
        return ctypes.addressof(self._cells[int(r)])

    def post(self, r: int) -> bool:
        """``sem_post`` on rank ``r``'s bell."""
        ok = self._lib.sem_post(ctypes.c_void_p(self.sem_addr(r))) == 0
        self.posts += 1
        if not ok:
            self.post_fails += 1
        return ok

    def post_board(self) -> bool:
        """``sem_post`` on the BOARD bell (formhp_ack_bell: the host's A15 dispatcher waits on it)."""
        ok = self._lib.sem_post(ctypes.c_void_p(ctypes.addressof(self._bell_cell))) == 0
        self.posts += 1
        if not ok:
            self.post_fails += 1
        return ok

    def drain(self, r: int) -> int:
        """Take the stale posts of rank ``r``'s bell (words are read after this: drain -> check -> wait)."""
        n = 0
        while self._lib.sem_trywait(ctypes.c_void_p(self.sem_addr(r))) == 0:
            n += 1
        return n

    # -- the quorum ----------------------------------------------------------------------------------------------------------------------
    def quorum(self, writers: Sequence[int], e: int) -> Quorum:
        """Per writer, FAILED before STOP (one load of its verdict word): ``fa == e`` -> failed; ``fa > e`` or a reserved bit -> order (held, named);
        ``st >= e`` -> proven; else missing (``dead`` = missing and the host's death verdict stands). ``ok`` = nothing missing / failed / order."""
        e = ep(e)
        missing: List[int] = []
        dead: List[int] = []
        failed: List[int] = []
        order: List[int] = []
        for w in writers:
            w = int(w)
            dd = self.dead(w)                     # A0b: DEAD before the verdict word
            raw = self.verdict_raw(w)
            st, fa = raw & EP_MASK, (raw >> FAILED_SHIFT) & EP_MASK
            if raw & RESERVED_MASK or fa > e:
                order.append(w)
            elif fa == e:
                failed.append(w)
            elif st >= e:
                continue
            else:
                missing.append(w)
                if dd != 0:
                    dead.append(w)
        return Quorum(not (missing or failed or order), missing, dead, failed, order)

    def answered(self, r: int, e: int) -> bool:
        """The host's C2 over an OWNER: ``r`` has decided its region of ``e`` (FAILED, KEPT, FREED) or is dead. LOAD ORDER (A0b): the answer words first,
        the verdict word LAST -- a FREED that is visible implies the FAILED stored before it is visible."""
        e = ep(e)
        freed, kept, dead = self.freed(r), self.kept(r), self.dead(r)
        return bool(freed >= e or kept >= e or dead != 0 or self.verdict(r)[1] >= e)

    def owner_kept(self, r: int, e: int) -> bool:
        """Precedence of HOLDING over FREED: ``r`` failed or kept its region of ``e`` (even if a FREED of the same episode also stands). Loads KEPT
        before the verdict word (A0b)."""
        e = ep(e)
        kept = self.kept(r)
        return bool(kept >= e or self.verdict(r)[1] >= e)

    def close(self) -> None:
        """Drop the buffer exports (a closing board); the mapping itself is the board's."""
        self._cells = []
        self._bell_cell = None
        self._u64 = None  # type: ignore[assignment]


# -- the process's page (one board per process) --------------------------------------------------------------------------------------------
_P: Dict[str, Any] = {"page": None, "rank": None}


def register(page: Optional[End2Page], rank: int) -> None:
    """Once per process: this process's page and board rank."""
    _P["page"] = page
    _P["rank"] = int(rank)


def page() -> Optional[End2Page]:
    return _P["page"]


# formhp-pf2b-keptlate-1201 (451): the regions of a FAILED episode go back once every rank has PROVEN itself clean behind it.
# Z1E79 (1d8fd938d7) 01.12.: two stage passes had failed (a test's failures on v100b / v100a; the server stayed up, (449) /
# (450)) -- and every card kept its region of both episodes "for the rest of the boot": "KEPT card=3080a rank=1 episode=2 ... mib=101.3",
# "KEPT card=3080a rank=1 episode=4 ... mib=101.3" (the same on 3080b; the 5090 2 x 259.7 MiB, the V100 122.1 / 119.1). The 3080a then had
# 443 MiB free instead of 645, and today's path of the next request ran 1824 passes of 64 rows in 900 s: "FORMHP-CHUNK-FIT rows=64 cap=16384
# ... peer1 binds 64 rows (free 443 + trimmable 134 - HARD line ... = 177 MiB; measured price 264 + 0.0391 MiB/row ...; BELOW ONE PAGE: runs
# one page, the card cannot carry more)" -- 130 tokens/s, the client gave up. ONE kept region (544 MiB free) already narrows every pass.
# The regions are kept because the failed rank's work "may still write into" them. What ends that doubt is on the page: a rank writes the
# STOP of a LATER episode only behind (a) the non-blocking proof at its reset that every event recorded behind the failed work has fired
# (WorkerStageService._end2_reset; a rank that cannot prove it says FAILED for the new episode instead, also when it holds nothing of it)
# and (b) a full drain + fence of its streams in that later episode. So: STOP > e on EVERY rank of the world = nothing of episode e is
# queued anywhere any more; the owners free their kept regions of e, the host its own and the account's items.
KEPT_LATE_ENV = "FLLIPER_FORMHP_PF2B_KEPT_LATE_RELEASE"


def kept_late_on() -> bool:
    return str(os.environ.get(KEPT_LATE_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def late_proven(pg: Any, ranks: Sequence[int], e: int) -> bool:
    """(451) every rank of ``ranks`` has written the STOP of an episode LATER than ``e`` (never a dead rank, never a word with a reserved
    bit). One load of each rank's verdict word and death word; never raises (unreadable = not proven)."""
    try:
        e = ep(e)
        rs = [int(r) for r in ranks]
        if not rs:
            return False
        for r in rs:
            if pg.dead(r) != 0:
                return False
            raw = int(pg.verdict_raw(r))
            if raw & RESERVED_MASK or (raw & EP_MASK) <= e:
                return False
        return True
    except Exception:  # noqa: BLE001 -- an unreadable page proves nothing
        return False


def rank() -> Optional[int]:
    return _P["rank"]


#: episodes this process has BEGUN a phase 1 for and not yet given a verdict (I-1 tripwire): a verdict for e' is refused while an older one is open
_OPEN: Set[int] = _SHARED["open"]


def reset_for_tests() -> None:
    _P.update(page=None, rank=None)
    with _LOCK:
        _OPEN.clear()


def begin(e: int) -> None:
    """Phase 1 of ``e`` starts on this rank (it holds something of it): ``e`` is open until its verdict (I-1). A NO-OP when this rank already gave a
    verdict for ``e`` or a newer episode (``max(st, fa) >= e``): a duplicate / late END never re-opens an episode (review P3.3)."""
    e = ep(e)
    p, r = _P["page"], _P["rank"]
    with _LOCK:
        if p is not None and r is not None and max(p.verdict(r)) >= e:
            return
        _OPEN.add(e)


def open_episodes() -> List[int]:
    with _LOCK:
        return sorted(_OPEN)


def _post_owners(p: "End2Page", r: int, owners: Sequence[int]) -> None:
    for o in owners:
        if int(o) != int(r) and 0 <= int(o) < int(p.world):   # a rank outside this board's world (a 3-rank test board has no V100 bells) is no waiter
            p.post(int(o))


#: v100lend-host-1110 (lazy2 17ff12bb8 DF1): the ranks whose RANK BELL a verdict (STOP / FAILED) rings by default: the host (0), the 3080s (1, 2) AND the V100 seats (3 = v100a,
#: 4 = v100b). A V100 frees its per-episode window behind the writers' quorum and sleeps in ``sem_wait`` on ITS rank bell (``End2Page.sem_addr(rank)``, the field ``post(rank)``
#: serves -- never the board bell): without the post its pause after the END would never end (no further record comes). The post is made AFTER the verdict word is stored.
VERDICT_OWNERS = (0, 1, 2, 3, 4)


def note_stop(e: int, owners: Sequence[int] = VERDICT_OWNERS) -> bool:
    """Phase 1 PROVED complete on this rank: the STOP half of its verdict word = e, then the rank bell of every owner (!= this rank; rank 0 = the host's
    side job J, its ONE consumer -- never the board's semaphore, review P5). The store comes BEFORE the posts. False = no page registered, or STOP was
    not written: I-0 (this rank already FAILED ``e``) or I-1 -- an older episode is still open: the verdict a refusal would leave missing would hang
    every waiter for ever (they wait without a deadline), so the SAFE direction is written instead: FAILED(e) (line ``END2-ORDER``), which closes every
    open episode <= e (readers of the older one see ``fa > e'`` = order and hold; readers of ``e`` see failed). Idempotent for a repeated STOP(e)."""
    p, r = _P["page"], _P["rank"]
    if p is None or r is None:
        return False
    e = ep(e)
    outcome = "stop"
    with _LOCK:
        st, fa = p.verdict(r)
        if fa >= e:
            outcome = "already-failed"
        else:
            older = sorted(o for o in _OPEN if o < e)
            if older:
                p.set_failed(r, e)
                outcome = "order"
                for o in older:
                    _OPEN.discard(o)
            else:
                p.set_stop(r, e)
        _OPEN.discard(e)
    if outcome == "already-failed":
        logger.error("%s END2-ORDER rank=%d episode=%d STOP: it already FAILED episode %d (one verdict per episode) -- STOP not written", MARK, r, e, fa)
        return False
    if outcome == "order":
        logger.error("%s END2-ORDER rank=%d episode=%d open=%s: older episode(s) still open when STOP was due -- FAILED(%d) written instead (safe: no waiter "
                     "hangs, every region is held)", MARK, r, e, older, e)
    _post_owners(p, r, owners)
    return outcome == "stop"


def note_failed(e: int, why: str = "", owners: Sequence[int] = VERDICT_OWNERS, kept: Optional[str] = None) -> bool:
    """Phase 1 of episode ``e`` could NOT be proven on this rank (its drain / fence failed): its STOP is NEVER written; it says so, for THIS episode,
    on the END2 page only. Order (A0b; one lock, posts after): 1. the FAILED half of the verdict word = e; 2. an owner's own region verdict --
    ``kept="kept"`` (KEPT) or ``kept="freed"`` ("I hold nothing of e"); 3. the rank bells of the owners (without this rank; NOT the board's semaphore).
    FAILED is the safe direction and is NEVER refused (the open-episode set never blocks it); the process's global peer-health state is never touched
    (no set_state, no note_dead): decode goes on. False = no page, or STOP(e) already stands (I-0: a proven verdict is not revoked)."""
    p, r = _P["page"], _P["rank"]
    if p is None or r is None:
        return False
    e = ep(e)
    with _LOCK:
        st, fa = p.verdict(r)
        if st >= e and fa < e:
            revoked = st
        else:
            revoked = 0
            p.set_failed(r, e)                    # the verdict FIRST ...
            if kept == "kept":
                p.set_kept(r, e)                  # ... then KEPT / FREED (a reader that sees them loads the verdict AFTER them and sees FAILED)
            elif kept == "freed":
                p.set_freed(r, e)
            for o in [x for x in _OPEN if x <= e]:
                _OPEN.discard(o)
    if revoked:
        logger.error("%s END2-ORDER rank=%d episode=%d FAILED: it already STOPped episode %d (one verdict per episode) -- FAILED not written", MARK, r, e,
                     revoked)
        return False
    _post_owners(p, r, owners)
    return True


def note_freed(e: int, owners: Sequence[int] = (0,)) -> bool:
    """An owner FREED its region of ``e`` (phase 2): FREED = e under the lock (never a bare ``set_freed`` from a second thread: a read-modify-write
    race could let FREED fall back and J sleep for ever), then the post to the host's J. False = no page."""
    p, r = _P["page"], _P["rank"]
    if p is None or r is None:
        return False
    p.set_freed(r, e)
    _post_owners(p, r, owners)
    return True


def note_kept(e: int, owners: Sequence[int] = (0,)) -> bool:
    """An owner KEEPS its region of ``e`` (a writer FAILED or died): KEPT = e under the lock, then the post to the host's J."""
    p, r = _P["page"], _P["rank"]
    if p is None or r is None:
        return False
    p.set_kept(r, e)
    _post_owners(p, r, owners)
    return True


def note_end(e: int, abort: bool = False) -> bool:
    """R1, host: END(e) went out -> END_SEQ (+ the abort bit; no post: nobody sleeps on it, the readers are the stage checkpoints). False = no page."""
    p = _P["page"]
    if p is None:
        return False
    p.set_end(e, abort)
    return True


def note_dead(r: int) -> bool:
    """Host only (PeerHealthMonitor): the death verdict over ``r``; ring everybody so every waiter's predicate sees DEAD_NS. Never raises."""
    p = _P["page"]
    if p is None:
        return False
    try:
        p.set_dead(int(r), time.monotonic_ns())
        p.post_board()
        for o in range(p.world):
            p.post(o)
        return True
    except Exception:   # noqa: BLE001 - the health path never dies on a bell
        return False
