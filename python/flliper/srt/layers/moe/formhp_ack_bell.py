# SPDX-License-Identifier: Apache-2.0
"""formhp-taktfix-1108 ACK-BELL: the table record's ack as an EVENT for the host, not a 1-ms poll.

Regel 07.11. (Takt-Audit 1108 #7). The host's KV grow / chunk room waited for
the peers' ack of a cascade PREPARE in ``formhp_kv_elastic.await_prepare_ack`` with ``sleep(0.001)`` between two reads of the ack words, up
to FLLIPER_FORMHP_SWAP_YIELD_WAIT_S (0.5 s), on the SCHEDULER thread: up to 1 ms late per ack and ~1000 GIL re-entries per second while it
waited. The ack words lie in the host card's window (VRAM behind BAR1) -- no futex can sit on them. The event therefore travels beside them:

* ONE process-shared POSIX semaphore (``sem_t``, ``sem_init(pshared=1)``) in the detach board -- the MAP_SHARED page every process of the
  boot maps already (host, the 3080 peers, the external V100 peers; ``formhp_detach.DetachBoard`` / ``formhp_v100_peer.Board``). It sits
  behind the slots (``bell_offset(world)``): a board without it is one byte for byte as before.
* every PREPARE ack POSTS it after its flag LANDED (review B2: the host waits only while a PREPARE is the record in flight; COMMIT / LAND
  acks post nothing, so no tokens pile up for the drain): the V100 peer after its read-back of the flag word and the stream synchronize
  (``formhp_v100_peer.V100Peer._ack``); a 3080 peer on the ROUTE that carried the flag (``resolve_route``: LaneTransport.inner ->
  RoutedExchangeTransport.routes[host], review B1) -- bar1: read-back fence + ``cudaLaunchHostFunc(sem_post)`` in stream order behind the
  flag put; host-staged: the host function on its busy stream, or at once when the flag is a plain store; no wait on the peer's thread, no
  Python callback, glibc's ``sem_post`` runs on CUDA's host-function thread (``ring_after_flag``). An unknown route is "fail", never an
  early post.
* the host drains the stale posts, asks the ack words, and sleeps in ``sem_clockwait`` (GIL released by ctypes) until a post or its
  deadline -- each post wakes it at once. A post between the drain and the wait is COUNTED by the semaphore, never lost (lost-wakeup proof:
  drain -> check -> wait; a post after the check leaves a token the wait takes at once). A wake that does not find every ack reads again
  REREAD_N times REREAD_GAP_S apart (event-triggered, bounded) before it sleeps again. A failing semaphore (BellBroken) is named once and
  the process polls as before (review B6).
* a process that posts writes ``BELL_SLOT_MARK`` into its board slot (word 6, free so far) at its ``register`` (0 otherwise, and 0 again
  when it leaves: review B3); the host waits on the bell
  only while EVERY slot carries it -- a partner that would not post (switch 0 there, an older build) keeps the old poll, named once.

Switch ``FLLIPER_FORMHP_ACK_BELL`` (default ON; 0 = no bell page, no post, no fence, the old 1-ms poll: exactly as before).
Instrument: ``ackbell=`` in FORMHP-SWAP-SUMMARY (waits / at_entry / wakes / not_all / rereads / reread_hits / timeouts / drained /
waited_us p50,max / poll / broken), ``ackbell_peer=`` in the 3080's FORMHP-SWAP-PEER commit line (hostfunc / direct / fail / route), the
V100's "table record ... applied" line (posts / fails); ON lines ``FORMHP-ACK-BELL ON`` at the board, ``FORMHP-ACK-BELL PEER ... ON``
(route + mode) at a peer's first post.

The V100 peer imports this module's layout constants and switches (einecode S2: one definition) and posts with a stdlib-only ``sem_post``."""
from __future__ import annotations

import ctypes
import errno
import logging
import math
import os
import struct
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-ACK-BELL"
ENV = "FLLIPER_FORMHP_ACK_BELL"
#: qwen-1224, a switch of the live file: 0 = the 3080s' answers to a host with its inbox in two places ring nobody (start 14 to 16e), to measure what their ring is worth
SPLIT_ENV = "FLLIPER_FORMHP_ACK_BELL_SPLIT"
#: the bell page behind the board's slots: [u64 magic][24 B reserve][sem_t 32 B]
BELL_BYTES = 64
BELL_MAGIC = 0x4C4C45424B434146   # b"FACKBELL" little endian
BELL_SEM_OFF = 32
#: board slot word 6 (byte 48 of the 256-B slot) of a process that posts the bell after its acks
BELL_SLOT_WORD = 6
BELL_SLOT_MARK = 0x4B52414D4C4C4542   # b"BELLMARK" little endian
#: the board layout is formhp_detach's (_HDR 64, _SLOT 256; the V100 peer's Board imports the same two numbers)
from flliper.srt.formhp_detach import _HDR as BOARD_HDR  # noqa: E402
from flliper.srt.formhp_detach import _SLOT as BOARD_SLOT  # noqa: E402
CLOCK_MONOTONIC = 1


def bell_on() -> bool:
    """``FLLIPER_FORMHP_ACK_BELL`` (default ON; 0 = the old 1-ms poll, no bell page, no post)."""
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


ENV_ALL = "FLLIPER_FORMHP_ACK_BELL_ALL"


def bell_all_on() -> bool:
    """The ONE switch of the ack bell's kinds (7xc: merges formhp-pf2b-end2-1109 A12.16 ``..._ALL_KINDS`` and formhp-relocev-1109 S1a): ``FLLIPER_FORMHP_ACK_BELL_ALL``
    (default ON; 0 = only a PREPARE's ack rings, as before; the A12 END's resend rides the ack event). Host, 3080 and V100 read this name. Every ack of a table record (PREPARE, LAND,
    COMMIT, ROWS, STAGE, a NACK) posts the bell: a LAND / COMMIT ack is a host event too (the cascade's next step, a prefill held for the victims). The dispatcher
    consumes every post (``_dispatch_run``), ``wait_until`` drains before it waits -- the old reason for the PREPARE-only rule (tokens piling up) is gone. Needs the
    bell itself (``bell_on``)."""
    return bell_on() and str(os.environ.get(ENV_ALL, "1")).strip().lower() not in ("0", "false", "off", "no")


def bell_offset(world: int) -> int:
    return BOARD_HDR + BOARD_SLOT * int(world)


def slot_word(rank: int) -> int:
    """u64 index of ``rank``'s bell marker in the board."""
    return (BOARD_HDR + BOARD_SLOT * int(rank)) // 8 + BELL_SLOT_WORD


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


_LIBC: Any = None


def _libc() -> Any:
    global _LIBC
    if _LIBC is None:
        lib = ctypes.CDLL("libc.so.6", use_errno=True)
        for name in ("sem_post", "sem_trywait", "sem_wait"):
            getattr(lib, name).argtypes = [ctypes.c_void_p]
            getattr(lib, name).restype = ctypes.c_int
        lib.sem_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint]
        lib.sem_init.restype = ctypes.c_int
        lib.sem_timedwait.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Timespec)]
        lib.sem_timedwait.restype = ctypes.c_int
        lib.sem_getvalue.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        lib.sem_getvalue.restype = ctypes.c_int
        try:   # glibc >= 2.30: the deadline on CLOCK_MONOTONIC (a wall-clock step cannot stretch the wait)
            lib.sem_clockwait.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_Timespec)]
            lib.sem_clockwait.restype = ctypes.c_int
        except AttributeError:
            pass
        _LIBC = lib
    return _LIBC


class BellBroken(OSError):
    """The semaphore answered with an error other than a post / timeout / EINTR: this process stops waiting on it (the poll of before)."""


class Bell:
    """The process-shared semaphore at ``addr`` (inside a MAP_SHARED mapping kept alive by ``keep``)."""

    def __init__(self, addr: int, keep: Any = None):
        self.addr = int(addr)
        self._keep = keep
        self._lib = _libc()
        self._clockwait = getattr(self._lib, "sem_clockwait", None)

    # -- the page ------------------------------------------------------------------------------------------------------------------------
    @classmethod
    def init_at(cls, mm: Any, off: int) -> "Bell":
        """Creator (the board's rank 0, before any other process maps it): ``sem_init(pshared=1, 0)``, the magic LAST."""
        if len(mm) < off + BELL_BYTES:
            raise OSError(errno.EINVAL, f"{MARK}: the mapping holds {len(mm)} B, the bell needs {off + BELL_BYTES}")
        mm[off: off + BELL_BYTES] = b"\0" * BELL_BYTES
        cell = ctypes.c_char.from_buffer(mm, off + BELL_SEM_OFF)
        if _libc().sem_init(ctypes.addressof(cell), 1, 0) != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"{MARK}: sem_init(pshared=1) failed: {os.strerror(err)}")
        mm[off: off + 8] = struct.pack("<Q", BELL_MAGIC)
        return cls(ctypes.addressof(cell), keep=cell)

    @classmethod
    def attach(cls, mm: Any, off: int) -> Optional["Bell"]:
        """The bell of a mapped board, None when it has none (an older creator / switch 0 there)."""
        if len(mm) < off + BELL_BYTES or struct.unpack("<Q", bytes(mm[off: off + 8]))[0] != BELL_MAGIC:
            return None
        cell = ctypes.c_char.from_buffer(mm, off + BELL_SEM_OFF)
        return cls(ctypes.addressof(cell), keep=cell)

    # -- operations ----------------------------------------------------------------------------------------------------------------------
    def post(self) -> bool:
        return self._lib.sem_post(ctypes.c_void_p(self.addr)) == 0

    def value(self) -> int:
        v = ctypes.c_int(0)
        self._lib.sem_getvalue(ctypes.c_void_p(self.addr), ctypes.byref(v))
        return int(v.value)

    def drain(self) -> int:
        """Take every pending post (acks nobody waited for); the count."""
        n = 0
        while self._lib.sem_trywait(ctypes.c_void_p(self.addr)) == 0:
            n += 1
        return n

    def wait(self, timeout_s: float) -> bool:
        """Sleep until a post (True) or ``timeout_s`` (False). EINTR retries against the SAME absolute deadline. Any other error (EINVAL: a
        destroyed / foreign semaphore) raises :class:`BellBroken` -- never an immediate False the caller would loop on (review B6)."""
        if self._clockwait is not None:
            dl = time.clock_gettime(time.CLOCK_MONOTONIC) + max(0.0, float(timeout_s))
            ts = _Timespec(int(dl), int((dl % 1.0) * 1e9))
            call = lambda: self._clockwait(ctypes.c_void_p(self.addr), CLOCK_MONOTONIC, ctypes.byref(ts))  # noqa: E731
        else:
            dl = time.clock_gettime(time.CLOCK_REALTIME) + max(0.0, float(timeout_s))
            ts = _Timespec(int(dl), int((dl % 1.0) * 1e9))
            call = lambda: self._lib.sem_timedwait(ctypes.c_void_p(self.addr), ctypes.byref(ts))  # noqa: E731
        while True:
            if call() == 0:
                return True
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            if err == errno.ETIMEDOUT:
                return False
            raise BellBroken(err, f"{MARK}: sem_clockwait failed: {os.strerror(err)}")

    def wait_blocking(self) -> None:
        """A15 dispatcher: ``sem_wait`` -- sleeps in the kernel until a post (futex), no timeout, no period. EINTR retries; any other error raises
        :class:`BellBroken`."""
        while True:
            if self._lib.sem_wait(ctypes.c_void_p(self.addr)) == 0:
                return
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise BellBroken(err, f"{MARK}: sem_wait failed: {os.strerror(err)}")

    @property
    def post_fn(self) -> int:
        """glibc ``sem_post``'s address -- a ``void (*)(void*)`` for cudaLaunchHostFunc (its int return is ignored)."""
        return int(ctypes.cast(self._lib.sem_post, ctypes.c_void_p).value)




# ---------------------------------------------------------------------------------------------------------------------------------------
# the process's bell (one board per process)
# ---------------------------------------------------------------------------------------------------------------------------------------
_P: Dict[str, Any] = {"bell": None, "u64": None, "world": 0, "broken": None, "said_fallback": False, "said_peer": False,
                      "said_fail": False}
#: host: the waits of the window (reset by ``fmt``) and the boot totals
STATS: Dict[str, int] = {"waits": 0, "at_entry": 0, "wakes": 0, "not_all": 0, "rereads": 0, "reread_hits": 0, "timeouts": 0,
                         "drained": 0, "poll": 0, "broken": 0}
TOTALS: Dict[str, int] = dict(STATS)
_WAITED_US: deque = deque(maxlen=1024)
#: peer: posts after a PREPARE's ack flag (hostfunc = in stream order on CUDA's thread; direct = after a flag that is in the window already;
#: fail = not posted -- the host's wait for that record then ends at a later post or its deadline)
PEER_STATS: Dict[str, int] = {"hostfunc": 0, "direct": 0, "fail": 0}
#: formhp-relocev-1109 S1a: the same posts by the kind of the record they acked (peer side, boot totals); the host side counts the posts it saw by the kind of the
#: record in flight (``POSTS_KIND``, filled by the dispatcher through the kind provider the cascade registers)
PEER_KIND: Dict[str, int] = {}
POSTS_KIND: Dict[str, int] = {}
_PEER_ROUTE: Dict[str, str] = {"route": "-"}
#: review B1: after a wake that did not find every ack, the host reads the ack words again this many times, REREAD_GAP_S apart (event-
#: triggered, bounded: a post that overtook the landing of its own flag by a few us is caught here instead of at the deadline)
REREAD_N = 3
REREAD_GAP_S = 150e-6


def register_board(u64: Any, world: int, bell: Optional[Bell]) -> None:
    """``formhp_detach.DetachBoard`` of this process: its u64 view and its bell (None = none)."""
    _P.update(bell=bell, u64=u64, world=int(world))


def mark_slot(u64: Any, rank: int, on: bool = True) -> None:
    """``register``: this process posts after its PREPARE acks -> ``BELL_SLOT_MARK``; otherwise 0 (review B3: a slot never keeps the mark of
    an earlier process). Written only when the board has room for the word (it always has: word 6 lies inside the slot)."""
    u64[slot_word(rank)] = BELL_SLOT_MARK if on else 0


def process_bell() -> Optional[Bell]:
    return _P["bell"] if (bell_on() and _P["broken"] is None) else None


def reset_for_tests() -> None:
    stop_dispatch()
    _DISP.update(gen=0, posts=0, fails=0, last_t=0.0)
    _P.update(bell=None, u64=None, world=0, broken=None, said_fallback=False, said_peer=False, said_fail=False)
    for d in (STATS, TOTALS, PEER_STATS):
        for k in d:
            d[k] = 0
    PEER_KIND.clear()
    POSTS_KIND.clear()
    _DISP.pop("kind_fn", None)
    _PEER_ROUTE["route"] = "-"
    _WAITED_US.clear()


def unmarked_slots() -> list:
    u64, world = _P["u64"], int(_P["world"])
    if u64 is None:
        return []
    return [r for r in range(world) if int(u64[slot_word(r)]) != BELL_SLOT_MARK]


def host_bell() -> Optional[Bell]:
    """The bell the host may WAIT on: on, attached, not broken, and every board slot marked (each process posts after its PREPARE acks).
    None = the poll of before."""
    bell = process_bell()
    if bell is None:
        return None
    missing = unmarked_slots()
    if missing:
        if not _P["said_fallback"]:
            _P["said_fallback"] = True
            logger.warning("%s WARN: board slot(s) %s carry no bell mark (that process would not post after its ack: switch %s=0 there, "
                           "an older build, or it left) -- the ack wait keeps the 1-ms poll (counted as poll= in FORMHP-SWAP-SUMMARY ackbell=)",
                           MARK, missing, ENV)
        return None
    return bell


def _note(key: str, n: int = 1) -> None:
    STATS[key] += n
    TOTALS[key] += n


def _broken(exc: BaseException) -> None:
    """review B6: the semaphore failed (not a post / timeout / EINTR) -- named once, this process waits by the poll from now on."""
    if _P["broken"] is None:
        _P["broken"] = f"{type(exc).__name__}: {exc}"
        logger.warning("%s WARN: the ack bell failed (%s) -- this process's ack wait polls again from now on (broken=1 in ackbell=)",
                       MARK, _P["broken"])
    _note("broken")


# ---------------------------------------------------------------------------------------------------------------------------------------
# review-vramhaus-s1-1108 A15: the DISPATCHER -- the host's ONE consumer of the board semaphore. Every post (an ack writer's,
# after its flag landed) raises a generation under a condition and calls the subscribers in THIS thread at the post: the cascade's ack wait
# (``wait_until``) waits on the generation instead of the semaphore (no post is stolen between two waiters), and the household rings a prefill held
# for an ack AT ITS ARRIVAL, not at the cascade's next ``acked()``. No device read here: a subscriber only marks an event; the ack words are read by
# the thread that acts on it. ``FLLIPER_FORMHP_ACK_BELL_DISPATCH`` (default ON; 0 = no dispatcher, every wait sleeps on the semaphore as before).
# ---------------------------------------------------------------------------------------------------------------------------------------
DISPATCH_ENV = "FLLIPER_FORMHP_ACK_BELL_DISPATCH"
_DISP: Dict[str, Any] = {"thread": None, "bell": None, "gen": 0, "posts": 0, "subs": [], "stop": False, "fails": 0}
_DISP_COND = threading.Condition()


def dispatch_on() -> bool:
    return str(os.environ.get(DISPATCH_ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def dispatching(bell: Optional[Bell] = None) -> bool:
    t = _DISP["thread"]
    return t is not None and t.is_alive() and not _DISP["stop"] and (bell is None or _DISP["bell"] is bell)


def set_kind_provider(fn: Optional[Callable[[], Any]]) -> None:
    """formhp-relocev-1109 S1a: ``fn() -> str`` names the kind of the record in flight (called by the dispatcher at each post, O(1))."""
    if fn is None:
        _DISP.pop("kind_fn", None)
    else:
        _DISP["kind_fn"] = fn


def subscribe(fn: Callable[[], Any]) -> None:
    """``fn()`` runs in the dispatcher thread at every post (must be O(1), never block, never touch the device)."""
    if fn not in _DISP["subs"]:
        _DISP["subs"].append(fn)


def _dispatch_run(bell: Bell) -> None:
    while not _DISP["stop"]:
        try:
            bell.wait_blocking()   # Only the blocking wait on the semaphore (futex) -- no timeout, no period
        except BellBroken as exc:
            _broken(exc)
            break
        if _DISP["stop"]:
            break
        with _DISP_COND:
            _DISP["gen"] = int(_DISP["gen"]) + 1
            _DISP["posts"] = int(_DISP["posts"]) + 1
            _DISP["last_t"] = time.monotonic()   # formhp-relocev-1109 S0: the moment of the last post (the relocation wait book's ack event when no ACK-TS)
            _DISP_COND.notify_all()
        kf = _DISP.get("kind_fn")
        if kf is not None:   # formhp-relocev-1109 S1a: the kind of the record in flight (one attribute read; the posts by kind in ackbell=)
            try:
                nm = str(kf())
                POSTS_KIND[nm] = POSTS_KIND.get(nm, 0) + 1
            except Exception:  # noqa: BLE001 -- an instrument
                pass
        for fn in list(_DISP["subs"]):
            try:
                fn()
            except Exception:  # noqa: BLE001 -- a subscriber never stops the dispatcher
                _DISP["fails"] = int(_DISP["fails"]) + 1
    with _DISP_COND:
        if _DISP["thread"] is threading.current_thread():
            _DISP["thread"] = None
        _DISP_COND.notify_all()   # a dispatched wait falls back to the semaphore


def start_dispatch(bell: Bell) -> bool:
    """Start the dispatcher on ``bell`` (once per process). True = it runs."""
    if not dispatch_on() or bell is None:
        return False
    with _DISP_COND:
        if dispatching(bell):
            return True
        if dispatching():
            return False   # one dispatcher per process, on the process's bell
        _DISP.update(bell=bell, stop=False)
        t = threading.Thread(target=_dispatch_run, args=(bell,), name="formhp-ackbell-dispatch", daemon=True)
        _DISP["thread"] = t
        t.start()
    logger.info("%s DISPATCH ON: one thread consumes the board's ack semaphore; every post raises a generation (the cascade's ack wait sleeps on it) and "
                "calls %d subscriber(s) at the post -- a prefill held for an ack is rung at the ack's arrival (%s=0 = the semaphore wait as before)",
                MARK, len(_DISP["subs"]), DISPATCH_ENV)
    return True


def ensure_dispatch() -> bool:
    """Host: the dispatcher on the process's host bell (None while some slot carries no bell mark: then nothing changes)."""
    if dispatching():
        return True
    b = host_bell()
    return start_dispatch(b) if b is not None else False


def stop_dispatch(join_s: float = 2.0) -> None:
    """Tests / shutdown: end the dispatcher (a post wakes its wait)."""
    t, b = _DISP["thread"], _DISP["bell"]
    _DISP["stop"] = True
    if t is not None and b is not None:
        try:
            b.post()
        except Exception:  # noqa: BLE001
            pass
        t.join(join_s)
    with _DISP_COND:
        _DISP.update(thread=None, bell=None, stop=False)
        _DISP["subs"] = []
        _DISP_COND.notify_all()


def _wait_until_dispatched(pred: Callable[[], bool], timeout_s: float, bell: Bell, clock: Callable[[], float],
                           nap: Callable[[float], None]) -> bool:
    """:func:`wait_until` while the dispatcher runs: the generation is read BEFORE each check, so a post between the check and the sleep wakes it at once."""
    t0 = clock()
    t_end = t0 + max(0.0, float(timeout_s))
    _note("waits")
    first = True
    woke = False
    while True:
        with _DISP_COND:
            g = int(_DISP["gen"])
        if pred():
            if first:
                _note("at_entry")
            _WAITED_US.append((clock() - t0) * 1e6)
            return True
        if woke:
            hit = False
            for _ in range(REREAD_N):
                if clock() >= t_end:
                    break
                _note("rereads")
                nap(REREAD_GAP_S)
                if pred():
                    hit = True
                    break
            if hit:
                _note("reread_hits")
                _WAITED_US.append((clock() - t0) * 1e6)
                return True
            _note("not_all")
        first = False
        rem = t_end - clock()
        if rem <= 0.0:
            _note("timeouts")
            _WAITED_US.append((clock() - t0) * 1e6)
            return False
        with _DISP_COND:
            # formhp-pf2b-end2-1109 A12 (E17): an infinite deadline waits WITHOUT one (Condition.wait_for(timeout=None)) -- the post wakes it
            woke = _DISP_COND.wait_for(lambda: int(_DISP["gen"]) != g or not dispatching(bell),
                                       timeout=None if math.isinf(rem) else rem)
        if not dispatching(bell):
            return _wait_until_sem(pred, max(0.0, t_end - clock()), bell, clock=clock, nap=nap)
        if woke:
            _note("wakes")


def wait_until(pred: Callable[[], bool], timeout_s: float, bell: Bell, *, clock: Callable[[], float] = time.monotonic,
               nap: Callable[[float], None] = time.sleep) -> bool:
    """True as soon as ``pred()`` holds, False at ``timeout_s``: over the dispatcher's generation while it runs on ``bell`` (A15), else the semaphore."""
    if dispatching(bell):
        return _wait_until_dispatched(pred, timeout_s, bell, clock, nap)
    return _wait_until_sem(pred, timeout_s, bell, clock=clock, nap=nap)


def _wait_until_sem(pred: Callable[[], bool], timeout_s: float, bell: Bell, *, clock: Callable[[], float] = time.monotonic,
                    nap: Callable[[float], None] = time.sleep) -> bool:
    """True as soon as ``pred()`` holds, False at ``timeout_s``. Drain -> check -> sleep on the bell -> check ... (no poll period: each
    post of an ack writer wakes it; a post between the check and the sleep is a token the sleep takes at once). A wake that does not find
    every ack reads again REREAD_N times REREAD_GAP_S apart before it sleeps again (review B1). Raises :class:`BellBroken` (named, the
    process falls back to the poll) when the semaphore itself fails."""
    t0 = clock()
    t_end = t0 + max(0.0, float(timeout_s))
    _note("waits")
    _note("drained", bell.drain())
    first = True
    woke = False
    while True:
        if pred():
            if first:
                _note("at_entry")
            _WAITED_US.append((clock() - t0) * 1e6)
            return True
        if woke:
            hit = False
            for _ in range(REREAD_N):
                if clock() >= t_end:
                    break
                _note("rereads")
                nap(REREAD_GAP_S)
                if pred():
                    hit = True
                    break
            if hit:
                _note("reread_hits")
                _WAITED_US.append((clock() - t0) * 1e6)
                return True
            _note("not_all")   # a post of another seat (or an earlier record's): asleep again
        first = False
        rem = t_end - clock()
        if rem <= 0.0:
            _note("timeouts")
            _WAITED_US.append((clock() - t0) * 1e6)
            return False
        try:
            if math.isinf(rem):   # formhp-pf2b-end2-1109 A12 (E17): no deadline -> sem_wait (futex), every post wakes it
                bell.wait_blocking()
                woke = True
            else:
                woke = bell.wait(rem)
        except BellBroken as exc:
            _broken(exc)
            raise
        if woke:
            _note("wakes")


def note_poll() -> None:
    """The ack wait ran the old poll (switch 0 / no bell / an unmarked slot / a broken bell)."""
    _note("poll")


def fmt() -> str:
    """``ackbell=`` of FORMHP-SWAP-SUMMARY: the window's counters (then reset), waited_us p50/max of the window."""
    if not bell_on():
        return "off"
    if _P["bell"] is None:
        out = "none"
    else:
        w = sorted(_WAITED_US)
        p50 = w[len(w) // 2] if w else 0.0
        mx = w[-1] if w else 0.0
        out = (f"waits:{STATS['waits']},at_entry:{STATS['at_entry']},wakes:{STATS['wakes']},not_all:{STATS['not_all']},"
               f"rereads:{STATS['rereads']},reread_hits:{STATS['reread_hits']},timeouts:{STATS['timeouts']},drained:{STATS['drained']},p50_us:{p50:.0f},max_us:{mx:.0f}")
    out += f",poll:{STATS['poll']},broken:{int(_P['broken'] is not None)},dispatch:{int(dispatching())},posts:{int(_DISP['posts'])}"
    if POSTS_KIND:   # formhp-relocev-1109 S1a: posts_by_kind (boot totals)
        out += ",posts_by_kind:" + "/".join(f"{k}={v}" for k, v in sorted(POSTS_KIND.items()))
    for k in STATS:
        STATS[k] = 0
    _WAITED_US.clear()
    return out


def peer_fmt() -> str:
    """review B7: the peer's posts (boot totals) for its FORMHP-SWAP-PEER commit line: ``ackbell_peer=hostfunc:N,direct:N,fail:N,route:R``."""
    if not bell_on():
        return "off"
    return (f"hostfunc:{PEER_STATS['hostfunc']},direct:{PEER_STATS['direct']},fail:{PEER_STATS['fail']},route:{_PEER_ROUTE['route']}"
            + ("" if _P["bell"] is not None else ",nobell")
            + (",posts_by_kind:" + "/".join(f"{k}={v}" for k, v in sorted(PEER_KIND.items())) if PEER_KIND else "")
            + (",all:1" if bell_all_on() else ",all:0"))


# ---------------------------------------------------------------------------------------------------------------------------------------
# peer side: the post after a PREPARE's ack flag
# ---------------------------------------------------------------------------------------------------------------------------------------
def _say_peer(mode: str, route: str) -> None:
    if not _P["said_peer"]:
        _P["said_peer"] = True
        how = {"hostfunc": "cudaLaunchHostFunc(sem_post) in stream order behind the flag put (bar1 route: behind a read-back fence of the "
                           "host's region; host-staged route: the pinned window, stream order alone), no wait on this thread",
               "direct": "sem_post at once: the flag is in the window already (a synchronous store / the route's stream had retired it)"}
        logger.info("%s PEER pid %d ON: every PREPARE ack posts the board's bell after its flag landed (route=%s mode=%s: %s; the host "
                    "sleeps on it instead of polling the ack words every 1 ms; ackbell_peer= in FORMHP-SWAP-PEER commit; %s=0 = no post)",
                    MARK, os.getpid(), route, mode, how.get(mode, mode), ENV)


def _peer_fail(why: str) -> str:
    PEER_STATS["fail"] += 1
    if not _P["said_fail"]:
        _P["said_fail"] = True
        logger.warning("%s PEER pid %d WARN: a PREPARE ack's bell post failed (%s) -- the host's ack wait for this record ends at a later "
                       "post or its deadline (0.5 s); fails counted in ackbell_peer=", MARK, os.getpid(), why)
    return "fail"


def resolve_route(ex: Any, dst: int) -> Any:
    """The sub-transport that put the flag to ``dst``: through the lane wrapper (``inner``) and the per-destination routes
    (``RoutedExchangeTransport.routes``) -- the production shape of every rank (review B1)."""
    tr = getattr(ex, "transport", None)
    for _ in range(4):
        if tr is None:
            return None
        routes = tr.__dict__.get("routes") if hasattr(tr, "__dict__") else None
        if isinstance(routes, dict):
            return routes.get(int(dst))
        inner = tr.__dict__.get("inner") if hasattr(tr, "__dict__") else None
        if inner is None:
            return tr
        tr = inner
    return tr


def _stream_handle(s: Any) -> int:
    s = getattr(s, "cuda_stream", s)
    return int(s or 0)


def _capturing(rt: Any, stream: int) -> Optional[bool]:
    """review B4: is ``stream`` itself being captured (cudaStreamIsCapturing on exactly that stream)? None = not answerable."""
    f = getattr(rt, "cudaStreamIsCapturing", None)
    if f is None:
        return None
    st = ctypes.c_int(0)
    if f(ctypes.c_void_p(stream), ctypes.byref(st)) != 0:
        return None
    return int(st.value) != 0


def _hostfunc(bell: Bell, stream: int) -> Optional[str]:
    """cudaLaunchHostFunc(sem_post, bell) on ``stream``; None = done, else the reason it was not."""
    from flliper.srt.layers.moe.formhp_transport import _cudart

    rt = _cudart()
    if rt is None:
        return "no libcudart"
    cap = _capturing(rt, stream)
    if cap is None:
        return "cudaStreamIsCapturing not answerable on the route stream"
    if cap:
        return "the route stream is being captured (a host function would be recorded into the graph)"
    rc = rt.cudaLaunchHostFunc(ctypes.c_void_p(stream), ctypes.c_void_p(bell.post_fn), ctypes.c_void_p(bell.addr))
    return None if rc == 0 else f"cudaLaunchHostFunc returned {rc}"


def post_after_stream(stream: Any) -> Optional[str]:
    """formhp-pf2b-end2-1109 A12.4 C1: ``sem_post`` of the process's bell as a host function BEHIND ``stream`` (glibc's ``sem_post`` on CUDA's
    host-function thread -- no Python callback, no wait on the caller). None = posted behind the stream, else the reason it was not (the caller
    then waits on the stream's event itself)."""
    bell = process_bell()
    if bell is None:
        return "no bell"
    try:
        return _hostfunc(bell, _stream_handle(stream))
    except Exception as exc:  # noqa: BLE001 -- named, never raised
        return f"{type(exc).__name__}: {exc}"


def ring_after_flag(ex: Any, dst: int, kind: str = "") -> str:
    """``PeerControl._ack`` of a PREPARE, after its flag put to ``dst`` (the host): post the bell once the flag LANDED, on the route that
    carried it (``resolve_route``):

    * ``Bar1ExchangeTransport`` (the 3080's push into the host's region): the flag went on ``route.stream`` or the calling thread's current
      stream (as in its ``set_flag``) -> the region's read-back fence (a non-posted read returns after the posted writes before it) +
      cudaLaunchHostFunc(sem_post) on that stream: "hostfunc".
    * ``HostStagedExchangeTransport``: a flag on its stream (stream still busy) -> cudaLaunchHostFunc on that stream ("hostfunc", the pinned
      window needs no fence); a stream that retired everything / no stream -> the flag is a store already in the window: "direct".
    * ``SplitHostRoute`` (the host's inbox in two places): the host-staged half, where every record's answer goes.
    * ``FabricTransport`` (in-process windows, synchronous): "direct".
    * anything else: "fail", named -- never a silent early post.
    Returns "off" / "hostfunc" / "direct" / "fail". ``kind`` (formhp-relocev-1109 S1a): the kind of the record this ack answers, for ``posts_by_kind``."""
    bell = process_bell()
    if bell is None:
        return "off"
    res = _ring_route(ex, dst, bell)
    if kind and res in ("hostfunc", "direct"):
        PEER_KIND[kind] = PEER_KIND.get(kind, 0) + 1
    return res


def _ring_route(ex: Any, dst: int, bell: Any) -> str:
    try:
        from flliper.srt.layers.moe import formhp_transport as ft

        r = resolve_route(ex, dst)
        split = getattr(ft, "SplitHostRoute", None)     # a state whose hosts have one inbox has no such class
        if split is not None and isinstance(r, split):
            if os.environ.get(SPLIT_ENV, "1").strip().lower() in ("0", "false", "off", "no"):
                return "off"
            r = r.far     # qwen-1224: the answers to table records lie behind the split, in the host-staged window. (Start 14 to 16e: "unknown route", no answer of a 3080 ever rang the host.)
        if isinstance(r, ft.Bar1ExchangeTransport):
            import torch

            _PEER_ROUTE["route"] = "bar1"
            if r.device is None or torch.device(r.device).type != "cuda":
                return _peer_fail("bar1 route without a CUDA device")
            stream = _stream_handle(r.stream) if r.stream is not None else torch.cuda.current_stream(torch.device(r.device)).cuda_stream
            fence = getattr(r.bar1, "fence", None)
            if not callable(fence):
                return _peer_fail("bar1 route without a read-back fence")
            fence(int(dst), stream)
            why = _hostfunc(bell, int(stream))
            if why:
                return _peer_fail(why)
            PEER_STATS["hostfunc"] += 1
            _say_peer("hostfunc", "bar1")
            return "hostfunc"
        if isinstance(r, ft.HostStagedExchangeTransport):
            _PEER_ROUTE["route"] = "host_staged"
            if r.stream is not None and r._busy():
                why = _hostfunc(bell, _stream_handle(r.stream))
                if why:
                    return _peer_fail(why)
                PEER_STATS["hostfunc"] += 1
                _say_peer("hostfunc", "host_staged")
                return "hostfunc"
            mode = "direct"
        elif isinstance(r, ft.FabricTransport):
            _PEER_ROUTE["route"] = "fabric"
            mode = "direct"
        else:
            _PEER_ROUTE["route"] = type(r).__name__ if r is not None else "none"
            return _peer_fail(f"unknown flag route {_PEER_ROUTE['route']} to rank {dst}")
        if not bell.post():
            return _peer_fail(f"sem_post errno {ctypes.get_errno()}")
        PEER_STATS["direct"] += 1
        _say_peer(mode, _PEER_ROUTE["route"])
        return "direct"
    except Exception as exc:  # noqa: BLE001 -- the ack itself is out; the host's wait ends at its deadline at worst (named)
        return _peer_fail(f"{type(exc).__name__}: {exc}")
