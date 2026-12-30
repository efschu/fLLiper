# FORMHP-HOSTKONTO
"""formhp-hostkonto-1111 (Baustelle Hauptverteiler Host-RAM, Stueck 4/4): the HOST sub-account of the Hauptverteiler.

The Hauptverteiler (``formhp_vram_haus``) decided VRAM only; this is the second Unterkonto: every big host-RAM
consumer BOOKS its bytes here (the staged K/V host copy, the L2 arenas), and when the booking would push the host
below its floor, the accountant FIRST makes room -- it walks the registered givers by ascending benefit (SMALLER
benefit = cheaper to take from, the L2 free-slot pages at benefit 0.0 first) and lets them hand bytes back. A
booking is NEVER refused (Host-RAM is never a reason to refuse or wait): a remaining shortfall is booked
anyway and named in a WARN line ("never a no"). Only bytes that cost no hit are ever given (free arena-slot pages),
L2 is never shrunk.

Switch ``FLLIPER_FORMHP_HOST_KONTO`` default ON (rule 14.10.); read through os.environ, cached, ``reset_for_tests()``
drops the cache. The floor ``FLLIPER_FORMHP_HOST_KONTO_FLOOR_MIB`` (MiB, default 2048) is NOT a limit -- it is the
point where the accountant makes room ahead of time. Never raises through to the caller, never sleeps."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-HOSTKONTO"
ENV = "FLLIPER_FORMHP_HOST_KONTO"
ENV_FLOOR_MIB = "FLLIPER_FORMHP_HOST_KONTO_FLOOR_MIB"
MIB = 2 ** 20
LINES_CAP = 200

#: the boot lines of this account (book / give / WARN), oldest first, capped -- read by the tests
LINES: List[str] = []

_on: Optional[bool] = None
_SINGLETON: Optional["HostKonto"] = None


def line(text: str) -> str:
    """One account line with the mark in front: logged and kept in :data:`LINES` (capped) so a test can pin the numbers."""
    msg = f"{MARK} {text}"
    LINES.append(msg)
    if len(LINES) > LINES_CAP:
        del LINES[: len(LINES) - LINES_CAP]
    logger.info("%s", msg)
    return msg


def enabled() -> bool:
    """``FLLIPER_FORMHP_HOST_KONTO`` (default ON); cached like ``formhp_hostkv.staged_on``, :func:`reset_for_tests` drops the cache."""
    global _on
    if _on is None:
        _on = str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
    return _on


def _mem_available() -> Optional[int]:
    """MemAvailable in bytes from /proc/meminfo, None when unreadable (same read shape as ``formhp_hostmem.read_status``)."""
    try:
        with open("/proc/meminfo", "r") as f:
            for ln in f:
                k, _, v = ln.partition(":")
                if k == "MemAvailable":
                    return int(v.split()[0]) * 1024
    except Exception:  # noqa: BLE001 -- no reading: the account plans without it, never refuses
        pass
    return None


class BookResult(NamedTuple):
    """What :meth:`HostKonto.book` did: ``granted`` is True ALWAYS (a booking is never refused), ``freed`` the bytes the
    givers handed back for this booking, ``shortfall`` the MiB-side remainder, ``avail`` the MemAvailable reading (None = unreadable)."""

    granted: bool
    freed: int
    shortfall: int
    avail: Optional[int]


class _Giver:
    __slots__ = ("name", "give_fn", "benefit", "calls", "freed")

    def __init__(self, name: str, give_fn: Callable[[int], int], benefit: float) -> None:
        self.name = name
        self.give_fn = give_fn
        self.benefit = float(benefit)
        self.calls = 0
        self.freed = 0


class HostKonto:
    """The host-RAM sub-account: posts (name -> bytes) and givers (by ascending benefit). All methods never raise."""

    def __init__(self, avail_fn: Optional[Callable[[], Optional[int]]] = None,
                 floor_bytes: Optional[int] = None, clock: Optional[Callable[[], float]] = None) -> None:
        self.avail_fn = avail_fn if avail_fn is not None else _mem_available
        if floor_bytes is None:
            try:
                floor_bytes = int(os.environ.get(ENV_FLOOR_MIB, "2048") or "2048") * MIB
            except ValueError:
                floor_bytes = 2048 * MIB
        self.floor_bytes = int(floor_bytes)
        self.clock = clock if clock is not None else time.monotonic
        self.posts: Dict[str, int] = {}
        self.givers: List[_Giver] = []
        #: called at every "host RAM became free" event (a release booking, bytes given back) -- the event the
        #: refused KV grow hangs on (formhp_hostkv.retry_pending); never a clock, never a wait
        self.listeners: List[Callable[[], None]] = []
        #: relief listeners that want the released BYTES (``fn(freed)``); see add_sized_listener
        self.sized_listeners: List[Callable[[int], None]] = []
        self.shortfalls = 0
        #: (425) post -> the size last SAID by :meth:`note_post` (one line per real move, not one per look)
        self._noted: Dict[str, int] = {}
        #: F6: guards ONLY the counter/post mutations (read-modify-write of posts, shortfall, giver tallies). Held for
        #: the arithmetic only -- never while give_fn(), a listener or a driver call runs (that would invert the lock
        #: order against the stage lock). An RLock so nested total()/reads inside the guarded block stay cheap.
        self._plock = threading.RLock()

    # -- reading ---------------------------------------------------------------------------------------------
    def avail(self) -> Optional[int]:
        try:
            a = self.avail_fn()
            return None if a is None else int(a)
        except Exception:  # noqa: BLE001
            return None

    def total(self) -> int:
        return sum(self.posts.values())

    # -- giving room -----------------------------------------------------------------------------------------
    def register_giver(self, name: str, give_fn: Callable[[int], int], benefit: float) -> None:
        """Book one giver: ``give_fn(need_bytes) -> freed_bytes``; ``benefit`` SMALLER = given up first (the cheapest
        victim leads). A re-registration of the same name replaces its entry (counters restart -- one giver, one entry)."""
        try:
            with self._plock:
                for i, g in enumerate(self.givers):
                    if g.name == name:
                        self.givers[i] = _Giver(name, give_fn, float(benefit))
                        return
                self.givers.append(_Giver(name, give_fn, float(benefit)))
        except Exception as exc:  # noqa: BLE001 -- a giver that cannot be booked is named, nothing else
            line(f"WARN register giver {name} failed: {type(exc).__name__}: {exc}")

    def add_listener(self, fn: Callable[[], None]) -> None:
        """Listen for relief events (each function registers once)."""
        try:
            if fn not in self.listeners:
                self.listeners.append(fn)
        except Exception:  # noqa: BLE001 -- unhashable seam object: keep the list straight
            if all(f is not fn for f in self.listeners):
                self.listeners.append(fn)

    def add_sized_listener(self, fn: Callable[[int], None]) -> None:
        """Listen for relief events WITH the released bytes (``fn(freed_bytes)``); each function registers once. The KV host stage's retry threshold
        (the bytes a refused map lacked) is compared against exactly this amount."""
        if all(f is not fn for f in self.sized_listeners):
            self.sized_listeners.append(fn)

    def _notify(self, freed: int = 0) -> None:
        """One relief event: every listener, error-isolated, never waiting."""
        for fn in list(self.listeners):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 -- one listener never stops the others
                line(f"WARN listener failed: {type(exc).__name__}: {exc}")
        for fn in list(self.sized_listeners):
            try:
                fn(int(freed))
            except Exception as exc:  # noqa: BLE001 -- one listener never stops the others
                line(f"WARN listener failed: {type(exc).__name__}: {exc}")

    def make_room(self, need: int, why: str = "", exclude: tuple = ()) -> int:
        """Hand ``need`` bytes back through the givers, ascending benefit, capped at ``need`` (no giver is asked after
        it is covered); every giver error-isolated. One line per asked giver. Returns the summed freed bytes.
        ``give_fn`` runs WITHOUT the account lock; only its tallies are taken under ``_plock``."""
        need = int(need)
        freed = 0
        try:
            with self._plock:                            # snapshot the (already benefit-ordered) giver list
                order = sorted(self.givers, key=lambda g: g.benefit)
            for g in order:
                if freed >= need:
                    break
                if g.name in exclude:
                    continue
                try:
                    got = int(g.give_fn(need - freed) or 0)   # never under the account lock
                except Exception as exc:  # noqa: BLE001 -- one broken giver never stops the room making
                    with self._plock:
                        g.calls += 1                     # counted even when the giver raised
                    line(f"WARN give {g.name} failed: {type(exc).__name__}: {exc}")
                    continue
                with self._plock:
                    g.calls += 1
                    g.freed += got
                freed += got
                line(f"give {g.name} need {need / MIB:.2f} MiB freed {got / MIB:.2f} MiB "
                     f"(benefit {g.benefit:g}) why={why or '-'}")
        except Exception as exc:  # noqa: BLE001
            line(f"WARN make_room failed: {type(exc).__name__}: {exc}")
        if freed > 0:
            self._notify(freed)  # RAM became free: the refused grow's retry is fired by THIS event, not by a clock
        return freed

    # -- booking ----------------------------------------------------------------------------------------------
    def book(self, post: str, nbytes: int, why: str = "", notify: bool = True) -> BookResult:
        """Book ``nbytes`` on ``post`` (negative = a return of held bytes). Enough room FIRST when the booking would
        cross the floor; ALWAYS booked afterwards -- a remainder is named in a WARN line, never a ``no``.
        ``notify``: fire the relief listeners on a return (default True); the rollback-after-refusal path passes False
        so a refused grow cannot spin its own retry (F3)."""
        if not enabled():
            return BookResult(True, 0, 0, None)
        nbytes = int(nbytes)
        avail = self.avail()
        freed = shortfall = 0
        if nbytes > 0 and avail is not None and avail - nbytes < self.floor_bytes:
            need = nbytes + self.floor_bytes - avail
            freed = self.make_room(need, why=why, exclude=(post,))
            shortfall = max(0, need - freed)
            avail2 = self.avail()
            if avail2 is not None:
                avail = avail2
        try:
            with self._plock:                            # read-modify-write of one post (and the running total) held tight
                self.posts[post] = int(self.posts.get(post, 0)) + nbytes
                post_total = self.posts[post]
                acct_total = sum(self.posts.values())
        except Exception as exc:  # noqa: BLE001 -- the post stays, the line names why it could not move
            line(f"WARN book {post} failed: {type(exc).__name__}: {exc}")
            return BookResult(True, freed, shortfall, avail)
        sign = "+" if nbytes >= 0 else ""
        verb = "book" if nbytes >= 0 else "release"
        stamp = self.clock()
        line(f"{verb} {post} {sign}{nbytes / MIB:.2f} MiB (post total {post_total / MIB:.2f} MiB, "
             f"account total {acct_total / MIB:.2f} MiB, MemAvailable "
             f"{'?' if avail is None else f'{avail / MIB:.2f}'} MiB) why={why or '-'} t={stamp:.3f}")
        if shortfall > 0:
            with self._plock:
                self.shortfalls += 1
            line(f"WARN {post}: {shortfall / MIB:.2f} MiB above the floor after every giver -- booked anyway "
                 f"(Host-RAM is never a refusal), why={why or '-'}")
        if nbytes < 0 and notify:
            self._notify(-nbytes)                        # outside every lock: a relief event (the retry hangs on it) with the bytes returned
        return BookResult(True, freed, shortfall, avail)

    def set_post(self, post: str, nbytes: int, why: str = "") -> BookResult:
        """Set a post to an absolute size: books only the DIFFERENCE (a repeated note of the same arena path moves the
        post, it never doubles it)."""
        with self._plock:
            old = int(self.posts.get(post, 0))
        return self.book(post, int(nbytes) - old, why)

    def note_post(self, post: str, nbytes: int, why: str = "", step_bytes: int = 64 * MIB) -> BookResult:
        """formhp-hostkonto-reserve-1130 (425): set a post to the size its owner MEASURED for memory that is ALREADY committed (the
        KV elastic's RESERVE rows: committed row by row at a demotion, long before anyone could ask). No room is made for it --
        the bytes are out of MemAvailable already, :meth:`book` would count them twice and ask the givers for memory nobody
        needs (the boot's "form_ring:marlin: 17845 MiB above the floor" is exactly that double count: the ring is booked after
        it was created). One line when the post moved by ``step_bytes`` or to / from zero. A shrink is a relief event."""
        if not enabled():
            return BookResult(True, 0, 0, None)
        nbytes = max(0, int(nbytes))
        try:
            with self._plock:
                old = int(self.posts.get(post, 0))
                said = int(self._noted.get(post, -1))
                self.posts[post] = nbytes
                acct_total = sum(self.posts.values())
                say = said < 0 or abs(nbytes - said) >= int(step_bytes) or ((nbytes == 0) != (said == 0))
                if say:
                    self._noted[post] = nbytes
        except Exception as exc:  # noqa: BLE001 -- the post stays, the line names why it could not move
            line(f"WARN note {post} failed: {type(exc).__name__}: {exc}")
            return BookResult(True, 0, 0, None)
        avail = self.avail()
        if say:
            line(f"note {post} {nbytes / MIB:.2f} MiB (was {max(0, said) / MIB:.2f} MiB at its last line, account total "
                 f"{acct_total / MIB:.2f} MiB, MemAvailable {'?' if avail is None else f'{avail / MIB:.2f}'} MiB) "
                 f"why={why or '-'} t={self.clock():.3f}")
        if nbytes < old:
            self._notify(old - nbytes)                   # outside every lock: host RAM came back
        return BookResult(True, 0, 0, avail)

    def shortfall(self, headroom_bytes: int = 0) -> Optional[int]:
        """(425) The bytes MemAvailable lies BELOW the floor (+ ``headroom_bytes``) right now; 0 = at / above it; None = not
        readable. The one question a holder of give-able host memory asks (never a booking, never a line)."""
        a = self.avail()
        if a is None:
            return None
        return max(0, int(self.floor_bytes) + int(headroom_bytes) - int(a))

    def snapshot(self) -> Dict[str, Any]:
        """The account as plain data (never raises): posts, summed bytes, MemAvailable, one row per giver, shortfall events."""
        try:
            with self._plock:
                posts = dict(self.posts)
                total = sum(posts.values())
                shortfalls = self.shortfalls
                givers = [(g.name, g.benefit, g.calls, g.freed) for g in self.givers]
            return {"posts": posts, "total": total, "avail": self.avail(),
                    "givers": givers, "shortfalls": shortfalls}
        except Exception as exc:  # noqa: BLE001
            return {"posts": {}, "total": 0, "avail": None, "givers": [], "shortfalls": -1, "error": str(exc)}


def note_shared(post: str, nbytes: int, why: str = "") -> None:
    """formhp-hostkonto-shared-1201 (453): a SHARED host allocation the host rank creates (a file in /dev/shm, a memfd) as a post of the
    account. Measured at the host 01.12.: Shmem 57.8 GiB
    against the ring's booked 38.9 -- the swap mailbox ("formhp-swaps-<pid>-<hex>", 4.1 GiB) and the shared arena of the cold experts (the
    memfd "formhp-peercold", 6.3 GiB) carried no HOSTKONTO line at all. Noted, not booked (:meth:`HostKonto.note_post`): the pages are the
    owner's, no room is made for them. A ledger, never a gate; never raises."""
    try:
        if enabled() and int(nbytes) > 0:
            konto().note_post(str(post), int(nbytes), str(why))
    except Exception:  # noqa: BLE001 -- a ledger, never the allocation
        pass


def konto() -> HostKonto:
    """The process singleton (lazy). Tests reset it through :func:`reset_for_tests`."""
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = HostKonto()
    return _SINGLETON


def reset_for_tests() -> None:
    global _on, _SINGLETON
    _on = None
    _SINGLETON = None
    del LINES[:]
