# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PIN-LOCK (qwen-1226): what CUDA holds fast in shared host memory is marked for the kernel, too.

WHY. The experts' ring, the pinned reserve, the mailboxes, the arenas and CUDA's own host blocks are shared memory (71 GiB on a host of 125). ``cudaHostRegister`` pins their pages, but nothing on a page says so. The kernel's
memory compaction (``kcompactd``, on its own from ``vm.compaction_proactiveness`` > 0 on) knows a pinned ANONYMOUS page and steps over it; one of a shared mapping it takes, tries to move and gives up, up to ten times over. Measured:
35 s at one full core for 19.4 million pages looked at, 12.1 million taken, 0.1 million moved, then the 32 s the kernel waits behind a run without progress, and so on without end. While it runs a prompt's pass takes 31 % longer.

WHAT. ``mlock2(MLOCK_ONFAULT)`` over these areas: their pages leave the lists the compaction (and the reclaim) walks, and with ``vm.compact_unevictable_allowed=0`` it steps over them at a glance (mm/compaction.c,
``isolate_migratepages_block``). No page is made for it, a hole stays a hole; and pinned as they are they could not have gone anywhere: it costs no memory.

ONFAULT marks an area; locked is a page of it only once this process has it in its page tables. The kernel takes pages out of them under pressure, those CUDA holds as well, and what another rank wrote was never in them: on
e1d660cac9 38.0 GiB of the ring were marked and 29.3 locked. So every page that exists (``mincore``) is brought in by a read fault (``MADV_POPULATE_READ``) behind the marking. And every look compares what exists with
what the host says is locked (``Mlocked``): under :data:`ENOUGH` of it the pages are brought in once more, and the log says both.

HOW. A thread of every rank reads ``/proc/self/maps``, asks CUDA of each writable shared mapping whether it is pinned, and locks it in steps of :data:`STEP`, with a breath between two: a step holds the process's page tables for
a millisecond or two. A file several ranks have mapped is locked by one of them: rank 0, or by the first that comes if rank 0 has not taken it by :data:`OTHERS_S` (an abstract socket is the token: it goes with its process,
nothing is left in ``/dev/shm``). The thread looks again while the server grows into its memory, and now and then later. Memory that is given back by ``munmap``, by a hole punched into the file or by the process's end takes its
lock along; private memory, which the reserve gives back with ``MADV_DONTNEED``, is never locked.

``FLLIPER_FORMHP_PIN_LOCK=0`` (live from the switch file) lets everything go again, 1 locks it again. Nothing here raises into the server."""
from __future__ import annotations

import ctypes
import errno
import logging
import os
import re
import socket
import threading
import time
from bisect import bisect_right
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PIN-LOCK"
MLOCK_ONFAULT, MADV_POPULATE_READ = 1, 22
PAGE = os.sysconf("SC_PAGE_SIZE")
ENOUGH = 0.95                                            # of the memory that exists in this rank's areas
STEP, PAUSE_S = 16 << 20, 0.001                          # (measured on an old Xeon: 0.33 us a page of 4 KiB, 1.3 ms a step)
LOOK_S, YOUNG_S, LATER_S, OTHERS_S = 20.0, 600.0, 300.0, 240.0
AGAIN_S = 60.0                                                                 # .. and behind a switching on, where rank 0 has everything mapped already
SWITCH_S = 1.0
GIB = float(1 << 30)

#: a writable shared mapping of memory that has no file on a disk behind it: a file of /dev/shm, a memfd, shared anonymous memory (CUDA's own host blocks)
_AREA = re.compile(rb"^([0-9a-f]+)-([0-9a-f]+) rw-s ([0-9a-f]+) (\S+) (\d+) +(/dev/shm/|/memfd:|/dev/zero)([^\n]*)$", re.M)


class Area(NamedTuple):
    start: int
    end: int
    token: str                                           # "" = memory no other process can have mapped
    name: str


def areas(maps: bytes) -> List[Area]:
    out = []
    for m in _AREA.finditer(maps):
        a, b = int(m[1], 16), int(m[2], 16)
        alone = m[6] == b"/dev/zero"
        out.append(Area(a, b, "" if alone else "%s:%s" % (m[4].decode(), m[5].decode()), (m[6] + m[7]).decode(errors="replace")))
    return out


Parts = List[Tuple[int, int]]                            # sorted, none touches the next


def joined(parts: Iterable[Tuple[int, int]]) -> Parts:
    out: Parts = []
    for a, b in sorted(parts):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def common(x: Parts, y: Parts) -> Parts:
    out, i, j = [], 0, 0
    while i < len(x) and j < len(y):
        a, b = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if a < b:
            out.append((a, b))
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return out


def without(a: int, b: int, held: Parts) -> Parts:
    """What of [a, b) is in none of ``held``."""
    out = []
    i = max(0, bisect_right(held, (a, a)) - 1)
    while a < b and i < len(held) and held[i][0] < b:
        if held[i][1] > a:
            if held[i][0] > a:
                out.append((a, held[i][0]))
            a = held[i][1]
        i += 1
    return out + [(a, b)] if a < b else out


def _maps() -> bytes:
    with open("/proc/self/maps", "rb") as fh:
        return fh.read()


def _sysctl(name: str) -> Optional[int]:
    try:
        with open("/proc/sys/vm/" + name) as fh:
            return int(fh.read())
    except (OSError, ValueError):
        return None


def _meminfo() -> Dict[str, float]:
    out = {}
    try:
        with open("/proc/meminfo") as fh:
            for ln in fh:
                k, v = ln.split(":", 1)
                if k in ("Mlocked", "Shmem", "MemAvailable"):
                    out[k] = int(v.split()[0]) / (1 << 20)
    except (OSError, ValueError):
        pass
    return out


def pinned_by_cuda(addr: int) -> bool:
    """Does CUDA know this address as page-locked host memory? One look-up in the driver's own table, no work for a card. The interpreter's lock is kept: it takes less than handing the lock over."""
    fn = _CUDA.get("fn")
    if fn is None:
        fn = _CUDA["fn"] = ctypes.PyDLL(None).cudaPointerGetAttributes
        fn.argtypes, fn.restype = [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int
        _CUDA["buf"] = ctypes.create_string_buffer(256)       # struct cudaPointerAttributes: the memory type is its first word; 1 = page-locked host memory
    buf = _CUDA["buf"]
    return fn(buf, ctypes.c_void_p(addr)) == 0 and int.from_bytes(buf.raw[:4], "little") == 1


_CUDA: Dict[str, Any] = {}


def _cuda_up() -> bool:
    import sys

    torch = sys.modules.get("torch")
    return bool(torch is not None and torch.cuda.is_initialized())


def _libc() -> Any:
    lib = ctypes.CDLL(None, use_errno=True)
    lib.mlock2.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    lib.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    return lib


def _lock(addr: int, size: int) -> int:
    return 0 if _libc().mlock2(addr, size, MLOCK_ONFAULT) == 0 else ctypes.get_errno()


def _unlock(addr: int, size: int) -> int:
    return 0 if _libc().munlock(addr, size) == 0 else ctypes.get_errno()


_RUN, _FIRST_BIT = re.compile(rb"\x01+"), bytes(i & 1 for i in range(256))


def _exists(addr: int, size: int) -> bytes:
    """A byte a page: 1 = it exists, whoever has it mapped. (Empty where the kernel does not say.)"""
    lib, vec = ctypes.CDLL(None, use_errno=True), ctypes.create_string_buffer((size + PAGE - 1) // PAGE)
    lib.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    return vec.raw.translate(_FIRST_BIT) if lib.mincore(addr, size, vec) == 0 else b""


def _bring_in(addr: int, size: int) -> int:
    lib = ctypes.CDLL(None, use_errno=True)
    lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return 0 if lib.madvise(addr, size, MADV_POPULATE_READ) == 0 else ctypes.get_errno()


class _NoToken:
    def close(self) -> None:
        pass


def _take_token(token: str) -> Any:
    """The socket, or None: another process has this file. Where sockets are not allowed nobody can tell: then every rank locks what it has mapped, the same page more than once -- that costs its time and nothing else."""
    s = None
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        s.bind("\0formhp-pin-lock/" + token)
        return s
    except OSError as exc:
        if s is not None:
            s.close()
        return None if exc.errno == errno.EADDRINUSE else _NoToken()


def on() -> bool:
    from flliper.srt.environ import envs

    return envs.FLLIPER_FORMHP_PIN_LOCK.get()


class PinLock:
    def __init__(self, rank: int = 0, *, maps: Callable[[], bytes] = _maps, pinned: Callable[[int], bool] = pinned_by_cuda, lock: Callable[[int, int], int] = _lock,
                 unlock: Callable[[int, int], int] = _unlock, token: Callable[[str], Any] = _take_token, sleep: Callable[[float], Any] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 exists: Callable[[int, int], bytes] = _exists, bring_in: Callable[[int, int], int] = _bring_in):
        self._exists, self._bring_in = exists, bring_in
        self._maps, self._pinned, self._lock, self._unlock, self._token, self._sleep, self._clock = maps, pinned, lock, unlock, token, sleep, clock
        self._rank, self._files_from = int(rank), clock() + (0.0 if rank == 0 else OTHERS_S)
        self.held: Parts = []
        self.tokens: Dict[str, Any] = {}
        self.refused = 0

    def rank_0_first(self) -> None:
        """Switched on again: the files are anybody's now, and whoever has mapped little of one would lock little of it (rank 2 took the 38 GiB ring: 57 of 71 GiB were locked). The other ranks stand back once more."""
        self._files_from = self._clock() + (0.0 if self._rank == 0 else AGAIN_S)

    def _is_pinned(self, a: Area) -> bool:
        """An arena is registered slot by slot as it fills: eight looks, spread over the area."""
        n = 1 if a.end - a.start <= STEP else 8
        return any(self._pinned(a.start + (a.end - a.start) * i // n) for i in range(n))

    def _mine(self, a: Area) -> bool:
        if not a.token or a.token in self.tokens:
            return True
        if self._clock() < self._files_from:
            return False
        tok = self._token(a.token)
        if tok is None:
            return False                                                       # another rank has it
        self.tokens[a.token] = tok
        return True

    def _in(self, at: int, n: int) -> None:
        """The pages of a marked step that exist, into this process's page tables: that locks them. Where none exists nothing is asked for -- a fault would make one."""
        for m in _RUN.finditer(self._exists(at, n)):
            self._bring_in(at + m.start() * PAGE, min(n, m.end() * PAGE) - m.start() * PAGE)

    def there(self) -> int:
        """The bytes that exist in what this rank has marked: so many have to be locked. (0.2 s for 70 GiB, without the interpreter's lock.)"""
        return PAGE * sum(self._exists(at, min(STEP, hi - at)).count(1) for lo, hi in self.held for at in range(lo, hi, STEP))

    def again(self) -> None:
        for lo, hi in list(self.held):
            for at in range(lo, hi, STEP):
                self._in(at, min(STEP, hi - at))
                self._sleep(PAUSE_S)

    def look(self) -> Dict[str, float]:
        """What is mapped and pinned now and was not at the last look gets its lock. -> {"areas", "bytes", "steps", "s", "longest_ms"} of this look"""
        got = {"areas": 0, "bytes": 0, "steps": 0, "s": 0.0, "longest_ms": 0.0}
        t0 = time.perf_counter()
        now = areas(self._maps())
        self.held = common(self.held, joined((a.start, a.end) for a in now))   # (unmapped since: its lock went with it)
        for t in set(self.tokens) - {a.token for a in now}:
            self.tokens.pop(t).close()
        new: Parts = []
        for a in now:
            todo = without(a.start, a.end, self.held)
            if self.refused or not todo or not self._is_pinned(a) or not self._mine(a):
                continue
            got["areas"] += 1
            for lo, hi in todo:
                for at in range(lo, hi, STEP):
                    n = min(STEP, hi - at)
                    t = time.perf_counter()
                    rc = self._lock(at, n)
                    got["longest_ms"] = max(got["longest_ms"], (time.perf_counter() - t) * 1e3)
                    if rc:
                        self.refused = rc
                        logger.warning("%s refused at %#x of %s (errno %d, %s): what is not locked yet stays as it was; the container's memlock limit has to be unlimited", MARK, at, a.name, rc, os.strerror(rc))
                        break
                    self._in(at, n)
                    got["steps"] += 1
                    got["bytes"] += n
                    new.append((at, at + n))
                    self._sleep(PAUSE_S)
                if self.refused:
                    break
        self.held = joined(self.held + new)
        got["s"] = time.perf_counter() - t0
        return got

    def let_go(self) -> int:
        """-> the bytes whose lock was taken off"""
        n = self.bytes()
        for lo, hi in self.held:
            for at in range(lo, hi, STEP):
                self._unlock(at, min(STEP, hi - at))
                self._sleep(PAUSE_S)
        for t in self.tokens.values():
            t.close()
        self.held, self.refused = [], 0
        self.tokens.clear()
        return n

    def bytes(self) -> int:
        return sum(b - a for a, b in self.held)


def _size(n: float) -> str:
    return "%.1f GiB" % (n / GIB) if n >= GIB else "%.0f MiB" % (n / (1 << 20))


def words(got: Dict[str, float], held: int, there: int, before: Dict[str, float], after: Dict[str, float], allowed: Optional[int], proactive: Optional[int]) -> str:
    host = ", ".join("%s %.1f -> %.1f GiB" % (k, before.get(k, 0.0), after.get(k, 0.0)) for k in ("Mlocked", "Shmem", "MemAvailable"))
    return ("%s %s in %d areas of page-locked shared memory marked in %d steps, %.1f s (the longest step %.1f ms); this rank's areas now: %s, of which %s exist and have to be locked; host: %s; vm.compaction_proactiveness=%s, "
            "vm.compact_unevictable_allowed=%s: %s"
            % (MARK, _size(got["bytes"]), got["areas"], got["steps"], got["s"], got["longest_ms"], _size(held), _size(there), host, "?" if proactive is None else proactive, "?" if allowed is None else allowed,
               "the kernel's compaction steps over them" if allowed == 0 else "the kernel's compaction tries to move locked pages, too, where this is not 0: the locks change nothing there, 0 on the host would"))


def _run(pl: PinLock, up: Callable[[], bool], clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], Any] = time.sleep, turns: Optional[int] = None) -> None:
    born, due, locked, was_off = clock(), clock() + LOOK_S / 4, False, False
    n = 0
    while turns is None or n < turns:
        n += 1
        try:
            if not on():
                if locked:
                    gone, locked = pl.let_go(), False
                    logger.info("%s off: %s let go", MARK, _size(gone))
                due, was_off = 0.0, True                                       # back on: at once
            elif clock() >= due and up():
                if was_off:
                    born, was_off = clock(), False                             # .. and often for a while, as behind a start
                    pl.rank_0_first()
                before = _meminfo()
                got = pl.look()
                locked = True
                there, after = pl.there(), _meminfo()
                if got["areas"]:
                    allowed = _sysctl("compact_unevictable_allowed")
                    (logger.info if allowed == 0 else logger.warning)("%s", words(got, pl.bytes(), there, before, after, allowed, _sysctl("compaction_proactiveness")))
                if "Mlocked" in after and after["Mlocked"] * GIB < ENOUGH * there:               # (the host's figure, all ranks': too low for this one's alone is too low)
                    pl.again()
                    now = _meminfo().get("Mlocked", 0.0)
                    logger.warning("%s only %.1f GiB are locked on this host, %s exist in this rank's areas: brought in once more, now %.1f GiB%s", MARK, after["Mlocked"], _size(there), now,
                                   "" if now * GIB >= ENOUGH * there else " -- the kernel's compaction still takes what is missing")
                due = clock() + (LOOK_S if clock() - born < YOUNG_S else LATER_S)
        except Exception as exc:  # noqa: BLE001 -- the server does without
            logger.warning("%s %s: %s", MARK, type(exc).__name__, exc)
            due = clock() + LATER_S
        sleep(SWITCH_S)


_THREAD: List[threading.Thread] = []


def start(rank: int) -> bool:
    """Once a process that computes for Form B."""
    if _THREAD:
        return False

    def run() -> None:
        try:
            from flliper.srt.formhp_bg_pin import safe_pin_background_thread

            safe_pin_background_thread("formhp-pin-lock")
        except Exception:  # noqa: BLE001 -- on any core, then
            pass
        _run(PinLock(rank), _cuda_up)

    t = threading.Thread(target=run, name="formhp-pin-lock", daemon=True)
    _THREAD.append(t)
    t.start()
    return True
