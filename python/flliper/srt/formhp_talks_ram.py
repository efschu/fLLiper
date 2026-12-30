# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TALKS, host RAM: what the conversations have left on the card, as much memory as there are rows of theirs.

A store has places, as many as there can ever be, and one area for each kind of row (``widths``): place n is row n of every area. So what lies side by side in a table on the card lies side by side here, and a run of places is
one copy a table. There are addresses for all of it from the start on. Memory is behind a place once it is taken, and goes back to the system when the last place in its :data:`BLOCK` is given back. Nobody sets aside anything for
conversations that may come, and nobody is refused because a number is reached: how many rows stay is up to whoever drops them (the model's prefix tree, the disk tier behind it).

WHEN THERE IS NO ROOM. What has not been used for the longest time goes, of the conversations that rest: one that computes never does. The disk tier has it by then or does not; without one it is computed again if somebody goes
on with it. Is there nothing left to go, the conversation at hand is not kept, and its region on the card is free all the same (:meth:`Store.take_for`, :meth:`Saved.done`).

The lowest free place is given first, so what stays moves together and whole blocks become empty at the end.

TWO KINDS OF MEMORY. With ``driver`` (:func:`pinned`) the blocks are the driver's own host pages, mapped into the reserved addresses one by one: the card copies straight out of them, beside whoever asked, and a copy may run over
block after block. A page thread keeps one block ahead of what is taken, for making one takes as long as a round has no time for. Without it they are ordinary pages, there on the first write; every copy goes through the
driver's bounce buffer and holds the thread that asked.

Who writes when: places are taken and given back on one thread at a time (a lock sees to it). A place that was taken may be written and read by any thread until it is given back; :class:`Saved` says when a copy into them has ended.
Who reads for somebody else -- the disk tier, long after the save -- may come too late: he keeps the numbers of the places' :meth:`Store.turns` and asks with them (:meth:`Store.reading`). No is the answer once the conversation has
gone, whoever has the places by then; behind a yes they stay until he has said :meth:`Store.read`.

Third-party projects: none taken. SGLang's HiCache host pools and LMCache's local CPU backend (both Apache-2.0) hold a pool of a fixed size, locked from the start on. formhp_hostkv has the driver's host pages, as a prefix that
follows the K/V level; here blocks come and go anywhere."""

from __future__ import annotations

import ctypes
import logging
import mmap
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from flliper.srt.formhp_blocking_sync import wait_done

logger = logging.getLogger(__name__)
MARK = "FORMHP-TALKS"
#: what a store of the driver's pages gives back once the driver has refused one (:meth:`Store.take`)
SPARE = 1 << 30
#: bytes that come and go at once: a huge page
BLOCK = 2 << 20


class NoRoom(RuntimeError):
    """The host has no page for another row now, or the store no place. What was asked for was not taken. Nobody waits for it to change -- a request may be waiting for the region on the card, and host RAM is no reason to let it:
    :meth:`Store.take_for` lets go what has rested longest."""


class _Plain:
    """An area of ordinary memory: there on the first write, back with ``madvise``."""

    ahead = False

    def __init__(self, size: int):
        self._mm = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | getattr(mmap, "MAP_NORESERVE", 0), prot=mmap.PROT_READ | mmap.PROT_WRITE)
        self.bytes = np.frombuffer(self._mm, np.uint8)

    def make(self, block: int) -> None:
        pass

    def drop(self, a: int, e: int) -> None:
        self._mm.madvise(mmap.MADV_DONTNEED, a * BLOCK, (e - a) * BLOCK)


class _Pinned:
    """An area of the driver's host pages (``cuMemCreate`` HOST_NUMA), a block each, which the card and the CPU see at the same address."""

    ahead = True

    def __init__(self, size: int, drv: Any, dev: int, numa: int):
        self.drv, self.dev, self.numa = drv, dev, numa
        self.at = int(drv.reserve(size, BLOCK))
        self.bytes = np.ctypeslib.as_array(ctypes.cast(self.at, ctypes.POINTER(ctypes.c_uint8)), (size,))

    def make(self, block: int) -> None:
        d, at = self.drv, self.at + block * BLOCK
        h = d.create(BLOCK, False, self.numa)
        try:
            d.map(at, BLOCK, h)
            try:
                d.set_access_host(at, BLOCK, self.dev, self.numa)
            except Exception:
                d.unmap(at, BLOCK)
                raise
        finally:
            d.release(h)                                                    # (the mapping keeps the memory)

    def drop(self, a: int, e: int) -> None:
        for b in range(a, e):
            self.drv.unmap(self.at + b * BLOCK, BLOCK)


def pinned(device: int) -> Optional[Tuple[Any, int, int]]:
    """(driver, CUdevice, NUMA node) for a :class:`Store` whose memory the card reads directly; None (said) where the driver has no host pages to map."""
    try:
        from flliper.srt.formhp_hostkv import _numa_of
        from flliper.srt.formhp_vram_mapper import _CU_DEVICE_ATTRIBUTE_HOST_NUMA_VMM_SUPPORTED, VmmDriver

        d = VmmDriver()
        dev = d.device(device)
        numa = _numa_of(d, dev)
        if d.attr(_CU_DEVICE_ATTRIBUTE_HOST_NUMA_VMM_SUPPORTED, dev) and BLOCK % d.granularity(False, numa) == 0:
            return d, dev, numa
        why = "the driver maps no host pages of this size"
    except Exception as exc:  # noqa: BLE001 -- ordinary memory does as well
        why = f"{type(exc).__name__}: {str(exc)[:160]}"
    logger.warning("%s rows in host RAM lie in ordinary memory (%s): every copy goes through the driver's own buffer", MARK, why)
    return None


class Store:
    """``places`` places; ``widths`` = the bytes a place has in each area (a number: one area). ``rows[i]`` = area i, uint8 [places, widths[i]]. ``told(bytes)`` hears how much memory there is whenever that changes (the
    host's account). ``driver``: :func:`pinned`'s answer. ``worker.run(f)``: the page thread (None = its own, with a driver)."""

    def __init__(self, places: int, widths: Union[int, Sequence[int]], told: Callable[[int], None] = lambda _n: None, driver: Optional[Tuple[Any, int, int]] = None, worker: Any = None):
        self.places, self.widths, self.told = int(places), [int(w) for w in ([widths] if isinstance(widths, (int, np.integer)) else widths)], told
        if self.places <= 0 or not self.widths or min(self.widths) <= 0:
            raise ValueError(f"a store of {places} places of {widths} bytes")
        self.sizes = [-(-self.places * w // BLOCK) * BLOCK for w in self.widths]
        #: does a card copy from here by itself? (Ordinary memory it does not: the driver takes it through a buffer of its own, inside the call, and lets the card do all that is queued in front.)
        self.direct = driver is not None
        self._areas = [_Plain(n) if driver is None else _Pinned(n, *driver) for n in self.sizes]
        self.rows = [a.bytes[: self.places * w].reshape(self.places, w) for a, w in zip(self._areas, self.widths)]
        self._used = np.zeros(self.places, bool)
        #: how often a place has changed hands; who reads it for the disk; given back meanwhile
        self._turn, self._readers, self._owed = np.zeros(self.places, np.int64), np.zeros(self.places, np.int32), np.zeros(self.places, bool)
        #: per area, block by block: somebody has a place in it; it has memory
        self._in = [np.zeros(n // BLOCK, bool) for n in self.sizes]
        self._there = [np.zeros(n // BLOCK, bool) for n in self.sizes]
        self._low = 0                                                       # no place below it is free
        self._lock, self._worker, self._asked = threading.RLock(), worker, False
        self.made = self.waited = 0                                         # blocks made; of them while somebody waited for his places
        #: bytes there may be from the first refusal of the driver's on; None = it has refused none
        self.most: Optional[int] = None

    @property
    def n(self) -> int:
        """Places in use."""
        return int(np.count_nonzero(self._used))

    def nbytes(self) -> int:
        """Memory there is, whole blocks."""
        return int(sum(np.count_nonzero(t) for t in self._there)) * BLOCK

    @staticmethod
    def _blocks(places: np.ndarray, width: int) -> np.ndarray:
        """The blocks these places lie in, ascending, each once."""
        if width <= BLOCK:
            return np.unique(np.concatenate([places * width // BLOCK, ((places + 1) * width - 1) // BLOCK]))
        return np.unique(np.concatenate([np.arange(p * width // BLOCK, ((p + 1) * width - 1) // BLOCK + 1) for p in places.tolist()]))

    def _make(self, want: Dict[int, List[int]]) -> None:
        for i, blocks in want.items():
            for b in blocks:
                self._areas[i].make(b)
                self._there[i][b] = True
                self.made += 1

    def take(self, n: int) -> np.ndarray:
        """int64: the ``n`` lowest free places, with memory. :class:`NoRoom` where the host has none, or there are not so many places."""
        with self._lock:
            free = self._low + np.flatnonzero(~self._used[self._low:])[: int(n)]
            if len(free) < n:
                raise NoRoom(f"{n} rows are to be kept, and only {len(free)} of {self.places} places are free")
            if not n:
                return free
            blocks = [self._blocks(free, w) for w in self.widths]
            want = {i: [int(b) for b in bs if not self._there[i][b]] for i, bs in enumerate(blocks)}
            had, more = self.nbytes(), sum(map(len, want.values())) * BLOCK
            if self.most is not None and more and had + more > self.most:
                raise NoRoom(f"no host page for {n} rows: the driver has refused one, and no more than {self.most >> 20} MiB are asked of it since then")
            try:
                self._make(want)
            except Exception as exc:  # noqa: BLE001 -- what was made stays for the next one who asks
                self._refused(had, exc)
                self._tell(had)
                raise NoRoom(f"no host page for {n} rows ({type(exc).__name__}: {str(exc)[:160]})") from exc
            self.waited += sum(map(len, want.values()))
            for i, bs in enumerate(blocks):
                self._in[i][bs] = True
            self._used[free] = True
            self._turn[free] += 1
            self._low = int(free[-1]) + 1 if int(free[0]) == self._low and int(free[-1]) - int(free[0]) + 1 == len(free) else int(free[0])
            self._tell(had)
        self._ahead()
        return free

    def take_for(self, n: int, drop: Callable[[], bool]) -> np.ndarray:
        """:meth:`take`; where there is no room ``drop()`` lets the conversation go that has rested longest (its places come :meth:`back`) and says whether there was one, until there is. :class:`NoRoom` when nothing is left that
        may go: whoever saves says so (:meth:`Saved.done`) and does not wait. (Whose tree belongs to another thread asks :meth:`take` and does the same there.)"""
        while True:
            try:
                return self.take(n)
            except NoRoom:
                if not drop():
                    raise

    def _refused(self, had: int, exc: Exception) -> None:
        """The driver page-locks no more for this card, whoever asks: at this line a buffer of a few MiB would be the next it refuses. What has rested longest goes until :data:`SPARE` is free again (whoever saves lets it go,
        :class:`NoRoom`), and the store stays below that."""
        if self.direct and "OUT_OF_MEMORY" in str(exc).upper().replace(" ", "_"):
            self.most = max(0, had - SPARE)
            logger.error("%s the driver refused another page for the rows in host RAM at %d MiB of them (%s): they stay below %d MiB from now on", MARK, had >> 20, str(exc)[:160], self.most >> 20)

    def _tell(self, had: int) -> None:
        now = self.nbytes()
        if now != had:
            self.told(now)

    def _next(self) -> Dict[int, List[int]]:
        """Per area the block behind the last one in use, where it has no memory."""
        out = {}
        for i, used in enumerate(self._in):
            b = int(np.flatnonzero(used)[-1]) + 1 if used.any() else 0
            if b < len(used) and not self._there[i][b]:
                out[i] = [b]
        return out

    def _ahead(self) -> None:
        """One block more in every area, beside whoever asked."""
        if not self._areas[0].ahead or self._asked or not self._next() or self.most is not None and self.nbytes() + len(self._areas) * BLOCK > self.most:
            return
        self._asked = True

        def run() -> None:
            with self._lock:
                self._asked = False
                had = self.nbytes()
                try:
                    self._make(self._next())
                except Exception as exc:  # noqa: BLE001 -- whoever needs it asks again and hears why
                    logger.warning("%s no host page ahead of the rows: %s: %s", MARK, type(exc).__name__, str(exc)[:160])
                self._tell(had)

        if self._worker is None:
            from flliper.srt.formhp_hostkv import HostKvWorker

            self._worker = HostKvWorker()
        self._worker.run(run)

    def back(self, places: Sequence[int]) -> None:
        """Nobody needs these any more, and nobody writes them. Those somebody has said he reads (:meth:`reading`) go when he is through. Twice is an error: somebody else may have them by now."""
        p = np.asarray(places, np.int64)
        if not len(p):
            return
        with self._lock:
            mine = self._used[p] & ~self._owed[p]
            if len(np.unique(p)) != len(p) or not mine.all():
                raise RuntimeError(f"places that are not in use are given back: {p[~mine][:8].tolist()}")
            self._turn[p] += 1                                              # (whoever asks from here on comes too late)
            read = self._readers[p] > 0
            self._owed[p[read]] = True
            self._go(p[~read])

    def turns(self, places: Sequence[int]) -> np.ndarray:
        """int64: whose turn it is at each of these, for :meth:`reading`."""
        with self._lock:
            return self._turn[np.asarray(places, np.int64)].copy()

    def reading(self, places: Sequence[int], turns: Sequence[int]) -> bool:
        """May these be read, on any thread? They are what they were when :meth:`turns` was asked, and stay so until :meth:`read`. False: at least one of them is not; nothing is to be waited for or said then."""
        p = np.asarray(places, np.int64)
        with self._lock:
            if not self._used[p].all() or (self._turn[p] != np.asarray(turns, np.int64)).any():
                return False
            np.add.at(self._readers, p, 1)
            return True

    def read(self, places: Sequence[int]) -> None:
        """Behind every :meth:`reading` that said yes."""
        p = np.asarray(places, np.int64)
        with self._lock:
            if (self._readers[p] <= 0).any():
                raise RuntimeError("nobody has said that he reads these")
            np.add.at(self._readers, p, -1)
            over = np.unique(p[(self._readers[p] == 0) & self._owed[p]])
            self._owed[over] = False
            self._go(over)

    def _go(self, p: np.ndarray) -> None:
        if len(p):
            self._used[p] = False
            self._low, had = min(self._low, int(p.min())), self.nbytes()
            for i, w in enumerate(self.widths):
                gone = [int(b) for b in self._blocks(p, w) if not self._used[b * BLOCK // w: -(-(b + 1) * BLOCK // w)].any()]
                self._in[i][gone] = False
                used = np.flatnonzero(self._in[i])
                keep: Set[int] = {int(used[-1]) + 1} if len(used) and self._areas[i].ahead else set()          # (the one ahead)
                for a, e in _runs([int(b) for b in np.flatnonzero(self._there[i] & ~self._in[i]) if int(b) not in keep]):
                    self._areas[i].drop(a, e)
                    self._there[i][a:e] = False
            self._tell(had)

    @staticmethod
    def runs(places: Sequence[int]) -> List[Tuple[int, int, int]]:
        """[(first place, how many, which of ``places`` it begins with)]: places that follow one another are one piece in every area."""
        p = np.asarray(places, np.int64)
        cut = np.flatnonzero(np.diff(p) != 1) + 1
        return [(int(p[a]), e - a, a) for a, e in zip([0, *cut.tolist()], [*cut.tolist(), len(p)]) if e > a]


def _runs(some: Sequence[int]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for b in some:
        out[-1:] = [(out[-1][0], b + 1)] if out and out[-1][1] == b else [*out[-1:], (b, b + 1)]
    return out


class Saved:
    """A conversation on its way from the card into host RAM. ``ended()``: no copy reads the card any more, its memory may go. ``kept()``: all of it is there, the next question may go on from it. It ends in the time a copy
    takes, whatever happens: a request may be waiting for the region."""

    def __init__(self) -> None:
        self._over, self._kept, self.why = threading.Event(), False, ""
        self._then: List[Callable[["Saved"], None]] = []
        self._lock = threading.Lock()

    def ended(self) -> bool:
        return self._over.is_set()

    def kept(self) -> bool:
        return self._over.is_set() and self._kept

    def wait(self, timeout: Optional[float] = None) -> bool:
        return wait_done(self._over, timeout)

    def done(self, why: str = "") -> None:
        """Said once, by whoever copies, behind his last copy: "" = all of it is there, else why not."""
        with self._lock:
            if self._over.is_set():
                raise RuntimeError(f"the copy had ended already ({self.why or 'kept'}), and now: {why or 'kept'}")
            self._kept, self.why = not why, str(why)
            self._over.set()
            then, self._then = self._then, []
        for f in then:
            f(self)

    def then(self, f: Callable[["Saved"], None]) -> None:
        """``f`` is called once it has ended, on the thread that says so; at once if it has."""
        with self._lock:
            if not self._over.is_set():
                self._then.append(f)
                return
        f(self)


def all_kept() -> Saved:
    """Of a conversation that has nothing to save."""
    s = Saved()
    s.done()
    return s
