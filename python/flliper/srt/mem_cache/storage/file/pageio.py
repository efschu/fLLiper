"""Ctypes loader for the batched page I/O helper (``pageio.c``).

The helper is compiled on first use with the system ``gcc`` into a shared
object under the temp directory, keyed by the source's hash, so a changed
source never runs stale code and the ranks of one boot share one build (each
compiles to a private name and ``os.replace``s it into place -- the last
writer wins with identical bytes). Anything that fails -- no compiler, no
writable temp dir, a load error -- leaves ``load()`` returning None and the
callers on their per-syscall Python path, with the reason logged once.

``FLLIPER_HICACHE_PAGEIO=0`` disables the helper outright.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import subprocess
import tempfile
import threading
import time
from typing import Optional, Sequence

from flliper.srt.mem_cache import l3_returns as _returns  # (stdlib only)

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pageio.c")
_lock = threading.Lock()
_loaded: Optional["PageIO"] = None
_failed = False

#: PAGE-SUM (qwen-1226; pageio.c says what it is): pages of fewer bytes than this carry a checksum in an attribute of their file and are checked by the thread that read them. The recurrent states are larger and have
#: L3-CSUM's file beside them. ``FLLIPER_HICACHE_L3_PAGE_SUM`` (default 1; 0 = neither set nor checked), asked at every batch, also from the switch file
SUM_ENV, SUM_BELOW, WRONG = "FLLIPER_HICACHE_L3_PAGE_SUM", 1 << 20, 5
SUM_COUNTS = ("set", "unset", "right", "bare", "wrong", "again", "part")


def page_sum_on() -> bool:
    return str(os.environ.get(SUM_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


_mine = threading.local()


def outside_s() -> float:
    """Processor time this thread has spent in the library's calls over many pages so far: it computed, and needed no lock of the interpreter's for it."""
    return getattr(_mine, "s", 0.0)


def _outside(call, *args) -> None:
    t0 = time.thread_time()
    call(*args)
    _mine.s = outside_s() + time.thread_time() - t0


def _names(names: Sequence[str]):
    return (ctypes.c_char_p * len(names))(*[s.encode() for s in names])


class PageIO:
    """Thin typed wrapper over the two C entry points."""

    #: what the library was last told of PAGE-SUM's switch (bytes; None = a library that was never bound: a test's stand-in)
    _sum_below: Optional[int] = None
    _sum_turn = threading.Lock()
    _sum_mine = None

    def __init__(self, lib: ctypes.CDLL):
        self._lib = lib
        lib.hicache_stat_sizes.restype = ctypes.c_int64
        lib.hicache_stat_sizes.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_int64),
        ]
        # pages by name (pageio.c): no path is put together here
        NAMES, SIZES, STATUS = ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int8)
        for call, args in (("stat", [SIZES]), ("touch", []), ("write", [ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32, STATUS, ctypes.POINTER(ctypes.c_double), SIZES])):
            f = getattr(lib, f"hicache_{call}_names")
            f.restype, f.argtypes = ctypes.c_int64, [ctypes.c_int64, ctypes.c_char_p, NAMES, *args]
        lib.hicache_read_pages.restype = ctypes.c_int64
        lib.hicache_read_pages.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int8),
        ]

        # STOREREAD-1023: the whole batch on C threads in one call (see pageio.c)
        self._has_read_mt = hasattr(lib, "hicache_read_pages_mt")
        if self._has_read_mt:
            lib.hicache_read_pages_mt.restype = ctypes.c_int64
            lib.hicache_read_pages_mt.argtypes = [
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int8),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int64),
            ]
        # L3-DIRECT (qwen-1225): the same call past the page cache, one flag a page that came that way
        self._has_read_direct = hasattr(lib, "hicache_read_pages_direct_mt")
        if self._has_read_direct:
            lib.hicache_read_pages_direct_mt.restype = ctypes.c_int64
            lib.hicache_read_pages_direct_mt.argtypes = lib.hicache_read_pages_mt.argtypes + [ctypes.POINTER(ctypes.c_int8)]

        # S36 (18.10.): KV-DURCHLAUF reads out of held fds, O_DIRECT writes
        self._has_fds = hasattr(lib, "hicache_read_fds")
        if self._has_fds:
            lib.hicache_read_fds.restype = ctypes.c_int64
            lib.hicache_read_fds.argtypes = [
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_int8),
                ctypes.POINTER(ctypes.c_int8),
                ctypes.POINTER(ctypes.c_char_p),
            ]
        # PAGE-SUM (qwen-1226): a page's checksum in an attribute of its file, set by the writers and checked by the readers below
        self._sum_below, self._sum_zero = 0, [0] * len(SUM_COUNTS)
        lib.hicache_sum_set.restype, lib.hicache_sum_set.argtypes = None, [ctypes.c_int64]
        lib.hicache_sum_counts.restype, lib.hicache_sum_counts.argtypes = ctypes.c_int64, [ctypes.POINTER(ctypes.c_int64), ctypes.c_int64]
        # FORMHP-L3-RETURN: called before and behind a read, on its thread; a PyDLL call does not hand the interpreter's lock over
        self._sum_mine = ctypes.PyDLL(lib._name).hicache_sum_mine
        self._sum_mine.restype, self._sum_mine.argtypes = None, [ctypes.POINTER(ctypes.c_int64)]
        lib.hicache_sum_files.restype = ctypes.c_int64
        lib.hicache_sum_files.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_char_p), ctypes.c_int64, ctypes.POINTER(ctypes.c_int8)]
        # L3-ONE-CALL (qwen-1225): the files of many pages opened / closed at once
        self._has_open_fds = hasattr(lib, "hicache_open_fds") and hasattr(lib, "hicache_close_fds")
        if self._has_open_fds:
            P32 = ctypes.POINTER(ctypes.c_int32)
            lib.hicache_open_fds.restype = lib.hicache_close_fds.restype = ctypes.c_int64
            lib.hicache_open_fds.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_char_p), ctypes.c_int32, P32, ctypes.POINTER(ctypes.c_int8), P32]
            lib.hicache_close_fds.argtypes = [ctypes.c_int64, P32]
        #: a file's time says when its conversation was last used, and HiCacheFile gives it (``_l3_give_times``): no read touches it
        self.keep_times = False
        self._has_touch_paths = hasattr(lib, "hicache_touch_paths")
        if self._has_touch_paths:
            lib.hicache_touch_paths.restype = ctypes.c_int64
            lib.hicache_touch_paths.argtypes = [
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_int8),
            ]
        self._has_direct_write = hasattr(lib, "hicache_write_pages_direct")
        if self._has_direct_write:
            lib.hicache_write_pages_direct.restype = ctypes.c_int64
            lib.hicache_write_pages_direct.argtypes = [
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int8),
                ctypes.POINTER(ctypes.c_int32),
            ]

        lib.hicache_write_pages.restype = ctypes.c_int64
        lib.hicache_write_pages.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int8),
        ]

    def _sums(self) -> None:
        """PAGE-SUM's switch, asked at every batch; the library is only told of a turn (a call out of Python hands the interpreter's lock over). A load is read by several threads: whoever finds a turn noted reads by it, so
        it is noted behind the telling; and an answer from before a turn must not turn the switch back, so it is asked once more under the lock."""
        if self._sum_below is None or self._sum_below == (SUM_BELOW if page_sum_on() else 0):
            return
        with self._sum_turn:
            below = SUM_BELOW if page_sum_on() else 0
            if below != self._sum_below:
                self._lib.hicache_sum_set(below)
                self._sum_below = below

    def _read(self, got, read, *args) -> None:
        """One read of the library on this thread, its pages counted besides for the request ``got`` (:mod:`l3_returns`; None = for nobody)."""
        if got is None or self._sum_mine is None:
            read(*args)
            return
        self._sum_mine(got.pages)
        try:
            read(*args)
        finally:
            self._sum_mine(None)

    def _sum_counted(self) -> list[int]:
        c = (ctypes.c_int64 * len(SUM_COUNTS))()
        self._lib.hicache_sum_counts(c, len(SUM_COUNTS))
        return [int(v) for v in c]

    def sum_counts(self) -> dict:
        """Since this process loaded the helper, :meth:`prove_sums` left out: sums ``set``, pages the filesystem took none for (``unset``), read and ``right``, read without one (``bare``: a page of an older server), read
        and ``wrong``, wrong past the page cache and right the ordinary way (``again``), parts read and not checked (``part``)."""
        return {k: v - z for k, v, z in zip(SUM_COUNTS, self._sum_counted(), self._sum_zero)}

    def prove_sums(self, root: str) -> str:
        """The check shown where it has to work, on the store's own filesystem: a page is written under ``root``, taken, changed by one bit and not taken any more. -> "" = so it was, else what was not. Nothing of it stays."""
        from flliper.srt.mem_cache.canonical_page_store import marker_path, part_path

        if not page_sum_on():
            return "switched off"
        path, size, before = os.path.join(root, f".page-sum-{os.getpid()}-{threading.get_ident()}"), 8192, self._sum_counted()
        raw = ctypes.create_string_buffer(os.urandom(size) + bytes(size + 4096), 2 * size + 4096)
        at = (ctypes.addressof(raw) + 4095) // 4096 * 4096
        try:
            if self.write_pages([path], [size], [((0, size),)], [ctypes.addressof(raw)], False) != [0]:
                return "no page could be written"
            if not self._sum_counted()[0] > before[0]:
                return "the filesystem takes no attributes: pages go without a checksum"
            taken = self.read_pages_mt([path], [size], [((0, size),)], [at], False, 1, direct=True)[0]
            with open(path, "r+b") as f:
                f.seek(size // 2)
                b = f.read(1)[0]
                f.seek(size // 2)
                f.write(bytes([b ^ 1]))
            then = self.read_pages_mt([path], [size], [((0, size),)], [at], False, 1, direct=True)[0]
            return "" if (taken, then) == (0, WRONG) else f"a right page was read as {taken}, one with another bit as {then}"
        except OSError as exc:
            return f"{type(exc).__name__}: {exc}"
        finally:
            self._sum_zero = [z + now - was for z, now, was in zip(self._sum_zero, self._sum_counted(), before)]
            for p in (path, part_path(path), marker_path(path)):
                try:
                    os.unlink(p)
                except OSError:
                    pass

    def sum_files(self, paths: Sequence[str], total: int) -> list[int]:
        """FORMHP-L2-ROOM (pageio.c): can a read of these pages' files tell whether they are what was written? 0 yes, 1 no (written before there were sums), 2 there is no file, 3 the filesystem takes no sums, 4 it is no page:
        another length."""
        n = len(paths)
        if n == 0:
            return []
        status = (ctypes.c_int8 * n)()
        self._lib.hicache_sum_files(n, (ctypes.c_char_p * n)(*[os.fsencode(p) for p in paths]), int(total), status)
        return list(status)

    def write_pages(
        self,
        finals: Sequence[str],
        totals: Sequence[int],
        extents: Sequence[Sequence[tuple[int, int]]],
        payload_ptrs: Sequence[int],
        fsync: bool,
        direct: bool = False,
        direct_counts: Optional[list] = None,
    ) -> list[int]:
        """the canonical extent writer of canonical_page_store for a whole batch, in C.

        S36 (18.10., Soll 2): ``direct=True`` writes every 4-KiB-aligned extent
        through an O_DIRECT descriptor of the locked part file (XFS: the L2 ->
        L3 copy bypasses the page cache); anything unaligned or a filesystem
        without O_DIRECT falls back to the buffered descriptor, page by page,
        with the same statuses. ``direct_counts`` (a list) receives, per page,
        how many extents went direct.

        Status per page: 0 completed and published, 1 partial (marker
        written), 2 already complete, 3 shape refused, 4 io/lock error.
        ``payload_ptrs[i]`` holds the page's extents back to back.
        """
        from flliper.srt.mem_cache.canonical_page_store import marker_path, part_path

        n = len(finals)
        if n == 0:
            return []
        c_final = (ctypes.c_char_p * n)(*[os.fsencode(p) for p in finals])
        c_part = (ctypes.c_char_p * n)(*[os.fsencode(part_path(p)) for p in finals])
        c_mark = (ctypes.c_char_p * n)(*[os.fsencode(marker_path(p)) for p in finals])
        c_total = (ctypes.c_int64 * n)(*[int(t) for t in totals])
        n_ext = (ctypes.c_int64 * n)(*[len(e) for e in extents])
        flat_off = [int(o) for e in extents for o, _ in e]
        flat_len = [int(l) for e in extents for _, l in e]
        m = max(1, len(flat_off))
        c_off = (ctypes.c_int64 * m)(*flat_off)
        c_len = (ctypes.c_int64 * m)(*flat_len)
        c_pay = (ctypes.c_void_p * n)(*[int(p) for p in payload_ptrs])
        status = (ctypes.c_int8 * n)()
        self._sums()
        if direct and self._has_direct_write:
            dcount = (ctypes.c_int32 * n)()
            self._lib.hicache_write_pages_direct(
                n, c_final, c_part, c_mark, c_total, n_ext, c_off, c_len, c_pay,
                1 if fsync else 0, status, dcount,
            )
            if direct_counts is not None:
                direct_counts.extend(int(x) for x in dcount)
            return list(status)
        self._lib.hicache_write_pages(
            n, c_final, c_part, c_mark, c_total, n_ext, c_off, c_len, c_pay,
            1 if fsync else 0, status,
        )
        if direct_counts is not None:
            direct_counts.extend([0] * n)
        return list(status)

    def write_names(self, root: str, names: Sequence[str], total: int, payload_ptrs: Sequence[int], fsync: bool) -> tuple[list[int], list[float], list[int]]:
        """:meth:`write_pages` for pages of one width, each whole, into the sharded store at ``root``. -> (status, when the file was written, the bytes it occupies on the disk), -1 bytes where there is none.

        A copy to the disk store runs beside a thread that launches kernels; that one waits for whatever is computed here in Python, so nothing is but the call's own lists."""
        n = len(names)
        status, when, size = (ctypes.c_int8 * n)(), (ctypes.c_double * n)(), (ctypes.c_int64 * n)()
        if n:
            self._sums()
            _outside(self._lib.hicache_write_names, n, os.fsencode(root), _names(names), int(total), (ctypes.c_void_p * n)(*payload_ptrs), 1 if fsync else 0, status, when, size)
        return list(status), list(when), list(size)

    def stat_names(self, root: str, names: Sequence[str]) -> list[int]:
        """:meth:`stat_sizes` for pages of the sharded store at ``root``."""
        sizes = (ctypes.c_int64 * len(names))()
        if len(names):
            _outside(self._lib.hicache_stat_names, len(names), os.fsencode(root), _names(names), sizes)
        return list(sizes)

    def touch_names(self, root: str, names: Sequence[str]) -> None:
        """:meth:`touch_paths` for pages of the sharded store at ``root``."""
        if len(names):
            _outside(self._lib.hicache_touch_names, len(names), os.fsencode(root), _names(names))

    def read_fds(
        self,
        fds: Sequence[int],
        offs: Sequence[int],
        lens: Sequence[int],
        out_ptrs: Sequence[int],
        paths: Optional[Sequence[str]] = None,
    ) -> tuple[list[int], list[int]]:
        """S36 KV-DURCHLAUF: ``(status, direct)`` per entry -- ``lens[i]`` bytes
        at ``offs[i]`` of the HELD descriptor ``fds[i]`` into ``out_ptrs[i]``.
        Status 0 ok, 3 short, 4 error, 5 not the bytes that were written
        (PAGE-SUM: ``paths`` = where the files were opened; None = not checked);
        direct 1 = the read went O_DIRECT (a refused aligned read is repeated
        buffered on the same inode)."""
        n = len(fds)
        if n == 0:
            return [], []
        if not self._has_fds:
            raise RuntimeError("pageio helper without hicache_read_fds (stale build)")
        c_fd = (ctypes.c_int32 * n)(*[int(f) for f in fds])
        c_off = (ctypes.c_int64 * n)(*[int(o) for o in offs])
        c_len = (ctypes.c_int64 * n)(*[int(x) for x in lens])
        c_out = (ctypes.c_void_p * n)(*[int(p) for p in out_ptrs])
        status = (ctypes.c_int8 * n)()
        direct = (ctypes.c_int8 * n)()
        self._sums()
        c_paths = None if paths is None else (ctypes.c_char_p * n)(*[os.fsencode(p) for p in paths])
        self._read(_returns.now(), self._lib.hicache_read_fds, n, c_fd, c_off, c_len, c_out, status, direct, c_paths)
        return list(status), list(direct)

    @property
    def has_open_fds(self) -> bool:
        return bool(getattr(self, "_has_open_fds", False))

    def open_fds(self, paths: Sequence[str], direct: bool) -> list[tuple[int, bool, int]]:
        """L3-ONE-CALL: every path opened for reading, in one call -> ``(descriptor, it is O_DIRECT, errno)`` each; descriptor -1 = could not be opened."""
        n = len(paths)
        if n == 0:
            return []
        c_paths = (ctypes.c_char_p * n)(*[os.fsencode(p) for p in paths])
        fds, went, err = (ctypes.c_int32 * n)(), (ctypes.c_int8 * n)(), (ctypes.c_int32 * n)()
        self._lib.hicache_open_fds(n, c_paths, 1 if direct else 0, fds, went, err)
        return [(int(f), bool(d), int(e)) for f, d, e in zip(fds, went, err)]

    def close_fds(self, fds: Sequence[int]) -> int:
        """Every descriptor closed in one call (negative ones passed over); how many were."""
        n = len(fds)
        return int(self._lib.hicache_close_fds(n, (ctypes.c_int32 * n)(*[int(f) for f in fds]))) if n else 0

    def stat_sizes(self, paths: Sequence[str]) -> list[int]:
        """``st_size`` per path, -1 where the path cannot be stat'ed."""
        n = len(paths)
        if n == 0:
            return []
        c_paths = (ctypes.c_char_p * n)(*[os.fsencode(p) for p in paths])
        sizes = (ctypes.c_int64 * n)()
        self._lib.hicache_stat_sizes(n, c_paths, sizes)
        return list(sizes)

    @property
    def has_touch_paths(self) -> bool:
        return bool(getattr(self, "_has_touch_paths", False))

    def touch_paths(self, paths: Sequence[str]) -> list[int]:
        """WAKEEXT-1023: ``utimensat(path, NULL)`` for every path in ONE C call (GIL released once); status per
        path, 0 = touched, 1 = failed (best effort, like the Python touch)."""
        n = len(paths)
        if n == 0:
            return []
        c_paths = (ctypes.c_char_p * n)(*[os.fsencode(p) for p in paths])
        status = (ctypes.c_int8 * n)()
        self._lib.hicache_touch_paths(n, c_paths, status)
        return list(status)

    @property
    def has_read_mt(self) -> bool:
        return bool(self._has_read_mt)

    def read_pages_mt(
        self,
        paths: Sequence[str],
        expect_total: Sequence[int],
        extents: Sequence[Sequence[tuple[int, int]]],
        out_ptrs: Sequence[int],
        touch: bool,
        threads: int,
        progress=None,
        poll_s: float = 0.1,
        direct: bool = False,
        went_direct: Optional[list] = None,
    ) -> list[int]:
        """STOREREAD-1023: ``read_pages`` for the whole batch on ``threads`` C
        threads in ONE ctypes call (one GIL release, one re-acquire).

        ``progress`` (optional, a no-arg callable) is the S23 witness: while
        the C call runs on a helper thread, the caller calls it at most every
        ``poll_s`` and only when the C page counter moved since the last call
        -- a read that stops moving stops reporting, exactly like the pool
        path's per-sub-call report. Status per page as ``read_pages``.

        ``direct``: past the page cache (L3-DIRECT in pageio.c); a page the
        filesystem does not give that way comes the buffered one, same status,
        same bytes. ``went_direct`` (a list) gets one bool a page.
        """
        n = len(paths)
        if n == 0:
            return []
        if not self._has_read_mt:
            raise RuntimeError("pageio helper without hicache_read_pages_mt (stale build)")
        c_paths = (ctypes.c_char_p * n)(*[os.fsencode(p) for p in paths])
        c_total = (ctypes.c_int64 * n)(*[int(t) for t in expect_total])
        n_ext = (ctypes.c_int64 * n)(*[len(e) for e in extents])
        flat_off = [int(o) for e in extents for o, _ in e]
        flat_len = [int(l) for e in extents for _, l in e]
        m = max(1, len(flat_off))
        c_off = (ctypes.c_int64 * m)(*flat_off)
        c_len = (ctypes.c_int64 * m)(*flat_len)
        c_out = (ctypes.c_void_p * n)(*[int(p) for p in out_ptrs])
        status = (ctypes.c_int8 * n)()
        done = ctypes.c_int64(0)
        k = max(1, min(64, int(threads)))
        flags = (ctypes.c_int8 * n)() if direct and self._has_read_direct else None
        self._sums()
        got = _returns.now()                                    # (of this thread: the call may run on a helper of its own)

        def _call():
            args = (n, c_paths, c_total, n_ext, c_off, c_len, c_out, 1 if touch and not self.keep_times else 0, status, k, ctypes.byref(done))
            if flags is None:
                self._read(got, self._lib.hicache_read_pages_mt, *args)
            else:
                self._read(got, self._lib.hicache_read_pages_direct_mt, *args, flags)

        def _result():
            if went_direct is not None:
                went_direct.extend(bool(f) for f in flags) if flags is not None else went_direct.extend([False] * n)
            return list(status)

        if progress is None:
            _call()
            return _result()
        err: list = []

        def _run():
            try:
                _call()
            except BaseException as e:  # noqa: BLE001 - re-raised in the caller
                err.append(e)

        t = threading.Thread(target=_run, name="pageio-read-mt", daemon=True)
        t.start()
        last = -1
        while True:
            t.join(max(0.001, float(poll_s)))
            cur = int(done.value)
            if cur != last:
                last = cur
                try:
                    progress()
                except Exception:  # noqa: BLE001 - a witness never breaks a read
                    pass
            if not t.is_alive():
                break
        if err:
            raise err[0]
        return _result()

    def read_pages(
        self,
        paths: Sequence[str],
        expect_total: Sequence[int],
        extents: Sequence[Sequence[tuple[int, int]]],
        out_ptrs: Sequence[int],
        touch: bool,
    ) -> list[int]:
        """Status per page: 0 ok, 1 missing, 2 size mismatch, 3 short, 4 error,
        5 not the bytes that were written (PAGE-SUM).

        ``out_ptrs[i]`` must point at at least ``sum(len for _, len in
        extents[i])`` writable bytes that stay alive for the call.
        """
        n = len(paths)
        if n == 0:
            return []
        c_paths = (ctypes.c_char_p * n)(*[os.fsencode(p) for p in paths])
        c_total = (ctypes.c_int64 * n)(*[int(t) for t in expect_total])
        n_ext = (ctypes.c_int64 * n)(*[len(e) for e in extents])
        flat_off = [int(o) for e in extents for o, _ in e]
        flat_len = [int(l) for e in extents for _, l in e]
        m = max(1, len(flat_off))
        c_off = (ctypes.c_int64 * m)(*flat_off)
        c_len = (ctypes.c_int64 * m)(*flat_len)
        c_out = (ctypes.c_void_p * n)(*[int(p) for p in out_ptrs])
        status = (ctypes.c_int8 * n)()
        self._sums()
        self._read(_returns.now(), self._lib.hicache_read_pages, n, c_paths, c_total, n_ext, c_off, c_len, c_out, 1 if touch and not self.keep_times else 0, status)
        return list(status)


def _build_path() -> str:
    text = b""
    for p in (_SRC, os.path.join(os.path.dirname(_SRC), "crc32c.h")):
        with open(p, "rb") as f:
            text += f.read()
    digest = hashlib.sha256(text).hexdigest()[:16]
    return os.path.join(
        tempfile.gettempdir(), f"flliper_hicache_pageio_{digest}_{os.getuid()}.so"
    )


def load() -> Optional[PageIO]:
    """The helper, or None (reason logged once) when it cannot be had."""
    global _loaded, _failed
    if _loaded is not None:
        return _loaded
    if _failed:
        return None
    raw = os.environ.get("FLLIPER_HICACHE_PAGEIO", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        _failed = True
        return None
    with _lock:
        if _loaded is not None:
            return _loaded
        if _failed:
            return None
        try:
            so = _build_path()
            if not os.path.exists(so):
                tmp = f"{so}.{os.getpid()}.tmp"
                subprocess.run(
                    ["gcc", "-O2", "-shared", "-fPIC", "-pthread", "-o", tmp, _SRC],
                    check=True,
                    capture_output=True,
                    timeout=120,
                )
                os.replace(tmp, so)
            _loaded = PageIO(ctypes.CDLL(so))
            logger.info("[#1402 pageio] batched page I/O helper loaded from %s", so)
            return _loaded
        except Exception as e:  # noqa: BLE001 - the fallback is the old path
            _failed = True
            logger.warning(
                "[#1402 pageio] helper unavailable (%s: %s); the file backend "
                "stays on the per-syscall Python read path.",
                type(e).__name__,
                str(e)[:200],
            )
            return None
