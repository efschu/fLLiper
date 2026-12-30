# SPDX-License-Identifier: Apache-2.0
"""Ctypes loader of ``l3d.c`` (FORMHP-L3D, line l3 21.12.): compiled on first use with the system ``gcc`` into the temp directory,
keyed by the source's hash (pageio.py's pattern: a changed source never runs stale code; each process compiles to a private name and
``os.replace``s it into place). Unlike pageio there is no Python fallback: without the helper L3D stays off, named once."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import subprocess
import tempfile
import threading
from typing import List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "l3d.c")
_lock = threading.Lock()
_lib: Optional[ctypes.CDLL] = None
_failed: Optional[str] = None

I64, I32, U64P, I64P, I8P, VP = ctypes.c_int64, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int64), \
    ctypes.POINTER(ctypes.c_int8), ctypes.c_void_p
CHARPP = ctypes.POINTER(ctypes.c_char_p)


def _declare(L: ctypes.CDLL) -> None:
    L.l3d_crc32c.restype, L.l3d_crc32c.argtypes = ctypes.c_uint32, [VP, I64, ctypes.c_uint32]
    L.l3d_crc_hw.restype, L.l3d_crc_hw.argtypes = I32, []
    L.l3d_page_bytes.restype, L.l3d_page_bytes.argtypes = I64, [I32, I64, I64, I64]
    L.l3d_build_pages.restype = I64
    L.l3d_build_pages.argtypes = [I32, I64, I64, I64P, U64P, U64P, I64, VP, I64, ctypes.POINTER(VP)]
    L.l3d_scatter_rows.restype = I64
    L.l3d_scatter_rows.argtypes = [I32, I64, ctypes.POINTER(VP), I64, I64, I64P, U64P, U64P, I64, VP, I64]
    L.l3d_scatter_rows_mt.restype = I64
    L.l3d_scatter_rows_mt.argtypes = [I32, I64, ctypes.POINTER(VP), I64, I64, I64P, U64P, U64P, I64, VP, I64, I32]
    L.l3d_build_pages_mt.restype = I64
    L.l3d_build_pages_mt.argtypes = [I32, I64, I64, I64P, U64P, U64P, I64, VP, I64, ctypes.POINTER(VP), I32]
    L.l3d_copy_strided.restype, L.l3d_copy_strided.argtypes = I64, [VP, I64, VP, I64, I64, I64]
    L.l3d_restore_pages_mt.restype = I64
    L.l3d_restore_pages_mt.argtypes = [I64, CHARPP, I64, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                                       ctypes.c_uint64, I64, I64P, I64P, I64P, I64P, U64P, U64P, VP, I64, I32, I8P]
    L.l3d_check_pages.restype = I64
    L.l3d_check_pages.argtypes = [I64, ctypes.POINTER(VP), ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                                  ctypes.c_uint64, I64, ctypes.POINTER(ctypes.c_uint32), I8P]
    L.l3d_write_files.restype = I64
    L.l3d_write_files.argtypes = [I64, CHARPP, CHARPP, ctypes.POINTER(VP), I64P, I64P, I32, I8P, I8P]
    L.l3d_read_files_mt.restype = I64
    L.l3d_read_files_mt.argtypes = [I64, CHARPP, ctypes.POINTER(VP), I64P, I32, I32, I8P, I8P]
    L.l3d_read_files_crc_mt.restype = I64
    L.l3d_read_files_crc_mt.argtypes = [I64, CHARPP, ctypes.POINTER(VP), I64P, I32, I32, I8P, I8P, I64, I64, ctypes.POINTER(ctypes.c_uint32)]
    L.l3d_touch.restype, L.l3d_touch.argtypes = I64, [I64, CHARPP, I64P, I8P, I32]
    L.l3d_unlink.restype, L.l3d_unlink.argtypes = I64, [I64, CHARPP, I8P]
    L.l3d_unlink_unused.restype, L.l3d_unlink_unused.argtypes = I64, [I64, CHARPP, I64, I8P, VP]
    L.l3d_bytes_below.restype, L.l3d_bytes_below.argtypes = I64, [ctypes.c_char_p, I64P, VP]
    L.l3d_list_new.restype, L.l3d_list_new.argtypes = VP, [ctypes.c_char_p, VP]
    L.l3d_list_free.restype, L.l3d_list_free.argtypes = None, [VP]
    L.l3d_list_n.restype, L.l3d_list_n.argtypes = I64, [VP]
    L.l3d_list_rest.restype, L.l3d_list_rest.argtypes = ctypes.c_char_p, [VP, I32]
    L.l3d_list_get.restype, L.l3d_list_get.argtypes = None, [VP, VP, VP, VP, VP]
    L.l3d_age.restype, L.l3d_age.argtypes = I64, [I64, CHARPP, I64P]
    L.l3d_idx_new.restype, L.l3d_idx_new.argtypes = VP, [I64]
    L.l3d_idx_free.restype, L.l3d_idx_free.argtypes = None, [VP]
    for nm in ("l3d_idx_count", "l3d_idx_bytes", "l3d_idx_cap"):
        getattr(L, nm).restype, getattr(L, nm).argtypes = I64, [VP]
    L.l3d_idx_put.restype, L.l3d_idx_put.argtypes = I64, [VP, I64, U64P, I64P, I64P]
    L.l3d_idx_has.restype, L.l3d_idx_has.argtypes = I64, [VP, I64, U64P, I8P]
    L.l3d_idx_run.restype, L.l3d_idx_run.argtypes = I64, [VP, I64, U64P]
    L.l3d_idx_set.restype, L.l3d_idx_set.argtypes = I64, [VP, I64, U64P, I64P, I32]
    L.l3d_idx_del.restype, L.l3d_idx_del.argtypes = I64, [VP, I64, U64P]
    L.l3d_idx_oldest.restype, L.l3d_idx_oldest.argtypes = I64, [VP, I64, I64, U64P, I64P]
    L.l3d_census.restype, L.l3d_census.argtypes = I64, [VP, ctypes.c_char_p, ctypes.c_char_p, I64P, VP]


def _build_path() -> str:
    text = b""
    for p in (_SRC, os.path.join(os.path.dirname(_SRC), "crc32c.h")):
        with open(p, "rb") as f:
            text += f.read()
    digest = hashlib.sha256(text).hexdigest()[:16]
    return os.path.join(tempfile.gettempdir(), f"flliper_l3d_{digest}_{os.getuid()}.so")


def lib() -> Optional[ctypes.CDLL]:
    """The helper, or None (the reason in :func:`failure`)."""
    global _lib, _failed
    if _lib is not None or _failed is not None:
        return _lib
    with _lock:
        if _lib is not None or _failed is not None:
            return _lib
        try:
            so = _build_path()
            if not os.path.exists(so):
                tmp = f"{so}.{os.getpid()}.tmp"
                subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-pthread", "-o", tmp, _SRC], check=True, capture_output=True, timeout=120)
                os.replace(tmp, so)
            L = ctypes.CDLL(so)
            _declare(L)
            _lib = L
        except Exception as exc:  # noqa: BLE001 -- named once by the caller
            _failed = f"{type(exc).__name__}: {str(exc)[:200]}"
            _lib = None
    return _lib


def failure() -> Optional[str]:
    return _failed


# ------------------------------------------------------------------------------------------------------------- small wrappers
def u64_array(vals: Sequence[int]):
    n = len(vals)
    return (ctypes.c_uint64 * max(1, n))(*[int(v) & 0xFFFFFFFFFFFFFFFF for v in vals])


def i64_array(vals: Sequence[int]):
    n = len(vals)
    return (ctypes.c_int64 * max(1, n))(*[int(v) for v in vals])


def c_paths(paths: Sequence[str]):
    n = len(paths)
    return (ctypes.c_char_p * max(1, n))(*[os.fsencode(p) for p in paths])


def ptrs(addrs: Sequence[int]):
    n = len(addrs)
    return (ctypes.c_void_p * max(1, n))(*[int(a) for a in addrs])


def crc32c(addr: int, n: int, crc: int = 0) -> int:
    return int(lib().l3d_crc32c(ctypes.c_void_p(int(addr)), int(n), ctypes.c_uint32(int(crc))))


def write_files(finals: Sequence[str], parts: Sequence[str], bufs: Sequence[int], lens: Sequence[int], fsync: bool = False,
                whens: Optional[Sequence[int]] = None) -> Tuple[List[int], List[int]]:
    """``whens``: the files' times (ns); None = now."""
    n = len(finals)
    if n == 0:
        return [], []
    st, dr = (ctypes.c_int8 * n)(), (ctypes.c_int8 * n)()
    lib().l3d_write_files(n, c_paths(finals), c_paths(parts), ptrs(bufs), i64_array(lens), None if whens is None else i64_array(whens), 1 if fsync else 0, st, dr)
    return list(st), list(dr)


def read_files(paths: Sequence[str], bufs: Sequence[int], lens: Sequence[int], threads: int, touch: bool = True
               ) -> Tuple[List[int], List[int]]:
    n = len(paths)
    if n == 0:
        return [], []
    st, dr = (ctypes.c_int8 * n)(), (ctypes.c_int8 * n)()
    lib().l3d_read_files_mt(n, c_paths(paths), ptrs(bufs), i64_array(lens), 1 if touch else 0, int(threads), st, dr)
    return list(st), list(dr)


def read_files_crc(paths: Sequence[str], bufs: Sequence[int], lens: Sequence[int], threads: int, crc_off: int, crc_len: int,
                   touch: bool = False) -> Tuple[List[int], List[int]]:
    """Like :func:`read_files`; each file's crc32c of [crc_off, crc_off + crc_len) is computed on the reader thread. -> (status, crcs)."""
    n = len(paths)
    if n == 0:
        return [], []
    st, dr = (ctypes.c_int8 * n)(), (ctypes.c_int8 * n)()
    crcs = (ctypes.c_uint32 * n)()
    lib().l3d_read_files_crc_mt(n, c_paths(paths), ptrs(bufs), i64_array(lens), 1 if touch else 0, int(threads), st, dr, int(crc_off),
                                int(crc_len), crcs)
    return list(st), list(crcs)


def restore_pages(paths: Sequence[str], file_len: int, keys32: bytes, P: int, L: int, row_kv: int, row_idx: int, payload: int,
                  hdr_bytes: int, row_from: Sequence[int], row_n: Sequence[int], slot_at: Sequence[int], slots_addr: int, kbase, vbase,
                  idx_dst: int, total_rows: int, threads: int) -> Tuple[int, List[int]]:
    """Basalt's read_parts for page files (l3d_restore_pages_mt): ``threads`` readers, each its own aligned buffer, read O_DIRECT +
    check + copy the rows into the host copy and the index rows into ``idx_dst`` per page, one call without the GIL.
    -> (pages done, or -2 for a row range / row id out of bounds; status per page: 0 ok, 1 missing, 2 size, 3 short, 4 error,
    5 header / key, 6 crc32c, 7 not reached)."""
    n = len(paths)
    if n == 0:
        return 0, []
    st = (ctypes.c_int8 * n)()
    rc = lib().l3d_restore_pages_mt(n, c_paths(paths), int(file_len), keys32, int(P), int(L), int(row_kv), int(row_idx), int(payload),
                                    int(hdr_bytes), i64_array(row_from), i64_array(row_n), i64_array(slot_at),
                                    ctypes.cast(ctypes.c_void_p(int(slots_addr)), I64P), kbase, vbase, ctypes.c_void_p(int(idx_dst)),
                                    int(total_rows), int(threads), st)
    return int(rc), list(st)


def check_pages(bufs: Sequence[int], keys32: bytes, P: int, L: int, row_kv: int, row_idx: int, payload: int, hdr_bytes: int,
                crcs: Optional[Sequence[int]] = None) -> List[int]:
    """Header + crc check of a batch of page buffers in one call -> status per page (0 ok, 1 header / key, 2 crc)."""
    n = len(bufs)
    if n == 0:
        return []
    st = (ctypes.c_int8 * n)()
    cr = (ctypes.c_uint32 * n)(*[int(c) & 0xFFFFFFFF for c in crcs]) if crcs is not None else None
    lib().l3d_check_pages(n, ptrs(bufs), keys32, int(P), int(L), int(row_kv), int(row_idx), int(payload), int(hdr_bytes), cr, st)
    return list(st)


def touch(paths: Sequence[str], whens: Sequence[int], fresh: bool = False) -> int:
    """The files get these times (ns), one after the other; one that has a later time keeps it, unless (``fresh``) that is only the time of its writing. -> how many are there."""
    n = len(paths)
    if n == 0:
        return 0
    st = (ctypes.c_int8 * n)()
    return int(lib().l3d_touch(n, c_paths(paths), i64_array(whens), st, int(fresh)))


def unlink(paths: Sequence[str]) -> int:
    n = len(paths)
    if n == 0:
        return 0
    st = (ctypes.c_int8 * n)()
    return int(lib().l3d_unlink(n, c_paths(paths), st))


def _at(stop) -> Optional[int]:
    """Where a walk looks whether it is to leave off (:class:`formhp_l3d_pot.Stop`); None: it never is."""
    return None if stop is None else stop.at


def unlink_unused(paths: Sequence[str], since: int, stop=None) -> Tuple[int, List[int]]:
    """Those of the files go that have no time from ``since`` (ns) on. -> (bytes that have gone, a status each: 0 gone, 1 the disk does not let go of it, 2 it is younger and stays, 3 ``stop`` came first)."""
    n = len(paths)
    if n == 0:
        return 0, []
    st = (ctypes.c_int8 * n)()
    return int(lib().l3d_unlink_unused(n, c_paths(paths), int(since), st, _at(stop))), list(st)


def bytes_below(directory: str, stop=None) -> Tuple[int, int]:
    """(bytes, files) of everything below a folder; with ``stop`` set, of what was seen until then."""
    files = ctypes.c_int64(0)
    return int(lib().l3d_bytes_below(os.fsencode(directory), ctypes.byref(files), _at(stop))), int(files.value)


def listing(directory: str, stop=None):
    """What lies in a store of the file backend (``<xx>/<64 hex><rest>``), as arrays, a file each: (what stands behind the hashes, the hashes [n, 64] as bytes, which of the former a file has, -1 = it has no such name or is still being
    written, its time in ns, its size). None: ``stop`` came first, or there is no memory."""
    import numpy as np

    L = lib()
    h = L.l3d_list_new(os.fsencode(directory), _at(stop))
    if not h:
        return None
    try:
        n, rests = int(L.l3d_list_n(h)), []
        while (r := L.l3d_list_rest(h, len(rests))) is not None:
            rests.append(os.fsdecode(r))
        hashes, rest, when, size = np.empty((n, 64), np.uint8), np.empty(n, np.int32), np.empty(n, np.int64), np.empty(n, np.int64)
        L.l3d_list_get(h, *(x.ctypes.data for x in (hashes, rest, when, size)))
        return rests, hashes, rest, when, size
    finally:
        L.l3d_list_free(h)


def age(paths: Sequence[str], whens: Sequence[int]) -> int:
    """Files whose time is not ours yet get the later one of theirs and this (ns). -> how many had an earlier one."""
    return int(lib().l3d_age(len(paths), c_paths(paths), i64_array(whens))) if len(paths) else 0


class KeyIndex:
    """The presence index of 64-bit page keys (size, time in ns) in C -- no Python object per page. NOT thread-safe: the owner serialises."""

    def __init__(self, cap_pow2: int):
        self._L = lib()
        self._h = self._L.l3d_idx_new(int(cap_pow2))
        if not self._h:
            raise MemoryError(f"l3d index of {cap_pow2} entries")
        self.cap = int(cap_pow2)

    def close(self) -> None:
        if self._h:
            self._L.l3d_idx_free(self._h)
            self._h = None

    def __del__(self):  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def count(self) -> int:
        return int(self._L.l3d_idx_count(self._h))

    def bytes(self) -> int:
        return int(self._L.l3d_idx_bytes(self._h))

    def put(self, keys: Sequence[int], sizes: Sequence[int], whens: Sequence[int]) -> int:
        n = len(keys)
        return int(self._L.l3d_idx_put(self._h, n, u64_array(keys), i64_array(sizes), i64_array(whens))) if n else 0

    def has(self, keys: Sequence[int]) -> List[int]:
        n = len(keys)
        if not n:
            return []
        out = (ctypes.c_int8 * n)()
        self._L.l3d_idx_has(self._h, n, u64_array(keys), out)
        return list(out)

    def run(self, keys: Sequence[int]) -> int:
        n = len(keys)
        return int(self._L.l3d_idx_run(self._h, n, u64_array(keys))) if n else 0

    def set(self, keys: Sequence[int], whens: Sequence[int], forward: bool = False) -> int:
        """The pages that are here get these times, ``forward``: only where they are later. -> how many times changed."""
        import numpy as np

        k, w = np.array(keys, dtype=np.uint64), np.array(whens, dtype=np.int64)
        if len(k) != len(w):
            raise ValueError(f"{len(k)} pages, {len(w)} times")
        return int(self._L.l3d_idx_set(self._h, len(k), k.ctypes.data_as(U64P), w.ctypes.data_as(I64P), 1 if forward else 0)) if len(k) else 0

    def delete(self, keys: Sequence[int]) -> int:
        n = len(keys)
        return int(self._L.l3d_idx_del(self._h, n, u64_array(keys))) if n else 0

    def _oldest(self, want: int):
        want = max(0, min(int(want), self.count()))
        cap = min(self.count(), want + self.TOGETHER)
        ks, ws = (ctypes.c_uint64 * max(1, cap))(), (ctypes.c_int64 * max(1, cap))()
        return (int(self._L.l3d_idx_oldest(self._h, want, cap, ks, ws)) if want else 0), ks, ws

    #: pages of one section that come with the oldest ones, at the most (64 tokens each: 4 million)
    TOGETHER = 1 << 16

    def oldest(self, want: int) -> List[Tuple[int, int]]:
        """[(key, time)], the oldest first: ``want`` of them, and all that are as old as the last one."""
        k, ks, ws = self._oldest(want)
        return [(int(ks[i]), int(ws[i])) for i in range(k)]

    def all(self):
        """Every page: (keys, times) as arrays, the oldest first."""
        import numpy as np

        k, ks, ws = self._oldest(self.count())
        return np.frombuffer(ks, dtype=np.uint64)[:k].copy(), np.frombuffer(ws, dtype=np.int64)[:k].copy()

    def census(self, directory: str, suffix: str, mine: bool = True, stop=None) -> Tuple[int, int]:
        """``mine``: what an ended start has left half written is removed. -> (files, -1 = the index is full, -2 = ``stop`` was set; those removed)"""
        removed = ctypes.c_int64(0)
        n = int(self._L.l3d_census(self._h, os.fsencode(directory), os.fsencode(suffix), ctypes.byref(removed) if mine else None, _at(stop)))
        return n, int(removed.value)
