# SPDX-License-Identifier: Apache-2.0
"""The cards' programs lie in a file, as the processor's programs always have.

WHY. For every CUDA module that is loaded the driver keeps the unpacked program two or three times in the C heap of the process: byte for byte the same (PyTorch's and the EXL3 kernels are packed
14-18 times smaller in their libraries). DeepSeek-V4.1, 27.12.2026, counted in the running ranks: 1 300 MiB in the rank of the 5090 (401 images of 193 programs), 368 in each 3080's, 285 in each
V100's -- 2.6 GiB of private memory, which a full host can only write to its swap.

HOW. The code of an ordinary program is a file mapping: the kernel drops its pages when it needs the room and reads them again if somebody asks. :func:`run` gives the cards' programs the same: it
looks for their ELF images in the private memory of this process, writes the whole pages of each into a file without a name, and maps the file over them, at the same addresses, privately. For
the driver nothing changes: the same bytes at the same place, a write makes a private copy of the page, ``free`` gives it back. No function of the driver or of the C library is replaced.
A minute later a line says how much of it the driver has read again (:func:`back_mib`).

WHAT KEEPS IT RIGHT. It runs once, when a rank has built everything and before it says "ready": nobody has asked it for anything, so nobody loads a program. Only an image that is complete (every
section inside it) is touched, and only the pieces of it (256 KiB) that have not changed for :data:`QUIET_S` and are, directly before their switch, what the file gives back from the disk.
Another thread that uses the addresses meanwhile: a READ gets the same bytes, from the old page or from the file (it waits for the kernel's switch, never sees a hole); a WRITE before the last
look is noticed and the piece stays memory; a write after the switch makes a private copy; a write in the some hundred millionths of a second between the last look and the switch of its piece
would be LOST. No copy of a loaded program has ever been seen to change (731 MiB of copies in a running rank were equal byte for byte, 27.12.2026), and freed blocks change hands only where
programs are loaded -- which is why it runs then and not later. (``userfaultfd`` would hold writers; Docker forbids the call.)

WHEN IT FAILS. Before a piece is switched: everything stays memory, a line says why, the rank goes on. Afterwards the mappings are held against the file; anything else than expected is a
:class:`CardCodeError`, and the rank ends before "ready". What is left for later is what every program has with its own code: a disk that cannot read a page any more ends the process.
``FLLIPER_CARD_CODE_FILE=0`` switches it off, ``FLLIPER_CARD_CODE_DIR`` names the directory (default: ``TRITON_CACHE_DIR``, else the temporary one; it must be on a disk). The file has
no name: it is gone when the process ends.

Fremdprojekte: nothing found that does this for the CUDA driver (searched 27.12.2026: KSM merges only pages with the same alignment, these copies are shifted against each other; the driver's own
``CU_LIBRARY_BINARY_IS_PRESERVED`` is for modules a program loads itself, not for the kernels linked into PyTorch). Own part: all of it; the parts are the kernel's (``/proc/self/mem``,
``mmap``)."""

from __future__ import annotations

import ctypes
import errno
import logging
import os
import struct
import tempfile
import threading
import time
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "CARD-CODE-FILE"
ENV, DIR_ENV = "FLLIPER_CARD_CODE_FILE", "FLLIPER_CARD_CODE_DIR"
PAGE = 4096
ELF, EM_CUDA = b"\x7fELF\x02\x01", 190
#: smaller images stay (all below 1 MiB together: 16 of the 1 300 MiB)
SMALLEST = 256 << 10
QUIET_S = 1.0
#: when the line about what the driver has read again is written
NOTE_S = 60.0
STEP, PIECE, AT_ONCE = 4 << 20, 256 << 10, 64 << 20
#: mappings a process may have (vm.max_map_count is 65 530); every image splits one into three
MOST_MAPS = 50000


class CardCodeError(RuntimeError):
    """The memory of this process may not be what it was: it must not say "ready"."""


class Image(NamedTuple):
    start: int                 # the whole pages inside the image ...
    size: int                  # ... which are what the file takes over
    offset: int                # in the file


def enabled(environ: Optional[Dict[str, str]] = None) -> bool:
    e = os.environ if environ is None else environ
    return str(e.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


# ------------------------------------------------------------------------------------------------------------------------------------------------- this process's memory
def _regions() -> List[Tuple[int, int]]:
    """The private writable memory without a file behind it: the C heap, its arenas and its single blocks."""
    out = []
    with open("/proc/self/maps") as f:
        for z in f:
            w = z.split(None, 5)
            if w[1] == "rw-p" and w[4] == "0" and (len(w) == 5 or w[5].strip() in ("", "[heap]")):
                a, b = (int(x, 16) for x in w[0].split("-"))
                if b - a >= SMALLEST:
                    out.append((a, b))
    return out


def _runs(pagemap: int, a: int, b: int, swapped: bool) -> Iterator[Tuple[int, int]]:
    """``[a, b)`` without the pages that do not exist (or, unless ``swapped``, are swapped out): reading those would make the kernel map or fetch one for each."""
    mask, start = 0xC0 if swapped else 0x80, None                     # the top byte of an entry: present, swapped
    for p in range(a, b, 64 << 20):
        top = os.pread(pagemap, min(64 << 20, b - p) // PAGE * 8, p // PAGE * 8)[7::8]
        for i in range(0, len(top), 256):                             # a megabyte at once
            block, at = top[i:i + 256], p + i * PAGE
            there = {bool(x & mask) for x in set(block)}
            if there == {True}:
                start = at if start is None else start
            elif there == {False}:
                if start is not None:
                    yield start, at
                    start = None
            else:
                for k, x in enumerate(block):
                    if x & mask:
                        start = at + k * PAGE if start is None else start
                    elif start is not None:
                        yield start, at + k * PAGE
                        start = None
    if start is not None:
        yield start, b


class _Self:
    """Reads of this process's memory that fail with an error where another thread has unmapped it, instead of ending the process. The search and the reads leave the interpreter's lock."""

    def __init__(self) -> None:
        self.fd = os.open("/proc/self/mem", os.O_RDONLY | os.O_CLOEXEC)
        self.buf = bytearray(STEP + PAGE)
        self.view = memoryview(self.buf)
        self.at = ctypes.addressof(ctypes.c_char.from_buffer(self.buf))
        self.find = ctypes.CDLL(None).memmem
        self.find.restype, self.find.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]

    def close(self) -> None:
        os.close(self.fd)

    def read(self, a: int, n: int) -> bytes:
        return os.pread(self.fd, n, a)

    def fill(self, a: int, n: int) -> memoryview:
        got = os.preadv(self.fd, [self.view[:n]], a)
        if got != n:
            raise OSError(f"{got} of {n} bytes at {a:#x}")
        return self.view[:n]

    def hits(self, a: int, b: int) -> Iterator[int]:
        """Where ``ELF`` stands in ``[a, b)``. The caller may send the address to go on from."""
        p = a
        while p < b - len(ELF):
            n = min(STEP, b - p)
            self.fill(p, n)
            o, on = 0, None
            while True:
                q = self.find(self.at + o, n - o, ELF, len(ELF))
                if not q:
                    break
                o = q - self.at + 1
                on = yield p + o - 1
                if on is not None:
                    if on >= p + n:
                        break
                    o = on - p
            p = on if on is not None and on >= p + n else p + n - (len(ELF) if p + n < b else 0)


def _image_size(mem: _Self, a: int, end: int) -> int:
    """The size of the complete CUDA program at ``a``, or 0."""
    try:
        h = mem.read(a, 64)
        if len(h) < 64 or h[:6] != ELF or struct.unpack_from("<H", h, 18)[0] != EM_CUDA:
            return 0
        phoff, shoff = struct.unpack_from("<QQ", h, 32)
        phsize, phnum, shsize, shnum = struct.unpack_from("<4H", h, 54)
        size = max(shoff + shsize * shnum, phoff + phsize * phnum)
        if shsize != 64 or not shnum or not 64 < size <= end - a:
            return 0
        table = mem.read(a + shoff, shsize * shnum)
        if len(table) != shsize * shnum:
            return 0
        filled = 0
        for i in range(shnum):
            kind, = struct.unpack_from("<I", table, i * 64 + 4)
            at, n = struct.unpack_from("<QQ", table, i * 64 + 24)
            filled += kind != 0
            if kind not in (0, 8) and at + n > size:                  # 8: a section without bytes in the file
                return 0
        return size if filled else 0
    except (OSError, OverflowError, struct.error):
        return 0


def find_images(mem: _Self, swapped: bool) -> List[Tuple[int, int]]:
    """``[(address, size)]`` of the cards' programs."""
    out: List[Tuple[int, int]] = []
    pagemap = os.open("/proc/self/pagemap", os.O_RDONLY | os.O_CLOEXEC)
    try:
        for a, b in _regions():
            on = a
            try:
                for r0, r1 in _runs(pagemap, a, b, swapped):
                    r0 = max(r0, on)
                    if r1 - r0 < len(ELF):
                        continue
                    hits, go = mem.hits(r0, r1), None
                    while True:
                        try:
                            at = hits.send(go)
                        except StopIteration:
                            break
                        n = _image_size(mem, at, b)
                        go = at + n if n >= SMALLEST else None
                        if go is not None:
                            out.append((at, n))
                            on = go
            except OSError:                                           # the region is gone: another thread gave it back
                continue
    finally:
        os.close(pagemap)
    return out


# -------------------------------------------------------------------------------------------------------------------------------------------------------------- the file
_FILE: List[int] = []                                                 # the open file; its end is where the next image goes
_END = [0]


def _file(directory: Optional[str]) -> int:
    if not _FILE:
        d = directory or os.environ.get(DIR_ENV) or ""
        if not d:                                                     # where compiled programs of the cards are kept anyway
            d = os.environ.get("TRITON_CACHE_DIR", "")
            d = d if d and os.path.isdir(d) and os.access(d, os.W_OK) else tempfile.gettempdir()
        f = tempfile.TemporaryFile(prefix="flliper-card-code-", dir=d)
        kind = _file_system(os.fstat(f.fileno()).st_dev)
        if kind in ("tmpfs", "ramfs"):
            f.close()
            raise OSError(f"{d} is a {kind}, memory itself: name a directory on a disk ({DIR_ENV})")
        _FILE.append(os.dup(f.fileno()))
        f.close()
    return _FILE[0]


def _file_system(dev: int) -> str:
    want = f"{os.major(dev)}:{os.minor(dev)}"
    try:
        with open("/proc/self/mountinfo") as f:
            for z in f:
                w = z.split()
                if w[2] == want:
                    return w[w.index("-") + 1]
    except (OSError, ValueError, IndexError):
        pass
    return "?"


_MOVED: List[Image] = []                                              # what lies in the file


def back_mib() -> float:
    """How much of what was moved has been touched since (its pages are mapped again)."""
    n, fd = 0, os.open("/proc/self/pagemap", os.O_RDONLY | os.O_CLOEXEC)
    try:
        for m in _MOVED:
            n += sum(x >> 7 for x in os.pread(fd, m.size // PAGE * 8, m.start // PAGE * 8)[7::8])
    finally:
        os.close(fd)
    return n * PAGE / 2**20


def _libc() -> Any:
    lib = ctypes.CDLL(None, use_errno=True)
    lib.mmap.restype, lib.mmap.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    lib.memcmp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    return lib


def _out(fd: int, since: int) -> int:
    os.fdatasync(fd)
    os.posix_fadvise(fd, since, _END[0] - since, os.POSIX_FADV_DONTNEED)
    return _END[0]


def _same(lib: Any, a: int, b: int, n: int) -> bool:
    return lib.memcmp(a, b, n) == 0


def move(ranges: Sequence[Tuple[int, int]], directory: Optional[str] = None, quiet_s: Optional[float] = None, mem: Optional[_Self] = None) -> Tuple[int, int]:
    """Put a file under the whole pages of each ``(address, size)``. -> (ranges, bytes) that lie in it now. Two looks, ``quiet_s`` apart: the first writes the file; the second compares piece by
    piece (:data:`PIECE`) and switches each directly behind its comparison. A piece that is not what it was stays memory."""
    own, mem = mem is None, mem or _Self()
    fd, done, size, first = _file(directory), 0, 0, []
    try:
        t0 = time.monotonic()
        wrote = _END[0]
        for a, n in ranges:
            p0, p1 = (a + PAGE - 1) & -PAGE, (a + n) & -PAGE
            if p1 <= p0:
                continue
            at = _END[0]
            try:
                for o in range(0, p1 - p0, STEP):
                    v = mem.fill(p0 + o, min(STEP, p1 - p0 - o))
                    if os.pwrite(fd, v, at + o) != len(v):
                        raise OSError(errno.ENOSPC, "the file did not take all bytes")
            except OSError as exc:
                if exc.errno in (errno.ENOSPC, errno.EFBIG, errno.EDQUOT):         # everything stays as it was
                    raise
                continue                                              # the block is gone
            first.append(Image(p0, p1 - p0, at))
            _END[0] = at + p1 - p0
            if _END[0] - wrote >= AT_ONCE:                            # to the disk and out of the page cache: this happens where memory is short
                wrote = _out(fd, wrote)
        _out(fd, wrote)
        if first:
            time.sleep(max(0.0, (QUIET_S if quiet_s is None else quiet_s) - (time.monotonic() - t0)))
        lib, was = _libc(), bytearray(PIECE)
        was_at, view = ctypes.addressof(ctypes.c_char.from_buffer(was)), memoryview(was)
        for i in first:
            moved = 0
            for o in range(0, i.size, PIECE):
                n, at = min(PIECE, i.size - o), i.start + o
                try:
                    if os.preadv(fd, [view[:n]], i.offset + o) != n:              # (from the disk: the page cache has been emptied)
                        break
                    mem.fill(at, n)
                except OSError:                                       # the block is gone
                    break
                if not _same(lib, mem.at, was_at, n):
                    break
                if lib.mmap(at, n, 3, 0x12, fd, i.offset + o) != at:              # PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED
                    raise CardCodeError(f"mmap over {n} bytes at {at:#x}: {os.strerror(ctypes.get_errno())}")
                moved += n
            done, size = done + (moved == i.size), size + moved
            if moved:
                _MOVED.append(Image(i.start, moved, i.offset))
            os.posix_fadvise(fd, i.offset, i.size, os.POSIX_FADV_DONTNEED)
    finally:
        if own:
            mem.close()
    return done, size


# ---------------------------------------------------------------------------------------------------------------------------------------------------------- a rank's calls
def _own_mib() -> float:
    try:
        with open("/proc/self/status") as f:
            return sum(int(z.split()[1]) for z in f if z.startswith(("RssAnon", "VmSwap"))) / 1024
    except (OSError, ValueError, IndexError):
        return -1.0


def check() -> None:
    """Every moved range must show the file at its place in ``/proc/self/maps`` (asking the pages themselves would bring them back)."""
    if not _MOVED:
        return
    st, maps = os.fstat(_FILE[0]), []
    with open("/proc/self/maps") as f:
        for z in f:
            w = z.split(None, 5)
            if int(w[4]) == st.st_ino:
                a, b = (int(x, 16) for x in w[0].split("-"))
                maps.append((a, b, int(w[2], 16), w[1]))
    for start, size, offset in _MOVED:
        at = start
        for a, b, off, mode in maps:                                  # (they stand in order; one range may be several)
            if a <= at < b:
                if off + at - a != offset + at - start or mode != "rw-p":
                    break
                at = b
        if at < start + size:
            raise CardCodeError(f"{size} bytes at {start:#x} do not show the file's {offset:#x}")


def run() -> Optional[Tuple[int, int]]:
    """Find and move. -> (programs, bytes). None when it could not be done: said, and everything is as it was. :class:`CardCodeError` when that is not sure."""
    t0, before = time.monotonic(), _own_mib()
    try:
        with open("/proc/self/maps") as f:
            maps = sum(1 for _ in f)
        mem = _Self()
        try:
            found = find_images(mem, True)
            t1 = time.monotonic()
            if maps + 2 * len(found) > MOST_MAPS:
                raise OSError(f"{maps} mappings already")
            n, size = move(found, mem=mem) if found else (0, 0)
        finally:
            mem.close()
        check()
    except CardCodeError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s off: %s: %s -- the cards' programs stay in the memory of this process", MARK, type(exc).__name__, exc)
        return None
    logger.info("%s %d of %d programs of the card lie in a file now: %.0f MiB; private memory of this process %.0f -> %.0f MiB (search %.1f s, all %.1f s; %s=0 = off)", MARK, n, len(found),
                size / 2**20, before, _own_mib(), t1 - t0, time.monotonic() - t0, ENV)
    return n, size


def _driver_here() -> bool:
    with open("/proc/self/maps") as f:
        return any("libcuda.so" in z for z in f)


def _note() -> None:
    time.sleep(NOTE_S)
    logger.info("%s after %.0f s: %.0f of %.0f MiB have been read again (the kernel may drop them any time)", MARK, NOTE_S, back_mib(), sum(m[1] for m in _MOVED) / 2**20)


def after_boot() -> bool:
    """A rank that has built everything, before it says "ready": nobody has asked it for anything yet, so nobody loads a program. :class:`CardCodeError` ends the start."""
    if not enabled() or not _driver_here() or run() is None:
        return False
    threading.Thread(target=_note, daemon=True, name="fh-card-code").start()
    return True
