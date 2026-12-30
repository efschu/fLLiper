# SPDX-License-Identifier: Apache-2.0
"""formhp-dense-spill-1130 (382): ONE file on the NVMe that takes bytes off a card for a pause and gives them back -- no page-locked host mirror.

(the image phase).
The dense weights the 5090 gives to a PF2b episode have a pinned mirror in host RAM (2641 MiB, kept for the boot:
``formhp_pf2b_densefree``); the dense weights of the OTHER layers (~3.7 GiB) would need as much again on a host that stands at 2-9 GiB available. They
are static: written to this file ONCE (the first pause of the boot), read back at the end of every pause.

The file: created in the directory of the form cache (the NVMe the form files are read from with O_DIRECT, 3.3-3.4 GB/s measured 17.11.), opened
O_DIRECT where the filesystem takes it (else buffered, with the pages dropped behind every transfer: ``posix_fadvise(DONTNEED)`` -- the host's page cache
is not a mirror either), UNLINKED right after the open: the bytes live as long as this process holds the descriptor and are gone with it -- a file of
another boot (another quantization, another model) can never be read back. Every range starts on a 4096-byte block and is padded to one.

No torch here: the caller hands a page-aligned buffer (``formhp_formstore.PinnedBlock.view`` / an ``mmap``); :func:`copy_out` / :func:`copy_in` move a
tensor's bytes through it in chunks (blocking copies: the buffer is reused).

Third-party projects: looked at -- torch_memory_saver keeps its backup in host RAM (exactly what is short here), `safetensors` reads through a memory
map (the page cache; the image model's weights have an O_DIRECT reader of their own for the same reason), `torch.save` writes buffered and serialises.
Taken over: nothing; the way of reading is that of this program's own form store (``os.preadv`` into a page-aligned block that is registered with
CUDA)."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-DENSE-SPILL"
BLOCK = 4096
#: the transfer buffer's size (``FLLIPER_FORMHP_DENSE_SPILL_CHUNK_MIB``, default 64): the only host memory a spill costs
CHUNK_ENV = "FLLIPER_FORMHP_DENSE_SPILL_CHUNK_MIB"
#: where the file is made when the caller names no directory (``FLLIPER_FORMHP_DENSE_SPILL_DIR``)
DIR_ENV = "FLLIPER_FORMHP_DENSE_SPILL_DIR"


def chunk_bytes() -> int:
    try:
        mib = int(float(os.environ.get(CHUNK_ENV, "") or 64))
    except (TypeError, ValueError):
        mib = 64
    return max(1, mib) << 20


def pad(n: int) -> int:
    return (int(n) + BLOCK - 1) // BLOCK * BLOCK


class SpillError(RuntimeError):
    pass


class SpillFile:
    """The file. ``reserve(n)`` gives a block-aligned offset for ``n`` bytes; ``write`` / ``read`` move whole blocks through an aligned buffer."""

    def __init__(self, directory: Optional[str] = None, name: str = "dense-spill", keep_name: bool = False):
        d = str(directory or os.environ.get(DIR_ENV, "") or "")
        if not d:
            raise SpillError(f"{MARK}: no directory for the spill file (the form cache's directory, or {DIR_ENV})")
        self.path = os.path.join(d, f".{name}-{os.getpid()}-{int(time.time() * 1e3) % 10**9}.bin")
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
        self.direct = False
        try:
            self.fd = os.open(self.path, flags | getattr(os, "O_DIRECT", 0), 0o600)
            self.direct = bool(getattr(os, "O_DIRECT", 0))
        except OSError:        # a filesystem without O_DIRECT (tmpfs, some overlays): buffered, the pages dropped behind every transfer
            self.fd = os.open(self.path, flags, 0o600)
        self.unlinked = False
        if not keep_name:
            try:
                os.unlink(self.path)       # the bytes live with the descriptor: no file of another boot is ever read back
                self.unlinked = True
            except OSError:
                pass
        self.size = 0
        self.stats: Dict[str, float] = {"writes": 0, "written": 0, "write_ms": 0.0, "reads": 0, "read": 0, "read_ms": 0.0}
        logger.info("%s OPEN %s o_direct=%d unlinked=%d (dense weights without a host mirror go here for a pause and come back from here; the only host "
                    "memory is the transfer buffer of %d MiB)", MARK, self.path, int(self.direct), int(self.unlinked), chunk_bytes() >> 20)

    def reserve(self, nbytes: int) -> int:
        if int(nbytes) <= 0:
            raise SpillError(f"{MARK}: reserve of {nbytes} bytes")
        off = self.size
        self.size += pad(nbytes)
        return off

    def _check(self, offset: int, n: int, buf: Any) -> int:
        if self.fd < 0:
            raise SpillError(f"{MARK}: the file is closed")
        if int(offset) % BLOCK or int(offset) < 0:
            raise SpillError(f"{MARK}: offset {offset} is not on a {BLOCK}-byte block")
        m = pad(n)
        if int(offset) + m > self.size:
            raise SpillError(f"{MARK}: [{offset}, {int(offset) + m}) lies beyond the reserved {self.size} bytes")
        if len(buf) < m:
            raise SpillError(f"{MARK}: the buffer holds {len(buf)} bytes, the padded transfer needs {m}")
        return m

    def write(self, offset: int, buf: Any, n: int) -> None:
        """The first ``n`` bytes of ``buf`` (a page-aligned buffer; the padding up to the block is written with it) to ``offset``."""
        m = self._check(offset, n, buf)
        t0 = time.perf_counter()
        mv = memoryview(buf)[:m]
        done = 0
        while done < m:
            w = os.pwrite(self.fd, mv[done:], int(offset) + done)
            if w <= 0:
                raise SpillError(f"{MARK}: pwrite returned {w} at {int(offset) + done}")
            done += w
        if not self.direct:
            self._drop(offset, m, sync=True)
        self.stats["writes"] += 1
        self.stats["written"] += int(n)
        self.stats["write_ms"] += (time.perf_counter() - t0) * 1e3

    def read(self, offset: int, buf: Any, n: int) -> None:
        """``n`` bytes from ``offset`` into the head of ``buf`` (whole blocks are read: the buffer must hold the padded length)."""
        m = self._check(offset, n, buf)
        t0 = time.perf_counter()
        mv = memoryview(buf)[:m]
        done = 0
        while done < m:
            r = os.preadv(self.fd, [mv[done:]], int(offset) + done)
            if r <= 0:
                raise SpillError(f"{MARK}: preadv returned {r} at {int(offset) + done} (the file holds {self.size} bytes)")
            done += r
        if not self.direct:
            self._drop(offset, m, sync=False)
        self.stats["reads"] += 1
        self.stats["read"] += int(n)
        self.stats["read_ms"] += (time.perf_counter() - t0) * 1e3

    def _drop(self, offset: int, m: int, sync: bool) -> None:
        try:
            if sync:
                os.fdatasync(self.fd)       # written pages can only be dropped once they are clean
            os.posix_fadvise(self.fd, int(offset), int(m), os.POSIX_FADV_DONTNEED)
        except (OSError, AttributeError):
            pass

    def line(self) -> str:
        s = self.stats
        wr = s["written"] / max(1e-9, s["write_ms"] / 1e3) / 1e9
        rd = s["read"] / max(1e-9, s["read_ms"] / 1e3) / 1e9
        return (f"{MARK} file {self.size >> 20} MiB o_direct={int(self.direct)}: written {int(s['written']) >> 20} MiB in {s['write_ms']:.0f} ms "
                f"({wr:.2f} GB/s, {int(s['writes'])} transfers), read {int(s['read']) >> 20} MiB in {s['read_ms']:.0f} ms ({rd:.2f} GB/s, {int(s['reads'])} transfers)")

    def close(self) -> None:
        if self.fd >= 0:
            try:
                os.close(self.fd)
            finally:
                self.fd = -1
            if not self.unlinked:
                try:
                    os.unlink(self.path)
                except OSError:
                    pass


def copy_out(src_u8: Any, spill: SpillFile, offset: int, buf_t: Any, buf_mem: Any) -> int:
    """The bytes of the 1-D uint8 tensor ``src_u8`` (on any device) into the file at ``offset``, through the buffer (``buf_t`` = its uint8 tensor view,
    ``buf_mem`` = the same memory as a buffer object). Blocking copies -- the buffer is reused chunk after chunk. -> bytes written."""
    nb = int(src_u8.numel())
    step = len(buf_mem) // BLOCK * BLOCK
    if step <= 0:
        raise SpillError(f"{MARK}: a transfer buffer of {len(buf_mem)} bytes holds no block")
    for a in range(0, nb, step):
        n = min(step, nb - a)
        buf_t[:n].copy_(src_u8[a: a + n], non_blocking=False)
        spill.write(int(offset) + a, buf_mem, n)
    return nb


def copy_in(dst_u8: Any, spill: SpillFile, offset: int, buf_t: Any, buf_mem: Any) -> int:
    """The file's bytes at ``offset`` into the 1-D uint8 tensor ``dst_u8``. -> bytes read."""
    nb = int(dst_u8.numel())
    step = len(buf_mem) // BLOCK * BLOCK
    if step <= 0:
        raise SpillError(f"{MARK}: a transfer buffer of {len(buf_mem)} bytes holds no block")
    for a in range(0, nb, step):
        n = min(step, nb - a)
        spill.read(int(offset) + a, buf_mem, n)
        dst_u8[a: a + n].copy_(buf_t[:n], non_blocking=False)
    return nb
