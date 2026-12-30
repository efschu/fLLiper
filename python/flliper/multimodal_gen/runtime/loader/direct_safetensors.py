# SPDX-License-Identifier: Apache-2.0
"""Read safetensors tensors from disk straight onto a device, without mmap.

``safetensors.safe_open(...).get_tensor`` maps the file into memory; every
byte it touches then sits in the page cache. Loading 15 GiB of weights that
way took 15 GiB off the host's free memory (2026-11-29), on a host where the
inference server leaves 2-8 GiB free. This reader uses plain positioned reads
into a few small reusable buffers (O_DIRECT where the filesystem takes it) and
copies each chunk onto the device, so the host holds a few buffers' worth of
the file at a time and the pages it read are dropped again.

Reading and copying overlap: a reader thread fills the buffers ahead of the
copy. Measured 2026-11-30 on this rig: both NVMe pools deliver 3.1-3.3 GB/s
(dd, O_DIRECT, one or four readers alike), the one-buffer loop loaded the
15 GB of Qwen-Image 2.1 at 1.9 GB/s because each chunk was read and THEN
copied. FLLIPER_IMAGE_READ_AHEAD is the number of buffers the reader may be
ahead (default 3 = 192 MiB of host memory while a file loads); 0 is the old
one-buffer loop. Every finished run logs one line: bytes, seconds, the time
the copy took and the time it waited for the reader.
"""

from __future__ import annotations

import json
import logging
import mmap
import os
import queue
import struct
import threading
import time
from collections.abc import Callable, Iterator

import torch

_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
_ALIGN = 4096
_CHUNK = 64 * 1024 * 1024
READ_AHEAD_ENV = "FLLIPER_IMAGE_READ_AHEAD"
_READ_AHEAD = 3
#: what the last finished iteration did: bytes, seconds, time in the copies, time the copy waited for the reader
LAST: dict = {}
logger = logging.getLogger(__name__)


def read_safetensors_header(path: str) -> tuple[dict, int]:
    """``(tensor table, offset of the data section)``."""
    with open(path, "rb") as stream:
        (length,) = struct.unpack("<Q", stream.read(8))
        table = json.loads(stream.read(length))
    table.pop("__metadata__", None)
    return table, 8 + length


def _open_for_reading(path: str) -> tuple[int, bool]:
    try:
        return os.open(path, os.O_RDONLY | os.O_DIRECT), True
    except OSError:
        return os.open(path, os.O_RDONLY), False


def read_ahead_buffers() -> int:
    """How many chunk buffers the reader thread may fill ahead of the copy (0 = no reader thread)."""
    try:
        return max(0, int(os.environ.get(READ_AHEAD_ENV, _READ_AHEAD)))
    except ValueError:
        return _READ_AHEAD


def _plan(
    files: list[str], key_filter: Callable[[str], bool] | None
) -> list[tuple[str, list[tuple[str, dict, int, int]]]]:
    """``[(path, [(name, meta, begin, size), ...]), ...]`` in file order, the
    filter applied and the dtypes checked before a byte of data is read."""
    plan = []
    for path in files:
        table, base = read_safetensors_header(path)
        tensors = []
        for name, meta in sorted(table.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            if key_filter is not None and not key_filter(name):
                continue
            if _DTYPES.get(meta["dtype"]) is None:
                raise ValueError(
                    f"{path}: tensor {name!r} has unsupported dtype {meta['dtype']}"
                )
            begin, end = (base + offset for offset in meta["data_offsets"])
            tensors.append((name, meta, begin, end - begin))
        plan.append((path, tensors))
    return plan


def _pieces(begin: int, size: int, chunk_bytes: int) -> Iterator[tuple[int, int, int, int]]:
    """The positioned reads of one tensor: ``(aligned file offset, bytes to ask
    for, bytes to skip in the buffer, bytes of the tensor in it)``. O_DIRECT
    wants whole blocks at block offsets; the buffer is a multiple of one."""
    done = 0
    while done < size:
        position = begin + done
        aligned = position - position % _ALIGN
        skip = position - aligned
        want = min(chunk_bytes, skip + size - done)
        want_aligned = min(chunk_bytes, -(-want // _ALIGN) * _ALIGN)
        take = min(want_aligned - skip, size - done)
        yield aligned, want_aligned, skip, take
        done += take


def _read_piece(fd: int, view: memoryview, aligned: int, want_aligned: int, need: int) -> int:
    """Fill ``view[:want_aligned]`` from ``aligned``; -> the bytes read. A short
    read is continued while it ends on a block boundary (anything else is the
    end of the file)."""
    filled = 0
    while filled < need:
        got = os.preadv(fd, [view[filled:want_aligned]], aligned + filled)
        if got <= 0:
            break
        filled += got
        if filled % _ALIGN:
            break
    return filled


def direct_safetensors_iterator(
    files: list[str],
    device: torch.device | str,
    key_filter: Callable[[str], bool] | None = None,
    chunk_bytes: int = _CHUNK,
    read_ahead: int | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield ``(name, tensor on device)`` in file order.

    Tensors are filled chunk by chunk from page-aligned host buffers of
    ``chunk_bytes``; nothing else of the file stays on the host. With
    ``read_ahead`` buffers (default: ``read_ahead_buffers()``) a reader thread
    reads the next chunks while this thread copies the current one."""
    device = torch.device(device)
    ahead = read_ahead_buffers() if read_ahead is None else max(0, int(read_ahead))
    plan = _plan(files, key_filter)
    n_buffers = max(1, ahead)
    buffers = [mmap.mmap(-1, chunk_bytes) for _ in range(n_buffers)]  # anonymous, page-aligned
    views = [memoryview(b) for b in buffers]
    hosts = [torch.frombuffer(b, dtype=torch.uint8) for b in buffers]
    stop = threading.Event()
    free: queue.Queue = queue.Queue()
    ready: queue.Queue = queue.Queue()
    reader = None
    stats = {"bytes": 0, "wait_s": 0.0, "copy_s": 0.0, "read_ahead": ahead, "seconds": 0.0}
    started = time.monotonic()

    def read_all() -> None:
        # the reader thread: every piece of every tensor, in the order the copy takes them
        try:
            for path, tensors in plan:
                fd, direct = _open_for_reading(path)
                try:
                    for _name, _meta, begin, size in tensors:
                        for aligned, want_aligned, skip, take in _pieces(begin, size, chunk_bytes):
                            index = None
                            while index is None:
                                if stop.is_set():
                                    return
                                try:
                                    index = free.get(timeout=0.05)
                                except queue.Empty:
                                    continue
                            filled = _read_piece(fd, views[index], aligned, want_aligned, skip + take)
                            ready.put((index, filled))
                        if not direct:
                            os.posix_fadvise(fd, begin, size, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
        except BaseException as exc:  # noqa: BLE001 -- handed to the copying thread, which raises it
            ready.put(exc)

    try:
        if ahead > 0:
            for index in range(n_buffers):
                free.put(index)
            reader = threading.Thread(target=read_all, name="image-weights-reader", daemon=True)
            reader.start()
        for path, tensors in plan:
            fd, direct = (-1, True) if reader is not None else _open_for_reading(path)
            try:
                for name, meta, begin, size in tensors:
                    dtype = _DTYPES[meta["dtype"]]
                    raw = torch.empty(size, dtype=torch.uint8, device=device)
                    done = 0
                    for aligned, want_aligned, skip, take in _pieces(begin, size, chunk_bytes):
                        if reader is not None:
                            t_wait = time.monotonic()
                            item = ready.get()
                            stats["wait_s"] += time.monotonic() - t_wait
                            if isinstance(item, BaseException):
                                raise item
                            index, filled = item
                        else:
                            index = 0
                            filled = _read_piece(fd, views[0], aligned, want_aligned, skip + take)
                        if filled < skip + take:
                            raise OSError(f"{path}: short read at {aligned} ({filled} of {skip + take} bytes)")
                        t_copy = time.monotonic()
                        raw[done : done + take].copy_(hosts[index][skip : skip + take])
                        stats["copy_s"] += time.monotonic() - t_copy
                        if reader is not None:
                            free.put(index)
                        done += take
                    stats["bytes"] += size
                    if reader is None and not direct:
                        os.posix_fadvise(fd, begin, size, os.POSIX_FADV_DONTNEED)
                    tensor = raw.view(dtype) if size else raw.to(dtype)
                    yield name, tensor.reshape(meta["shape"])
            finally:
                if fd >= 0:
                    os.close(fd)
    finally:
        stop.set()
        if reader is not None:
            reader.join(timeout=30.0)
        stats["seconds"] = time.monotonic() - started
        LAST.clear()
        LAST.update(stats)
        if stats["bytes"] >= 1 << 20:
            logger.info(
                "direct safetensors: %.0f MiB onto %s in %.2f s (%.2f GB/s), copies %.2f s, waited %.2f s for the reader, read_ahead=%d (%s)",
                stats["bytes"] / 2**20, device, stats["seconds"], stats["bytes"] / 1e9 / max(stats["seconds"], 1e-9),
                stats["copy_s"], stats["wait_s"], ahead, ", ".join(os.path.basename(f) for f in files)[:120],
            )
        del hosts
        if reader is None or not reader.is_alive():
            # (a reader that did not end still holds a view: its buffers are left to the garbage collector)
            for view in views:
                view.release()
            for buffer in buffers:
                buffer.close()
