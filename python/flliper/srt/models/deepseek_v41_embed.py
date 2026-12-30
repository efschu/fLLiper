# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's token embedding in a file on the NVMe instead of in pinned RAM (129 280 rows of 5 120 bf16, 1.23 GiB).

WHY. The server is to run without a page in the swap, some 11 GiB were missing. A round reads one to six rows of this table, a prompt's piece a few thousand, the rest lies there.

WHAT. ``FLLIPER_DS41_EMBED_DIR`` names the folder. :func:`open_table` writes the checkpoint's bytes there once, row behind row, and beside them where they come from and their SHA-256; every start holds
both the file and the checkpoint's tensor against that sum. No folder, another checkpoint's file, a damaged one, no reader: the table stays in RAM as before (``mistral_large_5.HostTable``), a line says why.

* A prompt: ``table[ids]``, its different tokens in one call of the native reader that serves the Engram tables (qwen4_exp_ple_direct_reader.cpp, basalt's, MIT): past the page cache, many threads side by side.
* A round: the host knows its tokens before it goes out and lays their rows (:meth:`EmbedFile.take`) where the recording waits for them (:class:`deepseek_v41_step.Gate`). The drafter behind it starts
  from the token the round itself has named: one row, laid as soon as the host hears of it; its other places are the noise token's, a row that stays on the card. Rows used lately are kept in ordinary
  memory, 64 MiB of them at the most, and which ones is written down beside the file: the next start reads them first. (One began with none: 306 of the first 775 rows of its rounds came
  from the drive, 296 of the next 1 152, and a round's launch came 0.2 to 0.3 ms later than with the table in RAM.)

Fremdprojekte: basalt's table reader (MIT, in the tree since October). llama.cpp keeps such tables on the drive behind a mapping (MIT, ``--lazy-mode on``): the pages it has touched pile up in memory (one
report: 84 % of a table after 189 000 tokens, importstatic.com), and a row that is gone comes back a fault at a time, three a row; not taken."""

from __future__ import annotations

import array
import datetime
import hashlib
import json
import logging
import math
import mmap
import os
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from flliper.srt.models.deepseek_v41_over import send

logger = logging.getLogger(__name__)

ENV, NAME = "FLLIPER_DS41_EMBED_DIR", "embed.weight"
#: bytes of rows kept in memory at the most; rows of one call of the reader (it holds 8 KiB for every 4 of a call); bytes hashed and written at once
KEPT, ROWS_A_CALL, CHUNK = 64 << 20, 1024, 8 << 20
#: pages read side by side: for a prompt, and for a round's one or two rows of three pages (a call wakes every thread its reader has)
THREADS, FEW = 64, 12
_PAGE = 4096


class EmbedFile:
    """The table [rows, hidden] of two-byte values in ``path``. Rows come back as int16 (numpy has no bf16): the checkpoint's bits."""

    device = torch.device("cpu")
    #: the page-locked ring a prompt's rows go over through (deepseek_v41_over), None = by ``Tensor.to``
    over: Any = None

    def __init__(self, path: str, rows: int, hidden: int, dtype: torch.dtype = torch.bfloat16, kept: int = KEPT, reader: Any = None):
        self.path, self.shape, self.dtype, self.width = path, torch.Size((int(rows), int(hidden))), dtype, 2 * int(hidden)
        #: the reader's unit: a part of a row that lies within a page
        self.part = math.gcd(self.width, _PAGE)
        self.reader, self.few = (reader if reader is not None else _reader(path, self.part, n) for n in (THREADS, FEW))
        self.held = np.empty((max(1, int(kept) // self.width), int(hidden)), np.int16)             # (memory where a row is written, not before)
        self.at: Dict[int, int] = {}                                                               # token -> its row in ``held``, the one used last at the end
        self.lock = threading.Lock()
        self.count, self.quiet = {"kept": 0, "read": 0}, False

    # -- the file
    def fetch(self, ids: Sequence[int]) -> np.ndarray:
        """The rows of ``ids`` [k, hidden], read from the file, all of them at once. (A token outside the table: zeros, as the table in RAM has it.)"""
        ids, per, reader = np.asarray(ids, np.int64), self.width // self.part, self.few if 3 * len(ids) <= 2 * FEW else self.reader
        out = np.empty((len(ids), self.width), np.uint8)
        for a in range(0, len(ids), ROWS_A_CALL):
            some = ids[a: a + ROWS_A_CALL]
            keys = some[:, None] * self.width + np.arange(per) * self.part
            keys[(some < 0) | (some >= self.shape[0])] = -1
            err = reader.gather(out[a:].ctypes.data, array.array("q", keys.tobytes()), array.array("q", np.arange(keys.size, dtype=np.int64).tobytes()))
            if err:
                raise OSError(err, f"{self.path}: {os.strerror(err)}")
        return out.view(np.int16)

    # -- a round's
    def has(self, ids: Sequence[int]) -> bool:
        """None of them has to be read."""
        return all(t in self.at for t in ids)

    def take(self, ids: Sequence[int]) -> np.ndarray:
        """The rows of a round's tokens [k, hidden]: those used lately out of memory, the others from the file."""
        own = list(dict.fromkeys(int(t) for t in ids))
        out, read = self._rows(own)
        self.count["kept"] += len(own) - read
        self.count["read"] += read
        if len(own) == len(ids):
            return out
        place = {t: i for i, t in enumerate(own)}
        return out[[place[int(t)] for t in ids]]

    def _rows(self, own: List[int]) -> Tuple[np.ndarray, int]:
        """The rows of ``own``, every token once; how many of them were read."""
        with self.lock:
            place = [self.at.pop(t, -1) for t in own]
            here, miss = ([i for i, p in enumerate(place) if (p >= 0) == there] for there in (True, False))
            self.at.update((own[i], place[i]) for i in here)                                       # (used now: behind the others)
            if not miss:
                return self.held[place], 0
            want = [own[i] for i in miss]
            got = self.fetch(want)
            out = got
            if here:
                out = np.empty((len(own), self.shape[1]), np.int16)
                out[here], out[miss] = self.held[[place[i] for i in here]], got
            self._keep(want, got)
            return out, len(miss)

    def _keep(self, ids: List[int], rows: np.ndarray) -> None:
        """``rows`` stay, in the place of those that nobody has used for longest."""
        some, n = [i for i, t in enumerate(ids) if 0 <= t < self.shape[0]][-len(self.held):], len(self.at)
        place = [n + i if n + i < len(self.held) else self.at.pop(next(iter(self.at))) for i in range(len(some))]
        self.held[place] = rows[some]
        self.at.update((ids[i], p) for i, p in zip(some, place))

    # -- a prompt's
    def __getitem__(self, ids: torch.Tensor) -> torch.Tensor:
        """The rows of ``ids`` [T] on their card."""
        return self.on(ids.cpu(), ids.device)

    def on(self, ids: torch.Tensor, device: Any) -> torch.Tensor:
        """The rows of ``ids`` [T], which lie in RAM, on ``device``. (Tokens that are fetched back from a card make the host wait until all it has been given is through.)"""
        own, back = np.unique(ids.numpy().reshape(-1), return_inverse=True)
        rows = send(self.over, torch.from_numpy(self._rows(own.tolist())[0]), device).view(self.dtype)
        return rows.index_select(0, send(self.over, torch.from_numpy(back.reshape(-1)), device))

    # -- from one start to the next
    def remember(self) -> None:
        """Which tokens' rows are kept, the one used last at the end."""
        with self.lock:
            ids = np.fromiter(self.at, np.int32, len(self.at))
        try:
            ids.tofile(self.path + ".used.tmp")
            os.replace(self.path + ".used.tmp", self.path + ".used")
        except OSError as exc:
            if not self.quiet:
                self.quiet = True
                logger.warning("DS41 embedding: which rows were used is not written down (%s), the next start begins with none", exc)

    def recall(self) -> int:
        """The rows of those tokens out of the file; -> how many. (The list decides only what is read ahead.)"""
        try:
            ids = np.fromfile(self.path + ".used", np.int32)
        except OSError:
            return 0
        self._rows(list(dict.fromkeys(ids[(ids >= 0) & (ids < self.shape[0])].tolist()))[-len(self.held):])
        return len(self.at)

    def said(self) -> str:
        """What the rounds since the last call have asked for."""
        n, self.count = self.count, {"kept": 0, "read": 0}
        return f"embedding rows: {n['kept']} from memory, {n['read']} from the file"

    def in_ram(self) -> Any:
        """The whole table in pinned RAM after all."""
        from flliper.srt.models.mistral_large_5 import HostTable

        table = HostTable(self.shape[0], self.shape[1], self.dtype)
        for a in range(0, self.shape[0], ROWS_A_CALL):
            table.t[a: a + ROWS_A_CALL] = torch.from_numpy(self.fetch(range(a, min(a + ROWS_A_CALL, self.shape[0])))).view(self.dtype)
        return table


def _reader(path: str, part: int, threads: int) -> Any:
    from flliper.srt.models.qwen4_exp_ple_pread_worker import _NativeReader
    from flliper.srt.models.qwen4_exp_ple_prefetch import native_reader_lib

    lib = native_reader_lib()
    if lib is None:
        raise RuntimeError("no native reader")
    return _NativeReader(lib, [path], part, threads, 0)


def _bytes(t: torch.Tensor) -> Iterator[memoryview]:
    raw = t.contiguous().view(torch.int16).numpy().reshape(-1).view(np.uint8)
    for a in range(0, raw.size, CHUNK):
        yield memoryview(raw[a: a + CHUNK])


def _of_file(path: str) -> Iterator[memoryview]:
    """The file's bytes past the page cache: what the drive holds, and nothing of it stays in memory."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        at, buf = 0, mmap.mmap(-1, CHUNK)
        while True:
            n = os.preadv(fd, [buf], at)
            if n <= 0:
                return
            yield memoryview(buf)[:n]
            at += n
            if n % _PAGE:
                return
    finally:
        os.close(fd)


def _sum(parts: Iterator[memoryview]) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
        p.release()
    return h.hexdigest()


def _write(path: str, t: torch.Tensor) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            for p in _bytes(t):
                f.write(p)
            f.flush()
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _origin(checkpoint: str) -> Dict[str, Any]:
    """Where the tensor comes from: the checkpoint's folder, its index and the shard."""
    out: Dict[str, Any] = {"checkpoint": checkpoint, "tensor": NAME}
    try:
        index = os.path.join(checkpoint, "model.safetensors.index.json")
        with open(index, "rb") as f:
            raw = f.read()
        out.update(index_sha256=hashlib.sha256(raw).hexdigest(), shard=json.loads(raw)["weight_map"].get(NAME))
    except (OSError, ValueError, KeyError) as exc:
        out["index"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    return out


def open_table(t: torch.Tensor, checkpoint: str) -> Optional[EmbedFile]:
    """The checkpoint's table ``t`` as a file in the folder ``FLLIPER_DS41_EMBED_DIR`` names. None: it stays in RAM, the log says why."""
    folder, t0 = os.environ.get(ENV, "").strip(), time.perf_counter()
    if not folder:
        logger.info("DS41 embedding: in RAM as asked, %.2f GiB pinned, the card fetches its rows by itself (%s names no folder)", 2 * t.numel() / 2**30, ENV)
        return None
    path, note = os.path.join(folder, NAME + ".bf16"), os.path.join(folder, NAME + ".json")
    try:
        if not os.path.isdir(folder):
            raise RuntimeError(f"{ENV}={folder} is no folder")
        if t.dtype != torch.bfloat16:
            raise RuntimeError(f"the checkpoint's table is {t.dtype}")
        want = {"rows": int(t.shape[0]), "hidden": int(t.shape[1]), "dtype": "bfloat16", "sha256": _sum(_bytes(t))}
        new = not os.path.exists(note)
        if new:
            _write(path, t)
        else:
            with open(note) as f:
                have = json.load(f)
            odd = [k for k in want if have.get(k) != want[k]]
            if odd:
                raise RuntimeError(f"{note} is of another table ({', '.join(f'{k} {have.get(k)} against {want[k]}' for k in odd)}); it is written anew once both files are gone")
        size = os.path.getsize(path)
        if size != 2 * t.numel() or _sum(_of_file(path)) != want["sha256"]:
            raise RuntimeError(f"{path} ({size} bytes) is not what {'was just written' if new else 'its note says'}; it is written anew once both files are gone")
        table = EmbedFile(path, want["rows"], want["hidden"])
        if new:
            with open(note + ".tmp", "w") as f:
                json.dump({**want, "bytes": size, "from": _origin(checkpoint), "written": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}, f, indent=1)
            os.replace(note + ".tmp", note)
        n = table.recall()
        logger.info("DS41 embedding: %d x %d in %s (%s, sha256 %s, %.1f s), %.2f GiB less in RAM; %d rows are kept in memory at the most, %d used before are there", *t.shape, path,
                    "written now" if new else "as it was", want["sha256"][:16], time.perf_counter() - t0, 2 * t.numel() / 2**30, len(table.held), n)
        return table
    except Exception as exc:  # noqa: BLE001 -- named; the table in RAM is the way it has always been
        logger.warning("DS41 embedding: stays in RAM, %.2f GiB pinned (%s: %s)", 2 * t.numel() / 2**30, type(exc).__name__, str(exc)[:300])
        return None
