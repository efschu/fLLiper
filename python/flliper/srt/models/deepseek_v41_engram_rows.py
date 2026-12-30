# SPDX-License-Identifier: Apache-2.0
"""The Engram rows of a round of DeepSeek-V4.1 in one call of C++ (deepseek_v41_engram_rows.cpp).

WHY. A round waits for these rows. Those of its drafts are looked up behind its launch, and the card reaches block 1, which reads them, some 0.4 ms later. Row by row from Python (96 preads and as many announcements a token,
numpy around them) the lookup of a round's two drafts took 1.13 ms, 1.10 of them this thread's own time: the card stood in front of block 1 for the rest, 0.7 ms of a round of prose, 1.4 where five drafts are read.

WHAT IT DOES. :meth:`Rows.read` = :meth:`deepseek_v41.Engram.hashes` and ``_Fp8Table.read`` of every table: the numbers of the rows, all reads to the drive at once, the values in fp32. The interpreter is free meanwhile. The rows
read last stay in RAM (:data:`KEEP`), for the reads go past the page cache.

NOBODY STANDS THERE. :meth:`Rows.start` is the same by a thread of the library, for the tokens of several conversations in one call. The rows of the tokens the conversations go on from are fetched while the drafter runs (0.8 ms a
conversation were, one after the other, in front of the launch: 3.1 ms for four). Those of the drafts are asked for in front of the round's launch and fetched beside it; behind the last one the thread itself says at the round's gate
that they are there, without waiting for the interpreter.

``FLLIPER_DS41_ENGRAM_ROWS=0`` (the reader is made at the start; also in the switch file, for the next round) = row by row as before; so does a library that cannot be built or whose first rows are not those of the other way, and the log says why. A prompt's rows are read in bulk
(``Engram.ask_all``) and never come here."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import logging
import os
import shutil
import subprocess
import threading
import time
import types
from typing import Any, List, Optional, Sequence, Tuple

import torch

from flliper.srt import formhp_cpu_lib_cache as _libs

logger = logging.getLogger(__name__)
MARK, ENV = "DS41-ENGRAM-ROWS", "FLLIPER_DS41_ENGRAM_ROWS"
SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deepseek_v41_engram_rows.cpp")
FLAGS = ["-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-pthread"]
#: rows that stay in RAM, 264 bytes each: 136 MiB, the last 10 900 tokens' if no gram came twice
KEEP = 1 << 19
#: tokens the check at the start looks up both ways
CHECK = 4


def on() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def build_library(force: bool = False) -> str:
    """The library, built if it is not there yet; -> its path."""
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cxx is None:
        raise RuntimeError("g++ not found")
    with open(SOURCE, "rb") as f:
        tag = hashlib.sha256(f.read() + " ".join(FLAGS).encode()).hexdigest()[:16]
    so = os.path.join(_libs.lib_dir(cxx), f"libds41_engram_rows_{tag}.so")
    if not _libs.ready(so, force):
        tmp = f"{so}.{os.getpid()}.{threading.get_ident()}.tmp"
        got = subprocess.run([cxx, *FLAGS, SOURCE, "-o", tmp], capture_output=True, text=True)
        if got.returncode:
            raise RuntimeError(f"{cxx}: {got.stderr.strip()[-1500:]}")
        _libs.publish(tmp, so)
    return so


def _library() -> ctypes.CDLL:
    lib, p, i, q = _libs.load(build_library), ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    lib.ds41_er_open.restype, lib.ds41_er_open.argtypes = p, [p, p, i, i, i, i, p, p, p, q, q, p, p, q, i, p]
    lib.ds41_er_rows.restype, lib.ds41_er_rows.argtypes = i, [p, p, p, p, i, p]
    lib.ds41_er_start.restype, lib.ds41_er_start.argtypes = q, [p, p, p, p, i, p, p, q]
    lib.ds41_er_end.restype, lib.ds41_er_end.argtypes = i, [p, q]
    for f, args in ((lib.ds41_er_hashes, [p, p, i, p]), (lib.ds41_er_stats, [p, p]), (lib.ds41_er_close, [p])):
        f.restype, f.argtypes = None, args
    return lib


class Asked:
    """Rows that are on their way into ``out``."""

    __slots__ = ("rows", "number", "out")

    def __init__(self, rows: "Rows", number: int, out: Any):
        self.rows, self.number, self.out = rows, number, out

    def end(self) -> None:
        """Waits until they are there."""
        _well(self.rows.lib.ds41_er_end(self.rows.h, self.number))


def _well(err: int) -> None:
    if err:
        raise OSError(err, f"Engram rows of a round: {os.strerror(err)}")


class Rows:
    """``engram``: the model's tables (deepseek_v41.Engram). ``paged`` = through the page cache, whatever the drive can do."""

    def __init__(self, engram: Any, keep: int = KEEP, paged: bool = False):
        import numpy as np

        from flliper.srt.models.deepseek_v41 import DEAD

        self.engram, self.lib, self.h, self.last = engram, _library(), None, [0] * 10
        tables, err = list(engram.table.values()), ctypes.c_int(0)
        whole = lambda parts, dt: np.ascontiguousarray(np.stack([np.asarray(v).reshape(-1) for v in parts]), dtype=dt)  # noqa: E731
        paths = [p.encode() for t in tables for p in t.path]
        at, mult, primes, offs = whole([[a for _fd, a, _w, _dt in t.part] for t in tables], np.int64), whole(engram.mult, np.int64), whole(engram.primes, np.int64), whole(engram.offs, np.int64)
        code, scale = (np.ascontiguousarray(lut, dtype=np.float32) for lut in tables[0].lut)
        self.shape = (len(tables), (engram.n - 1) * engram.heads, engram.dim)
        self.h = self.lib.ds41_er_open((ctypes.c_char_p * len(paths))(*paths), at.ctypes.data, len(tables), engram.n, engram.heads, engram.dim, mult.ctypes.data, primes.ctypes.data, offs.ctypes.data,
                                       engram.pad, DEAD, code.ctypes.data, scale.ctypes.data, int(keep), int(paged), ctypes.byref(err))
        if not self.h:
            raise OSError(err.value, os.strerror(err.value))
        #: why the reads do not go out together; "" = they do
        self.apart = "" if err.value == 0 else errno.errorcode.get(err.value, str(err.value))

    def text(self, before: Optional[torch.Tensor], tokens: Any) -> Any:
        """The mapped tokens as :meth:`deepseek_v41.Engram.hashes` lays them: the n - 1 in front, then ``tokens``."""
        import numpy as np

        e = self.engram
        return np.concatenate([np.full(e.n - 1, e.pad, np.int64) if before is None else before.numpy(), e.mapped(np.asarray(tokens, dtype=np.int64))])

    def _call(self, parts: Sequence[Tuple[Any, int]], out: Any) -> Tuple[Any, ...]:
        """``parts``: of every text (as :meth:`text` lays it, the place in ``out`` its first token's rows go to)."""
        import numpy as np

        front = self.engram.n - 1
        if any(len(seq) <= front for seq, _at in parts) or out is not None and (out.dtype != np.float32 or not out.flags.c_contiguous or out.shape[1:] != self.shape or any(at < 0 or at + len(seq) - front > len(out) for seq, at in parts)):
            raise ValueError(f"Engram rows of {[(len(seq) - front, at) for seq, at in parts]} (tokens, place) into {None if out is None else (out.dtype, out.shape)}")
        seq = np.ascontiguousarray(np.concatenate([seq for seq, _at in parts]), dtype=np.int64)
        many, at = (np.array(v, dtype=np.int32) for v in ([len(seq) - front for seq, _at in parts], [at for _seq, at in parts]))
        return seq, many, at

    def start(self, parts: Sequence[Tuple[Any, int]], out: Any, word: int = 0, number: int = 0) -> Asked:
        """The rows of ``parts`` go into ``out`` fp32 [places, blocks, rows a token, values] while the caller goes on. Behind the last one the int64 at the address ``word`` (0 = none) gets ``number``. ``out`` None: they are likely to
        be asked for soon, and stand in RAM by then (nobody has to wait for that)."""
        seq, many, at = self._call(parts, out)
        return Asked(self, self.lib.ds41_er_start(self.h, seq.ctypes.data, many.ctypes.data, at.ctypes.data, len(parts), None if out is None else out.ctypes.data, word or None, number), out)

    def read(self, before: Optional[torch.Tensor], tokens: torch.Tensor) -> List[torch.Tensor]:
        """The rows of ``tokens`` behind the mapped tokens ``before``, a tensor a block: fp32 [tokens, rows a token, values]."""
        import numpy as np

        out = np.empty((len(tokens), *self.shape), np.float32)
        seq, many, at = self._call([(self.text(before, tokens), 0)], out)
        _well(self.lib.ds41_er_rows(self.h, seq.ctypes.data, many.ctypes.data, at.ctypes.data, 1, out.ctypes.data))
        got = torch.from_numpy(out)
        return [got[:, i] for i in range(self.shape[0])]

    def hashes(self, before: Optional[torch.Tensor], tokens: torch.Tensor) -> torch.Tensor:
        """int64 [tokens, blocks, rows a token]."""
        import numpy as np

        seq, out = self.text(before, tokens), np.empty((len(tokens), *self.shape[:2]), np.int64)
        self.lib.ds41_er_hashes(self.h, seq.ctypes.data, len(tokens), out.ctypes.data)
        return torch.from_numpy(out)

    def stats(self) -> List[int]:
        """Calls, rows, of them from RAM, reads, ns in all, until the reads were out, waiting for them, calls through the page cache; calls for rows that were only likely to be wanted, rows read for those."""
        out = (ctypes.c_uint64 * 10)()
        self.lib.ds41_er_stats(self.h, out)
        return list(out)

    def said(self) -> str:
        """Of the lookups since the last time somebody asked."""
        now = self.stats()
        calls, rows, kept, reads, ns, _out, waited, paged, likely, early = (a - b for a, b in zip(now, self.last))
        self.last = now
        return "" if not calls else (f"Engram rows: {calls} lookups of {rows / calls / self.shape[0] / self.shape[1]:.1f} tokens, {100 * kept / max(1, rows):.0f} % of the rows from RAM, {reads / calls:.0f} reads each, "
                                     f"{ns / calls / 1e6:.2f} ms ({waited / calls / 1e6:.2f} of it for the drive)" + (f", {paged} through the page cache" if paged else "")
                                     + (f"; {early} rows of the text's own proposals were read beside the drafter ({likely} times)" if likely else ""))

    def close(self) -> None:
        h, self.h = self.h, None
        if h:
            self.lib.ds41_er_close(h)

    __del__ = close


def plain(engram: Any, before: Optional[torch.Tensor], tokens: torch.Tensor) -> List[torch.Tensor]:
    """The same row by row."""
    h = engram.hashes(tokens, types.SimpleNamespace(ngram=before))
    engram.ask(h)
    return [engram.table[l].read(h[:, i]) for i, l in enumerate(engram.cfg.engram_layers)]


def of(engram: Any) -> Optional[Rows]:
    """The reader of a round's rows, once it has read some the other way reads as well; None = that other way (said)."""
    if not on():
        logger.info("%s off (%s=0): a round's rows are read one by one", MARK, ENV)
        return None
    rows = None
    try:
        rows, t0 = Rows(engram), time.perf_counter()
        tokens = torch.arange(1, CHECK + 1)
        want = plain(engram, None, tokens)
        t1 = time.perf_counter()
        for _again in range(2):                             # (from the drive, then from RAM)
            if any(not torch.equal(a.nan_to_num(), b.nan_to_num()) for a, b in zip(want, rows.read(None, tokens))):
                raise ValueError("the rows are not those of the way before")
        logger.info("%s a round's rows in one call: %d tokens right, %.2f ms with the reads (row by row %.1f), %s; the last %d rows stay in RAM", MARK, CHECK, rows.stats()[4] / 1e6, (t1 - t0) * 1e3,
                    "all reads at once" if not rows.apart else f"through the page cache ({rows.apart})", KEEP)
        return rows
    except Exception as exc:  # noqa: BLE001 -- named; the way before is slower, not wrong
        logger.warning("%s NOT IN USE (%s: %s): a round's rows are read one by one", MARK, type(exc).__name__, str(exc)[:300])
        if rows is not None:
            rows.close()
        return None
