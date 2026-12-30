# SPDX-License-Identifier: Apache-2.0
"""formhp-statusseite-1109 (FORMHP-STATUSPAGE): the live status page of the Form B round engine -- the Python half, which ONLY creates the
page and hands it to the engine at setup. The server TUI is live, prefill and decode alternate in < 5 s at high batch, and it.

What it does. Once per process, when the first round engine (``speculative/formhp_round_loop.Engine``) comes up: a page of
``formhp_statuspage_reader.TOTAL`` bytes is written completely under a temporary name in the board dir (``FLLIPER_FORMHP_SHM_DIR``, default
``/dev/shm`` -- the container's shm, like the detach board, formhp_detach.board_dir), renamed to ``formhp-status-r<rank>-<pid>.page`` (a
reader never sees a half header), mapped MAP_SHARED and attached to the engine (``formhp_rl_status_attach``). From then on the ENGINE THREAD
writes it (formhp_statuspage.h: one record per round, the engine block per command / run): no Python call, no syscall, no lock per round.
Python is never called again for it -- not by the scheduler thread, not per round (tests: the AST test lists every caller). The page stays
mapped for the life of the process (the engine may write until its destroy); at exit its name is removed.

Switch (default ON): ``FLLIPER_FORMHP_STATUSPAGE``. Instruments: ``FORMHP-STATUSPAGE ON path=.. bytes=.. version=..
ring=.. rec=..`` once per process, ``FORMHP-STATUSPAGE OFF by=..`` once per reason, ``FORMHP-STATUSPAGE CLOSED records=..`` when its engine
closes.

tuisignal-1109 S2 (Zeile -> Anfrage): the one Python call after setup is ``put_seats(gen, reqs)``, made at a COMPOSITION EVENT (a RUN start,
a join / leave switch -- formhp_round_run_sched.try_start, formhp_df_switch._compose), never per round and never on a timer: it writes the
seat block (rid / prompt / out0 / limit / cached per row) of generation ``gen`` into one of the two header slots, each with its own seqlock.
The engine's per-round record carries the same ``gen`` (record word 15, upper half), so a reader maps row i of a round to its request.

Reader: ``formhp_statuspage_reader.py`` (standard library only; the TUI's reference). Layout.
Fremdprojekte: see formhp_statuspage.h (Boehm 2012 / rigtorp Seqlock pattern); in-house formhp_detach.DetachBoard (file + mmap in board_dir).
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import mmap
import os
import struct
import threading
import time
from typing import Any, List, Optional, Set

from flliper.srt import formhp_statuspage_reader as R

logger = logging.getLogger(__name__)

MARK = "FORMHP-STATUSPAGE"
ENV = "FLLIPER_FORMHP_STATUSPAGE"

_LOCK = threading.Lock()
_PAGE: Optional["Page"] = None
_OWNER: Optional[int] = None      # the engine handle the page is attached to
_SAID: Set[str] = set()
_SEAT_LOCK = threading.Lock()    # tuisignal-1109 S2: the two call sites (one thread today) never interleave a seat block write
_SEAT = {"next": 0, "writes": 0, "last_gen": None}
#: the whole seat body after the cseq word: gen, t_ns, rows, reserved + 8 x (rid64, prompt, out0, limit, cached, reserved)
_SEAT_BLOCK = struct.Struct("<QQII" + "QIIIIQ" * R.SEAT_ROWS)
assert _SEAT_BLOCK.size == R.SEAT_BYTES - 8
_U32 = 0xFFFFFFFF
_RETIRED: List["Page"] = []       # tests: pages forgotten by reset_for_tests stay mapped (an engine may still hold one)


def enabled() -> bool:
    try:
        from flliper.srt.environ import envs

        reg = getattr(envs, ENV, None)
        if reg is not None:
            v = reg.get()
            if v is not None:
                return bool(v)
    except Exception:  # noqa: BLE001 -- bare unit test
        pass
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no", "")


def _say_once(key: str, msg: str, *args: Any, level: int = logging.INFO) -> None:
    if key in _SAID:
        return
    _SAID.add(key)
    logger.log(level, msg, *args)


def _directory() -> str:
    try:
        from flliper.srt.formhp_detach import board_dir

        return board_dir()
    except Exception:  # noqa: BLE001 -- bare unit test without the env registry
        return (os.environ.get("FLLIPER_FORMHP_SHM_DIR") or "").strip() or "/dev/shm"


def _rank() -> int:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:  # noqa: BLE001
        pass
    return -1


def _mlock(addr: int, size: int) -> str:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(size)) == 0:
            return "ok"
        return f"errno={ctypes.get_errno()}"
    except Exception as exc:  # noqa: BLE001 -- best effort
        return f"unavailable({type(exc).__name__})"


class Page:
    """The mapped page (never unmapped: the engine thread may write until its destroy)."""

    def __init__(self, directory: str, rank: int):
        os.makedirs(directory, exist_ok=True)
        self.rank = int(rank)
        self.pid = os.getpid()
        self.path = os.path.join(directory, f"formhp-status-r{self.rank}-{os.getpid()}.page")
        tmp = os.path.join(directory, f".formhp-status-r{self.rank}-{os.getpid()}.tmp")
        hdr = bytearray(R.HDR)
        struct.pack_into("<IIQIIIiQQ", hdr, 8, R.VERSION, R.HDR, R.TOTAL, R.REC, R.RING, os.getpid() & 0xFFFFFFFF, self.rank,
                         time.monotonic_ns(), time.time_ns())
        struct.pack_into("<Q", hdr, 0, R.MAGIC)
        fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        mm = None
        try:
            os.ftruncate(fd, R.TOTAL)
            # review-statusseite-1109: every block of the page is allocated HERE, on the setup thread -- an ftruncate'd tmpfs file is a hole,
            # and the engine thread's first store into a hole page would allocate it inside a round or, with the container's shm full (the
            # L2 KV / anchor arenas share it; 01.11. SIGBUS on touching shm pages), kill the process with SIGBUS. Full shm -> ENOSPC here ->
            # the page is OFF by name, the engine runs without it.
            os.posix_fallocate(fd, 0, R.TOTAL)
            os.pwrite(fd, bytes(hdr), 0)
            mm = mmap.mmap(fd, R.TOTAL, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            # ... and every page is mapped writable in THIS process (the engine thread shares the mapping): no first-touch fault in a round
            self.touched = 0
            for off in range(0, R.TOTAL, mmap.PAGESIZE):
                mm[off] = mm[off]
                self.touched += 1
        except BaseException:
            if mm is not None:
                mm.close()
            try:
                os.unlink(tmp)   # nothing half-made stays in the board dir
            except OSError:
                pass
            raise
        finally:
            os.close(fd)
        os.replace(tmp, self.path)   # complete before it has its name
        self.mm = mm
        self._anchor = ctypes.c_char.from_buffer(self.mm)   # the exported buffer keeps the mapping (mm.close() refuses)
        self.addr = ctypes.addressof(self._anchor)
        self.size = R.TOTAL
        # review-statusseite-1109: locked in RAM (the host swaps; a swapped-out page would be a major fault in the engine thread's round).
        # Best effort, named in the ON line: 36 KiB is far below the default RLIMIT_MEMLOCK (64 KiB / 8 MiB).
        self.mlock = _mlock(self.addr, self.size)

    def head(self) -> int:
        return int(struct.unpack_from("<Q", self.mm, R.OFF_HEAD)[0])

    def unlink(self) -> None:
        if os.getpid() != self.pid:
            return   # a forked child's exit never takes the parent's page away
        try:
            os.unlink(self.path)
        except OSError:
            pass


def _abi_ok(L: Any) -> Optional[str]:
    buf = (ctypes.c_uint64 * 9)()
    n = L.formhp_rl_status_abi(buf, 9)
    want = (R.VERSION, R.HDR, R.REC, R.RING, R.MAGIC, R.OFF_HEAD, R.OFF_ENGINE, R.OFF_PREFILL, R.TOTAL)
    if n != 9 or tuple(buf) != want:
        return f"abi_drift library={tuple(buf)} reader={want}"
    return None


def attach(engine: Any) -> Optional[str]:
    """Engine setup (``formhp_round_loop.Engine.__init__``): create the page once per process and attach it to ``engine``. Returns the path,
    or None (named OFF line). Never raises -- the page is an instrument, the engine runs without it."""
    global _PAGE, _OWNER
    if not enabled():
        _say_once("off:switch", "%s OFF by=switch (%s=0)", MARK, ENV)
        return None
    try:
        with _LOCK:
            if _OWNER is not None and _OWNER != int(engine.h):
                _say_once("off:owned", "%s OFF by=page_owned: another round engine of this process writes the page (one writer per page)", MARK)
                return None
            why = _abi_ok(engine.lib)
            if why is not None:
                _say_once("off:abi", "%s OFF by=%s", MARK, why, level=logging.WARNING)
                return None
            if _PAGE is None:
                _PAGE = Page(_directory(), _rank())
                atexit.register(_PAGE.unlink)
            rc = int(engine.lib.formhp_rl_status_attach(engine.h, ctypes.c_void_p(_PAGE.addr), _PAGE.size))
            if rc != 0:
                _say_once(f"off:rc{rc}", "%s OFF by=attach_rc=%d path=%s", MARK, rc, _PAGE.path, level=logging.WARNING)
                return None
            _OWNER = int(engine.h)
            _say_once("on", "%s ON path=%s bytes=%d version=%d ring=%d rec=%d rank=%d pid=%d allocated=%d mlock=%s (the engine thread writes "
                      "one record per round, no Python; reader: formhp_statuspage_reader.py, host: /proc/<container pid>/root%s)", MARK,
                      _PAGE.path, _PAGE.size, R.VERSION, R.RING, R.REC, _PAGE.rank, os.getpid(), _PAGE.touched, _PAGE.mlock, _directory())
            return _PAGE.path
    except Exception as exc:  # noqa: BLE001 -- an instrument never takes the engine down
        _say_once("off:create", "%s OFF by=create_failed: %r", MARK, exc, level=logging.WARNING)
        return None


def release_handle(h: int) -> None:
    """Engine close, right after ``formhp_rl_destroy`` (which wrote CLOSED into the page): the page is free for the next engine of this
    process."""
    global _OWNER
    with _LOCK:
        if _OWNER is not None and _OWNER == int(h):
            _OWNER = None
            if _PAGE is not None:
                logger.info("%s CLOSED records=%d path=%s", MARK, _PAGE.head(), _PAGE.path)


def _seat_fields(req: Any) -> tuple:
    rid = str(getattr(req, "rid", "") or "")
    try:
        rid64 = int(rid[:16], 16) & 0xFFFFFFFFFFFFFFFF
    except ValueError:
        rid64 = 0                       # warm-up / non-hex rid: no hex identity, the reader falls back
    sp_ = getattr(req, "sampling_params", None)
    limit = getattr(sp_, "max_new_tokens", None)
    return (rid64,
            len(getattr(req, "origin_input_ids", ()) or ()) & _U32,
            len(getattr(req, "output_ids", ()) or ()) & _U32,
            (int(limit) if limit else 0) & _U32,
            int(getattr(req, "cached_tokens", 0) or 0) & _U32, 0)


def put_seats(gen: Any, reqs: Any) -> bool:
    """tuisignal-1109 S2: the seat block of composition ``gen`` (row i = ``reqs[i]``) into the page's header, at a COMPOSITION EVENT (RUN start
    / switch compose). Two slots, alternating, each its own seqlock (cseq odd while written): the composition a switch composed AHEAD of the
    engine stays readable while the old generation's rounds run on. True = written. Never raises (an instrument): no page / no attached
    engine / gen 0 -> False; an error is logged once and swallowed. Python stores on the mmap are ordered on x86-64 (TSO), like the reader's."""
    try:
        page, g = _PAGE, int(gen or 0) & 0xFFFFFFFF
        if page is None or _OWNER is None or g == 0:
            return False
        rl = list(reqs or ())
        n = len(rl)
        args = [g, time.monotonic_ns(), n, 0]
        for i in range(R.SEAT_ROWS):
            if i < n:
                args.extend(_seat_fields(rl[i]))
            else:
                args.extend((0, 0, 0, 0, 0, 0))
        with _SEAT_LOCK:
            k = _SEAT["next"] % R.SEAT_SLOTS
            off = R.OFF_SEATS + k * R.SEAT_STRIDE
            old = struct.unpack_from("<Q", page.mm, off)[0]
            odd = old + 1 if old % 2 == 0 else old + 2     # an odd old value = a writer that died mid-block
            struct.pack_into("<Q", page.mm, off, odd)
            _SEAT_BLOCK.pack_into(page.mm, off + 8, *args)   # ONE pack of the whole body onto the mmap
            struct.pack_into("<Q", page.mm, off, odd + 1)
            _SEAT["next"] += 1
            _SEAT["writes"] += 1
            _SEAT["last_gen"] = g
        _say_once("seats:on", "FEATURE-EFFECT name=statuspage-seats state=on gen=%d rows=%d slot=%d (seat block per composition event -> %s; "
                  "no per-round Python)", g, n, k, page.path)
        return True
    except Exception as exc:  # noqa: BLE001 -- an instrument never reaches the scheduler
        _say_once("seats:err", "%s seat block write failed: %r (logged once; the page runs without seats)", MARK, exc, level=logging.WARNING)
        return False


def page_path() -> Optional[str]:
    return None if _PAGE is None else _PAGE.path


def reset_for_tests() -> None:
    """Tests: forget the process page (its mapping stays alive -- an engine may still hold it) and the said lines."""
    global _PAGE, _OWNER
    with _LOCK:
        if _PAGE is not None:
            _PAGE.unlink()
            _RETIRED.append(_PAGE)
        _PAGE = None
        _OWNER = None
        _SAID.clear()
        _SEAT.update(next=0, writes=0, last_gen=None)
