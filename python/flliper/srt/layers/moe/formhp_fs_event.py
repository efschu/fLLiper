"""formhp-v100-t2events-1107: a file event instead of a poll, and the latency instrument of a transition that left its clock behind.

The rule 07.11.: no state change waits for a tick, a poll interval or a sleep when
the event that causes it is already there. Two processes that talk through files in the shm directory (the V100 peer's handshake / reply JSON,
written by tmp + ``os.replace``) used to find each other's file by polling (peer 0.2 s, host 0.05 s). Linux has the event: inotify.

STDLIB ONLY: the V100 peer and the host import this very module (one implementation, no second mechanism). The transitions' latency instrument is
``flliper.srt.formhp_v100_events_effect`` (the FEATURE-EFFECT of the tree; einecode S2: the EventStat twin that lived here is gone).

Prior art searched: inotify_simple (MIT, ~100 lines over ctypes) and watchdog (Apache-2.0) exist on PyPI; neither is
installed in the peer's interpreter (nvv container), and the peer cannot rely on pip. The libc surface needed is three calls
(inotify_init1 / inotify_add_watch / read), so this module is the ctypes form of exactly that, no wrapper layer.

Usage (arm BEFORE the first check, so an event between the check and the wait is not lost -- the queue keeps it)::

    w = DirWatch(shm_dir)
    while not condition():
        w.wait(DEADLINE_S)          # True = an event woke it; False = the deadline (the emergency brake, named by the caller)

The DEADLINE is the safety net (a peer that died writes no event, a filesystem without inotify): it is never the normal way, and the caller
counts and names every time it was the deadline that found the condition (``formhp_v100_events_effect.deadline``).
"""

from __future__ import annotations

import ctypes
import os
import select
import threading
import time
from typing import Dict, List, Optional

IN_MODIFY = 0x00000002
IN_ATTRIB = 0x00000004                  # a watched file's link count changed (an unlink while it is still open)
IN_CLOSE_WRITE = 0x00000008
IN_MOVE_SELF = 0x00000800
IN_DELETE_SELF = 0x00000400
IN_MOVED_TO = 0x00000080
IN_CREATE = 0x00000100
IN_DELETE = 0x00000200
IN_NONBLOCK = 0o4000
IN_CLOEXEC = 0o2000000
#: a file written by tmp + os.replace shows up as MOVED_TO; a direct write as CREATE / MODIFY / CLOSE_WRITE; a removed one as DELETE
DEFAULT_MASK = IN_MODIFY | IN_CLOSE_WRITE | IN_MOVED_TO | IN_CREATE | IN_DELETE

_LIBC: Optional[ctypes.CDLL] = None
_LIBC_TRIED = False


def _libc() -> Optional[ctypes.CDLL]:
    """The libc symbols directly (review L4): ``CDLL(None)`` is the process' own namespace (glibc is always mapped), ``libc.so.6`` the fallback.
    No ``ctypes.util.find_library`` -- it forks ldconfig / gcc, which a big host server process should not do."""
    global _LIBC, _LIBC_TRIED
    if not _LIBC_TRIED:
        _LIBC_TRIED = True
        for name in (None, "libc.so.6"):
            try:
                lib = ctypes.CDLL(name, use_errno=True)
                lib.inotify_init1.argtypes = [ctypes.c_int]
                lib.inotify_init1.restype = ctypes.c_int
                lib.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
                lib.inotify_add_watch.restype = ctypes.c_int
                _LIBC = lib
                break
            except (OSError, AttributeError):
                _LIBC = None
    return _LIBC


class DirWatch:
    """inotify on one directory. ``usable`` is False (and ``why`` says why) when the kernel / filesystem / libc cannot give the event; the caller
    then keeps its old interval and names the fallback once -- nothing here pretends to be an event.

    A directory that does not exist YET (the peer started before the host made the shm dir) is watched through its PARENT (create / move-in) and
    re-armed on the directory itself the moment it appears (``pending``); that wake returns True so the caller looks again. Waiting uses
    ``select.poll`` (review A2: ``select.select`` raises ValueError on a descriptor >= 1024, which a host server process easily has)."""

    def __init__(self, path: str, mask: int = DEFAULT_MASK):
        self.path = str(path)
        self.mask = int(mask)
        self.fd = -1
        self.usable = False
        self.pending = False
        self.why = ""
        self.events = 0
        self._poll: Optional["select.poll"] = None
        lib = _libc()
        if lib is None:
            self.why = "no libc inotify"
            return
        fd = lib.inotify_init1(IN_NONBLOCK | IN_CLOEXEC)
        if fd < 0:
            self.why = f"inotify_init1 errno {ctypes.get_errno()}"
            return
        self.fd = fd
        if lib.inotify_add_watch(fd, os.fsencode(self.path), self.mask) >= 0:
            self.usable = True
        else:
            err = ctypes.get_errno()
            parent = os.path.dirname(os.path.abspath(self.path))
            if err == 2 and os.path.isdir(parent) and lib.inotify_add_watch(fd, os.fsencode(parent), IN_CREATE | IN_MOVED_TO) >= 0:
                self.usable, self.pending = True, True
                self.why = f"{self.path} does not exist yet: armed on {parent} until it appears"
            else:
                self.why = f"inotify_add_watch({self.path}) errno {err}"
                os.close(fd)
                self.fd = -1
                return
        self._poll = select.poll()
        self._poll.register(self.fd, select.POLLIN)

    def drain(self) -> int:
        """Read away the queued events; the number of bytes read (0 = none)."""
        if self.fd < 0:
            return 0
        n = 0
        while True:
            try:
                b = os.read(self.fd, 65536)
            except (BlockingIOError, OSError):
                return n
            if not b:
                return n
            n += len(b)

    def _arm_dir(self) -> None:
        """The watched directory appeared: watch it itself (the parent watch stays, harmless)."""
        lib = _libc()
        if lib is not None and os.path.isdir(self.path) and lib.inotify_add_watch(self.fd, os.fsencode(self.path), self.mask) >= 0:
            self.pending = False
            self.why = ""

    def wait(self, timeout_s: float) -> bool:
        """Block until an event is queued (True) or ``timeout_s`` passed (False). An event queued before the call returns at once."""
        if self.fd < 0 or self._poll is None:
            time.sleep(max(0.0, min(float(timeout_s), 0.05)))  # unusable watch: the caller already named the fallback; never a busy loop
            return False
        if not self._poll.poll(max(0.0, float(timeout_s)) * 1000.0):
            if self.pending:
                self._arm_dir()   # the directory may have appeared without an event of the parent we asked for (it did before the watch)
                return not self.pending
            return False
        if self.drain():
            self.events += 1
        if self.pending:
            self._arm_dir()
        return True

    def close(self) -> None:
        fd, self.fd = self.fd, -1
        self.usable = False
        self._poll = None
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> "DirWatch":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
