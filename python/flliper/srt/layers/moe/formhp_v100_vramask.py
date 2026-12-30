# SPDX-License-Identifier: Apache-2.0
"""formhp-v100vramask-1110 (M1 VRAM-ASK):
the V100 seat MEASURES ITS CARD'S FREE MEMORY WHEN THE HOST ASKS, with the NVML of its own namespace.

Why a socket: the host process cannot load the 580 NVML (it opens /dev/nvidiactl and /dev/nvidiaN -- the 595 nodes there; the V100 exist only inside the private mount
namespace of nvv_c.sh, and ``setns`` of a multi-threaded process is impossible). The NF container runs with NetworkMode=bridge (its own net namespace), the V100 peers sit in
the HOST net namespace, so an ABSTRACT unix socket (bound to the net namespace) does NOT connect them (live check of the planner 10.11.). The channel is a PATHNAME unix
socket (AF_UNIX DGRAM) in ``FLLIPER_FORMHP_SHM_DIR`` -- the directory both sides already see as a bind mount (handshake / reply / board / shm windows live there): the name is
``vask-<sha1(boot_id)[:12]>-r<rank>.sock`` (per boot and rank, short enough for sun_path), mode 0666 so the container's process may send. The host's reply sockets (DGRAM needs a
sender address) are ``vc-<pid>-<tid>-<time_ns>.sock`` in the same directory, one per asking thread, removed when the thread's socket closes.

Protocol (one datagram each way):

* request  ``{"op": "ask", "seq": int, "reply": "vc-<pid>-<tid>-<ns>.sock"}`` -- ``reply`` = the BASENAME of the asker's reply socket: the peer sends the answer to that name in ITS OWN view of the
  shm directory (``dirname(self.path)``), never to the address ``recvfrom`` reports (that is the asker's path in the asker's mount namespace -- the container's mount point may not be
  the peer's). A request without ``reply`` (an older host) is answered to the ``recvfrom`` address.
* reply    ``{"seq", "t_ns", "nvml_free_mib", "nvml_total_mib", "stage_mib", "pool_live_mib", "pool_total_mib", "driver"}``; ``t_ns`` = ``time.time_ns()`` taken AFTER the NVML
  call returned -- the host rejects an answer whose ``t_ns`` is not after its own send time (a cached answer cannot pass), and a ``seq`` that is not the asked one (a late
  answer of an earlier ask). ``driver`` = ``nvmlSystemGetDriverVersion`` of the library this peer loaded (580.x expected; read once at start, on the ON line).

The serving thread blocks in ``recvfrom``: no tick, no poll, never in the round path, no CUDA call (NVML is not CUDA, so it may run inside a graph capture).
``stage_mib`` = what the PF2b stage holds on this card (``set_stage_mib``). ``pool_live_mib`` / ``pool_total_mib`` = the stage pool of the lazy-window strand
(formhp_peer_rows ``stage_pool()``); that pool does not exist in this tree yet, so ``extra_fn`` gives 0 for both until it does (named in the peer's ON line).

Stale socket file at start: only the EXACT path of this boot and rank is ever touched, and only when it is a socket nobody listens on (a connect probe is refused); a live
listener or a non-socket is refused by name. Nothing is ever removed by pattern.

Stdlib only (the V100 peer and the host's ``formhp_peer_vramask`` import this very module; einecode S2: one tree; the AST test in test_formhp_v100_vramask_1110.py keeps it free
of heavy imports).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import socket
import stat
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

ENV = "FLLIPER_FORMHP_V100_VRAMASK"
MARK = "FORMHP-V100-VRAMASK"
#: sun_path holds 108 bytes (the leading NUL included)
SUN_PATH_MAX = 107
#: a datagram of an ask / reply never needs more
MAX_DGRAM = 2048


def on() -> bool:
    """``FLLIPER_FORMHP_V100_VRAMASK`` (default ON; 0 = the peer opens no socket, the join reply carries no ask_sock, the host keeps the board word)."""
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no")


def sock_path(shm_dir: str, boot_id: str, rank: int) -> str:
    """``<shm_dir>/vask-<sha1(boot_id)[:12]>-r<rank>.sock`` (the boot id is ``<pid>-<time_ns>``: hashed, so the name is short and still per boot and rank)."""
    path = os.path.join(str(shm_dir), f"vask-{hashlib.sha1(str(boot_id).encode()).hexdigest()[:12]}-r{int(rank)}.sock")
    check_len(path)
    return path


def check_len(path: str) -> None:
    if len(path.encode()) > SUN_PATH_MAX:
        raise ValueError(f"socket path {path!r} is {len(path.encode())} bytes, sun_path holds {SUN_PATH_MAX} (use a shorter FLLIPER_FORMHP_SHM_DIR)")


def wire_path(path: str, shm_dir: str) -> str:
    """What the join reply carries as ``vram.ask_sock``: the path relative to ``shm_dir`` (the host maps it into ITS view of the directory), absolute when outside it."""
    d = os.path.abspath(str(shm_dir)).rstrip("/") + "/"
    return path[len(d):] if os.path.abspath(path).startswith(d) else path


def claim_path(path: str) -> bool:
    """Make ``path`` free for OUR bind: absent -> True; a socket file nobody listens on (connect refused) -> unlinked (that exact path only), True. A live listener or anything
    that is not a socket raises (named). Never touches another path, never matches a pattern."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return True
    if not stat.S_ISSOCK(st.st_mode):
        raise OSError(f"{path} exists and is not a socket -- not removed")
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        probe.connect(path)
    except (ConnectionRefusedError, FileNotFoundError):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        return True
    finally:
        probe.close()
    raise OSError(f"{path} has a live listener (another process of this boot and rank) -- not removed")


#: the names this module's sockets can have (exact match; the sweep and the reply target never accept anything else)
VASK_RE = r"^vask-[0-9a-f]{12}-r%d\.sock$"
REPLY_RE = re.compile(r"^vc-\d+-\d+-\d+\.sock$")


def sweep_dead_sockets(directory: str, name_re: "re.Pattern[str]", log: Optional[Callable[[str], None]] = None) -> list:
    """Start-up clean-up of left-over socket files, an EXACT list and never a glob-rm: every entry of ``directory`` (``os.scandir``) whose name matches ``name_re`` exactly, that is a
    SOCKET (lstat, no symlink), and that a connect probe is REFUSED on (nobody listens) is unlinked -- that exact path -- and logged. A live listener, a regular file, a directory, a
    name that does not match: untouched. No PID is consulted (the container's PID namespace is private and its PIDs come back). -> the removed paths."""
    removed = []
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return removed
    for e in entries:
        if not name_re.match(e.name):
            continue
        try:
            if not stat.S_ISSOCK(e.stat(follow_symlinks=False).st_mode):
                continue
        except OSError:
            continue
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            probe.connect(e.path)
        except ConnectionRefusedError:
            try:
                os.unlink(e.path)
                removed.append(e.path)
                if log is not None:
                    log(f"{MARK} removed a dead socket of an earlier run: {e.path} (connect refused)")
            except OSError:
                pass
        except OSError:
            pass
        finally:
            probe.close()
    return removed


class NvmlMem:
    """Free / total bytes of ONE card by PCI bus id through the 580 ``libnvidia-ml.so.1`` (ctypes; LD_LIBRARY_PATH=libv of nvv_c.sh). Three NVML calls -- the
    pip package is not needed (and ``python -I`` in the V100 venv must not depend on its install state)."""

    class _Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    def __init__(self, bdf: str, lib: Any = None):
        self.bdf = str(bdf)
        self.lib = lib if lib is not None else ctypes.CDLL("libnvidia-ml.so.1")
        self._rc(self.lib.nvmlInit_v2(), "nvmlInit_v2")
        self.driver = self._driver_version()
        self.handle = ctypes.c_void_p()
        self._rc(self.lib.nvmlDeviceGetHandleByPciBusId_v2(self.bdf.encode(), ctypes.byref(self.handle)), f"nvmlDeviceGetHandleByPciBusId_v2({self.bdf})")

    def _driver_version(self) -> str:
        """``nvmlSystemGetDriverVersion`` of the library in use (580.x expected: the V100's driver); 'unknown' when the call fails -- named on the ON line, not fatal."""
        try:
            buf = ctypes.create_string_buffer(96)
            if int(self.lib.nvmlSystemGetDriverVersion(buf, 96)) != 0:
                return "unknown"
            return buf.value.decode(errors="replace") or "unknown"
        except Exception:  # noqa: BLE001
            return "unknown"

    @staticmethod
    def _rc(rc: int, what: str) -> None:
        if int(rc) != 0:
            raise OSError(f"{what} returned NVML error {int(rc)}")

    def memory(self) -> Tuple[int, int]:
        m = self._Mem()
        self._rc(self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(m)), "nvmlDeviceGetMemoryInfo")
        return int(m.free), int(m.total)


class VramAsker:
    """The peer's serving side: binds ``name``, one thread blocks in ``recvfrom`` and answers every ask with a measurement taken NOW (``mem_fn() -> (free_bytes,
    total_bytes)``, called once per ask, its result never kept). ``extra_fn() -> dict`` supplies stage_mib / pool_live_mib / pool_total_mib."""

    def __init__(self, path: str, mem_fn: Callable[[], Tuple[int, int]], extra_fn: Optional[Callable[[], Dict[str, float]]] = None,
                 log: Optional[Callable[[str], None]] = None, rank: int = 0, driver: str = "unknown"):
        self.path, self.mem_fn, self.extra_fn, self.log, self.rank, self.driver = str(path), mem_fn, extra_fn, log, int(rank), str(driver)
        check_len(self.path)
        claim_path(self.path)                      # exactly this path, only a dead socket of ours
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            self.sock.bind(self.path)
            os.chmod(self.path, 0o666)             # the container's process (another uid / mount namespace) must be allowed to send
        except OSError:
            self.sock.close()
            raise
        self._bound = True
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None
        self.asks = self.answered = self.bad = self.nvml_fails = self.send_fails = self.no_reply = 0
        self.nvml_us_max = 0.0

    def start(self) -> "VramAsker":
        self._th = threading.Thread(target=self._loop, name=f"v100peer-vramask-{self.rank}", daemon=True)
        self._th.start()
        return self

    def on_line(self) -> str:
        return (f"{MARK} ON rank {self.rank}: shm_dir={os.path.dirname(self.path)}; the host's ask on the PATH socket {self.path} (mode 0666, AF_UNIX DGRAM in the shared shm dir; abstract sockets do not cross the "
                f"container's net namespace) is answered with a FRESH NVML measurement of this card (NVML driver={self.driver}; free / total MiB, t_ns after the NVML call, stage MiB; stage pool live / total = 0 until the lazy-window stage pool exists); one thread blocks in recv "
                f"(no tick, no poll, never the round path); the host's deadline is 20 ms, then it falls back to board word 7 with the heartbeat age check ({ENV}=0 = no socket)")

    def _say(self, msg: str) -> None:
        if self.log is not None:
            try:
                self.log(msg)
            except Exception:  # noqa: BLE001 -- an instrument
                pass

    def _loop(self) -> None:
        """The serving thread. Review A2 (12.11.): when it ENDS for any reason other than ``close`` (an exception out of the loop), the socket file is unlinked and the socket
        closed at once -- the host's ask, asleep on that file's inotify watch, wakes (the seat's ask end is dead although its heartbeat lives) instead of waiting for an answer that
        cannot come. A rebind of the socket path unlinks the old file the same way."""
        try:
            self._loop_body()
        finally:
            if not self._stop.is_set():
                self._say(f"{MARK} rank {self.rank}: the serving thread ended unexpectedly: the socket is closed and its file removed (the host's asks end)")
                try:
                    self.sock.close()
                except OSError:
                    pass
                if self._bound:
                    self._bound = False
                    try:
                        os.unlink(self.path)
                    except FileNotFoundError:
                        pass

    def _loop_body(self) -> None:
        while not self._stop.is_set():
            try:
                data, addr = self.sock.recvfrom(MAX_DGRAM)       # blocks: the thread sleeps until the host asks
            except OSError:
                if self._stop.is_set():
                    break
                self.bad += 1
                continue
            if self._stop.is_set():
                break
            try:
                req = json.loads(data.decode())
                if req.get("op") != "ask":
                    raise ValueError("not an ask")
                seq = int(req["seq"])
                rname = req.get("reply")
                if rname is not None and not REPLY_RE.match(str(rname)):
                    raise ValueError("reply is not a reply-socket name")
            except Exception:  # noqa: BLE001 -- a foreign datagram is counted and ignored
                self.bad += 1
                continue
            if rname is not None:
                addr = os.path.join(os.path.dirname(self.path), str(rname))   # the asker's socket in THIS peer's view of the shm dir
            else:   # an older host (no reply name): answered to the recvfrom address, which only works while both sides see the directory under the same path -- named once, counted (EFFECT line)
                self.no_reply += 1
                if self.no_reply == 1:
                    self._say(f"{MARK} WARN rank {self.rank}: an ask WITHOUT a reply name (an older host): answered to the address it came from, which works only while the host and this "
                              f"peer see the shm dir under the same path; counted as no_reply")
            self.asks += 1
            t0 = time.perf_counter()
            try:
                free_b, total_b = self.mem_fn()                  # MEASURED NOW (per ask; nothing is kept between asks)
            except Exception as exc:  # noqa: BLE001 -- named in the reply: the host falls back to the word
                self.nvml_fails += 1
                if self.nvml_fails in (1, 64):
                    self._say(f"{MARK} WARN rank {self.rank}: NVML measurement failed ({type(exc).__name__}: {exc}); the host gets an error reply and falls back to the board word")
                self._reply(addr, {"seq": seq, "t_ns": time.time_ns(), "err": f"{type(exc).__name__}: {exc}"})
                continue
            t_ns = time.time_ns()
            self.nvml_us_max = max(self.nvml_us_max, (time.perf_counter() - t0) * 1e6)
            rep: Dict[str, Any] = {"seq": seq, "t_ns": t_ns, "nvml_free_mib": free_b / 1048576.0, "nvml_total_mib": total_b / 1048576.0,
                                   "stage_mib": 0.0, "pool_live_mib": 0.0, "pool_total_mib": 0.0, "driver": self.driver}
            if self.extra_fn is not None:
                try:
                    rep.update(self.extra_fn())
                except Exception:  # noqa: BLE001 -- the extras are information; the free figure stands
                    pass
            if self._reply(addr, rep):
                self.answered += 1
                if self.answered == 1:
                    self._say(f"{MARK} rank {self.rank}: first ask answered (free {rep['nvml_free_mib']:.0f} / {rep['nvml_total_mib']:.0f} MiB, NVML {self.nvml_us_max:.0f} us)")

    def _reply(self, addr: Any, rep: Dict[str, Any]) -> bool:
        if not addr:
            self.bad += 1          # an unbound sender cannot be answered
            return False
        try:
            self.sock.sendto(json.dumps(rep).encode(), addr)
            return True
        except OSError:            # the host's socket is gone (it gave up after its deadline and closed, or exited)
            self.send_fails += 1
            return False

    def stats(self) -> Dict[str, Any]:
        return {"asks": self.asks, "answered": self.answered, "bad": self.bad, "nvml_fails": self.nvml_fails, "send_fails": self.send_fails,
                "nvml_us_max": round(self.nvml_us_max, 1), "no_reply": self.no_reply}

    def effect_line(self) -> str:
        s = self.stats()
        return (f"{MARK} EFFECT rank {self.rank}: asks={s['asks']} answered={s['answered']} nvml_fails={s['nvml_fails']} send_fails={s['send_fails']} bad={s['bad']} no_reply={s['no_reply']} "
                f"nvml_us_max={s['nvml_us_max']}")

    def close(self) -> None:
        """Wake the blocked thread (a datagram to itself), join it, close the socket."""
        self._stop.set()
        try:
            w = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            try:
                w.setblocking(False)                            # v100-1224: a full queue (the seat answered nothing for a while) must not hold the end of the process: what lies in it wakes the thread as well
                w.sendto(b"{}", self.path)
            finally:
                w.close()
        except OSError:
            pass
        if self._th is not None:
            self._th.join(1.0)
        try:
            self.sock.close()
        except OSError:
            pass
        if self._bound:                             # our own socket file, the exact path
            self._bound = False
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass
