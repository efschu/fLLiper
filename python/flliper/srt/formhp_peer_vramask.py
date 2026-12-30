# SPDX-License-Identifier: Apache-2.0
"""formhp-vramboss-s4d-1109 / formhp-v100vramask-1110: the V100 free memory comes from the DRIVER at the planning event, not from the peers' board word.

The 580 NVML cannot be loaded in the host process: it opens /dev/nvidiactl and /dev/nvidiaN, which are the 595 nodes in the host namespace; the V100 are visible only inside the
private mount namespace of nvv_c.sh (``setns`` of this multi-threaded process is impossible). So each V100 seat MEASURES ON REQUEST (M1 VRAM-ASK):
one peer thread blocks in recv on a PATHNAME unix socket (AF_UNIX DGRAM) in the shared ``FLLIPER_FORMHP_SHM_DIR`` -- NOT an abstract one: the NF container runs on a bridge
network, the peers in the host net namespace, and abstract sockets do not cross net namespaces -- and answers every ask with a fresh ``nvmlDeviceGetMemoryInfo`` (module
``layers/moe/formhp_v100_vramask.py``, import-free). THIS module is the host's narrow interface, ``formhp_vram_haus._v100_refresh`` uses it:

* ``register_ask_socks({bdf: socket path as THIS process sees it})`` + ``connect()``: the one place that binds the real client at boot (``formhp_v100_host.register_v100_households``);
  ``set_client(fn)`` binds any ``fn(bdfs: list[str]) -> {bdf: (free_mib, total_mib)}`` (tests: a dummy).
* THE ASK IS A PENDING EVENT, NEVER A WAIT (review A2b / decision 12.11.: the planning event's gate worker is the ONLY worker -- a seat that lives with a hung serving thread, e.g.
  its NVML stuck after an Xid, must not hold it). ``AskClient.send(bdf)`` puts ONE datagram on the way (non-blocking) and remembers it; ``AskClient.take(bdf)`` reads, non-blocking, the
  answer of the ask of an EARLIER event if it has arrived. A planning event (``ask_reading``) therefore does both, in this order: it TAKES the answer the earlier event asked for, then SENDS its own. It PLANS
  WITHOUT A VALUE for the card whenever no answer is there (``AskPending``: no V100 stage for it, NAMED once and COUNTED as ``pending``); the answer of THIS event's ask is the figure of the NEXT event
  (the household's reading window ``formhp_vram_haus.V100_EVENT_READING_MAX_S`` still decides whether it is current: an answer older than the window gives no figure, never a stale one). Nothing
  sleeps, nothing wakes up on a clock, no helper thread, no deadline, no liveness slice: the degraded 250 ms form is GONE (decision D). An answer counts only when its ``seq`` is the asked one and
  its ``t_ns`` is after the send (a cached answer cannot pass). One reply socket per CARD (owned by the client, not by a thread: consecutive events may run on different threads).
* A SEAT'S DEATH is seen where it happens: the send of the next ask is refused (the seat closed its socket -> ``AskError`` named) or, when the seat's PID namespace is the host's (the join reply's
  ``vram.pid_ns`` = the inode of /proc/self/ns/pid equals ours: ``register_ask_socks``), the pidfd of the seat's process says it exited (``AskLate``). On a DIFFERENT / unreported namespace NO pidfd is
  opened (the pid would name another process or none): named once, the refused send is then the only sign.
* THE ONE WAIT, THE BOOKING (formhp-pf2brun-b5-1113: PF1B3 84c585b1f2 on this pending-event form; E4 22:57 episodes 3 / 4 refused 'V100 reading too old', the passes of PFPAUSE stood between the
  planning and the booking): ``AskClient.ask_now`` (``ask_reading(fresh=True)``, ``formhp_vram_haus.v100_booking_ask`` -> ``formhp_pf2b_book.fresh_v100_at_booking``) sends the booking's OWN ask and awaits THIS ask's
  answer, at most ``BOOKING_DEADLINE_S`` (20 ms; the seat answers in 0.15 ms p90; since 24.12. also a planning event whose figure is older than its window, :func:`member_free_mib`); a miss is ``AskDeadline`` (``BOOKING_BREAKER_S`` 0.5 s: ``BookingSkipped`` at once), named with its reason (``last_error``) at every failure.
  The answer is kept for the next planning event's ``take`` (no AskPending after a booking). The planning event itself never waits.
* ``free_mib(bdf)`` / ``free_total(bdf)``: one client call at the asking event, None when there is no client / the call failed (the caller falls back).

Nothing here polls, nothing here caches an answer past its event, nothing here runs in the round path.
"""

from __future__ import annotations

import errno
import itertools
import json
import logging
import os
import re
import select
import socket
import stat
import threading
import time
import weakref
from collections import deque
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-V100-NVML"
ASK_MARK = "FORMHP-V100-VRAMASK"
#: a failed ask is named the first time and then every this many
NAME_EVERY = 64
#: FEATURE-EFFECT feature of the ask path (main metric = the seat's answer delay, ms: send -> the seat's NVML measurement; the age of the figure at its use is its own counter)
EFFECT = "v100-vramask"
EFFECT_TARGET_MS = 5.0
#: formhp-pf2brun-b5-1113 (PF1B3 84c585b1f2 on the pending-event form): the BOOKING's own fresh ask (``AskClient.ask_now``) waits for THIS ask's answer at most this long (s), then ``AskLate``-like
#: ``AskDeadline``; a card that missed a deadline < ``BOOKING_BREAKER_S`` ago is ``BookingSkipped`` at once. Only the booking (executor phase plan) waits, the planning event never does.
BOOKING_DEADLINE_S = 0.020
BOOKING_BREAKER_S = 0.5

_COUNTERS = ("asks", "answered", "late", "stale", "pending", "skipped", "errors", "fallback_word7", "fallback_none")


def _pidfd_open(pid: int) -> int:
    """pidfd_open(2) (Linux >= 5.3): ``os.pidfd_open`` where this Python has it, else the raw syscall (434 on every architecture that has it) -- a Python built against an older libc lacks the
    wrapper (the build machine test interpreter does). Raises OSError (ESRCH: the pid is gone; ENOSYS: old kernel). The ONE place this module touches the C library: a syscall number, no vendor library."""
    fn = getattr(os, "pidfd_open", None)
    if fn is not None:
        return fn(int(pid))
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.syscall(434, ctypes.c_int(int(pid)), ctypes.c_uint(0))
    if fd < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return int(fd)


_NAMED_ONCE: set = set()


def _name_once(key: str, msg: str) -> None:
    if key not in _NAMED_ONCE:
        _NAMED_ONCE.add(key)
        logger.warning("%s", msg)


def _now() -> float:
    """The module's clock (injectable for tests: bind ``formhp_peer_vramask._now``)."""
    return time.monotonic()


#: ``client`` (the ask client, or a test's dummy), ``err`` (why there is none), ``socks`` (bdf -> socket path of the seat), counters
_S: Dict[str, Any] = {"client": None, "err": "", "n": 0, "fail": 0, "us": deque(maxlen=256), "named": 0, "socks": {}, "age_ms": deque(maxlen=512), "ask_ms": deque(maxlen=512),
                      "c": dict.fromkeys(_COUNTERS, 0), "last": {}, "drivers": {}, "pids": {}, "last_err": {}}
_TL = threading.local()
_CL = threading.Lock()


def reset_for_tests() -> None:
    close_client_sockets()
    _NAMED_ONCE.clear()
    _S.update(client=None, err="", n=0, fail=0, named=0, socks={}, last={}, drivers={}, pids={}, last_err={})
    _S["us"].clear()
    _S["age_ms"].clear()
    _S["ask_ms"].clear()
    _S["c"] = dict.fromkeys(_COUNTERS, 0)


def set_client(fn: Optional[Callable[[List[str]], Dict[str, Tuple[float, float]]]]) -> None:
    """Bind the client (``fn(bdfs) -> {bdf: (free_mib, total_mib)}``) or, with None, unbind it."""
    _S.update(client=fn, err="" if fn is not None else _S["err"])


class AskError(Exception):
    """No usable answer of the V100 peer (the caller falls back to board word 7)."""


class AskLate(AskError):
    """The seat is dead (its process exited, seen through its pidfd): no answer will come."""


class AskPending(AskError):
    """No answer of the ask of an earlier event is there (yet): this event plans without a figure for the card; the answer just asked for counts at the next event."""


class AskDeadline(AskError):
    """The booking's own fresh ask (``AskClient.ask_now``) got no answer inside ``BOOKING_DEADLINE_S`` (the seat lives, it is only late): the booking drops the card's stage, named."""


class BookingSkipped(AskError):
    """The card missed the booking's deadline less than ``BOOKING_BREAKER_S`` ago: not asked again at once (the booking's thread never stacks waits on a seat that does not answer)."""


class AskStale(AskError):
    """An answer whose measurement time is not after the ask (cannot be a fresh measurement)."""


def _unlink_exact(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


class _ReplySock:
    """One card's reply socket: a DGRAM socket bound to ``<dir>/vc-<pid>-<tid>-<time_ns>.sock`` (mode 0666: the peer may send to it), owned by the client. Closed and its EXACT file removed
    when the client closes it, when the object goes, or at process exit."""

    def __init__(self, directory: str):
        self.dir = str(directory)
        self.path = os.path.join(self.dir, f"vc-{os.getpid()}-{threading.get_native_id()}-{time.time_ns()}.sock")
        if len(self.path.encode()) > 107:
            raise OSError(f"reply socket path {self.path!r} is longer than sun_path (107 bytes): shorten FLLIPER_FORMHP_SHM_DIR")
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            self.sock.bind(self.path)
            os.chmod(self.path, 0o666)
        except OSError:
            self.sock.close()
            _unlink_exact(self.path)
            raise
        self.sock.setblocking(False)
        self._fin = weakref.finalize(self, _close_sock, self.sock, self.path)

    def close(self) -> None:
        self._fin()


def _close_sock(sock: socket.socket, path: str) -> None:
    try:
        sock.close()
    except OSError:
        pass
    _unlink_exact(path)


def close_client_sockets() -> None:
    """Close the bound client's reply sockets now (their files are removed)."""
    fn = _S.get("client")
    c = getattr(fn, "close", None)
    if callable(c):
        c()


class AskClient:
    """The host's side of M1 VRAM-ASK. ``socks``: bdf -> PATH of the seat's socket as this process sees it; ``pids``: bdf -> the seat's pid, ONLY for a seat in OUR pid namespace (see
    ``register_ask_socks``). One reply socket PER CARD, bound by path in the directory of the seats' sockets. ``send`` / ``take`` are the two halves of an ask that is a pending event;
    neither waits."""

    def __init__(self, socks: Mapping[str, str], reply_dir: Optional[str] = None, pids: Optional[Mapping[str, int]] = None,
                 deadline_s: float = BOOKING_DEADLINE_S, breaker_s: float = BOOKING_BREAKER_S):
        self.socks = {str(b): str(a) for b, a in socks.items()}
        self.deadline_s, self.breaker_s = float(deadline_s), float(breaker_s)     # ``ask_now`` only (the booking); the planning event's send / take never wait
        self._open_until: Dict[str, float] = {}
        self._carry: Dict[str, Dict[str, Any]] = {}        # bdf -> the answer ``ask_now`` took: the NEXT planning event's ``take`` finds it (it would else find no answer: AskPending)
        self.pids = {str(b): int(p) for b, p in dict(pids or {}).items() if p}
        self.reply_dir = reply_dir or (os.path.dirname(next(iter(self.socks.values()))) if self.socks else "")
        self._seq = itertools.count(1)
        self._rs: Dict[str, _ReplySock] = {}
        self._pend: Dict[str, Tuple[int, int]] = {}        # bdf -> (seq, t_send_ns) of the ONE outstanding ask
        self._pidfd: Dict[str, int] = {}                   # bdf -> pidfd of the seat's process (armed at the send)
        self._gone: Dict[str, bool] = {}
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            for r in self._rs.values():
                r.close()
            self._rs.clear()
            self._pend.clear()
            for fd in self._pidfd.values():
                if fd >= 0:
                    os.close(fd)
            self._pidfd.clear()
            self._gone.clear()

    def _sock(self, bdf: str) -> _ReplySock:
        rs = self._rs.get(bdf)
        if rs is None or rs.dir != self.reply_dir:
            if rs is not None:
                rs.close()
            rs = self._rs[bdf] = _ReplySock(self.reply_dir)
        return rs

    def send(self, bdf: str) -> int:
        """Put the next ask of ``bdf`` on the way (ONE datagram, non-blocking) and remember it as the outstanding one -- it supersedes an earlier one that was never answered (a seat that
        restarted answers the new ask; the late answer of the old seq is dropped by ``take``). Raises AskError when it cannot be delivered (no socket / the seat closed it)."""
        bdf = str(bdf)
        addr = self.socks.get(bdf)
        if addr is None:
            raise AskError(f"no ask socket for {bdf} (the join reply of that seat carries no vram.ask_sock)")
        with self._lock:
            rs = self._sock(bdf)
            seq = next(self._seq)
            t_send = time.time_ns()
            try:
                rs.sock.sendto(json.dumps({"op": "ask", "seq": seq, "reply": os.path.basename(rs.path)}).encode(), addr)   # the peer answers to that name in ITS view of the shm dir
            except OSError as exc:      # nobody listens (the seat closed its socket / no socket yet)
                self._pend.pop(bdf, None)
                raise AskError(f"ask of {bdf} not delivered ({type(exc).__name__}: {exc})") from exc
            self._pend[bdf] = (seq, t_send)
            self._arm_pidfd(bdf)
            return seq

    def _arm_pidfd(self, bdf: str) -> None:
        """At the SEND (the seat is alive): a pidfd of the seat's process, kept until the take of this ask. Its readability later IS the seat's exit -- an event that already happened, nothing
        is waited for. Only for a seat with a registered pid (OUR pid namespace); a pid that is gone at the send is the seat's death too. Replaced by every send (a restarted seat has a new pid)."""
        old = self._pidfd.pop(bdf, -1)
        if old >= 0:
            os.close(old)
        self._gone.pop(bdf, None)
        pid = self.pids.get(bdf)
        if not pid:
            return
        try:
            self._pidfd[bdf] = _pidfd_open(int(pid))
        except OSError as exc:
            if exc.errno == errno.ESRCH:      # ours, so no other namespace's pid is meant: the process is gone
                self._gone[bdf] = True        # ENOSYS / EPERM: no verdict

    def _seat_exited(self, bdf: str) -> bool:
        if self._gone.pop(bdf, False):
            return True
        fd = self._pidfd.get(bdf, -1)
        if fd < 0:
            return False
        pl = select.poll()
        pl.register(fd, select.POLLIN)
        return bool(pl.poll(0))

    def take(self, bdf: str) -> Optional[Dict[str, Any]]:
        """The answer of the outstanding ask of ``bdf`` if it has arrived, else None (NEVER waits). A foreign / late / cached datagram is dropped by its ``seq`` / ``t_ns``. Raises AskLate
        when the seat's process has exited (named by the caller), AskStale for an answer measured before its ask, AskError for a seat that could not measure."""
        bdf = str(bdf)
        with self._lock:
            pend = self._pend.get(bdf)
            rs = self._rs.get(bdf)
            if pend is None and bdf in self._carry:      # the answer of the booking's own ask (``ask_now``): the figure of this planning event, its age recomputed now
                rep = self._carry.pop(bdf)
                rep["age_ms"] = (time.time_ns() - int(rep["t_ns"])) / 1e6
                rep["t_recv_ns"] = time.time_ns()
                return rep
            if pend is None or rs is None:
                return None
            seq, t_send = pend
            rep = None
            while True:
                try:
                    data = rs.sock.recv(2048)
                except (BlockingIOError, InterruptedError):
                    break
                try:
                    r = json.loads(data.decode())
                except ValueError:
                    continue
                if isinstance(r, dict) and r.get("seq") == seq:
                    rep = r
                    break                   # an answer of an earlier seq (a superseded ask) is dropped by the compare above
            if rep is None:
                if self._seat_exited(bdf):
                    self._pend.pop(bdf, None)
                    raise AskLate(f"seat of {bdf} died (process exit): no answer will come")
                return None
            self._pend.pop(bdf, None)
        t_now = time.time_ns()
        if rep.get("err"):
            raise AskError(f"peer of {bdf} could not measure: {rep['err']}")
        t_meas = int(rep["t_ns"])
        if t_meas < t_send:
            raise AskStale(f"answer of {bdf} was measured {(t_send - t_meas) / 1e6:.2f} ms BEFORE the ask (not a fresh measurement)")
        rep["delay_ms"] = (t_meas - t_send) / 1e6        # the seat's answer delay: send -> its NVML measurement
        rep["age_ms"] = (t_now - t_meas) / 1e6           # how old the figure is when it is TAKEN (an earlier event's ask: the household's window decides if it is still current)
        rep["t_recv_ns"] = t_now
        return rep

    def ask_now(self, bdf: str) -> Dict[str, Any]:
        """formhp-pf2brun-b5-1113 (PF1B3 84c585b1f2 on the pending-event form): the BOOKING's fresh ask -- ONE datagram sent now and THIS ask's answer awaited, at most ``deadline_s``. The
        planning event's outstanding ask is superseded (its late answer is dropped by ``seq``); the answer taken here is kept for the next planning event's ``take`` (``_carry``), so that
        event does not plan without a figure. Raises BookingSkipped (missed a deadline < ``breaker_s`` ago), AskDeadline (no answer in time), AskLate (the seat died), AskStale / AskError."""
        bdf = str(bdf)
        t0 = time.monotonic()
        if t0 < self._open_until.get(bdf, 0.0):
            raise BookingSkipped(f"{bdf} missed its {self.deadline_s * 1e3:.0f} ms deadline {self.breaker_s - (self._open_until[bdf] - t0):.2f} s ago")
        self.send(bdf)
        end = t0 + self.deadline_s
        while True:
            rep = self.take(bdf)
            if rep is not None:
                with self._lock:      # the next planning event's ``take`` runs on the gate worker, this on the scheduler thread
                    self._carry[bdf] = dict(rep)
                return rep
            rs = self._rs.get(bdf)
            rem = end - time.monotonic()
            if rem <= 0.0 or rs is None:
                self._open_until[bdf] = time.monotonic() + self.breaker_s
                raise AskDeadline(f"no answer of {bdf} within {self.deadline_s * 1e3:.0f} ms")
            select.select([rs.sock], [], [], rem)

    def __call__(self, bdfs: List[str]) -> Dict[str, Tuple[float, float]]:
        """The planning event's call: per card TAKE the answer the earlier event asked for, then SEND this event's ask. AskPending when no earlier answer is there (this event plans
        without a figure for the card); the death / refusal of the seat is raised after the new ask was tried."""
        out: Dict[str, Tuple[float, float]] = {}
        for b in bdfs:
            b = str(b)
            err: Optional[Exception] = None
            rep: Optional[Dict[str, Any]] = None
            try:
                rep = self.take(b)
            except AskError as exc:
                err = exc
            try:
                self.send(b)
            except AskError as exc:
                err = err or exc
            if err is not None:
                raise err
            if rep is None:
                raise AskPending(f"no answer of {b} to the ask of an earlier event yet: this event plans without a figure for it; the answer to the ask just sent counts at the next event")
            _TL.last_reply = rep
            out[b] = (float(rep["nvml_free_mib"]), float(rep["nvml_total_mib"]))
        return out


def _pid_ns_inode() -> int:
    """The inode of this process's PID namespace (/proc/self/ns/pid): the identity the seat's join reply (``vram.pid_ns``) is compared to. 0 = unreadable."""
    try:
        return int(os.stat("/proc/self/ns/pid").st_ino)
    except OSError:
        return 0


def register_ask_socks(socks: Mapping[str, str], drivers: Optional[Mapping[str, str]] = None, pids: Optional[Mapping[str, int]] = None, pid_ns: Optional[Mapping[str, int]] = None) -> int:
    """The seats' ask socket PATHS as this process sees them (bdf -> path; ``formhp_v100_host.register_v100_households`` maps each join reply's ``vram.ask_sock`` -- relative to the
    shm dir -- into this process' view of that directory) and the NVML driver each peer reported. What ``_default_client`` builds the ask client from. -> seats registered.
    ``pids`` (join reply ``vram.pid``) is kept ONLY for a seat whose ``pid_ns`` (join reply ``vram.pid_ns``, the inode of its /proc/self/ns/pid) equals this process's: a pid of ANOTHER
    namespace names another process or none, so no pidfd is ever opened on it -- NAMED once per seat (review A2b)."""
    n = 0
    for bdf, path in dict(socks).items():
        if bdf and path:
            _S["socks"][str(bdf)] = str(path)
            n += 1
    for bdf, drv in dict(drivers or {}).items():
        if bdf and drv:
            _S["drivers"][str(bdf)] = str(drv)
    mine = _pid_ns_inode()
    for bdf, pid in dict(pids or {}).items():            # the seat's pid (join reply vram.pid): the pidfd of its death check -- only inside OUR pid namespace
        if not (bdf and pid):
            continue
        theirs = int(dict(pid_ns or {}).get(bdf) or 0)
        if mine and theirs and theirs == mine:
            _S["pids"][str(bdf)] = int(pid)
        else:
            _S["pids"].pop(str(bdf), None)
            _name_once(f"pidns:{bdf}", f"{MARK} seat of {bdf}: its PID namespace is {'not reported' if not theirs else f'inode {theirs}'}, ours is {mine or 'unreadable'}: NO pidfd is opened on pid {pid} "
                       "(it would name another process or none); the seat's death is seen when the send of an ask is refused")
    return n


def ask_switch_on() -> bool:
    """``FLLIPER_FORMHP_V100_VRAMASK`` (default ON; 0 = no ask client, the board word only)."""
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_V100_VRAMASK.get())
    except Exception:  # noqa: BLE001
        import os

        return str(os.environ.get("FLLIPER_FORMHP_V100_VRAMASK", "1")).strip().lower() not in ("0", "false", "off", "no")


def _default_client() -> Optional[Callable[[List[str]], Dict[str, Tuple[float, float]]]]:
    """The ask client over the seats' path sockets (join replies mapped by the host, ``register_ask_socks``). None when the switch is 0 or no seat reported a socket."""
    if not ask_switch_on():
        _S["err"] = "FLLIPER_FORMHP_V100_VRAMASK=0 on the host"
        return None
    if not _S["socks"]:
        _S["err"] = "no V100 seat reported vram.ask_sock in its join reply (an older peer image, or its NVML did not start: see the peer log)"
        return None
    return AskClient(_S["socks"], pids=_S["pids"])


def connect() -> bool:
    """Boot (once): bind the real client and SAY what happened. -> a client is bound."""
    if _S["client"] is not None:
        return True
    try:
        fn = _default_client()
    except Exception as exc:  # noqa: BLE001 -- named below
        fn, _S["err"] = None, f"{type(exc).__name__}: {exc}"
    if fn is None:
        _S["err"] = _S["err"] or "the V100 ask client is not available in this image"
        logger.warning("%s NOT AVAILABLE (%s): the V100 free figures are the PEERS' board word with the heartbeat age check (the fallback, up to 2 s old), not the driver's -- a "
                       "foreign allocation on a V100 between two publications is NOT seen at planning", MARK, _S["err"])
        return False
    set_client(fn)
    _fe_register()
    sweep_reply_sockets()
    logger.info("%s ON (host): the V100 free memory is ASKED of the seat ONCE per planning event (gate worker; %d seat(s): %s) over PATH sockets in the shared shm dir -- a fresh NVML "
                "measurement of the peer's namespace (driver %s); the ask is a PENDING EVENT, never a wait (no deadline, no liveness slice): the answer of this event's ask is the figure of the NEXT planning event, "
                "an event without an answer plans WITHOUT a figure for the card (no V100 stage for it), named once and counted as pending; booking, price and ledger tick take the reading (with its age), "
                "none asks; FEATURE-EFFECT %s (asks, answered, late, pending, fallback_word7, delay_ms p50/p90, driver); %s=0 = the board word only", ASK_MARK, len(_S["socks"]),
                ",".join(f"{b}={p}" for b, p in sorted(_S["socks"].items())), ",".join(f"{b}={d}" for b, d in sorted(_S["drivers"].items())) or "unknown", EFFECT, "FLLIPER_FORMHP_V100_VRAMASK")
    return True


REPLY_RE = re.compile(r"^vc-\d+-\d+-\d+\.sock$")


def sweep_reply_sockets() -> list:
    """A4: at ``connect`` the dead reply sockets of earlier host processes in the seats' socket directory: ``os.scandir`` with the EXACT name scheme ``vc-<pid>-<tid>-<ns>.sock``, a socket
    (lstat), a connect probe REFUSED -> that exact path is unlinked and logged. No PID is consulted (the container's PID namespace is private, its PIDs come back), no glob. A live
    socket (another process of ours) answers the probe and stays. -> removed paths."""
    removed: list = []
    for d in sorted({os.path.dirname(p) for p in _S["socks"].values()}):
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            if not REPLY_RE.match(e.name):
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
                    logger.info("%s removed a dead reply socket of an earlier run: %s (connect refused)", ASK_MARK, e.path)
                except OSError:
                    pass
            except OSError:
                pass
            finally:
                probe.close()
    return removed


def usable() -> bool:
    return _S["client"] is not None


def _count(key: str, n: int = 1) -> None:
    with _CL:
        _S["c"][key] += n
    try:   # the counters are on the FEATURE-EFFECT line (verdict_fn reads the cumulative ones); a booked count makes the window print
        from flliper.srt import feature_effect as fe

        fe.count(EFFECT, key, float(n))
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def _verdict(f: Any, win_s: float) -> Tuple[str, str, str]:
    from flliper.srt import feature_effect as fe

    c = dict(_S["c"])
    extra = " ".join(f"{k}={c[k]}" for k in ("asks", "answered", "late", "pending", "stale", "errors", "fallback_word7", "fallback_none"))
    lat = sorted(_S["ask_ms"])
    extra += (" ask_ms_p50=%.2f ask_ms_p90=%.2f ask_ms_max=%.2f" % (lat[len(lat) // 2], lat[min(len(lat) - 1, int(len(lat) * 0.9))], lat[-1])) if lat else " ask_ms_p50=0 ask_ms_p90=0 ask_ms_max=0"
    extra += " driver=" + (",".join(f"{b}:{d}" for b, d in sorted(_S["drivers"].items())) or "unknown")
    p90 = fe.pct(f.samples.get("metric", []), 0.9)
    if c["asks"] > 1 and not c["answered"]:
        return "IMPL_GAP", f"no ask was answered ({c['asks']} asks): no V100 has a planning figure", extra
    if c["late"] or c["stale"] or c["errors"]:
        return "IMPL_GAP", f"{c['late']} late / {c['stale']} stale / {c['errors']} failed asks fell back to board word 7", extra
    if p90 <= EFFECT_TARGET_MS:
        return "OK", f"p90 answer delay {fe.fmt(p90)} ms <= {fe.fmt(EFFECT_TARGET_MS)} ms", extra
    return "IMPL_GAP", f"p90 answer delay {fe.fmt(p90)} ms > target {fe.fmt(EFFECT_TARGET_MS)} ms", extra


def _fe_register() -> None:
    try:
        from flliper.srt import feature_effect as fe

        fe.register(EFFECT, "delay_ms", EFFECT_TARGET_MS, None, cost="one datagram per V100 per planning event, answered for the next one", lower_is_better=True,
                    physics_src="unknown(first_device_boot)", verdict_fn=_verdict)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_fallback(word7_used: bool) -> None:
    """``formhp_vram_haus._v100_refresh``: the ask gave no figure and the household went on with board word 7 (``word7_used``: its heartbeat was fresh) or with no free
    figure at all. Only with a client bound (without one, ``connect`` named it)."""
    if _S["client"] is None:
        return
    _count("fallback_word7" if word7_used else "fallback_none")


def _note_latency(bdf: str, ms: float) -> None:
    """The measuring line of EVERY answered ask (decision 12.11.): the seat's answer delay (send -> its NVML measurement, ms) goes into the p50/p90/max counter of the boot; a slow one
    (> EFFECT_TARGET_MS) is also a line of its own, so the seat's lateness (GIL / NVML call under load in the seat process) is seen at the next boot."""
    _S["ask_ms"].append(float(ms))
    if ms > EFFECT_TARGET_MS:
        logger.info("%s ask of %s was answered after %.1f ms", ASK_MARK, bdf, ms)


def ask_reading(bdf: str, alive: Optional[Callable[[], bool]] = None, fresh: bool = False) -> Optional[Dict[str, Any]]:
    """The PLANNING EVENT's reading of the V100 at PCI bus id ``bdf`` (one client call, NEVER a wait): ``{"free", "total"}`` MiB plus ``age_ms`` (how old the measurement is NOW, when it is
    taken), ``t_ns`` (the peer's measurement time, wall clock; 0 for a test dummy) and ``t_recv_ns`` -- the figure of the ask an EARLIER event sent. None = no client / no answer of an
    earlier event (``AskPending``: this event plans without a figure for the card, named once, counted ``pending``) / the call failed (counted, named). Never raises. This event's own ask is
    sent by the same call. Called at the PLANNING EVENT (formhp_vram_haus.v100_event_ask, the gate worker) and, with ``fresh=True``, at the BOOKING (formhp_vram_haus.v100_booking_ask: the
    client's ``ask_now`` -- its own ask, ITS answer awaited within ``BOOKING_DEADLINE_S``; a client without ``ask_now`` (a test's dummy) is called as at the planning event). ``alive`` is accepted and ignored."""
    fn = _S["client"]
    if fn is None or not bdf:
        return None
    t0 = time.perf_counter()
    _TL.last_reply = None
    _count("asks")
    try:
        now_fn = getattr(fn, "ask_now", None) if fresh else None
        if now_fn is not None:
            rep0 = now_fn(str(bdf))
            _TL.last_reply = rep0
            free, total = float(rep0["nvml_free_mib"]), float(rep0["nvml_total_mib"])
        else:
            ans = fn([str(bdf)])
            free, total = ans[str(bdf)]
    except AskPending as exc:   # an event without an answer of the event before: no figure, NOT a failure of the seat
        _count("pending")
        _name_once(f"pending:{bdf}", f"{MARK} {exc} (named once per card; counted as pending on the FEATURE-EFFECT line {EFFECT})")
        return None
    except Exception as exc:  # noqa: BLE001 -- the fallback, counted, named (first, then every NAME_EVERYth)
        _S["fail"] += 1
        _S["last_err"][str(bdf)] = f"{type(exc).__name__}: {exc}"   # formhp-pf2bfresh-1113: the booking's fresh ask names WHY (``last_error``), every time, not every 64th
        _count("late" if isinstance(exc, (AskLate, AskDeadline)) else "skipped" if isinstance(exc, BookingSkipped) else "stale" if isinstance(exc, AskStale) else "errors")
        if isinstance(exc, BookingSkipped):
            return None
        _S["named"] += 1
        if _S["named"] % NAME_EVERY == 1:
            c = _S["c"]
            logger.warning("%s query for %s failed (%s: %s): no figure for this pass [failure #%d; asks=%d answered=%d "
                           "late=%d pending=%d stale=%d errors=%d]", MARK, bdf, type(exc).__name__, exc, _S["named"], c["asks"], c["answered"], c["late"], c["pending"], c["stale"], c["errors"])
        return None
    _S["n"] += 1
    _S["last_err"].pop(str(bdf), None)
    _S["us"].append((time.perf_counter() - t0) * 1e6)
    _count("answered")
    rep = getattr(_TL, "last_reply", None)
    _note_latency(bdf, float((rep or {}).get("delay_ms", (time.perf_counter() - t0) * 1e3)))
    if rep is not None:
        _S["last"][str(bdf)] = {k: rep.get(k) for k in ("t_ns", "stage_mib", "pool_live_mib", "pool_total_mib", "age_ms", "t_recv_ns", "driver")}
        if rep.get("driver"):
            _S["drivers"][str(bdf)] = str(rep["driver"])
        _S["age_ms"].append(float(rep.get("age_ms", 0.0)))
        try:
            from flliper.srt import feature_effect as fe

            _fe_register()
            fe.observe(EFFECT, float(rep.get("delay_ms", 0.0)))   # the main metric: the seat's answer delay
        except Exception:  # noqa: BLE001 -- an instrument
            pass
    return {"free": float(free), "total": float(total), "age_ms": float((rep or {}).get("age_ms", 0.0)), "t_ns": int((rep or {}).get("t_ns", 0)),
            "t_recv_ns": int((rep or {}).get("t_recv_ns", time.time_ns()))}


def last_error(bdf: str) -> str:
    """formhp-pf2bfresh-1113: why the LAST ask of ``bdf`` gave no answer (``"<ExceptionName>: <text>"``), ``""`` when the last ask was answered or none was made, ``"no ask client bound"``
    when there is no client. The booking's fresh ask (``formhp_vram_haus.v100_booking_ask``) names it on its line at every failure."""
    if _S["client"] is None:
        return "no ask client bound (" + (_S["err"] or "connect() did not bind one") + ")"
    return str(_S["last_err"].get(str(bdf), ""))


def free_total(bdf: str) -> Optional[Tuple[float, float]]:
    """(free MiB, total MiB) of the V100 at ``bdf`` from ONE ask (see :func:`ask_reading`). None = no client / the call failed. Never raises."""
    r = ask_reading(bdf)
    return None if r is None else (r["free"], r["total"])


def last_stage_mib(bdf: str) -> Optional[float]:
    """v100lend-host-1110 (contract v2 §5.6): the ``stage_mib`` the seat reported in its LAST answer for ``bdf`` (what its PF2b stage holds, measured at the same instant as the NVML free
    of that answer). None = no answer yet / the reply carries none. The household's ``free_effective = NVML - (room - this)`` pairs the two figures of ONE answer."""
    v = (_S["last"].get(str(bdf)) or {}).get("stage_mib")
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def free_mib(bdf: str) -> Optional[float]:
    r = free_total(bdf)
    return None if r is None else r[0]


def stats() -> Dict[str, Any]:
    us = sorted(_S["us"])
    ages = sorted(_S["age_ms"])
    lat = sorted(_S["ask_ms"])
    return {"ask_ms_p50": lat[len(lat) // 2] if lat else 0.0, "ask_ms_p90": lat[min(len(lat) - 1, int(len(lat) * 0.9))] if lat else 0.0, "ask_ms_max": lat[-1] if lat else 0.0, "reads": _S["n"], "fails": _S["fail"], "bound": int(_S["client"] is not None),
            "read_us_p50": us[len(us) // 2] if us else 0.0, "read_us_p99": us[min(len(us) - 1, int(len(us) * 0.99))] if us else 0.0,
            "age_ms_p50": ages[len(ages) // 2] if ages else 0.0, "age_ms_p90": ages[min(len(ages) - 1, int(len(ages) * 0.9))] if ages else 0.0,
            **{k: v for k, v in _S["c"].items()}}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# z1b27-1115 (V100H, Plan step 8): the V100 WORLD MEMBERS. They never JOIN (no join reply carries ``vram.ask_sock``): each member's stage service answers the host through
# ``<shm>/formhp-pf2b-member-r<rank>.json`` and puts the same ``vram`` section into it (formhp_pf2b_stagesvc._member_vram_start). The host reads it LAZILY at the first ask of the
# card's household (``formhp_peer_vram.nvml_free_mib`` falls back here when the host's own NVML cannot see the card), registers the seat's socket with the SAME client and asks it
# as a V100 seat is asked: a pending event, never a wait. Every way it can fail is NAMED once (the reply's own ``vram.error`` first).
# ---------------------------------------------------------------------------------------------------------------------------------------------
MEMBER_ENV = "FLLIPER_FORMHP_V100_MEMBER_VRAMASK"
MEMBER_RETRY_S = 2.0          # a card without a usable member reply is looked at again after this long (the reply file is written at the member's install, seconds after the boot)
MEMBER_ASK_MIN_S = 0.05       # one ask per card per this long: the household is read many times per planning event, the seat is asked once
MEMBER_SAY_S = 30.0           # the value line per card
#: qwen-1224 (FORMHP-V100-FRESH): after a pause the answer in hand is the last planning event's, minutes old; 1 (default) = the member is asked anew and its answer awaited
FRESH_ENV = "FLLIPER_FORMHP_V100_FRESH_ASK"
_M: Dict[str, Any] = {"seats": {}, "last": {}, "tried": {}, "said_t": {}, "fresh_n": {}}


def member_switch_on() -> bool:
    return str(os.environ.get(MEMBER_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off") and ask_switch_on()


def fresh_on() -> bool:
    """``FLLIPER_FORMHP_V100_FRESH_ASK`` (default 1, also in the runtime switch file; read when a figure is too old): 0 = no figure then, the pass runs one page, as before."""
    return str(os.environ.get(FRESH_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def reset_members() -> None:
    for k in ("seats", "last", "tried", "said_t", "fresh_n"):
        _M[k].clear()


def add_seat(bdf: str, path: str, driver: str = "", pid: int = 0, pid_ns: int = 0) -> bool:
    """Register ONE seat's ask socket after the boot (a member's reply file shows up later than the join would): the same maps ``register_ask_socks`` fills, and the bound client learns it. Binds
    the client when none is bound yet. -> a client is bound and knows the seat."""
    register_ask_socks({str(bdf): str(path)}, {str(bdf): str(driver)} if driver else None, {str(bdf): int(pid)} if pid else None, {str(bdf): int(pid_ns)} if pid_ns else None)
    c = _S["client"]
    if c is None:
        return connect()
    try:
        c.socks[str(bdf)] = str(path)
        if str(bdf) in _S["pids"]:
            c.pids[str(bdf)] = int(_S["pids"][str(bdf)])
        else:
            c.pids.pop(str(bdf), None)
        if not getattr(c, "reply_dir", ""):
            c.reply_dir = os.path.dirname(str(path))
        return True
    except Exception as exc:  # noqa: BLE001 -- a client of another form (a test's dummy): named, the seat is not asked
        _name_once(f"addseat:{bdf}", f"{MARK} member seat {bdf}: the bound client takes no new seat ({type(exc).__name__}: {exc})")
        return False


def _member_reply_of(card: int) -> Optional[Dict[str, Any]]:
    from flliper.srt.layers.moe import formhp_v100_host as _h

    reps = _h.pf2b_member_replies(ranks=[int(card)])
    for r in reps or ():
        if int((r or {}).get("rank", -1)) == int(card):
            return r
    return None


def _member_seat(card: int) -> Optional[Dict[str, Any]]:
    """The registered seat of member ``card`` (its bdf), looked for at most every MEMBER_RETRY_S; None = none yet, the reason NAMED once."""
    st = _M["seats"].get(int(card))
    if st is not None:
        return st
    t = _now()
    if t - float(_M["tried"].get(int(card), -1e9)) < MEMBER_RETRY_S:
        return None
    _M["tried"][int(card)] = t
    try:
        rep = _member_reply_of(int(card))
    except Exception as exc:  # noqa: BLE001 -- named
        _name_once(f"member:{card}:read", f"{MARK} member card {card}: its reply file is not readable ({type(exc).__name__}: {exc})")
        return None
    if rep is None:
        _name_once(f"member:{card}:noreply", f"{MARK} member card {card}: no reply file of this boot yet (formhp-pf2b-member-r{card}.json) -- the household of the card has no NVML figure until it is written")
        return None
    vr = dict(rep.get("vram") or {})
    try:   # formhp-onecat-lend-1125 (221): the member's RELEASE geometry rides the same reply (the join loop's ``_rel.register`` for a seat that never joins)
        from flliper.srt import formhp_peer_release as _rel221

        _rel221.register_member(int(card), vr)
    except Exception as exc:  # noqa: BLE001 -- named once: the card lends nothing
        _name_once(f"member:{card}:geo", f"{MARK} member card {card}: its release geometry was not registered ({type(exc).__name__}: {exc})")
    if not vr:
        _name_once(f"member:{card}:novram", f"{MARK} member card {card}: its reply carries no vram section (an older member image) -- no NVML figure for the card")
        return None
    if vr.get("error") or not vr.get("ask_sock"):
        _name_once(f"member:{card}:err", f"{MARK} member card {card}: the member has NO ask socket: {vr.get('error') or 'ask_sock missing'} -- the household of the card has no NVML figure (the member's own log names the cause)")
        return None
    try:
        from flliper.srt.formhp_detach import board_dir

        sock = str(vr["ask_sock"])
        path = sock if sock.startswith("/") else os.path.join(board_dir(), sock)
    except Exception as exc:  # noqa: BLE001
        _name_once(f"member:{card}:dir", f"{MARK} member card {card}: the shm dir is unknown ({type(exc).__name__}: {exc})")
        return None
    bdf = str(vr.get("bdf") or f"member-r{int(card)}")
    if not add_seat(bdf, path, str(vr.get("nvml_driver") or ""), int(vr.get("pid") or 0), int(vr.get("pid_ns") or 0)):
        _name_once(f"member:{card}:client", f"{MARK} member card {card}: no ask client could be bound ({_S['err'] or 'see the line above'})")
        return None
    st = _M["seats"][int(card)] = {"bdf": bdf, "total_mib": float(vr.get("total_mib") or 0.0), "driver": str(vr.get("nvml_driver") or ""), "path": path}
    logger.info("%s member card %d registered: bdf %s driver %s total %.0f MiB socket %s (the member's NVML of its own namespace; asked once per planning event)", MARK, int(card), bdf, st["driver"],
                st["total_mib"], path)
    return st


def member_free_mib(card: int, ask: bool = True) -> Optional[float]:
    """The free MiB of V100 member ``card`` (NVML of the member's namespace): the answer of an earlier ask, a new ask sent now (at most one per MEMBER_ASK_MIN_S); None = no usable figure (the
    reason was named). A figure older than the household's event-reading window is none. Never raises.

    qwen-1224 (FORMHP-V100-FRESH): one wait, of 0.15 ms as a rule and 20 at the most (``ask_now``, the booking's own ask; behind a miss nobody asks for half a second): when the figure in hand is
    older than that window. Start 16g, 24.12.2026: the first planning event behind every pause -- 17 in thirteen minutes -- had the answer of the event before, minutes old; the V100a was priced
    with 1 MiB, the pass ran one page of 64 rows, and a question of 76 tokens paid a second pass, 0.3 s of its 0.55 s to the first token."""
    try:
        if not member_switch_on():
            return None
        st = _member_seat(int(card))
        if st is None:
            return None
        t = _now()
        last = _M["last"].get(int(card))
        if ask and (last is None or t - float(last["t"]) >= MEMBER_ASK_MIN_S):
            r = ask_reading(st["bdf"])
            if r is not None:
                last = _M["last"][int(card)] = {"free": float(r["free"]), "total": float(r["total"]), "t": t - float(r.get("age_ms", 0.0)) / 1e3, "age_ms": float(r.get("age_ms", 0.0)),
                                                "ask_t": t}
                if t - float(_M["said_t"].get(int(card), -1e9)) >= MEMBER_SAY_S:
                    _M["said_t"][int(card)] = t
                    logger.info("%s member card %d: NVML free %.0f MiB of %.0f MiB (reading %.1f ms old, bdf %s, driver %s)", MARK, int(card), last["free"], last["total"], last["age_ms"], st["bdf"], st["driver"])
            else:
                _name_once(f"member:{card}:ask", f"{MARK} member card {card}: the ask of {st['bdf']} gave no figure yet ({last_error(st['bdf']) or 'pending: the answer of this event is the figure of the next one'})")
        if last is None:
            return None
        try:
            from flliper.srt import formhp_vram_haus as _vh

            max_age = float(_vh.V100_EVENT_READING_MAX_S)
        except Exception:  # noqa: BLE001
            max_age = 2.5
        if (t - float(last["t"])) <= max_age:
            return float(last["free"])
        if not ask or not fresh_on():
            return None
        t0_ = _now()
        r = ask_reading(st["bdf"], fresh=True)
        if r is None:
            return None
        t = _now()
        n = _M["fresh_n"][int(card)] = int(_M["fresh_n"].get(int(card), 0)) + 1
        if n <= 4 or n % 64 == 0:
            logger.info("%s member card %d: the figure in hand was %.1f s old (a pause); asked anew: %.0f MiB free, answered in %.2f ms (n=%d; %s=0 = one page for the first pass, as before)",
                        MARK, int(card), t - float(last["t"]), float(r["free"]), (t - t0_) * 1e3, n, FRESH_ENV)
        _M["last"][int(card)] = {"free": float(r["free"]), "total": float(r["total"]), "t": t - float(r.get("age_ms", 0.0)) / 1e3, "age_ms": float(r.get("age_ms", 0.0)), "ask_t": t}
        return float(r["free"])
    except Exception as exc:  # noqa: BLE001 -- the household then has no figure, as before
        _name_once(f"member:{card}:raise", f"{MARK} member card {card}: {type(exc).__name__}: {exc}")
        return None
