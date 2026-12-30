# SPDX-License-Identifier: Apache-2.0
"""formhp-runwake-1109
(plan: P3): the scheduler thread of a RUN is woken by EVENTS
instead of the 2 ms tick of §36.

Before: inside a RUN an idle scheduler iteration waited GIL-free for the next round's seq word with 100 us naps and a 2 ms bound
(``FLLIPER_FORMHP_CXXRUN_IDLE_WAIT_MS``, ``formhp_round_run_sched._idle_wait``): ~17 loop iterations per round (recv, process, loop_step, side),
~2.6 ms of scheduler CPU per bs6 round, and "an arrival is seen within this bound" -- a clock.

Now one :class:`RunWake` per process; the scheduler thread sleeps in a ``zmq.Poller.poll`` (pyzmq: the GIL is released) over

  * the ENGINE's eventfd (``engine_fd()``; the C++ engine writes it: WAKE_PUB after the lag spin saw a round published, WAKE_PAUSE when a round
    reached its pause + once per round published before the pause while it waits there, WAKE_END when the RUN's result is posted),
  * the request sockets of the intake (``recv_from_tokenizer`` / ``recv_from_rpc``: only the request origin owns them),
  * the BELL (:func:`bell`, any thread: a foreign thread flagged a step the loop acts on -- today the KV-elastic hand-back's safe point),
  * the DOORBELL of the TP group (an abstract unix datagram socket per rank): ``recv_requests`` is a collective (the TP broadcast of the intake,
    every iteration), so a rank that wakes for something only IT saw (an arrival at the origin, a bell on a follower, a pause / end of its own
    engine) rings every other rank; they leave their wait and meet it in the broadcast. A pure round-publish wake never rings (the cards publish
    within a round's jitter of each other, every rank's engine writes its own eventfd).

Safety net: ONE long timeout (``SAFETY_S`` = 250 ms, never a period): every wake that comes through it is a FINDING (an event nobody wrote), counted as
``wakes_by_timeout`` (target ~0) and named in the log (first, then every 16th).

Never a hot loop: an intake socket that stays readable although the iteration took nothing from it (the armed-flip intake rule leaves requests in the
socket) is dropped from the poll set for the next waits after three such wakes in a row (``sock_masked``).

The event sources are inventoried (every source the tick covered, what is its event). Sources without an fd of
their own are covered by the round event (the RUN's rounds publish every ~25-45 ms: the per-round checks of loop_step -- the held round, the DQH /
memo / full-seat re-asks with their seconds-long deadlines -- run at that cadence, exactly as before for everything that is evaluated per CONSUMED
round).
"""

from __future__ import annotations

import ctypes
import errno as _errno
import logging
import os
import socket
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-RUNWAKE"
#: the safety timeout of the poller (s): a net, never a clock -- a wake through it is counted (``wakes_by_timeout``) and named
SAFETY_S = 0.25
#: formhp_round_loop.WAKE_* (kept here so this leaf module imports nothing of the engine)
WAKE_PUB, WAKE_PAUSE, WAKE_END = 1, 1 << 24, 1 << 48
WAKE_FIELD = (1 << 24) - 1
FE_NAME = "runwake"
#: a socket that wakes the poll three times in a row without the iteration taking a request from it is masked for the next waits
SOCK_STREAK_MAX = 3
SOCK_MASK_WAITS = 64

#: review B1: the Python thread rings the other ranks at EVERY wake while its own engine waits at a pause (``pause.at`` != 0) -- on top of the engine's own sendto
#: (``formhp_rl_host_pause`` / the RUN's end), which is what reaches the peers while this thread is blocked in the TP broadcast. Module switch for the mutant test only.
RING_AT_PAUSE = True
#: review B2: a ring that fails within this many seconds of this rank's attach is an early ring (the peer has not bound yet), not a defect
PEER_GRACE_S = 5.0

_LOCK = threading.Lock()
_ENGINE_FD: List[Optional[int]] = [None]
_RW: List[Optional["RunWake"]] = [None]
_SAID: Dict[str, bool] = {}


class DoorC(ctypes.Structure):   # FormhpRlDoor (formhp_round_loop.h): the TP peers' doorbell addresses the C++ engine sends to
    _fields_ = [("fd", ctypes.c_int32), ("n", ctypes.c_int32), ("len", ctypes.c_int32 * 7), ("pad_", ctypes.c_int32),
                ("addr", (ctypes.c_uint8 * 108) * 7), ("sent", ctypes.c_uint64), ("failed", ctypes.c_uint64), ("first_errno", ctypes.c_int32),
                ("pad2_", ctypes.c_int32)]


_DOOR: List[Optional[DoorC]] = [None]


def door() -> DoorC:
    """The process's door struct (one; its address is handed to every engine and pause at creation, the RunWake fills it at attach; fd -1 / n 0 = none)."""
    with _LOCK:
        if _DOOR[0] is None:
            d = DoorC()
            d.fd = -1
            _DOOR[0] = d
        return _DOOR[0]  # type: ignore[return-value]


def drain_engine() -> int:
    """Review B4: empty the engine's eventfd (non-blocking) -- a RUN's start: the previous RUN's undrained END (``engine.wait(0)`` found the result without the poller)
    would wake the first park of this RUN and ring every peer for nothing. -> the drained value."""
    fd = engine_fd()
    if fd < 0:
        return 0
    try:
        return int(os.eventfd_read(fd))
    except (BlockingIOError, OSError):
        return 0


def _make_fd() -> int:
    mk = getattr(os, "eventfd", None)
    if mk is None:
        return -1
    try:
        return int(mk(0, getattr(os, "EFD_NONBLOCK", 0) | getattr(os, "EFD_CLOEXEC", 0)))
    except OSError:
        return -1


def engine_fd() -> int:
    """The process's engine wake fd (an eventfd, created once; -1 = none: no eventfd on this platform -- the engine then writes nothing and the RUN's
    idle iterations do not wait, named once by the scheduler)."""
    with _LOCK:
        if _ENGINE_FD[0] is None:
            _ENGINE_FD[0] = _make_fd()
        return int(_ENGINE_FD[0])


def get() -> "RunWake":
    """The process's RunWake (one scheduler thread per process)."""
    with _LOCK:
        if _RW[0] is None:
            _RW[0] = RunWake()
        return _RW[0]  # type: ignore[return-value]


def bell(kind: str) -> None:
    """ANY thread: an event the scheduler thread's RUN loop acts on, that has no fd of its own (e.g. ``handback`` = a ready step of the KV-elastic return).
    O(1): a lock, a count, one eventfd write. A no-op before the first RUN armed the loop. Never raises."""
    try:
        rw = _RW[0]
        if rw is not None:
            rw.bell(kind)
    except Exception:  # noqa: BLE001 -- a bell must never break its caller
        pass


def took_requests() -> None:
    """The scheduler iteration took requests from the intake (an arrival wake is served): the intake socket is no hot loop. A no-op before the first RUN."""
    rw = _RW[0]
    if rw is not None:
        rw.took_requests()


class RunWake:
    def __init__(self, safety_s: Optional[float] = None) -> None:
        self.safety_s = SAFETY_S if safety_s is None else float(safety_s)
        self.poller: Any = None
        self.engine_fd = -1
        self.bell_fd = -1
        self.door: Optional[socket.socket] = None
        self.attached = False
        self._by_obj: Dict[Any, str] = {}
        self._socks: List[Any] = []
        self._bell_lock = threading.Lock()
        self._bell_kinds: Dict[str, int] = {}
        self._peers: List[bytes] = []
        self.group_key = ""
        self._sock_streak = 0
        self._sock_masked = 0
        self._last_sock = False
        self._unmask_pending = False
        self._door_struct: Optional[DoorC] = None
        self._door_failed_seen = 0
        self.attach_t = time.monotonic()
        self.recv_ns = 0
        self.recv_max_ns = 0
        self.c: Dict[str, int] = {"waits": 0, "wakes": 0, "timeout": 0, "pub": 0, "pause": 0, "end": 0, "arrival": 0, "bell": 0, "door": 0, "rings": 0,
                                  "ring_fail": 0, "ring_early": 0, "sock_masked": 0, "idle_iters": 0, "errors": 0}
        self.bell_by: Dict[str, int] = {}
        self.wait_ns = 0
        self.iters = 0     # the scheduler's loop-step iterations / consumed rounds at the last park (the FE's iters per round)
        self.rounds = 0
        self._fe_prev: Optional[Dict[str, float]] = None
        self.t0 = time.monotonic()
        self.fe_t = 0.0

    # -- setup (scheduler thread, once, before the first RUN's idle wait) --------------------------------------------------------
    def attach(self, sched: Any = None, sockets: Optional[List[Any]] = None, group: Optional[Tuple[Any, List[int], int]] = None) -> bool:
        """Build the poller. ``sched`` = the Scheduler (its request receiver's sockets and its TP group); tests pass ``sockets`` / ``group``
        (key, ranks, my global rank). Idempotent. False = the platform has no eventfd / zmq (the RUN's idle iterations then do not wait)."""
        if self.attached:
            return True
        try:
            import zmq
        except Exception as exc:  # noqa: BLE001
            _said("nozmq", "%s OFF: pyzmq not importable (%s: %s) -- idle iterations in a RUN do not wait", MARK, type(exc).__name__, exc)
            return False
        self.engine_fd = engine_fd()
        self.bell_fd = _make_fd()
        if self.engine_fd < 0 or self.bell_fd < 0:
            _said("noefd", "%s OFF: no eventfd on this platform -- idle iterations in a RUN do not wait", MARK)
            return False
        self.poller = zmq.Poller()
        self.poller.register(self.engine_fd, zmq.POLLIN)
        self._by_obj[self.engine_fd] = "engine"
        self.poller.register(self.bell_fd, zmq.POLLIN)
        self._by_obj[self.bell_fd] = "bell"
        socks = list(sockets) if sockets is not None else self._intake_sockets(sched)
        for s in socks:
            self.poller.register(s, zmq.POLLIN)
            self._by_obj[s] = "arrival"
        self._socks = socks
        g = group if group is not None else self._group(sched)
        if g is not None:
            self._open_doorbell(*g)
        self.attached = True
        self.attach_t = time.monotonic()
        try:
            from flliper.srt import feature_effect as _fe

            _fe.add_collector(self._collect)   # the window's fold on the feature-effect side thread (never on the scheduler thread)
        except Exception as exc:  # noqa: BLE001
            _said("fe_collector", "%s WARN: the effect line has no collector (%s: %s)", MARK, type(exc).__name__, exc)
        logger.info("%s ON engine_fd=%d sockets=%d doorbell_peers=%d group=%s safety_s=%.3f (the RUN's scheduler thread sleeps in a poller: engine eventfd + "
                    "intake sockets + bell + TP doorbell; no tick)", MARK, self.engine_fd, len(socks), len(self._peers), self.group_key or "-", self.safety_s)
        return True

    @staticmethod
    def _intake_sockets(sched: Any) -> List[Any]:
        out: List[Any] = []
        rr = getattr(sched, "request_receiver", None)
        for name in ("recv_from_tokenizer", "recv_from_rpc"):
            s = getattr(rr, name, None) if rr is not None else None
            if s is not None and hasattr(s, "getsockopt"):
                out.append(s)
        return out

    @staticmethod
    def _group(sched: Any) -> Optional[Tuple[Any, List[int], int]]:
        tg = getattr(sched, "tp_group", None)
        ranks = [int(r) for r in (getattr(tg, "ranks", None) or ())]
        me = getattr(tg, "rank", None)
        if len(ranks) <= 1 or me is None or int(me) not in ranks:
            return None
        # review B2: the key is the SERVER's own ports (``server_args.port`` + ``nccl_port``: unique in the network namespace -- two servers never bind the same port -- and
        # equal on every rank) + the TP group's ranks; never the parent pid (two servers in separate PID namespaces can share it, a peer from another process tree has another)
        sa = getattr(sched, "server_args", None)
        port, nccl = getattr(sa, "port", None), getattr(sa, "nccl_port", None)
        if port is None and nccl is None:
            _said("nokey", "%s WARN: server_args.port / nccl_port unreadable -- the doorbell key falls back to the parent pid", MARK)
            base = f"pid{os.getppid()}"
        else:
            base = f"{port}-{nccl}"
        return (base + "-" + ".".join(str(r) for r in ranks), ranks, int(me))

    def _open_doorbell(self, key: Any, ranks: List[int], me: int) -> None:
        import zmq

        self.group_key = str(key)
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | getattr(socket, "SOCK_NONBLOCK", 0))
            s.bind(self._addr(me))
        except OSError as exc:
            _said("door", "%s WARN: the TP doorbell could not be opened (%s: %s) -- a rank woken alone meets the others at their next event (<= one round, "
                  "the safety timeout as the net)", MARK, type(exc).__name__, exc)
            return
        self.door = s
        self.poller.register(s.fileno(), zmq.POLLIN)
        self._by_obj[s.fileno()] = "door"
        self._peers = [self._addr(r) for r in ranks if r != me]
        # review B1: the C++ engine rings the peers itself (a rank whose Python thread blocks in the TP broadcast cannot): the addresses go into the process's door struct,
        # ``fd`` before ``n`` (the engine reads n first and sends nothing while it is 0)
        if len(self._peers) <= 7 and all(len(a) <= 108 for a in self._peers):
            d = door()
            d.n = 0
            for i, a in enumerate(self._peers):
                ctypes.memmove(d.addr[i], a, len(a))
                d.len[i] = len(a)
            d.fd = s.fileno()
            d.n = len(self._peers)
            self._door_struct = d
        else:
            _said("door_peers", "%s WARN: %d peers / an address > 108 bytes do not fit the engine's door struct -- only this rank's Python thread rings", MARK, len(self._peers))

    def _addr(self, rank: int) -> bytes:
        return b"\0flliper-runwake-" + self.group_key.encode() + b"-" + str(int(rank)).encode()

    # -- the bell (any thread) --------------------------------------------------------------------------------------------------
    def bell(self, kind: str) -> None:
        with self._bell_lock:
            self._bell_kinds[kind] = self._bell_kinds.get(kind, 0) + 1
        if self.bell_fd >= 0:
            try:
                os.eventfd_write(self.bell_fd, 1)
            except (BlockingIOError, OSError):
                pass   # saturated / closed: a wake is pending anyway

    def ring_peers(self) -> int:
        """Tell the other ranks of the TP group that this rank woke for something they did not see: they leave their wait and meet it in the
        broadcast. Non-blocking datagrams; a full / absent peer is counted, never an error (a pending datagram is a pending wake). Review B2: the FIRST failure after the
        peers' grace (``PEER_GRACE_S`` since this rank's attach: before it a peer may not have bound yet) is logged once with its errno and is a HARM in the effect line."""
        n = 0
        if self.door is None:
            return 0
        for a in self._peers:
            try:
                self.door.sendto(b"\1", a)
                n += 1
            except BlockingIOError:
                pass   # the peer's socket buffer is full: a datagram is pending there already
            except OSError as exc:
                self._ring_failed(exc.errno)
        self.c["rings"] += n
        return n

    def _ring_failed(self, err: Optional[int]) -> None:
        if time.monotonic() - self.attach_t < PEER_GRACE_S:
            self.c["ring_early"] += 1
            return
        self.c["ring_fail"] += 1
        if self.c["ring_fail"] == 1:
            logger.warning("%s WARN ring_fail errno=%s (%s) key=%s: a peer's doorbell is not there (a rank gone, a key that does not match -- another server's ports, a V100 rank in "
                           "another namespace); a rank woken alone now meets the others only at their next event (<= a round, the safety timeout as the net)", MARK, err,
                           _errno.errorcode.get(int(err or 0), "?"), self.group_key)

    def _engine_door_check(self) -> None:
        """The engine's own sends (pause / RUN end) that failed: the same finding, read from the door struct (a cheap read per wait)."""
        d = self._door_struct
        if d is None:
            return
        f = int(d.failed)
        if f > self._door_failed_seen:
            for _ in range(f - self._door_failed_seen):
                self._ring_failed(int(d.first_errno) or None)
            self._door_failed_seen = f

    # -- the wait (scheduler thread) --------------------------------------------------------------------------------------------
    def wait(self, timeout_s: Optional[float] = None, ring_extra: bool = False, at: int = 0) -> Tuple[str, ...]:
        """Sleep (GIL released) until an event: returns the reasons (``pub`` / ``pause`` / ``end`` = the engine, ``arrival``, ``bell:<kind>``, ``door``)
        or ``("timeout",)`` -- a finding, counted. A pending event returns at once (the fds are level-triggered). ``ring_extra`` (review B1): this rank's own engine waits at a pause
        -- every wake rings the peers (pub and timeout too); ``at`` = that pause word, named in the timeout finding."""
        if not self.attached:
            return ()
        c = self.c
        c["waits"] += 1
        self._engine_door_check()
        ring_extra = bool(ring_extra) and RING_AT_PAUSE
        to = self.safety_s if timeout_s is None else float(timeout_s)
        t0 = time.monotonic_ns()
        if self._sock_masked > 0:
            self._sock_masked -= 1
        self._maybe_unmask()
        try:
            events = self.poller.poll(max(1, int(round(to * 1000.0))))
        except Exception as exc:  # noqa: BLE001 -- a poll that raises must not turn the loop into a hot spin: named, counted, the iteration goes on
            c["errors"] += 1
            _said("poll", "%s WARN: poller.poll raised %s: %s (counted; the iteration goes on)", MARK, type(exc).__name__, exc)
            self.wait_ns += time.monotonic_ns() - t0
            return ()
        self.wait_ns += time.monotonic_ns() - t0
        if not events:
            c["timeout"] += 1
            n = c["timeout"]
            if n <= 3 or n % 16 == 0:
                logger.warning("%s FINDING wake_by_timeout n=%d after %.0f ms: an event nobody wrote (or a RUN with no round in flight); the safety net "
                               "woke the loop (target ~0; own_engine_at_pause=%s iters=%d rounds=%d blocked_recv_ms=%.1f/%.1f)", MARK, n, to * 1e3,
                               ("round %d" % (int(at) - 1)) if at else "no", self.iters, self.rounds, self.recv_ns / 1e6, self.recv_max_ns / 1e6)
            if ring_extra:
                self.ring_peers()
            return ("timeout",)
        reasons: List[str] = []
        sock_ready = False
        ring = False
        for obj, _mask in events:
            kind = self._by_obj.get(obj)
            if kind == "engine":
                try:
                    v = int(os.eventfd_read(self.engine_fd))
                except (BlockingIOError, OSError):
                    v = 0
                pub, pause, end = v & WAKE_FIELD, (v >> 24) & WAKE_FIELD, v >> 48
                if pub:
                    c["pub"] += pub
                    reasons.append("pub")
                if pause:
                    c["pause"] += pause
                    reasons.append("pause")
                    ring = True
                if end:
                    c["end"] += end
                    reasons.append("end")
                    ring = True
                if not v:
                    reasons.append("pub?")   # readable but empty: another reader drained it (a test / a second poller)
            elif kind == "bell":
                try:
                    os.eventfd_read(self.bell_fd)
                except (BlockingIOError, OSError):
                    pass
                with self._bell_lock:
                    kinds, self._bell_kinds = self._bell_kinds, {}
                for k, n in kinds.items():
                    c["bell"] += n
                    self.bell_by[k] = self.bell_by.get(k, 0) + n
                    reasons.append(f"bell:{k}")
                ring = True
            elif kind == "door":
                try:
                    while True:
                        self.door.recv(16)  # type: ignore[union-attr]
                except (BlockingIOError, OSError):
                    pass
                c["door"] += 1
                reasons.append("door")
            elif kind == "arrival":
                c["arrival"] += 1
                reasons.append("arrival")
                sock_ready = True
                ring = True
        # an intake socket that keeps waking the poll without the iteration taking a request: masked for the next waits (never a hot loop)
        if sock_ready and self._last_sock:
            self._sock_streak += 1
        else:
            self._sock_streak = 1 if sock_ready else 0
        self._last_sock = sock_ready
        if self._sock_streak >= SOCK_STREAK_MAX and self._socks:
            self._mask_sockets()
        if ring or ring_extra:
            self.ring_peers()
        c["wakes"] += 1
        return tuple(reasons)

    def took_requests(self) -> None:
        """The iteration after an arrival wake took requests from the intake: the socket is no hot loop."""
        self._sock_streak = 0
        self._last_sock = False

    def _mask_sockets(self) -> None:
        for s in self._socks:
            try:
                self.poller.unregister(s)
            except Exception:  # noqa: BLE001
                pass
        self.c["sock_masked"] += 1
        _said("sock_masked", "%s WARN: an intake socket woke the poller %d times without the loop taking a request (the armed-flip intake rule?): "
              "the sockets leave the poll set for %d waits (the safety timeout and the engine events carry the loop; counted sock_masked)", MARK,
              SOCK_STREAK_MAX, SOCK_MASK_WAITS)
        self._sock_masked = SOCK_MASK_WAITS
        self._unmask_pending = True
        self._sock_streak = 0
        self._last_sock = False

    def _maybe_unmask(self) -> None:
        """At the start of a wait once the mask has run out: the sockets rejoin the poll set."""
        if self._unmask_pending and self._sock_masked <= 0:
            import zmq

            for s in self._socks:
                try:
                    self.poller.register(s, zmq.POLLIN)
                except Exception:  # noqa: BLE001
                    pass
            self._unmask_pending = False

    # -- the instrument ---------------------------------------------------------------------------------------------------------
    def note_sched(self, iters: int, rounds: int) -> None:
        self.iters, self.rounds = int(iters), int(rounds)

    def note_recv(self, dt_ns: int) -> None:
        """The scheduler loop's ``recv_requests`` took ``dt_ns`` in a RUN (the TP broadcast: the time a rank waits for the others) -- ``blocked_recv_ms`` of the line."""
        self.recv_ns += dt_ns
        if dt_ns > self.recv_max_ns:
            self.recv_max_ns = dt_ns

    def note_idle_iter(self) -> None:
        self.c["idle_iters"] += 1

    def line(self) -> str:
        c = self.c
        by = ",".join(f"{k}:{v}" for k, v in sorted(self.bell_by.items())) or "-"
        return (f"runwake=on waits={c['waits']} wakes={c['wakes']} wakes_by_timeout={c['timeout']} pub={c['pub']} pause={c['pause']} end={c['end']} "
                f"arrival={c['arrival']} bell={c['bell']}({by}) door={c['door']} rings={c['rings']} ring_fail={c['ring_fail']} ring_early={c['ring_early']} idle_iters={c['idle_iters']} "
                f"blocked_recv_ms={self.recv_ns / 1e6:.0f}/max{self.recv_max_ns / 1e6:.1f} "
                f"sock_masked={c['sock_masked']} errors={c['errors']} wait_ms_per_round={self.wait_ns / 1e6 / max(1, self.rounds):.2f} safety_s={self.safety_s:.3f}")

    def effect(self, now: Optional[float] = None) -> Dict[str, float]:
        """The figures of the WINDOW since the last call (not since the boot): wakes per minute by kind, wakes_by_timeout, idle iterations."""
        t = time.monotonic() if now is None else float(now)
        cur = {k: float(v) for k, v in self.c.items()}
        cur["iters"], cur["rounds"] = float(self.iters), float(self.rounds)
        prev = self._fe_prev or {k: 0.0 for k in cur}
        pt = float(prev.get("t", self.t0))
        self._fe_prev = dict(cur, t=t)
        mins = max(1e-9, (t - pt) / 60.0)
        d = {k: cur[k] - float(prev.get(k, 0.0)) for k in cur}
        return {"wakes_per_min": d["wakes"] / mins, "pub_per_min": d["pub"] / mins, "pause_per_min": d["pause"] / mins, "end_per_min": d["end"] / mins,
                "arrival_per_min": d["arrival"] / mins, "bell_per_min": d["bell"] / mins, "door_per_min": d["door"] / mins,
                "wakes_by_timeout": d["timeout"], "idle_iters": d["idle_iters"], "sock_masked": d["sock_masked"], "errors": d["errors"], "ring_fail": d["ring_fail"],
                "iters_per_round": (d["iters"] / d["rounds"]) if d["rounds"] > 0 else 0.0, "rounds": d["rounds"], "window_s": mins * 60.0}

    def _collect(self) -> None:
        """The feature-effect side thread's collector (~1 s): folds the window at most every FE_PERIOD_S."""
        t = time.monotonic()
        if t - self.fe_t < 30.0 or not self.attached or self.c["waits"] == 0:
            return
        self.fe_t = t
        try:
            from flliper.srt import feature_effect_lines as _fel

            _fel.runwake(self.effect(t))
        except Exception as exc:  # noqa: BLE001 -- named once, never silent
            _said("fe", "%s WARN: the effect line failed (%s: %s)", MARK, type(exc).__name__, exc)

    def close(self) -> None:
        d = self._door_struct
        if d is not None:
            d.n = 0
            d.fd = -1
            self._door_struct = None
        if self.door is not None:
            try:
                self.door.close()
            except OSError:
                pass
            self.door = None
        if self.bell_fd >= 0:
            try:
                os.close(self.bell_fd)
            except OSError:
                pass
            self.bell_fd = -1


def _said(key: str, fmt: str, *a: Any) -> None:
    if not _SAID.get(key):
        _SAID[key] = True
        logger.warning(fmt, *a)


def reset_for_tests() -> None:
    with _LOCK:
        rw = _RW[0]
        _RW[0] = None
        _SAID.clear()
    if rw is not None:
        rw.close()
