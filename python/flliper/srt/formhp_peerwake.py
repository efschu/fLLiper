# SPDX-License-Identifier: Apache-2.0
"""formhp-idleloop-1112: the host's EVENTS to the detached 3080 peers -- BUSY / IDLE / CTRL -- over one abstract-unix stream socket per peer.

WHY. A detached peer that sits between requests has two ways to wait for work and both are load: the armed kernel (a resident spin on the card) released by a
0.5 s TIMER (``prearm_idle_s``), and then the classic wait loop of ``FormhpPeerRuntime.serve_round`` that polls the request flag and the control inbox every
0.2 ms (``time.sleep(idle_poll_s)``). The request and the control record reach the peer as WRITES into its VRAM window -- there is no CPU signal. This module is
that signal, and it carries STATE, not "a flag is there":

  BUSY  the host scheduler left idle (a batch ran)                         -> the peer arms (kernel + engine, event driven on the card)
  IDLE  the host scheduler is fully idle (first rung of ``IdleSleeper``)    -> the peer releases the armed spin AT ONCE and blocks here
  CTRL  a control record was published into the peer's inbox               -> the blocked peer wakes, applies it at its boundary, blocks again
  REC   the same with the record's number (its low four bits): the ring and the record travel on two ways and the ring can be here first -- the peer then knows that a
        record is on its way and looks again until it is there (:meth:`PeerWake.record_open`); IDLE carries the number too
  STOP  a stop source other than the connection fired (board shutdown, the host's EXITED / ERROR state, a held SIGTERM) -> the blocked peer wakes and leaves
        the blocking mode for good: it polls again, so its stop predicate (with its own deadlines) is evaluated as before

There is NO timeout anywhere: a blocked peer wakes on an event or on the end of the connection. The connection is the lease: the ringer (the host
scheduler process) connects, the peer's reader thread blocks in ``poll`` on it, and the host's death is the EOF / HUP of that connection -- an event, not a
heartbeat. Order inside one connection is the stream's order, which is what makes BUSY / IDLE safe to act on.

The peer BLOCKS only when the ringer has announced that BOTH edges are wired (``CAP_IDLE`` = the IdleSleeper hook, ``CAP_CTRL`` = the control publish hook):
a block without one of them could miss work. Until then, and after any EOF, the peer keeps the old behavior and names it.

Pattern (adopted, not copied): formhp_runwake.py ``_open_doorbell`` (abstract-namespace datagram doorbell of the TP group) and formhp_round_loop.cpp ``door_ring``.
Stdlib only, no flliper import: it is loaded by the peer, the host scheduler, and tests alike.
"""

from __future__ import annotations

import hashlib
import logging
import os
import select
import socket
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence

logger = logging.getLogger("flliper.formhp.peerwake")

TAG = "FORMHP-PEERWAKE"
CODE_BUSY, CODE_CTRL, CODE_IDLE, CODE_STOP = 1, 2, 3, 4
CODE_CAP = 0x10                 # 0x10 | capability mask (low nibble): the ringer announces what it can ring
CODE_REC = 0x20                 # 0x20 | the low four bits of the newest table record's number (qwen-1224): CTRL that says WHICH record, and in front of every IDLE
CAP_IDLE, CAP_CTRL = 1, 2
CAPS_ALL = CAP_IDLE | CAP_CTRL
_MSG_FLAGS = getattr(socket, "MSG_DONTWAIT", 0) | getattr(socket, "MSG_NOSIGNAL", 0)


def wake_enabled(env=None) -> bool:
    """``FLLIPER_FORMHP_PEER_BELL`` (default ON; 0 / off / false / no = no wake: the old release timer and the old poll loop)."""
    src = os.environ if env is None else env
    return str(src.get("FLLIPER_FORMHP_PEER_BELL", "1")).strip().lower() not in ("0", "off", "false", "no")


def v100_wake_enabled(env=None) -> bool:
    """formhp-idleloop-1112 I3B5: ``FLLIPER_FORMHP_PEERWAKE_V100`` (default ON; 0 / off / false / no = the V100 seats are NOT rung and keep their armed spin). Both sides read it from
    the environment (the V100 process gets every FLLIPER_* of the server): the host adds the external seats to its ringer, the V100 peer listens and blocks. ``FLLIPER_FORMHP_PEER_BELL``
    (:func:`wake_enabled`) is the master switch of both."""
    src = os.environ if env is None else env
    return wake_enabled(env) and str(src.get("FLLIPER_FORMHP_PEERWAKE_V100", "1")).strip().lower() not in ("0", "off", "false", "no")


def wake_key(env=None) -> str:
    """The key host and peers share without exchanging anything: the formhp shm directory and the boot tag are in the environment of every process of one boot."""
    src = os.environ if env is None else env
    raw = f"{src.get('FLLIPER_FORMHP_SHM_DIR', '')}|{src.get('FLLIPER_BOOT_TAG', '')}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def peer_addr(key: str, rank: int) -> bytes:
    return b"\0flliper-peerwake-" + str(key).encode() + b"-" + str(int(rank)).encode()


class _Conn:
    __slots__ = ("sock", "caps")

    def __init__(self, sock: socket.socket) -> None:
        self.sock, self.caps = sock, 0


class PeerWake:
    """The peer's side: a listener, one reader thread (blocks in ``poll`` with NO timeout), and the state the peer's loops read.

    ``busy`` is True until an IDLE arrives and True again from every BUSY (and at a lost ringer: unknown = busy). Every state change (and every ``poke``)
    advances the generation ``gen`` under a condition. A waiter takes ITS OWN ``mark()`` first, checks its conditions, then ``wait_change(mark)`` -- a change
    between the mark and the wait has already advanced ``gen``, so nothing is lost, and several waiters (lane D and lane P of one process share this object) never
    clear each other's wake. ``on_idle`` is called in the reader thread at an IDLE (the CUDA-free soft release of the armed spin)."""

    def __init__(self, key: str, rank: int) -> None:
        self.key, self.rank = str(key), int(rank)
        self.usable = False
        self.busy = True
        self._cond = threading.Condition()
        self._gen = 0
        self.stop_pending = False      # a stop source fired (STOP byte / SIGTERM / board): the peer never blocks again, it polls its stop predicate
        self.rec: Optional[int] = None   # the low four bits of the newest table record the host named (CODE_REC); None = none named yet
        self._logged_reason: Optional[str] = None
        self._stop_hooked = False
        self._hooks: Dict[str, Dict[object, Callable[[], None]]] = {"idle": {}, "closed": {}, "stop": {}}
        self.on_idle: Optional[Callable[[], None]] = None
        self.on_closed: Optional[Callable[[], None]] = None   # the host's connection ended: the armed -> not armed edge, in the reader thread
        self.on_stop: Optional[Callable[[], None]] = None     # a stop source fired (STOP byte / SIGTERM pipe), in the reader thread: end the armed round, the loop polls its stop()
        self.counters: Dict[str, int] = {"busy": 0, "idle": 0, "ctrl": 0, "accepted": 0, "closed": 0}
        self._lock = threading.Lock()
        self._conns: Dict[int, _Conn] = {}
        self._listener: Optional[socket.socket] = None
        self._wr = self._ww = None
        self._thread: Optional[threading.Thread] = None
        self._closed = False
        self._was_armed = False
        self.state_since = time.monotonic()   # I3B5b: when ``busy`` last changed (BUSY / IDLE byte, a lost ringer) -- read by the idle figure's TICK line (age of the state)

    # ------------------------------------------------------------------------------------------------------------------------------ state
    @property
    def caps(self) -> int:
        with self._lock:
            c = 0
            for x in list(self._conns.values()):
                c |= x.caps
            return c

    @property
    def armed(self) -> bool:
        """The peer may BLOCK: a ringer is connected and has announced BOTH the idle edge and the control publish."""
        return self.usable and (self.caps & CAPS_ALL) == CAPS_ALL

    def ready(self) -> bool:
        return self.armed

    def idle_signalled(self) -> bool:
        """The host said IDLE and no BUSY since, with a complete ringer, and no stop source fired: no armed kernel is wanted, the peer blocks."""
        return self.armed and not self.busy and not self.stop_pending

    def record_open(self, applied: int) -> bool:
        """Did the host ring for a table record that this card has not applied? ``applied`` = the number (flag value) of the last one it did. A peer that finds nothing must then look again, not block.

        qwen-1224 (start 16e, 24.12.): the host puts a record into a 3080's window through a stream of its own card and rings over a socket at once. The ring was there first: both 3080s
        looked, found nothing and blocked again. Nobody rings twice for a record, and the host may send no other one before it is answered: record 2768 waited 422 s for the next round, the K/V of a
        prompt with 208 000 tokens could not grow for 349 of them. Start 15d had it six times in half an hour (2.3 to 6.2 s each, always both 3080s, never a V100: its record is a plain store).
        One record is outstanding at a time, so the newest is the last applied one or the one behind it."""
        r = self.rec
        return r is not None and 1 <= ((int(r) - int(applied)) & 0x0F) <= 7

    def incomplete_reason(self) -> Optional[str]:
        """Why the wake cannot be relied on (the peer then keeps the old release timer and the poll loop), or None when it is complete."""
        if not self.usable:
            return "the listener is not up"
        with self._lock:
            n = len(self._conns)
        c = self.caps
        if n == 0:
            return "no ringer connected (the host has not rung yet, or its connection ended)"
        miss = [name for bit, name in ((CAP_IDLE, "CAP_IDLE (the host's idle loop is not the normal/overlap loop, or has no IdleSleeper)"),
                                       (CAP_CTRL, "CAP_CTRL (no control publisher announced)")) if not c & bit]
        return ("missing " + " and ".join(miss)) if miss else None

    def _note_state(self) -> None:
        """One line per CHANGE of the wake's completeness, with the reason (reader thread)."""
        why = self.incomplete_reason()
        if why == self._logged_reason:
            return
        self._logged_reason = why
        if why is None:
            logger.info("%s rank %d: the host's wake is complete (idle edge + control publish) -- the idle peer blocks, no release timer, no poll", TAG, self.rank)
        else:
            logger.info("%s rank %d: the host's wake is INCOMPLETE: %s -- the peer keeps the old release timer and the poll loop", TAG, self.rank, why)

    def hook(self, name: str, key: object, fn: Callable[[], None]) -> None:
        """Register ``fn`` for the reader thread's ``idle`` / ``closed`` / ``stop`` event, once per ``key`` (lane D and lane P each have a runtime with its own armed round:
        a single ``on_*`` slot would serve the first only). ``on_<name>`` becomes the chain that calls every registered hook; a hook that raises is logged and the rest run."""
        with self._lock:
            d = self._hooks[name]
            if key in d:
                return
            d[key] = fn
            if getattr(self, "on_" + name, None) is None:
                setattr(self, "on_" + name, self._chain(name))

    def _chain(self, name: str) -> Callable[[], None]:
        def fire() -> None:
            for fn in list(self._hooks[name].values()):
                try:
                    fn()
                except Exception as exc:  # noqa: BLE001 -- one hook never stops the others
                    logger.warning("%s rank %d: a %s hook failed: %s: %s", TAG, self.rank, name, type(exc).__name__, exc)
        return fire

    # ------------------------------------------------------------------------------------------------------------------------------ waiters
    def mark(self) -> int:
        """The generation a waiter holds BEFORE it checks its conditions."""
        with self._cond:
            return self._gen

    def wait_change(self, mark: int) -> None:
        """Block until the generation moved past ``mark`` (a state change, a ``poke``, ``close``). No timeout: that is the point."""
        with self._cond:
            while self._gen == mark and not self._closed:
                self._cond.wait()

    def still(self, mark: int, seconds: float) -> bool:
        """True = nothing changed past ``mark`` for that long."""
        end = time.monotonic() + float(seconds)
        with self._cond:
            while self._gen == mark and not self._closed:
                left = end - time.monotonic()
                if left <= 0.0:
                    return True
                self._cond.wait(left)
        return False

    def poke(self, stop: bool = False) -> None:
        """Wake every waiter. ``stop=True``: a stop source fired -- the peer leaves the blocking mode (``idle_signalled`` False from here on)."""
        with self._cond:
            if stop:
                self.stop_pending = True
            self._gen += 1
            self._cond.notify_all()

    def stop_from_signal(self) -> None:
        """For a signal handler (the held SIGTERM): ONE byte on the reader's wake pipe, no lock taken in the handler; the reader thread does the ``poke(stop=True)``."""
        try:
            if self._ww is not None:
                self._ww.send(b"s")
        except OSError:
            pass

    # ------------------------------------------------------------------------------------------------------------------------------ life
    def start(self) -> bool:
        if self._thread is not None:
            return self.usable
        try:
            ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            ls.setblocking(False)
            ls.bind(peer_addr(self.key, self.rank))
            ls.listen(8)
            self._listener = ls
            self._wr, self._ww = socket.socketpair()
            self._wr.setblocking(False)
        except OSError as exc:
            logger.warning("%s rank %d: cannot listen (%s: %s) -- the peer keeps the old release timer and the poll loop", TAG, self.rank, type(exc).__name__, exc)
            self.usable = False
            return False
        self.usable = True
        self._thread = threading.Thread(target=self._run, name=f"formhp-peerwake-{self.rank}", daemon=True)
        self._thread.start()
        return True

    def close(self) -> None:
        self._closed = True
        self.usable = False   # ``peer_wake()`` answers None from here: the loops are back on the old poll (a closed wake must never turn ``wait_change`` into a hot loop)
        try:
            if self._ww is not None:
                self._ww.send(b"x")
        except OSError:
            pass
        self.poke()

    # ------------------------------------------------------------------------------------------------------------------------------ reader
    def _drop(self, fd: int, poller: "select.poll", why: str) -> None:
        with self._lock:
            c = self._conns.pop(fd, None)
        try:
            poller.unregister(fd)
        except (KeyError, ValueError):
            pass
        if c is not None:
            try:
                c.sock.close()
            except OSError:
                pass
        self.counters["closed"] += 1
        if c is not None and self._was_armed and not self.armed:
            self._was_armed = False
            self.busy = True   # no ringer: unknown, never idle
            self.state_since = time.monotonic()
            logger.warning("%s rank %d: the host's connection ended (%s) -- armed OFF: the peer is back on the old release timer and the poll loop", TAG, self.rank, why)
            cb = self.on_closed
            if cb is not None:
                try:
                    cb()
                except Exception as exc:  # noqa: BLE001 -- the reader never dies of its callback
                    logger.warning("%s rank %d: the closed hook failed: %s: %s", TAG, self.rank, type(exc).__name__, exc)

    def _apply(self, c: _Conn, data: bytes) -> bool:
        changed = False
        for b in data:
            if (b & 0xF0) == CODE_CAP:
                c.caps = b & 0x0F
                changed = True
            elif (b & 0xF0) == CODE_REC:
                self.counters["ctrl"] += 1
                self.rec = b & 0x0F
                changed = True
            elif b == CODE_BUSY:
                self.counters["busy"] += 1
                if not self.busy:
                    self.state_since = time.monotonic()
                self.busy = True
                changed = True
            elif b == CODE_IDLE:
                self.counters["idle"] += 1
                if self.busy:
                    self.state_since = time.monotonic()
                self.busy = False
                changed = True
                cb = self.on_idle
                if cb is not None:
                    try:
                        cb()
                    except Exception as exc:  # noqa: BLE001 -- the reader never dies of its callback
                        logger.warning("%s rank %d: the idle hook failed: %s: %s", TAG, self.rank, type(exc).__name__, exc)
            elif b == CODE_CTRL:
                self.counters["ctrl"] += 1
                changed = True
            elif b == CODE_STOP:
                self.counters["stop"] = self.counters.get("stop", 0) + 1
                self.stop_pending = True
                changed = True
        return changed

    def _run(self) -> None:
        try:
            self._loop()
        finally:   # the thread's end frees the address (a restarted peer binds it again) and every connection
            with self._lock:
                conns, self._conns = list(self._conns.values()), {}
            for c in conns:
                try:
                    c.sock.close()
                except OSError:
                    pass
            for s in (self._listener, self._wr, self._ww):
                try:
                    if s is not None:
                        s.close()
                except OSError:
                    pass

    def _loop(self) -> None:
        poller = select.poll()
        lfd, wfd = self._listener.fileno(), self._wr.fileno()
        poller.register(lfd, select.POLLIN)
        poller.register(wfd, select.POLLIN)
        while not self._closed:
            try:
                events = poller.poll()          # NO timeout: an event or the end of a connection
            except InterruptedError:
                continue
            changed = False
            for fd, ev in events:
                if fd == wfd:
                    try:
                        data = self._wr.recv(64)
                    except (BlockingIOError, InterruptedError):
                        continue
                    except OSError:
                        return
                    if not data or b"x" in data:   # b"": the write end is gone
                        return
                    if b"s" in data:
                        self.counters["stop"] = self.counters.get("stop", 0) + 1
                        self.stop_pending = True
                        changed = True
                    continue
                if fd == lfd:
                    while True:
                        try:
                            s, _ = self._listener.accept()
                        except (BlockingIOError, InterruptedError):
                            break
                        except OSError:
                            break
                        s.setblocking(False)
                        with self._lock:
                            self._conns[s.fileno()] = _Conn(s)
                        poller.register(s.fileno(), select.POLLIN)
                        self.counters["accepted"] += 1
                    continue
                c = self._conns.get(fd)
                if c is None:
                    continue
                gone = False
                while True:
                    try:
                        data = c.sock.recv(4096)
                    except (BlockingIOError, InterruptedError):
                        break
                    except OSError:
                        gone = True
                        break
                    if not data:
                        gone = True
                        break
                    if self._apply(c, data):
                        changed = True
                if gone or (ev & (select.POLLHUP | select.POLLERR)):
                    self._drop(fd, poller, "EOF / HUP")
                    changed = True
            if changed:
                if self.armed:
                    self._was_armed = True
                self._note_state()
                self.poke()
                if self.stop_pending and not self._stop_hooked:
                    self._stop_hooked = True
                    cb = self.on_stop
                    if cb is not None:
                        try:
                            cb()
                        except Exception as exc:  # noqa: BLE001 -- the reader never dies of its callback
                            logger.warning("%s rank %d: the stop hook failed: %s: %s", TAG, self.rank, type(exc).__name__, exc)


class RecordWatch:
    """One waiter's look for a table record the host has rung for and that is not in its window yet (qwen-1224, :meth:`PeerWake.record_open`): nap, look, nap -- until the record is there. The naps
    get longer (``poll_s``, after a second 5 ms, after ten 50 ms), so a record that never comes costs next to nothing; it is named after a second."""

    def __init__(self) -> None:
        self.t0: Optional[float] = None
        self.said = False
        self.naps = 0

    def nap(self, pw: PeerWake, applied: Optional[int], poll_s: float) -> bool:
        """The host is idle and the caller is about to block. ``applied`` = the number of the last record it answered (None = it has no control window). True = it napped and must look again."""
        if applied is None or not pw.record_open(applied):
            self.t0 = None
            return False
        now = time.monotonic()
        if self.t0 is None:
            self.t0, self.said = now, False
        waited = now - self.t0
        if waited >= 1.0 and not self.said:
            self.said = True
            logger.warning("%s rank %d: the host rang for the table record behind %d %.0f ms ago and it is not here (or not due yet) -- this peer keeps looking, it does not block",
                           TAG, pw.rank, int(applied), waited * 1e3)
        self.naps += 1
        time.sleep(float(poll_s) if waited < 1.0 else 0.005 if waited < 10.0 else 0.05)
        return True


class PeerRinger:
    """The host's side: one non-blocking connection per peer rank, made at the first ring, re-made after a broken one; a ring is one byte. Never blocks, never
    raises. A peer that is not (yet) listening is counted, and the next ring tries again (the connection also re-sends the capabilities and the last state, so a
    peer that starts or restarts later begins from the host's actual state)."""

    def __init__(self, key: str, ranks: Sequence[int]) -> None:
        self.key = str(key)
        self.ranks = [int(r) for r in ranks]
        self._lock = threading.Lock()
        self._socks: Dict[int, socket.socket] = {}
        self._state = CODE_BUSY            # the last BUSY / IDLE rung: the new connection starts the peer from it
        self._owed: set = set()            # ranks whose last state byte hit a full socket: the state goes out again at the next opportunity
        self._rec: Optional[int] = None    # the newest table record's number (low four bits), None before the first: every IDLE and every new connection carries it
        self.counters: Dict[str, int] = {"sent": 0, "failed": 0, "connects": 0, "full": 0}
        self.first_errno = 0

    def _fail(self, exc: OSError) -> None:
        self.counters["failed"] += 1
        if not self.first_errno:
            self.first_errno = int(getattr(exc, "errno", 0) or -1)

    def _connect(self, rank: int) -> Optional[socket.socket]:
        s = None
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.setblocking(False)
            s.connect(peer_addr(self.key, rank))
            s.send(bytes([CODE_CAP | (registered_caps() & 0x0F)] + self._number() + [self._state]), _MSG_FLAGS)
        except OSError as exc:
            self._fail(exc)
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
            return None
        self.counters["connects"] += 1
        return s

    def _number(self) -> List[int]:
        """The byte that names the newest table record, nothing before the first one."""
        return [] if self._rec is None else [CODE_REC | self._rec]

    def ring(self, code: int, rec: Optional[int] = None) -> int:
        """Send ``code`` to every peer; returns the number of peers reached. O(peers) syscalls, no logging, no exception. ``rec`` = the number of the table record a CTRL is for: kept also where the ring
        itself stays unsent (a host at work), the next IDLE says it -- in front of its state, so a peer that sees IDLE knows the number already."""
        n = 0
        with self._lock:
            if rec is not None:
                self._rec = int(rec) & 0x0F
            data = {CODE_IDLE: self._number() + [code], CODE_CTRL: self._number() or [code]}.get(code, [code])
            if code in (CODE_BUSY, CODE_IDLE):
                self._state = code
            elif code == CODE_CTRL and self._state != CODE_IDLE and not self._owed:
                # a peer that is not blocked in IDLE needs no control ring: its armed kernel soft-declines at the record / its loop sees it. (A BUSY it has not read
                # yet wakes it anyway and its loop applies the inbox first.) With a state byte OWED (A4) the ring still goes to the ranks that owe one.
                self.counters["ctrl_skipped"] = self.counters.get("ctrl_skipped", 0) + 1
                return 0
            for r in self.ranks:
                if code == CODE_CTRL and self._state != CODE_IDLE and r not in self._owed:
                    continue   # only the owed state byte goes out to this rank's peer (a control wake it does not need stays unsent)
                for attempt in (0, 1):
                    s = self._socks.get(r)
                    fresh = False
                    if s is None:
                        s = self._connect(r)
                        if s is None:
                            break
                        self._socks[r] = s
                        fresh = True
                        if code in (CODE_BUSY, CODE_IDLE):   # the new connection already carried the state (``_state`` was set above)
                            n += 1
                            break
                    try:
                        # a state byte that hit a full socket earlier goes out again FIRST: the state is what the peer acts on, the wake byte is only the edge
                        s.send(bytes([self._state] + data if (r in self._owed and code not in (CODE_BUSY, CODE_IDLE)) else data), _MSG_FLAGS)
                        self._owed.discard(r)
                        self.counters["sent"] += 1
                        n += 1
                        break
                    except (BlockingIOError, InterruptedError):
                        self.counters["full"] += 1     # the peer has plenty queued and its reader wakes anyway ...
                        if code in (CODE_BUSY, CODE_IDLE):
                            self._owed.add(r)          # ... but a dropped STATE byte would leave it acting on a stale state: owed, re-sent at the next ring
                        n += 1
                        break
                    except OSError as exc:
                        self._fail(exc)
                        try:
                            s.close()
                        except OSError:
                            pass
                        self._socks.pop(r, None)
                        self._owed.discard(r)   # the next connection starts from ``_state``
                        if fresh:
                            break
        return n

    def announce(self) -> None:
        """Push the current capability mask over the open connections (a hook registered after the first connect)."""
        with self._lock:
            for r, s in list(self._socks.items()):
                try:
                    s.send(bytes([CODE_CAP | (registered_caps() & 0x0F)]), _MSG_FLAGS)
                except OSError as exc:
                    self._fail(exc)
                    try:
                        s.close()
                    except OSError:
                        pass
                    self._socks.pop(r, None)


# ---------------------------------------------------------------------------------------------------------------------------------------- module state
_CAPS = 0
_RINGER: Optional[PeerRinger] = None
_PEER: Optional[PeerWake] = None
_STATE_LOCK = threading.Lock()


def register_capability(mask: int) -> None:
    """A hook site (IdleSleeper: ``CAP_IDLE``; the control publish: ``CAP_CTRL``) says it rings. Cheap, idempotent, usable before the ringer exists."""
    global _CAPS
    new = (_CAPS | int(mask)) & 0x0F
    if new != _CAPS:
        _CAPS = new
        r = _RINGER
        if r is not None:
            r.announce()


def registered_caps() -> int:
    return _CAPS


def configure_ringer(key: Optional[str] = None, ranks: Sequence[int] = ()) -> Optional[PeerRinger]:
    """Host scheduler process, once: which peers to ring. None (and no ring ever) when the switch is off or there is nobody to ring."""
    global _RINGER
    if not wake_enabled() or not list(ranks):
        return None
    with _STATE_LOCK:
        _RINGER = PeerRinger(wake_key() if key is None else key, ranks)
    return _RINGER


def reset_for_tests() -> None:
    global _CAPS, _RINGER, _PEER, _HOST_IDLE
    _CAPS, _RINGER, _PEER = 0, None, None
    _HOST_IDLE = False
    with _EDGE_LOCK:
        _EDGE_CBS.clear()


# -- formhp-z4c-1114 (Z4C17): the host's idle / busy EDGES for the permanent pollers --------------------------------------------------------------------
# The idle sleeper (managers/scheduler_components/idle_sleeper.py) calls ring_idle() once when its own ladder has left the zero-poll rung and the 1 ms
# rung, and ring_busy() once at the first work after it. Those two calls are the ONE edge pair of the host's idle; a poller that has no work at idle (the
# NVML link sampler, the corridor-trace sampler) registers here and PARKS on the idle edge, RESUMES on the busy edge -- blocked, no timeout, no timer wake-up
# (the idle current goes down only by removing the idle load). The edges fire whether or not a ringer exists (a host without peers
# has no ringer, its pollers still run).
POLLER_PARK_ENV = "FLLIPER_FORMHP_IDLE_POLLER_PARK"


def poller_park_enabled(env=None) -> bool:
    """``FLLIPER_FORMHP_IDLE_POLLER_PARK`` (default ON; 0 / off / false / no = the pollers keep their timer loops at idle, as before Z4C17)."""
    src = os.environ if env is None else env
    return str(src.get(POLLER_PARK_ENV, "1")).strip().lower() not in ("0", "off", "false", "no")


_HOST_IDLE = False
_EDGE_CBS: List[Callable[[bool], None]] = []
_EDGE_LOCK = threading.Lock()


def host_idle() -> bool:
    """True from the IDLE edge to the next BUSY edge (False before the first edge: a poller that starts at boot samples)."""
    return _HOST_IDLE


def on_idle_edge(cb: Callable[[bool], None]) -> bool:
    """Register ``cb(idle: bool)``: called on every edge (True = the host went idle, False = work again) on the thread that rang, and ONCE at registration with the
    current state (a poller built while the host is idle parks at once). Returns False (and registers nothing) with the park switch off."""
    if not poller_park_enabled():
        return False
    with _EDGE_LOCK:
        if cb not in _EDGE_CBS:
            _EDGE_CBS.append(cb)
    try:
        cb(_HOST_IDLE)
    except Exception:  # noqa: BLE001 -- a poller's park hook never breaks the scheduler
        logger.debug("idle-edge callback raised at registration", exc_info=True)
    return True


def off_idle_edge(cb: Callable[[bool], None]) -> None:
    with _EDGE_LOCK:
        try:
            _EDGE_CBS.remove(cb)
        except ValueError:
            pass


def _fire_edge(idle: bool) -> None:
    global _HOST_IDLE
    _HOST_IDLE = bool(idle)
    if not _EDGE_CBS:
        return
    with _EDGE_LOCK:
        cbs = list(_EDGE_CBS)
    for cb in cbs:
        try:
            cb(bool(idle))
        except Exception:  # noqa: BLE001 -- a poller's park hook never breaks the scheduler
            logger.debug("idle-edge callback raised", exc_info=True)


def quiet_edge(idle: bool) -> None:
    """formhp-z4e-1114 (review Z4D Auflage 2): the permanent pollers park at the idle sleeper's QUIET state (``IdleSleeper.quiet_enter``) and resume when it ends (``quiet_leave`` -- a received request, a
    socket / event, work: all BEFORE the round tick of the next iteration), never at the peers' IDLE / BUSY ring (that edge also fires at the no-batch state, where KV grow, room lend and return run and the
    corridor / link measurement must not be missing). Never raises."""
    _fire_edge(bool(idle))


def ring_busy() -> None:
    r = _RINGER
    if r is not None:
        r.ring(CODE_BUSY)


def ring_idle() -> None:
    r = _RINGER
    if r is not None:
        r.ring(CODE_IDLE)


def ring_stop(world: int, skip: int = -1, key: Optional[str] = None) -> int:
    """ANY process (the launcher's shutdown request, the host's EXITED / ERROR board state): tell the listening peers a stop source fired, so a BLOCKED peer evaluates
    its stop predicate. One short connection per rank, one byte, no capability, no state; a rank without a listener (not a 3080 peer, or already gone) is skipped.
    Never blocks, never raises; returns the number of peers reached."""
    if not wake_enabled():
        return 0
    k = wake_key() if key is None else key
    n = 0
    for r in range(int(world)):
        if r == skip:
            continue
        s = None
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.setblocking(False)
            s.connect(peer_addr(k, r))
            s.send(bytes([CODE_STOP]), _MSG_FLAGS)
            n += 1
        except OSError:
            pass
        finally:
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
    return n


def poke_stop() -> None:
    """The peer process itself (a stop source in its own process, e.g. the held SIGTERM): the signal-handler-safe form."""
    p = _PEER
    if p is not None and p.usable:
        p.stop_from_signal()


def ring_ctrl(rec: Optional[int] = None) -> int:
    """A control ring, for table record ``rec`` where the caller knows its number. Returns how many peers it reached (0 while the host is at work: their rounds bring the record)."""
    r = _RINGER
    if r is None:
        return 0
    return int((r.ring(CODE_CTRL) if rec is None else r.ring(CODE_CTRL, rec)) or 0)


def ensure_peer(rank: int, key: Optional[str] = None) -> Optional[PeerWake]:
    """Peer process, once, BEFORE the first round (the host's first connect must find the listener): bind, start the reader. None = switch off or cannot listen."""
    global _PEER
    if _PEER is not None:
        return _PEER if _PEER.usable else None
    if not wake_enabled():
        return None
    pw = PeerWake(wake_key() if key is None else key, rank)
    with _STATE_LOCK:
        if _PEER is None:
            _PEER = pw
            pw.start()
    return _PEER if _PEER.usable else None


def peer_wake() -> Optional[PeerWake]:
    p = _PEER
    return p if (p is not None and p.usable) else None
