# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CARD-ORDERS: the host asks a partner card's process to do something of its own, once, and hears what came of it.

WHY. When a card leaves the running server, or comes back, every process has something to do with its own driver: registrations go and come, mappings are taken off. The round protocol carries tables, the swap lanes carry
experts; both are read by threads that must not stand. These orders are few, may take a second, and what counts is the answer: a card's memory goes back only after EVERY process has said that it has let go of it.

HOW. Two small files a card beside the server's other shared ones. The host writes an order with a number, the card's thread does it and writes the answer with the same number. Both are written aside and renamed, so
nobody reads half of one. One order at a time a card: the next goes out when the one before is answered. An order that raises is answered with why; one that is never answered stays open, and nobody takes that for a yes.

WHO DOES IT. A thread of the card's process, beside its rounds. But a call into the driver that comes back only when the CARD is empty (taking a registration or a mapping off) may not be made there: a kernel that was
launched ahead waits on the card for the next round's request, and with nobody asking anything the call would wait for ever. Such an order is done by the round loop's own thread, between two rounds, with nothing launched
ahead (:func:`due`, :func:`turn`), a step at a time: a generator has a step a round.

The files bear the server's name (:func:`server_of`): what an earlier one left is nobody's. Its process number alone is no name: in a container it is the same at every start, and the cards of the next server did the last
order of the one before, and took the new ones, which begin at 1 again, for done long ago."""
from __future__ import annotations

import contextlib
import fcntl
import inspect
import json
import logging
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)

MARK = "FORMHP-CARD-ORDERS"
LOOK_S = 0.02
#: s until the loops of cards that owe an answer are woken once more
WAKE_S = 0.05


def server_of(layout: Mapping[str, Any]) -> str:
    """This server and no other, by what every process of it has from the host (the layout of the experts' file in RAM)."""
    return f"{int(layout['host_pid'])}-{int(layout.get('born', 0)):x}"


def path_of(directory: str, server: Any, rank: int) -> str:
    return os.path.join(directory, f"formhp-card-{server}-{int(rank)}")


_FILES = re.compile(r"formhp-card-(\d+(?:-[0-9a-f]+)?)(?:-\d+\.(?:order|answer)(?:\.\d+\.\d+)?|\.lives)")
#: the file by which this server says that it is there: its lock is held for as long as this process lives
_LIVES: Dict[str, Any] = {}


def _over(path: str) -> bool:
    """Is the server gone that held this lock? One without the file is, too: it is made in front of the first order and goes last."""
    try:
        with open(path) as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        return True
    except OSError:                                          # (held; or nobody can say)
        return False
    return True


def move_in(directory: str, server: str) -> int:
    """The host, once, in front of its first order: what earlier servers have left here goes. -> how many files. Earlier is one whose process is gone. Its number does not say that, another process may have it by now, or this
    one: a lock does, and it is seen from every container. A server that is there keeps its files."""
    if server not in _LIVES:
        _LIVES[server] = f = open(os.path.join(directory, f"formhp-card-{server}.lives"), "w")
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    theirs: Dict[str, List[str]] = {}
    for name in os.listdir(directory):
        m = _FILES.fullmatch(name)
        if m is not None and m[1] != server:
            theirs.setdefault(m[1], []).append(name)
    n = 0
    for who, names in theirs.items():
        # (a number alone is the name of a server from before there were others: with the number of this process it can only be an earlier one)
        if _over(os.path.join(directory, f"formhp-card-{who}.lives")) if "-" in who else who == str(os.getpid()):
            for name in sorted(names, key=lambda x: x.endswith(".lives")):
                with contextlib.suppress(OSError):
                    os.unlink(os.path.join(directory, name))
                    n += 1
    return n


def _write(path: str, what: Mapping[str, Any]) -> None:
    aside = f"{path}.{os.getpid()}.{threading.get_ident()}"
    with open(aside, "w") as f:
        json.dump(what, f)
    os.replace(aside, path)


def _read(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else None
    except (OSError, ValueError):
        return None


class Orders:
    """The host's end. ``paths`` = {card's rank: :func:`path_of`}."""

    def __init__(self, paths: Mapping[int, str], wake: Callable[[], None] = lambda: None):
        #: ``wake()`` = the partner cards' loops look up (``formhp_peerwake.ring_ctrl``): one that sleeps between two rounds has its part to do
        self.paths, self.wake = {int(r): str(p) for r, p in paths.items()}, wake
        self.last = {r: 0 for r in self.paths}
        self.lock = threading.Lock()
        for p in self.paths.values():
            for end in (".order", ".answer"):
                if os.path.exists(p + end):
                    os.unlink(p + end)

    def send(self, rank: int, what: str, **more: Any) -> int:
        """-> its number. Raises while the one before is not answered."""
        with self.lock:
            n = self.last[int(rank)]
            if n and self.answer(rank, n) is None:
                raise RuntimeError(f"card {rank} has not answered order {n} yet")
            self.last[int(rank)] = n + 1
            _write(self.paths[int(rank)] + ".order", {"n": n + 1, "what": str(what), "more": more})
        self.wake()
        return n + 1

    def answer(self, rank: int, n: int) -> Optional[Dict[str, Any]]:
        """None = not yet; else {"ok", "why", "got"}."""
        a = _read(self.paths[int(rank)] + ".answer")
        return a if a is not None and int(a.get("n", 0)) == int(n) else None

    def all(self, ranks: Sequence[int], what: str, wait_s: float, sleep: Callable[[float], Any] = time.sleep, clock: Callable[[], float] = time.monotonic, **more: Any) -> Dict[int, Dict[str, Any]]:
        """The same order for several cards, one behind the other's back. -> {rank: answer}; who has said nothing by ``wait_s`` answers ``ok`` False here, with ``answered`` False: that is no refusal, his order stays
        open and he may still do it."""
        sent, out, end, again = {}, {}, clock() + float(wait_s), clock() + WAKE_S
        for r in ranks:
            try:
                sent[int(r)] = self.send(r, what, **more)
            except (RuntimeError, OSError) as exc:
                out[int(r)] = {"ok": False, "why": f"{exc}", "got": None, "answered": False}
        while len(out) < len(set(map(int, ranks))):
            for r, n in sent.items():
                if r not in out:
                    a = self.answer(r, n)
                    if a is not None:
                        out[r] = a
            if len(out) < len(set(map(int, ranks))):
                if clock() >= end:
                    for r in sent:
                        out.setdefault(r, {"ok": False, "why": f"no answer to {what!r} within {wait_s:.0f} s", "got": None, "answered": False})
                    break
                if clock() >= again:
                    self.wake()
                    again = clock() + WAKE_S
                sleep(LOOK_S / 4)
        return out

    def close(self) -> None:
        for p in self.paths.values():
            for end in (".order", ".answer"):
                try:
                    os.unlink(p + end)
                except OSError:
                    pass


class Hands:
    """A card's end: a thread that does what is asked. ``do`` = {what: call(**more) -> anything json takes}, done by this thread; ``between`` = the same for the round loop's (:meth:`turn`), where a call may be a generator,
    whose value is the answer; ``enter`` = once, on the thread (its card)."""

    def __init__(self, path: str, do: Mapping[str, Callable[..., Any]], enter: Callable[[], None] = lambda: None, between: Mapping[str, Callable[..., Any]] = {}):
        self.path, self.do, self.between, self.enter, self.done, self.stop = str(path), dict(do), dict(between), enter, 0, False
        self.thread: Optional[threading.Thread] = None
        self._seen = 0
        #: the order that waits for the round loop: (number, what, more), the generator once it has begun, and ms its steps have taken so far
        self.open: Optional[tuple] = None
        self._steps: Any = None
        self._ms = 0.0

    def look(self) -> bool:
        """-> was there one?"""
        if self.open is not None:
            return False
        try:
            t = os.stat(self.path + ".order").st_mtime_ns
        except OSError:
            return False
        o = _read(self.path + ".order") if t != self._seen or not self.done else None
        if o is None or int(o.get("n", 0)) <= self.done:
            self._seen = t if o is not None else 0
            return False
        n, what, t0 = int(o["n"]), str(o.get("what")), time.perf_counter()
        if what in self.between:
            self._seen, self._ms, self._steps = t, 0.0, None
            self.open = (n, what, o.get("more") or {})       # (the last word: the round loop looks at it)
            return True
        a: Dict[str, Any] = {"n": n, "ok": True, "why": "", "got": None}
        try:
            fn = self.do.get(what)
            if fn is None:
                raise KeyError(f"this card does not know the order {what!r}")
            a["got"] = fn(**(o.get("more") or {}))
        except Exception as exc:  # noqa: BLE001 -- it is the answer
            a["ok"], a["why"] = False, f"{type(exc).__name__}: {str(exc)[:300]}"
            logger.warning("%s %s: %s", MARK, what, a["why"])
        self._seen = t
        self._say(a, (time.perf_counter() - t0) * 1e3)
        return True

    def _say(self, a: Dict[str, Any], ms: float) -> None:
        a["ms"] = round(ms, 1)
        self.done = int(a["n"])
        _write(self.path + ".answer", a)

    def turn(self) -> bool:
        """The round loop's thread, between two rounds, nothing launched ahead: one step of what waits for it. -> is there more of it?"""
        o = self.open
        if o is None:
            return False
        n, what, more = o
        a, t0, over = {"n": n, "ok": True, "why": "", "got": None}, time.perf_counter(), True
        try:
            if self._steps is None:
                got = self.between[what](**more)
                if inspect.isgenerator(got):
                    self._steps = got
                else:
                    a["got"] = got
            if self._steps is not None:
                try:
                    next(self._steps)
                    over = False
                except StopIteration as end:
                    a["got"] = end.value
        except Exception as exc:  # noqa: BLE001 -- it is the answer
            a["ok"], a["why"] = False, f"{type(exc).__name__}: {str(exc)[:300]}"
            logger.warning("%s %s: %s", MARK, what, a["why"])
        self._ms += (time.perf_counter() - t0) * 1e3
        if over:
            self._steps = None
            self._say(a, self._ms)
            self.open = None
        return not over

    def start(self) -> "Hands":
        def run() -> None:
            self.enter()
            while not self.stop:
                try:
                    if self.look():
                        continue
                except Exception as exc:  # noqa: BLE001 -- the thread stays: an order without an answer is one nobody takes for done
                    logger.warning("%s %s: %s", MARK, type(exc).__name__, exc)
                time.sleep(LOOK_S)

        self.thread = threading.Thread(target=run, name="formhp-card-orders", daemon=True)
        self.thread.start()
        return self


#: this process's end, one a server
HERE: Dict[str, Any] = {}


def serve(share: Any, rank: int, do: Mapping[str, Callable[..., Any]], device: Any, between: Mapping[str, Callable[..., Any]] = {}) -> Optional[Hands]:
    """A partner card's process, once it has mapped the experts' file: its thread stands by, if the file has areas for cards that leave (FORMHP-LATER-ROWS)."""
    if not share.layout.get("later"):
        return None
    if HERE.get("hands") is None:
        def enter() -> None:
            if device is not None and getattr(device, "type", "") == "cuda":
                import torch

                torch.cuda.set_device(device)
            try:
                from flliper.srt.formhp_bg_pin import safe_pin_background_thread

                safe_pin_background_thread("formhp-card-orders")
            except Exception:  # noqa: BLE001 -- on any core, then
                pass

        HERE["hands"] = Hands(path_of(directory(), server_of(share.layout), rank), do, enter, between).start()
        logger.info("%s card %d stands by for %s", MARK, int(rank), ", ".join(sorted([*do, *between])) or "orders to come")
    return HERE["hands"]


def add(do: Mapping[str, Callable[..., Any]] = {}, between: Mapping[str, Callable[..., Any]] = {}) -> None:
    """More that this card's process can do (its mappings, its arena). Nothing where no thread stands by."""
    h = HERE.get("hands")
    if h is not None:
        h.do, h.between = {**h.do, **do}, {**h.between, **between}


def due() -> bool:
    """Does an order wait for the round loop? One look at a field: asked at every boundary."""
    h = HERE.get("hands")
    return h is not None and h.open is not None


def turn() -> bool:
    """:meth:`Hands.turn` of this process's end; False = nothing waits (any more)."""
    h = HERE.get("hands")
    return h is not None and h.turn()


def directory() -> str:
    return os.environ.get("FLLIPER_FORMHP_SHM_DIR", "").strip() or "/dev/shm"
