# SPDX-License-Identifier: Apache-2.0
"""USER-RESERVE: how much of a card other programs hold, and what of the user's reserve therefore still has to stay free.

The reserve is the memory of a card that the user keeps for other programs (``--rank-user-reserve-mib``, ``FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD``): the server lives as if it did not exist. It compares what
the driver says is FREE with the reserve and a line of its own, and what another program has taken is no longer free. A game that took 500 MiB of a reserve of 640 therefore cost the server 500 MiB more: it kept 640
free beside the game, although the reserve is there for the game. So:

    another program holds nothing             the whole reserve stays free
    it holds as much as the reserve, or less  the rest of the reserve stays free: nothing changes for the server
    it holds more                             nothing of the reserve is left, and the server makes room for the part above it alone, for as long as it is held

:func:`left` is that rest. It belongs wherever a reserve is held against the driver's free bytes. A sum that starts from the whole card (total - booked - reserve) knows nothing of other programs and keeps the
whole reserve.

WHAT IS ANOTHER PROGRAM'S. What is in use on the card less what our processes hold there. Ours are this process and whoever runs in the same cgroup (a container's processes, or those of one service or login);
NVML names them with their bytes. It need not name the others: in a container with process numbers of its own it may leave them out, and of a program that draws it may not know the bytes. A little is nobody's, what the
driver spends on a process beside its memory: 14 to 304 MiB seen on two kinds of cards, growing with the mappings. So up to :data:`NOBODYS` nobody else is there, and beyond it others hold what is more than the last such rest.
A program that begins brings a context of some hundred MiB at once. Two looks have to agree: the server maps memory between two questions to the driver.
Where the driver names not even ours (another driver, no NVML) nobody can tell: 0 then, the reserve stays free as a whole, and the log says so once.

COST. With a reserve a thread asks NVML five times a second (calls that touch no CUDA context and open nothing), and whoever wants the figure reads it from a dict. Without one it sleeps until somebody sees memory go that he did
not take (:func:`nudge`), looks twice, and goes on every :data:`KNOWN_S` seconds for as long as another program is there."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)
MARK = "USER-RESERVE"
MIB = 1 << 20
#: s between two looks; between two while nobody of ours is named
EVERY_S, UNKNOWN_S = 0.2, 2.0
#: .. until the second look at something new; and, where no reserve is set, while another program is there
CONFIRM_S, KNOWN_S = 0.05, 1.5
#: what others hold counts in steps of this, rounded down: a game's memory moves by a few MiB all the time
STEP = 32 * MIB
#: up to so much of a card in use that no process of ours is named with is the driver's own
NOBODYS = 384 * MIB
#: a change of so much is a line in the log, one in so many seconds; nobody of ours named for so long is a warning
SAY_BYTES, SAY_S, WARN_S = 256 * MIB, 10.0, 60.0
#: s the last figure stands when the driver does not name ours for a moment; between two questions which card is this process's while nobody knows
KEEP_S, AGAIN_S = 5.0, 2.0


def _cgroup(pid: Any) -> Optional[str]:
    try:
        with open(f"/proc/{pid}/cgroup") as fh:
            return fh.read()
    except OSError:
        return None


#: NVML, opened once and never closed: its opening reads the environment, and whoever changes that in another thread at this moment ends the process (getenv beside setenv). A look opens nothing
_NVML: Dict[str, Any] = {"nv": None, "cards": {}}
_NVML_LOCK = threading.Lock()


def _card(uuid: str) -> Tuple[Any, Any]:
    with _NVML_LOCK:
        if _NVML["nv"] is None:
            from flliper.srt.registry.nvml import _pynvml

            nv = _pynvml()
            nv.nvmlInit()
            _NVML["nv"] = nv
        if uuid not in _NVML["cards"]:
            _NVML["cards"][uuid] = _NVML["nv"].nvmlDeviceGetHandleByUUID(uuid)
        return _NVML["nv"], _NVML["cards"][uuid]


def ask_driver(uuid: str) -> Tuple[List[Tuple[int, Optional[int], str]], Optional[int]]:
    """-> ([(pid, its bytes, "draws" or "computes")], what processes hold on the card without the driver's carve-out; None = this driver does not say it apart)."""
    from flliper.srt.registry.nvml import _memory_fields

    nv, card = _card(uuid)
    found: Dict[int, Optional[int]] = {}
    draws = set()
    for kind in ("Compute", "Graphics"):
        for proc in (getattr(nv, f"nvmlDeviceGet{kind}RunningProcesses_v3", None) or getattr(nv, f"nvmlDeviceGet{kind}RunningProcesses"))(card):
            pid, used = int(proc.pid), getattr(proc, "usedGpuMemory", None)
            found[pid] = found.get(pid) if used is None else max(int(used), found.get(pid) or 0)
            if kind == "Graphics":
                draws.add(pid)
    return [(pid, n, "draws" if pid in draws else "computes") for pid, n in found.items()], _memory_fields(nv, card).tenant_used_bytes


def look(uuid: str, ask: Callable[[str], Tuple[List[Tuple[int, Optional[int], str]], Optional[int]]] = ask_driver, group: Callable[[Any], Optional[str]] = _cgroup) -> Optional[Tuple[int, int, str]]:
    """-> (bytes in use that are not ours, those of them NVML names somebody with, who the largest of these is); None = nobody of ours is named there."""
    mine, (them, used) = group("self"), ask(uuid)
    ours = {pid for pid, _n, _who in them if pid == os.getpid() or (mine is not None and group(pid) == mine)}
    if not ours:
        return None
    others = [(int(n or 0), f"{who} (pid {pid})") for pid, n, who in them if pid not in ours]
    named = sum(n for n, _w in others)
    return max(named, 0 if used is None else int(used) - sum(int(n or 0) for pid, n, _who in them if pid in ours)), named, max(others)[1] if others else ""


class Watch:
    """One card. :attr:`held` is what everybody reads."""

    def __init__(self, uuid: str, ask: Callable[[str], Optional[Tuple[int, int, str]]] = look, clock: Callable[[], float] = time.monotonic):
        self.uuid, self.ask, self.clock = uuid, ask, clock
        self.held, self.known, self.since = 0, False, clock()
        self.said, self.said_t, self.warned = 0, float("-inf"), False
        self.reserve = 0                                         # the largest reserve anybody asked with, for the log
        self.wake = threading.Event()
        self.top, self.grew_t = 0, float("-inf")                 # the most they held, and when that last became more: a program that is still loading
        self.rest, self.before = NOBODYS, 0                      # nobody's, as last seen while nobody else was there; what the look before this one said

    def step(self) -> Optional[float]:
        """One look. -> s until the next one; None = nobody is there and nobody asks: the next :func:`nudge`"""
        try:
            got = self.ask(self.uuid)
        except Exception as exc:  # noqa: BLE001 -- no NVML, no such card: the reserve stays free as a whole
            got, why = None, f"{type(exc).__name__}: {exc}"
        else:
            why = "the driver names no process of this server on the card; a container needs --pid host for that"
        now = self.clock()
        if got is None:
            if self.known and now - self.since < KEEP_S:
                return EVERY_S
            self.held, self.known = 0, False
            if self.reserve <= 0:
                return None
            if not self.warned and now - self.since >= WARN_S:
                self.warned = True
                logger.warning("%s what other programs hold on card %s cannot be told (%s): the whole reserve stays free beside them", MARK, self.uuid, why)
            return UNKNOWN_S
        strange, named, who = got
        if strange - named <= NOBODYS:
            self.rest = max(0, strange - named)
        says = max(named, strange - self.rest) // STEP * STEP
        self.held, self.before = min(says, self.before) if self.known else says, says
        self.known, self.since = True, now
        if self.held >= self.top + 2 * STEP:
            self.top, self.grew_t = self.held, now
        elif self.held < self.top // 2:
            self.top = self.held                                 # (it has gone, or most of it: what comes now is growth again)
        if abs(self.held - self.said) >= SAY_BYTES and now - self.said_t >= SAY_S:
            self.said, self.said_t = self.held, now
            over = self.held - self.reserve
            logger.info("%s other programs hold %d MiB of card %s%s: of the reserve of %d MiB %d stay free%s", MARK, self.held // MIB, self.uuid, f", the largest is {who}" if who else "", self.reserve // MIB,
                        max(0, -over) // MIB, f", and the server makes room for {over // MIB} MiB above it" if over > 0 else "")
        if says > self.held:
            return CONFIRM_S
        return EVERY_S if self.reserve > 0 else KNOWN_S if self.held > 0 else None

    def run(self) -> None:
        while True:
            wait = self.step()
            self.wake.wait(wait)
            self.wake.clear()


_WATCH: Dict[str, Watch] = {}
_LOCK = threading.Lock()
#: somebody's first look is under way
_FIRST = threading.Event()
_OWN: Dict[str, Any] = {}


def _own_card() -> Optional[str]:
    """This process's card. Asked too early nobody knows it yet: asked again then, not remembered as none."""
    if _OWN.get("uuid"):
        return _OWN["uuid"]
    now = time.monotonic()
    if now < _OWN.get("again", float("-inf")):
        return None
    try:
        from flliper.srt.registry.nvml import current_device_uuid

        _OWN["uuid"] = current_device_uuid() or None
    except Exception:  # noqa: BLE001 -- no card, no NVML
        _OWN["uuid"] = None
    _OWN["again"] = now + AGAIN_S
    return _OWN["uuid"]


def held(uuid: Optional[str] = None, reserve: int = 0) -> int:
    """The bytes other programs hold on that card (None = this process's own), as last seen. The first question looks itself and starts the thread."""
    card = uuid or _own_card()
    if not card:
        return 0
    w = _WATCH.get(card)
    if w is None:
        with _LOCK:
            w = _WATCH.get(card)
            if w is None:
                w = Watch(card)
                w.reserve = int(reserve)
                w.step()
                _WATCH[card] = w
                threading.Thread(target=w.run, name="user-reserve", daemon=True).start()
    w.reserve = max(w.reserve, int(reserve))
    return w.held


def known(uuid: Optional[str] = None) -> int:
    """The same without asking anybody: what the last look said, 0 where nobody has looked."""
    w = _WATCH.get(uuid or _OWN.get("uuid") or "")
    return 0 if w is None else w.held


def growing(seconds: float, uuid: Optional[str] = None) -> bool:
    """Has what they hold there become more than it ever was, within the last so many seconds? Asks nobody."""
    w = _WATCH.get(uuid or _OWN.get("uuid") or "")
    return w is not None and w.held > 0 and w.clock() - w.grew_t <= float(seconds)


def nudge(uuid: Optional[str] = None) -> None:
    """Memory of the card is gone, or back, that the asker did not take or give: look who it is, now. The asker waits for nothing: which card is his and the first look are a thread's."""
    w = _WATCH.get(uuid or _OWN.get("uuid") or "")
    if w is not None:
        w.wake.set()
    elif not _FIRST.is_set():
        _FIRST.set()

        def first() -> None:
            try:
                held(uuid)
            finally:
                _FIRST.clear()

        threading.Thread(target=first, name="user-reserve-first", daemon=True).start()


def left(reserve: int, uuid: Optional[str] = None) -> int:
    """What of a reserve of so many bytes has to stay free now, beside what other programs hold already."""
    reserve = int(reserve)
    return 0 if reserve <= 0 else max(0, reserve - held(uuid, reserve))


def forget() -> None:
    """For the tests."""
    _WATCH.clear()
    _OWN.clear()
