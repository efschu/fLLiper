# SPDX-License-Identifier: Apache-2.0
"""FORMHP-LEND-CLOCK: where the time of a give-back goes while a prompt waits for it, and where that of the pages goes that the 5090's lent rows get back behind it.

WHY. Before a prompt is read, the 5090's lent expert rows go back (formhp_lend_rows): their experts are switched onto the rows that hold their second copy, then the rows' pages are unmapped. On DeepSeek-V4.1
that was 4 to 10 % of the time to the first token, a good third of it in front of the unmap -- and the line said nothing but two sums. Whether this process works there, waits for the others to take a record,
or stands behind copies and switches of the exchange decides what can be done about it.

WHAT. From the first look that finds levels to give back to the first page unmapped, every moment belongs to one name:

  own work   ``trim``    levels the page thread had made ready and nobody used yet are unmapped
             ``launch``  the look itself: who sits above the cut (books and tables), the switch handed to the driver
             ``switch``  the driver's steps in which this give-back's switch went through (tables, live map, the record)
             ``others``  the driver's steps in which other switches of the exchange went through; with their number
             ``scan``    what this thread computed in the driver's other steps: the exchange looks for its next moves
  waits      ``thread``  the page thread ends the level it is backing
             ``acks``    the driver's next record cannot go out: another process has not taken the one before
             ``copies``  a move or a copy into the rows that go has not landed
             ``rounds``  a round on the card may still read what the switch changes
             ``driver``  the driver does nothing and names none of these
  beside     ``prompt``  the scheduler's own work between two looks (it plans the prompt; FORMHP-PFGAP takes that apart), and rounds that still ran

The driver says it itself: ``jobs_done`` and the counters of what holds a step back (``skips``). A step in which a switch went through is work as a whole. Of any other step what this thread computed is ``scan``,
the rest and the nap behind every step belong to what holds the driver. The switch may also go through beside the prompt's planning: the driver's own book of it (formhp_reloc_ev) stands behind the names.

THE WAY BACK (:func:`fill_text`, behind "rows backed ... by the page thread" in the GROW line of an order's last level). A page that is backed again took DeepSeek-V4.1's page thread 0.33 to 0.45 ms, three
times what it takes to give it up. The arena times the driver's calls one by one (``KvVmmArena.span_ms``): ``unsink`` = the replacement page leaves, ``create`` = cuMemCreate, ``probe`` = the look at the free
memory in front of it, ``map``, ``access`` = cuMemSetAccess; ``zero`` = the order to zero the page. Waits: ``card`` = until it is zeroed, with the number of waits, ``lock`` = for the arena's and the ledger's, ``start`` = until the thread
began. ``books`` is the rest. What the thread itself ran is less than all of that by the time it stood in the driver or for the interpreter.

Instruments: they change nothing."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

OWN = ("trim", "launch", "switch", "others", "scan")
WAITS = ("thread", "acks", "copies", "rounds", "driver")
#: the four driver calls a page takes, and what stands beside them (``VmmLendArena.last_back``)
UNMAP = ("unmap", "cover", "access", "release", "card", "thread", "books")
#: a page that is backed: the work and the waits (``VmmLendArena._fill_parts``)
FILL, FILL_WAITS = ("unsink", "create", "probe", "map", "access", "zero", "books"), ("card", "lock", "start")


def fill_text(parts: Optional[Dict[str, float]]) -> str:
    """What the page thread's order took (ms), "" where nobody measured it."""
    if not parts:
        return ""
    return (f" | the pages: n={int(parts['pages'])} " + " ".join(f"{k}={parts[k]:.1f}" for k in FILL) + "; waits " + " ".join(f"{k}={parts[k]:.1f}" + (f"({int(parts['times'])})" if k == "card" else "") for k in FILL_WAITS)
            + f"; the thread itself ran {parts['ran']:.1f}")


def _held(drv: Any, stats: Dict[str, float]) -> Tuple[int, int, int]:
    """So far: steps held by a record not taken, steps held by a round, looks held by a move or a copy."""
    sk = getattr(drv, "skips", None)
    sk = sk if isinstance(sk, dict) else {}
    return (int(sk.get("publish_busy", 0)), int(sk.get("edit_readers", 0)) + int(sk.get("edit_card", 0)), int(stats.get("back_waits_for_job", 0)) + int(stats.get("back_waits_for_copy", 0)))


def _through(drv: Any) -> int:
    return int(getattr(drv, "jobs_done", 0) or 0)


class BackClock:
    """ONE give-back. :meth:`to` names the moments that come; :meth:`text` is the line's part; :meth:`clear` ends it."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.t: Optional[float] = None
        self.name = ""
        self.ms: Dict[str, float] = {}
        self.n_others = 0
        self.held: Optional[Tuple[int, int, int]] = None
        #: the give-back's own switch in the driver's book: parts, ms open, ms of work in it, ms until the others had taken the record before it
        self.job: List[float] = [0, 0.0, 0.0, 0.0]

    @property
    def runs(self) -> bool:
        return self.t is not None

    def to(self, name: str) -> None:
        """What comes next belongs to ``name``; what came until now to the name before."""
        now = time.perf_counter()
        if self.t is not None:
            self.ms[self.name] = self.ms.get(self.name, 0.0) + (now - self.t) * 1e3
        self.t, self.name = now, str(name)

    def stop(self) -> None:
        """Nothing that comes next belongs to it; the sums stay."""
        if self.t is not None:
            self.to("")
            self.t = None

    def look(self, lend: Any, drv: Any) -> None:
        self.to("launch")
        self.held = _held(drv, lend.stats)

    def step(self, lend: Any, drv: Any, poll: Callable[[], Any]) -> None:
        """The driver moves (``poll``). ``lend.back_job`` = the give-back's own switch, the driver may even send it in this very step; it is through when the driver's open job is another one, or none."""
        a, n = self.held or _held(drv, lend.stats), _through(drv)
        self.to("driver")
        cpu = time.thread_time()
        poll()
        cpu = (time.thread_time() - cpu) * 1e3
        b, n = _held(drv, lend.stats), _through(drv) - n
        held = "acks" if b[0] > a[0] else "rounds" if b[1] > a[1] else "copies" if b[2] > a[2] else "driver"
        if n > 0:
            mine = lend.back_job is not None and int(getattr(getattr(drv, "job", None), "id", -1)) != int(lend.back_job)
            self.name = "switch" if mine else "others"
            self.n_others += n - (1 if mine else 0)
        else:
            cpu = min(cpu, (time.perf_counter() - self.t) * 1e3)
            self.name = held
            self.ms["scan"] = self.ms.get("scan", 0.0) + cpu
            self.ms[held] = self.ms.get(held, 0.0) - cpu
        self.to(held)

    def switched(self, drv: Any, job: int) -> None:
        """The give-back's switch ``job`` has ended: what the driver's book says of it."""
        try:
            for r in reversed(drv._rev.done):
                if int(r["id"]) == int(job):
                    acks = sum(w[0] + w[1] for k, w in r["waits"].items() if k.startswith("ack_")) * 1e3
                    self.job = [a + b for a, b in zip(self.job, (1, r["wall_ms"], r["work_ms"], acks))]
                    return
        except Exception:  # noqa: BLE001 -- no book of it: the names stand alone
            pass

    def before_ms(self) -> float:
        return sum(self.ms.values())

    def text(self, back: Optional[Dict[str, float]] = None) -> str:
        """``before the unmap ...`` and ``the unmap ...`` in ms; ``back`` = the unmap taken apart (``VmmLendArena.last_back``), left out where the rows lie on another arena."""
        out, ms = "", self.ms
        if ms:
            own = " ".join(f"{k}={ms.get(k, 0.0):.1f}" + (f"({self.n_others})" if k == "others" else "") for k in OWN)
            out = f" | before the unmap {self.before_ms():.1f} ms: own work {own}; waits {' '.join(f'{k}={ms.get(k, 0.0):.1f}' for k in WAITS)}; beside it prompt={ms.get('prompt', 0.0):.1f}"
            if self.job[0]:
                out += f"; its switch in {int(self.job[0])} part(s): open={self.job[1]:.1f} work={self.job[2]:.1f} acks={self.job[3]:.1f}"
        if back:
            out += f" | the unmap: pages={int(back.get('pages', 0))} " + " ".join(f"{k}={back[k]:.1f}" for k in UNMAP if k in back)
        return out
