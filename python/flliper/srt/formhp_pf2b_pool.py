# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-layerbound-1121 (4): the HOST side of a raw fill -- a burst of form records onto one card's lane, followed to its end.

A layer-bound PF2b episode places the experts of a stage card's own layers on that card at the episode's begin
and puts the rows' own experts back at its end. Both are the same act: many records, one card, as fast as the ring and the card's link give them.
:class:`RawFill` is that act on the heat exchange's own parts: the shared form ring
(``FormStore.ready_or_prefetch`` / ``lease`` / ``hold``), the card's lane (``formhp_bufswap_lanes.LaneBoard.post``, its done board) and the card's
loader (``formhp_bufswap_peer``: ``RING_MARLIN_RAW`` lands the record into the row and books nothing).

What it adds to them is only the pacing of a BURST: the heat exchange posts a few loads per decode boundary; a fill posts thousands. It keeps at most
``window`` records asked-but-unanswered (the ring holds a few thousand records and every leased one is pinned there until its card answered), never
posts beyond the lane's free command slots, never reads a file on the calling thread (a record that is not in the ring is read in the background and
taken at a later :meth:`RawFill.pump`), and names every record that could not land.

``pump()`` never blocks; ``wait()`` is for a caller that has nothing else to do (the episode's begin and end, the probe). The numbers it reports
(``wall_ms`` from the first post to the last answer, ``gib_s``) are what the switch-over costs in seconds: from which length on it pays is to be measured.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from flliper.srt.layers.moe import formhp_bufswap_lanes as LN

MARK = "FORMHP-PF2B-LAYERBOUND"
WAIT, POSTED, DONE, FAILED = "wait", "posted", "done", "failed"


@dataclasses.dataclass
class FillItem:
    src_layer: int
    src_expert: int
    dst_layer: int
    dst_row: int
    seq: int = -1
    state: str = WAIT
    why: str = ""


class RawFill:
    """One burst onto the lane of ``seat``. ``store`` = the form ring of the card's format; ``ring_id`` the lane's ring word for it (a raw landing:
    ``LN.RING_MARLIN_RAW``); ``window`` = records asked of the ring and not yet answered by the card; ``gid`` the group word of the commands (log only)."""

    def __init__(self, board: Any, seat: int, store: Any, *, ring_id: int = LN.RING_MARLIN_RAW, window: int = 256, gid: int = 0,
                 clock: Callable[[], float] = time.perf_counter, direct: bool = False, ahead: int = 64):
        self.board, self.seat, self.store, self.ring_id = board, int(seat), store, int(ring_id)
        self.window, self.gid, self.clock = max(1, int(window)), int(gid), clock
        #: formhp-pf2b-layerbound-1121 (14), ``direct``: the caller has nothing else to do (an episode's placement / put-back on a blocked scheduler thread) -- a
        #: record that is not in the ring is READ by this thread's lease (0.86 ms per record measured, formhp-xchg-ringwait-1120) while the ring's background
        #: readers read ``ahead`` records in front of it, instead of asked-and-skipped. Device Z1B40, polled: 3367 records in 31.5 s = 0.28 GiB/s per card,
        #: ring_waits 501 032 in 2106 pumps -- the poll loop held the interpreter while four reader threads waited for it.
        self.direct, self.ahead = bool(direct), max(0, int(ahead))
        self._ahead_at = 0
        self.items: List[FillItem] = []
        self._next = 0                                   # every item before it has left WAIT
        self._open: List[FillItem] = []                  # posted, not answered
        self.t_first: Optional[float] = None
        self.t_last: Optional[float] = None
        self.stats: Dict[str, int] = {"posted": 0, "done": 0, "failed": 0, "ring_waits": 0, "lane_full": 0, "pumps": 0, "bytes": 0}

    def submit(self, items: Sequence[Tuple[int, int, int, int]]) -> int:
        """``(src_layer, src_expert, dst_layer, dst_row)`` per record: the record of (src_layer, src_expert) into row ``dst_row`` of the arena of
        ``dst_layer``. Order = posting order (the hottest first, when the caller cares). -> items queued."""
        for sl, se, dl, dr in items:
            self.items.append(FillItem(int(sl), int(se), int(dl), int(dr)))
        return len(self.items)

    # -- one step ---------------------------------------------------------------------------------------------------------------------------------
    def _collect(self) -> None:
        keep: List[FillItem] = []
        for it in self._open:
            st, aux = self.board.status(self.seat, it.seq)
            if st == LN.PENDING:
                keep.append(it)
                continue
            if st == LN.DONE:
                it.state = DONE
                self.stats["done"] += 1
            else:
                it.state, it.why = FAILED, f"the card answered FAIL (aux {int(aux)})" if st == LN.FAIL else "what the card answered is not kept"
                self.stats["failed"] += 1
            self.t_last = self.clock()
        self._open = keep

    def pump(self) -> bool:
        """Answers read, the next records posted as far as the window, the lane and the ring allow. Never blocks. -> True when every item is answered."""
        self.stats["pumps"] += 1
        self._collect()
        budget = self.window - len(self._open)
        free = int(self.board.free_slots(self.seat))
        if budget > 0 and free <= 0 and self._next < len(self.items):
            self.stats["lane_full"] += 1
        budget = min(budget, free)
        i, asked = self._next, 0
        while budget > 0 and i < len(self.items) and asked < self.window:
            it = self.items[i]
            i += 1
            if it.state != WAIT:
                continue
            asked += 1
            key = (it.src_layer, it.src_expert)
            if self.direct:
                if self.ahead and i >= self._ahead_at:
                    pre = getattr(self.store, "prefetch", None)
                    if callable(pre):
                        nxt = [(x.src_layer, x.src_expert) for x in self.items[i: i + self.ahead] if x.state == WAIT]
                        try:
                            pre(nxt, limit=len(nxt))
                        except Exception:  # noqa: BLE001 -- a hint: the lease below reads what the readers did not
                            pass
                    self._ahead_at = i + max(1, self.ahead // 2)
            else:
                rdy = getattr(self.store, "ready_or_prefetch", None)      # (a ring without the background read: its lease reads, as the exchange's does)
                if rdy is not None and not rdy([key]):
                    self.stats["ring_waits"] += 1            # its background read runs: taken at a later pump, the records behind it go on
                    continue
            try:
                got = self.store.lease([key])[0]
            except LookupError:
                # nemochonk-1220 (r1): formhp_formstore.RingFull -- every slot of a small ring is held; this item waits for a later pump
                self.stats["ring_waits"] += 1
                continue
            if got is None:
                it.state, it.why = FAILED, "the form ring has no readable record of it"
                self.stats["failed"] += 1
                self.t_last = self.clock()
                continue
            off, nb = got
            it.seq = int(self.board.post(self.seat, [(it.dst_layer, it.src_expert, it.dst_row, self.ring_id, int(off), int(nb), self.gid)])[0])
            self.store.hold(it.src_layer, it.src_expert, LN.RemoteHold(self.board, self.seat, it.seq))
            it.state = POSTED
            self._open.append(it)
            self.stats["posted"] += 1
            self.stats["bytes"] += int(nb)
            if self.t_first is None:
                self.t_first = self.clock()
            budget -= 1
        while self._next < len(self.items) and self.items[self._next].state != WAIT:
            self._next += 1
        return self.finished()

    def finished(self) -> bool:
        return self._next >= len(self.items) and not self._open

    def wait(self, timeout_s: float, step: Optional[Callable[[], Any]] = None, pause_s: float = 0.0005) -> Dict[str, Any]:
        """Pump until every item is answered or ``timeout_s`` passed. ``step`` (tests, a single-process probe): called after each pump -- the card's
        own boundary. -> :meth:`result` (``timed_out`` set when the deadline ended it; the open commands stay on the lane and are answered there)."""
        t0 = self.clock()
        timed_out = False
        while not self.pump():
            if step is not None:
                step()
            if self.clock() - t0 > float(timeout_s):
                timed_out = True
                break
            if pause_s and step is None:
                time.sleep(float(pause_s))
        out = self.result()
        out["timed_out"] = timed_out
        return out

    # -- the report -------------------------------------------------------------------------------------------------------------------------------
    def failures(self, limit: int = 8) -> List[str]:
        return [f"({it.src_layer}, {it.src_expert}) -> layer {it.dst_layer} row {it.dst_row}: {it.why}" for it in self.items if it.state == FAILED][: int(limit)]

    def result(self) -> Dict[str, Any]:
        s = self.stats
        wall = (self.t_last - self.t_first) * 1e3 if self.t_first is not None and self.t_last is not None and self.t_last > self.t_first else 0.0
        done_bytes = (s["bytes"] // s["posted"]) * s["done"] if s["posted"] else 0
        return {"n": len(self.items), "posted": s["posted"], "done": s["done"], "failed": s["failed"], "open": len(self._open),
                "waiting": sum(1 for it in self.items if it.state == WAIT), "mib": done_bytes / float(1 << 20), "wall_ms": wall,
                "gib_s": (done_bytes / float(1 << 30)) / (wall / 1e3) if wall > 0 else 0.0, "ring_waits": s["ring_waits"],
                "lane_full": s["lane_full"], "pumps": s["pumps"]}

    def line(self, what: str, card: Any) -> str:
        r = self.result()
        bad = self.failures(3)
        return (f"{MARK} {what} card={card} seat={self.seat} rows={r['n']} done={r['done']} failed={r['failed']} open={r['open']} waiting={r['waiting']} "
                f"mib={r['mib']:.1f} wall_ms={r['wall_ms']:.1f} gib_s={r['gib_s']:.2f} ring_waits={r['ring_waits']} lane_full={r['lane_full']} "
                f"pumps={r['pumps']} window={self.window}" + (f" first_failures={bad}" if bad else ""))
