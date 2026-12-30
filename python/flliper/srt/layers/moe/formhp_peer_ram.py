# SPDX-License-Identifier: Apache-2.0
"""What a partner card copies between its rows and the host's RAM, without its rounds standing behind it.

WHY. A card's loads are made under the lock that keeps them apart from the records of a switch (``formhp_bufswap_peer._PEER_LOCK``), and the thread of its rounds takes the same lock at every boundary. Memory
that a process did not register the driver takes through a buffer of its own: inside the call, and only once the card has done all that was queued in front of it (``formhp_peer_cold.FAR_STAND_MS``). The V100s
register none of the experts' RAM (``FLLIPER_FORMHP_COLD_PIN_V100=0``), a 3080 not the last rows of every layer (``FLLIPER_FORMHP_COLD_PAGED_GIB``). A look at the lane makes up to eight such copies, some 4 ms
each for an expert of 11 MB and more where the card is busy, and the card's next round waited for the lock.

HOW. Into the card a lane thread of the swap engine takes the row through its page-locked ring (``formhp_swap_engine.submit_async(staged=True)``, the way of a wide pass): the loader's thread orders it and goes
on. No more than the ring holds is on the link in front of anybody else. Out of the card it goes into one of a few page-locked rows of this process, which the card writes by itself, and a thread of ours carries
it on into the RAM. Rows that are registered go as before, and so does everything where the engine is off or refuses.

A copy is an event of the lane (``query``): over, whatever became of it. What came to nothing is said when the lane books it (:meth:`Ram.settle`), and the lane answers FAIL.

``FLLIPER_FORMHP_PEER_RAM_LANE`` (read at every copy, also in the switch file) = 1; 0 (default) = the driver's own buffer, inside the call, as before: on DeepSeek-V4.1 a whole answer took longer with it."""

from __future__ import annotations

import bisect
import ctypes
import logging
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Deque, Dict, Iterable, List, Mapping, Optional, Tuple

import torch

from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_card_push as PUSH

logger = logging.getLogger(__name__)
MARK = "FORMHP-PEER-RAM"
ENV = "FLLIPER_FORMHP_PEER_RAM_LANE"
#: page-locked rows a card's experts go through on their way out: one that the card writes, one that is carried on, and two for the next ones
OUT_ROWS = 4


def on() -> bool:
    return str(os.environ.get(ENV, "0") or "0").strip().lower() not in ("0", "false", "off", "no")


_CARRIER: Dict[str, Any] = {"pool": None}


def _carrier() -> ThreadPoolExecutor:
    if _CARRIER["pool"] is None:
        def pin() -> None:
            try:
                from flliper.srt import formhp_bg_pin as bp

                bp.safe_pin_background_thread("formhp-ram-out")        # (never on a core of the CPU's experts)
            except Exception:  # noqa: BLE001
                pass

        _CARRIER["pool"] = ThreadPoolExecutor(1, thread_name_prefix="formhp-ram-out", initializer=pin)
    return _CARRIER["pool"]


def _parts(fields: Mapping[str, Any], layer: int, gu: Any, down: Any) -> List[Tuple[Any, int, int]]:
    """[(the card's field as bytes, the address of its place in the CPU row, bytes)]."""
    from flliper.srt import formhp_expert_format as ef

    out = []
    at_of = {"gu": int(gu.data_ptr()), "down": int(down.data_ptr())}
    for f, (part, at, nb) in ef.current().ops.cpu_row_fields(int(layer)).items():
        t = fields[f].reshape(-1).view(torch.uint8)
        if int(t.numel()) != int(nb):
            raise ValueError(f"layer {layer} field {f}: {int(t.numel())} B on the card, {nb} B in the CPU row")
        out.append((t, at_of[part] + int(at), int(nb)))
    return out


class Row:
    """Row ``row`` of an arena block, field by field."""

    def __init__(self, block: Any, row: int):
        self.block, self.row = block, int(row)

    def __getitem__(self, f: str) -> Any:
        return getattr(self.block, f)[self.row]


class _In:
    """RAM -> card, a job of the engine's lane."""

    def __init__(self, handle: int):
        self.handle: Optional[int] = int(handle)
        self.why = ""

    def through(self) -> bool:
        """Comes back when nothing is written into the row for this copy any more. -> his bytes are there."""
        from flliper.srt.layers.moe import formhp_swap_engine as se

        return se.async_wait(self.handle) if self.handle is not None else not self.why

    def query(self) -> bool:
        from flliper.srt.layers.moe import formhp_swap_engine as se

        if self.handle is None:
            return True
        r = se.async_done(self.handle)
        if r is None:
            return False
        if r is False:
            se.async_wait(self.handle)                                 # (what of it had begun is through: the row can be somebody else's)
            self.why = "the engine's lane could not bring the expert out of the RAM"
        se.async_release(self.handle)
        self.handle = None
        return True


class _Out:
    """Card -> page-locked row -> RAM."""

    def __init__(self, ram: "Ram", parts: List[Tuple[Any, int, int]], stream: Any, still: Optional[Callable[[], bool]] = None, reads: Optional[Callable[[Any], None]] = None):
        self.ram, self.parts, self.stream, self.still, self.reads = ram, parts, stream, still, reads
        self.row: Optional[int] = None
        self.ev: Any = None
        self.fut: Any = None
        self.over, self.lost, self.why = False, False, ""

    def begin(self, row: int) -> None:
        """The card writes page-locked row ``row``."""
        if self.still is not None and not self.still():                # (he stood in the line until now: the row's memory may be gone with him)
            self._end("the expert left his row before a page-locked one was free")
            self.ram.give(row)
            return
        self.row, at = row, 0
        to = self.ram.rows[row]
        with torch.cuda.stream(self.stream):
            try:
                for t, _addr, nb in self.parts:
                    to[at:at + nb].copy_(t, non_blocking=True)
                    at += nb
                self.ev = torch.cuda.Event()
                self.ev.record(self.stream)
                if self.reads is not None:
                    self.reads(self.ev)
            except Exception as exc:  # noqa: BLE001 -- said when the lane books it
                self._end(f"{type(exc).__name__}: {str(exc)[:200]}")
                try:
                    LN.wait_through(self.stream, "an expert out of the card into a page-locked row")
                except LN.NotThrough:                                  # (nobody can say when the card has done with that row: it is nobody's from here on, and this copy never ends)
                    self.over, self.lost = False, True
                    return
                self.ram.give(row)

    def _carry(self) -> None:
        at, frm = 0, int(self.ram.rows[self.row].data_ptr())
        for _t, addr, nb in self.parts:
            ctypes.memmove(addr, frm + at, nb)                         # (without the interpreter's lock)
            at += nb

    def _end(self, why: str) -> None:
        self.over, self.why, self.parts = True, why, []

    def query(self) -> bool:
        if self.over or self.lost:
            return self.over
        self.ram.next()
        if self.ev is None:
            return self.over
        if self.fut is None:
            if not self.ev.query():
                return False
            self.fut = _carrier().submit(self._carry)
        if not self.fut.done():
            return False
        exc = self.fut.exception()
        self._end("" if exc is None else f"{type(exc).__name__}: {str(exc)[:200]}")
        self.ram.give(self.row)
        self.ram.next()
        return True


class Ram:
    """One card's way to the RAM. ``share``: the experts' rows as this process sees them (``formhp_peer_cold.SHARE``). Used under the lane's lock."""

    def __init__(self, share: Any):
        self.share, self.kept = share, PUSH.Kept()
        self.rows: Optional[List[Any]] = []                          # (None: there is no such memory)
        self._free: List[int] = []
        self._line: Deque[_Out] = deque()
        self._far: Optional[Tuple[List[int], List[int]]] = None
        self.coming: Dict[Tuple[int, int], _In] = {}                 # (layer, expert) -> on his way into a row of this card
        self.stats = {"in": 0, "out": 0, "refused": 0}

    # -- which rows
    def far(self, gu: Any) -> bool:
        """This process did not register the RAM row that begins with ``gu``."""
        if not getattr(self.share, "pinned", False):
            return True
        if self._far is None:
            lay = getattr(self.share, "layout", None)
            if lay:
                from flliper.srt.layers.moe.formhp_peer_cold import pin_ranges

                paged = sorted(pin_ranges(lay)[1])
            else:
                paged = []
            self._far = [a for a, _n in paged], [a + n for a, n in paged]
        first, end = self._far
        off = int(gu.data_ptr()) - int(self.share.base_ptr())
        i = bisect.bisect_right(first, off) - 1
        return i >= 0 and off < end[i]

    def takes(self, gu: Any, stream: Any) -> bool:
        return stream is not None and on() and self.far(gu)

    # -- into the card
    def into(self, seq: int, fields: Mapping[str, Any], layer: int, expert: int, gu: Any, down: Any, stream: Any) -> Optional[_In]:
        """The expert's CPU row into the card's row ``fields``, behind what ``stream`` has been given. None = not by this way: the caller copies as ever."""
        if not self.takes(gu, stream):
            return None
        from flliper.srt.layers.moe import formhp_swap_engine as se
        from flliper.srt.layers.moe.formhp_peer_cold import lane_ring_mib

        parts, mib = _parts(fields, layer, gu, down), lane_ring_mib()
        if mib <= 0 or not se.staged_ring(stream.device, mib << 20):
            return None
        ops = se.copy_ops(len(parts))
        for i, (t, addr, nb) in enumerate(parts):
            ops["dst"][i], ops["src"][i], ops["width"][i] = int(t.data_ptr()), addr, nb
        got = se.submit_async(stream.device, gu, ops, "peer_ram_in", stream=int(stream.cuda_stream), staged=True)
        if got is None:
            self.stats["refused"] += 1
            return None
        self.stats["in"] += 1
        x = self.coming[(int(layer), int(expert))] = self.kept.add(seq, _In(got))
        return x

    # -- out of it
    def ready(self, nbytes: int) -> bool:
        """The page-locked rows are there (made at the first question, for the largest expert of any layer; one that finds no such memory is the last)."""
        if self.rows is None or self.rows:
            return bool(self.rows) and int(self.rows[0].numel()) >= int(nbytes)
        from flliper.srt.formhp_capture_gate import pinned_empty

        size = -(-max(int(nbytes), int(getattr(self.share, "expert_bytes_max", 0) or 0)) // 4096) * 4096
        try:
            buf = pinned_empty((OUT_ROWS * size,), torch.uint8, "formhp_peer_ram.out")
        except Exception as exc:  # noqa: BLE001 -- the driver's own buffer, as before
            self.rows = None
            logger.warning("%s no %d page-locked rows of %.1f MiB (%s): this card's experts go into RAM it did not register through the driver's own buffer, the card's rounds behind it", MARK, OUT_ROWS, size / 2**20, str(exc)[:200])
            return False
        self.rows = [buf[i * size:(i + 1) * size] for i in range(OUT_ROWS)]
        self._free = list(range(OUT_ROWS))
        logger.info("%s %d page-locked rows of %.1f MiB: this card's experts go through them into RAM it did not register (%s=0 = the driver's own buffer, the card's rounds behind it)", MARK, OUT_ROWS, size / 2**20, ENV)
        return True

    def give(self, row: int) -> None:
        self._free.append(int(row))

    def next(self) -> None:
        while self._line and self._free:
            self._line.popleft().begin(self._free.pop(0))

    def out_of(self, seq: int, fields: Mapping[str, Any], layer: int, gu: Any, down: Any, stream: Any, still: Optional[Callable[[], bool]] = None,
               reads: Optional[Callable[[Any], None]] = None) -> Optional[_Out]:
        """The card's row ``fields`` into the CPU row. None = not by this way. ``still``: does he lie there yet (asked when the copy begins, which can be later than this)? ``reads(event)`` is told when it has begun:
        until that event the card reads the row, on the loader's stream."""
        if not self.takes(gu, stream):
            return None
        parts = _parts(fields, layer, gu, down)
        if not self.ready(sum(nb for _t, _a, nb in parts)):
            self.stats["refused"] += 1
            return None
        x = _Out(self, parts, stream, still, reads)
        self._line.append(x)
        self.next()
        self.stats["out"] += 1
        return self.kept.add(seq, x)

    def settle(self, seq: int) -> None:
        """Raises where that copy came to nothing (one that went as ever is not known here)."""
        x = self.kept.by.get(int(seq))
        if x is not None:
            for k in [k for k, y in self.coming.items() if y is x]:
                del self.coming[k]
            self.kept.settle(seq)


def through(data: Any, who: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Whoever of ``who`` (layer, expert) is on his way out of the RAM into a row of the card with these books: he is there, or nothing is written for him any more, when this returns. The engine's copies are not on
    the loader's stream: who gives such a row away, or makes a home of it, without the lane's answer has to ask here as well (formhp_v100_copies). -> those whose bytes did NOT come: such a row is nobody's."""
    ram, lost = getattr(data, "_ram", None), []
    for k in who if ram is not None else ():
        x = ram.coming.get((int(k[0]), int(k[1])))
        if x is not None and not x.through():
            lost.append((int(k[0]), int(k[1])))
    return lost
