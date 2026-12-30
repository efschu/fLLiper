# SPDX-License-Identifier: Apache-2.0
"""FORMHP-RAM-FAR: the exchange between the host's RAM and the 5090 takes no row to the driver that this process has not registered with it.

WHY. The last 13 or 14 rows of every layer of DeepSeek-V4.1 are registered with no driver (``FLLIPER_FORMHP_COLD_PAGED_GIB``): the drivers take no more than the host has RAM, and the host may page them out. The driver
stages such a row inside the copy call, and before that it lets the card do all that is queued in front: 50 ms in the middle, up to 135 (``formhp_landed``, which keeps a prompt's pass clear of it). The exchange ordered
such copies as well, behind the round that was running. The thread that issues them is its own, but the scheduler's thread was found standing in the smallest of CUDA calls meanwhile (an event's record: 41 of 154 stacks
of stretches above 30 ms), and the card had nothing to do for 73 of the 113 ms of a round in the first seconds of an answer (55 of 110 in another run; 0 to 5 of some 30 once the experts lay right). Tried by itself on the
5090: one such copy behind 80 ms of kernels, and another thread's record of an event took 51 ms; through a place 0.25. A new subject asks for the very experts nobody asked for before: they lie in those rows.

WHAT. A few places of page-locked memory (:data:`PLACES`, 85 MiB for DeepSeek-V4.1) and one thread. Up: the thread copies the row into a place, plain host memory to host memory, and only from there the card's copy goes
out, behind the rounds that may still read the card's row. Down: the card copies into a place, the thread waits for that and moves the bytes into the row. Nobody else waits for either, and the driver never sees the row.
Whoever finds no place free (:meth:`Far.room`) asks again a round later: the expert comes later, not the round. Down, a row that is registered is taken first (``RamRefill.request``).

WHAT HOLDS THE BYTES RIGHT. An expert's row in RAM is his home until the switch: nobody writes it while the thread reads it, as with the copies the card reads itself. A place is handed on once every copy out of it is
through. ``formhp_ram_refill.copies_out`` waits for this thread's line as well: whoever takes a row of the 5090 back knows of the copies that have not been issued yet.

``FLLIPER_FORMHP_RAM_FAR`` = 1 (default); 0 = the driver stages them, as before (Qwen3.8-Flash-Next starts with it until this has been measured there, formhp_model_switches). A block that cannot be page-locked: the same, named once.

Third-party projects: Basalt (MIT) registers all of its RAM; llama.cpp and ExLlamaV3 copy with a waiting thread. The places are this tree's own (``formhp_formstore.PinnedBlock``, ``formhp_landing.moved``)."""

from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from flliper.srt.layers.moe import formhp_bufswap_lanes as LN

logger = logging.getLogger(__name__)
MARK, ENV = "FORMHP-RAM-FAR", "FLLIPER_FORMHP_RAM_FAR"
PLACES = 8


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def _block(nbytes: int) -> Any:
    from flliper.srt import formhp_registered as reg
    from flliper.srt.layers.moe.formhp_formstore import PinnedBlock

    reg.before(f"{PLACES} experts between RAM rows no process registered and this card", nbytes)
    block = PinnedBlock(nbytes)
    if not getattr(block, "pinned", False):
        raise RuntimeError("the host has no page-locked memory left for the places")
    try:
        from flliper.srt.formhp_host_konto import konto

        konto().note_post("ram_far", int(nbytes), f"{MARK}: {PLACES} experts between RAM rows no process registered and the 5090")
    except Exception:  # noqa: BLE001 -- a ledger, never the block
        pass
    return block


class Far:
    """``make(bytes)`` -> the page-locked block (``.t``: uint8), made at the first row that needs it; ``locked(address)`` = the driver knows this memory; ``move(to, from, bytes)`` = a thread's copy."""

    def __init__(self, locked: Callable[[int], bool], make: Callable[[int], Any] = _block, move: Optional[Callable[[int, int, int], Any]] = None):
        if move is None:
            from flliper.srt.layers.moe.formhp_landing import moved as move
        self._locked, self._make, self._move = locked, make, move
        self.block: Any = None
        self.off = ""                                      # why there is none
        self.per = 0
        self._near: Set[int] = set()                       # addresses of rows the driver knows (it does not forget them while the server runs)
        self._pool: Optional[ThreadPoolExecutor] = None
        self._busy: List[Any] = [None] * PLACES            # the event behind the last copy out of a place (the thread's own book)
        self._lost: Set[int] = set()                       # nobody can say whether a card still reads there
        self._open: List[Any] = []                         # what was ordered and is not through (the scheduler thread's book)
        self.lock = threading.Lock()

    # -- the scheduler's thread
    def far(self, row: Any) -> bool:
        """This row is one the driver would stage."""
        if self.off or not on():
            return False
        at = int(row.gu.data_ptr())
        if at in self._near:
            return False
        if self._locked(at):
            self._near.add(at)
            return False
        return True

    def room(self) -> int:
        """How many more may set out now."""
        self._open = [t for t in self._open if not t.done()]
        return max(0, PLACES - len(self._lost) - len(self._open))

    def line_out(self, wait_s: float) -> bool:
        """The thread has issued whatever was ordered so far (:func:`formhp_ram_refill.copies_out`)."""
        if self._pool is not None:
            self._pool.submit(int).result(timeout=wait_s)
        return True

    def order(self, go: Callable[..., Any], *a: Any) -> Any:
        """``go(self, *a)`` on the thread -> what a copy's event is asked (``formhp_ram_refill._Threaded``)."""
        from flliper.srt.layers.moe.formhp_ram_refill import _Threaded

        if self._pool is None:
            def pin() -> None:
                try:
                    from flliper.srt import formhp_bg_pin as bp

                    bp.safe_pin_background_thread("formhp-ram-far")        # never on a core of the CPU experts
                except Exception:  # noqa: BLE001
                    pass

            self._pool = ThreadPoolExecutor(1, thread_name_prefix="formhp-ram-far", initializer=pin)
        t = _Threaded(self._pool.submit(go, self, *a))
        self._open.append(t)
        return t

    def open_block(self, row: Any, rows: Any = None) -> bool:
        """The places stand (made here at the first row, each as large as the largest expert of ``rows`` = {layer: its RAM rows}: GGUF experts have as many sizes as their layers have mixtures of types). False = there are
        none: the driver stages, as before."""
        if self.block is None and not self.off:
            try:
                size = lambda r: int(r.gu.numel()) + int(r.down.numel())  # noqa: E731
                of = rows.values() if hasattr(rows, "values") else rows or ()
                self.per = (max([size(row)] + [size(r[0]) for r in of if len(r)]) + 4095) // 4096 * 4096
                self.block = self._make(self.per * PLACES)
                logger.info("%s ON: RAM rows no process registered go between the host and this card through %d places of %.1f MiB, on a thread of their own (%s=0 = the driver stages them inside the copy call)", MARK, PLACES,
                            self.per / 2**20, ENV)
            except Exception as exc:  # noqa: BLE001 -- as before
                self.off = f"{type(exc).__name__}: {str(exc)[:300]}"
                logger.error("%s OFF: %s -- the driver stages the rows no process registered inside the copy call, and every other CUDA call of this process may stand behind it", MARK, self.off)
        return self.block is not None

    # -- the thread
    def place(self) -> int:
        """One that nobody reads or writes any more; waits for the oldest where all are taken."""
        while True:
            free = [p for p in range(PLACES) if p not in self._lost]
            if not free:
                raise RuntimeError(f"{MARK}: nobody can say whether the card still reads any of the {PLACES} places")
            for p in free:
                if self._busy[p] is None or self._busy[p].query():
                    self._busy[p] = None
                    return p
            self._busy[free[0]].synchronize()

    def views(self, p: int, row: Any) -> Tuple[Any, Any]:
        n, m = int(row.gu.numel()), int(row.down.numel())
        if n + m > self.per:
            raise ValueError(f"{MARK}: an expert of {n + m} bytes, the places hold {self.per}")
        t = self.block.t[p * self.per: (p + 1) * self.per]
        return t[:n], t[n: n + m]

    def carry(self, to: Tuple[Any, Any], of: Tuple[Any, Any]) -> None:
        for a, b in zip(to, of):
            self._move(int(a.data_ptr()), int(b.data_ptr()), int(b.numel()) * int(b.element_size()))

    def bring(self, block: Any, slot: int, layer: int, row: Any, stream: Any, behind: Any) -> Any:
        """Out of ``row`` into the card's row ``slot``. ``behind`` = the event in front of which the card must not write there."""
        import torch

        from flliper.srt.layers.moe.formhp_ram_refill import ram_to_row

        p = self.place()
        gu, down = self.views(p, row)
        self.carry((gu, down), (row.gu.view(-1), row.down.view(-1)))
        with torch.cuda.stream(stream):
            if behind is not None:
                stream.wait_event(behind)
            try:
                ram_to_row(block, slot, layer, gu, down)
            except Exception:
                self._through(p, stream, f"layer {layer} out of the RAM into row {slot} of the 5090")
                raise
            ev = torch.cuda.Event(blocking=True)
            self._lost.add(p)                               # (until its mark stands: the copy is out)
            ev.record(stream)
            self._lost.discard(p)
        self._busy[p] = ev
        return ev

    def take(self, block: Any, slot: int, layer: int, row: Any, stream: Any) -> None:
        """The card's row ``slot`` into ``row``; the bytes are there when this returns."""
        import torch

        from flliper.srt.layers.moe.formhp_ram_refill import row_to_ram

        p = self.place()
        gu, down = self.views(p, row)
        try:
            row_to_ram(block, slot, layer, gu, down, stream)
        except LN.NotThrough:
            self._lost.add(p)
            raise
        self._lost.add(p)                                   # (until the copy is known to be through)
        with torch.cuda.stream(stream):
            ev = torch.cuda.Event(blocking=True)
            ev.record(stream)
        ev.synchronize()
        self._lost.discard(p)
        self.carry((row.gu.view(-1), row.down.view(-1)), (gu, down))

    def _through(self, p: int, stream: Any, what: str) -> None:
        try:
            LN.wait_through(stream, what)
        except LN.NotThrough:
            self._lost.add(p)
            raise


_MINE: Dict[str, Any] = {"far": None}


def mine() -> Optional[Far]:
    """This process's; None = there is no driver to ask."""
    if _MINE["far"] is None:
        try:
            from flliper.srt.layers.moe.formhp_copy_gate import Driver

            _MINE["far"] = Far(Driver().locked)
        except Exception as exc:  # noqa: BLE001 -- no driver to ask (a stand-in): every row is alike
            _MINE["far"] = f = Far(lambda at: True, move=lambda to, at, n: None)
            f.off = f"{type(exc).__name__}: {str(exc)[:200]}"
    return _MINE["far"]
