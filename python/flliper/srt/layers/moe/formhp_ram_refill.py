# SPDX-License-Identifier: Apache-2.0
"""formhp-422b-1222: a free CPU row takes the bytes of a card's coldest expert, read from the checkpoint beside the rounds -- the missing half of the exchange
between the host's RAM and a card (formhp_bufswap_exec._ram_exchange).

The row protocol is formhp_room_copy's: the scheduler thread reserves a FREE row (no CPU expert references it) and drops its stale claim, the row's write
window opens before the first byte, a worker reads the bytes, the scheduler thread closes the window with the scales (``HostSwapStore.write_cpu_finish``:
filled, pinned, registered with the door) and only then names the expert in ``holder`` -- from there on it is an ordinary standby row and the demote of the
95B (r2a) flips onto it. No card is asked for a byte: weights never change, the checkpoint has them. Procedure after Basalt (MIT), whose RAM complement is
filled from the model file too; no code taken."""

from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from flliper.srt import formhp_expert_format as EF
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN
from flliper.srt.layers.moe import formhp_ram_far as RFAR

logger = logging.getLogger(__name__)
MARK = "FORMHP-RAM-EXCHANGE"
ENV = "FLLIPER_FORMHP_RAM_EXCHANGE"
TIER_CPU = 3
UP = 64                  # (formhp_heat_order.UP)
READERS = 4


def _reader_of(drv: Any) -> Tuple[Optional[Callable[[int, int, Any], None]], str]:
    """``read(layer, expert, row object)`` for the boot's checkpoint, or (None, why)."""
    if str(os.environ.get(ENV, "1")).strip().lower() in ("0", "false", "off", "no"):
        return None, f"{ENV}=0"
    path = str(getattr(getattr(drv, "form_marlin", None), "path", "") or "")
    if not path:
        return None, "no form store: the checkpoint's place is unknown"
    try:
        of = getattr(EF.current().ops, "cpu_row_reader", None)
        rd = of(os.path.dirname(os.path.dirname(path))) if of is not None else None
    except Exception as exc:  # noqa: BLE001 -- named; the exchange between the cards goes on without this step
        return None, f"{type(exc).__name__}: {exc}"
    if rd is None:
        return None, "the expert format has no straight reader into a CPU row"
    return (lambda l, e, row: rd(l, e, memoryview(row.gu.numpy()), memoryview(row.down.numpy()))), ""


def row_to_ram(block: Any, row: int, layer: int, gu: Any, down: Any, stream: Any) -> Any:
    """(``block`` a dict = one row's fields already, a V100's slot.) The six fields of arena row ``row`` into a CPU row's bytes (``gu`` / ``down``: uint8, page-locked), on ``stream``. -> its event (None = done)."""
    import torch

    lay = EF.current().ops.cpu_row_fields(int(layer))

    def go() -> None:
        for f, (part, at, nb) in lay.items():
            src = (block[f] if isinstance(block, dict) else getattr(block, f)[int(row)]).reshape(-1).view(torch.uint8)
            if int(src.numel()) != int(nb):
                raise ValueError(f"layer {layer} field {f}: {int(src.numel())} B on the card, {nb} B in the CPU row")
            (gu if part == "gu" else down)[at:at + nb].copy_(src, non_blocking=True)

    if stream is None:
        go()
        return None
    with torch.cuda.stream(stream):
        try:
            go()
        except Exception:
            LN.wait_through(stream, f"layer {layer} row {row} into the RAM")                    # (whoever hears that it failed gives the row to somebody else: the fields that had begun are through by then)
            raise
        ev = torch.cuda.Event()
        ev.record(stream)
    return ev


def ram_to_row(block: Any, row: int, layer: int, gu: Any, down: Any) -> None:
    """The reverse of :func:`row_to_ram`, on the CURRENT stream: a CPU row's bytes into the six fields of arena row ``row``."""
    import torch

    for f, (part, at, nb) in EF.current().ops.cpu_row_fields(int(layer)).items():
        dst = getattr(block, f)[int(row)].reshape(-1).view(torch.uint8)
        if int(dst.numel()) != int(nb):
            raise ValueError(f"layer {layer} field {f}: {int(dst.numel())} B on the card, {nb} B in the CPU row")
        dst.copy_((gu if part == "gu" else down)[at:at + nb], non_blocking=True)


def fields_of_ram(like: Any, layer: int, gu: Any, down: Any) -> Dict[str, Any]:
    """A CPU row as the record a V100's ingest takes: {field: view of the row's bytes in the dtype and shape of ``like[field]``}."""
    out = {}
    for f, (part, at, nb) in EF.current().ops.cpu_row_fields(int(layer)).items():
        t = like[f]
        out[f] = (gu if part == "gu" else down)[at:at + nb].view(t.dtype).view(tuple(t.shape))
    return out


class _HostOut:
    """The 5090's copy under way (a future's two questions)."""

    def __init__(self, ev: Any):
        self.ev = ev

    def done(self) -> bool:
        return self.ev is None or bool(self.ev.query())

    def exception(self) -> Optional[BaseException]:
        return None


#: nemochonk-422b-1225 ``FLLIPER_FORMHP_RAM_COPY_THREAD`` (default ON, read at every copy): the 5090's own copies between its rows and the RAM are issued from a thread of their own
COPY_THREAD_ENV = "FLLIPER_FORMHP_RAM_COPY_THREAD"
_COPIER: Dict[str, Any] = {"pool": None}


def _copier() -> Optional[ThreadPoolExecutor]:
    """The one thread that issues the 5090's copies, None = the switch is off (the scheduler thread issues them, as before).

    Why: this RAM is not page-locked for the 5090 (``cudaHostRegister`` of the 86 GB file -> error 2), the driver stages every copy, and the call comes back when the host has moved the bytes.
    On the 422B (fitted over 10 minutes of the exchange's own clocks): 1.2 ms of the scheduler thread a load, the partners' orders 0.5; by py-spy 36 % of the exchange's time in
    this copy. One thread, one stream: the copies keep their order."""
    if str(os.environ.get(COPY_THREAD_ENV, "1") or "1").strip().lower() in ("0", "false", "off", "no"):
        return None
    if _COPIER["pool"] is None:
        def pin() -> None:
            try:
                from flliper.srt import formhp_bg_pin as bp

                bp.safe_pin_background_thread("formhp-ram-copy")       # never on a core of the CPU experts
            except Exception:  # noqa: BLE001
                pass

        _COPIER["pool"] = ThreadPoolExecutor(1, thread_name_prefix="formhp-ram-copy", initializer=pin)
    return _COPIER["pool"]


def copies_out(wait_s: float = 2.0) -> bool:
    """Has the card every copy that was ordered so far? A fence on the card knows only those the thread has issued: one that still waits in its line would write a row that was given back meanwhile -- or the
    next owner of that row, behind his own copy (nemochonk-422b-1225; some hundred of them stand in line right after lent rows were switched on, 1.2 ms each). Waits for the line, the copies themselves are
    the fence's. False = the thread has not come through in ``wait_s``."""
    try:
        for job in list(OPEN):
            job.send()                                         # (one that is still being filled goes out; one the engine did not take stands in the thread's line, which may be new)
            if job.parts is None:
                job.synchronize()
        pool, far = _COPIER["pool"], RFAR._MINE["far"]
        if pool is not None:
            pool.submit(int).result(timeout=wait_s)
        return far is None or far.line_out(wait_s)
    except Exception as exc:  # noqa: BLE001 -- the caller keeps the rows
        logger.error("FORMHP-RAM-COPY the thread did not issue its copies within %.1f s (%s: %s)", wait_s, type(exc).__name__, exc)
        return False


ONE_JOB_ENV = "FLLIPER_FORMHP_RAM_ONE_JOB"


def one_job_on() -> bool:
    """``FLLIPER_FORMHP_RAM_ONE_JOB`` (default ON, read at every copy, also in the switch file): :class:`OneJob`. 0 = a task of the copy thread's for every copy."""
    return str(os.environ.get(ONE_JOB_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


#: the jobs that are being filled or under way (:func:`copies_out`)
OPEN: Set["OneJob"] = set()
_LAY: Dict[Tuple[int, int], Tuple[Tuple[str, str, int, int], ...]] = {}


def row_copies(block: Any, slot: int, layer: int, row: Any) -> Optional[List[Tuple[int, int, int]]]:
    """[(address on the card, address in the RAM, bytes)] of arena row ``slot`` of ``block`` and the CPU row ``row``: what :func:`ram_to_row` and :func:`row_to_ram` copy field by field. None = a field whose rows do not lie one
    behind the other: torch's own copy."""
    ops = EF.current().ops
    lay = _LAY.get((id(ops), int(layer)))
    if lay is None:
        lay = _LAY[(id(ops), int(layer))] = tuple((f, part, int(at), int(nb)) for f, (part, at, nb) in ops.cpu_row_fields(int(layer)).items())
    base, out = {"gu": int(row.gu.data_ptr()), "down": int(row.down.data_ptr())}, []
    for f, part, at, nb in lay:
        t = getattr(block, f)
        rows, per = int(t.shape[0]), int(t.element_size())
        if not 0 <= int(slot) < rows:
            raise IndexError(f"layer {layer} field {f}: row {slot} of {rows}")
        if int(t.numel()) // rows * per != nb:
            raise ValueError(f"layer {layer} field {f}: {int(t.numel()) // rows * per} B on the card, {nb} B in the CPU row")
        if int(t.stride(0)) * per != nb or not t.is_contiguous():
            from flliper.srt.layers.moe.formhp_bufswap_exec import STATS

            STATS["ram_rows_apart"] = STATS.get("ram_rows_apart", 0) + 1       # (0 in every format there is: each of them would go alone again)
            return None
        out.append((int(t.data_ptr()) + int(slot) * nb, base[part] + at, nb))
    return out


class OneJob:
    """The copies between CPU rows and rows of the 5090 that one scan orders, one way, as ONE job of the swap engine (``formhp_swap_engine.submit_async``): a thread of its own issues them, in C++.

    WHY. Each was a task of its own for the copy thread, behind an event of its own on the rounds' stream. That thread needs the interpreter for every one, and takes it from the scheduler's in the middle of its scan: nine tenths of
    what the scans of DeepSeek-V4.1 waited they waited while they ordered copies, 94 us for each of 16 002 in five minutes, in single rounds 11 and 20 ms.

    ``into``: the card's rows are written. A round that is queued may still read a row a switch has vacated: the job stands behind everything the stream of whoever orders (:attr:`behind`) has been given when it goes out. Out of the
    card's rows nobody waits for anybody: an expert's row is written by nobody while he lives there.

    Every copy of the job waits on it: it is asked what a CUDA event is (``query``, ``synchronize``, ``failed``) and what a future is (``done``, ``exception``). It is through when all of them are, and one that fails fails them
    all -- known only when those that had begun are through (``async_wait``), so a row that is given to somebody else then is nobody's. A job the engine does not take is made by the copy thread, one by one, as before."""

    #: s after which a job nobody has sent goes out by itself, when it is asked whether it is through (the scan that filled it ends with :func:`send_all`)
    LATE_S = 0.005

    def __init__(self, what: str, device: Any, stream: Any, into: bool):
        import torch

        self.what, self.device, self.stream, self.behind = what, device, stream, torch.cuda.current_stream(device) if into else None
        self.copies: List[Tuple[int, int, int]] = []           # (to, from, bytes)
        self.alone: List[Callable[[], Any]] = []               # the same, one expert after the other, by whoever makes it without the engine: -> its event
        self.route: Any = None                                 # a tensor of the RAM's (the engine asks which card a copy is of)
        self.t0, self.lock = time.monotonic(), threading.RLock()
        self.handle: Optional[int] = None
        self.parts: Optional[List[Any]] = None
        self.sent = self.over = self.failed = False
        self.why = ""
        OPEN.add(self)

    def add(self, copies: Sequence[Tuple[int, int, int]], alone: Callable[[], Any], route: Any) -> bool:
        """False = it is out already: a new one."""
        with self.lock:
            if self.sent:
                return False
            self.copies += copies
            self.alone.append(alone)
            self.route = route
            return True

    def send(self) -> None:
        from flliper.srt.layers.moe import formhp_swap_engine as se
        from flliper.srt.layers.moe.formhp_bufswap_exec import STATS

        with self.lock:
            if self.sent:
                return
            self.sent, why = True, "the engine did not take it"
            try:
                if self.behind is not None:
                    self.stream.wait_stream(self.behind)
            except Exception as exc:  # noqa: BLE001 -- nothing has gone out, and nothing may: a round could still be reading those rows
                self._end(f"the copies could not be put behind the rounds: {type(exc).__name__}: {exc}")
                return
            try:
                ops = se.copy_ops(len(self.copies))
                ops["dst"], ops["src"], ops["width"] = zip(*self.copies)
                self.handle = se.submit_async(self.device, self.route, ops, self.what, stream=int(self.stream.cuda_stream))
            except Exception as exc:  # noqa: BLE001 -- named; the copies are made all the same
                why = f"{type(exc).__name__}: {exc}"
            STATS[f"{self.what}_jobs"] = STATS.get(f"{self.what}_jobs", 0) + 1
            if self.handle is None:
                n = STATS["ram_one_job_not_taken"] = STATS.get("ram_one_job_not_taken", 0) + 1
                if n & (n - 1) == 0:
                    logger.warning("%s a job of %d experts between the RAM and the 5090 is made one by one by the copy thread (%d such so far): %s", MARK, len(self.alone), n, why)
                self.parts = [self._by_itself(go) for go in self.alone]
            self.alone = []

    @staticmethod
    def _by_itself(go: Callable[[], Any]) -> Any:
        pool = _copier()
        if pool is not None:
            return _Threaded(pool.submit(go))
        done: Future = Future()
        try:
            done.set_result(go())
        except Exception as exc:  # noqa: BLE001 -- for whoever asks for the copy
            done.set_exception(exc)
        return _Threaded(done)

    def _end(self, why: str = "") -> None:
        self.over, self.failed, self.why = True, bool(why), why
        OPEN.discard(self)

    def _look(self, wait: bool = False) -> None:
        from flliper.srt.layers.moe import formhp_swap_engine as se

        with self.lock:
            if self.over:
                return
            if not self.sent:
                if not wait and time.monotonic() - self.t0 < self.LATE_S:
                    return
                self.send()
            if self.parts is not None:
                if wait:
                    for p in self.parts:
                        p.synchronize()
                bad = [p for p in self.parts if p.failed]
                if all(p.query() or p in bad for p in self.parts):
                    self._end(str(bad[0].exception()) if bad else "")
                return
            r = se.async_done(self.handle)
            if r is None and wait:
                r = se.async_wait(self.handle)
            if r is None:
                return
            if not r:
                se.async_wait(self.handle)                      # (those that had begun are through)
            se.async_release(self.handle)
            self._end("" if r else "a job of the swap engine's failed")

    def query(self) -> bool:
        self._look()
        return self.over and not self.failed

    def done(self) -> bool:
        self._look()
        return self.over

    def exception(self) -> Optional[BaseException]:
        return RuntimeError(self.why) if self.failed else None

    def synchronize(self) -> None:
        self._look(wait=True)


def _into_job(job: Optional[OneJob], what: str, stream: Any, into: bool, copies: Sequence[Tuple[int, int, int]], alone: Callable[[], Any], route: Any) -> OneJob:
    """The scan's job with these copies in it: ``job``, or a new one where that is out."""
    if job is None or not job.add(copies, alone, route):
        job = OneJob(what, stream.device, stream, into)
        job.add(copies, alone, route)
    return job


def send_all() -> None:
    """The end of a scan, or of a tick: what it has ordered between the RAM and the 5090 goes out."""
    for job in list(OPEN):
        if not job.sent:
            job.send()


class _Threaded:
    """A copy the thread issues: first its own part, then the card's event. Answers what a CUDA event is asked (``query`` / ``synchronize``, ``failed``) and what a future is (``done`` /
    ``exception``)."""

    def __init__(self, fut: Any):
        self.fut = fut

    def done(self) -> bool:
        if not self.fut.done():
            return False
        exc = self.fut.exception()
        if exc is not None:
            return not isinstance(exc, LN.NotThrough)
        return self.fut.result() is None or bool(self.fut.result().query())

    def exception(self) -> Optional[BaseException]:
        return self.fut.exception() if self.fut.done() else None

    @property
    def failed(self) -> bool:
        """(What nobody can wait for has not failed: it is never done, and the row stays its own.)"""
        exc = self.exception()
        return exc is not None and not isinstance(exc, LN.NotThrough)

    def query(self) -> bool:
        return self.done() and not self.failed

    def synchronize(self) -> None:
        exc = self.fut.exception()
        if isinstance(exc, LN.NotThrough):
            raise exc
        if exc is None and self.fut.result() is not None:
            self.fut.result().synchronize()


class _PeerOut:
    """A 3080's copy under way: its answer on the lane board."""

    def __init__(self, board: Any, seat: int, seq: int):
        self.board, self.seat, self.seq = board, int(seat), int(seq)

    def done(self) -> bool:
        return self.board.status(self.seat, self.seq)[0] != 0

    def exception(self) -> Optional[BaseException]:
        st, aux = self.board.status(self.seat, self.seq)
        if st == 1:
            return None
        return RuntimeError(f"seat {self.seat} refused the copy into RAM (aux {aux})") if st == 2 else LN.NotKept(f"what seat {self.seat} said of the copy into RAM is not kept: it does not count as made")


class Rests:
    """The cards whose way to the RAM, or out of it, has failed: each rests for :data:`REST_S`, then it is tried again, and where that fails, too, twice as long, up to :data:`MOST_S` (as the ways between two cards do:
    ``BufSwapHost.WAY_REST_S``). Asked like a set. One failure took the way until the next start before."""

    REST_S, MOST_S = 60.0, 3600.0

    def __init__(self, what: str, clock: Callable[[], float] = time.monotonic):
        self.what, self.clock = what, clock
        self.until: Dict[int, float] = {}                                      # tier -> when it is tried again
        self.s: Dict[int, float] = {}                                          # tier -> how long it has rested last; forgotten with the first one that comes through

    def add(self, tier: int, why: Any = "") -> float:
        """-> how long it rests now; 0 = it does already."""
        t = int(tier)
        if t in self:
            return 0.0
        s = self.s[t] = min(self.MOST_S, 2.0 * self.s[t]) if t in self.s else self.REST_S
        self.until[t] = self.clock() + s
        logger.warning("%s card tier %d: no %s for %.0f s, then it is tried again%s", MARK, t, self.what, s, f" ({why})" if why else "")
        return s

    def update(self, tiers: Sequence[int]) -> None:
        for t in tiers:
            self.add(t)

    def __contains__(self, tier: Any) -> bool:
        at = self.until.get(int(tier))
        if at is not None and self.clock() >= at:
            del self.until[int(tier)]
            at = None
        return at is not None

    def good(self, tier: int) -> None:
        """One came through. While the way rests it is one that had set out before: that says nothing, the first try behind the rest does."""
        if self.s and int(tier) not in self and self.s.pop(int(tier), None) is not None:
            logger.warning("%s card tier %d: %s again", MARK, int(tier), self.what)


class Breaks:
    """A part of the exchange's scan that breaks off has its turn again in the next scan; after :data:`MOST` times running it rests for :data:`REST_S`, then it is tried again, for as long as the server runs. One exception
    took the exchange with the RAM until the next start before."""

    MOST, REST_S = 3, 10.0

    def __init__(self) -> None:
        self.n, self.until = 0, 0.0

    def broke(self) -> str:
        """-> what becomes of it, in words."""
        self.n += 1
        if self.n < self.MOST:
            return "the next scan tries it again"
        self.until = time.monotonic() + self.REST_S
        return f"{self.n} times running: it rests for {self.REST_S:.0f} s, then it is tried again"

    def well(self) -> None:
        self.n = 0

    def rests(self) -> bool:
        return self.n >= self.MOST and time.monotonic() < self.until


class FreeRows(dict):
    """{layer: the RAM rows nobody lives in} as the driver sees them (``CascadeSwapDriver._spares``), each layer asked for once: the tables stand still while a scan runs, and every expert who changes places asks twice.
    For ONE scan: whoever switches experts over inside of it has to begin a new one."""

    def __init__(self, drv: Any):
        super().__init__()
        self.drv = drv
        self.demote: Optional[bool] = None       # (``FLLIPER_FORMHP_BUFSWAP_DEMOTE`` as the scan's first question found it)

    def __missing__(self, l: int) -> List[int]:
        rows = self[l] = [int(r) for r in self.drv._spares(l, TIER_CPU, set())]
        return rows


class CardOut:
    """``out(layer, expert, tier, slot, cpu row, row object)`` -> the copy of a card's row into a CPU row, under way; None = this card has no such way (the
    checkpoint is read). Basalt writes a promotion's victim back the same way (expert_tier_lookup.cpp, ``Queued::home_to``); no code taken."""

    def __init__(self, drv: Any):
        self.drv, self.stream, self.bad = drv, None, Rests("copy into RAM")
        self.job: Optional[OneJob] = None                                      # this scan's (:class:`OneJob`)

    def __call__(self, l: int, e: int, tier: int, slot: int, r: int, row: Any) -> Any:
        import torch

        from flliper.srt.layers.moe.formhp_peer_cold import SHARE

        if tier in self.bad or slot < 0:
            return None
        if tier == 0:
            blk = self.drv.store.host.blocks[int(l)]
            if self.stream is None and getattr(blk, "w13").is_cuda:
                self.stream = torch.cuda.Stream(device=blk.w13.device)
            if self.stream is not None:
                far = RFAR.mine()
                if far.far(row) and far.open_block(row, self.drv.store.cpu):    # FORMHP-RAM-FAR: the driver would stand in the call until the round is over
                    from flliper.srt.layers.moe.formhp_bufswap_exec import STATS

                    STATS["ram_far_out"] = STATS.get("ram_far_out", 0) + 1
                    return far.order(RFAR.Far.take, blk, slot, l, row, self.stream)
                copies = row_copies(blk, slot, l, row) if one_job_on() and not far.far(row) else None
                if copies is not None:
                    self.job = _into_job(self.job, "ram_out", self.stream, False, [(ram, card, n) for card, ram, n in copies],
                                         lambda: row_to_ram(blk, slot, l, row.gu.view(-1), row.down.view(-1), self.stream), row.gu)
                    return self.job
            way = (blk, slot, l, row.gu.view(-1), row.down.view(-1), self.stream)
            pool = _copier() if self.stream is not None else None
            return _HostOut(row_to_ram(*way)) if pool is None else _Threaded(pool.submit(row_to_ram, *way))
        sh, bx = SHARE["share"], getattr(self.drv, "_bufswap", None)
        seat = (getattr(self.drv, "seat_of_tier", {}) or {}).get(int(tier))
        if sh is None or bx is None or seat is None:            # (tausch5: the HOST's mapping is never ``pinned`` -- the card checks its own, AUX_RING)
            return None
        off = int(sh.offs[int(l), int(r), 0])
        if off < 0 or int(row.gu.data_ptr()) - int(sh.base_ptr()) != off or not bx.board.can_post(int(seat)):
            return None
        return _PeerOut(bx.board, seat, bx.board.post(int(seat), [(int(l), int(e), int(slot), LN.RING_RAM_OUT, off, int(row.gu.numel()), 0)])[0])


class CardIn:
    """``land(layer, expert, tier, cpu row, card row, gid)`` -> what the copy of a CPU row straight into a card's free row waits on: ("host", event) for the 5090,
    ("peer", seat, seq) for a partner; None = no such way (the record ring, as before). The source is the expert's HOME row: the CPU goes on computing from
    it until the switch and nobody writes a home. ``FLLIPER_FORMHP_RAM_IN=0`` = off."""

    def __init__(self, drv: Any):
        self.drv, self.stream, self.far_stream, self.bad = drv, None, None, Rests("copy straight out of a RAM row")
        self.on = str(os.environ.get("FLLIPER_FORMHP_RAM_IN", "1")).strip().lower() not in ("0", "false", "off", "no")
        #: (layer, RAM row) -> (his bytes, the shared file) that were found to be one and the same: where a row lies is asked once, until either is another object
        self._shared: Dict[Tuple[int, int], Tuple[Any, Any]] = {}
        self.job: Optional[OneJob] = None                                      # this scan's (:class:`OneJob`)

    def way(self, l: int, tier: int, r: int) -> bool:

        if not self.on or tier in self.bad or r < 0:
            return False
        try:
            if getattr(EF.current().ops, "cpu_row_fields", None) is None or not self.drv._row_backed(int(l), int(r)):
                return False
            if tier == 0:
                return True
            from flliper.srt.layers.moe.formhp_peer_cold import SHARE

            sh, gu = SHARE["share"], self.drv.store.cpu[int(l)][int(r)].gu
            known = self._shared.get((l, r))
            if known is not None and known[0] is gu and known[1] is sh:
                return True
            off = -1 if sh is None else int(sh.offs[int(l), int(r), 0])
            if off < 0 or int(gu.data_ptr()) - int(sh.base_ptr()) != off:
                return False
            self._shared[(l, r)] = (gu, sh)
            return True
        except Exception:  # noqa: BLE001 -- a store without these parts (a stand-in): the ring
            return False

    def land(self, l: int, e: int, tier: int, r: int, slot: int, gid: int = 0) -> Any:
        import torch

        from flliper.srt.layers.moe.formhp_peer_cold import SHARE

        row = self.drv.store.cpu[int(l)][int(r)]
        if tier == 0:
            blk = self.drv.store.host.blocks[int(l)]
            if not getattr(blk, "w13").is_cuda:
                ram_to_row(blk, slot, l, row.gu.view(-1), row.down.view(-1))
                return ("host", None)
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=blk.w13.device)
            far = RFAR.mine()
            if far.far(row) and far.open_block(row, self.drv.store.cpu):
                return ("host", self._far([(blk, int(slot), int(l), row)])[0])

            def go(st: Any = self.stream) -> Any:
                with torch.cuda.stream(st):
                    try:
                        ram_to_row(blk, slot, l, row.gu.view(-1), row.down.view(-1))
                    except Exception:
                        LN.wait_through(st, f"layer {l} expert {e} out of the RAM into row {slot} of the 5090")
                        raise
                    ev = torch.cuda.Event()
                    ev.record(st)
                return ev

            copies = row_copies(blk, slot, l, row) if one_job_on() and not far.far(row) else None
            if copies is not None:
                self.job = _into_job(self.job, "ram_in", self.stream, True, copies, go, row.gu)
                return ("host", self.job)
            self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))   # (a round already queued may still read the row a switch vacated)
            pool = _copier()
            return ("host", go() if pool is None else _Threaded(pool.submit(go)))
        seat = int(self.drv.seat_of_tier[int(tier)])
        off = int(SHARE["share"].offs[int(l), int(r), 0])
        return ("peer", seat, int(self.drv._bufswap.board.post(seat, [(int(l), int(e), int(slot), LN.RING_RAM_IN, off, int(row.gu.numel()), int(gid))])[0]))

    def is_far(self, l: int, r: int) -> bool:
        """The driver would stage RAM row ``r`` of layer ``l`` on its way to the 5090 (formhp_ram_far)."""
        return self.stream is not None and RFAR.mine().far(self.drv.store.cpu[int(l)][int(r)])

    def far_room(self) -> int:
        """How many such rows may set out now: who finds none comes a round later."""
        return RFAR.mine().room()

    def _far(self, work: Sequence[Tuple[Any, int, int, Any]]) -> List[Any]:
        """Rows no process registered, one by one over the thread and the places of FORMHP-RAM-FAR, behind everything the caller's stream has been given."""
        import torch

        from flliper.srt.layers.moe.formhp_bufswap_exec import STATS

        far = RFAR.mine()
        if self.far_stream is None:
            self.far_stream = torch.cuda.Stream(device=self.stream.device)
        behind = torch.cuda.Event()
        behind.record(torch.cuda.current_stream(self.stream.device))
        STATS["ram_far_in"] = STATS.get("ram_far_in", 0) + len(work)
        return [far.order(RFAR.Far.bring, blk, slot, l, row, self.far_stream, behind) for blk, slot, l, row in work]


class _Begun:
    """A copy into a CPU row while it is ordered, and what stays of it where the order breaks off: through when all that has gone out since is, and what the row holds then is nobody's."""

    def __init__(self, refill: "RamRefill"):
        self.out, self.board = refill.out, getattr(getattr(refill.drv, "_bufswap", None), "board", None)
        self.first, self.open, self.job = self._numbers(), None, None

    def _numbers(self) -> Dict[int, int]:
        fn = getattr(self.board, "numbers", None)
        return fn() if fn is not None else {}

    def told(self) -> bool:
        """Has a card been given a command since?"""
        return self._numbers() != self.first

    def done(self) -> bool:
        if self.open is None:                                                  # (asked at a boundary behind the order, on its thread: whatever went out for it has by now, and what others order later is not waited for)
            self.open = [(s, q) for s, q1 in self._numbers().items() for q in range(self.first.get(s, q1), q1)]
            self.job = getattr(self.out, "job", None)                          # (the scan's copies out of the 5090: his may be among them)
        self.open = [c for c in self.open if not self.board.answered(*c)]
        return not self.open and (self.job is None or self.job.done())

    def exception(self) -> BaseException:
        return LN.NotKept("its order broke off")


class RamRefill:
    """At most one row under way per (layer, card) -- and one more under (layer, card + UP): the copy of an expert that goes on to another card (formhp_heat_order)."""

    def __init__(self, drv: Any, read: Optional[Callable[[int, int, Any], None]] = None, out: Any = None):
        self.drv = drv
        #: the card's own copy into RAM (``FLLIPER_FORMHP_RAM_OUT=0`` or a test's ``read`` without ``out``: the checkpoint only)
        off_ = str(os.environ.get("FLLIPER_FORMHP_RAM_OUT", "1")).strip().lower() in ("0", "false", "off", "no")
        self.out = out if out is not None else (None if read is not None or off_ else CardOut(drv))
        self.read, why = (read, "") if read is not None else _reader_of(drv)
        self.on = self.read is not None
        if self.on and getattr(drv, "holder", None) is None:
            # boot tausch1: without the K/V ladder nobody ever made the standby book (HostKvElastic.holder) -- the CPU tier's rows are all homes;
            # the book starts empty and only this step writes it
            drv.holder = {}
        self.run: Dict[Tuple[int, int], Tuple[int, int, Any, float]] = {}      # (layer, tier) -> (expert, row, future, start)
        self.src: Dict[Tuple[int, int], int] = {}                              # (layer, tier) -> the card row the copy reads (-1: the checkpoint)
        self.done: Dict[Tuple[int, int], int] = {}                             # (layer, tier) -> the expert whose bytes lie in its standby row now
        self._keys: Set[int] = set()                                           # every tier (+ UP, + 2 UP) anybody has asked for
        self.pool = ThreadPoolExecutor(READERS, thread_name_prefix="formhp-ram-refill") if self.on else None
        logger.info("%s %s", MARK, f"ON: a hot CPU expert takes a full card's buffer row, the card's coldest one the CPU row it leaves ("
                    f"{'copied off the card' if self.out is not None else 'read from the checkpoint'}; {ENV}=0 = off)" if self.on else f"off: {why}")

    def waiting(self, l: int, tier: int) -> bool:
        return (l, tier) in self.run

    def ready(self, l: int, tier: int) -> Optional[int]:
        return self.done.get((l, tier))

    def used(self, l: int, tier: int) -> None:
        self.done.pop((l, tier), None)

    def request(self, l: int, expert: int, tier: int, T: Any, taken: Any = (), rows: Optional[FreeRows] = None) -> bool:
        """Scheduler thread: the bytes of ``expert`` into a free CPU row of layer ``l`` (nothing when none is free or one is under way). ``taken``: CPU rows of
        the layer a flight is about to switch an expert onto -- the tables still call them free, their bytes are that expert's. ``rows``: this scan's :class:`FreeRows`."""
        k = (int(l), int(tier))
        if k in self.run:
            return False
        self.done.pop(k, None)
        hold = self.drv.holder.setdefault(k[0], {})
        self._keys.add(k[1])                                                   # (some twenty keys a layer at the most: asked for one by one, the books of all layers have some hundred entries)
        mine = [(k[0], t) for t in self._keys]
        keep = {int(self.done[q]) for q in mine if q in self.done}
        busy = {self.run[q][1] for q in mine if q in self.run}
        own = next((int(r) for r, e in hold.items() if int(e) == int(expert)), None) if int(expert) in hold.values() else None
        if own is not None and own not in busy and int(np.asarray(T)[k[0], int(expert)]) != TIER_CPU and self.drv._row_backed(k[0], own):
            self.done[k] = int(expert)                                         # an earlier copy of it is still there
            return True
        look = [int(r) for r in (self.drv._spares(k[0], TIER_CPU, set()) if rows is None else rows[k[0]]) if int(r) not in busy and int(r) not in taken]
        free = [r for r in look if int(hold.get(r, -1)) not in keep]
        if look and not free:
            free = self._given_up(k, look)
        passing = (getattr(self.drv, "cpu_rows_passing", None) or {}).get(k[0])
        if passing:                                                            # (FORMHP-LATER-ROWS, a card is out: who can be moved again takes the rows that will go again; the others are for those who need one that stays)
            free.sort(key=lambda r: r not in passing)
        r = self._row_for(k, free)
        if r is None:
            return False
        hold.pop(r, None)
        store = self.drv.store
        store._row_seq_open(((k[0], r),))
        row, job = store.cpu[k[0]][r], None
        slot = int(np.asarray(self.drv.executor.tables.slot_of[k[0]])[int(expert)]) if self.out is not None else -1
        begun = _Begun(self)
        self.src[k], self.run[k] = -1, (int(expert), r, begun, time.monotonic())             # (in the book before anybody writes the row: that is what stays of an order that breaks off)
        if self.out is not None:
            try:
                job = self.out(k[0], int(expert), k[1] % UP, slot, r, row)
            except Exception as exc:  # noqa: BLE001 -- named once a card; the checkpoint has the bytes
                self._out_failed(k[1] % UP, exc)
                if begun.told():                                               # (the card has been told all the same and will write the row: it stays that order's until then)
                    return False
        if job is None:
            slot, job = -1, self.pool.submit(self.read, k[0], int(expert), row)
        self.src[k], self.run[k] = slot, (int(expert), r, job, time.monotonic())
        return True

    def _given_up(self, k: Tuple[int, int], free: Sequence[int]) -> List[int]:
        """None of the layer's RAM rows ``free`` but those with a copy in them that is kept for another card: one of these whose card has its free row back, with nobody on his way there. Its coldest stays, the copy is forgotten.
        Else one with a copy for a pair of cards (:data:`UP`): the pair may be waiting for this very card, and the card for the row. It does without the copy, as when there was no row for it (formhp_heat_order.due).

        RAM has a row for every expert who lives in it and none besides (DeepSeek-V4.1: 4 895 of each): while one card of a layer is full there is ONE free row in RAM, for that card's coldest. With such a copy in it the full card
        can let nobody go for as long as the other one takes nobody out of RAM, and changes places with nobody meanwhile. (In every server so far some places of the V100s have stood like that for minutes, one for the better part
        of an hour. Whether for this reason their logs do not say; FORMHP-BUFSWAP BUFFER-ROW STANDS does now.)"""
        hold = self.drv.holder.get(k[0], {})
        kept = [] if k[1] >= UP else sorted(((q[1] >= UP, r, q) for r in free for q in ((k[0], t) for t in self._keys) if q != k and q in self.done and int(self.done[q]) == int(hold.get(r, -1))))
        for pair, r, q in kept:
            if pair or self._has_a_row(*q):
                from flliper.srt.layers.moe.formhp_bufswap_exec import STATS

                del self.done[q]
                STATS["ram_copies_given_up"] = STATS.get("ram_copies_given_up", 0) + 1
                return [r]
        return []

    def _has_a_row(self, l: int, tier: int) -> bool:
        """Has the card a row in this layer nobody lives in or comes into? (Of the 5090's its own ones: a lent row is no buffer row.)"""
        rows = self.drv._spares(l, tier, set())
        if tier == 0 and rows:
            from flliper.srt.layers.moe import formhp_lent_heat as LH

            lend = LH.lend_now()
            rows = rows if lend is None else [r for r in rows if int(r) < int(lend.boot_rows(l))]
        return bool(rows)

    def forget(self, l: int, tier: int) -> None:
        """The copy that lay there for this card is not to be had any more: somebody else has taken its row. (The next look asks for a new one. Without that the card waited for a copy that was gone, for good.)"""
        from flliper.srt.layers.moe.formhp_bufswap_exec import STATS

        if self.done.pop((int(l), int(tier)), None) is not None:
            STATS["ram_copies_lost"] = STATS.get("ram_copies_lost", 0) + 1

    def _row_for(self, k: Tuple[int, int], free: Sequence[int]) -> Optional[int]:
        """The free RAM row the 5090's coldest goes to: one its driver knows; where there is none, another one, if FORMHP-RAM-FAR has a place for it now. (The other cards bring theirs themselves.)"""
        if not free or k[1] % UP != 0 or self.out is None or getattr(self.out, "stream", None) is None:
            return free[0] if free else None
        far, rows = RFAR.mine(), self.drv.store.cpu[k[0]]
        r = next((r for r in free if not far.far(rows[r])), None)
        if r is None and (far.off or far.room() > 0):
            r = free[0]
        if r is None:
            from flliper.srt.layers.moe.formhp_bufswap_exec import STATS

            STATS["ram_far_waits"] = STATS.get("ram_far_waits", 0) + 1
        return r

    def _out_failed(self, tier: int, exc: BaseException) -> None:
        bad = getattr(self.out, "bad", None)
        if bad is not None:                                                    # (while it rests its coldest experts come from the checkpoint)
            bad.add(tier, f"{type(exc).__name__}: {str(exc)[:200]}")

    def adopt(self, T: Any) -> int:
        """Scheduler thread: the finished reads become standby rows. -> rows adopted."""
        from flliper.srt.layers.moe.formhp_bufswap_exec import STATS

        n = 0
        for k, (e, r, fut, t0) in list(self.run.items()):
            if not fut.done():
                continue
            # the row's old bytes are gone since the request: whatever a switch has noted for it meanwhile (the expert that LEFT it) is not there any more
            self.drv.holder.setdefault(k[0], {}).pop(r, None)                  # (in front of the next line: that is all that would remember it)
            del self.run[k]
            exc, sl = fut.exception(), self.src.get(k, -1)
            if sl >= 0 and (int(np.asarray(T)[k[0], e]) != k[1] % UP or int(np.asarray(self.drv.executor.tables.slot_of[k[0]])[e]) != sl):
                STATS["ram_outs_late"] = STATS.get("ram_outs_late", 0) + 1     # it left that card row while the row was read, or before (a copy may wait for a place): the bytes are not taken, and a card that
                continue                                                       # did not find him any more says nothing about its way -- one such answer took the way from it until the next start
            if isinstance(exc, LN.NotKept):                                    # answered long ago, nobody knows with what: this one is asked for again, and the way is as good as it was
                STATS["ram_outs_not_kept"] = STATS.get("ram_outs_not_kept", 0) + 1
                continue
            if exc is not None:                                                # the row keeps its open window: nobody reads it, the next full write closes it
                if sl >= 0:
                    self._out_failed(k[1] % UP, exc)
                else:
                    logger.warning("%s layer %d expert %d into CPU row %d failed: %s: %s", MARK, k[0], e, r, type(exc).__name__, exc)
                continue
            self.drv.store.write_cpu_finish(k[0], r, SimpleNamespace(sg=1.0, su=1.0, sd=1.0))
            if int(np.asarray(T)[k[0], e]) == TIER_CPU:                        # it went to the CPU another way meanwhile: a complete, unclaimed row
                continue
            self.drv.holder.setdefault(k[0], {})[r] = e
            self.done[k] = e
            n += 1
            STATS["ram_refills"] = STATS.get("ram_refills", 0) + 1
            if sl >= 0:
                STATS["ram_outs"] = STATS.get("ram_outs", 0) + 1
                good = getattr(getattr(self.out, "bad", None), "good", None)
                if good is not None:
                    good(k[1] % UP)
            STATS["ram_refill_ms_sum"] = STATS.get("ram_refill_ms_sum", 0.0) + (time.monotonic() - t0) * 1e3
        return n


def ram_source_of(drv: Any, places_of: Callable[[int, int], Any]) -> Callable[[Tuple[int, int], Any, int], bool]:
    """``FormStore.ram_source`` of this host: the record of an expert that lives in a CPU row, copied from the row into the ring slot (GIL released). The row's
    write sequence is even before and unchanged after the copy (nobody wrote it meanwhile); anything else = False, the store reads the file."""
    def src(key: Tuple[int, int], extents: Any, dst: int) -> bool:
        l, e = int(key[0]), int(key[1])
        try:
            t = drv.executor.tables
            if int(np.asarray(t.tier_of[l])[e]) != TIER_CPU:
                return False
            r = int(np.asarray(t.cpu_row[l])[e])
            store = drv.store
            if r < 0 or not drv._row_backed(l, r):
                return False
            q = store.row_seq(l, r)
            if q & 1:
                return False
            row = store.cpu[l][r]
            at_of = {(off, n): (part, at) for off, n, part, at in places_of(l, e)}
            if len(at_of) != len(extents):
                return False
            moves = []
            for _fd, off, nb, at in extents:
                got = at_of.get((int(off), int(nb)))
                if got is None:
                    return False
                t_ = row.gu if got[0] == "gu" else row.down
                if got[1] + int(nb) > int(t_.numel()) * int(t_.element_size()):
                    return False
                moves.append((int(dst) + int(at), int(t_.data_ptr()) + got[1], int(nb)))
            for d, s, n in moves:
                ctypes.memmove(d, s, n)
            return store.row_seq(l, r) == q
        except Exception as exc:  # noqa: BLE001 -- named once; the file has every record
            if not getattr(src, "said", False):
                src.said = True
                logger.warning("%s RAM source: %s: %s -- that record comes from the file", MARK, type(exc).__name__, exc)
            return False
    return src


def attach_ram_source(drv: Any) -> bool:
    """The host's form store takes the bytes of a CPU expert from its row (``FLLIPER_FORMHP_RAM_SOURCE=0`` = from the file, as before)."""
    fs = getattr(drv, "form_marlin", None)
    if fs is None or getattr(fs, "extents", None) is None or str(os.environ.get("FLLIPER_FORMHP_RAM_SOURCE", "1")).strip().lower() in ("0", "false", "off", "no"):
        return False
    try:

        rd = EF.current().ops.cpu_row_reader(os.path.dirname(os.path.dirname(str(fs.path))))
        fs.ram_source = ram_source_of(drv, rd.places_of)
        rd.close()
    except Exception as exc:  # noqa: BLE001 -- named; the file serves every record
        logger.warning("%s RAM source not attached: %s: %s", MARK, type(exc).__name__, exc)
        return False
    logger.info("%s RAM source ON: a CPU expert's way onto a card starts at its row in RAM, not at the NVMe (FLLIPER_FORMHP_RAM_SOURCE=0 = off)", MARK)
    return True
