# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PASS-TALLY: a prompt pass checks itself -- every expert a row asked for has to be computed once, by one card or the processor.

WHY. A window's result is a sum over the parts of up to five cards and the processor. Who computes which expert is decided in several places (the tier table, the prompt's cold share, the relief of the slow
seats, the experts nobody was expected to ask for and that are streamed after all), and a part that is missing or counted twice leaves no trace in the sum: the answer is a little off, or a lot, and the next
pass over the same prompt is right again.

WHAT. Every call of an experts' kernel is counted by what it was HANDED: a place other than -1, behind all masks. A lookup is a row's j-th expert; it counts 1 in the row's digit j, base 4, and the router's
weight of the lookup is added up beside it -- both in one FP64 a row (:func:`tally`). At the end of the pass each partner card lays its counts into the shared folder, the host adds up what everybody
computed and holds it against what the router asked for: every digit 1, the weights' sum the router's. Rows without experts (padded or masked: id -1) ask for nothing on either side. Not one number of it is
rounded, so one pass is enough to see one missing lookup.

NOT COUNTED: what runs from a recorded body, where no Python passes by. A partner that serves a prompt's pieces that way (the V100s) lays down no counts: what it was asked is taken as computed, and the line
names it. A piece of a prompt no longer than a decode round, and decode itself, are recorded on every partner and not looked at here; what a partner takes off the processor there is counted by FORMHP-RAM-SHARE, round by round.

``FLLIPER_FORMHP_PASS_TALLY=n`` (also in the switch file, read at every pass, on every card): the prompt passes whose round number n divides; 1 (default) = every one, 0 = none. A wrong sum is an ERROR with
the round, the layer, the row, the lookup, its expert and where it lay, and what each card counted, and ends the answers of its rows (formhp_wrong_sum).

COST. During a window the calls are only noted; at its end one kernel of the exchange library counts all parts together, straight into pinned memory (formhp_csrc/formhp_round_tally.cuh
``formhp_pass_tally_kernel``), behind the window's own work. Where there is no such library, or a table is of another kind, some twenty-five calls from Python do the same: that was a millisecond of the pass's
thread a window (measured on the 422B: 29 to 38 ms a pass of 36 layers). Nothing waits for the card or for a partner, a thread looks at the counts once the pass is through. The line about good passes names what
the thread of the pass spent on it.

The idea is that of checksums over a distributed sum (algorithm-based fault tolerance, Huang and Abraham 1984); a count needs no tolerance."""
from __future__ import annotations

import contextlib
import ctypes
import json
import logging
import math
import os
import queue
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from flliper.srt import formhp_round_tally as _rt
from flliper.srt.formhp_placement import TIER_CPU

logger = logging.getLogger(__name__)

MARK, ENV = "FORMHP-PASS-TALLY", "FLLIPER_FORMHP_PASS_TALLY"
#: != 0: the counting kernel's simulation takes windows on the processor, too, with so many threads (tests)
KERNEL_THREADS = 0
MAGIC = b"PASSTLY1"
#: pinned memory is taken in blocks of this size and used again by the passes behind
BLOCK = 4 << 20
#: the host's thread looks this long for the partners' counts in the first pass of a start, for all of them at once; a line about passes without a fault: the first, then one in so many
WAIT_S, SAY_EVERY = 5.0, 64
#: ... this long for a card it has seen before (the counts of all came 2 to 32 ms behind the host's in fourteen starts), ...
AGAIN_S = 1.0
#: ... and only this long for one that laid down none in the last pass as wide as this one: it serves them recorded, and the wide ones not. If its counts come after all, only later, they are found at the next look
#: (:func:`_late`), and it is waited for again
SILENT_S = 0.05
#: a partner's file belongs to the host's pass of the same number when both began within this time (another start of the server counts its rounds from 0 again)
SAME_PASS_S = 60.0
#: the weights of a row's lookups, added up by several cards, may lie this far from the router's sum
WEIGHT_TOL = 1e-4

#: the pass that is being counted on this thread (``.p``); there is none most of the time
_HERE = threading.local()

#: who else may want to look at a pass (formhp_pass_sketch): each is asked at its first window, (host, rank, round, rows, pieces, short) -> a :class:`Pass` of its own or None
MAKERS: List[Callable[..., Optional["Pass"]]] = []

#: why a window's counts have no place a kernel may write to
NO_LOCKED = "no page-locked memory for what the card writes"

_BASE: Dict[Any, torch.Tensor] = {}
_FREE: List[torch.Tensor] = []
#: blocks the card was never seen through with (its event could not be recorded or asked): it may still write there, so nobody gets them again and they are not given back either
_HELD: List[torch.Tensor] = []
_JOBS: "queue.SimpleQueue[Tuple[Pass, Any]]" = queue.SimpleQueue()
_STATE: Dict[str, Any] = {"thread": None, "said": set(), "silent": {}, "passes": 0, "windows": 0, "lookups": 0, "wrong": 0, "ended": 0, "through": 0}


def now() -> Optional["Pass"]:
    """The pass this thread is in, if it is counted."""
    return getattr(_HERE, "p", None)


def up_to_here() -> Callable[[], bool]:
    """-> says whether every pass that has ended by now has been judged, or will not be (:func:`formhp_wrong_sum.judged`). (The pass that is under way on another thread has no rows anybody could keep yet.)"""
    n = _STATE.get("ended", 0)
    return lambda: _STATE.get("through", 0) >= n


def _number(name: str, default: int) -> int:
    text = str(os.environ.get(name, "") or default).strip().lower()
    if text in ("off", "no", "false"):
        return 0
    try:
        return int(text)
    except ValueError:
        return default


def _folder() -> str:
    """What every rank of this server sees and nobody else needs."""
    d = str(os.environ.get("FLLIPER_FORMHP_SHM_DIR", "") or "").strip()
    return os.path.join(d, "formhp-pass-tally") if d else ""


def _say_once(text: str) -> None:
    if text not in _STATE["said"]:
        _STATE["said"].add(text)
        logger.warning("%s %s", MARK, text)


def _unjudged(p: "Pass", why: str) -> None:
    """A pass nobody vouches for is no good one: it says so, and the line about the good ones has their number. (Where there is no page-locked memory it is every pass: the first says so, and one in :data:`SAY_EVERY`.)"""
    n = _STATE["unjudged"] = _STATE.get("unjudged", 0) + 1
    if NO_LOCKED in why:
        _say_once(f"passes are not judged: {why}")
        if n % SAY_EVERY == 0:
            logger.warning("%s %d passes not judged so far, %d judged: %s", MARK, n, _STATE["passes"], why)
        return
    logger.warning("%s round=%d rows=%d not judged (%d so far, %d judged): %s", MARK, p.round, p.head["rows"], n, _STATE["passes"], why)


def tally(slots: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """fp64 ``[.., rows]`` of ``[.., rows, k]`` places and weights: 4 times the row's lookups (digit j, base 4 = its j-th one; a place of -1 is none) plus the sum of their weights (below 4)."""
    k = int(slots.shape[-1])
    base = _BASE.get((slots.device, k))
    if base is None:
        base = _BASE[(slots.device, k)] = to_stay(4.0 ** torch.arange(1, k + 1, dtype=torch.float64), slots.device)
    return torch.where(slots >= 0, w + base, 0.0).sum(-1)


def to_stay(x: torch.Tensor, device: Any) -> torch.Tensor:
    """A small table for this and all later passes on ``device``: not out of the pass's pool, and the thread does not wait for the card."""
    from flliper.srt import formhp_blocking_sync, formhp_pfpool

    with formhp_pfpool._outside_route():
        return formhp_blocking_sync.h2d_small(x, device)


def _follows(a: torch.Tensor, b: torch.Tensor) -> bool:
    """``b``'s rows lie right behind ``a``'s in the same memory."""
    k = int(a.shape[1])
    return (a.dtype == b.dtype and a.device == b.device and int(b.shape[1]) == k and a.stride() == b.stride() == (k, 1)
            and int(b.data_ptr()) == int(a.data_ptr()) + int(a.numel()) * int(a.element_size()) and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr())


def joined(calls: Sequence[Tuple[int, torch.Tensor, torch.Tensor]]) -> List[Tuple[int, torch.Tensor, torch.Tensor]]:
    """The calls (first row, places, weights) with those made one: a table handed to the kernel sub-chunk after sub-chunk is one table."""
    out: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
    for at, slots, w in calls:
        if out:
            a, s0, w0 = out[-1]
            n = int(s0.shape[0])
            if a + n == at and _follows(s0, slots) and _follows(w0, w):
                size = (n + int(slots.shape[0]), int(s0.shape[1]))
                out[-1] = (a, s0.as_strided(size, s0.stride(), s0.storage_offset()), w0.as_strided(size, w0.stride(), w0.storage_offset()))
                continue
        out.append((at, slots, w))
    return out


def taken_over(plan: Any) -> List[int]:
    """The experts the partner cards compute for somebody else in a relief's plan, in the order of its ``owners``: a slow seat's, those in host RAM, the host's own ones it lent (FORMHP-PF-OWN)."""
    return [*(plan.experts or ()), *(plan.cpu_experts or ()), *(getattr(plan, "own_experts", None) or ())]


class _Window:
    """One layer's window (a partner: one piece of it) between its rows' arrival and its result."""

    __slots__ = ("layer", "chunk", "rows", "h", "parts", "who")

    def __init__(self, layer: int, chunk: int, h: torch.Tensor):
        self.layer, self.chunk, self.rows, self.h = int(layer), int(chunk), int(h.shape[0]), h
        self.parts: Dict[str, List[Tuple[int, torch.Tensor, torch.Tensor]]] = {}       # who -> its calls: (first row, places, weights)
        self.who = ""           # the name the streamed experts' calls go by at the moment


class Pass:
    """One prompt pass under way on this card."""

    book: Any = None                    # formhp_wrong_sum: who is in this pass

    def __init__(self, host: bool, rank: int, round_no: int, rows: int, chunks: int):
        self.host, self.rank, self.round = bool(host), int(rank), int(round_no)
        self.failed, self.blocks, self.used = "", [], []
        self.index: List[List[Any]] = []
        self.dense: List[Tuple[int, int, int]] = []         # a partner that gets only the rows with an expert of its own: (layer, chunk, rows of the piece before that)
        self.tiers: List[Tuple[int, Any, Any]] = []         # host: (from this layer on, the table's sign, its copies: tier, slot, row in host RAM)
        self.shares: Dict[int, Tuple[Any, Any, Any]] = {}   # host: layer -> (the relief's plan, the cold rows by card, the dropped rows)
        self.head: Dict[str, Any] = dict(t=time.time(), rank=self.rank, round=self.round, rows=int(rows), chunks=int(chunks), pid=os.getpid())
        self.peers: Tuple[int, ...] = ()            # host: the ranks this pass's requests go to
        self.codes: Dict[int, Tuple[int, int]] = {}             # host: rank -> (the code of its experts in the tier table, its card's number in the shares)
        self.open_: Optional[_Window] = None
        self.calls: Any = None                      # what the counting kernel is told of a window
        self.ms = 0.0
        self.lock = threading.Lock()                # (the processor's part comes from its own thread)
        self.on_card = False                        # a card was given room in the blocks: nobody else gets them before it is through

    # -- on the pass's thread ---------------------------------------------------------------------------------------------------
    def _keep(self, name: str, layer: int, chunk: int, x: torch.Tensor) -> None:
        """A copy of ``x`` on the host, there once the card is through with the pass."""
        block, at, n = self._room(name, layer, chunk, x.dtype, x.shape, bool(x.is_cuda))
        block[at:at + n].view(x.dtype).view(x.shape).copy_(x, non_blocking=True)

    def _room(self, name: str, layer: int, chunk: int, dtype: Any, shape: Sequence[int], cuda: bool) -> Tuple[torch.Tensor, int, int]:
        """Room on the host for one more entry: (its block, from this byte on, so many). In a process with a card every block is page-locked, whoever asks first: the processor's part comes from its own thread,
        often in front of the card's, and both share the block. A kernel that writes into ordinary memory does not fail where the driver resolves its faults, it stands at every one of them."""
        n = math.prod(int(v) for v in shape) * int(dtype.itemsize)
        need = -(-n // 64) * 64
        with self.lock:
            self.on_card = self.on_card or cuda
            if not self.blocks or self.used[-1] + need > int(self.blocks[-1].numel()):
                size, pin = max(BLOCK, need), cuda or torch.cuda.is_available()
                block = _FREE.pop() if _FREE and size == BLOCK else None
                if block is None and pin:
                    from flliper.srt.formhp_capture_gate import gated_pin

                    block = gated_pin(torch.empty, (size,), dtype=torch.uint8, what="pass_tally")
                self.blocks.append(torch.empty((size,), dtype=torch.uint8) if block is None else block)
                self.used.append(0)
            at, b = self.used[-1], len(self.blocks) - 1
            self.used[-1] += need
            self.index.append([name, int(layer), int(chunk), str(dtype).split(".")[-1], [int(v) for v in shape], b, at])
            return self.blocks[b], at, n

    def _written_by_kernel(self, name: str, layer: int, chunk: int, dtype: Any, shape: Sequence[int], cuda: bool) -> int:
        """The address of room for one more entry that a kernel writes itself. An ordinary block (there was no page-locked memory left) is refused: a card's copy into it would do, its kernel must not have it.
        The pass is not judged then: a window left out alone would look like lookups nobody computed."""
        block, at, _n = self._room(name, layer, chunk, dtype, shape, cuda)
        if cuda and not block.is_pinned():
            raise RuntimeError(NO_LOCKED)
        return int(block.data_ptr()) + at

    def _try(self, fn: Callable[..., None], *args: Any) -> None:
        if self.failed:
            return
        t0 = time.perf_counter()
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001 -- an instrument
            self.failed = f"{fn.__name__}: {type(exc).__name__}: {str(exc)[:160]}"
        self.ms += (time.perf_counter() - t0) * 1e3

    def open(self, layer: int, chunk: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, dense: Optional[int] = None) -> None:
        """The rows of a window (or of a piece) are there: ``h`` ``[rows, channels]``, the experts they ask for and the router's weights. ``dense``: the piece had so many rows before the ones without an expert
        of this card were left out."""
        self._try(self._open, layer, chunk, h, ids, w, dense)

    def _open(self, layer: int, chunk: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, dense: Optional[int]) -> None:
        self.open_ = win = _Window(layer, chunk, h)
        if dense is not None:
            self.dense.append((int(layer), int(chunk), int(dense)))
        if self.host:
            win.parts["want"] = [(0, ids, w)]

    def part(self, who: str, h: Optional[torch.Tensor], slots: torch.Tensor, w: torch.Tensor, y: Optional[torch.Tensor] = None) -> None:
        """One call of an experts' kernel: the rows ``h`` (a slice of the window's; None = all of them) with the places and weights ``[rows, k]`` it was handed, and what it gave."""
        self._try(self._part, who, h, slots, w, y)

    def _part(self, who: str, h: Optional[torch.Tensor], slots: torch.Tensor, w: torch.Tensor, y: Optional[torch.Tensor]) -> None:
        win = self.open_
        if win is None:
            return
        n, at = int(slots.shape[0]), 0
        if h is not None and n < win.rows:
            at, off = divmod(int(h.data_ptr()) - int(win.h.data_ptr()), int(win.h.shape[1]) * int(win.h.element_size()))
            if off or not 0 <= at <= win.rows - n:
                raise ValueError(f"{who}: {n} rows that are none of the window's {win.rows}")
        elif n != win.rows:
            raise ValueError(f"{who}: {n} rows, the window has {win.rows}")
        win.parts.setdefault(who, []).append((at, slots, w))

    def rows_of(self, who: str, tok: torch.Tensor, slots: torch.Tensor, w: torch.Tensor, y: Optional[torch.Tensor], layer: int, at: int = 0) -> None:
        """The processor's part: the rows ``tok`` of the window alone, on the host, from its own thread. ``at``: the job's number where a window has several (one a range)."""
        self._try(self._rows_of, who, tok, slots, w, y, layer, at)

    def _rows_of(self, who: str, tok: torch.Tensor, slots: torch.Tensor, w: torch.Tensor, y: Optional[torch.Tensor], layer: int, at: int = 0) -> None:
        self._keep(who + ".rows", layer, at, tok.to(torch.int32))
        self._keep(who + ".some", layer, at, tally(slots, w))

    def note(self, name: str, x: Optional[torch.Tensor]) -> None:
        """The window's rows at one more point: nothing to count."""

    def chosen(self, layer: int, blocks: torch.Tensor) -> None:
        """The blocks a sparse layer chose for every row ``[rows, most]``, -1 = none: nothing to count."""

    def asks(self, indexer: Any, x: torch.Tensor, positions: torch.Tensor) -> None:
        """A sparse layer is about to make its questions to the blocks out of the rows ``x``: nothing to count."""

    def asked(self, layer: int, q: torch.Tensor, keys: torch.Tensor, first: int, rows: int) -> None:
        """... and has held the ones of its rows from ``first`` on of ``rows`` against the blocks' ``keys``: nothing to count."""

    def scored(self, layer: int, scores: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, first: int, rows: int, k: int) -> None:
        """In front of a sparse layer's choice of ``k`` blocks a row: the blocks' numbers ``[some rows, blocks]`` (a row sees those from ``starts`` to ``ends``), the pass's rows from ``first`` on of ``rows``: nothing to
        count."""

    def shut(self, out: torch.Tensor) -> None:
        """The window's result is there (a partner: the piece's answer as it is sent)."""
        self._try(self._shut, out)
        self.open_ = None

    def _by_kernel(self, win: _Window) -> bool:
        """The window counted by one launch of the exchange library, straight into the host's memory. False: not possible here (no library, a table of another kind), nothing was done."""
        lib, cuda = _rt.pass_kernel(), bool(win.h.is_cuda)
        if lib is None or not win.rows or not (cuda or KERNEL_THREADS):
            return False
        names = list(win.parts) or ["own"]          # (a compact piece without a row for this card: nothing in any row)
        if self.calls is None:
            self.calls = (_rt.PassCallC * _rt.PASS_CALLS)()
        n = 0
        for p, calls in enumerate(win.parts.values()):
            for at, slots, w in calls:
                if (n == _rt.PASS_CALLS or slots.dtype is not torch.int32 or w.dtype is not torch.float32 or bool(slots.is_cuda) is not cuda or slots.shape != w.shape
                        or not (slots.is_contiguous() and w.is_contiguous())):
                    return False
                c, n = self.calls[n], n + 1
                c.slots, c.w, c.part, c.first, (c.rows, c.topk) = slots.data_ptr(), w.data_ptr(), p, at, slots.shape
        t = _rt.PassC(n_calls=n, parts=len(names), rows=win.rows)
        t.out = self._written_by_kernel(",".join(names) + ".tally", win.layer, win.chunk, torch.float64, (len(names), win.rows), cuda)
        if self.host:
            want = win.parts["want"][0][1]
            t.ids, t.want, t.ids_topk = self._written_by_kernel("ids", win.layer, win.chunk, torch.int16, want.shape, cuda), want.data_ptr(), int(want.shape[1])
        rc = lib.formhp_pass_tally_launch(ctypes.addressof(t), ctypes.addressof(self.calls), KERNEL_THREADS, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream if cuda else 0))
        if rc != 0:
            raise RuntimeError(f"the counting kernel was refused: {rc}")
        return True

    def _shut(self, out: torch.Tensor) -> None:
        win = self.open_
        if win is None or self._by_kernel(win):
            return
        whole: Dict[Any, List[Tuple[str, torch.Tensor, torch.Tensor]]] = {}
        for who, calls in win.parts.items():
            calls = joined(calls)
            at, slots, w = calls[0]
            if len(calls) == 1 and int(slots.shape[0]) == win.rows:             # all rows, one table: counted together with the others of this kind
                whole.setdefault((slots.device, int(slots.shape[1])), []).append((who, slots, w))
                continue
            got = torch.zeros(win.rows, dtype=torch.float64, device=slots.device)
            for at, slots, w in calls:
                got[at:at + int(slots.shape[0])] += tally(slots, w)
            self._keep(who + ".tally", win.layer, win.chunk, got[None])
        for same in whole.values():
            slots, w = (torch.stack([x[j].to(kind) for x in same]) for j, kind in ((1, torch.int32), (2, torch.float32)))
            self._keep(",".join(x[0] for x in same) + ".tally", win.layer, win.chunk, tally(slots, w))
        if self.host:
            self._keep("ids", win.layer, win.chunk, win.parts["want"][0][1].to(torch.int16))
        elif not win.parts:                                                     # (a compact piece without a row for this card)
            self._keep("own.tally", win.layer, win.chunk, torch.zeros((1, win.rows), dtype=torch.float64, device=win.h.device))

    def who(self, layer: int, tier_map: Any, peers: Sequence[int], codes: Dict[int, Tuple[int, int]], window: Any, cold: Any, dropped: Any = ()) -> None:
        """Host only, as the window of ``layer`` opens: where every expert lies; the ranks the requests go to, each with the code of its experts and its card's number; the experts a partner takes over
        (``window``, the relief's); the rows in host RAM by the card that streams them (``cold``) and those nobody streams because no lookup is expected (``dropped``)."""
        self._try(self._who, layer, tier_map, peers, codes, window, cold, dropped)

    def _who(self, layer: int, tier_map: Any, peers: Sequence[int], codes: Dict[int, Tuple[int, int]], window: Any, cold: Any, dropped: Any) -> None:
        posted = getattr(tier_map, "_posted", None)
        sign = (id(tier_map), getattr(tier_map, "version", None), id(posted) if posted is not None and not posted.confirmed else None)
        if not self.tiers or self.tiers[-1][1] != sign:                         # (the table stands while a pass runs: one copy)
            tables = tier_map.host_tables()
            if sign[2] is not None:
                # a switch that a RUN announced went out at its end: every card has it from this pass on, the host's copies follow when all have answered
                from flliper.srt.layers.moe.formhp_control import overlay_tables, posted_cells_for

                cells = posted_cells_for(tier_map, True)
                if cells is not None:
                    tables = overlay_tables(tables, cells)
            self.tiers.append((int(layer), sign, tuple(t.numpy().copy() for t in tables)))
        self.peers, self.codes = tuple(int(x) for x in peers), dict(codes)
        self.shares[int(layer)] = (getattr(getattr(window, "staged", None), "plan", None), cold, tuple(dropped or ()))

    def table(self, layer: int) -> Optional[Tuple[Any, Any, Any]]:
        """(tier, slot, row in host RAM) of every expert of ``layer`` as its window opened: the table the cards sum with."""
        got = [t for t in self.tiers if t[0] <= layer]
        return tuple(x[layer] for x in got[-1][2]) if got else None

    def asked_of(self, rank: int, layer: int) -> Any:
        """The experts of ``layer`` card ``rank`` was to compute, as the host saw it: its own, the ones it streams from host RAM, the ones it took over from a slow seat. None = no table."""
        import numpy as np

        table, (code, card) = self.table(layer), self.codes.get(rank, (-1, -1))
        if table is None:
            return None
        plan, cold, _dropped = self.shares.get(layer, (None, None, ()))
        mine = np.asarray(table[0]) == code
        for e, owner in zip(taken_over(plan), [*(plan.owners or ())]) if plan is not None else ():
            mine[e] = owner == card
        rows = (cold or {}).get(card)
        if rows:
            mine |= (np.asarray(table[0]) == TIER_CPU) & np.isin(np.asarray(table[2]), np.asarray(list(rows)))
        return mine

    def done(self) -> None:
        """On the thread behind, the card through with the pass: a partner's counts go into the shared folder, the host looks."""
        if self.host:
            _look(self)
            return
        home = _folder()
        os.makedirs(home, exist_ok=True)
        write(os.path.join(home, f"{self.round:08d}_r{self.rank}"), self, lambda name: name.endswith(".tally"))

    def end(self) -> None:
        """The pass's last window is over: its counts are looked at once the card is through with it."""
        if now() is self:
            _HERE.p = None
        self.open_ = None
        event = None
        if self.on_card:
            try:
                event = torch.cuda.Event()
                event.record()
            except Exception as exc:  # noqa: BLE001 -- an instrument
                self.failed, event = f"end: {type(exc).__name__}: {str(exc)[:160]}", None
                _HELD.extend(self.blocks)           # nobody will be able to say when the card is through with them
                self.blocks, self.used, self.index = [], [], []
        if _STATE["thread"] is None:
            _STATE["thread"] = threading.Thread(target=_behind, name="formhp-pass-tally", daemon=True)
            _STATE["thread"].start()
        _STATE["ended"] = _STATE.get("ended", 0) + 1
        _JOBS.put((self, event))


@contextlib.contextmanager
def named(who: str) -> Iterator[None]:
    """The streamed experts' calls in here go by the name ``who``."""
    p = now()
    win = p.open_ if p is not None else None
    if win is None:
        yield
        return
    was, win.who = win.who, who
    try:
        yield
    finally:
        win.who = was


class Watched:
    """An experts' call that is looked at while a pass is counted. It stays in place behind the first one: one look a call."""

    def __init__(self, fn: Any, who: str):
        self.fn, self.who_ = fn, who

    def __call__(self, *args: Any, **kw: Any) -> Any:
        y = self.fn(*args, **kw)
        p = now()
        if p is not None and p.open_ is not None:
            h, slots, w = args[-3:]                                     # (block or layer, rows, places, weights)
            p.part(p.open_.who or self.who_, h, slots, w, y)
        return y

    def __getattr__(self, name: str) -> Any:
        return getattr(self.fn, name)


def watch(owner: Any, name: str, who: str) -> None:
    """``owner.name`` (nothing where there is none) is an experts' call: from here on its calls are seen."""
    fn = getattr(owner, name, None) if owner is not None else None
    if fn is not None and not isinstance(fn, Watched):
        setattr(owner, name, Watched(fn, who))


def plain(fn: Any) -> Any:
    """The experts' call itself, whoever looks at it. Who asks WHICH call he has -- by name, with ``is`` -- has to ask this one: from the first counted pass on its owner holds a :class:`Watched`."""
    while isinstance(fn, Watched):
        fn = fn.fn
    return fn


def past(fn: Any, h: torch.Tensor, slots: torch.Tensor, w: torch.Tensor) -> None:
    """Experts that ``fn`` stands for were computed by another way than by calling it: the same look, with what that way was handed. Nothing where nobody watches ``fn``."""
    p = now()
    if isinstance(fn, Watched) and p is not None and p.open_ is not None:
        p.part(p.open_.who or fn.who_, h, slots, w)


def mark() -> Any:
    """Where the count of the window under way stands: what is counted behind it can be taken back (:func:`back`)."""
    p = now()
    win = p.open_ if p is not None else None
    return None if win is None else (win, {who: len(calls) for who, calls in win.parts.items()})


def back(at: Any) -> None:
    """The calls counted since ``at`` (:func:`mark`) came to nothing, their sums are thrown away: somebody else computes those lookups and is counted for them. Left in, they would count twice; and tables of two devices under one name
    are nothing the count can add up, so the whole pass went without a verdict."""
    p = now()
    if at is None or p is None or p.open_ is not at[0]:
        return
    win, had = at
    for who in list(win.parts):
        del win.parts[who][had.get(who, 0):]
        if not win.parts[who]:
            del win.parts[who]


def recording() -> bool:
    """A graph is being recorded on this stream: what runs now runs again without Python."""
    return torch.cuda.is_available() and torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()


def window(host: bool, rank: int, round_no: int, layer: int, rows: int, chunks: int, short: bool = False) -> Optional[Pass]:
    """Asked by every prompt window at its first rows: the pass it belongs to, or None. Layer 0 begins one. Host and partners decide alike, by the round's number. ``short``: a piece no longer than a decode
    round, whose windows the partners serve from recorded bodies."""
    p = now()
    if layer == 0:
        if p is not None:                                               # (a pass that did not reach its last window)
            p.failed = p.failed or "left before its last window"
            p.end()
        p, every = None, _number(ENV, 1)
        if recording():
            _HERE.p = None
            return None
        for make in MAKERS:
            p = p or make(host, rank, round_no, rows, chunks, short)
        if p is None and every > 0 and not int(round_no) % every and _folder() and not short:
            p = Pass(host, rank, round_no, rows, chunks)
        if p is not None and host:
            from flliper.srt import formhp_wrong_sum as _sums       # (the host's; the partners' processes never come here)

            p.book = _sums.latest()                                 # whose rows these are, should they not come out
        _HERE.p = p
    return p if p is not None and p.round == int(round_no) else None


# -- behind the pass, on a thread of its own ------------------------------------------------------------------------------------
def _entries(p: Pass) -> List[Tuple[str, int, int, Any]]:
    """What was kept, as numpy arrays: (name, layer, chunk, values)."""
    raw = [b.numpy() for b in p.blocks]
    out = []
    for name, layer, chunk, dtype, shape, b, at in p.index:
        n = 1
        for d in shape:
            n *= d
        out.append((name, layer, chunk, raw[b][at:at + n * _SIZE[dtype]].view(_NUMPY[dtype]).reshape(shape)))
    return out


def apart(entries: Sequence[Tuple[str, int, int, Any]]) -> List[Tuple[str, int, int, Any]]:
    """The same, the parts that were counted together (``a,b.tally``, one line of the array each) one by one."""
    out = []
    for name, layer, chunk, x in entries:
        if name.endswith(".tally"):
            out += [(who + ".tally", layer, chunk, x[j]) for j, who in enumerate(name[:-6].split(","))]
        else:
            out.append((name, layer, chunk, x))
    return out


_NUMPY = {"float64": "<f8", "float32": "<f4", "int64": "<i8", "int32": "<i4", "int16": "<i2"}
_SIZE = {k: int(v[2:]) for k, v in _NUMPY.items()}


def write(path: str, p: Pass, names: Optional[Callable[[str], bool]] = None, more: Optional[Dict[str, Any]] = None) -> int:
    """The pass in one file: its arrays (``names``: which), then the head with their places (and ``more``), its length and :data:`MAGIC`. -> bytes"""
    at, index = 0, []
    with open(path + ".part", "wb") as f:
        for name, layer, chunk, x in _entries(p):
            if names is not None and not names(name):
                continue
            index.append([name, layer, chunk, x.dtype.str, list(x.shape), at])
            f.write(memoryview(x).cast("B") if x.size else b"")
            pad = -int(x.nbytes) % 8
            f.write(bytes(pad))
            at += int(x.nbytes) + pad
        text = json.dumps(dict(more or {}, head=dict(p.head, failed=p.failed), dense=p.dense, index=index)).encode()
        f.write(text)
        f.write(len(text).to_bytes(8, "little") + MAGIC)
    os.replace(path + ".part", path)
    return at + len(text) + 16


def read(path: str) -> Dict[str, Any]:
    """A file of :func:`write`: ``head``, ``dense`` and ``x``: [(name, layer, chunk, values)]."""
    import numpy as np

    raw = np.fromfile(path, np.uint8)
    if raw.size < 16 or raw[-8:].tobytes() != MAGIC:
        raise ValueError(f"{path}: no file of a counted pass")
    n = int.from_bytes(raw[-16:-8].tobytes(), "little")
    got = json.loads(raw[-16 - n:-16].tobytes())
    got["x"] = []
    for name, layer, chunk, dtype, shape, at in got.pop("index"):
        size = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
        got["x"].append((name, layer, chunk, raw[at:at + size].view(dtype).reshape(shape)))
    return got


def by_layer(entries: Sequence[Tuple[str, int, int, Any]], name: str) -> Dict[int, List[Any]]:
    """The arrays ``name`` of every layer, piece after piece."""
    out: Dict[int, List[Tuple[int, Any]]] = {}
    for n, layer, chunk, x in entries:
        if n == name:
            out.setdefault(layer, []).append((chunk, x))
    return {k: [x for _c, x in sorted(v, key=lambda p: p[0])] for k, v in out.items()}


def verdict(p: Pass, partners: Dict[int, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """What everybody computed against what the router asked for. ``partners``: rank -> its file. -> (the rows that do not come out, one entry a row; figures)"""
    import numpy as np

    mine = apart(_entries(p))
    want, ids = by_layer(mine, "want.tally"), by_layer(mine, "ids")
    counts: Dict[int, Dict[str, Any]] = {k: {} for k in want}                 # layer -> who -> [rows]
    for name, layer, _chunk, x in mine:
        if name.endswith(".tally") and name != "want.tally":
            counts[layer][name[:-6]] = counts[layer].get(name[:-6], 0.0) + x
    some = by_layer(mine, "cpu.some")
    for layer, rows in by_layer(mine, "cpu.rows").items():
        c = counts[layer].setdefault("cpu", np.zeros(len(want[layer][0])))
        for r, x in zip(rows, some[layer]):
            np.add.at(c, r, x)
    wrong: List[Dict[str, Any]] = []
    lookups, taken = 0, set()
    before = {rank: {(layer, chunk): n for layer, chunk, n in f["dense"]} for rank, f in partners.items()}
    theirs = {rank: apart(f["x"]) for rank, f in partners.items()}
    for layer, (w,) in want.items():
        i = ids[layer][0]
        k = int(i.shape[1])
        base = 4.0 ** np.arange(1, k + 1)
        valid = i >= 0
        for rank in p.peers:
            f = partners.get(rank)
            asked = None
            if f is None or before[rank]:                                       # (which rows and lookups it was asked is needed only here)
                of = p.asked_of(rank, layer)
                asked = (valid & np.take(of, np.where(valid, i, 0))) if of is not None else np.zeros_like(valid)
            if f is None:                                                       # recorded there, or no file: what it was asked is taken as computed
                counts[layer][f"r{rank}?"] = np.where(asked, base, 0.0).sum(-1)
                taken.add(rank)
                continue
            got = {}
            for name, at_, chunk, x in theirs[rank]:
                if at_ == layer:
                    got.setdefault(name[:-6], {})[chunk] = x
            for who, parts in got.items():
                full = np.zeros(len(w))
                at = 0
                for chunk in sorted(parts):
                    x = parts[chunk]
                    dense = before[rank].get((layer, chunk), len(x))
                    if (layer, chunk) not in before[rank]:
                        full[at:at + dense] += x
                    else:                                                       # a seat that gets only the rows with an expert of its own
                        rows = np.flatnonzero(asked[at:at + dense].any(-1))
                        if len(rows) != len(x):
                            wrong.append(dict(layer=layer, row=at, rank=rank, why=f"{len(x)} rows arrived where the table gives {len(rows)}"))
                            rows = rows[:len(x)]
                        full[at + rows] += x[:len(rows)]
                    at += dense
                counts[layer][f"r{rank}.{who}"] = full
        total = np.zeros(len(w))
        for x in counts[layer].values():
            total += np.floor(x / 4.0) * 4.0
        asked_w, need = w - np.floor(w / 4.0) * 4.0, np.floor(w / 4.0) * 4.0
        weights = sum((x - np.floor(x / 4.0) * 4.0) for who, x in counts[layer].items() if not who.endswith("?"))
        exact = not any(who.endswith("?") for who in counts[layer])
        off = (total != need) | ((np.abs(weights - asked_w) > WEIGHT_TOL) if exact else False)
        lookups += int(valid.sum())
        for r in np.flatnonzero(off):
            wrong.append(dict(layer=layer, row=int(r), need=float(w[r]), total=float(total[r]), ids=i[r].tolist(), counts={who: float(x[r]) for who, x in counts[layer].items()}, k=k))
    return wrong, dict(windows=len(want), lookups=lookups, taken=sorted(taken))


def digits(x: float, k: int) -> List[int]:
    """How often each of a row's ``k`` lookups was computed."""
    n = int(x // 4)
    return [n >> (2 * j) & 3 for j in range(k)]


def _told(p: Pass, x: Dict[str, Any]) -> str:
    """One row that does not come out, in words."""
    if "why" in x:
        return f"layer={x['layer']} from row {x['row']} on: rank {x['rank']}: {x['why']}"
    k = x["k"]
    need, got = digits(x["need"], k), digits(x["total"], k)
    table = p.table(x["layer"])
    lay = lambda e: "" if table is None or e < 0 else ", tier {} slot {} ram row {}".format(*(int(c[e]) for c in table))  # noqa: E731
    bad = [f"lookup {j} (expert {x['ids'][j]}{lay(x['ids'][j])}) {got[j]} times" for j in range(k) if got[j] != need[j]]
    weights = sum(c % 4.0 for c in x["counts"].values())
    cards = " ".join(f"{who}={sum(digits(c, k))}" for who, c in x["counts"].items())
    return (f"layer={x['layer']} row={x['row']} counted={sum(got)} expected={sum(need)}: {', '.join(bad) or 'the weights'}; weights {weights:.5f} of {x['need'] % 4.0:.5f}; by card: {cards}")


def _sweep(home: str) -> None:
    """Counts nobody fetched (the host was not counting that pass, a server that is gone): once in :data:`SAY_EVERY` passes they go."""
    if _STATE["passes"] % SAY_EVERY == 0:
        for name in os.listdir(home) if os.path.isdir(home) else ():
            path = os.path.join(home, name)
            with contextlib.suppress(OSError):
                if time.time() - os.path.getmtime(path) > SAME_PASS_S:
                    os.unlink(path)


def _late(home: str, p: Pass) -> set:
    """The cards whose counts of a pass before this one came when it had been judged already. (The counts go.)"""
    late = set()
    for name in os.listdir(home) if os.path.isdir(home) else ():
        number, _r, rank = name.partition("_r")
        if number.isdigit() and rank.isdigit() and int(number) < p.round:
            path = os.path.join(home, name)
            with contextlib.suppress(OSError):
                if time.time() - os.path.getmtime(path) < SAME_PASS_S:
                    late.add(int(rank))
                os.unlink(path)
    return late


def _look(p: Pass) -> None:
    """Host: the partners' counts are fetched, the pass is judged and said. (What the disk is to take waits for this: formhp_wrong_sum.judged.)"""
    t0 = time.perf_counter()
    home, files, silent, width = _folder(), {}, _STATE["silent"], int(p.head["rows"]).bit_length()
    late = _late(home, p)
    _STATE["late"] = _STATE.get("late", 0) + len(late)
    silent.update({key: 0 for key in silent if key[0] in late})
    known = {rank for rank, _width in silent}
    until = {rank: t0 + (SILENT_S if silent.get((rank, width)) else AGAIN_S if rank in known else WAIT_S) for rank in p.peers}
    while True:
        for rank in [r for r in p.peers if r not in files]:
            path = os.path.join(home, f"{p.round:08d}_r{rank}")
            if os.path.exists(path):
                got = read(path)
                os.unlink(path)
                if abs(float(got["head"]["t"]) - float(p.head["t"])) < SAME_PASS_S:
                    files[rank] = got
        if all(rank in files or time.perf_counter() >= until[rank] for rank in p.peers):
            break
        time.sleep(0.005)
    for rank in p.peers:
        silent[rank, width] = 0 if rank in files else silent.get((rank, width), 0) + 1
    _sweep(home)
    waited = (time.perf_counter() - t0) * 1e3
    if not p.failed and any(f["head"].get("failed") for f in files.values()):
        p.failed = "; ".join(f"rank {r}: {f['head']['failed']}" for r, f in files.items() if f["head"].get("failed"))
    if p.failed:
        _unjudged(p, p.failed)
        return
    t1 = time.perf_counter()
    wrong, n = verdict(p, files)
    s = _STATE
    s["passes"] += 1
    s["windows"] += n["windows"]
    s["lookups"] += n["lookups"]
    if wrong:
        s["wrong"] += 1
        from flliper.srt import formhp_wrong_sum as _sums

        _sums.found(MARK, p.round, p.head["rows"], None if any("why" in x for x in wrong) else {x["row"] for x in wrong}, p.book)
        layers = sorted({x["layer"] for x in wrong})
        logger.error("%s WRONG SUM round=%d rows=%d: %d rows in %d of %d layers (%s) do not come out at one computation a lookup (pass %d with a fault of %d counted) | %s", MARK, p.round, p.head["rows"],
                     len(wrong), len(layers), n["windows"], ",".join(map(str, layers[:12])), s["wrong"], s["passes"], " | ".join(_told(p, x) for x in wrong[:4]))
    elif s["passes"] == 1 or s["passes"] % SAY_EVERY == 0:
        logger.info("%s round=%d rows=%d: every lookup computed once (passes=%d windows=%d lookups=%d wrong=%d); this thread's time in the pass %.2f ms, the look behind it %.1f ms after %.0f ms of waiting for the "
                    "partners; taken as computed, not counted: %s; passes not judged: %d; a card's counts came when its pass had been judged: %d times", MARK, p.round, p.head["rows"], s["passes"], s["windows"], s["lookups"], s["wrong"], p.ms, (time.perf_counter() - t1) * 1e3, waited,
                    ", ".join(f"rank {r}" for r in n["taken"]) or "nobody", s.get("unjudged", 0), s.get("late", 0))


def _behind() -> None:
    while True:
        p, event = _JOBS.get()
        through = False
        try:
            while event is not None and not event.query():
                time.sleep(0.002)
            through = True
            p.done()
        except Exception as exc:  # noqa: BLE001 -- an instrument
            if p.host:
                _unjudged(p, f"{type(exc).__name__}: {str(exc)[:200]}")
            else:
                _say_once(f"round {p.round}: {type(exc).__name__}: {str(exc)[:200]}")
        finally:
            if through:
                _FREE.extend([b for b in p.blocks if int(b.numel()) == BLOCK and b.is_pinned()][:max(0, 8 - len(_FREE))])
            else:
                _HELD.extend(p.blocks)
            p.blocks = []
            _STATE["through"] = _STATE.get("through", 0) + 1


