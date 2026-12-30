# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224 FORMHP-SEND-WINDOW: the requests of a prefill window to the partners, queued in calls for whole pieces of it -- the counterpart of formhp_collect_window.

FINDING (FORMHP-PFPY of 24.12.2026, medians a pass). Sending is calls, not bytes: per layer and seat a stream context, three slices, checks, a ctypes struct and eight copies, around them an
event, a wait per stream and a hold on the rows.

    rows of the pass            97-256   1 025-2 048   9 000-14 656
    Qwen 16g2, four seats       36.4 ms      39.4          147         of 329 / 453 / 1 594 ms (48 layers)
    Nano 39eccbfdaf, two seats   7.6          7.6           19 (4 097-8 192)  of 132 / 155 / 604 (28 layers)

In a short pass the cards wait for this thread nearly all of the time (FORMHP-PREFILLCLOCK: 5090 of a pass of 172 rows: 27 ms own experts, 32 cold ones, of 290).

WHAT CHANGES. The addresses of slots and arrive words, the streams, the fences are fixed when the server starts; per window only the counters and the rows' addresses move. So one C call
(formhp_csrc/formhp_send.h) queues all requests of a range to all seats, each seat's on its own stream: WAIT for the rows -> the headers of all chunks -> per chunk ORDER behind the answer that
used the slot before -> rows, ids, weights -> FENCE -> FLAG. A seat that takes only rows with a place on its experts: the two kernels of FORMHP-SEATPUT, launched from the same call.

UNCHANGED: the bytes in a slot, the use counters, the streams, what a request waits for, the row lists the collect of such a seat reads (``FormhpExchangeV2._compact_puts`` / ``_compact_ndev``).
Any request may go either way, a partner cannot tell.

WHICH REQUESTS. Those the thread does not have to wait for: the first ``depth`` of a window, and all of it where the answers are queued with the requests (FORMHP-COLLECT-WINDOW). A round asks once
(:meth:`SendWindow.begin`); what does not fit is named once and leaves request by request, as before.

``FLLIPER_FORMHP_SEND_WINDOW`` (default 1; 0 = as before; asked once a prefill round, also from the switch file). The boot sends rows both ways into this card's own memory and compares every byte.

Fremdprojekte: Basalt v0.10 ``src/models/qwen4exp/prefill`` posts a piece's rows to its helper cards from C++ as well, one copy a card (its helpers take whole pieces: no sub-chunks, no credits --
the pattern, no code); NVIDIA libgdsync (lists of prepared stream operations, bound to InfiniBand verbs: the pattern, no code)."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.srt.layers.moe import formhp_pfcpp as _pf

logger = logging.getLogger(__name__)

MARK = "FORMHP-SEND-WINDOW"
ENV = "FLLIPER_FORMHP_SEND_WINDOW"
ABI_VERSION = 1                                  # formhp_send.h FORMHP_SND_ABI_VERSION
MAX_SEATS, MAX_DEPTH, WORDS, SEGMENTS = 8, 16, 8, 16   # FORMHP_SND_*
ALL, HITS = 0, 1                                 # FORMHP_SND_ALL / _HITS
EBUSY = 1004                                     # FORMHP_PF_EBUSY
#: requests a seat's words hold: a window has at most 16 chunks (one segment), and a segment is written again 15 segments later -- some two wide passes
RING = 1024
#: events per seat of hit rows that say "the row lists are written": one a range, more than there are ranges under way
LISTS = 256
#: how long the thread asks for a free place in the ring before it says that a stream stands still
BUSY_S = 30.0

i32, i64, u32, u64, vp = ctypes.c_int32, ctypes.c_int64, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p


class SeatC(ctypes.Structure):
    _fields_ = [("stream", vp), ("slot", u64 * MAX_DEPTH), ("flag", u64 * MAX_DEPTH), ("fence", u64), ("flag_fn", vp), ("in_use", i32), ("kind", i32), ("code", i32), ("blocks", i32)]


class OpenC(ctypes.Structure):
    _fields_ = [("seat", SeatC * MAX_SEATS), ("words_host", vp), ("words_card", vp), ("sink", vp), ("slot_bytes", i64), ("ring", i32), ("depth", i32), ("cuda_device", i32), ("hidden", i32),
                ("topk", i32), ("experts", i32)]


class PutC(ctypes.Structure):
    _fields_ = [("ready", vp), ("lists", vp * MAX_SEATS), ("h", u64), ("ids", u64 * MAX_SEATS), ("w", u64 * MAX_SEATS), ("tier", u64), ("ridx", u64 * MAX_SEATS), ("hits", u64 * MAX_SEATS),
                ("hits_host", u64 * MAX_SEATS), ("order", vp), ("order_fn", vp), ("order_handle", vp), ("rows", i64), ("cuda_error", i64), ("seq", u32), ("use0", u32), ("seat_mask", u32),
                ("sub", i32), ("k0", i32), ("k1", i32), ("n_chunks", i32), ("scanned", i32), ("bad_seat", i32), ("bad_chunk", i32), ("calls", i32)]


def most_rows() -> int:
    """The switch, read once per prefill round: passes of up to so many rows go this way, 0 = none (formhp_exchange._env_rows: 1 = every pass)."""
    from flliper.srt.layers.moe.formhp_exchange import _env_rows

    return _env_rows(ENV, "1")


def on() -> bool:
    return most_rows() > 0


class Lib:
    """The loaded library of one kind ("cuda" / "cpu"). No call waits for anything: they keep the GIL (letting it go for some ten microseconds hands it to the next thread that wants it)."""

    def __init__(self, kind: str, path: str):
        self.kind, self.path = kind, path
        free = ctypes.CDLL(path)
        held = ctypes.PyDLL(path) if kind == "cuda" else free

        def bind(dll: Any, name: str, res: Any, *args: Any) -> Any:
            f = getattr(dll, name)
            f.restype, f.argtypes = res, list(args)
            return f

        self.abi = bind(free, "formhp_snd_abi", ctypes.c_int, ctypes.POINTER(u64), ctypes.c_int)
        self.open = bind(free, "formhp_snd_open", ctypes.c_int, ctypes.POINTER(OpenC), ctypes.POINTER(vp))
        self.close = bind(free, "formhp_snd_close", ctypes.c_int, vp)
        self.warm = bind(free, "formhp_snd_warm", ctypes.c_int, ctypes.c_int)
        self.scan = bind(held, "formhp_snd_scan", ctypes.c_int, vp, ctypes.POINTER(PutC))
        self.put = bind(held, "formhp_snd_put", ctypes.c_int, vp, ctypes.POINTER(PutC))
        buf = (u64 * 7)()
        n = self.abi(buf, 7)
        want = (ABI_VERSION, ctypes.sizeof(SeatC), ctypes.sizeof(OpenC), ctypes.sizeof(PutC), OpenC.words_host.offset, PutC.order.offset, 1 if kind == "cuda" else 0)
        if n != 7 or tuple(buf) != want:
            raise RuntimeError(f"ABI drift: library {tuple(buf)} python {want}")


_LOADER = _pf.Loader("send", Lib, MARK, "every request leaves by itself, as before")
prepare, lib = _LOADER.prepare, _LOADER.lib


def _code(rc: int) -> str:
    return f"code {rc & 0xFFFF}" + (f" cuda {rc >> 16}" if rc >> 16 else "")


class Handle:
    """One ``formhp_snd_open``: the fixed part of an exchange's sends (or of the self-test's)."""

    def __init__(self, lb: Lib, spec: OpenC, keep: Sequence[Any] = ()):
        self.lib, self.spec, self.keep = lb, spec, tuple(keep)
        p = vp()
        rc = lb.open(ctypes.byref(spec), ctypes.byref(p))
        if rc:
            raise RuntimeError(f"formhp_snd_open refused: {_code(rc)}")
        self.h: Optional[int] = p.value

    def close(self) -> None:
        h, self.h = self.h, None
        if h:
            self.lib.close(h)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 -- the interpreter is on its way out
            pass


def words(kind: str, device: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(pinned, on the card, the fences' sink): 256 KiB each of the first two."""
    from flliper.srt.formhp_capture_gate import gated_pin_if

    n = MAX_SEATS * RING * WORDS
    return gated_pin_if(kind == "cuda", torch.zeros, n, dtype=torch.int32, what="send_window.words"), torch.zeros(n, dtype=torch.int32, device=device), torch.zeros(MAX_SEATS, dtype=torch.int32,
                                                                                                                                                                 device=device)


def _hits_on(device: torch.device, sub: int = 0) -> bool:
    """Do the two kernels for a seat of hit rows run here (off a card: the CPU build's own form)?"""
    if device.type != "cuda":
        return True
    from flliper.srt.layers.moe import formhp_seat_put as _sp

    return _sp.on() and sub <= _sp.K.MAX_SUB


class Lists(NamedTuple):
    """Which rows of a range go to a seat of hit rows: ``ridx`` int64 [rows], ``hits`` int32 [chunks] on the card and ``hits_host`` pinned, ``ready`` = the event behind which they are written."""
    ridx: torch.Tensor
    hits: torch.Tensor
    hits_host: torch.Tensor
    ready: Any


class SendWindow:
    """The way of whole pieces of one exchange (the host's side): the choice per round, the fixed part, the calls."""

    def __init__(self, ex: Any):
        self.ex = ex
        self.hd: Optional[Handle] = None
        self.key: Any = None
        self.named: set = set()
        self.tested: Dict[Tuple[str, int, bool], str] = {}
        self._p = PutC()
        self._events: Dict[int, List[Any]] = {}      # seat of hit rows -> its events, handed out in turn
        self._at = 0
        self._queue_ms = 0.0
        self.routes: Dict[int, Any] = {}             # peer -> its SendRoute
        self.streams: Dict[int, Any] = {}            # peer -> the stream its requests leave on
        self.stats = {"rounds": 0, "calls": 0, "requests": 0, "busy": 0}
        self._forget()

    def _forget(self) -> None:
        self.round: Optional[int] = None
        self.rows, self.on, self.device = 0, False, torch.device("cpu")

    def outlook(self, device: torch.device) -> str:
        """The boot's look: load the library and test it on this card. -> the line. Never raises: without it every request leaves by itself."""
        try:
            device = torch.device(device)
            why = "" if on() else f"switch {ENV}=0"
            if not why:
                lb = lib(device.type)
                why = self._tested(lb, device, _hits_on(device)) if lb is not None else (_LOADER.failed.get(device.type) or "the library is being built: tested with the first prompt")
        except Exception as exc:  # noqa: BLE001 -- named in the line
            why = f"{type(exc).__name__}: {exc}"[:300]
        return f"{MARK} BOOT {'on' if not why else 'OFF'} rank={self.ex.rank} why={why or '-'}"

    # ----- the way of a round ---------------------------------------------------------------------------------------------------------------
    def begin(self, round_no: int, plan: Any, device: torch.device, streams: Dict[int, Any]) -> bool:
        """Do the requests of prefill round ``round_no`` go this way? Asked with every window, answered once. ``streams``: per partner the caller's put stream (none of them off a card)."""
        if self.round == round_no and self.rows == int(plan.rows):
            return self.on
        self._forget()
        self.round, self.rows, self.device = round_no, int(plan.rows), torch.device(device)
        why = self._refusal(plan, streams)
        if why:
            if why not in self.named:
                self.named.add(why)
                logger.info("%s OFF for a round of %d rows: %s -- its requests leave one by one (each reason is named once)", MARK, self.rows, why)
            return False
        self.on = True
        self.stats["rounds"] += 1
        return True

    def _refusal(self, plan: Any, streams: Dict[int, Any]) -> str:
        """'' = the round goes this way, and everything it needs stands."""
        ex, g, dev = self.ex, self.ex.geometry, self.device
        most = most_rows()
        if not most:
            return f"switch {ENV}=0"
        if int(plan.rows) > most:
            return f"more than {most} rows ({ENV})"
        if not ex.is_host or ex._mode != "put":
            return "not the host of a put exchange"
        if not g.is_prefill_window(int(plan.rows), plan.n_chunks):
            return "a decode window"
        if ex.dtype != torch.bfloat16 or g.hidden_size % 8 or g.buffer_depth > MAX_DEPTH or len(g.peers) > MAX_SEATS or g.prefill_sub_chunk_rows > g.stride_rows:
            return f"a geometry the library does not take ({ex.dtype}, hidden {g.hidden_size}, depth {g.buffer_depth}, {len(g.peers)} seats, {g.prefill_sub_chunk_rows} of {g.stride_rows} rows)"
        if dev.type == "cuda" and not streams:
            return "no put streams (FLLIPER_FORMHP_PREFILL_PUT_STREAM=0): the requests leave on the compute stream"
        lb = lib(dev.type)
        if lb is None:
            return f"the library is not loaded ({_LOADER.failed.get(dev.type) or 'it is being built'})"
        experts = 0
        if ex._compact:
            if getattr(ex, "compact_cold_of", None) is not None:
                return "a seat of hit rows computes cold experts as well: its rows are found window by window"
            if not _hits_on(dev, int(g.prefill_sub_chunk_rows)):
                return "the kernels for a seat of hit rows are off (see FORMHP-SEATPUT)"
            tier = ex._compact_tier_row(0, dev)
            if tier.dtype != torch.uint8 or not tier.is_contiguous():
                return f"a tier map the library does not read ({tier.dtype})"
            experts = int(tier.numel())
        return self._open(lb, streams, experts) or self._tested(lb, dev, experts > 0)

    def _open(self, lb: Lib, streams: Dict[int, Any], experts: int) -> str:
        """The fixed part, opened with the first round and again when an address moved."""
        from flliper.srt.layers.moe import formhp_seat_put as _sp

        ex, g, dev = self.ex, self.ex.geometry, self.device
        ask = getattr(ex.transport, "send_route", None)
        if ask is None:
            return f"the transport {type(ex.transport).__name__} names no routes"
        spec, routes, out = OpenC(), {}, {}
        key: List[Any] = [lb.kind, experts, tuple(sorted(ex._compact.items()))]
        for peer in ex.prefill_peers + tuple(ex._sitting_out):
            seat, rt = g.seat_of(peer), ask(peer)
            if rt is None or not rt.base:
                return f"seat {seat} (rank {peer}): its route names no address of its window"
            st = rt.stream if rt.stream is not None else streams.get(peer)
            if dev.type == "cuda" and st is None:
                return f"seat {seat} (rank {peer}): no stream for its requests"
            c = spec.seat[seat]
            c.in_use, c.stream = 1, (st.cuda_stream if st is not None else None)
            c.kind, c.code = (HITS, int(ex._compact[peer])) if peer in ex._compact else (ALL, 0)
            c.fence = rt.base if rt.fence else 0
            if rt.host_word:                        # (a word the stream writes is not ordered behind a copy engine's rows in host memory; the kernel reads its own back before it ends)
                pf = _pf.lib(lb.kind)
                if peer not in ex._compact or pf is None or _pf.flag_mode() not in (0, 1):
                    return f"seat {seat} (rank {peer}): into host memory only rows a kernel writes, and behind them the stream's own flag write"
                c.flag_fn, c.blocks = ctypes.cast(pf.formhp_pf_stream_flag, vp).value, _sp.blocks_now()
            for d in range(g.buffer_depth):
                c.slot[d], c.flag[d] = rt.base + g.peer_req_slot(d), rt.base + g.peer_req_arrive_flag(d)
            if c.slot[0] % 16:
                return f"seat {seat} (rank {peer}): its request slots do not lie on 16 bytes"
            routes[peer], out[peer] = rt, st
            key.append((seat, rt.base, c.stream, c.kind, c.code, c.fence, c.blocks))
        self.routes, self.streams = routes, out
        if self.hd is not None and self.hd.h and self.key == key:
            return ""
        if self.hd is not None and lb.kind == "cuda":
            for st in {id(x): x for x in out.values()}.values():
                st.synchronize()                                                    # nobody reads the words of the one before any more
        self.hd = self.key = None
        keep = words(lb.kind, dev)
        spec.words_host, spec.words_card, spec.sink = (int(t.data_ptr()) for t in keep)
        spec.slot_bytes, spec.ring, spec.depth = int(g.req_chunk_bytes), RING, int(g.buffer_depth)
        spec.cuda_device = dev.index if (dev.type == "cuda" and dev.index is not None) else -1
        spec.hidden, spec.topk, spec.experts = int(g.hidden_size), int(g.top_k), experts
        try:
            self.hd = Handle(lb, spec, keep)
        except RuntimeError as exc:
            return str(exc)
        self.key = key
        logger.info("%s ON rank=%d seats=%s (every request of a prefill window the thread does not have to wait for: one call for all chunks and seats; %s=0 = request by request)", MARK, ex.rank,
                    ",".join(f"{g.seat_of(p)}:{'hit_rows' if p in ex._compact else 'all_rows'}/{'fence' if routes[p].fence else 'no_fence'}/{'route' if routes[p].stream is not None else 'put'}"
                             f"_stream" for p in sorted(routes)), ENV)
        return ""

    def _tested(self, lb: Lib, device: torch.device, hits: bool) -> str:
        """Once a card, and once more with a seat of hit rows where the boot looked before FORMHP-SEATPUT had judged its kernels."""
        k = (lb.kind, device.index if device.index is not None else -1, hits)
        got = self.tested.get(k)
        if got is None:
            got = self.tested[k] = selftest(lb, device, hits)
        return f"the self-test failed: {got}" if got else ""

    # ----- a range --------------------------------------------------------------------------------------------------------------------------
    def put(self, round_no: int, layer: int, peers: Sequence[int], k0: int, k1: int, n_chunks: int, h: torch.Tensor, rows_of: Callable[[int], Tuple[torch.Tensor, torch.Tensor]], ready: Any,
            behind: Optional[Dict[int, Tuple[int, int, int]]] = None) -> None:
        """Queue the requests of the chunks ``[k0, k1)`` of window (round, layer) to ``peers``. ``h``: their rows, the first one is chunk k0's; ``rows_of(peer)`` = (ids, weights) of the same rows,
        as this seat is to see them; ``ready``: the event behind which they are made (None: they are). ``behind``: {one of the first ``depth`` chunks: (round, layer, chunk) whose answer has to be
        in before its slot is written} -- a range that is ahead of the others; the rows of a whole window are made of every answer of the window before, that orders them. A chunk from ``depth`` on
        needs a round whose answers are queued with its requests (FORMHP-COLLECT-WINDOW)."""
        from flliper.srt.layers.moe.formhp_exchange import seq_of

        t0, self._queue_ms = time.perf_counter(), 0.0
        ex, g, p = self.ex, self.ex.geometry, self._p
        n, rows, D = k1 - k0, int(h.shape[0]), int(g.buffer_depth)
        if not self.on or self.round != round_no or not peers:
            raise RuntimeError(f"{MARK}: round {round_no} does not send this way")
        ex._check_request(h, *rows_of(peers[0]))
        seats = sorted((g.seat_of(q), q) for q in peers)
        seq = seq_of(round_no, layer, g.layers_per_round)
        p.seq, p.use0, p.sub = seq, ex._use(round_no, layer, 0), int(g.prefill_sub_chunk_rows)
        p.k0, p.k1, p.n_chunks, p.rows, p.h = k0, k1, n_chunks, rows, int(h.data_ptr())
        p.seat_mask, p.scanned, p.order = 0, 0, None
        p.ready = ready.cuda_event if ready is not None else None
        found: Dict[int, Lists] = {}
        for seat, q in seats:
            ids, w = rows_of(q)
            p.seat_mask |= 1 << seat
            p.ids[seat], p.w[seat] = int(ids.data_ptr()), int(w.data_ptr())
            if q in ex._compact:
                found[seat] = self._lists(seat, q, rows, n, ids.device)
        if found:
            tier = ex._compact_tier_row(layer, h.device)
            p.tier = int(tier.data_ptr())
        waits = bool(behind) or k1 > D
        if waits and found:                 # the answers' links read the lists: they are looked for first, the requests go out behind those links
            self._call(self.hd.lib.scan, layer)
        for seat, ls in found.items():
            self._hand_over(seq, seat, k0, n, rows, ls)
        order = self._order(round_no, layer, seats, k0, k1, behind or {}) if waits else None       # (alive until the call below is over)
        p.order = ctypes.cast(order, vp).value if order is not None else None
        self._call(self.hd.lib.put, layer)
        for _seat, q in seats:
            if self.routes[q].sent is not None:
                self.routes[q].sent(n)
        st = self.stats
        st["requests"] += n * len(seats)
        if found and ex.compact_stats is not None:
            ex.compact_stats.kernel_puts += n * len(found)
        pf = ex.pfpy
        if pf is not None:                  # FORMHP-PFPY: the sections of the way through Python, and "put_range" among what ran in C++
            pf.add("put_xfer", (time.perf_counter() - t0) * 1000.0 - self._queue_ms)
            pf.add("coll_other", self._queue_ms)
            pf.note_cpp("put_range")

    def _lists(self, seat: int, peer: int, rows: int, n: int, device: torch.device) -> Lists:
        """Room for the row lists of one range, the event that will say they are written, and their addresses in the call."""
        from flliper.srt.layers.moe import formhp_seat_put as _sp

        p, st = self._p, self.streams[peer]
        with (torch.cuda.stream(st) if st is not None else contextlib.nullcontext()):   # a block of the stream that writes it: one of another's may still be in use there
            held = torch.empty(rows + (n + 1) // 2, dtype=torch.int64, device=device)   # the numbers, behind them the counts
        ls = Lists(held[:rows], held[rows:].view(torch.int32)[:n], _sp._counts(n), self._event(seat, peer) if device.type == "cuda" else None)
        p.ridx[seat], p.hits[seat], p.hits_host[seat] = int(ls.ridx.data_ptr()), int(ls.hits.data_ptr()), int(ls.hits_host.data_ptr())
        p.lists[seat] = ls.ready.cuda_event if ls.ready is not None else None
        return ls

    def _event(self, seat: int, peer: int) -> Any:
        evs = self._events.get(seat)
        if evs is None:
            evs = self._events[seat] = []
            for _ in range(LISTS):
                ev = torch.cuda.Event()
                ev.record(self.streams[peer])       # (an event has a handle from its first record on)
                evs.append(ev)
        self._at += 1
        return evs[self._at % LISTS]

    def _hand_over(self, seq: int, seat: int, k0: int, n: int, rows: int, ls: Lists) -> None:
        """The collect finds a compact seat's rows where :meth:`FormhpExchangeV2.compact_open` leaves them."""
        ex, sub = self.ex, self._p.sub
        ndev = getattr(ex, "_compact_ndev", None)
        if ndev is None:
            ndev = ex._compact_ndev = {}
        for i in range(n):
            key = (seq, k0 + i, seat)
            ex._compact_puts[key] = (ls.ridx[i * sub: min(rows, (i + 1) * sub)], ls.hits_host[i: i + 1])
            ndev[key] = (ls.hits[i: i + 1], ls.ready)
        for d in (ex._compact_puts, ndev):
            while len(d) > 4096:                    # an aborted window's entries never collected: dropped oldest first
                d.pop(next(iter(d)))

    def _order(self, round_no: int, layer: int, seats: Sequence[Tuple[int, int]], k0: int, k1: int, behind: Dict[int, Tuple[int, int, int]]) -> Any:
        """Per request the ticket of the answer it stands behind (-1 = none): what the caller names, and for a chunk whose slot this window itself has used the answer to chunk k - depth. The answers
        of this window up to ``k1`` are queued here, in front of its requests: a link waits for its request's answer, a later request for the link. None = nobody waits."""
        ex, D, p, n = self.ex, int(self.ex.geometry.buffer_depth), self._p, k1 - k0
        out, some = (i64 * (len(seats) * n))(*([-1] * (len(seats) * n))), False
        cw = getattr(ex, "_cw", None)
        hd = cw.hd if cw is not None else None
        for i, (_seat, q) in enumerate(seats):                  # (asked for before this window's answers take their places in the books)
            for k, at in behind.items():
                done = ex.dc_link_of(q, *at)
                if done is None:
                    continue
                if hd is not None and getattr(done, "hd", None) is hd:
                    out[i * n + k - k0], some = done.ticket, True
                else:
                    done.wait(self.streams[q])                  # a chain of its own, or a collector that was opened anew since
        if k1 > D:
            t0 = time.perf_counter()
            ex.collect_window_queue(round_no, layer, k1)
            self._queue_ms = (time.perf_counter() - t0) * 1000.0
            for i, (seat, _q) in enumerate(seats):
                mine = cw.tickets[layer][seat]
                for k in range(max(k0, D), k1):
                    out[i * n + k - k0] = mine[k - D]
            some = True
            ex._xwc("dev_ordered", len(seats) * (k1 - max(k0, D)))
        if some:
            p.order_handle, p.order_fn = hd.h, ctypes.cast(hd.lib.event_wait, vp).value
        return out if some else None

    def _call(self, fn: Any, layer: int) -> None:
        p, t0 = self._p, 0.0
        while True:
            rc = fn(self.hd.h, ctypes.byref(p))
            self.stats["calls"] += 1
            if not rc:
                return
            if rc != EBUSY:
                break
            self.stats["busy"] += 1
            now = time.perf_counter()
            t0 = t0 or now
            if now - t0 > BUSY_S:
                break
            time.sleep(0.0002)                      # nothing is queued: the same call again
        from flliper.srt.layers.moe.formhp_exchange import FormhpTransportUnusable

        raise FormhpTransportUnusable(f"{MARK}: layer {layer}: the requests of chunks {p.k0} to {p.k1 - 1} were refused at seat {p.bad_seat}, chunk {p.bad_chunk} ({_code(rc)}, driver "
                                      f"{p.cuda_error}) -- the round cannot go on with half a window sent")


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the self-test: rows both ways into this card's own memory, byte by byte
# ---------------------------------------------------------------------------------------------------------------------------------------------
def selftest(lb: Lib, device: torch.device, hits: bool = True) -> str:
    """'' = the library does on this card what the way through Python does (``hits``: a seat of hit rows, too); else what differs. Never raises."""
    try:
        return _selftest(lb, torch.device(device), hits)
    except Exception as exc:  # noqa: BLE001 -- its text is the reason
        return f"{type(exc).__name__}: {exc}"[:400]


def _selftest(lb: Lib, device: torch.device, hit_rows: bool) -> str:
    from flliper.srt.layers.moe import formhp_prefill_compact as P
    from flliper.srt.layers.moe import formhp_seat_put as _sp

    H, K, E, sub, D, code, cuda = 64, 4, 24, 48, 2, 3, lb.kind == "cuda"
    seats = (0, 1) if hit_rows else (0,)                             # seat 1 takes hit rows only
    head = 64                                                        # the window: arrive words, then the slots
    bytes_ = 16 + sub * (2 * H + 8 * K)
    slot = -(-bytes_ // 64) * 64
    win = {s: torch.full((head + D * slot,), 0xA5, dtype=torch.uint8, device=device) for s in seats}
    for w in win.values():
        w[:head] = 0
    streams = {s: torch.cuda.Stream(device=device) for s in win} if cuda else {}
    spec, keep = OpenC(), words(lb.kind, device)
    for s, w in win.items():
        c, base = spec.seat[s], int(w.data_ptr())
        c.in_use, c.stream, c.kind, c.code, c.fence = 1, (streams[s].cuda_stream if cuda else None), (HITS if s else ALL), (code if s else 0), base + 4 * D
        for d in range(D):
            c.slot[d], c.flag[d] = base + head + d * slot, base + 4 * d
    spec.words_host, spec.words_card, spec.sink = (int(t.data_ptr()) for t in keep)
    spec.slot_bytes, spec.ring, spec.depth, spec.hidden, spec.topk, spec.experts = slot, RING, D, H, K, E
    spec.cuda_device = device.index if (cuda and device.index is not None) else -1
    hd = Handle(lb, spec, (*keep, *win.values()))
    g = torch.Generator().manual_seed(11)
    rows, n = sub + 17, 2                                            # a full chunk and a short one
    h = torch.randn(rows, H, generator=g).to(torch.bfloat16).to(device)
    ids = torch.randint(-1, E, (rows, K), generator=g, dtype=torch.int32).to(device)
    w = torch.rand(rows, K, generator=g).to(device)
    tier = (torch.arange(E) % 5).to(torch.uint8).to(device)
    ridx = torch.empty(rows, dtype=torch.int64, device=device)
    hits = torch.zeros(n, dtype=torch.int32, device=device)
    hits_host = _sp._counts(n)
    p = PutC()
    if cuda:
        made = torch.cuda.Event()
        made.record(torch.cuda.current_stream(device))
        p.ready = made.cuda_event
    p.h, p.tier, p.rows, p.seq, p.use0, p.sub, p.k0, p.k1, p.n_chunks = int(h.data_ptr()), int(tier.data_ptr()), rows, 77, 5, sub, 0, n, n
    for s in win:
        p.seat_mask |= 1 << s
        p.ids[s], p.w[s] = int(ids.data_ptr()), int(w.data_ptr())
    if hit_rows:
        p.ridx[1], p.hits[1], p.hits_host[1] = int(ridx.data_ptr()), int(hits.data_ptr()), int(hits_host.data_ptr())
    rc = lb.put(hd.h, ctypes.byref(p))
    if rc:
        return f"the call was refused: {_code(rc)}, driver {p.cuda_error}, seat {p.bad_seat} chunk {p.bad_chunk}"
    if cuda:
        for st in streams.values():
            st.synchronize()
    else:
        hd.close()                                                   # (joins the seats' threads)
    for s, seen in win.items():
        for k in range(n):
            a, b = k * sub, min(rows, (k + 1) * sub)
            if s:
                order, cnt = P.compact_plan(P.rows_hit(tier, ids[a:b], code))
                cnt = int(cnt)
                if int(hits[k]) != cnt or int(hits_host[k]) != cnt or not torch.equal(ridx[a:b], order):
                    return f"chunk {k}: other rows than the reference's {cnt} go to the seat of hit rows"
                want = P.pack_reference((77, k, n, P.encode_rows(b - a, cnt)), h[a:b], ids[a:b], w[a:b], order, cnt)
            else:
                want = torch.cat([torch.tensor([77, k, n, b - a], dtype=torch.int32, device=device).view(torch.uint8), h[a:b].reshape(-1).view(torch.uint8), ids[a:b].reshape(-1).view(torch.uint8),
                                  w[a:b].reshape(-1).view(torch.uint8)])
            got = seen[head + k * slot: head + (k + 1) * slot]
            if not torch.equal(got[: want.numel()], want) or not bool((got[want.numel():] == 0xA5).all()):
                return f"seat {s} chunk {k}: the slot's bytes differ from those of the way through Python"
        flags = seen[: 4 * D].view(torch.int32).tolist()
        if flags != [5, 5]:
            return f"seat {s}: arrive words {flags} instead of [5, 5]"
    hd.close()
    return ""
