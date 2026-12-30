# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 FORMHP-COLLECT-WINDOW: the answers of a prefill window, collected in calls for whole pieces of it.

FINDING (device run of 23.12.2026, f595a521af, 5090 of the five-card rig, passes of 13 800 to 14 336 rows): the host thread worked 1 266 ms a pass, 292 of them on taking in the partners'
answers. An answer (seat, chunk) was a chain of its own queued by Python -- ``FormhpExchangeV2._collect_chunk_device``: a landing buffer, a stream wait, two copies, a credit, two events, a
hand-off, a ticket, an add -- 0.43 ms each, 48 layers x 7 chunks x 2 seats of them. The same way costs the 95B 0.27 ms an answer (224 a pass). And because the chain of chunk k was queued only
when the thread came by, after its own experts and its cold experts, a partner waited for its slot (the credit) and for its next request (the put of chunk k + depth) on a thread that was busy.

WHAT CHANGES. Addresses of slots, flags and credits, sizes and checks are fixed when the server starts; per window only one counter moves. So

* every answer of a window is queued when its request is (:meth:`CollectWindow.queue`), one C call for all chunks and seats, on the seats' own streams: WAIT for the arrive word of THIS chunk's
  use -> the rows into the seat's landing area -> CREDIT -> event. From there on a partner gets its slot back by the card alone;
* the later requests (chunk k >= depth) are queued right behind, each behind the event that proves its slot was read -- the thread waits for none of them;
* the adds run once per range of the wavefront (:meth:`CollectWindow.add`): one kernel for every seat that answers all rows, one more per seat that answers its hit rows;
* the thread keeps a lead of ONE window (:meth:`CollectWindow.lead`; ``FLLIPER_FORMHP_COLLECT_LEAD``): it stops where the partners have not finished the window before. Without that bound the request rows of many layers would be
  alive at once; with it there is as much of them as before.

The landing areas belong to the pass (hidden x 2 bytes a row and seat), nothing is allocated per answer. Why a row of them can be written again without an event: ``formhp_csrc/formhp_collect.h``.

EVERY WIDTH. The chain queued by Python was worth its 0.27 to 0.5 ms an answer from 641 rows on (``FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS``); below that the thread waits for the partners'
flags and adds their answers itself. A short question is where that costs most: 256 rows on the Qwen, 48 windows of four seats: 50 to 68 ms of a pass whose card is idle meanwhile, 35 to 45 of them
the reads and adds (FORMHP-PFCARD ``collect``, start 16g2). One call a window has no such break-even, so a round goes this way at any width; where it cannot, the width decides as before.
A wide pass gains nothing: there the thread runs ahead of the card already, and in start 16h the 5090's own kernels ran slower beside it (24.12.2026: 200 000 tokens 3 to 5 % longer, 70 000 the same).
``FLLIPER_FORMHP_COLLECT_WINDOW=<n>`` with n above 1 = the passes of up to n rows go this way, the others as before.

UNCHANGED: the protocol with the partners, the flags' counters, the streams (:class:`formhp_devorder.DevOrderChain`), the stream waits and writes themselves
(``formhp_pf_stream_wait_u32`` / ``_write_u32``), the watchdog over dead partners, the header check at the round's end and its errors. What does not fit takes the way before
(:meth:`CollectWindow._refusal` names it once): the way is chosen once per prefill round, so no round mixes the two.

``FLLIPER_FORMHP_COLLECT_WINDOW`` (default OFF since 23.12.2026: no gain measured, and one end of the server; may change in the running server, a round keeps its way). 24.12.: that end is found
(:meth:`CollectWindow._open`) and has a test. Why there was no gain: the card had up to 1 700 cold experts a pass to compute and was at work all of it, so 500 ms less on the thread changed nothing. Since
start 16e it has none and stands for a quarter of a short prompt's pass (BASALT-VERGLEICH.md, "Der Planer-Faden als dritter Bremser"): to be measured again.

Fremdprojekte: NVIDIA libgdsync / GPUDirect Async (stream-ordered waits and writes prepared as lists; bound to InfiniBand verbs -- the pattern, no code); Basalt v0.10
``src/models/qwen4exp/prefill`` (its partners take no sub-chunks of a large piece: nothing to take over for this step).
"""

from __future__ import annotations

import ctypes
import logging
import os
import time
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.srt.layers.moe import formhp_pfcpp as _pf

logger = logging.getLogger(__name__)

MARK = "FORMHP-COLLECT-WINDOW"
ENV = "FLLIPER_FORMHP_COLLECT_WINDOW"
ABI_VERSION = 1                 # formhp_collect.h FORMHP_COL_ABI_VERSION
MAX_SEATS, MAX_DEPTH = 8, 16    # FORMHP_COL_MAX_SEATS / _DEPTH
UNIT = 4                        # FORMHP_COL_UNIT: the hidden size is a multiple of it
CREDIT_WRITE, CREDIT_COPY = 0, 1
KIND = {torch.bfloat16: 0, torch.float32: 1}
#: events of an exchange's ring: more than any pass has links (15 chunks x 48 layers x 4 seats = 2 880), so an event is never recorded anew while somebody asks for it
EVENTS = 8192
#: windows the thread may be ahead of the partners (:data:`LEAD_ENV`, asked once per prefill round: 1 .. LEAD_MAX)
LEAD, LEAD_MAX = 1, 3
LEAD_ENV = "FLLIPER_FORMHP_COLLECT_LEAD"
#: every so many rounds the answers' times are read from the card (two events a link: ~1 ms a pass)
TIMES_EVERY = 8

i32, i64, u32, u64, vp = ctypes.c_int32, ctypes.c_int64, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p


class SeatC(ctypes.Structure):
    _fields_ = [("stream", vp), ("flag", u64 * MAX_DEPTH), ("slot", u64 * MAX_DEPTH), ("credit", u64 * MAX_DEPTH), ("status", vp), ("in_use", i32), ("mem_device", i32),
                ("credit_device", i32), ("credit_kind", i32)]


class OpenC(ctypes.Structure):
    _fields_ = [("seat", SeatC * MAX_SEATS), ("wait_fn", vp), ("write_fn", vp), ("header_rows", vp), ("words_host", vp), ("words_card", vp), ("timeout_ns", i64),
                ("header_cap", i32), ("events", i32), ("depth", i32), ("cuda_device", i32), ("flush", i32), ("rows_max", i32)]


class QueueC(ctypes.Structure):
    _fields_ = [("land", u64 * MAX_SEATS), ("hits", u64 * MAX_SEATS), ("row_bytes", i64), ("use0", u32), ("seat_mask", u32), ("rows", i32), ("sub", i32), ("k0", i32), ("k1", i32),
                ("header0", i32), ("bad_seat", i32), ("bad_chunk", i32), ("waits_memop", i32), ("waits_kernel", i32), ("seq", u32), ("event0", i64), ("cuda_error", i64)]


class AddC(ctypes.Structure):
    _fields_ = [("stream", vp), ("total", vp), ("land", u64 * MAX_SEATS), ("hits", u64 * MAX_SEATS), ("ridx", u64 * MAX_SEATS), ("event", i64 * MAX_SEATS), ("row0", i64), ("row1", i64),
                ("cuda_error", i64), ("rows", i32), ("sub", i32), ("hidden", i32), ("kind", i32), ("seat_mask", u32), ("pad_", i32)]


class ExpectC(ctypes.Structure):
    _fields_ = [("seq", u32), ("chunk", u32), ("rows_max", i32), ("seat", i32)]


class HitRows(NamedTuple):
    """Which rows a seat of HIT rows answers for the chunks ``[k0, k1)`` of one window, where the card keeps it: ``ridx`` = the address of chunk k0's list (int64, per chunk a permutation of its rows
    from 0, the hit rows in front; the chunks lie one behind the other), ``hits`` = of its count (int32, one a chunk), ``ready`` = the event behind which both are written (None = nobody recorded
    one), ``keep`` = the tensors."""
    k0: int
    k1: int
    ridx: int
    hits: int
    ready: Any
    keep: Tuple[torch.Tensor, ...]


def most_rows() -> int:
    """The switch, read once per prefill round: passes of up to so many rows go this way, 0 = none (formhp_exchange._env_rows: 1 = every pass)."""
    from flliper.srt.layers.moe.formhp_exchange import _env_rows

    return _env_rows(ENV, "1")


def on() -> bool:
    return most_rows() > 0


def lead_windows() -> int:
    """How far the thread may run ahead. Two windows keep the request rows of one more window alive (16 384 rows x 5 120 bytes = 80 MiB on the Qwen) and give a thread that stops for the partners one
    more layer to catch up in: replayed on the marked passes of start 16e, 0.7 to 1.7 % of a pass (karte/experten/durchgang_nachspiel.py); to be measured."""
    try:
        n = int(str(os.environ.get(LEAD_ENV, "") or LEAD).strip())
    except ValueError:
        n = LEAD
    return max(1, min(LEAD_MAX, n))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the library
# ---------------------------------------------------------------------------------------------------------------------------------------------
class Lib:
    """The loaded library of one kind ("cuda" / "cpu"). On a card nothing but :attr:`event_sync` waits for anything, so the other calls keep the GIL: letting it go for some microseconds hands
    it to the next thread that wants it, and this thread gets it back when that one is done. The CPU build's adds wait for the partners' threads: there every call lets it go."""

    def __init__(self, kind: str, path: str):
        self.kind, self.path = kind, path
        free = ctypes.CDLL(path)
        held = ctypes.PyDLL(path) if kind == "cuda" else free

        def bind(dll: Any, name: str, res: Any, *args: Any) -> Any:
            f = getattr(dll, name)
            f.restype, f.argtypes = res, list(args)
            return f

        self.abi = bind(free, "formhp_col_abi", ctypes.c_int, ctypes.POINTER(u64), ctypes.c_int)
        self.open = bind(free, "formhp_col_open", ctypes.c_int, ctypes.POINTER(OpenC), ctypes.POINTER(vp))
        self.close = bind(free, "formhp_col_close", ctypes.c_int, vp)
        self.warm = bind(free, "formhp_col_warm", ctypes.c_int, ctypes.c_int)
        self.check = bind(free, "formhp_col_check", ctypes.c_int, vp, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ExpectC))
        self.event_ms = bind(free, "formhp_col_event_ms", ctypes.c_int, vp, i64, ctypes.POINTER(i64), ctypes.c_int, ctypes.POINTER(ctypes.c_float))
        self.event_sync = bind(free, "formhp_col_event_sync", ctypes.c_int, vp, i64, i64)
        self.queue = bind(held, "formhp_col_queue", ctypes.c_int, vp, ctypes.POINTER(QueueC))
        self.add = bind(held, "formhp_col_add", ctypes.c_int, vp, ctypes.POINTER(AddC))
        self.stamp = bind(held, "formhp_col_stamp", i64, vp, vp)
        self.event_query = bind(held, "formhp_col_event_query", ctypes.c_int, vp, i64)
        self.event_wait = bind(held, "formhp_col_event_wait", ctypes.c_int, vp, i64, vp)
        buf = (u64 * 8)()
        n = self.abi(buf, 8)
        want = (ABI_VERSION, ctypes.sizeof(OpenC), ctypes.sizeof(QueueC), ctypes.sizeof(AddC), OpenC.wait_fn.offset, QueueC.event0.offset, AddC.rows.offset, 1 if kind == "cuda" else 0)
        if n != 8 or tuple(buf) != want:
            raise RuntimeError(f"ABI drift: library {tuple(buf)} python {want}")


_LOADER = _pf.Loader("collect", Lib, MARK, "every answer is collected by a chain of its own, as before")
_FAILED, prepare, lib = _LOADER.failed, _LOADER.prepare, _LOADER.lib


def _code(rc: int) -> str:
    return f"code {rc & 0xFFFF}" + (f" cuda {rc >> 16}" if rc >> 16 else "")


# ---------------------------------------------------------------------------------------------------------------------------------------------
# an open collector and what is queued on it
# ---------------------------------------------------------------------------------------------------------------------------------------------
class Handle:
    """One ``formhp_col_open``: the fixed part of an exchange's collect (or of the self-test's)."""

    def __init__(self, lb: Lib, spec: OpenC, keep: Sequence[Any] = ()):
        self.lib, self.spec, self.keep = lb, spec, tuple(keep)
        p = vp()
        rc = lb.open(ctypes.byref(spec), ctypes.byref(p))
        if rc:
            raise RuntimeError(f"formhp_col_open refused: {_code(rc)}")
        self.h: Optional[int] = p.value

    def close(self) -> None:
        h, self.h = self.h, None
        if h:
            self.lib.close(h)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 -- the interpreter may be going down
            pass

    def query(self, ticket: int) -> bool:
        got = self.lib.event_query(self.h, ticket)
        if got not in (0, 1):
            raise RuntimeError(f"{MARK}: the event of a link could not be asked: {_code(got)}")
        return got == 1

    def sync(self, ticket: int, budget_s: float) -> bool:
        got = self.lib.event_sync(self.h, ticket, int(budget_s * 1e9))
        if got not in (0, 1):
            raise RuntimeError(f"{MARK}: the event of a link could not be waited for: {_code(got)}")
        return got == 1

    def order(self, ticket: int, stream: Any) -> None:
        """``stream`` (a ``cudaStream_t``) runs what comes next on it only after the ticket's work."""
        rc = self.lib.event_wait(self.h, ticket, stream)
        if rc:
            raise RuntimeError(f"{MARK}: a stream could not be ordered behind a link: {_code(rc)}")


class Done:
    """The event of a link as the rest of the exchange asks for it (``torch.cuda.Event``'s words): the watchdog, the next request into the slot, the round's end."""

    __slots__ = ("hd", "ticket", "device")

    def __init__(self, hd: Handle, ticket: int, device: torch.device):
        self.hd, self.ticket, self.device = hd, ticket, device

    def query(self) -> bool:
        return self.hd.query(self.ticket)

    def wait(self, stream: Any = None) -> None:
        if self.device.type == "cuda" and stream is None:
            stream = torch.cuda.current_stream(self.device)
        self.hd.order(self.ticket, None if stream is None else stream.cuda_stream)

    def synchronize(self) -> None:
        while not self.hd.sync(self.ticket, 1.0):
            pass

    def sync_for(self, budget_s: float) -> bool:
        return self.hd.sync(self.ticket, budget_s)


def _inbox(ex: Any, seat: int, offset: int) -> Tuple[torch.Tensor, int]:
    """(tensor, offset in it) of an offset of the host's window as seat ``seat`` answers into it: the region of this card that is its alone (an exchange whose partners answer into two places,
    qwen-uebertrag-1223 q16), else the window."""
    home = getattr(ex, "_home", None)
    return (ex.window, int(offset)) if home is None else ex._at(int(offset) + home(seat))


class WindowLink:
    """A queued link for the chain's watchdog (:class:`formhp_devorder.Link`'s fields): whose it is, whether it ran, which word frees it when its partner is dead."""

    __slots__ = ("ex", "seat", "slot", "want", "peer", "layer", "chunk", "done", "released")
    mode = "window"

    def __init__(self, ex: Any, seat: int, slot: int, want: int, peer: int, layer: int, chunk: int, done: Done):
        self.ex, self.seat, self.slot, self.want, self.peer, self.layer, self.chunk, self.done, self.released = ex, seat, slot, want, peer, layer, chunk, done, False

    @property
    def arrival(self) -> Done:
        return self.done

    @property
    def label(self) -> str:
        return f"{self.layer}:{self.chunk}:{self.seat}"

    @property
    def flag(self) -> Any:
        from flliper.srt.formhp_devorder import Word

        return Word.of(*_inbox(self.ex, self.seat, self.ex.geometry.host_part_arrive_flag(self.seat, self.slot)))


class _Rec(NamedTuple):
    """One queue call of the running round."""
    layer: int
    seq: int
    k0: int
    k1: int
    header0: int
    event0: int
    whole: bool     # no seat of hit rows in it


class CollectWindow:
    """The window way of one exchange (the host's side): the choice per round, the queue, the adds, the lead and the round's end."""

    def __init__(self, ex: Any):
        self.ex = ex
        self.hd: Optional[Handle] = None
        self.key: Any = None
        self.named: set = set()
        self.tested: Dict[Tuple[str, int], str] = {}
        self.rounds = 0
        self._q, self._a = QueueC(), AddC()
        self._forget()

    def _forget(self) -> None:
        self.round: Optional[int] = None
        self.rows = 0
        self.on = False
        self.ahead = LEAD
        self.pairs: List[Tuple[int, int]] = []
        self.device = torch.device("cpu")
        self.land: Dict[int, torch.Tensor] = {}
        self.booked = 0
        self.queued: Dict[int, int] = {}                        # layer -> chunks whose answers are queued
        self.added: Dict[int, int] = {}                         # layer -> chunks added
        self.tickets: Dict[int, Dict[int, List[int]]] = {}      # layer -> seat -> the chunks' tickets
        self.recs: List[_Rec] = []
        self.ordered: Dict[int, Any] = {}                       # seat of hit rows -> the event of its row lists its stream waits for already
        self.zero = -1
        self.links = self.headers = self.calls = 0
        self.issue_ms = self.lead_ms = 0.0
        self.modes = {"memop": 0, "kernel": 0}

    def outlook(self, device: torch.device) -> str:
        """The boot's look: load the library (built before: at once; else on a thread of its own) and test it on this card. -> the line. Never raises: without it the way before runs."""
        try:
            self.device = torch.device(device)
            why = "" if on() else f"switch {ENV}=0"
            if not why:
                lb = lib(self.device.type)
                why = self._tested(lb) if lb is not None else (_FAILED.get(self.device.type) or "the library is being built: tested with the first wide prompt")
        except Exception as exc:  # noqa: BLE001 -- named in the line
            why = f"{type(exc).__name__}: {exc}"[:300]
        return f"{MARK} BOOT {'on' if not why else 'OFF'} rank={self.ex.rank} why={why or '-'}"

    # ----- the way of a round -----------------------------------------------------------------------------------------------------------
    def begin(self, round_no: int, plan: Any, device: torch.device) -> bool:
        """Does prefill round ``round_no`` go the window way? Asked before its first request, answered once."""
        if self.round == round_no and self.rows == int(plan.rows):
            return self.on
        if self.on:
            self.end()              # a round that never came to its end (an aborted pass): its links are finished before new ones are queued
        self._forget()
        self.round, self.rows, self.device = round_no, int(plan.rows), torch.device(device)
        why = self._refusal(round_no, plan)
        if why:
            if why not in self.named:
                self.named.add(why)
                logger.info("%s OFF for a round of %d rows: %s -- its answers are collected chunk by chunk (each reason is named once)", MARK, self.rows, why)
            return False
        self.on, self.ahead = True, lead_windows()
        self.rounds += 1
        return True

    def _refusal(self, round_no: int, plan: Any) -> str:
        """'' = the round takes the window way, and everything it needs stands."""
        ex, g = self.ex, self.ex.geometry
        most = most_rows()
        if not most:
            return f"switch {ENV}=0"
        if int(plan.rows) > most:
            return f"more than {most} rows ({ENV})"
        if not ex.is_host or ex._mode != "put":
            return "not the host of a put exchange"
        if not g.is_prefill_window(int(plan.rows), plan.n_chunks):
            return "a decode window"
        pdt = g.partial_dtype(int(plan.rows), plan.n_chunks)
        if pdt not in KIND or g.hidden_size % UNIT or g.buffer_depth > MAX_DEPTH or len(g.peers) > MAX_SEATS:
            return f"a geometry the library does not take (partial {pdt}, hidden {g.hidden_size}, depth {g.buffer_depth}, {len(g.peers)} seats)"
        pairs = ex._seat_pairs(True)
        if not pairs:
            return "no partner in the round"
        st = ex._dc()
        fb = st["fallback_chunks"]
        ready = ex._devcollect_ready(torch.empty(0, device=self.device), pairs)
        st["fallback_chunks"] = fb      # that question counts a refused chunk; this one is about the round
        if not ready:
            return "the card does not collect by itself (see FORMHP-SE5-DEVCOLLECT)"
        lb = lib(self.device.type)
        if lb is None:
            return f"the library is not loaded ({_FAILED.get(self.device.type) or 'it is being built'})"
        ex._dc_round(round_no, self.device)
        if st.get("guard") is None:     # the chunk way has a watchdog on a card only: its CPU build waits on the caller's thread
            from flliper.srt.formhp_devorder import DevOrderGuard
            from flliper.srt.layers.moe.formhp_exchange import silent_s

            st["guard"] = DevOrderGuard(lambda: list(st["chains"].values()), live=ex.liveness, deadline_s=silent_s(), name=f"devcollect-r{ex.rank}",
                                        what=lambda: f"prompt pass of {int(plan.rows)} rows, round {round_no}").start()
        why = self._open(lb, pairs) or self._tested(lb) or self._landing(pairs, int(plan.rows), g.hidden_size * pdt.itemsize)
        if why:
            return why
        ex._dc_pass_note(round_no, int(plan.rows), True)
        self.pairs = pairs
        q = self._q
        q.seat_mask = sum(1 << s for s, _p in pairs)
        q.row_bytes, q.rows, q.sub = g.hidden_size * pdt.itemsize, int(plan.rows), int(g.prefill_sub_chunk_rows)
        a = self._a
        a.rows, a.sub, a.hidden, a.kind = q.rows, q.sub, g.hidden_size, KIND[pdt]
        for s in range(MAX_SEATS):
            q.hits[s] = a.hits[s] = a.ridx[s] = 0
            q.land[s] = a.land[s] = int(self.land[s].data_ptr()) if s in self.land else 0
        return ""

    def _credit(self, peer: int, offset: int) -> Optional[Tuple[int, int, int]]:
        """(address, 1 = as the card sees it, kind) of a seat's consumed word, or None. A route whose word takes no stream write (a V100's window under another driver) is written the way its flags
        go: by copies, here on the seat's own stream -- the word orders nothing but the slot's reuse, and the slot was read before it on that stream."""
        w = self.ex._dc_credit_word(peer, offset)
        if w is not None:
            return int(w.addr), int(bool(w.device)), CREDIT_WRITE
        f = getattr(self.ex.transport, "flag_copy_address", None)
        a = f(peer, offset) if f is not None else None
        return None if not a else (int(a), 1, CREDIT_COPY)

    def _open(self, lb: Lib, pairs: Sequence[Tuple[int, int]]) -> str:
        """The fixed part, opened with the first round and again when an address moved."""
        ex, g = self.ex, self.ex.geometry
        st = ex._dc()
        spec = OpenC()
        key: List[Any] = [lb.kind, int(st["hdr"].data_ptr())]
        copied = False
        for seat, peer in pairs:
            win, _o = _inbox(ex, seat, g.host_part_slot(seat, 0))
            ch = ex._dc_chain(seat, self.device)
            c = spec.seat[seat]
            c.in_use, c.mem_device = 1, int(bool(win.is_cuda))
            c.stream = ch.stream.cuda_stream if ch.stream is not None else None
            c.status = int(ch.status.data_ptr())
            base = int(win.data_ptr())
            for d in range(g.buffer_depth):
                c.flag[d] = base + _inbox(ex, seat, g.host_part_arrive_flag(seat, d))[1]
                c.slot[d] = base + _inbox(ex, seat, g.host_part_slot(seat, d))[1]
                got = self._credit(peer, g.peer_part_consumed_flag(d))
                if got is None:
                    return f"seat {seat} (rank {peer}): the route names no address of its consumed word"
                c.credit[d], c.credit_device, c.credit_kind = got
            copied = copied or c.credit_kind == CREDIT_COPY
            key.append((seat, base, c.slot[0], c.credit[0], c.credit_kind, c.stream))
        if self.hd is not None and self.hd.h and self.key == key:
            return ""
        from flliper.srt.formhp_capture_gate import gated_pin_if
        from flliper.srt.layers.moe.formhp_exchange import PEER_DEADLINE_S

        keep: List[Any] = [st["hdr"]]
        if copied:
            keep.append(gated_pin_if(lb.kind == "cuda", torch.zeros, EVENTS, dtype=torch.int32, what="collect_window.words"))
            keep.append(torch.zeros(EVENTS, dtype=torch.int32, device=self.device))
            spec.words_host, spec.words_card = int(keep[1].data_ptr()), int(keep[2].data_ptr())
        if lb.kind == "cuda":
            P = _pf.lib("cuda")
            spec.wait_fn, spec.write_fn = (ctypes.cast(f, vp).value for f in (P.formhp_pf_stream_wait_u32, P.formhp_pf_stream_write_u32))
        spec.header_rows, spec.header_cap = int(st["hdr"].data_ptr()), int(st["hdr"].shape[0])
        spec.timeout_ns, spec.events, spec.depth = int(PEER_DEADLINE_S * 1e9), EVENTS, g.buffer_depth
        spec.cuda_device = self.device.index if (self.device.type == "cuda" and self.device.index is not None) else -1
        spec.flush, spec.rows_max = 1, g.stride_rows
        # nemochonk-1224: the collector before is let go, not closed. The links of the round before are its own, and the first request of this round still asks whether they ran (dc_slot_pending); that ended
        # the server on 23.12.2026 ("the event of a link could not be asked: code 1001"). Every link holds its collector, and the last one to go closes it (Handle.__del__).
        self.hd = self.key = None
        try:
            self.hd = Handle(lb, spec, keep)
        except RuntimeError as exc:
            return str(exc)
        self.key = key
        logger.info("%s ON rank=%d seats=%s events=%d (every answer of a prefill window is queued with its request, one call for all chunks and seats; %s=0 = a chain per answer)", MARK, ex.rank,
                    ",".join(f"{s}:{'own_memory' if spec.seat[s].mem_device else 'staged'}/{'copy' if spec.seat[s].credit_kind == CREDIT_COPY else 'write'}" for s, _p in pairs), EVENTS, ENV)
        return ""

    def _tested(self, lb: Lib) -> str:
        if lb.kind == "cuda" and _pf.lib("cuda") is None:       # its stream waits and writes are ours: asked again with the next round
            return "libformhp_pf is not loaded"
        k = (lb.kind, self.device.index if self.device.index is not None else -1)
        got = self.tested.get(k)
        if got is None:
            got = self.tested[k] = selftest(lb, self.device)
        return f"the self-test failed: {got}" if got else ""

    def _landing(self, pairs: Sequence[Tuple[int, int]], rows: int, row_bytes: int) -> str:
        from flliper.srt import formhp_oom_retry as _oomr

        book, need = self.ex._dc()["land"], rows * row_bytes
        book.chunk_begin(need * len(pairs))
        try:
            for seat, _p in pairs:
                self.land[seat] = _oomr.alloc_staged(lambda: torch.empty(need, dtype=torch.uint8, device=self.device), need, "collect-window-land", self.device)
        except torch.cuda.OutOfMemoryError as exc:
            self.land.clear()
            book.chunk_free(need * len(pairs))
            return f"no room for the landing areas: {str(exc)[:160]}"
        self.booked = need * len(pairs)
        if self.device.type == "cuda":
            cur = torch.cuda.current_stream(self.device)
            for seat, _p in pairs:
                # the areas may be blocks this stream freed a moment ago and still writes: the seats' streams start behind all that is queued on it now
                self.ex._dc_chain(seat, self.device).depends_on(cur)
            self.zero = self.hd.lib.stamp(self.hd.h, cur.cuda_stream)
        else:
            self.zero = self.hd.lib.stamp(self.hd.h, None)
        return ""

    # ----- the links --------------------------------------------------------------------------------------------------------------------
    def _hit_rows(self, seq: int, k: int, upto: int) -> Tuple[int, Dict[int, HitRows]]:
        """The seats of hit rows from chunk ``k`` on: their row lists as the requests left them (``FormhpExchangeV2._compact_puts`` / ``_compact_ndev``), and how far (at most ``upto``) one call may
        go: as far as the lists of every seat lie in one piece -- a range whose rows :meth:`FormhpExchangeV2.compact_open` found at once, else a single chunk."""
        out: Dict[int, HitRows] = {}
        puts, ndev, sub = self.ex._compact_puts, getattr(self.ex, "_compact_ndev", {}), self._a.sub
        for seat, peer in self.pairs:
            if peer not in self.ex._compact:
                continue
            keep: List[torch.Tensor] = []
            r0 = n0 = 0
            ready, j = None, k
            while j < upto:
                a, b = puts.get((seq, j, seat)), ndev.get((seq, j, seat))
                if a is None or b is None:
                    from flliper.srt.layers.moe.formhp_exchange import FormhpHeaderMismatch

                    raise FormhpHeaderMismatch(f"{MARK}: seat {seat} (rank {peer}) answers its hit rows, and no compact put named them for seq {seq} chunk {j}")
                r, n = int(a[0].data_ptr()), int(b[0].data_ptr())
                if j == k:
                    r0, n0, ready = r, n, b[1]
                elif r != r0 + 8 * sub * (j - k) or n != n0 + 4 * (j - k) or b[1] is not ready:
                    break
                keep += [a[0], b[0]]
                j += 1
            out[seat] = HitRows(k, j, r0, n0, ready, tuple(keep))
            upto = j
        return upto, out

    def queue(self, layer: int, seq: int, use0: int, upto: int) -> None:
        """Queue the answers to the requests of window ``layer`` up to chunk ``upto`` (excluded) that are not queued yet. Called behind the requests, so a seat's links stand on its stream in the
        order the seat works."""
        k = self.queued.get(layer, 0)
        while k < upto:
            end, hits = self._hit_rows(seq, k, upto) if self.ex._compact else (upto, {})
            self._queue(layer, seq, use0, k, end, hits)
            k = end

    def _queue(self, layer: int, seq: int, use0: int, k0: int, k1: int, hits: Dict[int, HitRows]) -> None:
        t0 = time.perf_counter()
        ex, q = self.ex, self._q
        st = ex._dc()
        D = int(ex.geometry.buffer_depth)
        n, m = k1 - k0, len(self.pairs)
        room = self.headers + n * m <= int(st["hdr"].shape[0])
        q.use0, q.seq, q.k0, q.k1, q.header0 = use0, seq, k0, k1, (self.headers if room else -1)
        for seat, _p in self.pairs:
            hr = hits.get(seat)
            q.hits[seat] = 0 if hr is None else hr.hits - 4 * k0
            if hr is not None and self.device.type == "cuda":       # the landing asks the list how many rows count
                ch = ex._dc_chain(seat, self.device)
                if hr.ready is None:
                    ch.depends_on(torch.cuda.current_stream(self.device))
                elif self.ordered.get(seat) is not hr.ready:
                    self.ordered[seat] = hr.ready
                    ch.stream.wait_event(hr.ready)
        rc = self.hd.lib.queue(self.hd.h, ctypes.byref(q))
        if rc:
            from flliper.srt.layers.moe.formhp_exchange import FormhpTransportUnusable

            raise FormhpTransportUnusable(f"{MARK}: layer {layer}: the link of seat {q.bad_seat}, chunk {q.bad_chunk} was refused ({_code(rc)}, driver {q.cuda_error}) -- the round cannot go on "
                                          "with half a window queued")
        if room:
            self.headers += n * m
        else:
            st["hdr_unchecked"] += n * m
        t, tk = int(q.event0), self.tickets.setdefault(layer, {})
        chains, slot_links = st["chains"], st["slot_links"]
        for seat, peer in self.pairs:
            links, mine = chains[seat].links, tk.setdefault(seat, [])
            for k in range(k0, k1):
                ln = WindowLink(ex, seat, k % D, (use0 + k // D) % (1 << 32), peer, layer, k, Done(self.hd, t, self.device))
                links.append(ln)
                slot_links[(seat, k % D)] = (self.round, layer, k, ln)      # what a later request into this slot is ordered behind
                mine.append(t)
                t += 1
        self.recs.append(_Rec(layer, seq, k0, k1, q.header0, int(q.event0), not hits))
        self.queued[layer] = k1
        self.links += n * m
        self.calls += 1
        self.modes["memop"] += q.waits_memop
        self.modes["kernel"] += q.waits_kernel
        self.issue_ms += (time.perf_counter() - t0) * 1000.0

    def add(self, layer: int, seq: int, total: torch.Tensor, k: int) -> None:
        """Every answer of window ``layer`` up to chunk ``k`` (included) that is not in yet, into ``total``, on the current stream; the caller's thread goes on at once."""
        k0, k1 = self.added.get(layer, 0), k + 1
        if k1 > self.queued.get(layer, 0):
            raise RuntimeError(f"{MARK}: layer {layer}: chunk {k} is to be added, its answers are queued up to {self.queued.get(layer, 0)}")
        if total.dtype != torch.float32 or not total.is_contiguous() or int(total.shape[0]) != self.rows:
            raise RuntimeError(f"{MARK}: the sum is {tuple(total.shape)} {total.dtype}, the round has {self.rows} rows")
        while k0 < k1:
            end, hits = self._hit_rows(seq, k0, k1) if self.ex._compact else (k1, {})
            self._add(layer, seq, total, k0, end, hits)
            k0 = end
        self.added[layer] = k1
        if k1 * self._a.sub >= self.rows:
            for d in (self.tickets, self.added):
                if layer - self.ahead - 1 in d:
                    del d[layer - self.ahead - 1]

    def _add(self, layer: int, seq: int, total: torch.Tensor, k0: int, k1: int, hits: Dict[int, HitRows]) -> None:
        t0 = time.perf_counter()
        a, cur = self._a, None
        a.total, a.seat_mask = int(total.data_ptr()), self._q.seat_mask
        a.row0, a.row1 = k0 * a.sub, min(k1 * a.sub, self.rows)
        if self.device.type == "cuda":
            cur = torch.cuda.current_stream(self.device)
            a.stream = cur.cuda_stream
        for seat, _p in self.pairs:
            hr = hits.get(seat)
            a.hits[seat] = 0 if hr is None else hr.hits - 4 * k0
            a.ridx[seat] = 0 if hr is None else hr.ridx - 8 * a.row0
            a.event[seat] = self.tickets[layer][seat][k1 - 1]
        rc = self.hd.lib.add(self.hd.h, ctypes.byref(a))
        if rc:
            raise RuntimeError(f"{MARK}: layer {layer}: the answers of chunks {k0} to {k1 - 1} could not be added ({_code(rc)}, driver {a.cuda_error})")
        if hits:
            from flliper.srt import formhp_pendfree as _pendfree

            # the lists were read by the seats' streams (this stream waited for those) and are read by the add: given back when this stream is past it
            tk = _pendfree.hold([t for hr in hits.values() for t in hr.keep], [cur])
            if tk is not None:
                tk.release("head")
            for seat in hits:
                for k in range(k0, k1):
                    self.ex._compact_puts.pop((seq, k, seat), None)
                    self.ex._compact_ndev.pop((seq, k, seat), None)
        self.calls += 1
        self.issue_ms += (time.perf_counter() - t0) * 1000.0

    # ----- the lead ---------------------------------------------------------------------------------------------------------------------
    def _given_up(self) -> bool:
        """The watchdog has found a partner gone. From then on it lets every link go at each of its looks and the round's end raises: nothing of this pass counts any more, and the thread waits for no window
        of it. Waited for one by one, each of the windows left took another look of the watchdog, a quarter of a second (measured on the cards: 48 layers, 14.5 s at a patience of 3)."""
        guard = self.ex._dc().get("guard")
        return guard is not None and guard.scan.fault is not None

    def lead(self, layer: int, idle: Any = None) -> float:
        """Before the thread opens window ``layer``: wait until every partner has answered window ``layer - ahead``. ``idle`` = work of the thread's own that may become possible meanwhile, called
        about every millisecond. Seconds waited."""
        back = self.tickets.get(layer - self.ahead)
        if not back:
            return 0.0
        t0 = time.perf_counter()
        from flliper.srt.layers.moe.formhp_exchange import PEER_DEADLINE_S, FormhpPeerDeadline

        for seat, ts in back.items():
            while not self._given_up() and not self.hd.sync(ts[-1], 0.25 if idle is None else 0.001):
                if idle is not None:
                    idle()
                # a dead partner is the watchdog's: it writes the word the link waits for, the round's end raises. This is only the end of patience should it be gone as well
                if time.perf_counter() - t0 > PEER_DEADLINE_S + 30.0:
                    raise FormhpPeerDeadline(self.ex._seat_rank(seat), "arrival", f"{MARK}: window {layer - self.ahead} of round {self.round} is not answered", PEER_DEADLINE_S)
        s = time.perf_counter() - t0
        self.lead_ms += s * 1000.0
        return s

    # ----- the round's end --------------------------------------------------------------------------------------------------------------
    def end(self) -> str:
        """Block until every link ran (partners' liveness and the deadline watched as before), check the headers, give the landing areas back. -> the round's line."""
        from flliper.srt import formhp_devorder as _D
        from flliper.srt.layers.moe import formhp_exchange as FX

        ex = self.ex
        st = ex._dc()
        t0 = time.perf_counter()
        guard = st.pop("guard", None)
        scan = guard.stop() if guard is not None else None
        chains = [c for c in st["chains"].values() if c.links]
        try:
            ran = (scan is None or scan.fault is None) and all(c.links[-1].done.sync_for(0.05) for c in chains)
            if not ran or any(int(c.status[0]) != 0 for c in chains):
                _D.watch_all(chains, live=ex.liveness, deadline_s=FX.silent_s(), scan=scan)
        except _D.DevOrderAbort as exc:
            ex.stats["aborts"] += 1
            raise FX.FormhpPeerGone(exc.peer if exc.peer is not None else -1, "arrival", exc.why, exc.waited_s) from None
        except _D.DevOrderTimeout as exc:
            ex.stats["aborts"] += 1
            raise FX.FormhpPeerDeadline(-1, "arrival", str(exc), FX.PEER_DEADLINE_S) from None
        finally:
            for c in chains:
                c.links = []
            self.on = False
            book = st["land"]
            self.land.clear()       # every seat's stream is through (or the round is void); the adds read them on this stream, where the blocks go back
            book.chunk_free(self.booked)
            book.refresh()
        t_card = time.perf_counter()
        end_ms = (t_card - t0) * 1000.0
        self._check_headers(st)
        if self.rounds % TIMES_EVERY == 1:
            self._times()
        st["rounds"] += 1
        fb, st["fb_seen"] = st["fallback_chunks"] - st.get("fb_seen", 0), st["fallback_chunks"]
        chunks = sum(r.k1 - r.k0 for r in self.recs)
        line = (f"FORMHP-SE5-DEVCOLLECT round={self.round} chunks={chunks} links={self.links} modes={','.join(f'{k}:{v}' for k, v in self.modes.items() if v) or '-'} "
                f"issue_ms={self.issue_ms:.1f} end_wait_ms={end_ms:.1f} hdr_unchecked={st['hdr_unchecked']} fallback_chunks={fb} fallback_total={st['fallback_chunks']} "
                f"selftest={st['selftest'] or '-'} way=window calls={self.calls} ahead={self.ahead} lead_ms={self.lead_ms:.1f} land_mib={self.booked / 2**20:.1f}")
        logger.info("%s (issue = host ms queueing the links and the adds; lead = host ms waiting for the partners to finish the window before; end_wait = the round's end; %s)", line, MARK)
        ex._xwin_credit_line(self.round)
        self._forget()
        st["pass_end"] = (t_card, time.perf_counter(), end_ms)      # FORMHP-PASS-END, as the chunk way's end says it
        return line

    def _check_headers(self, st: Dict[str, Any]) -> None:
        from flliper.srt.layers.moe import formhp_exchange as FX
        from flliper.srt.layers.moe import formhp_prefill_compact as _pcm

        ex, want = self.ex, ExpectC()
        bad = self.hd.lib.check(self.hd.h, 0, self.headers, ctypes.byref(want))
        if bad != -1:
            ex.stats["aborts"] += 1
            words = tuple(int(v) & 0xFFFFFFFF for v in st["hdr"][max(0, bad)].tolist())
            where = f"collect_window (seat {want.seat}, rank {ex._seat_rank(want.seat)}, round {self.round})"
            ex._check_header(0, seq=int(want.seq), chunk_k=int(want.chunk), where=where, words=words)
            raise FX.FormhpHeaderMismatch(f"{where}: header {words}, expected seq {want.seq} chunk {want.chunk}")
        if all(r.whole for r in self.recs):
            return
        size = FX.HEADER_WORDS
        for r in self.recs:
            if r.whole or r.header0 < 0:
                continue
            for i, (seat, peer) in enumerate(self.pairs):
                if peer not in ex._compact:
                    continue
                a = r.header0 + i * (r.k1 - r.k0)
                for k, words in zip(range(r.k0, r.k1), st["hdr"][a: a + r.k1 - r.k0].view(-1, size).tolist()):
                    where = f"collect_window (seat {seat}, rank {peer}, layer {r.layer})"
                    rows = min((k + 1) * self._a.sub, self.rows) - k * self._a.sub
                    try:
                        c, n, _h = _pcm.check_words([w & 0xFFFFFFFF for w in words], seq=r.seq, chunk_k=k, dense_rows=rows, where=where, stride=ex.geometry.stride_rows)
                    except _pcm.FormhpCompactError as exc:
                        raise FX.FormhpHeaderMismatch(str(exc)) from None
                    if int(words[2]) != int(n):     # the landing put the card's own count of hit rows in the third word
                        raise FX.FormhpHeaderMismatch(f"{where}: the seat answered {n} rows, the host sent {int(words[2])} (seq {r.seq} chunk {k})")
                    if ex.compact_stats is not None:
                        ex.compact_stats.note(seat, c, n, 2 if self._a.kind == 0 else 4)

    def _times(self) -> None:
        """When each answer had landed, on the card's clock, into the collect's instrument (:class:`formhp_pfcollect.PfCollectClock`): the latest seat of a chunk against the first."""
        pcc = self.ex.pfcollect
        if pcc is None or self.zero < 0 or not self.links:
            return
        try:
            tk = (i64 * self.links)()
            j = 0
            for r in self.recs:
                n = len(self.pairs) * (r.k1 - r.k0)
                tk[j: j + n] = range(r.event0, r.event0 + n)
                j += n
            ms = (ctypes.c_float * self.links)()
            self.hd.lib.event_ms(self.hd.h, self.zero, tk, self.links, ms)
            t = torch.frombuffer(ms, dtype=torch.float32)
            seats, j, spread, windows = [s for s, _p in self.pairs], 0, 0.0, 0
            last, first0 = {s: 0 for s in seats}, 0
            for r in self.recs:
                n = r.k1 - r.k0
                w = t[j: j + n * len(seats)].view(len(seats), n)
                j += n * len(seats)
                if float(w.min()) < 0.0:
                    continue
                windows += n
                spread += float((w.max(dim=0).values - w.min(dim=0).values).sum())
                for i in w.argmax(dim=0).tolist():
                    last[seats[i]] += 1
                first0 += int((w.argmin(dim=0) != 0).sum())
            pcc.landed("window", windows, spread, last, first0)
        except Exception:  # noqa: BLE001 -- an instrument never breaks the round's end
            logger.debug("%s: the answers' times", MARK, exc_info=True)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the self-test
# ---------------------------------------------------------------------------------------------------------------------------------------------
def selftest(lb: Lib, device: torch.device) -> str:
    """The library's whole way once on THIS card, in memory of its own: three seats (answers in the card's memory, in host memory with every row, in host memory with hit rows), a window of
    three chunks over two slots, and OLD answers in every slot when the links are queued -- the case that must not slip through: a slot always holds the answer of an earlier window. '' = passed."""
    try:
        return _selftest(lb, torch.device(device))
    except Exception as exc:  # noqa: BLE001 -- named, the way before runs
        return f"{type(exc).__name__}: {exc}"[:300]


def _selftest(lb: Lib, device: torch.device) -> str:
    cuda = lb.kind == "cuda"
    H, SUB, ROWS, DEPTH, OLD, SEQ = 64, 96, 250, 2, 6, 77
    seats, chunks = 3, 3
    streams: List[Any] = []
    if cuda:
        from flliper.srt.formhp_devorder import own_stream

        streams = [own_stream(device) for _ in range(seats + 2)]    # per seat, the sum's, the writer's
    from flliper.srt.formhp_capture_gate import gated_pin_if

    def pinned(size: Any, dtype: torch.dtype) -> torch.Tensor:
        return gated_pin_if(cuda, torch.zeros, size, dtype=dtype, what="collect_window.selftest")

    slot_b = 16 + SUB * H * 2
    slot_b = -(-slot_b // 16) * 16
    size = 64 + DEPTH * slot_b
    gen = torch.Generator().manual_seed(1223)
    host = [pinned(size, torch.uint8) for _ in range(seats)]
    mem = [host[0].to(device) if cuda else host[0], host[1], host[2]]
    credit, status, header = pinned((seats, DEPTH), torch.int32), pinned(2, torch.int32), pinned((16, 4), torch.int32)
    words = (pinned(64, torch.int32), torch.zeros(64, dtype=torch.int32, device=device))
    count = [min(SUB, ROWS - k * SUB) for k in range(chunks)]

    def write(seat: int, off: int, data: torch.Tensor) -> None:
        raw = data.contiguous().view(torch.uint8).reshape(-1)
        if mem[seat].is_cuda:
            with torch.cuda.stream(streams[-1]):
                mem[seat][off: off + raw.numel()].copy_(raw)
            streams[-1].synchronize()
        else:
            mem[seat][off: off + raw.numel()] = raw

    def answer(seat: int, k: int, rows: torch.Tensor, seq: int, use: int, chunk: int) -> None:
        at = 64 + (k % DEPTH) * slot_b
        write(seat, at + 16, rows)
        write(seat, at, torch.tensor([seq, chunk, chunks, int(rows.shape[0]) or 1], dtype=torch.int32))
        write(seat, 4 * (k % DEPTH), torch.tensor([use], dtype=torch.int32))

    for s in range(seats):              # the slots as a former window left them
        for d in range(DEPTH):
            answer(s, d, torch.full((SUB, H), 1.0e6, dtype=torch.bfloat16), SEQ - 1, OLD, d)
    data = [[torch.randn((count[k], H), generator=gen).to(torch.bfloat16) for k in range(chunks)] for _ in range(seats)]
    hits = torch.tensor([40, 0, count[2]], dtype=torch.int32)
    ridx = torch.cat([torch.randperm(c, generator=gen) for c in count]).to(torch.int64)
    spec = OpenC()
    for s in range(seats):
        c = spec.seat[s]
        c.in_use, c.mem_device, c.credit_device = 1, int(mem[s].is_cuda), 0
        c.credit_kind = CREDIT_COPY if s == 2 else CREDIT_WRITE
        c.stream, c.status = (streams[s].cuda_stream if cuda else None), int(status.data_ptr())
        for d in range(DEPTH):
            c.flag[d], c.slot[d] = int(mem[s].data_ptr()) + 4 * d, int(mem[s].data_ptr()) + 64 + d * slot_b
            c.credit[d] = int(credit[s, d:].data_ptr())
    if cuda:
        P = _pf.lib("cuda")
        spec.wait_fn, spec.write_fn = (ctypes.cast(f, vp).value for f in (P.formhp_pf_stream_wait_u32, P.formhp_pf_stream_write_u32))
    spec.header_rows, spec.header_cap, spec.rows_max = int(header.data_ptr()), 16, SUB
    spec.words_host, spec.words_card = int(words[0].data_ptr()), int(words[1].data_ptr())
    spec.timeout_ns, spec.events, spec.depth, spec.flush = int(20e9), 64, DEPTH, 1
    spec.cuda_device = device.index if (cuda and device.index is not None) else -1
    hd = Handle(lb, spec)
    base = torch.randn((ROWS, H), generator=gen)
    land = [torch.full((ROWS * H,), 1.0e6, dtype=torch.bfloat16, device=device) for _ in range(seats)]
    total, hits_c, ridx_c = base.clone().to(device), hits.to(device), ridx.to(device)
    if cuda:
        torch.cuda.current_stream(device).synchronize()
    q = QueueC()
    q.row_bytes, q.use0, q.seat_mask, q.rows, q.sub, q.k0, q.k1, q.header0, q.seq = H * 2, OLD + 1, (1 << seats) - 1, ROWS, SUB, 0, chunks, 0, SEQ
    for s in range(seats):
        q.land[s] = int(land[s].data_ptr())
    q.hits[2] = int(hits_c.data_ptr())
    rc = lb.queue(hd.h, ctypes.byref(q))
    if rc:
        return f"the links were refused ({_code(rc)}, driver {q.cuda_error})"
    e = lambda s, k: int(q.event0) + s * chunks + k     # noqa: E731
    why = ""
    try:
        time.sleep(0.004)
        if any(hd.query(e(s, k)) for s in range(seats) for k in range(chunks)) or bool(credit.any()):
            why = "a link ran on the old answer in its slot"
        for k in range(chunks):
            if why:
                break
            for s in range(seats):
                rows = data[s][k] if s != 2 else data[s][k][: int(hits[k])]
                if s == 2:              # rows behind the hit rows are none of the sum's
                    rows = torch.cat([rows, torch.full((count[k] - int(hits[k]), H), 1.0e6, dtype=torch.bfloat16)])
                answer(s, k, rows, SEQ, OLD + 1 + k // DEPTH, k)
                if not hd.sync(e(s, k), 5.0):
                    why = f"the link of seat {s} chunk {k} did not run on its answer"
                    break
                if int(credit[s, k % DEPTH]) != OLD + 1 + k // DEPTH:
                    why = f"the credit of seat {s} chunk {k} is {int(credit[s, k % DEPTH])}"
                    break
                if s + 1 < seats and hd.query(e(s + 1, k)):
                    why = f"the link of seat {s + 1} chunk {k} ran before its answer"
                    break
        if not why:
            a = AddC()
            a.stream, a.total, a.rows, a.sub, a.hidden, a.kind, a.seat_mask = (streams[-2].cuda_stream if cuda else None), int(total.data_ptr()), ROWS, SUB, H, 0, (1 << seats) - 1
            a.hits[2], a.ridx[2] = int(hits_c.data_ptr()), int(ridx_c.data_ptr())
            for s in range(seats):
                a.land[s] = int(land[s].data_ptr())
            for lo, hi in ((0, 2), (2, 3)):
                a.row0, a.row1 = lo * SUB, min(hi * SUB, ROWS)
                for s in range(seats):
                    a.event[s] = e(s, hi - 1)
                rc = lb.add(hd.h, ctypes.byref(a))
                if rc:
                    why = f"the add was refused ({_code(rc)}, driver {a.cuda_error})"
                    break
            if cuda:
                streams[-2].synchronize()
        if not why:
            want = base.clone()
            for k in range(chunks):
                at = k * SUB
                want[at: at + count[k]] += data[0][k].float() + data[1][k].float()
                n = int(hits[k])
                want[at + ridx[at: at + n]] += data[2][k][:n].float()
            off = float((total.cpu() - want).abs().max())
            if not off <= 1e-4:
                why = f"the sum is off by {off:.3g}"
        if not why and lb.check(hd.h, 0, seats * chunks, None) != -1:
            why = "a right header was refused"
        if not why:
            header[4, 0] = SEQ - 1      # seat 1, chunk 1 names the window before
            if lb.check(hd.h, 0, seats * chunks, None) != 4:
                why = "an old header passed"
        if not why and int(header[6, 2]) != 40:
            why = f"the count of hit rows came back as {int(header[6, 2])}"
        if not why and int(status[0]) != 0:
            why = "a wait gave up"
    finally:
        for s in range(seats):          # nothing of the test may stay parked on a stream
            for d in range(DEPTH):
                write(s, 4 * d, torch.tensor([OLD + 9], dtype=torch.int32))
        for s in range(seats):
            hd.sync(e(s, chunks - 1), 5.0)
        if cuda:
            for st in streams:
                st.synchronize()
        hd.close()
        _drop_streams(streams)
    logger.info("%s self-test %s (%s: old answers in every slot, three kinds of seats, three chunks over two slots, the sum and the headers)", MARK, why or "passed", lb.kind)
    return why


def _drop_streams(streams: Sequence[Any]) -> None:
    """The test's own driver streams go back: a stream that stays takes one of the card's 32 queues with it."""
    ext = getattr(torch.cuda, "ExternalStream", None)
    for st in streams:
        if ext is None or not isinstance(st, ext):
            continue
        try:
            ctypes.CDLL("libcuda.so.1").cuStreamDestroy_v2(vp(int(st.cuda_stream)))
        except Exception:  # noqa: BLE001 -- it stays, idle
            pass
