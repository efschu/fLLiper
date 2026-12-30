"""formhp-pf2b-runner-1108 REAL_RUNNER (part B): the MoE of a STAGE layer as a SENDER in the multi-sender exchange, and the OWNER side that
answers a foreign stage's windows.

WHERE IT SITS. A stage card (3080 / V100) runs its decoder layers itself during a PF2b episode. Each layer's MoE is routed on the stage card
(router + top-k of the materialized block), the card's OWN experts are computed locally (its tier), and the rows go to every FOREIGN owner
(``MultiSenderGeometry.seats_of(me)``) exactly as the 5090 sends them today: ALL rows + ids + weights, the owner masks to its tier
(Form B's masked-id pass). The partials come back into the card's sender inbox and are summed with the shared expert. The 5090's own stage
layers keep today's exchange (FormhpHostRuntime -> peers' serve loop with the cursor range); only the non-host stage cards are senders here.

SLOT FORMAT (owner block ``owner_req_slot(owner, sender, k)``; reused from formhp_exchange ``_pack`` / ``_unpack``: header + parts back to
back): header 16 B ``{layer, rows, seq, chunk_k}`` int32 | h ``[rows, H]`` bf16 | ids ``[rows, top_k]`` int32 | w ``[rows, top_k]`` fp32.
A partial (``sender_part_slot(sender, owner, k)``): header 16 B ``{layer, rows, seq, chunk_k}`` | ``[rows, H]`` at ``partial_slot_bytes``
(4 = fp32, 2 = bf16). FRAMED (Fix A, formhp_pf2b_frame) whenever the RECEIVER does not see remote writes in order (``framed_to``: a 3080, a
V100) -- the same rule as the hand-off (formhp_pf2b_regions Route.framed); into the 5090 plain. A framed payload is larger
(``framed_bytes``), so a chunk carries at most :func:`chunk_rows` rows -- both sides compute it from the same geometry.

COUNTERS. Per (sender, owner) one monotone chunk counter ``c`` over the EPISODE: slot ``c % depth``, use ``c // depth + 1`` -- the same
(slot, use) the program and the owner service use (formhp_pf2b_owner, test_windows_of_a_real_program). Every rank zeroes its OWN pf2b windows
at ARM (nobody writes them between episodes), so the counters restart at 0 per episode. The owner's partial credit wait is ``use - 1``.

DEVICE ORDER. On the cards every wait is a stream wait (formhp_pfcpp.stream_wait_u32) and every flag a stream write: the stage thread only
QUEUES the window (put requests -> WAIT partial arrive -> add -> CREDIT); nothing spins on the host. On the CPU (tests) the waits run in the
calling thread. Order inside a window: chunk k of every owner is put before chunk k + 1; chunk k's partial is collected before chunk
k + depth re-uses its slot; all partials are in before the window returns (the next window re-uses slots from use + 1).

SEAM (formhp_worker_forward.formhp_host_mlp): ``current_stage_sender()`` -- a thread-local read; inside ``stage_sender_scope(s)`` the MoE of
every layer the stage thread runs goes to ``s.moe`` instead of the host runtime (a worker has none).
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-SENDER"
HDR_BYTES = 16
_LOCAL = threading.local()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the thread-local seam
# ---------------------------------------------------------------------------------------------------------------------------------------------


def current_stage_sender() -> Optional["StageMoeSender"]:
    return getattr(_LOCAL, "sender", None)


@contextlib.contextmanager
def stage_sender_scope(sender: Optional["StageMoeSender"]) -> Iterator[None]:
    prev = getattr(_LOCAL, "sender", None)
    _LOCAL.sender = sender
    try:
        yield
    finally:
        _LOCAL.sender = prev


# ---------------------------------------------------------------------------------------------------------------------------------------------
# geometry of one chunk
# ---------------------------------------------------------------------------------------------------------------------------------------------


def req_row_bytes(hidden: int, top_k: int, dtype_bytes: int = 2) -> int:
    return int(hidden) * int(dtype_bytes) + int(top_k) * 4 + int(top_k) * 4


def part_row_bytes(hidden: int, partial_bytes: int) -> int:
    return int(hidden) * int(partial_bytes)


def _fits(slot_bytes: int, row_bytes: int, rows: int, framed: bool) -> bool:
    n = HDR_BYTES + int(rows) * int(row_bytes)
    if framed:
        from flliper.srt import formhp_pf2b_frame as _fr

        n = _fr.framed_bytes(n)
    return n <= int(slot_bytes)


def _max_rows(slot_bytes: int, row_bytes: int, stride: int, framed: bool) -> int:
    lo, hi = 0, int(stride)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _fits(slot_bytes, row_bytes, mid, framed):
            lo = mid
        else:
            hi = mid - 1
    return lo


def chunk_rows(ms: Any, sender: int, owner: int, framed_to: Set[int]) -> int:
    """Rows of one chunk between ``sender`` and ``owner``: the request must fit the owner's request slot and the partial the sender's part slot,
    each framed when its receiver is in ``framed_to``. Every rank derives it from the same geometry (the owner arms with it)."""
    b = ms.base
    rq = _max_rows(int(b.req_chunk_bytes), req_row_bytes(b.hidden_size, b.top_k, b.dtype_bytes), int(b.stride_rows), int(owner) in framed_to)
    pt = _max_rows(int(b.part_chunk_bytes), part_row_bytes(b.hidden_size, int(b.partial_slot_bytes)), int(b.stride_rows),
                   int(sender) in framed_to)
    n = min(rq, pt)
    if n <= 0:
        raise ValueError(f"PF2B-SENDER: no row fits a chunk {sender}->{owner} (req slot {b.req_chunk_bytes} B, part slot {b.part_chunk_bytes} B)")
    return n


def chunks_of(rows: int, per: int) -> List[Tuple[int, int]]:
    return [(a, min(int(rows), a + int(per))) for a in range(0, int(rows), int(per))] or [(0, 0)]


def req_salt(owner: int, sender: int) -> int:
    from flliper.srt import formhp_pf2b_frame as _fr

    return _fr.salt(step=0x40 | (int(owner) & 0x3F), sender=int(sender))


def part_salt(owner: int, sender: int) -> int:
    from flliper.srt import formhp_pf2b_frame as _fr

    return _fr.salt(step=0x80 | (int(sender) & 0x3F), sender=int(owner))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# pack / unpack
# ---------------------------------------------------------------------------------------------------------------------------------------------


def _hdr(layer: int, rows: int, seq: int, chunk_k: int, device: Any) -> torch.Tensor:
    return torch.tensor([int(layer), int(rows), int(seq), int(chunk_k)], dtype=torch.int32).view(torch.uint8).to(device)


def pack_request(layer: int, seq: int, chunk_k: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """header | h (bf16 as given) | ids int32 | w fp32 -- one uint8 payload (formhp_exchange ``_pack`` layout)."""
    dev = h.device
    return torch.cat([_hdr(layer, h.shape[0], seq, chunk_k, dev), h.contiguous().view(torch.uint8).reshape(-1),
                      ids.to(torch.int32).contiguous().view(torch.uint8).reshape(-1).to(dev),
                      w.to(torch.float32).contiguous().view(torch.uint8).reshape(-1).to(dev)])


def unpack_request_rows(body: torch.Tensor, rows: int, hidden: int, top_k: int, dtype: torch.dtype = torch.bfloat16
                        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``body`` = the payload (header included); rows known by the caller (no host read: enqueue-safe)."""
    eb = torch.empty((), dtype=dtype).element_size()
    nh, ni = int(rows) * int(hidden) * eb, int(rows) * int(top_k) * 4
    b = body[HDR_BYTES: HDR_BYTES + nh + 2 * ni].clone()
    return (b[:nh].view(dtype).view(int(rows), int(hidden)), b[nh: nh + ni].view(torch.int32).view(int(rows), int(top_k)),
            b[nh + ni:].view(torch.float32).view(int(rows), int(top_k)))


def unpack_request(body: torch.Tensor, hidden: int, top_k: int, dtype: torch.dtype = torch.bfloat16):
    """-> (layer, rows, seq, chunk_k, h, ids, w); reads the header on the host (tests / diagnostics)."""
    layer, rows, seq, k = (int(x) for x in body[:HDR_BYTES].clone().view(torch.int32).tolist())
    return (layer, rows, seq, k) + unpack_request_rows(body, rows, hidden, top_k, dtype)


def pack_partial(layer: int, seq: int, chunk_k: int, partial: torch.Tensor, partial_bytes: int) -> torch.Tensor:
    dt = torch.float32 if int(partial_bytes) == 4 else torch.bfloat16
    return torch.cat([_hdr(layer, partial.shape[0], seq, chunk_k, partial.device),
                      partial.to(dt).contiguous().view(torch.uint8).reshape(-1)])


def unpack_partial_rows(body: torch.Tensor, rows: int, hidden: int, partial_bytes: int) -> torch.Tensor:
    dt = torch.float32 if int(partial_bytes) == 4 else torch.bfloat16
    n = int(rows) * int(hidden) * int(partial_bytes)
    return body[HDR_BYTES: HDR_BYTES + n].view(dt).view(int(rows), int(hidden))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the wire: a slot write (+ framing) and its flag, a slot read (+ verification) after its flag -- stream-ordered on the cards
# ---------------------------------------------------------------------------------------------------------------------------------------------


def _kind(t: torch.Tensor) -> str:
    return "cuda" if t.is_cuda else "cpu"


def _word(win: torch.Tensor, off: int):
    from flliper.srt import formhp_devorder as DO

    return DO.Word.of(win, int(off))


def _sid(t: torch.Tensor) -> Optional[int]:
    return torch.cuda.current_stream(t.device).cuda_stream if t.is_cuda else None


def write_slot(win: torch.Tensor, off: int, payload: torch.Tensor, *, framed: bool, round_: int, salt_: int, stats: Any = None,
               fence: Optional[torch.Tensor] = None) -> None:
    """``payload`` into ``win[off:]`` (the receiver's window as this process maps it); framed: Fix A (frame + read-back fence)."""
    if framed:
        from flliper.srt import formhp_pf2b_frame as _fr

        dst = win[int(off): int(off) + _fr.framed_bytes(payload.numel())]
        (_fr.device_send if win.is_cuda else _fr.send)(dst, payload.to(win.device), int(round_), int(salt_), stats=stats, fence_word=fence)
        return
    win[int(off): int(off) + payload.numel()].copy_(payload.to(win.device), non_blocking=True)


def raise_flag(win: torch.Tensor, off: int, value: int) -> None:
    w = _word(win, off)
    from flliper.srt.layers.moe import formhp_pfcpp as _pf

    if _pf.stream_write_u32(w.addr, int(value), _sid(win), device=w.device, kind=_kind(win)) is None:
        if win.is_cuda:
            raise RuntimeError("PF2B-SENDER: the stream ops refused a flag write")
        w.view.fill_(int(value))     # CPU without the C++ stream ops: a plain store (tests)


def wait_flag(win: torch.Tensor, off: int, want: int, *, timeout_s: float, status: torch.Tensor, what: str) -> None:
    """The stream (cards) or the thread (CPU) waits until the word is not older than ``want``."""
    w = _word(win, off)
    from flliper.srt.layers.moe import formhp_pfcpp as _pf

    got = _pf.stream_wait_u32(w.addr, int(want), _sid(win), device=w.device, kind=_kind(win), timeout_s=float(timeout_s),
                              status_addr=status.data_ptr())
    if got is None:
        if win.is_cuda:
            raise RuntimeError(f"PF2B-SENDER: the stream ops refused the wait for {what}")
        t0 = time.monotonic()      # CPU without the C++ stream ops: wait here (tests)
        while int(w.view.item()) % (1 << 32) < int(want) % (1 << 32):
            if time.monotonic() - t0 > timeout_s:
                status[0] = 1
                break
            time.sleep(1e-4)
    if not win.is_cuda and int(status[0]) != 0:
        status[0] = 0
        raise TimeoutError(f"PF2B-SENDER: {what} not in after {timeout_s:.1f} s")


def read_slot(win: torch.Tensor, off: int, nbytes: int, *, framed: bool, round_: int, salt_: int, stats: Any = None,
              deadline_s: float = 2.0) -> torch.Tensor:
    """The slot's payload (``nbytes``) after its flag; framed: every tile verified, the rejected ones re-read (Fix A)."""
    if not framed:
        return win[int(off): int(off) + int(nbytes)].clone()
    from flliper.srt import formhp_pf2b_frame as _fr

    out = torch.empty(-(-int(nbytes) // 16) * 16, dtype=torch.uint8, device=win.device)
    slot = win[int(off): int(off) + _fr.framed_bytes(int(nbytes))]
    if win.is_cuda:
        if stats is None or not hasattr(stats, "cnt"):
            raise RuntimeError("PF2B-SENDER: a framed read on the card needs DeviceFrameStats (counters on the device)")
        _fr.device_receive(slot, int(nbytes), int(round_), int(salt_), out, stats)
    else:
        left = _fr.receive(slot, int(nbytes), int(round_), int(salt_), out, stats=stats, deadline_s=deadline_s)
        if left:
            raise RuntimeError(f"PF2B-SENDER: {left} tile(s) still wrong after the re-reads (Fix A deadline)")
    return out[: int(nbytes)]


def _frame_stats(link: str, device: Any) -> Any:
    from flliper.srt import formhp_pf2b_frame as _fr

    return _fr.DeviceFrameStats(link, device) if getattr(device, "type", str(device)) == "cuda" else _fr.FrameStats(link)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# sender
# ---------------------------------------------------------------------------------------------------------------------------------------------


def _default_route(mlp, h, forward_batch):
    from flliper.srt.formhp_worker_forward import _default_route as r

    return r(mlp, h, forward_batch)


def _default_shared(mlp, h):
    from flliper.srt.formhp_worker_forward import _default_shared as s

    return s(mlp, h)


def _round(episode: int, chunk: int) -> int:
    """formhp_pf2b_frame.frame_round -- the framed round of MoE chunk ``chunk`` in ``episode`` (review H2: bound to the episode)."""
    from flliper.srt import formhp_pf2b_frame as _fr

    return _fr.frame_round(episode, chunk)


class StageMoeSender:
    """The MoE windows of one stage card (rank ``rank``) for one episode.

    ``owner_views[o]`` = owner ``o``'s owner window as this process maps it (uint8, window-relative offsets of ``ms``); ``inbox`` = this card's
    own sender inbox (uint8); ``own_partial(layer, h, ids, w)`` -> fp32 ``[T, H]`` = this card's own tier share; ``framed_to`` = receivers
    that need Fix A framing (every rank but the 5090)."""

    def __init__(self, ms: Any, rank: int, *, owner_views: Mapping[int, torch.Tensor], inbox: torch.Tensor,
                 own_partial: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
                 route_fn: Callable[..., Tuple[torch.Tensor, torch.Tensor]] = _default_route,
                 shared_fn: Callable[..., Optional[torch.Tensor]] = _default_shared, framed_to: Optional[Set[int]] = None,
                 layer_of: Optional[Callable[[Any], int]] = None, timeout_s: float = 30.0, card: str = "", episode: int = 0):
        self.ms, self.rank = ms, int(rank)
        self.episode = int(episode)   # framed rounds = formhp_pf2b_frame.frame_round(episode, chunk) (review H2)
        self.seats = tuple(ms.seats_of(self.rank))
        missing = [o for o in self.seats if o not in owner_views]
        if missing:
            raise ValueError(f"PF2B-SENDER rank {rank}: no window view of owner(s) {missing}")
        self.owner_views, self.inbox = dict(owner_views), inbox
        self.own_partial, self.route_fn, self.shared_fn = own_partial, route_fn, shared_fn
        self.framed_to = set(int(x) for x in (framed_to if framed_to is not None else ()))
        self.layer_of = layer_of
        self.timeout_s, self.card = float(timeout_s), card or f"rank{rank}"
        b = ms.base
        self.hidden, self.top_k, self.depth = int(b.hidden_size), int(b.top_k), int(ms.depth)
        self.pbytes = int(b.partial_slot_bytes)
        self.rows_per = {o: chunk_rows(ms, self.rank, o, self.framed_to) for o in self.seats}
        self.count: Dict[int, int] = {o: 0 for o in self.seats}    # chunks sent per owner this episode
        # capgate-1109: built per episode (build_real), not per chunk; a pinned word is capture-unsafe beside another thread's recording
        from flliper.srt.formhp_capture_gate import gated_pin_if

        self.status = gated_pin_if(bool(inbox.is_cuda) and torch.cuda.is_available(), torch.zeros, 2, dtype=torch.int32, what="pf2b.sender.status")
        self.req_stats = {o: _frame_stats(f"req {self.rank}->{o}", inbox.device) for o in self.seats if o in self.framed_to}
        self.part_stats = {o: _frame_stats(f"part {o}->{self.rank}", inbox.device) for o in self.seats} if self.rank in self.framed_to else {}
        self._fence = {o: torch.zeros(1, dtype=torch.int32, device=owner_views[o].device) for o in self.seats}
        self.c = {"windows": 0, "rows": 0, "chunks": 0, "own_ms": 0.0, "xchg_ms": 0.0}

    def reset(self) -> None:
        """A new episode (the windows were zeroed at ARM): counters from 0."""
        self.count = {o: 0 for o in self.seats}
        self.c = {"windows": 0, "rows": 0, "chunks": 0, "own_ms": 0.0, "xchg_ms": 0.0}

    # -- one chunk ------------------------------------------------------------------------------------------------------------------------
    def _slot_use(self, c: int) -> Tuple[int, int]:
        return c % self.depth, c // self.depth + 1

    def _put(self, o: int, c: int, layer: int, seq: int, k: int, h, ids, w) -> None:
        slot, use = self._slot_use(c)
        win = self.owner_views[o]
        write_slot(win, self.ms.owner_req_slot(o, self.rank, slot), pack_request(layer, seq, k, h, ids, w), framed=o in self.framed_to,
                   round_=_round(self.episode, c), salt_=req_salt(o, self.rank), stats=self.req_stats.get(o), fence=self._fence[o])
        raise_flag(win, self.ms.owner_req_arrive_flag(o, self.rank, slot), use)

    def _collect(self, o: int, c: int, rows: int, acc: torch.Tensor) -> None:
        slot, use = self._slot_use(c)
        wait_flag(self.inbox, self.ms.sender_part_arrive_flag(self.rank, o, slot), use, timeout_s=self.timeout_s, status=self.status,
                  what=f"partial of owner {o} (slot {slot} use {use})")
        nbytes = HDR_BYTES + int(rows) * part_row_bytes(self.hidden, self.pbytes)
        body = read_slot(self.inbox, self.ms.sender_part_slot(self.rank, o, slot), nbytes, framed=self.rank in self.framed_to,
                         round_=_round(self.episode, c), salt_=part_salt(o, self.rank), stats=self.part_stats.get(o))
        acc += unpack_partial_rows(body, rows, self.hidden, self.pbytes).to(acc.dtype)
        # the partial slot is free again: the credit into the OWNER's window (the owner waits use - 1 before its next put there)
        raise_flag(self.owner_views[o], self.ms.owner_part_consumed_flag(o, self.rank, slot), use)

    # -- one window -----------------------------------------------------------------------------------------------------------------------
    def exchange(self, layer: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, acc: torch.Tensor, seq: int = 0) -> torch.Tensor:
        """Every foreign owner's partial of ``(h, ids, w)`` added into ``acc`` (fp32 ``[T, H]``)."""
        T = int(h.shape[0])
        plan = {o: chunks_of(T, self.rows_per[o]) for o in self.seats}
        base = dict(self.count)
        n_max = max(len(v) for v in plan.values()) if plan else 0
        t0 = time.perf_counter()
        for k in range(n_max):
            for o in self.seats:
                ch = plan[o]
                if k >= len(ch):
                    continue
                if k >= self.depth:
                    a, b = ch[k - self.depth]
                    self._collect(o, base[o] + k - self.depth, b - a, acc[a:b])
                a, b = ch[k]
                self._put(o, base[o] + k, layer, seq, k, h[a:b], ids[a:b], w[a:b])
        for o in self.seats:
            ch = plan[o]
            for k in range(max(0, len(ch) - self.depth), len(ch)):
                a, b = ch[k]
                self._collect(o, base[o] + k, b - a, acc[a:b])
            self.count[o] = base[o] + len(ch)
            self.c["chunks"] += len(ch)
        self.c["xchg_ms"] += (time.perf_counter() - t0) * 1e3
        return acc

    def moe(self, mlp: Any, hidden_states: torch.Tensor, forward_batch: Any, layer_id: Any) -> torch.Tensor:
        """The replacement of ``formhp_host_mlp`` on the stage thread: router -> own tier + every foreign owner -> + shared."""
        if hidden_states.shape[0] == 0:
            return hidden_states
        layer = int(self.layer_of(layer_id) if self.layer_of is not None else layer_id)
        ids, w = self.route_fn(mlp, hidden_states, forward_batch)
        shared = self.shared_fn(mlp, hidden_states)
        t0 = time.perf_counter()
        own = self.own_partial(layer, hidden_states, ids, w)
        acc = own.to(torch.float32) if own is not None else torch.zeros(hidden_states.shape[0], self.hidden, dtype=torch.float32,
                                                                            device=hidden_states.device)
        self.c["own_ms"] += (time.perf_counter() - t0) * 1e3
        self.exchange(layer, hidden_states, ids.to(torch.int32), w.to(torch.float32), acc, seq=self.c["windows"])
        self.c["windows"] += 1
        self.c["rows"] += int(hidden_states.shape[0])
        if shared is not None:
            acc = acc + shared.to(torch.float32)
        return acc.to(hidden_states.dtype)

    def frame_bad(self) -> int:
        n = 0
        for st in list(self.req_stats.values()) + list(self.part_stats.values()):
            chk = getattr(st, "check", None)
            if chk is not None:
                chk()
            n += int(st.c.get("final_bad", 0))
        return n

    def line(self, episode: int) -> str:
        c = self.c
        return (f"{MARK} card={self.card} episode={int(episode)} windows={c['windows']} rows={c['rows']} chunks={c['chunks']} "
                f"own_ms={c['own_ms']:.1f} xchg_ms={c['xchg_ms']:.1f} owners={list(self.seats)} framed_to={sorted(self.framed_to)} "
                f"rows_per={self.rows_per}")


# ---------------------------------------------------------------------------------------------------------------------------------------------
# owner side
# ---------------------------------------------------------------------------------------------------------------------------------------------


def owner_windows(ms: Any, owner: int, sender: int, block_rows: Sequence[int], layers: Sequence[int], *, framed_to: Set[int],
                  start: int = 0) -> List[Any]:
    """The windows ``owner`` answers for ``sender`` in the sender's issue order (per micro-batch, per layer of its segments in order, per
    chunk), with the episode's (slot, use) from chunk counter ``start`` on. ``Window.tag`` = (micro-batch index, layer, chunk, chunk counter)."""
    from flliper.srt.formhp_pf2b_owner import Window

    per = chunk_rows(ms, sender, owner, set(framed_to))
    D = int(ms.depth)
    out: List[Window] = []
    c = int(start)
    for j, R in enumerate(block_rows):
        for layer in layers:
            for k, (a, b) in enumerate(chunks_of(int(R), per)):
                out.append(Window(sender=int(sender), slot=c % D, use=c // D + 1, rows=b - a, tag=(j, int(layer), k, c)))
                c += 1
    return out


def make_owner_service(ms: Any, owner_rank: int, owner_window: torch.Tensor, part_views: Mapping[int, torch.Tensor],
                       tier_partial: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor], *, framed_to: Set[int],
                       device: Any = None, mode: str = "auto", timeout_s: float = 30.0, episode: int = 0) -> Any:
    """The owner service of ``owner_rank`` for the foreign stage senders (formhp_pf2b_owner.OwnerService): experts(window) = the request
    slot unpacked (rows from the window, no host read) + ``tier_partial`` (this card's tier only); put_partial(window) = the partial into the
    sender's part slot + its arrive word (framed when the sender is in ``framed_to``). ``part_views[s]`` = sender ``s``'s inbox as mapped here."""
    from flliper.srt import formhp_pf2b_owner as OW

    b = ms.base
    hidden, top_k, pbytes = int(b.hidden_size), int(b.top_k), int(b.partial_slot_bytes)
    ft = set(int(x) for x in framed_to)
    need_own = ms.required_owner_window_bytes(owner_rank)
    if owner_window.numel() < need_own:
        raise ValueError(f"PF2B-SENDER owner {owner_rank}: the owner window has {owner_window.numel()} B, the geometry needs {need_own} B "
                         "(pass the WHOLE window: formhp_pf2b_boot.BootWindows.own('req'))")
    for s, v in part_views.items():
        need = ms.required_sender_window_bytes(s)
        if v.numel() < need:
            raise ValueError(f"PF2B-SENDER owner {owner_rank}: the view of sender {s}'s inbox has {v.numel()} B, the geometry needs {need} B "
                             "(window-relative offsets incl. the arrive flags -- pass the WHOLE inbox: formhp_pf2b_sender.whole_window_views)")
    if device is None and owner_window.is_cuda:
        device = owner_window.device      # device chains on the card (a CPU chain cannot wait on a device word)
    held: Dict[Tuple[int, int], Tuple[int, int, torch.Tensor]] = {}
    req_stats = {s: _frame_stats(f"req {s}->{owner_rank}", owner_window.device) for s in ms.foreign_senders(owner_rank)} \
        if int(owner_rank) in ft else {}
    part_stats = {s: _frame_stats(f"part {owner_rank}->{s}", owner_window.device) for s in ms.foreign_senders(owner_rank) if s in ft}
    fences = {s: torch.zeros(1, dtype=torch.int32, device=v.device) for s, v in part_views.items()}
    counters = {"windows": 0, "rows": 0}

    def experts(w: Any) -> None:
        j, layer, k, c = w.tag
        nbytes = HDR_BYTES + int(w.rows) * req_row_bytes(hidden, top_k, int(b.dtype_bytes))
        body = read_slot(owner_window, ms.owner_req_slot(owner_rank, w.sender, w.slot), nbytes, framed=int(owner_rank) in ft,
                         round_=_round(episode, c), salt_=req_salt(owner_rank, w.sender), stats=req_stats.get(w.sender))
        h, ids, wt = unpack_request_rows(body, w.rows, hidden, top_k)
        part = tier_partial(int(layer), h, ids, wt)
        held[(w.sender, c)] = (int(layer), int(k), part)
        counters["windows"] += 1
        counters["rows"] += int(w.rows)

    def put_partial(w: Any) -> None:
        j, layer, k, c = w.tag
        layer_, k_, part = held.pop((w.sender, c))
        win = part_views[w.sender]
        write_slot(win, ms.sender_part_slot(w.sender, owner_rank, w.slot), pack_partial(layer_, j, k_, part, pbytes),
                   framed=w.sender in ft, round_=_round(episode, c), salt_=part_salt(owner_rank, w.sender), stats=part_stats.get(w.sender),
                   fence=fences.get(w.sender))
        raise_flag(win, ms.sender_part_arrive_flag(w.sender, owner_rank, w.slot), w.use)

    svc = OW.OwnerService(ms, int(owner_rank), owner_window, experts=experts, put_partial=put_partial, device=device, mode=mode,
                          timeout_s=timeout_s)
    svc.pf2b_counters = counters
    svc.pf2b_stats = {"req": req_stats, "part": part_stats}
    svc.pf2b_count = {}          # foreign sender -> chunks armed this episode (the (slot, use) counter continues across passes)
    svc.pf2b_threads = []
    svc.pf2b_errors = []

    def arm_pass(pb: Any, order: Any, host_rank: int = 0) -> int:
        """Arm the windows of every foreign STAGE sender of this pass (``pb`` = formhp_pf2b_passes.PassBlocks, ``order`` = StageOrder):
        one thread per sender (a host chain waits in the arming thread; a device chain only queues) -- returns at once; ``join_pass``."""
        rows = [int(x.rows) for x in pb.blocks]
        n = 0
        for s in ms.foreign_senders(int(owner_rank)):
            if int(s) == int(host_rank):
                continue          # the host's own stage layers use today's exchange (the peers' serve loop), not this block
            layers = [l for g in order.segments if int(g.card_rank) == int(s) for l in range(int(g.l0), int(g.l1))]
            if not layers:
                continue
            wins = owner_windows(ms, int(owner_rank), int(s), rows, layers, framed_to=ft, start=svc.pf2b_count.get(int(s), 0))
            svc.pf2b_count[int(s)] = svc.pf2b_count.get(int(s), 0) + len(wins)
            n += len(wins)

            def run(wins=wins) -> None:
                try:
                    svc.arm(wins)
                except BaseException as exc:  # noqa: BLE001 -- raised by join_pass
                    svc.pf2b_errors.append(exc)

            t = threading.Thread(target=run, name=f"pf2b-owner{owner_rank}<-{s}", daemon=True)
            svc.pf2b_threads.append(t)
            t.start()
        return n

    def join_pass(timeout_s: float = 120.0) -> None:
        deadline = time.monotonic() + float(timeout_s)
        for t in svc.pf2b_threads:
            t.join(max(0.0, deadline - time.monotonic()))
        alive = [t.name for t in svc.pf2b_threads if t.is_alive()]
        svc.pf2b_threads = [t for t in svc.pf2b_threads if t.is_alive()]
        errs, svc.pf2b_errors = list(svc.pf2b_errors), []
        if errs:
            raise RuntimeError(f"PF2B-OWNER rank {owner_rank}: {type(errs[0]).__name__}: {errs[0]}") from errs[0]
        if alive:
            raise TimeoutError(f"PF2B-OWNER rank {owner_rank}: {alive} still arming after {timeout_s:.0f} s")

    def reset_episode() -> None:
        svc.pf2b_count = {}

    svc.arm_pass, svc.join_pass, svc.reset_episode = arm_pass, join_pass, reset_episode
    return svc


def whole_window_views(bw: Any, rp: Any, ms: Any, me: int) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """The WHOLE windows this rank writes into (window-relative offsets of ``ms``, flags included -- the route views of the region plan are
    slot-set slices without the flags): (owner windows of every seat of ``me`` as a sender, sender inboxes of every foreign sender of ``me``
    as an owner). Built as routes at offset 0 over the region of the plan's route (an owner's region, a V100 owner's too since S5a; holder ``@as:`` forms)."""
    from flliper.srt.formhp_pf2b_regions import Route

    me = int(me)
    owners: Dict[int, torch.Tensor] = {}
    parts: Dict[int, torch.Tensor] = {}
    for o in ms.seats_of(me) if me in ms.senders else ():
        r = rp.route("req", me, o)
        owners[int(o)] = bw.view(Route("req", me, int(o), r.region, 0, ms.required_owner_window_bytes(o), framed=r.framed), "src")
    for s in ms.foreign_senders(me):
        try:
            r = rp.route("part", me, s)
        except KeyError:
            continue
        parts[int(s)] = bw.view(Route("part", me, int(s), r.region, 0, ms.required_sender_window_bytes(s), framed=r.framed), "src")
    return owners, parts


def peer_tier_partial(rt: Any) -> Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """A 3080's tier share for a request: classify on its tier map, masked tier inputs, its Marlin experts -- the calls of
    FormhpPeerRuntime._serve (Python classify; the C++ fused classify keeps its round-end range check, which a stage window has not)."""
    from flliper.srt.formhp_worker_forward import tier_inputs

    def fn(layer: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        dev = rt.device
        if h.device != dev:
            h, ids, w = h.to(dev), ids.to(dev), w.to(dev)
        cls = rt.tier_map.classify(int(layer), ids)
        slots, weights = tier_inputs(cls, rt.my_tier, w)
        return rt.experts(int(layer), h, slots, weights)

    return fn


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-layerbound-1121: the stage computes the MoE of its layers ALONE (this form; the design's "Option 2", never built)
# ---------------------------------------------------------------------------------------------------------------------------------------------
# (point 1).
# 21.11.: the card that computes the block
# loads / streams to ITSELF, host -> device -- the path the 5090's prefill has (formhp_cold_stream) and the 3080s too since formhp-peercold-1026
# (PeerColdExecutor, the same GpuStreamColdWave) -- never to the 5090. What StageMoeSender above does instead (the design's "Option 1"): the placement
# stays the decode's (by heat, over all layers), the stage sends ALL rows of every window to every other card and waits for their partials.

MARK_LOCAL = "FORMHP-PF2B-LAYERBOUND"


class StageLayerUnbound(RuntimeError):
    """A stage layer is not bound to its card: an expert of the layer lives on ANOTHER card (the episode's placement is not layer-bound, or not
    complete), an expert to stream has no host row, or the card has no cold ring. Named -- never a silently wrong sum: the episode ends by name."""


def layer_census(tier_of_row: Any, cpu_row_row: Any, my_tier: int, cpu_tier: int, no_row: int = -1) -> Tuple[int, List[int], List[Tuple[int, int]]]:
    """One layer of the tier tables as its stage card sees it: ``(experts resident HERE, the host rows of the experts to stream [sorted], the experts
    this card cannot compute as (expert, tier))``. The last list is what makes the layer UNBOUND: an expert on another card, or an expert on the
    CPU tier without a host row (nothing to stream it from; listed with ``cpu_tier``). Pure host arithmetic over one row of
    ``ExpertTierMap.host_tables()`` -- no device read."""
    import numpy as np

    t = np.asarray(tier_of_row).astype(np.int64).reshape(-1)
    r = np.asarray(cpu_row_row).astype(np.int64).reshape(-1)
    cold = t == int(cpu_tier)
    has_row = (r != int(no_row)) & (r >= 0)
    rows = sorted(int(x) for x in r[cold & has_row].tolist())
    foreign = [(int(e), int(t[e])) for e in np.flatnonzero((t != int(my_tier)) & ~cold).tolist()]
    foreign += [(int(e), int(cpu_tier)) for e in np.flatnonzero(cold & ~has_row).tolist()]
    return int((t == int(my_tier)).sum()), rows, foreign


class StageMoeLocal:
    """The MoE of one stage card's layers for one episode, computed on that card alone: router -> the experts of the layer that are resident HERE
    + the rest of the layer streamed host -> device into this card's own cold ring -> + shared. It sits at the seam of :class:`StageMoeSender`
    (``stage_sender_scope``): no window, no inbox, no foreign owner, no row leaves the card.

    ``census(layer)`` -> :func:`layer_census` of the card's tier tables, read ONCE per layer and episode (the placement does not change inside an
    episode: the heat exchange runs in the decode only); ``parts(layer, h, ids, w, host_rows)`` -> ``(own fp32 [T, H] | None, cold fp32 [T, H] |
    None)``; ``layers`` = the layers of this card's stage (None = any layer the stage thread runs)."""

    def __init__(self, rank: int, *, census: Callable[[int], Tuple[int, List[int], List[Tuple[int, int]]]],
                 parts: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor, List[int]], Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]],
                 hidden: int, route_fn: Callable[..., Tuple[torch.Tensor, torch.Tensor]] = _default_route,
                 shared_fn: Callable[..., Optional[torch.Tensor]] = _default_shared, layer_of: Optional[Callable[[Any], int]] = None,
                 layers: Optional[Sequence[int]] = None, card: str = "", episode: int = 0):
        self.rank, self.episode, self.hidden = int(rank), int(episode), int(hidden)
        self.census, self.parts, self.route_fn, self.shared_fn, self.layer_of = census, parts, route_fn, shared_fn, layer_of
        self.layers = None if layers is None else frozenset(int(l) for l in layers)
        self.card = card or f"rank{rank}"
        self.seats: Tuple[int, ...] = ()        # StageMoeSender's fields the stage service reads: no foreign owner, nothing framed
        self.framed_to: Set[int] = set()
        self._bound: Dict[int, Tuple[int, List[int]]] = {}
        self.c: Dict[str, Any] = {}
        self.reset()

    def reset(self) -> None:
        """A new episode: its placement is read afresh, the counters start at 0."""
        self._bound = {}
        self.c = {"windows": 0, "rows": 0, "chunks": 0, "own_ms": 0.0, "xchg_ms": 0.0, "layers": 0, "resident": 0, "streamed": 0}

    def frame_bad(self) -> int:
        return 0     # no framed link: nothing crosses a card

    def bound(self, layer: int) -> Tuple[int, List[int]]:
        """``(resident experts, host rows to stream)`` of ``layer`` -- or :class:`StageLayerUnbound` with the first expert that is not this card's."""
        layer = int(layer)
        got = self._bound.get(layer)
        if got is not None:
            return got
        if self.layers is not None and layer not in self.layers:
            raise StageLayerUnbound(f"{MARK_LOCAL} card={self.card} episode={self.episode}: layer {layer} is not a layer of this card's stage "
                                    f"{sorted(self.layers)[:1]}..{sorted(self.layers)[-1:]}")
        own, rows, foreign = self.census(layer)
        if foreign:
            e, t = foreign[0]
            raise StageLayerUnbound(f"{MARK_LOCAL} card={self.card} episode={self.episode}: layer {layer} is not bound to this card -- {len(foreign)} "
                                    f"of its experts can not be computed here (first: expert {e}, tier code {t}); {own} are resident, "
                                    f"{len(rows)} have a host row to stream. The episode's placement puts every expert of a stage layer on its "
                                    "stage card or on the CPU tier with a host row")
        got = (int(own), list(rows))
        self._bound[layer] = got
        self.c["layers"] += 1
        self.c["resident"] += got[0]
        self.c["streamed"] += len(got[1])
        return got

    def moe(self, mlp: Any, hidden_states: torch.Tensor, forward_batch: Any, layer_id: Any) -> torch.Tensor:
        """The replacement of ``formhp_host_mlp`` on the stage thread: router -> resident experts + the streamed rest -> + shared."""
        if hidden_states.shape[0] == 0:
            return hidden_states
        layer = int(self.layer_of(layer_id) if self.layer_of is not None else layer_id)
        _own_n, rows = self.bound(layer)
        ids, w = self.route_fn(mlp, hidden_states, forward_batch)
        shared = self.shared_fn(mlp, hidden_states)
        t0 = time.perf_counter()
        own, cold = self.parts(layer, hidden_states, ids.to(torch.int32), w.to(torch.float32), rows)
        acc = own.to(torch.float32) if own is not None else torch.zeros(hidden_states.shape[0], self.hidden, dtype=torch.float32,
                                                                            device=hidden_states.device)
        if cold is not None:
            acc = acc + cold.to(device=acc.device, dtype=torch.float32)
        self.c["own_ms"] += (time.perf_counter() - t0) * 1e3      # host time of the queueing (the cards run it stream-ordered)
        self.c["windows"] += 1
        self.c["rows"] += int(hidden_states.shape[0])
        if shared is not None:
            acc = acc + shared.to(torch.float32)
        return acc.to(hidden_states.dtype)

    def line(self, episode: int) -> str:
        c = self.c
        return (f"{MARK_LOCAL} card={self.card} episode={int(episode)} windows={c['windows']} rows={c['rows']} layers={c['layers']} "
                f"resident={c['resident']} streamed={c['streamed']} local_ms={c['own_ms']:.1f} owners=[] (every stage layer computed on this card: "
                "resident experts + host->device stream; no window to another card)")


def peer_layer_census(rt: Any) -> Callable[[int], Tuple[int, List[int], List[Tuple[int, int]]]]:
    """:func:`layer_census` over a partner card's own tier map (``FormhpPeerRuntime.tier_map``; its host copy, no device read after the first)."""
    from flliper.srt.layers.moe.formhp_tier_map import NO_ROW, TIER_CPU

    def fn(layer: int) -> Tuple[int, List[int], List[Tuple[int, int]]]:
        tier_of, _slot_of, cpu_row = rt.tier_map.host_tables()
        return layer_census(tier_of[int(layer)].numpy(), cpu_row[int(layer)].numpy(), int(rt.my_tier), int(TIER_CPU), int(NO_ROW))

    return fn


def peer_local_parts(rt: Any) -> Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor, List[int]], Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]:
    """A partner card's two shares of a stage window from ONE classify: its resident experts (:func:`peer_tier_partial`'s calls) and the rest of the
    layer through its own cold ring (``FormhpPeerRuntime.cold``, formhp_peer_cold.PeerColdExecutor: ``stage`` copies the host rows over THIS card's
    link and converts on the card, ``apply`` adds their partial). A layer with more rows than the ring holds goes in waves of the ring: a wave's
    ``pos_lut`` answers -1 for every row it does not hold, so the waves' partials add up to the layer's."""
    from flliper.srt.formhp_worker_forward import tier_inputs
    from flliper.srt.layers.moe.formhp_tier_map import TIER_CPU

    def fn(layer: int, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, host_rows: List[int]):
        dev = rt.device
        if h.device != dev:
            h, ids, w = h.to(dev), ids.to(dev), w.to(dev)
        cls = rt.tier_map.classify(int(layer), ids)
        slots, weights = tier_inputs(cls, rt.my_tier, w)
        own = rt.experts(int(layer), h, slots, weights)
        if not host_rows:
            return own, None
        pc = getattr(rt, "cold", None)
        if pc is None:
            raise StageLayerUnbound(f"{MARK_LOCAL}: layer {layer} has {len(host_rows)} expert(s) to stream but this card has no cold ring "
                                    "(FormhpPeerRuntime.cold, FLLIPER_FORMHP_PEER_COLD)")
        cs, cw = tier_inputs(cls, TIER_CPU, w)
        ring = max(1, int(getattr(pc, "ring_max", 0) or len(host_rows)))
        cold = None
        for a in range(0, len(host_rows), ring):
            staged = pc.stage(int(layer), list(host_rows[a: a + ring]))
            if staged is None:
                continue
            part = pc.apply(staged, h, cs, cw)
            cold = part if cold is None else cold + part
        return own, cold

    return fn
