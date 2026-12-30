# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ARRIVED: a partner card finds out for itself whether a decode request is complete behind its flag, and counts the ones that were not.

The kernels are formhp_csrc/formhp_xchg_kernels.cu; its FORMHP-ARRIVED block says what each part of the way there promises and what an RTX 3080 does not (``WRITES_ORDERING`` = NONE). In one sentence: the
partner's put lays a pattern no request can have over the request it answers, and the wait of the next request takes a place that still shows it for "not arrived yet": counted, read again until it is there.

Who: a partner whose window lies in its own memory and whose card does not say that it consumes other cards' writes in order: the 3080s, and the V100s since their windows lie there too
(FORMHP-V100-WINDOWS). A window in the host's memory and a card that says OWNER need no proof. Armed once at the start behind a self-test on this card: requests with missing places that are filled in later
come out whole, and with the proof off the same requests come out with holes (without that the test would say nothing).

A card that gets only its rows (FORMHP-SEATROWS, a V100): the h of the other rows never comes, and the request says which these are. The proof looks at the rows that were sent, at every id and every weight,
and its self-test has requests with such rows. Where it fails, this card copies every row from then on and the proof is tested once more in that form: a slower copy inside the card, and no request that
nobody has looked at. Where that fails too, the log says so every minute, not once.

``FLLIPER_FORMHP_ARRIVED`` = 1 (default) | 0, also in the switch file: the partner reads it again while it serves.

The log: ``FORMHP-ARRIVED LATE`` at once whenever a request was late (the numbers are right, the wait has waited), else one line a minute with the counters since the start:
  looked   requests whose every byte was looked at        blind   requests that could not be (the first one behind a prefill, an eager round, a round that ended early)
  late     requests with something missing, pieces in all, the longest wait for them        gave_up   requests that never became whole: their round ended with a PROTOCOL abort
  empty    requests that came without rows, because this card has nothing to compute in the layer (FORMHP-TIERSKIP); their ids and weights are looked at all the same"""
from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-ARRIVED"
ENV = "FLLIPER_FORMHP_ARRIVED"
#: formhp_xchg_kernels.cu FORMHP_ARRIVED_MARK / _STATS and its counters (``formhp_xchg_arrived_abi``)
PATTERN = 0x7FA57FA5
STATS = 8
LOOKED, BLIND, LATE, PIECES, MAX_NS, GAVE_UP, LAST, EMPTY = range(8)
#: FORMHP_NO_H: what the first 16 bytes of the rows hold where none were sent
NO_ROWS = 0x80010001
#: the counters' line at most this often (s)
EVERY_S = 60.0

_vp, _u32, _u64 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64


def enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(ENV, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def bind(lib: Any) -> Optional[str]:
    """argtypes of the library's calls; None = it has them and agrees on the constants, else why not."""
    try:
        conf, reset, ptr, abi = lib.formhp_xchg_arrived_config, lib.formhp_xchg_arrived_reset, lib.formhp_xchg_arrived_stats_ptr, lib.formhp_xchg_arrived_abi
    except AttributeError:
        return "the kernel library has no FORMHP-ARRIVED calls"
    conf.argtypes, reset.argtypes = [_u32, _vp], [_vp]
    ptr.argtypes, abi.argtypes = [ctypes.POINTER(_u64)], [ctypes.POINTER(_u64), ctypes.c_int]
    for f in (conf, reset, ptr, abi):
        f.restype = ctypes.c_int
    buf = (_u64 * 2)()
    if int(abi(buf, 2)) != 2 or int(buf[0]) != PATTERN or int(buf[1]) != STATS:
        return f"the library's constants {tuple(int(x) for x in buf)} are not Python's (pattern {PATTERN:#x}, {STATS} counters)"
    return None


def not_needed(near: bool, ordering: Optional[int]) -> Optional[str]:
    """Why this partner needs no proof, or None. ``near``: its window lies in its own card's memory; ``ordering``: what the card says of other cards' writes (None = it could not be asked: prove it)."""
    from flliper.srt.layers.moe.formhp_graph_ops import ORDER_OWNER

    if not near:
        return "its requests lie in the host's memory, no other card writes into this card's"
    if ordering is not None and int(ordering) >= ORDER_OWNER:
        return f"this card consumes other cards' writes in their order (GPU_DIRECT_RDMA_WRITES_ORDERING={int(ordering)})"
    return None


def _call(rc: int, what: str) -> None:
    if int(rc) != 0:
        raise RuntimeError(f"{what} returned {rc}")


def _words(ptr: int, device: Any) -> torch.Tensor:
    if torch.device(device).type == "cuda":
        from flliper.srt.layers.moe.formhp_prefill_compact import device_window

        return device_window(ptr, STATS * 8, torch.device(device)).view(torch.int64)
    return torch.frombuffer((ctypes.c_ubyte * (STATS * 8)).from_address(ptr), dtype=torch.int64)


# -- the self-test ------------------------------------------------------------------------------------------------------------------------------------------------------
#: how long after the wait's launch the late places of a request come: the next one when they were there before it looked; all below the test's own deadline (2 s)
AFTER_S = (0.0005, 0.004, 0.03, 0.25, 1.0)


def holes_of(nbytes: int, rows: int, hidden: int, topk: int, gen: torch.Generator, gone: Sequence[int] = ()) -> List[Tuple[int, int]]:
    """Places of a request that come late, as (offset, bytes): the first and the last 16 bytes behind the header, one id, one weight and some places in between; never the header. ``gone``: rows that are
    not sent. Of these comes no h, but the weight that says so, one of them late; and of a row that is sent, the first weight, its h complete."""
    ids = 16 + rows * hidden * 2
    out = {(16, 16), (ids - 16, 16), (ids + 4 * int(torch.randint(0, rows * topk, (1,), generator=gen)), 4), (nbytes - 4, 4)}
    for i in torch.randint(1, ids // 16, (min(5, rows * 2),), generator=gen).tolist():
        out.add((16 * int(i), 16))
    if gone:
        first = lambda r: ids + rows * topk * 4 + r * topk * 4  # noqa: E731
        row_of = lambda o: (o - 16) // (hidden * 2)  # noqa: E731
        unsure = {gone[0], *[r for r in range(rows) if r not in gone][-1:]} if topk > 1 else set()
        out = {(o, k) for o, k in out if o >= ids or (row_of(o) not in gone and row_of(o) not in unsure)} | {(first(r), 4) for r in unsure}
    return sorted(out)


def selftest(wait: Callable[..., None], put: Callable[..., None], config: Callable[[bool], None], reset: Callable[[], None], stats: Callable[[], Sequence[int]], ep: Any, *, max_rows: int, device: Any,
             sync: Callable[[], None] = lambda: None, during: Optional[Callable[[Callable[[], None], Callable[[], None], float], None]] = None, seed: int = 1226, by_rows: bool = False) -> Tuple[bool, str]:
    """This card's wait and put in two windows of its own, request behind request with changing row counts: the first is not looked at (nothing was laid), the others are; one whose places arrive behind the flag
    comes out whole and is counted; one that is whole is not. Then the proof is off and the same places come out as holes: the test can see what it looks for.
    ``by_rows``: a card that gets only its rows. Requests with rows that are not sent come out with zeros for them and wait for nothing of theirs, although their places show the mark.
    ``wait(ep, h, ids, w, rows, layer)``, ``put(ep, partial, rows, layer)``; ``during(launch, fill, after_s)`` = run ``fill`` so long after ``launch``'s kernel was set off. Places that were there before that
    kernel looked (a card or a machine with other work) are no result: once more, and later (:data:`AFTER_S`)."""
    from flliper.srt.formhp_peer_graph import HEADER_BYTES, ST_ROUND, PeerEndpointC
    from flliper.srt.layers.moe.formhp_graph_ops import _i32 as as_i32
    from flliper.srt.layers.moe.formhp_seat_rows import NOT_SENT

    gen = torch.Generator().manual_seed(int(seed))
    H, K = int(ep.hidden), int(ep.topk)
    own_lo = min(int(ep.req_flag_off), int(ep.req_slot_off)) // 256 * 256
    host_lo = min(int(ep.host_part_slot_off), int(ep.host_part_flag_off), int(ep.host_consumed_flag_off)) // 256 * 256
    own_n = max(int(ep.req_flag_off) + 64, int(ep.req_slot_off) + HEADER_BYTES + int(max_rows) * (H * 2 + K * 8) + 64) - own_lo
    host_n = max(int(ep.host_part_flag_off) + 64, int(ep.host_consumed_flag_off) + 64, int(ep.host_part_slot_off) + HEADER_BYTES + int(max_rows) * H * int(ep.part_bytes) + 64) - host_lo

    def aligned(k: int) -> Tuple[torch.Tensor, int]:
        t = torch.zeros(k + 256, dtype=torch.uint8, device=device)
        return t, (256 - int(t.data_ptr()) % 256) % 256

    own, oo = aligned(own_n)
    host, ho = aligned(host_n)
    state = torch.zeros(64, dtype=torch.int64, device=device)
    e = PeerEndpointC.from_buffer_copy(bytes(ep))
    e.own_win, e.host_win = int(own.data_ptr()) + oo - own_lo, int(host.data_ptr()) + ho - host_lo
    e.d_state, e.trace, e.abort_mirror, e.deadline_ns = int(state.data_ptr()), 0, 0, 2_000_000_000
    at, flag_at = oo + int(ep.req_slot_off) - own_lo, oo + int(ep.req_flag_off) - own_lo
    layers, mid, big = int(ep.layers_per_round), min(8, int(max_rows)), int(max_rows)
    window = 7 * layers + layers - 2 if layers > 2 else 7 * layers                                  # the row crosses the end of a round
    run = threading_during if during is None else during
    keep: List[Any] = []

    def request(rows: int) -> torch.Tensor:
        req = torch.zeros(HEADER_BYTES + rows * (H * 2 + K * 8), dtype=torch.uint8)
        req[:16].view(torch.int32).copy_(torch.tensor([as_i32(window & 0xFFFFFFFF), 0, 1, rows], dtype=torch.int32))
        io = HEADER_BYTES + rows * H * 2
        req[HEADER_BYTES: io].view(torch.bfloat16).copy_(torch.randn(rows * H, generator=gen).to(torch.bfloat16))
        req[io: io + rows * K * 4].view(torch.int32).copy_(torch.randint(0, 9, (rows * K,), generator=gen, dtype=torch.int32))
        req[io + rows * K * 4:].view(torch.float32).copy_(torch.rand(rows * K, generator=gen))
        return req

    def serve(rows: int, late: bool, empty: bool = False, after_s: Optional[float] = None, some: bool = False) -> Tuple[bool, bool, int]:
        """One request there and back: (every byte came out right, a hole came out, how many places were late). ``empty``: one without rows, which has to come out as zeros. ``after_s`` None: what is late
        comes once the kernel is through. ``some``: only some of its rows are sent."""
        nonlocal window
        layer = window % layers
        state[ST_ROUND] = window // layers
        req = request(rows)
        n, io = int(req.numel()), HEADER_BYTES + rows * H * 2
        gone = sorted({0, *(r for r in range(1, rows - 1) if r % 3 != 1)}) if some and rows > 1 else []           # the first row too: what lies there is no word that the request has no rows
        holes = [h for h in holes_of(n, rows, H, K, gen, gone) if not empty or h[0] >= io] if late else []
        there = torch.ones(n, dtype=torch.bool)
        for r in gone:
            there[HEADER_BYTES + r * H * 2: HEADER_BYTES + (r + 1) * H * 2] = False
            req[HEADER_BYTES + r * H * 2: HEADER_BYTES + (r + 1) * H * 2] = 0
            req[io + rows * K * 4 + r * K * 4:][:4].view(torch.int32).fill_(as_i32(NOT_SENT))
        if empty:
            req[HEADER_BYTES: io] = 0
            req[HEADER_BYTES: HEADER_BYTES + 16].view(torch.int32).fill_(as_i32(NO_ROWS))
            there[HEADER_BYTES + 16: io] = False
        for o, k in holes:
            there[o: o + k] = False
        idx, src = there.nonzero().view(-1).to(device), req.to(device)
        own[at: at + n].index_copy_(0, idx, src[idx])                                                # what is not written shows what lay there before
        use = (int(ep.counter_base) + window * int(ep.max_uses_per_window) + 1) & 0xFFFFFFFF
        own[flag_at: flag_at + 4] = torch.tensor([as_i32(use)], dtype=torch.int32).view(torch.uint8).to(device)
        sync()
        h = torch.zeros(rows, H, dtype=torch.bfloat16, device=device)
        ids, w = torch.zeros(rows, K, dtype=torch.int32, device=device), torch.zeros(rows, K, dtype=torch.float32, device=device)
        part = torch.zeros(rows, H, dtype=torch.bfloat16 if int(ep.src_bf16) else torch.float32, device=device)
        keep.extend((h, ids, w, part, idx, src))

        def fill() -> None:
            for o, k in holes:
                own[at + o: at + o + k] = src[o: o + k]

        if late and after_s is not None:
            run(lambda: wait(e, h, ids, w, rows, layer), fill, after_s)
        else:
            wait(e, h, ids, w, rows, layer)
        sync()
        if late and after_s is None:
            fill()
        got = torch.cat([h.cpu().view(torch.uint8).view(-1), ids.cpu().view(torch.uint8).view(-1), w.cpu().view(torch.uint8).view(-1)])
        if empty:
            req[HEADER_BYTES: HEADER_BYTES + 16] = 0
        right = torch.equal(got, req[HEADER_BYTES:])
        hole = bool((got[: got.numel() // 4 * 4].view(torch.int32) == as_i32(PATTERN)).any())
        put(e, part, rows, layer)
        sync()
        window += 1
        return right, hole, len(holes)

    def grown(was: Sequence[int]) -> List[int]:
        return [int(a) - int(b) for a, b in zip(stats(), was)]

    reset()
    config(True)
    n_late = n_places = widest = 0
    asked = [(rows, late, empty, False, False) for rows, late, empty in ((mid, False, False), (mid, False, False), (1, True, False), (big, False, False), (big, False, True), (big, True, False),
                                                                         (mid, True, False), (mid, True, True), (big, True, False), (1, False, True), (1, False, False))]
    if by_rows:                                                                                      # the last one: all of its rows are sent, right behind a request of which some were not
        asked += [(big, False, False, True, False), (mid, False, False, True, False), (big, True, False, True, False), (mid, True, False, True, False), (big, False, False, False, False),
                  (big, True, False, False, True)]
    for i, (rows, late, empty, some, behind) in enumerate(asked):
        for after_s in AFTER_S:
            if behind:
                serve(rows, False, some=True)
            was = list(stats())
            right, hole, places = serve(rows, late, empty, after_s, some)
            g = grown(was)
            blind, widest = rows > widest, max(widest, rows)                                         # nothing laid yet; more rows than were ever laid
            if int(state[1]) != 0:
                return False, f"request {i} ({rows} rows{', not all of them sent' if some else ''}): the round ended ({int(state[1]):#x})"
            if not right or hole:
                return False, f"request {i} ({rows} rows{', places late' if late else ''}): {'a hole' if hole else 'a wrong byte'} came out"
            if g[BLIND] != int(blind) or g[LOOKED] != int(not blind):
                return False, f"request {i} ({rows} rows): looked {g[LOOKED]}, blind {g[BLIND]}"
            if not late or g[PIECES] >= places:
                break
        if g[LATE] != int(late) or g[PIECES] != places or g[GAVE_UP] != 0 or g[EMPTY] != int(empty):
            return False, f"request {i} ({rows} rows): {places} places were late, counted {g[PIECES]} in {g[LATE]} request(s), gave up {g[GAVE_UP]}; without rows: {int(empty)}, counted {g[EMPTY]}"
        n_late, n_places = n_late + int(late), n_places + places
    longest = int(stats()[MAX_NS]) / 1000.0
    config(False)                                                                                    # the counter-check, over the marks the last put has laid
    sync()
    was, holes = list(stats()), 0
    for rows in (mid, big):
        own[at: at + HEADER_BYTES + rows * (H * 2 + K * 8)].view(torch.int32).fill_(as_i32(PATTERN))
        sync()
        right, hole, _places = serve(rows, True)
        holes += int(hole and not right)
    if holes != 2:
        return False, f"vacuous: without the proof {2 - holes} of 2 requests with places missing came out whole"
    if any(grown(was)):
        return False, f"the proof is off and still counts: {grown(was)}"
    reset()
    return True, (f"{n_late} requests with {n_places} places behind their flag came out whole, 3 without rows as zeros (longest wait {longest:.0f} us), without the proof they come out with holes, rows 1..{big}"
                  + (", and nobody waited for a row that was not sent" if by_rows and big > 1 else ""))


def threading_during(launch: Callable[[], None], fill: Callable[[], None], after_s: float) -> None:
    """For a ``launch`` that does not come back before its kernel is through (the simulation): ``fill`` from another thread, a moment later."""
    t = threading.Timer(max(0.02, after_s), fill)
    t.start()
    try:
        launch()
    finally:
        t.join()


# -- arming -------------------------------------------------------------------------------------------------------------------------------------------------------------
_PARTNER: Any = None                        # Arrived, or Unseen


def arm_partner(kernels: Any, ep: Any, *, seat: int, rank: int, near: bool, max_rows: int, device: Any, ordering: Optional[int] = None, rows_only: Any = None) -> bool:
    """formhp_peer_graph.attach_peer_graph, before the capture (the kernels read the word when they run). Nothing in here ends the card's device window. ``rows_only``: this card's side of
    FORMHP-SEATROWS (formhp_seat_rows.PartnerRows), None where it gets every row. Where the proof fails on a card that copies only the rows it was sent, the card copies every row from then on, and the
    proof is tested once more. Where it fails for good, requests come to this card's memory that nobody looks at: said now, and every minute (:class:`Unseen`)."""
    global _PARTNER
    _PARTNER = None
    needed = False
    try:
        why = not_needed(near, ordering)
        if why is not None:
            logger.info("%s OFF rank %d seat %d: %s", MARK, rank, seat, why)
            return False
        needed = True
        why = "the grid put lays no marks (FLLIPER_FORMHP_PEER_PUT_GRID=0 = the one-block put)" if getattr(kernels, "grid_ctl", None) is not None else bind(kernels.lib)
        if why is not None:
            _PARTNER = Unseen(rank, seat, why)
            logger.error("%s NOT ARMED rank %d seat %d: %s -- %s", MARK, rank, seat, why, Unseen.SAYS)
            return False
        p = Arrived(kernels, rank=rank, seat=seat, device=device)
        ok, text = p.test(ep, max_rows=int(max_rows), by_rows=rows_only is not None)
        if not ok and rows_only is not None and rows_only.copies_only_its_rows():
            logger.error("%s SELFTEST FAILED rank %d seat %d with only the rows it was sent: %s -- this card COPIES EVERY ROW from now on, and the proof is tested once more", MARK, rank, seat, text)
            rows_only.copy_every_row(kernels.stream_fn())
            ok, text = p.test(ep, max_rows=int(max_rows), by_rows=True)
        said = "unknown" if ordering is None else str(int(ordering))
        if not ok:
            _PARTNER = Unseen(rank, seat, text)
            logger.error("%s SELFTEST FAILED rank %d seat %d: %s -- %s", MARK, rank, seat, text, Unseen.SAYS)
        else:
            _PARTNER = p
            p.set(enabled())
            logger.info("%s %s rank %d seat %d (GPU_DIRECT_RDMA_WRITES_ORDERING=%s): self-test PASSED, %s -- %s", MARK, "ON" if p.on else f"off by {ENV}=0", rank, seat, said, text,
                        "every byte of a decode request is looked at behind its flag" if p.on else "this card goes by the flag alone until the switch file says 1")
        return ok
    except Exception as exc:  # noqa: BLE001
        why = f"not armed, {type(exc).__name__}: {exc}"
        if needed:
            _PARTNER = Unseen(rank, seat, why)
        logger.error("%s SELFTEST FAILED rank %d seat %d: %s -- %s", MARK, rank, seat, why, Unseen.SAYS)
        return False


def arm_for(graph: Any, peer: Any, *, rank: int, device: Any) -> bool:
    """:func:`arm_partner` with what a partner's graph runtime and its exchange know. Never raises."""
    try:
        from flliper.srt.layers.moe.formhp_peer_order import writes_ordering
        from flliper.srt.layers.moe.formhp_seat_rows import partner_rows

        near, ordering = bool(peer.exchange.window.is_cuda), writes_ordering(int(torch.device(device).index or 0))
        return arm_partner(graph.kernels, graph.ep, seat=int(graph.seat), rank=int(rank), near=near, max_rows=int(graph.max_rows), device=device, ordering=ordering, rows_only=partner_rows(int(graph.seat)))
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s OFF rank %s: %s: %s -- this card goes by the flag alone, as before", MARK, rank, type(exc).__name__, exc)
        return False


class Unseen:
    """A partner that needs the proof and has none: every request it computes with came by the flag alone. Nothing of a round waits for this, and it is not said once and forgotten, unless the switch
    says that nobody is to look."""

    SAYS = "requests come into this card's memory, and NOBODY LOOKS whether they are complete behind their flag"
    on = False

    def __init__(self, rank: int, seat: int, why: str):
        self.rank, self.seat, self.why, self.last, self.told_at, self.said = int(rank), int(seat), str(why), [0] * STATS, time.monotonic(), 1

    def tick(self, now: Optional[float] = None) -> Optional[str]:
        now = time.monotonic() if now is None else float(now)
        if now - self.told_at < EVERY_S or not enabled():
            return None
        self.told_at, self.said = now, self.said + 1
        line = f"{MARK} NOT ARMED rank {self.rank} seat {self.seat}: {self.SAYS} (said {self.said} times since the start; at the start: {self.why})"
        logger.error("%s", line)
        return line


class Arrived:
    """A partner's side while it serves: the switch, and the card's counters, copied in a stream of their own and looked at one sampled round later (nothing of a round waits for them)."""

    def __init__(self, kernels: Any, *, rank: int, seat: int, device: Any):
        self.kernels, self.lib, self.rank, self.seat, self.device = kernels, kernels.lib, int(rank), int(seat), torch.device(device)
        self.cuda = self.device.type == "cuda"
        ptr = _u64(0)
        _call(self.lib.formhp_xchg_arrived_stats_ptr(ctypes.byref(ptr)), "formhp_xchg_arrived_stats_ptr")
        self.words = _words(int(ptr.value), self.device)
        self.on, self.text = False, str(os.environ.get(ENV, ""))
        self.last, self.told, self.told_at = [0] * STATS, [0] * STATS, time.monotonic()
        self.stream: Any = None
        self.out: Any = None
        self.ready: Any = None

    # -- the word ------------------------------------------------------------------------------------------------------------------------------------------------------
    def set(self, on: bool, stream: Optional[int] = None) -> None:
        _call(self.lib.formhp_xchg_arrived_config(1 if on else 0, self.kernels.stream_fn() if stream is None else stream), "formhp_xchg_arrived_config")
        self.on = bool(on)

    # -- the self-test -----------------------------------------------------------------------------------------------------------------------------------------------------
    def test(self, ep: Any, *, max_rows: int, during: Optional[Callable[..., None]] = None, by_rows: bool = False) -> Tuple[bool, str]:
        k, lib = self.kernels, self.lib
        sync = (lambda: torch.cuda.synchronize(self.device)) if self.cuda else (lambda: None)

        def reset() -> None:
            _call(lib.formhp_xchg_arrived_reset(k.stream_fn()), "formhp_xchg_arrived_reset")
            sync()

        def config(on: bool) -> None:
            self.set(on)
            sync()

        def wait(e, h, ids, w, rows, layer):
            k._rc(lib.formhp_xchg_launch_peer_wait(e, h.data_ptr(), ids.data_ptr(), w.data_ptr(), int(rows), int(layer), k.stream_fn()), "selftest wait", layer)

        if self.cuda and during is None:                                                             # the kernel is on its way when the launch comes back: the missing places follow on another stream
            side = torch.cuda.Stream(device=self.device)

            def during(launch, fill, after_s):
                launch()
                time.sleep(after_s)
                with torch.cuda.stream(side):
                    fill()
        try:
            return selftest(wait, k.put_one_ep, config, reset, lambda: self.words.tolist(), ep, max_rows=max_rows, device=self.device, sync=sync, during=during, by_rows=by_rows)
        finally:
            config(False)
            reset()

    # -- while the card serves -------------------------------------------------------------------------------------------------------------------------------------------
    def _side(self) -> int:
        if self.cuda and self.stream is None:
            self.stream = torch.cuda.Stream(device=self.device)
        return int(getattr(self.stream, "cuda_stream", 0) or 0)

    def _fetch(self) -> Optional[List[int]]:
        """The counters as they were at the last call, and the next copy on its way; None = that copy is not through yet."""
        if not self.cuda:
            return [int(x) for x in self.words.tolist()]
        self._side()
        got = None
        if self.ready is not None:
            if not self.ready.query():
                return None
            got = [int(x) for x in self.out.tolist()]
        if self.out is None:
            from flliper.srt.formhp_capture_gate import gated_pin

            self.out, self.ready = gated_pin(torch.zeros, STATS, dtype=torch.int64, what="arrived.counters"), torch.cuda.Event()
        with torch.cuda.stream(self.stream):
            self.out.copy_(self.words, non_blocking=True)
            self.ready.record(self.stream)
        return got

    def tick(self, now: Optional[float] = None) -> Optional[str]:
        """Every sampled round. Returns the line it wrote, if any."""
        text = str(os.environ.get(ENV, ""))
        if text != self.text:
            self.text = text
            self.set(enabled(), self._side())
            logger.info("%s rank %d seat %d now %s (%s=%s)", MARK, self.rank, self.seat, "looks at every byte of a decode request behind its flag" if self.on else "goes by the flag alone", ENV, text or "1")
        got = self._fetch()
        if got is None:
            return None
        was, self.last = self.last, got
        now = time.monotonic() if now is None else float(now)
        if got[LATE] > was[LATE] or got[GAVE_UP] > was[GAVE_UP]:
            line = (f"{MARK} LATE rank {self.rank} seat {self.seat}: {got[LATE] - was[LATE]} request(s) with {got[PIECES] - was[PIECES]} place(s) missing behind their flag, the last one number "
                    f"{got[LAST] & 0xFFFFFFFF}; " + (f"{got[GAVE_UP] - was[GAVE_UP]} never became whole and ended their round" if got[GAVE_UP] > was[GAVE_UP] else "waited for, the numbers are right")
                    + f" | since the start: {self.says()}")
            logger.warning("%s", line)
        elif now - self.told_at >= EVERY_S and got != self.told:
            line = f"{MARK} rank {self.rank} seat {self.seat}: {self.says()}"
            logger.info("%s", line)
        else:
            return None
        self.told, self.told_at = got, now
        return line

    def says(self) -> str:
        s = self.last
        return f"looked={s[LOOKED]} blind={s[BLIND]} late={s[LATE]} pieces={s[PIECES]} longest_us={s[MAX_NS] / 1000.0:.1f} gave_up={s[GAVE_UP]} empty={s[EMPTY]}"


def partner_tick() -> None:
    """On the partner's own path, once a sampled round. Never raises into it."""
    p = _PARTNER
    if p is not None:
        try:
            p.tick()
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s rank %d seat %d: the counters could not be read (%s: %s); this card goes on as it was", MARK, p.rank, p.seat, type(exc).__name__, exc)


def state() -> Dict[str, Any]:
    """For tests and tools: what this process's partner holds now."""
    p = _PARTNER
    return {} if p is None else {"on": p.on, "seat": p.seat, "words": list(p.last), **({"why": p.why} if isinstance(p, Unseen) else {})}
