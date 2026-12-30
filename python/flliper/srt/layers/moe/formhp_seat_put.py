# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-SEATPUT): a prompt's rows for a compact seat (formhp_prefill_compact: a card that takes only the rows with a place on one of its experts) with ONE kernel a sub-chunk.

Why (23.12.2026, run 9a82c284cd): V100a stood aside of every wide pass although it computes its share in 300 - 400 ms, because sending to such a seat and collecting from it took the 5090's host
thread ~420 ms a pass: per sub-chunk the rows were looked up, sorted, counted, masked and copied by some twenty small kernels, each its own call out of Python.

Now: one kernel a RANGE of rows (the half of a pass that goes out together) finds every sub-chunk's rows (:func:`open_range`), one a sub-chunk packs them into the seat's request slot
(:func:`put`). The bytes that travel, the header and the row order are those of formhp_prefill_compact, so nothing changes for the seat, and either way serves any sub-chunk.

``FLLIPER_FORMHP_SEATPUT`` = 1 (default) | 0, also in a running server (the switch file). The boot runs both kernels against the reference and times them beside the old way (:func:`boot`).

HOW MANY BLOCKS WRITE (FORMHP-SEATPUT-BLOCKS). A block that writes across the bus stands most of its time and keeps its place on the card. With one block for eight rows every SM of a 5090 held
one: 380 sendings of 0.38 ms a wide pass, and beside each ms of them the card's own experts lost 0.66 +- 0.12 ms, the sums of the answers took 0.32 to 0.46 ms instead of 0.075 (24 marked
passes). The boot writes a sub-chunk into the processor's memory with 256, 64, 32, 16 and 8 blocks beside work of the card's own and takes the number that costs that work least (:func:`beside`).
``FLLIPER_FORMHP_SEATPUT_BLOCKS`` = auto (default: the boot's choice) | 0 = one for eight rows, as before | a number; also in the switch file."""
from __future__ import annotations

import logging
import os
import time
from typing import Any, List, NamedTuple, Optional, Sequence, Tuple

import torch

from flliper.jit_kernel import seat_rows_put as K

logger = logging.getLogger(__name__)
MARK, ENV = "FORMHP-SEATPUT", "FLLIPER_FORMHP_SEATPUT"
BLOCKS_ENV = "FLLIPER_FORMHP_SEATPUT_BLOCKS"
#: numbers of blocks the boot looks at (0 = one for eight rows)
BLOCKS = (0, 64, 32, 16, 8)
#: a sending may take this much longer than with a block for eight rows
SLOWER = 1.15
#: the counts a host reads (a seat's answer is checked against them at the collect): pinned once, handed out in turn -- 4096 sub-chunks are a dozen wide passes of one seat
RING = 4096


class SeatPutState:
    ok: Optional[bool] = None      # None = the boot has not looked: every sub-chunk finds its rows itself, as before
    why: str = ""
    ranges: int = 0
    puts: int = 0
    ring: Optional[torch.Tensor] = None
    at: int = 0
    blocks: int = 0                # the boot's choice (0 = one for eight rows)


class Range(NamedTuple):
    """Sub-chunks that were looked at together: rows (the numbers of each sub-chunk's rows, those that go first), how many go of each (on the card / pinned), and where a put reads back to."""
    ridx: torch.Tensor
    n: torch.Tensor
    n_host: torch.Tensor
    sink: torch.Tensor
    sub: int
    ready: Any

    def chunk(self, i: int, rows: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        o = i * self.sub
        return self.ridx[o: o + rows], self.n[i: i + 1], self.n_host[i: i + 1]


def reset_for_tests() -> None:
    SeatPutState.ok, SeatPutState.why, SeatPutState.ranges, SeatPutState.puts, SeatPutState.ring, SeatPutState.at, SeatPutState.blocks = None, "", 0, 0, None, 0, 0


def blocks_now() -> int:
    """How many blocks write the next sending: the switch's number, or the boot's."""
    v = os.environ.get(BLOCKS_ENV, "auto").strip().lower()
    try:
        return SeatPutState.blocks if v in ("", "auto") else max(0, int(v))
    except ValueError:
        return SeatPutState.blocks


def way() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP_SEATPUT.get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        return os.environ.get(ENV, "1").strip().lower() not in ("0", "off", "false", "no")


def on() -> bool:
    return SeatPutState.ok is True and way()


def serves(ids: torch.Tensor) -> bool:
    """Do the kernels look at these rows (on the card, the boot's yes, the switch)."""
    return bool(ids.is_cuda) and on()


def refuse(what: str, exc: BaseException) -> None:
    """A launch failed: nothing ran. Named, and the old way serves from here on."""
    SeatPutState.ok, SeatPutState.why = False, f"{what}: {type(exc).__name__}: {exc}"
    logger.error("%s OFF: %s -> every sub-chunk finds and packs its rows as before", MARK, SeatPutState.why[:300])


def _counts(chunks: int) -> torch.Tensor:
    st = SeatPutState
    if st.ring is None:
        ring = torch.zeros(RING, dtype=torch.int32)
        st.ring = ring.pin_memory() if torch.cuda.is_available() else ring
    if chunks > RING:
        raise ValueError(f"{chunks} sub-chunks, the ring of counts holds {RING}")
    if st.at + chunks > RING:
        st.at = 0
    st.at += chunks
    return st.ring[st.at - chunks: st.at]


def open_range(ids: torch.Tensor, tier: torch.Tensor, code: int, sub: int) -> Range:
    """Which rows of ``ids`` [R, K] (int32, the seat's own: what another card takes over is masked) go to the seat of tier ``code``, sub-chunk by sub-chunk. On the current stream."""
    rows = int(ids.shape[0])
    chunks = -(-rows // int(sub))
    held = torch.empty(rows + (chunks + 2) // 2, dtype=torch.int64, device=ids.device)      # one block: the numbers, the counts, the sink
    tail = held[rows:].view(torch.int32)
    r = Range(held[:rows], tail[:chunks], _counts(chunks), tail[chunks: chunks + 1], int(sub), None)
    K.scan(ids, tier, code, sub, r.ridx, r.n, r.n_host)
    SeatPutState.ranges += 1
    if ids.is_cuda:
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(ids.device))
        r = r._replace(ready=ev)
    return r


def put(slot: torch.Tensor, words3: Sequence[int], h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, ridx: torch.Tensor, n: torch.Tensor, sink: torch.Tensor, blocks: Optional[int] = None) -> None:
    """Header (seq, chunk, chunks; the rows' word from ``n``) and the rows that go into ``slot`` (uint8, as this card addresses it). On the current stream."""
    K.put(int(slot.data_ptr()), int(slot.numel()), h, ids, w, ridx, n, sink, *(int(x) % (1 << 32) for x in words3), blocks=blocks_now() if blocks is None else int(blocks))
    SeatPutState.puts += 1


# --------------------------------------------------------------------------------------------------------------------------------------------- the boot
def rows_like_a_prompt(rows: int, topk: int, experts: int, hidden: int, sub: int, code: int, device: Any, seed: int = 5) -> Tuple[torch.Tensor, ...]:
    """(h, ids, w, tier): the first sub-chunk sends nothing, the second every row, the others the share of a cold card (a tier of 85 experts out of 512 that ~3 % of the places name)."""
    g = torch.Generator().manual_seed(seed)
    tier = torch.zeros(experts, dtype=torch.uint8)
    mine = torch.randperm(experts, generator=g)[: max(1, experts // 6)]
    tier[mine] = code
    others = torch.nonzero(tier != code).flatten()
    ids = others[torch.randint(0, len(others), (rows, topk), generator=g)].to(torch.int32)
    hit = torch.rand(rows, topk, generator=g) < 0.03
    hit[:sub] = False
    hit[sub: 2 * sub, 0] = True
    ids = torch.where(hit, mine[torch.randint(0, len(mine), (rows, topk), generator=g)].to(torch.int32), ids)
    ids[torch.rand(rows, topk, generator=g) < 0.02] = -1                                                              # a masked place
    ids[sub: 2 * sub, 0] = mine[torch.randint(0, len(mine), (len(ids[sub: 2 * sub]),), generator=g)].to(torch.int32)
    h = torch.randn(rows, hidden, generator=g).to(torch.bfloat16)
    return h.to(device), ids.contiguous().to(device), torch.rand(rows, topk, generator=g).to(device), tier.to(device)


def selftest(hidden: int, topk: int, experts: int, device: Any, sub: int = 256, code: int = 4) -> Tuple[bool, str]:
    """Both kernels against formhp_prefill_compact's own form, byte by byte: they move numbers, they do not compute any."""
    from flliper.srt.layers.moe import formhp_prefill_compact as P

    rows = 5 * sub + sub // 3 + 1
    h, ids, w, tier = rows_like_a_prompt(rows, topk, experts, hidden, sub, code, device)
    r = open_range(ids, tier, code, sub)
    said = []
    for i in range(-(-rows // sub)):
        o, c = i * sub, min(sub, rows - i * sub)
        ridx, n, n_host = r.chunk(i, c)
        slots = []
        for b in BLOCKS:
            slot = torch.full((16 + c * (2 * hidden + 8 * topk) + 64,), 0xA5, dtype=torch.uint8, device=device)
            put(slot, (77 + i, i, 6), h[o: o + c], ids[o: o + c], w[o: o + c], ridx, n, r.sink, blocks=b)
            slots.append(slot)
        want_ridx, want_n = P.compact_plan(P.rows_hit(tier, ids[o: o + c], code))
        if h.is_cuda:
            torch.cuda.current_stream(h.device).synchronize()
        k = int(want_n)
        if int(n) != k or int(n_host) != k:
            return False, f"sub-chunk {i} of {c} rows: {int(n)} rows go ({int(n_host)} for the host), the reference says {k}"
        if not torch.equal(ridx, want_ridx):
            return False, f"sub-chunk {i} of {c} rows: other rows or another order than the reference's {k}"
        want = P.pack_reference((77 + i, i, 6, P.encode_rows(c, k)), h[o: o + c], ids[o: o + c], w[o: o + c], ridx, k)
        for b, slot in zip(BLOCKS, slots):
            if not torch.equal(slot[: want.numel()], want) or not bool((slot[want.numel():] == 0xA5).all()):
                return False, f"sub-chunk {i} of {c} rows, {k} go, {b or 'a strip each'} blocks: the slot's bytes differ from the reference's"
        said.append(f"{k}/{c}")
    return True, f"rows that go / rows of each sub-chunk: {', '.join(said)}; numbers, counts and slots equal the reference's byte by byte"


def timing(hidden: int, topk: int, experts: int, device: Any, rows: int = 2048, code: int = 4, repeats: int = 15) -> Tuple[bool, str]:
    """What a sub-chunk takes the host thread, this way and the old one: it is why the kernels are there. (faster, text)"""
    from flliper.srt.layers.moe import formhp_prefill_compact as P

    h, ids, w, tier = rows_like_a_prompt(rows, topk, experts, hidden, max(1, rows // 64), code, device)
    slot = torch.empty(16 + rows * (2 * hidden + 8 * topk), dtype=torch.uint8, device=device)
    st = torch.cuda.current_stream(h.device)
    pin = torch.zeros(1, dtype=torch.int32).pin_memory()

    def old():
        ridx, n = P.compact_plan(P.rows_hit(tier, ids, code))
        pin.copy_(n, non_blocking=True)
        P.launch_compact_put(slot, (1, 0, 1), h, ids, w, ridx, n)

    def new():
        r = open_range(ids, tier, code, rows)
        put(slot, (1, 0, 1), h, ids, w, *r.chunk(0, rows)[:2], r.sink)

    def one(f) -> Tuple[float, float]:
        host: List[float] = []
        card: List[float] = []
        for i in range(repeats + 3):                                   # the first three load the kernels
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(st)
            t0 = time.perf_counter()
            f()
            t1 = time.perf_counter()
            b.record(st)
            st.synchronize()
            if i >= 3:
                host.append((t1 - t0) * 1e6)
                card.append(a.elapsed_time(b) * 1e3)
        return sorted(host)[len(host) // 2], sorted(card)[len(card) // 2]

    (ho, co), (hn, cn) = one(old), one(new)
    return hn < ho, f"host time a sub-chunk: rows={rows} today {ho:.0f} us new {hn:.0f} us, on the card {co:.0f} against {cn:.0f} us into its own memory -> {'NEW' if hn < ho else 'today'}"


def choose(alone: float, seen: Sequence[Tuple[int, float, float]]) -> int:
    """``seen`` = (blocks, ms of a sending, ms of the card's work beside the sendings), the first one = a block for eight rows; ``alone`` = ms of that work by itself. -> the number that costs the work
    least, among those whose sending takes no longer than SLOWER times the first one's; the first one where nobody costs a tenth less than it."""
    _b0, send0, with0 = seen[0]
    fit = [(w, b) for b, s, w in seen if s <= SLOWER * send0]
    w, b = min(fit)
    return b if (w - alone) < 0.9 * (with0 - alone) else seen[0][0]


def beside(hidden: int, topk: int, device: Any, rows: int = 2048, sends: int = 3, repeats: int = 7) -> Tuple[int, str]:
    """What a sending costs the card's own work, for every number of blocks: products and sums as a pass has them on this stream, the sendings of a sub-chunk (six rows in ten, V100a's share) into the
    processor's memory on another. (blocks, text)"""
    g = torch.Generator().manual_seed(7)
    h = torch.randn(rows, hidden, generator=g).to(torch.bfloat16).to(device)
    ids, w = torch.zeros(rows, topk, dtype=torch.int32, device=device), torch.rand(rows, topk, generator=g).to(device)
    ridx, n = torch.arange(rows, device=device), torch.tensor([rows * 6 // 10], dtype=torch.int32, device=device)
    sink = torch.zeros(1, dtype=torch.int32, device=device)
    slot = torch.empty(16 + rows * (2 * hidden + 8 * topk), dtype=torch.uint8).pin_memory()
    weight, y = torch.randn(hidden, 4096, generator=g).to(torch.bfloat16).to(device), torch.empty(rows, 4096, dtype=torch.bfloat16, device=device)
    total = torch.zeros(rows, hidden, device=device)
    cur, other = torch.cuda.current_stream(h.device), torch.cuda.Stream(device=h.device)

    def once(blocks: Optional[int]) -> Tuple[float, float]:
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        cur.synchronize()
        if blocks is not None:
            with torch.cuda.stream(other):
                ev[2].record(other)
                for k in range(sends):
                    put(slot, (1, k, sends), h, ids, w, ridx, n, sink, blocks=blocks)
                ev[3].record(other)
        ev[0].record(cur)
        for _ in range(4):
            torch.mm(h, weight, out=y)
            for _ in range(4):
                total.add_(h)
        ev[1].record(cur)
        cur.synchronize()
        other.synchronize()
        return ev[0].elapsed_time(ev[1]), (ev[2].elapsed_time(ev[3]) / sends if blocks is not None else 0.0)

    once(None), once(0)                                                # the first ones load the kernels
    got = {b: [once(b) for _ in range(repeats)] for b in (None, *BLOCKS)}
    mid = lambda v: sorted(v)[len(v) // 2]                             # noqa: E731
    alone = mid([a for a, _s in got[None]])
    seen = [(b, mid([s for _a, s in got[b]]), mid([a for a, _s in got[b]])) for b in BLOCKS]
    b = choose(alone, seen)
    strips = -(-rows // 8)
    text = " | ".join(f"{x or strips} blocks: {s:.2f} ms a sending, the card's own work +{max(0.0, a - alone) / sends:.2f} ms a sending" for x, s, a in seen)
    return b, f"blocks that write a sending of {rows} rows across the bus, beside {alone:.2f} ms of the card's own work: {text} -> {b or strips}"


def boot(hidden: int, topk: int, experts: int, device: torch.device, sub: int) -> bool:
    """Before the first prompt: compile, compare, time. Never raises: a no is named and every sub-chunk goes the old way."""
    st = SeatPutState
    if st.ok is not None:
        return bool(st.ok)
    if device.type != "cuda":
        return False
    if not way():                      # a kernel that faults on the card ends the process: 0 at the boot keeps even the look at it off the card
        st.ok, st.why = False, f"{ENV}=0 at the boot (not judged: the switch file cannot turn it on)"
        logger.warning("%s OFF: %s", MARK, st.why)
        return False
    try:
        if sub > K.MAX_SUB or hidden % 8:
            st.ok, st.why = False, f"sub-chunks of {sub} rows of {hidden} values (at most {K.MAX_SUB}, a multiple of 8)"
            logger.warning("%s OFF: %s", MARK, st.why)
            return False
        ok, why = selftest(hidden, topk, experts, device)
        (logger.info if ok else logger.error)("%s self-test %s (%s)", MARK, "PASSED" if ok else "FAILED -> every sub-chunk finds and packs its rows as before", why)
        st.ok, st.why = ok, "" if ok else why
        if ok:
            faster, said = timing(hidden, topk, experts, device, rows=int(sub))
            logger.info("%s %s", MARK, said)
            if not faster:
                st.ok, st.why = False, said
            else:
                try:
                    st.blocks, said = beside(hidden, topk, device, rows=int(sub))
                    logger.info("%s %s (%s)", MARK, said, BLOCKS_ENV)
                except Exception as exc:  # noqa: BLE001 -- a block for eight rows, as before
                    logger.warning("%s blocks: not timed (%s: %s): one for eight rows", MARK, type(exc).__name__, exc)
    except Exception as exc:  # noqa: BLE001 -- the old way serves
        refuse("the boot's look", exc)
    return bool(st.ok)
