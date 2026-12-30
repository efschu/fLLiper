# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-SEATROWS): in a decode round a partner card gets, and answers, only the ROWS with a lookup in its tier.

THE METAL (Qwen, 23.12.2026, a V100 on PCIe Gen3 x2): ``FORMHP-CARDLOAD card=peer4 ... xfer_layer_us=325.6 rows=48`` against 60.4 of the x16 V100 beside it. All rows went to
that card in every layer and all partials came back, 5 KiB a row and direction; the 5090 waited 309 us a layer for it, ~130 us for every other card, and it was the last one in 84 % of the
layers: ~6 ms of a 40-ms round. Only 21-58 % of the rows had a lookup there; the partial of every other row is exactly zero.

The kernels are formhp_csrc/formhp_xchg_kernels.cu (its FORMHP-SEATROWS block says how put, wait, partner put and tail do it). In one sentence: the 5090's put does not store such a row for
such a seat and marks it in the request (its first weight is a NaN no router writes), the partner's put leaves the marked rows out, the 5090's tail does not read them. The mark is per
request and per row, so nothing has to be agreed: a partner or a round that knows nothing of it does what it always did. The template is this package's CPU door, whose h is stored only for the
rows the CPU reads (FORMHP-PUTGRID door_keep) and whose answer is read only where it can be non-zero (FORMHP-DOOR-ROWS); the prefill does the same by packing the rows (FORMHP-PFCOMPACT).

The way THERE is two copies: the 5090's put into the partner's window, and the partner's own copy out of it, over its link where that window lies in the host's memory (the V100s without
FORMHP-V100-WINDOWS). Before that the second one took every row, marked or not (PEERGRAPH copy_us=222 a layer at 64 rows with the rule and without, the V100 on x2; put_us 211 -> 18):
the partner's wait fetches only the rows that were sent now. ``FLLIPER_FORMHP_SEAT_ROWS_FETCH`` = 1 (default) | 0 = it copies every row, as before; also in the switch file, read by the partner while it runs.

THE 3080s, TOO (29.12.). They got every row: 1.7 us of the 5090 a row and layer from four rows on, by its own trace of rounds of several conversations (``formhp_putgridn_kernel``: 12.8 us with one to three rows, 21 with 8,
28 with 12), and half of the rows had nothing for them. What had kept them out were rows with an expert in host RAM that a card computes by itself. The put goes by the tier table, and that says "host RAM" there and not who.
Two features give a card such experts, and either has the card get every row again, for as long as the server runs:
* FORMHP-ZC, a fixed table: ahead of the table that gives a Marlin card one (:func:`owns_ram_experts`; a V100 keeps the rule, the put's word FORMHP-RAM-SEATS makes such a lookup one of its own);
* FORMHP-RAM-SHARE, dealt anew in every layer: in a start that began with it on, for every seat it may order from (:func:`may_be_ordered`); one that began with 0 never deals. An order goes to a card with an expert of its
  own anywhere in the layer, not in that row. Forgotten until 30.12.: the first rounds with orders lacked every such row, FORMHP-ROUND-TALLY said so, and their answers ended.

WHO NOTICES A ROW THAT IS MISSING. The put decides by the 5090's tier table, a partner computes by its own. Should a row be left out that holds an expert of the partner, the row says so (its mark), and FORMHP-ROUND-TALLY counts
the expert as computed by nobody: an ERROR with round, layer, row and lookup, and the answers of its rows end.

``FLLIPER_FORMHP_SEAT_ROWS`` = auto (default: every partner) | 0 = every row travels | a comma list of seats. The host reads it
again while it runs (the switch file names it: both ways in ONE boot, whatever the boot began with: 0 at the boot tests and arms both sides like auto, only no seat gets its rows alone yet);
a partner arms once at the boot, its marks come from the host. ``off`` at the boot = nothing is tested or armed, and this boot cannot turn it on."""
from __future__ import annotations

import ctypes
import logging
import os
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-SEATROWS"
ENV = "FLLIPER_FORMHP_SEAT_ROWS"
FETCH_ENV = "FLLIPER_FORMHP_SEAT_ROWS_FETCH"
#: formhp_xchg_kernels.cu FORMHP_PEERROWS_PUT / _FETCH: what a partner's put and its wait make of the marks
PUT, FETCH = 1, 2
#: formhp_xchg_kernels.cu FORMHP_SEATROWS_NOT_SENT / _STATS (``formhp_xchg_seatrows_abi`` = rows at most, the mark, the counters, the seats)
NOT_SENT = 0x7FC5EA75
STATS = 4
#: the effect line at most this often (s)
EVERY_S = 60.0

_vp, _i32, _u32, _u64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint64


class SeatRowsError(ValueError):
    """The switch names something this boot cannot do."""


# -- which seats ---------------------------------------------------------------------------------------------------------------------------------------------------
def never(env: Optional[Mapping[str, str]] = None) -> bool:
    """``off``: not even armed."""
    return str((os.environ if env is None else env).get(ENV, "") or "").strip().lower() == "off"


def asked(env: Optional[Mapping[str, str]] = None) -> Optional[Tuple[int, ...]]:
    """None = auto, () = off, else the listed seats."""
    v = str((os.environ if env is None else env).get(ENV, "auto") or "auto").strip().lower()
    if v in ("0", "off", "false", "no", "none"):
        return ()
    if v in ("auto", "on", "1", "true", "yes"):
        return None
    try:
        return tuple(sorted({int(x) for x in v.split(",") if x.strip()}))
    except ValueError:
        raise SeatRowsError(f"{ENV}={v!r} is neither auto / 0 nor a comma list of seats") from None


def seats(cards: Sequence[Any], env: Optional[Mapping[str, str]] = None) -> Tuple[int, ...]:
    """The seats of this boot that get only their rows; the same answer on the host and on every partner (the card description is one). What the host leaves out of them while it runs: :func:`owns_ram_experts`."""
    want = asked(env)
    if want is None:
        return tuple(range(len(cards)))
    bad = [s for s in want if not 0 <= s < len(cards)]
    if bad:
        raise SeatRowsError(f"{ENV} names seats {bad}, there are {len(cards)} partner seats")
    return want


def _marlin(cards: Sequence[Any]) -> Tuple[int, ...]:
    from flliper.srt.formhp_topology import KERNEL_MARLIN

    return tuple(s for s, c in enumerate(cards) if str(getattr(c, "kernel", KERNEL_MARLIN)) == KERNEL_MARLIN)


def armed_seats(cards: Sequence[Any], env: Optional[Mapping[str, str]] = None) -> Tuple[int, ...]:
    """The seats both sides test and arm at the boot: those of the switch, and those of ``auto`` when it says 0 -- the switch file can turn the rule on later."""
    if never(env):
        return ()
    return seats(cards, env) or seats(cards, {})


def fetches(env: Optional[Mapping[str, str]] = None) -> bool:
    """A partner under the rule fetches only the rows that were sent."""
    return str((os.environ if env is None else env).get(FETCH_ENV, "1") or "1").strip().lower() not in ("0", "off", "false", "no")


def mask_of(seats_: Sequence[int]) -> int:
    return sum(1 << int(s) for s in seats_)


# -- the library ---------------------------------------------------------------------------------------------------------------------------------------------------
def bind(lib: Any) -> Optional[str]:
    """argtypes of the configuration calls; None = the library has them and agrees on the constants, else why not (an older build: every row travels)."""
    try:
        conf, arm, peer, every = lib.formhp_xchg_seatrows_config, lib.formhp_xchg_seatrows_arm, lib.formhp_xchg_peerrows_config, lib.formhp_xchg_peerrows_every
        reset, ptr, abi = lib.formhp_xchg_seatrows_reset, lib.formhp_xchg_seatrows_stats_ptr, lib.formhp_xchg_seatrows_abi
    except AttributeError:
        return "the kernel library has no FORMHP-SEATROWS calls"
    conf.argtypes = arm.argtypes = peer.argtypes = every.argtypes = [_u32, _vp]
    reset.argtypes = [_vp]
    ptr.argtypes, abi.argtypes = [ctypes.POINTER(_u64)], [ctypes.POINTER(_u64), ctypes.c_int]
    for f in (conf, arm, peer, every, reset, ptr, abi):
        f.restype = ctypes.c_int
    buf = (_u64 * 4)()
    if int(abi(buf, 4)) != 4 or int(buf[1]) != NOT_SENT or int(buf[2]) != STATS:
        return f"the library's constants {tuple(int(x) for x in buf)} are not Python's (mark {NOT_SENT:#x}, {STATS} counters)"
    return None


def clear(lib: Any, stream: int = 0) -> None:
    """Every row travels again: a window of this process is about to test its put and its tail as they are without the rule (the word is the library's, a second window finds the first one's).
    Quiet: a library without the calls, or a driver that refuses them, is named by :func:`arm_host`."""
    try:
        if bind(lib) is None:
            lib.formhp_xchg_seatrows_config(0, stream)
    except Exception as exc:  # noqa: BLE001
        logger.debug("%s: not cleared, %s: %s", MARK, type(exc).__name__, exc)


def _call(rc: int, what: str) -> None:
    if int(rc) != 0:
        raise RuntimeError(f"{what} returned {rc}")


# -- the host's boot self-test ---------------------------------------------------------------------------------------------------------------------------------------
def host_selftest(put: Callable[..., None], tail: Callable[..., None], config: Callable[[Sequence[int]], None], reset: Callable[[], None], *, xep: Any, dep: Any, experts: int, max_rows: int,
                  seats_: Sequence[int], device: Any, sync: Callable[[], None] = lambda: None, seed: int = 1223, rows_set: Optional[Sequence[int]] = None) -> Tuple[bool, str]:
    """The grid put and the tail on private copies of the real endpoints, once with every row and once with ``seats_`` getting only theirs.

      put    a seat outside ``seats_``, the door and the control words: every byte as before. A seat in it: a row with a lookup in its tier as before; another row's h NOT stored (the scratch
             keeps its fill), its ids as before, its first weight the mark, its other weights as before.
      tail   the row run's partial slots hold NaN where a row did not travel, the whole run's hold the zeros a partner computes there: the same sum and output, in tolerance.

    ``put`` / ``tail`` take the arguments of formhp_graph_ops' self-tests. Returns (ok, why); a run in which no row was left out, or none travelled, proves nothing and fails."""
    from flliper.srt.formhp_placement import peer_tier
    from flliper.srt.layers.moe import formhp_graph_ops as ops

    xep = ops.window_offsets(xep)       # qwen-uebertrag-1223 (q16): a seat's answers may land in another region than host_win; here only the window's own offsets count
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    hidden, topk, n, pb = int(xep.hidden), int(xep.topk), ops.n_peers_of(xep), int(xep.part_bytes)
    last, hi = int(xep.layers_per_round) - 1, peer_tier(n - 1) + 1
    rows_all = sorted({r for r in (rows_set or (1, 8, int(max_rows))) if 0 < int(r) <= int(max_rows)})
    mine = {s: peer_tier(s) for s in seats_}
    cases = left = sent = 0

    def alloc(k: int) -> torch.Tensor:
        return torch.full((int(k),), 0, dtype=torch.uint8, device=device)

    for rows in rows_all:
        for layer in sorted({0, last}):
            tier_c = torch.randint(0, hi, (experts,), generator=gen, dtype=torch.uint8)
            rare = torch.rand(experts, generator=gen) < 0.8                                       # a slow seat's experts are the seldom ones: rows with and without a lookup there
            for t in mine.values():
                tier_c[(tier_c == t) & rare] = 0
            ids_c = torch.randint(0, experts, (rows, topk), generator=gen, dtype=torch.int32)
            for i, t in enumerate(mine.values()):                                                 # few experts: chance alone may leave a seat without any (12 of them: it did)
                if rows > 1:
                    tier_c[i % experts], ids_c[i % rows, 0] = t, i % experts
            hit = {s: (tier_c[ids_c.long()] == peer_tier(s)).any(dim=1) for s in range(n)}
            h = torch.randn(rows, hidden, generator=gen).to(torch.bfloat16).to(device)
            ids, w, tier = ids_c.to(device), torch.rand(rows, topk, generator=gen).to(device), tier_c.to(device)
            door_ids = torch.randint(-1, experts, (rows, topk), generator=gen, dtype=torch.int32).to(device)
            door_w = torch.rand(rows, topk, generator=gen).to(device)
            a, b = (ops._PutDoorScratch(xep, dep, alloc, rows, round_no=3) for _ in range(2))
            reset()
            config(())
            put(a.xep, a.dep, h, ids, w, rows, layer, tier, experts, a.seat_ctl, door_ids, door_w, a.door_ctl)
            sync()

            # the sum: the pristine contents once, the partials' rows without a lookup zero (whole run) / NaN (row run, the seats in question only)
            want = tuple(int(bool(hit[s].any())) for s in range(n))
            ta = ops._TailScratch(xep, dep, device, rows=rows, layer=layer, want=want, cpu=False, gen=gen)
            tb = ops._TailScratch(xep, dep, device, rows=rows, layer=layer, want=want, cpu=False, gen=gen, src=ta)
            for s in range(n):
                base = int(xep.host_part_slot_off[s]) - ta.host_lo + 16
                for r in torch.nonzero(~hit[s])[:, 0].tolist():
                    lo, hi_ = base + r * hidden * pb, base + (r + 1) * hidden * pb
                    ta.t["host"][lo:hi_] = 0
                    tb.t["host"][lo:hi_] = 0xFF if s in mine else 0                              # 0xFFFF / 0xFFFFFFFF: NaN in bf16 and in fp32
            tail(*ta.args())
            sync()

            config(seats_)
            put(b.xep, b.dep, h, ids, w, rows, layer, tier, experts, b.seat_ctl, door_ids, door_w, b.door_ctl)
            sync()
            tail(*tb.args())
            sync()

            where = f"rows {rows} layer {layer}"
            slot = int(xep.peer_req_slot_off) - a.peer_lo + 16
            for name, x, y in zip(a.names(), a.tensors(), b.tensors()):
                x, y = x.cpu().clone(), y.cpu().clone()
                s = int(name[4:]) if name.startswith("peer") else -1
                if s in mine:
                    rb, ids_off = hidden * 2, slot + rows * hidden * 2
                    w_off = ids_off + rows * topk * 4
                    waited = want[s] or layer == last                                            # a seat nobody waits for gets no h at all, as before
                    for r in range(rows):
                        lo = slot + r * rb
                        first = w_off + r * topk * 4
                        if bool(hit[s][r]):
                            sent += 1
                            continue
                        left += 1
                        if bool(y[lo:lo + rb].ne(0).any()):
                            return False, f"{where}: seat {s} row {r} has no lookup there and was stored"
                        if int(y[first:first + 4].view(torch.int32)[0]) != NOT_SENT:
                            return False, f"{where}: seat {s} row {r} did not travel and is not marked"
                        x[lo:lo + rb] = 0
                        x[first:first + 4] = y[first:first + 4]
                    if waited and bool(hit[s].any()) and not bool(y[slot:slot + rows * rb].ne(0).any()):
                        return False, f"{where}: seat {s} got none of its rows"
                if not torch.equal(x, y):
                    return False, f"{where}: {name} differs in {int((x.view(torch.uint8) != y.view(torch.uint8)).sum())} bytes"
            for key in ("total", "out"):
                x, y = ta.t[key], tb.t[key]
                if bool(y.isnan().any()) or not ops.tol_pair(x, y)[0]:
                    return False, f"{where}: {key} is not the whole run's (a row that did not travel was read, or one that did was not)"
            for key in (*(f"peer{s}" for s in range(n)), "seat_ctl", "door_ctl"):
                if not torch.equal(ta.t[key], tb.t[key]):
                    return False, f"{where}: {key} differs behind the sum"
            cases += 1
    reset()
    if not left or not sent:
        return False, f"vacuous: {left} rows left out, {sent} sent"
    return True, f"{cases} cases (rows {'/'.join(map(str, rows_all))}, layers 0/{last}): {left} rows left out and never read, {sent} as before, the same sum"


# -- the partner's boot self-test ------------------------------------------------------------------------------------------------------------------------------------
def partner_selftest(wait: Callable[..., None], put: Callable[..., None], config: Callable[[bool], None], reset: Callable[[], None], ep: Any, *, max_rows: int, device: Any,
                     sync: Callable[[], None] = lambda: None, seed: int = 1223, fetch: bool = True) -> Tuple[bool, str]:
    """The wait and the put of THIS card in two local windows: a request whose rows carry marks (the wait fetches the other rows, the put stores the header, the other rows and both flags, not the
    marked rows), one without (every row), and the marks of an earlier request, which a put of another one must not read. ``wait(ep, h, ids, w, rows, layer)``, ``put(ep, partial, rows, layer)``.
    A marked row of the window is NaN: it stands for the bytes an older round left there. ``fetch`` False: the wait copies every row, marked or not (the put alone goes by the marks)."""
    from flliper.srt.formhp_peer_graph import HEADER_BYTES, ST_ROUND, PeerEndpointC
    from flliper.srt.layers.moe.formhp_graph_ops import _i32 as as_i32
    from flliper.srt.layers.moe.formhp_graph_ops import tol_pair

    gen = torch.Generator().manual_seed(int(seed))
    H, K, pb = int(ep.hidden), int(ep.topk), int(ep.part_bytes)
    rnd, layer = 7, min(3, int(ep.layers_per_round) - 1)
    window = rnd * int(ep.layers_per_round) + layer
    seq, use = window & 0xFFFFFFFF, (int(ep.counter_base) + window * int(ep.max_uses_per_window) + 1) & 0xFFFFFFFF
    own_lo = min(int(ep.req_flag_off), int(ep.req_slot_off)) // 256 * 256
    host_lo = min(int(ep.host_part_slot_off), int(ep.host_part_flag_off), int(ep.host_consumed_flag_off)) // 256 * 256
    own_n = max(int(ep.req_flag_off) + 64, int(ep.req_slot_off) + HEADER_BYTES + int(max_rows) * (H * 2 + K * 8) + 64) - own_lo
    host_n = max(int(ep.host_part_flag_off) + 64, int(ep.host_consumed_flag_off) + 64, int(ep.host_part_slot_off) + HEADER_BYTES + int(max_rows) * H * pb + 64) - host_lo
    marked = whole = 0

    def aligned(k: int) -> Tuple[torch.Tensor, int]:
        t = torch.zeros(k + 256, dtype=torch.uint8, device=device)
        return t, (256 - int(t.data_ptr()) % 256) % 256

    for rows in sorted({1, min(8, int(max_rows)), int(max_rows)}):
        for marks in (True, False):
            own, oo = aligned(own_n)
            host, ho = aligned(host_n)
            state = torch.zeros(64, dtype=torch.int64, device=device)
            state[ST_ROUND] = rnd
            e = PeerEndpointC.from_buffer_copy(bytes(ep))
            e.own_win, e.host_win = int(own.data_ptr()) + oo - own_lo, int(host.data_ptr()) + ho - host_lo
            e.d_state, e.trace, e.abort_mirror, e.deadline_ns = int(state.data_ptr()), 0, 0, 2_000_000_000
            gone = torch.rand(rows, generator=gen) < 0.6 if marks else torch.zeros(rows, dtype=torch.bool)
            if marks and rows == 1:
                gone[0] = True
            req = torch.zeros(HEADER_BYTES + rows * (H * 2 + K * 8), dtype=torch.uint8)
            req[:16].view(torch.int32).copy_(torch.tensor([as_i32(seq), 0, 1, rows], dtype=torch.int32))
            h_in = torch.randn(rows, H, generator=gen).to(torch.bfloat16)
            h_in[gone] = float("nan")
            req[HEADER_BYTES: HEADER_BYTES + rows * H * 2].view(torch.bfloat16).copy_(h_in.reshape(-1))
            io = HEADER_BYTES + rows * H * 2
            req[io: io + rows * K * 4].view(torch.int32).copy_(torch.randint(0, 9, (rows * K,), generator=gen, dtype=torch.int32))
            wbits = torch.rand(rows * K, generator=gen).view(torch.int32).view(rows, K).clone()
            wbits[gone, 0] = NOT_SENT
            req[io + rows * K * 4:].view(torch.int32).copy_(wbits.reshape(-1))
            at = oo + int(ep.req_slot_off) - own_lo
            own[at: at + req.numel()] = req.to(device)
            f = oo + int(ep.req_flag_off) - own_lo
            own[f: f + 4] = torch.tensor([as_i32(use)], dtype=torch.int32).view(torch.uint8).to(device)
            sync()
            h_out = torch.zeros(rows, H, dtype=torch.bfloat16, device=device)
            ids_out, w_out = torch.zeros(rows, K, dtype=torch.int32, device=device), torch.zeros(rows, K, dtype=torch.float32, device=device)
            part = torch.randn(rows, H, generator=gen) * 3
            part = (part.to(torch.bfloat16) if int(ep.src_bf16) else part).to(device)
            reset()
            config(True)
            wait(e, h_out, ids_out, w_out, rows, layer)
            put(e, part, rows, layer)
            sync()
            if int(state[1:3].abs().sum()) and int(state[1]) != 0:
                return False, f"rows {rows}: the round aborted ({int(state[1]):#x})"
            if not torch.equal(w_out.cpu().view(torch.int32), wbits):
                return False, f"rows {rows}: the weights the round computes with are not the request's bits"
            if not torch.equal(ids_out.cpu(), req[io: io + rows * K * 4].view(torch.int32).view(rows, K)):
                return False, f"rows {rows}: the ids the round computes with are not the request's"
            sent, got_h = req[HEADER_BYTES: HEADER_BYTES + rows * H * 2].view(rows, H * 2), h_out.cpu().view(torch.uint8).view(rows, H * 2)
            if not torch.equal(got_h[~gone], sent[~gone]):
                return False, f"rows {rows}: a row that was sent did not arrive"
            if not fetch and not torch.equal(got_h, sent):
                return False, f"rows {rows}: not every row was fetched"
            if fetch and bool(got_h[gone].ne(0).any()):
                return False, f"rows {rows}: what an older round left in the window was fetched for a row that was not sent"
            ps = ho + int(ep.host_part_slot_off) - host_lo
            hc = host.cpu()
            if hc[ps: ps + 16].view(torch.int32).tolist() != [as_i32(seq), 0, 1, rows]:
                return False, f"rows {rows}: the partial's header is {hc[ps: ps + 16].view(torch.int32).tolist()}"
            got = hc[ps + HEADER_BYTES: ps + HEADER_BYTES + rows * H * pb].clone()
            if bool(got.view(rows, H * pb)[gone].ne(0).any()):
                return False, f"rows {rows}: a row that was not sent was answered"
            keep = ~gone
            wire = torch.bfloat16 if pb == 2 else torch.float32
            if int(keep.sum()) and not tol_pair(got.view(wire).view(rows, H)[keep].float(), part.cpu().to(wire).float()[keep])[0]:
                return False, f"rows {rows}: a row of this card did not come through"
            for off, name in ((int(ep.host_part_flag_off), "partial"), (int(ep.host_consumed_flag_off), "consumed")):
                p = ho + off - host_lo
                if int(hc[p: p + 4].view(torch.int32)[0]) != as_i32(use):
                    return False, f"rows {rows}: the {name} flag was not raised"
            marked += int(gone.sum())
            whole += int(keep.sum())
            if marks:                                                                             # the next request came another way: its put has no marks to read, though the buffer still has them
                host.zero_()
                state[ST_ROUND] = rnd + 1
                sync()
                put(e, part, rows, layer)
                sync()
                if not bool(host.cpu()[ps + HEADER_BYTES: ps + HEADER_BYTES + rows * H * pb].view(rows, H * pb).ne(0).any(dim=1).all()):
                    return False, f"rows {rows}: a put read the marks of another request"
    reset()
    if not marked or not whole:
        return False, f"vacuous: {marked} rows marked, {whole} not"
    return True, f"{marked} marked rows {'neither fetched nor' if fetch else 'not'} answered, {whole} others whole, rows 1..{int(max_rows)}"


# -- arming, both sides ------------------------------------------------------------------------------------------------------------------------------------------------
class HostRows:
    """The host's side while it runs: which seats, read again from the switch, and what it saved."""

    def __init__(self, lib: Any, cards: Sequence[Any], seats_: Sequence[int], device: Any, stream: Any = None, clock: Callable[[], float] = time.monotonic):
        self.lib, self.cards, self.seats, self.device, self.stream, self.clock = lib, tuple(cards), tuple(seats_), device, stream, clock
        self.text = str(os.environ.get(ENV, ""))
        self.t0, self.last, self.pending, self.blind = clock(), [0] * STATS, None, False
        self.dev: Optional[torch.Tensor] = None
        #: seats that compute experts out of host RAM: every row is theirs (:func:`owns_ram_experts`, :func:`may_be_ordered`)
        self.whole: Tuple[int, ...] = ()

    def _handle(self) -> int:
        return int(getattr(self.stream, "cuda_stream", 0) or 0)

    def set(self, seats_: Sequence[int], stream: Optional[int] = None) -> None:
        mine = tuple(s for s in seats_ if s not in self.whole)
        _call(self.lib.formhp_xchg_seatrows_config(mask_of(mine), self._handle() if stream is None else int(stream)), "formhp_xchg_seatrows_config")
        self.seats = mine

    def every_row_to(self, mask: int, stream: Optional[int] = None, *, ordered: bool = False) -> None:
        """The Marlin seats of ``mask`` get every row from here on, for good; ``ordered``: all seats of it, whatever card is there (:func:`may_be_ordered`)."""
        new = tuple(s for s in (range(len(self.cards)) if ordered else _marlin(self.cards)) if int(mask) >> s & 1 and s not in self.whole)
        if not new:
            return
        before, had = self.whole, [s for s in new if s in self.seats]
        self.whole = tuple(sorted((*before, *new)))
        try:
            self.set(self.seats, stream)
        except Exception:
            self.whole = before                                                                   # (the driver refused the word: whoever asks again asks the driver again)
            raise
        if ordered:
            logger.info("%s seats %s (%s) get every row in this start: FORMHP-RAM-SHARE is on and may order an expert in host RAM from them in a row that has none of their own; "
                        "only their own rows: seats %s", MARK, _csv(new), ", ".join(str(getattr(self.cards[s], "name", "?")) for s in new), _csv(self.seats))
        elif had:
            logger.info("%s seats %s get every row again: they compute experts out of host RAM themselves", MARK, _csv(had))

    def tick(self) -> Optional[str]:
        """Once a round, on the round's own path: one lookup in the environment; the counters are copied in this object's stream and read behind their event. -> the line, when one was due."""
        text = str(os.environ.get(ENV, ""))
        if text != self.text:
            self.text = text
            try:
                self.set(seats(self.cards))
                logger.info("%s now for seats %s (%s=%s)", MARK, _csv(self.seats), ENV, text or "auto")
            except Exception as exc:  # noqa: BLE001 -- a wrong word in the switch file changes nothing
                logger.warning("%s stays for seats %s: %s", MARK, _csv(self.seats), exc)
        if self.blind:
            return None
        try:
            if self.pending is not None:
                host, ev, now = self.pending
                if ev is None or ev.query():
                    self.pending = None
                    return self.say([int(x) for x in host.tolist()], now)
                return None
            now = self.clock()
            if now - self.t0 >= EVERY_S:
                self._read(now)
        except Exception as exc:  # noqa: BLE001 -- an instrument on the round's own path: it falls silent by name, the round goes on
            self.blind, self.pending = True, None
            logger.warning("%s: no effect line any more (%s: %s); the rows are sent as before", MARK, type(exc).__name__, exc)
        return None

    def _read(self, now: float) -> None:
        if self.dev is None:
            p = _u64(0)
            _call(self.lib.formhp_xchg_seatrows_stats_ptr(ctypes.byref(p)), "formhp_xchg_seatrows_stats_ptr")
            self.dev = _words(int(p.value), self.device)
        if self.stream is None:
            self.pending = (self.dev.clone(), None, now)
            return
        from flliper.srt.formhp_capture_gate import gated_pin

        host = gated_pin(torch.empty, STATS, dtype=torch.int64, what="seat_rows.effect")
        with torch.cuda.stream(self.stream):
            host.copy_(self.dev, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.stream)
        self.pending = (host, ev, now)

    def say(self, words: List[int], now: float) -> str:
        req, rows, sent, _x = (a - b for a, b in zip(words, self.last))
        span, self.last, self.t0 = now - self.t0, words, now
        if not req:
            return ""
        line = (f"{MARK} last {span:.0f} s: seats {_csv(self.seats)}: {sent} of {rows} rows travelled ({100.0 * sent / max(1, rows):.1f} %), {req} requests "
                f"({ENV}=0 in the switch file = every row)")
        logger.info("%s", line)
        return line


def _csv(xs: Sequence[int]) -> str:
    return ",".join(str(int(x)) for x in xs) or "none"


def _words(ptr: int, device: Any) -> torch.Tensor:
    if torch.device(device).type == "cuda":
        from flliper.srt.layers.moe.formhp_prefill_compact import device_window

        return device_window(ptr, STATS * 8, torch.device(device)).view(torch.int64)
    return torch.frombuffer((ctypes.c_ubyte * (STATS * 8)).from_address(ptr), dtype=torch.int64)


def _cards(n_peers: int) -> Tuple[Any, ...]:
    from flliper.srt.formhp_topology import peer_cards_from_env

    return tuple(peer_cards_from_env(int(n_peers)))


#: the host's side of this process, once it is armed
_HOST: Optional[HostRows] = None


def owns_ram_experts(mask: int, stream: Optional[int] = None) -> None:
    """formhp_graph_ops.ask_ram_seats, ahead of the word and of the table that give partners experts in host RAM, on the same stream. A V100 goes on getting its rows alone (the word makes a lookup in host RAM one of
    its own); a Marlin card gets every row, as before it took the rule. Raises: no such table may go out where the card would lack rows."""
    if _HOST is not None:
        _HOST.every_row_to(mask, stream)


def may_be_ordered(seats_: Sequence[int]) -> None:
    """formhp_ram_share.attach_host, ahead of the first round: these seats may be ordered to compute an expert in host RAM in any row, so every row goes to them, whatever the switch file says later. Raises: no order may go
    out where the card would lack the row."""
    if _HOST is not None:
        _HOST.every_row_to(mask_of(seats_), ordered=True)
        if torch.device(_HOST.device).type == "cuda":
            torch.cuda.synchronize(_HOST.device)                                                  # (the word goes over a stream of its own: the first recorded round is to find it)


def arm_host(backend: Any, device: Any, **kw: Any) -> Optional[HostRows]:
    """Behind the grid put and the tail (formhp_graph_ops.CudaGraphBackend.bind_window): the two kernels that know the rule. One line either way; off = every row travels, as before. Nothing in
    here ends a boot: what raises outside the self-test is named too."""
    global _HOST
    try:
        _HOST = _arm_host(backend, device, **kw)
    except Exception as exc:  # noqa: BLE001
        _HOST = None
        logger.error("%s SELFTEST FAILED: not armed, %s: %s -- every row travels, as before", MARK, type(exc).__name__, exc)
    return _HOST


def _arm_host(backend: Any, device: Any, *, experts: int, cards: Optional[Sequence[Any]] = None, selftest: Optional[Callable[[], Tuple[bool, str]]] = None) -> Optional[HostRows]:
    from flliper.srt.layers.moe import formhp_graph_ops as ops

    try:
        cards = tuple(cards) if cards is not None else _cards(int(backend.n_peers))
        mine, now = armed_seats(cards), seats(cards)
    except Exception as exc:  # noqa: BLE001 -- a wrong switch or card description never stops the window
        logger.warning("%s OFF: %s", MARK, exc)
        return None
    if not mine:
        logger.info("%s OFF: %s", MARK, f"{ENV}=off (not armed: this boot cannot turn it on)" if never() else "this boot has no partner")
        return None
    why = None if backend.put_grid and backend.tail else f"the grid put ({backend.put_grid_why}) and the tail ({backend.tail_why}) are not both armed"
    lib = backend.lib
    why = why or bind(lib)
    if why is None:
        cuda = torch.device(device).type == "cuda"
        stream = torch.cuda.Stream(device=device) if cuda else None
        host = HostRows(lib, cards, (), device, stream)
        handle = host._handle()
        sync = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)

        def config(s: Sequence[int]) -> None:
            host.set(s)
            sync()

        def reset() -> None:
            _call(lib.formhp_xchg_seatrows_reset(handle), "formhp_xchg_seatrows_reset")
            sync()

        def arm(on: bool) -> None:                                                                # constant memory: no round of this process is under way here
            _call(lib.formhp_xchg_seatrows_arm(1 if on else 0, handle), "formhp_xchg_seatrows_arm")
            sync()

        gctl = torch.zeros(ops.GRID_CTL_WORDS, dtype=torch.int64, device=device)

        def put(x, d, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
            backend._rc(lib.formhp_putgrid_launch(x, d, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, tier.data_ptr(), e, seat.data_ptr(), dids.data_ptr(), dw.data_ptr(),
                                                  dctl.data_ptr(), gctl.data_ptr(), 0, ops.PUTGRID_UNROLL, backend.put_grid_keep, backend.stream_fn()), "selftest putgrid", layer)

        def tail(x, d, total, out, slots, rows, layer, seat, cold, dctl, tctl):
            backend._rc(lib.formhp_tail_launch(x, d, total.data_ptr(), out.data_ptr(), slots.data_ptr(), int(slots.shape[1]), rows, layer, ops.TAIL_UNROLL, seat.data_ptr(), cold.data_ptr(),
                                               dctl.data_ptr(), tctl.data_ptr(), 0, backend.stream_fn()), "selftest tail", layer)

        try:
            arm(True)
            ok, text = (selftest or (lambda: host_selftest(put, tail, config, reset, xep=backend.xchg_ep, dep=backend.door_ep, experts=int(experts), max_rows=int(backend.max_rows), seats_=mine,
                                                           device=device, sync=sync)))()
        except Exception as exc:  # noqa: BLE001 -- every row travels, by name
            ok, text = False, f"{type(exc).__name__}: {exc}"
        try:
            if ok:
                host.every_row_to(ops._RAM_SEATS)                                                 # (a table that gives cards experts in host RAM may have gone out before)
                from flliper.srt.layers.moe import formhp_ram_share as _share

                if getattr(_share.installed(), "from_start", False):                              # (.. and so may the orders: a second window of this process)
                    host.every_row_to(mask_of(range(_share.SEATS)), ordered=True)
            config(now if ok else ())
            if not ok:
                arm(False)
        except Exception as exc:  # noqa: BLE001
            ok, text = False, f"{type(exc).__name__}: {exc}"
            for back in (lambda: clear(lib, handle), lambda: arm(False)):                         # (the self-test ends with the rule set: "every row travels" is to be true behind this, too)
                try:
                    back()
                except Exception as more:  # noqa: BLE001
                    text += f"; {type(more).__name__}: {more}"
        if ok:
            logger.info("%s SELFTEST OK: %s -- %s", MARK, text,
                        f"in decode rounds seats {_csv(host.seats)} get and answer only the rows with a lookup in their tier ({ENV}=0 in the switch file = every row)" if now else
                        f"armed for seats {_csv(mine)}, but every row travels as before ({ENV}=0): auto in the switch file turns it on while the server runs")
            return host
        why = text
        logger.error("%s SELFTEST FAILED: %s -- every row travels to seats %s, as before", MARK, why, _csv(mine))
        return None
    logger.warning("%s OFF: %s -- every row travels to seats %s", MARK, why, _csv(mine))
    return None


def arm_partner(kernels: Any, ep: Any, *, seat: int, rank: int, **kw: Any) -> bool:
    """The partner's put looks for the marks (formhp_peer_graph.attach_peer_graph, before the capture: the kernels read the word when they run). Off = this card answers every row; the 5090 reads
    the ones it needs. Nothing in here ends the card's device window (attach_peer_graph would fall back to the eager loop for it)."""
    try:
        return _arm_partner(kernels, ep, seat=seat, rank=rank, **kw)
    except Exception as exc:  # noqa: BLE001
        logger.error("%s SELFTEST FAILED rank %d seat %d: not armed, %s: %s -- this card answers every row, as before", MARK, rank, seat, type(exc).__name__, exc)
        return False


def _arm_partner(kernels: Any, ep: Any, *, seat: int, n_peers: int, rank: int, max_rows: int, device: Any, cards: Optional[Sequence[Any]] = None) -> bool:
    try:
        cards = tuple(cards) if cards is not None else _cards(int(n_peers))
        mine = armed_seats(cards)
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s OFF rank %d: %s", MARK, rank, exc)
        return False
    if int(seat) not in mine:
        return False
    lib, stream_fn = kernels.lib, kernels.stream_fn
    why = "the grid put of a partner answers every row (FLLIPER_FORMHP_PEER_PUT_GRID=0 = the one-block put)" if getattr(kernels, "grid_ctl", None) is not None else bind(lib)
    if why is not None:
        logger.warning("%s OFF rank %d seat %d: %s -- this card answers every row", MARK, rank, seat, why)
        return False
    cuda = torch.device(device).type == "cuda"
    sync = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)

    def config(word: int) -> None:                                                                # constant memory: the card's first round comes after the capture
        _call(lib.formhp_xchg_peerrows_config(int(word), stream_fn()), "formhp_xchg_peerrows_config")
        sync()

    def every(on: bool) -> None:
        _call(lib.formhp_xchg_peerrows_every(1 if on else 0, stream_fn()), "formhp_xchg_peerrows_every")
        sync()

    def reset() -> None:
        _call(lib.formhp_xchg_seatrows_reset(stream_fn()), "formhp_xchg_seatrows_reset")
        sync()

    def wait(e, h, ids, w, rows, layer):
        kernels._rc(lib.formhp_xchg_launch_peer_wait(e, h.data_ptr(), ids.data_ptr(), w.data_ptr(), int(rows), int(layer), stream_fn()), "selftest wait", layer)

    def tested(word: int, all_rows: bool = False) -> Tuple[bool, str]:
        try:
            every(all_rows)
            return partner_selftest(wait, kernels.put_one_ep, lambda on: config(word if on else 0), reset, ep, max_rows=int(max_rows), device=device, sync=sync,
                                    fetch=bool(word & FETCH) and not all_rows)
        except Exception as exc:  # noqa: BLE001 -- raised with the word still set: taken back below like any other failure
            return False, f"{type(exc).__name__}: {exc}"

    word = PUT | FETCH
    ok, text = tested(word)
    if ok:                                                                                        # the way the switch turns to while the card serves
        ok, off = tested(word, all_rows=True)
        text = text if ok else f"with {FETCH_ENV}=0: {off}"
    if not ok:                                                                                    # the way there alone may be at fault: the way back was right all day
        logger.error("%s SELFTEST FAILED rank %d seat %d with the way there: %s -- this card FETCHES EVERY ROW, as before; the way back is tested alone", MARK, rank, seat, text)
        word = PUT
        ok, text = tested(word)
    global _PARTNER
    _PARTNER = PartnerRows(lib, word if ok else 0, rank=rank, seat=seat, device=device)
    every(_PARTNER.every())
    config(_PARTNER.passed)
    (logger.info if ok else logger.error)("%s SELFTEST %s rank %d seat %d: %s%s", MARK, "OK" if ok else "FAILED", rank, seat, text,
                                          f" -- this card {_PARTNER.says()}" if ok else " -- this card fetches and answers every row, as before")
    return ok


class PartnerRows:
    """A partner's side while it runs: what its self-test passed (constant memory, the boot's), and the switch for the way there, read again where the card's clock is read (every 16th round): a
    word in the card's memory that one thread of a wait reads, written in a stream of its own (the round's is held by the armed wait)."""

    def __init__(self, lib: Any, passed: int, *, rank: int, seat: int, device: Any):
        self.lib, self.passed, self.rank, self.seat, self.device = lib, int(passed), int(rank), int(seat), torch.device(device)
        self.text, self.stream = str(os.environ.get(FETCH_ENV, "")), None

    def every(self) -> bool:
        return bool(self.passed & FETCH) and not fetches()

    def copies_only_its_rows(self) -> bool:
        return bool(self.passed & FETCH)

    def copy_every_row(self, stream: int = 0) -> None:
        """At the boot, before the capture: this card takes every row out of its window from now on, sent or not; it still answers only the ones it was sent (formhp_arrived.arm_partner)."""
        _call(self.lib.formhp_xchg_peerrows_config(self.passed & PUT, stream), "formhp_xchg_peerrows_config")
        self.passed &= PUT

    def says(self) -> str:
        if not self.passed:
            return "fetches and answers every row"
        if self.passed & FETCH and not self.every():
            return "fetches only the rows it was sent and answers only those"
        return f"answers only the rows it was sent, but fetches every one ({f'{FETCH_ENV}=0' if self.passed & FETCH else 'its self-test'})"

    def tick(self) -> bool:
        text = str(os.environ.get(FETCH_ENV, ""))
        if text == self.text:
            return False
        self.text = text
        if self.passed & FETCH:
            if self.device.type == "cuda" and self.stream is None:
                self.stream = torch.cuda.Stream(device=self.device)
            _call(self.lib.formhp_xchg_peerrows_every(1 if self.every() else 0, int(getattr(self.stream, "cuda_stream", 0) or 0)), "formhp_xchg_peerrows_every")
        logger.info("%s rank %d seat %d now: this card %s (%s=%s)", MARK, self.rank, self.seat, self.says(), FETCH_ENV, text or "1")
        return True


_PARTNER: Optional[PartnerRows] = None


def partner_rows(seat: int) -> Optional[PartnerRows]:
    """This card's side of the rule, if its self-test passed; None: it copies and answers every row."""
    p = _PARTNER
    return p if p is not None and p.passed and p.seat == int(seat) else None


def partner_tick() -> None:
    """On the partner's own path, once a sampled round. Never raises into it."""
    p = _PARTNER
    if p is not None:
        try:
            p.tick()
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s rank %d seat %d: the switch could not be followed (%s: %s); this card goes on as it was", MARK, p.rank, p.seat, type(exc).__name__, exc)


def minute_state(host: Optional[HostRows]) -> Dict[str, Any]:
    """For tests and tools: what the host's side holds now."""
    return {} if host is None else {"seats": host.seats, "words": list(host.last)}
