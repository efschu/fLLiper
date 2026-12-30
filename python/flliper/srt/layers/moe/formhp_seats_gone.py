# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SEATS-GONE: a partner card leaves the recorded rounds while the server runs, and comes back, without a second recording.

A recorded round names every partner's window: in each layer the 5090 writes a request there, and in the last layer it waits for all of them. A card that is to belong to somebody else for a while must not get one
and must not be waited for. The exchange's kernels read a word of the 5090's memory once a layer that says which seats are out (formhp_xchg_kernels.cu, ``g_formhp_gone``): such a seat's window is not touched and
its answer is in no sum. With the word at 0 every kernel does what it did.

:meth:`Gone.set` belongs between two rounds, on the thread and the stream that replay them (as formhp_ways.Ways.tick): the rounds in front of it have the seat from their first layer to their last, the ones behind
it do not. It waits for nothing: rounds sent ahead may stand there for a word of the same thread. The tier map has to have lost the seat's experts by then, in front of the word in the stream; whoever takes the card
out counts them in the host's map (formhp_card_out). Should a round meet a lookup of one all the same, its share would be in nobody's sum: the round ends by name (PEER_GONE, who = the seat, value = how many).

A seat that has ever owned experts in host RAM (FORMHP-RAM-SEATS) is refused: the put cannot see whose such an expert is. DeepSeek-V4.1 with GGUF experts gives no card any; with EXL3 experts it does, and then no
card leaves.

What a seat needs before it may come back is the exchange's (formhp_exchange, formhp_control): its arrival and credit words go on counting for the others, 64 a layer, and are compared around 2**32."""
from __future__ import annotations

import ctypes
import logging
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-SEATS-GONE"
#: formhp_xchg_kernels.cu FORMHP_XCHG_SEAT_GONE, as the int64 the control words are read as: in the place of the count of a seat that is out
SEAT_GONE = -(1 << 63)
#: a self-test that waits for a seat it must not wait for ends after this
_DEADLINE_NS = 200_000_000


class SeatsGoneError(RuntimeError):
    """The seats stay as they were; the text says why."""


def bind(lib: Any) -> bool:
    """argtypes of the word's setter; False = an older library."""
    fn = getattr(lib, "formhp_xchg_gone", None)
    if fn is None:
        return False
    fn.argtypes, fn.restype = [ctypes.c_uint32, ctypes.c_void_p], ctypes.c_int
    return True


def seats_of(mask: int) -> Tuple[int, ...]:
    return tuple(s for s in range(32) if int(mask) >> s & 1)


def _csv(mask: int) -> str:
    return ",".join(map(str, seats_of(mask))) or "none"


class Gone:
    """The word and what it says now (:attr:`mask`, bit s = seat s is out)."""

    def __init__(self, backend: Any):
        self.backend, self.mask = backend, 0

    def refusal(self, seats: int) -> Optional[str]:
        """Why these seats cannot leave at all; None = they can. What it does not ask is whether the tier map still has experts of theirs: the map the rounds go by is on the card, behind rounds that were sent ahead
        and may wait for a word from this very thread. Who takes a card out counts in the host's own (formhp_card_out.HostSeats); the change of the map stands in front of the word in the stream."""
        from flliper.srt.layers.moe import formhp_graph_ops as ops

        n = int(self.backend.n_peers)
        if int(seats) >> n:
            return f"there are {n} seats, asked for {_csv(seats)}"
        ram = int(seats) & ops._RAM_SEATS
        if ram:
            return f"seats {_csv(ram)} may own experts in host RAM ({ops.RAM_SEATS_TAG}), and a round cannot see whose such an expert is"
        return None

    def set(self, seats: int) -> bool:
        """These seats, and no others, are out from the next round on. True = the word has changed. Waits for nothing. Raises :class:`SeatsGoneError` and leaves everything as it is where that cannot be."""
        seats = int(seats)
        if seats == self.mask:
            return False
        why = self.refusal(seats & ~self.mask)
        if why is None:
            rc = int(self.backend.lib.formhp_xchg_gone(seats, self.backend.stream_fn()))
            why = None if rc == 0 else f"the library said {rc}"
        if why is not None:
            raise SeatsGoneError(f"{MARK} seats {_csv(self.mask)} are out, as before: {why}")
        self.mask = seats
        logger.info("%s from the next round on out of the rounds: seats %s", MARK, _csv(seats))
        return True


def selftest(put: Callable[..., None], tails: Mapping[str, Callable[..., None]], config: Callable[[int], None], *, xep: Any, dep: Any, experts: int, max_rows: int, device: Any,
             sync: Callable[[], None] = lambda: None, seed: int = 1229, rows_set: Optional[Sequence[int]] = None) -> Tuple[bool, str]:
    """The put and the tail on private copies of the real endpoints, each seat out in turn, against the same layer with the seat there and nothing to do for it.

      put    the seat's window keeps its fill; every other window, the door and the control words as with the seat there.
      tail   the seat has not answered, and what lies in its place is NaN: the same sum and output, in the last layer, too; no credit and nothing put off for it.
      both   a map that still gives the seat an expert: the round ends by name, and nobody gets a request.

    ``put`` and each of ``tails`` (every one a round may launch, by name) take the arguments of formhp_graph_ops' self-tests, ``config`` the word. Returns (ok, why)."""
    from flliper.srt.formhp_placement import peer_tier
    from flliper.srt.layers.moe import formhp_door as D
    from flliper.srt.layers.moe import formhp_graph_ops as ops

    xep = ops.window_offsets(type(xep).from_buffer_copy(xep))
    xep.deadline_ns = _DEADLINE_NS
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    hidden, topk, n, pb = int(xep.hidden), int(xep.topk), ops.n_peers_of(xep), int(xep.part_bytes)
    last, abort = int(xep.layers_per_round) - 1, int(D.C["FORMHP_DSTATE_ABORT"])
    rows_all = sorted({int(r) for r in (rows_set or (1, int(max_rows))) if 0 < int(r) <= int(max_rows)})
    cases = 0

    def alloc(k: int) -> torch.Tensor:
        return torch.zeros(int(k), dtype=torch.uint8, device=device)

    def after(name: str, x: Dict[str, torch.Tensor], y: Dict[str, torch.Tensor], seat: int) -> Optional[str]:
        """What a tail has left, with the seat there (x) and out (y)."""
        if int(y["state"][abort]):
            return f"waited for seat {seat} (abort word {int(y['state'][abort]):#x})"
        for key in ("total", "out"):
            if bool(y[key].isnan().any()) or not ops.tol_pair(x[key], y[key])[0]:
                return f"{key} is not the sum of the others"
        for key in (*(f"peer{s}" for s in range(n)), "seat_ctl", "door_ctl"):
            should = x[key].clone()
            if key == "seat_ctl":
                should[seat], should[n + seat] = SEAT_GONE, 0
            if key == f"peer{seat}":
                should.zero_()
            if not torch.equal(should, y[key]):
                return f"{key} differs behind the sum"
        return None

    def case(seat: int, rows: int, layer: int) -> Optional[str]:
        code = peer_tier(seat)
        tier_c = torch.randint(0, peer_tier(n - 1) + 1, (experts,), generator=gen, dtype=torch.uint8)
        ids_c = torch.randint(0, experts, (rows, topk), generator=gen, dtype=torch.int32)
        tier_c[tier_c == code] = 0
        h = torch.randn(rows, hidden, generator=gen).to(torch.bfloat16).to(device)
        ids, w, tier = ids_c.to(device), torch.rand(rows, topk, generator=gen).to(device), tier_c.to(device)
        door_ids, door_w = torch.randint(-1, experts, (rows, topk), generator=gen, dtype=torch.int32).to(device), torch.rand(rows, topk, generator=gen).to(device)
        want = tuple(int(bool((tier_c[ids_c.long()] == peer_tier(s)).any())) for s in range(n))
        a, b, c = (ops._PutDoorScratch(xep, dep, alloc, rows, round_no=3) for _ in range(3))
        ta = ops._TailScratch(xep, dep, device, rows=rows, layer=layer, want=want, cpu=False, gen=gen)
        flag, part = int(xep.host_part_flag_off[seat]) - ta.host_lo, int(xep.host_part_slot_off[seat]) - ta.host_lo
        size = ops.HEADER_BYTES + rows * hidden * pb
        ta.t["host"][part + ops.HEADER_BYTES: part + size] = 0                                      # with nothing to do a card answers zeros
        tb = ops._TailScratch(xep, dep, device, rows=rows, layer=layer, want=want, cpu=False, gen=gen, src=ta)
        tb.t["host"][flag: flag + 4] = 0
        tb.t["host"][part: part + size] = 0xFF
        tb.t["seat_ctl"][seat] = SEAT_GONE

        there_, gone_ = ({k: ops._TailScratch(xep, dep, device, rows=rows, layer=layer, want=want, cpu=False, gen=gen, src=x) for k in tails} for x in (ta, tb))
        config(0)
        put(a.xep, a.dep, h, ids, w, rows, layer, tier, experts, a.seat_ctl, door_ids, door_w, a.door_ctl)
        for k, fn in tails.items():
            fn(*there_[k].args())
        sync()
        config(1 << seat)
        put(b.xep, b.dep, h, ids, w, rows, layer, tier, experts, b.seat_ctl, door_ids, door_w, b.door_ctl)
        for k, fn in tails.items():
            fn(*gone_[k].args())
        there = tier.clone()
        there[int(ids_c[0, 0])] = code
        put(c.xep, c.dep, h, ids, w, rows, layer, there, experts, c.seat_ctl, door_ids, door_w, c.door_ctl)
        sync()

        if int(a.state[abort]) or any(int(x.t["state"][abort]) for x in there_.values()):
            return "the layer with every seat there did not go through"
        for name, x, y in zip(a.names(), a.tensors(), b.tensors()):
            if name == f"peer{seat}":
                if bool(y.ne(0).any()):
                    return f"the put wrote into the window of seat {seat}"
                if not bool(x.ne(0).any()):
                    return f"vacuous: the put writes nothing for seat {seat} when it is there"
                continue
            if name == "seat_ctl":
                x = x.clone()
                x[seat] = SEAT_GONE
            if not torch.equal(x, y):
                return f"put: {name} differs in {int(x.ne(y).sum())} places"
        for k in tails:
            why = after(k, there_[k].t, gone_[k].t, seat)
            if why is not None:
                return f"{k}: {why}"
        got = int(c.state[abort])
        told = (got >> 56) & 0xFF, (got >> 48) & 0xFF
        if told != (int(D.ABORT_PEER_GONE), int(D.C["FORMHP_PARTICIPANT_PEER0"]) + seat):
            return f"a lookup of an expert the map gives to seat {seat} did not end the round by name (reason, who = {told})"
        if any(bool(p.ne(0).any()) for p in c.peer):
            return f"a round that ends over seat {seat} still asked somebody"
        return None

    try:
        for rows in rows_all:
            for layer in sorted({0, last}):
                for seat in range(n):
                    why = case(seat, rows, layer)
                    if why is not None:
                        return False, f"rows {rows} layer {layer} seat {seat} out: {why}"
                    cases += 1
    finally:
        config(0)
        sync()
    return True, f"{cases} cases (rows {'/'.join(map(str, rows_all))}, layers 0/{last}, each of {n} seats out): its window untouched, nobody waits for it, the same sum; an expert the map still gives it ends the round by name"


def arm(backend: Any, device: Any, *, experts: int) -> Optional[Gone]:
    """Behind the binding of the exchange's kernels: the word at 0 and the self-test. None = no card can be taken out of this server's rounds, with a line that says why; the rounds are as before."""
    why: Optional[str] = None
    try:
        lib = backend.lib
        if not bind(lib):
            why = "the kernel library does not know the word"
        elif not (backend.put_grid and backend.tail):
            why = f"the grid put ({backend.put_grid_why}) and the tail ({backend.tail_why}) are not both armed"
        else:
            from flliper.srt.layers.moe import formhp_graph_ops as ops

            cuda = torch.device(device).type == "cuda"
            gctl = torch.zeros(ops.GRID_CTL_WORDS, dtype=torch.int64, device=device)

            def config(seats: int) -> None:
                backend._rc(lib.formhp_xchg_gone(int(seats), backend.stream_fn()), "formhp_xchg_gone", 0)

            def put(x, d, h, ids, w, rows, layer, tier, e, seat, dids, dw, dctl):
                backend._rc(lib.formhp_putgrid_launch(x, d, h.data_ptr(), ids.data_ptr(), w.data_ptr(), rows, layer, tier.data_ptr(), e, seat.data_ptr(), dids.data_ptr(), dw.data_ptr(),
                                                      dctl.data_ptr(), gctl.data_ptr(), 0, ops.PUTGRID_UNROLL, backend.put_grid_keep, backend.stream_fn()), "selftest putgrid", layer)

            def tail(x, d, total, out, slots, rows, layer, seat, cold, dctl, tctl):
                backend._rc(lib.formhp_tail_launch(x, d, total.data_ptr(), out.data_ptr(), slots.data_ptr(), int(slots.shape[1]), rows, layer, ops.TAIL_UNROLL, seat.data_ptr(), cold.data_ptr(),
                                                   dctl.data_ptr(), tctl.data_ptr(), 0, backend.stream_fn()), "selftest tail", layer)

            def quick(x, d, total, out, slots, rows, layer, seat, cold, dctl, tctl):
                backend._rc(lib.formhp_tailx_launch(x, d, total.data_ptr(), out.data_ptr(), None, ops.TAIL_HOW_QUICK, slots.data_ptr(), int(slots.shape[1]), rows, layer, ops.TAIL_UNROLL,
                                                    seat.data_ptr(), cold.data_ptr(), dctl.data_ptr(), tctl.data_ptr(), 0, backend.stream_fn()), "selftest quick tail", layer)

            tails = {"the tail": tail, **({"the quick tail": quick} if backend.tail_quick else {})}
            try:
                ok, text = selftest(put, tails, config, xep=backend.xchg_ep, dep=backend.door_ep, experts=int(experts), max_rows=int(backend.max_rows), device=device,
                                    sync=(lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None))
            finally:
                if getattr(backend, "seat_rows", None) is not None:                                  # the row table's stamp is of a request that no round has made
                    backend._rc(lib.formhp_xchg_seatrows_reset(backend.stream_fn()), "formhp_xchg_seatrows_reset", 0)
            if ok:
                logger.info("%s SELFTEST OK: %s", MARK, text)
                return Gone(backend)
            why = f"SELFTEST FAILED: {text}"
    except Exception as exc:  # noqa: BLE001 -- the rounds need none of this
        why = f"{type(exc).__name__}: {exc}"
    logger.warning("%s no card can be taken out of the rounds while this server runs: %s", MARK, why)
    return None
