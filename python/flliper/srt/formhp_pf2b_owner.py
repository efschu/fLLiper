"""formhp-pf2b-runner-1108 S1e (part 2): the OWNER SERVICE of a card in the stage pipeline -- it answers the MoE windows of every FOREIGN sender
(the other stage cards) without a host spin, on S-E5's device-ordered chain (formhp_devorder.DevOrderChain).

WAIT-ANY WITHOUT A THREAD: one chain (= one high-priority stream) per foreign sender. A sender's windows arrive in its issue order (its copy
stream is FIFO), so its chain waits for exactly the next one; the several senders are served in parallel by the several streams -- the
"wait-any" of the owner is the parallelism of its streams, not a host thread polling flags (nothing hangs on Python, everything by
event). Per window two links on the sender's chain:

  1. WAIT  request arrive flag (owner window, block of the sender, slot k) >= u   -> LAND = ``experts(sender, k, u, rows)``: unpack the request
                                                                                      slot and compute this card's experts into its partial buffer
  2. WAIT  partial-consumed flag (owner window, the sender writes it after its ADD) >= u - 1
                                                                                   -> LAND = ``put_partial(sender, k, u)``: the partial into the
                                                                                      sender's inbox slot + its arrive flag = u (the put ring)

The request slot needs no separate credit: the sender re-uses request slot k only after it collected the previous partial of that slot (the
exchange's ``put_ready`` rule today: a partial's arrival implies its request was read).

ENQUEUE-SAFE EXPERTS ARE A PRECONDITION: the chain queues ``experts`` when the window is ARMED, before the request has arrived, so it must
not read the request on the host (row counts, expert ids). Today's peer prefill path classifies on the host (formhp_pfcpp.peer_classify) --
the S1f work item "device-side classify for prefill widths" (the decode peer graph already classifies on the device) is what the device form
needs; until then the service runs its host form (``host_mode``): the same links, the waits done by the calling thread (DevOrderChain's CPU
build), which is what the tests exercise.

ARMING: :meth:`arm` queues the windows of a micro-batch group (the program's request order per sender, formhp_pf2b_program.Program
.owner_requests) -- once per group, never per layer on a hot path.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from flliper.srt import formhp_devorder as DO


@dataclasses.dataclass(frozen=True)
class Window:
    sender: int
    slot: int
    use: int
    rows: int
    tag: Any = None          # e.g. (micro-batch, layer) for the instrument


class OwnerService:
    """The owner service of rank ``owner``. ``ms`` = MultiSenderGeometry; ``owner_window`` = this card's owner window (uint8 tensor; the request
    blocks and the partial-consumed words of every foreign sender live there); ``experts(window)`` / ``put_partial(window)`` = enqueue-safe
    callables (device form) or plain callables (host form)."""

    def __init__(self, ms, owner: int, owner_window, *, experts: Callable[[Window], Any], put_partial: Callable[[Window], Any],
                 device: Optional[Any] = None, mode: str = "auto", timeout_s: float = 30.0):
        self.ms, self.owner, self.win = ms, int(owner), owner_window
        self.experts, self.put_partial = experts, put_partial
        self.chains: Dict[int, DO.DevOrderChain] = {
            s: DO.DevOrderChain(device=device, mode=mode, timeout_s=timeout_s, name=f"pf2b-owner{owner}<-{s}")
            for s in ms.foreign_senders(owner)}
        self.served: Dict[int, int] = {s: 0 for s in self.chains}
        self.armed: Dict[int, List[Window]] = {s: [] for s in self.chains}
        for ch in self.chains.values():
            ch.begin()

    @property
    def host_mode(self) -> bool:
        return not any(ch.cuda for ch in self.chains.values())

    def arm(self, windows: Sequence[Window]) -> int:
        """Queue ``windows`` (each on its sender's chain, in the given order -- the sender's issue order). Returns how many were queued; a
        window whose links the stream ops refuse raises (the caller falls back to today's path for the whole episode, never per window)."""
        n = 0
        for w in windows:
            ch = self.chains[w.sender]
            req = DO.Word.of(self.win, self.ms.owner_req_arrive_flag(self.owner, w.sender, w.slot))
            cons = DO.Word.of(self.win, self.ms.owner_part_consumed_flag(self.owner, w.sender, w.slot))
            a = ch.link(req, w.use, land=lambda w=w: self.experts(w), peer=w.sender, label=f"req s{w.sender} k{w.slot} u{w.use}")
            b = ch.link(cons, w.use - 1, land=lambda w=w: self.put_partial(w), peer=w.sender, label=f"part s{w.sender} k{w.slot} u{w.use}")
            if a is None or b is None:
                raise RuntimeError(f"PF2B-OWNER rank {self.owner}: the stream ops refused a link (sender {w.sender}, slot {w.slot}, use {w.use})")
            self.armed[w.sender].append(w)
            self.served[w.sender] += 1
            n += 1
        return n

    def windows_from_program(self, prog: Any, ranks: Mapping[str, int], mbs: Sequence[int]) -> List[Window]:
        """The windows this owner answers, from a formhp_pf2b_program.Program (request PUTs addressed to this card), with the exchange's slot
        and use per (sender, owner): the program's own (k, u) of each request."""
        me = {v: k for k, v in ranks.items()}[self.owner]
        out = []
        for req in prog.owner_requests.get(me, []):
            _, s, _o, k = req.flag.split(":")
            out.append(Window(sender=int(ranks[s]), slot=int(k), use=int(req.value), rows=int(req.rows), tag=(req.mb, req.layer)))
        return out
