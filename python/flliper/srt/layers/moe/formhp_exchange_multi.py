"""formhp-pf2b-runner-1108 S1b: the MULTI-SENDER exchange geometry of the prefill stage pipeline.

WHY. In the stage pipeline every card that owns a layer range is the MoE SENDER of its layers (tokens to the expert owners), so up to three
senders (5090, 3080 A, 3080 B; with S2 the V100 a) address the same owners at the same time. The exchange of today is single-producer by
construction (``FormhpExchangeGeometry.host_rank`` is one int, a peer window ``[req arrive | part consumed | req slots]`` has no sender
dimension, the window counter is ``(round, layer, chunk)``; read 08.11., formhp_exchange.py:311 / :443-514 / :398-418).

WHAT. A pure geometry (no tensors, no CUDA) over the existing one -- every size (request slot = header + h + ids + weights at the stride rows,
partial slot, flag alignment, buffer depth) comes from ``FormhpExchangeGeometry`` unchanged, only the ADDRESSING gains the sender:

* OWNER window (on every owner card ``o``): one block per FOREIGN sender ``s != o`` in ascending rank order, each block exactly today's peer
  window ``[req arrive flags x depth | part consumed flags x depth] (16 B aligned) | req slots x depth``. A card never sends to itself (its own
  experts are computed locally by its stage).
* SENDER inbox (on every sender ``s``): exactly today's host window over the sender's OWN seat set = the owners other than itself in ascending
  rank order: ``[req consumed flags x depth | per seat x depth part arrive flags] (aligned) | per seat x depth part slots``.
* COUNTERS: ``seq_use(window_seq, chunk_k)`` with a monotone per-sender window sequence instead of ``round x layers + layer`` (pipeline windows
  of one sender do not come in layer order: micro-batch n + 1's layer l may be sent before micro-batch n's layer l + 1). Today's
  ``slot_use(round, layer, chunk)`` IS ``seq_use(round x layers_per_round + layer, chunk)`` -- the same monotone rule, just another sequence.

INVARIANT (test): with ONE sender (the host) every offset and size equals ``FormhpExchangeGeometry``'s byte for byte -- the decode and the
prefill of today see the same windows; nothing in the live path changes until the stage runner builds the multi-sender regions (S1e).

Window budget: each card's owner window and its sender inbox (two directed regions, as today) must each fit ``window_bytes`` (R8: 256 MiB) or the geometry is refused at construction
(FormhpShapeMismatch naming card, need and budget). External partners (the V100 on another driver) get the maps as data
(``owner_window_map`` / ``sender_window_map``), like ``host_window_map`` today.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Optional, Tuple

from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpShapeMismatch, _align_slot


@dataclasses.dataclass(frozen=True)
class MultiSenderGeometry:
    """``base`` gives every size; ``senders`` = the ranks that send MoE windows (stage cards), ``owners`` = every rank that owns experts (the
    base's host + peers). A sender must be an owner. Offsets are window-relative bytes, every rank derives them from this one class."""

    base: FormhpExchangeGeometry
    senders: Tuple[int, ...]
    #: formhp-pf2bswmm-1110: the ranks that really serve an owner service this boot; None = every rank of the base (host + peers), as before. A
    #: partner seat that serves none (a V100 before its owner service) is no owner and no sender: no window is planned for it and no row is written to it.
    owner_ranks: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        if self.owner_ranks is not None:
            extra = [r for r in self.owner_ranks if r not in tuple(sorted((self.base.host_rank, *self.base.peers)))]
            if extra:
                raise FormhpShapeMismatch(f"owner ranks {extra} are no rank of the exchange geometry")
        owners = self.owners
        if not self.senders:
            raise FormhpShapeMismatch("a multi-sender exchange needs at least one sender")
        if len(set(self.senders)) != len(self.senders):
            raise FormhpShapeMismatch(f"senders {self.senders} repeat a rank")
        bad = [s for s in self.senders if s not in owners]
        if bad:
            raise FormhpShapeMismatch(f"senders {bad} own no experts (owners {owners})")
        for r in owners:
            # two directed regions per card, each budgeted like today's (formhp_transport: "formhp-exchange" = request windows,
            # "formhp-exchange-up" = partial inboxes): each must fit the window budget on its own
            for what, need in (("owner window", self.required_owner_window_bytes(r)),
                               ("sender inbox", self.required_sender_window_bytes(r) if r in self.senders else 0)):
                if need > int(self.base.window_bytes):
                    raise FormhpShapeMismatch(
                        f"rank {r}: {what} {need} B exceeds the window budget {int(self.base.window_bytes)} B (senders {self.senders}, "
                        f"depth {self.base.buffer_depth}, stride {self.base.stride_rows} rows)")

    # -- ranks ------------------------------------------------------------------------------------------------------------------------------
    @property
    def owners(self) -> Tuple[int, ...]:
        if self.owner_ranks is not None:
            return tuple(sorted(int(r) for r in self.owner_ranks))
        return tuple(sorted((self.base.host_rank, *self.base.peers)))

    def foreign_senders(self, owner: int) -> Tuple[int, ...]:
        """The senders that write into ``owner``'s window, ascending (block order)."""
        self._owner(owner)
        return tuple(s for s in sorted(self.senders) if s != owner)

    def seats_of(self, sender: int) -> Tuple[int, ...]:
        """The owners ``sender`` puts rows to (every owner but itself), ascending = its seat order and summing order."""
        self._sender(sender)
        return tuple(o for o in self.owners if o != sender)

    def seat_of(self, sender: int, owner: int) -> int:
        seats = self.seats_of(sender)
        if owner not in seats:
            raise FormhpShapeMismatch(f"{owner} is not a seat of sender {sender} (seats {seats})")
        return seats.index(owner)

    def _owner(self, r: int) -> None:
        if r not in self.owners:
            raise FormhpShapeMismatch(f"{r} owns no experts (owners {self.owners})")

    def _sender(self, r: int) -> None:
        if r not in self.senders:
            raise FormhpShapeMismatch(f"{r} is not a sender (senders {self.senders})")

    # -- sizes (the base's) -----------------------------------------------------------------------------------------------------------------
    @property
    def depth(self) -> int:
        return int(self.base.buffer_depth)

    @property
    def block_flag_bytes(self) -> int:
        """One sender block's flags in an owner window = today's ``peer_flag_bytes``."""
        return int(self.base.peer_flag_bytes)

    @property
    def block_bytes(self) -> int:
        """One sender block in an owner window = today's ``required_peer_window_bytes``."""
        return int(self.base.required_peer_window_bytes)

    # -- owner window -----------------------------------------------------------------------------------------------------------------------
    def _block(self, owner: int, sender: int) -> int:
        fs = self.foreign_senders(owner)
        if sender not in fs:
            raise FormhpShapeMismatch(f"sender {sender} does not write into owner {owner} (foreign senders {fs})")
        return fs.index(sender) * self.block_bytes

    def required_owner_window_bytes(self, owner: int) -> int:
        return len(self.foreign_senders(owner)) * self.block_bytes

    def owner_req_arrive_flag(self, owner: int, sender: int, slot: int) -> int:
        return self._block(owner, sender) + self.base.peer_req_arrive_flag(slot)

    def owner_part_consumed_flag(self, owner: int, sender: int, slot: int) -> int:
        return self._block(owner, sender) + self.base.peer_part_consumed_flag(slot)

    def owner_req_slot(self, owner: int, sender: int, slot: int) -> int:
        return self._block(owner, sender) + self.base.peer_req_slot(slot)

    # -- sender inbox -----------------------------------------------------------------------------------------------------------------------
    def _n_seats(self, sender: int) -> int:
        return len(self.seats_of(sender))

    def sender_flag_bytes(self, sender: int) -> int:
        D = self.depth
        return _align_slot(4 * D + 4 * self._n_seats(sender) * D)

    def required_sender_window_bytes(self, sender: int) -> int:
        return self.sender_flag_bytes(sender) + self._n_seats(sender) * self.depth * int(self.base.part_chunk_bytes)

    def sender_req_consumed_flag(self, sender: int, slot: int) -> int:
        self._sender(sender)
        return 4 * int(slot)

    def sender_part_arrive_flag(self, sender: int, owner: int, slot: int) -> int:
        return 4 * self.depth + 4 * (self.seat_of(sender, owner) * self.depth + int(slot))

    def sender_part_slot(self, sender: int, owner: int, slot: int) -> int:
        j = self.seat_of(sender, owner) * self.depth + int(slot)
        return self.sender_flag_bytes(sender) + j * int(self.base.part_chunk_bytes)

    # -- counters ---------------------------------------------------------------------------------------------------------------------------
    def seq_use(self, window_seq: int, chunk_k: int) -> int:
        """Per-slot use counter of chunk ``chunk_k`` in the sender's ``window_seq``-th window (monotone per sender, 0-based). Strictly increasing
        per physical slot across windows (window w owns ``[w*U + 1, w*U + U]``), the same rule as ``slot_use`` -- which is
        ``seq_use(round * layers_per_round + layer, chunk_k)``."""
        U = int(self.base.max_uses_per_window)
        in_window = int(chunk_k) // self.depth
        if in_window >= U:
            raise FormhpShapeMismatch(
                f"chunk {chunk_k} needs use {in_window + 1} of its window but max_uses_per_window is {U} (buffer_depth {self.depth})")
        if int(window_seq) < 0:
            raise FormhpShapeMismatch(f"window_seq must be >= 0, got {window_seq}")
        return int(window_seq) * U + in_window + 1

    def slot_of(self, chunk_k: int) -> int:
        return int(chunk_k) % self.depth

    # -- maps for external partners (the V100 peer process reads these as data) --------------------------------------------------------------
    def owner_window_map(self, owner: int) -> Dict[str, Any]:
        D = self.depth
        return {"owner": owner, "depth": D, "block_bytes": self.block_bytes, "required_bytes": self.required_owner_window_bytes(owner),
                "req_chunk_bytes": int(self.base.req_chunk_bytes),
                "senders": [{"sender": s, "base": self._block(owner, s),
                             "req_arrive_flags": [self.owner_req_arrive_flag(owner, s, k) for k in range(D)],
                             "part_consumed_flags": [self.owner_part_consumed_flag(owner, s, k) for k in range(D)],
                             "req_slots": [self.owner_req_slot(owner, s, k) for k in range(D)]} for s in self.foreign_senders(owner)]}

    def sender_window_map(self, sender: int) -> Dict[str, Any]:
        D = self.depth
        return {"sender": sender, "depth": D, "flag_bytes": self.sender_flag_bytes(sender),
                "required_bytes": self.required_sender_window_bytes(sender), "part_chunk_bytes": int(self.base.part_chunk_bytes),
                "req_consumed_flags": [self.sender_req_consumed_flag(sender, k) for k in range(D)],
                "seats": [{"seat": i, "rank": o, "part_arrive_flags": [self.sender_part_arrive_flag(sender, o, k) for k in range(D)],
                           "part_slots": [self.sender_part_slot(sender, o, k) for k in range(D)]} for i, o in enumerate(self.seats_of(sender))]}

    def footprint(self) -> Dict[int, int]:
        """Bytes per rank (owner window + sender inbox): what the stage runner's regions take on every card (the planner's exchange term)."""
        return {r: self.required_owner_window_bytes(r) + (self.required_sender_window_bytes(r) if r in self.senders else 0) for r in self.owners}


def single_sender(base: FormhpExchangeGeometry) -> MultiSenderGeometry:
    """Today's form: the host is the only sender."""
    return MultiSenderGeometry(base=base, senders=(int(base.host_rank),))
