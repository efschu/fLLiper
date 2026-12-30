"""#91 Building block 2: the store slots as SWAP, not as computation.



And this is exactly where today's computation fails. ``slot_base_for_rank``
derives the slot of an expert STATICALLY from ``--rank-moe-ratio`` and
``--rank-moe-resident-fraction``. That is only correct as long as the
residency set is FIXED -- it is not: the device pool evicts by
LRU, so who sits on the card and who does not keeps changing continuously.

The consequence in the shared store (one file per layer/attribute for BOTH
rank groups): P computes for id 200 a different slot than D, and whoever
writes second hits the rows of the first. Measured fnFL2w16: the
file stayed at 512 slots, because the pool did not run at all for P (#90) -- with
a running pool and unequal mapping it would have become data loss.

THE REVERSAL that resolves this: the slot does not belong to the expert,
but gets ASSIGNED. When X goes hot, X frees its slot; when Y goes cold,
Y gets exactly this slot. The number of slots is then the number of
simultaneously cold ones -- never more, no matter how often swapping occurs. That is the
line that already stands as intent in ``expert_store``:

    "at any point in time R of N experts sit on the cards, the
     store never requires more than N-R slots -- even if other experts
     constantly stand in them"

This file holds only the bookkeeping. It knows neither tensors nor
CUDA: ``assign`` gives a slot, ``release`` takes it back, ``swap``
does both in one step, so that between the steps there is never a state
in which both experts appear to have the same slot.
"""

from __future__ import annotations

import heapq
from typing import Dict, Iterable, List, Optional


class SlotExhausted(RuntimeError):
    """No free slot -- and that is an ERROR, not a warning.

    An expert without a slot would be a silent loss of its row. The
    caller must increase the number of slots or keep more resident;
    both are a decision that no one may make for it here.
    """


class SlotLedger:
    """Which global expert currently resides in which store slot.

    ``capacity`` is the number of slots in the file. It follows from the
    number of simultaneously cold ones, not from the number of experts.
    """

    __slots__ = ("_capacity", "_by_expert", "_by_slot", "_free")

    def __init__(self, capacity: int, *, occupied: Optional[Dict[int, int]] = None):
        cap = int(capacity)
        if cap <= 0:
            raise ValueError(f"capacity must be positive, not {capacity}")
        self._capacity = cap
        self._by_expert: Dict[int, int] = {}
        self._by_slot: Dict[int, int] = {}
        # A MIN-HEAP, not a list: the assignment always takes the
        # SMALLEST free slot, so that a freshly created file from the front
        # is filled and the back pages stay untouched -- to
        # tmpfs cost nothing then. With a list `pop()` would be the
        # last freed one, and `swap` would not be distinguishable from release+assign
        # distinguish (measured: the mutant survived).
        self._free: List[int] = list(range(cap))
        heapq.heapify(self._free)
        for expert, slot in (occupied or {}).items():
            self._take(int(expert), int(slot))

    # -- Lesen ---------------------------------------------------------
    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def free_count(self) -> int:
        return len(self._free)

    def slot_of(self, expert: int) -> Optional[int]:
        """The slot of this expert, or ``None`` if it lies on the card."""
        return self._by_expert.get(int(expert))

    def expert_at(self, slot: int) -> Optional[int]:
        return self._by_slot.get(int(slot))

    def as_map(self) -> Dict[int, int]:
        """The occupancy as ``{globale Id: Platz}`` -- for the handover
        across the flip. A copy, so that nobody accidentally overwrites the
        bookkeeping from outside."""
        return dict(self._by_expert)

    # -- Schreiben -----------------------------------------------------
    def _take(self, expert: int, slot: int) -> None:
        if not (0 <= slot < self._capacity):
            raise ValueError(f"Slot {slot} lies outside 0..{self._capacity-1}")
        occupied_rows = self._by_slot.get(slot)
        if occupied_rows is not None and occupied_rows != expert:
            raise ValueError(
                f"Slot {slot} already belongs to expert {occupied_rows}, not {expert}"
            )
        if slot in self._free:
            self._free.remove(slot)
            heapq.heapify(self._free)
        self._by_expert[expert] = slot
        self._by_slot[slot] = expert

    def assign(self, expert: int) -> int:
        """A slot for an expert that has gone cold. Idempotent."""
        expert = int(expert)
        present = self._by_expert.get(expert)
        if present is not None:
            return present
        if not self._free:
            raise SlotExhausted(
                f"all {self._capacity} slots occupied, Expert {expert} would get none"
            )
        slot = heapq.heappop(self._free)
        self._by_expert[expert] = slot
        self._by_slot[slot] = expert
        return slot

    def release(self, expert: int) -> Optional[int]:
        """Free the slot of an expert that has become hot."""
        expert = int(expert)
        slot = self._by_expert.pop(expert, None)
        if slot is None:
            return None
        self._by_slot.pop(slot, None)
        heapq.heappush(self._free, slot)
        return slot

    def swap(self, hot: int, cold_ids: int) -> int:
        """THE SWAP: ``heiss`` moves onto the card, ``kalt`` into its slot.

        In ONE step, not as release+assign: in between there would be a
        moment in which the slot looks free and a third caller
        could get it. And it is cheaper than both separately -- the
        slot moves straight on, without going through the free list.
        """
        hot, cold_ids = int(hot), int(cold_ids)
        if hot == cold_ids:
            raise ValueError("Swap with itself is no swap")
        slot = self._by_expert.pop(hot, None)
        if slot is None:
            # The hot one had no slot at all (already lay on the card).
            # Then it is not a swap, but a normal assignment.
            return self.assign(cold_ids)
        self._by_slot.pop(slot, None)
        alt = self._by_expert.pop(cold_ids, None)
        if alt is not None:
            # The cold one already had one -- it gives it back.
            self._by_slot.pop(alt, None)
            heapq.heappush(self._free, alt)
        self._by_expert[cold_ids] = slot
        self._by_slot[slot] = cold_ids
        return slot

    def assign_many(self, experts: Iterable[int]) -> Dict[int, int]:
        """Several at once, in ascending id order.

        The order is fixed, so that two processes that start with
        the same empty board and the same set compute the same
        occupancy -- without talking to each other.
        """
        return {e: self.assign(e) for e in sorted({int(x) for x in experts})}


def ledger_for_cold_set(cold: Iterable[int], capacity: Optional[int] = None) -> SlotLedger:
    """A board for a known set of cold experts.

    Without ``capacity`` exactly as large as the set -- that is the
    lower bound from slots only for what is NOT on
    a card.
    """
    ids = sorted({int(x) for x in cold})
    board = SlotLedger(capacity if capacity is not None else max(1, len(ids)))
    board.assign_many(ids)
    return board
