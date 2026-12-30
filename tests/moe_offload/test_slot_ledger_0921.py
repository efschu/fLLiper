"""Building block 2: the store slot is ASSIGNED, not computed.


The property that matters: the number of slots stays the number
of simultaneously cold ones -- no matter how often it is swapped.
"""

import pytest

from flliper.srt.layers.moe.slot_ledger import (
    SlotExhausted,
    SlotLedger,
    ledger_for_cold_set,
)


def test_slots_only_for_cold_ones():
    """Slots for what is NOT on a card."""
    board = ledger_for_cold_set(range(154, 512))  # P bei fraction 0.30
    assert board.capacity == 358
    assert board.free_count == 0
    assert board.slot_of(154) == 0 and board.slot_of(511) == 357


def test_swap_keeps_slot_count_constant():
    """THIS is the core: 1000 switches, and no slot gets added."""
    board = ledger_for_cold_set(range(100, 200))  # 100 Kalte
    hot, cold_ids = 100, 50
    for i in range(1000):
        slot = board.swap(hot, cold_ids)
        assert board.slot_of(cold_ids) == slot
        assert board.slot_of(hot) is None, "the hot one is now on the card"
        hot, cold_ids = cold_ids, hot
    assert board.capacity == 100
    assert len(board.as_map()) == 100


def test_swap_gives_exactly_the_hot_ones_slot():
    board = ledger_for_cold_set([7, 8, 9])
    alt = board.slot_of(8)
    assert board.swap(8, 42) == alt
    assert board.slot_of(42) == alt
    assert board.expert_at(alt) == 42
    assert board.slot_of(8) is None


def test_swap_when_hot_one_had_no_slot():
    """If it was already on the card, it is not a swap but an assignment."""
    board = SlotLedger(4)
    slot = board.swap(99, 5)  # 99 was never in the store
    assert board.slot_of(5) == slot
    assert board.free_count == 3


def test_cold_with_own_slot_returns_it():
    board = ledger_for_cold_set([1, 2, 3])
    assert board.free_count == 0
    board.swap(1, 2)  # 2 already had one -- that one becomes free
    assert board.free_count == 1
    assert len(board.as_map()) == 2


def test_full_table_refuses_instead_of_losing_silently():
    """An expert without a slot would be the silent loss of its row."""
    board = ledger_for_cold_set([1, 2])
    with pytest.raises(SlotExhausted):
        board.assign(3)


def test_assign_ist_idempotent():
    board = SlotLedger(8)
    assert board.assign(5) == board.assign(5)
    assert board.free_count == 7


def test_release_really_frees_the_slot():
    board = ledger_for_cold_set([4, 5])
    slot = board.release(4)
    assert slot is not None and board.free_count == 1
    assert board.assign(6) == slot, "the free slot is reused"


def test_release_of_unknown_is_not_an_error():
    assert SlotLedger(2).release(77) is None


def test_two_processes_compute_same_occupancy():
    """Without consultation: same set, same board size -> same slots.
    That is exactly what the shared store requires (building block 1)."""
    cold_ids = [9, 3, 7, 1]
    a = SlotLedger(4).assign_many(cold_ids)
    b = SlotLedger(4).assign_many(reversed(cold_ids))
    assert a == b


def test_handover_across_the_flip():
    """The occupancy must survive the group change (building block 3)."""
    p = ledger_for_cold_set([10, 20, 30])
    d = SlotLedger(p.capacity, occupied=p.as_map())
    assert d.as_map() == p.as_map()
    assert d.free_count == 0
    d.swap(20, 40)
    assert d.slot_of(40) == p.slot_of(20)


def test_capacity_must_be_positive():
    with pytest.raises(ValueError):
        SlotLedger(0)


def test_double_assignment_is_refused():
    with pytest.raises(ValueError):
        SlotLedger(4, occupied={1: 0, 2: 0})


def test_slot_outside_the_table_is_refused():
    with pytest.raises(ValueError):
        SlotLedger(4, occupied={1: 9})


def test_swap_with_itself_is_none():
    with pytest.raises(ValueError):
        ledger_for_cold_set([1, 2]).swap(1, 1)


def test_swap_does_not_use_the_free_list():
    """The slot moves on DIRECTLY. If it went through the free list,
    the cold one would get the smallest free slot instead of exactly the hot
    one's slot -- and a third caller could take it away in between."""
    board = SlotLedger(6, occupied={7: 3, 8: 4, 9: 5})
    assert board.free_count == 3          # 0, 1, 2 are free and SMALLER
    alt = board.slot_of(8)
    assert board.swap(8, 42) == alt == 4
    assert board.slot_of(42) == 4, "via the free list it would have been slot 0"


def test_assign_takes_smallest_free_slot():
    """A freshly created file is filled from the front; the back
    pages stay untouched and cost nothing on tmpfs."""
    board = SlotLedger(4)
    board.assign(100)
    board.assign(200)
    board.release(100)
    assert board.assign(300) == 0, "slot 0 became free and is the smallest"
