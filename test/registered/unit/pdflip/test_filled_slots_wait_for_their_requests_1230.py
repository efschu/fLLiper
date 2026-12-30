# SPDX-License-Identifier: Apache-2.0
"""States that a change of phase has put into the last slots of the pool, until their requests come for them.

The slots are free. A request whose rows are still being read out of the store is looked at in every pass of the scheduler, and for each look a slot is drawn ahead and goes back to the end of the free list. After as many
looks as the pool has slots the filled ones had been given out as well, for nothing, and their conversations came out of the host's RAM although they lay on the card."""

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_pdflip_direct_handover as T  # noqa: E402
from flliper.srt.mem_cache.allocator.mamba import MambaSlotAllocator  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def passes(states, n, waiting, uses):
    """``n`` passes of the scheduler over a queue of ``waiting`` requests, ``uses`` of which take a slot and give it back."""
    for _ in range(n):
        states.alloc_group_begin(waiting)
        took = [states.alloc(1) for _ in range(uses)]
        states.alloc_group_end()
        for slot in took:
            states.free(slot)


@pytest.mark.parametrize("waiting, uses", [(1, 0), (2, 1), (T.SLOTS, 0)], ids=["one waits", "one of two takes a slot", "as many wait as there are slots"])
def test_a_state_waits_for_its_request_however_many_passes_go_by(tmp_path, monkeypatch, waiting, uses):
    """MUTANTS: what comes back stands behind the filled slots; slots are drawn ahead all the same."""
    rig = T.Rig(tmp_path, monkeypatch, T.THREE)
    wire, _why = rig.agree()
    rig.carry(wire)
    for d in rig.d:
        passes(d.states_of, 3 * T.SLOTS, waiting, uses)
    for rid, tail in (("a", None), ("b", None), ("c", 97)):
        rig.check(rid, rig.ask(rid, tail), tail)
    assert all(d.taker.count["arena"] == 0 for d in rig.d)


def test_they_are_given_out_when_nothing_else_is_left():
    s = MambaSlotAllocator(12, "cpu")
    s.watch(3)
    took = s.alloc(5)
    s.free(took[:2])
    assert s.free_slots.tolist() == [6, 7, 8, 9, 1, 2, 10, 11, 12] and s.available_size() == 9
    assert s.alloc(6).tolist() == [6, 7, 8, 9, 1, 2] and not bool(s.drawn[10:].any())
    assert s.alloc(3).tolist() == [10, 11, 12] and bool(s.drawn[10:].all()) and s.alloc(1) is None


@pytest.mark.parametrize("filled", [0, 2])
def test_with_nobody_to_wait_for_the_list_goes_round_as_ever(filled):
    s = MambaSlotAllocator(6, "cpu")
    s.watch(filled)
    if filled:
        s.drawn = None                                                             # (Taker._unwatch: the last of them has been taken)
    s.alloc_group_begin(2)
    assert s.alloc(1).tolist() == [1]
    s.alloc_group_end()
    assert s.free_slots.tolist() == [3, 4, 5, 6, 2]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
