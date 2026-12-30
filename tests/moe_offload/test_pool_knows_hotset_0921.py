"""The device pool must know WHICH experts are resident.

fnFL2w22: "IndexError: index 370 is out of bounds for dimension 0 with
size 32" -- size 32 is the SCRATCH pool. Since then the residents are the
hotset ids (among others 320..369), but the planner continued to
assume `resident == [0, R) at slot==id` (expert_offload.py:524) and pushed
a resident expert into the scratch.

The planner has the right branch ("Hot residency: resident == frozen id
set at its assigned slot") -- it just never got the set.
"""

from flliper.srt.layers.moe.expert_offload import ExpertResidencyPlanner


def test_static_without_ids_unchanged():
    p = ExpertResidencyPlanner(num_local_experts=512, resident_count=188, scratch=32)
    hot, cold = p.split_needed(list(range(180, 200)))
    assert hot == list(range(180, 188)) and cold == list(range(188, 200))


def test_with_hotset_ids_count_not_first_r():
    """Id 370 is resident although it lies far above resident_count --
    exactly the case where w22 died."""
    ids = frozenset(list(range(0, 92)) + list(range(183, 229)) + list(range(320, 370)))
    p = ExpertResidencyPlanner(
        num_local_experts=512, resident_count=188, scratch=32, resident_ids=ids
    )
    hot, cold = p.split_needed([5, 200, 250, 369, 370, 400])
    assert 369 in hot, "369 is in the hotset and is resident"
    assert 5 in hot and 200 in hot, "200 liegt in 183..228, also resident"
    assert 250 in cold and 370 in cold and 400 in cold


def test_no_resident_lands_in_scratch():
    """The property that the IndexError violated: what is resident
    NEVER goes into scratch -- no matter how big its id is."""
    ids = frozenset({0, 91, 183, 369})
    p = ExpertResidencyPlanner(
        num_local_experts=512, resident_count=4, scratch=8, resident_ids=ids
    )
    hot, cold = p.split_needed(sorted(ids) + [1, 2, 500])
    assert set(hot) == ids
    assert not (set(cold) & ids)
