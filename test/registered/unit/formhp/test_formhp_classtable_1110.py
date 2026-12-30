# SPDX-License-Identifier: Apache-2.0
"""formhp-peertier-1110 step 1 (decision 10.11.): the order class per CARD by speed -- ``STATIC_CLASS`` as a sentinel above every real class, ``tier_class_table(ranks=)``
from the PEER_CARDS link rates (5090 0, 3080a = 3080b 1, v100a 2, v100b 3, CPU 4), the class helpers, ``plan_tiered_swaps`` over the adjacent pairs. CPU only.
Mutant "all peers one class" (ranks ignored) is red."""

from __future__ import annotations

import os

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_topology as topo
from flliper.srt.layers.moe import expert_heat_migration as ehm

S = ehm.STATIC_CLASS
CARDS = (topo.PeerCard(name="3080a", link_gbs=20.45), topo.PeerCard(name="3080b", link_gbs=20.45),
         topo.PeerCard(name="v100a", kernel=topo.KERNEL_SM70_NVFP4_FP16, link_gbs=11.1), topo.PeerCard(name="v100b", kernel=topo.KERNEL_SM70_NVFP4_FP16, link_gbs=3.3))


def test_static_class_is_a_sentinel_above_every_real_class():
    assert S > max(ehm.tier_class_table(4, (), ranks=(0, 0, 1, 2)))
    assert S not in ehm.tier_class_table(4, (), ranks=(0, 0, 1, 2))
    assert ehm.tier_class_table(4, (2, 3)) == (0, 1, 1, 2, S, S)


def test_dense_ranks_and_the_cards_of_boot_7xc4d():
    same = topo.SAME_LINK
    assert ehm.dense_ranks([1 / 20.45, 1 / 20.45, 1 / 11.1, 1 / 3.3], same) == (0, 0, 1, 2)
    assert ehm.dense_ranks([1 / 20.45, 1 / 18.1, 1 / 11.1], same) == (0, 0, 1)    # 13 % apart: one pool
    assert ehm.dense_ranks([1 / 20.45, 1 / 17.0, 1 / 11.1], same) == (0, 1, 2)    # 20 % apart: two
    assert ehm.dense_ranks([1 / 20.45, 0.0, 1 / 11.1], same) == (0, 0, 0)         # one unknown rate: counted as equal, no order is read
    assert topo.partner_speed_ranks(CARDS) == (0, 0, 1, 2)
    assert topo.partner_speed_ranks(CARDS, static_seats=(3,)) == (0, 0, 1, 0)      # the static seat is not ranked
    # another boot: the order follows the rates, not the seat numbers
    assert topo.partner_speed_ranks((topo.PeerCard(link_gbs=3.3), topo.PeerCard(link_gbs=20.0), topo.PeerCard(link_gbs=11.1))) == (2, 0, 1)


def test_two_v100s_on_equal_links_are_one_class_whatever_they_are_called():
    import dataclasses

    from flliper.srt.layers.moe import formhp_heat_order as HO

    def with_links(a, b):
        return (*CARDS[:2], dataclasses.replace(CARDS[2], link_gbs=a), dataclasses.replace(CARDS[3], link_gbs=b))

    for a, b, ranks in ((13.3, 13.1, (0, 0, 1, 1)), (12.0, 13.3, (0, 0, 1, 1)), (13.3, 3.3, (0, 0, 1, 2)), (3.3, 13.3, (0, 0, 2, 1))):
        assert topo.partner_speed_ranks(with_links(a, b)) == ranks
        got = HO.v100_ranks(type("Ex", (), {"peer_link_gbs": {4: a, 5: b}})(), [4, 5])           # the exchange reads the same order from the same value
        assert (got[4], got[5]) == (ranks[2] - 1, ranks[3] - 1)


def test_the_five_class_table_from_the_cards_rank():
    tc = ehm.tier_class_table(4, (), ranks=topo.partner_speed_ranks(CARDS))
    assert tc == (0, 1, 1, 4, 2, 3)                      # host, 3080a, 3080b, CPU, v100a, v100b
    assert ehm.cpu_class(tc) == 4 and ehm.peer_classes(tc) == (1, 2, 3)
    assert ehm.neighbor_class_pairs(tc) == ((0, 1), (1, 2), (2, 3), (3, 4))


def test_v2_table_and_equal_ranks_are_the_table_as_before():
    assert ehm.tier_class_table(2) == ehm.tier_class_table(2, (), ranks=(0, 0)) == ehm.DEFAULT_TIER_CLASS == (0, 1, 1, 2)
    assert ehm.tier_class_table(4, (), ranks=(0, 0, 0, 0)) == ehm.tier_class_table(4) == (0, 1, 1, 2, 1, 1)
    assert ehm.neighbor_class_pairs(ehm.DEFAULT_TIER_CLASS) == ((0, 1), (1, 2))
    assert ehm.neighbor_class_pairs(ehm.tier_class_table(4)) == ((0, 1), (1, 2))


def test_a_static_seat_leaves_the_ranking_and_keeps_the_sentinel():
    rk = topo.partner_speed_ranks(CARDS, static_seats=(3,))
    tc = ehm.tier_class_table(4, (3,), ranks=rk)
    assert tc == (0, 1, 1, 3, 2, S)                      # v100b static: the live classes are 1 (3080s), 2 (v100a); CPU 3
    assert ehm.peer_classes(tc) == (1, 2) and ehm.neighbor_class_pairs(tc) == ((0, 1), (1, 2), (2, 3))


def test_plan_tiered_swaps_over_adjacent_pairs_exchanges_the_v100b_hot_expert_with_the_v100a_cold_one():
    tc = ehm.tier_class_table(4, (), ranks=(0, 0, 1, 2))
    # experts 0-3 host(0), 4-5 3080a(1), 6-7 3080b(2), 8-9 v100a(4), 10-11 v100b(5), 12-15 CPU(3)
    tier_of = [0] * 4 + [1] * 2 + [2] * 2 + [4] * 2 + [5] * 2 + [3] * 4
    heat = {e: 40.0 - e for e in range(4)}
    heat.update({4: 20.0, 5: 19.0, 6: 18.0, 7: 17.0, 8: 10.0, 9: 9.0, 10: 100.0, 11: 5.0, 12: 1.0, 13: 1.0, 14: 1.0, 15: 1.0})
    sw = ehm.plan_tiered_swaps(heat, tier_of, tier_class=tc, class_pairs=ehm.neighbor_class_pairs(tc), hysteresis=0.25, min_gain=2.0, max_swaps=4)
    x = [x for x in sw if x.promote == 10][0]
    assert (x.promote_from, x.demote_from) == (5, 4)     # v100b -> v100a: one boundary, no class skipped
    # with every peer in ONE class (the mutant) the same call plans no v100b <-> v100a exchange at all
    one = ehm.tier_class_table(4)
    sw1 = ehm.plan_tiered_swaps(heat, tier_of, tier_class=one, class_pairs=ehm.neighbor_class_pairs(one), hysteresis=0.25, min_gain=2.0, max_swaps=4)
    assert not any({x.promote_from, x.demote_from} == {4, 5} for x in sw1)


def test_mutant_all_peers_one_class_is_red():
    """the old table: ranks ignored -- the check the real test makes (peers in three classes) fails"""
    mutant = ehm.tier_class_table(4, ())
    with pytest.raises(AssertionError):
        assert mutant == ehm.tier_class_table(4, (), ranks=topo.partner_speed_ranks(CARDS))
