# SPDX-License-Identifier: Apache-2.0
"""formhp-buffer-swap-1119 S1: the pure buffer-swap core -- chains that load in parallel into one buffer per card and switch atomically, the simulator's
invariants (one home, no double row, loads only into unoccupied unrouted rows, never over K after a switch, CPU 0 when the Soll has none) and convergence."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_buffer_swap as BS  # noqa: E402
from flliper.srt.layers.moe import formhp_place_exec as PX  # noqa: E402

H5090, R3080, V16, V4 = 0, 1, 2, 3
LINKS = {H5090: 40.0, R3080: 20.0, V16: 13.3, V4: 3.3}


def _full_layer(K, E, rng):
    """Every expert on a card, each card exactly full (K[c] experts, rows 0..K-1; row K = the buffer)."""
    ic = np.empty(E, np.int64)
    ir = np.empty(E, np.int64)
    perm = rng.permutation(E)
    i = 0
    for c, k in enumerate(K):
        for r in range(k):
            ic[perm[i]] = c
            ir[perm[i]] = r
            i += 1
    assert i == E
    return ic, ir


def test_a_three_card_cascade_is_ONE_group_and_ONE_switch():
    # one layer, 3 cards full (K=2 each): V100 expert 4 is the hottest -> 5090; the 5090's coldest (1) -> 3080; the 3080's coldest (2) -> V100
    ic = np.array([[H5090, H5090, R3080, R3080, V16, V16]])
    ir = np.array([[0, 1, 0, 1, 0, 1]])
    sc = np.array([[H5090, R3080, V16, R3080, H5090, V16]])
    cap = [[2], [2], [2], [0]]
    heat = np.array([[50.0, 1.0, 2.0, 30.0, 99.0, 3.0]])
    b = BS.plan_batch(ic, ir, sc, cap, heat=heat)
    assert len(b.groups) == 1 and len(b.groups[0].moves) == 3
    dst = {m.expert: (m.dst_card, m.dst_row) for m in b.groups[0].moves}
    assert dst == {4: (H5090, 2), 1: (R3080, 2), 2: (V16, 2)}         # each lands in its card's buffer row (row K = 2)
    r = BS.simulate(ic, ir, sc, cap, LINKS, heat=heat)
    assert r.batches == 1 and r.groups == 1 and r.rounds == 1          # ONE switch at the next round boundary


def test_a_cpu_expert_comes_up_through_a_free_place_and_a_full_card_needs_a_giver():
    # 5090 K=2 holds 1 (a free place): the CPU expert 2 lands directly
    ic = np.array([[H5090, R3080, BS.CPU]])
    ir = np.array([[0, 0, -1]])
    sc = np.array([[H5090, R3080, H5090]])
    r = BS.simulate(ic, ir, sc, [[2], [1], [0], [0]], LINKS, heat=np.array([[5.0, 4.0, 9.0]]))
    assert r.groups == 1 and r.loads == 1
    # all full and the CPU expert must come up: the 5090's coldest goes to the 3080 (free place) in the SAME group
    ic = np.array([[H5090, H5090, R3080, BS.CPU]])
    ir = np.array([[0, 1, 0, -1]])
    sc = np.array([[H5090, R3080, R3080, H5090]])
    b = BS.plan_batch(ic, ir, sc, [[2], [2], [0], [0]], heat=np.array([[9.0, 1.0, 5.0, 50.0]]))
    assert len(b.groups) == 1 and {m.expert for m in b.groups[0].moves} == {3, 1}


def test_a_layer_without_any_row_is_blocked_by_name():
    # 5090 full, nobody may give (the Soll keeps both), the CPU expert wants up: no closed chain
    ic = np.array([[H5090, H5090, BS.CPU]])
    ir = np.array([[0, 1, -1]])
    sc = np.array([[H5090, H5090, H5090]])      # an impossible Soll (3 on a K=2 card): the planner names it
    b = BS.plan_batch(ic, ir, sc, [[2], [0], [0], [0]])
    assert not b.groups and 0 in b.blocked and "no closed chain" in b.blocked[0]


@pytest.mark.parametrize("seed", range(12))
def test_random_resorts_converge_with_every_invariant(seed):
    rng = np.random.default_rng(seed)
    L, E = 4, 64
    K = [20, 16, 16, 12]                         # sum 64 = E: every card full, no CPU
    ic = np.empty((L, E), np.int64)
    ir = np.empty((L, E), np.int64)
    for l in range(L):
        ic[l], ir[l] = _full_layer(K, E, rng)
    heat = rng.gamma(0.6, 10.0, size=(L, E))
    cap = np.array([[k] * L for k in K])
    sc = PX.soll(heat, ic, cap, hyst=0.0, min_gain=0.0, z=0.0)
    r = BS.simulate(ic, ir, sc, cap, LINKS, heat=heat)
    assert r.t_done < 2.0
    # the hottest experts of every layer are on the 5090 at the end (the Soll's order)
    for l in range(L):
        top = set(np.argsort(-heat[l])[:K[0]].tolist())
        assert top == set(np.nonzero(sc[l] == H5090)[0].tolist())


@pytest.mark.parametrize("seed", range(6))
def test_a_prefill_hand_back_with_cpu_experts_and_free_places_converges_to_cpu_zero(seed):
    rng = np.random.default_rng(100 + seed)
    L, E = 3, 48
    K = [16, 12, 12, 8]                           # 48 places
    cap = np.array([[k] * L for k in K])
    ic = np.empty((L, E), np.int64)
    ir = np.empty((L, E), np.int64)
    for l in range(L):
        ic[l], ir[l] = _full_layer(K, E, rng)
        # the room lent 10 of the 5090's rows: their experts sit on the CPU, the rows are free again now (hand-back)
        lent = np.nonzero(ic[l] == H5090)[0][:10]
        ic[l, lent] = BS.CPU
        ir[l, lent] = -1
    heat = rng.gamma(0.6, 10.0, size=(L, E))
    sc = PX.soll(heat, ic, cap, hyst=0.0, min_gain=0.0, z=0.0)
    assert not np.count_nonzero(sc == BS.CPU)
    r = BS.simulate(ic, ir, sc, cap, LINKS, heat=heat)
    assert r.t_done < 1.5                          # the bound for the hand-back


def test_the_simulator_catches_a_load_into_a_home_row():
    ic = np.array([[H5090, R3080]])
    ir = np.array([[0, 0]])
    with pytest.raises(BS.SwapInvariantError):
        BS._check(ic, ir, np.array([[1], [1], [0], [0]]), {(H5090, 0): {0}}, False, "test")


def test_a_card_already_over_k_blocks_no_other_chain_and_may_only_give():
    """P2B67: the 5090's K shrank below what it holds (KV ahead) -> every chain of every layer was refused. Now: the other cards' chains go,
    the over-K card takes nothing net."""
    # 5090 K=1 holds 2 (over), 3080 K=2 holds 2, V100 K=2 holds 1 (a free place); the V100 expert 4 is hot and wants the 3080; the 3080's coldest goes to the V100
    ic = np.array([[H5090, H5090, R3080, R3080, V16]])
    ir = np.array([[0, 1, 0, 1, 0]])
    sc = np.array([[H5090, V16, R3080, V16, R3080]])
    b = BS.plan_batch(ic, ir, sc, [[1], [2], [2], [0]], heat=np.array([[9.0, 1.0, 5.0, 2.0, 8.0]]))
    assert b.groups and not b.blocked
    for g in b.groups:
        assert not any(m.dst_card == H5090 for m in g.moves)       # the over-K 5090 grows by nothing
    assert any(m.expert == 1 and m.dst_card == V16 for g in b.groups for m in g.moves) or any(m.expert == 4 for g in b.groups for m in g.moves)


def _fallback_layer():
    """5090 (K=2) full, 3080 (K=2) with ONE free place, V100 (K=2) full; expert 5 on the CPU is the hottest: Soll 5090, and the 5090's coldest (1) goes to the 3080."""
    ic = np.array([H5090, H5090, R3080, V16, V16, BS.CPU])
    ir = np.array([0, 1, 0, 0, 1, BS.NO_ROW])
    sc = np.array([H5090, R3080, R3080, V16, V16, H5090])
    heat = np.array([50.0, 1.0, 20.0, 5.0, 4.0, 99.0])
    return ic, ir, sc, heat, [2, 2, 2]


def test_a_cpu_expert_whose_soll_row_is_all_reserved_goes_to_the_fastest_card_with_a_free_place_now():
    """P2B79 under agent load: 363 experts on the CPU while every partner card had free places, ``blocked_why = card 0 has no unoccupied row (all rows reserved by loads in
    flight)`` on up to all 48 layers: a CPU expert whose Soll card has no row stayed on the CPU for ever. Now it goes -- as a one-move group, a free place needs no giver -- to the
    fastest card that has a free place, and the Soll brings it up when the rows are there."""
    ic, ir, sc, heat, cap = _fallback_layer()
    reserved = {H5090: {2}}                                   # the 5090's only unoccupied row (its buffer) is the target of a load in flight
    gs, why = BS.build_groups(0, ic, ir, sc, cap, heat, reserved=reserved, cpu_fallback=False)
    assert not any(m.expert == 5 for g in gs for m in g.moves), "without the fallback the CPU expert has no way off the CPU (its Soll card has no row)"
    gs, why = BS.build_groups(0, ic, ir, sc, cap, heat, reserved=reserved)
    cpu_moves = [(m.expert, m.src_card, m.dst_card, m.dst_row) for g in gs for m in g.moves if m.src_card == BS.CPU]
    assert len(cpu_moves) == 1 and cpu_moves[0][:3] == (5, BS.CPU, R3080) and cpu_moves[0][3] in (1, 2)
    g5 = next(g for g in gs if any(m.expert == 5 for m in g.moves))
    assert len(g5.moves) == 1, "a free place needs no giver: ONE move, one switch"


def test_no_fallback_when_no_card_has_a_free_place_or_the_expert_is_not_on_the_cpu():
    ic, ir, sc, heat, cap = _fallback_layer()
    full = [2, 1, 2]                                          # the 3080 is full now (K=1, holds expert 2): no free place anywhere
    gs, why = BS.build_groups(0, ic, ir, sc, full, heat, reserved={H5090: {2}})
    assert gs == [] and why is not None
    ic2, ir2 = ic.copy(), ir.copy()
    ic2[5], ir2[5] = V16, 2                                   # expert 5 sits on the V100 (its row 2), not on the CPU: the fallback is the CPU's rule only
    gs, _why = BS.build_groups(0, ic2, ir2, sc, cap, heat, reserved={H5090: {2}})
    assert all(m.src_card != BS.CPU for g in gs for m in g.moves) and not any(m.expert == 5 and m.dst_card == R3080 for g in gs for m in g.moves)


def test_cpu_first_a_soll_cpu_expert_takes_a_free_row_of_its_layer_on_a_partner_never_the_5090():
    """P2B80: experts sat on the CPU while the cards had free rows, and the executor's OWN Soll left them there (``cpu_dst_skipped``): a Soll-CPU expert is not 'pending', no chain was
    formed. Now it takes an unoccupied row of its layer on the fastest PARTNER card with a free place; the 5090 (``no_free_cards``) is never taken -- its rows are the KV's."""
    ic = np.array([H5090, H5090, R3080, R3080, V4, BS.CPU, BS.CPU])
    ir = np.array([0, 1, 0, 1, 0, BS.NO_ROW, BS.NO_ROW])
    sc = ic.copy()                                              # the Soll leaves BOTH on the CPU (capacity as the executor counts it)
    heat = np.array([9.0, 8.0, 7.0, 6.0, 1.0, 5.0, 2.0])
    cap = [3, 2, 0, 3]                                          # K: 5090 3 (one free place), 3080 2 (full), V16 0, V4 3 (two free places)
    gs, why = BS.build_groups(0, ic, ir, sc, cap, heat, no_free_cards=(H5090,))
    moved = {m.expert: m.dst_card for g in gs for m in g.moves}
    assert moved == {5: V4, 6: V4}, "both CPU experts go to the V100 x4 (free places), hottest first, never to the 5090 although it has a free place"
    assert all(g.fallback for g in gs) and why is None
    gs, _ = BS.build_groups(0, ic, ir, sc, cap, heat, no_free_cards=(H5090,), cpu_fallback=False)
    assert gs == [], "with the rule off nothing moves (the old behaviour)"
    full = [3, 2, 0, 2]                                         # the V4 (K=2, holds expert 4) has ONE free place: only the hottest CPU expert comes
    gs, _ = BS.build_groups(0, ic, ir, sc, full, heat, no_free_cards=(H5090,))
    assert {m.expert for g in gs for m in g.moves} == {5}
