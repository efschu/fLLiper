"""formhp-pf2b-runner-1108 S1f part 1: the place swap of a stage episode (formhp_pf2b_swap.plan_swap).

* a swapping card hands its COLDEST experts (fewest selections) until its need is covered; nothing else changes owner;
* the moved experts are owned by the host in the episode table; the table after the episode is today's (a copy, never an alias);
* the host's room bounds the total (refused by name); a card that owns too few experts, or the host itself, is refused;
* the heat share of the moved experts is the host's extra owner work (small for cold experts): the host rate grows by exactly that share.
"""

from __future__ import annotations

import numpy as np
import pytest

from flliper.srt import formhp_pf2b_swap as W
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _tables(L=48, E=512, seed=3):
    rng = np.random.default_rng(seed)
    owner = rng.choice([0, 1, 2, 3, 4], size=(L, E), p=[0.21, 0.28, 0.28, 0.17, 0.06])
    heat = rng.zipf(1.6, size=(L, E)).astype(np.float64)
    return owner, heat


def test_coldest_experts_move_to_the_host_and_nothing_else():
    owner, heat = _tables()
    p = W.plan_swap(owner, heat, {1: 3300.0, 2: 3100.0}, host=0, host_room_mib=7000.0)
    for card in (1, 2):
        ls, es = np.nonzero(owner == card)
        k = len(p.moved[card])
        assert k == int(np.ceil({1: 3300.0, 2: 3100.0}[card] / W.EXPERT_MIB))
        moved_heat = max(heat[l, e] for l, e in p.moved[card])
        kept = [heat[l, e] for l, e in zip(ls, es) if (int(l), int(e)) not in set(p.moved[card])]
        assert moved_heat <= min(kept)                               # coldest first
        assert all(p.owner_episode[l, e] == 0 for l, e in p.moved[card])
    changed = np.argwhere(p.owner_episode != owner)
    assert len(changed) == sum(len(v) for v in p.moved.values())     # nothing else changed owner
    back = p.restore(owner)
    assert np.array_equal(back, owner) and back is not owner
    assert p.total_mib <= 7000.0 and all(0 < s < 0.1 for s in p.heat_share.values())


def test_refusals_name_the_reason():
    owner, heat = _tables()
    with pytest.raises(W.SwapRefused, match="host room"):
        W.plan_swap(owner, heat, {1: 4000.0, 2: 4000.0}, host=0, host_room_mib=7000.0)
    with pytest.raises(W.SwapRefused, match="host"):
        W.plan_swap(owner, heat, {0: 100.0}, host=0, host_room_mib=7000.0)
    small = np.zeros((2, 4), dtype=int)
    small[0, 0] = 1
    with pytest.raises(W.SwapRefused, match="owns 1"):
        W.plan_swap(small, np.ones((2, 4)), {1: 3 * W.EXPERT_MIB}, host=0, host_room_mib=1e9)


def test_host_rate_grows_by_the_moved_share():
    owner, heat = _tables()
    p = W.plan_swap(owner, heat, {1: 3000.0}, host=0, host_room_mib=7000.0)
    shares = {c: float(heat[owner == c].sum() / heat.sum()) for c in (1, 2, 3, 4)}
    r0 = 0.042
    r1 = W.host_rate_after_swap(r0, {}, p, shares)
    host_share = 1.0 - sum(shares.values())
    assert r1 == pytest.approx(r0 + r0 / host_share * p.heat_share[1])
