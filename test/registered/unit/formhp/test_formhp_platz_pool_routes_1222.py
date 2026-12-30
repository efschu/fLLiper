# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (CPU only): the placer's D per route, and equal partner stages as ONE pool.

3966f2b9c4 (the operation's arena base), DEC gate bs1 pass 2: "D=6033 (auf=2820 ab=3213) gruende={aufstieg-frei:0,tausch-voll:2820,
abstieg:3213,...} ... 0:5090[... d=+0] 1:p0[... d=+0] 2:p1[... d=+0]" -- every card at its Soll count, 6000 moves the exchange never made. _stages_of
ordered the two 3080s by link rate and, on the tie, by tier id; solve() filled p0 with the hotter experts and counted every p0 <-> p1 difference as a
move -- a move between two equal cards that the exchange has no path for (SWAP-SEC "peer<->peer=0") and that buys nothing. The line printed only
auf / ab, so the split was an estimate.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import types

import numpy as np
import pytest

from flliper.srt.layers.moe import formhp_placer as PL

HOST, P1, P2, CPU, V1 = 0, 1, 2, 3, 4
ROWS = {HOST: 3, P1: 3, P2: 3}                        # K = 2 a stage (one buffer row)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PLACER", raising=False)
    PL.reset_for_tests()
    yield
    PL.reset_for_tests()


def _stages(pooled: bool):
    pool = (1, 1) if pooled else (None, None)
    return (PL.Stage("5090", HOST, 0, pool=0 if pooled else None), PL.Stage("p0", P1, 1, pool=pool[0]), PL.Stage("p1", P2, 2, pool=pool[1]),
            PL.Stage("cpu", CPU, None))


def _solve(heat, tier, pooled):
    heat = np.atleast_2d(np.asarray(heat, np.float64))
    return PL.solve(PL.Snapshot(epoch=1, mode="decode", heat=heat, tier_of=np.asarray(tier).reshape(heat.shape), stages=_stages(pooled),
                                rows={t: np.full(1, v, np.int64) for t, v in ROWS.items()}, lent=np.zeros(1, np.int64), inflight={},
                                events=(("commit", 1),)))


# shape A: the 5090 holds the two hottest; p1 holds hotter experts than p0 -- the 3966f2b9c4 bulk (p0 / p1 ordered by tier id)
A_HEAT, A_TIER = [1000, 900, 10, 9, 100, 90], [HOST, HOST, P1, P1, P2, P2]
# shape B: two p0 experts belong on the 5090 -- a real exchange (5090 <-> partner)
B_HEAT, B_TIER = [10, 9, 1000, 900, 5, 4], [HOST, HOST, P1, P1, P2, P2]


def _wege(r):
    line = PL.format_line(r, 1)
    return line[line.index("wege={") + 6: line.index("}", line.index("wege={"))]


# ------------------------------------------------------------------------------------------------------------- (iii) D per route
def test_the_line_names_d_per_route():
    a, b = _solve(A_HEAT, A_TIER, False), _solve(B_HEAT, B_TIER, False)
    assert _wege(a) == "p0>p1:2,p1>p0:2"
    assert _wege(b) == "5090>p0:2,p0>5090:2"
    assert _wege(_solve([1, 1, 1, 1, 1, 1], [HOST, HOST, P1, P1, P2, P2], True)) == "-"


def test_mutant_auf_ab_alone_cannot_tell_the_partner_order_from_a_real_exchange():
    """MUTANT (the line before nemochonk-1222: auf / ab only): shape A (partner <-> partner, no path) and shape B (5090 <-> partner) read the same."""
    a, b = _solve(A_HEAT, A_TIER, False), _solve(B_HEAT, B_TIER, False)
    up = lambda r: (int(np.count_nonzero(r.d_to < r.d_from)), int(np.count_nonzero(r.d_to > r.d_from)))  # noqa: E731
    assert up(a) == up(b) == (2, 2) and _wege(a) != _wege(b)


# ------------------------------------------------------------------------------------------------------------- (i) equal stages = one pool
def test_equal_partner_stages_are_one_pool_without_an_order_between_them():
    r = _solve(A_HEAT, A_TIER, True)
    assert len(r.d_layer) == 0 and _wege(r) == "-"                    # the 3966f2b9c4 bulk is gone: p1's hotter experts stay on p1
    assert r.soll_count[:3] == r.ist_count[:3] == [2, 2, 2]


def test_mutant_the_tier_id_order_moves_experts_between_the_equal_cards():
    """MUTANT (the placer before nemochonk-1222: p0 before p1 by tier id): the same shape asks for four partner <-> partner moves."""
    r = _solve(A_HEAT, A_TIER, False)
    assert len(r.d_layer) == 4 and _wege(r) == "p0>p1:2,p1>p0:2"


def test_the_pool_keeps_the_real_exchange_with_the_5090():
    r = _solve(B_HEAT, B_TIER, True)
    assert _wege(r) == "5090>p0:2,p0>5090:2"                          # the hot p0 experts go up, the 5090's cold ones take p0's freed rows
    assert list(r.soll[0]) == [1, 1, 0, 0, 2, 2]


def test_a_pool_stage_keeps_its_sitters_up_to_its_rows_and_newcomers_take_the_free_rows():
    # e2 (p0) belongs on the 5090; the cold e1 leaves the 5090 and e5 leaves the CPU -- both land on the pool's FREE rows (p0 first, then p1); the p1
    # sitter e4 stays on p1 although it is hotter than what p0 keeps (no order between the equal cards)
    heat = [100, 1, 50, 40, 30, 1]
    tier = [HOST, HOST, P1, P1, P2, CPU]
    r = _solve(heat, tier, True)
    assert list(r.soll[0]) == [0, 1, 0, 1, 2, 2]
    assert _wege(r) == "5090>p0:1,cpu>p1:1,p0>5090:1"
    # the same shape with the tier-id order: e4 is pulled from p1 to p0 -- a partner <-> partner move
    assert "p1>p0:1" in _wege(_solve(heat, tier, False))


def test_the_stages_of_the_driver_pool_equal_links_and_split_a_slower_card(monkeypatch):
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    drv = types.SimpleNamespace(executor=types.SimpleNamespace(peer_link_gbs={P1: 25.0, P2: 25.6, V1: 11.0}))
    monkeypatch.setattr(SC, "_peer_tiers_obj", lambda d: (P1, P2, V1))
    monkeypatch.setattr(SC, "static_partner_tiers", lambda d: ())
    st = PL._stages_of(drv)
    by = {s.tier: s.pool for s in st}
    assert by[HOST] == 0 and by[P1] == by[P2] == 1 and by[V1] == 2 and st[-1].pool is None
    assert [g for g in PL._pools(st[:-1])] == [[0], [1, 2], [3]]
