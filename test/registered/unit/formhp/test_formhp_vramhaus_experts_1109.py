# SPDX-License-Identifier: Apache-2.0
"""formhp-overbook-1109 (CPU only): the household's ``experts`` owner stays physical: 0 <= experts <= card - floor - pass - pool in every published snapshot.

Evidence (reading of 7xb4 ``boot_weg2_dkrnfnvfp4bbar1sw311092044_aeb82714d6_1109_204500.D.log``, 6 lines with a NEGATIVE expert stand; 7xb2 up to 34204 MiB on a 32607 MiB card):
  ``pass_start need=12122 vorher={room:114,experts:12016} nachher={room:12310,experts:-180} grant room 114->12310 (+12196) ... grund=room ceiling 12310 MiB``
  ``pass_start need=2481 vorher={room:718,experts:1488} nachher={room:3552,experts:-1346} grant room 718->3552 (+2834) ... slots 3 grund=fits``
  7xb2 ``pass_end vorher={room:2045,pool:2274,experts:9731,pass:3448} nachher={pool:2274,experts:13820}`` -- the pass start had moved 2045 MiB of the room to the experts already
Two causes, both in ``formhp_vram_haus``: (1) the lend is rounded up to whole slots / the room ceiling, past the rows there are (a room is lent OUT OF the mapped expert rows: room +
experts is all there is to lend); (2) the pass end credited the consumer's room (the 4089 it still held), not the room the mirror lent (the 2045 left after the surplus went back).
Pinned: the grant is cut to room + experts (whole slots down, named, counted); the pass end credits the mirror's room; ``clamp_experts`` is the counted net (never silent); a random
walk of pass starts / pass ends / decode breaks never publishes an experts figure outside [0, card - floor - pass - pool].
"""
from __future__ import annotations

import random

import pytest

from flliper.srt import formhp_vram_haus as H

TOTAL, FLOOR = 32607.0, 400.0


@pytest.fixture(autouse=True)
def _clean():
    H.reset_for_tests()
    H._LOG.keep_lines = 400
    H._LOG.lines.clear()
    yield
    H.reset_for_tests()


def _acct(room, experts, *, slot, ceiling, free, pass_=0.0, pool=0.0):
    h = H.arm(0, TOTAL, plan_line_mib=1024.0, hard_floor_mib=FLOOR)
    owners = {H.ROOM: room, H.EXPERTS: experts}
    if pass_:
        owners[H.PASS] = pass_
    if pool:
        owners[H.POOL] = pool
    h.measure(free_mib=free, owners=owners, slot_mib=slot, room_ceiling_mib=ceiling, move_mib=2.6, src={"frei": "test"})
    return h


def _inside(h):
    s = h.snapshot
    e = s.owners.get(H.EXPERTS)
    if e is None:
        return True
    return 0.0 <= e <= max(0.0, TOTAL - FLOOR - s.owners.get(H.PASS, 0.0) - s.owners.get(H.POOL, 0.0)) + 1e-6


def test_7xb4_2049_the_room_ceiling_does_not_lend_past_the_mapped_rows():
    h = _acct(114.0, 12016.0, slot=126.6, ceiling=12310.0, free=1024.0)
    g = h.pass_start(H.Ask("chunk-room", 12122.0))
    s = h.snapshot
    assert g.room_target_mib <= 114.0 + 12016.0 + 1e-6
    assert s.owners[H.EXPERTS] >= 0.0 and s.owners[H.ROOM] <= 114.0 + 12016.0 + 1e-6
    assert "the lend cannot exceed room 114 + experts = 12130 MiB" in g.reason
    assert h.counters.get("lend_capped_by_experts") == 1


def test_7xb4_2101_the_slot_rounding_does_not_lend_past_the_mapped_rows():
    h = _acct(718.0, 1488.0, slot=944.67, ceiling=0.0, free=1353.0)
    g = h.pass_start(H.Ask("chunk-room", 2481.0))
    s = h.snapshot
    assert s.owners[H.EXPERTS] >= 0.0 and s.owners[H.ROOM] <= 718.0 + 1488.0 + 1e-6, s.owners
    assert g.room_target_mib >= 718.0           # never below the room already lent
    assert _inside(h)


def test_7xb2_1842_the_pass_end_credits_the_room_the_mirror_lent_not_the_consumers_figure():
    h = _acct(2045.0, 9731.0, slot=126.6, ceiling=0.0, free=4263.0, pass_=3448.0, pool=2274.0)
    h.state = H.IN_USE
    r = h.pass_end(False, why="test", room_mib=4089.0)           # the consumer still holds 4089 MiB; the mirror lent 2045 (the rest went back at the pass start)
    s = h.snapshot
    assert s.owners[H.EXPERTS] == pytest.approx(9731.0 + 2045.0), s.owners
    assert s.owners[H.EXPERTS] <= TOTAL - FLOOR - s.owners.get(H.PASS, 0.0) - s.owners.get(H.POOL, 0.0)
    assert r.give_mib == 4089.0                                  # what the consumer gives back is still ITS figure


def test_the_net_clamps_and_counts_never_silent():
    h = _acct(0.0, 100.0, slot=126.6, ceiling=0.0, free=2000.0)
    s = h.snapshot
    o = dict(s.owners)
    o[H.EXPERTS] = -1346.0
    H.clamp_experts(h, o, s)
    assert o[H.EXPERTS] == 0.0 and h.counters["experts_clamped"] == 1
    o[H.EXPERTS] = 34204.0
    H.clamp_experts(h, o, s)
    assert o[H.EXPERTS] == pytest.approx(TOTAL - FLOOR) and h.counters["experts_clamped"] == 2
    o[H.EXPERTS] = 20000.0
    H.clamp_experts(h, o, s)
    assert o[H.EXPERTS] == 20000.0 and h.counters["experts_clamped"] == 2


@pytest.mark.parametrize("seed", range(6))
def test_a_random_walk_of_pass_starts_ends_and_breaks_never_publishes_experts_outside_the_card(seed):
    rng = random.Random(seed)
    room0 = rng.choice([0.0, 114.0, 718.0, 2045.0])
    h = _acct(room0, rng.uniform(1000.0, 14000.0), slot=rng.choice([126.6, 380.0, 944.67]), ceiling=rng.choice([0.0, 6000.0, 12310.0]), free=rng.uniform(300.0, 5000.0))
    for _ in range(300):
        op = rng.random()
        s = h.snapshot
        if op < 0.5:
            h.pass_start(H.Ask("chunk-room", rng.uniform(0.0, 20000.0)))
        elif op < 0.8:
            h.pass_end(rng.random() < 0.3, why="walk", room_mib=rng.choice([None, s.owners.get(H.ROOM, 0.0), s.owners.get(H.ROOM, 0.0) + rng.uniform(0.0, 3000.0)]))
        elif op < 0.9:
            h.decode_break(room_mib=s.owners.get(H.ROOM, 0.0) + rng.uniform(0.0, 3000.0), episode_open=rng.random() < 0.5)
        else:
            cap = H.experts_cap_mib(s, s.owners)     # a MEASUREMENT is physical input (experts mapped + the pass + the pool fit the card): the walk feeds consistent ones
            h.measure(free_mib=rng.uniform(300.0, 6000.0), owners={H.EXPERTS: rng.uniform(0.0, cap), H.ROOM: rng.uniform(0.0, 4000.0)})
        assert _inside(h), (seed, h.snapshot.owners)
    # the causes are fixed where they arise: the net had (almost) nothing to catch -- the counter shows how often it did
    assert h.counters.get("experts_clamped", 0) <= 40, h.counters
