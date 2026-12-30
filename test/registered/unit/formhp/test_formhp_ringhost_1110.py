# SPDX-License-Identifier: Apache-2.0
"""formhp-vahead-1110 (B, CPU only): "the CPU only when no card in the chain has room" -- the 5090's own growable VRAM is a card with room.

7xc5 (boot ...9165f2a639_1110_081732.D.log): ``ev=relocation job=211 kind=ring-park trigger=ring-cpu,gpu ... frei=8533 ... ziel v100=1 partner=4 cpu=21`` -- 21 coldest 5090 experts went to the CPU
row because no PARTNER had a free home, while the Hauptverteiler measured 8.5 GiB free on the 5090 itself. The ring's park order knew partner homes only (``_ring_moves``); the 5090's own
home (surplus VRAM turned into rows by the ceiling, test_formhp_vahead_1110) was never a candidate. Now the ring asks ``Hauptverteiler.host_home_possible`` BEFORE it takes the CPU row: yes = defer
(at most RING_HOST_DEFER_S, the surplus event is requested at the KV tick), no = the CPU row as before.
"""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_vram_haus as VH
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

L = 2
T3080, T4, T5 = 1, 4, 5
E = 12
LEVEL = 92.6


def _drv(have):
    tier_of = np.zeros((L, E), np.int32)
    tier_of[:, 6:9], tier_of[:, 9:11], tier_of[:, 11] = T3080, T4, T5
    slot_of = np.tile(np.arange(E, dtype=np.int32), (L, 1))
    heat = np.tile(np.arange(E, dtype=float), (L, 1))
    rows = {"n": 0}

    def cpu_row_for(l, e, taken):
        rows["n"] += 1
        return 500 + rows["n"], False

    return types.SimpleNamespace(
        settings=types.SimpleNamespace(ring_slots=2),
        executor=types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tier_of, slot_of=slot_of), heat=heat, cfg=types.SimpleNamespace(pinned={}),
                                       peer_link_gbs={T3080: 20.45, T4: 11.1, T5: 3.3}),
        seat_of_tier={T3080: 1, T4: 2, T5: 3},
        _ring_ewma={},
        _spare_counts=lambda tier: np.asarray(have[tier], np.int64),
        _spares=lambda l, tier, taken=None: list(range(100, 100 + int(have[tier][l]))),
        _cpu_row_for=cpu_row_for,
    )


class Ceil:
    """The KV elastic's ceiling interface the Hauptverteiler reads (virtual rows above k_cap)."""

    def __init__(self, room_levels=40):
        self.arena = types.SimpleNamespace(k_cap=149, k_max=149 + room_levels, slots_boot=149)
        self.transient = 0
        self._surplus_due = None

    def ceiling_room_mib(self):
        return (self.arena.k_max - self.arena.k_cap) * LEVEL

    def level_mib(self):
        return LEVEL

    def grow_ceiling(self, mib):
        return 0.0, "test"


@pytest.fixture
def boss(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SURPLUS_EXPERTS", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_RING_HOST_DEFER", raising=False)
    VH.reset_for_tests()
    for k in sc.RING_PARK:
        sc.RING_PARK[k] = 0
    sc._RING_PARK_SAID.clear()
    sc._RING_HOST_DEFER.update(since=None, n=0, expired=0)
    fe.reset_for_tests()
    b = VH.BOSS
    b.surplus_exec = Ceil()
    yield b
    VH.reset_for_tests()
    fe._FEATURES.pop(sc.RING_PARK_FE, None)


def _card(free=8533.0):
    a = VH.arm(0, 32607.0)
    a.measure(free_mib=free, src={"frei": "test"})
    return a


FULL = {TIER_HOST: [0, 0], T3080: [2, 2], T4: [2, 2], T5: [2, 2]}      # every partner at its ring seed: no partner home free (7xc5 job 211: v100=1 partner=4 cpu=21)


def _moves(d):
    mv = sc.CascadeSwapDriver._ring_moves(d, lambda seat: True, lambda seat: True)
    sc._ring_book(d._ring_notes)
    return mv


# ---- the Hauptverteiler decides ------------------------------------------------------------------------------------------------------------
def test_b_host_home_possible_with_free_vram_over_the_line_and_virtual_rows(boss):
    _card(8533.0)
    assert boss.host_home_possible() is True
    assert boss.surplus_exec._surplus_due is None                              # a question changes nothing
    assert boss.host_home_possible(True) is True and boss.surplus_exec._surplus_due == "ring-park"   # the request is the executor's own remembered event (delivered at the KV tick)


def test_b_host_home_is_refused_by_every_blocker_the_surplus_event_itself_honours(boss):
    a = _card(8533.0)
    assert boss.host_home_possible()
    boss.surplus_exec = Ceil(room_levels=0)
    assert boss.host_home_possible() is False                                  # no virtual rows: no home on the 5090
    boss.surplus_exec = Ceil()
    a.state = VH.IN_USE
    assert boss.host_home_possible() is False                                  # a pass has the room
    a.state = VH.STANDING
    assert boss.host_home_possible() is False
    a.state = VH.IDLE
    boss.seat_waiters.append(lambda *x: 0.0)
    assert boss.host_home_possible() is False                                  # the seats first
    boss.seat_waiters.clear()
    boss.surplus_exec.transient = 1
    assert boss.host_home_possible() is False
    boss.surplus_exec.transient = 0
    a.measure(free_mib=1024.0 + LEVEL - 1, src={"frei": "test"})
    assert boss.host_home_possible() is False                                  # less than one level over the plan line
    a.measure(free_mib=1024.0 + LEVEL + 1, src={"frei": "test"})
    assert boss.host_home_possible() is True
    a.clock = lambda: a.snapshot.free_t + VH.FREE_FRESH_S + 1.0
    assert boss.host_home_possible() is False                                  # a stale reading counts as nothing (the OOM-safe direction)


# ---- the ring asks before it takes the CPU row ---------------------------------------------------------------------------------------------
def test_b_a_5090_expert_is_not_parked_on_the_cpu_row_while_the_5090_has_room(boss):
    _card(8533.0)
    d = _drv(FULL)
    mv = _moves(d)
    assert [m for m in mv if m[2] == TIER_HOST and m[4] == TIER_CPU] == [], "a 5090 expert went to the CPU row although the 5090 itself has 8.5 GiB free and virtual rows"
    assert sc.RING_PARK["cpu"] == 0 and sc._RING_HOST_DEFER["n"] >= 1 and boss.surplus_exec._surplus_due == "ring-park"


def test_b_without_room_on_the_5090_the_cpu_row_is_the_answer_as_before(boss):
    _card(1100.0)                                                              # nothing over the plan line
    mv = _moves(_drv(FULL))
    assert len(mv) == 4 and all(m[4] == TIER_CPU for m in mv) and sc.RING_PARK["cpu"] == 4 and sc._RING_HOST_DEFER["n"] == 0
    boss.surplus_exec = Ceil(room_levels=0)                                    # free VRAM but no virtual row (the A defect): the 5090 cannot take it
    _card(8533.0)
    sc._RING_PARK_SAID.clear()
    mv = _moves(_drv(FULL))
    assert all(m[4] == TIER_CPU for m in mv) and len(mv) == 4


def test_b_the_deferral_is_bounded_the_ring_never_starves(boss, monkeypatch):
    _card(8533.0)
    t = {"now": 1000.0}
    monkeypatch.setattr(sc.time, "monotonic", lambda: t["now"])
    assert _moves(_drv(FULL)) == []                                            # first plan: deferred
    t["now"] += sc.RING_HOST_DEFER_S + 0.5                                     # the surplus event did not turn the VRAM into rows within the window
    mv = _moves(_drv(FULL))
    assert len(mv) == 4 and all(m[4] == TIER_CPU for m in mv) and sc._RING_HOST_DEFER["expired"] >= 1


def test_b_the_window_resets_once_the_room_is_used_up(boss, monkeypatch):
    a = _card(8533.0)
    t = {"now": 1000.0}
    monkeypatch.setattr(sc.time, "monotonic", lambda: t["now"])
    assert _moves(_drv(FULL)) == []
    a.measure(free_mib=1100.0, src={"frei": "test"})                           # the surplus became rows: nothing is free any more
    mv = _moves(_drv(FULL))
    assert all(m[4] == TIER_CPU for m in mv) and sc._RING_HOST_DEFER["since"] is None


def test_b_a_partner_home_still_wins_over_the_5090_deferral(boss):
    _card(8533.0)
    have = {TIER_HOST: [0, 0], T3080: [2, 2], T4: [5, 5], T5: [4, 4]}
    mv = _moves(_drv(have))
    assert len(mv) == 4 and {m[4] for m in mv} == {T4} and sc._RING_HOST_DEFER["n"] == 0   # unchanged: a GPU home of a partner is taken first


def test_b_switch_off_is_the_old_behaviour(boss, monkeypatch):
    _card(8533.0)
    monkeypatch.setenv("FLLIPER_FORMHP_RING_HOST_DEFER", "0")
    mv = _moves(_drv(FULL))
    assert len(mv) == 4 and all(m[4] == TIER_CPU for m in mv)


def test_b_mutant_cpu_first_is_red(boss, monkeypatch):
    """The checker of the rule: with room on the 5090 no 5090 expert may go to the CPU row. The mutant (no deferral) breaks it."""
    _card(8533.0)

    def checker(mv):
        return not any(m[2] == TIER_HOST and m[4] == TIER_CPU for m in mv)

    assert checker(_moves(_drv(FULL)))
    monkeypatch.setattr(sc, "_ring_host_defer", lambda now=None: False)
    assert not checker(_moves(_drv(FULL)))
