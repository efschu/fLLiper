# SPDX-License-Identifier: Apache-2.0
"""formhp-raumopfer-1109 R1 (F3, FLLIPER_FORMHP_ROOMOPFER_ALLSPARES): ONE definition of a free partner place for a ROOM lend -- every free home of a live tier, the ring's
seed included. The wait (``_lane_caps``), the plan (``room_moves`` over the caps), "due" and the counter say the same (E2 / E3 of raumopfer-cpu-fix-1109).

Pinned (CPU only): a layer whose only free homes are the ring's seed takes a victim (``room_moves``) and the verdict is ``moves``; the stage grow's caps are unchanged
(pinned against the old value); MUTANT (the seed subtracted again) leaves the victim on the host and is caught; a ``back`` job returns the seed home (the spare count is
the one before the lend); the wait's caps for a room lend are all homes, with a NACK hold and a static tier left out; the ON line comes once and names the switches;
``places_def`` stands in the LEND-VICTIMS line; switch 0 and LEND_NOCPU=0 are the old caps.
"""

from __future__ import annotations

import logging
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_growlane_1107 as GL  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_lend_victims as lv  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

T4 = GL.T4
HOST = 0


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FORMHP_ROOMOPFER_ALLSPARES", "FLLIPER_FORMHP_LEND_NOCPU"):
        monkeypatch.delenv(k, raising=False)
    lv.reset_for_tests()
    vr.reset_for_tests()
    KE._ROOMOPFER_SAID["said"] = False
    yield
    lv.reset_for_tests()
    vr.reset_for_tests()


def _seed_only(seed=2):
    """Every free home of tier 4 is the ring's seed: 2 per layer, seed 2."""
    d, ex = GL._stub(room_floor=0, spare=(2, 2))
    d.settings.ring_slots = seed
    return d, ex


def test_a_layer_with_only_the_ring_seed_free_takes_a_victim_for_a_room_lend():
    d, ex = _seed_only()
    assert ex._lane_caps(d) == {}, "the stage grow keeps the old count: above the seed nothing is free"
    caps = ex._lane_caps(d, for_room=True)
    assert caps == {(0, T4): 2, (1, T4): 2}, caps
    t = d.executor.tables
    moves = vr.room_moves(t.tier_of, t.slot_of, vr.VictimSet({0: [0, 1], 1: [0, 1]}), d.executor.heat, [T4], d._spares, {T4: 8}, lambda l, tt: False,
                          lambda l: (), dict(caps))
    assert len(moves) == 4, "the seed homes are places for the lend's victims"
    v = sc.room_verdict_compute({0: [0, 1], 1: [0, 1]}, t.tier_of, moves, {T4: np.asarray(d._spare_counts(T4))}, lambda l, tt: False)
    assert v.why == "moves"


def test_mutant_the_seed_subtracted_again_leaves_the_victim_on_the_host(monkeypatch):
    d, ex = _seed_only()
    monkeypatch.setattr(d, "room_places_by_layer", lambda for_lend=True: d.partner_free_homes_by_layer())   # the old definition
    caps = ex._lane_caps(d, for_room=True)
    t = d.executor.tables
    moves = vr.room_moves(t.tier_of, t.slot_of, vr.VictimSet({0: [0, 1], 1: [0, 1]}), d.executor.heat, [T4], d._spares, {T4: 8}, lambda l, tt: False, lambda l: (), dict(caps))
    with pytest.raises(AssertionError):
        assert len(moves) == 4, "the real test"
    assert moves == []


def test_the_stage_grow_caps_are_the_old_value():
    d, ex = GL._stub(room_floor=1, spare=(3, 3))
    d.settings.ring_slots = 1
    # the old formula by hand: free 3 - the ring's seed 1 (above the seed) - the room's share 1 = 1 per cell; a ROOM lend may use the share and the seed: all 3
    assert ex._lane_caps(d) == {(0, T4): 1, (1, T4): 1}
    assert ex._lane_caps(d, for_room=True) == {(0, T4): 3, (1, T4): 3}


def test_a_back_job_returns_the_seed_home_the_spare_count_is_the_one_before_the_lend():
    d, ex = _seed_only()
    before = np.asarray(d._spare_counts(T4)).copy()
    t = d.executor.tables
    e = 0
    home = d._spares(0, T4)[0]
    saved = (int(t.tier_of[0][e]), int(t.slot_of[0][e]))
    t.tier_of[0][e], t.slot_of[0][e] = T4, home                      # the lend: the victim lands on a free home (the seed home)
    assert int(np.asarray(d._spare_counts(T4))[0]) == int(before[0]) - 1
    t.tier_of[0][e], t.slot_of[0][e] = saved                          # the 'back' job: it returns
    assert np.array_equal(np.asarray(d._spare_counts(T4)), before)


def test_the_caps_of_a_room_lend_leave_out_a_nack_hold_and_a_static_tier(monkeypatch):
    d, ex = _seed_only()
    d.executor.v100_hold = {(1, T4): time.monotonic() + 60}
    assert ex._lane_caps(d, for_room=True) == {(0, T4): 2}
    d.executor.v100_hold = {}
    monkeypatch.setattr(sc, "static_partner_tiers", lambda obj: frozenset({T4}))
    assert ex._lane_caps(d, for_room=True) == {}


def test_the_switches_are_the_old_caps(monkeypatch):
    d, ex = _seed_only()
    monkeypatch.setenv("FLLIPER_FORMHP_ROOMOPFER_ALLSPARES", "0")
    assert ex._lane_caps(d, for_room=True) == {}
    monkeypatch.delenv("FLLIPER_FORMHP_ROOMOPFER_ALLSPARES")
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_NOCPU", "0")
    assert ex._lane_caps(d, for_room=True) == {}


def test_the_wait_of_a_room_lend_sees_the_seed_homes_as_places(caplog):
    caplog.set_level(logging.INFO, logger=KE.logger.name)
    d, ex = _seed_only()
    ex.room_ctx = (64, 384, 384, 64)
    msg = ex._lane_hold(200, "room")
    assert msg and KE.LANE_REFUSAL_MARK in msg, "before: 'physics' -- no place above the seed -> the CPU tier"
    on = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-ROOMOPFER ON")]
    assert len(on) == 1 and "allspares=1" in on[0] and "hostset=1" in on[0] and "verdict=1" in on[0] and "chainhold=1" in on[0]
    ex._lane_hold(200, "room")
    assert len([r for r in caplog.records if r.getMessage().startswith("FORMHP-ROOMOPFER ON")]) == 1, "once per boot"


def test_the_lend_victims_line_names_the_place_definition():
    lv.set_topology((4, 5), (4, 5), room=True)
    line = lv.note_grow(3, "room 3 MiB", places_left=5, out_moves=0, back_moves=0, room_target=True, cpu_by_layer={0: 3}, places_by_layer={0: 9}, places_def="all_spares")
    assert "places_def=all_spares" in line
    src = open(KE.__file__).read()
    assert 'places_def="all_spares" if roomopfer_on("ALLSPARES") else "above_seed"' in src
