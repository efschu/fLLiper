# SPDX-License-Identifier: Apache-2.0
"""formhp-raumopfer-1109 R0 (measured, F3 API, F5): the instrument -- no behaviour changed.

Pinned (CPU only):
  * F5 -- ``note_grow(cpu_by_layer=, places_by_layer=)``: ``cpu_victims_with_free_partner`` of a ROOM grow = sum over layers of min(CPU victims of the layer, free partner homes of
    the layer) -- an expert of layer l can only go to a home of layer l; the old coarse value (every CPU victim as soon as ANY layer had a place) stays as
    ``cpu_victims_any_layer_free``; stage / design grows are counted apart. MUTANT: the old formula ``cpu if places > 0`` is caught;
  * F3 API -- ``room_places_by_layer(for_lend)``: all free homes, the ring's seed included, NACK-held and static tiers out; ``for_lend=False`` = the stage grow's old count;
  * F2 measured -- ``room_verdict_compute``: moves / capped / no_place / held / pinned / none / empty (the E2 case: a room due, places free, nothing held, no move = a DEFECT shown,
    not hidden); ``_publish_verdict`` writes the line once per generation (``empty`` is an ERROR) and rings ``notify("room_verdict")``;
  * the grow stores its CPU victims per layer.
"""

from __future__ import annotations

import logging
import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_growlane_1107 as GL  # noqa: E402
import test_formhp_v100_room_1106 as TR  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_lend_victims as lv  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt.layers.moe import formhp_cascade_wake as cw  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

T4, T5 = GL.T4, GL.T5
HOST = 0


@pytest.fixture(autouse=True)
def _clean():
    lv.reset_for_tests()
    vr.reset_for_tests()
    cw.reset_for_tests()
    yield
    lv.reset_for_tests()
    vr.reset_for_tests()
    cw.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# F5
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _grow(why, cpu_by_layer, places_by_layer, **kw):
    lv.set_topology((4, 5), (4, 5), room=True)
    cpu = sum(cpu_by_layer.values())
    return lv.note_grow(cpu, why, places_left=sum(places_by_layer.values()) if places_by_layer else 0, out_moves=0, back_moves=0, room_target=True,
                        cpu_by_layer=cpu_by_layer, places_by_layer=places_by_layer, **kw)


def test_the_exact_count_is_the_sum_over_layers_of_min_cpu_places():
    line = _grow("room 3 MiB", {0: 10, 1: 5, 2: 7}, {0: 4, 1: 0, 2: 100})      # layer 1 has no home: its 5 are physics; layer 0 could take 4 of 10; layer 2 all 7
    assert "cpu_victims_with_free_partner=11 " in line and "cpu_victims_any_layer_free=22 " in line, line
    assert lv.STATS["cpu_free_partner_exact"] == 11 and lv.STATS["cpu_free_partner_coarse"] == 22 and lv.STATS["cpu_free_partner"] == 11


def test_mutant_the_old_formula_every_victim_when_any_place_is_caught():
    line = _grow("room 3 MiB", {0: 10, 1: 5, 2: 7}, {0: 4, 1: 0, 2: 100})
    with pytest.raises(AssertionError):
        assert "cpu_victims_with_free_partner=22 " in line, "the real test: the old coarse value is NOT the headline of a room grow"


def test_zero_exact_is_reachable_where_the_coarse_count_never_was():
    line = _grow("room 3 MiB", {1: 40}, {0: 900, 2: 12})                         # all CPU victims in a layer without a home: physics
    assert "cpu_victims_with_free_partner=0 " in line and "cpu_victims_any_layer_free=40 " in line


def test_a_stage_grow_is_counted_apart_and_not_in_the_room_target():
    line = _grow("stage-kvstream-top 99", {0: 6}, {0: 6})
    assert "cpu_victims_with_free_partner=0 " in line and "cpu_victims_with_free_partner_stage=6 " in line
    assert lv.STATS["cpu_free_partner_stage"] == 6 and lv.STATS["cpu_free_partner"] == 0


def test_without_the_layer_dicts_the_old_count_stays():
    lv.set_topology((4, 5), (4, 5), room=True)
    line = lv.note_grow(9, "room 3 MiB", places_left=5, out_moves=0, back_moves=0, room_target=True)
    assert "cpu_victims_with_free_partner=9 " in line and lv.STATS["cpu_free_partner_exact"] == 0


def test_the_effect_carries_exact_and_coarse(monkeypatch):
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    fe._FEATURES.pop(lv.FE_NAME, None)
    _grow("room 3 MiB", {0: 10, 1: 5}, {0: 4, 1: 0})
    f = fe._FEATURES.get(lv.FE_NAME)
    assert f is not None and f.counters.get("cpu_free_partner_exact") == 4 and f.counters.get("cpu_free_partner_coarse") == 15
    fe.reset_for_tests()
    fe._FEATURES.pop(lv.FE_NAME, None)


def test_the_grow_keeps_its_cpu_victims_per_layer():
    src = open(KE.__file__).read()
    g = src[src.index("    def _grow(self, tokens_to: int"):src.index("    def _ahead_line")]
    assert "self._grow_cpu_by_layer = {}" in g and "self._grow_cpu_by_layer[int(l)] = len(p.demote)" in g
    assert "cpu_by_layer=self.__dict__.get(\"_grow_cpu_by_layer\"), places_by_layer=_places_by_layer_of(drv_l)" in src


# ---------------------------------------------------------------------------------------------------------------------------------------------
# F3 API
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _drv(seed=1):
    d = TR._driver()
    d.add_spare_slots(T4, [2, 2])
    d.room_tiers = (T4, T5)
    d.settings.ring_slots = seed
    d.executor.v100_hold = {}
    return d


def test_room_places_count_every_free_home_the_seed_included():
    d = _drv(seed=1)
    all_places = d.room_places_by_layer(True)
    above_seed = d.room_places_by_layer(False)
    assert all_places and all(all_places[k] == above_seed[k] + 1 for k in above_seed), (all_places, above_seed)
    assert set(above_seed) <= set(all_places)


def test_room_places_leave_out_a_nack_hold_and_a_static_tier(monkeypatch):
    d = _drv()
    full = d.room_places_by_layer(True)
    layer = sorted(full)[0][0]
    d.executor.v100_hold = {(layer, T4): time.monotonic() + 60}
    held = d.room_places_by_layer(True)
    assert (layer, T4) not in held and len(held) == len(full) - 1
    d.executor.v100_hold = {}
    monkeypatch.setattr(sc, "static_partner_tiers", lambda obj: frozenset({T4}))
    assert d.room_places_by_layer(True) == {k: v for k, v in full.items() if k[1] != T4}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# F2 measured: the verdict
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _tier_of(host=((0, 1, 2), (0, 1, 2))):
    t = np.full((len(host), 16), T4, np.uint8)
    for l, es in enumerate(host):
        for e in es:
            t[l][e] = HOST
    return t


def _counts(l0=2, l1=2):
    return {T4: np.array([l0, l1], np.int64)}


NO_HOLD = lambda l, t: False   # noqa: E731


def test_the_verdict_kinds():
    v = sc.room_verdict_compute({0: [0, 1, 2], 1: [0, 1, 2]}, _tier_of(), [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)], _counts(), NO_HOLD)
    assert (v.why, v.moves, v.host_left) == ("moves", 6, 0)
    v = sc.room_verdict_compute({0: [0, 1, 2], 1: [0, 1, 2]}, _tier_of(), [(0, 0), (0, 1)], _counts(), NO_HOLD)
    assert (v.why, v.moves, v.host_left) == ("capped", 2, 4), "the job's share is full, the rest has homes: the next job"
    v = sc.room_verdict_compute({0: [0, 1], 1: [0, 1]}, _tier_of(), [], _counts(0, 0), NO_HOLD)
    assert (v.why, v.layers_no_place, v.layers) == ("no_place", 2, 2)
    v = sc.room_verdict_compute({0: [0, 1], 1: [0, 1]}, _tier_of(), [], _counts(), lambda l, t: True)
    assert v.why == "held", "homes exist only under a NACK hold"
    v = sc.room_verdict_compute({0: [0, 1]}, _tier_of(), [], _counts(), NO_HOLD, pinned=lambda l: (0, 1, 2))
    assert v.why == "pinned"
    v = sc.room_verdict_compute({0: [5, 6]}, _tier_of(), [], _counts(), NO_HOLD)          # nothing on the host any more
    assert v.why == "none" and v.host_left == 0
    v = sc.room_verdict_compute({0: [0, 1], 1: [0, 1]}, _tier_of(), [], _counts(0, 3), NO_HOLD)
    assert v.why == "empty" and v.layers_no_place == 1, "layer 1 has homes, nothing held or pinned, and no move: a defect"


def test_the_e2_case_a_due_room_with_free_seed_homes_and_no_moves_is_empty_not_silent():
    """E2 of raumopfer-cpu-fix: ``_room_due_compute`` counts the ring-seed homes, ``room_moves`` cuts them (caps above the seed) -> due with an empty move list."""
    victims = {0: [0, 1, 2], 1: [0, 1, 2]}
    moves = vr.room_moves(_tier_of(), np.tile(np.arange(16, dtype=np.int16), (2, 1)), vr.VictimSet(victims), np.ones((2, 16)), [T4],
                          lambda l, t: [10, 11], {T4: 8}, NO_HOLD, lambda l: (), {(0, T4): 0, (1, T4): 0})      # caps over the seed: 0
    assert moves == []
    v = sc.room_verdict_compute(victims, _tier_of(), moves, _counts(2, 2), NO_HOLD)
    assert v.why == "empty" and v.host_left == 6


def test_the_verdict_is_published_once_per_generation_with_a_line_and_an_event(caplog):
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    d = _drv()
    v = sc.RoomVerdict(0, 6, "empty", 0, 2)
    d._publish_verdict(v)
    d._publish_verdict(sc.RoomVerdict(4, 0, "moves", 0, 0))
    assert d.room_verdict.gen == 2 and d.room_verdict.why == "moves"
    recs = [r for r in caplog.records if "verdict gen=" in r.getMessage()]
    assert len(recs) == 2 and recs[0].levelno == logging.ERROR and "DEFECT" in recs[0].getMessage()
    assert "why=moves" in recs[1].getMessage() and "due=1" in recs[1].getMessage()
    assert cw.counts()["kinds"].get("room_verdict") == 2
    assert d._pstats()["verdict_empty"] == 1 and d._pstats()["verdict_moves"] == 1


def test_the_aux_result_publishes_its_verdict_when_taken_and_only_once():
    src = open(sc.__file__).read()
    assert 'fx["verdict"] = CascadeSwapDriver._room_verdict_of(self, sn.get("victims"), room[0] if room is not None else ())' in src
    assert 'self.__dict__.get("_rv_pub") is not res' in src and "self._publish_verdict(_v)" in src
