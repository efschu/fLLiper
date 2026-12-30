# SPDX-License-Identifier: Apache-2.0
"""formhp-raumopfer-1109 R2 (F1, FLLIPER_FORMHP_ROOMOPFER_HOSTSET): the cascade's victim set of a ROOM lend = the victims still on the host, the hottest n per layer chosen among
THEM, no size cap (E1 of raumopfer-cpu-fix-1109: the set was ranked over every victim of the target, so after the first job it held the experts already moved and "no room job
is due"; and it was cut at the 300-ms budget).

Pinned (CPU only): after job 1 moved the 3 hottest of 6, the set holds the 3 remaining host victims and "due" is true; MUTANT (no host filter) returns the moved ones and
"due" is false; under a squeezed budget (GROW_LANE_WAIT_MS=1) the set is complete, MUTANT (budget again) is cut to one; LEND_NOCPU=0 and the stage grow keep the budget (pin);
a model of the room lend through ``_lane_hold`` -- 8 victims, 3 moves per job -> 3 jobs, the end is ``none`` (every victim moved), 0 CPU victims, the exact counter 0.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import test_formhp_growlane_1107 as GL  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_lend_victims as lv  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

T4 = GL.T4
_REAL = KE.roomopfer_on


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FORMHP_ROOMOPFER_HOSTSET", "FLLIPER_FORMHP_LEND_NOCPU", "FLLIPER_FORMHP_GROW_LANE_WAIT_MS"):
        monkeypatch.delenv(k, raising=False)
    lv.reset_for_tests()
    vr.reset_for_tests()
    yield
    lv.reset_for_tests()
    vr.reset_for_tests()


def _set(d, ex, room=True):
    d.executor.heat = np.arange(32, dtype=np.float64).reshape(2, 16)
    d.room_places_by_layer = lambda for_lend=True: {(0, T4): 6}
    ex._ahead = {"why": "room lane", "victims": {0: [0, 1, 2, 3, 4, 5]}, "standing": False, "lane_wait": True, "lane_room": room, "urgent_until": 5.0}
    ex._arv_cache = None


def _stub6():
    d, ex = GL._stub(room_floor=0, spare=(6, 6), vic={0: [0, 1, 2, 3]})
    d.executor.tables.tier_of[0][4] = d.executor.tables.tier_of[0][5] = 0     # six host victims in layer 0
    ex.mirror = type("M", (), {"tier_of": d.executor.tables.tier_of})()
    return d, ex


def _moved(d, es):
    for e in es:
        d.executor.tables.tier_of[0][e] = T4


def test_after_the_first_job_the_set_is_the_remaining_host_victims_and_due_stays_true():
    d, ex = _stub6()
    _set(d, ex)
    d._spare_counts = lambda t: np.array([6, 0])
    first = ex.ahead_room_victims()
    assert sorted(first[0]) == [0, 1, 2, 3, 4, 5], "caps 6: all of them"
    d.executor.tables.tier_of[0][0] = 0
    _set(d, ex)
    d.room_places_by_layer = lambda for_lend=True: {(0, T4): 3}
    first = ex.ahead_room_victims()
    assert sorted(first[0]) == [3, 4, 5], "the 3 hottest of the host victims (id = heat)"
    _moved(d, [3, 4, 5])                                                    # job 1 committed
    ex._arv_cache = None
    again = ex.ahead_room_victims()
    assert sorted(again[0]) == [0, 1, 2], "the 3 REMAINING host victims, not the moved ones"
    assert d._room_due_compute() is True


def test_mutant_no_host_filter_returns_the_moved_ones_and_due_is_false(monkeypatch):
    d, ex = _stub6()
    _set(d, ex)
    d.room_places_by_layer = lambda for_lend=True: {(0, T4): 3}
    monkeypatch.setattr(KE, "roomopfer_on", lambda name: name != "HOSTSET")
    _moved(d, [3, 4, 5])
    ex._arv_cache = None
    got = ex.ahead_room_victims()
    assert sorted(got[0]) == [3, 4, 5], "the old ranking: the moved experts again"
    assert d._room_due_compute() is False, "E1: 'no room job is due'"
    with pytest.raises(AssertionError):
        assert sorted(got[0]) == [0, 1, 2]


def test_no_size_cap_under_the_rule_and_the_budget_stays_for_the_switch_off_and_the_stage_grow(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GROW_LANE_WAIT_MS", "1")
    d, ex = _stub6()
    d.executor.peer_link_gbs = {T4: 0.0001}
    _set(d, ex)
    assert len(ex.ahead_room_victims()[0]) == 6, "the squeezed budget cuts nothing under the rule"
    monkeypatch.setattr(KE, "roomopfer_on", lambda name: name != "HOSTSET")
    ex._arv_cache = None
    assert len(ex.ahead_room_victims()[0]) == 1, "MUTANT: the budget again -> one victim"
    monkeypatch.setattr(KE, "roomopfer_on", _REAL)
    _set(d, ex, room=False)                                                  # a stage grow's wait: the old rules
    ex._arv_cache = None
    assert len(ex.ahead_room_victims()[0]) == 1
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_NOCPU", "0")
    _set(d, ex)
    ex._arv_cache = None
    assert len(ex.ahead_room_victims()[0]) == 1, "LEND_NOCPU=0: the budget is the old rule"


def test_model_room_lend_three_jobs_end_none_zero_cpu_victims():
    d, ex = GL._stub(room_floor=0, spare=(4, 4), vic={0: [0, 1, 2, 3], 1: [0, 1, 2, 3]})
    ex.room_ctx = (64, 384, 384, 64)
    t = d.executor.tables
    d.jobs_done = 0
    jobs = 0
    for _ in range(12):
        msg = ex._lane_hold(200, "room")
        if msg is None:
            break
        vs = ex.ahead_room_victims()
        mv = vr.room_moves(t.tier_of, t.slot_of, vs, d.executor.heat, [T4], d._spares, {T4: 3}, lambda l, tt: False, lambda l: (), dict(vs.caps) if vs.caps else None)
        assert mv, f"job {jobs + 1}: the set {dict(vs)} has no move although victims are left"
        for (l, e, _st, _sa, dt, home) in mv:
            t.tier_of[l][e], t.slot_of[l][e] = dt, home
        vr.STATS["out_jobs"] += 1
        vr.STATS["out_launched"] += 1
        vr.STATS["out_moves"] += len(mv)
        d.jobs_done += 1
        ex._arv_cache = None
        ex._t += 0.1
        jobs += 1
    assert jobs == 3 and ex._lane_note[0] == "none", (jobs, ex._lane_note)
    host_left = sum(1 for l in (0, 1) for e in (0, 1, 2, 3) if int(t.tier_of[l][e]) == 0)
    assert host_left == 0
    line = lv.note_grow(0, "room 3 MiB", places_left=0, out_moves=8, back_moves=0, room_target=True, cpu_by_layer={}, places_by_layer={0: 0, 1: 0})
    assert line is None or "cpu_victims_with_free_partner=0 " in line
