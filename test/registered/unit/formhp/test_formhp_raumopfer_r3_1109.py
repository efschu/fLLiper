# SPDX-License-Identifier: Apache-2.0
"""formhp-raumopfer-1109 R3 (F2, FLLIPER_FORMHP_ROOMOPFER_VERDICT): the room lend's wait ends on the PLAN's verdict (an event), not on a count of cascade plan steps (E2 of
raumopfer-cpu-fix-1109: ``LANE_STALL_PLANS`` = 2 fired after two passes of a chain, before the asynchronous plan thread could deliver; 2304 victims in 7xa).

Pinned (CPU only, ``HostKvElastic._lane_hold`` on the growlane stub): a due room with ten plan steps and no verdict waits on (MUTANT: the 2-plan net back -> ends ``gap``, red); a FRESH
verdict (newer than the wait's start) ``no_place`` ends as physics (cpu_because no_free_place_layer), ``empty`` as a named DEFECT (ERROR line, ``defect_due_empty``, never silent),
``none`` as none; ``capped`` / ``held`` / ``pinned`` / ``moves`` keep waiting; an old verdict is none; 300 retries whose only progress is ACK / cascade events (no tick) are no
stall (MUTANT: the old signature -> 'did not tick' at retry 256); the stage grow keeps the plan-step net (pinned by test_formhp_growlane_1107 test_a_due_job_that_is_never_launched_ends_after_lane_stall_plan_steps); the end line carries ``verdict=``.
"""

from __future__ import annotations

import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_growlane_1107 as GL  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_lend_victims as lv  # noqa: E402
from flliper.srt import formhp_v100_room as vr  # noqa: E402
from flliper.srt.layers.moe import formhp_cascade_wake as cw  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FORMHP_ROOMOPFER_VERDICT", "FLLIPER_FORMHP_LEND_NOCPU"):
        monkeypatch.delenv(k, raising=False)
    lv.reset_for_tests()
    vr.reset_for_tests()
    cw.reset_for_tests()
    for k in ("verdict_waits", "verdict_physics", "defect_due_empty", "waits", "foreign_waits", "lines"):
        KE.LEND_NOCPU[k] = 0
    KE.LEND_NOCPU["ends"] = {}
    yield
    lv.reset_for_tests()
    vr.reset_for_tests()
    cw.reset_for_tests()


def _wait():
    d, ex = GL._stub(room_floor=0)
    ex.room_ctx = (64, 384, 384, 64)
    d._plans_done = 10
    assert ex._lane_hold(200, "room"), "the wait starts: a room is due"
    return d, ex


def _verdict(d, why, gen=None, moves=0, host_left=4, nop=0, layers=2):
    g = int(getattr(d, "_room_verdict_gen", 0)) + 1 if gen is None else gen
    d._room_verdict_gen = g
    d.room_verdict = sc.RoomVerdict(moves, host_left, why, nop, layers, g)


def test_a_due_room_with_ten_plan_steps_and_no_verdict_waits_on_the_plan_thread_is_the_event():
    d, ex = _wait()
    for i in range(1, 11):
        d._plans_done = 10 + i
        assert ex._lane_hold(200, "room"), i
    assert KE.LEND_NOCPU["verdict_waits"] >= 10


def test_mutant_the_two_plan_net_back_ends_the_wait_gap(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOMOPFER_VERDICT", "0")
    d, ex = _wait()
    d._plans_done = 10 + KE.LANE_STALL_PLANS
    got = ex._lane_hold(200, "room")
    assert got is None and ex._lane_note[0] == "gap" and "not launched" in ex._lane_note[1]
    with pytest.raises(AssertionError):
        assert got, "the real rule: the wait goes on"


def test_a_fresh_no_place_verdict_ends_as_physics_with_the_layer_key(caplog):
    caplog.set_level(logging.INFO, logger=KE.logger.name)
    d, ex = _wait()
    _verdict(d, "no_place", nop=2)
    assert ex._lane_hold(200, "room") is None
    assert ex._lane_note[0] == "physics" and lv.because_key(*ex._lane_note) == "no_free_place_layer" and KE.LEND_NOCPU["verdict_physics"] == 1
    line = [r.getMessage() for r in caplog.records if "LEND-NOCPU end=physics" in r.getMessage()]
    assert line and "verdict=no_place" in line[0] and "cpu_because=no_free_place_layer" in line[0]


def test_an_empty_verdict_is_a_named_defect_never_silent(caplog):
    caplog.set_level(logging.INFO, logger=KE.logger.name)
    d, ex = _wait()
    _verdict(d, "empty", nop=0)
    assert ex._lane_hold(200, "room") is None
    assert ex._lane_note[0] == "gap" and lv.because_key(*ex._lane_note) == "defect_due_empty" and KE.LEND_NOCPU["defect_due_empty"] == 1
    errs = [r for r in caplog.records if r.levelno == logging.ERROR and "DEFECT" in r.getMessage()]
    assert errs and "defect_due_empty" in errs[0].getMessage()


def test_a_none_verdict_ends_none():
    d, ex = _wait()
    _verdict(d, "none", host_left=0)
    assert ex._lane_hold(200, "room") is None and ex._lane_note[0] == "none"


@pytest.mark.parametrize("why", ["capped", "held", "pinned", "moves"])
def test_the_other_verdicts_keep_the_wait(why):
    d, ex = _wait()
    _verdict(d, why, moves=3 if why in ("capped", "moves") else 0)
    assert ex._lane_hold(200, "room"), why
    assert ex._lane_wait["verdict"] == why


def test_a_verdict_older_than_the_wait_is_none():
    d, ex = GL._stub(room_floor=0)
    d._room_verdict_gen = 5
    d.room_verdict = sc.RoomVerdict(0, 4, "no_place", 2, 2, 5)     # published BEFORE this wait
    ex.room_ctx = (64, 384, 384, 64)
    d._plans_done = 1
    assert ex._lane_hold(200, "room"), "the old verdict ends nothing"
    _verdict(d, "no_place", nop=2)                                  # gen 6: fresh
    assert ex._lane_hold(200, "room") is None and ex._lane_note[0] == "physics"


def _inflight(d):
    d.job = types.SimpleNamespace(room="out", id=9)
    d.state = d.STAGING_DOWN
    d.room_job_state = lambda: sc.RoomJobState(True, False, d._plans_done, 9, 0, 0.0, "out")


def test_events_without_a_tick_are_no_stall_and_the_old_signature_is(monkeypatch):
    """review-raumopfer-1109 F3: the signature is the cascade's OWN records / acks (``records_sent``, the control's ``n_sent`` / ack ring), no longer the global counters."""
    d, ex = _wait()
    _inflight(d)
    d.ticks = 100
    d.records_sent = 0
    for i in range(300):
        d.records_sent += 1                                         # a LAND / COMMIT of this job went out: a record, no tick
        assert ex._lane_hold(200, "room"), i
    d2, ex2 = _wait()
    _inflight(d2)
    d2.ticks = 100
    d2.records_sent = 0
    monkeypatch.setattr(KE, "_lane_event_sig", lambda drv=None: (0, 0, -1))      # the MUTANT: the old signature without any event
    ended = None
    for i in range(300):
        d2.records_sent += 1
        if ex2._lane_hold(200, "room") is None:
            ended = i
            break
    assert ended is not None and "did not tick" in ex2._lane_note[1], ended
    with pytest.raises(AssertionError):
        assert ended is None, "the real rule: no stall end for a moving job"
