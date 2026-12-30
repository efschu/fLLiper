# SPDX-License-Identifier: Apache-2.0
"""review-raumopfer-1109: F1 (HIGH), F2, F3 on relocev S4 + raumopfer R0-R4.

F1  a prefill chain's continuation PARKED IN PLACE by R4 is no forward in flight (``_forward_in_flight`` / ``scheduler_idle_tick``): otherwise the safe step runs with ``running`` and
    defers the room job's FLIP (a live edit) to a round boundary the parked chain never brings -- the hold would run to its bound with the relocation standing still. Real
    ``haus_room_wait`` parks, real ``scheduler_idle_tick`` reads; MUTANT: parking counts as in flight -> caught.
F2  a foreign job standing PREPARED (not droppable) -> the refusal carries BACK_PREPARED_MARK whatever the job's kind: the household classes it "victims-round" (the narrow pass IS the
    round that acks the PREPARE) and R4 never parks for it; a non-PREPARED foreign job stays "victims".
F3  the lane wait's progress signature is the cascade's OWN records / acks, not the global event counters: a foreign movement no longer resets the defect nets (the only time end of
    the wait since R3); the job's own records still do. MUTANT: the global counters back -> the net starves.
CPU only. One file, plain pytest, never -n.
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_growlane_1107 as GL  # noqa: E402
import test_formhp_lendnocpu_1108 as LN  # noqa: E402
import test_formhp_raumopfer_r3_1109 as R3  # noqa: E402
import test_formhp_raumopfer_r4_1109 as R4  # noqa: E402
import test_formhp_vramhaus_s2_1108 as S2  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_lend_victims as lv  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_cascade_wake as cw  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    for k in ("FLLIPER_FORMHP_ROOMOPFER_CHAINHOLD", "FLLIPER_FORMHP_LEND_NOCPU", "FLLIPER_FORMHP_ROOMOPFER_VERDICT", "FLLIPER_FORMHP_ROOM_PREEMPT"):
        monkeypatch.delenv(k, raising=False)
    vh.reset_for_tests()
    lv.reset_for_tests()
    cw.reset_for_tests()
    hooks.HAUS_WAIT.update(held=0, narrow=0, chunked=0, early=0, rung=0, expired=0)
    for k in ("chained_held", "chained_narrow", "chained_early"):
        hooks.HAUS_WAIT.pop(k, None)
    hooks.HAUS_HOLD.update(active=False, deadline=0.0, clock=None, kind="", chained=False, t0=0.0)
    hooks.HAUS_CHAIN.update(park=False, hold_ms=[], lines=0)
    for k in ("verdict_waits", "verdict_physics", "defect_due_empty", "waits", "foreign_waits", "lines"):
        KE.LEND_NOCPU[k] = 0
    KE.LEND_NOCPU["ends"] = {}
    saved = sc._INSTALLED, dict(sc._EVENTS)
    yield
    sc._INSTALLED = saved[0]
    sc._EVENTS.update(saved[1])
    vh.reset_for_tests()
    lv.reset_for_tests()
    cw.reset_for_tests()
    hooks.HAUS_HOLD.update(active=False, chained=False)
    hooks.HAUS_CHAIN.update(park=False, hold_ms=[], lines=0)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# F1
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Empty:
    def is_empty(self):
        return True


def _parked_sched():
    """The REAL hook parks: a continuation refused for the victims, the household's rule says wait."""
    h, clk = R4._armed()
    s = R4._chain(S2.LANE)
    assert hooks.haus_room_wait(s) is False and hooks.HAUS_CHAIN["park"] is True and hooks.HAUS_HOLD["active"] and hooks.HAUS_HOLD["chained"]
    s.running_batch, s.last_batch, s.enable_overlap, s.result_queue = _Empty(), _Empty(), False, []
    return s


class _FakeDriver:
    def __init__(self):
        self.calls = []

    def idle_tick(self, running=False, **kw):
        self.calls.append(running)
        return False


def _tick(s):
    d = _FakeDriver()
    sc._INSTALLED = d
    sc._EVENTS["armed"] = False
    sc.scheduler_idle_tick(s)
    return d.calls


def test_f1_a_parked_continuation_is_no_forward_in_flight_and_the_safe_step_sees_a_free_device(monkeypatch):
    s = _parked_sched()
    assert sc._forward_in_flight(s) is False, "chunked_req stays set, nothing runs: the parked chain is not a forward"
    assert _tick(s) == [False], "the idle path: the room job's flip (a live edit) is allowed now, ring('victims') ends the hold"


def test_f1_without_the_park_the_chunked_request_is_in_flight_as_before():
    s = R4._chain(S2.LANE)
    s.running_batch, s.last_batch, s.enable_overlap, s.result_queue = _Empty(), _Empty(), False, []
    assert hooks.HAUS_CHAIN["park"] is False and sc._forward_in_flight(s) is True
    assert _tick(s) == [True]


def test_f1_a_running_batch_or_a_result_in_flight_still_counts_when_parked():
    s = _parked_sched()

    class _Busy:
        def is_empty(self):
            return False

    s.running_batch = _Busy()
    assert sc._forward_in_flight(s) is True
    s.running_batch = _Empty()
    s.enable_overlap, s.result_queue = True, [object()]
    assert sc._forward_in_flight(s) is True
    s.result_queue = []
    s.last_batch = _Busy()
    assert sc._forward_in_flight(s) is True


def test_f1_the_armed_event_step_gets_device_busy_false(monkeypatch):
    s = _parked_sched()
    seen = []
    sc._INSTALLED = types.SimpleNamespace(idle_tick=lambda **k: False, executor=types.SimpleNamespace(tuner=None), settings=types.SimpleNamespace(seed_round_s=0.05))
    sc._EVENTS["armed"] = True
    monkeypatch.setattr(cw, "step", lambda sched, d, running, idle_tick, t_round, now=None: (seen.append(bool(running)), False)[1])
    sc.scheduler_idle_tick(s)
    assert seen == [False]


def test_f1_mutant_a_parked_chain_counted_as_in_flight_is_caught(monkeypatch):
    s = _parked_sched()
    monkeypatch.setattr(sc, "_parked_chain_only", lambda sched: False)       # the mutant: the old behaviour
    assert _tick(s) == [True]
    with pytest.raises(AssertionError):
        assert _tick(s) == [False], "the real rule: a parked chain leaves the device free"


def test_f1_a_release_of_the_park_makes_it_in_flight_again():
    s = _parked_sched()
    hooks.HAUS_CHAIN["park"] = False                                          # ring("victims") / the deadline let one decide + grow through
    assert sc._forward_in_flight(s) is True


# ---------------------------------------------------------------------------------------------------------------------------------------------
# F2
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _foreign_wait(prepared, monkeypatch, preempt="1"):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_PREEMPT", preempt)
    d, ex = GL._stub(room_floor=0)
    LN._narrow(ex)
    d.job = sc._Job(id=77, programs=[], planned={}, link=0, deferred=0)
    d.state = d.PREPARED if prepared else d.STAGING_DOWN
    d.disabled = None
    d._commit_pending = []
    d.commit_ev_stats = {"ev1": 0, "sync1": 0, "ev2": 0, "sync2": 0, "fences": 0, "fence_ms": 0.0}
    return d, ex, ex._lane_hold(200, "room")


@pytest.mark.parametrize("preempt", ["1", "0"])
def test_f2_a_prepared_foreign_job_carries_the_round_bound_mark_and_is_classed_victims_round(monkeypatch, preempt):
    d, ex, msg = _foreign_wait(True, monkeypatch, preempt)
    assert msg and "foreign cascade job 77" in msg and KE.BACK_PREPARED_MARK in msg and "stands PREPARED" in msg, msg
    assert vh.classify_refusal(msg) == "victims-round", "the narrow pass IS the round that acks the PREPARE"
    assert ex.counters.get("lane_foreign_prepared") == 1


def test_f2_a_foreign_job_in_staging_stays_victims(monkeypatch):
    d, ex, msg = _foreign_wait(False, monkeypatch, "0")
    assert msg and KE.BACK_PREPARED_MARK not in msg and vh.classify_refusal(msg) == "victims"
    assert not ex.counters.get("lane_foreign_prepared")


def test_f2_mutant_without_the_mark_the_prepared_foreign_job_is_classed_victims_and_r4_would_park(monkeypatch):
    real = KE.BACK_PREPARED_MARK
    d, ex, msg = _foreign_wait(True, monkeypatch, "0")
    stripped = msg.replace(real, "")                                           # the mutant: the refusal without the mark
    assert vh.classify_refusal(stripped) == "victims"
    with pytest.raises(AssertionError):
        assert vh.classify_refusal(stripped) == "victims-round"


def test_f2_r4_does_not_park_for_victims_round(monkeypatch):
    h, clk = R4._armed()
    d, ex, msg = _foreign_wait(True, monkeypatch, "1")
    hooks.HAUS_CHAIN["park"] = False
    s = R4._chain(msg)
    assert hooks.haus_room_wait(s) is False
    assert hooks.HAUS_CHAIN["park"] is False and hooks.HAUS_WAIT["chunked"] == 1, "the old path: a continuation of kind victims-round is never held by parking"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# F3
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f3_foreign_events_do_not_reset_the_defect_nets_the_jobs_own_records_do(monkeypatch):
    d, ex = R3._wait()
    R3._inflight(d)
    d.ticks = 100
    ended = None
    for i in range(300):
        cw._S["progress"] = cw._S.get("progress", 0) + 1                      # the cascade-wide progress steps / bell posts of OTHER jobs
        if ex._lane_hold(200, "room") is None:
            ended = i
            break
    assert ended is not None and "did not tick" in ex._lane_note[1], "a foreign movement is no progress of this job"
    d2, ex2 = R3._wait()
    R3._inflight(d2)
    d2.ticks = 100
    d2.records_sent = 0
    for i in range(300):
        d2.records_sent += 1                                                  # the job's own record (LAND / COMMIT sent) moves the signature
        assert ex2._lane_hold(200, "room"), i


def test_f3_the_signature_reads_records_sent_the_record_count_and_the_ack_ring():
    ctl = types.SimpleNamespace(n_sent=7, _rung_n=6)
    d = types.SimpleNamespace(records_sent=3, control=ctl)
    assert KE._lane_event_sig(d) == (3, 7, 6)
    ctl.n_sent, ctl._rung_n = 8, 7
    assert KE._lane_event_sig(d) == (3, 8, 7)
    assert KE._lane_event_sig(None) == (0, 0, -1)


def test_f3_mutant_the_global_counters_back_keep_a_foreign_moved_net_alive(monkeypatch):
    def global_sig(drv=None):
        return int(cw.counts().get("progress", 0)), 0, -1

    monkeypatch.setattr(KE, "_lane_event_sig", global_sig)
    d, ex = R3._wait()
    R3._inflight(d)
    d.ticks = 100
    ended = None
    for i in range(300):
        cw._S["progress"] = cw._S.get("progress", 0) + 1
        if ex._lane_hold(200, "room") is None:
            ended = i
            break
    with pytest.raises(AssertionError):
        assert ended is not None, "the real F3 rule: a foreign movement must not keep the net starved"
