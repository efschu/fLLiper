"""formhp-phase-choice-effect-1102 v3 (reviews 85 + delta): FEATURE-EFFECT line of the grey node 'phase-choice' (Prefill chunk vs decode round).
queue_wait_ms = arrival stamp -> FIRST forward-entry stamp (B1), stall count AFTER the pass's admission and only when that pass ran decode or nothing
(B2-rest), physics = p50 of the window's FORMHP-DSTEP wall medians, live target = FACTOR x median (fallback while unmeasured), the arrival->now fallback
counted as no_stamp_fallback. Ladder OK / AT_PHYSICS / NO_EFFECT / HARM / IMPL_GAP; decision-free."""
from __future__ import annotations

import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_phase_choice_effect as pce  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

NAME = pce.NAME


@pytest.fixture(autouse=True)
def _reset():
    """Every test sees an empty FEATURE-EFFECT window (the module keeps no own state beyond the registry)."""
    fe.reset_for_tests()
    pce._SEATFREE["t"] = None
    pce._SIDE["t"] = None
    yield
    fe.reset_for_tests()
    pce._SEATFREE["t"] = None
    pce._SIDE["t"] = None


def _mkreq(age_s: float, entry_s: float = -1.0):
    """arrived ``age_s`` ago; ``entry_s``: seconds after arrival until the first forward entry (-1 = never entered)."""
    arr = time.perf_counter() - age_s
    fte = 0.0 if entry_s < 0 else arr + entry_s
    return types.SimpleNamespace(wedge_arrival_time=arr, time_stats=types.SimpleNamespace(forward_entry_time=fte), _phase_choice_fed=False)


def _sched(head, seats: int):
    return types.SimpleNamespace(waiting_queue=[head], running_batch=types.SimpleNamespace(reqs=[]),
                                 get_num_allocatable_reqs=lambda bs: seats)


def _decode():
    return types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: False, is_mixed=lambda: False))


def _extend():
    return types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: True, is_mixed=lambda: False))


def _feature():
    assert pce._fe() is not None
    return fe._FEATURES[NAME]


def _rounds(f, med: float, n: int = 8):
    for _ in range(n):
        fe.observe(NAME, med, key="round_ms")


def test_registration_fallback_and_empty_window_line():
    f = _feature()
    assert f.hyp.metric == "queue_wait_ms" and f.hyp.target == pce.TARGET_FALLBACK and f.hyp.physics is None
    v, _why, extra = pce._verdict(f, 60.0)
    assert v == "NO_EFFECT" and "waited=0" in extra and "no_stamp_fallback=0" in extra and "target_live=110.0" in extra
    assert fe.line_for(f, 60.0) is None                     # empty window: no line (framework rule)
    fe.count(NAME, "waited")
    line = fe.line_for(f, 60.0)
    assert line and "name=phase-choice" in line and "metric=queue_wait_ms" in line
    assert "physics=unknown" in line and "verdict=NO_EFFECT" in line and "target=110" in line


def test_b1_the_wait_excludes_the_chunks_own_compute_time():
    f = _feature()
    _rounds(f, med=56.0)                                    # live target 112 ms
    # arrived, entered the forward 20 ms later, ~1.3 s of compute before this stats line: the WAIT is the entry gap
    req = _mkreq(age_s=1.32, entry_s=0.02)
    pce.note_batch(types.SimpleNamespace(reqs=[req]))
    ms = f.samples.get("metric", [])
    assert len(ms) == 1 and ms[0] <= 60.0                   # the compute time is NOT in the value
    v, why, _extra = pce._verdict(f, 60.0)
    assert v == "OK" and "_112" in why                      # no IMPL_GAP for a merely long chunk
    pce.note_batch(types.SimpleNamespace(reqs=[req]))       # fed once per request
    assert len(f.samples["metric"]) == 1


def test_b1_missing_entry_stamp_uses_the_arrival_and_counts_the_fallback():
    f = _feature()
    pce.note_batch(types.SimpleNamespace(reqs=[_mkreq(age_s=0.25, entry_s=-1)]))
    ms = f.samples.get("metric", [])
    assert len(ms) == 1 and ms[0] >= 200.0
    assert int(f.counters["no_stamp_fallback"]) == 1


def test_b2_a_head_admitted_in_this_pass_does_not_count():
    f = _feature()
    _rounds(f, med=56.0)                                    # bound = 112 ms
    admitted = _mkreq(age_s=0.5, entry_s=0.49)              # entered a batch this very pass (stamp present)
    pce.round_side(_sched(admitted, seats=3), _decode())
    assert "free_seat_waits" not in f.counters
    waiting = _mkreq(age_s=0.5, entry_s=-1)                 # still queued, seats free, decode pass held it
    pce.round_side(_sched(waiting, seats=3), _decode())
    assert int(f.counters["free_seat_waits"]) == 1
    pce.round_side(_sched(waiting, seats=0), _decode())     # no seat: not this node's fault
    assert int(f.counters["free_seat_waits"]) == 1


def test_b2_rest_a_prefill_pass_does_not_count_a_decode_or_empty_pass_does():
    f = _feature()
    _rounds(f, med=56.0)
    waiting = _mkreq(age_s=0.5, entry_s=-1)
    sched = _sched(waiting, seats=3)
    pce.round_side(sched, _extend())                        # the pass itself runs a chunk -> the wait is the design
    assert "free_seat_waits" not in f.counters
    pce.round_side(sched, _decode())
    assert int(f.counters["free_seat_waits"]) == 1
    pce.round_side(sched, None)                             # idle pass: the head could have started
    assert int(f.counters["free_seat_waits"]) == 2


def test_live_target_doubles_the_measured_round():
    f = _feature()
    assert f.hyp.target == pce.TARGET_FALLBACK
    _rounds(f, med=56.0)
    pce.note_batch(types.SimpleNamespace(reqs=[_mkreq(age_s=0.08, entry_s=0.08)]))
    v, why, extra = pce._verdict(f, 60.0)
    assert f.hyp.target == 112.0 and v == "OK" and "_112" in why and "round_p50=56.0" in extra and "target_live=112.0" in extra
    f.clear()
    _rounds(f, med=400.0)                                   # big rounds -> big live target
    pce.note_seat_free(now=time.perf_counter() - 1.0)        # F3: the verdict judges the wait from the free seat on -- here the seat was free the whole 0.43 s
    pce.note_batch(types.SimpleNamespace(reqs=[_mkreq(age_s=0.43, entry_s=0.43)]))
    v, why, _extra = pce._verdict(f, 60.0)
    assert v == "OK" and why.startswith("p90_430") and "_800" in why


def test_harm_names_counted_stalls_and_a_far_wait_without_them_stays_a_gap():
    f = _feature()
    _rounds(f, med=50.0)                                    # bound 100 ms
    pce.note_seat_free(now=time.perf_counter() - 0.6)       # F3: a seat was free since before the head's arrival (the verdict basis is seat_free_ms)
    sched = _sched(_mkreq(age_s=0.5, entry_s=-1), seats=3)
    for _ in range(6):
        pce.round_side(sched, _decode())
    assert int(f.counters["free_seat_waits"]) == 6
    pce.note_batch(types.SimpleNamespace(reqs=[_mkreq(age_s=0.5, entry_s=0.5)]))
    v, why, extra = pce._verdict(f, 60.0)
    assert v == "HARM" and why.startswith("6_Stalls") and "free_seat_waits=6" in extra
    f.clear()
    _rounds(f, med=56.0)
    pce.note_seat_free(now=time.perf_counter() - 1.0)
    pce.note_batch(types.SimpleNamespace(reqs=[_mkreq(age_s=0.30, entry_s=0.30)]))
    assert pce._verdict(f, 60.0)[0] == "IMPL_GAP"           # far from target/band without counted stalls


def test_bare_stand_ins_never_raise():
    f = _feature()
    pce.round_side(types.SimpleNamespace(), None)
    pce.round_side(types.SimpleNamespace(), _decode())
    pce.note_batch(None)
    pce.round_ms(0.0)
    assert f.samples.get("round_ms", []) == []              # a zero median feeds nothing


# ------------------------------------------------------------------------------------------------------------------------------------
# formhp-zulassung-1109 F3: seat_free_ms, seat_full_share, by_gate / after_end, the verdict on the wait from the free seat
# ------------------------------------------------------------------------------------------------------------------------------------
def _at(arr: float, entry: float):
    """A request with absolute perf_counter stamps."""
    return types.SimpleNamespace(wedge_arrival_time=arr, time_stats=types.SimpleNamespace(forward_entry_time=entry), _phase_choice_fed=False)


def test_f3a_a_head_behind_full_seats_measures_from_the_free_seat_and_the_share_is_the_capacity_part():
    f = _feature()
    t = time.perf_counter()
    t1, t2 = t - 1.0, t - 0.96                               # the seat came free at t1; the head entered at t2 (40 ms later); it had arrived 5 s before t1
    pce.note_seat_free(now=t1)
    pce.note_seat_free(now=t1 + 0.5)                         # a later event keeps the FIRST moment
    pce.note_batch(types.SimpleNamespace(reqs=[_at(t1 - 5.0, t2)]))
    assert f.samples["metric"][0] == pytest.approx(5040.0, abs=1.0)           # the head metric stays the queue wait
    assert f.samples["seat_free_ms"][0] == pytest.approx(40.0, abs=1.0)       # F3: the wait from the free seat on
    v, _why, extra = pce._verdict(f, 60.0)
    assert "verdict_basis=seat_free_ms" in extra and "seat_free_n=1" in extra and "seat_free_nostamp=0" in extra
    assert "seat_full_share=0.99" in extra                    # 1 - 40 / 5040: the wait was capacity
    line = fe.line_for(f, 60.0)
    assert line and "verdict_basis=seat_free_ms" in line and "by_gate=-" in line and "after_end=-" in line


def test_f3b_two_heads_one_seat_the_second_measures_from_the_next_free_seat():
    f = _feature()
    _rounds(f, med=50.0)                                     # bound 100 ms
    t = time.perf_counter()
    t1 = t - 10.0
    a, b = _at(t - 12.0, t1 + 0.05), _at(t - 11.0, -0.0)
    pce.note_seat_free(now=t1)                               # the seat of head A came free
    # the pass admitted A (entry stamp) and behind it B waits with NO seat: the post-pass read resets the stamp
    b.time_stats.forward_entry_time = 0.0
    pce.round_side(_sched(b, seats=0), types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: True, is_mixed=lambda: False),
                                                         reqs=[a]))
    assert pce._SEATFREE["t"] is None
    assert a._pc_sf == pytest.approx(50.0, abs=1.0)          # A took its value at the admission (the stats line would come after the reset)
    t3 = t - 4.0
    pce.note_seat_free(now=t3)                               # the next seat frees
    b.time_stats.forward_entry_time = t3 + 0.07
    pce.note_batch(types.SimpleNamespace(reqs=[a, b]))
    sf = sorted(f.samples["seat_free_ms"])
    assert sf[0] == pytest.approx(50.0, abs=1.0) and sf[1] == pytest.approx(70.0, abs=1.0)   # B: 70 ms, NOT the 5.97 s since the first seat


def test_f3c_by_gate_takes_the_decline_notes_prefix_and_after_end_the_last_runs_end():
    f = _feature()
    _rounds(f, med=50.0)
    waiting = _mkreq(age_s=0.5, entry_s=-1)
    sched = _sched(waiting, seats=3)
    sched._admission_decline_note = "gate=batch_full_or_empty_queue(batch_is_full=1,queue>0)"
    sched.__dict__["_cxxrun"] = types.SimpleNamespace(last_end=types.SimpleNamespace(why="finish", status="declined", events=[], error=None))
    pce.round_side(sched, _decode())
    pce.round_side(sched, _decode())
    sched._admission_decline_note = "gate=vramhaus_wait"
    sched.__dict__["_cxxrun"] = types.SimpleNamespace(last_end=types.SimpleNamespace(why="boundary", status="declined", events=["new_request"], error=None))
    pce.round_side(sched, _decode())
    assert f.counters["stall_gate:batch_full_or_empty_queue"] == 2 and f.counters["stall_gate:vramhaus_wait"] == 1
    assert f.counters["stall_end:finish"] == 2 and f.counters["stall_end:new_request"] == 1
    _v, _why, extra = pce._verdict(f, 60.0)
    assert "by_gate=batch_full_or_empty_queue:2,vramhaus_wait:1" in extra and "after_end=finish:2,new_request:1" in extra
    bare = types.SimpleNamespace(waiting_queue=[waiting], running_batch=types.SimpleNamespace(reqs=[]), get_num_allocatable_reqs=lambda bs: 1)
    pce.round_side(bare, _decode())                           # no note, no RUN: named '-', never raises
    assert f.counters["stall_gate:-"] == 1 and f.counters["stall_end:-"] == 1


def test_f3d_the_verdict_judges_the_seat_free_wait_not_the_capacity_wait():
    f = _feature()
    _rounds(f, med=56.0)                                     # target 112 ms
    t = time.perf_counter()
    pce.note_seat_free(now=t - 0.05)
    pce.note_batch(types.SimpleNamespace(reqs=[_at(t - 19.0, t - 0.02)]))     # 19 s in the queue behind full seats, 30 ms from the free seat
    assert pce._verdict(f, 60.0)[0] == "OK"                    # the old basis (queue_wait p90 19 s) called this IMPL_GAP / HARM
    assert fe.pct(f.samples["metric"], 0.9) > 18000.0
    f.clear()
    pce._SEATFREE["t"] = None                                  # a new moment (the stamp keeps the FIRST one until a reset)
    _rounds(f, med=56.0)
    pce.note_seat_free(now=t - 3.0)                            # a seat was free for 3 s while the head waited, and 5 stalls were counted
    pce.note_batch(types.SimpleNamespace(reqs=[_at(t - 19.0, t)]))
    for _ in range(5):
        fe.count(NAME, "free_seat_waits")
    v, why, _extra = pce._verdict(f, 60.0)
    assert v == "HARM" and why.startswith("5_Stalls")


def test_f3e_no_stamp_is_zero_by_definition_and_counted():
    f = _feature()
    pce.note_batch(types.SimpleNamespace(reqs=[_mkreq(age_s=0.2, entry_s=0.2)]))
    assert f.samples["seat_free_ms"] == [0.0] and int(f.counters["seat_free_nostamp"]) == 1
    assert "seat_free_nostamp=1" in pce._verdict(f, 60.0)[2]


def test_n1_a_stale_stamp_is_voided_by_a_full_seat_read_and_the_next_freed_seat_measures_from_itself():
    f = _feature()
    t = time.perf_counter()
    pce.note_seat_free(now=t - 30.0)                          # an old free-seat moment (the head of that time is long admitted)
    pce.note_seat_full()                                      # the next RUN seat event read every seat taken
    assert pce._SEATFREE["t"] is None
    pce.note_seat_free(now=t - 0.05)                          # a freed seat (the F1 end) with a head that has waited 19 s behind full seats
    pce.note_batch(types.SimpleNamespace(reqs=[_at(t - 19.0, t - 0.02)]))
    assert f.samples["seat_free_ms"][0] == pytest.approx(30.0, abs=1.0)
    assert f.samples["metric"][0] > 18000.0
    assert pce._verdict(f, 60.0)[0] in ("OK", "AT_PHYSICS", "NO_EFFECT", "IMPL_GAP")
    f.clear()
    pce._SEATFREE["t"] = None
    pce.note_seat_free(now=t - 30.0)                          # without the void the same head charges the stale 30 s: the mutant's value
    pce.note_batch(types.SimpleNamespace(reqs=[_at(t - 19.0, t - 0.02)]))
    assert f.samples["seat_free_ms"][0] > 18000.0
