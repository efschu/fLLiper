# SPDX-License-Identifier: Apache-2.0
"""formhp-kvahead-1110 (V114, CPU only): a refused KV-AHEAD ask is counted once per episode / in-flight job and answered at the event that ends its wait.

V114 (two 20-min windows): 86 / 191 refusals, 58 / 73 % without growth, the next landing p50 10-12 s later (max 29-51 s). The refusal is NOT a memory refusal: it names a
copy-down that has not finished ("have no CPU copy yet", kv_elastic ``_grow``) or a room job that has not committed ("moving to free partner places over the lane", ``_lane_hold``). What re-asks today:
the chunk fit's NEXT room decision, i.e. after the next narrow pass (``ChunkFit.room`` catches the ElasticRefused, "retried next decision"; ``formhp_chunk_fit.py`` ``except ... KE.ElasticRefused``);
only a prefill HELD for a physical kind (``classify_refusal``: victims / ack / mapup / stopped) is rung at its event (``formhp_vram_haus.ring``), the copy variant is no physical kind and has no
event at all. Here: ``kv_ahead_note`` counts once per episode / job (the repeats apart), ``kv_ahead_deliver`` answers at the event (the copy-down's adoption: ``_ahead_adopt``; the room job's commit:
``ring("victims")``): one line with the wait ms, one ring (the RUN ends at its boundary: the next room decision runs now). No timer, no poll, no hook between RUNs; sync_max is not raised.
"""
from __future__ import annotations

import os
import sys
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import test_formhp_surplus_experts_1109 as sx  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402,F401
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture
def world(monkeypatch):
    w = sx._world()
    t = [100.0]
    w.ex.clock = lambda: t[0]
    w.t = t
    w.rings = []
    monkeypatch.setattr(ke, "_vramhaus_ring", lambda kind: w.rings.append(kind))
    return w


def test_a_refusal_is_counted_once_per_episode_and_job_the_repeats_apart(world):
    ex = world.ex
    for _ in range(5):
        ex.kv_ahead_note("copies", 7)
    st = ex._ahead_due_stats
    assert st["due"] == 1 and st["repeats"] == 4 and st["expired"] == 0
    ex.kv_ahead_note("copies", 8)            # another job: the earlier wait ended without its event answering
    assert st["due"] == 2 and st["expired"] == 1
    ex.kv_ahead_note("victims", 8)
    assert st["due"] == 3 and st["expired"] == 2


def test_the_event_answers_exactly_once_with_the_wait_in_ms_and_one_ring(world):
    ex = world.ex
    ex.kv_ahead_note("copies", 1)
    ex.kv_ahead_note("copies", 1)
    world.t[0] += 3.25
    assert ex.kv_ahead_deliver("victims") is False and world.rings == []     # another kind's event does not answer it
    assert ex.kv_ahead_deliver("copies") is True and world.rings == ["copies"]
    assert ex.kv_ahead_deliver("copies") is False and world.rings == ["copies"], "answered twice"
    e = ex.kv_ahead_effect()
    assert e["kv_ahead_due"] == 1 and e["kv_ahead_delivered"] == 1 and e["kv_ahead_repeats"] == 1 and e["kv_ahead_wait_ms_p50"] == pytest.approx(3250.0)


COPIES = ("KV-AHEAD: 40 of 64 victim(s) have no CPU copy yet (at most 8 are copied on the scheduler thread); the copy-down runs beside the rounds")


def _job(ex, n=1):
    return {"items": [], "done": [], "written": [], "stop": threading.Event(), "finished": threading.Event(), "error": None, "t0": 0.0, "bytes": 0, "dropped": 0, "ms": 0.0,
            "k": None, "standing": False, "n": n}


def test_k1_the_copy_threads_end_is_the_event_it_rings_from_the_finally_not_at_the_next_tick(world):
    ex = world.ex
    job = _job(ex, 3)
    ex.kv_ahead_note("copies", 3)
    ex.kv_ahead_note("copies", 3)
    world.t[0] += 2.0
    ex._ahead_run(job)                                        # the copy thread's body: ends at once (no items) -> its finally
    assert job["finished"].is_set() and world.rings == ["copies"] and ex._ahead_due is None
    e = ex.kv_ahead_effect()
    assert e["kv_ahead_delivered"] == 1 and e["kv_ahead_wait_ms_p50"] == pytest.approx(2000.0)
    ex._ahead_run(_job(ex, 4))
    assert world.rings == ["copies"], "answered twice"


def test_k1_an_older_jobs_end_does_not_answer_a_newer_jobs_ask(world):
    ex = world.ex
    ex.kv_ahead_note("copies", 5)
    ex._ahead_run(_job(ex, 4))
    assert world.rings == [] and ex._ahead_due is not None
    ex._ahead_run(_job(ex, 5))
    assert world.rings == ["copies"]


def test_k1_the_job_has_a_running_number_not_an_address(world):
    ex = world.ex
    import inspect

    src = inspect.getsource(ke.HostKvElastic._grow)
    assert "id(job)" not in src and 'job["n"]' in src
    assert "_ahead_job_seq" in inspect.getsource(ke.HostKvElastic)
    assert ke._AHEAD_DUE_LOCK is not None
    ex._ahead_job = None
    ex._ahead_start([])
    j1 = ex._ahead_job
    ex._ahead_job = None
    ex._ahead_start([])
    j2 = ex._ahead_job
    assert (j1["n"], j2["n"]) == (1, 2), "the key is the running job number"


def test_k1_the_refusal_names_the_kind_copies_and_the_ring_matches_only_it():
    assert VH.classify_refusal(COPIES) == "copies"
    assert VH.ring_matches("copies", "copies") and not VH.ring_matches("copies", "victims") and not VH.ring_matches("victims", "copies")
    assert VH.progresses_without_rounds("copies") and "copies" in VH.REFUSAL_WAIT


def test_k1_a_held_prefill_for_the_copies_is_woken_by_the_copy_threads_end(monkeypatch, world):
    """The WAKE, through the real path: refused for "have no CPU copy yet" -> (spans measured) haus_room_wait HOLDS the prefill -> the copy-down's thread ends -> ring -> the hold ends and one
    decide + grow goes through (the RUN ends at its boundary). A foreign ring does not wake it."""
    import test_formhp_vramhaus_s2b_1108 as s2b

    hooks = s2b.hooks
    monkeypatch.setattr(s2b, "LAND", COPIES)
    s2b.vh.reset_for_tests()
    hooks.HAUS_HOLD.update(active=False, deadline=0.0, clock=None, kind="")
    for k in hooks.HAUS_WAIT:
        hooks.HAUS_WAIT[k] = 0
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.setattr(ke, "_vramhaus_ring", VH.ring)       # the real household (the fixture's recorder off)
    f, exs, clk, sched = s2b._real_path(monkeypatch)
    ex = world.ex
    for _ in range(VH.WAIT_MIN_SAMPLES):
        exs.refuse = True
        f.room(64, 40000, decode_live=True, long_queued=True, long_rest=40000)
        assert "have no CPU copy yet" in f.haus_refusal
        assert hooks.haus_room_wait(sched) is False                      # span not measured yet: the narrow pass
        clk.t += 1.5
        exs.refuse = False
        f.room(64, 40000, decode_live=True, long_queued=True, long_rest=40000)
        f.room(f.cap, 0, decode_live=False, long_queued=False)
        clk.t += 10.0
    exs.refuse = True
    f.room(64, 40000, decode_live=True, long_queued=True, long_rest=40000)
    assert hooks.haus_room_wait(sched) is True and hooks.HAUS_HOLD["active"] and hooks.HAUS_HOLD["kind"] == "copies"
    assert hooks.haus_wait_pending(sched) is True                        # held: no decide / grow
    ex.kv_ahead_note("copies", 9)
    VH.ring("victims")                                                   # a foreign event
    assert hooks.haus_wait_pending(sched) is True
    ex._ahead_run(_job(ex, 9))                                           # the copy-down's thread ends -> ring("copies")
    assert hooks.haus_wait_pending(sched) is False and not hooks.HAUS_HOLD["active"], "the held prefill was not woken at the copy-down's end"
    assert hooks.HAUS_WAIT["rung"] == 1
    VH.reset_for_tests()
    hooks.HAUS_HOLD.update(active=False, deadline=0.0, clock=None, kind="")


def test_the_lane_refusal_is_counted_once_per_wait_and_the_room_jobs_commit_ring_answers_it(world, monkeypatch):
    ex = world.ex
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    monkeypatch.setattr(ke, "grow_lane_on", lambda: True)
    ex._ahead_broken = None
    ex._lane_wait = {"t0": 55.0}
    ex._lane_hold = lambda tokens, why: "KV-AHEAD: 3 room victim(s) are moving to free partner places over the lane (a foreign cascade job 9 is in flight); the grow waits"
    for _ in range(3):
        with pytest.raises(ke.ElasticRefused):
            ex._grow(7000, 0.0, why="room")
    st = ex._ahead_due_stats
    assert st["due"] == 1 and st["repeats"] == 2 and ex._ahead_due["kind"] == "victims"
    VH.reset_for_tests()
    VH.BOSS.surplus_exec = ex
    world.t[0] += 11.5
    VH.ring("mapup")                                          # another kind: not an answer
    assert ex._ahead_due is not None
    VH.ring("victims")                                        # the room job's commit
    assert ex._ahead_due is None and st["delivered"] == 1 and world.rings == [], "the victims' ring is the caller's own (no second ring)"
    assert ex.kv_ahead_effect()["kv_ahead_wait_ms_p50"] == pytest.approx(11500.0)
    VH.ring("victims")
    assert st["delivered"] == 1
    VH.reset_for_tests()


def test_the_effect_reaches_the_household_feature_line(world):
    VH.reset_for_tests()
    ex = VH.BOSS.surplus_exec = world.ex
    ex.kv_ahead_note("copies", 1)
    ex.kv_ahead_deliver("copies")
    e = VH.BOSS.surplus_effect()
    assert e["kv_ahead_due"] == 1 and e["kv_ahead_delivered"] == 1
    VH.reset_for_tests()


def test_sync_max_is_not_raised_and_the_started_refusal_notes_before_it_raises():
    import inspect

    src = inspect.getsource(ke.HostKvElastic._grow)
    assert src.count("self.kv_ahead_note(") == 2
    i = src.index('self.kv_ahead_note("copies"')
    assert i < src.index('raise ElasticRefused(f"{AHEAD_REFUSAL} {conv} of {n_vic} victim(s) have no CPU copy yet (at most "\n                                         f"{int(sync_max)} are copied on the scheduler thread); the copy-down runs beside')
    assert src.index('self.kv_ahead_note("victims"') < src.index("raise ElasticRefused(held)")
    assert "ahead_sync_max" not in inspect.getsource(ke.HostKvElastic.kv_ahead_note) + inspect.getsource(ke.HostKvElastic.kv_ahead_deliver)


# ---- K2 / K3 (Nachreview 3): the REAL _grow refusal --------------------------------------------------------------------------------------------
@pytest.fixture
def kw(monkeypatch):
    import test_formhp_kvahead_1027 as k27

    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setattr(ke, "ahead_on", lambda: True)
    monkeypatch.setattr(ke, "ahead_sync_max", lambda: 0)
    monkeypatch.setattr(ke, "ladder_wait_s", lambda: 3.0)
    monkeypatch.setattr(ke, "room_hold_s", lambda: 10.0)
    w = k27._world()
    w.rings = []
    monkeypatch.setattr(ke, "_vramhaus_ring", lambda kind: w.rings.append(kind))
    yield w
    ke.set_boot_tokens(None)
    ke.install(None)


def _refuse(ex):
    with pytest.raises(ke.ElasticRefused) as e:
        ex.grow(7000, sync_max=0, why="room")
    return str(e.value)


def test_k2_no_job_in_flight_the_copy_down_is_started_at_the_refusal_not_at_the_next_tick(kw, monkeypatch):
    ex = kw.ex
    monkeypatch.setattr(ke.HostKvElastic, "_ahead_run", lambda self, job: None)     # the job stays in flight (the thread has not ended)
    assert ex._ahead_job is None
    why = _refuse(ex)
    job = ex._ahead_job
    assert job is not None, "no copy-down started at the refusal (the pump would start it at the KV tick, after the RUN the hold armed)"
    assert "the copy-down runs beside the rounds" in why and VH.classify_refusal(why) == "copies"
    assert ex._ahead_due["kind"] == "copies" and ex._ahead_due["key"] == job["n"] == 1
    assert ex.counters["ahead_started_at_refusal"] == 1 and kw.rings == []
    why2 = _refuse(ex)                                    # the next ask: the same job, counted once, no second start
    assert ex._ahead_job is job and ex._ahead_due_stats["due"] == 1 and ex._ahead_due_stats["repeats"] == 1 and ex.counters["ahead_started_at_refusal"] == 1
    assert VH.classify_refusal(why2) == "copies"
    job["finished"].set()
    ke.HostKvElastic.kv_ahead_deliver(ex, "copies", key=job["n"])
    assert kw.rings == ["copies"]


def test_k2_the_woken_decision_with_new_uncovered_victims_starts_the_next_job(kw, monkeypatch):
    ex = kw.ex
    monkeypatch.setattr(ke.HostKvElastic, "_ahead_run", lambda self, job: None)
    _refuse(ex)
    j1 = ex._ahead_job
    j1["finished"].set()                                  # the copy thread ended (adoption: nothing was copied, victims still uncovered)
    ex._ahead_run = lambda job: None
    _refuse(ex)
    j2 = ex._ahead_job
    assert j2 is not None and j2 is not j1 and j2["n"] == 2, "a woken decision with uncovered victims started no new copy-down"


def test_k2_not_startable_is_named_and_does_not_read_as_copies(kw):
    ex = kw.ex
    ex._edit_pending = True                               # a land / fill edit waits for the copy jobs: _ahead_start does not start
    why = _refuse(ex)
    assert ex._ahead_job is None and ex._ahead_due is None
    assert "no copy-down could be started now (an edit waits for the copy jobs)" in why and "the narrow pass runs" in why
    assert VH.classify_refusal(why) is None, "a refusal without a running copy-down must not be held as copies"
    assert ex.counters["ahead_refused_nostart"] == 1


def test_k2_a_run_owning_the_batch_starts_nothing_synchronously(kw):
    ex = kw.ex
    ke.set_run_owns_batch(lambda: True)
    try:
        why = _refuse(ex)
    finally:
        ke.set_run_owns_batch(None)
    assert ex._ahead_job is None and "the decode RUN owns the batch" in why and VH.classify_refusal(why) is None


def test_k3_the_thread_ending_between_the_finished_check_and_the_note_is_answered_at_the_note(kw):
    """background=False: the started job runs inline and has ENDED when the note is made -- its own delivery found nothing due. The refusal answers it itself (one ring)."""
    ex = kw.ex
    assert ex.background is False
    _refuse(ex)
    job = ex._ahead_job
    assert job is not None and job["finished"].is_set()
    assert kw.rings == ["copies"], "the ring was lost (thread ended before the note)"
    assert ex._ahead_due is None and ex._ahead_due_stats["delivered"] == 1
    assert ex.kv_ahead_effect()["kv_ahead_due"] == 1


def test_k3_race_with_the_ring_before_the_note_through_the_real_household(kw, monkeypatch):
    """The ring rung BEFORE the note (the thread's deliver found nothing due) is kept in the attempt window by the household: ring -> ring_keep_matching keeps a matching ring."""
    VH.reset_for_tests()
    VH.ring_reset()
    monkeypatch.setattr(ke, "_vramhaus_ring", VH.ring)
    ex = kw.ex
    _refuse(ex)                                           # inline: ended before the note -> delivered at the note -> ring("copies")
    assert VH._RING["rung"] and VH._RING["kind"] == "copies"
    assert VH.ring_keep_matching("copies") is True
    VH.reset_for_tests()
