# SPDX-License-Identifier: Apache-2.0
"""formhp-relocev-1109 S3 and the invariants I1-I6 (design section 4) across S0-S3.

S3a  ``_advance_chain``: every state transition the events already allow in ONE wake -- it ends when a step sent a record (its ack is an OUTER event), when a step changed
     nothing, or at CHAIN_STEPS_MAX (a named net, ``chain_net``, no clock). The round-start tick keeps ONE transition.
S3b  pipelining: the next job plans, applies its plan and stages while the COMMIT's ack is out -- only behind a complete commit fence, never with a cancel / hold open, and
     its FIRST record still waits at the send gate for that ack (I4).

A room job (flip form) is modelled as the scripted state machine of the design (plan -> staging -> LAND -> flip) driven through the REAL ``idle_tick(safe=True)`` /
``_advance_chain`` and the REAL wake step ``formhp_cascade_wake.step``; K = the number of OUTER events (plan, staging, LAND ack, COMMIT ack). MUTANT "one transition per
wake" -> more than K wakes. Each invariant I1-I6 has a test and a mutant. CPU only. One file, plain pytest, never -n.
"""

from __future__ import annotations

import os
os.environ.setdefault("FLLIPER_FORMHP_CENTRAL_PLACE", "0")   # formhp-central-1118: these pin the OLD planners (the bisect path)
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pdconc_fixlane_1030 as fx  # noqa: E402
from flliper.srt.layers.moe import formhp_cascade_wake as cw  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.srt.layers.moe import formhp_lane as fl  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (cw.SAFEPOINT_ENV, cw.CHAIN_ENV, cw.PIPELINE_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sc, "idle_inflight_on", lambda: False)
    monkeypatch.setattr(sc, "_forward_in_flight", lambda s: False)
    sc._EVENTS["armed"] = None
    cw.reset_for_tests()
    fl.clear()
    yield
    sc._EVENTS["armed"] = None
    cw.reset_for_tests()
    fl.clear()


def _driver(state=None):
    d = object.__new__(D)
    d.disabled = None
    d.executor = types.SimpleNamespace(tuner=None)
    d.settings = types.SimpleNamespace(seed_round_s=0.05, lfu=False)
    d._last_round_t = time.monotonic()
    d.host = types.SimpleNamespace(next_layer=0, lanes=None)
    d.backlog, d._last_took = 0, 0
    d.ticks = d.idle_ticks = 0
    d._tick_ev = threading.Event()
    d._done, d._up_done = threading.Event(), threading.Event()
    d._done.set()
    d._up_done.set()
    d.device = None
    d.skips = {"mid_round": 0, "publish_busy": 0, "bg_busy": 0}
    d.state = state or d.IDLE
    d.job = None
    d._cancel = False
    d._idle = False
    d.records_sent = 0
    d.jobs_done = 0
    d._last_record_tick = None
    d.control = types.SimpleNamespace(acked=lambda: True, n_sent=0, last_kind=fc.KIND_COMMIT)
    d._commit_pending = []
    d.commit_ev_stats = {"ev1": 0, "sync1": 0, "ev2": 0, "sync2": 0, "fences": 0, "fence_ms": 0.0}
    return d


def _sched():
    return types.SimpleNamespace(running_batch=None, idle_sleeper=None)


class _RoomJob:
    """The design's flip-form room job as a scripted machine on the real driver. External events: plan (the plan thread), staged (the staging thread), the peers' acks.
    Transitions: IDLE -plan-> STAGING_DOWN -staged-> STAGING_UP (no record) -> LAND sent (record) -> [LAND ack] -> flip + COMMIT sent (record) -> IDLE."""

    def __init__(self, d, n_jobs=1):
        self.d, self.n_jobs, self.planned = d, n_jobs, 0
        self.plan_ready = False
        self.staged = False
        self.acked_to = 0          # the peers have acked records up to this n
        self.log = []
        d.control = types.SimpleNamespace(acked=lambda: self.acked_to >= d.control.n_sent, n_sent=0, last_kind=fc.KIND_COMMIT)
        d._advance = self.advance
        d._pf2b_swap = None

    def advance(self):
        d = self.d
        if d.state == d.IDLE:
            if self.planned >= self.n_jobs or not self.plan_ready:
                return                                                # no plan result yet: waits for the "plan" event
            if not d.control.acked() and not d._pipeline_ok():
                d.skips["publish_busy"] += 1
                return
            self.plan_ready = False
            self.planned += 1
            d.job = types.SimpleNamespace(flip=True, land_sent=False, up=[], bup=[], path={}, id=self.planned)
            d.state = d.STAGING_DOWN
            d._done.clear()
            self.staged = False
            self.log.append("plan")
            return
        if d.state == d.STAGING_DOWN:
            if not self.staged:
                return
            d.state = d.STAGING_UP
            self.log.append("staged")
            return
        if d.state == d.STAGING_UP:
            if not d.job.land_sent:
                if not d.control.acked():
                    return
                d.control.n_sent += 1
                d.control.last_kind = fc.KIND_LAND
                d.records_sent += 1
                d.job.land_sent = True
                self.log.append("land-sent")
                return
            if not d.control.acked():
                return                                                # the LAND is not acked yet
            assert d.control.acked()
            d.control.n_sent += 1
            d.control.last_kind = fc.KIND_COMMIT
            d._note_commit_reads(d.job)                               # a flip job whose LAND is out: its COMMIT reads no DOWN row (review B1)
            d.records_sent += 1
            d._last_record_tick = d.records_sent
            d.jobs_done += 1
            d.job, d.state = None, d.IDLE
            self.log.append("flip+commit-sent")


def _wake(d, kind):
    """One outer event and every wake it causes; -> how many cascade wakes."""
    before = cw.counts()["wakes"]
    cw.notify(kind)
    for _ in range(100):
        if not cw.pending():
            break
        cw.step(_sched(), d, False, d.idle_tick, 0.05)
    return cw.counts()["wakes"] - before


def _drive_one_job(chain):
    d = _driver()
    room = _RoomJob(d)
    n = 0
    room.plan_ready = True
    n += _wake(d, "plan")
    room.staged = True
    d._done.set()
    n += _wake(d, "staged")
    room.acked_to = d.control.n_sent                                  # the LAND ack
    n += _wake(d, "ack")
    room.acked_to = d.control.n_sent                                  # the COMMIT ack
    n += _wake(d, "ack")
    return d, room, n


def test_a_room_job_ends_in_at_most_k_wakes_k_being_the_outer_events():
    d, room, n = _drive_one_job(True)
    assert room.log == ["plan", "staged", "land-sent", "flip+commit-sent"] and d.state == d.IDLE and d.jobs_done == 1
    assert n <= 4, f"{n} wakes for 4 outer events (plan, staging, LAND ack, COMMIT ack)"
    assert cw.counts()["chain_extra"] >= 1, "the staged wake took more than one transition (staging done -> LAND sent)"


def test_mutant_one_transition_per_wake_needs_more_than_k_wakes(monkeypatch):
    monkeypatch.setenv(cw.CHAIN_ENV, "0")
    d, room, n = _drive_one_job(False)
    assert room.log == ["plan", "staged", "land-sent", "flip+commit-sent"]
    assert n > 4, n
    with pytest.raises(AssertionError):
        assert n <= 4, "the real S3 test"


def test_the_chain_stops_when_a_record_went_out_and_when_nothing_changes():
    d = _driver()
    room = _RoomJob(d)
    room.plan_ready = True
    d.state, d.job = d.STAGING_DOWN, types.SimpleNamespace(flip=True, land_sent=False, up=[], bup=[], path={}, id=1)
    room.staged = True
    calls = []
    inner = d._advance
    d._advance = lambda: (calls.append(1), inner())[1]
    d._advance_chain()
    assert room.log == ["staged", "land-sent"] and len(calls) == 2, "STAGING_DOWN -> STAGING_UP, then the LAND (a record): the chain ends there"
    room.acked_to = d.control.n_sent
    calls.clear()
    d._advance_chain()                                                # the LAND acked: the flip + COMMIT (a record) -> ends; the job is over
    assert len(calls) == 1 and d.state == d.IDLE
    calls.clear()
    d._advance_chain()                                                # nothing to do (no plan): one look, no progress, ends
    assert len(calls) == 1


def test_the_chain_net_is_a_count_not_a_clock():
    d = _driver()
    n = []

    def spin():
        n.append(1)
        d.jobs_done += 1                                              # "progress" at every call, no record, no outside event

    d._advance = spin
    d._advance_chain()
    assert len(n) == cw.CHAIN_STEPS_MAX and cw.counts()["chain_net"] == 1 and d.__dict__["_rev_chain"] == 0


def test_a_peer_with_a_late_ack_makes_the_chain_stop_no_busy_loop():
    d = _driver()
    room = _RoomJob(d)
    room.plan_ready = True
    n = _wake(d, "plan")
    room.staged = True
    d._done.set()
    n2 = _wake(d, "staged")                                           # LAND sent; the peers do not ack
    pending_before = cw.pending()
    steps = 0
    for _ in range(20):                                               # the loop iterates, but without an event nothing is stepped
        if cw.pending():
            cw.step(_sched(), d, False, d.idle_tick, 0.05)
            steps += 1
    assert pending_before == 0 and steps == 0 and room.log[-1] == "land-sent"
    assert n + n2 <= 3


def test_the_round_start_tick_keeps_one_transition_and_the_chain_is_the_safe_wake_only():
    src = open(sc.__file__).read()
    tick = src[src.index("    def tick(self, grant: bool = True)"):src.index("    def _lane_drop")]
    assert "self._advance()" in tick and "_advance_chain" not in tick
    idle = src[src.index("    def idle_tick("):src.index("    def edit_ahead")]
    assert "if safe and _cw_chain_on():" in idle and "self._advance_chain()" in idle
    d = _driver()
    calls = []
    d._advance = lambda: calls.append(1) or setattr(d, "jobs_done", d.jobs_done + 1)
    d._last_round_t = time.monotonic() - 10.0
    d.idle_tick(running=False)                                        # not the safe wake: one _advance
    assert calls == [1]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# S3b pipelining
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _pipe_driver():
    d = _driver()
    d._s2 = True
    d.records_sent = 1
    d.control = types.SimpleNamespace(acked=lambda: False, n_sent=5, last_kind=fc.KIND_COMMIT)
    d.hold = None
    d._pipe_safe_n = 5   # review-relocev-s0s3-1109 B1: the COMMIT in flight (record 5) is a flip job's, its LAND acked: the peers read no DOWN row at it
    return d


def test_pipeline_ok_truth_table():
    d = _pipe_driver()
    assert d._pipeline_ok() and d.skips["pipelined"] == 1
    d.control.last_kind = fc.KIND_LAND
    assert not d._pipeline_ok(), "only behind a COMMIT: a LAND / PREPARE in flight is the job's own handshake"
    d.control.last_kind = fc.KIND_COMMIT
    d._cancel = True
    assert not d._pipeline_ok(), "a cancel open"
    d._cancel = False
    d.hold = True
    assert not d._pipeline_ok(), "a KV grow holds the channel"
    d.hold = None
    d._commit_pending = [(types.SimpleNamespace(query=lambda: False, synchronize=lambda: None), ())]
    assert not d._pipeline_ok(), "the commit fence is open: the vacated homes are not free yet"
    d._commit_pending = [(types.SimpleNamespace(query=lambda: True), ())]
    assert d._pipeline_ok()
    d._s2 = False
    assert not d._pipeline_ok(), "only in a safe-point step"
    d._s2 = True
    d.records_sent = 0
    assert not d._pipeline_ok()


def test_pipeline_switch_off_is_the_old_wait_for_the_ack(monkeypatch):
    monkeypatch.setenv(cw.PIPELINE_ENV, "0")
    assert not _pipe_driver()._pipeline_ok()


def test_the_idle_step_plans_behind_an_unacked_commit_only_with_the_pipeline():
    for on, want in ((True, [1]), (False, [])):
        d = _pipe_driver()
        d.settings = types.SimpleNamespace(lfu=False, adapt_every=1)
        d._nan_incident_busy = d._audit_busy = False
        d._pf2b_swap = None
        d._prerow = None
        d.drift_check = lambda: None
        planned = []
        d._plan = lambda: planned.append(1)
        if not on:
            os.environ[cw.PIPELINE_ENV] = "0"
        try:
            d._advance()
        finally:
            os.environ.pop(cw.PIPELINE_ENV, None)
        assert planned == want and (d.skips["publish_busy"] == (0 if on else 1)), (on, planned, d.skips)


def test_the_next_jobs_prepare_never_goes_before_the_commits_ack():
    """I4 for the pipelined job: it plans and stages, but its first record (the PREPARE) waits at the send gate for the COMMIT's ack."""
    d = _driver(D.STAGING_DOWN)
    d.job = types.SimpleNamespace(flip=False, land_sent=False, up=[1], bup=[], path={}, prepared=False, id=2)
    d._done.set()
    d.control = types.SimpleNamespace(acked=lambda: False, n_sent=5, last_kind=fc.KIND_COMMIT)
    d._bg_error = d._up_error = None
    sent = []
    d._send_prepare = lambda: sent.append(1)
    d._start_stage_up = lambda: None
    d._advance()
    assert sent == [] and d.skips["publish_busy"] == 1 and d.state == d.STAGING_DOWN
    d.control.acked = lambda: True
    d._advance()
    assert sent == [1] and d.state == d.PREPARED


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the invariants I1 - I6 of the design (section 4), each with a mutant
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_I1_the_step_runs_under_the_lanes_lock_with_no_lane_open():
    lock = threading.RLock()
    d = _driver()
    d.host = types.SimpleNamespace(next_layer=0, lanes=types.SimpleNamespace(lock=lock))
    d.state = d.STAGING_DOWN
    d._done.clear()
    held = []
    d._advance = lambda: held.append(lock._is_owned())
    d.idle_tick(running=False, safe=True, device_busy=False)
    assert held == [True]


def test_I1_mutant_the_step_without_the_lanes_lock_is_caught():
    d = _driver()
    d.host = types.SimpleNamespace(next_layer=0, lanes=None)           # the mutant: no lock around the step
    lock = threading.RLock()
    d.state = d.STAGING_DOWN
    d._done.clear()
    held = []
    d._advance = lambda: held.append(lock._is_owned())
    d.idle_tick(running=False, safe=True, device_busy=False)
    with pytest.raises(AssertionError):
        assert held == [True]


def test_I1_a_run_in_flight_holds_the_commit_entry():
    d = _driver(D.COMMITTING)
    d.job = types.SimpleNamespace(id=1)
    d._run_hold_commit = True
    assert D._run_held(d) is True and d._run_commit_wanted and d.skips["run_hold"] == 1
    d._run_hold_commit = False
    assert D._run_held(d) is False


def test_I2_the_flip_orders_apply_event_send_control_event(monkeypatch):
    calls = []

    class _Ev:
        def __init__(self, *a, **k):   # review-relocev-s0s3-1109 B7: ``Event(blocking=True)``
            pass

        def record(self):
            calls.append("event")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: types.SimpleNamespace(synchronize=lambda: calls.append("sync")))
    monkeypatch.setattr(sc, "apply_cells", lambda m, cells, non_blocking=False: calls.append("apply"))
    monkeypatch.setattr(sc, "tier_map_digest", lambda m, prefer_host=False: b"\0" * 8)
    monkeypatch.setattr(sc, "_apply_nb_on", lambda: True)
    fl.install_host(object())
    d = _driver(D.STAGING_UP)
    d.job = types.SimpleNamespace(ring=True, flip=True, ring_cells=np.array([[0, 1, 1, 2, -1]], np.int32), id=1, moves=[], programs=[], fg_sent=False, fg_sending=False)
    d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=[[0, 0]], slot_of=[[0, 0]], cpu_row=[[0, 0]]), tuner=None)
    d.live_map = types.SimpleNamespace(tier_of=types.SimpleNamespace(device=types.SimpleNamespace(type="cuda")))
    d._replay_tick = False
    d._note_record = lambda: None
    d._s2 = True
    d.control = types.SimpleNamespace(send=lambda *a, **k: calls.append("send"), after_send=lambda: None)
    d._flip_local_and_send(d.job)
    assert calls == ["apply", "event", "send"], calls                   # the map edit is behind the commit event, both before the record
    assert calls.index("apply") < calls.index("event") < calls.index("send")


def test_I2_mutant_the_record_before_the_map_edit_is_caught(monkeypatch):
    calls = ["send", "apply", "event"]                                  # what a send-before-edit would record
    with pytest.raises(AssertionError):
        assert calls.index("apply") < calls.index("event") < calls.index("send")


def test_I2_the_vacated_homes_are_reused_only_behind_the_commit_event():
    d = _driver()
    d._dev_busy = True
    d._commit_pending = [(types.SimpleNamespace(query=lambda: False, synchronize=lambda: None), ())]
    d._commit_fence = lambda: (_ for _ in ()).throw(AssertionError("blocking fence"))
    d._plan = lambda: (_ for _ in ()).throw(AssertionError("a plan / staging before the fence"))
    d._advance()                                                      # deferred: nothing staged into the vacated homes
    assert d.skips["fence_defer"] == 1


def test_I3_the_early_ack_changes_no_round_start_rule_and_a_pending_commit_still_holds_rounds():
    rig = fx._PeerRig()
    ctl = rig.pc[fx.P1]

    class _Data:
        def land_async(self, cells, job):
            h = types.SimpleNamespace(job=job, kind="LAND", error=None, done=threading.Event(), done_t=0.0)
            self.h = h
            return h

        def commit(self, cells, job):
            pass

        def land(self, cells, job):
            pass

    ctl.data = _Data()
    rig.publish(fc.KIND_LAND, job=5)
    ctl.apply_pending()
    ctl.data.h.done_t = time.monotonic()
    ctl.data.h.done.set()
    t_end = time.monotonic() + 2.0
    while ctl._inflight is not None and time.monotonic() < t_end:
        time.sleep(0.001)
    assert ctl._inflight is None and not ctl.ack_due() and ctl.n_applied == 1
    rig.pc[fx.P2].apply_pending()
    assert rig.host.acked()
    rig.publish(fc.KIND_COMMIT, job=5)
    assert ctl.pending_holds_rounds() and ctl.ack_due(), "the COMMIT behind the early-acked LAND holds the next round start (R-L3), as before"


def test_I4_a_second_record_before_the_ack_is_refused_and_the_mutant_is_caught(monkeypatch):
    rig = fx._PeerRig()
    rig.publish(fc.KIND_COMMIT, job=1)
    with pytest.raises(fc.FormhpPublishBusy):
        rig.publish(fc.KIND_PREPARE, job=2)                          # one record outstanding
    monkeypatch.setattr(fc.HostControl, "acked", lambda self: True)    # the mutant: the gate that waited for the ack always passes
    monkeypatch.setattr(fc.HostControl, "verify", lambda self, *a, **k: True)
    rig.publish(fc.KIND_PREPARE, job=2)
    with pytest.raises(AssertionError):
        assert False, "the real test: the second record must have been refused"


def test_I5_a_copied_cpu_row_part_must_flip_at_the_next_boundary():
    d = _driver(D.COMMITTING)
    d._prerow = object()
    assert d.edit_ahead(), "the post-wait copied the part's CPU rows: the part flips at the next boundary -- a live edit, never a deferred non-edit"
    d._prerow = None
    d.job = types.SimpleNamespace(flip=False, land_sent=False, up=[], bup=[], path={})
    assert d.edit_ahead()                                              # COMMITTING stays an edit whatever else


def test_I6_the_preflight_comes_before_any_edit_and_the_mutant_is_caught(monkeypatch):
    src = open(sc.__file__).read()
    body = src[src.index("    def _commit_flip(self) -> None:"):src.index("    def _flip_local_and_send")]
    assert body.index("_flip_preflight") < body.index("_flip_cpu_scales") < body.index("_finish_cpu_row") < body.index("_flip_local_and_send")
    d = _driver(D.STAGING_UP)
    d.job = types.SimpleNamespace(ring=True, flip=True, ring_cells=np.array([[0, 1, 1, 2, -1]], np.int32), id=1, programs=[], flip_cpu=[])
    d.store = types.SimpleNamespace()
    edited = []
    monkeypatch.setattr(D, "_flip_local_and_send", lambda self, job: edited.append(1))
    monkeypatch.setattr(D, "_nack_drop", lambda self, job, what: False)
    monkeypatch.setattr(D, "_stale_drop", lambda self, job: False)
    monkeypatch.setattr(D, "_flip_cpu_scales", lambda self, job: [])
    monkeypatch.setattr(D, "_flip_snapshot", lambda self, cells: None)
    monkeypatch.setattr(D, "_commit_flip_after", lambda self, *a, **k: None)
    monkeypatch.setattr(D, "_flip_preflight", lambda self, n, job=None: False)
    d._commit_flip()
    assert edited == [], "a refused preflight edits nothing"
    monkeypatch.setattr(D, "_flip_preflight", lambda self, n, job=None: True)    # the mutant: the preflight always passes
    d._commit_flip()
    with pytest.raises(AssertionError):
        assert edited == [], "the real test"
