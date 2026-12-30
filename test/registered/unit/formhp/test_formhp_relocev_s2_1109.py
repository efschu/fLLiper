# SPDX-License-Identifier: Apache-2.0
"""formhp-relocev-1109 S2 (D4, invariants I1 / I2 / I5 / I6; R2 of bewertung-lendband-copier-growmap-1109.md):
the SAFE POINT is physical -- lanes closed, ``next_layer`` 0, no RUN -- not the 2 x t_round time gate and not the in-flight drop; only the live-map edit (T6) waits
for the device; no blocking sync outside that edit; ``yield_to_kv`` waits for nothing.

Pinned (CPU only; the real ``CascadeSwapDriver`` methods on a driver built without its world, the wake step of ``formhp_cascade_wake`` on a scripted driver):
  * the time gate is gone with the switch on (a round just ran, lanes closed -> the step runs at once, no deadline) and is back with it off (both directions pinned);
  * an event during a running batch / a forward in flight is taken for every step that is NOT a live edit, and stays pending for one that is (``edit_ahead`` truth table);
  * a lane round mid-layer (next_layer != 0) -> no step, one lane deadline; the live edit never rides a step the safe point admitted as a non-edit
    (the flip job's LAND goes, the flip is the next step's);
  * the blanket ``predrain + synchronize`` runs for the live edit only (MUTANT: always -> caught); quiet vs not quiet: a non-quiet safe step is no round boundary
    (no ticks, no staging grant, ``_idle`` False -> the planning policy of before);
  * the flip's post-edit stream sync becomes the commit EVENT with lanes: apply (non-blocking) -> event -> digest from the host copy -> send -> control event, no
    ``stream.synchronize`` (``sync2_avoided``); without lanes the classic sync stays;
  * a new job's staging into the homes the last flip vacated waits for the commit event as an EVENT (query, fence thread, ``notify("fence")``), never a blocking wait;
  * R2: ``yield_to_kv`` returns at once (< 5 ms against a blocked staging thread), counts ``kv_cancel_nowait`` (``kv_cancel_wait`` 0); the thread's end rings
    ``notify("stopped")`` and the household ``ring("stopped")``; a refused room's wish keeps every non-room job from starting (the formb79 race closed by an event, not by
    time); the old wait is the switch-off path; the error-path recoveries wait ``_STOP_JOIN_S`` only;
  * ``send_ms`` p99, the ``safepoint=`` summary field, the ON line.
One file, plain pytest, never -n.
"""

from __future__ import annotations

import logging
import os
os.environ.setdefault("FLLIPER_FORMHP_CENTRAL_PLACE", "0")   # formhp-central-1118: these pin the OLD planners (the bisect path)
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_lendack as lendack  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_cascade_wake as cw  # noqa: E402
from flliper.srt.layers.moe import formhp_lane as fl  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (cw.SAFEPOINT_ENV, cw.CHAIN_ENV, cw.PIPELINE_ENV, "FLLIPER_FORMHP_COMMIT_EVENTS", "FLLIPER_FORMHP_SWAP_YIELD_WAIT_S"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sc, "idle_inflight_on", lambda: False)
    monkeypatch.setattr(sc, "_forward_in_flight", lambda s: False)
    sc._EVENTS["armed"] = None
    cw.reset_for_tests()
    fl.clear()
    vh.reset_for_tests()
    yield
    sc._EVENTS["armed"] = None
    cw.reset_for_tests()
    fl.clear()
    vh.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the wake step on a scripted driver
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Drv:
    IDLE = "idle"

    def __init__(self, edit=False, t_round=0.05):
        self.state = "staging_down"
        self.job = object()
        self.jobs_done = 0
        self._last_record_tick = None
        self._last_round_t = time.monotonic()      # a round JUST ran
        self.backlog = 0
        self.calls = []
        self.edit = edit
        self.executor = types.SimpleNamespace(tuner=None)
        self.settings = types.SimpleNamespace(seed_round_s=t_round)
        self.host = types.SimpleNamespace(next_layer=0)

    def edit_ahead(self):
        return self.edit

    def idle_tick(self, running=False, safe=False, device_busy=False):
        self.calls.append((running, safe, device_busy))
        if self.host.next_layer != 0:
            return True
        self.state = "committing" if self.state == "staging_down" else self.state
        return True


class _OldDrv(_Drv):
    edit_ahead = None      # a driver without the safe-point API: the old rules

    def idle_tick(self, running=False):
        self.calls.append((running,))
        return True


def _sched():
    return types.SimpleNamespace(running_batch=None, idle_sleeper=None)


def test_the_time_gate_is_gone_with_the_safepoint_and_back_without_it(monkeypatch):
    d = _Drv()
    cw.notify("ack")
    cw.step(_sched(), d, False, d.idle_tick, 0.05)
    assert d.calls == [(False, True, False)] and cw.counts()["timer_arms"] == 0 and cw.counts()["safe_steps"] == 1
    cw.reset_for_tests()
    monkeypatch.setenv(cw.SAFEPOINT_ENV, "0")           # the switch off IS the old code: the gate returns
    d2 = _OldDrv()
    cw.notify("ack")
    cw.step(_sched(), d2, False, d2.idle_tick, 0.05)
    assert d2.calls == [] and cw.counts()["timer_arms"] == 1 and cw.counts()["deferred_gate"] == 1


def test_a_driver_without_the_safepoint_api_keeps_the_old_gate():
    d = _OldDrv()
    cw.notify("ack")
    cw.step(_sched(), d, False, d.idle_tick, 0.05)
    assert d.calls == [] and cw.counts()["deferred_gate"] == 1


def test_an_event_during_a_running_batch_is_taken_unless_a_live_edit_is_due():
    d = _Drv(edit=False)
    cw.notify("ack")
    cw.step(_sched(), d, True, d.idle_tick, 0.05)       # running: a device in use
    assert d.calls == [(False, True, True)], "a non-edit step goes at once, the device busy"
    assert cw.counts()["kinds"].get("progress") == 1, "the 'ack' was taken; the only pending event is the step's own progress notify"
    cw.reset_for_tests()
    d2 = _Drv(edit=True)
    cw.notify("ack")
    cw.step(_sched(), d2, True, d2.idle_tick, 0.05)
    assert d2.calls == [] and cw.pending() == 1 and cw.counts()["edit_defer"] == 1, "a live edit waits: the event stays pending"
    cw.step(_sched(), d2, False, d2.idle_tick, 0.05)    # the device is free
    assert d2.calls == [(False, True, False)] and cw.counts()["kinds"].get("ack") == 1


def test_a_lane_round_mid_layer_is_no_step_and_arms_one_lane_deadline():
    d = _Drv()
    d.host.next_layer = 7
    cw.notify("ack")
    cw.step(_sched(), d, False, d.idle_tick, 0.01)
    c = cw.counts()
    # review-relocev-s0s3-1109 B4: NO deadline with the safe point (a deadline per round time over a whole lane-P pass = ~40 wakes); the lane's END rings
    assert c["lane_open_defer"] == 1 and c["timer_arms"] == 0 and d.state == "staging_down" and cw._S.get("lane_deferred") is True


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the real driver: edit_ahead, idle_tick
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _driver(state=None, **job_kw):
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
    d.job = types.SimpleNamespace(flip=False, land_sent=False, up=[], bup=[], path={}, id=3, moves=[(0, 1, 0, 0, 1, 2)], room=None, programs=[])
    for k, v in job_kw.items():
        setattr(d.job, k, v)
    d._cancel = False
    d._idle = False
    d.control = types.SimpleNamespace(acked=lambda: True)
    d._commit_pending = []
    d.commit_ev_stats = {"ev1": 0, "sync1": 0, "ev2": 0, "sync2": 0, "fences": 0, "fence_ms": 0.0}
    return d


def test_edit_ahead_truth_table():
    d = _driver()
    assert not d.edit_ahead()                                            # IDLE: a plan is no edit
    d.state = d.COMMITTING
    assert d.edit_ahead()                                                # a COMMIT part
    d.state = d.PREPARED
    assert not d.edit_ahead()                                            # _start_stage_up
    d.state = d.STAGING_DOWN
    d._done.clear()
    assert not d.edit_ahead()                                            # nothing to take until the staging event
    d._done.set()
    d.job.up = [1]
    assert not d.edit_ahead()                                            # PREPARE goes out, the job is PREPARED
    d.job.up = []
    assert d.edit_ahead()                                                # no peer half: straight to the commit
    d.job.up, d.job.path = [1], {"overlap": "on"}
    assert d.edit_ahead()
    d.state, d.job.path = d.STAGING_UP, {}
    d._done.clear()
    assert not d.edit_ahead()
    d._done.set()
    d.job.flip, d.job.land_sent = True, False
    assert not d.edit_ahead(), "a flip job whose LAND is not sent: this step sends the LAND (no map change)"
    d.job.land_sent = True
    assert d.edit_ahead(), "LAND sent: the next step is the flip"
    d.job.flip = False
    assert d.edit_ahead(), "a pair job: the commit part"
    d._cancel = True
    d.state = d.IDLE
    assert d.edit_ahead(), "yield_to_kv drops / flushes a job"
    d._cancel = False
    d._pf2b_swap = types.SimpleNamespace(state="commit_moved")
    assert d.edit_ahead(), "a PF2b place swap commits cells at its steps"
    d._pf2b_swap = types.SimpleNamespace(state="idle")
    assert not d.edit_ahead()


class _Sync:
    def __init__(self, monkeypatch):
        self.calls = []
        monkeypatch.setattr(sc._bs, "predrain", lambda dev, blocking=True: self.calls.append("predrain"))
        monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: self.calls.append("synchronize"))


def _idle_driver(monkeypatch, state, edit_job=None):
    d = _driver(state)
    d.device = torch.device("cuda", 0)
    seen = []
    d._advance = lambda: seen.append((d._idle, d._s2, d._dev_busy, d.ticks, d.idle_ticks))
    d.seen = seen
    return d


def test_the_blanket_sync_runs_for_the_live_edit_only(monkeypatch):
    sy = _Sync(monkeypatch)
    d = _idle_driver(monkeypatch, "staging_down")
    d.state = d.STAGING_DOWN
    d._done.clear()                                                      # staging: not an edit
    assert d.idle_tick(running=False, safe=True, device_busy=True)
    assert d.seen and sy.calls == [], "no blocking sync for a non-edit transition"
    d.seen.clear()
    d.state, d._done = d.COMMITTING, threading.Event()
    d._done.set()
    d.idle_tick(running=False, safe=True, device_busy=False)             # the live edit on an idle device: the sync stays (T6)
    assert d.seen and sy.calls == ["predrain", "synchronize"]


def test_mutant_the_blanket_sync_always_is_caught(monkeypatch):
    sy = _Sync(monkeypatch)
    d = _idle_driver(monkeypatch, "staging_down")
    d.state = d.STAGING_DOWN
    d._done.clear()
    d.edit_ahead = lambda: True                                          # the mutant: every transition counts as an edit -> the sync runs for a staging wait too
    d.idle_tick(running=False, safe=True, device_busy=False)
    with pytest.raises(AssertionError):
        assert sy.calls == [], "the real test: no sync for a non-edit transition"


def test_a_live_edit_with_the_device_busy_is_not_stepped_and_counted():
    d = _driver()
    d.state = d.COMMITTING
    called = []
    d._advance = lambda: called.append(1)
    busy = d.idle_tick(running=False, safe=True, device_busy=True)
    assert called == [] and busy and d.skips["edit_defer"] == 1


def test_lanes_open_means_no_step_whatever_the_gate():
    d = _driver()
    d.host.next_layer = 5
    called = []
    d._advance = lambda: called.append(1)
    assert d.idle_tick(running=False, safe=True, device_busy=False)
    assert called == []
    d.host.next_layer = 0
    d.idle_tick(running=False, safe=True, device_busy=False)
    assert called == [1]


def test_with_real_host_lanes_no_step_and_no_publish_attempt_while_a_lane_has_a_round_open():
    """R-L2 / I1: a COMMIT never goes while a lane round is open -- the safe-point step does not even try (the send gate is never refused: publish_refused stays 0)."""
    def rt():
        return types.SimpleNamespace(_cursor=types.SimpleNamespace(next_layer=0, round=0, broken=None), tier_map=types.SimpleNamespace(tier_of=types.SimpleNamespace(device=torch.device("cpu"))),
                                     exchange=types.SimpleNamespace(window=torch.zeros(4, dtype=torch.uint8), geometry=types.SimpleNamespace(max_decode_rows=4)))

    lanes = fl.HostLanes(rt(), rt())

    class _Host:
        def __init__(self):
            self.lanes = lanes

        @property
        def next_layer(self):
            return lanes.mid_round_layer()

    d = _driver()
    d.host = _Host()
    d.state = d.COMMITTING
    sent = []
    d._advance = lambda: sent.append(lanes.publish_block())               # what a COMMIT's send gate would ask
    lanes.begin(fl.LANE_D)
    assert d.idle_tick(running=False, safe=True, device_busy=False) and sent == []
    lanes.end(fl.LANE_D)
    d.idle_tick(running=False, safe=True, device_busy=False)
    assert sent == [None] and lanes.stats["publish_refused"] == 0, "the gate is clear at the moment the step runs"


def test_a_not_quiet_safe_step_is_no_round_boundary_and_keeps_the_planning_policy():
    d = _driver()
    seen = []
    d._advance = lambda: seen.append((d._idle, d._s2, d._dev_busy))
    d.state = d.STAGING_DOWN
    d._done.clear()
    d.idle_tick(running=False, safe=True, device_busy=True)             # a round ran a moment ago: NOT quiet
    assert seen == [(False, True, True)] and d.ticks == 0 and d.idle_ticks == 0 and not d._tick_ev.is_set()
    assert d._idle is False and d._s2 is False and d._dev_busy is False, "reset after the step"
    d._last_round_t = time.monotonic() - 10.0                            # quiet: two round times without a round
    seen.clear()
    d.idle_tick(running=False, safe=True, device_busy=False)
    assert seen == [(True, True, False)] and d.ticks == 1 and d.idle_ticks == 1 and d._tick_ev.is_set()


def test_without_the_safe_flag_the_old_gate_holds():
    d = _driver()
    called = []
    d._advance = lambda: called.append(1)
    d.state = d.STAGING_DOWN
    assert d.idle_tick(running=False) and called == [], "not quiet and not safe: the old two-round-times gate"
    d._last_round_t = time.monotonic() - 10.0
    d.idle_tick(running=False)
    assert called == [1]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the commit fence as an event
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Ev:
    def __init__(self, done=False):
        self.done = threading.Event()
        if done:
            self.done.set()
        self.syncs = 0

    def query(self):
        return self.done.is_set()

    def synchronize(self):
        self.syncs += 1
        self.done.wait(5.0)


def test_a_new_jobs_staging_waits_for_the_commit_event_as_an_event_not_a_blocking_wait():
    d = _driver()
    d._dev_busy = True
    ev = _Ev(done=False)
    d._commit_pending = [(ev, ())]
    d._commit_fence = lambda: (_ for _ in ()).throw(AssertionError("a blocking fence on the scheduler thread"))
    t0 = time.monotonic()
    d._advance()                                                         # IDLE, device busy, the flip's event open
    assert time.monotonic() - t0 < 0.2 and d.skips["fence_defer"] == 1
    assert cw.counts()["kinds"].get("fence") is None
    ev.done.set()                                                        # the commit's copies complete: the fence thread notifies
    t_end = time.monotonic() + 2.0
    while not cw.counts()["kinds"].get("fence") and time.monotonic() < t_end:
        time.sleep(0.002)
    assert cw.counts()["kinds"].get("fence") == 1 and ev.syncs == 1


def test_with_the_event_done_the_step_goes_on_and_a_non_idle_state_fences_as_before():
    d = _driver()
    d._dev_busy = True
    d._commit_pending = [(_Ev(done=True), ())]
    fenced = []
    d._commit_fence = lambda: fenced.append(1) or (_ for _ in ()).throw(StopIteration)
    with pytest.raises(StopIteration):
        d._advance()
    assert fenced == [1] and not d.skips.get("fence_defer")
    d2 = _driver(D.STAGING_UP)
    d2._dev_busy = True
    d2._commit_pending = [(_Ev(done=False), ())]
    d2._commit_fence = lambda: (_ for _ in ()).throw(StopIteration)
    with pytest.raises(StopIteration):
        d2._advance()                                                    # a running job's step: the classic (event-bounded) fence, not a deferral
    d3 = _driver()
    d3._dev_busy = False                                                 # the device idle: the classic fence too
    d3._commit_pending = [(_Ev(done=False), ())]
    d3._commit_fence = lambda: (_ for _ in ()).throw(StopIteration)
    with pytest.raises(StopIteration):
        d3._advance()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the flip's post-edit sync as an event; the LAND never rides a flip step
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Rec:
    def __init__(self):
        self.calls = []


@pytest.fixture
def fake_cuda(monkeypatch):
    rec = _Rec()

    class _Stream:
        def synchronize(self):
            rec.calls.append("stream.synchronize")

    class _Event:
        n = 0

        def __init__(self, *a, **k):   # review-relocev-s0s3-1109 B7: the commit events are ``Event(blocking=True)``
            _Event.n += 1
            self.id = _Event.n
            self.blocking = bool(k.get("blocking", False))

        def record(self):
            rec.calls.append(f"event{self.id}.record")

        def synchronize(self):
            rec.calls.append(f"event{self.id}.synchronize")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _Stream())
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(sc, "apply_cells", lambda m, cells, non_blocking=False: rec.calls.append("apply_cells:nb" if non_blocking else "apply_cells"))
    monkeypatch.setattr(sc, "tier_map_digest", lambda m, prefer_host=False: (rec.calls.append("digest:host" if prefer_host else "digest"), b"\0" * 8)[1])
    monkeypatch.setattr(sc, "_apply_nb_on", lambda: True)
    return rec


def _flip_driver(rec, lanes):
    d = _driver(D.STAGING_UP)
    d.job.ring, d.job.flip = True, True
    d.job.ring_cells = np.array([[0, 1, 1, 2, -1]], np.int32)
    d.job.fg_sent = d.job.fg_sending = False
    d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=[[0, 0]], slot_of=[[0, 0]], cpu_row=[[0, 0]]), tuner=None)
    d.live_map = types.SimpleNamespace(tier_of=types.SimpleNamespace(device=types.SimpleNamespace(type="cuda")))
    d._replay_tick = False
    d._note_record = lambda: rec.calls.append("note_record")
    d.records_sent = 0

    def send(cells, fp, kind=None, job=None):
        rec.calls.append("send")
        if lanes:
            rec.calls.append("ctrl-event")          # HostControl.after_send -> HostLanes.note_control_sent

    d.control = types.SimpleNamespace(acked=lambda: True, send=send, after_send=(lambda: None) if lanes else None)
    return d


def test_the_safe_point_flip_orders_by_event_with_lanes_and_syncs_without(fake_cuda):
    rec = fake_cuda
    fl.install_host(object())                                           # host lanes exist
    d = _flip_driver(rec, True)
    d._s2 = True
    d._flip_local_and_send(d.job)
    assert rec.calls == ["apply_cells:nb", "event1.record", "digest:host", "send", "ctrl-event", "note_record"], rec.calls
    assert "stream.synchronize" not in rec.calls and d.commit_ev_stats.get("sync2_avoided") == 1 and len(d._commit_pending) == 1
    # without lanes (or outside the safe-point step) the classic edit + sync stays
    rec.calls.clear()
    fl.clear()
    d2 = _flip_driver(rec, False)
    d2._s2 = True
    d2._flip_local_and_send(d2.job)
    assert rec.calls == ["apply_cells", "stream.synchronize", "digest", "send", "note_record"], rec.calls
    rec.calls.clear()
    fl.install_host(object())
    d3 = _flip_driver(rec, True)
    d3._s2 = False                                                       # a round-start tick without the replay: no event order claimed
    d3._flip_local_and_send(d3.job)
    assert "stream.synchronize" in rec.calls and not any(c.endswith(".record") for c in rec.calls)


def test_switch_zero_commit_events_keeps_the_sync(fake_cuda, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COMMIT_EVENTS", "0")
    fl.install_host(object())
    d = _flip_driver(fake_cuda, True)
    d._s2 = True
    d._flip_local_and_send(d.job)
    assert "stream.synchronize" in fake_cuda.calls and not d._commit_pending


def test_the_flip_job_sends_its_land_in_a_device_busy_step_but_the_flip_is_the_next_steps():
    d = _driver(D.STAGING_UP)
    d.job.flip, d.job.land_sent = True, False
    d.job.room = None
    order = []
    d._map_bound_drop = lambda job: False
    d._send_land = lambda: (order.append("land"), setattr(d.job, "land_sent", True), True)[2]
    d._commit_flip = lambda: order.append("flip")
    d.room_wanted = 0.0
    d._dev_busy = True
    d._commit_body()
    assert order == ["land"], "the LAND of a device-busy safe-point step is not followed by the flip in the same step"
    order.clear()
    d._commit_body()                                                     # next busy step: LAND already sent -- the flip is a live edit, it waits for the device (review B2)
    assert order == [] and d.skips["edit_defer"] == 1
    d._dev_busy = False
    d._commit_body()                                                     # the idle path / a round boundary: the flip
    assert order == ["land", "flip"]
    d2 = _driver(D.STAGING_UP)
    d2.job.flip, d2.job.land_sent, d2.job.room = True, False, None
    order2 = []
    d2._map_bound_drop = lambda job: False
    d2._send_land = lambda: (order2.append("land"), setattr(d2.job, "land_sent", True), True)[2]
    d2._commit_flip = lambda: order2.append("flip")
    d2.room_wanted = 0.0
    d2._dev_busy = False
    d2._commit_body()
    assert order2 == ["land", "flip"], "the idle path is unchanged: LAND then (if acked) the flip in one call"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# R2 -- yield_to_kv waits for nothing
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _yield_driver():
    d = _driver(D.STAGING_DOWN)
    d._done.clear()                                                      # the staging thread is mid-unit
    d._bg_error = d._up_error = None
    d._urgent_until = 0.0
    d.urgent_jobs = 0
    return d


def test_yield_to_kv_returns_at_once_against_a_blocked_staging_thread(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_YIELD_WAIT_S", "0.5")
    d = _yield_driver()
    t0 = time.perf_counter()
    why = d.yield_to_kv(protect=False)
    dt = time.perf_counter() - t0
    assert why is not None and "stopping" in why and dt < 0.005, (why, dt)
    assert d._cancel and d.skips["kv_cancel_nowait"] == 1 and d.skips.get("kv_cancel_wait", 0) == 0 and d.state == d.STAGING_DOWN


def test_mutant_the_old_wait_is_back_when_the_switch_is_off(monkeypatch):
    monkeypatch.setenv(cw.SAFEPOINT_ENV, "0")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_YIELD_WAIT_S", "0.2")
    d = _yield_driver()
    t0 = time.perf_counter()
    why = d.yield_to_kv(protect=False)
    dt = time.perf_counter() - t0
    assert why is not None and dt >= 0.18 and d.skips["kv_cancel_wait"] == 1 and "kv_cancel_nowait" not in d.skips
    with pytest.raises(AssertionError):
        assert dt < 0.005, "the real S2 test: no wait"


def test_the_staging_threads_end_rings_stopped_to_the_cascade_and_the_household(monkeypatch):
    d = _yield_driver()
    d._cancel = True
    d.settings.background = True
    d.device = None
    d._q = __import__("queue").Queue()
    d._up_q = __import__("queue").Queue()
    d._bg_error = d._up_error = None
    gate = threading.Event()
    d._q.put(lambda: gate.wait(5.0))
    rings = []
    monkeypatch.setattr(vh, "ring", lambda kind: rings.append(kind) or True)
    th = threading.Thread(target=d._worker, daemon=True)
    th.start()
    time.sleep(0.05)
    assert cw.counts()["kinds"].get("stopped") is None
    gate.set()                                                           # the unit ends
    t_end = time.monotonic() + 2.0
    while not cw.counts()["kinds"].get("stopped") and time.monotonic() < t_end:
        time.sleep(0.002)
    d._q.put(None)
    th.join(5)
    assert cw.counts()["kinds"].get("stopped") == 1 and "staged" not in cw.counts()["kinds"] and rings == ["stopped"]
    # and the retry succeeds: the same yield_to_kv now drops the job
    assert d._done.is_set()
    assert d.yield_to_kv(protect=False) is None and d.state == d.IDLE and d.skips["kv_cancel"] == 1


def test_a_not_cancelled_staging_end_is_the_staged_event_as_before(monkeypatch):
    d = _yield_driver()
    d._cancel = False
    d.settings.background = True
    d.device = None
    d._q = __import__("queue").Queue()
    d._up_q = __import__("queue").Queue()
    d._bg_error = d._up_error = None
    d._q.put(lambda: None)
    th = threading.Thread(target=d._worker, daemon=True)
    th.start()
    t_end = time.monotonic() + 2.0
    while not cw.counts()["kinds"].get("staged") and time.monotonic() < t_end:
        time.sleep(0.002)
    d._q.put(None)
    th.join(5)
    assert cw.counts()["kinds"].get("staged") == 1 and "stopped" not in cw.counts()["kinds"]


def test_the_refusal_text_is_a_physical_wait_the_household_rings_for():
    why = "the cascade's staging_down thread is stopping for the KV grow / chunk room"
    assert vh.classify_refusal(why) == "stopped"
    assert "stopped" in vh.PROGRESS_EVENT_KINDS and vh.progresses_without_rounds("stopped")
    assert vh.ring_matches("stopped", "stopped") and not vh.ring_matches("stopped", "ack")
    assert vh.REFUSAL_WAIT["stopped"] == vh.WAIT_STOPPED


def test_340_342_a_room_grow_refused_for_a_published_flip_is_held_only_beside_a_running_decode(monkeypatch):
    """Z1D95: 11 of 14 refused room grows read "ElasticRefused: the buffer-swap switch is published for a round head" and were no kind. (340) named it an
    EVENT kind; Z1D97 showed the cost: "room_refused kind=flip decode_live=0 ... Pass wartet", "room_granted kind=flip span_ms=2119" / 1345 /
    1855, "PFGAP pass=82 rows=228 ... queue_ms=2193.9" against 213-270 beside it -- without a decode the held pass IS the round that confirms the flip."""
    monkeypatch.delenv(vh.ROOM_WAIT_FLIP_ENV, raising=False)
    monkeypatch.delenv(vh.FLIP_HOLD_ENV, raising=False)
    why = ("ElasticRefused: the buffer-swap switch is published for a round head (a published flip is not dropped; confirmed when the cards acked) "
           "(lend cap 12595 MiB: vramhaus: room = measured need - free - pool)")
    assert vh.classify_refusal(why) == "flip"
    assert "flip" not in vh.PROGRESS_EVENT_KINDS and not vh.progresses_without_rounds("flip"), "(342) round-bound: only a round head confirms it"
    assert vh.ring_matches("flip", "flip") and not vh.ring_matches("flip", "ack") and not vh.ring_matches("mapup", "flip")
    assert vh.REFUSAL_WAIT["flip"] == vh.WAIT_FLIP and vh.flip_hold_ms() == vh.FLIP_HOLD_MS == 300.0
    # no decode: the pass runs -- also the narrow pass that does not fit (it is the round; as before (340))
    vh.reset_for_tests()
    h = vh.arm(0, 32607.0)
    wait, _bound, reason = h.room_refused("flip", False, rest_rows=293, phys_short="64 rows need 597 MiB, avail 325 MiB")
    assert wait is False and "gehalten" not in reason, reason
    # a decode runs, no span measured yet: a narrow pass that does NOT fit is held (bounded) -- the rounds bring the confirm, the ring ends the hold
    vh.reset_for_tests()
    h = vh.arm(0, 32607.0)
    wait, bound, reason = h.room_refused("flip", True, rest_rows=293, phys_short="64 rows need 597 MiB, avail 325 MiB")
    assert wait is True and float(bound) > 0.0 and "passt nicht" in reason, reason
    # the narrow passes measured (5 x 400 ms for this rest): without a decode still no hold -- the kind is round-bound
    monkeypatch.setattr(type(h), "narrow_pass_ms", lambda self: 400.0, raising=False)
    vh.reset_for_tests()
    h = vh.arm(0, 32607.0)
    wait, _bound, reason = h.room_refused("flip", False, rest_rows=293, phys_short="64 rows need 597 MiB, avail 325 MiB")
    assert wait is False and "kommt ohne Runde nicht voran und kein Decode läuft" in reason, reason
    # ... and beside a decode the hold is FLIP_HOLD_MS at most, never "the narrow passes for the rest" (2000 ms here)
    vh.reset_for_tests()
    h = vh.arm(0, 32607.0)
    wait, bound, reason = h.room_refused("flip", True, rest_rows=293)
    assert wait is True and float(bound) == vh.FLIP_HOLD_MS and "switch-confirmed" in reason and "Umschalt-Haltegrenze" in reason, (wait, bound, reason)
    vh.reset_for_tests()
    # the confirm of the cascade rings it
    src = open(sc.__file__).read()
    body = src[src.index('n_ = sk["nohalt_confirmed"]'):src.index('n_ = sk["nohalt_confirmed"]') + 700]
    assert '.ring("flip")' in body
    monkeypatch.setenv(vh.FLIP_HOLD_ENV, "120")
    assert vh.flip_hold_ms() == 120.0
    monkeypatch.setenv(vh.ROOM_WAIT_FLIP_ENV, "0")
    assert vh.classify_refusal(why) is None, "the switch: no kind, the narrow pass runs as before"


def test_a_refused_rooms_wish_keeps_every_non_room_job_from_starting():
    """The formb79 race (the repair window had the next job staging before the room retried) is closed by the room-want hold, not by waiting: while the wish is open the
    IDLE step plans nothing -- no back, LFU or ring job -- and a room job is exempt."""
    d = _driver()
    d.settings = types.SimpleNamespace(lfu=False, adapt_every=1)
    d._nan_incident_busy = d._audit_busy = False
    d.hold = None
    planned = []
    d._plan = lambda: planned.append(1)
    d.drift_check = lambda: None
    d._pf2b_swap = None
    d._prerow = None
    lendack.want(d)                                                      # a chunk room was refused: its wish stands
    assert float(d.room_wanted) > 0.0
    d._advance()
    assert planned == [] and d.skips.get("room_want_job") == 1
    lendack.next_decision(d)                                             # the room asks again: its hold of the previous refusal ends
    assert float(d.room_wanted) == 0.0
    d._advance()
    assert planned == [1], "the wish gone (granted or the prefill left): planning resumes at the next event"
    # a room job is the wish's own job: never held
    assert lendack.defer(types.SimpleNamespace(room_wanted=time.monotonic(), skips={}), "job", types.SimpleNamespace(room="out")) is False


def test_the_error_path_recoveries_wait_only_the_short_stop_join(monkeypatch):
    assert sc._stop_join_s() == sc._STOP_JOIN_S == 0.05
    monkeypatch.setenv(cw.SAFEPOINT_ENV, "0")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_YIELD_WAIT_S", "0.5")
    assert sc._stop_join_s() == 0.5
    src = open(sc.__file__).read()
    body = src[src.index("    def yield_to_kv"):src.index("    def yield_to_kv") + 9000]
    i = body.index("self._done.wait(_yield_wait_s())")
    assert "if not _cw_safepoint_on():" in body[max(0, i - 1500):i], "the old wait stays only under the switch-off path"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# instruments
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_send_ms_p99_and_the_safepoint_summary_field():
    sys_path = os.path.dirname(os.path.abspath(__file__))
    import sys

    sys.path.insert(0, sys_path)
    import test_formhp_pdconc_fixlane_1030 as fx

    rig = fx._PeerRig()
    rig.publish(fx.KIND_PREPARE, job=1)
    assert len(rig.host.send_ms) == 1 and rig.host.send_ms_p99() >= 0.0
    d = _driver()
    d.control = rig.host
    d.skips.update(edit_defer=2, fence_defer=1, kv_cancel_nowait=3, pipelined=4)
    d.commit_ev_stats["sync2_avoided"] = 5
    txt = d._safepoint_fmt()
    assert txt.startswith("on:") and "edit_defer=2" in txt and "fence_defer=1" in txt and "sync2_avoided=5" in txt and "kv_cancel_nowait=3" in txt \
        and "kv_cancel_wait=0" in txt and "pipelined=4" in txt and "send_ms_p99=" in txt, txt


def test_the_on_line_names_the_safepoint_the_chain_and_the_pipeline(caplog):
    caplog.set_level(logging.INFO, logger=cw.logger.name)
    cw.fallback(None)
    msgs = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("FORMHP-CASCADE-WAKE SAFEPOINT ON") and "CHAIN ON" in m and "PIPELINE ON" in m for m in msgs), msgs


def test_the_effect_carries_the_safepoint_counters():
    cw.notify("ack")
    d = _Drv()
    cw.step(_sched(), d, False, d.idle_tick, 0.05)
    e = cw.effect()
    assert e["safe_steps"] == 1.0 and "edit_defer" in e and "lane_open_defer" in e and "chain_extra" in e
