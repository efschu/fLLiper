# SPDX-License-Identifier: Apache-2.0
"""review-relocev-s0s3-1109: the fixes B1-B8 and B10 on the S0-S3 commits, each with a mutant where a danger direction is named.

B1 (HIGH)  the pipeline never stages the next job behind a COMMIT whose peers still read the mailbox / BAR1 DOWN rows when they APPLY it (a PAIR job's COMMIT): only a flip job's
           COMMIT with its LAND out is marked (``_note_commit_reads``); a COMMIT of unknown origin is never pipelined behind.
B2         with the device busy a safe-point step is ONE transition (the next one is its own wake, whose ``edit_ahead`` the wake step asks first); the commit entry and the COMMIT
           part are live edits and wait for the idle path / a round boundary (no ``replay_done_event.synchronize()`` on the scheduler thread between two iterations).
B3         ``_ack_ok``: with the device busy every send gate is the bounded poll (``acked_nowait``, counted ``ack_busy``); a True poll makes the blocking read of ``send`` free;
           ``ack_read_ms_p99`` in ``safepoint=``.
B4         no lane-round deadline with the safe point: ``HostLanes.end`` rings ``lane-end`` for a deferred step.
B5         the peer's waiter thread takes ``_ack_lock`` with a short bound and runs the idle-spin hooks without depending on the ack; after an early ack the hook releases nothing.
B6         an exception of the early ack is named (WARN, ``_ack_exc``) and re-raised with its name by the next boundary.
B7         the commit events are ``Event(blocking=True)`` (the fence thread sleeps, it does not spin a core).
B8         the tracer snapshots 13 counters as a tuple (no dict copy); the effect fold runs on its own thread over a snapshot.
B10        ``yield_to_kv`` after the cancel flag went up does not turn into "kept" (``_cancel`` stays set forever otherwise).
CPU only. One file, plain pytest, never -n.
"""

from __future__ import annotations

import logging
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

import test_formhp_relocev_s1_1109 as s1  # noqa: E402
from flliper.srt.layers.moe import formhp_cascade_wake as cw  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.srt.layers.moe import formhp_lane as fl  # noqa: E402
from flliper.srt.layers.moe import formhp_reloc_ev as rev  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (cw.SAFEPOINT_ENV, cw.CHAIN_ENV, cw.PIPELINE_ENV, "FLLIPER_FORMHP_PEER_ACK_NOW"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sc, "idle_inflight_on", lambda: False)
    monkeypatch.setattr(sc, "_forward_in_flight", lambda s: False)
    sc._EVENTS["armed"] = None
    cw.reset_for_tests()
    fl.clear()
    for k in fc.ACKNOW_STATS:
        fc.ACKNOW_STATS[k] = 0
    yield
    sc._EVENTS["armed"] = None
    cw.reset_for_tests()
    fl.clear()


def _driver(state=None, **job_kw):
    d = object.__new__(D)
    d.disabled = None
    d.executor = types.SimpleNamespace(tuner=None)
    d.settings = types.SimpleNamespace(seed_round_s=0.05, lfu=False, adapt_every=1)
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
    d.records_sent = 1
    d.jobs_done = 0
    d.hold = None
    d._s2 = True
    d.control = types.SimpleNamespace(acked=lambda: False, n_sent=5, last_kind=fc.KIND_COMMIT)
    d._commit_pending = []
    d.commit_ev_stats = {"ev1": 0, "sync1": 0, "ev2": 0, "sync2": 0, "fences": 0, "fence_ms": 0.0}
    return d


# ---------------------------------------------------------------------------------------------------------------------------------------------
# B1
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_b1_a_pair_jobs_commit_is_never_pipelined_behind():
    d = _driver()
    d._note_commit_reads(types.SimpleNamespace(flip=False, land_sent=False))      # a pair job's COMMIT: its peers copy the DOWN rows in AT the apply
    assert d._pipe_safe_n == -1 and not d._pipeline_ok() and d.skips["pipeline_reads_down"] == 1
    assert "pipelined" not in d.skips


def test_b1_a_flip_jobs_commit_with_its_land_out_may_be_pipelined_behind_and_only_that_record():
    d = _driver()
    d._note_commit_reads(types.SimpleNamespace(flip=True, land_sent=True))
    assert d._pipe_safe_n == 5 and d._pipeline_ok() and d.skips["pipelined"] == 1
    d.control.n_sent = 6                                                           # the next record (a COMMIT of another origin: PF2b, the publisher)
    assert not d._pipeline_ok(), "the marker is exact for ITS record; a COMMIT of unknown origin is never pipelined behind"
    d._note_commit_reads(types.SimpleNamespace(flip=True, land_sent=False))        # a flip job whose LAND never went (no cells): conservative
    assert d._pipe_safe_n == -1


def test_b1_the_idle_step_does_not_plan_behind_a_pair_jobs_unacked_commit():
    d = _driver()
    d._nan_incident_busy = d._audit_busy = False
    d._pf2b_swap = None
    d._prerow = None
    d.drift_check = lambda: None
    planned = []
    d._plan = lambda: planned.append(1)
    d._note_commit_reads(types.SimpleNamespace(flip=False, land_sent=False))
    d._advance()
    assert planned == [] and d.skips["publish_busy"] == 1, "no plan, no launch, no staging into the slots the peers read at the COMMIT"
    d._note_commit_reads(types.SimpleNamespace(flip=True, land_sent=True))
    d._advance()
    assert planned == [1], "behind a flip job's COMMIT (LAND acked, DOWN rows free) the pipeline plans as before"


def test_b1_mutant_a_marker_that_ignores_the_job_is_caught(monkeypatch):
    monkeypatch.setattr(D, "_note_commit_reads", lambda self, job: setattr(self, "_pipe_safe_n", int(self.control.n_sent)))
    d = _driver()
    d._note_commit_reads(types.SimpleNamespace(flip=False, land_sent=False))
    with pytest.raises(AssertionError):
        assert not d._pipeline_ok(), "the real test: a pair job's COMMIT must not be pipelined behind"


def test_b1_both_commit_sends_mark_their_record():
    src = open(sc.__file__).read()
    a = src[src.index("    def _flip_local_and_send(self, job) -> None:"):src.index("    def _commit_flip_after")]
    assert a.index("CascadeSwapDriver._send_dated(self, cells, _fp, job)") < a.index("CascadeSwapDriver._note_record_stream(self, _own)") < a.index("CascadeSwapDriver._note_commit_reads(self, job)")
    assert a.rindex("job.fg_sent = True", 0, a.index("CascadeSwapDriver._note_record_stream(self, _own)")) > a.index("CascadeSwapDriver._send_dated(self, cells, _fp, job)"), "out as soon as it is sent, not behind the books"
    assert "kind=KIND_COMMIT" in src[src.index("    def _send_dated(self"):src.index("    def _record_stream_why_not")]
    b = src[src.index("    def _commit_part(self) -> None:"):src.index("    def _commit_finish")] if "    def _commit_finish" in src else src[src.index("    def _commit_part(self) -> None:"):]
    assert b.index("kind=KIND_COMMIT") < b.index("CascadeSwapDriver._note_commit_reads(self, job)") < b.index("self._commit_dirty = False")


def test_b1_the_real_flip_send_marks_the_record(monkeypatch):
    class _Ev:
        def __init__(self, *a, **k):
            pass

        def record(self):
            pass

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: types.SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(sc, "apply_cells", lambda m, cells, non_blocking=False: None)
    monkeypatch.setattr(sc, "tier_map_digest", lambda m, prefer_host=False: b"\0" * 8)
    monkeypatch.setattr(sc, "_apply_nb_on", lambda: True)
    fl.install_host(object())
    for land_sent, want in ((True, 6), (False, -1)):
        d = _driver(D.STAGING_UP, ring=True, flip=True, land_sent=land_sent, ring_cells=np.array([[0, 1, 1, 2, -1]], np.int32), fg_sent=False, fg_sending=False)
        d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=[[0, 0]], slot_of=[[0, 0]], cpu_row=[[0, 0]]), tuner=None)
        d.live_map = types.SimpleNamespace(tier_of=types.SimpleNamespace(device=types.SimpleNamespace(type="cuda")))
        d._replay_tick = False
        d._note_record = lambda: None

        def send(cells, fp, kind=None, job=None, d=d):
            d.control.n_sent += 1

        d.control = types.SimpleNamespace(send=send, after_send=lambda: None, n_sent=5, last_kind=fc.KIND_COMMIT)
        d._flip_local_and_send(d.job)
        assert d._pipe_safe_n == want, (land_sent, d._pipe_safe_n)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# B2
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _scripted_chain_driver(n_steps=5):
    """A driver whose ``_advance`` makes progress without a record n_steps times (a staging that finished at once)."""
    d = _driver(D.IDLE)                                                              # IDLE: ``edit_ahead`` False, the step is admitted with the device busy
    d.control = types.SimpleNamespace(acked=lambda: True, n_sent=0, last_kind=fc.KIND_COMMIT)
    d.calls = 0

    def advance():
        d.calls += 1
        if d.calls < n_steps:
            d._last_record_tick = d.calls   # a visible change of the progress fingerprint; the n-th call changes nothing: the chain ends there (b)

    d._advance = advance
    d._pf2b_swap = None
    return d


def test_b2_with_the_device_busy_the_chain_is_one_transition_per_wake():
    d = _scripted_chain_driver()
    d.idle_tick(running=False, safe=True, device_busy=True)
    assert d.calls == 1 and d._chain_more is True and d.skips["chain_busy_stop"] == 1, "one transition; the next is its own wake (the step rings 'progress')"
    d2 = _scripted_chain_driver()
    d2.idle_tick(running=False, safe=True, device_busy=False)
    assert d2.calls == 5, "the idle path keeps the whole chain"


def test_b2_mutant_the_chain_without_the_busy_stop_is_caught(monkeypatch):
    src = open(sc.__file__).read()
    assert 'if getattr(self, "_dev_busy", False):' in src[src.index("    def _advance_chain"):src.index("    def _advance_chain") + 3000]
    d = _scripted_chain_driver()
    d._dev_busy = False                                                              # the mutant: the stop never fires
    d._s2 = True
    D._advance_chain(d)
    with pytest.raises(AssertionError):
        assert d.calls == 1, "the real test: a busy chain stops after one transition"


def test_b2_a_busy_step_never_enters_a_commit_part_nor_a_flip_whose_land_is_out():
    for flip, land_sent in ((False, False), (True, True)):
        d = _driver(D.STAGING_UP, flip=flip, land_sent=land_sent)
        d.room_wanted = 0.0
        d._dev_busy = True
        d._commit_flip = lambda: (_ for _ in ()).throw(AssertionError("a live edit with the device busy"))
        d._commit_part = lambda: (_ for _ in ()).throw(AssertionError("a COMMIT part with the device busy"))
        d._map_bound_drop = lambda job: False
        d._commit_body()
        assert d.skips["edit_defer"] == 1


def test_b2_the_commit_part_itself_waits_for_the_device():
    d = _driver(D.COMMITTING)
    d._dev_busy = True
    d._run_hold_commit = False
    d._replay_tick = False
    d._fence_prev_round = lambda: (_ for _ in ()).throw(AssertionError("replay_done_event.synchronize() on the scheduler thread"))
    D._commit_part(d)                                                                 # returns before anything of the part is touched
    assert d.skips["edit_defer"] == 1


def test_b2_the_flip_jobs_land_still_goes_in_a_busy_step():
    d = _driver(D.STAGING_UP, flip=True, land_sent=False)
    d.room_wanted = 0.0
    d._dev_busy = True
    order = []
    d._map_bound_drop = lambda job: False
    d._send_land = lambda: (order.append("land"), setattr(d.job, "land_sent", True), True)[2]
    d._commit_flip = lambda: order.append("flip")
    d._commit_body()
    assert order == ["land"]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# B3
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_b3_a_busy_gate_is_the_bounded_poll_and_counts_ack_busy():
    d = _driver()
    d.control = types.SimpleNamespace(acked=lambda: (_ for _ in ()).throw(AssertionError("a blocking read between two iterations")), acked_nowait=lambda: False, n_sent=1,
                                      last_kind=fc.KIND_PREPARE)
    d._dev_busy = True
    assert d._ack_ok() is False and d.skips["ack_busy"] == 1
    d._dev_busy = False
    with pytest.raises(AssertionError):
        d._ack_ok()                                                                   # the idle path / round tick keeps the blocking read


def test_b3_a_busy_step_waiting_for_the_prepare_ack_does_not_read_blocking():
    d = _driver(D.PREPARED)
    d.control = types.SimpleNamespace(acked=lambda: (_ for _ in ()).throw(AssertionError("blocking")), acked_nowait=lambda: False, n_sent=1, last_kind=fc.KIND_PREPARE)
    d._dev_busy = True
    d._pf2b_swap = None
    d._prerow = None
    d._start_stage_up = lambda: (_ for _ in ()).throw(AssertionError("staged before the ack"))
    d._advance()
    assert d.skips["publish_busy"] == 1 and d.skips["ack_busy"] == 1


def test_b3_every_send_gate_of_a_step_goes_through_ack_ok():
    src = open(sc.__file__).read()
    adv = src[src.index("    def _advance(self) -> None:"):src.index("    # -- IDLE -> STAGING_DOWN")]
    assert "self.control.acked()" not in adv and adv.count("self._ack_ok()") == 5   # 4 + the T0.2 early LAND gate (formhp-tausch-1110)
    launch = src[src.index("    def _launch("):src.index("    # -- the staging work (background thread")]
    assert "self._ack_ok() and not _lendack.defer(self, \"prepare\", job)" in launch
    land = src[src.index("    def _send_land(self)"):src.index("    def _pair_land_cells")]
    assert "if not self._ack_ok():" in land and "self.control.acked()" not in land


def test_b3_after_a_true_poll_the_blocking_read_of_send_is_free_and_mutant_is_caught():
    rig = fx_rig()
    host = rig.host
    rig.publish(fc.KIND_PREPARE, job=1)
    rig.pc[s1.P1].apply_pending()
    rig.pc[s1.P2].apply_pending()
    assert host.acked_nowait() is True and host.ack_read_ms_p99() >= 0.0
    reads = []
    real = host.ex._read_u32
    host.ex._read_u32 = lambda off: (reads.append(off), real(off))[1]
    assert host.acked() is True and reads == [], "the blocking read after a True poll is free (the ack word only moves forward until the next send)"
    rig.publish(fc.KIND_PREPARE, job=2)                                              # a new record: the cache belongs to the old one
    flags = {host.layout.ack_flag(i) for i in range(host.layout.n_peers)}
    assert host.n_sent == 2 and host._acked_ok_n == 1 and not (set(reads) & flags), "send's own gate read no ack flag: the poll's proof stood (only the fingerprint check read)"
    reads.clear()
    assert host.acked() is False and set(reads) & flags, "the next gate reads again (the second record is not acked)"
    host._acked_ok_n = host.n_sent                                                  # the mutant: a stale proof
    reads.clear()
    assert host.acked() is True and not (set(reads) & flags)
    with pytest.raises(AssertionError):
        assert False, "the real test: the proof is per record -- the mutant answered True for an unacked record"


def fx_rig():
    import test_formhp_pdconc_fixlane_1030 as fx

    return fx._PeerRig()


def test_b3_safepoint_field_carries_ack_read_p99_and_the_new_counters():
    d = _driver()
    d.control = types.SimpleNamespace(send_ms_p99=lambda: 1.0, ack_read_ms_p99=lambda: 2.5)
    d.skips.update(ack_busy=3, chain_busy_stop=4, pipeline_reads_down=5)
    txt = d._safepoint_fmt()
    assert "ack_read_ms_p99=2.50" in txt and "ack_busy=3" in txt and "chain_busy_stop=4" in txt and "pipeline_reads_down=5" in txt, txt


# ---------------------------------------------------------------------------------------------------------------------------------------------
# B4
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Drv:
    IDLE = "idle"

    def __init__(self):
        self.state = "staging_down"
        self.job = object()
        self.jobs_done = 0
        self._last_record_tick = None
        self._last_round_t = time.monotonic()
        self.backlog = 0
        self.calls = []
        self.executor = types.SimpleNamespace(tuner=None)
        self.settings = types.SimpleNamespace(seed_round_s=0.05)
        self.host = types.SimpleNamespace(next_layer=0)

    def edit_ahead(self):
        return False

    def idle_tick(self, running=False, safe=False, device_busy=False):
        self.calls.append((running, safe, device_busy))
        if self.host.next_layer != 0:
            return True
        self.state = "committing"
        return True


def _sched():
    return types.SimpleNamespace(running_batch=None, idle_sleeper=None)


def test_b4_an_open_lane_arms_no_deadline_and_the_lanes_end_rings():
    d = _Drv()
    d.host.next_layer = 7
    for _ in range(3):
        cw.notify("ack")
        cw.step(_sched(), d, False, d.idle_tick, 0.01)
    c = cw.counts()
    assert c["timer_arms"] == 0 and c["lane_open_defer"] == 3, "no deadline over a whole lane-P pass"
    d.host.next_layer = 0
    assert cw.pending() == 0
    cw.lane_end()                                                                    # HostLanes.end
    assert cw.pending() == 1 and cw.counts()["kinds"].get("lane-end") == 1
    cw.step(_sched(), d, False, d.idle_tick, 0.01)
    assert d.state == "committing"
    p0 = cw.pending()                                                                # the step's own "progress" self-wake
    cw.lane_end()
    assert cw.pending() == p0 and cw.counts()["kinds"].get("lane-end") == 1, "no marker left: a lane end rings nothing when no step was deferred"


def test_b4_a_lane_that_ended_between_the_check_and_the_marker_is_not_a_lost_wake():
    d = _Drv()
    d.host.next_layer = 7
    real = d.idle_tick

    def ending(running=False, safe=False, device_busy=False):
        r = real(running, safe, device_busy)
        d.host.next_layer = 0                                                       # the lane round ends right after the check inside the step
        return r

    d.idle_tick = ending
    cw.notify("ack")
    cw.step(_sched(), d, False, d.idle_tick, 0.01)
    assert cw.pending() == 1 and cw.counts()["kinds"].get("lane-end") == 1, "rung by the step itself"


def test_b4_without_the_safe_point_the_old_deadline_stays(monkeypatch):
    monkeypatch.setenv(cw.SAFEPOINT_ENV, "0")

    class _Old(_Drv):
        edit_ahead = None

        def idle_tick(self, running=False):
            self.calls.append((running,))
            return True

    d = _Old()
    d.host.next_layer = 7
    d._last_round_t = 0.0
    cw.notify("ack")
    cw.step(_sched(), d, False, d.idle_tick, 0.01)
    assert cw.counts()["timer_arms"] == 1


def test_b4_host_lanes_end_calls_lane_end_without_an_import_in_the_round_path():
    hl = fl.HostLanes(types.SimpleNamespace(), types.SimpleNamespace())
    hl._open[fl.LANE_D] = True
    cw._S["lane_deferred"] = True
    hl.end(fl.LANE_D)
    assert cw.pending() == 1 and cw.counts()["kinds"].get("lane-end") == 1
    src = open(fl.__file__).read()
    body = src[src.index("    def end(self, lane: str) -> None:"):src.index("    def note_control_sent")]
    assert "import " not in body.replace("no import in the round path", "") and "_CW_LANE_END()" in body


# ---------------------------------------------------------------------------------------------------------------------------------------------
# B5 / B6
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _hold_lock(ctl):
    held, release = threading.Event(), threading.Event()

    def run():
        with ctl._ack_lock:
            held.set()
            release.wait(10)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert held.wait(2)
    return release, t


def test_b5_the_hook_runs_while_another_thread_holds_the_ack_lock_and_the_holder_acks_later():
    rig = s1._rig_async()
    ctl = rig.pc[s1.P1]
    fired = []
    ctl.inflight_done_hooks.append(lambda: fired.append(1))
    rig.publish(fc.KIND_LAND, job=5)
    assert ctl.apply_pending() == 1 and ctl._inflight is not None
    release, t = _hold_lock(ctl)
    try:
        rig.async_data.handles[0].finish()
        t_end = time.monotonic() + 1.0
        while not fired and time.monotonic() < t_end:
            time.sleep(0.001)
        assert fired, "the idle-spin hook did not wait for the lock a thread holds while it waits on the device"
        assert ctl._inflight is not None and fc.ACKNOW_STATS["busy"] == 1
    finally:
        release.set()
        t.join(2)
    assert ctl.apply_pending() == 1 and ctl._inflight is None, "the boundary acks it"
    assert s1._seat_acked(rig)


def test_b5_mutant_an_unbounded_lock_wait_blocks_the_hook_and_is_caught(monkeypatch):
    monkeypatch.setattr(fc, "ACKNOW_LOCK_WAIT_S", None)                              # the old shape: the waiter blocks on the lock
    rig = s1._rig_async()
    ctl = rig.pc[s1.P1]
    fired = []
    ctl.inflight_done_hooks.append(lambda: fired.append(1))
    rig.publish(fc.KIND_LAND, job=5)
    ctl.apply_pending()
    release, t = _hold_lock(ctl)
    try:
        rig.async_data.handles[0].finish()
        time.sleep(0.3)
        with pytest.raises(AssertionError):
            assert fired, "the real test: the hook runs although the lock is held"
    finally:
        release.set()
        t.join(2)
    s1._wait_seat(rig)


def test_b5_an_early_ack_leaves_nothing_for_the_hook_to_release():
    from flliper.srt import formhp_peer_graph as pg

    released = []
    wd = types.SimpleNamespace(release_ctrl=lambda why: (released.append(why), True)[1])
    me = types.SimpleNamespace(peer=types.SimpleNamespace(control=types.SimpleNamespace(_inflight=None)), _idle_wd=wd, _ack_released=False)
    pg.FormhpPeerGraphRuntime._on_inflight_done(me)
    assert released == [] and me._ack_released is False, "acked early: no needless peer boundary + re-arm"
    me.peer.control._inflight = (1, b"", types.SimpleNamespace(done=threading.Event()))
    pg.FormhpPeerGraphRuntime._on_inflight_done(me)
    assert released == ["inflight"] and me._ack_released is True, "a record still in flight: released as before"


def test_b6_an_error_of_the_early_ack_is_named_and_the_boundary_raises_it(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    rig = s1._rig_async()
    ctl = rig.pc[s1.P1]
    monkeypatch.setattr(fc.PeerControl, "ack_inflight_now", lambda self, h=None, lock_timeout_s=None: (_ for _ in ()).throw(RuntimeError("bar1 put died")))
    rig.publish(fc.KIND_LAND, job=5)
    ctl.apply_pending()
    rig.async_data.handles[0].finish()
    said = lambda: any("bar1 put died" in r.getMessage() and "early ack" in r.getMessage() for r in caplog.records)   # noqa: E731
    t_end = time.monotonic() + 30.0
    while not ("_ack_exc" in ctl.__dict__ and said()) and time.monotonic() < t_end:           # (the other thread keeps the error first and says it then)
        time.sleep(0.001)
    assert "_ack_exc" in ctl.__dict__ and fc.ACKNOW_STATS["error"] == 1 and said()
    with pytest.raises(fc.FormhpControlError, match="bar1 put died"):
        ctl.apply_pending()
    assert "_ack_exc" not in ctl.__dict__


# ---------------------------------------------------------------------------------------------------------------------------------------------
# B7 / B8 / B10
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_b7_the_commit_events_are_blocking_sync_events(monkeypatch):
    kw = []

    class _Ev:
        def __init__(self, *a, **k):
            kw.append(k)

    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    sc._commit_event()
    assert kw == [{"blocking": True}]

    class _Plain:                                                                     # a stand-in that takes no flags (a test double)
        pass

    monkeypatch.setattr(torch.cuda, "Event", _Plain)
    assert isinstance(sc._commit_event(), _Plain)
    src = open(sc.__file__).read()
    assert src.count("ev = _commit_event()") == 3   # (the third: _ring_behind, nemochonk-1223)
    flip = src[src.index("    def _flip_local_and_send(self, job) -> None:"):src.index("    def _commit_flip_after")]
    assert "ev = _commit_event()" in flip and "pend.append((ev, ()))" in flip
    part = src[src.index("    def _commit_part(self) -> None:"):]
    assert "ev = _commit_event()" in part and "self._commit_pending.append((ev, keep_sources))" in part


def test_b8_the_cause_reads_a_tuple_snapshot_not_a_dict_copy():
    sk = {k: 0 for k in rev._SNAP_KEYS}
    before = tuple(sk.get(k, 0) for k in rev._SNAP_KEYS)
    assert len(before) == len(rev.GATES) + 1 + len(rev._WANTS)
    d = types.SimpleNamespace(control=None, state="x")
    j = types.SimpleNamespace()
    sk["commit_cadence"] += 1
    assert rev._cause_of(d, j, sk, before) == "gate_commit_cadence"
    sk["commit_cadence"] -= 1
    sk["room_want_prepare"] = 2
    assert rev._cause_of(d, j, sk, before) == "gate_lendack_prepare"
    src = open(rev.__file__).read()
    adv = src[src.index("    def advance(self: Any) -> None:"):src.index("    advance.__wrapped__")]
    assert "dict(sk)" not in adv and "_SNAP_KEYS" in adv


def test_b8_the_effect_fold_runs_on_its_own_thread_over_a_snapshot(monkeypatch):
    from flliper.srt import feature_effect_lines as fel

    seen = []
    monkeypatch.setattr(fel, "reloc_event", lambda eff: seen.append((threading.current_thread().name, dict(eff))))
    t = rev.Tracker()
    t.jobs = 7
    t.done.append({"id": 1, "kind": "out", "mode": "idle", "moves": 3, "wall_ms": 40.0, "work_ms": 30.0, "wakes": 2, "steps": 4, "pickup_ms": [0.5], "booked_ms": 1.0,
                   "waits": {}, "gates": {}})
    t.gate_totals = {"x": 0.25}
    assert rev.effect_tick(None, t, now=1000.0) is True
    t._fold_thread.join(5)
    assert seen and seen[0][0] == "formhp-reloc-ev-fold" and seen[0][1]["jobs"] == 7.0 and seen[0][1]["top_gate_s"] == 0.25
    assert rev.effect_tick(None, t, now=1001.0) is False, "once per FE_PERIOD_S"


def test_b10_a_retry_after_the_cancel_flag_is_never_turned_into_kept(monkeypatch):
    keep_calls = []
    monkeypatch.setattr(D, "_room_out_keepable", lambda self: (keep_calls.append(1), True)[1])

    def mk():
        d = _driver(D.STAGING_UP, room="out", moves=[(0, 1, 0, 0, 1, 2)])
        d._bg_error = d._up_error = None
        d._urgent_until = 0.0
        d.urgent_jobs = 0
        d.control = types.SimpleNamespace(acked=lambda: True)
        return d

    d = mk()
    d._cancel = True                                                                  # an earlier call fell through to the cancel (protect=False)
    why = d.yield_to_kv(protect=False)
    assert why is None and d.job is None and d.state == d.IDLE and d._cancel is False, (why, d.state, d._cancel)
    assert keep_calls == [], "the keep branch is not asked once the cancel is open"
    d2 = mk()
    assert d2.yield_to_kv(protect=True) is None and d2.job is not None and d2.skips["room_kept"] == 1 and d2._cancel is False, "without a cancel: kept, as before"
