# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-t2events-1107 (T2, Takt-Audit 07.11.): the V100 transitions that waited for a clock run on their EVENT.
One test group per point of the order; no test sleeps to make a transition happen -- an event
(threading.Event, a file written from a hook, a monkeypatched clock that must not be read) triggers it, and the assertion is that it happened at once.

(1) NACK hold: a refused (layer, tier) is held until the host's VIEW of it changes (a commit, a grow's homes, a locked-out seat) -- lifted AT that event,
    while the 30 s emergency brake is still far away; an unchanged view keeps the hold; the brake, when it does release, is named (deadline hit).
(2) NOFLIP retry: the clock throttle (``_noflip_retry_s``, 0.25 s) is gone for good; a plan that launched nothing is planned again at the next boundary
    with no clock read (adapt_every 1).
(3) Peer ack: the swap thread acks the LAND / PREPARE / NACK it finished at its completion, on the swap stream, exactly once; the boundary only clears.
(4) Handshake: the peer finds the host's handshake file on the inotify event (no 0.2 s poll), the brake is named.
(5) wait_reply: the host finds the peer's reply file on the inotify event (no sleep between reads), the brake is named.
"""
from __future__ import annotations

import contextlib
import inspect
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

import test_formhp_ackfrist_1107 as af  # noqa: E402
import test_formhp_v100_room_1106 as rm  # noqa: E402
from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_v100_events_effect as vev  # noqa: E402
from flliper.srt.layers.moe import formhp_fs_event as fs  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as vh  # noqa: E402

P = af.P
T4, T5 = rm.T4, rm.T5
NACK = {"seq": 3, "job": 7, "kind": 2, "seat": 2, "peer": 3, "layer": 1, "expert": 3, "capacity": 2, "held": 2}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    rm.vr.reset_for_tests()
    monkeypatch.setattr(torch.cuda, "stream", lambda s=None: contextlib.nullcontext())
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    monkeypatch.delenv(sc.V100_NACK_HOLD_DEADLINE_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_ACK_RELEASE", raising=False)


def _held_driver():
    d = rm._driver(nacks=[NACK])
    job = sc._Job(id=7, programs=[], planned={}, link=0, deferred=0)
    d.job = job
    assert sc.CascadeSwapDriver._nack_drop(d, job, "LAND") is True
    return d


def _booked(name):
    with fe._LOCK:
        fe._merge_locked()
    return fe._FEATURES.get(vev.NAME)


# ====================================================================================================================== (1) NACK hold
def test_1_the_hold_is_lifted_at_the_commit_that_changes_the_view_not_30_s_later():
    d = _held_driver()
    ex = d.executor
    assert (1, T4) in ex.v100_hold and ex.v100_hold[(1, T4)] - time.monotonic() > 25.0, "the brake is far away"
    assert sc._v100_hold_pins(ex, 1) == frozenset({8, 9})
    # nothing changed: no event can lift it (the same plan would be refused again)
    assert sc.CascadeSwapDriver._nack_holds_event(d, "commit") == 0 and (1, T4) in ex.v100_hold
    # a commit moves one T4 expert of layer 1 elsewhere: the host's view of (1, T4) changed
    ex.tables.tier_of[1][9] = rm.TIER_HOST
    t0 = time.monotonic()
    assert sc.CascadeSwapDriver._nack_holds_event(d, "commit") == 1
    assert time.monotonic() - t0 < 0.05 and not ex.v100_hold and not ex.v100_hold_info
    assert sc._v100_hold_pins(ex, 1) == frozenset(), "the experts are free for the next plan at this very event"
    assert d.skips["v100_nack_lift"] == 1


def test_1_an_unrelated_layer_or_tier_keeps_the_hold():
    d = _held_driver()
    d.executor.tables.tier_of[0][9] = rm.TIER_HOST   # layer 0: not the held one
    d.executor.tables.tier_of[1][11] = rm.TIER_HOST  # tier T5 of layer 1: not the held tier
    assert sc.CascadeSwapDriver._nack_holds_event(d, "commit") == 0 and (1, T4) in d.executor.v100_hold


def test_1_more_homes_of_the_held_tier_lift_it_at_add_spare_slots():
    d = _held_driver()
    d.add_spare_slots(T4, [0, 1])   # the real method: it books its event itself
    assert (1, T4) not in d.executor.v100_hold
    d2 = _held_driver()
    d2.add_spare_slots(T4, [1, 0])  # layer 0 only
    assert (1, T4) in d2.executor.v100_hold


def test_1_the_events_are_wired_where_they_happen():
    """The hook is called by the event sites themselves (a COMMIT finishing, a grow's homes, a seat lock-out), never from a tick."""
    assert "_nack_holds_event(self, \"commit\")" in inspect.getsource(sc.CascadeSwapDriver._commit_finish)
    assert "_nack_holds_event(self, \"add_spare_slots\")" in inspect.getsource(sc.CascadeSwapDriver.add_spare_slots)
    assert "_nack_holds_event(self, \"seat-off\")" in inspect.getsource(sc.CascadeSwapDriver._seat_off_recover)
    for fn in (sc.CascadeSwapDriver.tick, sc.CascadeSwapDriver._advance):
        assert "_nack_holds_event" not in inspect.getsource(fn), "a tick must not be what lifts a hold"
    assert not hasattr(sc, "V100_NACK_HOLD_S"), "the fixed 30 s hold is gone (the brake is V100_NACK_HOLD_DEADLINE_S)"


def test_1_the_brake_is_named_and_counted_when_nothing_ended_the_hold(monkeypatch, caplog):
    clk = [1000.0]
    monkeypatch.setattr(sc.time, "monotonic", lambda: clk[0])
    d = _held_driver()
    ex = d.executor
    clk[0] += 29.0
    assert sc._v100_hold_pins(ex, 1) == frozenset({8, 9}), "inside the brake"
    clk[0] += 2.0
    with caplog.at_level(logging.WARNING):
        assert sc._v100_hold_pins(ex, 1) == frozenset() and not ex.v100_hold
    assert any("V100-NACK-HOLD DEADLINE" in r.getMessage() and "layer 1, tier 4" in r.getMessage() for r in caplog.records)
    f = _booked(vev.NAME)
    assert f is not None and f.counters.get("deadline_nack-hold", 0) >= 1


def test_1_the_brake_length_is_the_named_emergency_setting(monkeypatch):
    monkeypatch.setenv(sc.V100_NACK_HOLD_DEADLINE_ENV, "7")
    d = _held_driver()
    assert 6.0 < d.executor.v100_hold[(1, T4)] - time.monotonic() <= 7.0


def test_1_feature_effect_books_the_lift_latency_and_the_age():
    d = _held_driver()
    d.executor.tables.tier_of[1][9] = rm.TIER_HOST
    sc.CascadeSwapDriver._nack_holds_event(d, "commit")
    f = _booked(vev.NAME)
    assert f.samples.get("ms:nack-hold-lift-fn") and f.samples.get("hold_age_s")
    verdict, why, extra = vev._verdict(f, 60.0)
    assert verdict == "OK" and "nack-hold-lift-fn[n=1" in extra and "hold_age_p50_s" in extra


# ====================================================================================================================== (2) NOFLIP retry
def test_2_the_noflip_clock_is_gone_and_a_refused_plan_is_planned_again_at_the_next_boundary_without_a_clock(monkeypatch):
    src = inspect.getsource(sc)
    assert "_noflip_retry_s" not in src and "NOFLIP_RETRY" not in src and "_noflip_waits" not in src
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.state, d.ticks, d._last_plan_tick, d.skips = d.IDLE, 0, -(1 << 30), {"publish_busy": 0}
    d.settings = types.SimpleNamespace(lfu=True, adapt_every=1)
    d.job, d.hold = None, None
    planned = []
    d._commit_fence = lambda: None
    d.drift_check = lambda: None
    d.urgent_now = lambda: False
    d.ahead_due = lambda: False
    d.control = types.SimpleNamespace(acked_nowait=lambda: True)
    d._plan = lambda: planned.append(d.ticks)   # a plan that launched nothing (every layer refused): the cascade stays IDLE

    def no_clock():
        raise AssertionError("a transition of the idle cascade read the clock")

    monkeypatch.setattr(sc.time, "monotonic", no_clock)
    for _ in range(3):
        d.ticks += 1
        d._advance()
    assert planned == [1, 2, 3], "planned at EVERY boundary, no throttle"


# ====================================================================================================================== (3) peer ack
class _Stream:
    def __init__(self, name):
        self.name, self.syncs = name, 0

    def synchronize(self):
        self.syncs += 1


def _peer(h, monkeypatch):
    p = af._v100(None, (5, af.FP, h))
    p.stats["swap"] = {"nacks": 0, "landed": 0, "prepared": 0, "reused": 0, "land_ms": 0.0, "prepare_ms": 0.0}
    p._landed_by = {}
    p.swap_stream, p.stream = _Stream("swap"), _Stream("round")
    p.dev = torch.device("cpu")
    acks = []
    # v100a12fix-1109: the real ``_ack`` has had the ``prepare`` keyword since taktfix B2 / A12 (the bell of every kind): the double takes it too and
    # RECORDS it as the fifth item (the swap thread's LAND ack is no PREPARE) -- the checks below are unchanged
    p._ack = lambda seq, fp, what, count=True, nack=None, stream=None, prepare=False: acks.append((seq, what, nack, stream, prepare))
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    return p, acks


def _run_worker(p, h):
    """formhp-einecode-s5a-1110: the job finished on PeerSwapData's swap thread -- ``done`` is set and its ``on_done`` (= V100Peer._ack_at_completion) runs on that
    thread right after: exactly these two steps (the thread itself is the 3080's, tested with PeerSwapData)."""
    import time as _t

    h.done.set()
    p._ack_at_completion(h, _t.monotonic())


def _job(kind="LAND"):
    h = P._SwapJob(kind, 9, [(1, 3, 5, 0)])
    return h


def test_3_the_swap_thread_acks_at_completion_on_its_own_stream_and_the_boundary_does_not_ack_again(monkeypatch):
    h = _job()
    p, acks = _peer(h, monkeypatch)
    _run_worker(p, h)   # NO boundary ran: nothing but the swap thread's completion
    assert len(acks) == 1 and acks[0][0] == 5 and acks[0][3] is p.swap_stream, "acked from the swap thread, on the swap stream"
    assert acks[0][4] is False, "a LAND's ack is no PREPARE's (the real _ack's ``prepare`` keyword, the double records it)"
    assert h.acked and p._inflight is not None, "the in-flight record stays until the boundary (the idle release still needs it)"
    assert p.stats["swap"]["landed"] == 1
    assert p._finish_inflight() == 1 and p._inflight is None
    assert len(acks) == 1, "the boundary only clears: one ack per job"
    assert P.ev_stat().snapshot("peer-ack-at-completion")["n"] >= 1


def test_3_a_refused_job_is_acked_as_a_nack_by_the_swap_thread_too(monkeypatch):
    h = _job()
    h.nack, h.nack_detail = "no free local slot", (1, 3, 2, 2)
    p, acks = _peer(h, monkeypatch)
    _run_worker(p, h)
    assert len(acks) == 1 and acks[0][2] == (1, 3, 2, 2) and acks[0][3] is p.swap_stream
    p._finish_inflight()
    assert len(acks) == 1


def test_3_a_failed_job_is_not_acked_and_the_boundary_raises_it_by_name(monkeypatch):
    h = _job()
    h.error = RuntimeError("copy failed")   # what PeerSwapData's worker stores when a job raises something that is no named refusal
    p, acks = _peer(h, monkeypatch)
    _run_worker(p, h)
    assert acks == [] and not h.acked
    with pytest.raises(P.V100PeerError, match="failed on the swap thread"):
        p._finish_inflight()


def test_3_an_ack_error_of_the_swap_thread_is_raised_at_the_boundary_not_lost(monkeypatch):
    h = _job()
    p, acks = _peer(h, monkeypatch)

    def bad(*a, **k):
        raise P.V100PeerError("fingerprint mismatch")

    p._ack = bad
    _run_worker(p, h)
    assert h.ack_exc is not None
    with pytest.raises(P.V100PeerError, match="fingerprint mismatch"):
        p._finish_inflight()


def test_3_the_boundary_acks_when_the_swap_thread_could_not(monkeypatch):
    h = _job()
    p, acks = _peer(h, monkeypatch)
    del p.swap_stream   # a seat without the stream: the completion cannot ack
    _run_worker(p, h)
    assert acks == [] and not h.acked
    assert p._finish_inflight() == 1 and len(acks) == 1 and acks[0][3] is None, "the boundary acks on the round stream, as before"


def test_3_the_real_ack_travels_on_the_given_stream_and_never_syncs_the_round_stream(monkeypatch):
    """The round stream may sit inside an idle armed graph replay: synchronizing it from the swap thread would block until a request arrives."""
    p = af._v100(None, None)
    p.ctl = {"ack_fp": 4096, "ack_flag": 8192}
    p.host = types.SimpleNamespace(t=torch.zeros(1 << 14, dtype=torch.uint8))
    p.dev = torch.device("cpu")
    p.stream, p.swap_stream = _Stream("round"), _Stream("swap")
    p.tier_of, p.slot_of, p.cpu_row = np.zeros((2, 4), np.uint8), np.full((2, 4), -1, np.int16), np.full((2, 4), -1, np.int32)
    monkeypatch.setattr(P, "tier_map_digest_np", lambda *a: af.FP)
    p._ack(5, af.FP, "x", count=False, stream=p.swap_stream)
    assert p.swap_stream.syncs == 1 and p.stream.syncs == 0
    assert int(p.host.t[8192:8196].view(torch.int32)[0]) == 5
    p._ack(6, af.FP, "y", count=False)
    assert p.stream.syncs == 1


# ====================================================================================================================== (4) handshake
def _replace_json(path, obj):
    P.write_json_atomic(path, obj)


def test_4_the_handshake_is_found_on_the_file_event_not_by_a_poll(tmp_path, monkeypatch):
    hp = P.handshake_path(str(tmp_path), 3)
    calls = []
    written = threading.Event()

    def fresh(hp_, shm, rank):
        calls.append(1)
        if len(calls) == 1:   # nothing there yet: the host writes it NOW (from this hook, i.e. while the peer is about to wait)
            threading.Thread(target=lambda: (_replace_json(hp, {"boot_id": "b"}), written.set())).start()
            return None
        assert written.wait(5.0)
        return {"boot_id": "b"}

    def no_sleep(s):
        raise AssertionError("the handshake wait slept (a poll)")

    monkeypatch.setattr(P.time, "sleep", no_sleep)
    t0 = time.monotonic()
    hs = P.wait_handshake(hp, str(tmp_path), 3, 30.0, fresh=fresh)
    assert hs == {"boot_id": "b"} and len(calls) == 2, "looked once, waited for the event, looked once"
    assert time.monotonic() - t0 < 2.0
    snap = P.ev_stat().snapshot("peer-handshake")
    assert snap["n"] >= 1 and snap["deadline_hits"] == 0


def test_4_the_brake_is_named_when_no_event_woke_the_wait(tmp_path, monkeypatch, capsys):
    hp = P.handshake_path(str(tmp_path), 3)
    calls = []

    class _NoEvent:
        usable = True
        why = ""

        def wait(self, t):
            return False   # the deadline (no event came)

        def close(self):
            pass

    P.ev_stat()
    real_lib = P._EVSTAT["lib"]
    monkeypatch.setitem(P._EVSTAT, "lib", types.SimpleNamespace(DirWatch=lambda path: _NoEvent()))

    def fresh(hp_, shm, rank):
        calls.append(1)
        return None if len(calls) == 1 else {"boot_id": "b"}   # the file was there all the time, but no event told

    before = P.ev_stat().snapshot("peer-handshake")["deadline_hits"]
    assert P.wait_handshake(hp, str(tmp_path), 3, 30.0, fresh=fresh) == {"boot_id": "b"}
    assert P.ev_stat().snapshot("peer-handshake")["deadline_hits"] == before + 1
    out = capsys.readouterr()
    assert "EVENT-DEADLINE peer-handshake" in out.out + out.err


def test_4_the_peer_loads_the_event_lib_by_path_and_it_is_stdlib_only():
    import ast

    mods = set()
    for n in ast.walk(ast.parse(open(fs.__file__).read())):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    assert mods <= {"__future__", "ctypes", "os", "select", "threading", "time", "typing"}, f"the standalone peer cannot import flliper: {mods}"
    m = P.load_fs_event_lib()
    assert m.DirWatch is not None and m.DEFAULT_MASK == fs.DEFAULT_MASK


# ====================================================================================================================== (5) wait_reply
def test_5_wait_reply_finds_the_reply_on_the_file_event_no_sleep_between_reads(tmp_path, monkeypatch):
    shm = str(tmp_path)
    reads = []
    real_read = vh.read_reply

    def read(shm_dir, rank, boot_id):
        reads.append(1)
        if len(reads) == 1:   # not there yet: the peer writes its reply NOW (tmp + os.replace, like the real peer)
            vh.write_json_atomic(vh.reply_path(shm, 4), {"schema": vh.REPLY_SCHEMA, "version": 1, "boot_id": "b", "rank": 4, "state": "pinned",
                                                         "t_ns": time.time_ns()})
            return None
        return real_read(shm_dir, rank, boot_id)

    monkeypatch.setattr(vh, "read_reply", read)
    t0 = time.monotonic()
    r = vh.wait_reply(shm, 4, "b", ("pinned",), 30.0, poll_s=5.0)   # a poll would sleep the 5 s
    assert r["state"] == "pinned" and len(reads) == 2
    assert time.monotonic() - t0 < 2.0
    f = _booked(vev.NAME)
    assert f.samples.get("ms:host-reply"), "event -> transition booked"


def test_5_the_brake_is_named_and_counted_when_a_deadline_found_the_reply(tmp_path, monkeypatch, caplog):
    shm = str(tmp_path)
    reads = []
    real_read = vh.read_reply

    def read(shm_dir, rank, boot_id):
        reads.append(1)
        if len(reads) == 1:
            return None
        return {"schema": vh.REPLY_SCHEMA, "version": 1, "boot_id": "b", "rank": 4, "state": "pinned", "t_ns": time.time_ns()}

    class _NoEvent:
        def wait(self, t):
            return False

    monkeypatch.setattr(vh, "read_reply", read)
    f0 = _booked(vev.NAME)
    before = f0.counters.get("deadline_host-reply", 0) if f0 is not None else 0
    with caplog.at_level(logging.WARNING):
        vh.wait_reply(shm, 4, "b", ("pinned",), 30.0, watch=_NoEvent())
    assert any("EVENT-DEADLINE" in r.getMessage() for r in caplog.records)
    assert _booked(vev.NAME).counters.get("deadline_host-reply", 0) == before + 1


def test_5_a_virtual_clock_keeps_the_interval_form_for_the_old_tests(tmp_path):
    t = [0.0]
    with pytest.raises(vh.V100JoinError, match="no reply in state"):
        vh.wait_reply(str(tmp_path), 4, "b", ("pinned",), 0.2, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s))


def test_5_until_serving_arms_one_watch_for_the_whole_join_and_the_board_loop_sleeps_only_without_it():
    src = inspect.getsource(vh.ExternalJoin.until_serving) + inspect.getsource(vh.ExternalJoin._until_serving)
    assert "DirWatch(self.shm_dir)" in src and "watch=getattr(self, \"_watch\", None)" in src
    i = src.index("self.sleep(0.05)")
    assert "else:" in src[src.rindex("\n", 0, i - 40):i], "the 50 ms sleep is the no-inotify fallback only"


# ====================================================================================================================== the inotify wait itself
def test_the_dir_watch_wakes_on_a_write_and_keeps_an_event_queued_before_the_wait(tmp_path):
    w = fs.DirWatch(str(tmp_path))
    assert w.usable, w.why
    fs_path = os.path.join(str(tmp_path), "x.json")
    P.write_json_atomic(fs_path, {"a": 1})        # the event is queued BEFORE the wait: not lost
    t0 = time.monotonic()
    assert w.wait(30.0) is True and time.monotonic() - t0 < 1.0
    assert w.wait(0.0) is False, "drained: nothing queued"
    armed = threading.Event()
    got = {}

    def waiter():
        armed.set()
        got["woke"] = w.wait(30.0)
        got["t"] = time.monotonic()

    th = threading.Thread(target=waiter)
    th.start()
    assert armed.wait(5.0)
    t_w = time.monotonic()
    P.write_json_atomic(fs_path, {"a": 2})
    th.join(5.0)
    assert got["woke"] is True and got["t"] - t_w < 1.0
    w.close()


def test_the_peer_books_its_events_into_the_trees_one_feature_effect_and_the_twin_class_is_gone():
    """einecode S2 (F1): the peer's instrument IS ``formhp_v100_events_effect`` (feature_effect's evaluator, the host's module object); the EventStat twin of
    formhp_fs_event, with its own verdict rule, no longer exists. Deviation named: the peer's line now also says HARM for a p50 above the Soll (the host's rule)."""
    assert not hasattr(fs, "EventStat")
    P._EVSTAT["stat"] = None
    P._EVSTAT["lib"] = None
    assert P.ev_stat() is vev
    fe.reset_for_tests()
    vev.note("t", 0.4)
    assert "verdict=OK" in vev.line() and "deadline=0" in vev.line()
    vev.deadline("t")
    assert "verdict=HARM" in vev.line()
    fe.reset_for_tests()
    vev.note("slow", vev.SOLL_MS * 3)
    assert "verdict=HARM" in vev.line() and "name=v100-events" in vev.line()


# ====================================================================================================================== (6) _wait_round: the round end on its event
class _DevEv:
    """A round event whose completion the test sets (the device finishing the round); ``synchronize`` blocks until then."""

    def __init__(self):
        self.done, self.entered, self.boom = threading.Event(), threading.Event(), None

    def synchronize(self):
        self.entered.set()
        self.done.wait(30.0)
        if self.boom is not None:
            raise self.boom


def _round_peer(monkeypatch, liveness_s):
    p = af._v100(None, None)
    monkeypatch.setattr(P.V100Peer, "LIVENESS_S", liveness_s)
    return p


def test_6_the_round_end_wakes_the_driver_by_the_waiter_thread_not_by_a_sleep_or_the_liveness_deadline(monkeypatch):
    p = _round_peer(monkeypatch, 30.0)   # the deadline is far away: only the event can wake it in time
    ev = _DevEv()

    def no_sleep(s):
        raise AssertionError("the round wait slept (a poll)")

    monkeypatch.setattr(P.time, "sleep", no_sleep)
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("gone", p._wait_round(0, ev)))
    th.start()
    assert ev.entered.wait(5.0), "the waiter thread sleeps in synchronize()"
    assert th.is_alive(), "the driver waits for the round"
    t0 = time.monotonic()
    ev.done.set()   # the device finishes the round
    th.join(5.0)
    assert not th.is_alive() and out == {"gone": None} and time.monotonic() - t0 < 1.0
    p._rt_flush()
    assert P.ev_stat().snapshot("peer-round-handoff")["n"] >= 1


def test_6_the_liveness_deadline_still_catches_a_stop_while_the_round_is_idle(monkeypatch):
    p = _round_peer(monkeypatch, 0.005)
    p._stop_reason = lambda: P.SHUTDOWN_REASON
    ev = _DevEv()
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("gone", p._wait_round(0, ev)))
    th.start()
    assert ev.entered.wait(5.0)
    for _ in range(2000):   # the stop word reaches the mirror at a liveness tick (no sleep: spin on the observable)
        if int(p.words_np[0]) != 0:
            break
        threading.Event().wait(0.001)
    assert (int(p.words_np[0]) >> 48) & 0xFF == p.K.soft_stop and th.is_alive()
    ev.done.set()
    th.join(5.0)
    assert out == {"gone": P.SHUTDOWN_REASON}


def test_6_a_failing_synchronize_is_raised_on_the_driver_thread(monkeypatch):
    p = _round_peer(monkeypatch, 30.0)
    ev = _DevEv()
    ev.boom = RuntimeError("device lost")
    ev.done.set()
    with pytest.raises(RuntimeError, match="device lost"):
        p._wait_round(0, ev)


def test_6_serve_forever_books_the_rearm_gap_beside_the_handoff():
    src = inspect.getsource(P.V100Peer._serve_loop)
    assert "peer-round-gap" in src and "t_launch - tp" in src and "_t_done_prev" in src
    import ast
    import textwrap

    fn = ast.parse(textwrap.dedent(inspect.getsource(P.V100Peer._wait_round))).body[0]
    code = ast.unparse(ast.Module([n for n in fn.body[1:]], []))   # without the docstring
    assert "time.sleep" not in code and ".query(" not in code, "no poll left in the round wait"
    w = code
    # the round path only appends a float: the side thread books it
    assert "ev_note" not in w and "ev_note" not in src


# ====================================================================================================================== review conditions (review, bc2acd7b5)
class _SpyLock:
    """The settle lock, telling the test when another thread is WAITING for it."""

    def __init__(self, waiting):
        self._real, self._waiting = threading.Lock(), waiting

    def __enter__(self):
        self._waiting.set()
        self._real.acquire()

    def __exit__(self, *a):
        self._real.release()

    def acquire_for_test(self):
        self._real.acquire()

    def release_for_test(self):
        self._real.release()


def test_A1_the_boundary_waits_for_the_swap_threads_settle_and_raises_its_ack_error(monkeypatch):
    h = _job()
    h.done.set()
    p, acks = _peer(h, monkeypatch)
    waiting = threading.Event()
    p._settle_lk = _SpyLock(waiting)
    p._settle_lk.acquire_for_test()   # the swap thread is mid-ack: inside _settle, holding the lock
    out = {}

    def boundary():
        try:
            p._finish_inflight()
        except BaseException as exc:  # noqa: BLE001
            out["exc"] = exc

    th = threading.Thread(target=boundary)
    th.start()
    assert waiting.wait(5.0), "the boundary is waiting for the settle lock"
    h.acked, h.ack_exc = True, P.V100PeerError("fingerprint mismatch")   # what the swap thread stores before it lets go
    p._settle_lk.release_for_test()
    th.join(5.0)
    assert isinstance(out.get("exc"), P.V100PeerError) and "fingerprint mismatch" in str(out["exc"]), "the error must not be lost to the race"
    assert acks == []


def test_A2_the_dir_watch_survives_a_descriptor_above_1023(tmp_path):
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = 1300
    if hard != resource.RLIM_INFINITY and hard < want:
        pytest.skip("hard fd limit too low")
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, want), hard))
    fds = []
    try:
        while True:
            fds.append(os.open(os.devnull, os.O_RDONLY))
            if fds[-1] > 1100:
                break
        w = fs.DirWatch(str(tmp_path))
        assert w.usable and w.fd > 1023, (w.usable, w.fd)
        P.write_json_atomic(os.path.join(str(tmp_path), "x.json"), {})
        assert w.wait(5.0) is True     # select.select would raise ValueError here
        assert w.wait(0.0) is False
        w.close()
    finally:
        for fd in fds:
            os.close(fd)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_A3_a_hold_popped_meanwhile_is_skipped_and_a_failing_hook_never_breaks_the_commit_path(monkeypatch, caplog):
    d = _held_driver()

    class _Racy(dict):
        def get(self, k, default=None):   # the plan thread popped it between list() and get()
            return None

    d.executor.v100_hold = _Racy(d.executor.v100_hold)
    assert sc.CascadeSwapDriver._nack_holds_event(d, "commit") == 0

    def boom(self, why):
        raise KeyError("x")

    monkeypatch.setattr(sc.CascadeSwapDriver, "_nack_holds_event_body", boom)
    with caplog.at_level(logging.ERROR):
        assert sc.CascadeSwapDriver._nack_holds_event(d, "commit") == 0
    assert any("EVENT-FAILED at commit" in r.getMessage() for r in caplog.records)


def _nack(capacity, held):
    return dict(NACK, capacity=capacity, held=held)


def test_D1_the_nack_corrects_the_hosts_free_homes_and_no_hold_is_needed():
    d = rm._driver(nacks=[_nack(4, 4)])
    d._caps[(1, T4)] = 4                   # the host counts 2 free homes (slots 2, 3) of tier T4 in layer 1 ...
    assert sc.CascadeSwapDriver._spares(d, 1, T4) == [2, 3]
    job = sc._Job(id=7, programs=[], planned={}, link=0, deferred=0)
    d.job = job
    assert sc.CascadeSwapDriver._nack_drop(d, job, "LAND") is True   # ... the card says capacity 4 held 4 = none
    assert (1, T4) not in d.executor.v100_hold and d.skips["v100_nack_reconciled"] == 1, "no hold: the refusal's numbers settled it"
    assert sc.CascadeSwapDriver._spares(d, 1, T4) == [] and int(d._spare_counts(T4)[1]) == 0, "the next plan respects the card's count"
    assert int(d._spare_counts(T4)[0]) == 0 and sc.CascadeSwapDriver._spares(d, 0, T4) == [], "layer 0 had no spare to begin with"
    f = _booked(vev.NAME)
    assert f.counters.get("reconciled", 0) >= 1 and f.counters.get("deadline_nack-hold", 0) == 0


def test_D1_a_partial_difference_withholds_only_the_excess_and_survives_map_moves():
    d = rm._driver(nacks=[_nack(4, 3)])
    d._caps[(1, T4)] = 4
    job = sc._Job(id=7, programs=[], planned={}, link=0, deferred=0)
    d.job = job
    sc.CascadeSwapDriver._nack_drop(d, job, "LAND")
    assert sc.CascadeSwapDriver._spares(d, 1, T4) == [2], "the card has 1 free slot of the host's 2: the highest index is withheld"
    # a commit moves an expert off the tier: a home frees on the host AND on the card -- the withheld offset stays, the count follows
    d.executor.tables.tier_of[1][9] = rm.TIER_HOST
    d.executor.tables.slot_of[1][9] = -1
    assert len(sc.CascadeSwapDriver._spares(d, 1, T4)) == 2 and int(d._spare_counts(T4)[1]) == 2


def test_D1_numbers_that_explain_nothing_keep_the_hold_and_its_brake():
    for cap, held in ((0, 0), (4, 1)):   # no counts / the card has MORE free slots than the host counts: another cause
        d = rm._driver(nacks=[_nack(cap, held)])
        d._caps[(1, T4)] = 4
        job = sc._Job(id=7, programs=[], planned={}, link=0, deferred=0)
        d.job = job
        sc.CascadeSwapDriver._nack_drop(d, job, "LAND")
        assert (1, T4) in d.executor.v100_hold and not d.skips.get("v100_nack_reconciled")
        assert sc.CascadeSwapDriver._spares(d, 1, T4) == [2, 3]


def test_L1_the_waiter_books_the_previous_rounds_samples_before_it_sleeps_in_synchronize():
    order = []
    ev = types.SimpleNamespace(synchronize=lambda: order.append("sync"))
    w = P._RoundWaiter(None, "t", lambda: order.append("flush"))
    fin, box = threading.Event(), [0]
    w.post(ev, fin, [], box)
    assert fin.wait(5.0)
    w.close()
    assert order == ["flush", "sync"]


def test_L2_the_ack_stages_once_and_allocates_nothing_per_ack(monkeypatch):
    p = af._v100(None, None)
    p.ctl = {"ack_fp": 4096, "ack_flag": 8192}
    p.host = types.SimpleNamespace(t=torch.zeros(1 << 14, dtype=torch.uint8))
    p.dev = torch.device("cpu")
    p.stream = _Stream("round")
    p.tier_of, p.slot_of, p.cpu_row = np.zeros((2, 4), np.uint8), np.full((2, 4), -1, np.int16), np.full((2, 4), -1, np.int32)
    monkeypatch.setattr(P, "tier_map_digest_np", lambda *a: af.FP)
    stg = p._ack_stage()
    assert p._ack_stage() is stg and [t.numel() for t in stg] == [16, 16, 4, 4]
    monkeypatch.setattr(torch, "frombuffer", lambda *a, **k: (_ for _ in ()).throw(AssertionError("a per-ack allocation")))
    p._ack(7, af.FP, "x", count=False)
    p._ack(8, af.FP, "y", count=False)
    assert int(p.host.t[8192:8196].view(torch.int32)[0]) == 8 and bytes(p.host.t[4096:4104].tolist()) == af.FP
    assert "_ack_stage" in inspect.getsource(P.V100Peer._serve_loop), "staged before the first armed round"


def test_L3_L4_L5_docstring_libc_missing_dir_and_the_waiter_closes(tmp_path):
    assert "_ack_at_completion" in P.V100Peer._arm_want.__doc__
    assert "util.find_library(" not in inspect.getsource(fs._libc).split('"""')[2] and "import ctypes.util" not in inspect.getsource(fs)
    assert fs._libc() is not None
    later = os.path.join(str(tmp_path), "shm-later")
    w = fs.DirWatch(later)                    # the peer started before the host made the directory
    assert w.usable and w.pending, w.why
    os.mkdir(later)
    assert w.wait(5.0) is True and not w.pending, "the appearance of the directory wakes the wait and arms the directory itself"
    P.write_json_atomic(os.path.join(later, "formhp-v100-handshake-r3.json"), {})
    assert w.wait(5.0) is True
    w.close()
    # L5: the waiter thread is closed when the serve loop ends -- normally or by an error
    for fail in (False, True):
        p = af._v100(None, None)
        closed = []
        p._rw = types.SimpleNamespace(close=lambda: closed.append(1))

        def loop(fail=fail):
            if fail:
                raise RuntimeError("serve failed")
            return "stopped"

        p._serve_loop = loop
        if fail:
            with pytest.raises(RuntimeError):
                p.serve_forever()
        else:
            assert p.serve_forever() == "stopped"
        assert closed == [1]


# ====================================================================================================================== D1 addendum: give a withheld home back on a clean commit
def _withheld_driver(capacity=4, held=4):
    d = rm._driver(nacks=[_nack(capacity, held)])
    d._caps[(1, T4)] = 4
    job = sc._Job(id=7, programs=[], planned={}, link=0, deferred=0)
    d.job = job
    sc.CascadeSwapDriver._nack_drop(d, job, "LAND")
    assert sc.CascadeSwapDriver._spares(d, 1, T4) == []
    return d


def _commit_of(layer, tier, jid=9):
    return types.SimpleNamespace(id=jid, moves=[(layer, 3, rm.TIER_HOST, 0, tier, 2)])


def test_D1b_a_clean_commit_on_the_same_layer_tier_gives_back_exactly_one_home(caplog):
    d = _withheld_driver()
    with caplog.at_level(logging.INFO):
        assert sc.CascadeSwapDriver._nack_release_probe(d, _commit_of(1, T4)) == 1
    assert sc.CascadeSwapDriver._spares(d, 1, T4) == [2], "ONE home back (the lowest withheld), the next plan counts it"
    assert int(d._spare_counts(T4)[1]) == 1
    assert any("V100-NACK RELEASED (layer 1, tier 4)" in r.getMessage() and "1 withheld left" in r.getMessage() for r in caplog.records)
    sc.CascadeSwapDriver._nack_release_probe(d, _commit_of(1, T4, jid=10))
    assert sc.CascadeSwapDriver._spares(d, 1, T4) == [2, 3] and not d._nackq, "one per commit; empty -> the entry is gone"
    assert sc.CascadeSwapDriver._nack_release_probe(d, _commit_of(1, T4, jid=11)) == 0


def test_D1b_a_commit_on_another_layer_or_tier_returns_nothing():
    d = _withheld_driver()
    before = dict(d._nackq)
    assert sc.CascadeSwapDriver._nack_release_probe(d, _commit_of(0, T4)) == 0       # another layer
    assert sc.CascadeSwapDriver._nack_release_probe(d, _commit_of(1, T5)) == 0       # another tier
    assert sc.CascadeSwapDriver._nack_release_probe(d, _commit_of(1, rm.TIER_HOST)) == 0   # not a partner tier
    assert d._nackq == before and sc.CascadeSwapDriver._spares(d, 1, T4) == []


def test_D1b_release_then_nack_is_counted_and_the_home_is_withheld_again():
    d = _withheld_driver()
    sc.CascadeSwapDriver._nack_release_probe(d, _commit_of(1, T4))
    assert sc.CascadeSwapDriver._spares(d, 1, T4) == [2]
    d.control = types.SimpleNamespace(verify=lambda block=True: True, take_nacks=lambda job=None: [_nack(4, 4)])   # the card still has no slot
    job = sc._Job(id=12, programs=[], planned={}, link=0, deferred=0)
    d.job = job
    sc.CascadeSwapDriver._nack_drop(d, job, "LAND")
    assert sc.CascadeSwapDriver._spares(d, 1, T4) == [], "the probe failed: reconciled again, no hold"
    f = _booked(vev.NAME)
    assert f.counters.get("released", 0) >= 1 and f.counters.get("released_then_nack", 0) >= 1
    v, why, extra = vev._verdict(f, 60.0)
    assert "nack_released=" in extra and "release_storm_quota=" in extra


def test_gg_after_two_failed_probes_in_a_row_the_home_stays_withheld(monkeypatch):
    """formhp-central-1118 gg (P2B51: 681 of 2060 central jobs dropped whole, the same (layer, tier) reconciled 40x -- the V100 x16 keeps its fill buffer row):
    two failed release probes in a row on a (layer, tier) make the withheld home sticky; FLLIPER_FORMHP_NACK_STICKY_AFTER=0 probes forever."""
    def fail_once(d, jid):
        assert sc.CascadeSwapDriver._nack_release_probe(d, _commit_of(1, T4, jid=jid)) == 1
        d.control = types.SimpleNamespace(verify=lambda block=True: True, take_nacks=lambda job=None: [_nack(4, 4)])
        job = sc._Job(id=jid + 100, programs=[], planned={}, link=0, deferred=0)
        d.job = job
        sc.CascadeSwapDriver._nack_drop(d, job, "LAND")
        assert sc.CascadeSwapDriver._spares(d, 1, T4) == []
    d = _withheld_driver()
    fail_once(d, 20)
    for j in range(2):                       # backoff 2**1 clean commits
        assert sc.CascadeSwapDriver._nack_release_probe(d, _commit_of(1, T4, jid=30 + j)) == 0
    fail_once(d, 40)
    for j in range(64):                      # two failures in a row: never probed again
        assert sc.CascadeSwapDriver._nack_release_probe(d, _commit_of(1, T4, jid=50 + j)) == 0
    assert sc.CascadeSwapDriver._spares(d, 1, T4) == [] and d.skips.get("v100_nack_sticky", 0) >= 1
    monkeypatch.setenv("FLLIPER_FORMHP_NACK_STICKY_AFTER", "0")
    released = sum(sc.CascadeSwapDriver._nack_release_probe(d, _commit_of(1, T4, jid=200 + j)) for j in range(8))
    assert released == 2                     # the old rule: the backoff ends, the probe runs again (both withheld homes back, no NACK followed)


def test_D1b_the_hook_sits_in_the_commit_and_never_breaks_it(monkeypatch, caplog):
    assert "_nack_release_probe(self, job)" in inspect.getsource(sc.CascadeSwapDriver._commit_finish)
    d = _withheld_driver()
    with caplog.at_level(logging.ERROR):
        assert sc.CascadeSwapDriver._nack_release_probe(d, types.SimpleNamespace(id=1, moves=[("x",)])) == 0
    assert any("V100-NACK RELEASED failed" in r.getMessage() for r in caplog.records)


# ====================================================================================================================== review B1: release FIRST, then the NACK detail
class _FakeLane:
    """The staging as LaneBar reads it: headers() / rows() / verify(); ``bad_rows`` fail their checksum."""
    nb = 4
    slots = 2

    def __init__(self, hdrs, bad_rows=()):
        self.hdrs, self.bad_rows = np.asarray(hdrs, np.int64), set(bad_rows)
        self.slots = len(self.hdrs)
        self.t = torch.zeros(self.slots, 512, dtype=torch.uint8)

    def headers(self):
        return self.hdrs

    def rows(self):
        return self.t

    def verify(self, j, hd):
        return "checksum words differ" if j in self.bad_rows else None


def _land_peer(second_k, second, hdrs, bad_rows=(), fail_after=None, raw=False):
    """A LAND of two halves: the FIRST lands (a lane row), the SECOND one is refused (``second_k``: a lane row or a mailbox slot). -> (peer, cells)."""
    p = rm._peer(cap=4, fail_after=fail_after)   # layer 0: capacity 4, 2 held (experts 10, 11)
    p.lane, p.raw_fmt, p.mb_ckpt = _FakeLane(hdrs, bad_rows), raw, False
    p.lane_up = types.SimpleNamespace(ack=False, push=lambda *a, **k: 0)
    p.sel = types.SimpleNamespace(format="gguf")
    p.rank = p.seat = 3
    p.mb.put_header(p.mb_seat, P.MB_DOWN, 0, 8, 0, 21)
    p.mb.bar = P.LaneBar(p, p.lane, p.lane_up)
    import flliper.srt.layers.moe.formhp_arena_1cat as AR

    p.arena_io = AR.OneCatArenaIO(p.ing, mb_mode="refuse" if raw else "payload", fmt="gguf" if raw else "nvfp4", buf_down=p.swap_buf, buf_up=p.swap_buf_up,
                                  errors=(rm.IngErr,))
    p.data.close()
    p.data = P.PeerSwapData(p.mb, types.SimpleNamespace(blocks={}), p.tier, p.mb_seat, p.tier_map, arena_io=p.arena_io)
    return p, [(0, 20, rm.T4, 2, P.BAR_K0 + 0), (0, second, rm.T4, 3, second_k)]


@pytest.mark.parametrize("branch", ["lane_header", "lane_checksum", "lane_ingest", "mailbox_raw", "mailbox_ingest"])
def test_B1_every_land_refusal_releases_the_jobs_own_landings_before_it_counts_held(branch):
    ok_hdrs = [[8, 0, 20, 1], [8, 0, 21, 1]]
    if branch == "lane_header":
        p, cells = _land_peer(P.BAR_K0 + 1, 21, [[8, 0, 20, 1], [0, 0, 0, 0]])
    elif branch == "lane_checksum":
        p, cells = _land_peer(P.BAR_K0 + 1, 21, ok_hdrs, bad_rows={1})
    elif branch == "lane_ingest":
        p, cells = _land_peer(P.BAR_K0 + 1, 21, ok_hdrs, fail_after=1)
    elif branch == "mailbox_raw":
        p, cells = _land_peer(0, 21, ok_hdrs, raw=True)
    else:
        p, cells = _land_peer(0, 21, ok_hdrs, fail_after=1)
    h = p.data.land_async(np.asarray(cells, np.int32), 8)
    assert h.done.wait(30) and h.error is None
    assert h.nack is not None and h.landed == [] and p.ing.released in ([(0, 20)], []), "all or nothing"
    assert p.ing.local_of(0, 20) is None
    assert h.nack_detail == (0, 21, 4, 2), f"held must not count the {1} copy this job already released: {h.nack_detail}"
    p.data.close()


def test_B1_the_detail_is_taken_after_the_release():
    """Mutant 'detail first': the refusal's (layer, expert, capacity, held) is refreshed by the rollback, AFTER the job's own landings are given back."""
    import flliper.srt.layers.moe.formhp_arena_1cat as AR

    ing = rm.FakeIngest({0: 4}, {(0, 10): 0, (0, 11): 1})
    io = AR.OneCatArenaIO(ing, errors=(rm.IngErr,))
    ing.loc[(0, 20)] = 2
    io.begin_job(8)
    io._job.append((0, 20))
    with pytest.raises(AR.ArenaRefused) as ei:
        io._refuse("LAND layer 0 expert 21: no spare row")
    assert ei.value.detail == (0, 21, 4, 3)          # at the moment of the refusal the job's copy is still held
    io.rollback(8)
    assert ei.value.detail == (0, 21, 4, 2) and ing.released == [(0, 20)]


# ====================================================================================================================== review B2 / B3
def _withheld3():
    d = rm._driver(nacks=[_nack(5, 5)])
    d._caps[(1, T4)] = 5                       # spares 2, 3, 4 on the host; the card has none
    job = sc._Job(id=7, programs=[], planned={}, link=0, deferred=0)
    d.job = job
    sc.CascadeSwapDriver._nack_drop(d, job, "LAND")
    assert sc.CascadeSwapDriver._spares(d, 1, T4) == [] and len(d._nackq[(1, T4)]) == 3
    return d


def _renack(d, jid):
    d.control = types.SimpleNamespace(verify=lambda block=True: True, take_nacks=lambda job=None: [_nack(5, 5)])
    job = sc._Job(id=jid, programs=[], planned={}, link=0, deferred=0)
    d.job = job
    sc.CascadeSwapDriver._nack_drop(d, job, "LAND")


def test_B2_a_failed_probe_costs_2_to_the_n_clean_commits_before_the_next_release_no_clock(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_NACK_STICKY_MAX_ROWS", "99")   # gg2: this pins the one-home probe series of a small withhold
    monkeypatch.setenv("FLLIPER_FORMHP_NACK_STICKY_MAX_ROWS", "99")   # gg2: this pins the one-home probe series of a small withhold
    monkeypatch.setenv("FLLIPER_FORMHP_NACK_STICKY_AFTER", "0")   # formhp-central-1118 gg: this pins the endless probe series (the old rule)
    def no_clock():
        raise AssertionError("the backoff read the clock")

    d = _withheld3()
    probe = sc.CascadeSwapDriver._nack_release_probe
    assert probe(d, _commit_of(1, T4, 20)) == 1                                  # release #1 ...
    _renack(d, 21)                                                               # ... followed by a NACK: failed probe, n = 1 -> 2 commits wait
    monkeypatch.setattr(sc.time, "monotonic", no_clock)
    assert [probe(d, _commit_of(1, T4, 22)), probe(d, _commit_of(1, T4, 23))] == [0, 0], "two clean commits first"
    assert probe(d, _commit_of(1, T4, 24)) == 1, "the third returns a home"
    monkeypatch.undo()
    monkeypatch.setenv("FLLIPER_FORMHP_NACK_STICKY_AFTER", "0")   # (undo() dropped it)
    monkeypatch.setenv("FLLIPER_FORMHP_NACK_STICKY_MAX_ROWS", "99")
    monkeypatch.setenv("FLLIPER_FORMHP_NACK_STICKY_MAX_ROWS", "99")
    _renack(d, 25)                                                               # failed again: n = 2 -> 4 commits
    assert d._nack_backoff[(1, T4)] == [2, 4]
    for _ in range(4):
        assert probe(d, _commit_of(1, T4, 26)) == 0
    assert probe(d, _commit_of(1, T4, 27)) == 1
    for _ in range(8):   # the exponent is capped: 2**6 = 64 clean commits at most
        _renack(d, 28)
        probe(d, _commit_of(1, T4, 29))
    assert max(v[0] for v in d._nack_backoff.values()) <= sc.CascadeSwapDriver.NACK_BACKOFF_MAX_EXP


def test_B2_a_release_without_a_following_nack_ends_the_series_and_a_late_nack_is_not_a_failed_probe():
    d = _withheld_driver()                                # 2 homes withheld
    probe = sc.CascadeSwapDriver._nack_release_probe
    d._nack_backoff = {(1, T4): [1, 0]}                   # an earlier failed probe left n = 1 behind (its commits are counted down)
    probe(d, _commit_of(1, T4, 20))                       # release, no NACK after it
    assert (1, T4) in d._nack_released
    probe(d, _commit_of(1, T4, 21))                       # the next clean commit on the key: the probe worked -> series ends (n = 0), the last home goes
    assert (1, T4) not in getattr(d, "_nack_backoff", {}) and not d._nackq
    probe(d, _commit_of(1, T4, 22))                       # nothing withheld: the mark of the last release is forgotten too
    assert (1, T4) not in d._nack_released
    before = _booked(vev.NAME).counters.get("released_then_nack", 0)
    _renack(d, 22)                                        # a much later, independent NACK
    assert _booked(vev.NAME).counters.get("released_then_nack", 0) == before


def test_B3_an_expert_that_LEAVES_the_layer_tier_also_returns_a_home_and_the_total_is_in_the_line(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_NACK_STICKY_MAX_ROWS", "99")   # gg2: this pins the one-home probe series of a small withhold
    monkeypatch.setenv("FLLIPER_FORMHP_NACK_STICKY_MAX_ROWS", "99")   # gg2: this pins the one-home probe series of a small withhold
    d = _withheld3()
    leave = types.SimpleNamespace(id=30, moves=[(1, 9, T4, 1, rm.TIER_HOST, 3)])   # source tier T4 (no arrival on T4 at all)
    assert sc.CascadeSwapDriver._nack_release_probe(d, leave) == 1
    assert len(d._nackq[(1, T4)]) == 2
    f = _booked(vev.NAME)
    v, why, extra = vev._verdict(f, 60.0)
    assert "nack_withheld_now=2" in extra and "nack_withheld_max=3" in extra


def test_gg2_a_large_withhold_is_transient_and_goes_back_whole_at_the_next_clean_commit():
    """formhp-central-1118 gg2 (P2B58: layer 45 tier 5 -- 81 orphan homes withheld for good, 83 experts on the CPU): only <= 2 withheld homes are a fixed
    offset; a larger withhold goes back whole at any clean commit, even one that does not touch the key."""
    d = _withheld_driver()
    d._nackq = {(1, T4): frozenset(range(3, 10))}               # 7 withheld homes: transient
    d._nack_backoff = {(1, T4): [6, 0]}                          # even after many failed probes
    assert sc.CascadeSwapDriver._nack_release_probe(d, _commit_of(0, T5, jid=70)) == 7
    assert (1, T4) not in d._nackq and d.skips.get("v100_nack_released_all") == 1
