# SPDX-License-Identifier: Apache-2.0
"""formhp-handback-pipe-1107 (CPU only, plain pytest, never -n): the give-back's map-up and the fill overlap per layer; the gate names where it
stands when it lets go, and does not build a hen-and-egg on the peers' ack.

Boot _1107_065248: map-up 685 ms on the map thread (drv=create:5904/153.8,
map:14.5, access:192/439.7 -- cuMemSetAccess per allocation is 440 ms of it, one call per allocation, a driver floor) and ONLY THEN the fill's copy
(~0.5 s at 20-30 GB/s): serial, ~1.3 s before the land. Now the copy of a layer starts the moment the map thread has mapped it.

Pinned:
  (1) ArenaRows.apply_plans(progress=) reports each layer after its last allocation (not on a failure of that allocation);
  (2) the pipelined fill job exists at the SUBMIT of the map-up and copies layer 0 while the map thread is still blocked on layer 1; nothing flips
      and ``k`` stays until the commit; the copy that ends before the map-up cannot land before the commit; overlap_ms > 0 on the line;
  (3) a failed map-up stops the job, nothing flips, the hand-back stays open;
  (4) switch off = the job starts only at the commit (serial);
  (5) the gate lets the decode go with a named PEER-ACK when the land is blocked on the peers' ack (no 6-s hen-and-egg), the next safe point lands it;
  (6) the TIMEOUT line names the stage, the cause, the per-stage ms and the first layer that has not returned;
  (7) instruments: map_ms / copy_ms / land_ms / overlap_ms / copy_wait_ms / pipe= on the hand-back line, FE keys, ON line.
"""
from __future__ import annotations

import concurrent.futures
import importlib.util
import logging
import os
import threading
import time
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H = ke.TIER_HOST


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_hbpipe_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PK = _sibling("test_formhp_pkgg_1027")
TK = _sibling("test_formhp_handbacktick_1030")
G = _sibling("test_formhp_handback_gate_1107")  # _lent_world / _open_handback / _sched / _host_count


def _WAIT_PRICE(self, hb, stage, **kw):
    return {"verdict": "wait", "why": "test stand-in price: wait", "stage": stage, "rem_ms": None, "thr_ms": None, "e_ms": None, "w_ms": None, "h": None,
            "text": "test stand-in price: wait"}


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    for k in ("FLLIPER_FORMHP_HANDBACK_GATE", "FLLIPER_FORMHP_HANDBACK_GATE_MS", "FLLIPER_FORMHP_HANDBACK_PIPE"):
        monkeypatch.delenv(k, raising=False)
    ke._WAIT_MAPUP_SAID.clear()
    # formhp-handback-nowait-1107: this file pins the MECHANICS of a wait at the gate (stages, timeout, spin guard, lines); the price that decides
    # WHETHER the decode waits is pinned in test_formhp_handback_nowait_1107.py -- here a stand-in price always says "wait" (the pre-nowait gate)
    monkeypatch.setattr(ke.HostKvElastic, "gate_price", _WAIT_PRICE)
    ke.gate_price_reset()
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


@pytest.fixture
def mapthread(monkeypatch):
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdflip-lend-map")
    monkeypatch.setattr(ke, "_mapup_executor", lambda: ex)
    yield ex
    ex.shutdown(wait=True)


def _slow_second_layer(w, fail=False):
    """The spans of the SECOND call (layer 1) block until the test opens the gate (or fail): the map thread has mapped layer 0 and no more."""
    gate, at1 = threading.Event(), threading.Event()
    base = w.spans.set_spans
    n = {"calls": 0}

    def set_spans(ptr, spans, now):
        n["calls"] += 1
        if n["calls"] == 2:
            at1.set()
            assert gate.wait(10.0)
            if fail:
                return 12
        return base(ptr, spans, now)

    w.spans.set_spans = set_spans
    return gate, at1


# (1) -----------------------------------------------------------------------------------------------------------------------
def test_apply_plans_reports_each_layer_after_its_last_allocation_and_not_a_failed_one():
    w = PK._real_world()
    w.ex.grow(7000)  # 6 -> 3 rows
    seen = []
    assert w.ex.arena.apply_plans(6, progress=seen.append) == 0
    assert seen == [0, 1]
    w.ex.arena.commit_rows(6)
    w.ex.arena.set_rows(3)
    base = w.spans.set_spans
    n = {"c": 0}

    def flaky(ptr, spans, now):
        n["c"] += 1
        return 7 if n["c"] == 2 else base(ptr, spans, now)

    w.spans.set_spans = flaky
    seen2 = []
    assert w.ex.arena.apply_plans(6, progress=seen2.append) == 7
    assert seen2 == [0]  # layer 1's allocation failed: not reported


# (2) -----------------------------------------------------------------------------------------------------------------------
def test_the_copy_of_layer_0_runs_while_the_map_thread_is_still_on_layer_1_and_the_land_waits_for_the_commit(mapthread, caplog):
    w = G._lent_world()
    gate, at1 = _slow_second_layer(w)
    G._open_handback(w)  # shrink: the map-up goes to the map thread; the pipelined fill is planned at the submit
    job = w.ex._fill_job
    assert job is not None and job.get("pipe") is not None, "the fill must start at the submit of the map-up"
    assert at1.wait(10.0)  # the map thread is inside layer 1
    deadline = time.monotonic() + 10.0
    while int(job["pos"]) < 2 and time.monotonic() < deadline:  # layer 0's two batches (3 victims, batch 2)
        time.sleep(0.002)
    assert job["pos"] == 2 and not job["finished"].is_set(), "layer 0 must be copied while layer 1 is not mapped yet"
    assert w.ex.__dict__.get("_mapup") is not None and w.ex.k == 3 and G._host_count(w) == [3, 3]  # nothing committed, nothing flipped
    gate.set()
    assert job["copied"].wait(10.0)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    assert w.ex.fill_free() is None and G._host_count(w) == [3, 3] and w.ex._fill_job is job  # copied, map done, NOT committed: no land
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        w.ex.mapup_finish()  # the commit ...
        w.ex.fill_free()  # ... and the land
        w.ex.handback_check()
    assert G._host_count(w) == [6, 6] and w.ex.k == 6
    hb = w.ex.last_handback
    assert hb["lent_back"] == hb["lent_rows"] == 6 and hb["pipe"] == 1 and hb["map_ms"] >= 0.0 and hb["copy_ms"] > 0.0 and hb["land_ms"] >= 0.0
    assert hb["overlap_ms"] > 0.0, hb  # the map thread and the fill thread ran at the same time
    line = [r.getMessage() for r in caplog.records if ke.HANDBACK_MARK in r.getMessage() and " ms=" in r.getMessage() and "lent_back=6" in r.getMessage()]
    assert line and all(k in line[-1] for k in ("map_ms=", "copy_ms=", "land_ms=", "overlap_ms=", "copy_wait_ms=", "pipe=1"))


def test_the_gate_returns_with_every_victim_back_through_the_pipelined_path(mapthread):
    w = G._lent_world()
    s = G._sched()
    G._open_handback(w)
    assert w.ex._fill_job.get("pipe") is not None
    assert hooks.handback_gate(s, TK._batch("DECODE")) is not None
    assert w.ex._handback is None and w.ex.last_handback["lent_back"] == 6 and G._host_count(w) == [6, 6]


# (3) -----------------------------------------------------------------------------------------------------------------------
def test_a_failed_map_up_stops_the_job_nothing_flips_and_the_hand_back_stays_open(mapthread):
    w = G._lent_world()
    gate, at1 = _slow_second_layer(w, fail=True)
    G._open_handback(w)
    job = w.ex._fill_job
    assert at1.wait(10.0)
    gate.set()
    assert job["finished"].wait(10.0)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    assert w.ex.mapup_finish() is None  # rolled back there, nothing committed
    assert w.ex._fill_job is None and G._host_count(w) == [3, 3] and w.ex.k == 3 and w.ex._handback is not None
    assert w.ex.room_owed is True


# (4) -----------------------------------------------------------------------------------------------------------------------
def test_switch_off_is_serial_the_job_starts_only_at_the_commit(mapthread, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_PIPE", "0")
    w = G._lent_world()
    G._open_handback(w)
    assert w.ex._fill_job is None
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    w.ex.mapup_finish()
    job = w.ex._fill_job
    assert job is not None and job.get("pipe") is None


# (5) -----------------------------------------------------------------------------------------------------------------------
def test_a_land_blocked_on_the_peers_ack_lets_the_decode_go_named_not_after_six_seconds(mapthread, caplog):
    w = G._lent_world()
    s = G._sched()
    G._open_handback(w)
    job = w.ex._fill_job
    assert job["copied"].wait(10.0)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    w.state["busy"] = "the last table record is not acked by both peers yet"  # a COMMIT before the land: acked at the peers' next round START
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        t0 = time.monotonic()
        did = hooks.handback_gate(s, TK._batch("DECODE"))
        dt = time.monotonic() - t0
    assert did == "peer-ack" and dt < 2.0, (did, dt)
    assert w.ex._sp_wanted == "land busy"  # the next pause asks again
    txt = [r.getMessage() for r in caplog.records if "GATE PEER-ACK" in r.getMessage()]
    assert txt and "stage=peer-ack" in txt[0] and "not acked" in txt[0] and "stage_ms=" in txt[0] and "first_layer=" in txt[0]
    assert w.ex._handback is not None
    w.state["busy"] = None  # the decode's first round start acked it
    assert w.ex.handback_serve() is not None
    assert w.ex._handback is None and w.ex.last_handback["gate_why"] == "peer-ack" and w.ex.last_handback["lent_back"] == 6


# (6) -----------------------------------------------------------------------------------------------------------------------
def test_the_timeout_line_names_stage_cause_stage_ms_and_the_first_layer_not_back(mapthread, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "250")
    w = G._lent_world()
    gate, at1 = _slow_second_layer(w)  # layer 1 never gets its pages within the budget
    s = G._sched()
    G._open_handback(w)
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        did = hooks.handback_gate(s, TK._batch("DECODE"))
    assert did == "timeout" and at1.is_set()
    txt = [r.getMessage() for r in caplog.records if "GATE TIMEOUT" in r.getMessage()]
    assert txt
    m = txt[0]
    assert "stage=map-up" in m and "cause=the map thread has not finished" in m and "stage_ms=map-up:" in m
    assert "first_layer=0 first_layer_rest=3 layers_left=2" in m and "map_layers_left=1" in m
    gate.set()


# (7) -----------------------------------------------------------------------------------------------------------------------
def test_on_line_and_feature_effect_stage_keys(mapthread, caplog):
    from flliper.srt import feature_effect as fe

    w = G._lent_world()
    s = G._sched()
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        G._open_handback(w)
        hooks.handback_gate(s, TK._batch("DECODE"))
    assert "FORMHP-ROOM-HANDBACK PIPE ON" in caplog.text
    f = fe._FEATURES.get("handback-return")
    assert f is not None and all(f.samples.get(k) for k in ("copy_ms", "land_ms"))
    assert ke.HANDBACK_RETURN_TARGET_MS == 1000.0


def test_a_pipelined_copy_that_ended_before_the_map_up_is_no_ready_step_and_burns_no_pause_retry(mapthread):
    w = G._lent_world()
    gate, at1 = _slow_second_layer(w)
    G._open_handback(w)
    job = w.ex._fill_job
    assert at1.wait(10.0)
    assert w.ex.safe_point_ready() is False  # the map thread has not finished, the job is not copied: nothing to serve
    n = w.ex.__dict__.get("_sp_retry", 0)
    assert w.ex.handback_serve() is None and w.ex.__dict__.get("_sp_retry", 0) == n
    gate.set()
    assert job["copied"].wait(10.0)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    assert w.ex.safe_point_ready() is True  # now the commit is ready (the land follows it in the same pass)
    assert w.ex.handback_serve() is not None and w.ex._handback is None and w.ex.last_handback["lent_back"] == 6


# --- re-review P1-P4 ----------------------------------------------------------------------------------------------------------------
def test_p1_a_failed_map_up_rolls_back_only_after_the_fill_that_copies_into_its_layers_went_quiet(mapthread):
    """The map thread fails at layer 1 while the fill thread still copies layer 0's batch: the roll-back (cuMemUnmap) must wait for the copies."""
    w = G._lent_world()
    ev = []
    mapgate = threading.Event()
    base = w.spans.set_spans
    n = {"c": 0}

    def set_spans(ptr, spans, now):
        n["c"] += 1
        if n["c"] == 2:
            assert mapgate.wait(10.0)
            ev.append("map-fail")
            return 12
        if n["c"] > 2:
            ev.append("rollback")
        return base(ptr, spans, now)

    w.spans.set_spans = set_spans
    convgate, inside = TK._gated(w, 2)  # the fill thread's 2nd conversion launch (layer 0, batch 2) blocks: a copy is in flight
    G._open_handback(w)
    job = w.ex._fill_job
    assert inside.wait(10.0)
    mapgate.set()  # layer 1 fails now
    deadline = time.monotonic() + 5.0
    while "map-fail" not in ev and time.monotonic() < deadline:
        time.sleep(0.002)
    time.sleep(0.2)
    assert ev == ["map-fail"], ev  # NO roll-back under the running copy
    convgate.set()  # the copy ends; the thread sees the failed map-up and goes quiet
    assert job["finished"].wait(10.0)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    assert ev[0] == "map-fail" and "rollback" in ev and ev.index("rollback") > 0
    assert w.ex.mapup_finish() is None and w.ex._fill_job is None and G._host_count(w) == [3, 3]


def test_p2_no_pipelined_plan_for_the_synchronous_fill(mapthread):
    w = G._lent_world()
    w.ex._fill_async_broken = "RuntimeError: x"  # the async fill broke earlier: the synchronous fill (store.write by the plan) takes over
    wrote = []
    base = w.store.write
    w.store.write = lambda tier, l, addr, staged: (wrote.append((tier, l, addr)), base(tier, l, addr, staged))[1]
    G._open_handback(w)
    assert w.ex._fill_job is None and w.ex.__dict__.get("_pipe_k") is None
    assert not [x for x in wrote if x[0] == H and x[2] >= 3], wrote  # nothing written into rows above the ones that have pages
    assert w.ex._host_bound(0) == w.ex.arena.rows_of(0, w.ex.k) == 3  # the committed level, never the target
    w2 = G._lent_world(background=False)  # no fill thread: no pipe at all
    G._open_handback(w2)
    assert w2.ex._mapup.get("pipe") is None and w2.ex._fill_job is None


def test_p3_the_pipelined_batch_fit_books_the_map_up_bytes(mapthread, monkeypatch):
    import torch

    from flliper.srt import formhp_chunk_fit as CF

    MIB = 2**20
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (300 * MIB, 1 << 40), raising=False)
    monkeypatch.setattr(CF, "fill_line_bytes", lambda: 100 * MIB)
    monkeypatch.setattr(ke, "fill_transient_estimate", lambda n, mv: 50 * MIB)
    w = G._lent_world()
    assert w.ex._fill_batch_fit(8, None) == 4  # (300 - 100) / 50
    w.ex._mapup = {"ch": types.SimpleNamespace(arena_mib=100.0)}
    w.ex._pipe_k = 6
    assert w.ex._fill_batch_fit(8, None) == 2  # the map-up's 100 MiB are not free: (200 - 100) / 50
    w.ex._pipe_k = None
    w.ex._mapup = None


def test_p4_copy_ms_runs_to_the_copy_event_and_the_overlap_excludes_the_wait(mapthread):
    w = G._lent_world()
    gate, at1 = _slow_second_layer(w)
    G._open_handback(w)
    job = w.ex._fill_job
    assert at1.wait(10.0)
    time.sleep(0.15)  # the fill thread waits ~150 ms for layer 1's pages
    gate.set()
    assert job["copied"].wait(10.0)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    w.ex.mapup_finish()
    w.ex.fill_free()
    w.ex.handback_check()
    hb = w.ex.last_handback
    assert hb["copy_ms"] >= (job["t_copied"] - job["t_thr0"]) * 1e3 - 1.0 and job["t_copied"] >= job["t_thr1"]
    assert hb["copy_wait_ms"] >= 100.0
    span = (min(job["pipe"].t1, job["t_copied"]) - max(job["pipe"].t0, job["t_thr0"])) * 1e3
    assert 0.0 <= hb["overlap_ms"] <= max(0.0, span - hb["copy_wait_ms"]) + 1.0


# --- re-review Q1-Q3 ----------------------------------------------------------------------------------------------------------------
import contextlib  # noqa: E402


def _sync_lane(monkeypatch, events, begin_raises=False):
    """A fill lane that counts as a card lane (cuda=True): its stream's synchronize() is logged, nothing else touches a device."""
    import torch

    class Stream:
        def synchronize(self):
            events.append("sync")

        def wait_stream(self, s):
            pass

    class SyncLane(ke._FillLane):
        def __init__(self, dev):
            self.dev, self.cuda, self.stream = dev, True, Stream()

        def begin(self, extra=()):
            if begin_raises:
                raise RuntimeError("no fill stream")

        def ctx(self):
            return contextlib.nullcontext()

        def record(self):
            return None

    monkeypatch.setattr(ke, "_FillLane", SyncLane)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None, raising=False)


@pytest.mark.parametrize("how", ["thread-error", "outside-stop"])
def test_q1_the_fill_stream_is_drained_before_quiet_after_a_thread_error_or_a_stop(mapthread, monkeypatch, how):
    ev = []
    _sync_lane(monkeypatch, ev)
    w = G._lent_world()
    mapgate = threading.Event()
    base = w.spans.set_spans
    n = {"c": 0}

    def set_spans(ptr, spans, now):
        n["c"] += 1
        if n["c"] == 2:
            assert mapgate.wait(10.0)
            return 12
        if n["c"] > 2:
            ev.append("rollback")
        return base(ptr, spans, now)

    w.spans.set_spans = set_spans
    if how == "thread-error":  # the 2nd batch (layer 0) raises: the first batch's copies are issued and may still run
        conv = w.store.mover.cpu_to_marlin_stacked
        k = {"n": 0}

        def boom(rows):
            k["n"] += 1
            if k["n"] == 2:
                raise RuntimeError("staging OOM")
            return conv(rows)

        w.store.mover.cpu_to_marlin_stacked = boom
    G._open_handback(w)
    job = w.ex._fill_job
    assert job is not None and job.get("pipe") is not None
    if how == "outside-stop":  # the thread waits for layer 1's pages; a settle / ahead_stop tells it to stop
        deadline = time.monotonic() + 10.0
        while int(job["pos"]) < 2 and time.monotonic() < deadline:
            time.sleep(0.002)
        job["stop"].set()
    assert job["copied"].wait(10.0)
    assert "sync" in ev and "rollback" not in ev, ev  # drained, and the map thread is still before its failure
    mapgate.set()
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    assert ev.index("sync") < ev.index("rollback"), ev


def test_q2_a_lane_that_cannot_begin_leaves_no_phantom_copy_for_the_map_thread_to_wait_for(mapthread, monkeypatch):
    ev = []
    _sync_lane(monkeypatch, ev, begin_raises=True)
    w = G._lent_world()
    G._open_handback(w)
    pipe = w.ex._mapup["pipe"]
    assert w.ex._fill_job is None and w.ex._fill_async_broken  # _fill_abort: the synchronous fill from now on
    assert pipe.quiet.is_set()
    t0 = time.monotonic()
    assert pipe.fail_and_quiesce(30.0) is True and time.monotonic() - t0 < 1.0  # a later map-up failure would not block 30 s


def test_q3_the_pipe_on_line_no_longer_says_a_commit_waits_for_the_next_round_start(mapthread, caplog):
    w = G._lent_world()
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        G._open_handback(w)
    on = [r.getMessage() for r in caplog.records if "PIPE ON" in r.getMessage()]
    assert on and "next round start" not in on[0] and "ackrel-1028" in on[0]
