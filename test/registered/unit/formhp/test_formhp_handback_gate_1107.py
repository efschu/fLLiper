# SPDX-License-Identifier: Apache-2.0
"""formhp-handback-gate-1107 (CPU only, plain pytest, never -n): the decode waits for the hand-back's return, and every step of the return is
served the moment its thread / event is done -- not at a scheduler tick.


Evidence (boot_weg2_dkrnfnvfp4bbar1sw311070652_c88eb111a8_1107_065248.D.log, 5 cards, one 14.5k-row prompt, lend 11959 MiB, 4574 victims):
  LONGREST END (prefill-done), hand-back opened, room() first phase (empty_cache on the side thread) -> the decode's 64-round C++ RUN starts
  FORMHP-ROOM-HANDBACK ... the give-back's second phase, 10 s later (the next scheduler iteration), map-up submitted (map thread 685 ms)
  FORMHP-KVELASTIC shrink ... map-up committed, 9 s later (the next iteration), the fill starts
  FORMHP-KVELASTIC fill promoted=4526 wall_ms=12027.8 (the copy thread was done long before; the land waited for the next iteration)
  = ~31 s of decode on cold experts for a return that is 11.9 GiB at 20-30 GB/s.

Pinned:
  (a) the return STARTS at the prefill-end event: with no round tick at all, the gate before the decode batch opens the give-back;
  (b) the map-up's commit and the fill's land run at the safe point (``handback_pre_run`` / the gate) the moment the thread is done, without a tick;
      the threads' ends ask the C++ RUN to end (``RunDriver.request``) so the safe point is one round away, not one RUN;
  (c) the decode batch waits until every lent victim is back (lent_back == lent_rows) -- a held copy keeps the gate closed;
  (d) a timeout is NAMED (GATE TIMEOUT stage=..), the decode starts, the return goes on at the next safe point; one gate per record;
  (e) the side stage: the gate parks on the side thread's result and then runs room()'s second phase;
  instruments: decode_wait_ms / gate= on the hand-back line, POST-RETURN cold_total, FEATURE-EFFECT handback-return against 1000 ms, ON line;
  the scheduler calls the gate right before handback_pre_run in both loops; switch off = the old tick path.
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

from flliper.srt import formhp_handback_side as HB  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H = ke.TIER_HOST
SCHED_PY = Path(ke.__file__).with_name("managers") / "scheduler.py"


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_hbgate_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PK = _sibling("test_formhp_pkgg_1027")  # the real-dtype store, the card mover on CPU tensors
TK = _sibling("test_formhp_handbacktick_1030")  # _gated (the fill thread held inside a conversion), _FM/_batch


def _WAIT_PRICE(self, hb, stage, **kw):
    return {"verdict": "wait", "why": "test stand-in price: wait", "stage": stage, "rem_ms": None, "thr_ms": None, "e_ms": None, "w_ms": None, "h": None,
            "text": "test stand-in price: wait"}


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    for k in ("FLLIPER_FORMHP_HANDBACK_GATE", "FLLIPER_FORMHP_HANDBACK_GATE_MS", "FLLIPER_FORMHP_HANDBACK_EAGER"):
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


def _sched(fit=None):
    return types.SimpleNamespace(_formhp_kvelastic_broken=None, _formhp_chunk_fit=fit, chunked_req=None, waiting_queue=[], running_batch=None,
                                 last_batch=None)


def _lent_world(background=True):
    w = PK._real_world()
    w.ex.background = background
    w.ex.fill_batch = 2
    w.ex.set_transient(600)  # the chunk room lends 3 rows per layer: experts 1, 3, 5 go to the CPU tier
    assert w.ex.k == 3 and all(w.ex.lent[l] == {1: 4, 3: 6, 5: 8} for l in range(w.L))
    ke.install(w.ex)
    return w


def _giveback_fit(w, calls=None):
    """room(): the whole room goes back (the shrink submits the map-up to the map thread; no side phase in this fake)."""

    def room(*a, **k):
        if calls is not None:
            calls.append((a, k))
        w.ex.set_transient(0)

    return types.SimpleNamespace(cap=16384, room=room)


def _no_tick(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a scheduler tick ran: the return must not wait for one")

    monkeypatch.setattr(ke, "scheduler_tick", boom)
    monkeypatch.setattr(hooks, "round_tick", boom)


def _host_count(w):
    return [int((w.live.tier_of[l] == H).sum()) for l in range(w.L)]


def _hb_lines(caplog):
    return [r.getMessage() for r in caplog.records if ke.HANDBACK_MARK in r.getMessage()]


# ---------------------------------------------------------------------------------------------------------------------------
# (a) the return starts at the prefill-end event, no tick
# ---------------------------------------------------------------------------------------------------------------------------
def test_a_the_return_starts_at_the_prefill_end_event_and_finishes_before_the_decode_without_any_tick(mapthread, monkeypatch, caplog):
    w = _lent_world()
    _no_tick(monkeypatch)
    calls = []
    s = _sched(_giveback_fit(w, calls))
    assert w.ex._handback is None and w.ex.transient > 0
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        did = hooks.handback_gate(s, TK._batch("DECODE"))  # the decode batch about to launch is the first look after the prefill
    assert did is not None and hooks.gate_fails() == 0
    assert calls and calls[0][0] == (16384, 0)  # the give-back was asked by the gate itself (no round_tick ran)
    assert w.ex._handback is None  # the record closed inside the gate
    hb = w.ex.last_handback
    assert hb["lent_rows"] == 6 and hb["lent_back"] == 6 and hb["displaced"] == 0, hb
    assert _host_count(w) == [6, 6]  # the decode's own placement, the lent victims restored
    assert hb["decode_wait_ms"] >= 0.0 and hb["gate_why"] in ("closed", "back") and hb["return_ms"] >= 0.0
    line = [m for m in _hb_lines(caplog) if " ms=" in m and "lent_back=6" in m]
    assert line and "decode_wait_ms=" in line[-1] and "gate=" in line[-1] and "target < 1000 ms" in line[-1]
    assert "GATE ok" in caplog.text


def test_a2_a_normal_iteration_does_not_start_the_give_back_twice(mapthread, monkeypatch):
    """round_tick already ran the give-back this iteration (ticks moved since the gate's last look): the gate only drives what is open."""
    w = _lent_world()
    calls = []
    s = _sched(_giveback_fit(w, calls))
    w.ex._hb_ticks = 1  # a tick reached the give-back since the gate's last look (seen = 0)
    assert hooks.handback_gate(s, TK._batch("DECODE")) is None and calls == [] and w.ex._handback is None


# ---------------------------------------------------------------------------------------------------------------------------
# (b) the map-up's commit and the fill's land run at the safe point the moment the thread is done
# ---------------------------------------------------------------------------------------------------------------------------
def test_b_map_up_commit_and_land_run_at_the_pre_forward_point_without_a_tick(mapthread, monkeypatch):
    w = _lent_world()
    gate, inside = TK._gated(w, 2)  # the copies are held on the fill thread: the land cannot come early
    _no_tick(monkeypatch)
    s = _sched()
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.ex.set_transient(0)  # the give-back: the map-up goes to the map thread
    assert w.ex.__dict__.get("_mapup") is not None and w.ex.k == 3
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    deadline = time.monotonic() + 5.0
    while not w.ex.__dict__.get("_sp_wanted") and time.monotonic() < deadline:  # the map thread's end flagged the step
        time.sleep(0.002)
    assert w.ex._sp_wanted == "map-up done"
    assert hooks.handback_pre_run(s, TK._batch("EXTEND")) == "copying"  # the safe point before a forward: the commit, no tick
    assert w.ex._sp_wanted is None and w.ex.__dict__.get("_mapup") is None and w.ex.k == 6, "the map-up was not committed at the safe point"
    job = w.ex._fill_job
    assert job is not None and inside.wait(10.0) and not job["copied"].is_set()
    gate.set()
    assert job["copied"].wait(10.0)  # the copy thread's end is the event ...
    assert w.ex._sp_wanted == "fill copied"  # ... it flags the land
    assert hooks.handback_pre_run(s, TK._batch("EXTEND")) == "landed"  # the land, again without a tick
    assert w.ex._handback is None and w.ex.last_handback["lent_back"] == 6 and _host_count(w) == [6, 6]
    assert w.ex.counters["safe_point_asks"] >= 2


def test_b2_a_ready_step_inside_a_run_pauses_the_engine_and_is_served_at_the_pause_without_a_run_end(mapthread, monkeypatch):
    """T1: inside a C++ RUN the scheduler iterates ``loop_step`` all through; a thread's flag asks the engine for its round-boundary pause (the swap
    commit's way) and the ready steps run THERE (map-up commit, the land) -- the RUN is not ended, no tick runs."""
    monkeypatch.setenv("FLLIPER_FORMHP_MAPUP_COMMIT_PRIORITY", "0")   # formhp-7xb5-1109: this test pins the ONE-PAUSE form (commit waits for the copy end); the priority form: test_formhp_mapup_priority_1109.py
    from flliper.srt.speculative import formhp_round_run_sched as RS

    # (formhp-runwake-1109: this fake RUN's driver has no engine wake fd -- ``wake_capable`` is absent, the loop never sleeps in a poller)
    w = _lent_world()
    gate, inside = TK._gated(w, 2)
    _no_tick(monkeypatch)
    fit = _giveback_fit(w)
    sched = _sched(fit)

    class Drv:
        def __init__(self):
            self.consumed = types.SimpleNamespace(value=100)
            self.pause = types.SimpleNamespace(req=0, at=0, resume=0)
            self.pauses, self.resumed, self.ends = 0, [], []

        def request(self, ev, payload=None):
            self.ends.append(ev)

        def request_pause(self):
            self.pause.at, self.pause.resume, self.pause.req = 0, 0, 101
            self.pauses += 1
            return 101

        def step(self):
            return None  # the RUN goes on

        def paused_round(self):
            return int(self.pause.at) - 1 if self.pause.at else None

        def resume_pause(self, r):
            self.pause.at, self.pause.req, self.pause.resume = 0, 0, r + 1
            self.resumed.append(r)

    bounds = []
    st = RS.SchedRun(types.SimpleNamespace(cxxrun_boundary=lambda batch, p: bounds.append(p)))
    st.batch = types.SimpleNamespace()
    st.driver = Drv()
    sched.__dict__["_cxxrun"] = st
    drv = st.driver
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.ex.set_transient(0)  # the map-up on the map thread
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    # formhp-onepause-1107 (the semantics changed on purpose): the pipelined map-up finished BEFORE the copies (the fill thread is held in its 2nd conversion):
    # its commit is only half a step, nothing asks the pause -- ONE pause commits and lands once the copy ends
    time.sleep(0.05)
    assert not w.ex.sp_flag_valid() and w.ex.safe_point_ready() is False   # (a hint raised before the fill job was attached is stale: it asks no pause)
    assert RS.loop_step(sched) is True and drv.pauses == 0, "a map-up that is only half a step must not pause the RUN"
    job = w.ex._fill_job
    assert job is not None and inside.wait(10.0) and not job["copied"].is_set()
    gate.set()
    assert job["copied"].wait(10.0) and w.ex._sp_wanted == "fill copied"
    assert RS.loop_step(sched) is True and drv.pauses == 1 and drv.resumed == []  # the copy end asked the pause (the engine is not there yet)
    assert RS.loop_step(sched) is True and drv.pauses == 1  # asked once: a pause already asked and not resumed is not asked again
    drv.pause.at = 102  # the engine arrives at its pause (round 101); every round before it is consumed
    drv.consumed.value = 101
    assert RS.loop_step(sched) is True and drv.resumed == [101] and bounds == [101]
    assert w.ex.__dict__.get("_mapup") is None and w.ex.k == 6, "the map-up was not committed at the pause"
    assert w.ex._handback is None and w.ex.last_handback["lent_back"] == 6 and _host_count(w) == [6, 6], "commit AND land in the one pause"
    assert drv.ends == [], "the RUN must not be ended"
    assert RS.loop_step(sched) is True and drv.pauses == 1  # nothing flagged any more: no further pause


def test_b3_no_flag_no_pause_and_a_flag_only_beside_an_open_return(mapthread):
    from flliper.srt.speculative import formhp_round_run_sched as RS

    w = _lent_world()
    w.ex.__dict__.pop("_owed_pending", None)   # formhp-stepwait-1110 L2: the rows the lend itself owes are a WAITED step (test_formhp_stepwait_1110); this test pins a FOREIGN event without a waiter
    assert RS._handback_wanted() is None
    w.ex.request_safe_point("x")  # (review A3) no hand-back / OWED-TAIL open: a foreign map-up / fill is not the return's -- no flag, no pause
    assert RS._handback_wanted() is None and w.ex.__dict__.get("_sp_wanted") is None
    w.ex.handback_start("prefill-done")
    w.ex.request_safe_point("x")
    assert RS._handback_wanted() is w.ex


# ---------------------------------------------------------------------------------------------------------------------------
# (c) the decode waits until every lent victim is back
# ---------------------------------------------------------------------------------------------------------------------------
def _open_handback(w):
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    w.ex.set_transient(0)


def test_c_the_decode_batch_waits_while_the_copy_runs_and_goes_on_only_when_every_victim_is_back(mapthread, monkeypatch):
    w = _lent_world()
    gate, inside = TK._gated(w, 2)  # the fill thread blocks inside its 2nd conversion launch
    s = _sched()
    _open_handback(w)
    out = {}

    def run():
        out["did"] = hooks.handback_gate(s, TK._batch("DECODE"))
        out["t"] = time.monotonic()

    t0 = time.monotonic()
    th = threading.Thread(target=run)
    th.start()
    assert inside.wait(10.0)  # the copies are running
    time.sleep(0.15)
    assert th.is_alive() and "did" not in out, "the decode batch must not launch while the lent victims are still on the CPU tier"
    assert w.ex._handback is not None and _host_count(w) == [3, 3]
    gate.set()  # the copy finishes -> the thread's end is the event; the land follows at once in the gate
    th.join(10.0)
    assert not th.is_alive() and out["did"] is not None
    assert w.ex._handback is None
    hb = w.ex.last_handback
    assert hb["lent_back"] == hb["lent_rows"] == 6 and _host_count(w) == [6, 6]  # back BEFORE the gate returned
    assert hb["decode_wait_ms"] >= 140.0 and out["t"] - t0 >= 0.14
    assert hb["gate_why"] in ("closed", "back")


# ---------------------------------------------------------------------------------------------------------------------------
# (d) the timeout fallback is named; the return goes on at the next safe point
# ---------------------------------------------------------------------------------------------------------------------------
def test_d_a_timeout_is_named_the_decode_starts_and_the_return_goes_on_at_the_next_safe_point(mapthread, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "200")
    w = _lent_world()
    gate, inside = TK._gated(w, 2)
    s = _sched()
    _open_handback(w)
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        t0 = time.monotonic()
        did = hooks.handback_gate(s, TK._batch("DECODE"))
        dt = time.monotonic() - t0
    assert inside.is_set() and did == "timeout" and 0.15 <= dt < 5.0
    assert w.ex._handback is not None and w.ex._handback["gate_why"] == "timeout"
    txt = [r.getMessage() for r in caplog.records if "GATE TIMEOUT" in r.getMessage()]
    assert txt and "stage=fill-copy" in txt[0] and "lent_back=0/6" in txt[0] and "waited_ms=" in txt[0]
    assert hooks.handback_gate(s, TK._batch("DECODE")) is None  # one gate per record: the decode is not held twice
    gate.set()  # the copy ends later: its end is the event that flags the land (the RUN's pause serves it, or the next safe point)
    job = w.ex._fill_job
    assert job["copied"].wait(10.0)
    assert w.ex._sp_wanted == "fill copied"
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        assert hooks.handback_pre_run(s, TK._batch("EXTEND")) == "landed"  # the next safe point lands it
    assert w.ex._handback is None and w.ex.last_handback["lent_back"] == 6
    line = [m for m in _hb_lines(caplog) if " ms=" in m and "lent_back=6" in m]
    assert line and "gate=timeout" in line[-1] and "decode_wait_ms=" in line[-1]


def test_d2_switch_off_is_the_tick_path(mapthread, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE", "0")
    w = _lent_world()
    s = _sched(_giveback_fit(w))
    _open_handback(w)
    assert hooks.handback_gate(s, TK._batch("DECODE")) is None and w.ex._handback is not None
    assert "gate_t0" not in w.ex._handback


def test_d3_an_extend_batch_or_no_batch_is_never_held(mapthread):
    w = _lent_world()
    s = _sched(_giveback_fit(w))
    _open_handback(w)
    assert hooks.handback_gate(s, TK._batch("EXTEND")) is None
    assert hooks.handback_gate(s, None) is None
    assert w.ex._handback is not None and "gate_t0" not in w.ex._handback


# ---------------------------------------------------------------------------------------------------------------------------
# (e) the side stage: the gate parks on the side thread's result, then room()'s second phase runs
# ---------------------------------------------------------------------------------------------------------------------------
def test_e_the_gate_parks_on_the_side_result_and_runs_the_second_phase(mapthread, monkeypatch):
    w = _lent_world()
    state = {"pending": True, "room_calls": 0}
    done = threading.Event()
    monkeypatch.setattr(HB, "pending", lambda: state["pending"])

    def wait_result(timeout_s):
        done.wait(timeout_s)
        return done.is_set()

    monkeypatch.setattr(HB, "wait_result", wait_result)

    def room(*a, **k):
        state["room_calls"] += 1
        state["pending"] = False  # take(): the result is consumed, room() maps back
        w.ex.set_transient(0)

    s = _sched(types.SimpleNamespace(cap=16384, room=room))
    w.ex.handback_start("prefill-done")  # the first phase ran at the prefill end: the rows stay lent, the side request pending
    w.ex.handback_mark_end()
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("did", hooks.handback_gate(s, TK._batch("DECODE"))))
    th.start()
    time.sleep(0.1)
    assert th.is_alive() and state["room_calls"] == 0, "the second phase must wait for the side result"
    threading.Timer(0.05, done.set).start()  # the side thread's result arrives
    th.join(10.0)
    assert not th.is_alive() and state["room_calls"] == 1 and w.ex._handback is None
    assert w.ex.last_handback["lent_back"] == 6 and w.ex.last_handback["gate_why"] in ("closed", "back")


def test_e3_the_pause_serves_the_second_phase_when_the_side_result_is_there(mapthread, monkeypatch):
    w = _lent_world()
    state = {"pending": True, "room_calls": 0, "result": False}
    monkeypatch.setattr(HB, "pending", lambda: state["pending"])
    monkeypatch.setattr(HB, "wait_result", lambda t: state["result"])

    def room(*a, **k):
        state["room_calls"] += 1
        state["pending"] = False
        w.ex.set_transient(0)

    s = _sched(types.SimpleNamespace(cap=16384, room=room))
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    assert hooks.handback_serve(s) is None and state["room_calls"] == 0  # the result is not there: skipped, nothing waits
    state["result"] = True
    did = hooks.handback_serve(s)
    assert did.startswith("room") and state["room_calls"] == 1  # at the pause the second phase runs (a map thread that is already done: committed in the same pass)
    for _ in range(50):
        if w.ex.k == 6:
            break
        concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0) if w.ex.__dict__.get("_mapup") is not None else None
        _j = getattr(w.ex, "_fill_job", None)
        if _j is not None and _j.get("copied") is not None:
            _j["copied"].wait(60.0)  # formhp-onepause-1107: a pipelined commit is served together with the land (the copies done)
        hooks.handback_serve(s)
    assert w.ex.k == 6 and hooks.serve_fails() == 0


def test_e4_a_land_that_finds_the_channel_busy_asks_the_next_pause_a_few_times_only(mapthread, monkeypatch):
    w = _lent_world()
    _open_handback(w)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    s = _sched()
    w.ex.mapup_finish()
    job = w.ex._fill_job
    assert job["copied"].wait(10.0)
    monkeypatch.setattr(w.ex, "ready", lambda ack=True: "the last table record is not acked by both peers yet", raising=False)
    asks = 0
    for _ in range(ke.SERVE_LAND_RETRIES + 4):
        w.ex._sp_wanted = None
        w.ex.handback_serve()
        asks += 1 if w.ex.__dict__.get("_sp_wanted") else 0
    assert asks == ke.SERVE_LAND_RETRIES and w.ex._handback is not None  # bounded: no pause storm
    monkeypatch.undo()
    assert w.ex.handback_serve() is not None


def test_e2_wait_result_parks_on_the_event_not_a_tick(monkeypatch):
    HB.reset_for_tests()
    monkeypatch.setattr(HB, "available", lambda: True)
    rs = HB._rs()
    monkeypatch.setattr(rs, "apply_ready", lambda: 0)
    HB._S["pending"] = {"t_post": 1.0}
    t0 = time.monotonic()
    assert HB.wait_result(0.05) is False and time.monotonic() - t0 >= 0.04  # nothing came: out of time
    threading.Timer(0.05, lambda: (HB._RES.append({"seq": 1.0, "t": time.monotonic()}), HB._DONE.set())).start()
    t0 = time.monotonic()
    assert HB.wait_result(5.0) is True and time.monotonic() - t0 < 1.0
    HB.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------
# instruments: ON line, POST-RETURN, FEATURE-EFFECT handback-return against 1000 ms
# ---------------------------------------------------------------------------------------------------------------------------
def test_g_on_line_post_return_and_the_feature_effect(mapthread, monkeypatch, caplog):
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_chunk_fit as cf

    cf.DECODE_COLD["free"][:] = [20.0, 50]  # the room-free decode base: 20 cold lookups per round
    w = _lent_world()
    s = _sched(_giveback_fit(w))
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        hooks.handback_gate(s, TK._batch("DECODE"))
        for c in (22, 21, 20, 20, 19, 21, 20, 20, 22, 20):  # the first ten decode rounds after the return
            cf.note_round_cold(c, decode=True)
    assert "FORMHP-ROOM-HANDBACK GATE ON" in caplog.text
    post = [r.getMessage() for r in caplog.records if "POST-RETURN cold_total first" in r.getMessage() and "ratio=" in r.getMessage()]
    assert post and "first 10 decode round" in post[0] and "ratio=" in post[0] and "base=20" in post[0]
    f = fe._FEATURES.get("handback-return")
    assert f is not None and f.samples.get("decode_wait_ms") and f.samples.get("post_cold_ratio")
    assert ke.HANDBACK_RETURN_TARGET_MS == 1000.0


def test_h_the_scheduler_calls_the_gate_right_before_the_pre_run_point_in_both_loops():
    src = SCHED_PY.read_text()
    for loop in ("event_loop_overlap", "event_loop_normal"):
        i = src.index(f"    def {loop}(self")
        j = src.index("\n    def ", i + 10)
        body = src[i:j]
        a = body.index("self.get_next_batch_to_run(")
        g = body.index("_formhp_hooks.handback_gate(self, batch)")
        b = body.index("_formhp_hooks.handback_pre_run(self, batch)")
        c = body.index("self.run_batch(batch)")
        assert a < g < b < c, loop


def test_i_a_dead_gate_never_stops_the_batch(monkeypatch):
    w = _lent_world()
    s = _sched()

    def boom(*a, **k):
        raise RuntimeError("gate broke")

    monkeypatch.setattr(w.ex, "handback_gate", boom, raising=False)
    _open_handback(w)
    n = hooks.gate_fails()
    assert hooks.handback_gate(s, TK._batch("DECODE")) is None and hooks.gate_fails() == n + 1
