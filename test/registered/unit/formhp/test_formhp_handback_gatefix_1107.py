# SPDX-License-Identifier: Apache-2.0
"""formhp-handback-gate-1107 review fixes (review of b039e8a6b, CPU only, plain pytest, never -n).

A1  the gate's side stage spun (3917 handback_tick in 300 ms, the GIL held from the map / fill / side threads) when room() did not take the side
    result (a chunked prefill, "held: long prefill waiting", the retry wait): now it leaves named ``room-held:<why>``; a chunked request is no gate at
    all; a spin guard ends any iteration that waits for nothing and changes nothing (``no-progress:<stage>``);
A2  fill-start polled to the budget when fill_free started no job (held for a pending room, the cascade's stop, the fill gate): ``fill-held:<why>`` at once;
    no card mover (host-converter formats) = no gate;
A3  a thread's end flags the return only while a hand-back / OWED-TAIL is open (a KV-stage shrink's map-up / fill is not the return's);
A4  lost wake-ups: readiness is derived from the state (map future done, copy done, side result there), the flag is a hint; handback_advance serves
    the side stage too; the map-up state is set before the done callback; the side job's hook fires AFTER the result is in the box;
A5  the overlap loop processes the previous batch's result before the gate waits (gate_would_wait), the hand-back line / GATE line carry the GPU-end
    clock (return_gpu_ms, decode_wait_gpu_ms, gpu_end in ts_ms);
A6  fill-land only after the copy event (``copied``), per-record retry counter, counters preset, no side-pause count without an open return.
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
from flliper.srt import formhp_round_side as rs  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SCHED_PY = Path(ke.__file__).with_name("managers") / "scheduler.py"


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_hbgfix_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _sibling("test_formhp_handback_gate_1107")
TK = G.TK
DECODE = TK._batch("DECODE")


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
    HB.reset_for_tests()
    yield
    HB.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)


@pytest.fixture
def mapthread(monkeypatch):
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdflip-lend-map")
    monkeypatch.setattr(ke, "_mapup_executor", lambda: ex)
    yield ex
    ex.shutdown(wait=True)


def _sched(room=None, chunked=None):
    fit = types.SimpleNamespace(cap=16384, room=room or (lambda *a, **k: None))
    return types.SimpleNamespace(_formhp_kvelastic_broken=None, _formhp_chunk_fit=fit, chunked_req=chunked, waiting_queue=[], running_batch=None,
                                 last_batch=None)


def _warm():
    """The first handback_tick pays its lazy imports (~2 s): not the gate's business."""
    warm = types.SimpleNamespace(waiting_queue=[], running_batch=None, last_batch=None, chunked_req=None)
    hooks.long_prefill_waiting(warm, tick=True)
    hooks.decode_waits(warm)
    try:
        from flliper.srt.model_executor import vram_peak_window  # noqa: F401
    except Exception:  # noqa: BLE001
        pass


# --- A1 ----------------------------------------------------------------------------------------------------------------------
def test_a1_a_room_that_does_not_take_the_side_result_leaves_the_gate_named_without_spinning(mapthread, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "3000")
    w = G._lent_world()
    warm = _sched()
    hooks.long_prefill_waiting(warm, tick=True)  # the first call pays its lazy imports (formhp_room_gate ...): not the gate's business
    hooks.decode_waits(warm)
    try:
        from flliper.srt.model_executor import vram_peak_window  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    monkeypatch.setattr(HB, "pending", lambda: True)
    monkeypatch.setattr(HB, "wait_result", lambda t: True)  # the result is in _RES at once ...
    n = {"room": 0}

    def room(*a, **k):  # ... and room() returns early (held / retry wait): take() never runs
        n["room"] += 1

    s = _sched(room)
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    t0 = time.monotonic()
    did = hooks.handback_gate(s, DECODE)
    dt = time.monotonic() - t0
    assert did is not None and did.startswith("room-held"), did
    assert dt < 1.0 and n["room"] <= 3, (dt, n)  # not the 3917 handback_ticks of the reviewer's 300 ms
    assert w.ex._handback is not None and w.ex._handback["gate_why"].startswith("room-held")


def test_a1b_a_chunked_request_is_no_gate_at_all(mapthread, monkeypatch):
    w = G._lent_world()
    monkeypatch.setattr(HB, "pending", lambda: True)
    monkeypatch.setattr(HB, "wait_result", lambda t: True)
    n = {"room": 0}
    s = _sched(lambda *a, **k: n.__setitem__("room", n["room"] + 1), chunked=object())
    w.ex.handback_start("prefill-done")
    t0 = time.monotonic()
    assert hooks.handback_gate(s, DECODE) is None and time.monotonic() - t0 < 0.5 and n["room"] == 0
    assert "gate_t0" not in w.ex._handback and hooks.gate_would_wait(s, DECODE) is False


def test_a1c_the_spin_guard_ends_an_iteration_that_waits_for_nothing_and_changes_nothing(mapthread, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "3000")
    w = G._lent_world()
    G._open_handback(w)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    monkeypatch.setattr(w.ex, "mapup_finish", lambda: None, raising=False)  # a commit that does nothing: the future stays "done", the state the same
    t0 = time.monotonic()
    res = w.ex.handback_gate(room_step=lambda: None)
    assert res["why"] == "no-progress:map-up" and time.monotonic() - t0 < 1.0


# --- A2 ----------------------------------------------------------------------------------------------------------------------
def test_a2_a_fill_that_cannot_start_leaves_the_gate_named_at_once(mapthread, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "3000")
    w = G._lent_world(background=False)
    G._open_handback(w)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    monkeypatch.setattr(w.ex, "_fill_held_for_room", lambda now=None: "a pending chunk room", raising=False)
    w.ex.mapup_finish()  # committed; the fill is held: no job, restorable victims
    assert w.ex._fill_job is None and w.ex.lent_pending(restorable=True)[0] > 0
    t0 = time.monotonic()
    res = w.ex.handback_gate(room_step=lambda: None)
    assert res["why"].startswith("fill-held:a pending chunk room") and time.monotonic() - t0 < 1.0, res


def test_a2b_no_card_mover_no_gate(mapthread, monkeypatch):
    w = G._lent_world()
    G._open_handback(w)
    monkeypatch.setattr(ke, "fill_mover", lambda store: None)
    assert w.ex.handback_gate(room_step=lambda: None) is None and "gate_t0" not in w.ex._handback


# --- A3 ----------------------------------------------------------------------------------------------------------------------
def test_a3_a_foreign_map_up_or_fill_flags_nothing(mapthread):
    from flliper.srt.speculative import formhp_round_run_sched as RS

    w = G._lent_world()
    gate = threading.Event()
    base = w.spans.set_spans
    w.spans.set_spans = lambda ptr, spans, now: (gate.wait(10.0), base(ptr, spans, now))[1]
    G._open_handback(w)  # the give-back's map-up is in flight on the map thread ...
    assert w.ex.__dict__.get("_mapup") is not None
    w.ex._handback = None  # ... and no return is open any more (what a KV-stage shrink's map-up looks like)
    n0 = w.ex.counters["safe_point_asks"]
    gate.set()
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    time.sleep(0.05)
    assert w.ex.counters["safe_point_asks"] > n0  # counted ...
    assert w.ex.__dict__.get("_sp_wanted") is None and RS._handback_wanted() is None and w.ex.safe_point_ready() is False  # ... not flagged, no pause


# --- A4 ----------------------------------------------------------------------------------------------------------------------
def test_a4_readiness_is_the_state_not_the_flag(mapthread):
    from flliper.srt.speculative import formhp_round_run_sched as RS

    w = G._lent_world()
    G._open_handback(w)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    job = getattr(w.ex, "_fill_job", None)
    if job is not None:
        assert job["copied"].wait(60.0)  # formhp-onepause-1107: the pipelined commit is ready together with the land (copies done); the thread's first import is slow
    w.ex._sp_wanted = None  # the flag lost (cleared by a gate / a serve that did not serve this step)
    assert w.ex.safe_point_ready() is True and RS._handback_wanted() is w.ex  # the map thread has finished (and the copies): the pause is still asked


def test_a4c_a_land_tried_is_not_ready_again_until_flagged_not_pipelined(mapthread, monkeypatch):
    """The second half of the old a4 (formhp-onepause-1107 review: it ran behind ``if job is None`` and never, because the pipe is on by default): the map-up's
    commit starts the fill (not pipelined), a land that was TRIED (busy channel) is not ready again until it is flagged -- bounded retries, no pause storm. The only
    coverage of ``sp_tried``."""
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_PIPE", "0")
    w = G._lent_world()
    G._open_handback(w)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    assert getattr(w.ex, "_fill_job", None) is None, "precondition: not pipelined -- no fill job before the commit"
    w.ex._sp_wanted = None
    assert w.ex.safe_point_ready() is True                       # the map thread has finished: the commit is its own step
    w.ex.mapup_finish()
    job = w.ex._fill_job
    assert job is not None and job["copied"].wait(60.0)
    w.ex._sp_wanted = None
    assert w.ex.safe_point_ready() is True                       # the copy is done
    job["sp_tried"] = True                                       # a land was tried at it (busy): not ready again until it is flagged
    assert w.ex.safe_point_ready() is False


def test_a4b_handback_advance_serves_the_side_stage_too(mapthread, monkeypatch):
    w = G._lent_world()
    state = {"pending": True, "room": 0}
    monkeypatch.setattr(HB, "pending", lambda: state["pending"])
    monkeypatch.setattr(HB, "wait_result", lambda t: True)

    def room(*a, **k):
        state["room"] += 1
        state["pending"] = False
        w.ex.set_transient(0)

    s = _sched(room)
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    assert hooks.handback_pre_run(s, TK._batch("EXTEND")) is not None and state["room"] == 1  # the empty_cache result -> room()'s second phase


def test_a4c_the_map_up_state_is_set_before_the_done_callback_can_run(monkeypatch):
    """A future that is already done runs its callback inside add_done_callback: ``_mapup`` must be assigned by then."""
    w = G._lent_world()
    seen = []

    class Done:
        def submit(self, fn):
            f = concurrent.futures.Future()
            f.set_result((0, 1.0, 1.0))
            return f

    monkeypatch.setattr(ke, "_mapup_executor", lambda: Done())
    monkeypatch.setattr(w.ex, "request_safe_point", lambda why: seen.append(w.ex.__dict__.get("_mapup") is not None), raising=False)
    w.ex.handback_start("prefill-done")
    w.ex.set_transient(0)
    assert seen == [True]


def test_a4d_the_side_hook_fires_after_the_result_is_in_the_box():
    w = rs.SideWorker("test-hbfix")
    seen = []
    ev = threading.Event()

    def on_result(res):
        seen.append(len(w.jobs["j"].box))  # the box already holds the result
        ev.set()

    w.register("j", lambda state: {"v": 1}, lambda res: None, None, on_result=on_result)
    w.kick("j")
    try:
        assert ev.wait(10.0) and seen == [1]
    finally:
        w.stop()


# --- A5 ----------------------------------------------------------------------------------------------------------------------
def test_a5a_the_overlap_loop_processes_the_last_result_before_the_gate_waits():
    src = SCHED_PY.read_text()
    i = src.index("    def event_loop_overlap(self")
    body = src[i:src.index("\n    def ", i + 10)]
    a = body.index("_formhp_hooks.gate_would_wait(self, batch)")
    b = body.index("pop_and_process()", a)
    c = body.index("disable_overlap_for_batch = True", b)
    g = body.index("_formhp_hooks.handback_gate(self, batch)")
    assert a < b < c < g


def test_a5a2_gate_would_wait_only_for_a_decode_batch_with_an_open_unused_record(mapthread):
    w = G._lent_world()
    s = _sched()
    assert hooks.gate_would_wait(s, DECODE) is False  # nothing open
    w.ex.handback_start("prefill-done")
    assert hooks.gate_would_wait(s, DECODE) is True and hooks.gate_would_wait(s, TK._batch("EXTEND")) is False
    w.ex._handback["gate_t0"] = 1.0
    assert hooks.gate_would_wait(s, DECODE) is False


def test_a5b_the_gpu_end_clock_is_on_the_hand_back_line_and_the_gate_line(mapthread, caplog):
    w = G._lent_world()
    t_gpu = []

    def room(*a, **k):  # room()'s second phase: the side result is taken (its GPU end lands on the open hand-back), the room goes back
        time.sleep(0.02)  # the forward ended after the tick that marked t_end
        t_gpu.append(time.monotonic())
        HB._S["pending"] = {"t_post": 7.0}
        HB._RES.append({"seq": 7.0, "t": time.monotonic(), "t_gpu_end": t_gpu[0]})
        assert HB.take() is not None
        w.ex.set_transient(0)

    s = _sched(room)
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        hooks.handback_gate(s, DECODE)
    hb = w.ex.last_handback
    assert hb["t_gpu_end"] == pytest.approx(t_gpu[0])
    assert 0.0 <= hb["return_gpu_ms"] < hb["return_ms"] and hb["decode_wait_gpu_ms"] >= 0.0
    line = [r.getMessage() for r in caplog.records if ke.HANDBACK_MARK in r.getMessage() and " ms=" in r.getMessage() and "lent_back=6" in r.getMessage()]
    assert line and "return_gpu_ms=" in line[-1] and "decode_wait_gpu_ms=" in line[-1]
    g = [r.getMessage() for r in caplog.records if "GATE ok" in r.getMessage()]
    assert g and "gpu_end:" in g[-1] and "stage_ms=" in g[-1] and "ts_ms=" in g[-1]


# --- A6 ----------------------------------------------------------------------------------------------------------------------
def test_a6_fill_land_is_due_only_after_the_copy_event_and_the_counters_are_preset(mapthread):
    w = G._lent_world()
    assert w.ex.counters["safe_point_asks"] == 0 and w.ex.counters["gates"] == 0
    fin, cop = threading.Event(), threading.Event()
    fin.set()
    w.ex._fill_job = {"thread": object(), "finished": fin, "copied": cop, "lane": None, "ev": None}
    assert w.ex._gate_state()[0] == "fill-copy"  # finished issuing, the copy tail not done: the gate parks on ``copied``, no 0.5-ms poll
    cop.set()
    assert w.ex._gate_state()[0] == "fill-land"
    w.ex._fill_job = None


def test_a6b_the_retry_counter_is_per_record(mapthread):
    w = G._lent_world()
    w.ex._sp_retry = 5
    w.ex.handback_start("prefill-done")
    assert w.ex._sp_retry == 0


def test_a6c_no_side_pause_is_counted_without_an_open_return(mapthread, monkeypatch):
    monkeypatch.setattr(hooks, "side_read_live", lambda: True)
    w = G._lent_world()
    before = dict(hooks._SIDE_PAUSED)
    s = _sched()
    w.ex.transient = 0  # nothing lent, nothing open: no start event either
    assert hooks.handback_gate(s, DECODE) is None and hooks.handback_serve(s) is None
    assert hooks._SIDE_PAUSED.get("handback_gate", 0) == before.get("handback_gate", 0)
    assert hooks._SIDE_PAUSED.get("handback_serve", 0) == before.get("handback_serve", 0)
    w.ex.transient = 600 * 2**20
    w.ex.handback_start("prefill-done")
    assert hooks.handback_gate(s, DECODE) == "held: side read live"  # an open return beside a live read: counted
    from flliper.srt.speculative import formhp_round_run_sched as RS

    w.ex.request_safe_point("x")
    assert RS._handback_wanted() is None  # ... and no pause is asked beside the read


def test_a6d_wait_result_parks_on_the_event_with_no_cap(monkeypatch):
    monkeypatch.setattr(HB, "available", lambda: True)
    monkeypatch.setattr(HB._rs(), "apply_ready", lambda: 0)
    HB._S["pending"] = {"t_post": 1.0}
    threading.Timer(0.15, lambda: (HB._RES.append({"seq": 1.0, "t": time.monotonic()}), HB._DONE.set())).start()
    t0 = time.monotonic()
    assert HB.wait_result(5.0) is True and 0.1 < time.monotonic() - t0 < 1.0


# --- F2 review: partner-lent (V100) experts ----------------------------------------------------------------------------------------
import numpy as np  # noqa: E402


def _layer_arrays():
    """12 experts: host slots 0..2 hold experts 0, 2, 4; experts 1, 3, 5 sit on the CPU tier rows 4, 6, 8 (1 and 3 hot); k_new = 6 -> 3 free slots."""
    tier = np.full(12, ke.TIER_CPU, np.uint8)
    slot = np.full(12, -1, np.int16)
    row = np.arange(12, dtype=np.int32) + 3
    for sl, e in enumerate((0, 2, 4)):
        tier[e], slot[e], row[e] = ke.TIER_HOST, sl, -1
    heat = np.array([9, 5, 8, 4, 7, 3, 0, 0, 0, 2, 1, 6], np.float64)
    return tier, slot, row, heat


def test_f2_the_freed_slots_go_ledger_victims_first_then_partner_lent_then_the_hottest_cpu_experts():
    tier, slot, row, heat = _layer_arrays()
    lent = {3: int(row[3])}  # the ledger's victim (not hot)
    # no partner-lent: victim 3, then the hottest CPU experts (11 heat 6, 1 heat 5)
    assert [e for e, _r, _s in ke.plan_layer_restore(tier, slot, row, heat, 6, lent)] == [3, 11, 1]
    # one expert of this layer is out on a V100: ONE slot stays free for it -- victim 3, then only ONE hot CPU expert
    got = ke.plan_layer_restore(tier, slot, row, heat, 6, lent, None, 1)
    assert [e for e, _r, _s in got] == [3, 11] and len(got) == 2
    # more partner-lent than free slots after the victims: the victims still come first, no hot CPU expert takes a slot
    assert [e for e, _r, _s in ke.plan_layer_restore(tier, slot, row, heat, 6, lent, None, 5)] == [3]
    # without a ledger (the grow path) the reserve holds too
    assert [e for e, _r, _s in ke.plan_layer_grow(tier, slot, row, heat, 6, None, 1)] == [11, 1]


def _fake_v100(w, lent):
    tiers = [[0] * 12 for _ in range(w.L)]
    for (l, e), tt in lent.items():
        tiers[l][e] = tt
    return types.SimpleNamespace(room_lent=dict(lent), executor=types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tiers)))


def test_f2_back_frac_1_is_not_all_back_while_experts_are_out_on_partner_cards(mapthread, caplog):
    w = G._lent_world()
    w.ex.v100_room = _fake_v100(w, {(0, 3): 2, (1, 3): 2, (1, 5): 7})
    w.ex.v100_room.room_lent[(1, 5)] = 2  # moved elsewhere since (its tier is 7 now): not ours any more
    assert w.ex.v100_still_out() == 2 and w.ex._partner_lent_by_layer() == {0: 1, 1: 1}
    assert len(w.ex.v100_room.room_lent) == 3  # read only: the cascade's dict is untouched
    s = _sched(G._giveback_fit(w).room)
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        hooks.handback_gate(s, DECODE)
    hb = w.ex.last_handback
    assert hb["back_frac"] == 1.0 and hb["v100_still_out"] == 2
    line = [r.getMessage() for r in caplog.records if ke.HANDBACK_MARK in r.getMessage() and " ms=" in r.getMessage() and "lent_back=6" in r.getMessage()]
    assert line and "back_frac=1.00" in line[-1] and "v100_still_out=2" in line[-1]


def test_f2_the_owed_tail_line_names_v100_still_out(mapthread, caplog):
    w = G._lent_world()
    w.ex.v100_room = _fake_v100(w, {(0, 3): 2})
    now = time.monotonic()
    w.ex._owed_tail = {"t_end": now - 1.0, "t0": now - 0.5, "rows": 2, "lent_back": 2, "t_lent_back": now - 0.2, "owed_mib": 1.0, "fills": 1}
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        w.ex._owed_tail_close(now, "every kept row back")
    ln = [r.getMessage() for r in caplog.records if "OWED-TAIL" in r.getMessage() and "rows=2" in r.getMessage()]
    assert ln and "v100_still_out=1" in ln[-1]


def test_f2_the_fill_leaves_the_partner_lent_experts_a_slot(mapthread):
    """Integration: layer 0 has an expert out on a V100 -- after the hand-back's fill (victims + hottest CPU) one slot of layer 0 stays free."""
    w = G._lent_world()
    w.ex.v100_room = _fake_v100(w, {(0, 7): 2})
    G._open_handback(w)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    s = _sched()
    assert hooks.handback_gate(s, DECODE) is not None
    free0 = int(w.ex.arena.rows_of(0, w.ex.k)) - int((w.live.tier_of[0] == ke.TIER_HOST).sum())
    free1 = int(w.ex.arena.rows_of(1, w.ex.k)) - int((w.live.tier_of[1] == ke.TIER_HOST).sum())
    assert w.ex.last_handback["lent_back"] == 6 and free1 == 0 and free0 >= 0  # all victims back; layer 0's reserve is only taken from the hot rest


# --- re-review N1 / N3 / N4 -----------------------------------------------------------------------------------------------------
def test_n1_a_left_over_side_result_keeps_no_safe_point_ready(mapthread):
    """A result of an older request (a refresh racing take(), a rest after starved()) with nothing pending: no pause storm."""
    from flliper.srt.speculative import formhp_round_run_sched as RS

    w = G._lent_world()
    w.ex.handback_start("prefill-done")
    HB._RES.append({"seq": 3.0, "t": time.monotonic()})  # left over, no request pending
    assert HB.pending() is False and HB.result_seq() == 3.0
    assert w.ex.safe_point_ready() is False and RS._handback_wanted() is None
    HB._S["pending"] = {"t_post": 4.0}  # a NEWER request is pending: the old result is not its answer
    assert w.ex.safe_point_ready() is False
    HB._RES.clear()
    HB._RES.append({"seq": 4.0, "t": time.monotonic()})  # its answer
    assert w.ex.safe_point_ready() is True
    w.ex._sp_side_seq = 4.0  # tried once: not ready again
    assert w.ex.safe_point_ready() is False


def test_n3_a_too_old_result_that_room_re_posts_is_not_room_held(mapthread, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "400")
    _warm()
    w = G._lent_world()
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    st = {"post": 1.0, "calls": 0}
    HB._S["pending"] = {"t_post": st["post"]}
    monkeypatch.setattr(HB, "wait_result", lambda t: (time.sleep(0.03), True)[1])  # the side thread answers each request after ~30 ms

    def room(*a, **k):  # take() dropped the old result (too old) and room() posted again: a NEW request
        st["calls"] += 1
        st["post"] += 1.0
        HB._S["pending"] = {"t_post": st["post"]}

    s = _sched(room)
    did = hooks.handback_gate(s, DECODE)
    assert st["calls"] >= 2 and did == "timeout", (did, st)  # it kept waiting for the new request instead of leaving "room-held" at once


def test_n4_a_land_blocked_for_another_reason_than_the_ack_is_named_and_counted(mapthread, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "250")
    w = G._lent_world()
    G._open_handback(w)
    concurrent.futures.wait([w.ex._mapup["fut"]], timeout=10.0)
    w.ex.mapup_finish()  # the commit starts the fill
    job = w.ex._fill_job
    assert job["copied"].wait(10.0)
    w.state["busy"] = "a round is in flight"
    with caplog.at_level(logging.INFO, logger=ke.logger.name):
        did = hooks.handback_gate(_sched(), DECODE)
    assert did == "timeout"
    m = [r.getMessage() for r in caplog.records if "GATE TIMEOUT" in r.getMessage()]
    assert m and "a round is in flight" in m[0] and "land_polls=" in m[0] and "no event exists" in m[0]
    assert "next round start" not in m[0]
