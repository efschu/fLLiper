# SPDX-License-Identifier: Apache-2.0
"""formhp-handback-nowait-1107 + formhp-verein-1111 B2 (CPU only, plain pytest, never -n): the decode batch after a prefill waits THROUGH the room's
return -- and through the Befüllung the close raises -- and only then launches. The measured price stays as an INSTRUMENT (rem bounds one wait on the
map-up; every number rides the line); NO price verdict frees the decode early.

Kept the measurement honest;
 (measure the truly-free bytes, fill exactly that many whole places, then start the decode -- a few
hundred ms once.) Evidence int12b: ~340 ms Decode-Warten je Rückgabe (FORMHP-DSTALL cause=room-handback) -- the whole prefill-end -> full-speed-decode stretch is
what "Rückgabe kürzer" cuts, with the Befüllung folded INTO the wait instead of cold rounds after it.

Pinned:
  (a) ANY gate -- measured or unmeasured -- waits through the return; the close's surplus is delivered and driven (ceiling map-up, copy, land) before the batch
      launches; the record names gate_backfill_ms / gate_backfill; decode_wait_ms is the whole wait; the brake (handback_gate_ms) bounds it;
  (b) the price is still COMPUTED every round and named on the line (rem/thr/e/w) -- but even an expensive rest never frees the batch early;
  (c) the formula: h from the pipeline (pipelined map-up 1, serial 2, land 1, fill start 2), e from the pending share, the overdue rest,
      the land stage = land + the ack wait so far -- as a measurement only;
  (d) the start steps (the side result, room()'s second phase) always run in the gate and are booked as start_ms, not as decode_wait_ms;
  (e) the price learns from every whole return (per lent row, the land apart), not from interrupted / tiny ones;
  (f) the rem bound caps ONE wait on the map-up; when it runs out the gate asks again and keeps waiting (no release);
  (g) the instruments: the GATE line carries price[...], FE keys decode_wait_ms_sum / start_ms; a timeout is named;
  (h) the free round of the price: FREE_CARD folds only HOSTIDLE windows with the room not lent and no return open.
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

from flliper.srt import formhp_anlauf as AN  # noqa: E402
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_handback_side as HB  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_hbnw_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GT = _sibling("test_formhp_handback_gate_1107")  # _lent_world, _open_handback, _sched, _giveback_fit
TK = GT.TK  # _gated, _batch


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    for k in ("FLLIPER_FORMHP_HANDBACK_GATE", "FLLIPER_FORMHP_HANDBACK_GATE_MS", "FLLIPER_FORMHP_HANDBACK_EAGER", "FLLIPER_FORMHP_HANDBACK_PIPE"):
        monkeypatch.delenv(k, raising=False)
    ke._WAIT_MAPUP_SAID.clear()
    ke.gate_price_reset()
    AN.reset_for_tests()
    HB.reset_for_tests()
    saved = {k: list(v) for k, v in cf.DECODE_COLD.items()}
    yield
    for k, v in saved.items():
        cf.DECODE_COLD[k][:] = v
    ke.gate_price_reset()
    AN.reset_for_tests()
    HB.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)


@pytest.fixture
def mapthread(monkeypatch):
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdflip-lend-map")
    monkeypatch.setattr(ke, "_mapup_executor", lambda: ex)
    yield ex
    ex.shutdown(wait=True)


def _price(monkeypatch, *, ms_per_row, land_ms=20.0, extra=1.0, c_us=100.0, w=40.0, bs=6):
    """A measured world: the per-row rate and the land of earlier returns, the first released round's extra cold lookups PER restorable pending expert
    (``extra``), the CPU cost per lookup, the free round. e = extra x restorable pending x c_us."""
    ke.GATE_PRICE.update({"ms_per_row": ms_per_row, "rows_n": 5, "land_ms": land_ms, "land_n": 5})
    monkeypatch.setattr(ke, "_gate_cold_inputs", lambda b: (extra, c_us, "test cpu cost"))
    AN.CUR_BS["bs"] = bs
    AN.FREE_CARD[bs] = [w, 3]


def _hb(rows, age_ms=100.0):
    now = time.monotonic()
    return {"t0": now - age_ms / 1e3, "t_end": now - age_ms / 1e3, "lent_rows": rows}


def _ex_for_price(monkeypatch, pend=None, rows=None):
    ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
    ex.__dict__["lent"] = {}
    if pend is not None:
        monkeypatch.setattr(ex, "lent_pending", lambda restorable=False: (pend, 0), raising=False)
    return ex


# ---------------------------------------------------------------------------------------------------------------------------
# (c) the formula
# ---------------------------------------------------------------------------------------------------------------------------
def test_c1_rest_below_the_threshold_waits_above_it_releases_and_h_follows_the_pipeline(monkeypatch):
    # e = 1000 lookups x 100 us = 100 ms, w = 40 -> thr = h * 100 * 140 / 80 = 175 h
    _price(monkeypatch, ms_per_row=1.0)
    ex = _ex_for_price(monkeypatch, pend=1000)
    # serial map-up (h=2, thr 350): rest = 1.0 * 1000 - 100 = ~900 -> release
    pr = ex.gate_price(_hb(1000), "map-up")
    # (1000 rows at 1 ms less the 100 ms the hand-back runs already and what this box needs to get here: a loaded one took 207 instead of 104 ms)
    assert pr["verdict"] == "release" and pr["h"] == 2 and abs(pr["thr_ms"] - 350.0) < 1e-6 and pr["thr_ms"] < pr["rem_ms"] < 900
    assert pr["e_ms"] == pytest.approx(100.0) and pr["w_ms"] == 40.0
    # the same return at 0.4 ms/row: rest ~300 ms -> below thr 350 -> wait; pipelined (h=1, thr 175) -> release
    ke.GATE_PRICE["ms_per_row"] = 0.4
    assert ex.gate_price(_hb(1000), "map-up")["verdict"] == "wait"
    ex.__dict__["_mapup"] = {"pipe": object(), "fut": concurrent.futures.Future()}
    pr = ex.gate_price(_hb(1000), "map-up")
    assert pr["h"] == 1 and pr["verdict"] == "release" and abs(pr["thr_ms"] - 175.0) < 1e-6
    assert "rem_ms=" in pr["text"] and "thr_ms=" in pr["text"] and "e_ms=" in pr["text"] and "w_ms=" in pr["text"] and "h=1" in pr["text"]


def test_c2_the_pending_share_scales_e_and_no_extra_cold_never_waits(monkeypatch):
    _price(monkeypatch, ms_per_row=0.4)
    ex = _ex_for_price(monkeypatch, pend=500)  # half of the lent rows still out
    pr = ex.gate_price(_hb(1000), "fill-copy")
    assert pr["e_ms"] == pytest.approx(50.0)
    # e = 0 (the cold classes show no difference): the wait gains nothing
    _price(monkeypatch, ms_per_row=1.0, extra=0.0)
    pr = ex.gate_price(_hb(1000), "map-up")
    assert pr["verdict"] == "release" and "no extra cold" in pr["why"]


def test_c3_anything_unmeasured_releases_and_says_what(monkeypatch):
    ex = _ex_for_price(monkeypatch, pend=10)
    pr = ex.gate_price(_hb(10), "map-up")
    assert pr["verdict"] == "release" and pr["why"].startswith("unpriced") and "no return measured" in pr["why"]
    ke.GATE_PRICE.update({"ms_per_row": 1.0, "land_ms": 20.0})
    monkeypatch.setattr(ke, "_gate_cold_inputs", lambda b: (None, None, "cold classes unmeasured (lent rounds 0, free rounds 0, need 4 each)"))
    pr = ex.gate_price(_hb(10, age_ms=1.0), "map-up")
    assert pr["verdict"] == "release" and "cold classes unmeasured" in pr["why"]
    monkeypatch.setattr(ke, "_gate_cold_inputs", lambda b: (500.0, None, "cpu per-expert cost unmeasured (no tier-cost fit yet)"))
    pr = ex.gate_price(_hb(10, age_ms=1.0), "map-up")
    assert pr["verdict"] == "release" and "cpu per-expert cost unmeasured" in pr["why"]


def test_c4_overdue_returns_and_the_land_stage(monkeypatch):
    _price(monkeypatch, ms_per_row=0.1, land_ms=30.0)
    ex = _ex_for_price(monkeypatch, pend=1000)
    # predicted total 100 ms, 400 ms gone: overdue -> the rest is NOT measured (review C2) -> a named release, never a guessed wait
    pr = ex.gate_price(_hb(1000, age_ms=400.0), "fill-copy")
    assert pr["verdict"] == "release" and pr["rem_ms"] is None and "overdue" in pr["why"] and "not measured" in pr["why"]
    # the land stage: the measured land (30 ms) plus the ack wait so far; 30 ms is far below thr -> wait
    pr = ex.gate_price(_hb(1000, age_ms=400.0), "fill-land")
    assert pr["verdict"] == "wait" and pr["rem_ms"] == pytest.approx(30.0)
    # ... but a peer that has not acked for 300 ms is a rest of ~330 ms -> release (the decode's first round start acks the record)
    pr = ex.gate_price(_hb(1000, age_ms=400.0), "fill-land", ack_wait_ms=300.0)
    assert pr["verdict"] == "release" and pr["rem_ms"] == pytest.approx(330.0)


def test_c5_cold_inputs_come_from_the_first_released_round_and_need_a_cpu_cost(monkeypatch):
    cf.RETURN_FIRST.update({"per_row": None, "n": 0})
    cf.DECODE_COLD["free"][:] = [700.0, 40]
    extra, c_us, src = ke._gate_cold_inputs(6)
    assert extra is None and "return cold unmeasured" in src
    cf.RETURN_FIRST.update({"per_row": 0.8, "n": 2})
    assert ke._gate_cold_inputs(6)[0] is None  # fewer releases than GATE_PRICE_MIN_COLD_ROUNDS
    cf.RETURN_FIRST.update({"per_row": 0.8, "n": 5})
    extra, c_us, src = ke._gate_cold_inputs(6)
    assert extra == pytest.approx(0.8) and c_us is None and "cpu per-expert cost unmeasured" in src  # no recorder armed in the test
    # a bs-3 round has half the cold lookups of the reference width 6: the extra is scaled back to the width asked for
    assert ke._gate_cold_inputs(3)[0] == pytest.approx(0.4)
    from flliper.srt import formhp_tier_cost as tc

    rec = types.SimpleNamespace(marginals=lambda: {"cpu": (55.0, None, "young", None)})
    monkeypatch.setattr(tc, "active", lambda: rec)
    extra, c_us, src = ke._gate_cold_inputs(6)
    assert c_us == 55.0 and "55 us/lookup" in src and "young" in src
    cf.RETURN_FIRST.update({"per_row": None, "n": 0})


# ---------------------------------------------------------------------------------------------------------------------------
# (a) formhp-verein-1111 B2: the gate waits THROUGH the return (no price frees the decode); the close's Befüllung runs before the batch launches
# ---------------------------------------------------------------------------------------------------------------------------
def test_a_an_unmeasured_gate_waits_through_the_return_and_launches_the_batch_warm(mapthread, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "4000")   # headroom: the pinned wait is the RETURN, not the brake
    monkeypatch.setattr(ke, "GATE_PRICE_MIN_ROWS", 1)  # the test world lends 6 rows
    caplog.set_level(logging.INFO, logger=ke.logger.name)
    w = GT._lent_world()
    gate, inside = TK._gated(w, 2)  # the fill thread blocks inside its 2nd conversion launch: the copy is running
    s = GT._sched()
    GT._open_handback(w)
    out = {}
    t0 = time.monotonic()

    def run():
        out["did"] = hooks.handback_gate(s, TK._batch("DECODE"))
        out["t"] = time.monotonic()

    th = threading.Thread(target=run)
    th.start()
    assert inside.wait(10.0)
    time.sleep(0.10)
    # formhp-verein-1111 B2: NO price frees the decode early -- even an unmeasured world waits through the return (the old released:unpriced is gone)
    assert th.is_alive() and "did" not in out, "the decode batch must not launch while the return runs"
    assert w.ex._handback is not None and GT._host_count(w) == [3, 3], "the victims are still on the CPU tier while the copy runs"
    gate.set()  # the copy ends: the gate drives the land + the close's Befüllung, THEN returns -- warm launch, no background remainder
    th.join(10.0)
    assert not th.is_alive() and w.ex._handback is None
    hb = w.ex.last_handback
    assert hb["lent_back"] == hb["lent_rows"] == 6 and GT._host_count(w) == [6, 6]  # back BEFORE the gate returned
    # formhp-qmvram-refill-1111 (review B2 iv): EXACT exits, not a set -- the gate closed the record and the close tail reached quiet; neither named bound fired
    assert hb["gate_why"] == "closed" and hb["gate_released"] is False
    assert hb["gate_backfill_ms"] >= 0.0 and hb["gate_backfill"] == "quiet"
    assert w.ex.counters["gate_exit_brake"] == 0 and w.ex.counters["gate_exit_spin"] == 0
    assert hb["decode_wait_ms"] >= 90.0 and out["t"] - t0 >= 0.09
    assert hooks.handback_gate(s, TK._batch("DECODE")) is None  # closed: nothing left to serve
    txt = [r.getMessage() for r in caplog.records if "GATE ok why=" in r.getMessage()]
    assert txt and "price[" in txt[-1] and "decode_wait_ms=" in txt[-1] and "start_ms=" in txt[-1], caplog.text
    # (e) the return it measured trains the price (it is still MEASURED, only its verdict changed role): the next gate has a per-row rate
    assert ke.GATE_PRICE["ms_per_row"] is not None and ke.GATE_PRICE["ms_per_row"] > 0.0 and ke.GATE_PRICE["land_ms"] is not None


# ---------------------------------------------------------------------------------------------------------------------------
# (b) a measured price decides
# ---------------------------------------------------------------------------------------------------------------------------
def test_b1_a_cheap_rest_waits_until_every_victim_is_back(mapthread, monkeypatch):
    _price(monkeypatch, ms_per_row=50.0, extra=333.3, c_us=100.0, w=40.0)  # rest ~300 ms of a 6-row return, e = 6 x 333.3 x 0.1 = 200 ms, thr = h * 200 * 240 / 80 = 600 h
    w = GT._lent_world()
    gate, inside = TK._gated(w, 2)
    s = GT._sched()
    GT._open_handback(w)
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("did", hooks.handback_gate(s, TK._batch("DECODE"))))
    th.start()
    assert inside.wait(10.0)
    time.sleep(0.15)
    assert th.is_alive() and "did" not in out, "the price says wait: the decode batch must not launch while the copy runs"
    gate.set()
    th.join(10.0)
    assert not th.is_alive() and w.ex._handback is None
    hb = w.ex.last_handback
    assert hb["lent_back"] == hb["lent_rows"] == 6 and hb["gate_why"] == "closed" and not hb["gate_released"]
    assert hb["gate_backfill"] == "quiet" and hb["gate_backfill_ms"] >= 0.0
    assert w.ex.counters["gate_exit_brake"] == 0 and w.ex.counters["gate_exit_spin"] == 0
    assert hb["decode_wait_ms"] >= 140.0


def test_b2_an_expensive_price_is_measured_but_never_frees_the_decode_early(mapthread, monkeypatch, caplog):
    """formhp-verein-1111 B2: the price keeps being MEASURED (rem/thr/e/w ride the line) but an expensive rest no longer
    frees the decode -- the gate waits through the return like every other one."""
    caplog.set_level(logging.INFO, logger=ke.logger.name)
    _price(monkeypatch, ms_per_row=500.0, extra=166.67, c_us=20.0, w=40.0)  # rest ~3 s of a 6-row return against e = 20 ms, thr = h * 20 * 60 / 80 = 15 h
    w = GT._lent_world()
    gate, inside = TK._gated(w, 2)
    s = GT._sched()
    GT._open_handback(w)
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("did", hooks.handback_gate(s, TK._batch("DECODE"))))
    th.start()
    assert inside.wait(10.0)
    time.sleep(0.10)
    assert th.is_alive() and "did" not in out, "an expensive rest must NOT free the decode early either (B2: keine Preisfreigabe)"
    gate.set()
    th.join(10.0)
    assert not th.is_alive() and w.ex._handback is None
    hb = w.ex.last_handback
    # exact outcome (formhp-qmvram-refill-1111): closed + quiet, neither named bound -- an expensive price is measured, it never frees early
    assert hb["gate_why"] == "closed" and hb["gate_backfill"] == "quiet" and hb["gate_backfill_ms"] >= 0.0 and hb["lent_back"] == 6
    assert w.ex.counters["gate_exit_brake"] == 0 and w.ex.counters["gate_exit_spin"] == 0
    txt = [r.getMessage() for r in caplog.records if "GATE ok why=" in r.getMessage()]
    assert txt and "rem_ms=" in txt[-1] and ("thr_ms=15" in txt[-1] or "thr_ms=30" in txt[-1]) and txt
    assert "e_ms=20.0" in txt[-1] and "w_ms=40.0(free)" in txt[-1]


def test_f_a_wait_is_priced_again_before_every_step(mapthread, monkeypatch):
    """The first look says wait (a cheap rest), the copy then hangs: the next look finds the rest grown past thr and lets the decode go."""
    w = GT._lent_world()
    gate, inside = TK._gated(w, 2)
    s = GT._sched()
    GT._open_handback(w)
    seen = []

    def price(self, hb, stage, **kw):
        seen.append((stage, time.monotonic()))
        grown = len(seen) > 2  # looks 1-2: a cheap rest; from the 3rd on: the copy has run long, the rest has grown
        return {"verdict": "release" if grown else "wait", "why": "test: grown" if grown else "test: cheap", "stage": stage, "rem_ms": 1.0,
                "thr_ms": 2.0, "e_ms": 1.0, "w_ms": 1.0, "h": 1, "text": "test price"}

    monkeypatch.setattr(ke.HostKvElastic, "gate_price", price)
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("did", hooks.handback_gate(s, TK._batch("DECODE"))))
    th.start()
    assert inside.wait(10.0)
    time.sleep(0.05)
    assert th.is_alive(), "a cheap rest waits"
    gate.set()
    th.join(10.0)
    assert not th.is_alive()
    stages = [x[0] for x in seen]
    assert stages and stages[0] != "side" and len(seen) >= 2
    assert out["did"] is not None


# ---------------------------------------------------------------------------------------------------------------------------
# (d) the start steps run in the gate once the side result is THERE (review B3); a result that is not there is priced, not parked on
# ---------------------------------------------------------------------------------------------------------------------------
def _side_world(monkeypatch, result_there):
    w = GT._lent_world()
    state = {"pending": True, "room_calls": 0, "there": result_there}
    monkeypatch.setattr(HB, "pending", lambda: state["pending"])
    monkeypatch.setattr(HB, "wait_result", lambda timeout_s: state["there"])

    def room(*a, **k):
        state["room_calls"] += 1
        state["pending"] = False
        w.ex.set_transient(0)

    s = GT._sched(types.SimpleNamespace(cap=16384, room=room))
    gate, inside = TK._gated(w, 2)
    w.ex.handback_start("prefill-done")
    w.ex.handback_mark_end()
    return w, s, state, gate


def test_d1_the_start_steps_run_in_the_gate_when_the_side_result_is_there_and_are_booked_as_start_ms(mapthread, monkeypatch):
    w, s, state, gate = _side_world(monkeypatch, True)
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "1000")   # formhp-central-1118 v: this case pins the start steps, not the brake (default now 1500)
    seen = []
    real = ke.HostKvElastic.gate_price

    def price(self, hb, stage, **kw):
        seen.append(stage)
        return real(self, hb, stage, **kw)

    monkeypatch.setattr(ke.HostKvElastic, "gate_price", price)
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("did", hooks.handback_gate(s, TK._batch("DECODE"))))
    th.start()
    deadline = time.monotonic() + 10.0
    while state["room_calls"] == 0 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert state["room_calls"] == 1, "room()'s second phase runs INSIDE the gate once the result is there"
    # (417) the gate thread reaches its next stage a moment AFTER room() returned: wait for that look instead of racing it (the assert right
    # behind the room call failed whenever this thread woke first -- alone / cold also before (417))
    while not seen and th.is_alive() and time.monotonic() < deadline:
        time.sleep(0.002)
    assert seen and "side" not in seen                      # the price keeps being measured from the map-up on (instrument, not a release)
    assert th.is_alive(), "the batch still waits through the copy (B2)"
    gate.set()
    th.join(10.0)
    hb = w.ex.last_handback
    assert hb is not None and hb["gate_start_ms"] >= 0.0 and hb["gate_released"] is False
    assert hb["decode_wait_ms"] + hb["start_ms"] == pytest.approx(hb["gate_ms"], abs=1e-6)


def test_d2_a_side_result_that_is_not_there_is_held_only_until_the_brake(mapthread, monkeypatch):
    """B2: the start step waits by EVENT like every stage -- but while the side result is not there the loop only looks again (the side branch never
    reaches the spin guard: every look re-checks with a fresh price), and the brake (handback_gate_ms) ends the wait named -- never parked on blindly."""
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "1500")   # this case pins the brake's NAMED exit, not its size (Variante A, default 30 s)
    w, s, state, gate = _side_world(monkeypatch, False)
    t0 = time.monotonic()
    did = hooks.handback_gate(s, TK._batch("DECODE"))
    # exact outcome (formhp-qmvram-refill-1111): the side branch looks again on every round; the BRAKE ends it named -- counted as gate_exit_brake
    assert did == "timeout" and time.monotonic() - t0 < 2.0, did
    assert w.ex.counters["gate_exit_brake"] == 1 and w.ex.counters["gate_exit_spin"] == 0
    assert state["room_calls"] == 0 and w.ex._handback is not None and w.ex._handback["gate_stage"] == "side"
    # the result arrives: the boundary serve (T1) runs room()'s second phase -- the return starts by event, the next gate serves it
    state["there"] = True
    HB._RES.append({"seq": 9.0, "t": time.monotonic()})
    HB._S["pending"] = {"t_post": 1.0}
    w.ex.handback_serve(room_step=lambda: s._formhp_chunk_fit.room(16384, 0))
    assert state["room_calls"] == 1
    gate.set()


# ---------------------------------------------------------------------------------------------------------------------------
# (g) instruments
# ---------------------------------------------------------------------------------------------------------------------------
def test_g_the_feature_effect_sums_the_wait_per_minute_and_counts_released_gates(mapthread, monkeypatch):
    from flliper.srt import feature_effect as fe

    seen = []
    monkeypatch.setattr(fe, "count", lambda name, key, n=1.0: seen.append(("count", name, key, n)))
    monkeypatch.setattr(fe, "observe", lambda name, value, key="metric": seen.append(("observe", name, key, value)))
    monkeypatch.setattr(fe, "register", lambda *a, **k: None)
    hb = {"lent_rows": 6, "gate_t0": 1.0, "decode_wait_ms": 12.5, "start_ms": 3.0, "gate_released": True, "bg_ms": 400.0, "gate_rem_pred_ms": 350.0,
          "gate_why": "released:priced: rest 400 ms >= 175 ms", "gate_price_first": {"verdict": "release", "thr_ms": 175.0}}
    ke._handback_effect(hb, 500.0, 1.0, 100.0, False, 0)
    keys = {(k, key) for k, _n, key, _v in seen}
    assert ("count", "decode_wait_ms_sum") in keys and ("count", "gate_released") in keys and ("observe", "start_ms") in keys
    assert ("observe", "bg_ms") in keys and ("observe", "bg_pred_err_ms") in keys and ("count", "price_release") in keys
    assert dict(((k, key), v) for k, _n, key, v in seen)[("observe", "bg_pred_err_ms")] == pytest.approx(50.0)
    assert not any(key == "gate_timeouts" for _k, _n, key, _v in seen)  # a priced release is no timeout


def test_g2_the_verdict_text_names_the_wait_per_minute_with_its_target(monkeypatch):
    from flliper.srt import feature_effect as fe

    f = types.SimpleNamespace(counters={"closes": 3, "decode_wait_ms_sum": 600.0, "gate_released": 2, "gate_not_released": 1, "price_release": 2,
                                        "price_wait": 1}, samples={"back_frac": [1.0], "metric": [500.0], "decode_wait_ms": [0.0, 0.0, 600.0]})
    monkeypatch.setattr(fe, "default_verdict", lambda f, w: ("OK", "fine"))
    v, why, extra = ke._handback_return_verdict(f, 60.0)
    assert "decode_wait_ms_per_min=600" in extra and "(target 0)" in extra and "gate_released=2" in extra and "price_wait=1" in extra


def test_h_the_free_round_folds_only_windows_with_the_room_not_lent_and_no_return_open(monkeypatch):
    lent = {"v": False}
    open_ret = {"v": False}
    monkeypatch.setattr(AN, "_lent_now", lambda: lent["v"])
    monkeypatch.setattr(AN, "_return_open_now", lambda: open_ret["v"])
    AN.note_card(6, 40.0)
    assert AN.free_card_ms(6) == 40.0
    AN.note_card(6, 50.0)
    assert 40.0 < AN.free_card_ms(6) < 50.0
    lent["v"] = True
    AN.note_card(6, 400.0)
    lent["v"] = False
    open_ret["v"] = True
    AN.note_card(6, 400.0)
    assert AN.free_card_ms(6) < 50.0 and AN.free_card_ms(2) is None


def test_e_the_price_learns_from_whole_returns_only():
    src = Path(ke.__file__).read_text()
    i = src.index("if not interrupted and return_ms > 0.0 and n_rows >= GATE_PRICE_MIN_ROWS and back_frac >= 0.9:")
    assert '_gate_price_fold("ms_per_row", "rows_n", return_ms / n_rows)' in src[i:i + 400]
    ke.gate_price_reset()
    ke._gate_price_fold("ms_per_row", "rows_n", 0.3)
    ke._gate_price_fold("ms_per_row", "rows_n", 0.5)
    assert ke.GATE_PRICE["ms_per_row"] == pytest.approx(0.7 * 0.3 + 0.3 * 0.5) and ke.GATE_PRICE["rows_n"] == 2


def test_i_a_failing_price_is_a_named_release_never_a_stop(mapthread, monkeypatch):
    def boom(b):
        raise RuntimeError("no cold classes")

    monkeypatch.setattr(ke, "_gate_cold_inputs", boom)
    ke.GATE_PRICE.update({"ms_per_row": 1.0, "land_ms": 10.0})
    ex = _ex_for_price(monkeypatch, pend=5)
    pr = ex.gate_price(_hb(5), "map-up")
    assert pr["verdict"] == "release" and pr["why"].startswith("price-error:RuntimeError")


def test_j_the_notbremse_still_bounds_a_wait_that_the_price_keeps_asking_for(mapthread, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "200")
    monkeypatch.setattr(ke.HostKvElastic, "gate_price", lambda self, hb, stage, **kw: {
        "verdict": "wait", "why": "test: always wait", "stage": stage, "rem_ms": 1.0, "thr_ms": 9.0, "e_ms": 1.0, "w_ms": 1.0, "h": 1, "text": "test"})
    w = GT._lent_world()
    gate, inside = TK._gated(w, 2)
    s = GT._sched()
    GT._open_handback(w)
    t0 = time.monotonic()
    did = hooks.handback_gate(s, TK._batch("DECODE"))
    assert did == "timeout" and 0.15 <= time.monotonic() - t0 < 5.0
    assert w.ex.counters["gate_exit_brake"] == 1 and w.ex.counters["gate_exit_spin"] == 0  # the brake exit is counted apart (formhp-qmvram-refill-1111)
    gate.set()
    w.ex._fill_job["copied"].wait(10.0)


# ---------------------------------------------------------------------------------------------------------------------------
# review of 8fdf956da (review): A1 / A2 / B1-B5 / C1-C3
# ---------------------------------------------------------------------------------------------------------------------------
def test_a1_a_released_returns_rounds_are_a_class_of_their_own_and_never_raise_the_free_base():
    cf.DECODE_COLD["free"][:] = [100.0, 50]
    cf.DECODE_COLD["return"][:] = [0.0, 0]
    cf.RETURN_FIRST.update({"per_row": None, "n": 0})
    hb = {"gate_released": True, "t_lent_back": None, "gate_pend_restorable": 100, "lent_back": 0}
    ex = types.SimpleNamespace(_handback=hb, transient=0, room_owed=False, _post_return=None)
    ke.install(ex)
    AN.CUR_BS["bs"] = 0
    cf.note_round_cold(600, decode=True)  # the first round after the release: 500 above the base for 100 pending experts
    cf.note_round_cold(400, decode=True)
    cf.note_round_cold(300, decode=True)
    assert cf.DECODE_COLD["free"] == [100.0, 50], "a round of the open return must not move the room-free base"
    assert cf.DECODE_COLD["return"][1] == 3 and cf.DECODE_COLD["return"][0] > 300.0
    assert cf.RETURN_FIRST["n"] == 1 and cf.RETURN_FIRST["per_row"] == pytest.approx(5.0)  # only the FIRST round trains the price
    hb["t_lent_back"] = time.monotonic()  # every lent row is back: the next round is a free round again
    cf.note_round_cold(105, decode=True)
    assert cf.DECODE_COLD["free"][1] == 51
    cf.RETURN_FIRST.update({"per_row": None, "n": 0})
    cf.DECODE_COLD["return"][:] = [0.0, 0]


def test_a1b_a_released_return_with_a_lent_room_in_use_is_still_the_lent_class():
    cf.DECODE_COLD["lent"][:] = [0.0, 0]
    ex = types.SimpleNamespace(_handback={"gate_released": True, "t_lent_back": None}, transient=1 << 20, room_owed=False, _post_return=None)
    ke.install(ex)
    cf.note_round_cold(900, decode=True)
    assert cf.DECODE_COLD["lent"][1] == 1 and cf.DECODE_COLD["return"][1] == 0


def test_a2_the_land_asks_ready_with_the_ack_but_never_polls_for_it(mapthread, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "250")   # the copy stays blocked below: the brake names this gate's wait, the record stays open
    w = GT._lent_world()
    gate, inside = TK._gated(w, 2)
    s = GT._sched()
    GT._open_handback(w)
    did = hooks.handback_gate(s, TK._batch("DECODE"))
    assert did == "timeout" and w.ex._handback is not None
    gate.set()
    assert w.ex._fill_job["copied"].wait(10.0)
    calls = []
    w.ex.ready_nowait = lambda: calls.append("nowait") or "the last table record is not acked by both peers yet"
    real_ready = w.ex.ready
    w.ex.ready = lambda *a, **k: calls.append("ready") or "SLOW PATH"
    t0 = time.monotonic()
    w.ex.handback_serve()
    assert time.monotonic() - t0 < 0.4 and "nowait" in calls and "ready" not in calls, calls
    assert w.ex._handback is not None and w.ex._sp_wanted == "land busy", "the land waits for the ack by event: the next pause asks again"
    w.ex.ready_nowait = lambda: None  # the peers acked
    w.ex.ready = real_ready
    deadline = time.monotonic() + 10.0
    while w.ex._handback is not None and time.monotonic() < deadline:
        w.ex.handback_serve()
        time.sleep(0.005)
    assert w.ex._handback is None and w.ex.last_handback["lent_back"] == 6


def test_lendack_a_busy_land_holds_the_cascade_records_until_its_next_ask(mapthread, monkeypatch):
    """formhp-lendack-1108 (230v7n: hand-back open 5060 ms "wait=the last table record is not acked", then 1531-2333 cold
    lookups per decode round): a land refused for the channel holds the cascade's PREPARE / LAND / first COMMIT until it asks again; the
    land itself never waits. A lane gate holds nothing. RED before the fix: room_wanted stays 0 after the refused land."""
    from flliper.srt import formhp_lendack as la

    la.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "250")   # brake: the blocked copy bounds this gate's wait, the record stays open for the serve path below
    w = GT._lent_world()
    gate, inside = TK._gated(w, 2)
    s = GT._sched()
    GT._open_handback(w)
    assert hooks.handback_gate(s, TK._batch("DECODE")) == "timeout"
    gate.set()
    assert w.ex._fill_job["copied"].wait(10.0)
    drv = types.SimpleNamespace(room_wanted=0.0, skips={})
    w.ex.lendack_drv = drv
    w.ex.ready_nowait = lambda: "lane gate: lane D has a round open"
    w.ex.handback_serve()
    assert drv.room_wanted == 0.0  # not the cascade's doing
    w.ex.ready_nowait = lambda: "the last table record is not acked by both peers yet (LAND record 9 sent 40 ms ago, unacked seat(s) [2])"
    t0 = time.monotonic()
    w.ex.handback_serve()
    assert time.monotonic() - t0 < 0.4 and w.ex._handback is not None
    assert drv.room_wanted > 0.0 and la.defer(drv, "land") and la.STATS["want_handback"] == 1
    w.ex.ready_nowait = lambda: None  # the peers acked: the next ask clears the hold and lands
    deadline = time.monotonic() + 10.0
    while w.ex._handback is not None and time.monotonic() < deadline:
        w.ex.handback_serve()
        time.sleep(0.005)
    assert w.ex._handback is None and drv.room_wanted == 0.0 and not la.defer(drv, "land")
    la.reset_for_tests()


def test_a2b_build_for_host_wires_the_nowait_ready_and_the_ack_is_never_polled_with_wait_false():
    src = Path(ke.__file__).read_text()
    # formhp-lendack-1108: ready's body is cascade_ready (lifted unchanged); the land's ask names the open record (room=True) and still never waits
    assert "def cascade_ready(drv: Any, ctl: Any, rt: Any, ack: bool = True, wait: bool = True, room: bool = False, who: str = \"room\",\n" in src
    assert "await_prepare_ack(ctl, None if wait else 0.0)" in src and "if why and room and wait and ack" in src
    assert "ex.ready_nowait = lambda: ready(ack=True, wait=False, room=True, who=\"handback\")" in src
    slept = []

    class Ctl:
        last_kind = 1

        def acked(self):
            return False

    assert ke.await_prepare_ack(Ctl(), 0.0, sleep=lambda x: slept.append(x)) is False and not slept


def test_b3_the_side_result_is_looked_at_without_waiting_before_any_park():
    src = Path(ke.__file__).read_text()
    assert 'if stage != "side" or not _hbs.wait_result(0.0):' in src


def test_b4_a_held_fill_start_after_a_release_asks_the_next_boundary_spaced_and_bounded(mapthread):
    w = GT._lent_world()
    ex = w.ex
    ex.handback_start("prefill-done")
    ex._want_fill = True
    assert ex._fill_job is None if hasattr(ex, "_fill_job") else True
    ex._fill_job = None
    ex.__dict__["_mapup"] = None
    assert ex.safe_point_ready() is False, "before a release nothing changes (the gate itself was there)"
    ex._handback["gate_released"] = True
    assert ex.safe_point_ready() is True
    ex._sp_fill_t = time.monotonic()
    assert ex.safe_point_ready() is False, "spaced"
    ex._sp_fill_t = 0.0
    ex._sp_fill_n = ke.SERVE_FILL_RETRIES
    assert ex.safe_point_ready() is False, "bounded per record"
    ex._sp_fill_n = 0
    ex._want_fill = False
    assert ex.safe_point_ready() is False
    ex._want_fill = True
    ex.handback_start("again")  # an open record keeps its counters (idempotent); a NEW record resets them
    ex._handback = None


def test_b2_a_wait_on_the_map_up_is_re_asked_not_released_when_the_predicted_rest_runs_out(mapthread, monkeypatch):
    """B2: the rem prediction still BOUNDS one wait on the map-up future (2 x rem), but when that runs out the gate does not
    release -- it asks again and holds until the map-up actually lands (no Preisfreigabe)."""
    blocker = threading.Event()
    mapthread.submit(blocker.wait, 10.0)  # the single map thread is busy: the give-back's map-up queues behind it
    looks = []

    def price(self, hb, stage, **kw):
        looks.append((stage, time.monotonic()))
        return {"verdict": "release", "why": "test", "stage": stage, "rem_ms": 20.0, "thr_ms": 99.0, "e_ms": 1.0, "w_ms": 1.0,
                "h": 1, "text": "test"}

    monkeypatch.setattr(ke.HostKvElastic, "gate_price", price)
    w = GT._lent_world()
    s = GT._sched()
    GT._open_handback(w)
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("did", hooks.handback_gate(s, TK._batch("DECODE"))))
    th.start()
    time.sleep(0.15)                                  # well past the first bounded look (2 x rem_ms = 40 ms)
    assert th.is_alive() and len(looks) >= 2, "a released verdict must NOT free the batch: the gate asks again and keeps waiting"
    blocker.set()
    th.join(10.0)
    # exact outcome (formhp-qmvram-refill-1111): after the blocker clears, the loop commits and lands -- the wait ended by the return, not by a bound
    assert not th.is_alive() and out["did"] == "closed" and w.ex._handback is None
    assert w.ex.counters["gate_exit_brake"] == 0 and w.ex.counters["gate_exit_spin"] == 0


def test_b5_the_brake_is_one_second_and_a_long_priced_wait_is_counted(monkeypatch):
    assert ke.handback_gate_ms() == 30000.0   # The decode always waits for the whole return (was 1.5 s)
    from flliper.srt import environ as env

    assert float(env.envs.FLLIPER_FORMHP_HANDBACK_GATE_MS.default) == 30000.0 if hasattr(env.envs.FLLIPER_FORMHP_HANDBACK_GATE_MS, "default") else True
    from flliper.srt import feature_effect as fe

    seen = []
    monkeypatch.setattr(fe, "count", lambda name, key, n=1.0: seen.append(key))
    monkeypatch.setattr(fe, "observe", lambda *a, **k: None)
    monkeypatch.setattr(fe, "register", lambda *a, **k: None)
    ke._handback_effect({"lent_rows": 6, "gate_t0": 1.0, "decode_wait_ms": 750.0, "start_ms": 0.0, "gate_released": False}, 500.0, 1.0, 100.0, False, 0)
    assert "wait_over_500" in seen
    seen.clear()
    ke._handback_effect({"lent_rows": 6, "gate_t0": 1.0, "decode_wait_ms": 100.0, "start_ms": 0.0, "gate_released": False}, 500.0, 1.0, 100.0, False, 0)
    assert "wait_over_500" not in seen


def test_c1_the_dstall_instrument_gets_the_wait_without_the_start_work():
    src = Path(ke.__file__).read_text()
    assert 'note_gate_wait(max(0.0, ms - float(hb.get("gate_start_ms", 0.0))))' in src


def test_b1_the_pending_count_stands_in_while_the_map_up_has_no_free_slot_yet(monkeypatch):
    ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
    ex.__dict__["lent"] = {}
    ex._lent_protected = 3
    monkeypatch.setattr(ex, "lent_pending", lambda restorable=False: (0, 0) if restorable else (50, 0), raising=False)
    ex.__dict__["_mapup"] = None
    assert ex._gate_pending() == 0
    ex.__dict__["_mapup"] = {"fut": None}
    assert ex._gate_pending() == 47  # the ledger's pending less the protected ones while k has not grown yet
    monkeypatch.setattr(ex, "lent_pending", lambda restorable=False: (20, 0) if restorable else (50, 0), raising=False)
    assert ex._gate_pending() == 20


# two requests: one gives its room back, the other wants a larger K/V while the copies run (nemochonk-1224)
@pytest.mark.parametrize("before", [False, True], ids=["now", "before"])
def test_two_requests_a_refused_kv_grow_never_sends_the_decode_off_with_experts_on_the_cpu(monkeypatch, before):
    """The order of the server, all on the scheduler's thread: the first request has read its prompt, its room goes back, the fill copies on its own thread; the second request's K/V grow is
    refused beside it ("the fill thread is finishing a batch") and holds the fill back until its retry; then the first request's decode stands at the gate. The retry can only come after that
    decode, so nothing is waited for -- since 12.11. the gate let go here (``before``: that form, as the mutant) and the decode ran with the lent experts on the CPU tier. Now the fill runs
    to its end first, and the retry behind the decode finds none in flight."""
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "8000")
    if before:
        monkeypatch.setattr(ke.HostKvElastic, "_gate_ends_grow_hold", lambda self: None)
        monkeypatch.setenv("FLLIPER_FORMHP_FILL_KEEP", "0")                       # (nor did a stopped fill keep what it had copied)
    w, gate, inside = TK._open_handback(2)
    assert inside.wait(10.0) and w.ex._handback is not None                       # the first request's return: its copies are running
    with pytest.raises(ke.ElasticRefused, match="finishing a batch"):
        w.ex.grow(7000)                                                           # the second request
    assert w.ex._fill_grow_hold() and w.ex.lent_pending()[0] == 6
    t = threading.Timer(0.05, gate.set)                                           # the batch in flight ends while the decode waits
    t.start()
    did = hooks.handback_gate(GT._sched(), TK._batch("DECODE"))                   # ... and the decode may go: with what on the CPU?
    t.join()
    left = w.ex.lent_pending()[0]
    if before:
        assert did.startswith("fill-held:a KV grow") and left > 0, (did, left)
        return
    assert did == "closed" and left == 0 and w.ex._handback is None, (did, left)
    assert [int((w.live.tier_of[l] == ke.TIER_HOST).sum()) for l in range(w.L)] == [6] * w.L
    assert w.ex.counters["gate_ended_grow_hold"] == 1 and w.ex.counters["gate_exit_spin"] == 0 and not w.ex._fill_grow_hold()
    assert w.ex.grow(7000) is not None                                            # the retry: no fill in flight, no second refusal


def test_the_gate_ends_no_other_hold_of_the_fill(monkeypatch):
    """A PF2b episode's booked rows keep the fill out until the episode ends: that is no retry of this thread, the gate lets go by name as before."""
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "8000")
    w = GT._lent_world()
    w.ex._pf2b_rows = 3
    GT._open_handback(w)
    did = hooks.handback_gate(GT._sched(), TK._batch("DECODE"))
    assert did.startswith("fill-held:PF2b rows booked") and w.ex.lent_pending()[0] == 6, did
    assert w.ex.counters.get("gate_ended_grow_hold", 0) == 0


# a NEW lend or grow while the released return's map-up / fill is in flight: nothing is double-booked, the record closes consistently
def test_r_a_new_lend_during_the_waiting_returns_fill_is_consistent(mapthread, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "4000")  # headroom: this case pins the CLOSE, not the brake (the brake itself is test_j)
    w = GT._lent_world()
    gate, inside = TK._gated(w, 2)  # the fill thread hangs inside its copy
    s = GT._sched()
    GT._open_handback(w)
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("did", hooks.handback_gate(s, TK._batch("DECODE"))))
    th.start()
    assert inside.wait(10.0)
    refused = False
    try:
        w.ex.set_transient(600)  # the next prefill takes the room again while the previous return's copy still runs
    except ke.ElasticRefused:
        refused = True  # refused beside the in-flight job is a valid answer too
    assert refused or w.ex.transient == 600  # either the new lend is refused beside the job, or it stands -- never half
    gate.set()
    th.join(10.0)
    # exact outcome (formhp-qmvram-refill-1111): the copy ends before the brake, so the gate drives the return through its close -- why == "closed"
    # (from 12.11. to nemochonk-1224 the refused lend's hold on the fill let the gate go with ``fill-held``: the decode ran with experts on the CPU tier until the lend's retry came)
    assert not th.is_alive() and out["did"] == "closed" and w.ex._handback is None
    assert w.ex.last_handback["gate_backfill"] == "quiet" and w.ex.counters["gate_exit_brake"] == 0 and w.ex.counters["gate_exit_spin"] == 0
    assert w.ex.counters.get("gate_ended_grow_hold", 0) == (1 if refused else 0) and w.ex.__dict__.get("_fill_grow_hold_t") is None
    job = w.ex._fill_job
    if job is not None:
        job["copied"].wait(10.0)
    deadline = time.monotonic() + 10.0
    while w.ex._handback is not None and time.monotonic() < deadline:
        hooks.handback_serve(s)
        time.sleep(0.005)
    for l in range(w.L):
        tier = w.live.tier_of[l]
        n_host = int((tier == ke.TIER_HOST).sum())
        slots = [int(x) for x in w.live.slot_of[l][tier == ke.TIER_HOST]] if hasattr(w.live, "slot_of") else []
        assert n_host <= w.ex.arena.rows_of(l, w.ex.k) or w.ex.transient > 0
        assert len(slots) == len(set(slots)), "a host slot booked twice"
