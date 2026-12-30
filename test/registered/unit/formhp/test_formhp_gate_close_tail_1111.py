# SPDX-License-Identifier: Apache-2.0
"""formhp-qmvram-refill-1111 (CPU only, plain pytest, never -n): the CLOSE TAIL of the hand-back gate (``HostKvElastic._gate_close_tail``, from ee18fd252c /
formhp-verein-1111 B2).
The close of a return IS the Befüllung event: the tail delivers the close's surplus, drives the ceiling map-up / fill to QUIET before the decode
batch launches, and is bounded by exactly two named exits -- the Bremse (``handback_gate_ms`` -> ``brake``) and the spin limit (16 unchanged rounds -> ``fill-held``).
Both exits are counted APART (``gate_exit_brake`` / ``gate_exit_spin``, on ``self.counters`` and on FEATURE-EFFECT handback-return) instead of being swallowed by the
mixed ``gate_timeouts`` figure; the BOOTZEILE ``GATE-BACKFILL`` names per stage (mapup / copy / land) WHICH stage of the Befüllung held the decode -- the stage figures
are what "Rückgabe kürzer" must shorten.

Pinned:
  (a) the close delivers the surplus (surplus_deliver is called FIRST) and the tail returns only once ``_mapup`` AND ``_fill_job`` are None and no fill is wanted
      any more -> gate_backfill == "quiet", gate_backfill_ms >= 0, gate_backfill_stage_ms carries mapup/copy/land; exits uncounted on a quiet close;
  (b) a map-up future that never finishes until ``end`` passes -> why "brake" (the Bremse), counted as gate_exit_brake == 1, commit NOT run for an unfinished future;
  (c) a state that does not change for 16 rounds (fill_free does nothing, _want_fill stays True) -> why "fill-held" (the named spin limit), counted as
      gate_exit_spin == 1, and it leaves long BEFORE the brake would;
  (d) a finished map-up is committed via mapup_finish and ONLY THEN the fill path runs (want_fill -> fill_free, in that order);
  (e) the FE counts gate_exit_brake / gate_exit_spin from hb["gate_why"] / hb["gate_backfill"] -- loop exits (timeout / no-progress:*) and tail exits (brake /
      fill-held) both land on the right counter, never on the other one.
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


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_gct_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GT = _sibling("test_formhp_handback_gate_1107")  # _lent_world, _open_handback, _sched
TK = GT.TK  # _gated, _batch


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    for k in ("FLLIPER_FORMHP_HANDBACK_GATE", "FLLIPER_FORMHP_HANDBACK_GATE_MS", "FLLIPER_FORMHP_HANDBACK_EAGER", "FLLIPER_FORMHP_HANDBACK_PIPE"):
        monkeypatch.delenv(k, raising=False)
    ke._WAIT_MAPUP_SAID.clear()
    ke.gate_price_reset()
    HB.reset_for_tests()
    yield
    ke.gate_price_reset()
    HB.reset_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)


@pytest.fixture
def mapthread(monkeypatch):
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdflip-lend-map")
    monkeypatch.setattr(ke, "_mapup_executor", lambda: ex)
    yield ex
    ex.shutdown(wait=True)


def _ns(hb):
    """A stand-in ``self`` for the tail -- the method only touches surplus_deliver, __dict__["_mapup"], _fill_job, _want_fill, want_fill, fill_free, counters."""
    ns = types.SimpleNamespace()
    ns.calls = []
    ns.surplus_deliver = lambda: ns.calls.append("surplus_deliver")
    ns.mapup_finish = lambda: ns.calls.append("mapup_finish")
    ns.want_fill = lambda who: ns.calls.append("want_fill:" + str(who))
    ns.fill_free = lambda: ns.calls.append("fill_free")
    ns.counters = {"gate_exit_brake": 0, "gate_exit_spin": 0}
    ns.__dict__["_mapup"] = None
    ns._fill_job = None
    ns._want_fill = False
    return ns


# ---------------------------------------------------------------------------------------------------------------------------
# (a) the close delivers the surplus; the tail returns only at quiet
# ---------------------------------------------------------------------------------------------------------------------------
def test_a_the_tail_delivers_the_surplus_first_and_returns_only_when_mapup_and_fill_are_quiet(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=ke.logger.name)
    hb = {"lent_rows": 6, "lent_back": 4, "fills": 1}
    ns = _ns(hb)
    ns._want_fill = True  # the close raised a ceiling fill: exactly one place is still wanted

    def fill_free():
        ns.calls.append("fill_free")
        hb["lent_back"] = hb["lent_rows"]  # the rows land
        ns._fill_job = None
        ns._want_fill = False

    ns.fill_free = fill_free
    ke.HostKvElastic._gate_close_tail(ns, hb, time.monotonic() + 5.0)
    # delivered FIRST (outside the RUN), then the Befüllung is driven: want_fill starts, fill_free lands -- and ONLY then does the tail return
    assert ns.calls == ["surplus_deliver", "want_fill:gate-backfill", "fill_free"], ns.calls
    assert hb["gate_backfill"] == "quiet" and hb["gate_backfill_ms"] >= 0.0
    assert set(hb["gate_backfill_stage_ms"]) == {"mapup", "copy", "land"} and hb["gate_backfill_stage_ms"]["land"] >= 0.0
    assert ns.counters["gate_exit_brake"] == 0 and ns.counters["gate_exit_spin"] == 0  # a quiet close is no exit
    txt = [r.getMessage() for r in caplog.records if "GATE-BACKFILL why=" in r.getMessage()]
    assert txt and ke.HANDBACK_MARK in txt[-1]
    for tok in ("why=quiet", "ms=", "mapup_ms=", "copy_ms=", "land_ms=", "rows=2", "mib=", "mib_per_s=", "brake_left_ms="):
        assert tok in txt[-1], (tok, txt[-1])  # the tail brought 6-4 = 2 rows back: rows names the difference


# ---------------------------------------------------------------------------------------------------------------------------
# (b) an unfinished map-up until the end -> the Bremse, named
# ---------------------------------------------------------------------------------------------------------------------------
def test_b_a_map_up_future_that_never_finishes_until_the_end_is_the_brake():
    hb = {"lent_rows": 6, "lent_back": 0, "fills": 0}
    ns = _ns(hb)
    fut = concurrent.futures.Future()  # nobody ever completes it
    ns.__dict__["_mapup"] = {"fut": fut}
    t0 = time.monotonic()
    ke.HostKvElastic._gate_close_tail(ns, hb, t0 + 0.2)
    assert hb["gate_backfill"] == "brake" and hb["gate_backfill_ms"] >= 0.0
    assert ns.counters["gate_exit_brake"] == 1 and ns.counters["gate_exit_spin"] == 0
    assert ns.calls == ["surplus_deliver"], ns.calls  # the surplus goes although the brake ends the tail; an unfinished future is never committed
    assert 0.15 <= time.monotonic() - t0 < 2.0


# ---------------------------------------------------------------------------------------------------------------------------
# (c) a state that does not change for 16 rounds -> the named spin limit
# ---------------------------------------------------------------------------------------------------------------------------
def test_c_a_fill_that_stays_held_is_the_named_spin_limit_not_the_brake():
    hb = {"lent_rows": 6, "lent_back": 0, "fills": 0}
    ns = _ns(hb)
    ns._want_fill = True  # want_fill / fill_free do nothing: held for the busy channel -- nothing changes by itself

    end = time.monotonic() + 30.0
    t0 = time.monotonic()
    ke.HostKvElastic._gate_close_tail(ns, hb, end)
    assert hb["gate_backfill"] == "fill-held" and hb["gate_backfill_ms"] >= 0.0
    assert ns.counters["gate_exit_spin"] == 1 and ns.counters["gate_exit_brake"] == 0
    assert ns.calls.count("fill_free") >= 16, "the guard counts UNCHANGED rounds -- the tail looks again on every round before it leaves"
    assert time.monotonic() - t0 < 2.0, "the spin limit leaves on its own, long before the brake"


# ---------------------------------------------------------------------------------------------------------------------------
# (d) a finished map-up commits first, THEN the fill path runs
# ---------------------------------------------------------------------------------------------------------------------------
def test_d_a_finished_map_up_is_committed_and_only_then_the_fill_path_runs():
    hb = {"lent_rows": 6, "lent_back": 4, "fills": 1}
    ns = _ns(hb)
    fut = concurrent.futures.Future()
    fut.set_result(None)  # the map thread is done -- the commit is what remains
    ns.__dict__["_mapup"] = {"fut": fut}

    def mapup_finish():
        ns.calls.append("mapup_finish")
        ns.__dict__["_mapup"] = None
        ns._want_fill = True  # with the arena grown, the ceiling fill is wanted

    def want_fill(who):
        ns.calls.append("want_fill:" + str(who))
        ns._fill_job = {"thread": None}  # the copies are started

    def fill_free():
        ns.calls.append("fill_free")
        hb["lent_back"] = hb["lent_rows"]
        ns._fill_job = None
        ns._want_fill = False

    ns.mapup_finish = mapup_finish
    ns.want_fill = want_fill
    ns.fill_free = fill_free
    ke.HostKvElastic._gate_close_tail(ns, hb, time.monotonic() + 5.0)
    assert ns.calls == ["surplus_deliver", "mapup_finish", "want_fill:gate-backfill", "fill_free"], ns.calls
    assert hb["gate_backfill"] == "quiet" and hb["gate_backfill_ms"] >= 0.0
    assert hb["gate_backfill_stage_ms"]["mapup"] >= 0.0 and hb["gate_backfill_stage_ms"]["land"] >= 0.0
    assert ns.counters["gate_exit_brake"] == 0 and ns.counters["gate_exit_spin"] == 0


# ---------------------------------------------------------------------------------------------------------------------------
# (e) the FE counts the two exits apart, loop AND tail
# ---------------------------------------------------------------------------------------------------------------------------
def _fe_counts(hb):
    from flliper.srt import feature_effect as fe

    seen = []
    real_count, real_observe, real_register = fe.count, fe.observe, fe.register
    try:
        fe.count = lambda name, key, n=1.0: seen.append(key)
        fe.observe = lambda *a, **k: None
        fe.register = lambda *a, **k: None
        ke._handback_effect(hb, 500.0, 1.0, 100.0, False, 0)
    finally:
        fe.count, fe.observe, fe.register = real_count, real_observe, real_register
    return seen


def test_e_the_fe_counts_the_brake_and_the_spin_exit_apart_from_gate_timeouts():
    base = {"lent_rows": 6, "gate_t0": 1.0, "decode_wait_ms": 10.0, "start_ms": 0.0, "gate_released": False}
    keys = _fe_counts(dict(base, gate_why="timeout", gate_backfill="quiet"))  # the LOOP's brake exit
    assert "gate_exit_brake" in keys and "gate_exit_spin" not in keys and "gate_timeouts" in keys
    keys = _fe_counts(dict(base, gate_why="closed", gate_backfill="brake"))  # the TAIL's brake exit (the loop itself closed cleanly)
    assert "gate_exit_brake" in keys and "gate_exit_spin" not in keys and "gate_timeouts" not in keys
    keys = _fe_counts(dict(base, gate_why="no-progress:side", gate_backfill="quiet"))  # the LOOP's spin limit
    assert "gate_exit_spin" in keys and "gate_exit_brake" not in keys and "gate_timeouts" in keys
    keys = _fe_counts(dict(base, gate_why="closed", gate_backfill="fill-held"))  # the TAIL's spin limit
    assert "gate_exit_spin" in keys and "gate_exit_brake" not in keys
    keys = _fe_counts(dict(base, gate_why="closed", gate_backfill="quiet"))  # a quiet close counts neither
    assert "gate_exit_spin" not in keys and "gate_exit_brake" not in keys


# ---------------------------------------------------------------------------------------------------------------------------
# the real world: the gate waits through the return, the tail closes as quiet, the BOOTZEILE names the stages
# ---------------------------------------------------------------------------------------------------------------------------
def test_f_the_real_gate_closes_quiet_and_prints_the_backfill_line(mapthread, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_HANDBACK_GATE_MS", "4000")  # headroom: this case pins the quiet close, not the brake
    monkeypatch.setattr(ke, "GATE_PRICE_MIN_ROWS", 1)
    caplog.set_level(logging.INFO, logger=ke.logger.name)
    w = GT._lent_world()
    gate, inside = TK._gated(w, 2)  # the fill thread blocks inside its 2nd conversion launch: the copy is running
    s = GT._sched()
    GT._open_handback(w)
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("did", hooks.handback_gate(s, TK._batch("DECODE"))))
    th.start()
    assert inside.wait(10.0)
    gate.set()
    th.join(10.0)
    assert not th.is_alive() and out["did"] == "closed" and w.ex._handback is None
    hb = w.ex.last_handback
    assert hb["lent_back"] == hb["lent_rows"] == 6  # every returned row is an expert place again BEFORE the batch launched
    assert hb["gate_backfill"] == "quiet" and hb["gate_backfill_ms"] >= 0.0
    assert set(hb["gate_backfill_stage_ms"]) == {"mapup", "copy", "land"}
    assert w.ex.counters["gate_exit_brake"] == 0 and w.ex.counters["gate_exit_spin"] == 0
    txt = [r.getMessage() for r in caplog.records if "GATE-BACKFILL why=" in r.getMessage()]
    assert txt and "why=quiet" in txt[-1] and "mapup_ms=" in txt[-1] and "copy_ms=" in txt[-1] and "land_ms=" in txt[-1] and "brake_left_ms=" in txt[-1], caplog.text
