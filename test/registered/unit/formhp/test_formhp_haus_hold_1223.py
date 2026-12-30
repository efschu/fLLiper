# SPDX-License-Identifier: Apache-2.0
"""qwen-1223 (FORMHP-VRAMHAUS): a prefill held for a map-up is rung by the COMMIT as well, and its bound runs on the clock.

Device, start 14 (b85770f34f), 23.12.2026: eight sessions at once, first tokens after 3.8 to 4.5 s (start 13: 0.8 to 2.2). The seats were mapped, 269 MiB were left, the arena grew by a level on
the map thread (39 ms). The pass of the six waiting sessions (268 rows) asked for room between the END of that thread and the commit: refused until the commit, held. The thread's end had rung before the
ask, the commit 16 ms later rang nobody. The decode RUN beside it was granted the bound's 935 ms in rounds of 16 ms; they took 41: 58 rounds, 2 364 ms.

  * the real executor and a real map thread: a map-up that is over when the pass asks; its commit inside the RUN asks the RUN's end; without a waiting pass it does not;
  * the bound: rung by the clock, once, for the hold's own event; not when the hold is over or another one stands."""
from __future__ import annotations

import concurrent.futures
import importlib.util
import os
import threading
import time
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hooks  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as RS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_haushold_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SW = _sibling("test_formhp_stepwait_1110")          # its world: the real executor, a fake RUN with the real post words
_clean, mapthread = SW._clean, SW.mapthread          # noqa: F811 -- fixtures


@pytest.fixture(autouse=True)
def _hold_reset():
    def off():
        vh.reset_for_tests()
        hooks.HAUS_HOLD.update(active=False, deadline=0.0, clock=None, kind="", chained=False)
        for k in list(hooks.HAUS_WAIT):
            hooks.HAUS_WAIT[k] = 0
        RS._LAND["arm"] = None

    off()
    yield
    off()


class _Drv:
    def __init__(self):
        self.asks = []

    def request(self, why):
        self.asks.append(why)


def _held(kind="mapup", bound_s=30.0):
    hooks.HAUS_HOLD.update(active=True, deadline=time.monotonic() + bound_s, clock=time.monotonic, kind=kind, chained=False)


def _armed():
    d = _Drv()
    RS._land_arm(types.SimpleNamespace(land_arm=None, land_arms=0, rounds=5, land_window=0), types.SimpleNamespace(), d, [types.SimpleNamespace(rid="r1")], vh=True)
    return d


def test_a_map_up_that_was_over_before_the_ask_rings_at_its_commit(mapthread, monkeypatch):
    t = SW.NPT._world(monkeypatch)
    ex = t.w.ex
    ex.set_transient(0)                                                       # a level grows on the map thread
    concurrent.futures.wait([ex._mapup["fut"]], timeout=10.0)
    time.sleep(0.02)                                                          # the thread's end has rung: nobody waited yet
    vh.ring_reset()                                                           # the pass's attempt opens its window (haus_wait_pending) ...
    assert ex.mapup_busy()                                                    # ... and is refused: the map-up is committed at the next boundary
    _held()
    vh.ring_keep_matching("mapup")
    d = _armed()
    assert hooks.haus_wait_pending(types.SimpleNamespace(chunked_req=None)) is True and d.asks == []
    assert RS.loop_step(t.sched) is True and ex.__dict__.get("_mapup") is None  # the RUN's iteration commits it
    assert d.asks == ["new_request"], "the commit the pass waits for asked nobody: the RUN goes on to its last round"
    assert hooks.haus_wait_pending(types.SimpleNamespace(chunked_req=None)) is False and hooks.HAUS_WAIT["rung"] == 1


def test_a_commit_nobody_waits_for_rings_nobody(mapthread, monkeypatch):
    t = SW.NPT._world(monkeypatch)
    ex = t.w.ex
    ex.set_transient(0)
    concurrent.futures.wait([ex._mapup["fut"]], timeout=10.0)
    time.sleep(0.02)
    vh.ring_reset()
    n = vh._RING["n"]
    ex.mapup_finish()
    assert ex.__dict__.get("_mapup") is None and vh._RING["n"] == n


@pytest.mark.parametrize("kind", ["mapup", "victims-round", "ack-land", "flip"])
def test_the_bound_runs_on_the_clock(kind):
    """The hold's own event is rung at its deadline, whatever the rounds beside it take."""
    _held(kind, 0.05)
    d = _armed()
    assert hooks._hold_alarm(types.SimpleNamespace(clock=time.monotonic), vh, kind, hooks.HAUS_HOLD["deadline"]) is True
    assert d.asks == []
    t_end = time.monotonic() + 5.0
    while not d.asks and time.monotonic() < t_end:
        time.sleep(0.005)
    assert d.asks == ["new_request"] and time.monotonic() >= hooks.HAUS_HOLD["deadline"] and hooks.HAUS_WAIT["alarm"] == 1
    assert hooks.haus_wait_pending(types.SimpleNamespace(chunked_req=None)) is False


def _alarms():
    return [t for t in threading.enumerate() if t.name == "formhp-haus-hold"]


@pytest.mark.parametrize("what", ["over", "another"])
def test_a_hold_that_is_over_is_not_rung(what):
    _held("mapup", 0.05)
    hooks._hold_alarm(types.SimpleNamespace(clock=time.monotonic), vh, "mapup", hooks.HAUS_HOLD["deadline"])
    if what == "over":
        hooks.HAUS_HOLD["active"] = False
    else:
        _held("mapup", 30.0)
    d = _armed()
    t_end = time.monotonic() + 5.0
    while _alarms() and time.monotonic() < t_end:
        time.sleep(0.005)
    assert not _alarms() and d.asks == [] and hooks.HAUS_WAIT.get("alarm", 0) == 0


def test_a_tests_own_clock_has_no_alarm_and_the_hold_arms_one(monkeypatch):
    assert hooks._hold_alarm(types.SimpleNamespace(clock=lambda: 1000.0), vh, "mapup", 1000.3) is False and not _alarms()
    said = []
    monkeypatch.setattr(hooks, "_hold_alarm", lambda hh, m, kind, deadline: said.append((kind, deadline)))
    house = types.SimpleNamespace(clock=time.monotonic, _wait_ep={"t0": time.monotonic()}, room_refused=lambda kind, live, **k: (True, 935.0, "mapup-landed"))
    monkeypatch.setattr(hooks, "_haus_get", lambda: house)
    fit = types.SimpleNamespace(haus_refusal="FORMHP-KVELASTIC: a map-up to 133 rows runs on the map thread (committed at the next round boundary)", haus_refusal_rest=268)
    sched = types.SimpleNamespace(_formhp_chunk_fit=fit, chunked_req=None, running_batch=None)
    assert hooks.haus_room_wait(sched, 64) is True
    assert said == [("mapup", hooks.HAUS_HOLD["deadline"])] and abs(hooks.HAUS_HOLD["deadline"] - house._wait_ep["t0"] - 0.935) < 1e-6
