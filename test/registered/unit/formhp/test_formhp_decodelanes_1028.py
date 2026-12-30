# SPDX-License-Identifier: Apache-2.0
"""formhp-decodelanes-1028: beside running decode rounds the swap staging's card lanes (5090<->CPU, each 3080 seat) run in
PARALLEL. CPU only.

No artificial swap brakes -- host<->peer1 and host<->peer2 are separate PCIe links.
decodepaced-1027 had serialised the lanes beside the decode (formb123 A: scheduler GIL wait 11.1 ms, swap threads 26.5 ms
CPU per round). Pinned (plain pytest, never -n):
  * repro: a non-urgent job beside the decode -- the old code ran its two seat lanes one after the other; now the two
    lanes meet at a barrier (only possible when they run at the same time);
  * MUTANT GUARD: switch on but serial lanes -> the barrier test fails (BrokenBarrierError);
  * FLLIPER_FORMHP_SWAP_DECODE_LANES=0 = serial beside the decode (the decodepaced form); without decode nothing changes;
    an overlapped job keeps its one form of concurrency;
  * FORMHP-SWAP-LANES names parallel / serial stages and the lanes' CPU per round.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import logging
import threading
import time
import types

import pytest

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_SWAP_DECODE_LANES", "FLLIPER_FORMHP_SWAP_DECODE_PACED", "FLLIPER_FORMHP_SWAP_LINK_PACE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sc, "_FORCE_LANES", True)  # the tests' CPU threads stand in for the CUDA lanes
    from flliper.srt import formhp_round_gate as rg

    monkeypatch.setattr(rg, "wait_outside", lambda: 0.0)
    from flliper.srt.layers.moe import formhp_cpu_tier as ct

    # the lane thread's CPU pinning (formhp-swap-stage cpus) can hold its start for seconds on a loaded host (load ~21 on the
    # rig measured 2 of 3 runs red at a 2 s barrier) -- the test is about concurrency, not placement
    monkeypatch.setattr(ct, "pin_background_thread", lambda *a, **k: None)


def _driver(decode=True):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d._tick_ev = threading.Event()
    d.pace_waits = 0
    d.ticks = 0
    d.settings = types.SimpleNamespace(lfu=False, stage_budget_ms=1000.0, background=True, stage_idle_s=0.01)
    d._last_round_t = time.monotonic() if decode else time.monotonic() - 60.0
    d.device = None
    d._link_tried, d._link = True, None
    d.lane_units_native = True  # the GIL-free lane units (the coupled precondition, formb171)
    return d


def _job(**kw):
    return types.SimpleNamespace(**dict(dict(unbounded=False, urgent=False, path={}, lanes=1), **kw))


def _barrier_lanes(timeout=15.0):
    b = threading.Barrier(2, timeout=timeout)
    seen = []

    def unit(name):
        def u():
            b.wait()  # both lanes must be inside at the same time
            seen.append((name, threading.current_thread().name))
        return u

    return {"seat0": [unit("seat0")], "seat1": [unit("seat1")]}, seen


def test_repro_two_seat_lanes_beside_the_decode_run_in_parallel():
    """RED on the line: _lanes_on is False beside the decode for a non-urgent job -> seat0 then seat1 on one thread -> the
    barrier breaks (BrokenBarrierError)."""
    d = _driver()
    job = _job()
    assert d._lanes_on(job)
    lanes, seen = _barrier_lanes()
    d._run_lanes(lanes, job, link="down")
    assert sorted(n for n, _ in seen) == ["seat0", "seat1"] and len({t for _, t in seen}) == 2
    assert job.lanes == 2 and d.lane_parallel == 1 and getattr(d, "lane_serial", 0) == 0


def test_mutant_guard_switch_on_but_serial_lanes_breaks_the_barrier(monkeypatch):
    d = _driver()
    monkeypatch.setattr(d, "_lanes_on", lambda job: False)  # the mutant: the switch is on, the lanes stay serial
    lanes, _ = _barrier_lanes(timeout=0.5)
    with pytest.raises(threading.BrokenBarrierError):
        d._run_lanes(lanes, _job(), link="down")
    assert d.lane_serial == 1


def test_switch_off_is_serial_beside_the_decode(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DECODE_LANES", "0")
    d = _driver()
    assert not d._lanes_on(_job())
    order = []
    d._run_lanes({"seat0": [lambda: order.append(0)], "seat1": [lambda: order.append(1)]}, _job(), link="down")
    assert order == [0, 1] and d.lane_serial == 1


def test_without_decode_and_with_overlap_nothing_changes():
    d = _driver(decode=False)
    assert not d._lanes_on(_job())  # no decode, not urgent, not unbounded: as before
    assert d._lanes_on(_job(unbounded=True))  # idle push: as before
    d2 = _driver()
    assert not d2._lanes_on(_job(path={"overlap": "on"}))  # one form of concurrency per job


def test_lanes_line_counts_stages_and_cpu(caplog):
    d = _driver()
    lanes, _ = _barrier_lanes()
    d._run_lanes(lanes, _job(), link="down")
    d.ticks = 10
    with caplog.at_level(logging.INFO):
        d._lanes_line()
    assert "FORMHP-SWAP-LANES decode_parallel_stages=1 decode_serial_stages=0 lane_cpu_ms=" in caplog.text
    assert "rounds=10 units_native=1 (FLLIPER_FORMHP_SWAP_DECODE_LANES=1" in caplog.text


def test_formb171_python_units_stay_serial_beside_the_decode():
    """formb171: Python lane units in parallel beside the decode burnt CPU (GIL wait 10.1 vs 6.4 ms, swap threads 23.8 vs
    15.2 ms) without net placement progress -- parallel only with GIL-free units."""
    d = _driver()
    d.lane_units_native = False
    assert not d._lanes_on(_job()) and d.lane_gil_held == 1
    order = []
    d._run_lanes({"seat0": [lambda: order.append(0)], "seat1": [lambda: order.append(1)]}, _job(), link="down")
    assert order == [0, 1] and d.lane_serial == 1
    d2 = _driver()
    d2.lane_units_native = lambda: True  # the native path may hand a predicate
    assert d2._lanes_on(_job())
    d3 = _driver()
    d3.lane_units_native = lambda: 1 / 0
    assert not d3._lanes_on(_job())
    d4 = _driver(decode=False)
    d4.lane_units_native = False
    assert d4._lanes_on(_job(unbounded=True))  # the idle push keeps its lanes (no decode to compete with)
